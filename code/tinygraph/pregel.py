"""Pregel -- BSP(整体同步并行)执行引擎,tinygraph 的心脏。

对应 LangGraph 内部的 PregelLoop。它把一张 StateGraph 一步步地、确定性地
执行出来。核心是 "超步(super-step)" 循环:

    每个超步 =  规划(选出要跑的节点)
              -> 并行执行(每个节点拿到状态的独立副本)
              -> 提交(把所有写入按确定性顺序经 reducer 合并进 channel,版本+1)
              -> 存档(若配了 checkpointer,把状态快照存成检查点)

这种结构让我们天然获得:确定性并发、对环的支持、以及 "每步之间" 这个万能
插入点(检查点 / 流式 / 中断都挂在这里)。

阅读顺序建议:本文件的主角是 stream()(主循环 / 唯一执行入口),其余下划线
方法都是被它在各个阶段调用的 "零件"。先看 stream,再随调用展开各零件即可。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .channels import Channel
from .checkpoint import Checkpoint, new_checkpoint_id
from .graph import END, START, Send, StateGraph
from .interrupt import Command, GraphInterrupt, clear_resume, set_resume
from .messages import revive

TaskSpec = Union[str, Send]


class CompiledGraph:
    """编译后的可执行图。StateGraph.compile() 的产物,真正跑图的就是它。

    持有三样东西:
      - graph       : 声明好的 StateGraph(节点 / 边 / 状态 schema)
      - checkpointer: 检查点持久化器,None 表示不存盘(进程内跑完即弃)
      - recursion_limit: 超步数硬上限,防止带环图(如 Agent 反复调工具)无限循环
    """

    def __init__(self, graph: StateGraph, checkpointer: Any = None) -> None:
        self.graph = graph
        self.checkpointer = checkpointer
        self.recursion_limit = 25

    # ---- channel 的建立 / 快照 / 从检查点恢复 ----------------------------
    # channel 是状态的存储单位(见 channels.py):每个状态 key 一个 Channel,
    # 持有 当前值 + 单调递增的版本号 + reducer(合并策略)。下面这组方法负责
    # channel 的 "建空 / 从检查点还原 / 拍快照 / 打包成检查点"。

    def _fresh_channels(self) -> Dict[str, Channel]:
        """全新开始时用:按 schema 给每个状态 key 建一个空 Channel。

        graph.schema 形如 {"messages": add_reducer, "count": last_value},
        每个 value 就是该 channel 的 reducer。Channel(reducer) 初始 value=None、version=0。
        """
        return {k: Channel(reducer) for k, reducer in self.graph.schema.items()}

    def _channels_from_checkpoint(self, cp: Checkpoint) -> Dict[str, Channel]:
        """从检查点还原 channels:先建空,再把存盘的值/版本灌回去。

        关键在 revive():检查点经 JSON 序列化后,消息对象变成了普通 dict;
        revive() 递归地把带 __type__ 标记的 dict 还原成 HumanMessage / AIMessage
        等真实对象。这是 "可移植检查点" 的前提--状态要能 序列化->存盘->读回->还原。
        版本号也一并还原,使恢复后的状态和存盘那一刻逐位相同。
        """
        channels = self._fresh_channels()
        for key, ch in channels.items():
            if key in cp.channel_values:
                ch.value = revive(cp.channel_values[key])   # JSON dict -> 消息对象
                ch.version = cp.channel_versions.get(key, 0)  # 还原版本,没有则 0
        return channels

    @staticmethod
    def _state_snapshot(channels: Dict[str, Channel]) -> Dict[str, Any]:
        """把所有 channel 的当前值拍成一个普通 dict。

        这就是节点函数能读到的状态视图。Channel.snapshot() 直接返回 self.value。
        静态方法:不依赖 self,纯函数式地读 channels。
        """
        return {k: ch.snapshot() for k, ch in channels.items()}

    def _make_checkpoint(
        self,
        thread_id: str,
        channels: Dict[str, Channel],
        next_nodes: List[Any],
        parent_id: Optional[str],
        step: int,
    ) -> Checkpoint:
        """把当前 channels 打包成一个 Checkpoint 对象,用于存盘。

        - channel_values / channel_versions: 各取一遍 channel 的值与版本
        - next_nodes=list(next_nodes): 拷一份,防止外部修改原 list
        - checkpoint_id: 现场生成(时间戳前缀 + uuid,同 thread 内大致按时间有序)
        - parent_id / step: 透传,用于把检查点串成链(时间旅行)与记录步数
        """
        return Checkpoint(
            thread_id=thread_id,
            checkpoint_id=new_checkpoint_id(),
            channel_values={k: ch.value for k, ch in channels.items()},
            channel_versions={k: ch.version for k, ch in channels.items()},
            next_nodes=list(next_nodes),
            parent_id=parent_id,
            step=step,
        )

    # ---- 写入收集与提交 --------------------------------------------------
    # 一个超步里,多个节点可能写同一个 channel。这两步解决 "怎么把这些写入
    # 收拢、再按确定性顺序合并进旧值" 的问题。确定性是可复现性的根基。

    @staticmethod
    def _collect_writes(updates: Optional[Dict[str, Any]], sink: Dict[str, List[Any]]) -> None:
        """把一个节点返回的 updates({key: value}) 收进 sink。

        sink 形如 {key: [值1, 值2, ...]}--一个 key 可攒多个值,因为同一超步里
        多个并行节点可能写同一个 channel。setdefault(key, []) 在 key 不存在时
        建空 list,再 append。`not updates` 兜住 None 和空 dict。
        """
        if not updates:
            return
        for key, value in updates.items():
            sink.setdefault(key, []).append(value)

    @staticmethod
    def _commit(channels: Dict[str, Channel], writes: Dict[str, List[Any]]) -> None:
        """把收集到的 writes 提交进 channels。

        按 sorted(writes.keys()) 的字典序遍历--这是 "确定性顺序":并行节点谁先
        完成不可控,但提交顺序固定,从而同输入永远得同结果。Channel.update(一组值)
        会把这组值依次经 reducer 合并进当前值,然后 version += 1。
        """
        for key in sorted(writes.keys()):          # 确定性顺序:字典序固定
            if key in channels:
                channels[key].update(writes[key])

    def _plan(self, active: List[TaskSpec]) -> List[TaskSpec]:
        """规划:从待激活任务里只留图中真实存在的节点名或合法 Send 指令。"""
        planned: List[TaskSpec] = []
        for item in active:
            if isinstance(item, Send) and item.node in self.graph.nodes:
                planned.append(item)
            elif isinstance(item, str) and item in self.graph.nodes:
                planned.append(item)
        return planned

    @staticmethod
    def _task_name(task: TaskSpec) -> str:
        return task.node if isinstance(task, Send) else task

    # ---- 执行一个超步 ----------------------------------------------------
    def _run_superstep(
        self, tasks: List[TaskSpec], channels: Dict[str, Channel]
    ) -> Tuple[Dict[str, List[Any]], List[TaskSpec], Dict[int, bool]]:
        """执行一个超步的所有任务,返回 (writes, dynamic_gotos, has_command_goto)。

        - 普通节点拿 ``dict(snapshot)`` 状态副本；``Send(node, arg)`` 拿独立的 ``dict(arg)``；
        - 节点既可返回普通 ``dict`` 状态更新，也可返回 ``Command(update=..., goto=...)``；
        - 多任务用线程池并行跑，收集结果时严格按 ``tasks`` 原始下标顺序遍历，保证确定性可复现。
        """
        snapshot = self._state_snapshot(channels)
        writes: Dict[str, List[Any]] = {}
        dynamic_gotos: List[TaskSpec] = []
        command_routed: Dict[int, bool] = {}

        def _invoke_task(task: TaskSpec) -> Any:
            if isinstance(task, Send):
                return self.graph.nodes[task.node](dict(task.arg))
            return self.graph.nodes[task](dict(snapshot))

        if len(tasks) == 1:
            raw_results = [_invoke_task(tasks[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [pool.submit(_invoke_task, t) for t in tasks]
                raw_results = [f.result() for f in futures]

        for idx, res in enumerate(raw_results):
            if isinstance(res, Command):
                self._collect_writes(res.update, writes)
                if res.goto is not None:
                    command_routed[idx] = True
                    targets = res.goto if isinstance(res.goto, list) else [res.goto]
                    for tgt in targets:
                        if tgt != END:
                            dynamic_gotos.append(tgt)
            else:
                self._collect_writes(res, writes)
        return writes, dynamic_gotos, command_routed

    # ---- 解析边 ----------------------------------------------------------
    # 这组方法决定 "下一批跑谁"。本简化引擎用【边 + 动态 Command/Send】决定触发。

    def _resolve_next(self, node: str, state: Dict[str, Any]) -> List[TaskSpec]:
        """求一个节点的全部后继 = 固定边 + 条件边（支持返回节点名或 Send 动态扇出）。"""
        nxt: List[TaskSpec] = []
        for target in self.graph.edges.get(node, []):
            nxt.append(target)
        if node in self.graph.branches:
            router, mapping = self.graph.branches[node]
            result = router(state)
            for c in (result if isinstance(result, list) else [result]):
                if isinstance(c, Send):
                    nxt.append(c)
                else:
                    nxt.append(mapping.get(c, c) if mapping else c)
        return nxt

    def _next_active(
        self,
        tasks: List[TaskSpec],
        state: Dict[str, Any],
        dynamic_gotos: Optional[List[TaskSpec]] = None,
        command_routed: Optional[Dict[int, bool]] = None,
    ) -> List[TaskSpec]:
        """汇总刚执行任务的后继（含 Command(goto=...) 与 Send 动态扇出）。

        普通节点名去重；``Send`` 实例代表独立的并行分片，全部保留不过滤重复节点名。
        """
        out: List[TaskSpec] = []
        routed = command_routed or {}
        for idx, task in enumerate(tasks):
            if routed.get(idx):
                continue  # 该任务已通过 Command(goto=...) 显式指定去向
            for target in self._resolve_next(self._task_name(task), state):
                if target == END:
                    continue
                if isinstance(target, Send) or target not in out:
                    out.append(target)
        for target in dynamic_gotos or ():
            if target == END:
                continue
            if isinstance(target, Send) or target not in out:
                out.append(target)
        return out

    # ---- 主循环 ----------------------------------------------------------
    def stream(
        self,
        input: Optional[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None,
        stream_mode: str = "updates",
    ) -> Iterator[Dict[str, Any]]:
        """执行图(生成器)。config={"configurable": {"thread_id": ...}} 用于检查点。

        input 的三种形态:
          - dict              : 全新开始执行
          - None              : 从最新检查点恢复(断点续跑)
          - Command(resume=x) : 从中断处恢复,并把 x 注入给 interrupt() 的返回值

        stream_mode:
          - "values"  : 每步 yield 完整状态快照
          - "updates" : 每步 yield {__step__, nodes, state} 结构化进度
        """
        # 1) 取线程 id 与可选的历史 checkpoint_id（用于时间旅行分叉续跑）
        thread_id = self._thread_id(config)
        checkpoint_id = (config or {}).get("configurable", {}).get("checkpoint_id")

        # 2) Command(resume=...) -> 把恢复值塞进线程局部上下文,再按 "从检查点恢复" 处理。
        if isinstance(input, Command):
            if input.has_resume:
                set_resume(input.resume)
            input = None

        try:
            # 3) 初始化:判出两个检查点标志,决定 "从哪起步"。
            resume_cp = None
            prior_cp = None
            if input is None and self.checkpointer is not None:
                # input=None:断点续跑 / 中断恢复 / 时间旅行（若给了 checkpoint_id 则精确回到该历史点）
                resume_cp = self.checkpointer.get(thread_id, checkpoint_id)
                if resume_cp is None:
                    raise ValueError(f"thread {thread_id} 没有可恢复的检查点")
            elif isinstance(input, dict) and self.checkpointer is not None:
                prior = self.checkpointer.get(thread_id, checkpoint_id)
                if prior is not None and not prior.next_nodes:
                    prior_cp = prior

            # 4) 根据上面判出的标志,走三条路之一,确定 channels / active / steps / parent_id。
            if resume_cp is not None:
                channels = self._channels_from_checkpoint(resume_cp)
                active: List[TaskSpec] = list(revive(resume_cp.next_nodes))
                steps = resume_cp.step
                parent_id = resume_cp.checkpoint_id
            else:
                if prior_cp is not None:
                    channels = self._channels_from_checkpoint(prior_cp)
                    parent_id = prior_cp.checkpoint_id
                    steps = prior_cp.step
                else:
                    channels = self._fresh_channels()
                    parent_id = None
                    steps = 0

                init: Dict[str, List[Any]] = {}
                self._collect_writes(input, init)
                self._commit(channels, init)
                active = self._resolve_next(START, self._state_snapshot(channels))

                if self.checkpointer is not None:
                    cp = self._make_checkpoint(thread_id, channels, active, parent_id, steps)
                    self.checkpointer.put(cp)
                    parent_id = cp.checkpoint_id

            # 5) 超步循环:每轮 = 规划 -> 执行 -> (中断处理) -> 提交 -> 求下一批 -> 存档 -> 产出
            while active:
                steps += 1
                if steps > self.recursion_limit:
                    raise RecursionError(f"超过最大超步数 {self.recursion_limit}")
                tasks = self._plan(active)
                if not tasks:
                    break

                try:
                    writes, dyn_gotos, cmd_routed = self._run_superstep(tasks, channels)
                except GraphInterrupt as gi:
                    if self.checkpointer is not None:
                        cp = self._make_checkpoint(thread_id, channels, tasks, parent_id, steps)
                        self.checkpointer.put(cp)
                    yield {"__interrupt__": gi.value}
                    return

                self._commit(channels, writes)
                state_now = self._state_snapshot(channels)
                active = self._next_active(tasks, state_now, dyn_gotos, cmd_routed)

                if self.checkpointer is not None:
                    cp = self._make_checkpoint(thread_id, channels, active, parent_id, steps)
                    self.checkpointer.put(cp)
                    parent_id = cp.checkpoint_id

                if stream_mode == "values":
                    yield state_now
                else:
                    node_names = [self._task_name(t) for t in tasks]
                    yield {
                        "__step__": steps,
                        "nodes": node_names,
                        "updates": writes,
                        "state": state_now,
                    }
        finally:
            clear_resume()

    def invoke(
        self,
        input: Optional[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """同步执行并返回最终状态。是 stream() 的薄包装:"只要最终结果,不要中间步"。

        用 values 模式跑完生成器,取最后一个快照;遇中断则透传中断信号;
        若一个快照都没产出(从已结束的检查点恢复),从 get_state 回填当前状态。
        """
        last: Dict[str, Any] = {}
        for snap in self.stream(input, config, stream_mode="values"):
            if "__interrupt__" in snap:
                return snap        # 把中断信号透传给调用方,而非抛异常
            last = snap
        if not last:
            # 从检查点恢复但没产出新超步(已结束)时,回填当前状态,避免返回空 dict
            cp = self.get_state(config)
            if cp is not None:
                last = cp.channel_values
        return last

    # ---- 状态查询 / 时间旅行 --------------------------------------------
    # 主循环只管 "写" 检查点;这组方法负责 "读":查最新 / 查指定历史点 / 列全部。
    # 因为每个超步都存了检查点,所以能回到任意历史点重跑或分支--即时间旅行。

    def get_state(self, config: Optional[Dict[str, Any]]) -> Optional[Checkpoint]:
        """取某 thread 的检查点:默认最新;config 里带 checkpoint_id 则取指定历史点。"""
        if self.checkpointer is None:
            return None
        cfg = (config or {}).get("configurable", {})
        return self.checkpointer.get(self._thread_id(config), cfg.get("checkpoint_id"))

    def get_state_history(self, config: Optional[Dict[str, Any]]) -> List[Checkpoint]:
        """列出某 thread 的全部检查点,最新的在前(用于时间旅行浏览历史)。"""
        if self.checkpointer is None:
            return []
        return self.checkpointer.list(self._thread_id(config))

    @staticmethod
    def _thread_id(config: Optional[Dict[str, Any]]) -> str:
        """从 config 取 thread_id;config 缺失或没配 thread_id 都回退到 "__default__"。"""
        if not config or "configurable" not in config:
            return "__default__"
        return config["configurable"].get("thread_id", "__default__")
