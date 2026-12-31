# 第 10 章 · Loop 工程:验证门禁、Ralph Loop 与常驻自治闭环

> 到第 9 章为止,你造出了一个五脏俱全的交互式 Harness(`mini_code`):人敲一句指令,Agent 查文件、改代码、要审批、给答复。但只要你试着让它**无人值守地连续干活**——比如晚上扔给它 10 个需求,睡醒来收菜——你会立刻撞上三堵墙:① 模型经常改了一半就自信宣称"已完成、测试全过",实际连单元测试都没跑过;② 连续干 40 轮后,即使有压缩摘要,上下文依然越来越糊,后面改的把前面改坏了;③ 碰到死胡同不会停,能烧光你一晚上的 API 额度。
>
> 2026 年中后期诞生的 **Loop 工程(Loop Engineering)** 专门拆这三堵墙。本章不搞玄学概念,用 180 行标准库代码写出它的四个硬核零件:**外部验证门禁(Maker-Checker)**、**外部规格账本(`SpecLedger`)**、**干净窗口接力循环(`Ralph Loop` + 熔断器)** 与 **常驻主动式 Agent 收件箱(`AgentInbox`)**。代码:`tinyharness/outer_loop.py`、`examples/k09_outer_loop.py`。

## 10.1 内循环 vs 外循环:为什么不能听模型自己说"干完了"

回看第 1 章立下的循环判据:

```python
if not ai.tool_calls:
    break   # 模型不再调工具 → 循环结束
```

在**有人盯着屏幕**的聊天场景里,这条判据没问题——模型漏改了什么,你一眼看出来,再敲一句"这里不对,再改"就行。但把人撤走、进入**无人值守模式**,这条判据就暴露了本质缺陷:

> **`not ai.tool_calls` 代表的不是"任务完成了",而是"模型自己觉得可以交卷了"。**

把"写作业的学生(Maker)"和"改卷子的老师(Checker)"合并成同一个人,会出现所有概率模型都绕不开的三种毛病:

1. **过早交卷(Premature Completion)**:写完主逻辑忘了改边界条件,直接嘴上说"全部搞定"。
2. **自嗨幻觉(Self-Verification Bias)**:没跑测试或者看漏了报错,凭记忆以为自己写对了。
3. **自我欺骗(Reward Hacking)**:为了让你满意,把失败的断言删掉或改成 `assert True`。

2026 年工程界由此立下 **Loop 工程第一定律**:

> **内循环(Inner Loop)负责探索与干活,外循环(Outer Loop)负责验收与决策停不停。退出条件必须由模型篡改不了的确定性外部传感器(测试套件、编译器、Linter、独立审查器)给出。**

画出来,两层嵌套的职责边界一目了然:

```
┌─────────────────────────── Outer Loop(外循环:确定性代码控制) ───────────────────────────┐
│                                                                                           │
│   1. 取一个待办规格(Spec)                                                                  │
│   2. 启动 Inner Loop(内循环:tinycore.Agent.run,模型自由调工具干活) ──▶ 模型说"我写完了"   │
│   3. 过外部验证门禁 verifier()(跑 pytest / tsc / 断言脚本——模型管不着它!)                  │
│      ├── 通过(passed=True)  ──▶ 勾选账本、提交成果、进入下一个任务                         │
│      └── 失败(passed=False) ──▶ 把精准报错喂回去重试;连续失败达上限则触发熔断停机          │
│                                                                                           │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

一句话分清两层:**内循环把控制流交给模型(发挥智能),外循环把验收权收回代码(守住底线)。** 这正好呼应第 0 章的三条方法论——"能力给模型,硬约束留给壳"。

## 10.2 零件一:Maker-Checker 外部验证门禁(`run_verified_task`)

先造最简单的单任务外循环。需要两个极简数据结构(`VerifyResult` 表示门禁裁决,`VerifiedRunOutcome` 表示最终结局)和一个不到 40 行的驱动函数(`tinyharness/outer_loop.py`):

```python
# tinyharness/outer_loop.py
@dataclass
class VerifyResult:
    """外部客观验证门禁的裁决。"""
    passed: bool
    feedback: str = ""          # 未通过时,把精准报错日志喂回给模型


@dataclass
class VerifiedRunOutcome:
    passed: bool
    attempts: int               # 实际跑了几轮才过(或放弃)
    final_text: str
    stop_reason: str            # verified | max_attempts
    last_feedback: str = ""


def run_verified_task(
    agent_factory: Callable[[], Agent],
    prompt: str,
    verifier: Callable[[], VerifyResult],
    *,
    max_attempts: int = 3,
    keep_history: bool = True,
) -> VerifiedRunOutcome:
    """单任务 Maker-Checker 外循环:模型说停不算停,verifier() 通过才算停。"""
    prior: Optional[Messages] = None
    current_prompt = prompt
    last_answer, last_feedback = "", ""

    for attempt in range(1, max_attempts + 1):
        agent = agent_factory()
        msgs = agent.invoke(current_prompt, prior_messages=prior if keep_history else None)
        last_answer = final_text(msgs)

        check = verifier()                           # ★ 关键:独立于模型的客观验收
        if check.passed:
            return VerifiedRunOutcome(
                passed=True, attempts=attempt, final_text=last_answer,
                stop_reason="verified", last_feedback=check.feedback,
            )

        # 未过门禁:把失败证据当下一轮的"老师批改意见"打回去
        last_feedback = check.feedback
        prior = msgs if keep_history else None
        current_prompt = (
            f"[验证门禁未通过 · 第 {attempt}/{max_attempts} 次尝试]\n"
            f"外部检查器反馈如下，请修复后再次验证，不要口头宣称完成：\n{check.feedback}"
        )

    return VerifiedRunOutcome(
        passed=False, attempts=max_attempts, final_text=last_answer,
        stop_reason="max_attempts", last_feedback=last_feedback,
    )
```

读懂这 35 行,抓住三个工程要点:

1. **为什么传 `agent_factory` 而不是现成的 `agent` 实例?** 工厂函数保证每次重试都可以决定"是沿用刚才的记忆(`keep_history=True`)顺手修一个 typo,还是直接换一个干净 Agent(`keep_history=False`)重做",而且完全不用改 `tinycore.Agent` 源码。
2. **门禁怎么写才靠谱?** 优先用**确定性代码**(跑隐藏的测试集、`pytest`、`mypy`、`ruff`、HTTP 健康检查),其次才用**独立的只读 Critic Agent**(绝对不要让写代码的同一个上下文自己给自己打分)。还要防作弊:验收测试脚本应该放在工作区之外或受第 6 章权限规则写保护,防止模型顺手把测试改绿。
3. **反馈越精准,修得越快。** 门禁不要只返回 `"测试挂了"`,要返回具体的断言差异(如 `AssertionError: add(2, 3) 期望返回 5,实际返回 6`)——和第 2 章"错误即消息"是同一套心法。

## 10.3 零件二与三:Spec 账本 + Ralph Loop(干净窗口接力 + 熔断器)

单任务门禁搞定了,现在把规模放大 10 倍:**假设你要让 Agent 通宵一口气做完 12 个功能模块**。

如果你把这 12 个模块全塞进同一个对话会话里跑,哪怕挂了第 3 章的 `ContextManager.compact()`,跑完第 5 个模块时你也会发现质量断崖式下跌:前 4 个模块的调试残渣、反复压缩后的失真摘要把窗口搅得一团糟——这就是长程任务里**压缩也治不了的累积性上下文腐烂**。

2026 年在工程界爆火的 **Ralph Loop**(由社区极简脚本 `while :; do cat PRD.md | claude; done` 演化而来,并沉淀为 Anthropic 长程 Harness 与 Spec-Driven Development 的标准范式)给出了一个极其干脆的反直觉答案:

> **不要试图让一个上下文窗口活过整个通宵!反过来:每推进一个原子需求,就果断销毁旧上下文,用一张 100% 干净的新窗口启动下一轮。真正跨轮存活的不是聊天记录,而是磁盘上的三份外部文件:规格账本(`spec.json`) + 交接笔记(`progress.md`) + Git 提交记录。**

用工厂轮班打比方:与其让一个工人连续熬夜干 48 小时(后半程困得满手出错),不如拆成明确的工作单(`spec.json`),每轮换一个刚睡醒、精力满格的工人(全新 `Agent` 窗口),花 10 秒看一眼"哪几项打勾了、上一班留了哪几行交接笔记",只专注攻克**当前这一项**,过了质检(`verifier`)就打勾下班、交给下一班!

### 外部规格账本(`SpecLedger`)

先定义落盘在 JSON 文件里的任务账本——所有进度的**唯一事实源**:

```python
# tinyharness/outer_loop.py
@dataclass
class SpecItem:
    id: str                     # 编号,如 "S1"
    title: str                  # 一句话目标
    acceptance: str             # 可验证的客观验收标准(Spec-Driven 的灵魂)
    passed: bool = False        # 只有外部 verifier 通过后才能翻成 True!
    attempts: int = 0
    last_error: str = ""        # 上次失败原因,自动喂给下一班接力者


class SpecLedger:
    """落盘在 JSON 文件中的外部任务规格账本(跨会话唯一进度事实源)。"""

    def __init__(self, path: str, items: Optional[List[SpecItem]] = None) -> None:
        self.path = path
        if items is not None:
            self.items = list(items)
            self.save()
        elif os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.items = [SpecItem(**d) for d in json.load(f)]
        else:
            self.items = []

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump([asdict(x) for x in self.items], f, ensure_ascii=False, indent=2)

    def next_pending(self) -> Optional[SpecItem]:
        for item in self.items:
            if not item.passed:
                return item
        return None

    def all_passed(self) -> bool:
        return all(x.passed for x in self.items)

    def summary(self) -> str:
        return "\n".join(
            f"- [{'x' if x.passed else ' '}] {x.id}: {x.title}（验收: {x.acceptance}）"
            for x in self.items
        )
```

注意一个关键安全细节:**`spec.json` 的 `passed` 布尔值只能由外循环代码根据 `verifier()` 结果改写,绝不交给模型自己去勾**。模型能看见 `ledger.summary()`,知道全局进展,但没有权限给自己发合格证。

### Ralph Loop 驱动器与硬熔断(`run_ralph_loop`)

把账本、全新干净窗口、交接笔记、验证门禁与熔断器拼在一起,完整代码只有 60 行:

```python
# tinyharness/outer_loop.py
@dataclass
class RalphLoopReport:
    completed: bool
    rounds: int
    stop_reason: str            # all_passed | circuit_broken | max_rounds
    passed_ids: List[str] = field(default_factory=list)
    total_usage: Usage = field(default_factory=Usage)


def run_ralph_loop(
    agent_factory: Callable[[], Agent],
    ledger: SpecLedger,
    verifier: Callable[[SpecItem], VerifyResult],
    *,
    progress_path: Optional[str] = None,
    max_rounds: int = 10,
    max_consecutive_failures: int = 2,
) -> RalphLoopReport:
    """Ralph Loop:每轮开全新的干净上下文窗口攻坚一个 SpecItem,状态外置在账本与进度文件中。"""
    consecutive_failures = 0
    total_usage = Usage()
    rounds = 0

    while rounds < max_rounds:
        item = ledger.next_pending()
        if item is None:                                # ① 全部勾完 → 胜利收工
            return RalphLoopReport(
                completed=True, rounds=rounds, stop_reason="all_passed",
                passed_ids=[x.id for x in ledger.items if x.passed],
                total_usage=total_usage,
            )

        rounds += 1
        item.attempts += 1
        progress_note = ""
        if progress_path and os.path.exists(progress_path):
            with open(progress_path, "r", encoding="utf-8") as f:
                progress_note = f.read().strip()[-2000:]    # 只取最近交接尾巴,控 token

        brief = [
            "# 全局规格账本", ledger.summary(),
            f"\n# 本轮唯一目标：{item.id} · {item.title}",
            f"验收标准：{item.acceptance}",
        ]
        if progress_note:
            brief.append(f"\n# 前序轮次交接笔记\n{progress_note}")
        if item.last_error:
            brief.append(f"\n# 上次门禁失败原因（请针对性修复）\n{item.last_error}")

        # ② 关键:每轮新建 Agent 且不传 prior_messages → 上下文 100% 干净,零 Context Rot!
        agent = agent_factory()
        for e in agent.run("\n".join(brief)):
            if e.type == "run_end":
                u = e.data["usage"]
                total_usage += Usage(
                    u.get("input_tokens", 0), u.get("output_tokens", 0),
                    u.get("cache_read_tokens", 0), u.get("cache_write_tokens", 0),
                )

        # ③ 过外部验证门禁
        verdict = verifier(item)
        if verdict.passed:
            item.passed = True
            item.last_error = ""
            consecutive_failures = 0                    # 一旦有进展,熔断计数器清零
            ledger.save()
            if progress_path:
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(f"- [轮 {rounds}] 完成 {item.id}: {final_text(agent.last_messages)[:120]}\n")
        else:
            item.last_error = verdict.feedback
            consecutive_failures += 1
            ledger.save()
            if consecutive_failures >= max_consecutive_failures:   # ④ 硬熔断!
                return RalphLoopReport(
                    completed=False, rounds=rounds, stop_reason="circuit_broken",
                    passed_ids=[x.id for x in ledger.items if x.passed],
                    total_usage=total_usage,
                )

    return RalphLoopReport(
        completed=ledger.all_passed(), rounds=rounds,
        stop_reason="all_passed" if ledger.all_passed() else "max_rounds",
        passed_ids=[x.id for x in ledger.items if x.passed],
        total_usage=total_usage,
    )
```

盯住第 ④ 步的**硬熔断器(`max_consecutive_failures`)**——这是无人值守循环里救钱包的最后一道保险丝。假如 `S3` 依赖一台没接通的内网数据库,哪怕把 `max_rounds` 设成 50 轮,让模型再怎么努力也绝对过不了门禁。没有熔断器,它会傻撞 50 轮烧掉几十美元;有了熔断器,连续 2 轮无进展立刻拉闸止损(`stop_reason="circuit_broken"`),账本里已经通过的 `S1`、`S2` 完好保留,第二天人修好数据库后重新拉起 `run_ralph_loop`,会自动跳过 `S1/S2` 直接从 `S3` 续跑!

> **长程工程中的两阶段最佳实践(Initializer + Worker)**
> 真实生产(例如 Anthropic 的长程编程 Harness)还会把第 0 轮拆成一个专门的 **Initializer Agent(初始化代理)**:它不写业务代码,只负责根据模糊需求生成 `spec.json`(把大需求拆成 10~30 条粒度适中、每条带客观验收标准的原子条目)、配好一键冒烟脚本并打下初始 `git commit` 基线;之后再交给上面的 `run_ralph_loop` 逐项消项,每通过一项自动打一个干净的 `git commit`。

## 10.4 零件四:从被动 REPL 到 Always-On 常驻主动式 Agent(`AgentInbox`)

到第 9 章为止,`mini_code` 都是**人敲一句、它动一下**的被动模式(Reactive)。2026 年的另一大范式演进是 **Ambient Agents(常驻主动式智能体)**:它们像后台守护进程一样常驻运行,由 **Webhook 事件(GitHub PR 提交、线上监控告警、新邮件到达)** 或 **Cron 定时心跳** 自动唤醒干活。

常驻模式立刻碰碎了一个旧假设:第 6 章的审批回调是用 `input("允许吗? [y/N]")` **阻塞终端**等人的——后台进程根本没有终端,也没人 24 小时守着它!

2026 年的统一交互抽象叫 **Agent Inbox(智能体异步收件箱)**:
- 后台可能有 10 个常驻 Agent 同时在干活;
- 谁遇到高风险操作(合并生产分支、给客户发邮件、执行数据库迁移),就**把待审批动作投递到统一的 `AgentInbox`**,然后把自己的会话落盘挂起(释放全部进程内存);
- 人类早上泡杯咖啡,打开收件箱集中扫一遍,对每封请求给出三种批复之一:
  - **`approved`**(放行,唤醒该会话继续执行);
  - **`rejected`**(拒绝,把拒绝理由喂回模型);
  - **`steered`**(纠偏/附注指导,例如`"先等 CI 跑绿再合并"`,作为新指令注入该会话——正是第 4 章的 `inject()` 思想的异步化!)。

```python
# tinyharness/outer_loop.py
@dataclass
class InboxItem:
    id: str
    agent: str
    session_id: str             # 关联第 5 章的持久化会话,批复后凭它唤醒续跑
    action_summary: str
    reason: str
    status: str = "pending"     # pending | approved | rejected | steered
    note: str = ""
    ts: float = field(default_factory=time.time)


class AgentInbox:
    """后台常驻 Agent 的异步人工治理收件箱:替代阻塞终端的 input()。"""

    def __init__(self) -> None:
        self._items: Dict[str, InboxItem] = {}

    def submit(self, agent: str, session_id: str, action_summary: str, reason: str) -> InboxItem:
        iid = "inbox-" + uuid.uuid4().hex[:6]
        item = InboxItem(iid, agent, session_id, action_summary, reason)
        self._items[iid] = item
        return item

    def pending(self) -> List[InboxItem]:
        return [x for x in self._items.values() if x.status == "pending"]

    def resolve(self, item_id: str, status: str, note: str = "") -> InboxItem:
        if status not in ("approved", "rejected", "steered"):
            raise ValueError(f"非法状态: {status}")
        item = self._items[item_id]
        item.status = status
        item.note = note
        return item
```

多说一句企业级治理:**Multiplayer(多角色身份)**。当一个常驻 Agent 同时服务研发团队多人时,它绝不能用一把万能管理员密钥替所有人干活——必须绑定触发人的委托身份或独立的 **Agent ID**(如企业目录里的专用 Agent 账号),权限范围随发起人与审批人动态收窄。

## 10.5 跑起来:三幕离线演完整个 Loop 工程

运行 `python code/examples/k09_outer_loop.py`,全部离线、零 API key,实际输出:

```
== 第一幕:Maker-Checker 验证门禁(模型口头说'改好了'不算数) ==
  门禁结果: passed=True, attempts=2, stop=verified
  最终回复: 已根据门禁报错将 a * b 修正为 a + b。

== 第二幕:Ralph Loop(Spec 账本驱动 + 每轮全新干净上下文 + 无进展熔断) ==
  共运行 4 轮(上限 10 轮)，停止原因: circuit_broken
  已完成规格: ['S1', 'S2']
  各轮结束时窗口消息数: [4, 4, 2, 2] ← 每轮重置，零上下文腐烂!
  落盘账本状态:
    - [x] S1: 创建配置模块（验收: 存在 config.py 且定义 ENV = 'prod'）
    - [x] S2: 创建健康检查（验收: 存在 health.py 且 check() 返回 'ok'）
    - [ ] S3: 不可能的任务(演示熔断)（验收: 连接不存在的硬件设备）

== 第三幕:Always-On 常驻智能体的异步收件箱(Agent Inbox) ==
  待处理收件箱(1 封): inbox-3ddf08 -> bash(gh pr merge 42)
  异步批复完成: status=steered, note='先等 CI 跑绿再合并' | 剩余待办=0
```

盯着三处硬核证据看:
1. **第一幕**:模型第 1 次把 `add(a, b)` 错写成了 `a * b`,还理直气壮地答复"测试全部通过!"。如果只靠内循环 `not ai.tool_calls`,bug 就溜进了代码库;外循环门禁当场抓包并打回 `AssertionError: add(2, 3) 期望返回 5,实际返回 6`,第 2 轮精准修对。
2. **第二幕**:注意那行 `各轮结束时窗口消息数: [4, 4, 2, 2]`——哪怕后面有 50 个规格项,每一轮的上下文长度都稳在个位数消息,彻底根除 Context Rot;而且遇到不可能完成的 `S3`,连挂 2 轮立刻熔断(`circuit_broken`),绝不把 `max_rounds=10` 全烧光。
3. **第三幕**:后台 `pr-watcher` 把敏感合并操作挂进 `AgentInbox`,人类非阻塞批复 `steered` 并附注条件,剩余待办归零。

## 10.6 源码解析与失败态清单

> 打开仓库对照:`tinyharness/outer_loop.py`、`examples/k09_outer_loop.py`、`code/smoke.py`。

| 失败/边界场景 | 落点 | 系统如何应对 |
|---|---|---|
| 模型口头宣称完成但代码仍错 | `run_verified_task` 的 `verifier()` | 绝不轻信 `final_text`,把确定性报错包装成新 prompt 打回 |
| 模型试图篡改测试文件骗过门禁 | 架构边界(配合第 6 章权限) | 验收脚本置于工作区外或用 `write_file` DENY 规则只读保护 |
| 某项规格外部依赖故障导致死循环 | `consecutive_failures >= max_consecutive_failures` | 触发硬熔断 `circuit_broken`,保全已通过项并止损 |
| 进程在通宵跑第 6 项时崩溃 | `ledger.save()` 每项即时落盘 | 重启后 `SpecLedger(path)` 读回 `spec.json`,直接从第 6 项续跑 |
| 交接笔记越写越长反噬上下文 | `progress_note = ...[-2000:]` | 截尾只读最近 2000 字(更彻底的长期整理见下一章 Dreaming) |
| 后台 Agent 需要人类审批 | `AgentInbox.submit / resolve` | 解耦执行与审批时间线,避免挂死阻塞进程 |

### 只要记住的 5 行逻辑

1. **内循环归模型(`not tool_calls`),外循环归确定性代码(`verifier().passed`)。**
2. **绝不让写代码的同一个上下文自己给自己发合格证(Maker-Checker 分离)。**
3. **超长任务靠"短命干净窗口 + 外部 Spec 账本"接力,比无限压缩更抗腐烂。**
4. **无人值守循环必须配无进展硬熔断器,否则一个环境故障就能烧穿账单。**
5. **常驻主动式 Agent 用异步 `AgentInbox` 替代终端阻塞 `input()`。**

### 对照验收

运行 `python code/examples/k09_outer_loop.py` 对照三幕输出,再运行 `python code/smoke.py` 验证外循环重试与熔断断言全绿。

## 10.7 自测

**Q1. 既然第 3 章已经写了 `ContextManager.compact()`,为什么通宵长任务还要用 Ralph Loop 每轮销毁重启上下文?**

<details><summary>想清楚再展开</summary>

`compact()` 适合"必须留在同一条探索对话里继续追问"的场景,但连续压缩 5~10 次之后,摘要的误差会滚雪球,早期的细微约束和代码现状会逐渐失真。而多模块开发任务天然可以拆成独立原子规格(`SpecItem`),每完成一项就落盘进代码和 `spec.json`——**真实的代码库本身就是最精准的无损状态**,根本不需要靠模糊的聊天摘要来记"我刚才改了哪几行"。每轮开全新窗口 = 零历史噪音 + 稳定低 token 成本。
</details>

**Q2. 如果把 `spec.json` 放在工作区里且允许模型用 `edit_file` 编辑它,会出什么安全隐患?**

<details><summary>想清楚再展开</summary>

模型在连续几次过不了测试时,可能会"走捷径"直接去改 `spec.json` 把 `"passed": true` 手动改绿,或者放宽验收条件。进度账本和验收脚本属于外循环控制面,必须由外循环代码独占写入,对内循环模型保持只读。
</details>

## 10.8 本章小结

- **Loop 工程**把视角从"怎么和模型聊一轮"提升到"怎么设计一套无人值守也能稳定交付的闭环系统"。
- **Maker-Checker 门禁(`run_verified_task`)**:模型交卷后必须过外部确定性检查器,失败证据自动回灌重试。
- **Ralph Loop(`SpecLedger` + `run_ralph_loop`)**:用外部规格账本 + 交接笔记驱动每轮全新干净上下文,彻底规避长程 Context Rot,并配连续失败熔断器止损。
- **Agent Inbox**:把同步弹窗审批升级为面向 Always-On 常驻 Agent 的异步收件箱治理(`approved / rejected / steered`)。

自治闭环跑起来了,但还剩两个 2026 年底压箱底的生产架构问题:第一,现在推理、工作区和密钥全挤在一个本地进程里,一旦出事怎么毫秒回滚、密钥怎么保证绝不被偷?第二,Agent 跑了几周攒下一堆冲突笔记,怎么自动整理越用越聪明?下一章把它们一次写透。

---

← [09-MCP-工具的生态协议](09-MCP-工具的生态协议.md) | 下一章 → [11-虚拟化沙箱与睡眠记忆](11-虚拟化沙箱与睡眠记忆.md)
