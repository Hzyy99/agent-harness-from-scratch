"""Agent Teams —— 共享依赖任务板 + 点对点邮箱协同（第 8 章进阶）。

传统 Subagents（``subagents.py``）是**层级式单向委派**：子代理只能向父代理汇报，彼此失联。
2026 年复杂工程协同（如 Claude Code Agent Teams）演进出了**对等小队（Peer Teammates）**范式：
1. ``SharedTaskBoard``：带前置依赖（DAG）与原子认领锁（Claim & Lock）的共享任务板；
2. ``MailboxBus``：点对点命名邮箱——前后端/测试队友可直接按名字互发消息对齐接口或交换发现，
   无需把所有中间沟通都塞进单个主代理上下文；
3. ``run_agent_team``：多个独立上下文的对等队友围绕任务板自治领活、收发邮件、推进至全盘完工。
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from tinycore.context import ContextManager
from tinycore.loop import Agent, final_text
from tinycore.tools import Gate, Tool, tool


@dataclass
class TeamTask:
    id: str
    title: str
    prompt: str
    deps: Tuple[str, ...] = ()
    assignee: str = ""          # 可选：指定专属角色/名字；空串表示任何队友都可认领
    status: str = "pending"     # pending | in_progress | completed
    owner: str = ""
    result: str = ""


class SharedTaskBoard:
    """线程安全的共享依赖任务板（支持前置任务阻塞与原子抢单）。"""

    def __init__(self, tasks: Sequence[TeamTask] = ()) -> None:
        self._lock = threading.Lock()
        self._tasks: Dict[str, TeamTask] = {t.id: t for t in tasks}

    def add(self, task: TeamTask) -> None:
        with self._lock:
            self._tasks[task.id] = task

    def claim_ready(self, worker: str) -> Optional[TeamTask]:
        """原子认领一个『所有前置依赖均已完成』的待办任务。"""
        with self._lock:
            for t in self._tasks.values():
                if t.status != "pending":
                    continue
                if t.assignee and t.assignee != worker:
                    continue
                if all(self._tasks[d].status == "completed" for d in t.deps):
                    t.status = "in_progress"
                    t.owner = worker
                    return t
            return None

    def complete(self, task_id: str, result: str) -> None:
        with self._lock:
            t = self._tasks[task_id]
            t.status = "completed"
            t.result = result

    def dependency_context(self, task: TeamTask) -> str:
        with self._lock:
            if not task.deps:
                return ""
            lines = [f"- [{d}] {self._tasks[d].result}" for d in task.deps]
            return "前置依赖产出：\n" + "\n".join(lines)

    def all_completed(self) -> bool:
        with self._lock:
            return all(t.status == "completed" for t in self._tasks.values())

    def snapshot(self) -> List[TeamTask]:
        with self._lock:
            return [TeamTask(**vars(t)) for t in self._tasks.values()]


class MailboxBus:
    """队友间点对点消息邮箱（横向沟通，不占用协调者窗口）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._boxes: Dict[str, List[Tuple[str, str]]] = {}

    def send(self, sender: str, to: str, content: str) -> None:
        with self._lock:
            self._boxes.setdefault(to, []).append((sender, content))

    def drain(self, recipient: str) -> List[Tuple[str, str]]:
        with self._lock:
            msgs = list(self._boxes.get(recipient, ()))
            self._boxes[recipient] = []
            return msgs

    def make_tools(self, me: str, peers: Sequence[str]) -> List[Tool]:
        peer_list = ", ".join(p for p in peers if p != me) or "(无)"

        @tool
        def send_mail(to: str, message: str) -> str:
            """给小队中的其他队友直接发送点对点消息（对齐接口契约、同步关键发现）。"""
            self.send(me, to, message)
            return f"已投递给 {to}"

        send_mail.description += f" 可选队友: {peer_list}。"

        @tool
        def check_mail() -> str:
            """查收其他队友发给你的未读消息。"""
            msgs = self.drain(me)
            if not msgs:
                return "(暂无新消息)"
            return "\n".join(f"[{sender} → {me}] {body}" for sender, body in msgs)

        return [send_mail, check_mail]


@dataclass
class TeammateDef:
    name: str
    system_prompt: str
    model: object
    tools: Sequence[Tool] = ()
    max_turns: int = 15


def run_agent_team(
    teammates: Sequence[TeammateDef],
    board: SharedTaskBoard,
    bus: Optional[MailboxBus] = None,
    *,
    gate: Optional[Gate] = None,
    parallel: bool = True,
    max_idle_polls: int = 50,
) -> List[TeamTask]:
    """启动对等小队围绕共享任务板协同工作，直到所有任务完成。"""
    bus = bus or MailboxBus()
    peer_names = [t.name for t in teammates]

    def _worker_loop(spec: TeammateDef) -> None:
        idle = 0
        mail_tools = bus.make_tools(spec.name, peer_names)
        while not board.all_completed() and idle < max_idle_polls:
            task = board.claim_ready(spec.name)
            if task is None:
                idle += 1
                time.sleep(0.01)
                continue
            idle = 0
            unread = bus.drain(spec.name)
            mail_block = (
                "\n收件箱未读消息：\n" + "\n".join(f"- 来自 {s}: {b}" for s, b in unread)
                if unread
                else ""
            )
            dep_block = board.dependency_context(task)
            full_prompt = "\n\n".join(
                p for p in (f"# 任务 {task.id}: {task.title}", task.prompt, dep_block, mail_block) if p
            )
            agent = Agent(
                model=spec.model,
                tools=list(spec.tools) + mail_tools,
                system_prompt=spec.system_prompt,
                max_turns=spec.max_turns,
                context=ContextManager(max_context_tokens=40_000),
                gate=gate,
                name=spec.name,
            )
            msgs = agent.invoke(full_prompt)
            board.complete(task.id, final_text(msgs))

    if not parallel or len(teammates) <= 1:
        # 单线程轮转推进（确定性调试友好）：每轮让各队友依次尝试认领当前就绪任务
        rounds = 0
        while not board.all_completed() and rounds < max_idle_polls:
            rounds += 1
            progressed = False
            for spec in teammates:
                task = board.claim_ready(spec.name)
                if task is None:
                    continue
                progressed = True
                unread = bus.drain(spec.name)
                mail_block = (
                    "\n收件箱未读消息：\n" + "\n".join(f"- 来自 {s}: {b}" for s, b in unread)
                    if unread
                    else ""
                )
                dep_block = board.dependency_context(task)
                full_prompt = "\n\n".join(
                    p for p in (f"# 任务 {task.id}: {task.title}", task.prompt, dep_block, mail_block) if p
                )
                agent = Agent(
                    model=spec.model,
                    tools=list(spec.tools) + bus.make_tools(spec.name, peer_names),
                    system_prompt=spec.system_prompt,
                    max_turns=spec.max_turns,
                    context=ContextManager(max_context_tokens=40_000),
                    gate=gate,
                    name=spec.name,
                )
                board.complete(task.id, final_text(agent.invoke(full_prompt)))
            if not progressed:
                break
    else:
        with ThreadPoolExecutor(max_workers=len(teammates)) as pool:
            futures = [pool.submit(_worker_loop, t) for t in teammates]
            for f in futures:
                f.result()

    return board.snapshot()
