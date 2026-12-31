"""Loop 工程 —— 外循环验证门禁、Spec 账本接力（Ralph Loop）与异步收件箱（第 10 章）。

内循环（``tinycore.loop``）靠 ``not ai.tool_calls`` 结束——那是**模型自己觉得干完了**。
2026 年无人值守 Agent 的第一定律是：**绝不单凭模型的自我宣告停机**。

本模块在内核外侧再套一层确定性的 **Outer Loop（自治验证闭环）**，由四个零件组成：
1. ``VerifyResult`` / ``run_verified_task``：Maker-Checker 分离——模型交卷后必须过外部
   确定性验证器（测试套件、类型检查、Linter、断言函数），不过就把失败证据打回继续改；
2. ``SpecItem`` / ``SpecLedger``：落盘在 ``spec.json`` 的结构化任务账本——记忆与进度不靠
   单个越滚越腐烂的长窗口，而靠外部不可挥发的规格契约；
3. ``run_ralph_loop``：Ralph Loop 范式——每轮挑一个待办项，开**全新的干净上下文窗口**执行，
   过门禁才勾账本，连续无进展自动触发**硬熔断（Circuit Breaker）**防死循环烧穿账单；
4. ``AgentInbox``：Always-On 常驻主动式 Agent 的异步审批收件箱——替代阻塞式 ``input()``。
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from tinycore.loop import Agent, final_text
from tinycore.messages import Messages, Usage


@dataclass
class VerifyResult:
    """外部客观验证门禁的裁决。"""

    passed: bool
    feedback: str = ""


@dataclass
class VerifiedRunOutcome:
    passed: bool
    attempts: int
    final_text: str
    stop_reason: str  # verified | max_attempts
    last_feedback: str = ""


def run_verified_task(
    agent_factory: Callable[[], Agent],
    prompt: str,
    verifier: Callable[[], VerifyResult],
    *,
    max_attempts: int = 3,
    keep_history: bool = True,
) -> VerifiedRunOutcome:
    """单任务 Maker-Checker 外循环：模型说停不算停，``verifier()`` 通过才算停。"""
    prior: Optional[Messages] = None
    current_prompt = prompt
    last_answer, last_feedback = "", ""

    for attempt in range(1, max_attempts + 1):
        agent = agent_factory()
        msgs = agent.invoke(current_prompt, prior_messages=prior if keep_history else None)
        last_answer = final_text(msgs)
        check = verifier()
        if check.passed:
            return VerifiedRunOutcome(
                passed=True,
                attempts=attempt,
                final_text=last_answer,
                stop_reason="verified",
                last_feedback=check.feedback,
            )
        last_feedback = check.feedback
        prior = msgs if keep_history else None
        current_prompt = (
            f"[验证门禁未通过 · 第 {attempt}/{max_attempts} 次尝试]\n"
            f"外部检查器反馈如下，请修复后再次验证，不要口头宣称完成：\n{check.feedback}"
        )

    return VerifiedRunOutcome(
        passed=False,
        attempts=max_attempts,
        final_text=last_answer,
        stop_reason="max_attempts",
        last_feedback=last_feedback,
    )


# ---------------------------------------------------------------------------
# Spec 账本与 Ralph Loop（干净上下文接力 + 熔断器）
# ---------------------------------------------------------------------------


@dataclass
class SpecItem:
    id: str
    title: str
    acceptance: str
    passed: bool = False
    attempts: int = 0
    last_error: str = ""


class SpecLedger:
    """落盘在 JSON 文件中的外部任务规格账本（跨会话唯一进度事实源）。"""

    def __init__(self, path: str, items: Optional[List[SpecItem]] = None) -> None:
        self.path = path
        if items is not None:
            self.items = list(items)
            self.save()
        elif os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.items = [SpecItem(**d) for d in raw]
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
        lines = [
            f"- [{'x' if x.passed else ' '}] {x.id}: {x.title}（验收: {x.acceptance}）"
            for x in self.items
        ]
        return "\n".join(lines)


@dataclass
class RalphLoopReport:
    completed: bool
    rounds: int
    stop_reason: str  # all_passed | circuit_broken | max_rounds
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
    """Ralph Loop：每轮开**全新的干净上下文窗口**攻坚一个 SpecItem，状态完全外置在账本与进度文件中。"""
    consecutive_failures = 0
    total_usage = Usage()
    rounds = 0

    while rounds < max_rounds:
        item = ledger.next_pending()
        if item is None:
            return RalphLoopReport(
                completed=True,
                rounds=rounds,
                stop_reason="all_passed",
                passed_ids=[x.id for x in ledger.items if x.passed],
                total_usage=total_usage,
            )

        rounds += 1
        item.attempts += 1
        progress_note = ""
        if progress_path and os.path.exists(progress_path):
            with open(progress_path, "r", encoding="utf-8") as f:
                progress_note = f.read().strip()[-2000:]

        brief = [
            "# 全局规格账本",
            ledger.summary(),
            f"\n# 本轮唯一目标：{item.id} · {item.title}",
            f"验收标准：{item.acceptance}",
        ]
        if progress_note:
            brief.append(f"\n# 前序轮次交接笔记\n{progress_note}")
        if item.last_error:
            brief.append(f"\n# 上次门禁失败原因（请针对性修复）\n{item.last_error}")

        # 关键：每轮新建 Agent，不传 prior_messages → 上下文永远干净，零 Context Rot
        agent = agent_factory()
        for e in agent.run("\n".join(brief)):
            if e.type == "run_end":
                u = e.data["usage"]
                total_usage += Usage(
                    u.get("input_tokens", 0),
                    u.get("output_tokens", 0),
                    u.get("cache_read_tokens", 0),
                    u.get("cache_write_tokens", 0),
                )

        verdict = verifier(item)
        if verdict.passed:
            item.passed = True
            item.last_error = ""
            consecutive_failures = 0
            ledger.save()
            if progress_path:
                with open(progress_path, "a", encoding="utf-8") as f:
                    f.write(f"- [轮 {rounds}] 完成 {item.id}: {final_text(agent.last_messages)[:120]}\n")
        else:
            item.last_error = verdict.feedback
            consecutive_failures += 1
            ledger.save()
            if consecutive_failures >= max_consecutive_failures:
                return RalphLoopReport(
                    completed=False,
                    rounds=rounds,
                    stop_reason="circuit_broken",
                    passed_ids=[x.id for x in ledger.items if x.passed],
                    total_usage=total_usage,
                )

    return RalphLoopReport(
        completed=ledger.all_passed(),
        rounds=rounds,
        stop_reason="all_passed" if ledger.all_passed() else "max_rounds",
        passed_ids=[x.id for x in ledger.items if x.passed],
        total_usage=total_usage,
    )


# ---------------------------------------------------------------------------
# Always-On Ambient Agent 的异步审批收件箱（Agent Inbox）
# ---------------------------------------------------------------------------


@dataclass
class InboxItem:
    id: str
    agent: str
    session_id: str
    action_summary: str
    reason: str
    status: str = "pending"  # pending | approved | rejected | steered
    note: str = ""
    ts: float = field(default_factory=time.time)


class AgentInbox:
    """后台常驻 Agent 的异步人工治理收件箱：替代阻塞终端的 ``input()``。"""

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
