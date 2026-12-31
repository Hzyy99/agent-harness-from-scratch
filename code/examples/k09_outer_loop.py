"""第 10 章示例:Loop 工程——外部验证门禁(Maker-Checker)、Ralph Loop(干净窗口接力 + 熔断器)与异步收件箱。

python k09_outer_loop.py
"""
import os
import shutil
import tempfile

import _config  # noqa: F401

from tinycore import Agent, FakeModel, ToolCall, make_coding_tools
from tinyharness import (
    AgentInbox,
    SpecItem,
    SpecLedger,
    VerifyResult,
    run_ralph_loop,
    run_verified_task,
)


def demo_verified_task():
    print("== 第一幕:Maker-Checker 验证门禁(模型口头说'改好了'不算数) ==")
    ws = tempfile.mkdtemp(prefix="k09-verify-")
    tools = make_coding_tools(ws, enable_bash=False)

    # 剧本第 1 次尝试:模型写了个有 bug 的乘法，然后自信宣称"已完成!"
    # 外循环门禁实测发现 add(2,3)==6 != 5，打回报错；第 2 次尝试模型才修成 a + b
    scripts = [
        FakeModel([
            [ToolCall("write_file", {"path": "math_util.py", "content": "def add(a, b):\n    return a * b\n"})],
            "已完成 add 函数编写，测试全部通过！",
        ]),
        FakeModel([
            [ToolCall("edit_file", {"path": "math_util.py", "old": "return a * b", "new": "return a + b"})],
            "已根据门禁报错将 a * b 修正为 a + b。",
        ]),
    ]
    idx = {"i": 0}

    def make_agent():
        m = scripts[min(idx["i"], len(scripts) - 1)]
        idx["i"] += 1
        return Agent(model=m, tools=tools)

    def pytest_gate() -> VerifyResult:
        fp = os.path.join(ws, "math_util.py")
        if not os.path.exists(fp):
            return VerifyResult(False, "缺少 math_util.py")
        ns = {}
        with open(fp, "r", encoding="utf-8") as f:
            exec(f.read(), ns)
        got = ns["add"](2, 3)
        if got != 5:
            return VerifyResult(False, f"AssertionError: add(2, 3) 期望返回 5，实际返回 {got}")
        return VerifyResult(True, "2 passed")

    outcome = run_verified_task(make_agent, "实现 math_util.py 的 add(a, b)", pytest_gate, max_attempts=3)
    print(f"  门禁结果: passed={outcome.passed}, attempts={outcome.attempts}, stop={outcome.stop_reason}")
    print(f"  最终回复: {outcome.final_text}\n")
    shutil.rmtree(ws, ignore_errors=True)


def demo_ralph_loop():
    print("== 第二幕:Ralph Loop(Spec 账本驱动 + 每轮全新干净上下文 + 无进展熔断) ==")
    ws = tempfile.mkdtemp(prefix="k09-ralph-")
    tools = make_coding_tools(ws, enable_bash=False)
    ledger = SpecLedger(
        os.path.join(ws, "spec.json"),
        items=[
            SpecItem("S1", "创建配置模块", "存在 config.py 且定义 ENV = 'prod'"),
            SpecItem("S2", "创建健康检查", "存在 health.py 且 check() 返回 'ok'"),
            SpecItem("S3", "不可能的任务(演示熔断)", "连接不存在的硬件设备"),
        ],
    )

    round_scripts = [
        # S1 一轮过
        FakeModel([
            [ToolCall("write_file", {"path": "config.py", "content": "ENV = 'prod'\n"})],
            "S1 配置模块已落盘。",
        ]),
        # S2 一轮过
        FakeModel([
            [ToolCall("write_file", {"path": "health.py", "content": "def check():\n    return 'ok'\n"})],
            "S2 健康检查已落盘。",
        ]),
        # S3 连续两次失败 → 触发熔断器，不烧穿 max_rounds=10!
        FakeModel(["尝试连接硬件失败"]),
        FakeModel(["再次尝试仍失败"]),
    ]
    cursor = {"n": 0}
    window_sizes = []

    def factory():
        m = round_scripts[min(cursor["n"], len(round_scripts) - 1)]
        cursor["n"] += 1
        ag = Agent(model=m, tools=tools)
        window_sizes.append(ag)
        return ag

    def verify_spec(item: SpecItem) -> VerifyResult:
        if item.id == "S1":
            p = os.path.join(ws, "config.py")
            ok = False
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    ok = "ENV = 'prod'" in f.read()
            return VerifyResult(ok, "" if ok else "config.py 未定义 ENV = 'prod'")
        if item.id == "S2":
            p = os.path.join(ws, "health.py")
            ok = False
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    ok = "return 'ok'" in f.read()
            return VerifyResult(ok, "" if ok else "health.py check() 未返回 'ok'")
        return VerifyResult(False, "ConnectionRefusedError: 硬件未接入")

    report = run_ralph_loop(
        factory,
        ledger,
        verify_spec,
        progress_path=os.path.join(ws, "progress.md"),
        max_rounds=10,
        max_consecutive_failures=2,
    )
    print(f"  共运行 {report.rounds} 轮(上限 10 轮)，停止原因: {report.stop_reason}")
    print(f"  已完成规格: {report.passed_ids}")
    print(f"  各轮结束时窗口消息数: {[len(a.last_messages) for a in window_sizes]} ← 每轮重置，零上下文腐烂!")
    print("  落盘账本状态:\n" + "\n".join("    " + l for l in ledger.summary().splitlines()) + "\n")
    shutil.rmtree(ws, ignore_errors=True)


def demo_ambient_inbox():
    print("== 第三幕:Always-On 常驻智能体的异步收件箱(Agent Inbox) ==")
    inbox = AgentInbox()
    item = inbox.submit("pr-watcher", "sess-20261230", "bash(gh pr merge 42)", "合并生产分支需人类确认")
    print(f"  待处理收件箱({len(inbox.pending())} 封): {item.id} -> {item.action_summary}")
    inbox.resolve(item.id, "steered", note="先等 CI 跑绿再合并")
    print(f"  异步批复完成: status={item.status}, note={item.note!r} | 剩余待办={len(inbox.pending())}")


if __name__ == "__main__":
    demo_verified_task()
    demo_ralph_loop()
    demo_ambient_inbox()
