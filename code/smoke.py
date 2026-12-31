"""全库零依赖回归测试与机制验收套件（对应第 4/7/8/9/13 章的 smoke.py）。

运行:
    python code/smoke.py
    python -m unittest discover -s code -p "smoke.py"

践行第 13 章评测方法论：**机制层用 FakeModel + 断言 100% 钉死（零 API 成本、毫秒级完成）**，
同时内置 ``evaluate_pass_hat_k`` 演示生产可靠性指标 ``pass^k``（连跑 k 次全过的概率）。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tinyagent import (  # noqa: E402
    AgentMiddleware,
    HumanApprovalMiddleware,
    PIIRedactionMiddleware,
    SummarizationMiddleware,
    create_agent,
)
from tinycore import (  # noqa: E402
    AIMessage,
    Agent,
    ContextManager,
    FakeModel,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
    build_repo_map,
    final_text,
    from_jsonable,
    make_coding_tools,
    make_tool_search,
    to_jsonable,
    tool,
)
from tinycore.models import _to_anthropic, _to_openai  # noqa: E402
from tinygraph import (  # noqa: E402
    END,
    START,
    Command,
    InMemorySaver,
    Send,
    SqliteSaver,
    StateGraph,
     add_reducer,
    entrypoint,
    interrupt,
    last_value,
    task,
)
from tinyharness import (  # noqa: E402
    ALLOW,
    DENY,
    AgentInbox,
    CredentialBroker,
    Harness,
    HarnessConfig,
    HookManager,
    HookResult,
    MCPServerStdio,
    MailboxBus,
    MemoryPyramid,
    PermissionPolicy,
    PermissionRule,
    SessionStore,
    SharedTaskBoard,
    SpecItem,
    SpecLedger,
    SubagentDef,
    TeammateDef,
    TeamTask,
    VerifyResult,
    WorkspaceSandbox,
    load_skills,
    make_skill_tool,
    make_task_tool,
    run_agent_team,
    run_ralph_loop,
    run_verified_task,
)
from tinyharness.hooks import PRE_TOOL_USE  # noqa: E402


def evaluate_pass_hat_k(trial_fn: Callable[[], bool], k: int = 5) -> tuple[float, float]:
    """计算 pass@k（至少成功 1 次）与生产可靠性指标 pass^k（连续 k 次全部成功的经验估计）。"""
    results = [bool(trial_fn()) for _ in range(k)]
    p = sum(results) / len(results)
    pass_at_k = 1.0 - (1.0 - p) ** k
    pass_hat_k = p ** k
    return pass_at_k, pass_hat_k


class TestTinyCore(unittest.TestCase):
    def test_message_roundtrip_preserves_ids_thinking_and_cache_usage(self):
        ai = AIMessage(
            content="查一下",
            tool_calls=[ToolCall("get_weather", {"city": "北京"}, id="tc_fixed")],
            usage=Usage(100, 20, cache_read_tokens=80, cache_write_tokens=10),
            thinking="先查北京天气",
            thinking_blocks=[{"type": "thinking", "thinking": "先查北京天气", "signature": "sig_123"}],
        )
        restored = from_jsonable(to_jsonable(ai))
        self.assertEqual(restored.tool_calls[0].id, "tc_fixed")
        self.assertEqual(restored.usage.cache_read_tokens, 80)
        self.assertEqual(restored.thinking, "先查北京天气")
        self.assertEqual(restored.thinking_blocks[0]["signature"], "sig_123")

    def test_anthropic_translation_merges_parallel_tool_results_and_thinking(self):
        msgs = [
            SystemMessage("sys"),
            HumanMessage("北京和上海天气"),
            AIMessage(
                content="",
                tool_calls=[ToolCall("w", {"c": "bj"}, "id1"), ToolCall("w", {"c": "sh"}, "id2")],
                thinking_blocks=[{"type": "thinking", "thinking": "并行查", "signature": "sig_ok"}],
            ),
            ToolMessage("5C", tool_call_id="id1", name="w"),
            ToolMessage("12C", tool_call_id="id2", name="w"),
            HumanMessage("顺便给穿衣建议"),  # 模拟 inject() 插话紧跟在 ToolMessage 之后
        ]
        sys_text, wire = _to_anthropic(msgs)
        self.assertEqual(sys_text, "sys")
        # 严格交替：user -> assistant -> user（两条 ToolMessage 与插话合并进同一条 user）
        self.assertEqual([m["role"] for m in wire], ["user", "assistant", "user"])
        self.assertEqual(wire[1]["content"][0]["type"], "thinking")
        self.assertEqual(wire[1]["content"][0]["signature"], "sig_ok")
        user_blocks = wire[2]["content"]
        self.assertEqual([b["type"] for b in user_blocks], ["tool_result", "tool_result", "text"])

    def test_openai_translation_preserves_reasoning_content(self):
        msgs = [
            HumanMessage("hi"),
            AIMessage(content="", tool_calls=[ToolCall("f", {}, "c1")], thinking="step by step"),
            ToolMessage("ok", tool_call_id="c1", name="f"),
        ]
        wire = _to_openai(msgs)
        self.assertEqual(wire[1]["reasoning_content"], "step by step")

    def test_tool_search_dynamic_unlock(self):
        @tool
        def secret_calc(x: int) -> int:
            """计算平方（延迟加载的扩展工具）。"""
            return x * x

        active: list = []
        active.append(make_tool_search([secret_calc], active))
        m = FakeModel([
            [ToolCall("search_tools", {"query": "secret_calc"})],
            [ToolCall("secret_calc", {"x": 7})],
            lambda msgs: f"结果={msgs[-1].content}",
        ])
        ag = Agent(model=m, tools=active)
        ag.invoke("算 7 的平方")
        self.assertEqual(final_text(ag.last_messages), "结果=49")

    def test_aci_syntax_diagnostics_and_repo_map(self):
        ws = tempfile.mkdtemp(prefix="smoke-aci-")
        try:
            tools = {t.name: t for t in make_coding_tools(ws, enable_bash=False)}
            bad = tools["write_file"].invoke({"path": "bad.py", "content": "def f(\n"})
            self.assertIn("ACI 语法诊断", bad)
            os.unlink(os.path.join(ws, "bad.py"))
            ok = tools["write_file"].invoke({"path": "good.py", "content": "def greet(name):\n    return name\n"})
            self.assertNotIn("ACI 语法诊断", ok)
            rmap = build_repo_map(ws)
            self.assertIn("def greet(name)", rmap)
            with self.assertRaises(PermissionError):
                tools["read_file"].invoke({"path": "../../outside.txt"})
        finally:
            shutil.rmtree(ws, ignore_errors=True)


class TestTinyHarness(unittest.TestCase):
    def test_permissions_newline_injection_and_file_path_rules(self):
        pol = PermissionPolicy(
            mode="accept_edits",
            rules=[
                PermissionRule("bash", "git *", ALLOW),
                PermissionRule("bash", "rm *", DENY),
                PermissionRule("write_file", "*.env", DENY),
            ],
        )
        # 多行注入绝不能命中 git * 白名单
        act_nl, _ = pol.check(ToolCall("bash", {"command": "git status\nrm -rf /"}))
        self.assertEqual(act_nl, "ask")
        # 变量展开绝不能命中白名单
        act_var, _ = pol.check(ToolCall("bash", {"command": "git $ evil"}))
        self.assertEqual(act_var, "ask")
        # 多参数 write_file 的 *.env 禁令必须命中（即使在 accept_edits 模式下也必须 DENY）
        act_env, _ = pol.check(ToolCall("write_file", {"path": "./.env", "content": "K=V"}))
        self.assertEqual(act_env, DENY)

    def test_hooks_relay_and_short_circuit(self):
        hooks = HookManager()
        hooks.register(
            PRE_TOOL_USE,
            lambda p: HookResult(replace_args={"command": p["call"].args["command"] + " --flag1"}),
            matcher="bash",
        )
        hooks.register(
            PRE_TOOL_USE,
            lambda p: HookResult(replace_args={"command": p["call"].args["command"] + " --flag2"}),
            matcher="bash",
        )
        gate = hooks.as_gate()
        rewritten = gate(ToolCall("bash", {"command": "run"}))
        self.assertEqual(rewritten.args["command"], "run --flag1 --flag2")

    def test_skills_progressive_disclosure(self):
        tmp = tempfile.mkdtemp(prefix="smoke-skill-")
        try:
            sd = os.path.join(tmp, "deploy")
            os.makedirs(sd)
            with open(os.path.join(sd, "SKILL.md"), "w", encoding="utf-8") as f:
                f.write("---\nname: deploy\ndescription: 部署规范\n---\n先跑 smoke.py")
            skills = load_skills(tmp)
            self.assertEqual(len(skills), 1)
            st = make_skill_tool(skills)
            self.assertIn("先跑 smoke.py", st.invoke({"name": "deploy"}))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_session_compaction_persistence_and_orphan_pruning(self):
        @tool
        def heavy(x: str) -> str:
            """返回长文本。"""
            return "X" * 3000

        tmp = tempfile.mkdtemp(prefix="smoke-sess-")
        try:
            store = SessionStore(tmp)
            s = store.create("s1")
            m = FakeModel([
                [ToolCall("heavy", {"x": "1"})],
                [ToolCall("heavy", {"x": "2"})],
                "已读两份材料摘要",
                "回答完毕",
            ])
            ag = Agent(model=m, tools=[heavy], context=ContextManager(max_context_tokens=1000, keep_recent=2))
            for _ in s.record(ag.run("开始")):
                pass
            # 重放应从压缩点起算，而不是把压缩前的全量消息全部复活
            replayed = s.messages()
            self.assertEqual(len(replayed), len(ag.last_messages))
            self.assertIn("[前情提要", replayed[0].content)

            # 注入孤儿 ToolMessage，重放时必须被安全修剪
            s2 = store.create("orphan")
            from tinycore import Event
            from tinycore import events as ev

            s2.append(Event(ev.TOOL_RESULT, {"message": ToolMessage("bad", tool_call_id="ghost", name="x")}))
            self.assertEqual(s2.messages(), [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_subagent_does_not_clobber_parent_bound_tools(self):
        @tool
        def parent_tool() -> str:
            """父专属工具。"""
            return "parent_ok"

        @tool
        def sub_tool() -> str:
            """子专属工具。"""
            return "sub_ok"

        seen_after_sub = []

        def check_turn(msgs):
            # 此时父代理进入第 2 轮，其绑定的工具仍应包含 parent_tool
            return "ok"

        shared_model = FakeModel([
            [ToolCall("task", {"agent": "sub", "prompt": "go"})],
            "sub_done",
            [ToolCall("parent_tool", {})],
            check_turn,
        ])
        sub = SubagentDef("sub", "子代理", "sys", tools=[sub_tool], model=None)
        t_tool = make_task_tool([sub], shared_model)
        parent = Agent(model=shared_model, tools=[parent_tool, t_tool])
        msgs = parent.invoke("start")
        tool_outputs = [m.content for m in msgs if m.role == "tool"]
        self.assertEqual(tool_outputs, ["sub_done", "parent_ok"])
        del seen_after_sub

    def test_mcp_parallel_thread_safety_and_harness_end_to_end(self):
        demo_srv = os.path.join(os.path.dirname(__file__), "examples", "mcp_demo_server.py")
        ws = tempfile.mkdtemp(prefix="smoke-harness-")
        sess_dir = tempfile.mkdtemp(prefix="smoke-hsess-")
        srv = MCPServerStdio([sys.executable, demo_srv], name="demo")
        try:
            m = FakeModel([
                # 同一轮并行发 2 个 MCP 调用 + 1 个写文件调用，验证线程锁不丢包不死锁
                [
                    ToolCall("mcp__demo__add", {"a": 10, "b": 32}),
                    ToolCall("mcp__demo__echo", {"text": "你好UTF8"}),
                    ToolCall("write_file", {"path": "out.txt", "content": "42"}),
                ],
                lambda msgs: "|".join(x.content for x in msgs if x.role == "tool"),
            ])
            h = Harness(
                HarnessConfig(
                    model=m,
                    workspace=ws,
                    session_root=sess_dir,
                    permission_mode="yolo",
                    mcp_servers=[srv],
                    enable_bash=False,
                )
            )
            events = list(h.run("并行测试"))
            end_ev = [e for e in events if e.type == "run_end"][0]
            self.assertIn("42|你好UTF8|", end_ev.data["final_text"])
            self.assertTrue(os.path.exists(os.path.join(ws, "out.txt")))
            h.close()
        finally:
            srv.close()
            shutil.rmtree(ws, ignore_errors=True)
            shutil.rmtree(sess_dir, ignore_errors=True)

    def test_outer_loop_sandbox_broker_dream_and_teams(self):
        # 1) 验证门禁 + Ralph 熔断
        attempts = {"n": 0}
        out = run_verified_task(
            lambda: Agent(model=FakeModel(["ok"])),
            "go",
            lambda: (
                attempts.__setitem__("n", attempts["n"] + 1)
                or VerifyResult(attempts["n"] >= 2, "第一次故意不过")
            ),
        )
        self.assertTrue(out.passed)
        self.assertEqual(out.attempts, 2)

        tmp = tempfile.mkdtemp(prefix="smoke-2026-")
        try:
            ledger = SpecLedger(os.path.join(tmp, "spec.json"), [SpecItem("1", "t", "a")])
            rep = run_ralph_loop(
                lambda: Agent(model=FakeModel(["fail"])),
                ledger,
                lambda _it: VerifyResult(False, "still broken"),
                max_rounds=5,
                max_consecutive_failures=2,
            )
            self.assertEqual(rep.stop_reason, "circuit_broken")
            self.assertEqual(rep.rounds, 2)

            # 2) 沙箱快照回滚 + 零凭据网关
            sb_ws = os.path.join(tmp, "ws")
            os.makedirs(sb_ws)
            with open(os.path.join(sb_ws, "a.txt"), "w", encoding="utf-8") as f:
                f.write("clean")
            sb = WorkspaceSandbox(sb_ws, enable_bash=False)
            sid = sb.snapshot()
            sb.execute("write_file", {"path": "a.txt", "content": "dirty"})
            sb.restore(sid)
            with open(os.path.join(sb_ws, "a.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "clean")
            sb.close()

            broker = CredentialBroker(["api.safe.com"], transport=lambda m, u, h, b: h["Authorization"])
            broker.register_secret("tok", "SECRET_XYZ")
            with self.assertRaises(PermissionError):
                broker.request("tok", "https://evil.com/x")
            self.assertEqual(broker.request("tok", "https://api.safe.com/v1"), "Bearer [REDACTED:tok]")

            # 3) Dreaming 四层记忆原子整合
            pyr = MemoryPyramid(os.path.join(tmp, "mem"))
            pyr.add_note("port", "9090")
            drep = pyr.dream(FakeModel(["- 端口: 9090"]))
            self.assertTrue(drep.updated)
            self.assertIn("9090", pyr.read_index())

            # 4) Agent Teams 任务板 + 邮箱 + Inbox
            board = SharedTaskBoard([
                TeamTask("a", "stepA", "do A", assignee="w1"),
                TeamTask("b", "stepB", "do B", deps=("a",), assignee="w2"),
            ])
            bus = MailboxBus()
            res = run_agent_team(
                [
                    TeammateDef("w1", "s", FakeModel([[ToolCall("send_mail", {"to": "w2", "message": "hi"})], "A_OK"])),
                    TeammateDef("w2", "s", FakeModel([lambda msgs: "B_OK:" + str("hi" in msgs[-1].content)])),
                ],
                board,
                bus,
                parallel=False,
            )
            self.assertEqual([t.result for t in res], ["A_OK", "B_OK:True"])

            inbox = AgentInbox()
            item = inbox.submit("ag", "s1", "deploy", "prod")
            inbox.resolve(item.id, "approved")
            self.assertEqual(len(inbox.pending()), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestTinyGraphAndAgent(unittest.TestCase):
    def test_sqlite_time_travel_send_command_and_functional_api(self):
        tmp = tempfile.mkdtemp(prefix="smoke-graph-")
        try:
            db = os.path.join(tmp, "cp.sqlite")
            saver = SqliteSaver(db)
            g = StateGraph({"count": last_value, "items": add_reducer})
            g.add_node("inc", lambda s: {"count": (s["count"] or 0) + 1, "items": [f"s{(s['count'] or 0) + 1}"]})
            g.add_edge(START, "inc")
            g.add_conditional_edges("inc", lambda s: "inc" if s["count"] < 3 else END)
            app = g.compile(checkpointer=saver)
            cfg = {"configurable": {"thread_id": "t1"}}
            final = app.invoke({"count": 0, "items": []}, cfg)
            self.assertEqual(final["count"], 3)

            # 真·时间旅行：从 count==1 的历史检查点恢复续跑，重新走到 3
            cp1 = [c for c in app.get_state_history(cfg) if c.channel_values["count"] == 1][0]
            replayed = app.invoke(None, {"configurable": {"thread_id": "t1", "checkpoint_id": cp1.checkpoint_id}})
            self.assertEqual(replayed["count"], 3)
            self.assertEqual(replayed["items"], ["s1", "s2", "s3"])
            saver.conn.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        # Send 动态 Map-Reduce + Command(goto)
        g2 = StateGraph({"nums": last_value, "sq": add_reducer})
        g2.add_node("start_node", lambda s: Command(goto=[Send("worker", {"x": n}) for n in s["nums"]]))
        g2.add_node("worker", lambda s: {"sq": [s["x"] * s["x"]]})
        g2.add_edge(START, "start_node")
        g2.add_edge("worker", END)
        r2 = g2.compile().invoke({"nums": [2, 3, 4], "sq": []})
        self.assertEqual(r2["sq"], [4, 9, 16])

        # Functional API: @task 副作用在 interrupt 重放时不重复执行
        side_effects = {"n": 0}

        @task
        def step_one(v: int) -> int:
            side_effects["n"] += 1
            return v + 10

        @entrypoint(checkpointer=InMemorySaver())
        def wf(x: int) -> int:
            y = step_one(x)
            ok = interrupt("continue?")
            return y if ok else -1

        fcfg = {"configurable": {"thread_id": "f1"}}
        self.assertEqual(wf.invoke(5, fcfg), {"__interrupt__": "continue?"})
        self.assertEqual(wf.invoke(Command(resume=True), fcfg), 15)
        self.assertEqual(side_effects["n"], 1)

    def test_tinyagent_stream_middlewares_and_unknown_tool_safety(self):
        from tinygraph.messages import AIMessage as GAIMessage, HumanMessage as GHumanMessage, ToolCall as GToolCall
        from tinygraph.models import BaseChatModel as GBaseModel

        events_log: list[str] = []

        class SpyMW(AgentMiddleware):
            def before_agent(self, state):
                events_log.append("before_agent")
                return state

            def after_agent(self, state):
                events_log.append("after_agent")
                return state

        class StubGModel(GBaseModel):
            def __init__(self):
                self.turn = 0

            def invoke(self, messages):
                self.turn += 1
                if self.turn == 1:
                    return GAIMessage(content="", tool_calls=[GToolCall("nonexistent_tool", {})])
                return GAIMessage(content="handled:" + messages[-1].content[:10])

        ag = create_agent(
            model=StubGModel(),
            tools=[],
            middleware=[SpyMW(), PIIRedactionMiddleware(), SummarizationMiddleware(), HumanApprovalMiddleware([], lambda c: True)],
        )
        chunks = list(ag.stream({"messages": [GHumanMessage("hi")]}))
        self.assertTrue(len(chunks) >= 2)
        self.assertEqual(events_log, ["before_agent", "after_agent"])


class TestEvalMetrics(unittest.TestCase):
    def test_pass_at_k_vs_pass_hat_k(self):
        at_k, hat_k = evaluate_pass_hat_k(lambda: True, k=4)
        self.assertEqual((at_k, hat_k), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
