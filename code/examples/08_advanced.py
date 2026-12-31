"""第 8 章示例:进阶 —— 多智能体(supervisor)与长期记忆(store)。

  示例 A:子图即节点 —— 一个 supervisor 图把任务分派给两个子 Agent。
  示例 B:长期记忆 Store —— 跨 thread 共享的记忆(区别于 thread 内的检查点)。

运行:  python 08_advanced.py   (无需 API key)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tinygraph.channels import add_reducer, last_value
from tinygraph.checkpoint import InMemorySaver
from tinygraph.func import entrypoint, task
from tinygraph.graph import END, START, Send, StateGraph
from tinygraph.interrupt import Command, interrupt


# ===========================================================================
# 示例 A:多智能体 supervisor(子图作为节点)
# ===========================================================================
def demo_supervisor():
    print("=== 示例 A:supervisor 多智能体 ===")
    # 关键洞察:一个 Agent 本身就是一张图;把它当作【另一张图的节点】,
    # 就得到多智能体。这里 supervisor 根据关键词路由到 "天气专家" 或 "数学专家"。
    schema = {"query": last_value, "answer": last_value, "route": last_value}

    def supervisor(state):
        q = state["query"]
        route = "weather" if "天气" in q else "math"
        return {"route": route}

    def weather_agent(state):
        # 真实场景这里会是 create_agent(...).invoke(...);简化为直接处理
        return {"answer": f"[天气专家] 关于「{state['query']}」:今天晴,25°C。"}

    def math_agent(state):
        return {"answer": f"[数学专家] 关于「{state['query']}」:答案是 42。"}

    g = StateGraph(schema)
    g.add_node("supervisor", supervisor)
    g.add_node("weather", weather_agent)
    g.add_node("math", math_agent)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["route"],
                            {"weather": "weather", "math": "math"})
    g.add_edge("weather", END)
    g.add_edge("math", END)
    app = g.compile()

    for q in ["北京今天天气怎么样?", "帮我算个数"]:
        result = app.invoke({"query": q, "answer": "", "route": ""})
        print(f"  问:{q}\n  答:{result['answer']}")
    print()


# ===========================================================================
# 示例 B:长期记忆 Store(跨 thread)
# ===========================================================================
class InMemoryStore:
    """跨 thread 的长期记忆。对比检查点(thread 内短期状态),Store 用
    (namespace, key) 寻址,可跨会话共享 —— 比如 "用户画像"。"""

    def __init__(self):
        self._data = {}

    def put(self, namespace, key, value):
        self._data[(namespace, key)] = value

    def get(self, namespace, key):
        return self._data.get((namespace, key))

    def search(self, namespace):
        return {k[1]: v for k, v in self._data.items() if k[0] == namespace}


def demo_store():
    print("=== 示例 B:长期记忆 Store ===")
    store = InMemoryStore()
    ns = ("user", "alice")     # 命名空间:用户 alice 的记忆

    # 会话1(thread-1):记住用户偏好
    store.put(ns, "language", "中文")
    store.put(ns, "style", "简洁")
    print("  会话1 写入偏好:", store.search(ns))

    # 会话2(thread-2,完全不同的对话):仍能读到 alice 的长期偏好
    pref = store.get(ns, "language")
    print(f"  会话2 读到 alice 的语言偏好:{pref}(跨 thread 共享)\n")


# ===========================================================================
# 示例 C:Send 动态 Map-Reduce 扇出(运行时才决定并行开几个分支)
# ===========================================================================
def demo_send_map_reduce():
    print("=== 示例 C:Send 动态 Map-Reduce 扇出 ===")
    g = StateGraph({"topics": last_value, "reports": add_reducer})
    g.add_node("plan", lambda s: {"topics": s["topics"]})
    g.add_node("research_one", lambda s: {"reports": [f"《{s['topic']}》调研完毕"]})
    g.add_edge(START, "plan")
    g.add_conditional_edges(
        "plan",
        lambda s: [Send("research_one", {"topic": t}) for t in s["topics"]],
    )
    g.add_edge("research_one", END)
    res = g.compile().invoke({"topics": ["MCP协议", "Loop工程", "脑手分离"], "reports": []})
    print("  动态扇出归并结果:", res["reports"], "\n")


# ===========================================================================
# 示例 D:Command(update, goto) 无边动态路由(Edgeless Handoff)
# ===========================================================================
def demo_command_edgeless():
    print("=== 示例 D:Command(update, goto) 无边动态路由 ===")
    g = StateGraph({"text": last_value, "trail": add_reducer})
    g.add_node(
        "triage",
        lambda s: Command(
            update={"trail": ["triage"]},
            goto="urgent" if "故障" in s["text"] else "normal",
        ),
    )
    g.add_node("urgent", lambda s: Command(update={"trail": ["urgent_oncall"]}, goto=END))
    g.add_node("normal", lambda s: Command(update={"trail": ["normal_reply"]}, goto=END))
    g.add_edge(START, "triage")  # 无需给 triage 预画任何条件边!
    res = g.compile().invoke({"text": "线上数据库故障!", "trail": []})
    print("  无边跳转轨迹:", res["trail"], "\n")


# ===========================================================================
# 示例 E:Functional API (@entrypoint + @task 过程式持久执行)
# ===========================================================================
def demo_functional_api():
    print("=== 示例 E:@entrypoint + @task 函数式持久执行 ===")
    calls = {"charge": 0}

    @task
    def prepare_order(item: str) -> dict:
        calls["charge"] += 1
        return {"item": item, "tx": "tx-001"}

    @entrypoint(checkpointer=InMemorySaver())
    def checkout_flow(item: str):
        order = prepare_order(item)              # 首次执行会缓存；中断重跑时自动跳过!
        ok = interrupt(f"确认支付 {order}?")
        return f"完成:{order['tx']}" if ok == "yes" else "已取消"

    cfg = {"configurable": {"thread_id": "order-1"}}
    paused = checkout_flow.invoke("机械键盘", cfg)
    print("  首次运行暂停:", paused, "| prepare_order 执行次数:", calls["charge"])
    done = checkout_flow.invoke(Command(resume="yes"), cfg)
    print("  恢复后结果:", done, "| prepare_order 总执行次数:", calls["charge"], "(未重复执行!)\n")


# ===========================================================================
# 示例 F:Context Graph(带有效期与作用域的决策图谱，防止误用过期先例)
# ===========================================================================
class SimpleContextGraph:
    """最小上下文图谱：边带生效时间窗与区域作用域，查询时自动过滤失效决策先例。"""

    def __init__(self):
        self.edges = []  # (src, rel, dst, scope, valid_until_year)

    def add_rule(self, src, rel, dst, *, scope="*", valid_until=9999):
        self.edges.append((src, rel, dst, scope, valid_until))

    def query_valid(self, src, *, scope, current_year):
        return [
            (rel, dst)
            for s, rel, dst, sc, until in self.edges
            if s == src and (sc in ("*", scope)) and until >= current_year
        ]


def demo_context_graph():
    print("=== 示例 F:Context Graph(时序与作用域感知的上下文图谱) ===")
    cg = SimpleContextGraph()
    cg.add_rule("退款审批", "免审额度", "500元(促销特批)", scope="CN", valid_until=2025)
    cg.add_rule("退款审批", "免审额度", "100元(常规制度)", scope="CN", valid_until=2027)
    cg.add_rule("退款审批", "免审额度", "50美元", scope="US", valid_until=2027)
    valid = cg.query_valid("退款审批", scope="CN", current_year=2026)
    print("  2026 年 CN 区有效规则(自动剔除 2025 过期特批与 US 规则):", valid)


if __name__ == "__main__":
    demo_supervisor()
    demo_store()
    demo_send_map_reduce()
    demo_command_edgeless()
    demo_functional_api()
    demo_context_graph()
