"""中断与动态跳转原语 —— 对应 LangGraph 1.x 的 interrupt() 与 Command（R4、R7 章）。

关键点：
1. 中断不是"挂起一个还在跑的进程"，而是"抛异常→存档→退出"。恢复时从检查点重建状态、
   重跑被中断的节点——但这次 ``interrupt()`` 按序返回外部注入的 ``resume`` 值。
2. ``Command`` 同时承担两种职责（与真实 LangGraph 1.x 一致）：
   - 作为外部输入 ``app.invoke(Command(resume=x), config)``：从中断处恢复；
   - 作为节点返回值 ``return Command(update={...}, goto="next_node")``：
     **无边动态路由（Edgeless Graph）**——一次完成状态更新与跳转，无需预先画死条件边。
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Union

_UNSET = object()


class GraphInterrupt(Exception):
    """节点内调用 interrupt() 时抛出的异常,被引擎捕获 → 存档并停下。"""

    def __init__(self, value: Any) -> None:
        super().__init__("graph interrupted")
        self.value = value


# 线程局部恢复上下文：支持传入 None、支持同一节点顺序多次 interrupt（传入列表或累积历史），
# 并由引擎在 finally 中清理，杜绝跨会话/跨线程串台。
_LOCAL = threading.local()


def set_resume(value: Any) -> None:
    _LOCAL.value = value
    _LOCAL.consumed = False


def clear_resume() -> None:
    _LOCAL.value = _UNSET
    _LOCAL.consumed = True


def interrupt(value: Any) -> Any:
    """在节点中调用:暂停图,把 value 抛给外部(如等待人审批)。

    - 首次执行该节点:没有 resume 值 → 抛 GraphInterrupt,引擎存档并停下。
    - 携带 resume 恢复后重跑该节点:返回外部注入的 resume 值,继续往下执行。
    """
    cur = getattr(_LOCAL, "value", _UNSET)
    consumed = getattr(_LOCAL, "consumed", True)
    if cur is not _UNSET and not consumed:
        _LOCAL.consumed = True
        return cur
    raise GraphInterrupt(value)


class Command:
    """控制流与状态合一指令（对应 ``langgraph.types.Command``）。

    - ``Command(resume=x)``：带着值 ``x`` 从中断处继续；
    - ``Command(update={...}, goto="node_b")``：在节点内直接返回状态增量并指定下一跳节点。
    """

    def __init__(
        self,
        resume: Any = _UNSET,
        *,
        update: Optional[Dict[str, Any]] = None,
        goto: Optional[Union[str, List[Any]]] = None,
    ) -> None:
        self.resume = resume
        self.update = update
        self.goto = goto

    @property
    def has_resume(self) -> bool:
        return self.resume is not _UNSET

