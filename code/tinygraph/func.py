"""Functional API（@entrypoint + @task）—— 不画图的过程式持久执行（对应 LangGraph 1.x langgraph.func，R7 章）。

痛点：有时业务逻辑只是几行自然的 Python ``if / for``，为了拿"崩溃恢复 + 已完成步骤不重做 + interrupt()"
被迫把函数拆成一堆图节点和条件边，心智负担太重。

解法（与 Temporal / LangGraph Functional API 同源）：
- ``@entrypoint(checkpointer=...)`` 标记顶层工作流函数；崩溃或 ``interrupt()`` 后恢复时，
  函数**从头重跑**；
- ``@task`` 标记有副作用或昂贵的原子步骤（调 API、扣款、写库）；工作流执行过程中，
  每个 ``@task`` 按调用序号记入当前 ``thread_id`` 的检查点缓存——重跑时遇到已完成的 ``@task``
  **直接返回缓存结果，绝不重复执行副作用**。
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional

from .checkpoint import BaseCheckpointSaver, Checkpoint, InMemorySaver, new_checkpoint_id
from .interrupt import Command, GraphInterrupt, clear_resume, set_resume
from .messages import revive

_FUNC_CTX = threading.local()


def task(fn: Callable[..., Any]) -> Callable[..., Any]:
    """将普通函数包装为可持久化缓存的原子任务（重放时若已有结果则直接跳过执行）。"""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        ctx = getattr(_FUNC_CTX, "active", None)
        if ctx is None:
            return fn(*args, **kwargs)  # 不在 entrypoint 内时退化为普通函数调用
        idx = ctx["counter"]
        ctx["counter"] += 1
        key = f"{fn.__name__}:{idx}"
        if key in ctx["cache"]:
            return ctx["cache"][key]
        result = fn(*args, **kwargs)
        ctx["cache"][key] = result
        ctx["persist"]()
        return result

    wrapper.__name__ = fn.__name__
    return wrapper


class CompiledEntrypoint:
    def __init__(self, fn: Callable[[Any], Any], checkpointer: Optional[BaseCheckpointSaver]) -> None:
        self.fn = fn
        self.checkpointer = checkpointer or InMemorySaver()

    def invoke(self, input: Any, config: Optional[Dict[str, Any]] = None) -> Any:
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id", "__default__")
        prior = self.checkpointer.get(thread_id)

        if isinstance(input, Command):
            if input.has_resume:
                set_resume(input.resume)
            if prior is None:
                raise ValueError(f"thread {thread_id} 没有可恢复的检查点")
            seed_input = revive(prior.channel_values.get("__input__"))
            cache: Dict[str, Any] = dict(revive(prior.channel_values.get("__tasks__", {})))
            parent_id = prior.checkpoint_id
            step = prior.step
        elif input is None:
            if prior is None:
                raise ValueError(f"thread {thread_id} 没有可恢复的检查点")
            if not prior.next_nodes:
                return revive(prior.channel_values.get("__result__"))
            seed_input = revive(prior.channel_values.get("__input__"))
            cache = dict(revive(prior.channel_values.get("__tasks__", {})))
            parent_id = prior.checkpoint_id
            step = prior.step
        else:
            seed_input = input
            cache = {}
            parent_id = prior.checkpoint_id if prior else None
            step = 0

        state_holder = {"parent_id": parent_id, "step": step}

        def _persist(done: bool = False, result: Any = None) -> None:
            state_holder["step"] += 1
            cp = Checkpoint(
                thread_id=thread_id,
                checkpoint_id=new_checkpoint_id(),
                channel_values={
                    "__input__": seed_input,
                    "__tasks__": dict(cache),
                    "__result__": result,
                },
                channel_versions={"__tasks__": state_holder["step"]},
                next_nodes=[] if done else [self.fn.__name__],
                parent_id=state_holder["parent_id"],
                step=state_holder["step"],
            )
            self.checkpointer.put(cp)
            state_holder["parent_id"] = cp.checkpoint_id

        prev_ctx = getattr(_FUNC_CTX, "active", None)
        _FUNC_CTX.active = {"counter": 0, "cache": cache, "persist": _persist}
        try:
            out = self.fn(seed_input)
            _persist(done=True, result=out)
            return out
        except GraphInterrupt as gi:
            _persist(done=False)
            return {"__interrupt__": gi.value}
        finally:
            _FUNC_CTX.active = prev_ctx
            clear_resume()


def entrypoint(checkpointer: Optional[BaseCheckpointSaver] = None) -> Callable[[Callable[[Any], Any]], CompiledEntrypoint]:
    """装饰器：把普通 Python 函数编译成支持 ``@task`` 缓存重放与 ``interrupt()`` 的持久工作流。"""

    def decorate(fn: Callable[[Any], Any]) -> CompiledEntrypoint:
        return CompiledEntrypoint(fn, checkpointer)

    return decorate
