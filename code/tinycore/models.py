"""模型接口层（L0）—— provider 无关的统一契约 + 三种实现（第 1、4 章）。

契约只有两个方法：
- ``invoke(messages) -> AIMessage``           一次拿全量
- ``stream(messages) -> 迭代器``               先逐段吐 ``str`` 文本增量，
                                              **最后一项**是完整的 ``AIMessage``

三种实现：
- ``AnthropicChatModel``   Anthropic 原生 API（tool_use / tool_result blocks）
- ``OpenAIChatModel``      任何 OpenAI 兼容服务（OpenAI / DeepSeek / Qwen / Kimi / vLLM）
- ``FakeModel``            照剧本出牌的桩模型：离线跑通全部示例与测试，
                           也是理解"模型在循环里扮演什么角色"的最好教具

``init_chat_model("provider:model")`` 一行切换 provider；
``get_model()`` 从环境变量 ``TINYAGENT_MODEL`` 读取（沿用全书契约）。
"""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Callable, Dict, Iterator, List, Sequence, Tuple, Union

from .messages import (
    AIMessage,
    HumanMessage,
    Messages,
    SystemMessage,
    ToolCall,
    ToolMessage,
    Usage,
)
from .tools import Tool

StreamItem = Union[str, AIMessage]  # 文本增量……最后一项是完整消息


class BaseChatModel:
    """所有聊天模型的统一接口。上层（循环、harness）只依赖这几个方法。"""

    def bind_tools(self, tools: Sequence[Tool]) -> "BaseChatModel":
        """返回绑定了指定工具集的新视图（浅拷贝），不原地修改共享模型实例。"""
        bound = copy.copy(self)
        bound._tools = list(tools)
        return bound

    def invoke(self, messages: Messages) -> AIMessage:
        raise NotImplementedError

    def stream(self, messages: Messages) -> Iterator[StreamItem]:
        """默认实现：不支持流式的模型退化为"一次性吐全文"。

        这保证了**任何**模型（包括 FakeModel）都能被流式消费者驱动——
        消费者的写法永远是"循环收增量，最后一项当结果"。
        """
        ai = self.invoke(messages)
        if ai.content:
            yield ai.content
        yield ai

    @property
    def _bound_tools(self) -> List[Tool]:
        return getattr(self, "_tools", [])


# ===========================================================================
# FakeModel：照剧本出牌的桩模型
# ===========================================================================


class FakeModel(BaseChatModel):
    """按剧本依次返回响应，用于离线示例、测试与教学。

    剧本元素可以是：
    - ``str``                       → 纯文本回答
    - ``AIMessage``                 → 原样返回（可带 tool_calls）
    - ``list[ToolCall]``            → 一条只带工具调用的 AIMessage
    - ``callable(messages) -> 上述`` → 按当轮输入动态决定（写断言/复读机都靠它）

    剧本耗尽后固定回答 "(剧本已结束)"——循环因此必然终止。
    """

    def __init__(self, script: Sequence[Any] = ()) -> None:
        self.script = list(script)
        self.calls: List[Messages] = []  # 记录每轮实际收到的消息，测试用
        self._tools: List[Tool] = []

    def invoke(self, messages: Messages) -> AIMessage:
        self.calls.append(list(messages))
        item = self.script.pop(0) if self.script else "(剧本已结束)"
        if callable(item):
            item = item(messages)
        if isinstance(item, AIMessage):
            ai = item
        elif isinstance(item, list):
            ai = AIMessage(content="", tool_calls=item)
        else:
            ai = AIMessage(content=str(item))
        if not ai.stop_reason:
            ai.stop_reason = "tool_use" if ai.tool_calls else "end_turn"
        # 用量按字符数粗估，让预算/压缩逻辑离线也能被触发
        est_in = sum(len(m.content or "") for m in messages) // 4
        ai.usage = Usage(input_tokens=est_in, output_tokens=len(ai.content) // 4)
        return ai


# ===========================================================================
# Anthropic 实现
# ===========================================================================
#
# 三处与 OpenAI 的格式差异（第 1 章详解）：
#   1. system 是 create() 的独立参数，不是一条消息；
#   2. 工具调用是 assistant 消息里的 tool_use content block；
#   3. 工具结果是 user 消息里的 tool_result block（没有独立 "tool" 角色）。


def _append_anthropic_user_block(
    out: List[Dict[str, Any]], block: Dict[str, Any], *, is_tool_result: bool = False
) -> None:
    """将 user 侧内容块并入 Anthropic 消息列表。

    Anthropic Messages API 有两条严格约束：
    1. 角色必须 user / assistant 严格交替，不能出现连续两条 user 消息；
    2. 同一轮并行工具调用的所有 tool_result 必须合并在紧随其后的**同一条** user 消息中，
       且全部排在该消息的任何 text 块之前。
    """
    if out and out[-1]["role"] == "user":
        prev = out[-1]["content"]
        if isinstance(prev, str):
            blocks: List[Dict[str, Any]] = (
                [{"type": "text", "text": prev}] if prev else []
            )
        else:
            blocks = list(prev)
        if is_tool_result:
            idx = 0
            while idx < len(blocks) and blocks[idx].get("type") == "tool_result":
                idx += 1
            blocks.insert(idx, block)
        else:
            blocks.append(block)
        out[-1]["content"] = blocks
    else:
        if is_tool_result:
            out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": block["text"]})


def _to_anthropic(messages: Messages) -> Tuple[str, List[Dict[str, Any]]]:
    system_text = ""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            system_text += ("\n" if system_text else "") + m.content
        elif isinstance(m, HumanMessage):
            _append_anthropic_user_block(
                out, {"type": "text", "text": m.content}, is_tool_result=False
            )
        elif isinstance(m, AIMessage):
            blocks: List[Dict[str, Any]] = [dict(b) for b in m.thinking_blocks]
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for c in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                )
            out.append({"role": "assistant", "content": blocks or m.content})
        elif isinstance(m, ToolMessage):
            _append_anthropic_user_block(
                out,
                {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                    "is_error": m.is_error,
                },
                is_tool_result=True,
            )
    return system_text, out


class AnthropicChatModel(BaseChatModel):
    """Anthropic 原生 API（``pip install anthropic`` + ``ANTHROPIC_API_KEY``）。"""

    def __init__(
        self,
        model: str = "claude-sonnet-5",
        max_tokens: int = 4096,
        api_key: str | None = None,
        enable_caching: bool = True,
        **kwargs: Any,
    ) -> None:
        import anthropic  # 延迟导入：没装也不影响其他实现

        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.model = model
        self.max_tokens = max_tokens
        self.enable_caching = enable_caching
        self.kwargs = kwargs
        self._tools: List[Tool] = []

    def _params(self, messages: Messages) -> Dict[str, Any]:
        system_text, msgs = _to_anthropic(messages)
        tools_param = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in self._bound_tools
        ]
        # 前缀缓存断点（tools → system → 最新历史锚点，最多用 3 个断点，兼容 anthropic>=0.40）
        if self.enable_caching:
            if tools_param:
                tools_param[-1] = {
                    **tools_param[-1],
                    "cache_control": {"type": "ephemeral"},
                }
            if msgs:
                last_msg = dict(msgs[-1])
                c = last_msg.get("content")
                if isinstance(c, str) and c:
                    last_msg["content"] = [
                        {"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}
                    ]
                    msgs[-1] = last_msg
                elif isinstance(c, list) and c:
                    blocks = [dict(b) for b in c]
                    blocks[-1]["cache_control"] = {"type": "ephemeral"}
                    last_msg["content"] = blocks
                    msgs[-1] = last_msg

        p: Dict[str, Any] = dict(
            model=self.model, max_tokens=self.max_tokens, messages=msgs, **self.kwargs
        )
        if system_text:
            if self.enable_caching:
                p["system"] = [
                    {
                        "type": "text",
                        "text": system_text,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            else:
                p["system"] = system_text
        if tools_param:
            p["tools"] = tools_param
        return p

    @staticmethod
    def _from_response(resp: Any) -> AIMessage:
        text, thinking = "", ""
        thinking_blocks: List[Dict[str, Any]] = []
        tool_calls: List[ToolCall] = []
        for block in resp.content:
            btype = getattr(block, "type", "")
            if btype == "text":
                text += block.text
            elif btype == "tool_use":
                tool_calls.append(ToolCall(block.name, dict(block.input), block.id))
            elif btype == "thinking":
                t_str = getattr(block, "thinking", "")
                thinking += t_str
                thinking_blocks.append(
                    {
                        "type": "thinking",
                        "thinking": t_str,
                        "signature": getattr(block, "signature", ""),
                    }
                )
            elif btype == "redacted_thinking":
                thinking_blocks.append(
                    {
                        "type": "redacted_thinking",
                        "data": getattr(block, "data", ""),
                    }
                )
        u = resp.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        # Anthropic 的 input_tokens 仅统计未命中缓存的尾部；加上缓存读写才等于当轮总输入
        total_in = (getattr(u, "input_tokens", 0) or 0) + cache_read + cache_write
        return AIMessage(
            content=text,
            tool_calls=tool_calls,
            stop_reason=resp.stop_reason or "",
            usage=Usage(
                total_in,
                getattr(u, "output_tokens", 0) or 0,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            ),
            thinking=thinking,
            thinking_blocks=thinking_blocks,
        )

    def invoke(self, messages: Messages) -> AIMessage:
        return self._from_response(self.client.messages.create(**self._params(messages)))

    def stream(self, messages: Messages) -> Iterator[StreamItem]:
        with self.client.messages.stream(**self._params(messages)) as s:
            for delta in s.text_stream:  # 逐段文本增量
                if delta:
                    yield delta
            yield self._from_response(s.get_final_message())


# ===========================================================================
# OpenAI 兼容实现（OpenAI / DeepSeek / Qwen / Kimi / 本地 vLLM ……）
# ===========================================================================


def _to_openai(messages: Messages) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            entry: Dict[str, Any] = {
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": json.dumps(c.args, ensure_ascii=False),
                        },
                    }
                    for c in m.tool_calls
                ],
            }
            # DeepSeek / Kimi / Qwen 等思考模型在工具调用轮次强制要求原样回传 reasoning_content
            if m.thinking:
                entry["reasoning_content"] = m.thinking
            out.append(entry)
        elif isinstance(m, ToolMessage):
            out.append(
                {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class OpenAIChatModel(BaseChatModel):
    """任何 OpenAI 兼容服务（``pip install openai``），换 ``base_url`` 即换 provider。"""

    def __init__(
        self,
        model: str = "gpt-5.1",
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        **kwargs: Any,
    ) -> None:
        from openai import OpenAI  # 延迟导入

        self.client = OpenAI(
            api_key=api_key or os.environ.get(api_key_env), base_url=base_url
        )
        self.model = model
        self.kwargs = kwargs
        self._tools: List[Tool] = []

    def _params(self, messages: Messages) -> Dict[str, Any]:
        tools_param = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._bound_tools
        ]
        p: Dict[str, Any] = dict(
            model=self.model, messages=_to_openai(messages), **self.kwargs
        )
        if tools_param:
            p["tools"] = tools_param
        return p

    @staticmethod
    def _extract_openai_usage(u: Any) -> Usage:
        if not u:
            return Usage()
        details = getattr(u, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", 0) or 0
        # DeepSeek 等兼容接口用 prompt_cache_hit_tokens 报告缓存命中
        if not cached:
            cached = getattr(u, "prompt_cache_hit_tokens", 0) or 0
        return Usage(
            u.prompt_tokens or 0,
            u.completion_tokens or 0,
            cache_read_tokens=cached,
        )

    def invoke(self, messages: Messages) -> AIMessage:
        resp = self.client.chat.completions.create(**self._params(messages))
        msg = resp.choices[0].message
        tool_calls = [
            ToolCall(tc.function.name, json.loads(tc.function.arguments or "{}"), tc.id)
            for tc in (msg.tool_calls or [])
        ]
        usage = self._extract_openai_usage(resp.usage)
        thinking = getattr(msg, "reasoning_content", None) or ""
        return AIMessage(
            content=msg.content or "",
            tool_calls=tool_calls,
            stop_reason=resp.choices[0].finish_reason or "",
            usage=usage,
            thinking=thinking,
        )

    def stream(self, messages: Messages) -> Iterator[StreamItem]:
        # OpenAI 的流式要自己累积：文本按增量拼接，工具调用的参数是
        # **分片送达的 JSON 字符串**，必须按 index 归位、最后再整体解析。
        params = self._params(messages)
        params["stream"] = True
        params["stream_options"] = {"include_usage": True}
        text, thinking, finish, usage = "", "", "", Usage()
        calls: Dict[int, Dict[str, Any]] = {}
        for chunk in self.client.chat.completions.create(**params):
            if chunk.usage:
                usage = self._extract_openai_usage(chunk.usage)
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish = choice.finish_reason
            delta = choice.delta
            if delta:
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    thinking += rc
                if delta.content:
                    text += delta.content
                    yield delta.content
            for tc in (delta.tool_calls or []) if delta else []:
                slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["args"] += tc.function.arguments
        tool_calls = [
            ToolCall(s["name"], json.loads(s["args"] or "{}"), s["id"] or f"call_{i}")
            for i, s in sorted(calls.items())
        ]
        yield AIMessage(
            content=text,
            tool_calls=tool_calls,
            stop_reason=finish,
            usage=usage,
            thinking=thinking,
        )


# ===========================================================================
# 工厂：一行字符串切换 provider
# ===========================================================================

_OPENAI_COMPATIBLE = {
    "openai": (None, "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "kimi": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
}


def init_chat_model(spec: str, **kwargs: Any) -> BaseChatModel:
    """按 ``"provider:model"`` 构造模型，如 ``anthropic:claude-sonnet-5``、
    ``deepseek:deepseek-chat``；未知 provider 按 OpenAI 兼容处理（需给 base_url）。"""
    provider, _, model = spec.partition(":")
    if provider == "fake":
        return FakeModel()
    if not model:
        raise ValueError(f"spec 应形如 'provider:model'，收到: {spec!r}")
    if provider == "anthropic":
        return AnthropicChatModel(model, **kwargs)
    if provider in _OPENAI_COMPATIBLE:
        base_url, key_env = _OPENAI_COMPATIBLE[provider]
        kwargs.setdefault("base_url", base_url)
        kwargs.setdefault("api_key_env", key_env)
        return OpenAIChatModel(model, **kwargs)
    return OpenAIChatModel(model, **kwargs)


def get_model(**kwargs: Any) -> BaseChatModel:
    """从环境变量 ``TINYAGENT_MODEL`` 读取 spec 构造模型（全书示例的统一入口）。"""
    spec = os.environ.get("TINYAGENT_MODEL", "").strip()
    if not spec:
        raise RuntimeError(
            "未设置 TINYAGENT_MODEL。示例：export TINYAGENT_MODEL='anthropic:claude-sonnet-5'"
        )
    return init_chat_model(spec, **kwargs)
