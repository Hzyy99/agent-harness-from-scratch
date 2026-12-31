"""睡眠时计算（Sleep-Time Compute / Auto Dream）与四层记忆金字塔（第 11 章）。

只靠"对话快爆窗时临时压摘要"和"静态 AGENTS.md"跑上几周后，Agent 的自发笔记会迅速腐化：
重复记录、前后矛盾的结论（上周说用 REST、今天改成了 gRPC）、过期的相对时间与失效路径。

2026 年主流记忆架构（如 Anthropic Auto Dream / Letta Sleep-Time Compute）把记忆分成四层，
并用**离线后台整合（Dreaming）**维持长期高信噪比：

- L1 ``Session`` JSONL 原始流水（全量事实底座，不直接进上下文）
- L2 ``notes/*.md`` 盘中随手记（干活时零散记下的发现，允许粗糙重复）
- L3 ``wiki/consolidated.md`` 离线整合出的结构化知识正文
- L4 ``MEMORY.md`` 严格限长（如 ≤40 行 / ≤3000 字符）的顶层导航索引（每轮新会话预注入）

安全写入纪律：Dreaming 从不原地覆盖现役记忆，而是先写临时候选 → 校验预算与结构不变量 →
保留 ``.bak`` 历史备份 → ``os.replace`` 原子切换。
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Sequence

from tinycore.messages import HumanMessage, SystemMessage
from tinycore.tools import Tool, tool

from .session import Session

_DREAM_PROMPT = """\
你是智能体的离线记忆整合引擎（Sleep-Time Consolidation / Auto Dream）。
请将【现有长期记忆】、【近期工作随手记】与【近期会话摘录】整合成一份干净、无冗余的最新长期记忆索引（MEMORY.md）。

整合铁律：
1. 消解冲突：若新旧记录矛盾，以时间更晚的事实为准，直接删除已作废的旧结论；
2. 合并去重：同一主题的多条零散发现合并为一条清晰条目；
3. 剔除噪音：丢弃一次性报错堆栈、寒暄和临时调试弯路，只保留跨会话长期有价值的架构事实、约定与排障结论；
4. 严格精简：输出 Markdown 条目列表，总行数不超过 30 行。"""


@dataclass
class DreamReport:
    updated: bool
    memory_path: str
    backup_path: str
    notes_processed: int
    chars_before: int
    chars_after: int


class MemoryPyramid:
    """管理四层记忆目录（notes / wiki / MEMORY.md）与离线 Dreaming 整合。"""

    def __init__(
        self,
        root: str,
        *,
        max_index_lines: int = 40,
        max_index_chars: int = 3_000,
    ) -> None:
        self.root = os.path.abspath(root)
        self.notes_dir = os.path.join(self.root, "notes")
        self.wiki_dir = os.path.join(self.root, "wiki")
        self.index_path = os.path.join(self.root, "MEMORY.md")
        self.max_index_lines = max_index_lines
        self.max_index_chars = max_index_chars
        os.makedirs(self.notes_dir, exist_ok=True)
        os.makedirs(self.wiki_dir, exist_ok=True)

    # ---- L4 顶层索引：每次新会话启动时注入 ContextManager.extra_context ----

    def read_index(self) -> str:
        if not os.path.exists(self.index_path):
            return ""
        with open(self.index_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    # ---- L2 盘中随手记：供 Agent 在干活时随时落笔 ----

    def add_note(self, topic: str, content: str) -> str:
        stamp = f"{int(time.time() * 1000)}"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in topic)[:32] or "note"
        path = os.path.join(self.notes_dir, f"{stamp}_{safe}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {topic}\n\n{content.strip()}\n")
        return path

    def make_note_tool(self) -> Tool:
        @tool
        def write_note(topic: str, content: str) -> str:
            """记录一条跨会话有价值的发现或约定（进入记忆草稿箱，后续由后台整合进长期记忆）。"""
            p = self.add_note(topic, content)
            return f"已记入随手记: {os.path.basename(p)}"

        return write_note

    # ---- Sleep-Time Compute：离线"做梦"整合 ----

    def dream(self, model: object, *, sessions: Sequence[Session] = ()) -> DreamReport:
        """回放近期随手记与会话历史，去重消歧后原子更新 L4 ``MEMORY.md``（并归档已整合笔记）。"""
        existing = self.read_index()
        note_files = sorted(
            os.path.join(self.notes_dir, fn)
            for fn in os.listdir(self.notes_dir)
            if fn.endswith(".md")
        )
        notes_blobs = []
        for nf in note_files:
            with open(nf, "r", encoding="utf-8") as f:
                notes_blobs.append(f"[{os.path.basename(nf)}]\n{f.read().strip()}")

        transcript_blobs = []
        for s in sessions:
            lines = [
                f"  {m.role}: {(m.content or '')[:160]}"
                for m in s.messages()[-8:]
                if m.content
            ]
            if lines:
                transcript_blobs.append(f"[session {s.id}]\n" + "\n".join(lines))

        if not notes_blobs and not transcript_blobs:
            return DreamReport(
                updated=False,
                memory_path=self.index_path,
                backup_path="",
                notes_processed=0,
                chars_before=len(existing),
                chars_after=len(existing),
            )

        material = (
            f"## 现有长期记忆\n{existing or '(空)'}\n\n"
            f"## 近期工作随手记（按时间升序，后者更新）\n"
            + ("\n\n".join(notes_blobs) or "(无)")
            + "\n\n## 近期会话摘录\n"
            + ("\n\n".join(transcript_blobs) or "(无)")
        )
        ai = model.invoke([SystemMessage(content=_DREAM_PROMPT), HumanMessage(content=material)])
        candidate = (ai.content or "").strip()
        if not candidate:
            raise ValueError("Dreaming 产出为空，中止写入以保护现役记忆")

        # 归档完整版到 L3 wiki，再对 L4 顶层索引强制执行硬预算裁剪（防止长期记忆自己撑爆上下文）
        wiki_path = os.path.join(self.wiki_dir, "consolidated.md")
        with open(wiki_path, "w", encoding="utf-8") as f:
            f.write(candidate + "\n")

        bounded_lines = candidate.splitlines()[: self.max_index_lines]
        bounded = "\n".join(bounded_lines)[: self.max_index_chars]

        # 原子切换：写 .tmp → 旧版备 .bak → os.replace
        tmp_path = self.index_path + ".tmp"
        bak_path = self.index_path + ".bak"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(bounded + "\n")
        if os.path.exists(self.index_path):
            os.replace(self.index_path, bak_path)
        else:
            bak_path = ""
        os.replace(tmp_path, self.index_path)

        # 已整合的草稿移入归档子目录，避免下次重复消费
        archived_dir = os.path.join(self.notes_dir, "archived")
        os.makedirs(archived_dir, exist_ok=True)
        for nf in note_files:
            os.replace(nf, os.path.join(archived_dir, os.path.basename(nf)))

        return DreamReport(
            updated=True,
            memory_path=self.index_path,
            backup_path=bak_path,
            notes_processed=len(note_files),
            chars_before=len(existing),
            chars_after=len(bounded),
        )
