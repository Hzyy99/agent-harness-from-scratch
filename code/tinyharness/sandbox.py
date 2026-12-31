"""脑手分离与沙箱零凭据网关 —— 虚拟化执行基础设施（第 11 章）。

2026 年生产级智能体架构（如 Anthropic Managed Agents、OpenAI Codex Cloud）的核心演进：
告别把"推理循环 + 本地工作区 + 密钥"全塞进同一个单体进程的 Pet（宠物）模式，
拆成三个独立原语：
- **Brain（无状态控制面）**：只跑推理循环，随时可销毁重建，手上不碰真实文件系统与密钥；
- **Hands（隔离执行沙箱）**：对外只暴露 ``execute(tool, args)`` 与毫秒级快照回滚
  ``snapshot() / restore()``——门禁失败时一键回滚脏现场；
- **CredentialBroker（零凭据出站网关）**：高权限 API Key / Token **物理上不进入沙箱**，
  模型只能传凭据代号向白名单域名发请求，由网关在沙箱外代填鉴权并对回包脱敏。
"""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from tinycore.toolkit import make_coding_tools
from tinycore.tools import Tool, tool


class ExecutionSandbox:
    """Hands 抽象边界：Brain 只通过此 RPC 风格接口驱动外部环境，不直接碰宿主 OS。"""

    def tool_schemas(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        raise NotImplementedError

    def snapshot(self) -> str:
        raise NotImplementedError

    def restore(self, snapshot_id: str) -> None:
        raise NotImplementedError

    def as_tools(self) -> List[Tool]:
        """将远端/沙箱能力映射为 Brain 可绑定的轻量代理 Tool（真正执行全部转发给 sandbox.execute）。"""
        out: List[Tool] = []
        for spec in self.tool_schemas():
            tname = spec["name"]

            def _proxy(_n: str = tname, **kwargs: Any) -> str:
                return self.execute(_n, kwargs)

            out.append(
                Tool(
                    name=tname,
                    description=spec["description"],
                    parameters=spec["parameters"],
                    func=_proxy,
                )
            )
        return out


class WorkspaceSandbox(ExecutionSandbox):
    """带文件系统快照与回滚的工作区沙箱（单机教学实现；生产可无缝替换为容器/microVM RPC）。"""

    def __init__(self, workspace: str, *, enable_bash: bool = True) -> None:
        self.workspace = os.path.realpath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self._tools = {
            t.name: t for t in make_coding_tools(self.workspace, enable_bash=enable_bash)
        }
        self._snap_root = tempfile.mkdtemp(prefix="tinyharness-snaps-")
        self._snapshots: Dict[str, str] = {}

    def tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]

    def execute(self, name: str, args: Dict[str, Any]) -> str:
        t = self._tools.get(name)
        if t is None:
            raise KeyError(f"沙箱内无此工具: {name!r}")
        return t.invoke(args)

    def snapshot(self) -> str:
        """拍下当前工作区快照（毫秒级目录镜像；生产容器对应 overlayfs / btrfs / Firecracker COW 快照）。"""
        sid = "snap-" + uuid.uuid4().hex[:8]
        dst = os.path.join(self._snap_root, sid)
        shutil.copytree(self.workspace, dst, symlinks=True)
        self._snapshots[sid] = dst
        return sid

    def restore(self, snapshot_id: str) -> None:
        """将工作区精确回滚到快照时刻（清除此后新增的脏文件、还原被改坏的文件）。"""
        src = self._snapshots.get(snapshot_id)
        if src is None or not os.path.isdir(src):
            raise KeyError(f"快照不存在: {snapshot_id!r}")
        for entry in os.listdir(self.workspace):
            p = os.path.join(self.workspace, entry)
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.unlink(p)
        for entry in os.listdir(src):
            s_item = os.path.join(src, entry)
            d_item = os.path.join(self.workspace, entry)
            if os.path.isdir(s_item) and not os.path.islink(s_item):
                shutil.copytree(s_item, d_item, symlinks=True)
            else:
                shutil.copy2(s_item, d_item, follow_symlinks=False)

    def close(self) -> None:
        shutil.rmtree(self._snap_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 沙箱零凭据出站网关（Credential Brokering + Egress Whitelist）
# ---------------------------------------------------------------------------

TransportFn = Callable[[str, str, Dict[str, str], Optional[str]], str]


def _urllib_transport(
    method: str, url: str, headers: Dict[str, str], body: Optional[str]
) -> str:
    data = body.encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


class CredentialBroker:
    """密钥永不进沙箱：保存在外部 Vault，仅在请求命中白名单域名时由出站代理注入鉴权头。

    防御"致命三要素（读私据 + 不可信输入注入 + 外发网络）"：
    1. 沙箱环境变量和磁盘里**根本没有密钥**，任意代码执行也偷不走；
    2. ``allowed_hosts`` 白名单限制该凭据只能发往合法目标（不能把 GitHub Token 发往 evil.com）；
    3. 响应回传前自动抹除任何意外回显的密钥明文。
    """

    def __init__(
        self,
        allowed_hosts: Sequence[str],
        transport: Optional[TransportFn] = None,
    ) -> None:
        self._vault: Dict[str, tuple[str, Set[str]]] = {}  # cred_name -> (secret, bound_hosts)
        self.allowed_hosts: Set[str] = {h.lower() for h in allowed_hosts}
        self._transport = transport or _urllib_transport

    def register_secret(
        self, name: str, secret: str, *, hosts: Optional[Sequence[str]] = None
    ) -> None:
        bound = {h.lower() for h in (hosts or self.allowed_hosts)}
        self._vault[name] = (secret, bound)

    def scrub(self, text: str) -> str:
        for name, (secret, _) in self._vault.items():
            if secret and secret in text:
                text = text.replace(secret, f"[REDACTED:{name}]")
        return text

    def request(
        self,
        credential_name: str,
        url: str,
        *,
        method: str = "GET",
        body: Optional[str] = None,
    ) -> str:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("https", "http") or not host:
            raise ValueError(f"非法 URL: {url!r}")
        if host not in self.allowed_hosts:
            raise PermissionError(f"出站网关拦截：目标域名 {host!r} 不在允许白名单内")
        entry = self._vault.get(credential_name)
        if entry is None:
            raise KeyError(f"未知凭据代号: {credential_name!r}")
        secret, bound_hosts = entry
        if host not in bound_hosts:
            raise PermissionError(
                f"凭据越权拦截：凭据 {credential_name!r} 严禁发往域名 {host!r}"
            )
        headers = {"Authorization": f"Bearer {secret}"}
        raw = self._transport(method.upper(), url, headers, body)
        return self.scrub(raw)

    def as_tool(self) -> Tool:
        names = ", ".join(sorted(self._vault)) or "(无)"

        @tool
        def brokered_http(credential: str, url: str, method: str = "GET") -> str:
            """通过零凭据安全网关发起受控 HTTP 请求（网关自动代填鉴权，仅允许白名单域名）。"""
            return self.request(credential, url, method=method)

        brokered_http.description += f" 可用凭据代号: {names}。"
        return brokered_http
