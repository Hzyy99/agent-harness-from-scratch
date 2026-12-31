# 现代 Agent 框架与 Harness 手写教程（2026 标杆版）

> 从零手写一套完整的 2026 年底最新一代 Agent 架构：主线带你亲手造出一个涵盖**内核循环 + 完整 Harness + Loop 工程 + 脑手分离沙箱 + 睡眠记忆 + Agent Teams** 的自治系统；深入篇带你亲手造出一个支持 **Pregel/BSP、检查点时间旅行、真中断、`Send` 动态扇出、`Command(goto)` 无边路由与 `@entrypoint/@task`** 的 mini LangGraph + LangChain。两条路线合流，就是 2026 年底智能体工程的完整版图。

## 这份教程在教什么

市面上大多数“Agent 教程”只教你怎么**调 API** 或拼一个脆弱的 `while` 玩具。这份教程带你**亲手把底层架构重新造一遍**——而且严格按 2026 年底一线工业界的真实演进脉络来造：

`Prompt 工程` → `Context 工程`（前缀缓存、压缩、Tool Search）→ `Harness 工程`（工具、权限、会话、沙箱、MCP）→ `Loop & Graph 工程`（外循环验证门禁、Ralph Loop 干净窗口接力、脑手分离零凭据、离线睡眠记忆、图包循环大合流）。

- **Agent 内核（`tinycore`）**：消息与思考签名、统一模型接口（含前缀缓存与并行工具合并）、`@tool` 与 Tool Search 延迟加载、编码工具八件套 + ACI 即时语法诊断 + Repo Map、上下文装配与压缩、事件流主循环。
- **Harness 与 2026 自治控制面（`tinyharness`）**：JSONL 压缩边界持久化、黑名单优先与防多行注入权限闸门、五时机钩子、`SKILL.md` 三级渐进披露、子代理隔离与 **Agent Teams**（共享任务板 + 邮箱）、线程安全 MCP 客户端、**Loop 工程**（验证门禁 / Spec 账本 / Ralph Loop / Agent Inbox）、**脑手分离快照沙箱 + 零凭据出站网关**、**四层记忆金字塔与 Sleep-Time Dreaming**。
- **图运行时与 Agent 抽象（`tinygraph` + `tinyagent`）**：BSP 确定性并发、SQLite 跨进程检查点与真·时间旅行、`interrupt()` / `Command(resume/goto)`、`Send` 动态 Map-Reduce、`@entrypoint/@task` 函数式持久执行、`create_agent` 与六钩子洋葱中间件、Context Graph。

## 两条路线与 2026 大合流

| | 主线：循环 + Harness + 自治工程 | 深入篇：图运行时 + 现代图工程 |
|---|---|---|
| 核心哲学 | 内循环交给模型，外循环与基础设施做厚做稳 | 控制流与状态显式数据化，提供步骤级确定恢复 |
| 代表生态 | Claude Code / Managed Agents / Agent Teams、Codex CLI / OpenAI Agents SDK | LangGraph 1.x + LangChain 1.x + Deep Agents、Microsoft Agent Framework、Google ADK |
| 本教程 | **主线（第 0–13 章）**：`tinycore` + `tinyharness` | **深入篇（`graph/R0–R7`）**：`tinygraph` + `tinyagent` |

2026 年底两大家族已经走向 **Graph-of-Loops（图包循环）** 大合流：宏观用图卡住阶段边界、并发分支与人工断点，局部节点跑带 Harness 与客观验证门禁的自治循环。第 12 章讲透合流架构与选型判据。

## 学习路径

> 建议按顺序读主线：每一章都建立在前一章亲手撞上的问题之上。全书所有主线示例与回归套件均内置 `FakeModel`，**零 API Key 即可离线跑通全部机制**。

**主线 · 内核篇（造框架 `tinycore`）**

| 章节 | 标题 | 你会手写出 |
|---|---|---|
| [00-全景-Agent框架与Harness](harness/00-全景-Agent框架与Harness.md) | 全景：Agent、框架与 Harness | 2026 四级演进图谱、四层架构、Harness 削薄律 |
| [01-最小Agent循环](harness/01-最小Agent循环.md) | 最小 Agent 循环 | 消息/思考签名/缓存用量、浅拷贝 `bind_tools`、并行翻译、主循环 |
| [02-工具系统与执行环境](harness/02-工具系统与执行环境.md) | 工具系统与执行环境 | 编码工具八件套、路径 jail、保序并行、ACI 语法诊断与 Repo Map |
| [03-上下文工程](harness/03-上下文工程.md) | 上下文工程 | system 现场装配、前缀缓存铁律、Tool Search 延迟加载、两档压缩 |
| [04-事件流与流式](harness/04-事件流与流式.md) | 事件流与流式 | 事件协议、OTel GenAI 映射、逐 token 流式、打断与插话 |

**主线 · Harness 与 2026 自治工程篇（造壳 `tinyharness`）**

| 章节 | 标题 | 你会手写出 |
|---|---|---|
| [05-会话与持久化](harness/05-会话与持久化.md) | 会话与持久化 | JSONL 事件日志、压缩边界重放、半轮/孤儿修剪、分叉 |
| [06-权限与沙箱](harness/06-权限与沙箱.md) | 权限与沙箱 | 模式×风险、DENY 优先、防多行注入与文件路径规则、审批回调 |
| [07-钩子与技能](harness/07-钩子与技能.md) | 钩子与技能 | 生命周期钩子串联、SKILL.md 三级渐进披露 |
| [08-子代理与多智能体](harness/08-子代理与多智能体.md) | 子代理与多智能体 | `task` 上下文隔离、并行扇出、Agent Teams（共享任务板 + 邮箱） |
| [09-MCP-工具的生态协议](harness/09-MCP-工具的生态协议.md) | MCP：工具的生态协议 | 线程安全 MCP stdio 客户端/server、2026 规范演进与 AAIF、Harness 组装 |
| [10-Loop工程-验证门禁与自治闭环](harness/10-Loop工程-验证门禁与自治闭环.md) | Loop 工程：验证门禁与自治闭环 | Maker-Checker 外部验证门禁、Spec 账本、Ralph Loop 干净窗口接力与熔断、Agent Inbox |
| [11-虚拟化沙箱与睡眠记忆](harness/11-虚拟化沙箱与睡眠记忆.md) | 虚拟化沙箱与睡眠记忆 | 脑手分离快照回滚沙箱、沙箱零凭据出站网关、四层记忆金字塔与 Sleep-Time Dreaming |
| [12-第二条路线-图运行时与合流](harness/12-第二条路线-图运行时与合流.md) | 第二条路线：图运行时与 2026 合流 | 十一章对账单、Graph-of-Loops 合流、选型四问、通往深入篇的桥 |
| [13-收尾-评测飞轮与对照真实框架](harness/13-收尾-评测飞轮与对照真实框架.md) | 收尾：评测飞轮与对照真实框架 | `pass@k` vs `pass^k`、Trace-to-RL 飞轮、`smoke.py`、主流源码对照路线 |

**深入篇 · 图运行时（`graph/`，可在主线后读，也可从第 12 章跳入）**

[导读 R0](graph/R0-深入篇导读.md) · [R1 循环的局限](graph/R1-循环的局限.md) · [R2 构建图运行时](graph/R2-构建图运行时.md) · [R3 持久化与检查点](graph/R3-持久化与检查点.md) · [R4 流式与人在回路](graph/R4-流式与人在回路.md) · [R5 重建 Agent 抽象层](graph/R5-重建Agent抽象层.md) · [R6 中间件系统](graph/R6-中间件系统.md) · [R7 进阶与生产化](graph/R7-进阶与生产化.md)

## 配套代码与一键验收

```
code/
├── tinycore/     # 主线内核: messages / models / tools / toolkit / context / events / loop
├── tinyharness/  # 主线控制面与 2026 自治工程: session / permissions / hooks / skills /
│                 #   subagents / teams / mcp / harness / outer_loop / sandbox / dreaming
├── tinygraph/    # 深入篇运行时(对应 LangGraph 1.x): channels / graph / pregel / checkpoint / interrupt / func
├── tinyagent/    # 深入篇 Agent 层(对应 LangChain 1.x): create_agent / middleware
├── smoke.py      # 全库零依赖回归测试套件（15 项核心机制断言 + pass^k 指标演示）
└── examples/     # k01–k10（主线全离线）+ 01–08（深入篇）+ mini_code.py + mcp_demo_server.py
```

**运行环境**：Python 3.10+，全部核心包与离线示例**零第三方依赖**（Windows / macOS / Linux 全平台兼容）：

```bash
python code/smoke.py                     # 0.2 秒一键跑完全库 15 项核心机制回归测试
python code/examples/k01_loop.py         # 主线第 1 章离线示例
python code/examples/k09_outer_loop.py   # 第 10 章 Loop 工程(验证门禁/Ralph Loop/Inbox)
python code/examples/k10_sandbox_dream.py # 第 11 章脑手分离沙箱、零凭据网关与睡眠记忆
python code/examples/08_advanced.py      # 深入篇 R7（Supervisor/Store/Send/Command/@task/Context Graph）
```

| 深入篇示例 | 运行条件 |
|---|---|
| `04_checkpoint.py`、`05_stream_hitl.py`、`08_advanced.py` | 无需 API key |
| `03_graph_runtime.py` | 示例 A 无需 key，示例 B 需要 key |
| `07_middleware.py` | 示例 C/D 无需 key，示例 A/B 需要 key |
| `01_minimal_agent.py`、`06_create_agent.py` | 需要 SDK 和 API key |

对接真实模型时再按需安装 SDK（支持 Anthropic / OpenAI / DeepSeek / Qwen / Kimi / 本地 vLLM）：

```bash
pip install -r code/requirements.txt
cp code/.env.example code/.env           # 填 TINYAGENT_MODEL 与对应 API key
python code/examples/mini_code.py --workspace ./ws --mode ask
```
