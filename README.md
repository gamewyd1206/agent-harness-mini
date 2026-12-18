# agent-harness-mini

> 零强制依赖的**企业核心 Agent Harness**：极简透明内核 + 可嵌入 SDK + 多模型高可用路由 + 租户权限与异步审批 + 可插拔存储与全链路可观测。

## 为什么做这个项目？

很多 Agent 框架抽象层级太深、第三方依赖太重，既不透明也不敢直接放进企业核心业务链路。`agent-harness-mini` 坚持 **少代码、零黑盒、生产可用**：

- **极简透明（Zero-Dependency Core）**：仅使用 Python 3.10+ 标准库，结构清晰可审计，可直接作为核心 SDK 嵌入后端服务或单独以 CLI 运行。
- **多模型统一与高可用路由（Multi-Provider + Failover）**：统一适配 OpenAI / DeepSeek / Qwen / OpenRouter / Ollama / vLLM、Anthropic（支持 Prompt Caching）、Gemini（支持 `thoughtSignature`），内置 `ProviderRouter` 主备切换与熔断、`CostLedger` 实时核算费用。
- **企业治理原语（Governance & Safety）**：
  - `RunContext`：透传 `tenant_id` / `user_id` / `roles` / `trace_id`，工具自动依赖注入且不暴露给模型 Schema。
  - `PolicyHook` + **可暂停/恢复审批流（Pause/Resume HITL）**：按租户/角色/参数规则执行 `allow / deny / require_approval`，服务侧可返回 `waiting_approval` 并持久挂起，审批后通过 `runner.resume()` 无缝续跑。
  - `RedactionHook`：发模型前与工具返回后自动脱敏 API Key / Bearer Token / 邮箱等敏感信息。
- **线程/协程并发安全 + 多模态支持（Concurrency Safe & Multimodal）**：基于 `ContextVar` 实现单 `AgentRunner` 实例下的多租户高并发完全隔离（含 HTTP 会话 `403` 跨租户防越权）；`Attachment` 支持图片/PDF 跨 OpenAI / Anthropic / Gemini 透传。
- **确定性结果交付 + SSRF 防护 + 死信队列（`OutputSink` / `DeliveryPipeline` / DLQ）**：任务结束后自动按模板归档（Markdown / JSON / JSONL / CSV / Text）或推送至 Webhook / 飞书 / 企微 / 钉钉（逐字节精准 HMAC-SHA256 签名、`X-Idempotency-Key`、SSRF 内网校验与重试），失败投递原子落入 `DeadLetterStore` 并支持 `retry_dead_letters()` 补发。
- **租户限流配额 + HTTP 微服务 + 运维观测（v1.0.0）**：内置 `QuotaManager`（每分钟 RPM 限流 + 每日 Token/费用上限）、零依赖 `HarnessHTTPServer`（`/healthz`、`/metrics` Prometheus、`/v1/runs`、`/v1/runs/stream` SSE 断连自动取消、`/v1/sessions/{id}/resume`、`/v1/dlq/retry`、`/v1/quotas/{tenant_id}`）与 `load_runner_from_config()` JSON 一键装配。
- **可控执行、SSE 流式与异步接入（Runtime Control & Async）**：`run_stream()` / `arun()` / `arun_stream()` 实时输出逐 token `text_delta` 事件流、`CancelToken` 协同取消、`dry_run` 演练与工具调用幂等防重、`max_total_tokens` / `max_cost_usd` 硬预算熔断、只读工具并发执行、`response_schema` 结构化 JSON 校验与自纠错重试。
- **上下文工程与可插拔存储（Compaction & Storage）**：支持 `summarize_messages` / `make_llm_compactor` 长程对话压缩，超长工具输出自动转存 `ArtifactStore` 并提供 `read_artifact` 按需分页读取；抽象 `SessionStore` / `TraceSink` 协议（内置 Memory 与 File 实现）。
- **可扩展原语（Subagent + Skills + MCP）**：
  - `create_subagent_tool`：深度与预算受控的子智能体委派（独立上下文、透传租户与 `trace_id`）。
  - `SkillRegistry`：零依赖发现 `SKILL.md` 并生成轻量索引 + `load_skill` 按需加载 SOP。
  - `StdioMCPClient`：纯标准库跨平台 JSON-RPC 2.0 stdio MCP 客户端，直接把外部 MCP 工具转为 `ToolSpec`。
- **可插拔存储与回归门禁（Storage & EvalSuite）**：抽象 `SessionStore` / `TraceSink` 协议（内置 Memory 与 JSONL File 实现），内置 `EvalSuite` 与 `compare_reports()` 输出通过率/Token/费用 Diff 并拦截回归；自带 `general` / `coding` / `design` / `creative` / `research` 5 个即插即用场景预设。

## 架构一览

```text
agent_harness/
├── core/
│   ├── types.py        # RunContext, CancelToken, PendingApproval, Message, Event, RunResult
│   ├── tools.py        # @tool, Annotated/Literal Schema, 参数校验, RunContext 注入, 非阻塞超时, 头尾截断
│   ├── context.py      # 保留首条任务的中间历史裁剪与原子级 tool turn 清理
│   ├── hooks.py        # HookManager & 生命周期钩子
│   ├── policy.py       # PolicyHook (RBAC/租户/参数规则) & RedactionHook (密钥/PII 脱敏)
│   ├── schema.py       # 零依赖 JSON 提取与 Schema 校验
│   ├── session.py      # 多轮与挂起审批快照 (JSONL)
│   ├── storage.py      # SessionStore / TraceSink 协议 + Memory/File 实现
│   ├── subagent.py     # 深度/预算受控的 Subagent 委派工具
│   ├── skills.py       # SKILL.md 发现与按需加载工具
│   ├── mcp.py          # 零依赖 stdio JSON-RPC 2.0 MCP 客户端
│   ├── evals.py        # EvalSuite 回归评测报表与版本对比门禁
│   ├── runner.py       # run_stream / arun / arun_stream / resume_stream / 幂等 / dry-run / 交付
│   ├── delivery.py     # OutputSink, File/Webhook/飞书/企微/钉钉, DeliveryPipeline & DLQ
│   ├── quota.py        # 租户级 RPM 限流与日 Token/费用配额中心
│   ├── server.py       # 零依赖 HTTP 微服务 (/healthz, /v1/runs, /v1/runs/stream, /resume)
│   ├── config.py       # 声明式 JSON 配置加载器 (load_runner_from_config)
│   └── trace.py        # JSONL 轨迹回放与基础评测
├── providers/          # OpenAI 兼容层、Anthropic、Gemini、Mock、ProviderRouter & CostLedger
├── branches/           # 5 大场景预设：general / coding / design / creative / research
└── cli.py              # CLI 入口（支持 .env 自动加载、--session、--interactive、--replay）
```

## 快速开始

### 1. 离线测试与 5 分支演示（无需 API Key）

```bash
python -m unittest discover -s tests -v
python examples/quickstart.py
```

### 2. 企业 SDK 嵌入示例（多租户 + 脱敏 + 暂停审批 + 故障转移 + 结构化输出）

```python
from agent_harness import (
    AgentRunner,
    CostLedger,
    MemorySessionStore,
    MemoryTraceSink,
    PolicyHook,
    PolicyRule,
    ProviderRouter,
    RedactionHook,
    RunContext,
    Session,
    ToolRegistry,
    create_provider,
    tool,
)

@tool(description="Query tenant order status.")
def get_order(order_id: str, ctx: RunContext) -> dict:
    return {"tenant": ctx.tenant_id, "order_id": order_id, "status": "shipped"}

@tool(description="Refund order.", dangerous=True)
def refund_order(order_id: str, amount: float, ctx: RunContext) -> str:
    return f"Refunded {amount} for {order_id} (tenant={ctx.tenant_id})"

router = ProviderRouter([
    create_provider("deepseek:deepseek-chat"),
    create_provider("gemini:gemini-2.5-flash"),
])
store = MemorySessionStore()
sink = MemoryTraceSink()

runner = AgentRunner(
    provider=router,
    tools=ToolRegistry([get_order, refund_order]),
    system_prompt="You are an enterprise order operations assistant.",
    max_cost_usd=0.05,
    cost_ledger=CostLedger(),
    session_store=store,
    trace_sink=sink,
    hooks=[
        RedactionHook(redact_emails=True),
        PolicyHook(
            rules=[PolicyRule(effect="deny", tools=("refund_order",), roles=("viewer",))],
            require_approval_for_dangerous=True,
        ),
    ],
)

ctx = RunContext(tenant_id="acme-corp", user_id="ops-01", roles=("operator",))
session = Session(branch="ops", tenant_id=ctx.tenant_id)

res = runner.run("Refund order ORD-1001 for 50.0", session=session, context=ctx)
if res.stopped_reason == "waiting_approval":
    # External approval workflow approves later using persisted session
    loaded = store.load(session.session_id)
    res = runner.resume(loaded, approved=True, context=ctx)
print(res.final_output, res.cost_usd)
```

### 3. 扩展原语与回归门禁（Subagent + Skills + MCP + EvalSuite）

```python
import sys
from agent_harness import (
    EvalSuite,
    SkillRegistry,
    StdioMCPClient,
    SubagentConfig,
    SuiteCase,
    compare_reports,
    create_subagent_tool,
)

# 1) Subagent 委派 + Skills 按需加载
skills = SkillRegistry()
skills.discover(["./skills"])
subagent_tool = create_subagent_tool(provider, config=SubagentConfig(max_depth=2, allowed_branches=("research", "coding")))
skill_tool = skills.build_tool()

# 2) 零依赖 stdio MCP 接入
with StdioMCPClient([sys.executable, "my_mcp_server.py"]) as mcp:
    mcp_tools = mcp.to_tool_specs(prefix="mcp_")

# 3) EvalSuite 回归门禁
suite = EvalSuite("core-smoke", [SuiteCase(name="basic", prompt="hi", expected_substrings=["ok"])])
report = suite.run(runner.run, version="v0.4.0")
diff = compare_reports(baseline_report, report, min_pass_rate=0.95)
assert diff.gate_passed, diff.to_markdown()
```

### 4. 结果交付、SSE 流式与异步调用（v0.5）

```python
import asyncio
from agent_harness import (
    DeliveryPipeline,
    DeliveryRoute,
    FileOutputSink,
    feishu_webhook_sink,
    summarize_messages,
)

pipeline = DeliveryPipeline([
    DeliveryRoute(
        FileOutputSink("outputs/{tenant_id}/{date}_{run_id}.md", fmt="markdown"),
        on_reasons=("completed",),
    ),
    DeliveryRoute(
        feishu_webhook_sink("https://open.feishu.cn/open-apis/bot/v2/hook/xxx"),
        on_reasons=("completed", "waiting_approval", "error"),
    ),
])

runner.output_sinks = pipeline
runner.compactor = summarize_messages

async def run_async():
    res = await runner.arun("生成今日运维巡检简报", stream_tokens=True)
    print(res.deliveries)

asyncio.run(run_async())
```

### 5. 长时间无人值守目标模式（Goal Mode, v1.1.0）

通过 `GoalRunner` 支持客观验收闭环、断点检查点（`FileGoalStore`）、防空转/预算/超时护栏、HITL 暂停恢复、周期进度推送与后台 HTTP API：

```python
from agent_harness import (
    AgentRunner,
    FileGoalStore,
    GoalRunner,
    GoalSpec,
    command_verifier,
    create_provider,
    feishu_webhook_sink,
    get_branch,
)

branch = get_branch("coding")
runner = branch.create_runner(provider=create_provider("deepseek:deepseek-chat"), workspace=".")
goal_runner = GoalRunner(
    runner,
    goal_store=FileGoalStore("goals"),
    verifier=command_verifier("python -m unittest discover -s tests"),
    progress_sinks=[feishu_webhook_sink("https://open.feishu.cn/open-apis/bot/v2/hook/xxx")],
)
state = goal_runner.run(
    GoalSpec(
        objective="修复所有失败测试并完善边界用例",
        max_cycles=15,
        max_wall_seconds=4 * 3600,
        max_cost_usd=2.0,
        max_stall_cycles=3,
        progress_every=2,
    )
)
# 中断或批准挂起后可按 goal_id 断点续跑：goal_runner.resume(state.goal_id, approved=True)
```

### 6. A2A 跨 Agent 互联与 A2UI 声明式交互协议（v1.2.0）

同时打通 **MCP（接工具）+ A2A（连其他 Agent）+ A2UI（驱动任意前端原生界面）**：

- **A2A Server（自动随 `HarnessHTTPServer` 开启）**：
  - `GET /.well-known/agent-card.json`（及 `/.well-known/agent.json`）：发布标准 Agent Card 能力描述
  - `POST /a2a`：JSON-RPC 2.0 `message/send`、`message/stream`（SSE 流式）、`tasks/get`、`tasks/cancel`；高危审批挂起映射为标准 `input-required`
- **A2A Client 委托远程 Agent**：
  ```python
  from agent_harness import A2AClient

  remote = A2AClient("http://remote-agent:8080", api_key="secret")
  card = remote.discover()
  tool = remote.to_tool_spec()  # 直接作为工具挂载给本地 AgentRunner
  ```
- **A2UI（v0.8 / v0.9 声明式 UI + `userAction` 闭环）**：
  - `A2UISurfaceBuilder` / `render_result_surface` / `render_approval_surface` / `render_goal_surface` / `A2UIOutputSink`
  - `GET /v1/goals/{id}?format=a2ui` 返回目标进度卡片；`POST /v1/a2ui/action` 直接响应前端按钮事件（`approve` / `reject` / `cancel_goal` / `resume_goal`）

### 7. 命令行使用

在项目根目录创建 `.env`（参考 `.env.example`，CLI 会自动加载）：

```bash
python -m agent_harness --list-branches
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --stream --output "outputs/{run_id}.md" "检查当前目录结构并总结"
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --goal --max-cycles 15 --max-cost 2.0 --verify-cmd "python -m unittest discover -s tests" "持续修复直到全部单测通过"
python -m agent_harness --resume-goal <goal_id> --goal-store goals --auto-approve
python -m agent_harness --config harness.json --serve 0.0.0.0:8080 --api-key my-secret
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --dry-run "试运行重构计划"
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --session traces/dev.session.jsonl --interactive
python -m agent_harness --replay traces/<run_id>.jsonl
```

## 生产部署与多分支维护

- 生产部署、安全核对、Docker 启动与运维指南：[`docs/PRODUCTION_GUIDE.md`](docs/PRODUCTION_GUIDE.md)
- 开箱即用企业配置模板：[`examples/enterprise_config.json`](examples/enterprise_config.json) & [`Dockerfile`](Dockerfile)
- 开源协作与多分支维护：[`docs/BRANCHING_STRATEGY.md`](docs/BRANCHING_STRATEGY.md)

## License

MIT
