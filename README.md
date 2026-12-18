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
- **可控执行与契约输出（Runtime Control）**：`run_stream()` 实时事件流、`CancelToken` 协同取消、`max_total_tokens` / `max_cost_usd` 硬预算熔断、只读工具并发执行、`response_schema` 结构化 JSON 校验与自纠错重试。
- **可插拔持久化与场景分支（Pluggable Storage & Branches）**：抽象 `SessionStore` 与 `TraceSink` 协议（内置 Memory 与 JSONL File 实现，易于扩展至 Postgres/Redis/OTel），并自带 `general` / `coding` / `design` / `creative` / `research` 5 个即插即用场景预设。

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
│   ├── runner.py       # run_stream / resume_stream / 并发只读工具 / 预算与循环熔断
│   └── trace.py        # JSONL 轨迹回放与评测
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

### 3. 命令行使用

在项目根目录创建 `.env`（参考 `.env.example`，CLI 会自动加载）：

```bash
python -m agent_harness --list-branches
python -m agent_harness --branch coding --provider deepseek:deepseek-chat "检查当前目录结构并总结"
python -m agent_harness --branch coding --provider deepseek:deepseek-chat --session traces/dev.session.jsonl --interactive
python -m agent_harness --replay traces/<run_id>.jsonl
```

## 开源协作与多分支维护

详见 [`docs/BRANCHING_STRATEGY.md`](docs/BRANCHING_STRATEGY.md)。

## License

MIT
