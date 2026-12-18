# Production Deployment & Security Guide (v1.0.0)

`agent-harness-mini` is designed as a zero-dependency **Enterprise Core Agent Harness** that can be embedded directly in Python services or deployed standalone as an HTTP microservice.

## 1. Multi-Tenant Security & Session Isolation

- Always construct a `RunContext(tenant_id=..., user_id=..., roles=...)` from your authenticated gateway / JWT layer—never trust client-supplied role claims blindly.
- `PolicyHook` reads the active `RunContext` from a `contextvars.ContextVar`, so a single `AgentRunner` instance is safe across threads and `asyncio` tasks.
- `HarnessHTTPServer` enforces `session.tenant_id == context.tenant_id` on both `/v1/runs` and `/v1/sessions/{id}/resume`, returning `403 Forbidden` on cross-tenant access.
- Always enable `RedactionHook(redact_emails=...)` when logs/traces or external LLM providers may encounter API keys, Bearer tokens, or PII.

## 2. Webhook SSRF Guard & Exact-Byte HMAC Verification

- In production, set `allow_private_hosts=False` on `WebhookOutputSink` (and `feishu_webhook_sink` / `wecom_webhook_sink` / `dingtalk_webhook_sink`) so user-configured URLs cannot target `127.0.0.1`, RFC1918 ranges, `.internal`, or cloud metadata (`169.254.169.254`).
- `WebhookOutputSink` signs the exact UTF-8 bytes sent on the wire (`X-Signature-256: sha256=<hex>`) and sends `X-Idempotency-Key: <run_id>`.
- Downstream receivers can verify authenticity in one call:

```python
from agent_harness import verify_webhook_signature

ok = verify_webhook_signature(raw_request_body_bytes, headers["X-Signature-256"], secret)
```

## 3. Pause / Resume Human-in-the-Loop (HITL)

1. Configure `PolicyHook` with `require_approval_for_dangerous=True` or `PolicyRule(effect="require_approval", ...)`.
2. When triggered, `runner.run(...)` pauses immediately with `stopped_reason == "waiting_approval"`, persists `PendingApproval` into `SessionStore`, and can route a notification card via `DeliveryRoute(..., on_reasons=("waiting_approval",))`.
3. Once approved in your UI / IM bot, call `POST /v1/sessions/{session_id}/resume` (or `runner.resume(session, approved=True)`).

## 4. Dead-Letter Queue (DLQ) & Operational Endpoints

- Configure `FileDeadLetterStore` (or `storage.dlq_dir` in JSON config) on `DeliveryPipeline`. Failed deliveries are captured atomically.
- Replay failed deliveries via `POST /v1/dlq/retry` or `pipeline.retry_dead_letters()`.
- Scrape `GET /metrics` with Prometheus (`agent_harness_runs_total`, `agent_harness_runs_by_reason`, `agent_harness_tokens_total`, `agent_harness_cost_usd_total`, `agent_harness_errors_total`, `agent_harness_dlq_pending`).
- Inspect tenant rate-limit & daily usage via `GET /v1/quotas/{tenant_id}`.

## 5. Unattended Autonomous Goal Mode (`GoalRunner`, v1.1.0)

- Use `GoalRunner` with `FileGoalStore` and deterministic verifiers (`command_verifier`, `file_exists_verifier`, or custom `GoalVerifier`) so long-running jobs only stop when verification passes or guardrails (`max_cycles`, `max_wall_seconds`, `max_cost_usd`, `max_total_tokens`, `max_stall_cycles`, `waiting_approval`, `CancelToken`) trigger.
- HTTP Service Background Goal API (all `/v1/*` endpoints require API key auth & enforce tenant isolation):
  - `POST /v1/goals` -> starts an unattended goal in a background thread and returns `202 Accepted` with `GoalState`.
  - `GET /v1/goals` / `GET /v1/goals/{goal_id}` -> inspect tenant goals, cycle history, token/cost accumulation, and status.
  - `POST /v1/goals/{goal_id}/cancel` -> cooperatively cancels a running goal immediately.
  - `POST /v1/goals/{goal_id}/resume` -> resumes an interrupted, paused (`waiting_approval`), or timed-out goal from its persisted checkpoint.
  - Prometheus exposes `agent_harness_goals_active` gauge on `GET /metrics`.

## 6. A2A & A2UI Open Protocol Interoperability (v1.2.0)

- **A2A (Agent2Agent Protocol)**:
  - Public discovery at `GET /.well-known/agent-card.json` (and `/.well-known/agent.json`).
  - Authenticated JSON-RPC 2.0 endpoint at `POST /a2a` (`message/send`, `message/stream` SSE, `tasks/get`, `tasks/cancel`) with tenant-scoped task isolation (`-32003` on cross-tenant access) and `waiting_approval` mapped to `input-required`.
  - Use `A2AClient(url).to_tool_spec()` to mount remote A2A agents as tools with `X-Tenant-ID` / `X-Request-ID` propagation.
- **A2UI (Agent-to-User Interface Protocol v0.8 / v0.9)**:
  - `render_approval_surface()`, `render_result_surface()`, `render_goal_surface()`, and `validate_a2ui_messages()` enforce the trusted `DEFAULT_A2UI_COMPONENTS` allowlist.
  - Query `GET /v1/goals/{goal_id}?format=a2ui` for declarative goal cards and submit client clicks (`approve`, `reject`, `cancel_goal`, `resume_goal`) to `POST /v1/a2ui/action`.

## 7. Docker Quick Deploy

```bash
docker build -t agent-harness-mini:1.0.0 .
docker run -d --name agent-harness \
  -p 8080:8080 \
  -e DEEPSEEK_API_KEY="your-key" \
  -v $(pwd)/my_config.json:/app/examples/enterprise_config.json:ro \
  agent-harness-mini:1.0.0 \
  agent-harness --config /app/examples/enterprise_config.json --serve 0.0.0.0:8080 --api-key "gateway-secret"
```
