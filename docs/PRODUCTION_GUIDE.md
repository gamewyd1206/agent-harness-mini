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

## 5. Docker Quick Deploy

```bash
docker build -t agent-harness-mini:1.0.0 .
docker run -d --name agent-harness \
  -p 8080:8080 \
  -e DEEPSEEK_API_KEY="your-key" \
  -v $(pwd)/my_config.json:/app/examples/enterprise_config.json:ro \
  agent-harness-mini:1.0.0 \
  agent-harness --config /app/examples/enterprise_config.json --serve 0.0.0.0:8080 --api-key "gateway-secret"
```
