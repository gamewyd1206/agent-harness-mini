"""Thread-safe per-tenant rate limiting (RPM) and daily token/cost quota manager."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any


@dataclass
class QuotaRule:
    """Rate limit and daily budget thresholds for a tenant."""

    max_requests_per_minute: int | None = None
    max_daily_cost_usd: float | None = None
    max_daily_tokens: int | None = None


@dataclass
class _TenantBucket:
    timestamps: deque[float]
    day: str
    tokens: int = 0
    cost_usd: float = 0.0


class QuotaManager:
    """Enforces cross-request per-tenant RPM and daily token/USD quotas."""

    def __init__(
        self,
        default_rule: QuotaRule | None = None,
        tenant_rules: dict[str, QuotaRule] | None = None,
    ) -> None:
        self.default_rule = default_rule
        self.tenant_rules = dict(tenant_rules or {})
        self._lock = threading.Lock()
        self._buckets: dict[str, _TenantBucket] = {}

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _rule_for(self, tenant_id: str) -> QuotaRule | None:
        return self.tenant_rules.get(tenant_id, self.default_rule)

    def _bucket_for(self, tenant_id: str, today: str) -> _TenantBucket:
        bucket = self._buckets.get(tenant_id)
        if bucket is None:
            bucket = _TenantBucket(timestamps=deque(), day=today)
            self._buckets[tenant_id] = bucket
        elif bucket.day != today:
            bucket.day = today
            bucket.tokens = 0
            bucket.cost_usd = 0.0
        return bucket

    def check_and_acquire(self, tenant_id: str) -> tuple[bool, str]:
        rule = self._rule_for(tenant_id)
        now = time.monotonic()
        today = self._today_utc()

        with self._lock:
            bucket = self._bucket_for(tenant_id, today)
            cutoff = now - 60.0
            while bucket.timestamps and bucket.timestamps[0] < cutoff:
                bucket.timestamps.popleft()

            if rule is not None:
                if rule.max_requests_per_minute is not None and len(bucket.timestamps) >= rule.max_requests_per_minute:
                    return False, f"Rate limit exceeded for tenant '{tenant_id}' ({rule.max_requests_per_minute} req/min)."
                if rule.max_daily_tokens is not None and bucket.tokens >= rule.max_daily_tokens:
                    return False, f"Daily token quota exceeded for tenant '{tenant_id}' ({bucket.tokens} >= {rule.max_daily_tokens})."
                if rule.max_daily_cost_usd is not None and bucket.cost_usd >= rule.max_daily_cost_usd:
                    return False, f"Daily cost quota exceeded for tenant '{tenant_id}' (${bucket.cost_usd:.6f} >= ${rule.max_daily_cost_usd:.6f})."

            bucket.timestamps.append(now)
            return True, ""

    def record_usage(self, tenant_id: str, tokens: int, cost_usd: float) -> None:
        today = self._today_utc()
        with self._lock:
            bucket = self._bucket_for(tenant_id, today)
            bucket.tokens += max(0, int(tokens))
            bucket.cost_usd += max(0.0, float(cost_usd))

    def snapshot(self, tenant_id: str) -> dict[str, Any]:
        now = time.monotonic()
        today = self._today_utc()
        with self._lock:
            bucket = self._bucket_for(tenant_id, today)
            cutoff = now - 60.0
            while bucket.timestamps and bucket.timestamps[0] < cutoff:
                bucket.timestamps.popleft()
            return {
                "tenant_id": tenant_id,
                "day": bucket.day,
                "requests_last_minute": len(bucket.timestamps),
                "daily_tokens": bucket.tokens,
                "daily_cost_usd": bucket.cost_usd,
            }
