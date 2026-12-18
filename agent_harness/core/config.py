"""Declarative JSON configuration loader for assembling an enterprise AgentRunner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from ..providers import ProviderRouter, create_provider
from .context import make_llm_compactor, summarize_messages
from .delivery import (
    DeliveryPipeline,
    DeliveryRoute,
    FileDeadLetterStore,
    FileOutputSink,
    WebhookOutputSink,
    dingtalk_webhook_sink,
    feishu_webhook_sink,
    wecom_webhook_sink,
)
from .hooks import BaseHook
from .policy import PolicyHook, PolicyRule, RedactionHook
from .quota import QuotaManager, QuotaRule
from .runner import AgentRunner
from .skills import SkillRegistry
from .storage import FileArtifactStore, FileSessionStore, create_artifact_read_tool
from .subagent import SubagentConfig, create_subagent_tool
from .tools import ToolRegistry

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            if var_name in os.environ:
                return os.environ[var_name]
            return default_val if default_val is not None else ""

        return _ENV_VAR_RE.sub(_replace, value)
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    return value


def _build_provider(cfg: Any):
    if isinstance(cfg, str):
        return create_provider(cfg)
    if isinstance(cfg, list):
        return ProviderRouter([_build_provider(item) for item in cfg])
    if isinstance(cfg, dict):
        if "providers" in cfg:
            return ProviderRouter(
                [_build_provider(item) for item in cfg["providers"]],
                failure_threshold=int(cfg.get("failure_threshold", 3)),
                cooldown_s=float(cfg.get("cooldown_s", 30.0)),
            )
        return create_provider(cfg["spec"], api_key=cfg.get("api_key"), base_url=cfg.get("base_url"))
    raise ValueError(f"Invalid provider config: {cfg!r}")


def _build_quota(cfg: dict[str, Any] | None) -> QuotaManager | None:
    if not cfg:
        return None
    def_raw = cfg.get("default")
    default_rule = QuotaRule(**def_raw) if isinstance(def_raw, dict) else None
    tenant_rules = {
        tid: QuotaRule(**rule_dict)
        for tid, rule_dict in (cfg.get("tenants") or {}).items()
        if isinstance(rule_dict, dict)
    }
    return QuotaManager(default_rule=default_rule, tenant_rules=tenant_rules)


def _build_output_pipeline(sinks_cfg: list[dict[str, Any]] | None, dlq_dir: str | None) -> DeliveryPipeline | None:
    if not sinks_cfg and not dlq_dir:
        return None
    routes: list[DeliveryRoute] = []
    for item in sinks_cfg or []:
        kind = str(item.get("type", "file")).lower()
        on_reasons = tuple(item.get("on_reasons") or ())
        allow_private = bool(item.get("allow_private_hosts", True))
        if kind == "file":
            sink = FileOutputSink(item["path"], fmt=item.get("format", "markdown"), append=bool(item.get("append", False)))
        elif kind == "webhook":
            sink = WebhookOutputSink(
                item["url"],
                secret=item.get("secret"),
                headers=item.get("headers"),
                allow_private_hosts=allow_private,
            )
        elif kind == "feishu":
            sink = feishu_webhook_sink(
                item["url"],
                title=item.get("title", "Agent Harness Report"),
                secret=item.get("secret"),
                allow_private_hosts=allow_private,
            )
        elif kind == "wecom":
            sink = wecom_webhook_sink(
                item["url"],
                title=item.get("title", "Agent Harness Report"),
                allow_private_hosts=allow_private,
            )
        elif kind == "dingtalk":
            sink = dingtalk_webhook_sink(
                item["url"],
                title=item.get("title", "Agent Harness Report"),
                allow_private_hosts=allow_private,
            )
        else:
            raise ValueError(f"Unsupported output sink type: {kind!r}")
        routes.append(DeliveryRoute(sink=sink, on_reasons=on_reasons))

    dlq_store = FileDeadLetterStore(dlq_dir) if dlq_dir else None
    return DeliveryPipeline(routes, dead_letter_store=dlq_store)


def load_runner_from_config(config: dict[str, Any] | str | Path) -> AgentRunner:
    """Assemble an enterprise AgentRunner from a JSON file path or dict (with ${ENV_VAR} expansion)."""
    from ..branches import get_branch

    if isinstance(config, (str, Path)):
        raw_cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    else:
        raw_cfg = dict(config)
    cfg = _expand_env_vars(raw_cfg)

    branch_name = str(cfg.get("branch", "general"))
    preset = get_branch(branch_name)
    workspace = Path(cfg.get("workspace", ".")).resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    provider = _build_provider(cfg.get("provider", "mock"))
    storage_cfg = cfg.get("storage") or {}
    session_store = FileSessionStore(storage_cfg["session_dir"]) if storage_cfg.get("session_dir") else None
    artifact_store = FileArtifactStore(storage_cfg["artifact_dir"]) if storage_cfg.get("artifact_dir") else None
    trace_dir = storage_cfg.get("trace_dir", cfg.get("trace_dir", "traces"))
    dlq_dir = storage_cfg.get("dlq_dir")

    tools_list = list(preset.build_tools(workspace))
    if artifact_store is not None:
        tools_list.append(create_artifact_read_tool(artifact_store))

    system_prompt = str(cfg.get("system_prompt") or preset.system_prompt)
    skills_dirs = cfg.get("skills_dirs") or []
    if skills_dirs:
        skill_reg = SkillRegistry()
        skill_reg.discover(skills_dirs)
        idx = skill_reg.prompt_index()
        if idx:
            system_prompt = f"{system_prompt}\n\n{idx}"
        tools_list.append(skill_reg.build_tool())

    hooks: list[BaseHook] = []
    redaction_cfg = cfg.get("redaction")
    if redaction_cfg:
        redact_emails = bool(redaction_cfg.get("redact_emails", False)) if isinstance(redaction_cfg, dict) else False
        redact_phones = bool(redaction_cfg.get("redact_phones", False)) if isinstance(redaction_cfg, dict) else False
        hooks.append(RedactionHook(redact_emails=redact_emails, redact_phones=redact_phones))

    policy_cfg = cfg.get("policy")
    if isinstance(policy_cfg, dict):
        rules = [
            PolicyRule(
                effect=r["effect"],
                tools=tuple(r.get("tools") or ()),
                roles=tuple(r.get("roles") or ()),
                tenants=tuple(r.get("tenants") or ()),
                reason=str(r.get("reason", "")),
            )
            for r in (policy_cfg.get("rules") or [])
        ]
        hooks.append(PolicyHook(rules, require_approval_for_dangerous=bool(policy_cfg.get("require_approval_for_dangerous", True))))

    quota_manager = _build_quota(cfg.get("quota"))
    subagent_cfg = cfg.get("subagent")
    if isinstance(subagent_cfg, dict) and subagent_cfg.get("enabled", True):
        sub_conf = SubagentConfig(
            max_depth=int(subagent_cfg.get("max_depth", 2)),
            default_max_steps=int(subagent_cfg.get("default_max_steps", 6)),
            max_cost_usd=subagent_cfg.get("max_cost_usd"),
            max_total_tokens=subagent_cfg.get("max_total_tokens"),
            allowed_branches=tuple(subagent_cfg.get("allowed_branches") or ()),
        )
        tools_list.append(
            create_subagent_tool(
                provider,
                workspace=workspace,
                config=sub_conf,
                hooks=hooks,
                trace_dir=trace_dir,
                quota_manager=quota_manager,
                artifact_store=artifact_store,
            )
        )

    registry = ToolRegistry(tools_list, artifact_store=artifact_store)

    compactor_mode = cfg.get("compactor")
    if compactor_mode == "summarize":
        compactor = summarize_messages
    elif compactor_mode == "llm":
        compactor = make_llm_compactor(provider)
    else:
        compactor = None

    pipeline = _build_output_pipeline(cfg.get("output_sinks"), dlq_dir)

    return AgentRunner(
        provider=provider,
        tools=registry,
        system_prompt=system_prompt,
        branch_name=preset.name,
        max_steps=int(cfg.get("max_steps", preset.default_max_steps)),
        max_total_tokens=cfg.get("max_total_tokens"),
        max_cost_usd=cfg.get("max_cost_usd"),
        hooks=hooks,
        trace_dir=trace_dir,
        session_store=session_store,
        output_sinks=pipeline,
        compactor=compactor,
        quota_manager=quota_manager,
        response_schema=cfg.get("response_schema"),
        dry_run=bool(cfg.get("dry_run", False)),
        stream_tokens=bool(cfg.get("stream_tokens", False)),
    )
