"""One-line provider factory supporting OpenAI-compatible, Anthropic, Gemini, and local endpoints."""

from __future__ import annotations

import os

from .anthropic import AnthropicProvider
from .base import BaseProvider
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider


_OPENAI_COMPAT_PRESETS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
}


def create_provider(
    spec: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> BaseProvider:
    """Create a provider from a compact spec string such as 'deepseek:deepseek-chat' or 'gemini:gemini-2.5-flash'."""
    if spec == "mock" or spec.startswith("mock:"):
        return MockProvider()

    if ":" not in spec:
        raise ValueError(
            f"Invalid provider spec '{spec}'. Expected '<vendor>:<model>', e.g. 'openai:gpt-4o-mini', "
            "'deepseek:deepseek-chat', 'anthropic:claude-sonnet-4-20250514', 'gemini:gemini-2.5-flash', or 'mock'."
        )

    vendor, model = spec.split(":", 1)
    vendor = vendor.strip().lower()
    model = model.strip()

    if vendor in _OPENAI_COMPAT_PRESETS:
        default_url, env_var = _OPENAI_COMPAT_PRESETS[vendor]
        resolved_key = api_key if api_key is not None else os.getenv(env_var, "")
        resolved_url = base_url or os.getenv(f"{vendor.upper()}_BASE_URL") or default_url
        return OpenAICompatProvider(model=model, api_key=resolved_key, base_url=resolved_url)

    if vendor == "anthropic":
        return AnthropicProvider(model=model, api_key=api_key, base_url=base_url or "https://api.anthropic.com")

    if vendor == "gemini":
        return GeminiProvider(
            model=model,
            api_key=api_key,
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
        )

    if vendor == "custom":
        if not base_url:
            raise ValueError("Custom OpenAI-compatible provider requires base_url.")
        return OpenAICompatProvider(model=model, api_key=api_key, base_url=base_url)

    raise ValueError(f"Unsupported provider vendor: '{vendor}'")
