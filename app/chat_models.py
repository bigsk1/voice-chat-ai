"""Chat model choices and migrations for settings saved by older releases."""

import os

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"

OPENAI_CHAT_MODELS = {
    "gpt-6.1-terra": "GPT-6.1 Terra",
    "gpt-6-luna": "GPT-6 Luna",
    "gpt-5.6-luna": "GPT-5.6 Luna",
    "gpt-5.4-mini": "GPT-5.4 mini",
    "gpt-5.4-nano": "GPT-5.4 nano",
    "gpt-5.2": "GPT-5.2",
}

_OPENAI_REPLACEMENTS = {
    "gpt-5-mini": "gpt-6.1-terra",
    "gpt-5-mini-2025-08-07": "gpt-6.1-terra",
    "gpt-4o": "gpt-6-luna",
    "gpt-4o-2024-05-13": "gpt-6-luna",
    "gpt-4o-2024-08-06": "gpt-6-luna",
    "gpt-4o-2024-11-20": "gpt-6-luna",
    "gpt-4o-mini": "gpt-6-luna",
    "gpt-4o-mini-2024-07-18": "gpt-6-luna",
}


def normalize_openai_model(model: str | None, *, hosted: bool = False) -> str:
    """Enhanced and image analysis always use OpenAI, even with a custom chat URL."""
    model = (model or "").strip() or DEFAULT_OPENAI_MODEL
    url = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
    if not hosted and url and url != OPENAI_CHAT_URL:
        return model
    return _OPENAI_REPLACEMENTS.get(model, model)


def normalize_anthropic_model(model: str | None) -> str:
    model = (model or "").strip() or DEFAULT_ANTHROPIC_MODEL
    url = os.getenv("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
    if url and url != "https://api.anthropic.com":
        return model
    if model in {"claude-sonnet-4-5", "claude-sonnet-4-5-20250929"}:
        return DEFAULT_ANTHROPIC_MODEL
    return model
