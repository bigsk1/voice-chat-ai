"""Compatibility helpers for OpenAI Chat Completions models."""

from collections.abc import Sequence
from typing import Any

from .chat_models import OPENAI_CHAT_MODELS


def build_openai_chat_payload(
    *,
    model: str,
    messages: Sequence[dict[str, Any]],
    max_completion_tokens: int,
    stream: bool = False,
) -> dict[str, Any]:
    """Build the shared low-latency Chat Completions request payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_completion_tokens": max_completion_tokens,
        "stream": stream,
    }

    # The built-in chat choices all support low-latency responses.
    if model in OPENAI_CHAT_MODELS:
        payload["reasoning_effort"] = "none"

    return payload
