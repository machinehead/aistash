"""Decides what is safe to store and extracts usage numbers from responses."""

from __future__ import annotations

import json
from typing import Any

_TRUNCATED = {"length", "max_tokens", "max_output_tokens"}


def _json(body: bytes) -> Any:
    try:
        return json.loads(body)
    except ValueError:
        return None


def is_streaming_request(body: bytes) -> bool:
    payload = _json(body)
    return isinstance(payload, dict) and payload.get("stream") is True


def is_nondeterministic_request(body: bytes) -> bool:
    payload = _json(body)
    if not isinstance(payload, dict):
        return False
    temperature = payload.get("temperature")
    options = payload.get("options")
    if temperature is None and isinstance(options, dict):
        temperature = options.get("temperature")
        seed = options.get("seed", payload.get("seed"))
    else:
        seed = payload.get("seed")
    return isinstance(temperature, int | float) and temperature > 0 and seed is None


def is_truncated_response(body: bytes) -> bool:
    """True when the model stopped because of a length limit, so the answer is incomplete."""
    payload = _json(body)
    if not isinstance(payload, dict):
        return False
    reasons = {payload.get("stop_reason"), payload.get("done_reason")}
    choices = payload.get("choices")
    if isinstance(choices, list):
        reasons |= {c.get("finish_reason") for c in choices if isinstance(c, dict)}
    details = payload.get("incomplete_details")
    if isinstance(details, dict):
        reasons.add(details.get("reason"))
    return bool(reasons & _TRUNCATED)


def usage_tokens(body: bytes) -> int:
    """Best-effort token count from OpenAI/Anthropic/Ollama usage fields; 0 if absent."""
    payload = _json(body)
    if not isinstance(payload, dict):
        return 0
    usage = payload.get("usage")
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, int):
            return total
        return sum(
            v
            for k, v in usage.items()
            if k in {"input_tokens", "output_tokens", "prompt_tokens", "completion_tokens"} and isinstance(v, int)
        )
    return sum(v for k in ("prompt_eval_count", "eval_count") if isinstance(v := payload.get(k), int))
