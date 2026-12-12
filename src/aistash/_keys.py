"""Cache-key canonicalisation per AI API shape.

Each normaliser drops request fields that do not influence the model's answer
(metadata, user ids, ...) so semantically identical calls share a key. Unknown
fields are kept: a new parameter may change the answer, and a spurious miss is
cheaper than a wrong hit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import httpx

KeyFunc = Callable[[httpx.Request, bytes], str]

_OPENAI_IGNORED = {"metadata", "user", "store", "stream_options", "service_tier", "safety_identifier"}
_ANTHROPIC_IGNORED = {"metadata", "service_tier"}
_OLLAMA_IGNORED = {"keep_alive"}

# Matched against the request path suffix, first hit wins.
_SHAPES: tuple[tuple[str, frozenset[str]], ...] = (
    ("/chat/completions", frozenset(_OPENAI_IGNORED)),
    ("/completions", frozenset(_OPENAI_IGNORED)),
    ("/responses", frozenset(_OPENAI_IGNORED)),
    ("/embeddings", frozenset(_OPENAI_IGNORED)),
    ("/v1/messages", frozenset(_ANTHROPIC_IGNORED)),
    ("/api/chat", frozenset(_OLLAMA_IGNORED)),
    ("/api/generate", frozenset(_OLLAMA_IGNORED)),
    ("/api/embed", frozenset(_OLLAMA_IGNORED)),
    ("/v1/systemone", frozenset()),
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def normalise_body(path: str, body: bytes) -> bytes:
    """Canonical bytes for ``body``; the raw body when the shape is unknown or not a JSON object."""
    ignored = next((drop for suffix, drop in _SHAPES if path.endswith(suffix)), None)
    if ignored is None:
        return body
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    if not isinstance(payload, dict):
        return body
    return _canonical_json({k: v for k, v in payload.items() if k not in ignored})


def default_key(request: httpx.Request, body: bytes, *, salt: str = "") -> str:
    material = b"\0".join(
        [
            salt.encode(),
            request.method.encode(),
            str(request.url).encode(),
            normalise_body(request.url.path, body),
        ]
    )
    return hashlib.sha256(material).hexdigest()
