# aistash

HTTP-level cache for AI model calls. Hand it to any client that accepts an `httpx` client
(OpenAI, Anthropic, pydantic-ai, Ollama, ...) and repeated identical requests are served from
a [hishel](https://hishel.com) storage (SQLite by default) instead of the network.

hishel 2.x never serves POST responses from cache, so aistash keys on method + URL + a
canonicalised body and talks to hishel's public storage API directly.

```python
from aistash import make_client

client = make_client(path="llm-cache.db", salt="prompt-v3")
# openai.AsyncOpenAI(http_client=client), pydantic-ai, ...
```

- **Key canonicalisation**: OpenAI-style, Anthropic, Ollama and `/v1/systemone` bodies are
  normalised (sorted keys, non-answer fields like `metadata`/`user` dropped); other bodies hash raw.
  Custom: `make_client(key_func=lambda request, body: ...)`.
- **Modes**: `read_write` (default), `replay_only` (a miss raises `ReplayMiss`, for deterministic
  tests/evals), `refresh` (always call upstream and overwrite).
- **`salt`** namespaces keys; change it when a prompt template or schema changes.
- **Not cached**: non-2xx, truncated outputs (`finish_reason: length`, `max_tokens`), streaming
  requests; `skip_nondeterministic=True` also skips `temperature > 0` without a seed.
- **Stats**: `client.stash.stats` (hits, misses, stores, skipped, tokens_saved). Each response has
  `response.extensions["aistash"]["hit"]`.
- Request headers (API keys) are never written to storage.

Requires hishel 2.x (`hishel[async]`). Async only for now.
