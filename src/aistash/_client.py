from __future__ import annotations

from pathlib import Path

import httpx
from hishel import AsyncBaseStorage, AsyncSqliteStorage

from ._keys import KeyFunc
from ._transport import Mode, StashTransport


def make_client(
    *,
    path: str | Path = "aistash.db",
    storage: AsyncBaseStorage | None = None,
    mode: Mode | str = Mode.READ_WRITE,
    salt: str = "",
    key_func: KeyFunc | None = None,
    skip_nondeterministic: bool = False,
    ttl: float | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    **client_kwargs,
) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` that caches AI model calls.

    Pass it as ``http_client=`` to OpenAI, Anthropic, pydantic-ai, Ollama, ... clients.
    The transport is exposed as ``client.stash`` (e.g. ``client.stash.stats.hits``).
    """
    stash = StashTransport(
        transport or httpx.AsyncHTTPTransport(),
        storage or AsyncSqliteStorage(database_path=Path(path)),
        mode=Mode(mode),
        salt=salt,
        key_func=key_func,
        skip_nondeterministic=skip_nondeterministic,
        ttl=ttl,
    )
    client_kwargs.setdefault("timeout", 300.0)
    client = httpx.AsyncClient(transport=stash, **client_kwargs)
    client.stash = stash  # type: ignore[attr-defined]
    return client
