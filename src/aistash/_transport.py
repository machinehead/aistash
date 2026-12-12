from __future__ import annotations

import enum
from dataclasses import dataclass
from functools import partial

import httpx
from hishel import AsyncBaseStorage, Headers, Request, Response

from ._keys import KeyFunc, default_key
from ._policy import is_nondeterministic_request, is_streaming_request, is_truncated_response, usage_tokens

# Body is stored decoded, so encoding/length headers from upstream no longer describe it.
_DROPPED_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}


class Mode(str, enum.Enum):
    READ_WRITE = "read_write"
    REPLAY_ONLY = "replay_only"
    REFRESH = "refresh"


class ReplayMiss(RuntimeError):
    """Raised in replay_only mode when no stored response matches the request."""


@dataclass
class Stats:
    hits: int = 0
    misses: int = 0
    stores: int = 0
    skipped: int = 0
    tokens_saved: int = 0


def _to_internal_headers(headers: httpx.Headers) -> Headers:
    grouped: dict[str, list[str]] = {}
    for key, value in headers.multi_items():
        if key.lower() not in _DROPPED_HEADERS:
            grouped.setdefault(key, []).append(value)
    return Headers(grouped)


def _to_httpx_headers(headers: Headers, length: int) -> list[tuple[bytes, bytes]]:
    pairs = [(k.encode(), v.encode()) for k in headers for v in headers.get_list(k) or []]
    pairs.append((b"content-length", str(length).encode()))
    return pairs


async def _once(data: bytes):
    yield data


class StashTransport(httpx.AsyncBaseTransport):
    """Caches POST (and other) responses by a key derived from the request body.

    Only successful, complete, non-streaming responses are stored. Request headers
    are never persisted, so credentials do not reach the storage backend.
    """

    def __init__(
        self,
        next_transport: httpx.AsyncBaseTransport,
        storage: AsyncBaseStorage,
        *,
        mode: Mode = Mode.READ_WRITE,
        salt: str = "",
        key_func: KeyFunc | None = None,
        skip_nondeterministic: bool = False,
        ttl: float | None = None,
    ) -> None:
        self._next = next_transport
        self._storage = storage
        self._mode = Mode(mode)
        self._key = key_func or partial(default_key, salt=salt)
        self._skip_nondeterministic = skip_nondeterministic
        self._ttl = ttl
        self.stats = Stats()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        if not self._cacheable_request(request, body):
            self.stats.skipped += 1
            if self._mode is Mode.REPLAY_ONLY:
                raise ReplayMiss(f"uncacheable request in replay_only mode: {request.method} {request.url}")
            return await self._next.handle_async_request(request)

        key = self._key(request, body)
        if self._mode is not Mode.REFRESH:
            entries = await self._storage.get_entries(key)
            if entries:
                return await self._replay(entries[0].response)
        if self._mode is Mode.REPLAY_ONLY:
            self.stats.misses += 1
            raise ReplayMiss(f"no stored response for {request.method} {request.url} (key {key[:12]})")

        self.stats.misses += 1
        upstream = await self._next.handle_async_request(request)
        if not (200 <= upstream.status_code < 300):
            return upstream
        decoded = await upstream.aread()
        await upstream.aclose()
        if is_truncated_response(decoded):
            self.stats.skipped += 1
        else:
            await self._store(key, request, upstream, decoded)
        return httpx.Response(
            upstream.status_code,
            headers=[(k, v) for k, v in upstream.headers.multi_items() if k.lower() not in _DROPPED_HEADERS]
            + [("content-length", str(len(decoded)))],
            content=decoded,
            extensions={**upstream.extensions, "aistash": {"hit": False}},
        )

    def _cacheable_request(self, request: httpx.Request, body: bytes) -> bool:
        if is_streaming_request(body):
            return False
        return not (self._skip_nondeterministic and is_nondeterministic_request(body))

    async def _store(self, key: str, request: httpx.Request, upstream: httpx.Response, decoded: bytes) -> None:
        if self._mode is Mode.REFRESH:
            for old in await self._storage.get_entries(key):
                await self._storage.remove_entry(old.id)
        entry = await self._storage.create_entry(
            # Headers deliberately omitted: they may hold API keys.
            Request(method=request.method, url=str(request.url)),
            Response(
                status_code=upstream.status_code,
                headers=_to_internal_headers(upstream.headers),
                stream=_once(decoded),
            ),
            key,
            ttl=self._ttl,
        )
        # The entry is persisted only once its stream has been read to the end.
        async for _ in entry.response.stream:  # type: ignore[union-attr]
            pass
        self.stats.stores += 1

    async def _replay(self, stored: Response) -> httpx.Response:
        assert stored.stream is not None
        content = b"".join([chunk async for chunk in stored.stream])  # type: ignore[union-attr]
        self.stats.hits += 1
        self.stats.tokens_saved += usage_tokens(content)
        return httpx.Response(
            stored.status_code,
            headers=_to_httpx_headers(stored.headers, len(content)),
            content=content,
            extensions={"aistash": {"hit": True}},
        )

    async def aclose(self) -> None:
        await self._next.aclose()
        await self._storage.close()
