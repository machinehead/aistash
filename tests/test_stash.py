import json

import httpx
import pytest

from aistash import Mode, ReplayMiss, make_client, normalise_body


class Upstream:
    def __init__(self, responder=None):
        self.calls = 0
        self.responder = responder or (lambda body: httpx.Response(200, json={"echo": body}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return self.responder(json.loads(request.content))


def client_for(upstream, db, **kw):
    return make_client(path=db, transport=httpx.MockTransport(upstream), **kw)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "c.db"


async def test_hit_miss_and_persistence(db):
    up = Upstream()
    for _ in range(2):  # second client = fresh storage on same file
        c = client_for(up, db)
        a = await c.post("http://x/v1/systemone", json={"state": "a"})
        b = await c.post("http://x/v1/systemone", json={"state": "a"})
        d = await c.post("http://x/v1/systemone", json={"state": "b"})
        assert a.json() == b.json() == {"echo": {"state": "a"}}
        assert d.json() == {"echo": {"state": "b"}}
        await c.aclose()
    assert up.calls == 2


async def test_key_ignores_irrelevant_fields_and_order(db):
    up = Upstream()
    c = client_for(up, db)
    await c.post(
        "http://x/v1/chat/completions", json={"model": "m", "messages": [], "user": "u1", "metadata": {"a": 1}}
    )
    r = await c.post("http://x/v1/chat/completions", json={"messages": [], "model": "m", "user": "u2"})
    assert r.extensions["aistash"]["hit"] is True
    r = await c.post("http://x/v1/chat/completions", json={"model": "other", "messages": []})
    assert r.extensions["aistash"]["hit"] is False
    assert up.calls == 2


async def test_salt_invalidates(db):
    up = Upstream()
    for salt in ("v1", "v2"):
        c = client_for(up, db, salt=salt)
        await c.post("http://x/v1/systemone", json={"q": 1})
    assert up.calls == 2


async def test_replay_only(db):
    up = Upstream()
    c = client_for(up, db)
    await c.post("http://x/v1/systemone", json={"q": 1})
    r = client_for(up, db, mode=Mode.REPLAY_ONLY)
    assert (await r.post("http://x/v1/systemone", json={"q": 1})).status_code == 200
    with pytest.raises(ReplayMiss):
        await r.post("http://x/v1/systemone", json={"q": 2})
    assert up.calls == 1


async def test_refresh_overwrites(db):
    n = {"v": 0}

    def responder(body):
        n["v"] += 1
        return httpx.Response(200, json={"v": n["v"]})

    up = Upstream(responder)
    await client_for(up, db).post("http://x/v1/systemone", json={"q": 1})
    c = client_for(up, db, mode="refresh")
    assert (await c.post("http://x/v1/systemone", json={"q": 1})).json() == {"v": 2}
    c2 = client_for(up, db)
    assert (await c2.post("http://x/v1/systemone", json={"q": 1})).json() == {"v": 2}


async def test_errors_truncated_and_streaming_not_cached(db):
    responses = iter(
        [
            httpx.Response(500, json={"e": 1}),
            httpx.Response(200, json={"choices": [{"finish_reason": "length"}]}),
            httpx.Response(200, json={"ok": 1}),
        ]
    )
    up = Upstream(lambda body: next(responses))
    c = client_for(up, db)
    url = "http://x/v1/chat/completions"
    assert (await c.post(url, json={"a": 1})).status_code == 500
    await c.post(url, json={"a": 1})
    assert up.calls == 2  # neither was stored
    await c.post(url, json={"a": 1})
    r = await c.post(url, json={"a": 1})
    assert r.extensions["aistash"]["hit"] is True
    s = Upstream()
    c2 = client_for(s, db)
    await c2.post(url, json={"stream": True})
    await c2.post(url, json={"stream": True})
    assert s.calls == 2


async def test_skip_nondeterministic(db):
    up = Upstream()
    c = client_for(up, db, skip_nondeterministic=True)
    url = "http://x/v1/chat/completions"
    for _ in range(2):
        await c.post(url, json={"temperature": 0.7})
    assert up.calls == 2
    for _ in range(2):
        await c.post(url, json={"temperature": 0.7, "seed": 1})
    assert up.calls == 3


async def test_stats_and_tokens(db):
    up = Upstream(lambda b: httpx.Response(200, json={"usage": {"total_tokens": 42}}))
    c = client_for(up, db)
    for _ in range(3):
        await c.post("http://x/v1/chat/completions", json={"a": 1})
    s = c.stash.stats
    assert (s.hits, s.misses, s.stores, s.tokens_saved) == (2, 1, 1, 84)


async def test_auth_header_not_persisted(db):
    up = Upstream()
    c = client_for(up, db)
    await c.post("http://x/v1/systemone", json={"q": 1}, headers={"authorization": "Bearer sekrit"})
    await c.aclose()
    assert b"sekrit" not in db.read_bytes()


async def test_gzip_response_roundtrip(db):
    import gzip

    raw = json.dumps({"z": 1}).encode()
    up = Upstream(lambda b: httpx.Response(200, content=gzip.compress(raw), headers={"content-encoding": "gzip"}))
    c = client_for(up, db)
    assert (await c.post("http://x/v1/systemone", json={"q": 1})).json() == {"z": 1}
    assert (await c.post("http://x/v1/systemone", json={"q": 1})).json() == {"z": 1}


def test_normalise_unknown_path_is_raw():
    assert normalise_body("/foo", b'{"b":1, "a":2}') == b'{"b":1, "a":2}'
    assert normalise_body("/v1/systemone", b'{"b":1, "a":2}') == b'{"a":2,"b":1}'
