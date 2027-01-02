"""Tests for arc_llama.upstream — manager, caching, proxy."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from arc_llama.config import UpstreamConfig
from arc_llama.upstream import UpstreamManager, UpstreamModel


class FakeHttpxResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = ""):
        self.status_code = status_code
        self._json = json_data
        self.text = text
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._json or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    async def aread(self):
        return json.dumps(self._json).encode()

    async def aclose(self):
        pass


class FakeHttpxClient:
    """Minimal async httpx client mock."""

    def __init__(self, responses: dict[str, FakeHttpxResponse] | None = None, timeout: float = 5.0):
        self.timeout = timeout
        self._responses = responses or {}
        self.closed = False
        self.calls: list[tuple[str, str]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def get(self, url: str):
        self.calls.append(("GET", url))
        resp = self._responses.get(url)
        if resp is None:
            raise RuntimeError(f"No mock for {url}")
        return resp

    async def aclose(self):
        self.closed = True


@pytest.fixture
def sample_upstreams():
    return [
        UpstreamConfig(name="ollama", url="http://127.0.0.1:11434"),
        UpstreamConfig(name="remote", url="http://192.168.1.50:8080"),
    ]


class TestFetch:
    @pytest.mark.asyncio
    async def test_fetch_models(self, sample_upstreams, monkeypatch):
        mgr = UpstreamManager(sample_upstreams)
        fake_resp = FakeHttpxResponse(
            json_data={
                "data": [
                    {"id": "llama3.1", "object": "model"},
                    {"id": "mistral", "object": "model"},
                ]
            }
        )
        fake_client = FakeHttpxClient(
            {
                "http://127.0.0.1:11434/v1/models": fake_resp,
            }
        )
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: fake_client)

        models = await mgr.models()
        # Only the first upstream was mocked; the second will fail gracefully.
        assert len(models) == 2
        assert {m.id for m in models} == {"llama3.1", "mistral"}
        assert all(m.upstream_name == "ollama" for m in models)

    @pytest.mark.asyncio
    async def test_fetch_failure_does_not_erase_cache(self, sample_upstreams, monkeypatch):
        mgr = UpstreamManager(sample_upstreams)
        # Prime cache with a successful fetch
        fake_resp = FakeHttpxResponse(json_data={"data": [{"id": "llama3.1"}]})
        fake_client = FakeHttpxClient(
            {
                "http://127.0.0.1:11434/v1/models": fake_resp,
            }
        )
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: fake_client)
        await mgr.models()

        # Now simulate a failure on the next fetch
        fail_client = FakeHttpxClient({})
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: fail_client)
        # Force a re-fetch by manipulating the timestamp of the last try
        mgr._last_try["ollama"] = -1000
        await mgr.models()
        await mgr.refresh()
        assert fail_client.calls
        models = await mgr.models()
        # Should still have the cached result
        assert len(models) == 1
        assert models[0].id == "llama3.1"


class TestFindModel:
    @pytest.mark.asyncio
    async def test_find_existing(self, sample_upstreams, monkeypatch):
        mgr = UpstreamManager(sample_upstreams)
        fake_resp = FakeHttpxResponse(json_data={"data": [{"id": "llama3.1"}]})
        fake_client = FakeHttpxClient(
            {
                "http://127.0.0.1:11434/v1/models": fake_resp,
            }
        )
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: fake_client)
        await mgr.models()

        found = mgr.find_model("llama3.1")
        assert found is not None
        assert found.id == "llama3.1"
        assert found.upstream_name == "ollama"

    def test_find_missing(self, sample_upstreams):
        mgr = UpstreamManager(sample_upstreams)
        assert mgr.find_model("nonexistent") is None


class TestUpstreamStatus:
    @pytest.mark.asyncio
    async def test_upstreams_status(self, sample_upstreams, monkeypatch):
        mgr = UpstreamManager(sample_upstreams)
        fake_resp = FakeHttpxResponse(json_data={"data": [{"id": "llama3.1"}]})
        fake_client = FakeHttpxClient(
            {
                "http://127.0.0.1:11434/v1/models": fake_resp,
            }
        )
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: fake_client)
        await mgr.models()

        status = mgr.upstreams_status()
        assert len(status) == 2
        ollama = next(s for s in status if s["name"] == "ollama")
        assert ollama["model_count"] == 1
        assert ollama["last_fetch"] is not None
        remote = next(s for s in status if s["name"] == "remote")
        assert remote["model_count"] == 0  # fetch failed
        assert remote["last_fetch"] is None


class SwitchedOff(FakeHttpxClient):
    """Answers for the good server and never for the other one."""

    async def get(self, url: str):
        if "192.168.1.50" in url:
            self.calls.append(("GET", url))
            await asyncio.Event().wait()
        return await super().get(url)


class TestSwitchedOffUpstream:
    async def test_only_the_first_try_holds_a_chat_up(self, sample_upstreams, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr("arc_llama.upstream.time", SimpleNamespace(monotonic=lambda: clock[0]))
        good = FakeHttpxResponse(json_data={"data": [{"id": "llama3.1"}]})
        client = SwitchedOff({"http://127.0.0.1:11434/v1/models": good})
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: client)
        mgr = UpstreamManager(sample_upstreams)
        first = asyncio.create_task(mgr.models())
        await asyncio.sleep(0.05)
        assert not first.done()
        mgr._tries["remote"].cancel()  # what the 5 s limit does
        assert [m.id for m in await asyncio.wait_for(first, 2)] == ["llama3.1"]

        asked = len(client.calls)
        assert [m.id for m in await asyncio.wait_for(mgr.models(), 2)] == ["llama3.1"]
        assert len(client.calls) == asked  # within 30 s nobody is asked again

        clock[0] += 31
        for _ in range(3):
            assert [m.id for m in await asyncio.wait_for(mgr.models(), 2)] == ["llama3.1"]
        await asyncio.sleep(0.05)
        assert len(client.calls) == asked + 2  # both once, in the background
        status = {s["name"]: s["last_fetch"] for s in mgr.upstreams_status()}
        assert status == {"ollama": 0.0, "remote": None}
        clock[0] += 5
        status = {s["name"]: s["last_fetch"] for s in mgr.upstreams_status()}
        assert status == {"ollama": 5.0, "remote": None}
        await asyncio.wait_for(mgr.close(), 2)
        assert not mgr._tries

    async def test_a_new_model_is_found_without_waiting_for_the_next_refresh(self, sample_upstreams, monkeypatch):
        clock = [100.0]
        monkeypatch.setattr("arc_llama.upstream.time", SimpleNamespace(monotonic=lambda: clock[0]))
        models = {"data": [{"id": "old"}]}
        client = FakeHttpxClient({"http://127.0.0.1:11434/v1/models": FakeHttpxResponse(json_data=models)})
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: client)
        mgr = UpstreamManager(sample_upstreams[:1])
        await mgr.models()
        models["data"].append({"id": "new"})
        clock[0] += 3
        await mgr.models()
        assert mgr.find_model("new") is None
        await mgr.refresh()
        assert mgr.find_model("new") is not None

    async def test_two_without_a_name_are_both_there(self, monkeypatch):
        urls = ["http://127.0.0.1:1", "http://127.0.0.1:2"]
        client = FakeHttpxClient({f"{u}/v1/models": FakeHttpxResponse(json_data={"data": [{"id": u}]}) for u in urls})
        monkeypatch.setattr("arc_llama.upstream.httpx.AsyncClient", lambda **kw: client)
        mgr = UpstreamManager([UpstreamConfig(url=u) for u in urls])
        assert [m.id for m in await mgr.models()] == urls
        assert [s["model_count"] for s in mgr.upstreams_status()] == [1, 1]


def test_a_chat_for_a_model_that_just_appeared_upstream_gets_there(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from arc_llama.config import Config
    from arc_llama.server import create_app

    cfg = Config(upstreams=[UpstreamConfig(url="http://127.0.0.1:1")])
    cfg.paths.state_dir, cfg.tune.auto = str(tmp_path), False
    sent = []

    async def proxy(self, upstream, *args, **kwargs):
        sent.append(upstream.id)
        raise RuntimeError("far enough")

    async def refresh(self):
        self._cache["http://127.0.0.1:1"] = [UpstreamModel("new", "", "http://127.0.0.1:1")]

    async def models(self):
        return []

    for name, fake in (("proxy", proxy), ("refresh", refresh), ("models", models)):
        monkeypatch.setattr(UpstreamManager, name, fake)
    with TestClient(create_app(cfg), client=("127.0.0.1", 5)) as client:
        body = {"model": "new", "messages": [{"role": "user", "content": "hi"}]}
        assert client.post("/v1/chat/completions", json=body).status_code == 502
    assert sent == ["new"]
