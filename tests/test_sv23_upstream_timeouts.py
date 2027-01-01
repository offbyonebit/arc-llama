"""Tests for SV23: upstream timeouts, broken streams, and offline model marking."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config, ServerConfig, UpstreamConfig
from arc_llama.server import create_app
from arc_llama.upstream import UpstreamManager, UpstreamModel


class _FakeClient:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeStream:
    status_code = 200
    headers = {"content-type": "text/event-stream"}

    def __init__(self, *, mode: str = "die_mid") -> None:
        self.mode = mode
        self.closed = False

    async def aiter_raw(self):
        if self.mode == "die_mid":
            yield b"data: chunk0\n\n"
            raise httpx.ReadError("connection reset")
        if self.mode == "stall_mid":
            yield b"data: chunk0\n\n"
            await asyncio.sleep(5.0)
        if self.mode == "stall_first":
            await asyncio.sleep(5.0)

    async def aread(self) -> bytes:
        if self.mode == "stall_first":
            await asyncio.sleep(5.0)
        return b"{}"

    async def aclose(self) -> None:
        self.closed = True


class _EmptyRouter:
    def __init__(self, cfg: Config, **_kw: Any) -> None:
        self.cfg = cfg
        self._servers: dict[str, Any] = {}
        self.inflight = 0
        self.last_activity = 0.0

    def all_models(self) -> list[Any]:
        return []

    def status(self) -> dict[str, Any]:
        return {"models": [], "gpus": []}

    async def shutdown(self) -> None:
        pass


@pytest.mark.asyncio
async def test_proxy_sets_bounded_connect_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_timeouts: list[Any] = []

    class _CapClient:
        def __init__(self, url: str, timeout: Any = None, **_kw: Any) -> None:
            seen_timeouts.append(timeout)

        def build_request(self, method: str, url: str, content: bytes, headers: dict[str, str]):
            return httpx.Request(method, url, content=content, headers=headers)

        async def send(self, req: httpx.Request, stream: bool = False):
            raise httpx.ConnectTimeout("timed out connecting")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr("arc_llama.http_client.async_http_client", _CapClient)
    mgr = UpstreamManager([UpstreamConfig(name="box2", url="http://127.0.0.1:19999")])
    with pytest.raises(httpx.ConnectTimeout):
        await mgr.proxy(
            UpstreamModel("m", "box2", "http://127.0.0.1:19999"),
            "/v1/chat/completions",
            b"{}",
            {"Content-Type": "application/json"},
        )
    assert len(seen_timeouts) == 1
    assert isinstance(seen_timeouts[0], httpx.Timeout)
    assert seen_timeouts[0].connect == 10.0


@pytest.mark.parametrize(
    "exc,expected_status",
    [
        (httpx.ConnectTimeout("dead host"), 504),
        (httpx.ConnectError("refused"), 502),
    ],
)
def test_unreachable_upstream_fails_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_status: int,
) -> None:
    import arc_llama.server as server_mod

    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437),
        upstreams=[UpstreamConfig(name="box2", url="http://127.0.0.1:19999")],
    )
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False

    async def fake_models(self: UpstreamManager) -> list[UpstreamModel]:
        self._cache["box2"] = [UpstreamModel("m", "box2", "http://127.0.0.1:19999")]
        return list(self._cache["box2"])

    async def fake_proxy(self: UpstreamManager, *args, **kwargs):
        raise exc

    monkeypatch.setattr(server_mod, "Router", _EmptyRouter)
    monkeypatch.setattr(UpstreamManager, "models", fake_models)
    monkeypatch.setattr(UpstreamManager, "proxy", fake_proxy)
    with TestClient(create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])) as c:
        resp = c.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == expected_status


@pytest.mark.parametrize("mode", ["die_mid", "stall_mid"])
def test_stream_failure_or_idle_timeout_yields_sse_error_and_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    import arc_llama.server as server_mod

    cfg = Config(
        server=ServerConfig(
            host="127.0.0.1",
            port=11437,
            inference_first_response_seconds=0.5,
            inference_stream_idle_seconds=0.1,
        ),
        upstreams=[UpstreamConfig(name="box2", url="http://127.0.0.1:19999")],
    )
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False
    holder: dict[str, Any] = {}

    async def fake_models(self: UpstreamManager) -> list[UpstreamModel]:
        self._cache["box2"] = [UpstreamModel("m", "box2", "http://127.0.0.1:19999")]
        return list(self._cache["box2"])

    async def fake_proxy(self: UpstreamManager, *args, **kwargs):
        holder["client"] = _FakeClient()
        holder["stream"] = _FakeStream(mode=mode)
        return holder["client"], holder["stream"]

    monkeypatch.setattr(server_mod, "Router", _EmptyRouter)
    monkeypatch.setattr(UpstreamManager, "models", fake_models)
    monkeypatch.setattr(UpstreamManager, "proxy", fake_proxy)
    with TestClient(create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])) as c:
        with c.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ) as resp:
            raw = b"".join(resp.iter_bytes())
    assert b"chunk0" in raw
    assert b"upstream_interrupted" in raw
    assert holder["stream"].closed
    assert holder["client"].closed


def test_first_byte_timeout_returns_504_non_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    cfg = Config(
        server=ServerConfig(
            host="127.0.0.1",
            port=11437,
            inference_first_response_seconds=0.1,
        ),
        upstreams=[UpstreamConfig(name="box2", url="http://127.0.0.1:19999")],
    )
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False
    holder: dict[str, Any] = {}

    async def fake_models(self: UpstreamManager) -> list[UpstreamModel]:
        self._cache["box2"] = [UpstreamModel("m", "box2", "http://127.0.0.1:19999")]
        return list(self._cache["box2"])

    async def fake_proxy(self: UpstreamManager, *args, **kwargs):
        holder["client"] = _FakeClient()
        holder["stream"] = _FakeStream(mode="stall_first")
        return holder["client"], holder["stream"]

    monkeypatch.setattr(server_mod, "Router", _EmptyRouter)
    monkeypatch.setattr(UpstreamManager, "models", fake_models)
    monkeypatch.setattr(UpstreamManager, "proxy", fake_proxy)
    with TestClient(create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])) as c:
        resp = c.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        )
    assert resp.status_code == 504
    assert holder["stream"].closed
    assert holder["client"].closed


def test_failed_refresh_marks_models_offline_and_recovery_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.http_client as http_client_mod
    import arc_llama.server as server_mod

    up = UpstreamConfig(name="box2", url="http://box2.test")
    cfg = Config(server=ServerConfig(host="127.0.0.1", port=11437), upstreams=[up])
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False
    state = {"up": True}

    def handler(_req: httpx.Request) -> httpx.Response:
        if state["up"]:
            return httpx.Response(200, content=json.dumps({"data": [{"id": "m1"}]}))
        raise httpx.ConnectError("box2 is down")

    def make_client(url: str = "", **kw: Any) -> httpx.AsyncClient:
        kw.pop("httpx_module", None)
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)

    monkeypatch.setattr(server_mod, "Router", _EmptyRouter)
    monkeypatch.setattr(http_client_mod, "async_http_client", make_client)
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        first = c.get("/v1/models").json()["data"]
        assert first[0]["id"] == "m1"
        assert first[0]["metadata"]["offline"] is False
        st = app.state.upstream_mgr.upstreams_status()[0]
        assert st["online"] is True and st["offline"] is False

        # Drop the upstream and force refresh.
        state["up"] = False
        app.state.upstream_mgr._last_try["box2"] = -1000.0
        asyncio.run(app.state.upstream_mgr.refresh())
        second = c.get("/v1/models").json()["data"]
        assert second[0]["id"] == "m1"
        assert second[0]["metadata"]["offline"] is True
        st = app.state.upstream_mgr.upstreams_status()[0]
        assert st["online"] is False and st["offline"] is True

        # Bring upstream back and confirm offline clears.
        state["up"] = True
        app.state.upstream_mgr._last_try["box2"] = -1000.0
        asyncio.run(app.state.upstream_mgr.refresh())
        third = c.get("/v1/models").json()["data"]
        assert third[0]["id"] == "m1"
        assert third[0]["metadata"]["offline"] is False
        st = app.state.upstream_mgr.upstreams_status()[0]
        assert st["online"] is True and st["offline"] is False
