from __future__ import annotations

import asyncio
import json
import re
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport as _ASGITransport
from httpx import AsyncClient as _HttpxAsyncClient

from arc_llama import __version__
from arc_llama.config import (
    Config,
    GPUConfig,
    MCPServerConfig,
    ModelConfig,
    PathsConfig,
    ProfileConfig,
    ServerConfig,
    TuneConfig,
    load_config,
)
from arc_llama.failures import StartupFailureError
from arc_llama.server import _local_request_body, create_app


@pytest.fixture(autouse=True)
def _isolate_server_httpx(monkeypatch):
    """Keep upstream fakes from mutating the real test transport's module."""
    import types

    import httpx

    import arc_llama.server as server_mod

    isolated = types.ModuleType("httpx")
    for name in dir(httpx):
        setattr(isolated, name, getattr(httpx, name))
    monkeypatch.setattr(server_mod, "httpx", isolated)
    monkeypatch.setattr(server_mod, "load_plugins", lambda discovery=None: [])

    import arc_llama.autotune as autotune_mod

    class _NoopTuner:
        is_sweep_running = False
        running_model = None
        running_stage = None
        last_results = {}

        def bump_use(self, name):
            pass

        def queue_now(self, name):
            return False

        def abort_sweep(self):
            return False

        async def stop(self):
            pass

    async def no_op_start(*args, **kwargs):
        return _NoopTuner()

    monkeypatch.setattr(autotune_mod, "start_autotuner", no_op_start)


def test_app_advertises_package_version():
    app = create_app(Config(), plugins=[])
    assert app.version == __version__


async def test_app_exposes_resource_lease_manager_on_state(monkeypatch):
    """The lifespan must attach a GPU lease manager bound to the router."""
    import arc_llama.server as server_mod
    from arc_llama.resources import ResourceLeaseManager

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config()
    cfg.tune.auto = False
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            mgr = app.state.resources
            assert isinstance(mgr, ResourceLeaseManager)
            assert mgr.router is app.state.router
            # Normal text inference holds no lease: a proxied request leaves
            # the manager's bookkeeping untouched.
            assert mgr.active_leases == {}

            response = await client.post(
                "/v1/chat/completions",
                json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status_code == 200
            assert mgr.active_leases == {}
            assert mgr.exclusive_active is False
            assert app.state.router.inflight == 0


def test_local_chat_defaults_to_template_aware_reasoning_parser():
    original = {
        "model": "gemma",
        "messages": [{"role": "user", "content": "héllo"}],
        "future_field": {"kept": True},
    }

    forwarded = json.loads(_local_request_body(original, "/v1/chat/completions"))

    assert forwarded["reasoning_format"] == "auto"
    assert forwarded["messages"] == original["messages"]
    assert forwarded["future_field"] == {"kept": True}
    assert "reasoning_format" not in original


def test_local_chat_preserves_supported_explicit_reasoning_format():
    body = {"model": "gemma", "messages": [], "reasoning_format": "none"}

    assert json.loads(_local_request_body(body, "/v1/chat/completions")) == body


def test_local_chat_forwards_template_thinking_control():
    body = {"model": "qwen", "messages": [], "chat_template_kwargs": {"enable_thinking": False}}
    forwarded = json.loads(_local_request_body(body, "/v1/chat/completions"))
    assert forwarded["chat_template_kwargs"] == {"enable_thinking": False}
    assert forwarded["reasoning_format"] == "auto"


def test_local_chat_rejects_unknown_reasoning_format():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as caught:
        _local_request_body(
            {"model": "gemma", "messages": [], "reasoning_format": "mystery"},
            "/v1/chat/completions",
        )

    assert caught.value.status_code == 400


def test_non_chat_request_fields_pass_through_without_chat_default():
    body = {"model": "embed", "input": "hello", "future_field": 3}

    assert json.loads(_local_request_body(body, "/v1/embeddings")) == body


class FakeServerPlan:
    backend_url = "http://fake-upstream"


class FakeBackend:
    plan = FakeServerPlan()
    is_running = True
    ready = True


class FakeRouter:
    last_activity = 0.0
    inflight = 0

    # Per-model in-flight accounting, mirroring Router. server.py calls these
    # on every proxied request that resolves to a local model.
    def acquire_model(self, name):
        self.model_inflight[name] = self.model_inflight.get(name, 0) + 1

    def release_model(self, name):
        current = self.model_inflight.get(name, 0)
        if current <= 1:
            self.model_inflight.pop(name, None)
        else:
            self.model_inflight[name] = current - 1

    def __init__(self, cfg, log_dir=None):
        self.cfg = cfg
        self.model_inflight = {}
        self.model = ModelConfig(
            name="qwen",
            path="/models/qwen.gguf",
            port=18080,
            gpu_pci_slot="0000:03:00.0",
            display_name="Qwen",
            aliases=["qwen.gguf"],
        )
        self._servers = {"qwen": FakeBackend()}
        self._loading_futures = {}
        self.metrics = {
            "loads": 5,
            "stops": 2,
            "load_errors": 1,
            "last_load_at": 1234.0,
            "last_error": None,
        }

    def all_models(self):
        return [self.model]

    async def ensure_active(self, query, *, acquire: bool = False):
        if query not in {"qwen", "qwen.gguf"}:
            raise KeyError(query)
        # Use a model from cfg if it exists there, so the request path sees
        # the same object the Autotuner is watching.
        for m in self.cfg.models:
            if m.name == "qwen":
                if acquire:
                    self.acquire_model(m.name)
                return m, FakeBackend()
        if acquire:
            self.acquire_model(self.model.name)
        return self.model, FakeBackend()

    async def shutdown(self):
        return None


class FakeResponse:
    status_code = 200
    headers = {
        "content-type": "application/json",
        "content-length": "999",
        "transfer-encoding": "chunked",
        "x-upstream": "ok",
    }
    content = b'{"ok": true}'


class FakeUpstreamStream:
    status_code = 200
    headers = {
        "content-type": "text/event-stream",
        "content-length": "999",
        "transfer-encoding": "chunked",
        "x-upstream": "ok",
    }
    closed = False

    async def aiter_raw(self):
        yield b"data: one\n\n"
        yield b"data: two\n\n"

    async def aclose(self):
        self.closed = True


class FakeAsyncClient:
    last_stream = None

    def __init__(self, timeout=None, trust_env=True):
        self.timeout = timeout
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()

    def build_request(self, method, url, content=None, headers=None):
        return {
            "method": method,
            "url": url,
            "content": content,
            "headers": headers,
        }

    async def send(self, request, stream=False):
        assert request["url"] == "http://fake-upstream/v1/chat/completions"
        assert stream is True
        FakeAsyncClient.last_stream = FakeUpstreamStream()
        return FakeAsyncClient.last_stream

    async def post(self, url, content=None, headers=None):
        assert url == "http://fake-upstream/v1/chat/completions"
        return FakeResponse()

    async def aclose(self):
        self.closed = True


class FakeUpstreamManager:
    def __init__(self, upstreams=None):
        self._upstreams = upstreams or []
        self._models = []

    async def models(self):
        return self._models

    def find_model(self, model_id):
        return None

    async def proxy(self, upstream, path, body, headers, streaming_ok=True):
        raise RuntimeError("should not be called")

    def upstreams_status(self):
        return []


class FakeUpstreamModel:
    def __init__(self, model_id, upstream_name, upstream_url):
        self.id = model_id
        self.upstream_name = upstream_name
        self.upstream_url = upstream_url
        self.metadata = {}


class FakeUpstreamResponse:
    status_code = 200
    headers = {"content-type": "application/json", "x-upstream": "upstream-ok"}
    _content = b'{"upstream": true}'
    closed = False

    async def aread(self):
        return self._content

    async def aclose(self):
        self.closed = True

    async def aiter_raw(self):
        yield self._content


class FakeUpstreamManagerWithModels:
    def __init__(self, upstreams=None):
        self._upstreams = upstreams or []
        self._models = [FakeUpstreamModel("llama3.1", "ollama", "http://127.0.0.1:11434")]

    async def models(self):
        return self._models

    def find_model(self, model_id):
        for m in self._models:
            if m.id == model_id:
                return m
        return None

    async def proxy(self, upstream, path, body, headers, streaming_ok=True):
        resp = FakeUpstreamResponse()
        return FakeAsyncClientUpstream(), resp

    def upstreams_status(self):
        return [
            {
                "name": "ollama",
                "url": "http://127.0.0.1:11434",
                "model_count": 1,
                "last_fetch": 123.0,
            }
        ]


class FakeAsyncClientUpstream:
    """httpx.AsyncClient that simulates upstream proxy responses."""

    def __init__(self, timeout=None, trust_env=True):
        self.timeout = timeout
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    def build_request(self, method, url, content=None, headers=None):
        return {"method": method, "url": url, "content": content, "headers": headers}

    async def send(self, request, stream=False):
        resp = FakeUpstreamResponse()
        return resp

    async def aclose(self):
        self.closed = True


class FakeUpstreamStreamResponse:
    status_code = 200
    headers = {
        "content-type": "text/event-stream",
        "content-length": "999",
        "transfer-encoding": "chunked",
        "x-upstream": "stream-ok",
    }
    closed = False

    async def aiter_raw(self):
        yield b"data: upstream chunk 1\n\n"
        yield b"data: upstream chunk 2\n\n"

    async def aclose(self):
        self.closed = True


class FakeUpstreamManagerStreaming:
    def __init__(self, upstreams=None):
        self._upstreams = upstreams or []
        self._models = [FakeUpstreamModel("llama3.1", "ollama", "http://127.0.0.1:11434")]
        self.last_stream = None
        self.last_client = None
        self.last_streaming_ok = None

    async def models(self):
        return self._models

    def find_model(self, model_id):
        for m in self._models:
            if m.id == model_id:
                return m
        return None

    async def proxy(self, upstream, path, body, headers, streaming_ok=True):
        self.last_streaming_ok = streaming_ok
        self.last_stream = FakeUpstreamStreamResponse()
        self.last_client = FakeAsyncClientUpstream()
        return self.last_client, self.last_stream

    def upstreams_status(self):
        return []


def test_non_streaming_proxy_strips_hop_by_hop_headers(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert response.headers["x-upstream"] == "ok"
    assert "content-length" in response.headers
    assert "transfer-encoding" not in response.headers


def test_streaming_proxy_forwards_raw_sse_chunks_and_closes_upstream(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app()

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"model": "qwen", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ) as response:
            body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert body.startswith(b"data: one\n\ndata: two\n\n")
    assert b"inference_interrupted" in body  # This fixture ends without [DONE].
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-upstream"] == "ok"
    assert "transfer-encoding" not in response.headers
    assert FakeAsyncClient.last_stream.closed is True


def test_upstream_model_proxy(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManagerWithModels)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClientUpstream)
    app = create_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "llama3.1", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200
    assert response.json() == {"upstream": True}
    assert response.headers["x-upstream"] == "upstream-ok"


def test_list_models_includes_upstream(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManagerWithModels)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()["data"]
    ids = {m["id"] for m in data}
    assert "qwen" in ids
    assert "llama3.1" in ids
    upstream = next(m for m in data if m["id"] == "llama3.1")
    assert upstream["owned_by"] == "upstream:ollama"


def test_list_models_reports_missing_files_without_changing_config(tmp_path):
    from conftest import make_config

    cfg = make_config(tmp_path)
    cfg.admin_token = "test-admin-token"
    model_path = tmp_path / "model with spaces.gguf"
    model_path.write_bytes(b"GGUF")
    cfg.models[0].path = str(model_path)
    config_path = tmp_path / "config.toml"
    cfg.save(config_path)
    before = config_path.read_bytes()

    with TestClient(create_app(cfg, config_path=config_path)) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    models = {m["id"]: m for m in response.json()["data"]}
    assert models["qwen"]["metadata"]["missing"] is False
    assert models["gemma"]["metadata"]["missing"] is True
    assert {"qwen.gguf", "gemma.gguf"} <= models.keys()
    assert config_path.read_bytes() == before


def test_admin_status_includes_upstreams(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManagerWithModels)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app(Config())

    with TestClient(app) as client:
        response = client.get("/admin/status")

    assert response.status_code == 200
    status = response.json()
    assert "upstreams" in status
    assert len(status["upstreams"]) == 1
    assert status["upstreams"][0]["name"] == "ollama"


def test_admin_load_rejects_upstream(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManagerWithModels)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app(Config())

    with TestClient(app) as client:
        response = client.post("/admin/load/llama3.1")

    assert response.status_code == 400
    assert "Upstream model" in response.json()["detail"]


def test_upstream_streaming_proxy_forwards_sse_and_closes_upstream(monkeypatch):
    import arc_llama.server as server_mod

    mgr = FakeUpstreamManagerStreaming()
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", lambda upstreams=None: mgr)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app()

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "llama3.1",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as response:
            body = b"".join(response.iter_bytes())

    assert response.status_code == 200
    assert body == b"data: upstream chunk 1\n\ndata: upstream chunk 2\n\n"
    assert response.headers["content-type"].startswith("text/event-stream")


def test_health_includes_loaded_models_and_uptime(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app()

    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["loading_models"] == []
    assert data["loaded_model_count"] == 1
    assert "qwen" in data["loaded_models"]
    assert data["uptime_seconds"] >= 0


def test_session_token_served_to_loopback_peer(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("127.0.0.1", 12345), base_url="http://127.0.0.1:11434") as client:
        r = client.get("/admin/session-token")
    assert r.status_code == 200
    assert r.json()["admin_token"] == "secret"


def test_session_token_refused_for_cross_origin_loopback_peer(monkeypatch):
    """A cross-origin browser request from a loopback peer must not leak the token.

    A malicious page the user visits can issue a fetch() to the loopback server;
    the TCP peer is 127.0.0.1 so the loopback check alone would pass, and the
    permissive CORS policy would let the page read the token back. The Origin
    header (present on cross-origin browser requests) must be rejected.
    """
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("127.0.0.1", 12345)) as client:
        r = client.get(
            "/admin/session-token",
            headers={"Origin": "http://evil.example.com"},
        )
    assert r.status_code == 403


def test_session_token_allowed_for_same_origin_loopback_peer(monkeypatch):
    """The bundled UI (same origin, no Origin header) still bootstraps itself."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("127.0.0.1", 12345), base_url="http://127.0.0.1:11434") as client:
        r = client.get("/admin/session-token")
    assert r.status_code == 200
    assert r.json()["admin_token"] == "secret"


def test_session_token_refused_after_dns_rebinding(monkeypatch):
    """A rebound attacker domain makes a same-origin request with no Origin header."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("127.0.0.1", 12345), base_url="http://attacker.example:11434") as client:
        r = client.get("/admin/session-token")
    assert r.status_code == 403
    assert "secret" not in r.text


def test_session_token_served_for_localhost_and_ipv6_hosts(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("127.0.0.1", 12345)) as client:
        for host in ("localhost:11434", "[::1]:11434", "LOCALHOST", "127.0.0.1"):
            r = client.get("/admin/session-token", headers={"Host": host})
            assert r.status_code == 200, host
            assert r.json()["admin_token"] == "secret"


def test_session_token_refused_for_non_loopback_peer(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token="secret"))
    app = create_app(cfg)

    with TestClient(app, client=("192.168.1.50", 12345)) as client:
        r = client.get("/admin/session-token")
    assert r.status_code == 403


def test_admin_metrics_returns_counters_and_gpus(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage")])
    app = create_app(cfg)

    with TestClient(app) as client:
        r = client.get("/admin/metrics")
    assert r.status_code == 200
    data = r.json()
    assert data["loads"] == 5
    assert data["stops"] == 2
    assert data["load_errors"] == 1
    assert data["active_models"] == ["qwen"]
    assert any(g["pci_slot"] == "0000:03:00.0" for g in data["gpus"])


class CapturingMCPClientManager:
    started_servers = []

    def __init__(self, servers):
        self.servers = servers

    def start_background(self):
        CapturingMCPClientManager.started_servers = list(self.servers)

    async def start(self):
        self.start_background()

    async def stop(self):
        pass


async def test_server_lifespan_uses_active_profile_mcp_servers(monkeypatch):
    import arc_llama.server as server_mod
    from arc_llama.config import Config

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod, "MCPClientManager", CapturingMCPClientManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)

    cfg = Config()
    cfg.mcp_servers = [
        MCPServerConfig(name="fs", command="npx"),
        MCPServerConfig(name="gh", command="npx"),
    ]
    cfg.profiles = [ProfileConfig(name="work", mcp_servers=["fs"])]
    cfg.agent.profile = "work"

    app = create_app(cfg)
    async with app.router.lifespan_context(app):
        await app.state.ready.wait()

    assert [s.name for s in CapturingMCPClientManager.started_servers] == ["fs"]


class BlockingStartupState:
    """Shared gate for startup_plugins tests that hold startup open."""

    release: asyncio.Event
    error: Exception | None = None
    mcp_stopped = False


class TrackingMCPClientManager:
    def __init__(self, servers):
        self.servers = servers

    def start_background(self):
        pass

    async def start(self):
        pass

    async def stop(self):
        BlockingStartupState.mcp_stopped = True


def _blocking_startup_app(monkeypatch, error: Exception | None = None):
    import arc_llama.server as server_mod

    async def blocking_plugins(app_plugins, app):
        await BlockingStartupState.release.wait()
        if BlockingStartupState.error is not None:
            raise BlockingStartupState.error

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod, "MCPClientManager", TrackingMCPClientManager)
    monkeypatch.setattr(server_mod, "startup_plugins", blocking_plugins)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    BlockingStartupState.release = asyncio.Event()
    BlockingStartupState.error = error
    BlockingStartupState.mcp_stopped = False
    return create_app(Config(server=ServerConfig(admin_token=None)), plugins=[])


async def test_health_answers_starting_until_startup_finishes(monkeypatch):
    app = _blocking_startup_app(monkeypatch)
    async with app.router.lifespan_context(app):
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/health")
            assert r.status_code == 503
            assert r.json() == {"status": "starting"}
            # Other routes wait for startup instead of touching half-built state.
            models = asyncio.create_task(client.get("/v1/models"))
            await asyncio.sleep(0.05)
            assert not models.done()

            BlockingStartupState.release.set()
            assert (await asyncio.wait_for(models, 5)).status_code == 200
            r = await client.get("/health")
            assert r.status_code == 200
            assert r.json()["status"] == "ok"


async def test_shutdown_during_startup_cancels_and_cleans_up(monkeypatch):
    app = _blocking_startup_app(monkeypatch)

    async def enter_and_leave():
        async with app.router.lifespan_context(app):
            await asyncio.sleep(0)

    await asyncio.wait_for(enter_and_leave(), 5)
    assert not app.state.ready.is_set()
    assert BlockingStartupState.mcp_stopped


async def test_failed_startup_reports_error_instead_of_hanging(monkeypatch):
    app = _blocking_startup_app(monkeypatch, error=RuntimeError("plugin broke"))
    BlockingStartupState.release.set()
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app.state.started.wait(), 5)
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/health")
            assert r.status_code == 503
            assert r.json() == {"status": "error", "detail": "plugin broke"}
            assert (await client.get("/v1/models")).status_code == 503


async def test_failed_startup_calls_the_serve_exit_hook(monkeypatch):
    app = _blocking_startup_app(monkeypatch, error=RuntimeError("plugin broke"))
    calls = []
    app.state.on_startup_failure = lambda: calls.append(app.state.startup_error)
    BlockingStartupState.release.set()
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app.state.started.wait(), 5)
    assert calls == ["plugin broke"]


async def test_server_starts_immediately_with_bad_and_good_mcp_and_exposes_retry(monkeypatch):
    from types import SimpleNamespace

    import arc_llama.agent.mcp_client as mcp_mod
    import arc_llama.server as server_mod

    attempts = {"bad": 0}

    class Stdio:
        def __init__(self, params):
            self.params = params

        async def __aenter__(self):
            if self.params["command"] == "bad-cmd":
                attempts["bad"] += 1
                if attempts["bad"] == 1:
                    raise FileNotFoundError("bad-cmd not installed")
            return self.params["command"], "write"

        async def __aexit__(self, *args):
            pass

    class Session:
        def __init__(self, read, *args, **kwargs):
            self.read = read

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def list_tools(self, cursor=None):
            return SimpleNamespace(
                tools=[SimpleNamespace(name="hello", description="hi", inputSchema={"type": "object"})],
                nextCursor=None,
            )

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", Stdio, raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", Session, raising=False)
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)

    cfg = Config(server=ServerConfig(admin_token=None))
    cfg.mcp_servers = [
        MCPServerConfig(name="bad", command="bad-cmd", env={"TOKEN": "must-not-leak"}),
        MCPServerConfig(name="good", command="good-cmd"),
    ]
    app = create_app(cfg, plugins=[])
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app.state.ready.wait(), 5)
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            for _ in range(50):
                resp = await client.get("/admin/mcp")
                assert resp.status_code == 200
                by_name = {s["name"]: s for s in resp.json()["servers"]}
                if by_name["bad"]["status"] == "error" and by_name["good"]["status"] == "ready":
                    break
                await asyncio.sleep(0.01)
            assert "must-not-leak" not in resp.text
            assert by_name["good"]["tools"] == ["mcp_good_hello"]
            assert "bad-cmd not installed" in (by_name["bad"]["error"] or "")
            assert (await client.post("/admin/mcp/unknown/retry")).status_code == 404
            retry_resp = await client.post("/admin/mcp/bad/retry")
            assert retry_resp.status_code == 200
            for _ in range(50):
                resp = await client.get("/admin/mcp")
                by_name = {s["name"]: s for s in resp.json()["servers"]}
                if by_name["bad"]["status"] == "ready":
                    break
                await asyncio.sleep(0.01)
            assert by_name["bad"]["status"] == "ready"
            assert by_name["bad"]["tools"] == ["mcp_bad_hello"]


async def test_server_shutdown_during_slow_mcp_start_leaves_no_error(monkeypatch):
    import arc_llama.agent.mcp_client as mcp_mod
    import arc_llama.server as server_mod

    entered = asyncio.Event()
    closed = []

    class SlowStdio:
        async def __aenter__(self):
            return "read", "write"

        async def __aexit__(self, *args):
            closed.append("stdio")

    class SlowSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def initialize(self):
            entered.set()
            await asyncio.Event().wait()

        async def __aexit__(self, *args):
            closed.append("session")

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", lambda _params: SlowStdio(), raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", SlowSession, raising=False)
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)

    cfg = Config(server=ServerConfig(admin_token=None))
    cfg.mcp_servers = [MCPServerConfig(name="slow", command="slow-cmd")]
    app = create_app(cfg, plugins=[])
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app.state.ready.wait(), 5)
        await asyncio.wait_for(entered.wait(), 5)
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            data = (await client.get("/admin/mcp")).json()
            assert data["servers"][0]["status"] == "starting"
    assert closed == ["session", "stdio"]
    assert app.state.mcp_manager.status()[0]["status"] == "stopped"
    assert app.state.mcp_manager.status()[0]["error"] is None


class AgentFakeAsyncClient:
    """httpx.AsyncClient stand-in that lets /v1/agent complete without a real LLM."""

    def __init__(self, timeout=None, base_url=None, trust_env=True):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, url, **kwargs):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "done"}}]
        }
        return resp

    async def aclose(self):
        pass


def _app_with_admin_token(monkeypatch, token: str):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", AgentFakeAsyncClient)
    cfg = Config(server=ServerConfig(admin_token=token))
    return create_app(cfg)


def test_admin_status_requires_token_when_configured(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")

    with TestClient(app) as client:
        assert client.get("/admin/status").status_code == 401
        assert (
            client.get("/admin/status", headers={"Authorization": "Bearer wrong"}).status_code
            == 403
        )
        assert (
            client.get("/admin/status", headers={"Authorization": "Bearer secret"}).status_code
            == 200
        )


def test_admin_load_requires_token_when_configured(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")

    with TestClient(app) as client:
        assert client.post("/admin/load/qwen").status_code == 401
        assert (
            client.post("/admin/load/qwen", headers={"Authorization": "Bearer secret"}).status_code
            == 200
        )


def test_admin_load_returns_structured_startup_failure(monkeypatch):
    import arc_llama.server as server_mod

    class FailingRouter(FakeRouter):
        async def ensure_active(self, query, *, acquire=False):
            raise StartupFailureError(
                "model_missing",
                "Model file not found: /models/missing.gguf.",
                "Update the model path or remove this registration.",
                details={"api_token": "must-not-leak"},
                diagnostics_id="model_missing-test",
            )

    monkeypatch.setattr(server_mod, "Router", FailingRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    app = create_app(Config())

    with TestClient(app) as client:
        response = client.post("/admin/load/qwen")

    assert response.status_code == 404
    body = response.json()
    assert body["error"] == {
        "category": "model_missing",
        "message": "Model file not found: /models/missing.gguf.",
        "type": "invalid_request_error",
        "code": "model_missing",
        "action": "Update the model path or remove this registration.",
        "diagnostics_id": "model_missing-test",
        # The UI renders the redacted, bounded diagnostics behind an
        # expandable region; secrets still never leave the process.
        "details": {"api_token": "[REDACTED]"},
    }
    assert "must-not-leak" not in response.text


def test_agent_auto_confirm_requires_admin_token(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")

    with TestClient(app) as client:
        r = client.post(
            "/v1/agent",
            json={
                "model": "qwen",
                "task": "hello",
                "auto_confirm": True,
            },
        )
        assert r.status_code == 401

        r = client.post(
            "/v1/agent",
            json={
                "model": "qwen",
                "task": "hello",
                "auto_confirm": True,
            },
            headers={"Authorization": "Bearer secret"},
        )
        assert r.status_code == 200


def test_agent_always_requires_admin_token(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")
    body = {"model": "qwen", "task": "hello", "auto_confirm": False}

    for peer in ("127.0.0.1", "192.0.2.20"):
        with TestClient(app, client=(peer, 5555)) as client:
            assert client.post("/v1/agent", json=body).status_code == 401
            assert client.post("/v1/agent", json={**body, "root": "/"}).status_code == 401
            wrong = {"Authorization": "Bearer arc_chat-key"}
            assert client.post("/v1/agent", json=body, headers=wrong).status_code == 403
            admin = {"Authorization": "Bearer secret"}
            assert client.post("/v1/agent", json=body, headers=admin).status_code == 200


def test_every_agent_route_requires_admin_token(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")
    routes = [r for r in app.routes if getattr(r, "path", "").startswith("/v1/agent")]
    assert len(routes) > 10
    with TestClient(app) as client:
        for route in routes:
            path = re.sub(r"\{[^}]+\}", "x", route.path)
            for method in route.methods - {"HEAD"}:
                assert client.request(method, path, json={}).status_code == 401, (method, path)


def test_config_never_leaves_the_admin_token_empty(monkeypatch, tmp_path):
    from arc_llama.config import load_config

    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "")
    path = tmp_path / "config.toml"
    assert load_config(path).server.admin_token  # no config file yet
    path.write_text('[server]\nhost = "0.0.0.0"\nadmin_token = ""\n', encoding="utf-8")
    assert load_config(path).server.admin_token


@pytest.mark.parametrize(
    "origin", ["http://localhost:3000", "http://127.0.0.1:3000", "http://127.0.0.1", "null"]
)
def test_session_token_refused_for_other_local_origins(monkeypatch, origin):
    app = _app_with_admin_token(monkeypatch, "secret")
    base = "http://127.0.0.1:11437"
    with TestClient(app, base_url=base, client=("127.0.0.1", 50000)) as client:
        assert client.get("/admin/session-token", headers={"Origin": origin}).status_code == 403
        assert client.get("/admin/session-token", headers={"Origin": base}).status_code == 200
        assert client.get("/admin/session-token").json() == {"admin_token": "secret"}


def test_agent_confirm_endpoint_requires_admin_token(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")

    with TestClient(app) as client:
        assert client.post("/v1/agent/run-1/confirm", json={"approved": True}).status_code == 401
        assert (
            client.post(
                "/v1/agent/run-1/confirm",
                json={"approved": True},
                headers={"Authorization": "Bearer secret"},
            ).status_code
            == 404
        )  # run not found, but auth passed


def test_agent_plan_endpoint_requires_admin_token(monkeypatch):
    app = _app_with_admin_token(monkeypatch, "secret")

    with TestClient(app) as client:
        assert client.post("/v1/agent/run-1/plan", json={"approved": True}).status_code == 401
        assert (
            client.post(
                "/v1/agent/run-1/plan",
                json={"approved": True},
                headers={"Authorization": "Bearer secret"},
            ).status_code
            == 404
        )  # run not found, but auth passed


# ---------------------------------------------------------------------------
# /admin/models/{name}/edit — perf recipe fields
# ---------------------------------------------------------------------------


class FakeRouterWithRebuild(FakeRouter):
    def _build_servers(self):
        pass

    async def rebuild_model(self, name):
        return True, False


def _edit_app(monkeypatch, tmp_path):
    import arc_llama.server as server_mod

    # Keep cfg.save() away from the real ~/.config.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))  # Windows config home
    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config(
        server=ServerConfig(admin_token=None),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)],
        models=[
            ModelConfig(
                name="qwen",
                path="/models/qwen.gguf",
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                recipe={"ctx": 8192},
            )
        ],
    )
    return create_app(cfg), cfg


def test_idle_setting_and_operation_holds(monkeypatch, tmp_path):
    from arc_llama.server import _idle_busy

    monkeypatch.setattr(FakeRouterWithRebuild, "all_models", lambda self: self.cfg.models)
    app, cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        edited = client.post("/admin/models/qwen/edit", json={"idle_unload_minutes": 5})
        assert edited.status_code == 200
        assert cfg.models[0].idle_unload_minutes == 5
        models = client.get("/admin/status").json()["models"]
        assert models[0]["idle_unload_minutes"] == 5
        hold = client.post("/admin/idle-hold/qwen", json={})
        assert hold.status_code == 200
        identity = hold.json()["id"]
        assert _idle_busy(app)
        assert client.post("/admin/idle-hold/qwen", json={"id": identity}).status_code == 200
        assert client.post("/admin/idle-hold/qwen", json={
            "id": identity, "release": True,
        }).status_code == 200
        assert not _idle_busy(app)
        identity = client.post("/admin/idle-hold/qwen", json={}).json()["id"]
        app.state.idle_holds[identity] = ("qwen", -1)
        assert not _idle_busy(app, now=0)
        assert client.post("/admin/idle-hold/qwen", json={"id": identity}).status_code == 404


@pytest.mark.parametrize("value", [-1, 10081, 1.5, True, "5", None])
def test_idle_setting_rejects_invalid_values(monkeypatch, tmp_path, value):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        assert client.post("/admin/models/qwen/edit", json={
            "idle_unload_minutes": value,
        }).status_code == 400
    assert cfg.models[0].idle_unload_minutes == 0


def test_idle_setting_rolls_back_when_save_fails(monkeypatch, tmp_path):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    def fail_save(self, path=None):
        raise OSError("disk full")
    monkeypatch.setattr(Config, "save", fail_save)
    with TestClient(app) as client:
        assert client.post("/admin/models/qwen/edit", json={
            "idle_unload_minutes": 5,
        }).status_code == 500
    assert cfg.models[0].idle_unload_minutes == 0


def test_admin_edit_accepts_flash_attn_and_batch_size(monkeypatch, tmp_path):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit",
            json={"flash_attn": "on", "batch_size": 2048, "ubatch_size": 1024},
        )
    assert response.status_code == 200
    body = response.json()
    assert set(body["changed"]) == {"flash_attn", "batch_size", "ubatch_size"}
    model = next(m for m in cfg.models if m.name == "qwen")
    assert model.recipe["flash_attn"] == "on"
    assert model.recipe["batch_size"] == 2048
    assert model.recipe["ubatch_size"] == 1024


@pytest.mark.parametrize("budget", [-1, 0, 256, 131072, None, ""])
def test_admin_edit_reasoning_budget(monkeypatch, tmp_path, budget):
    from arc_llama.config import load_config

    app, cfg = _edit_app(monkeypatch, tmp_path)
    cfg.models[0].recipe["reasoning_budget"] = 64
    with TestClient(app) as client:
        app.state.router.model = cfg.models[0]
        response = client.post("/admin/models/qwen/edit", json={"reasoning_budget": budget})
        assert response.status_code == 200, response.text
        assert response.json()["changed"] == ["reasoning_budget"]
        expected = None if budget is None or budget == "" else budget
        assert cfg.models[0].recipe.get("reasoning_budget") == expected
        assert client.get("/admin/status").json()["models"][0]["reasoning_budget"] == expected
    path = tmp_path / "config" / "arc-llama" / "config.toml"
    assert load_config(path).models[0].recipe.get("reasoning_budget") == expected


@pytest.mark.parametrize("budget", [131073, -2, "abc", "256", 1.5, 256.0, True, [], {}])
def test_admin_edit_rejects_invalid_reasoning_budget_atomically(monkeypatch, tmp_path, budget):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"ctx": 16384, "reasoning_budget": budget})
    assert response.status_code == 400
    assert cfg.models[0].recipe == {"ctx": 8192}


def test_reasoning_budget_persist_false_does_not_leak_to_an_unrelated_save(monkeypatch, tmp_path):
    from arc_llama.config import load_config

    app, cfg = _edit_app(monkeypatch, tmp_path)
    path = tmp_path / "config" / "arc-llama" / "config.toml"
    with TestClient(app) as client:
        assert client.post("/admin/models/qwen/edit", json={"reasoning_budget": 256, "persist": False}).status_code == 200
        assert cfg.models[0].recipe["reasoning_budget"] == 256 and not path.exists()
        cfg.save(path)
        assert "reasoning_budget" not in load_config(path).models[0].recipe
        assert client.post("/admin/models/qwen/edit", json={"reasoning_budget": 0}).status_code == 200
    assert load_config(path).models[0].recipe["reasoning_budget"] == 0


def test_admin_edit_persist_false_keeps_the_edit_out_of_config_toml(monkeypatch, tmp_path):
    # Auto-tune trials: the running recipe changes, the file on disk does not.
    app, cfg = _edit_app(monkeypatch, tmp_path)
    saved = tmp_path / "config" / "arc-llama" / "config.toml"
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit", json={"ubatch_size": 1024, "persist": False}
        )
        assert response.status_code == 200
        assert response.json()["changed"] == ["ubatch_size"]
        model = next(m for m in cfg.models if m.name == "qwen")
        assert model.recipe["ubatch_size"] == 1024
        assert not saved.exists()
        assert client.post("/admin/models/qwen/edit", json={"ubatch_size": 512}).status_code == 200
    assert 'ubatch_size = 512' in saved.read_text()


@pytest.mark.parametrize("fail_final_save", [False, True])
def test_trial_survives_unrelated_save_without_leaking(monkeypatch, tmp_path, fail_final_save):
    from arc_llama.config import load_config

    app, cfg = _edit_app(monkeypatch, tmp_path)
    original = cfg.models[0]
    original.llama_server = "original-server"
    original.env = {"TEST_RUNTIME": "original"}
    cfg.models.append(ModelConfig(
        name="other", path="/models/other.gguf", port=18081,
        gpu_pci_slot="0000:03:00.0", recipe={"ctx": 4096},
    ))
    saved = tmp_path / "config" / "arc-llama" / "config.toml"
    cfg.save(saved)
    with TestClient(app) as client:
        for ubatch in (1024, 2048):
            assert client.post("/admin/models/qwen/edit", json={
                "ubatch_size": ubatch, "kv_class": "moe_a3b", "persist": False,
                "llama_server": "trial-server", "env": {"TEST_RUNTIME": "trial"},
            }).status_code == 200
        assert original.recipe["ubatch_size"] == 2048
        assert original.llama_server == "trial-server"
        assert client.post("/admin/models/other/edit", json={"ctx": 16384}).status_code == 200
        disk = load_config(saved)
        assert disk.models[0].recipe == {"ctx": 8192}
        assert disk.models[0].kv_class == "default"
        assert disk.models[0].llama_server == "original-server"
        assert disk.models[0].env == {"TEST_RUNTIME": "original"}
        assert disk.models[1].recipe["ctx"] == 16384

        with monkeypatch.context() as patch:
            if fail_final_save:
                def fail_save(self, path=None):
                    raise OSError("disk full")
                patch.setattr(Config, "save", fail_save)
            final = client.post("/admin/models/qwen/edit", json={"ubatch_size": 512})
        assert final.status_code == (500 if fail_final_save else 200)
        # A subsequent settings/scan save must respect either the rollback or final pick.
        cfg.save(saved)
        disk = load_config(saved)
        if fail_final_save:
            assert disk.models[0].recipe == {"ctx": 8192}
            assert disk.models[0].env == {"TEST_RUNTIME": "original"}
            assert original.recipe["ubatch_size"] == 2048
        else:
            assert disk.models[0].recipe["ubatch_size"] == 512
            assert disk.models[0].kv_class == "moe_a3b"
            assert disk.models[0].llama_server == "trial-server"
            assert disk.models[0].env == {"TEST_RUNTIME": "trial"}


class FakeRouterRunningRebuild(FakeRouterWithRebuild):
    loads: list[str] = []

    async def rebuild_model(self, name):
        return True, True

    async def ensure_active(self, query, *, acquire: bool = False):
        self.loads.append(query)
        if query == "broken":
            raise RuntimeError("llama-server exited")
        return await super().ensure_active(query, acquire=acquire)


def _wait_for(predicate):
    import time

    for _ in range(200):
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_admin_edit_reload_restarts_a_loaded_model(monkeypatch, tmp_path):
    # Settings Apply (e.g. KV cache to q8_0) brings the model straight back.
    import arc_llama.server as server_mod

    app, cfg = _edit_app(monkeypatch, tmp_path)
    monkeypatch.setattr(server_mod, "Router", FakeRouterRunningRebuild)
    monkeypatch.setattr(FakeRouterRunningRebuild, "loads", [])
    app = create_app(cfg)
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit",
            json={"cache_type_k": "q8_0", "cache_type_v": "q8_0", "reload": True},
        )
        assert response.status_code == 200
        assert response.json()["reloading"] is True
        assert _wait_for(lambda: FakeRouterRunningRebuild.loads == ["qwen"])


def test_admin_edit_without_reload_leaves_the_model_stopped(monkeypatch, tmp_path):
    # Tuner trials load the model themselves; the edit must not load it too.
    import arc_llama.server as server_mod

    app, cfg = _edit_app(monkeypatch, tmp_path)
    monkeypatch.setattr(server_mod, "Router", FakeRouterRunningRebuild)
    monkeypatch.setattr(FakeRouterRunningRebuild, "loads", [])
    app = create_app(cfg)
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit", json={"ubatch_size": 1024, "persist": False}
        )
        assert response.status_code == 200
        assert response.json()["reloading"] is False
        assert response.json()["stopped_running_instance"] is True
    assert FakeRouterRunningRebuild.loads == []


def test_admin_edit_reload_skips_a_model_that_was_not_loaded(monkeypatch, tmp_path):
    app, _cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"ctx": 4096, "reload": True})
    assert response.status_code == 200
    assert response.json()["reloading"] is False


def test_admin_edit_reload_failure_is_logged(monkeypatch, tmp_path, caplog):
    import logging

    import arc_llama.server as server_mod

    app, cfg = _edit_app(monkeypatch, tmp_path)
    cfg.models[0].name = "broken"
    monkeypatch.setattr(server_mod, "Router", FakeRouterRunningRebuild)
    monkeypatch.setattr(FakeRouterRunningRebuild, "loads", [])
    app = create_app(cfg)
    with caplog.at_level(logging.ERROR, logger="arc_llama.server"):
        with TestClient(app) as client:
            response = client.post("/admin/models/broken/edit", json={"ctx": 4096, "reload": True})
            assert response.status_code == 200
            assert response.json()["reloading"] is True
            assert _wait_for(
                lambda: any(
                    "reload with the new settings failed" in r.message for r in caplog.records
                )
            )


def test_admin_edit_flash_attn_null_clears(monkeypatch, tmp_path):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    model = next(m for m in cfg.models if m.name == "qwen")
    model.recipe["flash_attn"] = "on"
    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"flash_attn": None})
    assert response.status_code == 200
    assert "flash_attn" not in model.recipe


def test_admin_edit_rejects_bad_flash_attn(monkeypatch, tmp_path):
    app, _cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"flash_attn": "yes"})
    assert response.status_code == 400


def test_admin_edit_rejects_bad_batch_size(monkeypatch, tmp_path):
    app, _cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"batch_size": 0})
    assert response.status_code == 400


def test_admin_edit_can_set_and_clear_speculation(monkeypatch, tmp_path):
    app, cfg = _edit_app(monkeypatch, tmp_path)
    cfg.models.append(
        ModelConfig(
            name="qwen-draft",
            path="/models/qwen-draft.gguf",
            port=18081,
            gpu_pci_slot="0000:03:00.0",
        )
    )
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit",
            json={
                "spec_type": "draft-simple",
                "spec_draft_name": "qwen-draft",
                "spec_draft_n_max": 4,
            },
        )
        assert response.status_code == 200
        response = client.post("/admin/models/qwen/edit", json={"spec_type": "draft-mtp,ngram-mod"})
        assert response.status_code == 200
        assert cfg.find_model("qwen").recipe["spec_type"] == "draft-mtp,ngram-mod"
        response = client.post(
            "/admin/models/qwen/edit",
            json={
                "spec_type": None,
                "spec_draft_name": None,
                "spec_draft_n_max": None,
            },
        )
    assert response.status_code == 200
    model = cfg.find_model("qwen")
    assert model is not None
    assert "spec_type" not in model.recipe
    assert "spec_draft_name" not in model.recipe
    assert "spec_draft_n_max" not in model.recipe


def test_admin_edit_rejects_unknown_speculative_draft(monkeypatch, tmp_path):
    app, _cfg = _edit_app(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/admin/models/qwen/edit",
            json={"spec_draft_name": "not-registered"},
        )
    assert response.status_code == 400


def test_admin_edit_persists_to_custom_config_path(monkeypatch, tmp_path):
    """Regression: /admin/models/{name}/edit must honour --config."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    custom_path = tmp_path / "custom.toml"
    default_path = tmp_path / "default" / "config.toml"
    monkeypatch.setattr("arc_llama.config.default_config_path", lambda: default_path)

    cfg = Config(
        server=ServerConfig(admin_token=None),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)],
        models=[
            ModelConfig(
                name="qwen",
                path="/models/qwen.gguf",
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                recipe={"ctx": 8192},
            )
        ],
        tune=TuneConfig(auto=False),
    )
    app = create_app(cfg, config_path=custom_path)

    with TestClient(app) as client:
        response = client.post("/admin/models/qwen/edit", json={"ctx": 4096})

    assert response.status_code == 200
    assert custom_path.exists()
    assert not default_path.exists()
    model = next(m for m in cfg.models if m.name == "qwen")
    assert model.recipe["ctx"] == 4096


def test_admin_scan_persists_to_custom_config_path(monkeypatch, tmp_path):
    """Regression: /admin/scan must honour --config when persisting discoveries."""
    import arc_llama.server as server_mod
    from arc_llama import models as models_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    custom_path = tmp_path / "custom.toml"
    default_path = tmp_path / "default" / "config.toml"
    monkeypatch.setattr("arc_llama.config.default_config_path", lambda: default_path)

    cfg = Config(
        server=ServerConfig(admin_token=None),
        paths=PathsConfig(models_dir=str(tmp_path / "models")),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)],
        models=[],
        tune=TuneConfig(auto=False),
    )
    app = create_app(cfg, config_path=custom_path)

    fake_model = ModelConfig(
        name="new",
        path=str(tmp_path / "new.gguf"),
        port=18081,
        gpu_pci_slot="0000:03:00.0",
    )

    monkeypatch.setattr(models_mod, "discover_ggufs", lambda c: [fake_model])

    def fake_register(c, found):
        c.models.extend(found)
        return found

    monkeypatch.setattr(models_mod, "register_discovered", fake_register)

    with TestClient(app) as client:
        response = client.post("/admin/scan")

    assert response.status_code == 200
    assert custom_path.exists()
    assert not default_path.exists()
    assert any(m.name == "new" for m in cfg.models)


def test_admin_models_reload_picks_up_cli_added_models(monkeypatch, tmp_path):
    """`arc-llama add` saves config.toml in another process; the running server must load it and keep it."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    path = tmp_path / "config.toml"
    gpu = GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)
    old = ModelConfig(name="old", path=str(tmp_path / "old.gguf"), port=18080, gpu_pci_slot=gpu.pci_slot)
    cfg = Config(server=ServerConfig(admin_token=None), paths=PathsConfig(models_dir=str(tmp_path / "models")),
                 gpus=[gpu], models=[old], tune=TuneConfig(auto=False))
    cfg.save(path)
    app = create_app(cfg, config_path=path)
    on_disk = load_config(path)
    on_disk.models.append(ModelConfig(name="new", path=str(tmp_path / "new.gguf"), port=18081,
                                      gpu_pci_slot=gpu.pci_slot))
    on_disk.save(path)

    with TestClient(app) as client:
        response = client.post("/admin/models/reload")
        again = client.post("/admin/models/reload")

    assert response.status_code == 200 and response.json() == {"added": ["new"]}
    assert again.json() == {"added": []}
    assert [m.name for m in cfg.models] == ["old", "new"]
    cfg.save(path)  # a later web UI save no longer erases the CLI-added model
    assert load_config(path).find_model("new") is not None


def test_local_request_bumps_tuner_use_count(monkeypatch, tmp_path):
    """A real /v1/chat/completions request must call Autotuner.bump_use."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)

    cfg = Config(
        server=ServerConfig(admin_token=None),
        paths=PathsConfig(models_dir=str(tmp_path / "models")),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24 * 1024,
            ),
        ],
        models=[
            ModelConfig(
                name="qwen",
                path=str(tmp_path / "qwen.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
            ),
        ],
        # Keep auto=False so the real lifespan does not spin up a background
        # tuner and overwrite our fake one.
        tune=TuneConfig(auto=False, idle_seconds=120, min_uses=1),
    )

    bumped: list[str] = []

    class FakeTuner:
        def bump_use(self, name: str) -> None:
            bumped.append(name)

        def abort_sweep(self) -> bool:
            return False

        async def stop(self) -> None:
            pass

    app = create_app(cfg)
    # Bypass lifespan so our fake tuner survives and does not need a full loop.
    app.state.tuner = FakeTuner()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 200
    assert "qwen" in bumped


@pytest.mark.parametrize("from_benchmark", [False, True])
def test_user_request_aborts_a_running_sweep(monkeypatch, tmp_path, from_benchmark):
    """A user chat aborts the sweep as it arrives, so one that finishes inside
    the tune's baseline measurement isn't missed. The tune's own benchmark
    requests don't abort it."""
    import arc_llama.server as server_mod
    from arc_llama.benchmark import BENCHMARK_HEADER

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    cfg = Config(
        server=ServerConfig(admin_token=None),
        paths=PathsConfig(models_dir=str(tmp_path / "models")),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage")],
        models=[
            ModelConfig(
                name="qwen",
                path=str(tmp_path / "qwen.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
            ),
        ],
        tune=TuneConfig(auto=False),
    )
    aborts: list[bool] = []

    class FakeTuner:
        def bump_use(self, name: str) -> None:
            pass

        def abort_sweep(self) -> bool:
            aborts.append(True)
            return True

        async def stop(self) -> None:
            pass

    app = create_app(cfg)
    app.state.tuner = FakeTuner()
    headers = {BENCHMARK_HEADER: "1"} if from_benchmark else {}
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
            headers=headers,
        )

    assert response.status_code == 200
    assert aborts == ([] if from_benchmark else [True])


def test_custom_config_path_used_by_autotune_save(monkeypatch, tmp_path):
    """create_app(config_path=...) must make the autotuner save to that path."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)

    custom_path = tmp_path / "custom.toml"
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24 * 1024,
            ),
        ],
        models=[
            ModelConfig(
                name="qwen",
                path=str(tmp_path / "qwen.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
            ),
        ],
        tune=TuneConfig(auto=True, idle_seconds=120, min_uses=1),
    )

    app = create_app(cfg, config_path=custom_path)

    saved = []

    class FakeTuner:
        def __init__(self, on_save):
            self.on_save = on_save

        async def stop(self) -> None:
            pass

    import arc_llama.autotune as autotune_mod

    async def fake_start_autotuner(cfg, router, *, version, on_save=None):
        saved.append(on_save)
        return FakeTuner(on_save)

    monkeypatch.setattr(autotune_mod, "start_autotuner", fake_start_autotuner)

    # Trigger lifespan to wire the tuner. The fake tuner has a no-op stop()
    # so shutdown does not fail.
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    assert saved
    on_save = saved[0]
    assert on_save is not None
    # Invoking on_save should write to the custom path.
    on_save()
    assert custom_path.exists()


def test_admin_tune_abort_uses_public_method(monkeypatch):
    """DELETE /admin/tune must call Autotuner.abort_sweep(), not _abort_event."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)

    calls: list[bool] = []

    class FakeTuner:
        running_model = "qwen"

        def abort_sweep(self) -> bool:
            calls.append(True)
            return True

        async def stop(self) -> None:
            pass

    cfg = Config(
        server=ServerConfig(admin_token="secret"),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24 * 1024,
            ),
        ],
        models=[
            ModelConfig(
                name="qwen",
                path="/models/qwen.gguf",
                port=18080,
                gpu_pci_slot="0000:03:00.0",
            ),
        ],
        tune=TuneConfig(auto=False),
    )
    app = create_app(cfg)
    app.state.tuner = FakeTuner()

    with TestClient(app) as client:
        response = client.delete("/admin/tune", headers={"Authorization": "Bearer secret"})

    assert response.status_code == 200
    assert response.json()["aborted"] is True
    assert calls


# ---------------------------------------------------------------------------
# inflight must span the whole request lifetime (AUTOTUNE_ROUND3 defect A)
#
# These drive the real app through TestClient against a fake backend whose
# response is slow, and assert router.inflight > 0 while the response is
# still being produced. Calling ensure_active directly would prove nothing:
# the defect shipped precisely because the counter only covered ensure_active.
# ---------------------------------------------------------------------------


def _wait_drained(router, timeout: float = 5.0) -> None:
    import time as _time

    deadline = _time.monotonic() + timeout
    while router.inflight != 0 and _time.monotonic() < deadline:
        _time.sleep(0.01)


def test_inflight_covers_non_streaming_generation(monkeypatch):
    import threading

    import arc_llama.server as server_mod

    entered = threading.Event()
    release = threading.Event()

    class SlowClient:
        def __init__(self, timeout=None, trust_env=True):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, content=None, headers=None):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            return FakeResponse()

        async def aclose(self):
            pass

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", SlowClient)
    app = create_app(Config(tune=TuneConfig(auto=False)))

    with TestClient(app) as client:
        result: dict = {}

        def do_request():
            result["r"] = client.post(
                "/v1/chat/completions",
                json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
            )

        t = threading.Thread(target=do_request)
        t.start()
        try:
            # The fake backend has the request and is "generating": the
            # request holds the GPU, so the counter must be up.
            assert entered.wait(timeout=5)
            assert app.state.router.inflight > 0
        finally:
            release.set()
            t.join(timeout=10)

    assert result["r"].status_code == 200
    _wait_drained(app.state.router)
    assert app.state.router.inflight == 0


def test_inflight_covers_streaming_generation(monkeypatch):
    import threading

    import arc_llama.server as server_mod

    entered = threading.Event()
    release = threading.Event()

    class SlowStream:
        status_code = 200
        headers = {"content-type": "text/event-stream"}
        closed = False

        async def aiter_raw(self):
            entered.set()
            while not release.is_set():
                await asyncio.sleep(0.01)
            yield b"data: one\n\n"

        async def aclose(self):
            self.closed = True

    class SlowStreamClient:
        def __init__(self, timeout=None, trust_env=True):
            pass

        def build_request(self, method, url, content=None, headers=None):
            return {"method": method, "url": url, "content": content, "headers": headers}

        async def send(self, request, stream=False):
            assert stream is True
            return SlowStream()

        async def aclose(self):
            pass

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", SlowStreamClient)
    app = create_app(Config(tune=TuneConfig(auto=False)))

    with TestClient(app) as client:
        result: dict = {}

        def do_request():
            with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "qwen",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ) as r:
                result["status"] = r.status_code
                result["body"] = b"".join(r.iter_bytes())

        t = threading.Thread(target=do_request)
        t.start()
        try:
            # The streamed body has started but not finished: still inflight.
            assert entered.wait(timeout=5)
            assert app.state.router.inflight > 0
        finally:
            release.set()
            t.join(timeout=10)

    assert result["status"] == 200
    assert result["body"].startswith(b"data: one\n\n")
    assert b"inference_interrupted" in result["body"]
    # The decrement lives in the close_upstream BackgroundTask, which runs
    # after the body is fully sent.
    _wait_drained(app.state.router)
    assert app.state.router.inflight == 0


def test_inflight_decremented_when_load_fails(monkeypatch):
    """A failed load must not leak the in-flight count."""
    import arc_llama.server as server_mod

    class FailingRouter(FakeRouter):
        async def ensure_active(self, query, *, acquire: bool = False):
            raise RuntimeError("llama-server did not become healthy")

    monkeypatch.setattr(server_mod, "Router", FailingRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app(Config(tune=TuneConfig(auto=False)))

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert response.status_code == 503
    _wait_drained(app.state.router)
    assert app.state.router.inflight == 0


class ColdStartBackend(FakeBackend):
    """Process alive, health check not yet passed — a cold start in progress."""

    ready = False


async def test_health_does_not_report_cold_start_as_loaded(monkeypatch):
    """A subprocess that exists but has not passed its health check is not
    'loaded': during a cold start or a crash-respawn the port is not serving,
    and dashboards or scripts gating on this field would act on a lie."""
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    # Explicit token-less config: the autouse isolated-config fixture generates
    # an admin token, which would 401 the /admin/status call below.
    app = create_app(Config(server=ServerConfig(admin_token=None)))

    async with app.router.lifespan_context(app):
        await app.state.ready.wait()
        app.state.router._servers["qwen"] = ColdStartBackend()
        transport = _ASGITransport(app=app)
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            health = (await client.get("/health")).json()
        assert health["loaded_models"] == [], "cold-starting model reported as loaded"
        # Not loading either: outside ensure_active this is a model being stopped.
        assert health["status"] == "ok"
        app.state.router._loading_futures["qwen"] = asyncio.get_running_loop().create_future()
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            health = (await client.get("/health")).json()
        del app.state.router._loading_futures["qwen"]
        assert health["status"] == "loading"
        assert health["loading_models"] == ["qwen"]
        async with _HttpxAsyncClient(transport=transport, base_url="http://test") as client:
            status = (await client.get("/admin/status")).json()
        entry = next(m for m in status["models"] if m["name"] == "qwen")
        assert entry["loaded"] is False
        assert entry["file_readiness"]["status"] in {"available", "missing"}


def test_client_preserves_application_lifespan_across_requests(monkeypatch):
    import arc_llama.server as server_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config()
    cfg.tune.auto = False
    with TestClient(create_app(cfg, plugins=[])) as client:
        router = client.app.state.router
        router.last_activity = 123.0
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.app.state.router is router
        assert router.last_activity == 123.0


@pytest.mark.parametrize(
    "payload", [[], None, 42, "text", {"model": []}, {"model": 1}, {"stream": "false"}]
)
def test_proxy_rejects_invalid_json_shapes_before_routing(tmp_path, payload):
    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path)))
    cfg.tune.auto = False
    with TestClient(create_app(cfg, plugins=[])) as client:
        response = client.post(
            "/v1/chat/completions",
            content=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400


@pytest.mark.parametrize(
    "path", ["/v1/agent", "/v1/agent/missing/confirm", "/v1/agent/missing/plan", "/v1/agent/missing/answer"]
)
@pytest.mark.parametrize("body", [[], None, "invalid"])
def test_agent_endpoints_reject_nonobject_json(path, body):
    with TestClient(create_app(Config(), plugins=[]), raise_server_exceptions=False) as client:
        assert (
            client.post(
                path, content=json.dumps(body), headers={"Content-Type": "application/json"}
            ).status_code
            == 400
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", []),
        ("task", 42),
        ("task", " "),
        ("root", []),
        ("folder", {}),
        ("profile", 42),
        ("auto_confirm", "false"),
        ("plan_mode", 1),
        ("max_turns", "bad"),
        ("max_turns", True),
        ("max_turns", 1.5),
        ("max_turns", 0),
    ],
)
def test_agent_endpoint_rejects_invalid_fields(field, value):
    body = {"model": "test", "task": "test", field: value}
    with TestClient(create_app(Config(), plugins=[]), raise_server_exceptions=False) as client:
        assert client.post("/v1/agent", json=body).status_code == 400


@pytest.mark.parametrize("endpoint", ["confirm", "plan"])
@pytest.mark.parametrize("approved", ["false", 1, None])
def test_agent_approval_requires_boolean(endpoint, approved):
    with TestClient(create_app(Config(), plugins=[]), raise_server_exceptions=False) as client:
        assert (
            client.post(f"/v1/agent/missing/{endpoint}", json={"approved": approved}).status_code
            == 400
        )


def test_agent_resets_confirmation_before_each_tool(monkeypatch, tmp_path):
    import arc_llama.server as server_mod

    observed = []

    async def fake_agent(**kwargs):
        for index, approved in enumerate((True, False)):
            yield {
                "type": "confirm_required",
                "id": str(index),
                "tool": "write_file",
                "arguments": {},
            }
            event, result = next(iter(app.state.pending_confirmations.values()))
            assert not event.is_set()
            assert result["approved"] is False
            result["approved"] = approved
            event.set()
            observed.append(await kwargs["confirm_callback"](str(index), "write_file", {}))
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_agent", fake_agent)
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    app = create_app(cfg, plugins=[])
    with TestClient(app) as client:
        response = client.post("/v1/agent", json={"model": "test", "task": "two tools"})
        assert response.status_code == 200
    assert observed == [True, False]
    assert not app.state.pending_confirmations


def test_queue_metrics_include_resource_admission_wait(monkeypatch):
    from contextlib import asynccontextmanager

    import arc_llama.server as server_mod

    class TimedRouter(FakeRouter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.timings = MagicMock()

    class DelayedAdmission:
        @asynccontextmanager
        async def acquire(self, *args, **kwargs):
            await asyncio.sleep(0.05)
            yield

    monkeypatch.setattr(server_mod, "Router", TimedRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", FakeAsyncClient)
    app = create_app(Config(), plugins=[])
    with TestClient(app) as client:
        app.state.resources = DelayedAdmission()
        response = client.post("/v1/chat/completions", json={"model": "qwen", "messages": []})
        assert response.status_code == 200
        assert app.state.router.timings.record_queue_wait.call_args.args[0] >= 0.04


def test_agent_question_is_answered_through_the_answer_endpoint(monkeypatch, tmp_path):
    import asyncio

    import httpx

    import arc_llama.server as server_mod

    got = []
    questions = [{"question": "Which?", "header": "", "options": [{"label": "A", "description": ""}], "multiple": False, "custom": True}]

    async def fake_agent(**kwargs):
        waiting = asyncio.ensure_future(kwargs["question_callback"]("q1", questions))
        yield {"type": "question_required", "id": "q1", "call_id": "q1", "questions": questions}
        while not app.state.pending_questions:
            await asyncio.sleep(0)
        run_id = next(iter(app.state.pending_questions))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as inner:
            assert (await inner.post(f"/v1/agent/{run_id}/answer", json={"answers": [["A"], ["B"]]})).status_code == 400
            assert (await inner.post(f"/v1/agent/{run_id}/answer", json={"answers": [[" A ", "typed"]]})).status_code == 200
        got.append(await waiting)
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_agent", fake_agent)
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    app = create_app(cfg, plugins=[])
    with TestClient(app) as client:
        response = client.post("/v1/agent", json={"model": "test", "task": "ask me", "questions": True})
        assert response.status_code == 200
        asked = next(json.loads(line[6:]) for line in response.text.splitlines() if '"question_required"' in line)
        assert asked["run_id"] and asked["questions"] == questions
        assert client.post("/v1/agent/missing/answer", json={"answers": None}).status_code == 404
    assert got == [[["A", "typed"]]]
    assert not app.state.pending_questions


def test_agent_offers_questions_only_to_a_client_that_answers_them(monkeypatch, tmp_path):
    import arc_llama.server as server_mod

    seen = []

    async def fake_agent(**kwargs):
        seen.append(kwargs["question_callback"])
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_agent", fake_agent)
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    app = create_app(cfg, plugins=[])
    with TestClient(app) as client:
        # A script with nobody to answer would leave the model waiting on a question.
        assert client.post("/v1/agent", json={"model": "test", "task": "go"}).status_code == 200
        assert client.post("/v1/agent", json={"model": "test", "task": "go", "questions": True}).status_code == 200
        assert client.post("/v1/agent", json={"model": "test", "task": "go", "questions": "yes"}).status_code == 400
    assert seen[0] is None and callable(seen[1]) and len(seen) == 2


@pytest.mark.parametrize("single_resident", [True, False])
def test_model_edit_preview_validates_estimates_without_mutation(monkeypatch, tmp_path, single_resident):
    import copy

    import arc_llama.server as server_mod

    app, cfg = _edit_app(monkeypatch, tmp_path)
    cfg.server.single_resident = single_resident
    cfg.server.admin_token = "secret"
    before = copy.deepcopy(cfg.models[0])
    seen = []

    def estimate(model, gpu, cache, cfg):
        seen.append((model.recipe, model.kv_class, gpu.pci_slot))
        return {"estimated_mb": 7000, "headroom_mb": 17576, "fit": True}

    monkeypatch.setattr(server_mod, "model_vram_fit_info", estimate)
    monkeypatch.setattr(cfg, "save", lambda *a: pytest.fail("preview saved config"))
    monkeypatch.setattr(FakeRouterWithRebuild, "rebuild_model", lambda *a: pytest.fail("preview rebuilt runtime"))
    headers = {"Authorization": "Bearer secret"}
    body = {"preview": True, "ctx": 16384, "cache_type_k": "q4_0", "kv_class": "moe_a3b"}
    with TestClient(app) as client:
        assert client.post("/admin/models/qwen/edit", json=body).status_code == 401
        assert client.post("/admin/models/qwen/edit", json={**body, "ctx": -1}, headers=headers).status_code == 400
        response = client.post("/admin/models/qwen/edit", json=body, headers=headers)
        assert response.status_code == 200
        assert response.json()["preview"] is True
        fit = response.json()["vram_estimate"]
        assert fit["estimated_mb"] == 7000
        assert fit["fit"] is (True if single_resident else None)
    assert seen[-1][0]["ctx"] == 16384 and seen[-1][0]["cache_type_k"] == "q4_0"
    assert seen[-1][1] == "moe_a3b"
    assert cfg.models[0] == before
    assert cfg.model_saved_settings == {}


def test_admin_status_and_ctx_only_edit_preserve_untouched_settings(monkeypatch, tmp_path):
    from arc_llama.config import load_config

    monkeypatch.setattr(FakeRouterWithRebuild, "all_models", lambda self: self.cfg.models)
    app, cfg = _edit_app(monkeypatch, tmp_path)
    cfg.models[0].recipe = {"ctx": 32768, "parallel": 4}
    cfg.models[0].idle_unload_minutes = 30
    cfg_path = tmp_path / "config" / "arc-llama" / "config.toml"
    cfg.save(cfg_path)
    app.state.config_path = cfg_path

    with TestClient(app) as client:
        status = client.get("/admin/status")
        assert status.status_code == 200
        m = status.json()["models"][0]
        assert m["parallel"] == 4
        assert m["idle_unload_minutes"] == 30
        assert m["cache_type_k"] is None
        assert m["cache_type_v"] is None

        edited = client.post("/admin/models/qwen/edit", json={"ctx": 16384, "reload": True})
        assert edited.status_code == 200

    reloaded = load_config(cfg_path)
    saved = reloaded.models[0]
    assert saved.recipe["ctx"] == 16384
    assert saved.recipe["parallel"] == 4
    assert saved.idle_unload_minutes == 30
    assert "cache_type_k" not in saved.recipe
    assert "cache_type_v" not in saved.recipe

