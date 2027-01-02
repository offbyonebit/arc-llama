"""Tests for US02: frozen or device-lost model restart even when /health says ok."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from arc_llama.config import Config, ModelConfig
from arc_llama.launcher import LaunchPlan
from arc_llama.router import Router


class _FakeServer:
    def __init__(self, name: str, port: int = 19001, auth_token: str | None = None) -> None:
        self.name = name
        self.plan = LaunchPlan(
            argv=["llama-server"],
            env={},
            backend_url=f"http://127.0.0.1:{port}",
            health_url=f"http://127.0.0.1:{port}/health",
            auth_token=auth_token,
        )
        self.ready = True
        self.is_running = True
        self.suspect_reason: str | None = None
        self.stops = 0
        self.starts = 0

    async def astop(self) -> None:
        self.stops += 1
        self.ready = False
        self.is_running = False

    def start(self, log_dir: Path | None = None) -> None:
        del log_dir
        self.starts += 1
        self.is_running = True

    async def wait_ready(self, _timeout: float) -> bool:
        self.ready = True
        return True


def _make_router(name: str = "qwen", auth_token: str | None = None) -> tuple[Router, _FakeServer]:
    cfg = Config()
    cfg.server.watchdog = True
    cfg.models = [ModelConfig(name=name, path="/tmp/qwen.gguf", port=19001, gpu_pci_slot="0")]
    rt = Router(cfg)
    srv = _FakeServer(name, auth_token=auth_token)
    rt._servers = {name: srv}  # type: ignore[dict-item]
    return rt, srv


@pytest.mark.asyncio
async def test_suspect_server_restarts_immediately_on_failed_probe_even_if_health_ok() -> None:
    rt, srv = _make_router("qwen", auth_token="secret-tok")
    srv.suspect_reason = "backend returned HTTP 500"
    seen: list[tuple[str, dict | None, str | None]] = []

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            seen.append((url, json, headers.get("Authorization") if headers else None))
            return httpx.Response(500, json={"error": "ErrorDeviceLost"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient()):
        await rt.watchdog.tick()

    assert len(seen) == 1
    assert seen[0][0].endswith("/v1/chat/completions")
    assert seen[0][1]["model"] == "qwen"
    assert seen[0][1]["max_tokens"] == 1
    assert seen[0][2] == "Bearer secret-tok"
    assert srv.stops == 1 and srv.starts == 1
    assert srv.suspect_reason is None
    assert rt.watchdog.error("qwen") == "The model stopped answering, so it was restarted."


@pytest.mark.asyncio
async def test_suspect_server_timeout_probe_restarts_immediately() -> None:
    rt, srv = _make_router("qwen")
    srv.suspect_reason = "timeout before first byte"

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            raise httpx.ReadTimeout("hung")

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient()):
        await rt.watchdog.tick()

    assert srv.stops == 1 and srv.starts == 1
    assert rt.watchdog.error("qwen") == "The model stopped answering, so it was restarted."


@pytest.mark.asyncio
async def test_slow_but_alive_server_clears_suspect_mark_without_restart() -> None:
    rt, srv = _make_router("qwen")
    srv.suspect_reason = "stream stalled"

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            await asyncio.sleep(0.01)
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient()):
        await rt.watchdog.tick()

    assert srv.stops == 0 and srv.starts == 0
    assert srv.suspect_reason is None
    assert rt.watchdog.error("qwen") is None


@pytest.mark.asyncio
async def test_active_request_defers_suspect_probe() -> None:
    rt, srv = _make_router("qwen")
    srv.suspect_reason = "backend returned HTTP 500"
    rt.inflight = 1

    with patch("arc_llama.http_client.async_http_client") as mock_client:
        await rt.watchdog.tick()

    mock_client.assert_not_called()
    assert srv.suspect_reason == "backend returned HTTP 500"
    assert srv.stops == 0


@pytest.mark.asyncio
async def test_suspect_restarts_respect_three_per_hour_cap() -> None:
    rt, srv = _make_router("qwen")
    now = [1000.0]
    rt.watchdog.now = lambda: now[0]

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            return httpx.Response(500, text="device lost")

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient()):
        for _ in range(4):
            srv.suspect_reason = "device lost"
            srv.ready = True
            srv.is_running = True
            now[0] += 500
            await rt.watchdog.tick()

    assert srv.stops == 3 and srv.starts == 3
    assert "three restarts" in (rt.watchdog.error("qwen") or "")


@pytest.mark.asyncio
async def test_first_load_after_runtime_change_skips_suspect_probe(tmp_path) -> None:
    from arc_llama.config import PathsConfig
    from arc_llama.runtime_correctness import mark_runtime_changed

    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "state")))
    cfg.server.watchdog = True
    cfg.models = [ModelConfig(name="qwen", path="/tmp/qwen.gguf", port=19001, gpu_pci_slot="0")]
    mark_runtime_changed(cfg)
    rt = Router(cfg)
    srv = _FakeServer("qwen")
    srv.suspect_reason = "timeout before first byte"
    rt._servers = {"qwen": srv}  # type: ignore[dict-item]

    posts: list[str] = []

    class _HealthOnlyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            posts.append(url)
            return httpx.Response(500, json={"error": "should not probe"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _HealthOnlyClient()):
        await rt.watchdog.tick()

    assert rt.correctness.is_pending("qwen") is True
    assert posts == []
    assert srv.stops == 0
    assert srv.suspect_reason == "timeout before first byte"
    # Even without pending marker in correctness, explicit server flag skips probing.
    rt.correctness.records["qwen"]["pending"] = False
    srv.first_load_after_runtime_change = True  # type: ignore[attr-defined]
    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _HealthOnlyClient()):
        await rt.watchdog.tick()
    assert posts == []
    assert srv.stops == 0

    # Once first_load_after_runtime_change clears, suspect probe runs and restarts.
    srv.first_load_after_runtime_change = False  # type: ignore[attr-defined]

    class _FailClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            return httpx.Response(500, json={"error": "ErrorDeviceLost"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FailClient()):
        await rt.watchdog.tick()

    assert srv.stops == 1 and srv.starts == 1


@pytest.mark.asyncio
async def test_restart_notice_survives_healthy_ticks_and_clears_on_chat() -> None:
    rt, srv = _make_router("qwen")
    srv.suspect_reason = "backend returned HTTP 500"

    class _FailThenOk:
        def __init__(self, ok: bool) -> None:
            self.ok = ok

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            return httpx.Response(200 if self.ok else 500, json={"ok": self.ok})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FailThenOk(False)):
        await rt.watchdog.tick()
    assert rt.watchdog.error("qwen") == "The model stopped answering, so it was restarted."

    # Subsequent healthy /health ticks must keep the notice visible.
    srv.ready = True
    srv.is_running = True
    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FailThenOk(True)):
        await rt.watchdog.tick()
    assert rt.watchdog.error("qwen") == "The model stopped answering, so it was restarted."

    # Explicit clear on successful chat clears it; manual loaded() also clears it.
    rt.watchdog.clear_restart_notice("qwen")
    assert rt.watchdog.error("qwen") is None

    rt.watchdog.states["qwen"].error = "The model stopped answering, so it was restarted."
    rt.watchdog.loaded("qwen")
    assert rt.watchdog.error("qwen") is None


def _make_app_for_forward(monkeypatch, *, recipe: dict | None = None):
    from fastapi.testclient import TestClient

    import arc_llama.server as server_mod
    from arc_llama.config import ServerConfig

    cfg = Config(
        server=ServerConfig(
            watchdog=True,
            inference_first_response_seconds=0.2,
            inference_stream_idle_seconds=0.2,
        ),
        models=[
            ModelConfig(
                name="qwen",
                path="/tmp/qwen.gguf",
                port=19001,
                gpu_pci_slot="0",
                recipe=recipe or {},
            )
        ],
    )
    srv = _FakeServer("qwen")
    srv.first_load_after_runtime_change = False  # type: ignore[attr-defined]

    class _StubRouter:
        def __init__(self, c: Config, **_kw) -> None:
            self.cfg = c
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None
            self._servers = {"qwen": srv}
            self.cleared: list[str] = []
            self.watchdog = type(
                "_W",
                (),
                {
                    "clear_restart_notice": lambda _self, n: self.cleared.append(n),
                    "error": lambda _self, _n: None,
                    "start": lambda _self: None,
                    "close": lambda _self: asyncio.sleep(0),
                },
            )()

        def running_models(self) -> list[str]:
            return ["qwen"]

        async def ensure_active(self, name: str, *, acquire: bool = False):
            if acquire:
                self.model_inflight[name] = self.model_inflight.get(name, 0) + 1
            return cfg.models[0], srv

        def release_model(self, name: str) -> None:
            self.model_inflight[name] = max(0, self.model_inflight.get(name, 0) - 1)

        async def shutdown(self) -> None:
            return None

    monkeypatch.setattr(server_mod, "Router", _StubRouter)
    app = server_mod.create_app(cfg, plugins=[])
    return TestClient(app), srv, app


def test_forward_marks_suspect_for_chat_failures_and_skips_embed_rerank_and_cancel(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    # 1. Non-chat models reject chat (400); embedding/rerank/extra_flags HTTP 500 mark nothing.
    for path, recipe, expected_status in [
        ("/v1/chat/completions", {"embedding": True}, 400),
        ("/v1/chat/completions", {"reranking": True}, 400),
        ("/v1/chat/completions", {"extra_flags": ["--embeddings"]}, 500),
        ("/v1/embeddings", {"embedding": True}, 500),
        ("/v1/rerank", {"reranking": True}, 500),
    ]:
        client_app, srv, _app = _make_app_for_forward(monkeypatch, recipe=recipe)

        class _Resp500Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

            async def post(self, *_a, **_kw):
                return httpx.Response(500, json={"error": "input too long"})

        with patch("arc_llama.http_client.async_http_client", lambda **_kw: _Resp500Client()):
            with client_app as tc:
                resp = tc.post(path, json={"model": "qwen", "input": "x", "messages": []})
        assert resp.status_code == expected_status
        assert srv.suspect_reason is None

    # 2. Chat HTTP 500 marks suspect.
    client_app, srv, _app = _make_app_for_forward(monkeypatch)

    class _Chat500Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return httpx.Response(500, json={"error": "ErrorDeviceLost"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _Chat500Client()):
        with client_app as tc:
            resp = tc.post("/v1/chat/completions", json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 500
    assert srv.suspect_reason == "backend returned HTTP 500"

    # 3. Chat 0-byte timeout marks suspect (non-streaming and streaming).
    client_app, srv, _app = _make_app_for_forward(monkeypatch)

    class _TimeoutClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def build_request(self, method, url, **_kw):
            return httpx.Request(method, url)

        async def send(self, _req, stream=False):
            del stream
            raise httpx.ReadTimeout("no bytes")

        async def post(self, *_a, **_kw):
            raise httpx.ReadTimeout("no bytes")

        aclose = AsyncMock()

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _TimeoutClient()):
        with client_app as tc:
            r1 = tc.post("/v1/chat/completions", json={"model": "qwen", "stream": False, "messages": []})
            assert r1.status_code == 504
            assert srv.suspect_reason == "timeout waiting for reply"
            srv.suspect_reason = None
            r2 = tc.post("/v1/chat/completions", json={"model": "qwen", "stream": True, "messages": []})
            assert r2.status_code == 504
            assert srv.suspect_reason == "timeout before first byte"

    # 4. Mid-stream stall marks suspect.
    client_app, srv, _app = _make_app_for_forward(monkeypatch)

    class _StallStream:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_raw(self):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            raise httpx.ReadTimeout("stalled")

        async def aclose(self):
            return None

    class _StallClient:
        def build_request(self, method, url, **_kw):
            return httpx.Request(method, url)

        async def send(self, _req, stream=False):
            del stream
            return _StallStream()

        async def aclose(self):
            return None

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _StallClient()):
        with client_app as tc:
            r3 = tc.post("/v1/chat/completions", json={"model": "qwen", "stream": True, "messages": []})
            assert b"inference_interrupted" in r3.content
            assert srv.suspect_reason == "stream stalled or disconnected"

    # 5. Cancelled request marks nothing.
    client_app, srv, _app = _make_app_for_forward(monkeypatch)

    class _CancelClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            raise asyncio.CancelledError()

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _CancelClient()):
        # Starlette BaseHTTPMiddleware surfaces CancelledError as RuntimeError("No response returned.").
        with pytest.raises((asyncio.CancelledError, RuntimeError)):
            with client_app as tc:
                tc.post("/v1/chat/completions", json={"model": "qwen", "stream": False, "messages": []})
    assert srv.suspect_reason is None

    # 6. Chat 200 clears first_load_after_runtime_change and restart notice.
    client_app, srv, app = _make_app_for_forward(monkeypatch)
    srv.first_load_after_runtime_change = True  # type: ignore[attr-defined]

    class _OkClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _OkClient()):
        with client_app as tc:
            r4 = tc.post("/v1/chat/completions", json={"model": "qwen", "stream": False, "messages": []})
    assert r4.status_code == 200
    assert srv.first_load_after_runtime_change is False  # type: ignore[attr-defined]
    assert app.state.router.cleared == ["qwen"]

    # 7. Transient 500 followed by 200 chat clears suspect_reason.
    client_app, srv, _app = _make_app_for_forward(monkeypatch)
    srv.suspect_reason = "backend returned HTTP 500"
    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _OkClient()):
        with client_app as tc:
            r5 = tc.post("/v1/chat/completions", json={"model": "qwen", "stream": False, "messages": []})
    assert r5.status_code == 200
    assert srv.suspect_reason is None


@pytest.mark.asyncio
async def test_bline_and_disabled_self_check_not_suppressed_after_runtime_change(tmp_path) -> None:
    from arc_llama.config import PathsConfig, ServerConfig
    from arc_llama.runtime_correctness import _save, mark_runtime_changed

    # B-Line models are not marked pending and still get suspect-probed.
    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "s1")), server=ServerConfig(watchdog=True))
    cfg.models = [ModelConfig(name="bl", engine="bline", path="/tmp/bl", port=19002, gpu_pci_slot="0")]
    mark_runtime_changed(cfg)
    rt = Router(cfg)
    srv = _FakeServer("bl")
    srv.suspect_reason = "backend returned HTTP 500"
    rt._servers = {"bl": srv}  # type: ignore[dict-item]
    assert rt.correctness.is_pending("bl") is False
    assert rt.correctness.is_runtime_changed(cfg.models[0]) is False

    # Disabled runtime_self_check never suppresses suspect probing even if pending=True on disk.
    cfg2 = Config(
        paths=PathsConfig(state_dir=str(tmp_path / "s2")),
        server=ServerConfig(watchdog=True, runtime_self_check=False),
    )
    cfg2.models = [ModelConfig(name="qwen", path="/tmp/q.gguf", port=19003, gpu_pci_slot="0")]
    _save(cfg2, {"qwen": {"pending": True, "status": "pending"}})
    rt2 = Router(cfg2)
    srv2 = _FakeServer("qwen")
    srv2.suspect_reason = "backend returned HTTP 500"
    rt2._servers = {"qwen": srv2}  # type: ignore[dict-item]
    assert rt2.correctness.is_pending("qwen") is False

    class _FailClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            return httpx.Response(500, json={"error": "ErrorDeviceLost"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FailClient()):
        await rt.watchdog.tick()
        await rt2.watchdog.tick()
    assert srv.stops == 1
    assert srv2.stops == 1


@pytest.mark.asyncio
async def test_is_runtime_changed_does_not_mutate_shared_records(tmp_path) -> None:
    from arc_llama.config import PathsConfig
    from arc_llama.runtime_correctness import RuntimeCorrectness, _save

    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "s3")))
    cfg.models = [ModelConfig(name="a", path="/tmp/a.gguf", port=19004, gpu_pci_slot="0")]
    _save(cfg, {"a": {"pending": True, "status": "pending"}, "b": {"pending": True, "status": "pending"}})
    rc = RuntimeCorrectness(cfg)
    rc.records["b"] = {"pending": False, "status": "passed"}
    assert rc.is_runtime_changed(cfg.models[0]) is True
    assert rc.records["b"] == {"pending": False, "status": "passed"}


@pytest.mark.asyncio
async def test_probe_4xx_does_not_restart_and_backoff_skips_probe() -> None:
    rt, srv = _make_router("qwen")
    srv.suspect_reason = "backend returned HTTP 500"
    now = [1000.0]
    rt.watchdog.now = lambda: now[0]
    posts = 0

    class _Client404:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(200, json={"status": "ok"})

        async def post(self, url: str, json=None, headers=None):
            nonlocal posts
            posts += 1
            return httpx.Response(404, json={"error": "not found"})

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _Client404()):
        await rt.watchdog.tick()
    assert posts == 1
    assert srv.stops == 0
    assert srv.suspect_reason is None

    # During next_attempt backoff, suspect probe is skipped.
    srv.suspect_reason = "timeout"
    rt.watchdog.states["qwen"].next_attempt = now[0] + 60
    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _Client404()):
        await rt.watchdog.tick()
    assert posts == 1
    assert srv.stops == 0
