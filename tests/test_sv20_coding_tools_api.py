"""Tests for SV20: /v1/messages/count_tokens, GET /v1/models/{id}, and POST /v1/responses."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from arc_llama.api_keys import ApiKeyStore
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, TuneConfig
from arc_llama.server import create_app
from arc_llama.upstream import UpstreamModel


def _make_cfg(tmp_path, *, model_name: str = "org/repo:q4", aliases: list[str] | None = None) -> Config:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="admin"),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="bmg-g21", vram_mb=24576, name="Arc B60")],
        models=[
            ModelConfig(
                name=model_name,
                path=str(gguf),
                gpu_pci_slot="0000:03:00.0",
                port=18080,
                display_name="Slash Model",
                aliases=aliases or ["short-alias"],
                recipe={"ctx": 16384},
            )
        ],
        tune=TuneConfig(auto=False),
    )
    cfg.paths.state_dir = str(tmp_path)
    return cfg


class _FakeBackend:
    def __init__(self, url: str = "http://127.0.0.1:18080", *, running: bool = True, ready: bool = True):
        self.is_running = running
        self.ready = ready
        self.plan = SimpleNamespace(backend_url=url, argv=["--ctx-size", "16384"])

    async def astop(self) -> None:
        self.is_running = False
        self.ready = False


async def test_count_tokens_native_legacy_unloaded_and_x_api_key(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path, model_name="local")
    app = create_app(cfg, plugins=[])
    store = ApiKeyStore.for_state_dir(tmp_path)
    _, key = store.create("cli")
    app.state.api_keys = store
    calls: list[tuple[str, dict]] = []
    mode = "native"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        calls.append((req.url.path, body))
        if req.url.path == "/v1/chat/completions/input_tokens":
            if mode == "native":
                return httpx.Response(200, json={"input_tokens": 77})
            return httpx.Response(404, json={"error": "not found"})
        if req.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}})
        if req.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<s>formatted"})
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4, 5]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs.setdefault("transport", transport)
        return real_async_client(*args, **kwargs)

    with patch("arc_llama.http_client.httpx.AsyncClient", side_effect=mock_client):
        async with app.router.lifespan_context(app):
            await app.state.started.wait()
            app.state.api_keys = store
            rt = app.state.router
            rt._servers["local"] = _FakeBackend()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("192.168.1.50", 9000)),
                base_url="http://test",
            ) as ac:
                body = {
                    "model": "local",
                    "messages": [{"role": "user", "content": "Count me with tools"}],
                    "tools": [
                        {
                            "name": "ping",
                            "input_schema": {"type": "object", "properties": {}},
                        }
                    ],
                }
                # Missing key -> 401 in Anthropic error shape.
                r_unauth = await ac.post("/v1/messages/count_tokens", json=body)
                assert r_unauth.status_code == 401
                assert r_unauth.json()["type"] == "error"
                assert r_unauth.json()["error"]["type"] == "authentication_error"

                # Remote call with x-api-key only -> 200 native count (no max_tokens required).
                r_native = await ac.post(
                    "/v1/messages/count_tokens",
                    json=body,
                    headers={"x-api-key": key},
                )
                assert r_native.status_code == 200
                assert r_native.json() == {"input_tokens": 77}
                assert calls[0][0] == "/v1/chat/completions/input_tokens"
                assert calls[0][1]["tools"][0]["function"]["name"] == "ping"

                # Older engine returning 404 on input_tokens falls back to /apply-template + /tokenize.
                mode = "legacy"
                r_legacy = await ac.post(
                    "/v1/messages/count_tokens",
                    json=body,
                    headers={"x-api-key": key},
                )
                assert r_legacy.status_code == 200
                assert r_legacy.json() == {"input_tokens": 5}

                # Unloaded model returns estimate without calling ensure_active.
                rt._servers["local"] = _FakeBackend(running=False, ready=False)
                ensure_called = False

                async def fail_load(_name: str):
                    nonlocal ensure_called
                    ensure_called = True
                    raise AssertionError("count_tokens must not load an unloaded model")

                monkeypatch.setattr(rt, "ensure_active", fail_load)
                r_est = await ac.post(
                    "/v1/messages/count_tokens",
                    json=body,
                    headers={"x-api-key": key},
                )
                assert r_est.status_code == 200
                assert r_est.json()["input_tokens"] > 0
                assert ensure_called is False


def test_get_model_by_id_supports_slashes_aliases_upstream_and_auth(tmp_path, monkeypatch):
    import arc_llama.server as mod

    cfg = _make_cfg(tmp_path, model_name="org/repo:q4", aliases=["short-alias"])
    app = create_app(cfg, plugins=[])
    store = ApiKeyStore.for_state_dir(tmp_path)
    _, key = store.create("cli")

    class Manager:
        def __init__(self, *args):
            pass

        async def models(self):
            return [UpstreamModel("remote/model:8b", "lan", "http://lan:8080")]

        def find_model(self, name):
            return UpstreamModel("remote/model:8b", "lan", "http://lan:8080") if name == "remote/model:8b" else None

    monkeypatch.setattr(mod, "UpstreamManager", Manager)
    with TestClient(app) as client:
        app.state.api_keys = None
        r_local = client.get("/v1/models/org/repo:q4")
        assert r_local.status_code == 200
        assert r_local.json()["id"] == "org/repo:q4"
        assert r_local.json()["owned_by"] == "arc-llama"

        r_alias = client.get("/v1/models/short-alias")
        assert r_alias.status_code == 200
        assert r_alias.json()["owned_by"] == "arc-llama-alias"
        assert r_alias.json()["metadata"]["canonical"] == "org/repo:q4"

        r_up = client.get("/v1/models/remote/model:8b")
        assert r_up.status_code == 200
        assert r_up.json()["owned_by"] == "upstream:lan"

        assert client.get("/v1/models/no/such-model").status_code == 404

    async def remote_auth_check() -> None:
        async with app.router.lifespan_context(app):
            await app.state.started.wait()
            app.state.api_keys = store
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("192.168.1.50", 9000)),
                base_url="http://test",
            ) as ac:
                assert (await ac.get("/v1/models/org/repo:q4")).status_code == 401
                # x-api-key stays scoped to /v1/messages* only.
                assert (await ac.get("/v1/models/org/repo:q4", headers={"x-api-key": key})).status_code == 401
                assert (
                    await ac.get("/v1/models/org/repo:q4", headers={"Authorization": f"Bearer {key}"})
                ).status_code == 200

    import asyncio

    asyncio.run(remote_auth_check())


async def test_responses_stream_allows_ending_without_done_marker(tmp_path, monkeypatch):
    cfg = _make_cfg(tmp_path, model_name="local")
    app = create_app(cfg, plugins=[])
    events_seen = [
        b'event: response.created\ndata: {"type":"response.created","id":"resp_1"}\n\n',
        b'event: response.completed\ndata: {"type":"response.completed","id":"resp_1"}\n\n',
    ]

    class FakeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in events_seen:
                yield chunk

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/responses":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=FakeStream(),
            )
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=FakeStream(),
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs.setdefault("transport", transport)
        return real_async_client(*args, **kwargs)

    with patch("arc_llama.http_client.httpx.AsyncClient", side_effect=mock_client):
        async with app.router.lifespan_context(app):
            await app.state.started.wait()
            rt = app.state.router
            rt._servers["local"] = _FakeBackend()

            async def fake_ensure_active(name: str, **kwargs):
                if kwargs.get("acquire"):
                    rt.acquire_model(name)
                return cfg.find_model(name), rt._servers[name]

            monkeypatch.setattr(rt, "ensure_active", fake_ensure_active)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("127.0.0.1", 1234)),
                base_url="http://test",
            ) as ac:
                r = await ac.post(
                    "/v1/responses",
                    json={"model": "local", "input": "Hello", "stream": True},
                )
                assert r.status_code == 200
                assert "response.completed" in r.text
                assert "error" not in r.text.lower()

                # Existing /v1/chat/completions still requires [DONE] and emits inference_interrupted on premature EOF.
                r_chat = await ac.post(
                    "/v1/chat/completions",
                    json={"model": "local", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                )
                assert r_chat.status_code == 200
                assert "inference_interrupted" in r_chat.text
