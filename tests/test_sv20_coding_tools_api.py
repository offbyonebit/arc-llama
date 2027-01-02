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


async def test_count_tokens_edge_cases(tmp_path):
    cfg = _make_cfg(tmp_path, model_name="local")
    app = create_app(cfg, plugins=[])
    store = ApiKeyStore.for_state_dir(tmp_path)
    _, key = store.create("cli")
    calls: list[tuple[str, dict, str | None]] = []
    mode = "501"

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        calls.append((req.url.path, body, req.headers.get("authorization")))
        if req.url.path == "/v1/chat/completions/input_tokens":
            if mode == "native":
                return httpx.Response(200, json={"input_tokens": 91})
            return httpx.Response(501, json={"error": "not implemented"})
        if req.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<s>prompt"})
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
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
                base_body = {
                    "model": "local",
                    "max_tokens": None,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"name": "t1", "input_schema": {"type": "object", "properties": {}}}],
                }
                # Invalid x-api-key -> 401 Anthropic shape.
                r_bad_key = await ac.post(
                    "/v1/messages/count_tokens",
                    json=base_body,
                    headers={"x-api-key": "wrong"},
                )
                assert r_bad_key.status_code == 401
                assert r_bad_key.json()["type"] == "error"

                # 501 fallback tries input_tokens first, then /apply-template (with tools) + /tokenize.
                r_501 = await ac.post(
                    "/v1/messages/count_tokens",
                    json=base_body,
                    headers={"Authorization": f"Bearer {key}"},
                )
                assert r_501.status_code == 200
                assert r_501.json() == {"input_tokens": 3}
                assert [c[0] for c in calls] == [
                    "/v1/chat/completions/input_tokens",
                    "/apply-template",
                    "/tokenize",
                ]
                assert calls[1][1]["tools"][0]["function"]["name"] == "t1"

                # Image request uses native count when available, else estimates without /tokenize.
                img_body = {
                    "model": "local",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                                },
                            ],
                        }
                    ],
                }
                calls.clear()
                mode = "native"
                r_img_native = await ac.post(
                    "/v1/messages/count_tokens", json=img_body, headers={"x-api-key": key}
                )
                assert r_img_native.status_code == 200
                assert r_img_native.json() == {"input_tokens": 91}

                calls.clear()
                mode = "501"
                r_img_est = await ac.post(
                    "/v1/messages/count_tokens", json=img_body, headers={"x-api-key": key}
                )
                assert r_img_est.status_code == 200
                assert r_img_est.json()["input_tokens"] > 100
                assert [c[0] for c in calls] == ["/v1/chat/completions/input_tokens"]

                # Stopping model must not be probed; returns estimate directly.
                calls.clear()
                rt._stopping.add("local")
                try:
                    r_stop = await ac.post(
                        "/v1/messages/count_tokens", json=base_body, headers={"x-api-key": key}
                    )
                finally:
                    rt._stopping.discard("local")
                assert r_stop.status_code == 200
                assert r_stop.json()["input_tokens"] > 0
                assert calls == []

                # Unsupported document URL returns 400 in Anthropic error shape.
                r_doc_bad = await ac.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "local",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "document",
                                        "source": {"type": "url", "url": "https://example.com/a.pdf"},
                                    }
                                ],
                            }
                        ],
                    },
                    headers={"x-api-key": key},
                )
                assert r_doc_bad.status_code == 400
                assert r_doc_bad.json()["type"] == "error"

                # Non-dict JSON body returns 400 in Anthropic error shape.
                r_list = await ac.post(
                    "/v1/messages/count_tokens",
                    content=b"[]",
                    headers={"content-type": "application/json", "x-api-key": key},
                )
                assert r_list.status_code == 400
                assert r_list.json()["type"] == "error"

                # Document inside role=system message stays rejected (matches /v1/messages).
                r_sys_doc = await ac.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "local",
                        "messages": [
                            {
                                "role": "system",
                                "content": [
                                    {"type": "document", "source": {"type": "text", "data": "secret"}}
                                ],
                            },
                            {"role": "user", "content": "hi"},
                        ],
                    },
                    headers={"x-api-key": key},
                )
                assert r_sys_doc.status_code == 400
                assert r_sys_doc.json()["type"] == "error"

                # Valid text document inside tool_result converts once and forwards auth_token.
                calls.clear()
                rt._servers["local"].plan.auth_token = "llama-tok"
                mode = "native"
                r_tr_doc = await ac.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "local",
                        "messages": [
                            {"role": "user", "content": "go"},
                            {
                                "role": "assistant",
                                "content": [{"type": "tool_use", "id": "tu_1", "name": "read", "input": {}}],
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "tool_result",
                                        "tool_use_id": "tu_1",
                                        "content": [
                                            {"type": "document", "source": {"type": "text", "data": "doc-body"}}
                                        ],
                                    }
                                ],
                            },
                        ],
                    },
                    headers={"x-api-key": key},
                )
                assert r_tr_doc.status_code == 200
                assert r_tr_doc.json() == {"input_tokens": 91}
                assert calls[0][2] == "Bearer llama-tok"
                assert "doc-body" in json.dumps(calls[0][1])


async def test_bline_count_tokens_preserves_thinking_and_skips_models_call(tmp_path):
    cfg = _make_cfg(tmp_path, model_name="bline-model")
    cfg.models[0].engine = "bline"
    app = create_app(cfg, plugins=[])
    calls: list[tuple[str, dict, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content else {}
        calls.append((req.url.path, body, req.headers.get("authorization")))
        if req.url.path == "/v1/messages/count_tokens":
            return httpx.Response(200, json={"input_tokens": 123})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client(*args, **kwargs):
        kwargs.setdefault("transport", transport)
        return real_async_client(*args, **kwargs)

    with patch("arc_llama.http_client.httpx.AsyncClient", side_effect=mock_client):
        async with app.router.lifespan_context(app):
            await app.state.started.wait()
            app.state.api_keys = None
            rt = app.state.router
            backend = _FakeBackend()
            backend.plan.auth_token = "secret-bline"
            rt._servers["bline-model"] = backend
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("127.0.0.1", 1234)),
                base_url="http://test",
            ) as ac:
                r = await ac.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "short-alias",
                        "max_tokens": 64,
                        "thinking": {"type": "enabled", "budget_tokens": 2048},
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                                    {"type": "text", "text": "hello"},
                                ],
                            },
                            {"role": "user", "content": "next"},
                        ],
                    },
                )
                assert r.status_code == 200
                assert r.json() == {"input_tokens": 123}
                assert [c[0] for c in calls] == ["/v1/messages/count_tokens"]
                sent_path, sent_body, sent_auth = calls[0]
                assert sent_path == "/v1/messages/count_tokens"
                assert sent_auth == "Bearer secret-bline"
                assert sent_body["model"] == "bline-model"
                assert "max_tokens" not in sent_body
                assert sent_body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
                assert sent_body["messages"][1]["content"][0]["type"] == "thinking"

                # B-Line image requests estimate without calling /v1/messages/count_tokens.
                calls.clear()
                r_img = await ac.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "bline-model",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "look"},
                                    {
                                        "type": "image",
                                        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                                    },
                                ],
                            }
                        ],
                    },
                )
                assert r_img.status_code == 200
                assert r_img.json()["input_tokens"] > 100
                assert calls == []


async def test_responses_rejects_embedding_and_x_api_key(tmp_path):
    cfg = _make_cfg(tmp_path, model_name="embed-model")
    cfg.models[0].recipe = {"embedding": True}
    app = create_app(cfg, plugins=[])
    store = ApiKeyStore.for_state_dir(tmp_path)
    _, key = store.create("cli")
    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        app.state.api_keys = store
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app, client=("192.168.1.50", 9000)),
            base_url="http://test",
        ) as ac:
            r_unauth = await ac.post(
                "/v1/responses",
                json={"model": "embed-model", "input": "hi"},
                headers={"x-api-key": key},
            )
            assert r_unauth.status_code == 401
            assert "error" in r_unauth.json()

            r_embed = await ac.post(
                "/v1/responses",
                json={"model": "embed-model", "input": "hi"},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_embed.status_code == 400
            assert "embedding" in r_embed.json()["error"]["message"].lower()
