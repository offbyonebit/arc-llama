"""Tests for BL13: consistent reasoning_content across chat/Ollama and repeat_penalty forwarding."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import arc_llama.server as server_mod
from arc_llama.config import Config, ModelConfig, ServerConfig, UpstreamConfig
from arc_llama.launcher import LaunchPlan
from arc_llama.upstream import UpstreamModel


class _SplitByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _StubServer:
    def __init__(self, name: str, port: int = 19020) -> None:
        self.name = name
        self.plan = LaunchPlan(
            argv=[name],
            env={},
            backend_url=f"http://127.0.0.1:{port}",
            health_url=f"http://127.0.0.1:{port}/health",
        )
        self.ready = True
        self.is_running = True
        self.suspect_reason: str | None = None
        self.first_load_after_runtime_change = False


def _make_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    engine: str = "bline",
    upstream_mode: bool = False,
) -> tuple[Any, dict[str, Any]]:
    models = (
        []
        if upstream_mode
        else [
            ModelConfig(
                name="thinker",
                engine=engine,
                path="/tmp/thinker",
                port=19020,
                gpu_pci_slot="0",
            )
        ]
    )
    upstreams = (
        [UpstreamConfig(name="bline-lan", url="http://127.0.0.1:19021")]
        if upstream_mode
        else []
    )
    cfg = Config(
        server=ServerConfig(
            watchdog=False,
            inference_first_response_seconds=5.0,
            inference_stream_idle_seconds=5.0,
        ),
        models=models,
        upstreams=upstreams,
    )
    srv = _StubServer("thinker")
    state: dict[str, Any] = {"requests": [], "router": None}

    class _StubRouter:
        def __init__(self, c: Config, **_kw: Any) -> None:
            self.cfg = c
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None
            self._servers = {} if upstream_mode else {"thinker": srv}
            state["router"] = self

        def all_models(self) -> list[ModelConfig]:
            return list(self.cfg.models)

        def running_models(self) -> list[str]:
            return [] if upstream_mode else ["thinker"]

        async def ensure_active(self, name: str, *, acquire: bool = False):
            if upstream_mode:
                raise KeyError(name)
            if acquire:
                self.model_inflight[name] = self.model_inflight.get(name, 0) + 1
            return cfg.models[0], srv

        def release_model(self, name: str) -> None:
            self.model_inflight[name] = max(0, self.model_inflight.get(name, 0) - 1)

        async def clear_leftovers(self) -> None:
            return None

        async def shutdown(self) -> None:
            return None

    monkeypatch.setattr(server_mod, "Router", _StubRouter)
    app = server_mod.create_app(cfg, plugins=[])
    return app, state


def _install_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, Any],
    *,
    non_stream_bytes: bytes,
    stream_chunks: list[bytes],
    status_code: int = 200,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        state["requests"].append(body)
        if body.get("stream"):
            return httpx.Response(
                status_code,
                headers={"content-type": "text/event-stream"},
                stream=_SplitByteStream(stream_chunks),
            )
        return httpx.Response(
            status_code,
            headers={
                "content-type": "application/json",
                "content-length": str(len(non_stream_bytes)),
            },
            content=non_stream_bytes,
        )

    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(_handler)

    def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        kwargs.pop("trust_env", None)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _patched_client)


def _install_upstream(app: Any, model_id: str = "thinker") -> None:
    um = UpstreamModel(
        id=model_id,
        upstream_name="bline-lan",
        upstream_url="http://127.0.0.1:19021",
    )

    class _FakeUpstreamMgr:
        async def models(self) -> list[UpstreamModel]:
            return [um]

        async def refresh(self) -> list[UpstreamModel]:
            return [um]

        def find_model(self, query: str) -> UpstreamModel | None:
            return um if query in (model_id, f"{model_id}@bline-lan") else None

        async def proxy(
            self,
            model: UpstreamModel,
            target_path: str,
            body_bytes: bytes,
            headers: dict[str, str],
            *,
            streaming_ok: bool,
        ):
            client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
            url = f"{model.upstream_url}{target_path}"
            if streaming_ok and json.loads(body_bytes).get("stream"):
                req = client.build_request("POST", url, content=body_bytes, headers=headers)
                resp = await client.send(req, stream=True)
                return client, resp
            resp = await client.post(url, content=body_bytes, headers=headers)
            return client, resp

        async def close(self) -> None:
            return None

    app.state.upstream_mgr = _FakeUpstreamMgr()


def _parse_sse_events(raw: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            events.append(json.loads(payload))
    return events


@pytest.mark.parametrize("upstream_mode", [False, True])
def test_reasoning_only_matches_across_chat_and_ollama_stream_and_non_stream(
    monkeypatch: pytest.MonkeyPatch, upstream_mode: bool
) -> None:
    thinking = "Step 1: check.\nStep 2: solve."
    non_stream_raw = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "42",
                        "reasoning": thinking,
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    ).encode("utf-8")
    sse_full = (
        f"data: {json.dumps({'choices': [{'delta': {'reasoning': thinking}}]})}\r\n\r\n"
        f"data: {json.dumps({'choices': [{'delta': {'content': '42'}}]})}\r\n\r\n"
        "data: [DONE]\r\n\r\n"
    ).encode()
    # Split mid-JSON inside the "reasoning" chunk to exercise line buffering.
    split_at = sse_full.index(b"Step 2")
    stream_chunks = [sse_full[:split_at], sse_full[split_at : split_at + 18], sse_full[split_at + 18 :]]

    app, state = _make_app(monkeypatch, engine="bline", upstream_mode=upstream_mode)
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=non_stream_raw,
        stream_chunks=stream_chunks,
    )

    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        if upstream_mode:
            _install_upstream(app)

        # 1. OpenAI chat non-streaming
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": False},
        )
        assert r1.status_code == 200
        msg = r1.json()["choices"][0]["message"]
        assert msg["reasoning"] == thinking
        assert msg["reasoning_content"] == thinking

        # 2. OpenAI chat streaming
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": True},
        )
        assert r2.status_code == 200
        events = _parse_sse_events(r2.content)
        assert "".join(e["choices"][0]["delta"].get("reasoning", "") for e in events) == thinking
        assert "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events) == thinking

        # 3. Ollama /api/chat and /api/generate non-streaming
        r3 = client.post(
            "/api/chat",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": False},
        )
        assert r3.status_code == 200
        assert r3.json()["message"]["thinking"] == thinking

        r4 = client.post(
            "/api/generate",
            json={"model": "thinker", "prompt": "q", "stream": False},
        )
        assert r4.status_code == 200
        assert r4.json()["thinking"] == thinking

        # 4. Ollama /api/chat and /api/generate streaming
        r5 = client.post(
            "/api/chat",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": True},
        )
        assert r5.status_code == 200
        chat_rows = [json.loads(line) for line in r5.text.splitlines()]
        assert "".join(row.get("message", {}).get("thinking", "") for row in chat_rows) == thinking

        r6 = client.post(
            "/api/generate",
            json={"model": "thinker", "prompt": "q", "stream": True},
        )
        assert r6.status_code == 200
        gen_rows = [json.loads(line) for line in r6.text.splitlines()]
        assert "".join(row.get("thinking", "") for row in gen_rows) == thinking


def test_llama_cpp_local_responses_pass_through_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    non_stream_raw = b'{  "choices": [ { "message": { "role": "assistant", "content": "ok", "reasoning": "raw" } } ] }\n'
    sse_raw = b'data:  {"choices":[{"delta":{"reasoning":"raw"}}]}  \r\n\r\ndata: [DONE]\r\n\r\n'
    app, state = _make_app(monkeypatch, engine="llama_cpp", upstream_mode=False)
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=non_stream_raw,
        stream_chunks=[sse_raw[:15], sse_raw[15:]],
    )
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": False},
        )
        assert r1.status_code == 200
        assert r1.content == non_stream_raw

        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": True},
        )
        assert r2.status_code == 200
        assert r2.content == sse_raw


def test_existing_reasoning_content_is_not_overwritten_or_doubled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    non_stream_raw = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "done",
                        "reasoning": "fallback",
                        "reasoning_content": "canonical",
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    ).encode("utf-8")
    sse_raw = (
        b'data: {"choices":[{"delta":{"reasoning":"fallback","reasoning_content":"canonical"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    app, state = _make_app(monkeypatch, engine="bline", upstream_mode=False)
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=non_stream_raw,
        stream_chunks=[sse_raw],
    )
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": False},
        )
        assert r1.json()["choices"][0]["message"]["reasoning_content"] == "canonical"

        r2 = client.post("/api/chat", json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": False})
        assert r2.json()["message"]["thinking"] == "canonical"

        r3 = client.post("/api/chat", json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": True})
        rows = [json.loads(line) for line in r3.text.splitlines()]
        assert "".join(row.get("message", {}).get("thinking", "") for row in rows) == "canonical"


@pytest.mark.parametrize("stream", [False, True])
def test_non_string_reasoning_rejected_by_ollama_adapter(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    non_stream_raw = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "ok", "reasoning": 123}}]}
    ).encode("utf-8")
    sse_raw = b'data: {"choices":[{"delta":{"reasoning":["bad"]}}]}\n\ndata: [DONE]\n\n'
    app, state = _make_app(monkeypatch, engine="bline", upstream_mode=False)
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=non_stream_raw,
        stream_chunks=[sse_raw],
    )
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        resp = client.post(
            "/api/chat",
            json={"model": "thinker", "messages": [{"role": "user", "content": "q"}], "stream": stream},
        )
        if stream:
            rows = [json.loads(line) for line in resp.text.splitlines()]
            assert "error" in rows[-1]
            assert "text" in rows[-1]["error"].lower()
        else:
            assert resp.status_code == 502
            assert "text" in resp.json()["error"].lower()


def test_ollama_repeat_penalty_sends_both_names_and_omits_when_unset() -> None:
    with_pen = server_mod._ollama_to_openai(
        {"model": "thinker", "stream": False, "options": {"repeat_penalty": 1.15}},
        messages=[{"role": "user", "content": "hi"}],
    )
    assert with_pen["repeat_penalty"] == 1.15
    assert with_pen["repetition_penalty"] == 1.15

    without_pen = server_mod._ollama_to_openai(
        {"model": "thinker", "stream": False, "options": {"temperature": 0.5}},
        messages=[{"role": "user", "content": "hi"}],
    )
    assert "repeat_penalty" not in without_pen
    assert "repetition_penalty" not in without_pen
