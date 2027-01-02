"""Tests for BL12: prompt progress forwarding, non-leak filtering, and TTFT isolation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse

import arc_llama.messages_api as messages_api
import arc_llama.server as server_mod
from arc_llama.config import Config, ModelConfig, ServerConfig, UpstreamConfig
from arc_llama.launcher import LaunchPlan
from arc_llama.stream_metrics import StreamMetricsObserver
from arc_llama.upstream import UpstreamModel


class _SplitByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _StubServer:
    def __init__(self, name: str, port: int = 19040) -> None:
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
    engine: str = "llama_cpp",
    upstream_mode: bool = False,
) -> tuple[Any, dict[str, Any]]:
    models = (
        []
        if upstream_mode
        else [
            ModelConfig(
                name="demo",
                engine=engine,
                path="/tmp/demo",
                port=19040,
                gpu_pci_slot="0",
            )
        ]
    )
    upstreams = (
        [UpstreamConfig(name="lan", url="http://127.0.0.1:19041")]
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
    srv = _StubServer("demo")
    state: dict[str, Any] = {"requests": [], "router": None}

    class _StubRouter:
        def __init__(self, c: Config, **_kw: Any) -> None:
            self.cfg = c
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None
            self._servers = {} if upstream_mode else {"demo": srv}
            state["router"] = self

        def all_models(self) -> list[ModelConfig]:
            return list(self.cfg.models)

        def running_models(self) -> list[str]:
            return [] if upstream_mode else ["demo"]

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
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        state["requests"].append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_SplitByteStream(stream_chunks),
            )
        return httpx.Response(
            200,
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


def _install_upstream(app: Any, model_id: str = "demo") -> None:
    um = UpstreamModel(
        id=model_id,
        upstream_name="lan",
        upstream_url="http://127.0.0.1:19041",
    )

    class _FakeUpstreamMgr:
        async def models(self) -> list[UpstreamModel]:
            return [um]

        async def refresh(self) -> list[UpstreamModel]:
            return [um]

        def find_model(self, query: str) -> UpstreamModel | None:
            return um if query in (model_id, f"{model_id}@lan") else None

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


def _sse(obj: dict[str, Any], *, sep: str = "\n\n") -> bytes:
    return f"data: {json.dumps(obj)}{sep}".encode()


def test_llama_cpp_forwards_return_progress_and_passes_chunks_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress_1 = {
        "choices": [{"finish_reason": None, "index": 0, "delta": {"role": "assistant", "content": None}}],
        "prompt_progress": {"total": 200, "cache": 40, "processed": 90, "time_ms": 50},
    }
    answer = {"choices": [{"finish_reason": None, "index": 0, "delta": {"content": "Hi"}}]}
    end = {"choices": [{"finish_reason": "stop", "index": 0, "delta": {}}]}
    app, state = _make_app(monkeypatch, engine="llama_cpp")
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=b"{}",
        stream_chunks=[_sse(progress_1), _sse(answer), _sse(end), b"data: [DONE]\n\n"],
    )
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "demo",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "return_progress": True,
            },
        )
    assert r.status_code == 200
    assert state["requests"][0]["return_progress"] is True
    events = _parse_sse_events(r.content)
    assert events[0]["prompt_progress"] == progress_1["prompt_progress"]
    assert events[1]["choices"][0]["delta"]["content"] == "Hi"
    assert events[2]["choices"][0]["finish_reason"] == "stop"


def test_bline_forwards_return_progress_and_mirrors_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    progress = {
        "choices": [],
        "prompt_progress": {"total": 100, "cache": 0, "processed": 45, "time_ms": 20},
    }
    think = {"choices": [{"index": 0, "delta": {"reasoning": "plan"}}]}
    answer = {"choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}]}
    app, state = _make_app(monkeypatch, engine="bline")
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=b"{}",
        stream_chunks=[_sse(progress), _sse(think), _sse(answer), b"data: [DONE]\n\n"],
    )
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "demo",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "return_progress": True,
            },
        )
    assert r.status_code == 200
    assert state["requests"][0]["return_progress"] is True
    events = _parse_sse_events(r.content)
    assert events[0]["choices"] == []
    assert events[0]["prompt_progress"] == progress["prompt_progress"]
    assert events[1]["choices"][0]["delta"]["reasoning_content"] == "plan"
    assert events[2]["choices"][0]["delta"]["content"] == "done"


@pytest.mark.parametrize("engine,upstream_mode", [("llama_cpp", False), ("bline", False), ("llama_cpp", True)])
@pytest.mark.parametrize("explicit_false", [False, True])
def test_unrequested_progress_stripped_and_not_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
    upstream_mode: bool,
    explicit_false: bool,
) -> None:
    llama_progress = {
        "choices": [{"finish_reason": None, "index": 0, "delta": {"role": "assistant", "content": None}}],
        "prompt_progress": {"total": 200, "cache": 20, "processed": 100, "time_ms": 30},
    }
    bline_progress = {
        "choices": [],
        "prompt_progress": {"total": 200, "cache": 20, "processed": 200, "time_ms": 60},
    }
    mixed = {
        "choices": [{"finish_reason": None, "index": 0, "delta": {"content": "Hello"}}],
        "prompt_progress": {"total": 200, "cache": 20, "processed": 200, "time_ms": 60},
    }
    end = {"choices": [{"finish_reason": "stop", "index": 0, "delta": {}}]}
    raw_llama = _sse(llama_progress, sep="\r\n\r\n")
    non_stream = json.dumps(
        {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "prompt_progress": {"total": 10, "processed": 10},
        }
    ).encode()
    app, state = _make_app(monkeypatch, engine=engine, upstream_mode=upstream_mode)
    _install_fake_backend(
        monkeypatch,
        state,
        non_stream_bytes=non_stream,
        stream_chunks=[
            raw_llama[:23],
            raw_llama[23:],
            _sse(bline_progress),
            _sse(mixed),
            _sse(end),
            b"data: [DO",
            b"NE]\r\n\r\n",
        ],
    )
    payload: dict[str, Any] = {
        "model": "demo",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    if explicit_false:
        payload["return_progress"] = False
    with TestClient(app) as client:
        if upstream_mode:
            _install_upstream(app)
        r = client.post("/v1/chat/completions", json=payload)
        r_ns = client.post(
            "/v1/chat/completions",
            json={**payload, "stream": False},
        )
    assert r.status_code == 200
    assert r_ns.status_code == 200
    if explicit_false:
        assert state["requests"][0]["return_progress"] is False
    else:
        assert "return_progress" not in state["requests"][0]
    assert b"prompt_progress" not in r.content
    assert b"\n\n\n\n" not in r.content
    assert b"\r\n\r\n\r\n\r\n" not in r.content
    assert r.content.endswith(b"data: [DONE]\r\n\r\n")
    events = _parse_sse_events(r.content)
    assert len(events) == 2
    assert events[0]["choices"][0]["delta"]["content"] == "Hello"
    assert events[1]["choices"][0]["finish_reason"] == "stop"
    assert "prompt_progress" not in r_ns.json()
    assert r_ns.json()["choices"][0]["message"]["content"] == "Hello"


@pytest.mark.parametrize("bad_value", ["yes", 1, 0, None, []])
def test_non_boolean_return_progress_rejected_400(
    monkeypatch: pytest.MonkeyPatch, bad_value: Any
) -> None:
    app, state = _make_app(monkeypatch)
    _install_fake_backend(monkeypatch, state, non_stream_bytes=b"{}", stream_chunks=[])
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "demo",
                "messages": [{"role": "user", "content": "hi"}],
                "return_progress": bad_value,
            },
        )
    assert r.status_code == 400
    assert "return_progress" in r.json()["detail"]
    assert state["requests"] == []


@pytest.mark.parametrize("path,extra", [("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}), ("/api/generate", {"prompt": "hi"})])
@pytest.mark.parametrize("stream", [False, True])
def test_ollama_never_requests_or_leaks_progress(
    monkeypatch: pytest.MonkeyPatch, path: str, extra: dict[str, Any], stream: bool
) -> None:
    non_stream = json.dumps(
        {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Ok"}, "finish_reason": "stop"}],
            "prompt_progress": {"total": 20, "processed": 20},
        }
    ).encode()
    chunks = [
        _sse({"choices": [], "prompt_progress": {"total": 20, "processed": 10}}),
        _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}], "prompt_progress": {"total": 20, "processed": 20}}),
        _sse({"choices": [{"index": 0, "delta": {"content": "Ok"}, "finish_reason": "stop"}]}),
        b"data: [DONE]\n\n",
    ]
    app, state = _make_app(monkeypatch, engine="bline")
    _install_fake_backend(monkeypatch, state, non_stream_bytes=non_stream, stream_chunks=chunks)
    with TestClient(app) as client:
        r = client.post(path, json={"model": "demo", "stream": stream, **extra})
    assert r.status_code == 200
    assert "return_progress" not in state["requests"][0]
    assert "prompt_progress" not in r.text
    if stream:
        objs = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        text = "".join(o.get("message", {}).get("content", "") + o.get("response", "") for o in objs)
        assert text == "Ok"
        assert objs[-1]["done"] is True
    else:
        body = r.json()
        assert (body.get("message", {}).get("content") or body.get("response")) == "Ok"


@pytest.mark.parametrize("stream", [False, True])
def test_messages_api_never_requests_or_leaks_progress(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    non_stream = json.dumps(
        {
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            "prompt_progress": {"total": 5, "processed": 5},
        }
    ).encode()
    chunks = [
        _sse({"id": "p1", "choices": [], "prompt_progress": {"total": 5, "processed": 2}}),
        _sse({"id": "p2", "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}], "prompt_progress": {"total": 5, "processed": 5}}),
        _sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Ok"}}]}),
        _sse({"id": "c2", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}),
        b"data: [DONE]\n\n",
    ]
    app, state = _make_app(monkeypatch, engine="bline")
    _install_fake_backend(monkeypatch, state, non_stream_bytes=non_stream, stream_chunks=chunks)
    with TestClient(app) as client:
        r = client.post(
            "/v1/messages",
            json={
                "model": "demo",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert r.status_code == 200
    assert "return_progress" not in state["requests"][0]
    assert "prompt_progress" not in r.text
    if stream:
        assert "event: message_start" in r.text
        assert '"id": "c1"' in r.text
        assert '"id": "p1"' not in r.text
        assert '"id": "p2"' not in r.text
    else:
        assert r.json()["content"][0]["text"] == "Ok"


def test_messages_api_from_openai_skips_progress_only_chunks_directly() -> None:
    async def _run() -> list[bytes]:
        async def _body() -> AsyncIterator[bytes]:
            yield _sse({"id": "p1", "choices": [], "prompt_progress": {"total": 10, "processed": 4}})
            yield _sse(
                {
                    "id": "p2",
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}],
                    "prompt_progress": {"total": 10, "processed": 8},
                }
            )
            yield _sse({"id": "c1", "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}]})
            yield b"data: [DONE]\n\n"

        resp = StreamingResponse(_body(), media_type="text/event-stream")
        out = await messages_api.from_openai(resp, "demo")
        assert isinstance(out, StreamingResponse)
        return [chunk.encode() if isinstance(chunk, str) else bytes(chunk) async for chunk in out.body_iterator]

    raw = b"".join(asyncio.run(_run())).decode()
    assert "prompt_progress" not in raw
    assert '"id": "p1"' not in raw
    assert '"id": "p2"' not in raw
    assert '"id": "c1"' in raw


def test_stream_metrics_ignores_prompt_progress_chunks_for_ttft() -> None:
    observer = StreamMetricsObserver()
    observer.feed(
        _sse(
            {
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": None}, "finish_reason": None}],
                "prompt_progress": {"total": 100, "cache": 0, "processed": 50, "time_ms": 20},
            }
        ),
        1.0,
    )
    observer.feed(
        _sse({"choices": [], "prompt_progress": {"total": 100, "cache": 0, "processed": 100, "time_ms": 40}}),
        2.0,
    )
    assert observer.first_token_at is None
    observer.feed(_sse({"choices": [{"index": 0, "delta": {"content": "Hello"}}]}), 3.5)
    assert observer.first_token_at == 3.5
