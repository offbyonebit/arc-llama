"""Tests for BL04: clamp B-Line prompt+reply overflow once and omit Ollama num_predict -1/-2."""

from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

import arc_llama.server as server_mod
from arc_llama.config import Config, ModelConfig, ServerConfig
from arc_llama.launcher import LaunchPlan


class _FakeBLineServer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.plan = LaunchPlan(
            argv=["bline"],
            env={},
            backend_url="http://127.0.0.1:19010",
            health_url="http://127.0.0.1:19010/health",
        )
        self.ready = True
        self.is_running = True
        self.suspect_reason: str | None = None
        self.first_load_after_runtime_change = False


def _make_bline_app(monkeypatch, *, engine: str = "bline"):
    cfg = Config(
        server=ServerConfig(
            watchdog=False,
            inference_first_response_seconds=5.0,
            inference_stream_idle_seconds=5.0,
        ),
        models=[
            ModelConfig(
                name="qwen4",
                engine=engine,
                path="/tmp/qwen4",
                port=19010,
                gpu_pci_slot="0",
            )
        ],
    )
    srv = _FakeBLineServer("qwen4")

    class _StubRouter:
        def __init__(self, c: Config, **_kw) -> None:
            self.cfg = c
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None
            self._servers = {"qwen4": srv}

        def running_models(self) -> list[str]:
            return ["qwen4"]

        async def ensure_active(self, name: str, *, acquire: bool = False):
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
    return TestClient(app)


def _bline_check(
    payload: dict,
    *,
    prompt_len: int,
    max_model_len: int = 65536,
    max_output_tokens: int = 0,
) -> tuple[int, dict]:
    """Exact mirror of B-Line src/server/server.cpp:1586-1602."""
    have = "max_tokens" in payload and payload["max_tokens"] is not None
    mt = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 0)
    if have and mt < 1:
        return 400, {"error": {"message": "max_tokens must be at least 1", "type": "BadRequestError", "param": "max_tokens", "code": 400}}
    if max_output_tokens > 0 and mt > max_output_tokens:
        return 400, {
            "error": {
                "message": f"max_tokens {mt} is over the server limit of {max_output_tokens} tokens.",
                "type": "BadRequestError",
                "param": "max_tokens",
                "code": 400,
            }
        }
    room = max_model_len - prompt_len
    if prompt_len >= max_model_len or mt > room:
        mt_shown = max(mt, 0)
        return 400, {
            "error": {
                "message": (
                    f"This model's maximum context length is {max_model_len} tokens. "
                    f"However, you requested {mt_shown} output tokens and your prompt contains "
                    f"{prompt_len} input tokens, for a total of {mt_shown + prompt_len} tokens."
                ),
                "type": "BadRequestError",
                "param": "max_tokens",
                "code": 400,
            }
        }
    return 200, {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": payload["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"ok:{mt}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": 1, "total_tokens": prompt_len + 1},
    }


def _install_fake_bline_client(monkeypatch, *, prompt_len: int, max_model_len: int = 65536, max_output_tokens: int = 0):
    seen: list[dict] = []

    class _FakeStream:
        def __init__(self, status_code: int, raw: bytes, headers: dict[str, str]) -> None:
            self.status_code = status_code
            self._raw = raw
            self.headers = headers

        async def aread(self) -> bytes:
            return self._raw

        async def aiter_raw(self):
            yield self._raw

        async def aclose(self) -> None:
            return None

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def build_request(self, method: str, url: str, *, content: bytes = b"", headers=None):
            return httpx.Request(method, url, content=content, headers=headers)

        async def send(self, req: httpx.Request, stream: bool = False):
            del stream
            payload = json.loads(req.content)
            seen.append(payload)
            code, obj = _bline_check(
                payload,
                prompt_len=prompt_len,
                max_model_len=max_model_len,
                max_output_tokens=max_output_tokens,
            )
            if code == 200:
                chunk = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "model": payload["model"],
                    "choices": [{"index": 0, "delta": {"content": f"ok:{payload.get('max_tokens')}"}, "finish_reason": "stop"}],
                }
                raw = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                return _FakeStream(200, raw, {"content-type": "text/event-stream"})
            return _FakeStream(code, json.dumps(obj).encode(), {"content-type": "application/json"})

        async def post(self, _url: str, *, content: bytes = b"", headers=None):
            del headers
            payload = json.loads(content)
            seen.append(payload)
            code, obj = _bline_check(
                payload,
                prompt_len=prompt_len,
                max_model_len=max_model_len,
                max_output_tokens=max_output_tokens,
            )
            return httpx.Response(code, json=obj)

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient())
    return seen


def test_bline_clamps_reply_overflow_once_non_stream_and_stream(monkeypatch) -> None:
    seen = _install_fake_bline_client(monkeypatch, prompt_len=60000, max_model_len=64000)
    with _make_bline_app(monkeypatch) as tc:
        r = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": 32000, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    assert [s["max_tokens"] for s in seen] == [32000, 4000]
    assert r.json()["choices"][0]["message"]["content"] == "ok:4000"

    seen.clear()
    with _make_bline_app(monkeypatch) as tc:
        r2 = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": 32000, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r2.status_code == 200
    assert [s["max_tokens"] for s in seen] == [32000, 4000]
    assert b"ok:4000" in r2.content


def test_bline_claude_messages_path_clamps_once(monkeypatch) -> None:
    seen = _install_fake_bline_client(monkeypatch, prompt_len=60000, max_model_len=65536)
    with _make_bline_app(monkeypatch) as tc:
        r = tc.post(
            "/v1/messages",
            json={"model": "qwen4", "max_tokens": 32000, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    assert [s["max_tokens"] for s in seen] == [32000, 5536]


def test_bline_server_output_limit_clamps_once(monkeypatch) -> None:
    seen = _install_fake_bline_client(monkeypatch, prompt_len=1000, max_model_len=65536, max_output_tokens=16384)
    with _make_bline_app(monkeypatch) as tc:
        r = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": 32000, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200
    assert [s["max_tokens"] for s in seen] == [32000, 16384]


def test_bline_prompt_too_long_fails_once_without_retry(monkeypatch) -> None:
    seen = _install_fake_bline_client(monkeypatch, prompt_len=70000, max_model_len=64000)
    with _make_bline_app(monkeypatch) as tc:
        r1 = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": 32000, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 400
        assert "maximum context length is 64000" in r1.text
        assert len(seen) == 1

        seen.clear()
        r2 = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": 32000, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 400
        assert "maximum context length is 64000" in r2.text
        assert len(seen) == 1


def test_ollama_num_predict_negative_one_and_two_omitted(monkeypatch) -> None:
    seen = _install_fake_bline_client(monkeypatch, prompt_len=100, max_model_len=65536)
    with _make_bline_app(monkeypatch) as tc:
        for np_val in (-1, -2):
            seen.clear()
            r = tc.post(
                "/api/chat",
                json={
                    "model": "qwen4",
                    "stream": False,
                    "messages": [{"role": "user", "content": "hi"}],
                    "options": {"num_predict": np_val},
                },
            )
            assert r.status_code == 200
            assert "max_tokens" not in seen[0]

            seen.clear()
            r2 = tc.post(
                "/api/generate",
                json={
                    "model": "qwen4",
                    "stream": False,
                    "prompt": "hi",
                    "options": {"num_predict": np_val},
                },
            )
            assert r2.status_code == 200
            assert "max_tokens" not in seen[0]

        seen.clear()
        r3 = tc.post(
            "/api/chat",
            json={
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
                "options": {"num_predict": 256},
            },
        )
        assert r3.status_code == 200
        assert seen[0]["max_tokens"] == 256


def test_bline_null_max_tokens_with_default_cap_clamps_once(monkeypatch) -> None:
    seen: list[dict] = []

    class _DefaultCapClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, _url: str, *, content: bytes = b"", headers=None):
            del headers
            payload = json.loads(content)
            seen.append(payload)
            effective = payload.get("max_tokens")
            if effective is None:
                # Mirror B-Line applying a default output cap when max_tokens is null/omitted.
                effective = 32000
            code, obj = _bline_check(
                {**payload, "max_tokens": effective},
                prompt_len=60000,
                max_model_len=64000,
            )
            return httpx.Response(code, json=obj)

    monkeypatch.setattr("arc_llama.http_client.async_http_client", lambda **_kw: _DefaultCapClient())
    with _make_bline_app(monkeypatch) as tc:
        r = tc.post(
            "/v1/chat/completions",
            json={"model": "qwen4", "max_tokens": None, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert seen[0]["max_tokens"] is None
        assert seen[1]["max_tokens"] == 4000
        assert tc.app.state.router.inflight == 0  # type: ignore[attr-defined]
        assert tc.app.state.router._servers["qwen4"].suspect_reason is None  # type: ignore[attr-defined]
