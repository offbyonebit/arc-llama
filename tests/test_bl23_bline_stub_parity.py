"""Parity tests against real B-Line v1.5.12 --stub responses (BL23)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from arc_llama import bline_runtime as bline
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.launcher import LaunchPlan, is_health_response_ok
from arc_llama.server import create_app

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "bline_v1_5_12" / "responses.json"
TOKEN = "bl23-test-key"
MODEL = "qwen4-35b-a3b-24gb"


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_matches_pinned_bline_release() -> None:
    fx = _load_fixture()
    matches = [rel for rel in bline.BLINE_RELEASES if rel.version == fx["bline_version"]]
    assert len(matches) == 1
    assert matches[0].image.endswith(f"@{fx['image_digest']}")
    assert fx["served_model_name"] == MODEL


def test_fixture_response_shapes_match_real_v1_5_12_stub() -> None:
    r = _load_fixture()["responses"]

    # /health returns empty 200 with or without auth.
    for key in ("health_no_auth", "health_with_auth"):
        assert r[key]["status"] == 200
        assert r[key]["text"] == ""
        fake_health = httpx.Response(r[key]["status"], content=b"")
        assert is_health_response_ok(fake_health, accept_empty_health=True) is True
        assert is_health_response_ok(fake_health, accept_empty_health=False) is False

    # Missing or wrong API key returns plain-string {"error": "Unauthorized"}.
    for key in ("models_no_auth", "models_wrong_key", "chat_no_auth", "chat_wrong_key"):
        assert r[key]["status"] == 401
        assert r[key]["json"] == {"error": "Unauthorized"}

    # /v1/models includes build, modalities, reasoning_efforts, and max_output_tokens when set.
    m = r["models_ok"]["json"]["data"][0]
    assert r["models_ok"]["status"] == 200
    assert m["id"] == MODEL
    assert m["owned_by"] == "xenithium"
    assert m["build"] == "v1.5.12"
    assert m["max_model_len"] == 512
    assert m["max_output_tokens"] == 128
    assert m["architecture"] == {"input_modalities": ["text"]}
    assert "max_output_tokens" not in r["models_ok_no_output_cap"]["json"]["data"][0]
    assert r["model_single"]["status"] == 200
    assert r["model_single"]["json"]["id"] == MODEL

    # Non-stream chat, json_object, extra fields, and streaming SSE framing.
    for key in ("chat_non_stream", "chat_json_object", "chat_non_stream_extra"):
        assert r[key]["status"] == 200
        msg = r[key]["json"]["choices"][0]["message"]
        assert msg["role"] == "assistant"
        assert "reasoning" in msg
        assert r[key]["json"]["usage"]["prompt_tokens"] > 0
    assert r["chat_stream_usage"]["status"] == 200
    stream_lines = r["chat_stream_usage"]["lines"]
    assert stream_lines[0].startswith("data: ")
    assert json.loads(stream_lines[2].removeprefix("data: "))["choices"][0]["delta"]["reasoning"] == "The"
    assert "usage" in json.loads(stream_lines[-4].removeprefix("data: "))
    assert stream_lines[-2] == "data: [DONE]"
    assert r["chat_stream_return_progress"]["status"] == 200
    assert r["chat_mid_stream_disconnect"]["health_after"] == 200
    assert [x["status"] for x in r["concurrent_chats"]] == [200, 200]

    # Error responses.
    for key, needle in (
        ("chat_max_tokens_999_exceeds_output_cap", "max_tokens 999 is over the server limit of 128 tokens"),
        ("chat_max_tokens_200_exceeds_output_cap", "max_tokens 200 is over the server limit of 128 tokens"),
        ("chat_max_tokens_exceeds_ctx_no_cap", "maximum context length is 512 tokens"),
    ):
        assert r[key]["status"] == 400
        assert r[key]["json"]["error"]["code"] == 400
        assert needle in r[key]["json"]["error"]["message"]
    assert r["chat_prompt_too_long"]["status"] == 400
    assert r["chat_wrong_model"]["status"] == 404
    assert r["chat_wrong_model"]["json"]["error"]["type"] == "NotFoundError"
    assert r["messages_wrong_model"]["status"] == 404
    assert r["messages_wrong_model"]["json"]["error"]["type"] == "not_found_error"

    # Token count endpoints and Anthropic /v1/messages.
    assert r["input_tokens_not_found"]["status"] == 404
    for key in (
        "messages_count_tokens_ok",
        "messages_count_tokens_x_api_key",
        "messages_count_tokens_tools",
        "messages_count_tokens_thinking",
        "messages_count_tokens_effort",
    ):
        assert r[key]["status"] == 200
        assert isinstance(r[key]["json"]["input_tokens"], int)
        assert r[key]["json"]["input_tokens"] > 0
    assert r["messages_non_stream"]["status"] == 200
    assert r["messages_overflow"]["status"] == 200
    assert r["messages_overflow"]["json"]["usage"]["output_tokens"] == 128


def _make_parity_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_output_tokens: int = 128,
    wrong_key: bool = False,
    wrong_model_backend: bool = False,
) -> tuple[TestClient, list[tuple[str, str, dict[str, Any] | None]]]:
    import arc_llama.api.context_budget as budget_mod
    import arc_llama.server as server_mod

    fx = _load_fixture()["responses"]
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        calls.append((request.method, request.url.path, body))
        auth = request.headers.get("authorization")
        x_api_key = request.headers.get("x-api-key")
        if request.url.path == "/health":
            return httpx.Response(200, content=b"")
        if auth != f"Bearer {TOKEN}" and x_api_key != TOKEN:
            return httpx.Response(401, json=fx["models_no_auth"]["json"])
        if request.url.path == "/v1/models":
            key = "models_ok" if max_output_tokens > 0 else "models_ok_no_output_cap"
            return httpx.Response(200, json=fx[key]["json"])
        if request.url.path == "/v1/chat/completions/input_tokens":
            return httpx.Response(404, json=fx["input_tokens_not_found"]["json"])
        if request.url.path == "/v1/messages/count_tokens":
            return httpx.Response(200, json=fx["messages_count_tokens_ok"]["json"])
        if request.url.path == "/v1/chat/completions":
            assert isinstance(body, dict)
            if wrong_model_backend or body.get("model") != MODEL:
                return httpx.Response(404, json=fx["chat_wrong_model"]["json"])
            msgs_text = json.dumps(body.get("messages", []))
            if "TOO_LONG_PROMPT" in msgs_text:
                return httpx.Response(400, json=fx["chat_prompt_too_long"]["json"])
            mt = int(body.get("max_tokens") or 0)
            if max_output_tokens > 0 and mt > max_output_tokens:
                cap_key = (
                    "chat_max_tokens_200_exceeds_output_cap"
                    if mt == 200
                    else "chat_max_tokens_999_exceeds_output_cap"
                )
                return httpx.Response(400, json=fx[cap_key]["json"])
            if max_output_tokens == 0 and mt + 24 > 512:
                return httpx.Response(400, json=fx["chat_max_tokens_exceeds_ctx_no_cap"]["json"])
            if body.get("stream"):
                payload = "\n".join(fx["chat_stream_usage"]["lines"]) + "\n"
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=httpx.ByteStream(payload.encode("utf-8")),
                )
            if body.get("response_format") == {"type": "json_object"}:
                return httpx.Response(200, json=fx["chat_json_object"]["json"])
            return httpx.Response(200, json=fx["chat_non_stream"]["json"])
        return httpx.Response(404, json=fx["input_tokens_not_found"]["json"])

    real_async_client = httpx.AsyncClient

    def make_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    fake_httpx = SimpleNamespace(
        AsyncClient=make_client,
        Client=httpx.Client,
        Request=httpx.Request,
        Response=httpx.Response,
        Timeout=httpx.Timeout,
        Limits=httpx.Limits,
        HTTPError=httpx.HTTPError,
        HTTPStatusError=httpx.HTTPStatusError,
        ConnectError=httpx.ConnectError,
        ReadTimeout=httpx.ReadTimeout,
        ConnectTimeout=httpx.ConnectTimeout,
        TimeoutException=httpx.TimeoutException,
        RequestError=httpx.RequestError,
        RemoteProtocolError=httpx.RemoteProtocolError,
    )
    monkeypatch.setattr(server_mod, "httpx", fake_httpx)
    monkeypatch.setattr(budget_mod, "httpx", fake_httpx)

    cfg = Config(
        gpus=[GPUConfig(pci_slot="0000:03:00.0", name="B60", vram_mb=24382, sycl_index=0, arch="battlemage")]
    )
    cfg.server.admin_token = "admin"
    cfg.server.auto_tune = False
    cfg.server.watchdog = False
    cfg.tune.auto = False
    model = ModelConfig(
        name=MODEL,
        path="/models/qwen4",
        port=19991,
        gpu_pci_slot="0000:03:00.0",
        engine="bline",
        bline_preset=MODEL,
    )
    cfg.models = [model]

    plan = LaunchPlan(
        argv=["bline"],
        env={},
        health_url="http://127.0.0.1:19991/health",
        backend_url="http://127.0.0.1:19991",
        auth_token="bad-key" if wrong_key else TOKEN,
        container="stub",
        accept_empty_health=True,
    )
    srv = SimpleNamespace(
        name=MODEL,
        ready=True,
        is_running=True,
        plan=plan,
        engine_build="v1.5.12",
        bline_modalities=["text"],
    )

    class _Router:
        def __init__(self) -> None:
            self.cfg = cfg
            self._servers = {MODEL: srv}
            self._stopping: set[str] = set()
            self.inflight = 0
            self.last_activity = 0.0
            self.metrics: dict[str, Any] = {
                "loads": 1,
                "stops": 0,
                "load_errors": 0,
                "last_load_at": None,
                "last_error": None,
            }

        def running_models(self) -> list[str]:
            return [MODEL]

        async def clear_leftovers(self) -> None:
            return None

        async def recheck_bline(self, _srv: Any) -> None:
            return None

        async def ensure_active(self, name: str, **_kwargs: Any) -> tuple[ModelConfig, Any]:
            if name != MODEL:
                raise KeyError(f"Unknown model: {name!r}")
            return model, srv

        def acquire_model(self, _name: str) -> None:
            return None

        def release_model(self, _name: str) -> None:
            return None

        def rotate_logs(self) -> None:
            return None

        def status(self) -> dict[str, Any]:
            return {"models": [{"name": MODEL, "running": True, "ready": True, "engine": "bline"}]}

        async def shutdown(self) -> None:
            return None

        async def close(self) -> None:
            return None

    monkeypatch.setattr(server_mod, "Router", lambda *_a, **_k: _Router())
    app = create_app(cfg)
    return TestClient(app), calls


def test_proxy_handles_real_v1_5_12_parity_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    tc, calls = _make_parity_app(monkeypatch, max_output_tokens=128)
    headers = {"Authorization": "Bearer admin"}
    with tc:
        # 1. Non-stream chat mirrors reasoning -> reasoning_content (BL13) and accepts json_object.
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
        )
        assert res.status_code == 200
        msg = res.json()["choices"][0]["message"]
        assert msg["reasoning_content"] == msg["reasoning"]

        res_json = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "return json"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 32,
            },
        )
        assert res_json.status_code == 200

        # 2. Overflow against --max-output-tokens clamps once to 128 on non-stream and stream (BL04).
        calls.clear()
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 999},
        )
        assert res.status_code == 200
        sent = [b["max_tokens"] for _m, p, b in calls if p == "/v1/chat/completions" and b is not None]
        assert sent == [999, 128]

        calls.clear()
        res_stream_clamp = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 999, "stream": True},
        )
        assert res_stream_clamp.status_code == 200
        sent_stream = [b["max_tokens"] for _m, p, b in calls if p == "/v1/chat/completions" and b is not None]
        assert sent_stream == [999, 128]

        # 3. Streaming chat mirrors reasoning -> reasoning_content and ends with [DONE] (BL13).
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 24, "stream": True},
        )
        assert res.status_code == 200
        events = [
            json.loads(line.removeprefix("data: "))
            for line in res.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert any(
            ev.get("choices") and ev["choices"][0].get("delta", {}).get("reasoning_content") == "The"
            for ev in events
        )
        assert "data: [DONE]" in res.text.splitlines()

        # 4. Too-long prompt fails once with 400 and never retries (BL04).
        calls.clear()
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "TOO_LONG_PROMPT"}], "max_tokens": 16},
        )
        assert res.status_code == 400
        assert len([1 for _m, p, _b in calls if p == "/v1/chat/completions"]) == 1

        # 5. Token counting uses /v1/messages/count_tokens directly (BL05).
        calls.clear()
        res = tc.post(
            "/v1/messages/count_tokens",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert res.status_code == 200
        assert res.json() == {"input_tokens": 29}
        assert [p for _m, p, _b in calls] == ["/v1/messages/count_tokens"]

        # 6. /v1/messages clamps overflow once and translates real reasoning output cleanly (BL04/BL13).
        calls.clear()
        res = tc.post(
            "/v1/messages",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 999},
        )
        assert res.status_code == 200
        sent_msg = [b["max_tokens"] for _m, p, b in calls if p == "/v1/chat/completions" and b is not None]
        assert sent_msg == [999, 128]
        assert res.json()["type"] == "message"
        assert res.json()["content"][0]["type"] == "thinking"

        # 7. B-Line embeddings are refused clearly without hitting the container.
        calls.clear()
        res = tc.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": MODEL, "input": "hi"},
        )
        assert res.status_code == 400
        assert "no embeddings" in res.text
        assert calls == []

        # 8. Unknown model returns 404 from Arc Llama's router without hitting B-Line.
        calls.clear()
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert res.status_code == 404
        assert calls == []


def test_proxy_clamps_context_overflow_without_output_cap_and_wraps_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tc, calls = _make_parity_app(monkeypatch, max_output_tokens=0)
    headers = {"Authorization": "Bearer admin"}
    with tc:
        res = tc.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 500},
        )
        assert res.status_code == 200
        sent = [b["max_tokens"] for _m, p, b in calls if p == "/v1/chat/completions" and b is not None]
        assert sent == [500, 488]

    tc_bad, _ = _make_parity_app(monkeypatch, max_output_tokens=128, wrong_key=True)
    with tc_bad:
        res = tc_bad.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert res.status_code == 401
        err = res.json()["error"]
        assert err["message"] == "Unauthorized"
        assert err["type"] == "invalid_request_error"

    tc_404, _ = _make_parity_app(monkeypatch, max_output_tokens=128, wrong_model_backend=True)
    with tc_404:
        res = tc_404.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert res.status_code == 404
        assert res.json()["error"]["type"] == "NotFoundError"
        assert "does not exist" in res.json()["error"]["message"]
        res_msg = tc_404.post(
            "/v1/messages",
            headers=headers,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        )
        assert res_msg.status_code == 404
        assert res_msg.json()["error"]["type"] == "not_found_error"
        assert "does not exist" in res_msg.json()["error"]["message"]
