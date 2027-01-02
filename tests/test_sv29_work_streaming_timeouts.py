"""Tests for streaming SSE Work requests with separate first-response and idle timeouts."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI

from arc_llama.api.work import ensure_work
from arc_llama.config import Config, PathsConfig, ServerConfig
from arc_llama.workbench.runner import WorkManager


class _FakeStreamServer:
    def __init__(self, handler_fn):
        self._handler_fn = handler_fn
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8")) if raw else {}
                parent._handler_fn(self, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        host, port = self.server.server_address
        self.url = f"http://{host}:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _FakeStreamServer:
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _send_sse(handler: BaseHTTPRequestHandler, payload: dict[str, Any] | str) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    data = f"data: {text}\n\n".encode()
    handler.wfile.write(data)
    handler.wfile.flush()


def _start_sse(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.flush()


def _make_manager(tmp_path: Path, base_url: str, **kwargs: Any) -> WorkManager:
    return WorkManager(tmp_path / "work", base_url, "tok", **kwargs)


def test_stream_reassembles_content_reasoning_and_fragmented_tool_calls(tmp_path: Path):
    seen_bodies: list[dict[str, Any]] = []

    def handler(h: BaseHTTPRequestHandler, body: dict[str, Any]) -> None:
        seen_bodies.append(body)
        _start_sse(h)
        # Keepalive comment must not break framing.
        h.wfile.write(b": keepalive\n\n")
        h.wfile.flush()
        # Reasoning progress keeps stream alive longer than idle_timeout.
        for _ in range(4):
            _send_sse(h, {"choices": [{"delta": {"role": "assistant", "reasoning_content": "think "}}]})
            time.sleep(0.08)
        for part in ("Hello ", "world", "!"):
            _send_sse(h, {"choices": [{"delta": {"content": part}}]})
            time.sleep(0.08)
        _send_sse(
            h,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "read_", "arguments": '{"path": '},
                                }
                            ]
                        }
                    }
                ]
            },
        )
        time.sleep(0.08)
        _send_sse(
            h,
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call-2",
                                    "type": "function",
                                    "function": {"name": "list_directory", "arguments": '{"path": "."}'},
                                },
                                {
                                    "index": 0,
                                    "function": {"name": "file", "arguments": '"a.py"}'},
                                },
                            ]
                        }
                    }
                ]
            },
        )
        _send_sse(h, {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
        _send_sse(h, "[DONE]")

    with _FakeStreamServer(handler) as srv:
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=1.0,
            inference_first_response_seconds=1.0,
            inference_stream_idle_seconds=0.25,
        )
        msg = asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

    assert seen_bodies[0]["stream"] is True
    assert msg["role"] == "assistant"
    assert msg["content"] == "Hello world!"
    assert msg["tool_calls"] == [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        },
        {
            "id": "call-2",
            "type": "function",
            "function": {"name": "list_directory", "arguments": '{"path": "."}'},
        },
    ]


def test_slow_first_response_longer_than_idle_timeout_succeeds(tmp_path: Path):
    def handler(h: BaseHTTPRequestHandler, _body: dict[str, Any]) -> None:
        _start_sse(h)
        # Silent while loading/prefilling longer than idle (0.2s), within load+first (0.8s).
        time.sleep(0.45)
        _send_sse(h, {"choices": [{"delta": {"role": "assistant", "content": "ready"}}]})
        _send_sse(h, {"choices": [{"delta": {}, "finish_reason": "stop"}]})
        _send_sse(h, "[DONE]")

    with _FakeStreamServer(handler) as srv:
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=0.4,
            inference_first_response_seconds=0.4,
            inference_stream_idle_seconds=0.2,
        )
        msg = asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

    assert msg["content"] == "ready"


def test_zero_first_response_limit_waits_without_timeout(tmp_path: Path):
    def handler(h: BaseHTTPRequestHandler, _body: dict[str, Any]) -> None:
        _start_sse(h)
        time.sleep(0.35)
        _send_sse(h, {"choices": [{"delta": {"content": "no limit"}}]})
        _send_sse(h, {"choices": [{"delta": {}, "finish_reason": "stop"}]})
        _send_sse(h, "[DONE]")

    with _FakeStreamServer(handler) as srv:
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=0.1,
            inference_first_response_seconds=0.0,
            inference_stream_idle_seconds=0.2,
        )
        msg = asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

    assert msg["content"] == "no limit"


def test_mid_stream_stall_pauses_job_with_clear_message(tmp_path: Path):
    release = threading.Event()

    def handler(h: BaseHTTPRequestHandler, _body: dict[str, Any]) -> None:
        _start_sse(h)
        _send_sse(h, {"choices": [{"delta": {"role": "assistant", "content": "part 1 "}}]})
        _send_sse(h, {"choices": [{"delta": {"content": "part 2"}}]})
        release.wait(2.0)

    with _FakeStreamServer(handler) as srv:
        source = tmp_path / "project"
        source.mkdir()
        (source / "a.txt").write_text("hi\n", encoding="utf-8")
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=1.0,
            inference_first_response_seconds=1.0,
            inference_stream_idle_seconds=0.2,
        )
        ws = mgr.workspace({"root": str(source), "model": "demo", "name": "P", "verify": False})

        async def run() -> dict[str, Any]:
            await mgr.start()
            try:
                job = await mgr.create_job(ws["id"], "Do something")
                t0 = time.monotonic()
                while time.monotonic() - t0 < 2.0:
                    cur = mgr.store.get("job", job["id"])
                    if cur["state"] == "paused":
                        return cur
                    await asyncio.sleep(0.02)
                pytest.fail(f"Job did not pause after mid-stream stall: {cur}")
            finally:
                release.set()
                await mgr.shutdown()

        t0 = time.monotonic()
        paused = asyncio.run(run())
        elapsed = time.monotonic() - t0

    assert elapsed < 1.2
    assert "stopped sending mid-response" in paused["message"]
    assert "ReadTimeout" not in paused["message"]


def test_first_response_timeout_reports_clear_error(tmp_path: Path):
    release = threading.Event()

    def handler(h: BaseHTTPRequestHandler, _body: dict[str, Any]) -> None:
        _start_sse(h)
        # Keepalive comments and role-only deltas must not defeat first_timeout.
        h.wfile.write(b": keepalive\n\n")
        h.wfile.flush()
        _send_sse(h, {"choices": [{"delta": {"role": "assistant"}}]})
        release.wait(2.0)

    with _FakeStreamServer(handler) as srv:
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=0.1,
            inference_first_response_seconds=0.1,
            inference_stream_idle_seconds=1.0,
        )
        t0 = time.monotonic()
        with pytest.raises(ValueError, match="waiting for the first response"):
            asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))
        elapsed = time.monotonic() - t0
        release.set()

    assert elapsed < 0.8


def test_stream_errors_http_400_truncation_and_json_fallback(tmp_path: Path):
    mode = ["stream_err"]

    def handler(h: BaseHTTPRequestHandler, _body: dict[str, Any]) -> None:
        if mode[0] == "stream_err":
            _start_sse(h)
            _send_sse(h, {"error": {"message": "backend crashed"}})
            _send_sse(h, "[DONE]")
        elif mode[0] == "truncated":
            _start_sse(h)
            _send_sse(h, {"choices": [{"delta": {"content": "half"}}]})
        elif mode[0] == "http_400":
            raw = json.dumps({"error": {"message": "prompt exceeds 16384 context"}}).encode("utf-8")
            h.send_response(400)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(raw)))
            h.send_header("Connection", "close")
            h.end_headers()
            h.wfile.write(raw)
        elif mode[0] == "json_ok":
            raw = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "non-stream"}}]}
            ).encode("utf-8")
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(raw)))
            h.send_header("Connection", "close")
            h.end_headers()
            h.wfile.write(raw)

    with _FakeStreamServer(handler) as srv:
        mgr = _make_manager(
            tmp_path,
            srv.url,
            model_load_seconds=1.0,
            inference_first_response_seconds=1.0,
            inference_stream_idle_seconds=0.5,
        )
        with pytest.raises(ValueError, match="backend crashed"):
            asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

        mode[0] = "truncated"
        with pytest.raises(ValueError, match="ended unexpectedly"):
            asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

        mode[0] = "http_400"
        with pytest.raises(ValueError, match="prompt exceeds 16384 context"):
            asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))

        mode[0] = "json_ok"
        msg = asyncio.run(mgr._chat("demo", [{"role": "user", "content": "hi"}]))
        assert msg["content"] == "non-stream"


def test_ensure_work_forwards_server_timeout_settings(tmp_path: Path):
    app = FastAPI()
    app.state.cfg = Config(
        server=ServerConfig(
            admin_token="tok",
            model_load_seconds=420.0,
            inference_first_response_seconds=900.0,
            inference_stream_idle_seconds=75.0,
        ),
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
    )

    async def run() -> None:
        mgr = await ensure_work(app)
        try:
            assert mgr.model_load_seconds == 420.0
            assert mgr.inference_first_response_seconds == 900.0
            assert mgr.inference_stream_idle_seconds == 75.0
        finally:
            await mgr.shutdown()

    asyncio.run(run())
