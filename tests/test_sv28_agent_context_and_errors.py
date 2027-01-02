"""Tests for SV28 agent context trimming, tool output capping, and HTTP error reasons."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from arc_llama.agent.context import (
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    cap_tool_output,
    estimate_messages_tokens,
    format_http_error,
    prompt_token_budget,
    trim_conversation_for_context,
)
from arc_llama.agent.interactive import InteractiveAgent
from arc_llama.agent.loop import run_agent
from arc_llama.agent.tools import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    list_directory,
    read_file,
    read_multiple_files,
    read_pdf,
    run_command,
    run_command_async,
    search_files,
)
from arc_llama.api.work import ensure_work
from arc_llama.config import Config, ModelConfig, PathsConfig, ServerConfig
from arc_llama.workbench.runner import WorkManager


class _LoopbackServer:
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
                parent._handler_fn(self, self.path, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        host, port = self.server.server_address
        self.url = f"http://{host}:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackServer:
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: dict[str, Any] | str,
    *,
    content_type: str = "application/json",
) -> None:
    raw = (payload if isinstance(payload, str) else json.dumps(payload)).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)
    handler.wfile.flush()


def _send_sse_message(
    handler: BaseHTTPRequestHandler,
    content: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
) -> None:
    delta: dict[str, Any] = {"role": "assistant"}
    if content:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = [
            {
                "index": idx,
                "id": tc["id"],
                "type": "function",
                "function": tc["function"],
            }
            for idx, tc in enumerate(tool_calls)
        ]
    chunks = [
        {"choices": [{"delta": delta}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    raw = body.encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)
    handler.wfile.flush()


def _assert_tool_pairing(messages: list[dict[str, Any]]) -> None:
    expected_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if expected_ids:
            if role == "tool":
                tid = msg.get("tool_call_id")
                assert tid in expected_ids, f"unexpected tool_call_id {tid!r}"
                expected_ids.discard(tid)
                continue
            assert role == "user" and isinstance(msg.get("content"), list), (
                f"unclosed tool_calls before {msg!r}"
            )
            continue
        assert role != "tool", f"orphan tool message {msg!r}"
        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc["id"] for tc in msg["tool_calls"]}
    assert not expected_ids, f"dangling tool_call_ids: {expected_ids}"


# ---------------------------------------------------------------------------
# read_file slicing & truncation
# ---------------------------------------------------------------------------


def test_read_file_small_exact_and_slicing(tmp_path: Path):
    sample = tmp_path / "sample.txt"
    text = "".join(f"line {i}\n" for i in range(1, 11))
    sample.write_text(text, encoding="utf-8")

    # Small unsliced file is returned verbatim.
    assert read_file("sample.txt", tmp_path) == ToolResult(text)

    # Middle slice includes continuation hint pointing to line 7.
    sliced = read_file("sample.txt", tmp_path, start_line=3, line_count=4)
    assert not sliced.error
    assert "line 3\nline 4\nline 5\nline 6\n" in sliced.content
    assert "start_line=7" in sliced.content
    assert "line_count=4" in sliced.content
    assert "line 2" not in sliced.content
    assert "line 7\n" not in sliced.content

    # Slice reaching EOF returns selected lines cleanly without continuation call.
    tail = read_file("sample.txt", tmp_path, start_line=8, line_count=10)
    assert tail == ToolResult("line 8\nline 9\nline 10\n")

    # Out-of-range start_line errors.
    past = read_file("sample.txt", tmp_path, start_line=11)
    assert past.error and "past the end" in past.content

    # Invalid positive integer args (including bool) error.
    for bad in (0, -3, True, False, "2"):
        assert read_file("sample.txt", tmp_path, start_line=bad).error  # type: ignore[arg-type]
        assert read_file("sample.txt", tmp_path, line_count=bad).error  # type: ignore[arg-type]

    # Empty file handling.
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert read_file("empty.txt", tmp_path) == ToolResult("")
    assert read_file("empty.txt", tmp_path, start_line=2).error


def test_read_file_truncates_large_file_with_continuation_and_single_huge_line(tmp_path: Path):
    big = tmp_path / "big.txt"
    lines = [f"L{i:04d}: " + ("x" * 90) + "\n" for i in range(1, 401)]
    big.write_text("".join(lines), encoding="utf-8")

    first = read_file("big.txt", tmp_path, max_chars=2000)
    assert not first.error
    assert len(first.content) <= 2000
    assert "L0001:" in first.content
    assert "Call read_file(path='big.txt', start_line=" in first.content

    # Parse continuation start_line and read next chunk.
    marker = "start_line="
    start_pos = first.content.index(marker) + len(marker)
    next_line = int(first.content[start_pos:].split(",", 1)[0])
    assert next_line > 1
    second = read_file("big.txt", tmp_path, start_line=next_line, max_chars=2000)
    assert not second.error
    assert len(second.content) <= 2000
    assert f"L{next_line:04d}:" in second.content

    # Single huge minified line fits strictly inside max_chars.
    minified = tmp_path / "min.js"
    minified.write_text("A" * 10_000, encoding="utf-8")
    one = read_file("min.js", tmp_path, max_chars=1200)
    assert not one.error
    assert len(one.content) <= 1200
    assert "partial line" in one.content
    assert "omitted" in one.content

    # Huge first line in multi-line file offers continuation to line 2.
    mixed = tmp_path / "mixed.js"
    mixed.write_text(("B" * 5000) + "\nsecond line\n", encoding="utf-8")
    mix_res = read_file("mixed.js", tmp_path, max_chars=1200)
    assert not mix_res.error
    assert len(mix_res.content) <= 1200
    assert "partial line" in mix_res.content
    assert "start_line=2" in mix_res.content


# ---------------------------------------------------------------------------
# Command output & registry backstop & sibling tools
# ---------------------------------------------------------------------------


def test_command_output_keeps_head_and_tail_with_omitted_counts(tmp_path: Path):
    script = tmp_path / "emit.py"
    script.write_text(
        "print('HEAD_MARKER')\n"
        "for i in range(600):\n"
        "    print(f'row {i} ' + 'z' * 60)\n"
        "print('TAIL_MARKER')\n",
        encoding="utf-8",
    )
    cmd = f'"{sys.executable}" emit.py'
    res_sync = run_command(cmd, tmp_path)
    assert not res_sync.error
    assert len(res_sync.content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
    assert "HEAD_MARKER" in res_sync.content
    assert "TAIL_MARKER" in res_sync.content
    assert "omitted from middle" in res_sync.content
    assert "lines)" in res_sync.content
    assert "Narrow the command" in res_sync.content

    res_async = asyncio.run(run_command_async(cmd, tmp_path))
    assert not res_async.error
    assert len(res_async.content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
    assert "HEAD_MARKER" in res_async.content
    assert "TAIL_MARKER" in res_async.content
    assert "omitted from middle" in res_async.content


def test_registry_execute_backstop_and_sibling_tools(tmp_path: Path):
    async def run() -> None:
        reg = ToolRegistry()
        reg.register(
            Tool(
                name="huge_result",
                description="huge",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, ctx: ToolResult(
                    "R" * 40_000, error=True, checkpoint_id="cp-1", images=("data:image/png;base64,abc",)
                ),
            )
        )
        reg.register(
            Tool(
                name="huge_str",
                description="huge str",
                parameters={"type": "object", "properties": {}},
                handler=lambda args, ctx: "S" * 40_000,
            )
        )
        async with httpx.AsyncClient() as client:
            ctx = ToolContext(root=tmp_path, client=client)
            r1 = await reg.execute("huge_result", {}, ctx)
            assert len(r1.content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
            assert r1.error is True
            assert r1.checkpoint_id == "cp-1"
            assert r1.images == ("data:image/png;base64,abc",)
            assert "Truncated:" in r1.content

            r2 = await reg.execute("huge_str", {}, ctx)
            assert len(r2.content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
            assert "Truncated:" in r2.content

    asyncio.run(run())

    # read_multiple_files, list_directory, search_files cap output.
    (tmp_path / "a.txt").write_text("a" * 10_000, encoding="utf-8")
    (tmp_path / "b.txt").write_text("b" * 10_000, encoding="utf-8")
    assert len(read_multiple_files(["a.txt", "b.txt"], tmp_path).content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS

    many_dir = tmp_path / "many"
    many_dir.mkdir()
    for i in range(600):
        (many_dir / f"long_filename_{i:04d}_{'x' * 30}.txt").write_text("needle " + "m" * 200 + "\n", encoding="utf-8")
    assert len(list_directory("many", tmp_path).content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
    assert len(search_files("needle", tmp_path, "*.txt").content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS

    # read_pdf surfaces real HTTP error detail and caps oversized text.
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    def pdf_handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-mode") == "err":
            return httpx.Response(400, json={"detail": "PDF is encrypted"})
        return httpx.Response(200, json={"text": "P" * 30_000})

    async def run_pdf() -> None:
        transport = httpx.MockTransport(pdf_handler)
        async with httpx.AsyncClient(
            base_url="http://test", transport=transport, headers={"x-mode": "err"}
        ) as c_err:
            err = await read_pdf("doc.pdf", tmp_path, c_err)
            assert err.error
            assert "HTTP 400: PDF is encrypted" in err.content
        async with httpx.AsyncClient(base_url="http://test", transport=transport) as c_ok:
            ok = await read_pdf("doc.pdf", tmp_path, c_ok)
            assert not ok.error
            assert len(ok.content) <= DEFAULT_MAX_TOOL_OUTPUT_CHARS
            assert "Truncated:" in ok.content

    asyncio.run(run_pdf())


# ---------------------------------------------------------------------------
# trim_conversation_for_context unit tests
# ---------------------------------------------------------------------------


def test_trim_conversation_preserves_invariants_and_shortens_oldest_first():
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "INITIAL_TASK"},
    ]
    for i in range(10):
        messages.append(
            {
                "role": "assistant",
                "content": f"step {i}",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"OUT_{i} " + ("x" * 1500)})
    messages.append({"role": "user", "content": "LATEST_USER_TURN"})

    snapshot = json.dumps(messages)
    trimmed = trim_conversation_for_context(
        messages, context_tokens=4096, tools=None, keep_recent_steps=2, target_tokens=2000
    )
    # Input must never be mutated.
    assert json.dumps(messages) == snapshot
    assert trimmed[0]["content"] == "SYS_PROMPT"
    assert trimmed[1]["content"] == "INITIAL_TASK"
    assert trimmed[-1]["content"] == "LATEST_USER_TURN"
    assert estimate_messages_tokens(trimmed) <= 2000
    _assert_tool_pairing(trimmed)
    # Phase 1 shortened oldest tool outputs while keeping recent ones intact.
    assert "omitted from earlier tool result" in json.dumps(trimmed)
    assert "OUT_9 " in json.dumps(trimmed)


def _assert_no_consecutive_users(messages: list[dict[str, Any]]) -> None:
    for prev, curr in zip(messages, messages[1:], strict=False):
        assert not (prev.get("role") == "user" and curr.get("role") == "user"), (
            f"consecutive user messages: {prev!r} -> {curr!r}"
        )


def test_trim_conversation_drops_oldest_step_groups_atomically():
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(30):
        messages.append(
            {
                "role": "assistant",
                "content": "thinking " * 40,
                "tool_calls": [
                    {
                        "id": f"call-{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"call-{i}", "content": "T" * 15_000})

    trimmed = trim_conversation_for_context(
        messages, context_tokens=DEFAULT_CONTEXT_TOKENS, keep_recent_steps=4
    )
    assert estimate_messages_tokens(trimmed) <= prompt_token_budget(DEFAULT_CONTEXT_TOKENS)
    assert trimmed[0]["content"] == "SYS"
    assert trimmed[1]["content"].startswith("TASK")
    assert any("earlier step(s) omitted" in str(m.get("content", "")) for m in trimmed)
    _assert_tool_pairing(trimmed)
    _assert_no_consecutive_users(trimmed)
    # Most recent step remains intact.
    assert any(m.get("tool_call_id") == "call-29" for m in trimmed)


def test_trim_conversation_multiturn_bridge_and_coalescing():
    import re

    # Multi-turn conversation where intermediate assistant replies between task and latest user get dropped.
    convo: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "FIRST_TASK"},
    ]
    for i in range(6):
        convo.append({"role": "assistant", "content": f"reply {i} " + ("R" * 4000)})
        if i < 5:
            convo.append({"role": "user", "content": f"followup {i} " + ("U" * 4000)})
    convo.append({"role": "user", "content": "LATEST_QUESTION"})

    trimmed_mt = trim_conversation_for_context(
        convo, context_tokens=4096, keep_recent_steps=0, target_tokens=1500
    )
    _assert_no_consecutive_users(trimmed_mt)
    assert trimmed_mt[0]["content"] == "SYS"
    assert "FIRST_TASK" in trimmed_mt[1]["content"]
    assert trimmed_mt[-1]["content"] == "LATEST_QUESTION"
    assert any(
        m.get("role") == "assistant" and "earlier step(s) omitted" in str(m.get("content", ""))
        for m in trimmed_mt
    )
    # Re-trimming keeps a single notice rather than duplicating.
    retrimmed_mt = trim_conversation_for_context(
        trimmed_mt, context_tokens=4096, keep_recent_steps=0, target_tokens=1500
    )
    _assert_no_consecutive_users(retrimmed_mt)
    assert sum("earlier step(s) omitted" in str(m.get("content", "")) for m in retrimmed_mt) == 1

    # Repeated trimming across single-turn agent steps coalesces into one monotonically increasing notice.
    loop_convo: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "DO_WORK"},
    ]
    counts: list[int] = []
    for batch in range(3):
        for i in range(6):
            idx = batch * 6 + i
            loop_convo.append(
                {
                    "role": "assistant",
                    "content": "note " * 30,
                    "tool_calls": [
                        {
                            "id": f"c-{idx}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                }
            )
            loop_convo.append({"role": "tool", "tool_call_id": f"c-{idx}", "content": "Z" * 12_000})
        loop_convo[:] = trim_conversation_for_context(
            loop_convo, context_tokens=4096, keep_recent_steps=2, target_tokens=1000
        )
        _assert_no_consecutive_users(loop_convo)
        _assert_tool_pairing(loop_convo)
        notices = re.findall(r"\[(\d+) earlier step\(s\) omitted", json.dumps(loop_convo))
        assert len(notices) == 1
        counts.append(int(notices[0]))
    assert counts[0] < counts[1] < counts[2]


def test_format_http_error_variants():
    assert format_http_error(httpx.Response(400, json={"detail": "Bad ctx"})) == "HTTP 400: Bad ctx"
    assert (
        format_http_error(httpx.Response(400, json={"error": {"message": "prompt too long"}}))
        == "HTTP 400: prompt too long"
    )
    assert format_http_error(httpx.Response(503, text="backend busy")) == "HTTP 503: backend busy"
    assert format_http_error(httpx.Response(502, text="")) == "HTTP 502 Bad Gateway"
    assert (
        format_http_error(httpx.Response(500, text="<html><body>500 error</body></html>"))
        == "HTTP 500 Internal Server Error"
    )


# ---------------------------------------------------------------------------
# 30 big outputs on 16K context (run_agent, InteractiveAgent, WorkManager)
# ---------------------------------------------------------------------------


def test_thirty_big_outputs_fit_16k_for_all_three_agents(tmp_path: Path):
    project = tmp_path / "proj"
    project.mkdir()
    big_file = project / "big.log"
    big_file.write_text("LOG_LINE " + ("Q" * 15_500) + "\n", encoding="utf-8")

    state: dict[str, int] = {"loop_turn": 0, "interactive_turn": 0, "work_turn": 0}
    max_seen_tokens: dict[str, int] = {"loop": 0, "interactive": 0, "work": 0}

    def handler(h: BaseHTTPRequestHandler, path: str, body: dict[str, Any]) -> None:
        if path == "/v1/chat/budget":
            est = estimate_messages_tokens(body.get("messages", []), body.get("tools"))
            _send_json(h, 200, {"prompt_tokens": est, "context_tokens": 16_384, "exact": True})
            return

        model = body.get("model", "")
        msgs = body.get("messages", [])
        _assert_no_consecutive_users(msgs)
        _assert_tool_pairing(msgs)
        est = estimate_messages_tokens(msgs, body.get("tools"))
        max_seen_tokens[model] = max(max_seen_tokens[model], est)
        if est > 16_384:
            _send_json(h, 400, {"error": {"message": "prompt exceeds 16384 context"}})
            return

        key = f"{model}_turn"
        step = state[key]
        state[key] += 1
        if step < 30:
            tc = [
                {
                    "id": f"{model}-tc-{step}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "big.log"})},
                }
            ]
            if model == "work":
                _send_sse_message(h, tool_calls=tc)
            else:
                _send_json(
                    h,
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tc}}]},
                )
            return

        if model == "work":
            _send_sse_message(h, content="WORK_DONE")
        else:
            _send_json(
                h,
                200,
                {"choices": [{"message": {"role": "assistant", "content": f"{model.upper()}_DONE"}}]},
            )

    with _LoopbackServer(handler) as srv:
        # 1. run_agent
        async def run_loop() -> list[dict[str, Any]]:
            events = []
            async for ev in run_agent(
                task="Inspect big.log 30 times",
                model="loop",
                base_url=srv.url,
                root=project,
                auto_confirm=True,
                max_turns=35,
                context_tokens=16_384,
            ):
                events.append(ev)
            return events

        loop_events = asyncio.run(run_loop())
        assert not [e for e in loop_events if e["type"] == "error"], loop_events
        assert any(e["type"] == "assistant" and "LOOP_DONE" in e.get("content", "") for e in loop_events)
        assert max_seen_tokens["loop"] <= 16_384

        # 2. InteractiveAgent
        async def run_interactive() -> list[dict[str, Any]]:
            agent = InteractiveAgent(
                model="interactive",
                base_url=srv.url,
                root=project,
                auto_confirm=True,
                max_turns=35,
                context_tokens=16_384,
            )
            try:
                return [ev async for ev in agent.chat("Inspect big.log 30 times")]
            finally:
                await agent.close()

        ia_events = asyncio.run(run_interactive())
        assert not [e for e in ia_events if e["type"] == "error"], ia_events
        assert any(
            e["type"] == "assistant" and "INTERACTIVE_DONE" in e.get("content", "") for e in ia_events
        )
        assert max_seen_tokens["interactive"] <= 16_384

        # 3. WorkManager
        async def run_work() -> dict[str, Any]:
            mgr = WorkManager(
                tmp_path / "work",
                srv.url,
                "tok",
                context_for_model=lambda m: 16_384,
            )
            await mgr.start()
            try:
                ws = mgr.workspace(
                    {
                        "root": str(project),
                        "model": "work",
                        "allow_edits": False,
                        "allow_commands": False,
                        "verify": False,
                    }
                )
                job = await mgr.create_job(ws["id"], "Inspect big.log 30 times")
                for _ in range(1500):
                    cur = mgr.store.get("job", job["id"])
                    if cur["state"] in ("completed", "failed", "paused", "interrupted"):
                        return cur
                    await asyncio.sleep(0.02)
                return mgr.store.get("job", job["id"])
            finally:
                await mgr.shutdown()

        # WorkManager caps turns at 30, so run 29 reads + 1 final answer.
        state["work_turn"] = 1
        job = asyncio.run(run_work())
        assert job["state"] == "completed", job
        assert max_seen_tokens["work"] <= 16_384
        # Durable SQLite history stays intact (all 29 tool results preserved).
        assert sum(1 for m in job["messages"] if m.get("role") == "tool") == 29


def test_run_agent_tightens_when_budget_exceeds_ceiling(tmp_path: Path):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "notes.txt").write_text("N" * 7_500, encoding="utf-8")
    seen_lengths: list[int] = []
    seen_est_before_tighten: list[int] = []
    calls = {"turn": 0, "budget": 0}

    def handler(h: BaseHTTPRequestHandler, path: str, body: dict[str, Any]) -> None:
        if path == "/v1/chat/budget":
            calls["budget"] += 1
            if calls["budget"] == 3:
                est = estimate_messages_tokens(body.get("messages", []), body.get("tools"))
                seen_est_before_tighten.append(est)
                # Report artificially high token count (> ceiling) while est < ceiling.
                prompt_tokens = 12_000
            else:
                prompt_tokens = 1_000
            _send_json(h, 200, {"prompt_tokens": prompt_tokens, "context_tokens": 8192, "exact": True})
            return
        seen_lengths.append(len(json.dumps(body.get("messages", []))))
        step = calls["turn"]
        calls["turn"] += 1
        if step < 2:
            tc = [
                {
                    "id": f"tc-{step}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "notes.txt"})},
                }
            ]
            _send_json(h, 200, {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tc}}]})
            return
        _send_json(h, 200, {"choices": [{"message": {"role": "assistant", "content": "OK"}}]})

    with _LoopbackServer(handler) as srv:
        async def run() -> list[dict[str, Any]]:
            return [
                ev
                async for ev in run_agent(
                    task="Read notes",
                    model="m",
                    base_url=srv.url,
                    root=project,
                    auto_confirm=True,
                    max_turns=5,
                    report_context=True,
                    context_tokens=8192,
                )
            ]

        events = asyncio.run(run())
        assert not [e for e in events if e["type"] == "error"]
        ceiling = prompt_token_budget(8192)
        assert seen_est_before_tighten and seen_est_before_tighten[0] < ceiling < 12_000
        assert seen_lengths[2] < seen_lengths[1]


# ---------------------------------------------------------------------------
# Refused request real reason tests (all 3 agents, turn + plan)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,body,content_type,expected",
    [
        (400, {"detail": "Context length exceeded for qwen"}, "application/json", "HTTP 400: Context length exceeded for qwen"),
        (400, {"error": {"message": "n_ctx is too small for this prompt"}}, "application/json", "HTTP 400: n_ctx is too small for this prompt"),
        (503, "upstream gateway overloaded", "text/plain", "HTTP 503: upstream gateway overloaded"),
        (502, "<html><body>gateway down</body></html>", "text/html", "HTTP 502 Bad Gateway"),
        (502, "", "text/plain", "HTTP 502 Bad Gateway"),
    ],
)
def test_refused_request_surfaces_real_reason(
    tmp_path: Path, status: int, body: dict[str, Any] | str, content_type: str, expected: str
):
    def handler(h: BaseHTTPRequestHandler, path: str, req_body: dict[str, Any]) -> None:
        _send_json(h, status, body, content_type=content_type)

    with _LoopbackServer(handler) as srv:
        for plan_mode in (False, True):
            async def run_loop(pm: bool = plan_mode) -> list[dict[str, Any]]:
                return [
                    ev
                    async for ev in run_agent(
                        task="hi",
                        model="m",
                        base_url=srv.url,
                        root=tmp_path,
                        auto_confirm=True,
                        plan_mode=pm,
                    )
                ]

            ev_loop = asyncio.run(run_loop())
            assert ev_loop[-1]["type"] == "error"
            assert expected in ev_loop[-1]["message"]
            assert f"HTTP {status}: HTTP {status}" not in ev_loop[-1]["message"]

            async def run_ia(pm: bool = plan_mode) -> list[dict[str, Any]]:
                agent = InteractiveAgent(
                    model="m",
                    base_url=srv.url,
                    root=tmp_path,
                    auto_confirm=True,
                    plan_mode=pm,
                )
                try:
                    return [ev async for ev in agent.chat("hi")]
                finally:
                    await agent.close()

            ev_ia = asyncio.run(run_ia())
            assert ev_ia[-1]["type"] == "error"
            assert expected in ev_ia[-1]["message"]
            assert f"HTTP {status}: HTTP {status}" not in ev_ia[-1]["message"]

        async def run_work() -> str:
            mgr = WorkManager(tmp_path / "work", srv.url, "tok")
            with pytest.raises(ValueError) as exc_info:
                await mgr._chat("m", [{"role": "user", "content": "hi"}])
            return str(exc_info.value)

        work_err = asyncio.run(run_work())
        assert expected in work_err
        assert f"HTTP {status}: HTTP {status}" not in work_err


def test_ensure_work_reads_dynamic_model_context(tmp_path: Path):
    app = FastAPI()
    cfg = Config(
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
        server=ServerConfig(host="127.0.0.1", port=18080, admin_token="k"),
        models=[
            ModelConfig(
                name="m1",
                path="/tmp/m1.gguf",
                port=18081,
                gpu_pci_slot="0000:03:00.0",
                recipe={"ctx": 32_768, "parallel": 2},
            )
        ],
    )
    app.state.cfg = cfg

    async def run() -> None:
        mgr = await ensure_work(app)
        try:
            assert mgr.context_for_model is not None
            assert mgr.context_for_model("m1") == 16_384
            assert mgr.context_for_model("missing") is None
            # Config reload updates reported context dynamically.
            app.state.cfg = Config(
                paths=cfg.paths,
                server=cfg.server,
                models=[
                    ModelConfig(
                        name="m1",
                        path="/tmp/m1.gguf",
                        port=18081,
                        gpu_pci_slot="0000:03:00.0",
                        recipe={"ctx": 8_192, "parallel": 1},
                    )
                ],
            )
            assert mgr.context_for_model("m1") == 8_192
        finally:
            await mgr.shutdown()

    asyncio.run(run())


def test_cap_tool_output_edge_cases():
    assert cap_tool_output("hello", max_chars=10) == "hello"
    assert cap_tool_output("hello", max_chars=0) == ""
    head_tail = cap_tool_output("A" * 500 + "\n" + "B" * 500, max_chars=250, keep_tail=True)
    assert len(head_tail) <= 250
    assert "omitted from middle" in head_tail
    plain = cap_tool_output("C" * 500, max_chars=200)
    assert len(plain) <= 200
    assert "Truncated:" in plain


def test_model_context_tokens_respects_parallel():
    from arc_llama.agent.context import model_context_tokens

    assert model_context_tokens(None) is None
    for recipe, expected in [
        ({}, None),
        ({"ctx": 0}, None),
        ({"ctx": True}, None),
        ({"ctx": 16_384}, 16_384),
        ({"ctx": 16_384, "parallel": 2}, 8_192),
        ({"ctx": 32_768, "parallel": 4}, 8_192),
        ({"ctx": 16_384, "parallel": 0}, 16_384),
        ({"ctx": 16_384, "parallel": False}, 16_384),
        ({"ctx": 16_384, "parallel": -2}, 16_384),
    ]:
        m = ModelConfig(
            name="m",
            path="/tmp/m.gguf",
            port=18081,
            gpu_pci_slot="0000:03:00.0",
            recipe=recipe,
        )
        assert model_context_tokens(m) == expected


def test_interactive_agent_preserves_first_task_across_turns_and_trims(tmp_path: Path):
    seen_msgs: list[list[dict[str, Any]]] = []
    step = {"turn": 0}

    def handler(h: BaseHTTPRequestHandler, path: str, body: dict[str, Any]) -> None:
        msgs = body.get("messages", [])
        seen_msgs.append(msgs)
        _assert_no_consecutive_users(msgs)
        _assert_tool_pairing(msgs)
        if step["turn"] in (0, 2):
            _send_json(
                h,
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"TURN_{step['turn']} " + ("R" * 10_000),
                            }
                        }
                    ]
                },
            )
        else:
            _send_json(
                h,
                200,
                {"choices": [{"message": {"role": "assistant", "content": "FINAL"}}]},
            )
        step["turn"] += 1

    with _LoopbackServer(handler) as srv:
        async def run() -> None:
            agent = InteractiveAgent(
                model="m",
                base_url=srv.url,
                root=tmp_path,
                auto_confirm=True,
                context_tokens=4096,
            )
            try:
                _ = [e async for e in agent.chat("FIRST_TASK_SENTINEL")]
                _ = [e async for e in agent.chat("SECOND_QUESTION " + ("Q" * 8000))]
            finally:
                await agent.close()

        asyncio.run(run())
        assert "FIRST_TASK_SENTINEL" in seen_msgs[0][1]["content"]
        assert "FIRST_TASK_SENTINEL" in seen_msgs[-1][1]["content"]
        assert "SECOND_QUESTION" in seen_msgs[-1][-1]["content"]


def test_phase4_compacts_large_tool_call_args_and_final_image_followup():
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(5):
        messages.append(
            {
                "role": "assistant",
                "content": "writing " + ("p" * 200),
                "tool_calls": [
                    {
                        "id": f"w-{i}",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": f"f{i}.py", "content": "X" * 14_000}),
                        },
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": f"w-{i}", "content": f"Wrote f{i}.py"})

    budget = prompt_token_budget(16_384)
    trimmed = trim_conversation_for_context(
        messages, context_tokens=16_384, keep_recent_steps=4
    )
    assert estimate_messages_tokens(trimmed) <= budget
    _assert_tool_pairing(trimmed)
    _assert_no_consecutive_users(trimmed)
    for msg in trimmed:
        for tc in msg.get("tool_calls") or []:
            parsed = json.loads(tc["function"]["arguments"])
            assert isinstance(parsed, dict)

    # Final message as an image tool follow-up is stripped if still over budget.
    img_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Read page"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "img-1", "type": "function", "function": {"name": "read_pdf", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "img-1", "content": "rendered"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Image from read_pdf"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        },
    ]
    trimmed_img = trim_conversation_for_context(img_msgs, context_tokens=1024, target_tokens=200)
    assert "image_url" not in json.dumps(trimmed_img)


def test_shorten_tool_content_repeated_trims_keep_true_omitted_counts():
    import re

    from arc_llama.agent.context import _shorten_tool_content

    # Plain text repeated trims accumulate true omitted count and stay <= limit.
    plain_orig = "P" * 15_000
    s1 = _shorten_tool_content(plain_orig, limit=1200)
    assert len(s1) <= 1200
    m1 = int(re.search(r"(\d+) chars omitted", s1).group(1))  # type: ignore[union-attr]
    s2 = _shorten_tool_content(s1, limit=240)
    assert len(s2) <= 240
    m2 = int(re.search(r"(\d+) chars omitted", s2).group(1))  # type: ignore[union-attr]
    assert m2 > m1 and m2 >= 14_700

    # XML <tool_result> repeated trims stay accurate and <= limit (never reset to ~70).
    xml_body = "X" * 1500
    xml_orig = f'<tool_result name="read_file">\n{xml_body}\n</tool_result>'
    x1 = _shorten_tool_content(xml_orig, limit=120)
    assert len(x1) <= 120
    xm1 = int(re.search(r"(\d+) chars omitted", x1).group(1))  # type: ignore[union-attr]
    assert xm1 == len(xml_body) - x1.count("X")
    x2 = _shorten_tool_content(x1, limit=120)
    assert len(x2) <= 120
    xm2 = int(re.search(r"(\d+) chars omitted", x2).group(1))  # type: ignore[union-attr]
    assert xm2 == xm1


def test_format_http_error_edge_cases():
    assert format_http_error(httpx.Response(400, json={"detail": ""})) == "HTTP 400 Bad Request"
    assert format_http_error(httpx.Response(400, json={"detail": "   "})) == "HTTP 400 Bad Request"
    assert format_http_error(httpx.Response(400, json={"detail": []})) == "HTTP 400 Bad Request"
    assert format_http_error(httpx.Response(400, json={"detail": {}})) == "HTTP 400 Bad Request"
    assert (
        format_http_error(httpx.Response(400, json={"error": {"message": "   ", "detail": "real"}}))
        == "HTTP 400: real"
    )


def test_read_file_universal_newlines_and_cr_boundary(tmp_path: Path):
    uni = tmp_path / "uni.txt"
    uni.write_text("alpha\u2028beta\x0cgamma\nNEEDLE here\n", encoding="utf-8")
    hit = search_files("NEEDLE", tmp_path, "uni.txt")
    assert hit.content.startswith("uni.txt:2:")
    sliced = read_file("uni.txt", tmp_path, start_line=2, line_count=1)
    assert sliced.content == "NEEDLE here\n"

    # CR-terminated single line hitting exact boundary keeps partial text rather than dropping it.
    cr = tmp_path / "cr.txt"
    cr.write_bytes(b"A" * 200 + b"\r" + b"B" * 200)
    res = read_file("cr.txt", tmp_path, max_chars=260)
    assert len(res.content) <= 260
    assert "A" in res.content
