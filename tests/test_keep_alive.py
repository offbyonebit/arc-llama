"""Coding tools hang up on a long silence, so something is sent while a model loads or reads."""

from __future__ import annotations

import asyncio
import gzip
import json

import pytest
from test_client_disconnect import CHAT, http_answer, running, settled

from arc_llama import keep_alive
from arc_llama.failures import StartupFailureError
from arc_llama.keep_alive import with_keep_alive

QUIET = 0.05
STREAM = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
OPENAI = ("/v1/chat/completions", {**CHAT, "stream": True})
CLAUDE = ("/v1/messages", {**CHAT, "stream": True, "max_tokens": 10})
OLLAMA = ("/api/chat", {**CHAT, "stream": True})
MARK = {OPENAI[0]: keep_alive.COMMENT.decode(), CLAUDE[0]: "event: ping\n"}
both = pytest.mark.parametrize(("path", "body"), [OPENAI, CLAUDE])
every = pytest.mark.parametrize(("path", "body"), [OPENAI, CLAUDE, OLLAMA])


def sse(*events) -> bytes:
    return b"".join(b"data: " + (e if isinstance(e, bytes) else json.dumps(e).encode()) + b"\n\n" for e in events)


HELLO = sse({"choices": [{"delta": {"content": "Hello"}}]})
END = sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}, b"[DONE]")


@pytest.fixture(autouse=True)
def short(monkeypatch):
    monkeypatch.setattr(keep_alive, "KEEP_ALIVE_SECONDS", QUIET)


def slow_load(router, seconds, error=None):
    original = router.ensure_active

    async def load(query, *, acquire=False):
        await asyncio.sleep(seconds)
        if error is not None:
            raise error
        return await original(query, acquire=acquire)

    router.ensure_active = load


@both
async def test_a_slow_load_keeps_the_app_waiting_and_finishes(monkeypatch, path, body):
    release = asyncio.Event()
    async with running(monkeypatch) as run:
        original = run.router.ensure_active

        async def load(query, *, acquire=False):
            await asyncio.wait_for(release.wait(), timeout=5.0)
            return await original(query, acquire=acquire)

        run.router.ensure_active = load
        run.engine.answer = [STREAM, HELLO, END]
        chunks: list[str] = []
        async with run.client.stream("POST", path, json=body) as response:
            assert response.status_code == 200
            assert not run.engine.asked.is_set(), "the headers came during the load"
            async for chunk in response.aiter_text():
                chunks.append(chunk)
                if not release.is_set() and "".join(chunks).count(MARK[path]) >= 3:
                    assert not run.engine.asked.is_set(), "the headers came during the load"
                    release.set()
            text = "".join(chunks)
        assert release.is_set()
        assert 3 <= text.count(MARK[path]) <= 7
        assert text.index(MARK[path]) < text.index("Hello")
        assert ("message_stop" if path == CLAUDE[0] else "[DONE]") in text
        await settled(run.app)


@both
@pytest.mark.parametrize("headers_first", [True, False])
async def test_a_long_prompt_keeps_the_app_waiting(monkeypatch, path, body, headers_first):
    async with running(monkeypatch) as run:
        quiet = QUIET * 5
        run.engine.answer = [STREAM, quiet, HELLO, END] if headers_first else [quiet, STREAM, HELLO, END]
        text = (await run.client.post(path, json=body)).text
        assert 3 <= text.count(MARK[path]) <= 6
        assert "Hello" in text
        await settled(run.app)


async def test_the_engines_own_comment_reaches_claude_apps(monkeypatch):
    monkeypatch.setattr(keep_alive, "KEEP_ALIVE_SECONDS", 60)
    async with running(monkeypatch) as run:
        run.engine.answer = [STREAM, b":\n\n", HELLO, END]
        assert (await run.client.post(CLAUDE[0], json=CLAUDE[1])).text.count(MARK[CLAUDE[0]]) == 1


async def test_a_tool_call_that_is_held_back_keeps_a_claude_app_waiting(monkeypatch):
    call = {"index": 0, "id": "a", "function": {"name": "write", "arguments": '{"text": "'}}
    more = sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}}]})
    last = {"index": 0, "function": {"arguments": '"}'}}
    async with running(monkeypatch) as run:
        run.engine.answer = [STREAM, sse({"choices": [{"delta": {"tool_calls": [call]}}]})]
        run.engine.answer += [more, QUIET / 2] * 10
        run.engine.answer += [sse({"choices": [{"delta": {"tool_calls": [last]}, "finish_reason": "tool_calls"}]}, b"[DONE]")]
        text = (await run.client.post(CLAUDE[0], json=CLAUDE[1])).text
        assert text.count(MARK[CLAUDE[0]]) >= 2
        assert "tool_use" in text and "message_stop" in text


async def test_ollama_apps_get_only_json_lines_and_the_real_status(monkeypatch):
    path, body = OLLAMA
    async with running(monkeypatch) as run:
        run.engine.answer = [QUIET * 3, STREAM, QUIET * 3, HELLO, QUIET * 3, END]
        lines = (await run.client.post(path, json=body)).text.splitlines()
        assert [json.loads(line)["done"] for line in lines] == [False, True]
        slow_load(run.router, QUIET * 3, StartupFailureError("out_of_memory", "Too big.", "Pick a smaller one."))
        response = await run.client.post(path, json=body)
        assert (response.status_code, response.json()) == (507, {"error": "Too big."})


@every
async def test_an_early_failure_keeps_its_status(monkeypatch, path, body):
    monkeypatch.setattr(keep_alive, "KEEP_ALIVE_SECONDS", 5)
    async with running(monkeypatch) as run:
        assert (await run.client.post(path, json={**body, "model": "nope"})).status_code == 404
        run.engine.answer = http_answer(b'{"error": {"message": "Prompt too long."}}', "400 Bad Request")
        response = await run.client.post(path, json=body)
        assert response.status_code == 400
        assert "Prompt too long." in response.text
        await settled(run.app)


@pytest.mark.parametrize("stream", [True, False])
@every
@pytest.mark.parametrize(("sent", "kind", "expected"), [
    (sse({"error": {"message": "Slow down."}}), "text/event-stream", "Slow down."),
    (b"Slow down.", "text/plain", "Slow down."),
    (b'{"detail": "Slow down."}', "application/json", "Slow down."),
    (b'{"error": "Slow down."}', "application/json", "Slow down."),
    (gzip.compress(b'{"error": "Slow down."}'), "application/json", "error 429"),
    (b"", "application/json", "error 429"),
    (b"x" * 2_000_000, "text/plain", "xxx"),
])
async def test_an_engine_error_in_any_form_gives_its_status_and_reason(monkeypatch, path, body, sent, kind, expected, stream):
    monkeypatch.setattr(keep_alive, "KEEP_ALIVE_SECONDS", 5)  # an early error, also on a slow machine
    async with running(monkeypatch) as run:
        run.engine.answer = http_answer(sent, "429 Slow Down", kind)
        response = await run.client.post(path, json={**body, "stream": stream})
        assert response.status_code == 429
        error = response.json()["error"]
        assert expected in (error if isinstance(error, str) else error["message"])
        await settled(run.app)


@both
@pytest.mark.parametrize("failure", ["load", "bug", "engine", "not json", "hang up"])
async def test_a_late_failure_is_told_inside_the_stream(monkeypatch, path, body, failure):
    async with running(monkeypatch) as run:
        run.engine.answer = [QUIET * 3, {
            "load": b"",
            "bug": b"",
            "engine": http_answer(b'{"error":\n {"message": "Prompt too long."}}', "400 Bad Request"),
            "not json": http_answer(b"Prompt too long.", "500 Oops", "text/plain"),
            "hang up": b"\r\n",
        }[failure]]
        if failure in ("load", "bug"):
            too_big = StartupFailureError("out_of_memory", "Too big.", "Pick a smaller one.")
            slow_load(run.router, QUIET * 3, too_big if failure == "load" else PermissionError("secret path"))
        response = await run.client.post(path, json=body)
        assert response.status_code == 200
        error = json.loads(response.text.rstrip().splitlines()[-1].removeprefix("data: "))["error"]
        expected = {
            "load": "Too big.", "bug": "Something went wrong", "hang up": "The model backend disconnected",
        }.get(failure, "Prompt too long.")
        assert error["message"].startswith(expected)
        await settled(run.app)


@both
async def test_leaving_while_waiting_still_frees_the_engine(monkeypatch, path, body):
    async with running(monkeypatch) as run:
        async with run.client.stream("POST", path, json=body) as response:
            async for _ in response.aiter_lines():
                break  # a sign of life came, and the app leaves
        await asyncio.wait_for(run.engine.gone.wait(), 1)
        await settled(run.app)


async def test_leaving_during_a_blocked_ping_closes_everything():
    """The app stops reading, so a ping is stuck on its way out when it leaves."""
    from starlette.background import BackgroundTask
    from starlette.responses import StreamingResponse

    from arc_llama.messages_api import _stream_response

    closed, stuck = [], asyncio.Event()

    async def engine():
        try:
            yield HELLO
            await asyncio.Event().wait()
        finally:
            closed.append("engine")

    async def send(message):
        if b"ping" in message.get("body", b""):
            stuck.set()
            await asyncio.Event().wait()

    async def receive():
        await stuck.wait()
        await asyncio.sleep(QUIET * 2)
        return {"type": "http.disconnect"}

    inner = StreamingResponse(engine(), background=BackgroundTask(lambda: closed.append("request")))
    await _stream_response(inner, "local")({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
    assert closed == ["engine", "request"]


async def test_nothing_is_put_in_the_middle_of_an_event():
    async def source():
        yield b'data: {"a'
        await asyncio.sleep(QUIET * 3)
        yield b'": 1}\n'
        await asyncio.sleep(QUIET * 3)
        yield b"\n"
        await asyncio.sleep(QUIET * 2)

    text = b"".join([part async for part in with_keep_alive(source())])
    assert text.startswith(b'data: {"a": 1}\n\n: ')


async def test_closing_it_closes_what_it_passes_on():
    closed = []

    async def source():
        try:
            yield b"data: 1\n\n"
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    stream = with_keep_alive(source())
    assert [await anext(stream), await anext(stream)] == [b"data: 1\n\n", keep_alive.COMMENT]
    await stream.aclose()
    assert closed == [True]
