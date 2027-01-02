"""An app shows the reason only when an error has the shape its API promises."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from test_client_disconnect import CHAT, http_answer, running

import arc_llama
from arc_llama.api_keys import ApiKeyStore
from arc_llama.failures import StartupFailureError

PATHS = {"openai": "/v1/chat/completions", "claude": "/v1/messages", "ollama": "/api/chat"}
KINDS = {400: "invalid_request_error", 401: "authentication_error", 404: "not_found_error"}


def message(style: str, response: httpx.Response) -> str:
    """The error text, after checking that everything around it is what this style promises."""
    body = response.json()
    if style == "ollama":
        assert isinstance(body["error"], str)
        return body["error"]
    error = body["error"]
    if style == "claude":
        assert body == {"type": "error", "error": {
            "type": KINDS.get(response.status_code, "api_error"), "message": error["message"]}}
    else:
        assert error["type"] == ("server_error" if response.status_code >= 500 else "invalid_request_error")
        assert "code" in error
    return error["message"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("style", PATHS)
@pytest.mark.parametrize(("case", "status", "text"), [
    ("unknown model", 404, "Unknown model: 'nope'"),
    ("bad json", 400, "Invalid JSON"),
    ("too big", 507, "It doesn't fit."),
    ("load failed", 503, "llama-server exited"),
    ("engine refused", 400, "Prompt too long."),
    ("engine died", 502, "The model backend disconnected"),
    ("no key", 401, "An API key is required"),
])
async def test_every_error_says_what_happened(monkeypatch, tmp_path, style, stream, case, status, text):
    async with running(monkeypatch) as run:
        body = {**CHAT, "stream": stream, "model": "nope" if case == "unknown model" else "qwen"}
        if style == "claude":
            body["max_tokens"] = 10
        failure = {
            "too big": StartupFailureError("out_of_memory", "It doesn't fit.", "Pick a smaller one."),
            "load failed": RuntimeError("llama-server exited"),
        }.get(case)
        if failure is not None:
            async def load(query, *, acquire=False):
                raise failure

            run.router.ensure_active = load
        run.engine.answer = (
            http_answer(b'{"error": {"message": "Prompt too long.", "type": "invalid_request_error", "code": 400}}',
                        "400 Bad Request")
            if case == "engine refused" else b"\r\n"
        )
        client = run.client
        if case == "no key":
            run.app.state.api_keys = ApiKeyStore.for_state_dir(tmp_path)
            run.app.state.api_keys.create("phone")
            client = httpx.AsyncClient(
                transport=httpx.ASGITransport(run.app, client=("192.168.1.20", 1234)), base_url="http://test")
        content = b"{nope" if case == "bad json" else json.dumps(body)
        response = await client.post(PATHS[style], content=content)
        assert response.status_code == status
        assert message(style, response).startswith(text)
        if client is not run.client:
            await client.aclose()


async def test_chat_keeps_what_it_builds_its_retry_card_from(monkeypatch):
    async with running(monkeypatch) as run:
        plain = (await run.client.post(PATHS["openai"], json={**CHAT, "model": "nope"})).json()
        assert plain["detail"] == plain["error"]["message"]
        assert (plain["error"]["category"], plain["error"]["code"]) == ("http_error", "model_not_found")
        failed = StartupFailureError("out_of_memory", "Too big.", "Pick a smaller one.").to_dict()["error"]
        assert failed["category"] == failed["code"] == "out_of_memory"
        assert failed["action"] and failed["diagnostics_id"]


async def test_other_pages_and_unknown_paths(monkeypatch):
    async with running(monkeypatch) as run:
        assert (await run.client.get("/admin/nope")).json() == {"detail": "Not Found"}
        unknown = await run.client.post("/v1/does-not-exist", json={})
        assert unknown.status_code in (404, 405)
        assert message("openai", unknown) == unknown.json()["detail"]
        assert message("claude", await run.client.get(PATHS["claude"]))


@pytest.mark.parametrize("style", PATHS)
async def test_a_failed_start_is_told_too(monkeypatch, style):
    async with running(monkeypatch) as run:
        run.app.state.ready.clear()
        run.app.state.startup_error = "port 11437 is in use"
        response = await run.client.post(PATHS[style], json=CHAT)
        run.app.state.ready.set()
        assert response.status_code == 503
        assert message(style, response) == "Arc Llama couldn't start: port 11437 is in use"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_chat_offers_retry_for_an_error_inside_the_stream():
    script = Path(arc_llama.__file__).parent / "static" / "chat" / "streaming.js"
    check = """
      globalThis.window = {}; require(process.argv[1]);
      for (const extra of [{category: "out_of_memory"}, {}]) {
        const stream = window.ArcChat.createCompletionStream(() => {});
        try { stream.push(new TextEncoder().encode(`: still working\\n\\ndata: ${JSON.stringify({error: {message: "Too big.", ...extra}})}\\n\\n`)); }
        catch (e) { console.log(e.message, e.structured?.category); }
      }"""
    done = subprocess.run(["node", "-e", check, str(script)], capture_output=True, text=True, check=True, timeout=30)
    assert done.stdout.split("\n")[:2] == ["Too big. out_of_memory", "Too big. undefined"]
