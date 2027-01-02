"""Tests for PG28: per-approval IDs and strict waiting checks on /v1/agent/{run_id}/confirm."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from arc_llama.config import Config
from arc_llama.server import create_app


def _make_app() -> Any:
    return create_app(Config(), plugins=[])


def test_sequential_approvals_get_distinct_ids_and_stale_id_cannot_approve_next() -> None:
    app = _make_app()
    emitted_events: list[dict[str, Any]] = []
    outcomes: list[bool] = []

    async def fake_run_agent(**kwargs: Any):
        cb = kwargs["confirm_callback"]
        # Hermes can reuse the same call id for multiple approvals in a run.
        for _ in range(2):
            yield {
                "type": "confirm_required",
                "id": "same-call-id",
                "tool": "bash",
                "arguments": {"command": "echo hi"},
            }
            outcomes.append(await cb("same-call-id", "bash", {"command": "echo hi"}))
        yield {"type": "done"}

    with patch("arc_llama.server.run_agent", side_effect=fake_run_agent):
        with TestClient(app) as client:

            async def run_flow() -> None:
                sse_events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                body_bytes = json.dumps({"model": "test", "task": "two approvals"}).encode()
                body_sent = False
                done_event = asyncio.Event()

                async def receive() -> dict[str, Any]:
                    nonlocal body_sent
                    if not body_sent:
                        body_sent = True
                        return {"type": "http.request", "body": body_bytes, "more_body": False}
                    await done_event.wait()
                    return {"type": "http.disconnect"}

                buf = b""

                async def send(message: dict[str, Any]) -> None:
                    nonlocal buf
                    if message["type"] == "http.response.start":
                        assert message["status"] == 200
                    elif message["type"] == "http.response.body":
                        buf += message.get("body", b"")
                        while b"\n\n" in buf:
                            raw, buf = buf.split(b"\n\n", 1)
                            for line in raw.decode().splitlines():
                                if line.startswith("data: "):
                                    payload = line[6:]
                                    if payload == "[DONE]":
                                        await sse_events.put(None)
                                    else:
                                        await sse_events.put(json.loads(payload))
                        if not message.get("more_body", False):
                            await sse_events.put(None)

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": "/v1/agent",
                    "raw_path": b"/v1/agent",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                    "client": ("127.0.0.1", 12345),
                    "server": ("127.0.0.1", 11437),
                }
                agent_task = asyncio.create_task(app(scope, receive, send))
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                    while True:
                        ev = await asyncio.wait_for(sse_events.get(), timeout=5.0)
                        if ev is None:
                            break
                        if ev.get("type") != "confirm_required":
                            continue
                        emitted_events.append(ev)
                        run_id = ev["run_id"]
                        aid = ev["approval_id"]
                        assert isinstance(aid, str) and aid
                        if len(emitted_events) == 1:
                            # Invalid approval_id values -> 400
                            for bad in ("", "   ", 123, None):
                                r_bad = await ac.post(
                                    f"/v1/agent/{run_id}/confirm",
                                    json={"approved": True, "approval_id": bad},
                                )
                                assert r_bad.status_code == 400, (bad, r_bad.text)
                            # Wrong approval_id -> 404
                            r_wrong = await ac.post(
                                f"/v1/agent/{run_id}/confirm",
                                json={"approved": True, "approval_id": "wrong-id"},
                            )
                            assert r_wrong.status_code == 404
                            # Valid approval_id #1 -> 200
                            r_ok = await ac.post(
                                f"/v1/agent/{run_id}/confirm",
                                json={"approved": False, "approval_id": aid},
                            )
                            assert r_ok.status_code == 200
                            # Duplicate click for #1 -> 404
                            r_dup = await ac.post(
                                f"/v1/agent/{run_id}/confirm",
                                json={"approved": True, "approval_id": aid},
                            )
                            assert r_dup.status_code == 404
                        else:
                            # Late click with #1's id during #2 -> 404 and must NOT unblock #2
                            first_aid = emitted_events[0]["approval_id"]
                            assert aid != first_aid
                            r_stale = await ac.post(
                                f"/v1/agent/{run_id}/confirm",
                                json={"approved": True, "approval_id": first_aid},
                            )
                            assert r_stale.status_code == 404
                            # Approve #2 cleanly with its own id
                            r_ok2 = await ac.post(
                                f"/v1/agent/{run_id}/confirm",
                                json={"approved": True, "approval_id": aid},
                            )
                            assert r_ok2.status_code == 200
                done_event.set()
                await asyncio.wait_for(agent_task, timeout=5.0)

            assert client.portal is not None
            client.portal.call(run_flow)

    assert len(emitted_events) == 2
    assert emitted_events[0]["approval_id"] != emitted_events[1]["approval_id"]
    assert outcomes == [False, True]
    assert not app.state.pending_confirmations


def test_legacy_confirm_without_id_and_inactive_states() -> None:
    app = _make_app()
    with TestClient(app) as client:
        # Not waiting yet -> 404 even without approval_id.
        ev = asyncio.Event()
        state: dict[str, Any] = {"approved": False, "approval_id": "a1", "waiting": False}
        app.state.pending_confirmations["run-legacy"] = (ev, state)
        r_idle = client.post("/v1/agent/run-legacy/confirm", json={"approved": True})
        assert r_idle.status_code == 404
        assert not ev.is_set()

        # Waiting without approval_id works for legacy callers and closes the slot.
        state["waiting"] = True
        r_ok = client.post("/v1/agent/run-legacy/confirm", json={"approved": True})
        assert r_ok.status_code == 200
        assert ev.is_set()
        assert state["approved"] is True
        assert state["waiting"] is False
        assert state["approval_id"] is None

        # Second legacy confirm after slot closed -> 404.
        r_second = client.post("/v1/agent/run-legacy/confirm", json={"approved": False})
        assert r_second.status_code == 404

        # Ended run -> 404.
        app.state.pending_confirmations.pop("run-legacy", None)
        assert (
            client.post(
                "/v1/agent/run-legacy/confirm",
                json={"approved": True, "approval_id": "a1"},
            ).status_code
            == 404
        )


def test_confirm_callback_cancellation_clears_waiting_state() -> None:
    app = _make_app()
    cancelled = False

    async def fake_run_agent(**kwargs: Any):
        nonlocal cancelled
        cb = kwargs["confirm_callback"]
        yield {"type": "confirm_required", "id": "c1", "tool": "bash", "arguments": {}}
        task = asyncio.create_task(cb("c1", "bash", {}))
        await asyncio.sleep(0.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
        # Right after cancellation, waiting must already be cleared before the run finishes.
        _, state = next(iter(app.state.pending_confirmations.values()))
        assert state["waiting"] is False
        assert state["approval_id"] is None
        yield {"type": "done"}

    with patch("arc_llama.server.run_agent", side_effect=fake_run_agent):
        with TestClient(app) as client:
            r = client.post("/v1/agent", json={"model": "test", "task": "cancel wait"})
            assert r.status_code == 200
    assert cancelled is True
    assert not app.state.pending_confirmations
