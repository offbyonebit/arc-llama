"""POST /v1/agent with an external harness: gating, auth and event streaming."""
from __future__ import annotations

import json
import os
import sys

import pytest
from fastapi.testclient import TestClient
from helpers import ConfigRouter as FakeRouter

import arc_llama.server as server_mod
from arc_llama.config import Config, ServerConfig
from arc_llama.server import create_app


class FakeUpstreamManager:
    def __init__(self, upstreams=None):
        pass

    async def models(self):
        return []

    def find_model(self, model_id):
        return None

    def upstreams_status(self):
        return []


def _app(tmp_path, monkeypatch, token=""):
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config(server=ServerConfig(admin_token=token))
    cfg.paths.state_dir = str(tmp_path / "state")
    return create_app(cfg)


def _events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


BODY = {"model": "qwen", "task": "list files", "harness": "opencode"}


@pytest.fixture(autouse=True)
def _no_flag(monkeypatch):
    monkeypatch.delenv("ARC_LLAMA_EXPERIMENTAL_AGENT", raising=False)


def test_unknown_harness_is_rejected(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json={**BODY, "harness": "nope"})
        assert r.status_code == 400 and "harness" in r.json()["detail"]


def test_external_harness_requires_experimental_flag(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json=BODY)
        assert r.status_code == 403 and "ARC_LLAMA_EXPERIMENTAL_AGENT" in r.json()["detail"]


def test_external_harness_requires_admin_when_token_set(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        assert client.post("/v1/agent", json=BODY).status_code == 401
        assert client.post("/v1/agent", json=BODY, headers={"Authorization": "Bearer wrong"}).status_code == 403


def test_opencode_run_streams_events_and_passes_options(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        yield {"type": "status", "message": "Working…"}
        yield {"type": "tool_call", "id": "c1", "name": "bash", "arguments": {"command": "ls"}}
        yield {"type": "tool_result", "id": "c1", "name": "bash", "content": "a.txt\n", "error": False}
        yield {"type": "assistant", "content": "There is one file."}
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app = _app(tmp_path, monkeypatch, token="secret")
    with TestClient(app) as client:
        r = client.post("/v1/agent", json={**BODY, "local_only": True, "root": str(tmp_path)},
                        headers={"Authorization": "Bearer secret"})
        assert r.status_code == 200
        events = _events(r)
        assert [e["type"] for e in events] == ["run", "status", "tool_call", "tool_result", "assistant", "done"]
        assert events[0]["run_id"]
        assert seen["model"] == "qwen" and seen["local_only"] is True and seen["auto_confirm"] is False
        assert seen["root"] == tmp_path.resolve() and callable(seen["confirm_callback"])
        # the run is saved as a chat transcript like any other agent run
        chats = client.get("/v1/chats", headers={"Authorization": "Bearer secret"}).json()["data"]
        assert len(chats) == 1


def test_builtin_harness_is_unaffected_by_flag(tmp_path, monkeypatch):
    # No flag set: default behaviour must be untouched (validation only; run_agent is covered elsewhere).
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json={"model": "qwen", "task": "x", "harness": "builtin", "max_turns": 0})
        assert r.status_code == 400 and "max_turns" in r.json()["detail"]


@pytest.mark.parametrize("resident,expected", [(False, 16384), (True, 32768)])
def test_opencode_context_comes_from_model_launch(tmp_path, monkeypatch, resident, expected):
    from types import SimpleNamespace

    from arc_llama.config import ModelConfig

    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app = _app(tmp_path, monkeypatch)
    app.state.cfg.models.append(ModelConfig("qwen", "m.gguf", 9000, "", aliases=["alias"],
                                           recipe={"ctx": 8192, "extra_flags": ["-c", "16384"]}))
    with TestClient(app) as client:
        if resident:
            app.state.router._servers["qwen"] = SimpleNamespace(plan=SimpleNamespace(argv=["server", "-c", "32768"]))
        response = client.post("/v1/agent", json={**BODY, "model": "alias", "root": str(tmp_path)})
        assert response.status_code == 200
        assert seen["context_tokens"] == expected
        if resident:
            app.state.router._servers.clear()


def test_agent_info_reports_flag_and_harnesses(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        info = client.get("/v1/agent/info").json()
        assert info["experimental"] is False and info["root"]
        assert info["auto_approve"] is True            # the UI only offers auto-approve when this is present
        ids = {h["id"]: h for h in info["harnesses"]}
        assert ids["builtin"]["available"] is True and "opencode" in ids
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        assert client.get("/v1/agent/info").json()["experimental"] is True


def _fake_exe(folder, name="opencode"):
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / (name + (".cmd" if sys.platform == "win32" else ""))
    exe.write_text("@echo off\n" if sys.platform == "win32" else "#!/bin/sh\n")
    exe.chmod(0o755)
    return exe


def _opencode_card(tmp_path, monkeypatch, configured):
    app = _app(tmp_path, monkeypatch)
    app.state.cfg.agent.opencode_bin = configured
    with TestClient(app) as client:
        return {h["id"]: h for h in client.get("/v1/agent/info").json()["harnesses"]}["opencode"]


def test_agent_info_does_not_show_a_removed_configured_opencode(tmp_path, monkeypatch):
    monkeypatch.delenv("ARC_LLAMA_OPENCODE_BIN", raising=False)
    on_path = _fake_exe(tmp_path / "bin")
    configured = _fake_exe(tmp_path / "custom")
    monkeypatch.setenv("PATH", str(on_path.parent))
    card = _opencode_card(tmp_path, monkeypatch, str(configured))
    assert card["source"] == "config" and card["path"] == str(configured) and card["configured_missing"] is None

    configured.unlink()
    card = _opencode_card(tmp_path, monkeypatch, str(configured))
    # The PATH copy is what Work will run, so it is labelled as such and the stale path is flagged.
    # Windows' which() can return the PATHEXT spelling (opencode.CMD).
    assert card["source"] == "path" and os.path.normcase(card["path"]) == os.path.normcase(str(on_path))
    assert card["configured_missing"] == str(configured)

    on_path.unlink()
    card = _opencode_card(tmp_path, monkeypatch, str(configured))
    assert card["available"] is False and card["source"] == "missing" and card["path"] is None
    assert card["configured_missing"] == str(configured)


def test_agent_info_requires_admin_token(tmp_path, monkeypatch):
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        assert client.get("/v1/agent/info").status_code == 401
        assert client.get("/v1/agent/info", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_tracked_run_reports_changes_then_can_be_reviewed_and_undone(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "keep.txt").write_text("original\n")

    async def fake_run(**kwargs):
        (project / "hello.txt").write_text("arc-llama work mode\n")
        (project / "keep.txt").write_text("edited by agent\n")
        yield {"type": "assistant", "content": "done"}
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    body = {**BODY, "root": str(project), "track_changes": True}
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        events = _events(client.post("/v1/agent", json=body))
        changes = next(e for e in events if e["type"] == "changes")
        assert {f["path"]: f["status"] for f in changes["files"]} == {"hello.txt": "added", "keep.txt": "modified"}
        assert changes["undoable"] is True and changes["run_id"]
        run_id = changes["run_id"]

        review = client.get(f"/v1/agent/{run_id}/changes/keep.txt").json()
        assert "-original" in review["diff"] and "+edited by agent" in review["diff"]
        assert client.get(f"/v1/agent/{run_id}/changes/nope.txt").status_code == 404

        undone = client.post(f"/v1/agent/{run_id}/undo").json()
        assert {r["path"] for r in undone["restored"]} == {"hello.txt", "keep.txt"} and undone["skipped"] == []
        assert not (project / "hello.txt").exists()
        assert (project / "keep.txt").read_text() == "original\n"
        assert client.post(f"/v1/agent/{run_id}/undo").status_code == 404      # already undone
        status = client.get(f"/v1/agent/{run_id}/changes")
        assert status.status_code == 200
        info = status.json()
        assert info["run_id"] == run_id
        assert info["undoable"] is False
        assert info["undone"] is True
        assert {r["path"] for r in info["restored"]} == {"hello.txt", "keep.txt"}
        assert info["skipped"] == []


def test_untracked_run_emits_no_changes_event(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")

    async def fake_run(**kwargs):
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        events = _events(client.post("/v1/agent", json={**BODY, "root": str(tmp_path)}))
        assert [e["type"] for e in events] == ["run", "done"]
        assert events[0]["run_id"]


def _parse_sse_events(raw: bytes) -> list[dict]:
    out = []
    for block in raw.decode("utf-8").split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                out.append(json.loads(line[5:].strip()))
    return out


async def test_stopped_run_keeps_changes_and_undo_after_closing_runner(tmp_path, monkeypatch):
    import asyncio

    import anyio
    import httpx

    from arc_llama.agent.changes import ChangeTracker

    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "keep.txt").write_text("original\n")

    order: list[str] = []
    orig_finish = ChangeTracker.finish

    def tracked_finish(self):
        result = orig_finish(self)
        order.append("tracker_finished")
        return result

    monkeypatch.setattr(ChangeTracker, "finish", tracked_finish)

    async def fake_run(**kwargs):
        (project / "hello.txt").write_text("arc-llama work mode\n")
        (project / "keep.txt").write_text("edited before stop\n")
        try:
            yield {"type": "tool_result", "id": "t1", "name": "write_file", "content": "ok", "error": False}
            await asyncio.Event().wait()
        finally:
            with anyio.CancelScope(shield=True):
                await asyncio.sleep(0.05)
                order.append("runner_closed")

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app = _app(tmp_path, monkeypatch)
    body = json.dumps({**BODY, "root": str(project), "track_changes": True}).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/agent",
        "raw_path": b"/v1/agent",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "app": app,
    }
    sent_body = False
    saw_tool_result = asyncio.Event()
    run_id_holder: list[str] = []
    pending_changes_get: list[asyncio.Task[httpx.Response]] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await saw_tool_result.wait()
        return {"type": "http.disconnect"}

    async with app.router.lifespan_context(app):
        await app.state.ready.wait()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as inner:

            async def send(message):
                if message["type"] == "http.response.body":
                    for ev in _parse_sse_events(message.get("body", b"")):
                        if ev.get("type") == "run":
                            run_id_holder.append(ev["run_id"])
                        elif ev.get("type") == "tool_result":
                            saw_tool_result.set()
                            pending_changes_get.append(
                                asyncio.create_task(
                                    inner.get(f"/v1/agent/{run_id_holder[0]}/changes")
                                )
                            )

            await app(scope, receive, send)
            assert run_id_holder
            run_id = run_id_holder[0]
            assert order == ["runner_closed", "tracker_finished"]
            assert app.state.active_harness_runs["opencode"] == 0
            assert not app.state.work_finishing

            changes_resp = await pending_changes_get[0]
            assert changes_resp.status_code == 200
            summary = changes_resp.json()
            assert summary["run_id"] == run_id
            assert summary["undoable"] is True
            assert {f["path"]: f["status"] for f in summary["files"]} == {
                "hello.txt": "added",
                "keep.txt": "modified",
            }

            diff_resp = await inner.get(f"/v1/agent/{run_id}/changes/keep.txt")
            assert diff_resp.status_code == 200
            assert "-original" in diff_resp.json()["diff"]
            assert "+edited before stop" in diff_resp.json()["diff"]

            undo_resp = await inner.post(f"/v1/agent/{run_id}/undo")
            assert undo_resp.status_code == 200
            assert {r["path"] for r in undo_resp.json()["restored"]} == {"hello.txt", "keep.txt"}
            assert not (project / "hello.txt").exists()
            assert (project / "keep.txt").read_text() == "original\n"
            assert (await inner.post(f"/v1/agent/{run_id}/undo")).status_code == 404
            after = await inner.get(f"/v1/agent/{run_id}/changes")
            assert after.status_code == 200
            after_data = after.json()
            assert after_data["undoable"] is False and after_data["undone"] is True
            assert {r["path"] for r in after_data["restored"]} == {"hello.txt", "keep.txt"}
            assert after_data["skipped"] == []


async def test_dropped_connection_keeps_changes_and_undo(tmp_path, monkeypatch):
    import asyncio

    import httpx

    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "keep.txt").write_text("original\n")
    closed = False

    async def fake_run(**kwargs):
        nonlocal closed
        (project / "hello.txt").write_text("arc-llama work mode\n")
        (project / "keep.txt").write_text("edited before drop\n")
        try:
            yield {"type": "tool_result", "id": "t1", "name": "write_file", "content": "ok", "error": False}
            yield {"type": "assistant_delta", "content": "after drop"}
            await asyncio.Event().wait()
        finally:
            closed = True

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app = _app(tmp_path, monkeypatch)
    body = json.dumps({**BODY, "root": str(project), "track_changes": True}).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/agent",
        "raw_path": b"/v1/agent",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "app": app,
    }
    sent_body = False
    run_id_holder: list[str] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == "http.response.body":
            for ev in _parse_sse_events(message.get("body", b"")):
                if ev.get("type") == "run":
                    run_id_holder.append(ev["run_id"])
                elif ev.get("type") == "assistant_delta":
                    raise ConnectionResetError("connection lost")

    async with app.router.lifespan_context(app):
        await app.state.ready.wait()
        with pytest.raises(ConnectionResetError):
            await app(scope, receive, send)
        assert closed is True
        assert run_id_holder
        run_id = run_id_holder[0]
        assert app.state.active_harness_runs["opencode"] == 0
        assert not app.state.work_finishing

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as inner:
            changes_resp = await inner.get(f"/v1/agent/{run_id}/changes")
            assert changes_resp.status_code == 200
            summary = changes_resp.json()
            assert summary["undoable"] is True
            assert {f["path"]: f["status"] for f in summary["files"]} == {
                "hello.txt": "added",
                "keep.txt": "modified",
            }
            undo_resp = await inner.post(f"/v1/agent/{run_id}/undo")
            assert undo_resp.status_code == 200
            assert not (project / "hello.txt").exists()
            assert (project / "keep.txt").read_text() == "original\n"


def test_agent_changes_route_auth_and_empty_run(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")

    async def fake_run(**kwargs):
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        auth = {"Authorization": "Bearer secret"}
        assert client.get("/v1/agent/missing/changes").status_code == 401
        assert client.get("/v1/agent/missing/changes", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert client.get("/v1/agent/missing/changes", headers=auth).status_code == 404
        events = _events(
            client.post("/v1/agent", json={**BODY, "root": str(tmp_path), "track_changes": True}, headers=auth)
        )
        run_id = events[0]["run_id"]
        assert events[0]["type"] == "run" and run_id
        assert client.get(f"/v1/agent/{run_id}/changes", headers=auth).status_code == 404


async def test_disconnect_during_tracker_begin_waits_before_discard(tmp_path, monkeypatch):
    import asyncio
    import threading

    from arc_llama.agent.changes import ChangeTracker

    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "keep.txt").write_text("original\n")

    begin_started = threading.Event()
    begin_order: list[str] = []
    orig_begin = ChangeTracker.begin
    orig_discard = ChangeTracker.discard

    def slow_begin(self):
        import time

        begin_started.set()
        time.sleep(0.08)
        orig_begin(self)
        begin_order.append("begin_done")

    def tracked_discard(self):
        begin_order.append("discard")
        orig_discard(self)

    monkeypatch.setattr(ChangeTracker, "begin", slow_begin)
    monkeypatch.setattr(ChangeTracker, "discard", tracked_discard)

    async def fake_run(**kwargs):
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app = _app(tmp_path, monkeypatch)
    body = json.dumps({**BODY, "root": str(project), "track_changes": True}).encode("utf-8")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/agent",
        "raw_path": b"/v1/agent",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "app": app,
    }
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        while not begin_started.is_set():
            await asyncio.sleep(0.005)
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    async with app.router.lifespan_context(app):
        await app.state.ready.wait()
        await app(scope, receive, send)
        assert begin_order == ["begin_done", "discard"]
        assert not app.state.work_finishing
        assert not app.state.work_runs


def test_missing_project_folder_is_a_clear_400_before_anything_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json={**BODY, "root": str(tmp_path / "nope"), "track_changes": True})
        assert r.status_code == 400 and "Project folder not found" in r.json()["detail"]
        assert client.get("/v1/agent/info").json()["home"]


def test_missing_folder_suggests_the_closest_existing_one_and_relative_means_home(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    home = tmp_path / "home"
    (home / "projects").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json={**BODY, "root": str(home / "projects" / "typo" / "deeper"), "track_changes": True})
        assert r.status_code == 400
        assert r.json()["closest"] == str(home / "projects") and "typo" in r.json()["detail"]
        # a relative path is read as "inside the home folder", not relative to the server process
        r = client.post("/v1/agent", json={**BODY, "root": "projects/nope", "track_changes": True})
        assert r.status_code == 400 and r.json()["detail"].endswith(str(home / "projects" / "nope"))


def test_earlier_turns_reach_the_agent_but_the_saved_transcript_stays_clean(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        yield {"type": "assistant", "content": "done"}
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    history = [{"role": "user", "content": "write calc.py"}, {"role": "assistant", "content": "Created calc.py"}]
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        r = client.post("/v1/agent", json={**BODY, "task": "now add tests", "root": str(tmp_path), "history": history})
        assert r.status_code == 200
        assert "write calc.py" in seen["task"] and "Created calc.py" in seen["task"]
        assert f"The project folder is {tmp_path.resolve()}" in seen["task"]     # the agent is told where it works
        assert seen["task"].rstrip().endswith("now add tests")
        chat_id = client.get("/v1/chats").json()["data"][0]["id"]
        saved = client.get(f"/v1/chats/{chat_id}").json()
        assert saved["messages"][0]["content"] == "now add tests"          # the user's own words, not the composed prompt


def test_bad_history_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        for bad in ("nope", [{"role": "system", "content": "x"}], [{"role": "user", "content": 3}], [1]):
            r = client.post("/v1/agent", json={**BODY, "root": str(tmp_path), "history": bad})
            assert r.status_code == 400 and "history" in r.json()["detail"]


def test_compose_prompt_keeps_the_newest_turns_when_it_has_to_trim():
    from arc_llama.agent.harness import compose_prompt

    assert compose_prompt("hi", []) == "hi"
    long = [{"role": "user", "content": f"turn {i} " + "x" * 2900} for i in range(10)]
    out = compose_prompt("final question", long)
    assert "turn 9 " in out and "turn 0 " not in out                      # oldest dropped first
    assert out.rstrip().endswith("final question")


def test_slash_command_is_passed_to_the_harness_and_validated(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        ok = client.post("/v1/agent", json={**BODY, "root": str(tmp_path), "command": "review", "arguments": "main"})
        assert ok.status_code == 200 and seen["command"] == "review" and seen["arguments"] == "main"
        assert client.post("/v1/agent", json={**BODY, "root": str(tmp_path), "command": "../etc"}).status_code == 400
        assert client.post("/v1/agent", json={**BODY, "root": str(tmp_path), "command": "x", "arguments": 3}).status_code == 400
        builtin = client.post("/v1/agent", json={"model": "qwen", "task": "x", "harness": "builtin", "command": "review"})
        assert builtin.status_code == 400


def test_agent_commands_lists_the_harness_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    calls = []

    async def fake_list(folder, model, **_kw):
        calls.append(str(folder))
        return [{"name": "review", "description": "d", "source": "command", "takes_arguments": True}]

    monkeypatch.setattr(server_mod, "list_commands", fake_list)
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        auth = {"Authorization": "Bearer secret"}
        assert client.get("/v1/agent/commands").status_code == 401
        r = client.get("/v1/agent/commands", params={"root": str(tmp_path)}, headers=auth)
        assert r.status_code == 200 and r.json()["commands"][0]["name"] == "review" and calls == [str(tmp_path.resolve())]
        assert client.get("/v1/agent/commands", params={"harness": "builtin"}, headers=auth).json() == {"commands": []}
        assert client.get("/v1/agent/commands", params={"root": str(tmp_path / "missing")}, headers=auth).status_code == 400


@pytest.mark.parametrize("harness", ["opencode", "hermes"])
def test_external_adapters_save_streamed_text_and_track_changes(tmp_path, monkeypatch, harness):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen.update(kwargs)
        yield {"type": "activity", "phase": "thinking"}
        yield {"type": "assistant_delta", "content": "Before "}
        yield {"type": "assistant_delta", "content": "the edit."}
        yield {"type": "tool_call", "id": "edit-1", "name": "write_file", "arguments": {"path": "answer.txt"}}
        (tmp_path / "answer.txt").write_text("Hello from Hermes\n")
        yield {"type": "tool_result", "id": "edit-1", "name": "write_file", "content": "written", "error": False}
        yield {"type": "assistant_delta", "content": "All "}
        yield {"type": "assistant_delta", "content": "done."}
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_" + harness, fake_run)
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        events = _events(client.post("/v1/agent", json={**BODY, "harness": harness, "root": str(tmp_path), "track_changes": True, "history": [{"role": "user", "content": "Earlier task"}]}))
        assert "Earlier task" in seen["task"]
        assert seen["local_only"] is True and seen["auto_confirm"] is False
        assert next(e for e in events if e["type"] == "changes")["files"][0]["path"] == "answer.txt"
        chats = client.get("/v1/chats").json()["data"]
        chat = client.get("/v1/chats/" + chats[0]["id"]).json()
        assert [m["content"] for m in chat["messages"] if m["role"] == "assistant"] == ["Before the edit.", "All done."]


@pytest.mark.parametrize("options", [{"auto_confirm": True}, {"local_only": False}, {"tool_profile_id": "p"}, {"command": "model"}])
def test_hermes_rejects_unsupported_features(tmp_path, monkeypatch, options):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        response = client.post("/v1/agent", json={**BODY, "harness": "hermes", "root": str(tmp_path), **options})
        assert response.status_code == 400


def test_hermes_requires_flag_and_auth_and_reports_capabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mod, "find_hermes_binary", lambda *_: "/bin/hermes")
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        assert client.post("/v1/agent", json={**BODY, "harness": "hermes"}).status_code == 403
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        assert client.post("/v1/agent", json={**BODY, "harness": "hermes"}).status_code == 401
        headers = {"Authorization": "Bearer secret"}
        info = client.get("/v1/agent/info", headers=headers).json()
        hermes = next(h for h in info["harnesses"] if h["id"] == "hermes")
        assert hermes["available"] is True and hermes["auto_approve"] is False
        assert "flagged" in hermes["approval_note"]
        assert client.get("/v1/agent/commands?harness=hermes", headers=headers).json() == {"commands": []}


def _install_app(tmp_path, monkeypatch, token="secret"):
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config(server=ServerConfig(admin_token=token))
    cfg.paths.state_dir = str(tmp_path / "state")
    return create_app(cfg, config_path=tmp_path / "config.toml"), cfg


def test_agent_info_reports_harness_source_and_install_offer(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    monkeypatch.delenv("ARC_LLAMA_OPENCODE_BIN", raising=False)
    monkeypatch.setattr(server_mod, "find_binary", lambda *_: None)
    monkeypatch.setattr(server_mod, "find_hermes_binary", lambda *_: "/usr/bin/hermes")
    app, _cfg = _install_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        info = client.get("/v1/agent/info", headers={"Authorization": "Bearer secret"}).json()
    by_id = {h["id"]: h for h in info["harnesses"]}
    assert by_id["opencode"]["available"] is False and by_id["opencode"]["source"] == "missing"
    offer = by_id["opencode"]["install"]
    assert offer["license"] == "MIT" and offer["source"].startswith("https://github.com/")
    assert offer["location"].startswith(str(tmp_path / "state"))
    assert by_id["hermes"]["source"] == "path" and by_id["hermes"]["path"] == "/usr/bin/hermes"


def test_harness_install_endpoints_gate_auth_and_run_jobs(tmp_path, monkeypatch):
    import arc_llama.harness_install as hi

    app, cfg = _install_app(tmp_path, monkeypatch)
    headers = {"Authorization": "Bearer secret"}
    with TestClient(app) as client:
        assert client.post("/admin/harnesses/opencode/install").status_code == 401
        assert client.post("/admin/harnesses/opencode/install", headers=headers).status_code == 403
        monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
        seen = {}

        def fake_install(cfg_, name, **kw):
            seen.update(name=name, version=kw["version"], config_path=kw["config_path"])
            kw["progress"]("Downloading OpenCode", 1, 2)
            return hi.InstallResult(name, "v1", tmp_path / "opencode", tmp_path, True)

        app.state.harness_installs.installer = fake_install
        assert client.post("/admin/harnesses/nope/install", headers=headers).status_code == 400
        assert client.post("/admin/harnesses/opencode/install", json={"version": "v0"}, headers=headers).status_code == 400
        job = client.post("/admin/harnesses/opencode/install", json={"version": "latest"}, headers=headers).json()
        for _ in range(100):
            jobs = client.get("/admin/harnesses/jobs", headers=headers).json()["jobs"]
            if jobs[0]["status"] == "done":
                break
            import time

            time.sleep(0.02)
        assert jobs[0]["id"] == job["id"] and jobs[0]["status"] == "done" and jobs[0]["installed_version"] == "v1"
        assert seen == {"name": "opencode", "version": "latest", "config_path": tmp_path / "config.toml"}
        assert client.post("/admin/harnesses/jobs/nope/cancel", headers=headers).status_code == 404
        assert client.delete("/admin/harnesses/opencode/v1", headers=headers).status_code == 404
        app.state.active_harness_runs["opencode"] = 1
        assert client.delete("/admin/harnesses/opencode/v1", headers=headers).status_code == 409


def test_work_run_uses_the_configured_harness_binary(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    seen = {}

    async def fake_run(**kwargs):
        seen["binary"] = kwargs.get("binary")
        yield {"type": "done"}

    monkeypatch.setattr(server_mod, "run_opencode", fake_run)
    app, cfg = _install_app(tmp_path, monkeypatch, token="")
    cfg.agent.opencode_bin = "/managed/opencode"
    with TestClient(app) as client:
        client.post("/v1/agent", json={**BODY, "root": str(tmp_path)})
        assert app.state.active_harness_runs["opencode"] == 0
    assert seen["binary"] == "/managed/opencode"


@pytest.mark.parametrize("env,expected", [("", False), ("1", True)])
def test_ui_flags_tell_the_page_shell_whether_work_is_on(tmp_path, monkeypatch, env, expected):
    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", env)
    with TestClient(_app(tmp_path, monkeypatch)) as client:
        response = client.get("/ui-flags.js")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/javascript")
    assert response.headers["cache-control"] == "no-store"
    assert response.text == f"window.ARC_UI_FLAGS = {json.dumps({'work': expected})};\n"


def test_opencode_probes_count_as_runs_so_removal_waits_for_them(tmp_path, monkeypatch):
    from arc_llama.agent.harness.opencode import OpenCodeError

    monkeypatch.setenv("ARC_LLAMA_EXPERIMENTAL_AGENT", "1")
    app, _cfg = _install_app(tmp_path, monkeypatch)
    during = []

    async def fake_list(folder, model, **_kw):
        during.append(app.state.active_harness_runs["opencode"])
        return []

    async def failing_capabilities(folder, **_kw):
        during.append(app.state.active_harness_runs["opencode"])
        raise OpenCodeError("synthetic")

    monkeypatch.setattr(server_mod, "list_commands", fake_list)
    monkeypatch.setattr(server_mod, "list_capabilities", failing_capabilities)
    headers = {"Authorization": "Bearer secret"}
    with TestClient(app) as client:
        assert client.get("/v1/agent/commands", params={"root": str(tmp_path)}, headers=headers).status_code == 200
        assert client.get("/v1/agent/capabilities", params={"root": str(tmp_path)}, headers=headers).status_code == 502
    assert during == [1, 1] and app.state.active_harness_runs["opencode"] == 0


def test_removing_an_install_that_is_in_use_is_a_409_with_the_reason(tmp_path, monkeypatch):
    import arc_llama.harness_install as hi

    app, _cfg = _install_app(tmp_path, monkeypatch)

    def in_use(*_a, **_kw):
        raise hi.HarnessInstallError("OpenCode v1 in C:\\x is in use (Access is denied). Stop any Work task or program using it, then try again.")

    monkeypatch.setattr(server_mod, "remove_harness", in_use)
    with TestClient(app) as client:
        r = client.delete("/admin/harnesses/opencode/v1", headers={"Authorization": "Bearer secret"})
    assert r.status_code == 409 and "is in use" in r.json()["detail"]


def test_remembered_work_folder_falls_back_to_home_once_deleted(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "projects").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    gone = tmp_path / "deleted project"
    with TestClient(_app(tmp_path, monkeypatch, token="secret")) as client:
        auth = {"Authorization": "Bearer secret"}
        assert client.get("/v1/agent/folder", params={"path": str(home / "projects")}).status_code == 401
        assert client.get("/v1/agent/folder", params={"path": str(home / "projects")}, headers=auth).json() == {"folder": str(home / "projects")}
        assert client.get("/v1/agent/folder", params={"path": "projects"}, headers=auth).json() == {"folder": "projects"}
        assert client.get("/v1/agent/folder", params={"path": str(gone)}, headers=auth).json() == {"folder": str(home)}
        assert client.get("/v1/agent/folder", params={"path": ""}, headers=auth).json() == {"folder": str(home)}
