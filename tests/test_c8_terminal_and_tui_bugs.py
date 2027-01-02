"""Regression tests for terminal UI and agent TUI bugs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.text import Text
from textual.worker import WorkerCancelled

from arc_llama.agent.checkpoints import CheckpointStore
from arc_llama.agent_tui import AgentApp, AgentEvent, ApprovePlanScreen, ConfirmToolScreen
from arc_llama.chat_store import ChatStore


class _BlockedFakeAgent:
    def __init__(self, *, close_gate: asyncio.Event | None = None) -> None:
        self.auto_confirm = False
        self.plan_mode = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.close_started = asyncio.Event()
        self.close_gate = close_gate
        self.cancelled = False
        self.close_calls = 0
        self.close_cancelled = False
        self.close_finished = False

    async def chat(self, text: str, confirm_callback: Any = None, plan_callback: Any = None):
        self.started.set()
        yield {"type": "assistant", "content": f"old-reply-for:{text}"}
        yield {"type": "tool_result", "name": "read_file", "content": "old-tool-data"}
        try:
            await self.release.wait()
            yield {"type": "assistant", "content": "late-stale-event"}
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def close(self) -> None:
        self.close_calls += 1
        self.close_started.set()
        try:
            if self.close_gate is not None:
                await self.close_gate.wait()
        except asyncio.CancelledError:
            self.close_cancelled = True
            raise
        self.close_finished = True


async def _wait_for_cleanup_workers(app: AgentApp) -> None:
    for worker in list(app.workers):
        if worker.group == "agent-cleanup":
            await worker.wait()


async def test_m32_new_session_cancels_old_turn_and_isolates_history(tmp_path: Path) -> None:
    chats = ChatStore(tmp_path / "chats")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    app = AgentApp(
        base_url="http://test",
        model="test-model",
        root=tmp_path,
        folder="work",
        chat_store=chats,
        checkpoint_store=checkpoints,
    )
    old_chat_id = app.session_chat.id
    fake_agent = _BlockedFakeAgent()
    fake_agent.auto_confirm = True
    fake_agent.plan_mode = True
    app.agent = fake_agent  # type: ignore[assignment]

    async with app.run_test() as pilot:
        worker = app.run_agent_turn("first prompt")
        await asyncio.wait_for(fake_agent.started.wait(), timeout=2.0)
        await pilot.pause()

        app.action_new_session()
        new_chat_id = app.session_chat.id
        assert new_chat_id != old_chat_id
        assert app.agent.auto_confirm is True
        assert app.agent.plan_mode is True

        # Deliver a stale event tagged with the old chat id after switching.
        app.post_message(
            AgentEvent(
                {"type": "assistant", "content": "stale-from-old-chat"},
                chat_id=old_chat_id,
            )
        )
        with pytest.raises(WorkerCancelled):
            await worker.wait()
        await pilot.pause()
        await _wait_for_cleanup_workers(app)

        assert fake_agent.cancelled is True
        assert fake_agent.close_calls == 1
        assert fake_agent.close_cancelled is False
        assert fake_agent.close_finished is True

        old_chat = chats.get(old_chat_id)
        new_chat = chats.get(new_chat_id)
        assert old_chat is not None
        assert new_chat is not None
        assert [m.content for m in old_chat.messages] == [
            "first prompt",
            "old-reply-for:first prompt",
            "read_file:\nold-tool-data",
        ]
        assert new_chat.messages == []

        log_text = "\n".join(line.text for line in app.query_one("#chat-log").lines)
        assert "stale-from-old-chat" not in log_text
        assert "late-stale-event" not in log_text
        assert "old-reply-for:first prompt" not in log_text
        assert "old-tool-data" not in log_text
        assert "New session started." in log_text


async def test_m32_slow_close_survives_second_reset_and_new_turn(tmp_path: Path) -> None:
    chats = ChatStore(tmp_path / "chats")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    app = AgentApp(
        base_url="http://test",
        model="test-model",
        root=tmp_path,
        folder="work",
        chat_store=chats,
        checkpoint_store=checkpoints,
    )
    close_gate = asyncio.Event()
    old_agent = _BlockedFakeAgent(close_gate=close_gate)
    app.agent = old_agent  # type: ignore[assignment]

    async with app.run_test() as pilot:
        first_worker = app.run_agent_turn("first prompt")
        await asyncio.wait_for(old_agent.started.wait(), timeout=2.0)
        await pilot.pause()

        app.action_new_session()
        with pytest.raises(WorkerCancelled):
            await first_worker.wait()
        await asyncio.wait_for(old_agent.close_started.wait(), timeout=2.0)

        # Trigger both another reset and a new agent turn while old_agent.close() is awaiting.
        app.action_new_session()
        second_agent = _BlockedFakeAgent()
        app.agent = second_agent  # type: ignore[assignment]
        second_worker = app.run_agent_turn("second prompt")
        await asyncio.wait_for(second_agent.started.wait(), timeout=2.0)

        close_gate.set()
        await _wait_for_cleanup_workers(app)

        assert old_agent.close_calls == 1
        assert old_agent.close_cancelled is False
        assert old_agent.close_finished is True

        second_agent.release.set()
        await second_worker.wait()
        await _wait_for_cleanup_workers(app)


async def test_m32_programmatic_new_session_dismisses_open_modal(tmp_path: Path) -> None:
    chats = ChatStore(tmp_path / "chats")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    app = AgentApp(
        base_url="http://test",
        model="test-model",
        root=tmp_path,
        folder="work",
        chat_store=chats,
        checkpoint_store=checkpoints,
    )
    old_agent = _BlockedFakeAgent()
    app.agent = old_agent  # type: ignore[assignment]

    async with app.run_test() as pilot:
        await app.push_screen(ConfirmToolScreen("write_file", {"path": "a.txt"}))
        await pilot.pause()
        assert isinstance(app.screen, ConfirmToolScreen)

        app.action_new_session()
        await pilot.pause()
        await _wait_for_cleanup_workers(app)

        assert not isinstance(app.screen, ConfirmToolScreen)
        assert old_agent.close_calls == 1
        assert old_agent.close_finished is True


def test_m32_action_new_session_outside_event_loop_does_not_raise(tmp_path: Path) -> None:
    chats = ChatStore(tmp_path / "chats")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    app = AgentApp(
        base_url="http://test",
        model="test-model",
        root=tmp_path,
        folder="work",
        chat_store=chats,
        checkpoint_store=checkpoints,
    )
    old_chat_id = app.session_chat.id

    app.action_new_session()

    assert app.session_chat.id != old_chat_id


def test_m33_upstreams_status_reports_elapsed_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    from arc_llama.config import UpstreamConfig
    from arc_llama.upstream import UpstreamManager

    u_fetched = UpstreamConfig(name="local", url="http://127.0.0.1:11434")
    u_never = UpstreamConfig(name="remote", url="http://192.168.1.50:11434")
    mgr = UpstreamManager([u_fetched, u_never])
    mgr._last_fetch[u_fetched.label] = 690.0
    monkeypatch.setattr("arc_llama.upstream.time", SimpleNamespace(monotonic=lambda: 695.0))

    by_name = {entry["name"]: entry for entry in mgr.upstreams_status()}
    assert by_name["local"]["last_fetch"] == pytest.approx(5.0)
    assert by_name["remote"]["last_fetch"] is None

    # Clock rollback / same-tick edge case clamps to >= 0.0.
    monkeypatch.setattr("arc_llama.upstream.time", SimpleNamespace(monotonic=lambda: 689.0))
    by_name = {entry["name"]: entry for entry in mgr.upstreams_status()}
    assert by_name["local"]["last_fetch"] == 0.0


async def test_m35_tui_escapes_rich_markup_and_preserves_backslashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from textual.widgets import DataTable, Label

    from arc_llama import tui

    payload = {
        "server": {"host": "host[/x]", "port": 11437, "single_resident": False},
        "gpus": [
            {
                "pci_slot": "0000:03:00.0[g]",
                "arch": "bmg[/x]",
                "name": "Arc [B60] Pro\\",
                "sycl_index": 0,
                "vram_mb": 24576,
                "enabled": True,
            }
        ],
        "models": [
            {
                "name": "model-[gguf][/x]",
                "loaded": True,
                "tune_state": "tuned",
                "gpu_pci_slot": "0000:03:00.0",
                "port": 11438,
                "ctx": 8192,
                "cache_type_k": "f16",
                "cache_type_v": "q8_0",
                "path": "C:\\models\\[gguf]\\foo\\",
            },
            {
                "name": "idle-[gguf][/x]",
                "loaded": False,
                "tune_state": "custom[/y]\\",
                "gpu_pci_slot": "0000:03:00.0",
                "port": 11439,
                "ctx": 4096,
                "cache_type_k": "q8_0",
                "cache_type_v": "q8_0",
                "path": "/models/idle-[gguf]/m[/x].gguf",
            },
        ],
        "upstreams": [
            {
                "name": "up-[gguf][/x]",
                "url": "http://host/[gguf]/[/x]\\",
                "model_count": 2,
                "last_fetch": 5.0,
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/session-token":
            return httpx.Response(200, json={"admin_token": "tok"})
        if request.url.path.startswith("/admin/load/"):
            return httpx.Response(500, text="boom[/err]")
        if request.url.path.endswith("/edit"):
            return httpx.Response(500, text="bad[/edit]")
        return httpx.Response(200, json=payload)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        tui.httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )

    app = tui.ArcLlamaTUI("http://127.0.0.1:11437")
    async with app.run_test() as pilot:
        await pilot.pause()

        bar = app.query_one("#status-bar", tui.StatusBar)
        assert "host[/x]:11437" in bar.render().plain

        gpus = app.query_one("#gpus", DataTable)
        models = app.query_one("#models", DataTable)
        upstreams = app.query_one("#upstreams", DataTable)

        gpu_row = gpus.get_row_at(0)
        assert all(isinstance(c, Text) for c in gpu_row)
        assert gpu_row[0].plain == "0000:03:00.0[g]"
        assert gpu_row[1].plain == "bmg[/x]"
        assert gpu_row[2].plain == "Arc [B60] Pro\\"

        loaded_row = models.get_row_at(0)
        assert all(isinstance(c, Text) for c in loaded_row)
        assert loaded_row[0].plain == "LOADED"
        assert loaded_row[0].style == "bold"
        assert loaded_row[1].plain == "TUNED"
        assert loaded_row[2].plain == "model-[gguf][/x]"
        assert "[gguf]" in loaded_row[7].plain
        assert loaded_row[7].plain == "/".join(Path("C:\\models\\[gguf]\\foo\\").parts)[-50:]
        assert not loaded_row[7].plain.endswith("\\\\")

        idle_row = models.get_row_at(1)
        assert all(isinstance(c, Text) and c.style == "dim" for c in idle_row)
        assert idle_row[0].plain == "idle"
        assert idle_row[1].plain == "custom[/y]\\"
        assert idle_row[2].plain == "idle-[gguf][/x]"
        assert "[gguf]" in idle_row[7].plain
        assert "[/x]" in idle_row[7].plain

        upstream_row = upstreams.get_row_at(0)
        assert all(isinstance(c, Text) for c in upstream_row)
        assert upstream_row[0].plain == "up-[gguf][/x]"
        assert upstream_row[1].plain == "http://host/[gguf]/[/x]\\"
        assert upstream_row[3].plain == "5s ago"

        models.move_cursor(row=0)
        assert app._selected_model_name() == "model-[gguf][/x]"

        # EditRecipeScreen displays bracketed model names literally.
        edit_screen = tui.EditRecipeScreen(payload["models"][0])
        await app.push_screen(edit_screen)
        await pilot.pause()
        title = edit_screen.query_one(".title", Label)
        assert title.render().plain == "Edit recipe — model-[gguf][/x]"
        await app.pop_screen()

        # StatusBar callers escape bracketed model names and exception messages.
        load_worker = app.action_load_selected()
        await load_worker.wait()
        await pilot.pause()
        assert "load model-[gguf][/x] failed:" in bar.render().plain

        edit_worker = app._submit_edit(
            "model-[gguf][/x]",
            {"ctx": 8192, "cache_type_k": "f16", "cache_type_v": "q8_0"},
            was_loaded=True,
        )
        await edit_worker.wait()
        await pilot.pause()
        assert "edit model-[gguf][/x] failed:" in bar.render().plain


async def test_l19_agent_tui_renders_own_markup_and_preserves_literal_text(
    tmp_path: Path,
) -> None:
    from textual.widgets import Input, Label, RichLog, Static

    root = tmp_path / "proj[b]tag[gguf]"
    root.mkdir(parents=True)
    chats = ChatStore(tmp_path / "chats")
    checkpoints = CheckpointStore(tmp_path / "checkpoints")
    app = AgentApp(
        base_url="http://test",
        model="m[gguf][/x]",
        root=root,
        folder="f[/x]",
        chat_store=chats,
        checkpoint_store=checkpoints,
    )

    class _NoopAgent:
        auto_confirm = False
        plan_mode = False

        async def chat(self, text: str, confirm_callback: Any = None, plan_callback: Any = None):
            if False:
                yield {}

        async def close(self) -> None:
            pass

    app.agent = _NoopAgent()  # type: ignore[assignment]

    async with app.run_test() as pilot:
        await pilot.pause()

        model_label = app.query_one("#model-label", Static)
        root_label = app.query_one("#root-label", Static)
        folder_label = app.query_one("#folder-label", Static)
        assert model_label.render().plain == "Model: m[gguf][/x]"
        assert root_label.render().plain == f"Root: {root}"
        assert "[b]tag[gguf]" in root_label.render().plain
        assert folder_label.render().plain == "Folder: f[/x]"

        chat_log = app.query_one("#chat-log", RichLog)
        assert chat_log.markup is True

        # Submit text with valid-looking tags, broken tags, and a trailing backslash.
        inp = app.query_one("#chat-input", Input)
        inp.value = "[b]literal[/b] [/path] C:\\work\\"
        app._submit()
        await pilot.pause()

        events = [
            {"type": "status", "message": "st[gguf][/etc/passwd]"},
            {"type": "plan", "content": "pl[b]tag[/b][/x] C:\\work\\"},
            {"type": "assistant", "content": "as[gguf][/etc/passwd] C:\\work\\"},
            {"type": "tool_call", "name": "t[/x]", "arguments": {"k": "[b]v[/b][/y]"}},
            {"type": "tool_result", "name": "t[/x]", "error": False, "content": "ok[/z][gguf]"},
            {"type": "tool_result", "name": "t2[/x]", "error": True, "content": "bad[/w]"},
            {"type": "checkpoint", "id": "cp[/x]"},
            {"type": "error", "message": "err[/etc/passwd]"},
            {"type": "done"},
        ]
        for ev in events:
            app.post_message(AgentEvent(ev, chat_id=app.session_chat.id))
        await pilot.pause()

        rendered_lines = [line.text for line in chat_log.lines]
        joined = "\n".join(rendered_lines)
        # None of our own markup tags appeared literally.
        for tag in (
            "[b]",
            "[/b]",
            "[dim]",
            "[/dim]",
            "[b yellow]",
            "[b green]",
            "[b red]",
            "[b cyan]",
            "[yellow]",
        ):
            if tag in ("[b]", "[/b]"):
                assert f"{tag}You:" not in joined
                assert f"{tag}arcllama" not in joined
                assert f"{tag}Agent:" not in joined
            else:
                assert tag not in joined
        # Untrusted text kept literal tags and single trailing backslashes intact.
        assert "You: [b]literal[/b] [/path] C:\\work\\" in joined
        assert "st[gguf][/etc/passwd]" in joined
        assert "pl[b]tag[/b][/x] C:\\work\\" in joined
        assert "as[gguf][/etc/passwd] C:\\work\\" in joined
        assert "C:\\work\\\\" not in joined
        assert "▶ t[/x]" in joined
        assert "[b]v[/b][/y]" in joined
        assert "✓ t[/x] done" in joined
        assert "ok[/z][gguf]" in joined
        assert "✗ t2[/x] failed" in joined
        assert "bad[/w]" in joined
        assert "Checkpoint saved: cp[/x]" in joined
        assert "Error: err[/etc/passwd]" in joined

        # Verify modal screens render untrusted tags literally without MarkupError.
        confirm_screen = ConfirmToolScreen("rm[/x]", {"path": "/tmp/[gguf][/etc/passwd]"})
        await app.push_screen(confirm_screen)
        await pilot.pause()
        assert "[/x]" in confirm_screen.query_one(".title", Label).render().plain
        assert "[/etc/passwd]" in confirm_screen.query_one(".args", Static).render().plain
        await app.pop_screen()

        plan_screen = ApprovePlanScreen("step [b]1[/b] [/etc/passwd]")
        await app.push_screen(plan_screen)
        await pilot.pause()
        assert "[b]1[/b] [/etc/passwd]" in plan_screen.query_one(".plan", Static).render().plain
        await app.pop_screen()
