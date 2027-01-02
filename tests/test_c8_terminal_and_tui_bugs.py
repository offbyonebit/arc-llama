"""Regression tests for terminal UI and agent TUI bugs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual.worker import WorkerCancelled

from arc_llama.agent.checkpoints import CheckpointStore
from arc_llama.agent_tui import AgentApp, AgentEvent
from arc_llama.chat_store import ChatStore


class _BlockedFakeAgent:
    def __init__(self) -> None:
        self.auto_confirm = False
        self.plan_mode = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False
        self.closed = False

    async def chat(self, text: str, confirm_callback: Any = None, plan_callback: Any = None):
        self.started.set()
        yield {"type": "assistant", "content": f"old-reply-for:{text}"}
        try:
            await self.release.wait()
            yield {"type": "assistant", "content": "late-stale-event"}
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def close(self) -> None:
        self.closed = True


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
    app.agent = fake_agent  # type: ignore[assignment]

    async with app.run_test() as pilot:
        worker = app.run_agent_turn("first prompt")
        await asyncio.wait_for(fake_agent.started.wait(), timeout=2.0)
        await pilot.pause()

        app.action_new_session()
        new_chat_id = app.session_chat.id
        assert new_chat_id != old_chat_id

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

        assert fake_agent.cancelled is True
        assert fake_agent.closed is True

        old_chat = chats.get(old_chat_id)
        new_chat = chats.get(new_chat_id)
        assert old_chat is not None
        assert new_chat is not None
        assert [m.content for m in old_chat.messages] == [
            "first prompt",
            "old-reply-for:first prompt",
        ]
        assert new_chat.messages == []

        log_text = "\n".join(line.text for line in app.query_one("#chat-log").lines)
        assert "stale-from-old-chat" not in log_text
        assert "late-stale-event" not in log_text
        assert "old-reply-for:first prompt" not in log_text
        assert "New session started." in log_text


def test_m33_upstreams_status_reports_elapsed_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from arc_llama.config import UpstreamConfig
    from arc_llama.upstream import UpstreamManager

    u_fetched = UpstreamConfig(name="local", url="http://127.0.0.1:11434")
    u_never = UpstreamConfig(name="remote", url="http://192.168.1.50:11434")
    mgr = UpstreamManager([u_fetched, u_never])
    mgr._last_fetch[u_fetched.label] = 690.0
    monkeypatch.setattr(time, "monotonic", lambda: 695.0)

    by_name = {entry["name"]: entry for entry in mgr.upstreams_status()}
    assert by_name["local"]["last_fetch"] == pytest.approx(5.0)
    assert by_name["remote"]["last_fetch"] is None

    # Clock rollback / same-tick edge case clamps to >= 0.0.
    monkeypatch.setattr(time, "monotonic", lambda: 689.0)
    by_name = {entry["name"]: entry for entry in mgr.upstreams_status()}
    assert by_name["local"]["last_fetch"] == 0.0


async def test_m35_tui_escapes_rich_markup_in_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from rich.markup import render as render_markup
    from textual.widgets import DataTable

    from arc_llama import tui

    payload = {
        "server": {"host": "127.0.0.1", "port": 11437, "single_resident": False},
        "gpus": [
            {
                "pci_slot": "0000:03:00.0[g]",
                "arch": "bmg[/x]",
                "name": "Arc [B60] Pro",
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
                "path": "/models/[gguf]/m[/x].gguf",
            },
            {
                "name": "idle-[gguf][/x]",
                "loaded": False,
                "tune_state": "custom[/y]",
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
                "url": "http://host/[gguf]/[/x]",
                "model_count": 2,
                "last_fetch": 5.0,
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/session-token":
            return httpx.Response(200, json={"admin_token": "tok"})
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

        gpus = app.query_one("#gpus", DataTable)
        models = app.query_one("#models", DataTable)
        upstreams = app.query_one("#upstreams", DataTable)

        gpu_cells = [render_markup(str(c)).plain for c in gpus.get_row_at(0)]
        assert gpu_cells[0] == "0000:03:00.0[g]"
        assert gpu_cells[1] == "bmg[/x]"
        assert gpu_cells[2] == "Arc [B60] Pro"

        loaded_cells = [render_markup(str(c)).plain for c in models.get_row_at(0)]
        assert loaded_cells[0] == "LOADED"
        assert loaded_cells[2] == "model-[gguf][/x]"
        assert "[gguf]" in loaded_cells[7]
        assert "[/x]" in loaded_cells[7]

        idle_cells = [render_markup(str(c)).plain for c in models.get_row_at(1)]
        assert idle_cells[0] == "idle"
        assert idle_cells[1] == "custom[/y]"
        assert idle_cells[2] == "idle-[gguf][/x]"
        assert "[gguf]" in idle_cells[7]
        assert "[/x]" in idle_cells[7]
        assert "[dim]" not in str(models.get_row_at(1)[0])[5:]

        upstream_cells = [render_markup(str(c)).plain for c in upstreams.get_row_at(0)]
        assert upstream_cells[0] == "up-[gguf][/x]"
        assert upstream_cells[1] == "http://host/[gguf]/[/x]"
        assert upstream_cells[3] == "5s ago"

        models.move_cursor(row=0)
        assert app._selected_model_name() == "model-[gguf][/x]"


async def test_l19_agent_tui_renders_own_markup_and_escapes_untrusted_text(
    tmp_path: Path,
) -> None:
    from textual.widgets import Input, Label, RichLog, Static

    from arc_llama.agent_tui import ApprovePlanScreen, ConfirmToolScreen

    root = tmp_path / "proj[/etc/passwd]"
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
        assert "[/etc/passwd]" in root_label.render().plain
        assert folder_label.render().plain == "Folder: f[/x]"

        chat_log = app.query_one("#chat-log", RichLog)
        assert chat_log.markup is True

        # Submit text with both valid-looking and broken Rich tags.
        inp = app.query_one("#chat-input", Input)
        inp.value = "[b]literal[/b] [/path]"
        app._submit()
        await pilot.pause()

        events = [
            {"type": "status", "message": "st[gguf][/etc/passwd]"},
            {"type": "plan", "content": "pl[b]tag[/b][/x]"},
            {"type": "assistant", "content": "as[gguf][/etc/passwd]"},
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
        # Own markup tags were parsed (not printed literally).
        assert "[b]You:[/b]" not in joined
        assert "[b]arcllama[/b]" not in joined
        assert "[b cyan]Plan[/b cyan]" not in joined
        assert "[dim]Done.[/dim]" not in joined
        # Untrusted text kept its literal brackets intact.
        assert "You: [b]literal[/b] [/path]" in joined
        assert "st[gguf][/etc/passwd]" in joined
        assert "pl[b]tag[/b][/x]" in joined
        assert "as[gguf][/etc/passwd]" in joined
        assert "▶ t[/x]" in joined
        assert "[b]v[/b][/y]" in joined
        assert "✓ t[/x] done" in joined
        assert "ok[/z][gguf]" in joined
        assert "✗ t2[/x] failed" in joined
        assert "bad[/w]" in joined
        assert "Checkpoint saved: cp[/x]" in joined
        assert "Error: err[/etc/passwd]" in joined

        # Verify modal screens disable markup parsing on untrusted widgets.
        confirm_screen = ConfirmToolScreen("rm[/x]", {"path": "/tmp/[gguf][/etc/passwd]"})
        await app.push_screen(confirm_screen)
        await pilot.pause()
        confirm_title = confirm_screen.query_one(".title", Label)
        confirm_args = confirm_screen.query_one(".args", Static)
        assert confirm_title._render_markup is False
        assert confirm_args._render_markup is False
        assert "[/x]" in confirm_title.render().plain
        assert "[/etc/passwd]" in confirm_args.render().plain
        await app.pop_screen()

        plan_screen = ApprovePlanScreen("step [b]1[/b] [/etc/passwd]")
        await app.push_screen(plan_screen)
        await pilot.pause()
        plan_widget = plan_screen.query_one(".plan", Static)
        assert plan_widget._render_markup is False
        assert "[b]1[/b] [/etc/passwd]" in plan_widget.render().plain
        await app.pop_screen()
