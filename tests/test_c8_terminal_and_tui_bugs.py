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
