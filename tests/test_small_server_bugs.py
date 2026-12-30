"""Regression tests for small server, router, watchdog, and chat UI bugs."""

from __future__ import annotations

import asyncio
import json

import pytest
from starlette.responses import StreamingResponse

from arc_llama.server import _ollama_events


@pytest.mark.parametrize(
    "chunks",
    [
        [b'data: {"choices":[]}\n\n', b"data: [DONE]"],
        [b'data: {"choices":[]}\n\n', b"data: [DONE]\n"],
        [b'data: {"choices":[]}\n\n', b"data: ", b"[DONE]"],
        [b'data: {"choices":[]}\n\n', b"data: [DONE]\r\n"],
    ],
)
def test_ollama_events_accepts_split_done_marker(chunks: list[bytes]) -> None:
    async def gen():
        for chunk in chunks:
            yield chunk

    async def collect():
        resp = StreamingResponse(gen())
        return [ev async for ev in _ollama_events(resp)]

    events = asyncio.run(collect())
    assert events == [{"choices": []}]
    assert json.dumps(events)
