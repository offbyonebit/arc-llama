"""Something to send while a model loads or reads a long prompt, so apps don't hang up."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import anyio

KEEP_ALIVE_SECONDS = 15.0
COMMENT = b": still working\n\n"  # apps skip lines that start with a colon


async def with_keep_alive(source: AsyncGenerator[bytes, None], line: bytes = COMMENT) -> AsyncGenerator[bytes, None]:
    """Pass an event stream on, with *line* in between whenever it's quiet for a while.

    The wait for the next piece is never cancelled for that: it may be the model load itself.
    """
    step: asyncio.Future[Any] | None = None
    tail = b"\n\n"
    try:
        while True:
            step = asyncio.ensure_future(anext(source))
            while not (await asyncio.wait({step}, timeout=KEEP_ALIVE_SECONDS))[0]:
                if tail.endswith((b"\n\n", b"\n\r\n")):  # never in the middle of an event
                    yield line
            try:
                chunk = step.result()
            except StopAsyncIteration:
                return
            tail = (tail + chunk)[-3:]
            yield chunk
    finally:
        with anyio.CancelScope(shield=True):
            if step is not None:
                step.cancel()
                await asyncio.gather(step, return_exceptions=True)
            await source.aclose()
