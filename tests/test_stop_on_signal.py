"""Ctrl+C stops loading models before uvicorn waits on open requests."""
from __future__ import annotations

import asyncio
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock

from arc_llama.server import _stop_loads_on_first_signal


def test_first_signal_stops_loads_then_calls_the_previous_handler():
    seen = []
    router = SimpleNamespace(_loading_futures={"ornith": object()}, _stop_loading=AsyncMock(return_value=1))
    app = SimpleNamespace(state=SimpleNamespace(router=router))
    original = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: seen.append(signum))

    async def main():
        _stop_loads_on_first_signal(app)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        await asyncio.sleep(0)
        await app.state.exit_stop_task

    try:
        asyncio.run(main())
    finally:
        signal.signal(signal.SIGINT, original)
    router._stop_loading.assert_awaited_once_with(["ornith"])
    assert seen == [signal.SIGINT]


def test_signal_with_nothing_loading_only_calls_the_previous_handler():
    seen = []
    router = SimpleNamespace(_loading_futures={}, _stop_loading=AsyncMock())
    app = SimpleNamespace(state=SimpleNamespace(router=router))
    original = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: seen.append(signum))

    async def main():
        _stop_loads_on_first_signal(app)
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        await asyncio.sleep(0)

    try:
        asyncio.run(main())
    finally:
        signal.signal(signal.SIGINT, original)
    router._stop_loading.assert_not_awaited()
    assert seen == [signal.SIGINT]
