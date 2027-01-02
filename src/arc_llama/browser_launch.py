"""Open the local UI only after this server has bound its listening socket."""

from __future__ import annotations

import logging
import threading
import time
import webbrowser
from typing import Any

log = logging.getLogger(__name__)


def probe_local_port(port: int, timeout: float = 1.5) -> str:
    """Return ``'free'``, ``'arc_llama'``, or ``'other'`` for a local port.

    Always bypasses system proxies (``trust_env=False``). A plain llama.cpp
    server answers ``/health`` with ``{"status": "ok"}``, so only responses
    carrying ``loaded_model_count`` or ``status == "starting"`` count as
    Arc Llama.
    """
    import httpx

    from arc_llama.http_client import sync_http_client

    url = f"http://127.0.0.1:{port}/health"
    try:
        with sync_http_client(url, timeout=timeout) as client:
            resp = client.get(url)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        # On Windows, a TCP connect to a closed loopback port can take ~2s
        # before WSAECONNREFUSED arrives, exceeding timeout=1.5. A listening
        # but hung server completes the handshake and raises ReadTimeout.
        return "free"
    except httpx.HTTPError:
        return "other"
    if resp.status_code not in (200, 503):
        return "other"
    try:
        data = resp.json()
    except ValueError:
        return "other"
    if isinstance(data, dict) and (
        (resp.status_code == 200 and "loaded_model_count" in data)
        or data.get("status") == "starting"
    ):
        return "arc_llama"
    return "other"


def wait_and_open(
    server: Any, url: str, stopped: threading.Event, timeout: float = 60
) -> None:
    deadline = time.monotonic() + timeout
    while not stopped.is_set() and time.monotonic() < deadline:
        if server.started:
            try:
                if not webbrowser.open(url, new=2):
                    log.warning("Could not open a browser. Open %s manually.", url)
            except Exception:
                log.warning("Could not open a browser. Open %s manually.", url)
            return
        if server.should_exit:
            return
        stopped.wait(0.1)


def serve_in_browser(app: Any, *, host: str, port: int, path: str) -> None:
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info"))
    stopped = threading.Event()
    opener = threading.Thread(
        target=wait_and_open,
        args=(server, f"http://127.0.0.1:{port}{path}", stopped),
        daemon=True,
    )
    opener.start()
    try:
        server.run()
    finally:
        stopped.set()
        opener.join(timeout=0.5)
