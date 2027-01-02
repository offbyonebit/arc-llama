"""A request nobody waits for any more must not keep the graphics card busy.

The app and a stand-in engine run on real sockets here: whether a closed
connection is noticed depends on the web server, so a fake client can't tell.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from test_server import FakeRouter, FakeUpstreamManager

import arc_llama.server as server_mod
from arc_llama.config import Config, ServerConfig, TuneConfig


class Engine:
    """Reads a request, then does what the test says. ``gone`` is set when Arc Llama hangs up."""

    def __init__(self):
        self.asked, self.gone = asyncio.Event(), asyncio.Event()
        self.answer = b""  # raw HTTP, or a list of that and pauses in seconds; empty: never answer

    async def __call__(self, reader, writer):
        try:
            try:
                head = await reader.readuntil(b"\r\n\r\n")
                length = next(line for line in head.lower().split(b"\r\n") if line.startswith(b"content-length"))
                await reader.readexactly(int(length.split(b":")[1]))
            except asyncio.IncompleteReadError:
                self.gone.set()
                return
            self.asked.set()
            for piece in self.answer if isinstance(self.answer, list) else [self.answer]:
                if isinstance(piece, bytes):
                    writer.write(piece)
                else:
                    await asyncio.sleep(piece)
            if not self.answer:
                await reader.read()
                self.gone.set()
        finally:
            writer.close()


def http_answer(body: bytes, status: str = "200 OK", kind: str = "application/json") -> bytes:
    return f"HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {len(body)}\r\n\r\n".encode() + body


@asynccontextmanager
async def running(monkeypatch, **settings):
    engine = Engine()
    listener = await asyncio.start_server(engine, "127.0.0.1", 0)
    engine.url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
    plan = SimpleNamespace(backend_url=engine.url)

    class Router(FakeRouter):
        async def ensure_active(self, query, *, acquire=False):
            model, _ = await super().ensure_active(query, acquire=acquire)
            return model, SimpleNamespace(plan=plan)

    monkeypatch.setattr(server_mod, "Router", Router)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config(server=ServerConfig(**settings), tune=TuneConfig(auto=False))
    app = server_mod.create_app(cfg, plugins=[])
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning", timeout_graceful_shutdown=1))
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10) as client:
            yield SimpleNamespace(app=app, router=app.state.router, engine=engine, client=client)
    finally:
        server.should_exit = True
        await serving
        listener.close()


CHAT = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}
PATHS = [
    ("/v1/chat/completions", CHAT),
    ("/v1/messages", {**CHAT, "max_tokens": 10}),
    ("/api/chat", {**CHAT, "stream": False}),
]


async def settled(app):
    router = app.state.router
    for _ in range(100):
        if not (router.inflight or router.model_inflight or app.state.resources.active_leases):
            return
        await asyncio.sleep(0.01)
    raise AssertionError((router.inflight, router.model_inflight, app.state.resources.active_leases))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("path", "body"), PATHS)
async def test_engine_connection_closes_when_the_client_leaves(monkeypatch, path, body, stream):
    async with running(monkeypatch) as run:
        asking = asyncio.create_task(run.client.post(path, json={**body, "stream": stream}))
        await asyncio.wait_for(run.engine.asked.wait(), 5)
        asking.cancel()
        await asyncio.wait_for(run.engine.gone.wait(), 1)
        await settled(run.app)


@pytest.mark.parametrize("stream", [False, True])
async def test_upstream_connection_closes_when_the_client_leaves(monkeypatch, stream):
    from arc_llama.upstream import UpstreamManager, UpstreamModel

    async with running(monkeypatch) as run:
        clients, manager, make = [], UpstreamManager([]), httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: clients.append(make(*a, **kw)) or clients[-1])
        manager.find_model = lambda name: UpstreamModel(name, "other", run.engine.url)
        run.app.state.upstream_mgr = manager
        asking = asyncio.create_task(run.client.post("/v1/chat/completions", json={**CHAT, "stream": stream}))
        await asyncio.wait_for(run.engine.asked.wait(), 5)
        asking.cancel()
        await asyncio.wait_for(run.engine.gone.wait(), 1)
        await asyncio.sleep(0.05)
        assert [c.is_closed for c in clients] == [True]


async def test_a_load_goes_on_when_its_client_leaves(monkeypatch):
    """An app that gives up after a minute and tries again must find the load further along."""
    async with running(monkeypatch) as run:
        loading, loaded, original = asyncio.Event(), asyncio.Event(), run.router.ensure_active

        run.app.state.cfg.models.append(run.router.model)

        async def slow_load(query, *, acquire=False):
            run.router._loading_futures["qwen"] = None
            loading.set()
            await asyncio.sleep(0.5)
            loaded.set()
            del run.router._loading_futures["qwen"]
            return await original(query, acquire=acquire)

        run.router.ensure_active = slow_load
        asking = asyncio.create_task(run.client.post("/v1/chat/completions", json=CHAT))
        await asyncio.wait_for(loading.wait(), 5)
        asking.cancel()
        await asyncio.sleep(0.1)
        assert run.router.inflight == 1, "the card is in use until the load is over"
        await asyncio.wait_for(loaded.wait(), 2)
        await settled(run.app)
        assert not run.engine.asked.is_set(), "nobody is waiting for this answer"


async def test_a_load_that_is_still_queued_is_dropped_with_its_client(monkeypatch):
    """Going on would push out the model that is answering someone else, for nobody."""
    async with running(monkeypatch) as run:
        queued, dropped = asyncio.Event(), asyncio.Event()

        async def wait_for_a_turn(query, *, acquire=False):
            queued.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                dropped.set()
                raise

        run.router.ensure_active = wait_for_a_turn
        asking = asyncio.create_task(run.client.post("/v1/chat/completions", json=CHAT))
        await asyncio.wait_for(queued.wait(), 5)
        asking.cancel()
        await asyncio.wait_for(dropped.wait(), 1)
        await settled(run.app)


async def test_an_answer_that_arrives_as_the_handler_ends_is_released(monkeypatch):
    from starlette.requests import Request

    async with running(monkeypatch) as run:
        run.engine.answer = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
        real_wait = asyncio.wait

        async def wait_then_end(tasks, **kw):
            done = await real_wait(tasks, **kw)
            if len(tasks) == 2:
                raise asyncio.CancelledError
            return done

        async def receive():
            if not run.engine.asked.is_set():
                return {"type": "http.request", "body": json.dumps({**CHAT, "stream": True}).encode()}
            await asyncio.Event().wait()

        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": [], "app": run.app}
        monkeypatch.setattr(asyncio, "wait", wait_then_end)
        with pytest.raises(asyncio.CancelledError):
            await server_mod._proxy_post(Request(scope, receive), "/v1/chat/completions")
        monkeypatch.setattr(asyncio, "wait", real_wait)
        await settled(run.app)


@pytest.mark.parametrize(("path", "body"), PATHS)
async def test_an_answer_over_the_time_limit_is_a_clear_504(monkeypatch, path, body):
    async with running(monkeypatch, inference_first_response_seconds=0.3) as run:
        response = await run.client.post(path, json=body)
        assert response.status_code == 504
        assert "inference_first_response_seconds" in response.text
        await asyncio.wait_for(run.engine.gone.wait(), 1)
        await settled(run.app)


async def test_no_time_limit_when_the_setting_is_zero(monkeypatch):
    async with running(monkeypatch, inference_first_response_seconds=0) as run:
        run.engine.answer = http_answer(json.dumps({"ok": True}).encode())
        assert (await run.client.post("/v1/chat/completions", json=CHAT)).json() == {"ok": True}


async def test_an_engine_that_hangs_up_is_a_clear_502(monkeypatch):
    async with running(monkeypatch) as run:
        run.engine.answer = b"\r\n"  # not an HTTP answer
        response = await run.client.post("/v1/chat/completions", json=CHAT)
        assert response.status_code == 502
        assert "disconnected" in response.text
        await settled(run.app)
