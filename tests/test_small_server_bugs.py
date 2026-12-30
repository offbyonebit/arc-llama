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


def test_stop_all_marks_all_targets_stopping_before_first_stop() -> None:
    from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
    from arc_llama.router import Router

    cfg = Config(
        server=ServerConfig(single_resident=False),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[
            ModelConfig("a", "/a.gguf", 18080, "0000:03:00.0"),
            ModelConfig("b", "/b.gguf", 18081, "0000:03:00.0"),
        ],
    )
    rt = Router(cfg)
    seen_stopping: dict[str, set[str]] = {}

    class FakeSrv:
        def __init__(self, name: str) -> None:
            self.name = name
            self.is_running = True
            self.ready = True
            self.process = None

        async def astop(self) -> None:
            seen_stopping[self.name] = set(rt._stopping)
            self.is_running = False
            self.ready = False

    rt._servers = {"a": FakeSrv("a"), "b": FakeSrv("b")}  # type: ignore[assignment]
    stopped = asyncio.run(rt.stop_all())
    assert stopped == 2
    assert seen_stopping["a"] == {"a", "b"}
    assert seen_stopping["b"] == {"a", "b"}
    assert rt._stopping == set()


def test_parse_pdf_runs_reader_and_page_loop_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import threading
    import types

    from fastapi.testclient import TestClient

    from arc_llama.config import Config
    from arc_llama.server import create_app

    main_thread = threading.get_ident()
    seen_threads: list[int] = []

    class FakePage:
        def extract_text(self) -> str:
            seen_threads.append(threading.get_ident())
            return "hello pdf"

    class FakePdfReader:
        def __init__(self, _stream) -> None:
            seen_threads.append(threading.get_ident())
            self.pages = [FakePage(), FakePage()]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    app = create_app(Config())
    with TestClient(app) as client:
        resp = client.post(
            "/admin/parse-pdf",
            files={"file": ("doc.pdf", b"%PDF-1.4\nfake", "application/pdf")},
        )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"filename": "doc.pdf", "text": "hello pdf\nhello pdf"}
    assert len(seen_threads) == 3
    assert all(tid != main_thread for tid in seen_threads)
    assert len(set(seen_threads)) == 1
