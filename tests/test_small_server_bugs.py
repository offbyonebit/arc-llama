"""Regression tests for small server, router, watchdog, and chat UI bugs."""

from __future__ import annotations

import asyncio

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


@pytest.mark.parametrize(
    "chunks",
    [
        [b"data: {broken\n", b"data: [DONE]"],
        [b"data: [DONE]\n", b"data: {truncated"],
    ],
)
def test_ollama_events_rejects_unflushed_or_trailing_garbage(chunks: list[bytes]) -> None:
    async def gen():
        for chunk in chunks:
            yield chunk

    async def collect():
        resp = StreamingResponse(gen())
        return [ev async for ev in _ollama_events(resp)]

    with pytest.raises(ValueError, match="ended before"):
        asyncio.run(collect())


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


@pytest.mark.parametrize("target_name,expected_stopped", [("b", ["a"]), ("a", ["b"])])
def test_evict_for_checks_split_gpu_slot_overlap(
    target_name: str, expected_stopped: list[str]
) -> None:
    from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
    from arc_llama.router import Router

    gpu0 = GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60-0")
    gpu1 = GPUConfig("0000:04:00.0", 1, "battlemage", 24576, "B60-1")
    split_model = ModelConfig(
        "a",
        "/a.gguf",
        18080,
        gpu0.pci_slot,
        recipe={"tensor_split": [1.0, 1.0], "split_gpus": [gpu0.pci_slot, gpu1.pci_slot]},
    )
    single_model = ModelConfig("b", "/b.gguf", 18081, gpu1.pci_slot)
    cfg = Config(
        server=ServerConfig(single_resident=False),
        gpus=[gpu0, gpu1],
        models=[split_model, single_model],
    )
    rt = Router(cfg)
    stopped: list[str] = []

    class FakeSrv:
        def __init__(self, name: str) -> None:
            self.name = name
            self.is_running = True
            self.ready = True
            self.process = None

        async def astop(self) -> None:
            stopped.append(self.name)
            self.is_running = False
            self.ready = False

    rt._servers = {"a": FakeSrv("a"), "b": FakeSrv("b")}  # type: ignore[assignment]
    target = split_model if target_name == "a" else single_model
    target_gpu = gpu0 if target_name == "a" else gpu1
    asyncio.run(rt._evict_for(target, target_gpu))
    assert stopped == expected_stopped


def test_watchdog_does_not_stop_twice_when_initial_stop_fails() -> None:
    from types import SimpleNamespace

    from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
    from arc_llama.router import Router
    from arc_llama.watchdog import ServerWatchdog, _Health

    cfg = Config(
        server=ServerConfig(watchdog=True),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[ModelConfig("qwen", "/qwen.gguf", 18080, "0000:03:00.0")],
    )
    rt = Router(cfg)
    stops = 0
    starts = 0

    class StuckSrv:
        name = "qwen"
        is_running = True
        ready = True
        process = None

        plan = SimpleNamespace(
            health_url="http://127.0.0.1:18080/health",
            accept_empty_health=False,
            auth_token=None,
        )

        async def astop(self) -> None:
            nonlocal stops
            stops += 1
            raise RuntimeError("timed out stopping")

        def start(self, log_dir=None) -> None:
            nonlocal starts
            starts += 1

    srv = StuckSrv()
    rt._servers = {"qwen": srv}  # type: ignore[assignment]
    wd = ServerWatchdog(rt)
    wd.states["qwen"] = _Health(server=srv, failures=2)  # type: ignore[arg-type]

    async def run_once() -> None:
        async def unhealthy(_srv) -> bool:
            return False

        wd._healthy = unhealthy  # type: ignore[method-assign]
        await wd.tick()

    asyncio.run(run_once())
    assert stops == 1
    assert starts == 0


def test_chat_switch_model_does_not_html_escape_plain_text_error() -> None:
    from pathlib import Path

    chat_js = Path(__file__).resolve().parents[1] / "src" / "arc_llama" / "static" / "chat.js"
    text = chat_js.read_text(encoding="utf-8")
    assert "showError(`Model not found: ${modelId}`)" in text
    assert "showError(`Model not found: ${escapeHtml(modelId)}`)" not in text
