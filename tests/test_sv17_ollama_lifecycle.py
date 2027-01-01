"""Tests for SV17: Ollama /api/version, /api/tags & /api/show metadata, and load/unload."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from arc_llama import __version__
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.failures import StartupFailureError
from arc_llama.server import create_app


class _LifecycleRouter:
    def __init__(self, cfg: Config, **_kw: Any) -> None:
        self.cfg = cfg
        self._servers: dict[str, Any] = {}
        self.loaded: list[str] = []
        self.stopped: list[tuple[str, bool]] = []
        self.busy: set[str] = set()
        self.inflight = 0
        self.last_activity = 0.0

    def all_models(self) -> list[ModelConfig]:
        return list(self.cfg.models)

    async def ensure_active(self, name: str, *, acquire: bool = False):
        m = self.cfg.find_model(name)
        if m is None:
            raise KeyError(name)
        self.loaded.append(m.name)
        return m, None

    async def stop_one(self, name: str, *, force: bool = False) -> bool:
        self.stopped.append((name, force))
        if name in self.busy and not force:
            raise StartupFailureError("model_busy", "Model is busy serving requests.", "Wait or force stop.", http_status=409)
        return True

    async def stop_all(self, *, force: bool = False) -> list[str]:
        return []

    def status(self) -> dict[str, Any]:
        return {"models": [], "gpus": []}

    async def shutdown(self) -> None:
        pass


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str = "demo-Q4_K_M.gguf"):
    import arc_llama.server as server_mod

    gguf_path = tmp_path / model_name
    gguf_path.write_bytes(b"G" * 1234)
    cfg = Config(
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[
            ModelConfig(
                name="demo",
                path=str(gguf_path),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                aliases=["demo-alias"],
                recipe={"ctx": 4096},
            )
        ],
    )
    cfg.tune.auto = False
    holder: dict[str, _LifecycleRouter] = {}

    def make_router(c: Config, **_kw: Any) -> _LifecycleRouter:
        rt = _LifecycleRouter(c)
        holder["rt"] = rt
        return rt

    monkeypatch.setattr(server_mod, "Router", make_router)
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    return app, holder, gguf_path


def test_api_version_and_tags_show_real_size_and_metadata_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch, model_name="model.gguf")
    monkeypatch.setattr(
        server_mod,
        "read_gguf_meta",
        lambda _p: {
            "architecture": "qwen2",
            "context_length": 32768,
            "size_label": "7B",
            "quantization_level": "Q4_K_M",
        },
    )
    real_to_thread = asyncio.to_thread
    thread_funcs: list[str] = []

    async def tracking_to_thread(func, /, *args, **kwargs):
        thread_funcs.append(getattr(func, "__name__", ""))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(server_mod.asyncio, "to_thread", tracking_to_thread)

    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        ver = c.get("/api/version")
        assert ver.status_code == 200
        assert ver.json() == {"version": __version__}

        tags = c.get("/api/tags")
        assert tags.status_code == 200
        by_name = {m["name"]: m for m in tags.json()["models"]}
        assert by_name["demo"]["size"] == 1234
        assert by_name["demo"]["details"]["family"] == "qwen2"
        assert by_name["demo"]["details"]["parameter_size"] == "7B"
        assert by_name["demo"]["details"]["quantization_level"] == "Q4_K_M"
        assert by_name["demo-alias"]["size"] == 1234
        assert "_collect_ollama_tags_meta" in thread_funcs

        show = c.post("/api/show", json={"model": "demo"})
        assert show.status_code == 200
        assert show.json()["details"]["parameter_size"] == "7B"
        assert show.json()["details"]["quantization_level"] == "Q4_K_M"


def test_show_falls_back_to_filename_quantization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch, model_name="Qwen-7B-Q8_0.gguf")
    monkeypatch.setattr(server_mod, "read_gguf_meta", lambda _p: {"architecture": "qwen2"})
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        show = c.post("/api/show", json={"model": "demo"})
        assert show.status_code == 200
        assert show.json()["details"]["quantization_level"] == "Q8_0"


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/generate", {"model": "demo"}),
        ("/api/generate", {"model": "demo", "prompt": ""}),
        ("/api/generate", {"model": "demo", "prompt": "", "keep_alive": -1}),
        ("/api/chat", {"model": "demo"}),
        ("/api/chat", {"model": "demo", "messages": []}),
        ("/api/chat", {"model": "demo", "messages": [], "keep_alive": -1}),
    ],
)
def test_empty_prompt_or_messages_loads_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    body: dict[str, Any],
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.post(endpoint, json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert data["done"] is True
        assert data["done_reason"] == "load"
        assert holder["rt"].loaded == ["demo"]


@pytest.mark.parametrize("keep_alive", [0, 0.0, "0", "0s", "0m"])
@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/generate", {"model": "demo", "prompt": ""}),
        ("/api/chat", {"model": "demo", "messages": []}),
    ],
)
def test_keep_alive_zero_unloads_unless_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_alive: Any,
    endpoint: str,
    body: dict[str, Any],
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.post(endpoint, json={**body, "keep_alive": keep_alive})
        assert resp.status_code == 200
        assert resp.json()["done"] is True
        assert resp.json()["done_reason"] == "unload"
        assert holder["rt"].stopped == [("demo", False)]

        holder["rt"].busy.add("demo")
        busy_resp = c.post(endpoint, json={**body, "keep_alive": keep_alive})
        assert busy_resp.status_code == 409
        assert "busy" in busy_resp.json()["error"].lower()
