"""Tests that model file checks and folder scans stay off the event loop and report save errors."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from helpers import ConfigRouter
from test_server import FakeUpstreamManager

import arc_llama.models as models_mod
import arc_llama.server as server_mod
import arc_llama.template_caps as template_caps_mod
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig, TuneConfig
from arc_llama.template_caps import TemplateCapsCache

GPU = GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)
AUTH = {"Authorization": "Bearer tok"}


class _ConfigRouterWithRebuild(ConfigRouter):
    def __init__(self, cfg: Config, log_dir: Any = None) -> None:
        super().__init__(cfg, log_dir=log_dir)
        self._loading_futures: dict[str, Any] = {}

    def _build_servers(self) -> None:
        pass


def _make_config(tmp_path: Path, *models: ModelConfig) -> tuple[Path, Config]:
    cfg_path = tmp_path / "config.toml"
    cfg = Config(
        server=ServerConfig(admin_token="tok"),
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
        gpus=[GPU],
        models=list(models),
        tune=TuneConfig(auto=False),
    )
    cfg.save(cfg_path)
    return cfg_path, cfg


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *models: ModelConfig):
    monkeypatch.setattr(server_mod, "Router", _ConfigRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg_path, cfg = _make_config(tmp_path, *models)
    return cfg_path, cfg, server_mod.create_app(cfg, config_path=cfg_path)


async def _wait_started(app: Any) -> None:
    await app.state.started.wait()
    assert app.state.startup_error is None


def test_list_models_offloads_slow_file_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "slow.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 1024)
    model = ModelConfig(
        name="slow",
        path=str(model_file),
        port=18080,
        gpu_pci_slot=GPU.pci_slot,
        recipe={"ctx": 4096},
    )
    _, _, app = _make_app(tmp_path, monkeypatch, model)
    entered = threading.Event()
    orig_probe = server_mod._probe_model_file

    def slow_probe(path: str, *, include_size: bool = False):
        if path == str(model_file):
            entered.set()
            time.sleep(2.0)
        return orig_probe(path, include_size=include_size)

    monkeypatch.setattr(server_mod, "_probe_model_file", slow_probe)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                models_task = asyncio.create_task(client.get("/v1/models", headers=AUTH))
                assert await asyncio.to_thread(entered.wait, 2.0)
                t0 = time.monotonic()
                health = await client.get("/health")
                health_elapsed = time.monotonic() - t0
                models_resp = await models_task

        assert health.status_code == 200
        assert health_elapsed < 0.5
        assert models_resp.status_code == 200
        item = models_resp.json()["data"][0]
        assert item["id"] == "slow"
        assert item["metadata"]["missing"] is False
        assert item["created"] > 0

    asyncio.run(run())


def test_admin_status_offloads_slow_file_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "slow-status.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 2_097_152)
    model = ModelConfig(
        name="slow-status",
        path=str(model_file),
        port=18081,
        gpu_pci_slot=GPU.pci_slot,
        recipe={"ctx": 4096},
    )
    _, _, app = _make_app(tmp_path, monkeypatch, model)
    entered = threading.Event()
    orig_probe = server_mod._probe_model_file

    def slow_probe(path: str, *, include_size: bool = False):
        if path == str(model_file):
            entered.set()
            time.sleep(2.0)
        return orig_probe(path, include_size=include_size)

    monkeypatch.setattr(server_mod, "_probe_model_file", slow_probe)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                status_task = asyncio.create_task(client.get("/admin/status", headers=AUTH))
                assert await asyncio.to_thread(entered.wait, 2.0)
                t0 = time.monotonic()
                health = await client.get("/health")
                health_elapsed = time.monotonic() - t0
                status_resp = await status_task

        assert health.status_code == 200
        assert health_elapsed < 0.5
        assert status_resp.status_code == 200
        item = status_resp.json()["models"][0]
        assert item["name"] == "slow-status"
        assert item["model_file_mb"] == 3

    asyncio.run(run())


def test_model_file_info_cache_ttl_and_invalidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "cached.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 1024)
    os.utime(model_file, (1_700_000_000, 1_700_000_000))
    model = ModelConfig(
        name="cached",
        path=str(model_file),
        port=18082,
        gpu_pci_slot=GPU.pci_slot,
        recipe={"ctx": 4096},
    )
    _, _, app = _make_app(tmp_path, monkeypatch, model)
    calls: list[tuple[str, bool]] = []
    orig_probe = server_mod._probe_model_file

    def counting_probe(path: str, *, include_size: bool = False):
        calls.append((path, include_size))
        return orig_probe(path, include_size=include_size)

    clock = [100.0]
    monkeypatch.setattr(server_mod, "_probe_model_file", counting_probe)
    monkeypatch.setattr(server_mod.time, "monotonic", lambda: clock[0])

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r1 = await client.get("/v1/models", headers=AUTH)
                r2 = await client.get("/v1/models", headers=AUTH)
                assert r1.status_code == r2.status_code == 200
                assert calls == [(str(model_file), False)]
                assert r1.json()["data"][0]["created"] == 1_700_000_000

                # Status needs size_bytes, so it probes once with include_size=True.
                s1 = await client.get("/admin/status", headers=AUTH)
                s2 = await client.get("/admin/status", headers=AUTH)
                assert s1.status_code == s2.status_code == 200
                assert calls == [(str(model_file), False), (str(model_file), True)]
                assert s1.json()["models"][0]["model_file_mb"] == 1

                # A /v1/models call within TTL reuses the cached entry (keeping size_bytes).
                r3 = await client.get("/v1/models", headers=AUTH)
                assert r3.status_code == 200
                assert len(calls) == 2

                # Grow the file and advance past the 5s TTL.
                model_file.write_bytes(b"GGUF" + b"\x00" * 2_097_152)
                os.utime(model_file, (1_700_000_123, 1_700_000_123))
                clock[0] += 5.1

                s3 = await client.get("/admin/status", headers=AUTH)
                r4 = await client.get("/v1/models", headers=AUTH)
                assert s3.status_code == r4.status_code == 200
                assert len(calls) == 3
                assert s3.json()["models"][0]["model_file_mb"] == 3
                assert r4.json()["data"][0]["created"] == 1_700_000_123

                # Explicit invalidate forces a fresh probe even within TTL.
                os.utime(model_file, (1_700_000_456, 1_700_000_456))
                app.state.model_file_cache.invalidate()
                r5 = await client.get("/v1/models", headers=AUTH)
                assert r5.status_code == 200
                assert len(calls) == 4
                assert r5.json()["data"][0]["created"] == 1_700_000_456

    asyncio.run(run())


def test_admin_scan_offloads_and_does_not_block_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _, _, app = _make_app(tmp_path, monkeypatch)
    entered = threading.Event()

    def slow_discover(_cfg: Config) -> list[Path]:
        entered.set()
        time.sleep(2.0)
        return []

    monkeypatch.setattr(models_mod, "discover_ggufs", slow_discover)
    monkeypatch.setattr(models_mod, "register_discovered", lambda _cfg, _found: [])

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                scan_task = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                assert await asyncio.to_thread(entered.wait, 2.0)
                t0 = time.monotonic()
                health = await client.get("/health")
                health_elapsed = time.monotonic() - t0
                scan_resp = await scan_task

        assert health.status_code == 200
        assert health_elapsed < 0.5
        assert scan_resp.status_code == 200
        assert scan_resp.json() == {"found": 0, "added": []}

    asyncio.run(run())


def test_admin_scan_save_failure_returns_503_rolls_back_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_path, cfg, app = _make_app(tmp_path, monkeypatch)
    new_file = tmp_path / "new.gguf"
    new_file.write_bytes(b"GGUF")
    fail_save = [True]
    orig_save = Config.save

    def fake_discover(_c: Config) -> list[Path]:
        return [new_file]

    def fake_register(c: Config, _found: list[Path]) -> list[ModelConfig]:
        if any(m.name == "new" for m in c.models):
            return []
        added = ModelConfig(
            name="new",
            path=str(new_file),
            port=18090,
            gpu_pci_slot=GPU.pci_slot,
            recipe={"ctx": 4096},
        )
        c.models.append(added)
        return [added]

    def maybe_fail_save(self: Config, path: Path | None = None) -> None:
        if fail_save[0]:
            raise OSError("read-only filesystem")
        orig_save(self, path)

    monkeypatch.setattr(models_mod, "discover_ggufs", fake_discover)
    monkeypatch.setattr(models_mod, "register_discovered", fake_register)
    monkeypatch.setattr(Config, "save", maybe_fail_save)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                failed = await client.post("/admin/scan", headers=AUTH)
                assert failed.status_code == 503
                detail = failed.json()["detail"]
                assert "could not save config" in detail.lower()
                assert "read-only filesystem" in detail
                assert cfg.models == []
                assert (await client.get("/v1/models", headers=AUTH)).json()["data"] == []

                fail_save[0] = False
                retried = await client.post("/admin/scan", headers=AUTH)
                assert retried.status_code == 200
                assert retried.json() == {"found": 1, "added": ["new"]}
                assert [m.name for m in cfg.models] == ["new"]
                assert "new" in cfg_path.read_text(encoding="utf-8")

    asyncio.run(run())


def test_missing_and_empty_paths_skip_template_caps_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    missing = ModelConfig(
        name="gone",
        path=str(tmp_path / "does-not-exist.gguf"),
        port=18083,
        gpu_pci_slot=GPU.pci_slot,
        recipe={"ctx": 4096},
    )
    blank = ModelConfig(
        name="blank",
        path="",
        port=18084,
        gpu_pci_slot=GPU.pci_slot,
        recipe={"ctx": 4096},
    )
    _, _, app = _make_app(tmp_path, monkeypatch, missing, blank)
    tpl_calls: list[str] = []

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            cache: TemplateCapsCache = app.state.template_caps
            monkeypatch.setattr(
                cache,
                "get_cached",
                lambda p, **_kw: tpl_calls.append(f"caps:{p}") or None,
            )
            monkeypatch.setattr(
                cache,
                "get_cached_thinking_mode",
                lambda p, **_kw: tpl_calls.append(f"mode:{p}") or None,
            )
            monkeypatch.setattr(
                cache,
                "schedule_refresh",
                lambda paths, **_kw: tpl_calls.append(f"sched:{list(paths)}"),
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                models_resp = await client.get("/v1/models", headers=AUTH)
                status_resp = await client.get("/admin/status", headers=AUTH)

        assert models_resp.status_code == 200
        assert status_resp.status_code == 200
        for item in models_resp.json()["data"]:
            assert item["created"] == 0
            assert item["metadata"]["missing"] is True
        for item in status_resp.json()["models"]:
            assert item["model_file_mb"] is None
        assert tpl_calls == []

    asyncio.run(run())


def test_template_caps_pre_stat_skips_stat_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"GGUF")
    pre_stat = template_caps_mod.stat_key(model_file)
    assert pre_stat is not None

    cache = TemplateCapsCache(tmp_path / "state")
    cache.record(model_file, (True, False), pre_stat=pre_stat, thinking_mode="none")

    def boom(_path: Any) -> Any:
        raise AssertionError("stat_key must not be called when pre_stat/pre_stats is provided")

    monkeypatch.setattr(template_caps_mod, "stat_key", boom)
    assert cache.get_cached(model_file, pre_stat=pre_stat) == (True, False)
    assert cache.get_cached_thinking_mode(model_file, pre_stat=pre_stat) == "none"

    async def run() -> None:
        cache.schedule_refresh([model_file], pre_stats={str(model_file): pre_stat})

    asyncio.run(run())


def test_scan_models_ui_displays_server_detail_on_503():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    static = Path(__file__).resolve().parent.parent / "src" / "arc_llama" / "static"
    app_js = static / "app.js"
    program = f"""
      const fs = require("fs");
      const elements = new Map();
      function el(id) {{
        if (!elements.has(id)) {{
          elements.set(id, {{
            id,
            disabled: false,
            textContent: "",
            hidden: true,
            innerHTML: "",
            className: "",
            attributes: {{}},
            classList: {{ toggle() {{}}, add() {{}}, remove() {{}} }},
            setAttribute(name, value) {{ this.attributes[name] = value; }},
            removeAttribute(name) {{ delete this.attributes[name]; }},
            querySelector() {{ return el(id + "-child-" + elements.size); }},
            replaceChildren() {{}},
            append() {{}},
            appendChild() {{}},
            addEventListener() {{}},
          }});
        }}
        return elements.get(id);
      }}
      const scanButton = el("scan");
      scanButton.textContent = "Scan for models";
      const statusText = el("scan-status-text");
      const footer = el("last-updated");
      globalThis.window = globalThis;
      globalThis.navigator = {{ platform: "linux" }};
      globalThis.document = {{
        querySelector: (sel) => el(sel.slice(1)),
        createElement: () => el("created-" + elements.size),
      }};
      globalThis.fetch = async () => ({{
        ok: false,
        status: 503,
        json: async () => ({{ detail: "Found 1 new model(s), but could not save config: read-only filesystem" }}),
      }});
      for (const component of ["library.js", "measurements.js", "plugins.js", "integration.js"]) {{
        const path = {json.dumps(str(static / "dashboard"))} + "/" + component;
        (0, eval)(fs.readFileSync(path, "utf8"));
      }}
      const source = fs.readFileSync({json.dumps(str(app_js))}, "utf8");
      const cut = source.indexOf("// Dashboard event binding and bootstrap.");
      (0, eval)(source.slice(0, cut));
      scanModels().then(() => {{
        process.stdout.write(JSON.stringify({{ status: statusText.textContent, footer: footer.textContent, disabled: scanButton.disabled }}));
      }}).catch((err) => {{ console.error(err); process.exit(1); }});
    """
    completed = subprocess.run([node, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["status"].startswith(
        "Scan failed: Found 1 new model(s), but could not save config: read-only filesystem"
    )
    assert "could not save config: read-only filesystem" in result["footer"]
    assert result["disabled"] is False
