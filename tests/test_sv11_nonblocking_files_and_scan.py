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
                assert "Found 1 new model(s), but could not save config" in detail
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


def test_probe_model_file_expands_tilde_for_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    model_file = tmp_path / "home-model.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 1020)
    info = server_mod._probe_model_file("~/home-model.gguf", include_size=True)
    assert info.exists is True
    assert info.size_bytes == 1024


def test_template_cache_compat_wrappers_do_not_mask_internal_type_error():
    def bad_get(_path: str, *, pre_stat: Any = None) -> None:
        raise TypeError("pre_stat must be a tuple")

    class _BadCache:
        def schedule_refresh(self, _paths: Any, *, pre_stats: Any = None) -> None:
            raise TypeError("pre_stats must be a mapping")

    with pytest.raises(TypeError, match="pre_stat must be a tuple"):
        server_mod._call_template_cache_get(bad_get, "/m.gguf", ("/m.gguf", 1, 2))
    with pytest.raises(TypeError, match="pre_stats must be a mapping"):
        server_mod._call_template_cache_schedule(_BadCache(), "/m.gguf", ("/m.gguf", 1, 2))

    # Legacy positional-only monkeypatches still work.
    assert server_mod._call_template_cache_get(lambda p: f"legacy:{p}", "/m.gguf", ("/m.gguf", 1, 2)) == "legacy:/m.gguf"
    seen: list[str] = []

    class _LegacyCache:
        def schedule_refresh(self, paths: Any) -> None:
            seen.extend(paths)

    server_mod._call_template_cache_schedule(_LegacyCache(), "/m.gguf", ("/m.gguf", 1, 2))
    assert seen == ["/m.gguf"]


def test_file_cache_preserves_size_and_respects_invalidate_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_file = tmp_path / "gen.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 2044)
    stat_tuple = template_caps_mod.stat_key(model_file)
    assert stat_tuple is not None
    cache = server_mod._ModelFileInfoCache(ttl_seconds=5.0)
    clock = [100.0]
    monkeypatch.setattr(server_mod.time, "monotonic", lambda: clock[0])

    # Seed entry with size_bytes.
    seeded = cache.get(str(model_file), include_size=True)
    assert seeded.size_bytes == 2048

    # Bypass get_cached() to exercise the merge branch preserving unexpired size_bytes.
    orig_get_cached = cache.get_cached
    monkeypatch.setattr(cache, "get_cached", lambda *_a, **_kw: None)
    merged = cache.get(str(model_file), include_size=False)
    assert merged.size_bytes == 2048
    monkeypatch.setattr(cache, "get_cached", orig_get_cached)

    # An in-flight probe overlapping invalidate() must not repopulate stale data.
    entered = threading.Event()
    release = threading.Event()

    def blocking_probe(_path: str, *, include_size: bool = False):
        entered.set()
        release.wait(2.0)
        return server_mod._ModelFileInfo(exists=True, mtime=1, size_bytes=999, stat_key=stat_tuple)

    monkeypatch.setattr(server_mod, "_probe_model_file", blocking_probe)
    cache.invalidate()
    result_box: list[Any] = []
    worker = threading.Thread(target=lambda: result_box.append(cache.get(str(model_file), include_size=True)))
    worker.start()
    assert entered.wait(2.0)
    cache.invalidate()
    release.set()
    worker.join(2.0)
    assert result_box[0].size_bytes == 999
    assert cache.get_cached(str(model_file), include_size=True) is None


def test_admin_scan_isolates_uncommitted_models_and_serializes_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, cfg, app = _make_app(tmp_path, monkeypatch)
    new_file = tmp_path / "staged.gguf"
    new_file.write_bytes(b"GGUF")
    active = 0
    max_active = 0
    save_entered = threading.Event()
    allow_save = threading.Event()
    orig_save = Config.save

    def fake_discover(_c: Config) -> list[Path]:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        time.sleep(0.15)
        active -= 1
        return [new_file]

    def fake_register(c: Config, _found: list[Path]) -> list[ModelConfig]:
        if any(m.name == "staged" for m in c.models):
            return []
        added = ModelConfig(
            name="staged",
            path=str(new_file),
            port=18091,
            gpu_pci_slot=GPU.pci_slot,
            recipe={"ctx": 4096},
        )
        c.models.append(added)
        return [added]

    def slow_save(self: Config, path: Path | None = None) -> None:
        save_entered.set()
        allow_save.wait(2.0)
        orig_save(self, path)

    monkeypatch.setattr(models_mod, "discover_ggufs", fake_discover)
    monkeypatch.setattr(models_mod, "register_discovered", fake_register)
    monkeypatch.setattr(Config, "save", slow_save)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                t1 = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                t2 = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                assert await asyncio.to_thread(save_entered.wait, 2.0)
                # While save is still running in the worker thread, readers must not see "staged".
                mid_models = (await client.get("/v1/models", headers=AUTH)).json()["data"]
                assert mid_models == []
                assert cfg.models == []
                allow_save.set()
                r1, r2 = await asyncio.gather(t1, t2)

        assert max_active == 1
        assert r1.status_code == r2.status_code == 200
        assert sorted([r1.json()["added"], r2.json()["added"]]) == [[], ["staged"]]
        assert [m.name for m in cfg.models] == ["staged"]

    asyncio.run(run())


def test_admin_scan_midway_register_failure_leaves_config_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _, cfg, app = _make_app(tmp_path, monkeypatch)

    def partial_fail_register(c: Config, _found: list[Path]) -> list[ModelConfig]:
        c.models.append(
            ModelConfig(
                name="halfway",
                path="/tmp/halfway.gguf",
                port=18092,
                gpu_pci_slot=GPU.pci_slot,
                recipe={"ctx": 4096},
            )
        )
        raise ValueError("bad metadata")

    monkeypatch.setattr(models_mod, "discover_ggufs", lambda _c: [tmp_path / "halfway.gguf"])
    monkeypatch.setattr(models_mod, "register_discovered", partial_fail_register)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post("/admin/scan", headers=AUTH)
        assert resp.status_code == 400
        assert cfg.models == []

    asyncio.run(run())


def test_schedule_refresh_skips_stat_key_for_none_pre_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache = TemplateCapsCache(tmp_path / "state")
    missing = str(tmp_path / "missing.gguf")
    monkeypatch.setattr(
        template_caps_mod,
        "stat_key",
        lambda _p: (_ for _ in ()).throw(AssertionError("stat_key must not be called")),
    )

    async def run() -> None:
        cache.schedule_refresh([missing], pre_stats={missing: None})

    asyncio.run(run())


def test_scan_models_ui_falls_back_to_http_status_on_non_json_error():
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
            id, disabled: false, textContent: "", hidden: true, innerHTML: "", className: "",
            attributes: {{}}, classList: {{ toggle() {{}}, add() {{}}, remove() {{}} }},
            setAttribute(name, value) {{ this.attributes[name] = value; }},
            removeAttribute(name) {{ delete this.attributes[name]; }},
            querySelector() {{ return el(id + "-child-" + elements.size); }},
            replaceChildren() {{}}, append() {{}}, appendChild() {{}}, addEventListener() {{}},
          }});
        }}
        return elements.get(id);
      }}
      const scanButton = el("scan");
      scanButton.textContent = "Scan for models";
      const statusText = el("scan-status-text");
      globalThis.window = globalThis;
      globalThis.navigator = {{ platform: "linux" }};
      globalThis.document = {{ querySelector: (sel) => el(sel.slice(1)), createElement: () => el("created-" + elements.size) }};
      globalThis.fetch = async () => ({{
        ok: false,
        status: 502,
        json: async () => {{ throw new SyntaxError("Unexpected token"); }},
      }});
      for (const component of ["library.js", "measurements.js", "plugins.js", "integration.js"]) {{
        (0, eval)(fs.readFileSync({json.dumps(str(static / "dashboard"))} + "/" + component, "utf8"));
      }}
      const source = fs.readFileSync({json.dumps(str(app_js))}, "utf8");
      (0, eval)(source.slice(0, source.indexOf("// Dashboard event binding and bootstrap.")));
      scanModels().then(() => {{
        process.stdout.write(JSON.stringify({{ status: statusText.textContent, disabled: scanButton.disabled }}));
      }}).catch((err) => {{ console.error(err); process.exit(1); }});
    """
    completed = subprocess.run([node, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["status"].startswith("Scan failed: HTTP 502")
    assert result["disabled"] is False


def test_admin_scan_preserves_concurrent_paths_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from arc_llama.config import load_config

    cfg_path, cfg, app = _make_app(tmp_path, monkeypatch)
    extra = str(tmp_path / "extra-models")
    disk_cfg = load_config(cfg_path)
    disk_cfg.paths.scan_paths.append(extra)
    disk_cfg.save(cfg_path)

    entered = threading.Event()
    release = threading.Event()

    def paused_discover(_c: Config) -> list[Path]:
        entered.set()
        release.wait(2.0)
        return []

    monkeypatch.setattr(models_mod, "discover_ggufs", paused_discover)
    monkeypatch.setattr(models_mod, "register_discovered", lambda _c, _f: [])

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                scan_task = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                assert await asyncio.to_thread(entered.wait, 2.0)
                # Simulate /admin/runtime/rollback updating paths.llama_server concurrently.
                cfg.paths.llama_server = "/rolled-back/llama-server"
                release.set()
                resp = await scan_task

        assert resp.status_code == 200
        assert cfg.paths.llama_server == "/rolled-back/llama-server"
        assert cfg.paths.scan_paths == [extra]
        if cfg.disk_base is not None:
            assert cfg.disk_base["paths"]["scan_paths"] == [extra]

    asyncio.run(run())


def test_admin_scan_reconciles_concurrent_registration_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    dup_file = tmp_path / "dup.gguf"
    dup_file.write_bytes(b"GGUF")
    unique_file = tmp_path / "shared-name.gguf"
    unique_file.write_bytes(b"GGUF")
    other_file = tmp_path / "other.gguf"
    other_file.write_bytes(b"GGUF")

    cfg_path, cfg, app = _make_app(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def paused_discover(_c: Config) -> list[Path]:
        entered.set()
        release.wait(2.0)
        return [dup_file, unique_file]

    def fake_register(c: Config, _found: list[Path]) -> list[ModelConfig]:
        added = [
            ModelConfig(
                name="dup",
                path=str(dup_file),
                port=18080,
                gpu_pci_slot=GPU.pci_slot,
                recipe={"ctx": 4096},
            ),
            ModelConfig(
                name="shared-name",
                path=str(unique_file),
                port=18081,
                gpu_pci_slot=GPU.pci_slot,
                recipe={"ctx": 4096},
            ),
        ]
        c.models.extend(added)
        return added

    monkeypatch.setattr(models_mod, "discover_ggufs", paused_discover)
    monkeypatch.setattr(models_mod, "register_discovered", fake_register)

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                scan_task = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                assert await asyncio.to_thread(entered.wait, 2.0)
                # Concurrently register (1) same file via ~/dup.gguf under a different name
                # and (2) a different file colliding on name "shared-name" and port 18081.
                concurrent_dup = ModelConfig(
                    name="dup-tilde",
                    path="~/dup.gguf",
                    port=18095,
                    gpu_pci_slot=GPU.pci_slot,
                    recipe={"ctx": 4096},
                )
                concurrent_clash = ModelConfig(
                    name="shared-name",
                    path=str(other_file),
                    port=18081,
                    gpu_pci_slot=GPU.pci_slot,
                    recipe={"ctx": 4096},
                )
                cfg.models.extend([concurrent_dup, concurrent_clash])
                await asyncio.to_thread(cfg.save, cfg_path)
                release.set()
                resp = await scan_task

        assert resp.status_code == 200
        body = resp.json()
        assert body["found"] == 2
        assert len(body["added"]) == 1
        new_name = body["added"][0]
        assert new_name != "shared-name"
        assert new_name not in ("dup", "dup-tilde")

        by_name = {m.name: m for m in cfg.models}
        assert set(by_name) == {"dup-tilde", "shared-name", new_name}
        assert by_name["shared-name"].path == str(other_file)
        assert by_name["shared-name"].port == 18081
        assert by_name[new_name].path == str(unique_file)
        assert by_name[new_name].port != 18081
        assert len({m.port for m in cfg.models}) == 3

        from arc_llama.config import load_config

        reloaded = {m.name: m for m in load_config(cfg_path).models}
        assert set(reloaded) == {"dup-tilde", "shared-name", new_name}
        assert reloaded["shared-name"].path == str(other_file)
        assert reloaded[new_name].path == str(unique_file)

    asyncio.run(run())


def test_admin_scan_save_serializes_with_reload_without_blocking_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_path, cfg, app = _make_app(tmp_path, monkeypatch)
    new_file = tmp_path / "serialized.gguf"
    new_file.write_bytes(b"GGUF")
    save_entered = threading.Event()
    allow_save = threading.Event()
    reload_done = False
    orig_save = Config.save

    def fake_register(c: Config, _found: list[Path]) -> list[ModelConfig]:
        added = ModelConfig(
            name="serialized",
            path=str(new_file),
            port=18098,
            gpu_pci_slot=GPU.pci_slot,
            recipe={"ctx": 4096},
        )
        c.models.append(added)
        return [added]

    def paused_save(self: Config, path: Path | None = None) -> None:
        save_entered.set()
        allow_save.wait(2.0)
        orig_save(self, path)

    monkeypatch.setattr(models_mod, "discover_ggufs", lambda _c: [new_file])
    monkeypatch.setattr(models_mod, "register_discovered", fake_register)
    monkeypatch.setattr(Config, "save", paused_save)

    async def run() -> None:
        nonlocal reload_done
        async with app.router.lifespan_context(app):
            await _wait_started(app)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                scan_task = asyncio.create_task(client.post("/admin/scan", headers=AUTH))
                assert await asyncio.to_thread(save_entered.wait, 2.0)

                async def _reload() -> httpx.Response:
                    nonlocal reload_done
                    res = await client.post("/admin/models/reload", headers=AUTH)
                    reload_done = True
                    return res

                reload_task = asyncio.create_task(_reload())
                await asyncio.sleep(0.05)
                assert not reload_done

                t0 = time.monotonic()
                health = await client.get("/health")
                health_elapsed = time.monotonic() - t0
                assert health.status_code == 200
                assert health_elapsed < 0.5
                assert not reload_done

                allow_save.set()
                scan_resp, reload_resp = await asyncio.gather(scan_task, reload_task)

        assert scan_resp.status_code == 200
        assert scan_resp.json() == {"found": 1, "added": ["serialized"]}
        assert reload_resp.status_code == 200
        assert reload_resp.json() == {"added": []}
        from arc_llama.config import load_config

        assert [m.name for m in cfg.models] == ["serialized"]
        assert [m.name for m in load_config(cfg_path).models] == ["serialized"]

    asyncio.run(run())
