"""Tests for PG26: model edit reload outcomes, error tracking, and revert."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, load_config
from arc_llama.server import create_app


def _make_cfg(tmp_path: Path, *, recipe: dict[str, Any] | None = None) -> tuple[Config, Path]:
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF")
    cfg_path = tmp_path / "config.toml"
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="secret"),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="bmg-g21",
                vram_mb=24576,
                name="Arc B60",
            )
        ],
        models=[
            ModelConfig(
                name="m",
                path=str(model_file),
                gpu_pci_slot="0000:03:00.0",
                port=11438,
                display_name="Model M",
                recipe={} if recipe is None else dict(recipe),
            )
        ],
    )
    cfg.save(cfg_path)
    return cfg, cfg_path


def _headers() -> dict[str, str]:
    return {"Authorization": "Bearer secret"}


class _FakeSrv:
    def __init__(self, running: bool = True, ready: bool = True) -> None:
        self.is_running = running
        self.ready = ready
        self.process = None

    async def astop(self) -> None:
        self.is_running = False
        self.ready = False


def _wait_until(predicate: Any, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true in time")


def _model_status(client: TestClient, name: str = "m") -> dict[str, Any]:
    r = client.get("/admin/status", headers=_headers())
    assert r.status_code == 200, r.text
    for item in r.json()["models"]:
        if item["name"] == name:
            return item
    raise AssertionError(f"model {name!r} missing from /admin/status")


def test_failed_reload_twice_and_revert_restores_empty_recipe_on_disk(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path, recipe={})
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv
        calls: list[dict[str, Any]] = []
        fail_msg: list[str | None] = ["Out of GPU memory"]

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def fake_ensure_active(name: str) -> tuple[ModelConfig, _FakeSrv]:
            calls.append(dict(cfg.find_model(name).recipe))
            await asyncio.sleep(0.01)
            if fail_msg[0] is not None:
                raise RuntimeError(fail_msg[0])
            srv.is_running = True
            srv.ready = True
            return cfg.find_model(name), srv

        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=fake_ensure_active),
        ):
            # Edit 1 on loaded model with empty recipe fails reload.
            r1 = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={
                    "ctx": 131072,
                    "cache_type_k": "f16",
                    "cache_type_v": "f16",
                    "parallel": 4,
                    "reload": True,
                },
            )
            assert r1.status_code == 200, r1.text
            assert r1.json()["reloading"] is True
            _wait_until(lambda: not app.state.model_reloading)

            st1 = _model_status(client)
            assert st1["reloading"] is False
            assert st1["reload_error"] == "Out of GPU memory"
            assert st1["can_revert_settings"] is True
            assert len(calls) == 1

            # Edit 2 while model is stopped after failed Edit 1 still reloads and
            # preserves the original empty recipe as last-good settings.
            fail_msg[0] = "Context too large"
            r2 = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 98304, "reload": True},
            )
            assert r2.status_code == 200, r2.text
            assert r2.json()["reloading"] is True
            _wait_until(lambda: not app.state.model_reloading)

            st2 = _model_status(client)
            assert st2["reloading"] is False
            assert st2["reload_error"] == "Context too large"
            assert st2["can_revert_settings"] is True
            assert app.state.model_last_good_settings["m"]["recipe"] == {}
            assert len(calls) == 2

            # Revert restores exact empty recipe on disk and reloads cleanly.
            fail_msg[0] = None
            rev = client.post("/admin/models/m/revert", headers=_headers())
            assert rev.status_code == 200, rev.text
            assert rev.json()["reverted"] is True
            assert rev.json()["reloading"] is True
            assert rev.json()["recipe"] == {}
            _wait_until(lambda: not app.state.model_reloading)

            disk = load_config(cfg_path)
            assert disk.find_model("m") is not None
            assert disk.find_model("m").recipe == {}
            st3 = _model_status(client)
            assert st3["loaded"] is True
            assert st3["reloading"] is False
            assert st3["reload_error"] is None
            assert st3["can_revert_settings"] is False
            assert calls[-1] == {}


def test_reload_success_manual_load_and_revert_guards(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        # Revert requires admin token and returns 404 when nothing is saved.
        assert client.post("/admin/models/m/revert").status_code in (401, 403)
        assert client.post("/admin/models/missing/revert", headers=_headers()).status_code == 404
        assert client.post("/admin/models/m/revert", headers=_headers()).status_code == 404

        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def ok_load(name: str) -> tuple[ModelConfig, _FakeSrv]:
            srv.is_running = True
            srv.ready = True
            return cfg.find_model(name), srv

        async def bad_load(name: str) -> tuple[ModelConfig, _FakeSrv]:
            raise RuntimeError("boom")

        # SV24: unchanged edit when no reload failed still skips rebuild/reload.
        with patch.object(rt, "rebuild_model", side_effect=fake_rebuild) as reb:
            r_same = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 16384, "reload": True},
            )
            assert r_same.status_code == 200
            assert r_same.json()["reloading"] is False
            reb.assert_not_called()

        # Successful edit reload clears reloading and last_good.
        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=ok_load),
        ):
            r_ok = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 32768, "reload": True},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["reloading"] is True
            _wait_until(lambda: not app.state.model_reloading)
            st = _model_status(client)
            assert st["loaded"] is True
            assert st["reload_error"] is None
            assert st["can_revert_settings"] is False

        # Set up a failed reload error so we can test unchanged retry.
        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=bad_load),
        ):
            client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 65536, "reload": True})
            _wait_until(lambda: not app.state.model_reloading)
            assert _model_status(client)["reload_error"] == "boom"

        # Unchanged edit after failed reload with reload=True retries loading.
        with patch.object(rt, "ensure_active", side_effect=ok_load):
            r_retry = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 65536, "reload": True},
            )
            assert r_retry.status_code == 200
            assert r_retry.json()["reloading"] is True
            _wait_until(lambda: not app.state.model_reloading)
            assert _model_status(client)["reload_error"] is None

        # Failed reload followed by OSError on revert preserves saved settings and last_good.
        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=bad_load),
        ):
            client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 49152, "reload": True})
            _wait_until(lambda: not app.state.model_reloading)

        with patch.object(Config, "save", side_effect=OSError("disk full")):
            r_fail_rev = client.post("/admin/models/m/revert", headers=_headers())
            assert r_fail_rev.status_code == 500
        assert cfg.find_model("m").recipe["ctx"] == 49152
        assert "m" in app.state.model_last_good_settings

        # Manual /admin/load clears reload_error and last_good.
        with patch.object(rt, "ensure_active", side_effect=ok_load):
            r_load = client.post("/admin/load/m", headers=_headers())
            assert r_load.status_code == 200
            assert r_load.json()["loaded"] is True
        st_after = _model_status(client)
        assert st_after["reload_error"] is None
        assert st_after["can_revert_settings"] is False


def test_startup_failure_error_capped_and_status_clears_on_chat_load(tmp_path: Path) -> None:
    from arc_llama.failures import StartupFailureError

    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    app = create_app(cfg, config_path=cfg_path)
    long_msg = "VRAM allocation failed: " + ("x" * 600)
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def startup_fail(name: str) -> tuple[ModelConfig, _FakeSrv]:
            raise StartupFailureError("oom", long_msg, "Lower context size")

        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=startup_fail),
        ):
            r = client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 65536, "reload": True})
            assert r.status_code == 200
            _wait_until(lambda: not app.state.model_reloading)

        st = _model_status(client)
        assert st["reload_error"] is not None
        assert st["reload_error"].startswith("VRAM allocation failed: ")
        assert st["reload_error"].endswith("...")
        assert len(st["reload_error"]) == 500
        assert st["can_revert_settings"] is True

        # Simulating a chat request loading the model outside /admin/load clears reload state on /admin/status.
        srv.is_running = True
        srv.ready = True
        st_cleared = _model_status(client)
        assert st_cleared["loaded"] is True
        assert st_cleared["reload_error"] is None
        assert st_cleared["can_revert_settings"] is False


def test_persist_false_and_non_reload_edit_semantics(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def bad_load(name: str) -> tuple[ModelConfig, _FakeSrv]:
            raise RuntimeError("oom")

        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=bad_load),
        ):
            client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 65536, "reload": True})
            _wait_until(lambda: not app.state.model_reloading)

        assert _model_status(client)["reload_error"] == "oom"
        assert _model_status(client)["can_revert_settings"] is True

        # persist=False trial edit leaves reload_error and last_good_settings intact.
        with patch.object(rt, "rebuild_model", side_effect=fake_rebuild):
            r_trial = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 32768, "persist": False},
            )
            assert r_trial.status_code == 200
            assert r_trial.json()["reloading"] is False
        st_trial = _model_status(client)
        assert st_trial["reload_error"] == "oom"
        assert st_trial["can_revert_settings"] is True

        # Non-reload persisted edit clears reload_error and last_good_settings -> revert returns 404.
        with patch.object(rt, "rebuild_model", side_effect=fake_rebuild):
            r_noreload = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={"ctx": 24576, "reload": False},
            )
            assert r_noreload.status_code == 200
            assert r_noreload.json()["reloading"] is False
        st_nr = _model_status(client)
        assert st_nr["reload_error"] is None
        assert st_nr["can_revert_settings"] is False
        assert client.post("/admin/models/m/revert", headers=_headers()).status_code == 404


def test_concurrent_edit_mid_reload_and_gen_guards(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv
        gen1_release: asyncio.Event | None = None
        gen2_release: asyncio.Event | None = None
        gen1_started = asyncio.Event()
        gen2_started = asyncio.Event()
        attempt = 0

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def staged_load(name: str) -> tuple[ModelConfig, _FakeSrv]:
            nonlocal attempt, gen1_release, gen2_release
            attempt += 1
            if attempt == 1:
                gen1_release = asyncio.Event()
                gen1_started.set()
                await gen1_release.wait()
                raise RuntimeError("stale gen1 failure")
            gen2_release = asyncio.Event()
            gen2_started.set()
            await gen2_release.wait()
            srv.is_running = True
            srv.ready = True
            return cfg.find_model(name), srv

        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=staged_load),
        ):
            r1 = client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 32768, "reload": True})
            assert r1.status_code == 200 and r1.json()["reloading"] is True
            _wait_until(lambda: attempt == 1)

            # Second edit while gen 1 is reloading replaces it, preserves original last_good, and still reloads.
            r2 = client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 49152, "reload": True})
            assert r2.status_code == 200 and r2.json()["reloading"] is True
            assert app.state.model_last_good_settings["m"]["recipe"] == {"ctx": 16384}

            portal = client.portal
            assert portal is not None
            try:
                _wait_until(lambda: attempt == 2 and gen2_release is not None)
                assert gen2_release is not None
                portal.call(gen2_release.set)
                _wait_until(lambda: "m" not in app.state.model_reloading)
            finally:
                if gen2_release is not None:
                    portal.call(gen2_release.set)

            # Release stale gen 1 failure; it must NOT overwrite gen 2 success state.
            assert gen1_release is not None
            portal.call(gen1_release.set)
            time.sleep(0.05)

            st = _model_status(client)
            assert st["loaded"] is True
            assert st["reloading"] is False
            assert st["reload_error"] is None
            assert st["can_revert_settings"] is False


def test_revert_non_recipe_fields_rebuilt_false_and_concurrent_revert(tmp_path: Path) -> None:
    import concurrent.futures

    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    m = cfg.find_model("m")
    assert m is not None
    m.kv_class = "moe_a3b"
    m.env = {"KEEP_ME": "1"}
    m.idle_unload_minutes = 15
    m.llama_server = "/bin/llama-old"
    cfg.save(cfg_path)

    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=True, ready=True)
        rt._servers["m"] = srv

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            was_running = srv.is_running
            srv.is_running = False
            srv.ready = False
            return True, was_running

        async def bad_load(name: str) -> tuple[ModelConfig, _FakeSrv]:
            raise RuntimeError("bad non-recipe")

        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=bad_load),
        ):
            r_edit = client.post(
                "/admin/models/m/edit",
                headers=_headers(),
                json={
                    "kv_class": "default",
                    "env": {"NEW_VAR": "2"},
                    "idle_unload_minutes": 0,
                    "llama_server": "/bin/llama-new",
                    "reload": True,
                },
            )
            assert r_edit.status_code == 200
            _wait_until(lambda: not app.state.model_reloading)

        # Concurrent revert calls: lock guarantees exactly one 200 and one 404.
        async def slow_rebuild(name: str) -> tuple[bool, bool]:
            await asyncio.sleep(0.05)
            return False, False

        with patch.object(rt, "rebuild_model", side_effect=slow_rebuild):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(client.post, "/admin/models/m/revert", headers=_headers())
                f2 = pool.submit(client.post, "/admin/models/m/revert", headers=_headers())
                res = [f1.result(), f2.result()]

        statuses = sorted(r.status_code for r in res)
        assert statuses == [200, 404], [r.text for r in res]
        ok_resp = next(r for r in res if r.status_code == 200).json()
        # rebuilt=False must clear model_reloading and return reloading=False.
        assert ok_resp["reloading"] is False
        assert ok_resp["rebuilt"] is False
        assert "m" not in app.state.model_reloading
        assert ok_resp["kv_class"] == "moe_a3b"
        assert ok_resp["env"] == {"KEEP_ME": "1"}
        assert ok_resp["idle_unload_minutes"] == 15
        assert ok_resp["llama_server"] == "/bin/llama-old"
        disk = load_config(cfg_path).find_model("m")
        assert disk is not None
        assert disk.kv_class == "moe_a3b"
        assert disk.env == {"KEEP_ME": "1"}
        assert disk.idle_unload_minutes == 15
        assert disk.llama_server == "/bin/llama-old"


def test_admin_load_gen_guard_and_shutdown_cancels_reload_tasks(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path, recipe={"ctx": 16384})
    app = create_app(cfg, config_path=cfg_path)
    canceled = False
    with TestClient(app) as client:
        rt = app.state.router
        srv = _FakeSrv(running=False, ready=False)
        rt._servers["m"] = srv

        app.state.model_reload_errors["m"] = "old error"
        app.state.model_last_good_settings["m"] = {"recipe": {"ctx": 8192}}

        async def load_with_concurrent_edit(name: str) -> tuple[ModelConfig, _FakeSrv]:
            # Simulate a newer edit bumping gen while /admin/load is awaiting ensure_active.
            app.state.model_reload_gen["m"] = app.state.model_reload_gen.get("m", 0) + 1
            app.state.model_reload_errors["m"] = "newer error"
            app.state.model_reloading.add("m")
            srv.is_running = True
            srv.ready = True
            return cfg.find_model(name), srv

        with patch.object(rt, "ensure_active", side_effect=load_with_concurrent_edit):
            r = client.post("/admin/load/m", headers=_headers())
            assert r.status_code == 200
            assert r.json()["loaded"] is True

        # Newer generation's reload state must NOT have been wiped by the stale /admin/load.
        assert app.state.model_reload_errors.get("m") == "newer error"
        assert "m" in app.state.model_last_good_settings
        assert "m" in app.state.model_reloading

        # Schedule a long-running reload task and confirm shutdown cancels it promptly.
        async def never_finishes(name: str) -> tuple[ModelConfig, _FakeSrv]:
            nonlocal canceled
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                canceled = True
                raise
            return cfg.find_model(name), srv

        async def fake_rebuild(name: str) -> tuple[bool, bool]:
            return True, True

        srv.is_running = True
        srv.ready = True
        app.state.model_reload_errors.clear()
        app.state.model_reloading.clear()
        with (
            patch.object(rt, "rebuild_model", side_effect=fake_rebuild),
            patch.object(rt, "ensure_active", side_effect=never_finishes),
        ):
            r_hang = client.post("/admin/models/m/edit", headers=_headers(), json={"ctx": 32768, "reload": True})
            assert r_hang.status_code == 200 and r_hang.json()["reloading"] is True
            _wait_until(lambda: len(app.state.reload_tasks) == 1)
    assert canceled is True
    assert not app.state.reload_tasks
