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

        # Manual /admin/load clears a prior reload_error.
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
