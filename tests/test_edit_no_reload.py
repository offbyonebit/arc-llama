"""Tests that model edits skip engine reload when launch command and env are unchanged."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig, load_config
from arc_llama.launcher import LaunchPlan
from arc_llama.router import Router
from arc_llama.server import create_app


def _make_config(tmp_path: Path) -> tuple[Config, Path]:
    model_path = tmp_path / "qwen.gguf"
    model_path.write_bytes(b"gguf")
    cfg = Config(
        paths=PathsConfig(llama_server="/usr/bin/llama-server", state_dir=str(tmp_path / "state")),
        server=ServerConfig(port=11437),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                name="Arc Pro B60",
                arch="battlemage",
                backend="vulkan",
                sycl_index=0,
                vram_mb=24576,
                enabled=True,
            )
        ],
        models=[
            ModelConfig(
                name="qwen",
                path=str(model_path),
                gpu_pci_slot="0000:03:00.0",
                port=18080,
                idle_unload_minutes=0,
                recipe={"ctx": 8192, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            )
        ],
    )
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


def _fake_build_plan(_cfg: Config, model: ModelConfig, gpu: GPUConfig, host: str = "127.0.0.1") -> LaunchPlan:
    recipe = model.recipe or {}
    argv = [
        "/usr/bin/llama-server",
        "-m",
        model.path,
        "--ctx-size",
        str(recipe.get("ctx", 4096)),
        "--cache-type-k",
        str(recipe.get("cache_type_k", "f16")),
        "--host",
        host,
        "--port",
        str(model.port),
    ]
    env = {"GGML_DEVICE": gpu.backend, **dict(model.env)}
    return LaunchPlan(
        argv=argv,
        env=env,
        backend_url=f"http://{host}:{model.port}",
        health_url=f"http://{host}:{model.port}/health",
        gpu_pci_slot=gpu.pci_slot,
        gpu_name=gpu.name,
    )


def _patch_router(monkeypatch) -> tuple[list[str], list[str]]:
    import arc_llama.router as router_mod

    rebuilds: list[str] = []
    reloads: list[str] = []
    orig_rebuild = Router.rebuild_model

    async def tracked_rebuild(self: Router, name: str, drain_seconds: float | None = None):
        rebuilds.append(name)
        return True, True

    async def fake_ensure_active(self: Router, name: str, **_kwargs):
        reloads.append(name)
        return None

    monkeypatch.setattr(router_mod, "build_plan", _fake_build_plan)
    monkeypatch.setattr(Router, "rebuild_model", tracked_rebuild)
    monkeypatch.setattr(Router, "ensure_active", fake_ensure_active)
    assert orig_rebuild is not tracked_rebuild
    return rebuilds, reloads


def test_idle_timer_only_edit_does_not_reload(monkeypatch, tmp_path: Path) -> None:
    cfg, cfg_path = _make_config(tmp_path)
    rebuilds, reloads = _patch_router(monkeypatch)
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/models/qwen/edit",
            json={"idle_unload_minutes": 15, "reload": True},
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["rebuilt"] is False
    assert data["stopped_running_instance"] is False
    assert data["reloading"] is False
    assert rebuilds == []
    assert reloads == []
    assert load_config(cfg_path).models[0].idle_unload_minutes == 15


def test_ctx_or_env_change_rebuilds_and_reloads(monkeypatch, tmp_path: Path) -> None:
    cfg, cfg_path = _make_config(tmp_path)
    rebuilds, _reloads = _patch_router(monkeypatch)
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        r_ctx = client.post(
            "/admin/models/qwen/edit",
            json={"ctx": 16384, "reload": True},
        )
        r_env = client.post(
            "/admin/models/qwen/edit",
            json={"env": {"FOO": "bar"}, "reload": True},
        )
        r_both = client.post(
            "/admin/models/qwen/edit",
            json={"idle_unload_minutes": 30, "ctx": 32768, "reload": True},
        )
    assert r_ctx.status_code == 200 and r_ctx.json()["rebuilt"] is True
    assert r_env.status_code == 200 and r_env.json()["rebuilt"] is True
    assert r_both.status_code == 200 and r_both.json()["rebuilt"] is True
    assert rebuilds == ["qwen", "qwen", "qwen"]
    saved = load_config(cfg_path).models[0]
    assert saved.idle_unload_minutes == 30
    assert saved.recipe["ctx"] == 32768
    assert saved.env == {"FOO": "bar"}


def test_same_ctx_value_does_not_reload(monkeypatch, tmp_path: Path) -> None:
    cfg, cfg_path = _make_config(tmp_path)
    rebuilds, reloads = _patch_router(monkeypatch)
    app = create_app(cfg, config_path=cfg_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/models/qwen/edit",
            json={"ctx": 8192, "reload": True},
        )
    assert resp.status_code == 200
    assert resp.json()["rebuilt"] is False
    assert resp.json()["reloading"] is False
    assert rebuilds == []
    assert reloads == []
