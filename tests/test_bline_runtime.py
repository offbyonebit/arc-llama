"""Unit tests for B-Line engine backend (PR 1: config, runtime, launcher, auth)."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from arc_llama.bline_runtime import (
    DEFAULT_BLINE_IMAGE,
    build_bline_launch_plan,
    check_bline_preflight,
    recommend_bline_models,
    redact_secret_argv,
)
from arc_llama.config import (
    BLineConfig,
    Config,
    GPUConfig,
    ModelConfig,
    load_config,
)
from arc_llama.launcher import LaunchPlan, LlamaServer, build_plan


def _gpu(vram_mb: int = 24382, sycl_index: int = 0) -> GPUConfig:
    return GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=sycl_index,
        arch="battlemage",
        vram_mb=vram_mb,
        enabled=True,
        name="Intel Arc Pro B60",
        backend="sycl",
    )


def _bline_model(tmp_path: Path, **overrides: object) -> ModelConfig:
    model_dir = tmp_path / "qwen4-pack"
    model_dir.mkdir(exist_ok=True)
    drafter_dir = tmp_path / "dblaze-v4"
    drafter_dir.mkdir(exist_ok=True)
    kwargs: dict[str, object] = {
        "name": "qwen4-bline",
        "path": str(model_dir),
        "port": 18090,
        "gpu_pci_slot": "0000:03:00.0",
        "engine": "bline",
        "drafter_path": str(drafter_dir),
        "bline_preset": "qwen4-35b-a3b-24gb",
    }
    kwargs.update(overrides)
    return ModelConfig(**kwargs)  # type: ignore[arg-type]


class TestBLineConfig:
    def test_defaults_omitted_from_toml_dict(self) -> None:
        cfg = Config(
            gpus=[_gpu()],
            models=[
                ModelConfig(
                    name="regular-gguf",
                    path="/models/foo.gguf",
                    port=18080,
                    gpu_pci_slot="0000:03:00.0",
                )
            ],
        )
        d = cfg.to_toml_dict()
        assert "bline" not in d
        assert "engine" not in d["models"][0]
        assert "drafter_path" not in d["models"][0]
        assert "bline_preset" not in d["models"][0]

    def test_bline_round_trip(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "config.toml"
        cfg = Config(
            bline=BLineConfig(mode="docker", image="ghcr.io/nxtlvlyt/b-line:v1.5.12"),
            gpus=[_gpu()],
            models=[_bline_model(tmp_path)],
        )
        cfg.save(cfg_path)
        loaded = load_config(cfg_path)
        assert loaded.bline.mode == "docker"
        assert loaded.bline.image == "ghcr.io/nxtlvlyt/b-line:v1.5.12"
        m = loaded.models[0]
        assert m.engine == "bline"
        assert m.drafter_path == str(tmp_path / "dblaze-v4")
        assert m.bline_preset == "qwen4-35b-a3b-24gb"

    def test_invalid_bline_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="bline.mode"):
            BLineConfig(mode="bogus")

    def test_invalid_bline_image_raises(self) -> None:
        with pytest.raises(ValueError, match="bline.image"):
            BLineConfig(image="   ")
        with pytest.raises(ValueError, match="bline.image"):
            BLineConfig(image="bad\nimage")

    def test_invalid_model_engine_raises(self) -> None:
        with pytest.raises(ValueError, match="model.engine"):
            ModelConfig(
                name="bad",
                path="/models/foo.gguf",
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                engine="unknown",
            )


class TestBLineCatalogAndPreflight:
    def test_recommend_bline_models_filters_by_vram(self) -> None:
        ids_12 = [e.id for e in recommend_bline_models(12288)]
        ids_24 = [e.id for e in recommend_bline_models(24382)]
        ids_32 = [e.id for e in recommend_bline_models(32768)]
        assert "bline-mini-b580" in ids_12
        assert "qwen4-35b-a3b-24gb" not in ids_12
        assert "qwen4-35b-a3b-24gb" in ids_24
        assert "muse-glimmer-1.5-30b" not in ids_24
        assert "muse-glimmer-1.5-30b" in ids_32
        assert "hy4.1-flash-32gb" in ids_32

    def test_preflight_linux_docker_ready(self) -> None:
        cfg = Config()
        res = check_bline_preflight(
            cfg,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.ready is True
        assert res.resolved_mode == "docker"
        assert res.reasons == []

    def test_preflight_linux_native_fallback(self) -> None:
        cfg = Config()
        res = check_bline_preflight(
            cfg,
            which=lambda name: "/usr/local/bin/bline-server" if name == "bline-server" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.ready is True
        assert res.resolved_mode == "native"

    def test_preflight_linux_missing_dri(self) -> None:
        cfg = Config()
        res = check_bline_preflight(
            cfg,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=False,
        )
        assert res.ready is False
        assert any("/dev/dri" in r for r in res.reasons)

    def test_preflight_windows_guides_to_wsl2(self) -> None:
        cfg = Config()
        res = check_bline_preflight(
            cfg,
            which=lambda _name: None,
            platform_name="win32",
            dri_exists=False,
        )
        assert res.ready is False
        assert res.resolved_mode == "none"
        assert any("WSL2" in r for r in res.reasons)


class TestBLineLaunchPlan:
    def test_docker_plan_hardening_mounts_and_stop_argv(self, tmp_path: Path) -> None:
        cfg = Config(gpus=[_gpu()])
        cfg.paths.state_dir = str(tmp_path / "state")
        model = _bline_model(tmp_path)
        plan = build_bline_launch_plan(
            cfg,
            model,
            _gpu(),
            auth_token="super-secret-token",
            container_name="arc-test-bline",
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            dri_gids=[992, 44],
            host_total_gib=31.3,
        )
        assert plan.argv[0] == "/usr/bin/docker"
        assert "--cap-drop" in plan.argv and "ALL" in plan.argv
        assert "no-new-privileges:true" in plan.argv
        assert "--ulimit" in plan.argv and "memlock=-1" in plan.argv
        assert "--device" in plan.argv and "/dev/dri" in plan.argv
        assert "--group-add" in plan.argv and "992" in plan.argv and "44" in plan.argv
        assert f"127.0.0.1:{model.port}:{model.port}" in plan.argv
        assert "XEN_HOST=0.0.0.0" in plan.argv
        assert f"XEN_SERVED_NAME={model.name}" in plan.argv
        assert "HOME=/models" in plan.argv
        assert f"{model.path}:/models/models/qwen4-35b-a3b-w4:ro" in plan.argv
        assert "XEN_MODEL=/models/models/qwen4-35b-a3b-w4" in plan.argv
        assert f"{model.drafter_path}:/models/drafter:ro" in plan.argv
        assert "XEN_DRAFTER=1" in plan.argv
        assert "XEN_DRAFTER_MODEL=/models/drafter" in plan.argv
        assert "XEN_MODEL_ENV=qwen4-35b-a3b-24gb" in plan.argv
        assert "XEN_Q38_TP=1" in plan.argv
        assert "XEN_TP=1" in plan.argv
        assert "XEN_PLE_RESIDENT=0" in plan.argv
        assert "XEN_PREFIX_CACHE_GIB=3" in plan.argv
        # Secret must be mounted as a mode-0600 file, never passed in argv.
        assert not any("super-secret-token" in tok for tok in plan.argv)
        assert plan.cleanup_paths and plan.cleanup_paths[0].exists()
        assert (plan.cleanup_paths[0].stat().st_mode & 0o777) == 0o600
        assert plan.cleanup_paths[0].read_text(encoding="utf-8") == "super-secret-token"
        assert f"{plan.cleanup_paths[0]}:/run/xen/api-key:ro" in plan.argv
        assert plan.argv[-4:] == [
            DEFAULT_BLINE_IMAGE,
            "scripts/start-server.sh",
            "--api-key-file",
            "/run/xen/api-key",
        ]
        assert plan.auth_token == "super-secret-token"
        assert plan.accept_empty_health is True
        assert plan.backend_url == f"http://127.0.0.1:{model.port}"
        assert plan.health_url == f"http://127.0.0.1:{model.port}/health"
        assert plan.stop_argv == ["/usr/bin/docker", "stop", "-t", "10", "arc-test-bline"]

    def test_native_plan_and_build_plan_dispatch(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = Config(bline=BLineConfig(mode="native", binary="/opt/bline/bline-server"), gpus=[_gpu()])
        cfg.paths.state_dir = str(tmp_path / "state")
        model = _bline_model(tmp_path)
        monkeypatch.setattr(
            "arc_llama.bline_runtime.shutil.which",
            lambda name: "/opt/bline/bline-server" if "bline-server" in name else None,
        )
        plan = build_plan(cfg, model, _gpu())
        assert plan.argv[0] == "/opt/bline/bline-server"
        assert "--served-model-name" in plan.argv and model.name in plan.argv
        assert "--model" in plan.argv and model.path in plan.argv
        assert "--drafter-model" in plan.argv and model.drafter_path in plan.argv
        assert "--api-key-file" in plan.argv
        assert plan.cleanup_paths and plan.cleanup_paths[0].exists()
        assert plan.stop_argv is None
        assert plan.accept_empty_health is True
        assert plan.auth_token is not None and len(plan.auth_token) >= 20
        assert plan.env["XEN_MODEL_ENV"] == "qwen4-35b-a3b-24gb"
        assert plan.cleanup_paths[0].read_text(encoding="utf-8") == plan.auth_token

    def test_redact_secret_argv_masks_xen_api_key(self) -> None:
        argv = ["docker", "run", "-e", "XEN_API_KEY=my-secret", "-e", "XEN_PORT=18090", "img"]
        redacted = redact_secret_argv(argv)
        assert "XEN_API_KEY=[REDACTED]" in redacted
        assert "my-secret" not in " ".join(redacted)
        assert "XEN_PORT=18090" in redacted

    def test_launcher_start_redacts_secret_in_logs(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = LaunchPlan(
            argv=["docker", "run", "-e", "XEN_API_KEY=do-not-log-this", "img"],
            env={},
            auth_token="do-not-log-this",
        )
        srv = LlamaServer(plan, name="bline-test")
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 4242
        monkeypatch.setattr("arc_llama.launcher.subprocess.Popen", lambda *a, **k: fake_proc)
        with caplog.at_level(logging.INFO, logger="arc_llama.launcher"):
            srv.start()
        assert "do-not-log-this" not in caplog.text
        assert "XEN_API_KEY=[REDACTED]" in caplog.text

    def test_launcher_stop_invokes_stop_argv_and_cleans_up_key_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        key_file = tmp_path / "bline.key"
        key_file.write_text("secret", encoding="utf-8")
        stop_cmd = ["/usr/bin/docker", "stop", "-t", "10", "arc-test-bline"]
        plan = LaunchPlan(
            argv=["docker", "run", "img"],
            env={},
            stop_argv=stop_cmd,
            cleanup_paths=[key_file],
        )
        srv = LlamaServer(plan, name="bline-stop")
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 9999
        fake_proc.wait.return_value = 0
        srv.process = fake_proc
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            calls.append(cmd)
            return MagicMock(returncode=0)

        monkeypatch.setattr("arc_llama.launcher.subprocess.run", fake_run)
        srv.stop(drain_seconds=5.0)
        assert calls == [stop_cmd]
        assert srv.process is None
        assert not key_file.exists()


@pytest.mark.asyncio
async def test_wait_ready_accepts_empty_200_health_for_bline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    plan = LaunchPlan(
        argv=["docker", "run", "img"],
        env={},
        health_url="http://127.0.0.1:18090/health",
        accept_empty_health=True,
    )
    srv = LlamaServer(plan, name="bline-health")
    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    srv.process = fake_proc

    class FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        async def get(self, url: str, headers: object = None) -> httpx.Response:
            return httpx.Response(200, content=b"")

    monkeypatch.setattr("arc_llama.launcher.httpx.AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(srv, "_check_startup_device", lambda: None)
    assert await srv.wait_ready(timeout=2.0) is True
    assert srv.ready is True


def test_server_proxy_forwards_bline_auth_token() -> None:
    """Confirm server.py attaches Authorization Bearer when srv.plan.auth_token is set."""
    server_src = (Path(__file__).resolve().parent.parent / "src/arc_llama/server.py").read_text(
        encoding="utf-8"
    )
    assert 'auth_token = getattr(srv.plan, "auth_token", None)' in server_src
    assert 'fwd_headers["Authorization"] = f"Bearer {auth_token}"' in server_src


def test_preflight_launch_accepts_bline_model_and_drafter_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.preflight import preflight_launch

    gpu = _gpu()
    cfg = Config(gpus=[gpu])
    cfg.paths.state_dir = str(tmp_path / "state")
    model = _bline_model(tmp_path)
    plan = build_bline_launch_plan(
        cfg,
        model,
        gpu,
        which=lambda name: "/usr/bin/docker" if name == "docker" else None,
        dri_gids=[992, 44],
        write_key_file=False,
    )
    monkeypatch.setattr("arc_llama.preflight._runtime_path", lambda _cmd: Path("/bin/sh"))
    monkeypatch.setattr("arc_llama.preflight.check_gpu_ownership", lambda *a, **k: None)
    monkeypatch.setattr("arc_llama.preflight._check_port", lambda *a, **k: None)
    preflight_launch(model, gpu, plan)
