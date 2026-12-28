from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from arc_llama.arch import Arch, Backend
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.detect import DetectedGPU


def _config(tmp_path: Path, *, models: int = 1) -> Config:
    runtime = tmp_path / "llama-server"
    runtime.write_bytes(b"runtime")
    model_entries: list[ModelConfig] = []
    for index in range(models):
        gguf = tmp_path / f"model-{index}.gguf"
        gguf.write_bytes(b"GGUF")
        model_entries.append(
            ModelConfig(
                name=f"model-{index}",
                display_name=f"Model {index}",
                path=str(gguf),
                port=18080 + index,
                gpu_pci_slot="0000:03:00.0",
                recipe={
                    "ctx": 32768,
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                },
            )
        )
    return Config(
        paths=PathsConfig(
            llama_server=str(runtime),
            models_dir=str(tmp_path / "models"),
        ),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                enabled=True,
                name="Intel Arc Pro B60",
                backend="vulkan",
            )
        ],
        models=model_entries,
    )


def test_run_existing_model_prints_launch_contract(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    backend_probe = MagicMock(return_value={Backend.VULKAN})
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", backend_probe)
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 12288)

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "config.toml"),
            "run",
            "model-0",
            "--setup-only",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Arc inference is ready" in result.output
    assert "comfortable" in result.output
    assert "http://127.0.0.1:11437/v1" in result.output
    assert "Setup-only complete" in result.output
    assert "Backend auto-selected: Vulkan" in result.output
    backend_probe.assert_called_once()


def test_setup_is_beginner_friendly_alias_for_run_setup_only(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    backend_probe = MagicMock(return_value={Backend.VULKAN})
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", backend_probe)
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 12288)

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "config.toml"),
            "setup",
            "model-0",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Arc inference is ready" in result.output
    assert "Setup-only complete" in result.output
    assert "run --setup-only" not in result.output
    backend_probe.assert_called_once()


def test_run_new_machine_bootstraps_runtime_and_local_model(tmp_path, monkeypatch):
    config_path = tmp_path / "config.toml"
    runtime = tmp_path / "runtime" / "llama-server"
    runtime.parent.mkdir()
    runtime.write_bytes(b"runtime")
    gguf = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    detected = DetectedGPU(
        pci_slot="0000:03:00.0",
        device_id=0xE211,
        arch=Arch.BATTLEMAGE,
        name="Intel Arc Pro B60",
        driver="xe",
        vram_mb=24576,
        drm_card="card1",
        drm_render="renderD129",
        sysfs_path="/fake",
    )
    calls: list[str] = []

    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [detected])
    monkeypatch.setattr("arc_llama.cli._configured_runtime", lambda cfg: None)

    def fake_install_runtime(**kwargs):
        calls.append(kwargs["backend"])
        cfg = kwargs["cfg"]
        cfg.paths.llama_server = str(runtime)
        for gpu in cfg.gpus:
            gpu.backend = kwargs["backend"]
        cfg.save(kwargs["config_path"])
        return SimpleNamespace(tag="b12345", binary_path=runtime)

    def fake_add_local_model(cfg, *, name, path, gpu_pci_slot, **_kwargs):
        model = ModelConfig(
            name=name,
            display_name="Qwen 3 8B",
            path=path,
            port=18080,
            gpu_pci_slot=gpu_pci_slot,
            recipe={"ctx": 32768, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
        )
        cfg.models.append(model)
        return model

    monkeypatch.setattr("arc_llama.runtime.install_runtime", fake_install_runtime)
    monkeypatch.setattr("arc_llama.cli.add_local_model", fake_add_local_model)
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 10000)

    result = CliRunner().invoke(
        cli,
        ["--config", str(config_path), "run", str(gguf), "--setup-only"],
    )

    assert result.exit_code == 0, result.output
    assert calls == ["vulkan"]
    assert "Detecting Intel Arc hardware" in result.output
    assert "Installing verified vulkan" in result.output
    assert "registered" in result.output
    assert config_path.exists()


def test_run_without_source_requires_choice_when_multiple_models(tmp_path, monkeypatch):
    cfg = _config(tmp_path, models=2)
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
    monkeypatch.setattr("arc_llama.cli._do_scan", lambda _cfg, _paths: [])

    result = CliRunner().invoke(
        cli,
        ["--config", str(tmp_path / "config.toml"), "run", "--setup-only"],
    )

    assert result.exit_code == 1
    assert "More than one model is registered" in result.output
    assert "model-0, model-1" in result.output


def test_run_without_source_interactively_picks_registered_model(tmp_path, monkeypatch):
    cfg = _config(tmp_path, models=2)
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
    monkeypatch.setattr("arc_llama.cli._do_scan", lambda _cfg, _paths: [])
    monkeypatch.setattr("arc_llama.cli._choose_registered_model", lambda models: models[1])

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "config.toml"),
            "run",
            "--setup-only",
        ],
        input="2\n",
    )

    assert result.exit_code == 0, result.output
    assert "Model ready" in result.output
    assert "model-1" in result.output


def test_registered_model_picker_uses_numbered_choice(tmp_path, monkeypatch):
    from arc_llama.cli import _choose_registered_model

    cfg = _config(tmp_path, models=2)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("arc_llama.cli.click.prompt", lambda *_args, **_kwargs: 2)

    assert _choose_registered_model(cfg.models) is cfg.models[1]


def test_run_refuses_recipe_estimated_over_vram(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 26000)

    result = CliRunner().invoke(
        cli,
        [
            "--config",
            str(tmp_path / "config.toml"),
            "run",
            "model-0",
            "--setup-only",
        ],
    )

    assert result.exit_code == 1
    assert "too large" in result.output
    assert "exceed GPU VRAM" in result.output


def test_run_keeps_recognised_sycl_runtime_by_default(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    cfg.gpus[0].backend = "sycl"
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.SYCL})
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 12000)

    with patch("arc_llama.runtime.install_runtime") as install:
        result = CliRunner().invoke(
            cli,
            [
                "--config",
                str(tmp_path / "config.toml"),
                "run",
                "model-0",
                "--setup-only",
            ],
        )

    assert result.exit_code == 0, result.output
    assert "sycl" in result.output
    install.assert_not_called()


def test_run_starts_existing_serve_path(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    app = MagicMock()
    app.state.router = None
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
    monkeypatch.setattr("arc_llama.cli._print_serve_banner", lambda _cfg: None)
    monkeypatch.setattr("arc_llama.cli._print_autotune_banner", lambda _cfg: None)
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 12000)

    with (
        patch("arc_llama.server.create_app", return_value=app),
        patch("uvicorn.run") as uvicorn_run,
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.toml"), "run", "model-0"],
        )

    assert result.exit_code == 0, result.output
    assert "Press Ctrl+C to stop" in result.output
    uvicorn_run.assert_called_once_with(
        app,
        host="127.0.0.1",
        port=11437,
        log_level="info",
    )


def test_missing_local_model_is_reported_before_runtime_install(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    install = MagicMock(side_effect=AssertionError("Must not install runtime for a bad file"))
    monkeypatch.setattr("arc_llama.cli._ensure_run_runtime", install)
    result = CliRunner().invoke(
        cli,
        [
            "-c",
            str(tmp_path / "config.toml"),
            "run",
            str(tmp_path / "missing model.gguf"),
            "--setup-only",
        ],
    )
    assert result.exit_code == 1
    assert "Local GGUF file not found" in result.output
    assert "quote it" in result.output
    install.assert_not_called()


def test_hf_filename_spec_is_not_misclassified_as_local_file(tmp_path):
    from arc_llama.cli import _validate_run_source

    _validate_run_source(_config(tmp_path), "org/repo:model.gguf")


def _capture_serve_banner(cfg: Config, detected: list[DetectedGPU], monkeypatch) -> str:
    from rich.console import Console

    from arc_llama.cli import _print_serve_banner

    buf = Console(record=True, width=160)
    monkeypatch.setattr("arc_llama.cli.console", buf)
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda **_kw: detected)
    _print_serve_banner(cfg)
    return buf.export_text()


def _sycl_cfg(arch: str) -> Config:
    return Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch=arch,
                vram_mb=24576,
                enabled=True,
                name="Test GPU",
                backend="sycl",
            )
        ]
    )


def test_serve_banner_battlemage_without_live_pci_omits_bmg_g21_hint(monkeypatch):
    out = _capture_serve_banner(_sycl_cfg("battlemage"), [], monkeypatch)
    assert "first/uncached JIT launch" in out
    assert "bmg-g21" not in out
    assert "DGGML_SYCL_DEVICE_ARCH" not in out


def _det(device_id: int, name: str, vram_mb: int) -> DetectedGPU:
    return DetectedGPU(
        pci_slot="0000:03:00.0",
        device_id=device_id,
        arch=Arch.BATTLEMAGE,
        name=name,
        driver="xe",
        vram_mb=vram_mb,
        drm_card=None,
        drm_render=None,
        sysfs_path="",
    )


def test_serve_banner_battlemage_unknown_live_device_omits_bmg_g21_hint(monkeypatch):
    det = _det(0x9999, "Unknown Battlemage", 24576)
    out = _capture_serve_banner(_sycl_cfg("battlemage"), [det], monkeypatch)
    assert "first/uncached JIT launch" in out
    assert "bmg-g21" not in out


def test_serve_banner_battlemage_known_live_devices_emit_exact_aot_target(monkeypatch):
    b580 = _det(0xE20B, "Arc B580", 12288)
    b70 = _det(0xE222, "Arc Pro B70", 32768)
    assert "-DGGML_SYCL_DEVICE_ARCH=bmg-g21" in _capture_serve_banner(
        _sycl_cfg("battlemage"), [b580], monkeypatch
    )
    assert "-DGGML_SYCL_DEVICE_ARCH=bmg-g31" in _capture_serve_banner(
        _sycl_cfg("battlemage"), [b70], monkeypatch
    )


def test_serve_banner_alchemist_without_live_pci_keeps_acm_g10_hint(monkeypatch):
    out = _capture_serve_banner(_sycl_cfg("alchemist"), [], monkeypatch)
    assert "-DGGML_SYCL_DEVICE_ARCH=acm-g10" in out


def test_setup_and_run_stop_before_download_when_no_intel_gpu_listed(tmp_path, monkeypatch):
    import subprocess

    for subcommand in (["setup", "hf/some-model"], ["run", "hf/some-model", "--setup-only"]):
        cfg = _config(tmp_path)
        prepare = MagicMock(side_effect=AssertionError("model download should not start"))
        monkeypatch.setattr("arc_llama.cli.load_config", lambda _path, _c=cfg: _c)
        monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
        monkeypatch.setattr("arc_llama.cli._prepare_run_model", prepare)
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: subprocess.CompletedProcess(
                a, 0, stdout="Available devices:\n  (none)\n", stderr=""
            ),
        )

        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.toml"), *subcommand],
        )

        assert result.exit_code != 0, result.output
        assert "mesa-vulkan-drivers" in result.output
        assert "/dev/dri/renderD*" in result.output
        assert "No model weights were downloaded." in result.output
        prepare.assert_not_called()


def test_setup_proceeds_when_intel_gpu_listed_or_probe_crashes(tmp_path, monkeypatch):
    import subprocess

    for proc in (
        subprocess.CompletedProcess(
            ["llama-server", "--list-devices"],
            0,
            stdout=(
                "Available devices:\n"
                "  Vulkan0: Intel(R) Arc(tm) Pro B60 Graphics (BMG G21) (24480 MiB, 21994 MiB free)\n"
            ),
            stderr="",
        ),
        subprocess.CompletedProcess(
            ["llama-server", "--list-devices"],
            1,
            stdout="Available devices:\n  (none)\n",
            stderr="crash",
        ),
    ):
        cfg = _config(tmp_path)
        monkeypatch.setattr("arc_llama.cli.load_config", lambda _path, _c=cfg: _c)
        monkeypatch.setattr("arc_llama.cli.detect_backends", lambda _path: {Backend.VULKAN})
        monkeypatch.setattr(
            "arc_llama.router.estimate_model_vram_quick_mb", lambda _model, **_kw: 12288
        )
        monkeypatch.setattr(subprocess, "run", lambda *a, _p=proc, **kw: _p)

        result = CliRunner().invoke(
            cli,
            ["--config", str(tmp_path / "config.toml"), "setup", "model-0"],
        )

        assert result.exit_code == 0, result.output
        assert "Arc inference is ready" in result.output

