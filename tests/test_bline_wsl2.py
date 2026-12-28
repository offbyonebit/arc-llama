"""Unit tests for Windows 11 WSL2 B-Line support (PR 4)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from arc_llama.bline_runtime import (
    DEFAULT_BLINE_IMAGE,
    BLineInstallError,
    build_bline_launch_plan,
    check_bline_preflight,
    install_bline_runtime,
    windows_path_to_wsl,
)
from arc_llama.config import BLineConfig, Config, GPUConfig, ModelConfig, load_config


def _cp(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=stdout, stderr=stderr)


def _gpu() -> GPUConfig:
    return GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch="battlemage",
        vram_mb=24382,
        enabled=True,
        name="Intel Arc Pro B60",
        backend="sycl",
    )


class TestWindowsPathToWsl:
    def test_converts_drive_paths(self) -> None:
        assert windows_path_to_wsl(r"D:\models\bline\qwen4") == "/mnt/d/models/bline/qwen4"
        assert windows_path_to_wsl("C:/Users/demo/pack") == "/mnt/c/Users/demo/pack"
        assert windows_path_to_wsl("D:\\") == "/mnt/d"

    def test_keeps_posix_paths_unchanged(self) -> None:
        assert windows_path_to_wsl("/mnt/d/models/pack") == "/mnt/d/models/pack"

    def test_rejects_unc_paths(self) -> None:
        with pytest.raises(ValueError, match="UNC"):
            windows_path_to_wsl(r"\\server\share\models")


class TestWsl2Config:
    def test_wsl2_mode_and_distro_round_trip(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "config.toml"
        cfg = Config(bline=BLineConfig(mode="wsl2", wsl_distro="Ubuntu-24.04"))
        cfg.server.admin_token = "test-token"
        cfg.save(cfg_path)
        loaded = load_config(cfg_path)
        assert loaded.bline.mode == "wsl2"
        assert loaded.bline.wsl_distro == "Ubuntu-24.04"

    def test_invalid_wsl_distro_raises(self) -> None:
        with pytest.raises(ValueError, match="wsl_distro"):
            BLineConfig(wsl_distro="bad\ndistro")


class TestWsl2Preflight:
    def test_windows_host_ready_when_wsl_docker_and_dxg_present(self) -> None:
        cfg = Config(bline=BLineConfig(mode="auto", wsl_distro="Ubuntu-24.04"))
        res = check_bline_preflight(
            cfg,
            which=lambda name: r"C:\Windows\System32\wsl.exe" if name == "wsl.exe" else None,
            platform_name="win32",
            run=lambda cmd, **k: _cp(rc=0),
        )
        assert res.ready is True
        assert res.resolved_mode == "wsl2"
        assert res.dxg_present is True
        assert res.reasons == []

    def test_windows_host_missing_docker_in_wsl(self) -> None:
        cfg = Config()

        def fake_run(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
            return _cp(rc=1 if "docker" in cmd else 0)

        res = check_bline_preflight(
            cfg,
            which=lambda name: r"C:\Windows\System32\wsl.exe" if name == "wsl.exe" else None,
            platform_name="win32",
            run=fake_run,
        )
        assert res.ready is False
        assert res.resolved_mode == "none"
        assert any("docker not found inside WSL2" in r for r in res.reasons)

    def test_linux_inside_wsl2_uses_dxg(self) -> None:
        cfg = Config()
        res = check_bline_preflight(
            cfg,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=False,
            dxg_exists=True,
        )
        assert res.ready is True
        assert res.resolved_mode == "wsl2"
        assert res.dxg_present is True


class TestWsl2LaunchAndInstall:
    def test_windows_wsl2_launch_plan(self) -> None:
        cfg = Config(bline=BLineConfig(mode="wsl2", wsl_distro="Ubuntu-24.04"), gpus=[_gpu()])
        model = ModelConfig(
            name="qwen4-wsl",
            path=r"D:\models\qwen4",
            port=18090,
            gpu_pci_slot="0000:03:00.0",
            engine="bline",
            drafter_path=r"D:\models\dblaze-v4",
            bline_preset="qwen4-35b-a3b-24gb",
        )
        plan = build_bline_launch_plan(
            cfg,
            model,
            _gpu(),
            auth_token="secret-wsl-token",
            container_name="arc-wsl-test",
            which=lambda name: r"C:\Windows\System32\wsl.exe" if name == "wsl.exe" else None,
            platform_name="win32",
            write_key_file=False,
        )
        assert plan.argv[:5] == [r"C:\Windows\System32\wsl.exe", "-d", "Ubuntu-24.04", "--", "docker"]
        assert "/dev/dxg:/dev/dxg" in plan.argv
        assert "/usr/lib/wsl:/usr/lib/wsl:ro" in plan.argv
        assert "XEN_WSL=1" in plan.argv
        assert "XEN_HOST=0.0.0.0" in plan.argv
        assert "XEN_DRAFTER=1" in plan.argv
        assert "XEN_DRAFTER_MODEL=/models/drafter" in plan.argv
        assert "XEN_MODEL_ENV=qwen4-35b-a3b-24gb" in plan.argv
        assert "/mnt/d/models/qwen4:/models/models/qwen4-35b-a3b-w4:ro" in plan.argv
        assert "/mnt/d/models/dblaze-v4:/models/drafter:ro" in plan.argv
        assert "/dev/dri" not in plan.argv
        assert not any("secret-wsl-token" in tok for tok in plan.argv)
        assert plan.argv[-4:] == [
            DEFAULT_BLINE_IMAGE,
            "scripts/start-server.sh",
            "--api-key-file",
            "/run/xen/api-key",
        ]
        assert plan.stop_argv == [
            r"C:\Windows\System32\wsl.exe",
            "-d",
            "Ubuntu-24.04",
            "--",
            "docker",
            "stop",
            "-t",
            "10",
            "arc-wsl-test",
        ]

    def test_linux_inside_wsl2_launch_plan(self, tmp_path: Path) -> None:
        pack = tmp_path / "pack"
        pack.mkdir()
        cfg = Config(gpus=[_gpu()])
        model = ModelConfig(
            name="qwen4-wsl-in-linux",
            path=str(pack),
            port=18091,
            gpu_pci_slot="0000:03:00.0",
            engine="bline",
        )
        plan = build_bline_launch_plan(
            cfg,
            model,
            _gpu(),
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=False,
            dxg_exists=True,
            write_key_file=False,
        )
        assert plan.argv[0] == "/usr/bin/docker"
        assert "/dev/dxg:/dev/dxg" in plan.argv
        assert "XEN_WSL=1" in plan.argv

    def test_windows_install_pulls_in_wsl2_and_rejects_native(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _cp(rc=1 if "inspect" in cmd else 0)

        cfg = Config(bline=BLineConfig(wsl_distro="Ubuntu-24.04"))
        res = install_bline_runtime(
            cfg,
            run=fake_run,
            which=lambda name: r"C:\Windows\System32\wsl.exe" if name == "wsl.exe" else None,
            platform_name="win32",
        )
        assert res.mode == "wsl2"
        assert res.image == DEFAULT_BLINE_IMAGE
        assert calls[0][:5] == [r"C:\Windows\System32\wsl.exe", "-d", "Ubuntu-24.04", "--", "docker"]
        assert "pull" in calls[1]

        with pytest.raises(BLineInstallError, match="omit --native"):
            install_bline_runtime(cfg, native=True, platform_name="win32")
