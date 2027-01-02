"""Tests for doctor false-positive fixes (IN09)."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

import arc_llama.cli as cli_mod
import arc_llama.cli_diagnostics as diag
import arc_llama.platform_checks as pc
from arc_llama.arch import Arch, Backend
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, PathsConfig, ServerConfig
from arc_llama.detect import DetectedGPU


def _gpu(
    pci_slot: str,
    name: str,
    *,
    device_id: int = 0xE20B,
    arch: Arch = Arch.BATTLEMAGE,
    vram_mb: int = 12288,
    sysfs_path: str | None = None,
) -> DetectedGPU:
    return DetectedGPU(
        pci_slot=pci_slot,
        device_id=device_id,
        arch=arch,
        name=name,
        driver="xe",
        drm_card="card0",
        drm_render="renderD128",
        vram_mb=vram_mb,
        sysfs_path=sysfs_path,
    )


def _base_patch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    gpus: list[DetectedGPU],
    bar_by_slot: dict[str, tuple[int | None, bool | None]],
    lz_ok: bool = False,
    setvars: Path | None = None,
    dri_ok: bool | None = True,
    groups: dict[str, bool] | None = None,
) -> None:
    import arc_llama.agent.landlock as landlock
    import arc_llama.plugins as plugins_mod

    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(plugins_mod, "plugin_health", lambda: [])
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda enrich=True: gpus)
    monkeypatch.setattr(diag, "kernel_module_loaded", lambda name: name == "xe")
    monkeypatch.setattr(diag, "parse_kernel_version", lambda *args, **kwargs: (6, 14, 0))
    monkeypatch.setattr(diag, "pcie_link_warning", lambda _slot: None)
    monkeypatch.setattr(diag, "old_mesa_vulkan_warning", lambda _v: None)
    monkeypatch.setattr(diag, "mesa_version", lambda: (26, 1))
    monkeypatch.setattr(diag, "older_runtime_notice", lambda _p: None)
    monkeypatch.setattr(diag, "level_zero_loader_present", lambda: (lz_ok, "/lib/libze_loader.so" if lz_ok else ""))
    monkeypatch.setattr(diag, "oneapi_setvars_path", lambda: setvars)
    monkeypatch.setattr(diag, "user_in_groups", lambda *names: groups or {n: False for n in names})
    monkeypatch.setattr(diag, "_render_nodes_accessible", lambda dri_dir=Path("/dev/dri"): (dri_ok, ["/dev/dri/renderD128"] if dri_ok is not None else []))
    monkeypatch.setattr(diag, "detect_backends", lambda _p: {Backend.VULKAN})
    monkeypatch.setattr(diag, "detect_llama_server_backend", lambda _p: Backend.VULKAN)
    monkeypatch.setattr(diag.shutil, "which", lambda _name: None)
    monkeypatch.setattr(landlock, "status", lambda: "enabled")
    monkeypatch.setattr(landlock, "abi_version", lambda: 4)
    monkeypatch.setattr(diag, "max_memory_bar_bytes", lambda p: bar_by_slot[str(p)][0])
    monkeypatch.setattr(diag, "rebar_likely_enabled", lambda p, _vram: bar_by_slot[str(p)][1])


def _make_config(
    tmp_path: Path,
    *,
    enabled_backend: str = "vulkan",
    extra_disabled_sycl: bool = True,
) -> tuple[Config, Path]:
    llama_bin = tmp_path / "llama-server"
    llama_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    gpus = [
        GPUConfig(
            pci_slot="0000:03:00.0",
            name="Intel Arc B580",
            arch=Arch.BATTLEMAGE.value,
            backend=enabled_backend,
            sycl_index=0,
            vram_mb=12288,
            enabled=True,
        ),
    ]
    if extra_disabled_sycl:
        gpus.append(
            GPUConfig(
                pci_slot="0000:00:02.0",
                name="Intel UHD Graphics",
                arch=Arch.UNKNOWN.value,
                backend="sycl",
                sycl_index=1,
                vram_mb=0,
                enabled=False,
            )
        )
    cfg = Config(
        paths=PathsConfig(llama_server=str(llama_bin), state_dir=str(tmp_path / "state")),
        server=ServerConfig(port=11437, admin_token="secret"),
        gpus=gpus,
    )
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


def test_healthy_vulkan_pc_with_igpu_and_no_groups_is_green(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, cfg_path = _make_config(tmp_path, enabled_backend="vulkan", extra_disabled_sycl=True)
    igpu = _gpu("0000:00:02.0", "Intel UHD Graphics", device_id=0xA780, arch=Arch.UNKNOWN, vram_mb=0, sysfs_path="igpu")
    dgpu = _gpu("0000:03:00.0", "Intel Arc B580", sysfs_path="dgpu")
    _base_patch(
        monkeypatch,
        gpus=[igpu, dgpu],
        bar_by_slot={
            "igpu": (256 * 1024 * 1024, False),  # must be skipped by slot
            "dgpu": (16 * 1024**3, True),
        },
        lz_ok=False,
        setvars=None,
        dri_ok=True,
        groups={"render": False, "video": False},
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert result.exit_code == 0, result.output
    assert "all checked gates look good" in result.output


def test_discrete_unknown_card_with_rebar_off_still_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, cfg_path = _make_config(tmp_path, enabled_backend="vulkan", extra_disabled_sycl=False)
    dgpu = _gpu("0000:03:00.0", "Future Arc Card", device_id=0xE2FF, arch=Arch.UNKNOWN, vram_mb=16384, sysfs_path="dgpu")
    _base_patch(
        monkeypatch,
        gpus=[dgpu],
        bar_by_slot={"dgpu": (256 * 1024 * 1024, False)},
        dri_ok=True,
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert result.exit_code == 2
    assert "ReBAR looks off" in result.output


def test_enabled_sycl_gpu_still_warns_without_level_zero_or_oneapi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, cfg_path = _make_config(tmp_path, enabled_backend="sycl", extra_disabled_sycl=False)
    dgpu = _gpu("0000:03:00.0", "Intel Arc B580", sysfs_path="dgpu")
    _base_patch(
        monkeypatch,
        gpus=[dgpu],
        bar_by_slot={"dgpu": (16 * 1024**3, True)},
        lz_ok=False,
        setvars=None,
        dri_ok=True,
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert "Level Zero loader not found" in result.output
    assert "setvars not found" in result.output


def test_unopenable_render_node_without_groups_still_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, cfg_path = _make_config(tmp_path, enabled_backend="vulkan", extra_disabled_sycl=False)
    dgpu = _gpu("0000:03:00.0", "Intel Arc B580", sysfs_path="dgpu")
    _base_patch(
        monkeypatch,
        gpus=[dgpu],
        bar_by_slot={"dgpu": (16 * 1024**3, True)},
        dri_ok=False,
        groups={"render": False, "video": False},
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert "usermod -aG render,video" in result.output


def test_corrupt_config_reports_real_error_instead_of_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[broken\nnot valid toml", encoding="utf-8")
    _base_patch(monkeypatch, gpus=[], bar_by_slot={}, dri_ok=True)
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert result.exit_code == 2
    assert "invalid/unreadable" in result.output
    assert "missing at" not in result.output


def test_windows_driver_warning_uses_single_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "MIN_WINDOWS_ARC_DRIVER", "32.0.101.8860")
    assert pc.old_windows_arc_driver_warning("32.0.101.8735") is not None
    assert "32.0.101.8860" in (pc.old_windows_arc_driver_warning("32.0.101.8735") or "")
    assert pc.old_windows_arc_driver_warning("32.0.101.8860") is None


def test_render_nodes_accessible_direct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert diag._render_nodes_accessible(tmp_path) == (None, [])
    node = tmp_path / "renderD128"
    node.write_bytes(b"")
    closed: list[int] = []
    monkeypatch.setattr(diag.os, "open", lambda _p, _flags: 42)
    monkeypatch.setattr(diag.os, "close", lambda fd: closed.append(fd))
    assert diag._render_nodes_accessible(tmp_path) == (True, [str(node)])
    assert closed == [42]

    def deny(_p, _flags):
        raise PermissionError("denied")

    monkeypatch.setattr(diag.os, "open", deny)
    assert diag._render_nodes_accessible(tmp_path) == (False, [str(node)])


def test_no_render_nodes_without_groups_still_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, cfg_path = _make_config(tmp_path, enabled_backend="vulkan", extra_disabled_sycl=False)
    dgpu = _gpu("0000:03:00.0", "Intel Arc B580", sysfs_path="dgpu")
    _base_patch(
        monkeypatch,
        gpus=[dgpu],
        bar_by_slot={"dgpu": (16 * 1024**3, True)},
        dri_ok=None,
        groups={"render": False, "video": False},
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor"])
    assert "usermod -aG render,video" in result.output
