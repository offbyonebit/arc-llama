"""Tests for IN24: honest integrated Intel GPU detection and messaging on Windows and Linux."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from click.testing import CliRunner

import arc_llama.cli as cli_mod
import arc_llama.cli_diagnostics as diagnostics_mod
import arc_llama.detect as detect_mod
from arc_llama.arch import Arch
from arc_llama.config import init_config_from_detection
from arc_llama.onboarding import FirstAnswerSetup


def _fake_clinfo_14gb_for(dev_id: int, label: str) -> str:
    return f"""\
Platform Name                                   Intel(R) OpenCL Graphics
Number of devices                               1
  Device Name                                   {label} [0x{dev_id:04x}]
  Global memory size                            15032385536 (14GiB)
"""


def _win_entry(dev_id: int, desc: str, vram_bytes: int | None) -> dict:
    entry: dict = {
        "DriverDesc": desc,
        "MatchingDeviceId": f"pci\\ven_8086&dev_{dev_id:04x}",
        "DriverVersion": "32.0.101.8860",
    }
    if vram_bytes is not None:
        entry["HardwareInformation.qwMemorySize"] = vram_bytes
        entry["HardwareInformation.qwMemorySize_type"] = 11
    return entry


def _win_slot(dev_id: int, pci_slot: str, source: str = "cfgmgr32") -> dict:
    bus, rest = pci_slot.split(":")[1:]
    dev, func = rest.split(".")
    return {
        "device_id": dev_id,
        "pci_slot": pci_slot,
        "bus": int(bus, 16),
        "dev": int(dev, 16),
        "func": int(func, 16),
        "source": source,
    }


def _fake_clinfo_run(stdout: str):
    return lambda *_a, **_kw: subprocess.CompletedProcess(["clinfo"], 0, stdout, "")


@pytest.mark.parametrize(
    "dev_id,desc,clinfo_label,expected_arch",
    [
        (0x64A0, "Intel Arc 140V (Lunar Lake)", "Intel(R) Arc(TM) 140V Graphics", Arch.LUNAR_LAKE),
        (0xB080, "Intel Panther Lake Graphics", "Intel(R) Graphics", Arch.PANTHER_LAKE),
        (0xFD80, "Intel Wildcat Lake Graphics", "Intel(R) Graphics", Arch.WILDCAT_LAKE),
        (0x7D51, "Intel Arrow Lake Graphics", "Intel(R) Graphics", Arch.UNKNOWN),
        (0x7D67, "Intel Arrow Lake Graphics", "Intel(R) Graphics", Arch.UNKNOWN),
    ],
)
@pytest.mark.parametrize(
    "vram_bytes",
    [
        128 * 1024 * 1024,
        2048 * 1024 * 1024,
        None,
    ],
)
async def test_windows_laptop_igpu_detected_without_vram_across_surfaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dev_id: int,
    desc: str,
    clinfo_label: str,
    expected_arch: Arch,
    vram_bytes: int | None,
) -> None:
    monkeypatch.setattr(
        detect_mod,
        "_winreg_display_class_entries",
        lambda: [_win_entry(dev_id, desc, vram_bytes)],
    )
    monkeypatch.setattr(
        detect_mod,
        "_enum_pci_locations",
        lambda: [_win_slot(dev_id, "0000:00:02.0")],
    )
    monkeypatch.setattr(detect_mod, "_enrich_with_sycl_ls", lambda _gpus: None)
    monkeypatch.setattr(
        detect_mod.subprocess,
        "run",
        _fake_clinfo_run(_fake_clinfo_14gb_for(dev_id, clinfo_label)),
    )
    with monkeypatch.context() as mp:
        mp.setattr(detect_mod.sys, "platform", "win32")
        gpus = detect_mod.detect_gpus(enrich=True)
    assert len(gpus) == 1
    assert gpus[0].arch is expected_arch
    assert gpus[0].pci_slot == "0000:00:02.0"
    # Prove clinfo actually matched this GPU and was still skipped for VRAM.
    assert any(n.startswith("OpenCL:") for n in gpus[0].notes)
    assert gpus[0].vram_mb is None
    assert detect_mod.only_integrated_gpus(gpus) is True

    # init writes config and explains integrated GPU status.
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_kw: gpus)
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(diagnostics_mod, "shutil", SimpleNamespace(which=lambda _n: None))
    monkeypatch.setattr(diagnostics_mod, "level_zero_loader_present", lambda: (False, None))
    monkeypatch.setattr(diagnostics_mod, "oneapi_setvars_path", lambda: None)
    runner = CliRunner()
    init_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "init", "--no-scan"])
    assert init_res.exit_code == 0, init_res.output
    assert "integrated Intel graphics" in init_res.output
    assert "isn't tuned for" in init_res.output
    assert "Discover" in init_res.output

    # run (both freshly bootstrapped and existing integrated-only config) prints the same truth
    # without attempting any network runtime download.
    boot_cfg_path = tmp_path / "boot.toml"
    boot_res = runner.invoke(cli_mod.cli, ["-c", str(boot_cfg_path), "run", "--no-install-runtime"])
    assert "integrated Intel graphics" in boot_res.output
    assert "isn't tuned for" in boot_res.output
    assert "No Intel" not in boot_res.output
    existing_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "run", "--no-install-runtime"])
    assert "integrated Intel graphics" in existing_res.output
    assert "isn't tuned for" in existing_res.output

    # doctor warns (not fail / no-GPU driver error) and includes notice in JSON too.
    doc_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "doctor", "--json"])
    doc_data = json.loads(doc_res.output)
    checks = {c["name"]: c for c in doc_data["checks"]}
    assert checks["gpus"]["status"] == "warn"
    assert "integrated Intel graphics" in checks["gpus"]["message"]
    assert checks["rebar"]["status"] == "skipped"
    assert doc_data["gpus"][0]["vram_mb"] is None
    doc_human = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "doctor"])
    assert "integrated Intel graphics" in doc_human.output
    assert "no Intel GPUs" not in doc_human.output

    # FirstAnswerSetup (setup page opened by start) reports status="integrated".
    cfg = init_config_from_detection(gpus)
    cfg.paths.state_dir = str(tmp_path / "state")
    setup = FirstAnswerSetup(cfg, cfg_path, SimpleNamespace(ensure_active=AsyncMock()))
    setup.refresh(force=True)
    assert setup.public()["discovery"]["status"] == "integrated"
    assert setup.public()["gpu"]["vram_mb"] is None


@pytest.mark.skipif(sys.platform == "win32", reason="uses Linux sysfs colon-named slot dir")
def test_linux_igpu_skips_sysfs_and_clinfo_14gb_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pci_root = tmp_path / "pci"
    slot = pci_root / "0000:00:02.0"
    slot.mkdir(parents=True)
    (slot / "vendor").write_text("0x8086\n")
    (slot / "class").write_text("0x030000\n")
    (slot / "device").write_text("0x7d51\n")
    (slot / "mem_info_vram_total").write_text(str(14 * 1024**3) + "\n")

    real_path = detect_mod.Path

    def fake_path(p):
        if p == "/sys/bus/pci/devices":
            return pci_root
        return real_path(p)

    monkeypatch.setattr(detect_mod, "Path", fake_path)
    monkeypatch.setattr(detect_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(
        detect_mod.subprocess,
        "run",
        _fake_clinfo_run(_fake_clinfo_14gb_for(0x7D51, "Intel(R) Graphics")),
    )
    with monkeypatch.context() as mp:
        mp.setattr(detect_mod.sys, "platform", "linux")
        gpus = detect_mod.detect_gpus(enrich=True)
    assert len(gpus) == 1
    assert gpus[0].pci_slot == "0000:00:02.0"
    assert any(n.startswith("OpenCL:") for n in gpus[0].notes)
    assert gpus[0].vram_mb is None
    assert detect_mod.only_integrated_gpus(gpus) is True

    cfg_path = tmp_path / "linux.toml"
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_kw: gpus)
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(diagnostics_mod, "shutil", SimpleNamespace(which=lambda _n: None))
    monkeypatch.setattr(diagnostics_mod, "level_zero_loader_present", lambda: (False, None))
    monkeypatch.setattr(diagnostics_mod, "oneapi_setvars_path", lambda: None)
    runner = CliRunner()
    assert "integrated Intel graphics" in runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "init", "--no-scan"]).output
    assert "integrated Intel graphics" in runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "run", "--no-install-runtime"]).output
    assert "integrated Intel graphics" in runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "doctor"]).output


def test_discrete_arc_plus_igpu_keeps_discrete_and_unknown_discrete_not_igpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arc dGPU + Lunar Lake / Arrow Lake iGPU -> only discrete returned.
    for igpu_id, igpu_desc in (
        (0x64A0, "Intel Lunar Lake Graphics"),
        (0x7D51, "Intel Arrow Lake Graphics"),
    ):
        monkeypatch.setattr(
            detect_mod,
            "_winreg_display_class_entries",
            lambda _id=igpu_id, _d=igpu_desc: [
                _win_entry(_id, _d, 2048 * 1024 * 1024),
                _win_entry(0xE20B, "Intel Arc B580", 12 * 1024 * 1024 * 1024),
            ],
        )
        monkeypatch.setattr(
            detect_mod,
            "_enum_pci_locations",
            lambda _id=igpu_id: [
                _win_slot(_id, "0000:00:02.0"),
                _win_slot(0xE20B, "0000:03:00.0"),
            ],
        )
        gpus = detect_mod._scan_windows()
        assert [g.device_id for g in gpus] == [0xE20B]
        assert detect_mod.only_integrated_gpus(gpus) is False

    # Unknown future discrete Arc at 0000:03:00.0 is NOT classified as integrated.
    monkeypatch.setattr(
        detect_mod,
        "_winreg_display_class_entries",
        lambda: [_win_entry(0x9999, "Intel Future Arc", None)],
    )
    monkeypatch.setattr(
        detect_mod,
        "_enum_pci_locations",
        lambda: [_win_slot(0x9999, "0000:03:00.0")],
    )
    unknown = detect_mod._scan_windows()
    assert len(unknown) == 1
    assert unknown[0].device_id == 0x9999
    assert detect_mod.is_integrated_gpu(unknown[0].arch, unknown[0].pci_slot) is False
    assert detect_mod.only_integrated_gpus(unknown) is False

    # source=="unknown" with <512 MB stays excluded rather than creating an inconsistent iGPU.
    monkeypatch.setattr(
        detect_mod,
        "_winreg_display_class_entries",
        lambda: [_win_entry(0x7D51, "Intel Arrow Lake Graphics", 128 * 1024 * 1024)],
    )
    monkeypatch.setattr(
        detect_mod,
        "_enum_pci_locations",
        lambda: [
            {
                "device_id": 0x7D51,
                "pci_slot": "unknown:VEN_8086&DEV_7D51",
                "bus": None,
                "dev": None,
                "func": None,
                "source": "unknown",
            }
        ],
    )
    assert detect_mod._scan_windows() == []


def test_no_intel_gpu_still_shows_driver_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_kw: [])
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(diagnostics_mod, "shutil", SimpleNamespace(which=lambda _n: None))
    monkeypatch.setattr(diagnostics_mod, "level_zero_loader_present", lambda: (False, None))
    monkeypatch.setattr(diagnostics_mod, "oneapi_setvars_path", lambda: None)
    runner = CliRunner()
    cfg_path = tmp_path / "c.toml"

    init_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "init", "--no-scan"])
    assert init_res.exit_code == 2
    assert "No Intel GPUs detected" in init_res.output
    assert "driver" in init_res.output.lower()
    assert "integrated" not in init_res.output.lower()

    run_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "run", "--no-install-runtime"])
    assert run_res.exit_code != 0
    assert "No Intel Arc GPU was detected" in run_res.output
    assert "integrated" not in run_res.output.lower()

    doc_res = runner.invoke(cli_mod.cli, ["-c", str(cfg_path), "doctor", "--json"])
    doc_data = json.loads(doc_res.output)
    checks = {c["name"]: c for c in doc_data["checks"]}
    assert checks["gpus"]["status"] == "fail"
    assert "integrated" not in checks["gpus"]["message"].lower()
