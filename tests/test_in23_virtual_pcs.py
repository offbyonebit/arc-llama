"""End-to-end virtual PC tests for IN23 (detection -> config -> launch plan).

All Linux sysfs trees are constructed programmatically under ``tmp_path`` and
skipped on Windows (where PCI slot names containing ``:`` are invalid).
Windows fixtures use in-memory registry/cfgmgr32 dicts.
"""

from __future__ import annotations

import copy
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import arc_llama.detect as detect_mod
import arc_llama.launcher as launcher_mod
from arc_llama.arch import Arch
from arc_llama.config import Config, ModelConfig, init_config_from_detection
from arc_llama.launcher import build_plan
from arc_llama.server_caps import ServerCaps


def _fake_clinfo(entries: list[tuple[str, int]]) -> str:
    blocks = [
        f"  Device Name                                   {name}\n"
        f"  Global memory size                            {gmem_bytes}"
        for name, gmem_bytes in entries
    ]
    return "Platform Name                                   Intel(R) OpenCL Graphics\n" + "\n".join(blocks) + "\n"


def _make_sysfs_gpu(
    pci_root: Path,
    slot: str,
    *,
    vendor: int = 0x8086,
    device: int,
    pci_class: int = 0x030000,
    driver: str | None = "xe",
    vram_bytes: int | None = None,
) -> None:
    d = pci_root / slot
    d.mkdir(parents=True, exist_ok=True)
    (d / "vendor").write_text(f"0x{vendor:04x}\n")
    (d / "device").write_text(f"0x{device:04x}\n")
    (d / "class").write_text(f"0x{pci_class:06x}\n")
    if driver is not None:
        drv_target = pci_root.parent / "drivers" / driver
        drv_target.mkdir(parents=True, exist_ok=True)
        (d / "driver").symlink_to(drv_target)
    if vram_bytes is not None:
        (d / "mem_info_vram_total").write_text(f"{vram_bytes}\n")


def _win_entry(
    dev_id: int,
    desc: str,
    *,
    vram_bytes: int | None = None,
    driver_version: str | None = "32.0.101.8860",
) -> dict:
    entry: dict = {
        "DriverDesc": desc,
        "MatchingDeviceId": f"pci\\ven_8086&dev_{dev_id:04x}",
    }
    if driver_version is not None:
        entry["DriverVersion"] = driver_version
    if vram_bytes is not None:
        entry["HardwareInformation.qwMemorySize"] = vram_bytes
        entry["HardwareInformation.qwMemorySize_type"] = 11
    return entry


def _win_slot(dev_id: int, pci_slot: str) -> dict:
    bus, rest = pci_slot.split(":")[1:]
    dev, func = rest.split(".")
    return {
        "device_id": dev_id,
        "pci_slot": pci_slot,
        "bus": int(bus, 16),
        "dev": int(dev, 16),
        "func": int(func, 16),
        "source": "cfgmgr32",
    }


def _plan_for_enabled_gpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: Config,
    runtime_devices: list[tuple[int, str, int | None]],
    *,
    backend: str = "vulkan",
) -> launcher_mod.LaunchPlan:
    local_cfg = copy.deepcopy(cfg)
    enabled = next(g for g in local_cfg.gpus if g.enabled)
    enabled.backend = backend
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("#!/bin/sh\n")
    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")
    local_cfg.paths.llama_server = str(fake_bin)
    local_cfg.paths.state_dir = str(tmp_path / "state")
    model = ModelConfig(
        name="m",
        path=str(fake_model),
        port=18080,
        gpu_pci_slot=enabled.pci_slot,
        recipe={"ctx": 4096},
    )
    local_cfg.models = [model]

    def fake_devices_cached(_bin: str, dev_backend: str, env_key: tuple[tuple[str, str], ...] = ()):
        if dev_backend == "SYCL":
            sel = dict(env_key).get("ONEAPI_DEVICE_SELECTOR", "")
            if sel.startswith("level_zero:"):
                idx = int(sel.split(":", 1)[1])
                return tuple(d for d in runtime_devices if d[0] == idx)
        return tuple(runtime_devices)

    monkeypatch.setattr(launcher_mod, "probe_server_caps", lambda *_a, **_kw: ServerCaps())
    monkeypatch.setattr(launcher_mod, "_devices_cached", fake_devices_cached)
    monkeypatch.setattr(launcher_mod, "oneapi_runtime_env_needed", lambda: False)
    monkeypatch.setattr(launcher_mod, "oneapi_setvars_path", lambda: None)
    return build_plan(local_cfg, model, enabled)


def _device_flag(argv: list[str]) -> str | None:
    if "--device" not in argv:
        return None
    return argv[argv.index("--device") + 1]


def _fake_subprocess_run(clinfo_entries: list[tuple[str, int]] | None):
    stdout = _fake_clinfo(clinfo_entries) if clinfo_entries else ""
    rc = 0 if clinfo_entries else 1

    def _run(cmd, *_a, **_kw):
        assert cmd and cmd[0] == "clinfo", f"unexpected command: {cmd!r}"
        return subprocess.CompletedProcess(cmd, rc, stdout, "")

    return _run


def _scan_linux_pc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cards: list[dict],
    clinfo_entries: list[tuple[str, int]] | None = None,
) -> list[detect_mod.DetectedGPU]:
    pci_root = tmp_path / "pci"
    pci_root.mkdir(parents=True, exist_ok=True)
    for card in cards:
        _make_sysfs_gpu(pci_root, **card)
    real_path = detect_mod.Path

    def _fake_path(*args, **kwargs):
        if args == ("/sys/bus/pci/devices",) and not kwargs:
            return pci_root
        return real_path(*args, **kwargs)

    monkeypatch.setattr(detect_mod, "Path", _fake_path)
    monkeypatch.setattr(detect_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(detect_mod.subprocess, "run", _fake_subprocess_run(clinfo_entries))
    with monkeypatch.context() as mp:
        mp.setattr(detect_mod.sys, "platform", "linux")
        return detect_mod.detect_gpus(enrich=True)


def _scan_windows_pc(
    monkeypatch: pytest.MonkeyPatch,
    entries: list[dict],
    slots: list[dict],
    clinfo_entries: list[tuple[str, int]] | None = None,
) -> list[detect_mod.DetectedGPU]:
    monkeypatch.setattr(detect_mod, "_winreg_display_class_entries", lambda: entries)
    monkeypatch.setattr(detect_mod, "_enum_pci_locations", lambda: slots)
    monkeypatch.setattr(detect_mod, "_enrich_with_sycl_ls", lambda _g: None)
    monkeypatch.setattr(detect_mod.subprocess, "run", _fake_subprocess_run(clinfo_entries))
    with monkeypatch.context() as mp:
        mp.setattr(detect_mod.sys, "platform", "win32")
        return detect_mod.detect_gpus(enrich=True)


_VIRTUAL_PCS = (
    "b60_plus_igpu",
    "b580_plus_nvidia",
    "two_arcs_smaller_first",
    "two_identical_b60s",
    "a770_8gb_clinfo",
    "pro_b50",
    "laptop_only_igpu",
    "no_intel_gpu",
    "intel_no_driver",
)


def _assert_pc_expectations(
    pc: str,
    os_kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    gpus: list[detect_mod.DetectedGPU],
) -> None:
    if pc == "no_intel_gpu":
        assert gpus == []
        return

    cfg = init_config_from_detection(gpus)
    enabled = [g for g in cfg.gpus if g.enabled]
    assert len(enabled) == 1
    gpu = enabled[0]

    if pc == "b60_plus_igpu":
        if os_kind == "windows":
            assert [g.device_id for g in gpus] == [0xE211]
        else:
            assert [g.device_id for g in gpus] == [0x64A0, 0xE211]
            assert gpus[0].vram_mb is None
        assert gpu.pci_slot == "0000:03:00.0"
        assert gpu.vram_mb == 24576
        devices = [(0, "Intel(R) Arc(TM) 140V Graphics", 8192), (1, "Intel(R) Arc(TM) Pro B60", 24576)]
        plan = _plan_for_enabled_gpu(tmp_path, monkeypatch, cfg, devices)
        assert _device_flag(plan.argv) == "Vulkan1"
        # _sycl_index_for resolves Pro B60 by name against each level_zero:N slot,
        # even on Windows where _scan_windows dropped the iGPU (sycl_index=0).
        sycl_plan = _plan_for_enabled_gpu(tmp_path, monkeypatch, cfg, devices, backend="sycl")
        assert sycl_plan.env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"

    elif pc == "b580_plus_nvidia":
        assert [g.device_id for g in gpus] == [0xE20B]
        assert gpu.pci_slot == "0000:03:00.0"
        assert gpu.vram_mb == 12288
        plan = _plan_for_enabled_gpu(
            tmp_path,
            monkeypatch,
            cfg,
            [(0, "NVIDIA GeForce RTX 4090", 24576), (1, "Intel(R) Arc(TM) B580 Graphics", 12288)],
        )
        assert _device_flag(plan.argv) == "Vulkan1"

    elif pc == "two_arcs_smaller_first":
        # IN04: smaller A380 sits in the earlier PCI slot; B60 (24 GB) must still win.
        assert [g.device_id for g in gpus] == [0x56A5, 0xE211]
        assert gpu.pci_slot == "0000:08:00.0"
        assert gpu.vram_mb == 24576
        devices = [(0, "Intel(R) Arc(TM) A380 Graphics", 6144), (1, "Intel(R) Arc(TM) Pro B60", 24576)]
        plan = _plan_for_enabled_gpu(tmp_path, monkeypatch, cfg, devices)
        assert _device_flag(plan.argv) == "Vulkan1"
        sycl_plan = _plan_for_enabled_gpu(tmp_path, monkeypatch, cfg, devices, backend="sycl")
        assert sycl_plan.env["ONEAPI_DEVICE_SELECTOR"] == "level_zero:1"

    elif pc == "two_identical_b60s":
        assert [g.device_id for g in gpus] == [0xE211, 0xE211]
        assert gpu.pci_slot == "0000:03:00.0"
        assert gpu.vram_mb == 24576
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="arc_llama.launcher"):
            plan = _plan_for_enabled_gpu(
                tmp_path,
                monkeypatch,
                cfg,
                [(0, "Intel(R) Arc(TM) Pro B60", 24576), (1, "Intel(R) Arc(TM) Pro B60", 24576)],
            )
        # Ambiguous identical cards on Vulkan intentionally omit --device and warn.
        assert _device_flag(plan.argv) is None
        assert any(
            rec.levelno == logging.WARNING and "Not passing --device" in rec.message
            for rec in caplog.records
        )

    elif pc == "a770_8gb_clinfo":
        assert len(gpus) == 1
        assert gpus[0].device_id == 0x56A0
        assert any(n.startswith("OpenCL:") for n in gpus[0].notes)
        assert gpu.vram_mb == 8192
        plan = _plan_for_enabled_gpu(
            tmp_path,
            monkeypatch,
            cfg,
            [(0, "Intel(R) Arc(TM) A770 Graphics", 8192)],
        )
        assert _device_flag(plan.argv) == "Vulkan0"

    elif pc == "pro_b50":
        assert len(gpus) == 1
        assert gpus[0].arch is Arch.BATTLEMAGE
        assert gpus[0].name == "Arc Pro B50"
        assert gpu.vram_mb == 16384
        plan = _plan_for_enabled_gpu(
            tmp_path,
            monkeypatch,
            cfg,
            [(0, "Intel(R) Arc(TM) Pro B50", 16384)],
        )
        assert _device_flag(plan.argv) == "Vulkan0"

    elif pc == "laptop_only_igpu":
        assert len(gpus) == 1
        assert gpus[0].device_id == 0x64A0
        assert gpus[0].arch is Arch.LUNAR_LAKE
        assert gpus[0].pci_slot == "0000:00:02.0"
        assert any(n.startswith("OpenCL:") for n in gpus[0].notes)
        assert gpus[0].vram_mb is None
        assert gpu.vram_mb is None
        assert detect_mod.only_integrated_gpus(gpus) is True
        plan = _plan_for_enabled_gpu(
            tmp_path,
            monkeypatch,
            cfg,
            [(0, "Intel(R) Arc(TM) 140V Graphics", None)],
        )
        assert _device_flag(plan.argv) == "Vulkan0"

    elif pc == "intel_no_driver":
        assert len(gpus) == 1
        assert gpus[0].device_id == 0xE20B
        assert gpu.vram_mb == 12288
        assert gpus[0].driver is None
        expected_note = "no kernel driver" if os_kind == "linux" else "not found in registry"
        assert any(expected_note in n.lower() for n in gpus[0].notes)
        plan = _plan_for_enabled_gpu(
            tmp_path,
            monkeypatch,
            cfg,
            [(0, "Intel(R) Arc(TM) B580 Graphics", 12288)],
        )
        assert _device_flag(plan.argv) == "Vulkan0"


@pytest.mark.skipif(sys.platform == "win32", reason="uses Linux sysfs colon-named slot dirs")
@pytest.mark.parametrize("pc", _VIRTUAL_PCS)
def test_virtual_pc_linux(
    pc: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    specs: dict[str, tuple[list[dict], list[tuple[str, int]] | None]] = {
        "b60_plus_igpu": (
            [
                {"slot": "0000:00:02.0", "device": 0x64A0, "driver": "xe", "vram_bytes": 14 * 1024**3},
                {"slot": "0000:03:00.0", "device": 0xE211, "driver": "xe", "vram_bytes": 24 * 1024**3},
            ],
            None,
        ),
        "b580_plus_nvidia": (
            [
                {"slot": "0000:01:00.0", "vendor": 0x10DE, "device": 0x2704, "driver": "nvidia"},
                {"slot": "0000:03:00.0", "device": 0xE20B, "driver": "xe", "vram_bytes": 12 * 1024**3},
            ],
            None,
        ),
        "two_arcs_smaller_first": (
            [
                {"slot": "0000:03:00.0", "device": 0x56A5, "driver": "i915", "vram_bytes": 6 * 1024**3},
                {"slot": "0000:08:00.0", "device": 0xE211, "driver": "xe", "vram_bytes": 24 * 1024**3},
            ],
            None,
        ),
        "two_identical_b60s": (
            [
                {"slot": "0000:03:00.0", "device": 0xE211, "driver": "xe", "vram_bytes": 24 * 1024**3},
                {"slot": "0000:08:00.0", "device": 0xE211, "driver": "xe", "vram_bytes": 24 * 1024**3},
            ],
            None,
        ),
        "a770_8gb_clinfo": (
            [{"slot": "0000:03:00.0", "device": 0x56A0, "driver": "i915", "vram_bytes": None}],
            [("Intel(R) Arc(TM) A770 Graphics", 8 * 1024**3)],
        ),
        "pro_b50": (
            [{"slot": "0000:03:00.0", "device": 0xE212, "driver": "xe", "vram_bytes": 16 * 1024**3}],
            None,
        ),
        "laptop_only_igpu": (
            [{"slot": "0000:00:02.0", "device": 0x64A0, "driver": "xe", "vram_bytes": 14 * 1024**3}],
            [("Intel(R) Arc(TM) 140V Graphics [0x64a0]", 14 * 1024**3)],
        ),
        "no_intel_gpu": (
            [{"slot": "0000:01:00.0", "vendor": 0x10DE, "device": 0x2704, "driver": "nvidia"}],
            None,
        ),
        "intel_no_driver": (
            [{"slot": "0000:03:00.0", "device": 0xE20B, "driver": None, "vram_bytes": None}],
            None,
        ),
    }
    cards, clinfo = specs[pc]
    gpus = _scan_linux_pc(tmp_path, monkeypatch, cards, clinfo)
    _assert_pc_expectations(pc, "linux", tmp_path, monkeypatch, caplog, gpus)


@pytest.mark.parametrize("pc", _VIRTUAL_PCS)
def test_virtual_pc_windows(
    pc: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    specs: dict[str, tuple[list[dict], list[dict], list[tuple[str, int]] | None]] = {
        "b60_plus_igpu": (
            [
                _win_entry(0x64A0, "Intel Lunar Lake Graphics", vram_bytes=2 * 1024**3),
                _win_entry(0xE211, "Intel Arc Pro B60", vram_bytes=24 * 1024**3),
            ],
            [_win_slot(0x64A0, "0000:00:02.0"), _win_slot(0xE211, "0000:03:00.0")],
            None,
        ),
        "b580_plus_nvidia": (
            [
                {
                    "DriverDesc": "NVIDIA GeForce RTX 4090",
                    "MatchingDeviceId": "pci\\ven_10de&dev_2704",
                    "DriverVersion": "32.0.15.6000",
                    "HardwareInformation.qwMemorySize": 24 * 1024**3,
                    "HardwareInformation.qwMemorySize_type": 11,
                },
                _win_entry(0xE20B, "Intel Arc B580", vram_bytes=12 * 1024**3),
            ],
            [_win_slot(0xE20B, "0000:03:00.0")],
            None,
        ),
        "two_arcs_smaller_first": (
            [
                _win_entry(0x56A5, "Intel Arc A380", vram_bytes=6 * 1024**3),
                _win_entry(0xE211, "Intel Arc Pro B60", vram_bytes=24 * 1024**3),
            ],
            [_win_slot(0x56A5, "0000:03:00.0"), _win_slot(0xE211, "0000:08:00.0")],
            None,
        ),
        "two_identical_b60s": (
            [
                _win_entry(0xE211, "Intel Arc Pro B60", vram_bytes=24 * 1024**3),
                _win_entry(0xE211, "Intel Arc Pro B60", vram_bytes=24 * 1024**3),
            ],
            [_win_slot(0xE211, "0000:03:00.0"), _win_slot(0xE211, "0000:08:00.0")],
            None,
        ),
        "a770_8gb_clinfo": (
            [_win_entry(0x56A0, "Intel Arc A770", vram_bytes=None)],
            [_win_slot(0x56A0, "0000:03:00.0")],
            [("Intel(R) Arc(TM) A770 Graphics", 8 * 1024**3)],
        ),
        "pro_b50": (
            [_win_entry(0xE212, "Intel Arc Pro B50", vram_bytes=16 * 1024**3)],
            [_win_slot(0xE212, "0000:03:00.0")],
            None,
        ),
        "laptop_only_igpu": (
            [_win_entry(0x64A0, "Intel Lunar Lake Graphics", vram_bytes=128 * 1024**2)],
            [_win_slot(0x64A0, "0000:00:02.0")],
            [("Intel(R) Arc(TM) 140V Graphics [0x64a0]", 14 * 1024**3)],
        ),
        "no_intel_gpu": (
            [
                {
                    "DriverDesc": "NVIDIA GeForce RTX 4090",
                    "MatchingDeviceId": "pci\\ven_10de&dev_2704",
                    "DriverVersion": "32.0.15.6000",
                }
            ],
            [],
            None,
        ),
        "intel_no_driver": (
            [_win_entry(0xE20B, "Intel Arc B580", vram_bytes=12 * 1024**3, driver_version=None)],
            [_win_slot(0xE20B, "0000:03:00.0")],
            None,
        ),
    }
    entries, slots, clinfo = specs[pc]
    gpus = _scan_windows_pc(monkeypatch, entries, slots, clinfo)
    _assert_pc_expectations(pc, "windows", tmp_path, monkeypatch, caplog, gpus)
