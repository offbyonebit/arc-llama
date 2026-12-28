"""Tests for arc_llama.detect — GPU discovery without real hardware."""

from __future__ import annotations

import re
import subprocess

import pytest

from arc_llama.arch import Arch, Backend, hardware_support
from arc_llama.detect import (
    _REG_BINARY,
    _REG_QWORD,
    DetectedGPU,
    _enrich_with_clinfo,
    _parse_clinfo_devices,
    _parse_pnp_device_id,
    _parse_sycl_ls_level_zero,
    _scan_pci,
    _scan_windows,
    lspci_intel_gpus,
)


def test_battlemage_pro_ids_from_intel_xe_table():
    from arc_llama.arch import aot_arch_for, arch_for_device_id, known_vram_mib

    assert arch_for_device_id(0xE212) == (Arch.BATTLEMAGE, "Arc Pro B50")
    assert known_vram_mib(0xE212) == 16384
    assert arch_for_device_id(0xE222) == (Arch.BATTLEMAGE, "Arc Pro B65")
    assert arch_for_device_id(0xE223) == (Arch.BATTLEMAGE, "Arc Pro B70")
    assert known_vram_mib(0xE222) == 32768
    assert known_vram_mib(0xE223) == 32768
    assert aot_arch_for(0xE222) == "bmg-g31"
    assert aot_arch_for(0xE223) == "bmg-g31"
    # Existing BMG-G21 cards remain unchanged.
    assert (aot_arch_for(0xE20C), known_vram_mib(0xE20C)) == ("bmg-g21", 10240)
    assert (aot_arch_for(0xE20B), known_vram_mib(0xE20B)) == ("bmg-g21", 12288)
    assert (aot_arch_for(0xE212), known_vram_mib(0xE212)) == ("bmg-g21", 16384)
    assert (aot_arch_for(0xE211), known_vram_mib(0xE211)) == ("bmg-g21", 24576)


def test_hardware_support_distinguishes_validation_from_detection():
    assert hardware_support(0xE211, Arch.BATTLEMAGE, Backend.SYCL).status == "validated"
    assert hardware_support(0xE20B, Arch.BATTLEMAGE, Backend.SYCL).status == "detected"
    assert hardware_support(0, Arch.UNKNOWN, Backend.VULKAN).status == "unknown"


def _patch_pci_root(monkeypatch, fake_sys):
    """Point detect.Path('/sys/bus/pci/devices') at a fake sysfs tree."""
    from pathlib import Path as RealPath

    import arc_llama.detect as detect_mod

    def _fake_path(p, *args, **kwargs):
        if p == "/sys/bus/pci/devices":
            return RealPath(fake_sys)
        return RealPath(p, *args, **kwargs)

    monkeypatch.setattr(detect_mod, "Path", _fake_path)


@pytest.fixture
def make_class_entry():
    def _make(
        device_id,
        *,
        vram_raw=None,
        vram_type=None,
        driver_version="31.0.101.1",
        driver_desc="Intel Arc B580",
    ):
        entry = {
            "MatchingDeviceId": f"PCI\\VEN_8086&DEV_{device_id:04X}&SUBSYS_00000000&REV_00",
            "DriverDesc": driver_desc,
        }
        if driver_version is not None:
            entry["DriverVersion"] = driver_version
        if vram_raw is not None:
            entry["HardwareInformation.qwMemorySize"] = vram_raw
            entry["HardwareInformation.qwMemorySize_type"] = vram_type
        return entry

    return _make


@pytest.fixture
def make_pci_slot():
    def _make(device_id, slot="0000:03:00.0", source="cfgmgr32"):
        m = re.match(r"0000:([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-9a-fA-F])", slot)
        if not m:
            raise ValueError(f"bad slot {slot}")
        bus, dev, func = (int(x, 16) for x in m.groups())
        return {
            "hardware_id": f"PCI\\VEN_8086&DEV_{device_id:04X}&SUBSYS_00000000&REV_00",
            "device_id": device_id,
            "pci_slot": slot,
            "bus": bus,
            "dev": dev,
            "func": func,
            "source": source,
        }

    return _make


class TestParseClinfo:
    def test_single_device(self):
        text = """
  Device Name                                     Intel Arc Pro B60 Graphics
  Global memory size                              25769803776
"""
        out = _parse_clinfo_devices(text)
        assert out == [("Intel Arc Pro B60 Graphics", 25769803776)]

    def test_multiple_devices(self):
        text = """
  Device Name                                     Intel Arc Pro B60 Graphics
  Global memory size                              25769803776
  Device Name                                     Intel(R) UHD Graphics
  Global memory size                              4294967296
"""
        out = _parse_clinfo_devices(text)
        assert len(out) == 2
        assert out[0] == ("Intel Arc Pro B60 Graphics", 25769803776)
        assert out[1] == ("Intel(R) UHD Graphics", 4294967296)

    def test_no_match_returns_empty(self):
        assert _parse_clinfo_devices("") == []


class TestParsePnpDeviceId:
    def test_parses_dev_id(self):
        assert _parse_pnp_device_id(r"PCI\VEN_8086&DEV_E20B&SUBSYS_12345678&REV_01") == 0xE20B

    def test_lowercase_hex(self):
        assert _parse_pnp_device_id(r"pci\ven_8086&dev_e20b") == 0xE20B

    def test_malformed_returns_none(self):
        assert _parse_pnp_device_id(r"PCI\VEN_8086&SUBSYS_12345678") is None
        assert _parse_pnp_device_id("") is None
        assert _parse_pnp_device_id("not a pnp string") is None


class TestParseSyclLs:
    def test_with_explicit_index(self):
        text = "[level_zero:gpu:0] Intel Arc B580\n[level_zero:gpu:1] Intel Arc B580"
        assert _parse_sycl_ls_level_zero(text) == [
            (0, "Intel Arc B580"),
            (1, "Intel Arc B580"),
        ]

    def test_without_index(self):
        text = "[level_zero:gpu] Intel Arc B580\n[level_zero:gpu] Intel Arc B580"
        assert _parse_sycl_ls_level_zero(text) == [
            (0, "Intel Arc B580"),
            (1, "Intel Arc B580"),
        ]

    def test_ignores_other_backends(self):
        text = "[opencl:gpu:0] Intel Arc B580\n[level_zero:gpu:0] Intel Arc B580"
        assert _parse_sycl_ls_level_zero(text) == [(0, "Intel Arc B580")]


class TestScanPci:
    def test_finds_battlemage(self, make_sysfs_gpu, tmp_path, monkeypatch):
        fake_sys = tmp_path / "sys" / "bus" / "pci" / "devices"
        make_sysfs_gpu(slot="0000:03:00.0", device_id=0xE211, vram_bytes=24 * 1024 * 1024 * 1024)
        _patch_pci_root(monkeypatch, fake_sys)

        gpus = _scan_pci()

        assert len(gpus) == 1
        assert gpus[0].pci_slot == "0000:03:00.0"
        assert gpus[0].arch == Arch.BATTLEMAGE
        assert gpus[0].vram_mb == 24 * 1024

    def test_skips_non_intel_vendor(self, make_sysfs_gpu, tmp_path, monkeypatch):
        base = tmp_path / "sys" / "bus" / "pci" / "devices" / "0000:01:00.0"
        base.mkdir(parents=True)
        (base / "vendor").write_text("0x10DE\n")
        (base / "device").write_text("0x1234\n")
        (base / "class").write_text("0x030000\n")

        _patch_pci_root(monkeypatch, tmp_path / "sys" / "bus" / "pci" / "devices")
        assert _scan_pci() == []

    def test_notes_when_no_driver(self, make_sysfs_gpu, tmp_path, monkeypatch):
        make_sysfs_gpu(slot="0000:03:00.0", device_id=0xE211, driver="")
        _patch_pci_root(monkeypatch, tmp_path / "sys" / "bus" / "pci" / "devices")

        gpus = _scan_pci()

        assert any("No kernel driver" in n for n in gpus[0].notes)


class TestScanWindows:
    def test_finds_discrete_arc_from_registry_vram(
        self, monkeypatch, make_class_entry, make_pci_slot
    ):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [
                make_class_entry(
                    0xE20B,
                    vram_raw=12 * 1024**3,
                    vram_type=_REG_QWORD,
                )
            ],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0xE20B, "0000:03:00.0")],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        g = gpus[0]
        assert g.pci_slot == "0000:03:00.0"
        assert g.device_id == 0xE20B
        assert g.arch == Arch.BATTLEMAGE
        assert g.driver == "31.0.101.1"
        assert g.vram_mb == 12 * 1024
        assert any("HardwareInformation.qwMemorySize" in n for n in g.notes)

    def test_vram_from_reg_binary(self, monkeypatch, make_class_entry, make_pci_slot):
        import arc_llama.detect as dmod

        vram_bytes = 24 * 1024**3
        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [
                make_class_entry(
                    0xE211,
                    vram_raw=vram_bytes.to_bytes(8, "little"),
                    vram_type=_REG_BINARY,
                    driver_desc="Intel Arc Pro B60",
                )
            ],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0xE211, "0000:04:00.0")],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].vram_mb == 24 * 1024
        assert any("HardwareInformation.qwMemorySize" in n for n in gpus[0].notes)

    def test_vram_fallback_to_known_table(self, monkeypatch, make_class_entry, make_pci_slot):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [make_class_entry(0xE20B)],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0xE20B, "0000:03:00.0")],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].vram_mb == 12288
        assert any("device-ID fallback table" in n for n in gpus[0].notes)

    def test_undiscoverable_vram_note(self, monkeypatch, make_class_entry, make_pci_slot):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [make_class_entry(0x9999, driver_desc="Intel Mystery GPU")],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0x9999, "0000:03:00.0")],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].vram_mb is None
        assert any("not discoverable" in n for n in gpus[0].notes)

    def test_igpu_excluded(self, monkeypatch, make_class_entry, make_pci_slot):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [
                make_class_entry(0x64A0, driver_desc="Intel Lunar Lake Graphics"),
                make_class_entry(0xE20B),
            ],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [
                make_pci_slot(0x64A0, "0000:00:02.0"),
                make_pci_slot(0xE20B, "0000:03:00.0"),
            ],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].device_id == 0xE20B

    def test_localized_location_info_still_detects(
        self, monkeypatch, make_class_entry, make_pci_slot
    ):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [make_class_entry(0xE20B)],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0xE20B, "0000:05:00.0", source="LocationInformation")],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].pci_slot == "0000:05:00.0"
        assert any("LocationInformation" in n for n in gpus[0].notes)

    def test_no_driver_note(self, monkeypatch, make_class_entry, make_pci_slot):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [make_class_entry(0xE20B, driver_version=None)],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [make_pci_slot(0xE20B, "0000:03:00.0")],
        )

        gpus = _scan_windows()

        assert gpus[0].driver is None
        assert any("driver version not found" in n for n in gpus[0].notes)

    def test_two_identical_cards_get_distinct_slots(
        self, monkeypatch, make_class_entry, make_pci_slot
    ):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [
                make_class_entry(
                    0xE20B,
                    vram_raw=12 * 1024**3,
                    vram_type=_REG_QWORD,
                ),
                make_class_entry(
                    0xE20B,
                    vram_raw=12 * 1024**3,
                    vram_type=_REG_QWORD,
                ),
            ],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [
                make_pci_slot(0xE20B, "0000:04:00.0"),
                make_pci_slot(0xE20B, "0000:03:00.0"),
            ],
        )

        gpus = _scan_windows()

        assert len(gpus) == 2
        assert {g.pci_slot for g in gpus} == {"0000:03:00.0", "0000:04:00.0"}
        assert gpus[0].sycl_index_hint == 0
        assert gpus[1].sycl_index_hint == 1
        assert any("Multiple Intel GPUs" in n for n in gpus[0].notes)

    def test_unknown_slot_included_with_note(self, monkeypatch, make_class_entry):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod,
            "_winreg_display_class_entries",
            lambda: [make_class_entry(0xE20B)],
        )
        monkeypatch.setattr(
            dmod,
            "_enum_pci_locations",
            lambda: [
                {
                    "hardware_id": r"PCI\VEN_8086&DEV_E20B&SUBSYS_00000000&REV_00",
                    "device_id": 0xE20B,
                    "pci_slot": "unknown:PCI\\VEN_8086&DEV_E20B&SUBSYS_00000000&REV_00",
                    "bus": None,
                    "dev": None,
                    "func": None,
                    "source": "unknown",
                }
            ],
        )

        gpus = _scan_windows()

        assert len(gpus) == 1
        assert gpus[0].pci_slot.startswith("unknown:")
        assert any("synthetic slot" in n for n in gpus[0].notes)


_DISPLAY = "{4d36e968-e325-11ce-bfc1-08002be10318}"
_SYSTEM = "{4d36e97d-e325-11ce-bfc1-08002be10318}"


class _FakeWinreg:
    """The registry subset _enum_pci_locations reads: Enum\\PCI\\<hw>\\<instance>."""

    HKEY_LOCAL_MACHINE = "HKLM"

    def __init__(self, devices: dict[str, dict[str, dict]]):
        self.tree = devices

    class _Key:
        def __init__(self, node):
            self.node = node

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def OpenKey(self, parent, path):  # noqa: N802 - winreg API name
        node = self.tree if parent == self.HKEY_LOCAL_MACHINE else parent.node
        if path not in node:
            raise OSError(path)
        return self._Key(node[path])

    def EnumKey(self, key, index):  # noqa: N802
        children = [name for name, value in key.node.items() if isinstance(value, dict)]
        if index >= len(children):
            raise OSError("no more keys")
        return children[index]

    def QueryValueEx(self, key, name):  # noqa: N802
        if name not in key.node:
            raise OSError(name)
        return key.node[name], 1


class TestEnumPciLocations:
    """The B60 on a real Windows host: one display function behind PCIe switch
    ports and an audio function, all in the Battlemage device-ID range."""

    @pytest.fixture
    def b60_registry(self, monkeypatch):
        import sys

        import arc_llama.detect as dmod

        inst = "8&326C2C08&0&00080000020A"
        devices = {
            "VEN_8086&DEV_E211&SUBSYS_60231849&REV_00": {
                inst: {"ClassGUID": _DISPLAY, "LocationInformation": "PCI bus 6, device 0, function 0"}
            },
            "VEN_8086&DEV_E2F0&SUBSYS_00008086&REV_00": {"6&1": {"ClassGUID": _SYSTEM}},
            "VEN_8086&DEV_E2F1&SUBSYS_00008086&REV_00": {"7&2": {"ClassGUID": _SYSTEM}},
            "VEN_8086&DEV_E2F7&SUBSYS_60231849&REV_00": {"8&3": {"ClassGUID": _SYSTEM.upper()}},
            "VEN_8086&DEV_E2FF&SUBSYS_00000000&REV_01": {"5&4": {"ClassGUID": _SYSTEM}},
            "VEN_10DE&DEV_2684&SUBSYS_00000000&REV_A1": {"4&5": {"ClassGUID": _DISPLAY}},
        }
        fake = _FakeWinreg({"SYSTEM\\CurrentControlSet\\Enum\\PCI": devices})
        monkeypatch.setitem(sys.modules, "winreg", fake)
        monkeypatch.setattr(dmod.sys, "platform", "win32")
        calls: list[str] = []

        def fake_bdf(instance_id):
            calls.append(instance_id)
            # The real CM_Locate_DevNodeW fails without the enumerator prefix.
            return (6, 0, 0) if instance_id.startswith("PCI\\") else None

        monkeypatch.setattr(dmod, "_cfgmgr32_bdf", fake_bdf)
        return devices, calls

    def test_only_display_functions_are_listed(self, b60_registry):
        from arc_llama.detect import _enum_pci_locations

        slots = _enum_pci_locations()

        assert [s["device_id"] for s in slots] == [0xE211]

    def test_cfgmgr32_gets_the_full_instance_id(self, b60_registry):
        from arc_llama.detect import _enum_pci_locations

        _, calls = b60_registry
        slots = _enum_pci_locations()

        assert calls == ["PCI\\VEN_8086&DEV_E211&SUBSYS_60231849&REV_00\\8&326C2C08&0&00080000020A"]
        assert slots[0]["pci_slot"] == "0000:06:00.0"
        assert slots[0]["source"] == "cfgmgr32"

    def test_location_string_fallback(self, b60_registry, monkeypatch):
        import arc_llama.detect as dmod

        monkeypatch.setattr(dmod, "_cfgmgr32_bdf", lambda _id: None)
        slots = dmod._enum_pci_locations()

        assert slots[0]["pci_slot"] == "0000:06:00.0"
        assert slots[0]["source"] == "LocationInformation"

    def test_instance_without_class_is_kept(self, b60_registry):
        from arc_llama.detect import _enum_pci_locations

        devices, _ = b60_registry
        devices["VEN_8086&DEV_E20B&SUBSYS_00000000&REV_00"] = {"9&6": {}}
        slots = _enum_pci_locations()

        assert sorted(s["device_id"] for s in slots) == [0xE20B, 0xE211]


class TestEnrichWithClinfo:
    def test_enrich_vram_from_clinfo(self):
        gpu = DetectedGPU(
            pci_slot="0000:03:00.0",
            device_id=0xE211,
            arch=Arch.BATTLEMAGE,
            name="Arc Pro B60",
            driver="xe",
            vram_mb=None,
            drm_card="card1",
            drm_render="renderD128",
            sysfs_path="/sys/...",
        )
        _enrich_with_clinfo([gpu])
        # clinfo probably not installed in CI, so this is a no-op.
        # We just assert it doesn't crash.
        assert gpu.vram_mb is None or isinstance(gpu.vram_mb, int)

    # Captured-style clinfo block for an 8 GB A770 (same PCI ID 0x56A0 as 16 GB).
    A770_8GB_CLINFO = (
        "Number of platforms                               1\n"
        "  Platform Name                                   Intel(R) OpenCL Graphics\n"
        "Number of devices                                 1\n"
        "  Device Name                                     Intel(R) Arc(TM) A770 Graphics\n"
        "  Device Vendor                                   Intel(R) Corporation\n"
        "  Global memory size                              8319852544 (7.748GiB)\n"
    )

    @staticmethod
    def _fake_clinfo(monkeypatch, text):
        import arc_llama.detect as dmod

        monkeypatch.setattr(
            dmod.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=text, stderr=""),
        )

    def test_clinfo_overrides_table_vram(self, make_sysfs_gpu, tmp_path, monkeypatch):
        # Linux i915: no mem_info_vram_total, so the table says 16 GB.
        make_sysfs_gpu(slot="0000:03:00.0", device_id=0x56A0, vram_bytes=None, driver="i915")
        _patch_pci_root(monkeypatch, tmp_path / "sys" / "bus" / "pci" / "devices")
        gpus = _scan_pci()
        assert gpus[0].vram_mb == 16384

        self._fake_clinfo(monkeypatch, self.A770_8GB_CLINFO)
        _enrich_with_clinfo(gpus)

        assert gpus[0].vram_mb == 8319852544 // (1024 * 1024)
        assert any("OpenCL global memory size" in n for n in gpus[0].notes)

    def test_clinfo_does_not_override_measured_vram(self, monkeypatch):
        gpu = DetectedGPU(
            pci_slot="0000:03:00.0",
            device_id=0x56A0,
            arch=Arch.ALCHEMIST,
            name="Arc A770",
            driver="xe",
            vram_mb=16384,  # from sysfs / registry, no table note
            drm_card="card1",
            drm_render="renderD128",
            sysfs_path="/sys/...",
        )
        self._fake_clinfo(monkeypatch, self.A770_8GB_CLINFO)
        _enrich_with_clinfo([gpu])
        assert gpu.vram_mb == 16384

    def test_clinfo_overrides_windows_table_name_marker(self, monkeypatch):
        gpu = DetectedGPU(
            pci_slot="PCI\\VEN_8086&DEV_56A0",
            device_id=0x56A0,
            arch=Arch.ALCHEMIST,
            name="Intel(R) Arc(TM) A770 Graphics (VRAM from device-ID table)",
            driver=None,
            vram_mb=16384,
            drm_card=None,
            drm_render=None,
            sysfs_path="",
        )
        self._fake_clinfo(monkeypatch, self.A770_8GB_CLINFO)
        _enrich_with_clinfo([gpu])
        assert gpu.vram_mb == 8319852544 // (1024 * 1024)


class TestLspciIntelGpus:
    def test_returns_empty_when_missing(self, monkeypatch):
        def _fake_run(*a, **k):
            return subprocess.CompletedProcess(args=a, returncode=1, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        assert lspci_intel_gpus() == ""

    def test_filters_intel_display(self, monkeypatch: pytest.MonkeyPatch):
        import sys

        if sys.platform == "win32":
            pytest.skip("lspci is not available on Windows")
        fake_out = """
00:02.0 VGA compatible controller [0300]: Intel Corporation Device [8086:E211] (rev 01)
01:00.0 VGA compatible controller [0300]: NVIDIA Corporation Device [10de:1234]
"""

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fake_out, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        result = lspci_intel_gpus()
        assert "8086:E211" in result
        assert "10de:1234" not in result


class TestScanPciWindows:
    def test_detects_intel_arc_b60(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.arch import Arch
        from arc_llama.detect import _scan_pci_windows

        fake_wmic = """
Name=Intel(R) Arc(TM) Pro B60 Graphics
PNPDeviceID=PCI\\VEN_8086&DEV_E211&SUBSYS_00000000&REV_00\\4&1A24F4D7&0&0008
AdapterRAM=25769803776

Name=NVIDIA GeForce RTX 4090
PNPDeviceID=PCI\\VEN_10DE&DEV_2684&SUBSYS_00000000&REV_00\\4&12345678&0&0008
AdapterRAM=25769803776
"""

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fake_wmic, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        gpus = _scan_pci_windows()
        assert len(gpus) == 1
        assert gpus[0].device_id == 0xE211
        assert gpus[0].arch == Arch.BATTLEMAGE
        assert gpus[0].vram_mb == 24576

    def test_returns_empty_on_wmic_failure(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.detect import _scan_pci_windows

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        assert _scan_pci_windows() == []

    def test_uses_table_vram_when_adapter_ram_missing(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.detect import _scan_pci_windows

        fake_wmic = """
Name=Intel(R) Arc(TM) A770 Graphics
PNPDeviceID=PCI\\VEN_8086&DEV_56A0&SUBSYS_00000000&REV_00\\4&12345678&0&0008
AdapterRAM=
"""

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fake_wmic, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        gpus = _scan_pci_windows()
        assert len(gpus) == 1
        assert gpus[0].vram_mb == 16384

    def test_prefers_table_vram_when_adapter_ram_saturates(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.detect import _scan_pci_windows

        # Win32_VideoController.AdapterRAM saturates at ~2 GiB for cards with
        # more memory; the known-size table should override it.
        fake_wmic = """
Name=Intel(R) Arc(TM) Pro B60 Graphics
PNPDeviceID=PCI\\VEN_8086&DEV_E211&SUBSYS_00000000&REV_00\\4&12345678&0&0008
AdapterRAM=2147479552
"""

        def _fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fake_wmic, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        gpus = _scan_pci_windows()
        assert len(gpus) == 1
        assert gpus[0].vram_mb == 24576

    def test_powershell_format_fallback(self, monkeypatch: pytest.MonkeyPatch):
        from arc_llama.detect import _scan_pci_windows

        # First call (wmic) fails; second call (powershell) returns Format-List output.
        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[0] == "wmic":
                return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="")
            # powershell.exe output
            stdout = (
                "\n"
                "Name        : Intel(R) Arc(TM) A770 Graphics\n"
                "PNPDeviceID : PCI\\VEN_8086&DEV_56A0&SUBSYS_00000000&REV_00\\4&12345678&0&0008\n"
                "AdapterRAM  : 4294967296\n"
                "\n"
            )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=stdout, stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        gpus = _scan_pci_windows()
        assert len(gpus) == 1
        assert gpus[0].device_id == 0x56A0
        # The known-size table (16 GiB) overrides the parsed AdapterRAM.
        assert gpus[0].vram_mb == 16384
        assert any(c[0] == "powershell.exe" for c in calls)


def test_panther_and_wildcat_lake_ids_resolve_as_detected():
    from arc_llama.arch import (
        PANTHER_LAKE_IDS,
        WILDCAT_LAKE_IDS,
        Arch,
        Backend,
        arch_for_device_id,
        hardware_support,
        profile_for,
    )

    assert len(PANTHER_LAKE_IDS) == 13
    for dev_id in PANTHER_LAKE_IDS:
        arch, name = arch_for_device_id(dev_id)
        assert arch is Arch.PANTHER_LAKE
        assert name == "Panther Lake iGPU"
        assert hardware_support(dev_id, arch, Backend.SYCL).status == "detected"
        assert profile_for(arch).arch is Arch.PANTHER_LAKE

    assert len(WILDCAT_LAKE_IDS) == 2
    for dev_id in WILDCAT_LAKE_IDS:
        arch, name = arch_for_device_id(dev_id)
        assert arch is Arch.WILDCAT_LAKE
        assert name == "Wildcat Lake iGPU"
        assert hardware_support(dev_id, arch, Backend.SYCL).status == "detected"
        assert profile_for(arch).arch is Arch.WILDCAT_LAKE


def test_existing_gpu_id_tables_unchanged_and_no_overlap():
    from arc_llama.arch import (
        ALCHEMIST_IDS,
        BATTLEMAGE_IDS,
        LUNAR_LAKE_IDS,
        PANTHER_LAKE_IDS,
        WILDCAT_LAKE_IDS,
        Arch,
        arch_for_device_id,
    )

    existing = (
        (ALCHEMIST_IDS, Arch.ALCHEMIST),
        (BATTLEMAGE_IDS, Arch.BATTLEMAGE),
        (LUNAR_LAKE_IDS, Arch.LUNAR_LAKE),
    )
    existing_keys: set[int] = set()
    for table, expected_arch in existing:
        for dev_id, expected_name in table.items():
            assert dev_id not in existing_keys
            existing_keys.add(dev_id)
            assert arch_for_device_id(dev_id) == (expected_arch, expected_name)
    assert existing_keys.isdisjoint(PANTHER_LAKE_IDS)
    assert existing_keys.isdisjoint(WILDCAT_LAKE_IDS)
    assert set(PANTHER_LAKE_IDS).isdisjoint(WILDCAT_LAKE_IDS)


def test_scan_windows_lists_panther_and_wildcat_lake_without_affecting_b580(monkeypatch):
    from arc_llama import detect
    from arc_llama.arch import Arch

    def _run(dev_ids: list[int]):
        slots = [
            {
                "device_id": dev_id,
                "pci_slot": f"0000:{i:02x}:00.0",
                "bus": i,
                "dev": 0,
                "func": 0,
            }
            for i, dev_id in enumerate(dev_ids)
        ]
        monkeypatch.setattr(detect, "_winreg_display_class_entries", lambda: [])
        monkeypatch.setattr(detect, "_enum_pci_locations", lambda: slots)
        return detect._scan_windows()

    ptl = _run([0xB080])
    assert len(ptl) == 1
    assert (ptl[0].arch, ptl[0].name) == (Arch.PANTHER_LAKE.value, "Panther Lake iGPU")

    wcl = _run([0xFD80])
    assert len(wcl) == 1
    assert (wcl[0].arch, wcl[0].name) == (Arch.WILDCAT_LAKE.value, "Wildcat Lake iGPU")

    mixed = _run([0xB080, 0xFD80, 0xE20B])
    by_id = {g.device_id: g for g in mixed}
    assert set(by_id) == {0xB080, 0xFD80, 0xE20B}
    assert (by_id[0xB080].arch, by_id[0xB080].name) == (Arch.PANTHER_LAKE.value, "Panther Lake iGPU")
    assert (by_id[0xFD80].arch, by_id[0xFD80].name) == (Arch.WILDCAT_LAKE.value, "Wildcat Lake iGPU")
    assert by_id[0xE20B].arch == Arch.BATTLEMAGE.value
    assert by_id[0xE20B].name == "Arc B580"


def test_unknown_arch_falls_back_and_preserves_config_value(tmp_path):
    from arc_llama.arch import Arch
    from arc_llama.config import Config, GPUConfig, ModelConfig, load_config
    from arc_llama.launcher import build_model_env
    from arc_llama.models import add_local_model
    from arc_llama.recipes import KVCacheType, new_model_kv_type

    assert Arch("future_xe4") is Arch.UNKNOWN
    assert Arch("") is Arch.UNKNOWN

    cfg_path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:00:02.0",
                sycl_index=0,
                arch="future_xe4",
                vram_mb=16384,
                backend="vulkan",
            )
        ]
    )
    cfg.save(cfg_path)
    loaded = load_config(cfg_path)
    gpu = loaded.gpus[0]
    assert gpu.arch == "future_xe4"

    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"GGUF" + b"\x00" * 64)
    model = ModelConfig(
        name="tiny",
        path=str(model_path),
        gpu_pci_slot=gpu.pci_slot,
        port=8080,
    )
    env = build_model_env(loaded, model, gpu)
    assert isinstance(env, dict)
    assert new_model_kv_type(gpu.arch, gpu.backend) is KVCacheType.Q8_0

    registered = add_local_model(
        loaded, name="tiny", path=str(model_path), gpu_pci_slot=gpu.pci_slot
    )
    assert registered.name == "tiny"
    loaded.save(cfg_path)
    assert 'arch = "future_xe4"' in cfg_path.read_text(encoding="utf-8")

