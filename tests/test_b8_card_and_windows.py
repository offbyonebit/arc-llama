"""Tests for B8: small card detection, tuner context, shutdown grace, caps probe, and lock fixes."""

from __future__ import annotations

import subprocess
import sys
import types

from arc_llama.arch import Arch
from arc_llama.detect import DetectedGPU, _enrich_with_clinfo, _enrich_with_sycl_ls


def _gpu(pci: str, dev_id: int, name: str, vram_mb: int | None = None, notes: list[str] | None = None) -> DetectedGPU:
    return DetectedGPU(
        pci_slot=pci,
        device_id=dev_id,
        arch=Arch.BATTLEMAGE,
        name=name,
        driver=None,
        vram_mb=vram_mb,
        drm_card=None,
        drm_render=None,
        sysfs_path="",
        notes=list(notes or []),
    )


def test_h9_clinfo_and_sycl_ls_match_normalized_names_before_arc_fallback(monkeypatch) -> None:
    b580 = _gpu("0000:01:00.0", 0xE20B, "Arc B580", vram_mb=12288, notes=["device-ID fallback table"])
    b60 = _gpu("0000:02:00.0", 0xE211, "Arc Pro B60", vram_mb=24576, notes=["device-ID fallback table"])
    clinfo_out = (
        "  Device Name                                     Intel(R) Arc(TM) Pro B60 Graphics\n"
        "  Global memory size                              25769803776 (24GiB)\n"
        "  Device Name                                     Intel(R) Arc(TM) B580 Graphics\n"
        "  Global memory size                              12884901888 (12GiB)\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=clinfo_out, stderr=""),
    )
    _enrich_with_clinfo([b580, b60])
    assert b580.vram_mb == 12288
    assert b60.vram_mb == 24576
    assert any("B580" in n for n in b580.notes if n.startswith("OpenCL:"))
    assert any("B60" in n for n in b60.notes if n.startswith("OpenCL:"))

    b580_s = _gpu("0000:01:00.0", 0xE20B, "Arc B580")
    b60_s = _gpu("0000:02:00.0", 0xE211, "Arc Pro B60")
    sycl_out = (
        "[level_zero:gpu:0] Intel(R) Arc(TM) Pro B60 Graphics\n"
        "[level_zero:gpu:1] Intel(R) Arc(TM) B580 Graphics\n"
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=sycl_out, stderr=""),
    )
    _enrich_with_sycl_ls([b580_s, b60_s])
    assert b580_s._index == 1  # type: ignore[attr-defined]
    assert b60_s._index == 0  # type: ignore[attr-defined]
