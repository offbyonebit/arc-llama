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


async def test_h5_tuner_reads_model_own_ctx(tmp_path, monkeypatch) -> None:
    import httpx

    import arc_llama.tune as tune_mod
    from arc_llama.benchmark import BenchmarkResult
    from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
    from arc_llama.server_caps import ServerCaps

    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"0" * 16)
    cfg = Config(paths=PathsConfig(llama_server="/bin/true"))
    cfg.gpus = [GPUConfig(pci_slot="00:01.0", sycl_index=0, name="B60", vram_mb=24576, backend="vulkan", arch="battlemage")]
    cfg.models = [
        ModelConfig(
            name="m",
            path=str(model_file),
            port=18080,
            gpu_pci_slot="00:01.0",
            recipe={"ctx": 32768, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
        )
    ]
    seen_ctx: list[int] = []

    def fake_min_offload(_m, _vram, *, ctx, **_kw):
        seen_ctx.append(ctx)
        return 0

    async def fake_bench(*_a, **_kw):
        return BenchmarkResult(model="m", prompt_eval_tok_s=100.0, generation_tok_s=50.0)

    class _NoopClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(tune_mod, "_probe_offload_info", lambda _m, _g: tune_mod._OffloadInfo(n_layers=32, vram_mb=24576))
    monkeypatch.setattr(tune_mod, "min_moe_offload_layers", fake_min_offload)
    monkeypatch.setattr(tune_mod, "weight_tensor_table", lambda _p: {})
    monkeypatch.setattr(tune_mod, "benchmark_model", fake_bench)
    monkeypatch.setattr("arc_llama.launcher.probe_model_caps", lambda *_a, **_kw: ServerCaps(probed=True))
    monkeypatch.setattr("arc_llama.http_client.async_http_client", lambda **_kw: _NoopClient())
    await tune_mod.tune_model("http://127.0.0.1:11437", "m", apply=False, cfg=cfg)
    assert seen_ctx and all(c == 32768 for c in seen_ctx), seen_ctx


def test_h8_forced_stop_uses_minimum_wait_floors(monkeypatch) -> None:
    import arc_llama.launcher as launcher_mod

    waits: list[float] = []
    run_timeouts: list[float] = []

    class _FakeProc:
        pid = 43210

        def __init__(self) -> None:
            self.alive = True

        def poll(self):
            return None if self.alive else 0

        def wait(self, timeout: float = 0):
            waits.append(timeout)
            if timeout <= 0:
                raise subprocess.TimeoutExpired("fake", timeout)
            self.alive = False
            return 0

    plan = launcher_mod.LaunchPlan(
        argv=["llama-server"],
        env={},
        backend_url="http://127.0.0.1:18080",
        health_url="http://127.0.0.1:18080/health",
    )

    # POSIX: drain_seconds=0 still waits >= 5.0s after SIGKILL.
    waits.clear()
    monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(
        launcher_mod.signal,
        "SIGKILL",
        getattr(launcher_mod.signal, "SIGKILL", 9),
        raising=False,
    )
    monkeypatch.setattr(launcher_mod.os, "killpg", lambda *_a, **_kw: None, raising=False)
    srv = launcher_mod.LlamaServer(plan, "m")
    srv.process = _FakeProc()  # type: ignore[assignment]
    srv.stop(drain_seconds=0.0)
    assert waits == [0.0, 5.0]

    # Windows: drain_seconds=0 passes >= 10.0s to taskkill and >= 5.0s to proc.wait.
    waits.clear()
    run_timeouts.clear()
    monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(launcher_mod, "_send_ctrl_c", lambda _pid: False)
    monkeypatch.setattr(
        launcher_mod.subprocess,
        "run",
        lambda *_a, **kw: run_timeouts.append(kw["timeout"]) or types.SimpleNamespace(returncode=0),
    )
    srv_w = launcher_mod.LlamaServer(plan, "m")
    srv_w.process = _FakeProc()  # type: ignore[assignment]
    srv_w.stop(drain_seconds=0.0)
    assert run_timeouts == [10.0]
    assert waits == [0.0, 5.0]


def test_m6_build_plan_probes_per_model_oneapi_setvars(monkeypatch) -> None:
    from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
    from arc_llama.launcher import build_plan
    from arc_llama.server_caps import ServerCaps

    seen: list[dict] = []
    monkeypatch.setattr(
        "arc_llama.launcher.probe_server_caps",
        lambda _path, **kw: seen.append(kw) or ServerCaps(probed=True),
    )
    cfg = Config(
        paths=PathsConfig(
            llama_server="/bin/llama-server",
            oneapi_setvars="/opt/global/setvars.sh",
        )
    )
    model = ModelConfig(
        name="m",
        path="/m.gguf",
        port=18080,
        gpu_pci_slot="00:00.0",
        oneapi_setvars="/opt/model-only/setvars.sh",
    )
    gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
    build_plan(cfg, model, gpu)
    assert len(seen) == 1
    assert seen[0]["oneapi_setvars"] == "/opt/model-only/setvars.sh"
    assert isinstance(seen[0]["env"], dict)


def test_m7_resident_lock_contention_real_and_simulated_msvcrt(tmp_path, monkeypatch) -> None:
    import errno

    import pytest

    import arc_llama.launcher as launcher_mod

    lock_path = tmp_path / "resident.lock"
    first = launcher_mod._acquire_resident_lock(lock_path)
    try:
        with pytest.raises(OSError) as exc_info:
            launcher_mod._acquire_resident_lock(lock_path)
        assert exc_info.value.errno == errno.EBUSY
    finally:
        launcher_mod._release_lock_file(first)
    second = launcher_mod._acquire_resident_lock(lock_path)
    launcher_mod._release_lock_file(second)

    # Simulated Windows msvcrt path: plain OSError becomes EBUSY, release calls LK_UNLCK.
    calls: list[tuple[int, int]] = []
    held = [False]

    class _FakeMsvcrt:
        LK_NBLCK = 2
        LK_UNLCK = 0

        @staticmethod
        def locking(_fd: int, mode: int, nbytes: int) -> None:
            calls.append((mode, nbytes))
            if mode == 2:
                if held[0]:
                    raise OSError("Windows lock violation")
                held[0] = True
            elif mode == 0:
                held[0] = False

    monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
    monkeypatch.setitem(sys.modules, "msvcrt", _FakeMsvcrt)
    win_lock = tmp_path / "win-resident.lock"
    fh = launcher_mod._acquire_resident_lock(win_lock)
    assert win_lock.read_bytes() == b"0"
    with pytest.raises(OSError) as win_exc:
        launcher_mod._acquire_resident_lock(win_lock)
    assert win_exc.value.errno == errno.EBUSY
    launcher_mod._release_lock_file(fh)
    assert calls == [(2, 1), (2, 1), (0, 1)]


def test_l7_windows_zero_vram_falls_back_to_known_table(monkeypatch) -> None:
    import arc_llama.detect as detect_mod

    monkeypatch.setattr(
        detect_mod,
        "_winreg_display_class_entries",
        lambda: [
            {
                "DriverDesc": "Intel(R) Arc(TM) B580 Graphics",
                "MatchingDeviceId": "PCI\\VEN_8086&DEV_E20B",
                "DriverVersion": "32.0.101.8860",
                "HardwareInformation.qwMemorySize": 0,
                "HardwareInformation.qwMemorySize_type": detect_mod._REG_QWORD,
            }
        ],
    )
    monkeypatch.setattr(
        detect_mod,
        "_enum_pci_locations",
        lambda: [{"pci_slot": "0000:03:00.0", "device_id": 0xE20B, "bus": 3, "dev": 0, "func": 0}],
    )
    gpus = detect_mod._scan_windows()
    assert len(gpus) == 1
    assert gpus[0].vram_mb == 12288
    assert any("device-ID fallback table" in n for n in gpus[0].notes)
