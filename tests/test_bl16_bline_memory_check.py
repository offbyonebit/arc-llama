"""Regression tests for B-Line memory checks and emergency RAM guard (BL16)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc_llama import bline_runtime as bline
from arc_llama import gpu_ownership
from arc_llama import router as router_mod
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.failures import StartupFailureError
from arc_llama.launcher import LaunchPlan, LlamaServer, build_plan
from arc_llama.preflight import preflight_launch
from arc_llama.router import Router, estimate_model_vram_quick_mb, guard_vram_mb

SLOT = "0000:03:00.0"
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")


def _set_meminfo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    total_gib: float,
    available_gib: float,
) -> None:
    proc_root = tmp_path / "proc"
    proc_root.mkdir(parents=True, exist_ok=True)
    total_kb = int(total_gib * 1024 * 1024)
    avail_kb = int(available_gib * 1024 * 1024)
    (proc_root / "meminfo").write_text(
        f"MemTotal:       {total_kb} kB\n"
        f"MemFree:        {avail_kb} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
    )
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)


def _env(argv: list[str]) -> dict[str, str | None]:
    pairs = [argv[i + 1].partition("=") for i, arg in enumerate(argv) if arg == "-e"]
    return {name: value if eq else None for name, eq, value in pairs}


def _make_cfg(
    tmp_path: Path,
    *,
    vram_mb: int = 24382,
    bline_env: dict[str, str] | None = None,
) -> Config:
    pack = tmp_path / "pack"
    drafter = tmp_path / "drafter"
    pack.mkdir(parents=True, exist_ok=True)
    drafter.mkdir(parents=True, exist_ok=True)
    gguf = tmp_path / "llama.gguf"
    if not gguf.exists():
        gguf.write_bytes(b"GGUF" + bytes(200_000))
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="Arc B60", vram_mb=vram_mb, sycl_index=0, arch="bmg")]
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.bline.image = bline.BLINE_RELEASES[0].image
    cfg.models = [
        ModelConfig(
            name="qwen4",
            path=str(pack),
            drafter_path=str(drafter),
            port=18990,
            gpu_pci_slot=SLOT,
            engine="bline",
            bline_preset="qwen4-35b-a3b-24gb",
            env=dict(bline_env or {}),
        ),
        ModelConfig(
            name="llama",
            path=str(gguf),
            port=18991,
            gpu_pci_slot=SLOT,
        ),
    ]
    return cfg


def test_bline_32gb_pc_uses_low_ram_and_emergency_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.launcher.host_memory_pressure", gpu_ownership.host_memory_pressure)
    cfg = _make_cfg(tmp_path)
    model, gpu = cfg.models[0], cfg.gpus[0]

    # 32 GB total, 26 GiB free -> auto low-RAM passes pre-load check.
    _set_meminfo(tmp_path, monkeypatch, total_gib=32, available_gib=26)
    bline.check_bline_memory_fit(model, gpu)

    # Emergency guard allows 8 GiB free (above 4 GiB floor) and trips at 3 GiB free.
    bline_srv = LlamaServer(
        LaunchPlan(
            argv=["docker", "run", "bline"],
            env={},
            host_ram_reserve_mb=bline.BLINE_EMERGENCY_RAM_RESERVE_MB,
        ),
        "qwen4",
    )
    _set_meminfo(tmp_path, monkeypatch, total_gib=32, available_gib=8)
    assert bline_srv._check_host_memory_pressure() is None
    _set_meminfo(tmp_path, monkeypatch, total_gib=32, available_gib=3)
    tripped = bline_srv._check_host_memory_pressure()
    assert tripped is not None
    assert tripped["reserved_host_mb"] == bline.BLINE_EMERGENCY_RAM_RESERVE_MB

    # Forcing full RAM on 32 GB refuses before loading and suggests low-RAM settings.
    forced = _make_cfg(tmp_path, bline_env={"XEN_PLE_RESIDENT": "1"}).models[0]
    _set_meminfo(tmp_path, monkeypatch, total_gib=32, available_gib=26)
    with pytest.raises(StartupFailureError) as caught:
        bline.check_bline_memory_fit(forced, gpu)
    assert caught.value.category == "out_of_memory"
    assert caught.value.details["suggest_low_ram"] is True
    assert caught.value.details["forced_full_ram"] is True
    assert "XEN_PLE_RESIDENT=0" in caught.value.action

    # Very low free RAM (8 GiB < 8 + 4 GiB) refuses before loading even in low-RAM mode.
    _set_meminfo(tmp_path, monkeypatch, total_gib=32, available_gib=8)
    with pytest.raises(StartupFailureError) as low_err:
        bline.check_bline_memory_fit(model, gpu)
    assert low_err.value.category == "out_of_memory"
    assert low_err.value.details["suggest_low_ram"] is False


def test_bline_40gb_pc_avoids_12gb_cutoff_and_offers_low_ram_if_forced_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.launcher.host_memory_pressure", gpu_ownership.host_memory_pressure)
    cfg = _make_cfg(tmp_path)
    model, gpu = cfg.models[0], cfg.gpus[0]

    _set_meminfo(tmp_path, monkeypatch, total_gib=40, available_gib=34)
    bline.check_bline_memory_fit(model, gpu)

    # 7 GiB free survives B-Line's 4 GiB emergency floor (would have tripped old 12 GiB llama.cpp guard).
    bline_srv = LlamaServer(
        LaunchPlan(
            argv=["docker", "run", "bline"],
            env={},
            host_ram_reserve_mb=bline.BLINE_EMERGENCY_RAM_RESERVE_MB,
        ),
        "qwen4",
    )
    _set_meminfo(tmp_path, monkeypatch, total_gib=40, available_gib=7)
    assert bline_srv._check_host_memory_pressure() is None

    # Default llama.cpp guard still trips at 7 GiB free on a 40 GB PC (12 GiB reserve).
    llama_srv = LlamaServer(LaunchPlan(argv=["llama-server"], env={}), "llama")
    assert llama_srv._check_host_memory_pressure() == {
        "available_host_mb": 7 * 1024,
        "reserved_host_mb": 12 * 1024,
    }

    # Forcing XEN_PLE_RESIDENT=1 with 30 GiB free refuses with low-RAM offer.
    forced = _make_cfg(tmp_path, bline_env={"XEN_PLE_RESIDENT": "1"}).models[0]
    _set_meminfo(tmp_path, monkeypatch, total_gib=40, available_gib=30)
    with pytest.raises(StartupFailureError) as caught:
        bline.check_bline_memory_fit(forced, gpu)
    assert caught.value.details["suggest_low_ram"] is True
    assert "XEN_PLE_RESIDENT=0" in caught.value.action


@LINUX
def test_bline_48gb_and_64gb_pcs_and_launch_plan_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.launcher.host_memory_pressure", gpu_ownership.host_memory_pressure)
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])

    # 48 GB total, 42 GiB free: auto low-RAM active in default mode.
    cfg = _make_cfg(tmp_path)
    _set_meminfo(tmp_path, monkeypatch, total_gib=48, available_gib=42)
    bline.check_bline_memory_fit(cfg.models[0], cfg.gpus[0])
    plan_48 = build_plan(cfg, cfg.models[0], cfg.gpus[0])
    assert plan_48.host_ram_reserve_mb == bline.BLINE_EMERGENCY_RAM_RESERVE_MB
    assert _env(plan_48.argv)["XEN_PLE_RESIDENT"] == "0"
    assert _env(plan_48.argv)["XEN_PREFIX_CACHE_GIB"] == "3"

    # 48 GB explicit full-RAM with 42 GiB free passes pre-load and survives 10 GiB free during load.
    cfg_full = _make_cfg(tmp_path, bline_env={"XEN_PLE_RESIDENT": "1"})
    bline.check_bline_memory_fit(cfg_full.models[0], cfg_full.gpus[0])
    srv_48 = LlamaServer(build_plan(cfg_full, cfg_full.models[0], cfg_full.gpus[0]), "qwen4")
    _set_meminfo(tmp_path, monkeypatch, total_gib=48, available_gib=10)
    assert srv_48._check_host_memory_pressure() is None

    # 48 GB explicit full-RAM with 25 GiB free refuses before loading with low-RAM offer.
    _set_meminfo(tmp_path, monkeypatch, total_gib=48, available_gib=25)
    with pytest.raises(StartupFailureError) as caught:
        bline.check_bline_memory_fit(cfg_full.models[0], cfg_full.gpus[0])
    assert caught.value.details["suggest_low_ram"] is True

    # 64 GB with 52 GiB free uses full-RAM defaults (does not inject XEN_PLE_RESIDENT=0).
    _set_meminfo(tmp_path, monkeypatch, total_gib=64, available_gib=52)
    bline.check_bline_memory_fit(cfg.models[0], cfg.gpus[0])
    env_64_full = _env(build_plan(cfg, cfg.models[0], cfg.gpus[0]).argv)
    assert "XEN_PLE_RESIDENT" not in env_64_full

    # 64 GB with only 22 GiB free auto-switches to low-RAM so it still loads.
    _set_meminfo(tmp_path, monkeypatch, total_gib=64, available_gib=22)
    bline.check_bline_memory_fit(cfg.models[0], cfg.gpus[0])
    env_64_low = _env(build_plan(cfg, cfg.models[0], cfg.gpus[0]).argv)
    assert env_64_low["XEN_PLE_RESIDENT"] == "0"
    assert env_64_low["XEN_PREFIX_CACHE_GIB"] == "3"


def test_bline_vram_guard_and_snapshot_mock_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, vram_mb=16384)
    _set_meminfo(tmp_path, monkeypatch, total_gib=64, available_gib=52)

    with pytest.raises(StartupFailureError) as caught:
        bline.check_bline_memory_fit(cfg.models[0], cfg.gpus[0])
    assert caught.value.category == "out_of_memory"
    assert caught.value.details["required_vram_mb"] == 22528
    assert caught.value.details["available_vram_mb"] == 16384

    # When _host_ram_gib is monkeypatched to a different total, host_ram_snapshot does not leak live /proc available RAM.
    _set_meminfo(tmp_path, monkeypatch, total_gib=16, available_gib=4)
    monkeypatch.setattr(bline, "_host_ram_gib", lambda: 62.0)
    assert bline.host_ram_snapshot() == (62.0, None)

    # Legacy 0-arg host_memory_pressure mock does not crash _check_host_memory_pressure.
    monkeypatch.setattr("arc_llama.launcher.host_memory_pressure", lambda: None)
    srv = LlamaServer(
        LaunchPlan(argv=["docker", "run", "bline"], env={}, host_ram_reserve_mb=4096),
        "qwen4",
    )
    assert srv._check_host_memory_pressure() is None


@LINUX
async def test_bline_folder_preflight_skips_gguf_and_preserves_running_model_on_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    _set_meminfo(tmp_path, monkeypatch, total_gib=16, available_gib=12)

    cfg = _make_cfg(tmp_path)
    bline_model, gpu = cfg.models[0], cfg.gpus[0]

    # GGUF estimators return None immediately without touching GGUF readers.
    def _boom(*_a: object, **_k: object) -> None:
        raise AssertionError("GGUF reader must not be called for B-Line")

    monkeypatch.setattr(router_mod, "gguf_weight_bytes", _boom)
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", _boom)
    assert guard_vram_mb(cfg, bline_model, gpu) is None
    assert estimate_model_vram_quick_mb(bline_model) is None

    # Folder model + folder drafter pass preflight_launch without being rejected as "not a file".
    monkeypatch.setattr("arc_llama.preflight.check_gpu_ownership", lambda *_a, **_k: None)
    monkeypatch.setattr("arc_llama.preflight._check_port", lambda *_a, **_k: None)
    plan = build_plan(cfg, bline_model, gpu)
    preflight_launch(bline_model, gpu, plan)

    # Router refuses B-Line on 16 GB PC without calling GGUF readers or evicting the running llama model.
    rt = Router(cfg)
    evicted: list[str] = []

    class _RunningLlama:
        def __init__(self, p: LaunchPlan):
            self.plan = p
            self.process = SimpleNamespace(pid=4444, poll=lambda: None)
            self.is_running = True
            self.ready = True

        async def astop(self, **_k: object) -> None:
            evicted.append("llama")
            self.is_running = False
            self.ready = False

    rt._servers["llama"] = _RunningLlama(rt._servers["llama"].plan)  # type: ignore[assignment]
    monkeypatch.setattr(rt, "_clear_dead_containers", lambda *_a: _noop_async())
    monkeypatch.setattr(rt, "recheck_bline", lambda *_a: _noop_async())

    with pytest.raises(StartupFailureError) as caught:
        await rt.ensure_active("qwen4")
    assert caught.value.category == "out_of_memory"
    assert "32 GB" in caught.value.message
    assert evicted == []


async def _noop_async() -> None:
    return None


def test_bl16_r1_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arc_llama.launcher.host_memory_pressure", gpu_ownership.host_memory_pressure)
    cfg = _make_cfg(tmp_path)
    gpu = cfg.gpus[0]

    # 1. Mocking _host_ram_gib even within 0.5 GiB of live MemTotal must NOT leak live MemAvailable.
    _set_meminfo(tmp_path, monkeypatch, total_gib=62.3, available_gib=10.0)
    with monkeypatch.context() as mp:
        mp.setattr(bline, "_host_ram_gib", lambda: 62.0)
        assert bline.host_ram_snapshot() == (62.0, None)

    # 2. Muse Glimmer on 16 GB PC passes pre-load and enforces exact 4 GiB emergency floor (not 2 GiB).
    glimmer_model = ModelConfig(
        name="glimmer",
        path=str(tmp_path / "pack"),
        drafter_path=str(tmp_path / "drafter"),
        port=18995,
        gpu_pci_slot=SLOT,
        engine="bline",
        bline_preset="muse-glimmer-1.5-30b-24gb",
    )
    _set_meminfo(tmp_path, monkeypatch, total_gib=16.0, available_gib=14.0)
    bline.check_bline_memory_fit(glimmer_model, gpu)
    glimmer_srv = LlamaServer(
        LaunchPlan(
            argv=["docker", "run", "bline"],
            env={},
            host_ram_reserve_mb=bline.BLINE_EMERGENCY_RAM_RESERVE_MB,
        ),
        "glimmer",
    )
    _set_meminfo(tmp_path, monkeypatch, total_gib=16.0, available_gib=5.0)
    assert glimmer_srv._check_host_memory_pressure() is None
    _set_meminfo(tmp_path, monkeypatch, total_gib=16.0, available_gib=3.0)
    tripped = glimmer_srv._check_host_memory_pressure()
    assert tripped is not None
    assert tripped["reserved_host_mb"] == bline.BLINE_EMERGENCY_RAM_RESERVE_MB

    # 3. Non-canonical XEN_PLE_RESIDENT="true" is validated conservatively as full-RAM.
    weird_env = _make_cfg(tmp_path, bline_env={"XEN_PLE_RESIDENT": "true"}).models[0]
    _set_meminfo(tmp_path, monkeypatch, total_gib=48.0, available_gib=25.0)
    with pytest.raises(StartupFailureError) as caught:
        bline.check_bline_memory_fit(weird_env, gpu)
    assert caught.value.details["suggest_low_ram"] is True
    assert caught.value.details["forced_full_ram"] is True

    # 4. Large XEN_PREFIX_CACHE_GIB increases needed_gib; non-numeric value does not crash.
    big_cache = _make_cfg(
        tmp_path, bline_env={"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "20"}
    ).models[0]
    _set_meminfo(tmp_path, monkeypatch, total_gib=32.0, available_gib=20.0)
    with pytest.raises(StartupFailureError) as cache_err:
        bline.check_bline_memory_fit(big_cache, gpu)
    assert cache_err.value.details["required_ram_gib"] == pytest.approx(29.0)
    bad_cache = _make_cfg(
        tmp_path, bline_env={"XEN_PLE_RESIDENT": "0", "XEN_PREFIX_CACHE_GIB": "abc"}
    ).models[0]
    bline.check_bline_memory_fit(bad_cache, gpu)

    # 5. Built LaunchPlan.bline_low_ram pins check_bline_memory_fit to avoid TOCTOU mismatch.
    _set_meminfo(tmp_path, monkeypatch, total_gib=64.0, available_gib=32.5)
    full_plan = LaunchPlan(argv=["docker", "run", "bline"], env={}, bline_low_ram=False)
    with pytest.raises(StartupFailureError) as toctou_err:
        bline.check_bline_memory_fit(cfg.models[0], gpu, plan=full_plan)
    assert toctou_err.value.details["suggest_low_ram"] is True

    # 6. Corrupt/zero/negative/missing/non-Linux meminfo returns None safely.
    proc_root = tmp_path / "bad_proc"
    proc_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)
    (proc_root / "meminfo").write_text("MemTotal: 0 kB\nMemAvailable: 0 kB\n")
    assert gpu_ownership.host_memory_mb() is None
    (proc_root / "meminfo").write_text("MemTotal: 32000 kB\nMemAvailable: -5 kB\n")
    assert gpu_ownership.host_memory_mb() is None
    (proc_root / "meminfo").unlink()
    assert gpu_ownership.host_memory_mb() is None
    monkeypatch.setattr(gpu_ownership.sys, "platform", "win32")
    assert gpu_ownership.host_memory_mb() is None

    # 7. install_plan()["low_ram_mode"] reacts to tight available_gib even on a 64 GB PC.
    _set_meminfo(tmp_path, monkeypatch, total_gib=64.0, available_gib=22.0)
    monkeypatch.setattr(bline, "bline_available", lambda: True)
    monkeypatch.setattr(bline, "_check_docker", lambda: None)
    monkeypatch.setattr(bline, "_has_image", lambda _img: True)
    entry = bline.BLINE_MODELS[0]
    plan = bline.install_plan(cfg, entry)
    assert plan["low_ram_mode"] is True
    _set_meminfo(tmp_path, monkeypatch, total_gib=64.0, available_gib=52.0)
    plan_full = bline.install_plan(cfg, entry)
    assert plan_full["low_ram_mode"] is False
