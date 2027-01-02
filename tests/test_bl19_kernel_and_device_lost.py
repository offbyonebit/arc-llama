"""Tests for BL19: Linux 7.0 kernel warning and B-Line DEVICE_LOST handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from helpers import FakeServer, fake_router

from arc_llama import bline_runtime as bline
from arc_llama.arch import Arch
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.detect import DetectedGPU
from arc_llama.failures import StartupFailureError
from arc_llama.launcher import LaunchPlan, LlamaServer

SLOT = "0000:03:00.0"
DEVICE_LOST_LOG = (
    "loading model...\n"
    "server: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)\n"
)


def _make_bline_cfg(tmp_path: Path) -> Config:
    pack = tmp_path / "pack"
    drafter = tmp_path / "drafter"
    pack.mkdir(exist_ok=True)
    drafter.mkdir(exist_ok=True)
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="B60", vram_mb=24382, sycl_index=0, arch="battlemage")]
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
        )
    ]
    return cfg


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        ("6.8.0-49-generic", "no"),
        ("6.14.0-24-generic", "no"),
        ("7.0", "warning"),
        ("7.0-rc1", "warning"),
        (" 7.0.0-34-generic ", "warning"),
        ("7.0.12-070012-generic", "warning"),
        ("7.1.0-generic", "yes"),
        ("7.2", "yes"),
        ("7.3.8-070308-generic", "yes"),
        ("", "unknown"),
        ("custom-kernel", "unknown"),
        ("10", "unknown"),
    ],
)
def test_bline_kernel_status(release: str, expected: str) -> None:
    status, message = bline.bline_kernel_status(release)
    assert status == expected
    if expected == "warning":
        assert "UR_RESULT_ERROR_DEVICE_LOST" in message
        assert "7.3.8" in message
    elif expected == "no":
        assert "7.3.8" in message
    else:
        assert message == ""


def test_install_plan_reports_kernel_warning_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_bline_cfg(tmp_path)
    monkeypatch.setattr(bline, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(bline, "bline_available", lambda: True)
    monkeypatch.setattr(bline, "_check_docker", lambda: None)
    monkeypatch.setattr(bline, "_has_image", lambda _img: True)
    monkeypatch.setattr(bline, "host_ram_snapshot", lambda: (64.0, 56.0))
    monkeypatch.setattr(
        bline.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=500 * 10**9, used=50 * 10**9, free=450 * 10**9),
    )

    monkeypatch.setattr(bline.platform, "release", lambda: "7.0.0-34-generic")
    plan_70 = bline.install_plan(cfg, bline.BLINE_MODELS[0])
    assert plan_70["problem"] == ""
    assert plan_70["kernel_status"] == "warning"
    assert "UR_RESULT_ERROR_DEVICE_LOST" in plan_70["kernel_warning"]
    assert "7.3.8" in plan_70["kernel_warning"]

    monkeypatch.setattr(bline.platform, "release", lambda: "7.3.8-070308-generic")
    plan_73 = bline.install_plan(cfg, bline.BLINE_MODELS[0])
    assert plan_73["problem"] == ""
    assert plan_73["kernel_status"] == "yes"
    assert plan_73["kernel_warning"] == ""

    monkeypatch.setattr(bline.platform, "release", lambda: "6.14.0-24-generic")
    plan_6x = bline.install_plan(cfg, bline.BLINE_MODELS[0])
    assert plan_6x["problem"] == ""
    assert plan_6x["kernel_status"] == "no"
    assert plan_6x["kernel_warning"] == ""


@pytest.mark.parametrize(
    ("release", "configure_bline", "image_only", "expect_check"),
    [
        ("7.0.0-34-generic", True, False, True),
        ("7.0.0-34-generic", True, True, True),
        ("7.3.8-070308-generic", True, False, False),
        ("6.14.0-24-generic", True, False, False),
        ("7.0.0-34-generic", False, False, False),
    ],
)
def test_doctor_bline_kernel_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    release: str,
    configure_bline: bool,
    image_only: bool,
    expect_check: bool,
) -> None:
    import arc_llama.cli as cli_mod
    import arc_llama.cli_diagnostics as diagnostics
    import arc_llama.plugins as plugins

    home = tmp_path / "home"
    home.mkdir()
    cfg_path = home / "config.toml"
    cfg_path.touch()
    cfg = _make_bline_cfg(tmp_path) if configure_bline else Config()
    cfg.gpus = [
        GPUConfig(
            pci_slot=SLOT,
            name="Test B60",
            arch="battlemage",
            backend="sycl",
            sycl_index=0,
            vram_mb=24576,
            enabled=True,
        )
    ]
    cfg.paths.llama_server = str(home / "missing-runtime")
    if not configure_bline or image_only:
        cfg.models = [ModelConfig("m", str(home / "m.gguf"), 18080, SLOT)]
    gpu = DetectedGPU(SLOT, 0xE212, Arch.BATTLEMAGE, "Test B60", "xe", 24576, None, None, "")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr(cli_mod, "load_config", lambda _p: cfg)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [gpu])
    monkeypatch.setattr(diagnostics.shutil, "which", lambda _name: None)
    monkeypatch.setattr(diagnostics, "level_zero_loader_present", lambda: (True, "/usr/lib/libze_loader.so"))
    monkeypatch.setattr(diagnostics, "oneapi_setvars_path", lambda: None)
    monkeypatch.setattr(plugins, "plugin_health", lambda: [])
    monkeypatch.setattr(bline.platform, "release", lambda: release)

    res = CliRunner().invoke(cli_mod.cli, ["-c", str(cfg_path), "doctor", "--json"])
    payload = json.loads(res.output)
    checks = {c["name"]: c for c in payload["checks"]}
    if expect_check:
        assert "bline_kernel" in checks
        assert checks["bline_kernel"]["status"] == "warn"
        assert "UR_RESULT_ERROR_DEVICE_LOST" in checks["bline_kernel"]["message"]
        assert "7.3.8" in checks["bline_kernel"]["hint"]
    else:
        assert "bline_kernel" not in checks


def test_device_lost_line_detection() -> None:
    line = bline.bline_device_lost_line(DEVICE_LOST_LOG)
    assert line == "server: level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)"
    assert bline.bline_device_lost_line("info: server listening\n") is None
    assert bline.bline_device_lost_line("fatal: level_zero backend failed with error: 200\n") is None
    assert bline.bline_device_lost_line("ur_result_error_device_lost") == "ur_result_error_device_lost"
    assert (
        bline.bline_device_lost_line("fatal: level_zero backend failed with error: 20")
        == "fatal: level_zero backend failed with error: 20"
    )


@pytest.mark.asyncio
async def test_launcher_wait_ready_raises_device_lost_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = LaunchPlan(
        argv=["docker", "run", "bline"],
        env={},
        health_url="http://127.0.0.1:18990/health",
        backend_url="http://127.0.0.1:18990",
        container="arc-llama-bline-qwen4-18990",
        accept_empty_health=True,
    )
    srv = LlamaServer(plan, name="qwen4")
    log_path = tmp_path / "qwen4.log"
    log_path.write_text(DEVICE_LOST_LOG, encoding="utf-8")
    srv._log_path = log_path
    srv._log_offset = 0

    class _ExitedProc:
        def poll(self) -> int:
            return 1

    srv.process = _ExitedProc()  # type: ignore[assignment]
    stopped = False

    async def fake_astop(drain_seconds: float = 0.0) -> None:
        nonlocal stopped
        stopped = True

    monkeypatch.setattr(srv, "astop", fake_astop)
    monkeypatch.setattr("arc_llama.launcher.check_gpu_ownership", lambda *a, **k: None)

    with pytest.raises(StartupFailureError) as exc_info:
        await srv.wait_ready(timeout=5.0)
    assert stopped is True
    assert exc_info.value.category == "gpu_unavailable"
    assert "UR_RESULT_ERROR_DEVICE_LOST" in exc_info.value.message
    assert "7.0" in exc_info.value.message
    assert "7.3.8" in exc_info.value.action
    assert exc_info.value.details["log_line"].endswith("(UR_RESULT_ERROR_DEVICE_LOST)")


@pytest.mark.asyncio
async def test_launcher_ignores_device_lost_for_llama_cpp_and_catches_running_bline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "m.log"
    log_path.write_text(DEVICE_LOST_LOG, encoding="utf-8")

    # Non-container llama.cpp server must not interpret B-Line DEVICE_LOST lines.
    llama_plan = LaunchPlan(
        argv=["llama-server"],
        env={},
        health_url="http://127.0.0.1:18991/health",
        backend_url="http://127.0.0.1:18991",
    )
    llama_srv = LlamaServer(llama_plan, name="llama")
    llama_srv._log_path = log_path
    llama_srv._log_offset = 0
    assert llama_srv._device_lost_failure() is None

    # Still-running B-Line container that already logged DEVICE_LOST fails fast.
    bline_plan = LaunchPlan(
        argv=["docker", "run", "bline"],
        env={},
        health_url="http://127.0.0.1:127/health",
        backend_url="http://127.0.0.1:127",
        container="arc-llama-bline-qwen4-18990",
        accept_empty_health=True,
    )
    bline_srv = LlamaServer(bline_plan, name="qwen4")
    bline_srv._log_path = log_path
    bline_srv._log_offset = 0

    class _RunningProc:
        def poll(self) -> None:
            return None

    bline_srv.process = _RunningProc()  # type: ignore[assignment]
    stopped = False

    async def fake_astop(drain_seconds: float = 0.0) -> None:
        nonlocal stopped
        stopped = True

    monkeypatch.setattr(bline_srv, "astop", fake_astop)
    monkeypatch.setattr("arc_llama.launcher.check_gpu_ownership", lambda *a, **k: None)
    monkeypatch.setattr("arc_llama.launcher.HEALTH_POLL_INTERVAL", 0.01)

    with pytest.raises(StartupFailureError) as exc_info:
        await bline_srv.wait_ready(timeout=2.0)
    assert stopped is True
    assert exc_info.value.category == "gpu_unavailable"
    assert "UR_RESULT_ERROR_DEVICE_LOST" in exc_info.value.message


@pytest.mark.asyncio
async def test_watchdog_stops_after_second_consecutive_device_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rt = fake_router(tmp_path, monkeypatch)
    name = next(iter(rt._servers))
    model_cfg = rt.cfg.find_model(name)
    assert model_cfg is not None
    model_cfg.engine = "bline"
    srv = rt._servers[name]
    srv.running = True
    srv.ready = True
    srv.run_log = lambda: DEVICE_LOST_LOG  # type: ignore[attr-defined]
    now = [10000.0]
    rt.watchdog.now = lambda: now[0]

    async def healthy(_s: FakeServer) -> bool:
        return True

    async def noop_recheck(_s: FakeServer) -> None:
        return None

    monkeypatch.setattr(rt.watchdog, "_healthy", healthy)
    monkeypatch.setattr(rt, "recheck_bline", noop_recheck)

    # First DEVICE_LOST crash: warns and restarts once.
    srv.running = False
    await rt.watchdog.tick()
    assert FakeServer.starts == [name]
    assert rt.watchdog.states[name].paused is False
    assert rt.watchdog.states[name].device_lost_streak == 1
    assert rt.watchdog.states[name].device_lost_needs_new_start is False
    assert name not in rt._stopping
    assert "UR_RESULT_ERROR_DEVICE_LOST" in caplog.text

    # Healthy ticks after restart preserve the streak until explicit load/non-DEVICE_LOST crash.
    for _ in range(3):
        await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 1
    assert FakeServer.starts == [name]

    # Second DEVICE_LOST crash stops and pauses instead of restarting.
    now[0] += 120.0
    srv.running = False
    stops_before = len(FakeServer.stops)
    await rt.watchdog.tick()
    assert FakeServer.starts == [name]
    assert len(FakeServer.stops) == stops_before + 1
    assert name not in rt._stopping
    state = rt.watchdog.states[name]
    assert state.paused is True
    assert state.pending is False
    assert state.error is not None
    assert "2 times in a row" in state.error
    assert "UR_RESULT_ERROR_DEVICE_LOST" in state.error
    assert "7.3.8" in state.error


@pytest.mark.asyncio
async def test_watchdog_recheck_failure_does_not_double_count_stale_device_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = fake_router(tmp_path, monkeypatch)
    name = next(iter(rt._servers))
    model_cfg = rt.cfg.find_model(name)
    assert model_cfg is not None
    model_cfg.engine = "bline"
    srv = rt._servers[name]
    srv.running = True
    srv.ready = True
    srv.run_log = lambda: DEVICE_LOST_LOG  # type: ignore[attr-defined]
    now = [10000.0]
    rt.watchdog.now = lambda: now[0]

    fail_recheck = [True]

    async def flaky_recheck(_s: FakeServer) -> None:
        if fail_recheck[0]:
            raise RuntimeError("docker unavailable")

    monkeypatch.setattr(rt, "recheck_bline", flaky_recheck)

    # Strike 1 hits DEVICE_LOST, then recheck_bline fails before srv.start() runs.
    srv.running = False
    await rt.watchdog.tick()
    state = rt.watchdog.states[name]
    assert state.device_lost_streak == 1
    assert state.device_lost_needs_new_start is True
    assert state.paused is False
    assert FakeServer.starts == []

    # Next tick sees the same stale log with no new start yet; must NOT pause as strike 2.
    now[0] += 120.0
    fail_recheck[0] = False
    await rt.watchdog.tick()
    assert state.device_lost_streak == 1
    assert state.device_lost_needs_new_start is False
    assert state.paused is False
    assert FakeServer.starts == [name]

    # Once a new start actually ran and crashed with DEVICE_LOST again, strike 2 pauses.
    now[0] += 240.0
    srv.running = False
    await rt.watchdog.tick()
    assert state.device_lost_streak == 2
    assert state.paused is True
    assert FakeServer.starts == [name]


@pytest.mark.asyncio
async def test_watchdog_hung_running_bline_with_device_lost_stops_on_strike_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = fake_router(tmp_path, monkeypatch)
    name = next(iter(rt._servers))
    model_cfg = rt.cfg.find_model(name)
    assert model_cfg is not None
    model_cfg.engine = "bline"
    srv = rt._servers[name]
    srv.running = True
    srv.ready = True
    srv.run_log = lambda: DEVICE_LOST_LOG  # type: ignore[attr-defined]
    now = [10000.0]
    rt.watchdog.now = lambda: now[0]

    async def noop_recheck(_s: FakeServer) -> None:
        return None

    async def unhealthy(_s: FakeServer) -> bool:
        return False

    monkeypatch.setattr(rt, "recheck_bline", noop_recheck)
    monkeypatch.setattr(rt.watchdog, "_healthy", unhealthy)

    for _ in range(3):
        await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 1
    assert rt.watchdog.states[name].paused is False
    assert len(FakeServer.starts) == 1

    now[0] += 120.0
    for _ in range(3):
        await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 2
    assert rt.watchdog.states[name].paused is True
    assert len(FakeServer.starts) == 1


@pytest.mark.asyncio
async def test_watchdog_non_device_lost_crash_resets_streak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = fake_router(tmp_path, monkeypatch)
    name = next(iter(rt._servers))
    model_cfg = rt.cfg.find_model(name)
    assert model_cfg is not None
    model_cfg.engine = "bline"
    srv = rt._servers[name]
    srv.running = True
    srv.ready = True
    log_text = [DEVICE_LOST_LOG]
    srv.run_log = lambda: log_text[0]  # type: ignore[attr-defined]
    now = [10000.0]
    rt.watchdog.now = lambda: now[0]

    async def noop_recheck(_s: FakeServer) -> None:
        return None

    monkeypatch.setattr(rt, "recheck_bline", noop_recheck)

    # Strike 1: DEVICE_LOST.
    srv.running = False
    await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 1
    assert len(FakeServer.starts) == 1

    # Ordinary crash resets streak.
    log_text[0] = "segmentation fault\n"
    now[0] += 120.0
    srv.running = False
    await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 0
    assert rt.watchdog.states[name].paused is False
    assert len(FakeServer.starts) == 2

    # A subsequent DEVICE_LOST crash starts back at strike 1 instead of pausing.
    log_text[0] = DEVICE_LOST_LOG
    now[0] += 240.0
    srv.running = False
    await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 1
    assert rt.watchdog.states[name].paused is False
    assert len(FakeServer.starts) == 3


@pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")
def test_bline_launch_plan_never_sets_kv_spill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_bline_cfg(tmp_path)
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0)
    plan = bline.build_bline_launch_plan(cfg, cfg.models[0], cfg.gpus[0])
    joined = " ".join(plan.argv)
    assert "--kv-spill-dir" not in joined
    assert "XEN_KV_SPILL" not in joined
    assert not any(k.startswith("XEN_KV_SPILL") for k in plan.env)


def test_cli_add_bline_dry_run_warns_on_kernel_70(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.cli as cli_mod

    cfg = _make_bline_cfg(tmp_path)
    cfg.models = []
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    monkeypatch.setattr(bline, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(bline, "bline_available", lambda: True)
    monkeypatch.setattr(bline, "refresh_releases", lambda _cfg: None)
    monkeypatch.setattr(bline, "_check_docker", lambda: None)
    monkeypatch.setattr(bline, "_has_image", lambda _img: True)
    monkeypatch.setattr(bline, "host_ram_snapshot", lambda: (64.0, 56.0))
    monkeypatch.setattr(
        bline.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=500 * 10**9, used=50 * 10**9, free=450 * 10**9),
    )
    monkeypatch.setattr(bline.platform, "release", lambda: "7.0.0-34-generic")

    res = CliRunner().invoke(
        cli_mod.cli,
        ["--config", str(cfg_path), "add", "qwen4-35b-a3b-24gb", "--engine", "bline", "--dry-run"],
    )
    assert res.exit_code == 0, res.output
    assert "Warning:" in res.output
    assert "UR_RESULT_ERROR_DEVICE_LOST" in res.output
    assert "7.3.8" in res.output


@pytest.mark.asyncio
async def test_watchdog_running_restart_without_device_lost_resets_streak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt = fake_router(tmp_path, monkeypatch)
    name = next(iter(rt._servers))
    model_cfg = rt.cfg.find_model(name)
    assert model_cfg is not None
    model_cfg.engine = "bline"
    srv = rt._servers[name]
    srv.running = True
    srv.ready = True
    log_text = [DEVICE_LOST_LOG]
    srv.run_log = lambda: log_text[0]  # type: ignore[attr-defined]
    now = [10000.0]
    rt.watchdog.now = lambda: now[0]

    async def noop_recheck(_s: FakeServer) -> None:
        return None

    async def unhealthy(_s: FakeServer) -> bool:
        return False

    monkeypatch.setattr(rt, "recheck_bline", noop_recheck)
    monkeypatch.setattr(rt.watchdog, "_healthy", unhealthy)

    # Strike 1: crashed with DEVICE_LOST.
    srv.running = False
    await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 1

    # Running server with clean log failing 3 health probes resets streak.
    log_text[0] = "info: server listening\n"
    now[0] += 120.0
    srv.running = True
    for _ in range(3):
        await rt.watchdog.tick()
    assert rt.watchdog.states[name].device_lost_streak == 0
    assert rt.watchdog.states[name].paused is False
