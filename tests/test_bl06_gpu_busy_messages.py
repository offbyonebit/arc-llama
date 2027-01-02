"""Regression tests for clear busy-GPU messages both ways (BL06)."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama import bline_runtime as bline
from arc_llama import cli as cli_mod
from arc_llama import gpu_ownership
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.failures import StartupFailureError
from arc_llama.launcher import LaunchPlan, LlamaServer
from arc_llama.router import Router
from arc_llama.server import create_app

SLOT = "0000:03:00.0"
OTHER_SLOT = "0000:04:00.0"


def _fake_proc(
    root: Path,
    pid: int,
    comm: str,
    *,
    gpu: str = SLOT,
    allocation: str = "4 GiB",
    cmdline: str = "",
    service: str = "",
) -> Path:
    proc = root / str(pid)
    (proc / "fdinfo").mkdir(parents=True, exist_ok=True)
    (proc / "comm").write_text(comm + "\n")
    if cmdline:
        (proc / "cmdline").write_bytes(cmdline.encode())
    if service:
        (proc / "cgroup").write_text(f"0::/user.slice/app.slice/{service}\n")
    (proc / "fdinfo" / "7").write_text(
        f"drm-driver: xe\ndrm-pdev: {gpu}\ndrm-total-vram0: {allocation}\n"
    )
    return proc


def test_external_bline_process_is_named_and_own_container_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)
    _fake_proc(
        tmp_path,
        2201,
        "xenithium-serve",
        cmdline="/opt/xenithium-server\x00--host\x00::\x00--port\x0018990\x00",
        service="bline.service",
    )
    _fake_proc(
        tmp_path,
        2202,
        "xenithium-serve",
        gpu=OTHER_SLOT,
        cmdline="/opt/xenithium-server\x00--host\x00::\x00--port\x0018995\x00",
    )

    # Own container PID is recognized and excluded.
    ours = gpu_ownership.container_engine_pids({18990})
    assert ours == {2201}
    gpu_ownership.check_gpu_ownership(SLOT, ignored_pids=ours)

    # Different PCI slot does not block SLOT.
    gpu_ownership.check_gpu_ownership(OTHER_SLOT, ignored_pids={2202})

    # External B-Line on SLOT fails with plain B-Line message + PID + service.
    with pytest.raises(StartupFailureError) as caught:
        gpu_ownership.check_gpu_ownership(SLOT)
    assert caught.value.category == "gpu_unavailable"
    assert "B-Line" in caught.value.message
    assert "PID 2201" in caught.value.message
    assert "bline.service" in caught.value.message
    assert caught.value.details["reason"] == "external_model_owner"


@pytest.mark.parametrize("desktop_comm", ["gnome-shell", "Xorg", "kwin_wayland"])
async def test_bline_busy_card_log_fast_fails_for_desktop_without_long_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, desktop_comm: str
) -> None:
    proc_root = tmp_path / "proc"
    _fake_proc(proc_root, 3100, desktop_comm, allocation="0 KiB")
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)

    # Desktop client alone does not block llama-server.
    gpu_ownership.check_gpu_ownership(SLOT)

    # Fake B-Line prints the busy line and stays alive retrying instead of exiting.
    plan = LaunchPlan(
        argv=["docker", "run", "bline"],
        env={},
        backend_url="http://127.0.0.1:18992",
        health_url="http://127.0.0.1:18992/health",
        gpu_pci_slot=SLOT,
        accept_empty_health=True,
    )
    srv = LlamaServer(plan, "bline-qwen4")
    state = {"exit_code": None, "stopped": 0}
    srv.process = SimpleNamespace(pid=3200, poll=lambda: state["exit_code"])  # type: ignore[assignment]
    srv.started_at = time.time()
    monkeypatch.setattr(
        srv, "run_log", lambda: "not started: its card(s) are open in another program\n"
    )

    async def fake_astop(*_args: object, **_kwargs: object) -> None:
        state["stopped"] += 1
        state["exit_code"] = -15

    original_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "arc_llama.http_client.httpx.AsyncClient",
        lambda **kwargs: original_async_client(
            transport=httpx.MockTransport(lambda _req: (_ for _ in ()).throw(httpx.ConnectError("down"))),
            **kwargs,
        ),
    )
    monkeypatch.setattr(srv, "astop", fake_astop)
    started = time.monotonic()
    with pytest.raises(StartupFailureError) as caught:
        await srv.wait_ready(timeout=30.0)
    elapsed = time.monotonic() - started
    assert elapsed < 3.0
    assert state["stopped"] == 1
    assert not srv.is_running
    assert caught.value.category == "gpu_unavailable"
    assert desktop_comm in caught.value.message
    assert "PID 3100" in caught.value.message
    assert caught.value.details["reason"] == "desktop_using_gpu"
    assert caught.value.details["desktop"] is True
    assert "built-in graphics" in caught.value.action


async def test_bline_busy_card_log_fast_fails_on_exit_for_non_desktop_program(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama import launcher as launcher_mod

    proc_root = tmp_path / "proc"
    _fake_proc(proc_root, 4242, "blender", allocation="512 MiB")
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)

    log_path = tmp_path / "logs" / "bline-qwen4.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("not started: its card(s) are open in another program\n", encoding="utf-8")
    lock_path = tmp_path / "bline.lock"
    key_file = tmp_path / "bline.key"
    key_file.write_text("secret-token", encoding="utf-8")
    plan = LaunchPlan(
        argv=["docker", "run", "bline"],
        env={},
        backend_url="http://127.0.0.1:18993",
        health_url="http://127.0.0.1:18993/health",
        gpu_pci_slot=SLOT,
        accept_empty_health=True,
        auth_token="secret-token",
        key_file=key_file,
        resident_lock_path=lock_path,
    )
    srv = LlamaServer(plan, "bline-qwen4")
    srv.process = SimpleNamespace(pid=4299, poll=lambda: 1)  # type: ignore[assignment]
    srv.started_at = time.time()
    srv._log_path = log_path
    srv._log_offset = 0
    srv._log_file = log_path.open("a", encoding="utf-8")
    srv._resident_lock = launcher_mod._acquire_resident_lock(lock_path)

    original_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "arc_llama.http_client.httpx.AsyncClient",
        lambda **kwargs: original_async_client(
            transport=httpx.MockTransport(lambda _req: (_ for _ in ()).throw(httpx.ConnectError("down"))),
            **kwargs,
        ),
    )

    with pytest.raises(StartupFailureError) as caught:
        await srv.wait_ready(timeout=10.0)
    assert caught.value.category == "gpu_unavailable"
    assert "blender" in caught.value.message
    assert "PID 4242" in caught.value.message
    assert caught.value.details["reason"] == "gpu_open_in_other_program"
    assert caught.value.details["desktop"] is False
    # Exited busy-card path must still reap process, close log FD, release lock, and delete key file.
    assert srv.process is None
    assert srv._log_file is None
    assert srv._resident_lock is None
    assert not key_file.exists()
    reacquired = launcher_mod._acquire_resident_lock(lock_path)
    try:
        assert reacquired is not None
    finally:
        launcher_mod._release_lock_file(reacquired)


def test_busy_gpu_fallback_when_no_readable_proc_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)

    err = gpu_ownership.describe_busy_gpu_failure(
        SLOT,
        log_line="not started: its card(s) are open in another program",
    )
    assert err.category == "gpu_unavailable"
    assert "open in another program" in err.message
    assert "built-in graphics" in err.action
    assert err.details["reason"] == "gpu_open_in_other_program"
    assert err.details["desktop"] is False


def _make_cfg(tmp_path: Path) -> tuple[Config, Path]:
    pack = tmp_path / "pack"
    drafter = tmp_path / "drafter"
    pack.mkdir(parents=True, exist_ok=True)
    drafter.mkdir(parents=True, exist_ok=True)
    gguf = tmp_path / "llama.gguf"
    gguf.write_bytes(b"GGUF" + bytes(200_000))
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="Arc B60", vram_mb=24382, sycl_index=0, arch="bmg")]
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "secret"
    cfg.bline.image = bline.BLINE_RELEASES[0].image
    cfg.models = [
        ModelConfig(
            name="llama",
            path=str(gguf),
            port=18991,
            gpu_pci_slot=SLOT,
            engine="llama_cpp",
        ),
        ModelConfig(
            name="qwen4",
            path=str(pack),
            drafter_path=str(drafter),
            port=18990,
            gpu_pci_slot=SLOT,
            engine="bline",
            bline_preset="qwen4-35b-a3b-24gb",
        ),
    ]
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


@pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")
async def test_router_evicts_own_llama_model_before_starting_bline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = _make_cfg(tmp_path)
    events: list[str] = []

    proc_root = tmp_path / "proc"
    _fake_proc(proc_root, 5500, "llama-server", gpu=SLOT, allocation="10 GiB")
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0)

    rt = Router(cfg)

    class _FakeManaged:
        def __init__(self, name: str, pid: int | None, running: bool, ready: bool, plan: LaunchPlan):
            self.name = name
            self.plan = plan
            self.process = SimpleNamespace(pid=pid, poll=lambda: None) if pid else None
            self.is_running = running
            self.ready = ready
            self.startup_device_warning = None

        def start(self, log_dir=None) -> None:
            events.append(f"start:{self.name}")
            self.is_running = True

        async def wait_ready(self, _timeout: float) -> bool:
            self.ready = True
            return True

        async def astop(self, **_k) -> None:
            events.append(f"stop:{self.name}")
            self.is_running = False
            self.ready = False

        def run_log(self) -> str:
            return ""

        def tail_log(self, lines: int = 40) -> str:
            return ""

    llama_srv = _FakeManaged("llama", 5500, True, True, rt._servers["llama"].plan)
    bline_srv = _FakeManaged("qwen4", None, False, False, rt._servers["qwen4"].plan)
    rt._servers["llama"] = llama_srv  # type: ignore[assignment]
    rt._servers["qwen4"] = bline_srv  # type: ignore[assignment]

    def fake_preflight(model, gpu, plan, managed_pids=None):
        gpu_ownership.check_gpu_ownership(gpu.pci_slot, managed_pids)

    monkeypatch.setattr("arc_llama.router.preflight_launch", fake_preflight)
    monkeypatch.setattr(rt, "_check_vram_fit", lambda *_a: None)
    monkeypatch.setattr(rt, "_clear_dead_containers", lambda *_a: asyncio.sleep(0))
    monkeypatch.setattr(rt, "recheck_bline", lambda *_a: asyncio.sleep(0))
    monkeypatch.setattr(rt.correctness, "after_load", lambda *_a: asyncio.sleep(0))
    monkeypatch.setattr(rt.correctness, "is_runtime_changed", lambda *_a: False)

    await rt.ensure_active("qwen4")
    assert events == ["stop:llama", "start:qwen4"]


@pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")
async def test_router_ensure_active_fast_fails_bline_busy_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = _make_cfg(tmp_path)
    proc_root = tmp_path / "proc"
    _fake_proc(proc_root, 7100, "Xorg", gpu=SLOT, allocation="0 KiB")
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", proc_root)
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0)

    rt = Router(cfg)

    class _BusyBline:
        def __init__(self, plan: LaunchPlan):
            self.plan = plan
            self.process = SimpleNamespace(pid=7200, poll=lambda: None)
            self.is_running = False
            self.ready = False
            self.stopped = 0

        def start(self, log_dir=None) -> None:
            self.is_running = True

        async def wait_ready(self, _timeout: float) -> bool:
            return False

        async def astop(self, **_k) -> None:
            self.stopped += 1
            self.is_running = False

        def run_log(self) -> str:
            return "not started: its card(s) are open in another program"

        def tail_log(self, lines: int = 40) -> str:
            return self.run_log()

    fake_srv = _BusyBline(rt._servers["qwen4"].plan)
    rt._servers["qwen4"] = fake_srv  # type: ignore[assignment]
    monkeypatch.setattr("arc_llama.router.preflight_launch", lambda *_a, **_k: None)
    monkeypatch.setattr(rt, "_check_vram_fit", lambda *_a: None)
    monkeypatch.setattr(rt, "_clear_dead_containers", lambda *_a: asyncio.sleep(0))
    monkeypatch.setattr(rt, "recheck_bline", lambda *_a: asyncio.sleep(0))

    with pytest.raises(StartupFailureError) as caught:
        await rt.ensure_active("qwen4")
    assert caught.value.category == "gpu_unavailable"
    assert "Xorg" in caught.value.message
    assert fake_srv.stopped >= 1


def test_bline_install_api_unloads_target_gpu_and_guards_busy_or_active_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    cfg.models = [cfg.models[0]]  # keep only llama so qwen4 can be installed
    release = bline.BLINE_RELEASES[0]
    plan_data = {
        "model": "qwen4-35b-a3b-24gb",
        "display_name": "Qwen4",
        "maker": bline.BLINE_AUTHOR,
        "version": release.version,
        "tried": release.tried,
        "image": release.image,
        "gpu_pci_slot": SLOT,
        "updates": False,
        "license": bline.BLINE_LICENSE,
        "sources": [],
        "folders": {},
        "download_bytes": 1,
        "free_bytes": 100,
        "installed": False,
        "problem": "",
    }
    monkeypatch.setattr("arc_llama.bline_runtime.refresh_releases", lambda *_a: None)
    monkeypatch.setattr("arc_llama.bline_runtime.install_plan", lambda *_a, **_k: plan_data)

    app = create_app(cfg, config_path=cfg_path)
    headers = {"Authorization": "Bearer secret"}
    order: list[str] = []

    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        async def fake_unload(slot: str) -> list[str]:
            order.append(f"unload:{slot}")
            return ["llama"]

        def fake_start(_entry, _image: str) -> None:
            order.append("start")

        app.state.router.unload_gpu = fake_unload
        app.state.bline_installer.start = fake_start

        resp = client.post(
            "/admin/bline/install",
            headers=headers,
            json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
        )
        assert resp.status_code == 200, resp.text
        assert order == [f"unload:{SLOT}", "start"]

        # Duplicate install while running refuses with 409 and never unloads a running model.
        order.clear()
        app.state.bline_installer._task = MagicMock(done=lambda: False)
        try:
            dup = client.post(
                "/admin/bline/install",
                headers=headers,
                json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
            )
            assert dup.status_code == 409
            assert order == []
        finally:
            app.state.bline_installer._task = None

        # Active in-flight request returns 409 and does not start installer.
        async def busy_unload(_slot: str) -> list[str]:
            raise StartupFailureError("model_busy", "Still serving requests: llama (1).", "Wait.")

        app.state.router.unload_gpu = busy_unload
        busy = client.post(
            "/admin/bline/install",
            headers=headers,
            json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
        )
        assert busy.status_code == 409
        assert "Still serving requests" in busy.json()["detail"]
        assert order == []


def test_cli_add_bline_unloads_running_model_on_target_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    cfg.models = [cfg.models[0]]
    cfg.save(cfg_path)
    release = bline.BLINE_RELEASES[0]
    events: list[str] = []

    monkeypatch.setattr("arc_llama.bline_runtime.refresh_releases", lambda *_a: None)
    monkeypatch.setattr(
        "arc_llama.bline_runtime.install_plan",
        lambda *_a, **_k: {
            "model": "qwen4-35b-a3b-24gb",
            "display_name": "Qwen4",
            "maker": bline.BLINE_AUTHOR,
            "version": release.version,
            "tried": release.tried,
            "image": release.image,
            "gpu_pci_slot": SLOT,
            "updates": False,
            "license": bline.BLINE_LICENSE,
            "sources": [],
            "folders": {"model": str(tmp_path / "m")},
            "download_bytes": 0,
            "free_bytes": 100 * 10**9,
            "installed": False,
            "problem": "",
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/status":
            events.append("status")
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "llama",
                            "loaded": True,
                            "state": "ready",
                            "gpu_pci_slot": SLOT,
                        },
                        {
                            "name": "other",
                            "loaded": True,
                            "state": "ready",
                            "gpu_pci_slot": OTHER_SLOT,
                        },
                    ]
                },
            )
        if request.url.path == "/admin/stop/llama":
            events.append("stop:llama")
            return httpx.Response(200, json={"stopped": True})
        if request.url.path == "/admin/models/reload":
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    original_client = httpx.Client
    monkeypatch.setattr(
        "arc_llama.http_client.httpx.Client",
        lambda **kwargs: original_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    def fake_install(*_a, **_k) -> None:
        events.append("install")

    monkeypatch.setattr("arc_llama.bline_runtime.install_bline", fake_install)
    monkeypatch.setattr(
        "arc_llama.bline_runtime.register_bline_model",
        lambda cfg_, entry, name, folders, gpu, port: ModelConfig(
            name=name,
            path=str(tmp_path / "m"),
            port=18990,
            gpu_pci_slot=gpu.pci_slot,
            engine="bline",
            bline_preset=entry.preset,
        ),
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_mod.cli,
        ["--config", str(cfg_path), "add", "--engine", "bline", "qwen4-35b-a3b-24gb", "--yes"],
    )
    assert res.exit_code == 0, res.output
    assert events == ["status", "stop:llama", "install"]


async def test_router_unload_gpu_isolation_busy_and_split_gpu(tmp_path: Path) -> None:
    gguf_a = tmp_path / "a.gguf"
    gguf_b = tmp_path / "b.gguf"
    gguf_s = tmp_path / "split.gguf"
    for p in (gguf_a, gguf_b, gguf_s):
        p.write_bytes(b"GGUF" + bytes(64))

    cfg = Config(
        gpus=[
            GPUConfig(pci_slot=SLOT, name="Arc B60 #1", vram_mb=24382, sycl_index=0, arch="bmg"),
            GPUConfig(pci_slot=OTHER_SLOT, name="Arc B60 #2", vram_mb=24382, sycl_index=1, arch="bmg"),
        ],
        models=[
            ModelConfig(name="on-slot", path=str(gguf_a), port=18991, gpu_pci_slot=SLOT),
            ModelConfig(name="on-other", path=str(gguf_b), port=18992, gpu_pci_slot=OTHER_SLOT),
            ModelConfig(
                name="split-secondary",
                path=str(gguf_s),
                port=18993,
                gpu_pci_slot=OTHER_SLOT,
                recipe={"split_gpus": [OTHER_SLOT, SLOT], "tensor_split": [0.5, 0.5]},
            ),
        ],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    rt = Router(cfg)

    class _FakeSrv:
        def __init__(self, plan: LaunchPlan):
            self.plan = plan
            self.process = SimpleNamespace(pid=9000, poll=lambda: None)
            self.is_running = True
            self.ready = True
            self.stopped = 0

        async def astop(self, **_k: object) -> None:
            self.stopped += 1
            self.is_running = False
            self.ready = False
            self.process = None

    fake_a = _FakeSrv(rt._servers["on-slot"].plan)
    fake_b = _FakeSrv(rt._servers["on-other"].plan)
    fake_s = _FakeSrv(rt._servers["split-secondary"].plan)
    rt._servers["on-slot"] = fake_a  # type: ignore[assignment]
    rt._servers["on-other"] = fake_b  # type: ignore[assignment]
    rt._servers["split-secondary"] = fake_s  # type: ignore[assignment]

    # (b) Busy model on SLOT refuses without stopping anything and clears _stopping.
    rt.model_inflight["on-slot"] = 1
    with pytest.raises(StartupFailureError) as caught:
        await rt.unload_gpu(SLOT)
    assert caught.value.category == "model_busy"
    assert fake_a.stopped == 0
    assert fake_b.stopped == 0
    assert fake_s.stopped == 0
    assert not rt._stopping

    # (a) & (c) Once idle, stops on-slot and split-secondary while leaving on-other running.
    rt.model_inflight.clear()
    stopped = await rt.unload_gpu(SLOT)
    assert stopped == ["on-slot", "split-secondary"]
    assert fake_a.stopped == 1
    assert fake_s.stopped == 1
    assert fake_b.stopped == 0
    assert fake_b.is_running is True
    assert not rt._stopping


async def test_bline_install_api_guards_preparing_and_removing_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    cfg.models = [cfg.models[0]]
    release = bline.BLINE_RELEASES[0]
    plan_data = {
        "model": "qwen4-35b-a3b-24gb",
        "display_name": "Qwen4",
        "maker": bline.BLINE_AUTHOR,
        "version": release.version,
        "tried": release.tried,
        "image": release.image,
        "gpu_pci_slot": SLOT,
        "updates": False,
        "license": bline.BLINE_LICENSE,
        "sources": [],
        "folders": {},
        "download_bytes": 1,
        "free_bytes": 100,
        "installed": False,
        "problem": "",
    }
    monkeypatch.setattr("arc_llama.bline_runtime.refresh_releases", lambda *_a: None)
    monkeypatch.setattr("arc_llama.bline_runtime.install_plan", lambda *_a, **_k: plan_data)

    app = create_app(cfg, config_path=cfg_path)
    headers = {"Authorization": "Bearer secret"}
    entered = asyncio.Event()
    release_unload = asyncio.Event()
    unload_calls = 0

    async def slow_unload(_slot: str) -> list[str]:
        nonlocal unload_calls
        unload_calls += 1
        entered.set()
        await release_unload.wait()
        return ["llama"]

    async with app.router.lifespan_context(app):
        deadline = time.monotonic() + 2.0
        while not (hasattr(app.state, "router") and hasattr(app.state, "bline_installer")):
            assert time.monotonic() < deadline, "app lifespan did not initialize router/bline_installer"
            await asyncio.sleep(0.01)
        app.state.router.unload_gpu = slow_unload
        app.state.bline_installer.start = lambda _entry, _img: None

        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 5))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            first_task = asyncio.create_task(
                client.post(
                    "/admin/bline/install",
                    headers=headers,
                    json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)

            # While unload_gpu awaits, a second install and a remove must both refuse with 409.
            dup = await client.post(
                "/admin/bline/install",
                headers=headers,
                json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
            )
            rem = await client.post("/admin/bline/remove", headers=headers)
            assert dup.status_code == 409
            assert rem.status_code == 409
            assert unload_calls == 1

            release_unload.set()
            first = await first_task
            assert first.status_code == 200
            assert app.state.bline_installer.preparing is False

            # Removing state refuses install without unloading any GPU.
            app.state.bline_installer.removing = True
            try:
                blocked = await client.post(
                    "/admin/bline/install",
                    headers=headers,
                    json={"model": "qwen4-35b-a3b-24gb", "image": release.image},
                )
                assert blocked.status_code == 409
                assert unload_calls == 1
            finally:
                app.state.bline_installer.removing = False


@pytest.mark.parametrize(
    ("status_code", "body", "expected"),
    [
        (409, {"detail": "Model busy now"}, "Model busy now"),
        (409, {"error": {"message": "Nested busy"}}, "Nested busy"),
        (409, ["unexpected"], "is busy and could not be stopped"),
        (409, {"detail": {"not": "str"}}, "is busy and could not be stopped"),
        (503, {"detail": "shutdown timeout"}, "shutdown timeout"),
    ],
)
def test_cli_add_bline_unload_error_bodies_and_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: object,
    expected: str,
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    cfg.models = [cfg.models[0]]
    cfg.save(cfg_path)
    release = bline.BLINE_RELEASES[0]
    seen_paths: list[str] = []
    seen_auth: list[str | None] = []

    monkeypatch.setattr("arc_llama.bline_runtime.refresh_releases", lambda *_a: None)
    monkeypatch.setattr(
        "arc_llama.bline_runtime.install_plan",
        lambda *_a, **_k: {
            "model": "qwen4-35b-a3b-24gb",
            "display_name": "Qwen4",
            "maker": bline.BLINE_AUTHOR,
            "version": release.version,
            "tried": release.tried,
            "image": release.image,
            "gpu_pci_slot": SLOT,
            "updates": False,
            "license": bline.BLINE_LICENSE,
            "sources": [],
            "folders": {"model": str(tmp_path / "m")},
            "download_bytes": 0,
            "free_bytes": 100 * 10**9,
            "installed": False,
            "problem": "",
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.raw_path.decode())
        seen_auth.append(request.headers.get("authorization"))
        if request.url.path == "/admin/status":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "m/drain",
                            "loaded": False,
                            "state": "draining",
                            "gpu_pci_slot": "03:00.0",
                        },
                        {
                            # Unregistered name that would substring-match "llama" via find_model()
                            "name": "lla",
                            "loaded": True,
                            "state": "ready",
                            "gpu_pci_slot": OTHER_SLOT,
                        },
                    ]
                },
            )
        return httpx.Response(status_code, json=body)

    original_client = httpx.Client
    monkeypatch.setattr(
        "arc_llama.http_client.httpx.Client",
        lambda **kwargs: original_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr("arc_llama.bline_runtime.install_bline", lambda *_a, **_k: None)

    runner = CliRunner()
    res = runner.invoke(
        cli_mod.cli,
        ["--config", str(cfg_path), "add", "--engine", "bline", "qwen4-35b-a3b-24gb", "--yes"],
    )
    assert res.exit_code == 1
    assert expected in res.output
    assert seen_paths == ["/admin/status", "/admin/stop/m%2Fdrain"]
    assert all(a == "Bearer secret" for a in seen_auth)


async def test_router_unload_gpu_edge_cases_and_partial_failure(tmp_path: Path) -> None:
    gguf_a = tmp_path / "a.gguf"
    gguf_b = tmp_path / "b.gguf"
    gguf_a.write_bytes(b"GGUF" + bytes(64))
    gguf_b.write_bytes(b"GGUF" + bytes(64))
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="Arc B60", vram_mb=24382, sycl_index=0, arch="bmg")],
        models=[
            ModelConfig(name="first-model", path=str(gguf_a), port=18991, gpu_pci_slot=SLOT),
            ModelConfig(name="second-model", path=str(gguf_b), port=18992, gpu_pci_slot=SLOT),
        ],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    rt = Router(cfg)

    class _FakeSrv:
        def __init__(self, plan: LaunchPlan, *, running: bool = True, fail: bool = False):
            self.plan = plan
            self.process = SimpleNamespace(pid=9100, poll=lambda: None if running else 0)
            self.is_running = running
            self.ready = running
            self.fail = fail
            self.stopped = 0

        async def astop(self, **_k: object) -> None:
            self.stopped += 1
            if self.fail:
                raise StartupFailureError("shutdown_timeout", "stuck", "wait")
            self.is_running = False
            self.ready = False
            self.process = None

    first = _FakeSrv(rt._servers["first-model"].plan, fail=True)
    second = _FakeSrv(rt._servers["second-model"].plan, running=True)
    # Already-exited process on SLOT is reaped without being reported in stopped list.
    exited = _FakeSrv(
        LaunchPlan(argv=["x"], env={}, backend_url="http://127.0.0.1:1", health_url="http://127.0.0.1:1/h", gpu_pci_slot=SLOT),
        running=False,
    )
    # Unregistered server whose name is a substring of "first-model" uses its own plan slot (OTHER_SLOT).
    unreg = _FakeSrv(
        LaunchPlan(argv=["x"], env={}, backend_url="http://127.0.0.1:2", health_url="http://127.0.0.1:2/h", gpu_pci_slot=OTHER_SLOT),
        running=True,
    )
    rt._servers["first-model"] = first  # type: ignore[assignment]
    rt._servers["second-model"] = second  # type: ignore[assignment]
    rt._servers["exited-model"] = exited  # type: ignore[assignment]
    rt._servers["first"] = unreg  # type: ignore[assignment]

    # force=True bypasses model_busy, continues after shutdown_timeout, reaps exited, leaves OTHER_SLOT alone.
    rt.model_inflight["second-model"] = 2
    with pytest.raises(StartupFailureError) as caught:
        await rt.unload_gpu("03:00.0", force=True)
    assert caught.value.category == "shutdown_timeout"
    assert first.stopped == 1
    assert second.stopped == 1
    assert exited.stopped == 1
    assert unreg.stopped == 0
    assert not rt._stopping

    # Reaping only an already-exited server returns [] rather than phantom stopped name.
    exited2 = _FakeSrv(
        LaunchPlan(argv=["x"], env={}, backend_url="http://127.0.0.1:3", health_url="http://127.0.0.1:3/h", gpu_pci_slot=SLOT),
        running=False,
    )
    rt._servers = {"exited2": exited2}  # type: ignore[assignment]
    assert await rt.unload_gpu(SLOT) == []
    assert exited2.stopped == 1


def test_gpu_ownership_priority_regex_and_non_linux_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert gpu_ownership.bline_card_busy_line("cards are open in another program") is not None
    assert gpu_ownership.bline_card_busy_line("card is open in another program") is not None

    # Non-Linux container_engine_pids returns empty set immediately.
    monkeypatch.setattr(gpu_ownership.sys, "platform", "win32")
    assert gpu_ownership.container_engine_pids({18990}) == set()

    # Priority order: external engine > desktop > other; empty slot skips /proc scan.
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)
    _fake_proc(tmp_path, 5001, "blender", allocation="128 MiB")
    _fake_proc(tmp_path, 5002, "gnome-shell", allocation="0 KiB")
    _fake_proc(tmp_path, 5003, "llama-server", allocation="0 KiB")

    err_engine = gpu_ownership.describe_busy_gpu_failure(SLOT)
    assert err_engine.details["reason"] == "external_model_owner"
    assert "llama-server" in err_engine.message

    err_desktop = gpu_ownership.describe_busy_gpu_failure(SLOT, ignored_pids={5003})
    assert err_desktop.details["reason"] == "desktop_using_gpu"
    assert "gnome-shell" in err_desktop.message

    err_other = gpu_ownership.describe_busy_gpu_failure(SLOT, ignored_pids={5002, 5003})
    assert err_other.details["reason"] == "gpu_open_in_other_program"
    assert "blender" in err_other.message

    err_empty_slot = gpu_ownership.describe_busy_gpu_failure("")
    assert err_empty_slot.details["reason"] == "gpu_open_in_other_program"
    assert "the GPU" in err_empty_slot.message
