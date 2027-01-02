"""Tests for SV07: Windows kill-on-close Job Object and leftover engine port detection."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from arc_llama import gpu_ownership, launcher, preflight
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, TuneConfig
from arc_llama.failures import StartupFailureError
from arc_llama.server import create_app


class _FakeKernel32:
    def __init__(self, *, create_ok: int = 101, set_info_ok: int = 1, assign_ok: int = 1):
        self.create_ok = create_ok
        self.set_info_ok = set_info_ok
        self.assign_ok = assign_ok
        self.calls: list[tuple] = []

        class _Fn:
            def __init__(self, impl):
                self._impl = impl
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                return self._impl(*args)

        self.CreateJobObjectW = _Fn(self._create)
        self.SetInformationJobObject = _Fn(self._set_info)
        self.AssignProcessToJobObject = _Fn(self._assign)
        self.OpenProcess = _Fn(self._open)
        self.CloseHandle = _Fn(self._close)

    def _create(self, _sa, _name):
        self.calls.append(("CreateJobObjectW",))
        return self.create_ok

    def _set_info(self, job, info_class, _info_ptr, size):
        self.calls.append(("SetInformationJobObject", job, info_class, size))
        return self.set_info_ok

    def _assign(self, job, proc_handle):
        self.calls.append(("AssignProcessToJobObject", job, proc_handle))
        return self.assign_ok

    def _open(self, _access, _inherit, pid):
        self.calls.append(("OpenProcess", pid))
        return 777

    def _close(self, handle):
        self.calls.append(("CloseHandle", handle))
        return 1


def test_windows_job_object_create_assign_and_close() -> None:
    k32 = _FakeKernel32()
    proc = SimpleNamespace(pid=4242, _handle=999)
    job = launcher._attach_kill_on_close_job(proc, kernel32=k32)
    assert job == 101
    assert any(c[0] == "SetInformationJobObject" and c[2] == 9 for c in k32.calls)
    assert ("AssignProcessToJobObject", 101, 999) in k32.calls
    assert ("CloseHandle", 101) not in k32.calls
    launcher._close_job_handle(job, kernel32=k32)
    assert ("CloseHandle", 101) in k32.calls


def test_windows_job_object_closes_handle_on_assign_failure() -> None:
    k32 = _FakeKernel32(assign_ok=0)
    proc = SimpleNamespace(pid=4242)
    assert launcher._attach_kill_on_close_job(proc, kernel32=k32) is None
    assert ("OpenProcess", 4242) in k32.calls
    assert ("CloseHandle", 777) in k32.calls
    assert ("CloseHandle", 101) in k32.calls


def test_find_leftover_engine_linux_proc_and_preflight_message(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)

    other = tmp_path / "100"
    other.mkdir()
    (other / "comm").write_text("python3\n", encoding="utf-8")
    (other / "cmdline").write_text("python3\0app.py\0--port\018080\0", encoding="utf-8")

    engine = tmp_path / "200"
    engine.mkdir()
    (engine / "comm").write_text("llama-server\n", encoding="utf-8")
    (engine / "cmdline").write_text("/opt/llama-server\0-m\0a.gguf\0--port=18080\0", encoding="utf-8")

    assert gpu_ownership.find_leftover_engine_on_port(18080) == (200, "llama-server")
    assert gpu_ownership.find_leftover_engine_on_port(18080, managed_pids={200}) is None
    assert gpu_ownership.is_engine_pid(200) is True
    assert gpu_ownership.is_engine_pid(100) is False

    import socket

    class _BusySocket:
        def setsockopt(self, *args):
            pass

        def bind(self, _addr):
            raise OSError("Address already in use")

        def close(self):
            pass

    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("127.0.0.1", 18080))])
    monkeypatch.setattr(socket, "socket", lambda *a, **kw: _BusySocket())
    with pytest.raises(StartupFailureError) as caught:
        preflight._check_port("127.0.0.1", 18080)
    assert caught.value.category == "port_in_use"
    assert "leftover llama-server process (PID 200)" in str(caught.value)
    assert caught.value.details["leftover_pid"] == 200
    assert caught.value.details["can_stop_leftover"] is True


def test_find_leftover_engine_windows_netstat(monkeypatch) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "win32")
    netstat_out = (
        "  TCP    127.0.0.1:18080        0.0.0.0:0              LISTENING       5555\n"
        "  TCP    127.0.0.1:18081        0.0.0.0:0              LISTENING       6666\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout=netstat_out, returncode=0),
    )
    monkeypatch.setattr(
        gpu_ownership,
        "_windows_process_image_name",
        lambda pid: r"C:\arc-llama\runtime\llama-server.exe" if pid == 5555 else r"C:\Windows\System32\svchost.exe",
    )
    assert gpu_ownership.find_leftover_engine_on_port(18080) == (5555, "llama-server")
    assert gpu_ownership.find_leftover_engine_on_port(18081) is None
    assert gpu_ownership.find_leftover_engine_on_port(18080, managed_pids={5555}) is None


async def test_admin_stop_leftover_auth_and_safety(tmp_path: Path, monkeypatch) -> None:
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="secret"),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="bmg-g21", vram_mb=24576, name="Arc B60")],
        models=[
            ModelConfig(
                name="m",
                path=str(tmp_path / "m.gguf"),
                gpu_pci_slot="0000:03:00.0",
                port=18080,
            )
        ],
        tune=TuneConfig(auto=False),
    )
    cfg.paths.state_dir = str(tmp_path)
    app = create_app(cfg, plugins=[])
    stopped_pids: list[int] = []
    monkeypatch.setattr(gpu_ownership, "is_engine_pid", lambda pid: pid == 9001)
    monkeypatch.setattr(
        gpu_ownership, "stop_leftover_engine", lambda pid: stopped_pids.append(pid) or True
    )
    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        srv = app.state.router._servers["m"]
        srv.process = SimpleNamespace(pid=8000, poll=lambda: None)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("127.0.0.1", 1234)),
                base_url="http://test",
            ) as ac:
                assert (await ac.post("/admin/stop-leftover/9001")).status_code == 401
                hdr = {"Authorization": "Bearer secret"}
                # Managed resident PID is refused.
                assert (await ac.post("/admin/stop-leftover/8000", headers=hdr)).status_code == 400
                # Non-engine PID is refused.
                assert (await ac.post("/admin/stop-leftover/7777", headers=hdr)).status_code == 404
                # Unmanaged leftover engine PID is stopped.
                r = await ac.post("/admin/stop-leftover/9001", headers=hdr)
                assert r.status_code == 200
                assert r.json() == {"pid": 9001, "stopped": True}
                assert stopped_pids == [9001]
        finally:
            srv.process = None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object integration test")
def test_windows_parent_kill_ends_child_in_job_object(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time\n"
        "from arc_llama.launcher import _attach_kill_on_close_job\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "job = _attach_kill_on_close_job(child)\n"
        "assert job is not None\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", parent_script])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not child_pid_file.exists():
            time.sleep(0.05)
        assert child_pid_file.exists(), "parent never wrote child PID"
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        parent.kill()
        parent.wait(timeout=5.0)
        # Child must be terminated by the kernel when parent exits and closes the Job Object handle.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not _win_pid_alive(child_pid):
                return
            time.sleep(0.05)
        raise AssertionError(f"child PID {child_pid} survived parent kill despite Job Object")
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5.0)


def _win_pid_alive(pid: int) -> bool:
    done = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return f'"{pid}"' in done.stdout and os.name == "nt"
