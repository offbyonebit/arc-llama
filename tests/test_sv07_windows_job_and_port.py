"""Tests for SV07: Windows kill-on-close Job Object and leftover engine port detection."""

from __future__ import annotations

import csv
import os
import signal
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

    def _open(self, access, _inherit, pid):
        self.calls.append(("OpenProcess", access, pid))
        return 777

    def _close(self, handle):
        self.calls.append(("CloseHandle", handle))
        return 1


def test_windows_job_object_create_assign_and_close() -> None:
    k32 = _FakeKernel32()
    proc = SimpleNamespace(pid=4242, _handle=999)
    job = launcher._attach_kill_on_close_job(proc, kernel32=k32)
    assert job == 101
    assert any(c[0] == "SetInformationJobObject" and c[2] == 9 and c[3] in (112, 144) for c in k32.calls)
    assert ("AssignProcessToJobObject", 101, 999) in k32.calls
    assert ("CloseHandle", 101) not in k32.calls
    launcher._close_job_handle(job, kernel32=k32)
    assert ("CloseHandle", 101) in k32.calls


def test_windows_job_object_closes_handle_on_assign_failure() -> None:
    k32 = _FakeKernel32(assign_ok=0)
    proc = SimpleNamespace(pid=4242)
    assert launcher._attach_kill_on_close_job(proc, kernel32=k32) is None
    assert ("OpenProcess", 0x0101, 4242) in k32.calls
    assert ("CloseHandle", 777) in k32.calls
    assert ("CloseHandle", 101) in k32.calls


def test_match_engine_name_is_exact() -> None:
    assert gpu_ownership._match_engine_name(r"C:\arc\llama-server.exe") == "llama-server"
    assert gpu_ownership._match_engine_name("/opt/llama-server") == "llama-server"
    assert gpu_ownership._match_engine_name("xenithium-serve") == "xenithium-server"
    assert gpu_ownership._match_engine_name("llama-server-proxy") is None
    assert gpu_ownership._match_engine_name("llama-server-monitor.exe") is None


def test_find_leftover_engine_linux_proc_and_preflight_message(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)

    other = tmp_path / "100"
    other.mkdir()
    (other / "comm").write_text("python3\n", encoding="utf-8")
    (other / "cmdline").write_text("python3\0app.py\0--port\018080\0", encoding="utf-8")

    proxy = tmp_path / "150"
    proxy.mkdir()
    (proxy / "comm").write_text("llama-server-pr\n", encoding="utf-8")
    (proxy / "cmdline").write_text("/opt/llama-server-proxy\0--port\018080\0", encoding="utf-8")

    engine = tmp_path / "200"
    engine.mkdir()
    (engine / "comm").write_text("llama-server\n", encoding="utf-8")
    (engine / "cmdline").write_text("/opt/llama-server\0-m\0a.gguf\0--port=18080\0", encoding="utf-8")

    assert gpu_ownership.find_leftover_engine_on_port(18080) == (200, "llama-server")
    assert gpu_ownership.find_leftover_engine_on_port(18080, managed_pids={200}) is None
    assert gpu_ownership.is_engine_pid(200) is True
    assert gpu_ownership.is_engine_pid(150) is False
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


def test_find_leftover_engine_windows_netstat_ipv6_and_non_english(monkeypatch) -> None:
    monkeypatch.setattr(gpu_ownership.sys, "platform", "win32")
    netstat_out = (
        "  TCP    127.0.0.1:18080        0.0.0.0:0              ABHÖREN         5555\n"
        "  TCP    [::1]:18082            [::]:0                 ÉCOUTE          5556\n"
        "  TCP    127.0.0.1:18081        0.0.0.0:0              LISTENING       6666\n"
        "  TCP    127.0.0.1:18083        127.0.0.1:50000        ESTABLISHED     5555\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout=netstat_out, returncode=0),
    )
    images = {
        5555: r"C:\arc-llama\runtime\llama-server.exe",
        5556: r"C:\arc-llama\runtime\llama-server.exe",
        6666: r"C:\Windows\System32\svchost.exe",
    }
    monkeypatch.setattr(gpu_ownership, "_windows_process_image_name", lambda pid: images.get(pid))
    assert gpu_ownership.find_leftover_engine_on_port(18080) == (5555, "llama-server")
    assert gpu_ownership.find_leftover_engine_on_port(18082) == (5556, "llama-server")
    assert gpu_ownership.find_leftover_engine_on_port(18081) is None
    assert gpu_ownership.find_leftover_engine_on_port(18083) is None
    assert gpu_ownership.find_leftover_engine_on_port(18080, managed_pids={5555}) is None


def test_stop_leftover_engine_confirms_exit(monkeypatch) -> None:
    import arc_llama.process_tree as pt

    monkeypatch.setattr(gpu_ownership.sys, "platform", "linux")
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(gpu_ownership, "is_engine_pid", lambda pid: pid == 300)
    monkeypatch.setattr(pt, "kill_process_tree", lambda _pid: None)

    # Always raises alive -> must return False after SIGKILL wait expires.
    monkeypatch.setattr(os, "kill", lambda _pid, _sig: None)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    clock = iter([i * 0.6 for i in range(20)])
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    assert gpu_ownership.stop_leftover_engine(300) is False

    # Already gone after kill_process_tree -> returns True.
    def gone(_pid, _sig):
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", gone)
    assert gpu_ownership.stop_leftover_engine(300) is True
    assert gpu_ownership.stop_leftover_engine(999) is False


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
            ),
            ModelConfig(
                name="b",
                path=str(tmp_path / "bline"),
                gpu_pci_slot="0000:03:00.0",
                port=18090,
                engine="bline",
            ),
        ],
        tune=TuneConfig(auto=False),
    )
    cfg.paths.state_dir = str(tmp_path)
    app = create_app(cfg, plugins=[])
    stopped_pids: list[int] = []
    monkeypatch.setattr(gpu_ownership, "is_engine_pid", lambda pid: pid in (9001, 9002))
    monkeypatch.setattr(
        gpu_ownership, "stop_leftover_engine", lambda pid: stopped_pids.append(pid) or True
    )
    monkeypatch.setattr(
        gpu_ownership,
        "container_engine_pids",
        lambda ports: {9002} if 18090 in ports else set(),
    )
    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        srv = app.state.router._servers["m"]
        srv.process = SimpleNamespace(pid=8000, poll=lambda: None)

        async def _noop_stop() -> None:
            pass

        b_srv = SimpleNamespace(process=SimpleNamespace(pid=8001, poll=lambda: None), is_running=True, astop=_noop_stop)
        app.state.router._servers["b"] = b_srv
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app, client=("127.0.0.1", 1234)),
                base_url="http://test",
            ) as ac:
                assert (await ac.post("/admin/stop-leftover/9001")).status_code == 401
                assert (
                    await ac.post("/admin/stop-leftover/9001", headers={"Authorization": "Bearer wrong"})
                ).status_code == 403
                hdr = {"Authorization": "Bearer secret"}
                assert (await ac.post("/admin/stop-leftover/0", headers=hdr)).status_code == 400
                # Managed resident PID and managed B-Line container PID are both refused.
                assert (await ac.post("/admin/stop-leftover/8000", headers=hdr)).status_code == 400
                assert (await ac.post("/admin/stop-leftover/9002", headers=hdr)).status_code == 400
                # Non-engine PID is refused.
                assert (await ac.post("/admin/stop-leftover/7777", headers=hdr)).status_code == 404
                # Unmanaged leftover engine PID is stopped.
                r = await ac.post("/admin/stop-leftover/9001", headers=hdr)
                assert r.status_code == 200
                assert r.json() == {"pid": 9001, "stopped": True}
                assert stopped_pids == [9001]
        finally:
            srv.process = None
            app.state.router._servers.pop("b", None)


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
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script],
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if child_pid_file.exists():
                text = child_pid_file.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    child_pid = int(text)
                    break
            if parent.poll() is not None:
                err = parent.stderr.read() if parent.stderr is not None else ""
                raise AssertionError(f"parent exited early ({parent.returncode}): {err}")
            time.sleep(0.05)
        assert child_pid is not None, "parent never wrote child PID"
        parent.kill()
        parent.wait(timeout=5.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not _win_pid_alive(child_pid):
                child_pid = None
                return
            time.sleep(0.05)
        raise AssertionError(f"child PID {child_pid} survived parent kill despite Job Object")
    finally:
        if parent.stderr is not None:
            parent.stderr.close()
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5.0)
        if child_pid is not None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(child_pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )


def _win_pid_alive(pid: int) -> bool:
    done = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
        timeout=5.0,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if done.returncode != 0:
        return False
    return any(len(row) >= 2 and row[1].strip() == str(pid) for row in csv.reader(done.stdout.splitlines()))
