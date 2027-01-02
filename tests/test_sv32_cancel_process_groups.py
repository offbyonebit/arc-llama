"""Tests for SV32: cancelling, timing out, interrupting, or shutting down cleans up entire process groups."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from arc_llama import harness_install as hi
from arc_llama.agent import documents
from arc_llama.config import Config, GPUConfig, ServerConfig, TuneConfig
from arc_llama.server import create_app


def _scoped_signals(monkeypatch):
    """Restore real POSIX kill/killpg strictly for PIDs spawned in this test."""
    import posix

    own_pids: set[int] = set()
    guarded_popen = subprocess.Popen
    real_killpg = posix.killpg
    real_kill = posix.kill

    def tracking_popen(args, *a, **kw):
        proc = guarded_popen(args, *a, **kw)
        own_pids.add(proc.pid)
        return proc

    def scoped(real):
        def send(pid, sig):
            if pid not in own_pids:
                raise AssertionError(f"signal to unexpected pid/pgid {pid}")
            return real(pid, sig)

        return send

    monkeypatch.setattr(subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(os, "kill", scoped(real_kill))
    monkeypatch.setattr(os, "killpg", scoped(real_killpg))
    return own_pids, real_kill, real_killpg


def _child_alive(pid: int, real_kill) -> bool:
    try:
        real_kill(pid, 0)
    except ProcessLookupError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        # Treat zombies awaiting init/parent wait as exited.
        parts = stat_path.read_text(encoding="utf-8", errors="replace").rsplit(")", 1)
        if len(parts) == 2 and parts[1].strip().startswith("Z"):
            return False
    return True


def _wait_for_child_pid(pid_file: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pid_file.exists():
            text = pid_file.read_text(encoding="utf-8").strip()
            if text.isdigit():
                return int(text)
        time.sleep(0.02)
    raise AssertionError(f"child PID was not written to {pid_file}")


def _wait_dead(pid: int, real_kill, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _child_alive(pid, real_kill):
            return True
        time.sleep(0.03)
    return False


def _cleanup_group(pgid: int, real_killpg) -> None:
    import signal

    try:
        real_killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _spawner_script(pid_file: Path) -> str:
    return (
        "import pathlib, subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )


def _ctx(cancel: threading.Event | None = None) -> hi._Context:
    return hi._Context(
        progress=lambda _step, _done, _total: None,
        log_line=lambda _line: None,
        cancel=cancel or threading.Event(),
        runner=hi._default_runner,
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group test")
def test_installer_cancel_kills_grandchild(tmp_path: Path, monkeypatch) -> None:
    own_pids, real_kill, real_killpg = _scoped_signals(monkeypatch)
    pid_file = tmp_path / "child.pid"
    cancel = threading.Event()
    errors: list[BaseException] = []

    def run_job() -> None:
        try:
            hi._run(_ctx(cancel), [sys.executable, "-c", _spawner_script(pid_file)], step="spawn")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run_job)
    t.start()
    try:
        child_pid = _wait_for_child_pid(pid_file)
        assert _child_alive(child_pid, real_kill)
        cancel.set()
        t.join(timeout=5.0)
        assert errors and isinstance(errors[0], hi.InstallCancelledError)
        assert _wait_dead(child_pid, real_kill), f"grandchild {child_pid} survived cancel"
    finally:
        for pgid in list(own_pids):
            _cleanup_group(pgid, real_killpg)
        t.join(timeout=2.0)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group test")
def test_installer_timeout_kills_grandchild(tmp_path: Path, monkeypatch) -> None:
    own_pids, real_kill, real_killpg = _scoped_signals(monkeypatch)
    monkeypatch.setattr(hi, "COMMAND_TIMEOUT", 1.5)
    pid_file = tmp_path / "child.pid"
    try:
        with pytest.raises(hi.HarnessInstallError, match="took longer"):
            hi._run(_ctx(), [sys.executable, "-c", _spawner_script(pid_file)], step="slow")
        child_pid = _wait_for_child_pid(pid_file, timeout=1.0)
        assert _wait_dead(child_pid, real_kill), f"grandchild {child_pid} survived timeout"
    finally:
        for pgid in list(own_pids):
            _cleanup_group(pgid, real_killpg)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group test")
def test_installer_keyboard_interrupt_kills_grandchild(tmp_path: Path, monkeypatch) -> None:
    own_pids, real_kill, real_killpg = _scoped_signals(monkeypatch)
    pid_file = tmp_path / "child.pid"
    real_sleep = time.sleep
    fired = False

    def interrupt_once_spawned(secs: float) -> None:
        nonlocal fired
        if not fired and pid_file.exists():
            fired = True
            raise KeyboardInterrupt
        real_sleep(secs)

    monkeypatch.setattr(hi.time, "sleep", interrupt_once_spawned)
    try:
        with pytest.raises(KeyboardInterrupt):
            hi._run(_ctx(), [sys.executable, "-c", _spawner_script(pid_file)], step="ctrl-c")
        child_pid = _wait_for_child_pid(pid_file, timeout=1.0)
        assert _wait_dead(child_pid, real_kill), f"grandchild {child_pid} survived Ctrl+C"
    finally:
        for pgid in list(own_pids):
            _cleanup_group(pgid, real_killpg)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group test")
async def test_server_shutdown_cancels_active_install_and_kills_grandchild(
    tmp_path: Path, monkeypatch
) -> None:
    own_pids, real_kill, real_killpg = _scoped_signals(monkeypatch)
    pid_file = tmp_path / "child.pid"
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="admin"),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="bmg-g21", vram_mb=24576, name="Arc B60")],
        tune=TuneConfig(auto=False),
    )
    cfg.paths.state_dir = str(tmp_path)
    app = create_app(cfg, plugins=[])

    def fake_install(_cfg, _name, *, version, config_path, progress, log_line, cancel):
        del version, config_path
        hi._run(
            hi._Context(progress=progress, log_line=log_line, cancel=cancel, runner=hi._default_runner),
            [sys.executable, "-c", _spawner_script(pid_file)],
            step="install",
        )
        return hi.InstallResult(
            name="opencode",
            version="v1",
            binary=tmp_path / "opencode",
            install_dir=tmp_path,
            tested=True,
        )

    try:
        async with app.router.lifespan_context(app):
            await app.state.started.wait()
            app.state.harness_installs.installer = fake_install
            job = app.state.harness_installs.submit("opencode")
            child_pid = _wait_for_child_pid(pid_file)
            assert _child_alive(child_pid, real_kill)
        assert job.status == "cancelled"
        assert _wait_dead(child_pid, real_kill), f"grandchild {child_pid} survived server shutdown"
    finally:
        for pgid in list(own_pids):
            _cleanup_group(pgid, real_killpg)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group test")
def test_to_pdf_timeout_kills_fake_soffice_grandchild(tmp_path: Path, monkeypatch) -> None:
    own_pids, real_kill, real_killpg = _scoped_signals(monkeypatch)
    pid_file = tmp_path / "soffice_child.pid"
    fake_soffice = tmp_path / "soffice"
    fake_soffice.write_text(
        f"#!{sys.executable}\n" + _spawner_script(pid_file),
        encoding="utf-8",
    )
    fake_soffice.chmod(0o755)
    monkeypatch.setattr(documents.shutil, "which", lambda name: str(fake_soffice) if name == "soffice" else None)

    real_run_in_group = documents._run_in_group

    def short_timeout(cmd, *, timeout):
        return real_run_in_group(cmd, timeout=min(timeout, 1.5))

    monkeypatch.setattr(documents, "_run_in_group", short_timeout)
    src = tmp_path / "sheet.xlsx"
    src.write_bytes(b"fake")
    try:
        with pytest.raises(documents.ToolError, match="Could not convert"):
            documents._to_pdf(src, tmp_path)
        child_pid = _wait_for_child_pid(pid_file, timeout=1.0)
        assert _wait_dead(child_pid, real_kill), f"fake soffice grandchild {child_pid} survived timeout"
    finally:
        for pgid in list(own_pids):
            _cleanup_group(pgid, real_killpg)
