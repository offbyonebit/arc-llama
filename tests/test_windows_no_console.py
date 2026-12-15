"""Windows llama-server children run in their own hidden console.

That keeps a stray window from killing the model, and lets stop send Ctrl+C
to just that child so llama-server shuts down on its own. If Ctrl+C can't be
sent, or the exit gets stuck, stop goes to taskkill instead of sitting out
the whole drain. These run on any OS by faking the Windows pieces.
"""
from __future__ import annotations

import subprocess

import pytest

from arc_llama import launcher as launcher_mod
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.launcher import LlamaServer, build_plan

NEW_GROUP = 0x00000200
NO_WINDOW = 0x08000000


@pytest.fixture
def win(monkeypatch):
    monkeypatch.setattr(launcher_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", NEW_GROUP, raising=False)
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", NO_WINDOW, raising=False)
    return monkeypatch


def _server():
    plan = build_plan(
        Config(paths=type("P", (), {"llama_server": "/bin/llama-server"})()),
        ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
        GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
    )
    return LlamaServer(plan)


def _start_flags(monkeypatch, tmp_path, order=None):
    srv = _server()
    seen = {}

    class FakeProc:
        pid = 4242

        def poll(self):
            return None

    def fake_popen(*args, **kwargs):
        seen.update(kwargs)
        if order is not None:
            order.append(("popen",))
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    try:
        srv.start(log_dir=tmp_path / "logs")
    finally:
        srv.process = None
        srv.stop()
    return seen["creationflags"]


def test_child_gets_its_own_hidden_console_and_keeps_ctrl_c(win, tmp_path):
    # No new process group: that would switch Ctrl+C off in llama-server.
    assert _start_flags(win, tmp_path) == NO_WINDOW


def test_start_turns_ctrl_c_back_on_before_the_child_inherits_it(win, tmp_path):
    # Dec 13 Windows check: a router started with Ctrl+C ignored passed that
    # to llama-server, so every stop waited out the timeout and taskkill.
    order = []
    win.setattr(launcher_mod, "_allow_ctrl_c_in_children", lambda: order.append(("allow_ctrl_c",)))
    _start_flags(win, tmp_path, order)
    assert order == [("allow_ctrl_c",), ("popen",)]


def test_allow_ctrl_c_clears_the_inherited_flag(monkeypatch):
    import ctypes

    calls = []

    class Kernel32:
        def SetConsoleCtrlHandler(self, handler, add):  # noqa: N802 - Win32 name
            calls.append((handler, add))
            return 1

    # Swap windll only around this one call: real Windows code elsewhere uses it.
    monkeypatch.setattr(ctypes, "windll", type("W", (), {"kernel32": Kernel32()})(), raising=False)
    launcher_mod._allow_ctrl_c_in_children()
    monkeypatch.undo()
    assert calls == [(None, False)]


def test_allow_ctrl_c_is_a_no_op_without_windll(monkeypatch):
    import ctypes

    monkeypatch.delattr(ctypes, "windll", raising=False)
    launcher_mod._allow_ctrl_c_in_children()  # must not raise
    monkeypatch.undo()


def _stop(monkeypatch, *, ctrl_c_ok, exits_on_ctrl_c=False, drain=30.0):
    calls = []

    class FakeProc:
        pid = 4242
        dead = False

        def poll(self):
            return 0 if self.dead else None

        def wait(self, timeout):
            calls.append(("wait", timeout))
            if not self.dead:
                raise subprocess.TimeoutExpired("llama-server", timeout)

    proc = FakeProc()

    def fake_ctrl_c(pid):
        calls.append(("ctrl_c", pid))
        if ctrl_c_ok and exits_on_ctrl_c:
            proc.dead = True
        return ctrl_c_ok

    def fake_run(cmd, **kwargs):
        calls.append(("run", cmd, kwargs.get("creationflags")))
        proc.dead = True
        return subprocess.CompletedProcess(cmd, 0)

    srv = _server()
    monkeypatch.setattr(launcher_mod, "_send_ctrl_c", fake_ctrl_c)
    monkeypatch.setattr(subprocess, "run", fake_run)
    srv.process = proc
    srv.stop(drain_seconds=drain)
    return calls


def test_clean_ctrl_c_exit_needs_no_taskkill(win):
    calls = _stop(win, ctrl_c_ok=True, exits_on_ctrl_c=True)
    assert calls[0] == ("ctrl_c", 4242)
    assert not [c for c in calls if c[0] == "run"], calls


def test_failed_ctrl_c_skips_the_wait_and_hides_taskkill(win):
    calls = _stop(win, ctrl_c_ok=False, drain=30.0)
    waits = [c for c in calls if c[0] == "wait"]
    assert waits[0] == ("wait", 0), calls
    runs = [c for c in calls if c[0] == "run"]
    assert runs and runs[0][1][:4] == ["taskkill", "/F", "/T", "/PID"]
    assert runs[0][2] == NO_WINDOW


def test_stuck_shutdown_waits_short_not_the_full_grace(win):
    # Dec 12: a 60 s wait on a stuck exit made `arc-llama stop` give up.
    calls = _stop(win, ctrl_c_ok=True, drain=60.0)
    assert ("wait", launcher_mod.WINDOWS_EXIT_WAIT_SECONDS) in calls, calls
    assert [c for c in calls if c[0] == "run"], calls


def test_ctrl_c_helper_runs_detached_and_reports_failure(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs, cmd=cmd)
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "DETACHED_PROCESS", 0x8, raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert launcher_mod._send_ctrl_c(4242) is False
    assert seen["cmd"][-1] == "4242"
    assert seen["creationflags"] == 0x8


def test_ctrl_c_helper_survives_a_missing_python(monkeypatch):
    def boom(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", boom)
    assert launcher_mod._send_ctrl_c(4242) is False
