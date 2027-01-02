"""Shared process-group helpers for cancelling subprocesses and all their children."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from typing import Any


def process_group_kwargs() -> dict[str, Any]:
    """Return ``Popen`` kwargs that place a child in its own process group or session."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def kill_process_tree(
    pid: int,
    proc: subprocess.Popen[Any] | None = None,
    *,
    grace_seconds: float = 0.3,
    force_only: bool = False,
) -> None:
    """Terminate a command's entire process group (POSIX) or tree (Windows).

    Always signals ``pid`` directly via ``os.killpg(pid, ...)`` rather than
    calling ``os.getpgid(pid)``, so a process that wasn't detached into its own
    group can never cause Arc Llama to kill itself.
    """
    if pid <= 0:
        return
    if sys.platform == "win32":
        try:
            done = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if done.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        return
    if not force_only:
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            return
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError, OSError):
                return
            time.sleep(0.02)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def force_kill_process_tree(pid: int, proc: subprocess.Popen[Any] | None = None) -> None:
    """Immediately SIGKILL a process group (POSIX) or terminate a tree (Windows)."""
    kill_process_tree(pid, proc=proc, force_only=True)
