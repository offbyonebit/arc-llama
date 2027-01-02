"""Detect external llama-server and B-Line allocations on a Linux DRM GPU.

The resident lock coordinates participating launchers. DRM fdinfo also finds
legacy services that bypass that lock, including buffers evicted to system
memory. This is a best-effort admission check, not an OS-wide GPU reservation.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from arc_llama.failures import StartupFailureError

_PROC_ROOT = Path("/proc")
# llama.cpp and B-Line. The kernel cuts process names to 15 characters.
_ENGINES = ("llama-server", "xenithium-serve")

_DESKTOP_COMPOSITORS: frozenset[str] = frozenset(
    {
        "xorg",
        "xwayland",
        "x",
        "gnome-shell",
        "kwin_wayland",
        "kwin_x11",
        "kwin",
        "mutter",
        "cinnamon",
        "sway",
        "hyprland",
        "weston",
        "wayfire",
        "labwc",
        "niri",
        "river",
        "cosmic-comp",
        "picom",
        "compton",
        "marco",
        "xfwm4",
        "openbox",
        "compiz",
        "i3",
        "dwm",
        "bspwm",
        "lightdm",
        "gdm",
        "gdm-x-session",
        "gdm-wayland-ses",
        "sddm",
        "plasmashell",
        "gamescope",
        "cage",
    }
)

_BLINE_CARD_BUSY_RE = re.compile(
    r"(?:not started:\s*its\s+)?card(?:\(s\)|s)?\s+(?:are|is)\s+open\s+in\s+another\s+program",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GpuClient:
    """One readable Linux process holding DRM handle(s) on a PCI GPU."""

    pid: int
    comm: str
    service: str | None
    is_engine: bool
    is_desktop: bool
    allocated: bool


def _pci_slot(value: str) -> str:
    value = value.strip().lower()
    return f"0000:{value}" if value.count(":") == 1 else value


def is_desktop_process(comm: str) -> bool:
    """Return True when *comm* looks like a Linux display server or compositor."""
    name = comm.strip().lower()
    return name in _DESKTOP_COMPOSITORS or name.startswith(("kwin_", "gnome-shell", "hyprland"))


def bline_card_busy_line(log_text: str) -> str | None:
    """Return the first B-Line busy-card log line, or None."""
    for line in log_text.splitlines():
        if _BLINE_CARD_BUSY_RE.search(line):
            return line.strip()
    return None


def _process_service(process: Path) -> str | None:
    try:
        service = next(
            (
                part
                for part in (process / "cgroup").read_text(errors="replace").split("/")
                if part.strip().endswith(".service")
            ),
            None,
        )
        return service.strip() if service else None
    except OSError:
        return None


def container_engine_pids(ports: set[int]) -> set[int]:
    """Processes of our own B-Line containers, told apart by the port they serve."""
    if sys.platform != "linux" or not ports:
        return set()
    pids = set()
    for comm in _PROC_ROOT.glob("[0-9]*/comm"):
        try:
            if comm.read_text(errors="replace").startswith(_ENGINES[1]):
                args = (comm.parent / "cmdline").read_text(errors="replace").split("\0")
                if any(a == "--port" and b in map(str, ports) for a, b in zip(args, args[1:], strict=False)):
                    pids.add(int(comm.parent.name))
        except OSError:
            continue
    return pids


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _cmdline_has_port(args: list[str], port: int) -> bool:
    port_str = str(port)
    for idx, arg in enumerate(args):
        if arg == "--port" and idx + 1 < len(args) and args[idx + 1] == port_str:
            return True
        if arg == f"--port={port_str}":
            return True
    return False


def _match_engine_name(name: str) -> str | None:
    base = name.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    if base in ("llama-server", "llama-server.exe"):
        return "llama-server"
    if base in ("xenithium-server", "xenithium-server.exe", "xenithium-serve"):
        return "xenithium-server"
    return None


def _windows_process_image_name(pid: int) -> str | None:
    """Return the executable path/name of *pid* on Windows, or None."""
    import csv
    import ctypes
    from ctypes import wintypes

    windll = getattr(ctypes, "windll", None)
    kernel32 = getattr(windll, "kernel32", None) if windll is not None else None
    if kernel32 is not None:
        try:
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.QueryFullProcessImageNameW.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPWSTR,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if handle:
                try:
                    size = wintypes.DWORD(32768)
                    buf = ctypes.create_unicode_buffer(size.value)
                    if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                        return buf.value
                finally:
                    kernel32.CloseHandle(handle)
        except (AttributeError, ctypes.ArgumentError, OSError, TypeError, ValueError):
            pass
    import subprocess

    try:
        done = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=5.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    for row in csv.reader(done.stdout.splitlines()):
        if len(row) >= 2 and row[1].strip() == str(pid):
            return row[0].strip()
    return None


def _windows_listening_pids_on_port(port: int) -> list[int]:
    """Return Windows PIDs listening on *port* (IPv4 and IPv6, locale-independent)."""
    import subprocess

    try:
        done = subprocess.run(
            ["netstat", "-ano"],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=5.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    suffix = f":{port}"
    pids: list[int] = []
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() not in ("TCP", "TCPV6"):
            continue
        is_listener = parts[3].upper() == "LISTENING" or parts[2] in ("0.0.0.0:0", "[::]:0")
        if is_listener and parts[1].endswith(suffix) and parts[4].isdigit():
            pid = int(parts[4])
            if pid > 0 and pid not in pids:
                pids.append(pid)
    return pids


def find_leftover_engine_on_port(
    port: int, *, managed_pids: set[int] | None = None
) -> tuple[int, str] | None:
    """Find an unmanaged ``llama-server`` or B-Line process holding *port*."""
    ignored = managed_pids or set()
    if port <= 0:
        return None
    if sys.platform == "linux":
        try:
            entries = list(_PROC_ROOT.iterdir())
        except OSError:
            return None
        for entry in entries:
            if not (entry.name.isascii() and entry.name.isdecimal()):
                continue
            pid = int(entry.name)
            if pid in ignored:
                continue
            try:
                comm = (entry / "comm").read_text(errors="replace").strip()
                raw_args = (entry / "cmdline").read_text(errors="replace")
            except OSError:
                continue
            args = [part for part in raw_args.split("\0") if part]
            if not args or not _cmdline_has_port(args, port):
                continue
            matched = _match_engine_name(comm) or _match_engine_name(args[0])
            if matched is not None:
                return pid, matched
        return None
    if sys.platform == "win32":
        for pid in _windows_listening_pids_on_port(port):
            if pid in ignored:
                continue
            image = _windows_process_image_name(pid)
            if not image:
                continue
            matched = _match_engine_name(image)
            if matched is not None:
                return pid, matched
    return None


def is_engine_pid(pid: int) -> bool:
    """Return True when *pid* currently resolves to a ``llama-server`` or B-Line process."""
    if pid <= 0:
        return False
    if sys.platform == "linux":
        entry = _PROC_ROOT / str(pid)
        try:
            comm = (entry / "comm").read_text(errors="replace").strip()
            raw_args = (entry / "cmdline").read_text(errors="replace")
        except OSError:
            return False
        args = [part for part in raw_args.split("\0") if part]
        return bool(_match_engine_name(comm) or (args and _match_engine_name(args[0])))
    if sys.platform == "win32":
        image = _windows_process_image_name(pid)
        return bool(image and _match_engine_name(image))
    return False


def stop_leftover_engine(pid: int) -> bool:
    """Stop *pid* only if it still resolves to an engine process. Return True if confirmed gone."""
    import signal
    import time

    from arc_llama.process_tree import kill_process_tree

    if not is_engine_pid(pid):
        return False
    kill_process_tree(pid)
    if sys.platform == "win32":
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if not is_engine_pid(pid):
                return True
            time.sleep(0.05)
        return not is_engine_pid(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    # Fallback when a leftover wasn't a process-group leader.
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    kill_deadline = time.monotonic() + 1.0
    while time.monotonic() < kill_deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        time.sleep(0.05)
    return False


def drm_gpu_clients(
    pci_slot: str,
    ignored_pids: set[int] | None = None,
    *,
    engines_only: bool = False,
    allocated_only: bool = False,
) -> list[GpuClient]:
    """Return readable Linux processes holding DRM handle(s) on *pci_slot*."""
    if sys.platform != "linux" or not pci_slot.strip():
        return []
    ignored = ignored_pids or set()
    target_slot = _pci_slot(pci_slot)
    try:
        processes = list(_PROC_ROOT.iterdir())
    except OSError:
        return []
    clients: list[GpuClient] = []
    for process in processes:
        if not (process.name.isascii() and process.name.isdecimal()) or int(process.name) in ignored:
            continue
        try:
            comm = (process / "comm").read_text(errors="replace").strip()
            is_engine = comm.startswith(_ENGINES)
            if engines_only and not is_engine:
                continue
            handles = list((process / "fdinfo").iterdir())
        except OSError:
            # A process may exit during inspection, or belong to another user.
            continue
        matched = False
        allocated = False
        for handle in handles:
            try:
                with handle.open(errors="replace") as stream:
                    text = stream.read(16_384)
            except OSError:
                continue
            fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
            if _pci_slot(fields.get("drm-pdev", "")) != target_slot:
                continue
            matched = True
            for key, value in fields.items():
                if key.startswith("drm-total-") and not key.startswith("drm-total-cycles"):
                    # Memory accounting values may carry a byte-unit suffix; a
                    # bare number means bytes. Cycle counters and resident
                    # bytes are not allocation totals.
                    parts = value.split()
                    if len(parts) == 1 or (
                        len(parts) == 2 and parts[1] in {"B", "KiB", "MiB", "GiB"}
                    ):
                        try:
                            allocated |= int(parts[0]) > 0
                        except ValueError:
                            continue
            if allocated:
                break
        if matched and (not allocated_only or allocated):
            clients.append(
                GpuClient(
                    pid=int(process.name),
                    comm=comm,
                    service=_process_service(process),
                    is_engine=is_engine,
                    is_desktop=is_desktop_process(comm),
                    allocated=allocated,
                )
            )
    clients.sort(key=lambda c: (not c.is_engine, not c.allocated, not c.is_desktop, c.pid))
    return clients


def check_gpu_ownership(pci_slot: str, ignored_pids: set[int] | None = None) -> None:
    """Refuse a load when another readable model server owns this GPU.

    Only model servers with positive allocation totals on the exact PCI device
    count. Other GPUs, desktop DRM clients, and empty handles are unaffected.
    Windows does not expose Linux DRM fdinfo; its shutdown checks still apply.
    """
    clients = drm_gpu_clients(pci_slot, ignored_pids, engines_only=True, allocated_only=True)
    if not clients:
        return
    client = clients[0]
    owner = f"{client.service} (PID {client.pid})" if client.service else f"PID {client.pid}"
    raise StartupFailureError(
        "gpu_unavailable",
        f"Another {'llama-server' if client.comm.startswith('llama') else 'B-Line'} owns allocations on GPU {pci_slot}: {owner}.",
        "Stop the conflicting model server before loading this model. "
        "Disable its automatic startup if Arc Llama should own this GPU.",
        details={
            "gpu": pci_slot,
            "pid": client.pid,
            "service": client.service,
            "reason": "external_model_owner",
        },
    )


def describe_busy_gpu_failure(
    pci_slot: str,
    ignored_pids: set[int] | None = None,
    *,
    log_line: str = "",
) -> StartupFailureError:
    """Build a clear StartupFailureError explaining what holds *pci_slot* open for B-Line."""
    ignored = (ignored_pids or set()) | {os.getpid()}
    clients = drm_gpu_clients(pci_slot, ignored) if pci_slot else []
    slot_label = f"GPU {pci_slot}" if pci_slot else "the GPU"
    chosen = (
        next((c for c in clients if c.is_engine), None)
        or next((c for c in clients if c.is_desktop), None)
        or (clients[0] if clients else None)
    )
    details: dict[str, object] = {"gpu": pci_slot, "desktop": bool(chosen and chosen.is_desktop)}
    if log_line:
        details["log_line"] = log_line
    if chosen is None:
        details["reason"] = "gpu_open_in_other_program"
        return StartupFailureError(
            "gpu_unavailable",
            f"B-Line could not start because {slot_label} is open in another program.",
            "Close any other program using this GPU. If this GPU drives your monitor, "
            "another card or the PC's built-in graphics has to drive the display.",
            details=details,
        )
    owner = f"{chosen.service} (PID {chosen.pid})" if chosen.service else f"PID {chosen.pid}"
    details["pid"] = chosen.pid
    details["program"] = chosen.comm
    details["service"] = chosen.service
    if chosen.is_engine:
        engine_label = "llama-server" if chosen.comm.startswith("llama") else "B-Line"
        details["reason"] = "external_model_owner"
        return StartupFailureError(
            "gpu_unavailable",
            f"B-Line could not start because another {engine_label} has {slot_label} open: {owner}.",
            "Stop the conflicting model server before starting B-Line. "
            "Disable its automatic startup if Arc Llama should own this GPU.",
            details=details,
        )
    if chosen.is_desktop:
        details["reason"] = "desktop_using_gpu"
        return StartupFailureError(
            "gpu_unavailable",
            f"B-Line could not start because {slot_label} is in use by your desktop ({chosen.comm}, {owner}).",
            "B-Line needs exclusive access to this GPU. Another card or the PC's built-in graphics has to drive the monitor.",
            details=details,
        )
    details["reason"] = "gpu_open_in_other_program"
    return StartupFailureError(
        "gpu_unavailable",
        f"B-Line could not start because {slot_label} is open in another program: {chosen.comm} ({owner}).",
        f"Close {chosen.comm} before starting B-Line on {slot_label}.",
        details=details,
    )


def host_memory_mb() -> tuple[int, int] | None:
    """Return Linux ``(MemTotal, MemAvailable)`` in MiB, or None when unavailable."""
    if sys.platform != "linux":
        return None
    try:
        fields = {}
        for line in (_PROC_ROOT / "meminfo").read_text(errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key in {"MemAvailable", "MemTotal"}:
                fields[key] = int(value.split()[0]) // 1024
        total, available = fields["MemTotal"], fields["MemAvailable"]
        if total <= 0 or available < 0:
            return None
        return total, available
    except (OSError, KeyError, ValueError, IndexError):
        return None


def host_memory_pressure(
    *,
    max_reserve_mb: int = 12 * 1024,
    reserve_fraction: tuple[int, int] = (2, 5),
) -> dict[str, int] | None:
    """Detect critically low available Linux RAM without querying the GPU.

    By default keeps 40% of host RAM available during loading, bounded to
    512 MiB–12 GiB. Large GPU allocations can consume host-visible memory
    outside the model process's cgroup, so a small reserve may not leave time
    for cleanup. Callers with explicit engine RAM budgets (such as B-Line)
    may override the reserve bounds. Missing OS counters disable this check.
    """
    mem = host_memory_mb()
    if mem is None:
        return None
    total, available = mem
    num, den = reserve_fraction
    reserve = max(512, min(max_reserve_mb, total * num // den))
    if available >= reserve:
        return None
    return {"available_host_mb": available, "reserved_host_mb": reserve}
