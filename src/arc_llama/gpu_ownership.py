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
