"""Introspect a local llama-server binary to discover its compute backend(s)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from arc_llama.arch import Backend

_IS_WINDOWS = sys.platform == "win32"

# Byte signatures that reliably appear in llama.cpp binaries built with the
# corresponding backend enabled.  We search for these instead of relying on
# `--version`, which does not currently print backend tags.
# NOTE: bare backend NAMES ("sycl", "vulkan", "oneapi") are deliberately excluded
# from the markers below. llama.cpp's meta-loader libggml.so enumerates every
# backend name as a plain string in ALL builds, regardless of which backends are
# actually compiled, so those bare names are not evidence a backend is present.
# Only registration symbols (ggml_backend_*) and real runtime library / API
# symbols (libsycl, libze_intel_gpu, libze_loader, libvulkan,
# vkGetInstanceProcAddr) are used as evidence.
_BACKEND_MARKERS: dict[Backend, list[bytes]] = {
    Backend.SYCL: [
        b"ggml_backend_sycl",
        b"ggml_backend_sycl_reg",
        b"libsycl",
        b"libze_intel_gpu",
        b"libze_loader",
    ],
    Backend.VULKAN: [
        b"ggml_backend_vulkan",
        b"ggml_backend_vulkan_reg",
        b"libvulkan",
        b"vkGetInstanceProcAddr",
    ],
}


def _scan_with_strings(path: Path) -> set[Backend]:
    """Use the system ``strings`` utility when available; much faster than a
    pure-Python scan on multi-hundred-megabyte binaries.

    On Windows ``strings`` is not installed by default, so this immediately
    falls back to the pure-Python scanner rather than raising.
    """
    strings_bin = shutil.which("strings")
    if strings_bin is None:
        if _IS_WINDOWS:
            return _scan_with_python(path)
        raise FileNotFoundError("strings")

    proc = subprocess.run(
        [strings_bin, "-n", "4", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        if _IS_WINDOWS:
            return _scan_with_python(path)
        raise RuntimeError(proc.stderr.strip() or "strings failed")

    text = proc.stdout
    found: set[Backend] = set()
    lowered = text.lower()
    for backend, markers in _BACKEND_MARKERS.items():
        if any(marker.decode().lower() in lowered for marker in markers):
            found.add(backend)
    return found


def _scan_with_python(path: Path, chunk_size: int = 1_048_576) -> set[Backend]:
    """Scan backend markers without materialising a binary's printable strings."""
    overlap = max(
        63,
        max(len(marker) for markers in _BACKEND_MARKERS.values() for marker in markers) - 1,
    )
    found: set[Backend] = set()
    tail = b""
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            window = tail + chunk
            for backend, markers in _BACKEND_MARKERS.items():
                if backend in found:
                    continue
                if any(marker in window for marker in markers):
                    found.add(backend)
            tail = window[-overlap:]
    return found


def _scan_file(path: Path) -> set[Backend]:
    """Scan one file, preferring the bounded-memory Python hot path.

    GNU ``strings`` was originally assumed faster, but it emits and captures
    the complete printable contents before we inspect it. Current SYCL shared
    libraries are large enough that a chunked byte scan is substantially
    faster and avoids a multi-second first-run pause. Keep ``strings`` as a
    compatibility fallback for unusual files the direct reader cannot open.
    """
    try:
        return _scan_with_python(path)
    except OSError:
        return _scan_with_strings(path)


def detect_backends(binary_path: str | Path) -> set[Backend]:
    """Return the set of compute backends embedded in a ``llama-server`` binary.

    Modern official llama.cpp release builds are modular: the compute backend
    lives in sibling shared libraries next to the executable or in system paths
    (e.g. ``libggml-vulkan.so`` holds the Vulkan markers, ``libggml-sycl.so``
    holds the SYCL markers). This function scans the target file AND its sibling
    ``libggml*.so*`` files, unioning the results. It never executes the binary.
    """
    path = Path(binary_path)
    if not path.exists() or not path.is_file():
        return set()
    found = _scan_file(path)
    if _IS_WINDOWS:
        siblings = sorted(path.parent.glob("ggml*.dll")) + sorted(path.parent.glob("libggml*.dll"))
        if path.parent.name == "bin":
            siblings += sorted(path.parent.parent.glob("lib/ggml*.dll"))
            siblings += sorted(path.parent.parent.glob("lib/libggml*.dll"))
            siblings += sorted(path.parent.parent.glob("lib/*/ggml-*.dll"))
    else:
        siblings = sorted(path.parent.glob("libggml*.so*"))
        if path.parent.name == "bin":
            siblings += sorted(path.parent.parent.glob("lib/libggml*.so*")) + sorted(
                path.parent.parent.glob("lib/*/libggml-*.so*")
            )
    seen_files: set[tuple[int, int]] = set()
    try:
        binary_stat = path.stat()
        seen_files.add((binary_stat.st_dev, binary_stat.st_ino))
    except OSError:
        pass
    for sibling in siblings:
        if not sibling.is_file() or sibling == path:
            continue
        try:
            sibling_stat = sibling.stat()
            identity = (sibling_stat.st_dev, sibling_stat.st_ino)
            if identity in seen_files:
                continue
            seen_files.add(identity)
            found |= _scan_file(sibling)
        except OSError:
            continue
        if {Backend.SYCL, Backend.VULKAN} <= found:
            break
    return found


def detect_llama_server_backend(binary_path: str | Path) -> Backend | None:
    """Return the most capable backend detected in the binary, if any.

    Prefers SYCL over Vulkan because that is the current Arc default; returns
    ``None`` when the binary cannot be read or no supported backend is found.
    """
    backends = detect_backends(binary_path)
    if Backend.SYCL in backends:
        return Backend.SYCL
    if Backend.VULKAN in backends:
        return Backend.VULKAN
    return None


_DEVICE_RE = re.compile(r"^\s*([A-Za-z]+)(\d+):\s*(.+?)\s*$")
# Trailing memory report, e.g. " (24480 MiB, 21994 MiB free)". Stripped so the
# name keeps its own parentheses: device names legitimately contain them
# ("Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)"), so we cannot simply cut at
# the first '(' — that yields the useless name "Intel". The first number is
# the device's total memory.
_MEM_SUFFIX_RE = re.compile(r"\s*\(\s*(\d+)?[^()]*MiB[^()]*\)\s*$")


def _name_tokens(name: str) -> set[str]:
    """Alphanumeric tokens of a device name, lowercased.

    Vendor decorations differ between how a GPU is detected and how Vulkan
    reports it ("Arc Pro B60 Graphics" vs "Intel(R) Arc(tm) Pro B60 Graphics
    (BMG G21)"), so neither string contains the other. Comparing token sets
    sidesteps the decorations entirely.
    """
    return {t for t in re.split(r"[^0-9a-z]+", name.lower()) if t}


def probe_backend_devices(
    binary_path: str | Path,
    backend: str = "Vulkan",
    *,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> list[tuple[int, str, int | None]] | None:
    """Probe *backend* devices from ``--list-devices``.

    Returns ``[(index, device_name, total_mib)]`` when the command succeeds and
    prints an ``Available devices:`` header (an empty list means the runtime
    explicitly reported no devices for *backend*). Returns ``None`` when the
    binary fails, times out, cannot run, or prints unrecognized output so
    callers never mistake an unknown state for a missing GPU.
    """
    try:
        proc = subprocess.run(  # noqa: S603
            [str(binary_path), "--list-devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None

    lines = ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()
    has_header = any(line.strip().lower() == "available devices:" for line in lines)
    devices: list[tuple[int, str, int | None]] = []
    for line in lines:
        m = _DEVICE_RE.match(line)
        if m and m.group(1) == backend:
            mem = _MEM_SUFFIX_RE.search(m.group(3))
            name = m.group(3)[: mem.start()].strip() if mem else m.group(3)
            mib = int(mem.group(1)) if mem and mem.group(1) else None
            devices.append((int(m.group(2)), name, mib))
    if devices:
        return devices
    return [] if has_header else None


def list_devices(
    binary_path: str | Path, backend: str = "Vulkan", *, timeout: float = 30.0, env: dict[str, str] | None = None
) -> list[tuple[int, str, int | None]]:
    """Return [(index, device_name, total_mib)] for *backend*'s ``--list-devices`` lines.

    *backend* is the line prefix llama.cpp prints ("Vulkan", "SYCL"); the index
    is the N of ``VulkanN``/``SYCLN``, which is the numbering ``--device`` takes.
    Returns an empty list if the binary cannot be run or prints nothing we
    recognise; callers must treat that as "unknown", never as "no GPUs".
    """
    return probe_backend_devices(binary_path, backend, timeout=timeout, env=env) or []


def sycl_probe_env(gpu: Any | None, *, oneapi_setvars: str | None = None) -> dict[str, str] | None:
    """Build a SYCL env for ``--list-devices`` without pinning a device index.

    Omits ``llama_server`` so ``build_env`` does not probe ``--list-devices``
    recursively, and clears ``ONEAPI_DEVICE_SELECTOR`` so a stale index cannot
    hide an Intel GPU during visibility checks.
    """
    if gpu is None:
        return None
    import dataclasses

    from arc_llama.arch import Arch, profile_for
    from arc_llama.launcher import build_env

    env = build_env(
        profile_for(Arch(gpu.arch) if gpu.arch else Arch.UNKNOWN),
        dataclasses.replace(gpu, backend=Backend.SYCL.value),
        llama_server=None,
        oneapi_setvars=oneapi_setvars,
    )
    env.pop("ONEAPI_DEVICE_SELECTOR", None)
    return env


def verify_intel_gpu_visible(
    binary_path: str | Path,
    backend: str | Backend = Backend.VULKAN,
    *,
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
    before_download: bool = False,
) -> None:
    """Raise ValueError when *backend* lists devices cleanly without any Intel GPU.

    Does not raise when the probe crashes, times out, fails to run, or outputs
    text we cannot recognize.
    """
    prefix = "SYCL" if Backend(backend) == Backend.SYCL else "Vulkan"
    devices = probe_backend_devices(binary_path, prefix, timeout=timeout, env=env)
    if devices is None or any("intel" in name.lower() for _, name, _ in devices):
        return

    detail = "none listed" if not devices else "found: " + ", ".join(n for _, n, _ in devices)[:80]
    download_note = " No model weights were downloaded." if before_download else ""
    if prefix == "Vulkan":
        raise ValueError(
            f"No Intel GPU visible to Vulkan ({detail}).{download_note} "
            "Install a Vulkan driver (Ubuntu/Debian: mesa-vulkan-drivers libvulkan1; "
            "Fedora: mesa-vulkan-drivers vulkan-loader; Arch: vulkan-intel vulkan-icd-loader; "
            "Windows: Intel Arc graphics driver) or check Linux /dev/dri/renderD* access "
            "(render and video groups)."
        )
    raise ValueError(
        f"No Intel GPU visible to SYCL ({detail}).{download_note} "
        "Check Intel compute runtime / oneAPI libraries (or try --backend vulkan) "
        "and Linux /dev/dri/renderD* access (render and video groups)."
    )


def list_vulkan_devices(binary_path: str | Path, *, timeout: float = 30.0, env: dict[str, str] | None = None) -> list[tuple[int, str]]:
    """Return [(vulkan_index, device_name)] as reported by ``--list-devices``."""
    return [(i, n) for i, n, _ in list_devices(binary_path, "Vulkan", timeout=timeout, env=env)]


def resolve_vulkan_index(devices: list[tuple[int, str]], *, gpu_name: str = "") -> int | None:
    """Pick the Vulkan index for an Intel GPU out of ``devices``.

    Vulkan enumerates every vendor, so the Arc card is not necessarily index 0.
    Matching is by name because ``--list-devices`` reports no PCI address.

    Returns None when the choice is ambiguous (several Intel devices and no
    usable *gpu_name* to disambiguate) or when nothing matches. A caller that
    gets None must not guess: guessing is what sent models to the wrong GPU.
    """
    if not devices:
        return None

    intel = [(i, n) for i, n in devices if "intel" in n.lower()]
    if not intel:
        return None
    if len(intel) == 1:
        return intel[0][0]

    # Several Intel devices: disambiguate on the detected name, e.g. two Arc
    # cards where only one is a B60. Substring matching does not work here
    # because of vendor decorations, so require every token of the detected
    # name to appear in the Vulkan name.
    if gpu_name:
        wanted = _name_tokens(gpu_name)
        if wanted:
            exact = [i for i, n in intel if wanted <= _name_tokens(n)]
            if len(exact) == 1:
                return exact[0]
    return None


def pick_intel_by_memory(devices: list[tuple[int, str, int | None]], vram_mb: int | None = None) -> int | None:
    """Fallback when names cannot tell several Intel devices apart.

    With the GPU's detected VRAM, pick the Intel device whose total memory is
    closest to it; without, the one with the most memory. Closest rather than
    largest because an iGPU reports a share of system RAM, often more than the
    Arc's own VRAM. A tie (identical cards) returns None.
    """
    intel = [(i, mib) for i, n, mib in devices if "intel" in n.lower() and mib]
    if not intel:
        return None
    scores = [(-abs(mib - vram_mb) if vram_mb else mib, i) for i, mib in intel]
    best = max(score for score, _ in scores)
    top = [i for score, i in scores if score == best]
    return top[0] if len(top) == 1 else None
