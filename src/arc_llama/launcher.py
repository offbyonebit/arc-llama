"""Manage llama-server subprocesses.

A `LlamaServer` owns one llama-server process bound to one model on one GPU.
It builds the command line from an arch profile + recipe + model config so the
SYCL gotchas are applied uniformly.

Subprocesses are launched with `setsid` (so they own a fresh process group we
can `killpg`) AND `PR_SET_PDEATHSIG=SIGTERM` so the kernel reaps the child if
the arc-llama parent dies hard — no orphan llama-servers holding VRAM.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:  # pragma: no cover - import availability differs by platform
    fcntl = __import__("fcntl")
except ImportError:
    fcntl = None  # type: ignore[assignment]

import httpx

from arc_llama.arch import Arch, ArchProfile, Backend, profile_for
from arc_llama.binary import (
    detect_backends,
    list_devices,
    pick_intel_by_memory,
    resolve_vulkan_index,
)
from arc_llama.bline_runtime import (
    bline_device_lost_line,
    build_bline_launch_plan,
    describe_bline_device_lost_failure,
    stop_container,
    write_key_file,
)
from arc_llama.config import Config, GPUConfig, ModelConfig, default_state_dir
from arc_llama.failures import StartupFailureError
from arc_llama.gguf_meta import has_mtp_heads, trained_context_length
from arc_llama.gpu_ownership import (
    bline_card_busy_line,
    check_gpu_ownership,
    container_engine_pids,
    describe_busy_gpu_failure,
    host_memory_pressure,
)
from arc_llama.platform_checks import (
    oneapi_runtime_env_needed,
    oneapi_setvars_path,
    source_setvars,
)
from arc_llama.policy import apply_launch_policy
from arc_llama.server_caps import ServerCaps, probe_server_caps

_DEFAULT_PROBE_SERVER_CAPS = probe_server_caps

log = logging.getLogger("arc_llama.launcher")


async def _await_cleanup(future: asyncio.Future[Any]) -> Any:
    """Finish started cleanup before propagating caller cancellation.

    Cancelling a to_thread await cannot stop its worker. Shield its future,
    including repeated cancellation, so cleanup cannot outlive its caller.
    """
    interrupted: asyncio.CancelledError | None = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as exc:
            if future.cancelled():
                raise
            interrupted = exc
    result = future.result()
    if interrupted is not None:
        raise interrupted
    return result


DEFAULT_HEALTH_TIMEOUT = 300  # seconds: cold loads with SYCL JIT and slow disks took 106 s on Windows
# Only used while a model starts. A refused connection or llama-server's 503
# costs nothing, and a 1.5 s interval added 0.75 s to the average load.
HEALTH_POLL_INTERVAL = 0.25
# A new runtime compiles its GPU kernels on the first load (87-92 s of a
# 100-107 s load on a B60 under Windows). Say so once when a load runs long.
COMPILE_HINT_AFTER = 30.0
FIRST_LOAD_COMPILE_HINT = (
    "The first load after installing or updating the runtime compiles GPU kernels. "
    "This can take a minute or two; later loads skip it."
)


def load_timeout_hint(run_log: str) -> str:
    """Say which step a timed-out load was on, from this run's llama-server log."""
    if "llama_context:" in run_log or "warming up the model" in run_log:
        return (
            f"It had read the model and was still warming up. {FIRST_LOAD_COMPILE_HINT} "
            "Retry, or raise server.model_load_seconds."
        )
    if "load_tensors:" in run_log:
        return (
            "It was still reading the model file. A slow drive such as USB takes longer: "
            "move the file to an internal drive, or raise server.model_load_seconds."
        )
    return (
        "Open the retained model log, correct the reported problem, and retry. "
        "If it was still loading, raise server.model_load_seconds."
    )

# Log rotation for llama-server subprocess logs.
_MAX_LOG_BYTES = 50 * 1024 * 1024
_LOG_BACKUPS = 3

# llama.cpp's own startup lines: which device a model loaded on, how many
# layers went to it, and where the weights live.
_USING_DEVICE_RE = re.compile(r"using device (\S+) \((.*)\) - \d+ MiB free")
_OFFLOADED_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_MODEL_BUFFER_RE = re.compile(r"load_tensors:\s+(\S+) model buffer size")
_MODEL_BUFFER_SIZE_RE = re.compile(
    r"load_tensors:\s+(\S+)\s+model buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB"
)
_LOG_BUILD_RE = re.compile(
    r"\(build (\d+),\s*commit\b|version:\s*(\d+)\s*\(|\bb(\d{4,6})\b"
)
_TAG_BUILD_RE = re.compile(r"\(build (\d+)[,)]|\bb(\d+)\b|^(\d+)$")
_GEMMA4_MOE_SYCL_MIN_BUILD = 12827
_GEMMA4_MOE_SYCL_MAX_BUILD = 13070
_COUNTED_CPU_FLAGS = ("--n-cpu-moe", "-ncmoe", "--n-cpu-ffn")


def _used_devices(log_text: str) -> dict[str, str]:
    """{"Vulkan0": "Intel(R) Arc(tm) Pro B60 Graphics", ...} from "using device" lines."""
    return {
        m.group(1): re.sub(r"\) \((?:unknown id|[0-9A-Fa-f:.]+)$", "", m.group(2))
        for m in _USING_DEVICE_RE.finditer(log_text)
    }


def _requests_cpu_only(argv: list[str] | tuple[str, ...]) -> bool:
    """Return True when launch arguments explicitly request zero GPU layers."""
    last: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-ngl", "--n-gpu-layers", "--gpu-layers") and i + 1 < len(argv):
            last = argv[i + 1]
            i += 2
            continue
        if arg.startswith(("--n-gpu-layers=", "--gpu-layers=", "-ngl=")):
            last = arg.split("=", 1)[1]
        i += 1
    return last == "0"


def _is_cpu_buffer(name: str) -> bool:
    return "CPU" in name or name.endswith("_Host")


def _format_gb(nbytes: int) -> str:
    gb = nbytes / (1024**3)
    return f"{round(gb)}" if gb >= 1.0 else f"{gb:.1f}"


def _extract_model_arg(argv: list[str] | tuple[str, ...]) -> str | None:
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-m", "--model") and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--model="):
            return arg.split("=", 1)[1]
        i += 1
    return None


def _requests_partial_cpu_offload(argv: list[str] | tuple[str, ...]) -> bool:
    """Return True when launch arguments explicitly put part of the model on CPU."""
    last_ngl: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--cpu-moe":
            return True
        if arg in ("-ot", "--override-tensor") and i + 1 < len(argv):
            return True
        if arg.startswith(("-ot=", "--override-tensor=")):
            return True
        counted_val: str | None = None
        if arg in _COUNTED_CPU_FLAGS and i + 1 < len(argv):
            counted_val = argv[i + 1]
            i += 2
        elif arg.startswith(tuple(f"{f}=" for f in _COUNTED_CPU_FLAGS)):
            counted_val = arg.split("=", 1)[1]
            i += 1
        elif arg in ("-ngl", "--n-gpu-layers", "--gpu-layers") and i + 1 < len(argv):
            last_ngl = argv[i + 1]
            i += 2
            continue
        elif arg.startswith(("--n-gpu-layers=", "--gpu-layers=", "-ngl=")):
            last_ngl = arg.split("=", 1)[1]
            i += 1
            continue
        else:
            i += 1
            continue
        if counted_val is not None:
            try:
                if int(counted_val.strip()) > 0:
                    return True
            except ValueError:
                return True
    if last_ngl is not None:
        lowered = last_ngl.strip().lower()
        if lowered not in ("all", "auto", "-1"):
            try:
                if 0 <= int(lowered) < 999:
                    return True
            except ValueError:
                pass
    return False


def gemma4_moe_sycl_affected(build_tag: str | None, backend: str | None) -> bool:
    """True when SYCL runs a llama.cpp build that keeps Gemma 4 MoE experts on CPU."""
    if not build_tag or (backend or "").lower() != "sycl":
        return False
    m = _TAG_BUILD_RE.search(build_tag.strip())
    if not m:
        return False
    build = int(m.group(1) or m.group(2) or m.group(3))
    return _GEMMA4_MOE_SYCL_MIN_BUILD <= build <= _GEMMA4_MOE_SYCL_MAX_BUILD


def _log_build_number(log_text: str) -> str | None:
    m = _LOG_BUILD_RE.search(log_text)
    if not m:
        return None
    return f"b{m.group(1) or m.group(2) or m.group(3)}"


def startup_device_warning(
    log_text: str,
    gpu_name: str = "",
    *,
    input_embd_bytes: int = 0,
    explicit_cpu_split: bool = False,
    gemma4_moe_sycl_hint: bool = False,
) -> str | None:
    """Why llama-server's startup log looks like a CPU or wrong-GPU load, or None.

    A log without the lines is unknown, never reported as a fallback.
    """
    offloaded = _OFFLOADED_RE.search(log_text)  # first one is the main model
    buffers = _MODEL_BUFFER_RE.findall(log_text)
    devices = _used_devices(log_text)
    if offloaded and offloaded.group(1) == "0":
        return f"0/{offloaded.group(2)} layers were offloaded to the GPU, so the model runs on the CPU"
    if buffers and all(_is_cpu_buffer(b) for b in buffers):
        return "llama.cpp put all model weights in CPU memory, so the model runs on the CPU"
    wanted = set(re.findall(r"[0-9a-z]+", gpu_name.lower()))
    wanted_models = {t for t in wanted if re.fullmatch(r"[ab]\d{2,3}[a-z]?", t)}  # b60, a770
    for dev, desc in devices.items():
        have = set(re.findall(r"[0-9a-z]+", desc.lower()))
        if "intel" not in have or (
            len(devices) == 1
            and (("arc" in wanted and "arc" not in have) or (wanted_models and not wanted_models & have))
        ):
            return f"llama.cpp loaded the model on {dev} ({desc}), not the configured GPU {gpu_name or ''}".rstrip()
    if not explicit_cpu_split:
        cpu_mib = 0.0
        gpu_mib = 0.0
        for buf_name, size_text in _MODEL_BUFFER_SIZE_RE.findall(log_text):
            size_mib = float(size_text)
            if _is_cpu_buffer(buf_name):
                cpu_mib += size_mib
            else:
                gpu_mib += size_mib
        if cpu_mib > 0 and gpu_mib > 0:
            cpu_bytes = max(0, int(cpu_mib * 1024 * 1024) - max(0, input_embd_bytes))
            gpu_bytes = int(gpu_mib * 1024 * 1024)
            total_bytes = cpu_bytes + gpu_bytes
            if cpu_bytes > 0 and total_bytes > 0 and cpu_bytes > 0.10 * total_bytes:
                msg = (
                    f"About {_format_gb(cpu_bytes)} of {_format_gb(total_bytes)} GB "
                    "is on the processor, so this is slow."
                )
                if gemma4_moe_sycl_hint:
                    msg += " Use Vulkan for this one."
                return msg
    return None


def startup_device_summary(log_text: str) -> str | None:
    """" on Vulkan0: <GPU name>, 65/65 layers on GPU" from the startup log, or None."""
    devices = ", ".join(f"{dev}: {desc}" for dev, desc in _used_devices(log_text).items())
    offloaded = _OFFLOADED_RE.search(log_text)
    if not devices and not offloaded:
        return None
    where = f" on {devices}" if devices else ""
    return where + (f", {offloaded.group(1)}/{offloaded.group(2)} layers on GPU" if offloaded else "")


_IS_WINDOWS = sys.platform == "win32"
# llama-server only handles CTRL_C_EVENT. CTRL_BREAK fell through to
# Windows' default ExitProcess, which sat ~60 s in GPU teardown before
# taskkill, and the next load in that server ran about 2x slower. A child's
# console can only be signalled from inside it, so a throwaway helper attaches
# to it (attaching here would detach the router from its own console).
_CTRL_C_HELPER = (
    "import ctypes,sys;k=ctypes.windll.kernel32;k.FreeConsole();"
    "ok=k.AttachConsole(int(sys.argv[1])) and k.SetConsoleCtrlHandler(None,1)"
    " and k.GenerateConsoleCtrlEvent(0,0);sys.exit(0 if ok else 1)"
)
# A clean exit after Ctrl+C takes a few seconds; llama-server drops in-flight
# requests on Ctrl+C anyway, so past this taskkill beats a stuck teardown.
WINDOWS_EXIT_WAIT_SECONDS = 15.0


def _allow_ctrl_c_in_children() -> None:
    """Children inherit "ignore Ctrl+C" from us (set by `start /b` or a new
    process group). Clear it so a child takes stop's Ctrl+C."""
    try:
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass


def _send_ctrl_c(pid: int) -> bool:
    """Ask a Windows llama-server to shut down as if Ctrl+C was pressed."""
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CTRL_C_HELPER, str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001


def _build_windows_job_api(kernel32: Any) -> tuple[Any, Any]:
    """Define Win64-safe argtypes/restype and return ``(extended_limit_cls, info_class)``."""
    from ctypes import wintypes

    class _JobBasicLimitInfo(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobBasicLimitInfo),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return _JobExtendedLimitInfo, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION


def _create_kill_on_close_job(kernel32: Any) -> int | None:
    """Create a Windows Job Object configured with ``KILL_ON_JOB_CLOSE``."""
    ext_cls, info_class = _build_windows_job_api(kernel32)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = ext_cls()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel32.SetInformationJobObject(
        job,
        info_class,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not ok:
        kernel32.CloseHandle(job)
        return None
    return int(job)


def _assign_process_to_job(kernel32: Any, job: int, proc: Any) -> bool:
    """Assign *proc* to *job*, preferring ``proc._handle`` when present."""
    raw_handle = getattr(proc, "_handle", None)
    owned_handle: int | None = None
    try:
        if raw_handle is not None:
            proc_handle = int(raw_handle)
        else:
            pid = getattr(proc, "pid", None)
            if not isinstance(pid, int) or pid <= 0:
                return False
            owned = kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not owned:
                return False
            owned_handle = int(owned)
            proc_handle = owned_handle
        return bool(kernel32.AssignProcessToJobObject(job, proc_handle))
    finally:
        if owned_handle is not None:
            kernel32.CloseHandle(owned_handle)


def _attach_kill_on_close_job(proc: Any, *, kernel32: Any | None = None) -> int | None:
    """Attach a Windows subprocess to a kill-on-close Job Object; non-fatal on failure."""
    if kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        kernel32 = getattr(windll, "kernel32", None)
    if kernel32 is None:
        return None
    job: int | None = None
    try:
        job = _create_kill_on_close_job(kernel32)
        if job is None:
            log.warning("Could not create Windows Job Object for pid=%s", getattr(proc, "pid", "?"))
            return None
        if not _assign_process_to_job(kernel32, job, proc):
            log.warning("Could not assign pid=%s to Windows Job Object", getattr(proc, "pid", "?"))
            kernel32.CloseHandle(job)
            return None
        return job
    except (AttributeError, ctypes.ArgumentError, OSError, TypeError, ValueError):
        if job is not None:
            try:
                kernel32.CloseHandle(job)
            except (AttributeError, ctypes.ArgumentError, OSError):
                pass
        log.warning(
            "Windows Job Object setup failed for pid=%s", getattr(proc, "pid", "?"), exc_info=True
        )
        return None


def _close_job_handle(job: int | None, *, kernel32: Any | None = None) -> None:
    """Close a retained Windows Job Object handle after the child process has exited."""
    if job is None:
        return
    if kernel32 is None:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return
        kernel32 = getattr(windll, "kernel32", None)
    if kernel32 is None:
        return
    try:
        from ctypes import wintypes

        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(job)
    except (AttributeError, ctypes.ArgumentError, OSError):
        pass


# Linux prctl(2) constant. We don't import a real binding — one syscall.
_PR_SET_PDEATHSIG = 1


_libc: ctypes.CDLL | None = None


def _load_libc() -> ctypes.CDLL | None:
    global _libc
    if _libc is not None:
        return _libc
    try:
        lib = ctypes.CDLL("libc.so.6", use_errno=True)
        # int prctl(int option, unsigned long arg2, ...arg5)
        lib.prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        lib.prctl.restype = ctypes.c_int
        _libc = lib
    except OSError:
        _libc = None
    return _libc


def _preexec_isolate_and_pdeathsig() -> None:
    """preexec_fn: detach into a new session and tie our lifetime to the parent's.

    Runs in the child between fork and exec. setsid() makes the child a new
    process-group/session leader (so we can `killpg` it cleanly), prctl with
    PR_SET_PDEATHSIG ensures the kernel sends us SIGTERM the moment the parent
    arc-llama process exits — covers crashes, SIGKILL, oom-killer, etc.

    NOTE: PDEATHSIG tracks the *thread* that did the fork, not the whole parent
    process. If Python's main thread dies but a worker thread is what spawned us,
    we wouldn't get the signal. arc-llama spawns from the asyncio loop running
    in the main thread, so this is a non-issue today, but a future move to a
    thread-pool launcher would need rework.
    """
    os.setsid()  # type: ignore[attr-defined]
    libc = _load_libc()
    if libc is None:
        return
    rc = libc.prctl(_PR_SET_PDEATHSIG, ctypes.c_ulong(int(signal.SIGTERM)), 0, 0, 0)
    if rc != 0:
        # Can't really log here — preexec_fn runs in a fragile post-fork state.
        # The child will simply not receive PDEATHSIG; not fatal.
        pass


def _shift_log_backups(log_path: Path) -> None:
    """Shift historic log backups so at most ``_LOG_BACKUPS`` copies remain."""
    for i in range(_LOG_BACKUPS - 1, 0, -1):
        src = log_path.parent / f"{log_path.name}.{i}"
        dst = log_path.parent / f"{log_path.name}.{i + 1}"
        if src.exists():
            try:
                src.replace(dst)
            except OSError:
                pass


def _rotate_log(log_path: Path) -> None:
    """Rotate an existing log file so it doesn't grow unbounded.

    Keeps up to ``_LOG_BACKUPS`` historic files (``.log.1`` .. ``.log.N``).
    """
    if not log_path.exists():
        return
    try:
        if log_path.stat().st_size < _MAX_LOG_BYTES:
            return
    except OSError:
        return
    if _LOG_BACKUPS <= 0:
        try:
            log_path.unlink()
        except OSError:
            pass
        return
    _shift_log_backups(log_path)
    try:
        log_path.replace(log_path.parent / f"{log_path.name}.1")
    except OSError:
        pass


_TAIL_CHUNK_BYTES = 64 * 1024


def read_tail_lines(path: Path, lines: int, *, max_bytes: int = 1024 * 1024) -> list[str]:
    """Read the last *lines* lines of *path* with bounded memory."""
    if lines <= 0 or max_bytes <= 0:
        return []
    try:
        if path.is_symlink() or not path.is_file():
            return []
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            pos = fh.tell()
            chunks: list[bytes] = []
            read_total = 0
            newline_count = 0
            while pos > 0 and read_total < max_bytes and newline_count < lines + 2:
                step = min(_TAIL_CHUNK_BYTES, pos, max_bytes - read_total)
                pos -= step
                fh.seek(pos)
                data = fh.read(step)
                if not data:
                    break
                chunks.append(data)
                read_total += len(data)
                newline_count += data.count(b"\n")
    except OSError:
        return []
    buf = b"".join(reversed(chunks))
    if pos > 0:
        nl = buf.find(b"\n")
        if nl != -1:
            buf = buf[nl + 1 :]
    return buf.decode("utf-8", errors="replace").splitlines()[-lines:]


def is_health_response_ok(
    response: httpx.Response, *, accept_empty_health: bool = False
) -> bool:
    """Return True when a backend /health response indicates readiness.

    llama.cpp responds with HTTP 200 and JSON ``{"status": "ok"}``.
    B-Line (``xenithium-server``) responds with HTTP 200 and an empty body.
    """
    if response.status_code != 200:
        return False
    if accept_empty_health and not response.content.strip():
        return True
    try:
        payload = response.json()
    except ValueError:
        return False
    return isinstance(payload, dict) and payload.get("status") == "ok"


@dataclass
class LaunchPlan:
    """Everything needed to invoke llama-server for one model."""

    argv: list[str]
    env: dict[str, str]
    cwd: str | None = None
    health_url: str = ""
    backend_url: str = ""
    # Held by the parent for the lifetime of the child when single-resident
    # mode is enabled. This coordinates separate arc-llama processes too.
    resident_lock_path: Path | None = None
    gpu_pci_slot: str | None = None
    gpu_name: str = ""
    # Optional internal bearer token forwarded by the router (e.g. B-Line).
    auth_token: str | None = None
    # The Docker container the engine runs in, when argv is a `docker run`. It
    # outlives the docker command, so stopping has to name it.
    container: str = ""
    # True for backends like xenithium-server whose /health returns HTTP 200 with an empty body.
    accept_empty_health: bool = False
    # Holds auth_token for the engine to read. Written on every start, removed on stop.
    key_file: Path | None = None
    # Override the load-time host RAM reserve cap (MiB), e.g. B-Line emergency floor.
    host_ram_reserve_mb: int | None = None
    # Recorded by build_bline_launch_plan so _check_vram_fit validates the exact built mode.
    bline_low_ram: bool | None = None


# Environment variables that only make sense for the SYCL backend; they can
# confuse the Vulkan loader or cause unnecessary backend initialization delays.
_SYCL_ONLY_ENVS: frozenset[str] = frozenset(
    {
        "ONEAPI_DEVICE_SELECTOR",
        "ZES_ENABLE_SYSMAN",
        "SYCL_CACHE_PERSISTENT",
        "SYCL_CACHE_DIR",
        "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS",
        "SYCL_DEVICE_FILTER",
        "SYCL_DEVICE_ALLOWLIST",
        "GGML_SYCL_DISABLE_OPT",
    }
)


# -ctxcp 8 is what kept the production 27B's RSS flat (Nov 11). A 2048 MiB
# prompt cache was too small: a hybrid 27B's saved state passes it near 14K
# tokens, and a side request evicted the main chat's state at 6K.
DEFAULT_CTX_CHECKPOINTS = 8


def default_cache_ram_mib() -> int:
    """llama.cpp's own 8 GiB, or a quarter of RAM on smaller machines."""
    from arc_llama.issue_report import _total_ram_mib

    ram = _total_ram_mib()
    return min(8192, ram // 4) if ram else 4096


@lru_cache(maxsize=8)
def _devices_cached(binary_path: str, backend: str = "Vulkan", env_key: tuple[tuple[str, str], ...] = ()) -> tuple[tuple[int, str, int | None], ...]:
    return tuple(list_devices(binary_path, backend, env=dict(env_key) if env_key else None))


def _vulkan_index_for(gpu: GPUConfig, llama_server: str | Path | None, probe_env: dict[str, str] | None = None) -> int | None:
    """Resolve the Vulkan device index for *gpu*, or None to leave it unset.

    The index is the N of ``VulkanN`` in ``--list-devices``, passed as
    ``--device VulkanN``. Returning None means "pass no --device", which lets
    llama.cpp apply its own default. That is deliberately preferred over
    guessing: a wrong index runs the model on another vendor's GPU and looks
    like success.
    """
    if gpu.vulkan_index is not None:
        return gpu.vulkan_index

    if llama_server:
        devices = list(_devices_cached(str(llama_server), "Vulkan", tuple(sorted(probe_env.items())) if probe_env else ()))
        index = resolve_vulkan_index([(i, n) for i, n, _ in devices], gpu_name=gpu.name)
        if index is None and len(devices) > 1:
            # Several Intel devices and the name fits none or several: the
            # default would spread the model over every GPU, NVIDIA included.
            index = pick_intel_by_memory(devices, gpu.vram_mb)
            if index is not None:
                log.info("Vulkan: %s matched no single device by name; using Vulkan%d by memory size", gpu.name or gpu.pci_slot, index)
        if index is not None:
            return index
        if len(devices) > 1:
            log.warning(
                "Vulkan: could not identify which of %d devices is %s (%s). "
                "Not passing --device; llama.cpp will pick its "
                "own default, which may be a different vendor's GPU. Set "
                "vulkan_index for this GPU in the config to be certain. "
                "Devices: %s",
                len(devices),
                gpu.name or "the configured GPU",
                gpu.pci_slot,
                ", ".join(f"{i}={n}" for i, n, _ in devices),
            )
            return None
        if len(devices) == 1:
            return devices[0][0]

    # No binary to ask, so no way to map. Only safe when there is nothing to
    # confuse: a single-vendor box makes index 0 the right answer anyway.
    return None


def _sycl_index_for(gpu: GPUConfig, llama_server: str | Path, probe_env: dict[str, str]) -> int:
    """Level Zero index of *gpu*, matched by name; its sycl_index when unsure.

    The N of ``SYCLN`` in ``--list-devices`` is not the N of level_zero:N
    (llama.cpp lists its default device first), so each level_zero:N is
    listed on its own and the GPU's name is matched against those.
    """
    devices = _devices_cached(str(llama_server), "SYCL", tuple(sorted(probe_env.items())))
    by_selector = [(0, devices[0][1])] if len(devices) == 1 else []
    for n in range(len(devices) if len(devices) > 1 else 0):
        selected = {**probe_env, "ONEAPI_DEVICE_SELECTOR": f"level_zero:{n}"}
        listed = _devices_cached(str(llama_server), "SYCL", tuple(sorted(selected.items())))
        if len(listed) != 1:
            return gpu.sycl_index
        by_selector.append((n, listed[0][1]))
    index = resolve_vulkan_index(by_selector, gpu_name=gpu.name)
    if index is None:
        return gpu.sycl_index
    if index != gpu.sycl_index:
        log.info("SYCL: %s is level_zero:%d, not sycl_index %d", gpu.name or gpu.pci_slot, index, gpu.sycl_index)
    return index


def vulkan_device_arg(
    gpus: list[GPUConfig], llama_server: str | Path | None, probe_env: dict[str, str] | None = None
) -> str | None:
    """``--device`` value pinning a Vulkan model to its GPU(s), primary first.

    Uses ``VulkanN`` names, which share ``--list-devices`` numbering. The older
    GGML_VK_VISIBLE_DEVICES indexes the raw Vulkan list instead (before CPU
    and unsupported devices are dropped), so the same N could name another GPU.

    This must NOT be sycl_index. SYCL enumerates Intel devices only, so
    sycl_index 0 is the first Arc card; Vulkan enumerates every vendor, so on
    a box with a discrete NVIDIA/AMD card the Arc can be Vulkan1 while
    sycl_index is still 0.
    """
    indices = [_vulkan_index_for(g, llama_server, probe_env) for g in gpus]
    if all(i is not None for i in indices) and len(set(indices)) == len(indices):
        return ",".join(f"Vulkan{i}" for i in indices)
    if len(gpus) > 1:
        log.warning(
            "Vulkan: could not map every split GPU to its own device; set "
            "vulkan_index for each GPU. Not restricting devices."
        )
    return None


def resolve_split_gpus(cfg: Config, model: ModelConfig) -> list[GPUConfig] | None:
    """GPUs a tensor-split model spans, primary first, or None.

    ``recipe.split_gpus`` names the PCI slots; ``recipe.tensor_split`` gives
    one proportion per slot. Both must agree, every slot must be a known,
    enabled GPU on the primary's backend, and the model's own GPU must be
    listed. Anything else falls back to a single GPU with a warning.
    """
    recipe = model.recipe or {}
    ratios = recipe.get("tensor_split")
    slots = recipe.get("split_gpus")
    if not ratios or not slots:
        return None
    primary = cfg.find_gpu(model.gpu_pci_slot)
    problem = None
    gpus: list[GPUConfig] = []
    if primary is None or model.gpu_pci_slot not in slots:
        problem = "split_gpus must include the model's own GPU"
    elif len(slots) != len(ratios):
        problem = f"{len(slots)} split_gpus but {len(ratios)} tensor_split values"
    else:
        ordered = [model.gpu_pci_slot] + [s for s in slots if s != model.gpu_pci_slot]
        for slot in ordered:
            g = cfg.find_gpu(slot)
            if g is None or not g.enabled:
                problem = f"GPU {slot} is unknown or disabled"
                break
            if g.backend != primary.backend:
                problem = f"GPU {slot} uses {g.backend}, not {primary.backend}"
                break
            gpus.append(g)
    if problem:
        log.warning("[%s] tensor split disabled: %s", model.name, problem)
        return None
    return gpus


def build_env(
    profile: ArchProfile,
    gpu: GPUConfig,
    llama_server: str | Path | None = None,
    oneapi_setvars: str | None = None,
    extra_gpus: list[GPUConfig] | None = None,
    overrides: dict[str, str] | None = None,
    force_setvars: bool = False,
) -> dict[str, str]:
    """Compose the environment for llama-server based on backend and arch.

    ``extra_gpus`` widens device visibility for a tensor-split model; the
    primary ``gpu`` always comes first so llama.cpp's main device is it.
    ``force_setvars`` sources *oneapi_setvars* even over an already loaded
    oneAPI, so its libraries come first for a runtime built against it.
    """
    backend = Backend(gpu.backend) if gpu.backend else Backend.SYCL
    env = os.environ.copy()

    if backend == Backend.VULKAN:
        # Vulkan path: keep the environment clean of SYCL/oneAPI selectors.
        for k in _SYCL_ONLY_ENVS:
            env.pop(k, None)
        # On Windows, the Intel driver evicts idle Vulkan models to host RAM
        # after ~1-3 minutes without a display; keepalive is in seconds.
        if _IS_WINDOWS:
            env.setdefault("GGML_VK_KEEPALIVE", "30")
        # The device itself is picked with --device in build_plan.
        return env

    # SYCL path: apply arch-specific env, stripping known-bad inherited vars.
    for k in profile.sycl_env_remove:
        env.pop(k, None)
    env.update(profile.sycl_env)
    env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:" + ",".join(
        str(g.sycl_index) for g in [gpu, *(extra_gpus or [])]
    )
    # llama.cpp's Battlemage VRAM check reads 0 MiB free on Windows and refuses
    # every model buffer. A value the user sets still wins.
    if _IS_WINDOWS:
        env.setdefault("GGML_SYCL_BMG_VRAM_CHECK", "0")

    # If the current environment is missing the oneAPI runtime libraries, try to
    # source a setvars.sh automatically. This helps tarball/custom-prefix installs
    # that the system loader doesn't know about.
    setvars: Path | None = None
    if oneapi_setvars:
        candidate = Path(oneapi_setvars).expanduser()
        if candidate.exists():
            setvars = candidate
        elif force_setvars:
            log.warning("model oneAPI setvars %s not found; using the default oneAPI", candidate)
    force = force_setvars and setvars is not None
    if force or oneapi_runtime_env_needed():
        if setvars is None:
            setvars = oneapi_setvars_path()
        if setvars is not None:
            log.info("sourcing oneAPI %s%s", setvars, " for this model's runtime" if force else "")
            sourced = source_setvars(setvars, force=force)
            # Merge only what the script changed (the dump also holds the inherited
            # environment, which would bring back the vars the profile stripped), and
            # never overwrite the device selector we just set or any user-provided
            # SYCL-only overrides.
            for k, v in sourced.items():
                if _IS_WINDOWS:
                    k = k.upper()  # cmd's `set` prints Path; os.environ copies hold PATH
                if k == "ONEAPI_DEVICE_SELECTOR" or os.environ.get(k) == v:
                    continue
                if k in _SYCL_ONLY_ENVS and k in env:
                    continue
                env[k] = v
        else:
            log.warning(
                "SYCL environment missing oneAPI runtime libs and no setvars.sh "
                "found. If llama-server fails to start, source your oneAPI "
                "setvars.sh before running arc-llama."
            )
    # sycl_index is a guess from PCI order; ask the runtime which Level Zero
    # device carries this GPU's name. A selector the model sets itself wins.
    if llama_server and "ONEAPI_DEVICE_SELECTOR" not in (overrides or {}):
        probe = {k: v for k, v in {**env, **(overrides or {})}.items() if k != "ONEAPI_DEVICE_SELECTOR"}
        indices = [_sycl_index_for(g, llama_server, probe) for g in [gpu, *(extra_gpus or [])]]
        if len(set(indices)) == len(indices):
            env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:" + ",".join(str(i) for i in indices)
    return env


@lru_cache(maxsize=32)
def _backends_cached(binary: str, mtime: float) -> frozenset[Backend]:
    return frozenset(detect_backends(binary))


def model_backend(cfg: Config, model: ModelConfig, gpu: GPUConfig) -> Backend:
    """The GPU's backend, unless this model's own runtime carries only the other one."""
    backend = Backend(gpu.backend) if gpu.backend else Backend.SYCL
    if model.llama_server:
        binary = cfg.model_llama_server(model)
        try:
            found = _backends_cached(binary, Path(binary).stat().st_mtime)
        except OSError:
            return backend
        if found and backend not in found:
            return Backend.SYCL if Backend.SYCL in found else Backend.VULKAN
    return backend


def build_model_env(cfg: Config, model: ModelConfig, gpu: GPUConfig) -> dict[str, str]:
    """Automatic GPU/oneAPI defaults followed by explicit model-only overrides."""
    split_gpus = resolve_split_gpus(cfg, model)
    backend = model_backend(cfg, model, gpu)
    if backend.value != gpu.backend:
        gpu = replace(gpu, backend=backend.value)
    env = build_env(
        profile_for(Arch(gpu.arch) if gpu.arch else Arch.UNKNOWN), gpu,
        llama_server=cfg.model_llama_server(model),
        oneapi_setvars=model.oneapi_setvars or getattr(cfg.paths, "oneapi_setvars", None),
        force_setvars=bool(model.oneapi_setvars),
        extra_gpus=split_gpus[1:] if split_gpus else None,
        **({"overrides": model.env} if model.env else {}),
    )
    # an Arc Llama Runtime ships tuned per-architecture settings; the model's own env still wins
    from arc_llama.optimized_runtime import model_runtime_defaults

    env.update(model_runtime_defaults(cfg.model_llama_server(model), model.path))
    env.update(model.env)
    return env


def probe_model_caps(
    cfg: Config, model: ModelConfig, *, env: dict[str, str] | None = None
) -> ServerCaps:
    """Use the same executable and custom environment as this model's launch."""
    from arc_llama import server_caps
    from arc_llama.engines import engine_capabilities

    engine_caps = engine_capabilities(model)
    if not engine_caps.supports_llama_settings:
        return server_caps.ServerCaps(
            supports_flash_attn=False,
            flash_attn_takes_value=False,
            probed=False,
            probe_error=engine_caps.no_tuning_reason,
        )

    probe = (
        probe_server_caps
        if probe_server_caps is not _DEFAULT_PROBE_SERVER_CAPS
        else server_caps.probe_server_caps
    )
    binary = cfg.model_llama_server(model)
    setvars = model.oneapi_setvars or getattr(cfg.paths, "oneapi_setvars", None)
    if model.env or model.oneapi_setvars:
        if env is None:
            gpu = cfg.find_gpu(model.gpu_pci_slot)
            env = build_model_env(cfg, model, gpu) if gpu else {**os.environ, **model.env}
        return probe(binary, env=env, oneapi_setvars=setvars)
    return probe(binary, env=None, oneapi_setvars=setvars)


def build_plan(
    cfg: Config, model: ModelConfig, gpu: GPUConfig, host: str = "127.0.0.1"
) -> LaunchPlan:
    if model.engine == "bline":
        return build_bline_launch_plan(cfg, model, gpu, host=host)
    arch = Arch(gpu.arch) if gpu.arch else Arch.UNKNOWN
    backend = model_backend(cfg, model, gpu)
    split_gpus = resolve_split_gpus(cfg, model)
    binary = cfg.model_llama_server(model)
    env = build_model_env(cfg, model, gpu)
    recipe = model.launch_recipe()
    if recipe.tensor_split and split_gpus is None:
        recipe.tensor_split = None

    # --- MTP head detection & safety wiring ---
    mtp_present = has_mtp_heads(model.path)

    # 1. We no longer force -ub 8 for MTP models. Empirically it destroys
    #    prompt-eval throughput (~9.5x slower) and upstream's auto-fit handles
    #    memory sizing better than a blanket micro-ubatch.

    # 2. Validate the draft-mtp wiring. A model may carry MTP heads either
    #    embedded in its own GGUF, or in a sidecar draft (--spec-draft-model).
    #    Warn only when neither source actually provides them.
    if "draft-mtp" in (recipe.spec_type or "").split(","):
        if recipe.spec_draft_model:
            draft_path = Path(recipe.spec_draft_model)
            if not draft_path.exists():
                log.warning(
                    "[%s] spec_draft_model %s does not exist; speculative decoding will fail.",
                    model.name,
                    draft_path,
                )
            elif not has_mtp_heads(draft_path):
                log.warning(
                    "[%s] spec_draft_model %s has no MTP heads; draft-mtp will "
                    "likely degenerate or crash.",
                    model.name,
                    draft_path,
                )
        elif not mtp_present:
            log.warning(
                "[%s] recipe.spec_type='draft-mtp' but neither the GGUF nor a "
                "spec_draft_model provides MTP heads. Speculative decoding will "
                "likely degenerate or crash.",
                model.name,
            )

    trained_ctx = trained_context_length(model.path)
    if trained_ctx is not None:
        ceiling = trained_ctx
        if recipe.rope_scaling == "yarn" and recipe.rope_scale is not None and recipe.rope_scale > 1:
            ceiling = int(trained_ctx * recipe.rope_scale)
        slot_ctx = recipe.ctx // max(1, recipe.parallel)  # llama.cpp checks each slot's share
        if slot_ctx > ceiling:
            log.warning(
                '[%s] ctx %d is above the model\'s trained context %d; llama.cpp will serve %d. '
                'Set rope_scaling = "yarn" and rope_scale in the recipe to go past it.',
                model.name, slot_ctx, ceiling, ceiling,
            )

    # 3. Launch policy: only verified adjustments (e.g. Vulkan q8 needs
    #    --flash-attn). Do not strip draft-mtp or auto-switch backends based
    #    on unbenchmarked arch heuristics.
    recipe = apply_launch_policy(
        recipe,
        arch=arch,
        backend=backend,
        model_path=model.path,
        model_name=model.name,
    )

    caps = probe_model_caps(cfg, model, env=env)
    if recipe.spec_draft_p_min is not None and caps.probed and not caps.supports_draft_confidence:
        log.warning("[%s] runtime has no confidence flag; omitting typed confidence", model.name)
        recipe.spec_draft_p_min = None
    if recipe.flash_attn is not None and not caps.supports_flash_attn:
        log.info(
            "[%s] recipe requests flash_attn=%s but %s has no --flash-attn; omitting",
            model.name,
            recipe.flash_attn,
            binary,
        )
        recipe.flash_attn = None

    # Generic draft models are stored by registry name, never by an opaque
    # path. Resolve only at launch so renames/path moves have one authority.
    draft_name = (model.recipe or {}).get("spec_draft_name")
    if draft_name:
        recipe.spec_draft_model = cfg.with_spec_draft(model).recipe["spec_draft_model"]
        if recipe.spec_draft_model is None:
            log.warning(
                "[%s] registered speculative draft %r is unavailable; disabling speculation",
                model.name,
                draft_name,
            )
            recipe.spec_type = None
        else:
            recipe.spec_type = recipe.spec_type or "draft-simple"

    if recipe.spec_type and not caps.supports_speculative:
        log.warning(
            "[%s] %s has no --spec-type; starting target-only", model.name, binary
        )
        recipe.spec_type = None
        recipe.spec_draft_model = None
    elif recipe.spec_type is not None and "ngram-" in recipe.spec_type and not caps.supports_ngram:
        # Keep draft-mtp from a "draft-mtp,ngram-mod" list; drop the n-gram part.
        kept = ",".join(t for t in recipe.spec_type.split(",") if not t.startswith("ngram-"))
        log.warning(
            "[%s] %s has no n-gram speculation; starting %s",
            model.name,
            binary,
            kept or "target-only",
        )
        recipe.spec_type = kept or None
    if recipe.spec_draft_model and not caps.supports_draft_model:
        log.warning(
            "[%s] %s has no --spec-draft-model; starting target-only",
            model.name,
            binary,
        )
        recipe.spec_type = None
        recipe.spec_draft_model = None

    if recipe.mmproj and not caps.supports_mmproj:
        log.warning(
            "[%s] %s has no --mmproj; starting text-only (image input disabled)",
            model.name,
            binary,
        )
        recipe.mmproj = None
    if recipe.reranking and not caps.supports_reranking:
        log.warning(
            "[%s] %s has no --reranking; rerank disabled", model.name, binary
        )
        recipe.reranking = False
    if recipe.tensor_split and not caps.supports_tensor_split:
        log.warning(
            "[%s] %s has no --tensor-split; using a single GPU", model.name, binary
        )
        recipe.tensor_split = None
    if any(a == "--reasoning-budget" or a.startswith("--reasoning-budget=") for a in recipe.extra_flags):
        recipe.reasoning_budget = None
    elif recipe.reasoning_budget is not None:
        if not caps.supports_reasoning_budget:
            log.warning("[%s] %s has no --reasoning-budget; ignoring the thinking budget", model.name, binary)
            recipe.reasoning_budget = None
        elif recipe.reasoning_budget > 0 and not caps.supports_positive_reasoning_budget:
            log.warning("[%s] %s only accepts reasoning budget -1 or 0; using -1 instead of %d", model.name, binary, recipe.reasoning_budget)
            recipe.reasoning_budget = -1
    if any(a in ("--reasoning", "-rea") for a in recipe.extra_flags) and not caps.supports_reasoning_off:
        log.warning("[%s] %s has no --reasoning; thinking stays on", model.name, binary)
        cleaned: list[str] = []
        skip_next = False
        for flag in recipe.extra_flags:
            if skip_next:
                skip_next = False
                continue
            if flag in ("--reasoning", "-rea"):
                skip_next = True
                continue
            cleaned.append(flag)
        recipe.extra_flags = cleaned

    argv: list[str] = [
        binary,
        "-m",
        model.path,
        "--host",
        host,
        "--port",
        str(model.port),
    ]
    argv.extend(
        recipe.to_argv(
            fa_takes_value=caps.flash_attn_takes_value,
            load_mode_flag=caps.supports_load_mode,
        )
    )
    # A --device in the model's own flags wins over the automatic pick.
    if backend == Backend.VULKAN and not any(a in ("--device", "-dev") or a.startswith("--device=") for a in argv):
        device = vulkan_device_arg([gpu, *(split_gpus[1:] if split_gpus else [])], binary, env if model.env else None)
        if device:
            argv += ["--device", device]
    # llama.cpp prints the device, offload and buffer lines the startup check
    # reads only at trace level (-lv 4); a verbosity in the model's flags wins.
    if caps.supports_verbosity and not any(
        a in ("-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-verbose")
        or a.startswith(("--verbosity=", "--log-verbosity="))
        for a in argv
    ):
        argv += ["-lv", "4"]
    # By default llama-server answers any website open in a browser on this machine.
    # Apps talk to Arc Llama's own port, so only the engine's own page may use this one.
    if caps.supports_cors_origins and "LLAMA_ARG_CORS_ORIGINS" not in env and not any(
        a.split("=", 1)[0] == "--cors-origins" for a in argv
    ):
        argv += ["--cors-origins", "localhost"]
    # llama-server keeps up to 8 GiB of prompt cache and 32 context checkpoints
    # per slot in host RAM, so RAM grows over a long session. Cap both (the cache
    # to a quarter of RAM) unless the model's flags set them.
    for supported, names, env_key, value in (
        (caps.supports_cache_ram, ("-cram", "--cache-ram"), "LLAMA_ARG_CACHE_RAM", default_cache_ram_mib()),
        (
            caps.supports_ctx_checkpoints,
            ("-ctxcp", "--ctx-checkpoints", "--swa-checkpoints"),
            "LLAMA_ARG_CTX_CHECKPOINTS",
            DEFAULT_CTX_CHECKPOINTS,
        ),
    ):
        if supported and env_key not in env and not any(a.split("=", 1)[0] in names for a in argv):
            argv += [names[1], str(value)]
    backend_url = f"http://{host}:{model.port}"
    return LaunchPlan(
        argv=argv,
        env=env,
        backend_url=backend_url,
        health_url=f"{backend_url}/health",
        gpu_pci_slot=gpu.pci_slot,
        gpu_name=gpu.name,
        resident_lock_path=(
            Path(getattr(cfg.paths, "state_dir", default_state_dir())) / "llama-server.lock"
            if cfg.server.single_resident
            else None
        ),
    )


STOP_GRACE_DEFAULT_SECONDS = 60.0


def default_stop_grace() -> float:
    """Seconds a llama-server gets to exit after SIGTERM before SIGKILL.

    A healthy server exits on SIGTERM in well under a second, so this only matters when it is
    stuck, typically still releasing GPU memory. On Intel Arc a SIGKILL in that state can wedge the
    GPU until a reboot, so the default is generous. ARC_LLAMA_STOP_GRACE overrides it."""
    raw = os.environ.get("ARC_LLAMA_STOP_GRACE", "").strip()
    if not raw:
        return STOP_GRACE_DEFAULT_SECONDS
    try:
        return max(float(raw), 0.0)
    except ValueError:
        return STOP_GRACE_DEFAULT_SECONDS


def _load_msvcrt() -> Any:
    try:
        import msvcrt

        return msvcrt
    except ImportError:
        return None


def _acquire_resident_lock(lock_path: Path) -> Any:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = open(lock_path, "a+b")
    msvcrt_mod = _load_msvcrt() if _IS_WINDOWS else None
    try:
        if msvcrt_mod is not None:
            if lock_file.tell() == 0:
                lock_file.write(b"0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt_mod.locking(lock_file.fileno(), msvcrt_mod.LK_NBLCK, 1)
        elif fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_file.close()
        raise OSError(
            errno.EBUSY,
            "another arc-llama process already owns the single-resident "
            f"llama-server lock ({lock_path})",
        ) from exc
    return lock_file


def _release_lock_file(lock_file: Any) -> None:
    msvcrt_mod = _load_msvcrt() if _IS_WINDOWS else None
    try:
        if msvcrt_mod is not None:
            with contextlib.suppress(OSError):
                lock_file.seek(0)
                msvcrt_mod.locking(lock_file.fileno(), msvcrt_mod.LK_UNLCK, 1)
        elif fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        lock_file.close()


class LlamaServer:
    """One llama-server subprocess. Lifecycle: start → wait_ready → stop."""

    def __init__(self, plan: LaunchPlan, name: str = "llama-server"):
        self.plan = plan
        self.name = name
        self.process: subprocess.Popen[bytes] | None = None
        self.started_at: float | None = None
        # Cached health state: True only after wait_ready() has seen a healthy
        # /health response. is_running means "subprocess alive"; a cold start
        # leaves the port unbound for tens of seconds, so callers that forward
        # traffic must check this, not is_running. Cleared on start and stop.
        self.ready: bool = False
        self.startup_device_warning: str | None = None
        self.suspect_reason: str | None = None
        self.first_load_after_runtime_change: bool = False
        self.runtime_caps: dict[str, bool] | None = None
        self.engine_build: str | None = None
        self.bline_modalities: list[str] | None = None
        self._log_file: Any = None  # file handle opened in start(), closed in stop()
        self._log_path: Path | None = None
        self._log_offset = 0  # where this run's output starts in the appended log
        self._log_lock = threading.Lock()
        self._job_handle: int | None = None
        self._resident_lock: Any = None
        self._stop_lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, log_dir: Path | None = None) -> None:
        if self.is_running:
            log.debug("[%s] already running, pid=%s", self.name, self.process.pid)  # type: ignore[union-attr]
            return
        if self.process is not None:
            # Reap/close retained resources after an earlier stop timed out
            # and the child subsequently exited.
            self._finish_stop()
        self.ready = False
        self.startup_device_warning = None
        self.suspect_reason = None
        self.first_load_after_runtime_change = False
        self.runtime_caps = None
        self.engine_build = None
        self.bline_modalities = None
        stdout = subprocess.DEVNULL
        stderr = subprocess.DEVNULL
        self._log_path = None
        log_file: Any = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{self.name}.log"
            _rotate_log(log_path)
            self._log_path = log_path
            self._log_offset = log_path.stat().st_size if log_path.exists() else 0
            log_file = open(log_path, "ab")
            stdout = log_file
            stderr = subprocess.STDOUT
        if self.plan.resident_lock_path is not None and (_IS_WINDOWS or fcntl is not None):
            lock_path = self.plan.resident_lock_path
            try:
                self._resident_lock = _acquire_resident_lock(lock_path)
            except OSError:
                if log_file is not None:
                    log_file.close()
                raise
        log.info("[%s] starting: %s", self.name, " ".join(self.plan.argv))
        popen_kwargs: dict[str, Any] = {}
        if _IS_WINDOWS:
            # Its own hidden console: no window to close by mistake, and stop
            # can send Ctrl+C to just this child (see _send_ctrl_c). No new
            # process group, because that turns Ctrl+C off in the child.
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            _allow_ctrl_c_in_children()
        else:
            popen_kwargs["preexec_fn"] = _preexec_isolate_and_pdeathsig
        try:
            # Check again after eviction and lock acquisition, immediately
            # before spawn. Legacy services may not participate in the lock.
            if self.plan.gpu_pci_slot is not None:
                check_gpu_ownership(self.plan.gpu_pci_slot)
            if self.plan.key_file is not None:
                write_key_file(self.plan.key_file, self.plan.auth_token or "")
            self.process = subprocess.Popen(
                self.plan.argv,
                env=self.plan.env,
                stdout=stdout,
                stderr=stderr,
                **popen_kwargs,
            )
        except Exception:
            if log_file is not None:
                try:
                    log_file.close()
                except Exception:
                    pass
            self._log_path = None
            self._remove_key_file()
            self._release_resident_lock()
            raise
        if _IS_WINDOWS and self.process is not None:
            self._job_handle = _attach_kill_on_close_job(self.process)
        with self._log_lock:
            self._log_file = log_file
        self.started_at = time.time()

    def clear_leftover(self) -> None:
        """Stop a container that an earlier Arc Llama left running. Slow, so call it in a thread."""
        if not self.plan.container or self.is_running:
            return
        lock_path = self.plan.resident_lock_path
        assert lock_path is not None and (_IS_WINDOWS or fcntl is not None)
        try:
            lock_file = _acquire_resident_lock(lock_path)
        except OSError:
            return  # another Arc Llama is running a model, maybe this one
        try:
            self._stop_our_container(default_stop_grace())
        finally:
            _release_lock_file(lock_file)

    def _stop_our_container(self, grace: float) -> bool:
        return stop_container(self.plan.container, urlsplit(self.plan.backend_url).port or 0, grace)

    def _remove_key_file(self) -> None:
        if self.plan.key_file is not None:
            with contextlib.suppress(OSError):
                self.plan.key_file.unlink(missing_ok=True)

    def _release_resident_lock(self) -> None:
        lock_file = self._resident_lock
        self._resident_lock = None
        if lock_file is not None:
            _release_lock_file(lock_file)

    async def wait_ready(self, timeout: float = DEFAULT_HEALTH_TIMEOUT) -> bool:
        pressure_seen = asyncio.Event()
        health = asyncio.create_task(self._wait_ready_health(timeout))
        memory = asyncio.create_task(self._guard_host_memory(pressure_seen))
        try:
            try:
                done, _pending = await asyncio.wait(
                    {health, memory}, return_when=asyncio.FIRST_COMPLETED
                )
                if memory in done or pressure_seen.is_set():
                    # Pressure takes precedence even if health becomes ready
                    # while the shutdown worker is still finishing.
                    await asyncio.shield(memory)
                return await health
            finally:
                if not health.done():
                    health.cancel()
                if not pressure_seen.is_set() and not memory.done():
                    memory.cancel()
                try:
                    await _await_cleanup(asyncio.gather(health, memory, return_exceptions=True))
                finally:
                    if pressure_seen.is_set():
                        self.ready = False
        except asyncio.CancelledError:
            # This owner must clean up even if cancellation happens before
            # the health task gets its first turn on the event loop.
            health.cancel()
            if not pressure_seen.is_set():
                log.info("[%s] wait_ready cancelled; stopping subprocess", self.name)
                try:
                    await _await_cleanup(asyncio.create_task(self.astop()))
                except asyncio.CancelledError:
                    self.stop()
                except Exception:
                    log.exception("[%s] failed to stop subprocess during cancellation", self.name)
            raise

    def _check_host_memory_pressure(self) -> dict[str, int] | None:
        reserve_mb = getattr(self.plan, "host_ram_reserve_mb", None)
        if reserve_mb is None:
            return host_memory_pressure()
        try:
            return host_memory_pressure(
                max_reserve_mb=reserve_mb,
                reserve_fraction=(1, 1),
            )
        except TypeError:
            return host_memory_pressure()

    async def _guard_host_memory(self, pressure_seen: asyncio.Event) -> None:
        while True:
            pressure = self._check_host_memory_pressure()
            if pressure is not None:
                pressure_seen.set()
                self.ready = False
                details: dict[str, Any] = {"model": self.name, **pressure}
                try:
                    # Escalate promptly; ordinary three-second draining is
                    # inappropriate when a load is exhausting host RAM.
                    await self.astop(drain_seconds=0.25)
                except StartupFailureError as exc:
                    details["shutdown_error"] = exc.to_dict(include_details=True)
                raise StartupFailureError(
                    "out_of_memory",
                    f"Loading {self.name!r} was stopped to protect available host RAM.",
                    "Inspect the runtime log and GPU allocation plan before retrying. "
                    "A process that has not exited still retains ownership.",
                    details=details,
                )
            await asyncio.sleep(0.25)

    def _busy_gpu_failure(self, log_text: str | None = None) -> StartupFailureError | None:
        if not (self.plan.container or self.plan.accept_empty_health):
            return None
        busy_line = bline_card_busy_line(self.run_log() if log_text is None else log_text)
        if busy_line is None:
            return None
        ignored: set[int] = set()
        if self.plan.gpu_pci_slot:
            port = urlsplit(self.plan.backend_url).port
            if port:
                ignored = container_engine_pids({port})
        if self.process is not None and self.process.pid is not None:
            ignored.add(self.process.pid)
        return describe_busy_gpu_failure(
            self.plan.gpu_pci_slot or "",
            ignored_pids=ignored,
            log_line=busy_line,
        )

    def _device_lost_failure(self, log_text: str | None = None) -> StartupFailureError | None:
        if not (self.plan.container or self.plan.accept_empty_health):
            return None
        lost_line = bline_device_lost_line(self.run_log() if log_text is None else log_text)
        if lost_line is None:
            return None
        return describe_bline_device_lost_failure(self.name, log_line=lost_line)

    async def _wait_ready_health(self, timeout: float) -> bool:
        deadline = time.time() + timeout
        last_progress = time.time()
        progress_interval = 15.0  # log every 15 s so the terminal isn't silent
        hinted = False
        health_headers = (
            {"Authorization": f"Bearer {self.plan.auth_token}"}
            if self.plan.auth_token
            else None
        )
        from arc_llama.http_client import async_http_client

        # The engine is on this computer, so a proxy setting must not send its key elsewhere.
        async with async_http_client(timeout=2.0) as client:
            while time.time() < deadline:
                if not self.is_running:
                    busy_exc = await asyncio.to_thread(self._busy_gpu_failure)
                    if busy_exc is not None:
                        with contextlib.suppress(Exception):
                            await self.astop(drain_seconds=1.0)
                        raise busy_exc
                    device_lost_exc = await asyncio.to_thread(self._device_lost_failure)
                    if device_lost_exc is not None:
                        with contextlib.suppress(Exception):
                            await self.astop(drain_seconds=1.0)
                        raise device_lost_exc
                    log.warning("[%s] process exited before becoming healthy", self.name)
                    return False
                try:
                    r = (
                        await client.get(self.plan.health_url, headers=health_headers)
                        if health_headers
                        else await client.get(self.plan.health_url)
                    )
                    if is_health_response_ok(
                        r, accept_empty_health=self.plan.accept_empty_health
                    ):
                        elapsed = time.time() - self.started_at if self.started_at else 0
                        log.info("[%s] ready after %.1fs", self.name, elapsed)
                        self.ready = True
                        await asyncio.to_thread(self._check_startup_device)
                        return True
                except Exception:
                    pass
                if self.plan.container or self.plan.accept_empty_health:
                    busy_exc = await asyncio.to_thread(self._busy_gpu_failure)
                    if busy_exc is not None:
                        log.warning("[%s] %s", self.name, busy_exc.message)
                        with contextlib.suppress(Exception):
                            await self.astop(drain_seconds=1.0)
                        raise busy_exc
                    device_lost_exc = await asyncio.to_thread(self._device_lost_failure)
                    if device_lost_exc is not None:
                        log.warning("[%s] %s", self.name, device_lost_exc.message)
                        with contextlib.suppress(Exception):
                            await self.astop(drain_seconds=1.0)
                        raise device_lost_exc
                now = time.time()
                if now - last_progress >= progress_interval:
                    remaining = max(0, deadline - now)
                    log.info(
                        "[%s] still loading... %.0fs elapsed, %.0fs budget remaining",
                        self.name,
                        timeout - remaining,
                        remaining,
                    )
                    if not hinted and timeout - remaining >= COMPILE_HINT_AFTER:
                        log.info("[%s] %s", self.name, FIRST_LOAD_COMPILE_HINT)
                        hinted = True
                    last_progress = now
                await asyncio.sleep(HEALTH_POLL_INTERVAL)
        log.warning("[%s] health-check timed out after %.0fs", self.name, timeout)
        return False

    def _check_startup_device(self) -> None:
        """Log the device this run loaded on; warn on a CPU or wrong-GPU load. Never fails a load."""
        self.startup_device_warning = None
        if self._log_path is None:
            return
        try:
            lock = getattr(self, "_log_lock", None)
            with lock if lock is not None else contextlib.nullcontext():
                log_path = self._log_path
                offset = self._log_offset
            if log_path is None:
                return
            with open(log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(0 if offset > size else offset)
                text = fh.read().decode("utf-8", errors="replace")
            summary = startup_device_summary(text)
            if _requests_cpu_only(self.plan.argv):
                warning = None
            else:
                model_arg = None if self.plan.container else _extract_model_arg(self.plan.argv)
                embd_bytes = 0
                gemma4_sycl_hint = False
                if model_arg:
                    from arc_llama.gguf_meta import (
                        input_embedding_bytes,
                        is_moe,
                        read_gguf_meta,
                    )

                    model_path = Path(model_arg)
                    embd_bytes = input_embedding_bytes(model_path)
                    used_sycl = any(
                        "SYCL" in b for b in _MODEL_BUFFER_RE.findall(text)
                    )
                    if used_sycl:
                        meta = read_gguf_meta(model_path)
                        if str(meta.get("architecture", "")).lower() == "gemma4" and is_moe(model_path):
                            build_tag = _log_build_number(text)
                            if build_tag is None and self.plan.argv:
                                from arc_llama.benchmark import llama_cpp_build

                                build_tag = llama_cpp_build(self.plan.argv[0])
                            gemma4_sycl_hint = gemma4_moe_sycl_affected(build_tag, "sycl")
                warning = startup_device_warning(
                    text,
                    self.plan.gpu_name or "",
                    input_embd_bytes=embd_bytes,
                    explicit_cpu_split=_requests_partial_cpu_offload(self.plan.argv),
                    gemma4_moe_sycl_hint=gemma4_sycl_hint,
                )
        except Exception:
            log.debug("[%s] could not read the startup log", self.name, exc_info=True)
            return
        if summary:
            log.info("Loaded %s%s", self.name, summary)
        if warning:
            self.startup_device_warning = warning
            log.warning("[%s] %s. It will be slow; see %s", self.name, warning, self._log_path)

    def rotate_log_if_needed(self) -> bool:
        """Copy-truncate the active log in place once it reaches ``_MAX_LOG_BYTES``.

        Uses the already-open append handle so Windows doesn't restore the old
        file size and POSIX writers keep appending from offset 0 without a
        zero-byte hole.
        """
        lock = getattr(self, "_log_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            log_file = self._log_file
            log_path = self._log_path
            if log_file is None or getattr(log_file, "closed", False) or log_path is None:
                return False
            try:
                size = log_path.stat().st_size
            except OSError:
                return False
            if size < _MAX_LOG_BYTES:
                return False
            if _LOG_BACKUPS > 0:
                tmp_path = log_path.parent / f"{log_path.name}.1.tmp"
                dest_path = log_path.parent / f"{log_path.name}.1"
                try:
                    remaining = size
                    with open(log_path, "rb") as src, open(tmp_path, "wb") as dst:
                        while remaining > 0:
                            chunk = src.read(min(_TAIL_CHUNK_BYTES, remaining))
                            if not chunk:
                                break
                            dst.write(chunk)
                            remaining -= len(chunk)
                    # Shift old backups only after the new copy succeeds so a full disk
                    # never deletes historic logs on repeated 15s rotation attempts.
                    _shift_log_backups(log_path)
                    tmp_path.replace(dest_path)
                except OSError:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    log.warning(
                        "[%s] failed to copy log backup before rotation", self.name, exc_info=True
                    )
                    return False
            try:
                log_file.seek(0)
                log_file.truncate(0)
                log_file.seek(0)
                log_file.flush()
            except (OSError, ValueError):
                log.warning("[%s] failed to truncate active log handle", self.name, exc_info=True)
                return False
            self._log_offset = 0
            return True

    def run_log(self) -> str:
        """This run's llama-server output; the log file is appended across runs."""
        lock = getattr(self, "_log_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            log_path = self._log_path
            offset = self._log_offset
        if log_path is None:
            return ""
        try:
            with open(log_path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(0 if offset > size else offset)
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def tail_log(self, lines: int = 50) -> str:
        """Return the last *lines* of the llama-server log, if any."""
        lock = getattr(self, "_log_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            log_path = self._log_path
        if log_path is None:
            return ""
        return "\n".join(read_tail_lines(log_path, lines))

    @property
    def log_path(self) -> Path | None:
        """Path retaining this process's detailed output, when logging is enabled."""
        return self._log_path

    def stop(self, drain_seconds: float | None = None) -> None:
        # Memory-pressure, cancellation and router cleanup can coincide.
        # Only one worker may signal/reap/release this child at a time.
        if drain_seconds is None:
            drain_seconds = default_stop_grace()
        with self._stop_lock:
            self._stop(drain_seconds)

    def _stop(self, drain_seconds: float) -> None:
        self.ready = False
        self.runtime_caps = None
        if not self.is_running:
            # The child may have exited between the health check and cleanup;
            # release our parent-held coordination lock in that case too.
            if self.process is not None and self.plan.container:
                self._stop_container(self.process, drain_seconds)
            self._finish_stop()
            return
        proc = self.process
        assert proc is not None
        log.info("[%s] stopping pid=%s", self.name, proc.pid)
        if self.plan.container:
            self._stop_container(proc, drain_seconds)
            self._finish_stop()
            return
        if _IS_WINDOWS:
            # proc.terminate()/kill() both just call TerminateProcess on Windows
            # and skip llama-server's own shutdown. Ctrl+C runs it; taskkill /T
            # kills the whole subtree, mirroring killpg on the Linux side below.
            grace = min(drain_seconds, WINDOWS_EXIT_WAIT_SECONDS)
            if not _send_ctrl_c(proc.pid):
                grace = 0  # Ctrl+C never arrived, so don't wait for it
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                log.warning("[%s] Ctrl+C timed out, force-killing process tree", self.name)
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=max(drain_seconds, 10.0),
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    if proc.poll() is None:
                        raise self._stop_timeout(proc.pid) from exc

                try:
                    proc.wait(timeout=max(drain_seconds, 5.0))
                except subprocess.TimeoutExpired as exc:
                    raise self._stop_timeout(proc.pid) from exc
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)  # type: ignore[attr-defined]
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=drain_seconds)
            except subprocess.TimeoutExpired:
                log.warning("[%s] SIGTERM timed out, sending SIGKILL", self.name)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)  # type: ignore[attr-defined]
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=max(drain_seconds, 5.0))
                except subprocess.TimeoutExpired as exc:
                    raise self._stop_timeout(proc.pid) from exc
        self._finish_stop()

    def _stop_container(self, proc: subprocess.Popen[bytes], drain_seconds: float) -> None:
        """Stop the container and its `docker run`, or raise if either is still there."""
        # Stopped very early, `docker run` may only make the container after the first look for it.
        for _ in range(3):
            gone = self._stop_our_container(drain_seconds)
            if not gone:
                raise self._stop_timeout(proc.pid)
            try:
                proc.wait(timeout=min(drain_seconds, 5.0))
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            proc.kill()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired as exc:
                raise self._stop_timeout(proc.pid) from exc
            gone = self._stop_our_container(drain_seconds)
        if not gone:
            raise self._stop_timeout(proc.pid)

    def _stop_timeout(self, pid: int) -> StartupFailureError:
        # A killed process can remain blocked in driver reclaim. Keep both
        # its handle and resident lock until poll()/wait() confirms exit.
        return StartupFailureError(
            "gpu_unavailable",
            f"Model {self.name!r} has not exited after forced shutdown (PID {pid}).",
            "Wait for the process to exit before retrying. Its GPU ownership is retained.",
            details={"model": self.name, "pid": pid, "reason": "shutdown_timeout"},
        )

    def _finish_stop(self) -> None:
        self.process = None
        self.started_at = None
        self.startup_device_warning = None
        self.runtime_caps = None
        self.engine_build = None
        self.bline_modalities = None
        lock = getattr(self, "_log_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            log_file = self._log_file
            self._log_file = None
        if log_file is not None:
            try:
                log_file.close()
            except Exception:
                pass
        job = getattr(self, "_job_handle", None)
        if job is not None:
            self._job_handle = None
            _close_job_handle(job)
        self._remove_key_file()
        self._release_resident_lock()

    async def probe_runtime_caps(self, timeout: float = 2.0) -> None:
        """Query llama-server /props for chat_template_caps best-effort after becoming ready."""
        if self.plan.container:
            return
        from arc_llama.http_client import async_http_client

        url = f"{self.plan.backend_url}/props"
        headers = (
            {"Authorization": f"Bearer {self.plan.auth_token}"} if self.plan.auth_token else {}
        )
        proc = self.process
        try:
            async with async_http_client(url, timeout=timeout) as client:
                resp = await client.get(url, headers=headers)
            if resp.status_code != 200:
                return
            data = resp.json()
        except Exception:
            log.debug("[%s] /props capability probe skipped", self.name, exc_info=True)
            return
        raw_caps = data.get("chat_template_caps") if isinstance(data, dict) else None
        if not isinstance(raw_caps, dict):
            return
        parsed: dict[str, bool] = {}
        for dst, keys in (
            ("tools", ("supports_tools", "supports_tool_calls")),
            ("thinking", ("supports_thinking", "supports_reasoning")),
        ):
            for key in keys:
                val = raw_caps.get(key)
                if isinstance(val, bool):
                    parsed[dst] = val
                    break
        if parsed and proc is not None and self.process is proc and self.is_running and self.ready:
            self.runtime_caps = parsed

    async def probe_engine_build(self, timeout: float = 5.0) -> str | None:
        """Query a B-Line backend's /v1/models for its build string and input modalities."""
        from arc_llama.runtime_correctness import fetch_bline_model_info

        proc = self.process
        try:
            info = await asyncio.wait_for(
                fetch_bline_model_info(
                    self.plan.backend_url,
                    self.plan.auth_token,
                    model_name=self.name,
                ),
                timeout,
            )
        except Exception:
            log.debug("[%s] engine build probe skipped", self.name, exc_info=True)
            return None
        if proc is not None and self.process is proc and self.is_running and self.ready:
            build = info.get("build")
            modalities = info.get("input_modalities")
            if isinstance(build, str) and build:
                self.engine_build = build
            self.bline_modalities = modalities if isinstance(modalities, list) else None
            return self.engine_build
        return None

    async def astop(self, drain_seconds: float | None = None) -> None:
        """Async version of stop() for callers running on the event loop.

        stop() performs blocking waits and subprocess calls; running it
        directly from async code stalls the loop while a stuck child drains.
        This wrapper offloads the blocking work to a thread.
        """
        worker = asyncio.create_task(asyncio.to_thread(self.stop, drain_seconds))
        await _await_cleanup(worker)
