"""B-Line engine backend support for Arc Llama.

Provides preflight detection, a VRAM-filtered curated catalog of B-Line model
packs + DBlaze speculative drafters, secret-safe argv redaction, and
`LaunchPlan` construction for both Docker (`ghcr.io/nxtlvlyt/b-line:<tag>`)
and native `bline-server` execution.

Phase 1 targets Linux (Docker default, optional native binary); Windows WSL2
support plugs into the same catalog and container plan in a follow-up PR.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    import grp as _grp
except ImportError:  # pragma: no cover - Windows
    _grp = None  # type: ignore[assignment]

from arc_llama.config import (
    DEFAULT_BLINE_IMAGE,
    Config,
    GPUConfig,
    ModelConfig,
    default_state_dir,
)

if TYPE_CHECKING:
    from arc_llama.launcher import LaunchPlan

DEFAULT_BLINE_STOP_TIMEOUT_SECONDS = 10
BLINE_AUTHOR = "nxtlvltech"
BLINE_UPSTREAM_REPO = "https://github.com/nxtlvlyt/b-line"
BLINE_LICENSE = "Apache-2.0"
BLINE_ATTRIBUTION = (
    "B-Line by nxtlvltech (https://github.com/nxtlvlyt/b-line, Apache-2.0), "
    "built on Niluthon's Xenithium."
)
BLINE_REPO_URL = "https://github.com/nxtlvlyt/b-line.git"
DEFAULT_BLINE_TAG = "latest"
_BLINE_LOW_RAM_BELOW_GIB = 40.0
_BLINE_IMAGE_REPO = "ghcr.io/nxtlvlyt/b-line"
_TAG_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SECRET_ARG_RE = re.compile(r"^(XEN_API_KEY|API_KEY|TOKEN)=.*$", re.IGNORECASE)
_CONTAINER_NAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


class BLineInstallError(RuntimeError):
    """Raised when B-Line installation or preflight validation fails."""


@dataclass(frozen=True)
class BLineInstallResult:
    """Outcome of installing (or dry-run checking) the B-Line runtime."""

    mode: str  # "docker" | "native"
    image: str
    binary: str
    already_installed: bool
    dry_run: bool = False
    detail: str = ""


@dataclass(frozen=True)
class BLineCatalogEntry:
    """Curated B-Line model pack paired with its matching DBlaze drafter."""

    id: str
    display_name: str
    min_vram_mb: int
    recommended_gpu: str
    model_repo: str
    drafter_repo: str
    preset: str = ""
    model_subdir: str = ""
    notes: str = ""


CURATED_BLINE_MODELS: tuple[BLineCatalogEntry, ...] = (
    BLineCatalogEntry(
        id="bline-mini-b580",
        display_name="B-Line Mini (Inkling 2 Mini 26B A3B, compact)",
        min_vram_mb=12288,
        recommended_gpu="Arc B580 / Pro B50 (12-16 GB)",
        model_repo="nxtlvltech/B-Line-Mini-Inkling-2-Mini",
        drafter_repo="nxtlvltech/B-Line-Mini-Inkling-2-Mini",
        preset="bline-mini-b580-iq2s",
        model_subdir="bline-mini-inkling-2-mini",
        notes="Compact pack sized to stay inside 12-16 GB VRAM.",
    ),
    BLineCatalogEntry(
        id="qwen4-35b-a3b-24gb",
        display_name="Qwen4 35B A3B + DBlaze-FT (24 GB preset)",
        min_vram_mb=22528,
        recommended_gpu="Arc Pro B60 (24 GB)",
        model_repo="nxtlvltech/Qwen4-35B-A3B-B-Line-int4",
        drafter_repo="nxtlvltech/DBlaze-FT-Qwen4-35B-A3B",
        preset="qwen4-35b-a3b-24gb",
        model_subdir="qwen4-35b-a3b-w4",
        notes=(
            "131K context, 4 slots, vision off to fit one 24 GB card. "
            "Upstream scripts/install.sh also supports nxtlvltech/Qwen4-35B-A3B-B-Line-DBlaze-V4."
        ),
    ),
    BLineCatalogEntry(
        id="muse-glimmer-1.5-30b",
        display_name="Muse Glimmer 1.5 30B + DBlaze-P8",
        min_vram_mb=28672,
        recommended_gpu="Arc Pro B70 / B65 (32 GB)",
        model_repo="nxtlvltech/Muse-Glimmer-1.5-30B-B-Line",
        drafter_repo="nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8",
        preset="muse-glimmer-32gb",
        model_subdir="muse-glimmer-1.5-30b",
        notes="Full-weight DBlaze-P8 speculative drafter on 32 GB+ cards.",
    ),
    BLineCatalogEntry(
        id="hy4.1-flash-32gb",
        display_name="Hy4.1-Flash + DBlaze-V3",
        min_vram_mb=28672,
        recommended_gpu="Arc Pro B70 / B65 (32 GB)",
        model_repo="nxtlvltech/Tencent-Hy4.1-Flash-B-Line",
        drafter_repo="nxtlvltech/DBlaze-FT-Hy4.1-Flash",
        preset="hy41-flash",
        model_subdir="hy41-flash/INT4-Main",
        notes="High-throughput sparse-indexer model with DBlaze-V3 drafter.",
    ),
)


def recommend_bline_models(vram_mb: int) -> list[BLineCatalogEntry]:
    """Return curated B-Line entries that fit inside ``vram_mb``."""
    return [entry for entry in CURATED_BLINE_MODELS if entry.min_vram_mb <= vram_mb]


@dataclass(frozen=True)
class BLinePreflight:
    """Host readiness verdict for running B-Line."""

    ready: bool
    resolved_mode: str  # "docker" | "native" | "wsl2" | "none"
    docker_path: str | None
    binary_path: str | None
    dri_present: bool
    platform: str
    reasons: list[str] = field(default_factory=list)
    dxg_present: bool = False


_WIN_DRIVE_RE = re.compile(r"\A([A-Za-z]):[\\/](.*)\Z")


def windows_path_to_wsl(path: str | Path) -> str:
    """Convert a Windows drive path (e.g. ``D:\\models\\pack``) to a WSL2 ``/mnt/d/...`` path."""
    raw = str(path)
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError(f"Unsupported UNC path for WSL2 mount: {raw!r}")
    match = _WIN_DRIVE_RE.match(raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"
    return raw


def _wsl_prefix(cfg: Config, wsl_exe: str) -> list[str]:
    if cfg.bline.wsl_distro:
        return [wsl_exe, "-d", cfg.bline.wsl_distro, "--"]
    return [wsl_exe, "--"]


def _find_wsl_exe(which: Callable[[str], str | None]) -> str | None:
    return which("wsl.exe") or which("wsl")


def _find_native_binary(cfg: Config, which: Callable[[str], str | None]) -> str | None:
    if cfg.bline.binary:
        candidate = Path(cfg.bline.binary).expanduser()
        if candidate.is_file():
            return str(candidate)
        return which(cfg.bline.binary)
    return which("bline-server") or which("xenithium-server")


def _probe_wsl_docker_and_dxg(
    cfg: Config,
    wsl_exe: str,
    run_fn: Callable[..., subprocess.CompletedProcess[Any]],
) -> tuple[bool, bool]:
    """Return (has_docker, has_dxg) inside WSL2."""
    prefix = _wsl_prefix(cfg, wsl_exe)
    try:
        docker_ok = run_fn([*prefix, "which", "docker"], capture_output=True, text=True).returncode == 0
    except OSError:
        docker_ok = False
    try:
        dxg_ok = run_fn([*prefix, "test", "-e", "/dev/dxg"], capture_output=True, text=True).returncode == 0
    except OSError:
        dxg_ok = False
    return docker_ok, dxg_ok


def check_bline_preflight(
    cfg: Config,
    *,
    which: Callable[[str], str | None] | None = None,
    platform_name: str | None = None,
    dri_exists: bool | None = None,
    dxg_exists: bool | None = None,
    run: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> BLinePreflight:
    """Inspect whether this host can launch B-Line in the configured mode."""
    which_fn = shutil.which if which is None else which
    run_fn = subprocess.run if run is None else run
    plat = sys.platform if platform_name is None else platform_name
    docker_path = which_fn("docker")
    binary_path = _find_native_binary(cfg, which_fn)
    is_linux = plat.startswith("linux")
    is_windows = plat.startswith("win")
    dri_present = (Path("/dev/dri").exists() if is_linux else False) if dri_exists is None else dri_exists
    dxg_present = (Path("/dev/dxg").exists() if is_linux else False) if dxg_exists is None else dxg_exists
    reasons: list[str] = []
    mode = cfg.bline.mode

    if is_windows:
        wsl_exe = _find_wsl_exe(which_fn)
        if not wsl_exe:
            reasons.append(
                "Windows 11 runs B-Line via Docker inside WSL2, but wsl.exe was not found. "
                "Install WSL2 (`wsl --install -d Ubuntu-24.04`) and Docker Engine inside it."
            )
            return BLinePreflight(
                ready=False,
                resolved_mode="none",
                docker_path=None,
                binary_path=binary_path,
                dri_present=False,
                dxg_present=False,
                platform=plat,
                reasons=reasons,
            )
        has_docker, probed_dxg = _probe_wsl_docker_and_dxg(cfg, wsl_exe, run_fn)
        if dxg_exists is not None:
            probed_dxg = dxg_exists
        if not probed_dxg:
            reasons.append(
                "WSL2 /dev/dxg device not found. Install the current Intel Arc Windows driver."
            )
        if not has_docker:
            reasons.append(
                "docker not found inside WSL2. Install Docker Engine in your WSL2 Ubuntu 24.04 distro."
            )
        if mode == "native":
            reasons.append(
                "Native bline-server builds are Linux-only; set bline.mode = 'wsl2' (or 'auto') on Windows."
            )
            return BLinePreflight(
                ready=False,
                resolved_mode="none",
                docker_path=wsl_exe if has_docker else None,
                binary_path=binary_path,
                dri_present=False,
                dxg_present=probed_dxg,
                platform=plat,
                reasons=reasons,
            )
        ready = has_docker and probed_dxg
        return BLinePreflight(
            ready=ready,
            resolved_mode="wsl2" if ready else "none",
            docker_path=wsl_exe if has_docker else None,
            binary_path=binary_path,
            dri_present=False,
            dxg_present=probed_dxg,
            platform=plat,
            reasons=reasons,
        )

    if not is_linux:
        reasons.append(
            "B-Line supports Linux (Docker or native) and Windows 11 via WSL2 Docker."
        )
        return BLinePreflight(
            ready=False,
            resolved_mode="none",
            docker_path=docker_path,
            binary_path=binary_path,
            dri_present=dri_present,
            dxg_present=dxg_present,
            platform=plat,
            reasons=reasons,
        )

    # Linux (native or inside WSL2)
    resolved_mode = "none"
    if mode == "wsl2" or (mode == "auto" and not dri_present and dxg_present):
        if not dxg_present:
            reasons.append("Missing /dev/dxg device for WSL2 GPU paravirtualization.")
        if docker_path:
            resolved_mode = "wsl2"
        else:
            reasons.append("docker not found on PATH; install Docker inside WSL2.")
        ready = resolved_mode == "wsl2" and dxg_present
        return BLinePreflight(
            ready=ready,
            resolved_mode=resolved_mode if ready else "none",
            docker_path=docker_path,
            binary_path=binary_path,
            dri_present=dri_present,
            dxg_present=dxg_present,
            platform=plat,
            reasons=reasons,
        )

    if not dri_present:
        reasons.append("Missing /dev/dri render devices (Intel xe kernel driver required).")

    if mode == "docker":
        if docker_path:
            resolved_mode = "docker"
        else:
            reasons.append("docker not found on PATH; install Docker or set bline.mode = 'native'.")
    elif mode == "native":
        if binary_path:
            resolved_mode = "native"
        else:
            reasons.append("bline-server not found; install/build it or set bline.binary.")
    else:  # auto: prefer prebuilt Docker image, fall back to native binary
        if docker_path:
            resolved_mode = "docker"
        elif binary_path:
            resolved_mode = "native"
        else:
            reasons.append(
                "Neither docker nor bline-server found. Install Docker to use the prebuilt "
                f"{cfg.bline.image or DEFAULT_BLINE_IMAGE} image, or build bline-server natively."
            )

    ready = resolved_mode != "none" and dri_present
    return BLinePreflight(
        ready=ready,
        resolved_mode=resolved_mode,
        docker_path=docker_path,
        binary_path=binary_path,
        dri_present=dri_present,
        dxg_present=dxg_present,
        platform=plat,
        reasons=reasons,
    )


def redact_secret_argv(argv: list[str]) -> list[str]:
    """Return a copy of ``argv`` with inline secret env assignments masked."""
    out: list[str] = []
    prev_is_env_flag = False
    for token in argv:
        if prev_is_env_flag and _SECRET_ARG_RE.match(token):
            key, _ = token.split("=", 1)
            out.append(f"{key}=[REDACTED]")
        elif _SECRET_ARG_RE.match(token):
            key, _ = token.split("=", 1)
            out.append(f"{key}=[REDACTED]")
        else:
            out.append(token)
        prev_is_env_flag = token in ("-e", "--env")
    return out


def _safe_container_name(model_name: str, port: int) -> str:
    slug = _CONTAINER_NAME_SAFE_RE.sub("-", model_name).strip("-") or "model"
    return f"arc-llama-bline-{slug}-{port}"


def _detect_dri_group_ids() -> list[int]:
    """Return supplementary group IDs (render, video) needed to open /dev/dri render nodes."""
    gids: list[int] = []
    caller_gid = os.getgid() if hasattr(os, "getgid") else None
    dri_dir = Path("/dev/dri")
    if dri_dir.is_dir():
        for render_node in sorted(dri_dir.glob("renderD*")):
            try:
                node_gid = render_node.stat().st_gid
                if node_gid not in gids and node_gid != caller_gid:
                    gids.append(node_gid)
                break
            except OSError:
                continue
    if _grp is not None:
        for group_name in ("render", "video"):
            try:
                gid = _grp.getgrnam(group_name).gr_gid
                if gid not in gids and gid != caller_gid:
                    gids.append(gid)
            except KeyError:
                continue
    return gids


def _detect_host_total_gib() -> float | None:
    """Return total host RAM in GiB from /proc/meminfo on Linux, or None if unavailable."""
    meminfo = Path("/proc/meminfo")
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / (1024 * 1024)
    except (OSError, ValueError):
        return None
    return None


def _write_api_key_file(state_dir: Path, name: str, token: str) -> Path:
    """Write ``token`` to a mode-0600 file under ``state_dir/bline-keys``."""
    keys_dir = state_dir / "bline-keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(keys_dir, 0o700)
    except OSError:
        pass
    key_path = keys_dir / f"{name}.key"
    fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, token.encode("utf-8"))
    finally:
        os.close(fd)
    return key_path


def _resolve_preset_mount_subdir(model_path: str | Path, preset: str) -> str:
    """Return the subdirectory under ``~/models/`` expected by upstream B-Line presets."""
    if preset:
        for entry in CURATED_BLINE_MODELS:
            if entry.preset == preset and entry.model_subdir:
                return entry.model_subdir
    name = Path(str(model_path).replace("\\", "/")).name
    if name and name not in ("model", ".", "/"):
        return name
    return ""


def _mount_target_for_path(host_path: Path, container_base: str) -> tuple[str, str]:
    """Return (host_mount_dir, container_model_path) for read-only Docker mount."""
    if host_path.is_dir():
        return str(host_path), container_base
    return str(host_path.parent), f"{container_base}/{host_path.name}"


def build_bline_launch_plan(
    cfg: Config,
    model: ModelConfig,
    gpu: GPUConfig | None,
    *,
    host: str = "127.0.0.1",
    auth_token: str | None = None,
    container_name: str | None = None,
    which: Callable[[str], str | None] | None = None,
    platform_name: str | None = None,
    dri_exists: bool | None = None,
    dxg_exists: bool | None = None,
    dri_gids: list[int] | None = None,
    host_total_gib: float | None = None,
    write_key_file: bool = True,
) -> LaunchPlan:
    """Build a `LaunchPlan` for a model with `engine = 'bline'`."""
    from arc_llama.launcher import LaunchPlan

    if model.engine != "bline":
        raise ValueError(f"Expected model.engine == 'bline', got {model.engine!r}")

    which_fn = shutil.which if which is None else which
    plat = sys.platform if platform_name is None else platform_name
    is_windows = plat.startswith("win")
    is_linux = plat.startswith("linux")
    dri_present = (Path("/dev/dri").exists() if is_linux else False) if dri_exists is None else dri_exists
    dxg_present = (Path("/dev/dxg").exists() if is_linux else False) if dxg_exists is None else dxg_exists
    docker_path = which_fn("docker")
    wsl_exe = _find_wsl_exe(which_fn) if is_windows else None
    binary_path = _find_native_binary(cfg, which_fn)
    mode = cfg.bline.mode
    if mode == "auto":
        if is_windows:
            mode = "wsl2"
        elif not dri_present and dxg_present and docker_path:
            mode = "wsl2"
        elif docker_path:
            mode = "docker"
        elif binary_path:
            mode = "native"
        else:
            raise RuntimeError(
                "B-Line requires either docker (recommended) or a local bline-server binary."
            )
    elif mode == "docker" and not docker_path:
        raise RuntimeError("bline.mode is 'docker' but docker was not found on PATH.")
    elif mode == "native" and not binary_path:
        raise RuntimeError("bline.mode is 'native' but bline-server was not found.")
    elif mode == "wsl2":
        if is_windows and not wsl_exe:
            raise RuntimeError("bline.mode is 'wsl2' but wsl.exe was not found on PATH.")
        if not is_windows and not docker_path:
            raise RuntimeError("bline.mode is 'wsl2' but docker was not found on PATH.")

    token = auth_token or secrets.token_urlsafe(32)
    state_dir = Path(getattr(cfg.paths, "state_dir", default_state_dir())).expanduser()
    cname = container_name or _safe_container_name(model.name, model.port)
    cleanup_paths: list[Path] = []
    if write_key_file:
        api_key_file = _write_api_key_file(state_dir, cname, token)
        cleanup_paths.append(api_key_file)
    else:
        api_key_file = state_dir / "bline-keys" / f"{cname}.key"

    env = dict(os.environ)
    if gpu is not None and gpu.sycl_index is not None:
        env.setdefault("ONEAPI_DEVICE_SELECTOR", f"level_zero:{gpu.sycl_index}")
    total_gib = _detect_host_total_gib() if host_total_gib is None else host_total_gib
    low_ram = total_gib is not None and total_gib < _BLINE_LOW_RAM_BELOW_GIB
    enabled_gpus = [g for g in cfg.gpus if g.enabled]
    single_gpu = len(enabled_gpus) <= 1
    for key, value in model.env.items():
        env[key] = value

    backend_url = f"http://{host}:{model.port}"
    resident_lock_path = state_dir / "llama-server.lock" if cfg.server.single_resident else None

    if mode in ("docker", "wsl2"):
        is_wsl_mode = mode == "wsl2"
        preset_subdir = (
            _resolve_preset_mount_subdir(model.path, model.bline_preset)
            if model.bline_preset
            else ""
        )
        container_model_base = f"/models/models/{preset_subdir}" if preset_subdir else "/models/model"
        if is_wsl_mode and is_windows:
            assert wsl_exe is not None
            runner_prefix = [*_wsl_prefix(cfg, wsl_exe), "docker"]
            model_host_raw = windows_path_to_wsl(model.path)
            model_is_dir = not Path(model.path).suffix
            model_host_dir = model_host_raw if model_is_dir else model_host_raw.rsplit("/", 1)[0]
            model_container_path = (
                container_model_base
                if model_is_dir
                else f"{container_model_base}/{model_host_raw.rsplit('/', 1)[-1]}"
            )
            key_mount_src = windows_path_to_wsl(api_key_file)
            cache_mount_src = windows_path_to_wsl(state_dir / "bline-cache")
        else:
            assert docker_path is not None
            runner_prefix = [docker_path]
            model_host_dir, model_container_path = _mount_target_for_path(
                Path(model.path).expanduser(), container_model_base
            )
            key_mount_src = str(api_key_file)
            cache_dir = state_dir / "bline-cache"
            if write_key_file:
                cache_dir.mkdir(parents=True, exist_ok=True)
            cache_mount_src = str(cache_dir)

        image = cfg.bline.image or DEFAULT_BLINE_IMAGE
        argv: list[str] = [
            *runner_prefix,
            "run",
            "--rm",
            "--name",
            cname,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges:true",
            "--ulimit",
            "memlock=-1",
        ]
        if is_wsl_mode:
            argv.extend(
                [
                    "--device",
                    "/dev/dxg:/dev/dxg",
                    "-v",
                    "/usr/lib/wsl:/usr/lib/wsl:ro",
                    "-e",
                    "XEN_WSL=1",
                ]
            )
        else:
            argv.extend(["--device", "/dev/dri"])
            resolved_gids = _detect_dri_group_ids() if dri_gids is None else dri_gids
            for gid in resolved_gids:
                argv.extend(["--group-add", str(gid)])
        argv.extend(
            [
                "-p",
                f"{host}:{model.port}:{model.port}",
                "-e",
                "XEN_HOST=0.0.0.0",
                "-e",
                f"XEN_PORT={model.port}",
                "-e",
                f"XEN_SERVED_NAME={model.name}",
                "-e",
                f"XEN_MODEL={model_container_path}",
                "-v",
                f"{model_host_dir}:{container_model_base}:ro",
                "-v",
                f"{key_mount_src}:/run/xen/api-key:ro",
                "-v",
                f"{cache_mount_src}:/opt/xenithium/.cache",
            ]
        )
        if preset_subdir:
            argv.extend(["-e", "HOME=/models"])
        if model.bline_preset:
            argv.extend(["-e", f"XEN_MODEL_ENV={model.bline_preset}"])
        if model.drafter_path:
            if is_wsl_mode and is_windows:
                drafter_host_raw = windows_path_to_wsl(model.drafter_path)
                drafter_is_dir = not Path(model.drafter_path).suffix
                drafter_host_dir = (
                    drafter_host_raw if drafter_is_dir else drafter_host_raw.rsplit("/", 1)[0]
                )
                drafter_container_path = (
                    "/models/drafter"
                    if drafter_is_dir
                    else f"/models/drafter/{drafter_host_raw.rsplit('/', 1)[-1]}"
                )
            else:
                drafter_host_dir, drafter_container_path = _mount_target_for_path(
                    Path(model.drafter_path).expanduser(), "/models/drafter"
                )
            argv.extend(
                [
                    "-e",
                    "XEN_DRAFTER=1",
                    "-e",
                    f"XEN_DRAFTER_MODEL={drafter_container_path}",
                    "-v",
                    f"{drafter_host_dir}:/models/drafter:ro",
                ]
            )
        if single_gpu:
            if "XEN_Q38_TP" not in model.env:
                argv.extend(["-e", "XEN_Q38_TP=1"])
            if "XEN_TP" not in model.env:
                argv.extend(["-e", "XEN_TP=1"])
        if low_ram:
            if "XEN_PLE_RESIDENT" not in model.env:
                argv.extend(["-e", "XEN_PLE_RESIDENT=0"])
            if "XEN_PREFIX_CACHE_GIB" not in model.env:
                argv.extend(["-e", "XEN_PREFIX_CACHE_GIB=3"])
        if gpu is not None and gpu.sycl_index is not None and "ONEAPI_DEVICE_SELECTOR" not in model.env:
            argv.extend(["-e", f"ONEAPI_DEVICE_SELECTOR=level_zero:{gpu.sycl_index}"])
        for key, value in model.env.items():
            argv.extend(["-e", f"{key}={value}"])
        if not is_windows and hasattr(os, "getuid") and hasattr(os, "getgid"):
            argv.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        argv.extend([image, "scripts/start-server.sh", "--api-key-file", "/run/xen/api-key"])
        stop_argv = [*runner_prefix, "stop", "-t", str(DEFAULT_BLINE_STOP_TIMEOUT_SECONDS), cname]
        return LaunchPlan(
            argv=argv,
            env=env,
            backend_url=backend_url,
            health_url=f"{backend_url}/health",
            resident_lock_path=resident_lock_path,
            gpu_pci_slot=gpu.pci_slot if gpu else None,
            gpu_name=gpu.name if gpu else "",
            auth_token=token,
            stop_argv=stop_argv,
            accept_empty_health=True,
            cleanup_paths=cleanup_paths,
        )

    # native bline-server mode
    assert binary_path is not None
    argv = [
        binary_path,
        "--host",
        host,
        "--port",
        str(model.port),
        "--served-model-name",
        model.name,
        "--model",
        str(Path(model.path).expanduser()),
        "--api-key-file",
        str(api_key_file),
    ]
    if model.drafter_path:
        argv.extend(["--drafter-model", str(Path(model.drafter_path).expanduser())])
    if model.bline_preset:
        env["XEN_MODEL_ENV"] = model.bline_preset
    if single_gpu:
        env.setdefault("XEN_Q38_TP", "1")
        env.setdefault("XEN_TP", "1")
    if low_ram:
        env.setdefault("XEN_PLE_RESIDENT", "0")
        env.setdefault("XEN_PREFIX_CACHE_GIB", "3")
    return LaunchPlan(
        argv=argv,
        env=env,
        backend_url=backend_url,
        health_url=f"{backend_url}/health",
        resident_lock_path=resident_lock_path,
        gpu_pci_slot=gpu.pci_slot if gpu else None,
        gpu_name=gpu.name if gpu else "",
        auth_token=token,
        stop_argv=None,
        accept_empty_health=True,
        cleanup_paths=cleanup_paths,
    )


def _format_cmd_error(label: str, proc: subprocess.CompletedProcess[Any]) -> str:
    raw = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace").strip()
    snippet = raw.splitlines()[-1][:240] if raw else f"exit code {proc.returncode}"
    return f"{label} failed: {snippet}"


def install_bline_runtime(
    cfg: Config,
    *,
    native: bool = False,
    tag: str | None = None,
    dest: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
    run: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    which: Callable[[str], str | None] | None = None,
    platform_name: str | None = None,
    dri_exists: bool | None = None,
    dxg_exists: bool | None = None,
) -> BLineInstallResult:
    """Install B-Line using Docker (Linux or Windows 11 WSL2) or native Linux source build."""
    which_fn = shutil.which if which is None else which
    run_fn = subprocess.run if run is None else run

    if tag is not None and not _TAG_RE.match(tag):
        raise BLineInstallError(f"Invalid B-Line tag {tag!r}.")

    plat = sys.platform if platform_name is None else platform_name
    is_linux = plat.startswith("linux")
    is_windows = plat.startswith("win")
    dri_present = (Path("/dev/dri").exists() if is_linux else False) if dri_exists is None else dri_exists
    dxg_present = (Path("/dev/dxg").exists() if is_linux else False) if dxg_exists is None else dxg_exists

    if is_windows:
        if native:
            raise BLineInstallError(
                "Native bline-server builds are Linux-only; on Windows 11 use Docker inside WSL2 "
                "(omit --native)."
            )
        wsl_exe = _find_wsl_exe(which_fn)
        if not wsl_exe:
            raise BLineInstallError(
                "Windows 11 runs B-Line via Docker inside WSL2, but wsl.exe was not found."
            )
        image = f"{_BLINE_IMAGE_REPO}:{tag}" if tag else (cfg.bline.image or DEFAULT_BLINE_IMAGE)
        docker_prefix = [*_wsl_prefix(cfg, wsl_exe), "docker"]
        if not force:
            inspect_proc = run_fn(
                [*docker_prefix, "image", "inspect", image],
                capture_output=True,
                text=True,
            )
            if inspect_proc.returncode == 0:
                return BLineInstallResult(
                    mode="wsl2",
                    image=image,
                    binary="",
                    already_installed=True,
                    dry_run=dry_run,
                    detail="Image already present in WSL2 Docker.",
                )
        if dry_run:
            return BLineInstallResult(
                mode="wsl2",
                image=image,
                binary="",
                already_installed=False,
                dry_run=True,
                detail=f"Would pull {image} inside WSL2 Docker.",
            )
        pull_proc = run_fn([*docker_prefix, "pull", image], capture_output=True, text=True)
        if pull_proc.returncode != 0:
            raise BLineInstallError(_format_cmd_error(f"WSL2 docker pull {image}", pull_proc))
        return BLineInstallResult(
            mode="wsl2",
            image=image,
            binary="",
            already_installed=False,
            detail=f"Pulled {image} inside WSL2 Docker.",
        )

    if not is_linux:
        raise BLineInstallError(
            "B-Line supports Linux (Docker or native) and Windows 11 via WSL2 Docker."
        )
    if not dri_present and not dxg_present:
        raise BLineInstallError(
            "Missing /dev/dri render devices (Intel xe kernel driver required)."
        )

    if not native:
        docker_path = which_fn("docker")
        if not docker_path:
            raise BLineInstallError(
                "docker not found on PATH; install Docker to pull the prebuilt B-Line image, "
                "or pass --native if you have oneAPI 2026.2+ (icpx)."
            )
        result_mode = "wsl2" if (not dri_present and dxg_present) else "docker"
        image = f"{_BLINE_IMAGE_REPO}:{tag}" if tag else (cfg.bline.image or DEFAULT_BLINE_IMAGE)
        if not force:
            inspect_proc = run_fn(
                [docker_path, "image", "inspect", image],
                capture_output=True,
                text=True,
            )
            if inspect_proc.returncode == 0:
                detail = "Image already present locally."
                if image.endswith(":latest"):
                    detail = "Image already present locally. Pass --force to pull the latest release."
                return BLineInstallResult(
                    mode=result_mode,
                    image=image,
                    binary="",
                    already_installed=True,
                    dry_run=dry_run,
                    detail=detail,
                )
        if dry_run:
            return BLineInstallResult(
                mode=result_mode,
                image=image,
                binary="",
                already_installed=False,
                dry_run=True,
                detail=f"Would pull {image}.",
            )
        pull_proc = run_fn([docker_path, "pull", image], capture_output=True, text=True)
        if pull_proc.returncode != 0:
            raise BLineInstallError(_format_cmd_error(f"docker pull {image}", pull_proc))
        return BLineInstallResult(
            mode=result_mode,
            image=image,
            binary="",
            already_installed=False,
            detail=f"Pulled {image}.",
        )

    # native bline-server mode
    existing = _find_native_binary(cfg, which_fn)
    if existing and not force:
        return BLineInstallResult(
            mode="native",
            image="",
            binary=existing,
            already_installed=True,
            dry_run=dry_run,
            detail="Existing bline-server found.",
        )

    required_tools = ("git", "bash")
    resolved_tools: dict[str, str] = {}
    missing: list[str] = []
    for tool in required_tools:
        found = which_fn(tool)
        if found:
            resolved_tools[tool] = found
        else:
            missing.append(tool)
    if missing:
        raise BLineInstallError(
            f"Missing required tool(s) for native B-Line install: {', '.join(missing)}. "
            "Use Docker mode (default) or install git and bash."
        )

    resolved_ref = tag if tag and tag != "latest" else "latest"
    target_dir = dest or (Path(cfg.paths.state_dir) / "bline" / resolved_ref)
    src_dir = target_dir / "src"
    planned_bin = src_dir / "build" / "bline-server"
    install_script = src_dir / "scripts" / "install.sh"
    if dry_run:
        return BLineInstallResult(
            mode="native",
            image="",
            binary=str(planned_bin),
            already_installed=False,
            dry_run=True,
            detail=(
                f"Would clone {BLINE_UPSTREAM_REPO} ({resolved_ref}) and run official "
                f"scripts/install.sh --no-serve --yes in {src_dir}."
            ),
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    if not (src_dir / ".git").exists():
        clone_cmd = [resolved_tools["git"], "clone", "--depth", "1"]
        if resolved_ref != "latest":
            clone_cmd.extend(["--branch", resolved_ref])
        clone_cmd.extend([BLINE_REPO_URL, str(src_dir)])
        clone_proc = run_fn(clone_cmd, capture_output=True, text=True)
        if clone_proc.returncode != 0:
            raise BLineInstallError(_format_cmd_error(f"git clone {resolved_ref}", clone_proc))

    install_proc = run_fn(
        [resolved_tools["bash"], str(install_script), "--no-serve", "--yes"],
        capture_output=True,
        text=True,
        cwd=str(src_dir),
    )
    if install_proc.returncode != 0:
        raise BLineInstallError(_format_cmd_error("scripts/install.sh", install_proc))

    return BLineInstallResult(
        mode="native",
        image="",
        binary=str(planned_bin),
        already_installed=False,
        detail=f"Installed B-Line ({resolved_ref}) via official scripts/install.sh.",
    )


@dataclass(frozen=True)
class BLineDownloadResult:
    """Paths produced (or planned, on dry run) for a curated B-Line model pack."""

    entry: BLineCatalogEntry
    model_dir: Path
    drafter_dir: Path
    dry_run: bool = False


def get_bline_catalog_entry(entry_id: str) -> BLineCatalogEntry:
    """Look up a curated B-Line model entry by ID."""
    for entry in CURATED_BLINE_MODELS:
        if entry.id == entry_id:
            return entry
    available = ", ".join(e.id for e in CURATED_BLINE_MODELS)
    raise BLineInstallError(f"Unknown B-Line catalog model {entry_id!r}. Available: {available}.")


def download_bline_model_pack(
    cfg: Config,
    entry_id: str,
    *,
    dest_root: Path | None = None,
    dry_run: bool = False,
    token: str | None = None,
    snapshot_download: Callable[..., str] | None = None,
) -> BLineDownloadResult:
    """Download a curated B-Line model pack and its matching DBlaze drafter from Hugging Face."""
    entry = get_bline_catalog_entry(entry_id)
    root = dest_root or (Path(cfg.paths.models_dir).expanduser() / "bline" / entry.id)
    model_dir = root / entry.model_subdir if entry.model_subdir else root / "model"
    same_repo = entry.drafter_repo == entry.model_repo
    drafter_dir = model_dir if same_repo or not entry.drafter_repo else root / "drafter"
    if dry_run:
        return BLineDownloadResult(
            entry=entry,
            model_dir=model_dir,
            drafter_dir=drafter_dir,
            dry_run=True,
        )

    dl_fn = snapshot_download
    if dl_fn is None:
        try:
            from huggingface_hub import snapshot_download as hf_snapshot_download
        except ImportError as exc:
            raise BLineInstallError(
                "huggingface_hub is required to download B-Line model packs."
            ) from exc
        dl_fn = hf_snapshot_download

    model_dir.mkdir(parents=True, exist_ok=True)
    try:
        dl_fn(repo_id=entry.model_repo, local_dir=str(model_dir), token=token)
        if entry.drafter_repo and not same_repo:
            drafter_dir.mkdir(parents=True, exist_ok=True)
            dl_fn(repo_id=entry.drafter_repo, local_dir=str(drafter_dir), token=token)
    except Exception as exc:
        raise BLineInstallError(f"Failed to download B-Line pack {entry.id!r}: {exc}") from exc

    return BLineDownloadResult(
        entry=entry,
        model_dir=model_dir,
        drafter_dir=drafter_dir,
        dry_run=False,
    )


def register_bline_model(
    cfg: Config,
    *,
    name: str,
    model_dir: Path,
    drafter_dir: Path | None,
    gpu: GPUConfig,
    preset: str = "",
    display_name: str = "",
    port: int | None = None,
) -> ModelConfig:
    """Create or replace a `ModelConfig(engine='bline', ...)` entry in ``cfg``."""
    existing = next((m for m in cfg.models if m.name == name), None)
    chosen_port = (
        port
        if port is not None
        else (existing.port if existing is not None else max([18080, *(m.port for m in cfg.models)]) + 1)
    )
    model = ModelConfig(
        name=name,
        path=str(model_dir),
        port=chosen_port,
        gpu_pci_slot=gpu.pci_slot,
        display_name=display_name or name,
        engine="bline",
        drafter_path=str(drafter_dir) if drafter_dir else "",
        bline_preset=preset,
    )
    if existing is not None:
        cfg.models[cfg.models.index(existing)] = model
    else:
        cfg.models.append(model)
    return model
