"""On-disk config schema (TOML) at $XDG_CONFIG_HOME/arc-llama/config.toml.

Schema (v1):

```toml
[server]
host = "127.0.0.1"
port = 11436
single_resident = true   # only one llama-server alive at a time across all GPUs

[paths]
llama_server = "/usr/local/bin/llama-server"
models_dir   = "~/.local/share/arc-llama/models"
state_dir    = "~/.local/state/arc-llama"

[[gpus]]
pci_slot   = "0000:03:00.0"
sycl_index = 0          # passed as ONEAPI_DEVICE_SELECTOR=level_zero:N
arch       = "battlemage"
vram_mb    = 24480
enabled    = true

[[models]]
name             = "qwen3.6-27b"
display_name     = "Qwen 3.6 27B (dense)"
path             = "/path/to/models/qwen3.6-27b/Qwen3.6-27B-Q4_K_M.gguf"
gpu_pci_slot     = "0000:03:00.0"
port             = 8083
kv_class         = "default"
[models.recipe]
ctx              = 131072
cache_type_k     = "q8_0"
cache_type_v     = "q8_0"
n_gpu_layers     = 999
parallel         = 1
extra_flags      = ["--reasoning", "off"]
```
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
import time
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tomlkit

if sys.version_info >= (3, 11):
    import tomllib  # noqa: F401

    _toml_load = tomllib.load  # type: ignore[attr-defined]
    _toml_loads = tomllib.loads  # type: ignore[attr-defined]
else:
    import tomli  # type: ignore[import-not-found]

    _toml_load = tomli.load
    _toml_loads = tomli.loads

from arc_llama.arch import Arch, Backend
from arc_llama.recipes import KVCacheType, LaunchRecipe

CONFIG_VERSION = 1
CONFIG_BACKUP_KEEP = 3

_save_locks: dict[str, threading.Lock] = {}


def _current_app_version() -> str:
    from arc_llama import __version__

    return __version__


def _safe_version_token(version: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._+-]", "_", version.strip())
    return cleaned or "unknown"


def _read_last_saved_version(state_file: Path, config_key: str) -> str | None:
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            val = data.get(config_key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    except (OSError, ValueError, TypeError):
        pass
    return None


def _write_last_saved_version(state_file: Path, config_key: str, version: str) -> None:
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(state_file.parent, 0o700)
            except OSError:
                pass
        data: dict[str, str] = {}
        try:
            existing = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                data = {str(k): str(v) for k, v in existing.items() if isinstance(v, str)}
        except (OSError, ValueError, TypeError):
            pass
        data[config_key] = version
        tmp = state_file.with_name(f".{state_file.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, state_file)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        logging.getLogger("arc_llama.config").warning(
            "could not record config version in %s", state_file, exc_info=True
        )


def _backup_config_file(path: Path, old_version: str, *, keep: int = CONFIG_BACKUP_KEEP) -> Path | None:
    try:
        raw = path.read_bytes()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        token = _safe_version_token(old_version)
        base_name = f"{path.name}.bak-{stamp}-{token}"
        backup_path = path.with_name(base_name)
        counter = 1
        while backup_path.exists():
            backup_path = path.with_name(f"{base_name}-{counter:02d}")
            counter += 1
        tmp_bak = path.with_name(f".{backup_path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        fd = os.open(tmp_bak, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.chmod(tmp_bak, 0o600)
            except OSError:
                pass
            os.replace(tmp_bak, backup_path)
        except BaseException:
            try:
                os.unlink(tmp_bak)
            except OSError:
                pass
            raise
        prefix = f"{path.name}.bak-"
        backups = sorted(
            (p for p in path.parent.iterdir() if p.is_file() and p.name.startswith(prefix)),
            key=lambda p: p.name,
        )
        stale_list = backups[:-keep] if keep > 0 else backups
        for stale in stale_list:
            try:
                stale.unlink()
            except OSError:
                pass
        return backup_path
    except OSError:
        logging.getLogger("arc_llama.config").warning(
            "could not back up config %s before saving", path, exc_info=True
        )
        return None


def _xdg_config_home() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def _xdg_data_home() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _xdg_state_home() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")


def default_config_path() -> Path:
    return _xdg_config_home() / "arc-llama" / "config.toml"


def default_models_dir() -> Path:
    return _xdg_data_home() / "arc-llama" / "models"


def default_state_dir() -> Path:
    return _xdg_state_home() / "arc-llama"


def default_skills_dir() -> Path:
    return _xdg_config_home() / "arc-llama" / "skills"


_SWITCH_INTERRUPT_POLICIES = frozenset({"interrupt", "prefer_new_request", "reject_new"})


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 11437
    single_resident: bool = True
    watchdog: bool = True
    work_mode: bool = False
    """Enable experimental Work; ARC_LLAMA_EXPERIMENTAL_AGENT remains an override."""
    admin_token: str | None = None
    """Bearer token required for destructive admin endpoints (load, stop, edit, scan).
    Set via `arc-llama serve --admin-token` or env var ARC_LLAMA_ADMIN_TOKEN."""
    """Why 11437? Ollama owns 11434 by default, and IPEX-LLM-Ollama installs
    sometimes use 11435/11436. 11437 is the first port in that neighbourhood
    that nobody else seems to claim."""
    """If True, only one llama-server runs at a time. If False, models share VRAM
    on a best-effort basis — set this only if you have generous VRAM headroom."""
    switch_drain_seconds: float = 30.0
    """Bounded grace the router gives an incumbent model's in-flight requests
    before a switch. Configurable so a deployment with long generations can
    extend it; the value must stay bounded so a never-ending generation can
    never wedge every future model switch."""
    switch_interrupt_policy: str = "reject_new"
    """What to do when the bounded drain expires with requests still in flight
    on the model being evicted. ``interrupt`` and ``prefer_new_request`` stop
    the incumbent anyway (the in-flight clients see errors); the incoming
    request wins. The default ``reject_new`` refuses the switch with an
    actionable StartupFailureError and leaves the incumbent serving."""

    model_load_seconds: float = 300.0
    """How long a normal model load may take before it is stopped. Raise it for very
    large models or slow drives such as USB. The runtime update canary adds extra read
    time on top based on model size (all split GGUF shards at 50 MiB/s)."""
    inference_first_response_seconds: float = 600.0
    """Header/first-byte deadline after loading completes. Zero means unlimited."""
    inference_stream_idle_seconds: float = 120.0
    """Maximum gap between streamed chunks. Zero means unlimited."""
    check_updates: bool = False
    """Opt in to a daily PyPI version check while the dashboard is open. Off by default."""
    runtime_self_check: bool = True
    """Check simple inference after a runtime/backend change; warnings never unload a model."""

    def __post_init__(self) -> None:
        if type(self.work_mode) is not bool:
            raise ValueError("server.work_mode must be a boolean")
        if not isinstance(self.check_updates, bool):
            raise ValueError("server.check_updates must be a boolean")
        if not isinstance(self.watchdog, bool):
            raise ValueError("server.watchdog must be a boolean")
        if type(self.runtime_self_check) is not bool:
            raise ValueError("server.runtime_self_check must be a boolean")
        for name in ("inference_first_response_seconds", "inference_stream_idle_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"server.{name} must be a nonnegative finite number (0 disables it)"
                )
        if self.switch_interrupt_policy not in _SWITCH_INTERRUPT_POLICIES:
            raise ValueError(
                f"server.switch_interrupt_policy must be one of "
                f"{sorted(_SWITCH_INTERRUPT_POLICIES)}, got "
                f"{self.switch_interrupt_policy!r}"
            )
        for name in ("switch_drain_seconds", "model_load_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"server.{name} must be a positive finite number")


@dataclass
class UpstreamConfig:
    """An OpenAI-compatible API endpoint whose models are merged into
    arc-llama's model list and forwarded transparently.

    Models from upstreams are shown in the web UI with an "upstream" source
    tag. When a request targets an upstream model, arc-llama proxies it to
    the upstream instead of starting a local llama-server.
    """

    url: str
    """Base URL of the upstream, e.g. 'http://127.0.0.1:11435' or 'http://192.168.1.50:8080'."""
    name: str = ""
    """Short label for the UI (e.g. 'ollama', 'proxy'). Default: hostname from url."""
    api_key: str = field(default="", repr=False)
    """Optional Bearer API key sent on model listing and proxied requests."""

    @property
    def label(self) -> str:
        """What tells it apart from the others: its name, or its address when it has none."""
        return self.name or self.url


@dataclass
class PathsConfig:
    llama_server: str = "llama-server"
    """Path to the llama-server binary. Plain `llama-server` resolves via PATH."""
    models_dir: str = field(default_factory=lambda: str(default_models_dir()))
    state_dir: str = field(default_factory=lambda: str(default_state_dir()))
    skills_dir: str = field(default_factory=lambda: str(default_skills_dir()))
    """Directory containing user skill Python files."""
    scan_paths: list[str] = field(default_factory=list)
    """Extra directories `arc-llama scan` walks looking for GGUFs. The
    `models_dir` is always scanned in addition to these."""
    oneapi_setvars: str = ""
    """Path to Intel oneAPI's setvars script. When set and a SYCL llama-server
    is launched in an environment that lacks the oneAPI runtime libraries,
    arc-llama sources this script and merges the resulting variables into the
    subprocess environment. Leave empty to auto-detect."""


@dataclass
class TuneConfig:
    """Background auto-tuning policy.

    Tuning is an idle-time, single-model sweep. These knobs decide whether the
    auto-tuner runs at all, how quiet the router has to be before it starts, and
    the benchmark shape it uses.
    """

    auto: bool = True
    """Run background sweeps when models are idle and eligible."""
    idle_seconds: int = 120
    """Seconds of router inactivity required before a sweep may start."""
    target: str = "balanced"
    """Target balance passed to tune_model: balanced, generation, or prompt."""
    prompt_tokens: int = 1024
    gen_tokens: int = 128
    min_uses: int = 1
    """Requests a model must serve before it becomes eligible for auto-tune."""
    retune_on_fingerprint_change: bool = True
    """Treat a fingerprint mismatch as a fresh untuned state."""


@dataclass
class WorkloadConfig:
    """Declared usage profile, gathered by `arc-llama init`.

    Every field may be empty ("not sure" / never asked), in which case the
    tuner behaves exactly as if no profile existed. The answers steer what the
    auto-tuner measures: which context depth rankings are taken at, which KV
    types are even eligible, and how prompt-eval vs generation is weighted.
    """

    context_length: str = ""
    """"" | short (<8k) | long (~32k) | very_long (100k+)."""
    style: str = ""
    """"" | agentic (tool-calling loops) | conversational (chat)."""
    priority: str = ""
    """"" | first_token (time to first token) | throughput (steady-state tok/s)."""


@dataclass
class AgentConfig:
    root: str = "."
    """Default filesystem root for the agent file/shell tools.

    Request-level `root` overrides this. Use an absolute path if you access
    arc-llama from another machine and `.` (the server's working directory)
    is not what you want.
    """
    profile: str | None = None
    """Default profile name for selecting which MCP servers are active.

    A profile references MCP servers by name. When a profile is active,
    only the MCP servers listed in that profile are loaded. If unset, all
    configured MCP servers are loaded.
    """
    opencode_bin: str | None = None
    """OpenCode executable for Work. Set by ``arc-llama install-harness``; PATH when unset."""
    hermes_bin: str | None = None
    """Hermes executable for Work. Set by ``arc-llama install-harness``; PATH when unset."""


@dataclass
class ProfileConfig:
    """Named whitelist of MCP servers."""

    name: str = ""
    mcp_servers: list[str] = field(default_factory=list)


@dataclass
class MCPServerConfig:
    """Configuration for one stdio MCP server."""

    name: str = ""
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class GPUConfig:
    pci_slot: str
    sycl_index: int
    arch: str  # Arch.value
    vram_mb: int | None = None
    enabled: bool = True
    name: str = ""
    backend: str = Backend.SYCL.value  # Backend.value
    vulkan_index: int | None = None
    """Vulkan device index, which is NOT the same number as sycl_index.

    SYCL/Level-Zero enumerates Intel devices only, so sycl_index 0 is the first
    Arc card. Vulkan enumerates every vendor, so on a machine with a discrete
    NVIDIA or AMD card the Arc may be Vulkan1 while sycl_index is still 0.
    Resolved from `llama-server --list-devices`; set it by hand to override.
    """
    device_id: int | None = None
    """PCI device ID (e.g. 0xE211) recorded at detection time for swap checks."""


VALID_ENGINES: tuple[str, ...] = ("llama_cpp", "bline")


@dataclass
class BLineConfig:
    """The B-Line engine, once installed."""

    image: str = ""
    """Its container image, as ``name@sha256:...``. Empty until B-Line is installed."""

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not re.fullmatch(r"[\w./:@-]{0,512}", self.image):
            raise ValueError("bline.image must be a container image reference or an empty string")


def validate_model_runtime(llama_server: Any, env: Any, oneapi_setvars: Any = "") -> None:
    """Validate explicit executable/environment settings before any mutation."""
    if not isinstance(llama_server, str) or "\0" in llama_server or len(llama_server) > 4096:
        raise ValueError("llama_server must be an executable path or an empty string")
    if not isinstance(oneapi_setvars, str) or "\0" in oneapi_setvars or len(oneapi_setvars) > 4096:
        raise ValueError("oneapi_setvars must be a setvars script path or an empty string")
    if not isinstance(env, dict) or len(env) > 256:
        raise ValueError("env must be an object with at most 256 string variables")
    for key, value in env.items():
        if not isinstance(key, str) or not key or "=" in key or "\0" in key:
            raise ValueError("env names must be nonempty strings without '=' or NUL")
        if not isinstance(value, str) or "\0" in value or len(value) > 65536:
            raise ValueError("env values must be strings without NUL, at most 65536 characters")


@dataclass
class ModelConfig:
    name: str  # short id, also URL-safe (e.g. "qwen3.6-27b")
    path: str  # absolute path to the GGUF
    port: int  # backend port for this model's llama-server
    gpu_pci_slot: str  # which detected GPU to bind to
    display_name: str = ""
    kv_class: str = "default"  # used for VRAM estimation
    recipe: dict[str, Any] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    """Extra strings that should match this model in the OpenAI `model` field."""
    import_source: str = ""
    """Other-app provenance: original imported files are never deleted."""
    import_link_path: str = ""
    """Only a hardlink created by Arc, eligible for library cleanup."""
    tune_state: str = "untuned"  # untuned | tuned | failed | skipped
    tuned_at: float | None = None
    tune_fingerprint: str = ""
    tune_error: str = ""

    llama_server: str = ""
    """Model-only executable override; empty inherits paths.llama_server."""
    env: dict[str, str] = field(default_factory=dict)
    """Applied after automatic GPU defaults, only to this model's subprocesses."""
    oneapi_setvars: str = ""
    """Model-only oneAPI setvars script, always sourced first for this model (a runtime
    built against another oneAPI release); empty uses paths.oneapi_setvars."""
    idle_unload_minutes: int = 0
    """Unload after this many idle minutes; zero keeps the model resident."""
    engine: str = "llama_cpp"
    """Inference backend for this model: 'llama_cpp' (default) or 'bline'."""
    drafter_path: str = ""
    """Local path to a DBlaze speculative drafter directory (used when engine='bline')."""
    bline_preset: str = ""
    """Optional B-Line preset name (e.g. 'qwen4-35b-a3b-24gb')."""

    def __post_init__(self) -> None:
        validate_model_runtime(self.llama_server, self.env, self.oneapi_setvars)
        if self.engine not in VALID_ENGINES:
            raise ValueError(
                f"model.engine must be one of {', '.join(VALID_ENGINES)}, got {self.engine!r}"
            )
        for field_name, value in (
            ("drafter_path", self.drafter_path),
            ("bline_preset", self.bline_preset),
        ):
            if not isinstance(value, str) or "\0" in value or len(value) > 4096:
                raise ValueError(f"model.{field_name} must be a string without NUL characters")
        if (
            isinstance(self.idle_unload_minutes, bool)
            or not isinstance(self.idle_unload_minutes, int)
            or not 0 <= self.idle_unload_minutes <= 10080
        ):
            raise ValueError("idle_unload_minutes must be an integer from 0 to 10080")

    def _check_yarn(self) -> None:
        recipe = self.recipe or {}
        if recipe.get("rope_scaling") is not None and recipe["rope_scaling"] != "yarn":
            raise ValueError("recipe.rope_scaling must be 'yarn'")
        rope_scale = recipe.get("rope_scale")
        if rope_scale is not None and (
            isinstance(rope_scale, bool)
            or not isinstance(rope_scale, (int, float))
            or not math.isfinite(rope_scale)
            or rope_scale <= 1
        ):
            raise ValueError("recipe.rope_scale must be a finite number greater than 1")
        yarn_orig_ctx = recipe.get("yarn_orig_ctx")
        if yarn_orig_ctx is not None and (
            isinstance(yarn_orig_ctx, bool) or not isinstance(yarn_orig_ctx, int) or yarn_orig_ctx <= 0
        ):
            raise ValueError("recipe.yarn_orig_ctx must be a positive whole number")

    def launch_recipe(self) -> LaunchRecipe:
        r = self.recipe or {}
        try:
            self._check_yarn()
        except ValueError as exc:
            # Like reasoning_budget: one bad value must not stop the whole app.
            logging.getLogger("arc_llama.config").warning("[%s] ignoring YaRN settings: %s", self.name, exc)
            r = {k: v for k, v in r.items() if k not in ("rope_scaling", "rope_scale", "yarn_orig_ctx")}
        budget = r.get("reasoning_budget")
        try:
            if budget is not None:
                if type(budget) not in (int, str):
                    raise ValueError
                budget = int(budget)
                if not -1 <= budget <= 131072:
                    raise ValueError
        except ValueError:
            logging.getLogger("arc_llama.config").warning(
                "[%s] ignoring invalid reasoning_budget %r", self.name, r.get("reasoning_budget")
            )
            budget = None
        return LaunchRecipe(
            n_gpu_layers=int(r.get("n_gpu_layers", 999)),
            ctx=int(r.get("ctx", 8192)),
            parallel=int(r.get("parallel", 1)),
            reasoning_budget=budget,
            cache_type_k=KVCacheType(r.get("cache_type_k", "f16")),
            cache_type_v=KVCacheType(r.get("cache_type_v", "f16")),
            rope_scaling=r.get("rope_scaling"),
            rope_scale=float(r["rope_scale"]) if r.get("rope_scale") is not None else None,
            yarn_orig_ctx=int(r["yarn_orig_ctx"]) if r.get("yarn_orig_ctx") is not None else None,
            threads=r.get("threads"),
            temp=r.get("temp"),
            top_p=r.get("top_p"),
            top_k=r.get("top_k"),
            spec_type=r.get("spec_type"),
            spec_draft_n_max=(
                int(r["spec_draft_n_max"]) if r.get("spec_draft_n_max") is not None else None
            ),
            spec_draft_p_min=r.get("spec_draft_p_min"),
            spec_draft_model=r.get("spec_draft_model"),
            spec_draft_ngl=(
                int(r["spec_draft_ngl"]) if r.get("spec_draft_ngl") is not None else None
            ),
            ubatch_size=r.get("ubatch_size"),
            batch_size=r.get("batch_size"),
            flash_attn=r.get("flash_attn"),
            no_mmap=bool(r.get("no_mmap", False)),
            mlock=bool(r.get("mlock", False)),
            n_cpu_moe=r.get("n_cpu_moe"),
            override_tensor=list(r.get("override_tensor", []))
            if r.get("override_tensor")
            else None,
            extra_flags=list(r.get("extra_flags", [])),
            mmproj=r.get("mmproj") or None,
            mmproj_offload=bool(r.get("mmproj_offload", True)),
            reranking=bool(r.get("reranking", False)),
            embedding=bool(r.get("embedding", False)),
            tensor_split=[float(v) for v in r["tensor_split"]] if r.get("tensor_split") else None,
            split_mode=r.get("split_mode") or None,
        )


@dataclass
class Config:
    version: int = CONFIG_VERSION
    server: ServerConfig = field(default_factory=ServerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    bline: BLineConfig = field(default_factory=BLineConfig)
    gpus: list[GPUConfig] = field(default_factory=list)
    models: list[ModelConfig] = field(default_factory=list)
    upstreams: list[UpstreamConfig] = field(default_factory=list)
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    profiles: list[ProfileConfig] = field(default_factory=list)
    # Keys from the file that this version does not know (written by a newer
    # arc-llama); kept so saving does not drop them. See _unknown_keys.
    unknown_keys: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    file_admin_token: str | None = field(default=None, repr=False, compare=False)
    """The file's own admin_token while ARC_LLAMA_ADMIN_TOKEN overrides it; saved instead of the env value."""
    admin_token_from_env: bool = field(default=False, repr=False, compare=False)
    # Runtime-only trial settings must never be serialized by an unrelated save.
    model_saved_settings: dict[str, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # What this object last read from or wrote to its file (as to_toml_dict
    # output), so save can tell its own changes from edits made to the file
    # meanwhile by hand or by another arc-llama process. See _merge_with_disk.
    disk_base: dict[str, Any] | None = field(default=None, init=False, repr=False, compare=False)
    disk_path: str | None = field(default=None, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def find_profile(self, name: str | None) -> ProfileConfig | None:
        if not name:
            return None
        for p in self.profiles:
            if p.name == name:
                return p
        return None

    def active_profile_name(self, profile_name: str | None = None) -> str | None:
        """Return the effective profile name.

        Explicit ``profile_name`` wins, then ``agent.profile`` in config,
        then None (meaning all MCP servers are active).
        """
        if profile_name:
            return profile_name
        if self.agent.profile:
            return self.agent.profile
        return None

    def active_mcp_servers(self, profile_name: str | None = None) -> list[MCPServerConfig]:
        """Return MCP servers that belong to the active profile.

        If no profile is active, all configured servers are returned. Unknown
        server names listed in a profile are ignored with a warning.
        """
        name = self.active_profile_name(profile_name)
        if not name:
            return list(self.mcp_servers)
        profile = self.find_profile(name)
        if profile is None:
            logging.getLogger("arc_llama.config").warning(
                "Profile %r not found; loading all MCP servers", name
            )
            return list(self.mcp_servers)
        allowed = set(profile.mcp_servers)
        found: dict[str, MCPServerConfig] = {}
        for server in self.mcp_servers:
            if server.name in allowed:
                found[server.name] = server
        for missing in allowed - set(found):
            logging.getLogger("arc_llama.config").warning(
                "Profile %r references unknown MCP server %r", name, missing
            )
        return [found[name] for name in profile.mcp_servers if name in found]

    def find_model(self, query: str) -> ModelConfig | None:
        """Match a user-supplied model id against name/display_name/aliases.

        Match is exact-name first, then substring-on-aliases, then case-insensitive
        substring on display_name and basename(path) — so the OpenAI request body's
        `model` field can be the GGUF filename, the short name, or a friendly alias.
        """
        if not query:
            return None
        for m in self.models:
            if m.name == query:
                return m
        for m in self.models:
            if query in m.aliases:
                return m
        ql = query.lower()
        for m in self.models:
            haystacks = [
                m.name.lower(),
                m.display_name.lower(),
                Path(m.path).name.lower(),
                *(a.lower() for a in m.aliases),
            ]
            if any(ql in h for h in haystacks):
                return m
        return None

    def with_spec_draft(self, model: ModelConfig) -> ModelConfig:
        """*model* with its registered ``spec_draft_name`` resolved into
        ``spec_draft_model``, or speculation off when that draft is missing.
        Launch and VRAM estimates share this one resolution."""
        name = (model.recipe or {}).get("spec_draft_name")
        if not name:
            return model
        draft = self.find_model(str(name))
        if draft is None or draft.name == model.name:
            return replace(model, recipe={**model.recipe, "spec_draft_model": None, "spec_type": None})
        return replace(model, recipe={**model.recipe, "spec_draft_model": draft.path})

    def model_llama_server(self, model: ModelConfig) -> str:
        """Resolve the selected executable using this model's PATH, without executing it."""
        import shutil

        command = str(Path(model.llama_server or self.paths.llama_server).expanduser())
        if Path(command).is_absolute() or Path(command).parent != Path("."):
            return command
        return shutil.which(command, path=model.env.get("PATH", os.environ.get("PATH", ""))) or command

    def find_gpu(self, pci_slot: str) -> GPUConfig | None:
        for g in self.gpus:
            if g.pci_slot == pci_slot:
                return g
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_toml_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "version": self.version,
            "server": {**asdict(self.server), **({"admin_token": self.file_admin_token} if self.admin_token_from_env else {})},
            "paths": asdict(self.paths),
            "tune": asdict(self.tune),
            "workload": asdict(self.workload),
            "agent": asdict(self.agent),
            "gpus": [asdict(g) for g in self.gpus],
            "models": [asdict(m) for m in self.models],
            "upstreams": [asdict(u) for u in self.upstreams],
            "mcp_servers": [asdict(s) for s in self.mcp_servers],
            "profiles": [asdict(p) for p in self.profiles],
        }
        if self.bline != BLineConfig():
            d["bline"] = asdict(self.bline)
        for upstream in d["upstreams"]:
            if not upstream.get("api_key"):
                upstream.pop("api_key", None)
        for model in d["models"]:
            if model.get("engine") == "llama_cpp":
                model.pop("engine", None)
            if not model.get("drafter_path"):
                model.pop("drafter_path", None)
            if not model.get("bline_preset"):
                model.pop("bline_preset", None)
            model.update(self.model_saved_settings.get(model["name"], {}))
        return _restore_unknown_keys(_strip_none(d), self.unknown_keys)

    def _config_version_state_path(self) -> Path:
        raw = getattr(self.paths, "state_dir", "") or ""
        base = Path(raw).expanduser() if raw else default_state_dir()
        return base / "config-version.json"

    def save(self, path: Path | None = None) -> Path:
        """Persist the config, atomically.

        Writing in place with ``open(path, "wb")`` truncates first, so any
        failure between that and the last byte -- a full disk, a kill, an
        exception raised while serialising -- left a truncated file behind.
        That is not a hypothetical corner: the surviving fragment is usually
        still *valid TOML*, so the next start loads it without complaint and
        the user silently comes up with no models, no GPUs and no admin token.
        A visible crash would be kinder than that.

        Write to a temporary file beside the target, fsync it, then rename
        over the original. Rename is atomic, so a reader either sees the whole
        old file or the whole new one and never a partial write. On Windows
        concurrent renames of the same target can collide; a per-path lock
        plus a small retry loop keeps multi-threaded saves reliable.

        The file carries ``server.admin_token``, so it is created 0600 and
        chmod'ed before the rename rather than after: it must never be
        briefly readable by other users under its final name.
        """
        path = path or default_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)

        # The directory holds the admin token too, so keep it private. Belt and
        # braces with the 0600 below: it survives the file's mode being lost.
        if os.name != "nt":
            try:
                os.chmod(path.parent, 0o700)
            except OSError:
                logging.getLogger("arc_llama.config").debug(
                    "could not chmod config directory", exc_info=True
                )

        # Same directory, so the rename stays on one filesystem and is atomic.
        # The random suffix keeps two writers from picking the same scratch
        # name; pid alone is not enough, since a single process can save from
        # more than one thread.
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")

        # Serialize concurrent saves targeting the same path. On Windows the
        # atomic-rename collision is visible as PermissionError; on POSIX it
        # is harmless but the lock still prevents temp-name starvation.
        key = str(path.resolve())
        lock = _save_locks.setdefault(key, threading.Lock())
        with lock:
            mine = self.to_toml_dict()
            state_file = self._config_version_state_path()
            current_version = _current_app_version()
            try:
                # Read under the same lock as the replace, including edits made
                # since load_config. A malformed file must not be overwritten.
                existed = path.exists()
                doc = tomlkit.parse(path.read_text(encoding="utf-8-sig")) if existed else tomlkit.document()
                _update_toml(doc, self._merge_with_disk(path, key, mine))
                with open(tmp, "w", encoding="utf-8", newline="") as f:
                    tomlkit.dump(doc, f)
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.chmod(tmp, 0o600)
                except OSError:
                    # Windows and some filesystems have limited chmod. Not fatal.
                    logging.getLogger("arc_llama.config").debug(
                        "could not chmod config temp file", exc_info=True
                    )
                if existed:
                    recorded = _read_last_saved_version(state_file, key)
                    if recorded != current_version:
                        _backup_config_file(path, recorded or "unknown")
                # Windows can briefly deny the rename when another handle is
                # closing; a short retry absorbs the race without weakening
                # atomicity.
                if os.name == "nt":
                    deadline = time.monotonic() + 0.5
                    while True:
                        try:
                            os.replace(tmp, path)
                            break
                        except PermissionError:
                            if time.monotonic() > deadline:
                                raise
                            time.sleep(0.01)
                else:
                    os.replace(tmp, path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            self.disk_base, self.disk_path = copy.deepcopy(mine), key
            _write_last_saved_version(state_file, key, current_version)

        # Best-effort durability for the rename itself. POSIX only: opening a
        # directory for fsync is not permitted on Windows.
        if os.name != "nt":
            try:
                dir_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                logging.getLogger("arc_llama.config").debug(
                    "could not fsync config directory", exc_info=True
                )
        return path

    def _merge_with_disk(self, path: Path, key: str, mine: dict[str, Any]) -> dict[str, Any]:
        """Fold edits made to the file since this object read or wrote it into ``mine``.

        A long-running server holds the config it loaded at startup. Saving
        that copy as-is wiped anything changed in the file since: a
        ``scan_paths`` entry added by hand, a model added by ``arc-llama
        scan``. Merge three ways instead: a value this object did not change
        takes the file's current value; one it changed keeps its own.

        A file that parses but isn't a valid config raises ConfigError, so a
        half-finished hand edit is left alone.
        """
        if self.disk_base is None or self.disk_path != key or not path.exists():
            return mine
        theirs = _strip_none(read_config_file(path))  # migration can leave None, which TOML cannot hold
        return _merge3(self.disk_base, mine, theirs, top=True)

    def refresh_paths_from_disk(self, path: Path | None = None) -> None:
        """Adopt ``[paths]`` edits made to the file since it was loaded or saved.

        ``POST /admin/scan`` calls this so a directory added to ``scan_paths``
        by hand is walked without restarting the server.
        """
        path = path or default_config_path()
        try:
            on_disk = _strip_none(read_config_file(path))["paths"]
        except (OSError, ConfigError):
            return  # saving reports a broken file; walk what this process holds
        fresh = PathsConfig(**_filter_fields(PathsConfig, on_disk))
        same_file = self.disk_base is not None and self.disk_path == str(path.resolve())
        base = self.disk_base.setdefault("paths", {}) if same_file and self.disk_base is not None else None
        for f in fields(PathsConfig):
            if f.name not in on_disk:
                continue
            if base is not None and on_disk[f.name] == base.get(f.name, _MISSING):
                continue  # unchanged in the file: keep what this process holds
            setattr(self.paths, f.name, getattr(fresh, f.name))
            if base is not None:
                base[f.name] = copy.deepcopy(on_disk[f.name])


_MISSING = object()


def _merge3(base: dict[str, Any], mine: dict[str, Any], theirs: dict[str, Any], *, top: bool = False) -> dict[str, Any]:
    """Three-way merge of TOML tables. Each side keeps its own changes; ours wins a conflict.

    A key missing from the file is kept: it may never have been written
    (defaults are filled in at load), so its absence is not a deletion.
    """
    out: dict[str, Any] = {}
    for k in [*mine, *(k for k in theirs if k not in mine)]:
        b, m, t = base.get(k, _MISSING), mine.get(k, _MISSING), theirs.get(k, _MISSING)
        if m is _MISSING:
            if b is _MISSING:
                out[k] = t  # added to the file
            continue  # removed here
        if t is _MISSING:
            out[k] = m
        elif isinstance(m, dict) and isinstance(t, dict):
            out[k] = _merge3(b if isinstance(b, dict) else {}, m, t)
        elif top and k in _ENTRY_KEYS and isinstance(m, list) and isinstance(t, list):
            out[k] = _merge_entries(_ENTRY_KEYS[k], b if isinstance(b, list) else [], m, t)
        else:
            out[k] = t if m == b else m
    return out


def _merge_entries(key: str, base: list[Any], mine: list[Any], theirs: list[Any]) -> list[Any]:
    """Merge a list of tables (models, gpus, ...) entry by entry, matched on ``key``."""

    def by_id(entries: list[Any]) -> dict[str, dict[str, Any]]:
        return {ident: e for e in entries if isinstance(e, dict) and (ident := _entry_id(e, key))}

    b, t = by_id(base), by_id(theirs)
    out: list[Any] = []
    for entry in mine:
        ident = _entry_id(entry, key) if isinstance(entry, dict) else ""
        if not ident:
            out.append(entry)
        elif ident in t:
            out.append(_merge3(b.get(ident, {}), entry, t[ident]))
        elif ident not in b or b[ident] != entry:
            out.append(entry)  # added here, or changed here after the file dropped it
        # else: removed from the file and untouched here, so stay removed
    mine_ids = by_id(mine)
    out.extend(e for ident, e in t.items() if ident not in mine_ids and ident not in b)
    return out


def _update_toml(target: Any, values: dict[str, Any]) -> None:
    """Update values in place, retaining existing TOML trivia and key order."""
    for key in list(target):
        if key not in values:
            del target[key]
    for key, value in values.items():
        old = target.get(key)
        if isinstance(value, dict) and isinstance(old, dict):
            _update_toml(old, value)
        elif key in _ENTRY_KEYS and isinstance(value, list) and isinstance(old, tomlkit.items.AoT):
            identity = _ENTRY_KEYS[key]
            entries = {_entry_id(entry, identity): entry for entry in old}
            updated = tomlkit.aot()
            for entry in value:
                table = entries.pop(_entry_id(entry, identity), None) or tomlkit.table()
                _update_toml(table, entry)
                updated.append(table)
            target[key] = updated
        elif old != value:
            target[key] = value


def _strip_none(obj: Any) -> Any:
    """Recursively remove dict keys whose value is None.

    TOML has no null type, so None values cannot be serialized. This is applied
    to the whole config tree before persistence.
    """
    if isinstance(obj, dict):
        return {k: _strip_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_strip_none(v) for v in obj]
    return obj


def _filter_fields(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    """Return only the keys recognised by ``cls``, warning about extras.

    Keeps forward-compatible loading: a config written by a newer
    arc-llama may contain fields this version does not know about.
    """
    known = {f.name for f in fields(cls)}
    filtered: dict[str, Any] = {}
    for k, v in raw.items():
        if k in known:
            filtered[k] = v
        else:
            logging.getLogger("arc_llama.config").warning(
                "Unknown config key %r in %s (written by a newer arc-llama?); "
                "this version does not use it but keeps it when saving",
                k,
                cls.__name__,
            )
    return filtered


# List sections and the field that identifies an entry across a load/save cycle.
_ENTRY_KEYS = {
    "gpus": "pci_slot",
    "models": "name",
    "upstreams": "name",
    "mcp_servers": "name",
    "profiles": "name",
}


def _entry_id(entry: dict[str, Any], key: str) -> str:
    """An upstream may have no name; its address tells it apart then."""
    return str(entry.get(key) or (key == "name" and entry.get("url")) or "")


_SECTION_CLASSES: dict[str, type] = {}  # filled after the dataclasses below exist


def _unknown_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """Collect keys this version does not understand, so ``save`` can write them back.

    Rolling back to an older arc-llama used to cost settings: the older version
    ignored keys added later and dropped them the next time it saved. Keeping
    them here means a newer config survives being edited by this version, and a
    later upgrade finds its settings intact. List entries are matched by their
    identifying field, so a removed or renamed entry takes its extras with it.
    """
    known_top = {f.name for f in fields(Config)}
    kept: dict[str, Any] = {"top": {k: v for k, v in raw.items() if k not in known_top}}
    for section in ("server", "paths", "tune", "workload", "agent"):
        values = raw.get(section)
        if isinstance(values, dict):
            known = {f.name for f in fields(_SECTION_CLASSES[section])}
            extra = {k: v for k, v in values.items() if k not in known}
            if extra:
                kept[section] = extra
    for section, key in _ENTRY_KEYS.items():
        known = {f.name for f in fields(_SECTION_CLASSES[section])}
        by_id: dict[str, dict[str, Any]] = {}
        for entry in raw.get(section) or []:
            if not isinstance(entry, dict) or not _entry_id(entry, key):
                continue
            extra = {k: v for k, v in entry.items() if k not in known}
            if extra:
                by_id[_entry_id(entry, key)] = extra
        if by_id:
            kept[section] = by_id
    if not kept["top"]:
        del kept["top"]
    return kept


def _restore_unknown_keys(d: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
    """Merge preserved unknown keys into a TOML dict; current values always win."""
    for k, v in kept.get("top", {}).items():
        d.setdefault(k, v)
    for section in ("server", "paths", "tune", "workload", "agent", "bline"):
        for k, v in kept.get(section, {}).items():
            d.setdefault(section, {}).setdefault(k, v)
    for section, key in _ENTRY_KEYS.items():
        extras = kept.get(section)
        if not extras:
            continue
        for entry in d.get(section, []):
            for k, v in extras.get(_entry_id(entry, key), {}).items():
                entry.setdefault(k, v)
    return d


_SECTION_CLASSES.update(
    server=ServerConfig,
    paths=PathsConfig,
    tune=TuneConfig,
    workload=WorkloadConfig,
    agent=AgentConfig,
    bline=BLineConfig,
    gpus=GPUConfig,
    models=ModelConfig,
    upstreams=UpstreamConfig,
    mcp_servers=MCPServerConfig,
    profiles=ProfileConfig,
)


_TABLE_SECTIONS = ("server", "paths", "tune", "workload", "agent", "bline")
_ARRAY_SECTIONS = ("gpus", "models", "upstreams", "mcp_servers", "profiles")


def _check_section_types(raw: dict[str, Any]) -> None:
    if not isinstance(raw, dict):
        raise ValueError("config root must be a table")
    for section in _TABLE_SECTIONS:
        if not isinstance(raw.get(section, {}), dict):
            raise ValueError(f"config '{section}' must be a table")
    for section in _ARRAY_SECTIONS:
        value = raw.get(section, [])
        if not isinstance(value, list):
            raise ValueError(f"config '{section}' must be an array")
        for idx, entry in enumerate(value, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f"config '{section}' entry #{idx} must be a table")


def _parse_version(raw_version: Any) -> int:
    if isinstance(raw_version, bool) or not isinstance(raw_version, (int, str)):
        raise ValueError("config 'version' must be an integer")
    try:
        return int(raw_version)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("config 'version' must be an integer") from exc


def migrate_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Bump an on-disk config dict to the current schema version.

    Applies field-level migrations so older configs (0.1 → 0.2 → 0.3) pick up
    new defaults without losing user edits.
    """
    if not isinstance(raw, dict):
        raise ValueError("config root must be a table")
    version = _parse_version(raw.get("version", 1))
    if version > CONFIG_VERSION:
        raise ValueError(
            f"config version {version} is newer than the supported version "
            f"{CONFIG_VERSION}; upgrade arc-llama"
        )

    _check_section_types(raw)

    # Ensure all top-level sections exist so downstream code can assume them.
    for section in _TABLE_SECTIONS:
        if section != "bline":
            raw.setdefault(section, {})
    for section in _ARRAY_SECTIONS:
        raw.setdefault(section, [])

    # 0.2 → 0.3: GPU backend field (SYCL vs Vulkan). Default to SYCL to match
    # pre-0.3 behaviour, but log so the user knows they can set it explicitly.
    for gpu in raw.get("gpus", []):
        if not isinstance(gpu, dict):
            continue
        if "backend" not in gpu:
            gpu["backend"] = Backend.SYCL.value
            logging.getLogger("arc_llama.config").warning(
                "GPU %s is missing the 'backend' field; defaulting to '%s'. "
                "Set it to '%s' if you are using a Vulkan llama-server build.",
                gpu.get("pci_slot", "?"),
                Backend.SYCL.value,
                Backend.VULKAN.value,
            )

    # 0.3: agent settings default to a server-side project root of ".".
    agent = raw.get("agent", {})
    if "root" not in agent:
        agent["root"] = "."
    if "profile" not in agent:
        agent["profile"] = None

    # Ensure newer server fields exist with safe defaults.
    server = raw.get("server", {})
    if "admin_token" not in server:
        server["admin_token"] = None
    if "switch_drain_seconds" not in server:
        server["switch_drain_seconds"] = 30.0
    if "switch_interrupt_policy" not in server:
        server["switch_interrupt_policy"] = "reject_new"

    # Ensure model defaults that were introduced across releases.
    for model in raw.get("models", []):
        if not isinstance(model, dict):
            continue
        if "kv_class" not in model:
            model["kv_class"] = "default"
        if "display_name" not in model:
            model["display_name"] = ""
        if "aliases" not in model:
            model["aliases"] = []

    raw["version"] = CONFIG_VERSION
    return raw


def validate_config(raw: dict[str, Any]) -> None:
    """Basic structural validation for a loaded config dict."""
    if not isinstance(raw, dict):
        raise ValueError("config root must be a table")
    raw_version = raw.get("version")
    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
        raise ValueError("config 'version' must be an integer")
    _check_section_types(raw)


def _resolve_admin_token(cfg: Config, path: Path, *, persist: bool) -> None:
    """Fill in cfg.server.admin_token so admin/auto_confirm auth is never a no-op.

    ARC_LLAMA_ADMIN_TOKEN always wins and is never written to disk (so it can
    be overridden per-invocation, e.g. in containers). Otherwise, if no token
    is configured yet, generate one and persist it so it survives restarts --
    admin endpoints and `auto_confirm` agent runs would otherwise be
    unauthenticated by default.
    """
    env_token = os.environ.get("ARC_LLAMA_ADMIN_TOKEN")
    if env_token:
        if not cfg.admin_token_from_env:
            cfg.file_admin_token = cfg.server.admin_token
            cfg.admin_token_from_env = True
        cfg.server.admin_token = env_token
        return
    if cfg.server.admin_token:
        return
    cfg.server.admin_token = secrets.token_urlsafe(32)
    if not persist:
        # Callers pass persist=False when no config file exists yet. The old
        # message claimed the token was "saved to <path>" on this branch too,
        # sending users hunting for a file that was never written -- and hiding
        # that the token rotates on every restart until one is configured.
        # Debug only: read-only commands (list, doctor) hit this on every
        # fresh machine, and `serve` states the token's lifetime itself.
        logging.getLogger("arc_llama.config").debug(
            "No admin_token was configured -- generated an in-memory one for "
            "this run only (no config file exists at %s, so nothing was "
            "saved). Admin endpoints and auto_confirm agent runs require an "
            "'Authorization: Bearer <token>' header, and the token changes on "
            "every restart until one is persisted. Set ARC_LLAMA_ADMIN_TOKEN "
            "or create a config to pin it.",
            path,
        )
        return
    try:
        cfg.save(path)
    except OSError as exc:
        logging.getLogger("arc_llama.config").warning(
            "No admin_token was configured -- generated one but could not "
            "save it to %s: %s. The token is in-memory only for this run; "
            "admin endpoints and auto_confirm agent runs will use a new "
            "token after restart. Set ARC_LLAMA_ADMIN_TOKEN to use your "
            "own token without persisting it to disk.",
            path,
            exc,
        )
        return
    logging.getLogger("arc_llama.config").warning(
        "No admin_token was configured -- generated one and saved it to %s. "
        "Admin endpoints and auto_confirm agent runs now require an "
        "'Authorization: Bearer <token>' header. Set ARC_LLAMA_ADMIN_TOKEN "
        "to use your own token without persisting it to disk.",
        path,
    )


class ConfigError(ValueError):
    """config.toml exists but can't be read; the message says how to fix it."""


def _entry_label(section: str, entry: dict[str, Any], index: int) -> str:
    key = _ENTRY_KEYS.get(section)
    ident = entry.get(key) if key else None
    if isinstance(ident, str) and ident.strip():
        return f"[[{section}]] entry '{ident}'"
    return f"[[{section}]] entry #{index}"


def _build_dataclass(cls: type[Any], raw_dict: Any, section_label: str, path: Path) -> Any:
    if not isinstance(raw_dict, dict):
        raise ConfigError(
            f"Config at {path} is broken: {section_label} must be a table. Fix that line, "
            "or delete the file and run `arc-llama init`."
        )
    filtered = _filter_fields(cls, raw_dict)
    missing = [
        f.name
        for f in fields(cls)
        if f.default is MISSING and f.default_factory is MISSING and f.name not in filtered
    ]
    if missing:
        raise ConfigError(
            f"Config at {path} is broken: {section_label} is missing required field(s): "
            f"{', '.join(missing)}. Fix that line, or delete the file and run `arc-llama init`."
        )
    try:
        return cls(**filtered)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"Config at {path} is broken in {section_label}: {exc}. Fix that line, "
            "or delete the file and run `arc-llama init`."
        ) from exc


def read_config_file(path: Path) -> dict[str, Any]:
    """Parse, migrate and check config.toml, tolerating a UTF-8 BOM.

    Windows editors (Notepad, PowerShell's Set-Content) often save UTF-8 with
    a byte-order mark, which TOML parsers reject as a stray character.
    """
    try:
        raw = _toml_loads(path.read_bytes().decode("utf-8-sig"))
        raw = migrate_config(raw)
        validate_config(raw)
    except UnicodeDecodeError as exc:
        raise ConfigError(
            f"Config at {path} isn't UTF-8 text ({exc.reason}). Save it as UTF-8, "
            "or delete it and run `arc-llama init`."
        ) from exc
    except (ValueError, TypeError) as exc:
        raise ConfigError(
            f"Config at {path} is broken: {exc}. Fix that line, or delete the file "
            "and run `arc-llama init`."
        ) from exc
    return raw


def load_config(path: Path | None = None) -> Config:
    path = path or default_config_path()
    if not path.exists():
        cfg = Config()
        _resolve_admin_token(cfg, path, persist=False)
        return cfg
    raw = read_config_file(path)
    unknown = _unknown_keys(raw)
    top = _filter_fields(Config, raw)
    cfg = Config(
        version=int(top.get("version", CONFIG_VERSION)),
        server=_build_dataclass(ServerConfig, top.get("server", {}), "[server]", path),
        paths=_build_dataclass(PathsConfig, top.get("paths", {}), "[paths]", path),
        tune=_build_dataclass(TuneConfig, top.get("tune", {}), "[tune]", path),
        workload=_build_dataclass(WorkloadConfig, top.get("workload", {}), "[workload]", path),
        agent=_build_dataclass(AgentConfig, top.get("agent", {}), "[agent]", path),
        bline=_build_dataclass(BLineConfig, top.get("bline", {}), "[bline]", path),
        gpus=[
            _build_dataclass(GPUConfig, g, _entry_label("gpus", g, i), path)
            for i, g in enumerate(top.get("gpus", []), start=1)
        ],
        models=[
            _build_dataclass(ModelConfig, m, _entry_label("models", m, i), path)
            for i, m in enumerate(top.get("models", []), start=1)
        ],
        upstreams=[
            _build_dataclass(UpstreamConfig, u, _entry_label("upstreams", u, i), path)
            for i, u in enumerate(top.get("upstreams", []), start=1)
        ],
        mcp_servers=[
            _build_dataclass(MCPServerConfig, s, _entry_label("mcp_servers", s, i), path)
            for i, s in enumerate(top.get("mcp_servers", []), start=1)
        ],
        profiles=[
            _build_dataclass(ProfileConfig, p, _entry_label("profiles", p, i), path)
            for i, p in enumerate(top.get("profiles", []), start=1)
        ],
        unknown_keys=unknown,
    )
    cfg.disk_base, cfg.disk_path = cfg.to_toml_dict(), str(path.resolve())
    _resolve_admin_token(cfg, path, persist=True)
    return cfg


def init_config_from_detection(detected_gpus, llama_server_path: str | None = None) -> Config:
    """Build a fresh Config from a detect.detect_gpus() result."""
    cfg = Config()
    if llama_server_path:
        cfg.paths.llama_server = llama_server_path
    candidates: list[tuple[int, int]] = []
    for index, g in enumerate(detected_gpus):
        arch = Arch(g.arch) if isinstance(g.arch, str) else g.arch
        raw_did = getattr(g, "device_id", None)
        gc = GPUConfig(
            pci_slot=g.pci_slot,
            sycl_index=g.sycl_index_hint,
            arch=arch.value if hasattr(arch, "value") else str(arch),
            vram_mb=g.vram_mb,
            enabled=False,
            name=g.name,
            backend=Backend.SYCL.value,
            device_id=raw_did if isinstance(raw_did, int) and not isinstance(raw_did, bool) else None,
        )
        cfg.gpus.append(gc)
        if arch in (Arch.BATTLEMAGE, Arch.ALCHEMIST) and gc.vram_mb:
            candidates.append((index, gc.vram_mb))
    # Prefer the highest-VRAM Battlemage / Alchemist as the default GPU; ties go to the first slot.
    if candidates:
        best_index, _ = max(candidates, key=lambda pair: pair[1])
        cfg.gpus[best_index].enabled = True
    elif cfg.gpus:
        cfg.gpus[0].enabled = True
    return cfg
