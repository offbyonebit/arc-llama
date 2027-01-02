"""Safe llama.cpp runtime updates: install beside, verify, then switch.

``arc-llama install-runtime`` replaces the configured binary as soon as it is
downloaded. When upstream llama.cpp renames or removes a flag (0.9.1 shipped
because ``--no-mmap`` disappeared), that leaves every registered model
unable to start. ``update_runtime`` instead:

1. installs the candidate next to the current runtime without touching the
   config;
2. checks that the candidate's ``--help`` lists every capability the
   registered recipes rely on;
3. optionally runs a canary: starts one registered model on the candidate,
   asks for a few tokens, and stops it;
4. switches ``paths.llama_server`` only when every check passes, recording
   the previous binary so ``rollback_runtime`` can restore it.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import re
import shutil
import socket
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arc_llama.config import Config, ModelConfig
from arc_llama.server_caps import ServerCaps, probe_server_caps

log = logging.getLogger("arc_llama.runtime_update")

HISTORY_FILE = "history.json"
_HISTORY_LIMIT = 10
CANARY_PROMPT = "Reply with the single word OK."


@dataclass
class CanaryResult:
    ok: bool
    detail: str
    model: str | None = None
    seconds: float | None = None


@dataclass
class UpdateResult:
    status: str
    """``switched``, ``up_to_date``, ``rejected``, or ``dry_run``."""
    previous: str
    candidate: str | None = None
    tag: str | None = None
    problems: list[str] = field(default_factory=list)
    canary: CanaryResult | None = None

    @property
    def switched(self) -> bool:
        return self.status == "switched"


class RuntimeRemoveError(RuntimeError):
    """Raised when a runtime cannot be removed safely."""


def _runtime_root(cfg: Config) -> Path:
    return Path(cfg.paths.state_dir).expanduser() / "runtime"


def _physical_runtime_path(binary: str) -> Path:
    return Path(shutil.which(binary) or binary).expanduser().resolve()


def _read_marker(folder: Path) -> dict[str, Any] | None:
    marker_path = folder / ".arc-llama-runtime.json"
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def runtime_install_dir(path: Path, root: Path) -> Path | None:
    """Return the direct child folder under *root* managed by Arc Llama, or None."""
    try:
        root_resolved = root.resolve()
        target_resolved = path.resolve()
        rel = target_resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    if not rel.parts:
        return None
    top = rel.parts[0]
    if top.startswith("."):
        return None
    candidate = root_resolved / top
    if not candidate.is_dir() or candidate.is_symlink():
        return None
    if _read_marker(candidate) is None:
        return None
    return candidate


def dir_size_bytes(path: Path) -> int:
    """Sum regular file sizes beneath *path* without following symlinks."""
    total = 0
    if not path.is_dir():
        try:
            return path.stat().st_size if path.is_file() else 0
        except OSError:
            return 0
    for entry in path.rglob("*"):
        try:
            if not entry.is_symlink() and entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def format_size(size_bytes: int | None) -> str:
    """Format a byte count for CLI display."""
    if size_bytes is None:
        return "unknown"
    if size_bytes >= 1024**3:
        return f"{size_bytes / 1024**3:.1f} GB"
    if size_bytes >= 1024**2:
        return f"{size_bytes / 1024**2:.0f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_bytes} B"


def _local_server_url(cfg: Config) -> str:
    host = (cfg.server.host or "127.0.0.1").strip()
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{cfg.server.port}"


def running_server_runtime(cfg: Config, *, timeout: float = 2.0) -> str | None:
    """Ask a running Arc Llama server which llama-server binary it currently uses."""
    import httpx

    from arc_llama.http_client import sync_http_client

    url = _local_server_url(cfg)
    headers = {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
    try:
        with sync_http_client(base_url=url, timeout=timeout) as client:
            resp = client.get("/admin/runtime/history", headers=headers)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        # Nothing is listening. Windows takes about 2 seconds to refuse, so it can look like a
        # timeout. A busy server still connects, because the system accepts for it.
        return None
    except httpx.HTTPError as exc:
        # A busy server still uses its runtime, so silence is not a yes.
        raise RuntimeRemoveError(
            f"A server is on this port but did not answer in time ({type(exc).__name__}). "
            "Try again, or stop it before removing runtimes."
        ) from exc
    if resp.status_code in (401, 403):
        raise RuntimeRemoveError(
            "A server is running on this port, but its admin token did not match; "
            "stop it or check server.admin_token before removing runtimes."
        )
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    current = data.get("current") if isinstance(data, dict) else None
    path = current.get("path") if isinstance(current, dict) else None
    return path if isinstance(path, str) and path else None


def _rollback_target_path(cfg: Config, entries: list[dict[str, Any]], current_path: Path) -> Path | None:
    for entry in reversed(entries):
        raw = entry.get("previous")
        if not isinstance(raw, str) or not raw:
            continue
        if raw == "llama-server" or Path(raw).expanduser().exists():
            path = _physical_runtime_path(raw)
            if path != current_path and path.is_file():
                return path
            break
    return None


def protected_runtimes(
    cfg: Config,
    *,
    running_server_path: str | None = None,
    extra_configs: list[Config] | None = None,
) -> dict[Path, list[str]]:
    """Map resolved binary paths and managed install folders to keep reasons."""
    root = _runtime_root(cfg)
    protected: dict[Path, list[str]] = {}

    def mark(raw: str | None, reason: str) -> None:
        if not raw:
            return
        try:
            phys = _physical_runtime_path(raw)
        except OSError:
            return
        keys = [phys]
        install_dir = runtime_install_dir(phys, root)
        if install_dir is not None and install_dir != phys:
            keys.append(install_dir)
        for key in keys:
            reasons = protected.setdefault(key, [])
            if reason not in reasons:
                reasons.append(reason)

    configs = [cfg, *(extra_configs or [])]
    for item in configs:
        mark(item.paths.llama_server, "current")
        for model in item.models:
            if model.llama_server:
                mark(model.llama_server, f"used by model {model.name}")
    current_path = _physical_runtime_path(cfg.paths.llama_server)
    rollback_path = _rollback_target_path(cfg, read_history(cfg), current_path)
    if rollback_path is not None:
        mark(str(rollback_path), "rollback")
    if running_server_path:
        mark(running_server_path, "running server")
    return protected


def _remove_install_dir(install_dir: Path) -> None:
    """Remove a managed runtime folder without leaving it half-deleted on error.

    Renames the folder aside first so a locked DLL/EXE on Windows fails before
    any file inside is deleted; if deletion still fails, renames it back.
    """
    trash_dir = install_dir.parent / f".{install_dir.name}.removing-{uuid.uuid4().hex[:8]}"
    try:
        install_dir.rename(trash_dir)
    except OSError as exc:
        raise RuntimeRemoveError(
            f"Could not remove {install_dir.name}: a file is in use or access was denied "
            f"({exc}). Stop Arc Llama and any running llama-server, then try again."
        ) from exc
    try:
        shutil.rmtree(trash_dir)
    except OSError as exc:
        try:
            if not install_dir.exists():
                trash_dir.rename(install_dir)
        except OSError:
            pass
        raise RuntimeRemoveError(
            f"Could not finish removing {install_dir.name}: a file is in use or access was denied "
            f"({exc}). Stop Arc Llama and any running llama-server, then try again."
        ) from exc


def remove_runtime(
    cfg: Config,
    path_or_dir: str | Path,
    *,
    running_server_path: str | None = None,
    extra_configs: list[Config] | None = None,
) -> dict[str, Any]:
    """Safely remove one Arc Llama-managed runtime folder if not protected."""
    root = _runtime_root(cfg)
    target = _physical_runtime_path(str(path_or_dir))
    install_dir = runtime_install_dir(target, root)
    if install_dir is None:
        raise RuntimeRemoveError(
            "Only Arc Llama-managed runtimes inside the runtime folder can be removed."
        )
    protected = protected_runtimes(
        cfg, running_server_path=running_server_path, extra_configs=extra_configs
    )
    reasons = protected.get(install_dir) or protected.get(target)
    if reasons:
        raise RuntimeRemoveError(
            f"Cannot remove {install_dir.name}: it is kept because it is {', '.join(reasons)}."
        )
    marker = _read_marker(install_dir) or {}
    tag = str(marker.get("tag") or install_dir.name)
    size_bytes = dir_size_bytes(install_dir)
    _remove_install_dir(install_dir)
    return {"removed": str(install_dir), "tag": tag, "size_bytes": size_bytes}


def clean_runtimes(
    cfg: Config,
    *,
    running_server_path: str | None = None,
    extra_configs: list[Config] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove unused Arc Llama-managed runtime folders while keeping protected ones."""
    root = _runtime_root(cfg)
    removed: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    freed_bytes = 0
    if not root.is_dir():
        return {"removed": removed, "kept": kept, "failed": failed, "freed_bytes": freed_bytes}
    protected = protected_runtimes(
        cfg, running_server_path=running_server_path, extra_configs=extra_configs
    )
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.is_symlink() or entry.name.startswith("."):
            continue
        marker = _read_marker(entry)
        if marker is None:
            continue
        resolved = entry.resolve()
        tag = str(marker.get("tag") or entry.name)
        size_bytes = dir_size_bytes(resolved)
        reasons = protected.get(resolved)
        if reasons:
            kept.append({"path": str(resolved), "tag": tag, "size_bytes": size_bytes, "reasons": reasons})
            continue
        if dry_run:
            removed.append({"path": str(resolved), "tag": tag, "size_bytes": size_bytes})
            freed_bytes += size_bytes
            continue
        try:
            _remove_install_dir(resolved)
        except RuntimeRemoveError as exc:
            failed.append({"path": str(resolved), "tag": tag, "error": str(exc)})
            continue
        removed.append({"path": str(resolved), "tag": tag, "size_bytes": size_bytes})
        freed_bytes += size_bytes
    return {"removed": removed, "kept": kept, "failed": failed, "freed_bytes": freed_bytes}


def _history_path(cfg: Config) -> Path:
    return _runtime_root(cfg) / HISTORY_FILE


def read_history(cfg: Config) -> list[dict[str, Any]]:
    try:
        data = json.loads(_history_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def runtime_history(
    cfg: Config,
    *,
    running_server_path: str | None = None,
    extra_configs: list[Config] | None = None,
) -> dict[str, Any]:
    """Describe retained files without executing them or fetching releases."""
    entries = read_history(cfg)
    root = _runtime_root(cfg)
    protected = protected_runtimes(
        cfg, running_server_path=running_server_path, extra_configs=extra_configs
    )

    recorded = {}
    candidates = {_physical_runtime_path(cfg.paths.llama_server)}
    for entry in entries:
        for key in ("previous", "installed"):
            if isinstance(entry.get(key), str) and entry[key]:
                candidates.add(_physical_runtime_path(entry[key]))
        stamp = entry.get("at")
        if (isinstance(entry.get("installed"), str) and entry["installed"]
                and isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp)):
            recorded[_physical_runtime_path(entry["installed"])] = (entry.get("tag"), stamp)
    try:
        for name in ("llama-server", "llama-server.exe"):
            candidates.update(path.resolve() for path in root.rglob(name)
                              if not any(part.startswith(".") for part in path.relative_to(root).parts))
    except OSError:
        pass

    def describe(path: Path) -> dict[str, Any]:
        tag, stamp = recorded.get(path, (None, None))
        source = "update history" if stamp is not None else None
        for folder in list(path.parents)[:4]:
            marker = folder / ".arc-llama-runtime.json"
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                tag = tag or data.get("tag")
                if stamp is None:
                    stamp, source = marker.stat().st_mtime, "install marker timestamp"
                break
            except (OSError, ValueError):
                continue
        install_dir = runtime_install_dir(path, root)
        if install_dir is not None:
            size_bytes: int | None = dir_size_bytes(install_dir)
        elif path.is_file():
            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = None
        else:
            size_bytes = None
        reasons = protected.get(install_dir) if install_dir is not None else protected.get(path)
        if install_dir is None:
            removable = False
            keep_reason: str | None = ", ".join(reasons) if reasons else "outside Arc Llama runtime folder"
        elif reasons:
            removable = False
            keep_reason = ", ".join(reasons)
        else:
            removable = True
            keep_reason = None
        return {
            "path": str(path),
            "build": tag if isinstance(tag, str) and tag else "Unknown build",
            "installed_at": stamp,
            "date_source": source,
            "available": path.is_file(),
            "size_bytes": size_bytes,
            "removable": removable,
            "keep_reason": keep_reason,
        }

    current_path = _physical_runtime_path(cfg.paths.llama_server)
    rows = {path: describe(path) for path in candidates if path == current_path or path.is_file()}
    previous = None
    # Match rollback_runtime's stack selection, including its PATH fallback.
    previous_path = _rollback_target_path(cfg, entries, current_path)
    if previous_path is not None:
        previous = rows.get(previous_path) or describe(previous_path)
    builds = sorted(rows.values(), key=lambda row: (row["path"] != str(current_path),
                                                   -(row["installed_at"] or 0), row["path"]))
    return {"current": rows[current_path], "previous": previous, "builds": builds}


def _write_history(cfg: Config, history: list[dict[str, Any]]) -> None:
    path = _history_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history[-_HISTORY_LIMIT:], indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def required_capabilities(cfg: Config) -> dict[str, list[str]]:
    """Map each capability the registered recipes need to the models needing it."""
    needs: dict[str, list[str]] = {}

    def need(cap: str, model: ModelConfig) -> None:
        needs.setdefault(cap, []).append(model.name)

    for model in cfg.models:
        if model.llama_server:
            continue
        recipe = model.recipe or {}
        if recipe.get("mmproj"):
            need("supports_mmproj", model)
        if recipe.get("reranking"):
            need("supports_reranking", model)
        if recipe.get("tensor_split"):
            need("supports_tensor_split", model)
        if recipe.get("spec_type"):
            need("supports_speculative", model)
        if recipe.get("spec_draft_model") or recipe.get("spec_draft_name"):
            need("supports_draft_model", model)
        if recipe.get("flash_attn") in ("on", "off", "auto"):
            need("supports_flash_attn", model)
    return needs


_CAPABILITY_LABELS = {
    "supports_mmproj": "--mmproj (vision projectors)",
    "supports_reranking": "--reranking",
    "supports_tensor_split": "--tensor-split",
    "supports_speculative": "--spec-type (speculative decoding)",
    "supports_draft_model": "--spec-draft-model",
    "supports_flash_attn": "--flash-attn",
}


def capability_problems(caps: ServerCaps, cfg: Config) -> list[str]:
    """Human-readable reasons the candidate cannot serve the current recipes."""
    if not caps.probed:
        return ["the candidate's --help did not run, so its flags could not be checked"]
    problems = []
    for cap, models in sorted(required_capabilities(cfg).items()):
        if not getattr(caps, cap, False):
            shown = ", ".join(sorted(models)[:4]) + (" ..." if len(models) > 4 else "")
            problems.append(f"missing {_CAPABILITY_LABELS.get(cap, cap)}, used by {shown}")
    return problems


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def pick_canary_model(cfg: Config, name: str | None = None) -> ModelConfig | None:
    """The named model, or the smallest registered model whose file exists."""
    if name:
        return cfg.find_model(name)
    present = []
    for model in cfg.models:
        if model.llama_server or model.engine != "llama_cpp":
            continue
        try:
            present.append((Path(model.path).stat().st_size, model.name, model))
        except OSError:
            continue
    if not present:
        return None
    return min(present, key=lambda item: (item[0], item[1]))[2]


# Conservative read speed for canary load budget; slowest measured drive was ~95 MB/s.
CANARY_MIN_READ_MB_S = 50


def _canary_load_timeout(cfg: Config, model: ModelConfig) -> float:
    """Compute the default canary wait_ready budget: base + model size / CANARY_MIN_READ_MB_S.

    Counts every shard of a split GGUF model via gguf_shards(). Falls back to
    cfg.server.model_load_seconds if any shard's size cannot be read.
    """
    from arc_llama.gguf_meta import gguf_shards

    base = float(cfg.server.model_load_seconds)
    try:
        shards = gguf_shards(Path(model.path).expanduser())
        total_bytes = sum(shard.stat().st_size for shard in shards)
    except OSError:
        return base
    return base + total_bytes / (CANARY_MIN_READ_MB_S * 1024 * 1024)


async def run_canary(
    cfg: Config, binary: Path, model: ModelConfig, *, timeout: float | None = None
) -> CanaryResult:
    """Start ``model`` on ``binary`` at a scratch port and request a few tokens.

    The canary never uses the model's registered port and never touches the
    running service. It honours the single-resident lock, so it refuses to
    start (rather than competing for VRAM) while ``arc-llama serve`` has a
    model loaded. A new runtime compiles its GPU kernels on this first load,
    so without an explicit ``timeout`` it gets ``server.model_load_seconds``
    plus extra time for reading all model shards at ``CANARY_MIN_READ_MB_S``.
    """
    from arc_llama.launcher import LlamaServer, build_plan

    gpu = cfg.find_gpu(model.gpu_pci_slot)
    if gpu is None:
        return CanaryResult(False, f"model {model.name} references an unknown GPU", model.name)
    trial_cfg = copy.deepcopy(cfg)
    trial_cfg.paths.llama_server = str(binary)
    trial_model = copy.deepcopy(model)
    trial_model.llama_server = str(binary)
    trial_model.port = _free_port()
    # A short context keeps the canary quick and small in VRAM.
    trial_model.recipe = {**(trial_model.recipe or {}), "ctx": 2048, "parallel": 1}
    plan = build_plan(trial_cfg, trial_model, gpu, host="127.0.0.1")
    server = LlamaServer(plan, name=f"canary-{model.name}")
    started = time.monotonic()
    log_dir = Path(cfg.paths.state_dir).expanduser() / "runtime" / "canary-logs"
    try:
        try:
            await asyncio.to_thread(server.start, log_dir)
        except OSError as exc:
            return CanaryResult(False, f"could not start: {exc}", model.name)
        load_timeout = timeout if timeout is not None else _canary_load_timeout(cfg, model)
        if not await server.wait_ready(timeout=load_timeout):
            tail = server.tail_log(15).strip().splitlines()
            last = tail[-1] if tail else "no log output"
            return CanaryResult(False, f"did not become healthy: {last}", model.name)
        from arc_llama.http_client import async_http_client

        async with async_http_client(timeout=60.0) as client:
            response = await client.post(
                f"{plan.backend_url}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": CANARY_PROMPT}],
                    "max_tokens": 16,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        if response.status_code != 200:
            return CanaryResult(
                False, f"chat request returned HTTP {response.status_code}", model.name
            )
        choice = (response.json().get("choices") or [{}])[0]
        ok, detail = canary_verdict(choice.get("message") or {})
        return CanaryResult(ok, detail, model.name, time.monotonic() - started)
    except Exception as exc:  # noqa: BLE001 - any failure rejects the candidate
        return CanaryResult(False, f"canary failed: {exc}", model.name)
    finally:
        await server.astop()


def canary_verdict(message: dict[str, Any]) -> tuple[bool, str]:
    """Pass only a final answer that says OK; thinking text alone is not an answer."""
    content = str(message.get("content") or "")
    answer = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I).strip()
    if re.search(r"\bok(?:ay)?\b", answer, flags=re.I):
        return True, f"answered {answer[:40]!r}"
    if answer:
        return False, f"answered {answer[:40]!r} instead of OK"
    if content.strip() or str(message.get("reasoning_content") or "").strip():
        return False, "answered only with thinking text, no final answer"
    return False, "chat request returned no text"


Installer = Callable[..., Any]
Canary = Callable[[Config, Path, ModelConfig], Any]


def update_runtime(
    cfg: Config,
    config_path: Path | None,
    *,
    backend: str | None = None,
    version: str = "latest",
    canary_model: str | None = None,
    canary: bool = True,
    dry_run: bool = False,
    allow_known_bad: bool = False,
    installer: Installer | None = None,
    canary_runner: Canary | None = None,
    caps_probe: Callable[[str], ServerCaps] | None = None,
) -> UpdateResult:
    """Install a candidate runtime beside the current one and switch if it passes."""
    from arc_llama.known_bad_runtimes import known_bad_reason
    from arc_llama.runtime import host_platform, install_runtime

    previous = cfg.paths.llama_server
    enabled = [g.backend for g in cfg.gpus if g.enabled]
    previous_backend = enabled[0] if enabled else None
    if backend is None:
        backend = previous_backend or "vulkan"
    install = installer or install_runtime
    installed = install(
        backend=backend,
        version=version,
        cfg=cfg,
        set_default=False,
        config_path=config_path,
        allow_known_bad=allow_known_bad,
    )
    candidate = Path(installed.binary_path)
    result = UpdateResult(
        status="rejected", previous=previous, candidate=str(candidate), tag=installed.tag
    )
    reason = known_bad_reason(installed.tag, host_platform()[0], backend)
    if reason and not allow_known_bad:
        result.problems.append(reason)
        return result
    try:
        same = candidate.resolve() == Path(previous).expanduser().resolve()
    except OSError:
        same = False
    if same:
        result.status = "up_to_date"
        return result

    if caps_probe is None:
        # Probe the way launches run it: with the configured setvars, or a SYCL build on 2026.2 exits 127.
        caps = probe_server_caps(str(candidate), oneapi_setvars=getattr(cfg.paths, "oneapi_setvars", None))
    else:
        caps = caps_probe(str(candidate))
    result.problems = capability_problems(caps, cfg)
    if result.problems:
        return result

    if canary:
        model = pick_canary_model(cfg, canary_model)
        if model is None:
            result.problems.append(
                "no registered model is available for the canary; register one or pass --no-canary"
            )
            return result
        runner = canary_runner or run_canary
        outcome = runner(cfg, candidate, model)
        if asyncio.iscoroutine(outcome):
            outcome = asyncio.run(outcome)
        result.canary = outcome
        if not outcome.ok:
            result.problems.append(f"canary on {model.name}: {outcome.detail}")
            return result

    if dry_run:
        result.status = "dry_run"
        return result

    history_path = _history_path(cfg)
    had_history = history_path.exists()
    prev_history_bytes: bytes | None = None
    if had_history:
        try:
            prev_history_bytes = history_path.read_bytes()
        except OSError:
            prev_history_bytes = None
    prev_history = read_history(cfg)
    old_backends = [(gpu, gpu.backend) for gpu in cfg.gpus if gpu.enabled]
    history = [
        *prev_history,
        {
            "previous": previous,
            "previous_backend": previous_backend,
            "installed": str(candidate),
            "tag": installed.tag,
            "at": time.time(),
        },
    ]
    _write_history(cfg, history)
    cfg.paths.llama_server = str(candidate)
    for gpu, _old_backend in old_backends:
        gpu.backend = backend
    try:
        cfg.save(config_path)
    except BaseException:
        cfg.paths.llama_server = previous
        for gpu, old_backend in old_backends:
            gpu.backend = old_backend
        try:
            if prev_history_bytes is not None:
                tmp = history_path.with_suffix(".tmp")
                tmp.write_bytes(prev_history_bytes)
                tmp.replace(history_path)
            elif had_history:
                _write_history(cfg, prev_history)
            else:
                history_path.unlink(missing_ok=True)
        except OSError as restore_exc:
            log.warning(
                "failed to restore runtime history %s after config save error: %s",
                history_path,
                restore_exc,
            )
        raise
    from arc_llama.runtime_correctness import mark_runtime_changed

    mark_runtime_changed(cfg)
    result.status = "switched"
    return result


def rollback_runtime(cfg: Config, config_path: Path | None) -> tuple[str, str] | None:
    """Restore the runtime that the most recent update replaced.

    Returns ``(from, to)`` or None when there is nothing to roll back to or the
    previous binary no longer exists.
    """
    history = read_history(cfg)
    while history:
        entry = history.pop()
        previous = str(entry.get("previous") or "")
        if not previous:
            continue
        resolved = Path(previous).expanduser()
        if previous != "llama-server" and not resolved.exists():
            log.warning("previous runtime %s no longer exists; skipping", previous)
            continue
        current = cfg.paths.llama_server
        cfg.paths.llama_server = previous
        previous_backend = entry.get("previous_backend")
        if previous_backend in ("vulkan", "sycl"):
            for gpu in cfg.gpus:
                if gpu.enabled:
                    gpu.backend = previous_backend
        cfg.save(config_path)
        from arc_llama.runtime_correctness import mark_runtime_changed

        mark_runtime_changed(cfg)
        _write_history(cfg, history)
        return current, previous
    _write_history(cfg, history)
    return None
