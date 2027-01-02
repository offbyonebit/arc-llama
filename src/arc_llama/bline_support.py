"""Collect redacted B-Line diagnostics for support bundles and problem reports."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from arc_llama.bline_runtime import BLINE_CAPABILITIES_FILE, BLINE_UPSTREAM_REPO, _all_releases
from arc_llama.config import Config, ModelConfig
from arc_llama.support_bundle import read_log_tail

BLINE_ISSUE_URL = f"{BLINE_UPSTREAM_REPO}/issues"
ARC_LLAMA_ISSUE_URL = "https://github.com/offbyonebit/arc-llama/issues"

BLINE_ROUTING_LINES: tuple[str, ...] = (
    f"Report B-Line engine crashes, model loading/inference/output bugs inside B-Line, or bline-ctl.sh doctor failures to B-Line: {BLINE_ISSUE_URL}",
    f"Report Arc Llama install/update/remove, container launch/stop/watchdog/router, settings, API proxy, or chat UI problems to Arc Llama: {ARC_LLAMA_ISSUE_URL}",
)

_MAX_KEY_FILE_BYTES = 4096
_MAX_SETTINGS_FILE_BYTES = 65_536
_MAX_DOCTOR_OUTPUT_BYTES = 512 * 1024
_MAX_JSON_DEPTH = 32

_HOME_KEY_FILENAMES = frozenset({"api.key", "api-key", ".api-key", "xen.key", "server.key"})
_HOME_ENV_FILENAMES = frozenset({".env", "copies.env", "bline.env", "settings.env", "server.env"})
_HOME_JSON_FILENAMES = frozenset({"config.json", "settings.json"})
_HOME_LOG_NAMES = ("copy1.log", "supervisor.log")

_API_KEY_NAME = re.compile(r"(?:api|xen|bline)[_-]?key|^key$", re.I)
_ENV_SECRET_NAME = re.compile(r"key|token|secret|passw|credential|auth", re.I)
_DOCTOR_SECRET_EXCLUDE = re.compile(
    r"(?:api|xen|bline)[_-]?key[_-]?file$|^(?:bos|eos|pad|unk|cls|sep|mask)[_-]?token$|_tokens$|_token_(?:count|id|ids|type)$",
    re.I,
)
_DOCTOR_SECRET_KEY = re.compile(
    r"token|secret|passw|passphrase|credential|cookie|bearer|authorization|(?:api|access|private|auth|xen|bline)[_-]?key|^(?:xen[_-]|bline[_-])?key$",
    re.I,
)
_DOCTOR_CHAT_KEY = re.compile(
    r"^(?:messages|prompt|content|reasoning_content|response|answer|completion|input|text)$",
    re.I,
)
_DOCTOR_ADDRESS_KEY = re.compile(
    r"^(?:hostname|host_name|machine_name|ip|ip_address|lan_ip|local_ip|client_ip|remote_addr|address|bind_host)$",
    re.I,
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "0.0.0.0", "::1", "::", ""})


def _is_secret_key(key: str) -> bool:
    low = key.lower()
    if _DOCTOR_SECRET_EXCLUDE.search(low):
        return False
    return bool(_DOCTOR_SECRET_KEY.search(low))


def _is_safe_log_filename(name: str) -> bool:
    return bool(name) and name not in {".", ".."} and Path(name).name == name and "/" not in name and "\\" not in name


def _effective_state_dir(cfg: Config | None, state_dir: Path | None) -> Path | None:
    if state_dir is not None:
        return Path(state_dir).expanduser()
    if cfg is not None and getattr(cfg.paths, "state_dir", None):
        return Path(cfg.paths.state_dir).expanduser()
    return None


def _find_model(cfg: Config | None, model_name: str | None) -> ModelConfig | None:
    if cfg is None or not model_name:
        return None
    for model in cfg.models:
        if model.name == model_name or model_name in model.aliases:
            return model
    return None


def has_bline_setup(
    cfg: Config | None,
    *,
    bline_home: Path | None = None,
    model_name: str | None = None,
) -> bool:
    """Return True when B-Line diagnostics should be included."""
    if bline_home is not None:
        return True
    matched = _find_model(cfg, model_name)
    if matched is not None:
        return matched.engine == "bline"
    return bool(
        cfg is not None
        and (cfg.bline.image or any(model.engine == "bline" for model in cfg.models))
    )


def resolve_bline_home(
    cfg: Config | None,
    *,
    bline_home: Path | None = None,
    state_dir: Path | None = None,
) -> tuple[Path | None, str]:
    """Locate a non-symlink host B-Line home directory, returning ``(path, note)``."""
    if bline_home is not None:
        candidate = Path(bline_home).expanduser()
        if candidate.is_symlink():
            return None, "symlink ignored"
        if candidate.is_dir():
            return candidate, "explicit"
        return None, "explicit path not found"

    env_home = os.environ.get("BLINE_HOME", "").strip()
    if env_home:
        candidate = Path(env_home).expanduser()
        if not candidate.is_symlink() and candidate.is_dir():
            return candidate, "BLINE_HOME"

    eff_state = _effective_state_dir(cfg, state_dir)
    if eff_state is not None:
        candidate = eff_state / "bline"
        if not candidate.is_symlink() and candidate.is_dir():
            return candidate, "state_dir"

    return None, "not present (Docker mode does not install a host B-Line home)"


def _read_regular_file_text(path: Path, max_bytes: int) -> str | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            raw = handle.read(max_bytes + 1)
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    if len(raw) > max_bytes:
        return None
    return raw.decode("utf-8-sig", errors="ignore")


def _collect_key_file(path: Path, out: set[str]) -> None:
    text = _read_regular_file_text(path, _MAX_KEY_FILE_BYTES)
    if not text:
        return
    stripped = text.strip()
    if len(stripped) >= 4:
        out.add(stripped)
    for line in text.splitlines():
        item = line.strip()
        if len(item) >= 4:
            out.add(item)


def _strip_env_value(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    if value[0] in ('"', "'"):
        quote_char = value[0]
        chars: list[str] = []
        escaped = False
        for ch in value[1:]:
            if escaped:
                chars.append(ch)
                escaped = False
                continue
            if ch == "\\" and quote_char == '"':
                escaped = True
                continue
            if ch == quote_char:
                return "".join(chars)
            chars.append(ch)
        return "".join(chars).strip()
    if value.startswith("#"):
        return ""
    for idx, ch in enumerate(value):
        if ch == "#" and idx > 0 and value[idx - 1] in (" ", "\t"):
            return value[:idx].rstrip()
    return value


def _collect_env_file_secrets(path: Path, out: set[str]) -> None:
    text = _read_regular_file_text(path, _MAX_SETTINGS_FILE_BYTES)
    if not text:
        return
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        value = _strip_env_value(raw_val)
        if not key or not value:
            continue
        if _DOCTOR_SECRET_EXCLUDE.search(key):
            continue
        if _API_KEY_NAME.search(key):
            if len(value) >= 4:
                out.add(value)
        elif _ENV_SECRET_NAME.search(key) and len(value) >= 6:
            out.add(value)


def _collect_json_secrets(value: Any, out: set[str], *, key: str = "", depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _collect_json_secrets(v, out, key=str(k), depth=depth + 1)
    elif isinstance(value, list):
        for item in value:
            _collect_json_secrets(item, out, key=key, depth=depth + 1)
    elif isinstance(value, str) and key and _is_secret_key(key):
        cleaned = value.strip()
        if len(cleaned) >= 4:
            out.add(cleaned)


def collect_bline_secrets(
    cfg: Config | None,
    *,
    state_dir: Path | None = None,
    bline_home: Path | None = None,
    extra_secrets: Iterable[str] = (),
) -> list[str]:
    """Collect exact secret values (deduplicated, longest-first) for redaction."""
    found: set[str] = set()
    for secret in extra_secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            found.add(secret)

    eff_state = _effective_state_dir(cfg, state_dir)
    if eff_state is not None:
        keys_dir = eff_state / "bline-keys"
        try:
            if not keys_dir.is_symlink() and keys_dir.is_dir():
                for key_path in keys_dir.iterdir():
                    if key_path.suffix.lower() == ".key":
                        _collect_key_file(key_path, found)
        except OSError:
            pass

    home_path, _ = resolve_bline_home(cfg, bline_home=bline_home, state_dir=eff_state)
    if home_path is not None:
        key_dirs = [home_path]
        nested_keys = home_path / "keys"
        try:
            if not nested_keys.is_symlink() and nested_keys.is_dir():
                key_dirs.append(nested_keys)
        except OSError:
            pass
        for directory in key_dirs:
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.suffix.lower() == ".key" or entry.name.lower() in _HOME_KEY_FILENAMES:
                    _collect_key_file(entry, found)
        try:
            home_entries = list(home_path.iterdir())
        except OSError:
            home_entries = []
        for entry in home_entries:
            lower = entry.name.lower()
            if entry.suffix.lower() == ".env" or lower in _HOME_ENV_FILENAMES:
                _collect_env_file_secrets(entry, found)
            elif lower in _HOME_JSON_FILENAMES:
                text = _read_regular_file_text(entry, _MAX_SETTINGS_FILE_BYTES)
                if text:
                    try:
                        parsed = json.loads(text)
                    except (ValueError, RecursionError):
                        continue
                    _collect_json_secrets(parsed, found)

    if cfg is not None:
        for token in (cfg.server.admin_token, cfg.file_admin_token):
            if isinstance(token, str) and len(token) >= 4:
                found.add(token)
        for upstream in cfg.upstreams:
            if isinstance(upstream.api_key, str) and len(upstream.api_key) >= 4:
                found.add(upstream.api_key)
        env_sources = [model.env for model in cfg.models]
        env_sources.extend(
            mcp.env for mcp in getattr(cfg, "mcp_servers", ()) if isinstance(getattr(mcp, "env", None), dict)
        )
        for env_map in env_sources:
            for key, value in env_map.items():
                if not isinstance(value, str) or _DOCTOR_SECRET_EXCLUDE.search(key):
                    continue
                if _API_KEY_NAME.search(key):
                    if len(value) >= 4:
                        found.add(value)
                elif _ENV_SECRET_NAME.search(key) and len(value) >= 8:
                    found.add(value)

    for key, value in os.environ.items():
        if not isinstance(value, str) or _DOCTOR_SECRET_EXCLUDE.search(key):
            continue
        if key.upper() in {"XEN_API_KEY", "BLINE_API_KEY"}:
            if len(value) >= 4:
                found.add(value)
        elif _ENV_SECRET_NAME.search(key) and len(value) >= 8:
            found.add(value)

    return sorted(found, key=len, reverse=True)


def _cached_bline_builds(cfg: Config | None, state_dir: Path | None) -> dict[str, str]:
    eff_state = _effective_state_dir(cfg, state_dir)
    if eff_state is None:
        return {}
    caps_path = eff_state / BLINE_CAPABILITIES_FILE
    text = _read_regular_file_text(caps_path, 256 * 1024)
    if not text:
        return {}
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(raw, dict):
        return {}
    cfg_image = cfg.bline.image if cfg is not None else ""
    out: dict[str, str] = {}
    for model_name, entry in raw.items():
        if not isinstance(model_name, str) or not isinstance(entry, dict):
            continue
        build = entry.get("build")
        image = entry.get("image") if isinstance(entry.get("image"), str) else ""
        if isinstance(build, str) and build.strip() and (not cfg_image or not image or image == cfg_image):
            out[model_name] = build.strip()
    return out


def bline_version_lines(
    cfg: Config | None,
    *,
    state_dir: Path | None = None,
    live_builds: Mapping[str, str] | None = None,
    model_name: str | None = None,
) -> list[str]:
    """Return human-readable B-Line image and build version lines."""
    from arc_llama.runtime_correctness import read_checks

    lines: list[str] = []
    cfg_image = cfg.bline.image if cfg is not None else ""
    if cfg_image:
        matched_version = ""
        if cfg is not None:
            for release in _all_releases(cfg):
                if release.image == cfg_image:
                    matched_version = release.version
                    break
        if matched_version:
            lines.append(f"B-Line image: {cfg_image} ({matched_version})")
        else:
            lines.append(f"B-Line image: {cfg_image}")
    else:
        lines.append("B-Line image: not configured")

    bline_models: list[ModelConfig] = []
    if cfg is not None:
        target = _find_model(cfg, model_name)
        if target is not None and target.engine == "bline":
            bline_models = [target]
        else:
            bline_models = [model for model in cfg.models if model.engine == "bline"]

    cached_builds = _cached_bline_builds(cfg, state_dir)
    checks = read_checks(cfg) if cfg is not None else {}
    live = live_builds or {}
    for model in bline_models:
        build = ""
        raw_live = live.get(model.name)
        if isinstance(raw_live, str) and raw_live.strip():
            build = raw_live.strip()
        elif model.name in cached_builds:
            build = cached_builds[model.name]
        else:
            rec = checks.get(model.name)
            if isinstance(rec, dict):
                raw_check = rec.get("build")
                if isinstance(raw_check, str) and raw_check.strip():
                    build = raw_check.strip()
        if build:
            lines.append(f"B-Line build ({model.name}): {build}")
        else:
            lines.append(f"B-Line build ({model.name}): not recorded yet")
    return lines


def redact_bline_doctor_value(
    value: Any,
    *,
    extra_secrets: Iterable[str] = (),
    key: str = "",
    _depth: int = 0,
) -> Any:
    """Recursively redact secrets, chat content, and private addresses in B-Line doctor JSON."""
    from arc_llama.issue_report import redact

    if _depth > _MAX_JSON_DEPTH:
        return "[REDACTED]"
    if key:
        low = key.lower()
        if _is_secret_key(low):
            return "[REDACTED]"
        if _DOCTOR_CHAT_KEY.match(low):
            return "[chat content omitted]"
        if _DOCTOR_ADDRESS_KEY.match(low):
            if isinstance(value, str):
                stripped = value.strip()
                if stripped.lower() not in _LOOPBACK_HOSTS:
                    return "[REDACTED]"
                return stripped
            if isinstance(value, list):
                return [
                    redact_bline_doctor_value(item, extra_secrets=extra_secrets, key=key, _depth=_depth + 1)
                    for item in value
                ]
            if isinstance(value, dict):
                return "[REDACTED]"
    if isinstance(value, dict):
        return {
            redact(str(k), extra_secrets=extra_secrets): redact_bline_doctor_value(
                v, extra_secrets=extra_secrets, key=str(k), _depth=_depth + 1
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            redact_bline_doctor_value(item, extra_secrets=extra_secrets, _depth=_depth + 1)
            for item in value
        ]
    if isinstance(value, str):
        return redact(value, extra_secrets=extra_secrets)
    return value


def _minimal_bline_env(bline_home: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for name in ("HOME", "USER", "LOGNAME", "PATH", "LANG", "TMPDIR", "XDG_RUNTIME_DIR"):
        value = os.environ.get(name)
        if value is not None:
            env[name] = value
    for key, value in os.environ.items():
        if key.startswith("LC_"):
            env[key] = value
    env["BLINE_HOME"] = str(bline_home)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    return env


def _run_subprocess_bounded(
    argv: list[str], *, env: dict[str, str], timeout: float, max_bytes: int
) -> tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        argv,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    chunks: dict[str, bytearray] = {"out": bytearray(), "err": bytearray()}
    truncated = {"out": False, "err": False}

    def _drain(stream: Any, key: str) -> None:
        if stream is None:
            return
        try:
            remaining = max_bytes + 1
            while remaining > 0:
                piece = stream.read(min(8192, remaining))
                if not piece:
                    break
                chunks[key].extend(piece)
                remaining -= len(piece)
            if len(chunks[key]) > max_bytes:
                truncated[key] = True
                del chunks[key][max_bytes:]
        except OSError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, "out"), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, "err"), daemon=True)
    t_out.start()
    t_err.start()
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        t_out.join(timeout=1)
        t_err.join(timeout=1)
        raise
    t_out.join(timeout=1)
    t_err.join(timeout=1)
    stdout = bytes(chunks["out"]).decode("utf-8", errors="replace")
    stderr = bytes(chunks["err"]).decode("utf-8", errors="replace")
    return returncode, stdout, stderr, truncated["out"] or truncated["err"]


def _coerce_output_text(raw: Any) -> tuple[str, bool]:
    if raw is None:
        return "", False
    if isinstance(raw, bytes):
        truncated = len(raw) > _MAX_DOCTOR_OUTPUT_BYTES
        return raw[:_MAX_DOCTOR_OUTPUT_BYTES].decode("utf-8", errors="replace"), truncated
    if isinstance(raw, str):
        truncated = len(raw.encode("utf-8", errors="replace")) > _MAX_DOCTOR_OUTPUT_BYTES
        return raw[:_MAX_DOCTOR_OUTPUT_BYTES], truncated
    return "", False


def _sanitize_non_json_doctor_text(
    stdout: str, stderr: str, *, extra_secrets: Iterable[str]
) -> str:
    from arc_llama.issue_report import clean_log_text

    parts: list[str] = []
    if stdout.strip():
        stripped_out = stdout.lstrip()
        if stripped_out.startswith(("{", "[")):
            parts.append("[unparseable JSON doctor output omitted]")
        else:
            parts.append(stdout.strip())
    if stderr.strip():
        parts.append(stderr.strip())
    if not parts:
        return ""
    return clean_log_text("\n".join(parts), extra_secrets=extra_secrets)


def run_bline_doctor(
    bline_home: Path | None,
    *,
    timeout: float = 10.0,
    extra_secrets: Iterable[str] = (),
    runner: Callable[..., Any] | None = None,
) -> tuple[str, Any | None, str]:
    """Run ``bline-ctl.sh doctor --json`` with a minimal environment. Never raises."""
    from arc_llama.issue_report import clean_log_text

    if bline_home is None:
        return "missing", None, "B-Line home folder not found"
    try:
        if bline_home.is_symlink() or not bline_home.is_dir():
            return "missing", None, "B-Line home folder not found"
        resolved_home = bline_home.resolve()
    except OSError:
        return "missing", None, "B-Line home folder not found"

    ctl_path: Path | None = None
    for candidate in (bline_home / "scripts" / "bline-ctl.sh", bline_home / "bline-ctl.sh"):
        try:
            if candidate.parent.is_symlink() or candidate.is_symlink() or not candidate.is_file():
                continue
            if not candidate.resolve().is_relative_to(resolved_home):
                continue
            ctl_path = candidate
            break
        except (OSError, ValueError):
            continue
    if ctl_path is None:
        return "missing", None, "bline-ctl.sh not found in B-Line home"

    clean_env = _minimal_bline_env(bline_home)
    truncated = False
    if runner is not None:
        argv = ["bash", str(ctl_path), "doctor", "--json"]
        try:
            result = runner(argv, env=clean_env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout", None, f"bline-ctl.sh doctor timed out after {timeout:g}s"
        except Exception as exc:  # noqa: BLE001 - diagnostics must never fail
            return "error", None, clean_log_text(str(exc) or type(exc).__name__, extra_secrets=extra_secrets)
        try:
            returncode = int(getattr(result, "returncode", 1))
        except (TypeError, ValueError):
            returncode = 1
        stdout, out_trunc = _coerce_output_text(getattr(result, "stdout", ""))
        stderr, err_trunc = _coerce_output_text(getattr(result, "stderr", ""))
        truncated = out_trunc or err_trunc
    else:
        if sys.platform == "win32":
            return "skipped", None, "bline-ctl.sh doctor is Linux-only"
        bash = shutil.which("bash")
        if not bash:
            return "missing", None, "bash not available"
        try:
            returncode, stdout, stderr, truncated = _run_subprocess_bounded(
                [bash, str(ctl_path), "doctor", "--json"],
                env=clean_env,
                timeout=timeout,
                max_bytes=_MAX_DOCTOR_OUTPUT_BYTES,
            )
        except subprocess.TimeoutExpired:
            return "timeout", None, f"bline-ctl.sh doctor timed out after {timeout:g}s"
        except OSError as exc:
            return "error", None, clean_log_text(str(exc), extra_secrets=extra_secrets)

    if truncated:
        return (
            "truncated",
            None,
            f"bline-ctl.sh doctor output exceeded {_MAX_DOCTOR_OUTPUT_BYTES} bytes and was omitted",
        )

    if stdout.strip():
        try:
            parsed = json.loads(stdout)
        except (ValueError, RecursionError):
            pass
        else:
            if parsed is None:
                return "empty", None, "bline-ctl.sh doctor returned null"
            redacted = redact_bline_doctor_value(parsed, extra_secrets=extra_secrets)
            status = "ok" if returncode == 0 else f"error (exit {returncode})"
            return status, redacted, ""

    cleaned = _sanitize_non_json_doctor_text(stdout, stderr, extra_secrets=extra_secrets)
    return f"error (exit {returncode})", None, cleaned


def find_bline_home_log_paths(
    cfg: Config | None,
    *,
    bline_home: Path | None = None,
    state_dir: Path | None = None,
) -> list[Path]:
    """Return existing non-symlink ``copy1.log`` / ``supervisor.log`` paths in B-Line home."""
    home_path, _ = resolve_bline_home(cfg, bline_home=bline_home, state_dir=state_dir)
    if home_path is None:
        return []
    found: list[Path] = []
    for log_name in _HOME_LOG_NAMES:
        for candidate in (home_path / log_name, home_path / "logs" / log_name):
            try:
                if candidate.is_symlink() or candidate.parent.is_symlink():
                    continue
                if candidate.is_file():
                    found.append(candidate)
                    break
            except OSError:
                continue
    return found


@dataclass
class BLineDiagnostics:
    present: bool
    version_lines: list[str] = field(default_factory=list)
    routing_lines: list[str] = field(default_factory=lambda: list(BLINE_ROUTING_LINES))
    home_logs: list[tuple[str, str]] = field(default_factory=list)
    model_log_names: list[str] = field(default_factory=list)
    doctor_status: str = "not run"
    doctor_json: Any | None = None
    doctor_text: str = ""
    found: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = [*self.version_lines, ""]
        lines.append("Included B-Line items:")
        if self.found:
            lines.extend(f"- {item}" for item in self.found)
        else:
            lines.append("- none")
        lines.append("")
        lines.append("Missing B-Line items:")
        if self.missing:
            lines.extend(f"- {item}" for item in self.missing)
        else:
            lines.append("- none")
        lines.append("")
        lines.append(f"bline-ctl.sh doctor --json: {self.doctor_status}")
        if self.doctor_text and self.doctor_json is None:
            lines.append(self.doctor_text)
        lines.append("")
        lines.append("Where to report problems:")
        lines.extend(f"- {line}" for line in self.routing_lines)
        return "\n".join(lines) + "\n"


def collect_bline_diagnostics(
    cfg: Config | None,
    *,
    state_dir: Path | None = None,
    log_dir: Path | None = None,
    bline_home: Path | None = None,
    live_builds: Mapping[str, str] | None = None,
    extra_secrets: Iterable[str] = (),
    model_name: str | None = None,
    max_log_bytes: int = 128 * 1024,
    run_doctor: bool = True,
    doctor_runner: Callable[..., Any] | None = None,
    doctor_timeout: float = 10.0,
    _precollected_secrets: Iterable[str] | None = None,
) -> BLineDiagnostics:
    """Collect B-Line version, logs, optional doctor output, and missing-item notes."""
    from arc_llama.issue_report import clean_log_text, redact

    eff_state = _effective_state_dir(cfg, state_dir)
    secrets = (
        list(_precollected_secrets)
        if _precollected_secrets is not None
        else collect_bline_secrets(
            cfg,
            state_dir=eff_state,
            bline_home=bline_home,
            extra_secrets=extra_secrets,
        )
    )
    if not has_bline_setup(cfg, bline_home=bline_home, model_name=model_name):
        return BLineDiagnostics(present=False, routing_lines=[], secrets=secrets)

    version_lines = [
        redact(line, extra_secrets=secrets)
        for line in bline_version_lines(
            cfg,
            state_dir=eff_state,
            live_builds=live_builds,
            model_name=model_name,
        )
    ]

    found: list[str] = []
    missing: list[str] = []
    home_logs: list[tuple[str, str]] = []
    home_path, home_note = resolve_bline_home(cfg, bline_home=bline_home, state_dir=eff_state)
    if home_path is None:
        missing.append(f"B-Line home ({redact(home_note, extra_secrets=secrets)})")
        for log_name in _HOME_LOG_NAMES:
            missing.append(f"{log_name} (not found — only created when B-Line is started by bline-ctl.sh)")
    else:
        for log_name in _HOME_LOG_NAMES:
            matched_log: Path | None = None
            for candidate in (home_path / log_name, home_path / "logs" / log_name):
                try:
                    if candidate.is_symlink() or candidate.parent.is_symlink():
                        continue
                    if candidate.is_file():
                        matched_log = candidate
                        break
                except OSError:
                    continue
            if matched_log is None:
                missing.append(
                    f"{log_name} (not found — only created when B-Line is started by bline-ctl.sh)"
                )
            elif max_log_bytes > 0:
                try:
                    tail = read_log_tail(matched_log, max_log_bytes)
                except OSError as exc:
                    missing.append(f"{log_name} (unreadable: {redact(str(exc), extra_secrets=secrets)})")
                else:
                    home_logs.append((log_name, clean_log_text(tail, extra_secrets=secrets) + "\n"))
                    found.append(f"bline/{log_name}")
            else:
                missing.append(f"{log_name} (skipped because max_log_bytes <= 0)")

    model_log_names: list[str] = []
    eff_log_dir = Path(log_dir).expanduser() if log_dir is not None else eff_state
    bline_models: list[ModelConfig] = []
    if cfg is not None:
        target = _find_model(cfg, model_name)
        if target is not None and target.engine == "bline":
            bline_models = [target]
        else:
            bline_models = [model for model in cfg.models if model.engine == "bline"]
    for model in bline_models:
        filename = f"{model.name}.log"
        safe_label = redact(filename, extra_secrets=secrets)
        if not _is_safe_log_filename(filename):
            missing.append(f"logs/{safe_label} (skipped invalid log name)")
            continue
        if max_log_bytes <= 0:
            missing.append(f"logs/{safe_label} (skipped because max_log_bytes <= 0)")
            continue
        log_path = eff_log_dir / filename if eff_log_dir is not None else None
        try:
            if log_path is None or log_path.is_symlink() or not log_path.is_file():
                readable = False
            else:
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(log_path, flags)
                os.close(fd)
                readable = True
        except OSError:
            readable = False
        if readable:
            model_log_names.append(filename)
            found.append(f"logs/{safe_label}")
        else:
            missing.append(f"logs/{safe_label} (not found — model has not been started yet)")

    doctor_status = "not run"
    doctor_json: Any | None = None
    doctor_text = ""
    if run_doctor:
        doctor_status, doctor_json, doctor_text = run_bline_doctor(
            home_path,
            timeout=doctor_timeout,
            extra_secrets=secrets,
            runner=doctor_runner,
        )
        if doctor_json is not None:
            found.append("bline/doctor.json")
        elif doctor_status in {"missing", "skipped", "timeout", "truncated", "empty"}:
            missing.append(f"bline-ctl.sh doctor --json ({doctor_text or doctor_status})")
        elif doctor_text:
            found.append(f"bline/doctor.txt ({doctor_status})")
        else:
            missing.append(f"bline-ctl.sh doctor --json ({doctor_status})")
    else:
        missing.append("bline-ctl.sh doctor --json (not run)")

    return BLineDiagnostics(
        present=True,
        version_lines=version_lines,
        routing_lines=list(BLINE_ROUTING_LINES),
        home_logs=home_logs,
        model_log_names=model_log_names,
        doctor_status=doctor_status,
        doctor_json=doctor_json,
        doctor_text=doctor_text,
        found=found,
        missing=missing,
        secrets=secrets,
    )
