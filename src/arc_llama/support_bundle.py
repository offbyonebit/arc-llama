"""Create small, privacy-conscious diagnostic bundles."""

from __future__ import annotations

import os
import platform
import re
import sys
import zipfile
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import tomli_w

from arc_llama import __version__
from arc_llama.config import _SECTION_CLASSES, Config, _toml_loads
from arc_llama.detect import DetectedGPU
from arc_llama.gguf_meta import gguf_total_bytes

_REDACTED = "[REDACTED]"
_MAX_JSON_DEPTH = 32
_SECRET_NAME = re.compile(
    r"token|secret|passw|passphrase|credential|cookie|bearer|authorization|(?:api|access|private|auth)[_-]?key|^(?:key|auth|pwd|pass|pat|headers?|-hft)$",
    re.I,
)
# Environment variables worth seeing in a report; every other value is hidden.
_KNOWN_ENV = re.compile(r"^(?:GGML|LLAMA|SYCL|UR|ONEAPI|ZE|ZES|NEO|IGC|OMP|MKL|VK|MESA|ARC_LLAMA)_", re.I)
_URL_LOGIN = re.compile(r"(://)[^/\s]+@")
_URL_QUERY = re.compile(r"(://[^\s?#]*)[?#]\S*")
_TOKEN_QUERY = re.compile(r"([?&](?:token|api[_-]?key|password|secret)=)[^&\s]+", re.I)


def _safe_text(value: str) -> str:
    """Remove common credential-bearing query values and local home paths."""
    home = str(Path.home())
    # Config files can carry either slash style regardless of the current OS.
    # Redact equivalent home spellings so a Windows support bundle also hides
    # a path copied in POSIX form (and vice versa).
    home_variants = {home, home.replace("\\", "/"), home.replace("/", "\\")}
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    for variant in sorted(home_variants, key=len, reverse=True):
        value = re.sub(re.escape(variant), "$HOME", value, flags=flags)
    value = _URL_LOGIN.sub(rf"\1{_REDACTED}@", value)
    return _TOKEN_QUERY.sub(r"\1[REDACTED]", value)


def _scrub(
    value: Any,
    key: str = "",
    secret: bool = False,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> Any:
    """Copy a parsed config value without anything that may hold a credential."""
    if key == "args" or _SECRET_NAME.search(key) and not key.endswith("_tokens"):
        secret = True
    if isinstance(value, dict):
        if key == "env":
            return {
                k: _scrub(v, k, redact_fn=redact_fn) if _KNOWN_ENV.match(k) else _REDACTED
                for k, v in value.items()
            }
        return {k: _scrub(v, k, secret, redact_fn=redact_fn) for k, v in value.items()}
    if secret:
        return [_REDACTED for _ in value] if isinstance(value, list) else _REDACTED
    if isinstance(value, list):
        out: list[Any] = []
        previous = ""
        for item in value:
            # "--api-key X" may be two items, or one joined by "=" or a space.
            match = re.match(r"(-[^=\s]*)([=\s]?)", item) if isinstance(item, str) else None
            flag, joined = match.groups() if match else ("", "")
            if _SECRET_NAME.search(previous):
                item = _REDACTED
            elif joined and _SECRET_NAME.search(flag):
                item = f"{flag}{joined}{_REDACTED}"
            previous = "" if joined else flag
            out.append(_scrub(item, redact_fn=redact_fn))
        return out
    if isinstance(value, str):
        value = _URL_QUERY.sub(rf"\1?{_REDACTED}", _safe_text(value))
        if redact_fn is not None:
            value = redact_fn(value)
        if key == "url" and not re.fullmatch(r"\w+://[^/]*(?:/(?:v1/?)?)?(?:\?\[REDACTED\])?", value):
            value = re.sub(r"(://[^/]*).*", rf"\1/{_REDACTED}", value)
    return value


def redact_config(
    text: str,
    *,
    redact_fn: Callable[[str], str] | None = None,
) -> str:
    """Rewrite a config as TOML with credentials, and all comments, left out."""
    config = _toml_loads(text)
    known = {f.name for f in fields(Config)}
    for section, value in config.items():
        if section not in known:
            config[section] = _REDACTED
        elif section in _SECTION_CLASSES:
            names = {f.name for f in fields(_SECTION_CLASSES[section])}
            for entry in value if isinstance(value, list) else [value]:
                if isinstance(entry, dict):
                    entry.update({k: _REDACTED for k in entry if k not in names})
    return tomli_w.dumps(_scrub(config, redact_fn=redact_fn))


def _gpu_text(gpus: list[DetectedGPU], *, redact_fn: Callable[[str], str] | None = None) -> str:
    lines = []
    for gpu in gpus:
        lines.append(
            " | ".join(
                (
                    f"name={gpu.name}",
                    f"pci={gpu.pci_slot}",
                    f"device_id=0x{gpu.device_id:04x}",
                    f"arch={gpu.arch.value}",
                    f"driver={gpu.driver or 'unknown'}",
                    f"vram_mb={gpu.vram_mb or 'unknown'}",
                )
            )
        )
    text = "\n".join(lines) if lines else "No Intel GPU detected."
    return redact_fn(text) if redact_fn is not None else text


def _model_text(cfg: Config | None, *, redact_fn: Callable[[str], str] | None = None) -> str:
    if cfg is None or not cfg.models:
        return "No registered models."
    from arc_llama.bline_runtime import model_files

    clean = redact_fn if redact_fn is not None else _safe_text
    lines = []
    for model in cfg.models:
        path = clean(model.path)
        name = clean(model.name)
        if model.engine == "bline":
            try:
                model_path = Path(model.path).expanduser()
                st = model_path.stat()
            except OSError:
                size = "missing"
            else:
                total = 0
                found_any = False
                for entry in model_files(model):
                    try:
                        total += entry.stat().st_size
                        found_any = True
                    except OSError:
                        continue
                if found_any:
                    size = str(total)
                else:
                    size = "directory" if model_path.is_dir() else str(st.st_size)
            parts = [f"name={name}", f"path={path}", f"size_bytes={size}", f"port={model.port}", "engine=bline"]
            if model.bline_preset:
                parts.append(f"preset={clean(model.bline_preset)}")
            lines.append(" | ".join(parts))
            continue
        try:
            model_path = Path(model.path).expanduser()
            model_path.stat()
            size = str(gguf_total_bytes(model_path))
        except OSError:
            size = "missing"
        lines.append(f"name={name} | path={path} | size_bytes={size} | port={model.port}")
    return "\n".join(lines)


def _plugin_text(*, redact_fn: Callable[[str], str] | None = None) -> str:
    from arc_llama.plugin_api import PLUGIN_API_VERSION
    from arc_llama.plugins import plugin_health

    clean = redact_fn if redact_fn is not None else _safe_text
    try:
        health = plugin_health()
    except Exception as exc:  # noqa: BLE001 - diagnostics must still be written
        return f"plugin discovery failed: {clean(str(exc))}"
    lines = [f"plugin_api={PLUGIN_API_VERSION}"]
    for entry in health:
        parts = [f"name={clean(str(entry.get('name')))}", f"status={clean(str(entry.get('status')))}"]
        for key in ("version", "requires_api", "error"):
            if entry.get(key):
                parts.append(f"{key}={clean(str(entry[key]))}")
        lines.append(" | ".join(parts))
    if len(lines) == 1:
        lines.append("No plugins installed.")
    return "\n".join(lines)


def read_log_tail(path: Path, max_bytes: int) -> str:
    """Read up to the last ``max_bytes`` of a regular non-symlink file."""
    if max_bytes <= 0:
        return ""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "rb") as f:
            fd = -1
            f.seek(0, 2)
            size = f.tell()
            truncated = size > max_bytes
            if truncated:
                f.seek(size - max_bytes)
            else:
                f.seek(0)
            raw = f.read(max_bytes)
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        if "\n" in text:
            text = text.split("\n", 1)[1]
        text = f"[truncated to last {max_bytes} bytes]\n{text}"
    return text


def _read_log_tail(path: Path, max_bytes: int) -> str:
    return read_log_tail(path, max_bytes)


def _redact_json_value(value: Any, redact_fn: Any, *, _depth: int = 0) -> Any:
    if _depth > _MAX_JSON_DEPTH:
        return _REDACTED
    if isinstance(value, str):
        return redact_fn(value)
    if isinstance(value, list):
        return [_redact_json_value(item, redact_fn, _depth=_depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            redact_fn(str(k)): _redact_json_value(v, redact_fn, _depth=_depth + 1)
            for k, v in value.items()
        }
    return value


def _collect_logs(
    log_dir: Path | None,
    *,
    max_model_logs: int,
    max_log_bytes: int,
    include_default_autostart: bool = False,
    extra_secrets: Any = (),
    required_model_logs: Any = (),
) -> list[tuple[str, str]]:
    from arc_llama.config import default_state_dir
    from arc_llama.issue_report import clean_log_text

    if max_log_bytes <= 0:
        return []
    model_logs: list[Path] = []
    startup_logs: list[Path] = []
    autostart_dirs: list[Path] = []
    required_names = {str(name) for name in required_model_logs}
    if log_dir is not None:
        base = Path(log_dir).expanduser()
        try:
            all_logs = [p for p in base.glob("*.log") if p.is_file() and not p.is_symlink()]
        except OSError:
            all_logs = []
        startup_logs = [p for p in all_logs if p.name.lower() == "startup.log"]
        model_logs = [p for p in all_logs if p.name.lower() != "startup.log"]
        autostart_dirs.append(base / "autostart")

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    if include_default_autostart:
        try:
            default_auto = default_state_dir() / "autostart"
            resolved_existing = {d.resolve() for d in autostart_dirs}
            if default_auto.resolve() not in resolved_existing:
                autostart_dirs.append(default_auto)
        except OSError:
            pass
    autostart_logs: list[Path] = []
    for auto_dir in autostart_dirs:
        try:
            if auto_dir.is_symlink() or not auto_dir.is_dir():
                continue
            autostart_logs.extend(
                p for p in auto_dir.glob("*.log") if p.is_file() and not p.is_symlink()
            )
        except OSError:
            continue

    required_paths = [p for p in sorted(model_logs, key=_mtime, reverse=True) if p.name in required_names]
    selected: list[tuple[str, Path]] = [
        (p.name, p)
        for p in sorted(model_logs, key=_mtime, reverse=True)[: max(0, max_model_logs)]
    ]
    selected.extend((p.name, p) for p in required_paths)
    selected.extend((p.name, p) for p in sorted(startup_logs, key=_mtime, reverse=True)[:1])
    selected.extend(
        (f"autostart/{p.name}", p)
        for p in sorted(autostart_logs, key=_mtime, reverse=True)[:1]
    )
    collected: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for entry_name, log_path in selected:
        if entry_name in seen_names:
            continue
        try:
            tail = _read_log_tail(log_path, max_log_bytes)
        except OSError:
            continue
        seen_names.add(entry_name)
        collected.append((entry_name, clean_log_text(tail, extra_secrets=extra_secrets) + "\n"))
    return collected


def create_support_bundle(
    output: Path,
    *,
    config_path: Path,
    cfg: Config | None,
    gpus: list[DetectedGPU],
    doctor_report: dict[str, Any] | None = None,
    log_dir: Path | None = None,
    max_model_logs: int = 3,
    max_log_bytes: int = 128 * 1024,
    bline_home: Path | None = None,
    live_bline_builds: Any = None,
    extra_secrets: Any = (),
    run_bline_doctor: bool = True,
    bline_doctor_runner: Any = None,
) -> Path:
    """Write a diagnostic zip with redacted config, metadata, log tails, doctor report, and B-Line diagnostics."""
    import json

    from arc_llama.bline_support import collect_bline_diagnostics
    from arc_llama.issue_report import _blank_secrets, redact

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    explicit_log_dir = log_dir is not None
    effective_log_dir = log_dir
    if effective_log_dir is None and cfg is not None and cfg.paths.state_dir:
        effective_log_dir = Path(cfg.paths.state_dir)
    effective_state_dir = (
        Path(cfg.paths.state_dir).expanduser()
        if (cfg is not None and cfg.paths.state_dir)
        else effective_log_dir
    )

    bline_diag = collect_bline_diagnostics(
        cfg,
        state_dir=effective_state_dir,
        log_dir=effective_log_dir,
        bline_home=bline_home,
        live_builds=live_bline_builds,
        extra_secrets=extra_secrets,
        max_log_bytes=max_log_bytes,
        run_doctor=run_bline_doctor,
        doctor_runner=bline_doctor_runner,
    )
    secrets = tuple(bline_diag.secrets)

    def _redact_with_secrets(value: str) -> str:
        return redact(value, extra_secrets=secrets)

    config_text = "config file not found\n"
    if config_path.exists():
        try:
            config_text = redact_config(
                config_path.read_bytes().decode("utf-8-sig"),
                redact_fn=_redact_with_secrets,
            )
            config_text = _blank_secrets(config_text, secrets)
        except (OSError, ValueError) as exc:
            # Text that doesn't parse can't be redacted safely, so leave it out.
            config_text = (
                f"# config.toml left out, could not read it: {_redact_with_secrets(str(exc))}\n"
            )
    logs = _collect_logs(
        effective_log_dir,
        max_model_logs=max_model_logs,
        max_log_bytes=max_log_bytes,
        include_default_autostart=not explicit_log_dir,
        extra_secrets=secrets,
        required_model_logs=bline_diag.model_log_names,
    )
    collected_log_names = {name for name, _ in logs}
    if bline_diag.present:
        for model_log in bline_diag.model_log_names:
            if model_log not in collected_log_names:
                safe_entry = f"logs/{_redact_with_secrets(model_log)}"
                bline_diag.found = [item for item in bline_diag.found if item != safe_entry]
                bline_diag.missing.append(f"{safe_entry} (unreadable)")
    contents = ["config.toml (redacted)", "hardware.txt", "models.txt", "plugins.txt"]
    if doctor_report is not None:
        contents.append("doctor.json (redacted)")
    if logs:
        contents.append("logs/ (redacted tails: " + ", ".join(name for name, _ in logs) + ")")
        log_note = "logs are included as redacted tails with prompt/answer lines omitted"
    else:
        contents.append("logs/ (none found)")
        log_note = "no log files found"
    if bline_diag.present:
        included_bline = ", ".join(bline_diag.found) if bline_diag.found else "summary.txt only"
        missing_bline = ", ".join(bline_diag.missing) if bline_diag.missing else "none"
        contents.append(f"bline/ (included: {included_bline}; missing: {missing_bline})")
    manifest = _redact_with_secrets(
        "\n".join(
            (
                f"arc-llama={__version__}",
                f"python={sys.version.split()[0]}",
                f"platform={platform.platform()}",
                "contents=" + ", ".join(contents),
                log_note,
                "model files, environment dumps, and credentials are excluded",
            )
        )
        + "\n"
    )
    doctor_text = (
        json.dumps(
            _redact_json_value(doctor_report, _redact_with_secrets),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
        if doctor_report is not None
        else None
    )
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.txt", manifest)
        archive.writestr("config.toml", config_text)
        archive.writestr("hardware.txt", _gpu_text(gpus, redact_fn=_redact_with_secrets) + "\n")
        archive.writestr("models.txt", _model_text(cfg, redact_fn=_redact_with_secrets) + "\n")
        archive.writestr("plugins.txt", _plugin_text(redact_fn=_redact_with_secrets) + "\n")
        if doctor_text is not None:
            archive.writestr("doctor.json", doctor_text)
        for name, body in logs:
            archive.writestr(f"logs/{name}", body)
        if bline_diag.present:
            archive.writestr("bline/summary.txt", _redact_with_secrets(bline_diag.summary_text()))
            for name, body in bline_diag.home_logs:
                archive.writestr(f"bline/{name}", body)
            if bline_diag.doctor_json is not None:
                archive.writestr(
                    "bline/doctor.json",
                    json.dumps(bline_diag.doctor_json, indent=2, ensure_ascii=False) + "\n",
                )
            elif bline_diag.doctor_text and bline_diag.doctor_status not in {
                "missing",
                "skipped",
                "timeout",
                "truncated",
                "empty",
            }:
                archive.writestr("bline/doctor.txt", bline_diag.doctor_text + "\n")
    return output
