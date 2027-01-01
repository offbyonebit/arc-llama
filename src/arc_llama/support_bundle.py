"""Create small, privacy-conscious diagnostic bundles."""

from __future__ import annotations

import platform
import re
import sys
import zipfile
from dataclasses import fields
from pathlib import Path
from typing import Any

import tomli_w

from arc_llama import __version__
from arc_llama.config import _SECTION_CLASSES, Config, _toml_loads
from arc_llama.detect import DetectedGPU
from arc_llama.gguf_meta import gguf_total_bytes

_REDACTED = "[REDACTED]"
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


def _scrub(value: Any, key: str = "", secret: bool = False) -> Any:
    """Copy a parsed config value without anything that may hold a credential."""
    if key == "args" or _SECRET_NAME.search(key) and not key.endswith("_tokens"):
        secret = True
    if isinstance(value, dict):
        if key == "env":
            return {
                k: _scrub(v, k) if _KNOWN_ENV.match(k) else _REDACTED for k, v in value.items()
            }
        return {k: _scrub(v, k, secret) for k, v in value.items()}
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
            out.append(_scrub(item))
        return out
    if isinstance(value, str):
        value = _URL_QUERY.sub(rf"\1?{_REDACTED}", _safe_text(value))
        if key == "url" and not re.fullmatch(r"\w+://[^/]*(?:/(?:v1/?)?)?(?:\?\[REDACTED\])?", value):
            value = re.sub(r"(://[^/]*).*", rf"\1/{_REDACTED}", value)
    return value


def redact_config(text: str) -> str:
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
    return tomli_w.dumps(_scrub(config))


def _gpu_text(gpus: list[DetectedGPU]) -> str:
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
    return "\n".join(lines) if lines else "No Intel GPU detected."


def _model_text(cfg: Config | None) -> str:
    if cfg is None or not cfg.models:
        return "No registered models."
    lines = []
    for model in cfg.models:
        path = _safe_text(model.path)
        try:
            model_path = Path(model.path).expanduser()
            model_path.stat()
            size = str(gguf_total_bytes(model_path))
        except OSError:
            size = "missing"
        lines.append(f"name={model.name} | path={path} | size_bytes={size} | port={model.port}")
    return "\n".join(lines)


def _plugin_text() -> str:
    from arc_llama.plugin_api import PLUGIN_API_VERSION
    from arc_llama.plugins import plugin_health

    try:
        health = plugin_health()
    except Exception as exc:  # noqa: BLE001 - diagnostics must still be written
        return f"plugin discovery failed: {_safe_text(str(exc))}"
    lines = [f"plugin_api={PLUGIN_API_VERSION}"]
    for entry in health:
        parts = [f"name={entry.get('name')}", f"status={entry.get('status')}"]
        for key in ("version", "requires_api", "error"):
            if entry.get(key):
                parts.append(f"{key}={_safe_text(str(entry[key]))}")
        lines.append(" | ".join(parts))
    if len(lines) == 1:
        lines.append("No plugins installed.")
    return "\n".join(lines)


def _read_log_tail(path: Path, max_bytes: int) -> str:
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        truncated = size > max_bytes
        if truncated:
            f.seek(size - max_bytes)
        else:
            f.seek(0)
        raw = f.read()
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        if "\n" in text:
            text = text.split("\n", 1)[1]
        text = f"[truncated to last {max_bytes} bytes]\n{text}"
    return text


def _collect_logs(
    log_dir: Path | None,
    *,
    max_model_logs: int,
    max_log_bytes: int,
) -> list[tuple[str, str]]:
    from arc_llama.issue_report import clean_log_text

    if log_dir is None:
        return []
    base = Path(log_dir).expanduser()
    try:
        all_logs = [p for p in base.glob("*.log") if p.is_file()]
    except OSError:
        return []
    startup_logs = [p for p in all_logs if p.name.lower() == "startup.log"]
    model_logs = [p for p in all_logs if p.name.lower() != "startup.log"]

    def _mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    selected = sorted(model_logs, key=_mtime, reverse=True)[: max(0, max_model_logs)]
    selected.extend(startup_logs[:1])
    collected: list[tuple[str, str]] = []
    for log_path in selected:
        try:
            tail = _read_log_tail(log_path, max_log_bytes)
        except OSError:
            continue
        collected.append((log_path.name, clean_log_text(tail) + "\n"))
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
) -> Path:
    """Write a diagnostic zip with redacted config, metadata, log tails, and doctor report."""
    import json

    from arc_llama.issue_report import redact

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config_text = "config file not found\n"
    if config_path.exists():
        try:
            config_text = redact_config(config_path.read_bytes().decode("utf-8-sig"))
        except (OSError, ValueError) as exc:
            # Text that doesn't parse can't be redacted safely, so leave it out.
            config_text = f"# config.toml left out, could not read it: {_safe_text(str(exc))}\n"
    effective_log_dir = log_dir
    if effective_log_dir is None and cfg is not None and cfg.paths.state_dir:
        effective_log_dir = Path(cfg.paths.state_dir)
    logs = _collect_logs(
        effective_log_dir,
        max_model_logs=max_model_logs,
        max_log_bytes=max_log_bytes,
    )
    contents = ["config.toml (redacted)", "hardware.txt", "models.txt", "plugins.txt"]
    if doctor_report is not None:
        contents.append("doctor.json (redacted)")
    if logs:
        contents.append("logs/ (redacted tails: " + ", ".join(name for name, _ in logs) + ")")
    else:
        contents.append("logs/ (none found)")
    manifest = (
        "\n".join(
            (
                f"arc-llama={__version__}",
                f"python={sys.version.split()[0]}",
                f"platform={platform.platform()}",
                "contents=" + ", ".join(contents),
                "logs are included as redacted tails with prompt/answer lines omitted",
                "model files, environment dumps, and credentials are excluded",
            )
        )
        + "\n"
    )
    doctor_text = (
        redact(json.dumps(doctor_report, indent=2, ensure_ascii=False)) + "\n"
        if doctor_report is not None
        else None
    )
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.txt", manifest)
        archive.writestr("config.toml", config_text)
        archive.writestr("hardware.txt", _gpu_text(gpus) + "\n")
        archive.writestr("models.txt", _model_text(cfg) + "\n")
        archive.writestr("plugins.txt", _plugin_text() + "\n")
        if doctor_text is not None:
            archive.writestr("doctor.json", doctor_text)
        for name, body in logs:
            archive.writestr(f"logs/{name}", body)
    return output
