"""Build prefilled GitHub problem-report links.

Arc Llama has no server of its own to receive reports. Instead, this module
builds a GitHub URL with the user's environment already filled in. The user
opens it in their browser, reviews every field, and submits it under their own
GitHub account. Nothing is sent anywhere until they press GitHub's own button,
and no token is ever embedded.

Two destinations are supported:

* ``issue``: the ``bug-report.yml`` issue form. GitHub prefills form fields
  whose ``id`` matches a query parameter.
* ``discussion``: a new discussion in the Q&A category. This only works once
  Discussions is enabled for the repository.
"""

from __future__ import annotations

import ipaddress
import json
import os
import platform
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from arc_llama import __version__
from arc_llama.support_bundle import _safe_text, read_log_tail

REPO_URL = "https://github.com/offbyonebit/arc-llama"
ISSUE_TEMPLATE = "bug-report.yml"
DISCUSSION_CATEGORY = "q-a"

# Browsers and GitHub accept longer URLs, but some proxies and GitHub's own
# redirect through sign-in start failing past roughly 8 KB. Stay below that.
MAX_URL_LENGTH = 7_500
DEFAULT_LOG_LINES = 40
MIN_LOG_LINES = 5
_MAX_REPORT_LOG_BYTES = 256 * 1024

_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
_AUTH_HEADER = re.compile(
    r"""(?i)(?<![A-Za-z0-9_-])(["']?authorization["']?\s*[:=]\s*["']?(?:(?:basic|bearer|digest|token)\s+)?)(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\[REDACTED\]|[^\s"',;}\]]+)"""
)
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_ARC_KEY = re.compile(r"\b(?:sk[-_]|arc[-_](?!llama(?:$|[-_])))[A-Za-z0-9_-]{20,}\b")
_SECRET_KEY_NAME = (
    r"(?:(?:[A-Za-z0-9]+[_-]){0,8}"
    r"(?:api|access|private|auth|xen|bline)[_-]?key"
    r"|(?:[A-Za-z0-9]+[_-]){0,8}"
    r"(?:admin[_-]?token|hf[_-]?token|auth[_-]?token|api[_-]?token|access[_-]?token|refresh[_-]?token"
    r"|passphrase|password|credential|secret)"
    r"|(?<!cache_)(?<!sort_)(?<!primary_)(?<!foreign_)(?<!public_)(?:[A-Za-z0-9]+[_-])?key"
    r"|x-api-key|token)"
)
_QUOTED_DQ_ASSIGNMENT = re.compile(
    rf'(?i)(?<![A-Za-z0-9_-])(?P<q>["\']?)(?P<k>{_SECRET_KEY_NAME})(?P=q)(?![_-]?file\b)(?P<sep>\s*[=:]\s*)"(?:\\.|[^"\\])*"'
)
_QUOTED_SQ_ASSIGNMENT = re.compile(
    rf"(?i)(?<![A-Za-z0-9_-])(?P<q>[\"']?)(?P<k>{_SECRET_KEY_NAME})(?P=q)(?![_-]?file\b)(?P<sep>\s*[=:]\s*)'(?:\\.|[^'\\])*'"
)
_UNQUOTED_ASSIGNMENT = re.compile(
    rf"(?i)(?<![A-Za-z0-9_-])(?P<q>[\"']?)(?P<k>{_SECRET_KEY_NAME})(?P=q)(?![_-]?file\b)(?P<sep>\s*[=:]\s*)(?:\[REDACTED\]|[^\s\"'}}\]][^\s}}\]]*)"
)
_CLI_SECRET_FLAG = re.compile(
    r"""(?i)(?<![A-Za-z0-9_-])(--(?:[a-z0-9-]+-)?(?:api|access|private|auth|xen|bline)[_-]?key|--(?:[a-z0-9-]+-)?(?:admin|hf|auth|api|access|refresh)[_-]?token|--(?:token|password|passphrase|credential|secret|key))(?![_-]?file\b)(\s+|=)(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\[REDACTED\]|[^\s}]+)"""
)
_IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4_STR = rf"{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}"
_IPV4 = re.compile(rf"(?<!\d)(?<!\d\.)({_IPV4_STR})(?!\d|\.\w)")
_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_VERSION_PREFIX = re.compile(
    r"(?i)(?:\b(?:version|driver|kernel|mesa|release|build|ver)[\s:=_-]+|\bv)$"
)
# Flat bounded quantifier inside brackets prevents backtracking stalls on unclosed "[".
_IPV6_BRACKETED = re.compile(
    r"\[(?=[^\[\]]*:[^\[\]]*:)([0-9A-Fa-f:.]{2,45}(?:%[A-Za-z0-9_.-]{1,64})?)\]"
)
_IPV6_BARE = re.compile(
    r"(?<![\w:])("
    r"(?:[0-9A-Fa-f]{1,4}:){5,7}[0-9A-Fa-f]{1,4}"
    r"|(?:[0-9A-Fa-f]{1,4}:){1,6}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5})?"
    r"|::(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})"
    r")(?::(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}))?(?:(%[A-Za-z0-9_.-]{1,64}))?(?::(\d{1,5}))?(?![\w:]|\.\d)"
)
_PRIVATE_HOST = re.compile(
    r"(?i)(?<![a-z0-9.-])[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9-]+)*\.(?:local|lan|home\.arpa|internal|ts\.net)(?![a-z0-9-]|\.[a-z0-9])"
)
_EMAIL = re.compile(
    r"(?i)(?<![/\w.-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w-]|\.\w)"
)
_CHAT_LOG_LINE = re.compile(
    r'(?i)"(?:messages|prompt|content|reasoning_content|role|text|input)"\s*:'
    r"|\b(?:request|response)\s*:\s*[\{\[]"
    r"|^\s*(?:user|assistant|system|developer|tool)\s*:\s*\S"
)
_SLOT_UPDATE_RE = re.compile(r"(?i)\bslot\s+update_slots\b")
_SLOT_DUMP_RE = re.compile(
    r"(?i)\b(?:prompt|tokens?|text)\s*[:=](?!\s*\d+(?:\s+tokens?)?(?:\s*[|\]}]|\s*$))"
)
_PROMPT_EVAL_RE = re.compile(r"(?i)\bprompt\s+eval\b")
_PROMPT_EVAL_DUMP_RE = re.compile(r"""(?i)\b(?:text|prompt)\s*[:=]|:\s*["']""")


def _is_chat_log_line(line: str) -> bool:
    if _CHAT_LOG_LINE.search(line):
        return True
    slot_match = _SLOT_UPDATE_RE.search(line)
    if slot_match and _SLOT_DUMP_RE.search(line, slot_match.end()):
        return True
    eval_match = _PROMPT_EVAL_RE.search(line)
    if eval_match and _PROMPT_EVAL_DUMP_RE.search(line, eval_match.end()):
        return True
    return False


def _blank_secrets(text: str, extra_secrets: Iterable[str]) -> str:
    unique = {
        secret
        for secret in extra_secrets
        if isinstance(secret, str) and len(secret) >= 4 and secret not in {"[REDACTED]", "$HOME"}
    }
    if not unique:
        return text
    variants: set[str] = set()
    for secret in unique:
        variants.add(secret)
        encoded = quote(secret, safe="")
        if encoded != secret:
            variants.add(encoded)
        slash_escaped = secret.replace("/", r"\/")
        if slash_escaped != secret:
            variants.add(slash_escaped)
        json_escaped = json.dumps(secret)[1:-1]
        if json_escaped != secret:
            variants.add(json_escaped)
    for variant in sorted(variants, key=len, reverse=True):
        text = text.replace(variant, "[REDACTED]")
    return text


def _is_always_private_ipv4(addr: ipaddress.IPv4Address) -> bool:
    return addr.is_private or addr.is_link_local or addr in _CGNAT_NET


def _replace_ipv4(match: re.Match[str]) -> str:
    ip = match.group(1)
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        return ip
    if addr.is_loopback or addr.is_unspecified:
        return ip
    if _is_always_private_ipv4(addr):
        return "[REDACTED]"
    prefix = match.string[max(0, match.start() - 24) : match.start()]
    if _VERSION_PREFIX.search(prefix):
        return ip
    return "[REDACTED]"


def _is_non_loopback_ipv6(candidate: str) -> bool:
    addr_text = candidate.split("%", 1)[0]
    try:
        addr = ipaddress.IPv6Address(addr_text)
    except ValueError:
        return False
    mapped = addr.ipv4_mapped
    if mapped is not None:
        return not (mapped.is_loopback or mapped.is_unspecified)
    return not (addr.is_loopback or addr.is_unspecified)


def _replace_ipv6_bracketed(match: re.Match[str]) -> str:
    if _is_non_loopback_ipv6(match.group(1)):
        return "[REDACTED]"
    return match.group(0)


def _replace_ipv6_bare(match: re.Match[str]) -> str:
    base, v4_tail, _zone, port = match.groups()
    candidate = f"{base}:{v4_tail}" if v4_tail else base
    if v4_tail and not _is_non_loopback_ipv6(candidate):
        # Preserve IPv4-mapped loopback/unspecified forms such as ::ffff:127.0.0.1.
        return match.group(0)
    if _is_non_loopback_ipv6(candidate):
        return f"[REDACTED]:{port}" if port else "[REDACTED]"
    return match.group(0)


def _redact_home_paths(text: str) -> str:
    home = str(Path.home())
    if "\\" in home or (len(home) >= 2 and home[1] == ":"):
        # Windows errors and JSON logs often show paths with doubled backslashes or mixed case.
        doubled = home.replace("/", "\\").replace("\\", "\\\\")
        text = re.sub(re.escape(doubled), "$HOME", text, flags=re.IGNORECASE)
        for variant in sorted({home, home.replace("\\", "/"), home.replace("/", "\\")}, key=len, reverse=True):
            text = re.sub(re.escape(variant), "$HOME", text, flags=re.IGNORECASE)
    return _safe_text(text)


def redact(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Remove exact secrets, home paths, tokens, credentials, and private addresses from text."""
    text = _blank_secrets(text, extra_secrets)
    text = _redact_home_paths(text)
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _AUTH_HEADER.sub(r"\1[REDACTED]", text)
    text = _HF_TOKEN.sub("[REDACTED]", text)
    text = _ARC_KEY.sub("[REDACTED]", text)
    text = _CLI_SECRET_FLAG.sub(r"\1\2[REDACTED]", text)
    text = _QUOTED_DQ_ASSIGNMENT.sub(r'\g<q>\g<k>\g<q>\g<sep>"[REDACTED]"', text)
    text = _QUOTED_SQ_ASSIGNMENT.sub(r"\g<q>\g<k>\g<q>\g<sep>'[REDACTED]'", text)
    text = _UNQUOTED_ASSIGNMENT.sub(r"\g<q>\g<k>\g<q>\g<sep>[REDACTED]", text)
    text = _IPV6_BRACKETED.sub(_replace_ipv6_bracketed, text)
    text = _IPV6_BARE.sub(_replace_ipv6_bare, text)
    text = _IPV4.sub(_replace_ipv4, text)
    text = _PRIVATE_HOST.sub("[REDACTED]", text)
    return _EMAIL.sub("[REDACTED]", text)


def clean_log_text(text: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Redact credentials/paths/addresses and omit verbose chat prompt or reply lines from logs."""
    cleaned_lines = [
        "[chat content omitted]" if _is_chat_log_line(line) else line
        for line in text.splitlines()
    ]
    return redact("\n".join(cleaned_lines), extra_secrets=extra_secrets)


@dataclass
class ReportContext:
    """Everything a report can carry. Each field is plain, redacted text."""

    version: str = __version__
    python: str = field(default_factory=lambda: sys.version.split()[0])
    os_name: str = field(default_factory=platform.platform)
    gpus: list[str] = field(default_factory=list)
    backends: list[str] = field(default_factory=list)
    model_count: int | None = None
    log_name: str = ""
    log_lines: list[str] = field(default_factory=list)
    hardware: list[str] = field(default_factory=list)
    engine: str = ""
    bline_lines: list[str] = field(default_factory=list)
    routing_lines: list[str] = field(default_factory=list)
    extra_secrets: tuple[str, ...] = ()

    def environment_text(self) -> str:
        lines = [
            f"Arc Llama: {self.version}",
            f"OS: {self.os_name}",
            f"Python: {self.python}",
            f"Backend: {', '.join(self.backends) if self.backends else 'not configured'}",
        ]
        if self.model_count is not None:
            lines.append(f"Registered models: {self.model_count}")
        return redact(
            "\n".join(lines + self.hardware + self.bline_lines + self.routing_lines),
            extra_secrets=self.extra_secrets,
        )

    def gpu_text(self) -> str:
        return (
            redact("\n".join(self.gpus), extra_secrets=self.extra_secrets)
            if self.gpus
            else "No Intel GPU detected."
        )

    def log_text(self, max_lines: int | None = None) -> str:
        if max_lines == 0 and self.log_lines:
            return (
                "Log left out to keep the link short. Run `arc-llama support-bundle` and attach it."
            )
        lines = self.log_lines if max_lines is None else self.log_lines[-max_lines:]
        if not lines:
            return "No B-Line log found." if self.engine == "bline" else "No llama-server log found."
        shown_sources = [
            line[4:-4].strip()
            for line in lines
            if line.startswith("--- ") and line.endswith(" ---")
        ]
        label = (
            ", ".join(shown_sources)
            if shown_sources
            else (
                "B-Line logs"
                if (max_lines is not None and len(lines) < len(self.log_lines) and "," in self.log_name)
                else (self.log_name or "the newest log")
            )
        )
        header = f"Last {len(lines)} lines of {label}:"
        return redact(
            header + "\n" + clean_log_text("\n".join(lines), extra_secrets=self.extra_secrets),
            extra_secrets=self.extra_secrets,
        )


def gpu_lines_from_detected(gpus: Iterable[Any]) -> list[str]:
    """Describe GPUs found by :func:`arc_llama.detect.detect_gpus`."""
    lines = []
    for gpu in gpus:
        vram = f"{gpu.vram_mb} MiB" if getattr(gpu, "vram_mb", None) else "VRAM unknown"
        arch = getattr(getattr(gpu, "arch", None), "value", "unknown")
        lines.append(
            f"{gpu.name} (0x{gpu.device_id:04x}, {arch}, {vram}, driver {gpu.driver or 'unknown'})"
        )
    return lines


def gpu_lines_from_config(gpus: Iterable[Any]) -> list[str]:
    """Describe GPUs recorded in the config, for use inside a running server."""
    lines = []
    for gpu in gpus:
        vram = f"{gpu.vram_mb} MiB" if gpu.vram_mb else "VRAM unknown"
        state = "" if gpu.enabled else ", disabled"
        lines.append(f"{gpu.name or 'Intel GPU'} ({gpu.arch}, {vram}, {gpu.backend}{state})")
    return lines


def hardware_lines(cfg: Any | None) -> list[str]:
    """Runtime pin, driver stack, RAM and the device llama-server would get.

    Runs vulkaninfo and llama-server --list-devices, so it is for the CLI only.
    """
    from arc_llama.autotune import driver_stack_key
    from arc_llama.platform_checks import mesa_version
    from arc_llama.runtime_pin import LLAMA_CPP_BUILD

    lines = [f"Pinned llama.cpp: {LLAMA_CPP_BUILD}"]
    if sys.platform != "win32":
        mesa = mesa_version()
        lines.append(f"Mesa: {'.'.join(map(str, mesa)) if mesa else 'unknown'}")
    lines.append(f"Driver stack: {driver_stack_key().replace('|', ', ')}")
    ram = _total_ram_mib()
    lines.append(f"RAM: {ram} MiB" if ram else "RAM: unknown")
    try:
        lines += _device_lines(cfg)
    except Exception as exc:  # noqa: BLE001 - the rest of the report still helps
        lines.append(f"Chosen device: could not ask llama-server ({type(exc).__name__})")
    return lines


def _total_ram_mib() -> int | None:
    if sys.platform == "win32":
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("total", "avail", "page", "page_avail", "virt", "virt_avail", "ext")
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.total) // 2**20
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20
    except (OSError, ValueError, AttributeError):
        return None


def _device_lines(cfg: Any | None) -> list[str]:
    from arc_llama.arch import Arch, profile_for
    from arc_llama.binary import list_devices
    from arc_llama.launcher import build_env, vulkan_device_arg
    from arc_llama.onboarding import runtime_path

    gpu = next((g for g in cfg.gpus if g.enabled), None) if cfg is not None else None
    if cfg is None or gpu is None:
        return ["Chosen device: no enabled GPU in the config"]
    binary = runtime_path(cfg)
    if binary is None:
        return [f"Chosen device: none yet, no llama.cpp runtime installed ({gpu.backend})"]
    if gpu.backend == "vulkan":
        devices = list_devices(binary, "Vulkan")
        device = vulkan_device_arg([gpu], binary)
        if gpu.vulkan_index is not None:
            why = "vulkan_index in the config"
        elif device:
            why = "matched to the GPU by name or memory size"
        else:
            why = "no --device passed, so llama.cpp picks its default"
        chosen = device or "llama.cpp default"
        prefix = "Vulkan"
    else:
        arch = Arch(gpu.arch) if gpu.arch in {a.value for a in Arch} else Arch.UNKNOWN
        env = build_env(
            profile_for(arch), gpu, llama_server=binary, oneapi_setvars=getattr(cfg.paths, "oneapi_setvars", None)
        )
        devices = list_devices(binary, "SYCL", env=env)
        chosen = env.get("ONEAPI_DEVICE_SELECTOR", "unset")
        same = chosen == f"level_zero:{gpu.sycl_index}"
        why = f"sycl_index {gpu.sycl_index} in the config" if same else "matched to the GPU by name"
        prefix = "SYCL"
    listed = "; ".join(f"{prefix}{i} {name}" + (f" ({mib} MiB)" if mib else "") for i, name, mib in devices)
    return [
        f"llama.cpp {prefix} devices: {listed or 'none listed'}",
        f"Chosen device: {chosen} for {gpu.name or 'the configured GPU'} ({why})",
    ]


def newest_log(log_dir: Path | None, lines: int = DEFAULT_LOG_LINES) -> tuple[str, list[str]]:
    """Return the newest non-symlink ``*.log`` name in *log_dir* and its last *lines* lines."""
    if log_dir is None:
        return "", []
    try:
        logs = [
            p for p in Path(log_dir).expanduser().glob("*.log") if p.is_file() and not p.is_symlink()
        ]
    except OSError:
        return "", []
    if not logs:
        return "", []
    newest = max(logs, key=_mtime_of)
    return newest.name, _read_last_lines(newest, lines)


def _read_last_lines(path: Path, max_lines: int) -> list[str]:
    if max_lines <= 0:
        return []
    try:
        if path.is_symlink() or not path.is_file():
            return []
        text = read_log_tail(path, _MAX_REPORT_LOG_BYTES)
    except OSError:
        return []
    return text.splitlines()[-max_lines:]


def _mtime_of(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _combine_log_sources(sources: list[tuple[str, list[str]]], max_lines: int) -> tuple[str, list[str]]:
    non_empty = [(name, lines) for name, lines in sources if lines]
    if not non_empty:
        return "", []
    if len(non_empty) == 1:
        name, lines = non_empty[0]
        return name, lines[-max_lines:]
    budget = max(0, max_lines - len(non_empty))
    per_source = max(1, budget // len(non_empty)) if budget else 1
    combined: list[str] = []
    names: list[str] = []
    for name, lines in non_empty:
        names.append(name)
        combined.append(f"--- {name} ---")
        combined.extend(lines[-per_source:])
    return ", ".join(names), combined[-max_lines:] if len(combined) > max_lines else combined


def collect_context(
    cfg: Any | None,
    *,
    detected_gpus: Iterable[Any] | None = None,
    log_dir: Path | None = None,
    model: str | None = None,
    bline_home: Path | None = None,
    live_bline_builds: Mapping[str, str] | None = None,
    extra_secrets: Iterable[str] = (),
    run_bline_doctor: bool = False,
    bline_doctor_runner: Callable[..., Any] | None = None,
) -> ReportContext:
    """Gather a :class:`ReportContext` with optional B-Line version, logs, and routing notes."""
    from arc_llama.bline_support import (
        BLINE_ROUTING_LINES,
        _find_model,
        _is_safe_log_filename,
        collect_bline_diagnostics,
        collect_bline_secrets,
        find_bline_home_log_paths,
        has_bline_setup,
    )

    ctx = ReportContext()
    if detected_gpus is not None:
        ctx.gpus = gpu_lines_from_detected(detected_gpus)
    elif cfg is not None:
        ctx.gpus = gpu_lines_from_config(cfg.gpus)
    if cfg is not None:
        ctx.backends = sorted({g.backend for g in cfg.gpus if g.enabled})
        ctx.model_count = len(cfg.models)
        if log_dir is None and getattr(cfg.paths, "state_dir", None):
            log_dir = Path(cfg.paths.state_dir)

    effective_state_dir = (
        Path(cfg.paths.state_dir).expanduser()
        if (cfg is not None and getattr(cfg.paths, "state_dir", None))
        else log_dir
    )

    secrets = collect_bline_secrets(
        cfg,
        state_dir=effective_state_dir,
        bline_home=bline_home,
        extra_secrets=extra_secrets,
    )
    ctx.extra_secrets = tuple(secrets)

    target_model = _find_model(cfg, model)
    if target_model is not None:
        ctx.engine = target_model.engine

    bline_active = has_bline_setup(cfg, bline_home=bline_home, model_name=model)
    bline_home_logs = (
        find_bline_home_log_paths(cfg, bline_home=bline_home, state_dir=effective_state_dir)
        if bline_active
        else []
    )

    if bline_active:
        diag = collect_bline_diagnostics(
            cfg,
            state_dir=effective_state_dir,
            log_dir=log_dir,
            bline_home=bline_home,
            live_builds=live_bline_builds,
            extra_secrets=extra_secrets,
            model_name=model,
            run_doctor=run_bline_doctor,
            doctor_runner=bline_doctor_runner,
            _precollected_secrets=secrets,
        )
        ctx.bline_lines = list(diag.version_lines)
        if run_bline_doctor:
            ctx.bline_lines.append(f"B-Line doctor: {diag.doctor_status}")
        if diag.missing:
            ctx.bline_lines.append("B-Line missing: " + "; ".join(diag.missing))
        ctx.routing_lines = list(BLINE_ROUTING_LINES)

    if target_model is not None:
        filename = f"{target_model.name}.log"
        model_log_path = (
            Path(log_dir).expanduser() / filename
            if (log_dir is not None and _is_safe_log_filename(filename))
            else None
        )
        if target_model.engine == "bline":
            sources: list[tuple[str, list[str]]] = []
            if model_log_path is not None:
                model_lines = _read_last_lines(model_log_path, DEFAULT_LOG_LINES)
                if model_lines:
                    sources.append((model_log_path.name, model_lines))
            for home_log in bline_home_logs:
                lines = _read_last_lines(home_log, DEFAULT_LOG_LINES)
                if lines:
                    sources.append((f"bline/{home_log.name}", lines))
            ctx.log_name, ctx.log_lines = _combine_log_sources(sources, DEFAULT_LOG_LINES)
        else:
            if model_log_path is not None:
                lines = _read_last_lines(model_log_path, DEFAULT_LOG_LINES)
                ctx.log_name = model_log_path.name if lines else ""
                ctx.log_lines = lines
        return ctx

    # No explicit model: pick the newest log across log_dir and (when B-Line is active) B-Line home logs.
    newest_dir_path: Path | None = None
    if log_dir is not None:
        try:
            dir_logs = [p for p in Path(log_dir).expanduser().glob("*.log") if p.is_file() and not p.is_symlink()]
        except OSError:
            dir_logs = []
        if dir_logs:
            newest_dir_path = max(dir_logs, key=_mtime_of)

    bline_model_log_names = (
        {f"{m.name}.log" for m in cfg.models if m.engine == "bline"} if cfg is not None else set()
    )
    newest_is_bline_model = newest_dir_path is not None and newest_dir_path.name in bline_model_log_names
    newest_home_path = max(bline_home_logs, key=_mtime_of) if bline_home_logs else None
    prefer_bline = bline_active and (
        newest_is_bline_model
        or (newest_home_path is not None and (newest_dir_path is None or _mtime_of(newest_home_path) >= _mtime_of(newest_dir_path)))
    )
    if prefer_bline:
        ctx.engine = "bline"
        sources = []
        if newest_is_bline_model and newest_dir_path is not None:
            model_lines = _read_last_lines(newest_dir_path, DEFAULT_LOG_LINES)
            if model_lines:
                sources.append((newest_dir_path.name, model_lines))
        for home_log in bline_home_logs:
            lines = _read_last_lines(home_log, DEFAULT_LOG_LINES)
            if lines:
                sources.append((f"bline/{home_log.name}", lines))
        ctx.log_name, ctx.log_lines = _combine_log_sources(sources, DEFAULT_LOG_LINES)
    else:
        ctx.log_name, ctx.log_lines = newest_log(log_dir)
    return ctx


@dataclass
class ReportLink:
    url: str
    kind: str
    log_lines_included: int
    trimmed: bool


def _issue_url(ctx: ReportContext, title: str, description: str, log_lines: int) -> str:
    params = {
        "template": ISSUE_TEMPLATE,
        "title": title or "[Bug] ",
        "environment": ctx.environment_text(),
        "gpu": ctx.gpu_text(),
        "logs": ctx.log_text(log_lines),
    }
    if description:
        params["what-happened"] = description
    return f"{REPO_URL}/issues/new?{urlencode(params)}"


def _discussion_body(ctx: ReportContext, description: str, log_lines: int) -> str:
    return "\n\n".join(
        (
            "### What happened\n\n"
            + (description or "_Describe what you tried and what went wrong._"),
            "### Environment\n\n```text\n" + ctx.environment_text() + "\n```",
            "### GPU\n\n```text\n" + ctx.gpu_text() + "\n```",
            "### Log tail\n\n```text\n" + ctx.log_text(log_lines) + "\n```",
        )
    )


def _discussion_url(ctx: ReportContext, title: str, description: str, log_lines: int) -> str:
    params = {
        "category": DISCUSSION_CATEGORY,
        "title": title or "Problem: ",
        "body": _discussion_body(ctx, description, log_lines),
    }
    return f"{REPO_URL}/discussions/new?{urlencode(params)}"


def build_report_link(
    ctx: ReportContext,
    *,
    kind: str = "issue",
    title: str = "",
    description: str = "",
    max_length: int = MAX_URL_LENGTH,
) -> ReportLink:
    """Build the prefilled link, dropping old log lines until it fits."""
    if kind not in {"issue", "discussion"}:
        raise ValueError("kind must be 'issue' or 'discussion'")
    builder = _issue_url if kind == "issue" else _discussion_url
    title = redact(title, extra_secrets=ctx.extra_secrets)[:200]
    description = redact(description, extra_secrets=ctx.extra_secrets)[:1500]
    available = len(ctx.log_lines)
    lines = available
    url = builder(ctx, title, description, lines)
    # Shrink the log first; it is the least important part to keep whole.
    while len(url) > max_length and lines > MIN_LOG_LINES:
        lines = max(MIN_LOG_LINES, lines // 2)
        url = builder(ctx, title, description, lines)
    if len(url) > max_length:
        lines = 0
        url = builder(ctx, title, description[:300], lines)
    return ReportLink(
        url=url,
        kind=kind,
        log_lines_included=min(lines, available),
        trimmed=lines < available,
    )
