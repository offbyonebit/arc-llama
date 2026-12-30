"""Build copy-pasteable install and upgrade commands matching how Arc Llama was installed."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Iterable

_EXTRA_MODULES: dict[str, tuple[str, ...]] = {
    "tui": ("textual",),
    "semantic": ("fastembed",),
    "documents": ("docx", "openpyxl", "pptx"),
    "mcp": ("mcp",),
}
_PIPX_RE = re.compile(r"(?:^|/)pipx/venvs/arc-llama(?:/|$|\n)")
_UV_RE = re.compile(r"(?:^|/)uv/tools/arc-llama(?:/|$|\n)")


def detect_install_method(
    sys_prefix: str | None = None,
    sys_executable: str | None = None,
) -> str:
    """Return ``'pipx'``, ``'uv'``, or ``'pip'`` based on the active environment path."""
    prefix = (sys_prefix if sys_prefix is not None else sys.prefix).replace("\\", "/").lower()
    exe = (
        (sys_executable if sys_executable is not None else sys.executable)
        .replace("\\", "/")
        .lower()
    )
    combined = f"{prefix}\n{exe}"
    if _PIPX_RE.search(combined):
        return "pipx"
    if _UV_RE.search(combined):
        return "uv"
    return "pip"


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ValueError:
        return False


def detect_installed_extras() -> list[str]:
    """Return the optional extras whose marker modules are importable in this environment."""
    return [
        extra
        for extra, modules in _EXTRA_MODULES.items()
        if all(_module_available(mod) for mod in modules)
    ]


def install_command(
    extra: str | None = None,
    *,
    upgrade: bool = False,
    sys_prefix: str | None = None,
    sys_executable: str | None = None,
    installed_extras: Iterable[str] | None = None,
) -> str:
    """Return a shell command using double quotes that works on Linux, macOS, and Windows cmd."""
    method = detect_install_method(sys_prefix=sys_prefix, sys_executable=sys_executable)
    if not extra:
        if upgrade:
            if method == "pipx":
                return "pipx upgrade arc-llama"
            if method == "uv":
                return "uv tool upgrade arc-llama"
            return "pip install -U arc-llama"
        if method == "pipx":
            return "pipx install arc-llama"
        if method == "uv":
            return "uv tool install arc-llama"
        return "pip install arc-llama"

    extras = set(installed_extras) if installed_extras is not None else set(detect_installed_extras())
    extras.add(extra)
    spec = f"arc-llama[{','.join(sorted(extras))}]"
    if method == "pipx":
        return f'pipx install --force "{spec}"'
    if method == "uv":
        return f'uv tool install --upgrade "{spec}"'
    return f'pip install "{spec}"'
