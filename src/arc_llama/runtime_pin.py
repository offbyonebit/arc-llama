"""The llama.cpp builds that Arc Llama installs by default, per OS and backend.

Kept in its own module so the command line can show it without importing the
installer. Each ``(os_name, backend)`` path can move independently once its
hardware gate passes; ``--runtime-version latest`` still asks for the newest
build that has the needed download.
"""

from __future__ import annotations

import sys

LLAMA_CPP_BUILD = "b12986"

PINNED_BUILDS: dict[tuple[str, str], str] = {
    ("linux", "vulkan"): "b12986",
    ("windows", "vulkan"): "b12986",
    ("linux", "sycl"): "b12986",
    ("windows", "sycl"): "b12986",
}


def pinned_build(os_name: str | None = None, backend: str = "vulkan") -> str:
    """Return the pinned llama.cpp release tag for ``(os_name, backend)``."""
    if os_name is None:
        os_name = "windows" if sys.platform == "win32" else "linux"
    return PINNED_BUILDS.get((os_name.lower(), backend.lower()), LLAMA_CPP_BUILD)
