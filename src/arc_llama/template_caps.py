"""Persistent, non-blocking cache of GGUF chat-template capabilities (tools/thinking)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from arc_llama.gguf_meta import (
    detect_template_capabilities,
    detect_thinking_mode,
    read_chat_template_checked,
)

log = logging.getLogger("arc_llama.template_caps")

_CACHE_FILENAME = "template-caps.json"
_FAILURE_COOLDOWN_S = 30.0
_VALID_THINKING_MODES = frozenset({"enable_thinking", "effort_none", "effort_low", "none"})


def stat_key(path: str | Path) -> tuple[str, int, int] | None:
    try:
        resolved = Path(path).expanduser().resolve()
        st = resolved.stat()
        return str(resolved), int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return None


_stat_key = stat_key


class TemplateCapsCache:
    """Cache ``(supports_tools, supports_thinking)`` and ``thinking_mode`` by file stat.

    ``get_cached()`` and ``get_cached_thinking_mode()`` never read GGUF files so HTTP list
    endpoints stay fast and non-blocking. Unseen, stale, or legacy entries are probed off
    the event loop via ``schedule_refresh()``.
    """

    def __init__(self, state_dir: Path | None) -> None:
        self._path: Path | None = (
            Path(state_dir).expanduser() / _CACHE_FILENAME if state_dir is not None else None
        )
        self._entries: dict[str, dict[str, Any]] = {}
        self._failed_until: dict[str, tuple[int, int, float]] = {}
        self._inflight: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._closed = False
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if self._path is None:
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(raw, dict):
            return
        for key, entry in raw.items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                continue
            size = entry.get("size")
            mtime_ns = entry.get("mtime_ns")
            tools = entry.get("tools")
            thinking = entry.get("thinking")
            thinking_mode = entry.get("thinking_mode")
            if (
                isinstance(size, int)
                and not isinstance(size, bool)
                and isinstance(mtime_ns, int)
                and not isinstance(mtime_ns, bool)
                and isinstance(tools, bool)
                and isinstance(thinking, bool)
            ):
                loaded: dict[str, Any] = {
                    "size": size,
                    "mtime_ns": mtime_ns,
                    "tools": tools,
                    "thinking": thinking,
                }
                if isinstance(thinking_mode, str) and thinking_mode in _VALID_THINKING_MODES:
                    loaded["thinking_mode"] = thinking_mode
                self._entries[key] = loaded

    def _save_locked(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(self._entries, indent=2, sort_keys=True).encode("utf-8")
            fd, tmp_name = tempfile.mkstemp(
                prefix=".template-caps-", suffix=".tmp", dir=str(self._path.parent)
            )
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                if os.name == "nt":
                    deadline = time.monotonic() + 0.5
                    while True:
                        try:
                            os.replace(tmp_name, self._path)
                            break
                        except PermissionError:
                            if time.monotonic() > deadline:
                                raise
                            time.sleep(0.01)
                else:
                    os.replace(tmp_name, self._path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except OSError:
            log.debug("could not persist template-caps cache", exc_info=True)

    def get_cached(
        self, path: str | Path, *, pre_stat: tuple[str, int, int] | None = None
    ) -> tuple[bool, bool] | None:
        """Return cached ``(tools, thinking)`` when the file stat still matches, else ``None``."""
        info = pre_stat if pre_stat is not None else stat_key(path)
        if info is None:
            return None
        resolved, size, mtime_ns = info
        with self._lock:
            entry = self._entries.get(resolved)
            if entry is None:
                return None
            if entry["size"] != size or entry["mtime_ns"] != mtime_ns:
                return None
            return bool(entry["tools"]), bool(entry["thinking"])

    def get_cached_thinking_mode(
        self, path: str | Path, *, pre_stat: tuple[str, int, int] | None = None
    ) -> str | None:
        """Return cached ``thinking_mode`` when file stat matches and mode is populated."""
        info = pre_stat if pre_stat is not None else stat_key(path)
        if info is None:
            return None
        resolved, size, mtime_ns = info
        with self._lock:
            entry = self._entries.get(resolved)
            if entry is None:
                return None
            if entry["size"] != size or entry["mtime_ns"] != mtime_ns:
                return None
            mode = entry.get("thinking_mode")
            return mode if isinstance(mode, str) and mode in _VALID_THINKING_MODES else None

    def record(
        self,
        path: str | Path,
        caps: tuple[bool, bool],
        *,
        pre_stat: tuple[str, int, int] | None = None,
        thinking_mode: str | None = None,
    ) -> None:
        """Store ``(tools, thinking)`` (and optional ``thinking_mode``) for ``path``."""
        info = pre_stat if pre_stat is not None else stat_key(path)
        if info is None:
            return
        resolved, size, mtime_ns = info
        tools, thinking = bool(caps[0]), bool(caps[1])
        valid_mode = (
            thinking_mode
            if isinstance(thinking_mode, str) and thinking_mode in _VALID_THINKING_MODES
            else None
        )
        with self._lock:
            if self._closed:
                return
            self._failed_until.pop(resolved, None)
            existing = self._entries.get(resolved)
            if (
                valid_mode is None
                and existing is not None
                and existing["size"] == size
                and existing["mtime_ns"] == mtime_ns
            ):
                existing_mode = existing.get("thinking_mode")
                if isinstance(existing_mode, str) and existing_mode in _VALID_THINKING_MODES:
                    valid_mode = existing_mode
            new_entry: dict[str, Any] = {
                "size": size,
                "mtime_ns": mtime_ns,
                "tools": tools,
                "thinking": thinking,
            }
            if valid_mode is not None:
                new_entry["thinking_mode"] = valid_mode
            if existing == new_entry:
                return
            self._entries[resolved] = new_entry
            self._save_locked()

    def _mark_failed(self, info: tuple[str, int, int]) -> None:
        resolved, size, mtime_ns = info
        with self._lock:
            self._failed_until[resolved] = (size, mtime_ns, time.monotonic() + _FAILURE_COOLDOWN_S)

    def _probe_and_record(self, path_str: str) -> None:
        pre_stat = stat_key(path_str)
        if pre_stat is None:
            return
        ok, template = read_chat_template_checked(path_str)
        if not ok:
            self._mark_failed(pre_stat)
            return
        caps = detect_template_capabilities(template)
        thinking_mode = detect_thinking_mode(template)
        self.record(path_str, caps, pre_stat=pre_stat, thinking_mode=thinking_mode)

    def schedule_refresh(
        self,
        paths: Iterable[str | Path],
        *,
        pre_stats: Mapping[str, tuple[str, int, int] | None] | None = None,
    ) -> None:
        """Schedule background template inspection for uncached, stale, or legacy GGUF files."""
        with self._lock:
            if self._closed:
                return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        now = time.monotonic()
        for raw in paths:
            if not raw:
                continue
            key_str = str(raw)
            if pre_stats is not None and key_str in pre_stats:
                info = pre_stats[key_str]
            else:
                info = stat_key(raw)
            if info is None:
                continue
            resolved, size, mtime_ns = info
            with self._lock:
                if self._closed:
                    return
                entry = self._entries.get(resolved)
                if (
                    entry is not None
                    and entry["size"] == size
                    and entry["mtime_ns"] == mtime_ns
                    and isinstance(entry.get("thinking_mode"), str)
                    and entry["thinking_mode"] in _VALID_THINKING_MODES
                ):
                    continue
                failed = self._failed_until.get(resolved)
                if failed is not None and failed[0] == size and failed[1] == mtime_ns and now < failed[2]:
                    continue
            if resolved in self._inflight:
                continue
            self._inflight.add(resolved)

            async def _worker(target: str = resolved) -> None:
                try:
                    await asyncio.to_thread(self._probe_and_record, target)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.debug("template capability probe failed for %s", target, exc_info=True)
                finally:
                    self._inflight.discard(target)

            task = loop.create_task(_worker())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def aclose(self) -> None:
        """Cancel and await any pending background template probes."""
        with self._lock:
            self._closed = True
        pending = list(self._tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        self._inflight.clear()
