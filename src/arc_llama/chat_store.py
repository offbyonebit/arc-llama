"""Persistent chat-history store for arc-llama.

Chats are stored as individual JSON files under ``<state_dir>/chats``. Each
file contains a lightweight chat record with a message list so that the agent
can reference prior conversations.

Chats can optionally live in a folder (a subdirectory). Empty folder means the
legacy root directory, so existing flat chats keep working.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _validate_record(
    data: dict[str, Any], strings: tuple[str, ...], times: tuple[str, ...]
) -> None:
    if not isinstance(data, dict):
        raise ValueError("Chat records and messages must be JSON objects")
    for key in strings:
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"{key} must be a string")
    for key in times:
        if key in data:
            value = data[key]
            try:
                valid = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                )
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{key} must be a finite timestamp")


@dataclass
class ChatMessage:
    """A single message inside a chat."""

    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    images: list[str] = field(default_factory=list)
    thinking: str = ""
    status: str = "completed"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
        }
        if self.status != "completed":
            data["status"] = self.status
        if self.images:
            data["images"] = list(self.images)
        if self.thinking:
            data["thinking"] = self.thinking
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatMessage:
        _validate_record(data, ("role", "content", "thinking"), ("timestamp",))
        status = data.get("status", "completed")
        if status not in ("completed", "stopped", "interrupted"):
            raise ValueError("status must be completed, stopped, or interrupted")
        images = data.get("images", [])
        if not isinstance(images, list) or any(not isinstance(image, str) for image in images):
            raise ValueError("images must be an array of strings")
        return cls(
            role=data.get("role", ""),
            content=data.get("content", ""),
            timestamp=data.get("timestamp", time.time()),
            images=list(images),
            thinking=data.get("thinking", ""),
            status=status,
        )


def validate_compaction(value: Any, message_count: int) -> dict[str, Any] | None:
    """Validate the separate effective-context summary against the full transcript."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("compaction must be an object or null")
    boundary = value.get("boundary")
    summary = value.get("summary")
    if type(boundary) is not int or not 0 < boundary <= message_count:
        raise ValueError("compaction boundary must be within the transcript")
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 100_000:
        raise ValueError(
            "compaction summary must be a nonempty string of at most 100000 characters"
        )
    return {"boundary": boundary, "summary": summary}


@dataclass
class Chat:
    """A persisted conversation."""

    id: str
    title: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    messages: list[ChatMessage] = field(default_factory=list)
    folder: str = ""
    compaction: dict[str, Any] | None = None
    thinking_enabled: bool = True
    version: int = 1
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [m.to_dict() for m in self.messages],
            "folder": self.folder,
            "compaction": self.compaction,
            "thinking_enabled": self.thinking_enabled,
            "version": self.version,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chat:
        _validate_record(data, ("id", "title"), ("created_at", "updated_at"))
        if data.get("folder") is not None and not isinstance(data["folder"], str):
            raise ValueError("folder must be a string")
        if data.get("model") is not None and not isinstance(data["model"], str):
            raise ValueError("model must be a string")
        if not isinstance(data.get("messages", []), list):
            raise ValueError("messages must be an array")
        if not isinstance(data.get("thinking_enabled", True), bool):
            raise ValueError("thinking_enabled must be a boolean")
        version = data.get("version", 1)
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        return cls(
            id=data.get("id", ""),
            title=data.get("title", "Untitled chat"),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            messages=[ChatMessage.from_dict(m) for m in data.get("messages", [])],
            folder=data.get("folder", "") or "",
            compaction=validate_compaction(data.get("compaction"), len(data.get("messages", []))),
            thinking_enabled=data.get("thinking_enabled", True),
            version=version,
            model=data.get("model", "") or "",
        )

    def summary(self) -> dict[str, Any]:
        """Return a lightweight summary without full message contents."""
        return {
            "id": self.id,
            "title": self.title,
            "folder": self.folder,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "message_count": len(self.messages),
            "version": self.version,
            "model": self.model,
        }


class ChatStore:
    """On-disk JSON store for chat histories."""

    IGNORE_PATTERNS = (".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist")

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path_cache: dict[str, Path] = {}
        self._summary_cache: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}

    @staticmethod
    def _sanitize(name: str) -> str:
        """Make a user-provided name safe for the filesystem."""
        if not isinstance(name, str):
            raise ValueError("Chat IDs and folders must be strings")
        safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
        if safe in ("", ".", ".."):
            raise ValueError("Chat IDs and folders cannot be empty or reserved path components")
        return safe

    def _folder_path(self, folder: str) -> Path:
        """Return the directory for a folder; empty folder means the root."""
        if not folder:
            return self.directory
        return self.directory / self._sanitize(folder)

    def _chat_path(self, chat_id: str, folder: str) -> Path:
        """Return the path to a chat file, normalising the id."""
        safe_id = self._sanitize(chat_id)
        return self._folder_path(folder) / f"{safe_id}.json"

    def _find_chat_path(self, chat_id: str) -> Path | None:
        """Locate a chat file anywhere in the store by id."""
        safe_id = self._sanitize(chat_id)
        cached = self._path_cache.get(safe_id)
        if cached is not None:
            if cached.is_file():
                return cached
            self._path_cache.pop(safe_id, None)

        # Most older chats live at the store root, so check that path before
        # walking folders. Keep the recursive lookup for folder and legacy
        # layouts, but stop as soon as the matching file is found.
        root_path = self.directory / f"{safe_id}.json"
        if root_path.is_file():
            self._path_cache[safe_id] = root_path
            return root_path

        for path in self.directory.rglob(f"{safe_id}.json"):
            if path.is_file():
                self._path_cache[safe_id] = path
                return path
        return None

    def create(
        self,
        chat_id: str,
        title: str,
        messages: list[ChatMessage] | None = None,
        *,
        folder: str = "",
        thinking_enabled: bool = True,
        model: str = "",
    ) -> Chat:
        """Create a new chat. Raises ``FileExistsError`` if it already exists."""
        if self._find_chat_path(chat_id) is not None:
            raise FileExistsError(f"Chat already exists: {chat_id}")
        now = time.time()
        chat = Chat(
            id=chat_id,
            title=title,
            created_at=now,
            updated_at=now,
            messages=list(messages or []),
            folder=folder,
            thinking_enabled=thinking_enabled,
            model=model,
        )
        self._save(chat)
        return chat

    def get(self, chat_id: str) -> Chat | None:
        """Load a chat by id. Returns None if not found."""
        path = self._find_chat_path(chat_id)
        if path is None:
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Chat.from_dict(data)
        except (OSError, ValueError, TypeError):
            return None

    def save(self, chat: Chat) -> None:
        """Persist a chat, updating ``updated_at`` and incrementing ``version``.

        If the chat has been moved to a different folder, the old file is
        removed.
        """
        prev_updated_at = chat.updated_at
        prev_version = chat.version
        chat.updated_at = time.time()
        chat.version = prev_version + 1
        try:
            old_path = self._find_chat_path(chat.id)
            new_path = self._chat_path(chat.id, chat.folder)
            new_path.parent.mkdir(parents=True, exist_ok=True)
            self._write(new_path, chat)
        except Exception:
            chat.updated_at = prev_updated_at
            chat.version = prev_version
            raise
        if old_path is not None and old_path != new_path:
            old_path.unlink()
            self._summary_cache.pop(old_path, None)
            self._path_cache[self._sanitize(chat.id)] = new_path
            self._prune_empty_folders()

    def _save(self, chat: Chat) -> None:
        """Persist a chat without the move-detection logic."""
        path = self._chat_path(chat.id, chat.folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write(path, chat)

    def _write(self, path: Path, chat: Chat) -> None:
        data = chat.to_dict()
        Chat.from_dict(data)  # Validate before replacing a working record.
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
            self._summary_cache.pop(path, None)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def move(self, chat_id: str, folder: str) -> Chat:
        """Move an existing chat to a different folder."""
        chat = self.get(chat_id)
        if chat is None:
            raise FileNotFoundError(f"Chat not found: {chat_id}")
        chat.folder = folder
        self.save(chat)
        return chat

    def delete(self, chat_id: str) -> bool:
        """Delete a chat. Returns True if it existed."""
        path = self._find_chat_path(chat_id)
        if path is None:
            return False
        path.unlink()
        self._summary_cache.pop(path, None)
        self._path_cache.pop(self._sanitize(chat_id), None)
        self._prune_empty_folders()
        return True

    def _prune_empty_folders(self) -> None:
        """Remove empty folder subdirectories left behind by moves/deletes."""
        if not self.directory.exists():
            return
        for path in sorted(self.directory.iterdir(), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()

    def list_chats(self, folder: str | None = None) -> list[Chat]:
        """Return stored chats sorted by updated_at descending.

        If ``folder`` is None, all chats are returned. Pass an empty string
        for the root folder only.
        """
        if folder is None:
            paths = self.directory.rglob("*.json")
        else:
            paths = self._folder_path(folder).glob("*.json")

        chats: list[Chat] = []
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                chats.append(Chat.from_dict(data))
            except (OSError, ValueError, TypeError):
                continue
        return sorted(chats, key=lambda c: c.updated_at, reverse=True)

    def list_summaries(self, folder: str | None = None) -> list[dict[str, Any]]:
        """Reuse unchanged chat summaries without decoding message histories."""
        paths = list(
            self.directory.rglob("*.json")
            if folder is None
            else self._folder_path(folder).glob("*.json")
        )
        if folder is None:
            present = set(paths)
            self._summary_cache = {
                path: value for path, value in self._summary_cache.items() if path in present
            }
        summaries = []
        for path in paths:
            try:
                info = path.stat()
                stamp = (info.st_mtime_ns, info.st_size)
                cached = self._summary_cache.get(path)
                if cached is not None and cached[0] == stamp:
                    summary = cached[1]
                else:
                    chat = Chat.from_dict(json.loads(path.read_text(encoding="utf-8")))
                    summary = chat.summary()
                    self._summary_cache[path] = (stamp, summary)
                summaries.append(dict(summary))
            except (OSError, ValueError, TypeError):
                self._summary_cache.pop(path, None)
        return sorted(summaries, key=lambda item: item["updated_at"], reverse=True)

    def list_folders(self) -> list[dict[str, Any]]:
        """Return all folders with chat counts, sorted by name.

        The root/legacy folder is reported as ``{"name": "", "count": n}``.
        """
        counts: dict[str, int] = {}
        for chat in self.list_summaries():
            folder = chat["folder"]
            counts[folder] = counts.get(folder, 0) + 1
        return [{"name": name, "count": count} for name, count in sorted(counts.items())]

    def search(
        self,
        query: str,
        *,
        limit: int = 20,
        folder: str | None = None,
    ) -> list[tuple[Chat, list[int]]]:
        """Search chat titles and message contents for *query*.

        Returns a list of ``(chat, matching_message_indices)`` tuples, ordered by
        most recently updated chat first. The query is matched case-insensitively
        and supports no special syntax.
        """
        query_lower = query.lower()
        results: list[tuple[Chat, list[int]]] = []
        for chat in self.list_chats(folder=folder):
            matches: list[int] = []
            if query_lower in chat.title.lower():
                matches.append(-1)
            for idx, msg in enumerate(chat.messages):
                if query_lower in msg.content.lower():
                    matches.append(idx)
            if matches:
                results.append((chat, matches[:limit]))
        return results[:limit]

    def export_all(self) -> list[dict[str, Any]]:
        """Return every stored chat as a list of plain dicts."""
        return [chat.to_dict() for chat in self.list_chats()]

    def import_chats(
        self,
        data: list[dict[str, Any]],
        *,
        overwrite: bool = False,
    ) -> dict[str, int | list[str]]:
        """Import a list of chat dicts.

        Args:
            data: list of chat dicts in the format produced by ``Chat.to_dict``.
            overwrite: if True, replace an existing chat with the same id.

        Returns:
            A summary dict with ``imported``, ``skipped``, ``errors`` counts.
        """
        imported = 0
        skipped = 0
        errors: list[str] = []
        for item in data:
            if not isinstance(item, dict):
                errors.append("skipped non-dict entry")
                continue
            chat_id = item.get("id")
            if not chat_id:
                errors.append("skipped chat with missing id")
                continue
            try:
                chat = Chat.from_dict(item)
                existing_path = self._find_chat_path(chat_id)
                if existing_path is not None and not overwrite:
                    skipped += 1
                    continue
                if existing_path is not None:
                    existing = self.get(chat_id)
                    if existing is not None:
                        chat.version = max(chat.version, existing.version)
                    self.save(chat)
                else:
                    self._save(chat)
            except (OSError, TypeError, ValueError) as e:
                errors.append(f"{chat_id}: could not import chat ({e})")
                continue
            imported += 1
        return {
            "imported": imported,
            "skipped": skipped,
            "errors": len(errors),
            "error_details": errors,
        }
