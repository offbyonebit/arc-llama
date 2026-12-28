"""Per-client API keys for the inference API.

Keys are stored hashed in ``<state_dir>/api-keys.json`` (mode 0600), never in
``config.toml``. The plaintext is shown once, when the key is created.

Enforcement (see ``server._require_client``): once at least one key exists,
callers that are not on loopback must present a key or the admin token as
``Authorization: Bearer <key>``. Loopback callers are always allowed, so the
bundled UI, the TUI, and local tools keep working without configuration.
A key file that exists but can't be read counts as "keys exist": remote callers
stay out and the file is left alone until someone restores or deletes it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger("arc_llama.api_keys")

KEY_PREFIX = "arc_"
FILE_NAME = "api-keys.json"
QR_FILE_NAME = "qr-login-key"
QR_KEY_NAME = "qr"
_FLUSH_INTERVAL_SECONDS = 30.0


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass
class ApiKey:
    id: str
    name: str
    sha256: str
    created_at: float
    last_used_at: float | None = None
    requests: int = 0

    def public(self) -> dict[str, object]:
        """Everything except the hash."""
        data = asdict(self)
        data.pop("sha256")
        return data


class ApiKeyStore:
    """Thread-safe key registry backed by one JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._keys: dict[str, ApiKey] = {}
        self._damaged = False
        self._dirty = False
        self._last_flush = time.monotonic()
        self._file_version: tuple[int, int, int, int] | None = None
        self._load()

    @classmethod
    def for_state_dir(cls, state_dir: str | Path) -> ApiKeyStore:
        return cls(Path(state_dir).expanduser() / FILE_NAME)

    def _file_stamp(self) -> tuple[int, int, int, int] | None:
        try:
            stat = self.path.stat()
            # Atomic replacements can share an mtime on coarse filesystems.
            # Include identity and size so a revoked key cannot remain cached.
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        except OSError:
            return None

    def _refresh_locked(self) -> None:
        """Pick up keys created or revoked by another process (the CLI)."""
        if self._damaged or self._file_stamp() != self._file_version:
            usage = {k.id: (k.requests, k.last_used_at) for k in self._keys.values()}
            self._keys = {}
            self._load()
            for key in self._keys.values():
                if key.id in usage:
                    key.requests, key.last_used_at = max(
                        usage[key.id],
                        (key.requests, key.last_used_at),
                        key=lambda pair: pair[0],
                    )

    def _load(self) -> None:
        self._file_version = self._file_stamp()
        was_damaged, self._damaged = self._damaged, True
        try:
            entries = json.loads(self.path.read_text(encoding="utf-8-sig"))["keys"]
            if not isinstance(entries, list):
                raise ValueError("'keys' is not a list")
        except FileNotFoundError:
            self._damaged = False
            return
        except Exception as exc:  # whatever is wrong with it, don't open the server
            if not was_damaged:
                log.error("%s (%s)", self._damaged_message(), exc)
            return
        self._damaged = False
        for entry in entries:
            try:
                key = ApiKey(
                    id=str(entry["id"]),
                    name=str(entry["name"]),
                    sha256=str(entry["sha256"]),
                    created_at=float(entry["created_at"]),
                    last_used_at=(
                        float(entry["last_used_at"]) if entry.get("last_used_at") else None
                    ),
                    requests=int(entry.get("requests", 0)),
                )
            except Exception:
                self._damaged = True
                continue
            self._keys[key.id] = key
        if self._damaged and not was_damaged:
            log.error("%s", self._damaged_message())

    def _damaged_message(self) -> str:
        return (
            f"The API key file {self.path} is damaged or can't be read, so remote access needs "
            "the admin token. Restore the file, or delete it and create new keys."
        )

    @property
    def damaged(self) -> str:
        """Why keys can't be changed right now, or an empty string."""
        with self._lock:
            self._refresh_locked()
            return self._damaged_message() if self._damaged else ""

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        data = {"schema": 1, "keys": [asdict(k) for k in self._keys.values()]}
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())  # a power cut must not leave an empty key file
        os.replace(tmp, self.path)
        self._file_version = self._file_stamp()
        self._dirty = False
        self._last_flush = time.monotonic()

    def __bool__(self) -> bool:
        """Whether remote callers need a key."""
        return len(self) > 0 or self._damaged

    def __len__(self) -> int:
        with self._lock:
            self._refresh_locked()
            return len(self._keys)

    def list(self) -> list[dict[str, object]]:
        with self._lock:
            self._refresh_locked()
            return [k.public() for k in sorted(self._keys.values(), key=lambda k: k.created_at)]

    def create(self, name: str) -> tuple[ApiKey, str]:
        """Create a key and return it with its plaintext (shown only now)."""
        name = name.strip()
        if not name or len(name) > 64:
            raise ValueError("key name must be 1..64 characters")
        plaintext = KEY_PREFIX + secrets.token_urlsafe(32)
        key = ApiKey(
            id=secrets.token_hex(4),
            name=name,
            sha256=_digest(plaintext),
            created_at=time.time(),
        )
        with self._lock:
            self._refresh_locked()
            if self._damaged:
                raise ValueError(self._damaged_message())
            while key.id in self._keys:
                key.id = secrets.token_hex(4)
            self._keys[key.id] = key
            self._save_locked()
        return key, plaintext

    def revoke(self, key_id: str) -> bool:
        with self._lock:
            self._refresh_locked()
            if self._damaged:
                raise ValueError(self._damaged_message())
            if self._keys.pop(key_id, None) is None:
                return False
            self._save_locked()
            return True

    def qr_key(self) -> str:
        """Plaintext of the key the System tab QR carries, kept 0600 beside the hashes.

        Minted once and reused across restarts. Revoking it logs those phones
        out; the next QR then mints a fresh one.
        """
        path = self.path.with_name(QR_FILE_NAME)
        try:
            saved = path.read_text(encoding="utf-8").strip()
        except OSError:
            saved = ""
        with self._lock:
            self._refresh_locked()
            if saved and any(k.sha256 == _digest(saved) for k in self._keys.values()):
                return saved
            stale = [k.id for k in self._keys.values() if k.name == QR_KEY_NAME]
        for key_id in stale:
            self.revoke(key_id)
        _key, plaintext = self.create(QR_KEY_NAME)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(plaintext + "\n")
        return plaintext

    def verify(self, presented: str) -> ApiKey | None:
        """Return the matching key and record its use, or None."""
        if not presented:
            return None
        digest = _digest(presented)
        with self._lock:
            self._refresh_locked()
            match = None
            for key in self._keys.values():
                # Compare every entry so timing does not reveal position.
                if secrets.compare_digest(key.sha256, digest):
                    match = key
            if match is None:
                return None
            match.requests += 1
            match.last_used_at = time.time()
            self._dirty = True
            if time.monotonic() - self._last_flush > _FLUSH_INTERVAL_SECONDS:
                self._flush_locked()
            return match

    def _flush_locked(self) -> None:
        if self._damaged:
            return
        try:
            self._save_locked()
        except OSError as exc:
            log.warning("could not record API key usage: %s", exc)

    def flush(self) -> None:
        with self._lock:
            # Pick up keys created or revoked since the last request; saving
            # the old list would undo that. Don't bring back a deleted file.
            self._refresh_locked()
            if self._dirty and self._file_version is not None:
                self._flush_locked()
