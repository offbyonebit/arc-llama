"""Checkpoint / rollback support for the agent.

A checkpoint is a snapshot of the project root taken before the first
destructive operation in a run. It lets the user revert the agent's file
changes if something goes wrong.

Checkpoints are retained with bounded disk usage: per-run count and age
limits evict old snapshots automatically, and an optional global size cap
can trim the oldest checkpoints across all runs.
"""

from __future__ import annotations

import builtins
import fnmatch
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("arc_llama.agent.checkpoints")


@dataclass
class Checkpoint:
    """Metadata for a single checkpoint."""

    id: str
    run_id: str
    created_at: float
    files: list[str]


class CheckpointStore:
    """Stores per-run file checkpoints on disk with retention limits."""

    IGNORE_PATTERNS = (".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist")

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        max_per_run: int = 10,
        max_age_days: float = 7.0,
        max_total_size_mb: float | None = None,
    ) -> None:
        self.base_dir = Path(base_dir or ".arc_llama_checkpoints")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.max_per_run = max(1, int(max_per_run))
        self.max_age_days = max(0.0, float(max_age_days))
        self.max_total_size_mb = max_total_size_mb

    @property
    def max_age_seconds(self) -> float:
        return self.max_age_days * 24 * 60 * 60

    @property
    def max_total_size_bytes(self) -> int | None:
        if self.max_total_size_mb is None:
            return None
        return max(0, int(self.max_total_size_mb * 1024 * 1024))

    def _run_dir(self, run_id: str) -> Path:
        return self.base_dir / run_id

    @staticmethod
    def _checkpoint_size(cp_dir: Path) -> int:
        """Return the total byte size of a checkpoint directory."""
        total = 0
        if not cp_dir.exists():
            return 0
        try:
            for path in cp_dir.rglob("*"):
                if path.is_file():
                    try:
                        total += path.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    def _delete_checkpoint(self, run_id: str, checkpoint_id: str) -> None:
        """Remove a checkpoint directory and log the eviction."""
        cp_dir = self._run_dir(run_id) / checkpoint_id
        if not cp_dir.exists():
            return
        try:
            shutil.rmtree(cp_dir)
            log.info("Evicted checkpoint %s for run %s", checkpoint_id, run_id)
        except OSError as e:
            log.warning("Failed to evict checkpoint %s/%s: %s", run_id, checkpoint_id, e)

        # Clean up empty run directories so list() stays tidy.
        run_dir = self._run_dir(run_id)
        try:
            if run_dir.exists() and not any(run_dir.iterdir()):
                run_dir.rmdir()
        except OSError:
            pass

    def _all_checkpoints(self) -> list[tuple[str, str, float, Path]]:
        """Return (run_id, checkpoint_id, created_at, cp_dir) for all checkpoints."""
        result: list[tuple[str, str, float, Path]] = []
        if not self.base_dir.exists():
            return result
        for run_dir in self.base_dir.iterdir():
            if not run_dir.is_dir():
                continue
            for cp_dir in run_dir.iterdir():
                if not cp_dir.is_dir():
                    continue
                meta_path = cp_dir / "meta.json"
                created_at: float = 0.0
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        created_at = float(meta.get("created_at", 0))
                    except (json.JSONDecodeError, OSError):
                        pass
                result.append((run_dir.name, cp_dir.name, created_at, cp_dir))
        return result

    def _evict_run(self, run_id: str, now: float) -> None:
        """Apply per-run count and age limits for a single run."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return

        checkpoints = self._all_checkpoints_for_run(run_id)
        if not checkpoints:
            return

        # Sort newest first so eviction always removes the oldest entries.
        checkpoints.sort(key=lambda x: x[2], reverse=True)

        kept: list[tuple[str, float]] = []
        for cp_id, created_at, _ in checkpoints:
            if self.max_age_seconds and (now - created_at) > self.max_age_seconds:
                self._delete_checkpoint(run_id, cp_id)
                continue
            kept.append((cp_id, created_at))

        # Enforce per-run count, removing the oldest first.
        while len(kept) > self.max_per_run:
            oldest_id, _ = kept.pop()
            self._delete_checkpoint(run_id, oldest_id)

    def _all_checkpoints_for_run(self, run_id: str) -> list[tuple[str, float, Path]]:
        """Return (checkpoint_id, created_at, cp_dir) for a run."""
        run_dir = self._run_dir(run_id)
        result: list[tuple[str, float, Path]] = []
        if not run_dir.exists():
            return result
        for cp_dir in run_dir.iterdir():
            if not cp_dir.is_dir():
                continue
            meta_path = cp_dir / "meta.json"
            created_at = 0.0
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    created_at = float(meta.get("created_at", 0))
                except (json.JSONDecodeError, OSError):
                    pass
            result.append((cp_dir.name, created_at, cp_dir))
        return result

    def _evict_global(self, now: float) -> None:
        """Apply the global size cap by removing oldest checkpoints first."""
        if self.max_total_size_bytes is None:
            return

        checkpoints = self._all_checkpoints()
        total = sum(self._checkpoint_size(cp_dir) for _, _, _, cp_dir in checkpoints)
        if total <= self.max_total_size_bytes:
            return

        # Oldest first across all runs.
        checkpoints.sort(key=lambda x: x[2])
        for run_id, cp_id, _, cp_dir in checkpoints:
            if total <= self.max_total_size_bytes:
                break
            size = self._checkpoint_size(cp_dir)
            self._delete_checkpoint(run_id, cp_id)
            total -= size

    @classmethod
    def _is_ignored_name(cls, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in cls.IGNORE_PATTERNS)

    def _excluded_dirs(self, root: Path) -> set[Path]:
        from arc_llama.config import default_state_dir

        candidates: list[Path] = []
        try:
            base_resolved = self.base_dir.resolve()
            candidates.append(base_resolved)
            if base_resolved.name == "checkpoints" and base_resolved.parent.name == "arc-llama":
                candidates.append(base_resolved.parent)
        except OSError:
            pass
        try:
            candidates.append(default_state_dir().resolve())
        except OSError:
            pass
        return {c for c in candidates if c != root and c.is_relative_to(root)}

    @staticmethod
    def _is_excluded_dir(path: Path, excluded: set[Path]) -> bool:
        if not excluded:
            return False
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return any(resolved == exc or resolved.is_relative_to(exc) for exc in excluded)

    def create(self, run_id: str, root: Path) -> Checkpoint:
        """Snapshot the whole project root before any changes are made."""
        root = root.resolve()
        ts = time.time()
        checkpoint_id = str(int(ts * 1000))
        cp_dir = self._run_dir(run_id) / checkpoint_id
        # Sub-millisecond checkpoints can collide; bump the id until free.
        while cp_dir.exists():
            checkpoint_id = str(int(checkpoint_id) + 1)
            cp_dir = self._run_dir(run_id) / checkpoint_id
        files_dir = cp_dir / "files"
        files_dir.mkdir(parents=True, exist_ok=True)

        existing_files: list[str] = []
        existing_dirs: list[str] = []
        skipped_dirs: list[str] = []
        excluded = self._excluded_dirs(root)

        if root.exists():
            for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
                current = Path(dirpath)
                for d in list(dirnames):
                    sub = current / d
                    rel = sub.relative_to(root).as_posix()
                    if sub.is_symlink():
                        dirnames.remove(d)
                        existing_files.append(rel)
                    elif self._is_ignored_name(d) or self._is_excluded_dir(sub, excluded):
                        dirnames.remove(d)
                        skipped_dirs.append(rel)
                    else:
                        existing_dirs.append(rel)
                        (files_dir / rel).mkdir(parents=True, exist_ok=True)
                for f in filenames:
                    src = current / f
                    rel = src.relative_to(root).as_posix()
                    existing_files.append(rel)
                    dst = files_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

        # Record which top-level entries were captured.
        captured: list[str] = []
        if files_dir.exists():
            captured = sorted(p.name for p in files_dir.iterdir())

        meta = {
            "created_at": ts,
            "files": captured,
            "existing_files": sorted(existing_files),
            "existing_dirs": sorted(existing_dirs),
            "skipped_dirs": sorted(skipped_dirs),
        }
        (cp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        log.info("Created checkpoint %s for run %s", checkpoint_id, run_id)

        # Evict old checkpoints so disk usage stays bounded.
        self._evict_run(run_id, ts)
        self._evict_global(ts)

        return Checkpoint(
            id=checkpoint_id,
            run_id=run_id,
            created_at=ts,
            files=captured,
        )

    def list(self, run_id: str) -> list[Checkpoint]:
        """Return all checkpoints for a run, oldest first."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return []

        checkpoints: list[Checkpoint] = []
        for cp_dir in sorted(run_dir.iterdir(), key=lambda p: int(p.name)):
            meta_path = cp_dir / "meta.json"
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            checkpoints.append(
                Checkpoint(
                    id=cp_dir.name,
                    run_id=run_id,
                    created_at=float(meta.get("created_at", 0)),
                    files=list(meta.get("files", [])),
                )
            )
        return checkpoints

    def restore(self, run_id: str, checkpoint_id: str, root: Path) -> builtins.list[str]:
        """Restore the project root file by file and return skipped folders left untouched."""
        cp_files_dir = self._run_dir(run_id) / checkpoint_id / "files"
        if not cp_files_dir.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")

        root = root.resolve()
        root.mkdir(parents=True, exist_ok=True)

        meta_path = self._run_dir(run_id) / checkpoint_id / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}

        has_manifest = "existing_files" in meta
        existing_files = set(meta.get("existing_files", []))
        existing_dirs = set(meta.get("existing_dirs", []))
        skipped_dirs = set(meta.get("skipped_dirs", []))
        excluded = self._excluded_dirs(root)
        left_alone: set[str] = set()

        def _is_under_skipped(rel_posix: str) -> bool:
            return any(rel_posix == s or rel_posix.startswith(s + "/") for s in skipped_dirs)

        if has_manifest:
            dirs_to_maybe_remove: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
                current = Path(dirpath)
                for d in list(dirnames):
                    sub = current / d
                    rel = sub.relative_to(root).as_posix()
                    if sub.is_symlink():
                        dirnames.remove(d)
                        if (
                            rel not in existing_files
                            and not _is_under_skipped(rel)
                            and not self._is_excluded_dir(sub, excluded)
                        ):
                            sub.unlink(missing_ok=True)
                    elif (
                        rel in skipped_dirs
                        or self._is_ignored_name(d)
                        or self._is_excluded_dir(sub, excluded)
                    ):
                        dirnames.remove(d)
                        left_alone.add(rel)
                    elif rel not in existing_dirs:
                        dirs_to_maybe_remove.append(sub)
                for f in filenames:
                    target = current / f
                    rel = target.relative_to(root).as_posix()
                    if rel not in existing_files:
                        target.unlink(missing_ok=True)

            # Remove newly created empty directories deepest first; keep any holding skipped data.
            for dir_path in sorted(dirs_to_maybe_remove, key=lambda p: len(p.parts), reverse=True):
                try:
                    dir_path.rmdir()
                except OSError:
                    pass
        else:
            for rel in skipped_dirs:
                if (root / rel).exists():
                    left_alone.add(rel)

        # Copy captured files back without ever deleting skipped or excluded directories.
        for dirpath, dirnames, filenames in os.walk(cp_files_dir, topdown=True, followlinks=False):
            current = Path(dirpath)
            for d in list(dirnames):
                src_sub = current / d
                rel = src_sub.relative_to(cp_files_dir).as_posix()
                dst_sub = root / rel
                if _is_under_skipped(rel) or self._is_excluded_dir(dst_sub, excluded):
                    dirnames.remove(d)
                    left_alone.add(rel)
                    continue
                if dst_sub.is_symlink():
                    dirnames.remove(d)
                    continue
                dst_sub.mkdir(parents=True, exist_ok=True)
            for f in filenames:
                src = current / f
                rel = src.relative_to(cp_files_dir).as_posix()
                dst = root / rel
                if _is_under_skipped(rel) or self._is_excluded_dir(dst.parent, excluded):
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() or dst.is_file():
                    dst.unlink(missing_ok=True)
                shutil.copy2(src, dst)

        log.info("Restored checkpoint %s for run %s", checkpoint_id, run_id)
        return sorted(left_alone)

    def cleanup(self) -> None:
        """Explicitly apply retention limits to all stored checkpoints."""
        now = time.time()
        for run_id, _, _, _ in self._all_checkpoints():
            self._evict_run(run_id, now)
        self._evict_global(now)
