"""Checkpoint / rollback support for the agent.

A checkpoint is a snapshot of the project root taken before the first
destructive operation in a run. It lets the user revert the agent's file
changes if something goes wrong.

Checkpoints are retained with bounded disk usage: per-run count and age
limits evict old snapshots automatically, and a global size cap
trims the oldest checkpoints across all runs.
"""

from __future__ import annotations

import builtins
import fnmatch
import json
import logging
import os
import shutil
import stat
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("arc_llama.agent.checkpoints")

# Skip individual files larger than 50 MiB (e.g., weights, disk images) and cap
# total snapshot storage across all runs at 500 MiB (10x the per-file limit).
DEFAULT_MAX_FILE_SIZE_MB = 50.0
DEFAULT_MAX_TOTAL_SIZE_MB = 500.0
_IN_PROGRESS_GRACE_SECONDS = 300.0


@dataclass
class Checkpoint:
    """Metadata for a single checkpoint."""

    id: str
    run_id: str
    created_at: float
    files: list[str]
    skipped_files: list[str] = field(default_factory=list)


class CheckpointStore:
    """Stores per-run file checkpoints on disk with retention limits."""

    IGNORE_PATTERNS = (".git", "node_modules", "__pycache__", ".venv", "venv", "build", "dist")

    def __init__(
        self,
        base_dir: Path | None = None,
        *,
        state_dir: Path | None = None,
        max_per_run: int = 10,
        max_age_days: float = 7.0,
        max_total_size_mb: float | None = DEFAULT_MAX_TOTAL_SIZE_MB,
        max_file_size_mb: float | None = DEFAULT_MAX_FILE_SIZE_MB,
    ) -> None:
        self.base_dir = Path(base_dir or ".arc_llama_checkpoints")
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.max_per_run = max(1, int(max_per_run))
        self.max_age_days = max(0.0, float(max_age_days))
        self.max_total_size_mb = max_total_size_mb
        self.max_file_size_mb = max_file_size_mb
        self._lock = threading.Lock()
        self._in_progress: set[tuple[str, str]] = set()

    @property
    def max_age_seconds(self) -> float:
        return self.max_age_days * 24 * 60 * 60

    @property
    def max_total_size_bytes(self) -> int | None:
        if self.max_total_size_mb is None:
            return None
        return max(0, int(self.max_total_size_mb * 1024 * 1024))

    @property
    def max_file_size_bytes(self) -> int | None:
        if self.max_file_size_mb is None:
            return None
        return max(0, int(self.max_file_size_mb * 1024 * 1024))

    def _run_dir(self, run_id: str) -> Path:
        return self.base_dir / run_id

    @staticmethod
    def _is_checkpoint_dir(path: Path) -> bool:
        return path.is_dir() and path.name.isascii() and path.name.isdigit()

    @staticmethod
    def _checkpoint_timestamp(cp_dir: Path, now: float) -> tuple[float, bool]:
        """Return (created_at, is_in_progress) for a checkpoint directory."""
        meta_path = cp_dir / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return float(meta.get("created_at", 0)), False
            except (json.JSONDecodeError, OSError, ValueError, TypeError):
                pass
        try:
            mtime = cp_dir.stat().st_mtime
        except OSError:
            return now, True
        return mtime, (now - mtime) < _IN_PROGRESS_GRACE_SECONDS

    @staticmethod
    def _copy_symlink(src: Path, dst: Path, *, is_dir: bool = False) -> bool:
        """Recreate a symlink at *dst* pointing to the same target without following it."""
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            target = os.readlink(src)
            os.symlink(target, dst, target_is_directory=is_dir)
            return True
        except OSError as e:
            log.warning("Failed to preserve symlink %s: %s", src, e)
            return False

    @staticmethod
    def _checkpoint_size(cp_dir: Path) -> int:
        """Return the total byte size of regular files in a checkpoint directory."""
        total = 0
        if not cp_dir.exists():
            return 0
        try:
            for path in cp_dir.rglob("*"):
                if not path.is_symlink() and path.is_file():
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

    def _all_checkpoints(self, now: float | None = None) -> list[tuple[str, str, float, Path, bool]]:
        """Return (run_id, checkpoint_id, created_at, cp_dir, in_progress) for all checkpoints."""
        ref_now = time.time() if now is None else now
        result: list[tuple[str, str, float, Path, bool]] = []
        if not self.base_dir.exists():
            return result
        for run_dir in self.base_dir.iterdir():
            if not run_dir.is_dir():
                continue
            for cp_dir in run_dir.iterdir():
                if not self._is_checkpoint_dir(cp_dir):
                    continue
                created_at, in_progress = self._checkpoint_timestamp(cp_dir, ref_now)
                if (run_dir.name, cp_dir.name) in self._in_progress:
                    in_progress = True
                result.append((run_dir.name, cp_dir.name, created_at, cp_dir, in_progress))
        return result

    def _evict_run(
        self, run_id: str, now: float, *, protect_id: str | None = None
    ) -> None:
        """Apply per-run count and age limits for a single run."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return

        checkpoints = self._all_checkpoints_for_run(run_id, now)
        if not checkpoints:
            return

        # Sort newest first so eviction always removes the oldest entries.
        checkpoints.sort(key=lambda x: x[1], reverse=True)

        kept: list[tuple[str, float, bool]] = []
        for cp_id, created_at, _, in_progress in checkpoints:
            protected = cp_id == protect_id or in_progress
            if (
                not protected
                and self.max_age_seconds
                and (now - created_at) > self.max_age_seconds
            ):
                self._delete_checkpoint(run_id, cp_id)
                continue
            kept.append((cp_id, created_at, protected))

        # Enforce per-run count, removing the oldest non-protected entry first.
        while len(kept) > self.max_per_run:
            idx = next(
                (i for i in range(len(kept) - 1, -1, -1) if not kept[i][2]),
                None,
            )
            if idx is None:
                break
            oldest_id, _, _ = kept.pop(idx)
            self._delete_checkpoint(run_id, oldest_id)

    def _all_checkpoints_for_run(
        self, run_id: str, now: float | None = None
    ) -> list[tuple[str, float, Path, bool]]:
        """Return (checkpoint_id, created_at, cp_dir, in_progress) for a run."""
        ref_now = time.time() if now is None else now
        run_dir = self._run_dir(run_id)
        result: list[tuple[str, float, Path, bool]] = []
        if not run_dir.exists():
            return result
        for cp_dir in run_dir.iterdir():
            if not self._is_checkpoint_dir(cp_dir):
                continue
            created_at, in_progress = self._checkpoint_timestamp(cp_dir, ref_now)
            if (run_id, cp_dir.name) in self._in_progress:
                in_progress = True
            result.append((cp_dir.name, created_at, cp_dir, in_progress))
        return result

    def _evict_global(
        self, now: float, *, protect: tuple[str, str] | None = None
    ) -> None:
        """Apply cross-run age eviction and the global size cap, oldest first."""
        if self.max_age_seconds:
            for run_id, cp_id, created_at, _, in_progress in self._all_checkpoints(now):
                if (run_id, cp_id) == protect or in_progress:
                    continue
                if (now - created_at) > self.max_age_seconds:
                    self._delete_checkpoint(run_id, cp_id)

        if self.max_total_size_bytes is None:
            return

        checkpoints = self._all_checkpoints(now)
        total = sum(self._checkpoint_size(cp_dir) for _, _, _, cp_dir, _ in checkpoints)
        if total <= self.max_total_size_bytes:
            return

        # Oldest first across all runs, never deleting protected or in-progress copies.
        checkpoints.sort(key=lambda x: x[2])
        for run_id, cp_id, _, cp_dir, in_progress in checkpoints:
            if total <= self.max_total_size_bytes:
                break
            if (run_id, cp_id) == protect or in_progress:
                continue
            size = self._checkpoint_size(cp_dir)
            self._delete_checkpoint(run_id, cp_id)
            total -= size

    @classmethod
    def _is_ignored_name(cls, name: str) -> bool:
        return any(fnmatch.fnmatch(name, pat) for pat in cls.IGNORE_PATTERNS)

    @staticmethod
    def _norm_rel(rel_posix: str) -> str:
        return os.path.normcase(rel_posix).replace("\\", "/")

    def _excluded_rels(self, root: Path) -> set[str]:
        from arc_llama.config import default_state_dir

        candidates: list[Path] = []
        for raw in (self.base_dir, self.state_dir, default_state_dir()):
            if raw is None:
                continue
            try:
                candidates.append(raw.resolve())
            except OSError:
                pass
        return {
            self._norm_rel(c.relative_to(root).as_posix())
            for c in candidates
            if c != root and c.is_relative_to(root)
        }

    @classmethod
    def _matches_prefix(cls, rel_posix: str, prefixes: set[str]) -> bool:
        if not prefixes:
            return False
        norm = cls._norm_rel(rel_posix)
        return any(norm == p or norm.startswith(p + "/") for p in prefixes)

    def create(self, run_id: str, root: Path) -> Checkpoint:
        """Snapshot the whole project root before any changes are made."""
        root = root.resolve()
        with self._lock:
            ts = time.time()
            checkpoint_id = str(int(ts * 1000))
            cp_dir = self._run_dir(run_id) / checkpoint_id
            # Sub-millisecond or concurrent checkpoints can collide; bump until free.
            while cp_dir.exists() or (run_id, checkpoint_id) in self._in_progress:
                checkpoint_id = str(int(checkpoint_id) + 1)
                cp_dir = self._run_dir(run_id) / checkpoint_id
            key = (run_id, checkpoint_id)
            self._in_progress.add(key)
        files_dir = cp_dir / "files"

        existing_files: list[str] = []
        existing_dirs: list[str] = []
        skipped_dirs: list[str] = []
        skipped_files: list[str] = []
        excluded_rels = self._excluded_rels(root)
        max_file_bytes = self.max_file_size_bytes

        try:
            try:
                files_dir.mkdir(parents=True, exist_ok=True)
                if root.exists():
                    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
                        current = Path(dirpath)
                        for d in list(dirnames):
                            sub = current / d
                            rel = sub.relative_to(root).as_posix()
                            if self._matches_prefix(rel, excluded_rels):
                                dirnames.remove(d)
                                skipped_dirs.append(rel)
                            elif sub.is_symlink():
                                dirnames.remove(d)
                                existing_files.append(rel)
                                self._copy_symlink(sub, files_dir / rel, is_dir=True)
                            elif self._is_ignored_name(d):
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
                            if src.is_symlink():
                                self._copy_symlink(src, dst, is_dir=False)
                                continue
                            st = os.lstat(src)
                            if not stat.S_ISREG(st.st_mode):
                                skipped_files.append(rel)
                                log.info("Skipped non-regular file %s in checkpoint %s", rel, checkpoint_id)
                                continue
                            if max_file_bytes is not None and st.st_size > max_file_bytes:
                                skipped_files.append(rel)
                                log.info(
                                    "Skipped large file %s (%d bytes) in checkpoint %s",
                                    rel,
                                    st.st_size,
                                    checkpoint_id,
                                )
                                continue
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
                    "skipped_files": sorted(skipped_files),
                }
                (cp_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            except BaseException:
                shutil.rmtree(cp_dir, ignore_errors=True)
                run_dir = self._run_dir(run_id)
                try:
                    if run_dir.exists() and not any(run_dir.iterdir()):
                        run_dir.rmdir()
                except OSError:
                    pass
                raise

            log.info("Created checkpoint %s for run %s", checkpoint_id, run_id)

            # Evict old checkpoints so disk usage stays bounded without dropping this copy.
            with self._lock:
                self._evict_run(run_id, ts, protect_id=checkpoint_id)
                self._evict_global(ts, protect=key)
        finally:
            with self._lock:
                self._in_progress.discard(key)

        return Checkpoint(
            id=checkpoint_id,
            run_id=run_id,
            created_at=ts,
            files=captured,
            skipped_files=sorted(skipped_files),
        )

    def list(self, run_id: str) -> builtins.list[Checkpoint]:
        """Return all checkpoints for a run, oldest first."""
        run_dir = self._run_dir(run_id)
        if not run_dir.exists():
            return []

        checkpoints: builtins.list[Checkpoint] = []
        cp_dirs = [p for p in run_dir.iterdir() if self._is_checkpoint_dir(p)]
        for cp_dir in sorted(cp_dirs, key=lambda p: int(p.name)):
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
                    files=builtins.list(meta.get("files", [])),
                    skipped_files=builtins.list(meta.get("skipped_files", [])),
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
        existing_files = {self._norm_rel(p) for p in meta.get("existing_files", [])}
        existing_dirs = {self._norm_rel(p) for p in meta.get("existing_dirs", [])}
        skipped_rels = {self._norm_rel(p) for p in meta.get("skipped_dirs", [])}
        excluded_rels = self._excluded_rels(root)
        protected_rels = skipped_rels | excluded_rels
        left_alone: set[str] = set()

        def _same_symlink_target(src_link: Path, dst_link: Path) -> bool:
            try:
                return dst_link.is_symlink() and os.readlink(dst_link) == os.readlink(src_link)
            except OSError:
                return False

        dirs_to_maybe_remove: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
            current = Path(dirpath)
            for d in list(dirnames):
                sub = current / d
                rel = sub.relative_to(root).as_posix()
                norm_rel = self._norm_rel(rel)
                if sub.is_symlink():
                    dirnames.remove(d)
                    if (
                        has_manifest
                        and norm_rel not in existing_files
                        and not self._matches_prefix(rel, protected_rels)
                    ):
                        sub.unlink(missing_ok=True)
                elif self._is_ignored_name(d) or self._matches_prefix(rel, protected_rels):
                    dirnames.remove(d)
                    left_alone.add(rel)
                elif has_manifest and norm_rel not in existing_dirs:
                    dirs_to_maybe_remove.append(sub)
            if has_manifest:
                for f in filenames:
                    target = current / f
                    rel = target.relative_to(root).as_posix()
                    if (
                        self._norm_rel(rel) not in existing_files
                        and not self._matches_prefix(rel, protected_rels)
                    ):
                        target.unlink(missing_ok=True)

        if has_manifest:
            # Remove newly created empty directories deepest first; keep any holding skipped data.
            for dir_path in sorted(dirs_to_maybe_remove, key=lambda p: len(p.parts), reverse=True):
                try:
                    dir_path.rmdir()
                except OSError:
                    pass

        # Copy captured files and symlinks back without deleting skipped or excluded directories.
        for dirpath, dirnames, filenames in os.walk(cp_files_dir, topdown=True, followlinks=False):
            current = Path(dirpath)
            for d in list(dirnames):
                src_sub = current / d
                rel = src_sub.relative_to(cp_files_dir).as_posix()
                dst_sub = root / rel
                if self._matches_prefix(rel, protected_rels):
                    dirnames.remove(d)
                    left_alone.add(rel)
                    continue
                if src_sub.is_symlink():
                    dirnames.remove(d)
                    if _same_symlink_target(src_sub, dst_sub):
                        continue
                    if dst_sub.is_dir() and not dst_sub.is_symlink():
                        log.warning(
                            "Skipping restore of symlink %s because a directory now exists there",
                            rel,
                        )
                        continue
                    if dst_sub.is_symlink() or dst_sub.is_file():
                        dst_sub.unlink(missing_ok=True)
                    self._copy_symlink(src_sub, dst_sub, is_dir=True)
                    continue
                if dst_sub.is_symlink():
                    dirnames.remove(d)
                    continue
                dst_sub.mkdir(parents=True, exist_ok=True)
            for f in filenames:
                src = current / f
                rel = src.relative_to(cp_files_dir).as_posix()
                dst = root / rel
                if self._matches_prefix(rel, protected_rels):
                    continue
                if src.is_symlink() and _same_symlink_target(src, dst):
                    continue
                if dst.is_dir() and not dst.is_symlink():
                    log.warning("Skipping restore of %s because a directory now exists there", rel)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() or dst.is_file():
                    dst.unlink(missing_ok=True)
                if src.is_symlink():
                    self._copy_symlink(src, dst, is_dir=False)
                else:
                    shutil.copy2(src, dst)

        log.info("Restored checkpoint %s for run %s", checkpoint_id, run_id)
        return sorted(left_alone)

    def cleanup(self) -> None:
        """Explicitly apply retention limits across all runs."""
        with self._lock:
            now = time.time()
            for run_id in {r for r, _, _, _, _ in self._all_checkpoints(now)}:
                self._evict_run(run_id, now)
            self._evict_global(now)
