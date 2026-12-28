"""Tests for the agent checkpoint store."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from arc_llama.agent.checkpoints import CheckpointStore


@pytest.fixture
def store(tmp_path: Path) -> CheckpointStore:
    return CheckpointStore(base_dir=tmp_path / "checkpoints")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (root / "README.md").write_text("# Project\n", encoding="utf-8")
    return root


def test_create_checkpoint(store: CheckpointStore, project: Path) -> None:
    cp = store.create("run-1", project)
    assert cp.run_id == "run-1"
    assert cp.id
    assert "README.md" in cp.files or "src" in cp.files

    cp_dir = store.base_dir / "run-1" / cp.id
    assert (cp_dir / "meta.json").is_file()
    assert (cp_dir / "files" / "README.md").read_text(encoding="utf-8") == "# Project\n"
    assert (cp_dir / "files" / "src" / "main.py").read_text(encoding="utf-8") == "print('hello')\n"


def test_list_checkpoints_sorted(store: CheckpointStore, project: Path) -> None:
    cp1 = store.create("run-1", project)
    cp2 = store.create("run-1", project)
    cps = store.list("run-1")
    assert [c.id for c in cps] == [cp1.id, cp2.id]


def test_restore_checkpoint(store: CheckpointStore, project: Path) -> None:
    cp = store.create("run-1", project)
    (project / "src" / "main.py").write_text("print('changed')\n", encoding="utf-8")
    store.restore("run-1", cp.id, project)
    assert (project / "src" / "main.py").read_text(encoding="utf-8") == "print('hello')\n"


def test_restore_missing_checkpoint(store: CheckpointStore, project: Path) -> None:
    with pytest.raises(FileNotFoundError):
        store.restore("run-1", "no-such-id", project)


def test_eviction_by_per_run_count(store: CheckpointStore, project: Path) -> None:
    """Only the most recent max_per_run checkpoints are kept for a run."""
    store.max_per_run = 2
    cp1 = store.create("run-1", project)
    cp2 = store.create("run-1", project)
    cp3 = store.create("run-1", project)

    cps = store.list("run-1")
    assert [c.id for c in cps] == [cp2.id, cp3.id]
    assert not (store.base_dir / "run-1" / cp1.id).exists()


def test_eviction_by_age(store: CheckpointStore, project: Path) -> None:
    """Checkpoints older than max_age_days are evicted on create."""
    store.max_age_days = 1.0

    now = 1_000_000.0
    with patch("time.time", return_value=now):
        old_cp = store.create("run-1", project)

    # Two days later a new checkpoint should evict the old one.
    later = now + 2 * 24 * 60 * 60
    with patch("time.time", return_value=later):
        new_cp = store.create("run-1", project)

    cps = store.list("run-1")
    assert [c.id for c in cps] == [new_cp.id]
    assert not (store.base_dir / "run-1" / old_cp.id).exists()


def test_eviction_keeps_newest_when_over_count(store: CheckpointStore, project: Path) -> None:
    """When count exceeds max_per_run, the oldest checkpoints are removed."""
    store.max_per_run = 1
    cp1 = store.create("run-1", project)
    cp2 = store.create("run-1", project)

    assert store.list("run-1")[0].id == cp2.id
    assert not (store.base_dir / "run-1" / cp1.id).exists()


def test_eviction_by_global_size_cap(store: CheckpointStore, project: Path) -> None:
    """A global size cap removes oldest checkpoints across runs."""
    cp1 = store.create("run-1", project)
    cp1_size = CheckpointStore._checkpoint_size(store.base_dir / "run-1" / cp1.id)

    # Set a cap that fits one checkpoint but not two.
    store.max_total_size_mb = (cp1_size + 100) / (1024 * 1024)

    cp2 = store.create("run-2", project)

    # The oldest checkpoint across all runs should be evicted.
    assert not (store.base_dir / "run-1" / cp1.id).exists()
    assert (store.base_dir / "run-2" / cp2.id).exists()


def test_cleanup_applies_retention_limits(store: CheckpointStore, project: Path) -> None:
    """cleanup() runs retention rules without creating a checkpoint."""
    store.create("run-1", project)
    cp2 = store.create("run-1", project)
    assert len(store.list("run-1")) == 2

    # Tighten the limit and run cleanup explicitly.
    store.max_per_run = 1
    store.cleanup()

    assert len(store.list("run-1")) == 1
    assert store.list("run-1")[0].id == cp2.id


def test_checkpoint_size_includes_files_and_meta(store: CheckpointStore, project: Path) -> None:
    cp = store.create("run-1", project)
    cp_dir = store.base_dir / "run-1" / cp.id
    size = CheckpointStore._checkpoint_size(cp_dir)
    assert size > 0


def test_empty_run_dir_removed_after_eviction(store: CheckpointStore, project: Path) -> None:
    store.max_per_run = 1
    store.create("run-1", project)
    store.create("run-1", project)
    # After evicting down to one checkpoint, the run dir still has a checkpoint.
    assert (store.base_dir / "run-1").exists()


def test_restore_keeps_nested_ignored_folders_and_removes_added_file(
    store: CheckpointStore, tmp_path: Path
) -> None:
    root = tmp_path / "proj"
    (root / "app" / "src").mkdir(parents=True)
    (root / "app" / "build").mkdir(parents=True)
    (root / "app" / "node_modules" / "pkg").mkdir(parents=True)
    (root / "vendor" / "lib" / ".git").mkdir(parents=True)
    (root / "app" / "src" / "a.py").write_text("orig", encoding="utf-8")
    (root / "app" / "build" / "out.o").write_text("bin", encoding="utf-8")
    (root / "app" / "node_modules" / "pkg" / "index.js").write_text("js", encoding="utf-8")
    (root / "vendor" / "lib" / ".git" / "HEAD").write_text("ref", encoding="utf-8")

    cp = store.create("run-1", root)
    (root / "app" / "src" / "a.py").write_text("modified", encoding="utf-8")
    (root / "app" / "src" / "added.py").write_text("new", encoding="utf-8")
    (root / "new_dir").mkdir()
    (root / "new_dir" / "extra.txt").write_text("extra", encoding="utf-8")

    skipped = store.restore("run-1", cp.id, root)
    assert (root / "app" / "src" / "a.py").read_text(encoding="utf-8") == "orig"
    assert (root / "app" / "build" / "out.o").read_text(encoding="utf-8") == "bin"
    assert (root / "app" / "node_modules" / "pkg" / "index.js").read_text(encoding="utf-8") == "js"
    assert (root / "vendor" / "lib" / ".git" / "HEAD").read_text(encoding="utf-8") == "ref"
    assert not (root / "app" / "src" / "added.py").exists()
    assert not (root / "new_dir").exists()
    assert set(skipped) >= {"app/build", "app/node_modules", "vendor/lib/.git"}


def test_restore_keeps_file_in_manifest_but_missing_from_copy(
    store: CheckpointStore, project: Path
) -> None:
    import json

    big = project / "big.bin"
    big.write_text("keep me", encoding="utf-8")
    cp = store.create("run-1", project)
    # Simulate a file recorded in the manifest without a copied payload.
    copied = store.base_dir / "run-1" / cp.id / "files" / "big.bin"
    copied.unlink()
    meta_path = store.base_dir / "run-1" / cp.id / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "big.bin" in meta["existing_files"]

    (project / "README.md").write_text("changed", encoding="utf-8")
    (project / "added.txt").write_text("remove me", encoding="utf-8")
    store.restore("run-1", cp.id, project)

    assert big.read_text(encoding="utf-8") == "keep me"
    assert (project / "README.md").read_text(encoding="utf-8") == "# Project\n"
    assert not (project / "added.txt").exists()


def test_restore_legacy_checkpoint_without_manifest_deletes_nothing(
    store: CheckpointStore, project: Path
) -> None:
    import json

    (project / "build").mkdir()
    (project / "build" / "out.o").write_text("keep-build", encoding="utf-8")
    cp = store.create("run-1", project)
    meta_path = store.base_dir / "run-1" / cp.id / "meta.json"
    meta_path.write_text(
        json.dumps({"created_at": cp.created_at, "files": cp.files}),
        encoding="utf-8",
    )
    (project / "README.md").write_text("changed", encoding="utf-8")
    extra = project / "src" / "user_added.txt"
    extra.write_text("keep", encoding="utf-8")

    skipped = store.restore("run-1", cp.id, project)
    assert (project / "README.md").read_text(encoding="utf-8") == "# Project\n"
    assert extra.read_text(encoding="utf-8") == "keep"
    assert (project / "build" / "out.o").read_text(encoding="utf-8") == "keep-build"
    assert "build" in skipped


def test_checkpoint_excludes_store_and_state_dir_inside_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    state_dir = fake_home / "custom-state"
    cp_dir = state_dir / "checkpoints"
    default_state = fake_home / ".local" / "state" / "arc-llama"
    (fake_home / "notes.txt").parent.mkdir(parents=True, exist_ok=True)
    (fake_home / "notes.txt").write_text("hello", encoding="utf-8")
    (state_dir / "chats").mkdir(parents=True, exist_ok=True)
    (state_dir / "chats" / "chat1.json").write_text("{}", encoding="utf-8")
    (default_state / "work").mkdir(parents=True, exist_ok=True)
    (default_state / "work" / "job.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("arc_llama.config.default_state_dir", lambda: default_state)

    store = CheckpointStore(base_dir=cp_dir, state_dir=state_dir)
    cp = store.create("run-1", fake_home)
    assert not (store.base_dir / "run-1" / cp.id / "files" / "custom-state").exists()
    assert not (store.base_dir / "run-1" / cp.id / "files" / ".local" / "state" / "arc-llama").exists()
    assert (store.base_dir / "run-1" / cp.id / "files" / "notes.txt").exists()

    (fake_home / "notes.txt").write_text("changed", encoding="utf-8")
    skipped = store.restore("run-1", cp.id, fake_home)
    assert (fake_home / "notes.txt").read_text(encoding="utf-8") == "hello"
    assert (state_dir / "chats" / "chat1.json").read_text(encoding="utf-8") == "{}"
    assert (default_state / "work" / "job.json").read_text(encoding="utf-8") == "{}"
    assert "custom-state" in skipped
    assert any("arc-llama" in s for s in skipped)


def test_restore_checkpoint_tool_reports_untouched_folders(
    store: CheckpointStore, tmp_path: Path
) -> None:
    from unittest.mock import MagicMock

    from arc_llama.agent.tools import ToolContext, _restore_checkpoint_tool

    root = tmp_path / "proj"
    (root / "app" / "build").mkdir(parents=True)
    (root / "app" / "build" / "out.o").write_text("bin", encoding="utf-8")
    (root / "a.py").write_text("orig", encoding="utf-8")
    cp = store.create("run-1", root)
    (root / "a.py").write_text("changed", encoding="utf-8")

    ctx = ToolContext(
        root=root,
        client=MagicMock(),
        checkpoint_store=store,
        run_id="run-1",
    )
    res = _restore_checkpoint_tool({"checkpoint_id": cp.id}, ctx)
    assert not res.error
    assert "app/build" in res.content


def test_matches_prefix_uses_posix_separators_on_windows_normcase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ntpath
    import os

    monkeypatch.setattr(os.path, "normcase", ntpath.normcase)
    prefixes = {CheckpointStore._norm_rel("app/build")}
    assert CheckpointStore._matches_prefix("App/Build/out.o", prefixes)
    assert CheckpointStore._matches_prefix("app/build", prefixes)
    assert not CheckpointStore._matches_prefix("app/build2/out.o", prefixes)


def test_nested_state_dir_survives_restore_on_windows_normcase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ntpath
    import os

    monkeypatch.setattr(os.path, "normcase", ntpath.normcase)
    root = tmp_path / "home"
    state_dir = root / "sub" / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "data.txt").write_text("keep", encoding="utf-8")
    (root / "notes.txt").write_text("v1", encoding="utf-8")
    cp_dir = tmp_path / "checkpoints"
    default_state = tmp_path / "default-state"
    monkeypatch.setattr("arc_llama.config.default_state_dir", lambda: default_state)

    store = CheckpointStore(base_dir=cp_dir, state_dir=state_dir)
    cp = store.create("run-1", root)
    assert not (cp_dir / "run-1" / cp.id / "files" / "sub" / "state" / "data.txt").exists()

    (root / "notes.txt").write_text("v2", encoding="utf-8")
    # Put a stale file under the excluded dir inside the checkpoint to prove restore skips descendants.
    stale_dir = cp_dir / "run-1" / cp.id / "files" / "sub" / "state"
    stale_dir.mkdir(parents=True, exist_ok=True)
    (stale_dir / "data.txt").write_text("overwritten", encoding="utf-8")

    store.restore("run-1", cp.id, root)
    assert (root / "notes.txt").read_text(encoding="utf-8") == "v1"
    assert (state_dir / "data.txt").read_text(encoding="utf-8") == "keep"


def _make_symlink(target: str | Path, link_path: Path, *, target_is_directory: bool = False) -> None:
    import os

    try:
        os.symlink(target, link_path, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")


async def test_broken_symlink_allows_edit_and_restore(store: CheckpointStore, tmp_path: Path) -> None:
    import os

    import httpx

    from arc_llama.agent.tools import TOOLS, ToolContext

    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("v1\n", encoding="utf-8")
    broken = root / "dangling"
    _make_symlink(tmp_path / "missing-target", broken)

    async with httpx.AsyncClient() as client:
        ctx = ToolContext(root=root, client=client, checkpoint_store=store, run_id="run-sym")
        res = await TOOLS.execute("write_file", {"path": "app.py", "content": "v2\n"}, ctx)

    assert not res.error, res.content
    assert res.checkpoint_id is not None
    assert (root / "app.py").read_text(encoding="utf-8") == "v2\n"

    copied = store.base_dir / "run-sym" / res.checkpoint_id / "files" / "dangling"
    assert copied.is_symlink()
    # Windows puts \\?\ in front of a full path; it's the same place.
    assert os.readlink(copied).removeprefix("\\\\?\\") == str(tmp_path / "missing-target")

    broken.unlink()
    store.restore("run-sym", res.checkpoint_id, root)
    assert (root / "app.py").read_text(encoding="utf-8") == "v1\n"
    assert broken.is_symlink()
    assert os.readlink(broken).removeprefix("\\\\?\\") == str(tmp_path / "missing-target")


def test_directory_symlink_copied_without_recursing_and_restored(
    store: CheckpointStore, tmp_path: Path
) -> None:
    import os

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"x" * 4096)

    root = tmp_path / "project"
    root.mkdir()
    link = root / "linked_dir"
    _make_symlink(outside, link, target_is_directory=True)

    cp = store.create("run-dirsym", root)
    copied = store.base_dir / "run-dirsym" / cp.id / "files" / "linked_dir"
    assert copied.is_symlink()
    assert os.readlink(copied).removeprefix("\\\\?\\") == str(outside)
    assert CheckpointStore._checkpoint_size(store.base_dir / "run-dirsym" / cp.id) < 4096

    link.unlink()
    store.restore("run-dirsym", cp.id, root)
    assert link.is_symlink()
    assert os.readlink(link).removeprefix("\\\\?\\") == str(outside)


def test_old_checkpoint_from_other_run_evicted_on_create_and_cleanup(
    store: CheckpointStore, project: Path
) -> None:
    store.max_age_days = 7.0
    t0 = 1_700_000_000.0
    t30 = t0 + 30 * 24 * 60 * 60

    with patch("time.time", return_value=t0):
        old_cp = store.create("old-run", project)
    assert (store.base_dir / "old-run" / old_cp.id).exists()

    with patch("time.time", return_value=t30):
        store.cleanup()
    assert not (store.base_dir / "old-run" / old_cp.id).exists()
    assert not (store.base_dir / "old-run").exists()

    with patch("time.time", return_value=t0):
        old_cp2 = store.create("other-old-run", project)
    with patch("time.time", return_value=t30):
        new_cp = store.create("fresh-run", project)
    assert not (store.base_dir / "other-old-run" / old_cp2.id).exists()
    assert (store.base_dir / "fresh-run" / new_cp.id).exists()


def test_server_startup_cleans_old_checkpoints_across_runs(tmp_path: Path, project: Path) -> None:
    import time

    from fastapi.testclient import TestClient

    from arc_llama.config import Config, PathsConfig
    from arc_llama.server import create_app

    state_dir = tmp_path / "state"
    cp_dir = state_dir / "checkpoints"
    old_store = CheckpointStore(base_dir=cp_dir, state_dir=state_dir)
    old_time = time.time() - 30 * 24 * 60 * 60
    with patch("time.time", return_value=old_time):
        old_cp = old_store.create("stale-run", project)
    assert (cp_dir / "stale-run" / old_cp.id).exists()

    cfg = Config(
        paths=PathsConfig(
            state_dir=str(state_dir),
            models_dir=str(tmp_path / "models"),
        )
    )
    config_path = tmp_path / "config.toml"
    cfg.save(config_path)

    with TestClient(create_app(cfg, config_path=config_path)):
        pass

    assert not (cp_dir / "stale-run" / old_cp.id).exists()


def test_failed_copy_leaves_no_partial_checkpoint_or_run_dir(
    store: CheckpointStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    calls = 0

    def flaky_copy2(src, dst):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise OSError("disk full")
        return shutil.copyfile(src, dst)

    monkeypatch.setattr("arc_llama.agent.checkpoints.shutil.copy2", flaky_copy2)

    with pytest.raises(OSError, match="disk full"):
        store.create("fail-run", project)

    assert not (store.base_dir / "fail-run").exists()


def test_default_global_cap_and_newly_created_copy_is_never_evicted(
    tmp_path: Path, project: Path
) -> None:
    default_store = CheckpointStore(base_dir=tmp_path / "default-cp")
    assert default_store.max_total_size_mb == 500.0
    assert default_store.max_file_size_mb == 50.0

    store = CheckpointStore(
        base_dir=tmp_path / "tiny-cap-cp",
        max_total_size_mb=0.0001,
    )
    cp1 = store.create("run-1", project)
    assert (store.base_dir / "run-1" / cp1.id).exists()

    cp2 = store.create("run-2", project)
    assert not (store.base_dir / "run-1" / cp1.id).exists()
    assert (store.base_dir / "run-2" / cp2.id).exists()


async def test_skipped_large_file_reported_and_survives_restore(tmp_path: Path) -> None:
    import json

    import httpx

    from arc_llama.agent.tools import TOOLS, ToolContext

    root = tmp_path / "project"
    root.mkdir()
    (root / "small.txt").write_text("v1", encoding="utf-8")
    big = root / "weights.bin"
    big.write_bytes(b"Z" * 4096)

    store = CheckpointStore(base_dir=tmp_path / "cp", max_file_size_mb=0.001)
    async with httpx.AsyncClient() as client:
        ctx = ToolContext(root=root, client=client, checkpoint_store=store, run_id="run-big")
        write_res = await TOOLS.execute("write_file", {"path": "small.txt", "content": "v2"}, ctx)
        list_res = await TOOLS.execute("list_checkpoints", {}, ctx)

    assert not write_res.error
    assert write_res.checkpoint_id is not None
    assert "weights.bin" in write_res.content

    listed = json.loads(list_res.content)
    assert listed[0]["skipped_files"] == ["weights.bin"]
    assert not (store.base_dir / "run-big" / write_res.checkpoint_id / "files" / "weights.bin").exists()

    store.restore("run-big", write_res.checkpoint_id, root)
    assert (root / "small.txt").read_text(encoding="utf-8") == "v1"
    assert big.read_bytes() == b"Z" * 4096


def test_project_holding_checkpoint_folder_does_not_recurse_or_delete(tmp_path: Path) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / "note.txt").write_text("v1", encoding="utf-8")
    cp_dir = root / ".arc_llama_checkpoints"

    store = CheckpointStore(base_dir=cp_dir)
    cp = store.create("run-self", root)
    assert not (cp_dir / "run-self" / cp.id / "files" / ".arc_llama_checkpoints").exists()

    (root / "note.txt").write_text("v2", encoding="utf-8")
    left_alone = store.restore("run-self", cp.id, root)
    assert (root / "note.txt").read_text(encoding="utf-8") == "v1"
    assert ".arc_llama_checkpoints" in left_alone
    assert (cp_dir / "run-self" / cp.id / "meta.json").is_file()


def test_list_ignores_non_numeric_entries_in_run_dir(store: CheckpointStore, project: Path) -> None:
    cp = store.create("run-m30", project)
    run_dir = store.base_dir / "run-m30"
    (run_dir / ".DS_Store").write_text("junk", encoding="utf-8")
    (run_dir / "notes").mkdir()

    assert [item.id for item in store.list("run-m30")] == [cp.id]


async def test_write_file_creates_checkpoint_off_main_thread(
    store: CheckpointStore, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import httpx

    from arc_llama.agent.tools import TOOLS, ToolContext

    main_thread = threading.current_thread()
    seen_threads: list[threading.Thread] = []
    real_create = CheckpointStore.create

    def tracked_create(self, run_id: str, root: Path):
        seen_threads.append(threading.current_thread())
        return real_create(self, run_id, root)

    monkeypatch.setattr(CheckpointStore, "create", tracked_create)

    async with httpx.AsyncClient() as client:
        ctx = ToolContext(root=project, client=client, checkpoint_store=store, run_id="run-thread")
        res = await TOOLS.execute("write_file", {"path": "README.md", "content": "updated"}, ctx)

    assert not res.error
    assert len(seen_threads) == 1
    assert seen_threads[0] is not main_thread


def test_in_progress_checkpoint_without_meta_and_stray_dirs_survive_eviction(
    tmp_path: Path, project: Path
) -> None:
    store = CheckpointStore(base_dir=tmp_path / "cp", max_total_size_mb=0.0001)
    in_progress_dir = store.base_dir / "other-run" / "1700000000000" / "files"
    in_progress_dir.mkdir(parents=True)
    (in_progress_dir / "partial.txt").write_bytes(b"X" * 4096)

    stray_dir = store.base_dir / "other-run" / "notes"
    stray_dir.mkdir(parents=True)
    (stray_dir / "readme.txt").write_text("keep", encoding="utf-8")

    # Even with a tiny cap and no meta.json, neither the fresh in-progress copy nor stray dir is dropped.
    store.cleanup()
    assert in_progress_dir.exists()
    assert stray_dir.exists()

    cp = store.create("new-run", project)
    assert (store.base_dir / "new-run" / cp.id).exists()
    assert in_progress_dir.exists()
    assert stray_dir.exists()
    assert store.list("other-run") == []

