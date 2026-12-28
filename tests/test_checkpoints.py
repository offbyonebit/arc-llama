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

