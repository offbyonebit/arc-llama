"""Tests for IN20: versioned config backups before first save after upgrade."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

import arc_llama.config as config_mod
from arc_llama.config import Config, PathsConfig


def test_config_save_backs_up_on_first_upgrade_and_subsequent_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "cfg" / "config.toml"
    cfg_path.parent.mkdir(parents=True)
    original = '[server]\nport = 11436\nadmin_token = "secret-v0"\n'
    cfg_path.write_text(original, encoding="utf-8")

    state_dir = tmp_path / "state"
    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))

    monkeypatch.setattr(config_mod, "_current_app_version", lambda: "1.4.0")
    cfg.server.port = 11437
    cfg.save(cfg_path)
    after_14 = cfg_path.read_text(encoding="utf-8")

    backups = sorted(p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-"))
    assert len(backups) == 1
    assert backups[0].name.endswith("-unknown")
    assert backups[0].read_text(encoding="utf-8") == original

    # Saving again with the same version creates no new backup.
    cfg.server.port = 11438
    cfg.save(cfg_path)
    backups = sorted(p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-"))
    assert len(backups) == 1
    assert backups[0].name.endswith("-unknown")
    before_15 = cfg_path.read_text(encoding="utf-8")
    assert after_14 != before_15

    # Upgrading again creates a backup tagged with 1.4.0.
    monkeypatch.setattr(config_mod, "_current_app_version", lambda: "1.5.0")
    cfg.server.port = 11439
    cfg.save(cfg_path)

    backups = sorted(p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-"))
    assert len(backups) == 2
    assert backups[0].name.endswith("-unknown")
    assert backups[1].name.endswith("-1.4.0")
    assert backups[1].read_text(encoding="utf-8") == before_15

    # Another save at 1.5.0 keeps only those two backups.
    cfg.server.port = 11440
    cfg.save(cfg_path)
    backups = sorted(p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-"))
    assert len(backups) == 2


def test_config_save_keeps_only_last_three_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[server]\nport = 10000\n", encoding="utf-8")
    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "state")))

    for idx, ver in enumerate(("1.4.0", "1.5.0", "1.6.0", "1.7.0"), start=1):
        monkeypatch.setattr(config_mod, "_current_app_version", lambda v=ver: v)
        cfg.server.port = 10000 + idx
        cfg.save(cfg_path)

    backups = sorted(p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-"))
    assert len(backups) == 3
    suffixes = [p.name.rsplit("-", 1)[1] for p in backups]
    assert suffixes == ["1.4.0", "1.5.0", "1.6.0"]


def test_brand_new_config_creates_no_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "state")))
    monkeypatch.setattr(config_mod, "_current_app_version", lambda: "1.4.0")
    cfg.save(cfg_path)
    cfg.server.port = 11438
    cfg.save(cfg_path)

    backups = [p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-")]
    assert backups == []


def test_backup_failure_never_blocks_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[server]\nport = 11436\n", encoding="utf-8")
    # Make state_dir a regular file so writing config-version.json fails with OSError too.
    bad_state = tmp_path / "not-a-dir"
    bad_state.write_text("blocker", encoding="utf-8")
    cfg = Config(paths=PathsConfig(state_dir=str(bad_state)))

    monkeypatch.setattr(config_mod, "_current_app_version", lambda: "1.4.0")
    real_open = os.open

    def _fail_backup_open(path, flags, mode=0o777, *args, **kwargs):
        if ".bak-" in str(path):
            raise OSError("disk full")
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(config_mod.os, "open", _fail_backup_open)
    cfg.server.port = 12345
    cfg.save(cfg_path)

    assert "12345" in cfg_path.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_backup_file_has_owner_only_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[server]\nadmin_token = "topsecret"\n', encoding="utf-8")
    cfg_path.chmod(0o644)
    cfg = Config(paths=PathsConfig(state_dir=str(tmp_path / "state")))
    monkeypatch.setattr(config_mod, "_current_app_version", lambda: "1.4.0")

    old_umask = os.umask(0o022)
    try:
        cfg.save(cfg_path)
    finally:
        os.umask(old_umask)

    backups = [p for p in cfg_path.parent.iterdir() if p.name.startswith("config.toml.bak-")]
    assert len(backups) == 1
    assert stat.S_IMODE(backups[0].stat().st_mode) == 0o600


def test_upgrading_doc_has_windows_commands_and_no_rehearsal_section() -> None:
    doc = Path("docs/upgrading.md").read_text(encoding="utf-8")
    assert "## The 1.0 and 1.1 rehearsal" not in doc
    assert "Copy-Item" in doc
    assert "$env:APPDATA\\arc-llama" in doc
    assert "$env:LOCALAPPDATA\\arc-llama" in doc
    assert "docs/history/release-readiness-1.1.md" in doc
