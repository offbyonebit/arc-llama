from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config, ConfigError, load_config


def _saved(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.server.port = 11500
    cfg.server.admin_token = "secret-token"
    cfg.save(path)
    return path


def test_config_with_utf8_bom_loads_and_saves(tmp_path):
    """Notepad and PowerShell save UTF-8 with a byte-order mark."""
    path = _saved(tmp_path)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    cfg = load_config(path)
    assert cfg.server.port == 11500
    cfg.server.port = 11501
    cfg.save(path)
    assert load_config(path).server.port == 11501


def test_broken_config_raises_a_clear_error(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("version = 1\n[server\nport = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="is broken"):
        load_config(path)


def test_utf16_config_says_to_save_as_utf8(tmp_path):
    path = _saved(tmp_path)
    path.write_bytes(path.read_text(encoding="utf-8").encode("utf-16"))
    with pytest.raises(ConfigError, match="isn't UTF-8"):
        load_config(path)


def test_cli_reports_broken_config_without_traceback(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("version = 1\n[server\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["--config", str(path), "list"])
    assert result.exit_code == 1
    assert "is broken" in result.output
    assert "Traceback" not in result.output
    assert not isinstance(result.exception, ConfigError)
