"""Tests for C6 config and file bug fixes (M24, M21, M12, L8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from arc_llama.config import ConfigError, load_config, read_config_file


@pytest.mark.parametrize(
    "toml_text,expected_substr",
    [
        ("server = 5\n", "server"),
        ("agent = 1\n", "agent"),
        ("gpus = 5\n", "gpus"),
        ("models = 5\n", "models"),
        ("version = [1]\n", "version"),
        ("version = { a = 1 }\n", "version"),
    ],
)
def test_m24_bad_section_or_version_type_raises_config_error(
    tmp_path: Path, toml_text: str, expected_substr: str
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        read_config_file(cfg_path)
    msg = str(exc_info.value)
    assert expected_substr in msg
    assert "not iterable" not in msg


def test_m24_string_version_still_loads(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('version = "1"\n[server]\nadmin_token = "tok"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.version == 1


@pytest.mark.parametrize(
    "entry_toml,missing_field,label_hint",
    [
        ('[[models]]\nname = "alpha"\nport = 18080\ngpu_pci_slot = "0000:03:00.0"\n', "path", "alpha"),
        ('[[models]]\nname = "beta"\npath = "/tmp/b.gguf"\ngpu_pci_slot = "0000:03:00.0"\n', "port", "beta"),
        ('[[models]]\nname = "gamma"\npath = "/tmp/g.gguf"\nport = 18080\n', "gpu_pci_slot", "gamma"),
        ('[[models]]\npath = "/tmp/d.gguf"\nport = 18080\n', "name", "#1"),
    ],
)
def test_m24_missing_required_model_field_names_entry_and_field(
    tmp_path: Path, entry_toml: str, missing_field: str, label_hint: str
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(entry_toml, encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_config(cfg_path)
    msg = str(exc_info.value)
    assert "[[models]]" in msg
    assert label_hint in msg
    assert missing_field in msg


def test_m24_non_table_array_entry_raises_config_error(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("models = [123]\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_config(cfg_path)
    assert "models" in str(exc_info.value)
    assert "entry #1" in str(exc_info.value)


def test_m24_cli_reports_config_error_as_clean_line(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from arc_llama.cli import cli

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[[models]]\nname = "broken"\nport = 18080\ngpu_pci_slot = "0000:03:00.0"\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["--config", str(cfg_path), "list"])
    assert result.exit_code != 0
    assert "broken" in result.output
    assert "path" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("bad_actions", [None, 123, "bad"])
def test_m21_bad_plugin_actions_do_not_break_catalog_or_health(bad_actions: object) -> None:
    from arc_llama.plugins import build_catalog, plugin_health, plugin_info

    class _BadPlugin:
        name = "bad-plugin"

        def info(self) -> dict[str, object]:
            return {"version": "1.0", "ui": {"actions": bad_actions}}

    class _GoodPlugin:
        name = "good-plugin"

        def info(self) -> dict[str, object]:
            return {
                "version": "2.0",
                "ui": {"actions": [{"id": "open", "label": "Open", "placement": "plugins"}]},
            }

    class _EP:
        def __init__(self, plugin: object) -> None:
            self.name = plugin.name  # type: ignore[attr-defined]
            self._plugin = plugin

        def load(self) -> object:
            return self._plugin

    bad = _BadPlugin()
    good = _GoodPlugin()

    info = plugin_info(bad)
    assert info["ui"]["actions"] == []

    catalog = build_catalog([bad, good])
    by_name = {item["name"]: item for item in catalog}
    assert set(by_name) == {"bad-plugin", "good-plugin"}
    assert by_name["bad-plugin"]["ui"]["actions"] == []
    assert by_name["good-plugin"]["ui"]["actions"][0]["id"] == "open"

    health = plugin_health([_EP(bad), _EP(good)])
    assert {item["name"] for item in health} == {"bad-plugin", "good-plugin"}
