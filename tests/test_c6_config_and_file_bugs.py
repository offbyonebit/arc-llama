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


def test_m12_scan_weight_tensors_invalidates_on_split_shard_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from arc_llama import gguf_meta

    shard1 = tmp_path / "split-00001-of-00002.gguf"
    shard2 = tmp_path / "split-00002-of-00002.gguf"
    shard1.write_bytes(b"s1")
    os.utime(shard1, (1700000000, 1700000000))

    class _FakeTensor:
        def __init__(self, name: str, n_bytes: int) -> None:
            self.name = name
            self.n_bytes = n_bytes

    def fake_tensors(path: Path) -> list[_FakeTensor]:
        data = Path(path).read_bytes()
        if data == b"s1":
            return [_FakeTensor("blk.0.ffn_up_exps.weight", 100)]
        if data == b"s2-small":
            return [_FakeTensor("blk.1.ffn_up_exps.weight", 250)]
        if data == b"s2-large":
            return [_FakeTensor("blk.1.ffn_up_exps.weight", 600)]
        raise FileNotFoundError(path)

    monkeypatch.setattr(gguf_meta, "_gguf_tensors", fake_tensors)

    # Shard 2 missing -> None (cached under ((s1, m1), None)).
    assert gguf_meta.scan_weight_tensors(shard1) is None

    # Shard 2 appears in the same process -> cache refreshes with real total.
    shard2.write_bytes(b"s2-small")
    os.utime(shard2, (1700000001, 1700000001))
    assert gguf_meta.scan_weight_tensors(shard1) == (350, {0: 100, 1: 250})

    # Shard 2 replaced with a bigger/newer copy -> cache refreshes again.
    shard2.write_bytes(b"s2-large")
    os.utime(shard2, (1700000005, 1700000005))
    assert gguf_meta.scan_weight_tensors(shard1) == (700, {0: 100, 1: 600})


def test_l8_discover_ggufs_handles_uppercase_extension_and_skips_uppercase_splits(
    tmp_path: Path,
) -> None:
    from arc_llama.config import Config, GPUConfig, PathsConfig
    from arc_llama.models import discover_ggufs, is_auxiliary_gguf, register_discovered

    single_upper = tmp_path / "MyModel.GGUF"
    single_upper.write_bytes(b"GGUF")
    split_upper_ext = tmp_path / "BadSplit-00001-of-00002.GGUF"
    split_upper_ext.write_bytes(b"GGUF")
    split_upper_ext_2 = tmp_path / "BadSplit-00002-of-00002.GGUF"
    split_upper_ext_2.write_bytes(b"GGUF")
    split_good = tmp_path / "Qwen3-8B-00001-of-00002.gguf"
    split_good.write_bytes(b"GGUF")
    split_good_2 = tmp_path / "Qwen3-8B-00002-of-00002.gguf"
    split_good_2.write_bytes(b"GGUF")
    aux_upper = tmp_path / "mmproj-F16.GGUF"
    aux_upper.write_bytes(b"GGUF")

    assert is_auxiliary_gguf(aux_upper.name) is True

    cfg = Config(
        paths=PathsConfig(models_dir=str(tmp_path)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                enabled=True,
            )
        ],
    )
    found = discover_ggufs(cfg)
    found_names = {p.name for p in found}
    assert found_names == {"MyModel.GGUF", "Qwen3-8B-00001-of-00002.gguf"}

    added = register_discovered(cfg, found)
    assert {Path(m.path).name for m in added} == {
        "MyModel.GGUF",
        "Qwen3-8B-00001-of-00002.gguf",
    }


@pytest.mark.parametrize(
    "toml_text,expected_substr",
    [
        ("bline = 5\n", "bline"),
        ("version = true\n", "version"),
        ("version = false\n", "version"),
        ("version = 1.5\n", "version"),
        ("version = inf\n", "version"),
        ("version = -inf\n", "version"),
        ("version = nan\n", "version"),
    ],
)
def test_m24_r1_version_and_bline_type_guards(
    tmp_path: Path, toml_text: str, expected_substr: str
) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_config(cfg_path)
    assert expected_substr in str(exc_info.value)


def test_m24_r1_non_string_name_and_context_cmd_broken_config(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from arc_llama.cli import cli

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[[models]]\nname = 123\nport = 18080\ngpu_pci_slot = "0000:03:00.0"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(cfg_path)
    assert "[[models]] entry #1" in str(exc_info.value)
    assert "path" in str(exc_info.value)

    runner = CliRunner()
    result = runner.invoke(cli, ["--config", str(cfg_path), "context", "foo"])
    assert result.exit_code != 0
    assert "path" in result.output
    assert "Traceback" not in result.output


def test_m21_r1_dict_and_omitted_actions() -> None:
    from arc_llama.plugins import plugin_info

    class _DictActionsPlugin:
        name = "dict-actions"

        def info(self) -> dict[str, object]:
            return {"version": "1.0", "ui": {"actions": {"id": "x", "label": "X"}}}

    class _NoActionsPlugin:
        name = "no-actions"

        def info(self) -> dict[str, object]:
            return {"version": "1.0", "ui": {}}

    assert plugin_info(_DictActionsPlugin())["ui"]["actions"] == []
    assert "actions" not in plugin_info(_NoActionsPlugin())["ui"]


def test_m12_r1_independent_size_mtime_missing_shard1_and_shard2_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from arc_llama import gguf_meta

    shard1 = tmp_path / "cache-00001-of-00002.gguf"
    shard2 = tmp_path / "cache-00002-of-00002.gguf"
    shard1.write_bytes(b"s1")
    os.utime(shard1, (1700000000, 1700000000))
    reads: list[str] = []

    class _FakeTensor:
        def __init__(self, name: str, n_bytes: int) -> None:
            self.name = name
            self.n_bytes = n_bytes

    def fake_tensors(path: Path) -> list[_FakeTensor]:
        reads.append(Path(path).name)
        data = Path(path).read_bytes()
        if data == b"s1":
            return [_FakeTensor("blk.0.ffn_up_exps.weight", 100)]
        if data == b"aa":
            return [_FakeTensor("blk.1.ffn_up_exps.weight", 200)]
        if data == b"bb":
            return [_FakeTensor("blk.1.ffn_up_exps.weight", 300)]
        return [_FakeTensor("blk.1.ffn_up_exps.weight", 400)]

    monkeypatch.setattr(gguf_meta, "_gguf_tensors", fake_tensors)

    # Missing shard 2 short-circuits without parsing shard 1.
    assert gguf_meta.scan_weight_tensors(shard1) is None
    assert reads == []

    # Same-size, different-mtime change invalidates cache.
    shard2.write_bytes(b"aa")
    os.utime(shard2, (1700000001, 1700000001))
    assert gguf_meta.scan_weight_tensors(shard1) == (300, {0: 100, 1: 200})
    # Calling on shard 2 hits the same cache entry keyed on shard 1.
    count_after_s1 = len(reads)
    assert gguf_meta.scan_weight_tensors(shard2) == (300, {0: 100, 1: 200})
    assert len(reads) == count_after_s1

    shard2.write_bytes(b"bb")
    os.utime(shard2, (1700000002, 1700000002))
    assert gguf_meta.scan_weight_tensors(shard1) == (400, {0: 100, 1: 300})

    # Same-mtime, different-size change invalidates cache.
    shard2.write_bytes(b"cccc")
    os.utime(shard2, (1700000002, 1700000002))
    assert gguf_meta.scan_weight_tensors(shard1) == (500, {0: 100, 1: 400})

    # Missing shard 1 returns None cleanly.
    shard1.unlink()
    assert gguf_meta.scan_weight_tensors(shard2) is None


def test_l8_r1_scan_models_and_mixed_case_gguf(tmp_path: Path) -> None:
    from arc_llama.config import Config, GPUConfig, PathsConfig
    from arc_llama.models import scan_models

    (tmp_path / "Mixed.Gguf").write_bytes(b"GGUF")
    (tmp_path / "BadSplit-00001-of-00002.Gguf").write_bytes(b"GGUF")
    (tmp_path / "BadSplit-00002-of-00002.Gguf").write_bytes(b"GGUF")
    (tmp_path / "mmproj-F16.GGUF").write_bytes(b"GGUF")

    cfg = Config(
        paths=PathsConfig(models_dir=str(tmp_path)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                enabled=True,
            )
        ],
    )
    res = scan_models(cfg)
    assert [Path(m.path).name for m in res.new] == ["Mixed.Gguf"]
    assert [p.name for p in res.skipped_aux] == ["mmproj-F16.GGUF"]
