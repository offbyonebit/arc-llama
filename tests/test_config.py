from __future__ import annotations

import logging
from pathlib import Path

import pytest

from arc_llama.arch import Arch
from arc_llama.config import (
    Config,
    GPUConfig,
    MCPServerConfig,
    ModelConfig,
    ProfileConfig,
    ServerConfig,
    _resolve_admin_token,
    default_config_path,
    load_config,
    migrate_config,
)


@pytest.mark.parametrize("value,expected", [(256, 256), (-1, -1), (0, 0), ("512", 512), ("-1", -1), (131072, 131072)])
def test_launch_recipe_parses_valid_reasoning_budget(value, expected, caplog):
    model = ModelConfig("budget-model", "/m.gguf", 18080, "gpu", recipe={"reasoning_budget": value})
    assert model.launch_recipe().reasoning_budget == expected
    assert not caplog.records
    assert model.recipe["reasoning_budget"] == value


@pytest.mark.parametrize("value", ["abc", 2.5, 256.0, True, False, -2, 131073, "131073", "", [], {}])
def test_launch_recipe_ignores_bad_reasoning_budget_with_one_warning(value, caplog):
    model = ModelConfig("budget-model", "/m.gguf", 18080, "gpu", recipe={"reasoning_budget": value})
    recipe = model.launch_recipe()
    assert recipe.reasoning_budget is None and "--reasoning-budget" not in recipe.to_argv()
    assert len(caplog.records) == 1
    assert "budget-model" in caplog.text and repr(value) in caplog.text
    assert model.recipe["reasoning_budget"] == value


def test_launch_recipe_without_reasoning_budget_stays_unset(caplog):
    assert ModelConfig("old", "/m.gguf", 18080, "gpu").launch_recipe().reasoning_budget is None
    assert not caplog.records


def test_config_round_trips_models_gpus_and_paths(tmp_path):
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.paths.llama_server = "/opt/llama.cpp/llama-server"
    cfg.paths.scan_paths = [str(tmp_path / "extra-models")]
    cfg.gpus = [
        GPUConfig(
            pci_slot="0000:03:00.0",
            sycl_index=0,
            arch="battlemage",
            vram_mb=24576,
            name="Arc Pro B60",
        )
    ]
    cfg.models = [
        ModelConfig(
            name="qwen",
            path=str(tmp_path / "Qwen3-7B-Q4_K_M.gguf"),
            port=18080,
            gpu_pci_slot="0000:03:00.0",
            display_name="Qwen 3 7B",
            aliases=["Qwen3-7B-Q4_K_M.gguf"],
            recipe={"ctx": 32768, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
        )
    ]

    cfg.save(path)
    loaded = load_config(path)

    assert loaded.paths.llama_server == "/opt/llama.cpp/llama-server"
    assert loaded.paths.scan_paths == [str(tmp_path / "extra-models")]
    assert loaded.gpus[0].name == "Arc Pro B60"
    assert loaded.models[0].recipe["ctx"] == 32768


def test_find_model_matches_name_alias_display_name_and_filename(tmp_path):
    cfg = Config(
        models=[
            ModelConfig(
                name="qwen",
                path=str(tmp_path / "Qwen3-7B-Q4_K_M.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                display_name="Qwen 3 7B",
                aliases=["chat-default"],
            )
        ]
    )

    assert cfg.find_model("qwen").name == "qwen"
    assert cfg.find_model("chat-default").name == "qwen"
    assert cfg.find_model("qwen 3").name == "qwen"
    assert cfg.find_model("Q4_K_M").name == "qwen"
    assert cfg.find_model("missing") is None


def test_save_preserves_comments_key_order_and_model_notes(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('''# Backup: keep this file — tuning notes
version = 1
[server] # local settings
port = 11436 # chosen port
host = "127.0.0.1"
# End of server notes
[[models]] # first model notes
name = "first"
path = "/old.gguf" # backup path
port = 8081
gpu_pci_slot = "gpu"
[models.recipe]
ctx = 2048 # tuned context
[[models]] # second model notes
name = "second"
path = "/second.gguf"
port = 8082
gpu_pci_slot = "gpu"
''', encoding="utf-8")
    cfg = load_config(path)
    cfg.server.port = 12345
    cfg.models[0].path = "/new.gguf"
    cfg.models[0].recipe["ctx"] = 4096
    cfg.models[0].recipe["optional"] = None
    # Reordering must keep comments with their model, not their old index.
    cfg.models.reverse()
    for _ in range(2):
        cfg.save(path)
        text = path.read_text(encoding="utf-8")
        for comment in ("# Backup: keep this file — tuning notes", "# local settings",
                        "# chosen port", "# End of server notes", "# first model notes",
                        "# backup path", "# tuned context", "# second model notes"):
            assert text.count(comment) == 1
        assert text.index("port = 12345") < text.index('host = "127.0.0.1"')
        assert text.index("# second model notes") < text.index("# first model notes")
        loaded = load_config(path)
        assert loaded.models[1].path == "/new.gguf"
        assert loaded.models[1].recipe["ctx"] == 4096
        assert "optional" not in loaded.models[1].recipe


def test_save_does_not_replace_invalid_existing_toml(tmp_path):
    path = tmp_path / "config.toml"
    original = '[server\n# recover these notes\n'
    path.write_text(original)
    with pytest.raises(Exception, match="Unexpected"):
        Config().save(path)
    assert path.read_text() == original
    assert not list(tmp_path.glob(".config.toml.tmp.*"))


def test_yarn_recipe_toml_round_trip(tmp_path):
    from arc_llama.recipes import recipe_to_dict

    path = tmp_path / "config.toml"
    path.write_text(
        'version = 1\n[[models]]\nname = "qwen"\npath = "model.gguf"\n'
        'port = 18080\ngpu_pci_slot = "gpu"\n[models.recipe]\n'
        'rope_scaling = "yarn"\nrope_scale = 2.0\nyarn_orig_ctx = 262144\n',
        encoding="utf-8",
    )
    loaded = load_config(path)
    recipe = loaded.models[0].launch_recipe()
    assert recipe.rope_scaling == "yarn"
    assert recipe.rope_scale == 2.0
    assert recipe.yarn_orig_ctx == 262144
    argv = recipe.to_argv()
    assert argv[argv.index("--yarn-orig-ctx") + 1] == "262144"
    saved = recipe_to_dict(recipe)
    assert saved["rope_scaling"] == "yarn"
    assert saved["rope_scale"] == 2.0
    assert saved["yarn_orig_ctx"] == 262144
    loaded.models[0].recipe = saved
    loaded.save(path)
    assert load_config(path).models[0].launch_recipe() == recipe


@pytest.mark.parametrize(
    "key,value",
    [
        ("rope_scaling", '"linear"'),
        ("rope_scale", "1.0"),
        ("rope_scale", "0.0"),
        ("rope_scale", "-2.0"),
        ("rope_scale", "inf"),
        ("rope_scale", "nan"),
        ("rope_scale", '"2.0"'),
        ("rope_scale", "true"),
        ("yarn_orig_ctx", '"262k"'),
        ("yarn_orig_ctx", "0"),
        ("yarn_orig_ctx", "-1"),
        ("yarn_orig_ctx", "true"),
        ("yarn_orig_ctx", "262144.0"),
    ],
)
def test_yarn_recipe_ignores_invalid_config(tmp_path, caplog, key, value):
    path = tmp_path / "config.toml"
    path.write_text(
        'version = 1\n[[models]]\nname = "qwen"\npath = "model.gguf"\n'
        'port = 18080\ngpu_pci_slot = "gpu"\n[models.recipe]\n'
        f"{key} = {value}\nctx = 4096\n",
        encoding="utf-8",
    )
    with caplog.at_level("WARNING", logger="arc_llama.config"):
        recipe = load_config(path).models[0].launch_recipe()
    assert (recipe.rope_scaling, recipe.rope_scale, recipe.yarn_orig_ctx) == (None, None, None)
    assert recipe.ctx == 4096
    assert "[qwen] ignoring YaRN settings" in caplog.text


def test_windows_default_paths_use_appdata(monkeypatch):
    import os

    from arc_llama import config as config_mod

    monkeypatch.setattr(config_mod.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", r"C:\Users\test\AppData\Roaming")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\test\AppData\Local")
    appdata = Path(os.environ["APPDATA"])
    localappdata = Path(os.environ["LOCALAPPDATA"])
    assert config_mod.default_config_path() == appdata / "arc-llama" / "config.toml"
    assert config_mod.default_models_dir() == localappdata / "arc-llama" / "models"
    assert config_mod.default_state_dir() == localappdata / "arc-llama"


def test_migrate_config_adds_missing_sections():
    from arc_llama.config import CONFIG_VERSION, migrate_config

    raw = migrate_config({})
    assert raw["version"] == CONFIG_VERSION
    # Newer server sections carry the model-switch drain and interrupt
    # policy with explicit defaults.
    assert raw["server"] == {
        "admin_token": None,
        "switch_drain_seconds": 30.0,
        "switch_interrupt_policy": "reject_new",
    }
    assert raw["paths"] == {}
    assert raw["agent"] == {"root": ".", "profile": None}
    assert raw["gpus"] == []
    assert raw["models"] == []
    assert raw["upstreams"] == []
    assert raw["profiles"] == []


def test_validate_config_rejects_bad_structure():
    from arc_llama.config import validate_config

    with pytest.raises(ValueError, match="version"):
        validate_config({"version": "not-an-int"})
    with pytest.raises(ValueError, match="gpus"):
        validate_config({"version": 1, "gpus": {}})
    with pytest.raises(ValueError, match="profiles"):
        validate_config({"version": 1, "profiles": {}})


def test_load_config_generates_and_persists_admin_token(tmp_path):
    path = tmp_path / "config.toml"
    Config().save(path)

    loaded = load_config(path)
    assert loaded.server.admin_token

    reloaded = load_config(path)
    assert reloaded.server.admin_token == loaded.server.admin_token


def test_load_config_generates_admin_token_when_no_file_exists(tmp_path):
    path = tmp_path / "does-not-exist.toml"

    cfg = load_config(path)
    assert cfg.server.admin_token
    assert not path.exists()


def test_load_config_env_var_overrides_and_is_not_persisted(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    Config().save(path)
    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "env-token")

    cfg = load_config(path)
    assert cfg.server.admin_token == "env-token"

    monkeypatch.delenv("ARC_LLAMA_ADMIN_TOKEN")
    reloaded = load_config(path)
    assert reloaded.server.admin_token != "env-token"


def test_load_config_keeps_existing_admin_token(tmp_path):
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.server.admin_token = "existing-token"
    cfg.save(path)

    loaded = load_config(path)
    assert loaded.server.admin_token == "existing-token"


def test_profiles_round_trip(tmp_path):
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.agent.profile = "work"
    cfg.mcp_servers = [
        MCPServerConfig(name="fs", command="npx", args=["-y", "@mcp/fs"]),
        MCPServerConfig(name="gh", command="npx", args=["-y", "@mcp/gh"]),
    ]
    cfg.profiles = [
        ProfileConfig(name="work", mcp_servers=["fs"]),
        ProfileConfig(name="oss", mcp_servers=["fs", "gh"]),
    ]
    cfg.save(path)
    loaded = load_config(path)

    assert loaded.agent.profile == "work"
    assert [p.name for p in loaded.profiles] == ["work", "oss"]
    assert loaded.profiles[0].mcp_servers == ["fs"]
    assert loaded.profiles[1].mcp_servers == ["fs", "gh"]


def test_active_mcp_servers_filters_by_profile():
    cfg = Config()
    cfg.mcp_servers = [
        MCPServerConfig(name="fs", command="npx"),
        MCPServerConfig(name="gh", command="npx"),
    ]
    cfg.profiles = [ProfileConfig(name="work", mcp_servers=["fs"])]

    assert [s.name for s in cfg.active_mcp_servers()] == ["fs", "gh"]
    assert [s.name for s in cfg.active_mcp_servers("work")] == ["fs"]
    assert cfg.active_mcp_servers("missing") == cfg.mcp_servers


def test_migrate_config_adds_profiles_and_agent_profile():
    raw = migrate_config({})
    assert raw["profiles"] == []
    assert "profile" in raw["agent"]


def test_default_config_path_is_isolated(tmp_path):
    """The autouse fixture redirects XDG dirs under tmp_path."""
    assert default_config_path().is_relative_to(tmp_path)


def test_resolve_admin_token_warning_omits_secret(caplog, tmp_path):
    cfg = Config()
    path = tmp_path / "config.toml"
    with caplog.at_level(logging.DEBUG, logger="arc_llama.config"):
        _resolve_admin_token(cfg, path, persist=False)
    assert cfg.server.admin_token is not None
    assert len(cfg.server.admin_token) > 16
    assert cfg.server.admin_token not in caplog.text
    assert "generated" in caplog.text
    assert str(path) in caplog.text


def test_load_config_survives_read_only_config(tmp_path, monkeypatch, caplog):
    """A generated admin_token must not crash load_config on a read-only file."""
    path = tmp_path / "config.toml"
    Config().save(path)

    def _raise(_self, _p=None):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(Config, "save", _raise)

    with caplog.at_level(logging.WARNING, logger="arc_llama.config"):
        cfg = load_config(path)

    assert cfg.server.admin_token
    assert "in-memory only" in caplog.text
    assert "Permission denied" in caplog.text


def test_load_config_ignores_unknown_model_keys(tmp_path, caplog):
    path = tmp_path / "config.toml"
    path.write_text(
        """
version = 1
[server]
host = "127.0.0.1"
port = 11437
admin_token = "secret"
[[models]]
name = "qwen"
path = "/models/qwen.gguf"
port = 18080
gpu_pci_slot = "0000:03:00.0"
field_from_a_newer_arc_llama = "whatever"
"""
    )
    with caplog.at_level(logging.WARNING, logger="arc_llama.config"):
        cfg = load_config(path)
    assert cfg.models[0].name == "qwen"
    # Deliberately not a real field: this test must keep exercising the
    # unknown-key path even as new fields are added to ModelConfig.
    assert not hasattr(cfg.models[0], "field_from_a_newer_arc_llama")
    assert "field_from_a_newer_arc_llama" in caplog.text


def test_load_config_ignores_unknown_top_level_keys(tmp_path, caplog):
    path = tmp_path / "config.toml"
    path.write_text(
        """
version = 1
unknown_section = { foo = 1 }
[server]
host = "127.0.0.1"
"""
    )
    with caplog.at_level(logging.WARNING, logger="arc_llama.config"):
        cfg = load_config(path)
    assert cfg.server.host == "127.0.0.1"
    assert "unknown_section" in caplog.text


@pytest.mark.parametrize(
    "field", ["inference_first_response_seconds", "inference_stream_idle_seconds"]
)
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "60"])
def test_invalid_inference_deadlines(field, value):
    from arc_llama.config import ServerConfig

    with pytest.raises(ValueError, match=field):
        ServerConfig(**{field: value})


def test_inference_deadlines_round_trip_and_allow_unlimited(tmp_path):
    cfg = Config()
    cfg.server.inference_first_response_seconds = 0
    cfg.server.inference_stream_idle_seconds = 240
    path = tmp_path / "config.toml"
    cfg.save(path)
    loaded = load_config(path)
    assert loaded.server.inference_first_response_seconds == 0
    assert loaded.server.inference_stream_idle_seconds == 240


def test_env_admin_token_is_never_saved(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[server]\nadmin_token = "from-file"\n')
    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "from-env")
    cfg = load_config(path)
    assert cfg.server.admin_token == "from-env"
    cfg.agent.root = "/elsewhere"
    cfg.save(path)
    text = path.read_text()
    assert "from-env" not in text and 'admin_token = "from-file"' in text
    monkeypatch.delenv("ARC_LLAMA_ADMIN_TOKEN")
    assert load_config(path).server.admin_token == "from-file"


def test_env_admin_token_without_file_token_saves_none(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[agent]\nroot = "."\n')
    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "from-env")
    cfg = load_config(path)
    cfg.save(path)
    assert "from-env" not in path.read_text()


@pytest.mark.parametrize("backend", ["vulkan", "sycl"])
def test_saved_flash_attn_off_survives_a_quantized_kv_round_trip(tmp_path, backend):
    # Launch policy forces FA on for a quantized V cache, but the saved "off"
    # stays so switching back to f16 runs -fa off again.
    path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", backend=backend)],
        models=[
            ModelConfig(
                name="m",
                path=str(tmp_path / "m.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                recipe={"ctx": 8192, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "flash_attn": "off"},
            )
        ],
    )
    cfg.save(path)
    assert load_config(path).models[0].recipe["flash_attn"] == "off"


def test_saved_flash_attn_off_kept_for_quantized_k_only_on_sycl(tmp_path):
    # Only a quantized V cache needs FA; SYCL runs q8_0 K with FA off.
    path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", backend="sycl")],
        models=[
            ModelConfig(
                name="m",
                path=str(tmp_path / "m.gguf"),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                recipe={"cache_type_k": "q8_0", "cache_type_v": "f16", "flash_attn": "off"},
            )
        ],
    )
    cfg.save(path)
    assert load_config(path).models[0].recipe.get("flash_attn") == "off"


def test_model_load_budget_defaults_to_300_and_must_be_positive():
    assert ServerConfig().model_load_seconds == 300.0
    assert ServerConfig(model_load_seconds=900).model_load_seconds == 900
    for bad in (0, -1, float("inf"), True, "600"):
        with pytest.raises(ValueError, match="model_load_seconds"):
            ServerConfig(model_load_seconds=bad)  # type: ignore[arg-type]


def _detected(pci_slot: str, arch: Arch | str, vram_mb: int, name: str, idx: int = 0):
    from types import SimpleNamespace

    return SimpleNamespace(
        pci_slot=pci_slot,
        sycl_index_hint=idx,
        arch=arch,
        vram_mb=vram_mb,
        name=name,
    )


def test_init_config_picks_largest_discrete_arc_gpu():
    from arc_llama.arch import Arch
    from arc_llama.config import init_config_from_detection

    cfg = init_config_from_detection(
        [
            _detected("0000:01:00.0", Arch.ALCHEMIST, 6144, "Intel Arc A380", 0),
            _detected("0000:03:00.0", Arch.BATTLEMAGE, 12288, "Intel Arc B580", 1),
        ]
    )
    assert [g.enabled for g in cfg.gpus] == [False, True]
    assert cfg.gpus[1].pci_slot == "0000:03:00.0"


def test_init_config_breaks_vram_tie_by_first_slot():
    from arc_llama.arch import Arch
    from arc_llama.config import init_config_from_detection

    cfg = init_config_from_detection(
        [
            _detected("0000:01:00.0", Arch.ALCHEMIST, 12288, "Arc Card A", 0),
            _detected("0000:03:00.0", Arch.BATTLEMAGE, 12288, "Arc Card B", 1),
        ]
    )
    assert [g.enabled for g in cfg.gpus] == [True, False]


def test_init_config_prefers_discrete_arc_over_larger_igpu():
    from arc_llama.arch import Arch
    from arc_llama.config import init_config_from_detection

    cfg = init_config_from_detection(
        [
            _detected("0000:00:02.0", Arch.LUNAR_LAKE, 16384, "Intel Arc 140V", 0),
            _detected("0000:03:00.0", Arch.BATTLEMAGE, 12288, "Intel Arc B580", 1),
        ]
    )
    assert [g.enabled for g in cfg.gpus] == [False, True]


def test_init_config_falls_back_to_first_slot_when_only_igpu():
    from arc_llama.arch import Arch
    from arc_llama.config import init_config_from_detection

    cfg = init_config_from_detection(
        [
            _detected("0000:00:02.0", Arch.LUNAR_LAKE, 8192, "Intel Arc 130V", 0),
            _detected("0000:00:03.0", Arch.PANTHER_LAKE, 16384, "Intel Panther Lake", 1),
        ]
    )
    assert [g.enabled for g in cfg.gpus] == [True, False]


def test_existing_config_keeps_enabled_gpu_unchanged(tmp_path):
    path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[
            GPUConfig(pci_slot="0000:01:00.0", sycl_index=0, arch="alchemist", vram_mb=6144, enabled=True, name="A380"),
            GPUConfig(pci_slot="0000:03:00.0", sycl_index=1, arch="battlemage", vram_mb=12288, enabled=False, name="B580"),
        ]
    )
    cfg.save(path)
    loaded = load_config(path)
    assert [g.enabled for g in loaded.gpus] == [True, False]

