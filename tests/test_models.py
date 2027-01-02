from __future__ import annotations

import hashlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest

from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.models import (
    HFModelSpec,
    add_local_model,
    discover_ggufs,
    download_from_hf,
    find_draft_model,
    is_draft_gguf,
    looks_like_draft,
    parse_hf_spec,
    register_discovered,
    short_name_from_path,
)

# ===========================================================================
# parse_hf_spec
# ===========================================================================


@pytest.mark.parametrize(
    ("spec", "repo", "file", "quant"),
    [
        ("unsloth/gemma-3-1b-it-GGUF", "unsloth/gemma-3-1b-it-GGUF", None, None),
        (
            "unsloth/gemma-3-1b-it-GGUF:gemma-3-1b-it-Q4_K_M.gguf",
            "unsloth/gemma-3-1b-it-GGUF",
            "gemma-3-1b-it-Q4_K_M.gguf",
            None,
        ),
        ("unsloth/gemma-3-1b-it-GGUF:Q4_K_M", "unsloth/gemma-3-1b-it-GGUF", None, "Q4_K_M"),
        # Quant hints — various forms
        ("org/repo:Q8_0", "org/repo", None, "Q8_0"),
        ("org/repo:IQ2_XXS", "org/repo", None, "IQ2_XXS"),
        ("org/repo:UD-Q4_K_M", "org/repo", None, "UD-Q4_K_M"),
        ("org/repo:IQ3_M", "org/repo", None, "IQ3_M"),
        # Exact filename with .gguf
        ("org/repo:model-Q4_K_M.gguf", "org/repo", "model-Q4_K_M.gguf", None),
        # Filename that looks like quant but has .gguf → treated as filename
        ("org/repo:Q4_K_M.gguf", "org/repo", "Q4_K_M.gguf", None),
        # Weird but valid repo names
        ("my-org/repo-name-GGUF", "my-org/repo-name-GGUF", None, None),
        ("org123/repo_456", "org123/repo_456", None, None),
    ],
)
def test_parse_hf_spec_accepts_repo_file_and_quant_forms(spec, repo, file, quant):
    parsed = parse_hf_spec(spec)
    assert parsed.repo == repo
    assert parsed.file == file
    assert parsed.quant == quant


@pytest.mark.parametrize(
    "bad_spec",
    [
        "not-a-repo",  # missing slash
        "",  # empty string
        "org",  # no slash
        "org/",  # empty repo name after slash
        "/repo",  # empty org
        "org/repo@branch",  # @ not allowed
        "org repo",  # space not allowed
    ],
)
def test_parse_hf_spec_rejects_invalid_input(bad_spec):
    with pytest.raises(ValueError, match="Invalid HF spec"):
        parse_hf_spec(bad_spec)


def test_parse_hf_spec_empty_after_colon():
    """Trailing colon with nothing after it is rejected by the regex."""
    with pytest.raises(ValueError, match="Invalid HF spec"):
        parse_hf_spec("org/repo:")


# ===========================================================================
# download_from_hf
# ===========================================================================


@pytest.fixture
def mock_hf_module():
    """Pinned synthetic hub metadata and a real temporary-file transfer."""
    mock = MagicMock()
    api = mock.HfApi.return_value
    api.list_repo_files.return_value = ["model.gguf", "model-Q4_K_M.gguf"]
    data = b"GGUFsynthetic fixture"
    digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

    def info(*args, **kwargs):
        return SimpleNamespace(sha="a" * 40, siblings=[
            SimpleNamespace(rfilename=name, size=len(data), lfs=None, blob_id=digest)
            for name in api.list_repo_files.return_value])

    def transfer(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    api.model_info.side_effect = info
    mock.hf_hub_download.side_effect = transfer
    return mock, api


@contextmanager
def _make_download_from_hf_test_env(mock_hf_module):
    """Patch sys.modules and _fetch_hf_file so download_from_hf uses our mock."""
    mock_module, _ = mock_hf_module
    with (
        patch.dict(sys.modules, {"huggingface_hub": mock_module}),
        patch("arc_llama.models._fetch_hf_file", mock_module.hf_hub_download),
    ):
        yield


def test_download_from_hf_explicit_filename(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    spec = HFModelSpec(repo="org/repo", file="model-Q4_K_M.gguf", quant=None)

    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(spec, target_dir=tmp_path)

    assert result == tmp_path / "model-Q4_K_M.gguf"
    # The listing finds split shards and projectors; with none, only the
    # named file downloads.
    mock_api.list_repo_files.assert_called_once_with("org/repo", revision="a" * 40)
    mock_module.hf_hub_download.assert_called_once_with(
        repo_id="org/repo",
        filename="model-Q4_K_M.gguf",
        local_dir=ANY,
        revision="a" * 40,
        token=None,
        expected_size=ANY,
    )


def test_download_from_hf_quant_hint_single_match(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = [
        "README.md",
        "model-Q4_K_M.gguf",
        "model-Q8_0.gguf",
    ]
    spec = HFModelSpec(repo="org/repo", file=None, quant="Q4_K_M")

    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(spec, target_dir=tmp_path)

    assert result == tmp_path / "model-Q4_K_M.gguf"
    mock_api.list_repo_files.assert_called_once_with("org/repo", revision="a" * 40)
    mock_module.hf_hub_download.assert_called_once_with(
        repo_id="org/repo",
        filename="model-Q4_K_M.gguf",
        local_dir=ANY,
        revision="a" * 40,
        token=None,
        expected_size=ANY,
    )


def test_download_from_hf_quant_hint_prefers_uniform(mock_hf_module, tmp_path):
    """When multiple files match the quant hint, prefer non-UD/non-XL variants."""
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = [
        "model-UD-Q4_K_M.gguf",
        "model-Q4_K_M.gguf",
        "model-Q4_K_M_XL.gguf",
    ]
    spec = HFModelSpec(repo="org/repo", file=None, quant="Q4_K_M")

    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(spec, target_dir=tmp_path)

    # Should pick the uniform quant (not UD- or _XL)
    assert result == tmp_path / "model-Q4_K_M.gguf"
    mock_module.hf_hub_download.assert_called_once_with(
        repo_id="org/repo",
        filename="model-Q4_K_M.gguf",
        local_dir=ANY,
        revision="a" * 40,
        token=None,
        expected_size=ANY,
    )


def test_download_from_hf_quant_hint_no_matches(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = [
        "model-Q5_K_M.gguf",
        "model-Q8_0.gguf",
    ]
    spec = HFModelSpec(repo="org/repo", file=None, quant="Q4_K_M")

    with _make_download_from_hf_test_env(mock_hf_module):
        with pytest.raises(FileNotFoundError, match="No GGUF in org/repo matched quant hint"):
            download_from_hf(spec, target_dir=tmp_path)


def test_download_from_hf_multiple_ggufs_no_hint(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = [
        "model-Q4_K_M.gguf",
        "model-Q8_0.gguf",
    ]
    spec = HFModelSpec(repo="org/repo", file=None, quant=None)

    with _make_download_from_hf_test_env(mock_hf_module):
        with pytest.raises(ValueError, match="has 2 GGUF files; specify one"):
            download_from_hf(spec, target_dir=tmp_path)


def test_download_from_hf_single_gguf_auto_picks(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = [
        "README.md",
        "model-Q4_K_M.gguf",
    ]
    spec = HFModelSpec(repo="org/repo", file=None, quant=None)

    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(spec, target_dir=tmp_path)

    assert result == tmp_path / "model-Q4_K_M.gguf"
    mock_module.hf_hub_download.assert_called_once_with(
        repo_id="org/repo",
        filename="model-Q4_K_M.gguf",
        local_dir=ANY,
        revision="a" * 40,
        token=None,
        expected_size=ANY,
    )


def test_download_from_hf_missing_huggingface_hub(tmp_path, monkeypatch):
    """When huggingface_hub is not installed, raise RuntimeError with helpful message."""
    import builtins

    spec = HFModelSpec(repo="org/repo", file="model.gguf", quant=None)

    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "huggingface_hub" or name.startswith("huggingface_hub."):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    with pytest.raises(RuntimeError, match="huggingface-hub is required for downloads"):
        download_from_hf(spec, target_dir=tmp_path)


def test_download_from_hf_refuses_unexpected_destination(mock_hf_module, tmp_path):
    mock_module, _ = mock_hf_module
    mock_module.hf_hub_download.side_effect = None
    mock_module.hf_hub_download.return_value = "/unexpected/model.gguf"
    spec = HFModelSpec(repo="org/repo", file="model.gguf", quant=None)
    with _make_download_from_hf_test_env(mock_hf_module):
        with pytest.raises(ValueError, match="unexpected destination"):
            download_from_hf(spec, target_dir=tmp_path)
    assert not (tmp_path / "model.gguf").exists()


def test_download_from_hf_accepts_symlinked_models_dir(mock_hf_module, tmp_path):
    """The hub SDK resolves local_dir, so a symlinked models_dir returns real paths."""
    mock_module, _ = mock_hf_module
    data = b"GGUFsynthetic fixture"

    def resolving_transfer(**kwargs):
        path = Path(kwargs["local_dir"]).resolve() / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    mock_module.hf_hub_download.side_effect = resolving_transfer
    real = tmp_path / "big-disk"
    real.mkdir()
    linked = tmp_path / "models"
    try:
        linked.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("creating symlinks needs Developer Mode or admin on Windows")
    spec = HFModelSpec(repo="org/repo", file="model-Q4_K_M.gguf", quant=None)
    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(spec, target_dir=linked)
    assert result == linked / "model-Q4_K_M.gguf"
    assert (real / "model-Q4_K_M.gguf").read_bytes() == data


def test_download_from_hf_passes_token(mock_hf_module, tmp_path):
    mock_module, mock_api = mock_hf_module
    mock_api.list_repo_files.return_value = ["model.gguf"]
    spec = HFModelSpec(repo="org/repo", file=None, quant=None)

    with _make_download_from_hf_test_env(mock_hf_module):
        download_from_hf(spec, target_dir=tmp_path, token="hf_12345")

    mock_api.list_repo_files.assert_called_once_with("org/repo", revision="a" * 40)
    mock_module.hf_hub_download.assert_called_once_with(
        repo_id="org/repo",
        filename="model.gguf",
        local_dir=ANY,
        revision="a" * 40,
        token="hf_12345",
        expected_size=ANY,
    )


# ===========================================================================
# add_local_model
# ===========================================================================


@pytest.fixture
def mock_recipe_and_mtp():
    """Patch default_recipe and has_mtp_heads for add_local_model/register_discovered."""
    from arc_llama.recipes import KVCacheType, LaunchRecipe

    def _recipe(*, arch, vram_mb, model_file_mb, kv_class, backend=None, **kwargs):
        return LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

    with (
        patch("arc_llama.models.default_recipe", side_effect=_recipe) as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=False) as mock_mtp,
    ):
        yield mock_recipe, mock_mtp


def _make_config_with_gpu(tmp_path):
    cfg = Config(
        paths=PathsConfig(models_dir=str(tmp_path)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                name="Arc Pro B60",
            )
        ],
    )
    return cfg


@pytest.mark.parametrize("discover", [False, True])
@pytest.mark.parametrize("flags", [[], ["--reasoning", "off"], ["--reasoning=off"]])
def test_new_model_gets_budget_unless_reasoning_is_off(tmp_path, mock_recipe_and_mtp, discover, flags):
    from arc_llama.recipes import LaunchRecipe

    mock_recipe, _ = mock_recipe_and_mtp
    mock_recipe.side_effect = lambda **_: LaunchRecipe(extra_flags=flags)
    cfg = _make_config_with_gpu(tmp_path)
    path = tmp_path / "thinking.gguf"
    path.write_bytes(b"fixture")
    model = register_discovered(cfg, [path])[0] if discover else add_local_model(
        cfg, name="thinking", path=str(path), gpu_pci_slot=cfg.gpus[0].pci_slot,
    )
    assert model.recipe.get("reasoning_budget") == (None if flags else 256)


def test_adding_with_manual_reasoning_off_skips_default(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    path = tmp_path / "thinking.gguf"
    path.write_bytes(b"fixture")
    model = add_local_model(cfg, name="thinking", path=str(path), gpu_pci_slot=cfg.gpus[0].pci_slot,
                            recipe_overrides={"extra_flags": ["--reasoning", "off"]})
    assert "reasoning_budget" not in model.recipe


def test_existing_config_does_not_gain_a_budget_on_load_save(tmp_path):
    from arc_llama.config import load_config

    cfg = _make_config_with_gpu(tmp_path)
    cfg.models = [ModelConfig("old", "/old.gguf", 18080, cfg.gpus[0].pci_slot, recipe={"ctx": 8192})]
    path = tmp_path / "config.toml"
    cfg.save(path)
    restored = load_config(path)
    assert restored.models[0].launch_recipe().reasoning_budget is None
    restored.save(path)
    assert "reasoning_budget" not in path.read_text()


@pytest.mark.parametrize(
    "bad_name",
    [
        ".hidden",  # starts with dot
        "has space",  # contains space
        "has/slash",  # contains slash
        "has@at",  # contains @
        "",  # empty
        "-starts-with-dash",  # starts with non-alphanumeric
    ],
)
def test_add_local_model_rejects_invalid_name(bad_name, tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with pytest.raises(ValueError, match="Model name .* must match"):
        add_local_model(
            cfg,
            name=bad_name,
            path=str(model_file),
            gpu_pci_slot="0000:03:00.0",
        )


def test_add_local_model_missing_file(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)

    with pytest.raises(FileNotFoundError, match="Model file not found"):
        add_local_model(
            cfg,
            name="test-model",
            path=str(tmp_path / "nonexistent.gguf"),
            gpu_pci_slot="0000:03:00.0",
        )


def test_add_local_model_registers_a_later_shard_as_its_first(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    for i in (1, 2):
        (tmp_path / f"big-0000{i}-of-00002.gguf").write_bytes(b"fake")

    model = add_local_model(
        cfg,
        name="big",
        path=str(tmp_path / "big-00002-of-00002.gguf"),
        gpu_pci_slot="0000:03:00.0",
    )
    assert Path(model.path).name == "big-00001-of-00002.gguf"


def test_add_local_model_missing_gpu(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with pytest.raises(ValueError, match="GPU 0000:99:00.0 not in config"):
        add_local_model(
            cfg,
            name="test-model",
            path=str(model_file),
            gpu_pci_slot="0000:99:00.0",
        )


def test_add_local_model_duplicate_name(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    add_local_model(
        cfg,
        name="test-model",
        path=str(model_file),
        gpu_pci_slot="0000:03:00.0",
    )

    model_file2 = tmp_path / "model2.gguf"
    model_file2.write_bytes(b"fake2")

    with pytest.raises(ValueError, match="Model name 'test-model' already registered"):
        add_local_model(
            cfg,
            name="test-model",
            path=str(model_file2),
            gpu_pci_slot="0000:03:00.0",
        )


def test_add_local_model_duplicate_port(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    add_local_model(
        cfg,
        name="test-model",
        path=str(model_file),
        gpu_pci_slot="0000:03:00.0",
        port=18080,
    )

    model_file2 = tmp_path / "model2.gguf"
    model_file2.write_bytes(b"fake2")

    with pytest.raises(ValueError, match="Port 18080 already in use"):
        add_local_model(
            cfg,
            name="test-model2",
            path=str(model_file2),
            gpu_pci_slot="0000:03:00.0",
            port=18080,
        )


def test_add_local_model_recipe_overrides_applied(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    mc = add_local_model(
        cfg,
        name="test-model",
        path=str(model_file),
        gpu_pci_slot="0000:03:00.0",
        recipe_overrides={"ctx": 12345, "parallel": 4},
    )

    assert mc.recipe["ctx"] == 12345
    assert mc.recipe["parallel"] == 4
    assert mc.recipe["n_gpu_layers"] == 999  # from default_recipe


def test_add_local_model_auto_mtp_heads(tmp_path):
    """When has_mtp_heads returns True, recipe should enable draft-mtp only."""
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=True),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

        mc = add_local_model(
            cfg,
            name="test-model",
            path=str(model_file),
            gpu_pci_slot="0000:03:00.0",
        )

    assert mc.recipe["spec_type"] == "draft-mtp"
    assert mc.recipe["spec_draft_n_max"] == 3
    assert "ubatch_size" not in mc.recipe


def test_add_local_model_passes_backend_to_recipe(tmp_path):
    """The GPU's configured backend is forwarded to default_recipe."""
    from arc_llama.arch import Backend

    cfg = _make_config_with_gpu(tmp_path)
    cfg.gpus[0].backend = Backend.VULKAN.value
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

        add_local_model(
            cfg,
            name="test-model",
            path=str(model_file),
            gpu_pci_slot="0000:03:00.0",
        )

    assert mock_recipe.call_count == 1
    call_kwargs = mock_recipe.call_args.kwargs
    assert call_kwargs["backend"] == Backend.VULKAN


def test_add_local_model_moe_offload_on_tight_vram(tmp_path):
    """MoE models whose estimated footprint exceeds VRAM get n_cpu_moe set to
    the minimum feasible layer count (from the shared router estimator)."""
    cfg = _make_config_with_gpu(tmp_path)
    cfg.gpus[0].vram_mb = 10 * 1024  # 10 GB
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    # Fake tensor table: 12 GiB total, 8 MoE layers of 1 GiB expert tensors
    # each. Offloading targets at least a 32K context (raising from the 4K
    # fallback), where fixed costs require 5 layers host-side.
    fake_scan = (12 * 1024**3, {i: 1024**3 for i in range(8)})

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=True),
        patch("arc_llama.router.scan_weight_tensors", return_value=fake_scan),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=4096,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

        mc = add_local_model(
            cfg,
            name="moe-model",
            path=str(model_file),
            gpu_pci_slot="0000:03:00.0",
        )

    assert mc.recipe["ctx"] == 32768
    assert mc.recipe["n_cpu_moe"] == 5


def test_add_local_model_moe_no_offload_when_vram_headroom(tmp_path):
    """MoE models that fit without offload do not get n_cpu_moe."""
    cfg = _make_config_with_gpu(tmp_path)  # 24 GB
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    fake_scan = (4 * 1024**3, {i: 512 * 1024**2 for i in range(4)})

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=True),
        patch("arc_llama.router.scan_weight_tensors", return_value=fake_scan),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

        mc = add_local_model(
            cfg,
            name="moe-model",
            path=str(model_file),
            gpu_pci_slot="0000:03:00.0",
        )

    assert "n_cpu_moe" not in mc.recipe


def test_add_local_model_auto_port(tmp_path, mock_recipe_and_mtp):
    """When port is not specified, it should auto-assign the next free port."""
    cfg = _make_config_with_gpu(tmp_path)
    # Pre-populate with a model on port 18080
    cfg.models.append(
        ModelConfig(
            name="existing",
            path=str(tmp_path / "existing.gguf"),
            port=18080,
            gpu_pci_slot="0000:03:00.0",
        )
    )
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    mc = add_local_model(
        cfg,
        name="test-model",
        path=str(model_file),
        gpu_pci_slot="0000:03:00.0",
    )

    assert mc.port == 18081  # next free after 18080


# ===========================================================================
# short_name_from_path
# ===========================================================================


def test_short_name_from_path_basic():
    path = Path("/models/Qwen3-27B-Q4_K_M.gguf")
    assert short_name_from_path(path, set()) == "qwen3-27b-q4_k_m"


def test_short_name_from_path_unique_on_collision():
    used = set()
    path1 = Path("/models/Qwen3-27B-Q4_K_M.gguf")
    name1 = short_name_from_path(path1, used)
    assert name1 == "qwen3-27b-q4_k_m"
    used.add(name1)

    # Same filename in different directory — should get -2 suffix
    path2 = Path("/other/Qwen3-27B-Q4_K_M.gguf")
    name2 = short_name_from_path(path2, used)
    assert name2 == "qwen3-27b-q4_k_m-2"
    used.add(name2)

    # Third collision
    name3 = short_name_from_path(path1, used)
    assert name3 == "qwen3-27b-q4_k_m-3"


def test_short_name_from_path_strips_gguf_suffix():
    path = Path("/models/model.gguf")
    assert short_name_from_path(path, set()) == "model"


def test_short_name_from_path_strips_imatrix_suffix():
    path = Path("/models/model.imatrix.gguf")
    assert short_name_from_path(path, set()) == "model"


# ===========================================================================
# register_discovered
# ===========================================================================


def test_register_discovered_skips_already_registered(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "Qwen3-27B-Q4_K_M.gguf"
    model_file.write_bytes(b"fake")

    # First registration
    added1 = register_discovered(cfg, [model_file])
    assert len(added1) == 1

    # Second registration should skip
    added2 = register_discovered(cfg, [model_file])
    assert added2 == []


def test_register_discovered_skips_nonexistent_files(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    existing = tmp_path / "existing.gguf"
    existing.write_bytes(b"fake")
    missing = tmp_path / "missing.gguf"

    added = register_discovered(cfg, [existing, missing])
    assert len(added) == 1
    assert added[0].path == str(existing.resolve())


def test_register_discovered_correct_recipe_assignment(tmp_path, mock_recipe_and_mtp):
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "Qwen3-27B-Q4_K_M.gguf"
    model_file.write_bytes(b"fake")

    added = register_discovered(cfg, [model_file])
    assert len(added) == 1
    assert added[0].kv_class == "qwen3_dense"
    assert added[0].recipe["n_gpu_layers"] == 999


def test_register_discovered_no_gpus_raises(tmp_path, mock_recipe_and_mtp):
    cfg = Config(paths=PathsConfig(models_dir=str(tmp_path)), gpus=[])
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with pytest.raises(ValueError, match="No GPUs in config"):
        register_discovered(cfg, [model_file])


def test_register_discovered_uses_first_gpu_when_none_enabled(tmp_path, mock_recipe_and_mtp):
    cfg = Config(
        paths=PathsConfig(models_dir=str(tmp_path)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                enabled=False,
                name="Arc Pro B60",
            )
        ],
    )
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    added = register_discovered(cfg, [model_file])
    assert len(added) == 1
    assert added[0].gpu_pci_slot == "0000:03:00.0"


def test_register_discovered_auto_mtp(tmp_path):
    """Discovered models with MTP heads get draft-mtp in recipe."""
    cfg = _make_config_with_gpu(tmp_path)
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=True),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )

        added = register_discovered(cfg, [model_file])

    assert len(added) == 1
    assert added[0].recipe["spec_type"] == "draft-mtp"
    assert added[0].recipe["spec_draft_n_max"] == 3
    assert "ubatch_size" not in added[0].recipe


# ===========================================================================
# _slugify_for_name (from cli.py)
# ===========================================================================


def test_slugify_for_name_basic():
    from arc_llama.cli import _slugify_for_name

    assert _slugify_for_name("repo-name", "model-Q4_K_M.gguf") == "repo-name-q4_k_m"


def test_slugify_for_name_strips_special_chars():
    from arc_llama.cli import _slugify_for_name

    # Underscore is allowed in the character class, slash becomes hyphen
    assert _slugify_for_name("my_org/repo", "file.gguf") == "my_org-repo"


def test_slugify_for_name_extracts_quant():
    from arc_llama.cli import _slugify_for_name

    assert _slugify_for_name("repo", "model-IQ2_XXS.gguf") == "repo-iq2_xxs"
    assert _slugify_for_name("repo", "model-UD-Q4_K_M.gguf") == "repo-ud-q4_k_m"
    assert _slugify_for_name("repo", "model-Q8_0.gguf") == "repo-q8_0"


def test_slugify_for_name_empty_parent():
    from arc_llama.cli import _slugify_for_name

    assert _slugify_for_name("", "model-Q4_K_M.gguf") == "model-q4_k_m"


# ===========================================================================
# Existing discovery test
# ===========================================================================


def test_discover_and_register_ggufs_skips_hidden_symlink_and_existing_files(tmp_path):
    import sys

    models_dir = tmp_path / "models"
    nested = models_dir / "vendor" / "model"
    nested.mkdir(parents=True)
    first = nested / "Qwen3-27B-Q4_K_M.gguf"
    first.write_bytes(b"fake gguf")
    (nested / "notes.txt").write_text("not a model")
    hidden = models_dir / ".hidden"
    hidden.mkdir()
    (hidden / "ignored.gguf").write_bytes(b"hidden")
    try:
        (models_dir / "link.gguf").symlink_to(first)
    except OSError:
        if sys.platform == "win32":
            pytest.skip("Windows symlink creation requires elevated privileges")
        raise

    cfg = Config(
        paths=PathsConfig(models_dir=str(models_dir)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                name="Arc Pro B60",
            )
        ],
    )

    discovered = discover_ggufs(cfg)
    added = register_discovered(cfg, discovered)
    added_again = register_discovered(cfg, discovered)

    assert discovered == [first.resolve()]
    assert [model.name for model in added] == ["qwen3-27b-q4_k_m"]
    assert added[0].kv_class == "qwen3_dense"
    assert added_again == []
    assert len(cfg.models) == 1


# ===========================================================================
# Sidecar speculative-draft detection
# ===========================================================================


def _write_gguf(p: Path, size: int) -> Path:
    p.write_bytes(b"\0" * size)
    return p


def test_find_draft_model_pairs_sidecar(tmp_path):
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    draft = _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 200)
    assert find_draft_model(main) == draft


def test_find_draft_model_split_main_pairs_draft_bigger_than_shard1(tmp_path):
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL-00001-of-00002.gguf", 1000)
    _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL-00002-of-00002.gguf", 3000)
    draft = _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 2000)
    assert find_draft_model(main) == draft


def test_find_draft_model_missing_main_returns_none(tmp_path):
    _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 200)
    assert find_draft_model(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf") is None


def test_find_draft_model_none_without_sibling(tmp_path):
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    assert find_draft_model(main) is None


def test_find_draft_model_ignores_mid_name_mtp(tmp_path):
    # A full model with *embedded* MTP heads must not be read as a draft.
    main = _write_gguf(tmp_path / "Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf", 4000)
    assert find_draft_model(main) is None
    assert looks_like_draft(main) is False


def test_find_draft_model_ignores_larger_sibling(tmp_path):
    # A draft-prefixed file bigger than the main model is not its draft.
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 1000)
    _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 5000)
    assert find_draft_model(main) is None


def test_find_draft_model_requires_name_match(tmp_path):
    # A draft from a different model family is not paired.
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    _write_gguf(tmp_path / "mtp-llama-3-8b-instruct.gguf", 200)
    assert find_draft_model(main) is None


def test_looks_like_draft(tmp_path):
    _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    draft = _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 200)
    assert looks_like_draft(draft) is True


def test_is_draft_gguf_and_dflash_pairing(tmp_path):
    assert is_draft_gguf("MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf")
    assert is_draft_gguf("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf")
    assert is_draft_gguf("dflash2-LFM3-1.7B-Q4_K_M.gguf")
    assert is_draft_gguf("draft-model.gguf")
    assert is_draft_gguf("eagle-model.gguf")
    assert is_draft_gguf("medusa-model.gguf")
    assert is_draft_gguf("model.mtp.gguf")
    assert not is_draft_gguf("Qwen4-35B-A3B-Q4_K_M.gguf")
    assert not is_draft_gguf("mtp-mmproj-model.gguf")
    assert not is_draft_gguf("mtp-Qwen4-35B-00002-of-00002.gguf")
    assert not is_draft_gguf("dflash-notes.txt")

    main = _write_gguf(tmp_path / "Qwen4-35B-A3B-UD-Q4_K_M.gguf", 4000)
    dflash = _write_gguf(tmp_path / "dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 250)
    assert find_draft_model(main) == dflash
    assert looks_like_draft(dflash) is True


def test_add_local_model_wires_sidecar_draft(tmp_path):
    cfg = _make_config_with_gpu(tmp_path)
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    draft = _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 200)
    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
    ):
        mc = add_local_model(cfg, name="gemma-qat", path=str(main), gpu_pci_slot="0000:03:00.0")
    assert mc.recipe["spec_type"] == "draft-mtp"
    assert Path(mc.recipe["spec_draft_model"]).resolve() == draft.resolve()
    assert mc.recipe["spec_draft_ngl"] == 999
    assert mc.recipe["spec_draft_n_max"] == 3


def test_add_local_model_no_spec_without_draft(tmp_path):
    cfg = _make_config_with_gpu(tmp_path)
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
    ):
        mc = add_local_model(cfg, name="gemma-qat", path=str(main), gpu_pci_slot="0000:03:00.0")
    assert "spec_type" not in mc.recipe
    assert "spec_draft_model" not in mc.recipe


def test_register_discovered_skips_draft_and_wires_parent(tmp_path):
    cfg = _make_config_with_gpu(tmp_path)
    main = _write_gguf(tmp_path / "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", 4000)
    draft = _write_gguf(tmp_path / "mtp-gemma-4-26B-A4B-it.gguf", 200)
    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
    ):
        added = register_discovered(cfg, [main, draft])
    # The draft is not registered as its own standalone model.
    assert len(added) == 1
    mc = added[0]
    assert Path(mc.path).resolve() == main.resolve()
    assert Path(mc.recipe["spec_draft_model"]).resolve() == draft.resolve()


_HYBRID_MTP_PRESET = {"spec_type": "draft-mtp,ngram-mod", "spec_draft_n_max": 3, "spec_draft_p_min": 0.75}


@pytest.mark.parametrize(
    ("backend", "moe", "expected"),
    [
        ("sycl", False, _HYBRID_MTP_PRESET),  # dense 27B on SYCL: measured win
        ("vulkan", False, {}),  # Vulkan MTP on Intel is untested
        ("sycl", True, {}),  # MoE hybrids lost speed with MTP
    ],
)
@pytest.mark.parametrize("discovered", [False, True])
def test_hybrid_mtp_preset_only_for_dense_models_on_sycl(tmp_path, backend, moe, expected, discovered):
    cfg = _make_config_with_gpu(tmp_path)
    cfg.gpus[0].backend = backend
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"fake")

    with (
        patch("arc_llama.models.default_recipe") as mock_recipe,
        patch("arc_llama.models.has_mtp_heads", return_value=True),
        patch("arc_llama.models.is_hybrid_ssm", return_value=True),
        patch("arc_llama.models.is_moe", return_value=moe),
        patch("arc_llama.models._suggest_moe_offload", return_value=None),
    ):
        from arc_llama.recipes import KVCacheType, LaunchRecipe

        mock_recipe.return_value = LaunchRecipe(
            n_gpu_layers=999,
            ctx=8192,
            parallel=1,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q8_0,
        )
        if discovered:
            recipe = register_discovered(cfg, [model_file])[0].recipe or {}
        else:
            recipe = add_local_model(
                cfg, name="hybrid-model", path=str(model_file), gpu_pci_slot="0000:03:00.0"
            ).recipe or {}

    assert {k: recipe[k] for k in _HYBRID_MTP_PRESET if k in recipe} == expected


def test_download_honors_accepted_revision_even_when_head_changes(mock_hf_module, tmp_path):
    mock, api = mock_hf_module
    original = api.model_info.side_effect
    accepted = "a" * 40
    def info(repo, **kwargs):
        result = original(repo, **kwargs)
        result.sha = accepted if kwargs.get("revision") == accepted else "b" * 40
        return result
    api.model_info.side_effect = info
    with _make_download_from_hf_test_env(mock_hf_module):
        result = download_from_hf(HFModelSpec("org/repo", "model.gguf", None), target_dir=tmp_path, revision=accepted)
    assert result.is_file()
    api.model_info.assert_called_once_with("org/repo", files_metadata=True, revision=accepted)
    assert mock.hf_hub_download.call_args.kwargs["revision"] == accepted


def test_download_rejects_server_revision_substitution(mock_hf_module, tmp_path):
    mock, _ = mock_hf_module
    with _make_download_from_hf_test_env(mock_hf_module), pytest.raises(ValueError, match="different revision"):
        download_from_hf(HFModelSpec("org/repo", "model.gguf", None), target_dir=tmp_path, revision="b" * 40)
    mock.hf_hub_download.assert_not_called()


@pytest.mark.parametrize("revision", ["main", "../bad", "a" * 41])
def test_download_rejects_mutable_or_invalid_accepted_revision(mock_hf_module, tmp_path, revision):
    mock, api = mock_hf_module
    with _make_download_from_hf_test_env(mock_hf_module), pytest.raises(ValueError, match="Invalid immutable"):
        download_from_hf(HFModelSpec("org/repo", "model.gguf", None), target_dir=tmp_path, revision=revision)
    api.model_info.assert_not_called()
    mock.hf_hub_download.assert_not_called()


def test_download_from_hf_resumes_and_skips_verified_files(mock_hf_module, tmp_path):
    """A retry keeps finished shards and skips files an earlier attempt published."""
    mock_module, mock_api = mock_hf_module
    names = ["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"]
    mock_api.list_repo_files.return_value = names
    data = b"GGUFsynthetic fixture"
    fetched: list[str] = []
    fail = {names[1]}

    def transfer(**kwargs):
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        if path.exists():  # the hub SDK skips files it already finished
            return str(path)
        fetched.append(kwargs["filename"])
        if kwargs["filename"] in fail:
            raise ConnectionError("network dropped")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return str(path)

    mock_module.hf_hub_download.side_effect = transfer
    spec = HFModelSpec(repo="org/repo", file=names[0], quant=None)
    with _make_download_from_hf_test_env(mock_hf_module):
        with pytest.raises(ConnectionError):
            download_from_hf(spec, target_dir=tmp_path)
        fail.clear()
        download_from_hf(spec, target_dir=tmp_path)
        assert fetched == names + [names[1]]  # shard 1 was not fetched twice
        assert not list(tmp_path.glob(".arc-download-*"))
        fetched.clear()
        mock_module.hf_hub_download.reset_mock()
        download_from_hf(spec, target_dir=tmp_path)
    mock_module.hf_hub_download.assert_not_called()
    assert all((tmp_path / n).read_bytes() == data for n in names)
