"""Table tests for SWA KV-cache families verified against llama.cpp src/models/*.cpp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import arc_llama.gguf_meta as gm
from arc_llama.arch import Arch, Backend
from arc_llama.config import Config, GPUConfig, PathsConfig, ServerConfig
from arc_llama.models import add_local_model
from arc_llama.recipes import KVCacheType, suggest_ctx


def _pad256(n: int) -> int:
    return ((n + 255) // 256) * 256


@pytest.mark.parametrize(
    "arch,layers,window,meta_extra,full_layers,swa_layers,expected_window",
    [
        # phi3: llama.cpp disables SWA completely (all layers full context)
        ("phi3", 32, 2048, {}, 32, 0, 0),
        # gemma2: default pattern=2, default window=4096 (even layers SWA)
        ("gemma2", 26, None, {}, 13, 13, 4096),
        # gemma3: default pattern=6 (layer % 6 == 5 full)
        ("gemma3", 34, 1024, {}, 5, 29, 1024),
        # gemma3n: default pattern=5 (layer % 5 == 4 full)
        ("gemma3n", 30, 512, {}, 6, 24, 512),
        # gemma4: reads sliding_window_pattern array
        (
            "gemma4",
            10,
            1024,
            {
                "attention.sliding_window_pattern": [True, True, False, True, True] * 2,
                "attention.key_length_swa": 128,
                "attention.value_length_swa": 128,
            },
            2,
            8,
            1024,
        ),
        # gpt-oss: default pattern=2 (even layers SWA)
        ("gpt-oss", 24, 128, {}, 12, 12, 128),
        # muse-glimmer: default pattern=4 (layer % 4 == 3 full)
        ("muse-glimmer", 16, 1024, {}, 4, 12, 1024),
        # cohere2: default pattern=4 (layer % 4 == 3 full)
        ("cohere2", 16, 4096, {}, 4, 12, 4096),
        # cohere2moe: default pattern=4, dense_first=True (layer % 4 == 0 full)
        ("cohere2moe", 14, 4096, {}, 4, 10, 4096),
        # exaone4: default pattern=4 (layer % 4 == 3 full)
        ("exaone4", 16, 4096, {}, 4, 12, 4096),
        # exaone-moe: default pattern=4, default window=128
        ("exaone-moe", 16, None, {}, 4, 12, 128),
        # olmo2: default pattern=4 (layer % 4 == 3 full)
        ("olmo2", 32, 4096, {}, 8, 24, 4096),
        # afmoe: default pattern=4 (layer % 4 == 3 full)
        ("afmoe", 16, 1024, {}, 4, 12, 1024),
        # mellum: default pattern=4 (layer % 4 == 3 full)
        ("mellum", 16, 2048, {}, 4, 12, 2048),
        # laguna: default pattern=4, dense_first=True (layer % 4 == 0 full)
        ("laguna", 14, 1024, {}, 4, 10, 1024),
        # granite-swa: reads sliding_window_pattern array
        (
            "granite-swa",
            12,
            1024,
            {"attention.sliding_window_pattern": [True, True, False] * 4},
            4,
            8,
            1024,
        ),
        # lfm3: reads sliding_window_pattern array
        (
            "lfm3",
            12,
            512,
            {"attention.sliding_window_pattern": [True, False] * 6},
            6,
            6,
            512,
        ),
        # mimo2: reads sliding_window_pattern array
        (
            "mimo2",
            12,
            128,
            {"attention.sliding_window_pattern": [False, True, True, True] * 3},
            3,
            9,
            128,
        ),
        # inkling2: reads sliding_window_pattern array
        (
            "inkling2",
            12,
            256,
            {"attention.sliding_window_pattern": [True, True, True, False] * 3},
            3,
            9,
            256,
        ),
        # flint: reads sliding_window_pattern array
        (
            "flint",
            12,
            1024,
            {"attention.sliding_window_pattern": [True, True, False, True] * 3},
            3,
            9,
            1024,
        ),
    ],
)
def test_swa_family_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arch: str,
    layers: int,
    window: int | None,
    meta_extra: dict[str, Any],
    full_layers: int,
    swa_layers: int,
    expected_window: int,
) -> None:
    p = tmp_path / f"{arch}.gguf"
    p.write_bytes(b"GGUF")
    meta: dict[str, Any] = {
        "architecture": arch,
        "block_count": layers,
        "attention.head_count_kv": 4,
        "attention.key_length": 128,
        "attention.value_length": 128,
        **meta_extra,
    }
    if window is not None:
        meta["attention.sliding_window"] = window
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)

    ctx = 32768
    ubatch = 512
    bytes_per_layer_tok = 4 * (128 + 128) * 2
    swa_cells = _pad256(min(ctx, expected_window + ubatch)) if expected_window > 0 else ctx
    expected = bytes_per_layer_tok * (full_layers * ctx + swa_layers * swa_cells)
    got = gm.kv_bytes_f16_at_ctx(p, ctx, n_ubatch=ubatch, n_seq=1)
    assert got == expected


def test_gemma4_shared_kv_layers_and_swa_head_dims(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p = tmp_path / "gemma4-e4b.gguf"
    p.write_bytes(b"GGUF")
    # 6 layers: trailing 2 share KV with earlier layers, so only layers 0..3 allocate.
    pattern = [True, True, False, True, True, False]
    meta = {
        "architecture": "gemma4",
        "block_count": 6,
        "attention.sliding_window": 1024,
        "attention.sliding_window_pattern": pattern,
        "attention.shared_kv_layers": 2,
        "attention.head_count_kv": [8, 8, 2, 8, 8, 2],
        "attention.key_length": 512,
        "attention.value_length": 512,
        "attention.key_length_swa": 256,
        "attention.value_length_swa": 256,
    }
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)

    ctx = 32768
    swa_cells = _pad256(1024 + 512)
    expected = (
        3 * (8 * (256 + 256) * 2 * swa_cells)  # layers 0, 1, 3
        + 1 * (2 * (512 + 512) * 2 * ctx)  # layer 2
    )
    assert gm.kv_bytes_f16_at_ctx(p, ctx, n_ubatch=512, n_seq=1) == expected


def test_missing_kv_heads_and_head_dims_use_llama_cpp_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p = tmp_path / "gemma2-minimal.gguf"
    p.write_bytes(b"GGUF")
    meta = {
        "architecture": "gemma2",
        "block_count": 20,
        "embedding_length": 2048,
        "attention.head_count": 16,  # -> head_dim = 128, head_count_kv = 16
        # no head_count_kv, key_length, value_length, or sliding_window (defaults 4096)
    }
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)

    ctx = 16384
    swa_cells = _pad256(4096 + 512)
    per_layer_tok = 16 * (128 + 128) * 2
    expected = per_layer_tok * (10 * ctx + 10 * swa_cells)
    assert gm.kv_bytes_f16_at_ctx(p, ctx, n_ubatch=512, n_seq=1) == expected


def test_phi3_kv_bytes_per_token_ignores_sliding_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p = tmp_path / "phi35.gguf"
    p.write_bytes(b"GGUF")
    meta = {
        "architecture": "phi3",
        "block_count": 32,
        "attention.sliding_window": 2047,
        "attention.head_count": 32,
        "attention.head_count_kv": 32,
        "embedding_length": 3072,
    }
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)
    assert gm.kv_bytes_per_token_f16(p) == 32 * 32 * (96 + 96) * 2


def test_suggest_ctx_uses_nonlinear_swa_function() -> None:
    # Simulate a model with 1 GiB fixed SWA overhead + 64 KiB/token full layers.
    gib = 1024 * 1024 * 1024

    def fake_kv(ctx: int, _ub: int, _par: int) -> int:
        return gib + ctx * 65536

    # Free VRAM = 8192 - 4096 - 768 - 256 = 3072 MiB = 3 GiB.
    # Linear (ignoring fixed 1 GiB) would pick 49152; exact picks 32768.
    ctx = suggest_ctx(
        vram_mb=8192,
        model_file_mb=4096,
        kv_type=KVCacheType.F16,
        compute_buffer_mb=768,
        safety_margin_mb=256,
        f16_bytes_per_token=65536,
        kv_f16_at_ctx=fake_kv,
    )
    assert ctx == 32768


def test_suggest_ctx_falls_back_to_linear_on_mid_search_none() -> None:
    def flaky_kv(ctx: int, _ub: int, _par: int) -> int | None:
        return 1024 * 1024 if ctx == 4096 else None

    # Free VRAM = 8192 - 4096 - 768 - 256 = 3072 MiB = 3 GiB.
    # Linear at 65536 B/tok -> 49152.
    ctx = suggest_ctx(
        vram_mb=8192,
        model_file_mb=4096,
        kv_type=KVCacheType.F16,
        compute_buffer_mb=768,
        safety_margin_mb=256,
        f16_bytes_per_token=65536,
        kv_f16_at_ctx=flaky_kv,
    )
    assert ctx == 49152


def test_malformed_swa_key_length_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p = tmp_path / "gemma4-bad-swa.gguf"
    p.write_bytes(b"GGUF")
    meta = {
        "architecture": "gemma4",
        "block_count": 4,
        "embedding_length": 1024,
        "attention.head_count": 8,
        "attention.sliding_window": 1024,
        "attention.sliding_window_pattern": [True, True, False, True],
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.key_length_swa": [128, 128],  # wrong length
        "attention.value_length_swa": 128,
    }
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)
    assert gm.kv_bytes_f16_at_ctx(p, 8192) is None


def test_add_local_model_uses_exact_phi3_and_swa_ctx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import arc_llama.models as models_mod

    model_file = tmp_path / "phi35-mini.gguf"
    model_file.write_bytes(b"GGUF")
    meta = {
        "architecture": "phi3",
        "block_count": 32,
        "attention.sliding_window": 2047,
        "attention.head_count": 32,
        "attention.head_count_kv": 32,
        "embedding_length": 3072,
    }
    monkeypatch.setattr(gm, "read_gguf_meta", lambda _path: meta)
    monkeypatch.setattr(models_mod, "gguf_weight_bytes", lambda _path: 2400 * 1024 * 1024)
    monkeypatch.setattr(models_mod, "trained_context_length", lambda _path: 131072)
    monkeypatch.setattr(models_mod, "has_mtp_heads", lambda _path: False)
    monkeypatch.setattr(models_mod, "find_mmproj", lambda _path: None)
    monkeypatch.setattr(models_mod, "find_draft_model", lambda _path: None)
    monkeypatch.setattr(models_mod, "is_moe", lambda _path: False)

    cfg = Config(
        paths=PathsConfig(llama_server="/usr/bin/llama-server", state_dir=str(tmp_path / "state")),
        server=ServerConfig(port=11437),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                name="Arc B580",
                arch=Arch.BATTLEMAGE.value,
                backend=Backend.VULKAN.value,
                sycl_index=0,
                vram_mb=12288,
                enabled=True,
            )
        ],
    )
    entry = add_local_model(cfg, name="phi35", path=str(model_file), gpu_pci_slot="0000:03:00.0")
    # 32*32*192*2 = 393,216 B/tok f16 (Vulkan Xe2 picks f16).
    # Available = 12288 - 2400 - 768 - 256 = 8864 MiB -> 23637 tokens -> 20480 (rounded down to 4096).
    assert entry.recipe["ctx"] == 20480
