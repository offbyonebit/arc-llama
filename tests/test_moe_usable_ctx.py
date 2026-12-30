"""Tests for MD01: MoE target context >= 32K and mmproj accounting in offload."""

from __future__ import annotations

from pathlib import Path

import pytest

import arc_llama.models as models_mod
import arc_llama.router as router_mod
from arc_llama.arch import Arch, Backend
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig
from arc_llama.models import add_local_model

_MIB = 1024 * 1024


def _make_moe_scan() -> tuple[int, dict[int, int]]:
    # 20.4 GiB total model, 40 MoE layers with ~480 MiB routed experts each.
    total_bytes = int(20.4 * 1024 * _MIB)
    expert_by_layer = {i: 480 * _MIB for i in range(40)}
    return total_bytes, expert_by_layer


def _make_cfg(tmp_path: Path, vram_mb: int) -> Config:
    return Config(
        paths=PathsConfig(llama_server="/usr/bin/llama-server", state_dir=str(tmp_path / "state")),
        server=ServerConfig(port=11437),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                name="Arc GPU",
                arch=Arch.BATTLEMAGE.value,
                backend=Backend.VULKAN.value,
                sycl_index=0,
                vram_mb=vram_mb,
                enabled=True,
            )
        ],
    )


@pytest.mark.parametrize("vram_mb", [12288, 16384])
@pytest.mark.parametrize("with_mmproj", [False, True])
def test_big_moe_gets_32k_ctx_and_fits_with_or_without_mmproj(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vram_mb: int, with_mmproj: bool
) -> None:
    model_file = tmp_path / "big-moe-35b-a3b.gguf"
    model_file.write_bytes(b"GGUF")
    mmproj_file = tmp_path / "mmproj-model.gguf"
    if with_mmproj:
        mmproj_file.write_bytes(b"\x00" * (1024 * 1024))  # fake file; stat patched below

    scan = _make_moe_scan()
    monkeypatch.setattr(router_mod, "scan_weight_tensors", lambda _p: scan)
    monkeypatch.setattr(
        router_mod,
        "estimate_weight_vram_bytes",
        lambda _p, n_cpu_moe=0: scan[0] - sum(scan[1].get(i, 0) for i in range(n_cpu_moe)),
    )
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _p: 20 * 1024)
    monkeypatch.setattr(router_mod, "kv_bytes_f16_at_ctx", lambda _p, ctx, **_kw: 20 * 1024 * ctx)
    monkeypatch.setattr(router_mod, "recurrent_state_bytes", lambda _p, **_kw: None)
    monkeypatch.setattr(models_mod, "gguf_weight_bytes", lambda _p: scan[0])
    monkeypatch.setattr(models_mod, "trained_context_length", lambda _p: 131072)
    monkeypatch.setattr(models_mod, "kv_bytes_per_token_f16", lambda _p: 20 * 1024)
    monkeypatch.setattr(models_mod, "kv_bytes_f16_at_ctx", lambda _p, ctx, **_kw: 20 * 1024 * ctx)
    monkeypatch.setattr(models_mod, "has_mtp_heads", lambda _p: False)
    monkeypatch.setattr(models_mod, "find_draft_model", lambda _p: None)
    monkeypatch.setattr(models_mod, "is_moe", lambda _p: True)
    monkeypatch.setattr(
        models_mod,
        "find_mmproj",
        (lambda _p: mmproj_file) if with_mmproj else (lambda _p: None),
    )
    if with_mmproj:
        monkeypatch.setattr(router_mod, "mmproj_vram_mb", lambda r: 1200 if r.get("mmproj") and r.get("mmproj_offload") is not False else 0)

    cfg = _make_cfg(tmp_path, vram_mb)
    entry = add_local_model(
        cfg,
        name="big-moe",
        path=str(model_file),
        gpu_pci_slot="0000:03:00.0",
    )
    assert entry.recipe["ctx"] >= 32768
    assert entry.recipe["n_cpu_moe"] > 0
    # Load guard must accept the chosen recipe as-is.
    need = router_mod.guard_vram_mb(cfg, entry, cfg.gpus[0])
    assert need is not None and need <= vram_mb


def test_min_moe_offload_layers_counts_mmproj(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    scan = _make_moe_scan()
    monkeypatch.setattr(router_mod, "scan_weight_tensors", lambda _p: scan)
    monkeypatch.setattr(
        router_mod,
        "estimate_weight_vram_bytes",
        lambda _p, n_cpu_moe=0: scan[0] - sum(scan[1].get(i, 0) for i in range(n_cpu_moe)),
    )
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _p: 20 * 1024)
    monkeypatch.setattr(router_mod, "kv_bytes_f16_at_ctx", lambda _p, ctx, **_kw: 20 * 1024 * ctx)
    monkeypatch.setattr(router_mod, "recurrent_state_bytes", lambda _p, **_kw: None)
    monkeypatch.setattr(
        router_mod,
        "mmproj_vram_mb",
        lambda r: 1500 if r.get("mmproj") else 0,
    )
    model_no_mm = ModelConfig(
        name="m",
        path=str(tmp_path / "m.gguf"),
        port=18080,
        gpu_pci_slot="0000:03:00.0",
        recipe={"ctx": 32768},
    )
    model_with_mm = ModelConfig(
        name="m",
        path=str(tmp_path / "m.gguf"),
        port=18080,
        gpu_pci_slot="0000:03:00.0",
        recipe={"ctx": 32768, "mmproj": str(tmp_path / "mmproj.gguf")},
    )
    n_plain = router_mod.min_moe_offload_layers(model_no_mm, 12288)
    n_mm = router_mod.min_moe_offload_layers(model_with_mm, 12288)
    assert n_plain is not None and n_mm is not None
    assert n_mm > n_plain


def test_fitting_moe_leaves_recipe_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "small-moe.gguf"
    model_file.write_bytes(b"GGUF")
    scan = (4000 * _MIB, {i: 100 * _MIB for i in range(16)})
    monkeypatch.setattr(router_mod, "scan_weight_tensors", lambda _p: scan)
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _p: 20 * 1024)
    monkeypatch.setattr(router_mod, "kv_bytes_f16_at_ctx", lambda _p, ctx, **_kw: 20 * 1024 * ctx)
    monkeypatch.setattr(router_mod, "recurrent_state_bytes", lambda _p, **_kw: None)
    monkeypatch.setattr(models_mod, "gguf_weight_bytes", lambda _p: scan[0])
    monkeypatch.setattr(models_mod, "trained_context_length", lambda _p: 131072)
    monkeypatch.setattr(models_mod, "kv_bytes_per_token_f16", lambda _p: 20 * 1024)
    monkeypatch.setattr(models_mod, "kv_bytes_f16_at_ctx", lambda _p, ctx, **_kw: 20 * 1024 * ctx)
    monkeypatch.setattr(models_mod, "has_mtp_heads", lambda _p: False)
    monkeypatch.setattr(models_mod, "find_draft_model", lambda _p: None)
    monkeypatch.setattr(models_mod, "find_mmproj", lambda _p: None)
    monkeypatch.setattr(models_mod, "is_moe", lambda _p: True)

    cfg = _make_cfg(tmp_path, 24576)
    entry = add_local_model(cfg, name="small-moe", path=str(model_file), gpu_pci_slot="0000:03:00.0")
    assert "n_cpu_moe" not in entry.recipe
    assert entry.recipe["ctx"] == 131072
