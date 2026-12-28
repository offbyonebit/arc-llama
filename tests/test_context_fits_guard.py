"""A model Arc Llama just added must pass Arc Llama's own load guard.

The context used to be picked from the model file alone, while the guard also
counts the vision projector, a draft model and the SYCL staging buffer. So a
fresh model could be refused on its first load. The model files here are
sparse: only their sizes and metadata count, and no GPU is needed.
"""

from __future__ import annotations

import gguf
import numpy as np
import pytest
from helpers import sparse_file

from arc_llama import router as router_mod
from arc_llama.config import Config, GPUConfig
from arc_llama.failures import StartupFailureError
from arc_llama.models import add_local_model, register_discovered
from arc_llama.router import Router

GIB = 1024**3


@pytest.fixture(autouse=True)
def _linux_margin(monkeypatch):
    """Same numbers on every platform; test_windows_margin_fit covers the Windows margin."""
    monkeypatch.setattr(router_mod, "_VRAM_SAFETY_MARGIN_MB", 768)


def _gguf(path, gib, *, layers=36, trained=131072):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(layers)
    w.add_context_length(trained)
    w.add_embedding_length(4096)
    w.add_head_count(32)
    w.add_head_count_kv(8)
    w.add_key_length(128)
    w.add_value_length(128)
    n = int(gib * GIB) // layers // 4096 * 1024
    for i in range(layers):  # the tensor table adds up to the file size
        w.add_tensor_info(f"blk.{i}.ffn_down.weight", (n,), np.dtype(np.float32), n * 4)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    header = path.read_bytes()
    sparse_file(path, int(gib * GIB) + 1024 * 1024)
    with path.open("r+b") as f:
        f.write(header)


def _cfg(vram_gb, backend="vulkan"):
    gpu = GPUConfig(
        pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage",
        vram_mb=vram_gb * 1024, backend=backend, enabled=True,
    )
    return Config(gpus=[gpu])


def _add(cfg, path, how="add", **kw):
    if how == "scan":
        return register_discovered(cfg, [path])[0]
    return add_local_model(cfg, name="demo", path=str(path), gpu_pci_slot=cfg.gpus[0].pci_slot, **kw)


def _guard(cfg, model):
    Router(cfg)._check_vram_fit(model, cfg.gpus[0])


@pytest.mark.parametrize("how", ["add", "scan"])
@pytest.mark.parametrize("backend", ["vulkan", "sycl"])
@pytest.mark.parametrize("projector", [False, True])
def test_new_model_passes_the_guard(tmp_path, how, backend, projector):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 7.2)
    if projector:
        _gguf(tmp_path / "mmproj-demo-9b-f16.gguf", 0.9, layers=1)
    cfg = _cfg(12, backend)

    model = _add(cfg, path, how)

    assert bool(model.recipe.get("mmproj")) is projector
    assert model.recipe["ctx"] > 4096
    assert "mmproj_offload" not in model.recipe  # there was room for it on the card
    _guard(cfg, model)


def test_sidecar_draft_is_counted(tmp_path):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 7.2)
    _gguf(tmp_path / "mtp-demo-9b.gguf", 1.0, layers=1)
    cfg = _cfg(12)
    model = _add(cfg, path)
    assert model.recipe["spec_draft_model"]
    _guard(cfg, model)


@pytest.mark.parametrize("how", ["add", "scan"])
def test_projector_moves_to_ram_when_it_never_fits(tmp_path, how):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 5.5)
    _gguf(tmp_path / "mmproj-demo-9b-f16.gguf", 0.9, layers=1)
    cfg = _cfg(8)

    model = _add(cfg, path, how)

    assert model.recipe["mmproj_offload"] is False
    assert model.recipe["ctx"] >= 4096
    _guard(cfg, model)


def test_projector_stays_put_when_ram_would_not_help(tmp_path):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 9)
    _gguf(tmp_path / "mmproj-demo-9b-f16.gguf", 0.9, layers=1)
    model = _add(_cfg(8), path)
    assert "mmproj_offload" not in model.recipe
    assert model.recipe["ctx"] == 4096


def test_chosen_context_is_left_alone_and_the_refusal_names_one_that_fits(tmp_path):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 7.2)
    _gguf(tmp_path / "mmproj-demo-9b-f16.gguf", 0.9, layers=1)
    cfg = _cfg(12)
    model = _add(cfg, path, recipe_overrides={"ctx": 100_000})
    assert model.recipe["ctx"] == 100_000

    with pytest.raises(StartupFailureError, match=r"Try a context of (\d+)\.$") as err:
        _guard(cfg, model)

    suggested = int(err.value.message.rsplit(" ", 1)[1].rstrip("."))
    model.recipe["ctx"] = suggested
    _guard(cfg, model)
    model.recipe["ctx"] = suggested + 4096
    with pytest.raises(StartupFailureError):
        _guard(cfg, model)


def test_refusal_leaves_the_hint_out_when_no_context_fits(tmp_path):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 9)
    cfg = _cfg(8)
    model = _add(cfg, path)
    with pytest.raises(StartupFailureError) as err:
        _guard(cfg, model)
    assert "Try a context" not in err.value.message


@pytest.mark.parametrize("room_mb, expected", [(2000, 10000), (700, 8192), (400, 4096), (300, None)])
def test_odd_trained_context_steps_down_to_4096_at_most(tmp_path, monkeypatch, room_mb, expected):
    """10000 is no multiple of 4096. Stepping down must not end up below 4096."""
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 1, trained=10000)
    cfg = _cfg(24)
    model = _add(cfg, path)
    assert model.recipe["ctx"] == 10000
    monkeypatch.setattr(
        router_mod, "guard_vram_mb", lambda _cfg, m, _gpu: m.recipe["ctx"] * 1000 // 12000
    )
    assert router_mod.largest_fitting_ctx(cfg, model, cfg.gpus[0], room_mb) == expected
    assert model.recipe["ctx"] == 10000  # only asked, never changed


def test_split_cards_count_together(tmp_path):
    path = tmp_path / "demo-9b-Q4_K_M.gguf"
    _gguf(path, 14)
    cfg = _cfg(12)
    second = GPUConfig(
        pci_slot="0000:04:00.0", sycl_index=1, arch="battlemage",
        vram_mb=12 * 1024, backend="vulkan", enabled=True,
    )
    cfg.gpus.append(second)
    slots = [g.pci_slot for g in cfg.gpus]
    model = _add(cfg, path, recipe_overrides={"tensor_split": [1.0, 1.0], "split_gpus": slots, "ctx": 131072})
    with pytest.raises(StartupFailureError, match="Try a context of") as err:
        _guard(cfg, model)
    model.recipe["ctx"] = int(err.value.message.rsplit(" ", 1)[1].rstrip("."))
    assert model.recipe["ctx"] > 4096
    _guard(cfg, model)
