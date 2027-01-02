"""Tests for SV25: VRAM fit check excludes exactly the models _evict_for stops."""

from __future__ import annotations

import asyncio

import pytest
from helpers import FakeServer

import arc_llama.router as router_mod
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
from arc_llama.failures import StartupFailureError
from arc_llama.router import Router


@pytest.fixture(autouse=True)
def _inline_router_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    async def inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(router_mod.asyncio, "to_thread", inline_to_thread)


def _setup_models(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sizes: dict[str, int],
    gpus: list[GPUConfig],
    models: list[ModelConfig],
    single_resident: bool = False,
) -> Router:
    FakeServer.starts = []
    FakeServer.stops = []
    cfg = Config(server=ServerConfig(single_resident=single_resident), gpus=gpus, models=models)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", lambda m: sizes[m.name])
    return Router(cfg)


def test_shared_gpu_two_15gb_models_swap_cleanly(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu0 = GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")
    m1_file = tmp_path / "m1.gguf"
    m2_file = tmp_path / "m2.gguf"
    m1_file.write_bytes(b"GGUF")
    m2_file.write_bytes(b"GGUF")
    models = [
        ModelConfig("m1", str(m1_file), 18080, gpu0.pci_slot),
        ModelConfig("m2", str(m2_file), 18081, gpu0.pci_slot),
    ]
    rt = _setup_models(
        tmp_path,
        monkeypatch,
        sizes={"m1": 15000, "m2": 15000},
        gpus=[gpu0],
        models=models,
        single_resident=False,
    )

    asyncio.run(rt.ensure_active("m1"))
    assert rt._servers["m1"].is_running

    asyncio.run(rt.ensure_active("m2"))
    assert not rt._servers["m1"].is_running
    assert rt._servers["m2"].is_running
    assert FakeServer.stops == ["m1"]


def test_single_30gb_model_refused_with_out_of_memory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpu0 = GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")
    small_file = tmp_path / "small.gguf"
    huge_file = tmp_path / "huge.gguf"
    small_file.write_bytes(b"GGUF")
    huge_file.write_bytes(b"GGUF")
    models = [
        ModelConfig("small", str(small_file), 18080, gpu0.pci_slot),
        ModelConfig("huge", str(huge_file), 18081, gpu0.pci_slot),
    ]
    rt = _setup_models(
        tmp_path,
        monkeypatch,
        sizes={"small": 15000, "huge": 30000},
        gpus=[gpu0],
        models=models,
        single_resident=False,
    )

    asyncio.run(rt.ensure_active("small"))
    with pytest.raises(StartupFailureError) as exc_info:
        asyncio.run(rt.ensure_active("huge"))
    assert exc_info.value.category == "out_of_memory"
    assert rt._servers["small"].is_running
    assert not rt._servers["huge"].is_running
    assert FakeServer.stops == []


def test_different_gpus_do_not_evict_each_other(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu0 = GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60-0")
    gpu1 = GPUConfig("0000:04:00.0", 1, "battlemage", 24576, "B60-1")
    m1_file = tmp_path / "m1.gguf"
    m2_file = tmp_path / "m2.gguf"
    m1_file.write_bytes(b"GGUF")
    m2_file.write_bytes(b"GGUF")
    models = [
        ModelConfig("m1", str(m1_file), 18080, gpu0.pci_slot),
        ModelConfig("m2", str(m2_file), 18081, gpu1.pci_slot),
    ]
    rt = _setup_models(
        tmp_path,
        monkeypatch,
        sizes={"m1": 15000, "m2": 15000},
        gpus=[gpu0, gpu1],
        models=models,
        single_resident=False,
    )

    asyncio.run(rt.ensure_active("m1"))
    asyncio.run(rt.ensure_active("m2"))
    assert rt._servers["m1"].is_running
    assert rt._servers["m2"].is_running
    assert FakeServer.stops == []


@pytest.mark.parametrize("target_name,expected_stopped", [("single", "split"), ("split", "single")])
def test_split_model_overlap_excluded_from_fit_and_evicted(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    target_name: str,
    expected_stopped: str,
) -> None:
    gpu0 = GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60-0")
    gpu1 = GPUConfig("0000:04:00.0", 1, "battlemage", 24576, "B60-1")
    split_file = tmp_path / "split.gguf"
    single_file = tmp_path / "single.gguf"
    split_file.write_bytes(b"GGUF")
    single_file.write_bytes(b"GGUF")
    split_model = ModelConfig(
        "split",
        str(split_file),
        18080,
        gpu0.pci_slot,
        recipe={"tensor_split": [1.0, 1.0], "split_gpus": [gpu0.pci_slot, gpu1.pci_slot]},
    )
    single_model = ModelConfig("single", str(single_file), 18081, gpu1.pci_slot)
    rt = _setup_models(
        tmp_path,
        monkeypatch,
        sizes={"split": 15000, "single": 15000},
        gpus=[gpu0, gpu1],
        models=[split_model, single_model],
        single_resident=False,
    )

    asyncio.run(rt.ensure_active(expected_stopped))
    target = single_model if target_name == "single" else split_model
    target_gpu = gpu1 if target_name == "single" else gpu0

    assert rt._eviction_targets(target, target_gpu) == {expected_stopped}
    rt._check_vram_fit(target, target_gpu)
    asyncio.run(rt.ensure_active(target_name))
    assert not rt._servers[expected_stopped].is_running
    assert rt._servers[target_name].is_running
    assert FakeServer.stops == [expected_stopped]
