from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from helpers import FakeServer, sparse_file

import arc_llama.router as router_mod
from arc_llama.config import ModelConfig
from arc_llama.failures import StartupFailureError
from arc_llama.router import Router, estimate_model_vram_quick_mb


@pytest.fixture(autouse=True)
def _inline_router_threads(monkeypatch):
    async def inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(router_mod.asyncio, "to_thread", inline_to_thread)


@pytest.mark.parametrize("spec_type, draft_mb", [
    ("", 0), ("ngram-mod", 0), ("draft-mtp", 128), ("ngram-mod,draft-mtp", 128),
])
def test_vram_estimates_add_embedded_mtp_kv(tmp_path, monkeypatch, spec_type, draft_mb):
    path = tmp_path / "mtp.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "qwen35", "block_count": 65, "nextn_predict_layers": 1,
        "attention.head_count_kv": 4,
        "attention.key_length": 256, "attention.value_length": 256,
    })
    model = ModelConfig(name="mtp", path=str(path), port=18080, gpu_pci_slot="gpu",
                        recipe={"ctx": 32768, "cache_type_k": "q8_0"})
    quick_without = estimate_model_vram_quick_mb(model)
    exact_without = router_mod._estimate_model_vram_mb(model, ctx=65536)
    model.recipe["spec_type"] = spec_type
    assert estimate_model_vram_quick_mb(model) == quick_without + draft_mb
    assert router_mod._estimate_model_vram_mb(model, ctx=65536) == exact_without + 2 * draft_mb


def test_mtp_draft_kv_uses_sidecar_path(tmp_path, monkeypatch):
    main = tmp_path / "main.gguf"
    draft = tmp_path / "draft.gguf"
    main.write_bytes(b"GGUF")
    draft.write_bytes(b"GGUF")

    def metadata(path):
        return {
            "architecture": "qwen35_mtp" if str(path) == str(draft) else "qwen35",
            "block_count": 1, "nextn_predict_layers": 0,
            "attention.head_count_kv": 4,
            "attention.key_length": 256, "attention.value_length": 256,
        }

    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", metadata)
    model = ModelConfig(name="mtp", path=str(main), port=18080, gpu_pci_slot="gpu",
                        recipe={"spec_type": "draft-mtp", "spec_draft_model": str(draft)})
    assert router_mod._mtp_draft_kv_mb(model, 32768) == 128
    # The sidecar's own weights load on the GPU too, unless -ngld 0 keeps them on the host.
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _path: 300 * 1_048_576)
    assert router_mod._mtp_draft_kv_mb(model, 32768) == 128 + 300
    model.recipe["spec_draft_ngl"] = 0
    assert router_mod._mtp_draft_kv_mb(model, 32768) == 128
    model.recipe.pop("spec_draft_model")
    assert router_mod._mtp_draft_kv_mb(model, 32768) == 0


def test_named_mtp_draft_counts_like_direct_path(tmp_path, monkeypatch):
    """A draft picked by registered name resolves the same way launch does,
    so the estimate matches the same draft given as a direct path."""
    from arc_llama.config import Config

    main = tmp_path / "main.gguf"
    draft = tmp_path / "draft.gguf"
    main.write_bytes(b"GGUF")
    draft.write_bytes(b"GGUF")

    def metadata(path):
        return {
            "architecture": "qwen35_mtp" if str(path) == str(draft) else "qwen35",
            "block_count": 1, "nextn_predict_layers": 0,
            "attention.head_count_kv": 4,
            "attention.key_length": 256, "attention.value_length": 256,
        }

    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", metadata)
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _path: 300 * 1_048_576)
    direct = ModelConfig(name="mtp", path=str(main), port=18080, gpu_pci_slot="gpu",
                         recipe={"spec_type": "draft-mtp", "spec_draft_model": str(draft)})
    named = ModelConfig(name="mtp", path=str(main), port=18080, gpu_pci_slot="gpu",
                        recipe={"spec_type": "draft-mtp", "spec_draft_name": "sidecar"})
    sidecar = ModelConfig(name="sidecar", path=str(draft), port=18081, gpu_pci_slot="gpu")
    cfg = Config(models=[named, sidecar])
    assert router_mod._mtp_draft_kv_mb(direct, 32768) == 128 + 300
    assert router_mod._mtp_draft_kv_mb(cfg.with_spec_draft(named), 32768) == 128 + 300
    # A missing named draft turns speculation off, as launch does.
    cfg.models.remove(sidecar)
    assert router_mod._mtp_draft_kv_mb(cfg.with_spec_draft(named), 32768) == 0
    assert named.recipe == {"spec_type": "draft-mtp", "spec_draft_name": "sidecar"}


def test_quick_vram_estimate_uses_file_kv_and_fixed_overhead(tmp_path, monkeypatch):
    model_file = tmp_path / "dense.gguf"
    model_file.write_bytes(b"x" * (1_048_576 + 1))
    model = ModelConfig(
        name="dense",
        path=str(model_file),
        port=18080,
        gpu_pci_slot="gpu",
        recipe={"ctx": 8192, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
    )
    monkeypatch.setattr("arc_llama.router.kv_bytes_per_token_f16", lambda _path: 1024)

    # 2 MiB rounded-up weights + 4 MiB q8 KV + compute and platform safety overhead.
    expected = 2 + 4 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    assert estimate_model_vram_quick_mb(model) == expected


@pytest.mark.parametrize("platform,expected", [("win32", 768), ("linux", 256), ("darwin", 256)])
def test_vram_safety_margin_by_platform(monkeypatch, platform, expected):
    monkeypatch.setattr(router_mod.sys, "platform", platform)
    assert router_mod._vram_safety_margin_mb() == expected


def test_quick_vram_estimate_defers_offloaded_models(tmp_path):
    model_file = tmp_path / "moe.gguf"
    model_file.write_bytes(b"GGUF")
    model = ModelConfig(
        name="moe",
        path=str(model_file),
        port=18080,
        gpu_pci_slot="gpu",
        recipe={"n_cpu_moe": 12},
    )

    assert estimate_model_vram_quick_mb(model) is None


@pytest.mark.parametrize("estimator", [estimate_model_vram_quick_mb, router_mod._estimate_model_vram_mb])
def test_vram_estimate_sizes_mixed_kv_and_defaults_v_to_f16(tmp_path, monkeypatch, estimator):
    model_file = tmp_path / "dense.gguf"
    model_file.write_bytes(b"GGUF")
    mib = 1_048_576
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _path: mib)
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda _path: mib)
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _path: mib)
    model = ModelConfig(
        name="dense",
        path=str(model_file),
        port=18080,
        gpu_pci_slot="gpu",
        recipe={"ctx": 64, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
    )
    # f16 KV = 64 MiB, q8_0 = 34 MiB, mixed halves = 49 MiB.
    overhead = 1 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    q8 = estimator(model)
    assert q8 == overhead + 34
    model.recipe["cache_type_v"] = "f16"
    mixed = estimator(model)
    assert mixed == overhead + 49
    model.recipe["cache_type_k"] = "f16"
    f16 = estimator(model)
    assert f16 == overhead + 64
    assert mixed == (q8 + f16) // 2
    model.recipe["cache_type_v"] = "q8_0"
    assert estimator(model) == mixed  # Reversing K/V has the same cost.
    # The launcher passes --cache-type-v f16 when a recipe only sets K.
    model.recipe = {"ctx": 64, "cache_type_k": "q8_0"}
    assert estimator(model) == mixed


def test_min_moe_offload_uses_mixed_kv_cost(tmp_path, monkeypatch):
    from arc_llama.recipes import KVCacheType

    mib = 1_048_576
    monkeypatch.setattr(router_mod, "scan_weight_tensors", lambda _path: (256 * mib, {0: 128 * mib}))
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _path: mib)
    model = ModelConfig(
        name="moe", path=str(tmp_path / "model.gguf"), port=18080, gpu_pci_slot="gpu",
        recipe={"ctx": 64, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
    )
    # Enough room for full weights + all-q8 KV, but mixed K/V needs expert offload.
    budget = 256 + 34 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    assert router_mod.min_moe_offload_layers(model, budget) == 0
    model.recipe["cache_type_v"] = "f16"
    assert router_mod.min_moe_offload_layers(model, budget) == 1
    # Tuner trial types continue to apply to both halves.
    assert router_mod.min_moe_offload_layers(model, budget, kv_type=KVCacheType.Q8_0) == 0
    model.recipe.pop("cache_type_v")  # The launcher's V default is f16.
    assert router_mod.min_moe_offload_layers(model, budget) == 1


def test_exact_vram_trial_kv_overrides_both_halves(tmp_path, monkeypatch):
    from arc_llama.recipes import KVCacheType

    mib = 1_048_576
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda _path: mib)
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _path: mib)
    model = ModelConfig(
        name="dense", path=str(tmp_path / "model.gguf"), port=18080, gpu_pci_slot="gpu",
        recipe={"ctx": 64, "cache_type_k": "q8_0", "cache_type_v": "f16"},
    )
    overhead = 1 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    assert router_mod._estimate_model_vram_mb(model, kv_type=KVCacheType.Q8_0) == overhead + 34
    assert router_mod._estimate_model_vram_mb(model, ctx=128, kv_type=KVCacheType.Q8_0) == overhead + 68


@pytest.mark.parametrize("estimator", [estimate_model_vram_quick_mb, router_mod._estimate_model_vram_mb])
@pytest.mark.parametrize("k,v,flash,extra", [
    ("q8_0", "q8_0", "auto", 512),
    ("f16", "f16", None, 0),
    ("f32", "f32", "on", 0),
    ("q8_0", "q8_0", "off", 0),
    ("f16", "q8_0", "on", 512),
    ("q4_0", None, None, 512),
])
def test_sycl_fa_staging_backend_and_recipe_gates(tmp_path, monkeypatch, estimator, k, v, flash, extra):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda _path: 1_048_576)
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "qwen35moe", "block_count": 40,
        "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
    })
    recipe = {"ctx": 262144, "cache_type_k": k, "flash_attn": flash}
    if v is not None:
        recipe["cache_type_v"] = v
    model = ModelConfig(name="moe", path=str(path), port=18080, gpu_pci_slot="gpu", recipe=recipe)
    sycl = estimator(model, backend="sycl")
    vulkan = estimator(model, backend="vulkan")
    assert sycl == vulkan + extra
    assert estimator(model) == vulkan  # Unknown backend retains the backend-neutral base.
    if estimator is router_mod._estimate_model_vram_mb:
        assert estimator(model, ctx=131072, backend="sycl") == (
            estimator(model, ctx=131072, backend="vulkan") + extra // 2
        )


def test_sycl_fa_staging_unknown_geometry_is_zero(tmp_path, monkeypatch):
    model = ModelConfig(name="m", path=str(tmp_path / "m.gguf"), port=1, gpu_pci_slot="gpu")
    monkeypatch.setattr(router_mod, "max_layer_kv_bytes_f16_per_token", lambda _path: None)
    assert router_mod._sycl_fa_staging_mb(model, {"cache_type_k": "q8_0"}, backend="sycl") == 0


def test_admin_fit_adds_staging_after_backend_neutral_cache(tmp_path, monkeypatch):
    from arc_llama.config import GPUConfig

    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF")
    model = ModelConfig(name="m", path=str(path), port=1, gpu_pci_slot="gpu",
        recipe={"ctx": 262144, "cache_type_k": "q8_0", "n_cpu_moe": 1})
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda *args, **kwargs: 1_048_576)
    monkeypatch.setattr(router_mod, "max_layer_kv_bytes_f16_per_token", lambda _path: 2048)
    gpu = GPUConfig("gpu", 0, "battlemage", vram_mb=8192, backend="vulkan")
    cache = {}
    base = router_mod.model_vram_fit_info(model, gpu, cache)["estimated_mb"]
    gpu.backend = "sycl"
    assert router_mod.model_vram_fit_info(model, gpu, cache)["estimated_mb"] == base + 512


def test_admission_guard_counts_sycl_staging(tmp_path, monkeypatch):
    from conftest import make_config

    cfg = make_config(tmp_path, single_resident=True)
    model, gpu = cfg.models[0], cfg.gpus[0]
    model.recipe.update(ctx=262144, cache_type_k="q8_0", cache_type_v="q8_0")
    gpu.vram_mb = 1500
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", lambda _model: 1024)
    monkeypatch.setattr(router_mod, "max_layer_kv_bytes_f16_per_token", lambda _path: 2048)
    router = Router(cfg)
    gpu.backend = "vulkan"
    router._check_vram_fit(model, gpu)
    gpu.backend = "sycl"
    with pytest.raises(RuntimeError, match="needs ~1536 MiB"):
        router._check_vram_fit(model, gpu)


def test_admission_guard_uses_the_models_own_runtime_backend(tmp_path, monkeypatch):
    """A model on a Vulkan-only runtime gets no SYCL staging on a SYCL GPU."""
    from conftest import make_config

    from arc_llama.arch import Backend

    cfg = make_config(tmp_path, single_resident=True)
    model, gpu = cfg.models[0], cfg.gpus[0]
    model.recipe.update(ctx=262144, cache_type_k="q8_0", cache_type_v="q8_0")
    gpu.vram_mb, gpu.backend = 1500, "sycl"
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", lambda _model: 1024)
    monkeypatch.setattr(router_mod, "max_layer_kv_bytes_f16_per_token", lambda _path: 2048)
    monkeypatch.setattr(router_mod, "estimate_model_vram_quick_mb", lambda *_a, **_k: 1024)
    monkeypatch.setattr(router_mod, "model_backend", lambda *_args: Backend.VULKAN)
    Router(cfg)._check_vram_fit(model, gpu)
    info = router_mod.model_vram_fit_info(model, gpu, {}, cfg)
    monkeypatch.setattr(router_mod, "model_backend", lambda *_args: Backend.SYCL)
    assert router_mod.model_vram_fit_info(model, gpu, {}, cfg)["estimated_mb"] == (
        info["estimated_mb"] + 512
    )


def test_quick_vram_estimate_uses_qwen_hybrid_metadata_over_family(tmp_path, monkeypatch):
    model_file = tmp_path / "qwen35moe.gguf"
    model_file.write_bytes(b"GGUF")
    monkeypatch.setattr(
        "arc_llama.gguf_meta.read_gguf_meta",
        lambda _path: {
            "architecture": "qwen35moe",
            "block_count": 40,
            "attention.head_count_kv": 2,
            "attention.key_length": 256,
            "attention.value_length": 256,
        },
    )
    model = ModelConfig(
        name="qwen35moe",
        path=str(model_file),
        port=18080,
        gpu_pci_slot="gpu",
        kv_class="default",
        recipe={"ctx": 8192, "cache_type_k": "f16"},
    )

    # 1 MiB weights + 160 MiB metadata KV (not the default bucket's 560 MiB).
    assert estimate_model_vram_quick_mb(model) == (
        1 + 160 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    )


def test_quick_vram_estimate_uses_context_sized_gemma_kv(tmp_path, monkeypatch):
    path = tmp_path / "gemma3.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "gemma3", "block_count": 34,
        "attention.head_count_kv": 4,
        "attention.key_length": 256, "attention.value_length": 256,
        "attention.sliding_window": 1024,
    })
    model = ModelConfig(
        name="gemma3", path=str(path), port=18080, gpu_pci_slot="gpu",
        kv_class="gemma_swa", recipe={"ctx": 32768, "cache_type_k": "f16"},
    )
    assert estimate_model_vram_quick_mb(model) == (
        1 + 814 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    )


def test_context_sized_kv_per_token_rounds_up(tmp_path, monkeypatch):
    model = ModelConfig(name="swa", path=str(tmp_path / "model.gguf"), port=18080, gpu_pci_slot="gpu")
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _path: None)
    seen = []

    def at_context(path, ctx, n_ubatch, n_seq):
        seen.append((path, ctx, n_ubatch, n_seq))
        return 32769

    monkeypatch.setattr(router_mod, "kv_bytes_f16_at_ctx", at_context)
    assert router_mod._kv_f16_bytes_per_token_at_ctx(model, 32) == 1025
    assert seen == [(model.path, 32, 512, 1)]


def test_context_sized_kv_passes_recipe_ubatch_and_parallel(tmp_path, monkeypatch):
    model = ModelConfig(
        name="swa", path=str(tmp_path / "model.gguf"), port=18080, gpu_pci_slot="gpu",
        recipe={"ctx": 32768, "ubatch_size": 4096, "parallel": 2},
    )
    monkeypatch.setattr(router_mod, "kv_bytes_per_token_f16", lambda _path: None)
    seen = []

    def at_context(path, ctx, n_ubatch, n_seq):
        seen.append((ctx, n_ubatch, n_seq))
        return ctx

    monkeypatch.setattr(router_mod, "kv_bytes_f16_at_ctx", at_context)
    router_mod._kv_f16_bytes_per_token_at_ctx(model, 32768)
    assert seen == [(32768, 4096, 2)]


async def test_single_resident_policy_stops_other_models_before_starting_target(
    tmp_path, monkeypatch
):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=True)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    rt = Router(cfg)

    await rt.ensure_active("qwen")
    await rt.ensure_active("gemma")

    assert FakeServer.starts == ["qwen", "gemma"]
    assert FakeServer.stops == ["qwen"]


async def test_multi_resident_policy_keeps_models_on_different_gpus_running(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    rt = Router(cfg)

    await rt.ensure_active("qwen")
    await rt.ensure_active("gemma")

    assert FakeServer.starts == ["qwen", "gemma"]
    assert FakeServer.stops == []


async def test_vram_guard_refuses_oversized_model(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", lambda m: 999_999)
    rt = Router(cfg)

    with pytest.raises(RuntimeError, match="needs ~"):
        await rt.ensure_active("qwen")
    assert FakeServer.starts == []


def test_single_resident_vram_guard_ignores_incumbent_that_will_be_evicted(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=True)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)

    # Each model fits alone, but the pair does not. A single-resident swap
    # must admit the target because the incumbent is stopped first.
    sizes = {"qwen": 14_000, "gemma": 14_000}
    monkeypatch.setattr(router_mod, "_estimate_model_vram_mb", lambda model: sizes[model.name])
    rt = Router(cfg)

    cfg.models[1].gpu_pci_slot = cfg.models[0].gpu_pci_slot
    incumbent = rt._servers["qwen"]
    incumbent.running = True
    rt._check_vram_fit(cfg.models[1], cfg.gpus[0])


async def test_preflight_failure_does_not_evict_healthy_resident(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=True)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    rt = Router(cfg)
    await rt.ensure_active("qwen")

    def reject_gemma(model, _gpu, _plan, _managed_pids=None):
        if model.name == "gemma":
            raise StartupFailureError(
                "model_missing", "Model file not found.", "Update the model path."
            )

    monkeypatch.setattr(router_mod, "preflight_launch", reject_gemma)
    with pytest.raises(StartupFailureError):
        await rt.ensure_active("gemma")

    assert rt._servers["qwen"].is_running
    assert FakeServer.stops == []


async def test_metrics_increment_on_load_and_stop(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    rt = Router(cfg)

    await rt.ensure_active("qwen")
    assert rt.metrics["loads"] == 1
    assert rt.metrics["load_errors"] == 0

    await rt.stop_one("qwen")
    assert rt.metrics["stops"] == 1


# ---------------------------------------------------------------------------
# Round 4: fast-path readiness race. A request arriving while llama-server is
# still loading must wait for readiness (bounded by the wait_ready budget) and
# then be served — never forwarded into a port that is not listening yet.
# ---------------------------------------------------------------------------


class SlowReadyServer(FakeServer):
    """Process reports is_running immediately but becomes ready only after a
    delay — mirrors a real cold start, where llama-server takes 20-30s to bind
    its port and pass /health."""

    def __init__(self, plan, name):
        self.plan = plan
        self.name = name
        self.running = False
        self.ready = False
        self.start_count = 0

    @property
    def is_running(self):
        return self.running

    def start(self, log_dir=None):
        self.running = True
        self.ready = False
        self.start_count += 1

    async def wait_ready(self, timeout=None):
        await asyncio.sleep(0.2)
        self.ready = True
        return True

    def tail_log(self, lines=50):
        return ""

    def stop(self):
        self.running = False
        self.ready = False


class NeverReadyServer(FakeServer):
    """Starts, but the health check never passes (e.g. bad recipe flags)."""

    def __init__(self, plan, name):
        self.plan = plan
        self.name = name
        self.running = False
        self.ready = False
        self.start_count = 0

    @property
    def is_running(self):
        return self.running

    def start(self, log_dir=None):
        self.running = True
        self.ready = False
        self.start_count += 1

    async def wait_ready(self, timeout=None):
        await asyncio.sleep(0.05)
        return False

    def tail_log(self, lines=50):
        return "boom: failed to bind port"

    def stop(self):
        self.running = False
        self.ready = False


async def test_request_during_cold_start_waits_for_readiness(tmp_path, monkeypatch):
    """Regression test for the exact observed 500: the subprocess is alive but
    not yet listening, so the request must not complete until readiness."""
    from conftest import make_config

    import arc_llama.router as router_mod

    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", SlowReadyServer)
    rt = Router(cfg)

    starter = asyncio.create_task(rt.ensure_active("qwen"))
    await asyncio.sleep(0.05)  # starter is now inside wait_ready
    srv = rt._servers["qwen"]
    assert srv.is_running and not srv.ready

    waiter = asyncio.create_task(rt.ensure_active("qwen"))
    await asyncio.sleep(0.05)
    # The old fast path returned here on is_running alone; the caller would
    # then forward into a closed port and 500.
    assert not waiter.done()

    _, waited_srv = await waiter
    assert waited_srv.ready
    await starter


async def test_concurrent_cold_start_requests_share_one_process_start(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", SlowReadyServer)
    rt = Router(cfg)

    starter = asyncio.create_task(rt.ensure_active("qwen"))
    await asyncio.sleep(0.05)  # load in progress
    results = await asyncio.gather(
        rt.ensure_active("qwen"),
        rt.ensure_active("qwen"),
        starter,
    )

    srv = rt._servers["qwen"]
    assert srv.start_count == 1
    assert all(s.ready for _, s in results)


async def test_failed_load_raises_with_log_tail_and_waiter_fails_fast(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod

    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", NeverReadyServer)
    rt = Router(cfg)

    starter = asyncio.create_task(rt.ensure_active("qwen"))
    await asyncio.sleep(0.02)  # starter is inside wait_ready

    # A waiter arriving mid-load must get the same RuntimeError (which
    # _proxy_post turns into a 503), promptly — not hang for a fresh budget.
    t0 = time.monotonic()
    with pytest.raises(StartupFailureError, match="timed out after 300 s while loading"):
        await rt.ensure_active("qwen")
    assert time.monotonic() - t0 < 5

    # The starter's structured error retains the log tail without placing it
    # in the concise public message, and waiters receive the same failure.
    with pytest.raises(StartupFailureError) as caught:
        await starter
    assert "failed to bind port" in caught.value.details["log_tail"]
    assert rt.metrics["load_errors"] >= 1


async def test_failed_load_includes_sycl_runtime_guidance(tmp_path, monkeypatch):
    from conftest import make_config

    import arc_llama.router as router_mod
    from arc_llama.platform_checks import sycl_runtime_error_hint

    error = "symbol lookup error: libsycl.so: undefined symbol: defaultAsyncHandler"
    monkeypatch.setattr(NeverReadyServer, "tail_log", lambda self, lines=50: error)
    monkeypatch.setattr(router_mod, "LlamaServer", NeverReadyServer)
    rt = Router(make_config(tmp_path, single_resident=False))
    with pytest.raises(StartupFailureError) as caught:
        await rt.ensure_active("qwen")
    assert caught.value.action == sycl_runtime_error_hint(error)


async def test_failed_load_without_waiter_does_not_leak_future_exception(tmp_path, monkeypatch):
    """A lone failed starter must not trigger asyncio's unhandled-future warning."""
    from conftest import make_config

    import arc_llama.router as router_mod

    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", NeverReadyServer)
    rt = Router(cfg)
    loop = asyncio.get_running_loop()
    contexts = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: contexts.append(context))
    try:
        with pytest.raises(StartupFailureError, match="timed out after 300 s while loading"):
            await rt.ensure_active("qwen")
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous_handler)

    assert not [
        context
        for context in contexts
        if context.get("message") == "Future exception was never retrieved"
    ]


async def test_warm_request_does_not_block_on_router_lock(tmp_path, monkeypatch):
    """The fast path exists so warm requests never contend on the swap lock.
    Hold the lock and assert a request to a ready model still completes."""
    from conftest import make_config

    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    rt = Router(cfg)

    await rt.ensure_active("qwen")  # warm: running and ready

    await rt._lock.acquire()
    try:
        _, srv = await asyncio.wait_for(rt.ensure_active("qwen"), timeout=1.0)
    finally:
        rt._lock.release()
    assert srv.ready


# ---------------------------------------------------------------------------
# Round 5 phase 1: the VRAM guard must account for --n-cpu-moe expert offload.
# ---------------------------------------------------------------------------


def _fake_scan(total_gib: float, per_layer_mib: int, n_layers: int):
    return (
        int(total_gib * 1024**3),
        {i: per_layer_mib * 1024**2 for i in range(n_layers)},
    )


def _moe_config(tmp_path, *, n_cpu_moe, ctx=8192, kv="q8_0"):
    from conftest import make_config

    cfg = make_config(tmp_path, single_resident=False)
    qwen = cfg.find_model("qwen")
    qwen.recipe = {"ctx": ctx, "cache_type_k": kv, "cache_type_v": kv}
    if n_cpu_moe is not None:
        qwen.recipe["n_cpu_moe"] = n_cpu_moe
    return cfg


async def test_vram_guard_admits_model_that_fits_only_with_offload(tmp_path, monkeypatch):
    """30 GiB model on a 24 GiB card with 4 layers of experts offloaded:
    full weights would be refused, the offloaded footprint fits."""
    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = _moe_config(tmp_path, n_cpu_moe=4)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    # 30 GiB total, 8 MoE layers of 2 GiB expert tensors each.
    scan = _fake_scan(30, 2048, 8)
    monkeypatch.setattr("arc_llama.gguf_meta.scan_weight_tensors", lambda _p: scan)
    rt = Router(cfg)

    model, srv = await rt.ensure_active("qwen")
    assert model.name == "qwen"
    assert FakeServer.starts == ["qwen"]


async def test_vram_guard_refuses_when_even_max_offload_does_not_fit(tmp_path, monkeypatch):
    """50 GiB model: even with every MoE layer's experts on the host the
    remainder does not fit, so the guard must still refuse."""
    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = _moe_config(tmp_path, n_cpu_moe=8)  # all 8 layers offloaded
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    scan = _fake_scan(50, 2048, 8)
    monkeypatch.setattr("arc_llama.gguf_meta.scan_weight_tensors", lambda _p: scan)
    rt = Router(cfg)

    with pytest.raises(RuntimeError, match="needs ~"):
        await rt.ensure_active("qwen")
    assert FakeServer.starts == []


async def test_vram_guard_skips_when_offload_bytes_unknown(tmp_path, monkeypatch):
    """Offload is set but the expert tensor bytes cannot be determined. The
    guard must skip (permit), not fall back to counting full weights — the
    fallback would refuse exactly the models offload exists to rescue."""
    import arc_llama.router as router_mod

    FakeServer.starts = []
    FakeServer.stops = []
    cfg = _moe_config(tmp_path, n_cpu_moe=4)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    # Unreadable GGUF: the scan yields nothing. A file-size fallback would
    # see 26 GiB > 24 GiB and refuse — the bug this fixes.
    monkeypatch.setattr("arc_llama.gguf_meta.scan_weight_tensors", lambda _p: None)
    model_path = tmp_path / "models" / "Qwen3-7B-Q4_K_M.gguf"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    sparse_file(model_path, 26 * 1024**3)
    rt = Router(cfg)

    model, srv = await rt.ensure_active("qwen")
    assert model.name == "qwen"
    assert FakeServer.starts == ["qwen"]


async def test_non_moe_model_footprint_byte_for_byte_unchanged(tmp_path, monkeypatch):
    """Dense models — with or without an (inert) n_cpu_moe in the recipe —
    keep the exact pre-offload accounting."""
    from arc_llama.recipes import KVCacheType, estimate_kv_bytes
    from arc_llama.router import (
        _VRAM_COMPUTE_BUFFER_MB,
        _VRAM_SAFETY_MARGIN_MB,
        _estimate_model_vram_mb,
    )

    dense = _moe_config(tmp_path, n_cpu_moe=None).find_model("qwen")
    flagged = _moe_config(tmp_path, n_cpu_moe=4).find_model("qwen")
    # Dense tensor table: no routed-expert tensors at all.
    monkeypatch.setattr(
        "arc_llama.gguf_meta.scan_weight_tensors",
        lambda _p: (8 * 1024**3, {}),
    )
    expected = (
        8 * 1024
        + estimate_kv_bytes(8192, KVCacheType.Q8_0, dense.kv_class) // (1_048_576)
        + _VRAM_COMPUTE_BUFFER_MB
        + _VRAM_SAFETY_MARGIN_MB
    )
    assert _estimate_model_vram_mb(dense) == expected
    assert _estimate_model_vram_mb(dense, n_cpu_moe=0) == expected
    assert _estimate_model_vram_mb(flagged) == expected
    assert _estimate_model_vram_mb(flagged, n_cpu_moe=4) == expected


def test_min_moe_offload_layers_against_ctx_and_kv(tmp_path, monkeypatch):
    """Minimum feasible N from the estimator, per (ctx, KV type): q8_0 KV is
    half the bytes of f16, so the minimum must move with the KV choice."""
    from arc_llama.recipes import KVCacheType
    from arc_llama.router import min_moe_offload_layers

    model = _moe_config(tmp_path, n_cpu_moe=None).find_model("qwen")
    # 28 GiB total, 16 MoE layers of 1 GiB expert tensors each.
    scan = _fake_scan(28, 1024, 16)
    monkeypatch.setattr("arc_llama.gguf_meta.scan_weight_tensors", lambda _p: scan)
    monkeypatch.setattr("arc_llama.router.scan_weight_tensors", lambda _p: scan)

    vram = 25000 + router_mod._VRAM_SAFETY_MARGIN_MB - 256
    assert min_moe_offload_layers(model, vram, ctx=8192, kv_type=KVCacheType.F16) == 6
    assert min_moe_offload_layers(model, vram, ctx=8192, kv_type=KVCacheType.Q8_0) == 5
    # Larger context consumes more KV: the minimum must move with ctx too.
    assert min_moe_offload_layers(model, vram, ctx=8192, kv_type=KVCacheType.Q8_0) < (
        min_moe_offload_layers(model, vram, ctx=65536, kv_type=KVCacheType.Q8_0)
    )


def test_min_moe_offload_layers_zero_and_unknown(tmp_path, monkeypatch):
    from arc_llama.recipes import KVCacheType
    from arc_llama.router import min_moe_offload_layers

    model = _moe_config(tmp_path, n_cpu_moe=None).find_model("qwen")
    # Small model: fits with no offload at all.
    scan = _fake_scan(4, 512, 4)
    monkeypatch.setattr("arc_llama.router.scan_weight_tensors", lambda _p: scan)
    assert min_moe_offload_layers(model, 24576, ctx=8192, kv_type=KVCacheType.Q8_0) == 0
    # Unknown expert bytes or unknown VRAM budget: no offload math possible.
    monkeypatch.setattr("arc_llama.router.scan_weight_tensors", lambda _p: None)
    assert min_moe_offload_layers(model, 24576) is None
    assert min_moe_offload_layers(model, None) is None


def test_min_moe_offload_layers_counts_sycl_staging(tmp_path, monkeypatch):
    """The add-time offload suggestion includes the SYCL flash-attention staging
    buffer, so it agrees with the load-time guard on quantized KV."""
    from arc_llama.models import _suggest_moe_offload
    from arc_llama.recipes import KVCacheType
    from arc_llama.router import min_moe_offload_layers

    model = _moe_config(tmp_path, n_cpu_moe=None).find_model("qwen")
    scan = _fake_scan(28, 1024, 16)
    monkeypatch.setattr("arc_llama.router.scan_weight_tensors", lambda _p: scan)
    # 8192 tokens x 128 KiB per token = 1 GiB of staging, one more expert layer.
    monkeypatch.setattr(router_mod, "max_layer_kv_bytes_f16_per_token", lambda _p: 128 * 1024)
    vram = 25000 + router_mod._VRAM_SAFETY_MARGIN_MB - 256
    q8 = KVCacheType.Q8_0
    assert min_moe_offload_layers(model, vram, ctx=8192, kv_type=q8, backend="vulkan") == 5
    assert min_moe_offload_layers(model, vram, ctx=8192, kv_type=q8, backend="sycl") == 6
    suggest = {"vram_mb": vram, "recipe_dict": model.recipe, "kv_class": model.kv_class}
    assert _suggest_moe_offload(Path(model.path), **suggest, backend="vulkan") == 5
    assert _suggest_moe_offload(Path(model.path), **suggest, backend="sycl") == 6


def test_model_size_fixture_is_sparse_on_both_platforms(tmp_path):
    import os
    import stat

    path = tmp_path / "synthetic-model.gguf"
    size = 26 * 1024**3
    sparse_file(path, size)
    info = path.stat()
    assert info.st_size == size
    with path.open("rb") as stream:
        stream.seek(size - 1)
        assert stream.read(1) == b"\0"
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        assert info.st_file_attributes & stat.FILE_ATTRIBUTE_SPARSE_FILE
        allocated = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
        allocated.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
        allocated.restype = wintypes.DWORD
        high = wintypes.DWORD()
        ctypes.set_last_error(0)
        low = allocated(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        assert (high.value << 32) | low < 1024**2
    else:
        assert info.st_blocks * 512 < 1024**2


@pytest.mark.parametrize("parallel, state_mb", [(1, 62), (2, 125)])
def test_quick_vram_estimate_adds_recurrent_state(tmp_path, monkeypatch, parallel, state_mb):
    path = tmp_path / "qwen35moe-state.gguf"
    path.write_bytes(b"GGUF")
    meta = {
        "architecture": "qwen35moe", "block_count": 40,
        "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
        "ssm.state_size": 128, "ssm.group_count": 16,
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: meta)
    model = ModelConfig(
        name="qwen35moe", path=str(path), port=18080, gpu_pci_slot="gpu",
        recipe={"ctx": 8192, "cache_type_k": "f16", "parallel": parallel},
    )
    with_state = estimate_model_vram_quick_mb(model)
    del meta["ssm.conv_kernel"]
    without_state = estimate_model_vram_quick_mb(model)
    assert with_state == without_state + state_mb


@pytest.mark.parametrize("parallel", ["", None, 0])
def test_recurrent_state_empty_parallel_uses_one_sequence(tmp_path, monkeypatch, parallel):
    path = tmp_path / "qwen35-state.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "qwen35", "block_count": 64,
        "ssm.conv_kernel": 4, "ssm.inner_size": 6144,
        "ssm.state_size": 128, "ssm.group_count": 16,
    })
    model = ModelConfig(
        name="qwen35", path=str(path), port=18080, gpu_pci_slot="gpu",
        recipe={"parallel": 1},
    )
    one_sequence_mb = estimate_model_vram_quick_mb(model)
    assert router_mod._recurrent_state_mb(model) == 149

    model.recipe["parallel"] = parallel
    assert estimate_model_vram_quick_mb(model) == one_sequence_mb


@pytest.mark.parametrize("spec_type, n_max, parallel, state_mb", [
    ("draft-mtp,ngram-mod", 3, 1, 598),  # 27B prod args: 1 cell + 3 rollback rows
    ("draft-mtp", None, 1, 598),  # llama.cpp default spec-draft-n-max is 3
    ("draft-mtp", 1, 1, 299),
    ("draft-mtp,ngram-mod", 3, 2, 1197),
    ("ngram-mod", 3, 1, 149),  # ngram-only keeps no rollback rows
    (None, 3, 1, 149),
])
def test_recurrent_state_counts_spec_rollback_rows(
    tmp_path, monkeypatch, spec_type, n_max, parallel, state_mb
):
    path = tmp_path / "qwen35-spec.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "qwen35", "block_count": 64,
        "ssm.conv_kernel": 4, "ssm.inner_size": 6144,
        "ssm.state_size": 128, "ssm.group_count": 16,
    })
    model = ModelConfig(
        name="qwen35", path=str(path), port=18080, gpu_pci_slot="gpu",
        recipe={"parallel": parallel, "spec_type": spec_type, "spec_draft_n_max": n_max},
    )
    assert router_mod._recurrent_state_mb(model) == state_mb


def test_qwen4exp_prod_config_fits_b60(tmp_path, monkeypatch):
    # Qwen4 35B-A3B UD-IQ4_XS, 131k q8_0 KV, FA, MTP on a 24 GiB B60. llama.cpp
    # logged weights 19221 MiB, KV 1360 + indexer 340 on 10 attention layers and
    # MTP 256 + 64; the xe driver measured a 23144 MiB peak at a 31K-token prompt.
    path = tmp_path / "qwen4exp.gguf"
    path.write_bytes(b"GGUF")
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
        "architecture": "qwen4exp", "block_count": 41, "nextn_predict_layers": 1,
        "attention.head_count_kv": 2, "attention.key_length": 256, "attention.value_length": 256,
        "attention.recurrent_layers": [(i + 1) % 4 != 0 for i in range(40)] + [False],
        "full_attention_interval": 4, "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
        "ssm.state_size": 128, "ssm.group_count": 16, "attention.indexer.head_count": 4,
    })
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda *_a, **_k: 19221 * 1024**2)
    monkeypatch.setattr(router_mod, "_VRAM_SAFETY_MARGIN_MB", 256)
    recipe = {"ctx": 131072, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "flash_attn": "on",
              "spec_type": "draft-mtp", "spec_draft_n_max": 3}
    model = ModelConfig(name="qwen4", path=str(path), port=18080, gpu_pci_slot="gpu", recipe=recipe)
    assert router_mod._model_kv_mb(model, 131072) == 1360 + 340
    assert router_mod._mtp_draft_kv_mb(model, 131072) == 256 + 64
    total = router_mod._estimate_model_vram_mb(model) + router_mod._sycl_fa_staging_mb(
        model, recipe, backend="sycl"
    )
    assert total <= 24576
    assert abs(total - 23144) / 23144 < 0.03


async def test_load_uses_configured_load_budget(tmp_path, monkeypatch):
    """USB drives need more than 300 s; server.model_load_seconds reaches wait_ready."""
    from helpers import fake_router

    rt = fake_router(tmp_path, monkeypatch)
    rt.cfg.server.model_load_seconds = 900.0
    _model, srv = await rt.ensure_active("qwen")
    assert srv.load_budget == 900.0


async def test_timed_out_load_says_it_was_still_reading_the_model(tmp_path, monkeypatch):
    """A 504 used to say only "open the log"; it now names the step and the budget."""
    from conftest import make_config

    reading = "load_tensors: loading model tensors, this can take a while... (mmap = false)\n...."
    monkeypatch.setattr(NeverReadyServer, "run_log", lambda self: reading, raising=False)
    monkeypatch.setattr(router_mod, "LlamaServer", NeverReadyServer)
    rt = Router(make_config(tmp_path, single_resident=False))
    with pytest.raises(StartupFailureError) as caught:
        await rt.ensure_active("qwen")
    assert caught.value.http_status == 504
    assert "after 300 s" in caught.value.message
    assert "still reading the model file" in caught.value.action
    assert "server.model_load_seconds" in caught.value.action


class LoadsUntilStoppedServer(FakeServer):
    """A load that never finishes on its own, like a 20 GB model on a slow drive."""

    async def wait_ready(self, timeout=None):
        while self.running:
            await asyncio.sleep(0.01)
        return False

    def tail_log(self, lines=50):
        return ""


@pytest.mark.parametrize("how", ["stop_one", "stop_all", "shutdown"])
async def test_stop_ends_a_model_that_is_still_loading(tmp_path, monkeypatch, how):
    """Stop used to wait behind the load's lock for the whole load budget."""
    from conftest import make_config

    monkeypatch.setattr(router_mod, "LlamaServer", LoadsUntilStoppedServer)
    rt = Router(make_config(tmp_path, single_resident=False))
    starter = asyncio.create_task(rt.ensure_active("qwen"))
    await asyncio.sleep(0.05)
    assert rt._servers["qwen"].is_running and "qwen" in rt._loading_futures

    if how == "stop_one":
        assert await asyncio.wait_for(rt.stop_one("qwen"), timeout=2) is True
    elif how == "stop_all":
        assert await asyncio.wait_for(rt.stop_all(), timeout=2) == 1
    else:
        await asyncio.wait_for(rt.shutdown(), timeout=2)

    with pytest.raises(StartupFailureError, match="was stopped") as caught:
        await starter
    assert caught.value.category == "load_stopped"
    assert not rt._servers["qwen"].is_running
    assert not rt._loading_futures and not rt._load_stopped


def test_estimate_model_vram_mb_override_tensor_fallback_counts_all_shards(tmp_path, monkeypatch):
    shard1 = tmp_path / "demo-00001-of-00002.gguf"
    shard2 = tmp_path / "demo-00002-of-00002.gguf"
    shard1.write_bytes(b"a" * (10 * 1024 * 1024))
    shard2.write_bytes(b"b" * (20 * 1024 * 1024))
    model = ModelConfig(
        name="split-ot",
        path=str(shard1),
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"ctx": 128, "override_tensor": "exps=CPU"},
    )
    monkeypatch.setattr(router_mod, "weight_tensor_table", lambda _p: {})
    monkeypatch.setattr(router_mod, "estimate_weight_vram_bytes", lambda _p: None)
    monkeypatch.setattr(router_mod, "override_tensor_saved_bytes", lambda _t, _o: 0)
    monkeypatch.setattr(router_mod, "_model_kv_mb", lambda *_a, **_kw: 0)
    monkeypatch.setattr(router_mod, "_recurrent_state_mb", lambda _m: 0)
    monkeypatch.setattr(router_mod, "_mtp_draft_kv_mb", lambda *_a, **_kw: 0)
    monkeypatch.setattr(router_mod, "_sycl_fa_staging_mb", lambda *_a, **_kw: 0)
    expected = 30 + router_mod._VRAM_COMPUTE_BUFFER_MB + router_mod._VRAM_SAFETY_MARGIN_MB
    assert router_mod._estimate_model_vram_mb(model) == expected
