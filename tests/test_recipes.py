"""Tests for arc_llama.recipes — VRAM math, recipe generation, KV sizing."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from arc_llama.arch import Arch
from arc_llama.recipes import (
    DEFAULT_CTX_CAP,
    KVCacheType,
    LaunchRecipe,
    default_recipe,
    estimate_kv_bytes,
    suggest_ctx,
)


@pytest.mark.parametrize("budget", [None, -1, 0, 256, 131072])
def test_reasoning_budget_argv_and_dict_round_trip(budget):
    from arc_llama.config import ModelConfig
    from arc_llama.recipes import recipe_to_dict

    recipe = LaunchRecipe(reasoning_budget=budget)
    data = recipe_to_dict(recipe)
    restored = ModelConfig("m", "/m.gguf", 18080, "gpu", recipe=data).launch_recipe()
    assert restored.reasoning_budget == budget
    argv = restored.to_argv()
    if budget is None:
        assert "reasoning_budget" not in data and "--reasoning-budget" not in argv
    else:
        assert data["reasoning_budget"] == budget
        assert argv[argv.index("--reasoning-budget") + 1] == str(budget)


class TestEstimateKvBytes:
    @pytest.mark.parametrize(
        ("kv_type", "scale"),
        [
            (KVCacheType.F32, 2.0),
            (KVCacheType.F16, 1.0),
            (KVCacheType.Q8_0, 0.53125),
            (KVCacheType.Q5_1, 0.375),
            (KVCacheType.Q5_0, 0.34375),
            (KVCacheType.Q4_1, 0.3125),
            (KVCacheType.Q4_0, 0.28125),
        ],
    )
    def test_block_storage_scale(self, kv_type, scale):
        assert estimate_kv_bytes(32768, kv_type, f16_bytes_per_token=1024) == (
            32768 * 1024 * scale
        )

    def test_default_f16(self):
        # 70 KiB/token at f16 for default class
        assert estimate_kv_bytes(1024, KVCacheType.F16, "default") == 1024 * 70 * 1024

    def test_moe_a3b_q8(self):
        # Each q8_0 block uses 34 bytes for the 32 values that take 64 bytes at f16.
        assert estimate_kv_bytes(4096, KVCacheType.Q8_0, "moe_a3b") == 4096 * 20 * 1024 * 34 // 64

    def test_gemma_swa_f16(self):
        assert estimate_kv_bytes(8192, KVCacheType.F16, "gemma_swa") == 8192 * 16 * 1024

    def test_unknown_class_fallback(self):
        # Unknown kv_class falls back to default f16 per-token
        assert estimate_kv_bytes(1000, KVCacheType.F16, "no_such_class") == 1000 * 70 * 1024

    def test_metadata_estimate_overrides_family_bucket(self):
        assert (
            estimate_kv_bytes(1000, KVCacheType.F16, "default", f16_bytes_per_token=16 * 1024)
            == 1000 * 16 * 1024
        )

    def test_invalid_metadata_estimate_falls_back(self):
        assert (
            estimate_kv_bytes(1000, KVCacheType.F16, "default", f16_bytes_per_token=0)
            == 1000 * 70 * 1024
        )


class TestSuggestCtx:
    @pytest.mark.parametrize(
        ("kv_type", "expected"),
        [(KVCacheType.Q4_0, 57344), (KVCacheType.Q5_0, 45056)],
    )
    def test_quantized_block_sizes_use_remaining_vram(self, kv_type, expected):
        ctx = suggest_ctx(
            vram_mb=8192,
            model_file_mb=6144,
            kv_type=kv_type,
            f16_bytes_per_token=64 * 1024,
            safety_margin_mb=256,
        )
        assert ctx == expected
        assert estimate_kv_bytes(ctx, kv_type, f16_bytes_per_token=64 * 1024) <= 1024**3
        assert estimate_kv_bytes(ctx + 4096, kv_type, f16_bytes_per_token=64 * 1024) > 1024**3

    def test_q8_context_accounts_for_block_scale_bytes(self):
        f16_per_token = 64 * 1024
        ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.Q8_0,
            safety_margin_mb=256,
            f16_bytes_per_token=f16_per_token,
        )
        # After the default compute/safety reserves, KV has exactly 1 GiB.
        assert ctx == 28672
        assert estimate_kv_bytes(
            ctx, KVCacheType.Q8_0, f16_bytes_per_token=f16_per_token,
        ) == ctx * f16_per_token * 34 // 64
        assert estimate_kv_bytes(
            ctx + 4096, KVCacheType.Q8_0, f16_bytes_per_token=f16_per_token,
        ) > 1024**3

    def test_basic_fit(self):
        # 24 GB VRAM, 4 GB model, q8_0 KV
        ctx = suggest_ctx(
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            kv_type=KVCacheType.Q8_0,
        )
        assert ctx >= 4096
        assert ctx <= DEFAULT_CTX_CAP
        assert ctx % 4096 == 0

    def test_oom_returns_minimum(self):
        # Model bigger than VRAM
        ctx = suggest_ctx(
            vram_mb=1024,
            model_file_mb=2048,
            kv_type=KVCacheType.F16,
        )
        assert ctx == 4096

    def test_ctx_cap_clamps(self):
        # Ridiculous VRAM should still be capped
        ctx = suggest_ctx(
            vram_mb=1024 * 1024,  # 1 TB
            model_file_mb=1,
            kv_type=KVCacheType.Q8_0,
            ctx_cap=131072,
        )
        assert ctx == 131072

    def test_f32_doubles_bytes(self):
        # Tight VRAM so the difference is visible below the cap
        f16_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
            safety_margin_mb=256,
        )
        f32_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F32,
            ctx_cap=1_000_000,
            safety_margin_mb=256,
        )
        assert f32_ctx < f16_ctx

    def test_q4_saves_more_than_q8(self):
        # Tight VRAM so the difference is visible
        q8_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.Q8_0,
            ctx_cap=1_000_000,
        )
        q4_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.Q4_0,
            ctx_cap=1_000_000,
        )
        assert q4_ctx > q8_ctx

    def test_trained_context_clamps_when_smaller(self):
        # VRAM would allow a huge ctx, but the model was trained shorter.
        ctx = suggest_ctx(
            vram_mb=1024 * 1024,
            model_file_mb=1,
            kv_type=KVCacheType.Q8_0,
            ctx_cap=1_000_000,
            trained_ctx=32768,
        )
        assert ctx == 32768

    @pytest.mark.parametrize(
        "rope_scale,ctx_cap,expected",
        [(None, 1048576, 262144), (2.0, 1048576, 524288), (2.0, 393216, 393216)],
    )
    def test_yarn_extends_trained_context_ceiling(self, rope_scale, ctx_cap, expected):
        assert suggest_ctx(
            vram_mb=1024 * 1024,
            model_file_mb=1,
            kv_type=KVCacheType.Q8_0,
            trained_ctx=262144,
            ctx_cap=ctx_cap,
            rope_scale=rope_scale,
        ) == expected

    def test_trained_context_ignored_when_larger(self):
        ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
            trained_ctx=128_000,
        )
        assert ctx < 128_000
        assert ctx % 4096 == 0

    def test_none_trained_context_preserves_existing_behavior(self):
        ctx_without = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
        )
        ctx_with_none = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
            trained_ctx=None,
        )
        assert ctx_without == ctx_with_none

    def test_trained_context_below_floor_returns_floor(self):
        # Tight VRAM already gives 4096; a smaller trained_ctx must not drop us below floor.
        ctx = suggest_ctx(
            vram_mb=1024,
            model_file_mb=2048,
            kv_type=KVCacheType.F16,
            trained_ctx=2048,
        )
        assert ctx == 4096

    def test_parallel_scales_kv_estimate(self):
        # Doubling parallel should halve the suggested context (modulo rounding).
        # VRAM is kept small deliberately: on a 24 GB card both results clamp to
        # ctx_cap and the scaling is invisible.
        ctx1 = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=4 * 1024,
            kv_type=KVCacheType.Q8_0,
            parallel=1,
        )
        ctx2 = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=4 * 1024,
            kv_type=KVCacheType.Q8_0,
            parallel=2,
        )
        assert ctx1 < DEFAULT_CTX_CAP, "cap must not bind, or this proves nothing"
        assert ctx2 <= ctx1 // 2 + 4096
        assert ctx2 >= ctx1 // 2 - 4096

    def test_parallel_does_not_raise_ctx_above_cap(self):
        """A roomy card still clamps to ctx_cap regardless of parallel."""
        assert (
            suggest_ctx(
                vram_mb=24 * 1024,
                model_file_mb=4 * 1024,
                kv_type=KVCacheType.Q8_0,
                parallel=1,
            )
            == DEFAULT_CTX_CAP
        )

    def test_non_positive_parallel_treated_as_one(self):
        base = suggest_ctx(
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            kv_type=KVCacheType.Q8_0,
            parallel=1,
        )
        assert (
            suggest_ctx(
                vram_mb=24 * 1024,
                model_file_mb=4 * 1024,
                kv_type=KVCacheType.Q8_0,
                parallel=0,
            )
            == base
        )
        assert (
            suggest_ctx(
                vram_mb=24 * 1024,
                model_file_mb=4 * 1024,
                kv_type=KVCacheType.Q8_0,
                parallel=-3,
            )
            == base
        )

    def test_metadata_geometry_allows_larger_safe_context(self):
        family_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
        )
        metadata_ctx = suggest_ctx(
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_type=KVCacheType.F16,
            ctx_cap=1_000_000,
            f16_bytes_per_token=16 * 1024,
        )
        assert metadata_ctx > family_ctx


class TestDefaultRecipe:
    def test_battlemage_prefers_q8(self):
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.cache_type_k == KVCacheType.Q8_0
        assert r.cache_type_v == KVCacheType.Q8_0
        assert r.n_gpu_layers == 999

    def test_unknown_arch_is_conservative(self):
        r = default_recipe(
            Arch.UNKNOWN,
            vram_mb=8 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ctx >= 4096
        assert r.cache_type_k == KVCacheType.Q8_0

    def test_trained_context_clamps_recipe_ctx(self):
        # 24 GB would normally suggest the default cap; trained_ctx wins.
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            trained_ctx=32768,
        )
        assert r.ctx == 32768

    def test_env_max_ctx_caps_recipe_ctx(self, monkeypatch):
        # ARC_LLAMA_MAX_CTX should clamp the auto-suggested context length.
        monkeypatch.setenv("ARC_LLAMA_MAX_CTX", "8192")
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ctx == 8192

    def test_env_max_ctx_ignores_invalid_value(self, monkeypatch):
        monkeypatch.setenv("ARC_LLAMA_MAX_CTX", "not-a-number")
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ctx > 8192

    def test_env_max_ctx_below_floor_clamps_to_floor(self, monkeypatch):
        monkeypatch.setenv("ARC_LLAMA_MAX_CTX", "1000")
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ctx == 4096

    def test_no_prefer_q8_gives_f16(self):
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            prefer_q8_kv=False,
        )
        assert r.cache_type_k == KVCacheType.F16
        assert r.cache_type_v == KVCacheType.F16

    def test_moe_class_increases_ctx(self):
        # MoE has smaller per-token KV, so same VRAM → larger ctx
        dense = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_class="default",
            prefer_q8_kv=False,
        )
        moe = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=8 * 1024,
            model_file_mb=6 * 1024,
            kv_class="moe_a3b",
            prefer_q8_kv=False,
        )
        assert moe.ctx > dense.ctx

    def test_sycl_q8_does_not_force_flash_attn(self):
        from arc_llama.arch import Backend

        # Production SYCL: q8 V without --flash-attn is fine.
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            backend=Backend.SYCL,
        )
        assert r.cache_type_k == KVCacheType.Q8_0
        assert r.cache_type_v == KVCacheType.Q8_0
        assert "--flash-attn" not in r.extra_flags

    def test_vulkan_q8_includes_flash_attn_on(self):
        from arc_llama.arch import Backend

        r = default_recipe(
            Arch.ALCHEMIST,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            backend=Backend.VULKAN,
        )
        assert r.cache_type_k == KVCacheType.Q8_0
        assert r.cache_type_v == KVCacheType.Q8_0
        assert "--flash-attn" in r.extra_flags
        assert "on" in r.extra_flags

    def test_big_card_bumps_ubatch(self):
        # >=16 GB VRAM: default up from llama.cpp's stock 512 for prompt speed.
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ubatch_size == 1024

    def test_small_card_keeps_default_ubatch(self):
        # 8 GB card: leave ubatch unset so a fitting model doesn't OOM on the
        # bigger compute buffer.
        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=8 * 1024,
            model_file_mb=4 * 1024,
        )
        assert r.ubatch_size is None

    def test_default_recipe_passes_parallel_to_suggest_ctx(self, monkeypatch):
        calls = []

        def _recording_suggest_ctx(**kwargs):
            calls.append(kwargs)
            return 8192

        monkeypatch.setattr("arc_llama.recipes.suggest_ctx", _recording_suggest_ctx)

        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
        )
        assert calls[-1]["parallel"] == r.parallel == 1

    def test_default_recipe_honours_parallel_parameter(self, monkeypatch):
        calls = []

        def _recording_suggest_ctx(**kwargs):
            calls.append(kwargs)
            return 8192

        monkeypatch.setattr("arc_llama.recipes.suggest_ctx", _recording_suggest_ctx)

        r = default_recipe(
            Arch.BATTLEMAGE,
            vram_mb=24 * 1024,
            model_file_mb=4 * 1024,
            parallel=4,
        )
        assert calls[-1]["parallel"] == 4
        assert r.parallel == 4

    def test_vulkan_f16_when_profile_disallows_q8(self):
        from arc_llama.arch import ArchProfile, Backend

        profile = ArchProfile(
            arch=Arch.BATTLEMAGE,
            display_name="Test",
            sycl_env={},
            safe_kv_q8=True,
            safe_kv_q8_vulkan=False,
        )
        with patch("arc_llama.recipes.profile_for", return_value=profile):
            r = default_recipe(
                Arch.BATTLEMAGE,
                vram_mb=24 * 1024,
                model_file_mb=4 * 1024,
                backend=Backend.VULKAN,
            )
        assert r.cache_type_k == KVCacheType.F16
        assert r.cache_type_v == KVCacheType.F16
        assert "--flash-attn" not in r.extra_flags


class TestLaunchRecipeArgv:
    def test_yarn_flags_are_opt_in(self):
        flags = ("--rope-scaling", "--rope-scale", "--yarn-orig-ctx")
        assert all(flag not in LaunchRecipe().to_argv() for flag in flags)
        argv = LaunchRecipe(rope_scaling="yarn", rope_scale=2.0, yarn_orig_ctx=262144).to_argv()
        for flag, value in zip(flags, ("yarn", "2.0", "262144"), strict=True):
            assert argv[argv.index(flag) + 1] == value
        assert "--rope-scaling" not in LaunchRecipe(rope_scale=2.0).to_argv()
        assert "--yarn-orig-ctx" not in LaunchRecipe(rope_scale=2.0).to_argv()

    def test_all_fields_present(self):
        r = LaunchRecipe(
            n_gpu_layers=999,
            ctx=32768,
            parallel=2,
            cache_type_k=KVCacheType.Q8_0,
            cache_type_v=KVCacheType.Q5_1,
            threads=8,
            temp=0.7,
            top_p=0.9,
            top_k=40,
            extra_flags=["--reasoning", "off"],
        )
        argv = r.to_argv()
        assert argv == [
            "-ngl",
            "999",
            "-c",
            "32768",
            "--parallel",
            "2",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q5_1",
            "-t",
            "8",
            "--temp",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "40",
            "--reasoning",
            "off",
        ]

    def test_optional_fields_omitted(self):
        r = LaunchRecipe()
        argv = r.to_argv()
        assert "-t" not in argv
        assert "--temp" not in argv
        assert "--top-p" not in argv
        assert "--top-k" not in argv
        assert "--spec-type" not in argv
        assert "-ub" not in argv

    def test_spec_type_and_ubatch_size(self):
        r = LaunchRecipe(
            spec_type="draft-mtp",
            ubatch_size=8,
        )
        argv = r.to_argv()
        assert "--spec-type" in argv
        assert argv[argv.index("--spec-type") + 1] == "draft-mtp"
        assert "-ub" in argv
        assert argv[argv.index("-ub") + 1] == "8"

    def test_spec_draft_model_and_ngl_emitted(self):
        r = LaunchRecipe(
            spec_type="draft-mtp",
            spec_draft_model="/models/mtp-gemma.gguf",
            spec_draft_ngl=999,
            spec_draft_n_max=3,
        )
        argv = r.to_argv()
        assert argv[argv.index("--spec-draft-model") + 1] == "/models/mtp-gemma.gguf"
        assert argv[argv.index("--spec-draft-ngl") + 1] == "999"
        assert argv[argv.index("--spec-draft-n-max") + 1] == "3"

    def test_draft_tuning_flags_dropped_when_speculation_is_off(self):
        argv = LaunchRecipe(spec_draft_n_max=3, spec_draft_p_min=0.75).to_argv()
        assert "--spec-draft-n-max" not in argv
        assert "--spec-draft-p-min" not in argv

    def test_spec_draft_model_omitted_when_none(self):
        r = LaunchRecipe(spec_type="draft-mtp")
        argv = r.to_argv()
        assert "--spec-draft-model" not in argv
        assert "--spec-draft-ngl" not in argv

    def test_n_cpu_moe_emitted_when_set(self):
        r = LaunchRecipe(n_cpu_moe=4)
        argv = r.to_argv()
        assert "--n-cpu-moe" in argv
        assert argv[argv.index("--n-cpu-moe") + 1] == "4"

    def test_n_cpu_moe_omitted_when_none(self):
        r = LaunchRecipe()
        argv = r.to_argv()
        assert "--n-cpu-moe" not in argv


class TestLaunchRecipePerfArgv:
    def test_batch_size_emitted(self):
        argv = LaunchRecipe(batch_size=2048).to_argv()
        assert argv[argv.index("-b") + 1] == "2048"

    def test_flash_attn_new_style_takes_value(self):
        for v in ("on", "off", "auto"):
            argv = LaunchRecipe(flash_attn=v).to_argv(fa_takes_value=True)
            assert argv[argv.index("-fa") + 1] == v

    def test_flash_attn_old_style_boolean(self):
        # Old builds: -fa is a boolean; only 'on' emits it, bare.
        argv = LaunchRecipe(flash_attn="on").to_argv(fa_takes_value=False)
        assert "-fa" in argv
        idx = argv.index("-fa")
        assert idx == len(argv) - 1 or argv[idx + 1].startswith("-")
        for v in ("off", "auto"):
            assert "-fa" not in LaunchRecipe(flash_attn=v).to_argv(fa_takes_value=False)

    def test_flash_attn_none_omitted(self):
        assert "-fa" not in LaunchRecipe().to_argv()

    def test_invalid_flash_attn_value_omitted(self):
        # A typo'd value in a hand-edited config must not produce a bad argv.
        assert "-fa" not in LaunchRecipe(flash_attn="yes").to_argv()

    def test_mmap_and_mlock(self):
        argv = LaunchRecipe(no_mmap=True, mlock=True).to_argv()
        assert "--no-mmap" in argv
        assert "--mlock" in argv
        argv = LaunchRecipe().to_argv()
        assert "--no-mmap" not in argv
        assert "--mlock" not in argv

    @pytest.mark.parametrize(
        "no_mmap,mlock,expected",
        [
            (True, False, ["--load-mode", "none"]),
            (False, True, ["--load-mode", "mmap+mlock"]),
            (True, True, ["--load-mode", "mlock"]),
        ],
    )
    def test_load_mode_translation(self, no_mmap, mlock, expected):
        # Current llama.cpp rejects --no-mmap/--mlock; they must not be emitted.
        argv = LaunchRecipe(no_mmap=no_mmap, mlock=mlock).to_argv(load_mode_flag=True)
        idx = argv.index("--load-mode")
        assert argv[idx : idx + 2] == expected
        assert argv.count("--load-mode") == 1
        assert "--no-mmap" not in argv
        assert "--mlock" not in argv

    def test_load_mode_omitted_when_neither_set(self):
        argv = LaunchRecipe().to_argv(load_mode_flag=True)
        assert "--load-mode" not in argv
        assert "--no-mmap" not in argv
        assert "--mlock" not in argv

    def test_legacy_flags_when_load_mode_unsupported(self):
        argv = LaunchRecipe(no_mmap=True, mlock=True).to_argv(load_mode_flag=False)
        assert "--no-mmap" in argv
        assert "--mlock" in argv
        assert "--load-mode" not in argv


class TestPerfDefaults:
    def test_big_card_gets_perf_batching(self):
        from arc_llama.recipes import PERF_BATCH, PERF_UBATCH

        r = default_recipe(Arch.BATTLEMAGE, vram_mb=24 * 1024, model_file_mb=4 * 1024)
        assert r.ubatch_size == PERF_UBATCH
        assert r.batch_size == PERF_BATCH
        assert r.flash_attn == "auto"

    def test_small_card_keeps_stock_batching(self):
        r = default_recipe(Arch.ALCHEMIST, vram_mb=8 * 1024, model_file_mb=4 * 1024)
        assert r.ubatch_size is None
        assert r.batch_size is None
        assert r.flash_attn == "auto"

    def test_perf_batching_reserves_bigger_compute_buffer(self):
        # Same card either side of the threshold: the perf recipe must budget
        # more compute buffer, i.e. never suggest a LARGER ctx than stock.
        big = default_recipe(Arch.BATTLEMAGE, vram_mb=16 * 1024, model_file_mb=14 * 1024)
        small = default_recipe(Arch.BATTLEMAGE, vram_mb=16 * 1024 - 1, model_file_mb=14 * 1024)
        assert big.ctx <= small.ctx


class TestRecipeToDict:
    def test_round_trips_through_model_config(self):
        from arc_llama.config import ModelConfig
        from arc_llama.recipes import recipe_to_dict

        r = default_recipe(Arch.BATTLEMAGE, vram_mb=24 * 1024, model_file_mb=4 * 1024)
        mc = ModelConfig(
            name="m",
            path="/x.gguf",
            port=1,
            gpu_pci_slot="0000:03:00.0",
            recipe=recipe_to_dict(r),
        )
        back = mc.launch_recipe()
        assert back.ctx == r.ctx
        assert back.cache_type_k == r.cache_type_k
        assert back.flash_attn == r.flash_attn
        assert back.ubatch_size == r.ubatch_size
        assert back.batch_size == r.batch_size

    def test_unset_optionals_not_serialised(self):
        from arc_llama.recipes import recipe_to_dict

        d = recipe_to_dict(LaunchRecipe())
        assert "flash_attn" not in d
        assert "ubatch_size" not in d
        assert "batch_size" not in d
        assert "spec_type" not in d
        assert "no_mmap" not in d
        assert "mlock" not in d
        assert "threads" not in d
        assert "temp" not in d
        assert "top_p" not in d
        assert "top_k" not in d
        assert "rope_scaling" not in d
        assert "rope_scale" not in d
        assert "yarn_orig_ctx" not in d

    def test_optional_sampling_fields_serialised_when_set(self):
        from arc_llama.recipes import recipe_to_dict

        d = recipe_to_dict(LaunchRecipe(threads=8, temp=0.7, top_p=0.9, top_k=40))
        assert d["threads"] == 8
        assert d["temp"] == 0.7
        assert d["top_p"] == 0.9
        assert d["top_k"] == 40

    def test_sampling_fields_round_trip_through_model_config(self):
        from arc_llama.config import ModelConfig
        from arc_llama.recipes import recipe_to_dict

        r = LaunchRecipe(threads=8, temp=0.7, top_p=0.9, top_k=40)
        mc = ModelConfig(
            name="m",
            path="/x.gguf",
            port=1,
            gpu_pci_slot="0000:03:00.0",
            recipe=recipe_to_dict(r),
        )
        back = mc.launch_recipe()
        assert back.threads == 8
        assert back.temp == 0.7
        assert back.top_p == 0.9
        assert back.top_k == 40


class TestXmxSdpaGating:
    """The oneDNN/XMX SDPA path must only be selected when provably available.

    Measured on an Arc Pro B60 whose llama.cpp had GGML_SYCL_DNN=ON but where
    find_package(DNNL) failed (path compiled out): forcing `-fa on` cost ~10-11%
    decode at shallow context and gained nothing on prefill. So anything short
    of a positive detection must keep the previous defaults.
    """

    B60 = dict(arch=Arch.BATTLEMAGE, vram_mb=24 * 1024, model_file_mb=4 * 1024)

    @staticmethod
    def _caps(**kw):
        from arc_llama.binary_caps import SyclCaps

        return SyclCaps(**kw)

    def test_no_binary_path_keeps_previous_defaults(self):
        """Callers that don't pass llama_server must see zero behaviour change."""
        r = default_recipe(**self.B60)
        assert r.cache_type_k is KVCacheType.Q8_0
        assert r.flash_attn == "auto"

    def test_onednn_present_selects_f16_and_fa_on(self):
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=True, has_symbols=True, probed=True),
        ):
            r = default_recipe(**self.B60, llama_server="/fake/llama-server")
        assert r.cache_type_k is KVCacheType.F16
        assert r.cache_type_v is KVCacheType.F16
        assert r.flash_attn == "on"

    def test_onednn_absent_keeps_q8_and_does_not_force_fa(self):
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=False, has_symbols=True, probed=True),
        ):
            r = default_recipe(**self.B60, llama_server="/fake/llama-server")
        assert r.cache_type_k is KVCacheType.Q8_0
        assert r.flash_attn == "auto"

    def test_unknown_onednn_is_treated_as_absent(self):
        """A stripped binary reports None; guessing 'present' would regress it."""
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=None, has_symbols=False, probed=True),
        ):
            r = default_recipe(**self.B60, llama_server="/fake/llama-server")
        assert r.cache_type_k is KVCacheType.Q8_0
        assert r.flash_attn == "auto"

    def test_tight_vram_keeps_q8_even_with_onednn(self):
        """f16 KV doubles KV bytes; not worth it if context collapses."""
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=True, has_symbols=True, probed=True),
        ):
            r = default_recipe(
                arch=Arch.BATTLEMAGE,
                vram_mb=8 * 1024,
                model_file_mb=7 * 1024,
                llama_server="/fake/llama-server",
            )
        assert r.cache_type_k is KVCacheType.Q8_0

    def test_alchemist_never_takes_the_xmx_path(self):
        """Xe-HPG has no XMX SDPA measurements; do not extrapolate from Xe2."""
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=True, has_symbols=True, probed=True),
        ):
            r = default_recipe(
                arch=Arch.ALCHEMIST,
                vram_mb=16 * 1024,
                model_file_mb=4 * 1024,
                llama_server="/fake/llama-server",
            )
        assert r.cache_type_k is KVCacheType.Q8_0
        assert r.flash_attn == "auto"

    def test_unknown_arch_never_takes_the_xmx_path(self):
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            return_value=self._caps(has_onednn_sdpa=True, has_symbols=True, probed=True),
        ):
            r = default_recipe(
                arch=Arch.UNKNOWN,
                vram_mb=24 * 1024,
                model_file_mb=4 * 1024,
                llama_server="/fake/llama-server",
            )
        assert r.cache_type_k is KVCacheType.Q8_0

    def test_probe_failure_does_not_break_registration(self):
        """A broken/missing binary must never make model registration explode."""
        with patch(
            "arc_llama.binary_caps.probe_sycl_caps",
            side_effect=OSError("boom"),
        ):
            r = default_recipe(**self.B60, llama_server="/fake/llama-server")
        assert r.cache_type_k is KVCacheType.Q8_0
        assert r.flash_attn == "auto"


class TestBattlemageVulkanFlashAttention:
    """Xe2 Vulkan FA runs a scalar path, so new models there skip it (llama.cpp #30503)."""

    def test_new_battlemage_vulkan_model_gets_f16_kv_and_fa_off(self):
        from arc_llama.arch import Backend

        r = default_recipe(Arch.BATTLEMAGE, vram_mb=24 * 1024, model_file_mb=5 * 1024, backend=Backend.VULKAN)
        assert r.cache_type_k == KVCacheType.F16
        assert r.cache_type_v == KVCacheType.F16
        assert r.flash_attn == "off"
        assert "--flash-attn" not in r.extra_flags
        argv = r.to_argv(fa_takes_value=True)
        assert argv[argv.index("-fa") + 1] == "off"

    def test_new_lunar_lake_vulkan_model_gets_f16_kv_and_fa_off(self):
        from arc_llama.arch import Backend

        r = default_recipe(Arch.LUNAR_LAKE, vram_mb=16 * 1024, model_file_mb=4 * 1024, backend=Backend.VULKAN)
        assert r.cache_type_k == KVCacheType.F16
        assert r.cache_type_v == KVCacheType.F16
        assert r.flash_attn == "off"
        assert "--flash-attn" not in r.extra_flags

    def test_alchemist_vulkan_keeps_q8_kv_and_fa_on(self):
        from arc_llama.arch import Backend

        r = default_recipe(Arch.ALCHEMIST, vram_mb=16 * 1024, model_file_mb=4 * 1024, backend=Backend.VULKAN)
        assert r.cache_type_k == KVCacheType.Q8_0
        assert r.cache_type_v == KVCacheType.Q8_0
        assert r.flash_attn is None
        assert r.extra_flags[-2:] == ["--flash-attn", "on"]

    def test_context_is_sized_for_f16_kv(self):
        from arc_llama.arch import Backend
        from arc_llama.recipes import suggest_ctx

        # A card where f16 and q8_0 KV give different context sizes.
        r = default_recipe(Arch.BATTLEMAGE, vram_mb=12 * 1024, model_file_mb=5 * 1024, backend=Backend.VULKAN)
        sizes = {
            kv: suggest_ctx(vram_mb=12 * 1024, model_file_mb=5 * 1024, kv_type=kv, compute_buffer_mb=768)
            for kv in (KVCacheType.F16, KVCacheType.Q8_0)
        }
        assert sizes[KVCacheType.F16] < sizes[KVCacheType.Q8_0]
        # 12 GB keeps the stock ubatch, so the 768 MiB compute buffer applies.
        assert r.ctx == sizes[KVCacheType.F16]

    def test_other_gpus_and_backends_are_unchanged(self):
        from arc_llama.arch import Backend

        for arch, backend in (
            (Arch.BATTLEMAGE, Backend.SYCL),
            (Arch.ALCHEMIST, Backend.VULKAN),
            (Arch.LUNAR_LAKE, Backend.SYCL),
        ):
            r = default_recipe(arch, vram_mb=24 * 1024, model_file_mb=5 * 1024, backend=backend)
            assert r.cache_type_k == KVCacheType.Q8_0, (arch, backend)
            assert r.flash_attn != "off", (arch, backend)

    def test_saved_recipes_keep_their_kv_and_flash_attention(self):
        from arc_llama.config import ModelConfig

        model = ModelConfig(
            name="saved",
            path="/m.gguf",
            port=18080,
            gpu_pci_slot="0000:03:00.0",
            recipe={"cache_type_k": "q8_0", "cache_type_v": "q8_0", "extra_flags": ["--flash-attn", "on"]},
        )
        r = model.launch_recipe()
        assert r.cache_type_k == KVCacheType.Q8_0
        assert r.extra_flags == ["--flash-attn", "on"]

    def test_fit_estimates_use_the_new_model_kv_type(self):
        from arc_llama.arch import Backend
        from arc_llama.model_library import memory_need_mb
        from arc_llama.recipes import new_model_kv_type

        assert new_model_kv_type("battlemage", "vulkan") == KVCacheType.F16
        assert new_model_kv_type(Arch.BATTLEMAGE, Backend.SYCL) == KVCacheType.Q8_0
        assert new_model_kv_type("alchemist", "vulkan") == KVCacheType.Q8_0
        assert new_model_kv_type("lunar_lake", "vulkan") == KVCacheType.F16
        assert new_model_kv_type("lunar_lake", "sycl") == KVCacheType.Q8_0
        assert new_model_kv_type("nonsense", "vulkan") == KVCacheType.Q8_0
        assert memory_need_mb(5000, kv_type=KVCacheType.F16) > memory_need_mb(5000)
