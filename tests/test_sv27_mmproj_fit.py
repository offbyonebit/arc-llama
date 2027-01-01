"""Tests for SV27: Discover fit badge and disk/download total count the companion vision projector."""

from __future__ import annotations

from arc_llama.model_library import fit_badge, group_repo_files, memory_need_mb
from arc_llama.models import HFModelSpec, pick_repo_mmproj, plan_hf_files
from arc_llama.recipes import KVCacheType


def test_pick_repo_mmproj_matches_plan_hf_files_rule() -> None:
    files = [
        "Qwen2.5-VL-7B-Q4_K_M.gguf",
        "mmproj-Qwen2.5-VL-7B-f32.gguf",
        "mmproj-Qwen2.5-VL-7B-f16.gguf",
        "sub/mmproj-Qwen2.5-VL-7B-Q8_0.gguf",
    ]
    main, extras = plan_hf_files(HFModelSpec(repo="org/vlm", quant=None, file="Qwen2.5-VL-7B-Q4_K_M.gguf"), files)
    assert main == "Qwen2.5-VL-7B-Q4_K_M.gguf"
    assert pick_repo_mmproj(main, files) == extras[0] == "mmproj-Qwen2.5-VL-7B-f16.gguf"


def test_group_repo_files_counts_mmproj_in_vram_and_keeps_model_size_separate() -> None:
    mib = 1_048_576
    files = [
        ("VLM-20B-Q4_K_M.gguf", 20_500 * mib),
        ("mmproj-VLM-20B-f16.gguf", 1_200 * mib),
    ]
    options, vision = group_repo_files(files, 24576, KVCacheType.Q8_0)
    assert vision is True
    opt = options[0]
    assert opt.size_mb == 20_500
    assert opt.mmproj_file == "mmproj-VLM-20B-f16.gguf"
    assert opt.mmproj_size_mb == 1_200
    # 1200 * 1.25 = 1500 MiB added to VRAM need (matching router.mmproj_vram_mb).
    assert opt.need_mb == memory_need_mb(20_500, 16384 if opt.fit == "fits" else 4096, KVCacheType.Q8_0, mmproj_size_mb=1_200)
    without = memory_need_mb(20_500, 16384 if opt.fit == "fits" else 4096, KVCacheType.Q8_0)
    assert opt.need_mb - without == 1_500


def test_fit_badge_flips_when_mmproj_pushes_model_over_card() -> None:
    # 21,500 MB alone is tight on 24,576 MB, but +1,500 MB (1,200 MB mmproj * 1.25) exceeds 24,576 MB.
    assert fit_badge(22_500, 24_576, KVCacheType.Q8_0) == "tight"
    assert fit_badge(22_500, 24_576, KVCacheType.Q8_0, mmproj_size_mb=1_200) == "too_big"
