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
    # 22,500 MB alone is tight on 24,576 MB, but +1,500 MB (1,200 MB mmproj * 1.25) exceeds 24,576 MB.
    assert fit_badge(22_500, 24_576, KVCacheType.Q8_0) == "tight"
    assert fit_badge(22_500, 24_576, KVCacheType.Q8_0, mmproj_size_mb=1_200) == "too_big"


def test_download_size_mb_and_manager_disk_check_include_mmproj(tmp_path, monkeypatch) -> None:
    from collections import namedtuple
    from types import SimpleNamespace

    import pytest

    from arc_llama.config import Config, PathsConfig
    from arc_llama.model_library import DownloadManager, repo_options

    mib = 1_048_576
    repo = "org/vlm-disk-check"
    files = [
        ("VLM-20B-Q4_K_M.gguf", 20_500 * mib),
        ("mmproj-VLM-20B-f16.gguf", 1_200 * mib),
    ]
    api = SimpleNamespace(
        model_info=lambda _repo, files_metadata=True: SimpleNamespace(
            sha="a" * 40,
            siblings=[SimpleNamespace(rfilename=f, size=s) for f, s in files],
        )
    )
    result = repo_options(repo, 24_576, api=api, system_ram_mib=65_536)
    opt = result["options"][0]
    assert opt["size_mb"] == 20_500
    assert opt["mmproj_size_mb"] == 1_200
    assert opt["download_size_mb"] == 21_700

    usage = namedtuple("usage", ["total", "used", "free"])
    # Enough for main model alone (20,500 MiB), not enough for main + mmproj (21,700 MiB).
    monkeypatch.setattr("arc_llama.model_library.shutil.disk_usage", lambda _p: usage(100 * mib, 0, 21_000 * mib))
    cfg = Config(paths=PathsConfig(models_dir=str(tmp_path / "models")))
    manager = DownloadManager(cfg, lambda _p: None)
    with pytest.raises(ValueError, match="Not enough disk space"):
        manager.submit(repo, "VLM-20B-Q4_K_M.gguf", 20_500 * mib)
    with pytest.raises(ValueError, match="Not enough disk space"):
        manager.submit(repo, "VLM-20B-Q4_K_M.gguf", None)


def test_download_from_hf_checks_main_plus_mmproj_space_before_fetch(tmp_path, monkeypatch) -> None:
    import sys
    from collections import namedtuple
    from types import ModuleType, SimpleNamespace

    import pytest

    from arc_llama.models import download_from_hf

    mib = 1_048_576
    called: list[str] = []

    class FakeApi:
        def __init__(self, token=None) -> None:
            del token

        def model_info(self, _repo: str, files_metadata: bool = False, revision=None):
            del files_metadata, revision
            return SimpleNamespace(
                sha="b" * 40,
                siblings=[
                    SimpleNamespace(
                        rfilename="VLM-20B-Q4_K_M.gguf",
                        size=20_500 * mib,
                        lfs=SimpleNamespace(sha256="1" * 64),
                    ),
                    SimpleNamespace(
                        rfilename="mmproj-VLM-20B-f16.gguf",
                        size=1_200 * mib,
                        lfs=SimpleNamespace(sha256="2" * 64),
                    ),
                ],
            )

        def list_repo_files(self, _repo: str, revision=None):
            del revision
            return ["VLM-20B-Q4_K_M.gguf", "mmproj-VLM-20B-f16.gguf"]

    fake_hub = ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeApi  # type: ignore[attr-defined]
    fake_hub.hf_hub_download = lambda **kw: called.append(kw["filename"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    usage = namedtuple("usage", ["total", "used", "free"])
    monkeypatch.setattr("arc_llama.models.shutil.disk_usage", lambda _p: usage(100 * mib, 0, 21_000 * mib))

    with pytest.raises(ValueError, match="Not enough disk space"):
        download_from_hf(
            HFModelSpec(repo="org/vlm-cold", file="VLM-20B-Q4_K_M.gguf", quant=None),
            target_dir=tmp_path / "out",
            progress=False,
        )
    assert called == []


def test_library_js_sv27_copy_and_math() -> None:
    from pathlib import Path

    js = (Path(__file__).resolve().parent.parent / "src/arc_llama/static/dashboard/library.js").read_text(encoding="utf-8")
    assert "its extra size is not included below." not in js
    assert "its size is included in the download totals and fit estimates below." in js
    assert "const totalMb = pick.download_size_mb || (pick.size_mb + (pick.mmproj_size_mb > 0 ? pick.mmproj_size_mb : 0));" in js
    assert "Math.ceil(pick.mmproj_size_mb * 1.25)" in js
    assert "const totalFiles = (option.shards || 1) + (option.mmproj_size_mb > 0 ? 1 : 0);" in js
