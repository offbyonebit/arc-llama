"""Tests for C7 download, runtime, agent command, and document bugs (M15, M16, M28, M29)."""

from __future__ import annotations

from arc_llama.model_library import (
    _DOWNLOAD_SIZE_CACHE,
    cached_download_bytes,
    group_repo_files,
    remember_repo_download_sizes,
)


def test_m15_incomplete_or_unsized_split_is_unknown_and_not_cached() -> None:
    gib = 1024 * 1024 * 1024
    # 4-shard repo missing shard 3 (with companion projector present).
    missing_repo = "org/missing-shard-repo"
    missing_files: list[tuple[str, int | None]] = [
        ("Model-Q4_K_M-00001-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00002-of-00004.gguf", 2 * gib),
        ("Model-Q4_K_M-00004-of-00004.gguf", 2 * gib),
        ("mmproj-F16.gguf", 512 * 1024 * 1024),
    ]
    options, vision = group_repo_files(missing_files, 24576)
    assert vision is True
    assert len(options) == 1
    opt = options[0]
    assert opt.shards == 4
    assert opt.size_mb == 0
    assert opt.download_size_mb == 0
    assert opt.fit == "unknown"

    _DOWNLOAD_SIZE_CACHE.pop((missing_repo, opt.file), None)
    remember_repo_download_sizes(missing_repo, missing_files)
    assert cached_download_bytes(missing_repo, opt.file) is None

    # 2-shard repo with shard 2 size None.
    unsized_repo = "org/unsized-shard-repo"
    unsized_files: list[tuple[str, int | None]] = [
        ("Split-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Split-Q4_K_M-00002-of-00002.gguf", None),
    ]
    u_opts, _ = group_repo_files(unsized_files, 24576)
    assert len(u_opts) == 1
    assert u_opts[0].size_mb == 0
    assert u_opts[0].download_size_mb == 0
    assert u_opts[0].fit == "unknown"
    _DOWNLOAD_SIZE_CACHE.pop((unsized_repo, u_opts[0].file), None)
    remember_repo_download_sizes(unsized_repo, unsized_files)
    assert cached_download_bytes(unsized_repo, u_opts[0].file) is None

    # Complete sized split still reports summed size, fits, and caches total.
    good_repo = "org/complete-split-repo"
    good_files: list[tuple[str, int | None]] = [
        ("Good-Q4_K_M-00001-of-00002.gguf", 3 * gib),
        ("Good-Q4_K_M-00002-of-00002.gguf", 3 * gib),
    ]
    g_opts, _ = group_repo_files(good_files, 24576)
    assert len(g_opts) == 1
    assert g_opts[0].size_mb == 6144
    assert g_opts[0].download_size_mb == 6144
    assert g_opts[0].fit == "fits"
    remember_repo_download_sizes(good_repo, good_files)
    assert cached_download_bytes(good_repo, g_opts[0].file) == 6 * gib
    _DOWNLOAD_SIZE_CACHE.pop((good_repo, g_opts[0].file), None)
