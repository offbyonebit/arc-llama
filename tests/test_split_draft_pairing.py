"""Split draft models pair with single-file targets, hide all shards, and handle 3-shard models."""

from __future__ import annotations

import os
from pathlib import Path

from arc_llama.autotune import _file_fingerprint
from arc_llama.config import Config, ModelConfig
from arc_llama.models import (
    _model_key,
    find_draft_model,
    find_stale_models,
    looks_like_draft,
    prune_missing_models,
)


def test_model_key_strips_shard_suffix_and_preserves_unsplit():
    assert _model_key("mtp-qwen3-8B-00001-of-00002.gguf") == _model_key("mtp-qwen3-8B.gguf")
    assert _model_key("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf") == "gemma426ba4bitqat"


def test_split_draft_pairs_with_single_file_main_and_hides_both_shards(tmp_path):
    main = tmp_path / "qwen3-8B.gguf"
    d1 = tmp_path / "mtp-qwen3-8B-00001-of-00002.gguf"
    d2 = tmp_path / "mtp-qwen3-8B-00002-of-00002.gguf"
    main.write_bytes(b"m" * 5000)
    d1.write_bytes(b"a" * 1000)
    d2.write_bytes(b"b" * 1000)

    assert find_draft_model(main) == d1
    assert looks_like_draft(d1) is True
    assert looks_like_draft(d2) is True


def test_split_draft_total_size_rejects_oversized_draft(tmp_path):
    main = tmp_path / "qwen3-8B.gguf"
    d1 = tmp_path / "mtp-qwen3-8B-00001-of-00002.gguf"
    d2 = tmp_path / "mtp-qwen3-8B-00002-of-00002.gguf"
    main.write_bytes(b"m" * 3000)
    d1.write_bytes(b"a" * 2000)
    d2.write_bytes(b"b" * 2000)

    # Shard 1 (2000) < main (3000), but total (4000) >= main (3000)
    assert find_draft_model(main) is None


def test_split_draft_partial_shards_not_paired(tmp_path):
    main = tmp_path / "qwen3-8B.gguf"
    main.write_bytes(b"m" * 5000)
    d1 = tmp_path / "mtp-qwen3-8B-00001-of-00002.gguf"
    d1.write_bytes(b"a" * 1000)
    # Only shard 1 present (missing shard 2)
    assert find_draft_model(main) is None

    d1.unlink()
    d2 = tmp_path / "mtp-qwen3-8B-00002-of-00002.gguf"
    d2.write_bytes(b"b" * 1000)
    # Only shard 2 present (not first shard & missing shard 1)
    assert find_draft_model(main) is None


def test_three_shard_model_missing_last_shard_is_pruned_and_empty_fingerprint(tmp_path: Path):
    s1 = tmp_path / "big-00001-of-00003.gguf"
    s2 = tmp_path / "big-00002-of-00003.gguf"
    s3 = tmp_path / "big-00003-of-00003.gguf"
    s1.write_bytes(b"1" * 100)
    s2.write_bytes(b"2" * 100)
    s3.write_bytes(b"3" * 100)

    cfg = Config(
        models=[ModelConfig(name="big", path=str(s1), gpu_pci_slot="0000:03:00.0", port=18080)]
    )
    assert _file_fingerprint(str(s1)) != ""
    assert find_stale_models(cfg) == []
    assert prune_missing_models(cfg) == []

    s3.unlink()
    assert _file_fingerprint(str(s1)) == ""
    assert [m.name for m in find_stale_models(cfg)] == ["big"]
    pruned = prune_missing_models(cfg)
    assert [m.name for m in pruned] == ["big"]
    assert cfg.models == []


def test_three_shard_model_replacing_last_shard_changes_fingerprint(tmp_path: Path):
    s1 = tmp_path / "big-00001-of-00003.gguf"
    s2 = tmp_path / "big-00002-of-00003.gguf"
    s3 = tmp_path / "big-00003-of-00003.gguf"
    s1.write_bytes(b"1" * 100)
    s2.write_bytes(b"2" * 100)
    s3.write_bytes(b"3" * 100)

    before = _file_fingerprint(str(s1))
    s3.write_bytes(b"3" * 150)
    os.utime(s3, (s3.stat().st_atime, s3.stat().st_mtime + 2))
    after = _file_fingerprint(str(s1))
    assert before != ""
    assert after != ""
    assert after != before
