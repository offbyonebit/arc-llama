"""VRAM accounting for draft-dflash sidecar models and KV cache sizing."""

from __future__ import annotations

from arc_llama import router as router_mod
from arc_llama.config import ModelConfig
from arc_llama.gguf_meta import dflash_draft_kv_bytes


def test_dflash_kv_bytes_without_sliding_window(monkeypatch):
    meta = {
        "architecture": "dflash",
        "block_count": 5,
        "attention.head_count_kv": 2,
        "attention.key_length": 128,
        "attention.value_length": 128,
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: meta)
    # 5 * 2 * (128 + 128) * 2 = 5120 bytes/token
    assert dflash_draft_kv_bytes("fake.gguf", 8192) == 5 * 2 * 256 * 2 * 8192


def test_dflash_kv_bytes_with_sliding_window_all_swa(monkeypatch):
    meta = {
        "architecture": "dflash",
        "block_count": 5,
        "attention.head_count_kv": 8,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, True, True, True],
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: meta)
    # swa_cells = ceil((2048 + 512) / 256) * 256 = 2560
    assert dflash_draft_kv_bytes("fake.gguf", 32768) == 5 * 8 * 256 * 2 * 2560


def test_dflash_kv_bytes_with_mixed_sliding_window_pattern(monkeypatch):
    meta = {
        "architecture": "dflash",
        "block_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, False, True],
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: meta)
    per_layer = 2 * 256 * 2
    assert dflash_draft_kv_bytes("fake.gguf", 8192) == per_layer * (3 * 2560 + 8192)


def test_dflash_kv_bytes_unreadable_or_bad_pattern(monkeypatch):
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: {})
    assert dflash_draft_kv_bytes("fake.gguf", 8192) is None

    monkeypatch.setattr(
        "arc_llama.gguf_meta.read_gguf_meta",
        lambda _p: {
            "architecture": "dflash",
            "block_count": 5,
            "attention.head_count_kv": 2,
            "attention.key_length": 128,
            "attention.value_length": 128,
            "attention.sliding_window": 2048,
            # missing attention.sliding_window_pattern
        },
    )
    assert dflash_draft_kv_bytes("fake.gguf", 8192) is None


def test_router_dflash_weights_kv_ngl0_unreadable_and_no_double_count(tmp_path, monkeypatch):
    draft = tmp_path / "dflash-draft.gguf"
    draft.write_bytes(b"x" * (240 * 1_048_576 // 240))  # tiny placeholder
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _p: 240 * 1_048_576)
    monkeypatch.setattr(router_mod, "dflash_draft_kv_bytes", lambda _p, _c, **_kw: 16 * 1_048_576)
    monkeypatch.setattr(router_mod, "mtp_draft_kv_bytes", lambda _p, _c: 128 * 1_048_576)

    dflash = ModelConfig(
        name="m",
        path="target.gguf",
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"spec_type": "draft-dflash", "spec_draft_model": str(draft)},
    )
    assert router_mod._mtp_draft_kv_mb(dflash, 32768) == 240 + 16

    # spec_draft_ngl 0 skips weights, still counts KV
    dflash_cpu = ModelConfig(
        name="m",
        path="target.gguf",
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"spec_type": "draft-dflash", "spec_draft_model": str(draft), "spec_draft_ngl": 0},
    )
    assert router_mod._mtp_draft_kv_mb(dflash_cpu, 32768) == 16

    # Unreadable header: KV is None -> 0, weights still counted
    monkeypatch.setattr(router_mod, "dflash_draft_kv_bytes", lambda _p, _c, **_kw: None)
    assert router_mod._mtp_draft_kv_mb(dflash, 32768) == 240

    # Multiple spec types listed: no double-counting of weights or KV
    both = ModelConfig(
        name="m",
        path="target.gguf",
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"spec_type": "draft-mtp, draft-dflash", "spec_draft_model": str(draft)},
    )
    assert router_mod._mtp_draft_kv_mb(both, 32768) == 240 + 128

    # MTP-only result unchanged
    mtp = ModelConfig(
        name="m",
        path="target.gguf",
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"spec_type": "draft-mtp", "spec_draft_model": str(draft)},
    )
    assert router_mod._mtp_draft_kv_mb(mtp, 32768) == 240 + 128


def test_router_dflash_passes_parallel_and_ubatch_to_real_kv_sizer(tmp_path, monkeypatch):
    draft = tmp_path / "dflash-draft.gguf"
    draft.write_bytes(b"x")
    meta = {
        "architecture": "dflash",
        "block_count": 5,
        "attention.head_count_kv": 8,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, True, True, True],
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: meta)
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _p: 0)

    def make(extra_recipe):
        return ModelConfig(
            name="m",
            path="target.gguf",
            gpu_pci_slot="0000:03:00.0",
            port=18080,
            recipe={"spec_type": "draft-dflash", "spec_draft_model": str(draft), **extra_recipe},
        )

    # Muse header @ ctx=65536:
    # default (ubatch=512, parallel=1): swa_cells=2560 -> 50 MiB
    assert router_mod._mtp_draft_kv_mb(make({}), 65536) == 50
    # parallel=4: 2560 * 4 = 10240 cells -> 200 MiB
    assert router_mod._mtp_draft_kv_mb(make({"parallel": 4}), 65536) == 200
    # ubatch_size=2048: ceil((2048+2048)/256)*256 = 4096 cells -> 80 MiB
    assert router_mod._mtp_draft_kv_mb(make({"ubatch_size": 2048}), 65536) == 80
    # both: 4096 * 4 = 16384 cells -> 320 MiB
    assert router_mod._mtp_draft_kv_mb(make({"parallel": 4, "ubatch_size": 2048}), 65536) == 320


def test_estimate_model_vram_quick_mb_includes_dflash_draft(tmp_path, monkeypatch):
    target = tmp_path / "target.gguf"
    draft = tmp_path / "dflash-draft.gguf"
    target.write_bytes(b"t")
    draft.write_bytes(b"d")
    meta = {
        "architecture": "dflash",
        "block_count": 5,
        "attention.head_count_kv": 8,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, True, True, True],
    }
    monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _p: meta)
    monkeypatch.setattr(router_mod, "gguf_weight_bytes", lambda _p: 1000 * 1_048_576)
    monkeypatch.setattr(router_mod, "gguf_total_bytes", lambda _p: 240 * 1_048_576)
    monkeypatch.setattr(router_mod, "_model_kv_mb", lambda *_a, **_kw: 100)
    monkeypatch.setattr(router_mod, "_recurrent_state_mb", lambda _m: 0)
    monkeypatch.setattr(router_mod, "_sycl_fa_staging_mb", lambda *_a, **_kw: 0)

    plain = ModelConfig(
        name="plain",
        path=str(target),
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={"ctx": 65536},
    )
    with_dflash = ModelConfig(
        name="dflash",
        path=str(target),
        gpu_pci_slot="0000:03:00.0",
        port=18080,
        recipe={
            "ctx": 65536,
            "spec_type": "draft-dflash",
            "spec_draft_model": str(draft),
            "parallel": 4,
            "ubatch_size": 2048,
        },
    )
    base_mb = router_mod.estimate_model_vram_quick_mb(plain)
    dflash_mb = router_mod.estimate_model_vram_quick_mb(with_dflash)
    assert base_mb is not None and dflash_mb is not None
    assert dflash_mb - base_mb == 240 + 320
