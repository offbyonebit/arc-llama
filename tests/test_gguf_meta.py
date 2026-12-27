"""Tests for arc_llama.gguf_meta — MTP head detection from GGUF metadata."""

from __future__ import annotations

import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import FakeField as _FakeField
from helpers import FakeTensor as _FakeTensor
from helpers import FakeTensorReader as _FakeReader

from arc_llama.gguf_meta import (
    check_gguf_header,
    estimate_weight_vram_bytes,
    expert_count,
    expert_tensor_bytes_by_layer,
    gguf,
    gguf_weight_bytes,
    has_mtp_heads,
    is_hybrid_ssm,
    is_moe,
    kv_bytes_f16_at_ctx,
    kv_bytes_per_token_f16,
    max_layer_kv_bytes_f16_per_token,
    mtp_draft_kv_bytes,
    mtp_info,
    override_tensor_saved_bytes,
    read_gguf_meta,
    recurrent_state_bytes,
    scan_weight_tensors,
    tokenizer_fingerprint,
    trained_context_length,
    validate_override_patterns,
)
from arc_llama.recipes import KVCacheType, estimate_kv_bytes


@pytest.fixture
def ornith_kv_gguf(tmp_path):
    path = tmp_path / "ornith-shaped.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35moe")
    writer.add_block_count(40)
    writer.add_uint32("qwen35moe.full_attention_interval", 4)
    writer.add_array("qwen35moe.attention.head_count_kv", [2 if (i + 1) % 4 == 0 else 0 for i in range(40)])
    writer.add_key_length(256)
    writer.add_value_length(256)
    writer.add_context_length(262144)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_ornith_kv_geometry(ornith_kv_gguf):
    # Ten attention layers; DeltaNet layers contribute no token-growing KV.
    per_token = kv_bytes_per_token_f16(ornith_kv_gguf)
    assert per_token == 20480
    assert estimate_kv_bytes(262144, KVCacheType.F16, "default", per_token) == 5_368_709_120


def test_ornith_q8_kv_at_trained_context(ornith_kv_gguf):
    per_token = kv_bytes_per_token_f16(ornith_kv_gguf)
    total = estimate_kv_bytes(262144, KVCacheType.Q8_0, "default", per_token)
    assert total == 2_852_126_720  # 20480 * (34 / 64) * 262144.
    assert total // 1_048_576 == 2720


def test_ornith_q4_kv_uses_branch_multiplier(ornith_kv_gguf):
    # Probe the active table at an exactly representable 64 f16 bytes. Do not
    # freeze this branch's older Q4 multiplier when PR 151 corrects it.
    table_q4_bytes = estimate_kv_bytes(1, KVCacheType.Q4_0, f16_bytes_per_token=64)
    per_token = kv_bytes_per_token_f16(ornith_kv_gguf)
    assert estimate_kv_bytes(262144, KVCacheType.Q4_0, "default", per_token) == (
        262144 * 20480 * table_q4_bytes // 64
    )


def test_ornith_trained_context(ornith_kv_gguf):
    assert trained_context_length(ornith_kv_gguf) == 262144


# Metadata fields and tensor tables use separate reader doubles.
class _FakeFieldReader:
    def __init__(self, fields: dict[str, Any]):
        self._fields = fields

    def get_field(self, key: str):
        if key not in self._fields:
            return None
        return _FakeField(self._fields[key])


class TestMtpDraftKvBytes:
    def _write(self, tmp_path, arch="qwen35", nextn=1, layers=65):
        path = tmp_path / "mtp-kv.gguf"
        writer = gguf.GGUFWriter(str(path), arch)
        for key, value in {
            "block_count": layers, "nextn_predict_layers": nextn,
            "attention.head_count_kv": 4,
            "attention.key_length": 256, "attention.value_length": 256,
        }.items():
            writer.add_uint32(f"{arch}.{key}", value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return path

    @pytest.mark.parametrize("nextn, per_token", [(1, 4096), (0, 0)])
    def test_embedded_heads_from_real_metadata(self, tmp_path, nextn, per_token):
        path = self._write(tmp_path, nextn=nextn)
        assert mtp_draft_kv_bytes(path, 131072) == 131072 * per_token

    @pytest.mark.parametrize("arch", ["qwen35_mtp", "qwen35moe_mtp"])
    def test_sidecar_uses_all_layers(self, tmp_path, arch):
        path = self._write(tmp_path, arch=arch, nextn=0, layers=2)
        assert mtp_draft_kv_bytes(path, 32768) == 32768 * 2 * 4096

    def test_qwen4exp_indexer_adds_k_only_row(self, tmp_path):
        # llama.cpp gives the MTP layer a K-only indexer cache at the attention key size.
        path = tmp_path / "qwen4exp.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen4exp")
        for key, value in {
            "block_count": 41, "nextn_predict_layers": 1, "attention.head_count_kv": 2,
            "attention.key_length": 256, "attention.value_length": 256,
            "attention.indexer.head_count": 4,
        }.items():
            writer.add_uint32(f"qwen4exp.{key}", value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        # Qwen4 35B-A3B at 131k: llama.cpp logs 256 MiB K+V plus 64 MiB indexer K.
        assert mtp_draft_kv_bytes(path, 131072) == 320 * 1024**2

    def test_only_last_layers_use_per_layer_geometry(self, tmp_path, monkeypatch):
        path = self._write(tmp_path)
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
            "architecture": "qwen35", "block_count": 4, "nextn_predict_layers": 2,
            "attention.head_count_kv": [8, 8, 2, 4],
            "attention.key_length": [128, 128, 256, 256],
            "attention.value_length": [128, 128, 256, 256],
        })
        assert mtp_draft_kv_bytes(path, 32768) == 32768 * (2048 + 4096)

    def test_unreadable_or_incomplete_metadata(self, tmp_path, monkeypatch):
        path = tmp_path / "missing.gguf"
        assert mtp_draft_kv_bytes(path, 32768) is None
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
            "architecture": "qwen35", "block_count": 65, "nextn_predict_layers": 1,
        })
        assert mtp_draft_kv_bytes(path, 32768) is None


class TestReadGgufMetaExpertCountKeys:
    def _patch_reader(self, monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]) -> None:
        monkeypatch.setattr(
            "arc_llama.gguf_meta.gguf.GGUFReader",
            lambda _path: _FakeFieldReader(fields),
        )

    def test_reads_arch_prefixed_expert_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        p = tmp_path / "model.gguf"
        p.write_text("")
        self._patch_reader(
            monkeypatch,
            {
                gguf.Keys.General.ARCHITECTURE: "gemma4",
                "gemma4.expert_count": 128,
            },
        )
        meta = read_gguf_meta(p)
        assert meta["expert_count"] == 128

    def test_reads_bare_alternative_expert_count_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        p = tmp_path / "model.gguf"
        p.write_text("")
        self._patch_reader(
            monkeypatch,
            {
                gguf.Keys.General.ARCHITECTURE: "gemma4",
                "num_experts": 64,
            },
        )
        meta = read_gguf_meta(p)
        assert meta["expert_count"] == 64

    def test_reads_arch_prefixed_alternative_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        p = tmp_path / "model.gguf"
        p.write_text("")
        self._patch_reader(
            monkeypatch,
            {
                gguf.Keys.General.ARCHITECTURE: "gemma4",
                "gemma4.moe_expert_count": 32,
            },
        )
        meta = read_gguf_meta(p)
        assert meta["expert_count"] == 32

    def test_skips_zero_and_uses_next_positive_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        p = tmp_path / "model.gguf"
        p.write_text("")
        self._patch_reader(
            monkeypatch,
            {
                gguf.Keys.General.ARCHITECTURE: "gemma4",
                "expert_count": 0,
                "num_experts": 8,
            },
        )
        meta = read_gguf_meta(p)
        assert meta["expert_count"] == 8

    def test_no_expert_count_when_no_keys(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        p = tmp_path / "model.gguf"
        p.write_text("")
        self._patch_reader(
            monkeypatch,
            {
                gguf.Keys.General.ARCHITECTURE: "llama",
            },
        )
        meta = read_gguf_meta(p)
        assert "expert_count" not in meta


class TestRecurrentStateBytes:
    def _meta(self):
        return {
            "architecture": "qwen35moe", "block_count": 40,
            "ssm.conv_kernel": 4, "ssm.inner_size": 4096,
            "ssm.state_size": 128, "ssm.group_count": 16,
        }

    def _estimate(self, tmp_path, monkeypatch, meta, n_seq=1):
        path = tmp_path / "recurrent.gguf"
        path.write_bytes(b"GGUF")
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: meta)
        return recurrent_state_bytes(path, n_seq)

    def test_qwen35moe_state_geometry(self, tmp_path, monkeypatch):
        # 30 recurrent layers. R=(4-1)*(4096+2*16*128)=24576 f32 elements;
        # S=128*4096=524288. Default rollback=0: one row per sequence.
        # 30*(24576+524288)*4 = 65863680 bytes = 62.8125 MiB.
        one = self._estimate(tmp_path, monkeypatch, self._meta())
        assert one == 65863680
        assert self._estimate(tmp_path, monkeypatch, self._meta(), n_seq=2) == 2 * one
        # Public 35B-A3B load log: four sequences, R=11.25 + S=240 MiB.
        assert self._estimate(tmp_path, monkeypatch, self._meta(), n_seq=4) == 251.25 * 1024**2

    def test_reads_ssm_geometry_from_gguf(self, tmp_path):
        path = tmp_path / "ssm-metadata.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen35moe")
        for key, value in self._meta().items():
            if key != "architecture":
                writer.add_uint32(f"qwen35moe.{key}", value)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        assert recurrent_state_bytes(path) == 65863680

    @pytest.mark.parametrize("arch", ["qwen35", "qwen35moe", "qwen3next", "qwen4exp"])
    def test_array_overrides_interval_and_excludes_mtp(self, tmp_path, monkeypatch, arch):
        meta = {**self._meta(), "architecture": arch, "block_count": 9,
                "nextn_predict_layers": 1, "full_attention_interval": 1,
                "attention.recurrent_layers": [True, False] * 4 + [True]}
        assert self._estimate(tmp_path, monkeypatch, meta) == 4 * (24576 + 524288) * 4

    def test_interval_layout_excludes_mtp(self, tmp_path, monkeypatch):
        meta = {**self._meta(), "block_count": 41, "nextn_predict_layers": 1}
        assert self._estimate(tmp_path, monkeypatch, meta) == 65863680

    def test_qwen35_27b_geometry(self, tmp_path, monkeypatch):
        meta = {**self._meta(), "architecture": "qwen35", "block_count": 64,
                "ssm.inner_size": 6144}
        # 48 * (30720 conv + 786432 delta elements) * 4 = 149.625 MiB.
        assert self._estimate(tmp_path, monkeypatch, meta) == 149.625 * 1024**2

    @pytest.mark.parametrize("key", ["ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.group_count"])
    def test_missing_ssm_key_falls_back(self, tmp_path, monkeypatch, key):
        meta = self._meta()
        del meta[key]
        assert self._estimate(tmp_path, monkeypatch, meta) is None

    def test_other_architecture_is_unsupported(self, tmp_path, monkeypatch):
        assert self._estimate(tmp_path, monkeypatch, {**self._meta(), "architecture": "llama"}) is None


class TestTokenizerFingerprint:
    def _fingerprint(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fields: dict[str, Any],
    ) -> str | None:
        path = tmp_path / "model.gguf"
        path.write_bytes(b"GGUF")
        monkeypatch.setattr(
            "arc_llama.gguf_meta.gguf.GGUFReader",
            lambda _path: _FakeFieldReader(fields),
        )
        return tokenizer_fingerprint(path)

    def test_same_tokenizer_is_stable(self, tmp_path, monkeypatch):
        fields = {
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": ["a", "b", "c"],
            "tokenizer.ggml.bos_token_id": 1,
        }
        first = self._fingerprint(tmp_path, monkeypatch, fields)
        second = self._fingerprint(tmp_path, monkeypatch, fields)
        assert first is not None
        assert first == second

    def test_token_id_change_changes_fingerprint(self, tmp_path, monkeypatch):
        first = self._fingerprint(
            tmp_path,
            monkeypatch,
            {"tokenizer.ggml.tokens": ["a", "b"]},
        )
        second = self._fingerprint(
            tmp_path,
            monkeypatch,
            {"tokenizer.ggml.tokens": ["b", "a"]},
        )
        assert first is not None
        assert first != second

    def test_requires_vocabulary_metadata(self, tmp_path, monkeypatch):
        assert (
            self._fingerprint(
                tmp_path,
                monkeypatch,
                {"tokenizer.ggml.model": "gpt2"},
            )
            is None
        )


class TestReadGgufMeta:
    def test_reads_architecture(self, metadata_ggufs):
        meta = read_gguf_meta(metadata_ggufs["base"])
        assert meta["architecture"] == "qwen35"

    def test_reads_nextn_and_layers(self, metadata_ggufs):
        meta = read_gguf_meta(metadata_ggufs["mtp"])
        assert meta["nextn_predict_layers"] == 1
        assert meta["block_count"] == 65

    def test_reads_hybrid_attention_metadata_and_bool_array(self, tmp_path):
        path = tmp_path / "hybrid.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen35")
        writer.add_uint32("qwen35.full_attention_interval", 4)
        writer.add_uint32("qwen35.nextn_predict_layers", 1)
        writer.add_array("qwen35.attention.recurrent_layers", [True, False])
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        meta = read_gguf_meta(path)
        assert meta["full_attention_interval"] == 4
        assert meta["nextn_predict_layers"] == 1
        assert meta["attention.recurrent_layers"] == [1, 0]

    def test_missing_file_returns_empty(self):
        meta = read_gguf_meta("/nonexistent/file.gguf")
        assert meta == {}

    @pytest.mark.parametrize("pattern", [2, [True, False]])
    def test_reads_swa_metadata(self, tmp_path, pattern):
        path = tmp_path / "swa.gguf"
        writer = gguf.GGUFWriter(str(path), "gemma4")
        key = "gemma4.attention.sliding_window_pattern"
        if isinstance(pattern, list):
            writer.add_array(key, pattern)
        else:
            writer.add_uint32(key, pattern)
        writer.add_uint32("gemma4.attention.key_length_swa", 256)
        writer.add_uint32("gemma4.attention.value_length_swa", 128)
        writer.add_uint32("gemma4.attention.shared_kv_layers", 1)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        meta = read_gguf_meta(path)
        assert meta["attention.sliding_window_pattern"] == pattern
        assert meta["attention.key_length_swa"] == 256
        assert meta["attention.value_length_swa"] == 128
        assert meta["attention.shared_kv_layers"] == 1


class TestKvBytesPerToken:
    def _estimate(self, tmp_path, monkeypatch, meta):
        path = tmp_path / "kv-model.gguf"
        path.write_bytes(b"GGUF")
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: meta)
        return kv_bytes_per_token_f16(path)

    def test_max_attention_layer_f16_geometry(self, tmp_path):
        path = tmp_path / "qwen35moe.gguf"
        writer = gguf.GGUFWriter(str(path), "qwen35moe")
        writer.add_block_count(40)
        writer.add_head_count_kv(2)
        writer.add_key_length(256)
        writer.add_value_length(256)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        assert max_layer_kv_bytes_f16_per_token(path) == 2048

    def test_max_attention_layer_skips_recurrent_and_mtp(self, monkeypatch):
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
            "architecture": "qwen35moe", "block_count": 4, "nextn_predict_layers": 1,
            "attention.recurrent_layers": [True, False, False, False],
            "attention.head_count_kv": [99, 1, 2, 99],
            "attention.key_length": [256, 128, 256, 256],
            "attention.value_length": [256, 128, 256, 256],
        })
        assert max_layer_kv_bytes_f16_per_token("synthetic.gguf") == 2048

    def test_max_attention_layer_uses_derived_head_dimensions(self, monkeypatch):
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: {
            "block_count": 2, "attention.head_count_kv": [1, 2],
            "attention.head_count": 8, "embedding_length": 2048,
        })
        assert max_layer_kv_bytes_f16_per_token("synthetic.gguf") == 2048

    def test_max_attention_layer_unknown_metadata(self):
        assert max_layer_kv_bytes_f16_per_token("/nonexistent.gguf") is None

    @pytest.mark.parametrize(
        "layout",
        [{"attention.recurrent_layers": [1, 1, 1, 0, 1, 1, 1, 0]}, {"full_attention_interval": 4}],
        ids=["recurrent-layers", "full-attention-interval"],
    )
    def test_scalar_heads_count_only_full_attention_layers(self, tmp_path, monkeypatch, layout):
        # qwen4exp: one scalar KV-head count, KV only on every fourth layer.
        meta = {"architecture": "qwen4exp", "block_count": 8, "attention.head_count_kv": 2,
                "attention.key_length": 256, "attention.value_length": 256, **layout}
        assert self._estimate(tmp_path, monkeypatch, meta) == 2 * 2 * (256 + 256) * 2

    def test_scalar_transformer_geometry(self, tmp_path, monkeypatch):
        # 32 layers × 8 KV heads × (128 K + 128 V) × 2-byte f16.
        result = self._estimate(
            tmp_path,
            monkeypatch,
            {
                "block_count": 32,
                "embedding_length": 4096,
                "attention.head_count": 32,
                "attention.head_count_kv": 8,
            },
        )
        assert result == 32 * 8 * (128 + 128) * 2

    def test_hybrid_per_layer_geometry_skips_recurrent_layers(self, tmp_path, monkeypatch):
        result = self._estimate(
            tmp_path,
            monkeypatch,
            {
                "block_count": 4,
                "embedding_length": 2048,
                "attention.head_count": 32,
                "attention.head_count_kv": [0, 8, 0, 8],
            },
        )
        assert result == 2 * 8 * (64 + 64) * 2

    def test_qwen4exp_indexer_adds_k_only_row_per_attention_layer(self, tmp_path, monkeypatch):
        meta = {"architecture": "qwen4exp", "block_count": 8, "attention.head_count_kv": 2,
                "attention.key_length": 256, "attention.value_length": 256,
                "full_attention_interval": 4, "attention.indexer.head_count": 4}
        assert self._estimate(tmp_path, monkeypatch, meta) == 2 * (2 * (256 + 256) + 256) * 2

    def test_explicit_key_and_value_lengths_win(self, tmp_path, monkeypatch):
        result = self._estimate(
            tmp_path,
            monkeypatch,
            {
                "block_count": 2,
                "attention.head_count_kv": 4,
                "attention.key_length": 192,
                "attention.value_length": 128,
            },
        )
        assert result == 2 * 4 * (192 + 128) * 2

    def test_sliding_window_uses_family_fallback(self, tmp_path, monkeypatch):
        result = self._estimate(
            tmp_path,
            monkeypatch,
            {
                "block_count": 2,
                "embedding_length": 2048,
                "attention.head_count": 32,
                "attention.head_count_kv": 8,
                "attention.sliding_window": 4096,
            },
        )
        assert result is None

    def test_qwen35_scalar_heads_count_only_full_attention(self, tmp_path, monkeypatch):
        result = self._estimate(
            tmp_path,
            monkeypatch,
            {
                "architecture": "qwen35",
                "block_count": 65,
                "embedding_length": 5120,
                "attention.head_count": 24,
                "attention.head_count_kv": 4,
                "attention.key_length": 256,
                "attention.value_length": 256,
            },
        )
        assert result == 65536

    def test_qwen35moe_default_attention_interval(self, tmp_path, monkeypatch):
        assert (
            self._estimate(
                tmp_path,
                monkeypatch,
                {
                    "architecture": "qwen35moe",
                    "block_count": 40,
                    "attention.head_count_kv": 2,
                    "attention.key_length": 256,
                    "attention.value_length": 256,
                },
            )
            == 20480
        )

    def test_qwen35_excludes_mtp_layers(self, tmp_path, monkeypatch):
        assert (
            self._estimate(
                tmp_path,
                monkeypatch,
                {
                    "architecture": "qwen35",
                    "block_count": 65,
                    "nextn_predict_layers": 1,
                    "attention.head_count_kv": 4,
                    "full_attention_interval": 4,
                    "attention.key_length": 256,
                    "attention.value_length": 256,
                },
            )
            == 65536
        )

    @pytest.mark.parametrize("architecture", ["qwen35", "qwen35moe", "qwen3next", "qwen4exp"])
    def test_recurrent_array_overrides_interval(self, tmp_path, monkeypatch, architecture):
        assert (
            self._estimate(
                tmp_path,
                monkeypatch,
                {
                    "architecture": architecture,
                    "block_count": 8,
                    "full_attention_interval": 1,
                    "attention.recurrent_layers": [True] * 6 + [False, False],
                    "attention.head_count_kv": 2,
                    "attention.key_length": 256,
                    "attention.value_length": 256,
                },
            )
            == 4096
        )

    def test_mtp_attention_layer_is_excluded(self, tmp_path, monkeypatch):
        assert (
            self._estimate(
                tmp_path,
                monkeypatch,
                {
                    "architecture": "qwen3next",
                    "block_count": 8,
                    "nextn_predict_layers": 1,
                    "attention.recurrent_layers": [True] * 6 + [False, False],
                    "attention.head_count_kv": [0] * 6 + [2, 4],
                    "attention.key_length": 256,
                    "attention.value_length": 256,
                },
            )
            == 2048
        )

    @pytest.mark.parametrize("missing", ["attention.key_length", "attention.value_length"])
    def test_hybrid_requires_explicit_head_lengths(self, tmp_path, monkeypatch, missing):
        meta = {
            "architecture": "qwen35",
            "block_count": 8,
            "embedding_length": 2048,
            "attention.head_count": 16,
            "attention.head_count_kv": 4,
            "attention.key_length": 256,
            "attention.value_length": 256,
        }
        del meta[missing]
        assert self._estimate(tmp_path, monkeypatch, meta) is None

    @pytest.mark.parametrize(
        "overrides",
        [
            {"full_attention_interval": 0},
            {"attention.recurrent_layers": [True]},
            {"nextn_predict_layers": 9},
        ],
    )
    def test_invalid_hybrid_layer_metadata_falls_back(self, tmp_path, monkeypatch, overrides):
        assert (
            self._estimate(
                tmp_path,
                monkeypatch,
                {
                    "architecture": "qwen35",
                    "block_count": 8,
                    "attention.head_count_kv": 4,
                    "attention.key_length": 256,
                    "attention.value_length": 256,
                    **overrides,
                },
            )
            is None
        )

    def test_incomplete_geometry_uses_family_fallback(self, tmp_path, monkeypatch):
        assert self._estimate(tmp_path, monkeypatch, {"block_count": 32}) is None


class TestKvBytesAtContext:
    def _estimate(self, tmp_path, monkeypatch, meta, ctx=32768, n_ubatch=512, n_seq=1):
        path = tmp_path / "swa-model.gguf"
        path.write_bytes(b"GGUF")
        monkeypatch.setattr("arc_llama.gguf_meta.read_gguf_meta", lambda _path: meta)
        return kv_bytes_f16_at_ctx(path, ctx, n_ubatch, n_seq)

    def _gemma3(self):
        return {
            "architecture": "gemma3", "block_count": 34,
            "attention.head_count_kv": 4,
            "attention.key_length": 256, "attention.value_length": 256,
            "attention.sliding_window": 1024,
        }

    def test_gemma3_default_pattern(self, tmp_path, monkeypatch):
        assert self._estimate(tmp_path, monkeypatch, self._gemma3()) == 814 * 1024**2

    def test_gemma4_per_layer_heads_and_swa_dimensions(self, tmp_path, monkeypatch):
        pattern = [i % 6 != 5 for i in range(30)]
        meta = {
            "architecture": "gemma4", "block_count": 30,
            "attention.sliding_window_pattern": pattern,
            "attention.head_count_kv": [8 if swa else 2 for swa in pattern],
            "attention.key_length": 512, "attention.value_length": 512,
            "attention.key_length_swa": 256, "attention.value_length_swa": 256,
            "attention.sliding_window": 1024,
        }
        assert self._estimate(tmp_path, monkeypatch, meta) == 940 * 1024**2

    def test_gemma4_swa_window_is_per_parallel_sequence(self, tmp_path, monkeypatch):
        # B60, b12243: -c 32768 -ub 4096 --parallel 2 allocated 2 x 5120 SWA
        # cells (2000 MiB) plus 640 MiB of full-attention KV.
        pattern = [i % 6 != 5 for i in range(30)]
        meta = {
            "architecture": "gemma4", "block_count": 30,
            "attention.sliding_window_pattern": pattern,
            "attention.head_count_kv": [8 if swa else 2 for swa in pattern],
            "attention.key_length": 512, "attention.value_length": 512,
            "attention.key_length_swa": 256, "attention.value_length_swa": 256,
            "attention.sliding_window": 1024,
        }
        assert self._estimate(tmp_path, monkeypatch, meta, n_ubatch=4096) == 1640 * 1024**2
        assert self._estimate(tmp_path, monkeypatch, meta, n_ubatch=4096, n_seq=2) == (
            2640 * 1024**2
        )

    def test_gpt_oss_default_pattern(self, tmp_path, monkeypatch):
        meta = {
            "architecture": "gpt-oss", "block_count": 24,
            "attention.head_count_kv": 8,
            "attention.key_length": 64, "attention.value_length": 64,
            "attention.sliding_window": 128,
        }
        assert self._estimate(tmp_path, monkeypatch, meta) == 786 * 1024**2

    def test_small_context_caps_swa_before_padding(self, tmp_path, monkeypatch):
        assert self._estimate(tmp_path, monkeypatch, self._gemma3(), ctx=1024) == 136 * 1024**2
        assert self._estimate(tmp_path, monkeypatch, self._gemma3(), ctx=257) == (
            5 * 257 + 29 * 512
        ) * 4096

    @pytest.mark.parametrize("pattern, expected_mib", [(2, 2278), (0, 204), (1, 4352)])
    def test_uint_pattern_overrides_default(self, tmp_path, monkeypatch, pattern, expected_mib):
        meta = {**self._gemma3(), "attention.sliding_window_pattern": pattern}
        assert self._estimate(tmp_path, monkeypatch, meta) == expected_mib * 1024**2

    def test_ubatch_changes_swa_cells(self, tmp_path, monkeypatch):
        assert self._estimate(tmp_path, monkeypatch, self._gemma3(), n_ubatch=1024) == 872 * 1024**2

    def test_muse_glimmer_array_int_and_default_patterns(self, tmp_path, monkeypatch):
        pattern = [i % 4 != 3 for i in range(52)]
        base = {
            "architecture": "muse-glimmer", "block_count": 52,
            "attention.head_count_kv": 2,
            "attention.key_length": 128, "attention.value_length": 128,
            "attention.sliding_window": 2048,
        }
        expected_32k = (13 * 32768 + 39 * 2560) * 1024
        expected_128k = (13 * 131072 + 39 * 2560) * 1024
        expected_128k_p2 = (13 * 131072 + 39 * 5120) * 1024
        for meta in (
            base,
            {**base, "attention.sliding_window_pattern": 4},
            {**base, "attention.sliding_window_pattern": pattern},
        ):
            assert self._estimate(tmp_path, monkeypatch, meta, ctx=32768) == expected_32k
            assert self._estimate(tmp_path, monkeypatch, meta, ctx=131072) == expected_128k
            assert self._estimate(tmp_path, monkeypatch, meta, ctx=131072, n_seq=2) == expected_128k_p2

    def test_flint_array_pattern_and_missing_returns_none(self, tmp_path, monkeypatch):
        full_layers = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48}
        pattern = [i not in full_layers for i in range(49)]
        base = {
            "architecture": "flint", "block_count": 49,
            "attention.head_count_kv": 4,
            "attention.key_length": 128, "attention.value_length": 128,
            "attention.sliding_window": 513,
        }
        meta = {**base, "attention.sliding_window_pattern": pattern}
        assert self._estimate(tmp_path, monkeypatch, meta, ctx=32768) == (
            14 * 32768 + 35 * 1280
        ) * 2048
        assert self._estimate(tmp_path, monkeypatch, meta, ctx=131072) == (
            14 * 131072 + 35 * 1280
        ) * 2048
        assert self._estimate(tmp_path, monkeypatch, meta, ctx=131072, n_seq=2) == (
            14 * 131072 + 35 * 2560
        ) * 2048
        assert self._estimate(tmp_path, monkeypatch, base, ctx=32768) is None

    def test_shared_kv_is_unsupported(self, tmp_path, monkeypatch):
        meta = {**self._gemma3(), "attention.shared_kv_layers": 1}
        assert self._estimate(tmp_path, monkeypatch, meta) is None

    @pytest.mark.parametrize("missing", [
        "block_count", "attention.head_count_kv", "attention.key_length",
        "attention.value_length", "attention.sliding_window",
    ])
    def test_incomplete_swa_geometry_falls_back(self, tmp_path, monkeypatch, missing):
        meta = self._gemma3()
        del meta[missing]
        assert self._estimate(tmp_path, monkeypatch, meta) is None

    def test_gemma4_requires_its_pattern_and_swa_lengths(self, tmp_path, monkeypatch):
        meta = {**self._gemma3(), "architecture": "gemma4"}
        assert self._estimate(tmp_path, monkeypatch, meta) is None
        meta["attention.sliding_window_pattern"] = [True] * 34
        assert self._estimate(tmp_path, monkeypatch, meta) is None

    def test_plain_transformer_is_per_token_times_context(self, tmp_path, monkeypatch):
        meta = {
            "architecture": "llama", "block_count": 32,
            "attention.head_count_kv": 8,
            "attention.key_length": 128, "attention.value_length": 128,
        }
        assert self._estimate(tmp_path, monkeypatch, meta) == 32 * 8 * 256 * 2 * 32768


class TestMtpDetection:
    def test_base_qwen_has_no_mtp(self, metadata_ggufs):
        assert has_mtp_heads(metadata_ggufs["base"]) is False

    def test_mtp_qwen_has_mtp(self, metadata_ggufs):
        assert has_mtp_heads(metadata_ggufs["mtp"]) is True

    def test_missing_file_is_false(self):
        assert has_mtp_heads("/nonexistent.gguf") is False


class TestHybridSsmDetection:
    def test_qwen_is_hybrid_ssm(self, metadata_ggufs):
        assert is_hybrid_ssm(metadata_ggufs["base"]) is True
        assert is_hybrid_ssm(metadata_ggufs["mtp"]) is True

    def test_missing_file_is_false(self):
        assert is_hybrid_ssm("/nonexistent.gguf") is False


class TestMtpInfo:
    def test_summary_keys(self, metadata_ggufs):
        info = mtp_info(metadata_ggufs["mtp"])
        assert info["has_mtp_heads"] is True
        assert info["is_hybrid_ssm"] is True
        assert info["nextn_predict_layers"] == 1


class TestTrainedContextLength:
    def test_missing_file_returns_none(self):
        assert trained_context_length("/nonexistent.gguf") is None

    def test_reads_arch_specific_context_length(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2", "qwen2.context_length": 32768},
        )
        assert trained_context_length("/fake.gguf") == 32768

    def test_falls_back_to_bare_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2", "context_length": 32768},
        )
        assert trained_context_length("/fake.gguf") == 32768

    def test_returns_none_when_unknown(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2"},
        )
        assert trained_context_length("/fake.gguf") is None

    def test_ignores_non_positive_values(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2", "qwen2.context_length": 0},
        )
        assert trained_context_length("/fake.gguf") is None


class TestMoeDetection:
    def test_missing_file_is_not_moe(self):
        assert is_moe("/nonexistent.gguf") is False
        assert expert_count("/nonexistent.gguf") is None

    def test_detects_moe_from_architecture_prefix(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2moe"},
        )
        assert is_moe("/fake.gguf") is True

    def test_expert_count_reads_arch_specific_key(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "qwen2moe", "qwen2moe.expert_count": 64},
        )
        assert expert_count("/fake.gguf") == 64

    def test_expert_count_falls_back_to_generic_keys(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "llama4", "expert_count": 16},
        )
        assert expert_count("/fake.gguf") == 16

    def test_expert_count_returns_none_when_unknown(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta",
            lambda _path: {"architecture": "llama"},
        )
        assert expert_count("/fake.gguf") is None

    def test_dense_qwen_is_not_moe(self, metadata_ggufs):
        # Regression guard: qwen35 (dense) must not be misdetected as MoE.
        assert is_moe(metadata_ggufs["base"]) is False
        assert expert_count(metadata_ggufs["base"]) is None

    def test_gemma_moe_detected_via_expert_count_not_arch_prefix(self, metadata_ggufs):
        # gemma4 is deliberately excluded from _MOE_ARCH_PREFIXES since dense
        # and MoE Gemma-4 GGUFs share the same architecture string -- this
        # must be detected via the expert_count metadata field instead.
        meta = read_gguf_meta(metadata_ggufs["gemma_moe"])
        assert meta["architecture"] == "gemma4"
        assert is_moe(metadata_ggufs["gemma_moe"]) is True
        assert expert_count(metadata_ggufs["gemma_moe"]) == 128

    def test_qwen3_coder_moe_detected_via_arch_prefix(self, metadata_ggufs):
        meta = read_gguf_meta(metadata_ggufs["qwen_moe"])
        assert meta["architecture"] == "qwen3moe"
        assert is_moe(metadata_ggufs["qwen_moe"]) is True
        assert expert_count(metadata_ggufs["qwen_moe"]) == 128


# ---------------------------------------------------------------------------
# MoE expert offload accounting (--n-cpu-moe N = N layers of expert tensors)
# ---------------------------------------------------------------------------


def _patch_reader(monkeypatch: pytest.MonkeyPatch, tensors, arch: str = "qwen3moe"):
    monkeypatch.setattr(
        "arc_llama.gguf_meta.gguf.GGUFReader",
        lambda _path: _FakeReader(tensors, arch),
    )


def _moe_tensors() -> list[_FakeTensor]:
    return [
        _FakeTensor("token_embd.weight", 1000),
        _FakeTensor("blk.0.attn_q.weight", 500),
        _FakeTensor("blk.0.ffn_up_exps.weight", 300),
        _FakeTensor("blk.0.ffn_down_exps.weight", 300),
        _FakeTensor("blk.0.ffn_up_shexp.weight", 200),  # shared expert: stays on GPU
        _FakeTensor("blk.0.ffn_gate_inp.weight", 50),  # router gate: stays on GPU
        _FakeTensor("blk.1.ffn_gate_exps.weight", 400),
        _FakeTensor("blk.1.ffn_up_exps.weight", 400),
        _FakeTensor("blk.1.ffn_down_exps.weight", 400),
    ]


def _fused_moe_tensors() -> list[_FakeTensor]:
    """Real tensor names from gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf.

    Gemma fuses the gate and up projections into a single `ffn_gate_up_exps`
    tensor. An enumerated {gate,up,down}_exps pattern misses it and counts
    only the down projection, which under-reported expert bytes by ~2.7x on
    real hardware.
    """
    return [
        _FakeTensor("token_embd.weight", 1000),
        _FakeTensor("blk.0.attn_q.weight", 100),
        _FakeTensor("blk.0.ffn_gate_up_exps.weight", 800),  # fused: must count
        _FakeTensor("blk.0.ffn_down_exps.weight", 400),
        _FakeTensor("blk.0.ffn_down_exps.scale", 20),  # quant metadata: counts
        _FakeTensor("blk.0.ffn_gate_inp.weight", 30),  # router: excluded
        _FakeTensor("blk.0.ffn_up_shexp.weight", 60),  # shared expert: excluded
    ]


class TestHostOnlyInputTensors:
    """llama.cpp keeps per_layer_token_embd in host RAM; in Qwen4-35B-A3B it is 11 GB."""

    TENSORS = [
        _FakeTensor("token_embd.weight", 1000),
        _FakeTensor("per_layer_token_embd.weight", 50_000),
        _FakeTensor("blk.0.ffn_up_exps.weight", 300),
    ]

    def test_scan_leaves_the_table_out(self, tmp_path, monkeypatch):
        f = tmp_path / "qwen4.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, self.TENSORS, arch="qwen4exp")
        assert scan_weight_tensors(f) == (1300, {0: 300})

    def test_an_old_override_for_it_is_valid_but_saves_nothing(self):
        table = {t.name: t.n_bytes for t in self.TENSORS}
        assert validate_override_patterns(table, ["per_layer_token_embd"]) == (True, "")
        assert override_tensor_saved_bytes(table, ["per_layer_token_embd"]) == 0

    def test_weight_bytes_scan_only_models_with_per_layer_inputs(self, tmp_path, monkeypatch):
        f = tmp_path / "qwen4.gguf"
        f.write_bytes(b"x" * 64_000)
        _patch_reader(monkeypatch, self.TENSORS, arch="qwen4exp")
        assert gguf_weight_bytes(f) == 64_000
        monkeypatch.setattr(
            "arc_llama.gguf_meta.read_gguf_meta", lambda _p: {"embedding_length_per_layer_input": 128}
        )
        assert gguf_weight_bytes(f) == 1300


class TestFusedExpertProjections:
    def test_fused_gate_up_tensor_is_counted(self, tmp_path, monkeypatch):
        f = tmp_path / "gemma.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, _fused_moe_tensors(), arch="gemma3moe")
        _total, by_layer = scan_weight_tensors(f)
        # 800 (fused gate+up) + 400 (down) + 20 (scale); router and shexp excluded.
        assert by_layer == {0: 1220}

    def test_unfused_layout_still_counted(self, tmp_path, monkeypatch):
        f = tmp_path / "qwen.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, _moe_tensors())
        _total, by_layer = scan_weight_tensors(f)
        assert by_layer == {0: 600, 1: 1200}

    def test_implausibly_small_expert_share_warns(self, tmp_path, monkeypatch, caplog):
        """The guard that would have caught the fused-projection bug."""
        f = tmp_path / "odd.gguf"
        f.write_bytes(b"x")
        tensors = [
            _FakeTensor("token_embd.weight", 9000),
            _FakeTensor("blk.0.ffn_down_exps.weight", 100),
            _FakeTensor("blk.0.ffn_someNewFusion.weight", 900),
        ]
        _patch_reader(monkeypatch, tensors)
        with caplog.at_level("WARNING"):
            scan_weight_tensors(f)
        assert "implausibly low" in caplog.text

    def test_scan_is_parsed_once_per_file_and_hands_out_copies(self, tmp_path, monkeypatch):
        f = tmp_path / "cached.gguf"
        f.write_bytes(b"x")
        reads = []
        monkeypatch.setattr(
            "arc_llama.gguf_meta.gguf.GGUFReader",
            lambda path: reads.append(path) or _FakeReader(_moe_tensors(), "qwen3moe"),
        )
        _total, by_layer = scan_weight_tensors(f)
        by_layer.clear()
        assert scan_weight_tensors(f)[1] == {0: 600, 1: 1200}
        assert len(reads) == 1
        f.write_bytes(b"xy")  # a changed file is parsed again
        scan_weight_tensors(f)
        assert len(reads) == 2

    def test_weight_cache_refreshes_for_a_same_size_file_replacement(self, tmp_path, monkeypatch):
        import os

        path = tmp_path / "weights.gguf"
        path.write_bytes(b"first")
        os.utime(path, (1700000000, 1700000000))
        reads = []

        def reader(filename):
            contents = Path(filename).read_bytes()
            reads.append(contents)
            size = 100 if contents == b"first" else 200
            return _FakeReader([_FakeTensor("blk.0.ffn_up_exps.weight", size)], "qwen3moe")

        monkeypatch.setattr("arc_llama.gguf_meta.gguf.GGUFReader", reader)
        assert scan_weight_tensors(path) == (100, {0: 100})
        path.write_bytes(b"other")
        os.utime(path, (1700000002, 1700000002))
        assert scan_weight_tensors(path) == (200, {0: 200})
        assert reads == [b"first", b"other"]
        path.unlink()
        assert scan_weight_tensors(path) is None

    def test_healthy_moe_does_not_warn(self, tmp_path, monkeypatch, caplog):
        f = tmp_path / "gemma.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, _fused_moe_tensors(), arch="gemma3moe")
        with caplog.at_level("WARNING"):
            scan_weight_tensors(f)
        assert "implausibly low" not in caplog.text


class TestOffloadAccounting:
    def test_scan_returns_total_and_per_layer_experts(self, tmp_path, monkeypatch):
        f = tmp_path / "m.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, _moe_tensors())
        total, by_layer = scan_weight_tensors(f)
        assert total == 1000 + 500 + 300 + 300 + 200 + 50 + 400 * 3
        assert by_layer == {0: 600, 1: 1200}

    def test_estimate_subtracts_offloaded_layers(self, tmp_path, monkeypatch):
        f = tmp_path / "m.gguf"
        f.write_bytes(b"x")
        _patch_reader(monkeypatch, _moe_tensors())
        total = 1000 + 500 + 300 + 300 + 200 + 50 + 400 * 3
        assert estimate_weight_vram_bytes(f) == total
        assert estimate_weight_vram_bytes(f, n_cpu_moe=0) == total
        # N=1 offloads layer 0's routed experts only (600), not the shared
        # expert (200) and not the router gate (50).
        assert estimate_weight_vram_bytes(f, n_cpu_moe=1) == total - 600
        assert estimate_weight_vram_bytes(f, n_cpu_moe=2) == total - 600 - 1200
        # N beyond the layer count offloads everything MoE.
        assert estimate_weight_vram_bytes(f, n_cpu_moe=99) == total - 600 - 1200

    def test_dense_model_with_offload_flag_is_unchanged(self, tmp_path, monkeypatch):
        """A non-MoE model has no expert tensors; the flag is inert and the
        full-weight count is correct (byte-for-byte unchanged)."""
        f = tmp_path / "m.gguf"
        f.write_bytes(b"x")
        _patch_reader(
            monkeypatch,
            [_FakeTensor("token_embd.weight", 1000), _FakeTensor("blk.0.ffn_up.weight", 500)],
            arch="llama",
        )
        assert estimate_weight_vram_bytes(f, n_cpu_moe=4) == 1500

    def test_moe_without_recognisable_expert_tensors_returns_none(self, tmp_path, monkeypatch):
        """MoE arch but tensor names we don't recognise: the offloaded bytes
        are unknown, so the estimate must be None — callers must not fall
        back to counting full weights and refusing the load."""
        f = tmp_path / "m.gguf"
        f.write_bytes(b"x")
        _patch_reader(
            monkeypatch,
            [_FakeTensor("token_embd.weight", 1000), _FakeTensor("blk.0.moe_stuff.weight", 500)],
            arch="qwen3moe",
        )
        assert estimate_weight_vram_bytes(f, n_cpu_moe=4) is None
        # Without offload requested the full count is still fine.
        assert estimate_weight_vram_bytes(f) == 1500

    def test_unreadable_file_returns_none(self):
        assert estimate_weight_vram_bytes("/nonexistent.gguf", n_cpu_moe=4) is None
        assert scan_weight_tensors("/nonexistent.gguf") is None
        assert expert_tensor_bytes_by_layer("/nonexistent.gguf") is None


def test_metadata_cache_reuses_reader_refreshes_and_isolates_mutations(tmp_path, monkeypatch):
    path = tmp_path / "cached.gguf"
    path.write_bytes(b"first")
    calls = []

    def reader(p):
        calls.append(p)
        return _FakeFieldReader(
            {
                gguf.Keys.General.ARCHITECTURE: "test",
                "test.block_count": 2,
                "test.attention.head_count_kv": [1, 2],
            }
        )

    monkeypatch.setattr(gguf, "GGUFReader", reader)
    first = read_gguf_meta(path)
    first["architecture"] = "changed"
    first["attention.head_count_kv"][0] = 99
    assert read_gguf_meta(path)["architecture"] == "test"
    assert read_gguf_meta(path)["attention.head_count_kv"] == [1, 2]
    assert len(calls) == 1
    path.write_bytes(b"replaced model contents")
    assert read_gguf_meta(path)["block_count"] == 2
    assert len(calls) == 2
    path.unlink()
    assert read_gguf_meta(path) == {}


# ---------------------------------------------------------------------------
# Hostile headers: declared lengths larger than the file must be rejected
# before gguf-py allocates for them.
# ---------------------------------------------------------------------------

def _header(n_tensors: int, kvs: bytes, n_kv: int = 1) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv) + kvs


def _key(name: str) -> bytes:
    return struct.pack("<Q", len(name)) + name.encode()


@pytest.mark.parametrize(
    "data",
    [
        _header(0, _key("a") + struct.pack("<IIQ", 9, 0, 2**32)),  # u8 array of 2**32
        _header(0, _key("a") + struct.pack("<IIQ", 9, 0, 2**64 - 1)),
        _header(0, _key("a") + struct.pack("<IIQ", 9, 8, 2**40)),  # string array
        _header(0, _key("a") + struct.pack("<IQ", 8, 2**40)),  # huge string
        _header(0, struct.pack("<Q", 2**50)),  # huge key
        _header(0, b"", n_kv=2**40),
        _header(2**40, _key("a") + struct.pack("<II", 4, 7)),  # tensor count
        _header(0, _key("a") + struct.pack("<I", 99) + b"\0" * 8),  # unknown type
    ],
    ids=["u8-array-2^32", "u8-array-u64max", "string-array", "string", "key", "kv-count", "tensor-count", "type"],
)
def test_hostile_header_rejected_quickly(tmp_path, data):
    path = tmp_path / "hostile.gguf"
    path.write_bytes(data)
    started = time.monotonic()
    with pytest.raises(ValueError):
        check_gguf_header(path)
    assert time.monotonic() - started < 1.0
    assert read_gguf_meta(path) == {}


def test_real_gguf_passes_header_check(tmp_path):
    path = tmp_path / "valid.gguf"
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_block_count(2)
    writer.add_context_length(4096)
    writer.add_array("tokenizer.ggml.tokens", ["a", "b", "c"])
    writer.add_tensor("w", np.zeros((4,), dtype="float32"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    check_gguf_header(path)
    meta = read_gguf_meta(path)
    assert meta["architecture"] == "llama" and meta["context_length"] == 4096


def test_non_gguf_file_is_left_to_the_reader(tmp_path):
    path = tmp_path / "junk.gguf"
    path.write_bytes(b"not a model at all, just text" * 4)
    check_gguf_header(path)
    assert read_gguf_meta(path) == {}


# ---------------------------------------------------------------------------
# Light header reader: the load path must not build a GGUFReader, whose
# per-string numpy parsing of a large tokenizer took ~9 s per file.
# ---------------------------------------------------------------------------

def _write_real_gguf(path: Path, *, vocab: int = 3, layers: int = 2) -> Path:
    writer = gguf.GGUFWriter(str(path), "qwen3moe")
    writer.add_block_count(layers)
    writer.add_context_length(8192)
    writer.add_embedding_length(64)
    writer.add_head_count(4)
    writer.add_head_count_kv([0, 2] if layers == 2 else 2)
    writer.add_expert_count(8)
    writer.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)])
    writer.add_array("tokenizer.ggml.token_type", [1] * vocab)
    writer.add_tensor("token_embd.weight", np.zeros((4, 8), dtype="float32"))
    writer.add_tensor("blk.0.attn_q.weight", np.zeros((8, 8), dtype="float16"))
    q8 = np.zeros((1, 68), dtype=np.uint8)  # one row of 64 values = two Q8_0 blocks of 34 bytes
    writer.add_tensor("blk.1.ffn_up_exps.weight", q8, raw_shape=(1, 68), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _full_reader_results(path: Path) -> tuple[dict[str, Any], dict[str, int]]:
    from arc_llama import gguf_meta as gm

    original = gm._read_gguf_light

    def fail(_path):
        raise ValueError("forced fallback")

    gm._read_gguf_light = fail
    try:
        meta = gm._read_gguf_meta(path)
    finally:
        gm._read_gguf_light = original
    tensors = {t.name: int(t.n_bytes) for t in gguf.GGUFReader(path).tensors}
    return meta, tensors


def test_light_reader_matches_gguf_reader(tmp_path):
    from arc_llama import gguf_meta as gm

    path = _write_real_gguf(tmp_path / "real.gguf")
    full_meta, full_tensors = _full_reader_results(path)
    light = gm._read_gguf_light(path)
    assert gm._read_gguf_meta(path) == full_meta
    assert full_meta["attention.head_count_kv"] == [0, 2] and full_meta["expert_count"] == 8
    assert {t.name: t.n_bytes for t in light.tensors} == full_tensors
    assert full_tensors["blk.1.ffn_up_exps.weight"] == 68  # Q8_0: 2 blocks x 34 bytes


def test_light_reader_skips_tokenizer_and_never_builds_gguf_reader(tmp_path, monkeypatch):
    from arc_llama import gguf_meta as gm

    path = _write_real_gguf(tmp_path / "big-vocab.gguf", vocab=gm._LIGHT_ARRAY_LIMIT + 10)

    def no_full_reader(_path):
        raise AssertionError("GGUFReader must not run on the load path")

    monkeypatch.setattr(gguf, "GGUFReader", no_full_reader)
    light = gm._read_gguf_light(path)
    assert "tokenizer.ggml.tokens" not in light.fields
    assert "tokenizer.ggml.token_type" not in light.fields
    assert read_gguf_meta(path)["block_count"] == 2
    total, by_layer = scan_weight_tensors(path)
    assert by_layer == {1: 68} and total == 4 * 8 * 4 + 8 * 8 * 2 + 68


def test_load_path_reads_are_cached_until_the_file_changes(tmp_path, monkeypatch):
    import os

    from arc_llama import gguf_meta as gm

    path = _write_real_gguf(tmp_path / "cache.gguf")
    os.utime(path, (1700000000, 1700000000))
    reads: list[Path] = []
    real_light = gm._read_gguf_light

    def counting_light(p):
        reads.append(Path(p))
        return real_light(p)

    monkeypatch.setattr(gm, "_read_gguf_light", counting_light)
    first_meta = read_gguf_meta(path)
    first_scan = scan_weight_tensors(path)
    after_first = len(reads)
    assert after_first == 2  # one metadata read, one tensor scan

    # Same path, size and mtime: both come from the cache.
    assert read_gguf_meta(path) == first_meta
    assert scan_weight_tensors(path) == first_scan
    assert len(reads) == after_first

    # Same contents and size, newer mtime: both are read again.
    os.utime(path, (1700000005, 1700000005))
    assert read_gguf_meta(path) == first_meta
    assert scan_weight_tensors(path) == first_scan
    assert len(reads) == after_first + 2


def test_gguf_reader_is_the_fallback_when_the_light_read_fails(tmp_path, monkeypatch):
    from arc_llama import gguf_meta as gm

    path = _write_real_gguf(tmp_path / "fallback.gguf")
    expected_meta, expected_tensors = _full_reader_results(path)

    def broken(_path):
        raise ValueError("unsupported layout")

    monkeypatch.setattr(gm, "_read_gguf_light", broken)
    assert read_gguf_meta(path) == expected_meta
    assert scan_weight_tensors(path) == (sum(expected_tensors.values()), {1: 68})
