"""Tests for MD03: remote GGUF header parsing, MoE offload badge, and host-only table subtraction."""

from __future__ import annotations

import struct
from types import SimpleNamespace
from unittest.mock import patch

from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.discover import dynamic_entry, pick_option
from arc_llama.gguf_meta import (
    parse_gguf_header_prefix,
    remote_header_weight_summary,
)
from arc_llama.model_library import (
    QuantOption,
    fetch_remote_header_summary,
    fit_badge,
    group_repo_files,
    repo_options,
)
from arc_llama.recipes import KVCacheType


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_u32(key: str, val: int) -> bytes:
    return _gguf_str(key) + struct.pack("<II", 4, val)


def _kv_str(key: str, val: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", 8) + _gguf_str(val)


def _tensor(name: str, dims: tuple[int, ...], raw_type: int = 0) -> bytes:
    # raw_type=0 is F32 (4 bytes/element, block_size=1)
    return (
        _gguf_str(name)
        + struct.pack("<I", len(dims))
        + struct.pack(f"<{len(dims)}Q", *dims)
        + struct.pack("<IQ", raw_type, 0)
    )


def _build_gguf(kvs: list[bytes], tensors: list[bytes]) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(tensors)


def test_parse_prefix_handles_dense_moe_and_truncated_tokenizer() -> None:
    dense = _build_gguf(
        [
            _kv_str("general.architecture", "llama"),
            _kv_u32("llama.block_count", 32),
            _kv_u32("llama.attention.head_count_kv", 8),
            _kv_u32("llama.attention.key_length", 128),
            _kv_u32("llama.attention.value_length", 128),
        ],
        [_tensor("blk.0.attn_q.weight", (1024, 1024))],
    )
    summary = remote_header_weight_summary(dense)
    assert summary is not None
    assert summary["architecture"] == "llama"
    assert summary["is_moe"] is False
    assert summary["has_per_layer_embd"] is False
    assert summary["complete_tensors"] is True
    assert summary["host_only_bytes"] == 0

    # Truncated mid-tensor-table still yields KV metadata and sets needs_more_bytes.
    trunc = dense[:-10]
    parsed = parse_gguf_header_prefix(trunc)
    assert parsed["meta"]["architecture"] == "llama"
    assert parsed["complete_tensors"] is False
    assert parsed["needs_more_bytes"] is True


def test_moe_on_12gb_shows_offload_when_ram_allows_and_too_big_otherwise() -> None:
    moe_header = _build_gguf(
        [
            _kv_str("general.architecture", "qwen3moe"),
            _kv_u32("qwen3moe.block_count", 2),
            _kv_u32("qwen3moe.expert_count", 64),
            _kv_u32("qwen3moe.attention.head_count_kv", 4),
            _kv_u32("qwen3moe.attention.key_length", 128),
            _kv_u32("qwen3moe.attention.value_length", 128),
        ],
        [
            # ~16 GiB of routed experts so partial offload covers the 12 GB overflow.
            _tensor("blk.0.ffn_gate_exps.weight", (2048, 2048, 512), raw_type=0),
            _tensor("blk.1.ffn_gate_exps.weight", (2048, 2048, 512), raw_type=0),
        ],
    )
    summary = remote_header_weight_summary(moe_header)
    assert summary is not None and summary["is_moe"] is True

    # 20 GB MoE on a 12 GB card: enough RAM -> offload; low RAM -> too_big.
    assert fit_badge(20000, 12288, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=32768) == "offload"
    assert fit_badge(20000, 12288, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=10240) == "too_big"
    # Without header summary (dense/unknown fallback), remains too_big.
    assert fit_badge(20000, 12288, KVCacheType.Q8_0, header_summary=None, system_ram_mib=65536) == "too_big"

    # Discover pick_option prefers offload over unknown and does not drop it.
    opts = [
        QuantOption("m-Q4_K_M.gguf", "Q4_K_M", 20000, 1, "offload", 21500),
    ]
    assert pick_option(opts) == opts[0]


def test_qwen4_per_layer_embedding_subtracted_after_extended_read() -> None:
    # Add a large string array (>262 KB) so the first 256 KB read truncates before tensors.
    pad_str = _kv_str("tokenizer.pad", "x" * 300_000)
    header = _build_gguf(
        [
            _kv_str("general.architecture", "qwen4exp"),
            _kv_u32("qwen4exp.block_count", 2),
            _kv_u32("qwen4exp.expert_count", 64),
            _kv_u32("qwen4exp.embedding_length_per_layer_input", 256),
            _kv_u32("qwen4exp.attention.head_count_kv", 4),
            _kv_u32("qwen4exp.attention.key_length", 128),
            _kv_u32("qwen4exp.attention.value_length", 128),
            pad_str,
        ],
        [
            # 11 GiB host-only per_layer_token_embd (F32 = 4 bytes/elem)
            _tensor("per_layer_token_embd.weight", (1024, 1024, 2816), raw_type=0),
            _tensor("blk.0.ffn_gate_exps.weight", (1024, 1024, 256), raw_type=0),
        ],
    )
    calls: list[int] = []

    def fake_fetch(_repo: str, _file: str, _rev: str, max_bytes: int) -> bytes:
        calls.append(max_bytes)
        return header[:max_bytes]

    summary = fetch_remote_header_summary("org/qwen4", "qwen4-UD-IQ4_XS.gguf", "abc123", fetch_fn=fake_fetch)
    assert calls == [262_144, 32 * 1024 * 1024]
    assert summary is not None
    assert summary["has_per_layer_embd"] is True
    assert summary["complete_tensors"] is True
    assert summary["host_only_bytes"] == 11 * 1024 * 1024 * 1024

    # 30 GB total file with 11 GB host-only table -> ~19 GB on GPU -> fits on 24 GB card!
    badge = fit_badge(30720, 24576, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=32768)
    assert badge in ("fits", "tight")


def test_unreadable_header_falls_back_to_file_size_estimate() -> None:
    def boom(*_args: object) -> bytes:
        raise OSError("network down")

    assert fetch_remote_header_summary("org/m", "m-Q4_K_M.gguf", "deadbeef", fetch_fn=boom) is None

    fake_api = SimpleNamespace(
        model_info=lambda *_a, **_kw: SimpleNamespace(
            sha="rev1",
            siblings=[SimpleNamespace(rfilename="m-Q4_K_M.gguf", size=20000 * 1_048_576)],
        )
    )
    data = repo_options(
        "org/m",
        12288,
        api=fake_api,
        system_ram_mib=32768,
        header_fn=lambda *_a: None,
    )
    assert data["options"][0]["fit"] == "too_big"


def test_dynamic_entry_keeps_offloadable_moe_model() -> None:
    moe_summary = {
        "architecture": "qwen3moe",
        "block_count": 2,
        "meta": {"architecture": "qwen3moe", "block_count": 2},
        "is_moe": True,
        "expert_count": 64,
        "has_per_layer_embd": False,
        "host_only_bytes": 0,
        "tensor_total_bytes": 20000 * 1_048_576,
        "expert_by_layer": {0: 15000 * 1_048_576},
        "expert_bytes": 15000 * 1_048_576,
        "complete_tensors": True,
        "needs_more_bytes": False,
    }
    fake_api = SimpleNamespace(
        model_info=lambda *_a, **_kw: SimpleNamespace(
            id="unsloth/MoE-35B-GGUF",
            sha="rev1",
            siblings=[SimpleNamespace(rfilename="MoE-35B-Q4_K_M.gguf", size=20000 * 1_048_576)],
            downloads=100,
            likes=10,
            tags=["gguf"],
        )
    )
    meta = SimpleNamespace(id="unsloth/MoE-35B-GGUF", trending_score=5.0)
    entry = dynamic_entry(
        meta,
        12288,
        KVCacheType.Q8_0,
        api=fake_api,
        system_ram_mib=32768,
        header_fn=lambda *_a: moe_summary,
    )
    assert entry is not None
    assert entry["pick"]["fit"] == "offload"


def test_group_repo_files_uses_header_summary_per_option() -> None:
    options, _ = group_repo_files(
        [("qwen4-Q4_K_M.gguf", 30000 * 1_048_576)],
        24576,
        KVCacheType.Q8_0,
        system_ram_mib=32768,
        header_summaries={
            "qwen4-Q4_K_M.gguf": {
                "architecture": "qwen4exp",
                "meta": {},
                "is_moe": True,
                "has_per_layer_embd": True,
                "host_only_bytes": 11000 * 1_048_576,
                "expert_bytes": 15000 * 1_048_576,
                "complete_tensors": True,
            }
        },
    )
    assert options[0].fit in ("fits", "tight")
    assert options[0].need_mb < 22000


def test_cli_models_context_uses_gguf_weight_bytes_for_host_only_table(tmp_path) -> None:
    import json

    from click.testing import CliRunner

    from arc_llama.cli import cli

    model_file = tmp_path / "qwen4.gguf"
    model_file.write_bytes(b"GGUF")
    cfg = Config(
        gpus=[GPUConfig(pci_slot="0000:01:00.0", name="Arc Pro B60", sycl_index=0, arch="battlemage", vram_mb=24576, enabled=True)],
        models=[ModelConfig(name="qwen4", path=str(model_file), gpu_pci_slot="0000:01:00.0", port=18080)],
    )
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)

    with (
        patch("arc_llama.cli_models.missing_shards", return_value=[]),
        patch("arc_llama.cli_models.gguf_weight_bytes", return_value=19_000 * 1_048_576) as mock_wb,
        patch("arc_llama.cli_models.kv_bytes_per_token_f16", return_value=65536),
        patch("arc_llama.cli_models.trained_context_length", return_value=131072),
        patch("arc_llama.cli_models.estimate_model_vram_quick_mb", return_value=20000),
    ):
        res = CliRunner().invoke(cli, ["--config", str(cfg_path), "context", "qwen4", "--json"])
    assert res.exit_code == 0, res.output
    mock_wb.assert_called_once()
    payload = json.loads(res.output)
    assert payload["estimated_max_ctx"]["q8_0"] > 0


def test_complete_tensors_zero_experts_cannot_offload_single_file() -> None:
    summary = {
        "architecture": "qwen3moe",
        "meta": {},
        "is_moe": True,
        "has_per_layer_embd": False,
        "host_only_bytes": 0,
        "expert_bytes": 0,
        "complete_tensors": True,
    }
    assert fit_badge(20000, 12288, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=65536, shards=1) == "too_big"
    # Split GGUF only inspects shard 1, so incomplete expert view still allows offload badge.
    assert fit_badge(20000, 12288, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=65536, shards=2) == "offload"


def test_host_only_without_complete_tensors_falls_back_to_raw_size() -> None:
    summary = {
        "architecture": "qwen4exp",
        "meta": {},
        "is_moe": False,
        "has_per_layer_embd": True,
        "host_only_bytes": 11000 * 1_048_576,
        "expert_bytes": 0,
        "complete_tensors": False,
    }
    assert fit_badge(30000, 24576, KVCacheType.Q8_0, header_summary=summary, system_ram_mib=65536) == "too_big"


def test_bad_magic_does_not_trigger_extended_32mib_read() -> None:
    calls: list[int] = []

    def bad_fetch(_r: str, _f: str, _rev: str, max_bytes: int) -> bytes:
        calls.append(max_bytes)
        return b"NOT_GGUF" * 40000

    assert fetch_remote_header_summary("org/bad", "bad.gguf", "rev1", fetch_fn=bad_fetch) is None
    assert calls == [262_144]


def test_header_summaries_probes_at_most_one_representative_option() -> None:
    from arc_llama.model_library import _header_summaries_for_options

    calls: list[str] = []

    def fake_reader(_repo: str, file: str, _rev: str) -> dict[str, object]:
        calls.append(file)
        return {
            "architecture": "qwen4exp",
            "meta": {"architecture": "qwen4exp", "block_count": 2},
            "is_moe": True,
            "has_per_layer_embd": True,
            "host_only_bytes": 11000 * 1_048_576,
            "expert_bytes": 15000 * 1_048_576,
            "complete_tensors": True,
        }

    opts = [
        QuantOption("m-IQ2_XS.gguf", "IQ2_XS", 14000, 1, "too_big"),
        QuantOption("m-Q4_K_M.gguf", "Q4_K_M", 30000, 1, "too_big"),
        QuantOption("m-Q6_K.gguf", "Q6_K", 38000, 1, "too_big"),
    ]
    summaries = _header_summaries_for_options("org/m", "rev1", opts, 24576, header_fn=fake_reader)
    assert calls == ["m-Q4_K_M.gguf"]
    assert summaries["m-Q4_K_M.gguf"] is not None
    assert summaries["m-Q4_K_M.gguf"]["host_only_bytes"] == 11000 * 1_048_576
    # Sibling shares architecture/MoE metadata without copying Q4's byte counts.
    assert summaries["m-Q6_K.gguf"] is not None
    assert summaries["m-Q6_K.gguf"]["host_only_bytes"] == 0
    assert summaries["m-Q6_K.gguf"]["complete_tensors"] is False


def test_dynamic_entry_probes_even_when_tiny_quant_already_fits() -> None:
    calls: list[str] = []
    qwen4_summary = {
        "architecture": "qwen4exp",
        "block_count": 2,
        "meta": {"architecture": "qwen4exp", "block_count": 2},
        "is_moe": True,
        "expert_count": 64,
        "has_per_layer_embd": True,
        "host_only_bytes": 11000 * 1_048_576,
        "expert_by_layer": {0: 15000 * 1_048_576},
        "expert_bytes": 15000 * 1_048_576,
        "complete_tensors": True,
        "needs_more_bytes": False,
    }
    fake_api = SimpleNamespace(
        model_info=lambda *_a, **_kw: SimpleNamespace(
            id="unsloth/Qwen4-35B-A3B-GGUF",
            sha="rev1",
            siblings=[
                SimpleNamespace(rfilename="Qwen4-IQ1_S.gguf", size=12000 * 1_048_576),
                SimpleNamespace(rfilename="Qwen4-Q4_K_M.gguf", size=30000 * 1_048_576),
            ],
            downloads=100,
            likes=10,
            tags=["gguf"],
        )
    )

    def header_fn(_r: str, file: str, _rev: str):
        calls.append(file)
        return qwen4_summary

    entry = dynamic_entry(
        SimpleNamespace(id="unsloth/Qwen4-35B-A3B-GGUF", trending_score=5.0),
        24576,
        KVCacheType.Q8_0,
        api=fake_api,
        system_ram_mib=32768,
        header_fn=header_fn,
    )
    assert calls == ["Qwen4-Q4_K_M.gguf"]
    assert entry is not None
    assert entry["pick"]["file"] == "Qwen4-Q4_K_M.gguf"
    assert entry["pick"]["gpu_size_mb"] == 19000
    assert entry["pick"]["size_mb"] == 30000


def test_parse_prefix_rejects_hostile_fields() -> None:
    # n_dims > 8
    bad_dims = _build_gguf([], [_gguf_str("t") + struct.pack("<I", 99) + b"\x00" * 64])
    assert parse_gguf_header_prefix(bad_dims)["complete_tensors"] is False
    # Huge declared KV count
    huge_kv = b"GGUF" + struct.pack("<IQQ", 3, 0, 2**32)
    assert parse_gguf_header_prefix(huge_kv)["meta"] == {}
    # Unknown quant type (9999)
    bad_q = _build_gguf([], [_tensor("t", (4, 4), raw_type=9999)])
    assert parse_gguf_header_prefix(bad_q)["complete_tensors"] is False


def test_bad_version_and_corrupt_kv_do_not_extend_to_32mib() -> None:
    calls: list[int] = []
    bad_ver = b"GGUF" + struct.pack("<IQQ", 99, 0, 1) + b"\x00" * 300_000
    corrupt_kv = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _gguf_str("k") + struct.pack("<I", 999) + b"\x00" * 300_000

    for payload in (bad_ver, corrupt_kv):
        calls.clear()

        def fake_fetch(_r: str, _f: str, _rev: str, max_bytes: int, data: bytes = payload) -> bytes:
            calls.append(max_bytes)
            return data[:max_bytes]

        assert fetch_remote_header_summary("org/bad", "bad.gguf", "rev1", fetch_fn=fake_fetch) is None
        assert calls == [262_144]


def test_sibling_single_file_moe_respects_probe_expert_coverage() -> None:
    from arc_llama.model_library import _header_summaries_for_options

    def fake_reader(_repo: str, _file: str, _rev: str) -> dict[str, object]:
        return {
            "architecture": "qwen3moe",
            "meta": {"architecture": "qwen3moe", "block_count": 2},
            "is_moe": True,
            "has_per_layer_embd": False,
            "host_only_bytes": 0,
            "tensor_total_bytes": 20000 * 1_048_576,
            "expert_bytes": 0,
            "complete_tensors": True,
        }

    opts = [
        QuantOption("m-Q4_K_M.gguf", "Q4_K_M", 20000, 1, "too_big"),
        QuantOption("m-Q8_0.gguf", "Q8_0", 30000, 1, "too_big"),
    ]
    summaries = _header_summaries_for_options("org/m", "rev1", opts, 12288, header_fn=fake_reader)
    assert summaries["m-Q8_0.gguf"] is not None
    assert summaries["m-Q8_0.gguf"]["is_moe"] is False
    assert fit_badge(30000, 12288, KVCacheType.Q8_0, header_summary=summaries["m-Q8_0.gguf"], system_ram_mib=65536, shards=1) == "too_big"
