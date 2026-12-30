"""Tests for partial CPU offload warnings and Gemma 4 MoE SYCL hints (US03)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig, PathsConfig, ServerConfig
from arc_llama.launcher import (
    _log_build_number,
    _requests_partial_cpu_offload,
    gemma4_moe_sycl_affected,
    startup_device_warning,
)
from arc_llama.server import create_app


def _gemma4_33494_log() -> str:
    # Real #33494 shape: 31 CPU_Mapped buffers totaling ~6.3 GiB + SYCL0 ~10.6 GiB.
    per_buf_mib = (6.3 * 1024) / 31.0
    lines = [
        "using device SYCL0 (Intel(R) Arc(tm) Pro B60 Graphics) - 24000 MiB free",
        "offloaded 31/31 layers to GPU",
        f"load_tensors:        SYCL0 model buffer size = {10.6 * 1024:.2f} MiB",
    ]
    for _ in range(31):
        lines.append(
            f"load_tensors:   CPU_Mapped model buffer size = {per_buf_mib:.2f} MiB"
        )
    return "\n".join(lines)


def test_partial_cpu_offload_warns_on_33494_log() -> None:
    msg = startup_device_warning(
        _gemma4_33494_log(),
        "Intel Arc Pro B60",
    )
    assert msg == "About 6 of 17 GB is on the processor, so this is slow."


def test_partial_cpu_offload_appends_gemma4_moe_sycl_hint() -> None:
    msg = startup_device_warning(
        _gemma4_33494_log(),
        "Intel Arc Pro B60",
        gemma4_moe_sycl_hint=True,
    )
    assert msg == (
        "About 6 of 17 GB is on the processor, so this is slow. "
        "Use Vulkan for this one."
    )


def test_normal_full_gpu_load_has_no_warning() -> None:
    log_text = "\n".join(
        [
            "using device Vulkan0 (Intel(R) Arc(tm) Pro B60 Graphics) - 24000 MiB free",
            "offloaded 33/33 layers to GPU",
            "load_tensors:      Vulkan0 model buffer size = 10240.00 MiB",
            "load_tensors:   CPU_Mapped model buffer size =   512.00 MiB",
        ]
    )
    assert startup_device_warning(log_text, "Intel Arc Pro B60") is None


@pytest.mark.parametrize(
    "cpu_mib,gpu_mib,embd_bytes",
    [
        # Gemma 4 E4B: large input embedding table legitimately sits on CPU
        (2800.0, 5200.0, int(2600 * 1024 * 1024)),
        # Qwen4-35B-A3B: 11 GB per_layer_token_embd table legitimately sits on CPU
        (11500.0, 12000.0, int(11200 * 1024 * 1024)),
    ],
)
def test_input_embeddings_excluded_from_cpu_warning(
    cpu_mib: float, gpu_mib: float, embd_bytes: int
) -> None:
    log_text = "\n".join(
        [
            "using device Vulkan0 (Intel(R) Arc(tm) Pro B60 Graphics) - 24000 MiB free",
            "offloaded 40/40 layers to GPU",
            f"load_tensors:      Vulkan0 model buffer size = {gpu_mib:.2f} MiB",
            f"load_tensors:   CPU_Mapped model buffer size = {cpu_mib:.2f} MiB",
        ]
    )
    assert (
        startup_device_warning(
            log_text,
            "Intel Arc Pro B60",
            input_embd_bytes=embd_bytes,
        )
        is None
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["llama-server", "-ngl", "16"],
        ["llama-server", "--n-gpu-layers=20"],
        ["llama-server", "--n-cpu-moe", "4"],
        ["llama-server", "--cpu-moe"],
        ["llama-server", "-ot", "blk\\.0\\.ffn_.*=CPU"],
        ["llama-server", "--override-tensor=blk\\.0=CPU"],
        ["llama-server", "--n-cpu-ffn", "2"],
    ],
)
def test_explicit_cpu_split_suppresses_warning(argv: list[str]) -> None:
    assert _requests_partial_cpu_offload(argv) is True
    assert (
        startup_device_warning(
            _gemma4_33494_log(),
            "Intel Arc Pro B60",
            explicit_cpu_split=True,
        )
        is None
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["llama-server", "-ngl", "999"],
        ["llama-server", "-ngl", "16", "-ngl", "999"],
        ["llama-server", "--n-gpu-layers", "-1"],
        ["llama-server", "--n-gpu-layers", "all"],
        ["llama-server", "--n-gpu-layers", "auto"],
        ["llama-server", "--n-cpu-moe", "0"],
        ["llama-server", "--n-cpu-moe=0"],
        ["llama-server", "-ncmoe", "0"],
        ["llama-server", "--n-cpu-ffn", "0"],
    ],
)
def test_full_gpu_argv_not_treated_as_partial_split(argv: list[str]) -> None:
    assert _requests_partial_cpu_offload(argv) is False


@pytest.mark.parametrize(
    "line,expected",
    [
        ("version: 12986 (abc1234)", "b12986"),
        ("version: 0.9.0-dev (build 12986, commit abc1234)", "b12986"),
        ("llama-server b13070 starting", "b13070"),
    ],
)
def test_log_build_number_parses_old_and_new_formats(line: str, expected: str) -> None:
    assert _log_build_number(line) == expected


@pytest.mark.parametrize(
    "tag,backend,expected",
    [
        ("b12826", "sycl", False),
        ("b12827", "sycl", True),
        ("b12986", "sycl", True),
        ("v1.0-b12986", "sycl", True),
        ("2026-12-01-b12986", "sycl", True),
        ("0.9.0-dev (build 12986, commit abc1234)", "sycl", True),
        ("b13070", "sycl", True),
        ("b13071", "sycl", False),
        ("b12986", "vulkan", False),
        (None, "sycl", False),
    ],
)
def test_gemma4_moe_sycl_affected_range(
    tag: str | None, backend: str, expected: bool
) -> None:
    assert gemma4_moe_sycl_affected(tag, backend) is expected


def test_input_embedding_bytes_includes_scales(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import arc_llama.gguf_meta as gm

    monkeypatch.setattr(
        gm,
        "weight_tensor_table",
        lambda _p: {
            "token_embd.weight": 1000,
            "per_layer_token_embd.weight": 2000,
            "per_layer_token_embd.scale": 300,
            "blk.0.attn_q.weight": 9999,
        },
    )
    assert gm.input_embedding_bytes(tmp_path / "m.gguf") == 3300


def test_discover_adds_vulkan_hint_for_gemma4_moe_on_sycl_b12986(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import arc_llama.benchmark as bench_mod

    class FakeCatalog:
        async def get(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "vram_mb": 24576,
                "publishers": [],
                "shelves": [],
                "entries": [
                    {
                        "id": "gemma-4-26b-a4b",
                        "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
                        "description": "Fast MoE model.",
                    },
                    {
                        "id": "gemma-4-e4b",
                        "repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
                        "description": "Small dense model.",
                    },
                ],
                "offline": False,
            }

    monkeypatch.setattr(bench_mod, "llama_cpp_build", lambda _path, **_kwargs: "b12986")

    cfg = Config(
        paths=PathsConfig(llama_server="/usr/bin/llama-server", state_dir=str(tmp_path)),
        server=ServerConfig(port=11437),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                name="Arc Pro B60",
                arch="battlemage",
                backend="sycl",
                sycl_index=0,
                vram_mb=24576,
                enabled=True,
            )
        ],
    )
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    app.state.featured = FakeCatalog()
    with TestClient(app) as client:
        resp = client.get("/admin/library/featured")
    assert resp.status_code == 200
    entries = {e["id"]: e for e in resp.json()["entries"]}
    assert "Use Vulkan for this one." in entries["gemma-4-26b-a4b"]["description"]
    assert "Use Vulkan for this one." not in entries["gemma-4-e4b"]["description"]
