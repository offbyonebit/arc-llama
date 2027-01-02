"""Tests for SV34 engine check fixes (L4, L5, L11, L12, L13, L14)."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from arc_llama.arch import Arch, Backend
from arc_llama.binary import _scan_with_python
from arc_llama.binary_caps import _ldd_has_onednn
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.failures import StartupFailureError
from arc_llama.known_bad_runtimes import installed_runtime_warning
from arc_llama.launcher import LaunchPlan, build_plan
from arc_llama.policy import apply_launch_policy
from arc_llama.preflight import preflight_launch
from arc_llama.recipes import KVCacheType, LaunchRecipe
from arc_llama.runtime import older_runtime_notice
from arc_llama.runtime_correctness import _build as rc_build
from arc_llama.server_caps import ServerCaps


def _preflight_inputs(tmp_path: Path):
    runtime = tmp_path / "llama-server"
    runtime.write_bytes(b"runtime")
    runtime.chmod(0o755)
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")
    gpu = GPUConfig("0000:03:00.0", 0, "battlemage", enabled=True)
    model = ModelConfig("model", str(model_path), 18080, gpu.pci_slot)
    plan = LaunchPlan(
        argv=[str(runtime), "-m", str(model_path), "--port", str(model.port)],
        env={},
        backend_url=f"http://127.0.0.1:{model.port}",
        health_url=f"http://127.0.0.1:{model.port}/health",
    )
    return model, gpu, plan


@pytest.mark.parametrize(
    "fa_flags",
    [
        ["-fa", "off"],
        ["--flash-attn", "off"],
        ["--flash-attn=false"],
        ["-fa=false"],
    ],
)
def test_l4_sycl_strips_fa_off_extra_flags_for_quantized_v(fa_flags, caplog):
    recipe = LaunchRecipe(
        cache_type_v=KVCacheType.Q8_0,
        flash_attn=None,
        extra_flags=[*fa_flags, "--jinja"],
    )
    with caplog.at_level(logging.WARNING):
        out = apply_launch_policy(
            recipe,
            arch=Arch.BATTLEMAGE,
            backend=Backend.SYCL,
            model_path="/m.gguf",
            model_name="m",
        )
    assert out.flash_attn is None
    assert out.extra_flags == ["--jinja"]
    assert "quantized V cache needs flash-attn" in caplog.text


@pytest.mark.parametrize("fa_flag", ["--flash-attn=false", "-fa=false"])
def test_l4_vulkan_warns_and_replaces_equals_false_fa_flag(fa_flag, caplog):
    recipe = LaunchRecipe(
        cache_type_v=KVCacheType.Q8_0,
        flash_attn=None,
        extra_flags=[fa_flag, "--jinja"],
    )
    with caplog.at_level(logging.WARNING):
        out = apply_launch_policy(
            recipe,
            arch=Arch.BATTLEMAGE,
            backend=Backend.VULKAN,
            model_path="/m.gguf",
            model_name="m",
        )
    assert out.extra_flags == ["--jinja", "--flash-attn", "on"]
    assert "overriding explicit flash-attn=off" in caplog.text


def test_l5_preflight_checks_short_mmproj_and_draft_flags(tmp_path):
    model, gpu, plan = _preflight_inputs(tmp_path)
    plan.argv += ["-mm", str(tmp_path / "missing-mmproj.gguf")]
    with pytest.raises(StartupFailureError) as caught_mm:
        preflight_launch(model, gpu, plan)
    assert caught_mm.value.category == "mmproj_missing"

    for flag in ("-md", "--model-draft"):
        model, gpu, plan = _preflight_inputs(tmp_path)
        plan.argv += [flag, str(tmp_path / "missing-draft.gguf")]
        with pytest.raises(StartupFailureError) as caught_draft:
            preflight_launch(model, gpu, plan)
        assert caught_draft.value.category == "draft_missing"


def test_l5_launcher_strips_short_and_repeated_reasoning_flags(monkeypatch, caplog):
    monkeypatch.setattr(
        "arc_llama.launcher.probe_server_caps",
        lambda path, **_kw: ServerCaps(supports_reasoning_off=False, probed=True),
    )
    cfg = Config(paths=PathsConfig(llama_server="/bin/llama-server"))
    model = ModelConfig(
        name="m",
        path="/m.gguf",
        port=18080,
        gpu_pci_slot="00:00.0",
        recipe={"extra_flags": ["-rea", "off", "--jinja", "--reasoning", "off", "-rea", "on"]},
    )
    gpu = GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage")
    with caplog.at_level(logging.WARNING):
        plan = build_plan(cfg, model, gpu)
    assert "-rea" not in plan.argv
    assert "--reasoning" not in plan.argv
    assert "off" not in plan.argv
    assert "on" not in plan.argv
    assert "--jinja" in plan.argv
    assert "has no --reasoning" in caplog.text


def test_l11_python_scan_finds_markers_split_across_chunks(tmp_path):
    marker = b"ggml_backend_sycl_reg"
    vk_marker = b"vkGetInstanceProcAddr"
    blob = b"A" * 55 + marker + b"B" * 50 + vk_marker + b"C" * 20
    binary = tmp_path / "llama-server"
    binary.write_bytes(blob)

    assert _scan_with_python(binary, chunk_size=64) == {Backend.SYCL, Backend.VULKAN}


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_l12_finds_runtime_marker_up_to_three_folders_up(tmp_path, depth):
    root = tmp_path / "install"
    nested = root
    for i in range(depth):
        nested = nested / f"sub{i}"
    nested.mkdir(parents=True)
    binary = nested / "llama-server.exe"
    binary.write_bytes(b"runtime")
    (root / ".arc-llama-runtime.json").write_text(
        json.dumps({"tag": "b12244", "backend": "sycl"}),
        encoding="utf-8",
    )

    warning = installed_runtime_warning(binary, "windows", "sycl")
    assert warning is not None and warning.startswith("b12244:")

    cfg = Config(paths=PathsConfig(llama_server=str(binary)))
    model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
    assert rc_build(cfg, model) == "b12244"


def test_l12_ignores_runtime_marker_four_folders_up(tmp_path, monkeypatch):
    root = tmp_path / "install"
    nested = root / "a" / "b" / "c"
    nested.mkdir(parents=True)
    binary = nested / "llama-server.exe"
    binary.write_bytes(b"runtime")
    (root / ".arc-llama-runtime.json").write_text(
        json.dumps({"tag": "b12244", "backend": "sycl"}),
        encoding="utf-8",
    )
    monkeypatch.setattr("arc_llama.benchmark.llama_cpp_build", lambda _path: None)

    assert installed_runtime_warning(binary, "windows", "sycl") is None
    cfg = Config(paths=PathsConfig(llama_server=str(binary)))
    model = ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0")
    assert rc_build(cfg, model) == "build not reported"


def test_l13_ldd_has_onednn_checks_only_soname_before_arrow(tmp_path, monkeypatch):
    target = tmp_path / "libggml-sycl.so"
    target.write_bytes(b"elf")

    def _fake_folder_name(*_a, **_k):
        return subprocess.CompletedProcess(
            ["ldd", str(target)],
            0,
            "\tlibfoo.so => /tmp/llama-onednn/libfoo.so (0x00)\n",
            "warning: /tmp/libdnnl.so.3 mentioned on stderr\n",
        )

    monkeypatch.setattr(subprocess, "run", _fake_folder_name)
    assert _ldd_has_onednn(target) is False

    def _fake_not_found(*_a, **_k):
        return subprocess.CompletedProcess(
            ["ldd", str(target)],
            0,
            "\tlibdnnl.so.3 => not found\n",
            "",
        )

    monkeypatch.setattr(subprocess, "run", _fake_not_found)
    assert _ldd_has_onednn(target) is True


@pytest.mark.parametrize("bad_json", ["[]", "null"])
def test_l14_non_dict_marker_does_not_crash_notice_or_runtime_list(tmp_path, bad_json):
    state = tmp_path / "state"
    install = state / "runtime" / "llama-b12345-vulkan"
    install.mkdir(parents=True)
    binary = install / "llama-server"
    binary.write_bytes(b"runtime")
    (install / ".arc-llama-runtime.json").write_text(bad_json, encoding="utf-8")

    assert older_runtime_notice(binary) is None

    config_path = tmp_path / "config.toml"
    cfg = Config(
        paths=PathsConfig(state_dir=str(state), llama_server="missing-runtime"),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", backend="vulkan")],
    )
    cfg.save(config_path)

    result = CliRunner().invoke(cli, ["--config", str(config_path), "runtime", "list"])
    assert result.exit_code == 0, result.output
    assert "b12345" in result.output
    assert "vulkan" in result.output
