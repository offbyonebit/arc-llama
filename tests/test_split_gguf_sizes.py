"""Split GGUF models report summed shard sizes while preserving missing-file behavior."""

from __future__ import annotations

import re

import click
import pytest

from arc_llama.cli import _choose_registered_model, _print_run_readiness
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.gguf_meta import gguf_total_bytes
from arc_llama.speculation import _weight_mb
from arc_llama.support_bundle import _model_text


def _make_split(tmp_path, size_a: int, size_b: int):
    p1 = tmp_path / "demo-00001-of-00002.gguf"
    p2 = tmp_path / "demo-00002-of-00002.gguf"
    p1.write_bytes(b"a" * size_a)
    p2.write_bytes(b"b" * size_b)
    return p1, p2


def _make_cfg(path: str) -> Config:
    return Config(
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)],
        models=[ModelConfig(name="demo", path=path, gpu_pci_slot="0000:03:00.0", port=18080)],
    )


def test_speculation_weight_mb_split_single_and_missing(tmp_path):
    p1, _ = _make_split(tmp_path, 3 * 1024 * 1024, 5 * 1024 * 1024)
    assert _weight_mb(ModelConfig(name="split", path=str(p1), gpu_pci_slot="g", port=18080)) == 8

    single = tmp_path / "single.gguf"
    single.write_bytes(b"s" * (4 * 1024 * 1024))
    assert _weight_mb(ModelConfig(name="single", path=str(single), gpu_pci_slot="g", port=18080)) == 4

    assert _weight_mb(ModelConfig(name="miss", path=str(tmp_path / "missing.gguf"), gpu_pci_slot="g", port=18080)) == 0


def test_support_bundle_model_text_split_single_and_missing(tmp_path):
    p1, _ = _make_split(tmp_path, 1200, 2300)
    assert "size_bytes=3500" in _model_text(_make_cfg(str(p1)))

    single = tmp_path / "single.gguf"
    single.write_bytes(b"s" * 1700)
    assert "size_bytes=1700" in _model_text(_make_cfg(str(single)))

    assert "size_bytes=missing" in _model_text(_make_cfg(str(tmp_path / "missing.gguf")))


def test_cli_picker_split_single_and_missing(tmp_path, monkeypatch, capsys):
    p1, _ = _make_split(tmp_path, 1024 * 1024, 2 * 1024 * 1024)
    single = tmp_path / "single.gguf"
    single.write_bytes(b"s" * (1024 * 1024))
    missing = tmp_path / "missing.gguf"

    monkeypatch.setattr("arc_llama.cli.sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("arc_llama.cli.sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("arc_llama.cli.click.prompt", lambda *a, **k: 1)

    seen_paths: list[str] = []

    def spy_total(path):
        seen_paths.append(str(path))
        return gguf_total_bytes(path) * 1024

    monkeypatch.setattr("arc_llama.cli.gguf_total_bytes", spy_total)
    models = [
        ModelConfig(name="split", path=str(p1), gpu_pci_slot="g", port=18080),
        ModelConfig(name="single", path=str(single), gpu_pci_slot="g", port=18081),
        ModelConfig(name="missing", path=str(missing), gpu_pci_slot="g", port=18082),
    ]
    _choose_registered_model(models)
    out = capsys.readouterr().out
    assert "1. split · 3.0 GiB" in out
    assert "2. single · 1.0 GiB" in out
    assert "3. missing\n" in out
    assert str(missing) not in seen_paths


def test_cli_readiness_split_single_and_missing(tmp_path, monkeypatch, capsys):
    p1, _ = _make_split(tmp_path, 1024 * 1024, 2 * 1024 * 1024)
    single = tmp_path / "single.gguf"
    single.write_bytes(b"s" * (1024 * 1024))
    missing = tmp_path / "missing.gguf"

    monkeypatch.setattr("arc_llama.cli.gguf_total_bytes", lambda path: gguf_total_bytes(path) * 1024)
    monkeypatch.setattr("arc_llama.router.estimate_model_vram_quick_mb", lambda *a, **k: None)
    monkeypatch.setattr("arc_llama.router._estimate_model_vram_mb", lambda *a, **k: None)

    cfg_split = _make_cfg(str(p1))
    _print_run_readiness(cfg_split, cfg_split.models[0])
    assert "(3.0 GiB)" in capsys.readouterr().out

    cfg_single = _make_cfg(str(single))
    _print_run_readiness(cfg_single, cfg_single.models[0])
    assert "(1.0 GiB)" in capsys.readouterr().out

    cfg_missing = _make_cfg(str(missing))
    with pytest.raises(click.ClickException, match=re.escape(f"Model file is not readable: {missing}")):
        _print_run_readiness(cfg_missing, cfg_missing.models[0])
