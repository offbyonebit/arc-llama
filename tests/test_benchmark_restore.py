"""Tests that benchmark sweeps restore settings and speculative baselines clear drafters."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

import arc_llama.benchmark as bench_mod
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig, load_config


def _make_cfg(tmp_path: Path, *, recipe: dict[str, Any]) -> tuple[Config, Path]:
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"GGUF")
    cfg = Config(
        paths=PathsConfig(llama_server="/usr/bin/llama-server", state_dir=str(tmp_path / "state")),
        server=ServerConfig(port=11437),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                name="Arc Pro B60",
                arch="battlemage",
                backend="vulkan",
                sycl_index=0,
                vram_mb=24576,
                enabled=True,
            )
        ],
        models=[
            ModelConfig(
                name="qwen",
                path=str(model_path),
                gpu_pci_slot="0000:03:00.0",
                port=18080,
                recipe=dict(recipe),
            )
        ],
    )
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


def test_benchmark_sweep_uses_persist_false_and_restores_on_interrupt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg, cfg_path = _make_cfg(
        tmp_path,
        recipe={"ctx": 8192, "cache_type_k": "f16", "cache_type_v": "f16"},
    )
    edits: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def post(self, url: str, json: dict[str, Any] | None = None, **_kwargs: Any) -> httpx.Response:
            if url.endswith("/admin/models/qwen/edit") and json is not None:
                edits.append(dict(json))
            return httpx.Response(200, json={"ok": True, "id": "hold-1"})

    import arc_llama.http_client as http_mod

    monkeypatch.setattr(http_mod, "async_http_client", lambda **_kwargs: FakeAsyncClient())

    async def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError("user hit Ctrl+C")

    monkeypatch.setattr(bench_mod, "benchmark_model", boom)

    async def _run_and_cancel() -> None:
        task = asyncio.create_task(
            bench_mod.benchmark_sweep(
                "http://127.0.0.1:11437",
                "qwen",
                ctx_values=[16384],
                kv_types=["q8_0"],
                cfg=cfg,
            )
        )
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_run_and_cancel())

    assert len(edits) == 2
    assert edits[0] == {
        "ctx": 16384,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "persist": False,
    }
    assert edits[1] == {
        "ctx": 8192,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
    }
    # Original config on disk and in memory is untouched.
    assert cfg.models[0].recipe["ctx"] == 8192
    assert load_config(cfg_path).models[0].recipe["ctx"] == 8192


def test_speculation_verify_clears_and_restores_draft_model_and_ngl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    draft_path = tmp_path / "draft.gguf"
    draft_path.write_bytes(b"GGUF")
    cfg, cfg_path = _make_cfg(
        tmp_path,
        recipe={
            "ctx": 8192,
            "spec_type": "draft-mtp",
            "spec_draft_model": str(draft_path),
            "spec_draft_ngl": 999,
            "spec_draft_n_max": 3,
        },
    )
    applied: list[dict[str, Any]] = []
    restored: list[dict[str, Any]] = []

    async def fake_apply(_client: Any, _name: str, body: dict[str, Any]) -> str | None:
        applied.append(dict(body))
        return None

    async def fake_restore(_client: Any, _name: str, body: dict[str, Any], cfg: Any = None) -> str | None:
        restored.append(dict(body))
        return None

    async def fake_bench(*_args: Any, **_kwargs: Any) -> Any:
        return bench_mod.BenchmarkResult(
            model="qwen",
            ctx=8192,
            cache_type_k="f16",
            cache_type_v="f16",
            prompt_tokens=128,
            gen_tokens=64,
            generation_tok_s=50.0,
        )

    import arc_llama.tune as tune_mod

    monkeypatch.setattr(tune_mod, "_apply_edits", fake_apply)
    monkeypatch.setattr(tune_mod, "_restore_final_state", fake_restore)
    monkeypatch.setattr(bench_mod, "benchmark_model", fake_bench)

    from types import SimpleNamespace

    import arc_llama.server_caps as caps_mod
    import arc_llama.speculation as spec_mod

    monkeypatch.setattr(spec_mod, "discover_drafts", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        caps_mod,
        "probe_server_caps",
        lambda *_args, **_kwargs: SimpleNamespace(
            supports_ngram=True, supports_draft_model=True
        ),
    )
    result = CliRunner().invoke(
        cli,
        ["--config", str(cfg_path), "speculative", "qwen", "--ngram", "--verify"],
    )
    assert applied, f"no edits applied (exit={result.exit_code}): {result.output}"
    assert applied[0]["spec_draft_model"] is None
    assert applied[0]["spec_draft_ngl"] is None
    assert restored, "expected restore to run when no proposal beat baseline"
    assert restored[0]["spec_draft_model"] == str(draft_path)
    assert restored[0]["spec_draft_ngl"] == 999


def test_benchmark_sweep_logs_warning_on_restore_error_and_partial_recipe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg, _cfg_path = _make_cfg(tmp_path, recipe={"ctx": 8192})
    edits: list[dict[str, Any]] = []

    class FakeAsyncClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *_args: Any) -> bool:
            return False

        async def post(self, url: str, json: dict[str, Any] | None = None, **_kwargs: Any) -> httpx.Response:
            if url.endswith("/admin/models/qwen/edit") and json is not None:
                edits.append(dict(json))
                if len(edits) == 2:
                    return httpx.Response(500, text="boom")
            return httpx.Response(200, json={"ok": True, "id": "hold-1"})

    import arc_llama.http_client as http_mod

    monkeypatch.setattr(http_mod, "async_http_client", lambda **_kwargs: FakeAsyncClient())

    async def fake_bench(*_args: Any, **_kwargs: Any) -> Any:
        return bench_mod.BenchmarkResult(
            model="qwen",
            ctx=16384,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            prompt_tokens=128,
            gen_tokens=64,
            generation_tok_s=50.0,
        )

    monkeypatch.setattr(bench_mod, "benchmark_model", fake_bench)
    with caplog.at_level(logging.WARNING, logger="arc_llama.benchmark"):
        asyncio.run(
            bench_mod.benchmark_sweep(
                "http://127.0.0.1:11437",
                "qwen",
                ctx_values=[16384],
                kv_types=["q8_0"],
                cfg=cfg,
            )
        )
    assert edits[1] == {"ctx": 8192, "persist": False}
    assert "failed to restore original recipe (500 boom)" in caplog.text


def test_speculation_winner_clears_stale_spec_draft_ngl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    import arc_llama.server_caps as caps_mod
    import arc_llama.speculation as spec_mod
    import arc_llama.tune as tune_mod

    draft_path = tmp_path / "draft.gguf"
    draft_path.write_bytes(b"GGUF")
    _cfg, cfg_path = _make_cfg(
        tmp_path,
        recipe={
            "ctx": 8192,
            "spec_type": "draft-mtp",
            "spec_draft_model": str(draft_path),
            "spec_draft_ngl": 999,
        },
    )
    calls = 0

    async def fake_apply(_client: Any, _name: str, _body: dict[str, Any]) -> str | None:
        return None

    async def fake_restore(_client: Any, _name: str, _body: dict[str, Any], cfg: Any = None) -> str | None:
        return None

    async def fake_bench(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return bench_mod.BenchmarkResult(
            model="qwen",
            ctx=8192,
            cache_type_k="f16",
            cache_type_v="f16",
            prompt_tokens=128,
            gen_tokens=64,
            generation_tok_s=50.0 if calls == 1 else 80.0,
        )

    monkeypatch.setattr(tune_mod, "_apply_edits", fake_apply)
    monkeypatch.setattr(tune_mod, "_restore_final_state", fake_restore)
    monkeypatch.setattr(bench_mod, "benchmark_model", fake_bench)
    monkeypatch.setattr(spec_mod, "discover_drafts", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        caps_mod,
        "probe_server_caps",
        lambda *_args, **_kwargs: SimpleNamespace(
            supports_ngram=True, supports_draft_model=True
        ),
    )
    result = CliRunner().invoke(
        cli,
        ["--config", str(cfg_path), "speculative", "qwen", "--ngram", "--verify"],
    )
    assert result.exit_code == 0, result.output
    saved = load_config(cfg_path).models[0].recipe
    assert "spec_draft_model" not in saved
    assert "spec_draft_ngl" not in saved
