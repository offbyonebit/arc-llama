"""Regression tests for per-engine capabilities (BL03)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import click
import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama import cli as cli_mod
from arc_llama import launcher, tui
from arc_llama.autotune import Autotuner, reset_tuned_state_if_stale
from arc_llama.benchmark import benchmark_sweep
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.engines import (
    BLINE_NO_TUNING,
    BLINE_SETTINGS_HINT,
    BLINE_SETTINGS_REASON,
    engine_capabilities,
)
from arc_llama.mtp_tuning import tune_mtp, validate_mtp
from arc_llama.server import create_app
from arc_llama.server_caps import ServerCaps
from arc_llama.speculation import discover_drafts
from arc_llama.tune import TuneReport, tune_model

SLOT = "0000:03:00.0"


def _make_cfg(tmp_path: Path, *, include_llama: bool = True) -> tuple[Config, Path]:
    bline_dir = tmp_path / "bline-qwen4"
    bline_dir.mkdir(parents=True, exist_ok=True)
    llama_file = tmp_path / "qwen-small.gguf"
    llama_file.write_bytes(b"GGUF" + bytes(200_000))
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="Arc B60", vram_mb=24382, sycl_index=0, arch="bmg")]
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "secret"
    cfg.tune.auto = True
    cfg.tune.idle_seconds = 0
    cfg.tune.min_uses = 1

    models = [
        ModelConfig(
            name="qwen4",
            path=str(bline_dir),
            port=18990,
            gpu_pci_slot=SLOT,
            engine="bline",
            bline_preset="qwen4-35b-a3b-24gb",
        )
    ]
    if include_llama:
        models.append(
            ModelConfig(
                name="llama",
                path=str(llama_file),
                port=18991,
                gpu_pci_slot=SLOT,
                engine="llama_cpp",
            )
        )
    cfg.models = models
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


def test_engine_capabilities_matrix() -> None:
    llama_caps = engine_capabilities("llama_cpp")
    assert llama_caps.label == "llama.cpp"
    assert llama_caps.supports_tuning is True
    assert llama_caps.supports_benchmark_sweep is True
    assert llama_caps.supports_speculative is True
    assert llama_caps.supports_mtp_tuning is True
    assert llama_caps.supports_recipe_share is True
    assert llama_caps.supports_llama_settings is True
    assert llama_caps.supports_context_estimate is True
    assert llama_caps.editable_fields == ()

    bline_caps = engine_capabilities("bline")
    assert bline_caps.label == "B-Line"
    assert bline_caps.supports_tuning is False
    assert bline_caps.supports_benchmark_sweep is False
    assert bline_caps.supports_speculative is False
    assert bline_caps.supports_mtp_tuning is False
    assert bline_caps.supports_recipe_share is False
    assert bline_caps.supports_llama_settings is False
    assert bline_caps.supports_context_estimate is False
    assert bline_caps.editable_fields == ("env", "idle_unload_minutes", "bline_preset")
    assert bline_caps.no_tuning_reason == BLINE_NO_TUNING
    assert bline_caps.settings_reason == BLINE_SETTINGS_REASON
    assert bline_caps.settings_hint == BLINE_SETTINGS_HINT
    assert "embedding" not in str(bline_caps.to_dict())

    custom_caps = engine_capabilities("custom_engine")
    assert custom_caps.engine == "custom_engine"
    assert custom_caps.label == "custom_engine"
    assert custom_caps.supports_tuning is False
    assert custom_caps.supports_llama_settings is False
    assert "custom_engine" in custom_caps.no_tuning_reason
    assert "custom_engine" in custom_caps.settings_reason
    assert "custom_engine" in custom_caps.settings_hint
    assert custom_caps.editable_fields == ("env", "idle_unload_minutes")


async def test_autotuner_leaves_bline_alone_and_still_picks_llama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = _make_cfg(tmp_path)
    bline_model = cfg.models[0]
    bline_model.tune_state = "tuned"
    bline_model.tune_fingerprint = "stale-fp"
    bline_model.tuned_at = 123.0

    fp_calls: list[str] = []
    monkeypatch.setattr(
        "arc_llama.autotune.compute_fingerprint",
        lambda model, *_a, **_k: fp_calls.append(model.name) or "new-fp",
    )

    reset_tuned_state_if_stale(cfg, bline_model, "1.4.0")
    assert fp_calls == []
    assert bline_model.tune_state == "tuned"
    assert bline_model.tune_fingerprint == "stale-fp"

    bline_model.tune_state = "untuned"
    router = MagicMock(inflight=0, last_activity=0.0, resources=None)
    tuner = Autotuner(cfg, router, version="1.4.0")
    for _ in range(10):
        tuner.bump_use("qwen4")

    assert tuner.queue_now("qwen4") is False
    assert tuner._pick_candidate() is None

    sweep_calls: list[str] = []

    async def fake_sweep(model: ModelConfig) -> None:
        sweep_calls.append(model.name)

    monkeypatch.setattr(tuner, "_run_sweep", fake_sweep)
    await tuner._tick()
    assert sweep_calls == []

    # Direct defensive call to _run_sweep is also a no-op.
    real_tuner = Autotuner(cfg, router, version="1.4.0")
    await real_tuner._run_sweep(bline_model)
    assert real_tuner.running_model is None

    # A llama.cpp model in the same config is still picked normally.
    tuner.bump_use("llama")
    picked = tuner._pick_candidate()
    assert picked is not None and picked.name == "llama"


async def test_backend_guards_for_tune_mtp_speculation_caps_and_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    bline_model = cfg.models[0]
    llama_model = cfg.models[1]
    caps = ServerCaps(probed=True, supports_mtp=True, supports_draft_confidence=True)

    report = await tune_model("http://127.0.0.1:1", "qwen4", cfg=cfg)
    assert report.error == BLINE_NO_TUNING

    with pytest.raises(ValueError, match="B-Line sets itself up"):
        validate_mtp(bline_model, caps)
    with pytest.raises(ValueError, match="B-Line sets itself up"):
        await tune_mtp(cfg, bline_model, caps, server_url="http://127.0.0.1:1", config_path=cfg_path)

    # B-Line is ignored both as a speculation target and as a candidate draft.
    assert discover_drafts(cfg, bline_model) == []
    # Give llama a larger weight name and bline a matching qwen family name to prove engine check wins.
    llama_model.name = "qwen-big"
    assert discover_drafts(cfg, llama_model) == []

    probe_mock = MagicMock(side_effect=AssertionError("must not probe B-Line with llama-server"))
    monkeypatch.setattr("arc_llama.launcher.probe_server_caps", probe_mock)
    monkeypatch.setattr("arc_llama.server_caps.probe_server_caps", probe_mock)
    probed = launcher.probe_model_caps(cfg, bline_model)
    assert probed.probed is False
    assert probed.supports_speculative is False
    assert probed.probe_error == BLINE_NO_TUNING
    probe_mock.assert_not_called()

    sweep = await benchmark_sweep(
        "http://127.0.0.1:1",
        "qwen4",
        ctx_values=[4096],
        kv_types=["f16"],
        cfg=cfg,
    )
    assert len(sweep) == 1
    assert sweep[0].error == BLINE_NO_TUNING


def test_cli_commands_refuse_or_skip_bline_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    runner = CliRunner()
    base = ["--config", str(cfg_path)]

    # benchmark --sweep-ctx (text and JSON)
    res = runner.invoke(cli_mod.cli, [*base, "benchmark", "qwen4", "--sweep-ctx", "4096,8192"])
    assert res.exit_code == 1
    assert BLINE_NO_TUNING in res.output

    res_json = runner.invoke(
        cli_mod.cli, [*base, "benchmark", "qwen4", "--sweep-kv", "f16,q8_0", "--json"]
    )
    assert res_json.exit_code == 1
    payload = json.loads(res_json.output)
    assert payload[0]["error"] == BLINE_NO_TUNING

    # tune --status shows n/a (B-Line)
    res_status = runner.invoke(cli_mod.cli, [*base, "tune", "--status"])
    assert res_status.exit_code == 0
    assert "n/a (B-Line)" in res_status.output

    # tune --all on B-Line-only config skips cleanly without running tune_all.
    _, only_bline_path = _make_cfg(tmp_path / "only", include_llama=False)
    called_tune_all: list[list[str]] = []

    async def fake_tune_all(_url: str, names: list[str], **_k):
        called_tune_all.append(names)
        return [TuneReport(model=n, target="balanced") for n in names]

    monkeypatch.setattr("arc_llama.tune.tune_all", fake_tune_all)
    res_all_only = runner.invoke(
        cli_mod.cli, ["--config", str(only_bline_path), "tune", "--all"]
    )
    assert res_all_only.exit_code == 0
    assert called_tune_all == []
    assert "qwen4" in res_all_only.output
    assert BLINE_NO_TUNING in res_all_only.output

    # tune --all on mixed config skips qwen4 and tunes llama.
    res_all_mixed = runner.invoke(cli_mod.cli, [*base, "tune", "--all"])
    assert res_all_mixed.exit_code == 0
    assert called_tune_all == [["llama"]]
    assert "Skipping non-tunable model(s): qwen4" in res_all_mixed.output

    # tune MODEL fails with plain reason.
    res_single = runner.invoke(cli_mod.cli, [*base, "tune", "qwen4"])
    assert res_single.exit_code == 1
    assert BLINE_NO_TUNING in res_single.output

    # speculative MODEL and speculative llama --draft qwen4
    res_spec = runner.invoke(cli_mod.cli, [*base, "speculative", "qwen4"])
    assert res_spec.exit_code != 0
    assert BLINE_NO_TUNING in res_spec.output

    res_spec_draft = runner.invoke(
        cli_mod.cli, [*base, "speculative", "llama", "--draft", "qwen4"]
    )
    assert res_spec_draft.exit_code != 0
    assert "B-Line" in res_spec_draft.output
    assert "llama.cpp draft model" in res_spec_draft.output

    # recipes lookup/apply and _emit_recipe_submission
    res_lookup = runner.invoke(cli_mod.cli, [*base, "recipes", "lookup", "qwen4"])
    assert res_lookup.exit_code == 1
    assert BLINE_NO_TUNING in res_lookup.output

    res_apply = runner.invoke(cli_mod.cli, [*base, "recipes", "apply", "qwen4"])
    assert res_apply.exit_code != 0
    assert BLINE_NO_TUNING in res_apply.output

    ctx = click.Context(cli_mod.cli)
    ctx.obj = {"config_path": cfg_path}
    cli_mod._emit_recipe_submission(ctx, cfg, TuneReport(model="qwen4", target="balanced"))
    assert not (tmp_path / "shared-recipes").exists()

    # context MODEL refused for B-Line
    res_ctx = runner.invoke(cli_mod.cli, [*base, "context", "qwen4"])
    assert res_ctx.exit_code != 0
    assert BLINE_SETTINGS_REASON in res_ctx.output

    # model-runtime refuses llama-server/oneAPI overrides but allows --env
    res_rt_bad = runner.invoke(
        cli_mod.cli, [*base, "model-runtime", "qwen4", "--llama-server", "/bin/x"]
    )
    assert res_rt_bad.exit_code != 0
    assert BLINE_SETTINGS_REASON in res_rt_bad.output

    res_rt_oneapi = runner.invoke(
        cli_mod.cli, [*base, "model-runtime", "qwen4", "--oneapi-setvars", "/opt/setvars.sh"]
    )
    assert res_rt_oneapi.exit_code != 0
    assert BLINE_SETTINGS_REASON in res_rt_oneapi.output

    res_rt_env = runner.invoke(
        cli_mod.cli, [*base, "model-runtime", "qwen4", "--env", "FOO=bar"]
    )
    assert res_rt_env.exit_code == 0, res_rt_env.output
    assert "Engine: B-Line" in res_rt_env.output
    assert "Runtime:" not in res_rt_env.output
    assert "oneAPI:" not in res_rt_env.output
    assert "FOO" in res_rt_env.output


def test_server_exposes_engine_capabilities_and_enforces_edit_allowlist(tmp_path: Path) -> None:
    cfg, cfg_path = _make_cfg(tmp_path)
    app = create_app(cfg, config_path=cfg_path)
    headers = {"Authorization": "Bearer secret"}

    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        v1_models = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert v1_models["qwen4"]["metadata"]["engine"] == "bline"
        assert v1_models["qwen4"]["metadata"]["engine_capabilities"]["supports_tuning"] is False
        assert "embedding" not in str(v1_models["qwen4"])
        assert v1_models["llama"]["metadata"]["engine"] == "llama_cpp"
        assert v1_models["llama"]["metadata"]["engine_capabilities"]["supports_tuning"] is True

        admin_status = {m["name"]: m for m in client.get("/admin/status", headers=headers).json()["models"]}
        assert admin_status["qwen4"]["engine"] == "bline"
        assert admin_status["qwen4"]["engine_capabilities"]["editable_fields"] == [
            "env",
            "idle_unload_minutes",
            "bline_preset",
        ]

        tune_status = {
            m["name"]: m for m in client.get("/admin/tune/status", headers=headers).json()["models"]
        }
        assert tune_status["qwen4"]["engine"] == "bline"
        assert tune_status["qwen4"]["supports_tuning"] is False
        assert tune_status["qwen4"]["no_tuning_reason"] == BLINE_NO_TUNING
        assert tune_status["llama"]["supports_tuning"] is True

        tune_resp = client.post("/admin/tune/qwen4", headers=headers)
        assert tune_resp.status_code == 400
        assert tune_resp.json()["detail"] == BLINE_NO_TUNING

        bad_edit = client.post("/admin/models/qwen4/edit", headers=headers, json={"ctx": 4096})
        assert bad_edit.status_code == 400
        assert bad_edit.json()["detail"] == BLINE_SETTINGS_REASON

        ok_edit = client.post(
            "/admin/models/qwen4/edit",
            headers=headers,
            json={"idle_unload_minutes": 10, "env": {"FOO": "bar"}},
        )
        assert ok_edit.status_code == 200, ok_edit.text
        assert cfg.models[0].idle_unload_minutes == 10
        assert cfg.models[0].env == {"FOO": "bar"}


async def test_tui_shows_na_and_blocks_recipe_edit_for_bline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from textual.widgets import DataTable

    bline_caps = engine_capabilities("bline").to_dict()
    llama_caps = engine_capabilities("llama_cpp").to_dict()
    payload = {
        "server": {"host": "127.0.0.1", "port": 11437, "single_resident": False},
        "gpus": [],
        "models": [
            {
                "name": "qwen4",
                "engine": "bline",
                "engine_capabilities": bline_caps,
                "loaded": False,
                "tune_state": "untuned",
                "gpu_pci_slot": SLOT,
                "port": 18990,
                "ctx": None,
                "path": "/models/bline/qwen4",
            },
            {
                "name": "llama",
                "engine": "llama_cpp",
                "engine_capabilities": llama_caps,
                "loaded": False,
                "tune_state": "untuned",
                "gpu_pci_slot": SLOT,
                "port": 18991,
                "ctx": 8192,
                "cache_type_k": "f16",
                "cache_type_v": "q8_0",
                "path": "/models/llama.gguf",
            },
        ],
        "upstreams": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/session-token":
            return httpx.Response(200, json={"admin_token": "tok"})
        return httpx.Response(200, json=payload)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        tui.httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs),
    )

    app = tui.ArcLlamaTUI("http://127.0.0.1:11437")
    async with app.run_test() as pilot:
        await pilot.pause()

        models = app.query_one("#models", DataTable)
        assert models.get_row_at(0)[1].plain == "n/a"
        assert models.get_row_at(1)[1].plain == "untuned"

        models.move_cursor(row=0)
        app.action_edit_selected()
        await pilot.pause()
        assert not isinstance(app.screen, tui.EditRecipeScreen)
        bar = app.query_one("#status-bar", tui.StatusBar)
        assert BLINE_SETTINGS_REASON in bar.render().plain

        models.move_cursor(row=1)
        app.action_edit_selected()
        await pilot.pause()
        assert isinstance(app.screen, tui.EditRecipeScreen)
        await app.pop_screen()
