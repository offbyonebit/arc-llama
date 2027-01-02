"""Tests for SV26: auto-tune noise margin, forced-reload re-measurement, and server force_reload."""

from __future__ import annotations

import io
import math
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from rich.console import Console

import arc_llama.tune as tune_mod
from arc_llama.benchmark import BenchmarkResult
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, TuneConfig
from arc_llama.server import create_app
from arc_llama.tune import (
    NO_REAL_DIFF_NOTE,
    REMEASURE_FAILED_NOTE,
    TuneStep,
    print_report,
    score_result,
    tune_model,
)


def _make_cfg(tmp_path: Path) -> Config:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="tok"),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="bmg-g21", vram_mb=24576, name="Arc B60")],
        models=[
            ModelConfig(
                name="m",
                path=str(gguf),
                gpu_pci_slot="0000:03:00.0",
                port=18080,
                recipe={"ctx": 8192, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            )
        ],
        tune=TuneConfig(auto=False),
    )
    cfg.paths.state_dir = str(tmp_path)
    return cfg


def _res(pp: float, gen: float, *, error: str | None = None) -> BenchmarkResult:
    return BenchmarkResult(
        model="m",
        ctx=8192,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        prompt_tokens=1024,
        gen_tokens=64,
        prompt_eval_tok_s=pp,
        generation_tok_s=gen,
        error=error,
    )


def _capture_report(monkeypatch: pytest.MonkeyPatch, report) -> str:
    buf = io.StringIO()
    buf_console = Console(file=buf, width=120, record=True)
    monkeypatch.setattr("rich.console.Console", lambda *a, **kw: buf_console)
    print_report(report)
    return buf_console.export_text()


class _NoisyHarness:
    def __init__(
        self,
        sequences: dict[tuple, list[tuple[float, float] | str]],
        cfg: Config,
        *,
        on_bench=None,
    ):
        self.sequences = {k: list(v) for k, v in sequences.items()}
        self.counts: dict[tuple, int] = {}
        self.state: dict = dict(cfg.models[0].recipe or {})
        self.edits_seen: list[dict] = []
        self.on_bench = on_bench

    def _key(self) -> tuple:
        return (
            self.state.get("cache_type_k", "f16"),
            self.state.get("ubatch_size", 512),
            self.state.get("flash_attn"),
            self.state.get("n_cpu_moe"),
            tuple(self.state.get("override_tensor") or ()),
        )

    async def apply(self, _client, _model_name, edits):
        self.edits_seen.append(dict(edits))
        if edits.get("override_tensor"):
            self.state.pop("n_cpu_moe", None)
        elif edits.get("n_cpu_moe"):
            self.state.pop("override_tensor", None)
        for k, v in edits.items():
            if k in ("persist", "force_reload"):
                continue
            if v is None:
                self.state.pop(k, None)
            else:
                self.state[k] = v
        return None

    async def bench(self, *_a, **_kw):
        key = self._key()
        idx = self.counts.get(key, 0)
        self.counts[key] = idx + 1
        seq = self.sequences.get(key, [(100.0, 20.0)])
        entry = seq[min(idx, len(seq) - 1)]
        if self.on_bench is not None:
            self.on_bench(key, idx)
        if isinstance(entry, str):
            return _res(0.0, 0.0, error=entry)
        pp, gen = entry
        return _res(pp, gen)


def _patch_offload(monkeypatch: pytest.MonkeyPatch, *, n_layers: int = 8, n_min: int = 5, ot_pats: list[str] | None = None) -> None:
    import arc_llama.workload as wl

    monkeypatch.setattr(
        "arc_llama.server_caps.probe_server_caps",
        lambda path, **_kw: type(
            "C", (), {"supports_flash_attn": False, "flash_attn_takes_value": True}
        )(),
    )
    monkeypatch.setattr(wl, "target_ctx", lambda cfg: None)
    monkeypatch.setattr(wl, "score_priority", lambda cfg: None)
    monkeypatch.setattr(wl, "deep_prompt_tokens", lambda cfg, recipe: None)
    monkeypatch.setattr(wl, "stage_is_depth_sensitive", lambda axes: False)
    monkeypatch.setattr(
        tune_mod,
        "_probe_offload_info",
        lambda model, gpu: tune_mod._OffloadInfo(n_layers=n_layers, vram_mb=16000),
    )
    monkeypatch.setattr(tune_mod, "min_moe_offload_layers", lambda *a, **kw: n_min)
    if ot_pats is None:
        monkeypatch.setattr(tune_mod, "weight_tensor_table", lambda path: {})
    else:
        monkeypatch.setattr(tune_mod, "weight_tensor_table", lambda path: {"t": 1024 * 1024})
        monkeypatch.setattr(tune_mod, "propose_override_tensor_patterns", lambda table: list(ot_pats))
        monkeypatch.setattr(tune_mod, "validate_override_patterns", lambda table, pats: (True, ""))
        monkeypatch.setattr(tune_mod, "override_tensor_saved_bytes", lambda table, pats: 1024 * 1024)
        monkeypatch.setattr(tune_mod, "_estimate_model_vram_mb", lambda *a, **kw: 1000)


def test_score_result_rejects_non_finite() -> None:
    assert score_result(_res(math.nan, 40.0), "balanced") is None
    assert score_result(_res(1000.0, math.inf), "balanced") is None
    assert score_result(_res(1000.0, math.nan), "generation") is None
    assert score_result(_res(math.inf, 40.0), "prompt") is None


async def test_noisy_equal_configs_keep_incumbent_and_explain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand = ("f16", 512, None, None, ())
    harness = _NoisyHarness(
        {
            base: [(960.0, 38.0), (1030.0, 42.0), (1010.0, 40.0)],
            cand: [(1080.0, 43.0), (950.0, 37.0), (990.0, 39.0)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [[TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]],
    )

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.error is None
    assert report.best_edits == {}
    assert not report.applied
    reloads = [e for e in harness.edits_seen if e.get("force_reload") is True]
    assert len(reloads) == 4
    assert all(e.get("persist") is False for e in reloads)
    assert harness.counts[base] == 3
    assert harness.counts[cand] == 3

    # Both baseline and candidate steps hold their confirmed median BenchmarkResults.
    base_step = report.steps[0]
    cand_step = report.steps[1]
    assert base_step.result is not None and base_step.result.prompt_eval_tok_s == 1010.0
    assert report.baseline is not None and report.baseline.prompt_eval_tok_s == 1010.0
    assert report.best is not None and report.best.prompt_eval_tok_s == 1010.0
    assert cand_step.result is not None and cand_step.result.prompt_eval_tok_s == 990.0
    assert cand_step.skipped_reason == NO_REAL_DIFF_NOTE

    rendered = _capture_report(monkeypatch, report)
    assert NO_REAL_DIFF_NOTE in rendered
    assert "No real difference, kept yours." in rendered


async def test_noisy_real_15pct_win_is_adopted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand = ("f16", 512, None, None, ())
    harness = _NoisyHarness(
        {
            base: [(980.0, 39.0), (1020.0, 41.0), (1000.0, 40.0)],
            cand: [(1130.0, 45.0), (1180.0, 47.0), (1150.0, 46.0)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [[TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]],
    )

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.error is None
    assert report.best_edits == {"cache_type_k": "f16", "cache_type_v": "f16"}
    assert report.applied is True
    reloads = [e for e in harness.edits_seen if e.get("force_reload") is True]
    assert len(reloads) == 4
    assert all(e.get("persist") is False for e in reloads)
    assert harness.counts[base] == 3
    assert harness.counts[cand] == 3
    # Confirmed median result used for best and baseline.
    assert report.baseline is not None and report.baseline.prompt_eval_tok_s == 1000.0
    assert report.best is not None and report.best.prompt_eval_tok_s == 1150.0
    final_edit = harness.edits_seen[-1]
    assert "persist" not in final_edit
    assert "force_reload" not in final_edit
    assert final_edit["cache_type_k"] == "f16"
    assert final_edit["cache_type_v"] == "f16"


async def test_clear_win_skips_remeasure_and_baseline_win_omits_no_diff_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand = ("f16", 512, None, None, ())
    harness = _NoisyHarness(
        {
            base: [(1000.0, 40.0)],
            cand: [(1300.0, 52.0)],  # +30% >= TUNE_CONFIRM_MARGIN (20%)
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [[TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]],
    )
    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.best_edits == {"cache_type_k": "f16", "cache_type_v": "f16"}
    assert [e for e in harness.edits_seen if e.get("force_reload")] == []
    assert harness.counts[base] == 1
    assert harness.counts[cand] == 1

    # Negative print_report check: clearly slower candidate does not print noise note.
    slow_harness = _NoisyHarness({base: [(1000.0, 40.0)], cand: [(800.0, 32.0)]}, cfg)
    monkeypatch.setattr("arc_llama.tune._apply_edits", slow_harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", slow_harness.bench)
    slow_report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    rendered = _capture_report(monkeypatch, slow_report)
    assert "No real difference, kept yours." not in rendered
    assert "Baseline recipe is already the best" in rendered


@pytest.mark.parametrize("failing_side", ["candidate", "incumbent"])
async def test_failed_remeasurements_keep_incumbent_with_failure_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_side: str
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand = ("f16", 512, None, None, ())
    seqs: dict[tuple, list[tuple[float, float] | str]]
    if failing_side == "candidate":
        seqs = {
            base: [(1000.0, 40.0), (1010.0, 40.0), (990.0, 40.0)],
            cand: [(1120.0, 45.0), "oom", "oom"],
        }
    else:
        seqs = {
            base: [(1000.0, 40.0), "timeout", "timeout"],
            cand: [(1120.0, 45.0), (1140.0, 46.0), (1130.0, 45.0)],
        }
    harness = _NoisyHarness(seqs, cfg)
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [[TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]],
    )

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.best_edits == {}
    assert not report.applied
    assert any(s.skipped_reason == REMEASURE_FAILED_NOTE for s in report.steps)
    rendered = _capture_report(monkeypatch, report)
    assert REMEASURE_FAILED_NOTE in rendered
    assert "Re-measurement failed, kept yours." in rendered
    assert "No real difference, kept yours." not in rendered


async def test_abort_after_fourth_remeasurement_prevents_adoption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand = ("f16", 512, None, None, ())
    aborted = False

    def trigger_abort(key: tuple, idx: int) -> None:
        nonlocal aborted
        if key == cand and idx == 2:
            aborted = True

    harness = _NoisyHarness(
        {
            base: [(980.0, 39.0), (1000.0, 40.0), (1000.0, 40.0)],
            cand: [(1120.0, 45.0), (1160.0, 46.0), (1160.0, 46.0)],
        },
        cfg,
        on_bench=trigger_abort,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [[TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]],
    )

    report = await tune_model(
        "http://127.0.0.1:11437", "m", cfg=cfg, should_abort=lambda: aborted
    )
    assert report.aborted is True
    assert report.best_edits == {}
    assert not report.applied
    assert harness.counts[cand] == 3


async def test_offload_below_and_ot_refinement_confirm_and_clear_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    _patch_offload(monkeypatch, n_layers=8, n_min=5, ot_pats=["p1"])
    base = ("q8_0", 512, None, None, ())
    moe5 = ("q8_0", 512, None, 5, ())
    moe4 = ("q8_0", 512, None, 4, ())
    ot_p1 = ("q8_0", 512, None, None, ("p1",))
    harness = _NoisyHarness(
        {
            base: [(100.0, 10.0)],
            # below-probe (n_cpu_moe=4) spikes +10% initially, then fails noise check
            moe5: [(200.0, 20.0), (210.0, 21.0), (205.0, 20.5), (205.0, 20.5), (205.0, 20.5)],
            moe4: [(220.0, 22.0), (195.0, 19.5), (200.0, 20.0)],
            # -ot candidate beats moe5 by ~12% across 3 runs -> adopted, moe5 chosen cleared
            ot_p1: [(230.0, 23.0), (235.0, 23.5), (228.0, 22.8)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr("arc_llama.tune.build_stages", lambda *_a, **_kw: [])

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.error is None
    assert report.best_edits == {"override_tensor": ["p1"]}
    chosen_steps = [s for s in report.steps if s.chosen]
    assert [s.label for s in chosen_steps] == ["-ot p1"]
    below_step = next(s for s in report.steps if s.label == "n_cpu_moe=4")
    assert below_step.skipped_reason == NO_REAL_DIFF_NOTE
    rendered = _capture_report(monkeypatch, report)
    assert rendered.count("◀ chosen") == 1


async def test_multistage_cache_uses_confirmed_incumbent_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None, None, ())
    cand1 = ("f16", 512, None, None, ())
    cand2 = ("q8_0", 1024, None, None, ())
    # Baseline initially rolls low (960/38), true median is 1050/42.
    # Stage 1 (f16) forces re-measurement, confirming baseline median=1050/42.
    # Stage 2 (ubatch=1024) rolls 1220/48: >20% above stale 960/38, but only +16%
    # above confirmed 1050/42 -> must trigger re-measurement using the updated cache!
    harness = _NoisyHarness(
        {
            base: [(960.0, 38.0), (1080.0, 44.0), (1050.0, 42.0), (1050.0, 42.0), (1050.0, 42.0)],
            cand1: [(1080.0, 43.0), (980.0, 39.0), (1020.0, 41.0)],
            cand2: [(1220.0, 48.0), (990.0, 40.0), (1030.0, 41.0)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr(
        "arc_llama.tune.build_stages",
        lambda *_a, **_kw: [
            [TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})],
            [TuneStep(label="ubatch=1024", edits={"ubatch_size": 1024})],
        ],
    )

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.best_edits == {}
    assert harness.counts[cand2] == 3
    assert all(s.skipped_reason == NO_REAL_DIFF_NOTE for s in report.steps if s.label in ("kv=f16", "ubatch=1024"))


async def test_admin_edit_force_reload_rebuilds_unchanged_recipe_and_pg26(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    app = create_app(cfg, plugins=[])
    rebuilds: list[str] = []

    async def fake_rebuild(name: str):
        rebuilds.append(name)
        return True, False

    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        app.state.router.rebuild_model = fake_rebuild
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app, client=("127.0.0.1", 1234)),
            base_url="http://test",
        ) as ac:
            hdr = {"Authorization": "Bearer tok"}
            # Without force_reload, identical recipe skips rebuild (SV24).
            r1 = await ac.post(
                "/admin/models/m/edit",
                json={"cache_type_k": "q8_0", "persist": False},
                headers=hdr,
            )
            assert r1.status_code == 200
            assert r1.json()["rebuilt"] is False
            assert rebuilds == []

            # With force_reload=True and persist=False, rebuild runs and PG26 state stays intact.
            app.state.model_reload_errors["m"] = "prev err"
            app.state.model_last_good_settings["m"] = {"recipe": {"ctx": 4096}}
            r2 = await ac.post(
                "/admin/models/m/edit",
                json={"cache_type_k": "q8_0", "persist": False, "force_reload": True},
                headers=hdr,
            )
            assert r2.status_code == 200
            assert r2.json()["rebuilt"] is True
            assert rebuilds == ["m"]
            assert app.state.model_reload_errors["m"] == "prev err"
            assert app.state.model_last_good_settings["m"] == {"recipe": {"ctx": 4096}}

            # If rebuild_model raises on persist=True, PG26 previous error/last_good are restored.
            async def boom(_name: str):
                raise RuntimeError("boom")

            with patch.object(app.state.router, "rebuild_model", side_effect=boom):
                with pytest.raises(RuntimeError, match="boom"):
                    await ac.post(
                        "/admin/models/m/edit",
                        json={"cache_type_k": "q8_0", "persist": True, "force_reload": True},
                        headers=hdr,
                    )
            assert app.state.model_reload_errors["m"] == "prev err"
            assert app.state.model_last_good_settings["m"] == {"recipe": {"ctx": 4096}}
            assert "m" not in app.state.model_reloading
