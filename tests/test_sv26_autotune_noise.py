"""Tests for SV26: auto-tune noise margin, forced-reload re-measurement, and server force_reload."""

from __future__ import annotations

from pathlib import Path

import httpx
from rich.console import Console

from arc_llama.benchmark import BenchmarkResult
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, TuneConfig
from arc_llama.server import create_app
from arc_llama.tune import NO_REAL_DIFF_NOTE, print_report, tune_model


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


def _res(pp: float, gen: float) -> BenchmarkResult:
    return BenchmarkResult(
        model="m",
        ctx=8192,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        prompt_tokens=1024,
        gen_tokens=64,
        prompt_eval_tok_s=pp,
        generation_tok_s=gen,
    )


class _NoisyHarness:
    def __init__(self, sequences: dict[tuple, list[tuple[float, float]]], cfg: Config):
        self.sequences = {k: list(v) for k, v in sequences.items()}
        self.counts: dict[tuple, int] = {}
        self.state: dict = dict(cfg.models[0].recipe or {})
        self.edits_seen: list[dict] = []

    def _key(self) -> tuple:
        return (
            self.state.get("cache_type_k", "f16"),
            self.state.get("ubatch_size", 512),
            self.state.get("flash_attn"),
        )

    async def apply(self, _client, _model_name, edits):
        self.edits_seen.append(dict(edits))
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
        pp, gen = seq[min(idx, len(seq) - 1)]
        return _res(pp, gen)


async def test_noisy_equal_configs_keep_incumbent_and_explain(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = _make_cfg(tmp_path)
    # Baseline q8_0 and candidate f16 have equal true mean (~1000, ~40), but run 1 gives f16 a lucky +12% spike.
    base = ("q8_0", 512, None)
    cand = ("f16", 512, None)
    harness = _NoisyHarness(
        {
            base: [(960.0, 38.0), (1030.0, 42.0), (1010.0, 40.0)],
            cand: [(1080.0, 43.0), (950.0, 37.0), (990.0, 39.0)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr("arc_llama.tune.build_stages", lambda *_a, **_kw: [
        [__import__("arc_llama.tune", fromlist=["TuneStep"]).TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]
    ])

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.error is None
    assert report.best_edits == {}
    assert not report.applied
    assert any(s.skipped_reason == NO_REAL_DIFF_NOTE for s in report.steps)
    # Re-measurement forced reloads without persisting trials.
    reloads = [e for e in harness.edits_seen if e.get("force_reload") is True]
    assert len(reloads) == 4
    assert all(e.get("persist") is False for e in reloads)
    assert harness.counts[base] == 3
    assert harness.counts[cand] == 3

    buf_console = Console(file=None, record=True)
    monkeypatch.setattr("rich.console.Console", lambda *a, **kw: buf_console)
    print_report(report)
    rendered = buf_console.export_text().lower()
    assert NO_REAL_DIFF_NOTE in rendered


async def test_noisy_real_15pct_win_is_adopted(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_cfg(tmp_path)
    base = ("q8_0", 512, None)
    cand = ("f16", 512, None)
    harness = _NoisyHarness(
        {
            base: [(980.0, 39.0), (1020.0, 41.0), (1000.0, 40.0)],
            cand: [(1130.0, 45.0), (1180.0, 47.0), (1150.0, 46.0)],
        },
        cfg,
    )
    monkeypatch.setattr("arc_llama.tune._apply_edits", harness.apply)
    monkeypatch.setattr("arc_llama.tune.benchmark_model", harness.bench)
    monkeypatch.setattr("arc_llama.tune.build_stages", lambda *_a, **_kw: [
        [__import__("arc_llama.tune", fromlist=["TuneStep"]).TuneStep(label="kv=f16", edits={"cache_type_k": "f16", "cache_type_v": "f16"})]
    ])

    report = await tune_model("http://127.0.0.1:11437", "m", cfg=cfg)
    assert report.error is None
    assert report.best_edits == {"cache_type_k": "f16", "cache_type_v": "f16"}
    assert report.applied is True
    assert harness.counts[base] == 3
    assert harness.counts[cand] == 3


async def test_admin_edit_force_reload_rebuilds_unchanged_recipe(tmp_path: Path) -> None:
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
            assert rebuilds == []
            # With force_reload=True, rebuild runs even though the signature is unchanged.
            r2 = await ac.post(
                "/admin/models/m/edit",
                json={"cache_type_k": "q8_0", "persist": False, "force_reload": True},
                headers=hdr,
            )
            assert r2.status_code == 200
            assert rebuilds == ["m"]
