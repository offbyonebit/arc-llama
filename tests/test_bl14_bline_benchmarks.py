"""Regression tests for B-Line benchmarking, cache exclusion, and engine build reporting (BL14)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama import benchmark as bench_mod
from arc_llama import cli as cli_mod
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
from arc_llama.launcher import LaunchPlan, LlamaServer
from arc_llama.router import Router
from arc_llama.server import create_app

SLOT = "0000:03:00.0"


def _make_cfg(tmp_path: Path, *, engine: str = "bline") -> Config:
    model_path = tmp_path / ("pack" if engine == "bline" else "model.gguf")
    if engine == "bline":
        model_path.mkdir(parents=True, exist_ok=True)
        drafter = tmp_path / "drafter"
        drafter.mkdir(parents=True, exist_ok=True)
        drafter_path = str(drafter)
        preset = "qwen4-35b-a3b-24gb"
    else:
        model_path.write_bytes(b"GGUF" + bytes(128))
        drafter_path = ""
        preset = ""
    cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11437, admin_token="admin-secret"),
        gpus=[GPUConfig(pci_slot=SLOT, sycl_index=0, arch="battlemage", vram_mb=24382, name="Arc B60")],
        models=[
            ModelConfig(
                name="qwen4" if engine == "bline" else "llama",
                path=str(model_path),
                drafter_path=drafter_path,
                port=18990 if engine == "bline" else 18991,
                gpu_pci_slot=SLOT,
                engine=engine,
                bline_preset=preset,
                recipe={"ctx": 32768, "cache_type_k": "q8_0", "cache_type_v": "q8_0"},
            )
        ],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.llama_server = str(tmp_path / "missing-llama-server")
    return cfg


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class _TimedSSEStream:
    """Async context manager yielding SSE lines while advancing a fake clock."""

    def __init__(
        self,
        clock: _FakeClock,
        status_code: int,
        events: list[tuple[float, str]],
    ) -> None:
        self._clock = clock
        self.status_code = status_code
        self._events = events

    async def __aenter__(self) -> _TimedSSEStream:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("POST", "http://test"),
                response=httpx.Response(self.status_code),
            )

    async def aiter_lines(self) -> AsyncIterator[str]:
        for dt, line in self._events:
            self._clock.now += dt
            yield line


class _FakeBLineBenchClient:
    def __init__(
        self,
        clock: _FakeClock,
        *,
        prefill_s: float = 0.8,
        decode_s: float = 0.2,
        build: str | None = "v1.5.14",
        admin_status_code: int = 200,
        admin_status_payload: Any = None,
        cached_on_calls: Callable[[int, str], int] | None = None,
        reject_completions_status: int | None = None,
    ) -> None:
        self.clock = clock
        self.prefill_s = prefill_s
        self.decode_s = decode_s
        self.build = build
        self.admin_status_code = admin_status_code
        self.admin_status_payload = admin_status_payload
        self.cached_on_calls = cached_on_calls
        self.reject_completions_status = reject_completions_status
        self.seen_prefixes: set[str] = set()
        self.stream_calls: list[tuple[str, dict[str, Any]]] = []
        self.post_calls: list[tuple[str, dict[str, Any]]] = []
        self.get_calls: list[tuple[str, dict[str, str]]] = []
        self.headers: dict[str, str] = {}
        self._measure_idx = 0

    async def __aenter__(self) -> _FakeBLineBenchClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def aclose(self) -> None:
        return None

    async def get(self, path: str, **kwargs: Any) -> httpx.Response:
        req_headers = dict(kwargs.get("headers") or self.headers)
        self.get_calls.append((path, req_headers))
        if path == "/admin/status":
            payload = (
                self.admin_status_payload
                if self.admin_status_payload is not None
                else {"models": [{"name": "qwen4", "pid": None, "engine_build": self.build}]}
            )
            return httpx.Response(self.admin_status_code, json=payload)
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen4", "metadata": {"engine_build": self.build}}]},
            )
        return httpx.Response(404)

    async def post(self, path: str, json: dict[str, Any] | None = None, **_kwargs: Any) -> httpx.Response:
        body = json or {}
        self.post_calls.append((path, body))
        if path.startswith("/admin/load"):
            return httpx.Response(200, json={"loaded": True})
        if path.startswith("/admin/idle-hold"):
            return httpx.Response(200, json={"id": "benchmark"})
        # Warm-up response has no `timings`, mimicking B-Line.
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8},
            },
            request=httpx.Request("POST", f"http://test{path}"),
        )

    def stream(self, _method: str, path: str, json: dict[str, Any] | None = None, **_kwargs: Any) -> _TimedSSEStream:
        body = json or {}
        self.stream_calls.append((path, body))
        if path == "/v1/completions" and self.reject_completions_status is not None:
            return _TimedSSEStream(self.clock, self.reject_completions_status, [])
        self._measure_idx += 1
        prompt = body["prompt"] if "prompt" in body else body["messages"][0]["content"]
        prefix = prompt[:16]
        is_hit = prefix in self.seen_prefixes
        self.seen_prefixes.add(prefix)
        cached = 400 if is_hit else 0
        if self.cached_on_calls is not None:
            cached = max(cached, self.cached_on_calls(self._measure_idx, path))
        max_tokens = int(body["max_tokens"])
        prompt_tokens = 1024 if len(prompt) > 4000 else 512
        prefill_time = self.prefill_s / 10.0 if cached > 0 else self.prefill_s
        def chunk_fn(text: str) -> str:
            if path == "/v1/completions":
                return f'data: {{"choices":[{{"text":"{text}"}}]}}'
            return f'data: {{"choices":[{{"delta":{{"content":"{text}"}}}}]}}'
        events: list[tuple[float, str]] = []
        if max_tokens <= 1:
            events.append((prefill_time, chunk_fn("a")))
        else:
            events.append((prefill_time, chunk_fn("t1")))
            for i in range(2, 5):
                events.append((self.decode_s / 3.0, chunk_fn(f"t{i}")))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        events.append((0.0, f'data: {{"usage":{json_dumps(usage)}}}'))
        events.append((0.0, "data: [DONE]"))
        return _TimedSSEStream(self.clock, 200, events)


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


async def test_bline_benchmark_separates_prefill_and_decode_and_avoids_cache_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    clock = _FakeClock()
    client = _FakeBLineBenchClient(clock, prefill_s=0.8, decode_s=0.2, build="v1.5.14")
    monkeypatch.setattr(bench_mod.time, "perf_counter", clock)
    monkeypatch.setattr(bench_mod.httpx, "AsyncClient", lambda **_kw: client)
    monkeypatch.setattr(bench_mod, "_find_drm_card", lambda _slot: None)
    monkeypatch.setattr(bench_mod, "_read_vram_used", lambda _p: None)
    monkeypatch.setattr(bench_mod, "_read_vram_total", lambda _p: None)

    result = await bench_mod.benchmark_model(
        "http://127.0.0.1:11437",
        "qwen4",
        prompt_tokens=512,
        gen_tokens=100,
        load=True,
        cfg=cfg,
    )
    assert result.error is None
    assert result.engine == "bline"
    assert result.engine_build == "v1.5.14"
    assert result.prompt_eval_estimated is True
    assert result.generation_estimated is True
    assert result.prompt_eval_tok_s == pytest.approx(512 / 0.8, rel=1e-3)
    assert result.prompt_eval_min_tok_s == pytest.approx(result.prompt_eval_max_tok_s, rel=1e-3)
    assert len(result.prompt_eval_samples) == 3
    # Pure decode excludes the 0.8s prefill (500 tok/s, not 100 tok/s naive wall rate).
    assert result.generation_tok_s == pytest.approx(100 / 0.2, rel=1e-3)
    assert len(result.generation_samples) == 3
    # Streamed requests ask for usage counts and start with unique prefixes.
    assert all(b["stream"] is True for _p, b in client.stream_calls)
    assert all(b["stream_options"] == {"include_usage": True} for _p, b in client.stream_calls)
    seen_prompts = [b["prompt"] if "prompt" in b else b["messages"][0]["content"] for _p, b in client.stream_calls]
    assert len(set(seen_prompts)) == len(seen_prompts)

    # Depth benchmark also separates prefill from decode and reports estimated reading speed.
    depth_client = _FakeBLineBenchClient(clock, prefill_s=0.8, decode_s=0.2)
    rows = await bench_mod.benchmark_depths(
        "http://127.0.0.1:11437",
        "qwen4",
        [512, 1024],
        gen_tokens=100,
        client=depth_client,  # type: ignore[arg-type]
        engine="bline",
    )
    assert len(rows) == 2
    for row in rows:
        assert row.prompt_eval_estimated is True
        assert row.generation_estimated is True
        assert row.prompt_eval_tok_s == pytest.approx(row.depth / 0.8, rel=1e-3)
        assert row.generation_tok_s == pytest.approx(100 / 0.2, rel=1e-3)
        assert row.cached_prompt_tokens == 0


async def test_cached_runs_are_excluded_and_all_cached_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    clock = _FakeClock()
    partial_cache = _FakeBLineBenchClient(
        clock,
        prefill_s=0.8,
        decode_s=0.2,
        cached_on_calls=lambda idx, _path: 256 if idx == 2 else 0,
    )
    monkeypatch.setattr(bench_mod.time, "perf_counter", clock)
    monkeypatch.setattr(bench_mod.httpx, "AsyncClient", lambda **_kw: partial_cache)
    monkeypatch.setattr(bench_mod, "_find_drm_card", lambda _slot: None)
    monkeypatch.setattr(bench_mod, "_read_vram_used", lambda _p: None)
    monkeypatch.setattr(bench_mod, "_read_vram_total", lambda _p: None)

    result = await bench_mod.benchmark_model(
        "http://127.0.0.1:11437", "qwen4", prompt_tokens=512, gen_tokens=100, load=False, cfg=cfg
    )
    assert len(result.prompt_eval_samples) == 2
    assert result.prompt_eval_tok_s == pytest.approx(512 / 0.8, rel=1e-3)

    # All cached: prompt_eval_tok_s stays None (never 0.0 or ValueError).
    all_cached = _FakeBLineBenchClient(
        clock,
        prefill_s=0.8,
        decode_s=0.2,
        cached_on_calls=lambda _idx, _path: 512,
    )
    monkeypatch.setattr(bench_mod.httpx, "AsyncClient", lambda **_kw: all_cached)
    result_all = await bench_mod.benchmark_model(
        "http://127.0.0.1:11437", "qwen4", prompt_tokens=512, gen_tokens=100, load=False, cfg=cfg
    )
    assert result_all.prompt_eval_samples == []
    assert result_all.prompt_eval_tok_s is None
    assert result_all.prompt_eval_min_tok_s is None
    assert result_all.prompt_eval_max_tok_s is None

    # Depth benchmark excludes cached prompt speed while preserving decode.
    rows = await bench_mod.benchmark_depths(
        "http://127.0.0.1:11437",
        "qwen4",
        [512],
        gen_tokens=100,
        client=all_cached,  # type: ignore[arg-type]
        engine="bline",
    )
    assert rows[0].cached_prompt_tokens == 512
    assert rows[0].prompt_eval_tok_s is None
    assert rows[0].generation_tok_s == pytest.approx(100 / 0.2, rel=1e-3)


@pytest.mark.parametrize("status", [404, 405, 501])
async def test_stream_completions_falls_back_to_chat_endpoint(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    clock = _FakeClock()
    client = _FakeBLineBenchClient(clock, prefill_s=0.4, decode_s=0.1, reject_completions_status=status)
    monkeypatch.setattr(bench_mod.time, "perf_counter", clock)
    summary = await bench_mod._measure_generation_summary(
        client, "qwen4", gen_tokens=50, repeats=1, stream=True  # type: ignore[arg-type]
    )
    assert [p for p, _b in client.stream_calls] == ["/v1/completions", "/v1/chat/completions"]
    chat_body = client.stream_calls[1][1]
    assert chat_body["stream"] is True
    assert chat_body["stream_options"] == {"include_usage": True}
    assert "messages" in chat_body and "prompt" not in chat_body
    assert summary.estimated is True
    assert summary.tok_s == pytest.approx(50 / 0.1, rel=1e-3)


async def test_router_and_server_expose_bline_engine_build_and_clear_on_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.models.append(
        ModelConfig(
            name="llama",
            path=str(tmp_path / "m.gguf"),
            port=18991,
            gpu_pci_slot=SLOT,
            engine="llama_cpp",
        )
    )
    (tmp_path / "m.gguf").write_bytes(b"GGUF" + bytes(64))

    real_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer bline-key"
        return httpx.Response(200, json={"data": [{"id": "qwen4", "build": "v1.5.14-abc"}]})

    monkeypatch.setattr(
        "arc_llama.runtime_correctness.httpx.AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    plan = LaunchPlan(
        argv=["docker", "run", "bline"],
        env={},
        backend_url="http://127.0.0.1:18990",
        health_url="http://127.0.0.1:18990/health",
        gpu_pci_slot=SLOT,
        accept_empty_health=True,
        auth_token="bline-key",
    )
    srv = LlamaServer(plan, "qwen4")
    srv.process = SimpleNamespace(pid=1234, poll=lambda: None)  # type: ignore[assignment]
    srv.ready = True
    build = await srv.probe_engine_build()
    assert build == "v1.5.14-abc"
    assert srv.engine_build == "v1.5.14-abc"

    rt = Router(cfg)
    app = create_app(cfg)
    with TestClient(app) as tc:
        app.state.router._servers["qwen4"] = srv
        headers = {"Authorization": f"Bearer {cfg.server.admin_token}"}
        status_models = {m["name"]: m for m in tc.get("/admin/status", headers=headers).json()["models"]}
        assert status_models["qwen4"]["engine_build"] == "v1.5.14-abc"
        assert status_models["llama"]["engine_build"] is None
        v1_models = {m["id"]: m for m in tc.get("/v1/models", headers=headers).json()["data"]}
        assert v1_models["qwen4"]["metadata"]["engine_build"] == "v1.5.14-abc"
        assert v1_models["llama"]["metadata"]["engine_build"] is None

        # Stopping clears engine_build (mark exited before TestClient shutdown runs astop).
        srv.process = SimpleNamespace(pid=1234, poll=lambda: 0)  # type: ignore[assignment]
        srv._finish_stop()
        assert srv.engine_build is None
        status_after = {m["name"]: m for m in tc.get("/admin/status", headers=headers).json()["models"]}
        assert status_after["qwen4"]["engine_build"] is None

    # Ensure router only invokes probe_engine_build for bline models.
    probed: list[str] = []

    class _FakeSrv:
        def __init__(self, name: str) -> None:
            self.name = name
            self.plan = SimpleNamespace(
                backend_url="http://127.0.0.1:18991",
                auth_token=None,
                argv=["fake"],
            )
            self.process = SimpleNamespace(pid=99, poll=lambda: None)
            self._running = False
            self.ready = False
            self.engine_build: str | None = None

        @property
        def is_running(self) -> bool:
            return self._running

        def start(self, log_dir: Path | None = None) -> None:
            self._running = True

        async def wait_ready(self, _timeout: float) -> bool:
            self.ready = True
            return True

        async def astop(self) -> None:
            self._running = False
            self.ready = False

        async def probe_runtime_caps(self) -> None:
            return None

        async def probe_engine_build(self) -> str | None:
            probed.append(self.name)
            self.engine_build = "v1.5.14"
            return self.engine_build

        def tail_log(self, lines: int = 40) -> str:
            return ""

    rt._servers["llama"] = _FakeSrv("llama")  # type: ignore[assignment]
    rt._servers["qwen4"] = _FakeSrv("qwen4")  # type: ignore[assignment]

    async def _noop(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr("arc_llama.router.preflight_launch", lambda *_a, **_k: None)
    monkeypatch.setattr("arc_llama.router.container_engine_pids", lambda *_a, **_k: set())
    monkeypatch.setattr(rt, "_check_vram_fit", lambda *_a, **_k: None)
    monkeypatch.setattr(rt, "recheck_bline", _noop)
    monkeypatch.setattr(rt, "_clear_dead_containers", _noop)
    monkeypatch.setattr(rt.correctness, "is_runtime_changed", lambda _m: False)
    monkeypatch.setattr(rt.correctness, "after_load", _noop)
    await rt.ensure_active("llama")
    assert probed == []
    await rt.ensure_active("qwen4")
    assert probed == ["qwen4"]
    assert rt._servers["qwen4"].engine_build == "v1.5.14"


@pytest.mark.parametrize("status_code", [200, 404])
def test_bline_bench_cli_and_formatting_omit_llamacpp_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status_code: int
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    monkeypatch.setattr(
        bench_mod,
        "llama_cpp_build",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not call llama_cpp_build for B-Line")),
    )
    clock = _FakeClock()
    monkeypatch.setattr(bench_mod.time, "perf_counter", clock)
    fake_stream_client = _FakeBLineBenchClient(
        clock,
        prefill_s=0.8,
        decode_s=0.25,
        build="v1.5.14",
        admin_status_code=status_code,
    )

    def _make_async_client(**kw: Any) -> _FakeBLineBenchClient:
        fake_stream_client.headers = dict(kw.get("headers") or {})
        return fake_stream_client

    monkeypatch.setattr(bench_mod.httpx, "AsyncClient", _make_async_client)

    class _SyncResp:
        def __init__(self, code: int, payload: dict[str, Any]) -> None:
            self.status_code = code
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    class _SyncClient:
        def __init__(self, *_a: object, **_k: object) -> None:
            pass

        def __enter__(self) -> _SyncClient:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def get(self, url: str) -> _SyncResp:
            if url.endswith("/health"):
                return _SyncResp(200, {"loaded_models": ["qwen4"]})
            raise AssertionError(f"unexpected post-hold sync request: {url}")

    monkeypatch.setattr("arc_llama.http_client.sync_http_client", lambda *_a, **_k: _SyncClient())
    res = CliRunner().invoke(cli_mod.cli, ["--config", str(cfg_path), "bench", "qwen4"])
    assert res.exit_code == 0, res.output
    assert "Backend: B-Line on Arc B60" in res.output
    assert "B-Line: v1.5.14" in res.output
    assert "llama.cpp:" not in res.output
    assert "Settings:" not in res.output
    assert "prefill ~640.0 tok/s" in res.output
    assert "decode ~512.0 tok/s" in res.output
    expected_paths = ["/admin/status"] if status_code == 200 else ["/admin/status", "/v1/models"]
    assert [p for p, _h in fake_stream_client.get_calls] == expected_paths
    assert all(h.get("Authorization") == "Bearer admin-secret" for _p, h in fake_stream_client.get_calls)

    # print_result omits Recipe and (SYCL JIT), marks estimated speeds with ~.
    bench_mod.print_result(
        bench_mod.BenchmarkResult(
            model="qwen4",
            ctx=32768,
            cache_type_k="f16",
            cache_type_v="f16",
            prompt_tokens=512,
            gen_tokens=100,
            prompt_eval_tok_s=640.0,
            prompt_eval_ms=800.0,
            generation_tok_s=500.0,
            generation_ms=200.0,
            jit_warmup_s=1.2,
            engine="bline",
            engine_build="v1.5.14",
            prompt_eval_estimated=True,
            generation_estimated=True,
        )
    )
    out = capsys.readouterr().out
    assert "Engine:   B-Line (v1.5.14)" in out
    assert "Recipe:" not in out
    assert "SYCL JIT" not in out
    assert "~640.0 tok/s" in out
    assert "~500.0 tok/s" in out

    # engine_build=None prints clean fallbacks without crashing.
    none_lines = "\n".join(bench_mod.bench_lines(cfg, "qwen4", [], [], engine_build=None))
    assert "B-Line: build not reported" in none_lines
    bench_mod.print_result(
        bench_mod.BenchmarkResult(
            model="qwen4",
            ctx=32768,
            cache_type_k="f16",
            cache_type_v="f16",
            prompt_tokens=512,
            gen_tokens=100,
            engine="bline",
            engine_build=None,
        )
    )
    assert "Engine:   B-Line\n" in capsys.readouterr().out

    # print_depth_table marks estimated speeds with ~.
    bench_mod.print_depth_table(
        "qwen4",
        [
            bench_mod.DepthResult(
                depth=512,
                measured_depth=512,
                prompt_eval_tok_s=640.0,
                generation_tok_s=512.0,
                prompt_eval_estimated=True,
                generation_estimated=True,
            )
        ],
        [],
    )
    table_out = capsys.readouterr().out
    assert "~640.0" in table_out
    assert "~512.0" in table_out

    # print_sweep_table also preserves ~ on estimated speeds.
    bench_mod.print_sweep_table(
        [
            bench_mod.BenchmarkResult(
                model="llama",
                ctx=4096,
                cache_type_k="q8_0",
                cache_type_v="q8_0",
                prompt_tokens=512,
                gen_tokens=100,
                prompt_eval_tok_s=321.0,
                generation_tok_s=45.0,
                prompt_eval_estimated=True,
                generation_estimated=True,
            )
        ]
    )
    sweep_out = capsys.readouterr().out
    assert "~321.0" in sweep_out
    assert "~45.0" in sweep_out


async def test_llamacpp_keeps_exact_timings_and_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path, engine="llama_cpp")
    monkeypatch.setattr(bench_mod, "llama_cpp_build", lambda *_a, **_k: "b12986 (abc1234)")
    lines = bench_mod.bench_lines(
        cfg,
        "llama",
        [bench_mod.DepthResult(depth=512, measured_depth=512, prompt_eval_tok_s=1000.0, generation_tok_s=45.0)],
        [],
    )
    joined = "\n".join(lines)
    assert "llama.cpp: b12986 (abc1234)" in joined
    assert "Settings: ctx 32768" in joined
    assert "prefill 1000.0 tok/s, decode 45.0 tok/s" in joined
    assert "~" not in joined

    # Exact timings from non-streamed llama.cpp stay estimated=False.
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "timings": {
                    "prompt_n": 512,
                    "prompt_per_second": 1000.0,
                    "predicted_n": 100,
                    "predicted_per_second": 45.0,
                }
            },
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        bench_mod.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr(bench_mod, "_find_drm_card", lambda _slot: None)
    monkeypatch.setattr(bench_mod, "_read_vram_used", lambda _p: None)
    monkeypatch.setattr(bench_mod, "_read_vram_total", lambda _p: None)
    result = await bench_mod.benchmark_model(
        "http://127.0.0.1:11437", "llama", prompt_tokens=512, gen_tokens=100, load=False, cfg=cfg
    )
    assert result.prompt_eval_estimated is False
    assert result.generation_estimated is False
    assert result.prompt_eval_tok_s == 1000.0
    assert result.generation_tok_s == 45.0
    assert all(c["stream"] is False for c in calls)


async def test_bl14_edge_cases_and_watchdog_reprobe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.watchdog import ServerWatchdog

    # 1. Single-chunk stream (decode_s is None) never folds prefill wall time into decode.
    clock = _FakeClock()
    monkeypatch.setattr(bench_mod.time, "perf_counter", clock)

    class _SingleChunkClient:
        async def post(self, _path: str, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
                request=httpx.Request("POST", "http://test/v1/chat/completions"),
            )

        def stream(self, _method: str, _path: str, **_kwargs: Any) -> _TimedSSEStream:
            events = [
                (0.8, 'data: {"choices":[{"text":"all-at-once"}]}'),
                (0.0, 'data: {"usage":{"prompt_tokens":512,"completion_tokens":64}}'),
                (0.0, "data: [DONE]"),
            ]
            return _TimedSSEStream(clock, 200, events)

    gen_summary = await bench_mod._measure_generation_summary(
        _SingleChunkClient(), "qwen4", gen_tokens=64, repeats=2, prompt_tokens=512, stream=True  # type: ignore[arg-type]
    )
    assert gen_summary.samples == []
    depth_rows = await bench_mod.benchmark_depths(
        "http://127.0.0.1:11437",
        "qwen4",
        [512],
        gen_tokens=64,
        client=_SingleChunkClient(),  # type: ignore[arg-type]
        engine="bline",
    )
    assert depth_rows[0].generation_tok_s is None
    assert depth_rows[0].prompt_eval_tok_s == pytest.approx(512 / 0.8, rel=1e-3)

    # 2. Zero elapsed time skips instead of recording 0.0 tok/s.
    class _ZeroTimeClient:
        def stream(self, _method: str, _path: str, **_kwargs: Any) -> _TimedSSEStream:
            return _TimedSSEStream(
                clock,
                200,
                [
                    (0.0, 'data: {"choices":[{"delta":{"content":"x"}}]}'),
                    (0.0, 'data: {"usage":{"prompt_tokens":128,"completion_tokens":1}}'),
                    (0.0, "data: [DONE]"),
                ],
            )

    zero_summary = await bench_mod._measure_prompt_eval_summary(
        _ZeroTimeClient(), "qwen4", 128, repeats=2, stream=True  # type: ignore[arg-type]
    )
    assert zero_summary.samples == []

    # 3. Strict validation rejects bool, negative, NaN, inf timings and cached_tokens.
    assert bench_mod._positive_int(True) is None
    assert bench_mod._positive_int(float("inf")) is None
    assert bench_mod._positive_float(True) is None
    assert bench_mod._positive_float(-1.0) is None
    assert bench_mod._positive_float(float("nan")) is None
    assert bench_mod._positive_float(float("inf")) is None
    assert bench_mod._cached_prompt_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": True}}}) == 0

    # 4. Cached generation run (prompt_tokens=512) is excluded cleanly.
    cached_gen_client = _FakeBLineBenchClient(
        clock, prefill_s=0.8, decode_s=0.2, cached_on_calls=lambda idx, _p: 300 if idx == 2 else 0
    )
    cached_gen_summary = await bench_mod._measure_generation_summary(
        cached_gen_client, "qwen4", gen_tokens=100, repeats=3, prompt_tokens=512, stream=True  # type: ignore[arg-type]
    )
    assert len(cached_gen_summary.samples) == 2
    assert cached_gen_summary.skipped_cached == 1

    # 5. Real SSE bytes parsed over httpx.MockTransport + non-dict /admin/status JSON falls back to /v1/models.
    real_async_client = httpx.AsyncClient

    def _sse_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/admin/status":
            return httpx.Response(200, json="not-a-dict")
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4", "metadata": {"engine_build": "v1.5.16"}}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content)
            if not body.get("stream"):
                raise httpx.ConnectError("transient warmup failure")
            sse = (
                b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                b'data: {"usage":{"prompt_tokens":64,"completion_tokens":4}}\n\n'
                b"data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    async with real_async_client(
        transport=httpx.MockTransport(_sse_handler), base_url="http://127.0.0.1:11437"
    ) as real_client:
        _, has_timings = await bench_mod._warmup_probe(real_client, "qwen4")
        assert has_timings is None
        _pid, fallback_build = await bench_mod._backend_status_info(
            real_client, "qwen4", include_models_fallback=True
        )
        assert fallback_build == "v1.5.16"
        stream_m = await bench_mod._complete_stream(
            real_client, "qwen4", "hi", max_tokens=4, is_chat=True
        )
        assert stream_m.content_chunks == 1
        assert stream_m.usage == {"prompt_tokens": 64, "completion_tokens": 4}

    # 6. Watchdog restart re-probes engine_build for B-Line models.
    cfg = _make_cfg(tmp_path)
    rt = Router(cfg)
    reprobed: list[str] = []

    class _WatchdogSrv:
        def __init__(self) -> None:
            self.name = "qwen4"
            self.ready = True
            self.engine_build: str | None = "v1.5.14"
            self.suspect_reason: str | None = None
            self.first_load_after_runtime_change = False
            self.is_running = False
            self.plan = SimpleNamespace(backend_url="http://127.0.0.1:18990", auth_token=None)

        async def astop(self) -> None:
            self.ready = False
            self.engine_build = None

        def start(self, log_dir: Path | None = None) -> None:
            self.is_running = True

        async def wait_ready(self, _timeout: float) -> bool:
            self.ready = True
            return True

        async def probe_engine_build(self) -> str | None:
            reprobed.append(self.name)
            self.engine_build = "v1.5.15"
            return self.engine_build

    wsrv = _WatchdogSrv()
    rt._servers["qwen4"] = wsrv  # type: ignore[assignment]

    async def _noop(*_a: object, **_k: object) -> None:
        return None

    monkeypatch.setattr(rt, "recheck_bline", _noop)
    wd = ServerWatchdog(rt)
    wd.loaded("qwen4")
    await wd.tick()
    assert reprobed == ["qwen4"]
    assert wsrv.engine_build == "v1.5.15"
