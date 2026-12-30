from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, load_config
from arc_llama.runtime_update import (
    CanaryResult,
    capability_problems,
    pick_canary_model,
    read_history,
    required_capabilities,
    rollback_runtime,
    run_canary,
    update_runtime,
)
from arc_llama.server_caps import ServerCaps

FULL_CAPS = ServerCaps(
    probed=True,
    supports_speculative=True,
    supports_draft_model=True,
    supports_ngram=True,
    supports_load_mode=True,
    supports_mmproj=True,
    supports_reranking=True,
    supports_tensor_split=True,
)


def _cfg(tmp_path: Path, **recipe) -> Config:
    model_path = tmp_path / "small.gguf"
    model_path.write_bytes(b"GGUF")
    old = tmp_path / "old" / "llama-server"
    old.parent.mkdir()
    old.write_bytes(b"old")
    cfg = Config(
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", vram_mb=24576, backend="sycl")],
        models=[ModelConfig("small", str(model_path), 18080, "0000:03:00.0", recipe=dict(recipe))],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.llama_server = str(old)
    return cfg


def _installer(binary: Path, tag: str = "b9999"):
    calls = []

    def install(**kwargs):
        calls.append(kwargs)
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_bytes(b"new")
        return SimpleNamespace(binary_path=binary, tag=tag)

    install.calls = calls  # type: ignore[attr-defined]
    return install


def test_required_capabilities_and_problems(tmp_path) -> None:
    cfg = _cfg(tmp_path, mmproj="/p.gguf", spec_type="draft-mtp", tensor_split=[1, 1])
    needs = required_capabilities(cfg)
    assert set(needs) == {"supports_mmproj", "supports_speculative", "supports_tensor_split"}
    assert capability_problems(FULL_CAPS, cfg) == []
    problems = capability_problems(ServerCaps(probed=True), cfg)
    assert any("--mmproj" in p and "small" in p for p in problems)
    assert capability_problems(ServerCaps(probed=False), cfg)[0].startswith("the candidate")


def test_update_switches_after_passing_canary(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    config_path = tmp_path / "config.toml"
    new = tmp_path / "new" / "llama-server"
    install = _installer(new)
    seen = []

    def canary(c, binary, model):
        seen.append((binary, model.name))
        return CanaryResult(True, "answered 'OK'", model.name, 3.0)

    result = update_runtime(
        cfg, config_path, installer=install, canary_runner=canary, caps_probe=lambda _: FULL_CAPS
    )
    assert result.switched
    assert install.calls[0]["set_default"] is False  # type: ignore[attr-defined]
    assert install.calls[0]["backend"] == "sycl"  # type: ignore[attr-defined]
    assert seen == [(new, "small")]
    assert load_config(config_path).paths.llama_server == str(new)
    [entry] = read_history(cfg)
    assert entry["installed"] == str(new)
    assert entry["previous_backend"] == "sycl"


def test_failed_canary_keeps_current_runtime(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    old = cfg.paths.llama_server
    config_path = tmp_path / "config.toml"
    result = update_runtime(
        cfg,
        config_path,
        installer=_installer(tmp_path / "new" / "llama-server"),
        canary_runner=lambda c, b, m: CanaryResult(False, "did not become healthy", m.name),
        caps_probe=lambda _: FULL_CAPS,
    )
    assert result.status == "rejected"
    assert "did not become healthy" in result.problems[0]
    assert cfg.paths.llama_server == old
    assert not config_path.exists()
    assert read_history(cfg) == []


def test_missing_capability_rejects_before_canary(tmp_path) -> None:
    cfg = _cfg(tmp_path, mmproj="/p.gguf")

    def canary(*_):
        raise AssertionError("canary must not run")

    result = update_runtime(
        cfg,
        tmp_path / "config.toml",
        installer=_installer(tmp_path / "new" / "llama-server"),
        canary_runner=canary,
        caps_probe=lambda _: ServerCaps(probed=True),
    )
    assert result.status == "rejected"
    assert "--mmproj" in result.problems[0]


def test_default_probe_uses_configured_oneapi_setvars(tmp_path, monkeypatch) -> None:
    # A SYCL build on oneAPI 2026.2 only runs with the configured setvars; the 1.2 -> 1.3 upgrade probed without it.
    cfg = _cfg(tmp_path)
    cfg.paths.oneapi_setvars = "/opt/oneapi-2026.2/setvars.sh"
    seen = []
    monkeypatch.setattr(
        "arc_llama.runtime_update.probe_server_caps",
        lambda binary, **kw: seen.append((binary, kw)) or FULL_CAPS,
    )
    new = tmp_path / "new" / "llama-server"
    result = update_runtime(cfg, tmp_path / "config.toml", installer=_installer(new), canary=False, dry_run=True)
    assert seen == [(str(new), {"oneapi_setvars": "/opt/oneapi-2026.2/setvars.sh"})]
    assert result.problems == []


def test_same_binary_is_up_to_date(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    result = update_runtime(
        cfg,
        tmp_path / "config.toml",
        installer=_installer(Path(cfg.paths.llama_server)),
        caps_probe=lambda _: FULL_CAPS,
    )
    assert result.status == "up_to_date"


def test_dry_run_and_no_canary(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    old = cfg.paths.llama_server
    result = update_runtime(
        cfg,
        tmp_path / "config.toml",
        installer=_installer(tmp_path / "new" / "llama-server"),
        canary=False,
        dry_run=True,
        caps_probe=lambda _: FULL_CAPS,
    )
    assert result.status == "dry_run"
    assert result.canary is None
    assert cfg.paths.llama_server == old


def test_no_model_for_canary_is_rejected(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    cfg.models = []
    result = update_runtime(
        cfg,
        tmp_path / "config.toml",
        installer=_installer(tmp_path / "new" / "llama-server"),
        caps_probe=lambda _: FULL_CAPS,
    )
    assert result.status == "rejected"
    assert "--no-canary" in result.problems[0]


def test_rollback_restores_previous_runtime_and_backend(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    old = cfg.paths.llama_server
    config_path = tmp_path / "config.toml"
    update_runtime(
        cfg,
        config_path,
        backend="vulkan",
        installer=_installer(tmp_path / "new" / "llama-server"),
        canary=False,
        caps_probe=lambda _: FULL_CAPS,
    )
    assert cfg.gpus[0].backend == "vulkan"
    restored = rollback_runtime(cfg, config_path)
    assert restored is not None and restored[1] == old
    on_disk = load_config(config_path)
    assert on_disk.paths.llama_server == old
    assert on_disk.gpus[0].backend == "sycl"
    assert rollback_runtime(cfg, config_path) is None


def test_rollback_skips_deleted_runtime(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    config_path = tmp_path / "config.toml"
    update_runtime(
        cfg,
        config_path,
        installer=_installer(tmp_path / "new" / "llama-server"),
        canary=False,
        caps_probe=lambda _: FULL_CAPS,
    )
    Path(read_history(cfg)[0]["previous"]).unlink()
    assert rollback_runtime(cfg, config_path) is None


def test_pick_canary_model_prefers_smallest_present(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    big = tmp_path / "big.gguf"
    big.write_bytes(b"GGUF" * 100)
    cfg.models.append(ModelConfig("big", str(big), 18081, "0000:03:00.0"))
    cfg.models.append(ModelConfig("gone", str(tmp_path / "gone.gguf"), 18082, "0000:03:00.0"))
    assert pick_canary_model(cfg).name == "small"  # type: ignore[union-attr]
    assert pick_canary_model(cfg, "big").name == "big"  # type: ignore[union-attr]


FAKE_SERVER = textwrap.dedent(
    """
    #!{python}
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    if "--help" in sys.argv:
        print("--flash-attn FA  ('on', 'off', or 'auto')\\n--spec-type --load-mode --mmproj")
        sys.exit(0)
    port = int(sys.argv[sys.argv.index("--port") + 1])
    reply = {reply!r}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({{"status": "ok"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            self._send({{"choices": [{{"message": {{"content": reply}}}}]}})

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
).lstrip()


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shebang script as llama-server")
@pytest.mark.parametrize(
    ("reply", "ok"), [("OK", True), ("", False), ("<think>OK, the user wants OK", False)]
)
async def test_run_canary_against_stand_in_server(tmp_path, monkeypatch, reply, ok) -> None:
    import posix  # the real primitives; conftest has replaced os.kill/os.killpg
    import subprocess

    binary = tmp_path / "candidate" / "llama-server"
    binary.parent.mkdir()
    # conftest forbids real signals; permit them only for the stand-in this
    # test spawns, so the canary's own cleanup path is exercised for real.
    own_pids: set[int] = set()
    guarded_popen = subprocess.Popen
    real_killpg = posix.killpg
    real_kill = posix.kill

    def tracking_popen(args, *a, **kw):
        proc = guarded_popen(args, *a, **kw)
        if isinstance(args, list) and args and args[0] == str(binary):
            own_pids.add(proc.pid)
        return proc

    def scoped(real):
        def send(pid, sig):
            if pid not in own_pids:
                raise AssertionError("signal to a process this test did not start")
            return real(pid, sig)

        return send

    monkeypatch.setattr(subprocess, "Popen", tracking_popen)
    monkeypatch.setattr(os, "kill", scoped(real_kill))
    monkeypatch.setattr(os, "killpg", scoped(real_killpg))
    binary.write_text(FAKE_SERVER.format(python=sys.executable, reply=reply))
    binary.chmod(0o755)
    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.server.single_resident = False
    result = await run_canary(cfg, binary, cfg.models[0], timeout=20)
    assert result.ok is ok, result.detail
    assert result.model == "small"


def test_runtime_cli_update_and_rollback(tmp_path, monkeypatch) -> None:
    import arc_llama.runtime_update as mod

    cfg = _cfg(tmp_path)
    config_path = tmp_path / "config.toml"
    cfg.save(config_path)
    new = tmp_path / "new" / "llama-server"
    real_update = mod.update_runtime

    def fake_update(c, path, **kwargs):
        return real_update(
            c, path, installer=_installer(new), caps_probe=lambda _: FULL_CAPS, **kwargs
        )

    monkeypatch.setattr(mod, "update_runtime", fake_update)
    runner = CliRunner()
    result = runner.invoke(
        cli, ["--config", str(config_path), "runtime", "update", "--no-canary"], obj={}
    )
    assert result.exit_code == 0, result.output
    assert "Switched to b9999" in result.output
    assert load_config(config_path).paths.llama_server == str(new)
    back = runner.invoke(cli, ["--config", str(config_path), "runtime", "rollback"], obj={})
    assert back.exit_code == 0, back.output
    assert load_config(config_path).paths.llama_server == cfg.paths.llama_server
    again = runner.invoke(cli, ["--config", str(config_path), "runtime", "rollback"], obj={})
    assert again.exit_code != 0


@pytest.mark.parametrize("tag,os_name,backend,blocked", [
    ("b12243", "windows", "sycl", False), ("b12244", "windows", "sycl", True),
    ("b12299", "windows", "sycl", True), ("b12300", "windows", "sycl", False),
    ("b12359", "windows", "sycl", False), ("b13038", "windows", "sycl", False),
    ("b13039", "windows", "sycl", True), ("b99999", "windows", "sycl", True),
    ("b12244", "linux", "sycl", False), ("b13039", "linux", "sycl", False),
    ("b12244", "windows", "vulkan", False), ("b13039", "windows", "vulkan", False),
    ("custom", "windows", "sycl", False),
])
def test_shipped_known_bad_runtime_ranges(tag, os_name, backend, blocked):
    import json
    from importlib import resources

    from arc_llama.known_bad_runtimes import known_bad_reason

    entries = json.loads(resources.files("arc_llama").joinpath("data/known_bad_runtimes.json").read_text(encoding="utf-8"))
    assert entries[0]["min_tag"] == "b12244"
    assert {"min_tag", "max_tag", "platform", "backend", "reason"} <= entries[0].keys()
    reason = known_bad_reason(tag, os_name, backend)
    assert bool(reason) is blocked
    if blocked:
        assert "fall back to CPU" in reason or "#34214" in reason


def test_known_bad_archive_is_refused_before_download(tmp_path, monkeypatch):
    import httpx

    import arc_llama.runtime as runtime

    monkeypatch.setattr(runtime, "host_platform", lambda: ("windows", "x64"))
    monkeypatch.setattr(runtime, "resolve_release", lambda *_: {"tag_name": "b12244"})
    monkeypatch.setattr(runtime, "select_asset", lambda *_: runtime.RuntimeAsset("bad.zip", "https://example.invalid/bad.zip", 1, "b12244"))
    monkeypatch.setattr(runtime, "download_asset", lambda *a, **k: pytest.fail("blocked build was downloaded"))
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("unexpected request"))) as client:
        with pytest.raises(runtime.RuntimeInstallError, match="fall back to CPU"):
            runtime.install_runtime(backend="sycl", version="latest", dest=tmp_path / "runtime", set_default=False, client=client)
    assert not (tmp_path / "runtime" / "llama-b12244-sycl").exists()


def test_update_known_bad_requires_explicit_cli_override(tmp_path, monkeypatch):
    import arc_llama.runtime as runtime
    import arc_llama.runtime_update as mod

    cfg = _cfg(tmp_path)
    path = tmp_path / "config.toml"
    cfg.save(path)
    install = _installer(tmp_path / "bad" / "llama-server", "b12244")
    real_update = mod.update_runtime
    monkeypatch.setattr(runtime, "host_platform", lambda: ("windows", "x64"))

    def update(c, config_path, **kwargs):
        return real_update(c, config_path, installer=install, caps_probe=lambda _: FULL_CAPS, **kwargs)

    monkeypatch.setattr(mod, "update_runtime", update)
    args = ["--config", str(path), "runtime", "update", "--runtime-version", "b12244", "--no-canary"]
    denied = CliRunner().invoke(cli, args)
    assert denied.exit_code == 1 and "fall back to CPU" in " ".join(denied.output.split())
    assert load_config(path).paths.llama_server == cfg.paths.llama_server
    allowed = CliRunner().invoke(cli, [*args, "--allow-known-bad"])
    assert allowed.exit_code == 0, allowed.output
    assert install.calls[-1]["allow_known_bad"] is True
    assert load_config(path).paths.llama_server == str(tmp_path / "bad" / "llama-server")


def test_doctor_warns_for_current_known_bad_runtime(tmp_path, monkeypatch):
    import json

    import arc_llama.cli as cli_mod
    import arc_llama.cli_diagnostics as diagnostics
    from arc_llama.arch import Backend

    cfg = _cfg(tmp_path)
    path = tmp_path / "config.toml"
    cfg.save(path)
    binary = Path(cfg.paths.llama_server)
    (binary.parent / ".arc-llama-runtime.json").write_text(json.dumps({"tag": "b12244", "backend": "sycl"}), encoding="utf-8")
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.setattr(diagnostics, "detect_backends", lambda _: {Backend.SYCL})
    monkeypatch.setattr(diagnostics, "detect_llama_server_backend", lambda _: Backend.SYCL)
    result = CliRunner().invoke(cli, ["--config", str(path), "doctor"])
    assert "known-bad" in result.output and "b12244" in result.output
    assert "fall back to CPU" in " ".join(result.output.split())


@pytest.mark.parametrize("tag,blocked", [("b12410", False), ("b12411", True), ("b12497", True), ("b12498", False)])
@pytest.mark.parametrize("os_name", ["linux", "windows"])
@pytest.mark.parametrize("backend", ["vulkan", "sycl"])
def test_server_prompt_cache_range_is_known_bad(tag, blocked, os_name, backend):
    from arc_llama.known_bad_runtimes import known_bad_reason

    reason = known_bad_reason(tag, os_name, backend)
    assert bool(reason) is blocked
    if blocked:
        assert "prompt cache" in reason and "b12498" in reason


async def test_canary_gets_the_full_load_budget(tmp_path, monkeypatch) -> None:
    """A cold canary spent 164.5 s of the old 180 s compiling kernels (Linux B60)."""
    import arc_llama.launcher as launcher

    seen: list[float] = []

    async def fake_wait_ready(self, timeout=300):
        seen.append(timeout)
        return False

    monkeypatch.setattr(launcher.LlamaServer, "start", lambda self, log_dir=None: None)
    monkeypatch.setattr(launcher.LlamaServer, "wait_ready", fake_wait_ready)
    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.server.model_load_seconds = 420.0
    result = await run_canary(cfg, tmp_path / "llama-server", cfg.models[0])
    assert not result.ok
    assert seen == [pytest.approx(420.0, abs=0.01)]


@pytest.mark.parametrize(
    ("message", "ok", "says"),
    [
        ({"content": "OK"}, True, "OK"),
        ({"content": "Okay."}, True, "Okay"),
        ({"content": "<think>short</think>OK"}, True, "OK"),
        ({"content": "", "reasoning_content": "The user wants OK"}, False, "thinking"),
        ({"content": "<think>The user wants OK"}, False, "thinking"),
        ({"content": "banana"}, False, "instead of OK"),
        ({}, False, "no text"),
    ],
)
def test_canary_verdict_needs_a_final_ok(message, ok, says) -> None:
    from arc_llama.runtime_update import canary_verdict

    passed, detail = canary_verdict(message)
    assert passed is ok
    assert says in detail


@pytest.mark.parametrize(
    ("ready_at", "expected_ok"),
    [
        (330.0, True),
        (None, False),
    ],
)
async def test_canary_timeout_scales_with_model_size_fake_clock(
    tmp_path, monkeypatch, ready_at, expected_ok
) -> None:
    """A 21.9 GiB model gets base + size/50 MB/s so a 330s load passes, while a hang fails at limit."""
    import httpx

    import arc_llama.launcher as launcher
    import arc_llama.runtime_update as ru

    big = tmp_path / "big.gguf"
    big.write_bytes(b"GGUF")
    gib_21_9 = int(21.9 * 1024 * 1024 * 1024)
    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == big:
            import os

            return os.stat_result((0o100644, 0, 0, 1, 0, 0, gib_21_9, 0, 0, 0))
        return real_stat(self, *args, **kwargs)

    seen_timeouts: list[float] = []
    now = {"t": 0.0}

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(ru.time, "monotonic", lambda: now["t"])
    monkeypatch.setattr(launcher.LlamaServer, "start", lambda self, log_dir=None: None)
    monkeypatch.setattr(launcher.LlamaServer, "stop", lambda self, *args, **kwargs: None)

    async def fake_wait_ready(self, timeout=300):
        seen_timeouts.append(timeout)
        if ready_at is not None and ready_at <= timeout:
            now["t"] += ready_at
            return True
        now["t"] += timeout
        return False

    class FakeResp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "OK"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(launcher.LlamaServer, "wait_ready", fake_wait_ready)
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)

    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.server.model_load_seconds = 300.0
    cfg.models[0].path = str(big)

    expected_limit = 300.0 + gib_21_9 / (50 * 1024 * 1024)
    result = await run_canary(cfg, tmp_path / "llama-server", cfg.models[0])
    assert seen_timeouts == [pytest.approx(expected_limit)]
    assert result.ok is expected_ok
    if not expected_ok:
        assert now["t"] == pytest.approx(expected_limit)


async def test_canary_explicit_timeout_wins_over_size(tmp_path, monkeypatch) -> None:
    import os

    import arc_llama.launcher as launcher

    big = tmp_path / "big.gguf"
    big.write_bytes(b"GGUF")
    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == big:
            return os.stat_result((0o100644, 0, 0, 1, 0, 0, 20 * 1024**3, 0, 0, 0))
        return real_stat(self, *args, **kwargs)

    seen: list[float] = []

    async def fake_wait_ready(self, timeout=300):
        seen.append(timeout)
        return False

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(launcher.LlamaServer, "start", lambda self, log_dir=None: None)
    monkeypatch.setattr(launcher.LlamaServer, "wait_ready", fake_wait_ready)

    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.models[0].path = str(big)
    result = await run_canary(cfg, tmp_path / "llama-server", cfg.models[0], timeout=45.0)
    assert not result.ok
    assert seen == [45.0]


async def test_canary_unreadable_model_size_falls_back_to_base_timeout(tmp_path, monkeypatch) -> None:
    import arc_llama.launcher as launcher

    seen: list[float] = []

    async def fake_wait_ready(self, timeout=300):
        seen.append(timeout)
        return False

    monkeypatch.setattr(launcher.LlamaServer, "start", lambda self, log_dir=None: None)
    monkeypatch.setattr(launcher.LlamaServer, "wait_ready", fake_wait_ready)

    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.server.model_load_seconds = 310.0
    cfg.models[0].path = str(tmp_path / "missing.gguf")
    result = await run_canary(cfg, tmp_path / "llama-server", cfg.models[0])
    assert not result.ok
    assert seen == [310.0]


async def test_canary_timeout_sums_all_split_gguf_shards(tmp_path, monkeypatch) -> None:
    import os

    import arc_llama.launcher as launcher

    shard1 = tmp_path / "m-00001-of-00003.gguf"
    shard2 = tmp_path / "m-00002-of-00003.gguf"
    shard3 = tmp_path / "m-00003-of-00003.gguf"
    for p in (shard1, shard2, shard3):
        p.write_bytes(b"GGUF")
    shard_size = 5 * 1024 * 1024 * 1024
    real_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self in (shard1, shard2, shard3):
            return os.stat_result((0o100644, 0, 0, 1, 0, 0, shard_size, 0, 0, 0))
        return real_stat(self, *args, **kwargs)

    seen: list[float] = []

    async def fake_wait_ready(self, timeout=300):
        seen.append(timeout)
        return False

    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(launcher.LlamaServer, "start", lambda self, log_dir=None: None)
    monkeypatch.setattr(launcher.LlamaServer, "wait_ready", fake_wait_ready)

    cfg = _cfg(tmp_path)
    cfg.gpus[0].backend = "vulkan"
    cfg.server.model_load_seconds = 300.0
    cfg.models[0].path = str(shard1)
    result = await run_canary(cfg, tmp_path / "llama-server", cfg.models[0])
    assert not result.ok
    assert seen == [pytest.approx(300.0 + (3 * shard_size) / (50 * 1024 * 1024))]
