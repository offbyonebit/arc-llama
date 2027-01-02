from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig


def _cfg(models_dir: Path) -> Config:
    models_dir.mkdir(parents=True, exist_ok=True)
    server = models_dir.parent / "llama-server"
    server.write_bytes(b"")
    return Config(
        paths=PathsConfig(models_dir=str(models_dir), llama_server=str(server)),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24576,
                enabled=True,
                name="Arc Pro B60",
            )
        ],
        models=[],
    )


def _fake_app() -> MagicMock:
    app = MagicMock()
    app.state.router = None  # serve's atexit shutdown no-ops on None
    return app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_serve_auto_registers_new_gguf(runner, tmp_path, monkeypatch):
    """serve discovers a GGUF dropped into models_dir since the last run."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    (models_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"fake")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve"])

    assert result.exit_code == 0, result.output
    assert "Auto-registered" in result.output
    assert len(cfg.models) == 1


def test_serve_no_scan_skips_discovery(runner, tmp_path, monkeypatch):
    """--no-scan leaves the registry untouched even with a GGUF present."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    (models_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"fake")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(
            cli, ["--config", str(tmp_path / "config.toml"), "serve", "--no-scan"]
        )

    assert result.exit_code == 0, result.output
    assert "Auto-registered" not in result.output
    assert cfg.models == []


def test_serve_scan_is_idempotent(runner, tmp_path, monkeypatch):
    """A GGUF already registered is not added again on the next serve."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    (models_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"fake")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    patches = (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    )
    for _ in range(2):
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
            result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve"])
            assert result.exit_code == 0, result.output

    assert len(cfg.models) == 1  # not duplicated on the second run


def test_serve_banner_printed_once(runner, tmp_path, monkeypatch):
    """Round 7 leftover: ``arc-llama serve`` prints its Auto-tune banner exactly once."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    cfg.tune.auto = True
    (models_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"fake")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve"])

    assert result.exit_code == 0, result.output
    assert result.output.count("Auto-tune") == 1


def test_serve_does_not_print_admin_token(runner, tmp_path, monkeypatch):
    """The startup banner must not leak the admin bearer token."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    cfg.server.admin_token = "super-secret-token"
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    with (
        patch("arc_llama.models.has_mtp_heads", return_value=False),
        patch("arc_llama.models.is_moe", return_value=False),
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve"])

    assert result.exit_code == 0, result.output
    assert "super-secret-token" not in result.output
    # Rich hard-wraps the banner to the terminal width, so compare against the
    # output with runs of whitespace collapsed rather than the raw string.
    unwrapped = " ".join(result.output.split())
    assert "Authorization: Bearer <token>" in unwrapped


async def test_serve_load_error_counted_once(tmp_path, monkeypatch):
    """Round 7 leftover: a failed health check increments load_errors exactly once."""
    from conftest import make_config

    import arc_llama.router as router_mod
    from arc_llama.router import Router

    cfg = make_config(tmp_path, single_resident=False)
    monkeypatch.setattr(router_mod, "LlamaServer", NeverReadyServer)

    async def inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(router_mod.asyncio, "to_thread", inline_to_thread)
    rt = Router(cfg)

    try:
        with pytest.raises(RuntimeError, match="timed out after 300 s while loading"):
            await rt.ensure_active("qwen")
        assert rt.metrics["load_errors"] == 1
    finally:
        await rt.shutdown()


class NeverReadyServer:
    """Stub server that fails the health check and yields a log tail."""

    def __init__(self, plan, name):
        self.plan = plan
        self.name = name
        self.running = False
        self.ready = False

    @property
    def is_running(self):
        return self.running

    def run_log(self):
        return ""

    def start(self, log_dir=None):
        self.running = True
        self.ready = False

    async def wait_ready(self, timeout=None):
        await asyncio.sleep(0.01)
        return False

    def tail_log(self, lines=50):
        return "boom: failed to bind port"

    def stop(self):
        self.running = False
        self.ready = False

    async def astop(self):
        self.stop()


def test_list_models_sends_admin_bearer(runner, tmp_path, monkeypatch):
    """list hits /admin/status with the configured bearer token."""
    models_dir = tmp_path / "models"
    cfg = _cfg(models_dir)
    cfg.server.admin_token = "secret-token"
    cfg.models = [
        ModelConfig(
            name="qwen",
            path=str(models_dir / "qwen.gguf"),
            port=18080,
            gpu_pci_slot="0000:03:00.0",
        ),
    ]
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)

    calls = []

    class FakeClient:
        def __init__(self, *, timeout, trust_env=None):
            assert trust_env is False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def get(self, url, *, headers=None):
            calls.append((url, headers))

            class Resp:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"models": [{"name": "qwen", "loaded": True}]}

            return Resp()

    monkeypatch.setattr("arc_llama.cli.httpx.Client", FakeClient)
    result = runner.invoke(cli, ["--config", str(cfg_path), "list"])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0][1] == {"Authorization": "Bearer secret-token"}
    assert "loaded" in result.output


@pytest.mark.parametrize("backend,shown", [("vulkan", True), ("sycl", False)])
def test_serve_warns_once_on_old_mesa_for_vulkan(runner, tmp_path, monkeypatch, backend, shown):
    cfg = _cfg(tmp_path / "models")
    cfg.gpus[0].backend = backend
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)
    monkeypatch.setattr("arc_llama.cli.mesa_version", lambda: (25, 2))
    monkeypatch.setattr(
        "arc_llama.cli.mesa_upgrade_steps",
        lambda: ["  sudo add-apt-repository ppa:kisak/kisak-mesa"],
    )

    with (
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run"),
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(
            cli, ["--config", str(tmp_path / "config.toml"), "serve", "--no-scan"]
        )

    assert result.exit_code == 0, result.output
    assert result.output.count("Mesa 25.2 is older than 26.1") == (1 if shown else 0)
    assert result.output.count("ppa:kisak/kisak-mesa") == (1 if shown else 0)


def test_serve_exits_3_when_llama_server_is_missing(runner, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path / "models")
    cfg.paths.llama_server = str(tmp_path / "gone" / "llama-server")
    cfg.models = [ModelConfig(name="m", path=str(tmp_path / "m.gguf"), port=18080, gpu_pci_slot="0000:03:00.0")]
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)
    with patch("uvicorn.run") as run:
        result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve", "--no-scan"])
    assert result.exit_code == 3, result.output
    assert "llama-server binary not found" in result.output
    run.assert_not_called()


def test_serve_starts_without_llama_server_when_every_model_runs_on_b_line(runner, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path / "models")
    cfg.paths.llama_server = str(tmp_path / "gone" / "llama-server")
    cfg.models = [ModelConfig(name="b", path=str(tmp_path), port=18080, gpu_pci_slot="0000:03:00.0", engine="bline")]
    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)
    with (
        patch("arc_llama.server.create_app", return_value=_fake_app()),
        patch("uvicorn.run") as run,
        patch("signal.signal"),
        patch("atexit.register"),
    ):
        result = runner.invoke(cli, ["--config", str(tmp_path / "config.toml"), "serve", "--no-scan"])
    assert result.exit_code == 0, result.output
    run.assert_called_once()
