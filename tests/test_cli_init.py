from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, PathsConfig


def _make_test_config(tmp_path: Path) -> Config:
    return Config(
        paths=PathsConfig(models_dir=str(tmp_path / "models")),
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
    )


@pytest.fixture
def cli_runner():
    return CliRunner()


def test_init_fails_when_llama_server_binary_missing(monkeypatch, tmp_path, cli_runner):
    """`arc-llama init` must exit with a clear error if the binary is missing."""
    config_file = tmp_path / "config.toml"
    cfg = _make_test_config(tmp_path)

    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)
    monkeypatch.setattr("arc_llama.cli.default_config_path", lambda: config_file)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: cfg.gpus)
    monkeypatch.setattr(
        "arc_llama.cli.init_config_from_detection",
        lambda gpus, llama_server_path: cfg,
    )

    result = cli_runner.invoke(
        cli,
        [
            "--config",
            str(config_file),
            "init",
            "--no-scan",
            "--llama-server",
            "/nonexistent/llama-server",
        ],
    )
    assert result.exit_code == 3
    assert "llama-server binary not found" in result.output
    assert "/nonexistent/llama-server" in result.output


def test_init_writes_config_without_binary_and_hints_install_runtime(
    monkeypatch, tmp_path, cli_runner
):
    """A new user with no llama-server yet: init still writes a GPU config and
    points them at install-runtime, instead of hard-failing."""
    config_file = tmp_path / "config.toml"
    cfg = _make_test_config(tmp_path)

    monkeypatch.setattr("arc_llama.cli.load_config", lambda path: cfg)
    monkeypatch.setattr("arc_llama.cli.default_config_path", lambda: config_file)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: cfg.gpus)
    monkeypatch.setattr(
        "arc_llama.cli.init_config_from_detection",
        lambda gpus, llama_server_path: cfg,
    )
    monkeypatch.setattr(
        "arc_llama.cli._resolve_llama_server",
        lambda explicit, previous=None: str(tmp_path / "no-such-llama-server"),
    )
    # detect_gpus is mocked to return GPUConfig objects; the real gpu-table
    # renderer expects detected-GPU objects (with vram_gb), so stub it out.
    monkeypatch.setattr("arc_llama.cli._print_gpu_table", lambda gpus: None)

    result = cli_runner.invoke(cli, ["--config", str(config_file), "init", "--no-scan"])

    assert result.exit_code == 0, result.output
    assert "install-runtime" in result.output
    assert config_file.exists()


def test_windows_no_gpu_guidance_does_not_claim_detection_is_unsupported(tmp_path, monkeypatch):
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", True)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [])
    result = CliRunner().invoke(cli, ["-c", str(tmp_path / "config.toml"), "init", "--no-scan"])
    assert result.exit_code == 2
    assert "Device Manager" in " ".join(result.output.split())
    assert "doctor" in result.output
    assert "not supported" not in result.output
    assert not (tmp_path / "config.toml").exists()


def test_init_force_keeps_runtime_and_workload_from_existing_config(
    monkeypatch, tmp_path, cli_runner
):
    """install-runtime then init --force: the saved runtime and the workload
    answers survive, and nothing is asked."""
    config_file = tmp_path / "config.toml"
    runtime = tmp_path / "runtime" / "llama-server.exe"
    runtime.parent.mkdir()
    runtime.write_bytes(b"")
    existing = _make_test_config(tmp_path)
    existing.paths.llama_server = str(runtime)
    existing.workload.context_length = "long"
    existing.workload.style = "agentic"
    existing.save(config_file)

    fresh = _make_test_config(tmp_path)
    monkeypatch.delenv("ARC_LLAMA_SERVER", raising=False)
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda name: None)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: fresh.gpus)
    seen: dict[str, object] = {}

    def fake_init(gpus, llama_server_path):
        seen["runtime"] = llama_server_path
        if llama_server_path:
            fresh.paths.llama_server = llama_server_path
        return fresh

    monkeypatch.setattr("arc_llama.cli.init_config_from_detection", fake_init)
    monkeypatch.setattr("arc_llama.cli.detect_llama_server_backend", lambda path: None)
    monkeypatch.setattr("arc_llama.cli._print_gpu_table", lambda gpus: None)

    def no_prompt(*args, **kwargs):
        raise AssertionError("init --force must not ask anything")

    monkeypatch.setattr("arc_llama.cli.click.prompt", no_prompt)

    result = cli_runner.invoke(
        cli, ["--config", str(config_file), "init", "--force", "--no-scan"]
    )

    assert result.exit_code == 0, result.output
    assert seen["runtime"] == str(runtime.resolve())
    assert "No llama-server binary found" not in result.output
    from arc_llama.config import load_config

    saved = load_config(config_file)
    assert Path(saved.paths.llama_server) == runtime.resolve()
    assert saved.workload.context_length == "long"
    assert saved.workload.style == "agentic"


def test_init_force_flag_beats_saved_runtime(monkeypatch, tmp_path, cli_runner):
    config_file = tmp_path / "config.toml"
    saved_runtime = tmp_path / "old-llama-server"
    saved_runtime.write_bytes(b"")
    chosen = tmp_path / "new-llama-server"
    chosen.write_bytes(b"")
    existing = _make_test_config(tmp_path)
    existing.paths.llama_server = str(saved_runtime)
    existing.save(config_file)

    fresh = _make_test_config(tmp_path)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: fresh.gpus)
    seen: dict[str, object] = {}

    def fake_init(gpus, llama_server_path):
        seen["runtime"] = llama_server_path
        return fresh

    monkeypatch.setattr("arc_llama.cli.init_config_from_detection", fake_init)
    monkeypatch.setattr("arc_llama.cli.detect_llama_server_backend", lambda path: None)
    monkeypatch.setattr("arc_llama.cli._print_gpu_table", lambda gpus: None)

    result = cli_runner.invoke(
        cli,
        ["--config", str(config_file), "init", "--force", "--no-scan", "--llama-server", str(chosen)],
    )

    assert result.exit_code == 0, result.output
    assert seen["runtime"] == str(chosen)


def test_workload_questions_skipped_when_not_asking(monkeypatch):
    from arc_llama.cli import _gather_workload_profile

    cfg = Config()
    monkeypatch.setattr("arc_llama.cli.sys.stdin.isatty", lambda: True)

    def no_prompt(*args, **kwargs):
        raise AssertionError("asked a question")

    monkeypatch.setattr("arc_llama.cli.click.prompt", no_prompt)
    _gather_workload_profile(cfg, None, "conversational", None, ask=False)
    assert cfg.workload.context_length == ""
    assert cfg.workload.style == "conversational"


def test_plain_init_carries_on_after_install_runtime(monkeypatch, tmp_path, cli_runner):
    """install-runtime on a fresh machine saves a config with only the runtime;
    plain init (no --force) finishes setup from it and keeps that runtime."""
    config_file = tmp_path / "config.toml"
    runtime = tmp_path / "runtime" / "llama-server.exe"
    runtime.parent.mkdir()
    runtime.write_bytes(b"")
    installed = Config()
    installed.paths.llama_server = str(runtime)
    installed.save(config_file)

    fresh = _make_test_config(tmp_path)
    monkeypatch.delenv("ARC_LLAMA_SERVER", raising=False)
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda name: None)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: fresh.gpus)
    seen: dict[str, object] = {}

    def fake_init(gpus, llama_server_path):
        seen["runtime"] = llama_server_path
        return fresh

    monkeypatch.setattr("arc_llama.cli.init_config_from_detection", fake_init)
    monkeypatch.setattr("arc_llama.cli.detect_llama_server_backend", lambda path: None)
    monkeypatch.setattr("arc_llama.cli._print_gpu_table", lambda gpus: None)

    result = cli_runner.invoke(cli, ["--config", str(config_file), "init", "--no-scan"])

    assert result.exit_code == 0, result.output
    assert "Config already exists" not in result.output
    assert seen["runtime"] == str(runtime.resolve())


def test_plain_init_still_protects_a_set_up_config(monkeypatch, tmp_path, cli_runner):
    config_file = tmp_path / "config.toml"
    existing = _make_test_config(tmp_path)
    existing.server.admin_token = "kept-token"  # loading writes a missing one
    existing.save(config_file)
    before = config_file.read_bytes()
    monkeypatch.setattr(
        "arc_llama.cli.detect_gpus", lambda: (_ for _ in ()).throw(AssertionError("no detection"))
    )

    result = cli_runner.invoke(cli, ["--config", str(config_file), "init", "--no-scan"])

    assert result.exit_code == 1
    assert "Config already exists" in result.output
    assert config_file.read_bytes() == before
