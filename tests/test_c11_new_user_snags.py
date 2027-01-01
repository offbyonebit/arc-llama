"""Tests for C11 new-user CLI and documentation snag fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from click.testing import CliRunner

from arc_llama import cli as cli_mod
from arc_llama import cli_diagnostics as diagnostics
from arc_llama import plugins
from arc_llama.cli import cli
from arc_llama.config import Config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _patch_doctor_no_gpu(monkeypatch, tmp_path: Path, *, lspci_path: str | None) -> str:
    import platform

    cfg_path = tmp_path / "config.toml"
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "6.14.0-generic")
    monkeypatch.setattr(
        "platform.uname",
        lambda: platform.uname_result(
            system="Linux",
            node="host",
            release="6.14.0-generic",
            version="#1",
            machine="x86_64",
        ),
    )
    monkeypatch.setattr(diagnostics, "is_wsl", lambda: False)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.setattr(diagnostics, "lspci_intel_gpus", lambda: "")
    monkeypatch.setattr(
        diagnostics.shutil,
        "which",
        lambda name: lspci_path if name == "lspci" else None,
    )
    monkeypatch.setattr(diagnostics, "level_zero_loader_present", lambda: (False, ""))
    monkeypatch.setattr(diagnostics, "oneapi_setvars_path", lambda: None)
    monkeypatch.setattr(plugins, "plugin_health", lambda: [])
    monkeypatch.setattr("arc_llama.agent.landlock.abi_version", lambda: 4)
    return str(cfg_path)


def test_doctor_reports_missing_lspci_and_no_config_hint(tmp_path, monkeypatch):
    import json

    cfg_path = _patch_doctor_no_gpu(monkeypatch, tmp_path, lspci_path=None)
    lspci_mock = Mock(return_value="")
    monkeypatch.setattr(diagnostics, "lspci_intel_gpus", lspci_mock)
    result = CliRunner().invoke(cli, ["-c", cfg_path, "doctor"], terminal_width=200)
    assert "lspci is not installed" in result.output
    assert "lspci shows no Intel display devices either." not in result.output
    assert "no config loaded (run arc-llama init or arc-llama start first)" in result.output
    lspci_mock.assert_not_called()

    json_result = CliRunner().invoke(cli, ["-c", cfg_path, "doctor", "--json"])
    checks = {c["name"]: c for c in json.loads(json_result.output)["checks"]}
    assert checks["llama_server"]["message"] == "No config loaded"


def test_doctor_reports_empty_lspci_output_when_present(tmp_path, monkeypatch):
    cfg_path = _patch_doctor_no_gpu(monkeypatch, tmp_path, lspci_path="/usr/bin/lspci")
    result = CliRunner().invoke(cli, ["-c", cfg_path, "doctor"], terminal_width=200)
    assert "lspci shows no Intel display devices either." in result.output
    assert "lspci is not installed" not in result.output


def test_guided_start_without_enabled_gpu_does_not_say_download_and_start(tmp_path, monkeypatch):
    from arc_llama.config import GPUConfig

    for gpus in (
        [],
        [GPUConfig("0000:03:00.0", 0, "battlemage", vram_mb=24576, enabled=False)],
    ):
        cfg = Config()
        cfg.paths.state_dir = str(tmp_path / "state")
        cfg.paths.models_dir = str(tmp_path / "models")
        cfg.paths.skills_dir = str(tmp_path / "skills")
        cfg.gpus = gpus
        cfg.models = []
        cfg_path = tmp_path / "config.toml"
        cfg.save(cfg_path)
        monkeypatch.delenv("ARC_LLAMA_ADMIN_TOKEN", raising=False)
        monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda **_: [])
        monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "free")
        monkeypatch.setattr(
            "arc_llama.server.create_app",
            lambda *a, **kw: SimpleNamespace(state=SimpleNamespace(router=None)),
        )
        monkeypatch.setattr("arc_llama.browser_launch.serve_in_browser", Mock())
        monkeypatch.setattr("uvicorn.run", Mock())
        with patch("signal.signal"), patch("atexit.register"):
            result = CliRunner().invoke(
                cli, ["--config", str(cfg_path), "start", "--no-open"], terminal_width=200
            )
        assert result.exit_code == 0, result.output
        assert "No Intel GPU detected yet" in result.output
        assert "Download and start" not in result.output


def test_docs_cover_windows_venv_uninstall_and_container_link():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    usage = (REPO_ROOT / "docs" / "usage.md").read_text(encoding="utf-8")
    gpu_setup = (REPO_ROOT / "docs" / "gpu-setup.md").read_text(encoding="utf-8")

    assert r".\.venv\Scripts\pip" in readme
    assert '<a name="uninstalling"></a>' in readme
    assert r".\.venv\Scripts\pip" in usage
    assert "## Uninstalling" in usage
    assert "pipx uninstall arc-llama" in usage
    assert "~/.config/arc-llama" in usage
    assert "%APPDATA%\\arc-llama" in usage
    assert "~/.local/state/arc-llama" in usage
    assert "%LOCALAPPDATA%\\arc-llama" in usage
    assert "~/.local/share/arc-llama/models" in usage
    assert "%LOCALAPPDATA%\\arc-llama\\models" in usage
    assert "move or spare `models`" in usage
    assert "as in the README" not in gpu_setup
    assert "[Container](container.md)" in gpu_setup
