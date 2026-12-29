from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import arc_llama.autostart as auto
from arc_llama.cli import cli


@pytest.mark.skipif(sys.platform == "win32", reason="systemd is unavailable on Windows")
@pytest.mark.parametrize(
    ("executable", "quoted"),
    [
        ("/opt/My Apps/venv/bin/arc-llama", '"/opt/My Apps/venv/bin/arc-llama"'),
        (r'/opt/My "Apps"\venv/bin/arc-llama', r'"/opt/My \"Apps\"\\venv/bin/arc-llama"'),
        ("/opt/100%/bin/arc-llama", '"/opt/100%%/bin/arc-llama"'),
    ],
)
def test_systemd_print_quotes_executable_and_config(monkeypatch, tmp_path, executable, quoted):
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda name: executable)
    cfg = tmp_path / "My Configs" / "config.toml"

    result = CliRunner().invoke(cli, ["-c", str(cfg), "systemd"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == auto.SYSTEMD_MARKER
    assert f'ExecStart={quoted} --config "{cfg.resolve()}" serve' in lines


@pytest.mark.skipif(sys.platform == "win32", reason="systemd is unavailable on Windows")
@pytest.mark.parametrize(
    ("name", "expected_quoted"),
    [
        ("my config.toml", lambda p: f'"{p}"'),
        ('weird "cfg" 100%.toml', lambda p: '"' + str(p).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'),
    ],
)
def test_systemd_print_quotes_config_special_chars(monkeypatch, tmp_path, name, expected_quoted):
    executable = "/opt/arc/bin/arc-llama"
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda _: executable)
    cfg = tmp_path / "dir with spaces" / name

    result = CliRunner().invoke(cli, ["--config", str(cfg), "systemd"])

    assert result.exit_code == 0, result.output
    assert f'ExecStart="{executable}" --config {expected_quoted(cfg.resolve())} serve' in result.output.splitlines()


@pytest.mark.skipif(sys.platform == "win32", reason="systemd is unavailable on Windows")
def test_systemd_write_matches_printed_unit_as_utf8(monkeypatch, tmp_path):
    executable = "/opt/My Apps/venv/bin/arc-llama"
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda name: executable)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    cfg = tmp_path / "config.toml"
    args = ["-c", str(cfg), "systemd", "--description", "Café 東京"]
    runner = CliRunner()

    printed = runner.invoke(cli, args)
    written = runner.invoke(cli, [*args, "--write"])

    assert printed.exit_code == 0, printed.output
    assert written.exit_code == 0, written.output
    target = tmp_path / ".config" / "systemd" / "user" / "arc-llama.service"
    unit = target.read_bytes().decode("utf-8")
    assert printed.output == unit + "\n"
    assert unit.splitlines()[0] == auto.SYSTEMD_MARKER
    assert f'ExecStart="{executable}" --config "{cfg.resolve()}" serve' in unit.splitlines()
    assert "Description=Café 東京" in unit.splitlines()
    assert "loginctl enable-linger" in written.output


@pytest.mark.skipif(sys.platform == "win32", reason="systemd is unavailable on Windows")
@pytest.mark.parametrize("known", [True, False])
def test_systemd_write_respects_unit_path(monkeypatch, tmp_path, known):
    home = tmp_path / "fakehome"
    xdg = tmp_path / "custom-xdg"
    xdg_unit_dir = xdg / "systemd" / "user"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setattr(
        auto.shutil,
        "which",
        lambda name: "/opt/arc/bin/arc-llama" if name == "arc-llama" else ("/usr/bin/systemctl" if name == "systemctl" else None),
    )

    unit_path_value = f"{xdg_unit_dir} /etc/systemd/user" if known else f"{home / '.config' / 'systemd' / 'user'} /etc/systemd/user"

    def fake_run(args, **kwargs):
        assert args == ["/usr/bin/systemctl", "--user", "show", "-p", "UnitPath"]
        return subprocess.CompletedProcess(args, 0, f"UnitPath={unit_path_value}\n", "")

    monkeypatch.setattr(auto.subprocess, "run", fake_run)

    result = CliRunner().invoke(cli, ["-c", str(tmp_path / "config.toml"), "systemd", "--write"])

    assert result.exit_code == 0, result.output
    expected_dir = xdg_unit_dir if known else home / ".config" / "systemd" / "user"
    assert (expected_dir / "arc-llama.service").is_file()
    other_dir = (home / ".config" / "systemd" / "user") if known else xdg_unit_dir
    assert not (other_dir / "arc-llama.service").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("systemd-analyze") is None,
    reason="systemd-analyze is unavailable",
)
def test_systemd_analyze_verify_accepts_generated_unit(monkeypatch, tmp_path):
    exe = tmp_path / "bin with spaces" / "arc-llama"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)
    cfg = tmp_path / "config dir" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("[server]\nport = 11437\n", encoding="utf-8")
    monkeypatch.setattr("arc_llama.cli.shutil.which", lambda _: str(exe))

    result = CliRunner().invoke(cli, ["--config", str(cfg), "systemd"])
    assert result.exit_code == 0, result.output
    unit_file = tmp_path / "arc-llama.service"
    unit_file.write_text(result.output, encoding="utf-8")

    runtime_dir = tmp_path / "empty-runtime"
    runtime_dir.mkdir()
    verify = subprocess.run(
        ["systemd-analyze", "--user", "verify", str(unit_file)],
        env={"XDG_RUNTIME_DIR": str(runtime_dir), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify.returncode == 0, verify.stderr or verify.stdout


def test_systemd_windows_early_exit(monkeypatch, tmp_path):
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    result = CliRunner().invoke(
        cli, ["-c", str(tmp_path / "config.toml"), "systemd", "--write"]
    )

    assert result.exit_code == 1
    assert "systemd is not available on Windows." in result.output
    assert not (tmp_path / ".config" / "systemd").exists()
