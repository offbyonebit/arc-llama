"""Unit and CLI tests for the Linux-first B-Line installer (PR 2)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from arc_llama.bline_runtime import (
    DEFAULT_BLINE_IMAGE,
    BLineInstallError,
    BLineInstallResult,
    install_bline_runtime,
)
from arc_llama.cli import cli
from arc_llama.config import Config, load_config


def _cp(rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=rc, stdout=stdout, stderr=stderr)


class TestInstallBLineDocker:
    def test_pull_happy_path(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if "inspect" in cmd:
                return _cp(rc=1, stderr="No such image")
            return _cp(rc=0, stdout="Pulled")

        res = install_bline_runtime(
            Config(),
            run=fake_run,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.mode == "docker"
        assert res.image == DEFAULT_BLINE_IMAGE
        assert res.already_installed is False
        assert res.dry_run is False
        assert calls == [
            ["/usr/bin/docker", "image", "inspect", DEFAULT_BLINE_IMAGE],
            ["/usr/bin/docker", "pull", DEFAULT_BLINE_IMAGE],
        ]

    def test_already_installed_skips_pull(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _cp(rc=0)

        res = install_bline_runtime(
            Config(),
            run=fake_run,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.already_installed is True
        assert "--force" in res.detail
        assert len(calls) == 1 and "inspect" in calls[0]

    def test_force_repulls_even_if_present(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _cp(rc=0)

        res = install_bline_runtime(
            Config(),
            force=True,
            run=fake_run,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.already_installed is False
        assert calls == [["/usr/bin/docker", "pull", DEFAULT_BLINE_IMAGE]]

    def test_dry_run_does_not_pull(self) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _cp(rc=1)

        res = install_bline_runtime(
            Config(),
            tag="v1.5.12",
            dry_run=True,
            run=fake_run,
            which=lambda name: "/usr/bin/docker" if name == "docker" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.dry_run is True
        assert res.image == "ghcr.io/nxtlvlyt/b-line:v1.5.12"
        assert calls == [["/usr/bin/docker", "image", "inspect", "ghcr.io/nxtlvlyt/b-line:v1.5.12"]]

    def test_pull_failure_raises(self) -> None:
        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return _cp(rc=1, stderr="network unreachable")

        with pytest.raises(BLineInstallError, match="network unreachable"):
            install_bline_runtime(
                Config(),
                run=fake_run,
                which=lambda name: "/usr/bin/docker" if name == "docker" else None,
                platform_name="linux",
                dri_exists=True,
            )

    def test_non_linux_and_missing_dri_and_missing_docker(self) -> None:
        with pytest.raises(BLineInstallError, match="WSL2"):
            install_bline_runtime(Config(), platform_name="win32", dri_exists=False)
        with pytest.raises(BLineInstallError, match="/dev/dri"):
            install_bline_runtime(
                Config(),
                platform_name="linux",
                dri_exists=False,
                which=lambda _n: "/usr/bin/docker",
            )
        with pytest.raises(BLineInstallError, match="docker not found"):
            install_bline_runtime(
                Config(),
                platform_name="linux",
                dri_exists=True,
                which=lambda _n: None,
            )

    def test_invalid_tag_rejected(self) -> None:
        with pytest.raises(BLineInstallError, match="Invalid B-Line tag"):
            install_bline_runtime(Config(), tag="bad tag!", platform_name="linux", dri_exists=True)


class TestInstallBLineNative:
    def test_existing_binary_short_circuits(self) -> None:
        res = install_bline_runtime(
            Config(),
            native=True,
            which=lambda name: "/usr/local/bin/bline-server" if name == "bline-server" else None,
            platform_name="linux",
            dri_exists=True,
        )
        assert res.mode == "native"
        assert res.already_installed is True
        assert res.binary == "/usr/local/bin/bline-server"

    def test_missing_git_gives_helpful_error(self) -> None:
        tools = {"bash": "/usr/bin/bash"}
        with pytest.raises(BLineInstallError, match="git"):
            install_bline_runtime(
                Config(),
                native=True,
                which=lambda name: tools.get(name),
                platform_name="linux",
                dri_exists=True,
            )

    def test_dry_run_reports_official_install_script(self, tmp_path: Path) -> None:
        tools = {"git": "/usr/bin/git", "bash": "/usr/bin/bash"}
        res = install_bline_runtime(
            Config(),
            native=True,
            dest=tmp_path / "bline",
            dry_run=True,
            which=lambda name: tools.get(name),
            platform_name="linux",
            dri_exists=True,
        )
        assert res.dry_run is True
        assert res.mode == "native"
        assert res.binary == str(tmp_path / "bline" / "src" / "build" / "bline-server")
        assert "scripts/install.sh" in res.detail

    def test_install_runs_official_install_script(self, tmp_path: Path) -> None:
        tools = {"git": "/usr/bin/git", "bash": "/usr/bin/bash"}
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            return _cp(rc=0)

        dest = tmp_path / "bline"
        res = install_bline_runtime(
            Config(),
            native=True,
            dest=dest,
            run=fake_run,
            which=lambda name: tools.get(name),
            platform_name="linux",
            dri_exists=True,
        )
        assert res.already_installed is False
        assert res.binary == str(dest / "src" / "build" / "bline-server")
        assert len(calls) == 2
        assert calls[0][0] == "/usr/bin/git" and "--branch" not in calls[0]
        assert calls[1] == [
            "/usr/bin/bash",
            str(dest / "src" / "scripts" / "install.sh"),
            "--no-serve",
            "--yes",
        ]

    def test_install_failure_raises(self, tmp_path: Path) -> None:
        tools = {"git": "/usr/bin/git", "bash": "/usr/bin/bash"}

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            if any("install.sh" in part for part in cmd):
                return _cp(rc=2, stderr="install error")
            return _cp(rc=0)

        with pytest.raises(BLineInstallError, match="install error"):
            install_bline_runtime(
                Config(),
                native=True,
                dest=tmp_path / "bline",
                run=fake_run,
                which=lambda name: tools.get(name),
                platform_name="linux",
                dri_exists=True,
            )


class TestInstallRuntimeCliBLine:
    def test_cli_docker_persists_bline_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "config.toml"
        Config().save(cfg_path)
        monkeypatch.setattr(
            "arc_llama.bline_runtime.install_bline_runtime",
            lambda *a, **k: BLineInstallResult(
                mode="docker",
                image="ghcr.io/nxtlvlyt/b-line:v1.5.12",
                binary="",
                already_installed=False,
                detail="Pulled image.",
            ),
        )
        runner = CliRunner()
        res = runner.invoke(cli, ["-c", str(cfg_path), "install-runtime", "--engine", "bline"])
        assert res.exit_code == 0, res.output
        assert "nxtlvltech" in res.output
        assert "https://github.com/nxtlvlyt/b-line" in res.output
        loaded = load_config(cfg_path)
        assert loaded.bline.mode == "docker"
        assert loaded.bline.image == "ghcr.io/nxtlvlyt/b-line:v1.5.12"

    def test_cli_native_dry_run_does_not_modify_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_path = tmp_path / "config.toml"
        cfg = Config()
        cfg.server.admin_token = "test-token"
        cfg.save(cfg_path)
        before = cfg_path.read_text(encoding="utf-8")
        monkeypatch.setattr(
            "arc_llama.bline_runtime.install_bline_runtime",
            lambda *a, **k: BLineInstallResult(
                mode="native",
                image="",
                binary="/tmp/bline/build/bline-server",
                already_installed=False,
                dry_run=True,
                detail="Would build.",
            ),
        )
        runner = CliRunner()
        res = runner.invoke(
            cli,
            ["-c", str(cfg_path), "install-runtime", "--engine", "bline", "--native", "--dry-run"],
        )
        assert res.exit_code == 0, res.output
        assert "Dry run" in res.output
        assert cfg_path.read_text(encoding="utf-8") == before

    def test_cli_rejects_optimized_with_bline(self, tmp_path: Path) -> None:
        cfg_path = tmp_path / "config.toml"
        Config().save(cfg_path)
        runner = CliRunner()
        res = runner.invoke(
            cli,
            ["-c", str(cfg_path), "install-runtime", "--engine", "bline", "--optimized"],
        )
        assert res.exit_code != 0
        assert "only supported for --engine llama_cpp" in res.output
