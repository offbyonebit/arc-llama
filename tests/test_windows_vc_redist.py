"""Tests for Windows Visual C++ Redistributable missing-DLL detection."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from arc_llama.arch import Backend
from arc_llama.cli import cli
from arc_llama.config import Config
from arc_llama.runtime import (
    STATUS_DLL_NOT_FOUND,
    VC_REDIST_URL,
    RuntimeInstallResult,
    check_windows_runtime_dlls,
)
from arc_llama.starter_discovery import Starter, check_runtime


def _sample_starter() -> Starter:
    return Starter(
        id="example-model",
        name="Example Model",
        repo="example/model-gguf",
        file="model.gguf",
        size_mb=1,
        revision="a" * 40,
        license="apache-2.0",
        architecture="qwen3",
        size_bytes=1024,
    )


def test_check_windows_runtime_dlls_noop_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    import arc_llama.runtime as rt

    called = False

    def fail_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should not be called off Windows")

    monkeypatch.setattr(rt.sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", fail_run)
    assert check_windows_runtime_dlls("llama-server") is None
    assert not called


@pytest.mark.parametrize("code", [STATUS_DLL_NOT_FOUND, -1073741515])
def test_check_windows_runtime_dlls_reports_missing_vc_redist(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    import arc_llama.runtime as rt

    calls: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, code, stdout=b"", stderr=b"")

    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", fake_run)
    msg = check_windows_runtime_dlls("C:/arc/llama-server.exe")
    assert msg is not None
    assert "Visual C++ Redistributable" in msg
    assert "MSVCP140" in msg
    assert VC_REDIST_URL in msg
    assert calls == [["C:/arc/llama-server.exe", "--version"]]


def test_check_windows_runtime_dlls_ok_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    import arc_llama.runtime as rt

    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout=b"ok", stderr=b""),
    )
    assert check_windows_runtime_dlls("llama-server.exe") is None

    def raise_timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="llama-server.exe", timeout=15)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    assert check_windows_runtime_dlls("llama-server.exe") is None

    def raise_oserror(*_args, **_kwargs):
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", raise_oserror)
    assert check_windows_runtime_dlls("llama-server.exe") is None


def test_check_windows_runtime_dlls_uses_get_and_restores_error_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    from types import SimpleNamespace

    import arc_llama.runtime as rt

    events: list[tuple[str, int | None]] = []

    def get_error_mode() -> int:
        events.append(("get", None))
        return 0x8000

    def set_error_mode(mode: int) -> int:
        events.append(("set", mode))
        return 0x8000

    fake_kernel32 = SimpleNamespace(GetErrorMode=get_error_mode, SetErrorMode=set_error_mode)
    fake_windll = SimpleNamespace(kernel32=fake_kernel32)
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    monkeypatch.setattr(rt.sys, "platform", "win32")

    def fake_run(cmd, **_kwargs):
        events.append(("run", None))
        return subprocess.CompletedProcess(cmd, STATUS_DLL_NOT_FOUND, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    msg = check_windows_runtime_dlls("llama-server.exe")
    assert msg is not None
    assert events == [
        ("get", None),
        ("set", 0x8003),
        ("run", None),
        ("set", 0x8000),
    ]


def test_starter_check_runtime_runs_dll_check_before_device_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arc_llama.runtime as rt
    import arc_llama.starter_discovery as sd

    order: list[str] = []

    def fake_dll_check(_cmd, timeout=15.0):
        order.append("dll")
        return f"Visual C++ Redistributable missing: {VC_REDIST_URL}"

    def fake_identity(_cmd):
        order.append("identity")
        return ("id", "ver")

    monkeypatch.setattr(rt, "check_windows_runtime_dlls", fake_dll_check)
    monkeypatch.setattr(sd, "runtime_identity", fake_identity)

    with pytest.raises(ValueError, match="Visual C\\+\\+ Redistributable"):
        asyncio.run(check_runtime(_sample_starter(), "llama-server.exe"))
    assert order == ["dll"]


def test_install_runtime_reports_missing_vc_redist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.runtime as rt

    binary = tmp_path / "llama-server.exe"
    binary.write_text("exe", encoding="utf-8")
    cfg_path = tmp_path / "config.toml"
    Config().save(cfg_path)

    monkeypatch.setattr(
        rt,
        "install_runtime",
        lambda **_kwargs: RuntimeInstallResult(
            binary_path=binary,
            backend=Backend.VULKAN,
            requested_backend="vulkan",
            tag="b12986",
            install_dir=tmp_path,
            set_as_default=True,
        ),
    )
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, STATUS_DLL_NOT_FOUND, stdout=b"", stderr=b""),
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "install-runtime"])
    assert result.exit_code == 1
    assert "Visual C++ Redistributable" in result.output
    assert VC_REDIST_URL in result.output


def test_start_reports_missing_vc_redist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.browser_launch as bl
    import arc_llama.cli as cli_mod
    import arc_llama.runtime as rt

    binary = tmp_path / "llama-server.exe"
    binary.write_text("exe", encoding="utf-8")
    cfg_path = tmp_path / "config.toml"
    cfg = Config()
    cfg.paths.llama_server = str(binary)
    cfg.save(cfg_path)

    monkeypatch.setattr(bl, "probe_local_port", lambda _port: "free")
    monkeypatch.setattr(cli_mod, "_detect_missing_gpus", lambda _cfg: None)
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, STATUS_DLL_NOT_FOUND, stdout=b"", stderr=b""),
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "start", "--no-open"])
    assert result.exit_code == 1
    assert "Visual C++ Redistributable" in result.output
    assert VC_REDIST_URL in result.output


def test_doctor_reports_missing_vc_redist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.cli as cli_mod
    import arc_llama.cli_diagnostics as diag
    import arc_llama.runtime as rt

    binary = tmp_path / "llama-server.exe"
    binary.write_text("exe", encoding="utf-8")
    cfg_path = tmp_path / "config.toml"
    cfg = Config()
    cfg.paths.llama_server = str(binary)
    cfg.save(cfg_path)

    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda enrich=True: [])
    monkeypatch.setattr(diag, "lspci_intel_gpus", lambda: "")
    monkeypatch.setattr(diag, "level_zero_loader_present", lambda: (True, "ze_loader.dll"))
    monkeypatch.setattr(diag, "oneapi_setvars_path", lambda: None)
    monkeypatch.setattr(diag, "detect_backends", lambda _p: {Backend.VULKAN})
    monkeypatch.setattr(diag, "detect_llama_server_backend", lambda _p: Backend.VULKAN)
    monkeypatch.setattr(diag.shutil, "which", lambda _name: None)
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, STATUS_DLL_NOT_FOUND, stdout=b"", stderr=b""),
    )
    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "doctor", "--json"])
    assert result.exit_code == 2
    assert "windows_vc_redist" in result.output
    assert "Visual C++ Redistributable" in result.output
    assert VC_REDIST_URL in result.output
