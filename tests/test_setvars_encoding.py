"""Tests for UTF-16 Windows setvars decoding, Linux path quoting, and partial failures."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pytest

import arc_llama.platform_checks as checks


def test_windows_setvars_utf16_unicode_and_ascii_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_dir = tmp_path / "Müller Élodie Иван"
    user_dir.mkdir()
    setvars = user_dir / "setvars.bat"
    setvars.touch()

    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        captured["wrapper"] = Path(cmd[-1]).read_text(encoding="ascii")
        lines = [
            "TEMP=C:\\Users\\Müller\\Temp",
            "USERPROFILE=C:\\Users\\Élodie",
            "ONEAPI_ROOT=C:\\Users\\Иван\\oneAPI",
            f"_ARC_LLAMA_SETVARS={setvars}",
            f"_ARC_LLAMA_SETVARS_DIR={user_dir}",
            "_ARC_LLAMA_RC=0",
        ]
        stdout = ("\ufeff" + "\r\n".join(lines) + "\r\n").encode("utf-16-le")
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr=b"")

    monkeypatch.setattr(checks.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", fake_run)

    env = checks.source_setvars(setvars)
    assert captured["cmd"][:3] == ["cmd", "/U", "/C"]  # type: ignore[index]
    kwargs = captured["kwargs"]
    assert kwargs["text"] is False  # type: ignore[index]
    assert kwargs["env"]["_ARC_LLAMA_SETVARS"] == str(setvars)  # type: ignore[index]
    assert kwargs["env"]["_ARC_LLAMA_SETVARS_DIR"] == str(user_dir)  # type: ignore[index]
    wrapper = captured["wrapper"]
    assert str(setvars) not in wrapper  # type: ignore[operator]
    assert ">nul 2>&1" in wrapper  # type: ignore[operator]
    assert env == {
        "TEMP": "C:\\Users\\Müller\\Temp",
        "USERPROFILE": "C:\\Users\\Élodie",
        "ONEAPI_ROOT": "C:\\Users\\Иван\\oneAPI",
    }


def test_windows_setvars_nonzero_warns_and_keeps_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    setvars = tmp_path / "setvars.bat"
    setvars.touch()

    def fake_run(cmd, **_kwargs):
        stdout = "ONEAPI_ROOT=C:\\oneAPI\r\nSYCL_OK=1\r\n".encode("utf-16-le")
        return subprocess.CompletedProcess(cmd, 1, stdout=stdout, stderr=b"")

    monkeypatch.setattr(checks.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", fake_run)

    with caplog.at_level(logging.WARNING, logger="arc_llama.platform_checks"):
        env = checks.source_setvars(setvars)

    assert env == {"ONEAPI_ROOT": "C:\\oneAPI", "SYCL_OK": "1"}
    assert "exited with code 1" in caplog.text


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")
def test_linux_setvars_quotes_single_quote_in_path(tmp_path: Path) -> None:
    quoted_dir = tmp_path / "it's a dir"
    quoted_dir.mkdir()
    setvars = quoted_dir / "setvars.sh"
    setvars.write_text('export ARC_TEST_SETVARS="quoted-ok"\n', encoding="utf-8")

    env = checks.source_setvars(setvars)
    assert env.get("ARC_TEST_SETVARS") == "quoted-ok"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX bash script test")
def test_linux_setvars_nonzero_warns_and_keeps_vars(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    setvars = tmp_path / "setvars.sh"
    setvars.write_text('export ARC_PARTIAL_VAR="kept"\nfalse\n', encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="arc_llama.platform_checks"):
        env = checks.source_setvars(setvars)

    # Real bash should preserve setvars.sh's non-zero exit code, warn, and
    # still return the variables that were exported before it failed.
    assert env.get("ARC_PARTIAL_VAR") == "kept"
    assert "exited with code 1" in caplog.text


def test_linux_setvars_nonzero_returncode_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    setvars = tmp_path / "setvars.sh"
    setvars.touch()

    def fake_run(cmd, **_kwargs):
        assert "&&" not in cmd[-1]
        return subprocess.CompletedProcess(
            cmd, 2, stdout=b"ARC_KEEP=yes\0", stderr=b""
        )

    monkeypatch.setattr(checks.sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", fake_run)

    with caplog.at_level(logging.WARNING, logger="arc_llama.platform_checks"):
        env = checks.source_setvars(setvars)

    assert env == {"ARC_KEEP": "yes"}
    assert "exited with code 2" in caplog.text
