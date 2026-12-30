from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

from arc_llama.config import apply_llama_config_env
from arc_llama.known_bad_runtimes import installed_runtime_warning, known_bad_reason
from arc_llama.runtime import older_runtime_notice
from arc_llama.runtime_pin import PINNED_BUILDS, pinned_build
from arc_llama.server_caps import _cache as caps_cache
from arc_llama.server_caps import probe_server_caps


@pytest.mark.parametrize("os_name", ["linux", "windows"])
@pytest.mark.parametrize("backend", ["vulkan", "sycl"])
def test_every_path_starts_at_b12986(os_name: str, backend: str) -> None:
    assert pinned_build(os_name, backend) == "b12986"


def test_changing_one_path_changes_only_that_path(monkeypatch: pytest.MonkeyPatch) -> None:
    updated = {**PINNED_BUILDS, ("linux", "vulkan"): "b13714"}
    monkeypatch.setattr("arc_llama.runtime_pin.PINNED_BUILDS", updated)
    assert pinned_build("linux", "vulkan") == "b13714"
    assert pinned_build("windows", "vulkan") == "b12986"
    assert pinned_build("linux", "sycl") == "b12986"
    assert pinned_build("windows", "sycl") == "b12986"


def test_older_runtime_notice_skips_blocked_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install = tmp_path / "runtime" / "llama-b12240-sycl"
    (install / "bin").mkdir(parents=True)
    binary = install / "bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    binary.write_bytes(b"runtime")
    (install / ".arc-llama-runtime.json").write_text(
        json.dumps({"tag": "b12240", "backend": "sycl"}), encoding="utf-8"
    )
    monkeypatch.setattr("arc_llama.runtime.host_platform", lambda: ("windows", "x64"))
    monkeypatch.setitem(PINNED_BUILDS, ("windows", "sycl"), "b13071")
    assert older_runtime_notice(binary) is None


def test_b13039_reason_and_linux_warning(tmp_path: Path) -> None:
    reason = known_bad_reason("b13071", "windows", "sycl")
    assert reason is not None and "no confirmed fix" in reason
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"runtime")
    (tmp_path / ".arc-llama-runtime.json").write_text(
        json.dumps({"tag": "b12450", "backend": "vulkan"}), encoding="utf-8"
    )
    warning = installed_runtime_warning(binary, "linux", "vulkan")
    assert warning is not None and "b12450" in warning and "prompt cache" in warning


def test_apply_llama_config_env_linux_and_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old_cfg = str(tmp_path / "old-config")
    state_dir = tmp_path / "state"
    env = {"XDG_CONFIG_HOME": old_cfg, "XDG_CONFIG_DIRS": "/etc/xdg"}
    apply_llama_config_env(env, state_dir=state_dir, os_name="linux")
    assert env["XDG_CONFIG_HOME"] == str(state_dir / "llama-config")
    assert env["XDG_CONFIG_DIRS"] == f"{old_cfg}:/etc/xdg"
    # Second call is idempotent and does not prepend llama-config to XDG_CONFIG_DIRS.
    apply_llama_config_env(env, state_dir=state_dir, os_name="linux")
    assert env["XDG_CONFIG_DIRS"] == f"{old_cfg}:/etc/xdg"

    win_env = {"APPDATA": "C:\\Users\\demo\\AppData\\Roaming", "LOCALAPPDATA": "C:\\Users\\demo\\AppData\\Local"}
    apply_llama_config_env(win_env, state_dir=state_dir, os_name="windows")
    assert win_env["APPDATA"] == str(state_dir / "llama-config")
    assert win_env["LOCALAPPDATA"] == "C:\\Users\\demo\\AppData\\Local"

    override_env = {"XDG_CONFIG_HOME": "/custom/xdg", "XDG_CONFIG_DIRS": "/custom/dirs"}
    apply_llama_config_env(
        override_env,
        state_dir=state_dir,
        overrides={"XDG_CONFIG_HOME": "/custom/xdg", "XDG_CONFIG_DIRS": "/custom/dirs"},
        os_name="linux",
    )
    assert override_env["XDG_CONFIG_HOME"] == "/custom/xdg"
    assert override_env["XDG_CONFIG_DIRS"] == "/custom/dirs"

    # Case-insensitive Windows override check and empty state_dir fallback.
    win_override = {"AppData": "C:\\Custom"}
    apply_llama_config_env(win_override, state_dir=state_dir, overrides=win_override, os_name="windows")
    assert win_override["AppData"] == "C:\\Custom"
    assert "APPDATA" not in win_override

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "fallback-state"))
    empty_state_env: dict[str, str] = {}
    apply_llama_config_env(empty_state_env, state_dir="", os_name="windows")
    assert empty_state_env["APPDATA"] == str(tmp_path / "fallback-state" / "arc-llama" / "llama-config")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script test")
def test_compatibility_probe_output_uses_private_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from arc_llama.compatibility_io import probe_output

    user_cfg = tmp_path / "user-config"
    user_cfg.mkdir()
    state_dir = tmp_path / "state"
    env_dump = tmp_path / "compat-env.json"

    fake = tmp_path / "llama-server"
    fake.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, os\n"
        f"open({str(env_dump)!r}, 'w').write(json.dumps({{'XDG_CONFIG_HOME': os.environ.get('XDG_CONFIG_HOME'), 'XDG_CONFIG_DIRS': os.environ.get('XDG_CONFIG_DIRS')}}))\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(user_cfg))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_dir))
    rc, _ = asyncio.run(probe_output(str(fake), "llama"))
    assert rc == 0
    seen = json.loads(env_dump.read_text(encoding="utf-8"))
    assert seen["XDG_CONFIG_HOME"] == str(state_dir / "arc-llama" / "llama-config")
    assert seen["XDG_CONFIG_DIRS"].startswith(str(user_cfg))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script test")
def test_probe_server_caps_uses_private_config_dir_and_leaves_user_ini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_cfg = tmp_path / "user-config"
    ini = user_cfg / "llama.cpp" / "config.ini"
    ini.parent.mkdir(parents=True)
    ini.write_text("ctx-size = 999999\n", encoding="utf-8")
    state_dir = tmp_path / "state"
    env_dump = tmp_path / "env.json"

    fake = tmp_path / "llama-server"
    fake.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, os\n"
        f"open({str(env_dump)!r}, 'w').write(json.dumps({{'XDG_CONFIG_HOME': os.environ.get('XDG_CONFIG_HOME'), 'XDG_CONFIG_DIRS': os.environ.get('XDG_CONFIG_DIRS')}}))\n"
        f"print('--flash-attn')\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(user_cfg))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_dir))
    caps_cache.clear()
    probe_server_caps(str(fake))
    seen = json.loads(env_dump.read_text(encoding="utf-8"))
    assert seen["XDG_CONFIG_HOME"] == str(state_dir / "arc-llama" / "llama-config")
    assert seen["XDG_CONFIG_DIRS"].startswith(str(user_cfg))
    assert ini.read_text(encoding="utf-8") == "ctx-size = 999999\n"
