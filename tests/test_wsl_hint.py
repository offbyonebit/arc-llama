from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import click
import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from arc_llama.api.onboarding import register_onboarding_routes
from arc_llama.arch import Arch
from arc_llama.cli import _bootstrap_run_config, cli
from arc_llama.config import Config, GPUConfig, PathsConfig, ServerConfig
from arc_llama.detect import DetectedGPU
from arc_llama.onboarding import FirstAnswerSetup
from arc_llama.server import _read_json_body, _require_admin


def _detected_gpu() -> DetectedGPU:
    return DetectedGPU(
        pci_slot="0000:03:00.0",
        device_id=0xE212,
        arch=Arch.BATTLEMAGE,
        name="Intel Arc Pro B60",
        driver="xe",
        vram_mb=24576,
        drm_card="card1",
        drm_render="renderD128",
        sysfs_path="",
    )


def _gpu_config() -> GPUConfig:
    return GPUConfig(
        pci_slot="0000:03:00.0",
        sycl_index=0,
        arch="battlemage",
        vram_mb=24576,
        enabled=True,
        name="Intel Arc Pro B60",
    )


def _assert_has_wsl_hint(text: str) -> None:
    flat = " ".join(text.split())
    assert "WSL" in flat
    assert "Windows" in flat
    assert "127.0.0.1" in flat
    assert "networkingMode=mirrored" in flat
    assert ".wslconfig" in flat
    assert "serve --lan" in flat
    assert "ip route show" in flat


def _assert_no_wsl_hint(text: str) -> None:
    assert "networkingMode=mirrored" not in text
    assert ".wslconfig" not in text
    assert "Running inside WSL" not in text


@pytest.mark.parametrize(
    ("release", "platform_name", "expected"),
    [
        ("5.15.167.4-microsoft-standard-WSL2", "linux", True),
        ("4.4.0-19041-Microsoft", "linux", True),
        ("6.6.36-MICROSOFT-standard-WSL2", "linux", True),
        ("6.14.0-37-generic", "linux", False),
        ("5.15.167.4-microsoft-standard-WSL2", "win32", False),
    ],
)
def test_is_wsl_matches_microsoft_kernel_case_insensitively(
    monkeypatch, release: str, platform_name: str, expected: bool
):
    from arc_llama.detect import is_wsl

    monkeypatch.setattr(sys, "platform", platform_name)
    monkeypatch.setattr("platform.release", lambda: release)
    assert is_wsl() is expected


def test_init_wsl_no_gpu_shows_windows_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [])

    result = CliRunner().invoke(
        cli, ["-c", str(tmp_path / "config.toml"), "init", "--no-scan"]
    )
    assert result.exit_code == 2
    _assert_has_wsl_hint(result.output)


def test_init_linux_no_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "6.14.0-37-generic")
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [])

    result = CliRunner().invoke(
        cli, ["-c", str(tmp_path / "config.toml"), "init", "--no-scan"]
    )
    assert result.exit_code == 2
    _assert_no_wsl_hint(result.output)


def test_init_wsl_with_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    config_file = tmp_path / "config.toml"
    cfg = Config(paths=PathsConfig(models_dir=str(tmp_path / "models")), gpus=[_gpu_config()])
    monkeypatch.setattr("arc_llama.cli._IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [_detected_gpu()])
    monkeypatch.setattr("arc_llama.cli.init_config_from_detection", lambda *_a, **_kw: cfg)
    monkeypatch.setattr(
        "arc_llama.cli._resolve_llama_server",
        lambda _explicit, _prev=None: str(tmp_path / "missing-llama-server"),
    )
    monkeypatch.setattr("arc_llama.cli._print_gpu_table", lambda _gpus: None)

    result = CliRunner().invoke(cli, ["-c", str(config_file), "init", "--no-scan"])
    assert result.exit_code == 0, result.output
    _assert_no_wsl_hint(result.output)


def test_run_bootstrap_wsl_no_gpu_shows_windows_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.167.4-Microsoft-standard-WSL2")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: Config())
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [])

    with pytest.raises(click.ClickException) as exc_info:
        _bootstrap_run_config(tmp_path / "config.toml")
    _assert_has_wsl_hint(str(exc_info.value))


def test_run_bootstrap_linux_no_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "6.14.0-37-generic")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: Config())
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda: [])

    with pytest.raises(click.ClickException) as exc_info:
        _bootstrap_run_config(tmp_path / "config.toml")
    _assert_no_wsl_hint(str(exc_info.value))


def test_run_bootstrap_wsl_with_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    cfg = Config(gpus=[_gpu_config()])
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    monkeypatch.setattr("arc_llama.cli.load_config", lambda _path: cfg)

    out = _bootstrap_run_config(tmp_path / "config.toml")
    assert out.gpus


def _patch_doctor_env(monkeypatch, tmp_path: Path, release: str, gpus: list[DetectedGPU]):
    import arc_llama.cli as cli_mod
    import arc_llama.cli_diagnostics as diagnostics
    import arc_llama.plugins as plugins

    cfg = Config()
    cfg.paths.llama_server = str(tmp_path / "missing-runtime")
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", False)
    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: release)
    import platform

    monkeypatch.setattr(
        "platform.uname",
        lambda: platform.uname_result(
            system="Linux",
            node="host",
            release=release,
            version="#1",
            machine="x86_64",
        ),
    )
    monkeypatch.setattr(cli_mod, "load_config", lambda _: cfg)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: gpus)
    monkeypatch.setattr(diagnostics, "lspci_intel_gpus", lambda: "")
    monkeypatch.setattr(diagnostics.shutil, "which", lambda _name: None)
    monkeypatch.setattr(diagnostics, "level_zero_loader_present", lambda: (False, ""))
    monkeypatch.setattr(diagnostics, "oneapi_setvars_path", lambda: None)
    monkeypatch.setattr(plugins, "plugin_health", lambda: [])
    # Asking the real kernel crashes when these tests run on Windows.
    monkeypatch.setattr("arc_llama.agent.landlock.abi_version", lambda: 4)


def test_doctor_wsl_no_gpu_shows_windows_hint_in_text_and_json(tmp_path, monkeypatch):
    _patch_doctor_env(monkeypatch, tmp_path, "5.15.167.4-microsoft-standard-WSL2", [])
    runner = CliRunner()
    config_path = str(tmp_path / "config.toml")

    human = runner.invoke(cli, ["-c", config_path, "doctor"])
    _assert_has_wsl_hint(human.output)

    json_result = runner.invoke(cli, ["-c", config_path, "doctor", "--json"])
    data = json.loads(json_result.output)
    gpu_check = next(c for c in data["checks"] if c["name"] == "gpus")
    assert gpu_check["status"] == "fail"
    _assert_has_wsl_hint(gpu_check.get("hint", ""))


def test_doctor_linux_no_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    _patch_doctor_env(monkeypatch, tmp_path, "6.14.0-37-generic", [])
    runner = CliRunner()
    config_path = str(tmp_path / "config.toml")

    human = runner.invoke(cli, ["-c", config_path, "doctor"])
    _assert_no_wsl_hint(human.output)

    json_result = runner.invoke(cli, ["-c", config_path, "doctor", "--json"])
    data = json.loads(json_result.output)
    gpu_check = next(c for c in data["checks"] if c["name"] == "gpus")
    _assert_no_wsl_hint(gpu_check.get("hint", ""))


def test_doctor_wsl_with_gpu_omits_wsl_hint(tmp_path, monkeypatch):
    _patch_doctor_env(
        monkeypatch, tmp_path, "5.15.167.4-microsoft-standard-WSL2", [_detected_gpu()]
    )
    runner = CliRunner()
    config_path = str(tmp_path / "config.toml")

    human = runner.invoke(cli, ["-c", config_path, "doctor"])
    _assert_no_wsl_hint(human.output)

    json_result = runner.invoke(cli, ["-c", config_path, "doctor", "--json"])
    data = json.loads(json_result.output)
    gpu_check = next(c for c in data["checks"] if c["name"] == "gpus")
    assert gpu_check["status"] == "ok"
    _assert_no_wsl_hint(gpu_check.get("hint", ""))


def _make_onboarding_app(tmp_path: Path, cfg: Config) -> FastAPI:
    app = FastAPI()
    app.state.cfg = cfg
    app.state.router = SimpleNamespace(
        running_models=Mock(return_value=[]),
        _build_servers=Mock(),
        ensure_active=AsyncMock(),
    )
    register_onboarding_routes(
        app,
        require_admin=_require_admin,
        read_json_body=_read_json_body,
        config_path=tmp_path / "config.toml",
    )
    return app


def test_onboarding_public_and_detect_wsl_hint(tmp_path, monkeypatch):
    cfg = Config(server=ServerConfig(admin_token="tok"))
    router = SimpleNamespace(running_models=Mock(return_value=[]))
    setup = FirstAnswerSetup(cfg, tmp_path / "config.toml", router)

    monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "5.15.167.4-microsoft-standard-WSL2")
    monkeypatch.setattr("arc_llama.detect.detect_gpus", lambda: [])

    public_wsl = setup.public()
    _assert_has_wsl_hint(public_wsl.get("wsl_hint") or "")

    # WSL with a configured GPU must not show the hint.
    cfg_with_gpu = Config(gpus=[_gpu_config()], server=ServerConfig(admin_token="tok"))
    setup_gpu = FirstAnswerSetup(cfg_with_gpu, tmp_path / "config.toml", router)
    assert setup_gpu.public().get("wsl_hint") is None

    # Normal Linux without GPU must not show the hint.
    monkeypatch.setattr("platform.release", lambda: "6.14.0-37-generic")
    assert setup.public().get("wsl_hint") is None


def test_onboarding_detect_action_wsl_hint(tmp_path, monkeypatch):
    import asyncio

    async def _run():
        cfg = Config(server=ServerConfig(admin_token="tok"))
        app = _make_onboarding_app(tmp_path, cfg)
        headers = {"Authorization": "Bearer tok"}
        monkeypatch.setattr("arc_llama.detect.sys.platform", "linux")
        monkeypatch.setattr("arc_llama.detect.detect_gpus", lambda: [])

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            monkeypatch.setattr(
                "platform.release", lambda: "5.15.167.4-microsoft-standard-WSL2"
            )
            resp_wsl = await client.post(
                "/admin/onboarding", json={"action": "detect"}, headers=headers
            )
            assert resp_wsl.status_code == 400
            _assert_has_wsl_hint(resp_wsl.json()["detail"])

            monkeypatch.setattr("platform.release", lambda: "6.14.0-37-generic")
            resp_linux = await client.post(
                "/admin/onboarding", json={"action": "detect"}, headers=headers
            )
            assert resp_linux.status_code == 400
            _assert_no_wsl_hint(resp_linux.json()["detail"])

    asyncio.run(_run())


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_onboarding_js_renders_wsl_hint():
    onboarding_js = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "arc_llama"
        / "static"
        / "dashboard"
        / "onboarding.js"
    )
    script = r"""
const fs = require("fs");
const vm = require("vm");
const code = fs.readFileSync(process.argv[1], "utf8");
function makeEl() {
  return {
    textContent: "",
    hidden: false,
    disabled: false,
    href: "",
    dataset: {},
    classList: { toggle() {} },
    setAttribute() {},
    removeAttribute() {},
    addEventListener() {},
    closest() { return makeEl(); },
    querySelectorAll() { return []; },
  };
}
const elements = {};
const host = {
  querySelector(sel) {
    if (!elements[sel]) elements[sel] = makeEl();
    return elements[sel];
  },
};
const doc = {
  hidden: false,
  addEventListener() {},
  querySelector(sel) {
    if (sel === "#first-answer") return host;
    if (!elements[sel]) elements[sel] = makeEl();
    return elements[sel];
  },
};
const ctx = {
  window: {},
  document: doc,
  location: { assign() {} },
  sessionStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
  setTimeout,
  clearTimeout,
  Date,
  Math,
  Number,
  String,
  Promise,
  Error,
};
vm.runInNewContext(code, ctx);
async function run(payload) {
  for (const k of Object.keys(elements)) delete elements[k];
  const controller = ctx.window.ArcDashboard.createOnboardingController({
    document: doc,
    request: async () => ({ ok: true, status: 200, json: async () => payload }),
    authHeaders: () => ({}),
    chooseAnother() {},
    scanExisting() {},
    refreshStatus: async () => ({ models: [] }),
  });
  await controller.poll(true);
  return elements['[data-setup="description"]'].textContent;
}
(async () => {
  const hint = "Running inside WSL: install Arc Llama on Windows itself.";
  const withHint = await run({ phase: "idle", gpu: null, starter: null, discovery: { status: "hardware" }, wsl_hint: hint });
  const withoutHint = await run({ phase: "idle", gpu: null, starter: null, discovery: { status: "hardware" }, wsl_hint: null });
  console.log(JSON.stringify({ withHint, withoutHint }));
})();
"""
    proc = subprocess.run(
        ["node", "-e", script, str(onboarding_js)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["withHint"] == "Running inside WSL: install Arc Llama on Windows itself."
    assert "arc-llama doctor" in out["withoutHint"]
    assert "WSL" not in out["withoutHint"]
