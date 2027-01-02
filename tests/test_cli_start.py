from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
from click.testing import CliRunner

from arc_llama.browser_launch import wait_and_open
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, load_config


@pytest.mark.parametrize(
    "existing,open_browser", [(False, True), (True, True), (False, False)]
)
def test_start_opens_local_ui_without_requiring_model_or_runtime(
    tmp_path, monkeypatch, existing, open_browser
):
    cfg = Config()
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.server.host = "0.0.0.0"
    cfg.gpus = [GPUConfig("gpu", 0, "battlemage", vram_mb=12288)]
    if existing:
        cfg.models = [ModelConfig("mine", "/synthetic/model.gguf", 1, "gpu")]
    path = tmp_path / "config.toml"
    cfg.save(path)
    app = SimpleNamespace(state=SimpleNamespace(router=None))
    browser = Mock()
    run = Mock()
    monkeypatch.setattr("arc_llama.server.create_app", lambda *a, **kw: app)
    monkeypatch.setattr("arc_llama.browser_launch.serve_in_browser", browser)
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "free")
    monkeypatch.setattr("uvicorn.run", run)
    with patch("signal.signal"), patch("atexit.register"):
        args = ["--config", str(path), "start", "--port", "11438"]
        if not open_browser:
            args += ["--no-open"]
        result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    if open_browser:
        browser.assert_called_once_with(
            app, host="127.0.0.1", port=11438, path="/chat" if existing else "/"
        )
        run.assert_not_called()
    else:
        browser.assert_not_called()
        run.assert_called_once()
    # Binding changes apply to this launch; user's saved LAN configuration stays.
    saved = load_config(path)
    assert saved.server.host == "0.0.0.0" and len(saved.models) == int(existing)


@pytest.mark.parametrize("detection", [[], OSError("synthetic probe failure")])
def test_missing_hardware_still_opens_diagnostics_ui(tmp_path, monkeypatch, detection):
    cfg = Config()
    cfg.paths.models_dir = str(tmp_path / "models")
    path = tmp_path / "cfg.toml"
    monkeypatch.setattr("arc_llama.cli.load_config", lambda p: cfg)
    probe = Mock(
        side_effect=detection if isinstance(detection, Exception) else None,
        return_value=detection,
    )
    monkeypatch.setattr("arc_llama.cli.detect_gpus", probe)
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "free")
    with patch("arc_llama.cli.serve.callback") as serve:
        result = CliRunner().invoke(cli, ["--config", str(path), "start"])
    assert result.exit_code == 0, result.output
    assert path.exists() and not cfg.gpus
    serve.assert_called_once()


def test_browser_waits_for_own_listening_server(monkeypatch):
    opener = Mock(return_value=True)
    monkeypatch.setattr("arc_llama.browser_launch.webbrowser.open", opener)
    server = SimpleNamespace(started=False, should_exit=False)
    stopped = threading.Event()
    wait_and_open(server, "http://127.0.0.1:11437/", stopped, timeout=0)
    opener.assert_not_called()
    server.started = True
    wait_and_open(server, "http://127.0.0.1:11437/", stopped)
    opener.assert_called_once()
    opener.reset_mock()
    stopped.set()
    wait_and_open(server, "http://127.0.0.1:11437/", stopped)
    opener.assert_not_called()


def test_failed_server_start_does_not_open_another_service(monkeypatch):
    opener = Mock()
    monkeypatch.setattr("arc_llama.browser_launch.webbrowser.open", opener)
    wait_and_open(
        SimpleNamespace(started=False, should_exit=True),
        "http://127.0.0.1:11437/",
        threading.Event(),
    )
    opener.assert_not_called()


def test_start_scan_save_keeps_saved_lan_host_and_port(tmp_path, monkeypatch):
    """`start` binds 127.0.0.1 for this run only; a scan save must not persist it."""
    cfg = Config()
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.server.host = "0.0.0.0"
    cfg.gpus = [GPUConfig("gpu", 0, "battlemage", vram_mb=12288)]
    path = tmp_path / "config.toml"
    cfg.save(path)

    def fake_scan(c, paths):
        model = ModelConfig("new", str(tmp_path / "models/new.gguf"), 1, "gpu")
        c.models.append(model)
        return [model]

    monkeypatch.setattr("arc_llama.cli._do_scan", fake_scan)
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "free")
    monkeypatch.setattr(
        "arc_llama.server.create_app",
        lambda *a, **kw: SimpleNamespace(state=SimpleNamespace(router=None)),
    )
    monkeypatch.setattr("arc_llama.browser_launch.serve_in_browser", Mock())
    with patch("signal.signal"), patch("atexit.register"):
        result = CliRunner().invoke(cli, ["--config", str(path), "start", "--port", "11438"])

    assert result.exit_code == 0, result.output
    saved = load_config(path)
    assert (saved.server.host, saved.server.port) == ("0.0.0.0", cfg.server.port)
    assert [m.name for m in saved.models] == ["new"]


def _serve_output(tmp_path, monkeypatch, args, *, models=False, write_config=True):
    cfg = Config()
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.gpus = [GPUConfig("gpu", 0, "battlemage", vram_mb=24576, name="Arc Pro B60")]
    if models:
        cfg.models = [ModelConfig("mine", "/synthetic/model.gguf", 1, "gpu")]
    path = tmp_path / "config.toml"
    if write_config:
        cfg.save(path)
    else:
        monkeypatch.setattr("arc_llama.cli.load_config", lambda p: cfg)
    monkeypatch.delenv("ARC_LLAMA_ADMIN_TOKEN", raising=False)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda **kw: [])
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "free")
    monkeypatch.setattr(
        "arc_llama.server.create_app", lambda *a, **kw: SimpleNamespace(state=SimpleNamespace(router=None))
    )
    monkeypatch.setattr("arc_llama.browser_launch.serve_in_browser", Mock())
    monkeypatch.setattr("uvicorn.run", Mock())
    with patch("signal.signal"), patch("atexit.register"):
        result = CliRunner().invoke(cli, ["--config", str(path), *args], terminal_width=200)
    assert result.exit_code == 0, result.output
    return result.output


def test_guided_start_without_models_points_to_the_browser_not_the_cli(tmp_path, monkeypatch):
    out = _serve_output(tmp_path, monkeypatch, ["start", "--no-open"])
    assert "Download and start" in out
    assert "Using Arc Pro B60 · 24.0 GiB" in out
    # Contradicting the browser's one-click setup confused first-run users.
    for noise in ("arc-llama add", "AOT", "JIT", "Admin token", "Auto-tune", "no eligible models"):
        assert noise not in out, out


def test_plain_serve_without_models_mentions_guided_setup(tmp_path, monkeypatch):
    out = _serve_output(tmp_path, monkeypatch, ["serve"])
    assert "arc-llama start" in out and "arc-llama add" in out
    assert "Admin token: saved in" in out


def test_serve_without_a_config_file_says_the_token_is_temporary(tmp_path, monkeypatch):
    out = _serve_output(tmp_path, monkeypatch, ["serve"], write_config=False)
    assert "temporary for this run" in out
    assert "saved in" not in out


def test_plain_serve_on_an_empty_home_detects_and_saves_the_gpu(tmp_path, monkeypatch):
    from arc_llama.arch import Arch
    from arc_llama.detect import DetectedGPU

    path = tmp_path / "config.toml"
    detected = DetectedGPU(
        pci_slot="0000:03:00.0", device_id=0xE211, arch=Arch.BATTLEMAGE,
        name="Intel Arc Pro B60", driver="xe", vram_mb=24576,
        drm_card="card1", drm_render="renderD129", sysfs_path="/fake",
    )
    probe = Mock(return_value=[detected])
    monkeypatch.setattr("arc_llama.cli.detect_gpus", probe)
    monkeypatch.setattr("arc_llama.cli._do_scan", lambda cfg, paths: [])
    monkeypatch.setattr(
        "arc_llama.server.create_app", lambda *a, **kw: SimpleNamespace(state=SimpleNamespace(router=None))
    )
    monkeypatch.setattr("uvicorn.run", Mock())
    with patch("signal.signal"), patch("atexit.register"):
        result = CliRunner().invoke(cli, ["--config", str(path), "serve", "--port", "11438"])
    assert result.exit_code == 0, result.output
    assert probe.call_args_list[0] == call()  # The banner's later probe is enrich=False.
    saved = load_config(path)
    assert [g.pci_slot for g in saved.gpus] == ["0000:03:00.0"] and saved.gpus[0].enabled
    assert saved.server.port != 11438  # The run-only override is not saved.
    # A configured GPU is never re-detected.
    CliRunner().invoke(cli, ["--config", str(path), "serve"])
    assert probe.call_args_list.count(call()) == 1
