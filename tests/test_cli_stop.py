from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config


class _Resp:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status_code = status
        self._body = body
        self.text = str(body)

    def json(self) -> dict[str, Any]:
        return self._body


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.server.port = 11439
    cfg.server.admin_token = "secret-token"
    cfg.save(path)
    return path


def _capture(monkeypatch, response: _Resp | Exception) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    class FakeClient:
        def __init__(self, *, timeout=None, trust_env=None):
            assert trust_env is False
            self._timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def post(self, url, **kwargs):
            calls.append({"url": url, "timeout": self._timeout, **kwargs})
            if isinstance(response, Exception):
                raise response
            return response

    monkeypatch.setattr(httpx, "Client", FakeClient)
    return calls


def test_stop_all_unloads_every_model(monkeypatch, config_file):
    calls = _capture(monkeypatch, _Resp(200, {"stopped": 1}))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 0, result.output
    assert calls[0]["url"].endswith(":11439/admin/stop-all")
    assert calls[0]["headers"] == {"Authorization": "Bearer secret-token"}
    assert calls[0]["params"] is None
    assert "Stopped 1 model" in result.output
    assert "secret-token" not in result.output


def test_stop_one_model_with_force(monkeypatch, config_file):
    calls = _capture(monkeypatch, _Resp(200, {"name": "ornith", "was_running": True}))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop", "ornith", "--force"])
    assert result.exit_code == 0, result.output
    assert calls[0]["url"].endswith("/admin/stop/ornith")
    assert calls[0]["params"] == {"force": "true"}
    assert "Stopped ornith" in result.output


def test_stop_with_no_server_running_is_not_an_error(monkeypatch, config_file):
    _capture(monkeypatch, httpx.ConnectError("refused"))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 0, result.output
    assert "Nothing to stop" in " ".join(result.output.split())


def test_stop_outlasts_the_server_stop_grace(monkeypatch, config_file):
    # Dec 12: a 60 s client timeout gave up while the server was still stopping.
    monkeypatch.setenv("ARC_LLAMA_STOP_GRACE", "60")
    calls = _capture(monkeypatch, _Resp(200, {"stopped": 1}))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 0, result.output
    timeout = calls[0]["timeout"]
    assert timeout.read > 120 and timeout.connect <= 5


def test_slow_stop_is_not_reported_as_no_server(monkeypatch, config_file):
    _capture(monkeypatch, httpx.ReadTimeout("slow"))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    out = " ".join(result.output.split())
    assert result.exit_code == 1
    assert "still stopping" in out
    assert "Nothing to stop" not in out


def test_stop_busy_model_points_at_force(monkeypatch, config_file):
    body = {"error": {"category": "model_busy", "message": "ornith is answering a request"}}
    _capture(monkeypatch, _Resp(409, body))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 1
    assert "ornith is answering a request" in result.output
    assert "--force" in result.output


def test_stop_reports_rejected_token(monkeypatch, config_file):
    _capture(monkeypatch, _Resp(401, {"detail": "bad token"}))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 1
    assert "admin token" in result.output
    assert "secret-token" not in result.output


def test_stop_honors_arc_llama_port(monkeypatch, config_file):
    monkeypatch.setenv("ARC_LLAMA_PORT", "11500")
    calls = _capture(monkeypatch, _Resp(200, {"stopped": 0}))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 0, result.output
    assert calls[0]["url"] == "http://127.0.0.1:11500/admin/stop-all"


def test_stop_server_option_beats_env(monkeypatch, config_file):
    monkeypatch.setenv("ARC_LLAMA_PORT", "11500")
    calls = _capture(monkeypatch, _Resp(200, {"name": "ornith", "was_running": True}))
    result = CliRunner().invoke(
        cli,
        ["--config", str(config_file), "stop", "ornith", "--server", "http://127.0.0.1:9000/"],
    )
    assert result.exit_code == 0, result.output
    assert calls[0]["url"] == "http://127.0.0.1:9000/admin/stop/ornith"


def test_stop_rejects_a_bad_port_variable(monkeypatch, config_file):
    monkeypatch.setenv("ARC_LLAMA_PORT", "eleven")
    _capture(monkeypatch, AssertionError("must not call the server"))
    result = CliRunner().invoke(cli, ["--config", str(config_file), "stop"])
    assert result.exit_code == 2
    assert "ARC_LLAMA_PORT must be a port number" in result.output


def test_list_shows_loaded_model_on_env_port(monkeypatch, tmp_path):
    from arc_llama.config import ModelConfig

    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.server.host = "0.0.0.0"
    cfg.server.admin_token = "secret-token"
    cfg.models = [
        ModelConfig(name="ornith", path=str(tmp_path / "m.gguf"), port=11500, gpu_pci_slot="0000:03:00.0")
    ]
    cfg.save(path)
    monkeypatch.setenv("ARC_LLAMA_PORT", "11500")
    seen: list[str] = []

    class FakeClient:
        def __init__(self, *, timeout=None, trust_env=None):
            assert trust_env is False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def get(self, url, **kwargs):
            seen.append(url)
            return httpx.Response(
                200,
                json={"models": [{"name": "ornith", "loaded": True}]},
                request=httpx.Request("GET", url),
            )

    monkeypatch.setattr(httpx, "Client", FakeClient)
    result = CliRunner().invoke(cli, ["--config", str(path), "list"])
    assert result.exit_code == 0, result.output
    assert seen == ["http://127.0.0.1:11500/admin/status"]
    assert "loaded" in result.output
