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

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(httpx, "post", fake_post)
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
