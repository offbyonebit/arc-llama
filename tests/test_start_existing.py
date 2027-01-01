from __future__ import annotations

import webbrowser
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from arc_llama.browser_launch import probe_local_port
from arc_llama.cli import cli


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (lambda _req: (_ for _ in ()).throw(httpx.ConnectError("refused")), "free"),
        (lambda _req: httpx.Response(200, json={"status": "ok", "loaded_model_count": 0}), "arc_llama"),
        (lambda _req: httpx.Response(503, json={"status": "starting"}), "arc_llama"),
        (lambda _req: httpx.Response(503, json={"status": "error"}), "other"),
        (lambda _req: httpx.Response(200, json={"status": "ok"}), "other"),  # plain llama.cpp
        (lambda _req: httpx.Response(200, json=[]), "other"),
        (lambda _req: (_ for _ in ()).throw(httpx.ConnectTimeout("connect timeout")), "free"),
        (lambda _req: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")), "other"),
        (lambda _req: httpx.Response(404, text="not found"), "other"),
        (lambda _req: httpx.Response(200, text="not json"), "other"),
    ],
)
def test_probe_local_port_classifies_responses(monkeypatch: pytest.MonkeyPatch, handler, expected: str) -> None:
    class FakeClient:
        def __init__(self, *, timeout: float = 1.5, trust_env: bool = True):
            assert trust_env is False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get(self, url: str):
            assert url == "http://127.0.0.1:11437/health"
            req = httpx.Request("GET", url)
            return handler(req)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    assert probe_local_port(11437) == expected


def test_start_when_already_running_opens_browser_without_touching_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    opened: list[str] = []
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "arc_llama")
    monkeypatch.setattr(webbrowser, "open", lambda url, new=2: opened.append(url) or True)
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda **_: pytest.fail("must not detect GPUs"))

    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "start", "--port", "11437"])
    assert result.exit_code == 0, result.output
    assert "already running" in result.output.lower()
    assert opened == ["http://127.0.0.1:11437/"]
    assert not cfg_path.exists()

    opened.clear()
    result_no_open = CliRunner().invoke(
        cli, ["--config", str(cfg_path), "start", "--port", "11437", "--no-open"]
    )
    assert result_no_open.exit_code == 0, result_no_open.output
    assert opened == []
    assert not cfg_path.exists()


def test_start_when_other_program_holds_port_suggests_next_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda _port: "other")
    monkeypatch.setattr("arc_llama.cli.detect_gpus", lambda **_: pytest.fail("must not detect GPUs"))

    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "start", "--port", "11437"])
    assert result.exit_code != 0
    assert "--port 11438" in result.output
    assert not cfg_path.exists()


def test_start_leaves_existing_tokenless_config_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "config.toml"
    original = '[server]\nport = 11455\n'
    cfg_path.write_text(original, encoding="utf-8")
    monkeypatch.setattr("arc_llama.browser_launch.probe_local_port", lambda port: "arc_llama" if port == 11455 else "free")
    monkeypatch.setattr(webbrowser, "open", lambda _url, new=2: True)

    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "start"])
    assert result.exit_code == 0, result.output
    assert "http://127.0.0.1:11455/" in result.output
    assert cfg_path.read_text(encoding="utf-8") == original


def test_probe_local_port_reports_closed_socket_free() -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert probe_local_port(port) == "free"
