"""Websites open in a browser on this machine can't use the model behind its owner's back."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config, PathsConfig, ServerConfig
from arc_llama.server import _strip_response_headers, create_app
from arc_llama.server_caps import _parse_help

HOME = "127.0.0.1:11437"
CALLS = ["/v1/chat/completions", "/v1/messages", "/v1/embeddings", "/api/chat", "/api/generate", "/api/embed"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("ARC_LLAMA_CORS_ORIGINS", raising=False)
    app = create_app(
        Config(server=ServerConfig(admin_token="secret"), paths=PathsConfig(state_dir=tmp_path))
    )
    with TestClient(app, client=("127.0.0.1", 5000), base_url=f"http://{HOME}") as client:
        yield client


def ask(client, path="/v1/chat/completions", **headers):
    """What any page can send without the browser asking first: a text/plain post."""
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    response = client.post(path, content='{"model":"none"}', headers={"content-type": "text/plain", **headers})
    return response.status_code == 403 and response.json()["error"]["code"] == "website_not_allowed"


@pytest.mark.parametrize("path", CALLS)
@pytest.mark.parametrize("origin", [
    "https://evil.example", "http://evil.example:11437", "http://127.0.0.1.evil.example", "null",
    "http://localhost@evil.example", "https://localhost.evil.example", "https://evil-localhost", "http://",
    "HTTPS://EVIL.EXAMPLE", "https://[broken", "://", "evil.example",
])
def test_a_website_is_refused(client, path, origin):
    assert ask(client, path, origin=origin)
    assert ask(client, path, origin=origin, sec_fetch_site="cross-site")


@pytest.mark.parametrize("headers", [
    {},  # curl, SDKs, editors, Open WebUI's server, Ollama apps
    {"host": "host.docker.internal:11437"},
    {"origin": f"http://{HOME}"},
    {"origin": "http://192.168.1.20:11437", "host": "192.168.1.20:11437"},
    {"origin": "https://ai.example", "host": "ai.example"},  # behind a proxy
    {"origin": "https://ai.example", "sec_fetch_site": "same-origin"},  # one that rewrites Host
    {"origin": "http://192.168.1.20:3000", "host": "192.168.1.20:11437"},  # Open WebUI on the same PC
    {"origin": "http://ai.lan:8080", "host": "ai.lan"},  # a proxy that drops the port
    {"origin": "http://tauri.localhost"},
    {"origin": "http://0.0.0.0:8080"},
    {"origin": "http://localhost:3000"},
    {"origin": "http://localhost:5173"},
    {"origin": "http://[::1]:8080"},
    {"origin": "chrome-extension://abcdefgh", "sec_fetch_site": "cross-site"},
    {"origin": "moz-extension://0a1b2c"},
    {"origin": "vscode-webview://0a1b2c"},
    {"origin": "app://obsidian.md"},
    {"origin": "file://"},
])
@pytest.mark.parametrize("path", CALLS)
def test_apps_and_our_own_page_still_work(client, path, headers):
    assert not ask(client, path, **headers)


def test_the_allowed_list_still_decides(client, monkeypatch):
    monkeypatch.setenv("ARC_LLAMA_CORS_ORIGINS", "https://chat.example")
    assert not ask(client, origin="https://chat.example")
    assert ask(client, origin="https://evil.example")
    monkeypatch.setenv("ARC_LLAMA_CORS_ORIGINS", "*")
    assert not ask(client, origin="https://evil.example")


def test_the_engine_does_not_decide_who_reads_answers():
    headers = {"Access-Control-Allow-Origin": "*", "access-control-allow-credentials": "true", "x-kept": "1"}
    assert _strip_response_headers(headers) == {"x-kept": "1"}


def test_parse_help_detects_cors_origins():
    assert _parse_help("--cors-origins ORIGINS   comma-separated list").supports_cors_origins
    assert not _parse_help("--host HOST").supports_cors_origins
