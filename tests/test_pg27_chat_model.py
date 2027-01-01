"""Tests for persisting the chat model field across store and HTTP endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import ConfigRouter as FakeRouter

import arc_llama.server as server_mod
from arc_llama.chat_store import Chat, ChatStore
from arc_llama.config import Config
from arc_llama.server import create_app


class _FakeUpstreamManager:
    def __init__(self, upstreams=None):
        pass

    async def models(self):
        return []

    def find_model(self, model_id):
        return None

    async def proxy(self, upstream, path, body, headers, streaming_ok=True):
        raise RuntimeError("should not be called")

    def upstreams_status(self):
        return []


def _make_app(tmp_path: Path):
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    return create_app(cfg)


def test_chat_store_persists_model_and_handles_legacy(tmp_path: Path):
    store = ChatStore(tmp_path / "chats")
    chat = store.create("m-1", "Model chat", model="qwen-32b")
    assert chat.model == "qwen-32b"
    assert chat.to_dict()["model"] == "qwen-32b"
    assert chat.summary()["model"] == "qwen-32b"

    reloaded = store.get("m-1")
    assert reloaded is not None
    assert reloaded.model == "qwen-32b"
    assert store.list_summaries()[0]["model"] == "qwen-32b"

    reloaded.model = "gemma-27b"
    store.save(reloaded)
    assert store.get("m-1").model == "gemma-27b"  # type: ignore[union-attr]

    # Legacy file without model defaults to "".
    legacy = tmp_path / "chats" / "legacy.json"
    legacy.write_text(
        json.dumps({"id": "legacy", "title": "Old", "messages": []}),
        encoding="utf-8",
    )
    loaded_legacy = store.get("legacy")
    assert loaded_legacy is not None
    assert loaded_legacy.model == ""

    with pytest.raises(ValueError, match="model must be a string"):
        Chat.from_dict({"id": "bad", "title": "Bad", "messages": [], "model": 123})

    null_model = Chat.from_dict({"id": "null-m", "title": "Null", "messages": [], "model": None})
    assert null_model.model == ""

    matches = store.search("Model chat")
    assert len(matches) == 1
    assert matches[0][0].model == "gemma-27b"
    assert matches[0][0].summary()["model"] == "gemma-27b"


def test_server_chat_endpoints_persist_and_validate_model(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _FakeUpstreamManager)
    app = _make_app(tmp_path)

    with TestClient(app) as client:
        created = client.post(
            "/v1/chats", json={"id": "c-model", "title": "Hello", "model": "qwen"}
        )
        assert created.status_code == 200
        assert created.json()["model"] == "qwen"

        listed = client.get("/v1/chats").json()["data"]
        assert listed[0]["model"] == "qwen"

        fetched = client.get("/v1/chats/c-model").json()
        assert fetched["model"] == "qwen"

        patched = client.patch("/v1/chats/c-model", json={"model": "gemma"})
        assert patched.status_code == 200
        assert patched.json()["model"] == "gemma"

        # model: None preserves existing model on PATCH and PUT.
        assert client.patch("/v1/chats/c-model", json={"model": None}).json()["model"] == "gemma"
        assert (
            client.put("/v1/chats/c-model", json={"title": "Hello", "model": None}).json()["model"]
            == "gemma"
        )

        updated = client.put(
            "/v1/chats/c-model",
            json={"title": "Hello", "model": "mistral", "messages": []},
        )
        assert updated.status_code == 200
        assert updated.json()["model"] == "mistral"
        assert client.get("/v1/chats").json()["data"][0]["model"] == "mistral"

        # Explicit empty string clears the stored model.
        cleared = client.patch("/v1/chats/c-model", json={"model": ""})
        assert cleared.status_code == 200
        assert cleared.json()["model"] == ""

        # Non-string model values are rejected with HTTP 400.
        assert client.post("/v1/chats", json={"id": "bad", "model": 42}).status_code == 400
        assert client.put("/v1/chats/c-model", json={"model": ["x"]}).status_code == 400
        assert client.patch("/v1/chats/c-model", json={"model": True}).status_code == 400
