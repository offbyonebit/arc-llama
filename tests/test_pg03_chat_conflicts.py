"""Tests for optimistic chat versioning and 409 conflict responses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from helpers import ConfigRouter as FakeRouter

import arc_llama.server as server_mod
from arc_llama.chat_store import Chat, ChatMessage, ChatStore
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


def test_chat_store_versioning_legacy_and_rollback(tmp_path: Path, monkeypatch):
    store = ChatStore(tmp_path / "chats")
    chat = store.create("v-chat", "Version test")
    assert chat.version == 1
    assert chat.to_dict()["version"] == 1
    assert chat.summary()["version"] == 1

    chat.messages.append(ChatMessage(role="user", content="one"))
    store.save(chat)
    assert chat.version == 2
    assert store.get("v-chat").version == 2  # type: ignore[union-attr]

    chat.title = "Renamed"
    store.save(chat)
    assert chat.version == 3
    assert store.list_summaries()[0]["version"] == 3

    # Failed write restores in-memory version and updated_at.
    prev_updated_at = chat.updated_at

    def _boom(_path, _chat):
        raise OSError("disk full")

    monkeypatch.setattr(store, "_write", _boom)
    with pytest.raises(OSError, match="disk full"):
        store.save(chat)
    assert chat.version == 3
    assert chat.updated_at == prev_updated_at

    # Path validation failure also rolls back in-memory version and updated_at.
    bad_chat = Chat(id="..", title="Invalid", version=3, updated_at=prev_updated_at)
    with pytest.raises(ValueError, match="reserved"):
        store.save(bad_chat)
    assert bad_chat.version == 3
    assert bad_chat.updated_at == prev_updated_at

    # Legacy file without version defaults to 1 and bumps to 2 on save.
    legacy_path = tmp_path / "chats" / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "id": "legacy",
                "title": "Old format",
                "created_at": 1.0,
                "updated_at": 2.0,
                "messages": [{"role": "user", "content": "hi"}],
            }
        ),
        encoding="utf-8",
    )
    loaded = store.get("legacy")
    assert loaded is not None
    assert loaded.version == 1
    monkeypatch.undo()
    store.save(loaded)
    assert loaded.version == 2
    assert store.get("legacy").version == 2  # type: ignore[union-attr]


@pytest.mark.parametrize("bad_version", [0, -1, True, False, "1", 1.5, None])
def test_chat_from_dict_rejects_invalid_version(bad_version):
    with pytest.raises(ValueError, match="version"):
        Chat.from_dict({"id": "bad", "title": "Bad", "messages": [], "version": bad_version})


def test_import_chats_overwrite_advances_version_monotonically(tmp_path: Path):
    store = ChatStore(tmp_path / "chats")
    chat = store.create("imp-1", "Original")
    store.save(chat)
    store.save(chat)
    assert chat.version == 3

    res = store.import_chats(
        [{"id": "imp-1", "title": "Imported v1", "messages": [], "version": 1}],
        overwrite=True,
    )
    assert res["imported"] == 1
    reloaded = store.get("imp-1")
    assert reloaded is not None
    assert reloaded.title == "Imported v1"
    assert reloaded.version == 4


def test_put_and_patch_expected_version_conflicts_and_compatibility(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _FakeUpstreamManager)
    app = _make_app(tmp_path)

    with TestClient(app) as client:
        created = client.post("/v1/chats", json={"id": "c1", "title": "Start"}).json()
        assert created["version"] == 1

        # Matching PATCH -> v2.
        r2 = client.patch(
            "/v1/chats/c1",
            json={"expected_version": 1, "messages": [{"role": "user", "content": "one"}]},
        )
        assert r2.status_code == 200
        assert r2.json()["version"] == 2

        # Rename without expected_version -> v3.
        r3 = client.patch("/v1/chats/c1", json={"title": "Renamed"})
        assert r3.status_code == 200
        assert r3.json()["version"] == 3

        # Matching PATCH using updated version from rename -> v4.
        r4 = client.patch(
            "/v1/chats/c1",
            json={"expected_version": 3, "messages": [{"role": "assistant", "content": "two"}]},
        )
        assert r4.status_code == 200
        assert r4.json()["version"] == 4

        # Matching PUT -> v5.
        r5 = client.put(
            "/v1/chats/c1",
            json={
                "expected_version": 4,
                "title": "Renamed",
                "messages": [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two"},
                ],
            },
        )
        assert r5.status_code == 200
        assert r5.json()["version"] == 5

        # Stale PATCH returns 409 with full saved chat and does not mutate store.
        stale_patch = client.patch(
            "/v1/chats/c1",
            json={"expected_version": 2, "messages": [{"role": "user", "content": "stale"}]},
        )
        assert stale_patch.status_code == 409
        body = stale_patch.json()
        assert body["code"] == "chat_conflict"
        assert "detail" in body
        assert body["chat"]["version"] == 5
        assert [m["content"] for m in body["chat"]["messages"]] == ["one", "two"]

        # Stale PUT returns 409 and does not overwrite store.
        stale_put = client.put(
            "/v1/chats/c1",
            json={"expected_version": 2, "title": "Lost", "messages": []},
        )
        assert stale_put.status_code == 409
        assert stale_put.json()["code"] == "chat_conflict"
        assert stale_put.json()["chat"]["title"] == "Renamed"
        assert len(stale_put.json()["chat"]["messages"]) == 2

        # Omitting expected_version stays backward-compatible.
        compat_put = client.put(
            "/v1/chats/c1",
            json={
                "title": "Compat",
                "messages": [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two"},
                    {"role": "user", "content": "three"},
                ],
            },
        )
        assert compat_put.status_code == 200
        assert compat_put.json()["version"] == 6
        assert compat_put.json()["title"] == "Compat"
        assert client.get("/v1/chats/c1").json()["version"] == 6


@pytest.mark.parametrize("bad_expected", [0, -1, True, False, "2", 1.5, None])
def test_invalid_expected_version_returns_400(tmp_path: Path, monkeypatch, bad_expected):
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _FakeUpstreamManager)
    app = _make_app(tmp_path)

    with TestClient(app) as client:
        client.post("/v1/chats", json={"id": "c1", "title": "Start"})
        r_put = client.put("/v1/chats/c1", json={"expected_version": bad_expected, "title": "X"})
        r_patch = client.patch(
            "/v1/chats/c1", json={"expected_version": bad_expected, "title": "X"}
        )
        assert r_put.status_code == 400
        assert r_patch.status_code == 400
        assert client.get("/v1/chats/c1").json()["version"] == 1
