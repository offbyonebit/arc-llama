"""Tests for SV21: local models and aliases take precedence over upstreams."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig, UpstreamConfig
from arc_llama.server import create_app
from arc_llama.upstream import UpstreamManager, UpstreamModel


class _FakeClient:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeResp:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.closed = False

    async def aread(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    async def aclose(self) -> None:
        self.closed = True


class _FakeSrv:
    def __init__(self, port: int) -> None:
        self.plan = type("Plan", (), {"backend_url": f"http://127.0.0.1:{port}", "auth_token": None})()
        self.is_running = True
        self.ready = True
        self.suspect_reason = None
        self.first_load_after_runtime_change = False


class _LocalRouter:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._servers = {m.name: _FakeSrv(m.port) for m in cfg.models}
        self.inflight = 0
        self.last_activity = 0.0
        self.loaded: list[str] = []
        self.stopped: list[str] = []

    def all_models(self) -> list[ModelConfig]:
        return list(self.cfg.models)

    def acquire_model(self, name: str) -> str:
        return name

    def release_model(self, name: str) -> None:
        pass

    async def ensure_active(self, name: str, *, acquire: bool = False):
        model = self.cfg.find_model(name)
        if model is None:
            raise KeyError(name)
        self.loaded.append(model.name)
        return model, self._servers[model.name]

    async def stop_one(self, name: str, *, force: bool = False) -> bool:
        self.stopped.append(name)
        return True

    async def stop_all(self, *, force: bool = False) -> list[str]:
        return []

    async def rebuild_model(self, name: str) -> tuple[bool, bool]:
        return True, False

    def status(self) -> dict[str, Any]:
        return {"models": [], "gpus": []}

    async def shutdown(self) -> None:
        pass


def _make_cfg(tmp_path: Path) -> Config:
    gguf = tmp_path / "qwen.gguf"
    gguf.write_bytes(b"GGUF")
    return Config(
        server=ServerConfig(host="127.0.0.1", port=11437),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[
            ModelConfig(
                name="qwen",
                path=str(gguf),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                aliases=["qwen-alias"],
            )
        ],
        upstreams=[UpstreamConfig(name="box2", url="http://127.0.0.1:19999")],
    )


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import arc_llama.server as server_mod

    cfg = _make_cfg(tmp_path)
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False
    router_holder: dict[str, _LocalRouter] = {}
    proxied: list[tuple[str, str, dict[str, Any]]] = []
    local_calls: list[dict[str, Any]] = []

    def make_router(c: Config, **_kw: Any) -> _LocalRouter:
        rt = _LocalRouter(c)
        router_holder["rt"] = rt
        return rt

    async def fake_models(self: UpstreamManager) -> list[UpstreamModel]:
        self._cache["box2"] = [
            UpstreamModel("qwen", "box2", "http://127.0.0.1:19999"),
            UpstreamModel("qwen-alias", "box2", "http://127.0.0.1:19999"),
            UpstreamModel("other", "box2", "http://127.0.0.1:19999"),
            UpstreamModel("llama3.1", "box2", "http://127.0.0.1:19999"),
        ]
        return list(self._cache["box2"])

    async def fake_refresh(self: UpstreamManager) -> None:
        await fake_models(self)

    async def fake_proxy(
        self: UpstreamManager,
        upstream: UpstreamModel,
        path: str,
        body: bytes,
        headers: dict[str, str],
        streaming_ok: bool = True,
    ):
        proxied.append((upstream.upstream_name, upstream.id, json.loads(body)))
        return _FakeClient(), _FakeResp({"choices": [{"message": {"content": "from-upstream"}}]})

    class _LocalClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url: str, content: bytes, headers: dict[str, str]):
            local_calls.append(json.loads(content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "from-local"}}]})

    monkeypatch.setattr(server_mod, "Router", make_router)
    monkeypatch.setattr(UpstreamManager, "models", fake_models)
    monkeypatch.setattr(UpstreamManager, "refresh", fake_refresh)
    monkeypatch.setattr(UpstreamManager, "proxy", fake_proxy)
    monkeypatch.setattr("arc_llama.http_client.async_http_client", lambda **_kw: _LocalClient())
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    return app, router_holder, proxied, local_calls


def test_models_list_disambiguates_clashes_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app, _rt, _proxied, _local = _setup(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.get("/v1/models")
        assert resp.status_code == 200
        ids = [item["id"] for item in resp.json()["data"]]
    assert "qwen" in ids
    assert "qwen-alias" in ids
    assert "qwen@box2" in ids
    assert "qwen-alias@box2" in ids
    assert "other" in ids
    assert "other@box2" not in ids


def test_local_model_and_alias_win_and_suffixed_proxies_plain_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _rt, proxied, local_calls = _setup(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        r_local = c.post(
            "/v1/chat/completions",
            json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_local.status_code == 200
        assert r_local.json()["choices"][0]["message"]["content"] == "from-local"

        r_alias = c.post(
            "/v1/chat/completions",
            json={"model": "qwen-alias", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_alias.status_code == 200
        assert r_alias.json()["choices"][0]["message"]["content"] == "from-local"

        r_up = c.post(
            "/v1/chat/completions",
            json={"model": "qwen@box2", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_up.status_code == 200
        assert r_up.json()["choices"][0]["message"]["content"] == "from-upstream"

        r_up_alias = c.post(
            "/v1/chat/completions",
            json={"model": "qwen-alias@box2", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_up_alias.status_code == 200
        assert r_up_alias.json()["choices"][0]["message"]["content"] == "from-upstream"

    assert len(local_calls) == 2
    assert proxied == [
        ("box2", "qwen", {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}),
        (
            "box2",
            "qwen-alias",
            {"model": "qwen-alias", "messages": [{"role": "user", "content": "hi"}]},
        ),
    ]


def test_local_substring_does_not_hijack_upstream_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, rt_holder, proxied, local_calls = _setup(tmp_path, monkeypatch)
    gguf2 = tmp_path / "llama3.1-8b.gguf"
    gguf2.write_bytes(b"GGUF")
    local_sub = ModelConfig(
        name="llama3.1-8b",
        path=str(gguf2),
        port=18081,
        gpu_pci_slot="0000:03:00.0",
    )
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        rt_holder["rt"].cfg.models.append(local_sub)
        rt_holder["rt"]._servers["llama3.1-8b"] = _FakeSrv(18081)
        r = c.post(
            "/v1/chat/completions",
            json={"model": "llama3.1", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "from-upstream"
        assert c.post("/admin/stop/llama3.1").status_code == 400
        assert c.post("/admin/models/llama3.1/edit", json={"idle_unload_minutes": 10}).status_code == 400
    assert local_calls == []
    assert proxied == [
        ("box2", "llama3.1", {"model": "llama3.1", "messages": [{"role": "user", "content": "hi"}]})
    ]


def test_admin_endpoints_operate_on_local_and_reject_upstream_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, rt_holder, _proxied, _local = _setup(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        c.get("/v1/models")  # warm upstream cache
        assert c.post("/admin/load/qwen").status_code == 200
        assert c.post("/admin/stop/qwen").status_code == 200
        assert c.post("/admin/models/qwen/edit", json={"idle_unload_minutes": 10}).status_code == 200
        assert rt_holder["rt"].loaded == ["qwen"]
        assert rt_holder["rt"].stopped == ["qwen"]

        assert c.post("/admin/load/qwen@box2").status_code == 400
        assert c.post("/admin/stop/qwen@box2").status_code == 400
        assert (
            c.post("/admin/models/qwen@box2/edit", json={"idle_unload_minutes": 10}).status_code == 400
        )


def test_find_model_unnamed_trailing_at_and_at_in_model_id() -> None:
    unnamed = UpstreamConfig(url="http://127.0.0.1:19991")
    named = UpstreamConfig(name="box2", url="http://127.0.0.1:19992")
    mgr = UpstreamManager([unnamed, named])
    mgr._cache[unnamed.label] = [UpstreamModel("qwen", "", unnamed.url)]
    mgr._cache[named.label] = [UpstreamModel("foo@bar", "box2", named.url)]

    assert mgr.find_model("qwen@") is None
    matched_unnamed = mgr.find_model(f"qwen@{unnamed.url}")
    assert matched_unnamed is not None and matched_unnamed.upstream_url == unnamed.url
    matched_at = mgr.find_model("foo@bar")
    assert matched_at is not None and matched_at.id == "foo@bar"
    matched_at_suffixed = mgr.find_model("foo@bar@box2")
    assert matched_at_suffixed is not None and matched_at_suffixed.id == "foo@bar"


def test_tags_duplicate_upstreams_and_agent_vision_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    cfg = _make_cfg(tmp_path)
    cfg.upstreams.append(UpstreamConfig(name="box3", url="http://127.0.0.1:19998"))
    cfg.paths.state_dir = str(tmp_path)
    cfg.tune.auto = False

    def make_router(c: Config, **_kw: Any) -> _LocalRouter:
        return _LocalRouter(c)

    async def fake_models(self: UpstreamManager) -> list[UpstreamModel]:
        return [
            UpstreamModel(
                "qwen", "box2", "http://127.0.0.1:19999", metadata={"capabilities": ["vision"]}
            ),
            UpstreamModel("other", "box2", "http://127.0.0.1:19999"),
            UpstreamModel("other", "box3", "http://127.0.0.1:19998"),
        ]

    monkeypatch.setattr(server_mod, "Router", make_router)
    monkeypatch.setattr(UpstreamManager, "models", fake_models)
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        tag_names = [m["name"] for m in c.get("/api/tags").json()["models"]]
        vision_models = c.get("/v1/agent/info").json()["vision_models"]

    assert "qwen" in tag_names
    assert "qwen@box2" in tag_names
    assert "other" in tag_names
    assert "other@box3" in tag_names
    assert "qwen@box2" in vision_models
    assert "qwen" not in vision_models

