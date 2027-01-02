"""Tests for SV22: optional Bearer API key for linked upstream servers."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama.cli import cli
from arc_llama.config import (
    Config,
    GPUConfig,
    ModelConfig,
    ServerConfig,
    UpstreamConfig,
    load_config,
)
from arc_llama.issue_report import redact
from arc_llama.server import create_app
from arc_llama.support_bundle import create_support_bundle, redact_config
from arc_llama.upstream import UpstreamManager, UpstreamModel

_SECRET = "arc-upstream-supersecretkey1234567890"


class _FakeSrv:
    def __init__(self, port: int) -> None:
        self.plan = type("Plan", (), {"backend_url": f"http://127.0.0.1:{port}", "auth_token": None})()
        self.is_running = True
        self.ready = True
        self.suspect_reason = None
        self.first_load_after_runtime_change = False


class _LocalRouter:
    def __init__(self, cfg: Config, **_kw: Any) -> None:
        self.cfg = cfg
        self._servers = {m.name: _FakeSrv(m.port) for m in cfg.models}
        self.inflight = 0
        self.last_activity = 0.0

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
        return model, self._servers[model.name]

    async def stop_all(self, *, force: bool = False) -> list[str]:
        return []

    def status(self) -> dict[str, Any]:
        return {"models": [], "gpus": []}

    async def shutdown(self) -> None:
        pass


def test_linked_servers_authenticate_and_hide_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.http_client as http_client_mod
    import arc_llama.server as server_mod

    gguf = tmp_path / "remote.gguf"
    gguf.write_bytes(b"GGUF")
    down_state = tmp_path / "down"
    up_state = tmp_path / "up"
    down_state.mkdir()
    up_state.mkdir()

    down_cfg = Config(
        server=ServerConfig(host="127.0.0.1", port=11438, admin_token=_SECRET),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[ModelConfig(name="remote-model", path=str(gguf), port=18080, gpu_pci_slot="0000:03:00.0")],
    )
    down_cfg.paths.state_dir = str(down_state)
    down_cfg.tune.auto = False

    monkeypatch.setattr(server_mod, "Router", _LocalRouter)
    down_app = create_app(down_cfg, config_path=down_state / "config.toml", plugins=[])

    class _DispatchTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self._asgi = httpx.ASGITransport(app=down_app, client=("192.0.2.10", 5000))
            self._backend = httpx.MockTransport(
                lambda _req: httpx.Response(
                    200, json={"choices": [{"message": {"content": "hello-with-key"}}]}
                )
            )

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "127.0.0.1" and request.url.port == 18080:
                return await self._backend.handle_async_request(request)
            return await self._asgi.handle_async_request(request)

    dispatch = _DispatchTransport()

    def _routed_client(url: str = "", **kw: Any) -> httpx.AsyncClient:
        kw.pop("httpx_module", None)
        return httpx.AsyncClient(
            transport=dispatch,
            timeout=kw.get("timeout"),
            trust_env=False,
        )

    monkeypatch.setattr(http_client_mod, "async_http_client", _routed_client)

    with TestClient(down_app, client=("192.0.2.10", 5000)) as down_client:
        # Enable key-gated remote access on downstream server.
        down_app.state.api_keys.create("upstream-link")
        assert down_client.get("/v1/models").status_code == 401

        # Without api_key on the link, upstream cannot discover or proxy downstream models.
        no_key_cfg = Config(
            server=ServerConfig(host="127.0.0.1", port=11437),
            upstreams=[UpstreamConfig(name="peer", url="http://downstream.test")],
        )
        no_key_cfg.paths.state_dir = str(up_state)
        no_key_cfg.tune.auto = False
        no_key_app = create_app(no_key_cfg, config_path=up_state / "no-key.toml", plugins=[])
        with TestClient(no_key_app, client=("127.0.0.1", 5000)) as c_nokey:
            ids = [m["id"] for m in c_nokey.get("/v1/models").json()["data"]]
            assert "remote-model" not in ids

        # With api_key configured, both listing and chatting succeed and never expose the key.
        key_cfg = Config(
            server=ServerConfig(host="127.0.0.1", port=11437),
            upstreams=[UpstreamConfig(name="peer", url="http://downstream.test", api_key=_SECRET)],
        )
        key_cfg.paths.state_dir = str(up_state)
        key_cfg.tune.auto = False
        key_app = create_app(key_cfg, config_path=up_state / "config.toml", plugins=[])
        with TestClient(key_app, client=("127.0.0.1", 5000)) as c_key:
            models_resp = c_key.get("/v1/models")
            assert models_resp.status_code == 200
            assert "remote-model" in [m["id"] for m in models_resp.json()["data"]]
            assert _SECRET not in models_resp.text

            chat_resp = c_key.post(
                "/v1/chat/completions",
                json={"model": "remote-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_resp.status_code == 200
            assert chat_resp.json()["choices"][0]["message"]["content"] == "hello-with-key"
            assert _SECRET not in chat_resp.text

            status_resp = c_key.get("/admin/status")
            assert status_resp.status_code == 200
            assert _SECRET not in status_resp.text
            peer_status = status_resp.json()["upstreams"][0]
            assert peer_status["has_api_key"] is True
            assert "api_key" not in peer_status


def test_api_key_cli_roundtrip_and_redaction(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    Config().save(config_path)
    runner = CliRunner()
    common = ["--config", str(config_path), "upstream"]

    added = runner.invoke(
        cli, [*common, "add", "peer", "https://peer.example", "--api-key", _SECRET]
    )
    assert added.exit_code == 0, added.output
    assert _SECRET not in added.output
    assert "API key configured" in added.output

    loaded = load_config(config_path)
    assert loaded.upstreams[0].api_key == _SECRET
    assert _SECRET not in repr(loaded.upstreams[0])
    assert _SECRET not in repr(loaded)

    # Empty api_key is omitted from serialized config.
    plain_cfg = Config(upstreams=[UpstreamConfig(name="plain", url="http://127.0.0.1:11434")])
    assert "api_key" not in plain_cfg.to_toml_dict()["upstreams"][0]

    listed = runner.invoke(cli, [*common, "list"])
    assert listed.exit_code == 0, listed.output
    assert _SECRET not in listed.output
    assert "configured" in listed.output

    model_repr = repr(UpstreamModel("m", "peer", "https://peer.example", api_key=_SECRET))
    assert _SECRET not in model_repr

    status = UpstreamManager(loaded.upstreams).upstreams_status()
    assert status[0]["has_api_key"] is True
    assert _SECRET not in str(status)

    raw_toml = config_path.read_text(encoding="utf-8")
    assert _SECRET not in redact_config(raw_toml)

    bundle = create_support_bundle(tmp_path / "bundle.zip", config_path=config_path, cfg=loaded, gpus=[])
    with zipfile.ZipFile(bundle) as zf:
        for member in zf.namelist():
            assert _SECRET not in zf.read(member).decode("utf-8", errors="replace")

    urlsafe_key = "arc_abc_defghijklmnopqrstuvwxyz1234567890"
    assert _SECRET not in redact(f"Authorization: Bearer {_SECRET}\napi_key = {_SECRET}")
    assert _SECRET not in redact(_SECRET)
    assert urlsafe_key not in redact(urlsafe_key)
