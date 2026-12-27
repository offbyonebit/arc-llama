from __future__ import annotations

import os

import pytest
from click.testing import CliRunner
from httpx import ASGITransport, AsyncClient

from arc_llama.api_keys import ApiKeyStore
from arc_llama.cli import _prepare_lan, cli
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig


def test_store_create_verify_revoke(tmp_path) -> None:
    store = ApiKeyStore.for_state_dir(tmp_path)
    assert not store
    key, plaintext = store.create("phone")
    assert plaintext.startswith("arc_")
    raw = (tmp_path / "api-keys.json").read_text()
    assert plaintext not in raw
    if os.name != "nt":
        assert (tmp_path / "api-keys.json").stat().st_mode & 0o777 == 0o600
    assert store.verify(plaintext) is not None
    assert store.verify("arc_wrong") is None
    assert store.verify("") is None
    [listed] = store.list()
    assert listed["requests"] == 1 and "sha256" not in listed
    store.flush()
    reloaded = ApiKeyStore.for_state_dir(tmp_path)
    assert reloaded.list()[0]["requests"] == 1
    assert store.revoke(key.id)
    assert not store.revoke(key.id)
    assert store.verify(plaintext) is None


def test_store_sees_keys_written_by_another_process(tmp_path) -> None:
    server_side = ApiKeyStore.for_state_dir(tmp_path)
    assert not server_side
    _key, plaintext = ApiKeyStore.for_state_dir(tmp_path).create("cli")
    assert server_side.verify(plaintext) is not None
    ApiKeyStore.for_state_dir(tmp_path).revoke(_key.id)
    assert server_side.verify(plaintext) is None


def test_store_rejects_bad_names(tmp_path) -> None:
    store = ApiKeyStore.for_state_dir(tmp_path)
    for bad in ("", "   ", "x" * 65):
        with pytest.raises(ValueError):
            store.create(bad)


@pytest.mark.parametrize("damage", [b"", b"{not json", b"[]", b"{}", b'{"keys": 1}', b"\xff\xfe{", b'{"keys": ["junk"]}', b'{"keys": [{"id": "a", "name": "a", "sha256": "a", "created_at": 1, "requests": 1e999}]}'])
def test_damaged_key_file_keeps_remote_callers_out_and_is_not_overwritten(tmp_path, damage) -> None:
    store = ApiKeyStore.for_state_dir(tmp_path)
    key, plaintext = store.create("phone")
    path = tmp_path / "api-keys.json"
    good = path.read_bytes()
    path.write_bytes(damage)
    for current in (store, ApiKeyStore.for_state_dir(tmp_path)):
        assert current and current.damaged
        assert current.verify(plaintext) is None
        with pytest.raises(ValueError, match="damaged"):
            current.create("tablet")
        with pytest.raises(ValueError, match="damaged"):
            current.revoke(key.id)
        current.flush()
    assert path.read_bytes() == damage
    # Restored, also by an editor that adds a byte-order mark.
    path.write_bytes(b"\xef\xbb\xbf" + good)
    assert store.verify(plaintext) is not None and not store.damaged
    path.unlink()
    assert not store


def test_shutdown_keeps_key_changes_made_by_another_process(tmp_path) -> None:
    server = ApiKeyStore.for_state_dir(tmp_path)
    key, plaintext = server.create("phone")
    assert server.verify(plaintext) is not None  # leaves an unsaved use count behind
    cli = ApiKeyStore.for_state_dir(tmp_path)
    cli.revoke(key.id)
    cli.create("tablet")
    server.flush()
    assert [k["name"] for k in ApiKeyStore.for_state_dir(tmp_path).list()] == ["tablet"]
    assert server.verify(plaintext) is None

    _key, plaintext = cli.create("laptop")
    assert server.verify(plaintext) is not None
    server.path.unlink()
    server.flush()
    assert not server.path.exists()


def test_key_file_replaced_by_a_directory_recovers_once_removed(tmp_path) -> None:
    store = ApiKeyStore.for_state_dir(tmp_path)
    store.path.mkdir()
    assert store.damaged and store
    store.path.rmdir()
    assert not store.damaged and not store


def test_unreadable_key_file_is_looked_at_again(tmp_path, monkeypatch) -> None:
    store = ApiKeyStore.for_state_dir(tmp_path)
    _key, plaintext = store.create("phone")
    real = type(store.path).read_text

    def locked(self, *args, **kwargs):
        raise PermissionError("in use")

    os.utime(store.path, (1, 1))
    monkeypatch.setattr(type(store.path), "read_text", locked)
    assert store and store.verify(plaintext) is None
    monkeypatch.setattr(type(store.path), "read_text", real)
    assert store.verify(plaintext) is not None


@pytest.mark.parametrize("host", ["h?", "h#", "h/x?"])
async def test_crafted_host_header_does_not_skip_the_key_check(monkeypatch, tmp_path, host) -> None:
    app = _app(monkeypatch, tmp_path)
    ApiKeyStore.for_state_dir(tmp_path).create("phone")
    async with app.router.lifespan_context(app):
        async with _client(app, "192.168.1.20") as remote:
            for path in ("/v1/models", "/v1/chats", "/api/tags"):
                assert (await remote.get(path, headers={"Host": host})).status_code == 401


async def test_damaged_key_file_over_http(monkeypatch, tmp_path) -> None:
    app = _app(monkeypatch, tmp_path)
    app.state.cfg.server.host = "0.0.0.0"
    (tmp_path / "api-keys.json").write_text("{not json")
    admin = {"Authorization": "Bearer admin-tok"}
    async with app.router.lifespan_context(app):
        async with _client(app, "192.168.1.20") as remote, _client(app, "127.0.0.1") as local:
            assert (await remote.get("/v1/models")).status_code == 401
            assert (await remote.get("/v1/models", headers=admin)).status_code == 200
            assert (await local.get("/v1/models")).status_code == 200
            created = await local.post("/admin/api-keys", json={"name": "a"}, headers=admin)
            assert created.status_code == 400 and "damaged" in created.json()["detail"]
            assert (await local.delete("/admin/api-keys/x", headers=admin)).status_code == 409
            network = await local.get("/admin/network", headers=admin)
            assert network.status_code == 200 and "login_key" not in network.json()
    assert (tmp_path / "api-keys.json").read_text() == "{not json"


def _app(monkeypatch, tmp_path):
    import arc_llama.server as server_mod

    try:
        from tests.test_server import FakeRouter, FakeUpstreamManager
    except ModuleNotFoundError:
        from test_server import FakeRouter, FakeUpstreamManager
    monkeypatch.setattr(server_mod, "Router", FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config(server=ServerConfig(admin_token="admin-tok"))
    cfg.paths.state_dir = str(tmp_path)
    return server_mod.create_app(cfg, plugins=[])


def _client(app, peer: str) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app, client=(peer, 5555)), base_url="http://t")


async def test_remote_clients_need_a_key_once_one_exists(monkeypatch, tmp_path) -> None:
    app = _app(monkeypatch, tmp_path)
    async with app.router.lifespan_context(app):
        async with _client(app, "192.168.1.20") as remote, _client(app, "127.0.0.1") as local:
            # No keys yet: unchanged, open behaviour.
            assert (await remote.get("/v1/models")).status_code == 200
            created = await local.post(
                "/admin/api-keys",
                json={"name": "phone"},
                headers={"Authorization": "Bearer admin-tok"},
            )
            assert created.status_code == 200
            plaintext = created.json()["key"]
            denied = await remote.get("/v1/models")
            assert denied.status_code == 401
            assert denied.json()["error"]["code"] == "invalid_api_key"
            assert (await remote.get("/api/tags")).status_code == 401
            bad = await remote.get("/v1/models", headers={"Authorization": "Bearer nope"})
            assert bad.status_code == 401
            ok = await remote.get("/v1/models", headers={"Authorization": f"Bearer {plaintext}"})
            assert ok.status_code == 200
            admin = await remote.get("/v1/models", headers={"Authorization": "Bearer admin-tok"})
            assert admin.status_code == 200
            # Loopback, health and the UI stay open.
            assert (await local.get("/v1/models")).status_code == 200
            assert (await remote.get("/health")).status_code == 200
            listed = await local.get(
                "/admin/api-keys", headers={"Authorization": "Bearer admin-tok"}
            )
            [entry] = listed.json()["keys"]
            assert entry["requests"] == 1 and "key" not in entry
            revoked = await local.delete(
                f"/admin/api-keys/{entry['id']}", headers={"Authorization": "Bearer admin-tok"}
            )
            assert revoked.status_code == 200
            missing = await local.delete(
                "/admin/api-keys/nope", headers={"Authorization": "Bearer admin-tok"}
            )
            assert missing.status_code == 404
            # Last key revoked: remote access is open again, as documented.
            assert (await remote.get("/v1/models")).status_code == 200


_CHAT_CALLS = [
    ("GET", "/v1/chats", None),
    ("GET", "/v1/chats/folders", None),
    ("GET", "/v1/chats/export", None),
    ("GET", "/v1/chats/mine", None),
    ("POST", "/v1/chats/search", {"query": "secret"}),
    ("POST", "/v1/chats", {"id": "new"}),
    ("POST", "/v1/chats/import", {"chats": [{"id": "mine", "title": "x"}], "overwrite": True}),
    ("PATCH", "/v1/chats/mine", {"title": "x"}),
    ("PUT", "/v1/chats/mine", {"messages": []}),
    ("DELETE", "/v1/chats/mine", None),
]


async def test_saved_chats_need_this_machine_or_the_admin_token(monkeypatch, tmp_path) -> None:
    app = _app(monkeypatch, tmp_path)
    here = {"Host": "127.0.0.1:11437"}
    admin = {"Authorization": "Bearer admin-tok"}
    refused = [  # peer, headers
        ("127.0.0.1", {"Host": "evil.example:11437"}),  # DNS rebinding
        ("127.0.0.1", {"Host": "evil.example", "Origin": "http://evil.example"}),
        ("127.0.0.1", {**here, "Origin": "https://evil.example", "Content-Type": "text/plain"}),
        ("127.0.0.1", {**here, "Origin": "http://localhost:3000"}),  # allowed by CORS for inference
        ("127.0.0.1", {**here, "Origin": "null"}),
        ("192.168.1.20", {}),  # another device, before any key exists
        ("192.168.1.20", here),
    ]
    async with app.router.lifespan_context(app):
        async with _client(app, "127.0.0.1") as local:
            await local.get("/v1/models")  # waits for startup
        store = app.state.chat_store
        store.create("mine", "secret")

        async def expect_refused(peer, headers):
            async with _client(app, peer) as client:
                for method, path, body in _CHAT_CALLS:
                    r = await client.request(method, path, json=body, headers=headers)
                    assert r.status_code == 403, (peer, headers, method, path)
                    assert "admin token" in r.json()["detail"] and "secret" not in r.text

        for peer, headers in refused:
            await expect_refused(peer, headers)
        _key, plaintext = ApiKeyStore.for_state_dir(tmp_path).create("phone")
        key = {"Authorization": f"Bearer {plaintext}"}
        await expect_refused("192.168.1.20", key)
        async with _client(app, "192.168.1.20") as phone:
            assert (await phone.get("/v1/models", headers=key)).status_code == 200
            assert (await phone.get("/v1/chats")).status_code == 401  # the page asks for a key
        assert [c["title"] for c in store.list_summaries()] == ["secret"]

        for peer, headers in [
            ("127.0.0.1", here),
            ("127.0.0.1", {**here, "Origin": "http://127.0.0.1:11437"}),
            ("127.0.0.1", {"Host": "localhost:11437"}),
            ("::1", {"Host": "[::1]:11437"}),
            ("192.168.1.20", admin),
            ("127.0.0.1", {**admin, "Host": "proxy.example"}),
        ]:
            async with _client(app, peer) as client:
                for method, path, body in _CHAT_CALLS:
                    r = await client.request(method, path, json=body, headers=headers)
                    assert r.status_code == 200, (peer, headers, method, path)
            store.create("mine", "secret")
            store.delete("new")


async def test_key_admin_routes_need_admin_token(monkeypatch, tmp_path) -> None:
    app = _app(monkeypatch, tmp_path)
    async with app.router.lifespan_context(app):
        async with _client(app, "127.0.0.1") as local:
            assert (await local.get("/admin/api-keys")).status_code == 401
            assert (await local.post("/admin/api-keys", json={"name": "x"})).status_code == 401
            bad = await local.post(
                "/admin/api-keys", json={"name": 5}, headers={"Authorization": "Bearer admin-tok"}
            )
            assert bad.status_code == 400


def test_keys_cli(tmp_path) -> None:
    config_path = tmp_path / "config.toml"
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.save(config_path)
    runner = CliRunner()
    base = ["--config", str(config_path), "keys"]
    empty = runner.invoke(cli, [*base, "list"], obj={})
    assert "No API keys" in empty.output
    created = runner.invoke(cli, [*base, "create", "laptop"], obj={})
    assert created.exit_code == 0, created.output
    plaintext = next(line for line in created.output.splitlines() if line.startswith("arc_"))
    store = ApiKeyStore.for_state_dir(tmp_path / "state")
    assert store.verify(plaintext) is not None
    listed = runner.invoke(cli, [*base, "list"], obj={})
    assert "laptop" in listed.output
    key_id = store.list()[0]["id"]
    assert runner.invoke(cli, [*base, "revoke", str(key_id)], obj={}).exit_code == 0
    assert runner.invoke(cli, [*base, "revoke", str(key_id)], obj={}).exit_code != 0


def test_prepare_lan_creates_a_key_once(tmp_path, monkeypatch) -> None:
    import arc_llama.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_lan_addresses", lambda: ["192.168.1.5"])
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path)
    _prepare_lan(cfg, 11437, assume_yes=True)
    _prepare_lan(cfg, 11437, assume_yes=True)
    keys = ApiKeyStore.for_state_dir(tmp_path).list()
    assert [k["name"] for k in keys] == ["lan"]


def test_serve_lan_refuses_without_confirmation(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.toml"
    cfg = Config()
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.save(config_path)
    result = CliRunner().invoke(
        cli, ["--config", str(config_path), "serve", "--lan", "--no-scan"], input="n\n", obj={}
    )
    assert result.exit_code != 0
    assert not (tmp_path / "state" / "api-keys.json").exists()
    conflict = CliRunner().invoke(
        cli,
        ["--config", str(config_path), "serve", "--lan", "--host", "10.0.0.2"],
        obj={},
    )
    assert conflict.exit_code != 0


def test_backends_always_bind_loopback(tmp_path) -> None:
    from arc_llama.router import Router

    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"GGUF")
    cfg = Config(
        server=ServerConfig(host="0.0.0.0"),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", vram_mb=24576, backend="vulkan")],
        models=[ModelConfig("m", str(model_path), 18555, "0000:03:00.0")],
    )
    cfg.paths.llama_server = str(tmp_path / "missing-llama-server")
    plan = Router(cfg)._servers["m"].plan
    assert plan.argv[plan.argv.index("--host") + 1] == "127.0.0.1"
    assert plan.backend_url == "http://127.0.0.1:18555"


def test_atomic_key_replacement_with_same_size_and_mtime_invalidates_cache(tmp_path):
    store = ApiKeyStore.for_state_dir(tmp_path)
    key, plaintext = store.create("client")
    assert store.verify(plaintext) is not None
    path = tmp_path / "api-keys.json"
    before = path.stat()
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(path.read_bytes().replace(key.sha256.encode(), b"0" * 64))
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(replacement, path)
    assert path.stat().st_size == before.st_size
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert store.verify(plaintext) is None
