"""Tests proving loopback HTTP calls bypass proxy settings and keep remote proxies."""

from __future__ import annotations

import ast
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc_llama.http_client import (
    async_http_client,
    is_local_url,
    should_trust_env,
    sync_http_client,
    with_local_no_proxy,
)

SRC_ROOT = Path(__file__).parent.parent / "src" / "arc_llama"

_HTTPX_FACTORY_ATTRS = frozenset(
    {"AsyncClient", "Client", "get", "post", "put", "delete", "head", "patch", "request", "stream"}
)
_ALLOWED_DIRECT_HTTPX: dict[str, frozenset[str]] = {
    "http_client.py": frozenset({"AsyncClient", "Client"}),
    # External internet clients (GitHub, Hugging Face, registry downloads).
    "compatibility_io.py": frozenset({"AsyncClient"}),
    "update_notice.py": frozenset({"AsyncClient"}),
    "runtime.py": frozenset({"Client"}),
    "optimized_runtime.py": frozenset({"Client"}),
    "harness_install.py": frozenset({"Client"}),
    "bline_runtime.py": frozenset({"Client"}),
    "cli_recipes.py": frozenset({"stream"}),
    # In-process ASGITransport clients (no network socket or proxy).
    "workbench/runner.py": frozenset({"AsyncClient"}),
    "plugin_scaffold.py": frozenset({"AsyncClient"}),
}


def _find_direct_httpx_calls(source: str, filename: str) -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=filename)
    httpx_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "httpx":
                    httpx_aliases.add(alias.asname or "httpx")
        elif isinstance(node, ast.ImportFrom) and node.module == "httpx":
            for alias in node.names:
                if alias.name in _HTTPX_FACTORY_ATTRS:
                    httpx_aliases.add(f"__from__:{alias.asname or alias.name}:{alias.name}")

    direct_names = {
        entry.split(":", 2)[1]: entry.split(":", 2)[2]
        for entry in httpx_aliases
        if entry.startswith("__from__:")
    }
    module_names = {"httpx", "httpx_module"} | {
        entry for entry in httpx_aliases if not entry.startswith("__from__:")
    }

    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in module_names
            and func.attr in _HTTPX_FACTORY_ATTRS
        ):
            hits.append((node.lineno, func.attr))
        elif isinstance(func, ast.Name) and func.id in direct_names:
            hits.append((node.lineno, direct_names[func.id]))
    return hits


class _FakeEngineHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def _send_json(self, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json({"status": "ok", "loaded_models": ["qwen"]})
        elif self.path == "/v1/models":
            self._send_json({"data": [{"id": "qwen"}]})
        elif self.path == "/admin/session-token":
            self._send_json({"admin_token": "tok"})
        elif self.path == "/admin/status":
            self._send_json({"server": {}, "gpus": [], "models": [], "upstreams": []})
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            self._send_json(
                {
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )
        elif self.path.startswith("/admin/"):
            self._send_json({"ok": True})
        else:
            self.send_error(404)


@pytest.fixture
def fake_engine():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeEngineHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


@pytest.fixture
def dead_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    dead = "http://127.0.0.1:1"
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(key, dead)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:11437", True),
        ("http://localhost:18080/health", True),
        ("http://[::1]:11437/v1", True),
        ("http://[::ffff:127.0.0.1]:11437", True),
        ("http://0.0.0.0:11437", True),
        ("http://app.localhost:8080", True),
        ("http://192.168.1.50:11437", False),
        ("https://example.com/v1", False),
        ("http://proxy.internal:8000", False),
    ],
)
def test_is_local_url_and_should_trust_env(url: str, expected: bool) -> None:
    assert is_local_url(url) is expected
    assert should_trust_env(url) is (not expected)
    assert should_trust_env(None) is False


def test_with_local_no_proxy_preserves_existing_entries() -> None:
    env = with_local_no_proxy({"NO_PROXY": "corp.internal,10.0.0.0/8", "PATH": "/usr/bin"})
    entries = env["NO_PROXY"].split(",")
    assert entries == ["corp.internal", "10.0.0.0/8", "127.0.0.1", "localhost", "::1"]
    assert env["PATH"] == "/usr/bin"
    if sys.platform == "win32":
        assert "no_proxy" not in env
    else:
        assert env["no_proxy"] == env["NO_PROXY"]


async def test_dead_proxy_does_not_block_load_chat_tune_or_tui(
    fake_engine: str, dead_proxy: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from arc_llama.agent.loop import run_agent
    from arc_llama.cli_agent import register_agent_commands
    from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
    from arc_llama.launcher import LlamaServer
    from arc_llama.mtp_tuning import tune_mtp
    from arc_llama.tui import ArcLlamaTUI

    # 0. Sanity check: an unwrapped client really fails through the dead proxy.
    async with httpx.AsyncClient(base_url=fake_engine, timeout=2.0) as raw:
        with pytest.raises(httpx.HTTPError):
            await raw.get("/health")

    # 1. Load readiness check (LlamaServer.wait_ready)
    plan = SimpleNamespace(
        argv=[],
        env={},
        backend_url=fake_engine,
        health_url=f"{fake_engine}/health",
        auth_token=None,
        accept_empty_health=False,
    )
    server = LlamaServer(plan, name="proxy-test")
    monkeypatch.setattr(LlamaServer, "is_running", property(lambda _self: True))
    assert await server.wait_ready(timeout=5.0) is True

    # 2. Chat via agent loop
    events = [
        ev
        async for ev in run_agent(
            task="say ok",
            model="qwen",
            base_url=fake_engine,
            root=tmp_path,
            auto_confirm=True,
            max_turns=1,
        )
    ]
    assert any(ev.get("type") == "assistant" and ev.get("content") == "ok" for ev in events)

    # 3. Tune readiness path (uses async_http_client with server_url)
    host, port_str = fake_engine.removeprefix("http://").split(":")
    cfg = Config(
        server=ServerConfig(host=host, port=int(port_str), admin_token="tok"),
        gpus=[GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", backend="vulkan")],
        models=[
            ModelConfig(
                name="qwen",
                path=str(tmp_path / "q.gguf"),
                port=int(port_str),
                gpu_pci_slot="0000:03:00.0",
            )
        ],
    )
    with pytest.raises(RuntimeError, match="Server did not apply the complete MTP recipe"):
        monkeypatch.setattr("arc_llama.mtp_tuning.validate_mtp", lambda *_a, **_kw: None)
        await tune_mtp(
            cfg,
            cfg.models[0],
            SimpleNamespace(),
            server_url=fake_engine,
            config_path=tmp_path / "c.toml",
            prompt="hi",
            repeats=5,
        )

    # 4. Terminal app (ArcLlamaTUI + sync_http_client used by cli_agent / agent_tui)
    with sync_http_client(fake_engine, timeout=5.0) as client:
        assert client.get(f"{fake_engine}/health").status_code == 200
    tui_app = ArcLlamaTUI(fake_engine)
    async with tui_app.run_test() as pilot:
        await pilot.pause()
        assert tui_app._last_status is not None
    assert callable(register_agent_commands)

    # 5. Remote hosts keep proxy env vars enabled
    async with async_http_client("https://example.com/v1") as remote:
        assert remote._trust_env is True


async def test_opencode_env_keeps_existing_no_proxy_and_adds_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.agent.harness import opencode

    seen_envs: list[dict[str, str]] = []

    class FakeServer:
        def __init__(self, _exe, _root, env):
            seen_envs.append(env)

        async def start(self):
            raise opencode.OpenCodeError("stop-after-env")

        def terminate_now(self):
            pass

    monkeypatch.setenv("NO_PROXY", "corp.internal")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setattr(opencode, "find_binary", lambda _b: str(tmp_path / "opencode"))
    monkeypatch.setattr(opencode, "_Server", FakeServer)

    with pytest.raises(opencode.OpenCodeError, match="stop-after-env"):
        await opencode.list_commands(tmp_path, "qwen")

    assert seen_envs
    entries = seen_envs[0]["NO_PROXY"].split(",")
    assert "corp.internal" in entries
    for host in ("127.0.0.1", "localhost", "::1"):
        assert host in entries


def test_no_unwrapped_httpx_clients_in_src() -> None:
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        allowed = _ALLOWED_DIRECT_HTTPX.get(rel, frozenset())
        for lineno, attr in _find_direct_httpx_calls(path.read_text(encoding="utf-8"), rel):
            if attr not in allowed:
                violations.append(f"{rel}:{lineno}: httpx.{attr}")
    assert not violations, "Use arc_llama.http_client helpers instead of direct httpx calls:\n" + "\n".join(violations)


def test_ast_guard_catches_direct_httpx_client() -> None:
    sample = 'import httpx\nc = httpx.AsyncClient(base_url="http://127.0.0.1:11437")\n'
    assert _find_direct_httpx_calls(sample, "sample.py") == [(2, "AsyncClient")]
