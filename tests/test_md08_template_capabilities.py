"""Tests for MD08 chat-template capability detection, caching, /props override, and UI info."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import patch

import gguf
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from arc_llama.arch import Arch
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig
from arc_llama.gguf_meta import detect_template_capabilities, read_chat_template
from arc_llama.launcher import LaunchPlan, LlamaServer
from arc_llama.server import create_app, model_capabilities
from arc_llama.template_caps import TemplateCapsCache

# Representative templates copied from the six families named in MD08.
QWEN_TEMPLATE = """{%- if tools %}
{{- '<|im_start|>system\\n# Tools\\n<tools>' }}
{%- for tool in tools %}{{ tool | tojson }}{%- endfor %}
{{- '</tools><|im_end|>\\n' }}
{%- endif %}
{%- if enable_thinking is defined and enable_thinking is false %}<think>\\n\\n</think>\\n{%- endif %}"""

GEMMA4_TEMPLATE = """{%- for tool in tools %}declaration:{{ tool.name }}{%- endfor %}
{%- if enable_thinking %}<|channel>thought\\n{%- endif %}"""

GEMMA2_TEMPLATE = """{{ bos_token }}{% for message in messages %}<start_of_turn>{{ message['role'] }}
{{ message['content'] }}<end_of_turn>{% endfor %}"""

GPT_OSS_TEMPLATE = """namespace functions { {% for tool in tools %}type {{ tool.name }};{% endfor %} }
{%- if reasoning_effort %}<|channel|>analysis{%- endif %}"""

LLAMA3_TEMPLATE = """{%- if builtin_tools or tools %}
<|python_tag|>
{%- for tool in tools %}{{ tool.name }}{%- endfor %}
{%- endif %}"""

MISTRAL_TEMPLATE = """{%- if messages[0]['role'] == 'system' %}{% endif %}
[AVAILABLE_TOOLS] {{ tools }} [/AVAILABLE_TOOLS]
{%- if message['tool_calls'] %}[TOOL_CALLS] {{ message['tool_calls'] }}{%- endif %}"""

PLAIN_CHATML = """{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>{% endfor %}"""


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (QWEN_TEMPLATE, (True, True)),
        (GEMMA4_TEMPLATE, (True, True)),
        (GEMMA2_TEMPLATE, (False, False)),
        (GPT_OSS_TEMPLATE, (True, True)),
        (LLAMA3_TEMPLATE, (True, False)),
        (MISTRAL_TEMPLATE, (True, False)),
        (PLAIN_CHATML, (False, False)),
        ("", (False, False)),
        (None, (False, False)),
    ],
)
def test_detect_template_capabilities_six_families(
    template: str | None, expected: tuple[bool, bool]
) -> None:
    assert detect_template_capabilities(template) == expected


def _write_gguf_with_template(path: Path, template: str | None, arch: str = "qwen2") -> Path:
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32(f"{arch}.context_length", 4096)
    writer.add_uint32(f"{arch}.block_count", 2)
    writer.add_uint32(f"{arch}.embedding_length", 64)
    writer.add_uint32(f"{arch}.attention.head_count", 4)
    writer.add_uint32(f"{arch}.attention.head_count_kv", 4)
    if template is not None:
        writer.add_string("tokenizer.chat_template", template)
    writer.add_tensor("token_embd.weight", np.zeros((16, 64), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_read_chat_template_and_cache_persistence_and_invalidation(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    model_path = _write_gguf_with_template(tmp_path / "qwen.gguf", QWEN_TEMPLATE)
    plain_path = _write_gguf_with_template(tmp_path / "plain.gguf", None, arch="llama")

    assert read_chat_template(model_path) == QWEN_TEMPLATE
    assert read_chat_template(plain_path) is None

    cache = TemplateCapsCache(state_dir)
    assert cache.get_cached(model_path) is None
    cache.record(model_path, (True, True))
    assert cache.get_cached(model_path) == (True, True)

    # Persists across reloads.
    reloaded = TemplateCapsCache(state_dir)
    assert reloaded.get_cached(model_path) == (True, True)

    # Invalidates when file content/stat changes.
    _write_gguf_with_template(model_path, PLAIN_CHATML)
    import os

    st = model_path.stat()
    os.utime(model_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert reloaded.get_cached(model_path) is None


async def test_probe_runtime_caps_reads_props_and_clears_on_stop() -> None:
    plan = LaunchPlan(
        argv=["llama-server"],
        env={},
        backend_url="http://127.0.0.1:18099",
        auth_token="tok",
    )
    srv = LlamaServer(plan, name="test-srv")
    assert srv.runtime_caps is None

    seen_auth: list[str] = []

    class _FakePropsClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            assert url.endswith("/props")
            seen_auth.append((headers or {}).get("Authorization", ""))
            return httpx.Response(
                200,
                json={"chat_template_caps": {"supports_tools": False, "supports_thinking": True}},
            )

    with patch("arc_llama.http_client.async_http_client", lambda *_a, **_kw: _FakePropsClient()):
        await srv.probe_runtime_caps(timeout=0.5)
    assert seen_auth == ["Bearer tok"]
    assert srv.runtime_caps == {"tools": False, "thinking": True}

    # Runtime caps override template heuristic.
    model = ModelConfig("m", "/m.gguf", 18099, "0000:03:00.0")
    assert model_capabilities(model, runtime_caps=srv.runtime_caps, template_caps=(True, False)) == [
        "chat",
        "completion",
        "thinking",
    ]
    srv.stop()
    assert srv.runtime_caps is None


def test_models_is_non_blocking_and_api_show_and_agent_info_expose_caps(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.gguf_meta as gm_mod
    import arc_llama.server as server_mod

    qwen_path = _write_gguf_with_template(tmp_path / "qwen.gguf", QWEN_TEMPLATE)
    plain_path = _write_gguf_with_template(tmp_path / "plain.gguf", PLAIN_CHATML, arch="llama")
    state_dir = tmp_path / "state"

    orig_read = gm_mod.read_chat_template

    def slow_read(path):
        time.sleep(0.35)
        return orig_read(path)

    monkeypatch.setattr("arc_llama.template_caps.read_chat_template", slow_read)

    class _FakeRouter:
        def __init__(self, cfg, **_kw) -> None:
            self.cfg = cfg
            self._servers = {}
            self.inflight = 0
            self.last_activity = 0.0

        def all_models(self):
            return list(self.cfg.models)

        async def shutdown(self) -> None:
            pass

    class _FakeUpstream:
        def __init__(self, *_a, **_kw) -> None:
            pass

        async def models(self):
            return []

        async def close(self) -> None:
            pass

    cfg = Config(
        server=ServerConfig(admin_token=None),
        paths=PathsConfig(state_dir=str(state_dir)),
        gpus=[GPUConfig("0000:03:00.0", 0, Arch.BATTLEMAGE.value, 24576, True, "Arc Pro B60")],
        models=[
            ModelConfig("qwen", str(qwen_path), 18080, "0000:03:00.0"),
            ModelConfig("plain", str(plain_path), 18081, "0000:03:00.0"),
        ],
    )
    monkeypatch.setattr(server_mod, "Router", _FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _FakeUpstream)
    app = create_app(cfg, plugins=[])

    with TestClient(app) as client:
        # /v1/models must return immediately without blocking on the 0.35s slow reads.
        t0 = time.monotonic()
        r_models = client.get("/v1/models")
        elapsed = time.monotonic() - t0
        assert r_models.status_code == 200
        assert elapsed < 0.25, f"/v1/models blocked for {elapsed:.2f}s"

        # /api/show reads template metadata off-loop and records into cache.
        r_show_q = client.post("/api/show", json={"model": "qwen"})
        assert r_show_q.status_code == 200
        assert "tools" in r_show_q.json()["capabilities"]
        assert "thinking" in r_show_q.json()["capabilities"]

        r_show_p = client.post("/api/show", json={"model": "plain"})
        assert r_show_p.status_code == 200
        assert "tools" not in r_show_p.json()["capabilities"]
        assert "thinking" not in r_show_p.json()["capabilities"]

        # Wait briefly for background refresh and confirm /v1/models + /v1/agent/info reflect caps.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            listing = {m["id"]: m["metadata"] for m in client.get("/v1/models").json()["data"]}
            if listing["qwen"]["tools_supported"] is True and listing["plain"]["tools_supported"] is False:
                break
            asyncio.run(asyncio.sleep(0.05))
        assert listing["qwen"]["tools_supported"] is True
        assert "tools" in listing["qwen"]["capabilities"]
        assert "thinking" in listing["qwen"]["capabilities"]
        assert listing["plain"]["tools_supported"] is False

        r_agent = client.get("/v1/agent/info")
        assert r_agent.status_code == 200
        assert r_agent.json()["no_tools_models"] == ["plain"]

        # Loaded server's runtime_caps overrides template cache in /api/show and /v1/models.
        fake_srv = type(
            "_Srv",
            (),
            {"is_running": True, "ready": True, "runtime_caps": {"tools": False, "thinking": False}},
        )()
        app.state.router._servers["qwen"] = fake_srv
        r_override = client.post("/api/show", json={"model": "qwen"})
        assert "tools" not in r_override.json()["capabilities"]
        assert "thinking" not in r_override.json()["capabilities"]
        listing2 = {m["id"]: m["metadata"] for m in client.get("/v1/models").json()["data"]}
        assert listing2["qwen"]["tools_supported"] is False
