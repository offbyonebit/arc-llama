"""Tests for MD07: template-aware Think switch, Ollama think translation, and budget forwarding."""

from __future__ import annotations

import asyncio
import json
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
from arc_llama.gguf_meta import detect_template_capabilities, detect_thinking_mode
from arc_llama.server import _ollama_to_openai, create_app
from arc_llama.template_caps import TemplateCapsCache, stat_key

QWEN_TEMPLATE = """{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- endif %}"""

GPT_OSS_TEMPLATE = """{%- set effort = reasoning_effort | default('medium') %}
{%- if effort == 'low' %}LOW{%- elif effort == 'high' %}HIGH{%- else %}MED{%- endif %}"""

MUSE_GLIMMER_10_TEMPLATE = """{%- set s = reasoning_strength | default('medium') %}
{%- if s == 'low' %}LOW{%- elif s == 'high' %}HIGH{%- else %}MED{%- endif %}"""

MUSE_GLIMMER_15_TEMPLATE = """{%- set e = reasoning_effort | default('high') %}
{%- if e == 'low' %}LOW{%- elif e == 'high' %}HIGH{%- else %}MED{%- endif %}"""

EFFORT_WITH_NONE_TEMPLATE = """{%- if reasoning_effort == 'none' %}DIRECT
{%- elif reasoning_effort == 'low' %}LOW
{%- else %}HIGH{%- endif %}"""

PLAIN_CHATML_TEMPLATE = """{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{%- endfor %}"""

TAG_ONLY_TEMPLATE = """{%- for m in messages %}<think>{{ m.content }}</think>{%- endfor %}"""


def _write_gguf(path: Path, template: str | None, arch: str = "qwen2") -> Path:
    writer = gguf.GGUFWriter(str(path), arch)
    if template is not None:
        writer.add_chat_template(template)
    writer.add_tensor("token_embd.weight", np.zeros((4, 4), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _make_config(tmp_path: Path, models: list[ModelConfig]) -> Config:
    cfg = Config(
        paths=PathsConfig(
            models_dir=str(tmp_path / "models"),
            state_dir=str(tmp_path / "state"),
            skills_dir=str(tmp_path / "skills"),
            llama_server="",
        ),
        server=ServerConfig(
            host="127.0.0.1",
            port=0,
            admin_token="md07-test-token",
        ),
        gpus=[GPUConfig("0000:03:00.0", 0, Arch.BATTLEMAGE.value, vram_mb=24576, enabled=True)],
        models=models,
    )
    cfg.tune.auto = False
    return cfg


def _model(name: str, path: Path, port: int, *, recipe: dict | None = None) -> ModelConfig:
    return ModelConfig(
        name=name,
        path=str(path),
        gpu_pci_slot="0000:03:00.0",
        port=port,
        recipe=recipe or {"ctx": 8192},
    )


EFFORT_LOW_WITH_TOOL_CHOICE_NONE = """{%- if reasoning_effort == 'low' or tool_choice == 'none' %}LOW{%- else %}HIGH{%- endif %}"""

EFFORT_ALIAS_WITH_NONE = """{%- set effort = reasoning_effort | default('medium') %}
{%- if effort == 'none' %}OFF{%- else %}ON{%- endif %}"""


@pytest.mark.parametrize(
    ("template", "expected_mode", "expected_thinking"),
    [
        (QWEN_TEMPLATE, "enable_thinking", True),
        (GPT_OSS_TEMPLATE, "effort_low", True),
        (MUSE_GLIMMER_10_TEMPLATE, "effort_low", True),
        (MUSE_GLIMMER_15_TEMPLATE, "effort_low", True),
        (EFFORT_WITH_NONE_TEMPLATE, "effort_none", True),
        (EFFORT_LOW_WITH_TOOL_CHOICE_NONE, "effort_low", True),
        (EFFORT_ALIAS_WITH_NONE, "effort_none", True),
        (PLAIN_CHATML_TEMPLATE, "none", False),
        (TAG_ONLY_TEMPLATE, "none", True),
        (None, "none", False),
        ("", "none", False),
    ],
)
def test_detect_thinking_mode_and_capabilities(template, expected_mode, expected_thinking):
    assert detect_thinking_mode(template) == expected_mode
    _tools, thinking = detect_template_capabilities(template)
    assert thinking is expected_thinking


def test_template_caps_cache_persists_and_upgrades_legacy_entries(tmp_path: Path):
    model_path = _write_gguf(tmp_path / "gpt-oss.gguf", GPT_OSS_TEMPLATE)
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    key = stat_key(model_path)
    assert key is not None
    resolved, size, mtime_ns = key

    # Write a legacy cache file without thinking_mode.
    (state_dir / "template-caps.json").write_text(
        json.dumps(
            {
                resolved: {
                    "size": size,
                    "mtime_ns": mtime_ns,
                    "tools": False,
                    "thinking": True,
                }
            }
        ),
        encoding="utf-8",
    )
    cache = TemplateCapsCache(state_dir)
    assert cache.get_cached(model_path) == (False, True)
    assert cache.get_cached_thinking_mode(model_path) is None

    async def _run_refresh() -> None:
        cache.schedule_refresh([model_path])
        deadline = time.monotonic() + 2.0
        while cache.get_cached_thinking_mode(model_path) is None and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert cache.get_cached_thinking_mode(model_path) == "effort_low"
        # Preserves existing thinking_mode when an older caller omits it (before aclose).
        cache.record(model_path, (True, True), pre_stat=key)
        await cache.aclose()

    asyncio.run(_run_refresh())
    assert cache.get_cached_thinking_mode(model_path) == "effort_low"

    # Reloaded cache retains thinking_mode from disk.
    reloaded = TemplateCapsCache(state_dir)
    assert reloaded.get_cached(model_path) == (True, True)
    assert reloaded.get_cached_thinking_mode(model_path) == "effort_low"


def test_models_and_admin_status_expose_thinking_mode_without_blocking(tmp_path: Path):
    qwen_path = _write_gguf(tmp_path / "qwen.gguf", QWEN_TEMPLATE)
    uncached_path = _write_gguf(tmp_path / "uncached.gguf", GPT_OSS_TEMPLATE)
    embed_path = _write_gguf(tmp_path / "embed.gguf", PLAIN_CHATML_TEMPLATE)
    cfg = _make_config(
        tmp_path,
        [
            _model("qwen", qwen_path, 18080),
            _model("uncached", uncached_path, 18082),
            _model("embed", embed_path, 18081, recipe={"ctx": 2048, "embedding": True}),
        ],
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        cache: TemplateCapsCache = app.state.template_caps
        key = stat_key(qwen_path)
        assert key is not None
        cache.record(qwen_path, (False, True), pre_stat=key, thinking_mode="enable_thinking")
        uncached_resolved = str(uncached_path.resolve())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with cache._lock:
                if uncached_resolved not in cache._inflight:
                    cache._entries.pop(uncached_resolved, None)
                    break
            time.sleep(0.01)
        else:
            raise AssertionError("startup template refresh for uncached.gguf did not finish")

        scheduled: list[str] = []
        with patch("arc_llama.gguf_meta.read_chat_template_checked", side_effect=AssertionError("blocked")), patch.object(
            cache, "schedule_refresh", side_effect=lambda paths: scheduled.extend(str(p) for p in paths)
        ):
            v1 = client.get("/v1/models").json()["data"]
            by_id = {m["id"]: m["metadata"] for m in v1}
            assert by_id["qwen"]["thinking_mode"] == "enable_thinking"
            assert by_id["uncached"]["thinking_mode"] is None
            assert by_id["embed"]["thinking_mode"] == "none"
            assert str(uncached_path) in scheduled

            status = client.get(
                "/admin/status", headers={"Authorization": "Bearer md07-test-token"}
            ).json()["models"]
            status_by_name = {m["name"]: m for m in status}
            assert status_by_name["qwen"]["thinking_mode"] == "enable_thinking"
            assert status_by_name["uncached"]["thinking_mode"] is None
            assert status_by_name["embed"]["thinking_mode"] == "none"


@pytest.mark.parametrize(
    ("mode", "think", "expected_kwargs", "expected_effort"),
    [
        ("enable_thinking", False, {"enable_thinking": False}, "none"),
        ("enable_thinking", True, {"enable_thinking": True}, None),
        ("enable_thinking", "low", {"enable_thinking": True}, "low"),
        ("enable_thinking", "none", {"enable_thinking": False}, "none"),
        ("effort_low", False, None, "low"),
        ("effort_low", True, None, None),
        ("effort_low", "none", None, "low"),
        ("effort_low", "high", None, "high"),
        ("effort_none", False, None, "none"),
        ("effort_none", "none", None, "none"),
        ("effort_none", "medium", None, "medium"),
        ("none", False, None, None),
        ("none", True, None, None),
        ("none", "low", None, None),
        (None, False, {"enable_thinking": False}, "none"),
    ],
)
def test_ollama_to_openai_translates_think_per_mode(
    mode, think, expected_kwargs, expected_effort
):
    payload = _ollama_to_openai(
        {"model": "demo", "stream": False, "think": think},
        messages=[{"role": "user", "content": "hi"}],
        thinking_mode=mode,
    )
    assert payload.get("chat_template_kwargs") == expected_kwargs
    assert payload.get("reasoning_effort") == expected_effort


@pytest.mark.parametrize("bad_think", [123, "extreme", "", "   ", ["low"], {"on": False}])
def test_ollama_to_openai_rejects_invalid_think(bad_think):
    with pytest.raises(ValueError, match="think must be a boolean or reasoning level"):
        _ollama_to_openai(
            {"model": "demo", "think": bad_think},
            messages=[{"role": "user", "content": "hi"}],
        )


def test_ollama_chat_and_generate_forward_translated_think_and_reject_invalid(tmp_path: Path):
    paths = {
        "qwen": _write_gguf(tmp_path / "qwen.gguf", QWEN_TEMPLATE),
        "gpt-oss": _write_gguf(tmp_path / "gpt-oss.gguf", GPT_OSS_TEMPLATE),
        "glimmer-10": _write_gguf(tmp_path / "glimmer-10.gguf", MUSE_GLIMMER_10_TEMPLATE),
        "glimmer-15": _write_gguf(tmp_path / "glimmer-15.gguf", MUSE_GLIMMER_15_TEMPLATE),
        "effort-none": _write_gguf(tmp_path / "effort-none.gguf", EFFORT_WITH_NONE_TEMPLATE),
        "plain": _write_gguf(tmp_path / "plain.gguf", PLAIN_CHATML_TEMPLATE),
    }
    cfg = _make_config(
        tmp_path,
        [_model(name, path, 18080 + idx) for idx, (name, path) in enumerate(paths.items())],
    )
    app = create_app(cfg)
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "id": "cmp-1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    with TestClient(app) as client:
        class _FakeServer:
            is_running = True
            ready = True

            def __init__(self, port: int) -> None:
                self.plan = type("Plan", (), {"backend_url": f"http://127.0.0.1:{port}"})()

            async def astop(self) -> None:
                return None

        for idx, name in enumerate(paths):
            app.state.router._servers[name] = _FakeServer(18080 + idx)

        real_client = httpx.AsyncClient

        def _mock_async_client(*args, **kwargs):
            kwargs["transport"] = transport
            return real_client(*args, **kwargs)

        with patch("arc_llama.server.httpx.AsyncClient", _mock_async_client):
            # Avoid router startup attempting real subprocesses by patching _proxy_post backend client.
            for name, think, exp_kwargs, exp_effort in [
                ("qwen", False, {"enable_thinking": False}, "none"),
                ("qwen", True, {"enable_thinking": True}, None),
                ("qwen", "low", {"enable_thinking": True}, "low"),
                ("gpt-oss", False, None, "low"),
                ("glimmer-10", False, None, "low"),
                ("glimmer-15", False, None, "low"),
                ("effort-none", False, None, "none"),
                ("plain", False, None, None),
            ]:
                captured.clear()
                resp = client.post(
                    "/api/chat",
                    json={"model": name, "messages": [{"role": "user", "content": "hi"}], "stream": False, "think": think},
                )
                assert resp.status_code == 200, (name, think, resp.text)
                assert len(captured) == 1
                assert captured[0].get("chat_template_kwargs") == exp_kwargs, (name, think, captured[0])
                assert captured[0].get("reasoning_effort") == exp_effort, (name, think, captured[0])

            captured.clear()
            gen = client.post(
                "/api/generate",
                json={"model": "glimmer-10", "prompt": "hi", "stream": False, "think": False},
            )
            assert gen.status_code == 200, gen.text
            assert captured[0].get("reasoning_effort") == "low"
            assert "chat_template_kwargs" not in captured[0]

            with patch(
                "arc_llama.server._resolve_agent_model", side_effect=AssertionError("should fail fast")
            ):
                for bad in (123, "extreme", ""):
                    err = client.post(
                        "/api/chat",
                        json={"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "stream": False, "think": bad},
                    )
                    assert err.status_code == 400


def test_context_budget_forwards_string_reasoning_effort(tmp_path: Path):
    model_path = _write_gguf(tmp_path / "gpt-oss.gguf", GPT_OSS_TEMPLATE)
    cfg = _make_config(tmp_path, [_model("gpt-oss", model_path, 18080)])
    app = create_app(cfg)
    calls: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}})
        data = json.loads(request.content)
        calls.append((request.url.path, data))
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "formatted"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def _mock_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    with TestClient(app) as client:
        class _FakeServer:
            is_running = True
            ready = True
            plan = type("Plan", (), {"backend_url": "http://127.0.0.1:18080"})()

            async def astop(self) -> None:
                return None

        app.state.router._servers["gpt-oss"] = _FakeServer()
        with patch("arc_llama.api.context_budget.httpx.AsyncClient", _mock_async_client):
            res = client.post(
                "/v1/chat/budget",
                json={
                    "model": "gpt-oss",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "low",
                },
            )
            assert res.status_code == 200
            assert res.json()["exact"] is True
            applied = next(data for path, data in calls if path == "/apply-template")
            assert applied["reasoning_effort"] == "low"

            calls.clear()
            res2 = client.post(
                "/v1/chat/budget",
                json={
                    "model": "gpt-oss",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": 42,
                },
            )
            assert res2.status_code == 200
            applied2 = next(data for path, data in calls if path == "/apply-template")
            assert "reasoning_effort" not in applied2
