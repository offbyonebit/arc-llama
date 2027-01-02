"""Tests for MD08 chat-template capability detection, caching, /props override, and UI info."""

from __future__ import annotations

import threading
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
from arc_llama.gguf_meta import (
    _MAX_CHAT_TEMPLATE_BYTES,
    detect_template_capabilities,
    read_chat_template,
    read_chat_template_checked,
)
from arc_llama.launcher import LaunchPlan, LlamaServer
from arc_llama.server import create_app, model_capabilities
from arc_llama.template_caps import TemplateCapsCache, stat_key

# Representative multi-line templates modelled on the six families named in MD08.
QWEN_TEMPLATE = """{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\\n\\n' }}
    {%- endif %}
    {{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n<tools>' }}
    {%- for tool in tools %}
        {{- '\\n' + (tool | tojson) }}
    {%- endfor %}
    {{- '\\n</tools><|im_end|>\\n' }}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == 'assistant' %}
        {{- '<|im_start|>assistant\\n' }}
        {%- if message.reasoning_content %}
            {{- '<think>\\n' + message.reasoning_content + '\\n</think>\\n\\n' }}
        {%- endif %}
        {{- message.content or '' }}
        {%- for tool_call in message.tool_calls or [] %}
            {{- '\\n<tool_call>\\n' + (tool_call.function | tojson) + '\\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\\n' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}
{%- endif %}"""

GEMMA4_TEMPLATE = """{{- bos_token }}
{%- if enable_thinking is defined and enable_thinking %}
    {{- '<|turn>system\\n<|think|>\\n<turn|>\\n' }}
{%- endif %}
{%- if tools %}
    {%- for tool in tools %}
        {{- '<|tool>declaration:' + tool['function']['name'] + '{description:' + tool['function']['description'] + '}<tool|>' }}
    {%- endfor %}
{%- endif %}
{%- for message in messages %}
    {{- '<|turn>' + message['role'] + '\\n' }}
    {%- if message['thinking'] %}
        {{- '<|channel>thought\\n' + message['thinking'] + '<channel|>' }}
    {%- endif %}
    {{- message['content'] or '' + '<turn|>\\n' }}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|turn>model\\n' }}
{%- endif %}"""

GEMMA2_TEMPLATE = """{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}
{% for message in messages %}
    {% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate') }}{% endif %}
    {% set role = 'model' if message['role'] == 'assistant' else message['role'] %}
    <start_of_turn>{{ role }}
{{ message['content'] | trim }}<end_of_turn>
{% endfor %}
{% if add_generation_prompt %}<start_of_turn>model
{% endif %}"""

GPT_OSS_TEMPLATE = """{{- '<|start|>system<|message|>You are a helpful assistant.\\n' }}
{%- if reasoning_effort is defined %}
    {{- 'Reasoning: ' + reasoning_effort + '\\n' }}
{%- endif %}
{%- if tools %}
    {{- '# Tools\\n\\n## functions\\nnamespace functions {\\n' }}
    {%- for tool in tools %}
        {{- 'type ' + tool.name + ' = (_: any) => any;\\n' }}
    {%- endfor %}
    {{- '} // namespace functions\\n' }}
{%- endif %}
{{- '<|end|>' }}
{%- for message in messages %}
    {{- '<|start|>' + message.role }}
    {%- if message.thinking %}
        {{- '<|channel|>analysis<|message|>' + message.thinking + '<|end|><|start|>assistant' }}
    {%- endif %}
    {{- '<|channel|>final<|message|>' + (message.content or '') + '<|end|>' }}
{%- endfor %}"""

LLAMA3_TEMPLATE = """{{- bos_token }}
{%- if custom_tools is defined %}
    {%- set tools = custom_tools %}
{%- endif %}
{%- if not date_string is defined %}{%- set date_string = '26 Jul 2024' %}{%- endif %}
{{- '<|start_header_id|>system<|end_header_id|>\\n\\nCutting Knowledge Date: December 2023\\nToday Date: ' + date_string + '\\n' }}
{%- if builtin_tools or tools %}
    {{- 'Environment: ipython\\n' }}
{%- endif %}
{{- '<|eot_id|>' }}
{%- for message in messages %}
    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' }}
    {%- if message.tool_calls %}
        {{- '<|python_tag|>' + (message.tool_calls[0].function | tojson) }}
    {%- else %}
        {{- message['content'] | trim }}
    {%- endif %}
    {{- '<|eot_id|>' }}
{%- endfor %}"""

MISTRAL_TEMPLATE = """{{- bos_token }}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content'] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if tools is defined and tools %}
    {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
{%- endif %}
{%- for message in loop_messages %}
    {%- if message['role'] == 'user' %}
        {{- '[INST]' + message['content'] + '[/INST]' }}
    {%- elif message['role'] == 'assistant' %}
        {%- if message['tool_calls'] %}
            {{- '[TOOL_CALLS]' + (message['tool_calls'] | tojson) }}
        {%- else %}
            {{- message['content'] + eos_token }}
        {%- endif %}
    {%- elif message['role'] == 'tool' %}
        {{- '[TOOL_RESULTS]' + message['content'] + '[/TOOL_RESULTS]' }}
    {%- endif %}
{%- endfor %}"""

PLAIN_CHATML = """{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

PROSE_NO_TOOLS_TEMPLATE = """{% for message in messages %}
<|im_start|>{{ message.role }}
If tools are unavailable, answer directly. Notice: declaration: plain text example.
{{ message.content }}<|im_end|>
{% endfor %}"""

ELIF_TOOLS_TEMPLATE = """{%- if messages[0].role == 'system' %}system{%- elif tools %}{% for t in tools %}{{ t.name }}{% endfor %}{%- endif %}"""

BRACKET_THINKING_TEMPLATE = """{%- for message in messages %}{% if message["thinking"] %}{{ message["thinking"] }}{% endif %}{{ message['content'] }}{% endfor %}"""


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
        (PROSE_NO_TOOLS_TEMPLATE, (False, False)),
        (ELIF_TOOLS_TEMPLATE, (True, False)),
        (BRACKET_THINKING_TEMPLATE, (False, True)),
        ("{% if messages[0].role == 'system' and tools %}ok{% endif %}", (True, False)),
        ("{{ tools | tojson }}", (True, False)),
        ("<|channel|>thought\nreasoning", (False, True)),
        ("", (False, False)),
        (None, (False, False)),
    ],
)
def test_detect_template_capabilities_six_families(
    template: str | None, expected: tuple[bool, bool]
) -> None:
    assert detect_template_capabilities(template) == expected


def test_detect_template_capabilities_linear_on_repeated_braces() -> None:
    t0 = time.monotonic()
    for payload in (
        "{" * 8000,
        "{{" * 4000,
        "{%" * 4000,
        "{%- " * 4000,
        "{% if" + " " * 16000 + "x",
        "{% if (" + " " * 16000 + "x",
        "{% and" + " " * 16000 + "x",
        "{% or" + " " * 16000 + "x",
        "a" * 200000,
    ):
        assert detect_template_capabilities(payload) == (False, False)
    assert detect_template_capabilities("{% if (tools) %}ok{% endif %}") == (True, False)
    assert detect_template_capabilities("{% if foo and (not tools) %}ok{% endif %}") == (True, False)
    assert (time.monotonic() - t0) < 0.5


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
    assert read_chat_template_checked(model_path) == (True, QWEN_TEMPLATE)
    assert read_chat_template_checked(plain_path) == (True, None)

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


def test_read_failure_not_persisted_and_utf8_cap(tmp_path: Path, monkeypatch) -> None:
    import arc_llama.gguf_meta as gm_mod

    state_dir = tmp_path / "state"
    model_path = _write_gguf_with_template(tmp_path / "transient.gguf", QWEN_TEMPLATE)
    cache = TemplateCapsCache(state_dir)

    # Transient reader error must return (False, None), avoid permanent caching, and not persist.
    def _boom(_p):
        raise OSError("transient read error")

    monkeypatch.setattr(gm_mod, "_read_gguf_light", _boom)
    monkeypatch.setattr(gm_mod, "_gguf_reader", _boom)
    assert read_chat_template_checked(model_path) == (False, None)
    cache._probe_and_record(str(model_path))
    assert cache.get_cached(model_path) is None
    assert not (state_dir / "template-caps.json").exists()

    # Transient chat_template field read error must also retry uncached once recovered.
    monkeypatch.undo()
    field_model = _write_gguf_with_template(tmp_path / "field_err.gguf", QWEN_TEMPLATE)
    orig_light = gm_mod._read_gguf_light
    fail_once = True

    class _BadTplReader:
        def __init__(self, inner) -> None:
            self._inner = inner

        def get_field(self, key: str):
            field = self._inner.get_field(key)
            if fail_once and key == "tokenizer.chat_template" and field is not None:
                return type(
                    "_BadField",
                    (),
                    {"contents": lambda _self: (_ for _ in ()).throw(ValueError("bad tpl"))},
                )()
            return field

    monkeypatch.setattr(gm_mod, "_read_gguf_light", lambda p: _BadTplReader(orig_light(p)))
    assert read_chat_template_checked(field_model) == (False, None)
    fail_once = False
    assert read_chat_template_checked(field_model) == (True, QWEN_TEMPLATE)
    monkeypatch.undo()

    # Restore readers and verify the failed read was not stuck in _read_gguf_meta_cached.
    assert read_chat_template_checked(model_path) == (True, QWEN_TEMPLATE)
    cache._probe_and_record(str(model_path))
    assert cache.get_cached(model_path) == (True, True)

    # UTF-8 byte cap keeps valid encoding without exceeding _MAX_CHAT_TEMPLATE_BYTES.
    huge_tpl = ("é" * (_MAX_CHAT_TEMPLATE_BYTES // 2 + 100)) + "{% if tools %}{% endif %}"
    truncated = gm_mod._truncate_utf8_bytes(huge_tpl)
    assert len(truncated.encode("utf-8")) <= _MAX_CHAT_TEMPLATE_BYTES
    assert detect_template_capabilities(huge_tpl) == (False, False)


def test_toctou_uses_pre_read_stat_key(tmp_path: Path, monkeypatch) -> None:
    import os

    state_dir = tmp_path / "state"
    model_path = _write_gguf_with_template(tmp_path / "swap.gguf", QWEN_TEMPLATE)
    cache = TemplateCapsCache(state_dir)
    old_stat = stat_key(model_path)
    assert old_stat is not None

    def _swap_during_read(p):
        _write_gguf_with_template(Path(p), PLAIN_CHATML)
        st = Path(p).stat()
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        return True, QWEN_TEMPLATE

    monkeypatch.setattr("arc_llama.template_caps.read_chat_template_checked", _swap_during_read)
    cache._probe_and_record(str(model_path))
    # New file stat must not inherit the old file's template capabilities.
    assert cache.get_cached(model_path) is None


async def test_probe_runtime_caps_reads_props_and_clears_on_stop() -> None:
    plan = LaunchPlan(
        argv=["llama-server"],
        env={},
        backend_url="http://127.0.0.1:18099",
        auth_token="tok",
    )
    srv = LlamaServer(plan, name="test-srv")
    class _FakeProc:
        pid = 12345

        def __init__(self) -> None:
            self.stopped = False

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self) -> None:
            self.stopped = True

        def kill(self) -> None:
            self.stopped = True

        def wait(self, timeout: float | None = None) -> int:
            self.stopped = True
            return 0

    srv.process = _FakeProc()  # type: ignore[assignment]
    srv.ready = True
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
    with patch("arc_llama.launcher.os.killpg", side_effect=lambda *_a: srv.process.terminate()):  # type: ignore[union-attr]
        srv.stop()
    assert srv.runtime_caps is None

    # A late /props response arriving after stop() must not repopulate runtime_caps.
    class _LatePropsClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, headers=None):
            return httpx.Response(
                200,
                json={"chat_template_caps": {"supports_tools": True, "supports_thinking": True}},
            )

    with patch("arc_llama.http_client.async_http_client", lambda *_a, **_kw: _LatePropsClient()):
        await srv.probe_runtime_caps(timeout=0.5)
    assert srv.runtime_caps is None


def test_models_is_non_blocking_and_api_show_and_agent_info_expose_caps(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.gguf_meta as gm_mod
    import arc_llama.server as server_mod
    from arc_llama.upstream import UpstreamModel

    qwen_path = _write_gguf_with_template(tmp_path / "qwen.gguf", QWEN_TEMPLATE)
    plain_path = _write_gguf_with_template(tmp_path / "plain.gguf", PLAIN_CHATML, arch="llama")
    state_dir = tmp_path / "state"

    orig_read = gm_mod.read_chat_template_checked

    release_read = threading.Event()

    def slow_read(path):
        release_read.wait(timeout=2.0)
        return orig_read(path)

    monkeypatch.setattr("arc_llama.template_caps.read_chat_template_checked", slow_read)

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
            return [
                UpstreamModel(
                    id="partial-upstream",
                    upstream_name="up",
                    upstream_url="http://up.test",
                    metadata={"capabilities": ["chat"]},
                ),
                UpstreamModel(
                    id="no-tools-upstream",
                    upstream_name="up",
                    upstream_url="http://up.test",
                    metadata={"capabilities": ["chat"], "tools_supported": False},
                ),
            ]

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
        # /v1/models must return immediately without blocking on the gated template reads.
        try:
            t0 = time.monotonic()
            r_models = client.get("/v1/models")
            elapsed = time.monotonic() - t0
            assert r_models.status_code == 200
            assert elapsed < 1.5, f"/v1/models blocked for {elapsed:.2f}s"
        finally:
            release_read.set()

        # Wait briefly for background refresh (before /api/show) to prove schedule_refresh populates caps.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            listing = {m["id"]: m["metadata"] for m in client.get("/v1/models").json()["data"]}
            if listing["qwen"]["tools_supported"] is True and listing["plain"]["tools_supported"] is False:
                break
            time.sleep(0.05)
        assert listing["qwen"]["tools_supported"] is True
        assert "tools" in listing["qwen"]["capabilities"]
        assert "thinking" in listing["qwen"]["capabilities"]
        assert listing["plain"]["tools_supported"] is False

        # /api/show reads template metadata off-loop and agrees with the cached caps.
        r_show_q = client.post("/api/show", json={"model": "qwen"})
        assert r_show_q.status_code == 200
        assert "tools" in r_show_q.json()["capabilities"]
        assert "thinking" in r_show_q.json()["capabilities"]

        r_show_p = client.post("/api/show", json={"model": "plain"})
        assert r_show_p.status_code == 200
        assert "tools" not in r_show_p.json()["capabilities"]
        assert "thinking" not in r_show_p.json()["capabilities"]

        r_agent = client.get("/v1/agent/info")
        assert r_agent.status_code == 200
        # Only upstreams with explicit tools_supported=False are warned on.
        assert r_agent.json()["no_tools_models"] == ["no-tools-upstream", "plain"]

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

        # Partial runtime_caps (only tools) still falls back to scheduling template refresh for thinking.
        app.state.router._servers["qwen"] = type(
            "_SrvPartial", (), {"is_running": True, "ready": True, "runtime_caps": {"tools": True}}
        )()
        scheduled: list[str] = []
        orig_get_cached = app.state.template_caps.get_cached
        orig_schedule = app.state.template_caps.schedule_refresh
        monkeypatch.setattr(app.state.template_caps, "get_cached", lambda _p: None)
        monkeypatch.setattr(
            app.state.template_caps, "schedule_refresh", lambda paths: scheduled.extend(paths)
        )
        client.get("/v1/models")
        assert str(qwen_path) in scheduled
        monkeypatch.setattr(app.state.template_caps, "get_cached", orig_get_cached)
        monkeypatch.setattr(app.state.template_caps, "schedule_refresh", orig_schedule)
