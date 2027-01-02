"""Regression tests for B-Line exact token counting and budget translation (BL05)."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from test_server import FakeRouter, FakeUpstreamManager

from arc_llama.config import Config

TOKEN = "bline-count-token"


def _strict_bline_app(monkeypatch: pytest.MonkeyPatch):
    import arc_llama.api.context_budget as budget_mod
    import arc_llama.server as server_mod

    state: dict[str, Any] = {
        "max_model_len": 32768,
        "models_status": 200,
        "count_status": 200,
        "override_count": None,
        "calls": [],
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization")
        body = json.loads(request.content) if request.content else None
        state["calls"].append((request.method, request.url.path, auth, body))
        if auth != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": {"message": "unauthorized"}})
        if request.url.path == "/v1/models":
            if state["models_status"] != 200:
                return httpx.Response(state["models_status"], json={"error": "boom"})
            item: dict[str, Any] = {"id": "qwen4"}
            if state["max_model_len"] is not None:
                item["max_model_len"] = state["max_model_len"]
            return httpx.Response(200, json={"data": [item]})
        if request.url.path == "/v1/messages/count_tokens":
            if state["count_status"] != 200:
                return httpx.Response(state["count_status"], json={"error": "count failed"})
            if state["override_count"] is not None:
                return httpx.Response(200, json={"input_tokens": state["override_count"]})
            assert isinstance(body, dict)
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                return httpx.Response(400, json={"error": "messages required"})
            if msgs[0].get("role") != "user":
                return httpx.Response(400, json={"error": "first message must be user"})
            if msgs[-1].get("role") != "user":
                return httpx.Response(400, json={"error": "conversation must end with user"})
            prev_role = None
            for msg in msgs:
                role = msg.get("role")
                if role not in ("user", "assistant"):
                    return httpx.Response(400, json={"error": f"disallowed role {role!r}"})
                if role == prev_role:
                    return httpx.Response(400, json={"error": "consecutive same-role messages"})
                prev_role = role
            tools = body.get("tools")
            if tools is not None:
                if not isinstance(tools, list):
                    return httpx.Response(400, json={"error": "tools must be list"})
                for tool in tools:
                    if (
                        not isinstance(tool, dict)
                        or "function" in tool
                        or not isinstance(tool.get("name"), str)
                        or not isinstance(tool.get("description"), str)
                        or not isinstance(tool.get("input_schema"), dict)
                    ):
                        return httpx.Response(400, json={"error": "invalid tool schema"})
            # Deterministic count reflecting system, messages, tools, and thinking.
            tokens = len(json.dumps(msgs)) // 4
            if body.get("system"):
                tokens += len(body["system"]) // 4
            if tools:
                tokens += 50 * len(tools)
            thinking = body.get("thinking")
            if isinstance(thinking, dict) and thinking.get("type") == "disabled":
                tokens -= 10
            elif isinstance(thinking, dict) and thinking.get("type") == "enabled":
                tokens += 20
            output_cfg = body.get("output_config")
            if isinstance(output_cfg, dict) and output_cfg.get("effort") == "low":
                tokens += 5
            return httpx.Response(200, json={"input_tokens": max(1, tokens)})
        return httpx.Response(404)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        budget_mod,
        "httpx",
        SimpleNamespace(
            AsyncClient=lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
            HTTPError=httpx.HTTPError,
        ),
    )

    class _BLineRouter(FakeRouter):
        def __init__(self, cfg: Config, *_args: Any, **_kwargs: Any) -> None:
            super().__init__(cfg)
            self.model.name = "qwen4"
            self.model.engine = "bline"
            self.model.recipe = {}
            self._servers = {
                "qwen4": SimpleNamespace(
                    is_running=True,
                    ready=True,
                    plan=SimpleNamespace(
                        backend_url="http://127.0.0.1:18990",
                        auth_token=TOKEN,
                    ),
                )
            }

    monkeypatch.setattr(server_mod, "Router", _BLineRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config()
    cfg.tune.auto = False
    return server_mod.create_app(cfg, plugins=[]), state


def test_bline_exact_budget_empty_box_and_quiet_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    app, state = _strict_bline_app(monkeypatch)
    with TestClient(app) as client:
        # 1. Normal chat turn returns exact count + max_model_len + Bearer auth.
        caplog.set_level(logging.INFO)
        resp = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Hello B-Line"},
                ],
                "max_tokens": 1024,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["exact"] is True
        assert data["context_tokens"] == 32768
        assert data["reserved_tokens"] == 1024
        assert data["total_tokens"] == data["prompt_tokens"] + 1024
        assert data["over_budget"] is False
        assert [(m, p) for m, p, _a, _b in state["calls"]] == [
            ("GET", "/v1/models"),
            ("POST", "/v1/messages/count_tokens"),
        ]
        assert all(a == f"Bearer {TOKEN}" for _m, _p, a, _b in state["calls"])
        assert not [r for r in caplog.records if r.name == "httpx"]

        # 2. Empty composer box ending with assistant reply pads an empty user turn.
        caplog.clear()
        caplog.set_level(logging.DEBUG)
        state["calls"].clear()
        empty_box = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                ],
                "max_tokens": 512,
            },
        ).json()
        assert empty_box["exact"] is True
        sent_msgs = state["calls"][1][3]["messages"]
        assert sent_msgs[-1] == {"role": "user", "content": ""}
        assert any("/v1/messages/count_tokens" in r.getMessage() for r in caplog.records if r.name == "httpx")

        # 3. over_budget flips True when total exceeds max_model_len.
        over = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 32768,
            },
        ).json()
        assert over["exact"] is True
        assert over["over_budget"] is True


def test_bline_work_tools_multiturn_tool_results_and_thinking_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, state = _strict_bline_app(monkeypatch)
    with TestClient(app) as client:
        # Built-in Work mode translates OpenAI TOOLS.definitions into Anthropic tool schema.
        work = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [],
                "max_tokens": 1024,
                "work": {"task": "Fix tests", "history": [], "root": "/proj", "harness": "builtin"},
            },
        ).json()
        assert work["exact"] is True
        sent_tools = state["calls"][1][3]["tools"]
        assert sent_tools and all(
            {"name", "description", "input_schema"} <= set(t) and "function" not in t
            for t in sent_tools
        )

        # Multi-turn assistant tool_calls + multiple role=tool results merge into one user message.
        state["calls"].clear()
        multi = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Inspect files"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            },
                            {
                                "id": "c2",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": "not-json"},
                            },
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
                    {"role": "tool", "tool_call_id": "c2", "content": "print(2)"},
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        },
                    }
                ],
                "tool_choice": {"type": "function", "function": {"name": "read_file"}},
                "max_tokens": 256,
            },
        ).json()
        assert multi["exact"] is True
        sent = state["calls"][1][3]
        assert sent["system"] == "sys"
        assert sent["tool_choice"] == {"type": "tool", "name": "read_file"}
        assert sent["messages"][1]["role"] == "assistant"
        assert sent["messages"][1]["content"][0]["input"] == {"path": "a.py"}
        assert sent["messages"][1]["content"][1]["input"] == {}
        assert sent["messages"][2]["role"] == "user"
        assert len(sent["messages"][2]["content"]) == 2
        assert all(b["type"] == "tool_result" for b in sent["messages"][2]["content"])

        # Thinking on/off/effort flags forward cleanly and affect the count consistently.
        base = client.post(
            "/v1/chat/budget",
            json={"model": "qwen4", "messages": [{"role": "user", "content": "Think"}], "max_tokens": 128},
        ).json()
        off = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Think"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 128,
            },
        ).json()
        on = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Think"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "max_tokens": 128,
            },
        ).json()
        low = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Think"}],
                "reasoning_effort": "low",
                "max_tokens": 128,
            },
        ).json()
        none_effort = client.post(
            "/v1/chat/budget",
            json={
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Think"}],
                "reasoning_effort": "none",
                "max_tokens": 128,
            },
        ).json()
        assert off["prompt_tokens"] < base["prompt_tokens"] < on["prompt_tokens"]
        assert low["prompt_tokens"] == base["prompt_tokens"] + 5
        assert none_effort["prompt_tokens"] == off["prompt_tokens"]


@pytest.mark.parametrize(
    "mode", ["unloaded", "missing_max_len", "models_500", "count_400", "bool_count", "image"]
)
def test_bline_budget_fallbacks_stay_estimated_and_never_load(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    app, state = _strict_bline_app(monkeypatch)
    with TestClient(app) as client:
        messages: list[dict[str, Any]] = [{"role": "user", "content": "hello"}]
        if mode == "unloaded":
            app.state.router._servers["qwen4"] = SimpleNamespace(is_running=False, ready=False)
        elif mode == "missing_max_len":
            state["max_model_len"] = None
        elif mode == "models_500":
            state["models_status"] = 500
        elif mode == "count_400":
            state["count_status"] = 400
        elif mode == "bool_count":
            state["override_count"] = True
        elif mode == "image":
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}],
                }
            ]

        async def forbidden(*_args: object, **_kwargs: object) -> None:
            pytest.fail("counting must never start B-Line")

        monkeypatch.setattr(app.state.router, "ensure_active", forbidden)
        res = client.post(
            "/v1/chat/budget",
            json={"model": "qwen4", "messages": messages, "max_tokens": 128},
        ).json()
        assert res["exact"] is False
        assert res["prompt_tokens"] > 0
        assert app.state.router.inflight == 0
        assert app.state.resources.active_leases == {}
        if mode in ("unloaded", "image"):
            assert state["calls"] == []


def test_bl05_r1_multimodel_validation_and_message_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arc_llama.api.context_budget as budget_mod
    import arc_llama.server as server_mod

    # 1. Pure payload edge cases: consecutive roles, leading assistant, mid-conversation system/developer,
    # mixed OpenAI+Anthropic tools, empty Anthropic tool name dropped, tool_choice gated on tools,
    # Anthropic tool_choice supported, disabled thinking suppresses output_config.effort, non-dict JSON args.
    payload = budget_mod._to_anthropic_count_payload(
        "qwen4",
        {
            "messages": [
                {"role": "assistant", "content": "Opening assistant turn"},
                {"role": "system", "content": "sys1"},
                {"role": "user", "content": "u1"},
                {"role": "developer", "content": "dev1"},
                {"role": "user", "content": "u2"},
                {
                    "role": "assistant",
                    "content": "a1",
                    "tool_calls": [
                        {
                            "id": "x1",
                            "type": "function",
                            "function": {"name": "read", "arguments": "[1,2]"},
                        }
                    ],
                },
                {"role": "assistant", "content": "a2"},
            ],
            "tools": [
                {"name": "", "description": "bad", "input_schema": {"type": "object"}},
                {"name": "anth", "description": "ok", "input_schema": {"type": "object"}},
                {
                    "type": "function",
                    "function": {"name": "oai", "description": "ok", "parameters": {"type": "object"}},
                },
            ],
            "tool_choice": {"type": "tool", "name": "anth"},
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "low",
        },
    )
    assert payload["system"] == "sys1\n\ndev1"
    assert payload["messages"][0] == {"role": "user", "content": ""}
    assert payload["messages"][1] == {"role": "assistant", "content": "Opening assistant turn"}
    assert payload["messages"][2]["role"] == "user"
    assert len(payload["messages"][2]["content"]) == 2
    assert payload["messages"][3]["role"] == "assistant"
    assert payload["messages"][3]["content"][1]["input"] == {}
    assert payload["messages"][-1] == {"role": "user", "content": ""}
    assert [t["name"] for t in payload["tools"]] == ["anth", "oai"]
    assert payload["tool_choice"] == {"type": "tool", "name": "anth"}
    assert payload["thinking"] == {"type": "disabled"}
    assert "output_config" not in payload

    no_tools_payload = budget_mod._to_anthropic_count_payload(
        "qwen4",
        {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "auto"},
    )
    assert "tools" not in no_tools_payload
    assert "tool_choice" not in no_tools_payload

    # 2. Multi-model /v1/models never borrows another model's max_model_len or id;
    # invalid max_model_len and negative input_tokens fall back; input_tokens=0 succeeds;
    # model_inflight returns empty.
    responses: dict[str, Any] = {
        "models": {
            "data": [
                {"id": "qwen4"},
                {"id": "other-model", "max_model_len": 65536},
            ]
        },
        "input_tokens": 0,
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=responses["models"])
        if request.url.path == "/v1/messages/count_tokens":
            return httpx.Response(200, json={"input_tokens": responses["input_tokens"]})
        return httpx.Response(404)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        budget_mod,
        "httpx",
        SimpleNamespace(
            AsyncClient=lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
            HTTPError=httpx.HTTPError,
        ),
    )

    class _BLineRouter(FakeRouter):
        def __init__(self, cfg: Config, *_args: Any, **_kwargs: Any) -> None:
            super().__init__(cfg)
            self.model.name = "qwen4"
            self.model.engine = "bline"
            self.model.recipe = {}
            self._servers = {
                "qwen4": SimpleNamespace(
                    is_running=True,
                    ready=True,
                    plan=SimpleNamespace(backend_url="http://127.0.0.1:18990", auth_token=TOKEN),
                )
            }

    monkeypatch.setattr(server_mod, "Router", _BLineRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = Config()
    cfg.tune.auto = False
    app = server_mod.create_app(cfg, plugins=[])
    with TestClient(app) as client:
        req = {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}
        # Matching entry lacks max_model_len -> must NOT borrow other-model's 65536.
        assert client.post("/v1/chat/budget", json=req).json()["exact"] is False

        for bad_len in (True, 0, -100, "32768"):
            responses["models"] = {"data": [{"id": "qwen4", "max_model_len": bad_len}]}
            assert client.post("/v1/chat/budget", json=req).json()["exact"] is False

        responses["models"] = {"data": [{"id": "qwen4", "max_model_len": 16384}]}
        responses["input_tokens"] = -1
        assert client.post("/v1/chat/budget", json=req).json()["exact"] is False

        responses["input_tokens"] = 0
        ok = client.post("/v1/chat/budget", json=req).json()
        assert ok["exact"] is True
        assert ok["prompt_tokens"] == 0
        assert ok["context_tokens"] == 16384
        assert app.state.router.model_inflight == {}
