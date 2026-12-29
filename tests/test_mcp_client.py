"""Tests for MCP client manager."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import arc_llama.agent.mcp_client as mcp_mod
from arc_llama.agent.mcp_client import MCPClientManager, MCPServerConfig
from arc_llama.agent.tools import TOOLS


@pytest.mark.asyncio
async def test_mcp_manager_records_error_without_optional_dependency(monkeypatch) -> None:
    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", False)
    monkeypatch.setattr(mcp_mod, "_MCP_IMPORT_ERROR", ImportError("missing mcp"), raising=False)
    manager = MCPClientManager([MCPServerConfig(name="test", command="echo")])
    await manager.start()
    status = manager.status()
    assert len(status) == 1
    assert status[0]["status"] == "error"
    assert "mcp" in (status[0]["error"] or "").lower()
    assert status[0]["tools"] == []


@pytest.mark.asyncio
async def test_failed_mcp_initialization_unwinds_session_and_stdio(monkeypatch) -> None:
    import asyncio

    events: list[tuple[str, object]] = []

    class Stdio:
        async def __aenter__(self):
            events.append(("stdio_enter", asyncio.current_task()))
            return "read", "write"

        async def __aexit__(self, *args):
            events.append(("stdio_exit", asyncio.current_task()))

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            events.append(("session_enter", asyncio.current_task()))
            return self

        async def initialize(self):
            raise RuntimeError("handshake failed")

        async def __aexit__(self, *args):
            events.append(("session_exit", asyncio.current_task()))

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", lambda _params: Stdio(), raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", Session, raising=False)
    manager = MCPClientManager([MCPServerConfig(name="test", command="unused")])
    await manager.start()
    assert [name for name, _ in events] == ["stdio_enter", "session_enter", "session_exit", "stdio_exit"]
    assert len({task for _, task in events}) == 1
    assert manager._sessions == []
    assert manager._clients == []
    status = manager.status()
    assert status[0]["status"] == "error"
    assert status[0]["error"] == "handshake failed"


# ---------------------------------------------------------------------------
# Discovery and results against a scripted session (cases from a public MCP
# conformance study: pagination, tool errors, non-text content, names).
# ---------------------------------------------------------------------------

def _tool(name):
    return SimpleNamespace(name=name, description=f"synthetic {name}", inputSchema={"type": "object", "properties": {}})


def _install_session(monkeypatch, pages, call_result=None, calls=None):
    class Stdio:
        async def __aenter__(self):
            return "read", "write"

        async def __aexit__(self, *args):
            pass

    class Session:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            assert self.kwargs.get("read_timeout_seconds"), "requests must be bounded"

        async def list_tools(self, cursor=None):
            return pages[cursor]

        async def call_tool(self, name, arguments=None, read_timeout_seconds=None):
            if calls is not None:
                calls.append((name, read_timeout_seconds))
            return call_result

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", lambda _params: Stdio(), raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", Session, raising=False)


@pytest.mark.asyncio
async def test_all_pages_of_tools_are_registered_and_cursor_loops_stop(monkeypatch) -> None:
    pages = {
        None: SimpleNamespace(tools=[_tool("a"), _tool("b")], nextCursor="c1"),
        "c1": SimpleNamespace(tools=[_tool("c"), _tool("d")], nextCursor="c2"),
        "c2": SimpleNamespace(tools=[_tool("e")], nextCursor="c1"),  # repeats: stop instead of looping forever
    }
    _install_session(monkeypatch, pages)
    manager = MCPClientManager([MCPServerConfig(name="pg", command="unused")])
    await manager.start()
    try:
        assert sorted(manager._registered_tools) == [f"mcp_pg_{n}" for n in "abcde"]
    finally:
        await manager.stop()
    assert TOOLS.get("mcp_pg_a") is None


@pytest.mark.asyncio
async def test_duplicate_and_empty_tool_names_are_skipped(monkeypatch) -> None:
    pages = {None: SimpleNamespace(tools=[_tool("same"), _tool("same"), _tool("")], nextCursor=None)}
    _install_session(monkeypatch, pages)
    manager = MCPClientManager([MCPServerConfig(name="dup", command="unused")])
    await manager.start()
    try:
        assert manager._registered_tools == ["mcp_dup_same"]
    finally:
        await manager.stop()


@pytest.mark.asyncio
async def test_tool_errors_stay_errors_and_binary_content_is_summarised(monkeypatch) -> None:
    calls: list = []
    result = SimpleNamespace(
        isError=True,
        structuredContent=None,
        content=[
            SimpleNamespace(type="text", text="disk full"),
            SimpleNamespace(type="image", data="iVBORw0KGgo=", mimeType="image/png", text=None),
            SimpleNamespace(type="audio", data="UklGRgAAAAA=", mimeType="audio/wav", text=None),
        ],
    )
    _install_session(monkeypatch, {None: SimpleNamespace(tools=[_tool("t")], nextCursor=None)}, result, calls)
    manager = MCPClientManager([MCPServerConfig(name="res", command="unused")])
    await manager.start()
    try:
        out = await TOOLS.get("mcp_res_t").handler({}, None)
    finally:
        await manager.stop()
    assert out.error is True
    assert out.content.splitlines()[0] == "disk full"
    assert "[audio audio/wav" in out.content and "UklGR" not in out.content
    assert out.images == ("data:image/png;base64,iVBORw0KGgo=",)
    assert calls and calls[0][1] == mcp_mod.CALL_TIMEOUT


@pytest.mark.asyncio
async def test_structured_only_result_is_returned_as_json(monkeypatch) -> None:
    result = SimpleNamespace(isError=False, structuredContent={"total": 3}, content=[])
    _install_session(monkeypatch, {None: SimpleNamespace(tools=[_tool("s")], nextCursor=None)}, result)
    manager = MCPClientManager([MCPServerConfig(name="st", command="unused")])
    await manager.start()
    try:
        out = await TOOLS.get("mcp_st_s").handler({}, None)
    finally:
        await manager.stop()
    assert out.error is False and '"total": 3' in out.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,structured,duplicated",
    [
        ("echo:hi", {"result": "echo:hi"}, False),  # FastMCP wraps a str return value
        ("3", {"result": 3}, False),  # ... and a number
        ('{"a": 1}', {"a": 1}, False),  # object returned as JSON text
        ("summary only", {"total": 3}, True),  # different data: keep both
        ("echo:hi", {"result": "other"}, True),
    ],
)
async def test_structured_content_already_in_text_is_not_sent_twice(monkeypatch, text, structured, duplicated) -> None:
    result = SimpleNamespace(isError=False, structuredContent=structured,
                             content=[SimpleNamespace(type="text", text=text)])
    _install_session(monkeypatch, {None: SimpleNamespace(tools=[_tool("w")], nextCursor=None)}, result)
    manager = MCPClientManager([MCPServerConfig(name="wrap", command="unused")])
    await manager.start()
    try:
        out = await TOOLS.get("mcp_wrap_w").handler({}, None)
    finally:
        await manager.stop()
    assert out.content.startswith(text)
    assert (out.content != text) is duplicated


@pytest.mark.asyncio
async def test_bad_and_good_server_isolate_failures_and_retry(monkeypatch) -> None:
    attempts = {"bad": 0}

    class Stdio:
        def __init__(self, params):
            self.params = params

        async def __aenter__(self):
            if self.params["command"] == "bad":
                attempts["bad"] += 1
                if attempts["bad"] == 1:
                    raise FileNotFoundError("command not found: bad")
            return self.params["command"], "write"

        async def __aexit__(self, *args):
            pass

    class Session:
        def __init__(self, read, *args, **kwargs):
            self.kind = read

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def initialize(self):
            pass

        async def list_tools(self, cursor=None):
            return SimpleNamespace(tools=[_tool("ping")], nextCursor=None)

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", Stdio, raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", Session, raising=False)

    manager = MCPClientManager([
        MCPServerConfig(name="bad", command="bad", env={"API_KEY": "secret"}),
        MCPServerConfig(name="good", command="good"),
    ])
    await manager.start()
    try:
        by_name = {s["name"]: s for s in manager.status()}
        assert by_name["good"]["status"] == "ready"
        assert by_name["good"]["tools"] == ["mcp_good_ping"]
        assert TOOLS.get("mcp_good_ping") is not None
        assert by_name["bad"]["status"] == "error"
        assert "command not found: bad" in (by_name["bad"]["error"] or "")
        assert "env" not in by_name["bad"]

        retried = await manager.retry("bad", wait=True)
        assert retried["status"] == "ready"
        assert retried["error"] is None
        assert retried["tools"] == ["mcp_bad_ping"]
        assert TOOLS.get("mcp_bad_ping") is not None
    finally:
        await manager.stop()
    assert TOOLS.get("mcp_good_ping") is None
    assert TOOLS.get("mcp_bad_ping") is None


@pytest.mark.asyncio
async def test_closing_during_slow_start_unwinds_in_owner_task_without_error(monkeypatch) -> None:
    import asyncio

    entered = asyncio.Event()
    events: list[tuple[str, object]] = []

    class Stdio:
        async def __aenter__(self):
            events.append(("stdio_enter", asyncio.current_task()))
            return "read", "write"

        async def __aexit__(self, *args):
            events.append(("stdio_exit", asyncio.current_task()))

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            events.append(("session_enter", asyncio.current_task()))
            return self

        async def initialize(self):
            entered.set()
            await asyncio.Event().wait()

        async def __aexit__(self, *args):
            events.append(("session_exit", asyncio.current_task()))

    monkeypatch.setattr(mcp_mod, "_MCP_AVAILABLE", True)
    monkeypatch.setattr(mcp_mod, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(mcp_mod, "stdio_client", lambda _params: Stdio(), raising=False)
    monkeypatch.setattr(mcp_mod, "ClientSession", Session, raising=False)

    manager = MCPClientManager([MCPServerConfig(name="slow", command="unused")])
    manager.start_background()
    await asyncio.wait_for(entered.wait(), 5)
    assert manager.status()[0]["status"] == "starting"
    await asyncio.wait_for(manager.stop(), 5)
    assert [name for name, _ in events] == ["stdio_enter", "session_enter", "session_exit", "stdio_exit"]
    assert len({task for _, task in events}) == 1
    assert manager.status()[0]["status"] == "stopped"
    assert manager.status()[0]["error"] is None
    assert manager._sessions == []
    assert manager._clients == []
