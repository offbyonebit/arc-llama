"""Token budgets from a resident runtime; counting never loads or evicts a model."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request

_BUDGET_PATHS = {
    "/props",
    "/apply-template",
    "/tokenize",
    "/v1/models",
    "/v1/messages/count_tokens",
    "/v1/chat/completions/input_tokens",
}


class _QuietBudgetRequests(logging.Filter):
    """httpx logs every request at INFO; the UI counts tokens every few seconds."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        path = getattr(args[1], "path", None) if len(args) > 1 else None
        return path not in _BUDGET_PATHS or logging.getLogger("httpx").isEnabledFor(logging.DEBUG)


_QUIET_BUDGET_REQUESTS = _QuietBudgetRequests()


def _positive(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return list(content)
    if isinstance(content, str) and content:
        return [{"type": "text", "text": content}]
    return []


def _to_anthropic_count_payload(model_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Translate OpenAI chat budget input into B-Line's /v1/messages/count_tokens shape."""
    system_parts: list[str] = []
    anthropic_messages: list[dict[str, Any]] = []

    def _append(role: str, content: Any) -> None:
        if anthropic_messages and anthropic_messages[-1]["role"] == role:
            merged = _content_blocks(anthropic_messages[-1]["content"]) + _content_blocks(content)
            anthropic_messages[-1]["content"] = merged if merged else ""
        else:
            anthropic_messages.append({"role": role, "content": content})

    for msg in body.get("messages", []):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            text = _extract_text(msg.get("content"))
            if text:
                system_parts.append(text)
        elif role == "user":
            _append("user", _extract_text(msg.get("content")))
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = _extract_text(msg.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for idx, call in enumerate(tool_calls):
                    if not isinstance(call, dict):
                        continue
                    raw_fn = call.get("function")
                    fn = raw_fn if isinstance(raw_fn, dict) else {}
                    call_id = str(call.get("id") or f"toolu_{idx}")
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict):
                        args = dict(raw_args)
                    elif isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            args = parsed if isinstance(parsed, dict) else {}
                        except ValueError:
                            args = {}
                    else:
                        args = {}
                    blocks.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
            if len(blocks) == 1 and blocks[0]["type"] == "text":
                _append("assistant", blocks[0]["text"])
            else:
                _append("assistant", blocks if blocks else "")
        elif role == "tool":
            _append(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(msg.get("tool_call_id") or "toolu_0"),
                        "content": _extract_text(msg.get("content")),
                    }
                ],
            )

    if not anthropic_messages:
        anthropic_messages.append({"role": "user", "content": ""})
    else:
        if anthropic_messages[0]["role"] != "user":
            anthropic_messages.insert(0, {"role": "user", "content": ""})
        if anthropic_messages[-1]["role"] == "assistant":
            anthropic_messages.append({"role": "user", "content": ""})

    payload: dict[str, Any] = {"model": model_id, "messages": anthropic_messages}
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)

    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        anthropic_tools: list[dict[str, Any]] = []
        for tool in raw_tools:
            if not isinstance(tool, dict):
                continue
            if (
                isinstance(tool.get("name"), str)
                and tool["name"]
                and isinstance(tool.get("input_schema"), dict)
            ):
                anthropic_tools.append(
                    {
                        "name": tool["name"],
                        "description": str(tool.get("description") or ""),
                        "input_schema": tool["input_schema"],
                    }
                )
            elif isinstance(tool.get("function"), dict):
                fn = tool["function"]
                name = fn.get("name")
                if isinstance(name, str) and name:
                    params = fn.get("parameters")
                    anthropic_tools.append(
                        {
                            "name": name,
                            "description": str(fn.get("description") or ""),
                            "input_schema": (
                                params
                                if isinstance(params, dict)
                                else {"type": "object", "properties": {}}
                            ),
                        }
                    )
        if anthropic_tools:
            payload["tools"] = anthropic_tools

    if "tools" in payload:
        raw_choice = body.get("tool_choice")
        if raw_choice == "auto":
            payload["tool_choice"] = {"type": "auto"}
        elif raw_choice == "required":
            payload["tool_choice"] = {"type": "any"}
        elif raw_choice == "none":
            payload["tool_choice"] = {"type": "none"}
        elif isinstance(raw_choice, dict):
            choice_type = raw_choice.get("type")
            if choice_type == "function":
                raw_choice_fn = raw_choice.get("function")
                if (
                    isinstance(raw_choice_fn, dict)
                    and isinstance(raw_choice_fn.get("name"), str)
                    and raw_choice_fn["name"]
                ):
                    payload["tool_choice"] = {"type": "tool", "name": raw_choice_fn["name"]}
            elif choice_type in ("auto", "any", "none"):
                payload["tool_choice"] = {"type": choice_type}
            elif choice_type == "tool" and isinstance(raw_choice.get("name"), str) and raw_choice["name"]:
                payload["tool_choice"] = {"type": "tool", "name": raw_choice["name"]}

    raw_kwargs = body.get("chat_template_kwargs")
    kwargs = raw_kwargs if isinstance(raw_kwargs, dict) else {}
    raw_effort = body.get("reasoning_effort")
    effort = raw_effort if isinstance(raw_effort, str) else None
    if kwargs.get("enable_thinking") is False or effort == "none":
        payload["thinking"] = {"type": "disabled"}
    else:
        if kwargs.get("enable_thinking") is True:
            payload["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        if effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
            payload["output_config"] = {"effort": effort}
    return payload


async def _bline_budget(
    client: httpx.AsyncClient, model: Any, backend: Any, body: dict[str, Any]
) -> tuple[int, int]:
    token = getattr(getattr(backend, "plan", None), "auth_token", None)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = backend.plan.backend_url
    models_resp = await client.get(url + "/v1/models", headers=headers)
    models_resp.raise_for_status()
    data = models_resp.json()
    if not isinstance(data, dict):
        raise ValueError("B-Line /v1/models returned a non-object payload")
    raw_items = data.get("data")
    candidates = [item for item in raw_items if isinstance(item, dict)] if isinstance(raw_items, list) else []
    matching = [item for item in candidates if item.get("id") == model.name]
    search_items = matching if matching else (candidates if len(candidates) == 1 else [])
    ctx: int | None = None
    bline_model_id = str(model.name)
    for item in search_items:
        raw_meta = item.get("meta")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        item_ctx = (
            _positive(item.get("max_model_len"))
            or _positive(meta.get("max_model_len"))
            or _positive(item.get("context_length"))
        )
        if item_ctx is not None:
            ctx = item_ctx
            raw_id = item.get("id")
            if isinstance(raw_id, str) and raw_id.strip():
                bline_model_id = raw_id.strip()
            break
    if ctx is None:
        ctx = _positive(data.get("max_model_len"))
    if ctx is None:
        raise ValueError("B-Line did not report max_model_len")

    count_payload = _to_anthropic_count_payload(bline_model_id, body)
    counted = await client.post(
        url + "/v1/messages/count_tokens", json=count_payload, headers=headers
    )
    counted.raise_for_status()
    count_data = counted.json()
    input_tokens = count_data.get("input_tokens") if isinstance(count_data, dict) else None
    if type(input_tokens) is not int or input_tokens < 0:
        raise ValueError("B-Line did not return input_tokens")
    return input_tokens, ctx


def _estimate(messages: list[dict[str, Any]], tools: Any) -> int:
    # The fallback is explicitly approximate, including multimodal overhead.
    size = 0
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, list):
            size += sum(
                1500 * 4
                if part.get("type") == "image_url"
                else len(str(part.get("text", "")).encode())
                for part in content
                if isinstance(part, dict)
            )
        else:
            size += len(str(content or "").encode())
        size += len(json.dumps(message.get("tool_calls", []), ensure_ascii=False).encode()) + 64
    if tools:
        size += len(json.dumps(tools, ensure_ascii=False).encode())
    return math.ceil(size / 4)


def is_backend_resident(rt: Any, model: Any, backend: Any) -> bool:
    """Return True when *backend* is loaded, ready, current, and not being unloaded."""
    return bool(
        backend is not None
        and backend.is_running
        and backend.ready
        and rt._servers.get(model.name) is backend
        and model.name not in getattr(rt, "_stopping", ())
    )


async def _native_budget(
    request: Request, model: Any, backend: Any, body: dict[str, Any]
) -> tuple[int, int]:
    rt = request.app.state.router
    resources = getattr(request.app.state, "resources", None)

    # Admission prevents counting against a backend being evicted for exclusive work.
    async def count() -> tuple[int, int]:
        if not is_backend_resident(rt, model, backend):
            raise ValueError("not resident")
        rt.inflight += 1
        rt.acquire_model(model.name)
        try:
            from arc_llama.http_client import async_http_client

            async with async_http_client(
                timeout=2.5, follow_redirects=False, httpx_module=httpx
            ) as client:
                if getattr(model, "engine", "llama_cpp") == "bline":
                    return await _bline_budget(client, model, backend, body)
                url = backend.plan.backend_url
                props = await client.get(url + "/props")
                props.raise_for_status()
                ctx = _positive(props.json().get("default_generation_settings", {}).get("n_ctx"))
                if ctx is None:
                    raise ValueError("runtime did not report per-slot context")
                template_payload: dict[str, Any] = {
                    k: body[k]
                    for k in ("messages", "tools", "tool_choice", "chat_template_kwargs")
                    if k in body
                }
                if isinstance(body.get("reasoning_effort"), str):
                    template_payload["reasoning_effort"] = body["reasoning_effort"]
                formatted = await client.post(
                    url + "/apply-template",
                    json=template_payload,
                )
                formatted.raise_for_status()
                prompt = formatted.json().get("prompt")
                if not isinstance(prompt, str):
                    raise ValueError("runtime did not return a template")
                tokenized = await client.post(
                    url + "/tokenize",
                    json={"content": prompt, "add_special": True, "parse_special": True},
                )
                tokenized.raise_for_status()
                tokens = tokenized.json().get("tokens")
                if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
                    raise ValueError("runtime did not return token ids")
                return len(tokens), ctx
        finally:
            rt.inflight -= 1
            rt.release_model(model.name)

    if resources is None:
        return await count()
    async with resources.acquire("context-budget", exclusive=False):
        return await count()


def estimate_input_tokens(body: dict[str, Any]) -> int:
    return _estimate(body.get("messages") or [], body.get("tools"))


def _has_media_parts(messages: list[Any]) -> bool:
    return any(
        isinstance(m, dict)
        and isinstance(m.get("content"), list)
        and any(not isinstance(p, dict) or p.get("type") != "text" for p in m["content"])
        for m in messages
    )


async def _legacy_llama_count(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    remaining_timeout: Any,
) -> int:
    template_payload: dict[str, Any] = {
        k: body[k]
        for k in ("messages", "tools", "tool_choice", "chat_template_kwargs")
        if k in body
    }
    if isinstance(body.get("reasoning_effort"), str):
        template_payload["reasoning_effort"] = body["reasoning_effort"]
    formatted = await client.post(
        url + "/apply-template",
        json=template_payload,
        headers=headers,
        timeout=remaining_timeout(),
    )
    formatted.raise_for_status()
    prompt = formatted.json().get("prompt")
    if not isinstance(prompt, str):
        raise ValueError("runtime did not return a template")
    tokenized = await client.post(
        url + "/tokenize",
        json={"content": prompt, "add_special": True, "parse_special": True},
        headers=headers,
        timeout=remaining_timeout(),
    )
    tokenized.raise_for_status()
    tokens = tokenized.json().get("tokens")
    if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
        raise ValueError("runtime did not return token ids")
    return len(tokens)


async def count_messages_input_tokens(
    request: Request,
    model: Any,
    backend: Any,
    body: dict[str, Any],
    *,
    anthropic_body: dict[str, Any] | None = None,
) -> int:
    """Count input tokens for a translated OpenAI chat payload without loading a model."""
    rt = request.app.state.router
    resources = getattr(request.app.state, "resources", None)
    deadline = time.monotonic() + 2.5

    def _remaining_timeout() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise asyncio.TimeoutError("token count budget expired")
        return min(2.5, remaining)

    async def count() -> int:
        if not is_backend_resident(rt, model, backend):
            raise ValueError("not resident")
        token = getattr(getattr(backend, "plan", None), "auth_token", None)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        url = backend.plan.backend_url
        has_media = _has_media_parts(body.get("messages") or [])
        if getattr(model, "engine", "llama_cpp") == "bline":
            if has_media:
                return estimate_input_tokens(body)
        rt.inflight += 1
        rt.acquire_model(model.name)
        try:
            from arc_llama.http_client import async_http_client

            async with async_http_client(
                timeout=_remaining_timeout(), follow_redirects=False, httpx_module=httpx
            ) as client:
                if getattr(model, "engine", "llama_cpp") == "bline":
                    bline_payload = (
                        anthropic_body
                        if anthropic_body is not None
                        else _to_anthropic_count_payload(str(model.name), body)
                    )
                    resp = await client.post(
                        url + "/v1/messages/count_tokens",
                        json=bline_payload,
                        headers=headers,
                        timeout=_remaining_timeout(),
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    input_tokens = data.get("input_tokens") if isinstance(data, dict) else None
                    if type(input_tokens) is not int or input_tokens < 0:
                        raise ValueError("B-Line did not return input_tokens")
                    return input_tokens

                count_payload: dict[str, Any] = {
                    k: body[k]
                    for k in (
                        "model",
                        "messages",
                        "tools",
                        "tool_choice",
                        "parallel_tool_calls",
                        "response_format",
                        "chat_template_kwargs",
                        "reasoning_effort",
                    )
                    if k in body
                }
                resp = await client.post(
                    url + "/v1/chat/completions/input_tokens",
                    json=count_payload,
                    headers=headers,
                    timeout=_remaining_timeout(),
                )
                if resp.status_code in (404, 501):
                    if has_media:
                        return estimate_input_tokens(body)
                    return await _legacy_llama_count(
                        client, url, body, headers, _remaining_timeout
                    )
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict):
                    raise ValueError("input_tokens returned a non-object payload")
                value = data.get("input_tokens")
                if value is None:
                    value = data.get("prompt_tokens")
                if value is None:
                    value = data.get("count")
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("input_tokens did not return a token count")
                return value
        finally:
            rt.inflight -= 1
            rt.release_model(model.name)

    if resources is None:
        return await count()
    async with resources.acquire("context-budget", exclusive=False):
        return await count()


def register_context_budget_route(app: FastAPI) -> None:
    slots = asyncio.Semaphore(2)
    logging.getLogger("httpx").addFilter(_QUIET_BUDGET_REQUESTS)

    @app.post("/v1/chat/budget")
    async def context_budget(request: Request) -> dict[str, Any]:
        # Bound input before decoding; image data can otherwise dominate the request.
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 2 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Budget requests must be at most 2 MiB")
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        if not isinstance(body, dict) or not isinstance(body.get("model"), str):
            raise HTTPException(status_code=400, detail="model must be a string")
        work_scope = None
        if "work" in body:
            from arc_llama.agent.harness import HARNESSES, clean_history, compose_prompt
            from arc_llama.agent.prompts import SYSTEM_PROMPT, USER_INSTRUCTIONS
            from arc_llama.agent.tools import TOOLS

            work = body["work"]
            if (not isinstance(work, dict) or not isinstance(work.get("task", ""), str)
                    or not isinstance(work.get("root", ""), str)
                    or work.get("harness") not in HARNESSES):
                raise HTTPException(status_code=400, detail="Invalid Work budget request")
            history = clean_history(work.get("history"))
            if history is None:
                raise HTTPException(status_code=400, detail="Invalid Work history")
            prompt = compose_prompt(work.get("task", ""), history, work.get("root") or None)
            body = {**body, "messages": [{"role": "user", "content": prompt}]}
            work_scope = "request_only"
            if work["harness"] == "builtin":
                body["messages"] = [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": USER_INSTRUCTIONS + prompt}]
                body["tools"] = TOOLS.definitions
                work_scope = "full_prompt"
        messages = body.get("messages")
        if not isinstance(messages, list) or any(
            not isinstance(m, dict)
            or not isinstance(m.get("role"), str)
            or not isinstance(m.get("content", ""), (str, list, type(None)))
            for m in messages
        ):
            raise HTTPException(
                status_code=400, detail="messages must contain chat message objects"
            )
        reply = body.get("max_tokens", 1024)
        if _positive(reply) is None:
            raise HTTPException(status_code=400, detail="max_tokens must be a positive integer")
        rt = request.app.state.router
        model = next(
            (m for m in rt.all_models() if body["model"] == m.name or body["model"] in m.aliases),
            None,
        )
        recipe = model.recipe or {} if model is not None else {}
        configured = _positive(recipe.get("ctx"))
        parallel = _positive(recipe.get("parallel")) or 1
        ctx = configured // parallel if configured else None
        tokens = _estimate(messages, body.get("tools"))
        exact = False
        reason = "Model is not resident, or is an upstream model. Count is estimated."
        backend = rt._servers.get(model.name) if model is not None else None
        # Image embeddings are projector-dependent and cannot be counted by /tokenize.
        has_media = any(
            isinstance(m.get("content"), list)
            and any(not isinstance(p, dict) or p.get("type") != "text" for p in m["content"])
            for m in messages
        )
        if has_media:
            reason = "Image/audio tokens are estimated; the runtime tokenizer counts text only."
        elif model is not None and is_backend_resident(rt, model, backend):

            async def assess() -> tuple[int, int]:
                async with slots:
                    return await _native_budget(request, model, backend, body)

            try:
                tokens, ctx = await asyncio.wait_for(assess(), 3.0)
                exact = True
                reason = "Counted with the resident model's tokenizer and chat template."
            except (
                asyncio.TimeoutError,
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
            ):
                reason = (
                    "Runtime counting is unavailable. Count and configured context are estimated."
                )
        total = tokens + reply
        return {
            "scope": work_scope,
            "prompt_tokens": tokens,
            "reserved_tokens": reply,
            "total_tokens": total,
            "context_tokens": ctx,
            "exact": exact,
            "reason": reason,
            "over_budget": total > ctx if ctx is not None else None,
        }
