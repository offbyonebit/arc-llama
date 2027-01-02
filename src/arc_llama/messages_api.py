"""Messages API shapes over the existing OpenAI chat proxy."""
from __future__ import annotations

import base64
import binascii
import json
import logging
import math
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, NoReturn

from fastapi import HTTPException
from starlette.responses import JSONResponse, Response, StreamingResponse

from arc_llama.keep_alive import with_keep_alive
from arc_llama.pdf import MAX_PDF_BYTES, extract_pdf_text

log = logging.getLogger(__name__)

_REJECTED_FIELDS = frozenset({"thread", "mcp_servers", "container", "return_progress"})
_LOGGED_UNKNOWN_FIELDS: set[str] = set()


def _log_unknown_field(name: str) -> None:
    if name not in _LOGGED_UNKNOWN_FIELDS:
        _LOGGED_UNKNOWN_FIELDS.add(name)
        log.info("Ignoring unsupported Messages API field %r", name)


def _bad(message: str) -> NoReturn:
    raise HTTPException(400, detail=message)


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        _bad(f"{field} must be a string")
    return value


def _parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list) or any(not isinstance(b, dict) for b in content):
        _bad("content must be a string or an array of blocks")
    return content


def _document_text(block: dict[str, Any]) -> str:
    source = block.get("source")
    if not isinstance(source, dict):
        _bad("Documents require a source object")
    src_type = source.get("type")
    if src_type in ("url", "file"):
        _bad("Document URLs and file IDs are not supported; send inline text or base64 PDF instead.")
    title = block.get("title")
    prefix = f"[Document: {title}]\n" if isinstance(title, str) and title.strip() else ""
    if src_type == "text":
        media = source.get("media_type", "text/plain")
        if not isinstance(media, str) or not media.startswith("text/"):
            _bad("Unsupported text document media_type")
        return prefix + _string(source.get("data"), "document data")
    if src_type == "content":
        sub_blocks = _parts(source.get("content"))
        if any(b.get("type") != "text" for b in sub_blocks):
            _bad("Content documents support text blocks only")
        return prefix + "\n\n".join(_string(b.get("text"), "document text") for b in sub_blocks)
    if src_type == "base64":
        media = source.get("media_type")
        data = _string(source.get("data"), "document data")
        compact = "".join(data.split())
        if len(compact) > (MAX_PDF_BYTES * 4 // 3) + 16:
            raise HTTPException(status_code=413, detail="Document must be under 50 MB")
        try:
            raw = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError):
            _bad("Document base64 data is invalid")
        if media == "application/pdf":
            return prefix + extract_pdf_text(raw)
        if isinstance(media, str) and media.startswith("text/"):
            try:
                return prefix + raw.decode("utf-8")
            except UnicodeDecodeError:
                _bad("Text document must be valid UTF-8")
        _bad("Unsupported document media_type")
    _bad("Unsupported document source type")
    raise AssertionError("unreachable")


def _ordinary(block: dict[str, Any]) -> dict[str, Any]:
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": _string(block.get("text"), "text")}
    if kind == "document":
        return {"type": "text", "text": _document_text(block)}
    if kind == "image":
        source = block.get("source")
        if not isinstance(source, dict) or source.get("type") != "base64":
            _bad("Images require a base64 source")
        media = source.get("media_type")
        if media not in ("image/png", "image/jpeg", "image/gif", "image/webp"):
            _bad("Unsupported image media_type")
        data = _string(source.get("data"), "image data")
        return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}
    _bad(f"Content block {kind!r} cannot map to the chat proxy")
    raise AssertionError("unreachable")


def normalize_documents(body: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of an Anthropic request with document blocks converted to text blocks."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body

    def _conv(block: Any) -> Any:
        if not isinstance(block, dict):
            return block
        kind = block.get("type")
        if kind == "document":
            return {"type": "text", "text": _document_text(block)}
        if kind == "tool_result" and isinstance(block.get("content"), list):
            if any(isinstance(sub, dict) and sub.get("type") == "document" for sub in block["content"]):
                return {**block, "content": [_conv(sub) for sub in block["content"]]}
        return block

    changed = False
    new_messages: list[Any] = []
    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("role") != "system"
            and isinstance(msg.get("content"), list)
        ):
            msg_changed = False
            new_content: list[Any] = []
            for b in msg["content"]:
                converted = _conv(b)
                if converted is not b:
                    msg_changed = True
                new_content.append(converted)
            if msg_changed:
                changed = True
                new_messages.append({**msg, "content": new_content})
                continue
        new_messages.append(msg)
    return {**body, "messages": new_messages} if changed else body


def to_openai(body: dict[str, Any]) -> dict[str, Any]:
    model = _string(body.get("model"), "model")
    maximum = body.get("max_tokens")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        _bad("max_tokens must be a positive integer")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        _bad("messages must be a nonempty array")
    harmless = {"metadata", "cache_control", "service_tier", "betas", "speed", "inference_geo"}
    supported = {"model", "max_tokens", "messages", "system", "tools", "tool_choice",
                 "temperature", "top_p", "top_k", "stop_sequences", "stream", "thinking", "output_config"}
    rejected = set(body) & _REJECTED_FIELDS
    if rejected:
        _bad(f"Cannot map request field(s): {', '.join(sorted(rejected))}")
    for name in sorted(set(body) - harmless - supported - _REJECTED_FIELDS):
        _log_unknown_field(name)
    payload: dict[str, Any] = {"model": model, "max_tokens": maximum, "messages": []}
    if "system" in body:
        blocks = _parts(body["system"])
        if any(b.get("type") != "text" for b in blocks):
            _bad("system supports text blocks only")
        payload["messages"].append({"role": "system", "content": "\n\n".join(
            _string(b.get("text"), "system text") for b in blocks
        )})
    pending_system: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant", "system"):
            _bad("messages require user, assistant, or system roles")
        role = message["role"]
        if role == "system":
            blocks = _parts(message.get("content"))
            if any(b.get("type") != "text" for b in blocks):
                _bad("system supports text blocks only")
            text = "\n\n".join(_string(b.get("text"), "system text") for b in blocks)
            if text.strip():
                pending_system.append(text)
            continue
        normal, calls, results, thinking_parts = [], [], [], []
        for block in _parts(message.get("content")):
            kind = block.get("type")
            if kind == "tool_use":
                if role != "assistant" or not isinstance(block.get("input"), dict):
                    _bad("tool_use requires an assistant role and JSON object input")
                calls.append({"id": _string(block.get("id"), "tool_use.id"), "type": "function",
                              "function": {"name": _string(block.get("name"), "tool_use.name"),
                                           "arguments": json.dumps(block["input"])}})
            elif kind == "tool_result":
                if role != "user":
                    _bad("tool_result requires a user role")
                parts = [_ordinary(b) for b in _parts(block.get("content", ""))]
                value: Any = "\n".join(b["text"] for b in parts) if all(b["type"] == "text" for b in parts) else parts
                # is_error is descriptive metadata; preserve it in the tool output.
                if block.get("is_error"):
                    if isinstance(value, str):
                        value = "Tool error: " + value
                    else:
                        value.insert(0, {"type": "text", "text": "Tool error:"})
                results.append({"role": "tool", "tool_call_id": _string(block.get("tool_use_id"), "tool_result.tool_use_id"), "content": value})
            elif kind == "thinking":
                if role != "assistant":
                    _bad("thinking blocks require an assistant role")
                thinking_parts.append(_string(block.get("thinking"), "thinking"))
            elif kind == "redacted_thinking":
                if role != "assistant":
                    _bad("redacted_thinking blocks require an assistant role")
            else:
                normal.append(_ordinary(block))
        if role == "user" and pending_system:
            normal.insert(0, {"type": "text", "text": "\n\n".join(pending_system)})
            pending_system.clear()
        # OpenAI requires tool results directly after the assistant tool calls,
        # before an accompanying user message.
        payload["messages"].extend(results)
        if normal or calls or thinking_parts or not results:
            entry: dict[str, Any] = {"role": role, "content": normal or None}
            if calls:
                entry["tool_calls"] = calls
            if thinking_parts:
                entry["reasoning_content"] = "\n\n".join(thinking_parts)
            payload["messages"].append(entry)
    if pending_system:
        payload["messages"].append({"role": "user", "content": [{"type": "text", "text": "\n\n".join(pending_system)}]})
    for field in ("temperature", "top_p", "top_k"):
        if field in body:
            value = body[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                _bad(f"{field} must be a finite number")
            if (field == "top_k" and (not isinstance(value, int) or value < 0)) or (field != "top_k" and not 0 <= value <= 1):
                _bad(f"{field} is outside its supported range")
            payload[field] = value
    if "stop_sequences" in body:
        stops = body["stop_sequences"]
        if not isinstance(stops, list) or any(not isinstance(s, str) for s in stops):
            _bad("stop_sequences must be an array of strings")
        payload["stop"] = stops
    if "stream" in body and not isinstance(body["stream"], bool):
        _bad("stream must be a boolean")
    payload["stream"] = body.get("stream", False)
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list):
            _bad("tools must be an array")
        payload["tools"] = []
        for tool in tools:
            if not isinstance(tool, dict) or tool.get("type", "custom") != "custom":
                _bad("Only client-defined tools can map to the chat proxy")
            if not isinstance(tool.get("input_schema"), dict):
                _bad("tools require an input_schema object")
            fn = {"name": _string(tool.get("name"), "tool name"), "parameters": tool["input_schema"]}
            if "description" in tool:
                fn["description"] = _string(tool["description"], "tool description")
            if "strict" in tool:
                fn["strict"] = tool["strict"]
            payload["tools"].append({"type": "function", "function": fn})
    if "tool_choice" in body:
        choice = body["tool_choice"]
        if not isinstance(choice, dict):
            _bad("tool_choice must be an object")
        kind = choice.get("type")
        if kind in ("auto", "none", "any"):
            payload["tool_choice"] = "required" if kind == "any" else kind
        elif kind == "tool":
            payload["tool_choice"] = {"type": "function", "function": {"name": _string(choice.get("name"), "tool_choice.name")}}
        else:
            _bad("Unsupported tool_choice type")
        if "disable_parallel_tool_use" in choice:
            if not isinstance(choice["disable_parallel_tool_use"], bool):
                _bad("disable_parallel_tool_use must be a boolean")
            payload["parallel_tool_calls"] = not choice["disable_parallel_tool_use"]
    output = body.get("output_config")
    if output is not None:
        if not isinstance(output, dict):
            _bad("output_config must be an object")
        for key in sorted(set(output) - {"effort", "format"}):
            _log_unknown_field(f"output_config.{key}")
        if "effort" in output:
            if output["effort"] not in ("minimal", "low", "medium", "high", "xhigh", "max"):
                _bad("Unsupported output_config.effort")
            payload["reasoning_effort"] = output["effort"]
        if "format" in output:
            fmt = output["format"]
            if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
                _bad("output_config.format requires a JSON schema")
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "messages_output", "schema": fmt["schema"], "strict": True}}
    thinking = body.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict) or thinking.get("type") not in ("disabled", "adaptive", "enabled"):
            _bad("thinking.type must be enabled, adaptive or disabled")
        payload["chat_template_kwargs"] = {"enable_thinking": thinking["type"] in ("adaptive", "enabled")}
        if thinking["type"] == "disabled":
            payload["reasoning_effort"] = "none"
    return payload


def _usage(obj: dict[str, Any]) -> dict[str, int]:
    value = obj.get("usage") or {}
    if not isinstance(value, dict):
        raise ValueError("Expected an object for token usage")
    def count(key: str) -> int:
        n = value.get(key, 0)
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else 0
    return {"input_tokens": count("prompt_tokens"), "output_tokens": count("completion_tokens")}


def _stop(choice: dict[str, Any]) -> tuple[str, str | None]:
    reason = choice.get("finish_reason")
    if reason == "length":
        return "max_tokens", None
    if reason in {"tool_calls", "function_call"}:
        return "tool_use", None
    matched = choice.get("stop_sequence") or choice.get("stop_string") or choice.get("stopping_word")
    return ("stop_sequence", matched) if matched else ("end_turn", None)


def _envelope(obj: dict[str, Any], model: str) -> dict[str, Any]:
    return {"id": obj.get("id") or "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant",
            "model": obj.get("model") or model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": _usage(obj)}


def _tool(call: dict[str, Any]) -> dict[str, Any]:
    fn = call.get("function") or {}
    data = json.loads(fn.get("arguments") or "{}")
    if not isinstance(data, dict):
        raise ValueError("Tool arguments must be a JSON object")
    if not isinstance(call.get("id"), str) or not call["id"] or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise ValueError("Tool calls require an ID and name")
    return {"type": "tool_use", "id": call["id"], "name": fn["name"], "input": data}


def error_response(message: str, status: int = 502) -> JSONResponse:
    kind = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            404: "not_found_error", 413: "request_too_large", 422: "invalid_request_error",
            429: "rate_limit_error", 529: "overloaded_error"}.get(status, "api_error")
    return JSONResponse({"type": "error", "error": {"type": kind, "message": message}}, status_code=status)


async def _close_response(response: StreamingResponse) -> None:
    iterator_close = getattr(response.body_iterator, "aclose", None)
    try:
        if iterator_close is not None:
            await iterator_close()
    finally:
        if response.background is not None:
            await response.background()


def _reasoning_text(obj: dict[str, Any]) -> str:
    rc = obj.get("reasoning_content")
    if rc is not None:
        if not isinstance(rc, str):
            raise ValueError("Expected string reasoning_content")
        if rc:
            return rc
    fallback = obj.get("reasoning")
    if fallback is None:
        return ""
    if not isinstance(fallback, str):
        raise ValueError("Expected string reasoning")
    return fallback


async def from_openai(response: Response, model: str) -> Response:
    if isinstance(response, StreamingResponse):
        return _stream_response(response, model)
    try:
        obj = json.loads(bytes(response.body))
        if response.status_code >= 400:
            error = obj.get("error") or obj.get("detail") or "Chat proxy request failed"
            return error_response(str(error.get("message", error) if isinstance(error, dict) else error), response.status_code)
        choice = obj["choices"][0]
        message = choice["message"]
        result = _envelope(obj, model)
        reasoning = _reasoning_text(message)
        if reasoning:
            result["content"].append({"type": "thinking", "thinking": reasoning, "signature": ""})
        if message.get("content"):
            if not isinstance(message["content"], str):
                raise ValueError("Expected string assistant content")
            result["content"].append({"type": "text", "text": message["content"]})
        result["content"].extend(_tool(call) for call in message.get("tool_calls") or [])
        result["stop_reason"], result["stop_sequence"] = _stop({**obj, **choice})
        return JSONResponse(result)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return error_response(f"Invalid chat proxy response: {exc}")


def _event(kind: str, **body: Any) -> bytes:
    return (f"event: {kind}\ndata: " + json.dumps({"type": kind, **body}) + "\n\n").encode()


async def _chunks(response: StreamingResponse) -> AsyncIterator[dict[str, Any] | None]:
    buffer = b""
    async for chunk in response.body_iterator:
        buffer += chunk.encode() if isinstance(chunk, str) else bytes(chunk)
        buffer = buffer.replace(b"\r\n", b"\n")
        while b"\n\n" in buffer:
            raw, buffer = buffer.split(b"\n\n", 1)
            data = b"\n".join(line[5:].lstrip() for line in raw.splitlines() if line.startswith(b"data:"))
            if not data:
                yield {}  # a comment: the engine or Arc Llama says it's still working
                continue
            if data.strip() == b"[DONE]":
                yield None
                return
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("Expected an object in the chat event stream")
            yield value
    # The proxy recognizes a complete DONE line even when its final blank line
    # arrives in a later network chunk, and stops forwarding at that point.
    if buffer.strip() == b"data: [DONE]":
        yield None


def _stream_response(response: StreamingResponse, model: str) -> StreamingResponse:
    closed = False

    async def close() -> None:
        nonlocal closed
        if closed:
            return
        closed = True
        await _close_response(response)

    async def stream() -> AsyncGenerator[bytes, None]:
        started = False
        thinking_open = False
        text_open = False
        index = 0
        tools: dict[int, dict[str, Any]] = {}
        finish: dict[str, Any] | None = None
        usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0}
        done = False
        try:
            async for obj in _chunks(response):
                if obj is None:
                    done = True
                    break
                if not obj:
                    yield _event("ping")
                    continue
                if "error" in obj:
                    error = obj["error"]
                    raise ValueError(str(error.get("message", error) if isinstance(error, dict) else error))
                if obj.get("usage"):
                    usage = _usage(obj)
                choices = obj.get("choices") or []
                if "prompt_progress" in obj and not obj.get("usage"):
                    if not choices:
                        continue
                    if all(
                        isinstance(c, dict)
                        and c.get("finish_reason") is None
                        and not c.get("text")
                        and not c.get("logprobs")
                        and (
                            "delta" not in c
                            or c["delta"] is None
                            or (
                                isinstance(c["delta"], dict)
                                and not any(
                                    k != "role" and v not in (None, "")
                                    for k, v in c["delta"].items()
                                )
                            )
                        )
                        for c in choices
                    ):
                        continue
                if not started:
                    started = True
                    yield _event("message_start", message=_envelope(obj, model))
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                reasoning_chunk = _reasoning_text(delta)
                if reasoning_chunk:
                    if not thinking_open:
                        if text_open:
                            yield _event("content_block_stop", index=index)
                            index += 1
                            text_open = False
                        thinking_open = True
                        yield _event("content_block_start", index=index, content_block={"type": "thinking", "thinking": ""})
                    yield _event("content_block_delta", index=index, delta={"type": "thinking_delta", "thinking": reasoning_chunk})
                if delta.get("content"):
                    if thinking_open:
                        yield _event("content_block_delta", index=index, delta={"type": "signature_delta", "signature": ""})
                        yield _event("content_block_stop", index=index)
                        index += 1
                        thinking_open = False
                    if not text_open:
                        text_open = True
                        yield _event("content_block_start", index=index, content_block={"type": "text", "text": ""})
                    yield _event("content_block_delta", index=index, delta={"type": "text_delta", "text": delta["content"]})
                for call in delta.get("tool_calls") or []:
                    slot = tools.setdefault(call.get("index", 0), {"id": "", "function": {"name": "", "arguments": ""}, "fragments": []})
                    slot["id"] += call.get("id") or ""
                    fn = call.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    if "arguments" in fn:
                        slot["function"]["arguments"] += fn["arguments"]
                        slot["fragments"].append(fn["arguments"])
                if choice.get("finish_reason"):
                    finish = choice
            if not done or finish is None:
                raise ValueError("Chat stream ended before its completion marker")
            if thinking_open:
                yield _event("content_block_delta", index=index, delta={"type": "signature_delta", "signature": ""})
                yield _event("content_block_stop", index=index)
                index += 1
                thinking_open = False
            if text_open:
                yield _event("content_block_stop", index=index)
                index += 1
            # Buffer tool metadata until complete so split names/IDs and parallel
            # calls become stable Messages blocks; preserve argument fragments.
            for call in tools.values():
                block = _tool(call)
                yield _event("content_block_start", index=index, content_block={**block, "input": {}})
                for fragment in call["fragments"]:
                    yield _event("content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": fragment})
                yield _event("content_block_stop", index=index)
                index += 1
            reason, sequence = _stop(finish)
            yield _event("message_delta", delta={"stop_reason": reason, "stop_sequence": sequence}, usage=usage)
            yield _event("message_stop")
        except Exception as exc:
            yield _event("error", error={"type": "api_error", "message": str(exc)})
        finally:
            await close()

    # On top of the engine's comments, for a long tool call: that's held back until it's complete.
    pinged = with_keep_alive(stream(), _event("ping"))

    class MessagesStream(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                await pinged.aclose()  # first, because it may still be waiting for the next piece
                await close()

    return MessagesStream(pinged, media_type="text/event-stream")
