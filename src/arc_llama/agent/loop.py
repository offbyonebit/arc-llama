"""Agent loop for the arc-llama coding assistant.

The loop talks to the local OpenAI-compatible server, executes tools in a
sandboxed project root, and yields SSE events so a UI can stream progress.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from arc_llama.agent.checkpoints import CheckpointStore
from arc_llama.agent.context import (
    DEFAULT_CONTEXT_TOKENS,
    estimate_messages_tokens,
    format_http_error,
    prompt_token_budget,
    trim_conversation_for_context,
)
from arc_llama.agent.prompts import (
    DOCUMENT_INSTRUCTIONS,
    PLANNING_INSTRUCTIONS,
    SYSTEM_PROMPT,
    USER_INSTRUCTIONS,
    format_tool_result,
)
from arc_llama.agent.questions import ASK_USER, clean_questions, format_answers
from arc_llama.agent.responses import ModelResponseError, completion_message, completion_problem
from arc_llama.agent.responses import parse_tool_call as parse_tool_call
from arc_llama.agent.tools import TOOLS, ToolContext, ToolResult
from arc_llama.chat_store import ChatStore
from arc_llama.stream_metrics import generation_rate

log = logging.getLogger("arc_llama.agent.loop")


async def run_agent(
    task: str,
    model: str,
    base_url: str,
    root: Path,
    *,
    auto_confirm: bool = False,
    confirm_callback: Callable[[str, str, dict[str, Any]], Awaitable[bool]] | None = None,
    plan_mode: bool = False,
    plan_callback: Callable[[str], Awaitable[bool]] | None = None,
    question_callback: Callable[[str, list[dict[str, Any]]], Awaitable[list[list[str]] | None]] | None = None,
    run_id: str | None = None,
    checkpoint_store: CheckpointStore | None = None,
    max_turns: int = 30,
    report_context: bool = False,
    timeout: float = 600.0,
    chat_store: ChatStore | None = None,
    extra: dict[str, Any] | None = None,
    work_type: str = "code",
    supports_vision: bool = True,
    context_tokens: int | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run the agent loop and yield SSE-shaped events.

    Events:
        {"type": "status", "message": str}
        {"type": "plan", "content": str}
        {"type": "assistant", "content": str}
        {"type": "usage", "prompt_tokens": int, "completion_tokens": int}
        {"type": "performance", "generation_tok_s": float}
        {"type": "tool_call", "id": str, "name": str, "arguments": dict}
        {"type": "tool_result", "id": str, "name": str, "content": str, "error": bool}
        {"type": "confirm_required", "id": str, "tool": str, "arguments": dict}
        {"type": "question_required", "id": str, "call_id": str, "questions": list}
        {"type": "error", "message": str}
        {"type": "done"}

    Args:
        confirm_callback: Optional async callable invoked as
            `confirm_callback(call_id, tool_name, arguments)` when a
            write_file/run_command call needs approval. Should return True
            to execute the tool, False to deny it.
        plan_callback: Optional async callable invoked as
            `plan_callback(plan_text)` when plan_mode is enabled and
            auto_confirm is False.
        question_callback: Optional async callable invoked as
            `question_callback(call_id, questions)` when the model calls
            ask_user. Returns one list of chosen labels or typed text per
            question, or None when the user dismissed it. Without one the
            model is not offered ask_user at all.
    """
    root = root.resolve()
    if work_type == "documents":
        from arc_llama.agent.documents import documents_registry

        tools = documents_registry()
        instructions = DOCUMENT_INSTRUCTIONS
    else:
        tools = TOOLS
        instructions = USER_INSTRUCTIONS

    def offered() -> list[dict[str, Any]]:
        # Nobody can answer ask_user without a question callback, so the model is not told about it.
        return [d for d in tools.definitions if question_callback is not None or d["function"]["name"] != ASK_USER]
    if plan_mode and not auto_confirm and plan_callback is None:
        yield {
            "type": "error",
            "message": "plan_mode requires a plan_callback or auto_confirm=True",
        }
        return

    effective_ctx = (
        context_tokens
        if isinstance(context_tokens, int) and not isinstance(context_tokens, bool) and context_tokens > 0
        else DEFAULT_CONTEXT_TOKENS
    )

    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{instructions}{task}"},
    ]

    yield {"type": "status", "message": f"Starting agent for model '{model}' in {root}"}

    from arc_llama.http_client import async_http_client

    async with async_http_client(timeout=timeout, base_url=base_url.rstrip("/")) as client:
        tool_extra = dict(extra or {})
        tool_extra["chat_store"] = chat_store
        ctx = ToolContext(
            root=root,
            client=client,
            extra=tool_extra,
            checkpoint_store=checkpoint_store,
            run_id=run_id,
        )

        if plan_mode:
            yield {"type": "status", "message": "Generating plan..."}
            plan_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{PLANNING_INSTRUCTIONS}\nTask: {task}"},
            ]
            try:
                plan_response = await client.post(
                    "/v1/chat/completions",
                    json={"model": model, "messages": plan_messages},
                )
                plan_response.raise_for_status()
                plan_choice, plan_message = completion_message(plan_response.json())
                problem = completion_problem(plan_choice.get("finish_reason"))
                if problem:
                    raise ModelResponseError("Incomplete model plan: " + problem)
                if plan_message.get("tool_calls"):
                    raise ModelResponseError("The model returned tool calls instead of a plan. Retry the request.")
                plan_content = plan_message.get("content")
            except httpx.HTTPStatusError as e:
                yield {"type": "error", "message": f"LLM request failed while planning: {format_http_error(e.response)}"}
                return
            except httpx.HTTPError as e:
                yield {"type": "error", "message": f"LLM request failed while planning: {e}"}
                return
            except json.JSONDecodeError as e:
                yield {"type": "error", "message": f"Invalid JSON from LLM while planning: {e}"}
                return
            except ModelResponseError as e:
                yield {"type": "error", "message": str(e)}
                return

            if not plan_content:
                yield {"type": "error", "message": "Model returned an empty plan"}
                return

            yield {"type": "plan", "content": plan_content}

            if not auto_confirm:
                assert plan_callback is not None  # noqa: S101
                try:
                    approved = await asyncio.wait_for(
                        plan_callback(plan_content),
                        timeout=timeout,
                    )
                except asyncio.TimeoutError:
                    yield {"type": "error", "message": "Plan approval timed out."}
                    return
                except Exception as e:
                    yield {"type": "error", "message": f"Plan approval failed: {e}"}
                    return

                if not approved:
                    yield {"type": "status", "message": "Plan denied by user."}
                    yield {"type": "done"}
                    return

            # Inject the approved plan into the execution conversation.
            conversation.insert(
                1,
                {"role": "system", "content": f"Approved plan:\n{plan_content}"},
            )

        for turn in range(max_turns):
            yield {"type": "status", "message": f"Turn {turn + 1}/{max_turns}"}

            yield {"type": "activity", "phase": "generating"}
            offered_tools = offered()
            conversation[:] = trim_conversation_for_context(
                conversation, context_tokens=effective_ctx, tools=offered_tools
            )
            if report_context:
                try:
                    counted = await client.post("/v1/chat/budget", json={"model": model, "messages": conversation, "tools": offered_tools, "max_tokens": 1}, timeout=4.0)
                    counted.raise_for_status()
                    budget = counted.json()
                    prev_ctx = effective_ctx
                    ctx_limit = budget.get("context_tokens")
                    if type(ctx_limit) is int and ctx_limit > 0:
                        effective_ctx = ctx_limit
                    if type(budget.get("prompt_tokens")) is int and budget["prompt_tokens"] >= 0:
                        prompt_count = budget["prompt_tokens"]
                        yield {"type": "context", "prompt_tokens": prompt_count, "context_tokens": budget.get("context_tokens"), "exact": budget.get("exact") is True, "source": "agent_request"}
                        ceiling = prompt_token_budget(effective_ctx)
                        if prompt_count > ceiling:
                            est_now = estimate_messages_tokens(conversation, offered_tools)
                            tightened = max(512, (est_now * ceiling) // max(prompt_count, ceiling + 1))
                            conversation[:] = trim_conversation_for_context(
                                conversation,
                                context_tokens=effective_ctx,
                                tools=offered_tools,
                                target_tokens=tightened,
                            )
                        elif effective_ctx < prev_ctx:
                            conversation[:] = trim_conversation_for_context(
                                conversation,
                                context_tokens=effective_ctx,
                                tools=offered_tools,
                            )
                    elif effective_ctx < prev_ctx:
                        conversation[:] = trim_conversation_for_context(
                            conversation,
                            context_tokens=effective_ctx,
                            tools=offered_tools,
                        )
                except (httpx.HTTPError, ValueError, TypeError):
                    pass
            try:
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": conversation,
                        "tools": offered_tools,
                        "tool_choice": "auto",
                    },
                )
                response.raise_for_status()
                data = response.json()
                choice, message = completion_message(data, call_prefix=f"turn-{turn}-call")
            except httpx.HTTPStatusError as e:
                yield {"type": "error", "message": f"LLM request failed: {format_http_error(e.response)}"}
                return
            except (httpx.HTTPError, UnicodeEncodeError) as e:
                yield {"type": "error", "message": f"LLM request failed: {e}"}
                return
            except json.JSONDecodeError as e:
                yield {"type": "error", "message": f"Invalid JSON from LLM: {e}"}
                return
            except ModelResponseError as e:
                yield {"type": "error", "message": str(e)}
                return

            rate = generation_rate(data)
            if rate is not None:
                yield {"type": "performance", "generation_tok_s": rate}

            usage = data.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            if (type(prompt_tokens) is int and prompt_tokens >= 0
                    and type(completion_tokens) is int and completion_tokens >= 0):
                yield {"type": "usage", "prompt_tokens": prompt_tokens,
                       "completion_tokens": completion_tokens}

            content = message.get("content")
            tool_calls = message.get("tool_calls") or []

            conversation.append(message)

            if content:
                yield {"type": "assistant", "content": content}

            if not tool_calls:
                problem = completion_problem(choice.get("finish_reason"))
                if problem or not content:
                    yield {"type": "error", "message": problem or "The model returned an empty response. Retry the request."}
                    return
                yield {"type": "done"}
                return

            # Process tool calls
            for call_index, tc in enumerate(tool_calls):
                name = tc.get("function", {}).get("name")
                arguments, problem = parse_tool_call(tc, choice.get("finish_reason"))

                call_id = tc.get("id") or f"turn-{turn}-call-{call_index}"

                yield {"type": "tool_call", "id": call_id, "name": name, "arguments": arguments}

                if problem is not None:
                    result = ToolResult(problem, error=True)
                elif name == ASK_USER and question_callback is not None:
                    questions = clean_questions([arguments])
                    if not questions:
                        result = ToolResult("ask_user needs a question.", error=True)
                    else:
                        yield {"type": "question_required", "id": call_id, "call_id": call_id, "questions": questions}
                        try:
                            answers = await asyncio.wait_for(question_callback(call_id, questions), timeout=timeout)
                        except asyncio.TimeoutError:
                            answers = None
                        result = ToolResult(format_answers(questions, answers))
                elif tools.requires_confirmation(name) and not auto_confirm:
                    yield {
                        "type": "confirm_required",
                        "id": call_id,
                        "tool": name,
                        "arguments": arguments,
                    }
                    assert confirm_callback is not None  # noqa: S101
                    try:
                        approved = await asyncio.wait_for(
                            confirm_callback(call_id, name, arguments),
                            timeout=timeout,
                        )
                    except asyncio.TimeoutError:
                        yield {
                            "type": "error",
                            "message": "Confirmation timed out.",
                        }
                        return
                    except Exception as e:
                        yield {
                            "type": "error",
                            "message": f"Confirmation failed: {e}",
                        }
                        return

                    if not approved:
                        result = ToolResult(
                            content=f"User denied {name}.",
                            error=True,
                        )
                    else:
                        result = await tools.execute(name, arguments, ctx)
                else:
                    result = await tools.execute(name, arguments, ctx)

                if result.checkpoint_id:
                    yield {
                        "type": "checkpoint",
                        "id": result.checkpoint_id,
                        "run_id": run_id,
                    }

                yield {
                    "type": "tool_result",
                    "id": call_id,
                    "name": name,
                    "content": result.content,
                    "error": result.error,
                }

                result_text = format_tool_result(name, arguments, result.content, result.error)
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", call_id),
                        "name": name,
                        "content": result_text,
                    }
                )
                if result.images and not supports_vision:
                    # llama-server refuses images without a vision projector; a note keeps the run going.
                    conversation[-1]["content"] += f"\n[{len(result.images)} image(s) omitted: this model can't read images]"
                elif result.images:
                    # Tool messages carry text only, so a page picture goes in as the next user turn.
                    conversation.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": f"Image from {name}:"}]
                            + [{"type": "image_url", "image_url": {"url": url}} for url in result.images],
                        }
                    )

        yield {
            "type": "error",
            "message": f"Agent reached the maximum number of turns ({max_turns}).",
        }
