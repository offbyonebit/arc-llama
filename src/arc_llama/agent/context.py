"""Context-window budgeting, tool-output capping, and HTTP error formatting for agents."""

from __future__ import annotations

import copy
import json
import re
from typing import Any

DEFAULT_CONTEXT_TOKENS = 16_384
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 16_000
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _clean_text(value: str, limit: int = 500) -> str:
    return " ".join(_CONTROL_RE.sub(" ", value).split())[:limit]


def model_context_tokens(model: Any) -> int | None:
    """Return per-slot context tokens (``ctx // parallel``) for a configured model, or None."""
    if model is None:
        return None
    recipe = getattr(model, "recipe", None) or {}
    ctx = recipe.get("ctx")
    if type(ctx) is not int or ctx <= 0:
        return None
    parallel = recipe.get("parallel")
    slots = parallel if type(parallel) is int and parallel > 0 else 1
    return max(1, ctx // slots)


def format_http_error(response: Any, *, body_text: str | None = None) -> str:
    """Return a concise ``HTTP <code>: <reason>`` string using the server's own error text."""
    status = getattr(response, "status_code", None)
    reason_phrase = str(getattr(response, "reason_phrase", "") or "").strip()
    prefix = f"HTTP {status}" if status is not None else "HTTP error"

    text = body_text
    if text is None:
        try:
            raw_text = getattr(response, "text", "")
            text = raw_text if isinstance(raw_text, str) else ""
        except Exception:
            text = ""

    detail = ""
    stripped = text.strip()
    if stripped:
        try:
            data = json.loads(stripped)
        except ValueError:
            lowered = stripped.lower()
            if "<html" not in lowered and "<!doctype" not in lowered:
                detail = _clean_text(stripped)
        else:
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    for candidate in (err.get("message"), err.get("detail")):
                        if isinstance(candidate, str) and candidate.strip():
                            detail = _clean_text(candidate)
                            break
                elif isinstance(err, str) and err.strip():
                    detail = _clean_text(err)
                if not detail:
                    raw_detail = data.get("detail")
                    if isinstance(raw_detail, str):
                        if raw_detail.strip():
                            detail = _clean_text(raw_detail)
                    elif raw_detail is not None and raw_detail != [] and raw_detail != {}:
                        detail = _clean_text(json.dumps(raw_detail, ensure_ascii=False))
                if not detail:
                    msg = data.get("message")
                    if isinstance(msg, str) and msg.strip():
                        detail = _clean_text(msg)

    if detail:
        return f"{prefix}: {detail}"
    if reason_phrase:
        return f"{prefix} {reason_phrase}"
    return prefix


def cap_tool_output(
    text: str,
    *,
    max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    hint: str = "",
    keep_tail: bool = False,
) -> str:
    """Cap *text* to *max_chars*, noting how much was omitted and how to inspect the rest."""
    total = len(text)
    if max_chars <= 0:
        return ""
    if total <= max_chars:
        return text

    hint_part = f" {hint.strip()}" if hint.strip() else ""
    if keep_tail:
        head_budget = max(1, (max_chars * 35) // 100)
        tail_budget = max(1, max_chars - head_budget)
        # Iterate briefly so omitted counts and total length are exact.
        for _ in range(4):
            head = text[:head_budget]
            tail = text[-tail_budget:] if tail_budget > 0 else ""
            if "\n" in head:
                nl = head.rfind("\n")
                if nl >= head_budget // 2:
                    head = head[: nl + 1]
            if "\n" in tail:
                nl = tail.find("\n")
                if 0 < nl <= len(tail) // 2:
                    tail = tail[nl + 1 :]
            omitted_slice = text[len(head) : total - len(tail) if tail else total]
            omitted_chars = len(omitted_slice)
            omitted_lines = omitted_slice.count("\n")
            marker = (
                f"\n[... {omitted_chars} chars ({omitted_lines} lines) omitted from middle "
                f"of {total} chars total.{hint_part}]\n"
            )
            if len(marker) >= max_chars:
                return marker[:max_chars]
            avail = max_chars - len(marker)
            if len(head) + len(tail) <= avail:
                return head + marker + tail
            head_budget = max(0, (avail * 35) // 100)
            tail_budget = max(0, avail - head_budget)
        marker = f"\n[... omitted from middle of {total} chars total.{hint_part}]\n"
        if len(marker) >= max_chars:
            return marker[:max_chars]
        avail = max_chars - len(marker)
        head_len = avail // 3
        tail_len = avail - head_len
        return text[:head_len] + marker + (text[-tail_len:] if tail_len else "")

    shown_budget = max_chars
    for _ in range(4):
        shown = text[:shown_budget]
        if "\n" in shown:
            nl = shown.rfind("\n")
            if nl >= shown_budget // 2:
                shown = shown[:nl]
        omitted = total - len(shown)
        footer = (
            f"\n[Truncated: showing {len(shown)} of {total} chars "
            f"({omitted} chars omitted).{hint_part}]"
        )
        if len(footer) >= max_chars:
            return footer[:max_chars]
        if len(shown) + len(footer) <= max_chars:
            return shown + footer
        shown_budget = max(0, max_chars - len(footer))
    footer = f"\n[Truncated: {total} chars total.{hint_part}]"
    if len(footer) >= max_chars:
        return footer[:max_chars]
    return text[: max_chars - len(footer)] + footer


def _is_image_tool_followup(message: dict[str, Any]) -> bool:
    if message.get("role") != "user":
        return False
    content = message.get("content")
    if not isinstance(content, list) or not content:
        return False
    first = content[0]
    return (
        isinstance(first, dict)
        and first.get("type") == "text"
        and str(first.get("text", "")).startswith("Image from ")
    )


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Conservatively estimate prompt tokens for a single chat message."""
    chars = 0
    images = 0
    content = message.get("content")
    if isinstance(content, str):
        chars += len(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                chars += len(str(part))
            elif part.get("type") == "image_url":
                images += 1
            elif part.get("type") == "text":
                chars += len(str(part.get("text", "")))
            else:
                chars += len(json.dumps(part, ensure_ascii=False))
    tool_calls = message.get("tool_calls")
    if tool_calls:
        chars += len(json.dumps(tool_calls, ensure_ascii=False))
    for field in ("name", "tool_call_id"):
        val = message.get(field)
        if isinstance(val, str):
            chars += len(val)
    return 6 + (chars + 2) // 3 + images * 768


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Conservatively estimate total prompt tokens for *messages* plus *tools* schema."""
    total = sum(estimate_message_tokens(m) for m in messages)
    if tools:
        total += (len(json.dumps(tools, ensure_ascii=False)) + 2) // 3
    return total


def prompt_token_budget(context_tokens: int) -> int:
    """Return the prompt token ceiling leaving headroom for the assistant's reply."""
    ctx = max(1024, int(context_tokens))
    reserve = min(max(2048, ctx // 5), 4096)
    return max(max(512, ctx // 2), ctx - reserve)


_PRIOR_TOOL_OMITTED_RE = re.compile(
    r"\n*\[\.\.\. (\d+) chars omitted from earlier tool result \.\.\.\]$"
)


def _shorten_tool_content(content: str, limit: int = 240) -> str:
    if len(content) <= limit:
        return content
    lines = content.splitlines()
    first = lines[0] if lines else ""
    if first.startswith("<tool_result ") and len(lines) > 1:
        header = first
        closing = "</tool_result>"
        rest = content[len(header) :]
        if rest.startswith("\n"):
            rest = rest[1:]
        has_closing = rest.rstrip().endswith(closing)
        body = rest.rstrip()[: -len(closing)] if has_closing else rest
        body = body.rstrip("\n")
        prior = 0
        prior_match = _PRIOR_TOOL_OMITTED_RE.search(body)
        if prior_match:
            prior = int(prior_match.group(1))
            body = body[: prior_match.start()]
        suffix = f"\n{closing}" if has_closing else ""
        preview_budget = max(0, limit - len(header) - 1 - len(suffix) - 60)
        preview = body[:preview_budget]
        marker = ""
        for _ in range(3):
            omitted = prior + max(0, len(body) - len(preview))
            marker = f"\n[... {omitted} chars omitted from earlier tool result ...]"
            next_budget = max(0, limit - len(header) - 1 - len(marker) - len(suffix))
            if len(preview) <= next_budget and next_budget == preview_budget:
                break
            preview_budget = next_budget
            preview = body[:preview_budget]
        omitted = prior + max(0, len(body) - len(preview))
        marker = f"\n[... {omitted} chars omitted from earlier tool result ...]"
        if not preview:
            marker = marker.lstrip("\n")
        out = f"{header}\n{preview}{marker}{suffix}"
        if len(out) <= limit:
            return out
        # Fallback if limit is smaller than the wrapper + marker itself.
        return f"{header}\n{marker.lstrip()}{suffix}"

    prior = 0
    base = content
    prior_match = _PRIOR_TOOL_OMITTED_RE.search(content)
    if prior_match:
        prior = int(prior_match.group(1))
        base = content[: prior_match.start()]
    preview_budget = max(0, limit - 60)
    preview = base[:preview_budget]
    marker = ""
    for _ in range(3):
        omitted = prior + max(0, len(base) - len(preview))
        marker = f"\n[... {omitted} chars omitted from earlier tool result ...]"
        next_budget = max(0, limit - len(marker))
        if len(preview) <= next_budget and next_budget == preview_budget:
            break
        preview_budget = next_budget
        preview = base[:preview_budget]
    omitted = prior + max(0, len(base) - len(preview))
    marker = f"\n[... {omitted} chars omitted from earlier tool result ...]"
    if len(marker) >= limit:
        return marker.lstrip("\n")
    return f"{preview}{marker}"


def _shorten_assistant_prose(content: str, limit: int = 300) -> str:
    if len(content) <= limit:
        return content
    preview = content[: max(60, limit - 56)]
    omitted = len(content) - len(preview)
    return f"{preview}\n[... {omitted} chars omitted from earlier note ...]"


def _replace_images_with_text(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    changed = False
    new_parts: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            new_parts.append(
                {"type": "text", "text": "[image omitted to stay within context window]"}
            )
            changed = True
        else:
            new_parts.append(part)
    if changed:
        message["content"] = new_parts
    return changed


_OMITTED_STEPS_RE = re.compile(
    r"\n*\[(\d+) earlier step\(s\) omitted to stay within context window\]$"
)
_OMITTED_BRIDGE_RE = re.compile(
    r"^\[(\d+) earlier step\(s\) omitted to stay within context window\]$"
)


def _is_omitted_bridge(message: dict[str, Any]) -> int:
    if message.get("role") != "assistant" or message.get("tool_calls"):
        return 0
    content = message.get("content")
    if not isinstance(content, str):
        return 0
    match = _OMITTED_BRIDGE_RE.match(content.strip())
    return int(match.group(1)) if match else 0


def _strip_omitted_suffix(message: dict[str, Any]) -> tuple[dict[str, Any], int]:
    cleaned = copy.deepcopy(message)
    content = cleaned.get("content")
    if isinstance(content, str):
        match = _OMITTED_STEPS_RE.search(content)
        if match:
            cleaned["content"] = content[: match.start()]
            return cleaned, int(match.group(1))
        return cleaned, 0
    if isinstance(content, list) and content:
        last = content[-1]
        if isinstance(last, dict) and last.get("type") == "text":
            text = last.get("text")
            if isinstance(text, str):
                exact = _OMITTED_BRIDGE_RE.match(text.strip())
                if exact:
                    cleaned["content"] = content[:-1]
                    return cleaned, int(exact.group(1))
                match = _OMITTED_STEPS_RE.search(text)
                if match:
                    new_last = dict(last)
                    new_last["text"] = text[: match.start()]
                    cleaned["content"] = [*content[:-1], new_last]
                    return cleaned, int(match.group(1))
    return cleaned, 0


def _attach_omitted_suffix(message: dict[str, Any], notice_text: str) -> dict[str, Any]:
    updated = copy.deepcopy(message)
    content = updated.get("content")
    if isinstance(content, str):
        updated["content"] = f"{content}\n\n{notice_text}" if content else notice_text
    elif isinstance(content, list):
        updated["content"] = [*content, {"type": "text", "text": notice_text}]
    else:
        updated["content"] = notice_text
    return updated


def _build_phase3_candidate(
    result: list[dict[str, Any]],
    total_len: int,
    dropped_indices: set[int],
    first_user_idx: int | None,
    leading_system_end: int,
    newly_omitted: int,
) -> list[dict[str, Any]]:
    candidate = [result[i] for i in range(total_len) if i not in dropped_indices]
    if newly_omitted <= 0:
        return candidate
    if first_user_idx is not None:
        clean_first, first_prior = _strip_omitted_suffix(candidate[first_user_idx])
        combined = first_prior + newly_omitted
        notice_text = f"[{combined} earlier step(s) omitted to stay within context window]"
        next_idx = first_user_idx + 1
        bridge_prior = _is_omitted_bridge(candidate[next_idx]) if next_idx < len(candidate) else 0
        if bridge_prior > 0:
            candidate[first_user_idx] = clean_first
            candidate[next_idx] = {
                "role": "assistant",
                "content": f"[{combined + bridge_prior} earlier step(s) omitted to stay within context window]",
            }
        elif next_idx < len(candidate) and candidate[next_idx].get("role") == "user":
            candidate[first_user_idx] = clean_first
            candidate.insert(next_idx, {"role": "assistant", "content": notice_text})
        else:
            candidate[first_user_idx] = _attach_omitted_suffix(clean_first, notice_text)
    elif (
        leading_system_end < len(candidate)
        and candidate[leading_system_end].get("role") == "user"
    ):
        clean_user, user_prior = _strip_omitted_suffix(candidate[leading_system_end])
        notice_text = (
            f"[{user_prior + newly_omitted} earlier step(s) omitted to stay within context window]"
        )
        candidate[leading_system_end] = _attach_omitted_suffix(clean_user, notice_text)
    else:
        notice_text = f"[{newly_omitted} earlier step(s) omitted to stay within context window]"
        candidate.insert(leading_system_end, {"role": "user", "content": notice_text})
    return candidate


def trim_conversation_for_context(
    messages: list[dict[str, Any]],
    *,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    tools: list[dict[str, Any]] | None = None,
    keep_recent_steps: int = 4,
    target_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Trim oldest tool outputs and steps so *messages* fit inside the model context budget.

    Never mutates *messages* in place and never splits an ``assistant(tool_calls)``
    message from its following ``tool`` responses.
    """
    budget = target_tokens if target_tokens is not None else prompt_token_budget(context_tokens)
    result = [copy.deepcopy(m) for m in messages]
    if estimate_messages_tokens(result, tools) <= budget:
        return result

    n = len(result)
    leading_system_end = 0
    while leading_system_end < n and result[leading_system_end].get("role") == "system":
        leading_system_end += 1

    first_user_idx: int | None = None
    for i in range(leading_system_end, n):
        if result[i].get("role") == "user":
            first_user_idx = i
            break

    latest_user_idx: int | None = None
    for i in range(n - 1, leading_system_end - 1, -1):
        if result[i].get("role") == "user" and not _is_image_tool_followup(result[i]):
            latest_user_idx = i
            break

    protected: set[int] = set(range(leading_system_end))
    for i in range(n):
        if result[i].get("role") == "system":
            protected.add(i)
    if first_user_idx is not None:
        protected.add(first_user_idx)
    if latest_user_idx is not None:
        protected.add(latest_user_idx)

    # Group messages into atomic step units starting after the task message.
    body_start = (first_user_idx + 1) if first_user_idx is not None else leading_system_end
    groups: list[list[int]] = []
    idx = body_start
    while idx < n:
        role = result[idx].get("role")
        if role == "assistant":
            grp = [idx]
            idx += 1
            while idx < n and (
                result[idx].get("role") == "tool" or _is_image_tool_followup(result[idx])
            ):
                grp.append(idx)
                idx += 1
            groups.append(grp)
        else:
            groups.append([idx])
            idx += 1

    recent_groups = groups[-keep_recent_steps:] if keep_recent_steps > 0 else []
    recent_indices: set[int] = set()
    for grp in recent_groups:
        recent_indices.update(grp)
    protected.update(recent_indices)

    # Phase 1: shorten oldest non-protected tool outputs first.
    for i in range(body_start, n):
        if i in protected:
            continue
        if result[i].get("role") == "tool" and isinstance(result[i].get("content"), str):
            shortened = _shorten_tool_content(result[i]["content"])
            if shortened != result[i]["content"]:
                result[i]["content"] = shortened
                if estimate_messages_tokens(result, tools) <= budget:
                    return result

    # Phase 2: omit old images and shorten old long assistant prose (keeping tool_calls).
    for i in range(body_start, n):
        if i in protected:
            continue
        if _replace_images_with_text(result[i]):
            if estimate_messages_tokens(result, tools) <= budget:
                return result
        if result[i].get("role") == "assistant" and isinstance(result[i].get("content"), str):
            shortened = _shorten_assistant_prose(result[i]["content"])
            if shortened != result[i]["content"]:
                result[i]["content"] = shortened
                if estimate_messages_tokens(result, tools) <= budget:
                    return result

    # Phase 3: drop oldest complete non-protected step groups atomically.
    dropped_indices: set[int] = set()
    dropped_groups = 0
    folded_omitted = 0
    for grp in groups:
        if any(i in protected for i in grp):
            continue
        dropped_indices.update(grp)
        bridge_count = _is_omitted_bridge(result[grp[0]]) if len(grp) == 1 else 0
        if bridge_count > 0:
            folded_omitted += bridge_count
        else:
            dropped_groups += 1
        candidate = _build_phase3_candidate(
            result,
            n,
            dropped_indices,
            first_user_idx,
            leading_system_end,
            folded_omitted + dropped_groups,
        )
        if estimate_messages_tokens(candidate, tools) <= budget:
            return candidate

    if folded_omitted + dropped_groups > 0:
        result = _build_phase3_candidate(
            result,
            n,
            dropped_indices,
            first_user_idx,
            leading_system_end,
            folded_omitted + dropped_groups,
        )

    # Phase 4 (last resort): shrink tool outputs, images, assistant prose, and large
    # tool-call arguments inside the remaining recent tail, then drop oldest tail groups.
    if estimate_messages_tokens(result, tools) <= budget:
        return result
    for limit in (1200, 240, 120):
        for i, msg in enumerate(result):
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str):
                shortened = _shorten_tool_content(msg["content"], limit=limit)
                if shortened != msg["content"]:
                    result[i]["content"] = shortened
                    if estimate_messages_tokens(result, tools) <= budget:
                        return result
        for i, msg in enumerate(result):
            if i == len(result) - 1 and not _is_image_tool_followup(msg):
                continue
            if _replace_images_with_text(msg):
                if estimate_messages_tokens(result, tools) <= budget:
                    return result

    for prose_limit, arg_limit in ((300, 1200), (120, 300)):
        for i, msg in enumerate(result):
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                shortened = _shorten_assistant_prose(content, limit=prose_limit)
                if shortened != content:
                    result[i]["content"] = shortened
                    if estimate_messages_tokens(result, tools) <= budget:
                        return result
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        continue
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str) and len(raw_args) > arg_limit:
                        replacement = json.dumps(
                            {
                                "_omitted": (
                                    f"{len(raw_args)} chars of tool arguments omitted "
                                    "to stay within context window"
                                )
                            }
                        )
                        if len(replacement) < len(raw_args):
                            fn["arguments"] = replacement
                            if estimate_messages_tokens(result, tools) <= budget:
                                return result

    # Last-last resort: drop oldest remaining step groups from the tail, keeping the last group.
    tail_n = len(result)
    tail_lead_end = 0
    while tail_lead_end < tail_n and result[tail_lead_end].get("role") == "system":
        tail_lead_end += 1
    tail_first_user: int | None = None
    for i in range(tail_lead_end, tail_n):
        if result[i].get("role") == "user":
            tail_first_user = i
            break
    tail_latest_user: int | None = None
    for i in range(tail_n - 1, tail_lead_end - 1, -1):
        if result[i].get("role") == "user" and not _is_image_tool_followup(result[i]):
            tail_latest_user = i
            break
    tail_body_start = (tail_first_user + 1) if tail_first_user is not None else tail_lead_end
    tail_groups: list[list[int]] = []
    t_idx = tail_body_start
    while t_idx < tail_n:
        if result[t_idx].get("role") == "assistant":
            grp = [t_idx]
            t_idx += 1
            while t_idx < tail_n and (
                result[t_idx].get("role") == "tool" or _is_image_tool_followup(result[t_idx])
            ):
                grp.append(t_idx)
                t_idx += 1
            tail_groups.append(grp)
        else:
            tail_groups.append([t_idx])
            t_idx += 1
    tail_protected: set[int] = set(range(tail_lead_end))
    for i in range(tail_n):
        if result[i].get("role") == "system":
            tail_protected.add(i)
    if tail_first_user is not None:
        tail_protected.add(tail_first_user)
    if tail_latest_user is not None:
        tail_protected.add(tail_latest_user)
    if tail_groups:
        tail_protected.update(tail_groups[-1])

    tail_dropped: set[int] = set()
    tail_dropped_groups = 0
    tail_folded = 0
    for grp in tail_groups:
        if any(i in tail_protected for i in grp):
            continue
        tail_dropped.update(grp)
        bridge_count = _is_omitted_bridge(result[grp[0]]) if len(grp) == 1 else 0
        if bridge_count > 0:
            tail_folded += bridge_count
        else:
            tail_dropped_groups += 1
        candidate = _build_phase3_candidate(
            result,
            tail_n,
            tail_dropped,
            tail_first_user,
            tail_lead_end,
            tail_folded + tail_dropped_groups,
        )
        if estimate_messages_tokens(candidate, tools) <= budget:
            return candidate
    if tail_folded + tail_dropped_groups > 0:
        result = _build_phase3_candidate(
            result,
            tail_n,
            tail_dropped,
            tail_first_user,
            tail_lead_end,
            tail_folded + tail_dropped_groups,
        )

    return result
