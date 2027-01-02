"""Sandboxed filesystem and shell tools for the arc-llama coding agent.

All operations are constrained to a project root directory. Paths that escape
that root (via .. or absolute paths outside the root) are rejected.

Tools can be registered dynamically through ``ToolRegistry`` so that user
skills and MCP-style extensions can extend the agent without modifying core
code.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from arc_llama.agent import landlock
from arc_llama.agent.context import (
    DEFAULT_MAX_TOOL_OUTPUT_CHARS,
    cap_tool_output,
    format_http_error,
)

GIT_MUTATION_COMMANDS = frozenset(
    {
        "git commit",
        "git push",
        "git pull",
        "git fetch",
        "git merge",
        "git rebase",
        "git reset",
        "git checkout",
        "git switch",
        "git branch",
        "git tag",
        "git stash",
        "git cherry-pick",
        "git revert",
    }
)

# Wrappers that prefix a command without changing what it ultimately invokes.
# Stripping them lets us catch e.g. `sudo git push` or `env git commit`. This is
# a guardrail, not a sandbox: we only unwrap a fixed, well-known set rather than
# trying to defeat arbitrary shell metaprogramming. Best-effort by design.
_COMMAND_WRAPPERS = frozenset({"sudo", "env", "command", "exec", "time", "nice", "xargs"})

# Shell operators that separate independent commands on one line. Splitting on
# these lets the denylist catch a mutation that happens after `&&`, `;`, `|`,
# etc. We deliberately keep this to single-character control operators; bash
# isms like `$(...)` or backticks are out of scope for a best-effort guard.
_SHELL_OPERATOR_RE = re.compile(r"[;|&]+")


class ToolError(Exception):
    """Raised when a tool cannot execute or violates safety rules."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class ToolResult:
    """Result returned from a tool execution."""

    content: str
    error: bool = False
    checkpoint_id: str | None = None
    # data: URLs the model should look at (page renders). Only vision models can use them.
    images: tuple[str, ...] = ()


@dataclass
class ToolContext:
    """Runtime dependencies made available to every tool handler."""

    root: Path
    client: httpx.AsyncClient
    extra: dict[str, Any] = field(default_factory=dict)
    checkpoint_store: Any | None = None
    run_id: str | None = None


@dataclass
class Tool:
    """Definition and handler for a single agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Any
    requires_confirmation: bool = False
    is_async: bool = False


class ToolRegistry:
    """Dynamic registry of agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool, replacing any existing tool with the same name."""
        self._tools[tool.name] = tool

    def register_function(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        *,
        requires_confirmation: bool = False,
    ) -> Any:
        """Decorator that registers a function as a tool.

        The decorated function is called as ``func(arguments, ctx)``. If the
        function is a coroutine it is awaited automatically.
        """

        def decorator(func: Any) -> Any:
            self.register(
                Tool(
                    name=name,
                    description=description,
                    parameters=parameters,
                    handler=func,
                    requires_confirmation=requires_confirmation,
                    is_async=inspect.iscoroutinefunction(func),
                )
            )
            return func

        return decorator

    def unregister(self, name: str) -> None:
        """Remove a tool from the registry."""
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        """Return the tool definition or None if it is not registered."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """Return the names of all registered tools."""
        return sorted(self._tools.keys())

    def select(
        self, include: frozenset[str] | None = None, exclude: frozenset[str] = frozenset()
    ) -> ToolRegistry:
        """A copy limited to ``include`` (when given) and without ``exclude``."""
        picked = ToolRegistry()
        for name, tool in self._tools.items():
            if (include is None or name in include) and name not in exclude:
                picked.register(tool)
        return picked

    @property
    def definitions(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool definitions for the LLM."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def requires_confirmation(self, name: str) -> bool:
        """Return True if the named tool should prompt for confirmation."""
        tool = self._tools.get(name)
        return tool.requires_confirmation if tool else False

    async def execute(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Execute a registered tool."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(f"Unknown tool: {name}", error=True)

        try:
            if tool.is_async:
                result = await tool.handler(arguments, ctx)
            else:
                result = await asyncio.to_thread(tool.handler, arguments, ctx)
        except ToolError as e:
            return ToolResult(str(e.message), error=True)
        except Exception as e:
            return ToolResult(f"Error executing {name}: {e}", error=True)

        if isinstance(result, ToolResult):
            if len(result.content) > DEFAULT_MAX_TOOL_OUTPUT_CHARS:
                capped = cap_tool_output(
                    result.content,
                    max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
                    hint="Use read_file with start_line/line_count or narrow the command to see the rest.",
                )
                return ToolResult(
                    content=capped,
                    error=result.error,
                    checkpoint_id=result.checkpoint_id,
                    images=result.images,
                )
            return result
        text = str(result)
        if len(text) > DEFAULT_MAX_TOOL_OUTPUT_CHARS:
            text = cap_tool_output(
                text,
                max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
                hint="Use read_file with start_line/line_count or narrow the command to see the rest.",
            )
        return ToolResult(text)


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

TOOLS = ToolRegistry()


def tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    *,
    requires_confirmation: bool = False,
) -> Any:
    """Decorator that registers a function on the global tool registry."""
    return TOOLS.register_function(
        name=name,
        description=description,
        parameters=parameters,
        requires_confirmation=requires_confirmation,
    )


# ---------------------------------------------------------------------------
# Individual tool implementations
# ---------------------------------------------------------------------------


def _resolve_path(path: str, root: Path) -> Path:
    """Resolve *path* under *root*, rejecting directory traversal.

    Accepts both relative paths and absolute paths that point inside *root*.
    Uses ``os.path.commonpath`` so drive-letter differences on Windows don't
    accidentally pass the ``relative_to`` check.
    """
    root = root.resolve()
    candidate = Path(path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()

    try:
        common = Path(os.path.commonpath([resolved, root]))
    except ValueError as e:
        # Different drives on Windows.
        raise ToolError(f"Path escapes project root: {path}") from e
    if common != root:
        raise ToolError(f"Path escapes project root: {path}")
    return resolved


def _git_mutation_prefix(command: str) -> str | None:
    """Return the matched git mutation prefix if *command* invokes one.

    This is a guardrail, not a sandbox: it blocks the obvious and the
    common-bypass forms of the git-mutating commands in
    ``GIT_MUTATION_COMMANDS``. It is not a complete shell parser and does not
    try to defeat arbitrary metaprogramming. The goal is to stop the agent from
    quietly rewriting history via the confirmation-gated ``run_command`` tool
    even when it wraps or chains the invocation.

    The matching pipeline is:

    1. Split the line on shell control operators (``;``, ``&&``, ``||``,
       ``|``) so a mutation after a separator is caught.
    2. For each segment, strip leading ``FOO=bar`` env-var assignments (as in
       ``FOO=1 git commit``) and unwrap a leading wrapper prefix
       (``sudo``, ``env``, ``command``, ``exec``, ``time``, ``nice``,
       ``xargs``) recursively.
    3. Collapse internal whitespace and lowercase before comparing against
       the denylist, so ``git\\tcommit`` or trailing spaces cannot slip past.

    Returns the matched prefix (e.g. ``"git commit"``) for reporting, or
    ``None`` if no segment resolves to a denied command.
    """
    for segment in _split_command_segments(command):
        normalized = _normalize_segment(segment)
        if normalized is None:
            continue
        for prefix in GIT_MUTATION_COMMANDS:
            if normalized == prefix or normalized.startswith(prefix + " "):
                return prefix
    return None


def _split_command_segments(command: str) -> list[str]:
    """Split *command* into independent shell segments on control operators.

    ``&&`` and ``||`` are two-character operators but ``re.split`` on ``[;|&]+``
    treats them as a single separator class, which is what we want here: any
    run of those characters is a boundary between two commands. Quoting is not
    honoured; a literal ``;`` inside a quoted string would split too. That is
    acceptable for a best-effort guard because over-splitting only risks a
    false *match*, never a missed one -- and we only match against a denylist
    of git mutations, so a false positive on a benign command is the safe
    direction.
    """
    return _SHELL_OPERATOR_RE.split(command)


def _normalize_segment(segment: str) -> str | None:
    """Strip env-var assignments and wrapper prefixes, return the core command.

    Returns None when the segment is empty after stripping.

    Leading ``KEY=VALUE`` pairs (the form the shell treats as transient env
    assignments to the following command, e.g. ``FOO=1 git commit``) are
    dropped. Wrappers in ``_COMMAND_WRAPPERS`` are unwrapped recursively so
    ``sudo git push`` and ``env FOO=1 git commit`` resolve to ``git push`` /
    ``git commit``. We stop unwrapping at the first token that is not a known
    wrapper and not an env assignment, so a wrapper named identically to a
    real binary the user might invoke (``time git status`` -- ``time`` is both
    a shell builtin and a binary) is still treated as a wrapper here. The
    trade-off is a rare false positive on a benign wrapped command, which is
    preferable to a missed mutation.
    """
    try:
        tokens = shlex.split(segment)
    except ValueError:
        # Unbalanced quotes / parse error: fall back to a naive whitespace
        # split rather than letting the whole line through unexamined. A
        # malformed segment is more likely to be noise than a deliberate
        # bypass, and normalizing conservatively still catches the obvious
        # forms.
        tokens = segment.split()
    while tokens:
        head = tokens[0]
        # Strip a leading env-var assignment: KEY=VALUE (VALUE may be empty).
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", head):
            tokens = tokens[1:]
            continue
        # Unwrap a single wrapper token; `env` may itself carry KEY=VALUE
        # args, which the loop above will strip on the next pass.
        if head in _COMMAND_WRAPPERS:
            tokens = tokens[1:]
            continue
        break
    if not tokens:
        return None
    # Collapse all internal whitespace and lowercase so `git\tcommit` and
    # `git  commit` match `git commit` from the denylist.
    return " ".join(tokens).lower()


_ENV_PREFIX_RE = re.compile(r"^\s*env(?:\s+|$)", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(
    r'^([A-Za-z_][A-Za-z0-9_]*)=(?:"([^"\r\n]*)"|\'([^\'\r\n]*)\'|([^\s"\'&|]*))(?:\s+|$)'
)
_ENV_ASSIGN_HEAD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _prepare_windows_command(command: str) -> str:
    """Translate the portable env wrapper for the Windows shell without mangling paths or quotes."""
    if sys.platform != "win32":
        return command
    prefix = _ENV_PREFIX_RE.match(command)
    if prefix is None:
        return command
    rest = command[prefix.end() :]
    assignments: list[tuple[str, str]] = []
    while True:
        match = _ENV_ASSIGN_RE.match(rest)
        if match is None:
            if _ENV_ASSIGN_HEAD_RE.match(rest):
                return command
            break
        key = match.group(1)
        value = (
            match.group(2)
            if match.group(2) is not None
            else match.group(3)
            if match.group(3) is not None
            else match.group(4) or ""
        )
        if '"' in value or "\r" in value or "\n" in value:
            return command
        assignments.append((key, value))
        rest = rest[match.end() :]
    if not rest.strip():
        return command
    if not assignments:
        return rest
    setters = " && ".join(f'set "{key}={value}"' for key, value in assignments)
    return f"{setters} && {rest}"


def _ensure_checkpoint(ctx: ToolContext) -> str | None:
    """Create a checkpoint before the first mutation in a run.

    Returns the checkpoint id, or None if checkpointing is not configured.
    """
    if ctx.checkpoint_store is None or ctx.run_id is None:
        return None
    key = "checkpoint_id"
    checkpoint_id = ctx.extra.get(key)
    if checkpoint_id:
        return checkpoint_id

    from arc_llama.agent.checkpoints import CheckpointStore

    if not isinstance(ctx.checkpoint_store, CheckpointStore):
        return None

    cp = ctx.checkpoint_store.create(ctx.run_id, ctx.root)
    ctx.extra[key] = cp.id
    return cp.id


def _append_skipped_note(
    content: str, checkpoint_id: str | None, skipped_files: list[str]
) -> str:
    if not skipped_files:
        return content
    return (
        f"{content}\nNote: checkpoint {checkpoint_id} skipped large file(s): "
        f"{', '.join(skipped_files)} (left untouched on restore)."
    )


async def _ensure_checkpoint_async(ctx: ToolContext) -> tuple[str | None, list[str]]:
    """Create a checkpoint off the event loop before the first mutation in a run."""
    if ctx.checkpoint_store is None or ctx.run_id is None:
        return None, []
    key = "checkpoint_id"
    checkpoint_id = ctx.extra.get(key)
    if checkpoint_id:
        return checkpoint_id, []

    from arc_llama.agent.checkpoints import CheckpointStore

    if not isinstance(ctx.checkpoint_store, CheckpointStore):
        return None, []

    cp = await asyncio.to_thread(ctx.checkpoint_store.create, ctx.run_id, ctx.root)
    ctx.extra[key] = cp.id
    return cp.id, cp.skipped_files


def _validate_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _fit_sliced_lines(
    lines: list[str],
    first: int,
    end: int,
    total_lines: int,
    total_chars: int,
    path: str,
    line_count: int | None,
    max_chars: int,
) -> ToolResult:
    if max_chars <= 0:
        return ToolResult("")
    selected = lines[first - 1 : end]
    next_hint_count = line_count if line_count is not None else 200

    def _make_footer(shown_end: int, shown_len: int) -> str:
        omitted = total_chars - shown_len
        next_line = shown_end + 1
        if shown_end < total_lines:
            return (
                f"[Showing lines {first}-{shown_end} of {total_lines} "
                f"({omitted} chars omitted). "
                f"Call read_file(path={path!r}, start_line={next_line}, "
                f"line_count={next_hint_count}) to read the rest.]"
            )
        return (
            f"[Showing lines {first}-{shown_end} of {total_lines} "
            f"({omitted} chars omitted).]"
        )

    first_line_text = selected[0]
    probe_footer = _make_footer(first, min(len(first_line_text), max_chars))
    if len(probe_footer) >= max_chars:
        return ToolResult(probe_footer[:max_chars])
    avail = max_chars - len(probe_footer) - 1
    if len(first_line_text) > avail:
        # Single line exceeds budget: emit partial slice of that line plus footer.
        def _make_partial_footer(shown_len: int) -> str:
            omitted = total_chars - shown_len
            if total_lines > first:
                return (
                    f"[Showing lines {first}-{first} of {total_lines} "
                    f"(partial line; {omitted} chars omitted). "
                    f"Call read_file(path={path!r}, start_line={first + 1}, "
                    f"line_count={next_hint_count}) to read the rest.]"
                )
            return (
                f"[Showing lines {first}-{first} of {total_lines} "
                f"(partial line; {omitted} chars omitted).]"
            )

        shown_budget = max(0, avail)
        shown = first_line_text[:shown_budget]
        footer = ""
        for _ in range(3):
            footer = _make_partial_footer(len(shown))
            if len(footer) >= max_chars:
                return ToolResult(footer[:max_chars])
            next_budget = max(0, max_chars - len(footer) - 1)
            if len(shown) <= next_budget and next_budget == shown_budget:
                break
            shown_budget = next_budget
            shown = first_line_text[:shown_budget]
        footer = _make_partial_footer(len(shown))
        if len(shown) + 1 + len(footer) > max_chars:
            shown = first_line_text[: max(0, max_chars - len(footer) - 1)]
            footer = _make_partial_footer(len(shown))
        if len(shown) + 1 + len(footer) > max_chars:
            return ToolResult(footer[:max_chars])
        return ToolResult(f"{shown}\n{footer}" if shown else footer[:max_chars])

    kept = 0
    running = 0
    for ln in selected:
        if running + len(ln) > max_chars:
            break
        running += len(ln)
        kept += 1
    while kept > 1:
        shown = "".join(selected[:kept])
        shown_end = first + kept - 1
        footer = _make_footer(shown_end, len(shown))
        joiner = "" if shown.endswith("\n") else "\n"
        candidate = f"{shown}{joiner}{footer}"
        if len(candidate) <= max_chars:
            return ToolResult(candidate)
        overflow = len(candidate) - max_chars
        avg_line = max(1, running // kept)
        drop = max(1, (overflow + avg_line - 1) // avg_line)
        kept = max(1, kept - drop)
        running = sum(len(ln) for ln in selected[:kept])

    shown = selected[0]
    footer = _make_footer(first, len(shown))
    joiner = "" if shown.endswith("\n") else "\n"
    candidate = f"{shown}{joiner}{footer}"
    if len(candidate) <= max_chars:
        return ToolResult(candidate)
    # Trim a partial slice (e.g. CR-terminated line whose joiner added 1 char) instead of dropping it.
    partial_budget = max(0, max_chars - len(footer) - 1)
    if partial_budget > 0:
        partial = shown[:partial_budget]
        partial_footer = _make_footer(first, len(partial))
        partial_cand = f"{partial}\n{partial_footer}"
        if len(partial_cand) <= max_chars:
            return ToolResult(partial_cand)
    return ToolResult(footer[:max_chars])


_UNIVERSAL_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


def read_file(
    path: str,
    root: Path,
    start_line: int | None = None,
    line_count: int | None = None,
    *,
    max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
) -> ToolResult:
    """Read the contents (or a 1-based line slice) of a single file."""
    if start_line is not None:
        try:
            start_line = _validate_positive_int(start_line, "start_line")
        except ValueError as e:
            return ToolResult(f"Error: {e}", error=True)
    if line_count is not None:
        try:
            line_count = _validate_positive_int(line_count, "line_count")
        except ValueError as e:
            return ToolResult(f"Error: {e}", error=True)
    try:
        target = _resolve_path(path, root)
    except ToolError as e:
        return ToolResult(str(e), error=True)
    if not target.exists():
        return ToolResult(f"Error: file not found: {path}", error=True)
    if target.is_dir():
        return ToolResult(f"Error: {path} is a directory", error=True)
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return ToolResult(f"Error reading {path}: {e}", error=True)

    if start_line is None and line_count is None and len(text) <= max_chars:
        return ToolResult(text)

    lines = _UNIVERSAL_LINE_RE.findall(text)
    total_lines = len(lines)
    total_chars = len(text)
    if total_lines == 0:
        if start_line is not None and start_line > 1:
            return ToolResult(
                f"Error: start_line {start_line} is past the end of empty file {path}.",
                error=True,
            )
        return ToolResult("")

    first = start_line if start_line is not None else 1
    if first > total_lines:
        return ToolResult(
            f"Error: start_line {first} is past the end of {path} ({total_lines} lines).",
            error=True,
        )
    end = total_lines if line_count is None else min(total_lines, first + line_count - 1)
    joined = "".join(lines[first - 1 : end])

    if len(joined) <= max_chars:
        if end < total_lines:
            omitted = total_chars - len(joined)
            next_hint_count = line_count if line_count is not None else 200
            footer = (
                f"[Showing lines {first}-{end} of {total_lines} "
                f"({omitted} chars omitted). "
                f"Call read_file(path={path!r}, start_line={end + 1}, "
                f"line_count={next_hint_count}) to read the rest.]"
            )
            joiner = "" if (not joined or joined.endswith("\n")) else "\n"
            candidate = f"{joined}{joiner}{footer}"
            if len(candidate) <= max_chars:
                return ToolResult(candidate)
            return _fit_sliced_lines(
                lines, first, end, total_lines, total_chars, path, line_count, max_chars
            )
        return ToolResult(joined)

    return _fit_sliced_lines(
        lines, first, end, total_lines, total_chars, path, line_count, max_chars
    )


def patch_file_bytes(
    target: Path,
    old_string: str,
    new_string: str,
    *,
    replace_all: bool = False,
    max_bytes: int | None = None,
) -> tuple[bytes, int]:
    """Apply a surgical search/replace edit preserving original encoding and line endings.

    Returns ``(updated_bytes, replacement_count)``. Raises ``ValueError`` with a
    plain-text explanation if the edit cannot be matched or encoded losslessly.
    """
    if not old_string:
        raise ValueError("old_string must not be empty")
    raw = target.read_bytes()
    try:
        text = raw.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
        encoding = "latin-1"

    if encoding != "utf-8" and "\ufffd" in old_string:
        raise ValueError(
            "old_string contains replacement characters that cannot match a non-UTF-8 file"
        )

    eol = "\r\n" if "\r\n" in text else "\n"
    old_match = old_string
    new_match = new_string
    if eol == "\r\n":
        if old_match not in text and "\n" in old_match:
            candidate = old_match.replace("\r\n", "\n").replace("\n", "\r\n")
            if candidate in text:
                old_match = candidate
        if "\n" in new_match and "\r\n" not in new_match:
            new_match = new_match.replace("\n", "\r\n")

    if old_match not in text:
        raise ValueError(f"old_string not found in {target.name}")

    count = text.count(old_match)
    if not replace_all and count > 1:
        raise ValueError(
            f"old_string occurs {count} times in {target.name}; "
            "set replace_all=true to replace all occurrences"
        )

    updated = (
        text.replace(old_match, new_match)
        if replace_all
        else text.replace(old_match, new_match, 1)
    )
    try:
        out_bytes = updated.encode(encoding)
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"new_string contains characters that cannot be encoded in {encoding}"
        ) from exc

    if max_bytes is not None and len(out_bytes) > max_bytes:
        raise ValueError(f"Patched file exceeds the size limit ({max_bytes} bytes)")

    return out_bytes, count if replace_all else 1


def apply_patch(
    path: str,
    old_string: str,
    new_string: str,
    root: Path,
    replace_all: bool = False,
) -> ToolResult:
    """Apply a surgical search/replace edit to a single file."""
    try:
        target = _resolve_path(path, root)
    except ToolError as e:
        return ToolResult(str(e), error=True)
    if not target.exists():
        return ToolResult(f"Error: file not found: {path}", error=True)
    if target.is_dir():
        return ToolResult(f"Error: {path} is a directory", error=True)
    try:
        out_bytes, replaced = patch_file_bytes(
            target, old_string, new_string, replace_all=replace_all
        )
    except ValueError as e:
        return ToolResult(f"Error: {e}", error=True)
    except OSError as e:
        return ToolResult(f"Error reading {path}: {e}", error=True)

    try:
        target.write_bytes(out_bytes)
    except OSError as e:
        return ToolResult(f"Error writing {path}: {e}", error=True)

    return ToolResult(f"Patched {path} ({replaced} replacement(s))")


@tool(
    name="read_file",
    description=(
        "Read the contents of a single file relative to the project root. "
        "Large files are truncated; pass start_line and line_count to read a section."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the file."},
            "start_line": {
                "type": "integer",
                "description": "Optional 1-based line number to start reading from.",
            },
            "line_count": {
                "type": "integer",
                "description": "Optional maximum number of lines to read.",
            },
        },
        "required": ["path"],
    },
)
def _read_file_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return read_file(
        arguments.get("path", ""),
        ctx.root,
        start_line=arguments.get("start_line"),
        line_count=arguments.get("line_count"),
    )


def read_multiple_files(paths: list[str], root: Path) -> ToolResult:
    """Read several files and return them in one result."""
    parts = []
    for p in paths:
        res = read_file(p, root)
        header = f"===== {p} ====="
        parts.append(header)
        parts.append(res.content)
    return ToolResult(
        cap_tool_output(
            "\n\n".join(parts),
            max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            hint="Call read_file on individual paths with start_line/line_count to read more.",
        )
    )


@tool(
    name="read_multiple_files",
    description="Read the contents of several files at once.",
    parameters={
        "type": "object",
        "properties": {
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of relative file paths.",
            },
        },
        "required": ["paths"],
    },
)
def _read_multiple_files_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return read_multiple_files(arguments.get("paths", []), ctx.root)


async def read_pdf(path: str, root: Path, client: httpx.AsyncClient) -> ToolResult:
    """Extract text from a PDF file using the /admin/parse-pdf endpoint."""
    try:
        target = _resolve_path(path, root)
    except ToolError as e:
        return ToolResult(str(e), error=True)
    if not target.exists():
        return ToolResult(f"Error: file not found: {path}", error=True)
    if not target.is_file():
        return ToolResult(f"Error: {path} is not a file", error=True)
    if target.suffix.lower() != ".pdf":
        return ToolResult(f"Error: only PDF files are supported: {path}", error=True)

    try:
        content = target.read_bytes()
        files = {"file": (target.name, io.BytesIO(content), "application/pdf")}
        response = await client.post("/admin/parse-pdf", files=files)
        response.raise_for_status()
        data = response.json()
        return ToolResult(
            cap_tool_output(
                data.get("text", ""),
                max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
                hint="PDF text was truncated to fit context.",
            )
        )
    except httpx.HTTPStatusError as e:
        return ToolResult(f"Error calling PDF parser: {format_http_error(e.response)}", error=True)
    except httpx.HTTPError as e:
        return ToolResult(f"Error calling PDF parser: {e}", error=True)
    except Exception as e:
        return ToolResult(f"Error reading PDF: {e}", error=True)


@tool(
    name="read_pdf",
    description="Extract text from a PDF file relative to the project root.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the PDF file."},
        },
        "required": ["path"],
    },
)
async def _read_pdf_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return await read_pdf(arguments.get("path", ""), ctx.root, ctx.client)


def write_file(path: str, content: str, root: Path) -> ToolResult:
    """Write *content* to *path* under *root*."""
    try:
        target = _resolve_path(path, root)
    except ToolError as e:
        return ToolResult(str(e), error=True)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as e:
        return ToolResult(f"Error writing {path}: {e}", error=True)
    return ToolResult(f"Wrote {path}")


async def _run_edit_in_thread(fn: Any, *args: Any) -> Any:
    """Run a file edit off the event loop; if cancelled, wait for completion first."""
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not task.cancelled():
            task.exception()
        raise asyncio.CancelledError
    return task.result()


@tool(
    name="write_file",
    description="Write text to a file. Creates parent directories if needed.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to write."},
            "content": {"type": "string", "description": "Full file contents."},
        },
        "required": ["path", "content"],
    },
    requires_confirmation=True,
)
async def _write_file_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    checkpoint_id, skipped_files = await _ensure_checkpoint_async(ctx)
    result = await _run_edit_in_thread(
        write_file,
        arguments.get("path", ""),
        arguments.get("content", ""),
        ctx.root,
    )
    return ToolResult(
        content=_append_skipped_note(result.content, checkpoint_id, skipped_files),
        error=result.error,
        checkpoint_id=checkpoint_id,
    )


@tool(
    name="apply_patch",
    description="Apply a surgical search/replace edit to a file. "
    "old_string must match exactly once unless replace_all is true.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the file."},
            "old_string": {
                "type": "string",
                "description": "Exact text to replace.",
            },
            "new_string": {
                "type": "string",
                "description": "Replacement text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of just the first.",
            },
        },
        "required": ["path", "old_string", "new_string"],
    },
    requires_confirmation=True,
)
async def _apply_patch_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    checkpoint_id, skipped_files = await _ensure_checkpoint_async(ctx)
    result = await _run_edit_in_thread(
        apply_patch,
        arguments.get("path", ""),
        arguments.get("old_string", ""),
        arguments.get("new_string", ""),
        ctx.root,
        bool(arguments.get("replace_all", False)),
    )
    return ToolResult(
        content=_append_skipped_note(result.content, checkpoint_id, skipped_files),
        error=result.error,
        checkpoint_id=checkpoint_id,
    )


def list_directory(path: str, root: Path) -> ToolResult:
    """List the contents of a directory."""
    target = _resolve_path(path, root)
    if not target.exists():
        return ToolResult(f"Error: directory not found: {path}", error=True)
    if not target.is_dir():
        return ToolResult(f"Error: {path} is not a directory", error=True)
    try:
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError as e:
        return ToolResult(f"Error listing {path}: {e}", error=True)
    lines = []
    for entry in entries:
        marker = "D" if entry.is_dir() else "F"
        lines.append(f"{marker} {entry.name}")
    return ToolResult(
        cap_tool_output(
            "\n".join(lines) if lines else "(empty directory)",
            max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            hint="List a specific subdirectory or narrow with search_files.",
        )
    )


@tool(
    name="list_directory",
    description="List files and directories in a relative path.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative directory path (default '.')."},
        },
    },
)
def _list_directory_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return list_directory(arguments.get("path", "."), ctx.root)


def _process_group_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _kill_process_tree(pid: int, proc: subprocess.Popen[Any] | None = None) -> None:
    """Terminate a command's entire process group (POSIX) or tree (Windows)."""
    if pid <= 0:
        return
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                capture_output=True,
                check=False,
                timeout=5.0,
            )
            return
        except (OSError, subprocess.SubprocessError):
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            return
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    deadline = time.monotonic() + 0.3
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except (ProcessLookupError, PermissionError, OSError):
            return
        time.sleep(0.02)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _force_kill_process_tree(pid: int, proc: subprocess.Popen[Any] | None = None) -> None:
    if pid <= 0:
        return
    if sys.platform == "win32":
        _kill_process_tree(pid, proc=proc)
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _format_command_result(
    stdout: str,
    stderr: str,
    returncode: int | None,
    *,
    sandboxed: bool,
) -> ToolResult:
    output = ""
    if stdout:
        output += stdout
    if stderr:
        if output:
            output += "\n"
        output += f"[stderr]\n{stderr}"
    if returncode != 0:
        output += f"\n[exit code {returncode}]"
        lowered = output.lower()
        if sandboxed and ("permission denied" in lowered or "read-only file system" in lowered):
            output += "\n[sandbox: commands can only write inside the project folder, temp folders and the user cache folder]"
    if not sandboxed and landlock.status() == "unavailable":
        output += "\n" + landlock.UNAVAILABLE_NOTE
    return ToolResult(
        cap_tool_output(
            output.strip(),
            max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            keep_tail=True,
            hint="Narrow the command (e.g. head/tail/grep or target one test) to see the omitted part.",
        ),
        error=returncode != 0,
    )


def _prepare_command_invocation(
    command: str, root: Path
) -> tuple[str | list[str], bool, bool, dict[str, str]]:
    env = os.environ.copy()
    if sys.platform != "win32":
        env.update({"PS1": "", "TERM": "dumb"})
    shell_command: str | list[str] = _prepare_windows_command(command)
    use_shell = True
    sandboxed = sys.platform != "win32" and landlock.enabled()
    if sandboxed:
        shell_command, use_shell = landlock.wrap(["/bin/sh", "-c", command], root), False
    return shell_command, use_shell, sandboxed, env


def run_command(command: str, root: Path, timeout: float = 60.0) -> ToolResult:
    """Run a shell command with *root* as the working directory."""
    bad_prefix = _git_mutation_prefix(command)
    if bad_prefix:
        return ToolResult(
            f"Error: git history-mutating command '{bad_prefix}' is not allowed.",
            error=True,
        )
    shell_command, use_shell, sandboxed, env = _prepare_command_invocation(command, root)
    try:
        proc = subprocess.Popen(
            shell_command,
            shell=use_shell,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            **_process_group_kwargs(),
        )
    except OSError as e:
        return ToolResult(f"Error running command: {e}", error=True)

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc.pid, proc=proc)
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            _force_kill_process_tree(proc.pid, proc=proc)
            try:
                proc.communicate(timeout=1.0)
            except subprocess.TimeoutExpired:
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
        return ToolResult(
            f"Error: command timed out after {timeout}s: {command}",
            error=True,
        )
    except KeyboardInterrupt:
        try:
            _kill_process_tree(proc.pid, proc=proc)
            proc.communicate(timeout=1.0)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            _force_kill_process_tree(proc.pid, proc=proc)
            try:
                proc.communicate(timeout=1.0)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
        raise

    return _format_command_result(stdout, stderr, proc.returncode, sandboxed=sandboxed)


async def _kill_and_reap_async(proc: asyncio.subprocess.Process) -> None:
    group_alive = sys.platform != "win32"
    try:
        if sys.platform == "win32":
            await asyncio.to_thread(_kill_process_tree, proc.pid)
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                group_alive = False
            if group_alive:
                deadline = time.monotonic() + 0.3
                if proc.returncode is None:
                    remaining = max(0.0, deadline - time.monotonic())
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=remaining)
                    except (asyncio.TimeoutError, TimeoutError):
                        pass
                while True:
                    try:
                        os.killpg(proc.pid, 0)
                    except ProcessLookupError:
                        group_alive = False
                        break
                    except (PermissionError, OSError):
                        group_alive = False
                        break
                    if time.monotonic() >= deadline:
                        break
                    await asyncio.sleep(0.02)
                if group_alive:
                    _force_kill_process_tree(proc.pid)
        try:
            await asyncio.wait_for(proc.communicate(), timeout=2.0)
        except (asyncio.TimeoutError, TimeoutError, asyncio.CancelledError):
            if sys.platform == "win32":
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
            elif group_alive:
                _force_kill_process_tree(proc.pid)
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except (asyncio.TimeoutError, TimeoutError, asyncio.CancelledError):
                pass
    except asyncio.CancelledError:
        if sys.platform != "win32" and group_alive:
            _force_kill_process_tree(proc.pid)
        raise
    finally:
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.feed_eof()


async def run_command_async(command: str, root: Path, timeout: float = 60.0) -> ToolResult:
    """Run a shell command asynchronously without blocking the event loop."""
    bad_prefix = _git_mutation_prefix(command)
    if bad_prefix:
        return ToolResult(
            f"Error: git history-mutating command '{bad_prefix}' is not allowed.",
            error=True,
        )
    shell_command, use_shell, sandboxed, env = _prepare_command_invocation(command, root)
    try:
        if use_shell:
            assert isinstance(shell_command, str)
            proc = await asyncio.create_subprocess_shell(
                shell_command,
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                **_process_group_kwargs(),
            )
        else:
            assert isinstance(shell_command, list)
            proc = await asyncio.create_subprocess_exec(
                *shell_command,
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                **_process_group_kwargs(),
            )
    except OSError as e:
        return ToolResult(f"Error running command: {e}", error=True)

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (asyncio.TimeoutError, TimeoutError):
        await _kill_and_reap_async(proc)
        return ToolResult(
            f"Error: command timed out after {timeout}s: {command}",
            error=True,
        )
    except asyncio.CancelledError:
        task = asyncio.create_task(_kill_and_reap_async(proc))
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if sys.platform != "win32":
                    _force_kill_process_tree(proc.pid)
        if not task.cancelled():
            task.exception()
        raise

    return _format_command_result(
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
        proc.returncode,
        sandboxed=sandboxed,
    )


@tool(
    name="run_command",
    description="Run a shell command in the project root and return stdout/stderr.",
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to run."},
        },
        "required": ["command"],
    },
    requires_confirmation=True,
)
async def _run_command_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return await run_command_async(arguments.get("command", ""), ctx.root)


def search_files(pattern: str, root: Path, path_glob: str = "*") -> ToolResult:
    """Search file contents under *root* for *pattern*.

    Uses a simple line-by-line grep. *path_glob* filters files, e.g. '*.py'.
    """
    matches: list[str] = []
    root = root.resolve()
    try:
        for p in sorted(root.rglob(path_glob)):
            # A link or a ".." in the glob can lead outside the project.
            if not p.is_file() or not p.resolve().is_relative_to(root):
                continue
            # Skip very large files and binary files.
            if p.stat().st_size > 2 * 1024 * 1024:
                continue
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f, start=1):
                        if pattern in line:
                            rel = p.relative_to(root).as_posix()
                            matches.append(f"{rel}:{i}: {line.rstrip()}")
            except OSError:
                continue
    except OSError as e:
        return ToolResult(f"Error searching files: {e}", error=True)
    if not matches:
        return ToolResult(f"No matches for '{pattern}'")
    return ToolResult(
        cap_tool_output(
            "\n".join(matches[:200]),
            max_chars=DEFAULT_MAX_TOOL_OUTPUT_CHARS,
            hint="Narrow pattern or path_glob to see fewer matches.",
        )
    )


@tool(
    name="search_files",
    description="Search file contents for a literal string under the project root.",
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Text to search for."},
            "path_glob": {
                "type": "string",
                "description": "Optional glob to filter files, e.g. '*.py'.",
            },
        },
        "required": ["pattern"],
    },
)
def _search_files_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return search_files(
        arguments.get("pattern", ""),
        ctx.root,
        arguments.get("path_glob", "*"),
    )


@tool(
    name="ask_user",
    description=(
        "Ask the user a question and wait for the answer. Use it when you are blocked on a choice only "
        "the user can make (which approach, which file, what they meant), instead of guessing. Offer 2-4 "
        "short options; the user can also type their own answer. Do not ask about things you can find out "
        "by reading the project."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "The complete question."},
            "header": {"type": "string", "description": "Very short label for the question (max 30 chars)."},
            "options": {
                "type": "array",
                "description": "The choices to offer.",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "description": "Choice text (1-5 words)."},
                        "description": {"type": "string", "description": "What choosing it means."},
                    },
                    "required": ["label"],
                },
            },
            "multiple": {"type": "boolean", "description": "Allow picking more than one option."},
        },
        "required": ["question"],
    },
)
def _ask_user_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    # The agent loop answers this itself when someone can see the question; reaching here means nobody can.
    return ToolResult("Nobody can answer questions here. Make a sensible choice and say which you made.", error=True)


# ---------------------------------------------------------------------------
# Chat-history tools (require chat_store in ToolContext.extra)
# ---------------------------------------------------------------------------


@tool(
    name="list_chats",
    description="List saved chat conversations ordered by most recently updated first. Optionally filter by folder.",
    parameters={
        "type": "object",
        "properties": {
            "folder": {
                "type": "string",
                "description": "Optional folder name to filter by. Omit to list all folders.",
            },
        },
    },
)
def _list_chats_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    store = ctx.extra.get("chat_store")
    if store is None:
        return ToolResult("Chat history is not available in this environment.", error=True)
    folder = arguments.get("folder")
    summaries = [c.summary() for c in store.list_chats(folder=folder)]
    return ToolResult(json.dumps(summaries, indent=2))


@tool(
    name="read_chat",
    description="Read the full contents of a saved chat by its id.",
    parameters={
        "type": "object",
        "properties": {
            "chat_id": {"type": "string", "description": "The id of the chat to read."},
        },
        "required": ["chat_id"],
    },
)
def _read_chat_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    store = ctx.extra.get("chat_store")
    if store is None:
        return ToolResult("Chat history is not available in this environment.", error=True)
    chat = store.get(arguments.get("chat_id", ""))
    if chat is None:
        return ToolResult("Chat not found.", error=True)
    return ToolResult(json.dumps(chat.to_dict(), indent=2))


@tool(
    name="search_chats",
    description="Search saved chat titles and messages for a keyword or phrase. Optionally restrict to a folder.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keyword or phrase to search for."},
            "limit": {
                "type": "integer",
                "description": "Maximum number of chats to return (default 20).",
            },
            "folder": {
                "type": "string",
                "description": "Optional folder name to restrict the search to.",
            },
        },
        "required": ["query"],
    },
)
def _search_chats_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    store = ctx.extra.get("chat_store")
    if store is None:
        return ToolResult("Chat history is not available in this environment.", error=True)
    query = arguments.get("query", "")
    limit = int(arguments.get("limit", 20))
    folder = arguments.get("folder")
    results = store.search(query, limit=limit, folder=folder)
    payload = [
        {"chat": chat.summary(), "matching_message_indices": indices} for chat, indices in results
    ]
    return ToolResult(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Checkpoint tools (require checkpoint_store in ToolContext)
# ---------------------------------------------------------------------------


@tool(
    name="list_checkpoints",
    description="List checkpoints for the current agent run, oldest first.",
    parameters={"type": "object", "properties": {}},
)
def _list_checkpoints_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from arc_llama.agent.checkpoints import CheckpointStore

    if ctx.checkpoint_store is None or ctx.run_id is None:
        return ToolResult("Checkpointing is not available in this environment.", error=True)
    if not isinstance(ctx.checkpoint_store, CheckpointStore):
        return ToolResult("Checkpointing is not available in this environment.", error=True)

    checkpoints = ctx.checkpoint_store.list(ctx.run_id)
    payload = [
        {
            "id": cp.id,
            "created_at": cp.created_at,
            "files": cp.files,
            **({"skipped_files": cp.skipped_files} if cp.skipped_files else {}),
        }
        for cp in checkpoints
    ]
    return ToolResult(json.dumps(payload, indent=2))


@tool(
    name="restore_checkpoint",
    description="Restore the project root to a previous checkpoint.",
    parameters={
        "type": "object",
        "properties": {
            "checkpoint_id": {
                "type": "string",
                "description": "The id of the checkpoint to restore.",
            },
        },
        "required": ["checkpoint_id"],
    },
    requires_confirmation=True,
)
def _restore_checkpoint_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from arc_llama.agent.checkpoints import CheckpointStore

    if ctx.checkpoint_store is None or ctx.run_id is None:
        return ToolResult("Checkpointing is not available in this environment.", error=True)
    if not isinstance(ctx.checkpoint_store, CheckpointStore):
        return ToolResult("Checkpointing is not available in this environment.", error=True)

    checkpoint_id = arguments.get("checkpoint_id", "")
    try:
        skipped = ctx.checkpoint_store.restore(ctx.run_id, checkpoint_id, ctx.root)
    except FileNotFoundError as e:
        return ToolResult(str(e), error=True)
    except Exception as e:
        return ToolResult(f"Error restoring checkpoint: {e}", error=True)
    if skipped:
        return ToolResult(
            f"Restored checkpoint {checkpoint_id}. Left untouched: {', '.join(skipped)}"
        )
    return ToolResult(f"Restored checkpoint {checkpoint_id}")


@tool(
    name="repo_map",
    description="Return a concise symbol-level map of the project codebase.",
    parameters={"type": "object", "properties": {}},
)
def _repo_map_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from arc_llama.agent.repo_map import build_repo_map

    return ToolResult(build_repo_map(ctx.root))


@tool(
    name="semantic_search",
    description="Search the codebase using local semantic embeddings (requires the 'semantic' extra).",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural language query, e.g. 'where is authentication handled?'",
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of results (default 5).",
            },
        },
        "required": ["query"],
    },
)
def _semantic_search_tool(arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from arc_llama.agent.repo_map import SemanticIndex

    index = ctx.extra.get("semantic_index")
    if index is None:
        # Fallback to a local index directory adjacent to the project root.
        index = SemanticIndex(ctx.root / ".arc_llama_semantic_index")
        ctx.extra["semantic_index"] = index
    try:
        results = index.search(
            ctx.root, arguments.get("query", ""), top_k=int(arguments.get("top_k", 5))
        )
    except RuntimeError as e:
        return ToolResult(str(e), error=True)
    except Exception as e:
        return ToolResult(f"Semantic search failed: {e}", error=True)
    return ToolResult(json.dumps(results, indent=2))


# ---------------------------------------------------------------------------
# Backwards-compatible exports
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS = TOOLS.definitions


async def execute_tool(
    name: str,
    arguments: dict[str, Any],
    root: Path,
    client: httpx.AsyncClient,
) -> ToolResult:
    """Dispatch a tool call to the appropriate implementation.

    This function is kept for backwards compatibility. New code should use
    ``TOOLS.execute`` with a ``ToolContext``.
    """
    ctx = ToolContext(root=root, client=client)
    return await TOOLS.execute(name, arguments, ctx)
