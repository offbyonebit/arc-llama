"""Tests for the agent tool sandbox."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from arc_llama.agent.tools import (
    apply_patch,
    list_directory,
    read_file,
    read_pdf,
    run_command,
    search_files,
    write_file,
)


@pytest.fixture
def tmp_root(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')\n")
    (tmp_path / "README.md").write_text("# Project\n")
    (tmp_path / "nested" / "deep").mkdir(parents=True)
    (tmp_path / "nested" / "deep" / "file.txt").write_text("deep content\n")
    return tmp_path


def test_read_file_relative(tmp_root: Path) -> None:
    res = read_file("src/main.py", tmp_root)
    assert not res.error
    assert res.content == "print('hello')\n"


def test_read_file_absolute_inside_root(tmp_root: Path) -> None:
    res = read_file(str(tmp_root / "README.md"), tmp_root)
    assert not res.error
    assert res.content == "# Project\n"


def test_read_file_outside_root(tmp_root: Path) -> None:
    res = read_file("../outside.txt", tmp_root)
    assert res.error
    assert "escapes project root" in res.content


def test_write_file_and_read_back(tmp_root: Path) -> None:
    res = write_file("new/file.txt", "new content", tmp_root)
    assert not res.error
    assert (tmp_root / "new" / "file.txt").read_text() == "new content"


def test_write_file_outside_root(tmp_root: Path) -> None:
    res = write_file("../../evil.txt", "bad", tmp_root)
    assert res.error
    assert "escapes project root" in res.content


def test_list_directory(tmp_root: Path) -> None:
    res = list_directory(".", tmp_root)
    assert not res.error
    lines = res.content.split("\n")
    assert any("D README.md" not in line and "README.md" in line for line in lines)
    assert any("D nested" in line for line in lines)
    assert any("D src" in line for line in lines)


def test_list_directory_nested(tmp_root: Path) -> None:
    res = list_directory("nested/deep", tmp_root)
    assert not res.error
    assert "file.txt" in res.content


def test_run_command_echo(tmp_root: Path) -> None:
    res = run_command("echo hello", tmp_root)
    assert not res.error
    assert "hello" in res.content


def test_run_command_cwd_is_root(tmp_root: Path) -> None:
    # Use the interpreter's own cwd report rather than a shell builtin like
    # `pwd` — on the Windows CI runner that resolves to Git Bash's pwd.exe,
    # which prints an MSYS-style path ("/c/Users/...") instead of a native
    # Windows one, even though the actual cwd is correct.
    res = run_command(f'"{sys.executable}" -c "import os; print(os.getcwd())"', tmp_root)
    assert not res.error
    assert str(tmp_root) in res.content


def test_run_command_blocks_git_commit(tmp_root: Path) -> None:
    res = run_command("git commit -m test", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_push(tmp_root: Path) -> None:
    res = run_command("git push origin main", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_allows_git_status(tmp_root: Path) -> None:
    res = run_command("git status", tmp_root)
    # git status is allowed, but may fail because no repo; that's a normal error
    assert "git history-mutating" not in res.content


# --- Guard bypass regressions ------------------------------------------------
# The git-mutation denylist is best-effort, not a sandbox. These tests pin the
# common bypasses that the guard is expected to catch: extra whitespace, a
# leading env-var assignment, shell separators (`;`, `&&`, `||`, `|`), and a
# wrapper prefix (`sudo`, `env`, ...). They assert the command is blocked
# before it ever reaches subprocess.run, so no git repo is needed on the host.


def test_run_command_blocks_git_commit_extra_whitespace(tmp_root: Path) -> None:
    res = run_command("git\tcommit   -m test", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_commit_leading_env_assignment(tmp_root: Path) -> None:
    res = run_command("FOO=1 git commit -m test", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_push_after_semicolon(tmp_root: Path) -> None:
    res = run_command("echo hi; git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_push_after_and(tmp_root: Path) -> None:
    res = run_command("make && git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_push_after_or(tmp_root: Path) -> None:
    res = run_command("false || git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_git_push_after_pipe(tmp_root: Path) -> None:
    res = run_command("echo hi | git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_sudo_git_push(tmp_root: Path) -> None:
    res = run_command("sudo git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_env_git_commit(tmp_root: Path) -> None:
    res = run_command("env git commit -m test", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_env_with_assignment_git_commit(tmp_root: Path) -> None:
    res = run_command("env FOO=1 git commit", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_blocks_nested_wrapper_git_push(tmp_root: Path) -> None:
    # Multiple wrappers should be unwrapped recursively.
    res = run_command("sudo env git push", tmp_root)
    assert res.error
    assert "git history-mutating" in res.content


def test_run_command_allows_legitimate_wrapped_command(tmp_root: Path) -> None:
    # A benign command that happens to be wrapped should still run.
    res = run_command("env echo hello", tmp_root)
    assert not res.error
    assert "hello" in res.content


def test_run_command_allows_chained_benign_commands(tmp_root: Path) -> None:
    res = run_command("echo a && echo b", tmp_root)
    assert not res.error
    assert "a" in res.content
    assert "b" in res.content


def test_search_files(tmp_root: Path) -> None:
    res = search_files("hello", tmp_root)
    assert not res.error
    assert "src/main.py" in res.content


def test_search_files_with_glob(tmp_root: Path) -> None:
    res = search_files("deep", tmp_root, path_glob="*.txt")
    assert not res.error
    assert "nested/deep/file.txt" in res.content
    assert "src/main.py" not in res.content


@pytest.mark.asyncio
async def test_read_pdf_extracts_text(tmp_root: Path) -> None:
    (tmp_root / "doc.pdf").write_bytes(b"%PDF-fake")
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"filename": "doc.pdf", "text": "extracted text"}
    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    res = await read_pdf("doc.pdf", tmp_root, mock_client)
    assert not res.error
    assert res.content == "extracted text"
    mock_client.post.assert_awaited_once()
    call_args = mock_client.post.call_args
    assert call_args.args[0] == "/admin/parse-pdf"
    assert "file" in call_args.kwargs.get("files", {})


@pytest.mark.asyncio
async def test_read_pdf_rejects_non_pdf(tmp_root: Path) -> None:
    (tmp_root / "doc.txt").write_text("not a pdf")
    mock_client = MagicMock()
    mock_client.post = AsyncMock()

    res = await read_pdf("doc.txt", tmp_root, mock_client)
    assert res.error
    assert "only PDF files are supported" in res.content
    mock_client.post.assert_not_awaited()


def test_apply_patch_single_occurrence(tmp_root: Path) -> None:
    (tmp_root / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    res = apply_patch("src/main.py", "print('hello')", "print('world')", tmp_root)
    assert not res.error
    assert (tmp_root / "src" / "main.py").read_text(encoding="utf-8") == "print('world')\n"


def test_apply_patch_replace_all(tmp_root: Path) -> None:
    (tmp_root / "src" / "main.py").write_text("aaa\nbbb\naaa\n", encoding="utf-8")
    res = apply_patch("src/main.py", "aaa", "xxx", tmp_root, replace_all=True)
    assert not res.error
    assert (tmp_root / "src" / "main.py").read_text(encoding="utf-8") == "xxx\nbbb\nxxx\n"


def test_apply_patch_ambiguous_without_replace_all(tmp_root: Path) -> None:
    (tmp_root / "src" / "main.py").write_text("aaa\nbbb\naaa\n", encoding="utf-8")
    res = apply_patch("src/main.py", "aaa", "xxx", tmp_root, replace_all=False)
    assert res.error
    assert "occurs 2 times" in res.content


def test_apply_patch_missing_old_string(tmp_root: Path) -> None:
    (tmp_root / "src" / "main.py").write_text("hello\n", encoding="utf-8")
    res = apply_patch("src/main.py", "notfound", "xxx", tmp_root)
    assert res.error
    assert "old_string not found" in res.content


# ---------------------------------------------------------------------------
# Landlock confinement of run_command (Linux with Landlock only)
# ---------------------------------------------------------------------------


def _landlock_dirs():
    import tempfile

    from arc_llama.agent import landlock

    if landlock.abi_version() == 0:
        pytest.skip("Landlock is not available on this kernel")
    # Both folders must live outside the always-writable temp folders.
    base = Path(tempfile.mkdtemp(prefix="landlock-test-", dir=Path(__file__).resolve().parent))
    (base / "project").mkdir()
    (base / "outside").mkdir()
    (base / "outside" / "keep.txt").write_text("original")
    return base


@pytest.fixture
def landlock_dirs(monkeypatch):
    import shutil

    monkeypatch.delenv("ARC_LLAMA_COMMAND_SANDBOX", raising=False)
    base = _landlock_dirs()
    yield base / "project", base / "outside"
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux-only")
def test_run_command_writes_only_inside_the_project(landlock_dirs):
    from arc_llama.agent.tools import run_command

    project, outside = landlock_dirs
    inside = run_command("echo made > made.txt && cat made.txt", project)
    assert not inside.error and inside.content == "made"
    assert not run_command(f"cat {outside / 'keep.txt'}", project).error  # reads stay allowed
    for attempt in (
        f"echo changed > {outside / 'keep.txt'}",
        f"rm {outside / 'keep.txt'}",
        f"mv {outside / 'keep.txt'} stolen.txt",
        f"ln -s {outside / 'keep.txt'} link && echo changed > link",
        f"echo new > {outside / 'new.txt'}",
    ):
        result = run_command(attempt, project)
        assert result.error, attempt
    assert "only write inside the project" in run_command(f"touch {outside / 'x'}", project).content
    assert sorted(p.name for p in outside.iterdir()) == ["keep.txt"]
    assert (outside / "keep.txt").read_text() == "original"


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux-only")
def test_command_sandbox_can_be_turned_off(landlock_dirs, monkeypatch):
    from arc_llama.agent.tools import run_command

    project, outside = landlock_dirs
    monkeypatch.setenv("ARC_LLAMA_COMMAND_SANDBOX", "off")
    assert not run_command(f"echo new > {outside / 'new.txt'}", project).error


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux-only")
def test_run_command_cannot_reach_protected_port(landlock_dirs, monkeypatch):
    """A sandboxed command can't connect to Arc Llama's own API port (ABI 4+)."""
    import socket

    from arc_llama.agent import landlock
    from arc_llama.agent.tools import run_command

    if landlock.abi_version() < 4:
        pytest.skip("Landlock network rules need ABI 4 (Linux 6.7+)")
    project, _ = landlock_dirs
    servers = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
    try:
        blocked, other = (s.getsockname()[1] for s in servers)
        monkeypatch.setattr(landlock, "_protected_ports", {blocked})
        probe = (
            f"{sys.executable} -c \"import socket,sys; "
            "s=socket.socket(); s.settimeout(2); s.connect(('127.0.0.1', int(sys.argv[1]))); print('ok')\""
        )
        assert run_command(f"{probe} {other}", project).content == "ok"
        refused = run_command(f"{probe} {blocked}", project)
        assert refused.error
        assert "PermissionError" in refused.content
    finally:
        for s in servers:
            s.close()


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux-only")
def test_run_command_can_write_the_user_cache(landlock_dirs, monkeypatch):
    """Go, uv and pip need a writable cache; denials are explained in any case."""
    from arc_llama.agent.tools import run_command

    project, outside = landlock_dirs
    cache = outside / "cache"
    cache.mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    result = run_command(f"echo ok > {cache}/probe && cat {cache}/probe", project)
    assert result.content == "ok"
    denied = run_command(f"sh -c 'echo x > {outside}/keep.txt' 2>&1 | tr A-Z a-z; exit 1", project)
    assert "user cache folder" in denied.content


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock is Linux-only")
@pytest.mark.parametrize("abi,expected", [(0, "unavailable"), (1, "unavailable"), (2, "on"), (7, "on")])
def test_sandbox_status_needs_landlock_abi_2(monkeypatch, tmp_path, abi, expected):
    from arc_llama.agent import landlock
    from arc_llama.agent.tools import run_command

    monkeypatch.delenv("ARC_LLAMA_COMMAND_SANDBOX", raising=False)
    monkeypatch.setattr(landlock, "_abi_cache", abi)
    assert landlock.status() == expected
    if expected == "unavailable":
        # Commands still run, and the note says they are not confined.
        result = run_command("echo hi", tmp_path)
        assert result.content.startswith("hi")
        assert landlock.UNAVAILABLE_NOTE in result.content
    monkeypatch.setenv("ARC_LLAMA_COMMAND_SANDBOX", "off")
    assert landlock.status() == "off"
    assert landlock.UNAVAILABLE_NOTE not in run_command("echo hi", tmp_path).content


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_sandbox_is_unsupported_off_linux(monkeypatch, platform):
    """Windows and macOS have no command sandbox: no Landlock call, no 'unavailable' note."""
    from arc_llama.agent import landlock

    monkeypatch.delenv("ARC_LLAMA_COMMAND_SANDBOX", raising=False)
    monkeypatch.setattr(landlock, "_abi_cache", 0)
    monkeypatch.setattr(landlock.sys, "platform", platform)
    assert landlock.status() == "unsupported"
    assert not landlock.enabled()


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="checks the real non-Linux path")
def test_run_command_has_no_sandbox_note_off_linux(tmp_path):
    from arc_llama.agent import landlock
    from arc_llama.agent.tools import run_command

    result = run_command("echo hi", tmp_path)
    assert result.content.startswith("hi")
    assert landlock.UNAVAILABLE_NOTE not in result.content


def test_search_files_stays_inside_the_project(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "a.txt").write_text("needle inside")
    (tmp_path / "secret.txt").write_text("needle outside")
    try:
        (root / "link.txt").symlink_to(tmp_path / "secret.txt")
        (root / "inner.txt").symlink_to(root / "sub" / "a.txt")
    except OSError:  # Windows without the symlink right
        pass
    for glob in ("*", "../*", "../*.txt", "sub/../../*"):
        assert "outside" not in search_files("needle", root, glob).content
    assert "sub/a.txt:1: needle inside" in search_files("needle", root).content


def _allow_own_process_signals(monkeypatch):
    """Allow real POSIX kill/killpg strictly on process groups spawned by this test."""
    import os
    import posix

    allowed: set[int] = set()
    real_kill = posix.kill
    real_killpg = posix.killpg

    def scoped_kill(pid: int, sig: int) -> None:
        if pid in allowed or -pid in allowed:
            real_kill(pid, sig)
            return
        raise AssertionError(f"Refusing to signal unexpected pid {pid}")

    def scoped_killpg(pgid: int, sig: int) -> None:
        if pgid in allowed:
            real_killpg(pgid, sig)
            return
        raise AssertionError(f"Refusing to signal unexpected pgid {pgid}")

    monkeypatch.setattr(os, "kill", scoped_kill)
    monkeypatch.setattr(os, "killpg", scoped_killpg)
    return allowed, real_kill


def _pid_alive_real(pid: int, real_kill) -> bool:
    try:
        real_kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return ") Z " not in stat
    except OSError:
        return True


@pytest.mark.asyncio
async def test_execute_sync_tool_does_not_block_event_loop(tmp_root: Path) -> None:
    import asyncio
    import time

    from arc_llama.agent.tools import Tool, ToolContext, ToolRegistry, ToolResult

    reg = ToolRegistry()

    def slow(_args: dict, _ctx: ToolContext) -> ToolResult:
        time.sleep(0.5)
        return ToolResult("done")

    reg.register(Tool(name="slow", description="slow sync tool", parameters={"type": "object"}, handler=slow))
    ctx = ToolContext(root=tmp_root, client=None)  # type: ignore[arg-type]
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while not task.done():
            await asyncio.sleep(0.05)
            ticks += 1

    task = asyncio.create_task(reg.execute("slow", {}, ctx))
    tick_task = asyncio.create_task(ticker())
    res = await task
    await tick_task
    assert res.content == "done"
    assert ticks >= 3


@pytest.mark.asyncio
async def test_run_command_tool_does_not_block_event_loop(tmp_root: Path) -> None:
    import asyncio
    import time

    from arc_llama.agent.tools import TOOLS, ToolContext

    cmd = f'"{sys.executable}" -c "import time; time.sleep(1.0); print(1)"'
    ctx = ToolContext(root=tmp_root, client=None)  # type: ignore[arg-type]
    t0 = time.monotonic()
    cmd_task = asyncio.create_task(TOOLS.execute("run_command", {"command": cmd}, ctx))
    await asyncio.sleep(0.1)
    loop_elapsed = time.monotonic() - t0
    assert not cmd_task.done()
    assert loop_elapsed < 0.5
    res = await cmd_task
    assert not res.error
    assert res.content.strip() == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group check")
def test_run_command_timeout_kills_child_process(tmp_root: Path, monkeypatch) -> None:
    import subprocess
    import time

    allowed, real_kill = _allow_own_process_signals(monkeypatch)
    real_popen = subprocess.Popen

    def track_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        allowed.add(proc.pid)
        return proc

    monkeypatch.setattr(subprocess, "Popen", track_popen)
    pid_file = tmp_root / "child.pid"
    cmd = f'"{sys.executable}" -c "import time; time.sleep(30)" & echo $! > "{pid_file}.tmp" && mv "{pid_file}.tmp" "{pid_file}"; wait'
    res = run_command(cmd, tmp_root, timeout=0.5)
    assert res.error
    assert "timed out" in res.content.lower()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_alive_real(child_pid, real_kill):
        time.sleep(0.05)
    assert not _pid_alive_real(child_pid, real_kill), f"child process {child_pid} survived timeout"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group check")
@pytest.mark.asyncio
async def test_run_command_cancel_kills_child_process(tmp_root: Path, monkeypatch) -> None:
    import asyncio
    import time

    from arc_llama.agent.tools import TOOLS, ToolContext

    allowed, real_kill = _allow_own_process_signals(monkeypatch)
    real_shell = asyncio.create_subprocess_shell
    real_exec = asyncio.create_subprocess_exec

    async def track_shell(*args, **kwargs):
        proc = await real_shell(*args, **kwargs)
        allowed.add(proc.pid)
        return proc

    async def track_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        allowed.add(proc.pid)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_shell", track_shell)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", track_exec)
    pid_file = tmp_root / "child.pid"
    cmd = f'"{sys.executable}" -c "import time; time.sleep(30)" & echo $! > "{pid_file}.tmp" && mv "{pid_file}.tmp" "{pid_file}"; wait'
    task = asyncio.create_task(
        TOOLS.execute("run_command", {"command": cmd}, ToolContext(root=tmp_root, client=None))  # type: ignore[arg-type]
    )
    deadline = time.monotonic() + 3.0
    while not pid_file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _pid_alive_real(child_pid, real_kill):
        await asyncio.sleep(0.05)
    assert not _pid_alive_real(child_pid, real_kill), f"child process {child_pid} survived cancel"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group check")
@pytest.mark.asyncio
async def test_run_command_cancel_escalates_sigkill_for_sigterm_ignoring_child(
    tmp_root: Path, monkeypatch
) -> None:
    import asyncio
    import os
    import shlex
    import signal
    import time

    from arc_llama.agent.tools import TOOLS, ToolContext

    allowed, real_kill = _allow_own_process_signals(monkeypatch)
    prev_killpg = os.killpg
    killpg_calls: list[tuple[int, int]] = []

    def recording_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))
        prev_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", recording_killpg)
    real_shell = asyncio.create_subprocess_shell
    real_exec = asyncio.create_subprocess_exec

    async def track_shell(*args, **kwargs):
        proc = await real_shell(*args, **kwargs)
        allowed.add(proc.pid)
        return proc

    async def track_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        allowed.add(proc.pid)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_shell", track_shell)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", track_exec)
    pid_file = tmp_root / "child.pid"
    tmp_pid = f"{pid_file}.tmp"
    inner = (
        f'trap "" TERM; '
        f"echo $$ > {shlex.quote(tmp_pid)} && mv {shlex.quote(tmp_pid)} {shlex.quote(str(pid_file))}; "
        f'exec {shlex.quote(sys.executable)} -c "import time; time.sleep(30)"'
    )
    cmd = f"sh -c {shlex.quote(inner)} & wait"
    task = asyncio.create_task(
        TOOLS.execute("run_command", {"command": cmd}, ToolContext(root=tmp_root, client=None))  # type: ignore[arg-type]
    )
    deadline = time.monotonic() + 3.0
    while not pid_file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_alive_real(child_pid, real_kill):
            await asyncio.sleep(0.05)
        if _pid_alive_real(child_pid, real_kill):
            try:
                child_pgid: int | str = os.getpgid(child_pid)
            except OSError as exc:
                child_pgid = f"err:{exc}"
            try:
                stat = Path(f"/proc/{child_pid}/stat").read_text(encoding="utf-8").strip()
            except OSError as exc:
                stat = f"err:{exc}"
            pytest.fail(
                f"SIGTERM-ignoring child {child_pid} survived cancel "
                f"(allowed={sorted(allowed)}, killpg_calls={killpg_calls}, "
                f"child_pgid={child_pgid}, stat={stat!r})"
            )
    finally:
        if _pid_alive_real(child_pid, real_kill):
            try:
                real_kill(child_pid, signal.SIGKILL)
            except OSError:
                pass


def test_run_command_handles_non_utf8_output(tmp_root: Path) -> None:
    cmd = f'"{sys.executable}" -c "import sys; sys.stdout.buffer.write(b\\"ok-\\xff-\\xfe\\n\\")"'
    res = run_command(cmd, tmp_root)
    assert not res.error
    assert "ok-" in res.content
    assert "\ufffd" in res.content


@pytest.mark.asyncio
async def test_write_file_in_flight_finishes_before_cancel_returns(tmp_root: Path, monkeypatch) -> None:
    import asyncio
    import threading

    from arc_llama.agent import tools as tools_mod

    started = threading.Event()
    release = threading.Event()
    real_write_file = tools_mod.write_file

    def slow_write(path: str, content: str, root: Path):
        started.set()
        release.wait(timeout=3.0)
        return real_write_file(path, content, root)

    monkeypatch.setattr(tools_mod, "write_file", slow_write)
    task = asyncio.create_task(
        tools_mod.TOOLS.execute(
            "write_file",
            {"path": "kept.txt", "content": "saved"},
            tools_mod.ToolContext(root=tmp_root, client=None),  # type: ignore[arg-type]
        )
    )
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), "cancel returned before in-flight file edit completed"
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (tmp_root / "kept.txt").read_text(encoding="utf-8") == "saved"


@pytest.mark.asyncio
async def test_run_command_cancel_during_spawn_still_kills_process(
    tmp_root: Path, monkeypatch
) -> None:
    import asyncio
    from types import SimpleNamespace

    from arc_llama.agent import tools as tools_mod

    started = asyncio.Event()
    release = asyncio.Event()
    reaped: list[int] = []
    fake_proc = SimpleNamespace(pid=424242)

    async def delayed_spawn(*_args, **_kwargs):
        started.set()
        await release.wait()
        return fake_proc

    async def fake_reap(proc) -> None:
        reaped.append(proc.pid)

    monkeypatch.setattr(asyncio, "create_subprocess_shell", delayed_spawn)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
    monkeypatch.setattr(tools_mod, "_kill_and_reap_async", fake_reap)

    task = asyncio.create_task(tools_mod.run_command_async("echo hi", tmp_root))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert reaped == [424242]


@pytest.mark.asyncio
async def test_run_command_spawn_oserror_with_and_without_cancel(
    tmp_root: Path, monkeypatch
) -> None:
    import asyncio

    from arc_llama.agent import tools as tools_mod

    async def fail_immediate(*_args, **_kwargs):
        raise FileNotFoundError("no such binary")

    monkeypatch.setattr(asyncio, "create_subprocess_shell", fail_immediate)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_immediate)
    res = await tools_mod.run_command_async("echo hi", tmp_root)
    assert res.error is True
    assert "Error running command: no such binary" in res.content

    started = asyncio.Event()
    release = asyncio.Event()

    async def fail_after_wait(*_args, **_kwargs):
        started.set()
        await release.wait()
        raise OSError("boom")

    monkeypatch.setattr(asyncio, "create_subprocess_shell", fail_after_wait)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_after_wait)
    task = asyncio.create_task(tools_mod.run_command_async("echo hi", tmp_root))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0.05)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
