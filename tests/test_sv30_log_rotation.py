"""Tests for SV30: bounded log rotation, live copy-truncate, autostart trim, and bounded tail reads."""

from __future__ import annotations

import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc_llama import autostart
from arc_llama import launcher as launcher_mod
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.issue_report import newest_log
from arc_llama.router import Router


def _make_server() -> launcher_mod.LlamaServer:
    cfg = Config(paths=type("P", (), {"llama_server": sys.executable})())
    plan = launcher_mod.build_plan(
        cfg,
        ModelConfig(name="m", path="/m.gguf", port=18080, gpu_pci_slot="00:00.0"),
        GPUConfig(pci_slot="00:00.0", sycl_index=0, arch="battlemage"),
    )
    return launcher_mod.LlamaServer(plan)


def test_rotate_log_keeps_at_most_three_backups(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 10)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 3)
    log_path = tmp_path / "m.log"
    for i in range(1, 6):
        log_path.write_bytes(f"generation-{i}-padding\n".encode())
        launcher_mod._rotate_log(log_path)
    assert not log_path.exists()
    assert (tmp_path / "m.log.1").read_text().startswith("generation-5")
    assert (tmp_path / "m.log.2").read_text().startswith("generation-4")
    assert (tmp_path / "m.log.3").read_text().startswith("generation-3")
    assert not (tmp_path / "m.log.4").exists()


def test_rotate_log_zero_backups_unlinks(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 10)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 0)
    log_path = tmp_path / "m.log"
    log_path.write_bytes(b"x" * 32)
    launcher_mod._rotate_log(log_path)
    assert not log_path.exists()
    assert not (tmp_path / "m.log.1").exists()


def test_rotate_log_if_needed_preserves_old_backups_on_copy_error(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 10)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 3)
    srv = _make_server()
    log_path = tmp_path / "m.log"
    (tmp_path / "m.log.1").write_text("backup-1", encoding="utf-8")
    (tmp_path / "m.log.2").write_text("backup-2", encoding="utf-8")
    (tmp_path / "m.log.3").write_text("backup-3", encoding="utf-8")
    log_path.write_bytes(b"active-log-data-longer-than-ten")
    srv._log_path = log_path
    srv._log_file = open(log_path, "ab")
    real_open = open

    def fail_tmp_open(path, mode="r", *args, **kwargs):
        if str(path).endswith(".1.tmp"):
            raise OSError("disk full")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fail_tmp_open)
    try:
        assert srv.rotate_log_if_needed() is False
        assert (tmp_path / "m.log.1").read_text(encoding="utf-8") == "backup-1"
        assert (tmp_path / "m.log.2").read_text(encoding="utf-8") == "backup-2"
        assert (tmp_path / "m.log.3").read_text(encoding="utf-8") == "backup-3"
        assert log_path.read_bytes() == b"active-log-data-longer-than-ten"
    finally:
        srv._finish_stop()


def test_live_subprocess_copy_truncate_has_no_zero_hole_and_resets_offset(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 1024)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 3)
    srv = _make_server()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log_path = log_dir / "m.log"
    srv._log_path = log_path
    srv._log_offset = 500
    log_file = open(log_path, "ab")
    srv._log_file = log_file

    # Chatty child writes continuously to the inherited append handle until stop_file appears.
    stop_file = tmp_path / "stop"
    script = (
        "import pathlib, sys, time\n"
        f"stop = pathlib.Path({str(stop_file)!r})\n"
        "for i in range(4000):\n"
        "    if stop.exists():\n"
        "        break\n"
        "    sys.stdout.write(f'line-{i:04d}-' + ('a' * 32) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(0.002)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    srv.process = proc
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and log_path.stat().st_size < 1024:
            time.sleep(0.01)
        size_before = log_path.stat().st_size
        assert size_before >= 1024
        assert srv.rotate_log_if_needed() is True
        assert srv._log_offset == 0
        assert log_path.stat().st_size < size_before
        backup = log_dir / "m.log.1"
        assert backup.exists()
        assert backup.stat().st_size >= 1024
        # Wait briefly for more writes after truncation; old line-0000 is gone and no zero hole appears.
        time.sleep(0.02)
        stop_file.write_text("stop", encoding="utf-8")
        proc.wait(timeout=5.0)
        raw = log_path.read_bytes()
        assert b"\x00" not in raw
        assert not raw.startswith(b"line-0000-")
        after = srv.run_log()
        assert "line-" in after
        # Simulated stale offset past EOF still reads from 0.
        srv._log_offset = len(raw) + 5000
        assert srv.run_log() == raw.decode("utf-8", errors="replace")
    finally:
        stop_file.write_text("stop", encoding="utf-8")
        if proc.poll() is None:
            proc.wait(timeout=5.0)
        srv._finish_stop()


def test_autostart_serve_rotates_oversized_login_log(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 32)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 3)
    log_file = tmp_path / "login.log"
    log_file.write_bytes(b"old-entry-" * 10)
    monkeypatch.setattr("arc_llama.cli.main", lambda: print("fresh-start"))
    autostart._serve(["--config", str(tmp_path / "config.toml"), "--log-file", str(log_file)])
    assert (tmp_path / "login.log.1").exists()
    assert (tmp_path / "login.log.1").read_bytes().startswith(b"old-entry-")
    assert log_file.read_text(encoding="utf-8") == "fresh-start\n"


@pytest.mark.skipif(sys.platform == "win32", reason="NTFS allocates zero-filled 1 GiB without FSCTL_SET_SPARSE")
def test_tail_log_and_newest_log_read_1gb_sparse_file_with_bounded_memory(tmp_path: Path) -> None:
    log_path = tmp_path / "huge.log"
    trailer = b"\nalpha\nbeta\ngamma\n"
    size = 1024 * 1024 * 1024
    with open(log_path, "wb") as fh:
        fh.truncate(size)
        fh.seek(size - len(trailer))
        fh.write(trailer)

    srv = _make_server()
    srv._log_path = log_path

    tracemalloc.start()
    try:
        tail = srv.tail_log(lines=2)
        _cur, peak_tail = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert tail == "beta\ngamma"
    assert peak_tail < 4 * 1024 * 1024

    tracemalloc.start()
    try:
        name, lines = newest_log(tmp_path, lines=2)
        _cur, peak_newest = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert name == "huge.log"
    assert lines == ["beta", "gamma"]
    assert peak_newest < 4 * 1024 * 1024


def test_read_tail_lines_edge_cases(tmp_path: Path) -> None:
    empty = tmp_path / "empty.log"
    empty.write_bytes(b"")
    assert launcher_mod.read_tail_lines(empty, 5) == []
    assert launcher_mod.read_tail_lines(empty, 0) == []
    assert launcher_mod.read_tail_lines(empty, 5, max_bytes=0) == []

    # Truncates mid-file cleanly (dropping partial head) and genuinely splits 2-byte UTF-8 'é' across 64 KiB boundary.
    chunked = tmp_path / "chunked.log"
    tail_pad = b"b" * (launcher_mod._TAIL_CHUNK_BYTES - 2)
    chunked.write_bytes(b"partial-head\ncaf" + "é\n".encode() + tail_pad)
    lines = launcher_mod.read_tail_lines(chunked, 2, max_bytes=launcher_mod._TAIL_CHUNK_BYTES + 16)
    assert lines == ["café", tail_pad.decode("ascii")]

    crlf = tmp_path / "crlf.log"
    crlf.write_bytes(b"one\r\ntwo\r\nthree")
    assert launcher_mod.read_tail_lines(crlf, 2) == ["two", "three"]

    if sys.platform != "win32":
        link = tmp_path / "link.log"
        link.symlink_to(crlf)
        assert launcher_mod.read_tail_lines(link, 2) == []


def test_router_rotate_logs_skips_fakes_and_isolates_errors() -> None:
    rt = Router.__new__(Router)
    calls: list[str] = []

    def boom() -> bool:
        calls.append("boom")
        raise RuntimeError("unexpected")

    def ok() -> bool:
        calls.append("ok")
        return True

    rt._servers = {
        "fake": SimpleNamespace(name="fake"),
        "bad": SimpleNamespace(name="bad", rotate_log_if_needed=boom),
        "good": SimpleNamespace(name="good", rotate_log_if_needed=ok),
    }
    assert rt.rotate_logs() == 1
    assert calls == ["boom", "ok"]
