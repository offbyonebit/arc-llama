"""Tests for SV30: bounded log rotation, live copy-truncate, autostart trim, and bounded tail reads."""

from __future__ import annotations

import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

from arc_llama import autostart
from arc_llama import launcher as launcher_mod
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.issue_report import newest_log


def _make_server(tmp_path: Path) -> launcher_mod.LlamaServer:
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


def test_live_subprocess_copy_truncate_has_no_zero_hole_and_resets_offset(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(launcher_mod, "_MAX_LOG_BYTES", 1024)
    monkeypatch.setattr(launcher_mod, "_LOG_BACKUPS", 3)
    srv = _make_server(tmp_path)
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
        assert log_path.stat().st_size >= 1024
        assert srv.rotate_log_if_needed() is True
        assert srv._log_offset == 0
        backup = log_dir / "m.log.1"
        assert backup.exists()
        assert backup.stat().st_size >= 1024
        # Wait briefly for more writes after truncation.
        time.sleep(0.08)
        raw = log_path.read_bytes()
        assert b"\x00" not in raw
        after = srv.run_log()
        assert "line-" in after
    finally:
        stop_file.write_text("stop", encoding="utf-8")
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


def test_tail_log_and_newest_log_read_1gb_sparse_file_with_bounded_memory(tmp_path: Path) -> None:
    log_path = tmp_path / "huge.log"
    trailer = b"\nalpha\nbeta\ngamma\n"
    size = 1024 * 1024 * 1024
    with open(log_path, "wb") as fh:
        fh.truncate(size)
        fh.seek(size - len(trailer))
        fh.write(trailer)

    srv = _make_server(tmp_path)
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
