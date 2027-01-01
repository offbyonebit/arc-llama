"""Tests for PG08 resumable HTTP Range downloads, job persistence, resume/delete API, and leftovers."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig, PathsConfig, ServerConfig
from arc_llama.model_library import DownloadManager, disk_report
from arc_llama.models import _download_file_resumable
from arc_llama.server import create_app


def _start_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_resumable_download_range_206_and_200_fallback_and_416(tmp_path: Path) -> None:
    payload = b"GGUF" + (b"0123456789ABCDEF" * 64)
    seen_ranges: list[str | None] = []
    mode = {"behavior": "206"}

    class _RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            rng = self.headers.get("Range")
            seen_ranges.append(rng)
            if mode["behavior"] in {"206-star", "206-star-then-200"} and rng and rng.startswith("bytes="):
                if mode["behavior"] == "206-star-then-200":
                    mode["behavior"] = "200"
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                end = min(len(payload) - 1, start + 249)
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if mode["behavior"] == "206-capped" and rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                end = min(len(payload) - 1, start + 249)
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if mode["behavior"] == "206-short" and rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                body = payload[start : start + 50]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if mode["behavior"] == "206-gzip" and rng and rng.startswith("bytes="):
                mode["behavior"] = "200"
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                self.send_response(206)
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(b"x")
                return
            if mode["behavior"] == "206" and rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if mode["behavior"] == "416-done":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(payload)}")
                self.end_headers()
                return
            if mode["behavior"] == "416-mismatch":
                mode["behavior"] = "200"
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(payload) - 10}")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server, base_url = _start_server(_RangeHandler)
    try:
        # 1. Resume with 206 Partial Content requesting only missing bytes.
        dest = tmp_path / "model-206.gguf"
        dest.write_bytes(payload[:300])
        _download_file_resumable(f"{base_url}/m.gguf", dest, expected_size=len(payload))
        assert seen_ranges[-1] == "bytes=300-"
        assert dest.read_bytes() == payload
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == hashlib.sha256(payload).hexdigest()

        # 1b. Legal capped 206 windows loop until end == total - 1.
        mode["behavior"] = "206-capped"
        seen_ranges.clear()
        dest_cap = tmp_path / "model-206-capped.gguf"
        dest_cap.write_bytes(payload[:300])
        _download_file_resumable(f"{base_url}/m.gguf", dest_cap, expected_size=len(payload))
        assert seen_ranges == ["bytes=300-", "bytes=550-", "bytes=800-"]
        assert dest_cap.read_bytes() == payload

        # 1c. Truncated 206 body raises RuntimeError without deleting partial file.
        mode["behavior"] = "206-short"
        dest_short = tmp_path / "model-206-short.gguf"
        dest_short.write_bytes(payload[:300])
        with pytest.raises(RuntimeError, match="ended early"):
            _download_file_resumable(f"{base_url}/m.gguf", dest_short, expected_size=len(payload))
        assert dest_short.exists()
        assert dest_short.stat().st_size == 350

        # 1c-2. 206 with unknown total ('*') loops using expected_size and restarts when size unknown.
        mode["behavior"] = "206-star"
        seen_ranges.clear()
        dest_star = tmp_path / "model-206-star.gguf"
        dest_star.write_bytes(payload[:300])
        _download_file_resumable(f"{base_url}/m.gguf", dest_star, expected_size=len(payload))
        assert seen_ranges == ["bytes=300-", "bytes=550-", "bytes=800-"]
        assert dest_star.read_bytes() == payload

        mode["behavior"] = "206-star-then-200"
        seen_ranges.clear()
        dest_star_unk = tmp_path / "model-206-star-unknown.gguf"
        dest_star_unk.write_bytes(payload[:300])
        _download_file_resumable(f"{base_url}/m.gguf", dest_star_unk)
        assert seen_ranges == ["bytes=300-", None]
        assert dest_star_unk.read_bytes() == payload

        # 1d. 206 with non-identity Content-Encoding restarts cleanly from byte 0.
        mode["behavior"] = "206-gzip"
        seen_ranges.clear()
        dest_gz = tmp_path / "model-206-gzip.gguf"
        dest_gz.write_bytes(payload[:200])
        _download_file_resumable(f"{base_url}/m.gguf", dest_gz, expected_size=len(payload))
        assert seen_ranges == ["bytes=200-", None]
        assert dest_gz.read_bytes() == payload

        # 2. Server ignores Range and replies 200: restart cleanly from byte 0 (no doubling).
        mode["behavior"] = "200"
        dest_200 = tmp_path / "model-200.gguf"
        dest_200.write_bytes(b"X" * 123)
        _download_file_resumable(f"{base_url}/m.gguf", dest_200)
        assert seen_ranges[-1] == "bytes=123-"
        assert dest_200.read_bytes() == payload

        # 3. 416 matching local size succeeds without re-downloading.
        mode["behavior"] = "416-done"
        dest_416_ok = tmp_path / "model-416-ok.gguf"
        dest_416_ok.write_bytes(payload)
        _download_file_resumable(f"{base_url}/m.gguf", dest_416_ok)
        assert dest_416_ok.read_bytes() == payload

        # 4. 416 mismatched size restarts from byte 0.
        mode["behavior"] = "416-mismatch"
        dest_416_restart = tmp_path / "model-416-restart.gguf"
        dest_416_restart.write_bytes(b"Z" * (len(payload) + 5))
        _download_file_resumable(f"{base_url}/m.gguf", dest_416_restart)
        assert seen_ranges[-2:] == [f"bytes={len(payload) + 5}-", None]
        assert dest_416_restart.read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()


def test_resumable_download_strips_auth_on_cross_origin_redirect_and_unlinks_symlink(
    tmp_path: Path,
) -> None:
    payload = b"0123456789" * 10
    target_headers: list[dict[str, str | None]] = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            target_headers.append(
                {
                    "auth": self.headers.get("Authorization"),
                    "cookie": self.headers.get("Cookie"),
                    "range": self.headers.get("Range"),
                }
            )
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    target_srv, target_url = _start_server(_TargetHandler)

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def do_GET(self):
            if self.path == "/bad-scheme":
                self.send_response(302)
                self.send_header("Location", "file:///etc/passwd")
                self.end_headers()
                return
            self.send_response(302)
            self.send_header("Location", f"{target_url}/blob")
            self.end_headers()

    redir_srv, redir_url = _start_server(_RedirectHandler)
    try:
        dest = tmp_path / "redir.gguf"
        dest.write_bytes(payload[:40])
        _download_file_resumable(
            f"{redir_url}/file",
            dest,
            headers={"Authorization": "Bearer secret", "Cookie": "sid=abc"},
            expected_size=len(payload),
        )
        assert dest.read_bytes() == payload
        assert target_headers == [{"auth": None, "cookie": None, "range": "bytes=40-"}]

        # Reject non-http(s) redirect schemes.
        with pytest.raises(ValueError, match="Unsupported redirect URL scheme"):
            _download_file_resumable(f"{redir_url}/bad-scheme", tmp_path / "bad.gguf")

        # Symlink destination is unlinked rather than writing through to the target.
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"keep-me")
        link_dest = tmp_path / "link.gguf"
        try:
            link_dest.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable on this platform")
        _download_file_resumable(f"{redir_url}/file", link_dest, expected_size=len(payload))
        assert not link_dest.is_symlink()
        assert link_dest.read_bytes() == payload
        assert outside.read_bytes() == b"keep-me"
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


async def test_download_manager_persists_resumes_with_missing_space_and_deletes(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = Config(
        paths=PathsConfig(models_dir=str(tmp_path / "models"), state_dir=str(tmp_path / "state")),
        gpus=[GPUConfig("gpu", 0, "battlemage", vram_mb=24576)],
    )
    pinned = "a" * 40
    rev_key = hashlib.sha256(f"org/repo@{pinned}".encode()).hexdigest()[:16]
    total = 1000
    partial_size = 700
    started = asyncio.Event()
    seen_revisions: list[str | None] = []
    seen_stagings: list[Path] = []
    registered: list[Path] = []
    first_call = True

    async def fake_download(self, job):
        nonlocal first_call
        staging = self._staging_root(job)
        seen_stagings.append(staging)
        seen_revisions.append(job.revision)
        staging.mkdir(parents=True, exist_ok=True)
        inner = staging / f".arc-download-{rev_key}"
        inner.mkdir(parents=True, exist_ok=True)
        if first_call:
            first_call = False
            (inner / ".arc-revision").write_text(pinned, encoding="utf-8")
            (inner / "model.gguf").write_bytes(b"p" * partial_size)
            # An unrelated old revision directory must not inflate bytes_done or reduce space check.
            old_inner = staging / ".arc-download-0000000000000000"
            old_inner.mkdir(parents=True, exist_ok=True)
            (old_inner / "old.gguf").write_bytes(b"o" * 500)
            started.set()
            await asyncio.sleep(60)
        assert (inner / "model.gguf").stat().st_size == partial_size
        out = Path(job.target_dir) / job.file
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"p" * partial_size + b"r" * (total - partial_size))
        shutil.rmtree(staging, ignore_errors=True)
        return out

    async def register(path: Path) -> list[str]:
        registered.append(path)
        return ["resumed-model"]

    free_space = {"bytes": 2000}
    monkeypatch.setattr(DownloadManager, "_download", fake_download)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=free_space["bytes"], total=10_000))

    m1 = DownloadManager(cfg, register)
    job = m1.submit("org/repo", "model.gguf", total)
    await asyncio.wait_for(started.wait(), 5)
    # Give _process() a real 1.0s poll tick to confirm old_inner (500 bytes) never inflates bytes_done.
    await asyncio.sleep(1.15)
    assert job.bytes_done == partial_size
    await m1.shutdown()
    assert job.status == "interrupted"
    assert job.revision == pinned
    assert job.bytes_done == partial_size

    # Drop free space to 400 bytes: full 1000-byte check fails, missing 300-byte resume succeeds!
    free_space["bytes"] = 400

    # Fresh manager reloads persisted interrupted job immediately.
    m2 = DownloadManager(cfg, register)
    assert job.id in m2.jobs
    reloaded = m2.jobs[job.id]
    assert reloaded.status == "interrupted"
    assert reloaded.revision == pinned
    assert reloaded.bytes_done == partial_size
    assert reloaded.bytes_total == total

    m2.resume(job.id)
    assert m2._worker is not None
    await asyncio.wait_for(asyncio.shield(m2._worker), 5)
    assert reloaded.status == "done", reloaded.error
    assert seen_stagings[0] == seen_stagings[1]
    assert seen_revisions[1] == pinned
    assert registered == [Path(job.target_dir) / "model.gguf"]
    assert job.id not in (Path(cfg.paths.state_dir) / "download-jobs.json").read_text(encoding="utf-8")

    # Delete removes leftovers, rolls back status on OSError, and rejects active jobs.
    m3 = DownloadManager(cfg, register)
    leftover_job = m3.submit("org/other", "other.gguf", None)
    await m3.shutdown()
    leftover_dir = m3._staging_root(leftover_job)
    leftover_dir.mkdir(parents=True, exist_ok=True)
    (leftover_dir / "part.bin").write_bytes(b"x" * 2048)

    orig_rmtree = shutil.rmtree

    def _fail_rmtree(_path):
        assert leftover_job.status == "deleting"
        with pytest.raises(ValueError, match="being deleted"):
            m3.submit("org/other", "other.gguf", None)
        with pytest.raises(ValueError, match="Only interrupted or failed"):
            m3.resume(leftover_job.id)
        raise OSError("busy")

    monkeypatch.setattr(shutil, "rmtree", _fail_rmtree)
    with pytest.raises(ValueError, match="could not be removed"):
        await m3.delete_job(leftover_job.id)
    assert leftover_job.status == "interrupted"
    monkeypatch.setattr(shutil, "rmtree", orig_rmtree)

    deleted = await m3.delete_job(leftover_job.id)
    assert deleted["deleted"] == leftover_job.id
    assert deleted["freed_bytes"] == 2048
    assert not leftover_dir.exists()
    assert leftover_job.id not in m3.jobs

    # Tampered staging_dir outside target_dir must be ignored on reload and never deleted.
    import json

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe", encoding="utf-8")
    state_file = Path(cfg.paths.state_dir) / "download-jobs.json"
    state_file.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "tampered1",
                        "repo": "org/tampered",
                        "file": "m.gguf",
                        "target_dir": str(tmp_path / "models" / "tampered"),
                        "staging_dir": str(victim),
                        "status": "interrupted",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    m4 = DownloadManager(cfg, register)
    assert m4.jobs["tampered1"].staging_dir != str(victim)
    await m4.delete_job("tampered1")
    assert (victim / "keep.txt").read_text(encoding="utf-8") == "safe"


def test_disk_report_counts_leftovers_without_double_counting_nested(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    transfer = models_dir / "repo" / ".arc-transfer-abcdef"
    nested = transfer / ".arc-download-123456"
    nested.mkdir(parents=True)
    (nested / "part.gguf").write_bytes(b"a" * (2 * 1024 * 1024))
    (nested / ".arc-revision").write_text("b" * 40, encoding="utf-8")
    standalone = models_dir / ".arc-download-solo"
    standalone.mkdir(parents=True)
    (standalone / "solo.gguf").write_bytes(b"b" * (1 * 1024 * 1024))

    cfg = Config(paths=PathsConfig(models_dir=str(models_dir), state_dir=str(tmp_path / "state")))
    report = disk_report(cfg)
    assert report["leftover_mb"] == 3
    assert report["leftover_bytes"] == 3 * 1024 * 1024
    assert len(report["leftovers"]) == 2


def test_library_api_loads_interrupted_jobs_and_handles_resume_delete(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = Config(
        server=ServerConfig(admin_token="tok"),
        paths=PathsConfig(models_dir=str(tmp_path / "models"), state_dir=str(tmp_path / "state")),
        gpus=[GPUConfig("gpu", 0, "battlemage", vram_mb=24576)],
    )

    async def _seed():
        seed = DownloadManager(cfg, lambda _p: None)
        seeded = seed.submit("org/repo", "model.gguf", 5000)
        staging_dir = seed._staging_root(seeded)
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "partial.bin").write_bytes(b"x" * 1500)
        await seed.shutdown()
        return seeded, staging_dir

    seeded_job, staging = asyncio.run(_seed())
    free_space = {"bytes": 1000}
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=free_space["bytes"], total=50_000))

    async def _hold_download(self, _job):
        await asyncio.sleep(60)

    monkeypatch.setattr(DownloadManager, "_download", _hold_download)

    app = create_app(cfg, plugins=[])
    headers = {"Authorization": "Bearer tok"}
    with TestClient(app) as client:
        # GET /admin/library/jobs must load persisted jobs before any new download is submitted.
        r_jobs = client.get("/admin/library/jobs", headers=headers)
        assert r_jobs.status_code == 200
        jobs = r_jobs.json()["jobs"]
        assert len(jobs) == 1
        assert jobs[0]["id"] == seeded_job.id
        assert jobs[0]["status"] == "interrupted"
        assert jobs[0]["bytes_done"] == 1500

        assert client.post(f"/admin/library/jobs/{seeded_job.id}/resume").status_code == 401
        assert client.delete(f"/admin/library/jobs/{seeded_job.id}").status_code == 401
        assert client.post("/admin/library/jobs/missing/resume", headers=headers).status_code == 404
        assert client.delete("/admin/library/jobs/missing", headers=headers).status_code == 404

        # Rollback guard -> 409.
        app.state.runtime_rollback_running = True
        assert client.post(f"/admin/library/jobs/{seeded_job.id}/resume", headers=headers).status_code == 409
        app.state.runtime_rollback_running = False

        # Missing disk space -> 400.
        assert client.post(f"/admin/library/jobs/{seeded_job.id}/resume", headers=headers).status_code == 400

        # Resume -> 200, then active DELETE -> 409, then cancel -> DELETE 200.
        free_space["bytes"] = 20_000
        r_res = client.post(f"/admin/library/jobs/{seeded_job.id}/resume", headers=headers)
        assert r_res.status_code == 200
        assert r_res.json()["status"] in {"queued", "downloading"}
        assert client.delete(f"/admin/library/jobs/{seeded_job.id}", headers=headers).status_code == 409
        assert client.post(f"/admin/library/jobs/{seeded_job.id}/cancel", headers=headers).status_code == 200

        # Re-create staging leftover and delete cleanly.
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "partial.bin").write_bytes(b"x" * 1500)
        r_del = client.delete(f"/admin/library/jobs/{seeded_job.id}", headers=headers)
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] == seeded_job.id
        assert r_del.json()["freed_bytes"] == 1500
        assert not staging.exists()
        assert client.get("/admin/library/jobs", headers=headers).json()["jobs"] == []
