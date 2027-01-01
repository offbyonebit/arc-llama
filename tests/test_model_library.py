from __future__ import annotations

import asyncio
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
from arc_llama.model_library import (
    DownloadManager,
    deletable_files,
    disk_report,
    file_readiness,
    fit_badge,
    folder_report,
    group_draft_files,
    group_repo_files,
    pick_draft_option,
    quant_label,
    repo_options,
    resolve_download_dir,
    search_repos,
)

GB = 1024**3


def test_deleted_model_is_marked_missing_without_removing_config(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF")
    model = ModelConfig("local", str(path), 8081, "gpu")
    cfg = Config(models=[model])
    assert disk_report(cfg)["models"][0]["missing"] is False
    path.unlink()
    assert disk_report(cfg)["models"][0]["missing"] is True
    assert file_readiness(model)["status"] == "missing"
    assert file_readiness(model)["available"] is False
    assert cfg.models == [model]


@pytest.fixture(autouse=True)
def mock_download_worker(monkeypatch):
    """Keep SDK mocks in these unit tests; process lifecycle has its own test."""
    from arc_llama import models

    original = DownloadManager._download
    async def download(self, job):
        kwargs = {"revision": job.revision} if job.revision else {}
        return await asyncio.to_thread(
            models.download_from_hf, models.HFModelSpec(job.repo, job.file, None),
            target_dir=Path(job.target_dir), progress=False, **kwargs,
        )
    monkeypatch.setattr(DownloadManager, "_download", download)
    return original


def test_quant_labels() -> None:
    assert quant_label("model-MXFP4_MOE.gguf") == "MXFP4_MOE"
    assert quant_label("Qwen3-8B-Q4_K_M.gguf") == "Q4_K_M"
    assert quant_label("x-UD-Q8_K_XL-00001-of-00002.gguf") == "UD-Q8_K_XL"
    assert quant_label("model-IQ3_XXS.gguf") == "IQ3_XXS"
    assert quant_label("model-BF16.gguf") == "BF16"
    assert quant_label("model.gguf") == "unknown"


def test_fit_badges() -> None:
    assert fit_badge(5000, 24576) == "fits"
    assert fit_badge(22500, 24576) == "tight"
    assert fit_badge(30000, 24576) == "too_big"
    assert fit_badge(5000, None) == "unknown"


def test_memory_need_reserves_windows_margin() -> None:
    # Reload in a throwaway interpreter. Reloading here would leave modules
    # like onboarding holding the old classes and break later tests.
    code = (
        "import importlib, sys\n"
        "import arc_llama.model_library as m\n"
        "needs = []\n"
        "for p in ('linux', 'win32'):\n"
        "    sys.platform = p\n"
        "    needs.append(importlib.reload(m).memory_need_mb(5000))\n"
        "print(needs[1] - needs[0])\n"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == "512"


def test_group_repo_files_folds_shards_and_flags_vision() -> None:
    files = [
        ("README.md", 10),
        ("m-Q4_K_M.gguf", 5 * GB),
        ("mmproj-F16.gguf", GB // 2),
        ("Q8/m-Q8_0-00001-of-00002.gguf", 10 * GB),
        ("Q8/m-Q8_0-00002-of-00002.gguf", 10 * GB),
        ("m-F32.gguf", None),
    ]
    options, vision = group_repo_files(files, 24576)
    assert vision
    by_file = {o.file: o for o in options}
    assert set(by_file) == {"m-Q4_K_M.gguf", "Q8/m-Q8_0-00001-of-00002.gguf", "m-F32.gguf"}
    split = by_file["Q8/m-Q8_0-00001-of-00002.gguf"]
    assert split.shards == 2 and split.size_mb == 20 * 1024
    assert split.fit == ("tight" if sys.platform == "win32" else "fits")
    assert by_file["m-Q4_K_M.gguf"].fit == "fits"
    assert by_file["m-F32.gguf"].fit == "unknown"
    assert [o.file for o in options][0] == "m-F32.gguf"  # sorted by size, unknown first


def test_group_repo_files_separates_draft_files_and_picks_best() -> None:
    files = [
        ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", 10 * GB),
        ("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", 8 * GB),
        ("MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", 1505 * 1024 * 1024),
        ("MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", 411 * 1024 * 1024),
        ("MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", 229 * 1024 * 1024),
        ("MTP/mtp-Qwen4-35B-A3B-BF16.gguf", 3589 * 1024 * 1024),
    ]
    options, vision = group_repo_files(files, 24576)
    assert not vision
    assert [o.file for o in options] == ["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"]
    drafts = group_draft_files(files, repo="unsloth/Qwen4-35B-A3B-GGUF")
    assert len(drafts) == 4
    best = pick_draft_option(drafts)
    assert best is not None
    assert best.file == "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    assert best.kind == "dflash" and best.size_mb == 229 and best.repo == "unsloth/Qwen4-35B-A3B-GGUF"

    class DraftHubApi:
        def model_info(self, repo, files_metadata=False):
            return SimpleNamespace(siblings=[SimpleNamespace(rfilename=f, size=s) for f, s in files])

    payload = repo_options("unsloth/Qwen4-35B-A3B-GGUF", 24576, api=DraftHubApi())
    assert [o["file"] for o in payload["options"]] == ["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"]
    assert len(payload["drafts"]) == 4


class FakeApi:
    def list_models(self, **kwargs):
        assert kwargs["filter"] == "gguf"
        return [
            SimpleNamespace(
                id="u/qwen-GGUF",
                downloads=100,
                likes=5,
                last_modified=dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
            ),
            SimpleNamespace(id="u/other", downloads=None, likes=None, last_modified=None),
        ]

    def model_info(self, repo, files_metadata=False):
        assert files_metadata
        return SimpleNamespace(
            siblings=[SimpleNamespace(rfilename="qwen-Q4_K_M.gguf", size=4 * GB)]
        )


def test_search_and_repo_options() -> None:
    results = search_repos("qwen", api=FakeApi())
    assert results[0] == {
        "repo": "u/qwen-GGUF",
        "downloads": 100,
        "likes": 5,
        "updated": "2026-01-01T00:00:00+00:00",
    }
    assert results[1]["updated"] is None
    info = repo_options("u/qwen-GGUF", 24576, api=FakeApi())
    assert info["options"][0]["fit"] == "fits"
    with pytest.raises(ValueError):
        repo_options("../etc", 1, api=FakeApi())


def _cfg(tmp_path: Path) -> Config:
    cfg = Config(gpus=[GPUConfig("gpu", 0, "battlemage", vram_mb=24576)])
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.paths.state_dir = str(tmp_path / "state")
    return cfg


async def test_download_manager_runs_and_registers(tmp_path, monkeypatch) -> None:
    import arc_llama.models as models_mod

    cfg = _cfg(tmp_path)

    def fake_download(spec, *, target_dir, progress):
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / spec.file
        out.write_bytes(b"x" * 1000)
        return out

    monkeypatch.setattr(models_mod, "download_from_hf", fake_download)
    registered: list[Path] = []

    async def register(path: Path) -> list[str]:
        registered.append(path)
        return ["qwen-q4"]

    manager = DownloadManager(cfg, register)
    job = manager.submit("u/qwen-GGUF", "qwen-Q4_K_M.gguf", 1000)
    with pytest.raises(ValueError):
        manager.submit("u/qwen-GGUF", "qwen-Q4_K_M.gguf", 1000)
    for bad in (("bad repo", "x.gguf"), ("u/r", "x.bin"), ("u/r", "../x.gguf")):
        with pytest.raises(ValueError):
            manager.submit(*bad, None)
    for _ in range(100):
        if job.status in ("done", "error"):
            break
        await asyncio.sleep(0.02)
    assert job.status == "done", job.error
    assert job.registered == ["qwen-q4"]
    assert registered[0].name == "qwen-Q4_K_M.gguf"
    assert Path(job.target_dir) == tmp_path / "models" / "qwen-GGUF"


async def test_download_failure_is_reported(tmp_path, monkeypatch) -> None:
    import arc_llama.models as models_mod

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(models_mod, "download_from_hf", boom)

    async def register(_path):
        raise AssertionError("must not register")

    manager = DownloadManager(_cfg(tmp_path), register)
    job = manager.submit("u/r", "x.gguf", None)
    for _ in range(100):
        if job.status == "error":
            break
        await asyncio.sleep(0.02)
    assert job.status == "error" and "disk full" in (job.error or "")


def test_deletable_files_stay_inside_models_dir_and_skip_shared(tmp_path) -> None:
    cfg = _cfg(tmp_path)
    folder = tmp_path / "models" / "gemma"
    folder.mkdir(parents=True)
    projector = folder / "mmproj-F16.gguf"
    projector.write_bytes(b"p")
    q4 = folder / "gemma-Q4_K_M.gguf"
    q8 = folder / "gemma-Q8_0.gguf"
    q4.write_bytes(b"a")
    q8.write_bytes(b"b")
    outside = tmp_path / "elsewhere.gguf"
    outside.write_bytes(b"c")
    cfg.models = [
        ModelConfig("q4", str(q4), 1, "gpu", recipe={"mmproj": str(projector)}),
        ModelConfig("q8", str(q8), 2, "gpu", recipe={"mmproj": str(projector)}),
        ModelConfig("mine", str(outside), 3, "gpu"),
    ]
    assert deletable_files(cfg, cfg.models[0]) == [q4]
    assert deletable_files(cfg, cfg.models[2]) == []
    cfg.models = cfg.models[:1]
    assert set(deletable_files(cfg, cfg.models[0])) == {q4, projector}
    report = disk_report(cfg, {"q4": 123.0})
    [row] = report["models"]
    assert row["managed"] and row["last_used"] == 123.0 and row["files"] == 2


def _app(monkeypatch, tmp_path):
    import arc_llama.server as server_mod

    try:
        from tests.test_server import FakeRouter, FakeUpstreamManager
    except ModuleNotFoundError:
        from test_server import FakeRouter, FakeUpstreamManager

    class Router(FakeRouter):
        async def stop_one(self, name):
            self.stopped = name
            return True

    monkeypatch.setattr(server_mod, "Router", Router)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = _cfg(tmp_path)
    cfg.server = ServerConfig(admin_token="tok")
    model_file = tmp_path / "models" / "q.gguf"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"x" * 2048)
    cfg.models = [ModelConfig("qwen", str(model_file), 18080, "gpu")]
    return server_mod, server_mod.create_app(cfg, config_path=tmp_path / "c.toml", plugins=[])


async def test_library_endpoints(monkeypatch, tmp_path) -> None:
    server_mod, app = _app(monkeypatch, tmp_path)
    monkeypatch.setattr(server_mod, "search_repos", lambda q, limit: [{"repo": "u/r"}])

    def fake_options(repo, vram, kv_type):
        from arc_llama.recipes import KVCacheType

        # A Battlemage card on SYCL keeps the q8_0 estimate; Vulkan there would use f16.
        assert kv_type == KVCacheType.Q8_0
        if repo == "u/broken":
            raise RuntimeError("hub down")
        return {"repo": repo, "vram_mb": vram, "options": [], "vision": False}

    monkeypatch.setattr(server_mod, "repo_options", fake_options)
    auth = {"Authorization": "Bearer tok"}
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            assert (await client.get("/admin/library/search?q=qw")).status_code == 401
            found = await client.get("/admin/library/search?q=qwen", headers=auth)
            assert found.json() == {"results": [{"repo": "u/r"}]}
            repo = await client.get("/admin/library/repo?repo=u/r", headers=auth)
            assert repo.json()["vram_mb"] == 24576
            broken = await client.get("/admin/library/repo?repo=u/broken", headers=auth)
            assert broken.status_code == 502
            bad = await client.post(
                "/admin/library/download", json={"repo": 1, "file": "x"}, headers=auth
            )
            assert bad.status_code == 400
            assert (await client.get("/admin/library/jobs", headers=auth)).json() == {"jobs": []}
            disk = (await client.get("/admin/library/disk", headers=auth)).json()
            assert disk["models"][0]["name"] == "qwen"
            missing = await client.delete("/admin/library/models/nope", headers=auth)
            assert missing.status_code == 404
            blocked = await client.delete("/admin/library/models/qwen?delete_files=true", headers=auth)
            assert blocked.status_code == 409
            assert "Stop the model" in blocked.json()["detail"]
            assert Path(app.state.cfg.models[0].path).exists()
            assert not hasattr(app.state.router, "stopped")
            app.state.router._servers.clear()
            removed = await client.delete(
                "/admin/library/models/qwen?delete_files=true", headers=auth
            )
            assert removed.json()["deleted_files"] == 1
            assert app.state.cfg.models == []
    assert not (tmp_path / "models" / "q.gguf").exists()


def test_file_readiness_reports_missing_and_non_file(tmp_path: Path) -> None:
    model = ModelConfig("model", str(tmp_path / "missing.gguf"), 1, "gpu")
    assert file_readiness(model)["status"] == "missing"
    folder = tmp_path / "folder.gguf"
    folder.mkdir()
    model.path = str(folder)
    assert file_readiness(model)["status"] == "not_file"


def test_file_readiness_reports_empty_split_shards_and_projector(tmp_path: Path) -> None:
    primary = tmp_path / "model-Q4_K_M-00001-of-00002.gguf"
    second = tmp_path / "model-Q4_K_M-00002-of-00002.gguf"
    primary.write_bytes(b"first")
    model = ModelConfig("split", str(primary), 1, "gpu")
    assert file_readiness(model)["status"] == "missing"  # second shard absent
    second.write_bytes(b"")
    assert file_readiness(model)["status"] == "empty"  # empty shard
    second.write_bytes(b"second")
    model.recipe = {"mmproj": str(tmp_path / "mmproj.gguf")}
    assert file_readiness(model)["status"] == "missing"  # projector absent
    (tmp_path / "mmproj.gguf").write_bytes(b"projector")
    result = file_readiness(model)
    assert result["status"] == "available" and result["available"] is True
    assert "not been checked" in result["detail"]
    (tmp_path / "mmproj.gguf").write_bytes(b"")
    assert file_readiness(model)["status"] == "empty"


def test_file_readiness_detects_read_access_failure(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "unreadable.gguf"
    path.write_bytes(b"data")
    model = ModelConfig("unreadable", str(path), 1, "gpu")
    original_open = Path.open

    def deny_read(candidate: Path, *args, **kwargs):
        if candidate == path:
            raise PermissionError("permission denied")
        return original_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_read)
    result = file_readiness(model)
    assert result["status"] == "inaccessible" and result["available"] is False


async def test_download_reads_the_gguf_off_the_event_loop_before_registering(tmp_path, monkeypatch) -> None:
    import threading

    import arc_llama.model_library as library_mod
    import arc_llama.models as models_mod

    events: list[tuple[str, bool]] = []

    def fake_download(spec, *, target_dir, progress):
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / spec.file
        out.write_bytes(b"x")
        return out

    def warm(_path):
        events.append(("warm", threading.current_thread() is threading.main_thread()))

    monkeypatch.setattr(models_mod, "download_from_hf", fake_download)
    monkeypatch.setattr(library_mod, "_warm_gguf_caches", warm)

    async def register(_path):
        events.append(("register", threading.current_thread() is threading.main_thread()))
        return ["m"]

    job = DownloadManager(_cfg(tmp_path), register).submit("u/repo", "m.gguf", None, str(tmp_path / "d"))
    for _ in range(100):
        if job.status in ("done", "error"):
            break
        await asyncio.sleep(0.02)
    assert job.status == "done", job.error
    assert events == [("warm", False), ("register", True)]


async def test_download_goes_to_chosen_folder(tmp_path, monkeypatch) -> None:
    import arc_llama.models as models_mod

    seen: list[Path] = []

    def fake_download(spec, *, target_dir, progress):
        seen.append(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        out = target_dir / spec.file
        out.write_bytes(b"x")
        return out

    monkeypatch.setattr(models_mod, "download_from_hf", fake_download)

    async def register(_path):
        return ["m"]

    manager = DownloadManager(_cfg(tmp_path), register)
    chosen = tmp_path / "elsewhere"
    job = manager.submit("u/repo", "m.gguf", None, str(chosen))
    assert Path(job.target_dir) == chosen / "repo"
    for _ in range(100):
        if job.status in ("done", "error"):
            break
        await asyncio.sleep(0.02)
    assert job.status == "done", job.error
    assert seen == [chosen / "repo"]


def test_download_folder_validation(tmp_path) -> None:
    assert resolve_download_dir(str(tmp_path / "new" / "dir")) == tmp_path / "new" / "dir"
    for bad in ("", "relative/dir", f"{tmp_path}/../x"):
        with pytest.raises(ValueError):
            resolve_download_dir(bad)
    afile = tmp_path / "f"
    afile.write_text("x")
    with pytest.raises(ValueError, match="file"):
        resolve_download_dir(str(afile))
    report = folder_report(str(tmp_path / "not" / "yet"))
    assert report["exists"] is False and report["free_mb"] > 0


def test_submit_rejects_when_chosen_folder_is_too_small(tmp_path, monkeypatch) -> None:
    import shutil

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: SimpleNamespace(free=1 * GB, total=10 * GB)
    )
    manager = DownloadManager(_cfg(tmp_path), lambda _p: None)
    with pytest.raises(ValueError, match="Not enough disk space"):
        manager.submit("u/repo", "m.gguf", 5 * GB, str(tmp_path / "small"))


async def test_chosen_folder_api_requires_auth_and_validates_paths(monkeypatch, tmp_path):
    _, app = _app(monkeypatch, tmp_path)
    auth = {"Authorization": "Bearer tok"}
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            path = str(tmp_path / "new models ü")
            assert (
                await client.get("/admin/library/folder", params={"path": path})
            ).status_code == 401
            report = await client.get("/admin/library/folder", params={"path": path}, headers=auth)
            assert report.status_code == 200
            assert report.json()["exists"] is False
            assert report.json()["path"] == path
            for bad in ("relative/path", str(tmp_path / ".." / "x"), "\0"):
                assert (
                    await client.get("/admin/library/folder", params={"path": bad}, headers=auth)
                ).status_code == 400
            monkeypatch.setattr("arc_llama.model_library.os.access", lambda *args: False)
            denied = await client.get("/admin/library/folder", params={"path": path}, headers=auth)
            assert denied.status_code == 400 and "permission" in denied.json()["detail"]
            response = await client.post(
                "/admin/library/download",
                headers=auth,
                json={"repo": "u/r", "file": "a.gguf", "dest_dir": path},
            )
            assert response.status_code == 400 and "permission" in response.json()["detail"]
            bad = await client.post(
                "/admin/library/download",
                headers=auth,
                json={"repo": "u/r", "file": "a.gguf", "dest_dir": []},
            )
            assert bad.status_code == 400


async def test_queue_rechecks_free_space_before_downloading(tmp_path, monkeypatch):
    import shutil

    free = 10 * GB
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: SimpleNamespace(free=free, total=20 * GB))
    manager = DownloadManager(_cfg(tmp_path), lambda _p: None)
    job = manager.submit("u/repo", "m.gguf", 5 * GB, str(tmp_path / "models"))
    free = 1 * GB
    for _ in range(100):
        if job.status == "error":
            break
        await asyncio.sleep(0.01)
    assert job.status == "error"
    assert "disk space" in job.error
    await manager.shutdown()


async def test_cancel_stops_writer_before_removing_partial_files(tmp_path, monkeypatch, mock_download_worker):
    import sys

    monkeypatch.setattr(DownloadManager, '_download', mock_download_worker)
    spawn = asyncio.create_subprocess_exec
    processes = []
    async def slow_transfer(*command, **kwargs):
        script = '''import json,sys,time
from pathlib import Path
p=Path(json.loads(sys.argv[1])["staging_root"])
p.mkdir(parents=True,exist_ok=True)
with (p/"model.incomplete").open("wb") as f:
    f.write(b"partial"); f.flush()
    (p/"started").touch()
    time.sleep(60)
'''
        process = await spawn(sys.executable, '-c', script, command[-1], **kwargs)
        # The suite blocks host signals aimed at fake PIDs. This integration
        # case owns this exact child; never relax the guard for any other PID.
        if sys.platform != 'win32':
            import posix
            import signal
            monkeypatch.setattr(process, 'kill', lambda: posix.kill(process.pid, signal.SIGKILL))
        processes.append(process)
        return process
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', slow_transfer)
    registered = []
    async def register(path):
        registered.append(path)
        return ['unexpected']
    manager = DownloadManager(_cfg(tmp_path), register)
    try:
        job = manager.submit('u/slow', 'model.gguf', None)
        root = manager._staging_root(job)
        keep = Path(job.target_dir) / 'keep.gguf'
        keep.parent.mkdir(parents=True, exist_ok=True)
        keep.write_bytes(b'existing complete model')
        for _ in range(500):
            if (root / 'started').exists():
                break
            await asyncio.sleep(0.01)
        assert (root / 'model.incomplete').exists()
        queued = manager.submit('u/next', 'next.gguf', None)
        await manager.cancel(queued.id)
        # Concurrent requests must share cleanup rather than interrupting it.
        await asyncio.wait_for(asyncio.gather(manager.cancel(job.id), manager.cancel(job.id)), 5)
        await manager.shutdown()
        assert job.status == queued.status == 'cancelled'
        assert job.bytes_done == 0 and job.error is None and job.registered == []
        assert not root.exists()  # Windows would reject this if a writer still held the file.
        assert processes[0].returncode is not None
        assert keep.read_bytes() == b'existing complete model'
        assert not registered
        retry = manager.submit('u/slow', 'model.gguf', None)
        stale = manager._staging_root(retry)
        stale.mkdir(parents=True)
        (stale / 'old.incomplete').write_bytes(b'previous failed attempt')
        await manager.cancel(retry.id)
        await manager.shutdown()
        assert retry.status == 'cancelled'
        assert not stale.exists()
        assert len(processes) == 1
    finally:
        await manager.shutdown()



async def test_shutdown_retains_partial_download_for_resume(tmp_path, monkeypatch, mock_download_worker):
    import sys

    monkeypatch.setattr(DownloadManager, "_download", mock_download_worker)
    spawn = asyncio.create_subprocess_exec
    processes = []
    async def transfer(*command, **kwargs):
        script = '''import json,sys,time
from pathlib import Path
payload=json.loads(sys.argv[1])
root=Path(payload["staging_root"])
root.mkdir(parents=True,exist_ok=True)
partial=root/"model.incomplete"
if partial.exists():
    assert partial.read_bytes()==b"partial"
    with partial.open("ab") as f:
        f.write(b" resumed")
    result=Path(payload["target_dir"])/payload["file"]
    partial.replace(result)
    print(json.dumps({"path":str(result)}))
else:
    with partial.open("wb") as f:
        f.write(b"partial"); f.flush()
        (root/"started").touch()
        time.sleep(60)
'''
        process = await spawn(sys.executable, "-c", script, command[-1], **kwargs)
        if sys.platform != "win32":
            import posix
            import signal
            # Allow only the exact child owned by this test through the signal guard.
            monkeypatch.setattr(process, "kill", lambda: posix.kill(process.pid, signal.SIGKILL))
        processes.append(process)
        return process
    monkeypatch.setattr(asyncio, "create_subprocess_exec", transfer)
    registered = []
    async def register(path):
        registered.append(path)
        return ["resumed"]
    cfg = _cfg(tmp_path)
    manager = DownloadManager(cfg, register)
    resumed = DownloadManager(cfg, register)
    try:
        job = manager.submit("u/slow", "model.gguf", None)
        root = manager._staging_root(job)
        for _ in range(500):
            if (root / "started").exists():
                break
            await asyncio.sleep(0.01)
        assert (root / "model.incomplete").read_bytes() == b"partial"
        queued = manager.submit("u/next", "next.gguf", None)
        queued_root = manager._staging_root(queued)
        queued_root.mkdir(parents=True)
        (queued_root / "old.incomplete").write_bytes(b"earlier attempt")
        await asyncio.wait_for(manager.shutdown(), 5)
        assert processes[0].returncode is not None
        assert job.status == queued.status == "interrupted"
        assert "retry resumes" in job.error
        assert not registered
        assert (root / "model.incomplete").read_bytes() == b"partial"
        assert (queued_root / "old.incomplete").read_bytes() == b"earlier attempt"
        retry = resumed.submit("u/slow", "model.gguf", None)
        assert resumed._staging_root(retry) == root
        await asyncio.wait_for(asyncio.shield(resumed._worker), 5)
        assert retry.status == "done", retry.error
        assert registered == [Path(job.target_dir) / "model.gguf"]
        assert registered[0].read_bytes() == b"partial resumed"
        assert not root.exists()
        assert len(processes) == 2
    finally:
        await manager.shutdown()
        await resumed.shutdown()


async def test_cancel_endpoint_requires_auth_and_checks_job_state(tmp_path, monkeypatch):
    from arc_llama.model_library import DownloadJob

    _, app = _app(monkeypatch, tmp_path)
    auth = {'Authorization': 'Bearer tok'}
    async with app.router.lifespan_context(app):
        manager = DownloadManager(app.state.cfg, lambda path: None)
        manager.jobs['queued'] = DownloadJob('queued', 'u/r', 'm.gguf', str(tmp_path))
        manager.jobs['done'] = DownloadJob('done', 'u/r', 'm.gguf', str(tmp_path), status='done')
        app.state.downloads = manager
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://t') as client:
            assert (await client.post('/admin/library/jobs/queued/cancel')).status_code == 401
            assert (await client.post('/admin/library/jobs/nope/cancel', headers=auth)).status_code == 404
            result = await client.post('/admin/library/jobs/queued/cancel', headers=auth)
            assert result.status_code == 200
            assert result.json()['status'] == 'cancelled'
            assert (await client.post('/admin/library/jobs/done/cancel', headers=auth)).status_code == 409
