"""Admin routes for Hugging Face downloads and local model-library storage."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from arc_llama.config import Config
from arc_llama.failures import StartupFailureError
from arc_llama.perf_history import PerfHistory
from arc_llama.router import Router


def _config_lock(app: Any) -> asyncio.Lock:
    lock: asyncio.Lock | None = getattr(app.state, "config_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        app.state.config_lock = lock
    return lock


async def _compatibility_until_disconnect(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    async def disconnected() -> None:
        # Body parsing has finished; a blocking receive can now watch the
        # disconnect directly without polling or nested cancellation scopes.
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                return

    check = asyncio.create_task(
        request.app.state.compatibility_checks.assess(request.app.state.cfg, body)
    )
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait({check, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if check in done:
            return await check
        raise HTTPException(
            status_code=499, detail="Compatibility check cancelled after disconnect"
        )
    finally:
        for task in (check, watcher):
            if not task.done():
                task.cancel()
        await asyncio.gather(check, watcher, return_exceptions=True)


def register_library_routes(
    app: FastAPI,
    *,
    require_admin: Callable[..., Any],
    read_json_body: Callable[[Request], Awaitable[dict[str, Any]]],
    config_path: Path | None,
    search_repos_fn: Callable[..., Any],
    repo_options_fn: Callable[..., Any],
    disk_report_fn: Callable[..., Any],
    deletable_files_fn: Callable[..., Any],
    download_manager_factory: Callable[..., Any],
    featured_catalog_factory: Callable[[], Any] | None = None,
) -> None:
    """Register model-library endpoints using server-owned auth and helpers."""
    # ------------------------------------------------------------------
    # Model library: Hugging Face search, downloads, disk usage
    # ------------------------------------------------------------------

    from arc_llama.discover import FeaturedCatalog

    make_catalog = featured_catalog_factory or FeaturedCatalog

    def _library_vram(c: Config) -> int | None:
        gpu = next((g for g in c.gpus if g.enabled), None)
        return gpu.vram_mb if gpu is not None else None

    def _library_kv(c: Config) -> Any:
        """KV cache a new model would get on the enabled GPU, for fit estimates."""
        from arc_llama.recipes import KVCacheType, new_model_kv_type

        gpu = next((g for g in c.gpus if g.enabled), None)
        return new_model_kv_type(gpu.arch, gpu.backend) if gpu is not None else KVCacheType.Q8_0

    def _downloads(request: Request) -> Any:
        manager = getattr(request.app.state, "downloads", None)
        if manager is None:
            c: Config = request.app.state.cfg
            rt: Router = request.app.state.router
            target_app = request.app

            async def register(path: Path) -> list[str]:
                from arc_llama.config import default_config_path
                from arc_llama.models import register_discovered

                async with _config_lock(target_app):
                    added = register_discovered(c, [path])
                    if added:
                        c.save(config_path or default_config_path())
                        rt._build_servers()  # type: ignore[attr-defined]
                        cache = getattr(target_app.state, "model_file_cache", None)
                        if cache is not None:
                            cache.invalidate()
                    return [m.name for m in added]

            manager = download_manager_factory(c, register)
            request.app.state.downloads = manager
        return manager

    @app.get("/admin/library/search")
    async def library_search(
        request: Request,
        q: str = Query(..., min_length=2, max_length=100),
        limit: int = Query(20, ge=1, le=50),
        _auth: None = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            results = await asyncio.to_thread(search_repos_fn, q, limit=limit)
        except Exception as e:  # noqa: BLE001 - network or hub errors
            raise HTTPException(status_code=502, detail=f"Hugging Face search failed: {e}") from e
        return {"results": results}

    @app.get("/admin/library/featured")
    async def library_featured(
        request: Request,
        scope: Literal["verified", "all"] = Query(default="verified"),
        refresh: bool = Query(default=False),
        _auth: None = Depends(require_admin),
    ) -> dict[str, Any]:
        c: Config = request.app.state.cfg
        catalog = getattr(request.app.state, "featured", None)
        if catalog is None:
            catalog = make_catalog()
            request.app.state.featured = catalog
        gpu = next((g for g in c.gpus if g.enabled), None)
        data: dict[str, Any] = await catalog.get(
            _library_vram(c),
            gpu.name if gpu is not None else None,
            _library_kv(c),
            scope=scope,
            refresh=refresh,
        )
        if gpu is not None and gpu.backend == "sycl" and c.paths.llama_server:
            from arc_llama.benchmark import llama_cpp_build
            from arc_llama.launcher import gemma4_moe_sycl_affected

            tag = await asyncio.to_thread(
                llama_cpp_build,
                c.paths.llama_server,
                oneapi_setvars=c.paths.oneapi_setvars or None,
            )
            if gemma4_moe_sycl_affected(tag, "sycl"):
                hint = "Use Vulkan for this one."
                entries = data.get("entries")
                if isinstance(entries, list):
                    updated_entries: list[Any] = []
                    changed = False
                    for entry in entries:
                        if not isinstance(entry, dict):
                            updated_entries.append(entry)
                            continue
                        ident = f"{entry.get('id', '')} {entry.get('repo', '')}".lower()
                        desc = str(entry.get("description", "")).strip()
                        if (
                            "gemma-4" in ident
                            and ("a4b" in ident or "moe" in ident)
                            and hint not in desc
                        ):
                            updated_entries.append(
                                {
                                    **entry,
                                    "description": f"{desc} {hint}".strip() if desc else hint,
                                }
                            )
                            changed = True
                        else:
                            updated_entries.append(entry)
                    if changed:
                        data = {**data, "entries": updated_entries}
        return data

    @app.get("/admin/library/repo")
    async def library_repo(
        request: Request,
        repo: str = Query(..., max_length=200),
        _auth: None = Depends(require_admin),
    ) -> dict[str, Any]:
        c: Config = request.app.state.cfg
        try:
            return await asyncio.to_thread(repo_options_fn, repo, _library_vram(c), _library_kv(c))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"Could not read {repo}: {e}") from e

    @app.post("/admin/library/compatibility")
    async def library_compatibility(
        request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        from arc_llama.model_compatibility import validate_request

        body = await read_json_body(request)
        try:
            validate_request(body)
            return await _compatibility_until_disconnect(request, body)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/admin/library/download")
    async def library_download(
        request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        if getattr(request.app.state, "runtime_rollback_running", False):
            raise HTTPException(status_code=409, detail="A runtime rollback is running. Wait before starting a download.")
        body = await read_json_body(request)
        repo, file = body.get("repo"), body.get("file")
        size_mb = body.get("size_mb")
        if not isinstance(repo, str) or not isinstance(file, str):
            raise HTTPException(status_code=400, detail="repo and file must be strings")
        if type(size_mb) is int and size_mb >= 10_000_000:
            raise HTTPException(status_code=400, detail="size_mb must be smaller than 10000000")
        total = size_mb * 1_048_576 if type(size_mb) is int and size_mb > 0 else None
        dest_dir = body.get("dest_dir")
        if dest_dir is not None and not isinstance(dest_dir, str):
            raise HTTPException(status_code=400, detail="dest_dir must be a string")
        try:
            job = _downloads(request).submit(repo, file, total, dest_dir or None)
        except (ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return job.public()

    @app.get("/admin/library/folder")
    async def library_folder(
        path: str = Query(..., max_length=4096), _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        from arc_llama.model_library import folder_report

        try:
            return await asyncio.to_thread(folder_report, path)
        except (ValueError, OSError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.get("/admin/library/jobs")
    async def library_jobs(
        request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        manager = _downloads(request)
        jobs = list(manager.jobs.values())
        return {"jobs": [j.public() for j in sorted(jobs, key=lambda j: -j.started_at)]}

    @app.post("/admin/library/jobs/{job_id}/cancel")
    async def library_cancel(
        job_id: str, request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        manager = _downloads(request)
        if job_id not in manager.jobs:
            raise HTTPException(status_code=404, detail="Unknown download")
        try:
            return (await manager.cancel(job_id)).public()
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.post("/admin/library/jobs/{job_id}/resume")
    async def library_resume(
        job_id: str, request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        if getattr(request.app.state, "runtime_rollback_running", False):
            raise HTTPException(
                status_code=409,
                detail="A runtime rollback is running. Wait before resuming a download.",
            )
        manager = _downloads(request)
        if job_id not in manager.jobs:
            raise HTTPException(status_code=404, detail="Unknown download")
        try:
            return manager.resume(job_id).public()
        except KeyError as e:
            raise HTTPException(status_code=404, detail="Unknown download") from e
        except OSError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except ValueError as e:
            detail = str(e)
            status = 400 if "disk space" in detail.lower() else 409
            raise HTTPException(status_code=status, detail=detail) from e

    @app.delete("/admin/library/jobs/{job_id}")
    async def library_delete_job(
        job_id: str, request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        manager = _downloads(request)
        if job_id not in manager.jobs:
            raise HTTPException(status_code=404, detail="Unknown download")
        try:
            return await manager.delete_job(job_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail="Unknown download") from e
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @app.get("/admin/library/disk")
    async def library_disk(
        request: Request, _auth: None = Depends(require_admin)
    ) -> dict[str, Any]:
        c: Config = request.app.state.cfg
        history: PerfHistory | None = getattr(request.app.state, "perf_history", None)
        last_used: dict[str, float] = {}
        if history is not None:
            for point in history.query(days=90):
                last_used[point["model"]] = max(last_used.get(point["model"], 0), point["t"])
        return await asyncio.to_thread(disk_report_fn, c, last_used)

    @app.delete("/admin/library/models/{name}")
    async def library_remove(
        name: str,
        request: Request,
        delete_files: bool = False,
        _auth: None = Depends(require_admin),
    ) -> dict[str, Any]:
        """Unregister a model, optionally deleting its files.

        Files are deleted only inside ``paths.models_dir`` and only when no
        other registered model uses them.
        """
        from arc_llama.config import default_config_path

        c: Config = request.app.state.cfg
        rt: Router = request.app.state.router
        model = next((m for m in c.models if m.name == name), None)
        if model is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
        server = rt._servers.get(name)
        if ((server and server.is_running) or name in getattr(rt, "_loading_futures", {})
                or name in getattr(rt, "_stopping", set())):
            raise HTTPException(status_code=409, detail="Stop the model before deleting it; it is loaded or loading")
        if server is not None and model.engine == "bline":
            # Its container can outlive `docker run`, and only we know its name.
            try:
                await server.astop()
            except StartupFailureError as e:
                raise HTTPException(status_code=409, detail=e.message) from e
        async with _config_lock(request.app):
            model = next((m for m in c.models if m.name == name), None)
            if model is None:
                raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
            server = rt._servers.get(name)
            if ((server and server.is_running) or name in getattr(rt, "_loading_futures", {})
                    or name in getattr(rt, "_stopping", set())):
                raise HTTPException(status_code=409, detail="Stop the model before deleting it; it is loaded or loading")
            doomed = deletable_files_fn(c, model) if delete_files else []
            previous = list(c.models)
            c.models = [m for m in c.models if m.name != name]
            try:
                c.save(config_path or default_config_path())
            except OSError as e:
                c.models = previous
                raise HTTPException(
                    status_code=500, detail=f"Could not persist config; nothing removed: {e}"
                ) from e
            rt._servers.pop(name, None)
            cache = getattr(request.app.state, "model_file_cache", None)
            if cache is not None:
                cache.invalidate()
        freed = 0
        failed: list[str] = []
        for path in doomed:
            try:
                info = path.stat()
                size = info.st_size if info.st_nlink <= 1 else 0
                path.unlink()
                freed += size
            except OSError:
                failed.append(str(path))
        if model.engine == "bline":
            # Its files sit in folders of their own. rmdir only takes empty ones.
            root = Path(c.paths.models_dir).expanduser()
            for folder in sorted({p for path in doomed for p in path.parents if root in p.parents}, reverse=True):
                with suppress(OSError):
                    folder.rmdir()
        return {
            "removed": name,
            "deleted_files": len(doomed) - len(failed),
            "freed_mb": freed // 1_048_576,
            "failed": failed,
        }
