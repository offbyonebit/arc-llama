"""OpenAI-compatible HTTP server.

Mounts on `cfg.server.host:cfg.server.port` and forwards requests to whichever
llama-server backend the router decides is the right one for the model id in
the request body.

Also exposes a small admin surface used by the bundled web UI and the TUI:

    GET  /admin/status        — full snapshot (gpus, models, who's loaded)
    GET  /admin/integration   — read-only connection guidance for frontends
    GET  /admin/plugins       — catalog of installed plugins (UI panel)
    POST /admin/load/{name}   — preload a model without sending a chat request
    POST /admin/stop/{name}   — stop one model's llama-server
    POST /admin/stop-all      — stop every running llama-server

The web UI itself is a single static page mounted at `/` when the static dir
ships with the install.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import collections
import copy
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from arc_llama import __version__, bline_runtime, keep_alive
from arc_llama.agent import run_agent
from arc_llama.agent.changes import ChangeTracker, sweep_orphans
from arc_llama.agent.checkpoints import CheckpointStore
from arc_llama.agent.harness import (
    HARNESSES,
    OpenCodeError,
    clean_history,
    compose_prompt,
    experimental_enabled,
    filter_commands,
    find_binary,
    find_hermes_binary,
    list_capabilities,
    list_commands,
    run_hermes,
    run_opencode,
)
from arc_llama.agent.harness.opencode import context_limit
from arc_llama.agent.harness_history import (
    NativeHistoryError,
    get_native_session,
    list_native_sessions,
)
from arc_llama.agent.mcp_client import MCPClientManager
from arc_llama.agent.profiles import PROFILE_ID, ProfileStore
from arc_llama.agent.questions import clean_answers
from arc_llama.agent.repo_map import SemanticIndex
from arc_llama.agent.sessions import SESSION_ID, SessionStore
from arc_llama.api.attachments import MAX_UPLOAD_BYTES, register_attachment_routes, uploaded_file
from arc_llama.api.context_budget import register_context_budget_route
from arc_llama.api.integration import register_integration_route
from arc_llama.api.library import register_library_routes
from arc_llama.api.runtime import register_runtime_routes
from arc_llama.api.updates import register_update_routes
from arc_llama.api.work import ensure_work, register_work_routes
from arc_llama.api_keys import ApiKeyStore
from arc_llama.benchmark import BENCHMARK_HEADER
from arc_llama.bline_runtime import BLineError
from arc_llama.chat_store import Chat, ChatMessage, ChatStore, validate_compaction
from arc_llama.config import Config, default_config_path, load_config
from arc_llama.engines import engine_capabilities
from arc_llama.failures import StartupFailureError
from arc_llama.gguf_meta import gguf_total_bytes, read_gguf_meta
from arc_llama.harness_install import (
    HarnessInstallError,
    HarnessInstallManager,
    is_managed,
    managed_installs,
    remove_harness,
)
from arc_llama.harness_install import offer as harness_offer
from arc_llama.model_compatibility import CompatibilityChecks
from arc_llama.model_library import (
    DownloadManager,
    deletable_files,
    disk_report,
    repo_options,
    search_repos,
)
from arc_llama.network_info import own_url
from arc_llama.perf_history import METRICS as PERF_METRICS
from arc_llama.perf_history import PerfHistory
from arc_llama.plugin_api import PLUGIN_API_VERSION, _event_bus
from arc_llama.plugins import (
    PluginDiscovery,
    build_catalog,
    load_plugins,
    register_plugins,
    shutdown_plugins,
    startup_plugins,
)
from arc_llama.resources import ResourceLeaseManager
from arc_llama.router import Router, model_vram_fit_info
from arc_llama.skills import load_skills
from arc_llama.stream_metrics import StreamMetricsObserver, generation_rate
from arc_llama.upstream import UpstreamManager

log = logging.getLogger("arc_llama.server")

_REASONING_FORMATS = {"auto", "none", "deepseek", "deepseek-legacy"}


async def _iter_sse_body(response: httpx.Response, *, require_done: bool = False):
    """Forward bytes unchanged; recognize only an SSE terminator line."""
    tail = b""
    async for chunk in response.aiter_raw():
        yield chunk
        combined = tail + chunk
        if any(line.strip() == b"data: [DONE]" for line in combined.splitlines()):
            return
        tail = combined[-64:]
    if require_done:
        raise httpx.ReadError("Inference stream ended without a completion marker")


class _LocalStreamingResponse(StreamingResponse):
    """Also finalize when the client disappears before body iteration starts."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Local stream finalizers are idempotent; the normal body/background
            # paths may already have settled this request.
            if self.background is not None:
                await self.background()


def _strip_response_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower()
        not in (
            "transfer-encoding",
            "content-encoding",
            "content-length",
            "connection",
        )
        # llama-server lets every website read its answers by default. Our own
        # CORS rules decide that, not the engine's.
        and not k.lower().startswith("access-control-")
    }


def _local_request_body(body: dict[str, Any], target_path: str) -> bytes:
    """Apply Arc Llama's stable local chat defaults and encode the request.

    llama.cpp's generic ``deepseek`` default does not recognize every model's
    channel markers. Its ``auto`` parser selects from the active chat template
    and returns reasoning through ``reasoning_content`` for streaming and
    non-streaming requests. Explicit supported values remain available for
    clients that need llama.cpp's raw or legacy behavior.
    """
    if target_path == "/v1/chat/completions":
        requested = body.get("reasoning_format")
        if requested is None:
            body = {**body, "reasoning_format": "auto"}
        elif not isinstance(requested, str) or requested not in _REASONING_FORMATS:
            allowed = ", ".join(sorted(_REASONING_FORMATS))
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported reasoning_format {requested!r}. Choose one of: {allowed}.",
            )
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"}


def _cors_origins() -> list[str]:
    """Return explicitly allowed browser origins for the OpenAI API.

    The compose example uses Open WebUI on localhost:3000. Deployments with a
    different browser origin can opt in through ``ARC_LLAMA_CORS_ORIGINS`` as a
    comma-separated list; an empty value disables cross-origin browser access.
    """
    configured = os.environ.get("ARC_LLAMA_CORS_ORIGINS")
    if configured is not None:
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    return ["http://localhost:3000", "http://127.0.0.1:3000"]


def _origin_host(origin: str) -> str | None:
    try:
        from urllib.parse import urlparse

        return urlparse(origin).hostname
    except Exception:
        return None


def _is_cross_origin(request: Request) -> bool:
    """True when the request carries an Origin header other than this server's own.

    Browsers attach an ``Origin`` header to cross-origin requests. A same-origin
    request (the bundled UI) or a non-browser client (curl, the TUI) sends no
    ``Origin``, so those are never treated as cross-origin. This lets us refuse
    cross-origin access to the token-leaking ``/admin/session-token`` endpoint
    without breaking the OpenAI-compatible ``/v1`` surface. Another port on this
    machine is another site, even one that CORS lets use the inference API.
    """
    origin = request.headers.get("Origin")
    return bool(origin) and origin != f"{request.url.scheme}://{request.headers.get('host', '')}"


def _from_foreign_website(request: Request) -> bool:
    """True when a website that isn't ours made the browser send this request.

    Any page can post to 127.0.0.1, and callers on this machine need no key, so
    CORS alone only hides the answer. Programs send no ``Origin``. Desktop apps,
    editors and browser add-ons send one with a scheme of their own, which a
    website can't fake. ``null`` counts as a website: any page can send it.
    """
    origin = request.headers.get("origin")
    # Only the browser can set Sec-Fetch-Site. It covers our own page behind a
    # proxy that changes the Host header.
    if not origin or request.headers.get("sec-fetch-site") == "same-origin":
        return False
    allowed = _cors_origins()
    if origin in allowed or "*" in allowed:
        return False
    scheme, separator, _ = origin.lower().partition("://")
    if separator and scheme not in ("", "http", "https"):
        return False
    # Any port of the same computer is fine, and so are names that always mean
    # this one: Windows desktop apps call themselves tauri.localhost.
    site = _origin_host(origin)
    own = {*_LOOPBACK_HOSTS, "0.0.0.0", _origin_host(f"http://{request.headers.get('host', '')}")}
    return not site or (site not in own and not site.endswith(".localhost"))


def _host_is_loopback(request: Request) -> bool:
    """True when the Host header names a loopback address, not a DNS name."""
    host = request.headers.get("host", "")
    hostname = _origin_host(f"http://{host}") if host else None
    return hostname is not None and hostname.lower() in _LOOPBACK_HOSTS


def _token_matches(provided: str, expected: str) -> bool:
    """Compare a header token against a configured secret as bytes.

    HTTP headers arrive decoded as latin-1. Curl sends accented characters as
    UTF-8 bytes while browsers send latin-1 (with unencodable characters
    replaced). Comparing bytes also avoids hmac.compare_digest's TypeError on
    non-ASCII str inputs.
    """
    raw = provided.encode("latin-1", errors="replace")
    utf8_match = secrets.compare_digest(raw, expected.encode("utf-8"))
    latin1_match = secrets.compare_digest(raw, expected.encode("latin-1", errors="replace"))
    return utf8_match or latin1_match


async def _require_admin(request: Request) -> None:
    """Require the configured admin token in the Authorization header.

    When ``cfg.server.admin_token`` is unset the dependency is a no-op so
    existing single-user deployments keep working. If a token is configured,
    callers must supply ``Authorization: Bearer <token>``.
    """
    cfg: Config = request.app.state.cfg
    token = cfg.server.admin_token
    if not token:
        return

    auth = request.headers.get("Authorization", "")
    scheme, _, provided = auth.partition(" ")
    if scheme.lower() != "bearer" or not provided:
        raise HTTPException(status_code=401, detail="Admin token required")
    if not _token_matches(provided, token):
        raise HTTPException(status_code=403, detail="Invalid admin token")


_CLIENT_PROTECTED_PREFIXES = ("/v1/", "/api/")


def _openai_error(status: int, message: str) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": "server_error" if status >= 500 else "invalid_request_error",
            "code": "model_not_found" if message.startswith("Unknown model") else None,
            "category": "http_error",  # Chat offers Retry on an error that has one
        }
    }


def _api_error(path: str, status: int, detail: Any, headers: Any = None) -> JSONResponse:
    """An error in the shape that apps for this API look in. ``detail`` is for our own pages."""
    from arc_llama.messages_api import error_response

    message = detail if isinstance(detail, str) else json.dumps(detail)
    if path.startswith("/v1/messages"):
        return error_response(message, status)
    error = {"error": message} if path.startswith("/api/") else _openai_error(status, message)
    return JSONResponse({**error, "detail": detail}, status_code=status, headers=headers)


def _bearer(request: Request) -> str:
    scheme, _, provided = request.headers.get("Authorization", "").partition(" ")
    return provided.strip() if scheme.lower() == "bearer" else ""


def client_allowed(request: Request) -> bool:
    """Whether a caller may use the inference API (``/v1/*``, ``/api/*``).

    Loopback callers always may. Remote callers may while no API key exists
    (the behaviour before keys were introduced) and afterwards only with a
    valid key or the admin token.
    """
    peer = request.client.host if request.client else ""
    if peer in _LOOPBACK_HOSTS:
        return True
    store: ApiKeyStore | None = getattr(request.app.state, "api_keys", None)
    if store is None or not store:
        return True
    provided = _bearer(request)
    if not provided and request.scope["path"] in ("/v1/messages", "/v1/messages/count_tokens"):
        provided = request.headers.get("x-api-key", "").strip()
    if not provided:
        return False
    token = request.app.state.cfg.server.admin_token
    if token and _token_matches(provided, token):
        return True
    return store.verify(provided) is not None


def _chats_allowed(request: Request) -> bool:
    """Whether a caller may use the saved chats (``/v1/chats*``).

    Saved agent chats hold the file contents the agent read, so an API key is
    not enough: callers need the admin token, or must be on this machine.
    A web page open on this machine is not trusted just for that. DNS rebinding
    makes its requests look local, but Host still names the page's own site.
    """
    token = request.app.state.cfg.server.admin_token
    if not token or _token_matches(_bearer(request), token):
        return True
    peer = request.client.host if request.client else ""
    return peer in _LOOPBACK_HOSTS and _host_is_loopback(request) and not _is_cross_origin(request)


def _idle_busy(app: FastAPI, *, now: float | None = None) -> bool:
    """Protect whole turns and sweeps, including pauses between HTTP requests."""
    state = app.state
    now = time.monotonic() if now is None else now
    state.idle_holds = {
        key: value for key, value in state.idle_holds.items() if value[1] > now
    }
    tuner = getattr(state, "tuner", None)
    work = getattr(state, "work", None)
    return bool(
        state.idle_holds
        or (tuner and tuner.is_sweep_running)
        or state.cfg.model_saved_settings
        or any(state.active_harness_runs.values())
        or (work and work.active is not None)
    )


def _stop_loads_on_first_signal(app: FastAPI) -> None:
    """Make Ctrl+C and SIGTERM stop models that are still loading right away.

    uvicorn waits for open requests before the app's shutdown runs, and a chat
    waiting on a load held that wait until the load was done. This wraps the
    handlers uvicorn installed; it restores its originals when it exits."""
    if threading.current_thread() is not threading.main_thread():
        return
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous = signal.getsignal(sig)
        if not callable(previous):
            continue

        def handler(signum: int, frame: Any, previous: Any = previous) -> None:
            router = getattr(app.state, "router", None)
            if router is not None and router._loading_futures:
                def start() -> None:
                    app.state.exit_stop_task = loop.create_task(router._stop_loading(list(router._loading_futures)))

                loop.call_soon_threadsafe(start)
            previous(signum, frame)

        signal.signal(sig, handler)


def create_app(
    cfg: Config | None = None,
    config_path: Path | None = None,
    plugins: list[Any] | None = None,
) -> FastAPI:
    cfg = cfg or load_config()
    # Sandboxed agent commands must not reach this API (admin token, unconfined runs).
    from arc_llama.agent import landlock

    landlock.protect_port(cfg.server.port)
    state_dir = None
    if cfg.paths.state_dir:
        state_dir = Path(cfg.paths.state_dir).expanduser()

    # Discover and instantiate plugins lazily. ``plugins`` is an explicit
    # override for tests; when None we discover from installed entry points.
    # Discovery happens here (app creation), not at import time, so optional
    # plugin dependencies are never pulled in just by importing arc_llama.
    if plugins is None:
        # Discovery records keep failed and disabled plugins visible in the
        # admin catalog without ever running their code.
        discovery = PluginDiscovery()
        app_plugins: list[Any] = load_plugins(discovery=discovery)
    else:
        discovery = PluginDiscovery()
        app_plugins = list(plugins)

    async def _add_bline_model(entry: bline_runtime.BLineModel, image: str) -> None:
        """Put a finished install into the config and the router."""
        async with _get_config_lock(app):
            previous, models = cfg.bline.image, list(cfg.models)
            cfg.bline.image = image
            try:
                if not any(m.name == entry.id and m.engine == "bline" for m in cfg.models):
                    gpu = bline_runtime.pick_gpu(cfg, entry)
                    problem = bline_runtime.unfit_reason(entry, gpu)
                    if gpu is None or problem:
                        raise BLineError(problem)
                    bline_runtime.register_bline_model(cfg, entry, gpu=gpu)
                cfg.save(config_path or default_config_path())
            except Exception:
                cfg.bline.image, cfg.models[:] = previous, models
                raise
        # A new version is for every B-Line model, or two of them would run different ones.
        for model in list(cfg.models):
            if model.name == entry.id or (model.engine == "bline" and previous != image):
                try:
                    await app.state.router.rebuild_model(model.name)
                except StartupFailureError as exc:
                    # Still running on the old version. Its next start takes the new one.
                    log.warning("B-Line model %s couldn't be stopped for the update: %s", model.name, exc)
        if previous and previous != image:
            # It only takes up space now. Docker keeps it while something still runs on it.
            await asyncio.to_thread(bline_runtime.remove_image, previous)

    @asynccontextmanager
    async def services(app: FastAPI):
        app.state.router = Router(cfg, log_dir=state_dir)
        app.state.upstream_mgr = UpstreamManager(cfg.upstreams)
        app.state.cfg = cfg
        app.state.compatibility_checks = CompatibilityChecks()
        app.state.model_file_cache = _ModelFileInfoCache()
        app.state.scan_lock = asyncio.Lock()
        app.state.config_lock = asyncio.Lock()
        app.state.started_at = time.time()
        # Exclusive GPU arbitration for plugin tasks (vision, ...). Built
        # after the router — it delegates all llama-server process
        # management to it — and before plugin startup so plugins can grab
        # it from app.state in their startup hooks.
        app.state.resources = ResourceLeaseManager(app.state.router)
        app.state.router.events = _event_bus(app)
        history = PerfHistory.for_state_dir(state_dir) if state_dir else None
        app.state.perf_history = history
        router_timings = getattr(app.state.router, "timings", None)
        if history is not None and router_timings is not None:
            router_timings.history = history
        pending_confirmations: dict[str, tuple[asyncio.Event, dict[str, bool]]] = {}
        pending_plan_approvals: dict[str, tuple[asyncio.Event, dict[str, bool]]] = {}
        app.state.pending_confirmations = pending_confirmations
        app.state.pending_plan_approvals = pending_plan_approvals
        # run_id -> (answered, {"questions": [...], "answers": [[...]] | None}) for a question the model is waiting on
        app.state.pending_questions = {}
        app.state.work_runs = {}
        app.state.work_finishing = {}
        app.state.work_undone = collections.OrderedDict()
        app.state.active_harness_runs = collections.Counter()
        app.state.idle_holds = {}
        app.state.model_reload_errors = {}
        app.state.model_last_good_settings = {}
        app.state.model_reloading = set()
        app.state.model_reload_gen = {}
        app.state.reload_tasks = set()
        app.state.harness_installs = HarnessInstallManager(cfg, config_path or default_config_path())
        app.state.bline_installer = bline_runtime.BLineInstaller(cfg, _add_bline_model)
        app.state.work_profiles = ProfileStore((state_dir / "work-profiles.json") if state_dir else Path(".arc_llama_work_profiles.json"))
        app.state.work_sessions = SessionStore((state_dir / "work-sessions") if state_dir else Path(".arc_llama_work_sessions"))
        app.state.work_undo_dir = (state_dir / "work-undo") if state_dir else Path(".arc_llama_work_undo")
        if state_dir:
            swept = sweep_orphans(app.state.work_undo_dir)
            if swept:
                log.info("removed %d leftover work-undo folder(s) from earlier runs", swept)
        if state_dir:
            app.state.chat_store = ChatStore(state_dir / "chats")
            app.state.checkpoint_store = CheckpointStore(
                state_dir / "checkpoints", state_dir=state_dir
            )
            app.state.semantic_index = SemanticIndex(state_dir / "semantic_index")
        else:
            app.state.chat_store = ChatStore(Path(".arc_llama_chats"))
            app.state.checkpoint_store = CheckpointStore(Path(".arc_llama_checkpoints"))
            app.state.semantic_index = SemanticIndex(Path(".arc_llama_semantic_index"))
        app.state.checkpoint_store.cleanup()
        app.state.work = None
        if state_dir and (state_dir / "work" / "work.sqlite3").exists():
            await ensure_work(app)
        load_skills(cfg.paths.skills_dir)
        app.state.mcp_manager = MCPClientManager(cfg.active_mcp_servers())
        tuner: Any | None = None
        if getattr(cfg, "tune", None) and cfg.tune.auto:
            from arc_llama.autotune import start_autotuner

            save_path = config_path or default_config_path()

            def _save_cfg() -> None:
                cfg.save(save_path)

            tuner = await start_autotuner(
                cfg, app.state.router, version=__version__, on_save=_save_cfg
            )
            app.state.tuner = tuner
        async def idle_loop() -> None:
            while True:
                await asyncio.sleep(15)
                try:
                    await asyncio.to_thread(app.state.router.rotate_logs)
                except Exception:
                    log.exception("log rotation check failed")
                try:
                    if any(m.idle_unload_minutes for m in cfg.models):
                        await app.state.router.unload_idle(lambda: _idle_busy(app))
                except Exception:
                    log.exception("idle unload check failed")

        if any(m.engine == "bline" for m in cfg.models):
            await app.state.router.clear_leftovers()
        from arc_llama.template_caps import TemplateCapsCache

        template_caps = TemplateCapsCache(state_dir)
        app.state.template_caps = template_caps
        template_caps.schedule_refresh(
            m.path
            for m in cfg.models
            if m.engine == "llama_cpp"
            and not (m.recipe or {}).get("embedding")
            and not (m.recipe or {}).get("reranking")
        )
        idle_task = asyncio.create_task(idle_loop())
        watchdog = getattr(app.state.router, "watchdog", None)
        if watchdog is not None:
            watchdog.busy = lambda: bool(tuner and tuner.is_sweep_running)
            watchdog.start()
        try:
            await startup_plugins(app_plugins, app)
            app.state.mcp_manager.start_background()
            yield
        finally:
            idle_task.cancel()
            try:
                await idle_task
            except asyncio.CancelledError:
                pass
            for tracker in app.state.work_runs.values():
                tracker.close()
            if getattr(app.state, "work", None) is not None:
                await app.state.work.shutdown()
            if app.state.api_keys is not None:
                app.state.api_keys.flush()
            if app.state.perf_history is not None:
                app.state.perf_history.flush()
            await app.state.compatibility_checks.shutdown()
            await template_caps.aclose()
            first_answer = getattr(app.state, "first_answer", None)
            if first_answer is not None:
                await first_answer.shutdown()
            downloads = getattr(app.state, "downloads", None)
            if downloads is not None:
                await downloads.shutdown()
            harness_installs = getattr(app.state, "harness_installs", None)
            if harness_installs is not None:
                await harness_installs.shutdown()
            await app.state.bline_installer.shutdown()
            await shutdown_plugins(app_plugins, app)
            if tuner is not None:
                await tuner.stop()
            await app.state.mcp_manager.stop()
            if cfg.upstreams:
                await app.state.upstream_mgr.close()
            tasks = list(getattr(app.state, "reload_tasks", ()))
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await app.state.router.shutdown()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # uvicorn binds the port only after startup returns, so run the slow
        # startup in a task and let /health answer "starting" meanwhile. The
        # task also runs the teardown: MCP sessions must close in the task
        # that opened them.
        ready = app.state.ready = asyncio.Event()
        started = app.state.started = asyncio.Event()
        app.state.startup_error = None
        stop = asyncio.Event()

        async def run() -> None:
            try:
                async with services(app):
                    ready.set()
                    started.set()
                    await stop.wait()
            except Exception as exc:
                if ready.is_set():
                    raise
                log.exception("arc-llama startup failed")
                app.state.startup_error = str(exc) or type(exc).__name__
                # `arc-llama serve` sets this so a failed startup still exits
                # with code 3 and systemd's Restart=on-failure retries it.
                on_failure = getattr(app.state, "on_startup_failure", None)
                if on_failure is not None:
                    on_failure()
            finally:
                started.set()

        task = asyncio.create_task(run())
        _stop_loads_on_first_signal(app)
        try:
            yield
        finally:
            stop.set()
            if not ready.is_set():
                task.cancel()
            await asyncio.wait({task})
            if not task.cancelled():
                task.result()

    app = FastAPI(title="arc-llama", version=__version__, lifespan=lifespan)
    app.state.plugin_discovery = discovery

    # Register plugin routes before the static mount so plugin paths are not
    # shadowed by the catch-all web UI. A plugin failure here is isolated.
    # Status is recorded per app (not per lifespan) because register() runs
    # now, before the lifespan starts; /admin/plugins reads it later.
    app.state.plugin_status = {}
    register_plugins(app, app_plugins)

    app.state.cfg = cfg
    app.state.api_keys = (
        ApiKeyStore.for_state_dir(cfg.paths.state_dir) if cfg.paths.state_dir else None
    )

    def _startup_pending(request: Request) -> JSONResponse | None:
        ready = getattr(request.app.state, "ready", None)
        if ready is None or ready.is_set():
            return None
        error = request.app.state.startup_error
        body = {"status": "error", "detail": error} if error else {"status": "starting"}
        return JSONResponse(status_code=503, content=body)

    @app.middleware("http")
    async def wait_for_startup(request: Request, call_next):
        # Everything but /health waits for startup rather than reach half-built state.
        started = getattr(request.app.state, "started", None)
        if started is not None and request.url.path != "/health":
            await started.wait()
            pending = _startup_pending(request)
            if pending is not None:
                path = request.scope["path"]
                if path.startswith(_CLIENT_PROTECTED_PREFIXES):
                    return _api_error(path, 503, f"Arc Llama couldn't start: {request.app.state.startup_error or 'it is shutting down'}")
                return pending
        return await call_next(request)

    @app.middleware("http")
    async def require_client_key(request: Request, call_next):
        # Use the path the router sees; request.url also depends on client headers.
        path = request.scope["path"]
        if path.startswith(_CLIENT_PROTECTED_PREFIXES) and not client_allowed(request):
            if path in ("/v1/messages", "/v1/messages/count_tokens"):
                from arc_llama.messages_api import error_response

                return error_response("An API key is required for remote access. Send x-api-key or Authorization: Bearer <key>.", 401)
            message = (
                "An API key is required for remote access. Send 'Authorization: Bearer <key>'; "
                "create one with 'arc-llama keys create NAME'."
            )
            if path.startswith("/api/"):
                return _api_error(path, 401, message)
            return JSONResponse(
                status_code=401,
                content={"error": {"message": message, "type": "invalid_request_error", "code": "invalid_api_key"}},
            )
        # 403, not 401: the chat page answers 401 by asking for an API key.
        if path.startswith("/v1/chats") and not _chats_allowed(request):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": (
                        "Saved chats are only available on the computer running Arc Llama, "
                        "at http://127.0.0.1 or http://localhost, or with the admin token."
                    ),
                    # history.js then keeps this browser's chats in the browser.
                    "code": "saved_chats_not_shared",
                },
            )
        if path.startswith(_CLIENT_PROTECTED_PREFIXES) and _from_foreign_website(request):
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": (
                            "Arc Llama doesn't take requests from this website. If you trust it, add "
                            "its address to ARC_LLAMA_CORS_ORIGINS and restart Arc Llama."
                        ),
                        "type": "permission_error",
                        "code": "website_not_allowed",
                    }
                },
            )
        return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        path = request.scope["path"]
        if not path.startswith(_CLIENT_PROTECTED_PREFIXES):
            return await http_exception_handler(request, exc)
        return _api_error(path, exc.status_code, exc.detail, exc.headers)

    @app.get("/admin/api-keys")
    async def list_api_keys(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        store: ApiKeyStore | None = request.app.state.api_keys
        return {"keys": store.list() if store is not None else []}

    @app.post("/admin/api-keys")
    async def create_api_key(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        store: ApiKeyStore | None = request.app.state.api_keys
        if store is None:
            raise HTTPException(status_code=503, detail="No state directory for API keys")
        try:
            body = await request.json()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}") from e
        name = body.get("name") if isinstance(body, dict) else None
        if not isinstance(name, str):
            raise HTTPException(status_code=400, detail="name must be a string")
        try:
            key, plaintext = store.create(name)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return {**key.public(), "key": plaintext}

    @app.delete("/admin/api-keys/{key_id}")
    async def revoke_api_key(
        key_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        store: ApiKeyStore | None = request.app.state.api_keys
        try:
            revoked = store is not None and store.revoke(key_id)
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        if not revoked:
            raise HTTPException(status_code=404, detail=f"Unknown API key: {key_id!r}")
        return {"revoked": key_id}

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=None)
    async def health(request: Request) -> dict[str, Any] | JSONResponse:
        """Liveness probe for the arc-llama router itself; 503 "starting" until startup ends."""
        pending = _startup_pending(request)
        if pending is not None:
            return pending
        rt: Router = request.app.state.router
        uptime = time.time() - request.app.state.started_at
        # "Loaded" means the health check passed, not merely that a process
        # exists: during a cold start (tens of seconds) or a crash-respawn the
        # subprocess is alive but the port is not serving, and reporting that
        # as loaded misleads dashboards and scripts that gate on it.
        loaded = [
            m.name
            for m in rt.all_models()
            if rt._servers.get(m.name)
            and rt._servers[m.name].is_running
            and rt._servers[m.name].ready
        ]
        # A model launch or relaunch (first load, tuner, settings Apply) says
        # "loading". Still 200: the router itself is up, and clients that only
        # check the code keep working. Every launch goes through ensure_active,
        # so a running-but-not-ready server outside it is one being stopped.
        loading = sorted(rt._loading_futures)
        return {
            "status": "loading" if loading else "ok",
            "uptime_seconds": round(uptime, 2),
            "loaded_models": loaded,
            "loaded_model_count": len(loaded),
            "loading_models": loading,
        }

    @app.get("/admin/session-token")
    async def admin_session_token(request: Request) -> dict[str, str | None]:
        """Hand the bundled first-party web UI its own admin token.

        Deliberately not gated by ``_require_admin`` -- it exists so the
        static page served by this same process can bootstrap itself without
        the user copy-pasting a token. Instead it's gated on the *connection*
        being loopback: the browser talking to the bundled UI on the same
        machine always looks like a loopback peer to us, so this stays
        zero-friction for the default deployment. But if the server is bound
        to a LAN/public address, a remote caller's TCP peer address won't be
        loopback, so they get refused here and have to obtain the token
        out-of-band (CLI startup output, config file) like any other
        non-local caller -- this endpoint must never become a way to fetch
        the secret over the network it's meant to guard.
        """
        peer = request.client.host if request.client else ""
        if peer not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            raise HTTPException(status_code=403, detail="Loopback connections only")
        # A cross-origin browser request (e.g. a malicious page on another host
        # that the user happens to visit) would otherwise be able to read the
        # admin token back via CORS and then drive the admin surface. Refuse
        # any request that carries a non-loopback Origin header.
        if _is_cross_origin(request):
            raise HTTPException(status_code=403, detail="Cross-origin requests are not allowed")
        # DNS rebinding: a page on attacker.example can point its name at
        # 127.0.0.1 and then make a *same-origin* fetch here, which carries no
        # Origin header. The Host header still names the attacker's domain, so
        # only hand the token out when the request was addressed to loopback.
        if not _host_is_loopback(request):
            raise HTTPException(status_code=403, detail="Use http://127.0.0.1 or http://localhost")
        c: Config = request.app.state.cfg
        return {"admin_token": c.server.admin_token}

    @app.get("/admin/metrics")
    async def admin_metrics(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Operational counters and current GPU/model state."""
        rt: Router = request.app.state.router
        c: Config = request.app.state.cfg
        uptime = time.time() - request.app.state.started_at
        # "Loaded" means the health check passed, not merely that a process
        # exists: during a cold start (tens of seconds) or a crash-respawn the
        # subprocess is alive but the port is not serving, and reporting that
        # as loaded misleads dashboards and scripts that gate on it.
        loaded = [
            m.name
            for m in rt.all_models()
            if rt._servers.get(m.name)
            and rt._servers[m.name].is_running
            and rt._servers[m.name].ready
        ]
        # Test routers may predate the timings member; omit the block rather
        # than fail the whole endpoint when it is missing.
        timings = getattr(rt, "timings", None)
        timings_snapshot = timings.snapshot() if timings is not None else None
        return {
            "uptime_seconds": round(uptime, 2),
            "loads": rt.metrics["loads"],
            "stops": rt.metrics["stops"],
            "load_errors": rt.metrics["load_errors"],
            "last_load_at": rt.metrics["last_load_at"],
            "last_error": rt.metrics["last_error"],
            "active_models": loaded,
            "timings": timings_snapshot,
            "autotune": {
                "auto": c.tune.auto,
                "models": [
                    {
                        "name": m.name,
                        "tune_state": m.tune_state,
                        "tuned_at": m.tuned_at,
                        "tune_error": m.tune_error,
                        "before_after": getattr(
                            getattr(request.app.state, "tuner", None), "last_results", {}
                        ).get(m.name),
                    }
                    for m in rt.all_models()
                ],
            },
            "gpus": [
                {
                    "pci_slot": g.pci_slot,
                    "name": g.name,
                    "arch": g.arch,
                    "vram_mb": g.vram_mb,
                    "enabled": g.enabled,
                }
                for g in c.gpus
            ],
        }

    @app.get("/admin/metrics/history")
    async def admin_metrics_history(
        request: Request,
        model: str | None = None,
        metric: str | None = None,
        days: float = Query(30, gt=0, le=90),
        _auth: None = Depends(_require_admin),
    ) -> dict[str, Any]:
        """Hourly medians of real-traffic measurements, for trend charts."""
        history: PerfHistory | None = getattr(request.app.state, "perf_history", None)
        if metric is not None and metric not in PERF_METRICS:
            raise HTTPException(
                status_code=400, detail=f"metric must be one of {list(PERF_METRICS)}"
            )
        points = history.query(model, metric, days) if history is not None else []
        return {"bucket_seconds": 3600, "points": points}

    async def _list_model_entries(request: Request) -> list[dict[str, Any]]:
        rt: Router = request.app.state.router
        mgr: UpstreamManager = request.app.state.upstream_mgr
        data: list[dict[str, Any]] = []
        file_cache = _get_model_file_cache(request.app)
        # Local models
        for m in rt.all_models():
            srv = rt._servers.get(m.name)
            file_info = file_cache.get_cached(m.path)
            if file_info is None:
                file_info = await asyncio.to_thread(file_cache.get, m.path)
            created = file_info.mtime
            caps, tools_supported = _effective_model_caps(
                request.app,
                m,
                pre_stat=file_info.stat_key,
                file_exists=file_info.exists,
            )
            data.append(
                {
                    "id": m.name,
                    "object": "model",
                    "owned_by": "arc-llama",
                    "created": created,
                    "metadata": {
                        "display_name": m.display_name,
                        "path": m.path,
                        "missing": not file_info.exists,
                        "model_file_mb": getattr(m, "model_file_mb", None),
                        "gpu_pci_slot": m.gpu_pci_slot,
                        "loaded": bool(srv and srv.is_running and srv.ready),
                        "aliases": list(m.aliases),
                        "capabilities": caps,
                        "tools_supported": tools_supported,
                        "thinking_mode": _effective_thinking_mode(
                            request.app,
                            m,
                            pre_stat=file_info.stat_key,
                            file_exists=file_info.exists,
                        ),
                        "ctx": (m.recipe or {}).get("ctx"),
                        "engine": m.engine,
                        "engine_build": (
                            getattr(srv, "engine_build", None)
                            if (srv and srv.is_running and srv.ready)
                            else None
                        ),
                        "vision_supported": _effective_vision_supported(request.app, m),
                        "bline_preset": m.bline_preset or None,
                        "bline_vision_preset": bline_runtime.bline_vision_preset_info(m),
                        "engine_capabilities": engine_capabilities(m).to_dict(),
                    },
                }
            )
            for alias in m.aliases:
                if alias != m.name:
                    data.append(
                        {
                            "id": alias,
                            "object": "model",
                            "owned_by": "arc-llama-alias",
                            "created": created,
                            "metadata": {"canonical": m.name},
                        }
                    )
        # Upstream models
        try:
            upstream_models = await mgr.models()
        except Exception:
            upstream_models = []
        for entry_id, u in _upstream_entry_ids(rt, upstream_models):
            data.append(
                {
                    "id": entry_id,
                    "object": "model",
                    "owned_by": f"upstream:{u.upstream_name}",
                    "created": 0,
                    "metadata": {
                        **u.metadata,
                        "upstream": u.upstream_name,
                        "upstream_model": u.id,
                        "offline": bool(getattr(u, "offline", False)),
                    },
                }
            )
        return data

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict:
        return {"object": "list", "data": await _list_model_entries(request)}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str, request: Request) -> dict[str, Any]:
        for entry in await _list_model_entries(request):
            if entry["id"] == model_id:
                return entry
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_id!r}")

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    @app.post("/v1/responses")
    async def chat_or_completions(request: Request):
        return await _proxy_post(request, request.url.path)

    @app.post("/v1/messages")
    async def messages_api(request: Request):
        from arc_llama.messages_api import error_response, from_openai, to_openai

        try:
            body = await _read_json_body(request)
            payload = await asyncio.to_thread(to_openai, body)
            request._body = json.dumps(payload).encode("utf-8")  # type: ignore[attr-defined]
            response = await _proxy_post(request, "/v1/chat/completions")
            return await from_openai(response, body["model"])
        except HTTPException as exc:
            return error_response(str(exc.detail), exc.status_code)

    @app.post("/v1/messages/count_tokens")
    async def messages_count_tokens(request: Request):
        from arc_llama.api.context_budget import (
            count_messages_input_tokens,
            estimate_input_tokens,
            is_backend_resident,
        )
        from arc_llama.messages_api import error_response, normalize_documents, to_openai

        try:
            body = await _read_json_body(request)

            def _prepare() -> tuple[dict[str, Any], dict[str, Any]]:
                normalized = normalize_documents(body)
                # Counting ignores output limit, so substitute 1 even when omitted or null.
                for_count = (
                    {**normalized, "max_tokens": 1}
                    if normalized.get("max_tokens") is None
                    else normalized
                )
                return normalized, to_openai(for_count)

            normalized, payload = await asyncio.to_thread(_prepare)
            rt: Router = request.app.state.router
            model = _find_local_exact(rt, payload["model"])
            backend = rt._servers.get(model.name) if model is not None else None
            if model is not None and is_backend_resident(rt, model, backend):
                try:
                    anthropic_body = None
                    if getattr(model, "engine", "llama_cpp") == "bline":
                        anthropic_body = {
                            k: v for k, v in normalized.items() if k != "max_tokens"
                        }
                        anthropic_body["model"] = model.name
                    count = await asyncio.wait_for(
                        count_messages_input_tokens(
                            request, model, backend, payload, anthropic_body=anthropic_body
                        ),
                        timeout=3.0,
                    )
                except (
                    asyncio.TimeoutError,
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    KeyError,
                    AttributeError,
                ):
                    count = estimate_input_tokens(payload)
            else:
                count = estimate_input_tokens(payload)
            return JSONResponse({"input_tokens": int(count)})
        except HTTPException as exc:
            return error_response(str(exc.detail), exc.status_code)

    @app.post("/v1/rerank")
    async def rerank(request: Request):
        """Rank documents against a query with a reranker model.

        The target model needs ``reranking = true`` in its recipe, which
        starts its llama-server with ``--reranking``.
        """
        return await _proxy_post(request, "/v1/rerank", streaming_ok=False)

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        return await _proxy_post(request, "/v1/embeddings", streaming_ok=False)

    @app.get("/api/version")
    async def ollama_version() -> dict[str, str]:
        """Return the server version in Ollama's shape."""
        return {"version": __version__}

    @app.get("/api/tags")
    async def ollama_tags(request: Request) -> dict:
        """Return the registry in Ollama's model-list shape."""
        models = await list_models(request)
        local_models = _router_models(request.app.state.router)
        local_meta = await asyncio.to_thread(_collect_ollama_tags_meta, local_models)
        result = []
        for item in models["data"]:
            owned_by = item.get("owned_by", "arc-llama")
            lookup = (
                item["id"]
                if owned_by == "arc-llama"
                else item.get("metadata", {}).get("canonical")
                if owned_by == "arc-llama-alias"
                else None
            )
            if lookup is not None and lookup in local_meta:
                size_bytes, details = local_meta[lookup]
            else:
                size_bytes = int(item.get("metadata", {}).get("model_file_mb", 0) or 0) * 1024 * 1024
                details = {"family": owned_by}
            result.append(
                {
                    "name": item["id"],
                    "model": item["id"],
                    "modified_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(item.get("created", 0))
                    ),
                    "size": size_bytes,
                    "digest": "",
                    "details": details,
                }
            )
        return {"models": result}

    @app.post("/api/chat")
    async def ollama_chat(request: Request):
        body = await _read_json_body(request)
        messages = body.get("messages")
        if messages is None or messages == []:
            return await _ollama_lifecycle(
                request, body.get("model", ""), body.get("keep_alive"), generate=False
            )
        if not isinstance(messages, list):
            return JSONResponse({"error": "Ollama chat requests require a messages array"}, status_code=400)
        thinking_mode: str | None = None
        if _ollama_think_needs_mode(body.get("think")) and isinstance(body.get("model"), str):
            local_model, _ = await _resolve_agent_model(request, body["model"])
            if local_model is not None:
                thinking_mode = await _resolve_thinking_mode(request.app, local_model)
        try:
            payload = _ollama_to_openai(body, messages=messages, thinking_mode=thinking_mode)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        request._body = json.dumps(payload).encode("utf-8")  # type: ignore[attr-defined]
        response = await _proxy_post(request, "/v1/chat/completions")
        return _openai_response_as_ollama(response, body.get("model", ""), generate=False)

    @app.post("/api/generate")
    async def ollama_generate(request: Request):
        body = await _read_json_body(request)
        prompt = body.get("prompt")
        if prompt is None:
            prompt = ""
        if not isinstance(prompt, str):
            return JSONResponse({"error": "Ollama generate requests require a string prompt"}, status_code=400)
        if not prompt:
            return await _ollama_lifecycle(
                request, body.get("model", ""), body.get("keep_alive"), generate=True
            )
        messages = []
        if "system" in body:
            messages.append({"role": "system", "content": body["system"]})
        messages.append({"role": "user", "content": prompt, "images": body.get("images", [])})
        thinking_mode: str | None = None
        if _ollama_think_needs_mode(body.get("think")) and isinstance(body.get("model"), str):
            local_model, _ = await _resolve_agent_model(request, body["model"])
            if local_model is not None:
                thinking_mode = await _resolve_thinking_mode(request.app, local_model)
        try:
            payload = _ollama_to_openai(
                body, messages=messages, generate=True, thinking_mode=thinking_mode
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        request._body = json.dumps(payload).encode("utf-8")  # type: ignore[attr-defined]
        response = await _proxy_post(request, "/v1/chat/completions")
        return _openai_response_as_ollama(response, body.get("model", ""), generate=True)

    @app.post("/api/embed")
    async def ollama_embed(request: Request):
        body = await _read_json_body(request)
        model_name = body.get("model")
        if not isinstance(model_name, str) or not model_name.strip():
            return JSONResponse({"error": "model must be a nonempty string"}, status_code=400)
        input_val = body.get("input")
        if isinstance(input_val, str):
            pass
        elif isinstance(input_val, list) and all(isinstance(item, str) for item in input_val):
            pass
        else:
            return JSONResponse(
                {"error": "Ollama embed requests require a string or string array input"},
                status_code=400,
            )
        dimensions = body.get("dimensions")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                return JSONResponse({"error": "dimensions must be a positive integer"}, status_code=400)
        if input_val == []:
            rt = request.app.state.router
            mgr = request.app.state.upstream_mgr
            local = _find_local_exact(rt, model_name)
            if local is None:
                try:
                    await mgr.models()
                except Exception:
                    pass
                upstream_match = mgr.find_model(model_name)
                if upstream_match is None and rt.cfg.upstreams and rt.cfg.find_model(model_name) is None:
                    try:
                        await mgr.refresh()
                    except Exception:
                        pass
                    upstream_match = mgr.find_model(model_name)
                if upstream_match is None:
                    local = rt.cfg.find_model(model_name)
                    if local is None:
                        return JSONResponse({"error": f"Unknown model: {model_name!r}"}, status_code=404)
            if local is not None:
                try:
                    _check_local_capabilities(rt, local.name, {"model": model_name, "input": []}, "/v1/embeddings")
                except HTTPException as exc:
                    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)
            return JSONResponse({"model": model_name, "embeddings": []})
        payload: dict[str, Any] = {"model": model_name, "input": input_val}
        if dimensions is not None:
            payload["dimensions"] = dimensions
        request._body = json.dumps(payload).encode("utf-8")  # type: ignore[attr-defined]
        try:
            response = await _proxy_post(request, "/v1/embeddings", streaming_ok=False)
        except HTTPException as exc:
            return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)
        if hasattr(response, "body_iterator"):
            chunks: list[bytes] = []
            try:
                async for chunk in response.body_iterator:
                    chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
            finally:
                aclose = getattr(response.body_iterator, "aclose", None)
                if callable(aclose):
                    await aclose()
            raw_bytes = b"".join(chunks)
        else:
            raw_bytes = bytes(getattr(response, "body", b"") or b"")
        try:
            data = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = {}
        if response.status_code >= 400:
            err = data.get("error") if isinstance(data, dict) else None
            if isinstance(err, dict):
                msg = str(err.get("message") or "").strip()
            elif isinstance(err, str):
                msg = err.strip()
            elif isinstance(data, dict) and data.get("detail"):
                msg = str(data["detail"]).strip()
            else:
                msg = ""
            if not msg:
                msg = raw_bytes.decode("utf-8", errors="replace").strip() or f"Upstream error ({response.status_code})"
            return JSONResponse({"error": msg}, status_code=response.status_code)
        rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            return JSONResponse({"error": "Embedding backend returned an unexpected payload"}, status_code=502)
        indexed = sorted(
            enumerate(rows),
            key=lambda pair: (
                pair[1]["index"]
                if isinstance(pair[1], dict)
                and isinstance(pair[1].get("index"), int)
                and not isinstance(pair[1].get("index"), bool)
                else pair[0]
            ),
        )
        embeddings: list[Any] = []
        for _idx, item in indexed:
            if not isinstance(item, dict) or "embedding" not in item:
                return JSONResponse({"error": "Embedding backend omitted vector data"}, status_code=502)
            embeddings.append(item["embedding"])
        result: dict[str, Any] = {"model": model_name, "embeddings": embeddings}
        usage = data.get("usage") if isinstance(data, dict) else None
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
            result["prompt_eval_count"] = prompt_tokens
        return JSONResponse(result)

    @app.post("/api/show")
    async def ollama_show(request: Request):
        body = await _read_json_body(request)
        query = body.get("model")
        if not isinstance(query, str) or not query:
            return JSONResponse({"error": "model must be a nonempty string"}, status_code=400)
        if body.get("verbose"):
            return JSONResponse({"error": "Only basic library metadata is available; verbose tokenizer metadata is unsupported"}, status_code=400)
        model = next((m for m in request.app.state.router.all_models() if query in [m.name, *m.aliases]), None)
        if model is None:
            return JSONResponse({"error": "No local model metadata for that name"}, status_code=404)
        srv = request.app.state.router._servers.get(model.name)
        if getattr(model, "engine", "") == "bline":
            rt_caps = _bline_runtime_caps(request.app.state.router, model)
        else:
            rt_caps = (
                getattr(srv, "runtime_caps", None)
                if srv and getattr(srv, "is_running", False) and getattr(srv, "ready", False)
                else None
            )
        cache = getattr(request.app.state, "template_caps", None)
        return await asyncio.to_thread(
            _ollama_model_info,
            model,
            runtime_caps=rt_caps,
            template_caps_cache=cache,
        )

    @app.get("/api/ps")
    async def ollama_ps(request: Request):
        router = request.app.state.router
        loaded = []
        for model in router.all_models():
            server = router._servers.get(model.name)
            if not (server and server.is_running and server.ready):
                continue
            info = await asyncio.to_thread(_ollama_model_info, model)
            entry: dict[str, Any] = {"name": model.name, "model": model.name, "details": info["details"]}
            try:
                entry["size"] = await asyncio.to_thread(gguf_total_bytes, model.path)
            except OSError:
                pass
            loaded.append(entry)
        return {"models": loaded}

    @app.get("/api/bline/catalog")
    async def bline_catalog() -> dict[str, Any]:
        """What the page offers. Reads nothing slow and starts no program."""
        offered = bline_runtime.bline_available()
        return {
            "available": offered,
            "attribution": bline_runtime.BLINE_ATTRIBUTION,
            "upstream_repo": bline_runtime.BLINE_UPSTREAM_REPO,
            "update": bline_runtime.update_offered(cfg) if offered else "",
            "removable_bytes": bline_runtime.removable_bytes(cfg) if offered else 0,
            "models": [
                {"id": m.id, "display_name": m.display_name, "needs": m.needs, "notes": m.notes,
                 "added": any(have.name == m.id and have.engine == "bline" for have in cfg.models)}
                for m in bline_runtime.BLINE_MODELS if offered
            ],
        }

    @app.get("/admin/bline/plan")
    async def bline_plan(model: str, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """Everything a person should know before saying yes to the download."""
        try:
            entry = bline_runtime.bline_model(model)
            await asyncio.to_thread(bline_runtime.refresh_releases, cfg)
            return await asyncio.to_thread(bline_runtime.install_plan, cfg, entry)
        except BLineError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/admin/bline/job")
    async def bline_job(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        return request.app.state.bline_installer.state

    @app.post("/admin/bline/install")
    async def bline_install(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """Start the install the person agreed to. ``image`` is the one their plan showed."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or set(body) != {"model", "image"}:
            raise HTTPException(status_code=400, detail="Send exactly 'model' and 'image', as shown by the plan.")
        try:
            entry = bline_runtime.bline_model(str(body["model"]))
            plan = await asyncio.to_thread(bline_runtime.install_plan, cfg, entry)
        except BLineError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if body["image"] != plan["image"]:
            raise HTTPException(status_code=409, detail="The offered version changed. Reload the page and look again.")
        if plan["problem"]:
            raise HTTPException(status_code=409, detail=plan["problem"])
        installer: bline_runtime.BLineInstaller = request.app.state.bline_installer
        if installer.running or installer.preparing or installer.removing:
            raise HTTPException(
                status_code=409,
                detail="B-Line is being removed."
                if installer.removing
                else "B-Line is already being installed.",
            )
        installer.preparing = True
        try:
            if plan.get("gpu_pci_slot"):
                try:
                    await request.app.state.router.unload_gpu(plan["gpu_pci_slot"])
                except StartupFailureError as exc:
                    raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
            try:
                installer.start(entry, plan["image"])
            except BLineError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return installer.state
        finally:
            installer.preparing = False

    @app.post("/admin/bline/cancel")
    async def bline_cancel(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, bool]:
        return {"cancelling": request.app.state.bline_installer.cancel()}

    @app.post("/admin/bline/remove")
    async def bline_remove(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """Take B-Line itself off this PC, once no model needs it."""
        installer: bline_runtime.BLineInstaller = request.app.state.bline_installer
        if installer.running or installer.preparing or installer.removing:
            raise HTTPException(status_code=409, detail="B-Line is being installed or removed right now.")
        installer.removing = True
        try:
            async with _get_config_lock(request.app):
                if any(model.engine == "bline" for model in cfg.models):
                    raise BLineError("A model still runs on B-Line. Delete it first, or restart Arc Llama if you don't see one.")
                fresh = await asyncio.to_thread(load_config, config_path or default_config_path())
                if any(model.engine == "bline" for model in fresh.models):  # added from a terminal, maybe
                    raise BLineError("A model still runs on B-Line. Delete it first, or restart Arc Llama if you don't see one.")
                snapshot = copy.deepcopy(cfg)
            kept = await asyncio.to_thread(bline_runtime.remove_bline, snapshot)
            async with _get_config_lock(request.app):
                if any(model.engine == "bline" for model in cfg.models):
                    raise BLineError("A model still runs on B-Line. Delete it first, or restart Arc Llama if you don't see one.")
                previous_image = cfg.bline.image
                if not kept:
                    cfg.bline.image = snapshot.bline.image
                try:
                    cfg.save(config_path or default_config_path())
                except OSError:
                    cfg.bline.image = previous_image
                    raise
        except (BLineError, OSError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            installer.removing = False
        return {"kept": kept}

    @app.post("/v1/agent")
    async def agent_endpoint(request: Request, _auth: None = Depends(_require_admin)):
        """Run the local coding agent and stream tool-execution events.

        Needs the admin token: the agent reads files anywhere ``root`` points.

        Request body:
            {
                "model": "model-id",
                "task": "user task",
                "auto_confirm": false,
                "plan_mode": false,
                "max_turns": 30,
                "root": "/optional/project/root",  // defaults to agent.root in config
                "profile": "optional-profile-name", // must match the server's active profile
                "harness": "builtin" | "opencode" | "hermes",  // experimental; default "builtin"
                "local_only": true,                 // opencode only: never reach cloud providers
                "track_changes": false,             // emit a final "changes" event and allow undo
                "questions": false                  // the client answers question_required (POST .../answer);
                                                    // without it the model is never offered a way to ask
            }

        Returns a text/event-stream of JSON objects:
            {"type": "status", "message": "..."}
            {"type": "plan", "content": "..."}
            {"type": "assistant", "content": "..."}
            {"type": "tool_call", "id": "...", "name": "...", "arguments": {...}}
            {"type": "tool_result", "id": "...", "name": "...", "content": "...", "error": false}
            {"type": "confirm_required", "id": "...", "run_id": "...", "tool": "...", "arguments": {...}}
            {"type": "question_required", "id": "...", "run_id": "...", "call_id": "...", "questions": [...]}
            {"type": "error", "message": "..."}
            {"type": "done"}
        """
        body = await _read_json_body(request)

        model = body.get("model")
        task = body.get("task")
        if (
            not isinstance(model, str)
            or not model.strip()
            or not isinstance(task, str)
            or not task.strip()
        ):
            raise HTTPException(
                status_code=400, detail="'model' and 'task' must be nonempty strings"
            )
        for key in ("root", "folder", "profile"):
            if body.get(key) is not None and not isinstance(body[key], str):
                raise HTTPException(status_code=400, detail=f"{key} must be a string")
        for key in ("auto_confirm", "plan_mode", "track_changes", "questions"):
            if key in body and not isinstance(body[key], bool):
                raise HTTPException(status_code=400, detail=f"{key} must be a boolean")
        max_turns = body.get("max_turns", 30)
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise HTTPException(status_code=400, detail="max_turns must be a positive integer")

        work_session_id = body.get("work_session_id")
        if work_session_id is not None and (not isinstance(work_session_id, str) or not SESSION_ID.fullmatch(work_session_id)):
            raise HTTPException(status_code=400, detail="invalid work_session_id")
        history = clean_history(body.get("history"))
        if history is None:
            raise HTTPException(status_code=400, detail="history must be a list of {role, content} messages")
        harness = body.get("harness", "builtin")
        if harness not in HARNESSES:
            raise HTTPException(status_code=400, detail=f"harness must be one of {list(HARNESSES)}")
        local_only = body.get("local_only", True)
        if not isinstance(local_only, bool):
            raise HTTPException(status_code=400, detail="local_only must be a boolean")
        if harness == "hermes" and (body.get("auto_confirm", False) or not local_only):
            raise HTTPException(status_code=400, detail="Hermes uses native approvals and requires local inference; auto-approve is unavailable")
        work_type = body.get("work_type", "code")
        if work_type not in WORK_TYPES:
            raise HTTPException(status_code=400, detail=f"work_type must be one of {list(WORK_TYPES)}")
        if work_type == "documents":
            if harness != "builtin":
                raise HTTPException(status_code=400, detail="Documents work uses the built-in agent")
            doc_model, upstream_match = await _resolve_agent_model(request, model)
            if doc_model is not None:
                vision_state = _effective_vision_supported(request.app, doc_model)
                has_vision = vision_state is not False
            elif upstream_match is not None:
                has_vision = "vision" in (upstream_match.metadata.get("capabilities") or [])
            else:
                has_vision = False
            if not has_vision:
                detail = (
                    bline_runtime.bline_vision_disabled_message(doc_model)
                    if doc_model is not None and getattr(doc_model, "engine", "") == "bline"
                    else (
                        f"Documents work needs a model that can read images, and {model!r} cannot. "
                        "Choose a vision model (one with a vision projector)."
                    )
                )
                raise HTTPException(status_code=400, detail=detail)
        tool_profile: dict[str, Any] | None = None
        profile_id = body.get("tool_profile_id")
        if profile_id is not None:
            if harness != "opencode":
                raise HTTPException(status_code=400, detail="Tool profiles need the OpenCode harness")
            tool_profile = request.app.state.work_profiles.get(profile_id) if isinstance(profile_id, str) else None
            if tool_profile is None:
                raise HTTPException(status_code=400, detail="That tool profile no longer exists")
        harness_command = body.get("command")
        command_arguments = body.get("arguments", "")
        if harness_command is not None:
            if harness != "opencode":
                raise HTTPException(status_code=400, detail="Slash commands need the OpenCode harness")
            if not isinstance(harness_command, str) or not re.fullmatch(r"[\w.:-]{1,100}", harness_command):
                raise HTTPException(status_code=400, detail="command must be a command name")
            if not isinstance(command_arguments, str) or len(command_arguments) > 20000:
                raise HTTPException(status_code=400, detail="arguments must be a string")
        if harness != "builtin":
            if not experimental_enabled(cfg):
                raise HTTPException(
                    status_code=403,
                    detail="External harnesses are experimental. Enable Work in System settings or set ARC_LLAMA_EXPERIMENTAL_AGENT=1.",
                )

        auto_confirm = bool(body.get("auto_confirm", False))
        plan_mode = bool(body.get("plan_mode", False))
        # Only a client that shows questions may let the model ask; anyone else would leave it waiting.
        answers_questions = bool(body.get("questions", False))
        folder = body.get("folder") or ""
        root_path = body.get("root") or cfg.agent.root
        root = Path(root_path).expanduser()
        if body.get("root") and not root.is_absolute():
            root = Path.home() / root      # a typed relative path means "inside the home folder", not the server's cwd
        root = root.resolve()
        if (harness != "builtin" or body.get("track_changes", False)) and not root.is_dir():
            near = root
            while near != near.parent and not near.is_dir():
                near = near.parent
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Project folder not found on the server: {root}",
                    "closest": str(near) if near.is_dir() else None,
                },
            )
        prompt = compose_prompt(task, history, str(root))
        requested_profile = body.get("profile")
        active_profile = cfg.agent.profile
        if requested_profile is not None and requested_profile != active_profile:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Server is running profile {active_profile!r}; "
                    f"requested profile {requested_profile!r} is not active. "
                    "Start a server with the requested profile or omit the field."
                ),
            )

        run_id = str(uuid.uuid4())
        pending = request.app.state.pending_confirmations
        confirm_event = asyncio.Event()
        confirm_result: dict[str, Any] = {"approved": False, "approval_id": None, "waiting": False}
        pending[run_id] = (confirm_event, confirm_result)

        pending_plans = request.app.state.pending_plan_approvals
        plan_event = asyncio.Event()
        plan_result: dict[str, bool] = {"approved": False}
        if plan_mode:
            pending_plans[run_id] = (plan_event, plan_result)

        pending_questions = request.app.state.pending_questions

        base_url = own_url(cfg.server)
        chat_store: ChatStore = request.app.state.chat_store
        checkpoint_store: CheckpointStore = request.app.state.checkpoint_store
        semantic_index: SemanticIndex = request.app.state.semantic_index

        # Create a chat to hold the agent run transcript.
        agent_chat_id: str | None = None
        try:
            title = task.strip().split("\n")[0][:80] or "Agent task"
            agent_chat = chat_store.create(str(uuid.uuid4()), title, folder=folder)
            agent_chat_id = agent_chat.id
        except Exception as e:
            log.warning("Could not create agent chat: %s", e)

        async def confirm_callback(call_id: str, tool: str, arguments: dict) -> bool:
            try:
                await confirm_event.wait()
                return bool(confirm_result["approved"])
            finally:
                confirm_result["waiting"] = False
                confirm_result["approval_id"] = None

        async def plan_callback(plan_text: str) -> bool:
            await plan_event.wait()
            return plan_result["approved"]

        async def question_callback(question_id: str, questions: list[dict[str, Any]]) -> list[list[str]] | None:
            answered = asyncio.Event()
            slot: dict[str, Any] = {"questions": questions, "answers": None}
            pending_questions[run_id] = (answered, slot)
            try:
                await answered.wait()
            finally:
                pending_questions.pop(run_id, None)
            return slot["answers"]

        tracker: ChangeTracker | None = None
        if body.get("track_changes", False):
            tracker = ChangeTracker(root, request.app.state.work_undo_dir / run_id)

        async def event_stream() -> AsyncGenerator[str, None]:
            transcript: list[ChatMessage] = [ChatMessage(role="user", content=task)]
            kept = False
            tracker_begun = False
            runner_started = False
            tracker_finished = False
            runner: Any = None
            harness_counted = False
            streamed_message: ChatMessage | None = None
            active_harness_runs = request.app.state.active_harness_runs
            finish_event: asyncio.Event | None = None
            if tracker is not None:
                finish_event = asyncio.Event()
                request.app.state.work_finishing[run_id] = finish_event

            async def _finalize_tracker() -> dict[str, Any] | None:
                nonlocal kept, tracker_finished
                if tracker is None or not tracker_begun or not runner_started or tracker_finished:
                    return None
                summary: dict[str, Any] | None = None
                with anyio.CancelScope(shield=True):
                    try:
                        summary = await asyncio.to_thread(tracker.finish)
                    except OSError as e:
                        tracker_finished = True
                        log.warning("Could not summarize Work changes for %s: %s", run_id, e)
                        return None
                    tracker_finished = True
                    if summary["files"]:
                        runs = request.app.state.work_runs
                        runs[run_id] = tracker
                        kept = True
                        for old in list(runs)[:-8]:        # keep only the most recent runs undoable
                            runs.pop(old).discard()
                return summary

            try:
                if tracker is not None:
                    with anyio.CancelScope(shield=True):
                        await asyncio.to_thread(tracker.begin)
                    tracker_begun = True
                if harness == "opencode":
                    local_model, _upstream_match = await _resolve_agent_model(request, model)
                    backend = request.app.state.router._servers.get(local_model.name) if local_model else None
                    context_argv = (backend.plan.argv if backend else
                                    local_model.launch_recipe().to_argv() if local_model else [])
                    runner = run_opencode(
                        task=prompt,
                        model=model,
                        base_url=base_url,
                        root=root,
                        auto_confirm=auto_confirm,
                        confirm_callback=confirm_callback,
                        question_callback=question_callback if answers_questions else None,
                        local_only=local_only,
                        command=harness_command,
                        arguments=command_arguments,
                        tool_profile=tool_profile,
                        session_title=task,
                        binary=cfg.agent.opencode_bin,
                        context_tokens=context_limit(context_argv),
                    )
                elif harness == "hermes":
                    runner = run_hermes(
                        task=prompt, model=model, base_url=base_url, root=root,
                        auto_confirm=auto_confirm, confirm_callback=confirm_callback,
                        local_only=local_only, binary=cfg.agent.hermes_bin,
                    )
                else:
                    # Upstream or unprobed B-Line models: unknown, so keep sending images.
                    local_model, _upstream_match = await _resolve_agent_model(request, model)
                    supports_vision = (
                        local_model is None
                        or _effective_vision_supported(request.app, local_model) is not False
                    )
                    from arc_llama.agent.context import model_context_tokens

                    model_ctx = model_context_tokens(local_model)
                    runner = run_agent(
                        task=prompt,
                        model=model,
                        base_url=base_url,
                        root=root,
                        supports_vision=supports_vision,
                        context_tokens=model_ctx,
                        auto_confirm=auto_confirm,
                        confirm_callback=confirm_callback,
                        plan_mode=plan_mode,
                        plan_callback=plan_callback,
                        question_callback=question_callback if answers_questions else None,
                        run_id=run_id,
                        checkpoint_store=checkpoint_store,
                        max_turns=max_turns,
                        report_context=True,
                        chat_store=chat_store,
                        extra={"semantic_index": semantic_index},
                        work_type=work_type,
                    )
                active_harness_runs[harness] += 1
                harness_counted = True
                yield f"data: {json.dumps({'type': 'run', 'run_id': run_id})}\n\n"
                runner_started = True
                async for event in runner:
                    if event.get("type") == "harness_session" and work_session_id:
                        try:
                            await asyncio.to_thread(request.app.state.work_sessions.link_harness_session, work_session_id, event.get("session_id"))
                        except (OSError, ValueError):
                            log.warning("Could not link generated harness session to its Work conversation")
                    if event.get("type") == "confirm_required":
                        # Each destructive tool needs its own approval. Reset
                        # before publishing the event so a fast reply is not lost.
                        confirm_event.clear()
                        approval_id = str(uuid.uuid4())
                        confirm_result["approved"] = False
                        confirm_result["approval_id"] = approval_id
                        confirm_result["waiting"] = True
                        event = {**event, "run_id": run_id, "approval_id": approval_id}
                    if event.get("type") in ("plan", "question_required"):
                        event = {**event, "run_id": run_id}
                    if event.get("type") == "checkpoint":
                        event = {**event, "run_id": run_id}
                    yield f"data: {json.dumps(event)}\n\n"

                    if event.get("type") == "assistant_delta" and event.get("content"):
                        if streamed_message is None:
                            streamed_message = ChatMessage(role="assistant", content="")
                            transcript.append(streamed_message)
                        streamed_message.content += event["content"]
                    elif event.get("type") == "assistant" and event.get("content"):
                        streamed_message = None
                        transcript.append(ChatMessage(role="assistant", content=event["content"]))
                    elif event.get("type") == "tool_call":
                        streamed_message = None
                    elif event.get("type") == "tool_result":
                        streamed_message = None
                        label = event.get("name", "tool")
                        content = event.get("content", "")
                        transcript.append(ChatMessage(role="tool", content=f"{label}:\n{content}"))
                summary = await _finalize_tracker()
                if summary is not None:
                    yield f"data: {json.dumps({'type': 'changes', 'run_id': run_id, **summary})}\n\n"
            finally:
                # A Stop or browser disconnect must close the adapter before
                # summarizing the tree, so edits already made remain undoable.
                try:
                    with anyio.CancelScope(shield=True):
                        close_runner = getattr(runner, "aclose", None)
                        if close_runner is not None:
                            try:
                                await close_runner()
                            except Exception as e:
                                log.warning("Could not close agent runner for %s: %s", run_id, e)
                        await _finalize_tracker()
                finally:
                    if harness_counted:
                        active_harness_runs[harness] -= 1
                    if tracker is not None and not kept:
                        tracker.discard()
                    if finish_event is not None:
                        request.app.state.work_finishing.pop(run_id, None)
                        finish_event.set()
                    pending.pop(run_id, None)
                    pending_plans.pop(run_id, None)
                    pending_questions.pop(run_id, None)
                    if agent_chat_id is not None:
                        try:
                            chat = chat_store.get(agent_chat_id)
                            if chat is not None:
                                chat.messages.extend(transcript)
                                chat_store.save(chat)
                        except Exception as e:
                            log.warning("Could not save agent transcript: %s", e)
            yield "data: [DONE]\n\n"

        stream = event_stream()

        async def _close_stream() -> None:
            with anyio.CancelScope(shield=True):
                await stream.aclose()

        return _LocalStreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            background=BackgroundTask(_close_stream),
        )

    @app.get("/v1/agent/commands")
    async def agent_commands(
        request: Request, harness: str = "opencode", root: str = "", model: str = "arc-llama", profile_id: str = "",
        _auth: None = Depends(_require_admin),
    ) -> dict[str, Any]:
        """Slash commands the chosen harness offers for a project folder (empty for the built-in agent)."""
        if harness not in HARNESSES:
            raise HTTPException(status_code=400, detail=f"harness must be one of {list(HARNESSES)}")
        if harness in ("builtin", "hermes"):
            return {"commands": []}
        if not experimental_enabled(cfg):
            raise HTTPException(status_code=403, detail="External harnesses are experimental. Enable Work in System settings or set ARC_LLAMA_EXPERIMENTAL_AGENT=1.")
        folder = Path(root).expanduser() if root else Path.home()
        if not folder.is_absolute():
            folder = Path.home() / folder
        folder = folder.resolve()
        if not folder.is_dir():
            raise HTTPException(status_code=400, detail=f"Project folder not found on the server: {folder}")
        try:
            profile = request.app.state.work_profiles.get(profile_id) if profile_id else None
            # The probe runs the selected OpenCode for a while, so removing it must wait, as for a task.
            request.app.state.active_harness_runs["opencode"] += 1
            try:
                found = await list_commands(folder, model, binary=cfg.agent.opencode_bin)
            finally:
                request.app.state.active_harness_runs["opencode"] -= 1
            return {"commands": filter_commands(found, profile)}
        except OpenCodeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/v1/agent/capabilities")
    async def agent_capabilities(request: Request, root: str = "", _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """What a tool profile can switch on or off for a project: MCP servers, skills and web tools."""
        if not experimental_enabled(cfg):
            raise HTTPException(status_code=403, detail="External harnesses are experimental. Enable Work in System settings or set ARC_LLAMA_EXPERIMENTAL_AGENT=1.")
        folder = Path(root).expanduser() if root else Path.home()
        if not folder.is_absolute():
            folder = Path.home() / folder
        folder = folder.resolve()
        if not folder.is_dir():
            raise HTTPException(status_code=400, detail=f"Project folder not found on the server: {folder}")
        request.app.state.active_harness_runs["opencode"] += 1
        try:
            return await list_capabilities(folder, binary=cfg.agent.opencode_bin)
        except OpenCodeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            request.app.state.active_harness_runs["opencode"] -= 1

    @app.get("/v1/agent/profiles")
    async def agent_profiles(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        return {"profiles": await asyncio.to_thread(request.app.state.work_profiles.list)}

    @app.put("/v1/agent/profiles/{profile_id}")
    async def agent_profile_put(profile_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Body must be JSON") from exc
        try:
            return await asyncio.to_thread(request.app.state.work_profiles.save, profile_id, data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/v1/agent/profiles/{profile_id}")
    async def agent_profile_delete(profile_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        if not PROFILE_ID.fullmatch(profile_id):
            raise HTTPException(status_code=400, detail="invalid profile id")
        return {"deleted": await asyncio.to_thread(request.app.state.work_profiles.delete, profile_id)}

    @app.get("/v1/agent/sessions")
    async def agent_sessions(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """Saved Work conversations and native harness history, newest first."""
        sessions = await asyncio.to_thread(request.app.state.work_sessions.list)
        warnings: list[str] = []
        if experimental_enabled(cfg):
            native, warnings = await asyncio.to_thread(list_native_sessions)
            saved_ids = {item["id"] for item in sessions}
            represented_ids = set(saved_ids)
            by_id = {item["id"]: item for item in native}
            for item in sessions:
                linked = [by_id[sid] for sid in item.get("harness_sessions", []) if sid in by_id and sid not in represented_ids]
                if linked:
                    item["harness_history"] = sorted(linked, key=lambda entry: entry["updated"], reverse=True)
                    represented_ids.update(entry["id"] for entry in linked)
            sessions.extend(item for item in native if item["id"] not in represented_ids)
        return {"sessions": sorted(sessions, key=lambda item: item["updated"], reverse=True), "warnings": warnings}

    @app.get("/v1/agent/sessions/{session_id}")
    async def agent_session_get(session_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        try:
            record = await asyncio.to_thread(request.app.state.work_sessions.get, session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if record is None and experimental_enabled(cfg):
            try:
                record = await asyncio.to_thread(get_native_session, session_id)
            except NativeHistoryError as exc:
                raise HTTPException(status_code=413 if "too large" in str(exc) or "too many" in str(exc) else 503, detail=str(exc)) from exc
        if record is None:
            raise HTTPException(status_code=404, detail="No such session")
        return record

    @app.put("/v1/agent/sessions/{session_id}")
    async def agent_session_put(session_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Body must be JSON") from exc
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="Body must be a JSON object")
        try:
            return await asyncio.to_thread(request.app.state.work_sessions.save, session_id, data)
        except ValueError as exc:
            raise HTTPException(status_code=400 if "invalid" in str(exc) else 413, detail=str(exc)) from exc

    @app.delete("/v1/agent/sessions/{session_id}")
    async def agent_session_delete(session_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        try:
            removed = await asyncio.to_thread(request.app.state.work_sessions.delete, session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": removed}

    def _harness_status(name: str) -> dict[str, Any]:
        """Where the harness Work will use comes from, plus what the app can install."""
        configured = getattr(cfg.agent, f"{name}_bin")
        env_value = os.environ.get("ARC_LLAMA_OPENCODE_BIN" if name == "opencode" else "ARC_LLAMA_HERMES_BIN")
        found = (find_binary if name == "opencode" else find_hermes_binary)(configured)
        # Label the copy by the candidate that resolved, not by which settings exist:
        # a configured binary that was removed falls back to $ENV or PATH.
        configured_found = shutil.which(configured) if configured else None
        env_found = shutil.which(env_value) if env_value else None
        if found is None:
            source = "missing"
        elif configured_found and is_managed(cfg, found):
            source = "managed"
        elif configured_found:
            source = "config"
        elif env_found:
            source = "env"
        else:
            source = "path"
        managed = managed_installs(cfg, name)
        return {
            "available": found is not None,
            "source": source,
            "path": found,
            "configured_missing": configured if configured and not configured_found else None,
            "managed": [{k: m.get(k) for k in ("version", "tested", "path", "installed_at")} for m in managed],
            "install": harness_offer(cfg, name),
        }

    @app.put("/admin/settings")
    async def admin_settings(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        body = await _read_json_body(request)
        if set(body) != {"work_mode"} or type(body["work_mode"]) is not bool:
            raise HTTPException(status_code=400, detail="work_mode must be a boolean")
        async with _get_config_lock(request.app):
            previous = cfg.server.work_mode
            cfg.server.work_mode = body["work_mode"]
            try:
                cfg.save(config_path or default_config_path())
            except OSError as exc:
                cfg.server.work_mode = previous
                raise HTTPException(status_code=500, detail="Could not save Work setting") from exc
            saved_mode = cfg.server.work_mode
        return {"work_mode": saved_mode, "experimental": experimental_enabled(cfg)}

    @app.get("/admin/harnesses/jobs")
    async def harness_install_jobs(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        manager: HarnessInstallManager = request.app.state.harness_installs
        return {"jobs": [job.public() for job in manager.jobs.values()]}

    @app.post("/admin/harnesses/{name}/install")
    async def harness_install_start(name: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        if not experimental_enabled(cfg):
            raise HTTPException(status_code=403, detail="External harnesses are experimental. Enable Work in System settings or set ARC_LLAMA_EXPERIMENTAL_AGENT=1.")
        try:
            body = await request.json()
        except ValueError:
            body = {}
        version = body.get("version", "pinned") if isinstance(body, dict) else "pinned"
        manager: HarnessInstallManager = request.app.state.harness_installs
        try:
            job = manager.submit(name, version)
        except ValueError as exc:
            raise HTTPException(status_code=409 if "already running" in str(exc) else 400, detail=str(exc)) from exc
        return job.public()

    @app.post("/admin/harnesses/jobs/{job_id}/cancel")
    async def harness_install_cancel(job_id: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        if not request.app.state.harness_installs.cancel(job_id):
            raise HTTPException(status_code=404, detail="No running install with that id")
        return {"cancelling": job_id}

    @app.delete("/admin/harnesses/{name}/{version}")
    async def harness_remove(name: str, version: str, request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        if name not in ("opencode", "hermes"):
            raise HTTPException(status_code=400, detail="Unknown harness")
        if request.app.state.active_harness_runs[name] > 0:
            raise HTTPException(status_code=409, detail=f"A Work task is using {name}. Wait for it to finish.")
        if request.app.state.harness_installs.active() is not None:
            raise HTTPException(status_code=409, detail="An agent install is running. Wait for it to finish.")
        try:
            removed = await asyncio.to_thread(remove_harness, cfg, name, version, config_path=config_path or default_config_path())
        except HarnessInstallError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not removed:
            raise HTTPException(status_code=404, detail="That version is not installed by Arc Llama")
        return {"removed": version}

    @app.get("/v1/agent/info")
    async def agent_info(request: Request, _auth: None = Depends(_require_admin)) -> dict[str, Any]:
        """What the Work view can offer on this server."""
        experimental = experimental_enabled(cfg)
        upstream_models = await _upstream_models(request)
        no_tools: set[str] = set()
        for m in request.app.state.router.all_models():
            _caps, tools_supported = _effective_model_caps(request.app, m)
            if tools_supported is False:
                no_tools.add(m.name)
        for entry_id, u in _upstream_entry_ids(request.app.state.router, upstream_models):
            if u.metadata.get("tools_supported") is False:
                no_tools.add(entry_id)
        return {
            "experimental": experimental,
            "work_mode": cfg.server.work_mode,
            "root": str(Path(cfg.agent.root).expanduser().resolve()),
            "home": str(Path.home()),
            # Present only on servers whose adapter keeps destructive commands asking under auto-approve.
            "auto_approve": True,
            "work_types": [
                {"id": "code", "label": "Code", "needs_vision": False},
                {"id": "documents", "label": "Documents", "needs_vision": True},
            ],
            "vision_models": sorted(
                {
                    m.name
                    for m in request.app.state.router.all_models()
                    if "vision"
                    in model_capabilities(
                        m,
                        runtime_caps=_bline_runtime_caps(request.app.state.router, m),
                    )
                }
                | {
                    entry_id
                    for entry_id, u in _upstream_entry_ids(
                        request.app.state.router, upstream_models
                    )
                    if "vision" in (u.metadata.get("capabilities") or [])
                }
            ),
            "no_tools_models": sorted(no_tools),
            "harnesses": [
                {"id": "builtin", "label": "Built-in", "available": True},
                {"id": "opencode", "label": "OpenCode", **_harness_status("opencode")},
                {"id": "hermes", "label": "Hermes", **_harness_status("hermes"),
                 "auto_approve": False,
                 "approval_note": "Hermes asks before file edits and commands flagged by its own checks. Auto-approve is unavailable."},
            ],
        }

    @app.get("/v1/agent/folder")
    async def agent_folder(path: str = "", _auth: None = Depends(_require_admin)) -> dict[str, str]:
        """The remembered Work folder if it still exists here, otherwise the home folder."""
        folder = Path(path).expanduser()
        if not folder.is_absolute():
            folder = Path.home() / folder
        try:
            exists = bool(path.strip()) and os.path.isdir(folder)
        except (OSError, ValueError):
            exists = False
        return {"folder": path if exists else str(Path.home())}

    @app.get("/v1/agent/{run_id}/changes")
    async def agent_changes(
        run_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Return the recorded change summary for a run, waiting briefly if it is finalizing."""
        tracker: ChangeTracker | None = request.app.state.work_runs.get(run_id)
        if tracker is None:
            finishing: asyncio.Event | None = request.app.state.work_finishing.get(run_id)
            if finishing is not None:
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(finishing.wait(), timeout=15.0)
                tracker = request.app.state.work_runs.get(run_id)
        if tracker is None:
            undone = request.app.state.work_undone.get(run_id)
            if undone is not None:
                return {"run_id": run_id, "undoable": False, "undone": True, **undone}
            raise HTTPException(status_code=404, detail="Run has no recorded changes")
        return {"run_id": run_id, **tracker.summary()}

    @app.get("/v1/agent/{run_id}/changes/{path:path}")
    async def agent_change_diff(
        run_id: str, path: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        tracker: ChangeTracker | None = request.app.state.work_runs.get(run_id)
        if tracker is None:
            raise HTTPException(status_code=404, detail="Run has no recorded changes")
        diff = await asyncio.to_thread(tracker.diff_text, path)
        if diff is None:
            raise HTTPException(status_code=404, detail="No text diff available for that file")
        return {"path": path, "diff": diff}

    @app.post("/v1/agent/{run_id}/undo")
    async def agent_undo(
        run_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Undo the file changes recorded for a run. Files edited since are left alone."""
        runs = request.app.state.work_runs
        tracker: ChangeTracker | None = runs.get(run_id)
        if tracker is None:
            raise HTTPException(status_code=404, detail="Run has no recorded changes")
        result = await asyncio.to_thread(tracker.undo)
        if result["restored"] or not tracker.undoable:
            runs.pop(run_id, None)
            tracker.discard()
            if result["restored"] or result["skipped"]:
                undone_log = request.app.state.work_undone
                undone_log[run_id] = {
                    "restored": result["restored"],
                    "skipped": result["skipped"],
                }
                undone_log.move_to_end(run_id)
                while len(undone_log) > 256:
                    undone_log.popitem(last=False)
        return result

    @app.post("/v1/agent/{run_id}/confirm")
    async def confirm_agent_run(
        run_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, bool]:
        """Approve or deny a pending agent tool confirmation.

        Request body: {"approved": true|false, "approval_id": "<optional id>"}
        """
        body = await _read_json_body(request)
        if not isinstance(body.get("approved", False), bool):
            raise HTTPException(status_code=400, detail="approved must be a boolean")
        has_approval_id = "approval_id" in body
        approval_id = body.get("approval_id")
        if has_approval_id and (not isinstance(approval_id, str) or not approval_id.strip()):
            raise HTTPException(status_code=400, detail="approval_id must be a non-empty string")

        entry = request.app.state.pending_confirmations.get(run_id)
        if not entry:
            raise HTTPException(
                status_code=404, detail="Run not found or not awaiting confirmation"
            )

        event, result = entry
        if result.get("waiting") is not True:
            raise HTTPException(
                status_code=404, detail="Run not found or not awaiting confirmation"
            )
        if has_approval_id and result.get("approval_id") != approval_id:
            raise HTTPException(status_code=404, detail="Approval request is no longer active")
        result["approved"] = bool(body.get("approved", False))
        result["waiting"] = False
        result["approval_id"] = None
        event.set()
        return {"ok": True}

    @app.post("/v1/agent/{run_id}/answer")
    async def answer_agent_question(
        run_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, bool]:
        """Answer the question a running agent is waiting on.

        Request body: {"answers": [["chosen label or typed text", ...], ...]} with one list per
        question, or {"answers": null} to dismiss the question.
        """
        body = await _read_json_body(request)
        entry = request.app.state.pending_questions.get(run_id)
        if not entry:
            raise HTTPException(status_code=404, detail="Run not found or not waiting on a question")
        answered, slot = entry
        raw = body.get("answers")
        answers = None if raw is None else clean_answers(raw, len(slot["questions"]))
        if raw is not None and answers is None:
            raise HTTPException(status_code=400, detail="answers must hold one list of strings per question")
        slot["answers"] = answers
        answered.set()
        return {"ok": True}

    @app.post("/v1/agent/{run_id}/plan")
    async def approve_agent_plan(
        run_id: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, bool]:
        """Approve or deny the plan for a planning-mode agent run.

        Request body: {"approved": true|false}
        """
        body = await _read_json_body(request)
        if not isinstance(body.get("approved", False), bool):
            raise HTTPException(status_code=400, detail="approved must be a boolean")

        entry = request.app.state.pending_plan_approvals.get(run_id)
        if not entry:
            raise HTTPException(
                status_code=404, detail="Run not found or not awaiting plan approval"
            )

        event, result = entry
        result["approved"] = bool(body.get("approved", False))
        event.set()
        return {"ok": True}

    # ------------------------------------------------------------------
    # Chat history persistence
    # ------------------------------------------------------------------

    async def _chat_body(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Body must be a JSON object")
        if "thinking_enabled" in body and not isinstance(body["thinking_enabled"], bool):
            raise HTTPException(status_code=400, detail="thinking_enabled must be a boolean")
        if "expected_version" in body:
            expected_version = body["expected_version"]
            if type(expected_version) is not int or expected_version < 1:
                raise HTTPException(
                    status_code=400, detail="expected_version must be a positive integer"
                )
        if "model" in body and body["model"] is not None and not isinstance(body["model"], str):
            raise HTTPException(status_code=400, detail="model must be a string")
        return body

    def _chat_messages(body: dict[str, Any]) -> list[ChatMessage]:
        messages = body["messages"]
        if not isinstance(messages, list):
            raise HTTPException(status_code=400, detail="messages must be an array")
        try:
            return [ChatMessage.from_dict(message) for message in messages]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _persist_chat(store: ChatStore, chat: Chat) -> None:
        try:
            store.save(chat)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Could not save chat. Check disk space and storage permissions, then retry.",
            ) from exc

    def _check_expected_version(body: dict[str, Any], chat: Chat) -> JSONResponse | None:
        expected = body.get("expected_version")
        if expected is not None and chat.version != expected:
            return JSONResponse(
                {
                    "detail": (
                        f"This chat was updated elsewhere (saved version {chat.version}, "
                        f"expected {expected}). Reload to see the latest messages."
                    ),
                    "code": "chat_conflict",
                    "chat": chat.to_dict(),
                },
                status_code=409,
            )
        return None

    @app.get("/v1/chats")
    async def list_chats(request: Request, folder: str | None = Query(None)) -> dict[str, Any]:
        """Return a list of chat summaries ordered by most recently updated first.

        Pass ``?folder=...`` to filter; omit for all folders. Pass
        ``?folder=`` for the root/legacy folder only.
        """
        store: ChatStore = request.app.state.chat_store
        try:
            summaries = store.list_summaries(folder=folder)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"object": "list", "data": summaries}

    @app.get("/v1/chats/folders")
    async def list_chat_folders(request: Request) -> dict[str, Any]:
        """Return all folders with chat counts."""
        store: ChatStore = request.app.state.chat_store
        return {"object": "list", "data": store.list_folders()}

    @app.post("/v1/chats")
    async def create_chat(request: Request) -> dict[str, Any]:
        """Create a new chat.

        Body: {"id": "optional-id", "title": "optional title", "folder": "optional folder"}
        If no id is provided a UUID is generated. If no folder is provided,
        the chat is placed in the ``default`` folder.
        """
        body = await _chat_body(request)

        chat_id = body.get("id") or str(uuid.uuid4())
        title = body.get("title") or "Untitled chat"
        folder = body.get("folder") if body.get("folder") is not None else ""
        if not isinstance(folder, str):
            raise HTTPException(status_code=400, detail="folder must be a string")
        store: ChatStore = request.app.state.chat_store
        try:
            chat = store.create(
                chat_id,
                title,
                folder=folder,
                thinking_enabled=body.get("thinking_enabled", True),
                model=body.get("model") or "",
            )
        except FileExistsError:
            raise HTTPException(status_code=409, detail=f"Chat already exists: {chat_id}") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=503,
                detail="Could not create chat. Check disk space and storage permissions, then retry.",
            ) from exc
        return chat.to_dict()

    @app.post("/v1/chats/search")
    async def search_chats(request: Request) -> dict[str, Any]:
        """Search chat titles and messages.

        Body: {"query": "string", "limit": 20}
        Returns matching chats with the indices of matching messages.
        """
        body = await _chat_body(request)
        query = body.get("query", "")
        if not isinstance(query, str) or not query.strip():
            raise HTTPException(status_code=400, detail="query must be a nonempty string")
        try:
            value = body.get("limit", 20)
            if isinstance(value, bool) or not isinstance(value, (int, str)):
                raise ValueError
            limit = int(value)
            if limit < 1:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="limit must be a positive integer") from exc
        store: ChatStore = request.app.state.chat_store
        results = store.search(query, limit=limit)
        return {
            "object": "list",
            "data": [
                {
                    "chat": chat.summary(),
                    "matching_message_indices": indices,
                }
                for chat, indices in results
            ],
        }

    @app.get("/v1/chats/export")
    async def export_chats(
        request: Request, chat_id: str | None = None, format: str = "json"
    ) -> Any:
        """Export JSON, or one saved chat's transcript as Markdown."""
        store: ChatStore = request.app.state.chat_store
        if format not in {"json", "markdown"}:
            raise HTTPException(status_code=400, detail="format must be json or markdown")
        try:
            chat = store.get(chat_id) if chat_id else None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid chat_id") from exc
        if chat_id and chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        if format == "markdown":
            if chat is None:
                raise HTTPException(status_code=400, detail="chat_id is required for Markdown")
            parts = [f"# {' '.join(chat.title.splitlines())}"]
            safe_id = re.sub("[^A-Za-z0-9_-]", "_", chat.id)[:100]
            for message in chat.messages:
                parts.append(f"## {message.role.capitalize()}\n\n{message.content}")
                if message.images:
                    parts.append(f"[{len(message.images)} image attachment(s) omitted from Markdown.]")
            return Response(
                "\n\n".join(parts) + "\n", media_type="text/markdown",
                headers={"Content-Disposition": f'attachment; filename="arc-llama-chat-{safe_id}.md"'},
            )
        return {"version": 1, "exported_at": time.time(), "chats": [chat.to_dict()] if chat else store.export_all()}

    @app.post("/v1/chats/import")
    async def import_chats(request: Request) -> dict[str, Any]:
        """Import chats from an export document.

        Body: {"chats": [...], "overwrite": false}
        Existing chats are skipped unless ``overwrite`` is true.
        """
        body = await _chat_body(request)
        chats = body.get("chats")
        if not isinstance(chats, list):
            raise HTTPException(status_code=400, detail="'chats' must be an array")
        store: ChatStore = request.app.state.chat_store
        overwrite = body.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise HTTPException(status_code=400, detail="overwrite must be a boolean")
        result = store.import_chats(chats, overwrite=overwrite)
        return {
            "imported": result["imported"],
            "skipped": result["skipped"],
            "errors": result["errors"],
            "error_details": result["error_details"],
        }

    @app.get("/v1/chats/{chat_id}")
    async def get_chat(chat_id: str, request: Request) -> dict[str, Any]:
        """Return a full chat including all messages."""
        store: ChatStore = request.app.state.chat_store
        chat = store.get(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat.to_dict()

    @app.put("/v1/chats/{chat_id}")
    async def update_chat(chat_id: str, request: Request) -> Any:
        """Replace an entire chat (title and/or messages)."""
        body = await _chat_body(request)

        store: ChatStore = request.app.state.chat_store
        chat = store.get(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        conflict = _check_expected_version(body, chat)
        if conflict is not None:
            return conflict

        if "title" in body:
            chat.title = str(body["title"])
        if "thinking_enabled" in body:
            chat.thinking_enabled = body["thinking_enabled"]
        if "model" in body and body["model"] is not None:
            chat.model = str(body["model"])
        if "messages" in body:
            chat.messages = _chat_messages(body)
            # A replacement transcript invalidates an old summary unless the
            # caller explicitly supplies the matching metadata.
            chat.compaction = None
        if "compaction" in body:
            try:
                chat.compaction = validate_compaction(body["compaction"], len(chat.messages))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        _persist_chat(store, chat)
        return chat.to_dict()

    @app.patch("/v1/chats/{chat_id}")
    async def patch_chat(chat_id: str, request: Request) -> Any:
        """Append messages or update a chat's title/folder without replacing everything.

        Body:
            {
                "title": "new title",          // optional
                "folder": "new folder",        // optional; moves the chat
                "messages": [                  // optional; appended to existing
                    {"role": "user", "content": "..."},
                    ...
                ]
            }
        """
        body = await _chat_body(request)

        store: ChatStore = request.app.state.chat_store
        chat = store.get(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        conflict = _check_expected_version(body, chat)
        if conflict is not None:
            return conflict

        if "title" in body:
            chat.title = str(body["title"])
        if "thinking_enabled" in body:
            chat.thinking_enabled = body["thinking_enabled"]
        if "model" in body and body["model"] is not None:
            chat.model = str(body["model"])
        if "folder" in body and body["folder"] is not None:
            chat.folder = str(body["folder"])
        if "messages" in body:
            chat.messages.extend(_chat_messages(body))
        _persist_chat(store, chat)
        return chat.to_dict()

    @app.delete("/v1/chats/{chat_id}")
    async def delete_chat(chat_id: str, request: Request) -> dict[str, Any]:
        """Delete a chat permanently."""
        store: ChatStore = request.app.state.chat_store
        if not store.delete(chat_id):
            raise HTTPException(status_code=404, detail="Chat not found")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Admin (used by the web UI / TUI)
    # ------------------------------------------------------------------

    @app.get("/admin/report-link")
    async def admin_report_link(
        request: Request,
        kind: str = "issue",
        model: str | None = None,
        _auth: None = Depends(_require_admin),
    ) -> dict:
        """Return a prefilled GitHub report link for the web UI's Report button.

        Built locally from config and the newest log; nothing is sent to
        GitHub. The browser opens the link and the user submits it themselves.
        """
        from arc_llama.bline_support import BLINE_ISSUE_URL
        from arc_llama.issue_report import build_report_link, collect_context

        if kind not in {"issue", "discussion"}:
            raise HTTPException(status_code=400, detail="kind must be issue or discussion")
        c: Config = request.app.state.cfg
        router = getattr(request.app.state, "router", None)
        log_dir = getattr(router, "log_dir", None)
        servers = getattr(router, "_servers", None) or {}
        live_bline_builds: dict[str, str] = {}
        live_secrets: list[str] = []
        if isinstance(servers, dict):
            for name, srv in servers.items():
                build = getattr(srv, "engine_build", None)
                if isinstance(build, str) and build.strip():
                    live_bline_builds[str(name)] = build.strip()
                plan = getattr(srv, "plan", None)
                token = getattr(plan, "auth_token", None) if plan is not None else None
                if isinstance(token, str) and len(token) >= 4:
                    live_secrets.append(token)
        context = await asyncio.to_thread(
            collect_context,
            c,
            log_dir=log_dir,
            model=model,
            live_bline_builds=live_bline_builds,
            extra_secrets=live_secrets,
        )
        link = build_report_link(context, kind=kind)
        return {
            "url": link.url,
            "kind": link.kind,
            "log_lines_included": link.log_lines_included,
            "trimmed": link.trimmed,
            "bline_routing": list(context.routing_lines),
            "bline_issue_url": BLINE_ISSUE_URL if context.routing_lines else None,
            "preview": {
                "environment": context.environment_text(),
                "gpu": context.gpu_text(),
                "log": context.log_text(link.log_lines_included),
            },
        }

    @app.get("/admin/status")
    async def admin_status(request: Request, _auth: None = Depends(_require_admin)) -> dict:
        rt: Router = request.app.state.router
        c: Config = request.app.state.cfg
        # Reuse one VRAM-estimate cache across this snapshot (and across calls:
        # it lives on app.state) so repeated status polls never re-scan GGUFs.
        vram_cache: dict[str, tuple[float, int | None]] | None = getattr(
            request.app.state, "vram_estimate_cache", None
        )
        if vram_cache is None:
            vram_cache = {}
            request.app.state.vram_estimate_cache = vram_cache
        from arc_llama.model_compatibility import model_runtime_identity
        from arc_llama.model_library import file_readiness

        identities: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[str, str] | None] = {}
        file_cache = _get_model_file_cache(request.app)
        models = []
        for m in rt.all_models():
            runtime_key = (c.model_llama_server(m), tuple(sorted(m.env.items())))
            if runtime_key not in identities:
                identities[runtime_key] = await asyncio.to_thread(model_runtime_identity, c, m)
            identity = identities[runtime_key]
            srv = rt._servers.get(m.name)
            r = m.recipe or {}
            running = bool(srv and srv.is_running)
            loaded = bool(srv and srv.is_running and srv.ready)
            file_info = file_cache.get_cached(m.path, include_size=True)
            if file_info is None:
                file_info = await asyncio.to_thread(file_cache.get, m.path, include_size=True)
            model_file_mb = (
                (file_info.size_bytes + 1_048_575) // 1_048_576
                if file_info.exists and file_info.size_bytes is not None
                else None
            )
            fit_info = await asyncio.to_thread(
                model_vram_fit_info, m, c.find_gpu(m.gpu_pci_slot), vram_cache, c
            )
            if fit_info and not c.server.single_resident:
                fit_info["headroom_mb"] = None
                fit_info["fit"] = None
                fit_info["detail"] = (
                    "Per-model estimate; available memory depends on co-resident models."
                )
            files = await asyncio.to_thread(file_readiness, m)
            reload_errors, last_good_settings, reloading_models, _gens = _reload_state(request.app)
            if loaded and m.name not in reloading_models:
                reload_errors.pop(m.name, None)
                last_good_settings.pop(m.name, None)
            reload_err = reload_errors.get(m.name)
            models.append(
                {
                    "name": m.name,
                    "display_name": m.display_name,
                    "path": m.path,
                    "llama_server": m.llama_server,
                    "effective_llama_server": runtime_key[0],
                    "env": dict(m.env),
                    "runtime_compatibility_identity": identity[1][:12] if identity else None,
                    "model_file_mb": model_file_mb,
                    "file_readiness": files,
                    "gpu_pci_slot": m.gpu_pci_slot,
                    "port": m.port,
                    "loaded": loaded,
                    "state": (
                        "draining"
                        if m.name in getattr(rt, "_stopping", set())
                        else "ready"
                        if loaded
                        else "loading"
                        if running
                        else "idle"
                    ),
                    "pid": getattr(getattr(srv, "process", None), "pid", None) if running else None,
                    "ctx": r.get("ctx"),
                    "cache_type_k": r.get("cache_type_k"),
                    "cache_type_v": r.get("cache_type_v"),
                    "parallel": r.get("parallel"),
                    "reasoning_budget": r.get("reasoning_budget"),
                    "flash_attn": r.get("flash_attn"),
                    "ubatch_size": r.get("ubatch_size"),
                    "batch_size": r.get("batch_size"),
                    "kv_class": m.kv_class,
                    "idle_unload_minutes": m.idle_unload_minutes,
                    "aliases": list(m.aliases),
                    "capabilities": model_capabilities(
                        m,
                        runtime_caps=_bline_runtime_caps(rt, m) if m.engine == "bline" else None,
                    ),
                    "thinking_mode": _effective_thinking_mode(
                        request.app,
                        m,
                        pre_stat=file_info.stat_key,
                        file_exists=file_info.exists,
                    ),
                    "mmproj": r.get("mmproj"),
                    "tensor_split": r.get("tensor_split"),
                    "tune_state": m.tune_state,
                    "tuned_at": m.tuned_at,
                    "tune_error": m.tune_error,
                    "watchdog_error": (
                        rt.watchdog.error(m.name) if hasattr(rt, "watchdog") else None
                    ),
                    "startup_device_warning": (
                        getattr(srv, "startup_device_warning", None) if loaded else None
                    ),
                    "tune_fingerprint": m.tune_fingerprint,
                    "vram_estimate": fit_info,
                    "correctness_check": rt.correctness.warning(m.name) if hasattr(rt, "correctness") else None,
                    "engine": m.engine,
                    "engine_build": getattr(srv, "engine_build", None) if loaded else None,
                    "vision_supported": _effective_vision_supported(request.app, m),
                    "bline_preset": m.bline_preset or None,
                    "bline_vision_preset": bline_runtime.bline_vision_preset_info(m),
                    "engine_capabilities": engine_capabilities(m).to_dict(),
                    "reloading": m.name in reloading_models,
                    "reload_error": reload_err,
                    "can_revert_settings": bool(reload_err and m.name in last_good_settings),
                }
            )
        gpus = [
            {
                "pci_slot": g.pci_slot,
                "sycl_index": g.sycl_index,
                "arch": g.arch,
                "vram_mb": g.vram_mb,
                "name": g.name,
                "enabled": g.enabled,
                "backend": g.backend,
            }
            for g in c.gpus
        ]
        mgr: UpstreamManager = request.app.state.upstream_mgr
        from arc_llama.model_compatibility import runtime_identity

        compatibility_identity = await asyncio.to_thread(runtime_identity, c.paths.llama_server)
        return {
            "runtime_compatibility_identity": compatibility_identity[1][:12]
            if compatibility_identity
            else None,
            "server": {
                "host": c.server.host,
                "port": c.server.port,
                "single_resident": c.server.single_resident,
                "auto_tune": c.tune.auto,
                "switch_drain_seconds": c.server.switch_drain_seconds,
                "switch_interrupt_policy": c.server.switch_interrupt_policy,
            },
            "gpus": gpus,
            "models": models,
            "upstreams": mgr.upstreams_status(),
        }

    @app.get("/admin/network")
    async def admin_network(request: Request, _auth: None = Depends(_require_admin)) -> dict:
        from arc_llama.network_info import local_addresses, network_payload

        server = request.app.state.cfg.server
        result = network_payload(server, [])
        if not result["enabled"]:
            return result
        result = network_payload(server, await asyncio.to_thread(local_addresses))
        store: ApiKeyStore | None = request.app.state.api_keys
        # With keys on, the QR carries one so a scan signs the phone in.
        if result["addresses"] and store and not store.damaged:
            result["login_key"] = store.qr_key()
        return result

    register_work_routes(app, require_admin=_require_admin, read_json_body=_read_json_body)
    from arc_llama.api.onboarding import register_onboarding_routes
    register_onboarding_routes(app, require_admin=_require_admin,
                               read_json_body=_read_json_body,
                               config_path=config_path or default_config_path())
    register_context_budget_route(app)
    register_attachment_routes(app, require_admin=_require_admin)
    register_integration_route(app, require_admin=_require_admin)
    register_update_routes(app, require_admin=_require_admin)
    register_runtime_routes(app, require_admin=_require_admin, read_json_body=_read_json_body,
                            config_path=config_path or default_config_path())

    @app.get("/admin/plugins")
    async def admin_plugins(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Catalog installed plugins for the dashboard's Plugins panel.

        Read-only and reflective: it reports what was discovered at app
        creation, a stable per-plugin status key, and whatever metadata each
        plugin chooses to publish through its optional ``info()`` hook.
        Plugins written against the original contract simply appear with
        name and status only. Discovery records for plugins that failed to
        import or were disabled appear alongside with their error, without
        any plugin code running here.
        """
        statuses: dict[str, str] = getattr(request.app.state, "plugin_status", {})
        discovery: PluginDiscovery | None = getattr(request.app.state, "plugin_discovery", None)
        extra = discovery.catalog() if discovery is not None else []
        return {
            "api_version": PLUGIN_API_VERSION,
            "plugins": build_catalog(app_plugins, statuses, extra=extra),
        }

    @app.get("/admin/mcp")
    async def admin_mcp(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Status of configured MCP tool servers without exposing secrets."""
        manager = getattr(request.app.state, "mcp_manager", None)
        return {"servers": manager.status() if manager is not None else []}

    @app.post("/admin/mcp/{name}/retry")
    async def admin_mcp_retry(
        name: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Restart one configured MCP server in a fresh background task."""
        manager = getattr(request.app.state, "mcp_manager", None)
        if manager is None:
            raise HTTPException(status_code=404, detail=f"MCP server {name!r} not found.")
        try:
            server = await manager.retry(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"MCP server {name!r} not found.") from None
        return {"server": server, "servers": manager.status()}

    def _ui_layout_path() -> Path:
        base = state_dir or Path(".arc_llama_state")
        base.mkdir(parents=True, exist_ok=True)
        return base / "ui-layout.json"

    def _ui_actions() -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        for plugin in build_catalog(app_plugins, getattr(app.state, "plugin_status", {})):
            for action in plugin.get("ui", {}).get("actions", []):
                item = dict(action)
                item["plugin"] = plugin["name"]
                actions.append(item)
        return actions

    @app.get("/admin/ui/layout")
    async def get_ui_layout(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        actions = _ui_actions()
        ids = {a["id"] for a in actions}
        path = _ui_layout_path()
        try:
            saved = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, json.JSONDecodeError):
            saved = {}
        layout = saved.get("layout", {}) if isinstance(saved, dict) else {}
        result: dict[str, Any] = {"layout": {}, "actions": actions}
        for placement in ("toolbar", "plugins", "chat"):
            raw = layout.get(placement, []) if isinstance(layout, dict) else []
            result["layout"][placement] = [x for x in raw if x in ids]
        used = set(result["layout"]["toolbar"] + result["layout"]["plugins"])
        for action in actions:
            if action["id"] not in used:
                result["layout"][action.get("placement", "plugins")].append(action["id"])
        result["hidden"] = [
            x for x in (saved.get("hidden", []) if isinstance(saved, dict) else []) if x in ids
        ]
        return result

    @app.put("/admin/ui/layout")
    async def put_ui_layout(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        body = await _read_json_body(request)
        actions = _ui_actions()
        ids = {a["id"] for a in actions}
        layout = body.get("layout", {})
        hidden = body.get("hidden", [])
        if not isinstance(layout, dict) or not isinstance(hidden, list):
            raise HTTPException(status_code=400, detail="Invalid UI layout")
        values = [x for p in ("toolbar", "plugins", "chat") for x in layout.get(p, [])]
        if any(not isinstance(x, str) or x not in ids for x in values + hidden) or len(
            values
        ) != len(set(values)):
            raise HTTPException(status_code=400, detail="Unknown or duplicate UI action")
        payload = {
            "layout": {p: list(layout.get(p, [])) for p in ("toolbar", "plugins", "chat")},
            "hidden": hidden,
        }
        path = _ui_layout_path()
        path.write_text(json.dumps(payload, indent=2) + "\n")
        return await get_ui_layout(request)

    @app.post("/admin/load/{name}")
    async def admin_load(name: str, request: Request, _auth: None = Depends(_require_admin)) -> Any:
        rt: Router = request.app.state.router
        mgr: UpstreamManager = request.app.state.upstream_mgr
        if _find_local_exact(rt, name) is None and mgr.find_model(name) is not None:
            raise HTTPException(
                status_code=400, detail=f"Upstream model cannot be loaded locally: {name!r}"
            )
        gens_before = dict(_reload_state(request.app)[3])
        try:
            model, srv = await rt.ensure_active(name)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}") from None
        except StartupFailureError as e:
            # Details come along: the UI renders them behind an expandable
            # diagnostics region, and the payload is redacted + bounded by
            # the failure object itself.
            return JSONResponse(status_code=e.http_status, content=e.to_dict(include_details=True))
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        # ensure_active only returns once wait_ready has passed, so ready is
        # the accurate claim here; is_running would also report a server that
        # crashed between readiness and this line.
        loaded_ok = bool(srv.is_running and srv.ready)
        if loaded_ok:
            reload_errors, last_good_settings, reloading_models, gens = _reload_state(request.app)
            if gens.get(model.name, 0) == gens_before.get(model.name, 0):
                reload_errors.pop(model.name, None)
                last_good_settings.pop(model.name, None)
                reloading_models.discard(model.name)
        return {"name": model.name, "loaded": loaded_ok}

    @app.post("/admin/idle-hold/{name}")
    async def admin_idle_hold(
        name: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict:
        if request.app.state.cfg.find_model(name) is None:
            raise HTTPException(status_code=404, detail="Unknown model")
        body = await _read_json_body(request)
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Body must be an object")
        holds = request.app.state.idle_holds
        identity = body.get("id")
        if identity is not None and (not isinstance(identity, str) or identity not in holds):
            raise HTTPException(status_code=404, detail="Idle hold expired or unknown")
        if identity is not None and holds[identity][0] != name:
            raise HTTPException(status_code=400, detail="Idle hold belongs to another model")
        identity = identity or secrets.token_hex(16)
        if body.get("release"):
            holds.pop(identity, None)
        else:
            holds[identity] = (name, time.monotonic() + 120)
        request.app.state.router.last_activity = time.time()
        return {"id": identity}

    @app.post("/admin/stop/{name}")
    async def admin_stop(
        name: str, request: Request, force: bool = False, _auth: None = Depends(_require_admin)
    ) -> Any:
        rt: Router = request.app.state.router
        mgr: UpstreamManager = request.app.state.upstream_mgr
        if not any(m.name == name for m in _router_models(rt)) and mgr.find_model(name) is not None:
            raise HTTPException(
                status_code=400, detail=f"Upstream model cannot be stopped locally: {name!r}"
            )
        if name not in {m.name for m in _router_models(rt)}:
            raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
        try:
            was_running = await rt.stop_one(name, force=force)
        except StartupFailureError as exc:
            return JSONResponse(
                status_code=exc.http_status, content=exc.to_dict(include_details=True)
            )
        return {"name": name, "was_running": was_running, "loaded": False}

    @app.post("/admin/stop-leftover/{pid}")
    async def admin_stop_leftover(
        pid: int, request: Request, _auth: None = Depends(_require_admin)
    ) -> Any:
        from arc_llama.gpu_ownership import (
            container_engine_pids,
            is_engine_pid,
            stop_leftover_engine,
        )

        if pid <= 0:
            raise HTTPException(status_code=400, detail="PID must be a positive integer.")
        rt: Router = request.app.state.router
        managed = {
            proc.pid
            for srv in rt._servers.values()
            if (proc := getattr(srv, "process", None)) is not None
            and getattr(proc, "pid", None) is not None
            and getattr(srv, "is_running", False)
        }
        running = set(rt.running_models())
        bline_ports = {
            m.port for m in rt.cfg.models if m.engine == "bline" and m.name in running
        }
        if bline_ports:
            managed |= await asyncio.to_thread(container_engine_pids, bline_ports)
        if pid in managed:
            raise HTTPException(
                status_code=400,
                detail=f"PID {pid} is managed by Arc Llama; use /admin/stop/{{name}} instead.",
            )
        if not await asyncio.to_thread(is_engine_pid, pid):
            raise HTTPException(
                status_code=404,
                detail=f"PID {pid} is not a running llama-server or B-Line process.",
            )
        stopped = await asyncio.to_thread(stop_leftover_engine, pid)
        return {"pid": pid, "stopped": stopped}

    @app.post("/admin/stop-all")
    async def admin_stop_all(
        request: Request, force: bool = False, _auth: None = Depends(_require_admin)
    ) -> Any:
        rt: Router = request.app.state.router
        try:
            stopped = await rt.stop_all(force=force)
        except StartupFailureError as exc:
            return JSONResponse(
                status_code=exc.http_status, content=exc.to_dict(include_details=True)
            )
        return {"stopped": stopped}

    @app.get("/admin/tune/status")
    async def admin_tune_status(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Return the current auto-tuner state and per-model tune status."""
        rt: Router = request.app.state.router
        c: Config = request.app.state.cfg
        tuner = getattr(request.app.state, "tuner", None)
        return {
            "auto_tune": c.tune.auto,
            "idle_seconds": c.tune.idle_seconds,
            "sweep_running": bool(tuner and tuner.is_sweep_running),
            "sweep_model": getattr(tuner, "running_model", None),
            "sweep_stage": getattr(tuner, "running_stage", None),
            "models": [
                {
                    "name": m.name,
                    "engine": m.engine,
                    "supports_tuning": engine_capabilities(m).supports_tuning,
                    "no_tuning_reason": engine_capabilities(m).no_tuning_reason,
                    "tune_state": m.tune_state,
                    "tuned_at": m.tuned_at,
                    "tune_error": m.tune_error,
                    "tune_fingerprint": m.tune_fingerprint,
                }
                for m in rt.all_models()
            ],
        }

    @app.post("/admin/tune/{name}")
    async def admin_tune_queue(
        name: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, Any]:
        """Queue a model for immediate tuning when the next idle window arrives."""
        c: Config = request.app.state.cfg
        m = c.find_model(name)
        if m is None:
            raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
        tuner = getattr(request.app.state, "tuner", None)
        engine_caps = engine_capabilities(m)
        if not engine_caps.supports_tuning:
            raise HTTPException(status_code=400, detail=engine_caps.no_tuning_reason)
        if tuner is None:
            raise HTTPException(status_code=503, detail="Auto-tuner is not running")
        ok = tuner.queue_now(name)
        return {"queued": ok, "name": name}

    @app.delete("/admin/tune")
    async def admin_tune_abort(
        request: Request, _auth: None = Depends(_require_admin)
    ) -> dict[str, bool]:
        """Abort the currently running sweep."""
        tuner = getattr(request.app.state, "tuner", None)
        if tuner is None:
            return {"aborted": False}
        aborted = tuner.abort_sweep()
        return {"aborted": aborted}

    @app.post("/admin/parse-pdf")
    async def admin_parse_pdf(
        request: Request,
        _auth: None = Depends(_require_admin),
    ) -> dict:
        """Extract text from an uploaded PDF using pypdf.

        Returns the original filename and the concatenated text of all pages.
        The endpoint is lazy about importing pypdf so the rest of the server
        starts fine even when the optional dependency is missing.
        """
        from arc_llama.pdf import extract_pdf_text, load_pdf_reader

        load_pdf_reader()

        async with uploaded_file(request) as file:
            if not file.filename or not file.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported")
            content = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="PDF must be under 50 MB")
            text = await asyncio.to_thread(extract_pdf_text, content)
            return {"filename": file.filename, "text": text}

    def _schedule_reload_task(app: FastAPI, rt: Router, name: str, gen: int) -> None:
        tasks = getattr(app.state, "reload_tasks", None)
        if tasks is None:
            tasks = app.state.reload_tasks = set()
        task = asyncio.create_task(_reload_after_edit(app, rt, name, gen))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _reload_after_edit(app: FastAPI, rt: Router, name: str, gen: int) -> None:
        errors, last_good, reloading, gens = _reload_state(app)
        try:
            await rt.ensure_active(name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("edit %s: reload with the new settings failed", name)
            if gens.get(name) == gen:
                errors[name] = _extract_reload_error(exc)
        else:
            if gens.get(name) == gen:
                errors.pop(name, None)
                last_good.pop(name, None)
        finally:
            if gens.get(name) == gen:
                reloading.discard(name)

    async def _replace_model_settings(
        app: FastAPI,
        name: str,
        settings: dict[str, Any] | None,
        *,
        reload_model: bool = True,
        clear_tune: bool = False,
        from_last_good: bool = False,
        clear_last_good: bool = False,
    ) -> dict[str, Any]:
        """Replace a model's full launch settings atomically and optionally reload it."""
        c: Config = app.state.cfg
        rt: Router = app.state.router
        errors, last_good, reloading_models, gens = _reload_state(app)
        async with _get_config_lock(app):
            model = c.find_model(name)
            if model is None:
                raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
            if from_last_good:
                saved_good = last_good.get(name)
                if saved_good is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"No previous running settings are saved for model {name!r}",
                    )
                settings = copy.deepcopy(saved_good)
            if settings is None:
                raise HTTPException(status_code=400, detail="Missing replacement settings")
            previous = _snapshot_model_settings(model)
            previous_tune = (
                model.tune_state,
                model.tuned_at,
                model.tune_fingerprint,
                model.tune_error,
            )
            saved_settings = c.model_saved_settings.get(name)
            prev_error = errors.get(name)
            prev_last_good = last_good.get(name)
            model.recipe = copy.deepcopy(settings["recipe"])
            model.kv_class = settings["kv_class"]
            model.llama_server = settings["llama_server"]
            model.env = dict(settings["env"])
            model.idle_unload_minutes = settings["idle_unload_minutes"]
            model.bline_preset = settings["bline_preset"]
            if clear_tune:
                model.tune_state = "untuned"
                model.tuned_at = None
                model.tune_fingerprint = ""
                model.tune_error = ""
            try:
                c.model_saved_settings.pop(name, None)
                c.save(config_path or default_config_path())
            except OSError as e:
                model.recipe = previous["recipe"]
                model.kv_class = previous["kv_class"]
                model.llama_server = previous["llama_server"]
                model.env = previous["env"]
                model.idle_unload_minutes = previous["idle_unload_minutes"]
                model.bline_preset = previous["bline_preset"]
                if clear_tune:
                    (
                        model.tune_state,
                        model.tuned_at,
                        model.tune_fingerprint,
                        model.tune_error,
                    ) = previous_tune
                if saved_settings is not None:
                    c.model_saved_settings[name] = saved_settings
                log.warning("replace settings %s: persist failed: %s", name, e)
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not persist config; settings rolled back: {e}",
                ) from e
            errors.pop(name, None)
            if clear_last_good:
                last_good.pop(name, None)
            gen = gens.get(name, 0) + 1
            gens[name] = gen
            if reload_model:
                reloading_models.add(name)
            else:
                reloading_models.discard(name)
            bline_preset_changed = model.bline_preset != previous["bline_preset"]
            resp = {
                "name": name,
                "recipe": copy.deepcopy(model.recipe),
                "kv_class": model.kv_class,
                "llama_server": model.llama_server,
                "env": dict(model.env),
                "idle_unload_minutes": model.idle_unload_minutes,
                "bline_preset": model.bline_preset or None,
            }
        if bline_preset_changed:
            await _invalidate_bline_caps(rt, name)
        try:
            rebuilt, was_running = await rt.rebuild_model(name)
        except Exception:
            if gens.get(name) == gen:
                reloading_models.discard(name)
                if prev_error is not None:
                    errors[name] = prev_error
                if clear_last_good and prev_last_good is not None:
                    last_good[name] = prev_last_good
            raise
        is_current_gen = gens.get(name) == gen
        will_reload = bool(reload_model and rebuilt and is_current_gen)
        if will_reload:
            reloading_models.add(name)
            _schedule_reload_task(app, rt, name, gen)
        elif is_current_gen:
            reloading_models.discard(name)
        return {
            **resp,
            "rebuilt": rebuilt,
            "stopped_running_instance": was_running,
            "reloading": will_reload,
        }

    @app.post("/admin/models/{name}/edit")
    async def admin_edit_model(
        name: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict:
        """Update a model's recipe in-place.

        Body is a partial recipe dict — only provided fields change. Recognised
        fields: `ctx`, `cache_type_k`, `cache_type_v`, `parallel`, `reasoning_budget`, `kv_class`,
        `spec_type`, `spec_draft_name`, `spec_draft_n_max`, `spec_draft_p_min`,
        `spec_draft_model`, `spec_draft_ngl`, `ubatch_size`,
        `batch_size`, `flash_attn` (null clears), `llama_server` (empty inherits
        the global executable), `env` (model-only string variables; empty clears),
        `n_cpu_moe` (null or 0 clears), `override_tensor` (list of regex
        patterns, null clears). When `override_tensor` is set, `n_cpu_moe` is
        cleared and vice versa: the two flags are alternative means to the
        same end and applying both would double-count the offload.
        If the model is currently loaded, the server is stopped first. With
        `"reload": true` (the settings panel's Apply) a model that was loaded
        is started again in the background with the new recipe; otherwise it
        comes back on the next request or /admin/load. With
        `"force_reload": true`, a rebuild runs even when the launch signature
        is unchanged (used for noise-confirming re-measurements).
        """
        from arc_llama.config import validate_model_runtime
        from arc_llama.gguf_meta import validate_override_patterns, weight_tensor_table
        from arc_llama.recipes import FLASH_ATTN_VALUES, KVCacheType

        c: Config = request.app.state.cfg
        rt: Router = request.app.state.router
        mgr: UpstreamManager = request.app.state.upstream_mgr
        if not any(m.name == name for m in _router_models(rt)) and mgr.find_model(name) is not None:
            raise HTTPException(
                status_code=400, detail=f"Upstream model cannot be edited locally: {name!r}"
            )
        try:
            body = await request.json()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}") from e
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Body must be a JSON object")
        is_preview = body.get("preview") is True
        async with AsyncExitStack() as edit_lock_stack:
            if not is_preview:
                await edit_lock_stack.enter_async_context(_get_config_lock(request.app))
            model = next((m for m in c.models if m.name == name), None)
            if model is None:
                raise HTTPException(status_code=404, detail=f"Unknown model: {name!r}")
            valid_kv = {kv.value for kv in KVCacheType}
            valid_classes = {
                "default",
                "moe_a3b",
                "qwen3_dense",
                "qwen3_27b_dense",
                "qwen2_5",
                "gemma_swa",
                "phi4",
                "llama3",
                "deepseek_r1_distill",
            }
            recipe = dict(model.recipe or {})
            changed: list[str] = []
            idle_minutes = body.get("idle_unload_minutes", model.idle_unload_minutes)
            if isinstance(idle_minutes, bool) or not isinstance(idle_minutes, int) or not 0 <= idle_minutes <= 10080:
                raise HTTPException(status_code=400, detail="idle_unload_minutes must be 0..10080")
            if "idle_unload_minutes" in body:
                changed.append("idle_unload_minutes")
            runtime_binary = body.get("llama_server", model.llama_server)
            runtime_env = body.get("env", model.env)
            try:
                validate_model_runtime(runtime_binary, runtime_env)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if "llama_server" in body:
                changed.append("llama_server")
            if "env" in body:
                changed.append("env")
            next_bline_preset = model.bline_preset
            if "bline_preset" in body:
                if model.engine != "bline":
                    raise HTTPException(
                        status_code=400,
                        detail="bline_preset can only be changed on B-Line models.",
                    )
                raw_preset = body["bline_preset"]
                allowed_presets = bline_runtime.allowed_bline_presets(model)
                if not allowed_presets:
                    raise HTTPException(
                        status_code=400,
                        detail="No switchable presets are available for this B-Line model.",
                    )
                if not isinstance(raw_preset, str) or raw_preset not in allowed_presets:
                    raise HTTPException(
                        status_code=400,
                        detail=f"bline_preset must be one of {list(allowed_presets)}",
                    )
                next_bline_preset = raw_preset
                changed.append("bline_preset")
            if "ctx" in body:
                try:
                    ctx = int(body["ctx"])
                except (TypeError, ValueError, OverflowError):
                    raise HTTPException(status_code=400, detail="ctx must be an integer") from None
                if not (256 <= ctx <= 1_048_576):
                    raise HTTPException(status_code=400, detail="ctx must be 256..1048576")
                recipe["ctx"] = ctx
                changed.append("ctx")
            for fld in ("cache_type_k", "cache_type_v"):
                if fld in body:
                    v = str(body[fld])
                    if v not in valid_kv:
                        raise HTTPException(
                            status_code=400,
                            detail=f"{fld} must be one of {sorted(valid_kv)}",
                        )
                    recipe[fld] = v
                    changed.append(fld)
            if "parallel" in body:
                try:
                    par = int(body["parallel"])
                except (TypeError, ValueError, OverflowError):
                    raise HTTPException(status_code=400, detail="parallel must be an integer") from None
                if not (1 <= par <= 32):
                    raise HTTPException(status_code=400, detail="parallel must be 1..32")
                recipe["parallel"] = par
                changed.append("parallel")
            if "reasoning_budget" in body:
                budget = body["reasoning_budget"]
                if budget is None or budget == "":
                    recipe.pop("reasoning_budget", None)
                elif type(budget) is int and -1 <= budget <= 131072:
                    recipe["reasoning_budget"] = budget
                else:
                    raise HTTPException(status_code=400, detail="reasoning_budget must be an integer from -1 to 131072, or null")
                changed.append("reasoning_budget")
            kv_class = model.kv_class
            if "kv_class" in body:
                v = str(body["kv_class"])
                if v not in valid_classes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"kv_class must be one of {sorted(valid_classes)}",
                    )
                kv_class = v  # applied with the recipe below, so a later 400 leaves the model untouched
                changed.append("kv_class")
            if "spec_type" in body:
                v = body["spec_type"]
                if v is None or v == "":
                    recipe.pop("spec_type", None)
                elif (
                    isinstance(v, str) and len(v) <= 64 and all(ch.isalnum() or ch in "-_," for ch in v)
                ):
                    # llama.cpp adds speculation strategies faster than arc-llama
                    # releases. Keep this future-compatible while rejecting values
                    # that cannot be one argv atom; commas list several (draft-mtp,ngram-mod).
                    recipe["spec_type"] = v
                else:
                    raise HTTPException(
                        status_code=400,
                        detail="spec_type must be a short strategy name or null",
                    )
                changed.append("spec_type")
            if "spec_draft_name" in body:
                v = body["spec_draft_name"]
                if v is None or v == "":
                    recipe.pop("spec_draft_name", None)
                else:
                    draft_name = str(v)
                    if draft_name == name or c.find_model(draft_name) is None:
                        raise HTTPException(
                            status_code=400,
                            detail="spec_draft_name must name another registered model",
                        )
                    recipe["spec_draft_name"] = draft_name
                changed.append("spec_draft_name")
            if "spec_draft_n_max" in body:
                v = body["spec_draft_n_max"]
                if v is None:
                    recipe.pop("spec_draft_n_max", None)
                else:
                    try:
                        draft_n = int(v)
                    except (TypeError, ValueError, OverflowError):
                        raise HTTPException(
                            status_code=400, detail="spec_draft_n_max must be an integer or null"
                        ) from None
                    if not (1 <= draft_n <= 16):
                        raise HTTPException(status_code=400, detail="spec_draft_n_max must be 1..16")
                    recipe["spec_draft_n_max"] = draft_n
                changed.append("spec_draft_n_max")
            if "spec_draft_p_min" in body:
                from arc_llama.speculation import confidence_value

                v = body["spec_draft_p_min"]
                if v is None:
                    recipe.pop("spec_draft_p_min", None)
                else:
                    try:
                        recipe["spec_draft_p_min"] = confidence_value(v)
                    except ValueError as e:
                        raise HTTPException(status_code=400, detail=str(e)) from e
                changed.append("spec_draft_p_min")
            if "spec_draft_model" in body:
                v = body["spec_draft_model"]
                if v is None:
                    recipe.pop("spec_draft_model", None)
                elif isinstance(v, str) and Path(v).suffix.lower() == ".gguf" and Path(v).is_file():
                    recipe["spec_draft_model"] = v
                else:
                    raise HTTPException(
                        status_code=400,
                        detail="spec_draft_model must be an existing .gguf path or null",
                    )
                changed.append("spec_draft_model")
            if "spec_draft_ngl" in body:
                v = body["spec_draft_ngl"]
                if v is None:
                    recipe.pop("spec_draft_ngl", None)
                elif isinstance(v, int) and not isinstance(v, bool) and -1 <= v <= 999:
                    recipe["spec_draft_ngl"] = v
                else:
                    raise HTTPException(
                        status_code=400, detail="spec_draft_ngl must be -1..999 or null"
                    )
                changed.append("spec_draft_ngl")
            if "speculation_result" in body:
                v = body["speculation_result"]
                if v is None or v == "":
                    recipe.pop("speculation_result", None)
                elif isinstance(v, str):
                    recipe["speculation_result"] = v[:512]
                else:
                    raise HTTPException(
                        status_code=400, detail="speculation_result must be a string or null"
                    )
                changed.append("speculation_result")
            if "ubatch_size" in body:
                try:
                    ub = int(body["ubatch_size"])
                except (TypeError, ValueError, OverflowError):
                    raise HTTPException(
                        status_code=400, detail="ubatch_size must be an integer"
                    ) from None
                if not (1 <= ub <= 4096):
                    raise HTTPException(status_code=400, detail="ubatch_size must be 1..4096")
                recipe["ubatch_size"] = ub
                changed.append("ubatch_size")
            if "batch_size" in body:
                try:
                    b = int(body["batch_size"])
                except (TypeError, ValueError, OverflowError):
                    raise HTTPException(
                        status_code=400, detail="batch_size must be an integer"
                    ) from None
                if not (1 <= b <= 8192):
                    raise HTTPException(status_code=400, detail="batch_size must be 1..8192")
                recipe["batch_size"] = b
                changed.append("batch_size")
            if "flash_attn" in body:
                v = body["flash_attn"]
                if v is None:
                    recipe.pop("flash_attn", None)
                elif str(v) in FLASH_ATTN_VALUES:
                    recipe["flash_attn"] = str(v)
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"flash_attn must be one of {list(FLASH_ATTN_VALUES)} or null",
                    )
                changed.append("flash_attn")
            if "n_cpu_moe" in body:
                v = body["n_cpu_moe"]
                if v is None:
                    recipe.pop("n_cpu_moe", None)
                else:
                    try:
                        n = int(v)
                    except (TypeError, ValueError, OverflowError):
                        raise HTTPException(
                            status_code=400, detail="n_cpu_moe must be an integer or null"
                        ) from None
                    if not (0 <= n <= 1024):
                        raise HTTPException(
                            status_code=400, detail="n_cpu_moe must be 0..1024 (layers)"
                        )
                    if n == 0:
                        recipe.pop("n_cpu_moe", None)
                    else:
                        recipe["n_cpu_moe"] = n
                        recipe.pop("override_tensor", None)
                changed.append("n_cpu_moe")
            if "override_tensor" in body:
                v = body["override_tensor"]
                if v is None:
                    recipe.pop("override_tensor", None)
                else:
                    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                        raise HTTPException(
                            status_code=400,
                            detail="override_tensor must be a list of strings or null",
                        )
                    table = weight_tensor_table(model.path)
                    ok, err = validate_override_patterns(table, v)
                    if not ok:
                        raise HTTPException(status_code=400, detail=err)
                    recipe["override_tensor"] = list(v)
                    recipe.pop("n_cpu_moe", None)
                changed.append("override_tensor")
            if "mmproj" in body:
                v = body["mmproj"]
                if v is None or v == "":
                    recipe.pop("mmproj", None)
                    recipe.pop("mmproj_offload", None)
                else:
                    mmproj_path = Path(str(v)).expanduser()
                    if mmproj_path.suffix.lower() != ".gguf" or not mmproj_path.is_file():
                        raise HTTPException(
                            status_code=400, detail="mmproj must be the path of an existing .gguf file"
                        )
                    recipe["mmproj"] = str(mmproj_path)
                changed.append("mmproj")
            if body.get("embedding") is True and body.get("reranking") is True:
                raise HTTPException(
                    status_code=400,
                    detail="A model cannot be both an embedding model and a reranker.",
                )
            for flag in ("mmproj_offload", "embedding", "reranking"):
                if flag in body:
                    v = body[flag]
                    if not isinstance(v, bool):
                        raise HTTPException(status_code=400, detail=f"{flag} must be a boolean")
                    default = flag == "mmproj_offload"
                    if v == default:
                        recipe.pop(flag, None)
                    else:
                        recipe[flag] = v
                    changed.append(flag)
            if body.get("embedding") is True or body.get("reranking") is True:
                opposite = "reranking" if body.get("embedding") is True else "embedding"
                recipe.pop(opposite, None)
                for key in (
                    "reasoning_budget",
                    "spec_type",
                    "spec_draft_model",
                    "spec_draft_ngl",
                    "spec_draft_n_max",
                    "spec_draft_p_min",
                ):
                    recipe.pop(key, None)
                ctx_val = recipe.get("ctx")
                if isinstance(ctx_val, int) and not isinstance(ctx_val, bool) and ctx_val > 0:
                    if "ubatch_size" not in body:
                        recipe["ubatch_size"] = ctx_val
                    if "batch_size" not in body:
                        recipe["batch_size"] = ctx_val
            if "tensor_split" in body:
                v = body["tensor_split"]
                if v is None or v == []:
                    recipe.pop("tensor_split", None)
                    recipe.pop("split_mode", None)
                    recipe.pop("split_gpus", None)
                else:
                    if (
                        not isinstance(v, list)
                        or not 2 <= len(v) <= 8
                        or not all(
                            isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 1e9
                            for x in v
                        )
                        or not any(x > 0 for x in v)
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="tensor_split must be 2..8 finite non-negative numbers below 1e9, or null",
                        )
                    recipe["tensor_split"] = [float(x) for x in v]
                changed.append("tensor_split")
            if "split_gpus" in body:
                v = body["split_gpus"]
                if v is None or v == []:
                    recipe.pop("split_gpus", None)
                else:
                    known = {g.pci_slot for g in c.gpus}
                    if (
                        not isinstance(v, list)
                        or not all(isinstance(x, str) and x in known for x in v)
                        or len(set(v)) != len(v)
                        or model.gpu_pci_slot not in v
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail="split_gpus must list distinct configured GPU slots, "
                            "including the model's own GPU",
                        )
                    recipe["split_gpus"] = list(v)
                changed.append("split_gpus")
            if "split_mode" in body:
                from arc_llama.recipes import SPLIT_MODES

                v = body["split_mode"]
                if v is None:
                    recipe.pop("split_mode", None)
                elif v in SPLIT_MODES:
                    recipe["split_mode"] = v
                else:
                    raise HTTPException(
                        status_code=400, detail=f"split_mode must be one of {list(SPLIT_MODES)} or null"
                    )
                changed.append("split_mode")
            if not changed:
                raise HTTPException(status_code=400, detail="no recognised fields to edit")
            engine_caps = engine_capabilities(model)
            if not engine_caps.supports_llama_settings and set(changed) - set(
                engine_caps.editable_fields
            ):
                raise HTTPException(
                    status_code=400,
                    detail=engine_caps.settings_reason,
                )
            if is_preview:
                # Validate through the same edit path, then estimate a copy without saving or stopping.
                draft = copy.deepcopy(model)
                draft.recipe, draft.kv_class = recipe, kv_class
                cache = getattr(request.app.state, "vram_estimate_cache", None)
                if cache is None:
                    cache = request.app.state.vram_estimate_cache = {}
                fit = await asyncio.to_thread(model_vram_fit_info, draft, c.find_gpu(model.gpu_pci_slot), cache, c)
                if fit and not c.server.single_resident:
                    fit.update(headroom_mb=None, fit=None,
                               detail="Per-model estimate; available memory depends on co-resident models.")
                return {"name": name, "preview": True, "vram_estimate": fit}
            launch_sig = getattr(rt, "launch_signature", None)
            before_sig = launch_sig(name) if callable(launch_sig) else None
            before_snapshot = _snapshot_model_settings(model)
            reload_errors, last_good_settings, reloading_models, reload_gens = _reload_state(
                request.app
            )
            prev_reload_error = reload_errors.get(name)
            prev_last_good = last_good_settings.get(name)
            had_failed_reload = prev_reload_error is not None
            was_reloading_before = name in reloading_models
            srv_before = rt._servers.get(name)
            was_running_before = bool(srv_before and srv_before.is_running)
            previous_recipe, previous_kv_class = model.recipe, model.kv_class
            previous_runtime = model.llama_server, model.env
            previous_idle = model.idle_unload_minutes
            previous_bline_preset = model.bline_preset
            saved_settings = c.model_saved_settings.get(name)
            persist = body.get("persist", True) is not False
            want_reload = body.get("reload") is True
            force_reload = body.get("force_reload") is True
            if not persist and saved_settings is None:
                saved_entry = {
                    "recipe": previous_recipe,
                    "kv_class": previous_kv_class,
                    "llama_server": model.llama_server,
                    "env": model.env,
                }
                if model.engine == "bline" and previous_bline_preset:
                    saved_entry["bline_preset"] = previous_bline_preset
                c.model_saved_settings[name] = copy.deepcopy(saved_entry)
            model.recipe, model.kv_class = recipe, kv_class
            model.llama_server, model.env = runtime_binary, dict(runtime_env)
            model.idle_unload_minutes = idle_minutes
            model.bline_preset = next_bline_preset
            try:
                # Auto-tune trials send persist=false: only its final pick is saved.
                if persist:
                    c.model_saved_settings.pop(name, None)
                    c.save(config_path or default_config_path())
            except OSError as e:
                # Previously this was logged and the edit continued, so the caller
                # got a 200 listing the fields it "changed" while the config on
                # disk still held the old recipe. The running server was then
                # rebuilt to match the unsaved version, so memory and disk
                # disagreed until the next restart quietly reverted the edit. Undo
                # and fail loudly instead: a rejected edit is recoverable, an edit
                # that silently un-applies later is not.
                model.recipe, model.kv_class = previous_recipe, previous_kv_class
                model.llama_server, model.env = previous_runtime
                model.idle_unload_minutes = previous_idle
                model.bline_preset = previous_bline_preset
                if saved_settings is not None:
                    c.model_saved_settings[name] = saved_settings
                log.warning("edit %s: persist failed: %s", name, e)
                raise HTTPException(
                    status_code=500,
                    detail=f"Could not persist config; edit rolled back: {e}",
                ) from e
            after_sig = launch_sig(name) if callable(launch_sig) else None
            sig_unchanged = (
                before_sig is not None and after_sig is not None and before_sig == after_sig
            )
            will_rebuild = (
                force_reload
                or not sig_unchanged
                or (persist and had_failed_reload and want_reload)
            )
            gen: int | None = None
            if persist:
                reload_errors.pop(name, None)
                if not want_reload:
                    last_good_settings.pop(name, None)
            if will_rebuild:
                gen = reload_gens.get(name, 0) + 1
                reload_gens[name] = gen
                if persist and want_reload and (was_running_before or had_failed_reload or was_reloading_before):
                    reloading_models.add(name)
                else:
                    reloading_models.discard(name)
            elif persist and not want_reload:
                reloading_models.discard(name)
            bline_preset_changed = next_bline_preset != previous_bline_preset
            resp_recipe = copy.deepcopy(recipe)
            resp_runtime = model.llama_server
            resp_env = dict(model.env)
            resp_kv_class = model.kv_class
            resp_bline_preset = model.bline_preset
        if bline_preset_changed:
            await _invalidate_bline_caps(rt, name)
        if not will_rebuild:
            rebuilt, was_running, reloading = False, False, False
        else:
            if force_reload or not sig_unchanged:
                try:
                    rebuilt, was_running = await rt.rebuild_model(name)
                except Exception:
                    if gen is not None and reload_gens.get(name) == gen:
                        reloading_models.discard(name)
                        if persist and prev_reload_error is not None:
                            reload_errors[name] = prev_reload_error
                        if persist and not want_reload and prev_last_good is not None:
                            last_good_settings[name] = prev_last_good
                    raise
            else:
                rebuilt, was_running = True, False
            is_current_gen = gen is not None and reload_gens.get(name) == gen
            if (
                is_current_gen
                and persist
                and want_reload
                and was_running
                and was_running_before
                and not was_reloading_before
                and not had_failed_reload
            ):
                last_good_settings[name] = before_snapshot
            # Tuners leave reload unset: they load each trial themselves.
            reloading = (
                is_current_gen
                and want_reload
                and rebuilt
                and (was_running or (persist and (had_failed_reload or was_reloading_before)))
            )
            if reloading and gen is not None:
                reload_errors.pop(name, None)
                reloading_models.add(name)
                _schedule_reload_task(request.app, rt, name, gen)
            elif is_current_gen:
                reloading_models.discard(name)
        return {
            "name": name,
            "changed": changed,
            "recipe": resp_recipe,
            "llama_server": resp_runtime,
            "env": resp_env,
            "kv_class": resp_kv_class,
            "bline_preset": resp_bline_preset or None,
            "stopped_running_instance": was_running,
            "rebuilt": rebuilt,
            "reloading": reloading,
        }

    @app.post("/admin/models/{name}/revert")
    async def admin_revert_model(
        name: str, request: Request, _auth: None = Depends(_require_admin)
    ) -> dict:
        """Restore the last settings a model ran with before a failed reload and reload it."""
        res = await _replace_model_settings(
            request.app,
            name,
            None,
            reload_model=True,
            from_last_good=True,
            clear_last_good=True,
        )
        return {**res, "reverted": True}

    @app.post("/admin/models/reload")
    async def admin_models_reload(request: Request, _auth: None = Depends(_require_admin)) -> dict:
        """Pick up models another process (``arc-llama add``) saved to config.toml."""
        c: Config = request.app.state.cfg
        async with _get_config_lock(request.app):
            fresh = await asyncio.to_thread(load_config, config_path or default_config_path())
            known = {m.name for m in c.models}
            added = [m for m in fresh.models if m.name not in known]
            same_disk = (
                c.disk_base is not None
                and fresh.disk_base is not None
                and c.disk_path == fresh.disk_path
            )
            if added:
                c.models.extend(added)
                if same_disk and c.disk_base is not None and fresh.disk_base is not None:
                    names = {m.name for m in added}
                    c.disk_base.setdefault("models", []).extend(
                        e for e in fresh.disk_base["models"] if e["name"] in names
                    )
                request.app.state.router._build_servers()  # type: ignore[attr-defined]
                _get_model_file_cache(request.app).invalidate()
            if fresh.bline != c.bline:  # updated or removed from a terminal; the next start takes it
                c.bline = fresh.bline
                if same_disk and c.disk_base is not None and fresh.disk_base is not None:
                    c.disk_base["bline"] = fresh.disk_base.get("bline", {})
        return {"added": [m.name for m in added]}

    @app.post("/admin/scan")
    async def admin_scan(request: Request, _auth: None = Depends(_require_admin)) -> dict:
        """Re-walk scan paths for new GGUFs and auto-register them.

        Mutates the in-memory Config and persists it to disk so subsequent
        restarts see the same registry. New models become loadable via
        `/admin/load/{name}` immediately — the router rebuilds its server map.
        """
        from dataclasses import fields as dataclass_fields

        from arc_llama.config import PathsConfig
        from arc_llama.models import discover_ggufs, register_discovered, short_name_from_path

        def _norm_model_path(path: str) -> str:
            if not path:
                return ""
            try:
                return os.path.normcase(str(Path(path).expanduser().resolve()))
            except OSError:
                return os.path.normcase(os.path.abspath(os.path.expanduser(path)))

        c: Config = request.app.state.cfg
        rt: Router = request.app.state.router
        target_cfg_path = config_path or default_config_path()

        async with _get_scan_lock(request.app):
            staged = copy.deepcopy(c)
            before_paths = copy.deepcopy(c.paths)
            before_model_raw = {m.path for m in c.models}

            def _discover_work() -> tuple[list[Any], list[tuple[str, Any]], str, dict[str, str]]:
                # scan_paths may have been edited since startup; walk what the file says now.
                staged.refresh_paths_from_disk(target_cfg_path)
                found = discover_ggufs(staged)
                added = register_discovered(staged, found)
                resolved_cfg = str(target_cfg_path.resolve())
                resolved_map = {p: _norm_model_path(p) for p in before_model_raw if p}
                resolved_added = [(_norm_model_path(m.path), m) for m in added]
                return found, resolved_added, resolved_cfg, resolved_map

            try:
                found, resolved_added, resolved_cfg, resolved_map = await asyncio.to_thread(
                    _discover_work
                )
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

            # Acquire config_lock only for the fast merge, save, and commit phase so
            # slow folder walks never block other config edits or read/health endpoints.
            async with _get_config_lock(request.app):
                # Merge only disk-adopted PathsConfig fields that were not concurrently changed in memory.
                live_disk_base = c.disk_base
                staged_disk_base = staged.disk_base
                same_disk_file = (
                    live_disk_base is not None
                    and c.disk_path == resolved_cfg
                    and staged_disk_base is not None
                )
                staged_paths_base = (
                    staged_disk_base.get("paths")
                    if same_disk_file and staged_disk_base is not None
                    else None
                )
                for f in dataclass_fields(PathsConfig):
                    before_val = getattr(before_paths, f.name)
                    staged_val = getattr(staged.paths, f.name)
                    live_val = getattr(c.paths, f.name)
                    if staged_val != before_val and live_val == before_val:
                        setattr(c.paths, f.name, copy.deepcopy(staged_val))
                        if (
                            same_disk_file
                            and live_disk_base is not None
                            and isinstance(staged_paths_base, dict)
                            and f.name in staged_paths_base
                        ):
                            live_disk_base.setdefault("paths", {})[f.name] = copy.deepcopy(
                                staged_paths_base[f.name]
                            )

                if not resolved_added:
                    return {"found": len(found), "added": []}

                new_raw_paths = {m.path for m in c.models if m.path and m.path not in resolved_map}
                if new_raw_paths:
                    extra_map = await asyncio.to_thread(
                        lambda ps: {p: _norm_model_path(p) for p in ps}, new_raw_paths
                    )
                    resolved_map.update(extra_map)
                existing_names = {m.name for m in c.models}
                existing_ports = {m.port for m in c.models}
                existing_paths = {resolved_map[m.path] for m in c.models if m.path}

                added_now: list[Any] = []
                for norm_p, model in resolved_added:
                    if norm_p and norm_p in existing_paths:
                        continue
                    candidate = copy.deepcopy(model)
                    if candidate.name in existing_names:
                        candidate.name = short_name_from_path(Path(candidate.path), existing_names)
                    while candidate.port in existing_ports:
                        candidate.port += 1
                    existing_names.add(candidate.name)
                    existing_ports.add(candidate.port)
                    if norm_p:
                        existing_paths.add(norm_p)
                    added_now.append(candidate)

                if not added_now:
                    return {"found": len(found), "added": []}

                save_copy = copy.deepcopy(c)
                save_copy.models.extend(added_now)
                try:
                    await asyncio.to_thread(save_copy.save, target_cfg_path)
                except OSError as e:
                    log.warning("scan: persist failed: %s", e)
                    raise HTTPException(
                        status_code=503,
                        detail=f"Found {len(added_now)} new model(s), but could not save config: {e}",
                    ) from e

                c.models.extend(added_now)
                save_disk_base = save_copy.disk_base
                if c.disk_base is None and save_disk_base is not None:
                    c.disk_base, c.disk_path = copy.deepcopy(save_disk_base), save_copy.disk_path
                elif (
                    c.disk_base is not None
                    and save_disk_base is not None
                    and c.disk_path == save_copy.disk_path
                ):
                    added_names = {m.name for m in added_now}
                    base_models = c.disk_base.setdefault("models", [])
                    base_names = {e.get("name") for e in base_models if isinstance(e, dict)}
                    base_models.extend(
                        copy.deepcopy(e)
                        for e in save_disk_base.get("models", [])
                        if isinstance(e, dict)
                        and e.get("name") in added_names
                        and e.get("name") not in base_names
                    )
                # Rebuild the router's server map so new entries are immediately
                # visible to /admin/load. We don't disturb running servers.
                rt._build_servers()  # type: ignore[attr-defined]
                _get_model_file_cache(request.app).invalidate()
                return {
                    "found": len(found),
                    "added": [m.name for m in added_now],
                }

    register_library_routes(
        app,
        require_admin=_require_admin,
        read_json_body=lambda request: _read_json_body(request),
        config_path=config_path,
        search_repos_fn=lambda q, **kwargs: search_repos(q, **kwargs),
        repo_options_fn=lambda repo, vram, kv: repo_options(repo, vram, kv_type=kv),
        disk_report_fn=lambda config, last_used: disk_report(config, last_used),
        deletable_files_fn=lambda config, model: deletable_files(config, model),
        download_manager_factory=lambda config, register: DownloadManager(config, register),
    )

    # ------------------------------------------------------------------
    # Static web UI (optional; only mounted if the static dir is present)
    # ------------------------------------------------------------------
    static_dir = Path(__file__).parent / "static"

    @app.get("/manifest.webmanifest")
    async def web_manifest() -> Response:
        return FileResponse(static_dir / "manifest.webmanifest", media_type="application/manifest+json",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/ui-flags.js")
    async def ui_flags() -> Response:
        # Read synchronously before the page shell builds its navigation, so
        # a disabled feature never flashes into view and then disappears.
        flags = {"work": experimental_enabled(cfg)}
        return Response(
            f"window.ARC_UI_FLAGS = {json.dumps(flags)};\n",
            media_type="text/javascript",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/work")
    async def work_page() -> Response:
        return FileResponse(static_dir / "chat.html")

    @app.get("/workbench")
    async def workbench_page() -> Response:
        return FileResponse(static_dir / "work.html")

    @app.get("/chat")
    async def chat_page() -> Response:
        return FileResponse(static_dir / "chat.html")

    if static_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="ui")

    return app


async def _read_json_body(request: Request) -> dict[str, Any]:
    try:
        body = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return body


_QUANT_NAME_RE = re.compile(
    r"(?:^|[-_.])(MXFP4_MOE|MXFP4|NVFP4|TQ[12]_0|Q1_0|IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:XXS|XS|XL|XXL|[SML]))?|[01])|BF16|F16|F32)(?=$|[-_.])",
    re.IGNORECASE,
)


def _ollama_model_info(
    model: Any,
    *,
    runtime_caps: dict[str, bool] | None = None,
    template_caps_cache: Any = None,
) -> dict[str, Any]:
    if getattr(model, "engine", "llama_cpp") == "bline":
        caps = model_capabilities(model, runtime_caps=runtime_caps)
        return {
            "details": {"format": "bline"},
            "model_info": {},
            "capabilities": [
                c for c in caps if c in {"completion", "embedding", "vision", "tools", "thinking"}
            ],
        }
    from arc_llama.gguf_meta import (
        detect_template_capabilities,
        detect_thinking_mode,
        read_chat_template_checked,
    )
    from arc_llama.template_caps import stat_key as template_stat_key

    pre_stat = template_stat_key(model.path) if template_caps_cache is not None else None
    meta = read_gguf_meta(model.path)
    details: dict[str, Any] = {"format": "gguf"}
    model_info = {}
    arch = meta.get("architecture")
    if arch:
        details.update(family=arch, families=[arch])
        model_info["general.architecture"] = arch
        for key in ("context_length", "block_count", "embedding_length", "attention.head_count", "attention.head_count_kv"):
            if key in meta:
                model_info[f"{arch}.{key}"] = meta[key]
    size_label = meta.get("size_label")
    if size_label:
        details["parameter_size"] = str(size_label)
    quant = meta.get("quantization_level")
    if not quant:
        match = _QUANT_NAME_RE.search(Path(model.path).stem)
        if match:
            quant = match.group(1).upper()
    if quant:
        details["quantization_level"] = str(quant)
    tpl_caps: tuple[bool, bool] | None = None
    tpl_thinking_mode: str | None = None
    recipe = getattr(model, "recipe", None) or {}
    if getattr(model, "engine", "llama_cpp") == "llama_cpp" and not recipe.get("embedding") and not recipe.get("reranking"):
        if "chat_template" in meta:
            raw_tpl = meta.get("chat_template")
            tpl_caps = detect_template_capabilities(raw_tpl)
            tpl_thinking_mode = detect_thinking_mode(raw_tpl)
        else:
            ok, checked_tpl = read_chat_template_checked(model.path)
            if ok:
                tpl_caps = detect_template_capabilities(checked_tpl)
                tpl_thinking_mode = detect_thinking_mode(checked_tpl)
        if tpl_caps is not None and template_caps_cache is not None and hasattr(template_caps_cache, "record"):
            template_caps_cache.record(
                model.path, tpl_caps, pre_stat=pre_stat, thinking_mode=tpl_thinking_mode
            )
    caps = model_capabilities(model, runtime_caps=runtime_caps, template_caps=tpl_caps)
    result: dict[str, Any] = {
        "details": details, "model_info": model_info,
        "capabilities": [
            c for c in caps if c in {"completion", "embedding", "vision", "tools", "thinking"}
        ],
    }
    ctx = recipe.get("ctx")
    if ctx is not None:
        result["parameters"] = f"num_ctx {ctx}"
    return result


def _collect_ollama_tags_meta(models: list[Any]) -> dict[str, tuple[int, dict[str, Any]]]:
    """Read local GGUF sizes and Ollama details off the event loop."""
    collected: dict[str, tuple[int, dict[str, Any]]] = {}
    for model in models:
        if getattr(model, "engine", "llama_cpp") == "bline":
            collected[model.name] = (0, {"format": "bline"})
            continue
        try:
            size_bytes = int(gguf_total_bytes(model.path))
        except OSError:
            size_bytes = 0
        details = _ollama_model_info(model)["details"]
        collected[model.name] = (size_bytes, details)
    return collected


def _is_unload_keep_alive(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value) and value == 0
    if isinstance(value, str):
        return bool(re.fullmatch(r"\s*-?0+(?:\.0+)?\s*(?:ns|us|µs|ms|s|m|h)?\s*", value, re.I))
    return False


async def _ollama_lifecycle(
    request: Request, model_name: Any, keep_alive: Any, *, generate: bool
) -> JSONResponse:
    if not isinstance(model_name, str) or not model_name.strip():
        return JSONResponse({"error": "model must be a nonempty string"}, status_code=400)
    rt: Router = request.app.state.router
    mgr: UpstreamManager = request.app.state.upstream_mgr
    local = _find_local_exact(rt, model_name)
    if local is None:
        try:
            await mgr.models()
        except Exception:
            pass
        upstream_match = mgr.find_model(model_name)
        if upstream_match is None and rt.cfg.upstreams and rt.cfg.find_model(model_name) is None:
            try:
                await mgr.refresh()
            except Exception:
                pass
            upstream_match = mgr.find_model(model_name)
        if upstream_match is not None:
            return JSONResponse(
                {"error": "Upstream models cannot be loaded or unloaded locally"},
                status_code=400,
            )
        local = rt.cfg.find_model(model_name)
    if local is None:
        return JSONResponse({"error": f"Unknown model: {model_name!r}"}, status_code=404)

    envelope: dict[str, Any] = {
        "model": model_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "done": True,
    }
    if generate:
        envelope["response"] = ""
    else:
        envelope["message"] = {"role": "assistant", "content": ""}

    if _is_unload_keep_alive(keep_alive):
        try:
            await rt.stop_one(local.name, force=False)
        except StartupFailureError as exc:
            return JSONResponse({"error": exc.message}, status_code=exc.http_status)
        return JSONResponse({**envelope, "done_reason": "unload"})

    try:
        await rt.ensure_active(local.name)
    except KeyError:
        return JSONResponse({"error": f"Unknown model: {model_name!r}"}, status_code=404)
    except StartupFailureError as exc:
        return JSONResponse({"error": exc.message}, status_code=exc.http_status)
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    return JSONResponse({**envelope, "done_reason": "load"})


def _ollama_messages(messages: list[Any]) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("messages must be a non-empty array")
    result = []
    pending: list[tuple[str, str]] = []
    call_index = 0
    for original in messages:
        if not isinstance(original, dict):
            raise ValueError("Every message must be an object")
        unknown = set(original) - {"role", "content", "images", "tool_calls", "tool_name", "tool_call_id", "thinking"}
        if unknown:
            raise ValueError(f"Unsupported message fields: {', '.join(sorted(unknown))}")
        role = original.get("role")
        if not isinstance(role, str) or role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Message role must be system, user, assistant or tool")
        content = original.get("content", "")
        if content is None and role == "assistant" and original.get("tool_calls"):
            content = ""
        if not isinstance(content, str):
            raise ValueError("Message content must be a string")
        message: dict[str, Any] = {"role": role, "content": content}
        if original.get("thinking") is not None:
            if not isinstance(original["thinking"], str):
                raise ValueError("Message thinking must be a string")
            message["reasoning_content"] = original["thinking"]
        images = original.get("images", [])
        if not isinstance(images, list):
            raise ValueError("Message images must be an array of base64 strings")
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
            for encoded in images:
                try:
                    image = base64.b64decode(encoded, validate=True) if isinstance(encoded, str) else b""
                except (ValueError, binascii.Error):
                    raise ValueError("Images must contain valid base64-encoded image bytes") from None
                mime = (
                    "image/png" if image.startswith(b"\x89PNG\r\n\x1a\n") else
                    "image/jpeg" if image.startswith(b"\xff\xd8\xff") else
                    "image/gif" if image.startswith((b"GIF87a", b"GIF89a")) else
                    "image/webp" if image.startswith(b"RIFF") and image[8:12] == b"WEBP" else None
                )
                if mime is None:
                    raise ValueError("Supported image encodings are PNG, JPEG, GIF and WebP")
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
            message["content"] = parts
        calls = original.get("tool_calls", [])
        if not isinstance(calls, list) or (calls and role != "assistant"):
            raise ValueError("tool_calls must be an array on an assistant message")
        if calls:
            converted = []
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
                    raise ValueError("Tool calls require a function name")
                arguments = function.get("arguments", {})
                if not isinstance(arguments, dict):
                    raise ValueError("Ollama tool-call arguments must be a JSON object")
                call_id = call.get("id") or f"call_{call_index}"
                if not isinstance(call_id, str) or any(call_id == item[0] for item in pending):
                    raise ValueError("Tool-call ids must be unique strings")
                call_index += 1
                converted.append({"id": call_id, "type": "function", "function": {
                    "name": function["name"], "arguments": json.dumps(arguments),
                }})
                pending.append((call_id, function["name"]))
            message["tool_calls"] = converted
        if role == "tool":
            call_id, name = original.get("tool_call_id"), original.get("tool_name")
            matches = [item for item in pending if (item[0] == call_id if call_id else item[1] == name if name else len(pending) == 1)]
            if not matches:
                raise ValueError("Tool results must match a preceding tool call; provide tool_name when needed")
            matched = matches[0]
            message["tool_call_id"] = matched[0]
            pending.remove(matched)
        elif original.get("tool_name") or original.get("tool_call_id"):
            raise ValueError("tool_name and tool_call_id belong only on tool result messages")
        result.append(message)
    return result


_OLLAMA_THINK_LEVELS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})


def _ollama_think_needs_mode(think: Any) -> bool:
    if isinstance(think, bool):
        return True
    if isinstance(think, str):
        return think.strip().lower() in _OLLAMA_THINK_LEVELS
    return False


def _apply_ollama_think(
    payload: dict[str, Any], think: Any, thinking_mode: str | None
) -> None:
    if isinstance(think, bool):
        if think:
            if thinking_mode in ("enable_thinking", None):
                payload["chat_template_kwargs"] = {"enable_thinking": True}
            return
        if thinking_mode in ("enable_thinking", None):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
        elif thinking_mode == "effort_none":
            payload["reasoning_effort"] = "none"
        elif thinking_mode == "effort_low":
            payload["reasoning_effort"] = "low"
        return
    if isinstance(think, str):
        level = think.strip().lower()
        if level not in _OLLAMA_THINK_LEVELS:
            raise ValueError(
                "think must be a boolean or reasoning level "
                "(none, minimal, low, medium, high, xhigh, max)"
            )
        if thinking_mode == "none":
            return
        if level == "none":
            if thinking_mode in ("enable_thinking", None):
                payload["chat_template_kwargs"] = {"enable_thinking": False}
                payload["reasoning_effort"] = "none"
            elif thinking_mode == "effort_low":
                payload["reasoning_effort"] = "low"
            else:
                payload["reasoning_effort"] = "none"
        else:
            payload["reasoning_effort"] = level
            if thinking_mode == "enable_thinking":
                payload["chat_template_kwargs"] = {"enable_thinking": True}
        return
    raise ValueError(
        "think must be a boolean or reasoning level "
        "(none, minimal, low, medium, high, xhigh, max)"
    )


def _ollama_to_openai(
    body: dict[str, Any],
    *,
    messages: list[Any],
    generate: bool = False,
    thinking_mode: str | None = None,
) -> dict[str, Any]:
    allowed = {"model", "stream", "options", "format", "keep_alive", "think"} | (
        {"prompt", "system", "images", "raw"} if generate else {"messages", "tools"}
    )
    unknown = {key for key, value in body.items() if key not in allowed and value is not None}
    if unknown:
        raise ValueError(f"Unsupported Ollama fields: {', '.join(sorted(unknown))}; configure model lifetime/context in Arc Llama")
    if "raw" in body and not isinstance(body["raw"], bool):
        raise ValueError("raw must be a boolean")
    if body.get("raw"):
        raise ValueError("raw prompt templates cannot be mapped to the chat API")
    if not isinstance(body.get("model"), str) or not body["model"].strip():
        raise ValueError("model must be a nonempty string")
    if "stream" in body and not isinstance(body["stream"], bool):
        raise ValueError("stream must be a boolean")
    options = body.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    mapping = {
        "temperature": "temperature",
        "top_p": "top_p",
        "stop": "stop",
        "num_predict": "max_tokens",
        "seed": "seed",
        "top_k": "top_k",
        "min_p": "min_p",
        "repeat_penalty": "repeat_penalty",
        "repeat_last_n": "repeat_last_n",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "typical_p": "typical_p",
    }
    # These are commonly sent by clients; Arc Llama's model config owns the
    # runtime settings. keep_alive above is likewise handled outside generation.
    load_options = {"num_ctx", "num_batch", "num_gpu", "main_gpu", "num_thread", "numa",
                    "low_vram", "f16_kv", "logits_all", "vocab_only", "use_mmap", "use_mlock", "num_gqa"}
    # Documented Ollama options with no direct OpenAI/llama.cpp match here.
    ignored_options = {
        "num_keep",
        "penalize_newline",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "tfs_z",
        "draft_num_predict",
        "rope_frequency_base",
        "rope_frequency_scale",
        "embedding_only",
    }
    unknown_options = set(options) - mapping.keys() - load_options - ignored_options
    if unknown_options:
        raise ValueError(f"Unsupported Ollama options: {', '.join(sorted(unknown_options))}")
    payload: dict[str, Any] = {
        "model": body["model"], "messages": _ollama_messages(messages), "stream": body.get("stream", True),
        **{
            mapping[key]: value
            for key, value in options.items()
            if key in mapping
            and not (
                key == "num_predict"
                and isinstance(value, int)
                and not isinstance(value, bool)
                and value in (-1, -2)
            )
        },
    }
    if "think" in body and body["think"] is not None:
        _apply_ollama_think(payload, body["think"], thinking_mode)
    if "repeat_penalty" in payload:
        payload["repetition_penalty"] = payload["repeat_penalty"]
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    if body.get("format") is not None:
        fmt = body["format"]
        if fmt == "json":
            payload["response_format"] = {"type": "json_object"}
        elif isinstance(fmt, dict):
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "ollama_response", "schema": fmt}}
        else:
            raise ValueError("format must be 'json' or a JSON schema object")
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list) or any(
            not isinstance(tool, dict) or tool.get("type") != "function" or
            not isinstance(tool.get("function"), dict) or not isinstance(tool["function"].get("name"), str) or not tool["function"]["name"]
            for tool in tools
        ):
            raise ValueError("tools must be an array of named function tools")
        payload["tools"] = tools
    return payload


def _ollama_tool_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted = []
    for call in calls:
        function = call.get("function", {})
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, TypeError):
                raise ValueError("Upstream tool-call arguments are not valid JSON") from None
        if not isinstance(arguments, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("Upstream tool calls require a function name and JSON object arguments")
        converted.append({"function": {"name": function["name"], "arguments": arguments}})
    return converted


def _ollama_usage(obj: dict[str, Any]) -> dict[str, int]:
    usage = obj.get("usage") or {}
    return {dest: usage[source] for source, dest in (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count"))
            if type(usage.get(source)) is int}


def _ollama_timings(obj: dict[str, Any]) -> dict[str, int]:
    timings = obj.get("timings")
    if not isinstance(timings, dict):
        usage = obj.get("usage")
        timings = usage.get("timings") if isinstance(usage, dict) else None
    if not isinstance(timings, dict):
        return {}

    def _ns(key: str) -> int | None:
        val = timings.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        try:
            num = float(val)
            scaled = num * 1_000_000
        except OverflowError:
            return None
        if not (math.isfinite(num) and num >= 0 and math.isfinite(scaled)):
            return None
        return int(round(scaled))

    out: dict[str, int] = {}
    for source, dest in (
        ("prompt_ms", "prompt_eval_duration"),
        ("predicted_ms", "eval_duration"),
        ("load_ms", "load_duration"),
        ("total_ms", "total_duration"),
    ):
        ns = _ns(source)
        if ns is not None:
            out[dest] = ns
    for source, dest in (("prompt_n", "prompt_eval_count"), ("predicted_n", "eval_count")):
        val = timings.get(source)
        if type(val) is int and val >= 0:
            out[dest] = val
    return out


def _finalize_ollama_timings(raw: dict[str, int]) -> dict[str, int]:
    if not raw:
        return {}
    out = dict(raw)
    has_duration = any(k in out for k in ("load_duration", "prompt_eval_duration", "eval_duration"))
    if "load_duration" not in out and ("prompt_eval_duration" in out or "eval_duration" in out):
        out["load_duration"] = 0
    if "total_duration" not in out and has_duration:
        out["total_duration"] = (
            out.get("load_duration", 0)
            + out.get("prompt_eval_duration", 0)
            + out.get("eval_duration", 0)
        )
    return out


async def _ollama_events(response: StreamingResponse) -> AsyncGenerator[dict[str, Any], None]:
    buffer = b""
    data: list[bytes] = []
    try:
        async for chunk in response.body_iterator:
            buffer += chunk.encode() if isinstance(chunk, str) else bytes(chunk)
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                line = line.rstrip(b"\r")
                if line.startswith(b"data:"):
                    data.append(line[5:].lstrip())
                elif not line and data:
                    raw = b"\n".join(data)
                    data.clear()
                    if raw.strip() == b"[DONE]":
                        return
                    try:
                        value = json.loads(raw)
                    except ValueError:
                        raise ValueError("Invalid JSON in upstream completion stream") from None
                    if not isinstance(value, dict):
                        raise ValueError("Upstream completion event must be an object")
                    yield value
        if data and not buffer.strip() and b"\n".join(data).strip() == b"[DONE]":
            return
        trailing = buffer.rstrip(b"\r\n")
        if not data and trailing.startswith(b"data:") and trailing[5:].strip() == b"[DONE]":
            return
        raise ValueError("Upstream completion stream ended before [DONE]")
    finally:
        close = getattr(response.body_iterator, "aclose", None)
        if close is not None:
            await close()


def _openai_response_as_ollama(response: Response, model: str, *, generate: bool):
    if response.status_code >= 400:
        try:
            body = json.loads(bytes(response.body))
        except (TypeError, json.JSONDecodeError):
            body = {}
        error = body.get("error", body.get("detail", "Upstream request failed")) if isinstance(body, dict) else "Upstream request failed"
        if isinstance(error, dict):
            error = error.get("message", "Upstream request failed")
        return JSONResponse({"error": str(error)}, status_code=response.status_code)

    def envelope(done: bool = False) -> dict[str, Any]:
        return {"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "done": done}

    def message_result(message: dict[str, Any]) -> dict[str, Any]:
        if message.get("content") is not None and not isinstance(message["content"], str):
            raise ValueError("Upstream message content must be text")
        if message.get("reasoning_content") is not None and not isinstance(message["reasoning_content"], str):
            raise ValueError("Upstream thinking content must be text")
        if message.get("reasoning") is not None and not isinstance(message["reasoning"], str):
            raise ValueError("Upstream thinking content must be text")
        thinking = message.get("reasoning_content") or message.get("reasoning")
        if generate:
            result = {"response": message.get("content") or ""}
            if thinking:
                result["thinking"] = thinking
            return result
        return {"message": {"role": "assistant", "content": message.get("content") or "",
                            **({"thinking": thinking} if thinking else {})}}

    if isinstance(response, StreamingResponse):
        async def stream() -> AsyncIterator[bytes]:
            calls: dict[int, dict[str, Any]] = {}
            usage: dict[str, int] = {}
            timings: dict[str, int] = {}
            finish = None
            events = _ollama_events(response)
            try:
                async for obj in events:
                    if obj.get("error"):
                        error = obj["error"]
                        raise ValueError(error.get("message", "Upstream stream failed") if isinstance(error, dict) else str(error))
                    timings.update(_ollama_timings(obj))
                    usage.update(_ollama_usage(obj))
                    choice = (obj.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or choice.get("text", "")
                    if delta.get("reasoning_content") is not None and not isinstance(delta["reasoning_content"], str):
                        raise ValueError("Upstream thinking content must be text")
                    if delta.get("reasoning") is not None and not isinstance(delta["reasoning"], str):
                        raise ValueError("Upstream thinking content must be text")
                    thinking = delta.get("reasoning_content") or delta.get("reasoning")
                    if content or thinking:
                        packet = {**envelope(), **message_result({"content": content, "reasoning_content": thinking})}
                        yield (json.dumps(packet) + "\n").encode()
                    for call in delta.get("tool_calls") or []:
                        index = call.get("index", 0)
                        if type(index) is not int or index < 0:
                            raise ValueError("Invalid upstream tool-call index")
                        function = call.get("function") or {}
                        part = calls.setdefault(index, {"function": {"name": "", "arguments": ""}})["function"]
                        for key in ("name", "arguments"):
                            value = function.get(key, "")
                            if not isinstance(value, str):
                                raise ValueError("Upstream streamed tool fields must be strings")
                            part[key] += value
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if calls:
                    if generate:
                        raise ValueError("Tool calls cannot be represented by /api/generate; use /api/chat")
                    packet = {**envelope(), "message": {"role": "assistant", "content": "",
                              "tool_calls": _ollama_tool_calls([calls[i] for i in sorted(calls)])}}
                    yield (json.dumps(packet) + "\n").encode()
                final = {**envelope(True), **message_result({}), **_finalize_ollama_timings(timings), **usage,
                         "done_reason": "stop" if finish == "tool_calls" else finish}
                yield (json.dumps(final) + "\n").encode()
            except (ValueError, TypeError, KeyError, AttributeError, httpx.HTTPError) as exc:
                yield (json.dumps({"error": str(exc)}) + "\n").encode()
            finally:
                await events.aclose()
        return _LocalStreamingResponse(stream(), status_code=response.status_code,
                                       media_type="application/x-ndjson", background=response.background)
    try:
        obj = json.loads(bytes(response.body))
        choice = obj["choices"][0]
        message = choice.get("message") or {"content": choice.get("text", "")}
        result = {**envelope(True), **message_result(message), **_finalize_ollama_timings(_ollama_timings(obj)), **_ollama_usage(obj),
                  "done_reason": "stop" if choice.get("finish_reason") == "tool_calls" else choice.get("finish_reason")}
        if message.get("tool_calls"):
            if generate:
                raise ValueError("Tool calls cannot be represented by /api/generate; use /api/chat")
            result["message"]["tool_calls"] = _ollama_tool_calls(message["tool_calls"])
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return JSONResponse({"error": f"Invalid upstream completion: {exc}"}, status_code=502)
    return JSONResponse(result, status_code=response.status_code)

_IMAGE_PART_TYPES = {"image_url", "input_image", "image"}


def request_has_images(body: dict[str, Any]) -> bool:
    """True when an OpenAI chat body carries image content parts."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
                return True
    return False


WORK_TYPES = ("code", "documents")


def _router_models(rt: Any) -> list[Any]:
    all_models = getattr(rt, "all_models", None)
    if callable(all_models):
        return list(all_models())
    cfg = getattr(rt, "cfg", None)
    return list(getattr(cfg, "models", ()))


def _local_model_names(rt: Router) -> set[str]:
    """Canonical names and aliases owned by local models."""
    names: set[str] = set()
    for m in _router_models(rt):
        names.add(m.name)
        names.update(m.aliases)
    return names


def _upstream_entry_ids(rt: Router, upstream_models: list[Any]) -> list[tuple[str, Any]]:
    """Pair each upstream model with its listed id, adding ``@server`` only on clashes."""
    seen_ids = _local_model_names(rt)
    entries: list[tuple[str, Any]] = []
    for u in upstream_models:
        server_label = u.upstream_name or u.upstream_url
        entry_id = f"{u.id}@{server_label}" if u.id in seen_ids else u.id
        seen_ids.add(entry_id)
        entries.append((entry_id, u))
    return entries


def _find_local_exact(rt: Router, query: str) -> Any | None:
    """Match *query* against exact local model names first, then exact aliases."""
    if not query:
        return None
    models = _router_models(rt)
    for m in models:
        if m.name == query:
            return m
    for m in models:
        if query in m.aliases:
            return m
    return None


async def _resolve_agent_model(request: Request, model: str) -> tuple[Any | None, Any | None]:
    """Resolve a Work/agent model id using the same local-exact -> upstream -> fuzzy order."""
    rt: Router = request.app.state.router
    local_exact = _find_local_exact(rt, model)
    if local_exact is not None:
        return local_exact, None
    upstream = await _upstream_models(request)
    upstream_match = next(
        (
            u
            for u in upstream
            if model in (u.id, f"{u.id}@{u.upstream_name or u.upstream_url}")
        ),
        None,
    )
    if upstream_match is not None:
        return None, upstream_match
    return request.app.state.cfg.find_model(model), None


async def _upstream_models(request: Request) -> list[Any]:
    try:
        return list(await request.app.state.upstream_mgr.models())
    except Exception:
        return []


def _modalities_include_vision(modalities: list[str] | None) -> bool:
    if not modalities:
        return False
    return any(str(item).strip().lower() in {"image", "images", "vision"} for item in modalities)


def _bline_runtime_caps(rt: Any, model: Any) -> dict[str, bool] | None:
    if getattr(model, "engine", "") != "bline" or rt is None:
        return None
    srv = getattr(rt, "_servers", {}).get(model.name)
    if srv and getattr(srv, "is_running", False) and getattr(srv, "ready", False):
        live = getattr(srv, "bline_modalities", None)
        if live is not None:
            return {"vision": _modalities_include_vision(live)}
    cache = getattr(rt, "bline_caps", None)
    cfg = getattr(rt, "cfg", None)
    if cache is not None and cfg is not None:
        cur_build = (
            getattr(srv, "engine_build", None)
            if srv and getattr(srv, "is_running", False) and getattr(srv, "ready", False)
            else None
        )
        cached = cache.get(cfg, model, engine_build=cur_build)
        if cached is not None:
            return {"vision": _modalities_include_vision(cached)}
    return None


def _effective_vision_supported(app_or_rt: Any, model: Any) -> bool | None:
    """Return True/False when vision support is known, or None for unprobed B-Line models."""
    if getattr(model, "engine", "") == "bline":
        state = getattr(app_or_rt, "state", None)
        rt = getattr(state, "router", None) if state is not None else app_or_rt
        caps = _bline_runtime_caps(rt, model)
        return caps["vision"] if isinstance(caps, dict) and "vision" in caps else None
    return "vision" in model_capabilities(model)


def model_capabilities(
    model: Any,
    *,
    runtime_caps: dict[str, bool] | None = None,
    template_caps: tuple[bool, bool] | None = None,
) -> list[str]:
    """Capability tags advertised in /v1/models and used for validation."""
    if getattr(model, "engine", "") == "bline":
        caps = ["chat", "completion"]
        if isinstance(runtime_caps, dict) and runtime_caps.get("vision") is True:
            caps.append("vision")
        return caps
    recipe = getattr(model, "recipe", None) or {}
    if recipe.get("reranking"):
        return ["rerank"]
    if recipe.get("embedding"):
        return ["embedding"]
    caps = ["chat", "completion"]
    flags = [str(f) for f in recipe.get("extra_flags") or []]
    if recipe.get("mmproj") or any(f in ("--mmproj", "-mm") or f.startswith("--mmproj=") for f in flags):
        caps.append("vision")
    tools_cap: bool | None = template_caps[0] if template_caps is not None else None
    thinking_cap: bool | None = template_caps[1] if template_caps is not None else None
    if isinstance(runtime_caps, dict):
        if isinstance(runtime_caps.get("tools"), bool):
            tools_cap = runtime_caps["tools"]
        if isinstance(runtime_caps.get("thinking"), bool):
            thinking_cap = runtime_caps["thinking"]
    if tools_cap is True:
        caps.append("tools")
    if thinking_cap is True:
        caps.append("thinking")
    return caps


@dataclass(frozen=True)
class _ModelFileInfo:
    exists: bool
    mtime: int
    size_bytes: int | None
    stat_key: tuple[str, int, int] | None


def _probe_model_file(path: str, *, include_size: bool = False) -> _ModelFileInfo:
    if not path:
        return _ModelFileInfo(exists=False, mtime=0, size_bytes=None, stat_key=None)
    try:
        resolved = Path(path).expanduser().resolve()
        st = resolved.stat()
    except OSError:
        return _ModelFileInfo(exists=False, mtime=0, size_bytes=None, stat_key=None)
    stat_info = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    size_bytes: int | None = None
    if include_size:
        try:
            size_bytes = gguf_total_bytes(Path(path).expanduser())
        except OSError:
            size_bytes = None
    return _ModelFileInfo(
        exists=True,
        mtime=int(st.st_mtime),
        size_bytes=size_bytes,
        stat_key=stat_info,
    )


class _ModelFileInfoCache:
    """Short-lived thread-safe cache for model file existence, mtime, and shard size."""

    def __init__(self, ttl_seconds: float = 5.0) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._generation = 0
        self._entries: dict[str, tuple[float, _ModelFileInfo]] = {}

    def get_cached(self, path: str, *, include_size: bool = False) -> _ModelFileInfo | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(path)
            if entry is None:
                return None
            expires_at, info = entry
            if now >= expires_at:
                return None
            if include_size and info.exists and info.size_bytes is None:
                return None
            return info

    def get(self, path: str, *, include_size: bool = False) -> _ModelFileInfo:
        cached = self.get_cached(path, include_size=include_size)
        if cached is not None:
            return cached
        with self._lock:
            gen = self._generation
        info = _probe_model_file(path, include_size=include_size)
        now = time.monotonic()
        with self._lock:
            if self._generation != gen:
                return info
            if not include_size and info.exists and info.size_bytes is None:
                existing = self._entries.get(path)
                if (
                    existing is not None
                    and now < existing[0]
                    and existing[1].stat_key == info.stat_key
                    and existing[1].size_bytes is not None
                ):
                    info = _ModelFileInfo(
                        exists=info.exists,
                        mtime=info.mtime,
                        size_bytes=existing[1].size_bytes,
                        stat_key=info.stat_key,
                    )
            self._entries[path] = (now + self._ttl, info)
        return info

    def invalidate(self, path: str | None = None) -> None:
        with self._lock:
            self._generation += 1
            if path is None:
                self._entries.clear()
            else:
                self._entries.pop(path, None)


def _get_model_file_cache(app: Any) -> _ModelFileInfoCache:
    cache: _ModelFileInfoCache | None = getattr(app.state, "model_file_cache", None)
    if cache is None:
        cache = _ModelFileInfoCache()
        app.state.model_file_cache = cache
    return cache


def _get_scan_lock(app: Any) -> asyncio.Lock:
    lock: asyncio.Lock | None = getattr(app.state, "scan_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        app.state.scan_lock = lock
    return lock


def _get_config_lock(app: Any) -> asyncio.Lock:
    lock: asyncio.Lock | None = getattr(app.state, "config_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        app.state.config_lock = lock
    return lock


def _reload_state(
    app: Any,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], set[str], dict[str, int]]:
    errors = getattr(app.state, "model_reload_errors", None)
    if errors is None:
        errors = {}
        app.state.model_reload_errors = errors
    last_good = getattr(app.state, "model_last_good_settings", None)
    if last_good is None:
        last_good = {}
        app.state.model_last_good_settings = last_good
    reloading = getattr(app.state, "model_reloading", None)
    if reloading is None:
        reloading = set()
        app.state.model_reloading = reloading
    gens = getattr(app.state, "model_reload_gen", None)
    if gens is None:
        gens = {}
        app.state.model_reload_gen = gens
    return errors, last_good, reloading, gens


def _snapshot_model_settings(model: Any) -> dict[str, Any]:
    return {
        "recipe": copy.deepcopy(model.recipe),
        "kv_class": model.kv_class,
        "llama_server": model.llama_server,
        "env": dict(model.env),
        "idle_unload_minutes": model.idle_unload_minutes,
        "bline_preset": model.bline_preset,
    }


def _extract_reload_error(exc: Exception) -> str:
    text = ""
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            msg = detail.get("message") or detail.get("detail")
            if isinstance(msg, str) and msg.strip():
                text = msg.strip()
        elif isinstance(detail, str) and detail.strip():
            text = detail.strip()
    if not text:
        msg_attr = getattr(exc, "message", None)
        if isinstance(msg_attr, str) and msg_attr.strip():
            text = msg_attr.strip()
    if not text:
        text = str(exc).strip() or type(exc).__name__
    return text if len(text) <= 500 else text[:497] + "..."


async def _invalidate_bline_caps(rt: Any, name: str) -> None:
    bline_caps = getattr(rt, "bline_caps", None)
    if bline_caps is not None:
        await asyncio.to_thread(bline_caps.invalidate, name)
    existing_srv = rt._servers.get(name)
    if existing_srv is not None and hasattr(existing_srv, "bline_modalities"):
        existing_srv.bline_modalities = None


def _call_template_cache_get(fn: Any, path: str, pre_stat: tuple[str, int, int] | None) -> Any:
    if pre_stat is None:
        return fn(path)
    try:
        return fn(path, pre_stat=pre_stat)
    except TypeError as exc:
        if "unexpected keyword argument 'pre_stat'" in str(exc):
            return fn(path)
        raise


def _call_template_cache_schedule(
    cache: Any, path: str, pre_stat: tuple[str, int, int] | None
) -> None:
    if pre_stat is None:
        cache.schedule_refresh([path])
        return
    try:
        cache.schedule_refresh([path], pre_stats={str(path): pre_stat})
    except TypeError as exc:
        if "unexpected keyword argument 'pre_stats'" in str(exc):
            cache.schedule_refresh([path])
        else:
            raise


def _effective_model_caps(
    app: Any,
    model: Any,
    *,
    pre_stat: tuple[str, int, int] | None = None,
    file_exists: bool = True,
) -> tuple[list[str], bool | None]:
    """Return ``(capabilities, tools_supported)`` without blocking on disk/GGUF reads."""
    if getattr(model, "engine", "") == "bline":
        rt = getattr(app.state, "router", None)
        return model_capabilities(model, runtime_caps=_bline_runtime_caps(rt, model)), None
    recipe = getattr(model, "recipe", None) or {}
    if recipe.get("embedding") or recipe.get("reranking"):
        return model_capabilities(model), False
    if getattr(model, "engine", "llama_cpp") != "llama_cpp":
        return model_capabilities(model), None
    rt = getattr(app.state, "router", None)
    srv = getattr(rt, "_servers", {}).get(model.name) if rt is not None else None
    rt_caps = (
        getattr(srv, "runtime_caps", None)
        if srv and getattr(srv, "is_running", False) and getattr(srv, "ready", False)
        else None
    )
    if not isinstance(rt_caps, dict):
        rt_caps = None
    cache = getattr(app.state, "template_caps", None)
    tpl_caps = (
        _call_template_cache_get(cache.get_cached, model.path, pre_stat)
        if file_exists and cache is not None and hasattr(cache, "get_cached")
        else None
    )
    if file_exists and tpl_caps is None and (
        rt_caps is None or "tools" not in rt_caps or "thinking" not in rt_caps
    ):
        if cache is not None and hasattr(cache, "schedule_refresh"):
            _call_template_cache_schedule(cache, model.path, pre_stat)
    caps = model_capabilities(model, runtime_caps=rt_caps, template_caps=tpl_caps)
    if "tools" in caps:
        tools_supported: bool | None = True
    elif (rt_caps is not None and rt_caps.get("tools") is False) or (
        tpl_caps is not None and tpl_caps[0] is False
    ):
        tools_supported = False
    else:
        tools_supported = None
    return caps, tools_supported


def _effective_thinking_mode(
    app: Any,
    model: Any,
    *,
    pre_stat: tuple[str, int, int] | None = None,
    file_exists: bool = True,
) -> str | None:
    """Return cached ``thinking_mode`` without blocking on disk/GGUF reads."""
    recipe = getattr(model, "recipe", None) or {}
    if recipe.get("embedding") or recipe.get("reranking"):
        return "none"
    if getattr(model, "engine", "llama_cpp") != "llama_cpp":
        return None
    if not file_exists:
        return None
    cache = getattr(app.state, "template_caps", None)
    if cache is None or not hasattr(cache, "get_cached_thinking_mode"):
        return None
    mode = _call_template_cache_get(cache.get_cached_thinking_mode, model.path, pre_stat)
    if mode is None and hasattr(cache, "schedule_refresh"):
        _call_template_cache_schedule(cache, model.path, pre_stat)
    return mode


async def _resolve_thinking_mode(app: Any, model: Any) -> str | None:
    """Resolve ``thinking_mode`` for explicit Ollama ``think`` calls, reading/caching off-loop on miss."""
    recipe = getattr(model, "recipe", None) or {}
    if recipe.get("embedding") or recipe.get("reranking"):
        return "none"
    if getattr(model, "engine", "llama_cpp") != "llama_cpp":
        return None
    cache = getattr(app.state, "template_caps", None)
    if cache is not None and hasattr(cache, "get_cached_thinking_mode"):
        cached = cache.get_cached_thinking_mode(model.path)
        if cached is not None:
            return cached

    from arc_llama.gguf_meta import (
        detect_template_capabilities,
        detect_thinking_mode,
        read_chat_template_checked,
    )
    from arc_llama.template_caps import stat_key as template_stat_key

    def _read_and_record() -> str | None:
        pre_stat = template_stat_key(model.path)
        ok, tpl = read_chat_template_checked(model.path)
        if not ok:
            return None
        caps = detect_template_capabilities(tpl)
        detected = detect_thinking_mode(tpl)
        if cache is not None and hasattr(cache, "record"):
            cache.record(model.path, caps, pre_stat=pre_stat, thinking_mode=detected)
        return detected

    return await asyncio.to_thread(_read_and_record)


def _check_local_capabilities(
    rt: Router, model_query: str, body: dict[str, Any], target_path: str
) -> bool:
    """Validate local model capabilities before loading; return True if B-Line image sanitization is needed."""
    cfg = getattr(rt, "cfg", None)
    model = cfg.find_model(model_query) if cfg is not None and model_query else None
    if model is None:
        return False
    is_bline = getattr(model, "engine", "") == "bline"
    caps = model_capabilities(model, runtime_caps=_bline_runtime_caps(rt, model) if is_bline else None)
    if target_path == "/v1/embeddings" and is_bline:
        raise HTTPException(status_code=400, detail=f"{model.name} runs on B-Line, which has no embeddings.")
    if target_path == "/v1/embeddings" and "embedding" not in caps:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model.name!r} is not an embedding model. Set embedding = true in its "
                "recipe, or choose an embedding model."
            ),
        )
    if target_path in ("/v1/chat/completions", "/v1/completions", "/v1/responses") and "chat" not in caps:
        role_label = "reranker" if "rerank" in caps else "embedding"
        article = "a" if role_label == "reranker" else "an"
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model.name!r} is {article} {role_label} model and does not support chat or "
                "text completions."
            ),
        )
    if is_bline and bline_runtime.endless_schema(body):
        raise HTTPException(
            status_code=400, detail="A tool or answer format in this request only refers back to itself, so it can't be used."
        )
    if target_path == "/v1/rerank" and "rerank" not in caps:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model.name!r} is not a reranker. Set reranking = true in its "
                "recipe, or choose a reranker model."
            ),
        )
    if is_bline:
        if target_path == "/v1/chat/completions":
            try:
                has_bline_images = bline_runtime.check_bline_media_policy(body)
            except bline_runtime.BLineMediaError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if has_bline_images:
                if _effective_vision_supported(rt, model) is False:
                    raise HTTPException(
                        status_code=400,
                        detail=bline_runtime.bline_vision_disabled_message(model),
                    )
                return True
        return False
    if target_path == "/v1/chat/completions" and request_has_images(body) and "vision" not in caps:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model {model.name!r} cannot read images: it has no vision projector "
                "(mmproj). Choose a vision-language model, or set mmproj in its recipe."
            ),
        )
    return False


async def _client_left(request: Request) -> None:
    # The body has been read, so the only news left is that the client hung up.
    while (await request.receive())["type"] != "http.disconnect":
        await asyncio.sleep(0)


async def _load_model(rt: Router, model_query: str) -> tuple[Any, Any]:
    """Load a model for one request. Cancelling the request doesn't stop a load that has begun.

    An app that gives up on a slow load and tries again then finds the model
    further along instead of starting over. The request keeps its place until the
    load is over, so nothing else takes the card halfway. A load that is still
    waiting its turn is dropped: it would push out the running model for nobody.
    """
    load = asyncio.create_task(rt.ensure_active(model_query, acquire=True))
    try:
        await asyncio.wait({load})  # unlike a plain await, this never cancels the load
    except asyncio.CancelledError:
        model = rt.cfg.find_model(model_query)
        if model is None or model.name not in rt._loading_futures:
            load.cancel()
        await asyncio.wait({load})
        if not load.cancelled() and load.exception() is None:
            rt.release_model(load.result()[0].name)
        raise
    return load.result()


async def _drop(work: asyncio.Task[Response]) -> None:
    """Cancel a request. That closes its connection to the engine, which stops writing."""
    with anyio.CancelScope(shield=True):
        work.cancel()
        await asyncio.wait({work})
        if not work.cancelled() and work.exception() is None:
            # It got its answer just before the cancel.
            response = work.result()
            if isinstance(response, StreamingResponse) and response.background is not None:
                await response.background()


async def _errors_in_one_piece(answer: Awaitable[Response]) -> Response:
    """Turn an engine's error into one JSON object with a message, however the engine sent it."""
    response = await answer
    if response.status_code < 400:
        return response
    if isinstance(response, StreamingResponse):
        from arc_llama.messages_api import _close_response

        raw = b""
        try:
            async for chunk in response.body_iterator:
                raw += chunk.encode() if isinstance(chunk, str) else bytes(chunk)
                if len(raw) > 1_048_576:
                    break
        finally:
            await _close_response(response)
    else:
        raw = bytes(response.body)
    text = raw.decode("utf-8", "replace").strip()
    if text.startswith("data:"):
        text = text[5:].split("\n\n")[0].strip()
    try:
        body = json.loads(text)
    except ValueError:
        body = None
    reason = (body.get("error") or body.get("detail")) if isinstance(body, dict) else text
    if not isinstance(reason, dict):
        if not isinstance(reason, str) or not reason or "\ufffd" in reason:
            reason = f"The model's engine answered with error {response.status_code} and no reason."
        body = _openai_error(response.status_code, reason[:2000])
    headers = _strip_response_headers(dict(response.headers))
    headers.pop("content-type", None)
    return JSONResponse(body, status_code=response.status_code, headers=headers)


def _started_early(work: asyncio.Task[Response]) -> StreamingResponse:
    """Start answering before there is an answer. The status is out by then, so errors go inside."""

    async def answer() -> AsyncGenerator[bytes, None]:
        yield keep_alive.COMMENT
        await asyncio.wait({work})
        try:
            response = work.result()
        except HTTPException as exc:
            error = _openai_error(exc.status_code, str(exc.detail))
        except Exception:
            log.exception("a request failed after its answer had started")
            error = _openai_error(500, "Something went wrong inside Arc Llama. The reason is in its log.")
        else:
            if isinstance(response, StreamingResponse):
                async for chunk in response.body_iterator:
                    yield chunk  # type: ignore[misc]
                return
            error = json.loads(bytes(response.body))
        yield b"data: " + json.dumps(error).encode() + b"\n\n"

    return _LocalStreamingResponse(
        answer(),
        headers={"cache-control": "no-cache"},
        media_type="text/event-stream",
        background=BackgroundTask(_drop, work),
    )


async def _proxy_post(request: Request, target_path: str, streaming_ok: bool = True) -> Response:
    """Answer an inference request, and drop it as soon as its client leaves.

    A stream that stays quiet gets a comment line now and then, because some apps hang up on silence.
    """
    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes) if body_bytes else {}
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}") from e
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    if not isinstance(body.get("model", ""), str):
        raise HTTPException(status_code=400, detail="model must be a string")
    if "stream" in body and not isinstance(body["stream"], bool):
        raise HTTPException(status_code=400, detail="stream must be a boolean")
    if "return_progress" in body and not isinstance(body["return_progress"], bool):
        raise HTTPException(status_code=400, detail="return_progress must be a boolean")
    work = asyncio.create_task(
        _errors_in_one_piece(_forward(request, body, body_bytes, target_path, streaming_ok))
    )
    left = asyncio.create_task(_client_left(request))
    path = request.scope["path"]
    # Ollama apps read every line as JSON, so there is nothing to send while they wait.
    comments_ok = streaming_ok and body.get("stream") and not path.startswith("/api/")
    patience = keep_alive.KEEP_ALIVE_SECONDS if comments_ok else None
    response: Response | None = None
    try:
        await asyncio.wait({work, left}, timeout=patience, return_when=asyncio.FIRST_COMPLETED)
        if left.done() and not work.done():
            raise HTTPException(status_code=499, detail="The client disconnected.")
        response = work.result() if work.done() else _started_early(work)
        if (
            comments_ok
            and path != "/v1/messages"  # sends Anthropic's pings instead, see messages_api
            and isinstance(response, StreamingResponse)
            and response.headers.get("content-type", "").startswith("text/event-stream")
        ):
            response.body_iterator = keep_alive.with_keep_alive(response.body_iterator)  # type: ignore[arg-type]
        return response
    finally:
        left.cancel()
        if response is None:
            await _drop(work)


def _add_reasoning_content(obj: dict[str, Any]) -> bool:
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    changed = False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        for key in ("message", "delta"):
            part = choice.get(key)
            if not isinstance(part, dict):
                continue
            reasoning = part.get("reasoning")
            if isinstance(reasoning, str) and reasoning and part.get("reasoning_content") in (None, ""):
                part["reasoning_content"] = reasoning
                changed = True
    return changed


def _is_progress_only_chunk(obj: dict[str, Any]) -> bool:
    """True when an SSE chunk (with prompt_progress removed) carries no client payload."""
    if "error" in obj or obj.get("usage") or obj.get("timings"):
        return False
    choices = obj.get("choices")
    if choices is None or choices == []:
        return True
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            return False
        if choice.get("finish_reason") is not None:
            return False
        if choice.get("text") or choice.get("logprobs"):
            return False
        delta = choice.get("delta")
        if delta is not None:
            if not isinstance(delta, dict):
                return False
            if any(k != "role" and v not in (None, "") for k, v in delta.items()):
                return False
    return True


def _strip_prompt_progress_bytes(raw: bytes) -> bytes:
    if b'"prompt_progress"' not in raw and b"\\u" not in raw:
        return raw
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw
    if not isinstance(obj, dict) or "prompt_progress" not in obj:
        return raw
    obj.pop("prompt_progress", None)
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _normalize_reasoning_bytes(raw: bytes) -> bytes:
    if b'"reasoning"' not in raw and b"\\u" not in raw:
        return raw
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw
    if not isinstance(obj, dict) or not _add_reasoning_content(obj):
        return raw
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


class _ReasoningSSELineNormalizer:
    """Event-buffered SSE byte filter for reasoning mirroring and prompt_progress stripping."""

    def __init__(
        self,
        *,
        normalize_reasoning: bool = True,
        strip_prompt_progress: bool = False,
        max_event_bytes: int = 1024 * 1024,
    ) -> None:
        self._buf = b""
        self._event_lines: list[tuple[bytes, bytes]] = []
        self._event_bytes = 0
        self._event_overflow = False
        self._normalize_reasoning = normalize_reasoning
        self._strip_prompt_progress = strip_prompt_progress
        self._max_event_bytes = max_event_bytes

    def _raw_event(self, blank_ending: bytes) -> bytes:
        out = b"".join(body + ending for body, ending in self._event_lines) + blank_ending
        self._event_lines.clear()
        self._event_bytes = 0
        return out

    def _flush_event(self, blank_ending: bytes) -> bytes:
        if not self._event_lines:
            return blank_ending
        lines = self._event_lines
        data_indices = [i for i, (body, _) in enumerate(lines) if body.startswith(b"data:")]
        if not data_indices:
            if (
                (self._strip_prompt_progress or self._normalize_reasoning)
                and not any(
                    body.startswith((b":", b"event:", b"id:", b"retry:"))
                    for body, _ in lines
                )
            ):
                raw = b"".join(body + ending for body, ending in lines)
                stripped = raw.strip()
                if stripped.startswith(b"{") and stripped.endswith(b"}"):
                    updated = raw
                    if self._strip_prompt_progress:
                        updated = _strip_prompt_progress_bytes(updated)
                    if self._normalize_reasoning:
                        updated = _normalize_reasoning_bytes(updated)
                    if updated is not raw:
                        self._event_lines.clear()
                        self._event_bytes = 0
                        return updated + blank_ending
            return self._raw_event(blank_ending)
        payload = b"\n".join(lines[i][0][5:].lstrip() for i in data_indices)
        if payload.strip() == b"[DONE]":
            return self._raw_event(blank_ending)
        check_progress = self._strip_prompt_progress and (
            b'"prompt_progress"' in payload or b"\\u" in payload
        )
        check_reasoning = self._normalize_reasoning and (
            b'"reasoning"' in payload or b"\\u" in payload
        )
        if not check_progress and not check_reasoning:
            return self._raw_event(blank_ending)
        try:
            obj = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            return self._raw_event(blank_ending)
        if not isinstance(obj, dict):
            return self._raw_event(blank_ending)
        changed = False
        if check_progress and "prompt_progress" in obj:
            obj.pop("prompt_progress", None)
            changed = True
            if _is_progress_only_chunk(obj):
                self._event_lines.clear()
                self._event_bytes = 0
                return b""
        if check_reasoning and _add_reasoning_content(obj):
            changed = True
        if not changed:
            return self._raw_event(blank_ending)
        first_data = data_indices[0]
        data_set = set(data_indices)
        data_ending = lines[data_indices[-1]][1]
        rebuilt: list[bytes] = []
        encoded = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + data_ending
        for i, (body, ending) in enumerate(lines):
            if i == first_data:
                rebuilt.append(encoded)
            elif i not in data_set:
                rebuilt.append(body + ending)
        rebuilt.append(blank_ending)
        self._event_lines.clear()
        self._event_bytes = 0
        return b"".join(rebuilt)

    def _process_line(self, body: bytes, ending: bytes) -> bytes:
        if body == b"":
            if self._event_overflow:
                self._event_overflow = False
                return ending
            return self._flush_event(ending)
        if self._event_overflow:
            return body + ending
        size = len(body) + len(ending)
        if self._event_bytes + size > self._max_event_bytes:
            prefix = self._raw_event(b"")
            self._event_overflow = True
            return prefix + body + ending
        self._event_lines.append((body, ending))
        self._event_bytes += size
        return b""

    def feed(self, chunk: bytes) -> bytes:
        self._buf += chunk
        out: list[bytes] = []
        pos = 0
        length = len(self._buf)
        while pos < length:
            n_pos = self._buf.find(b"\n", pos)
            r_pos = self._buf.find(b"\r", pos)
            if n_pos < 0 and r_pos < 0:
                break
            if r_pos >= 0 and (n_pos < 0 or r_pos < n_pos):
                if r_pos == length - 1:
                    break
                if self._buf[r_pos + 1 : r_pos + 2] == b"\n":
                    body = self._buf[pos:r_pos]
                    ending = b"\r\n"
                    pos = r_pos + 2
                else:
                    body = self._buf[pos:r_pos]
                    ending = b"\r"
                    pos = r_pos + 1
            else:
                body = self._buf[pos:n_pos]
                ending = b"\n"
                pos = n_pos + 1
            emitted = self._process_line(body, ending)
            if emitted:
                out.append(emitted)
        self._buf = self._buf[pos:]
        return b"".join(out)

    def flush(self) -> bytes:
        out: list[bytes] = []
        if self._buf:
            rem = self._buf
            self._buf = b""
            if rem.endswith(b"\r"):
                emitted = self._process_line(rem[:-1], b"\r")
            else:
                emitted = self._process_line(rem, b"")
            if emitted:
                out.append(emitted)
        if self._event_lines:
            tail = self._flush_event(b"")
            if tail:
                out.append(tail)
        self._event_overflow = False
        return b"".join(out)


async def _forward(
    request: Request, body: dict[str, Any], body_bytes: bytes, target_path: str, streaming_ok: bool
) -> Response:
    rt: Router = request.app.state.router
    mgr: UpstreamManager = request.app.state.upstream_mgr
    model_query = body.get("model", "")
    want_progress = target_path == "/v1/chat/completions" and bool(body.get("return_progress"))
    if target_path != "/v1/chat/completions" and "return_progress" in body:
        body = {k: v for k, v in body.items() if k != "return_progress"}
        body_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    # Prefer exact local model names/aliases over linked upstreams; avoid letting
    # Config.find_model's substring matching hijack an exact upstream model id.
    local_exact = _find_local_exact(rt, model_query) if model_query else None
    upstream_model = None
    if local_exact is None:
        # Ensure the model list cache is warm before looking up the model id; otherwise
        # the very first chat request after startup can incorrectly 404 an upstream
        # model until /v1/models has been queried.
        await mgr.models()
        upstream_model = mgr.find_model(model_query)
        if (
            upstream_model is None
            and model_query
            and rt.cfg.upstreams
            and rt.cfg.find_model(model_query) is None
        ):
            await mgr.refresh()  # it may be new there; ask before saying it doesn't exist
            upstream_model = mgr.find_model(model_query)
    if upstream_model is not None:
        forward_bytes = (
            json.dumps({**body, "model": upstream_model.id}).encode("utf-8")
            if upstream_model.id != model_query
            else body_bytes
        )
        policy = request.app.state.cfg.server
        first_timeout = policy.inference_first_response_seconds
        idle_timeout = policy.inference_stream_idle_seconds
        first_deadline = time.monotonic() + first_timeout if first_timeout else None
        upstream_label = upstream_model.upstream_name or upstream_model.upstream_url
        try:
            upstream_client, upstream_resp = await asyncio.wait_for(
                mgr.proxy(
                    upstream_model,
                    target_path,
                    forward_bytes,
                    {"Content-Type": "application/json"},
                    streaming_ok=streaming_ok,
                ),
                first_timeout or None,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as e:
            raise HTTPException(
                status_code=504,
                detail=f"Upstream server {upstream_label!r} did not respond in time.",
            ) from e
        except Exception as e:
            err = str(e)
            api_key = getattr(upstream_model, "api_key", "")
            if api_key:
                err = err.replace(api_key, "[REDACTED]")
            raise HTTPException(status_code=502, detail=f"Upstream error: {err}") from e
        want_stream = streaming_ok and bool(body.get("stream"))
        if want_stream:
            released = False

            async def close_upstream() -> None:
                """Close response then client, exactly once.

                The BackgroundTask alone was not enough: Starlette only runs
                it when streaming the body returned normally, so an upstream
                that dies mid-generation skipped it and leaked both the
                response's connection and the client's pool. The generator's
                finally covers that path; the task settles a late finalize.
                """
                nonlocal released
                if released:
                    return
                released = True
                try:
                    await upstream_resp.aclose()
                except Exception:
                    log.debug("upstream proxy: response close failed", exc_info=True)
                try:
                    await upstream_client.aclose()
                except Exception:
                    log.debug("upstream proxy: client close failed", exc_info=True)

            normalizer = (
                _ReasoningSSELineNormalizer(
                    normalize_reasoning=True, strip_prompt_progress=not want_progress
                )
                if upstream_resp.status_code < 400 and target_path != "/v1/responses"
                else None
            )

            async def upstream_body_iter():
                try:
                    iterator = _iter_sse_body(upstream_resp).__aiter__()
                    first = True
                    while True:
                        if first:
                            timeout = (
                                max(0.001, first_deadline - time.monotonic())
                                if first_deadline is not None
                                else None
                            )
                        else:
                            timeout = idle_timeout or None
                        try:
                            chunk = await asyncio.wait_for(iterator.__anext__(), timeout)
                        except StopAsyncIteration:
                            break
                        first = False
                        if normalizer is not None:
                            out = normalizer.feed(chunk)
                            if out:
                                yield out
                        else:
                            yield chunk
                    if normalizer is not None:
                        tail = normalizer.flush()
                        if tail:
                            yield tail
                except (asyncio.TimeoutError, httpx.HTTPError):
                    error = {
                        "error": {
                            "message": "Upstream response was interrupted or timed out. Retry to continue.",
                            "type": "server_error",
                            "code": "upstream_interrupted",
                        }
                    }
                    yield ("data: " + json.dumps(error) + "\n\n").encode()
                finally:
                    await close_upstream()

            return StreamingResponse(
                upstream_body_iter(),
                status_code=upstream_resp.status_code,
                headers=_strip_response_headers(dict(upstream_resp.headers)),
                media_type=upstream_resp.headers.get("content-type", "text/event-stream"),
                background=BackgroundTask(close_upstream),
            )
        try:
            content = await asyncio.wait_for(upstream_resp.aread(), first_timeout or None)
        except (asyncio.TimeoutError, httpx.TimeoutException) as e:
            raise HTTPException(
                status_code=504,
                detail=f"Upstream server {upstream_label!r} did not finish responding in time.",
            ) from e
        except httpx.HTTPError as e:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream server {upstream_label!r} disconnected before finishing.",
            ) from e
        finally:
            try:
                await upstream_resp.aclose()
            finally:
                await upstream_client.aclose()
        if upstream_resp.status_code < 400 and target_path != "/v1/responses":
            if not want_progress:
                content = _strip_prompt_progress_bytes(content)
            content = _normalize_reasoning_bytes(content)
        return Response(
            content=content,
            status_code=upstream_resp.status_code,
            headers=_strip_response_headers(dict(upstream_resp.headers)),
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    # Reject requests a local model cannot serve before loading it, so a
    # mistaken request never evicts a working model just to fail.
    needs_bline_image_sanitize = _check_local_capabilities(rt, model_query, body, target_path)
    if needs_bline_image_sanitize:
        try:
            body = await asyncio.wait_for(
                asyncio.to_thread(
                    bline_runtime.sanitize_bline_images, body, timeout_seconds=5.0
                ),
                timeout=6.0,
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=400, detail="Image took too long to process for B-Line."
            ) from exc
        except bline_runtime.BLineMediaError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Local model — router manages llama-server lifecycle. The in-flight count
    # spans the ENTIRE request lifetime from here until the forwarded response
    # (including a streamed body consumed after this handler returns) is done,
    # because that whole window is time the request is using the GPU. The
    # auto-tuner's abort hook keys off this counter; if it drops to zero while
    # generation is still running, a sweep will restart the backend out from
    # under the user.
    request_entered_at = time.monotonic()
    resources = getattr(request.app.state, "resources", None)
    lease_context = (
        resources.acquire("local-inference", exclusive=False) if resources is not None else None
    )
    if lease_context is not None:
        await lease_context.__aenter__()
    rt.inflight += 1
    tuner = getattr(request.app.state, "tuner", None)
    if tuner is not None and BENCHMARK_HEADER not in request.headers:
        # Latch the abort: a short chat can start and finish inside one tune
        # measurement (the baseline is the longest), so inflight is back to
        # zero by the time the sweep checks it.
        tuner.abort_sweep()
    streaming_response_started = False
    resolved_at: float | None = None
    # Set once the request has resolved to a local model, so the router can
    # answer "is this specific model still serving?" — which _evict_for and
    # rebuild_model need to drain an incumbent instead of killing its
    # generation mid-stream. The global counter cannot answer that: the
    # evicting request itself holds it too. The acquisition itself happens
    # inside ensure_active, atomically with the readiness check.
    acquired_model: str | None = None
    try:
        try:
            model, srv = await _load_model(rt, model_query)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model_query!r}") from None
        except StartupFailureError as e:
            # Detailed command/log diagnostics are available only on the
            # authenticated admin load route, not the public inference API.
            return JSONResponse(status_code=e.http_status, content=e.to_dict())
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        acquired_model = model.name
        # Queue timing: how long this request waited before it even resolved
        # to a model (router lock, eviction drain, cold start join).
        resolved_at = time.monotonic()
        try:
            rt.timings.record_queue_wait(resolved_at - request_entered_at, model.name)
        except Exception:  # noqa: BLE001 - metrics must never break serving
            log.debug("queue-timing record failed", exc_info=True)
        # Tell the background tuner this model was actually used by a real request.
        # Upstream models do not reach this point, so only local models can become
        # auto-tune candidates.
        tuner = getattr(request.app.state, "tuner", None)
        if tuner is not None:
            tuner.bump_use(model.name)
        def _is_non_chat() -> bool:
            recipe = model.recipe or {}
            extra = [str(flag).split("=", 1)[0] for flag in (recipe.get("extra_flags") or ())]
            return bool(
                recipe.get("embedding")
                or recipe.get("reranking")
                or any(f in ("--embedding", "--embeddings", "--reranking", "--rerank") for f in extra)
                or "embedding" in target_path
                or "rerank" in target_path
            )

        def _mark_suspect(reason: str) -> None:
            if _is_non_chat():
                return
            srv.suspect_reason = reason

        def _clear_after_success() -> None:
            if _is_non_chat():
                return
            srv.suspect_reason = None
            srv.first_load_after_runtime_change = False
            watchdog = getattr(rt, "watchdog", None)
            if watchdog is not None and hasattr(watchdog, "clear_restart_notice"):
                watchdog.clear_restart_notice(model.name)

        def _bline_clamped_max_tokens(error_bytes: bytes) -> int | None:
            try:
                data = json.loads(error_bytes)
                msg = (
                    (data.get("error") or {}).get("message")
                    if isinstance(data, dict) and isinstance(data.get("error"), dict)
                    else data.get("detail") if isinstance(data, dict) else ""
                )
                text = msg if isinstance(msg, str) else ""
            except (ValueError, TypeError):
                text = error_bytes.decode("utf-8", errors="replace")
            if not text:
                text = error_bytes.decode("utf-8", errors="replace")
            m = re.search(
                r"maximum context length is (\d+) tokens\..*?requested (\d+) output tokens and your prompt contains (\d+) input tokens",
                text,
                re.IGNORECASE | re.DOTALL,
            )
            if m:
                max_len, requested, prompt_len = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                room = max_len - prompt_len
                if room <= 0:
                    return None
                raw_cap = body.get("max_tokens")
                if raw_cap is None:
                    raw_cap = body.get("max_completion_tokens")
                cap = raw_cap if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) else requested
                return room if room < cap else None
            m_lim = re.search(
                r"max_tokens (\d+) is over the server limit of (\d+) tokens",
                text,
                re.IGNORECASE,
            )
            if m_lim:
                requested, limit = int(m_lim.group(1)), int(m_lim.group(2))
                return limit if limit >= 1 and limit < requested else None
            return None

        def _with_clamped_max_tokens(limit: int) -> dict[str, Any]:
            updated = dict(body)
            changed = False
            for key in ("max_tokens", "max_completion_tokens"):
                val = updated.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > limit:
                    updated[key] = limit
                    changed = True
            if not changed and updated.get("max_tokens") is None and updated.get("max_completion_tokens") is None:
                updated["max_tokens"] = limit
            return updated

        target_url = f"{srv.plan.backend_url}{target_path}"
        want_stream = streaming_ok and bool(body.get("stream"))
        if model.engine == "bline":
            # B-Line answers 404 to anything but its own served name.
            body = {**body, "model": model.name}
        body_bytes = _local_request_body(body, target_path)
        fwd_headers = {"Content-Type": "application/json"}
        auth_token = getattr(srv.plan, "auth_token", None)
        if auth_token:
            fwd_headers["Authorization"] = f"Bearer {auth_token}"

        policy = request.app.state.cfg.server
        first_timeout = policy.inference_first_response_seconds
        if want_stream:
            idle_timeout = policy.inference_stream_idle_seconds
            first_deadline = time.monotonic() + first_timeout if first_timeout else None
            from arc_llama.http_client import async_http_client

            client = async_http_client(
                timeout=httpx.Timeout(None, connect=10.0), httpx_module=httpx
            )
            try:
                req = client.build_request(
                    "POST",
                    target_url,
                    content=body_bytes,
                    headers=fwd_headers,
                )
                upstream = await asyncio.wait_for(
                    client.send(req, stream=True), first_timeout or None
                )
                if model.engine == "bline" and upstream.status_code == 400:
                    try:
                        err_bytes = await asyncio.wait_for(upstream.aread(), first_timeout or None)
                    except BaseException:
                        await upstream.aclose()
                        raise
                    clamped = _bline_clamped_max_tokens(err_bytes)
                    if clamped is not None:
                        await upstream.aclose()
                        body = _with_clamped_max_tokens(clamped)
                        body_bytes = _local_request_body(body, target_path)
                        req = client.build_request(
                            "POST",
                            target_url,
                            content=body_bytes,
                            headers=fwd_headers,
                        )
                        upstream = await asyncio.wait_for(
                            client.send(req, stream=True), first_timeout or None
                        )
                    else:
                        resp_headers = _strip_response_headers(dict(upstream.headers))
                        media = upstream.headers.get("content-type", "application/json")
                        await upstream.aclose()
                        await client.aclose()
                        return Response(
                            content=err_bytes,
                            status_code=400,
                            headers=resp_headers,
                            media_type=media,
                        )
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                _mark_suspect("timeout before first byte")
                await client.aclose()
                raise HTTPException(
                    status_code=504,
                    detail="The model did not respond in time. Retry, or increase server.inference_first_response_seconds for long prefills.",
                ) from exc
            except httpx.HTTPError as exc:
                await client.aclose()
                raise HTTPException(
                    status_code=502,
                    detail="The model backend disconnected before responding. Retry the request.",
                ) from exc
            except BaseException:
                # Nothing was handed to Starlette, so streaming_response_started
                # stays False and the outer finally does the decrement. Close the
                # client here or it leaks: no response owns it yet.
                await client.aclose()
                raise

            released = False

            async def _release() -> None:
                """End the in-flight window: close upstream, close the client,
                drop the counter. Safe to call more than once.

                Relying on the BackgroundTask alone was not enough. Starlette
                only reaches ``await self.background()`` if streaming the body
                returned normally, so anything that makes stream_response raise
                (an upstream that dies mid-generation is the realistic one)
                skips it entirely and the counter is never decremented. Because
                autotune._tick() returns early whenever inflight > 0, a single
                leak silently disables background tuning for the rest of the
                process lifetime.
                """
                nonlocal released
                if released:
                    return
                released = True

                # Keep admission through connection cleanup. Shield normal
                # ASGI cancellation, and settle bookkeeping even if close fails.
                with anyio.CancelScope(shield=True):
                    try:
                        try:
                            await upstream.aclose()
                        finally:
                            await client.aclose()
                    except Exception:
                        log.debug("streaming proxy: connection cleanup failed", exc_info=True)
                    finally:
                        rt.inflight -= 1
                        if acquired_model is not None:
                            rt.release_model(acquired_model)
                        rt.last_activity = time.time()
                        if lease_context is not None:
                            await lease_context.__aexit__(None, None, None)

            observer = StreamMetricsObserver()
            ttft_recorded = False
            local_normalizer = (
                _ReasoningSSELineNormalizer(
                    normalize_reasoning=(model.engine != "llama_cpp"),
                    strip_prompt_progress=not want_progress,
                )
                if target_path != "/v1/responses"
                and upstream.status_code < 400
                and (model.engine != "llama_cpp" or not want_progress)
                else None
            )

            async def body_iter():
                nonlocal ttft_recorded
                timings = getattr(rt, "timings", None)
                try:
                    require_done = (
                        target_path != "/v1/responses"
                        and upstream.status_code < 400
                        and "text/event-stream" in upstream.headers.get("content-type", "")
                    )
                    iterator = _iter_sse_body(upstream, require_done=require_done).__aiter__()
                    first = True
                    while True:
                        if first:
                            timeout = (
                                max(0.001, first_deadline - time.monotonic())
                                if first_deadline is not None
                                else None
                            )
                        else:
                            timeout = idle_timeout or None
                        try:
                            chunk = await asyncio.wait_for(iterator.__anext__(), timeout)
                        except StopAsyncIteration:
                            break
                        first = False
                        if timings is not None and upstream.status_code < 400:
                            try:
                                observer.feed(chunk, time.monotonic())
                                if not ttft_recorded and observer.first_token_at is not None:
                                    timings.record_ttft(
                                        model.name, observer.first_token_at - request_entered_at
                                    )
                                    ttft_recorded = True
                            except Exception:
                                log.debug("stream metrics observation failed", exc_info=True)
                        # Forward llama.cpp bytes untouched when prompt progress is allowed;
                        # normalize reasoning on non-llama_cpp engines and strip unrequested
                        # prompt_progress.
                        if local_normalizer is not None:
                            out = local_normalizer.feed(chunk)
                            if out:
                                yield out
                        else:
                            yield chunk
                    if local_normalizer is not None:
                        tail = local_normalizer.flush()
                        if tail:
                            yield tail
                    if upstream.status_code < 400:
                        _clear_after_success()
                    if timings is not None:
                        if observer.generation_tok_s is not None:
                            timings.record_generation_tok_s(model.name, observer.generation_tok_s)
                        else:
                            est_rate = observer.estimated_generation_rate()
                            if est_rate is not None and hasattr(timings, "record_generation_tok_s_estimated"):
                                observer.generation_tok_s_estimated = True
                                timings.record_generation_tok_s_estimated(model.name, est_rate)
                except (asyncio.TimeoutError, httpx.HTTPError):
                    _mark_suspect("stream stalled or disconnected")
                    error = {
                        "error": {
                            "message": "Generation was interrupted. The model stalled or disconnected; retry to continue.",
                            "type": "server_error",
                            "code": "inference_interrupted",
                        }
                    }
                    yield ("data: " + json.dumps(error) + "\n\n").encode()
                finally:
                    await _release()

            if upstream.status_code >= 500:
                _mark_suspect(f"backend returned HTTP {upstream.status_code}")
            streaming_response_started = True
            return _LocalStreamingResponse(
                body_iter(),
                status_code=upstream.status_code,
                headers=_strip_response_headers(dict(upstream.headers)),
                media_type=upstream.headers.get("content-type", "text/event-stream"),
                # Kept as a second path so a disconnect that finalizes the
                # generator late still settles promptly. _release is idempotent.
                background=BackgroundTask(_release),
            )
        from arc_llama.http_client import async_http_client

        try:
            async with async_http_client(
                timeout=httpx.Timeout(None, connect=10.0), httpx_module=httpx
            ) as client:
                r = await asyncio.wait_for(
                    client.post(target_url, content=body_bytes, headers=fwd_headers), first_timeout or None
                )
                if model.engine == "bline" and r.status_code == 400:
                    clamped = _bline_clamped_max_tokens(r.content)
                    if clamped is not None:
                        body = _with_clamped_max_tokens(clamped)
                        body_bytes = _local_request_body(body, target_path)
                        r = await asyncio.wait_for(
                            client.post(target_url, content=body_bytes, headers=fwd_headers),
                            first_timeout or None,
                        )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            _mark_suspect("timeout waiting for reply")
            raise HTTPException(
                status_code=504,
                detail=f"The answer wasn't finished after {first_timeout:g} seconds. Ask for a shorter one, turn on "
                "streaming, or raise server.inference_first_response_seconds (0 means no limit).",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail="The model backend disconnected before answering. Retry the request."
            ) from exc
        timings = getattr(rt, "timings", None)
        if timings is not None and r.status_code < 400:
            try:
                rate = generation_rate(json.loads(r.content))
                if rate is not None:
                    timings.record_generation_tok_s(model.name, rate)
            except (ValueError, TypeError, OverflowError):
                pass
        if r.status_code >= 500:
            _mark_suspect(f"backend returned HTTP {r.status_code}")
        elif r.status_code < 400:
            _clear_after_success()
        resp_content = r.content
        if r.status_code < 400 and target_path != "/v1/responses":
            if not want_progress:
                resp_content = _strip_prompt_progress_bytes(resp_content)
            if model.engine != "llama_cpp":
                resp_content = _normalize_reasoning_bytes(resp_content)
        return Response(
            content=resp_content,
            status_code=r.status_code,
            headers=_strip_response_headers(dict(r.headers)),
            media_type=r.headers.get("content-type", "application/json"),
        )
    finally:
        # Every non-streaming exit — success, failed load, forward error, client
        # gone — decrements here. The streaming path hands the decrement to
        # _release above, which runs after the body is consumed.
        if not streaming_response_started:
            rt.inflight -= 1
            if acquired_model is not None:
                rt.release_model(acquired_model)
            if lease_context is not None:
                await lease_context.__aexit__(None, None, None)
