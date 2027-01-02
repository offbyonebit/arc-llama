"""Idle llama-server health checks and bounded, router-owned recovery."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx

from arc_llama.launcher import is_health_response_ok

if TYPE_CHECKING:
    from arc_llama.launcher import LlamaServer
    from arc_llama.router import Router

log = logging.getLogger("arc_llama.watchdog")


_RESTARTED_NOTICE = "The model stopped answering, so it was restarted."


@dataclass
class _Health:
    server: LlamaServer
    failures: int = 0
    pending: bool = False
    attempts: deque[float] = field(default_factory=deque)
    next_attempt: float = 0
    paused: bool = False
    error: str | None = None
    device_lost_streak: int = 0
    device_lost_needs_new_start: bool = False


class ServerWatchdog:
    def __init__(self, router: Router, busy: Callable[[], bool] = lambda: False):
        self.router = router
        self.busy = busy
        self.now = time.monotonic
        self.states: dict[str, _Health] = {}
        self.task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self.router.cfg.server.watchdog and self.task is None:
            self.task = asyncio.create_task(self._run(), name="server-watchdog")

    async def close(self) -> None:
        if self.task is not None:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            self.task = None

    def forget(self, name: str) -> None:
        # Manual stop/rebuild cancels failed recovery; never revive that server.
        self.states.pop(name, None)

    def loaded(self, name: str) -> None:
        state = self.states.get(name)
        if state is not None:
            state.pending = False
            state.failures = 0
            state.device_lost_streak = 0
            state.device_lost_needs_new_start = False
            state.error = None

    def clear_restart_notice(self, name: str) -> None:
        state = self.states.get(name)
        if state is not None and state.error == _RESTARTED_NOTICE:
            state.error = None

    def error(self, name: str) -> str | None:
        state = self.states.get(name)
        return state.error if state is not None else None

    def _busy(self) -> bool:
        rt = self.router
        resources = rt.resources
        return bool(
            rt.inflight or any(rt.model_inflight.values()) or rt._loading_futures
            or self.busy()
            or (resources is not None and (
                resources.exclusive_active
                or resources._exclusive_waiters
                or any(owner != "watchdog" for owner in resources.active_leases)
            ))
        )

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(60)
            try:
                await self.tick()
            except Exception:
                log.exception("watchdog health pass failed")

    async def _healthy(self, srv: LlamaServer) -> bool:
        try:
            auth_token = getattr(srv.plan, "auth_token", None)
            accept_empty = bool(getattr(srv.plan, "accept_empty_health", False))
            headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
            from arc_llama.http_client import async_http_client

            async with async_http_client(timeout=2.0) as client:
                response = (
                    await client.get(srv.plan.health_url, headers=headers)
                    if headers
                    else await client.get(srv.plan.health_url)
                )
                return is_health_response_ok(response, accept_empty_health=accept_empty)
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def _probe_chat(self, name: str, srv: LlamaServer) -> bool:
        """Send one tiny chat request to catch a hung or device-lost server whose /health stays ok."""
        backend_url = getattr(srv.plan, "backend_url", "")
        if not backend_url:
            return False
        auth_token = getattr(srv.plan, "auth_token", None)
        headers = {"Content-Type": "application/json"}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        payload = {
            "model": name,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": False,
        }
        from arc_llama.http_client import async_http_client

        try:
            async with async_http_client(timeout=60.0) as client:
                response = await client.post(
                    f"{backend_url}/v1/chat/completions",
                    json=payload,
                    headers=headers,
                )
            if response.status_code >= 500:
                return False
            if response.status_code >= 400:
                log.warning(
                    "watchdog: live chat probe for %s answered HTTP %d; not restarting",
                    name,
                    response.status_code,
                )
                return True
            return bool(response.content)
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def tick(self) -> None:
        rt = self.router
        if not rt.cfg.server.watchdog or self._busy():
            return
        for name, srv in list(rt._servers.items()):
            state = self.states.get(name)
            if state is None or state.server is not srv:
                if not srv.ready:
                    continue
                state = self.states[name] = _Health(srv)
            if state.paused or (not srv.ready and not state.pending):
                continue
            if state.pending and any(n != name for n in rt.running_models()):
                continue
            suspect_reason = getattr(srv, "suspect_reason", None)
            suspect_restart = False
            # The probe can yield to a new request, manual stop or rebuild.
            if srv.is_running and not state.pending:
                healthy = await self._healthy(srv)
            else:
                healthy = False
            if (
                self._busy() or rt._servers.get(name) is not srv
                or self.states.get(name) is not state
                or name in rt._stopping
                or (not srv.ready and not state.pending)
            ):
                continue
            if healthy and suspect_reason:
                # Skip suspect probe during the first load after a runtime change (kernels may compile for minutes).
                correctness = getattr(rt, "correctness", None)
                if getattr(srv, "first_load_after_runtime_change", False) or (
                    correctness is not None and correctness.is_pending(name)
                ):
                    state.failures = 0
                    continue
                if self.now() < state.next_attempt:
                    continue
                probe_ok = await self._probe_chat(name, srv)
                if (
                    self._busy() or rt._servers.get(name) is not srv
                    or self.states.get(name) is not state
                    or name in rt._stopping
                    or (not srv.ready and not state.pending)
                ):
                    continue
                if probe_ok:
                    if getattr(srv, "suspect_reason", None) == suspect_reason:
                        srv.suspect_reason = None
                    state.failures = 0
                    if state.error != _RESTARTED_NOTICE:
                        state.error = None
                    continue
                healthy = False
                suspect_restart = True
                log.warning("watchdog: %s failed live chat probe (%s); restarting", name, suspect_reason)
            if healthy:
                state.failures = 0
                if state.error != _RESTARTED_NOTICE:
                    state.error = None
                continue
            state.failures += 1
            if srv.is_running and not state.pending and not suspect_restart and state.failures < 3:
                continue
            if self.now() < state.next_attempt:
                continue
            resources = rt.resources
            scope = resources.acquire("watchdog", exclusive=False) if resources else nullcontext()
            async with scope:
                async with rt._lock:
                    # No await between this last busy check and marking teardown.
                    if (
                        self._busy() or rt._servers.get(name) is not srv
                        or self.states.get(name) is not state
                        or name in rt._stopping
                        or (not srv.ready and not state.pending)
                        or (state.pending and any(n != name for n in rt.running_models()))
                    ):
                        continue
                    model_cfg = rt.cfg.find_model(name)
                    is_bline = bool(
                        (model_cfg is not None and model_cfg.engine == "bline")
                        or getattr(getattr(srv, "plan", None), "container", None)
                    )
                    if is_bline and hasattr(srv, "run_log"):
                        from arc_llama.bline_runtime import (
                            bline_device_lost_line,
                            bline_device_lost_message,
                        )

                        log_text = await asyncio.to_thread(srv.run_log)
                        if (
                            self._busy() or rt._servers.get(name) is not srv
                            or self.states.get(name) is not state
                            or name in rt._stopping
                            or (not srv.ready and not state.pending)
                            or (state.pending and any(n != name for n in rt.running_models()))
                        ):
                            continue
                        lost_line = (
                            bline_device_lost_line(log_text)
                            if isinstance(log_text, str)
                            else None
                        )
                        if lost_line is not None:
                            if not state.device_lost_needs_new_start:
                                state.device_lost_streak += 1
                                state.device_lost_needs_new_start = True
                                if state.device_lost_streak >= 2:
                                    stop_failed = False
                                    rt._stopping.add(name)
                                    try:
                                        await srv.astop()
                                    except Exception:
                                        stop_failed = True
                                        log.exception("watchdog: failed stopping %s after DEVICE_LOST", name)
                                    finally:
                                        rt._stopping.discard(name)
                                    if not stop_failed:
                                        rt.metrics["stops"] += 1
                                    state.paused = True
                                    state.pending = False
                                    err = bline_device_lost_message(
                                        name, stopped_after=state.device_lost_streak
                                    )
                                    if stop_failed:
                                        err += " Stopping the container also failed; check docker ps."
                                    state.error = err
                                    rt.metrics["last_error"] = state.error
                                    log.error("%s", state.error)
                                    continue
                                log.warning("%s", bline_device_lost_message(name))
                        else:
                            state.device_lost_streak = 0
                            state.device_lost_needs_new_start = False
                    elif is_bline:
                        state.device_lost_streak = 0
                        state.device_lost_needs_new_start = False
                    now = self.now()
                    while state.attempts and state.attempts[0] <= now - 3600:
                        state.attempts.popleft()
                    if len(state.attempts) >= 3:
                        state.paused = True
                        state.error = (
                            f"Watchdog stopped automatic recovery for {name}: three restarts "
                            "within an hour. Check the model log, then stop and load it manually."
                        )
                        rt.metrics["last_error"] = state.error
                        log.error("%s", state.error)
                        continue
                    state.attempts.append(now)
                    state.next_attempt = now + 60 * (2 ** (len(state.attempts) - 1))
                    state.pending = True
                    rt._stopping.add(name)
                    log.warning("watchdog: %s unhealthy; restarting llama-server", name)
                    started = False
                    try:
                        await srv.astop()
                        rt.metrics["stops"] += 1
                        await rt.recheck_bline(srv)
                        started = True
                        srv.start(log_dir=rt.log_dir)
                        state.device_lost_needs_new_start = False
                        if not await srv.wait_ready(rt.cfg.server.model_load_seconds):
                            raise RuntimeError("llama-server did not become healthy")
                        model_cfg = rt.cfg.find_model(name)
                        if (
                            model_cfg is not None
                            and model_cfg.engine == "bline"
                            and hasattr(srv, "probe_engine_build")
                        ):
                            await srv.probe_engine_build()
                            probed_mods = getattr(srv, "bline_modalities", None)
                            bline_caps = getattr(rt, "bline_caps", None)
                            if probed_mods is not None and bline_caps is not None:
                                await asyncio.to_thread(
                                    bline_caps.record,
                                    rt.cfg,
                                    model_cfg,
                                    probed_mods,
                                    engine_build=getattr(srv, "engine_build", None),
                                )
                        rt.metrics["loads"] += 1
                        rt.metrics["last_load_at"] = time.time()
                        rt.metrics["last_error"] = None
                        srv.suspect_reason = None
                        state.pending = False
                        state.failures = 0
                        state.error = _RESTARTED_NOTICE if suspect_restart else None
                        rt._emit("model_loaded", model=name, reason="watchdog")
                    except Exception as exc:
                        rt.metrics["load_errors"] += 1
                        state.error = f"Watchdog recovery failed for {name}: {exc}"
                        rt.metrics["last_error"] = state.error
                        log.exception("%s", state.error)
                        if started:
                            try:
                                await srv.astop()
                            except Exception:
                                log.exception("watchdog: failed to stop %s after recovery failure", name)
                    finally:
                        rt._stopping.discard(name)
