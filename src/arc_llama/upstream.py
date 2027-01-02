"""Upstream OpenAI-compatible endpoint manager.

Fetches and caches model lists from configured upstreams so they appear
alongside local models in /v1/models and can be proxied transparently.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from arc_llama.config import UpstreamConfig

log = logging.getLogger("arc_llama.upstream")

UPSTREAM_CACHE_TTL = 30.0  # seconds


@dataclass
class UpstreamModel:
    """A model discovered on an upstream endpoint."""

    id: str
    upstream_name: str
    upstream_url: str
    metadata: dict[str, Any] = field(default_factory=dict)
    api_key: str = field(default="", repr=False)
    offline: bool = False


class UpstreamManager:
    """Periodically fetches /v1/models from upstreams and caches results."""

    def __init__(self, upstreams: list[UpstreamConfig]):
        self._upstreams = upstreams
        self._cache: dict[str, list[UpstreamModel]] = {}
        self._last_fetch: dict[str, float] = {}  # last good one, for the status page
        self._last_try: dict[str, float] = {}
        self._offline: set[str] = set()
        self._last_error: dict[str, str] = {}
        self._tries: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()

    async def models(self) -> list[UpstreamModel]:
        """Return the cached union of all upstream model lists.

        Only the first try after start is waited for. Later ones run in the
        background, so an upstream that is switched off holds nobody up.
        """
        await self._refresh(older_than=UPSTREAM_CACHE_TTL, wait=False)

        # Return the cached union under the lock so we don't race with _fetch_one
        async with self._lock:
            result: list[UpstreamModel] = []
            for u in self._upstreams:
                result.extend(self._cache.get(u.label, []))
            return result

    async def refresh(self) -> None:
        """Ask every upstream again, unless that just happened, and wait for the answers."""
        await self._refresh(older_than=2.0, wait=True)

    async def _refresh(self, *, older_than: float, wait: bool) -> None:
        waiting: list[asyncio.Task[None]] = []
        for u in self._upstreams:
            last = self._last_try.get(u.label)
            task = self._tries.get(u.label)
            if task is None and (last is None or time.monotonic() - last > older_than):
                task = self._tries[u.label] = asyncio.create_task(self._try(u))
            if task is not None and (wait or last is None):
                waiting.append(task)
        if waiting:
            await asyncio.wait(waiting)  # a caller that gives up doesn't end the try

    async def _try(self, upstream: UpstreamConfig) -> None:
        try:
            await self._fetch_one(upstream)
        except Exception:
            log.exception("upstream %s sent a model list that can't be read", upstream.label)
        finally:
            self._last_try[upstream.label] = time.monotonic()
            self._tries.pop(upstream.label, None)

    async def close(self) -> None:
        tasks = list(self._tries.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks)

    async def _fetch_one(self, upstream: UpstreamConfig) -> None:
        url = f"{upstream.url}/v1/models"
        try:
            from arc_llama.http_client import async_http_client

            async with async_http_client(url, timeout=5.0) as client:
                if upstream.api_key:
                    r = await client.get(url, headers={"Authorization": f"Bearer {upstream.api_key}"})
                else:
                    r = await client.get(url)
                r.raise_for_status()
                data = r.json()
        except Exception as e:
            err = str(e)
            if upstream.api_key:
                err = err.replace(upstream.api_key, "[REDACTED]")
            log.warning("upstream %s (%s) fetch failed: %s", upstream.label, upstream.url, err)
            async with self._lock:
                self._offline.add(upstream.label)
                self._last_error[upstream.label] = err
                for model in self._cache.get(upstream.label, []):
                    model.offline = True
            # Don't overwrite existing cache on transient failure
            return

        raw_models = data.get("data", []) if isinstance(data, dict) else []
        parsed: list[UpstreamModel] = []
        for m in raw_models:
            if not isinstance(m, dict):
                continue
            model_id = m.get("id", "")
            if not model_id:
                continue
            parsed.append(
                UpstreamModel(
                    id=model_id,
                    upstream_name=upstream.name,
                    upstream_url=upstream.url,
                    metadata=m.get("metadata") or {},
                    api_key=upstream.api_key,
                    offline=False,
                )
            )

        async with self._lock:
            self._cache[upstream.label] = parsed
            self._last_fetch[upstream.label] = time.monotonic()
            self._offline.discard(upstream.label)
            self._last_error.pop(upstream.label, None)
            log.debug("upstream %s refreshed: %d models", upstream.label, len(parsed))

    def find_model(self, model_id: str) -> UpstreamModel | None:
        """Look up a model id (or ``name@server`` on clash) in the cached upstream lists."""
        for u in self._upstreams:
            for m in self._cache.get(u.label, []):
                if m.id == model_id:
                    return m
        if "@" in model_id:
            base_id, server_label = model_id.rsplit("@", 1)
            for u in self._upstreams:
                if server_label and u.label == server_label:
                    for m in self._cache.get(u.label, []):
                        if m.id == base_id:
                            return m
        return None

    async def proxy(
        self,
        upstream: UpstreamModel,
        path: str,
        body: bytes,
        headers: dict[str, str],
        streaming_ok: bool = True,
    ) -> tuple[httpx.AsyncClient, httpx.Response]:
        """Forward a request to the upstream and return the raw response.

        Returns the client alongside the response: the caller owns both and
        must close them (response first, then client) once the body has been
        consumed or abandoned. Returning the response alone leaked the
        client's connection pool on every proxied call — nothing after the
        return had a reference to close.
        """
        target_url = f"{upstream.upstream_url}{path}"
        from arc_llama.http_client import async_http_client

        fwd_headers = dict(headers)
        api_key = getattr(upstream, "api_key", "")
        if api_key and not any(k.lower() == "authorization" for k in fwd_headers):
            fwd_headers["Authorization"] = f"Bearer {api_key}"

        client = async_http_client(target_url, timeout=httpx.Timeout(None, connect=10.0))
        try:
            req = client.build_request("POST", target_url, content=body, headers=fwd_headers)
            if streaming_ok:
                return client, await client.send(req, stream=True)
            else:
                return client, await client.send(req, stream=False)
        except BaseException:  # also when our own client left
            await client.aclose()
            raise

    def upstreams_status(self) -> list[dict[str, Any]]:
        """Return a snapshot for /admin/status."""
        now = time.monotonic()
        result: list[dict[str, Any]] = []
        for u in self._upstreams:
            models = self._cache.get(u.label, [])
            is_offline = u.label in self._offline
            fetched = self._last_fetch.get(u.label)
            result.append(
                {
                    "name": u.name,
                    "url": u.url,
                    "model_count": len(models),
                    "last_fetch": max(0.0, now - fetched) if fetched is not None else None,
                    "has_api_key": bool(u.api_key),
                    "online": not is_offline,
                    "offline": is_offline,
                }
            )
        return result
