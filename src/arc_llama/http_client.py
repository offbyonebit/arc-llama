"""Helpers for HTTP clients that should bypass proxies for loopback addresses."""

from __future__ import annotations

import ipaddress
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

LOCAL_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "::1")


def is_local_url(url: Any) -> bool:
    """Return True when *url* points to a loopback or wildcard local address."""
    try:
        host = (urlsplit(str(url)).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    if not host:
        return False
    if host in {"localhost", "0.0.0.0", "::"} or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        return mapped.is_loopback or mapped.is_unspecified
    return ip.is_loopback or ip.is_unspecified


def should_trust_env(url: str | None) -> bool:
    """Return whether httpx should honor proxy environment settings for *url*.

    ``None`` denotes an explicit local-only client and always bypasses proxies.
    """
    if url is None:
        return False
    return not is_local_url(url)


def async_http_client(
    url: str | None = None,
    *,
    base_url: str | None = None,
    httpx_module: Any = None,
    **kwargs: Any,
) -> httpx.AsyncClient:
    """Build an ``httpx.AsyncClient`` that skips environment proxies for loopback URLs."""
    target = base_url if base_url is not None else url
    if base_url is not None:
        kwargs["base_url"] = base_url
    kwargs.setdefault("trust_env", should_trust_env(target))
    mod = httpx if httpx_module is None else httpx_module
    return mod.AsyncClient(**kwargs)


def sync_http_client(
    url: str | None = None,
    *,
    base_url: str | None = None,
    httpx_module: Any = None,
    **kwargs: Any,
) -> httpx.Client:
    """Build an ``httpx.Client`` that skips environment proxies for loopback URLs."""
    target = base_url if base_url is not None else url
    if base_url is not None:
        kwargs["base_url"] = base_url
    kwargs.setdefault("trust_env", should_trust_env(target))
    mod = httpx if httpx_module is None else httpx_module
    return mod.Client(**kwargs)


def with_local_no_proxy(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of *env* with loopback hosts added to ``NO_PROXY``."""
    merged = dict(env)
    items: list[str] = []
    seen: set[str] = set()
    for key in ("NO_PROXY", "no_proxy"):
        for raw in merged.get(key, "").split(","):
            entry = raw.strip()
            if entry and entry.lower() not in seen:
                items.append(entry)
                seen.add(entry.lower())
    for host in LOCAL_NO_PROXY_HOSTS:
        if host.lower() not in seen:
            items.append(host)
            seen.add(host.lower())
    value = ",".join(items)
    if sys.platform == "win32":
        merged.pop("no_proxy", None)
        merged["NO_PROXY"] = value
    else:
        merged["NO_PROXY"] = value
        merged["no_proxy"] = value
    return merged
