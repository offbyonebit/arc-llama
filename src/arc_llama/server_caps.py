"""Probe a llama-server binary for CLI capabilities.

llama.cpp's flag surface moves fast and arc-llama can't assume the user's
binary matches the Docker image's pin. The one incompatibility that actually
breaks launches today is `--flash-attn`:

  * old builds (pre ~b6300, Sep 2025): boolean flag, default *off* —
    `-fa on` is a parse error.
  * new builds: `-fa {on,off,auto}`, default *auto* — bare `-fa` is a
    parse error.

We run `llama-server --help` once (no model loaded, returns immediately) and
sniff the help text. Results are cached per (path, mtime) so config reloads
and repeated launches don't re-exec. Some SYCL builds still initialize enough
runtime during help to abort when no GPU is visible, so a non-zero help exit is
treated like any other failed probe.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from arc_llama.platform_checks import sycl_runtime_error_hint

log = logging.getLogger("arc_llama.server_caps")

_HELP_TIMEOUT_S = 10


@dataclass(frozen=True)
class ServerCaps:
    """What the probed llama-server binary understands."""

    supports_flash_attn: bool = True
    flash_attn_takes_value: bool = True
    """True: `-fa {on,off,auto}` (new style). False: boolean `-fa` (old style)."""
    probed: bool = False
    """False when the probe failed and these are optimistic defaults."""
    probe_error: str = ""
    supports_speculative: bool = False
    """Whether this binary exposes llama.cpp's ``--spec-type`` interface."""
    supports_draft_model: bool = False
    supports_ngram: bool = False
    supports_mtp: bool = False
    supports_draft_confidence: bool = False
    supports_load_mode: bool = False
    """Whether this binary takes ``--load-mode`` (newer builds).

    Current llama.cpp removed ``--no-mmap``/``--mlock``/``--mmap`` in favor of
    ``--load-mode {auto,none,mmap,mlock,mmap+mlock,dio}``; the old flags are a
    hard parse error there, so launches must use the new one when it exists."""
    supports_mmproj: bool = False
    """Whether this binary accepts ``--mmproj`` for vision-language models."""
    supports_reranking: bool = False
    """Whether this binary can serve ``/v1/rerank`` (``--reranking``)."""
    supports_tensor_split: bool = False
    """Whether this binary accepts ``--tensor-split`` / ``--split-mode``."""
    supports_reasoning_off: bool = False
    """Whether this binary accepts ``--reasoning on|off|auto``."""
    supports_verbosity: bool = False
    supports_cache_ram: bool = False
    supports_ctx_checkpoints: bool = False
    """Whether this binary accepts ``-lv N`` (log verbosity)."""
    supports_reasoning_budget: bool = False
    supports_positive_reasoning_budget: bool = False
    supports_cors_origins: bool = False
    """Whether this binary accepts ``--cors-origins`` (who may call it from a browser)."""


def format_speculation_capability(caps: ServerCaps) -> str:
    """Format the actionable speculative-decoding capability result."""
    if not caps.probed:
        return "unknown (could not run llama-server --help)"
    if not caps.supports_speculative:
        return "unavailable (missing --spec-type)"
    return (
        "available "
        f"(draft-model: {'yes' if caps.supports_draft_model else 'no'}, "
        f"n-gram: {'yes' if caps.supports_ngram else 'no'})"
    )


#: Assumed when the probe can't run (missing binary, timeout). Modern syntax
#: is the safe guess: `-fa auto` is also that style's default, so worst case
#: on an unprobeable old binary we only emit flags the user explicitly set.
DEFAULT_CAPS = ServerCaps(
    supports_speculative=True,
    supports_draft_model=True,
    supports_ngram=True,
    supports_load_mode=True,
    supports_mmproj=True,
    supports_reranking=True,
    supports_tensor_split=True,
    supports_reasoning_off=True,
    supports_verbosity=True,
    supports_cache_ram=True,
    supports_ctx_checkpoints=True,
    supports_reasoning_budget=True,
    supports_positive_reasoning_budget=True,
)

_cache: dict[tuple[str, float, tuple[tuple[str, str], ...]], ServerCaps] = {}


def _parse_help(help_text: str) -> ServerCaps:
    budget = re.search(r"--reasoning-budget(?:\s|$)", help_text) is not None
    legacy_budget = "currently only one of: -1 for unrestricted thinking budget, or 0 to disable thinking" in " ".join(help_text.split())
    features = {
        "probed": True,
        "supports_speculative": "--spec-type" in help_text,
        "supports_draft_model": "--spec-draft-model" in help_text,
        "supports_mtp": "draft-mtp" in help_text and "--spec-type" in help_text,
        "supports_draft_confidence": "--spec-draft-p-min" in help_text,
        "supports_ngram": "ngram" in help_text.lower() and "--spec-type" in help_text,
        "supports_load_mode": "--load-mode" in help_text,
        "supports_mmproj": "--mmproj" in help_text,
        "supports_reranking": "--rerank" in help_text,
        "supports_tensor_split": "--tensor-split" in help_text,
        "supports_reasoning_off": "--reasoning [on|off|auto]" in help_text,
        "supports_verbosity": "--verbosity" in help_text,
        "supports_cache_ram": "--cache-ram" in help_text,
        "supports_cors_origins": "--cors-origins" in help_text,
        "supports_ctx_checkpoints": "--ctx-checkpoints" in help_text,
        "supports_reasoning_budget": budget,
        "supports_positive_reasoning_budget": budget and not legacy_budget,
    }
    idx = help_text.find("--flash-attn")
    if idx < 0:
        return ServerCaps(probe_error="", supports_flash_attn=False, flash_attn_takes_value=False, **features)
    # New-style help reads: "-fa, --flash-attn FA  set Flash Attention use
    # ('on', 'off', or 'auto', default: 'auto')". Old-style: "-fa, --flash-attn
    # enable Flash Attention (default: disabled)". 'auto' in the option's help
    # window is the discriminator.
    window = help_text[idx : idx + 240]
    takes_value = "auto" in window
    return ServerCaps(probe_error="", supports_flash_attn=True, flash_attn_takes_value=takes_value, **features)


def _env_with_oneapi(
    env: dict[str, str] | None, *, force: bool = False, oneapi_setvars: str | None = None
) -> dict[str, str] | None:
    """*env* (or the process environment) with oneAPI's setvars applied, or None if that cannot help.

    A configured ``paths.oneapi_setvars`` wins over discovery, as it does at launch.
    """
    from arc_llama.platform_checks import (
        oneapi_runtime_env_needed,
        oneapi_setvars_path,
        source_setvars,
    )

    configured = Path(oneapi_setvars).expanduser() if oneapi_setvars else None
    if configured is not None and not configured.exists():
        configured = None
    if not force and configured is None and not oneapi_runtime_env_needed():
        return None
    setvars = configured or oneapi_setvars_path()
    sourced = (source_setvars(setvars, force=True) if force else source_setvars(setvars)) if setvars is not None else {}
    if not sourced:
        return None
    return {**(env if env is not None else os.environ), **sourced}


def probe_server_caps(
    llama_server: str,
    *,
    env: dict[str, str] | None = None,
    oneapi_setvars: str | None = None,
    overrides: dict[str, str] | None = None,
) -> ServerCaps:
    """Return the capabilities of the given llama-server binary, cached.

    *oneapi_setvars* is the configured ``paths.oneapi_setvars``; a failed probe retries with it.
    """
    llama_server = shutil.which(llama_server, path=env.get("PATH", "") if env is not None else None) or str(Path(llama_server).expanduser())
    env_key = (tuple(sorted(env.items())) if env is not None else ()) + ((("", oneapi_setvars),) if oneapi_setvars else ())
    try:
        mtime = Path(llama_server).stat().st_mtime
    except OSError:
        # A missing configured path cannot be executable.  Avoid handing it
        # to subprocess.run: besides being needless work, an ENOENT probe
        # inside asyncio.to_thread can leave the executor task stuck on some
        # Python/platform combinations.  Cache the optimistic fallback under
        # mtime 0, matching the old failed-probe semantics.
        key = (llama_server, 0.0, env_key)
        hit = _cache.get(key)
        if hit is not None:
            return hit
        _cache[key] = DEFAULT_CAPS
        log.warning(
            "could not probe %s (file does not exist); assuming modern flag syntax", llama_server
        )
        return DEFAULT_CAPS
    key = (llama_server, mtime, env_key)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    from arc_llama.config import apply_llama_config_env

    probe_env = apply_llama_config_env(
        dict(env) if env is not None else os.environ.copy(), overrides=overrides
    )
    try:
        proc = subprocess.run(
            [llama_server, "--help"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HELP_TIMEOUT_S,
            env=probe_env,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        symbol_error = sycl_runtime_error_hint(output)
        if proc.returncode != 0 and (symbol_error or "error while loading shared libraries" in output):
            # A SYCL build started outside a oneAPI shell; launches source setvars, so the probe must too.
            oneapi_env = _env_with_oneapi(probe_env, force=bool(symbol_error), oneapi_setvars=oneapi_setvars)
            if oneapi_env is not None:
                apply_llama_config_env(oneapi_env, overrides=overrides)
                proc = subprocess.run(
                    [llama_server, "--help"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=_HELP_TIMEOUT_S,
                    env=oneapi_env,
                )
        if proc.returncode == 0:
            caps = _parse_help(proc.stdout + proc.stderr)
        else:
            error = (proc.stderr or "") + (proc.stdout or "")
            output_lines = error.strip().splitlines()
            hint = sycl_runtime_error_hint(error)
            detail = f": {hint or output_lines[-1]}" if hint or output_lines else ""
            log.warning(
                "%s --help exited with code %s%s; assuming modern flag syntax",
                llama_server,
                proc.returncode,
                detail,
            )
            caps = replace(DEFAULT_CAPS, probe_error=error) if hint else DEFAULT_CAPS
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("could not probe %s (%s); assuming modern flag syntax", llama_server, e)
        caps = DEFAULT_CAPS
    _cache[key] = caps
    return caps
