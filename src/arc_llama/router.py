"""Model swap policy.

The router owns the lifecycle of every llama-server subprocess and decides which
one is currently allowed to hold its GPU's VRAM. Two policies are supported:

  * **single_resident** (default): only one model is loaded across *all* GPUs
    at any time — switching models stops the previous one before starting the
    next. This matches conservative thermal/power use.

  * **multi_resident**: models on *different* GPUs can coexist; only models on
    the *same* GPU contend. Models still get loaded on demand and stay up for
    follow-up requests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from arc_llama.bline_runtime import (
    BLineCapabilitiesCache,
    BLineError,
    build_bline_launch_plan,
    docker_answers,
)
from arc_llama.config import Config, GPUConfig, ModelConfig, default_state_dir
from arc_llama.failures import StartupFailureError
from arc_llama.gguf_meta import (
    dflash_draft_kv_bytes,
    estimate_weight_vram_bytes,
    gguf_total_bytes,
    gguf_weight_bytes,
    kv_bytes_f16_at_ctx,
    kv_bytes_per_token_f16,
    max_layer_kv_bytes_f16_per_token,
    mtp_draft_kv_bytes,
    override_tensor_saved_bytes,
    recurrent_state_bytes,
    scan_weight_tensors,
    weight_tensor_table,
)
from arc_llama.gpu_ownership import (
    _pci_slot,
    bline_card_busy_line,
    container_engine_pids,
    describe_busy_gpu_failure,
)
from arc_llama.launcher import (
    LaunchPlan,
    LlamaServer,
    build_plan,
    load_timeout_hint,
    model_backend,
    resolve_split_gpus,
)
from arc_llama.platform_checks import sycl_runtime_error_hint
from arc_llama.preflight import check_bline_files, preflight_launch
from arc_llama.recipes import KVCacheType, estimate_kv_bytes
from arc_llama.runtime_correctness import RuntimeCorrectness

log = logging.getLogger("arc_llama.router")

BACKEND_HOST = "127.0.0.1"
"""Where llama-server backends listen. Always loopback: arc-llama is the only
client, and binding them to ``server.host`` exposed every backend port,
unauthenticated, whenever the router itself was bound to the network."""


def _vram_safety_margin_mb() -> int:
    return 768 if sys.platform == "win32" else 256


# Rough overhead budgets for VRAM estimation (MiB).
_VRAM_COMPUTE_BUFFER_MB = 768
_VRAM_SAFETY_MARGIN_MB = _vram_safety_margin_mb()


def _quantile(sorted_values: list[float], q: float) -> float | None:
    """Nearest-rank quantile over an already-sorted list; None when empty."""
    if not sorted_values:
        return None
    rank = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[rank]


def summarise_seconds(values: list[float]) -> dict[str, float | int | None] | None:
    """Bounded summary of a list of durations in seconds.

    Never invents numbers: returns None when there are no samples. p50/p95
    use nearest-rank over a copy because the source list keeps appending.
    """
    if not values:
        return None
    ordered = sorted(values)
    latest = values[-1]
    return {
        "count": len(ordered),
        "last_s": round(latest, 3),
        "median_s": round(statistics.median(ordered), 3),
        "p95_s": round(_quantile(ordered, 0.95) or 0.0, 3),
    }


class ModelTimings:
    """Bounded, timestamped usage timings per model, measured from real traffic.

    Every list is capped (``_CAP``) so long-lived servers cannot grow metrics
    without bound, and ordered by age — oldest entries drop first. All values
    come from observed requests or loads; nothing is estimated or invented:

    * ``cold_starts``: start-of-load to health-ready for loads that actually
      started a new subprocess (waited warm-ups are not cold starts).
    * ``ttft``: request entry to first generated content, including model wait.
    * ``generation_tok_s``: generation speed reported by llama-server's exact
      ``timings`` block. Absent timings never mix estimates into this bucket.
    * ``generation_tok_s_estimated``: separate wall-clock fallback
      (``usage.completion_tokens / (last_token - first_token)``) for backends
      that omit ``timings``; never written to long-term ``perf_history``.
    * ``model_wait``: router admission, eviction drain and cold-start wait combined.
      This is not a measurement of the backend inference queue.
    """

    _CAP = 64

    def __init__(self, cap: int = _CAP) -> None:
        if cap < 1:
            raise ValueError("metrics sample cap must be positive")
        self.cold_starts: dict[str, list[float]] = {}
        self.ttft: dict[str, list[float]] = {}
        self.generation_tok_s: dict[str, list[float]] = {}
        self.generation_tok_s_estimated: dict[str, list[float]] = {}
        self.queue: list[float] = []
        self.model_wait: dict[str, list[float]] = {}
        self._cap = cap
        # Optional perf_history.PerfHistory; the server attaches one so the
        # same real samples also build a long-term record.
        self.history: Any = None

    def _append(self, store: dict[str, list[float]], name: str, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            return
        if name not in store and len(store) >= 128:
            store.pop(next(iter(store)))
        bucket = store.setdefault(name, [])
        bucket.append(value)
        if len(bucket) > self._cap:
            del bucket[: -self._cap]

    def record_cold_start(self, name: str, seconds: float) -> None:
        self._append(self.cold_starts, name, seconds)

    def record_ttft(self, name: str, seconds: float) -> None:
        self._append(self.ttft, name, seconds)
        if self.history is not None:
            self.history.add(name, "ttft_s", seconds)

    def record_generation_tok_s(self, name: str, tok_per_s: float) -> None:
        self._append(self.generation_tok_s, name, tok_per_s)
        if self.history is not None:
            self.history.add(name, "generation_tok_s", tok_per_s)

    def record_generation_tok_s_estimated(self, name: str, tok_per_s: float) -> None:
        self._append(self.generation_tok_s_estimated, name, tok_per_s)

    def record_queue_wait(self, seconds: float, name: str | None = None) -> None:
        if name is not None:
            self._append(self.model_wait, name, seconds)
        if not math.isfinite(seconds) or seconds < 0:
            return
        self.queue.append(seconds)
        if len(self.queue) > self._cap:
            del self.queue[: len(self.queue) - self._cap]

    def snapshot(self) -> dict[str, Any]:
        """JSON-ready timing summaries.

        Shape: ``{"models": {name: {cold_start, ttft, generation_tok_s}}},
        "queue_wait": {...}}`` with sub-keys present only where real samples
        exist. Never invents values: absent samples mean absent keys.
        """
        per_model: dict[str, Any] = {}
        names = (
            set(self.cold_starts)
            | set(self.ttft)
            | set(self.generation_tok_s)
            | set(self.generation_tok_s_estimated)
            | set(self.model_wait)
        )
        for name in sorted(names):
            entry: dict[str, Any] = {}
            cold = summarise_seconds(self.cold_starts.get(name, []))
            ttft = summarise_seconds(self.ttft.get(name, []))
            gen = self.generation_tok_s.get(name, [])
            gen_est = self.generation_tok_s_estimated.get(name, [])
            if cold:
                entry["cold_start"] = cold
            if ttft:
                entry["ttft"] = ttft
            if gen:
                summary = summarise_seconds(gen)
                assert summary is not None
                entry["generation_tok_s"] = {
                    key.replace("_s", "_tok_s"): value for key, value in summary.items()
                }
            if gen_est:
                est_summary = summarise_seconds(gen_est)
                assert est_summary is not None
                entry["generation_tok_s_estimated"] = {
                    key.replace("_s", "_tok_s"): value for key, value in est_summary.items()
                }
            wait = summarise_seconds(self.model_wait.get(name, []))
            if wait:
                entry["model_wait"] = wait
            if entry:
                per_model[name] = entry
        out: dict[str, Any] = {"models": per_model}
        queue = summarise_seconds(self.queue)
        if queue:
            out["queue_wait"] = queue
        return out


def _kv_f16_bytes_per_token_at_ctx(model: ModelConfig, ctx: int) -> int | None:
    per_token = kv_bytes_per_token_f16(model.path)
    if per_token is not None or ctx <= 0:
        return per_token
    recipe = model.recipe or {}
    n_ubatch = int(recipe.get("ubatch_size") or 512)
    n_seq = max(1, int(recipe.get("parallel") or 1))
    total = kv_bytes_f16_at_ctx(model.path, ctx, n_ubatch, n_seq)
    return (total + ctx - 1) // ctx if total is not None else None


def _model_kv_mb(model: ModelConfig, ctx: int, kv_type: KVCacheType | None = None) -> int:
    """Size the K and V halves independently; a trial KV type overrides both."""
    recipe = model.recipe or {}
    k_type = kv_type if kv_type is not None else KVCacheType(recipe.get("cache_type_k", "f16"))
    v_type = kv_type if kv_type is not None else KVCacheType(recipe.get("cache_type_v", "f16"))
    f16_per_token = _kv_f16_bytes_per_token_at_ctx(model, ctx)
    kv_k = estimate_kv_bytes(ctx, k_type, model.kv_class, f16_per_token)
    kv_v = estimate_kv_bytes(ctx, v_type, model.kv_class, f16_per_token)
    return ((kv_k + kv_v) // 2) // 1_048_576


def _sycl_fa_staging_mb(
    model: ModelConfig,
    recipe: dict[str, Any],
    ctx: int | None = None,
    kv_type: KVCacheType | None = None,
    *,
    backend: str | None = None,
) -> int:
    if backend != "sycl" or recipe.get("flash_attn") == "off":
        return 0
    k_type = kv_type if kv_type is not None else KVCacheType(recipe.get("cache_type_k", "f16"))
    v_type = kv_type if kv_type is not None else KVCacheType(recipe.get("cache_type_v", "f16"))
    if all(kv in (KVCacheType.F16, KVCacheType.F32) for kv in (k_type, v_type)):
        return 0
    per_token = max_layer_kv_bytes_f16_per_token(model.path)
    eff_ctx = ctx if ctx is not None else int(recipe.get("ctx", 8192))
    return eff_ctx * per_token // 1_048_576 if per_token is not None else 0


def guard_vram_mb(cfg: Config, model: ModelConfig, gpu: GPUConfig) -> int | None:
    """VRAM the load guard charges *model* for on *gpu*, or None if unknown."""
    if model.engine == "bline":
        return None
    estimated = _estimate_model_vram_mb(cfg.with_spec_draft(model))
    if estimated is None:
        return None
    return estimated + _sycl_fa_staging_mb(
        model, model.recipe or {}, backend=model_backend(cfg, model, gpu).value
    )


def guard_capacity_mb(cfg: Config, model: ModelConfig, gpu: GPUConfig) -> int:
    """VRAM the load guard allows *model*: every split GPU combined, else *gpu* alone."""
    return sum(g.vram_mb or 0 for g in resolve_split_gpus(cfg, model) or [gpu])


def largest_fitting_ctx(cfg: Config, model: ModelConfig, gpu: GPUConfig, budget_mb: int) -> int | None:
    """Largest ctx, up to the model's own, that the load guard fits in *budget_mb*.

    None when not even 4096 (or the model's own smaller ctx) fits.
    """
    ctx = int((model.recipe or {}).get("ctx", 8192))
    while True:
        need = guard_vram_mb(cfg, replace(model, recipe={**(model.recipe or {}), "ctx": ctx}), gpu)
        if need is None or need <= budget_mb:
            return ctx
        if ctx <= 4096:
            return None
        ctx = (ctx - 1) // 4096 * 4096


def estimate_model_vram_quick_mb(model: ModelConfig, *, backend: str | None = None) -> int | None:
    """Conservative constant-time fit estimate for a launch-plan preview.

    Dense GGUF weight storage is already packed in the representation loaded
    by llama.cpp, so file size plus KV, compute, and safety allocations is a
    useful preview without walking every tensor. MoE/regex offload changes the
    resident weight set and deliberately falls back to the exact estimator.
    The router's admission guard continues to use ``_estimate_model_vram_mb``;
    this helper only removes a multi-second scan from user-facing setup.
    Pass a known backend to include its SYCL flash-attention staging buffer;
    unknown backends leave the base estimate unchanged.
    """
    if model.engine == "bline":
        return None
    recipe = model.recipe or {}
    if recipe.get("n_cpu_moe") or recipe.get("override_tensor"):
        return None
    if not Path(model.path).exists():
        return None
    size = gguf_weight_bytes(model.path)
    mib = 1_048_576
    weight_mb = (size + mib - 1) // mib
    ctx = int(recipe.get("ctx", 8192))
    kv_mb = _model_kv_mb(model, ctx)
    return (
        weight_mb
        + kv_mb
        + mmproj_vram_mb(recipe)
        + _recurrent_state_mb(model)
        + _mtp_draft_kv_mb(model, ctx)
        + _VRAM_COMPUTE_BUFFER_MB
        + _VRAM_SAFETY_MARGIN_MB
        + _sycl_fa_staging_mb(model, recipe, ctx, backend=backend)
    )


# llama.cpp b12243 need_n_rs_seq(): these draft types keep spec-draft-n-max
# (default 3) rollback rows per sequence on top of the live recurrent cell.
_RS_ROLLBACK_SPEC_TYPES = {"draft-mtp", "draft-eagle3", "draft-dflash", "draft-dspark"}


def _recurrent_state_mb(model: ModelConfig) -> int:
    recipe = model.recipe or {}
    parallel = max(1, int(recipe.get("parallel") or 1))
    rollback = 0
    if {t.strip() for t in str(recipe.get("spec_type") or "").split(",")} & _RS_ROLLBACK_SPEC_TYPES:
        n_max = recipe.get("spec_draft_n_max")
        rollback = max(0, int(n_max if n_max is not None else 3))
    rows = parallel * (1 + rollback)
    return (recurrent_state_bytes(model.path, n_seq=rows) or 0) // 1_048_576


def mmproj_vram_mb(recipe: dict[str, Any]) -> int:
    """VRAM held by an offloaded multimodal projector, in MiB (0 if none)."""
    mmproj = recipe.get("mmproj")
    if not mmproj or recipe.get("mmproj_offload") is False:
        return 0
    try:
        size = Path(str(mmproj)).expanduser().stat().st_size
    except OSError:
        return 0
    # Projectors also allocate an image-encoder compute buffer; a quarter of
    # their weight size is a conservative allowance measured on CLIP/SigLIP.
    return int(size * 1.25) // 1_048_576


def _mtp_draft_kv_mb(model: ModelConfig, ctx: int) -> int:
    recipe = model.recipe or {}
    spec_types = {t.strip() for t in str(recipe.get("spec_type") or "").split(",")}
    has_mtp = "draft-mtp" in spec_types
    has_dflash = "draft-dflash" in spec_types
    if not has_mtp and not has_dflash:
        return 0
    draft_model = recipe.get("spec_draft_model")
    path = draft_model or model.path
    # A sidecar draft's weights load on the GPU too unless -ngld 0 keeps them on the host.
    sidecar = draft_model and recipe.get("spec_draft_ngl") != 0
    weights = gguf_total_bytes(path) if sidecar else 0
    if has_mtp:
        kv = mtp_draft_kv_bytes(path, ctx) or 0
    elif draft_model:
        n_ubatch = int(recipe.get("ubatch_size") or 512)
        n_seq = max(1, int(recipe.get("parallel") or 1))
        kv = dflash_draft_kv_bytes(path, ctx, n_ubatch=n_ubatch, n_seq=n_seq) or 0
    else:
        kv = 0
    return (kv + weights) // 1_048_576


def _estimate_model_vram_mb(
    model: ModelConfig,
    *,
    ctx: int | None = None,
    kv_type: KVCacheType | None = None,
    n_cpu_moe: int | None = None,
    override_tensor: list[str] | None = None,
    compute_buffer_mb: int | None = None,
    backend: str | None = None,
) -> int | None:
    """Rough VRAM footprint for one model instance, or None when it cannot
    be estimated.

    Uses GGUF tensor metadata to estimate the decompressed weight footprint,
    which is much closer to reality for heavily quantized files than the raw
    file size. Falls back to file size if the GGUF cannot be read.

    ``ctx`` / ``kv_type`` / ``n_cpu_moe`` / ``override_tensor`` override the
    recipe's values, letting callers ask "would this model fit at context N
    with KV type T and this offload?" — the tuner uses this to prune KV
    candidates that cannot hold the declared workload context and to find
    the minimum feasible expert offload.

    The ``n_cpu_moe`` accounting subtracts the routed-expert tensor bytes of
    the first N layers — exactly what ``--n-cpu-moe N`` keeps on the host —
    so a model that only fits *with* expert offload is no longer refused.
    ``override_tensor`` does the same for the regex patterns it matches.
    When offload is in force but the expert tensor bytes cannot be
    determined, the estimate is None and callers must skip the fit guard
    rather than fall back to counting full weights: that fallback is the bug
    that made offload-configured models unloadable. A wrongly-permitted load
    fails loudly at llama-server startup with a real OOM; a wrongly-refused
    one silently disables the feature.
    """
    path = Path(model.path)
    recipe = model.recipe or {}
    weight_bytes: int | None = None
    # -ot and --n-cpu-moe are alternatives, never both: when patterns are in
    # force the layer count stays 0 so the n_cpu_moe branch below is skipped.
    eff_moe = 0
    eff_ot = override_tensor if override_tensor is not None else recipe.get("override_tensor")
    if eff_ot:
        table = weight_tensor_table(path)
        if table is None:
            log.warning(
                "VRAM estimate for %s unavailable: cannot read tensor table "
                "for override_tensor; skipping the fit guard",
                model.name,
            )
            return None
        try:
            weight_bytes = estimate_weight_vram_bytes(path)
            if weight_bytes is None:
                path.stat()
                weight_bytes = gguf_total_bytes(path)
            weight_bytes -= override_tensor_saved_bytes(table, eff_ot)
        except ValueError as exc:
            log.warning("VRAM estimate for %s unavailable: %s", model.name, exc)
            return None
    elif n_cpu_moe is not None:
        eff_moe = n_cpu_moe
    else:
        eff_moe = int(recipe.get("n_cpu_moe") or 0)
    if eff_moe > 0:
        weight_bytes = estimate_weight_vram_bytes(path, n_cpu_moe=eff_moe)
        if weight_bytes is None:
            log.warning(
                "VRAM estimate for %s unavailable: expert tensor bytes for "
                "--n-cpu-moe %d could not be determined; skipping the fit "
                "guard rather than counting full weights",
                model.name,
                eff_moe,
            )
            return None
    if weight_bytes is None:
        weight_bytes = estimate_weight_vram_bytes(path)
        if weight_bytes is None:
            weight_bytes = gguf_total_bytes(path)
            log.debug(
                "VRAM estimate for %s falling back to file size: %.0f MiB",
                model.name,
                weight_bytes / (1_048_576),
            )
    weight_mb = weight_bytes // (1_048_576)
    eff_ctx = ctx if ctx is not None else int(recipe.get("ctx", 8192))
    kv_mb = _model_kv_mb(model, eff_ctx, kv_type)
    buffer_mb = compute_buffer_mb if compute_buffer_mb is not None else _VRAM_COMPUTE_BUFFER_MB
    return (
        weight_mb + kv_mb + mmproj_vram_mb(recipe) + _recurrent_state_mb(model) + _mtp_draft_kv_mb(model, eff_ctx)
        + buffer_mb + _VRAM_SAFETY_MARGIN_MB
        + _sycl_fa_staging_mb(model, recipe, eff_ctx, kv_type, backend=backend)
    )


_VRAM_ESTIMATE_CACHE_TTL_SECONDS = 120.0


def estimate_model_vram_with_cache(
    model: ModelConfig,
    cache: dict[str, tuple[float, int | None]],
    *,
    ttl_seconds: float = _VRAM_ESTIMATE_CACHE_TTL_SECONDS,
    estimator: Any = _estimate_model_vram_mb,
) -> int | None:
    """Cache ``_estimate_model_vram_mb(model)`` per (path, mtime) within a TTL.

    The admission guard runs on every model switch; admin status now wants the
    same number for UI display. Exact estimation walks the GGUF tensor table
    (seconds on a large file), so a short shared cache keyed by path+mtime
    keeps repeated /admin/status polls cheap without letting a stale value
    survive a file swap.
    """
    try:
        stat = Path(model.path).stat()
        recipe_key = json.dumps(model.recipe or {}, sort_keys=True, default=str)
        key = f"{model.path}:{stat.st_mtime_ns}:{stat.st_size}:{model.kv_class}:{recipe_key}"
        now = time.monotonic()
        hit = cache.get(key)
        if hit is not None and now - hit[0] <= ttl_seconds:
            return hit[1]
        value = estimator(model)
        cache[key] = (now, value)
        # Bounded memory: models are few, but cap the cache anyway in case a
        # path keeps changing mtime.
        if len(cache) > 64:
            for stale_key in sorted(cache, key=lambda k: cache[k][0])[: len(cache) - 64]:
                cache.pop(stale_key, None)
        return value
    except OSError:
        return None


def model_vram_fit_info(
    model: ModelConfig,
    gpu: GPUConfig | None,
    cache: dict[str, tuple[float, int | None]] | None = None,
    cfg: Config | None = None,
) -> dict[str, Any] | None:
    """Admin-status VRAM fit preview for one model on its configured GPU.

    Uses the existing estimators only — no new GGUF parsing — and reports
    ``estimated_mb`` (model footprint), ``headroom_mb`` (VRAM left after the
    load in single-resident mode), ``fit`` (fits/unknown) and a confidence
    label honestly reflecting how the number was derived. Returns None when
    nothing at all can be estimated, so callers omit the block rather than
    render a made-up answer.
    """
    if model.engine == "bline":
        return None  # it fills the card with as much of the model as fits
    if cfg is not None:
        model = cfg.with_spec_draft(model)
    estimated = estimate_model_vram_quick_mb(model)
    confidence: str | None = "estimated_from_file_size"
    if estimated is None:
        if cache is not None:
            estimated = estimate_model_vram_with_cache(model, cache)
        else:
            estimated = _estimate_model_vram_mb(model)
        confidence = "estimated_from_tensor_table" if estimated is not None else None
    if estimated is None:
        return None
    # Cache the backend-neutral base; add staging with the current GPU so a
    # backend change cannot reuse the other backend's staging allowance.
    backend = (model_backend(cfg, model, gpu).value if cfg else gpu.backend) if gpu else None
    estimated += _sycl_fa_staging_mb(model, model.recipe or {}, backend=backend)
    info: dict[str, Any] = {
        "estimated_mb": estimated,
        "confidence": confidence,
    }
    if gpu is None or not gpu.vram_mb:
        info["fit"] = None
        return info
    # Single-resident deployments evict neighbours first, so headroom is
    # simply the card minus this model. In multi-resident mode co-residents
    # share the card; without summing every loaded peer the number would be
    # dishonest, so only single-resident reports a headroom value.
    if getattr(gpu, "enabled", True) is False:
        info["fit"] = False
        info["headroom_mb"] = None
        info["detail"] = "configured GPU is disabled"
        return info
    headroom = gpu.vram_mb - estimated
    info["headroom_mb"] = headroom
    info["fit"] = headroom >= 0
    return info


def min_moe_offload_layers(
    model: ModelConfig,
    vram_mb: int | None,
    *,
    ctx: int | None = None,
    kv_type: KVCacheType | None = None,
    backend: str | None = None,
) -> int | None:
    """Smallest ``--n-cpu-moe`` layer count at which *model* is estimated to fit.

    Returns 0 when the model fits with no offload, the minimal feasible layer
    count otherwise, and the MoE layer count when not even full offload fits
    (the best llama.cpp can do — the fit guard remains the arbiter). Returns
    None when the VRAM budget is unknown or the expert tensor bytes cannot be
    determined, in which case no offload math is possible.

    Costs one GGUF scan: the per-layer expert bytes are read once and every
    candidate N after that is pure arithmetic, using the same weight/KV/
    buffer accounting as ``_estimate_model_vram_mb`` so the registration-time
    suggestion, the load-time guard, and the tuner all agree.
    """
    if not vram_mb:
        return None
    scan = scan_weight_tensors(model.path)
    if scan is None:
        return None
    total_bytes, expert_by_layer = scan
    if not expert_by_layer:
        return None
    recipe = model.recipe or {}
    eff_ctx = ctx if ctx is not None else int(recipe.get("ctx", 8192))
    kv_mb = _model_kv_mb(model, eff_ctx, kv_type)
    fixed_mb = (
        kv_mb
        + mmproj_vram_mb(recipe)
        + _recurrent_state_mb(model)
        + _mtp_draft_kv_mb(model, eff_ctx)
        + _VRAM_COMPUTE_BUFFER_MB
        + _VRAM_SAFETY_MARGIN_MB
    )
    fixed_mb += _sycl_fa_staging_mb(model, recipe, eff_ctx, kv_type, backend=backend)
    n_layers = max(expert_by_layer) + 1
    # Saved bytes grow monotonically with N, so a linear scan from 0 finds
    # the minimum; MoE layer counts are at most ~100 and each step here is
    # arithmetic only (no re-reads).
    saved_bytes = 0
    for n in range(0, n_layers + 1):
        weight_mb = (total_bytes - saved_bytes) // (1_048_576)
        if weight_mb + fixed_mb <= vram_mb:
            return n
        saved_bytes += expert_by_layer.get(n, 0)
    return n_layers


class Router:
    """Owns one LlamaServer per registered model and serialises swaps."""

    def __init__(self, cfg: Config, log_dir: Path | None = None):
        self.cfg = cfg
        self.correctness = RuntimeCorrectness(cfg)
        state_dir = Path(getattr(cfg.paths, "state_dir", None) or default_state_dir()).expanduser()
        self.bline_caps = BLineCapabilitiesCache(state_dir)
        self.log_dir = log_dir
        self.resources: Any = None
        # Optional plugin_api.EventBus; set by the server lifespan.
        self.events: Any = None
        self._servers: dict[str, LlamaServer] = {}  # keyed by model.name
        self._lock = asyncio.Lock()
        self._loading_futures: dict[str, asyncio.Future[tuple[ModelConfig, LlamaServer]]] = {}
        self.metrics: dict[str, Any] = {
            "loads": 0,
            "stops": 0,
            "load_errors": 0,
            "last_load_at": None,
            "last_error": None,
        }
        # Bounded per-model usage timings measured from real traffic; the
        # /admin/metrics endpoint summarises them for observability.
        self.timings = ModelTimings()
        self.last_activity: float = time.time()
        # Requests holding the GPU right now. Owned by server.py's _proxy_post:
        # incremented on request entry, decremented only when the forwarded
        # response (streaming included) has been fully produced.
        self.inflight: int = 0
        # Same window, attributed per model once the request has resolved one.
        # The global counter cannot answer "is THIS model still serving?": the
        # evicting request itself holds it above zero, so waiting on it before
        # an eviction would deadlock. Keyed by name so it survives rebuilds.
        self.model_inflight: dict[str, int] = {}
        # Models whose llama-server is being torn down right now. Set
        # synchronously BEFORE any drain wait begins — while the deciding
        # read of model_inflight is still in the same event-loop segment —
        # so the lock-free fast path in ensure_active can never hand out,
        # prolong, or join a server that is already draining. The previous
        # scheme marked the model only after the bounded drain slept, which
        # let a concurrent arrival acquire and restart the teardown clock.
        self._stopping: set[str] = set()
        self._idle_unloaded: set[str] = set()
        # Loads that a stop or shutdown ended early (see _stop_loading).
        self._load_stopped: set[str] = set()
        from arc_llama.watchdog import ServerWatchdog

        self.watchdog = ServerWatchdog(self)
        self._build_servers()

    def _emit(self, event: str, **payload: Any) -> None:
        bus = self.events
        if bus is not None:
            bus.emit(event, payload)

    def acquire_model(self, name: str) -> None:
        """Count a request as actively using *name*. Called by _proxy_post
        once the request has resolved to a local model."""
        self.model_inflight[name] = self.model_inflight.get(name, 0) + 1

    def release_model(self, name: str) -> None:
        self.last_activity = time.time()
        current = self.model_inflight.get(name, 0)
        if current <= 1:
            self.model_inflight.pop(name, None)
            if current < 1:
                log.warning("release_model(%s) with no matching acquire", name)
        else:
            self.model_inflight[name] = current - 1

    def _build_servers(self) -> None:
        """(Re)build the per-model LlamaServer registry from cfg.

        Idempotent — existing servers (running or not) are preserved by name,
        only new model entries get fresh LlamaServer instances. Use after a
        runtime config mutation (e.g. an admin scan).
        """
        for m in self.cfg.models:
            if m.name in self._servers:
                continue
            gpu = self.cfg.find_gpu(m.gpu_pci_slot)
            if gpu is None:
                log.warning(
                    "model %s references unknown GPU %s; skipping",
                    m.name,
                    m.gpu_pci_slot,
                )
                continue
            try:
                self._add_server(m, gpu)
            except BLineError as exc:
                # Docker missing must not stop the other models from working.
                log.warning("B-Line model %s is unavailable: %s", m.name, exc)

    def _add_server(self, model: ModelConfig, gpu: GPUConfig) -> None:
        if model.engine == "bline":
            plan = build_bline_launch_plan(self.cfg, model, gpu, host=BACKEND_HOST, to_start=False)
        else:
            plan = build_plan(self.cfg, model, gpu, host=BACKEND_HOST)
        self._servers[model.name] = LlamaServer(plan, name=model.name)

    async def recheck_bline(self, srv: LlamaServer) -> None:
        """Ahead of every start: the version may have been updated or withdrawn, and files changed, since the last one."""
        model = self.cfg.find_model(srv.name) if srv.name else None
        gpu = self.cfg.find_gpu(model.gpu_pci_slot) if model is not None else None
        if model is None or gpu is None or model.engine != "bline":
            return
        try:
            plan = build_bline_launch_plan(self.cfg, model, gpu, host=BACKEND_HOST)
        except BLineError as exc:
            raise StartupFailureError(
                "runtime_missing", str(exc), "Fix that, then load the model again.", details={"model": model.name},
            ) from exc
        await asyncio.to_thread(check_bline_files, model, plan)
        srv.plan = plan

    async def _clear_dead_containers(self, target: ModelConfig) -> None:
        """A container can outlive its `docker run`, holding the card and its port. Take those down first."""
        for model in self.cfg.models:
            srv = self._servers.get(model.name)
            if model.engine != "bline" or srv is None or srv.is_running:
                continue
            if srv.process is not None:
                await srv.astop()
            elif model is target:
                await asyncio.to_thread(srv.clear_leftover)

    async def clear_leftovers(self) -> None:
        """Stop B-Line containers that an Arc Llama that died left on the card."""
        if not await asyncio.to_thread(docker_answers):
            return
        for srv in list(self._servers.values()):
            if srv.plan.container:
                await asyncio.to_thread(srv.clear_leftover)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def resolve(self, query: str) -> tuple[ModelConfig, GPUConfig, LlamaServer] | None:
        m = self.cfg.find_model(query)
        if m is None:
            return None
        gpu = self.cfg.find_gpu(m.gpu_pci_slot)
        if gpu is None:
            return None
        srv = self._servers.get(m.name)
        if srv is None:
            return None
        return m, gpu, srv

    def all_models(self) -> list[ModelConfig]:
        return list(self.cfg.models)

    def running_models(self) -> list[str]:
        """Names of models whose llama-server process is alive (snapshot).

        Safe to call without the swap lock: the comprehension contains no
        await and the event loop is single-threaded, so _servers cannot
        change shape while it runs, and is_running is a live subprocess
        probe rather than a cached flag. Anything that changes immediately
        after the return is a policy question for the caller (drain/abort
        hooks), not a stale read.
        """
        return [n for n, s in self._servers.items() if s is not None and s.is_running]

    # ------------------------------------------------------------------
    # Swap
    # ------------------------------------------------------------------

    async def ensure_active(
        self, query: str, *, acquire: bool = False, allow_eviction: bool = True
    ) -> tuple[ModelConfig, LlamaServer]:
        manager = self.resources
        if manager is None:
            return await self._ensure_active(query, acquire=acquire, allow_eviction=allow_eviction)
        async with manager.acquire("model-load", exclusive=False):
            return await self._ensure_active(query, acquire=acquire, allow_eviction=allow_eviction)

    async def _ensure_active(
        self, query: str, *, acquire: bool = False, allow_eviction: bool = True
    ) -> tuple[ModelConfig, LlamaServer]:
        """Make sure the requested model is the resident one (per policy) and
        return its (config, LlamaServer). Caller forwards the request to
        `srv.plan.backend_url`.

        With ``acquire=True`` the returned model is also counted in
        ``model_inflight`` — atomically with the readiness check, because the
        check and the counter bump happen in one synchronous event-loop
        segment. Callers that forward a real request must pass acquire=True
        and later call ``release_model``; without the atomic bump, an
        eviction drain could read a zero count for a model whose request was
        resolved but not yet counted, and stop it out from under the forward.

        Fast-path: if the model is already running *and ready* (its cached
        health state, set by wait_ready — no per-request probing), not being
        torn down, and no eviction is needed, return immediately without
        acquiring the swap lock.

        A request that finds the subprocess alive but not yet ready (a cold
        start takes tens of seconds to bind the port) waits on the shared load
        future instead of forwarding into a closed port, and concurrent
        requests for the same loading model all wait on that one future rather
        than each trying to start a new process.

        This method deliberately does NOT touch ``self.inflight``: the counter
        is owned by the request lifecycle in server.py (`_proxy_post`), which
        increments it on entry and decrements only after the forwarded response
        has been fully produced. Counting here would cover just the (often
        millisecond) swap decision and leave generation — the part that
        actually holds the GPU — invisible to the auto-tuner's abort hook.
        """
        self.last_activity = time.time()
        # Fast-path: already running AND ready → no lock, no eviction, no start.
        # is_running alone is not sufficient: the subprocess is alive for the
        # whole cold start, but the port only accepts connections once
        # wait_ready has passed, which is what `ready` caches. The _stopping
        # check closes the remaining window: an evictor marks the model before
        # the first await of its teardown, so a server on its way down is
        # never handed out from here.
        fast = self.resolve(query)
        if fast is not None:
            target_model, target_gpu, target_srv = fast
            if target_srv.is_running:
                if target_srv.ready and target_model.name not in self._stopping:
                    # Verify policy: if single-resident, we are the one; if multi,
                    # same-GPU contention would have been resolved when we started.
                    if acquire:
                        self.acquire_model(target_model.name)
                    return target_model, target_srv
                # Alive but not healthy yet: a load is in progress. Wait on the
                # starter's shared future (bounded by the starter's wait_ready
                # budget) instead of forwarding into a port that is not
                # listening. Shielded so a cancelled waiter cannot poison the
                # future the starter and other waiters still rely on.
                loading = self._loading_futures.get(target_model.name)
                if loading is not None:
                    loaded_model, loaded_srv = await asyncio.shield(loading)
                    # Re-validate after the await: the model may have been
                    # evicted between the load completing and this waiter
                    # being scheduled. The re-check plus the acquire is again
                    # one synchronous segment, so the result cannot race a
                    # drain's counter read.
                    if (
                        loaded_srv.is_running
                        and loaded_srv.ready
                        and loaded_model.name not in self._stopping
                    ):
                        if acquire:
                            self.acquire_model(loaded_model.name)
                        return loaded_model, loaded_srv
                    # Stale — fall through to the slow path and re-resolve.
                # Running-but-not-ready with no load we can join (should not
                # happen — every start registers a future before spawning).
                # Fall through to the slow path and let it re-wait or restart.

        # Slow path: may need to swap / start. Serialize with the lock.
        async with self._lock:
            # Another task may have finished loading while we waited.
            resolved = self.resolve(query)
            if resolved is None:
                configured = self.cfg.find_model(query)
                gpu = self.cfg.find_gpu(configured.gpu_pci_slot) if configured else None
                if configured is not None and configured.engine == "bline" and gpu is not None:
                    # Docker may have been installed since we started.
                    try:
                        self._add_server(configured, gpu)
                    except BLineError as exc:
                        raise StartupFailureError(
                            "runtime_missing", str(exc), "Fix that, then load the model again.",
                            details={"model": configured.name},
                        ) from exc
                    resolved = self.resolve(query)
            if resolved is None:
                if configured is not None:
                    raise StartupFailureError(
                        "gpu_unavailable",
                        f"Configured GPU is unavailable: {configured.gpu_pci_slot}.",
                        "Assign the model to an available enabled GPU and retry.",
                        details={
                            "model": configured.name,
                            "gpu": configured.gpu_pci_slot,
                        },
                    )
                raise KeyError(f"Unknown model: {query!r}")
            target_model, target_gpu, target_srv = resolved

            # If someone else is already loading this model, wait on them.
            existing_future = self._loading_futures.get(target_model.name)
            if existing_future is not None:
                loaded_model, loaded_srv = await asyncio.shield(existing_future)
                if loaded_srv.is_running and loaded_srv.ready:
                    if acquire:
                        self.acquire_model(loaded_model.name)
                    return loaded_model, loaded_srv

            if (
                target_srv.is_running
                and target_srv.ready
                and target_model.name not in self._stopping
            ):
                if acquire:
                    self.acquire_model(target_model.name)
                return target_model, target_srv

            # An earlier failed/cancelled load may still own a live child.
            # Do not reuse its unready process or start a replacement until
            # cleanup confirms exit. A shutdown failure keeps ownership.
            if target_srv.is_running:
                await target_srv.astop()
            await self._clear_dead_containers(target_model)
            await self.recheck_bline(target_srv)

            # Reject predictable failures before evicting a healthy resident.
            # File and runtime checks are blocking filesystem operations, and
            # the fit estimate may scan GGUF metadata, so keep both off-loop.
            await asyncio.to_thread(
                preflight_launch,
                target_model,
                target_gpu,
                target_srv.plan,
                {
                    proc.pid
                    for srv in self._servers.values()
                    if (proc := getattr(srv, "process", None)) is not None
                }
                | await asyncio.to_thread(
                    container_engine_pids,
                    {m.port for m in self.cfg.models if m.engine == "bline" and m.name in self.running_models()},
                ),
            )
            # Configuration-only/test routes often use missing or tiny
            # placeholder GGUFs.  Keep those fast paths inline; malformed
            # metadata readers can otherwise strand an executor worker while
            # this admission check waits for it. Real model files remain
            # off-loop because their GGUF scans can be substantial.
            try:
                lightweight_model = Path(target_model.path).stat().st_size < 1024
            except OSError:
                lightweight_model = True
            if lightweight_model:
                self._check_vram_fit(target_model, target_gpu)
            else:
                await asyncio.to_thread(self._check_vram_fit, target_model, target_gpu)

            # Guided setup must not interrupt a model that started while it
            # was downloading. Check under the same lock as the swap itself.
            if not allow_eviction and any(name != target_model.name for name in self.running_models()):
                raise RuntimeError("Another model is running. Stop it before continuing setup, or use it in Chat.")
            await self._evict_for(target_model, target_gpu)

            # We are the one responsible for starting.
            log.info("loading model %s on GPU %s ...", target_model.name, target_gpu.pci_slot)
            loop = asyncio.get_running_loop()
            future: asyncio.Future[tuple[ModelConfig, LlamaServer]] = loop.create_future()
            self._loading_futures[target_model.name] = future
            load_started_at = time.monotonic()
            engine_name = "B-Line" if target_model.engine == "bline" else "llama-server"
            try:
                try:
                    target_srv.start(log_dir=self.log_dir)
                except OSError as exc:
                    category = (
                        "runtime_missing"
                        if isinstance(exc, FileNotFoundError)
                        else "process_exited"
                    )
                    raise StartupFailureError(
                        category,
                        f"{engine_name} could not start for {target_model.name}: {exc}.",
                        "Check the configured runtime and its required libraries, then retry.",
                        details={
                            "model": target_model.name,
                            "backend": target_gpu.backend,
                            "gpu": target_gpu.pci_slot,
                            "argv": target_srv.plan.argv,
                            "reason": str(exc),
                        },
                    ) from exc
                loaded_preset = target_model.bline_preset
                ready = await target_srv.wait_ready(self.cfg.server.model_load_seconds)
                if ready and hasattr(target_srv, "probe_runtime_caps"):
                    await target_srv.probe_runtime_caps()
                if ready and target_model.engine == "bline" and hasattr(target_srv, "probe_engine_build"):
                    await target_srv.probe_engine_build()
                    probed_mods = getattr(target_srv, "bline_modalities", None)
                    if (
                        probed_mods is not None
                        and hasattr(self, "bline_caps")
                        and target_model.bline_preset == loaded_preset
                    ):
                        await asyncio.to_thread(
                            self.bline_caps.record,
                            self.cfg,
                            replace(target_model, bline_preset=loaded_preset),
                            probed_mods,
                            engine_build=getattr(target_srv, "engine_build", None),
                        )
                if not ready:
                    tail = target_srv.tail_log(lines=40)
                    busy_line = None
                    device_lost_line = None
                    if target_model.engine == "bline":
                        from arc_llama.bline_runtime import (
                            bline_device_lost_line,
                            describe_bline_device_lost_failure,
                        )

                        run_log_text = await asyncio.to_thread(target_srv.run_log)
                        busy_line = bline_card_busy_line(run_log_text)
                        device_lost_line = bline_device_lost_line(run_log_text)
                    log.error(
                        "model %s failed health-check; stopping it",
                        target_model.name,
                    )
                    process = getattr(target_srv, "process", None)
                    exit_code = process.poll() if process is not None else None
                    port = urlsplit(target_srv.plan.backend_url).port
                    ignored = (
                        await asyncio.to_thread(container_engine_pids, {port})
                        if busy_line and port
                        else set()
                    )
                    if busy_line and process is not None and getattr(process, "pid", None) is not None:
                        ignored.add(process.pid)
                    await target_srv.astop()
                    if busy_line:
                        failure = await asyncio.to_thread(
                            describe_busy_gpu_failure,
                            target_gpu.pci_slot,
                            ignored_pids=ignored,
                            log_line=busy_line,
                        )
                        self.metrics["last_error"] = failure.message
                        raise failure
                    if device_lost_line:
                        failure = describe_bline_device_lost_failure(
                            target_model.name, log_line=device_lost_line
                        )
                        self.metrics["last_error"] = failure.message
                        raise failure
                    self.metrics["last_error"] = f"{target_model.name} did not become healthy"
                    category = "process_exited" if exit_code is not None else "startup_timeout"
                    if target_model.name in self._load_stopped:
                        raise StartupFailureError(
                            "load_stopped",
                            f"Loading {target_model.name} was stopped.",
                            "Load it again when you're ready.",
                            details={"model": target_model.name},
                        )
                    budget = self.cfg.server.model_load_seconds
                    failure = StartupFailureError(
                        category,
                        (
                            f"{engine_name} exited while loading {target_model.name}."
                            if exit_code is not None
                            else f"{engine_name} timed out after {budget:.0f} s while loading "
                            f"{target_model.name}."
                        ),
                        sycl_runtime_error_hint(tail)
                        or (
                            "Open the retained model log, correct the reported problem, and retry."
                            if exit_code is not None
                            else load_timeout_hint(target_srv.run_log())
                        ),
                        details={
                            "model": target_model.name,
                            "backend": target_gpu.backend,
                            "gpu": target_gpu.pci_slot,
                            "argv": target_srv.plan.argv,
                            "exit_code": exit_code,
                            "log_path": (
                                str(getattr(target_srv, "log_path", None))
                                if getattr(target_srv, "log_path", None)
                                else None
                            ),
                            "log_tail": tail,
                        },
                    )
                    log.error(
                        "startup diagnostic %s: %s details=%r",
                        failure.diagnostics_id,
                        failure.message,
                        failure.details,
                    )
                    raise failure
                self.metrics["loads"] += 1
                self.watchdog.loaded(target_model.name)
                self.metrics["last_load_at"] = time.time()
                self.last_activity = time.time()
                self.metrics["last_error"] = None
                self.timings.record_cold_start(
                    target_model.name, time.monotonic() - load_started_at
                )
                changed = await asyncio.to_thread(self.correctness.is_runtime_changed, target_model)
                target_srv.first_load_after_runtime_change = changed
                await self.correctness.after_load(
                    target_model,
                    target_srv.plan.backend_url,
                    getattr(target_srv.plan, "auth_token", None),
                )
                if (
                    changed
                    and self.correctness.records.get(target_model.name, {}).get("status") == "passed"
                ):
                    target_srv.first_load_after_runtime_change = False
                self._emit("model_loaded", model=target_model.name, gpu=target_gpu.pci_slot)
                if target_model.name in self._idle_unloaded:
                    self._idle_unloaded.discard(target_model.name)
                    log.info("reloaded %s after idle unload", target_model.name)
                result = (target_model, target_srv)
                future.set_result(result)
                if acquire:
                    self.acquire_model(target_model.name)
                return result
            except asyncio.CancelledError:
                # The shared future must settle even when its starter disconnects.
                # Otherwise shielded waiters hang and a half-started process survives.
                future.cancel()
                self.metrics["load_errors"] += 1
                self.metrics["last_error"] = f"Loading {target_model.name} was cancelled"
                try:
                    await asyncio.shield(target_srv.astop())
                except Exception:
                    log.exception("failed to stop cancelled model %s", target_model.name)
                raise
            except Exception as exc:
                if not future.done():
                    self.metrics["load_errors"] += 1
                    self.metrics["last_error"] = str(exc)
                    self._emit("model_load_failed", model=target_model.name, error=str(exc))
                    # Give waiters the same detailed error the starter raises
                    # (including the llama-server log tail), so _proxy_post can
                    # surface a 503 with real diagnostics rather than a bare
                    # "did not become healthy".
                    future.set_exception(exc)
                    # The starter raises ``exc`` directly. If no concurrent
                    # request joined this future, nobody awaits it and asyncio
                    # otherwise emits "Future exception was never retrieved".
                    # Retrieving it here only marks it observed; existing and
                    # later waiters still receive the same exception.
                    future.exception()
                if target_srv.is_running or getattr(target_srv, "process", None) is not None:
                    try:
                        await target_srv.astop()
                    except Exception:
                        log.exception("failed to stop failed model %s", target_model.name)
                raise
            finally:
                self._loading_futures.pop(target_model.name, None)
                self._load_stopped.discard(target_model.name)

    def _eviction_targets(self, target: ModelConfig, target_gpu: GPUConfig) -> set[str]:
        """Return names of running servers that ``_evict_for`` will stop for *target*."""
        single = self.cfg.server.single_resident
        target_slots = {g.pci_slot for g in resolve_split_gpus(self.cfg, target) or [target_gpu]}
        targets: set[str] = set()
        for name, srv in self._servers.items():
            if name == target.name or not srv.is_running:
                continue
            other_model = next((m for m in self.cfg.models if m.name == name), None)
            if other_model is None:
                # Unregistered server: no in-flight accounting exists for it.
                targets.add(name)
                continue
            other_slots = {g.pci_slot for g in resolve_split_gpus(self.cfg, other_model) or []} or {
                other_model.gpu_pci_slot
            }
            if single or (other_slots & target_slots):
                targets.add(name)
        return targets

    def _check_vram_fit(
        self,
        target: ModelConfig,
        target_gpu: GPUConfig,
        *,
        plan: LaunchPlan | None = None,
    ) -> None:
        """Refuse to load *target* if its estimated VRAM won't fit on target_gpu.

        Any running server that ``_evict_for`` will stop (single-resident mode,
        overlapping GPU/split slots, or unregistered servers) is excluded via
        ``_eviction_targets`` so valid model switches are not rejected before
        eviction runs.
        """
        if target.engine == "bline":
            from arc_llama.bline_runtime import check_bline_memory_fit

            effective_plan = plan
            if effective_plan is None:
                srv = self._servers.get(target.name)
                effective_plan = getattr(srv, "plan", None)
            check_bline_memory_fit(target, target_gpu, plan=effective_plan)
            return
        if not target_gpu.vram_mb:
            return
        capacity_mb = guard_capacity_mb(self.cfg, target, target_gpu)
        target_mb = guard_vram_mb(self.cfg, target, target_gpu)
        if target_mb is None:
            # Expert offload is in force but its bytes cannot be accounted.
            # Refusing here would silently disable expert offload (the model
            # fits precisely *because* of it); permit instead and let
            # llama-server's own OOM be the loud failure if we're wrong.
            log.warning(
                "skipping VRAM fit guard for %s: footprint with expert "
                "offload could not be estimated",
                target.name,
            )
            return
        evicted = self._eviction_targets(target, target_gpu)
        used_mb = target_mb
        for name, srv in self._servers.items():
            if name == target.name or not srv.is_running or name in evicted:
                continue
            other = next((m for m in self.cfg.models if m.name == name), None)
            if other is None or other.gpu_pci_slot != target_gpu.pci_slot or other.engine == "bline":
                continue
            other_mb = _estimate_model_vram_mb(self.cfg.with_spec_draft(other))
            if other_mb is None:
                log.warning(
                    "VRAM estimate for co-resident %s unavailable; not "
                    "counting it against the fit budget",
                    name,
                )
                continue
            used_mb += other_mb
            used_mb += _sycl_fa_staging_mb(
                other, other.recipe or {}, backend=model_backend(self.cfg, other, target_gpu).value
            )
        if used_mb > capacity_mb:
            message = (
                f"model {target.name!r} needs ~{target_mb} MiB on GPU "
                f"{target_gpu.pci_slot} but only {capacity_mb} MiB is available "
                f"(estimated total with co-residents: {used_mb} MiB)"
            )
            ctx = largest_fitting_ctx(self.cfg, target, target_gpu, capacity_mb - (used_mb - target_mb))
            if ctx is not None:
                message += f". Try a context of {ctx}."
            raise StartupFailureError(
                "out_of_memory",
                message,
                "Reduce context or GPU layers, enable expert offload, or choose a smaller model.",
                details={
                    "model": target.name,
                    "gpu": target_gpu.pci_slot,
                    "estimated_model_mb": target_mb,
                    "estimated_total_mb": used_mb,
                    "available_mb": capacity_mb,
                },
            )

    async def _evict_for(
        self, target: ModelConfig, target_gpu: GPUConfig, drain_seconds: float | None = None
    ) -> None:
        """Stop the right neighbours so the target can have its GPU.

        An incumbent that is still serving requests gets a bounded drain
        first: killing llama-server mid-generation errors the streaming
        client for no reason the user can see. The incumbent is marked as
        draining BEFORE the first await, so new arrivals for it can never
        extend the drain — the lock-free fast path sees the mark, skips the
        ready shortcut, and lands on the slow path behind the swap lock
        where it cannot acquire the draining model.

        What happens when ``drain_seconds`` expires with requests still in
        flight is decided by the explicit interrupt policy
        (``cfg.server.switch_interrupt_policy``): the default ``reject_new``
        refuses the switch and preserves active responses. Explicit
        interruption policies stop the incumbent after the deadline.
        """
        policy = self.cfg.server.switch_interrupt_policy
        drain = self.cfg.server.switch_drain_seconds if drain_seconds is None else drain_seconds
        to_evict = self._eviction_targets(target, target_gpu)
        for name, srv in self._servers.items():
            if name == target.name:
                continue
            if not srv.is_running:
                if srv.ready or getattr(srv, "process", None) is not None:
                    await srv.astop()  # release ownership retained until exit
                continue
            if name not in to_evict:
                continue
            other_model = next((m for m in self.cfg.models if m.name == name), None)
            if other_model is None:
                # Unregistered server: no in-flight accounting exists for it.
                self._stopping.add(name)
                try:
                    await srv.astop()
                finally:
                    self._stopping.discard(name)
                continue
            still = await self._stop_draining(name, srv, target, drain, policy)
            if still is None:
                continue
            # still > 0: the drain expired busy and the policy said
            # reject_new — the incumbent stays up and this switch fails
            # with an error the caller can act on.
            raise still

    async def _stop_draining(
        self,
        name: str,
        srv: LlamaServer,
        target: ModelConfig,
        drain_seconds: float,
        policy: str,
    ) -> StartupFailureError | None:
        """Drain *name*, then stop it under *policy*.

        Marks the model as draining before the first await and always clears
        the mark in the finally block — including on cancellation, so a
        cancelled switch can never leave the model stuck as "stopping" and
        wedged behind the swap lock. Returns a StartupFailureError when the
        drain expired busy and policy is ``reject_new`` (the caller re-raises
        it); None otherwise.
        """
        # Mark draining synchronously: this line and the first counter read
        # below run in one event-loop segment, so a lock-free fast-path
        # acquire either landed before (count > 0) or will now see the mark.
        # A concurrent arrival can never slip between the mark and the read
        # to prolong the drain.
        self._stopping.add(name)
        try:
            deadline = time.monotonic() + drain_seconds
            while self.model_inflight.get(name, 0) > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(0.1, remaining))
            still = self.model_inflight.get(name, 0)
            if still and policy == "reject_new":
                log.info(
                    "switch to %s rejected: %s still has %d request(s) in "
                    "flight after %.0fs drain (policy %s)",
                    target.name,
                    name,
                    still,
                    drain_seconds,
                    policy,
                )
                return StartupFailureError(
                    "switch_busy",
                    (
                        f"Cannot load {target.name!r} right now: {name!r} is "
                        f"still serving {still} request(s) after waiting "
                        f"{drain_seconds:.0f}s."
                    ),
                    (
                        f"Let {name!r} finish, stop it manually, or raise "
                        "server.switch_drain_seconds / switch "
                        "server.switch_interrupt_policy for this switch."
                    ),
                    details={
                        "model": target.name,
                        "busy_model": name,
                        "inflight": still,
                        "drain_seconds": drain_seconds,
                        "policy": policy,
                    },
                    http_status=409,
                )
            if still:
                log.warning(
                    "evicting %s with %d request(s) still in flight after "
                    "%.0fs drain; their clients will see errors",
                    name,
                    still,
                    drain_seconds,
                )
            log.info("evicting %s before starting %s", name, target.name)
            await srv.astop()
            self._emit("model_stopped", model=name, reason="evicted")
            return None
        finally:
            # Always clear the draining mark, whatever happened above — a
            # stale mark would permanently refuse every future request for
            # this model through the fast path.
            self._stopping.discard(name)

    async def _stop_loading(self, names: list[str]) -> int:
        """Stop models that are still loading, without waiting for the swap lock.

        A load holds ``_lock`` until it is ready or out of budget (300 s by
        default), so stop, stop-all and shutdown used to wait that long. Once
        the process is gone, the loader fails the load and releases the lock."""
        stopped = 0
        for name in names:
            srv = self._servers.get(name)
            if name in self._loading_futures and srv is not None and srv.is_running and not srv.ready:
                log.info("stopping %s while it loads", name)
                self._load_stopped.add(name)
                await srv.astop()
                stopped += 1
        return stopped

    def _refuse_if_busy(self, names: list[str]) -> None:
        busy = {n: self.model_inflight.get(n, 0) for n in names if self.model_inflight.get(n, 0) > 0}
        if busy:
            listed = ", ".join(f"{n} ({c})" for n, c in busy.items())
            raise StartupFailureError(
                "model_busy",
                f"Still serving requests: {listed}.",
                "Wait for them to finish, or stop with force=true (the server still gets a graceful SIGTERM first).",
                details={"inflight": busy},
            )

    async def unload_gpu(self, pci_slot: str, *, force: bool = False) -> list[str]:
        """Stop every running or loading model using ``pci_slot``.

        Refuses with ``model_busy`` (stopping nothing) if any matching model is
        serving requests, unless ``force`` is True. Returns the sorted list of
        stopped model names.
        """
        target = _pci_slot(pci_slot)
        if not target:
            return []

        def _models_on_gpu() -> list[str]:
            matched: list[str] = []
            for name, srv in self._servers.items():
                if not (srv.is_running or srv.ready or getattr(srv, "process", None) is not None):
                    continue
                model = next((m for m in self.cfg.models if m.name == name), None)
                if model is not None:
                    slots = {
                        _pci_slot(g.pci_slot)
                        for g in (resolve_split_gpus(self.cfg, model) or [])
                    }
                    if not slots and model.gpu_pci_slot:
                        slots = {_pci_slot(model.gpu_pci_slot)}
                else:
                    plan_slot = getattr(getattr(srv, "plan", None), "gpu_pci_slot", None)
                    slots = {_pci_slot(plan_slot)} if plan_slot else set()
                if target in slots:
                    matched.append(name)
            return sorted(matched)

        targets = _models_on_gpu()
        if not force:
            self._refuse_if_busy([n for n in targets if self._servers[n].is_running])
        stopped: set[str] = set()
        for name in targets:
            srv = self._servers[name]
            if name in self._loading_futures and srv.is_running and not srv.ready:
                if await self._stop_loading([name]):
                    self.metrics["stops"] += 1
                    self._emit("model_stopped", model=name, reason="gpu_unload")
                    stopped.add(name)
        async with self._lock:
            running_targets = _models_on_gpu()
            self._stopping.update(running_targets)
            first_failure: StartupFailureError | None = None
            try:
                if not force:
                    self._refuse_if_busy([n for n in running_targets if self._servers[n].is_running])
                for name in running_targets:
                    srv = self._servers[name]
                    self.watchdog.forget(name)
                    was_running = srv.is_running
                    try:
                        await srv.astop()
                    except StartupFailureError as exc:
                        first_failure = first_failure or exc
                    else:
                        if was_running:
                            self.metrics["stops"] += 1
                            self._emit("model_stopped", model=name, reason="gpu_unload")
                            stopped.add(name)
            finally:
                self._stopping.difference_update(running_targets)
            if first_failure is not None:
                raise first_failure
        return sorted(stopped)

    async def unload_idle(self, busy: Callable[[], bool]) -> int:
        """Reuse Stop for idle models, rechecking safety under the swap lock."""
        stopped = 0
        for model in self.cfg.models:
            def eligible(model: ModelConfig = model) -> bool:
                srv = self._servers.get(model.name)
                return bool(
                    model.idle_unload_minutes > 0
                    and time.time() - self.last_activity >= model.idle_unload_minutes * 60
                    and not self.inflight and not self.model_inflight
                    and not self._loading_futures
                    and not (self.resources and self.resources.active_leases)
                    and srv is not None and srv.ready
                    and not busy()
                )

            if model.idle_unload_minutes and await self.stop_one(model.name, idle_check=eligible):
                self._idle_unloaded.add(model.name)
                log.info("idle-unloaded %s after %d minutes", model.name, model.idle_unload_minutes)
                stopped += 1
        return stopped

    async def stop_one(
        self, name: str, *, force: bool = False, idle_check: Callable[[], bool] | None = None
    ) -> bool:
        """Stop a single model's llama-server. Returns True if it was running.

        Refuses with ``model_busy`` while the model is serving requests, unless ``force``."""
        stopped_loading = 0 if idle_check is not None else await self._stop_loading([name])
        async with self._lock:
            if idle_check is not None and not idle_check():
                return False
            srv = self._servers.get(name)
            if srv is None:
                return False
            if not force and srv.is_running:
                self._refuse_if_busy([name])
            self.watchdog.forget(name)
            if not srv.is_running:
                if srv.ready or getattr(srv, "process", None) is not None:
                    await srv.astop()
                return bool(stopped_loading)
            self._stopping.add(name)
            try:
                await srv.astop()
            finally:
                self._stopping.discard(name)
            self.metrics["stops"] += 1
            self._emit("model_stopped", model=name, reason="stopped")
            return True

    async def stop_all(self, *, force: bool = False) -> int:
        """Stop every running llama-server. Returns the count stopped.

        Refuses with ``model_busy`` (stopping nothing) while any model is serving, unless ``force``."""
        if not force:
            self._refuse_if_busy([n for n, s in self._servers.items() if s.is_running])
        stopped_loading = await self._stop_loading(list(self._loading_futures))
        async with self._lock:
            targets = [
                (name, srv)
                for name, srv in self._servers.items()
                if srv.is_running or srv.ready or getattr(srv, "process", None) is not None
            ]
            target_names = [name for name, _ in targets]
            self._stopping.update(target_names)
            try:
                if not force:
                    self._refuse_if_busy([n for n, s in targets if s.is_running])
                self.watchdog.states.clear()
                stopped = 0
                failure = None
                for name, srv in targets:
                    running = srv.is_running
                    try:
                        await srv.astop()
                    except StartupFailureError as exc:
                        failure = failure or exc
                    else:
                        stopped += int(running)
                        if running:
                            self._emit("model_stopped", model=name, reason="stopped")
            finally:
                for name in target_names:
                    self._stopping.discard(name)
            stopped += stopped_loading
            self.metrics["stops"] += stopped
            if failure is not None:
                raise failure
            return stopped

    def launch_signature(
        self, name: str
    ) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]] | None:
        """Comparable snapshot of a model's launch command and environment.

        Returns ``None`` if the plan cannot be built so callers fall back to
        rebuilding the server.
        """
        cfg_model = next((m for m in self.cfg.models if m.name == name), None)
        if cfg_model is None:
            return None
        gpu = self.cfg.find_gpu(cfg_model.gpu_pci_slot)
        if gpu is None:
            return None
        try:
            if cfg_model.engine == "bline":
                plan = build_bline_launch_plan(
                    self.cfg, cfg_model, gpu, host=BACKEND_HOST, to_start=False
                )
            else:
                plan = build_plan(self.cfg, cfg_model, gpu, host=BACKEND_HOST)
        except Exception:  # noqa: BLE001 - fall back to rebuild on any plan error
            return None
        return (tuple(plan.argv), tuple(sorted(plan.env.items())))

    async def rebuild_model(
        self, name: str, drain_seconds: float | None = None
    ) -> tuple[bool, bool]:
        """Drop and rebuild the LlamaServer for one model after a config edit.

        If the model is currently loaded, it's stopped first — the recipe is
        consumed at process start, so an in-flight server can't pick up new
        flags. A request that acquired the model through the lock-free fast
        path an instant before we took the lock (the deferred autotune
        restore racing a real request is the case that motivated this) gets
        the same bounded drain an eviction gets, instead of having its
        generation killed mid-stream. Rebuild is an admin-triggered
        maintenance action, so the incumbent is stopped when the drain
        expires regardless of the switch policy. Returns (rebuilt, was_running).
        """
        async with self._lock:
            old = self._servers.get(name)
            self.watchdog.forget(name)
            was_running = bool(old and old.is_running)
            if old is not None and old.is_running:
                drain = (
                    self.cfg.server.switch_drain_seconds if drain_seconds is None else drain_seconds
                )
                # Mark draining before the first await so concurrent arrivals
                # cannot prolong the drain; always clean the mark on the way
                # out, including cancellation.
                self._stopping.add(name)
                try:
                    deadline = time.monotonic() + drain
                    while self.model_inflight.get(name, 0) > 0:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        await asyncio.sleep(min(0.1, remaining))
                    still = self.model_inflight.get(name, 0)
                    if still:
                        log.warning(
                            "rebuild %s: stopping with %d request(s) still in "
                            "flight after %.0fs drain; their clients will see errors",
                            name,
                            still,
                            drain,
                        )
                    await old.astop()
                finally:
                    self._stopping.discard(name)
            if old is not None and not was_running and getattr(old, "process", None) is not None:
                await old.astop()
            self._servers.pop(name, None)
            cfg_model = next((m for m in self.cfg.models if m.name == name), None)
            if cfg_model is None:
                return False, was_running
            gpu = self.cfg.find_gpu(cfg_model.gpu_pci_slot)
            if gpu is None:
                return False, was_running
            try:
                self._add_server(cfg_model, gpu)
            except BLineError as exc:
                log.warning("B-Line model %s is unavailable: %s", name, exc)
                return False, was_running
            return True, was_running

    def rotate_logs(self) -> int:
        """Rotate any running model log that has grown past the size limit."""
        rotated = 0
        for srv in list(self._servers.values()):
            fn = getattr(srv, "rotate_log_if_needed", None)
            if callable(fn):
                try:
                    if fn():
                        rotated += 1
                except Exception:
                    log.exception("log rotation failed for %s", getattr(srv, "name", "model"))
        return rotated

    async def shutdown(self) -> None:
        await self.watchdog.close()
        await self._stop_loading(list(self._loading_futures))
        async with self._lock:
            for srv in self._servers.values():
                await srv.astop()
