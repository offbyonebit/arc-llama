"""Benchmark harness for arc-llama models.

Measures prompt-eval throughput, generation throughput, and VRAM usage
for a registered model. Can run a single shot or sweep ctx/KV configs.

All measurements go through the running arc-llama serve instance so the
benchmark inherits the correct SYCL env, arch profile, and router policy.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import statistics
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from arc_llama.config import Config, load_config
from arc_llama.idle import hold_model

log = logging.getLogger("arc_llama.benchmark")

WARMUP_PROMPT = "The quick brown fox jumps over the lazy dog. "
# We repeat this to build arbitrary-length prompts without tokenisation.

BENCHMARK_HEADER = "X-Arc-Llama-Benchmark"
"""Marks benchmark traffic, so the server doesn't take it for a user request."""

DEFAULT_PROMPT_TOKENS = 512
DEFAULT_GEN_TOKENS = 128

# How many repeat runs to summarise by median for stable numbers.
REPEAT_PROMPT_EVAL = 3
REPEAT_GENERATION = 3


@dataclass
class BenchmarkResult:
    """One benchmark measurement."""

    model: str
    ctx: int
    cache_type_k: str
    cache_type_v: str
    prompt_tokens: int
    gen_tokens: int
    prompt_eval_tok_s: float | None = None
    prompt_eval_ms: float | None = None
    generation_tok_s: float | None = None
    generation_ms: float | None = None
    measured_prompt_tokens: int | None = None
    measured_gen_tokens: int | None = None
    prompt_eval_samples: list[float] = field(default_factory=list)
    generation_samples: list[float] = field(default_factory=list)
    prompt_eval_min_tok_s: float | None = None
    prompt_eval_max_tok_s: float | None = None
    generation_min_tok_s: float | None = None
    generation_max_tok_s: float | None = None
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    jit_warmup_s: float | None = None
    error: str | None = None
    engine: str = "llama_cpp"
    engine_build: str | None = None
    prompt_eval_estimated: bool = False
    generation_estimated: bool = False

    @property
    def vram_pct(self) -> float | None:
        if self.vram_used_mb is None or self.vram_total_mb is None:
            return None
        return round(self.vram_used_mb / self.vram_total_mb * 100, 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------
# sysfs VRAM helpers
# ------------------------------------------------------------------


def _find_drm_card(pci_slot: str) -> Path | None:
    """Find the /sys/class/drm/cardN path for a given PCI slot."""
    drm_path = Path("/sys/class/drm")
    if not drm_path.exists():
        return None
    for entry in drm_path.iterdir():
        if not entry.name.startswith("card"):
            continue
        device_link = entry / "device"
        if not device_link.exists():
            continue
        try:
            real = device_link.resolve()
        except OSError:
            continue
        if real.name == pci_slot:
            return entry
    return None


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_vram_used(card_path: Path) -> int | None:
    """Card-global VRAM usage in MiB.

    Only amdgpu exposes this; Intel's xe/i915 don't have a global counter, so
    on Arc this returns None and callers fall back to per-process fdinfo
    accounting (`_read_pid_vram_mb`).
    """
    v = _read_int(card_path / "device" / "mem_info_vram_used")
    return None if v is None else v // (1024 * 1024)


def _read_vram_total(card_path: Path) -> int | None:
    """Total VRAM in MiB, trying amdgpu, xe, and i915 sysfs layouts in turn."""
    device = card_path / "device"
    candidates = [
        device / "mem_info_vram_total",  # amdgpu
        device / "tile0" / "physical_vram_size_bytes",  # xe (Battlemage, DG2 on xe)
        device / "lmem_total_bytes",  # i915 dGPU
        card_path / "lmem_total_bytes",  # i915 (older layout)
    ]
    for c in candidates:
        v = _read_int(c)
        if v:
            return v // (1024 * 1024)
    return None


# DRM fdinfo memory-region keys, per kernel driver:
#   xe:     drm-resident-vram0 / drm-total-vram0
#   i915:   drm-resident-local0 / drm-total-local0
#   amdgpu: drm-memory-vram (legacy spelling of drm-total-vram)
_FDINFO_VRAM_RE = re.compile(
    r"^drm-(?P<kind>resident|total|memory)-(?:vram|local)\d*:\s*(?P<num>\d+)\s*(?P<unit>[KMG]iB)?",
)
_FDINFO_UNIT = {None: 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}


def _read_pid_vram_mb(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """VRAM held by one process in MiB, from DRM fdinfo.

    A process usually has several fds open on the same DRM client (device node
    dup'd by the driver stack); fdinfo repeats identical stats for each, so we
    de-duplicate by `drm-client-id` before summing. Resident is preferred over
    total when the driver reports both.
    """
    fdinfo_dir = proc_root / str(pid) / "fdinfo"
    try:
        entries = list(fdinfo_dir.iterdir())
    except OSError:
        return None
    per_client: dict[str, dict[str, int]] = {}
    anon = 0
    for entry in entries:
        try:
            text = entry.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "drm-client-id" not in text and "drm-" not in text:
            continue
        client_id: str | None = None
        sums = {"resident": 0, "total": 0}
        for line in text.splitlines():
            if line.startswith("drm-client-id:"):
                client_id = line.split(":", 1)[1].strip()
                continue
            m = _FDINFO_VRAM_RE.match(line)
            if m:
                kind = "total" if m.group("kind") == "memory" else m.group("kind")
                sums[kind] += int(m.group("num")) * _FDINFO_UNIT[m.group("unit")]
        if sums["resident"] == 0 and sums["total"] == 0:
            continue
        if client_id is None:
            client_id = f"_anon{anon}"
            anon += 1
        per_client[client_id] = sums
    if not per_client:
        return None
    total_bytes = sum(
        s["resident"] if s["resident"] > 0 else s["total"] for s in per_client.values()
    )
    return total_bytes // (1024 * 1024)


# ------------------------------------------------------------------
# Prompt construction (approximate token counts)
# ------------------------------------------------------------------


def _build_prompt(target_tokens: int) -> str:
    """Build a prompt of roughly *target_tokens* tokens.

    We assume ~4 chars per token for English text — good enough for
    benchmarking; we don't need exact tokenisation.
    """
    word = WARMUP_PROMPT.strip()
    needed_chars = target_tokens * 4
    repeats = max(1, needed_chars // len(word))
    prompt = (word + " ") * repeats
    return prompt[:needed_chars]


_VARIED_WORDS = (
    "time year people way day man thing woman life child world school state family "
    "student group country problem hand part place case week company system program "
    "question work government number night point home water room mother area money "
    "story fact month lot right study book eye job word business issue side kind head "
    "house service friend father power hour game line end member law car city name "
    "team minute idea kid body face others level office door health person art war "
    "history party result change morning reason research girl guy moment air teacher "
    "force education foot boy age policy music market sense nation plan college"
).split()


def _varied_prompt(target_tokens: int, seed: int = 0) -> str:
    """About *target_tokens* seeded random common words (most are one token).

    Unlike :func:`_build_prompt`, nothing repeats, so n-gram speculation
    (which needs a 24-token match) has nothing to copy and decode isn't inflated.
    """
    rng = random.Random(seed)
    return " ".join(rng.choice(_VARIED_WORDS) for _ in range(target_tokens))


# Decode continues this as ordinary prose, so MTP drafts what a real answer
# looks like instead of more random words.
_PROSE_LEAD = (
    "\n\nThat was a list of words. Here is a short story, told plainly, about a "
    "lighthouse keeper and the night the fog came in.\n\nThe"
)


# ------------------------------------------------------------------
# Core measurement
# ------------------------------------------------------------------


def _salted_prompt(base: str, run_index: int, *, preserve_length: bool = False) -> str:
    """Prepend a unique per-run prefix so prefix-caching engines cannot reuse prior runs."""
    prefix = f"{uuid.uuid4().hex[:8]}-{run_index}: "
    if preserve_length and len(base) > len(prefix) + 16:
        return prefix + base[: len(base) - len(prefix)]
    return f"{prefix}{base}"


@dataclass(frozen=True)
class MeasurementSummary:
    """Robust summary of repeated measurements for one benchmark axis."""

    tok_s: float
    elapsed_ms: float
    token_count: int
    samples: list[float]
    estimated: bool = False
    skipped_cached: int = 0

    @property
    def minimum(self) -> float | None:
        return min(self.samples) if self.samples else None

    @property
    def maximum(self) -> float | None:
        return max(self.samples) if self.samples else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed > 0 else None


def _positive_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def _cached_prompt_tokens(obj: dict[str, Any]) -> int:
    """Return cached prompt token count reported in OpenAI usage metadata, or 0."""
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = _positive_int(details.get("cached_tokens"))
        if cached is not None:
            return cached
    return _positive_int(usage.get("cached_tokens")) or 0


def _measured_tokens(obj: dict[str, Any], timing_key: str, usage_key: str, fallback: int) -> int:
    """Prefer llama-server's exact timing count, then OpenAI usage metadata."""
    timings = obj.get("timings") or {}
    usage = obj.get("usage") or {}
    return _positive_int(timings.get(timing_key)) or _positive_int(usage.get(usage_key)) or fallback


def _summarise_measurements(
    rates: list[float],
    elapsed_ms: list[float],
    token_counts: list[int],
    *,
    estimated: bool = False,
    skipped_cached: int = 0,
) -> MeasurementSummary:
    """Return medians, avoiding the upward bias of best-of-N selection."""
    if not rates:
        return MeasurementSummary(
            0.0, 0.0, 0, [], estimated=estimated, skipped_cached=skipped_cached
        )
    return MeasurementSummary(
        tok_s=float(statistics.median(rates)),
        elapsed_ms=float(statistics.median(elapsed_ms)),
        token_count=int(statistics.median(token_counts)),
        samples=list(rates),
        estimated=estimated,
        skipped_cached=skipped_cached,
    )


@dataclass(frozen=True)
class _StreamMeasurement:
    wall: float
    ttft: float
    decode_s: float | None
    usage: dict[str, Any]
    timings: dict[str, Any]
    content_chunks: int


async def _complete(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    max_tokens: int,
    ignore_eos: bool = False,
    cache_prompt: bool = True,
    is_chat: bool = True,
    temperature: float | None = None,
    seed: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """Send one non-streamed completion. Returns (wall_seconds, response_json).

    Non-streamed on purpose: llama-server reports an exact ``timings`` block
    (prompt/predicted tok/s measured inside the engine), which is far more
    reliable than timing SSE chunks from the client -- llama.cpp batches
    several tokens per chunk, so client-side inter-token timing overstates
    the rate. We keep the wall time only as a fallback for non-llama.cpp
    upstreams that omit ``timings``.

    ``cache_prompt=False`` forces a full re-prefill each call; prompt-eval
    needs it so repeated runs measure real prefill instead of a cache hit.

    ``is_chat`` selects the endpoint and request shape. Generation
    benchmarking uses the raw ``/v1/completions`` endpoint because
    ``ignore_eos`` past a chat template's EOS can produce output that
    ``/v1/chat/completions`` refuses to parse.
    """
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if seed is not None:
        body["seed"] = seed
    if is_chat:
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    if ignore_eos:
        body["ignore_eos"] = True
    if not cache_prompt:
        body["cache_prompt"] = False
    t0 = time.perf_counter()
    resp = await client.post("/v1/chat/completions" if is_chat else "/v1/completions", json=body)
    wall = time.perf_counter() - t0
    resp.raise_for_status()
    return wall, resp.json()


async def _complete_stream(
    client: httpx.AsyncClient,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    ignore_eos: bool = False,
    cache_prompt: bool = True,
    is_chat: bool = True,
    temperature: float | None = None,
    seed: int | None = None,
) -> _StreamMeasurement:
    """Stream one completion to separate TTFT (prefill) from decode duration."""
    from arc_llama.stream_metrics import has_generated_content

    attempts = [is_chat] if is_chat else [False, True]
    for idx, use_chat in enumerate(attempts):
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        if use_chat:
            body["messages"] = [{"role": "user", "content": prompt}]
        else:
            body["prompt"] = prompt
        if ignore_eos:
            body["ignore_eos"] = True
        if not cache_prompt:
            body["cache_prompt"] = False
        path = "/v1/chat/completions" if use_chat else "/v1/completions"
        t0 = time.perf_counter()
        first_token_at: float | None = None
        last_token_at: float | None = None
        content_chunks = 0
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        async with client.stream("POST", path, json=body) as resp:
            if not use_chat and idx == 0 and resp.status_code in (404, 405, 501):
                continue
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                if not data:
                    continue
                try:
                    chunk = json.loads(data)
                except (ValueError, UnicodeError, RecursionError):
                    continue
                if not isinstance(chunk, dict):
                    continue
                now = time.perf_counter()
                if has_generated_content(chunk):
                    if first_token_at is None:
                        first_token_at = now
                    last_token_at = now
                    content_chunks += 1
                raw_usage = chunk.get("usage")
                if isinstance(raw_usage, dict) and raw_usage:
                    usage = {**usage, **raw_usage}
                raw_timings = chunk.get("timings")
                if not isinstance(raw_timings, dict) or not raw_timings:
                    raw_timings = usage.get("timings") if isinstance(usage, dict) else None
                if isinstance(raw_timings, dict) and raw_timings:
                    timings = raw_timings
        finished_at = time.perf_counter()
        wall = max(0.0, finished_at - t0)
        ttft = max(0.0, first_token_at - t0) if first_token_at is not None else wall
        decode_s: float | None = None
        if (
            content_chunks >= 2
            and first_token_at is not None
            and last_token_at is not None
            and last_token_at > first_token_at
        ):
            decode_s = last_token_at - first_token_at
        elif first_token_at is not None and (finished_at - first_token_at) >= 0.01:
            decode_s = finished_at - first_token_at
        return _StreamMeasurement(
            wall=wall,
            ttft=ttft,
            decode_s=decode_s,
            usage=usage,
            timings=timings,
            content_chunks=content_chunks,
        )
    raise RuntimeError("No completion endpoint accepted the benchmark stream.")


async def _measure_prompt_eval(
    client: httpx.AsyncClient,
    model: str,
    prompt_tokens: int,
    repeats: int = REPEAT_PROMPT_EVAL,
) -> tuple[float, float]:
    """Return median (prompt-eval tok/s, elapsed_ms) across *repeats* runs.

    Prefers llama-server's ``timings.prompt_per_second``; falls back to
    ``prompt_tokens / wall`` (with max_tokens=1) for upstreams without it.
    """
    summary = await _measure_prompt_eval_summary(client, model, prompt_tokens, repeats)
    return summary.tok_s, summary.elapsed_ms


async def _measure_prompt_eval_summary(
    client: httpx.AsyncClient,
    model: str,
    prompt_tokens: int,
    repeats: int = REPEAT_PROMPT_EVAL,
    *,
    stream: bool = False,
) -> MeasurementSummary:
    base_prompt = _build_prompt(prompt_tokens)
    rates: list[float] = []
    elapsed: list[float] = []
    counts: list[int] = []
    any_estimated = False
    skipped_cached = 0
    for run_idx in range(repeats):
        prompt = _salted_prompt(base_prompt, run_idx, preserve_length=True)
        if stream:
            m = await _complete_stream(
                client, model, prompt, max_tokens=1, cache_prompt=False, is_chat=True
            )
            obj: dict[str, Any] = {"timings": m.timings, "usage": m.usage}
            fallback_s = m.ttft
        else:
            # cache_prompt=False so every run does a real full prefill.
            wall, obj = await _complete(client, model, prompt, max_tokens=1, cache_prompt=False)
            fallback_s = wall
        cached = _cached_prompt_tokens(obj)
        if cached > 0:
            log.warning(
                "skipping cached prompt-eval run %d/%d for %s (%d cached tokens)",
                run_idx + 1,
                repeats,
                model,
                cached,
            )
            skipped_cached += 1
            continue
        raw_timings = obj.get("timings")
        t = raw_timings if isinstance(raw_timings, dict) else {}
        exact_tokens = _measured_tokens(obj, "prompt_n", "prompt_tokens", prompt_tokens)
        exact_rate = _positive_float(t.get("prompt_per_second"))
        if exact_rate is not None:
            tok_s = exact_rate
            exact_ms = _positive_float(t.get("prompt_ms"))
            ms = exact_ms if exact_ms is not None else fallback_s * 1000
        elif fallback_s > 0:
            tok_s = exact_tokens / fallback_s
            ms = fallback_s * 1000
            any_estimated = True
        else:
            log.warning(
                "skipping prompt-eval run %d/%d for %s (non-positive elapsed time)",
                run_idx + 1,
                repeats,
                model,
            )
            continue
        rates.append(tok_s)
        elapsed.append(ms)
        counts.append(exact_tokens)
    return _summarise_measurements(
        rates, elapsed, counts, estimated=any_estimated, skipped_cached=skipped_cached
    )


async def _measure_generation(
    client: httpx.AsyncClient,
    model: str,
    gen_tokens: int,
    repeats: int = REPEAT_GENERATION,
) -> tuple[float, float]:
    """Return median (generation tok/s, elapsed_ms) across *repeats* runs.

    ``ignore_eos`` forces the model to emit the full ``gen_tokens`` instead
    of stopping early on a short reply. Prefers llama-server's
    ``timings.predicted_per_second`` (pure decode rate, excludes prefill);
    falls back to ``completion_tokens / wall`` for upstreams without timings.
    """
    summary = await _measure_generation_summary(client, model, gen_tokens, repeats)
    return summary.tok_s, summary.elapsed_ms


async def _measure_generation_summary(
    client: httpx.AsyncClient,
    model: str,
    gen_tokens: int,
    repeats: int = REPEAT_GENERATION,
    *,
    prompt_tokens: int = 0,
    stream: bool = False,
) -> MeasurementSummary:
    base = (
        _varied_prompt(prompt_tokens, seed=prompt_tokens) + _PROSE_LEAD
        if prompt_tokens > 0
        else "Hello"
    )
    rates: list[float] = []
    elapsed: list[float] = []
    counts: list[int] = []
    any_estimated = False
    skipped_cached = 0
    for run_idx in range(repeats):
        prompt = _salted_prompt(base, run_idx, preserve_length=False)
        fallback_s: float | None
        if stream:
            m = await _complete_stream(
                client,
                model,
                prompt,
                max_tokens=gen_tokens,
                ignore_eos=True,
                cache_prompt=False,
                is_chat=False,
            )
            obj: dict[str, Any] = {"timings": m.timings, "usage": m.usage}
            # Never fold prefill (m.wall) back into decode when chunk timing is absent.
            fallback_s = m.decode_s
        else:
            # Use the raw completions endpoint: ignore_eos past a chat template's
            # EOS can produce output that /v1/chat/completions refuses to parse.
            # cache_prompt=False ensures repeated runs do not time a cached prompt as fresh.
            wall, obj = await _complete(
                client,
                model,
                prompt,
                max_tokens=gen_tokens,
                ignore_eos=True,
                cache_prompt=False,
                is_chat=False,
            )
            fallback_s = wall
        cached = _cached_prompt_tokens(obj)
        if cached > 0:
            log.warning(
                "skipping cached generation run %d/%d for %s (%d cached tokens)",
                run_idx + 1,
                repeats,
                model,
                cached,
            )
            skipped_cached += 1
            continue
        raw_timings = obj.get("timings")
        t = raw_timings if isinstance(raw_timings, dict) else {}
        exact_tokens = _measured_tokens(obj, "predicted_n", "completion_tokens", gen_tokens)
        exact_rate = _positive_float(t.get("predicted_per_second"))
        if exact_rate is not None:
            tok_s = exact_rate
            exact_ms = _positive_float(t.get("predicted_ms"))
            ms = exact_ms if exact_ms is not None else (fallback_s or 0.0) * 1000
        elif fallback_s is not None and fallback_s > 0:
            tok_s = exact_tokens / fallback_s
            ms = fallback_s * 1000
            any_estimated = True
        else:
            log.warning(
                "skipping generation run %d/%d for %s (decode duration unavailable)",
                run_idx + 1,
                repeats,
                model,
            )
            continue
        rates.append(tok_s)
        elapsed.append(ms)
        counts.append(exact_tokens)
    return _summarise_measurements(
        rates, elapsed, counts, estimated=any_estimated, skipped_cached=skipped_cached
    )


async def _warmup_probe(
    client: httpx.AsyncClient,
    model: str,
    prompt_tokens: int = 32,
    gen_tokens: int = 8,
) -> tuple[float, bool | None]:
    """Run a tiny completion to warm the engine and detect whether it reports timings.

    Returns ``None`` for ``has_timings`` when warmup fails so a transient error
    does not flip a llama.cpp engine into streamed fallback mode.
    """
    t0 = time.perf_counter()
    prompt = _build_prompt(prompt_tokens)
    has_timings: bool | None = None
    try:
        _, obj = await _complete(client, model, prompt, max_tokens=gen_tokens)
        timings = obj.get("timings") if isinstance(obj, dict) else None
        has_timings = isinstance(timings, dict) and (
            _positive_float(timings.get("prompt_per_second")) is not None
            or _positive_float(timings.get("predicted_per_second")) is not None
        )
    except Exception as e:
        log.warning("warmup failed: %s", e)
    return time.perf_counter() - t0, has_timings


async def _warmup(
    client: httpx.AsyncClient,
    model: str,
    prompt_tokens: int = 32,
    gen_tokens: int = 8,
) -> float:
    """Run a tiny completion to absorb SYCL JIT. Returns elapsed seconds."""
    elapsed, _ = await _warmup_probe(client, model, prompt_tokens, gen_tokens)
    return elapsed


# ------------------------------------------------------------------
# Single-shot benchmark
# ------------------------------------------------------------------


async def benchmark_model(
    server_url: str,
    model_name: str,
    *,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    gen_prompt_tokens: int = 0,
    load: bool = True,
    cfg: Config | None = None,
) -> BenchmarkResult:
    """Run a full benchmark cycle for one model.

    Args:
        server_url: Base URL of arc-llama serve (e.g. http://127.0.0.1:11437)
        model_name: Registered model name
        prompt_tokens: Approximate prompt length to benchmark
        gen_tokens: Number of tokens to generate
        gen_prompt_tokens: Varied prompt length preceding generation (0 uses "Hello")
        load: Whether to preload the model via /admin/load
        cfg: Optional pre-loaded Config (used to read GPU info for VRAM)
    """
    if cfg is None:
        cfg = load_config()

    model = cfg.find_model(model_name)
    if model is None:
        return BenchmarkResult(
            model=model_name,
            ctx=0,
            cache_type_k="?",
            cache_type_v="?",
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            error=f"Model '{model_name}' not found in config",
        )

    recipe = model.launch_recipe()
    result = BenchmarkResult(
        model=model_name,
        ctx=recipe.ctx,
        cache_type_k=recipe.cache_type_k.value,
        cache_type_v=recipe.cache_type_v.value,
        prompt_tokens=prompt_tokens,
        gen_tokens=gen_tokens,
        engine=model.engine,
    )

    gpu = cfg.find_gpu(model.gpu_pci_slot)
    card_path = _find_drm_card(model.gpu_pci_slot) if gpu else None
    vram_before = _read_vram_used(card_path) if card_path else None
    vram_total = _read_vram_total(card_path) if card_path else None
    if vram_total is None and gpu is not None:
        vram_total = gpu.vram_mb  # detected at init time; good enough for %
    result.vram_total_mb = vram_total

    headers = (
        {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
    )
    headers[BENCHMARK_HEADER] = "1"
    from arc_llama.http_client import async_http_client

    async with (
        async_http_client(base_url=server_url, timeout=330.0, headers=headers) as client,
        hold_model(client, model_name, enabled=bool(model.idle_unload_minutes)),
    ):
        # Ensure model is loaded
        if load:
            log.info("loading %s ...", model_name)
            r = await client.post(f"/admin/load/{model_name}")
            if r.status_code != 200:
                result.error = f"Failed to load model: {r.status_code} {r.text}"
                return result

        # Warm-up (SYCL JIT) and probe whether the engine reports timings.
        log.info("warming up %s ...", model_name)
        result.jit_warmup_s, engine_has_timings = await _warmup_probe(client, model_name)
        use_stream = (model.engine != "llama_cpp" or engine_has_timings is False) and hasattr(
            client, "stream"
        )

        # Prompt eval
        log.info("benchmarking prompt-eval (%d tokens) ...", prompt_tokens)
        prompt_summary = await _measure_prompt_eval_summary(
            client, model_name, prompt_tokens, stream=use_stream
        )
        result.prompt_eval_estimated = prompt_summary.estimated
        if prompt_summary.samples:
            result.prompt_eval_tok_s = prompt_summary.tok_s
            result.prompt_eval_ms = prompt_summary.elapsed_ms
            result.measured_prompt_tokens = prompt_summary.token_count
            result.prompt_eval_samples = prompt_summary.samples
            result.prompt_eval_min_tok_s = prompt_summary.minimum
            result.prompt_eval_max_tok_s = prompt_summary.maximum

        # Generation
        log.info("benchmarking generation (%d tokens) ...", gen_tokens)
        generation_summary = await _measure_generation_summary(
            client, model_name, gen_tokens, prompt_tokens=gen_prompt_tokens, stream=use_stream
        )
        result.generation_estimated = generation_summary.estimated
        if generation_summary.samples:
            result.generation_tok_s = generation_summary.tok_s
            result.generation_ms = generation_summary.elapsed_ms
            result.measured_gen_tokens = generation_summary.token_count
            result.generation_samples = generation_summary.samples
            result.generation_min_tok_s = generation_summary.minimum
            result.generation_max_tok_s = generation_summary.maximum

        # Best-effort server status lookup for pid (VRAM readout) and engine build.
        pid, engine_build = await _backend_status_info(
            client, model.name, include_models_fallback=(model.engine != "llama_cpp")
        )
        if model.engine != "llama_cpp":
            result.engine_build = engine_build

        # VRAM after. amdgpu has a card-global counter; on Intel (xe/i915)
        # there is none, so fall back to the backend process's DRM fdinfo.
        vram_after = _read_vram_used(card_path) if card_path else None
        if vram_before is not None and vram_after is not None:
            result.vram_used_mb = vram_after - vram_before
        elif vram_after is not None:
            result.vram_used_mb = vram_after
        elif pid is not None:
            result.vram_used_mb = _read_pid_vram_mb(pid)

    return result


async def _backend_status_info(
    client: httpx.AsyncClient,
    model_name: str,
    *,
    include_models_fallback: bool = False,
) -> tuple[int | None, str | None]:
    """Ask the running arc-llama serve for a model's backend pid and probed engine build.

    Purely best-effort (feeds VRAM readout and non-llama.cpp build headers), so
    any failure or unexpected JSON shape returns (None, None).
    """
    pid: int | None = None
    build: str | None = None
    try:
        r = await client.get("/admin/status")
        if r.status_code == 200:
            payload = r.json()
            models = payload.get("models") if isinstance(payload, dict) else None
            if isinstance(models, list):
                for m in models:
                    if isinstance(m, dict) and m.get("name") == model_name:
                        raw_pid = m.get("pid")
                        if not isinstance(raw_pid, bool) and isinstance(raw_pid, (int, str)):
                            pid = _positive_int(raw_pid)
                        raw_build = m.get("engine_build")
                        if isinstance(raw_build, str) and raw_build.strip():
                            build = raw_build.strip()
                        break
    except Exception:
        pass
    if not build and include_models_fallback:
        try:
            r = await client.get("/v1/models")
            if r.status_code == 200:
                payload = r.json()
                items = payload.get("data") if isinstance(payload, dict) else None
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and item.get("id") == model_name:
                            meta = item.get("metadata")
                            raw_build = meta.get("engine_build") if isinstance(meta, dict) else None
                            if isinstance(raw_build, str) and raw_build.strip():
                                build = raw_build.strip()
                            break
        except Exception:
            pass
    return pid, build


async def _backend_pid(client: httpx.AsyncClient, model_name: str) -> int | None:
    """Ask the running arc-llama serve for the backend pid of a model."""
    pid, _ = await _backend_status_info(client, model_name)
    return pid


# ------------------------------------------------------------------
# Sweep
# ------------------------------------------------------------------


async def benchmark_sweep(
    server_url: str,
    model_name: str,
    *,
    ctx_values: list[int],
    kv_types: list[str],
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    cfg: Config | None = None,
) -> list[BenchmarkResult]:
    """Run benchmark across multiple ctx + KV configurations.

    Each config is applied via /admin/models/{name}/edit, benchmarked,
    then reverted to the original if desired.
    """
    if cfg is None:
        cfg = load_config()

    model = cfg.find_model(model_name)
    if model is None:
        return [
            BenchmarkResult(
                model=model_name,
                ctx=0,
                cache_type_k="?",
                cache_type_v="?",
                prompt_tokens=prompt_tokens,
                gen_tokens=gen_tokens,
                error=f"Model '{model_name}' not found in config",
            )
        ]

    from arc_llama.engines import engine_capabilities

    engine_caps = engine_capabilities(model)
    if not engine_caps.supports_benchmark_sweep:
        return [
            BenchmarkResult(
                model=model_name,
                ctx=0,
                cache_type_k="?",
                cache_type_v="?",
                prompt_tokens=prompt_tokens,
                gen_tokens=gen_tokens,
                error=engine_caps.no_tuning_reason,
            )
        ]

    original_recipe = dict(model.recipe or {})
    results: list[BenchmarkResult] = []

    headers = (
        {"Authorization": f"Bearer {cfg.server.admin_token}"} if cfg.server.admin_token else {}
    )
    from arc_llama.http_client import async_http_client

    async with (
        async_http_client(base_url=server_url, timeout=330.0, headers=headers) as client,
        hold_model(client, model_name, enabled=bool(model.idle_unload_minutes)),
    ):
        edited = False
        try:
            for ctx in ctx_values:
                for kv in kv_types:
                    # Apply config as a non-persisted trial edit so an interrupted
                    # sweep never overwrites the saved recipe on disk.
                    edit_body = {
                        "ctx": ctx,
                        "cache_type_k": kv,
                        "cache_type_v": kv,
                        "persist": False,
                    }
                    r = await client.post(f"/admin/models/{model_name}/edit", json=edit_body)
                    if r.status_code != 200:
                        results.append(
                            BenchmarkResult(
                                model=model_name,
                                ctx=ctx,
                                cache_type_k=kv,
                                cache_type_v=kv,
                                prompt_tokens=prompt_tokens,
                                gen_tokens=gen_tokens,
                                error=f"Edit failed: {r.status_code} {r.text}",
                            )
                        )
                        continue
                    edited = True

                    # Benchmark
                    res = await benchmark_model(
                        server_url,
                        model_name,
                        prompt_tokens=prompt_tokens,
                        gen_tokens=gen_tokens,
                        load=True,
                        cfg=cfg,
                    )
                    # Override result fields to reflect the sweep config, not the original recipe.
                    res.ctx = ctx
                    res.cache_type_k = kv
                    res.cache_type_v = kv
                    results.append(res)
        finally:
            if edited:
                restore_keys = ("ctx", "cache_type_k", "cache_type_v", "parallel")
                restore_body: dict[str, Any] = {
                    k: v for k, v in original_recipe.items() if k in restore_keys
                }
                if restore_body:
                    # Only persist when the original recipe already had every
                    # swept key; otherwise keep disk untouched so omitted keys
                    # are not written back with trial values.
                    if not all(k in original_recipe for k in ("ctx", "cache_type_k", "cache_type_v")):
                        restore_body["persist"] = False
                    try:
                        resp = await client.post(
                            f"/admin/models/{model_name}/edit",
                            json=restore_body,
                            timeout=30.0,
                        )
                        if resp.status_code != 200:
                            log.warning(
                                "benchmark_sweep %s: failed to restore original recipe (%s %s)",
                                model_name,
                                resp.status_code,
                                resp.text,
                            )
                    except Exception:  # noqa: BLE001 - best-effort restore must not mask original error
                        log.warning(
                            "benchmark_sweep %s: failed to restore original recipe",
                            model_name,
                            exc_info=True,
                        )

    return results


# ------------------------------------------------------------------
# Formatting
# ------------------------------------------------------------------


def _fmt_speed(tok_s: float | None, *, estimated: bool = False) -> str:
    if tok_s is None:
        return "—"
    if estimated:
        return f"{f'~{tok_s:.1f}':>7} tok/s"
    return f"{tok_s:>6.1f} tok/s"


def _fmt_time(ms: float | None) -> str:
    if ms is None:
        return "—"
    if ms < 1000:
        return f"{ms:>5.0f} ms"
    return f"{ms / 1000:>5.2f} s"


def _fmt_vram(used_mb: int | None, total_mb: int | None) -> str:
    if used_mb is None or total_mb is None:
        return "—"
    pct = round(used_mb / total_mb * 100, 1)
    return f"{used_mb / 1024:.1f} GB / {total_mb / 1024:.1f} GB  ({pct}%)"


# ------------------------------------------------------------------
# Generation at context depth
# ------------------------------------------------------------------

DEFAULT_DEPTHS = (0, 4096, 16384, 32768)


@dataclass
class DepthResult:
    """Decode speed after a prefill of ``depth`` tokens."""

    depth: int
    measured_depth: int | None = None
    prompt_eval_tok_s: float | None = None
    generation_tok_s: float | None = None
    generated_tokens: int | None = None
    error: str | None = None
    prompt_eval_estimated: bool = False
    generation_estimated: bool = False
    cached_prompt_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def usable_depths(
    depths: list[int], ctx: int | None, gen_tokens: int
) -> tuple[list[int], list[int]]:
    """Split requested depths into (runnable, skipped) for a model's context.

    A depth is runnable when the prefill plus the generated tokens plus a
    small template allowance still fits in ``ctx``.
    """
    if not ctx:
        return sorted(set(depths)), []
    limit = ctx - gen_tokens - 64
    keep = sorted({d for d in depths if 0 <= d <= limit})
    skipped = sorted({d for d in depths if d > limit})
    return keep, skipped


async def benchmark_depths(
    server_url: str,
    model_name: str,
    depths: list[int],
    *,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    client: httpx.AsyncClient | None = None,
    headers: dict[str, str] | None = None,
    idle_unload_minutes: int = 0,
    engine: str = "llama_cpp",
    engine_build_out: list[str] | None = None,
) -> list[DepthResult]:
    """Measure generation speed after prefilling ``depth`` tokens.

    The default benchmark decodes after a one-word prompt, which flatters
    every model: attention cost grows with the context already in the KV
    cache, so real chats and agent loops slow down as they get longer. Each
    depth runs one uncached prefill followed by ``gen_tokens`` forced
    tokens and reports llama-server's own prompt and decode rates (or
    stream-separated clock estimates marked ``~`` when timings are omitted).
    """
    from arc_llama.http_client import async_http_client

    own = client is None
    http = client or async_http_client(base_url=server_url, timeout=900.0, headers=headers)
    results: list[DepthResult] = []
    try:
        async with hold_model(http, model_name, enabled=bool(idle_unload_minutes)):
            _, engine_has_timings = await _warmup_probe(http, model_name)
            use_stream = (engine != "llama_cpp" or engine_has_timings is False) and hasattr(
                http, "stream"
            )
            for idx, depth in enumerate(depths):
                row = DepthResult(depth=depth)
                base = _varied_prompt(depth, seed=depth) + _PROSE_LEAD if depth > 0 else "Hello"
                prompt = _salted_prompt(base, idx, preserve_length=False)
                try:
                    fallback_pp: float | None = None
                    fallback_tg: float | None = None
                    if use_stream:
                        m = await _complete_stream(
                            http,
                            model_name,
                            prompt,
                            max_tokens=gen_tokens,
                            ignore_eos=True,
                            cache_prompt=False,
                            is_chat=False,
                        )
                        obj: dict[str, Any] = {"timings": m.timings, "usage": m.usage}
                        fallback_pp = m.ttft
                        # Never fold prefill (m.wall) back into decode when chunk timing is absent.
                        fallback_tg = m.decode_s
                    else:
                        wall, obj = await _complete(
                            http,
                            model_name,
                            prompt,
                            max_tokens=gen_tokens,
                            ignore_eos=True,
                            cache_prompt=False,
                            is_chat=False,
                        )
                        fallback_tg = wall
                    raw_timings = obj.get("timings")
                    timings = raw_timings if isinstance(raw_timings, dict) else {}
                    cached = _cached_prompt_tokens(obj)
                    row.measured_depth = _measured_tokens(obj, "prompt_n", "prompt_tokens", depth)
                    row.generated_tokens = _measured_tokens(
                        obj, "predicted_n", "completion_tokens", gen_tokens
                    )
                    if depth > 0 and cached > 0:
                        log.warning(
                            "depth %d for %s reported %d cached prompt tokens; excluding prefill speed",
                            depth,
                            model_name,
                            cached,
                        )
                        row.cached_prompt_tokens = cached
                    else:
                        exact_pp = _positive_float(timings.get("prompt_per_second"))
                        if exact_pp is not None:
                            row.prompt_eval_tok_s = exact_pp
                        elif fallback_pp is not None and fallback_pp > 0 and row.measured_depth:
                            row.prompt_eval_tok_s = row.measured_depth / fallback_pp
                            row.prompt_eval_estimated = True
                    exact_tg = _positive_float(timings.get("predicted_per_second"))
                    if exact_tg is not None:
                        row.generation_tok_s = exact_tg
                    elif fallback_tg is not None and fallback_tg > 0 and row.generated_tokens:
                        row.generation_tok_s = row.generated_tokens / fallback_tg
                        row.generation_estimated = True
                except Exception as exc:  # noqa: BLE001 - report per depth, keep going
                    row.error = str(exc)[:200]
                    results.append(row)
                    continue
                results.append(row)
            if engine != "llama_cpp" and engine_build_out is not None:
                _, build = await _backend_status_info(
                    http, model_name, include_models_fallback=True
                )
                if build:
                    engine_build_out.append(build)
            return results
    finally:
        if own:
            await http.aclose()


def print_depth_table(model: str, results: list[DepthResult], skipped: list[int]) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title=f"Generation at context depth: {model}")
    table.add_column("Depth", justify="right")
    table.add_column("Prefill tok/s", justify="right")
    table.add_column("Decode tok/s", justify="right")
    table.add_column("vs. empty", justify="right")
    base = next((r.generation_tok_s for r in results if r.generation_tok_s and not r.error), None)
    for r in results:
        if r.error:
            table.add_row(f"{r.depth:,}", "-", "-", f"[red]{r.error}[/red]")
            continue
        ratio = f"{r.generation_tok_s / base * 100:.0f}%" if base and r.generation_tok_s else "-"
        table.add_row(
            f"{r.measured_depth or r.depth:,}",
            _fmt_speed(r.prompt_eval_tok_s, estimated=r.prompt_eval_estimated),
            _fmt_speed(r.generation_tok_s, estimated=r.generation_estimated),
            ratio,
        )
    console.print(table)
    if skipped:
        console.print(
            f"[dim]Skipped depths beyond the model's context: {', '.join(map(str, skipped))}[/dim]"
        )


def print_result(result: BenchmarkResult) -> None:
    """Pretty-print a single BenchmarkResult to the console."""
    from rich.console import Console

    from arc_llama.engines import engine_capabilities

    console = Console()
    if result.error:
        console.print(f"\n[red]Benchmark failed for {result.model}: {result.error}[/red]")
        return

    console.print(f"\n[bold]Benchmark: {result.model}[/bold]")
    if result.engine == "llama_cpp":
        console.print(f"  Recipe:   ctx={result.ctx}, KV={result.cache_type_k}/{result.cache_type_v}")
    else:
        label = engine_capabilities(result.engine).label
        if result.engine_build:
            console.print(f"  Engine:   {label} ({result.engine_build})")
        else:
            console.print(f"  Engine:   {label}")
    prompt_count = result.measured_prompt_tokens or result.prompt_tokens
    gen_count = result.measured_gen_tokens or result.gen_tokens
    console.print(f"  Prompt:   {prompt_count} measured tokens")
    console.print(f"  Generate: {gen_count} measured tokens")
    if result.jit_warmup_s is not None:
        suffix = " (SYCL JIT)" if result.engine == "llama_cpp" else ""
        console.print(f"  Warm-up:  {result.jit_warmup_s:.1f}s{suffix}")
    console.print(
        f"  Prompt-eval:  {_fmt_speed(result.prompt_eval_tok_s, estimated=result.prompt_eval_estimated)}  |  {_fmt_time(result.prompt_eval_ms)}"
    )
    console.print(
        f"  Generation:   {_fmt_speed(result.generation_tok_s, estimated=result.generation_estimated)}  |  {_fmt_time(result.generation_ms)}"
    )
    if result.prompt_eval_samples:
        console.print(
            f"  Prompt range: {_fmt_speed(result.prompt_eval_min_tok_s, estimated=result.prompt_eval_estimated)} .. "
            f"{_fmt_speed(result.prompt_eval_max_tok_s, estimated=result.prompt_eval_estimated)} "
            f"({len(result.prompt_eval_samples)} runs)"
        )
    if result.generation_samples:
        console.print(
            f"  Gen range:    {_fmt_speed(result.generation_min_tok_s, estimated=result.generation_estimated)} .. "
            f"{_fmt_speed(result.generation_max_tok_s, estimated=result.generation_estimated)} "
            f"({len(result.generation_samples)} runs)"
        )
    console.print(f"  VRAM:         {_fmt_vram(result.vram_used_mb, result.vram_total_mb)}")


def print_sweep_table(results: list[BenchmarkResult]) -> None:
    """Print a markdown-style table for a sweep run."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Benchmark Sweep")
    table.add_column("ctx")
    table.add_column("KV")
    table.add_column("Prompt-eval")
    table.add_column("Generation")
    table.add_column("VRAM")
    table.add_column("Fit")

    for r in results:
        if r.error:
            table.add_row(
                str(r.ctx),
                f"{r.cache_type_k}/{r.cache_type_v}",
                "[red]error[/red]",
                "",
                "",
                "✗",
            )
            continue
        fit = "✓" if (r.vram_pct is None or r.vram_pct < 95) else "⚠"
        table.add_row(
            str(r.ctx),
            f"{r.cache_type_k}/{r.cache_type_v}",
            _fmt_speed(r.prompt_eval_tok_s, estimated=r.prompt_eval_estimated),
            _fmt_speed(r.generation_tok_s, estimated=r.generation_estimated),
            _fmt_vram(r.vram_used_mb, r.vram_total_mb),
            fit,
        )
    console.print(table)


# ------------------------------------------------------------------
# `arc-llama bench`: one fixed run whose numbers compare across setups
# ------------------------------------------------------------------

BENCH_DEPTHS = (512, 16384)


def llama_cpp_build(binary: str, *, oneapi_setvars: str | None = None) -> str | None:
    """``b12243 (abc1234)`` from ``llama-server --version``, or None.

    *oneapi_setvars* is the configured ``paths.oneapi_setvars``; a failed probe retries with it.
    """
    import subprocess

    from arc_llama.platform_checks import sycl_runtime_error_hint
    from arc_llama.server_caps import _env_with_oneapi

    env = None
    for attempt in range(2):
        try:
            out = subprocess.run(
                [binary, "--version"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=20, env=env
            )
        except (OSError, subprocess.SubprocessError):
            return None
        text = (out.stdout or "") + (out.stderr or "")
        # "version: 12243 (abc1234)" before b12243, "version: 0.9.0-dev (build 12243, commit abc1234)" after
        m = re.search(r"version: (\d+) \((\w+)\)", text) or re.search(r"\(build (\d+), commit (\w+)\)", text)
        if m:
            return f"b{m.group(1)} ({m.group(2)})"
        # A SYCL build outside a oneAPI shell can't load its libraries; source setvars once.
        hint = sycl_runtime_error_hint(text)
        if attempt == 1:
            if hint:
                log.warning("%s", hint)
            return None
        env = (_env_with_oneapi(None, force=True, oneapi_setvars=oneapi_setvars) if hint else
               _env_with_oneapi(None, oneapi_setvars=oneapi_setvars) if "error while loading shared libraries" in text else None)
        if env is None:
            if hint:
                log.warning("%s", hint)
            return None
    return None


def bench_lines(
    cfg: Config,
    model_name: str,
    results: list[DepthResult],
    skipped: list[int],
    *,
    engine_build: str | None = None,
) -> list[str]:
    """Plain text for `arc-llama bench`. No paths, user names or host names."""
    from arc_llama import __version__
    from arc_llama.engines import engine_capabilities
    from arc_llama.launcher import model_backend
    from arc_llama.runtime_pin import LLAMA_CPP_BUILD

    model = cfg.find_model(model_name)
    assert model is not None
    gpu = next((g for g in cfg.gpus if g.pci_slot == model.gpu_pci_slot), None)
    gpu_desc = f"{gpu.name or 'Intel GPU'} ({gpu.arch}, {gpu.vram_mb or '?'} MiB)" if gpu else "unknown GPU"
    if model.engine != "llama_cpp":
        label = engine_capabilities(model).label
        build_label = engine_build.strip() if isinstance(engine_build, str) and engine_build.strip() else "build not reported"
        lines = [
            f"Arc Llama: {__version__}",
            f"Model: {model.name} ({Path(model.path).name})",
            f"Backend: {label} on {gpu_desc}",
            f"{label}: {build_label}",
        ]
    else:
        recipe = model.recipe or {}
        backend = model_backend(cfg, model, gpu).value if gpu else "unknown"
        binary = model.llama_server or cfg.paths.llama_server
        build = (llama_cpp_build(binary, oneapi_setvars=getattr(cfg.paths, "oneapi_setvars", None)) if binary else None) or f"unknown (pinned {LLAMA_CPP_BUILD})"
        kv = f"{recipe.get('cache_type_k', 'f16')}/{recipe.get('cache_type_v', 'f16')}"
        spec = recipe.get("spec_type") or "off"
        lines = [
            f"Arc Llama: {__version__}",
            f"Model: {model.name} ({Path(model.path).name})",
            f"Backend: {backend} on {gpu_desc}",
            f"llama.cpp: {build}",
            f"Settings: ctx {recipe.get('ctx', 'default')}, KV {kv}, "
            f"flash attention {recipe.get('flash_attn', 'auto')}, speculation {spec}",
        ]
    for r in results:
        label = f"Prompt {r.measured_depth or r.depth}"
        if r.error:
            lines.append(f"{label}: failed ({r.error})")
            continue
        pp_prefix = "~" if r.prompt_eval_estimated else ""
        tg_prefix = "~" if r.generation_estimated else ""
        pp = f"{pp_prefix}{r.prompt_eval_tok_s:.1f}" if r.prompt_eval_tok_s else "?"
        tg = f"{tg_prefix}{r.generation_tok_s:.1f}" if r.generation_tok_s else "?"
        lines.append(f"{label}: prefill {pp} tok/s, decode {tg} tok/s")
    lines += [f"Prompt {d}: skipped, larger than the model's context" for d in skipped]
    return lines
