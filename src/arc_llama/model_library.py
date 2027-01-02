"""Model library: Hugging Face search with fit badges, downloads, disk usage.

Backs the dashboard's library panel. Network access goes through
``huggingface_hub`` only when the user searches or downloads; nothing here
runs at startup.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from arc_llama import bline_runtime
from arc_llama.config import Config, ModelConfig
from arc_llama.gguf_meta import (
    gguf_shards,
    kv_bytes_f16_at_ctx_from_meta,
    parse_gguf_header_prefix,
    remote_header_weight_summary,
    split_info,
)
from arc_llama.models import is_auxiliary_gguf, is_draft_gguf, is_mmproj_gguf, pick_repo_mmproj
from arc_llama.recipes import KVCacheType, estimate_kv_bytes

log = logging.getLogger("arc_llama.model_library")

_QUANT_RE = re.compile(
    r"(UD-)?(IQ\d[A-Z0-9_]*|Q\d[A-Z0-9_]*|MXFP4[A-Z0-9_]*|BF16|F16|F32)", re.IGNORECASE
)
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
# Allowances matching the router's admission estimate.
_COMPUTE_MB = 768
_SAFETY_MB = 768 if sys.platform == "win32" else 256
# Context sizes behind the badges: "fits" leaves room for a 16k chat,
# "tight" only for a 4k one.
FIT_CTX = 16384
TIGHT_CTX = 4096


def quant_label(filename: str) -> str:
    match = _QUANT_RE.search(Path(filename).name)
    return match.group(0).upper() if match else "unknown"


# Leave host RAM headroom for the OS and buffers before promising MoE partial offload.
_HOST_RAM_HEADROOM_MB = 4096
_REMOTE_HEADER_INITIAL_BYTES = 262_144
_REMOTE_HEADER_MAX_BYTES = 32 * 1024 * 1024
_HEADER_CACHE: dict[tuple[str, str, str], dict[str, Any] | None] = {}
_HEADER_LOCK = threading.Lock()
_HEADER_CACHE_MAX = 256
_DOWNLOAD_SIZE_CACHE: dict[tuple[str, str], int] = {}
_DOWNLOAD_SIZE_LOCK = threading.Lock()
_DOWNLOAD_SIZE_CACHE_MAX = 256


def _kv_bytes_for_header(
    ctx: int,
    kv_type: KVCacheType,
    header_summary: dict[str, Any] | None,
) -> int:
    if header_summary and header_summary.get("meta"):
        f16_bytes = kv_bytes_f16_at_ctx_from_meta(header_summary["meta"], ctx)
        if f16_bytes is not None:
            ratio = {KVCacheType.F16: 1.0, KVCacheType.Q8_0: 0.5, KVCacheType.Q4_0: 0.25}.get(
                kv_type, 0.5
            )
            return int(f16_bytes * ratio)
    return estimate_kv_bytes(ctx, kv_type)


def gpu_weight_mb_from_header(size_mb: int, header_summary: dict[str, Any] | None) -> int:
    """Subtract host-only per-layer input embedding tables when the header tensor table is complete."""
    if not header_summary or not header_summary.get("has_per_layer_embd"):
        return size_mb
    if not header_summary.get("complete_tensors"):
        return size_mb
    host_only_mb = int(header_summary.get("host_only_bytes") or 0) // 1_048_576
    if host_only_mb <= 0 or host_only_mb >= size_mb:
        return size_mb
    return size_mb - host_only_mb


def mmproj_gpu_mb(mmproj_size_mb: int) -> int:
    """Vision projector VRAM allowance matching router.mmproj_vram_mb (file + 25%)."""
    return (mmproj_size_mb * 5 + 3) // 4 if mmproj_size_mb > 0 else 0


def memory_need_mb(
    size_mb: int,
    ctx: int = FIT_CTX,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    *,
    header_summary: dict[str, Any] | None = None,
    mmproj_size_mb: int = 0,
) -> int:
    """GPU memory for a model file of ``size_mb`` plus a ``ctx``-token conversation.

    ``kv_type`` is the cache a new model would get on this GPU and backend
    (see :func:`arc_llama.recipes.new_model_kv_type`). When ``header_summary``
    is supplied, host-only per-layer embedding tables are subtracted and the
    model's real KV geometry is used when available.
    """
    weight_mb = gpu_weight_mb_from_header(size_mb, header_summary)
    kv = _kv_bytes_for_header(ctx, kv_type, header_summary) // 1_048_576
    return weight_mb + mmproj_gpu_mb(mmproj_size_mb) + kv + _COMPUTE_MB + _SAFETY_MB


def _can_moe_offload(
    size_mb: int,
    vram_mb: int,
    kv_type: KVCacheType,
    header_summary: dict[str, Any] | None,
    system_ram_mib: int | None,
    *,
    shards: int = 1,
    mmproj_size_mb: int = 0,
) -> bool:
    if not header_summary or not header_summary.get("is_moe") or not system_ram_mib:
        return False
    weight_mb = gpu_weight_mb_from_header(size_mb, header_summary)
    kv_mb = _kv_bytes_for_header(TIGHT_CTX, kv_type, header_summary) // 1_048_576
    fixed_mb = kv_mb + mmproj_gpu_mb(mmproj_size_mb) + _COMPUTE_MB + _SAFETY_MB
    overflow_mb = weight_mb + fixed_mb - vram_mb
    if overflow_mb <= 0:
        return False
    host_only_mb = (
        int(header_summary.get("host_only_bytes") or 0) // 1_048_576
        if header_summary.get("has_per_layer_embd") and header_summary.get("complete_tensors")
        else 0
    )
    expert_bytes = int(header_summary.get("expert_bytes") or 0)
    # For single-file GGUFs with a complete tensor table, require routed experts to cover overflow.
    # Split GGUFs only expose shard 1's tensor table in a single remote header read.
    if shards == 1 and header_summary.get("complete_tensors"):
        if overflow_mb > expert_bytes // 1_048_576:
            return False
    elif shards == 1 and header_summary.get("expert_share") is not None:
        estimated_expert_mb = int(weight_mb * float(header_summary["expert_share"]))
        if overflow_mb > estimated_expert_mb:
            return False
    return (overflow_mb + host_only_mb + _HOST_RAM_HEADROOM_MB) <= system_ram_mib


def fit_badge(
    size_mb: int,
    vram_mb: int | None,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    *,
    header_summary: dict[str, Any] | None = None,
    system_ram_mib: int | None = None,
    shards: int = 1,
    mmproj_size_mb: int = 0,
) -> str:
    """``fits``, ``tight``, ``offload``, ``too_big``, or ``unknown`` for a model of ``size_mb``.

    Uses remote GGUF header metadata when provided; falls back to the generic
    file-size estimate when the header could not be read.
    """
    if not vram_mb:
        return "unknown"
    # "fits" keeps 10% of the card free for the driver, desktop, and
    # estimate error; "tight" only promises a short context.
    if memory_need_mb(size_mb, FIT_CTX, kv_type, header_summary=header_summary, mmproj_size_mb=mmproj_size_mb) <= vram_mb * 0.9:
        return "fits"
    if memory_need_mb(size_mb, TIGHT_CTX, kv_type, header_summary=header_summary, mmproj_size_mb=mmproj_size_mb) <= vram_mb:
        return "tight"
    if _can_moe_offload(size_mb, vram_mb, kv_type, header_summary, system_ram_mib, shards=shards, mmproj_size_mb=mmproj_size_mb):
        return "offload"
    return "too_big"


def _fetch_remote_header_bytes(repo: str, file: str, revision: str, max_bytes: int) -> bytes:
    from arc_llama.compatibility_io import remote_header

    return asyncio.run(remote_header(repo, file, revision, max_bytes=max_bytes))


def fetch_remote_header_summary(
    repo: str,
    file: str,
    revision: str | None,
    *,
    fetch_fn: Any = None,
) -> dict[str, Any] | None:
    """Read and summarize a remote GGUF header with a 32 MiB cap for per-layer tables."""
    if not revision:
        return None
    cache_key = (repo, file, revision)
    if fetch_fn is None:
        with _HEADER_LOCK:
            if cache_key in _HEADER_CACHE:
                return _HEADER_CACHE[cache_key]
    reader = fetch_fn or _fetch_remote_header_bytes
    summary: dict[str, Any] | None = None
    try:
        prefix = reader(repo, file, revision, _REMOTE_HEADER_INITIAL_BYTES)
        parsed_prefix = parse_gguf_header_prefix(prefix)
        summary = remote_header_weight_summary(prefix)
        # Re-read further (up to 32 MiB) only when a valid GGUF v2/v3 header actually truncated.
        should_extend = bool(
            parsed_prefix["needs_more_bytes"]
            and not parsed_prefix["complete_tensors"]
            and (
                summary is None
                or summary.get("has_per_layer_embd")
                or summary.get("is_moe")
            )
        )
        if should_extend:
            extended = reader(repo, file, revision, _REMOTE_HEADER_MAX_BYTES)
            summary = remote_header_weight_summary(extended) or summary
    except Exception as exc:  # noqa: BLE001 - network/range read fallback keeps file-size badge
        log.debug("remote GGUF header read failed for %s/%s@%s: %s", repo, file, revision, type(exc).__name__)
        if fetch_fn is None:
            with _HEADER_LOCK:
                if len(_HEADER_CACHE) >= _HEADER_CACHE_MAX:
                    _HEADER_CACHE.pop(next(iter(_HEADER_CACHE)))
                _HEADER_CACHE[cache_key] = None
        return None
    if fetch_fn is None:
        with _HEADER_LOCK:
            if cache_key not in _HEADER_CACHE and len(_HEADER_CACHE) >= _HEADER_CACHE_MAX:
                _HEADER_CACHE.pop(next(iter(_HEADER_CACHE)))
            _HEADER_CACHE[cache_key] = summary
    return summary


@dataclass
class QuantOption:
    file: str
    """Path to pass to the download (the first shard of a split model)."""
    quant: str
    size_mb: int
    shards: int = 1
    fit: str = "unknown"
    need_mb: int = 0
    """Estimated GPU memory in use: the file plus the conversation its badge promises."""
    gpu_size_mb: int = 0
    """Weight footprint on GPU after subtracting host-only tables (0 means same as size_mb)."""
    mmproj_file: str | None = None
    mmproj_size_mb: int = 0
    """Companion vision projector file and size in MiB (separate from size_mb; included in download_size_mb)."""
    download_size_mb: int = 0
    """Total download size in MiB including split shards and companion vision projector."""


@dataclass
class DraftOption:
    file: str
    quant: str
    size_mb: int
    kind: str
    """One of ``dflash``, ``mtp``, ``eagle``, ``medusa``, or ``draft``."""
    repo: str | None = None


_DRAFT_BITS_RE = re.compile(r"^(?:UD-)?I?Q([1-8])(?:_|$)")
_DRAFT_KIND_RANK = {"dflash": 0, "mtp": 1, "eagle": 2, "medusa": 3, "draft": 4}


def _draft_kind(filename: str) -> str:
    lowered = Path(filename).name.lower()
    prefix_match = re.match(r"^(mtp|dflash\d*|draft|eagle|medusa)[-_.]", lowered)
    if prefix_match:
        token = prefix_match.group(1)
        return "dflash" if token.startswith("dflash") else token
    if re.search(r"[-_.]mtp\.gguf$", lowered):
        return "mtp"
    for token, kind in (
        ("dflash", "dflash"),
        ("mtp", "mtp"),
        ("eagle", "eagle"),
        ("medusa", "medusa"),
    ):
        if token in lowered:
            return kind
    return "draft"


def _draft_bits(quant: str) -> int | None:
    code = quant.upper()
    match = _DRAFT_BITS_RE.match(code)
    if match:
        return int(match.group(1))
    return 4 if code.startswith("MXFP4") else None


def group_draft_files(
    files: list[tuple[str, int | None]],
    *,
    repo: str | None = None,
) -> list[DraftOption]:
    """Extract speculative-decoding draft GGUF options from a repo's ``(path, size)`` list."""
    sizes = {name: size or 0 for name, size in files if name.lower().endswith(".gguf")}
    drafts: list[DraftOption] = []
    for name in sorted(sizes):
        if not is_draft_gguf(name):
            continue
        shards = [name]
        info = split_info(name)
        if info is not None:
            folder = str(Path(name).parent).replace("\\", "/")
            prefix = "" if folder == "." else folder + "/"
            shards = [prefix + p.name for p in gguf_shards(name)]
        size_mb = sum(sizes.get(s, 0) for s in shards) // 1_048_576
        drafts.append(
            DraftOption(
                file=name,
                quant=quant_label(name),
                size_mb=size_mb,
                kind=_draft_kind(name),
                repo=repo,
            )
        )
    drafts.sort(key=lambda d: (d.size_mb, d.file))
    return drafts


def pick_draft_option(drafts: list[DraftOption]) -> DraftOption | None:
    """Pick the best companion draft file: prefer dflash > mtp > others, 4-bit K-quant first."""
    usable = [d for d in drafts if d.size_mb > 0]
    if not usable:
        return None

    def rank(d: DraftOption) -> tuple[int, int, int, int, str]:
        kind_rank = _DRAFT_KIND_RANK.get(d.kind, 4)
        bits = _draft_bits(d.quant)
        if bits == 4 and "_K" in d.quant.upper():
            quant_rank = 0
        elif bits == 4:
            quant_rank = 1
        elif bits is not None:
            quant_rank = 2
        else:
            quant_rank = 3
        return (kind_rank, quant_rank, d.size_mb, 0 if d.quant != "unknown" else 1, d.file)

    return min(usable, key=rank)


def _option_file_bytes(name: str, sizes: dict[str, int]) -> tuple[list[str], int, str | None, int]:
    shards = [name]
    info = split_info(name)
    if info is not None:
        folder = str(Path(name).parent).replace("\\", "/")
        prefix = "" if folder == "." else folder + "/"
        shards = [prefix + p.name for p in gguf_shards(name)]
    main_bytes = sum(sizes[s] for s in shards) if all(sizes.get(s, 0) > 0 for s in shards) else 0
    mmproj_file = pick_repo_mmproj(name, list(sizes))
    mmproj_bytes = sizes.get(mmproj_file, 0) if mmproj_file else 0
    return shards, main_bytes, mmproj_file, mmproj_bytes


def remember_repo_download_sizes(repo: str, files: list[tuple[str, int | None]]) -> None:
    """Cache exact main+shard+mmproj byte totals from repo metadata for DownloadManager checks."""
    sizes = {name: int(size or 0) for name, size in files if name.lower().endswith(".gguf")}
    entries: dict[tuple[str, str], int] = {}
    stale: list[tuple[str, str]] = []
    for name in sizes:
        if is_auxiliary_gguf(Path(name).name) or is_draft_gguf(name):
            continue
        _shards, main_bytes, mmproj_file, mmproj_bytes = _option_file_bytes(name, sizes)
        if main_bytes > 0 and (not mmproj_file or mmproj_bytes > 0):
            entries[(repo, name)] = main_bytes + mmproj_bytes
        else:
            stale.append((repo, name))
    if not entries and not stale:
        return
    with _DOWNLOAD_SIZE_LOCK:
        for key in stale:
            _DOWNLOAD_SIZE_CACHE.pop(key, None)
        for key, value in entries.items():
            if key not in _DOWNLOAD_SIZE_CACHE and len(_DOWNLOAD_SIZE_CACHE) >= _DOWNLOAD_SIZE_CACHE_MAX:
                _DOWNLOAD_SIZE_CACHE.pop(next(iter(_DOWNLOAD_SIZE_CACHE)))
            _DOWNLOAD_SIZE_CACHE[key] = value


def cached_download_bytes(repo: str, file: str) -> int | None:
    """Return cached exact download bytes (including companion vision projector), if known."""
    with _DOWNLOAD_SIZE_LOCK:
        return _DOWNLOAD_SIZE_CACHE.get((repo, file))


def group_repo_files(
    files: list[tuple[str, int | None]],
    vram_mb: int | None,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    *,
    system_ram_mib: int | None = None,
    header_summaries: dict[str, dict[str, Any] | None] | None = None,
) -> tuple[list[QuantOption], bool]:
    """Turn a repo's ``(path, size)`` list into downloadable options.

    Split shards fold into their first shard with the summed size; projectors
    and other auxiliary/draft GGUFs are not main options.
    Returns ``(options sorted by size, has_vision)``.
    """
    sizes = {name: int(size or 0) for name, size in files if name.lower().endswith(".gguf")}
    vision = any(is_mmproj_gguf(name) for name in sizes)
    options: list[QuantOption] = []
    for name in sorted(sizes):
        if is_auxiliary_gguf(Path(name).name) or is_draft_gguf(name):
            continue
        shards, main_bytes, mmproj_file, mmproj_bytes = _option_file_bytes(name, sizes)
        size_mb = main_bytes // 1_048_576
        mmproj_mb = mmproj_bytes // 1_048_576 if mmproj_file else 0
        options.append(
            QuantOption(
                file=name,
                quant=quant_label(name),
                size_mb=size_mb,
                shards=len(shards),
                mmproj_file=mmproj_file,
                mmproj_size_mb=mmproj_mb,
                download_size_mb=(size_mb + mmproj_mb) if size_mb else 0,
            )
        )
    for option in options:
        summary = (header_summaries or {}).get(option.file)
        option.fit = (
            fit_badge(
                option.size_mb,
                vram_mb,
                kv_type,
                header_summary=summary,
                system_ram_mib=system_ram_mib,
                shards=option.shards,
                mmproj_size_mb=option.mmproj_size_mb,
            )
            if option.size_mb
            else "unknown"
        )
        if option.size_mb:
            ctx = TIGHT_CTX if option.fit in ("tight", "offload") else FIT_CTX
            option.gpu_size_mb = gpu_weight_mb_from_header(option.size_mb, summary)
            option.need_mb = memory_need_mb(
                option.size_mb,
                ctx,
                kv_type,
                header_summary=summary,
                mmproj_size_mb=option.mmproj_size_mb,
            )
    options.sort(key=lambda o: (o.size_mb, o.file))
    return options, vision


def _api(api: Any = None) -> Any:
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi()


def search_repos(query: str, *, limit: int = 20, api: Any = None) -> list[dict[str, Any]]:
    """GGUF repositories matching ``query``, most downloaded first."""
    results = _api(api).list_models(search=query, filter="gguf", sort="downloads", limit=limit)
    out = []
    for item in results:
        modified: Any = getattr(item, "last_modified", None)
        out.append(
            {
                "repo": item.id,
                "downloads": getattr(item, "downloads", None),
                "likes": getattr(item, "likes", None),
                "updated": modified.isoformat() if modified is not None else None,
            }
        )
    return out


def _default_system_ram_mib() -> int | None:
    from arc_llama.issue_report import _total_ram_mib

    return _total_ram_mib()


def _header_summaries_for_options(
    repo: str,
    revision: str | None,
    options: list[QuantOption],
    vram_mb: int | None,
    *,
    header_fn: Any = None,
) -> dict[str, dict[str, Any] | None]:
    if not revision or not vram_mb or not options:
        return {}
    candidates = [o for o in options if o.size_mb > 0 and o.fit in ("tight", "too_big", "offload")]
    if not candidates:
        return {}
    # Prefer a 4-bit candidate (smallest >=4-bit if available) so one remote header read
    # represents the repo cleanly without triggering 15-25 sequential range requests.
    four_bit = [
        o for o in candidates
        if re.match(r"^(?:UD-)?I?Q4(?:_|$)", o.quant.upper())
    ]
    probe = min(four_bit, key=lambda o: (o.size_mb, o.file)) if four_bit else candidates[0]
    reader = header_fn or fetch_remote_header_summary
    summary = reader(repo, probe.file, revision)
    if not summary:
        return {}
    summaries: dict[str, dict[str, Any] | None] = {probe.file: summary}
    # Propagate repo-wide architecture/KV/MoE metadata to siblings without copying
    # quantization-specific tensor byte counts (host_only_bytes / expert_bytes).
    # If the probed single-file quant exposed all tensors with zero routed experts,
    # siblings must not claim partial MoE offload without expert coverage data.
    probe_has_zero_experts = (
        probe.shards == 1
        and bool(summary.get("complete_tensors"))
        and int(summary.get("expert_bytes") or 0) == 0
    )
    expert_ratio = None
    if probe.shards == 1 and bool(summary.get("complete_tensors")):
        total_t = int(summary.get("tensor_total_bytes") or 0)
        if total_t > 0:
            expert_ratio = int(summary.get("expert_bytes") or 0) / total_t
    shared = {
        **summary,
        "is_moe": False if probe_has_zero_experts else bool(summary.get("is_moe")),
        "expert_share": expert_ratio,
        "host_only_bytes": 0,
        "tensor_total_bytes": 0,
        "expert_by_layer": {},
        "expert_bytes": 0,
        "complete_tensors": False,
    }
    for option in candidates:
        if option.file != probe.file:
            summaries[option.file] = shared
    return summaries


def repo_options(
    repo: str,
    vram_mb: int | None,
    *,
    api: Any = None,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    system_ram_mib: int | None = None,
    header_fn: Any = None,
) -> dict[str, Any]:
    if not _REPO_RE.match(repo):
        raise ValueError("repo must look like owner/name")
    info = _api(api).model_info(repo, files_metadata=True)
    files = [(s.rfilename, getattr(s, "size", None)) for s in (info.siblings or [])]
    remember_repo_download_sizes(repo, files)
    ram_mib = system_ram_mib if system_ram_mib is not None else _default_system_ram_mib()
    options, vision = group_repo_files(files, vram_mb, kv_type, system_ram_mib=ram_mib)
    revision = getattr(info, "sha", None)
    if isinstance(revision, str) and revision and (header_fn is not None or api is None):
        summaries = _header_summaries_for_options(
            repo, revision, options, vram_mb, header_fn=header_fn
        )
        if summaries:
            options, vision = group_repo_files(
                files,
                vram_mb,
                kv_type,
                system_ram_mib=ram_mib,
                header_summaries=summaries,
            )
    drafts = group_draft_files(files, repo=repo)
    return {
        "repo": repo,
        "vision": vision,
        "vram_mb": vram_mb,
        "options": [asdict(o) for o in options],
        "drafts": [asdict(d) for d in drafts],
    }


# -- downloads -----------------------------------------------------------


_REVISION_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_JOBS_FILENAME = "download-jobs.json"
_LEFTOVER_PREFIXES = (".arc-transfer-", ".arc-download-")


@dataclass
class DownloadJob:
    id: str
    repo: str
    file: str
    target_dir: str
    status: str = "queued"
    """queued, downloading, cancelling, cancelled, interrupted, deleting, registering, done, or error."""
    bytes_done: int = 0
    bytes_total: int | None = None
    error: str | None = None
    registered: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    revision: str | None = None
    staging_dir: str | None = None

    def public(self) -> dict[str, Any]:
        return asdict(self)


def _warm_gguf_caches(path: Path) -> None:
    from arc_llama.gguf_meta import read_gguf_meta, scan_weight_tensors

    read_gguf_meta(path)
    scan_weight_tensors(path)


def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def _is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def _staging_bytes(path: Path) -> int:
    """Return regular non-symlink byte count inside ``path``, excluding ``.arc-revision``."""
    total = 0
    try:
        if not path.exists() or _is_link_or_junction(path):
            return 0
        for root, dirnames, filenames in os.walk(path, followlinks=False):
            dirnames[:] = [d for d in dirnames if not _is_link_or_junction(Path(root) / d)]
            for fname in filenames:
                if fname == ".arc-revision":
                    continue
                fp = Path(root) / fname
                try:
                    if not _is_link_or_junction(fp) and fp.is_file():
                        total += fp.stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


def _staging_bytes_for_revision(staging: Path, repo: str, revision: str | None) -> int:
    """Scope staged byte count to ``repo@revision`` when revision is known."""
    try:
        if not staging.exists() or _is_link_or_junction(staging):
            return 0
        if revision and _REVISION_RE.match(revision):
            key = hashlib.sha256(f"{repo}@{revision}".encode()).hexdigest()[:16]
            rev_dir = staging / f".arc-download-{key}"
            if rev_dir.is_dir() and not _is_link_or_junction(rev_dir):
                return _staging_bytes(rev_dir)
            return 0
    except OSError:
        return 0
    return _staging_bytes(staging)


def _read_staged_revision(staging: Path) -> str | None:
    candidates: list[Path] = [staging / ".arc-revision"]
    try:
        if staging.is_dir() and not _is_link_or_junction(staging):
            for child in staging.iterdir():
                if child.is_dir() and not _is_link_or_junction(child) and child.name.startswith(".arc-download-"):
                    candidates.append(child / ".arc-revision")
    except OSError:
        pass
    for marker in candidates:
        try:
            if marker.is_file() and not _is_link_or_junction(marker):
                val = marker.read_text(encoding="utf-8").strip()
                if _REVISION_RE.match(val):
                    return val
        except OSError:
            continue
    return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".download-jobs-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    os.replace(tmp_name, path)
                    break
                except PermissionError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.01)
        else:
            os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _default_staging_root(target_dir: str | Path, repo: str, file: str) -> Path:
    key = hashlib.sha256(f"{repo}:{file}".encode()).hexdigest()[:16]
    return Path(target_dir) / f".arc-transfer-{key}"


def _valid_staging_dir(candidate: Path, target_dir: str | Path) -> bool:
    try:
        if _is_link_or_junction(candidate) or not candidate.name.startswith(".arc-transfer-"):
            return False
        return candidate.parent.resolve() == Path(target_dir).resolve()
    except OSError:
        return False


class DownloadManager:
    """Runs Hugging Face downloads one at a time and registers the results.

    One at a time keeps disk and network use predictable and stops two jobs
    racing on the same repo folder. Progress is the folder's size against
    the expected total, polled while the download runs in a child process.
    """

    def __init__(self, cfg: Config, on_registered: Any) -> None:
        self.cfg = cfg
        self.on_registered = on_registered
        self.jobs: dict[str, DownloadJob] = {}
        self._queue: asyncio.Queue[DownloadJob] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._transfers: dict[str, asyncio.Task[Path]] = {}
        self._cancel_lock = asyncio.Lock()
        self._state_path: Path | None = (
            Path(cfg.paths.state_dir).expanduser() / _JOBS_FILENAME
            if cfg.paths.state_dir
            else None
        )
        self._load_state()

    def _load_state(self) -> None:
        if self._state_path is None:
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        items = raw.get("jobs") if isinstance(raw, dict) else None
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            job_id = item.get("id")
            repo = item.get("repo")
            file = item.get("file")
            target_dir = item.get("target_dir")
            if not all(isinstance(v, str) and v for v in (job_id, repo, file, target_dir)):
                continue
            assert isinstance(job_id, str)
            assert isinstance(repo, str)
            assert isinstance(file, str)
            assert isinstance(target_dir, str)
            if not _REPO_RE.match(repo) or not file.lower().endswith(".gguf") or ".." in file:
                continue
            raw_rev = item.get("revision")
            revision = raw_rev if isinstance(raw_rev, str) and _REVISION_RE.match(raw_rev) else None
            raw_staging = item.get("staging_dir")
            candidate = Path(raw_staging) if isinstance(raw_staging, str) and raw_staging else None
            staging = (
                candidate
                if candidate is not None and _valid_staging_dir(candidate, target_dir)
                else _default_staging_root(target_dir, repo, file)
            )
            if revision is None:
                revision = _read_staged_revision(staging)
            # Skip already-published downloads that have no remaining partial bytes.
            if (Path(target_dir) / file).is_file() and not staging.exists():
                continue
            raw_total = item.get("bytes_total")
            bytes_total = (
                raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total > 0 else None
            )
            raw_started = item.get("started_at")
            started_at = (
                float(raw_started)
                if isinstance(raw_started, (int, float)) and not isinstance(raw_started, bool)
                else time.time()
            )
            raw_finished = item.get("finished_at")
            finished_at = (
                float(raw_finished)
                if isinstance(raw_finished, (int, float)) and not isinstance(raw_finished, bool)
                else None
            )
            self.jobs[job_id] = DownloadJob(
                id=job_id,
                repo=repo,
                file=file,
                target_dir=target_dir,
                status="interrupted",
                bytes_done=_staging_bytes_for_revision(staging, repo, revision),
                bytes_total=bytes_total,
                error=item.get("error") if isinstance(item.get("error"), str) else None,
                registered=[],
                started_at=started_at,
                finished_at=finished_at,
                revision=revision,
                staging_dir=str(staging),
            )

    def _save_state(self) -> None:
        if self._state_path is None:
            return
        persistable = [
            j.public()
            for j in self.jobs.values()
            if j.status in {"queued", "downloading", "registering", "interrupted"}
            or (
                j.status == "error"
                and _staging_bytes_for_revision(self._staging_root(j), j.repo, j.revision) > 0
            )
        ]
        try:
            _atomic_write_json(self._state_path, {"jobs": persistable})
        except OSError:
            log.debug("could not persist download-jobs state", exc_info=True)

    def _check_space(self, target: Path, required_bytes: int, message: str) -> None:
        if required_bytes <= 0:
            return
        probe = target
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        if free < required_bytes:
            raise ValueError(
                message.format(
                    parent=target.parent,
                    need=required_bytes / 2**30,
                    free=free / 2**30,
                )
            )

    def submit(
        self, repo: str, file: str, bytes_total: int | None, dest_dir: str | None = None,
        *, revision: str | None = None,
    ) -> DownloadJob:
        if not _REPO_RE.match(repo) or not file.lower().endswith(".gguf") or ".." in file:
            raise ValueError("invalid repo or file")
        if any(
            j.repo == repo
            and j.file == file
            and j.status not in ("done", "error", "cancelled", "interrupted")
            for j in self.jobs.values()
        ):
            if any(
                j.repo == repo and j.file == file and j.status == "deleting"
                for j in self.jobs.values()
            ):
                raise ValueError("that download is currently being deleted")
            raise ValueError("that file is already downloading")
        root = (
            resolve_download_dir(dest_dir)
            if dest_dir
            else Path(self.cfg.paths.models_dir).expanduser()
        )
        target = root / repo.split("/")[-1]
        candidate_staging = _default_staging_root(target, repo, file)
        resolved_target = target.resolve()
        matching_interrupted = [
            j
            for j in self.jobs.values()
            if j.status == "interrupted"
            and j.repo == repo
            and j.file == file
            and Path(j.target_dir).resolve() == resolved_target
        ]
        if revision is None:
            for prev in matching_interrupted:
                if prev.revision:
                    revision = prev.revision
                    break
            if revision is None:
                revision = _read_staged_revision(candidate_staging)
        staged_have = _staging_bytes_for_revision(candidate_staging, repo, revision)
        planned = cached_download_bytes(repo, file)
        effective_total = max(bytes_total or 0, planned or 0) or None
        if effective_total:
            need = max(0, effective_total - staged_have)
            self._check_space(
                target,
                need,
                "Not enough disk space in {parent}: need {need:.1f} GiB, "
                "{free:.1f} GiB free. Point paths.models_dir at a larger disk.",
            )
        job = DownloadJob(
            id=uuid.uuid4().hex[:12],
            repo=repo,
            file=file,
            target_dir=str(target),
            bytes_done=staged_have,
            bytes_total=effective_total,
            revision=revision,
            staging_dir=str(candidate_staging),
        )
        for prev in matching_interrupted:
            self.jobs.pop(prev.id, None)
        self.jobs[job.id] = job
        self._save_state()
        self._queue.put_nowait(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
        return job

    def resume(self, job_id: str) -> DownloadJob:
        job = self.jobs[job_id]
        if job.status not in {"interrupted", "error"}:
            raise ValueError("Only interrupted or failed downloads can be resumed")
        if any(
            j.id != job.id
            and j.repo == job.repo
            and j.file == job.file
            and j.status not in ("done", "error", "cancelled", "interrupted")
            for j in self.jobs.values()
        ):
            raise ValueError("that file is already downloading")
        staging = self._staging_root(job)
        job.staging_dir = str(staging)
        if job.revision is None:
            job.revision = _read_staged_revision(staging)
        staged_have = _staging_bytes_for_revision(staging, job.repo, job.revision)
        if job.bytes_total:
            need = max(0, job.bytes_total - staged_have)
            self._check_space(
                Path(job.target_dir),
                need,
                "Not enough disk space in {parent}: need {need:.1f} GiB, "
                "{free:.1f} GiB free. Point paths.models_dir at a larger disk.",
            )
        job.status = "queued"
        job.error = None
        job.finished_at = None
        job.bytes_done = staged_have
        self._save_state()
        self._queue.put_nowait(job)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())
        return job

    async def delete_job(self, job_id: str) -> dict[str, Any]:
        async with self._cancel_lock:
            job = self.jobs[job_id]
            if job.status in {"queued", "downloading", "cancelling", "registering", "deleting"}:
                raise ValueError("Cancel the active download before deleting it")
            prev_status = job.status
            job.status = "deleting"
            freed_bytes = 0
            staging = self._staging_root(job)
            if prev_status != "done" and staging.exists() and _valid_staging_dir(staging, job.target_dir):
                freed_bytes = _staging_bytes(staging)
                try:
                    await asyncio.to_thread(shutil.rmtree, staging)
                except asyncio.CancelledError:
                    job.status = prev_status
                    self._save_state()
                    raise
                except OSError as exc:
                    job.status = prev_status
                    job.error = f"Partial files could not be removed: {exc}"
                    self._save_state()
                    raise ValueError(job.error) from exc
            self.jobs.pop(job_id, None)
            self._save_state()
            return {
                "deleted": job_id,
                "freed_mb": freed_bytes // 1_048_576,
                "freed_bytes": freed_bytes,
            }

    async def _run(self) -> None:
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if job.status == "queued":
                await self._process(job)

    def _staging_root(self, job: DownloadJob) -> Path:
        if job.staging_dir:
            return Path(job.staging_dir)
        return _default_staging_root(job.target_dir, job.repo, job.file)

    async def _download(self, job: DownloadJob) -> Path:
        staging = self._staging_root(job)
        payload = {k: getattr(job, k) for k in ("repo", "file", "target_dir", "revision")}
        payload["staging_root"] = str(staging)
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "arc_llama.download_worker", json.dumps(payload),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        communication = asyncio.create_task(process.communicate())
        try:
            stdout, stderr = await asyncio.shield(communication)
            if process.returncode:
                raise RuntimeError(stderr.decode(errors="replace")[-500:] or "Download worker failed")
            result = Path(json.loads(stdout)["path"])
            if staging.exists():
                await asyncio.to_thread(shutil.rmtree, staging, ignore_errors=True)
            return result
        except asyncio.CancelledError:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await communication  # Windows must release open files before cleanup.
            raise

    async def cancel(self, job_id: str) -> DownloadJob:
        async with self._cancel_lock:
            return await self._cancel(job_id)

    async def _cancel(self, job_id: str) -> DownloadJob:
        job = self.jobs[job_id]
        if job.status == "cancelled":
            return job
        if job.status not in {"queued", "downloading", "cancelling"}:
            raise ValueError("Only queued or downloading transfers can be cancelled")
        job.status = "cancelling"
        transfer = self._transfers.get(job.id)
        if transfer is not None:
            transfer.cancel()
            try:
                await transfer
            except (asyncio.CancelledError, Exception):
                pass
        staging = self._staging_root(job)
        if staging.exists() and _valid_staging_dir(staging, job.target_dir):
            try:
                await asyncio.to_thread(shutil.rmtree, staging)
            except OSError as exc:
                job.status = "error"
                job.error = f"Transfer stopped but partial files could not be removed: {exc}"
                self._save_state()
                raise ValueError(job.error) from exc
        job.status = "cancelled"
        job.bytes_done = 0
        job.error = None
        job.finished_at = time.time()
        self._save_state()
        return job

    async def _process(self, job: DownloadJob) -> None:
        target = Path(job.target_dir)
        staging = self._staging_root(job)
        job.staging_dir = str(staging)
        initial_staged = _staging_bytes_for_revision(staging, job.repo, job.revision)
        other_baseline = max(0, _dir_bytes(target) - initial_staged)
        job.bytes_done = initial_staged
        job.status = "downloading"
        self._save_state()
        task = None
        try:
            # Queued jobs must recheck: another job may have used the free space.
            required_bytes = max(0, (job.bytes_total or 0) - initial_staged)
            if required_bytes > 0:
                await asyncio.to_thread(
                    self._check_space,
                    target,
                    required_bytes,
                    "Not enough disk space in the download folder. Choose a larger disk and retry.",
                )
            if job.status in {"cancelling", "cancelled"}:
                return
            task = asyncio.create_task(self._download(job))
            self._transfers[job.id] = task
            while not task.done():
                if job.revision is None:
                    rev = _read_staged_revision(staging)
                    if rev is not None:
                        job.revision = rev
                        rev_staged = _staging_bytes_for_revision(staging, job.repo, job.revision)
                        other_baseline = max(0, _dir_bytes(target) - rev_staged)
                        self._save_state()
                staged_now = _staging_bytes_for_revision(staging, job.repo, job.revision)
                job.bytes_done = max(staged_now, _dir_bytes(target) - other_baseline)
                await asyncio.wait({task}, timeout=1.0)
            path = task.result()
            if job.status in {"cancelling", "cancelled"}:
                return
            job.bytes_done = job.bytes_total or job.bytes_done
            job.status = "registering"
            self._save_state()
            # Registration reads the GGUF on the event loop, and parsing a large
            # vocabulary takes seconds; fill the read caches in a thread first.
            await asyncio.to_thread(_warm_gguf_caches, Path(path))
            job.registered = await self.on_registered(Path(path))
            job.status = "done"
        except asyncio.CancelledError:
            if job.status not in {"cancelling", "cancelled"}:
                raise
        except Exception as exc:  # noqa: BLE001 - surface every failure on the job
            if job.status in {"cancelling", "cancelled"}:
                return
            if job.revision is None:
                job.revision = _read_staged_revision(staging)
            job.status = "error"
            job.error = str(exc)[:500]
            log.warning("download %s/%s failed: %s", job.repo, job.file, exc)
        finally:
            self._transfers.pop(job.id, None)
            job.finished_at = time.time()
            self._save_state()

    async def shutdown(self) -> None:
        async with self._cancel_lock:
            # Stop the queue and reap its writer, but keep staged bytes for
            # resume. Only an explicit user Cancel/Delete removes partial downloads.
            tasks: list[asyncio.Task[Any]] = list(self._transfers.values())
            if self._worker is not None:
                tasks.append(self._worker)
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for job in self.jobs.values():
                if job.status in {"queued", "downloading", "registering"}:
                    staging = self._staging_root(job)
                    job.staging_dir = str(staging)
                    if job.revision is None:
                        job.revision = _read_staged_revision(staging)
                    job.bytes_done = _staging_bytes_for_revision(staging, job.repo, job.revision)
                    job.status = "interrupted"
                    job.error = "Interrupted by shutdown; retry resumes retained partial files."
                    job.finished_at = time.time()
            self._save_state()


def resolve_download_dir(raw: str) -> Path:
    """Validate a user-chosen download folder; raises ValueError with a UI-ready reason."""
    text = raw.strip()
    if not text or "\0" in text or len(text) > 4096:
        raise ValueError("Choose a download folder.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise ValueError("Use a full folder path on the server.")
    if ".." in path.parts:
        raise ValueError("The download folder cannot contain '..'.")
    if path.exists() and not path.is_dir():
        raise ValueError(f"{path} is a file, not a folder.")
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.is_dir():
        raise ValueError(f"{probe} is a file, not a folder.")
    if not os.access(probe, os.W_OK | os.X_OK):
        raise ValueError(f"No permission to write to {probe}.")
    return path


def folder_report(raw: str) -> dict[str, Any]:
    """Free space and writability for a candidate download folder."""
    path = resolve_download_dir(raw)
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return {
        "path": str(path),
        "exists": path.is_dir(),
        "free_mb": usage.free // 1_048_576,
        "total_mb": usage.total // 1_048_576,
    }


# -- disk usage and removal ------------------------------------------------


def model_files(model: ModelConfig) -> list[Path]:
    """Every file a model owns on disk: its shards and its projector, or B-Line's folders."""
    if model.engine == "bline":
        return [p for p in bline_runtime.model_files(model) if p.exists()]
    paths = [p for p in gguf_shards(Path(model.path).expanduser()) if p.exists()]
    mmproj = (model.recipe or {}).get("mmproj")
    if mmproj and Path(mmproj).expanduser().exists():
        paths.append(Path(mmproj).expanduser())
    return paths


def _leftover_downloads(models_dir: Path) -> list[dict[str, Any]]:
    leftovers: list[dict[str, Any]] = []
    if not models_dir.is_dir():
        return leftovers
    for root, dirnames, _filenames in os.walk(models_dir, followlinks=False):
        keep: list[str] = []
        for name in sorted(dirnames):
            candidate = Path(root) / name
            if _is_link_or_junction(candidate):
                continue
            if name.startswith(_LEFTOVER_PREFIXES):
                size_bytes = _staging_bytes(candidate)
                leftovers.append(
                    {
                        "path": str(candidate),
                        "name": name,
                        "size_mb": size_bytes // 1_048_576,
                        "size_bytes": size_bytes,
                    }
                )
                # Do not recurse into matched staging folders (avoids double-counting
                # nested .arc-download-* inside .arc-transfer-*).
                continue
            keep.append(name)
        dirnames[:] = keep
    return leftovers


def disk_report(cfg: Config, last_used: dict[str, float] | None = None) -> dict[str, Any]:
    models_dir = Path(cfg.paths.models_dir).expanduser()
    rows: list[dict[str, Any]] = []
    for model in cfg.models:
        files = model_files(model)
        size = 0
        for path in files:
            try:
                size += path.stat().st_size
            except OSError:
                continue
        rows.append(
            {
                "name": model.name,
                "size_mb": size // 1_048_576,
                "files": len(files),
                "missing": not Path(model.path).expanduser().exists(),
                "managed": bool(deletable_files(cfg, model)) if model.import_source else
                    _inside(Path(model.path).expanduser(), models_dir),
                "last_used": (last_used or {}).get(model.name),
            }
        )
    rows.sort(key=lambda r: -r["size_mb"])
    leftovers = _leftover_downloads(models_dir)
    leftover_bytes = sum(int(item["size_bytes"]) for item in leftovers)
    free = total = None
    try:
        usage = shutil.disk_usage(models_dir if models_dir.exists() else models_dir.parent)
        free, total = usage.free // 1_048_576, usage.total // 1_048_576
    except OSError:
        pass
    return {
        "models_dir": str(models_dir),
        "free_mb": free,
        "total_mb": total,
        "models": rows,
        "leftover_mb": leftover_bytes // 1_048_576,
        "leftover_bytes": leftover_bytes,
        "leftovers": leftovers,
    }


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def deletable_files(cfg: Config, model: ModelConfig) -> list[Path]:
    """Files of ``model`` that are safe to delete.

    Only files inside ``paths.models_dir`` (so a registration pointing at a
    user's own folder is never touched) and not shared with another
    registered model (a projector can serve several quants).
    """
    root = Path(cfg.paths.models_dir).expanduser()
    if model.import_source:
        # A source can itself live under imports. Delete only the exact link
        # recorded when Arc created it, never a source or its projector.
        if not model.import_link_path:
            return []
        link = Path(model.import_link_path).expanduser()
        if (link.is_symlink() or not link.is_file() or not _inside(link, root / "imports")
                or link.resolve() != Path(model.path).expanduser().resolve()):
            return []
        files = [link]
    else:
        files = model_files(model)
    shared: set[Path] = set()
    for other in cfg.models:
        if other.name != model.name:
            shared.update(p.resolve() for p in model_files(other))
    return [p for p in files if _inside(p, root) and p.resolve() not in shared]


def file_readiness(model: ModelConfig) -> dict[str, Any]:
    """Check that configured model files are regular, readable, and non-empty.

    Reads at most one byte from each file. This does not validate GGUF
    contents or test inference.
    """
    primary = Path(model.path).expanduser()
    try:
        split = split_info(primary)
        files = gguf_shards(primary) if split is not None else [primary]
    except (OSError, ValueError):
        files = [primary]
    if model.engine == "bline":
        files = bline_runtime.model_files(model) or [primary]
    projector_raw = (model.recipe or {}).get("mmproj")
    if projector_raw:
        files.append(Path(projector_raw).expanduser())

    identities = []
    for path in files:
        try:
            info = path.stat()
            identities.append(
                (str(path.resolve()), info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
            if not stat.S_ISREG(info.st_mode):
                return {
                    "status": "not_file",
                    "available": False,
                    "detail": f"Not a regular file: {path}",
                }
            if info.st_size == 0:
                return {"status": "empty", "available": False, "detail": f"File is empty: {path}"}
            with path.open("rb") as source:
                if not source.read(1):
                    return {
                        "status": "empty",
                        "available": False,
                        "detail": f"File is empty: {path}",
                    }
        except FileNotFoundError:
            return {"status": "missing", "available": False, "detail": f"Missing file: {path}"}
        except OSError:
            return {
                "status": "inaccessible",
                "available": False,
                "detail": f"Cannot read file: {path}",
            }
    return {
        "status": "available",
        "available": True,
        "identity": hashlib.sha256(repr(identities).encode()).hexdigest()[:12],
        "detail": "Files are present and readable; GGUF contents and inference have not been checked.",
    }
