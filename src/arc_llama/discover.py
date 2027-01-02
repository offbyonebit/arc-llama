"""Discover shelves: live Hugging Face GGUF models sized for the user's GPU capacity.

First-time users rarely know a model name to search for. The dashboard opens
Discover on live shelves from Hugging Face filtered to fit the user's GPU
memory capacity, preferring official lab releases and trusted converters.
A compact set of small starter models is kept strictly as a fallback when live
Hugging Face listing is unavailable or yields no usable models.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from arc_llama.model_library import (
    DraftOption,
    QuantOption,
    _api,
    _default_system_ram_mib,
    _header_summaries_for_options,
    group_draft_files,
    group_repo_files,
    pick_draft_option,
    remember_repo_download_sizes,
)
from arc_llama.recipes import KVCacheType


@dataclass(frozen=True)
class Featured:
    id: str
    repo: str
    name: str
    author: str
    """Hugging Face namespace of the lab that trained the model (avatar + publisher row)."""
    params: str
    description: str


PUBLISHERS: dict[str, dict[str, str]] = {
    "google": {"name": "Google", "families": "Gemma"},
    "Qwen": {"name": "Qwen", "families": "Qwen"},
    "mistralai": {"name": "Mistral AI", "families": "Ministral, Devstral, Mistral"},
    "LiquidAI": {"name": "Liquid AI", "families": "LFM"},
    "meta-llama": {"name": "Meta", "families": "Llama"},
    "deepseek-ai": {"name": "DeepSeek", "families": "DeepSeek"},
    "nvidia": {"name": "NVIDIA", "families": "Nemotron"},
}
CONVERTERS: dict[str, str] = {
    "unsloth": "Unsloth",
    "bartowski": "Bartowski",
    "ggml-org": "ggml-org",
}

# Compact fallback list of small models, used only when live Hugging Face
# discovery is unavailable or yields no usable models.
FEATURED: tuple[Featured, ...] = (
    Featured(
        "gemma-4-e4b",
        "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "Gemma 4 E4B",
        "google",
        "4B",
        "Small Gemma that downloads in minutes and still handles everyday questions well.",
    ),
    Featured(
        "ministral-3-8b",
        "mistralai/Ministral-3-8B-Instruct-2512-GGUF",
        "Ministral 3 8B",
        "mistralai",
        "8B",
        "Compact Mistral chat model. A good fit for cards with 8 to 12 GB of memory.",
    ),
    Featured(
        "lfm-2.5-2.6b",
        "LiquidAI/LFM2.5-2.6B-GGUF",
        "LFM2.5 2.6B",
        "LiquidAI",
        "2.6B",
        "Very small and very fast. Fine for short questions; weaker on hard problems.",
    ),
    Featured(
        "lfm-3-1.7b",
        "LiquidAI/LFM3-1.7B-GGUF",
        "LFM3 1.7B",
        "LiquidAI",
        "1.7B",
        "Liquid AI's newest small model. Runs on almost any graphics card.",
    ),
)

SHELVES: tuple[dict[str, Any], ...] = (
    {
        "id": "small",
        "title": "Small and fast",
        "subtitle": "Quick downloads that run on most graphics cards",
        "entries": ["gemma-4-e4b", "ministral-3-8b", "lfm-2.5-2.6b", "lfm-3-1.7b"],
    },
)

_LIST_EXPAND: list[str] = [
    "downloads",
    "likes",
    "lastModified",
    "cardData",
    "tags",
    "trendingScore",
    "gated",
    "private",
    "disabled",
    "baseModels",
]
_VERIFIED_QUERY_AUTHORS: tuple[str, ...] = ("google", "Qwen", "mistralai", "unsloth", "LiquidAI")
_VERIFIED_OWNERS: frozenset[str] = frozenset(PUBLISHERS) | frozenset(CONVERTERS)

_BITS = re.compile(r"^(?:UD-)?I?Q([1-8])(?:_|$)")
_NON_CHAT_TOKENS = re.compile(
    r"(?:^|[-_.\s/])(?:embed|embedding|embeddings|rerank|reranker|reward|classifier|"
    r"guard|shield|whisper|tts|stt|diffusion|flux|sdxl|lora|adapter|imatrix-only|"
    r"dflash\d*|draft|eagle|medusa)"
    r"(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_DRAFT_REPO_TOKEN = re.compile(
    r"(?:^|[-_.\s/])(dflash\d*|draft|eagle|medusa)(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_OCR_TOKEN = re.compile(r"(?:^|[-_.\s/])ocr(?:$|[-_.\s/])", re.IGNORECASE)
_CHAT_HINT = re.compile(
    r"(?:^|[-_.\s/])(?:chat|instruct|it|vl|vision|vlm)(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_PUBLISHER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Check deepseek before qwen/llama so DeepSeek-R1-Distill-Qwen-* attributes to DeepSeek.
    (re.compile(r"(?:^|[-_.\s])deepseek(?:$|[-_.\s\d])", re.IGNORECASE), "deepseek-ai"),
    (re.compile(r"(?:^|[-_.\s])gemma(?:$|[-_.\s\d])", re.IGNORECASE), "google"),
    (re.compile(r"(?:^|[-_.\s])qwen(?:$|[-_.\s\d])", re.IGNORECASE), "Qwen"),
    (
        re.compile(
            r"(?:^|[-_.\s])(?:mistral|ministral|devstral|pixtral|codestral)(?:$|[-_.\s\d])",
            re.IGNORECASE,
        ),
        "mistralai",
    ),
    (re.compile(r"(?:^|[-_.\s])lfm(?:$|[-_.\s\d])", re.IGNORECASE), "LiquidAI"),
    (re.compile(r"(?:^|[-_.\s])llama(?:$|[-_.\s\d])", re.IGNORECASE), "meta-llama"),
    (re.compile(r"(?:^|[-_.\s])nemotron(?:$|[-_.\s\d])", re.IGNORECASE), "nvidia"),
)
_MOE_PARAMS = re.compile(
    r"(?:^|[-_.\s/])(\d+(?:\.\d+)?B[-_]A\d+(?:\.\d+)?B)(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_E_PARAMS = re.compile(
    r"(?:^|[-_.\s/])E(\d+(?:\.\d+)?B)(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_STD_PARAMS = re.compile(
    r"(?:^|[-_.\s/])(\d+(?:\.\d+)?B)(?:$|[-_.\s/])",
    re.IGNORECASE,
)
_TRAILING_GGUF = re.compile(r"[-_.\s]gguf$", re.IGNORECASE)
_TRAILING_QUANT = re.compile(
    r"[-_.\s](?:qat[-_])?(?:ud[-_])?(?:i?q[1-8](?:[-_](?:k|s|m|l|xs|xxs|xl|nl|\d+))*|mxfp4(?:[-_][a-z0-9]+)*|"
    r"fp16|bf16|f16|f32|imatrix|ud|gguf)$",
    re.IGNORECASE,
)
_VISION_HINT = re.compile(r"(?:^|[-_.\s/])(?:vision|vl|vlm|multimodal|image-text)(?:$|[-_.\s/])", re.IGNORECASE)
_CODE_HINT = re.compile(r"(?:^|[-_.\s/])(?:code|coder|coding|devstral|codestral)(?:$|[-_.\s/])", re.IGNORECASE)
_REASON_HINT = re.compile(r"(?:^|[-_.\s/])(?:reason|reasoning|thinking|r1|qwq)(?:$|[-_.\s/])", re.IGNORECASE)

_LIVE_SHORTLIST = 24
_TRENDING_SHORTLIST_RESERVE = 16
_HYDRATE_CONCURRENCY = 6
_SHELF_TRENDING_LIMIT = 6
_SHELF_LATEST_LIMIT = 6
_SHELF_SMALL_LIMIT = 4
_SMALL_MAX_BILLIONS = 5.0
_SMALL_MAX_SIZE_MB = 4500


def _author_name(author: str) -> str:
    known = PUBLISHERS.get(author)
    return known["name"] if known is not None else author


def _bits(quant: str) -> int | None:
    code = quant.upper()
    match = _BITS.match(code)
    if match:
        return int(match.group(1))
    return 4 if code.startswith("MXFP4") else None


def pick_option(options: list[QuantOption]) -> QuantOption | None:
    """The one file a card offers: the largest 4-bit copy that fits comfortably,
    preferring K-quants.

    Without a comfortable 4-bit fit, take the largest smaller copy, then the
    smallest larger one, then the same search among copies that only fit a
    short conversation. Unquantized files are never the default.
    """
    quantized = [o for o in options if o.size_mb > 0 and _bits(o.quant) is not None]
    for fit in ("fits", "tight", "offload", "unknown"):
        group = [o for o in quantized if o.fit == fit]
        four = [o for o in group if _bits(o.quant) == 4]
        if four:
            # K-quants beat the older Q4_0/Q4_1 layouts at the same size class.
            return max(four, key=lambda o: ("_K" in o.quant.upper(), o.size_mb, o.file))
        lower = [o for o in group if (_bits(o.quant) or 0) < 4]
        if lower:
            return max(lower, key=lambda o: (o.size_mb, o.file))
        if group:
            return min(group, key=lambda o: (o.size_mb, o.file))
    return min(quantized, key=lambda o: (o.size_mb, o.file)) if quantized else None


def _license(card: Any) -> str | None:
    if card is None:
        return None
    value = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    return value if isinstance(value, str) and value else None


def _repo_id(info: Any) -> str:
    value = getattr(info, "id", None) or getattr(info, "modelId", None) or ""
    return value if isinstance(value, str) else ""


def _tags(info: Any) -> list[str]:
    raw = getattr(info, "tags", None)
    if not isinstance(raw, (list, tuple)):
        return []
    return [t for t in raw if isinstance(t, str)]


def _iso_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        result = iso()
        return result if isinstance(result, str) else None
    return None


def _is_draft_repo(info: Any) -> bool:
    repo = _repo_id(info)
    if "/" not in repo:
        return False
    if getattr(info, "gated", False) or getattr(info, "private", False) or getattr(info, "disabled", False):
        return False
    name = repo.split("/", 1)[-1]
    return bool(_DRAFT_REPO_TOKEN.search(name))


def _draft_repo_kind(repo: str) -> str:
    name = repo.split("/", 1)[-1]
    match = _DRAFT_REPO_TOKEN.search(name)
    if not match:
        return "draft"
    token = match.group(1).lower()
    if token.startswith("dflash"):
        return "dflash"
    return token


def _draft_base_key(repo: str) -> str:
    name = repo.split("/", 1)[-1]
    name = _DRAFT_REPO_TOKEN.sub("-", name)
    return _normalize_base_name(name)


def _draft_repo_rank(repo: str, info: Any) -> tuple[bool, float, int]:
    kind = _draft_repo_kind(repo)
    trending = float(getattr(info, "trending_score", None) or getattr(info, "trendingScore", None) or 0.0)
    likes = int(getattr(info, "likes", None) or 0)
    return (kind == "dflash", trending, likes)


def _attach_companion_drafts(candidates: list[Any], all_raw: list[Any]) -> None:
    draft_map: dict[tuple[str, str], tuple[str, Any]] = {}
    for item in all_raw:
        if not _is_draft_repo(item):
            continue
        repo = _repo_id(item)
        owner = repo.split("/", 1)[0].lower()
        key = (owner, _draft_base_key(repo))
        if not key[1]:
            continue
        current = draft_map.get(key)
        if current is None or _draft_repo_rank(repo, item) > _draft_repo_rank(*current):
            draft_map[key] = (repo, item)
    if not draft_map:
        return
    for item in candidates:
        repo = _repo_id(item)
        if "/" not in repo:
            continue
        owner = repo.split("/", 1)[0].lower()
        found = draft_map.get((owner, _normalize_base_name(repo)))
        if found is not None and found[0] != repo:
            try:
                item._companion_draft_repo = found[0]
            except (AttributeError, TypeError):
                pass


def _is_chat_candidate(info: Any, *, scope: str = "verified") -> bool:
    """Return True if a Hugging Face model metadata item is a usable chat GGUF candidate."""
    repo = _repo_id(info)
    if "/" not in repo:
        return False
    if getattr(info, "gated", False) or getattr(info, "private", False) or getattr(info, "disabled", False):
        return False
    owner = repo.split("/", 1)[0]
    if scope == "verified" and owner not in _VERIFIED_OWNERS:
        return False
    tags = _tags(info)
    haystack = " ".join([repo, *tags])
    if _NON_CHAT_TOKENS.search(haystack):
        return False
    if _OCR_TOKEN.search(haystack) and not _CHAT_HINT.search(haystack):
        return False
    return True


def _iter_base_models(base_models: Any) -> list[str]:
    if base_models is None:
        return []
    if isinstance(base_models, str):
        return [base_models]
    out: list[str] = []
    if isinstance(base_models, (list, tuple)):
        for item in base_models:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                val = item.get("id") or item.get("modelId")
                if isinstance(val, str):
                    out.append(val)
            else:
                val = getattr(item, "id", None)
                if isinstance(val, str):
                    out.append(val)
    return out


def _infer_publisher(repo: str, base_models: Any = None) -> tuple[str, str | None]:
    """Infer ``(author_namespace, converter_label)`` for a Hugging Face repo."""
    if "/" not in repo:
        return repo, None
    owner, name = repo.split("/", 1)
    if owner in PUBLISHERS:
        return owner, None
    if owner in CONVERTERS:
        bases = _iter_base_models(base_models)
        for base in bases:
            if "/" in base:
                base_ns = base.split("/", 1)[0]
                if base_ns in PUBLISHERS:
                    return base_ns, CONVERTERS[owner]
        # Avoid overriding a third-party base model via substring matching.
        if bases:
            return owner, None
        for pattern, publisher in _PUBLISHER_PATTERNS:
            if pattern.search(name):
                return publisher, CONVERTERS[owner]
        return owner, None
    return owner, None


def _extract_params(repo_name: str) -> str:
    """Extract parameter count token like ``27B``, ``30B-A3B``, ``2.6B``, or ``4B`` (from ``E4B``)."""
    name = repo_name.split("/", 1)[-1]
    moe = _MOE_PARAMS.search(name)
    if moe:
        return moe.group(1).upper().replace("_", "-")
    emb = _E_PARAMS.search(name)
    if emb:
        return emb.group(1).upper()
    std = _STD_PARAMS.search(name)
    if std:
        return std.group(1).upper()
    return ""


def _parse_param_billions(params: str) -> float | None:
    if not params:
        return None
    match = re.match(r"^(\d+(?:\.\d+)?)B", params.upper())
    return float(match.group(1)) if match else None


def _normalize_base_name(repo: str) -> str:
    """Normalize a repo name so official and converted copies share one dedup key."""
    name = repo.split("/", 1)[-1]
    prev = None
    while prev != name:
        prev = name
        name = _TRAILING_QUANT.sub("", name)
    name = re.sub(r"[-_.\s]qat[-_.\s]q[1-8](?:_[0-9a-z]+)?", "", name, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _human_model_name(repo: str) -> str:
    name = repo.split("/", 1)[-1]
    name = _TRAILING_GGUF.sub("", name)
    name = re.sub(r"[-_]+", " ", name).strip()
    return re.sub(r"\s+", " ", name) or repo


def _dynamic_description(repo: str, tags: list[str], pick: QuantOption, vision: bool) -> str:
    bits = _bits(pick.quant)
    prefix = f"{bits}-bit GGUF ({pick.quant})" if bits is not None else f"GGUF ({pick.quant})"
    haystack = " ".join([repo, *tags])
    notes: list[str] = []
    if vision or _VISION_HINT.search(haystack):
        notes.append("vision & text")
    if _CODE_HINT.search(haystack):
        notes.append("coding")
    if _REASON_HINT.search(haystack):
        notes.append("reasoning")
    if notes:
        return f"{prefix} · {', '.join(notes)} · from Hugging Face"
    return f"{prefix} from Hugging Face"


def _candidate_rank(info: Any) -> tuple[bool, bool, float, int, int]:
    repo = _repo_id(info)
    owner = repo.split("/", 1)[0] if "/" in repo else ""
    trending = float(getattr(info, "trending_score", None) or getattr(info, "trendingScore", None) or 0.0)
    likes = int(getattr(info, "likes", None) or 0)
    downloads = int(getattr(info, "downloads", None) or 0)
    return (owner in PUBLISHERS, owner in CONVERTERS, trending, likes, downloads)


def _dedupe_candidates(candidates: list[Any]) -> list[Any]:
    best: dict[str, Any] = {}
    for item in candidates:
        repo = _repo_id(item)
        if not repo:
            continue
        key = _normalize_base_name(repo) or repo.lower()
        current = best.get(key)
        if current is None or _candidate_rank(item) > _candidate_rank(current):
            best[key] = item
    return sorted(
        best.values(),
        key=lambda m: (
            float(getattr(m, "trending_score", None) or getattr(m, "trendingScore", None) or 0.0),
            int(getattr(m, "likes", None) or 0),
            int(getattr(m, "downloads", None) or 0),
        ),
        reverse=True,
    )


def _list_models_compat(hub: Any, **kwargs: Any) -> list[Any]:
    """Call ``list_models`` with ``expand`` on huggingface-hub>=0.25, falling back gracefully on older versions."""
    try:
        return list(hub.list_models(**kwargs, expand=_LIST_EXPAND))
    except TypeError:
        fallback_kwargs = {k: v for k, v in kwargs.items() if k != "gated"}
        try:
            return list(hub.list_models(**fallback_kwargs, full=True))
        except TypeError:
            if fallback_kwargs.get("sort") == "trending_score":
                fallback_kwargs["sort"] = "downloads"
                return list(hub.list_models(**fallback_kwargs, full=True))
            raise


def discover_live_candidates(scope: str = "verified", *, api: Any = None) -> tuple[list[Any], list[Any]]:
    """Query Hugging Face for live trending and recent GGUF chat/multimodal models."""
    hub = _api(api)
    trending_raw = _list_models_compat(
        hub,
        filter="gguf",
        pipeline_tag="text-generation",
        gated=False,
        sort="trending_score",
        limit=60,
    )
    # Include multimodal chat GGUFs (often tagged image-text-to-text instead of text-generation).
    try:
        vlm_raw = _list_models_compat(
            hub,
            filter="gguf",
            pipeline_tag="image-text-to-text",
            gated=False,
            sort="trending_score",
            limit=20,
        )
        trending_raw = [*trending_raw, *vlm_raw]
    except Exception:  # noqa: BLE001 - best-effort supplemental multimodal query
        pass

    latest_raw = _list_models_compat(
        hub,
        filter="gguf",
        pipeline_tag="text-generation",
        gated=False,
        sort="last_modified",
        limit=40,
    )
    verified_seen: dict[str, Any] = {}
    for item in (*trending_raw, *latest_raw):
        repo = _repo_id(item)
        if repo and _is_chat_candidate(item, scope="verified"):
            verified_seen[repo] = item

    supplemental_raw: list[Any] = []
    if len(verified_seen) < 8:
        for author in _VERIFIED_QUERY_AUTHORS:
            try:
                rows = _list_models_compat(
                    hub,
                    author=author,
                    filter="gguf",
                    pipeline_tag="text-generation",
                    gated=False,
                    sort="last_modified",
                    limit=10,
                )
            except Exception:  # noqa: BLE001 - best-effort supplemental author query
                continue
            supplemental_raw.extend(rows)
            for item in rows:
                repo = _repo_id(item)
                if repo and _is_chat_candidate(item, scope="verified"):
                    verified_seen[repo] = item
            if len(verified_seen) >= 16:
                break

    trending = [m for m in trending_raw if _is_chat_candidate(m, scope=scope)]
    if scope == "verified":
        trending = _dedupe_candidates([*trending, *verified_seen.values()])
    else:
        trending = _dedupe_candidates(trending)

    latest_verified = _dedupe_candidates(list(verified_seen.values()))
    latest_verified.sort(key=lambda m: _iso_date(getattr(m, "last_modified", None)) or "", reverse=True)
    all_raw = [*trending_raw, *latest_raw, *supplemental_raw]
    _attach_companion_drafts([*trending, *latest_verified], all_raw)
    return trending, latest_verified


def dynamic_entry(
    meta: Any,
    vram_mb: int | None,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    *,
    api: Any = None,
    system_ram_mib: int | None = None,
    header_fn: Any = None,
) -> dict[str, Any] | None:
    """Hydrate one live Hugging Face candidate and pick a fitting quantized GGUF."""
    repo = _repo_id(meta)
    if not repo or "/" not in repo:
        return None
    hub = _api(api)
    info = hub.model_info(repo, files_metadata=True)
    files = [(s.rfilename, getattr(s, "size", None)) for s in (getattr(info, "siblings", None) or [])]
    remember_repo_download_sizes(repo, files)
    ram_mib = system_ram_mib if system_ram_mib is not None else _default_system_ram_mib()
    options, vision = group_repo_files(files, vram_mb, kv_type, system_ram_mib=ram_mib)
    pick = pick_option(options)
    revision = getattr(info, "sha", None)
    needs_probe = any(o.size_mb > 0 and o.fit in ("tight", "too_big", "offload") for o in options)
    if (
        needs_probe
        and isinstance(revision, str)
        and revision
        and (header_fn is not None or api is None)
    ):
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
            pick = pick_option(options)
    if pick is None or (vram_mb and pick.fit == "too_big"):
        return None
    draft = pick_draft_option(group_draft_files(files, repo=repo))
    companion_repo = getattr(meta, "_companion_draft_repo", None)
    if (
        draft is None
        and isinstance(companion_repo, str)
        and "/" in companion_repo
        and companion_repo.split("/", 1)[0].lower() == repo.split("/", 1)[0].lower()
    ):
        try:
            c_info = hub.model_info(companion_repo, files_metadata=True)
            c_files = [(s.rfilename, getattr(s, "size", None)) for s in (getattr(c_info, "siblings", None) or [])]
            draft = pick_draft_option(group_draft_files(c_files, repo=companion_repo))
            if draft is None:
                c_options, _ = group_repo_files(c_files, vram_mb, kv_type)
                c_pick = pick_option(c_options)
                if c_pick is not None:
                    draft = DraftOption(
                        file=c_pick.file,
                        quant=c_pick.quant,
                        size_mb=c_pick.size_mb,
                        kind=_draft_repo_kind(companion_repo),
                        repo=companion_repo,
                    )
        except Exception:  # noqa: BLE001 - companion draft lookup is best-effort
            draft = None
    if draft is not None and pick.size_mb > 0 and draft.size_mb >= pick.size_mb:
        draft = None
    base_models = getattr(info, "base_models", None) or getattr(meta, "base_models", None) or getattr(meta, "baseModels", None)
    author, converter = _infer_publisher(repo, base_models)
    params = _extract_params(repo)
    tags = _tags(info) or _tags(meta)
    modified = _iso_date(getattr(info, "last_modified", None)) or _iso_date(getattr(meta, "last_modified", None))
    downloads = getattr(info, "downloads", None)
    if downloads is None:
        downloads = getattr(meta, "downloads", None)
    likes = getattr(info, "likes", None)
    if likes is None:
        likes = getattr(meta, "likes", None)
    trending = getattr(meta, "trending_score", None)
    if trending is None:
        trending = getattr(meta, "trendingScore", None)
    return {
        "id": repo,
        "repo": repo,
        "name": _human_model_name(repo),
        "author": author,
        "author_name": _author_name(author),
        "converter": converter,
        "params": params,
        "description": _dynamic_description(repo, tags, pick, vision),
        "downloads": downloads,
        "likes": likes,
        "updated": modified,
        "license": _license(getattr(info, "card_data", None)) or _license(getattr(meta, "card_data", None)),
        "vision": vision,
        "pick": asdict(pick),
        "draft": asdict(draft) if draft else None,
        "_trending_score": float(trending or 0.0),
        "_param_billions": _parse_param_billions(params),
        "_verified_owner": repo.split("/", 1)[0] in _VERIFIED_OWNERS,
    }


def featured_entry(
    item: Featured,
    vram_mb: int | None,
    kv_type: KVCacheType = KVCacheType.Q8_0,
    *,
    api: Any = None,
    system_ram_mib: int | None = None,
    header_fn: Any = None,
) -> dict[str, Any]:
    """One card: curated text plus live Hub figures and the file to download."""
    owner = item.repo.split("/", 1)[0]
    entry: dict[str, Any] = {
        **asdict(item),
        "author_name": _author_name(item.author),
        "converter": CONVERTERS.get(owner) if owner != item.author else None,
    }
    info = _api(api).model_info(item.repo, files_metadata=True)
    files = [(s.rfilename, getattr(s, "size", None)) for s in (info.siblings or [])]
    remember_repo_download_sizes(item.repo, files)
    ram_mib = system_ram_mib if system_ram_mib is not None else _default_system_ram_mib()
    options, vision = group_repo_files(files, vram_mb, kv_type, system_ram_mib=ram_mib)
    revision = getattr(info, "sha", None)
    if isinstance(revision, str) and revision and (header_fn is not None or api is None):
        summaries = _header_summaries_for_options(
            item.repo, revision, options, vram_mb, header_fn=header_fn
        )
        if summaries:
            options, vision = group_repo_files(
                files,
                vram_mb,
                kv_type,
                system_ram_mib=ram_mib,
                header_summaries=summaries,
            )
    pick = pick_option(options)
    modified = _iso_date(getattr(info, "last_modified", None))
    entry.update(
        downloads=getattr(info, "downloads", None),
        likes=getattr(info, "likes", None),
        updated=modified,
        license=_license(getattr(info, "card_data", None)),
        vision=vision,
        pick=asdict(pick) if pick else None,
    )
    return entry


def _clean_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if not k.startswith("_")}


def _assemble_live_shelves(
    hydrated: list[dict[str, Any]],
    vram_mb: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    trending_sorted = sorted(
        hydrated,
        key=lambda e: (e.get("_trending_score", 0.0), e.get("likes") or 0, e.get("downloads") or 0),
        reverse=True,
    )
    trending = trending_sorted[:_SHELF_TRENDING_LIMIT]
    used_ids = {e["id"] for e in trending}

    latest_pool = [e for e in hydrated if e.get("_verified_owner") and e["id"] not in used_ids]
    latest_pool.sort(
        key=lambda e: (e.get("updated") or "", e.get("_trending_score", 0.0)),
        reverse=True,
    )
    latest = latest_pool[:_SHELF_LATEST_LIMIT]
    used_ids.update(e["id"] for e in latest)

    small_pool = [
        e
        for e in trending_sorted
        if e["id"] not in used_ids
        and (
            e["_param_billions"] <= _SMALL_MAX_BILLIONS
            if e.get("_param_billions") is not None
            else ((e.get("pick") or {}).get("download_size_mb") or (e.get("pick") or {}).get("size_mb", 0)) <= _SMALL_MAX_SIZE_MB
        )
    ]
    small = small_pool[:_SHELF_SMALL_LIMIT]

    shelves: list[dict[str, Any]] = []
    if trending:
        subtitle = (
            "Popular Hugging Face GGUF models that fit your card's memory"
            if vram_mb
            else "Popular Hugging Face GGUF models"
        )
        shelves.append(
            {
                "id": "trending",
                "title": "Trending for your GPU capacity",
                "subtitle": subtitle,
                "entries": [e["id"] for e in trending],
            }
        )
    if latest:
        shelves.append(
            {
                "id": "latest",
                "title": "Latest from verified makers",
                "subtitle": "Recent GGUF releases from model labs and trusted converters",
                "entries": [e["id"] for e in latest],
            }
        )
    if small:
        shelves.append(
            {
                "id": "small",
                "title": "Small and fast",
                "subtitle": "Quick downloads that run on almost any graphics card",
                "entries": [e["id"] for e in small],
            }
        )
    selected = [*trending, *latest, *small]
    return shelves, [_clean_entry(e) for e in selected]


class FeaturedCatalog:
    """Builds dynamic Discover shelves per GPU size and scope, cached for a few hours."""

    TTL = 6 * 3600

    def __init__(
        self,
        entry_fn: Any = featured_entry,
        live_fn: Any = None,
        dynamic_entry_fn: Any = dynamic_entry,
    ) -> None:
        self._entry_fn = entry_fn
        self._dynamic_entry_fn = dynamic_entry_fn
        # Keep custom entry_fn callers hermetic unless live_fn is explicitly provided.
        if live_fn is not None:
            self._live_fn: Any = live_fn
        elif entry_fn is featured_entry:
            self._live_fn = discover_live_candidates
        else:
            self._live_fn = None
        self._cache: dict[tuple[int | None, KVCacheType, str], tuple[float, dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def _build_fallback(
        self,
        vram_mb: int | None,
        kv_type: KVCacheType,
        *,
        scope: str,
        live_offline: bool,
    ) -> tuple[dict[str, Any], bool]:
        results = await asyncio.gather(
            *(asyncio.to_thread(self._entry_fn, item, vram_mb, kv_type) for item in FEATURED),
            return_exceptions=True,
        )
        entries = []
        for item, result in zip(FEATURED, results, strict=True):
            if isinstance(result, BaseException):
                entries.append(
                    {
                        **asdict(item),
                        "author_name": _author_name(item.author),
                        "error": str(result) or type(result).__name__,
                    }
                )
            else:
                entries.append(result)
        has_error = any("error" in e for e in entries)
        data = {
            "vram_mb": vram_mb,
            "publishers": [{"id": key, **value} for key, value in PUBLISHERS.items()],
            "shelves": list(SHELVES),
            "entries": entries,
            "offline": all("error" in e for e in entries),
            "scope": scope,
            "live": False,
            "live_offline": live_offline,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        cacheable = not has_error and not live_offline
        return data, cacheable

    async def _build_live(
        self,
        vram_mb: int | None,
        kv_type: KVCacheType,
        *,
        scope: str,
    ) -> dict[str, Any] | None:
        trending_raw, latest_raw = await asyncio.to_thread(self._live_fn, scope)
        best_by_base: dict[str, Any] = {}
        trending_bases: list[str] = []
        latest_bases: list[str] = []
        for target, items in ((trending_bases, trending_raw), (latest_bases, latest_raw)):
            for item in items:
                repo = _repo_id(item)
                if not repo:
                    continue
                base = _normalize_base_name(repo) or repo.lower()
                current = best_by_base.get(base)
                if current is None:
                    best_by_base[base] = item
                    target.append(base)
                elif _candidate_rank(item) > _candidate_rank(current):
                    best_by_base[base] = item
        # Reserve shortlist capacity for latest verified releases so a large trending pool cannot starve them.
        picked_bases: list[str] = trending_bases[:_TRENDING_SHORTLIST_RESERVE]
        picked_set = set(picked_bases)
        for base in latest_bases:
            if len(picked_bases) >= _LIVE_SHORTLIST:
                break
            if base not in picked_set:
                picked_bases.append(base)
                picked_set.add(base)
        for base in trending_bases[_TRENDING_SHORTLIST_RESERVE:]:
            if len(picked_bases) >= _LIVE_SHORTLIST:
                break
            if base not in picked_set:
                picked_bases.append(base)
                picked_set.add(base)
        shortlist = [best_by_base[base] for base in picked_bases]

        if not shortlist:
            return None

        sem = asyncio.Semaphore(_HYDRATE_CONCURRENCY)

        async def _hydrate(meta: Any) -> dict[str, Any] | None:
            async with sem:
                return await asyncio.to_thread(self._dynamic_entry_fn, meta, vram_mb, kv_type)

        results = await asyncio.gather(*(_hydrate(m) for m in shortlist), return_exceptions=True)
        hydrated = [r for r in results if isinstance(r, dict) and r.get("pick") is not None]
        if not hydrated:
            return None

        shelves, entries = _assemble_live_shelves(hydrated, vram_mb)
        if not shelves:
            return None

        return {
            "vram_mb": vram_mb,
            "publishers": [{"id": key, **value} for key, value in PUBLISHERS.items()],
            "shelves": shelves,
            "entries": entries,
            "offline": False,
            "scope": scope,
            "live": True,
            "live_offline": False,
            "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }

    async def get(
        self,
        vram_mb: int | None,
        gpu_name: str | None,
        kv_type: KVCacheType = KVCacheType.Q8_0,
        *,
        scope: str = "verified",
        refresh: bool = False,
    ) -> dict[str, Any]:
        normalized_scope = "all" if scope == "all" else "verified"
        key = (vram_mb, kv_type, normalized_scope)
        async with self._lock:
            if not refresh:
                cached = self._cache.get(key)
                if cached and time.monotonic() - cached[0] < self.TTL:
                    return {**cached[1], "gpu_name": gpu_name}

            if self._live_fn is not None:
                live_failed = False
                try:
                    live_data = await self._build_live(vram_mb, kv_type, scope=normalized_scope)
                except Exception:  # noqa: BLE001 - fall back to compact starter models
                    live_data = None
                    live_failed = True
                if live_data is not None:
                    self._cache[key] = (time.monotonic(), live_data)
                    return {**live_data, "gpu_name": gpu_name}
                data, _ = await self._build_fallback(
                    vram_mb, kv_type, scope=normalized_scope, live_offline=live_failed
                )
                return {**data, "gpu_name": gpu_name}

            data, cacheable = await self._build_fallback(
                vram_mb, kv_type, scope=normalized_scope, live_offline=False
            )
            # A partly failed fetch is retried on the next visit, not kept for hours.
            if cacheable:
                self._cache[key] = (time.monotonic(), data)
            return {**data, "gpu_name": gpu_name}
