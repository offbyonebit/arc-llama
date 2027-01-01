"""Model registry — adding, removing, and (optionally) downloading GGUFs from HF.

The downloader uses `huggingface_hub` for pinned metadata and URLs with HTTP
`Range` resume so users who already have models on disk never need network access.

Discovery (`discover_ggufs` / `register_discovered`) is the plug-and-play
entrypoint: walk a few directories, infer reasonable recipes from filename
heuristics, and register everything found. Users on a fresh box should never
need to type `arc-llama add` for a GGUF they already have on disk.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urljoin, urlsplit

from arc_llama.config import (
    Config,
    GPUConfig,
    ModelConfig,
)
from arc_llama.gguf_meta import (
    detect_model_role,
    gguf_shards,
    gguf_total_bytes,
    gguf_weight_bytes,
    has_mtp_heads,
    is_hybrid_ssm,
    is_moe,
    is_secondary_shard,
    kv_bytes_f16_at_ctx,
    kv_bytes_per_token_f16,
    missing_shards,
    read_gguf_meta,
    split_info,
    trained_context_length,
)
from arc_llama.recipes import default_recipe, recipe_to_dict

log = logging.getLogger("arc_llama.models")

_NON_CHAT_STRIP_KEYS = (
    "reasoning_budget",
    "spec_type",
    "spec_draft_model",
    "spec_draft_ngl",
    "spec_draft_n_max",
    "spec_draft_p_min",
)


def _apply_non_chat_recipe(
    recipe_dict: dict[str, Any],
    role: str,
    *,
    overrides: dict[str, Any] | None = None,
) -> None:
    """Configure an embedding or reranking recipe with full-context batching and no thinking/drafting."""
    ov = overrides or {}
    if role == "reranking":
        recipe_dict["reranking"] = True
        recipe_dict.pop("embedding", None)
    elif role == "embedding":
        recipe_dict["embedding"] = True
        recipe_dict.pop("reranking", None)
    for key in _NON_CHAT_STRIP_KEYS:
        recipe_dict.pop(key, None)
    ctx_val = recipe_dict.get("ctx")
    if isinstance(ctx_val, int) and not isinstance(ctx_val, bool) and ctx_val > 0:
        if "ubatch_size" not in ov:
            recipe_dict["ubatch_size"] = ctx_val
        if "batch_size" not in ov:
            recipe_dict["batch_size"] = ctx_val


def _sync_non_chat_batch(
    recipe_dict: dict[str, Any],
    *,
    overrides: dict[str, Any] | None = None,
) -> None:
    """Keep -ub and -b equal to ctx after _fit_new_recipe adjusts ctx."""
    if not (recipe_dict.get("embedding") or recipe_dict.get("reranking")):
        return
    ov = overrides or {}
    ctx_val = recipe_dict.get("ctx")
    if isinstance(ctx_val, int) and not isinstance(ctx_val, bool) and ctx_val > 0:
        if "ubatch_size" not in ov:
            recipe_dict["ubatch_size"] = ctx_val
        if "batch_size" not in ov:
            recipe_dict["batch_size"] = ctx_val


def _make_kv_sizer(path: Path) -> Callable[[int, int, int], int | None]:
    def _size(ctx: int, ub: int, par: int) -> int | None:
        return kv_bytes_f16_at_ctx(path, ctx, n_ubatch=ub, n_seq=par)

    return _size


def _suggest_moe_offload(
    path: Path,
    *,
    vram_mb: int,
    recipe_dict: dict[str, Any],
    kv_class: str,
    backend: str | None = None,
) -> int | None:
    """Smallest ``--n-cpu-moe`` layer count estimated to fit the card, or None.

    ``--n-cpu-moe N`` keeps the routed-expert tensors of the first N *layers*
    on the host (not N experts), so the suggestion must come from per-layer
    expert-tensor accounting against the recipe's own ctx/KV — anything else
    disagrees with the load-time VRAM guard and the two cancel out: ``add``
    enables offload, then the guard counts full weights and refuses the load.
    This shares the router's estimator so registration and the guard agree by
    construction. Returns None when no offload is needed or when expert
    tensor bytes cannot be determined (in which case the guard skips rather
    than refuses, so no blind guess is needed here either).
    """
    from arc_llama.router import min_moe_offload_layers

    probe = ModelConfig(
        name="(offload-probe)",
        path=str(path),
        port=0,
        gpu_pci_slot="",
        kv_class=kv_class,
        recipe=dict(recipe_dict),
    )
    n = min_moe_offload_layers(probe, vram_mb, backend=backend)
    return n if n and n > 0 else None


NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
HF_SPEC_RE = re.compile(r"^(?P<repo>[^@:\s/]+/[^@:\s/]+)(?::(?P<file>[^@\s]+))?$")


@dataclass
class HFModelSpec:
    """Parsed user input like `unsloth/gemma-4-31B-it-GGUF:Q4_K_M`."""

    repo: str
    file: str | None  # exact filename; if None, we glob the repo for a match
    quant: str | None  # short hint like "Q4_K_M", used when file is None


def parse_hf_spec(spec: str) -> HFModelSpec:
    m = HF_SPEC_RE.match(spec)
    if not m:
        raise ValueError(
            f"Invalid HF spec '{spec}'. Expected 'org/repo' or 'org/repo:filename' "
            f"or 'org/repo:Q4_K_M'."
        )
    repo = m.group("repo")
    file = m.group("file")
    quant = None
    if file and not file.endswith(".gguf"):
        # Treat short tokens like Q4_K_M as a quant hint, not a filename.
        if re.fullmatch(r"(IQ|Q|UD-)?[A-Z0-9_]+", file):
            quant = file
            file = None
    return HFModelSpec(repo=repo, file=file, quant=quant)


def _next_free_port(used: set[int], start: int = 18080) -> int:
    p = start
    while p in used:
        p += 1
    return p


def _short_name_from(repo: str, file: str | None) -> str:
    """Generate a short, slug-friendly name from an HF repo/filename."""
    base = repo.split("/")[-1].lower()
    # Strip common GGUF suffixes
    for suffix in ("-gguf", "_gguf"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    base = re.sub(r"[^a-z0-9._-]+", "-", base).strip("-")
    if file:
        # Append the quant tier if obvious from the filename
        m = re.search(r"(IQ\d[A-Z0-9_]*|Q\d[A-Z0-9_]*|UD-[A-Z0-9_]+)", file, re.IGNORECASE)
        if m:
            base = f"{base}-{m.group(1).lower()}"
    return base or "model"


def _apply_moe_offload_and_ctx(
    path: Path,
    *,
    vram_mb: int,
    recipe_dict: dict[str, Any],
    kv_class: str,
    backend: str | None = None,
    trained_ctx: int | None = None,
    preserve_ctx: bool = False,
    label: str = "model",
) -> None:
    """Populate ``n_cpu_moe`` (and target ctx >= 32K when offloading)."""
    n_cpu = _suggest_moe_offload(
        path,
        vram_mb=vram_mb,
        recipe_dict=recipe_dict,
        kv_class=kv_class,
        backend=backend,
    )
    if not n_cpu:
        log.debug(
            "%s is MoE and fits without offload (or its expert tensors could not be accounted)",
            label,
        )
        return
    if not preserve_ctx:
        if trained_ctx is not None and trained_ctx >= 4096:
            target_ctx = min(32768, (trained_ctx // 4096) * 4096)
        else:
            target_ctx = trained_ctx or 32768
        env_max = os.environ.get("ARC_LLAMA_MAX_CTX")
        if env_max:
            try:
                target_ctx = min(target_ctx, max(4096, int(env_max)))
            except ValueError:
                pass
        if int(recipe_dict.get("ctx", 4096)) < target_ctx:
            n_cpu_target = _suggest_moe_offload(
                path,
                vram_mb=vram_mb,
                recipe_dict={**recipe_dict, "ctx": target_ctx},
                kv_class=kv_class,
                backend=backend,
            )
            if n_cpu_target:
                recipe_dict["ctx"] = target_ctx
                n_cpu = n_cpu_target
    recipe_dict["n_cpu_moe"] = n_cpu
    log.info(
        "%s is MoE; offloading expert tensors of %d layer(s) to CPU at ctx=%s",
        label,
        n_cpu,
        recipe_dict.get("ctx"),
    )


def _fit_new_recipe(cfg: Config, model: ModelConfig, gpu: GPUConfig) -> None:
    """Lower a new model's ctx until the load guard accepts it.

    `suggest_ctx` sees only the weights. The guard also counts the vision
    projector, a draft model and SYCL staging, so ask it instead of guessing.
    For MoE models already offloading experts, try offloading additional layers
    before pushing the vision projector into system RAM.
    """
    from arc_llama.router import guard_capacity_mb, largest_fitting_ctx, min_moe_offload_layers

    recipe = model.recipe
    budget_mb = guard_capacity_mb(cfg, model, gpu) or 8192
    ctx = largest_fitting_ctx(cfg, model, gpu, budget_mb)
    if ctx is None and recipe.get("n_cpu_moe"):
        bumped = min_moe_offload_layers(
            model,
            budget_mb,
            ctx=int(recipe.get("ctx", 4096)),
            backend=gpu.backend,
        )
        if bumped is not None and bumped > int(recipe["n_cpu_moe"]):
            with_more_cpu = replace(model, recipe={**recipe, "n_cpu_moe": bumped})
            bumped_ctx = largest_fitting_ctx(cfg, with_more_cpu, gpu, budget_mb)
            if bumped_ctx is not None:
                recipe["n_cpu_moe"] = bumped
                ctx = bumped_ctx
    if ctx is None and recipe.get("mmproj") and "mmproj_offload" not in recipe:
        in_ram = replace(model, recipe={**recipe, "mmproj_offload": False})
        ctx = largest_fitting_ctx(cfg, in_ram, gpu, budget_mb)
        if ctx is not None:
            recipe["mmproj_offload"] = False
            log.info(
                "model %s: no room on the GPU for its vision projector; keeping it in "
                "system RAM, so images are slower",
                model.name,
            )
    recipe["ctx"] = ctx or min(recipe["ctx"], 4096)


def add_local_model(
    cfg: Config,
    *,
    name: str,
    path: str,
    gpu_pci_slot: str,
    port: int | None = None,
    display_name: str = "",
    kv_class: str = "default",
    aliases: list[str] | None = None,
    recipe_overrides: dict[str, Any] | None = None,
) -> ModelConfig:
    """Register an already-downloaded GGUF in the config.

    Picks a recipe based on the bound GPU's arch and VRAM, then applies any overrides.
    """
    if not NAME_RE.match(name):
        raise ValueError(f"Model name '{name}' must match [a-z0-9][a-z0-9._-]*")
    # llama.cpp loads a split model only from its first shard, which also holds the metadata.
    p = gguf_shards(Path(path).expanduser().resolve())[0]
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")
    gpu = cfg.find_gpu(gpu_pci_slot)
    if gpu is None:
        raise ValueError(f"GPU {gpu_pci_slot} not in config — run `arc-llama init` first.")
    # Prefer GGUF metadata over the filename heuristic for kv_class unless the
    # caller passed an explicit (non-default) hint. MoE models in particular
    # (Gemma-4 A4B, Qwen3 A3B) share a filename family with dense variants.
    if kv_class == "default":
        inferred = infer_kv_class_from_path(p)
        if inferred is not None:
            kv_class = inferred
            log.info("model %s: kv_class=%s from GGUF metadata", name, kv_class)
    used_ports = {m.port for m in cfg.models}
    port = port or _next_free_port(used_ports)
    if port in used_ports:
        raise ValueError(f"Port {port} already in use by another model.")
    if any(m.name == name for m in cfg.models):
        raise ValueError(f"Model name '{name}' already registered.")
    # Build a recipe that fits this GPU.
    from arc_llama.arch import Arch, Backend

    arch = Arch(gpu.arch) if gpu.arch else Arch.UNKNOWN
    backend = Backend(gpu.backend) if gpu.backend else Backend.SYCL
    trained_ctx = trained_context_length(p)
    exact_kv_bytes = kv_bytes_per_token_f16(p)
    recipe = default_recipe(
        arch=arch,
        vram_mb=gpu.vram_mb or 8192,
        model_file_mb=gguf_weight_bytes(p) // (1024 * 1024),
        kv_class=kv_class,
        backend=backend,
        trained_ctx=trained_ctx,
        llama_server=cfg.paths.llama_server,
        f16_bytes_per_token=exact_kv_bytes,
        kv_f16_at_ctx=_make_kv_sizer(p),
    )
    recipe_dict: dict[str, Any] = recipe_to_dict(recipe)
    ov = recipe_overrides or {}
    if ov.get("embedding") and ov.get("reranking"):
        raise ValueError("A model cannot be both an embedding model and a reranker.")
    if ov.get("reranking"):
        role = "reranking"
    elif ov.get("embedding"):
        role = "embedding"
    elif ov.get("reranking") is False and ov.get("embedding") is False:
        role = "chat"
    else:
        detected_role = detect_model_role(p)
        if detected_role == "reranking" and ov.get("reranking") is False:
            role = "chat"
        elif detected_role == "embedding" and ov.get("embedding") is False:
            role = "chat"
        else:
            role = detected_role
    is_non_chat = role in ("embedding", "reranking")
    if is_non_chat:
        _apply_non_chat_recipe(recipe_dict, role, overrides=ov)
        log.info("model %s: detected role=%s", name, role)
    else:
        mmproj = find_mmproj(p)
        if mmproj is not None:
            recipe_dict["mmproj"] = str(mmproj)
            log.info("model %s: pairing vision projector %s", name, mmproj.name)
        # Auto-enable draft-mtp for models that actually carry MTP heads.
        # Measured B60/Qwen3.6-27B-MTP: draft-mtp n_max 1–4 ≈ +20% gen vs none;
        # n_max 5–6 regresses. Pin n_max=3 (llama default / mid of the good band).
        if has_mtp_heads(p):
            recipe_dict.update(auto_mtp_recipe(p, backend.value, name))
        else:
            draft = find_draft_model(p)
            if draft is not None:
                recipe_dict["spec_type"] = "draft-mtp"
                recipe_dict["spec_draft_model"] = str(draft)
                recipe_dict["spec_draft_ngl"] = DEFAULT_SPEC_DRAFT_NGL
                recipe_dict["spec_draft_n_max"] = DEFAULT_SPEC_DRAFT_N_MAX
                log.info(
                    "model %s: found sidecar draft %s; auto-enabling draft-mtp "
                    "with --spec-draft-model (spec_draft_n_max=%d)",
                    name,
                    draft.name,
                    DEFAULT_SPEC_DRAFT_N_MAX,
                )
    # Suggest MoE expert offload when the estimated footprint needs it.
    if is_moe(p):
        _apply_moe_offload_and_ctx(
            p,
            vram_mb=gpu.vram_mb or 8192,
            recipe_dict=recipe_dict,
            kv_class=kv_class,
            backend=backend.value,
            trained_ctx=trained_ctx,
            preserve_ctx=bool(recipe_overrides and "ctx" in recipe_overrides),
            label=f"model {name}",
        )
    if recipe_overrides:
        recipe_dict.update(recipe_overrides)
    if is_non_chat:
        _apply_non_chat_recipe(recipe_dict, role, overrides=ov)
    else:
        flags = recipe_dict.get("extra_flags") or []
        if "--reasoning=off" not in flags and not any(flags[i:i + 2] == ["--reasoning", "off"] for i in range(len(flags))):
            recipe_dict.setdefault("reasoning_budget", 256)
    mc = ModelConfig(
        name=name,
        path=str(p),
        port=port,
        gpu_pci_slot=gpu_pci_slot,
        display_name=display_name or name,
        kv_class=kv_class,
        recipe=recipe_dict,
        aliases=aliases or [p.name],
    )
    if "ctx" not in ov:
        _fit_new_recipe(cfg, mc, gpu)
    _sync_non_chat_batch(mc.recipe, overrides=ov)
    cfg.models.append(mc)
    return mc


# ---------------------------------------------------------------------------
# Auto-discovery
# ---------------------------------------------------------------------------

# Filename → kv_class hints, evaluated in order. First match wins.
_KV_CLASS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"gemma[\W_-]*[234]", re.IGNORECASE), "gemma_swa"),
    (re.compile(r"phi[\W_-]*4", re.IGNORECASE), "phi4"),
    (re.compile(r"deepseek[\W_-]*r1[\W_-]*distill", re.IGNORECASE), "deepseek_r1_distill"),
    (re.compile(r"llama[\W_-]*(3|4)", re.IGNORECASE), "llama3"),
    (re.compile(r"qwen[\W_-]*2[.\W_-]*5", re.IGNORECASE), "qwen2_5"),
    (re.compile(r"qwen[\W_-]*3[.\W_-]*6?[\W_-]*27b(?!.*a3b)", re.IGNORECASE), "qwen3_dense"),
    (re.compile(r"qwen[\W_-]*3(?!.*a3b)(?!.*moe)", re.IGNORECASE), "qwen3_dense"),
    (
        re.compile(
            r"(qwen[\W_-]*3.*a3b|qwen[\W_-]*3.*moe|carnice|huihui.*30b.*a3b)", re.IGNORECASE
        ),
        "moe_a3b",
    ),
]

# Common quant tier markers that look good in display names.
_QUANT_TIER_RE = re.compile(
    r"\b(IQ\d_[A-Z_]*|Q\d_[KS]_[A-Z]+|Q\d_K|Q\d_\d|Q8_0|UD-[A-Z0-9_]+)\b",
    re.IGNORECASE,
)


# --- Speculative sidecar-draft detection -----------------------------------
# Some models ship their MTP/EAGLE draft heads as a separate small GGUF next to
# the main weights (e.g. `mtp-gemma-4-26B-A4B-it.gguf`). We auto-pair them so
# the fast speculative recipe works without the user knowing the file exists.

# A draft carries the marker as a *prefix*. This deliberately does NOT match a
# mid-name 'MTP' (e.g. `Qwen3.6-27B-MTP-...`), which is a full model with
# *embedded* heads, not a sidecar draft.
_DRAFT_PREFIX_RE = re.compile(r"^(mtp|dflash\d*|draft|eagle|medusa)[-_.]", re.IGNORECASE)

DEFAULT_SPEC_DRAFT_N_MAX = 3  # B60-measured good band is 1–4; 5–6 regress.
# Dense qwen35 (Qwen3.6/3.8 27B) with an embedded MTP head on SYCL, b12243,
# B60: short chat 25.4 -> 29.2 t/s median with this preset.
HYBRID_MTP_SPEC_TYPE = "draft-mtp,ngram-mod"
HYBRID_MTP_P_MIN = 0.75


def auto_mtp_recipe(path: Path, backend: str, name: str) -> dict[str, Any]:
    """Speculation settings for a GGUF with embedded MTP heads, or {} for none.

    Clear spec_type in the model's recipe to switch it off.
    """
    if not is_hybrid_ssm(path):
        log.info("model %s has embedded MTP heads; auto-enabling draft-mtp n_max=%d", name, DEFAULT_SPEC_DRAFT_N_MAX)
        return {"spec_type": "draft-mtp", "spec_draft_n_max": DEFAULT_SPEC_DRAFT_N_MAX}
    if backend != "sycl" or is_moe(path):
        # Measured only for the dense hybrid on SYCL; MoE hybrids lost speed
        # with MTP and Vulkan MTP on Intel is untested.
        log.info("model %s has MTP heads; not auto-enabling MTP on %s for this architecture", name, backend)
        return {}
    log.info("model %s has embedded MTP heads; auto-enabling %s on SYCL", name, HYBRID_MTP_SPEC_TYPE)
    return {
        "spec_type": HYBRID_MTP_SPEC_TYPE,
        "spec_draft_n_max": DEFAULT_SPEC_DRAFT_N_MAX,
        "spec_draft_p_min": HYBRID_MTP_P_MIN,
    }
DEFAULT_SPEC_DRAFT_NGL = 999  # fully offload the (small) draft to the GPU.


def _sibling_ggufs(directory: Path) -> list[Path]:
    """List *.gguf files in `directory` via os.listdir.

    Deliberately avoids Path.glob, which stats the directory's mode and so
    trips test stat-mocks; os.listdir needs no stat on the entries.
    """
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return sorted(directory / n for n in names if n.lower().endswith(".gguf"))


_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)


def _model_key(name: str) -> str:
    """Normalise a GGUF filename to a comparable base key.

    Drops the extension, a split-shard suffix, a leading draft marker,
    quant-tier tokens, and every non-alphanumeric, so `mtp-gemma-4-26B-A4B-it.gguf`
    and `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` reduce to comparable stems
    (`gemma426ba4bit` vs `gemma426ba4bitqat`).
    """
    stem = name[:-5] if name.lower().endswith(".gguf") else name
    stem = _SHARD_SUFFIX_RE.sub("", stem)
    stem = _DRAFT_PREFIX_RE.sub("", stem)
    stem = _QUANT_TIER_RE.sub("", stem)
    return re.sub(r"[^a-z0-9]", "", stem.lower())


def find_draft_model(main_path: Path | str, siblings: list[Path] | None = None) -> Path | None:
    """Return a sidecar speculative-draft GGUF for `main_path`, or None.

    A sibling in the same directory qualifies when it carries a draft-marker
    prefix, is smaller than the main model, and shares its base name.
    """
    main = Path(main_path)
    try:
        main.stat()
        main_size = gguf_total_bytes(main)
    except OSError:
        return None
    if siblings is None:
        siblings = _sibling_ggufs(main.parent)
    main_key = _model_key(main.name)
    if not main_key:
        return None
    for s in siblings:
        if s.name == main.name or not _DRAFT_PREFIX_RE.match(s.name):
            continue
        try:
            s.stat()
            if s != gguf_shards(s)[0] or missing_shards(s):
                continue
            if gguf_total_bytes(s) >= main_size:  # a draft is smaller than its target
                continue
        except OSError:
            continue
        draft_key = _model_key(s.name)
        if draft_key and main_key.startswith(draft_key):
            return s
    return None


def looks_like_draft(path: Path | str, siblings: list[Path] | None = None) -> bool:
    """True if `path` is a sidecar draft belonging to some larger sibling.

    Used by scan to avoid registering a draft GGUF as a standalone model.
    """
    p = Path(path)
    if not _DRAFT_PREFIX_RE.match(p.name):
        return False
    if siblings is None:
        siblings = _sibling_ggufs(p.parent)
    for s in siblings:
        if s.name == p.name:
            continue
        d = find_draft_model(s, siblings)
        if d is not None and (d.name == p.name or p.name in {x.name for x in gguf_shards(d)}):
            return True
    return False


def infer_kv_class(filename: str) -> str:
    """Guess the kv_class for VRAM estimation from the GGUF filename."""
    for pattern, kv_class in _KV_CLASS_PATTERNS:
        if pattern.search(filename):
            return kv_class
    return "default"


def infer_kv_class_from_path(path: Path) -> str | None:
    """Infer kv_class from GGUF metadata when available.

    More reliable than the filename heuristic for families that share a name
    across dense and MoE variants (e.g. Gemma-4, Qwen3): the architecture
    string is identical, so ``expert_count`` metadata is what actually tells
    dense and MoE apart. Returns None when metadata can't decide, so the
    caller falls back to ``infer_kv_class`` (filename) or ``"default"``.
    """
    meta = read_gguf_meta(path)
    if not meta:
        return None
    # MoE is the highest-value signal: dense and MoE variants of the same
    # family share an architecture string, so expert_count distinguishes them.
    if is_moe(path):
        return "moe_a3b"
    arch = str(meta.get("architecture", "")).lower()
    if arch.startswith("gemma"):
        return "gemma_swa"
    if arch == "phi4" or arch.startswith("phi4"):
        return "phi4"
    return None


def resolve_kv_class(path: Path, explicit: str = "default") -> str:
    """Pick the kv_class for VRAM sizing.

    Order of precedence:
      1. an explicit, non-default override from the caller (CLI flag),
      2. GGUF metadata (MoE / Gemma / Phi-4 — the cases the filename gets wrong),
      3. the filename heuristic,
      4. ``"default"``.
    """
    if explicit != "default":
        return explicit
    meta_kv = infer_kv_class_from_path(path)
    if meta_kv is not None:
        return meta_kv
    return infer_kv_class(path.name)


def short_name_from_path(path: Path, used: set[str]) -> str:
    """Generate a unique [a-z0-9._-]+ slug for a discovered GGUF.

    We prefer the file *stem* (e.g. `Qwen3.6-27B-Q4_K_M`) over the parent
    directory name — stems are more descriptive and survive the common case
    where multiple GGUFs share a directory like `/srv/models/`.
    """
    base = re.sub(r"[^a-z0-9._-]+", "-", path.stem.lower()).strip(".-")
    # Strip noise suffixes Unsloth/quanters tend to bolt on.
    base = re.sub(r"[._-](gguf|imatrix)$", "", base)
    if not base or not NAME_RE.match(base):
        # Last-ditch fallback — parent dir + stem.
        base = re.sub(
            r"[^a-z0-9._-]+", "-", f"{path.parent.name.lower()}-{path.stem.lower()}"
        ).strip("-")
    if not base:
        base = "model"
    if base not in used:
        return base
    n = 2
    while f"{base}-{n}" in used:
        n += 1
    return f"{base}-{n}"


def infer_display_name(path: Path) -> str:
    """A friendlier display name from a GGUF filename — stem + quant tier."""
    stem = path.stem
    return stem.replace("_", " ").replace("-", " ").strip()


# Auxiliary GGUFs that must never be registered as standalone models.
# Each of these ships alongside a real model and is consumed by it at load
# time, so discovery counts them as skipped rather than new.
_AUX_GGUF_RE = re.compile(
    r"(^|[-_.])(mmproj|projector|clip|vision|vision[-_.]?proj(ect(ion)?)?)([-_.]|$)",
    re.IGNORECASE,
)
# Multi-token-predictor draft sidecars, e.g. `model.mtp.gguf` — some vendors
# publish the speculative draft heads under a bare `.mtp.gguf` suffix instead
# of a `mtp-` prefix sibling.
_MTP_SUFFIX_RE = re.compile(r"[-_.]mtp\.gguf$", re.IGNORECASE)
# In-flight download scratch names: a partial file is not loadable yet.
# Matches only true trailing extensions (`model.gguf.lock`), never a
# legitimate model whose stem happens to end in `-lock`.
_PARTIAL_FILE_RE = re.compile(
    r"\.(partial|incomplete|lock|tmp|crdownload|download)$", re.IGNORECASE
)
# Cache/aux directories that discovery never descends into.
_SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".cache",
    ".ipynb_checkpoints",
    "node_modules",
    ".venv",
    "venv",
    ".hf_transfer",
    ".huggingface_download_cache",
    ".lock",
}


def is_draft_gguf(filename: str) -> bool:
    """True if ``filename`` names a speculative-decoding draft GGUF sidecar."""
    name = Path(filename).name.lower()
    if not name.endswith(".gguf") or is_secondary_shard(name):
        return False
    stem = name[:-5]
    stripped = _DRAFT_PREFIX_RE.sub("", stem)
    if _AUX_GGUF_RE.search(stem) or _AUX_GGUF_RE.search(stripped):
        return False
    return bool(_DRAFT_PREFIX_RE.match(name) or _MTP_SUFFIX_RE.search(name))


def is_auxiliary_gguf(filename: str) -> bool:
    """True if `filename` names an auxiliary GGUF rather than a model.

    Covers multimodal projections (mmproj/projector/clip/vision), MTP/nextn
    draft sidecars, and partial-download scraps. Such files live next to a
    real model GGUF and are consumed automatically by whoever owns them:
    a *pairable* sidecar is skipped after `find_draft_model` links it; an
    unpairable one stays a file nobody ever loads standalone.
    """
    lowered = filename.lower()
    if not lowered.endswith(".gguf"):
        lowered = lowered + ".gguf"
    if is_secondary_shard(lowered):
        # Shards 2..N of a split model belong to shard 1's registration.
        return True
    if _MTP_SUFFIX_RE.search(lowered):
        return True
    stem = lowered[:-5]
    if _AUX_GGUF_RE.search(stem):
        return True
    stem = _DRAFT_PREFIX_RE.sub("", stem)  # `mmproj-...` after a draft marker
    if _AUX_GGUF_RE.search(stem):
        return True
    return False


_MMPROJ_RE = re.compile(r"(^|[-_.])(mmproj|projector)([-_.]|$)", re.IGNORECASE)
_TOKEN_SPLIT_RE = re.compile(r"[-_.\s]+")
# Tokens that describe precision or packaging rather than the model family.
_NON_FAMILY_TOKEN_RE = re.compile(
    r"^(mmproj|projector|model|gguf|f16|bf16|f32|fp16|fp32|q\d.*|iq\d.*|\d+)$", re.IGNORECASE
)
_MMPROJ_PRECISION_RANK = {"f16": 0, "bf16": 1, "fp16": 0, "f32": 2, "fp32": 2}


def _family(stem: str) -> str | None:
    """First descriptive token of a GGUF stem (``gemma``, ``qwen2``, ...).

    Quant, precision and ``mmproj`` tokens are skipped, so a bare
    ``mmproj-F16`` has no family.
    """
    for token in _TOKEN_SPLIT_RE.split(stem):
        if token and not _NON_FAMILY_TOKEN_RE.match(token):
            return token.lower()
    return None


def is_mmproj_gguf(path: Path | str) -> bool:
    """True when ``path`` names a multimodal projector GGUF."""
    name = Path(path).name
    return name.lower().endswith(".gguf") and bool(_MMPROJ_RE.search(name[:-5]))


def find_mmproj(model_path: Path | str, siblings: list[Path] | None = None) -> Path | None:
    """Return the vision projector that belongs to ``model_path``, if any.

    Projectors are paired only from the model's own directory. A projector
    whose name shares a family token with the model (``mmproj-gemma-3-...``
    next to ``gemma-3-...``) is preferred. A generic one (``mmproj-F16.gguf``,
    as Hugging Face repos ship it) is used only when every model in the
    directory belongs to the same family, so a projector is never attached
    to an unrelated model that happens to share a folder. F16 is preferred
    over BF16 and F32 when several fit.
    """
    main = Path(model_path)
    if siblings is None:
        try:
            siblings = [p for p in main.parent.iterdir() if p.is_file()]
        except OSError:
            return None
    projectors = [p for p in siblings if is_mmproj_gguf(p)]
    if not projectors:
        return None
    model_family = _family(main.stem)
    if model_family is None:
        return None
    others = [
        p
        for p in siblings
        if p.name.lower().endswith(".gguf") and not is_auxiliary_gguf(p.name) and p != main
    ]
    same_family_dir = all(_family(p.stem) == model_family for p in others)

    def rank(p: Path) -> tuple[int, str]:
        tokens = {t.lower() for t in _TOKEN_SPLIT_RE.split(p.stem)}
        precision = min((_MMPROJ_PRECISION_RANK.get(t, 3) for t in tokens), default=3)
        return (precision, p.name)

    matched = [p for p in projectors if _family(p.stem) == model_family]
    if matched:
        return sorted(matched, key=rank)[0]
    generic = [p for p in projectors if _family(p.stem) is None]
    if generic and same_family_dir:
        return sorted(generic, key=rank)[0]
    return None


def is_partial_download(path: Path | str) -> bool:
    """True if `path` looks like a lock/partial-download file, GGUF or not."""
    return bool(_PARTIAL_FILE_RE.search(Path(path).name.lower()))


def is_skipped_dir(filename: str) -> bool:
    """True if a directory named `filename` is auxiliary (cache/VCS/...) and
    should never be descended into during discovery."""
    return filename in _SKIP_DIRS or filename.startswith(".gguf") and len(filename) > 5


def _resolve_scan_paths(cfg: Config, extra: list[Path] | None = None) -> list[Path]:
    """Build the deduped, existing list of dirs to walk for GGUFs."""
    paths: list[Path] = []
    seen: set[Path] = set()
    candidates = [Path(cfg.paths.models_dir).expanduser()]
    candidates.extend(Path(p).expanduser() for p in cfg.paths.scan_paths)
    if extra:
        candidates.extend(Path(p).expanduser() for p in extra)
    for c in candidates:
        try:
            r = c.resolve()
        except OSError:
            continue
        if r in seen or not r.is_dir():
            continue
        seen.add(r)
        paths.append(r)
    return paths


def discover_ggufs(
    cfg: Config, extra_paths: list[Path] | None = None, max_depth: int = 4
) -> list[Path]:
    """Walk the configured + extra scan paths and return every *.gguf file found.

    Hidden dirs and symlinked dirs are skipped to avoid loops. Bounded depth
    keeps a stray scan of `/` from running forever. Auxiliary files (mmproj
    projections, `.mtp.gguf` sidecars, partial downloads/locks) and cache
    directories are excluded here — use `scan_models` for per-category counts.
    """
    found: dict[Path, None] = {}
    for root in _resolve_scan_paths(cfg, extra_paths):
        for path in _walk_for_ggufs(root, max_depth):
            if is_auxiliary_gguf(path.name) or is_partial_download(path):
                continue
            found[path] = None
    return list(found.keys())


def _walk_for_ggufs(
    root: Path, max_depth: int, skipped_dirs: list[Path] | None = None
) -> list[Path]:
    out: list[Path] = []
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            entries = list(cur.iterdir())
        except (OSError, PermissionError):
            continue
        for e in entries:
            name = e.name
            if name.startswith("."):
                continue
            try:
                if e.is_symlink():
                    continue
                if e.is_dir():
                    if depth >= max_depth:
                        continue
                    if is_skipped_dir(name):
                        if skipped_dirs is not None:
                            skipped_dirs.append(e)
                        continue
                    stack.append((e, depth + 1))
                elif e.is_file() and name.lower().endswith(".gguf"):
                    # llama.cpp's split loader requires a lowercase .gguf suffix.
                    if split_info(name) is not None and not name.endswith(".gguf"):
                        continue
                    out.append(e.resolve())
            except OSError:
                continue
    return out


def register_discovered(
    cfg: Config,
    paths: list[Path],
    *,
    gpu_pci_slot: str | None = None,
    port_start: int = 18080,
) -> list[ModelConfig]:
    """Auto-register every newly-found GGUF in `paths` against the cfg.

    Skips files already registered (by absolute path). Picks a recipe via
    `default_recipe(arch, vram, file_size, kv_class)` so context length is
    sized to the bound GPU's VRAM. Returns the list of newly-added entries.
    """
    if not cfg.gpus:
        raise ValueError("No GPUs in config — run `arc-llama init` first.")
    if gpu_pci_slot is None:
        enabled = next((g for g in cfg.gpus if g.enabled), None)
        if enabled is None:
            enabled = cfg.gpus[0]
        gpu_pci_slot = enabled.pci_slot
    gpu = cfg.find_gpu(gpu_pci_slot)
    if gpu is None:
        raise ValueError(f"Unknown GPU: {gpu_pci_slot}")
    from arc_llama.arch import Arch, Backend

    arch = Arch(gpu.arch) if gpu.arch else Arch.UNKNOWN
    backend = Backend(gpu.backend) if gpu.backend else Backend.SYCL
    existing_paths = {Path(m.path).resolve() for m in cfg.models}
    used_names = {m.name for m in cfg.models}
    used_ports = {m.port for m in cfg.models}
    added: list[ModelConfig] = []
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in existing_paths:
            continue
        if not rp.exists():
            continue
        if looks_like_draft(rp):
            log.info("skipping %s (speculative draft for a sibling model)", rp.name)
            continue
        kv_class = resolve_kv_class(rp)
        trained_ctx = trained_context_length(rp)
        exact_kv_bytes = kv_bytes_per_token_f16(rp)
        recipe = default_recipe(
            arch=arch,
            vram_mb=gpu.vram_mb or 8192,
            model_file_mb=gguf_weight_bytes(rp) // (1024 * 1024),
            kv_class=kv_class,
            backend=backend,
            trained_ctx=trained_ctx,
            llama_server=cfg.paths.llama_server,
            f16_bytes_per_token=exact_kv_bytes,
            kv_f16_at_ctx=_make_kv_sizer(rp),
        )
        recipe_dict: dict[str, Any] = recipe_to_dict(recipe)
        role = detect_model_role(rp)
        if role in ("embedding", "reranking"):
            _apply_non_chat_recipe(recipe_dict, role)
            log.info("discovered %s: detected role=%s", rp.name, role)
        else:
            flags = recipe_dict.get("extra_flags") or []
            if "--reasoning=off" not in flags and not any(flags[i:i + 2] == ["--reasoning", "off"] for i in range(len(flags))):
                recipe_dict.setdefault("reasoning_budget", 256)
            mmproj = find_mmproj(rp)
            if mmproj is not None:
                recipe_dict["mmproj"] = str(mmproj)
                log.info("discovered %s: pairing vision projector %s", rp.name, mmproj.name)
            # Auto-enable draft-mtp for discovered models that carry MTP heads.
            # n_max=3 pinned from B60 measurements (see bench_results/SUMMARY.md).
            if has_mtp_heads(rp):
                recipe_dict.update(auto_mtp_recipe(rp, backend.value, rp.name))
            else:
                draft = find_draft_model(rp)
                if draft is not None:
                    recipe_dict["spec_type"] = "draft-mtp"
                    recipe_dict["spec_draft_model"] = str(draft)
                    recipe_dict["spec_draft_ngl"] = DEFAULT_SPEC_DRAFT_NGL
                    recipe_dict["spec_draft_n_max"] = DEFAULT_SPEC_DRAFT_N_MAX
                    log.info(
                        "discovered %s: sidecar draft %s; auto-enabling draft-mtp n_max=%d",
                        rp.name,
                        draft.name,
                        DEFAULT_SPEC_DRAFT_N_MAX,
                    )
        # Suggest MoE expert offload when the estimated footprint needs it.
        if is_moe(rp):
            _apply_moe_offload_and_ctx(
                rp,
                vram_mb=gpu.vram_mb or 8192,
                recipe_dict=recipe_dict,
                kv_class=kv_class,
                backend=backend.value,
                trained_ctx=trained_ctx,
                label=f"discovered {rp.name}",
            )
        if role in ("embedding", "reranking"):
            _apply_non_chat_recipe(recipe_dict, role)
        name = short_name_from_path(rp, used_names)
        used_names.add(name)
        port = port_start
        while port in used_ports:
            port += 1
        used_ports.add(port)
        mc = ModelConfig(
            name=name,
            path=str(rp),
            port=port,
            gpu_pci_slot=gpu_pci_slot,
            display_name=infer_display_name(rp),
            kv_class=kv_class,
            recipe=recipe_dict,
            aliases=[rp.name],
        )
        _fit_new_recipe(cfg, mc, gpu)
        _sync_non_chat_batch(mc.recipe)
        cfg.models.append(mc)
        added.append(mc)
        existing_paths.add(rp)
        log.info(
            "discovered %s → %s (kv=%s, ctx=%d, port=%d)",
            rp.name,
            name,
            kv_class,
            mc.recipe["ctx"],
            port,
        )
    return added


@dataclass
class ScanResult:
    """Outcome of one discovery pass (`scan_models`).

    `new` lists models registered by this scan; `unchanged` counts GGUFs
    that already have a registered entry; `skipped_aux` counts auxiliary
    files (mmproj projections, `.mtp` drafts, partial downloads) and
    `skipped_dirs` the cache directories not descended into; `stale`
    lists registered models whose files no longer exist. `pruned` is the
    subset of `stale` actually removed by `--prune`.
    """

    new: list[ModelConfig] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    skipped_aux: list[Path] = field(default_factory=list)
    skipped_dirs: list[Path] = field(default_factory=list)
    stale: list[ModelConfig] = field(default_factory=list)
    pruned: list[ModelConfig] = field(default_factory=list)

    def counts_line(self) -> str:
        """One-line human summary of the scan: `X new, Y unchanged, ...`."""
        parts = [
            f"{len(self.new)} new",
            f"{len(self.unchanged)} unchanged",
            f"{len(self.skipped_aux)} skipped",
            f"{len(self.stale)} stale",
        ]
        if self.pruned:
            parts.append(f"{len(self.pruned)} pruned")
        return ", ".join(parts)


def _model_files_exist(path: str) -> bool:
    try:
        p = Path(path).expanduser()
        return p.exists() and not missing_shards(p)
    except OSError:
        return False


def prune_missing_models(cfg: Config) -> list[ModelConfig]:
    """Drop registered models whose backing GGUF no longer exists.

    Returns the removed entries. Only the registry is updated — the
    (already-missing) files are of course never touched.
    """
    stale: list[ModelConfig] = []
    kept: list[ModelConfig] = []
    for m in cfg.models:
        if _model_files_exist(m.path):
            kept.append(m)
        else:
            stale.append(m)
    if stale:
        cfg.models[:] = kept
    return stale


def find_stale_models(cfg: Config) -> list[ModelConfig]:
    """Registered models whose backing GGUF no longer exists (no mutation)."""
    stale: list[ModelConfig] = []
    for m in cfg.models:
        if not _model_files_exist(m.path):
            stale.append(m)
    return stale


def scan_models(
    cfg: Config,
    extra_paths: list[Path] | None = None,
    *,
    gpu_pci_slot: str | None = None,
    prune: bool = False,
    max_depth: int = 4,
) -> ScanResult:
    """One full discovery pass: find GGUFs, register new ones, report counts.

    Non-destructive by default: stale registered entries (file gone) are
    reported in `result.stale` but only removed when `prune=True` — exactly
    what `arc-llama scan` and its `--prune` flag expose. Registered paths
    that still exist count as `unchanged`; auxiliary files and cache dirs
    count as skipped and are neither registered nor traversed.
    """
    res = ScanResult()
    existing_paths: set[Path] = set()
    for m in cfg.models:
        try:
            existing_paths.add(Path(m.path).expanduser().resolve())
        except OSError:
            continue

    for root in _resolve_scan_paths(cfg, extra_paths):
        for path in _walk_for_ggufs(root, max_depth, skipped_dirs=res.skipped_dirs):
            if is_auxiliary_gguf(path.name) or is_partial_download(path):
                res.skipped_aux.append(path)
                log.info("scan: skipping auxiliary file %s", path)
                continue
            if path in existing_paths:
                res.unchanged.append(path)
                continue
            if looks_like_draft(path):
                res.skipped_aux.append(path)
                log.info("scan: skipping speculative draft %s", path.name)
                continue
            res.new.extend(register_discovered(cfg, [path], gpu_pci_slot=gpu_pci_slot))

    if prune:
        res.pruned = prune_missing_models(cfg)
    else:
        res.stale = find_stale_models(cfg)
    return res


def _hf_file_digest(sibling: Any) -> tuple[str, bool]:
    """LFS hashes name raw bytes; git blob IDs also hash their size header."""
    lfs = getattr(sibling, "lfs", None)
    if lfs is not None:
        digest = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            return digest.lower(), False
    else:
        digest = getattr(sibling, "blob_id", None)
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{40}", digest):
            return digest.lower(), True
    raise ValueError(f"No verifiable content digest for {getattr(sibling, 'rfilename', '(unknown file)')}")


def _verify_hf_download(path: Path, sibling: Any) -> None:
    expected, git_blob = _hf_file_digest(sibling)
    size = path.stat().st_size
    expected_size = getattr(sibling, "size", None)
    if isinstance(expected_size, int) and size != expected_size:
        raise ValueError(f"Downloaded file size mismatch: {path.name}")
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Downloaded file checksum mismatch: {path.name}")


_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_RANGE_TOTAL_RE = re.compile(r"^bytes\s+\*/(\d+)$", re.IGNORECASE)
_CROSS_ORIGIN_STRIP_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization"})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_DOWNLOAD_REDIRECTS = 10


def _same_origin(a: str, b: str) -> bool:
    """Return True when two HTTP(S) URLs share scheme, host, and effective port."""
    pa, pb = urlsplit(a), urlsplit(b)
    sa, sb = pa.scheme.lower(), pb.scheme.lower()
    ha = (pa.hostname or "").strip().lower().rstrip(".")
    hb = (pb.hostname or "").strip().lower().rstrip(".")
    if not sa or sa != sb or not ha or ha != hb:
        return False
    default_a = 443 if sa == "https" else 80 if sa == "http" else None
    default_b = 443 if sb == "https" else 80 if sb == "http" else None
    return (pa.port or default_a) == (pb.port or default_b)


def _write_text_atomic(path: Path, text: str) -> None:
    import tempfile
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}-", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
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


def _download_file_resumable(
    url: str,
    dest: Path,
    *,
    headers: Mapping[str, str] | None = None,
    expected_size: int | None = None,
) -> Path:
    """Download ``url`` into ``dest`` using HTTP ``Range`` to resume partial bytes."""
    import httpx

    from arc_llama.http_client import sync_http_client

    if urlsplit(url).scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported download URL scheme: {urlsplit(url).scheme!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        dest.unlink()
    existing_size = dest.stat().st_size if dest.is_file() else 0
    if expected_size is not None and expected_size > 0:
        if existing_size == expected_size:
            return dest
        if existing_size > expected_size:
            dest.unlink(missing_ok=True)
            existing_size = 0

    base_headers = {str(k): str(v) for k, v in (headers or {}).items()}
    restarted = False
    pinned_total: int | None = expected_size if (expected_size is not None and expected_size > 0) else None
    max_windows = 10_000
    windows = 0

    while True:
        current_url = url
        req_headers = dict(base_headers)
        for key in list(req_headers):
            if key.lower() == "accept-encoding":
                del req_headers[key]
        req_headers["Accept-Encoding"] = "identity"
        if existing_size > 0:
            req_headers["Range"] = f"bytes={existing_size}-"
        else:
            for key in list(req_headers):
                if key.lower() == "range":
                    del req_headers[key]

        restart_from_zero = False
        continue_next_window = False
        for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
            if urlsplit(current_url).scheme.lower() not in {"http", "https"}:
                raise ValueError(
                    f"Unsupported redirect URL scheme: {urlsplit(current_url).scheme!r}"
                )
            with sync_http_client(
                current_url,
                timeout=httpx.Timeout(30.0, read=60.0),
                follow_redirects=False,
            ) as client:
                with client.stream("GET", current_url, headers=req_headers) as resp:
                    if resp.status_code in _REDIRECT_STATUSES:
                        location = resp.headers.get("location")
                        if not location:
                            raise ValueError("Download redirect missing Location header")
                        next_url = urljoin(current_url, location)
                        if urlsplit(next_url).scheme.lower() not in {"http", "https"}:
                            raise ValueError(
                                f"Unsupported redirect URL scheme: {urlsplit(next_url).scheme!r}"
                            )
                        if not _same_origin(current_url, next_url):
                            for key in list(req_headers):
                                if key.lower() in _CROSS_ORIGIN_STRIP_HEADERS:
                                    del req_headers[key]
                        current_url = next_url
                        continue

                    if resp.status_code == 206:
                        encoding = resp.headers.get("content-encoding", "").strip().lower()
                        content_range = resp.headers.get("content-range", "").strip()
                        match = _CONTENT_RANGE_RE.match(content_range)
                        valid = False
                        start = end = 0
                        total: int | None = None
                        if encoding in {"", "identity"} and match is not None and existing_size > 0:
                            start = int(match.group(1))
                            end = int(match.group(2))
                            raw_total = match.group(3)
                            if start == existing_size and end >= start:
                                if raw_total == "*":
                                    if pinned_total is not None:
                                        total = pinned_total
                                        valid = end < total
                                else:
                                    total = int(raw_total)
                                    if end < total and (pinned_total is None or total == pinned_total):
                                        pinned_total = total
                                        valid = True
                        if not valid:
                            if not restarted:
                                dest.unlink(missing_ok=True)
                                existing_size = 0
                                pinned_total = (
                                    expected_size
                                    if (expected_size is not None and expected_size > 0)
                                    else None
                                )
                                restarted = True
                                restart_from_zero = True
                                break
                            raise ValueError(
                                f"Invalid partial response (Content-Encoding={encoding!r}, "
                                f"Content-Range={content_range!r})"
                            )
                        expected_slice = end - start + 1
                        written = 0
                        with dest.open("r+b") as out:
                            out.seek(existing_size)
                            out.truncate(existing_size)
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                if not chunk:
                                    continue
                                if written + len(chunk) > expected_slice:
                                    raise RuntimeError(
                                        "Partial response exceeded advertised Content-Range length"
                                    )
                                out.write(chunk)
                                written += len(chunk)
                            out.flush()
                        if written != expected_slice:
                            raise RuntimeError(
                                f"Partial download ended early: received {written} of {expected_slice} bytes"
                            )
                        if total is not None and end < total - 1:
                            windows += 1
                            if windows > max_windows:
                                raise RuntimeError(f"Too many partial range responses for {url}")
                            existing_size = end + 1
                            continue_next_window = True
                            break
                        return dest

                    if resp.status_code == 200:
                        written = 0
                        with dest.open("wb") as out:
                            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                                if chunk:
                                    out.write(chunk)
                                    written += len(chunk)
                            out.flush()
                        encoding = resp.headers.get("content-encoding", "").strip().lower()
                        raw_cl = resp.headers.get("content-length")
                        if encoding in {"", "identity"} and raw_cl and raw_cl.isascii() and raw_cl.isdigit():
                            if written != int(raw_cl):
                                raise RuntimeError(
                                    f"Download ended early: received {written} of {raw_cl} bytes"
                                )
                        if expected_size is not None and expected_size > 0 and written != expected_size:
                            raise RuntimeError(
                                f"Download size mismatch: received {written} of {expected_size} bytes"
                            )
                        return dest

                    if resp.status_code == 416:
                        content_range = resp.headers.get("content-range", "").strip()
                        match = _RANGE_TOTAL_RE.match(content_range)
                        if match is not None:
                            total = int(match.group(1))
                            if total == existing_size and (
                                expected_size is None or total == expected_size
                            ):
                                return dest
                        if not restarted:
                            dest.unlink(missing_ok=True)
                            existing_size = 0
                            pinned_total = (
                                expected_size
                                if (expected_size is not None and expected_size > 0)
                                else None
                            )
                            restarted = True
                            restart_from_zero = True
                            break
                        resp.raise_for_status()

                    resp.raise_for_status()
        else:
            raise RuntimeError(f"Too many redirects while downloading {url}")

        if not restart_from_zero and not continue_next_window:
            raise RuntimeError(f"Download did not complete for {url}")


def _fetch_hf_file(
    *,
    repo_id: str,
    filename: str,
    revision: str,
    local_dir: Path,
    token: str | None = None,
    expected_size: int | None = None,
) -> Path:
    """Fetch a single pinned Hugging Face file directly with HTTP ``Range`` resume."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo_id=repo_id, filename=filename, revision=revision)
    headers = build_hf_headers(token=token)
    dest = Path(local_dir) / filename
    return _download_file_resumable(url, dest, headers=headers, expected_size=expected_size)


def download_from_hf(
    spec: HFModelSpec,
    *,
    target_dir: Path,
    token: str | None = None,
    progress: bool = True,
    revision: str | None = None,
    staging_root: Path | None = None,
) -> Path:
    """Resolve a HFModelSpec to a concrete file path under `target_dir`.

    Imported lazily so users without huggingface-hub can still use arc-llama
    with already-downloaded files.
    """
    target_dir = Path(target_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise RuntimeError(
            "huggingface-hub is required for downloads. "
            "Install with `pip install huggingface-hub` or pre-download the GGUF "
            "and use `arc-llama add --path /path/to/model.gguf`."
        ) from e

    api = HfApi(token=token)
    accepted_revision = revision
    if revision is not None and not re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", revision):
        raise ValueError("Invalid immutable model revision")
    info = (api.model_info(spec.repo, files_metadata=True, revision=revision)
            if revision is not None else api.model_info(spec.repo, files_metadata=True))
    revision = info.sha
    if accepted_revision is not None and revision != accepted_revision:
        raise ValueError("The model hub returned a different revision than the accepted model")
    if not isinstance(revision, str) or not re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", revision):
        raise ValueError("The model hub did not provide an immutable repository revision")
    # Listing, metadata and every companion belong to one immutable commit.
    repo_files = list(api.list_repo_files(spec.repo, revision=revision))
    siblings = {item.rfilename: item for item in (info.siblings or [])}
    main_file, extras = plan_hf_files(spec, repo_files)
    names = list(dict.fromkeys([main_file, *extras]))
    for name in names:
        parts = PurePosixPath(name)
        if parts.is_absolute() or ".." in parts.parts or "\\" in name or ":" in name:
            raise ValueError("The model hub returned an invalid file path")
        if name not in siblings:
            raise ValueError(f"Missing integrity metadata for {name}")
        _hf_file_digest(siblings[name])
    # Do not expose new model files to discovery until the entire requested set
    # has downloaded and passed its pinned integrity checks. Publication is per
    # file; this is not a crash-atomic replacement of an existing multi-file set.
    # The staging folder is named for the repo and commit so a retry after a
    # dropped connection or a restart resumes partial files and keeps finished
    # shards; every file is verified again before it is published.
    key = hashlib.sha256(f"{spec.repo}@{revision}".encode()).hexdigest()[:16]
    staging = (staging_root or target_dir) / f".arc-download-{key}"
    planned_bytes = 0
    for name in names:
        if (target_dir / name).is_file():
            continue
        file_total = int(getattr(siblings[name], "size", 0) or 0)
        staged_file = staging / name
        staged_have = 0
        try:
            if staged_file.is_file() and not staged_file.is_symlink():
                staged_size = staged_file.stat().st_size
                staged_have = staged_size if staged_size <= file_total else 0
        except OSError:
            staged_have = 0
        planned_bytes += max(0, file_total - staged_have)
    if planned_bytes > 0:
        probe = target_dir
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        if free < planned_bytes:
            raise ValueError(
                f"Not enough disk space in {target_dir.parent}: need {planned_bytes / 2**30:.1f} GiB, "
                f"{free / 2**30:.1f} GiB free. Point paths.models_dir at a larger disk."
            )
    staging.mkdir(parents=True, exist_ok=True)
    try:
        _write_text_atomic(staging / ".arc-revision", revision)
        if staging_root is not None:
            _write_text_atomic(staging_root / ".arc-revision", revision)
    except OSError:
        log.debug("could not write .arc-revision marker", exc_info=True)
    published: set[str] = set()
    for name in names:
        existing = target_dir / name
        if existing.is_file() and not existing.is_symlink():
            try:  # already published by an earlier attempt that failed later
                _verify_hf_download(existing, siblings[name])
                published.add(name)
                continue
            except Exception:  # noqa: BLE001 - mismatched or partial: fetch it again
                pass
        file_size = int(getattr(siblings[name], "size", 0) or 0) or None
        source = Path(
            _fetch_hf_file(
                repo_id=spec.repo,
                filename=name,
                revision=revision,
                local_dir=staging,
                token=token,
                expected_size=file_size,
            )
        )
        # Resolve only the folder: the file itself may be a cache symlink.
        expected = staging / name
        if (source.parent.resolve() / source.name) != (expected.parent.resolve() / expected.name):
            raise ValueError("The model hub downloader returned an unexpected destination")
        if source.is_symlink():
            # Materialize and verify private bytes before publishing them.
            copy = source.with_name(source.name + ".verified-copy")
            shutil.copyfile(source, copy)
            source.unlink()
            copy.replace(source)
        try:
            _verify_hf_download(source, siblings[name])
        except Exception:
            # Bad bytes: drop the staging folder so a retry starts clean.
            shutil.rmtree(staging, ignore_errors=True)
            raise
    root = target_dir.resolve()
    for name in (n for n in names if n not in published):
        dest = target_dir / name
        if not dest.parent.resolve().is_relative_to(root):
            raise ValueError("Model destination escapes the download directory")
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging / name, dest)
    shutil.rmtree(staging, ignore_errors=True)
    return target_dir / main_file


def pick_repo_mmproj(main_file: str, repo_files: list[str]) -> str | None:
    """Pick the companion vision projector in ``main_file``'s folder, matching ``plan_hf_files``."""
    ggufs = [f for f in repo_files if f.lower().endswith(".gguf")]
    folder = str(Path(main_file).parent).replace("\\", "/")
    folder = "" if folder == "." else folder + "/"
    family = _family(Path(main_file).stem)
    projectors = [
        f
        for f in ggufs
        if is_mmproj_gguf(f)
        and f.startswith(folder)
        and "/" not in f[len(folder) :]
        and _family(Path(f).stem) in (family, None)
    ]
    if not projectors:
        return None

    def rank(name: str) -> tuple[int, str]:
        tokens = {t.lower() for t in _TOKEN_SPLIT_RE.split(Path(name).stem)}
        return (min((_MMPROJ_PRECISION_RANK.get(t, 3) for t in tokens), default=3), name)

    return sorted(projectors, key=rank)[0]


def plan_hf_files(spec: HFModelSpec, repo_files: list[str] | None) -> tuple[str, list[str]]:
    """Choose the GGUF to register and the companion files it needs.

    Returns ``(main_file, extras)``. ``extras`` holds the remaining shards of
    a split model and, for vision-language repos, the projector placed in the
    same folder as the model so discovery pairs it. Projector and shard files
    are never picked as the main model.
    """
    ggufs = [f for f in (repo_files or []) if f.lower().endswith(".gguf")]
    file = spec.file
    if file is None:
        candidates = [f for f in ggufs if not is_auxiliary_gguf(Path(f).name)]
        if spec.quant:
            ql = spec.quant.lower()
            matches = [f for f in candidates if ql in f.lower()]
            if not matches:
                raise FileNotFoundError(
                    f"No GGUF in {spec.repo} matched quant hint '{spec.quant}'. "
                    f"Available: {', '.join(sorted(candidates))}"
                )
            # Prefer uniform quants (no "_xl" / "ud-") if multiple matched.
            uniform = [f for f in matches if "_xl" not in f.lower() and "ud-" not in f.lower()]
            file = sorted(uniform or matches)[0]
        elif len(candidates) == 1:
            file = candidates[0]
        else:
            raise ValueError(
                f"Repo {spec.repo} has {len(candidates)} GGUF files; specify one with "
                f"`{spec.repo}:<filename>` or `{spec.repo}:Q4_K_M`."
            )
    if repo_files is None:
        return file, []
    extras: list[str] = []
    folder = str(Path(file).parent).replace("\\", "/")
    folder = "" if folder == "." else folder + "/"
    if split_info(file) is not None:
        for shard in gguf_shards(file):
            name = (folder + shard.name) if folder else shard.name
            if name not in ggufs:
                raise FileNotFoundError(f"Missing model shard in pinned repository: {name}")
            if name != file:
                extras.append(name)
    mmproj = pick_repo_mmproj(file, ggufs)
    if mmproj is not None:
        extras.append(mmproj)
    return file, extras
