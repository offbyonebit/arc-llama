from __future__ import annotations

import asyncio
from dataclasses import asdict
from types import SimpleNamespace

from httpx import ASGITransport, AsyncClient

from arc_llama.discover import (
    FEATURED,
    PUBLISHERS,
    SHELVES,
    Featured,
    FeaturedCatalog,
    _dedupe_candidates,
    _extract_params,
    _infer_publisher,
    _is_chat_candidate,
    _normalize_base_name,
    discover_live_candidates,
    dynamic_entry,
    featured_entry,
    pick_option,
)
from arc_llama.model_library import (
    FIT_CTX,
    TIGHT_CTX,
    QuantOption,
    group_repo_files,
    memory_need_mb,
)

try:
    from tests.test_model_library import _app
except ModuleNotFoundError:
    from test_model_library import _app

GB = 1024**3


def opt(file: str, quant: str, size_mb: int, fit: str) -> QuantOption:
    return QuantOption(file=file, quant=quant, size_mb=size_mb, fit=fit)


def _meta(
    repo: str,
    *,
    trending: float = 0.0,
    likes: int = 0,
    downloads: int = 0,
    last_modified: str = "2026-12-01T00:00:00+00:00",
    gated: bool = False,
    private: bool = False,
    disabled: bool = False,
    tags: list[str] | None = None,
    base_models: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=repo,
        trending_score=trending,
        likes=likes,
        downloads=downloads,
        last_modified=last_modified,
        gated=gated,
        private=private,
        disabled=disabled,
        tags=tags or ["gguf", "text-generation"],
        base_models=base_models,
        card_data={"license": "apache-2.0"},
    )


def test_curated_list_is_consistent() -> None:
    ids = {item.id for item in FEATURED}
    assert len(ids) == len(FEATURED)
    assert all(item.author in PUBLISHERS for item in FEATURED)
    assert all(entry in ids for shelf in SHELVES for entry in shelf["entries"])
    assert all("/" in item.repo and item.description for item in FEATURED)


def test_pick_prefers_largest_fitting_four_bit_k_quant() -> None:
    options = [
        opt("m-Q3_K_M.gguf", "Q3_K_M", 4000, "fits"),
        opt("m-Q4_1.gguf", "Q4_1", 5600, "fits"),
        opt("m-Q4_K_M.gguf", "Q4_K_M", 5200, "fits"),
        opt("m-Q4_K_S.gguf", "Q4_K_S", 4900, "fits"),
        opt("m-Q8_0.gguf", "Q8_0", 9000, "fits"),
        opt("m-BF16.gguf", "BF16", 16000, "tight"),
    ]
    assert pick_option(options).file == "m-Q4_K_M.gguf"


def test_pick_falls_back_to_smaller_then_tight_then_smallest() -> None:
    assert pick_option([opt("a-Q3_K_M.gguf", "Q3_K_M", 9, "fits"), opt("a-Q4_K_M.gguf", "Q4_K_M", 12, "tight")]).file == "a-Q3_K_M.gguf"
    assert pick_option([opt("a-Q4_K_M.gguf", "Q4_K_M", 12, "tight"), opt("a-Q8_0.gguf", "Q8_0", 20, "too_big")]).file == "a-Q4_K_M.gguf"
    assert pick_option([opt("a-Q6_K.gguf", "Q6_K", 8, "fits"), opt("a-Q8_0.gguf", "Q8_0", 10, "fits")]).file == "a-Q6_K.gguf"
    assert pick_option([opt("a-Q8_0.gguf", "Q8_0", 30, "too_big"), opt("a-Q4_K_M.gguf", "Q4_K_M", 20, "too_big")]).file == "a-Q4_K_M.gguf"
    assert pick_option([opt("a-F16.gguf", "F16", 30, "fits")]) is None
    assert pick_option([opt("a-Q4_K_M.gguf", "Q4_K_M", 0, "unknown")]) is None


def test_options_carry_memory_need_for_their_badge() -> None:
    options, _ = group_repo_files([("m-Q4_K_M.gguf", 5 * GB), ("m-Q8_0.gguf", 21 * GB)], 24576)
    by_quant = {o.quant: o for o in options}
    assert by_quant["Q4_K_M"].need_mb == memory_need_mb(5120, FIT_CTX)
    assert by_quant["Q8_0"].fit == "tight"
    assert by_quant["Q8_0"].need_mb == memory_need_mb(21 * 1024, TIGHT_CTX)


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def model_info(self, repo: str, files_metadata: bool = False) -> SimpleNamespace:
        self.calls.append(repo)
        return SimpleNamespace(
            siblings=[SimpleNamespace(rfilename="m-Q4_K_M.gguf", size=5 * GB), SimpleNamespace(rfilename="mmproj-F16.gguf", size=GB)],
            downloads=42,
            likes=3,
            last_modified=None,
            card_data={"license": "apache-2.0"},
        )


def test_featured_entry_combines_curated_text_and_hub_figures() -> None:
    item = Featured("qwen-test", "unsloth/Qwen3-8B-GGUF", "Qwen3 8B", "Qwen", "8B", "Converted Qwen model.")
    entry = featured_entry(item, 24576, api=FakeApi())
    assert entry["author_name"] == PUBLISHERS["Qwen"]["name"]
    assert entry["converter"] == "Unsloth"
    assert entry["license"] == "apache-2.0" and entry["downloads"] == 42 and entry["vision"]
    assert entry["pick"]["file"] == "m-Q4_K_M.gguf" and entry["pick"]["need_mb"] > entry["pick"]["size_mb"]
    original = next(i for i in FEATURED if i.repo.split("/")[0] == i.author)
    assert featured_entry(original, 24576, api=FakeApi())["converter"] is None
    unknown = Featured("other", "someone/Other-GGUF", "Other", "someone", "7B", "Unknown maker.")
    assert featured_entry(unknown, 24576, api=FakeApi())["author_name"] == "someone"


def test_is_chat_candidate_filters_utility_and_scope() -> None:
    assert _is_chat_candidate(_meta("google/gemma-4-12B-it-GGUF"), scope="verified")
    assert _is_chat_candidate(_meta("unsloth/Qwen3-8B-GGUF"), scope="verified")
    assert not _is_chat_candidate(_meta("someone/cool-chat-GGUF"), scope="verified")
    assert _is_chat_candidate(_meta("someone/cool-chat-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("google/gemma-4-12B-it-GGUF", gated=True), scope="all")
    assert not _is_chat_candidate(_meta("google/gemma-4-12B-it-GGUF", private=True), scope="all")
    assert not _is_chat_candidate(_meta("google/gemma-embed-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("Qwen/Qwen3-Reranker-8B-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("nvidia/reward-model-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("google/sdxl-diffusion-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("google/tiny-ocr-GGUF"), scope="all")
    assert _is_chat_candidate(_meta("google/tiny-ocr-vl-GGUF", tags=["gguf", "vision"]), scope="all")
    assert not _is_chat_candidate(_meta("LiquidAI/LFM3-1.7B-DFlash2-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("unsloth/Llama-3-8B-Draft-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("org/model-eagle-GGUF"), scope="all")
    assert not _is_chat_candidate(_meta("org/model-medusa-GGUF"), scope="all")


def test_infer_publisher_and_unknown_fallback() -> None:
    assert _infer_publisher("google/gemma-4-12B-it-qat-q4_0-gguf") == ("google", None)
    assert _infer_publisher("unsloth/gemma-4-12B-GGUF") == ("google", "Unsloth")
    assert _infer_publisher("bartowski/Qwen3-8B-GGUF") == ("Qwen", "Bartowski")
    assert _infer_publisher("bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF") == ("deepseek-ai", "Bartowski")
    assert _infer_publisher("unsloth/my-qwen-finetune-GGUF", base_models=["community/base-model"]) == ("unsloth", None)
    assert _infer_publisher("ggml-org/mystery-model-GGUF", base_models=["mistralai/Ministral-8B"]) == ("mistralai", "ggml-org")
    assert _infer_publisher("someone/cool-model-GGUF") == ("someone", None)


def test_normalize_base_name_strips_quant_variants() -> None:
    assert _normalize_base_name("google/gemma-4-12B-it-qat-q4_0-gguf") == _normalize_base_name("unsloth/gemma-4-12B-it-GGUF")
    assert _normalize_base_name("unsloth/Qwen3-8B-UD-GGUF") == _normalize_base_name("Qwen/Qwen3-8B-GGUF")
    assert _normalize_base_name("bartowski/Qwen3-8B-q4-k-m-GGUF") == _normalize_base_name("Qwen/Qwen3-8B-GGUF")


def test_discover_live_candidates_and_dynamic_entry_with_fake_api() -> None:
    class FakeHubApi:
        def __init__(self) -> None:
            self.list_calls: list[dict] = []

        def list_models(self, **kwargs):
            self.list_calls.append(kwargs)
            pipeline = kwargs.get("pipeline_tag")
            if kwargs.get("sort") == "trending_score" and pipeline == "image-text-to-text":
                return [_meta("google/gemma-4-VL-12B-GGUF", trending=88.0, likes=50)]
            if kwargs.get("sort") == "trending_score":
                return [
                    _meta("unsloth/gemma-4-12B-it-GGUF", trending=99.0, likes=200),
                    _meta("google/gemma-4-12B-it-qat-q4_0-gguf", trending=40.0, likes=90),
                    _meta("community/cool-chat-7B-GGUF", trending=95.0, likes=120),
                ]
            if kwargs.get("sort") == "last_modified":
                return [_meta("Qwen/Qwen3-8B-GGUF", trending=60.0, likes=70, last_modified="2026-12-29T00:00:00+00:00")]
            return []

        def model_info(self, repo: str, files_metadata: bool = False):
            assert files_metadata
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="model-Q4_K_M.gguf", size=5 * GB)],
                downloads=1234,
                likes=55,
                last_modified=None,
                card_data={"license": "apache-2.0"},
                tags=["gguf", "text-generation"],
                base_models=None,
            )

    hub = FakeHubApi()
    trending, latest = discover_live_candidates(scope="verified", api=hub)
    trending_ids = [m.id for m in trending]
    assert "google/gemma-4-12B-it-qat-q4_0-gguf" in trending_ids
    assert "unsloth/gemma-4-12B-it-GGUF" not in trending_ids
    assert "google/gemma-4-VL-12B-GGUF" in trending_ids
    assert "community/cool-chat-7B-GGUF" not in trending_ids
    assert latest[0].id == "Qwen/Qwen3-8B-GGUF"

    entry = dynamic_entry(_meta("Qwen/Qwen3-8B-GGUF", trending=60.0), 24576, api=hub)
    assert entry is not None
    assert entry["author"] == "Qwen" and entry["author_name"] == "Qwen"
    assert entry["params"] == "8B" and entry["pick"]["file"] == "model-Q4_K_M.gguf"
    assert entry["downloads"] == 1234 and entry["likes"] == 55

    # Older huggingface-hub without expand=/gated=/trending_score falls back cleanly.
    class LegacyHubApi:
        def list_models(self, **kwargs):
            if "expand" in kwargs:
                raise TypeError("unexpected keyword argument 'expand'")
            if "gated" in kwargs:
                raise TypeError("unexpected keyword argument 'gated'")
            if kwargs.get("sort") == "trending_score":
                raise TypeError("unsupported sort")
            return [_meta("google/gemma-4-12B-it-GGUF", trending=10.0, likes=5)]

    legacy_trending, _ = discover_live_candidates(scope="verified", api=LegacyHubApi())
    assert [m.id for m in legacy_trending] == ["google/gemma-4-12B-it-GGUF"]


def test_dynamic_entry_attaches_in_repo_and_companion_drafts() -> None:
    class InRepoDraftApi:
        def model_info(self, repo: str, files_metadata: bool = False):
            return SimpleNamespace(
                siblings=[
                    SimpleNamespace(rfilename="MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", size=1505 * 1024 * 1024),
                    SimpleNamespace(rfilename="MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", size=229 * 1024 * 1024),
                    SimpleNamespace(rfilename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf", size=18 * GB),
                ],
                downloads=500,
                likes=20,
                last_modified=None,
                card_data={"license": "apache-2.0"},
                tags=["gguf"],
                base_models=None,
            )

    entry = dynamic_entry(_meta("unsloth/Qwen4-35B-A3B-GGUF", trending=90.0), 24576, api=InRepoDraftApi())
    assert entry is not None
    assert entry["pick"]["file"] == "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf"
    assert entry["draft"]["file"] == "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
    assert entry["draft"]["kind"] == "dflash" and entry["draft"]["size_mb"] == 229

    class CompanionDraftApi:
        def list_models(self, **kwargs):
            if kwargs.get("sort") == "trending_score" and kwargs.get("pipeline_tag") == "text-generation":
                return [
                    _meta("LiquidAI/LFM3-1.7B-GGUF", trending=80.0, likes=50),
                    _meta("LiquidAI/LFM3-1.7B-DFlash2-GGUF", trending=75.0, likes=40),
                ]
            return []

        def model_info(self, repo: str, files_metadata: bool = False):
            if repo == "LiquidAI/LFM3-1.7B-DFlash2-GGUF":
                return SimpleNamespace(
                    siblings=[SimpleNamespace(rfilename="LFM3-1.7B-DFlash2-Q4_K_M.gguf", size=196 * 1024 * 1024)],
                    downloads=100,
                    likes=10,
                    last_modified=None,
                    card_data=None,
                    tags=["gguf"],
                    base_models=None,
                )
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="LFM3-1.7B-Q4_K_M.gguf", size=1048 * 1024 * 1024)],
                downloads=1000,
                likes=50,
                last_modified=None,
                card_data={"license": "other"},
                tags=["gguf"],
                base_models=None,
            )

    hub = CompanionDraftApi()
    trending, _ = discover_live_candidates(scope="verified", api=hub)
    assert [m.id for m in trending] == ["LiquidAI/LFM3-1.7B-GGUF"]
    assert getattr(trending[0], "_companion_draft_repo", None) == "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
    main_entry = dynamic_entry(trending[0], 24576, api=hub)
    assert main_entry is not None
    assert main_entry["draft"] == {
        "file": "LFM3-1.7B-DFlash2-Q4_K_M.gguf",
        "quant": "Q4_K_M",
        "size_mb": 196,
        "kind": "dflash",
        "repo": "LiquidAI/LFM3-1.7B-DFlash2-GGUF",
    }

    # Owner namespace tokens must not trigger draft-repo detection or misclassify kind.
    from arc_llama.discover import _draft_repo_kind, _is_draft_repo

    assert not _is_draft_repo(_meta("eagle-ml/LFM3-1.7B-GGUF"))
    assert _is_draft_repo(_meta("eagle-ml/LFM3-1.7B-DFlash2-GGUF"))
    assert _draft_repo_kind("eagle-ml/LFM3-1.7B-DFlash2-GGUF") == "dflash"

    # Companion draft larger than the main model is rejected.
    class OversizedDraftApi:
        def model_info(self, repo: str, files_metadata: bool = False):
            if repo == "LiquidAI/LFM3-1.7B-DFlash2-GGUF":
                return SimpleNamespace(
                    siblings=[SimpleNamespace(rfilename="LFM3-1.7B-DFlash2-Q4_K_M.gguf", size=2 * GB)],
                    downloads=10,
                    likes=1,
                    last_modified=None,
                    card_data=None,
                    tags=["gguf"],
                    base_models=None,
                )
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="LFM3-1.7B-Q4_K_M.gguf", size=1 * GB)],
                downloads=100,
                likes=5,
                last_modified=None,
                card_data={"license": "other"},
                tags=["gguf"],
                base_models=None,
            )

    oversized_meta = _meta("LiquidAI/LFM3-1.7B-GGUF", trending=10.0)
    oversized_meta._companion_draft_repo = "LiquidAI/LFM3-1.7B-DFlash2-GGUF"
    oversized_entry = dynamic_entry(oversized_meta, 24576, api=OversizedDraftApi())
    assert oversized_entry is not None and oversized_entry["draft"] is None


def test_extract_params() -> None:
    assert _extract_params("unsloth/Qwen3-27B-GGUF") == "27B"
    assert _extract_params("Qwen/Qwen3-30B-A3B-GGUF") == "30B-A3B"
    assert _extract_params("LiquidAI/LFM2.5-2.6B-GGUF") == "2.6B"
    assert _extract_params("google/gemma-4-E4B-it-qat-q4_0-gguf") == "4B"
    assert _extract_params("someone/no-size-here-GGUF") == ""


def test_dedupe_candidates_prefers_official_over_converter() -> None:
    conv = _meta("unsloth/gemma-4-12B-it-GGUF", trending=100.0, likes=500)
    official = _meta("google/gemma-4-12B-it-qat-q4_0-gguf", trending=40.0, likes=100)
    picked = _dedupe_candidates([conv, official])
    assert [m.id for m in picked] == ["google/gemma-4-12B-it-qat-q4_0-gguf"]


def test_catalog_live_shelves_scope_refresh_and_dedup() -> None:
    live_calls: list[str] = []

    def fake_live(scope: str):
        live_calls.append(scope)
        trending = [
            _meta("google/gemma-4-12B-it-GGUF", trending=95.0, likes=120, last_modified="2026-12-20T00:00:00+00:00"),
            _meta("unsloth/gemma-4-12B-it-GGUF", trending=99.0, likes=300, last_modified="2026-12-21T00:00:00+00:00"),
            _meta("Qwen/Qwen3-14B-GGUF", trending=80.0, likes=90, last_modified="2026-12-25T00:00:00+00:00"),
            _meta("LiquidAI/LFM3-1.7B-GGUF", trending=70.0, likes=60, last_modified="2026-12-28T00:00:00+00:00"),
            _meta("mistralai/Huge-120B-GGUF", trending=110.0, likes=500, last_modified="2026-12-29T00:00:00+00:00"),
        ]
        if scope == "all":
            trending.append(_meta("community/Cool-7B-GGUF", trending=105.0, likes=250, last_modified="2026-12-27T00:00:00+00:00"))
        latest = [
            _meta("bartowski/Qwen3-8B-GGUF", trending=50.0, likes=40, last_modified="2026-12-29T00:00:00+00:00"),
            _meta("mistralai/Ministral-8B-GGUF", trending=45.0, likes=30, last_modified="2026-12-28T12:00:00+00:00"),
            _meta("google/gemma-3-4B-GGUF", trending=30.0, likes=20, last_modified="2026-12-22T00:00:00+00:00"),
            _meta("nvidia/Nemotron-9B-GGUF", trending=25.0, likes=15, last_modified="2026-12-24T00:00:00+00:00"),
            _meta("meta-llama/Llama-3.2-3B-GGUF", trending=20.0, likes=10, last_modified="2026-12-23T00:00:00+00:00"),
            _meta("deepseek-ai/DeepSeek-7B-GGUF", trending=18.0, likes=8, last_modified="2026-12-22T12:00:00+00:00"),
            _meta("LiquidAI/LFM2.5-2.6B-GGUF", trending=15.0, likes=7, last_modified="2026-12-10T00:00:00+00:00"),
            _meta("google/gemma-3-1B-GGUF", trending=12.0, likes=6, last_modified="2026-12-09T00:00:00+00:00"),
            _meta("Qwen/Qwen3-4B-GGUF", trending=11.0, likes=5, last_modified="2026-12-08T00:00:00+00:00"),
            _meta("LiquidAI/LFM2-1.2B-GGUF", trending=10.0, likes=4, last_modified="2026-12-07T00:00:00+00:00"),
            _meta("meta-llama/Llama-3.2-1B-GGUF", trending=9.0, likes=3, last_modified="2026-12-06T00:00:00+00:00"),
        ]
        return trending, latest

    def fake_dyn(meta, vram_mb, kv_type=None):
        if "Huge-120B" in meta.id:
            return None  # filtered as too_big
        author, converter = _infer_publisher(meta.id, meta.base_models)
        params = _extract_params(meta.id)
        size_mb = 2000 if ("1.7B" in params or "2.6B" in params or "1B" in params or "3B" in params or "4B" in params) else 7000
        return {
            "id": meta.id,
            "repo": meta.id,
            "name": meta.id.split("/", 1)[1],
            "author": author,
            "author_name": PUBLISHERS.get(author, {}).get("name", author),
            "converter": converter,
            "params": params,
            "description": "4-bit GGUF",
            "downloads": meta.downloads,
            "likes": meta.likes,
            "updated": meta.last_modified,
            "license": "apache-2.0",
            "vision": False,
            "pick": asdict(opt("m-Q4_K_M.gguf", "Q4_K_M", size_mb, "fits")),
            "_trending_score": meta.trending_score,
            "_param_billions": float(params[:-1]) if params.endswith("B") else None,
            "_verified_owner": meta.id.split("/", 1)[0] in set(PUBLISHERS) | {"unsloth", "bartowski", "ggml-org"},
        }

    async def run() -> None:
        catalog = FeaturedCatalog(live_fn=fake_live, dynamic_entry_fn=fake_dyn)
        first = await catalog.get(24576, "Arc Pro B60")
        assert first["live"] and not first["live_offline"] and not first["offline"]
        assert first["scope"] == "verified"
        shelf_titles = [s["title"] for s in first["shelves"]]
        assert shelf_titles[0] == "Trending for your GPU capacity"
        assert "Latest from verified makers" in shelf_titles
        assert "Small and fast" in shelf_titles
        ids = [e["id"] for e in first["entries"]]
        assert len(ids) == len(set(ids))
        assert "google/gemma-4-12B-it-GGUF" in ids
        assert "unsloth/gemma-4-12B-it-GGUF" not in ids
        assert "mistralai/Huge-120B-GGUF" not in ids
        assert all(not k.startswith("_") for e in first["entries"] for k in e)

        # Cached for same (vram, kv_type, scope)
        await catalog.get(24576, "Arc Pro B60")
        assert live_calls == ["verified"]

        # Refresh bypasses cache
        await catalog.get(24576, "Arc Pro B60", refresh=True)
        assert live_calls == ["verified", "verified"]

        # Different scope uses its own cache entry
        all_data = await catalog.get(24576, "Arc Pro B60", scope="all")
        assert all_data["scope"] == "all"
        assert "community/Cool-7B-GGUF" in [e["id"] for e in all_data["entries"]]
        assert live_calls == ["verified", "verified", "all"]

    asyncio.run(run())


def test_catalog_live_failure_falls_back_to_small_starters() -> None:
    def failing_live(scope: str):
        raise RuntimeError("hf down")

    def fake_entry(item, vram_mb, kv_type=None):
        return {"id": item.id, "author": item.author, "pick": None}

    async def run() -> None:
        catalog = FeaturedCatalog(entry_fn=fake_entry, live_fn=failing_live)
        data = await catalog.get(16384, "Arc")
        assert not data["live"] and data["live_offline"] and not data["offline"]
        assert [s["id"] for s in data["shelves"]] == ["small"]
        assert len(data["entries"]) == len(FEATURED)

    asyncio.run(run())


def test_catalog_caches_complete_results_and_retries_failures() -> None:
    calls: list[str] = []
    broken = {FEATURED[0].id}

    def entry_fn(item, vram_mb, kv_type=None):
        calls.append(item.id)
        if item.id in broken:
            raise RuntimeError("hub down")
        return {"id": item.id, "pick": None}

    async def run() -> None:
        catalog = FeaturedCatalog(entry_fn)
        first = await catalog.get(24576, "Arc")
        assert not first["offline"] and first["gpu_name"] == "Arc"
        assert next(e for e in first["entries"] if e["id"] == FEATURED[0].id)["error"] == "hub down"
        broken.clear()
        await catalog.get(24576, "Arc")
        assert len(calls) == 2 * len(FEATURED)  # partial failure was not cached
        cached = await catalog.get(24576, "Renamed")
        assert len(calls) == 2 * len(FEATURED) and cached["gpu_name"] == "Renamed"
        await catalog.get(8192, "Small")
        assert len(calls) == 3 * len(FEATURED)  # another card size is its own entry

    asyncio.run(run())


def test_catalog_reports_offline_when_every_fetch_fails() -> None:
    def entry_fn(item, vram_mb, kv_type=None):
        raise OSError("no network")

    data = asyncio.run(FeaturedCatalog(entry_fn).get(None, None))
    assert data["offline"] and all(e["error"] == "no network" for e in data["entries"])


async def test_featured_endpoint_requires_admin_and_passes_gpu_and_params(monkeypatch, tmp_path) -> None:
    _, app = _app(monkeypatch, tmp_path)
    seen = []

    class Catalog:
        async def get(self, vram_mb, gpu_name, kv_type, *, scope="verified", refresh=False):
            seen.append((vram_mb, gpu_name, kv_type, scope, refresh))
            return {"entries": [], "vram_mb": vram_mb, "gpu_name": gpu_name, "scope": scope}

    async with app.router.lifespan_context(app):
        app.state.featured = Catalog()
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            assert (await client.get("/admin/library/featured")).status_code == 401
            response = await client.get("/admin/library/featured", headers={"Authorization": "Bearer tok"})
            assert response.status_code == 200
            response2 = await client.get(
                "/admin/library/featured?scope=all&refresh=true",
                headers={"Authorization": "Bearer tok"},
            )
            assert response2.status_code == 200
            assert response2.json()["scope"] == "all"
    gpu = next(g for g in app.state.cfg.gpus if g.enabled)
    from arc_llama.recipes import new_model_kv_type

    kv = new_model_kv_type(gpu.arch, gpu.backend)
    assert seen == [
        (gpu.vram_mb, gpu.name, kv, "verified", False),
        (gpu.vram_mb, gpu.name, kv, "all", True),
    ]
