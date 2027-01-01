"""Tests for MD04 embedding and reranker model detection, launch flags, capabilities, and /api/embed."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import gguf
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from arc_llama.arch import Arch
from arc_llama.config import Config, GPUConfig, ModelConfig, ServerConfig
from arc_llama.gguf_meta import detect_model_role
from arc_llama.integration import integration_payload
from arc_llama.models import add_local_model, register_discovered
from arc_llama.recipes import LaunchRecipe
from arc_llama.server import create_app, model_capabilities


def _write_gguf(
    path: Path,
    arch: str = "llama",
    *,
    pooling_type: int | None = None,
    context_length: int = 8192,
) -> Path:
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_uint32(f"{arch}.context_length", context_length)
    writer.add_uint32(f"{arch}.block_count", 2)
    writer.add_uint32(f"{arch}.embedding_length", 128)
    writer.add_uint32(f"{arch}.attention.head_count", 4)
    writer.add_uint32(f"{arch}.attention.head_count_kv", 4)
    if pooling_type is not None:
        writer.add_uint32(f"{arch}.pooling_type", pooling_type)
    writer.add_tensor("token_embd.weight", np.zeros((16, 128), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _base_cfg() -> Config:
    return Config(
        server=ServerConfig(admin_token=None),
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch=Arch.BATTLEMAGE.value,
                vram_mb=24576,
                enabled=True,
                name="Intel Arc Pro B60",
            )
        ],
    )


@pytest.mark.parametrize("pooling", [1, 2, 3])
def test_detect_model_role_embedding_pooling_types(tmp_path: Path, pooling: int) -> None:
    path = _write_gguf(tmp_path / f"model-p{pooling}.gguf", "qwen2", pooling_type=pooling)
    assert detect_model_role(path) == "embedding"


def test_detect_model_role_reranker_arch_and_chat(tmp_path: Path) -> None:
    rerank_rank = _write_gguf(tmp_path / "m-rank.gguf", "bert", pooling_type=4)
    rerank_cls = _write_gguf(tmp_path / "bge-reranker-base.gguf", "xlmr", pooling_type=2)
    bert_emb = _write_gguf(tmp_path / "nomic-model.gguf", "nomic-bert")
    stem_emb = _write_gguf(tmp_path / "all-minilm-l6.gguf", "llama")
    chat = _write_gguf(tmp_path / "qwen-chat.gguf", "qwen2")

    assert detect_model_role(rerank_rank) == "reranking"
    assert detect_model_role(rerank_cls) == "reranking"
    assert detect_model_role(bert_emb) == "embedding"
    assert detect_model_role(stem_emb) == "embedding"
    assert detect_model_role(chat) == "chat"


def test_embedding_and_reranker_argv_flags_and_no_thinking_or_draft() -> None:
    emb_argv = LaunchRecipe(
        n_gpu_layers=99,
        ctx=4096,
        embedding=True,
        reasoning_budget=256,
        spec_type="draft-mtp",
        spec_draft_model="/tmp/d.gguf",
        spec_draft_ngl=99,
        spec_draft_n_max=3,
        spec_draft_p_min=0.5,
    ).to_argv()
    assert "--embeddings" in emb_argv
    assert "--reranking" not in emb_argv
    assert "--reasoning-budget" not in emb_argv
    assert not any(a.startswith("--spec-") for a in emb_argv)
    assert emb_argv[emb_argv.index("-ub") + 1] == "4096"
    assert emb_argv[emb_argv.index("-b") + 1] == "4096"

    rerank_argv = LaunchRecipe(
        n_gpu_layers=99,
        ctx=2048,
        reranking=True,
        reasoning_budget=256,
        spec_type="draft-mtp",
    ).to_argv()
    assert "--reranking" in rerank_argv
    assert "--embeddings" not in rerank_argv
    assert "--reasoning-budget" not in rerank_argv
    assert not any(a.startswith("--spec-") for a in rerank_argv)
    assert rerank_argv[rerank_argv.index("-ub") + 1] == "2048"
    assert rerank_argv[rerank_argv.index("-b") + 1] == "2048"


def test_add_and_discover_sync_batch_after_fit_and_skip_chat_options(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.models as models_mod

    emb_path = _write_gguf(tmp_path / "nomic-embed-text.gguf", "nomic-bert", pooling_type=1, context_length=8192)
    rerank_path = _write_gguf(tmp_path / "bge-reranker.gguf", "bert", pooling_type=4, context_length=4096)
    chat_path = _write_gguf(tmp_path / "qwen-chat.gguf", "qwen2", context_length=8192)

    def fake_fit(_cfg, mc, _gpu) -> None:
        mc.recipe["ctx"] = 2048

    monkeypatch.setattr(models_mod, "_fit_new_recipe", fake_fit)

    cfg = _base_cfg()
    emb = add_local_model(cfg, name="nomic", path=str(emb_path), gpu_pci_slot="0000:03:00.0")
    assert emb.recipe["embedding"] is True
    assert "reranking" not in emb.recipe
    assert "reasoning_budget" not in emb.recipe
    assert "spec_type" not in emb.recipe
    assert emb.recipe["ctx"] == 2048
    assert emb.recipe["ubatch_size"] == 2048
    assert emb.recipe["batch_size"] == 2048
    assert model_capabilities(emb) == ["embedding"]

    cfg2 = _base_cfg()
    added = register_discovered(cfg2, [rerank_path, emb_path, chat_path])
    by_path = {Path(m.path): m for m in added}
    r_m = by_path[rerank_path.resolve()]
    e_m = by_path[emb_path.resolve()]
    c_m = by_path[chat_path.resolve()]

    assert r_m.recipe["reranking"] is True
    assert "reasoning_budget" not in r_m.recipe
    assert r_m.recipe["ubatch_size"] == r_m.recipe["batch_size"] == r_m.recipe["ctx"] == 2048
    assert model_capabilities(r_m) == ["rerank"]

    assert e_m.recipe["embedding"] is True
    assert "reasoning_budget" not in e_m.recipe
    assert e_m.recipe["ubatch_size"] == e_m.recipe["batch_size"] == e_m.recipe["ctx"] == 2048

    assert "embedding" not in c_m.recipe and "reranking" not in c_m.recipe
    assert c_m.recipe.get("reasoning_budget") == 256
    assert model_capabilities(c_m) == ["chat", "completion"]


def test_integration_skips_embedding_and_reranking_models() -> None:
    cfg = _base_cfg()
    cfg.models = [
        ModelConfig("emb", "/m/e.gguf", 18080, "0000:03:00.0", recipe={"embedding": True, "ctx": 2048}),
        ModelConfig("rr", "/m/r.gguf", 18081, "0000:03:00.0", recipe={"reranking": True, "ctx": 2048}),
        ModelConfig("chat", "/m/c.gguf", 18082, "0000:03:00.0", recipe={"ctx": 8192}),
    ]
    info = integration_payload(cfg)
    assert info["model_id"] == "chat"


def test_capability_rejections_and_ollama_api_embed(monkeypatch) -> None:
    import arc_llama.server as server_mod

    class _FakeServer:
        plan = type("_P", (), {"backend_url": "http://127.0.0.1:18080", "auth_token": None})()
        backend_url = "http://127.0.0.1:18080"
        auth_token = None
        is_running = True
        ready = True
        first_load_after_runtime_change = False

        def mark_suspect(self, _reason: str) -> None:
            pass

        def clear_suspect(self) -> None:
            pass

    class _FakeRouter:
        def __init__(self, cfg, **_kw) -> None:
            self.cfg = cfg
            self._servers = {"emb": _FakeServer()}
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None

        def all_models(self):
            return list(self.cfg.models)

        def running_models(self):
            return ["emb"]

        async def ensure_active(self, name: str, *, acquire: bool = False):
            if acquire:
                self.model_inflight[name] = self.model_inflight.get(name, 0) + 1
            return self.cfg.models[0], self._servers["emb"]

        def release_model(self, name: str) -> None:
            self.model_inflight[name] = max(0, self.model_inflight.get(name, 0) - 1)

        def begin_request(self, _name: str) -> None:
            pass

        def end_request(self, _name: str) -> None:
            pass

        async def shutdown(self) -> None:
            pass

        async def stop_all(self) -> None:
            pass

    class _FakeUpstream:
        def __init__(self, *_a, **_kw) -> None:
            pass

        async def models(self):
            return []

        def find_model(self, _name: str):
            return None

        async def close(self) -> None:
            pass

    captured: list[dict] = []

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url: str, **kwargs):
            import json as _json

            raw = kwargs.get("content")
            payload = kwargs.get("json") or (_json.loads(raw) if raw else {})
            captured.append({"url": url, "json": payload})
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"index": 1, "embedding": [0.3, 0.4]},
                        {"index": 0, "embedding": [0.1, 0.2]},
                    ],
                    "usage": {"prompt_tokens": 7},
                },
            )

    cfg = _base_cfg()
    cfg.models = [
        ModelConfig("emb", "/m/e.gguf", 18080, "0000:03:00.0", recipe={"embedding": True, "ctx": 2048}),
        ModelConfig("rr", "/m/r.gguf", 18081, "0000:03:00.0", recipe={"reranking": True, "ctx": 2048}),
        ModelConfig("chat", "/m/c.gguf", 18082, "0000:03:00.0", recipe={"ctx": 8192}),
    ]
    monkeypatch.setattr(server_mod, "Router", _FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _FakeUpstream)
    app = create_app(cfg, plugins=[])

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _FakeClient()):
        with TestClient(app) as client:
            # Chat model refuses /v1/embeddings and /api/embed.
            r_chat_emb = client.post("/v1/embeddings", json={"model": "chat", "input": "hi"})
            assert r_chat_emb.status_code == 400
            r_api_chat = client.post("/api/embed", json={"model": "chat", "input": "hi"})
            assert r_api_chat.status_code == 400
            assert "error" in r_api_chat.json()

            # Embedding and reranker refuse chat/completions.
            for non_chat in ("emb", "rr"):
                r_c = client.post(
                    "/v1/chat/completions",
                    json={"model": non_chat, "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r_c.status_code == 400
                r_comp = client.post("/v1/completions", json={"model": non_chat, "prompt": "hi"})
                assert r_comp.status_code == 400
            assert "a reranker" in r_comp.json()["detail"]

            # Bad /api/embed input.
            assert client.post("/api/embed", json={"model": "emb", "input": 123}).status_code == 400
            assert client.post("/api/embed", json={"model": "", "input": "hi"}).status_code == 400
            assert client.post("/api/embed", json={"model": "emb", "input": ["ok", 1]}).status_code == 400

            # Empty list short-circuits cleanly.
            r_empty = client.post("/api/embed", json={"model": "emb", "input": []})
            assert r_empty.status_code == 200
            assert r_empty.json() == {"model": "emb", "embeddings": []}

            # List input sorts out-of-order index values and includes prompt_eval_count.
            r_ok = client.post(
                "/api/embed",
                json={"model": "emb", "input": ["first", "second"], "dimensions": 2},
            )
            assert r_ok.status_code == 200
            assert r_ok.json() == {
                "model": "emb",
                "embeddings": [[0.1, 0.2], [0.3, 0.4]],
                "prompt_eval_count": 7,
            }
            assert captured[-1]["json"] == {
                "model": "emb",
                "input": ["first", "second"],
                "dimensions": 2,
            }

            # Single string input works.
            r_str = client.post("/api/embed", json={"model": "emb", "input": "single"})
            assert r_str.status_code == 200
            assert r_str.json()["model"] == "emb"

            # Invalid dimensions rejected even when input is empty.
            assert client.post("/api/embed", json={"model": "emb", "input": [], "dimensions": -1}).status_code == 400


def test_api_embed_empty_input_warms_upstream_and_empty_error_fallback(monkeypatch) -> None:
    import arc_llama.server as server_mod

    class _FakeServer:
        plan = type("_P", (), {"backend_url": "http://127.0.0.1:18080", "auth_token": None})()
        is_running = True
        ready = True
        first_load_after_runtime_change = False

    class _FakeRouter:
        def __init__(self, cfg, **_kw) -> None:
            self.cfg = cfg
            self._servers = {"emb": _FakeServer()}
            self.inflight = 0
            self.model_inflight: dict[str, int] = {}
            self.last_activity = 0.0
            self.resources = None

        def all_models(self):
            return list(self.cfg.models)

        def running_models(self):
            return ["emb"]

        async def ensure_active(self, name: str, *, acquire: bool = False):
            return self.cfg.models[0], self._servers["emb"]

        def release_model(self, _name: str) -> None:
            pass

        async def shutdown(self) -> None:
            pass

    class _ColdUpstream:
        def __init__(self, *_a, **_kw) -> None:
            self._warmed = False

        async def models(self):
            self._warmed = True
            return []

        async def refresh(self):
            self._warmed = True

        def find_model(self, name: str):
            return object() if self._warmed and name == "chat" else None

        async def close(self) -> None:
            pass

    class _EmptyErrClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, *_a, **_kw):
            return httpx.Response(502, json={"error": ""})

    cfg = _base_cfg()
    cfg.models = [
        ModelConfig("emb", "/m/e.gguf", 18080, "0000:03:00.0", recipe={"embedding": True, "ctx": 2048}),
        ModelConfig("chat-local", "/m/c.gguf", 18081, "0000:03:00.0", recipe={"ctx": 8192}),
    ]
    monkeypatch.setattr(server_mod, "Router", _FakeRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", _ColdUpstream)
    app = create_app(cfg, plugins=[])

    with patch("arc_llama.http_client.async_http_client", lambda **_kw: _EmptyErrClient()):
        with TestClient(app) as client:
            # 'chat' is a substring of local 'chat-local', but upstream owns exact 'chat' after warming.
            r_up = client.post("/api/embed", json={"model": "chat", "input": []})
            assert r_up.status_code == 200
            assert r_up.json() == {"model": "chat", "embeddings": []}

            # Empty error string falls back to non-empty body/status message.
            r_err = client.post("/api/embed", json={"model": "emb", "input": "boom"})
            assert r_err.status_code == 502
            assert r_err.json()["error"].strip() != ""


def test_add_and_edit_enforce_role_exclusivity_and_clear_chat_fields(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.server as server_mod
    try:
        from tests.test_server import FakeRouterWithRebuild, FakeUpstreamManager
    except ModuleNotFoundError:
        from test_server import FakeRouterWithRebuild, FakeUpstreamManager

    gguf_path = _write_gguf(tmp_path / "plain.gguf", "qwen2")
    cfg_add = _base_cfg()
    with pytest.raises(ValueError, match="both an embedding model and a reranker"):
        add_local_model(
            cfg_add,
            name="dual",
            path=str(gguf_path),
            gpu_pci_slot="0000:03:00.0",
            recipe_overrides={"embedding": True, "reranking": True},
        )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    cfg = _base_cfg()
    cfg.models = [
        ModelConfig(
            "m1",
            str(gguf_path),
            18080,
            "0000:03:00.0",
            recipe={"ctx": 4096, "ubatch_size": 512, "batch_size": 1024, "reasoning_budget": 256, "spec_type": "draft-mtp"},
        )
    ]
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    with TestClient(app) as client:
        assert client.post("/admin/models/m1/edit", json={"embedding": True, "reranking": True}).status_code == 400
        ok_emb = client.post("/admin/models/m1/edit", json={"embedding": True})
        assert ok_emb.status_code == 200
        r = ok_emb.json()["recipe"]
        assert r["embedding"] is True
        assert "reranking" not in r
        assert "reasoning_budget" not in r
        assert "spec_type" not in r
        assert r["ubatch_size"] == 4096
        assert r["batch_size"] == 4096

        ok_rr = client.post("/admin/models/m1/edit", json={"reranking": True})
        assert ok_rr.status_code == 200
        r2 = ok_rr.json()["recipe"]
        assert r2["reranking"] is True
        assert "embedding" not in r2

