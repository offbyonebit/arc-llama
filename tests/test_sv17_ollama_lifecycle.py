"""Tests for SV17: Ollama /api/version, /api/tags & /api/show metadata, and load/unload."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from arc_llama import __version__
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.failures import StartupFailureError
from arc_llama.server import create_app


class _LifecycleRouter:
    def __init__(self, cfg: Config, **_kw: Any) -> None:
        self.cfg = cfg
        self._servers: dict[str, Any] = {}
        self.loaded: list[str] = []
        self.stopped: list[tuple[str, bool]] = []
        self.busy: set[str] = set()
        self.inflight = 0
        self.last_activity = 0.0

    def all_models(self) -> list[ModelConfig]:
        return list(self.cfg.models)

    async def ensure_active(self, name: str, *, acquire: bool = False):
        m = self.cfg.find_model(name)
        if m is None:
            raise KeyError(name)
        self.loaded.append(m.name)
        return m, None

    async def stop_one(self, name: str, *, force: bool = False) -> bool:
        self.stopped.append((name, force))
        if name in self.busy and not force:
            raise StartupFailureError("model_busy", "Model is busy serving requests.", "Wait or force stop.", http_status=409)
        return True

    async def stop_all(self, *, force: bool = False) -> list[str]:
        return []

    def status(self) -> dict[str, Any]:
        return {"models": [], "gpus": []}

    async def shutdown(self) -> None:
        pass


def _make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str = "demo-Q4_K_M.gguf"):
    import arc_llama.server as server_mod

    gguf_path = tmp_path / model_name
    gguf_path.write_bytes(b"G" * 1234)
    cfg = Config(
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[
            ModelConfig(
                name="demo",
                path=str(gguf_path),
                port=18080,
                gpu_pci_slot="0000:03:00.0",
                aliases=["demo-alias"],
                recipe={"ctx": 4096},
            )
        ],
    )
    cfg.tune.auto = False
    holder: dict[str, _LifecycleRouter] = {}

    def make_router(c: Config, **_kw: Any) -> _LifecycleRouter:
        rt = _LifecycleRouter(c)
        holder["rt"] = rt
        return rt

    monkeypatch.setattr(server_mod, "Router", make_router)
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])
    return app, holder, gguf_path


def test_api_version_and_tags_show_real_size_and_metadata_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch, model_name="model.gguf")
    monkeypatch.setattr(
        server_mod,
        "read_gguf_meta",
        lambda _p: {
            "architecture": "qwen2",
            "context_length": 32768,
            "size_label": "7B",
            "quantization_level": "Q4_K_M",
        },
    )
    real_to_thread = asyncio.to_thread
    thread_funcs: list[str] = []

    async def tracking_to_thread(func, /, *args, **kwargs):
        thread_funcs.append(getattr(func, "__name__", ""))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(server_mod.asyncio, "to_thread", tracking_to_thread)

    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        ver = c.get("/api/version")
        assert ver.status_code == 200
        assert ver.json() == {"version": __version__}

        tags = c.get("/api/tags")
        assert tags.status_code == 200
        by_name = {m["name"]: m for m in tags.json()["models"]}
        assert by_name["demo"]["size"] == 1234
        assert by_name["demo"]["details"]["family"] == "qwen2"
        assert by_name["demo"]["details"]["parameter_size"] == "7B"
        assert by_name["demo"]["details"]["quantization_level"] == "Q4_K_M"
        assert by_name["demo-alias"]["size"] == 1234
        assert "_collect_ollama_tags_meta" in thread_funcs

        show = c.post("/api/show", json={"model": "demo"})
        assert show.status_code == 200
        assert show.json()["details"]["parameter_size"] == "7B"
        assert show.json()["details"]["quantization_level"] == "Q4_K_M"


def test_show_falls_back_to_filename_quantization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod

    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch, model_name="Qwen-7B-Q8_0.gguf")
    monkeypatch.setattr(server_mod, "read_gguf_meta", lambda _p: {"architecture": "qwen2"})
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        show = c.post("/api/show", json={"model": "demo"})
        assert show.status_code == 200
        assert show.json()["details"]["quantization_level"] == "Q8_0"


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/generate", {"model": "demo"}),
        ("/api/generate", {"model": "demo", "prompt": ""}),
        ("/api/generate", {"model": "demo", "prompt": "", "keep_alive": -1}),
        ("/api/chat", {"model": "demo"}),
        ("/api/chat", {"model": "demo", "messages": []}),
        ("/api/chat", {"model": "demo", "messages": [], "keep_alive": -1}),
    ],
)
def test_empty_prompt_or_messages_loads_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    body: dict[str, Any],
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.post(endpoint, json=body)
        assert resp.status_code == 200
        data = resp.json()
        assert data["done"] is True
        assert data["done_reason"] == "load"
        assert holder["rt"].loaded == ["demo"]


@pytest.mark.parametrize("keep_alive", [0, 0.0, "0", "0s", "0m"])
@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/api/generate", {"model": "demo", "prompt": ""}),
        ("/api/chat", {"model": "demo", "messages": []}),
    ],
)
def test_keep_alive_zero_unloads_unless_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keep_alive: Any,
    endpoint: str,
    body: dict[str, Any],
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.post(endpoint, json={**body, "keep_alive": keep_alive})
        assert resp.status_code == 200
        assert resp.json()["done"] is True
        assert resp.json()["done_reason"] == "unload"
        assert holder["rt"].stopped == [("demo", False)]

        holder["rt"].busy.add("demo")
        busy_resp = c.post(endpoint, json={**body, "keep_alive": keep_alive})
        assert busy_resp.status_code == 409
        assert "busy" in busy_resp.json()["error"].lower()


@pytest.mark.parametrize("keep_alive", ["-0", "-0s", "-0.0"])
def test_keep_alive_negative_zero_unloads_while_negative_one_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_alive: str
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        unload_resp = c.post("/api/generate", json={"model": "demo", "prompt": None, "keep_alive": keep_alive})
        assert unload_resp.status_code == 200
        assert unload_resp.json()["done_reason"] == "unload"
        assert holder["rt"].stopped == [("demo", False)]

        load_resp = c.post("/api/generate", json={"model": "demo", "prompt": None, "keep_alive": "-1s"})
        assert load_resp.status_code == 200
        assert load_resp.json()["done_reason"] == "load"
        assert holder["rt"].loaded == ["demo"]


def test_gguf_meta_parses_size_label_and_file_type_skips_guessed_and_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gguf

    import arc_llama.gguf_meta as gm

    def _write(name: str, file_type: int, size_label: str | None = "7B") -> Path:
        p = tmp_path / name
        writer = gguf.GGUFWriter(str(p), "qwen2")
        if size_label is not None:
            writer.add_string("general.size_label", size_label)
        writer.add_uint32("general.file_type", file_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return p

    q4_path = _write("m-q4.gguf", int(gguf.LlamaFileType.MOSTLY_Q4_K_M), "7B")
    q4_meta = gm._read_gguf_meta(q4_path)
    assert q4_meta["size_label"] == "7B"
    assert q4_meta["quantization_level"] == "Q4_K_M"

    f16_path = _write("m-f16.gguf", int(gguf.LlamaFileType.MOSTLY_F16), "3B")
    f16_meta = gm._read_gguf_meta(f16_path)
    assert f16_meta["size_label"] == "3B"
    assert f16_meta["quantization_level"] == "F16"

    f32_path = _write("m-f32.gguf", int(gguf.LlamaFileType.ALL_F32), "2B")
    f32_meta = gm._read_gguf_meta(f32_path)
    assert f32_meta["size_label"] == "2B"
    assert f32_meta["quantization_level"] == "F32"

    guessed_path = _write("m-guessed-Q8_0.gguf", int(gguf.LlamaFileType.GUESSED), "1B")
    guessed_meta = gm._read_gguf_meta(guessed_path)
    assert guessed_meta["size_label"] == "1B"
    assert "quantization_level" not in guessed_meta

    class _Field:
        def __init__(self, val: Any) -> None:
            self._val = val

        def contents(self) -> Any:
            return self._val

    class _FakeReader:
        def __init__(self, _path: Path) -> None:
            self.fields = {
                gguf.Keys.General.ARCHITECTURE: _Field("llama"),
                "general.file_type": _Field(True),
            }
            self.tensors: list[Any] = []

        def get_field(self, key: str) -> Any:
            return self.fields.get(key)

    monkeypatch.setattr(gm.gguf, "GGUFReader", _FakeReader)
    bool_path = tmp_path / "bool.gguf"
    bool_path.write_bytes(b"GGUF")
    bool_meta = gm._read_gguf_meta(bool_path)
    assert bool_meta["architecture"] == "llama"
    assert "quantization_level" not in bool_meta


def test_api_tags_skips_disk_io_for_upstream_and_handles_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod
    from arc_llama.config import UpstreamConfig
    from arc_llama.upstream import UpstreamModel

    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch, model_name="missing.gguf")
    app.state.cfg.upstreams = [UpstreamConfig(name="lan", url="http://127.0.0.1:19999")]
    upstream_model = UpstreamModel(
        id="remote-7b",
        upstream_name="lan",
        upstream_url="http://127.0.0.1:19999",
        metadata={"model_file_mb": 42},
    )

    class _FakeUpstreamMgr:
        async def models(self) -> list[UpstreamModel]:
            return [upstream_model]

        async def refresh(self) -> list[UpstreamModel]:
            return [upstream_model]

        def find_model(self, query: str) -> UpstreamModel | None:
            return upstream_model if query in ("remote-7b", "remote-7b@lan") else None

        async def close(self) -> None:
            pass

    called_paths: list[str] = []

    def _boom_bytes(p: str) -> int:
        called_paths.append(p)
        raise OSError("missing file")

    monkeypatch.setattr(server_mod, "gguf_total_bytes", _boom_bytes)
    monkeypatch.setattr(server_mod, "read_gguf_meta", lambda _p: {})

    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        app.state.upstream_mgr = _FakeUpstreamMgr()
        resp = c.get("/api/tags")
        assert resp.status_code == 200
        by_name = {m["name"]: m for m in resp.json()["models"]}
        assert by_name["demo"]["size"] == 0
        assert by_name["demo"]["details"] == {"format": "gguf"}
        assert by_name["remote-7b"]["size"] == 42 * 1024 * 1024
        assert by_name["remote-7b"]["details"] == {"family": "upstream:lan"}
        assert len(called_paths) == 1
        assert called_paths[0].endswith("missing.gguf")


def test_ollama_lifecycle_warms_cold_upstream_cache_before_fuzzy_local_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.server as server_mod
    from arc_llama.config import UpstreamConfig
    from arc_llama.upstream import UpstreamModel

    gguf_path = tmp_path / "qwen-32b.gguf"
    gguf_path.write_bytes(b"G" * 64)
    cfg = Config(
        paths=PathsConfig(state_dir=str(tmp_path / "state")),
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", 24576, "B60")],
        models=[
            ModelConfig(name="qwen-32b", path=str(gguf_path), port=18080, gpu_pci_slot="0000:03:00.0")
        ],
        upstreams=[UpstreamConfig(name="lan", url="http://127.0.0.1:19999")],
    )
    cfg.tune.auto = False
    holder: dict[str, _LifecycleRouter] = {}

    def make_router(c: Config, **_kw: Any) -> _LifecycleRouter:
        rt = _LifecycleRouter(c)
        holder["rt"] = rt
        return rt

    monkeypatch.setattr(server_mod, "Router", make_router)
    app = create_app(cfg, config_path=tmp_path / "config.toml", plugins=[])

    upstream_model = UpstreamModel(
        id="qwen",
        upstream_name="lan",
        upstream_url="http://127.0.0.1:19999",
    )
    clash_model = UpstreamModel(
        id="qwen-32b",
        upstream_name="lan",
        upstream_url="http://127.0.0.1:19999",
    )

    class _ColdUpstreamMgr:
        def __init__(self) -> None:
            self._warm = False
            self.models_calls = 0

        async def models(self) -> list[UpstreamModel]:
            self.models_calls += 1
            self._warm = True
            return [upstream_model, clash_model]

        async def refresh(self) -> list[UpstreamModel]:
            self._warm = True
            return [upstream_model, clash_model]

        def find_model(self, query: str) -> UpstreamModel | None:
            if not self._warm:
                return None
            if query in ("qwen", "qwen@lan"):
                return upstream_model
            if query == "qwen-32b@lan":
                return clash_model
            return None

        async def close(self) -> None:
            pass

    mgr = _ColdUpstreamMgr()

    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        app.state.upstream_mgr = mgr
        resp = c.post("/api/generate", json={"model": "qwen", "prompt": ""})
        assert resp.status_code == 400
        assert "upstream" in resp.json()["error"].lower()
        assert mgr.models_calls == 1
        assert holder["rt"].loaded == []
        assert holder["rt"].stopped == []

        clash_resp = c.post("/api/chat", json={"model": "qwen-32b@lan", "messages": [], "keep_alive": 0})
        assert clash_resp.status_code == 400
        assert "upstream" in clash_resp.json()["error"].lower()
        assert holder["rt"].loaded == []
        assert holder["rt"].stopped == []


@pytest.mark.parametrize(
    "model_val,expected_status",
    [
        ("", 400),
        ("   ", 400),
        (123, 400),
        (None, 400),
        ("no-such-model", 404),
    ],
)
def test_ollama_lifecycle_invalid_and_unknown_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_val: Any, expected_status: int
) -> None:
    app, _holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        resp = c.post("/api/generate", json={"model": model_val, "prompt": ""})
        assert resp.status_code == expected_status
        assert isinstance(resp.json()["error"], str)
        assert resp.json()["error"]


@pytest.mark.parametrize(
    "exc,expected_status",
    [
        (KeyError("demo"), 404),
        (StartupFailureError("oom", "Not enough VRAM.", "Pick a smaller quant.", http_status=507), 507),
        (RuntimeError("engine crashed"), 503),
    ],
)
def test_ollama_lifecycle_ensure_active_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception, expected_status: int
) -> None:
    app, holder, _gguf_path = _make_app(tmp_path, monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as c:
        async def _fail(_name: str, *, acquire: bool = False):
            raise exc

        holder["rt"].ensure_active = _fail  # type: ignore[method-assign]
        resp = c.post("/api/chat", json={"model": "demo", "messages": []})
        assert resp.status_code == expected_status
        assert isinstance(resp.json()["error"], str)
        assert resp.json()["error"]


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("gpt-oss-20b-MXFP4_MOE.gguf", "MXFP4_MOE"),
        ("Qwen-7B-Q4_K_M_IMATRIX.gguf", "Q4_K_M"),
        ("notes-Q2_2025.gguf", None),
        ("model-NVFP4.gguf", "NVFP4"),
        ("model-IQ4_XS.gguf", "IQ4_XS"),
    ],
)
def test_quant_name_regex_cases(filename: str, expected: str | None) -> None:
    import arc_llama.server as server_mod

    match = server_mod._QUANT_NAME_RE.search(Path(filename).stem)
    assert (match.group(1).upper() if match else None) == expected

