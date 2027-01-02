"""BL11: B-Line vision capabilities, preset switching, and image input normalization."""

from __future__ import annotations

import base64
import builtins
import io
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from arc_llama import bline_runtime as bline
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, load_config
from arc_llama.launcher import LaunchPlan, LlamaServer, build_plan
from arc_llama.runtime_correctness import fetch_bline_model_info, parse_bline_model_info
from arc_llama.server import create_app, model_capabilities

SLOT = "0000:03:00.0"
NEWEST = bline.BLINE_RELEASES[0]
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")
HEADERS = {"Authorization": "Bearer secret"}


def _make_cfg(tmp_path: Path, *, folder_name: str = "custom-host-dir", preset: str = "qwen4-35b-a3b-24gb") -> Config:
    model_dir = tmp_path / folder_name
    drafter_dir = tmp_path / "drafter"
    model_dir.mkdir(parents=True, exist_ok=True)
    drafter_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config(gpus=[GPUConfig(pci_slot=SLOT, name="B60", vram_mb=24382, sycl_index=0, arch="battlemage")])
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "secret"
    cfg.bline.image = NEWEST.image
    cfg.models = [
        ModelConfig(
            name="qwen4",
            path=str(model_dir),
            drafter_path=str(drafter_dir),
            port=18990,
            gpu_pci_slot=SLOT,
            engine="bline",
            bline_preset=preset,
        ),
    ]
    return cfg


def _env(argv: list[str]) -> dict[str, str | None]:
    pairs = [argv[i + 1].partition("=") for i, arg in enumerate(argv) if arg == "-e"]
    return {name: value if eq else None for name, eq, value in pairs}


def _png_bytes(*, transparent: bool = False, text_meta: tuple[str, str] | None = None, size: tuple[int, int] = (4, 4)) -> bytes:
    mode = "RGBA" if transparent else "RGB"
    color = (255, 0, 0, 120) if transparent else (10, 120, 200)
    img = Image.new(mode, size, color)
    pnginfo = None
    if text_meta is not None:
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text(text_meta[0], text_meta[1])
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _jpeg_with_exif_orientation(orientation: int = 6, size: tuple[int, int] = (10, 4)) -> bytes:
    img = Image.new("RGB", size, (40, 180, 90))
    exif = Image.Exif()
    exif[274] = orientation  # Rotate 90 CW (6) swaps 10x4 -> 4x10
    exif[305] = "secret-camera-software"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _data_uri(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


@pytest.fixture
def patched_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0)


@LINUX
def test_vision_preset_launch_plan_mounts_expected_folder_and_keeps_links_video_off(
    tmp_path: Path, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path, folder_name="my-renamed-qwen4", preset="qwen4-35b-a3b-24gb-vision")
    model = cfg.models[0]
    model.env = {"XEN_VISION": "0", "XEN_MEDIA_URLS": "1", "XEN_VISION_FFMPEG": "/usr/bin/ffmpeg"}
    plan = build_plan(cfg, model, cfg.gpus[0])
    env = _env(plan.argv)
    assert env["XEN_MODEL_ENV"] == "qwen4-35b-a3b-24gb-vision"
    assert env["XEN_VISION"] == "1"
    assert env["XEN_MEDIA_URLS"] == "0"
    assert env["XEN_VISION_FFMPEG"] == ""
    assert f"{model.path}:/models/models/qwen4-35b-a3b-w4:ro" in plan.argv

    # Non-vision Qwen4 preset and Muse Glimmer always force XEN_VISION=0.
    model.bline_preset = "qwen4-35b-a3b-24gb"
    model.env = {"XEN_VISION": "1", "XEN_MEDIA_URLS": "1", "XEN_VISION_FFMPEG": "/usr/bin/ffmpeg"}
    env_off = _env(build_plan(cfg, model, cfg.gpus[0]).argv)
    assert env_off["XEN_MODEL_ENV"] == "qwen4-35b-a3b-24gb"
    assert (env_off["XEN_VISION"], env_off["XEN_MEDIA_URLS"], env_off["XEN_VISION_FFMPEG"]) == ("0", "0", "")

    model.bline_preset = "muse-glimmer-1.5-30b-24gb"
    env_glimmer = _env(build_plan(cfg, model, cfg.gpus[0]).argv)
    assert (env_glimmer["XEN_VISION"], env_glimmer["XEN_MEDIA_URLS"], env_glimmer["XEN_VISION_FFMPEG"]) == ("0", "0", "")


def test_vision_preset_helpers_model_files_check_files_and_memory_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path, preset="qwen4-35b-a3b-24gb-vision")
    model = cfg.models[0]
    assert bline.is_vision_preset("qwen4-35b-a3b-24gb-vision") is True
    assert bline.is_vision_preset("qwen4-35b-a3b-24gb") is False
    assert bline.allowed_bline_presets(model) == ("qwen4-35b-a3b-24gb", "qwen4-35b-a3b-24gb-vision")

    info = bline.bline_vision_preset_info(model)
    assert info is not None and info["enabled"] is True and "0.9 GB" in info["note"] and "550" in info["note"]

    model.bline_preset = "qwen4-35b-a3b-24gb"
    disabled_msg = bline.bline_vision_disabled_message(model)
    assert "qwen4-35b-a3b-24gb-vision" in disabled_msg
    assert "0.9 GB" in disabled_msg
    assert "mmproj" not in disabled_msg.lower()

    model.bline_preset = "qwen4-35b-a3b-24gb-vision"
    files = bline.model_files(model)
    assert len(files) == 66

    # check_files resolves vision preset cleanly against fake file list.
    (Path(model.path) / "config.json").write_bytes(b"{}")
    fake_files = {
        "model": bline.BLineFiles("maker/repo", "a" * 40, (
            bline.RuntimeAsset("config.json", "https://example.invalid/config.json", 2, "a" * 40,
                               "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
        )),
        "drafter": bline.BLineFiles("maker/drafter", "b" * 40, ()),
    }
    monkeypatch.setattr(bline, "_load_file_list", lambda _name: fake_files)
    bline.check_files(model, tmp_path / "state" / bline.CHECKED_FILES)
    bline.check_bline_memory_fit(model, cfg.gpus[0])


async def test_parse_and_fetch_bline_model_info_strict_multi_model(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = parse_bline_model_info(
        {
            "data": [
                {"id": "other", "build": "b1", "input_modalities": ["text", "image"]},
                {"id": "qwen4", "build": "b2", "input_modalities": ["Text", "text"]},
            ]
        },
        model_name="qwen4",
    )
    assert parsed == {"build": "b2", "input_modalities": ["text"]}

    # Multiple models with no exact match must not borrow another entry's input_modalities.
    unmatched = parse_bline_model_info(
        {
            "data": [
                {"id": "a", "input_modalities": ["text", "image"]},
                {"id": "b", "input_modalities": ["text"]},
            ]
        },
        model_name="missing",
    )
    assert unmatched["input_modalities"] is None

    # Single entry fallback works even if id differs; meta.input_modalities also accepted.
    single = parse_bline_model_info(
        {"data": [{"id": "served-alias", "meta": {"build": "v1.5.14", "input_modalities": ["text", "image"]}}]},
        model_name="qwen4",
    )
    assert single == {"build": "v1.5.14", "input_modalities": ["text", "image"]}

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "arc_llama.runtime_correctness.httpx.AsyncClient",
        lambda **kwargs: real_async_client(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200, json={"data": [{"id": "qwen4", "build": "v1.5.15", "input_modalities": ["text", "image"]}]}
                )
            ),
            **kwargs,
        ),
    )
    info = await fetch_bline_model_info("http://127.0.0.1:18990", "tok", model_name="qwen4")
    assert info == {"build": "v1.5.15", "input_modalities": ["text", "image"]}


def test_bline_capabilities_cache_persistence_invalidation_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    model = cfg.models[0]
    state = Path(cfg.paths.state_dir)
    cache = bline.BLineCapabilitiesCache(state)
    cache.record(cfg, model, ["text", "image"], engine_build="v1.5.12")
    assert (state / bline.BLINE_CAPABILITIES_FILE).is_file()

    # Reload from disk simulates restart.
    reloaded = bline.BLineCapabilitiesCache(state)
    assert reloaded.get(cfg, model, engine_build="v1.5.12") == ["text", "image"]
    assert reloaded.get(cfg, model, engine_build=None) == ["text", "image"]
    # Build change invalidates lookup.
    assert reloaded.get(cfg, model, engine_build="v1.5.13") is None
    # Preset change invalidates lookup.
    model.bline_preset = "qwen4-35b-a3b-24gb-vision"
    assert reloaded.get(cfg, model, engine_build="v1.5.12") is None
    model.bline_preset = "qwen4-35b-a3b-24gb"
    # Image digest change invalidates lookup.
    old_image = cfg.bline.image
    cfg.bline.image = "ghcr.io/nxtlvlyt/b-line@sha256:" + "0" * 64
    assert reloaded.get(cfg, model, engine_build="v1.5.12") is None
    cfg.bline.image = old_image

    # Explicit invalidation removes persisted entry.
    reloaded.invalidate(model.name)
    assert bline.BLineCapabilitiesCache(state).get(cfg, model) is None

    # remove_bline removes bline-capabilities.json once no B-Line models remain.
    cache.record(cfg, model, ["text"], engine_build="v1.5.12")
    cfg.models = []
    monkeypatch.setattr(bline, "remove_image", lambda _img: True)
    kept = bline.remove_bline(cfg)
    assert kept == []
    assert not (state / bline.BLINE_CAPABILITIES_FILE).exists()


def test_bline_tags_never_include_embedding_and_reflect_probed_vision(
    tmp_path: Path, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path)
    model = cfg.models[0]
    model.recipe = {"embedding": True}
    assert model_capabilities(model) == ["chat", "completion"]
    assert model_capabilities(model, runtime_caps={"vision": True}) == ["chat", "completion", "vision"]

    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        # Initially unprobed.
        v1 = {m["id"]: m["metadata"] for m in client.get("/v1/models").json()["data"]}
        assert "embedding" not in v1["qwen4"]["capabilities"]
        assert "vision" not in v1["qwen4"]["capabilities"]
        assert v1["qwen4"]["vision_supported"] is None
        assert v1["qwen4"]["bline_preset"] == "qwen4-35b-a3b-24gb"

        # Persist text+image probe and check all endpoints agree.
        app.state.router.bline_caps.record(cfg, model, ["text", "image"], engine_build="v1.5.12")
        v1 = {m["id"]: m["metadata"] for m in client.get("/v1/models").json()["data"]}
        assert v1["qwen4"]["capabilities"] == ["chat", "completion", "vision"]
        assert v1["qwen4"]["vision_supported"] is True

        status = {m["name"]: m for m in client.get("/admin/status", headers=HEADERS).json()["models"]}
        assert status["qwen4"]["capabilities"] == ["chat", "completion", "vision"]
        assert status["qwen4"]["vision_supported"] is True

        show = client.post("/api/show", json={"model": "qwen4"})
        assert show.status_code == 200
        assert show.json()["details"]["format"] == "bline"
        assert "vision" in show.json()["capabilities"]
        assert "embedding" not in show.json()["capabilities"]

        agent_info = client.get("/v1/agent/info", headers=HEADERS).json()
        assert "qwen4" in agent_info["vision_models"]


def test_bline_unprobed_image_passthrough_and_cached_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.save(tmp_path / "config.toml")
    monkeypatch.setattr("arc_llama.launcher.stop_container", lambda *_a: True)
    seen_payloads: list[dict] = []

    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen4", "build": "v1.5.12", "input_modalities": ["text"]}]})
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(400, json={"error": {"message": "Vision is disabled on this server."}})

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        "arc_llama.server.httpx.AsyncClient",
        lambda *a, **k: real_async_client(transport=httpx.MockTransport(backend)),
    )
    monkeypatch.setattr(
        "arc_llama.runtime_correctness.httpx.AsyncClient",
        lambda **k: real_async_client(transport=httpx.MockTransport(backend), **k),
    )

    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        rt = app.state.router
        srv = LlamaServer(
            LaunchPlan(
                argv=["docker", "run", "bline"],
                env={},
                backend_url="http://127.0.0.1:18990",
                health_url="http://127.0.0.1:18990/health",
                gpu_pci_slot=SLOT,
                accept_empty_health=True,
                auth_token="bline-key",
            ),
            name="qwen4",
        )
        srv.process = SimpleNamespace(pid=42, poll=lambda: None)  # type: ignore[assignment]
        srv.ready = True
        rt._servers["qwen4"] = srv

        async def _ready(*_a: object, **_k: object):
            return cfg.models[0], srv

        monkeypatch.setattr(rt, "ensure_active", _ready)

        raw_png = _png_bytes(transparent=False, text_meta=("Comment", "strip-me"))
        payload = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": _data_uri("image/png", raw_png), "detail": "low"}},
            ]}],
        }
        # First call on unprobed B-Line passes through (re-encoded) and returns B-Line's own 400.
        r1 = client.post("/v1/chat/completions", headers=HEADERS, json=payload)
        assert r1.status_code == 400
        assert "Vision is disabled" in r1.text
        assert len(seen_payloads) == 1
        out_part = seen_payloads[0]["messages"][0]["content"][1]
        assert out_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert out_part["image_url"]["detail"] == "low"

        # Probe records ["text"]; subsequent request fails pre-load with B-Line preset message (no mmproj).
        import asyncio

        asyncio.run(srv.probe_engine_build())
        rt.bline_caps.record(cfg, cfg.models[0], srv.bline_modalities or [], engine_build=srv.engine_build)
        r2 = client.post("/v1/chat/completions", headers=HEADERS, json=payload)
        assert r2.status_code == 400
        assert "qwen4-35b-a3b-24gb-vision" in r2.json()["detail"]
        assert "mmproj" not in r2.json()["detail"].lower()
        assert len(seen_payloads) == 1

        # Clean up fake handle before TestClient shutdown.
        srv.process = SimpleNamespace(pid=42, poll=lambda: 0)  # type: ignore[assignment]
        srv._finish_stop()


def test_edit_bline_preset_validation_rollback_invalidation_and_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.models.append(
        ModelConfig(
            name="llama",
            path=str(tmp_path / "m.gguf"),
            port=18991,
            gpu_pci_slot=SLOT,
            engine="llama_cpp",
        )
    )
    (tmp_path / "m.gguf").write_bytes(b"GGUF" + bytes(32))
    cfg.save(tmp_path / "config.toml")

    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        rt = app.state.router
        rt.bline_caps.record(cfg, cfg.models[0], ["text"], engine_build="v1.5.12")
        if "qwen4" not in rt._servers:
            rt._servers["qwen4"] = LlamaServer(
                LaunchPlan(
                    argv=["docker", "run", "bline"],
                    env={},
                    backend_url="http://127.0.0.1:18990",
                    health_url="http://127.0.0.1:18990/health",
                    gpu_pci_slot=SLOT,
                ),
                name="qwen4",
            )
        rt._servers["qwen4"].bline_modalities = ["text"]

        # Reject on non-B-Line model.
        r_llama = client.post("/admin/models/llama/edit", headers=HEADERS, json={"bline_preset": "qwen4-35b-a3b-24gb-vision"})
        assert r_llama.status_code == 400 and "B-Line" in r_llama.json()["detail"]

        # Reject unknown or wrong-model preset.
        r_bad = client.post("/admin/models/qwen4/edit", headers=HEADERS, json={"bline_preset": "muse-glimmer-1.5-30b-24gb"})
        assert r_bad.status_code == 400 and "qwen4-35b-a3b-24gb-vision" in r_bad.json()["detail"]

        # Rollback on save OSError preserves preset and cache.
        orig_save = Config.save

        def boom(self: Config, path: Path | None = None) -> Path:
            raise OSError("disk full")

        monkeypatch.setattr(Config, "save", boom)
        r_err = client.post("/admin/models/qwen4/edit", headers=HEADERS, json={"bline_preset": "qwen4-35b-a3b-24gb-vision"})
        assert r_err.status_code == 500
        assert cfg.models[0].bline_preset == "qwen4-35b-a3b-24gb"
        assert rt.bline_caps.get(cfg, cfg.models[0]) == ["text"]
        monkeypatch.setattr(Config, "save", orig_save)

        # Successful edit persists preset, invalidates cache, and rebuilds server plan.
        rebuilt_calls: list[str] = []

        async def _fake_rebuild(name: str) -> tuple[bool, bool]:
            rebuilt_calls.append(name)
            return True, False

        monkeypatch.setattr(rt, "rebuild_model", _fake_rebuild)
        r_ok = client.post("/admin/models/qwen4/edit", headers=HEADERS, json={"bline_preset": "qwen4-35b-a3b-24gb-vision"})
        assert r_ok.status_code == 200
        assert r_ok.json()["bline_preset"] == "qwen4-35b-a3b-24gb-vision"
        assert rebuilt_calls == ["qwen4"]
        assert load_config(tmp_path / "config.toml").models[0].bline_preset == "qwen4-35b-a3b-24gb-vision"
        assert rt.bline_caps.get(cfg, cfg.models[0]) is None
        assert rt._servers["qwen4"].bline_modalities is None


def test_bline_media_policy_and_image_normalization_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    # Refuses video/audio, web links, non-data URIs, corrupt bytes, oversized images, and pixel limits.
    for bad_body, match in (
        ({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}]}]}, "Video and audio"),
        ({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "abc"}}]}]}, "Video and audio"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:video/mp4;base64,AAAA"}}]}]}, "Video and audio"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]}, "web links"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]}]}, "web links"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "not-a-data-uri"}}]}]}, "base64-encoded"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not-valid-image"}}]}]}, "decode"),
    ):
        with pytest.raises(bline.BLineMediaError, match=match):
            bline.sanitize_bline_images(bad_body)

    # Pixel limit check triggers before load.
    monkeypatch.setattr(bline, "BLINE_MAX_IMAGE_PIXELS", 10)
    with pytest.raises(bline.BLineMediaError, match="pixel count"):
        bline.sanitize_bline_images({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _data_uri("image/png", _png_bytes(size=(5, 5)))}}]}]})
    monkeypatch.setattr(bline, "BLINE_MAX_IMAGE_PIXELS", 25_000_000)

    # Image count limit.
    tiny = _data_uri("image/png", _png_bytes(size=(2, 2)))
    too_many = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tiny}}] * (bline.BLINE_MAX_IMAGES_PER_REQUEST + 1)}]}
    with pytest.raises(bline.BLineMediaError, match="Too many images"):
        bline.sanitize_bline_images(too_many)

    # Timeout check.
    calls = {"n": 0}
    orig_monotonic = time.monotonic

    def slow_clock() -> float:
        calls["n"] += 1
        return orig_monotonic() + (100.0 if calls["n"] >= 3 else 0.0)

    monkeypatch.setattr(bline.time, "monotonic", slow_clock)
    with pytest.raises(bline.BLineMediaError, match="timed out"):
        bline.sanitize_bline_images({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tiny}}]}]}, timeout_seconds=1.0)
    monkeypatch.setattr(bline.time, "monotonic", orig_monotonic)

    # Pillow-missing fails closed.
    real_import = builtins.__import__

    def no_pil(name: str, *args: object, **kwargs: object):
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no pillow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    with pytest.raises(bline.BLineMediaError, match="Pillow"):
        bline.sanitize_bline_images({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tiny}}]}]})
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Transparent PNG keeps PNG and strips tEXt chunk metadata.
    png_uri = _data_uri("image/png", _png_bytes(transparent=True, text_meta=("Author", "private-note")))
    cleaned_png_body = bline.sanitize_bline_images({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png_uri}}]}]})
    out_png_uri = cleaned_png_body["messages"][0]["content"][0]["image_url"]["url"]
    assert out_png_uri.startswith("data:image/png;base64,")
    raw_out_png = base64.b64decode(out_png_uri.split(",", 1)[1])
    assert b"private-note" not in raw_out_png
    with Image.open(io.BytesIO(raw_out_png)) as verified:
        assert verified.format == "PNG" and verified.info.get("Author") is None

    # JPEG with EXIF orientation is transposed and EXIF metadata stripped.
    jpg_uri = _data_uri("image/jpeg", _jpeg_with_exif_orientation(6, size=(10, 4)))
    cleaned_jpg_body = bline.sanitize_bline_images({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": jpg_uri}}]}]})
    out_jpg_uri = cleaned_jpg_body["messages"][0]["content"][0]["image_url"]["url"]
    assert out_jpg_uri.startswith("data:image/jpeg;base64,")
    raw_out_jpg = base64.b64decode(out_jpg_uri.split(",", 1)[1])
    assert b"secret-camera-software" not in raw_out_jpg
    with Image.open(io.BytesIO(raw_out_jpg)) as verified:
        assert verified.format == "JPEG"
        assert verified.size == (4, 10)
        assert not verified.getexif()


def test_bline_media_hardening_applies_across_chat_messages_and_ollama(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path)
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        # /v1/chat/completions refuses external image link before load.
        r_chat = client.post(
            "/v1/chat/completions",
            headers=HEADERS,
            json={"model": "qwen4", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]},
        )
        assert r_chat.status_code == 400 and "web links" in r_chat.json()["detail"]

        # /v1/messages refuses base64 video or URL image cleanly.
        r_msg = client.post(
            "/v1/messages",
            headers=HEADERS,
            json={
                "model": "qwen4",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"not-a-png").decode()}}]}],
            },
        )
        assert r_msg.status_code == 400

        # /api/chat routes image through B-Line policy check & rejects text-only cached B-Line without mmproj.
        app.state.router.bline_caps.record(cfg, cfg.models[0], ["text"], engine_build="v1.5.12")
        r_ollama = client.post(
            "/api/chat",
            json={
                "model": "qwen4",
                "stream": False,
                "messages": [{"role": "user", "content": "hi", "images": [base64.b64encode(_png_bytes()).decode()]}],
            },
        )
        assert r_ollama.status_code == 400
        assert "qwen4-35b-a3b-24gb-vision" in r_ollama.text
        assert "mmproj" not in r_ollama.text.lower()

        # /api/generate with image also routes through B-Line policy & vision checks.
        r_gen = client.post(
            "/api/generate",
            json={
                "model": "qwen4",
                "prompt": "describe",
                "stream": False,
                "images": [base64.b64encode(_png_bytes()).decode()],
            },
        )
        assert r_gen.status_code == 400
        assert "qwen4-35b-a3b-24gb-vision" in r_gen.text
        assert "mmproj" not in r_gen.text.lower()


def test_bl11_r1_cli_runtime_updates_vision_preset_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path, preset="qwen4-35b-a3b-24gb-vision")
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    checked_entries: list[str] = []

    def fake_install(_cfg: Config, entry: bline.BLineModel | None = None, **_kw: object) -> None:
        if entry is not None:
            checked_entries.append(entry.id)

    monkeypatch.setattr(bline, "bline_available", lambda: True)
    monkeypatch.setattr(bline, "refresh_releases", lambda _cfg, **_kw: None)
    monkeypatch.setattr(bline, "install_bline", fake_install)
    monkeypatch.setattr("arc_llama.cli_models.tell_running_server", lambda _cfg: None)

    result = CliRunner().invoke(
        cli, ["--config", str(cfg_path), "install-runtime", "--engine", "bline"]
    )
    assert result.exit_code == 0, result.output
    assert checked_entries == ["qwen4-35b-a3b-24gb"]


def test_bl11_r1_cache_respects_external_disk_changes_and_write_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    m1 = cfg.models[0]
    m2 = ModelConfig(
        name="qwen4-second",
        path=m1.path,
        drafter_path=m1.drafter_path,
        port=18991,
        gpu_pci_slot=SLOT,
        engine="bline",
        bline_preset=m1.bline_preset,
    )
    state = Path(cfg.paths.state_dir)
    c1 = bline.BLineCapabilitiesCache(state)
    c2 = bline.BLineCapabilitiesCache(state)

    c1.record(cfg, m1, ["text"], engine_build="v1.5.12")
    assert c1.get(cfg, m1, engine_build="v1.5.12") == ["text"]

    # Another process/cache instance invalidates m1 on disk.
    c2.invalidate(m1.name)
    # Recording m2 from stale c1 must not resurrect m1 on disk.
    c1.record(cfg, m2, ["text", "image"], engine_build="v1.5.12")
    reloaded = bline.BLineCapabilitiesCache(state)
    assert reloaded.get(cfg, m1, engine_build="v1.5.12") is None
    assert reloaded.get(cfg, m2, engine_build="v1.5.12") == ["text", "image"]

    # Empty cached build must not satisfy a known live cur_build.
    m3 = ModelConfig(
        name="qwen4-unversioned",
        path=m1.path,
        drafter_path=m1.drafter_path,
        port=18992,
        gpu_pci_slot=SLOT,
        engine="bline",
        bline_preset=m1.bline_preset,
    )
    reloaded.record(cfg, m3, ["text", "image"], engine_build="")
    assert reloaded.get(cfg, m3, engine_build="v1.5.12") is None
    assert reloaded.get(cfg, m3, engine_build=None) == ["text", "image"]

    # Failed disk write must not update in-memory state.
    monkeypatch.setattr(reloaded, "_write_disk", lambda _data: False)
    m4 = ModelConfig(
        name="qwen4-unsaved",
        path=m1.path,
        drafter_path=m1.drafter_path,
        port=18993,
        gpu_pci_slot=SLOT,
        engine="bline",
        bline_preset=m1.bline_preset,
    )
    reloaded.record(cfg, m4, ["text"], engine_build="v1.5.12")
    assert reloaded.get(cfg, m4, engine_build="v1.5.12") is None


def test_bl11_r1_trns_png_and_media_policy_edge_cases() -> None:
    # RGB and L PNGs with tRNS color-key transparency stay PNG with transparent pixels preserved.
    for mode, bg, trns in (("RGB", (10, 20, 30), (10, 20, 30)), ("L", 42, 42)):
        img = Image.new(mode, (4, 4), bg)
        buf = io.BytesIO()
        img.save(buf, format="PNG", transparency=trns)
        uri = _data_uri("image/png", buf.getvalue())
        cleaned = bline.sanitize_bline_images(
            {"messages": [{"role": "user", "content": [{"type": " image_url ", "image_url": {"url": uri}}]}]}
        )
        out_uri = cleaned["messages"][0]["content"][0]["image_url"]["url"]
        assert out_uri.startswith("data:image/png;base64,"), mode
        with Image.open(io.BytesIO(base64.b64decode(out_uri.split(",", 1)[1]))) as out_img:
            assert out_img.format == "PNG"
            assert out_img.convert("RGBA").getpixel((0, 0))[3] == 0

    # Padded types, input_video/input_image keys, non-list images, dict content, and non-positive timeouts.
    tiny = _data_uri("image/png", _png_bytes(size=(2, 2)))
    for bad_body, match in (
        ({"messages": [{"role": "user", "content": [{"type": " video_url ", "url": "https://example.com/v.mp4"}]}]}, "Video and audio"),
        ({"messages": [{"role": "user", "content": [{"type": "custom", "input_video": {"url": "x"}}]}]}, "Video and audio"),
        ({"messages": [{"role": "user", "content": [{"type": " image_url ", "url": "https://example.com/a.png"}]}]}, "web links"),
        ({"messages": [{"role": "user", "content": [{"type": "custom", "input_image": "https://example.com/a.png"}]}]}, "web links"),
        ({"messages": [{"role": "user", "content": "hi", "images": "https://example.com/a.png"}]}, "list"),
        ({"messages": [{"role": "user", "content": {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}}]}, "Invalid media"),
    ):
        with pytest.raises(bline.BLineMediaError, match=match):
            bline.sanitize_bline_images(bad_body)

    for bad_timeout in (0, -1, float("nan"), float("inf"), False):
        with pytest.raises(bline.BLineMediaError, match="timed out"):
            bline.sanitize_bline_images(
                {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": tiny}}]}]},
                timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )


def test_bl11_r1_persist_false_and_work_documents_checks(
    tmp_path: Path, patched_env: None
) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.save(tmp_path / "config.toml")
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        # persist=false saves previous non-empty bline_preset in model_saved_settings.
        r_edit = client.post(
            "/admin/models/qwen4/edit",
            headers=HEADERS,
            json={"persist": False, "bline_preset": "qwen4-35b-a3b-24gb-vision"},
        )
        assert r_edit.status_code == 200
        assert cfg.models[0].bline_preset == "qwen4-35b-a3b-24gb-vision"
        assert cfg.model_saved_settings["qwen4"]["bline_preset"] == "qwen4-35b-a3b-24gb"

        # Empty previous_bline_preset is not saved into model_saved_settings.
        cfg.model_saved_settings.pop("qwen4", None)
        cfg.models[0].bline_preset = ""
        r_empty = client.post(
            "/admin/models/qwen4/edit",
            headers=HEADERS,
            json={"persist": False, "idle_unload_minutes": 10},
        )
        assert r_empty.status_code == 200
        assert "bline_preset" not in cfg.model_saved_settings["qwen4"]

        # Work Documents rejects cached text-only B-Line with preset guidance (no mmproj).
        cfg.models[0].bline_preset = "qwen4-35b-a3b-24gb"
        app.state.router.bline_caps.record(cfg, cfg.models[0], ["text"], engine_build="v1.5.12")
        r_doc = client.post(
            "/v1/agent",
            headers=HEADERS,
            json={
                "model": "qwen4",
                "task": "read page",
                "work_type": "documents",
                "harness": "builtin",
            },
        )
        assert r_doc.status_code == 400
        assert "qwen4-35b-a3b-24gb-vision" in r_doc.json()["detail"]
        assert "mmproj" not in r_doc.json()["detail"].lower()

        # Clearing cache allows unprobed B-Line past Work Documents validation (may fail later only if root/etc missing).
        app.state.router.bline_caps.invalidate("qwen4")
        r_doc_unprobed = client.post(
            "/v1/agent",
            headers=HEADERS,
            json={
                "model": "qwen4",
                "task": "read page",
                "work_type": "documents",
                "harness": "builtin",
            },
        )
        assert "qwen4-35b-a3b-24gb-vision" not in r_doc_unprobed.text
