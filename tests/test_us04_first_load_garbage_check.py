"""Tests for US04: first-load garbage check for new models."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from helpers import FakeServer

import arc_llama.router as router_mod
import arc_llama.runtime_correctness as checks
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.router import Router


def _make_rig(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    arch: str = "battlemage",
    backend: str = "vulkan",
    reply_fn,
):
    binary = tmp_path / "rt" / "llama-server"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"runtime-binary")
    (binary.parent / ".arc-llama-runtime.json").write_text(
        json.dumps({"tag": "b12986"}), encoding="utf-8"
    )
    cfg = Config(
        gpus=[GPUConfig("0000:03:00.0", 0, arch, backend=backend)],
        models=[ModelConfig("m", str(tmp_path / "missing.gguf"), 18080, "0000:03:00.0")],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.llama_server = str(binary)
    FakeServer.starts = []
    FakeServer.stops = []
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    monkeypatch.setattr(
        router_mod,
        "build_plan",
        lambda *a, **k: SimpleNamespace(
            backend_url="http://127.0.0.1:18080", argv=[cfg.paths.llama_server], env={}
        ),
    )
    calls: list[dict[str, Any]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        return reply_fn(request, body)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        checks.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(serve), **kwargs),
    )
    monkeypatch.setattr(checks, "_driver_version_for_model", lambda _c, _m: "os=Windows, driver=32.0.101.8860")
    return SimpleNamespace(cfg=cfg, router=Router(cfg), calls=calls)


@pytest.mark.parametrize(
    "reply_text",
    [
        "!!!!",
        "vvvv",
        "!!!!!!!!!!!!",
        "vvvvvvvvvvvv",
        "! ! ! ! ! ! ! ! !",
        "42 42 42 42 42 42 42",
        "abababababababab",
        "<think></think>",
        "",
    ],
)
async def test_first_load_garbage_warns_with_coopmat_hint_on_battlemage_vulkan(
    tmp_path, monkeypatch: pytest.MonkeyPatch, reply_text: str
) -> None:
    def reply(_req, _body):
        return httpx.Response(200, json={"choices": [{"message": {"content": reply_text}}]})

    rig = _make_rig(tmp_path, monkeypatch, arch="battlemage", backend="vulkan", reply_fn=reply)
    await rig.router.ensure_active("m")
    warning = rig.router.correctness.warning("m")
    assert warning is not None
    assert warning["kind"] == "new_model"
    assert "This model answers nonsense on your card" in warning["detail"]
    assert "32.0.101.8860" in warning["detail"]
    assert "GGML_VK_DISABLE_COOPMAT=1" in warning["detail"]
    assert rig.cfg.models[0].env == {}
    assert len(rig.calls) == 1
    await rig.router.shutdown()


@pytest.mark.parametrize("arch,backend", [("alchemist", "vulkan"), ("battlemage", "sycl")])
async def test_first_load_garbage_omits_coopmat_hint_outside_battlemage_vulkan(
    tmp_path, monkeypatch: pytest.MonkeyPatch, arch: str, backend: str
) -> None:
    def reply(_req, _body):
        return httpx.Response(200, json={"choices": [{"message": {"content": "!!!!!!!!!!!!"}}]})

    rig = _make_rig(tmp_path, monkeypatch, arch=arch, backend=backend, reply_fn=reply)
    await rig.router.ensure_active("m")
    warning = rig.router.correctness.warning("m")
    assert warning is not None
    assert warning["kind"] == "new_model"
    assert "This model answers nonsense on your card" in warning["detail"]
    assert "GGML_VK_DISABLE_COOPMAT=1" not in warning["detail"]
    await rig.router.shutdown()


async def test_good_new_model_asked_once_and_never_again(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reply(_req, body):
        answer = "4" if "2 + 2" in body["messages"][0]["content"] else "lantern"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})

    rig = _make_rig(tmp_path, monkeypatch, reply_fn=reply)
    await rig.router.ensure_active("m")
    assert len(rig.calls) == 2
    assert rig.router.correctness.warning("m") is None
    assert checks.read_checks(rig.cfg)["m"]["status"] == "passed"

    await rig.router.stop_one("m")
    await rig.router.ensure_active("m")
    assert len(rig.calls) == 2
    await rig.router.shutdown()

    restarted = Router(rig.cfg)
    await restarted.ensure_active("m")
    assert len(rig.calls) == 2
    await restarted.shutdown()


@pytest.mark.parametrize(
    "case",
    ["thinking_only_field", "reasoning_only_field", "thinking_only_tag", "thinking_only_closed_tag", "wrong_answer", "timeout"],
)
async def test_non_garbage_first_load_cases_never_warn(
    tmp_path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    def reply(req, _body):
        if case == "timeout":
            raise httpx.ReadTimeout("slow", request=req)
        if case == "thinking_only_field":
            msg = {"content": "", "reasoning_content": "Let me calculate 2 + 2"}
        elif case == "reasoning_only_field":
            msg = {"content": "", "reasoning": "Let me calculate 2 + 2"}
        elif case == "thinking_only_tag":
            msg = {"content": "<think>working out the answer slowly"}
        elif case == "thinking_only_closed_tag":
            msg = {"content": "<think>ran out of room thinking</think>"}
        else:
            msg = {"content": "5" if "2 + 2" in _body["messages"][0]["content"] else "flashlight"}
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    rig = _make_rig(tmp_path, monkeypatch, reply_fn=reply)
    await rig.router.ensure_active("m")
    assert rig.router.correctness.warning("m") is None
    if case == "timeout":
        assert checks.read_checks(rig.cfg)["m"]["status"] == "baseline"
        calls_before = len(rig.calls)
        await rig.router.stop_one("m")
        await rig.router.ensure_active("m")
        assert len(rig.calls) == calls_before
    await rig.router.shutdown()


def test_driver_version_for_model_uses_enrich_false_and_matches_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arc_llama.detect as detect_mod

    seen_enrich: list[bool] = []
    gpu0 = SimpleNamespace(pci_slot="0000:03:00.0", driver="32.0.101.8735")
    gpu1 = SimpleNamespace(pci_slot="0000:08:00.0", driver="32.0.101.8860")

    def fake_detect(*, enrich: bool = True):
        seen_enrich.append(enrich)
        return [gpu0, gpu1]

    monkeypatch.setattr(detect_mod, "detect_gpus", fake_detect)
    cfg = Config()
    m = ModelConfig("m", "/tmp/m.gguf", 18080, "0000:08:00.0")
    assert checks._driver_version_for_model(cfg, m) == "32.0.101.8860"
    assert seen_enrich == [False]

    gpu_none = SimpleNamespace(pci_slot="0000:08:00.0", driver="")
    monkeypatch.setattr(detect_mod, "detect_gpus", lambda enrich=True: [gpu0, gpu_none])
    assert checks._driver_version_for_model(cfg, m) == ""


def test_doctor_new_model_warning_omits_rollback_hint(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.cli as cli_mod
    import arc_llama.cli_diagnostics as diagnostics
    from arc_llama.arch import Backend
    from arc_llama.cli import cli

    cfg = Config(
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", backend="vulkan")],
        models=[ModelConfig("m", str(tmp_path / "m.gguf"), 18080, "0000:03:00.0")],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    checks._save(
        cfg,
        {
            "m": {
                "status": "warning",
                "kind": "new_model",
                "build": "b12986",
                "detail": "This model answers nonsense on your card.",
            }
        },
    )
    path = tmp_path / "config.toml"
    cfg.save(path)
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.setattr(diagnostics, "detect_backends", lambda _: {Backend.VULKAN})
    monkeypatch.setattr(diagnostics, "detect_llama_server_backend", lambda _: Backend.VULKAN)
    result = CliRunner().invoke(cli, ["--config", str(path), "doctor"])
    assert "nonsense on your card" in result.output
    assert "runtime rollback" not in result.output.lower()
