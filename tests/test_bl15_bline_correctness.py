"""Regression tests for B-Line correctness checks and engine-specific advice (BL15)."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from arc_llama import cli as cli_mod
from arc_llama import cli_diagnostics as diagnostics
from arc_llama import runtime_correctness as checks
from arc_llama.arch import Backend
from arc_llama.config import Config, GPUConfig, ModelConfig

SLOT = "0000:03:00.0"
TOKEN = "bline-secret-token"
URL = "http://127.0.0.1:18990"


def _make_cfg(tmp_path: Path) -> Config:
    pack = tmp_path / "pack"
    drafter = tmp_path / "drafter"
    gguf = tmp_path / "llama.gguf"
    pack.mkdir(parents=True, exist_ok=True)
    drafter.mkdir(parents=True, exist_ok=True)
    gguf.write_bytes(b"GGUF" + bytes(64))
    cfg = Config(
        gpus=[GPUConfig(pci_slot=SLOT, name="Arc B60", vram_mb=24382, sycl_index=0, arch="bmg")],
        models=[
            ModelConfig(
                name="qwen4",
                path=str(pack),
                drafter_path=str(drafter),
                port=18990,
                gpu_pci_slot=SLOT,
                engine="bline",
                bline_preset="qwen4-35b-a3b-24gb",
            ),
            ModelConfig(
                name="llama",
                path=str(gguf),
                port=18991,
                gpu_pci_slot=SLOT,
                engine="llama_cpp",
            ),
        ],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    return cfg


def _install_fake_bline(
    monkeypatch: pytest.MonkeyPatch,
    state: dict[str, object],
    calls: list[tuple[str, str, str | None, dict[str, object] | None]],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("authorization")
        body = None
        if request.content:
            import json

            body = json.loads(request.content.decode())
        calls.append((request.method, request.url.path, auth, body))
        if request.url.path == "/v1/models":
            if state.get("models_status", 200) != 200:
                return httpx.Response(int(state["models_status"]))  # type: ignore[arg-type]
            if state.get("empty_models"):
                return httpx.Response(200, content=b"")
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen4", "build": state["build"]}]},
            )
        if state.get("chat_exc") is not None:
            raise state["chat_exc"]  # type: ignore[misc]
        chat_status = int(state.get("chat_status", 200))  # type: ignore[arg-type]
        if chat_status != 200:
            return httpx.Response(chat_status, json={"error": {"message": "nope"}})
        reply = str(state.get("reply", "ok"))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        checks.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )


async def test_bline_baseline_unchanged_and_llamacpp_update_skips_bline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    bline_model = cfg.models[0]
    state: dict[str, object] = {"build": "v1.5.12-abc", "reply": "4 lantern"}
    calls: list[tuple[str, str, str | None, dict[str, object] | None]] = []
    _install_fake_bline(monkeypatch, state, calls)
    # B-Line must never invoke llama.cpp binary fingerprinting (llama.cpp still may).
    real_fingerprint = checks.fingerprint

    def _no_bline_fingerprint(c: Config, m: ModelConfig) -> str | None:
        if m.engine == "bline":
            raise AssertionError("fingerprint called for B-Line")
        return real_fingerprint(c, m)

    monkeypatch.setattr(checks, "fingerprint", _no_bline_fingerprint)

    rc = checks.RuntimeCorrectness(cfg)
    assert "qwen4" not in rc.initial
    assert rc.is_runtime_changed(bline_model) is False

    # First load saves baseline with build and sends zero chat prompts.
    await rc.after_load(bline_model, URL, TOKEN)
    rec = checks.read_checks(cfg)["qwen4"]
    assert rec["status"] == "baseline"
    assert rec["engine"] == "bline"
    assert rec["build"] == "v1.5.12-abc"
    assert [(m, p, a) for m, p, a, _b in calls] == [("GET", "/v1/models", f"Bearer {TOKEN}")]

    # Reload with same build triggers zero chat prompts.
    calls.clear()
    await rc.after_load(bline_model, URL, TOKEN)
    assert [p for _m, p, _a, _b in calls] == ["/v1/models"]

    # A llama.cpp update marks only llama_cpp models pending, never B-Line.
    checks.mark_runtime_changed(cfg)
    saved = checks.read_checks(cfg)
    assert saved["llama"]["pending"] is True
    assert saved["qwen4"]["pending"] is False
    assert rc.is_runtime_changed(bline_model) is False
    calls.clear()
    await rc.after_load(bline_model, URL, TOKEN)
    assert [p for _m, p, _a, _b in calls] == ["/v1/models"]

    # Changing B-Line's build runs exactly one check (2 chat prompts with Bearer auth, no chat_template_kwargs).
    state["build"] = "v1.5.13-def"
    calls.clear()
    await rc.after_load(bline_model, URL, TOKEN)
    chat_calls = [(a, b) for _m, p, a, b in calls if p == "/v1/chat/completions"]
    assert len(chat_calls) == 2
    assert all(auth == f"Bearer {TOKEN}" for auth, _body in chat_calls)
    assert all(body is not None and "chat_template_kwargs" not in body for _auth, body in chat_calls)
    passed = checks.read_checks(cfg)["qwen4"]
    assert passed["status"] == "passed"
    assert passed["outcome"] == "passed"
    assert passed["build"] == "v1.5.13-def"

    # Subsequent reload on v1.5.13-def sends zero chat prompts.
    calls.clear()
    await rc.after_load(bline_model, URL, TOKEN)
    assert [p for _m, p, _a, _b in calls] == ["/v1/models"]


async def test_bline_wrong_answer_warns_without_rollback_and_doctor_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _make_cfg(tmp_path)
    fake_llama = tmp_path / "llama-server"
    fake_llama.write_bytes(b"")
    cfg.paths.llama_server = str(fake_llama)
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    bline_model = cfg.models[0]
    state: dict[str, object] = {"build": "v1.5.12", "reply": "nonsense"}
    calls: list[tuple[str, str, str | None, dict[str, object] | None]] = []
    _install_fake_bline(monkeypatch, state, calls)

    rc = checks.RuntimeCorrectness(cfg)
    await rc.after_load(bline_model, URL, TOKEN)
    state["build"] = "v1.5.14"
    with caplog.at_level(logging.WARNING):
        await rc.after_load(bline_model, URL, TOKEN)

    rec = rc.warning("qwen4")
    assert rec is not None
    assert rec["status"] == "warning"
    assert rec["outcome"] == "wrong_answer"
    assert rec["engine"] == "bline"
    assert rec["build"] == "v1.5.14"
    assert "updating or reinstalling B-Line" in caplog.text
    assert "runtime rollback" not in caplog.text

    from arc_llama.arch import Arch
    from arc_llama.detect import DetectedGPU

    gpu = DetectedGPU(SLOT, 0xE212, Arch.BATTLEMAGE, "Arc B60", "test-driver", 24382, None, None, "")
    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [gpu])
    monkeypatch.setattr(diagnostics, "detect_backends", lambda _: {Backend.SYCL})
    monkeypatch.setattr(diagnostics, "detect_llama_server_backend", lambda _: Backend.SYCL)
    res = CliRunner().invoke(cli_mod.cli, ["--config", str(cfg_path), "doctor"])
    assert res.exit_code == 0, res.output
    output = " ".join(res.output.split())
    assert "v1.5.14" in output
    assert "updating or reinstalling B-Line" in output
    assert "runtime rollback" not in output

    # A warning keyed by a substring ("qwen") must not match "qwen4" in doctor.
    checks._save(
        cfg,
        {
            "qwen": {
                "status": "warning",
                "engine": "llama_cpp",
                "build": "b999",
                "detail": "stale [red]tag[/red]",
            }
        },
    )
    res2 = CliRunner().invoke(cli_mod.cli, ["--config", str(cfg_path), "doctor"])
    assert res2.exit_code == 0, res2.output
    assert "b999" not in res2.output

    checks._save(
        cfg,
        {
            "qwen4": {
                "status": "warning",
                "engine": "bline",
                "build": "v1.5.15",
                "detail": "literal [red]tag[/red]",
            }
        },
    )
    res3 = CliRunner().invoke(cli_mod.cli, ["--config", str(cfg_path), "doctor"])
    assert res3.exit_code == 0, res3.output
    assert "literal [red]tag[/red]" in " ".join(res3.output.split())


@pytest.mark.parametrize(
    ("chat_status", "chat_exc", "expected_fragment"),
    [
        (401, None, "HTTP 401"),
        (404, None, "HTTP 404"),
        (200, httpx.ReadTimeout("timed out"), "ReadTimeout"),
    ],
)
async def test_bline_unavailable_outcomes_are_not_wrong_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    chat_status: int,
    chat_exc: Exception | None,
    expected_fragment: str,
) -> None:
    cfg = _make_cfg(tmp_path)
    bline_model = cfg.models[0]
    state: dict[str, object] = {"build": "v1.5.12", "chat_status": chat_status, "chat_exc": chat_exc}
    calls: list[tuple[str, str, str | None, dict[str, object] | None]] = []
    _install_fake_bline(monkeypatch, state, calls)

    rc = checks.RuntimeCorrectness(cfg)
    await rc.after_load(bline_model, URL, TOKEN)
    state["build"] = "v1.5.15"
    with caplog.at_level(logging.WARNING):
        await rc.after_load(bline_model, URL, TOKEN)

    rec = checks.read_checks(cfg)["qwen4"]
    assert rec["status"] == "unavailable"
    assert rec["outcome"] == "unavailable"
    assert rec["engine"] == "bline"
    assert expected_fragment in rec["detail"]
    assert rc.warning("qwen4") is None
    assert "runtime rollback" not in caplog.text


async def test_bline_empty_models_response_leaves_records_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    state: dict[str, object] = {"build": "v1.5.12", "empty_models": True}
    calls: list[tuple[str, str, str | None, dict[str, object] | None]] = []
    _install_fake_bline(monkeypatch, state, calls)

    rc = checks.RuntimeCorrectness(cfg)
    await rc.after_load(cfg.models[0], URL, TOKEN)
    assert checks.read_checks(cfg) == {}


def test_app_js_uses_bline_advice_and_keeps_llamacpp_rollback() -> None:
    app_js = (
        Path(__file__).resolve().parents[1] / "src" / "arc_llama" / "static" / "app.js"
    ).read_text(encoding="utf-8")
    assert 'model.engine === "bline" || model.correctness_check.engine === "bline"' in app_js
    assert "Consider updating or reinstalling B-Line." in app_js
    assert "Consider arc-llama runtime rollback." in app_js
    assert 'link.href = isBlineWarning ? "/#bline" : "/#system";' in app_js


async def test_bl15_r1_isolation_fetch_variants_and_concurrent_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    bline_model = cfg.models[0]
    llama_model = cfg.models[1]

    # 1. bline_fingerprint ignores gpu.backend so llama.cpp SYCL<->Vulkan switches don't recheck B-Line.
    cfg.gpus[0].backend = "sycl"
    fp_sycl = checks.bline_fingerprint(cfg, bline_model, "v1.5.12")
    cfg.gpus[0].backend = "vulkan"
    fp_vk = checks.bline_fingerprint(cfg, bline_model, "v1.5.12")
    assert fp_sycl == fp_vk

    # 2. fetch_bline_build supports model_name matching, meta.build, top-level build, auth_token=None, and rejects bad replies.
    responses: list[httpx.Response] = [
        httpx.Response(200, json={"data": [{"id": "other", "build": "wrong"}, {"id": "qwen4", "meta": {"build": "meta-1"}}]}),
        httpx.Response(200, json={"build": "  top-2  "}),
        httpx.Response(404),
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json={"data": [{"id": "qwen4", "build": "   "}]}),
    ]
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return responses.pop(0)

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        checks.httpx,
        "AsyncClient",
        lambda **kwargs: real_async_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    assert await checks.fetch_bline_build(URL, None, model_name="qwen4") == "meta-1"
    assert await checks.fetch_bline_build(URL, TOKEN) == "top-2"
    assert await checks.fetch_bline_build(URL, TOKEN) is None
    assert await checks.fetch_bline_build(URL, TOKEN) is None
    assert await checks.fetch_bline_build(URL, TOKEN) is None
    assert seen_auth[0] is None
    assert seen_auth[1] == f"Bearer {TOKEN}"

    # 3. mark_runtime_changed(cfg, engine="bline") clears stale outcome and triggers a check without build bump.
    checks._save(
        cfg,
        {
            "qwen4": {
                "fingerprint": fp_vk,
                "pending": False,
                "engine": "bline",
                "status": "warning",
                "outcome": "wrong_answer",
                "build": "v1.5.12",
            }
        },
    )
    checks.mark_runtime_changed(cfg, engine="bline")
    pending = checks.read_checks(cfg)["qwen4"]
    assert pending["pending"] is True
    assert "outcome" not in pending

    # Concurrent update to "llama" during B-Line's _check must not be overwritten on save.
    monkeypatch.setattr(checks.httpx, "AsyncClient", real_async_client)
    state: dict[str, object] = {"build": "v1.5.12", "reply": "4 lantern"}
    calls: list[tuple[str, str, str | None, dict[str, object] | None]] = []
    _install_fake_bline(monkeypatch, state, calls)
    rc = checks.RuntimeCorrectness(cfg)
    real_check = rc._check

    async def _check_with_concurrent_write(*args, **kwargs):
        checks._save(cfg, {**checks.read_checks(cfg), "llama": {"status": "passed", "build": "b555"}})
        return await real_check(*args, **kwargs)

    monkeypatch.setattr(rc, "_check", _check_with_concurrent_write)
    await rc.after_load(bline_model, URL, TOKEN)
    after = checks.read_checks(cfg)
    assert after["qwen4"]["status"] == "passed"
    assert after["llama"] == {"status": "passed", "build": "b555"}

    # 4. llama.cpp preserves status="warning" on HTTP error while recording outcome="unavailable".
    monkeypatch.setattr(checks, "fingerprint", lambda _c, _m: "llama-fp-new")
    monkeypatch.setattr(checks, "_build", lambda _c, _m: "b200")
    checks._save(cfg, {**checks.read_checks(cfg), "llama": {"fingerprint": "llama-fp-old", "pending": True}})
    state["chat_status"] = 401
    rc_llama = checks.RuntimeCorrectness(cfg)
    await rc_llama.after_load(llama_model, URL)
    llama_rec = checks.read_checks(cfg)["llama"]
    assert llama_rec["status"] == "warning"
    assert llama_rec["outcome"] == "unavailable"
    assert "HTTP 401" in llama_rec["detail"]
