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

    monkeypatch.setattr(cli_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.setattr(diagnostics, "detect_backends", lambda _: {Backend.SYCL})
    monkeypatch.setattr(diagnostics, "detect_llama_server_backend", lambda _: Backend.SYCL)
    res = CliRunner().invoke(cli_mod.cli, ["--config", str(cfg_path), "doctor"])
    output = " ".join(res.output.split())
    assert "v1.5.14" in output
    assert "updating or reinstalling B-Line" in output
    assert "runtime rollback" not in output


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
