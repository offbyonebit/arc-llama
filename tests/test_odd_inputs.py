"""Regression tests for odd/malformed inputs returning clear 4xx answers instead of 500."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import arc_llama.agent.sessions as sessions_mod
from arc_llama.agent.sessions import SessionStore
from arc_llama.api_keys import ApiKeyStore
from arc_llama.config import Config, GPUConfig, ModelConfig, PathsConfig, ServerConfig
from arc_llama.server import create_app
from arc_llama.speculation import confidence_value


def _make_client(tmp_path: Path, *, admin_token: str = "secret") -> tuple[Any, Config]:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
    cfg = Config(
        server=ServerConfig(admin_token=admin_token, work_mode=True),
        paths=PathsConfig(models_dir=str(tmp_path), state_dir=str(tmp_path / "state")),
        gpus=[
            GPUConfig(
                pci_slot="0000:00:01.0",
                name="Arc",
                backend="sycl",
                vram_mb=16000,
                sycl_index=0,
                arch="bmg",
            )
        ],
        models=[ModelConfig(name="qwen", path=str(gguf), gpu_pci_slot="0000:00:01.0", port=8081)],
    )
    return create_app(cfg, config_path=tmp_path / "config.yaml"), cfg


@pytest.mark.parametrize(
    "raw_body",
    [
        '{"tensor_split": [Infinity, 1]}',
        '{"tensor_split": [-Infinity, 1]}',
        '{"tensor_split": [NaN, 1]}',
        '{"tensor_split": [1000000000, 1]}',
        '{"tensor_split": [' + "1" + "0" * 400 + ", 1]}",
    ],
)
def test_tensor_split_rejects_nonfinite_and_huge_numbers(tmp_path: Path, raw_body: str) -> None:
    app, cfg = _make_client(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/models/qwen/edit",
            headers={"Authorization": "Bearer secret", "content-type": "application/json"},
            content=raw_body,
        )
    assert resp.status_code == 400, resp.text
    assert "tensor_split" in resp.json()["detail"]
    assert "tensor_split" not in (cfg.models[0].recipe or {})


@pytest.mark.parametrize(
    "field",
    ["ctx", "parallel", "ubatch_size", "batch_size", "spec_draft_n_max", "n_cpu_moe"],
)
def test_model_edit_int_fields_reject_infinity(tmp_path: Path, field: str) -> None:
    app, _ = _make_client(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/models/qwen/edit",
            headers={"Authorization": "Bearer secret", "content-type": "application/json"},
            content=f'{{"{field}": Infinity}}',
        )
    assert resp.status_code == 400, resp.text
    assert field in resp.json()["detail"]


def test_confidence_and_spec_draft_p_min_reject_huge_int(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="spec_draft_p_min"):
        confidence_value(10**400)

    app, _ = _make_client(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/models/qwen/edit",
            headers={"Authorization": "Bearer secret", "content-type": "application/json"},
            content='{"spec_draft_p_min": ' + "1" + "0" * 400 + "}",
        )
    assert resp.status_code == 400, resp.text
    assert "spec_draft_p_min" in resp.json()["detail"]


def test_accented_admin_and_api_tokens(tmp_path: Path) -> None:
    # Wrong accented token against ASCII admin token returns 403, not 500.
    app, _ = _make_client(tmp_path, admin_token="secret")
    with TestClient(app) as client:
        for raw in (b"Bearer caf\xe9", "Bearer café".encode()):
            resp = client.get("/admin/status", headers=[(b"authorization", raw)])
            assert resp.status_code == 403, resp.text

        # When API keys exist, a wrong accented token on /v1/models returns 401, not 500.
        keys = ApiKeyStore(tmp_path / "keys.json")
        keys.create("test")
        app.state.api_keys = keys
        resp = client.get("/v1/models", headers=[(b"authorization", b"Bearer caf\xe9")])
        assert resp.status_code == 401, resp.text

    # Configured accented admin token matches both UTF-8 (curl) and latin-1 (browser).
    app2, _ = _make_client(tmp_path, admin_token="café")
    with TestClient(app2) as client:
        utf8_resp = client.get(
            "/admin/status", headers=[(b"authorization", "Bearer café".encode())]
        )
        latin1_resp = client.get(
            "/admin/status", headers=[(b"authorization", "Bearer café".encode("latin-1"))]
        )
        wrong_resp = client.get("/admin/status", headers=[(b"authorization", b"Bearer wrong")])
    assert utf8_resp.status_code == 200, utf8_resp.text
    assert latin1_resp.status_code == 200, latin1_resp.text
    assert wrong_resp.status_code == 403, wrong_resp.text


@pytest.mark.parametrize("path", ["/v1/agent", "/admin/runtime/rollback"])
def test_invalid_utf8_json_body_returns_400(tmp_path: Path, path: str) -> None:
    app, _ = _make_client(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            path,
            headers={"Authorization": "Bearer secret", "content-type": "application/json"},
            content=b"\x80",
        )
    assert resp.status_code == 400, resp.text
    assert "Invalid JSON" in resp.json()["detail"]


def test_library_download_rejects_absurd_size_mb(tmp_path: Path) -> None:
    app, _ = _make_client(tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/admin/library/download",
            headers={"Authorization": "Bearer secret", "content-type": "application/json"},
            content='{"repo":"a/b","file":"c.gguf","size_mb":' + "1" + "0" * 400 + "}",
        )
    assert resp.status_code == 400, resp.text
    assert "size_mb" in resp.json()["detail"]


def test_sessions_list_skips_and_logs_bad_files(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SessionStore(tmp_path)
    store.save("good_sess_1", {"title": "Good"})

    (tmp_path / "broken_json.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "stray_list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (tmp_path / "missing_id.json").write_text(json.dumps({"updated": 1}), encoding="utf-8")
    (tmp_path / "invalid_id.json").write_text(
        json.dumps({"id": "bad!", "updated": 1}), encoding="utf-8"
    )
    (tmp_path / "bad_updated.json").write_text(
        json.dumps({"id": "bad_updated_1", "updated": "not-a-number"}), encoding="utf-8"
    )
    (tmp_path / "bool_updated.json").write_text(
        json.dumps({"id": "bool_updated_1", "updated": True}), encoding="utf-8"
    )
    (tmp_path / "inf_updated.json").write_text(
        '{"id": "inf_updated_1", "updated": Infinity}', encoding="utf-8"
    )
    (tmp_path / "huge_updated.json").write_text(
        '{"id": "huge_updated_1", "updated": ' + "1" + "0" * 400 + "}", encoding="utf-8"
    )
    (tmp_path / "bad_runs_1.json").write_text(
        json.dumps({"id": "bad_runs_1", "updated": 1, "runs": 42}), encoding="utf-8"
    )

    with caplog.at_level(logging.WARNING, logger="arc_llama.agent.sessions"):
        items = store.list()

    ids = [item["id"] for item in items]
    assert ids == ["good_sess_1", "bad_runs_1"]
    assert items[1]["tasks"] == 0
    assert any("stray_list.json" in rec.message for rec in caplog.records)
    assert any("bad_updated.json" in rec.message for rec in caplog.records)
    assert any("huge_updated.json" in rec.message for rec in caplog.records)


def test_sessions_prune_ignores_non_session_filenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 1)
    store = SessionStore(tmp_path)
    stray = tmp_path / "not valid!.json"
    stray.write_text("{}", encoding="utf-8")

    store.save("good_sess_1", {"title": "First"})
    store.save("good_sess_2", {"title": "Second"})

    assert stray.exists()
    assert [item["id"] for item in store.list()] == ["good_sess_2"]


def test_quick_saves_never_prune_the_newest_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows two quick saves can get the same file time."""
    real_write = SessionStore._write

    def same_file_time(path: Path, blob: str) -> None:
        real_write(path, blob)
        os.utime(path, (1, 1))

    monkeypatch.setattr(sessions_mod, "MAX_SESSIONS", 1)
    monkeypatch.setattr(SessionStore, "_write", staticmethod(same_file_time))
    store = SessionStore(tmp_path)
    for i in range(12):
        store.save(f"good_sess_{i}", {"title": "x"})
        assert [item["id"] for item in store.list()] == [f"good_sess_{i}"]
