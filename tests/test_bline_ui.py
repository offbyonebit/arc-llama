"""Tests for the B-Line one-click Web UI controls and attribution (PR 6)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from arc_llama.config import Config, GPUConfig
from arc_llama.server import create_app

STATIC = Path(__file__).resolve().parent.parent / "src" / "arc_llama" / "static"


def test_index_includes_bline_one_click_controls_and_attribution() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'id="bline-install"' in html
    assert 'id="bline-update"' in html
    assert 'id="bline-catalog-cards"' in html
    assert 'id="bline-runtime-credit"' in html
    assert 'id="bline-catalog-credit"' in html
    assert "https://github.com/nxtlvlyt/b-line" in html
    assert "nxtlvltech" in html
    assert "Xenithium" in html
    assert html.index("dashboard/integration.js") < html.index("dashboard/bline.js") < html.index("/app.js")


def test_bline_js_controller_safety_and_endpoints() -> None:
    js = (STATIC / "dashboard" / "bline.js").read_text(encoding="utf-8")
    assert "createBLineController" in js
    assert "/api/bline/catalog" in js
    assert "/admin/bline/install" in js
    assert "/admin/bline/add" in js
    assert "innerHTML" not in js
    assert "setInterval" not in js


def test_app_js_wires_bline_controller() -> None:
    app_js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "createBLineController" in app_js
    assert "blineController?.bind()" in app_js
    assert "blineController?.start()" in app_js


def test_server_serves_bline_ui_and_script(tmp_path: Path) -> None:
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=24382,
                enabled=True,
                name="Intel Arc Pro B60",
                backend="sycl",
            )
        ]
    )
    cfg.server.admin_token = "test-token"
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    with TestClient(create_app(cfg, config_path=cfg_path)) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert 'id="bline-install"' in index_resp.text
        assert "nxtlvlyt/b-line" in index_resp.text

        script_resp = client.get("/dashboard/bline.js")
        assert script_resp.status_code == 200
        assert "createBLineController" in script_resp.text
