"""Tests for B-Line admin API endpoints and support-bundle safety (PR 5)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from arc_llama.bline_runtime import (
    BLineDownloadResult,
    BLineInstallResult,
    get_bline_catalog_entry,
)
from arc_llama.config import BLineConfig, Config, GPUConfig, ModelConfig, load_config
from arc_llama.server import create_app
from arc_llama.support_bundle import create_support_bundle


def _seeded(tmp_path: Path) -> tuple[Config, Path]:
    cfg_path = tmp_path / "config.toml"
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
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "admin-secret-for-test"
    cfg.save(cfg_path)
    return cfg, cfg_path


class TestBLineAdminApi:
    def test_admin_endpoints_require_auth(self, tmp_path: Path) -> None:
        cfg, cfg_path = _seeded(tmp_path)
        with TestClient(create_app(cfg, config_path=cfg_path)) as client:
            assert client.post("/admin/bline/install", json={"dry_run": True}).status_code in (401, 403)
            assert (
                client.post("/admin/bline/add", json={"catalog_id": "qwen4-35b-a3b-24gb"}).status_code
                in (401, 403)
            )

    def test_admin_install_persists_bline_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg, cfg_path = _seeded(tmp_path)
        monkeypatch.setattr(
            "arc_llama.bline_runtime.install_bline_runtime",
            lambda *a, **k: BLineInstallResult(
                mode="docker",
                image="ghcr.io/nxtlvlyt/b-line:v1.5.12",
                binary="",
                already_installed=False,
                dry_run=False,
                detail="Pulled.",
            ),
        )
        with TestClient(create_app(cfg, config_path=cfg_path)) as client:
            resp = client.post(
                "/admin/bline/install",
                json={"native": False, "set_default": True},
                headers={"Authorization": "Bearer admin-secret-for-test"},
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["mode"] == "docker"
        loaded = load_config(cfg_path)
        assert loaded.bline.mode == "docker"
        assert loaded.bline.image == "ghcr.io/nxtlvlyt/b-line:v1.5.12"

    def test_admin_add_validates_and_registers_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg, cfg_path = _seeded(tmp_path)
        entry = get_bline_catalog_entry("qwen4-35b-a3b-24gb")
        monkeypatch.setattr(
            "arc_llama.bline_runtime.download_bline_model_pack",
            lambda *a, **k: BLineDownloadResult(
                entry=entry,
                model_dir=tmp_path / "m",
                drafter_dir=tmp_path / "d",
                dry_run=bool(k.get("dry_run", False)),
            ),
        )
        hdr = {"Authorization": "Bearer admin-secret-for-test"}
        with TestClient(create_app(cfg, config_path=cfg_path)) as client:
            bad = client.post("/admin/bline/add", json={"catalog_id": "../../etc/passwd"}, headers=hdr)
            assert bad.status_code == 400

            dry = client.post(
                "/admin/bline/add",
                json={"catalog_id": "qwen4-35b-a3b-24gb", "dry_run": True},
                headers=hdr,
            )
            assert dry.status_code == 200
            assert dry.json()["dry_run"] is True
            assert load_config(cfg_path).models == []

            ok = client.post(
                "/admin/bline/add",
                json={"catalog_id": "qwen4-35b-a3b-24gb", "dry_run": False},
                headers=hdr,
            )
            assert ok.status_code == 200, ok.text
            assert ok.json()["model"] == "qwen4-35b-a3b-24gb"
        loaded = load_config(cfg_path)
        assert len(loaded.models) == 1
        assert loaded.models[0].engine == "bline"


def test_support_bundle_redacts_secrets_with_bline_config(tmp_path: Path) -> None:
    cfg, cfg_path = _seeded(tmp_path)
    cfg.bline = BLineConfig(mode="wsl2", wsl_distro="Ubuntu-24.04")
    cfg.models.append(
        ModelConfig(
            name="qwen4-bline",
            path=str(tmp_path / "pack"),
            port=18090,
            gpu_pci_slot="0000:03:00.0",
            engine="bline",
            drafter_path=str(tmp_path / "drafter"),
            bline_preset="qwen4-35b-a3b-24gb",
            env={"XEN_API_KEY": "planted-xen-secret-value"},
        )
    )
    cfg.save(cfg_path)
    out = tmp_path / "bundle.zip"
    create_support_bundle(out, config_path=cfg_path, cfg=cfg, gpus=[])

    with zipfile.ZipFile(out) as zf:
        joined = "\n".join(
            zf.read(name).decode("utf-8", errors="replace") for name in zf.namelist()
        )
    assert "admin-secret-for-test" not in joined
    assert "planted-xen-secret-value" not in joined
