"""Unit, CLI, and API tests for B-Line catalog downloader and registration (PR 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama.bline_runtime import (
    BLineDownloadResult,
    BLineInstallError,
    download_bline_model_pack,
    get_bline_catalog_entry,
    register_bline_model,
)
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, load_config
from arc_llama.server import create_app


def _seeded_config(tmp_path: Path, vram_mb: int = 24382) -> tuple[Config, Path]:
    cfg_path = tmp_path / "config.toml"
    cfg = Config(
        gpus=[
            GPUConfig(
                pci_slot="0000:03:00.0",
                sycl_index=0,
                arch="battlemage",
                vram_mb=vram_mb,
                enabled=True,
                name="Intel Arc Pro B60",
                backend="sycl",
            )
        ]
    )
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "test-token"
    cfg.save(cfg_path)
    return cfg, cfg_path


class TestBLineCatalogDownloader:
    def test_get_entry_known_and_unknown(self) -> None:
        entry = get_bline_catalog_entry("qwen4-35b-a3b-24gb")
        assert entry.preset == "qwen4-35b-a3b-24gb"
        with pytest.raises(BLineInstallError, match="Unknown B-Line catalog model"):
            get_bline_catalog_entry("does-not-exist")

    def test_download_distinct_model_and_drafter_repos(self, tmp_path: Path) -> None:
        cfg, _ = _seeded_config(tmp_path)
        calls: list[tuple[str, str]] = []

        def fake_dl(*, repo_id: str, local_dir: str, token: str | None = None) -> str:
            calls.append((repo_id, local_dir))
            return local_dir

        res = download_bline_model_pack(
            cfg,
            "qwen4-35b-a3b-24gb",
            dest_root=tmp_path / "pack",
            snapshot_download=fake_dl,
        )
        assert res.dry_run is False
        assert res.model_dir == tmp_path / "pack" / "qwen4-35b-a3b-w4"
        assert res.drafter_dir == tmp_path / "pack" / "drafter"
        assert len(calls) == 2
        assert calls[0][0] == "nxtlvltech/Qwen4-35B-A3B-B-Line-int4"
        assert calls[1][0] == "nxtlvltech/DBlaze-FT-Qwen4-35B-A3B"

    def test_download_shared_repo_only_once(self, tmp_path: Path) -> None:
        cfg, _ = _seeded_config(tmp_path, vram_mb=12288)
        calls: list[str] = []

        def fake_dl(*, repo_id: str, local_dir: str, token: str | None = None) -> str:
            calls.append(repo_id)
            return local_dir

        res = download_bline_model_pack(
            cfg,
            "bline-mini-b580",
            dest_root=tmp_path / "mini",
            snapshot_download=fake_dl,
        )
        assert len(calls) == 1
        assert res.drafter_dir == res.model_dir

    def test_download_dry_run_creates_no_dirs(self, tmp_path: Path) -> None:
        cfg, _ = _seeded_config(tmp_path)
        target = tmp_path / "never-created"
        res = download_bline_model_pack(cfg, "qwen4-35b-a3b-24gb", dest_root=target, dry_run=True)
        assert res.dry_run is True
        assert not target.exists()

    def test_download_wraps_errors(self, tmp_path: Path) -> None:
        cfg, _ = _seeded_config(tmp_path)

        def boom(**kwargs: Any) -> str:
            raise RuntimeError("hf 503")

        with pytest.raises(BLineInstallError, match="hf 503"):
            download_bline_model_pack(
                cfg,
                "qwen4-35b-a3b-24gb",
                dest_root=tmp_path / "pack",
                snapshot_download=boom,
            )

    def test_register_replaces_existing_entry_and_assigns_port(self, tmp_path: Path) -> None:
        cfg, _ = _seeded_config(tmp_path)
        m1 = register_bline_model(
            cfg,
            name="qwen4-bline",
            model_dir=tmp_path / "m1",
            drafter_dir=tmp_path / "d1",
            gpu=cfg.gpus[0],
            preset="qwen4-35b-a3b-24gb",
        )
        assert m1.engine == "bline"
        assert m1.port == 18081
        m2 = register_bline_model(
            cfg,
            name="qwen4-bline",
            model_dir=tmp_path / "m2",
            drafter_dir=tmp_path / "d2",
            gpu=cfg.gpus[0],
            preset="qwen4-35b-a3b-24gb",
        )
        assert len(cfg.models) == 1
        assert m2.port == 18081
        assert m2.path == str(tmp_path / "m2")


class TestBLineAddCli:
    def test_add_catalog_dry_run_leaves_config_unchanged(self, tmp_path: Path) -> None:
        _, cfg_path = _seeded_config(tmp_path)
        before = cfg_path.read_text(encoding="utf-8")
        res = CliRunner().invoke(
            cli,
            ["-c", str(cfg_path), "add", "qwen4-35b-a3b-24gb", "--engine", "bline", "--dry-run"],
        )
        assert res.exit_code == 0, res.output
        assert "Dry run" in res.output
        assert cfg_path.read_text(encoding="utf-8") == before

    def test_add_catalog_registers_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, cfg_path = _seeded_config(tmp_path)
        entry = get_bline_catalog_entry("qwen4-35b-a3b-24gb")
        model_dir = tmp_path / "dl" / "model"
        drafter_dir = tmp_path / "dl" / "drafter"
        monkeypatch.setattr(
            "arc_llama.bline_runtime.download_bline_model_pack",
            lambda *a, **k: BLineDownloadResult(
                entry=entry,
                model_dir=model_dir,
                drafter_dir=drafter_dir,
                dry_run=False,
            ),
        )
        res = CliRunner().invoke(
            cli,
            ["-c", str(cfg_path), "add", "qwen4-35b-a3b-24gb", "--engine", "bline"],
        )
        assert res.exit_code == 0, res.output
        loaded = load_config(cfg_path)
        assert len(loaded.models) == 1
        m = loaded.models[0]
        assert m.engine == "bline"
        assert m.drafter_path == str(drafter_dir)
        assert m.bline_preset == "qwen4-35b-a3b-24gb"

    def test_add_local_dir_with_drafter(self, tmp_path: Path) -> None:
        _, cfg_path = _seeded_config(tmp_path)
        local_model = tmp_path / "local-pack"
        local_model.mkdir()
        local_drafter = tmp_path / "local-drafter"
        local_drafter.mkdir()
        res = CliRunner().invoke(
            cli,
            [
                "-c",
                str(cfg_path),
                "add",
                str(local_model),
                "--engine",
                "bline",
                "--drafter",
                str(local_drafter),
                "--preset",
                "custom-24gb",
                "--name",
                "my-bline",
            ],
        )
        assert res.exit_code == 0, res.output
        m = load_config(cfg_path).models[0]
        assert m.name == "my-bline"
        assert m.engine == "bline"
        assert m.drafter_path == str(local_drafter)
        assert m.bline_preset == "custom-24gb"


def test_api_bline_catalog_reports_vram_fit(tmp_path: Path) -> None:
    cfg, _ = _seeded_config(tmp_path, vram_mb=24382)
    app = create_app(cfg)
    client = TestClient(app)
    resp = client.get("/api/bline/catalog")
    assert resp.status_code == 200
    data = resp.json()
    assert data["author"] == "nxtlvltech"
    assert data["upstream_repo"] == "https://github.com/nxtlvlyt/b-line"
    assert data["license"] == "Apache-2.0"
    assert "Xenithium" in data["attribution"]
    assert "preflight" in data
    by_id = {m["id"]: m for m in data["models"]}
    assert by_id["bline-mini-b580"]["fits"] is True
    assert by_id["qwen4-35b-a3b-24gb"]["fits"] is True
    assert by_id["muse-glimmer-1.5-30b"]["fits"] is False
