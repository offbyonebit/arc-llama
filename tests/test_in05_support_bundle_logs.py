"""Tests for IN05: support bundle includes redacted log tails, startup.log, doctor.json, and dated filenames."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from click.testing import CliRunner

from arc_llama.cli import cli
from arc_llama.config import Config, PathsConfig
from arc_llama.issue_report import redact
from arc_llama.support_bundle import create_support_bundle


def test_arc_key_regex_does_not_over_redact_arc_llama_names() -> None:
    text = (
        "bundle=arc-llama-support-bundle-20270101-120000.zip "
        "mod=arc_llama_server_internal_name "
        "secret1=arc_abc_defghijklmnopqrstuvwxyz1234567890 "
        "secret2=arc-upstream-supersecretkey1234567890 "
        "secret3=sk-1234567890abcdefghijklmnop"
    )
    cleaned = redact(text)
    assert "arc-llama-support-bundle-20270101-120000.zip" in cleaned
    assert "arc_llama_server_internal_name" in cleaned
    assert "arc_abc_defghijklmnopqrstuvwxyz1234567890" not in cleaned
    assert "arc-upstream-supersecretkey1234567890" not in cleaned
    assert "sk-1234567890abcdefghijklmnop" not in cleaned


def test_support_bundle_includes_newest_logs_startup_log_doctor_and_scrubs_secrets_and_chat(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/users/tester")))
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    config_path = tmp_path / "config.toml"
    config_path.write_text('[server]\nadmin_token = "adm-secret"\n', encoding="utf-8")

    # Four model logs: only the newest 3 plus startup.log should be included.
    for idx in range(1, 5):
        log_file = state_dir / f"model{idx}.log"
        log_file.write_text(
            f"loading /users/tester/models/m{idx}.gguf\n"
            f"Authorization: Bearer tok-{idx}-secret\n"
            f"hf_token = hf_abcdefghijklmnopqrstuvwxyz\n"
            f"key = arc_abc_defghijklmnopqrstuvwxyz1234567890\n"
            f"api_key=plainsecretvalue\n"
            '{"messages": [{"role": "user", "content": "PRIVATE PROMPT TEXT"}]}\n'
            'request: {"prompt": "ANOTHER SECRET QUESTION"}\n'
            "user: TELL NO ONE THIS MESSAGE\n"
            "prompt eval time = 123.45 ms / 100 tokens\n"
            "GPU device: Intel Arc Pro B60\n",
            encoding="utf-8",
        )
        os.utime(log_file, (1_700_000_000 + idx * 10, 1_700_000_000 + idx * 10))

    startup_log = state_dir / "startup.log"
    startup_log.write_text("starting on /users/tester/app\nstartup complete\n", encoding="utf-8")

    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    output = tmp_path / "bundle.zip"
    doctor = {"schema_version": 1, "checks": [{"name": "config", "status": "ok", "message": "ok"}]}

    create_support_bundle(
        output,
        config_path=config_path,
        cfg=cfg,
        gpus=[],
        doctor_report=doctor,
    )

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert "logs/model4.log" in names
        assert "logs/model3.log" in names
        assert "logs/model2.log" in names
        assert "logs/model1.log" not in names
        assert "logs/startup.log" in names
        assert "doctor.json" in names

        manifest = archive.read("manifest.txt").decode("utf-8")
        assert "logs/" in manifest
        assert "model4.log" in manifest
        assert "startup.log" in manifest
        assert "doctor.json" in manifest

        m4 = archive.read("logs/model4.log").decode("utf-8")
        assert "GPU device: Intel Arc Pro B60" in m4
        assert "prompt eval time = 123.45 ms / 100 tokens" in m4
        assert "[chat content omitted]" in m4
        assert "/users/tester" not in m4
        assert "$HOME/models/m4.gguf" in m4
        for leak in (
            "tok-4-secret",
            "hf_abcdefghijklmnopqrstuvwxyz",
            "arc_abc_defghijklmnopqrstuvwxyz1234567890",
            "plainsecretvalue",
            "PRIVATE PROMPT TEXT",
            "ANOTHER SECRET QUESTION",
            "TELL NO ONE THIS MESSAGE",
        ):
            assert leak not in m4

        doc = json.loads(archive.read("doctor.json").decode("utf-8"))
        assert doc["schema_version"] == 1


def test_support_bundle_truncates_oversized_log_to_tail(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    big_log = state_dir / "huge.log"
    big_log.write_text(("old diagnostic line\n" * 50) + "FINAL ERROR LINE\n", encoding="utf-8")
    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    output = tmp_path / "tail.zip"

    create_support_bundle(
        output,
        config_path=tmp_path / "missing.toml",
        cfg=cfg,
        gpus=[],
        max_log_bytes=120,
    )

    with zipfile.ZipFile(output) as archive:
        text = archive.read("logs/huge.log").decode("utf-8")
        assert "[truncated to last 120 bytes]" in text
        assert "FINAL ERROR LINE" in text
        assert len(text) < 200


def test_support_bundle_cli_twice_uses_dated_non_colliding_names(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.cli as cli_mod

    config_path = tmp_path / "config.toml"
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    cfg.save(config_path)
    (state_dir / "demo.log").write_text("demo log ready\n", encoding="utf-8")

    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    r1 = runner.invoke(cli, ["--config", str(config_path), "support-bundle"])
    r2 = runner.invoke(cli, ["--config", str(config_path), "support-bundle"])

    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0, r2.output
    zips = sorted(tmp_path.glob("arc-llama-support-bundle-*.zip"))
    assert len(zips) == 2
    assert zips[0].name != zips[1].name
    with zipfile.ZipFile(zips[0]) as archive:
        assert "doctor.json" in archive.namelist()
        assert "logs/demo.log" in archive.namelist()
