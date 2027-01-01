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
    autostart_dir = state_dir / "autostart"
    autostart_dir.mkdir()
    win_startup = autostart_dir / "ArcLlama-0123456789abcdef.log"
    win_startup.write_text(
        "autostart launched /users/tester/bin\n"
        "token=autostart-secret\n"
        "ready on port 11437\n",
        encoding="utf-8",
    )

    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    output = tmp_path / "bundle.zip"
    doctor = {
        "schema_version": 1,
        "checks": [
            {"name": "config", "status": "ok", "message": "ok"},
            {"name": "cfg_key", "status": "fail", "message": "api_key=[REDACTED] and password: leak"},
        ],
    }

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
        assert "logs/autostart/ArcLlama-0123456789abcdef.log" in names
        assert "doctor.json" in names

        manifest = archive.read("manifest.txt").decode("utf-8")
        assert "logs/" in manifest
        assert "model4.log" in manifest
        assert "startup.log" in manifest
        assert "autostart/ArcLlama-0123456789abcdef.log" in manifest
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

        auto = archive.read("logs/autostart/ArcLlama-0123456789abcdef.log").decode("utf-8")
        assert "autostart-secret" not in auto
        assert "/users/tester" not in auto
        assert "ready on port 11437" in auto

        doc = json.loads(archive.read("doctor.json").decode("utf-8"))
        assert doc["schema_version"] == 1
        assert "leak" not in doc["checks"][1]["message"]
        assert "[REDACTED]" in doc["checks"][1]["message"]


def test_clean_log_text_runs_linearly_on_long_lines_and_keeps_numeric_slot_counts() -> None:
    import time

    from arc_llama.issue_report import clean_log_text

    long_slot = "slot update_slots " * 7000 + "x"
    long_eval = "prompt eval " * 10000 + "x"
    t0 = time.monotonic()
    clean_log_text(long_slot)
    clean_log_text(long_eval)
    assert time.monotonic() - t0 < 1.0

    sample = (
        "slot update_slots: id 0 | task 0 | cached prompt: 42 tokens\n"
        "slot update_slots: id 0 | task 0 | tokens: 42\n"
        "slot update_slots: id 0 | task 0 | tokens: [15496, 995, 198]\n"
        "slot update_slots: id 0 | prompt: 1234, secret text\n"
        "slot update_slots: id 0 | prompt: secret user question\n"
        "prompt eval: text: secret eval text\n"
    )
    cleaned = clean_log_text(sample)
    assert "cached prompt: 42 tokens" in cleaned
    assert "tokens: 42" in cleaned
    assert "15496" not in cleaned
    assert "secret text" not in cleaned
    assert "secret user question" not in cleaned
    assert "secret eval text" not in cleaned


def test_support_bundle_truncates_oversized_log_to_tail(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    big_log = state_dir / "huge.log"
    content = ("old café line\n" * 50) + "FINAL ERROR LINE\n"
    big_log.write_text(content, encoding="utf-8")
    raw = content.encode("utf-8")
    # Slice strictly inside the 2-byte UTF-8 sequence for 'é' (0xC3 0xA9).
    cut = raw.rfind(b"\xa9")
    max_bytes = len(raw) - cut
    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    output = tmp_path / "tail.zip"

    create_support_bundle(
        output,
        config_path=tmp_path / "missing.toml",
        cfg=cfg,
        gpus=[],
        max_log_bytes=max_bytes,
    )

    with zipfile.ZipFile(output) as archive:
        text = archive.read("logs/huge.log").decode("utf-8")
        assert f"[truncated to last {max_bytes} bytes]" in text
        assert "FINAL ERROR LINE" in text
        assert "\ufffd" not in text


def test_support_bundle_autostart_fallback_symlinks_collisions_and_zero_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    import arc_llama.config as config_mod

    default_state = tmp_path / "default-state"
    default_auto = default_state / "autostart"
    default_auto.mkdir(parents=True)
    (default_auto / "ArcLlama-default.log").write_text("default auto ready\n", encoding="utf-8")
    monkeypatch.setattr(config_mod, "default_state_dir", lambda: default_state)

    # Fallback works even when cfg is None (missing/broken config).
    none_zip = tmp_path / "none-cfg.zip"
    create_support_bundle(none_zip, config_path=tmp_path / "missing.toml", cfg=None, gpus=[])
    with zipfile.ZipFile(none_zip) as archive:
        assert "logs/autostart/ArcLlama-default.log" in archive.namelist()

    # Cross-directory fallback when cfg.paths.state_dir differs from default_state_dir().
    custom_state = tmp_path / "custom-state"
    custom_state.mkdir()
    (custom_state / "startup.log").write_text("root startup\n", encoding="utf-8")
    custom_zip = tmp_path / "custom.zip"
    create_support_bundle(
        custom_zip,
        config_path=tmp_path / "missing.toml",
        cfg=Config(paths=PathsConfig(state_dir=str(custom_state))),
        gpus=[],
    )
    with zipfile.ZipFile(custom_zip) as archive:
        assert "logs/startup.log" in archive.namelist()
        assert "logs/autostart/ArcLlama-default.log" in archive.namelist()

    # Explicit log_dir suppresses default autostart and preserves duplicate basenames.
    explicit = tmp_path / "autostart"
    explicit.mkdir()
    (explicit / "startup.log").write_text("explicit startup\n", encoding="utf-8")
    nested_auto = explicit / "autostart"
    nested_auto.mkdir()
    (nested_auto / "startup.log").write_text("nested autostart\n", encoding="utf-8")
    explicit_zip = tmp_path / "explicit.zip"
    create_support_bundle(
        explicit_zip,
        config_path=tmp_path / "missing.toml",
        cfg=Config(paths=PathsConfig(state_dir=str(custom_state))),
        gpus=[],
        log_dir=explicit,
    )
    with zipfile.ZipFile(explicit_zip) as archive:
        names = set(archive.namelist())
        assert "logs/startup.log" in names
        assert "logs/autostart/startup.log" in names
        assert "logs/autostart/ArcLlama-default.log" not in names

    # Symlinked autostart/ directory is ignored.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.log").write_text("do not bundle\n", encoding="utf-8")
    sym_state = tmp_path / "sym-state"
    sym_state.mkdir()
    (sym_state / "autostart").symlink_to(outside, target_is_directory=True)
    sym_zip = tmp_path / "sym.zip"
    create_support_bundle(
        sym_zip,
        config_path=tmp_path / "missing.toml",
        cfg=Config(paths=PathsConfig(state_dir=str(sym_state))),
        gpus=[],
        log_dir=sym_state,
    )
    with zipfile.ZipFile(sym_zip) as archive:
        assert not any(n.startswith("logs/") for n in archive.namelist())
        manifest = archive.read("manifest.txt").decode("utf-8")
        assert "logs/ (none found)" in manifest
        assert "no log files found" in manifest

    # max_log_bytes <= 0 emits no log entries.
    zero_zip = tmp_path / "zero.zip"
    create_support_bundle(
        zero_zip,
        config_path=tmp_path / "missing.toml",
        cfg=Config(paths=PathsConfig(state_dir=str(custom_state))),
        gpus=[],
        log_dir=custom_state,
        max_log_bytes=0,
    )
    with zipfile.ZipFile(zero_zip) as archive:
        assert not any(n.startswith("logs/") for n in archive.namelist())
        assert "logs/ (none found)" in archive.read("manifest.txt").decode("utf-8")


def test_support_bundle_cli_twice_uses_dated_non_colliding_names(
    tmp_path: Path, monkeypatch
) -> None:
    import datetime as dt_mod

    import arc_llama.cli as cli_mod

    class _FrozenDT(dt_mod.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 1, 12, 0, 0, tzinfo=tz or dt_mod.timezone.utc)

    config_path = tmp_path / "config.toml"
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cfg = Config(paths=PathsConfig(state_dir=str(state_dir)))
    cfg.save(config_path)
    (state_dir / "demo.log").write_text("demo log ready\n", encoding="utf-8")

    monkeypatch.setattr(dt_mod, "datetime", _FrozenDT)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda **_: [])
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    r1 = runner.invoke(cli, ["--config", str(config_path), "support-bundle"])
    r2 = runner.invoke(cli, ["--config", str(config_path), "support-bundle"])

    assert r1.exit_code == 0, r1.output
    assert r2.exit_code == 0, r2.output
    zips = sorted(tmp_path.glob("arc-llama-support-bundle-*.zip"))
    assert {p.name for p in zips} == {
        "arc-llama-support-bundle-20270101-120000.zip",
        "arc-llama-support-bundle-20270101-120000-2.zip",
    }
    assert "arc-llama-support-bundle-20270101-120000.zip" in r1.output.replace("\n", "")
    assert "arc-llama-support-bundle-20270101-120000-2.zip" in r2.output.replace("\n", "")
    with zipfile.ZipFile(zips[0]) as archive:
        assert "doctor.json" in archive.namelist()
        assert "logs/demo.log" in archive.namelist()
