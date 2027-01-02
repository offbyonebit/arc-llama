"""Tests for BL17: B-Line diagnostics, exact-value key redaction, address scrubbing, and issue routing."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from urllib.parse import parse_qs, quote, urlsplit

import httpx
import pytest
from click.testing import CliRunner

from arc_llama.bline_runtime import BLINE_RELEASES
from arc_llama.bline_support import (
    ARC_LLAMA_ISSUE_URL,
    BLINE_ISSUE_URL,
    collect_bline_secrets,
    run_bline_doctor,
)
from arc_llama.cli import cli
from arc_llama.cli_diagnostics import _doctor_json
from arc_llama.config import BLineConfig, Config, GPUConfig, ModelConfig, PathsConfig
from arc_llama.issue_report import build_report_link, collect_context, redact
from arc_llama.platform_checks import DoctorReport
from arc_llama.support_bundle import _model_text, create_support_bundle

PINNED_IMAGE = BLINE_RELEASES[0].image
PINNED_VERSION = BLINE_RELEASES[0].version
SLOT = "0000:03:00.0"

# Two distinct key shapes: URL-safe base64 token (arc-llama's bline-keys/*.key) and
# plain hex / arbitrary string (B-Line's api.key and copies.env XEN_API_KEY).
SHAPE1_KEY = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789-_xyZ"
SHAPE2_KEY = "deadbeef0123456789abcdef9876543210fedcba"
SHAPE2_ENV_KEY = "xkey_99887766554433221100zzyyxx"
LIVE_PLAN_TOKEN = "livePlanTok_0987654321zyxwvutsrqponmlkjihg"


def _query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}


def _make_bline_cfg(
    tmp_path: Path,
    *,
    state_dir: Path | None = None,
    model_dir: Path | None = None,
    include_llama: bool = False,
) -> Config:
    eff_state = state_dir or (tmp_path / "state")
    eff_state.mkdir(parents=True, exist_ok=True)
    eff_model = model_dir or (tmp_path / "qwen4-dir")
    eff_model.mkdir(parents=True, exist_ok=True)
    drafter_dir = tmp_path / "drafter-dir"
    drafter_dir.mkdir(parents=True, exist_ok=True)
    models = [
        ModelConfig(
            name="qwen4-bline",
            path=str(eff_model),
            drafter_path=str(drafter_dir),
            port=18990,
            gpu_pci_slot=SLOT,
            engine="bline",
            bline_preset="qwen4-35b-a3b-24gb",
        )
    ]
    if include_llama:
        gguf = tmp_path / "llama.gguf"
        gguf.write_bytes(b"GGUF" + bytes(32))
        models.append(
            ModelConfig(
                name="local-llama",
                path=str(gguf),
                port=18080,
                gpu_pci_slot=SLOT,
                engine="llama_cpp",
            )
        )
    return Config(
        paths=PathsConfig(state_dir=str(eff_state), models_dir=str(tmp_path / "models")),
        gpus=[
            GPUConfig(
                pci_slot=SLOT,
                sycl_index=0,
                arch="battlemage",
                name="Intel Arc Pro B60",
                vram_mb=24576,
                backend="vulkan",
            )
        ],
        bline=BLineConfig(image=PINNED_IMAGE),
        models=models,
    )


def _write_planted_secrets_and_logs(
    *,
    state_dir: Path,
    bline_home: Path,
    home_path: str,
) -> None:
    keys_dir = state_dir / "bline-keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    (keys_dir / "arc-llama-bline-qwen4-bline-18990-abcd1234.key").write_text(
        SHAPE1_KEY + "\n", encoding="utf-8"
    )
    (state_dir / "bline-capabilities.json").write_text(
        json.dumps(
            {
                "qwen4-bline": {
                    "preset": "qwen4-35b-a3b-24gb",
                    "image": PINNED_IMAGE,
                    "build": "bline-v1.5.12-gabc1234",
                    "input_modalities": ["text"],
                }
            }
        ),
        encoding="utf-8",
    )

    alt_home = home_path.replace("/", "\\") if "/" in home_path else home_path.replace("\\", "/")
    bline_home.mkdir(parents=True, exist_ok=True)
    (bline_home / "api.key").write_text(SHAPE2_KEY + "\n", encoding="utf-8")
    (bline_home / "copies.env").write_text(
        f'XEN_API_KEY="{SHAPE2_ENV_KEY}"\nXEN_PORT=18990\n', encoding="utf-8"
    )
    (bline_home / "copy1.log").write_text(
        f"started copy1 from {home_path}/bline\n"
        f"alt path {alt_home}\\bline\\model\n"
        f"bare key1={SHAPE1_KEY} bare key2 {SHAPE2_KEY} env {SHAPE2_ENV_KEY}\n"
        f"encoded={quote(SHAPE1_KEY, safe='')}\n"
        "listening peer=192.168.1.42 ipv6=fe80::1a2b:3c4d bracket=[2001:db8::42]:11435\n"
        "host=b60-box.local tail=node.tail12.ts.net mail=sam@private.example\n"
        '{"messages": [{"role": "user", "content": "SECRET COPY1 PROMPT"}]}\n'
        "user: DO NOT SHARE THIS CHAT\n"
        "copy1 ready on 127.0.0.1 driver 32.0.101.8735 pci 0000:03:00.0\n",
        encoding="utf-8",
    )
    (bline_home / "supervisor.log").write_text(
        f"supervisor monitoring {SHAPE2_KEY} at 10.0.0.5\n"
        f"home={home_path}/work\n"
        "supervisor healthy\n",
        encoding="utf-8",
    )
    (state_dir / "qwen4-bline.log").write_text(
        f"docker run bline token {SHAPE1_KEY}\n"
        f"secondary {SHAPE2_ENV_KEY}\n"
        "bline launch complete\n",
        encoding="utf-8",
    )


def _assert_no_leaks(text: str, *, home_path: str, extra: tuple[str, ...] = ()) -> None:
    alt_home = home_path.replace("/", "\\") if "/" in home_path else home_path.replace("\\", "/")
    for secret in (
        SHAPE1_KEY,
        quote(SHAPE1_KEY, safe=""),
        SHAPE2_KEY,
        SHAPE2_ENV_KEY,
        home_path,
        alt_home,
        "192.168.1.42",
        "10.0.0.5",
        "fe80::1a2b:3c4d",
        "2001:db8::42",
        "b60-box.local",
        "node.tail12.ts.net",
        "sam@private.example",
        "SECRET COPY1 PROMPT",
        "DO NOT SHARE THIS CHAT",
        "DOCTOR SECRET PROMPT",
        "PARENT_ADMIN_SECRET",
        "PARENT_HF_SECRET",
        *extra,
    ):
        assert secret not in text, f"leaked {secret!r} in:\n{text}"


def test_support_bundle_with_bline_home_redacts_both_key_shapes_and_includes_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = str(tmp_path / "private-user-home")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path(fake_home)))
    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "PARENT_ADMIN_SECRET")
    monkeypatch.setenv("HF_TOKEN", "PARENT_HF_SECRET")

    state_dir = tmp_path / "state"
    bline_home = tmp_path / "fake-bline-home"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir, include_llama=True)
    _write_planted_secrets_and_logs(state_dir=state_dir, bline_home=bline_home, home_path=fake_home)

    # Create 4 newer llama.cpp logs; qwen4-bline.log must still be bundled.
    os.utime(state_dir / "qwen4-bline.log", (1_700_000_000, 1_700_000_000))
    for idx in range(1, 5):
        p = state_dir / f"other-{idx}.log"
        p.write_text(f"other model {idx}\n", encoding="utf-8")
        os.utime(p, (1_700_000_100 + idx * 10, 1_700_000_100 + idx * 10))

    seen_env: dict[str, str] = {}

    def fake_runner(argv: list[str], *, env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
        seen_env.update(env)
        assert argv[-2:] == ["doctor", "--json"]
        assert timeout > 0
        payload = {
            "ok": True,
            "build": "bline-v1.5.12-gabc1234",
            "hostname": "b60-box.local",
            "ip_address": "192.168.1.42",
            "bind_host": "127.0.0.1",
            "prompt": "DOCTOR SECRET PROMPT",
            "nested": {
                "api_key": SHAPE2_KEY,
                "note": f"seen {SHAPE1_KEY} and {SHAPE2_ENV_KEY} under {fake_home}/bline from sam@private.example",
                "prompt_tokens": 42,
            },
        }
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(payload), stderr="")

    scripts_dir = bline_home / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "bline-ctl.sh").write_text("#!/usr/bin/env bash\necho '{}'\n", encoding="utf-8")

    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out = tmp_path / "bline-bundle.zip"
    create_support_bundle(
        out,
        config_path=cfg_path,
        cfg=cfg,
        gpus=[],
        bline_home=bline_home,
        bline_doctor_runner=fake_runner,
    )

    assert "ARC_LLAMA_ADMIN_TOKEN" not in seen_env
    assert "HF_TOKEN" not in seen_env
    assert seen_env["BLINE_HOME"] == str(bline_home)

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert {
            "manifest.txt",
            "bline/summary.txt",
            "bline/copy1.log",
            "bline/supervisor.log",
            "bline/doctor.json",
            "logs/qwen4-bline.log",
        } <= names
        for member in sorted(names):
            body = archive.read(member).decode("utf-8")
            _assert_no_leaks(body, home_path=fake_home)

        summary = archive.read("bline/summary.txt").decode("utf-8")
        assert PINNED_IMAGE in summary
        assert PINNED_VERSION in summary
        assert "bline-v1.5.12-gabc1234" in summary
        assert BLINE_ISSUE_URL in summary
        assert ARC_LLAMA_ISSUE_URL in summary

        manifest = archive.read("manifest.txt").decode("utf-8")
        assert "bline/" in manifest
        assert "bline/copy1.log" in manifest
        assert "bline/supervisor.log" in manifest
        assert "bline/doctor.json" in manifest

        copy1 = archive.read("bline/copy1.log").decode("utf-8")
        assert "copy1 ready on 127.0.0.1 driver 32.0.101.8735 pci 0000:03:00.0" in copy1
        assert "[chat content omitted]" in copy1
        assert "$HOME/bline" in copy1

        doc = json.loads(archive.read("bline/doctor.json").decode("utf-8"))
        assert doc["hostname"] == "[REDACTED]"
        assert doc["ip_address"] == "[REDACTED]"
        assert doc["bind_host"] == "127.0.0.1"
        assert doc["prompt"] == "[chat content omitted]"
        assert doc["nested"]["api_key"] == "[REDACTED]"
        assert doc["nested"]["prompt_tokens"] == 42


@pytest.mark.skipif(sys.platform == "win32", reason="bline-ctl.sh is a POSIX bash script")
def test_run_bline_doctor_executes_real_bash_with_minimal_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARC_LLAMA_ADMIN_TOKEN", "PARENT_ADMIN_SECRET")
    monkeypatch.setenv("HF_TOKEN", "PARENT_HF_SECRET")
    monkeypatch.setenv("XEN_API_KEY", SHAPE2_ENV_KEY)

    bline_home = tmp_path / "bline-home"
    scripts_dir = bline_home / "scripts"
    scripts_dir.mkdir(parents=True)
    ctl = scripts_dir / "bline-ctl.sh"
    ctl.write_text(
        "#!/usr/bin/env bash\n"
        'echo "{\\"args\\":\\"$*\\",\\"has_admin\\":\\"${ARC_LLAMA_ADMIN_TOKEN:+yes}\\",'
        '\\"has_hf\\":\\"${HF_TOKEN:+yes}\\",\\"has_xen\\":\\"${XEN_API_KEY:+yes}\\",'
        f'\\"bline_home\\":\\"$BLINE_HOME\\",\\"note\\":\\"leaked {SHAPE2_ENV_KEY}\\"}}"\n',
        encoding="utf-8",
    )
    ctl.chmod(ctl.stat().st_mode | stat.S_IXUSR)

    status, parsed, text = run_bline_doctor(bline_home, extra_secrets=[SHAPE2_ENV_KEY])
    assert status == "ok", text
    assert parsed is not None
    assert parsed["args"] == "doctor --json"
    assert parsed["has_admin"] == ""
    assert parsed["has_hf"] == ""
    assert parsed["has_xen"] == ""
    assert SHAPE2_ENV_KEY not in json.dumps(parsed)


def test_support_bundle_without_bline_home_lists_missing_items_and_keeps_working(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir)
    keys_dir = state_dir / "bline-keys"
    keys_dir.mkdir()
    (keys_dir / "container.key").write_text(SHAPE1_KEY, encoding="utf-8")
    (state_dir / "qwen4-bline.log").write_text(f"launch token={SHAPE1_KEY}\nready\n", encoding="utf-8")

    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out = tmp_path / "docker-only.zip"
    create_support_bundle(out, config_path=cfg_path, cfg=cfg, gpus=[])

    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        assert "bline/summary.txt" in names
        assert "bline/copy1.log" not in names
        assert "bline/supervisor.log" not in names
        assert "bline/doctor.json" not in names
        assert "logs/qwen4-bline.log" in names

        summary = archive.read("bline/summary.txt").decode("utf-8")
        assert PINNED_IMAGE in summary
        assert "copy1.log" in summary
        assert "supervisor.log" in summary
        assert "bline-ctl.sh doctor --json" in summary
        assert "Missing B-Line items:" in summary
        assert "not recorded yet" in summary
        assert SHAPE1_KEY not in summary

        model_log = archive.read("logs/qwen4-bline.log").decode("utf-8")
        assert SHAPE1_KEY not in model_log
        assert "ready" in model_log

        manifest = archive.read("manifest.txt").decode("utf-8")
        assert "missing:" in manifest
        assert "copy1.log" in manifest


def test_support_bundle_separates_state_dir_from_custom_log_dir(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    custom_logs = tmp_path / "logs"
    custom_logs.mkdir()
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir)
    keys_dir = state_dir / "bline-keys"
    keys_dir.mkdir(parents=True)
    (keys_dir / "container.key").write_text(SHAPE1_KEY, encoding="utf-8")
    (state_dir / "bline-capabilities.json").write_text(
        json.dumps({"qwen4-bline": {"image": PINNED_IMAGE, "build": "bline-build-from-state"}}),
        encoding="utf-8",
    )
    (custom_logs / "qwen4-bline.log").write_text(f"bare={SHAPE1_KEY}\nready\n", encoding="utf-8")

    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out = tmp_path / "split-dirs.zip"
    create_support_bundle(out, config_path=cfg_path, cfg=cfg, gpus=[], log_dir=custom_logs)

    with zipfile.ZipFile(out) as archive:
        summary = archive.read("bline/summary.txt").decode("utf-8")
        assert "bline-build-from-state" in summary
        log_body = archive.read("logs/qwen4-bline.log").decode("utf-8")
        assert SHAPE1_KEY not in log_body
        assert "ready" in log_body


def test_bline_doctor_failures_timeout_and_non_json(tmp_path: Path) -> None:
    bline_home = tmp_path / "home"
    bline_home.mkdir()
    ctl = bline_home / "bline-ctl.sh"
    ctl.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    def fail_non_json(argv: list[str], **_k: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv, 2, stdout="", stderr=f"boom {SHAPE2_KEY} 192.168.1.42"
        )

    status, parsed, text = run_bline_doctor(
        bline_home, extra_secrets=[SHAPE2_KEY], runner=fail_non_json
    )
    assert status == "error (exit 2)"
    assert parsed is None
    assert SHAPE2_KEY not in text
    assert "192.168.1.42" not in text
    assert "boom" in text

    def timed_out(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 1))

    status_t, parsed_t, text_t = run_bline_doctor(bline_home, runner=timed_out, timeout=1.0)
    assert status_t == "timeout"
    assert parsed_t is None
    assert "timed out" in text_t


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks require privileges on Windows")
def test_bline_diagnostics_ignores_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "copy1.log").write_text("SHOULD NOT READ\n", encoding="utf-8")
    (outside / "bline-ctl.sh").write_text("#!/usr/bin/env bash\necho '{}'\n", encoding="utf-8")

    symlink_home = tmp_path / "sym-home"
    symlink_home.symlink_to(outside, target_is_directory=True)
    cfg = _make_bline_cfg(tmp_path)
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out1 = tmp_path / "sym1.zip"
    create_support_bundle(out1, config_path=cfg_path, cfg=cfg, gpus=[], bline_home=symlink_home)
    with zipfile.ZipFile(out1) as archive:
        assert "bline/copy1.log" not in archive.namelist()
        assert "symlink ignored" in archive.read("bline/summary.txt").decode("utf-8")

    real_home = tmp_path / "real-home"
    real_home.mkdir()
    (real_home / "copy1.log").symlink_to(outside / "copy1.log")
    (real_home / "bline-ctl.sh").symlink_to(outside / "bline-ctl.sh")
    out2 = tmp_path / "sym2.zip"
    create_support_bundle(out2, config_path=cfg_path, cfg=cfg, gpus=[], bline_home=real_home)
    with zipfile.ZipFile(out2) as archive:
        assert "bline/copy1.log" not in archive.namelist()
        assert "bline/doctor.json" not in archive.namelist()
        all_text = "".join(archive.read(n).decode("utf-8") for n in archive.namelist())
        assert "SHOULD NOT READ" not in all_text


def test_redaction_precision_for_keys_addresses_and_benign_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: PureWindowsPath("C:/Users/SamPrivate")))
    monkeypatch.setattr(sys, "platform", "win32")

    sample = (
        r"win1=C:\Users\SamPrivate\bline\model win2=C:\\Users\\SamPrivate\\bline\\model" + "\n"
        f"XEN_API_KEY={SHAPE2_ENV_KEY}\n"
        f'"XEN_API_KEY": "{SHAPE2_KEY}",\n'
        f"bare={SHAPE1_KEY} urlenc={quote(SHAPE1_KEY, safe='')}\n"
        "cli --api-key supersecretcli --api-key-file /run/xen/api-key\n"
        "api_key=[REDACTED]\n"
        "bos_token=1 eos_token=151645 prompt_tokens: 42 cached_tokens=5\n"
        "loop=127.0.0.1 any=0.0.0.0 v6loop=::1 v6b=[::1]\n"
        "pci=0000:03:00.0 driver 32.0.101.8735 ver=v1.5.12 time=12:34:56\n"
        f"img={PINNED_IMAGE} repo=https://github.com/nxtlvlyt/b-line\n"
        "bad4=192.168.1.42 bad10=10.0.0.5 bad6=fe80::1a2b:3c4d bad6b=[2001:db8::42]:11435\n"
        "hosts=box.local box.tail12.ts.net mail=sam@private.example\n"
    )
    cleaned = redact(sample, extra_secrets=[SHAPE1_KEY, SHAPE2_KEY, SHAPE2_ENV_KEY])

    for keep in (
        "127.0.0.1",
        "0.0.0.0",
        "::1",
        "[::1]",
        "0000:03:00.0",
        "32.0.101.8735",
        "v1.5.12",
        "12:34:56",
        "bos_token=1",
        "eos_token=151645",
        "prompt_tokens: 42",
        "cached_tokens=5",
        "--api-key-file /run/xen/api-key",
        "api_key=[REDACTED]",
        PINNED_IMAGE,
        "https://github.com/nxtlvlyt/b-line",
        '"XEN_API_KEY": "[REDACTED]",',
        "win1=$HOME\\bline\\model",
        "win2=$HOME\\\\bline\\\\model",
    ):
        assert keep in cleaned, f"missing expected {keep!r} in:\n{cleaned}"

    for secret in (
        "SamPrivate",
        SHAPE1_KEY,
        quote(SHAPE1_KEY, safe=""),
        SHAPE2_KEY,
        SHAPE2_ENV_KEY,
        "supersecretcli",
        "192.168.1.42",
        "10.0.0.5",
        "fe80::1a2b:3c4d",
        "2001:db8::42",
        "box.local",
        "box.tail12.ts.net",
        "sam@private.example",
    ):
        assert secret not in cleaned, f"unexpected leak {secret!r} in:\n{cleaned}"
    assert "api_key=[REDACTED]]" not in cleaned


def test_model_text_reports_bline_catalog_file_bytes_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_bline_cfg(tmp_path)
    model_dir = Path(cfg.models[0].path)
    f1 = model_dir / "weights-1.bin"
    f2 = model_dir / "weights-2.bin"
    f1.write_bytes(b"a" * 123)
    f2.write_bytes(b"b" * 456)
    monkeypatch.setattr("arc_llama.bline_runtime.model_files", lambda _m: [f1, f2])

    text = _model_text(cfg)
    assert "size_bytes=579" in text
    assert "engine=bline" in text
    assert "preset=qwen4-35b-a3b-24gb" in text


async def test_issue_report_server_endpoint_and_cli_with_bline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.cli as cli_mod
    from arc_llama.server import create_app

    fake_home = str(tmp_path / "user-home")
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path(fake_home)))
    state_dir = tmp_path / "state"
    bline_home = tmp_path / "bline-home"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir, include_llama=True)
    _write_planted_secrets_and_logs(state_dir=state_dir, bline_home=bline_home, home_path=fake_home)
    (state_dir / "qwen4-bline.log").write_text(
        f"live={LIVE_PLAN_TOKEN}\n" + (state_dir / "qwen4-bline.log").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # collect_context + build_report_link for explicit B-Line model
    ctx = collect_context(
        cfg,
        log_dir=state_dir,
        model="qwen4-bline",
        bline_home=bline_home,
        live_bline_builds={"qwen4-bline": "bline-live-999"},
        extra_secrets=[LIVE_PLAN_TOKEN],
    )
    assert ctx.engine == "bline"
    assert "bline-live-999" in ctx.environment_text()
    assert BLINE_ISSUE_URL in ctx.environment_text()
    link = build_report_link(ctx, title=f"fail {SHAPE2_KEY}", description=f"token {LIVE_PLAN_TOKEN}")
    q = _query(link.url)
    _assert_no_leaks(q["environment"] + q["logs"] + q["title"] + q["what-happened"], home_path=fake_home, extra=(LIVE_PLAN_TOKEN,))

    # GET /admin/report-link exposes routing and redacts live plan.auth_token and BLINE_HOME keys
    monkeypatch.setenv("BLINE_HOME", str(bline_home))
    app = create_app(cfg, plugins=[])
    app.state.cfg = cfg
    app.state.router = SimpleNamespace(
        log_dir=state_dir,
        _servers={
            "qwen4-bline": SimpleNamespace(
                engine_build="bline-live-endpoint",
                plan=SimpleNamespace(auth_token=LIVE_PLAN_TOKEN),
            )
        },
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/admin/report-link?kind=issue&model=qwen4-bline")
    assert resp.status_code == 200
    data = resp.json()
    assert data["bline_issue_url"] == BLINE_ISSUE_URL
    assert data["bline_routing"]
    assert "bline-live-endpoint" in data["preview"]["environment"]
    _assert_no_leaks(json.dumps(data), home_path=fake_home, extra=(LIVE_PLAN_TOKEN,))

    # CLI report --model --text
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda enrich=True: [], raising=False)
    res = CliRunner().invoke(cli, ["--config", str(cfg_path), "report", "--model", "qwen4-bline", "--text"])
    assert res.exit_code == 0, res.output
    assert PINNED_IMAGE in res.output
    assert BLINE_ISSUE_URL in res.output
    assert SHAPE1_KEY not in res.output

    # _doctor_json blanks exact B-Line keys
    report = DoctorReport()
    report.add("bline", False, f"raw key {SHAPE1_KEY}")
    doc = _doctor_json(report, [], cfg)
    assert SHAPE1_KEY not in json.dumps(doc)
    assert "[REDACTED]" in doc["checks"][0]["message"]


def test_collect_bline_secrets_reads_bline_keys_and_env_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    bline_home = tmp_path / "bline-home"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir)
    _write_planted_secrets_and_logs(state_dir=state_dir, bline_home=bline_home, home_path="/tmp/h")
    (bline_home / "settings.json").write_text(json.dumps({"auth_token": "json-tok-12345"}), encoding="utf-8")

    secrets = collect_bline_secrets(cfg, state_dir=state_dir, bline_home=bline_home)
    assert SHAPE1_KEY in secrets
    assert SHAPE2_KEY in secrets
    assert SHAPE2_ENV_KEY in secrets
    assert "json-tok-12345" in secrets


def test_r1_redaction_redos_ipv4_mapped_and_delimiters(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from arc_llama.issue_report import _IPV6_BRACKETED

    # 1. Bracketed IPv6 must not suffer cubic backtracking on unclosed "[".
    t0 = time.monotonic()
    _IPV6_BRACKETED.sub("[REDACTED]", "[" + "1:" * 1200)
    assert time.monotonic() - t0 < 0.2

    # 2. Windows PureWindowsPath redaction must be case-insensitive even on Linux (no sys.platform patch).
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: PureWindowsPath("C:/Users/SamPrivate")))

    slash_escaped = SHAPE1_KEY.replace("/", r"\/")
    sample = (
        r"low=c:\users\samprivate\bline\model" + "\n"
        "Server: 10.0.0.5 srv 10.0.0.5 dev 192.168.1.42 rev 192.168.1.42 env 192.168.1.42\n"
        "v=192.168.1.42 driver version 192.168.1.42 build 192.168.1.42\n"
        "driver 32.0.101.87 version 1.2.3.4 v1.2.3.4\n"
        "mapped_priv=::ffff:192.168.1.42 mapped_full=0:0:0:0:0:ffff:192.168.1.42\n"
        "mapped_loop=::ffff:127.0.0.1\n"
        "v6port=fe80::1a2b:3c4d:18990\n"
        "trail=192.168.1.42. host=b60-box.local. mail=sam@private.example.\n"
        "pref=peer_192.168.1.42 dash=ip-192.168.1.42 dot=foo.192.168.1.42 uhost=host_box.local\n"
        "k1=key=rawkeyval1 XEN_KEY=rawkeyval2 BLINE_KEY=rawkeyval3 foo_key=rawkeyval4\n"
        "auth=Authorization: Basic dXNlcjpwYXNz\n"
        'flags=--xen-api-key xencli --auth-token authcli --access-token acccli --credential credcli\n'
        'punct password=abc,defghij api_key=abc;defghij secret=abc"defghij\n'
        f"slash_esc={slash_escaped} short_enc=a%2Fb%21\n"
    )
    cleaned = redact(sample, extra_secrets=[SHAPE1_KEY, "a/b!"])
    for leak in (
        "samprivate",
        "10.0.0.5",
        "192.168.1.42",
        "fe80::1a2b:3c4d",
        "b60-box.local",
        "host_box.local",
        "sam@private.example",
        "rawkeyval1",
        "rawkeyval2",
        "rawkeyval3",
        "rawkeyval4",
        "dXNlcjpwYXNz",
        "xencli",
        "authcli",
        "acccli",
        "credcli",
        "defghij",
        "a%2Fb%21",
    ):
        assert leak not in cleaned, f"leaked {leak!r} in:\n{cleaned}"
    for keep in (
        "driver 32.0.101.87",
        "version 1.2.3.4",
        "v1.2.3.4",
        "::ffff:127.0.0.1",
        ":18990",
        "$HOME\\bline\\model",
    ):
        assert keep in cleaned, f"missing expected {keep!r} in:\n{cleaned}"


def test_r1_bundle_redacts_all_members_and_reconciles_max_log_bytes_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.plugins as plugins_mod
    from arc_llama.arch import Arch
    from arc_llama.detect import DetectedGPU

    state_dir = tmp_path / "state"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir)
    cfg.server.host = "192.168.1.42"
    cfg.models[0].name = f"m-{SHAPE1_KEY}"
    cfg.models[0].env["ARC_LLAMA_NOTE"] = f"key={SHAPE2_KEY} host=box.local"
    keys_dir = state_dir / "bline-keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    (keys_dir / "k.KEY").write_text(SHAPE1_KEY, encoding="utf-8")
    bline_home = tmp_path / "bline-home"
    bline_home.mkdir()
    (bline_home / "api.key").write_text(SHAPE2_KEY, encoding="utf-8")
    (state_dir / f"{cfg.models[0].name}.log").write_text("hi\n", encoding="utf-8")

    monkeypatch.setattr(
        plugins_mod,
        "plugin_health",
        lambda: [{"name": f"plug-{SHAPE1_KEY}", "status": "error", "error": f"{SHAPE2_KEY} 192.168.1.42"}],
    )
    gpu = DetectedGPU(SLOT, 0xE211, Arch.BATTLEMAGE, f"GPU {SHAPE2_KEY} 192.168.1.42", "xe", 24576, None, None, None)

    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out = tmp_path / "all-members.zip"
    create_support_bundle(
        out,
        config_path=cfg_path,
        cfg=cfg,
        gpus=[gpu],
        bline_home=bline_home,
        max_log_bytes=0,
        doctor_report={"checks": [], f"{SHAPE1_KEY}": "192.168.1.42"},
    )
    with zipfile.ZipFile(out) as archive:
        for member in archive.namelist():
            body = archive.read(member).decode("utf-8")
            assert SHAPE1_KEY not in body, f"leaked SHAPE1_KEY in {member}:\n{body}"
            assert SHAPE2_KEY not in body, f"leaked SHAPE2_KEY in {member}:\n{body}"
            assert "192.168.1.42" not in body, f"leaked IP in {member}:\n{body}"
            assert "box.local" not in body, f"leaked host in {member}:\n{body}"
        summary = archive.read("bline/summary.txt").decode("utf-8")
        assert "skipped because max_log_bytes <= 0" in summary


def test_r1_doctor_json_containers_exclusions_deep_null_and_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arc_llama.bline_support import redact_bline_doctor_value

    redacted = redact_bline_doctor_value(
        {
            "credentials": {"user": "sam", "pw": "secret"},
            "api_key": {"primary": "secret"},
            "prompt": {"text": "SECRET PROMPT"},
            "response": "SECRET REPLY",
            "hostname": ["b60-box.local", "127.0.0.1"],
            "ip_address": {"lan": "192.168.1.42"},
            f"{SHAPE1_KEY}": "ok",
            "192.168.1.42": "up",
            "bos_token": "<|bos|>",
            "eos_token": "<|endoftext|>",
            "prompt_token_count": 12,
            "api_key_file": "/run/xen/api-key",
            "xen_key": "raw-xen-key",
        },
        extra_secrets=[SHAPE1_KEY],
    )
    assert redacted["credentials"] == "[REDACTED]"
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["prompt"] == "[chat content omitted]"
    assert redacted["response"] == "[chat content omitted]"
    assert redacted["hostname"] == ["[REDACTED]", "127.0.0.1"]
    assert redacted["ip_address"] == "[REDACTED]"
    assert SHAPE1_KEY not in json.dumps(redacted)
    assert "192.168.1.42" not in json.dumps(redacted)
    assert redacted["bos_token"] == "<|bos|>"
    assert redacted["eos_token"] == "<|endoftext|>"
    assert redacted["prompt_token_count"] == 12
    assert redacted["api_key_file"] == "/run/xen/api-key"
    assert redacted["xen_key"] == "[REDACTED]"

    bline_home = tmp_path / "home"
    bline_home.mkdir()
    (bline_home / "bline-ctl.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    # Truncated >512 KB JSON must not dump raw truncated JSON.
    huge_json = '{"messages": ["SECRET_HUGE_CHAT", "' + ("x" * 600_000) + '"]}'
    st_t, js_t, txt_t = run_bline_doctor(
        bline_home,
        runner=lambda argv, **_k: subprocess.CompletedProcess(argv, 0, stdout=huge_json, stderr=""),
    )
    assert st_t == "truncated" and js_t is None and "SECRET_HUGE_CHAT" not in txt_t

    # Deeply nested JSON (> _MAX_JSON_DEPTH=32) is depth-clamped safely without raising.
    nested = ("[" * 80) + "0" + ("]" * 80)
    st_d, js_d, _ = run_bline_doctor(
        bline_home,
        runner=lambda argv, **_k: subprocess.CompletedProcess(argv, 0, stdout=nested, stderr=""),
    )
    assert st_d == "ok" and "[REDACTED]" in json.dumps(js_d)

    # Extreme nesting (2000) hits RecursionError in CPython 3.10 json.loads; both paths are safe.
    extreme = ("[" * 2000) + "0" + ("]" * 2000)
    st_x, js_x, txt_x = run_bline_doctor(
        bline_home,
        runner=lambda argv, **_k: subprocess.CompletedProcess(argv, 0, stdout=extreme, stderr=""),
    )
    assert (st_x == "ok" and "[REDACTED]" in json.dumps(js_x)) or (
        st_x == "error (exit 0)" and js_x is None and "omitted" in txt_x
    )

    # Explicit RecursionError from json.loads is caught cleanly.
    def _boom(_s: str) -> object:
        raise RecursionError("too deep")

    with monkeypatch.context() as mp:
        mp.setattr("arc_llama.bline_support.json.loads", _boom)
        st_r, js_r, txt_r = run_bline_doctor(
            bline_home,
            runner=lambda argv, **_k: subprocess.CompletedProcess(argv, 0, stdout='{"a":1}', stderr=""),
        )
    assert st_r == "error (exit 0)" and js_r is None and "omitted" in txt_r

    # JSON null is reported as empty.
    st_n, js_n, _ = run_bline_doctor(
        bline_home,
        runner=lambda argv, **_k: subprocess.CompletedProcess(argv, 0, stdout="null", stderr=""),
    )
    assert st_n == "empty" and js_n is None

    # Non-JSON stderr failure is bundled into bline/doctor.txt redacted.
    cfg = _make_bline_cfg(tmp_path)
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    out = tmp_path / "nonjson.zip"
    create_support_bundle(
        out,
        config_path=cfg_path,
        cfg=cfg,
        gpus=[],
        bline_home=bline_home,
        extra_secrets=[SHAPE2_KEY],
        bline_doctor_runner=lambda argv, **_k: subprocess.CompletedProcess(
            argv, 2, stdout="", stderr=f"doctor failed {SHAPE2_KEY} 192.168.1.42"
        ),
    )
    with zipfile.ZipFile(out) as archive:
        doc_txt = archive.read("bline/doctor.txt").decode("utf-8")
        assert SHAPE2_KEY not in doc_txt and "192.168.1.42" not in doc_txt and "doctor failed" in doc_txt


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks require privileges on Windows")
def test_r1_symlink_scripts_logs_and_newest_log(tmp_path: Path) -> None:
    from arc_llama.issue_report import newest_log

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "bline-ctl.sh").write_text("#!/usr/bin/env bash\necho '{\"pwned\":true}'\n", encoding="utf-8")
    (outside / "copy1.log").write_text("OUTSIDE COPY1\n", encoding="utf-8")
    (outside / "evil.log").write_text("OUTSIDE LOG\n", encoding="utf-8")

    bline_home = tmp_path / "home"
    bline_home.mkdir()
    (bline_home / "scripts").symlink_to(outside, target_is_directory=True)
    (bline_home / "logs").symlink_to(outside, target_is_directory=True)
    st, js, _ = run_bline_doctor(bline_home)
    assert st == "missing" and js is None

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "sym.log").symlink_to(outside / "evil.log")
    name, lines = newest_log(log_dir)
    assert name == "" and lines == []


def test_r1_read_checks_build_fallback_and_cli_report_no_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import arc_llama.cli as cli_mod

    state_dir = tmp_path / "state"
    cfg = _make_bline_cfg(tmp_path, state_dir=state_dir, include_llama=True)
    (state_dir / "runtime").mkdir(parents=True, exist_ok=True)
    (state_dir / "runtime" / "correctness.json").write_text(
        json.dumps({"schema": 1, "models": {"qwen4-bline": {"build": "bline-from-checks"}}}),
        encoding="utf-8",
    )
    (state_dir / "qwen4-bline.log").write_text("bline ok\n", encoding="utf-8")
    (state_dir / "local-llama.log").write_text("llama ok\n", encoding="utf-8")

    ctx = collect_context(cfg, log_dir=state_dir, model="qwen4-bline")
    assert "bline-from-checks" in ctx.environment_text()

    llama_ctx = collect_context(cfg, log_dir=state_dir, model="local-llama")
    assert llama_ctx.engine == "llama_cpp"
    assert llama_ctx.log_name == "local-llama.log"

    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    monkeypatch.setattr(cli_mod, "detect_gpus", lambda enrich=True: [], raising=False)
    res = CliRunner().invoke(
        cli, ["--config", str(cfg_path), "report", "--model", "qwen4-bline", "--no-open"]
    )
    assert res.exit_code == 0, res.output
    assert BLINE_ISSUE_URL in res.output
