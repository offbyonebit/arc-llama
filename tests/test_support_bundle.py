from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from arc_llama.arch import Arch
from arc_llama.config import Config, ModelConfig, _toml_loads
from arc_llama.detect import DetectedGPU
from arc_llama.support_bundle import create_support_bundle, redact_config


def test_redact_config_removes_tokens_and_home_paths(monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: Path("/users/tester")))
    text = '[server]\nadmin_token = "secret"\n[[models]]\npath = "/users/tester/models/x.gguf"\n'

    redacted = redact_config(text)

    assert "secret" not in redacted
    assert "$HOME/models/x.gguf" in redacted


@pytest.mark.parametrize("model_present", [True, False])
def test_support_bundle_contains_metadata_but_not_model_file(tmp_path, model_present):
    config_path = tmp_path / "config.toml"
    config_path.write_text('admin_token = "secret"\n', encoding="utf-8")
    model_path = tmp_path / "model.gguf"
    if model_present:
        model_path.write_bytes(b"model data")
    cfg = Config(models=[ModelConfig("model", str(model_path), 18080, "0000:03:00.0")])
    gpu = DetectedGPU(
        pci_slot="0000:03:00.0",
        device_id=0xE211,
        arch=Arch.BATTLEMAGE,
        name="Intel Arc Pro B60",
        driver="xe",
        vram_mb=24576,
        drm_card=None,
        drm_render=None,
        sysfs_path=None,
    )
    output = tmp_path / "support.zip"

    create_support_bundle(output, config_path=config_path, cfg=cfg, gpus=[gpu])

    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert names == {"manifest.txt", "config.toml", "hardware.txt", "models.txt", "plugins.txt"}
        assert "secret" not in archive.read("config.toml").decode()
        assert b"model data" not in b"".join(archive.read(name) for name in names)
        assert "Intel Arc Pro B60" in archive.read("hardware.txt").decode()

        expected_size = "10" if model_present else "missing"
        assert f"size_bytes={expected_size}" in archive.read("models.txt").decode()


def test_redact_config_hides_every_credential_and_stays_valid_toml():
    text = r'''
# note to self: LEAK-comment
[server]
host = "127.0.0.1"
admin_token = "LEAK-admin"

[tune]
prompt_tokens = 1024

[[upstreams]]
name = "work"
url = "https://user:LEAK@url@host.example/v1?sig=LEAK-query"
api_key = 31337

[[upstreams]]
name = "gateway"
url = "https://gate.example/LEAK-path/v1"

[made_up]
anything = "LEAK-unknown-table"

[[mcp_servers]]
name = "gh"
command = "npx"
args = ["-y", "server", "--key", "LEAK-arg"]
[mcp_servers.env]
GITHUB_PAT = "LEAK-pat"

[[models]]
name = "m"
env = { HF_TOKEN = "LEAK-inline", GGML_SYCL_DISABLE_OPT = "1", LLAMA_API_KEY = "LEAK-known", LLAMA_ARG_MODEL_URL = "https://h.example/m.gguf?X-Signature=LEAK-signed" }
[models.recipe]
ctx = 8192
extra_flags = ["--api-key", "LEAK-flag", "--hf-token=LEAK-equals", "-fa", "on", "--api-key LEAK-one-item"]
password = 31337
'''
    redacted = redact_config(text)
    assert "LEAK" not in redacted and "31337" not in redacted
    parsed = _toml_loads(redacted)
    assert parsed["tune"]["prompt_tokens"] == 1024
    assert parsed["upstreams"][0]["url"].startswith("https://[REDACTED]@host.example/v1")
    assert parsed["upstreams"][1]["url"] == "https://gate.example/[REDACTED]"
    assert parsed["models"][0]["recipe"]["ctx"] == 8192
    assert parsed["models"][0]["env"]["GGML_SYCL_DISABLE_OPT"] == "1"
    assert parsed["models"][0]["recipe"]["extra_flags"] == [
        "--api-key", "[REDACTED]", "--hf-token=[REDACTED]", "-fa", "on", "--api-key [REDACTED]",
    ]


@pytest.mark.parametrize("raw", [b'admin_token = "LEAK\n', b'x = "\xff" # LEAK\n'])
def test_support_bundle_leaves_out_a_config_it_cannot_read(tmp_path, raw):
    config_path = tmp_path / "config.toml"
    config_path.write_bytes(raw)
    output = create_support_bundle(tmp_path / "b.zip", config_path=config_path, cfg=None, gpus=[])
    with zipfile.ZipFile(output) as archive:
        text = archive.read("config.toml").decode()
    assert "left out" in text and "LEAK" not in text


def test_support_bundle_reads_a_config_with_a_byte_order_mark(tmp_path):
    config_path = tmp_path / "config.toml"
    config_path.write_bytes(b'\xef\xbb\xbf[server]\nport = 11437\n')
    output = create_support_bundle(tmp_path / "b.zip", config_path=config_path, cfg=None, gpus=[])
    with zipfile.ZipFile(output) as archive:
        assert "port = 11437" in archive.read("config.toml").decode()
