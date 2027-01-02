"""Regression checks for GitHub Actions workflows and published_smoke.py."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load_workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _load_published_smoke() -> ModuleType:
    path = ROOT / "scripts" / "published_smoke.py"
    spec = importlib.util.spec_from_file_location("published_smoke", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_published_smoke_workflow_covers_linux_and_windows_310_and_314() -> None:
    wf = _load_workflow("published-smoke.yml")
    job = wf["jobs"]["installed-inference"]
    matrix = job["strategy"]["matrix"]

    assert job["runs-on"] == "${{ matrix.os }}"
    assert set(matrix["os"]) == {"ubuntu-latest", "windows-latest"}
    assert set(str(v) for v in matrix["python-version"]) == {"3.10", "3.14"}
    assert job["defaults"]["run"]["shell"] == "bash"

    steps = job["steps"]
    run_text = "\n".join(s.get("run", "") for s in steps)
    assert "Scripts/python.exe" in run_text
    assert "bin/python" in run_text

    upload = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload-artifact@"))
    artifact_name = upload["with"]["name"]
    assert "${{ matrix.os }}" in artifact_name
    assert "${{ matrix.python-version }}" in artifact_name


def test_published_smoke_does_not_use_file_digest() -> None:
    source = (ROOT / "scripts" / "published_smoke.py").read_text(encoding="utf-8")
    assert "file_digest" not in source


def test_published_smoke_download_reuses_matching_file_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_published_smoke()
    target = tmp_path / "cached.bin"
    payload = b"arc-llama-smoke-cache-test"
    target.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    # Simulate Python 3.10 where hashlib.file_digest does not exist.
    monkeypatch.delattr(hashlib, "file_digest", raising=False)

    def fail_urlopen(*_args, **_kwargs):
        raise AssertionError("network should not be called for a cached file with matching hash")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fail_urlopen)

    assert mod.download("https://example.invalid/unused", target, expected) == target


def test_ci_browser_script_check_uses_bash_loop_including_vendor() -> None:
    wf = _load_workflow("ci.yml")
    steps = wf["jobs"]["test"]["steps"]
    step = next(s for s in steps if s.get("name") == "Check browser scripts")

    assert step.get("shell") == "bash"
    run = step["run"]
    assert "browser-tests/*.mjs" in run
    assert "src/arc_llama/static/*.js" in run
    assert "src/arc_llama/static/*/*.js" in run
    assert "vendor" not in run
    assert 'node --check "$f"' in run


def test_ci_browser_script_globs_cover_every_js_and_mjs_file() -> None:
    matched = {
        *ROOT.glob("browser-tests/*.mjs"),
        *ROOT.glob("src/arc_llama/static/*.js"),
        *ROOT.glob("src/arc_llama/static/*/*.js"),
    }
    actual_mjs = {
        p
        for p in (ROOT / "browser-tests").rglob("*.mjs")
        if "node_modules" not in p.parts
    }
    actual_js = {
        p
        for p in (ROOT / "src" / "arc_llama" / "static").rglob("*.js")
        if "node_modules" not in p.parts
    }
    assert actual_mjs | actual_js == matched

    node = shutil.which("node")
    if node:
        for script in sorted(matched):
            result = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
            assert result.returncode == 0, f"node --check failed for {script}: {result.stderr}"
