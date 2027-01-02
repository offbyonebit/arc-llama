from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.runtime_update import runtime_history

AUTH = {"Authorization": "Bearer cleanup-test-token"}


def _make_runtime(root: Path, folder: str, tag: str, backend: str = "vulkan", payload: bytes = b"runtime-data") -> Path:
    install_dir = root / folder
    install_dir.mkdir(parents=True, exist_ok=True)
    binary = install_dir / "llama-server"
    binary.write_bytes(payload)
    marker = {"schema": 1, "tag": tag, "backend": backend}
    (install_dir / ".arc-llama-runtime.json").write_text(json.dumps(marker), encoding="utf-8")
    return binary


def _base_config(tmp_path: Path, current: Path, *, port: int = 11437) -> tuple[Config, Path]:
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"GGUF")
    cfg = Config(
        gpus=[GPUConfig("0000:03:00.0", 0, "battlemage", backend="vulkan", vram_mb=24576)],
        models=[ModelConfig("base", str(model_file), 18080, "0000:03:00.0")],
    )
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.llama_server = str(current)
    cfg.server.host = "127.0.0.1"
    cfg.server.port = port
    cfg.server.admin_token = "cleanup-test-token"
    cfg.tune.auto = False
    cfg_path = tmp_path / "config.toml"
    cfg.save(cfg_path)
    return cfg, cfg_path


def test_runtime_clean_keeps_four_protected_and_removes_unused(tmp_path: Path) -> None:
    from arc_llama.runtime_update import clean_runtimes

    root = tmp_path / "state" / "runtime"
    unused = _make_runtime(root, "llama-b100-vulkan", "b100")
    running = _make_runtime(root, "llama-b200-vulkan", "b200")
    model_rt = _make_runtime(root, "llama-b300-vulkan", "b300")
    rollback = _make_runtime(root, "llama-b400-vulkan", "b400")
    current = _make_runtime(root, "llama-b500-vulkan", "b500")

    # User-managed folder inside runtime/ without marker must never be removed.
    custom_dir = root / "custom-build"
    custom_dir.mkdir(parents=True)
    custom_bin = custom_dir / "llama-server"
    custom_bin.write_bytes(b"custom")

    # External binary outside runtime/ must never be removed.
    external = tmp_path / "external" / "llama-server"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"external")

    cfg, _ = _base_config(tmp_path, current)
    cfg.models.append(ModelConfig("pinned", str(tmp_path / "model.gguf"), 18081, "0000:03:00.0", llama_server=str(model_rt)))
    (root / "history.json").write_text(
        json.dumps([{"previous": str(rollback), "installed": str(current), "tag": "b500", "at": 1700000000}]),
        encoding="utf-8",
    )

    result = clean_runtimes(cfg, running_server_path=str(running))

    assert [item["tag"] for item in result["removed"]] == ["b100"]
    assert not unused.parent.exists()
    assert running.parent.exists()
    assert model_rt.parent.exists()
    assert rollback.parent.exists()
    assert current.parent.exists()
    assert custom_bin.exists()
    assert external.exists()
    assert result["failed"] == []


def test_runtime_remove_refuses_all_four_protected(tmp_path: Path) -> None:
    from arc_llama.runtime_update import RuntimeRemoveError, remove_runtime

    root = tmp_path / "state" / "runtime"
    running = _make_runtime(root, "llama-b200-vulkan", "b200")
    model_rt = _make_runtime(root, "llama-b300-vulkan", "b300")
    rollback = _make_runtime(root, "llama-b400-vulkan", "b400")
    current = _make_runtime(root, "llama-b500-vulkan", "b500")

    cfg, _ = _base_config(tmp_path, current)
    cfg.models.append(ModelConfig("pinned", str(tmp_path / "model.gguf"), 18081, "0000:03:00.0", llama_server=str(model_rt)))
    (root / "history.json").write_text(
        json.dumps([{"previous": str(rollback), "installed": str(current), "tag": "b500", "at": 1700000000}]),
        encoding="utf-8",
    )

    for binary, expected in (
        (current, "current"),
        (rollback, "rollback"),
        (model_rt, "pinned"),
        (running, "running"),
    ):
        with pytest.raises(RuntimeRemoveError, match=expected):
            remove_runtime(cfg, binary, running_server_path=str(running))
        assert binary.parent.exists()


def test_runtime_remove_refuses_unmanaged_or_outside_folder(tmp_path: Path) -> None:
    from arc_llama.runtime_update import RuntimeRemoveError, remove_runtime

    root = tmp_path / "state" / "runtime"
    current = _make_runtime(root, "llama-b500-vulkan", "b500")
    cfg, _ = _base_config(tmp_path, current)

    # Outside runtime/
    outside = tmp_path / "elsewhere" / "llama-server"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"custom")
    (outside.parent / ".arc-llama-runtime.json").write_text(json.dumps({"tag": "b001"}), encoding="utf-8")
    with pytest.raises(RuntimeRemoveError):
        remove_runtime(cfg, outside)
    assert outside.exists()

    # Inside runtime/ without marker
    no_marker = root / "llama-b002-vulkan"
    no_marker.mkdir(parents=True)
    no_marker_bin = no_marker / "llama-server"
    no_marker_bin.write_bytes(b"custom")
    with pytest.raises(RuntimeRemoveError):
        remove_runtime(cfg, no_marker_bin)
    assert no_marker_bin.exists()

    # Symlink inside runtime/ pointing outside
    link = root / "llama-b003-vulkan"
    try:
        link.symlink_to(outside.parent)
    except OSError:
        pytest.skip("this Windows account may not make links")
    with pytest.raises(RuntimeRemoveError):
        remove_runtime(cfg, link / "llama-server")
    assert outside.exists()


def test_runtime_clean_after_install_runtime_with_server_running(tmp_path: Path) -> None:
    root = tmp_path / "state" / "runtime"
    unused = _make_runtime(root, "llama-b100-vulkan", "b100")
    still_running = _make_runtime(root, "llama-b400-vulkan", "b400")
    newly_installed = _make_runtime(root, "llama-b500-vulkan", "b500")

    # Stand-in running server whose /admin/runtime/history reports the OLD runtime.
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/admin/runtime/history":
                body = json.dumps({"current": {"path": str(still_running), "build": "b400"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        # Simulate install-runtime: config now points to newly_installed, NO history.json entry for still_running.
        _, cfg_path = _base_config(tmp_path, newly_installed, port=port)
        runner = CliRunner()

        refused = runner.invoke(cli, ["--config", str(cfg_path), "runtime", "remove", "b400"])
        assert refused.exit_code != 0
        assert "running" in refused.output.lower()
        assert still_running.parent.exists()

        cleaned = runner.invoke(cli, ["--config", str(cfg_path), "runtime", "clean"])
        assert cleaned.exit_code == 0, cleaned.output
        assert not unused.parent.exists()
        assert still_running.parent.exists()
        assert newly_installed.parent.exists()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_windows_file_in_use_gives_clear_message_and_no_half_deleted_folder(tmp_path: Path, monkeypatch) -> None:
    from arc_llama.runtime_update import RuntimeRemoveError, remove_runtime

    root = tmp_path / "state" / "runtime"
    unused = _make_runtime(root, "llama-b100-vulkan", "b100")
    dll = unused.parent / "ggml-vulkan.dll"
    dll.write_bytes(b"dll")
    current = _make_runtime(root, "llama-b500-vulkan", "b500")
    cfg, _ = _base_config(tmp_path, current)

    # Case A: rename fails (Windows locked DLL/EXE) -> nothing touched at all.
    real_rename = Path.rename

    def fail_rename(self, target):
        if self == unused.parent.resolve():
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(RuntimeRemoveError, match="in use"):
        remove_runtime(cfg, unused)
    assert unused.exists()
    assert dll.exists()
    assert (unused.parent / ".arc-llama-runtime.json").exists()

    # Case B: rename succeeds but rmtree fails -> folder restored intact.
    monkeypatch.setattr(Path, "rename", real_rename)

    def fail_rmtree(path):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(shutil, "rmtree", fail_rmtree)
    with pytest.raises(RuntimeRemoveError, match="in use"):
        remove_runtime(cfg, unused)
    assert unused.exists()
    assert dll.exists()
    assert (unused.parent / ".arc-llama-runtime.json").exists()


def test_runtime_list_shows_sizes(tmp_path: Path) -> None:
    root = tmp_path / "state" / "runtime"
    current = _make_runtime(root, "llama-b500-vulkan", "b500", payload=b"x" * 2048)
    _, cfg_path = _base_config(tmp_path, current)

    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "runtime", "list"])
    assert result.exit_code == 0, result.output
    assert "Size" in result.output
    assert "KB" in result.output


def test_runtime_clean_dry_run_removes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "state" / "runtime"
    unused = _make_runtime(root, "llama-b100-vulkan", "b100", payload=b"x" * 4096)
    current = _make_runtime(root, "llama-b500-vulkan", "b500")
    _, cfg_path = _base_config(tmp_path, current)

    result = CliRunner().invoke(cli, ["--config", str(cfg_path), "runtime", "clean", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "b100" in result.output
    assert "Would remove" in result.output
    assert unused.parent.exists()


def test_runtime_remove_backend_disambiguation(tmp_path: Path) -> None:
    root = tmp_path / "state" / "runtime"
    vulkan = _make_runtime(root, "llama-b100-vulkan", "b100", backend="vulkan")
    sycl = _make_runtime(root, "llama-b100-sycl", "b100", backend="sycl")
    current = _make_runtime(root, "llama-b500-vulkan", "b500", backend="vulkan")
    _, cfg_path = _base_config(tmp_path, current)

    runner = CliRunner()
    ambiguous = runner.invoke(cli, ["--config", str(cfg_path), "runtime", "remove", "b100"])
    assert ambiguous.exit_code != 0
    assert "--backend" in ambiguous.output
    assert vulkan.parent.exists() and sycl.parent.exists()

    removed = runner.invoke(cli, ["--config", str(cfg_path), "runtime", "remove", "b100", "--backend", "sycl"])
    assert removed.exit_code == 0, removed.output
    assert vulkan.parent.exists()
    assert not sycl.parent.exists()


def test_runtime_remove_api_and_history_metadata(tmp_path: Path, monkeypatch) -> None:
    from helpers import FakeServer

    import arc_llama.router as router_mod
    import arc_llama.server as server

    root = tmp_path / "state" / "runtime"
    unused = _make_runtime(root, "llama-b100-vulkan", "b100", payload=b"u" * 2048)
    rollback = _make_runtime(root, "llama-b200-vulkan", "b200")
    current = _make_runtime(root, "llama-b300-vulkan", "b300")
    disk_new = _make_runtime(root, "llama-b400-vulkan", "b400")
    (root / "history.json").write_text(
        json.dumps([{"previous": str(rollback), "installed": str(current), "tag": "b300", "at": 1700001000}]),
        encoding="utf-8",
    )
    cfg, cfg_path = _base_config(tmp_path, current)
    monkeypatch.setattr(router_mod, "LlamaServer", FakeServer)
    app = server.create_app(cfg, config_path=cfg_path, plugins=[])

    # Simulate install-runtime updating config.toml on disk while the server is still running b300.
    disk_cfg, _ = _base_config(tmp_path, disk_new)
    disk_cfg.save(cfg_path)

    with TestClient(app) as client:
        assert client.post("/admin/runtime/remove", json={"path": str(unused)}).status_code == 401

        hist = client.get("/admin/runtime/history", headers=AUTH).json()
        by_build = {row["build"]: row for row in hist["builds"]}
        assert by_build["b100"]["removable"] is True
        assert by_build["b100"]["size_bytes"] >= 2048
        assert by_build["b200"]["removable"] is False
        assert by_build["b300"]["removable"] is False
        assert by_build["b400"]["removable"] is False

        # Refuses removing disk-config current (installed while server running)
        assert client.post("/admin/runtime/remove", headers=AUTH, json={"path": str(disk_new)}).status_code == 409
        assert disk_new.parent.exists()

        # Refuses removing current and rollback
        assert client.post("/admin/runtime/remove", headers=AUTH, json={"path": str(current)}).status_code == 409
        assert client.post("/admin/runtime/remove", headers=AUTH, json={"path": str(rollback)}).status_code == 409

        # Removes unused build
        resp = client.post("/admin/runtime/remove", headers=AUTH, json={"path": str(unused)})
        assert resp.status_code == 200, resp.text
        assert not unused.parent.exists()
        assert "b100" not in {row["build"] for row in resp.json()["history"]["builds"]}


def test_runtime_history_reports_sizes_even_without_extras(tmp_path: Path) -> None:
    root = tmp_path / "state" / "runtime"
    current = _make_runtime(root, "llama-b500-vulkan", "b500", payload=b"z" * 1024)
    cfg, _ = _base_config(tmp_path, current)
    hist = runtime_history(cfg)
    assert hist["current"]["size_bytes"] >= 1024


@pytest.mark.parametrize(("error", "refused"), [("ConnectError", False), ("ConnectTimeout", False), ("ReadTimeout", True)])
def test_a_busy_server_is_not_taken_for_a_stopped_one(tmp_path, monkeypatch, error, refused):
    import httpx

    from arc_llama import http_client
    from arc_llama.runtime_update import RuntimeRemoveError, running_server_runtime

    def answer(request):
        raise getattr(httpx, error)("no answer", request=request)

    monkeypatch.setattr(
        http_client, "sync_http_client", lambda **kw: httpx.Client(transport=httpx.MockTransport(answer), **kw)
    )
    cfg, _ = _base_config(tmp_path, _make_runtime(tmp_path / "state" / "runtime", "b1", "b1"))
    if refused:
        with pytest.raises(RuntimeRemoveError, match="did not answer in time"):
            running_server_runtime(cfg)
    else:
        assert running_server_runtime(cfg) is None


def test_a_server_too_busy_to_accept_still_counts_as_running(tmp_path):
    import socket

    from arc_llama.runtime_update import RuntimeRemoveError, running_server_runtime

    with socket.create_server(("127.0.0.1", 0)) as listener:  # listens, never accepts or answers
        cfg, _ = _base_config(
            tmp_path, _make_runtime(tmp_path / "state" / "runtime", "b1", "b1"), port=listener.getsockname()[1]
        )
        with pytest.raises(RuntimeRemoveError, match="ReadTimeout"):
            running_server_runtime(cfg, timeout=0.5)
