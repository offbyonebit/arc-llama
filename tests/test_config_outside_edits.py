"""A running server's saves must keep edits made to config.toml after it started.

The server loads the config once at startup. Saving that copy as-is (after a
model edit in the UI, a finished download, a scan) used to write back the stale
copy and wipe anything changed in the file meanwhile, such as a scan_paths
entry added by hand or a model added by `arc-llama scan`. And /admin/scan only
walked the scan_paths it was started with.

No GPU or llama.cpp backend needed.
"""

from __future__ import annotations

import tomli_w
from fastapi.testclient import TestClient

from arc_llama.config import (
    Config,
    GPUConfig,
    ModelConfig,
    ServerConfig,
    TuneConfig,
    _toml_load,
    load_config,
)

GPU = GPUConfig(pci_slot="0000:03:00.0", sycl_index=0, arch="battlemage", vram_mb=24576)


def _model(name: str, port: int, ctx: int = 8192) -> ModelConfig:
    return ModelConfig(
        name=name, path=f"/models/{name}.gguf", port=port,
        gpu_pci_slot=GPU.pci_slot, recipe={"ctx": ctx},
    )


def _start(tmp_path, *models: ModelConfig):
    """A config file on disk and the copy a server would have loaded from it."""
    path = tmp_path / "config.toml"
    Config(
        server=ServerConfig(admin_token="tok"), gpus=[GPU], models=list(models),
        tune=TuneConfig(auto=False),
    ).save(path)
    return path, load_config(path)


def _edit_file(path, fn):
    """Change the file the way a person or the CLI would, behind the server's back."""
    cfg = load_config(path)
    fn(cfg)
    cfg.save(path)


def _on_disk(path):
    with open(path, "rb") as f:
        return _toml_load(f)


def test_hand_added_scan_path_survives_a_server_save(tmp_path):
    extra = str(tmp_path / "more-models")
    path, running = _start(tmp_path, _model("qwen", 18080))
    _edit_file(path, lambda c: c.paths.scan_paths.append(extra))

    running.models[0].recipe["ctx"] = 4096  # e.g. a settings edit in the UI
    running.save(path)

    raw = _on_disk(path)
    assert raw["paths"]["scan_paths"] == [extra]
    assert raw["models"][0]["recipe"]["ctx"] == 4096


def test_hand_added_scan_path_in_a_file_that_never_listed_one(tmp_path):
    """The key is missing from a fresh file; the server fills it with [] at load."""
    path, running = _start(tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "scan_paths" not in text or "scan_paths = []" in text
    raw = _on_disk(path)
    raw["paths"]["scan_paths"] = ["/mnt/models"]
    path.write_text(tomli_w.dumps(raw), encoding="utf-8")

    running.server.port = 9999
    running.save(path)

    raw = _on_disk(path)
    assert raw["paths"]["scan_paths"] == ["/mnt/models"]
    assert raw["server"]["port"] == 9999


def test_model_added_by_the_cli_survives_a_server_save(tmp_path):
    path, running = _start(tmp_path, _model("qwen", 18080))
    _edit_file(path, lambda c: c.models.append(_model("gemma", 18081)))

    running.models.append(_model("phi", 18082))  # e.g. a finished library download
    running.save(path)

    assert [m["name"] for m in _on_disk(path)["models"]] == ["qwen", "phi", "gemma"]


def test_server_removal_still_removes(tmp_path):
    path, running = _start(tmp_path, _model("qwen", 18080), _model("gemma", 18081))
    running.models = [m for m in running.models if m.name != "gemma"]
    running.save(path)
    assert [m["name"] for m in _on_disk(path)["models"]] == ["qwen"]


def test_model_removed_by_hand_stays_removed(tmp_path):
    path, running = _start(tmp_path, _model("qwen", 18080), _model("gemma", 18081))
    _edit_file(path, lambda c: setattr(c, "models", c.models[:1]))

    running.server.port = 9999
    running.save(path)

    assert [m["name"] for m in _on_disk(path)["models"]] == ["qwen"]


def test_the_server_wins_when_both_changed_the_same_value(tmp_path):
    path, running = _start(tmp_path, _model("qwen", 18080))
    _edit_file(path, lambda c: c.models[0].recipe.update(ctx=2048))
    running.models[0].recipe["ctx"] = 4096
    running.save(path)
    assert _on_disk(path)["models"][0]["recipe"]["ctx"] == 4096


def test_later_hand_edits_win_after_an_earlier_merge(tmp_path):
    """After a merged save, a value the server never touched keeps following the file."""
    path, running = _start(tmp_path)
    _edit_file(path, lambda c: c.paths.scan_paths.append("/a"))
    running.save(path)
    _edit_file(path, lambda c: setattr(c.paths, "scan_paths", []))
    running.save(path)
    assert _on_disk(path)["paths"]["scan_paths"] == []


def test_unreadable_file_falls_back_to_the_server_copy(tmp_path):
    path, running = _start(tmp_path, _model("qwen", 18080))
    path.write_text("this is [not toml", encoding="utf-8")
    running.save(path)
    assert _on_disk(path)["models"][0]["name"] == "qwen"


def test_refresh_paths_picks_up_new_scan_paths_only(tmp_path):
    path, running = _start(tmp_path)
    running.paths.skills_dir = str(tmp_path / "skills-held-in-memory")
    _edit_file(path, lambda c: c.paths.scan_paths.append("/new"))

    running.refresh_paths_from_disk(path)

    assert running.paths.scan_paths == ["/new"]
    assert running.paths.skills_dir == str(tmp_path / "skills-held-in-memory")
    # Adopted, so the next save does not treat the old value as the server's own.
    _edit_file(path, lambda c: setattr(c.paths, "scan_paths", []))
    running.save(path)
    assert _on_disk(path)["paths"]["scan_paths"] == []


def test_admin_scan_walks_scan_paths_added_after_startup(monkeypatch, tmp_path):
    from test_server import FakeRouterWithRebuild, FakeUpstreamManager

    import arc_llama.server as server_mod
    from arc_llama import models as models_mod

    monkeypatch.setattr(server_mod, "Router", FakeRouterWithRebuild)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    path, running = _start(tmp_path, _model("qwen", 18080))
    app = server_mod.create_app(running, config_path=path)

    extra = str(tmp_path / "more-models")
    _edit_file(path, lambda c: c.paths.scan_paths.append(extra))

    walked: list[list[str]] = []

    def fake_discover(c):
        walked.append(list(c.paths.scan_paths))
        return [tmp_path / "more-models" / "new.gguf"]

    def fake_register(c, found):
        added = [_model("new", 18090)]
        c.models.extend(added)
        return added

    monkeypatch.setattr(models_mod, "discover_ggufs", fake_discover)
    monkeypatch.setattr(models_mod, "register_discovered", fake_register)

    with TestClient(app) as client:
        response = client.post("/admin/scan", headers={"Authorization": "Bearer tok"})

    assert response.status_code == 200
    assert walked == [[extra]]
    raw = _on_disk(path)
    assert raw["paths"]["scan_paths"] == [extra]
    assert [m["name"] for m in raw["models"]] == ["qwen", "new"]
