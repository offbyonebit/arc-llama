"""Installing B-Line: what is offered, what is asked, and that only the files on our list get in."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from arc_llama import bline_runtime as bline
from arc_llama import optimized_runtime
from arc_llama.cli import cli
from arc_llama.config import Config, GPUConfig, ModelConfig, load_config
from arc_llama.harness_install import InstallCancelledError
from arc_llama.runtime import RuntimeAsset
from arc_llama.server import create_app

SLOT = "0000:03:00.0"
NEWEST = bline.BLINE_RELEASES[0]
ENTRY, GLIMMER = bline.BLINE_MODELS
HEADERS = {"Authorization": "Bearer secret"}
CONTENT = {"model": {"config.json": b"{}", "runtime/a.safetensors": b"a" * 5000}, "drafter": {"d.safetensors": b"d" * 900}}
NODE = shutil.which("node")


def _files(part: str) -> bline.BLineFiles:
    return bline.BLineFiles("maker/repo", "abc", tuple(
        RuntimeAsset(name, f"https://huggingface.co/maker/{part}/{name}", len(data), "abc", hashlib.sha256(data).hexdigest())
        for name, data in CONTENT[part].items()
    ))


class Hub:
    """Hugging Face, and Docker's answers, for the small model above."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.headers: list[httpx.Headers] = []
        self.docker: list[tuple[str, ...]] = []
        self.have_image = False
        self.told = 0
        self.off = False
        self.busy = False  # a container still runs on the image
        self.replies: list[httpx.Response | Exception] = []
        self.hold: threading.Event | None = None

    def client(self, **_kwargs: object) -> httpx.Client:
        return self.real(transport=httpx.MockTransport(self.answer))

    real = httpx.Client

    def answer(self, request: httpx.Request) -> httpx.Response:
        if self.hold is not None:
            self.hold.wait(20)
        if request.url.path == "/admin/status":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/admin/models/reload":
            self.told += 1  # a running Arc Llama, by a command
            return httpx.Response(200)
        part, name = request.url.path.removeprefix("/maker/").split("/", 1)
        self.asked.append(name)
        self.headers.append(request.headers)
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return httpx.Response(200, content=CONTENT[part][name])


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Hub:
    hub = Hub()

    def docker(*args: str, **_timeout: float) -> subprocess.CompletedProcess[str]:
        hub.docker.append(args)
        if hub.off:
            return subprocess.CompletedProcess(args, 1, "", "Cannot connect to the Docker daemon")
        ok = hub.have_image if args[:2] == ("image", "inspect") else not (hub.busy and args[:2] == ("image", "rm"))
        return subprocess.CompletedProcess(args, 0 if ok else 1, "", "")

    def pull(_ctx: object, args: list[str], **_kwargs: object) -> None:
        hub.docker.append(tuple(args[1:]))
        hub.have_image = True

    monkeypatch.setattr(bline, "_docker", docker)
    monkeypatch.setattr(bline, "_run", pull)
    monkeypatch.setattr(bline, "refresh_releases", lambda _cfg, **_kw: None)
    monkeypatch.setattr(bline, "bline_available", lambda: True)
    monkeypatch.setattr(bline, "_host_ram_gib", lambda: 62.0)
    monkeypatch.setattr(bline.shutil, "which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr(bline.httpx, "Client", hub.client)
    monkeypatch.setattr(bline, "_load_file_list", lambda _name: {part: _files(part) for part in CONTENT})
    return hub


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    cfg = Config(gpus=[GPUConfig(pci_slot=SLOT, name="B60", vram_mb=24382, sycl_index=0, arch="battlemage")])
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.server.admin_token = "secret"
    cfg.save(tmp_path / "config.toml")
    return cfg


def _client(cfg: Config, tmp_path: Path) -> TestClient:
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    return TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1")


def _wait(client: TestClient, status: str) -> dict:
    for _ in range(200):
        job = client.get("/admin/bline/job", headers=HEADERS).json()
        if job["status"] == status:
            return job
        time.sleep(0.05)
    raise AssertionError(job)


# -- what we offer ------------------------------------------------------------


def test_what_we_offer_exists_in_the_bline_version_we_run() -> None:
    theirs = json.loads((Path(__file__).parent / "fixtures" / f"bline-{NEWEST.version}.json").read_text())
    assert re.fullmatch(r"ghcr\.io/nxtlvlyt/b-line@sha256:[0-9a-f]{64}", NEWEST.image)
    for entry in bline.BLINE_MODELS:
        [listed] = [m for m in theirs["models"] if m["repo"] == entry.parts["model"].repo]
        assert 1 in listed["cards_supported"]
        if entry.settings:
            # B-Line has no preset for it, and says nothing about a setting it doesn't know.
            assert entry.preset not in theirs["presets"]
            assert {*entry.settings, *entry.settings_32gb} <= set(theirs["settings"])
        else:
            # The preset only counts when its own XEN_MODEL is the folder we mount.
            assert theirs["presets"][entry.preset] == f"~/models/{entry.folder}"
            if entry.vision_preset:
                assert theirs["presets"][entry.vision_preset] == f"~/models/{entry.folder}"
            assert listed["local_dir_name"] == entry.folder
            assert listed["drafter_repo"] == entry.parts["drafter"].repo
        for files in entry.parts.values():
            assert re.fullmatch(r"[0-9a-f]{40}", files.revision)
            assert files.files and all(re.fullmatch(r"[0-9a-f]{64}", f.digest or "") and f.size > 0 for f in files.files)
            assert all(f"/{files.revision}/" in f.url and ".." not in f.name for f in files.files)
            assert len({f.name for f in files.files}) == len(files.files)


def test_glimmers_two_folders_become_one() -> None:
    files = {f.name: f.url.split("/resolve/")[1].split("/", 1)[1] for f in GLIMMER.parts["model"].files}
    assert files["config.json"] == "W4-g32/config.json"
    assert files["qat/layer-000.bin"] == "QAT-g256/qat/layer-000.bin"  # B-Line looks for qat/ next to the model
    assert len(files) == 117 and GLIMMER.parts["model"].size == 30_499_197_035


@pytest.mark.parametrize(("change", "says"), [
    ({"arch": "alchemist"}, "Battlemage"),
    ({"vram_mb": 12288}, "more graphics memory"),
    ({"vram_mb": None}, "more graphics memory"),
    ({"enabled": False}, "No graphics card"),
])
def test_a_card_that_cant_run_it_is_refused(hub: Hub, cfg: Config, change: dict, says: str) -> None:
    for name, value in change.items():
        setattr(cfg.gpus[0], name, value)
    assert says in bline.install_plan(cfg, ENTRY)["problem"]
    assert hub.docker == []


def test_the_plan_names_the_maker_the_size_and_a_full_disk(
    hub: Hub, cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = bline.install_plan(cfg, ENTRY)
    assert (plan["maker"], plan["version"], plan["image"]) == ("nxtlvltech", NEWEST.version, NEWEST.image)
    assert plan["download_bytes"] == 5902 + NEWEST.size
    assert plan["problem"] == ""
    monkeypatch.setattr(bline.shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(9, 9, 10**9))
    assert "Not enough disk space" in bline.install_plan(cfg, ENTRY)["problem"]


def test_a_small_pc_and_a_taken_name_are_refused(hub: Hub, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bline, "_host_ram_gib", lambda: 15.0)
    assert "32 GB" in bline.install_plan(cfg, ENTRY)["problem"]
    assert bline.install_plan(cfg, GLIMMER)["problem"] == ""
    monkeypatch.setattr(bline, "_host_ram_gib", lambda: 8.0)
    assert "16 GB" in bline.install_plan(cfg, GLIMMER)["problem"]
    monkeypatch.setattr(bline, "_host_ram_gib", lambda: 62.0)
    cfg.models.append(ModelConfig(name=ENTRY.id, path="/m.gguf", port=18080, gpu_pci_slot=SLOT))
    assert "already have" in bline.install_plan(cfg, ENTRY)["problem"]
    with pytest.raises(bline.BLineError, match="already have"):
        bline.register_bline_model(cfg, ENTRY, gpu=cfg.gpus[0])
    assert cfg.models[0].path == "/m.gguf"


# -- downloads ----------------------------------------------------------------


def test_an_install_pulls_the_pinned_image_and_sends_no_token(
    hub: Hub, cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HF_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.setenv(name, "hush")
    bline.install_bline(cfg, ENTRY)
    assert ("pull", NEWEST.image) in hub.docker
    root = tmp_path / "models" / "bline" / ENTRY.id
    assert (root / ENTRY.folder / "runtime" / "a.safetensors").read_bytes() == b"a" * 5000
    assert (root / "drafter" / "d.safetensors").exists()
    assert all("authorization" not in headers for headers in hub.headers)
    hub.asked.clear()
    bline.install_bline(cfg, ENTRY)
    assert hub.asked == []


def test_a_changed_upload_is_never_kept(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    hub.replies = [httpx.Response(200, content=b"[]")]  # the right size, other contents
    with pytest.raises(bline.BLineError, match="SHA-256"):
        bline.install_bline(cfg, ENTRY)
    assert not [p for p in (tmp_path / "models").rglob("*") if p.is_file()]


def test_a_damaged_file_is_fetched_again_and_the_rest_is_kept(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    bline.install_bline(cfg, ENTRY)
    hub.asked.clear()
    (tmp_path / "models" / "bline" / ENTRY.id / ENTRY.folder / "config.json").write_bytes(b"[]")
    bline.install_bline(cfg, ENTRY)
    assert hub.asked == ["config.json"]


def test_a_dropped_connection_is_tried_again(hub: Hub, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threading.Event, "wait", lambda *_a: False)
    hub.replies = [httpx.ConnectError("gone"), httpx.Response(503)]
    bline.install_bline(cfg, ENTRY)
    assert hub.asked[:3] == ["config.json"] * 3
    hub.replies = [httpx.ConnectError("gone")] * 3
    shutil.rmtree(Path(cfg.paths.models_dir))
    with pytest.raises(bline.BLineError, match="Try again"):
        bline.install_bline(cfg, ENTRY)


def test_an_unknown_file_next_to_the_model_stops_it(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    folder = tmp_path / "models" / "bline" / ENTRY.id / ENTRY.folder
    folder.mkdir(parents=True)
    (folder / "modeling.py").write_text("print()")
    with pytest.raises(bline.BLineError, match="modeling.py"):
        bline.install_bline(cfg, ENTRY)


def test_a_folder_of_ones_own_is_checked_and_never_written(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    mine = tmp_path / "mine"
    for name, data in CONTENT["model"].items():
        (mine / name).parent.mkdir(parents=True, exist_ok=True)
        (mine / name).write_bytes(data)
    bline.install_bline(cfg, ENTRY, folders={"model": mine})
    assert hub.asked == ["d.safetensors"]
    (mine / "config.json").write_bytes(b"[]")
    with pytest.raises(bline.BLineError, match="isn't the file"):
        bline.install_bline(cfg, ENTRY, folders={"model": mine})
    assert (mine / "config.json").read_bytes() == b"[]"


# -- the page's routes --------------------------------------------------------


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_the_catalog_starts_no_program_and_windows_sees_no_offer(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("the catalog started a program")

    monkeypatch.setattr(bline, "sys", SimpleNamespace(platform=platform))
    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self, **kw: self == Path("/dev/dri") or is_dir(self, **kw))
    with _client(cfg, tmp_path) as client:
        monkeypatch.setattr(subprocess, "Popen", refuse)
        reply = client.get("/api/bline/catalog").json()
    assert reply["available"] == (platform == "linux")
    assert [m["id"] for m in reply["models"]] == ([ENTRY.id, GLIMMER.id] if platform == "linux" else [])


def test_install_asks_first_shows_progress_and_adds_the_model(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    hub.hold = threading.Event()
    with _client(cfg, tmp_path) as client:
        plan = client.get("/admin/bline/plan", params={"model": ENTRY.id}, headers=HEADERS).json()
        body = {"model": plan["model"], "image": plan["image"]}
        assert client.post("/admin/bline/install", json=body).status_code in (401, 403)
        for bad, code in (({}, 400), ({**body, "dest": "/"}, 400), ({**body, "image": "x:latest"}, 409),
                          ({**body, "model": "other"}, 404)):
            assert client.post("/admin/bline/install", json=bad, headers=HEADERS).status_code == code
        assert client.get("/admin/bline/job", headers=HEADERS).json() == {"status": "idle"}
        assert client.post("/admin/bline/install", json=body, headers=HEADERS).json()["status"] == "running"
        again = client.post("/admin/bline/install", json=body, headers=HEADERS)
        assert again.status_code == 409 and "already being installed" in again.json()["detail"]
        hub.hold.set()
        _wait(client, "done")
        assert client.get("/api/bline/catalog").json()["models"][0]["added"]
        assert client.get("/admin/bline/plan", params={"model": ENTRY.id}, headers=HEADERS).json()["installed"]
    saved = load_config(tmp_path / "config.toml")
    assert saved.bline.image == NEWEST.image
    assert [(m.name, m.engine, m.bline_preset) for m in saved.models] == [(ENTRY.id, "bline", ENTRY.preset)]


def test_the_second_model_installs_next_to_the_first(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    with _client(cfg, tmp_path) as client:
        for entry in (ENTRY, GLIMMER):
            body = {"model": entry.id, "image": NEWEST.image}
            assert client.post("/admin/bline/install", json=body, headers=HEADERS).status_code == 200
            assert _wait(client, "done")["model"] == entry.id
        assert [m["added"] for m in client.get("/api/bline/catalog").json()["models"]] == [True, True]
        assert [m.name for m in cfg.models] == [ENTRY.id, GLIMMER.id]
        if sys.platform == "linux":  # nowhere else does it run B-Line
            assert all(client.app.state.router.resolve(m.name) for m in cfg.models)
        gone = client.request("DELETE", f"/admin/library/models/{ENTRY.id}?delete_files=true", headers=HEADERS)
        assert gone.status_code == 200, gone.text
        assert [m["added"] for m in client.get("/api/bline/catalog").json()["models"]] == [False, True]
    assert [call for call in hub.docker if call[0] == "pull"] == [("pull", NEWEST.image)]
    root = tmp_path / "models" / "bline"
    assert not (root / ENTRY.id).exists()
    assert (root / GLIMMER.id / GLIMMER.folder / "config.json").exists()
    assert [m.bline_preset for m in load_config(tmp_path / "config.toml").models] == [GLIMMER.preset]


def test_cancel_keeps_finished_files_and_adds_nothing(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    hub.hold = threading.Event()
    with _client(cfg, tmp_path) as client:
        body = {"model": ENTRY.id, "image": NEWEST.image}
        client.post("/admin/bline/install", json=body, headers=HEADERS)
        assert client.post("/admin/bline/cancel", headers=HEADERS).json() == {"cancelling": True}
        hub.hold.set()
        _wait(client, "cancelled")
        assert client.post("/admin/bline/cancel", headers=HEADERS).json() == {"cancelling": False}
    assert load_config(tmp_path / "config.toml").models == []
    with pytest.raises(InstallCancelledError):
        cancelled = threading.Event()
        cancelled.set()
        bline.install_bline(cfg, ENTRY, cancel=cancelled)


def test_a_failed_save_leaves_the_config_as_it_was(
    hub: Hub, cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _client(cfg, tmp_path) as client:
        def full(*_a: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(Config, "save", full)
        client.post("/admin/bline/install", json={"model": ENTRY.id, "image": NEWEST.image}, headers=HEADERS)
        assert "disk full" in _wait(client, "error")["error"]
    assert cfg.models == [] and cfg.bline.image == ""


# -- a newer version -----------------------------------------------------------

NEWER = bline.BLineRelease("v9.9.9", f"ghcr.io/nxtlvlyt/b-line@sha256:{'9' * 64}", 1_000_000, "2027-01-02")


@pytest.mark.parametrize("image", ["ghcr.io/nxtlvlyt/b-line:v1.5.12", f"ghcr.io/someone/b-line@sha256:{'9' * 64}"])
def test_the_list_takes_exact_versions_only(image: str) -> None:
    with pytest.raises(ValueError, match="exact"):
        bline.BLineRelease("v1.0", image, 1, "2027-01-02")


def test_a_newer_version_is_offered_and_every_model_moves_to_it(
    hub: Hub, cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for entry in (ENTRY, GLIMMER):
        bline.register_bline_model(cfg, entry, gpu=cfg.gpus[0])
    cfg.bline.image = NEWEST.image
    with _client(cfg, tmp_path) as client:
        def versions() -> set[str]:
            return {arg for srv in client.app.state.router._servers.values() for arg in srv.plan.argv if "b-line@" in arg}

        assert client.get("/api/bline/catalog").json()["update"] == ""
        monkeypatch.setattr(bline, "BLINE_RELEASES", (NEWEST, NEWER))
        assert client.get("/api/bline/catalog").json()["update"] == "v9.9.9"
        body = {"model": ENTRY.id, "image": NEWEST.image}  # what an old page would still send
        assert client.post("/admin/bline/install", json=body, headers=HEADERS).status_code == 409

        real = bline._run
        monkeypatch.setattr(bline, "_run", MagicMock(side_effect=bline.HarnessInstallError("cut off")))
        client.post("/admin/bline/install", json={**body, "image": NEWER.image}, headers=HEADERS)
        assert "cut off" in _wait(client, "error")["error"]
        assert cfg.bline.image == NEWEST.image and load_config(tmp_path / "config.toml").bline.image != NEWER.image
        if sys.platform == "linux":
            assert versions() == {NEWEST.image}  # still whole, and still allowed to start
            assert bline.build_bline_launch_plan(cfg, cfg.models[0], cfg.gpus[0])

        monkeypatch.setattr(bline, "_run", real)
        assert client.get("/admin/bline/plan", params={"model": ENTRY.id}, headers=HEADERS).json()["updates"]
        client.post("/admin/bline/install", json={**body, "image": NEWER.image}, headers=HEADERS)
        _wait(client, "done")
        assert load_config(tmp_path / "config.toml").bline.image == NEWER.image
        if sys.platform == "linux":
            assert versions() == {NEWER.image}
        assert [call[-1] for call in hub.docker if call[:2] == ("image", "rm")] == [NEWEST.image]
        assert client.get("/api/bline/catalog").json()["update"] == ""


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Puts a list online, signed with a key made here in place of ours."""
    if shutil.which("ssh-keygen") is None:
        pytest.skip("needs ssh-keygen")
    key, online = tmp_path / "key", {}
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    signers = tmp_path / "signers"
    signers.write_text(f"{optimized_runtime.SIGNER_ID} {key.with_suffix('.pub').read_text()}")
    monkeypatch.setattr(optimized_runtime, "verify_signature", partial(optimized_runtime.verify_signature, allowed_signers=signers))

    def answer(request: httpx.Request) -> httpx.Response:
        data = online.get(str(request.url).removeprefix(bline.RELEASE_LIST_URL))
        return httpx.Response(404) if data is None else httpx.Response(200, content=data)

    real = httpx.Client
    monkeypatch.setattr(bline.httpx, "Client", lambda **_kw: real(transport=httpx.MockTransport(answer)))

    def publish(
        *releases: bline.BLineRelease, namespace: str = bline.RELEASE_LIST_NAMESPACE, serial: int = 5, **more: object
    ) -> dict[str, bytes]:
        path = tmp_path / "list"
        path.write_text(json.dumps({"serial": serial, "releases": [{**asdict(release), **more} for release in releases]}))
        path.with_suffix(".sig").unlink(missing_ok=True)
        subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", namespace, str(path)], check=True, capture_output=True)
        online.update({"": path.read_bytes(), ".sig": path.with_suffix(".sig").read_bytes()})
        return online

    return publish


def test_a_signed_list_adds_and_withdraws_versions(cfg: Config, published) -> None:
    published(NEWER)
    bline.refresh_releases(cfg)
    assert [release.version for release in bline.tried_releases(cfg)] == ["v9.9.9", NEWEST.version]
    published(replace(NEWER, withdrawn=True))
    bline.refresh_releases(cfg)
    assert bline.newest_release(cfg) == NEWEST
    cfg.bline.image = NEWER.image  # someone who has the bad one is offered the way back
    assert bline.update_offered(cfg) == NEWEST.version
    published(replace(NEWEST, withdrawn=True))
    bline.refresh_releases(cfg)
    assert bline.tried_releases(cfg) == () and bline.update_offered(cfg) == ""
    with pytest.raises(bline.BLineError, match="problem was found"):
        bline.install_plan(cfg, ENTRY)


@pytest.mark.parametrize("harm", [
    lambda online: online.update({"": online[""].replace(b"v9.9.9", b"v9.9.8")}),
    lambda online: online.pop(".sig"),
    lambda online: online.clear(),
], ids=["changed", "unsigned", "offline"])
def test_any_other_list_changes_nothing(cfg: Config, published, harm) -> None:
    harm(published(NEWER))
    bline.refresh_releases(cfg)
    assert bline.tried_releases(cfg) == bline.BLINE_RELEASES
    published(NEWER, namespace=optimized_runtime.SIGNING_NAMESPACE)  # signed by us, for something else
    bline.refresh_releases(cfg)
    assert bline.tried_releases(cfg) == bline.BLINE_RELEASES


def test_an_older_or_broken_list_doesnt_undo_a_withdrawal(cfg: Config, published) -> None:
    published(replace(NEWEST, withdrawn=True), a_later_field=1)
    bline.refresh_releases(cfg)
    assert bline.tried_releases(cfg) == ()
    published(NEWER, serial=4)
    bline.refresh_releases(cfg)
    for wrong in ({"size": "12"}, {"size": -1}, {"withdrawn": "false"}, {"image": "x"}):
        published(NEWER, serial=6, **wrong)
        bline.refresh_releases(cfg)
        assert bline.tried_releases(cfg) == (), wrong


@pytest.mark.parametrize("text", ['{"serial": 1e999}', "[" * 100_000, "[]", '{"releases": [1]}', ""])
def test_a_damaged_list_on_disk_is_skipped(cfg: Config, published, text: str) -> None:
    published(NEWER)
    path = Path(cfg.paths.state_dir) / bline.RELEASE_LIST
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    assert bline.tried_releases(cfg) == bline.BLINE_RELEASES
    bline.refresh_releases(cfg)
    assert bline.newest_release(cfg) == NEWER


def test_a_failed_look_counts_for_the_day(cfg: Config, published) -> None:
    published(NEWER).clear()
    bline.refresh_releases(cfg)
    published(NEWER)
    bline.refresh_releases(cfg, max_age=3600)
    assert bline.tried_releases(cfg) == bline.BLINE_RELEASES
    bline.refresh_releases(cfg)
    assert bline.newest_release(cfg) == NEWER


def test_the_list_is_fetched_by_itself_only_for_those_who_asked_for_update_checks(
    hub: Hub, cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[float] = []
    monkeypatch.setattr("arc_llama.api.updates.refresh_releases", lambda _cfg, max_age: fetched.append(max_age))
    monkeypatch.setattr("arc_llama.api.updates.check_for_update", AsyncMock(return_value=None))
    cfg.bline.image = NEWEST.image
    with _client(cfg, tmp_path) as client:
        client.get("/admin/update-notice", headers=HEADERS)
        assert fetched == []
        cfg.server.check_updates = True
        client.get("/admin/update-notice", headers=HEADERS)
        assert fetched == [86400]


# -- taking it off again ------------------------------------------------------


def test_remove_leaves_nothing_of_ours_and_everything_else(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    model, _record = _ready(hub, cfg)
    state, root = Path(cfg.paths.state_dir), tmp_path / "models" / "bline"
    for path in (state / "bline-cache" / "experts" / "rank", state / "bline-keys" / "a.key", state / "chats" / "mine.json",
                 root / GLIMMER.id / GLIMMER.folder / "config.json.part", tmp_path / "models" / "other.gguf"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 10)
    cfg.bline.image = NEWEST.image
    with _client(cfg, tmp_path) as client:
        def catalog() -> dict:
            return client.get("/api/bline/catalog").json()

        assert catalog()["removable_bytes"] == 0
        assert client.post("/admin/bline/remove", json={}).status_code in (401, 403)
        still = client.post("/admin/bline/remove", json={}, headers=HEADERS)
        assert still.status_code == 409 and "Delete it first" in still.json()["detail"]
        assert client.request("DELETE", f"/admin/library/models/{model.name}?delete_files=true", headers=HEADERS).status_code == 200
        assert catalog()["removable_bytes"] > NEWEST.size + 30

        (root / "mine.txt").write_text("not theirs")
        hub.busy = True
        kept = client.post("/admin/bline/remove", json={}, headers=HEADERS).json()["kept"]
        assert len(kept) == 2 and NEWEST.image in kept[0] and kept[1] == str(root)
        assert cfg.bline.image == NEWEST.image
        hub.busy = False
        path = tmp_path / "config.toml"
        without = path.read_text()
        fresh = load_config(path)
        fresh.models = [model]
        fresh.save(path)
        assert client.post("/admin/bline/remove", json={}, headers=HEADERS).status_code == 409  # added from a terminal
        path.write_text(without)
        hub.off = True
        assert NEWEST.image in client.post("/admin/bline/remove", json={}, headers=HEADERS).json()["kept"][0]
        hub.off = False
        client.app.state.bline_installer.removing = True
        body = {"model": ENTRY.id, "image": NEWEST.image}
        for path in ("install", "remove"):
            assert client.post(f"/admin/bline/{path}", json=body, headers=HEADERS).status_code == 409
        client.app.state.bline_installer.removing = False
        (root / "mine.txt").unlink()
        assert client.post("/admin/bline/remove", json={}, headers=HEADERS).json() == {"kept": []}
        assert catalog()["removable_bytes"] == 0
    assert load_config(tmp_path / "config.toml").bline.image == ""
    assert not root.exists() and not [path for path in state.glob("bline*") if path.name != bline.RELEASE_LIST]
    assert (state / "chats" / "mine.json").exists() and (tmp_path / "models" / "other.gguf").exists()


@pytest.mark.parametrize("where", ["mine", "models/mine"])
def test_remove_never_follows_a_link(hub: Hub, cfg: Config, tmp_path: Path, where: str) -> None:
    mine = tmp_path / where
    mine.mkdir(parents=True)
    (mine / "config.json").write_text("{}")
    (mine / "rank").write_text("mine too")
    folder = tmp_path / "models" / "bline" / ENTRY.id / ENTRY.folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.symlink_to(mine, target_is_directory=True)
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / "bline-cache").symlink_to(mine, target_is_directory=True)
    except OSError:
        pytest.skip("this PC can't make links")
    assert bline.remove_bline(cfg) == [str(tmp_path / "models" / "bline"), str(tmp_path / "state" / "bline-cache")]
    assert (mine / "config.json").exists() and (mine / "rank").exists()


def test_remove_from_a_terminal(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    hub.have_image, cfg.bline.image = True, NEWEST.image
    cfg.save(tmp_path / "config.toml")
    assert _cli(tmp_path, "runtime", "remove", "bline", answer="n").exit_code == 1
    assert load_config(tmp_path / "config.toml").bline.image == NEWEST.image
    done = _cli(tmp_path, "runtime", "remove", "bline", answer="y")
    assert done.exit_code == 0 and "Removed B-Line" in done.output, done.output
    assert load_config(tmp_path / "config.toml").bline.image == ""


def test_a_running_server_hears_of_a_terminal_update(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    with _client(cfg, tmp_path) as client:
        fresh = load_config(tmp_path / "config.toml")
        fresh.bline.image = NEWEST.image
        fresh.save(tmp_path / "config.toml")
        client.post("/admin/models/reload", headers=HEADERS)
        assert cfg.bline.image == NEWEST.image
        cfg.save(tmp_path / "config.toml")
    assert load_config(tmp_path / "config.toml").bline.image == NEWEST.image


# -- the command line ---------------------------------------------------------


def _cli(tmp_path: Path, *args: str, answer: str | None = None):
    return CliRunner().invoke(cli, ["--config", str(tmp_path / "config.toml"), *args], input=answer)


def test_add_asks_before_it_downloads(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    dry = _cli(tmp_path, "add", ENTRY.id, "--engine", "bline", "--dry-run")
    assert dry.exit_code == 0 and "nxtlvltech, not by Arc Llama" in dry.output
    assert f"Tried by us on {NEWEST.tried}" in dry.output
    assert _cli(tmp_path, "add", ENTRY.id, "--engine", "bline", answer="n\n").exit_code == 1
    assert hub.asked == []
    yes = _cli(tmp_path, "add", ENTRY.id, "--engine", "bline", answer="y\n")
    assert yes.exit_code == 0, yes.output
    assert load_config(tmp_path / "config.toml").models[0].engine == "bline"
    twice = _cli(tmp_path, "add", ENTRY.id, "--engine", "bline", "--yes")
    assert twice.exit_code == 1 and "already have" in twice.output


def test_add_tells_from_a_folder_which_model_it_holds(
    hub: Hub, cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = bline.BLineFiles("maker/other", "abc", (RuntimeAsset("config.json", "https://x", 99, "abc", "0" * 64),))
    monkeypatch.setattr(bline, "_load_file_list", lambda name: (
        {part: _files(part) for part in CONTENT} if name == GLIMMER.file_list else {"model": other, "drafter": other}))
    for part, files in CONTENT.items():
        for name, data in files.items():
            (tmp_path / part / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / part / name).write_bytes(data)
    done = _cli(tmp_path, "add", str(tmp_path / "model"), "--drafter", str(tmp_path / "drafter"), "--engine", "bline", "--yes")
    assert done.exit_code == 0, done.output
    assert hub.asked == []
    assert [m.bline_preset for m in load_config(tmp_path / "config.toml").models] == [GLIMMER.preset]


def test_changes_made_during_the_download_are_kept(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    path, reply = tmp_path / "config.toml", hub.answer

    def meanwhile(request: httpx.Request) -> httpx.Response:
        if not hub.asked and request.url.path.startswith("/maker/"):
            cfg.models.append(ModelConfig(name="new", path="/n.gguf", port=18080, gpu_pci_slot=SLOT))
            cfg.save(path)
        return reply(request)

    hub.answer = meanwhile  # type: ignore[method-assign]
    done = _cli(tmp_path, "add", ENTRY.id, "--engine", "bline", "--yes")
    assert done.exit_code == 0, done.output
    assert [(m.name, m.port) for m in load_config(path).models] == [("new", 18080), (ENTRY.id, 18081)]


def _ready(hub: Hub, cfg: Config) -> tuple[ModelConfig, Path]:
    """An installed model, and the list of its checked files."""
    bline.install_bline(cfg, ENTRY)
    model = bline.register_bline_model(cfg, ENTRY, gpu=cfg.gpus[0])
    time.sleep(0.02)  # a file system's clock ticks every few milliseconds
    return model, Path(cfg.paths.state_dir) / bline.CHECKED_FILES


def test_a_start_reads_only_what_changed(hub: Hub, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    model, record = _ready(hub, cfg)
    read: list[str] = []
    real = bline._sha256
    monkeypatch.setattr(bline, "_sha256", lambda path, on: read.append(path.name) or real(path, on))
    bline.check_files(model, record)
    assert read == []  # the install has just read them all
    (Path(model.path) / "config.json").touch()
    bline.check_files(model, record)
    bline.check_files(model, record)
    assert read == ["config.json"]
    record.write_text("broken")
    bline.check_files(model, record)
    assert sorted(read[1:]) == ["a.safetensors", "config.json", "d.safetensors"]


@pytest.mark.parametrize("harm, says", [
    (lambda root: (root / "runtime" / "a.safetensors").write_bytes(b"b" + b"a" * 4999), "changed since"),
    (lambda root: (root / "config.json").unlink(), "is missing"),
    (lambda root: (root / "extra.json").write_text("{}"), "extra.json"),
    (lambda root: (root / ".hidden.safetensors").write_text("x"), "hidden"),
    (lambda root: (root / "more").symlink_to(root.parent, target_is_directory=True), "more"),
], ids=["one byte", "missing", "extra", "hidden", "linked folder"])
def test_nothing_starts_on_files_that_arent_the_listed_ones(hub: Hub, cfg: Config, harm, says: str) -> None:
    model, record = _ready(hub, cfg)
    try:
        harm(Path(model.path))
    except OSError:
        pytest.skip("this PC can't make links")
    with pytest.raises(bline.BLineError, match=says):
        bline.check_files(model, record)


def test_install_runtime_puts_a_changed_file_right(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    model, record = _ready(hub, cfg)
    cfg.save(tmp_path / "config.toml")
    (Path(model.path) / "config.json").write_bytes(b"[]")
    hub.asked.clear()
    done = _cli(tmp_path, "install-runtime", "--engine", "bline")
    assert done.exit_code == 0, done.output
    assert hub.asked == ["config.json"]
    bline.check_files(model, record)


def test_a_broken_folder_of_ones_own_doesnt_hold_up_an_update(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    cfg.models = [ModelConfig(name="x", path=str(mine), drafter_path=str(mine), port=1, gpu_pci_slot=SLOT, engine="bline",
                              bline_preset=ENTRY.preset)]
    cfg.save(tmp_path / "config.toml")
    done = _cli(tmp_path, "install-runtime", "--engine", "bline")
    assert done.exit_code == 1 and "x: " in done.output
    assert load_config(tmp_path / "config.toml").bline.image == NEWEST.image and list(mine.iterdir()) == []


def test_install_runtime_has_no_way_around_the_pin(hub: Hub, cfg: Config, tmp_path: Path) -> None:
    done = _cli(tmp_path, "install-runtime", "--engine", "bline")
    assert done.exit_code == 0, done.output
    assert [call for call in hub.docker if call[0] == "pull"] == [("pull", NEWEST.image)]
    assert hub.told == 1
    assert _cli(tmp_path, "install-runtime", "--engine", "bline", "--native").exit_code == 2


# -- the page -----------------------------------------------------------------


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_page_asks_follows_the_job_and_survives_a_reload(tmp_path: Path) -> None:
    script = Path(__file__).parent / "fixtures" / "bline_page.mjs"
    done = subprocess.run([str(NODE), str(script)], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr[-3000:]


def test_the_page_has_every_part_the_script_uses() -> None:
    static = Path(sys.modules["arc_llama"].__file__ or "").parent / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "dashboard" / "bline.js").read_text(encoding="utf-8")
    for name in set(re.findall(r'el\("([^"]+)"\)', script)):
        assert f'id="{name}"' in page, name
    assert "innerHTML" not in script
    assert re.search(r'<div id="bline"[^>]* hidden>', page)
