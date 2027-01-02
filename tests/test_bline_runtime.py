"""B-Line: its settings, its docker command, and how it lives next to the parts written for llama.cpp."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from arc_llama import bline_runtime as bline
from arc_llama import gpu_ownership
from arc_llama.autotune import Autotuner
from arc_llama.config import BLineConfig, Config, GPUConfig, ModelConfig, load_config
from arc_llama.failures import StartupFailureError
from arc_llama.launcher import LlamaServer, build_plan
from arc_llama.model_library import deletable_files, file_readiness
from arc_llama.preflight import preflight_launch
from arc_llama.router import Router
from arc_llama.runtime_update import pick_canary_model
from arc_llama.server import create_app
from arc_llama.tune import tune_model

SLOT = "0000:03:00.0"
NEWEST = bline.BLINE_RELEASES[0]
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="B-Line only runs on Linux")


def make_cfg(tmp_path: Path) -> Config:
    for folder in ("pack", "drafter"):
        (tmp_path / folder).mkdir()
    (tmp_path / "small.gguf").write_bytes(b"GGUF" + bytes(200_000))
    cfg = Config(gpus=[GPUConfig(pci_slot=SLOT, name="B60", vram_mb=24382, sycl_index=1, arch="battlemage")])
    cfg.paths.state_dir = str(tmp_path / "state")
    cfg.paths.models_dir = str(tmp_path / "models")
    cfg.server.admin_token = "secret"
    cfg.bline.image = NEWEST.image
    cfg.models = [
        ModelConfig(name="qwen4", path=str(tmp_path / "pack"), drafter_path=str(tmp_path / "drafter"), port=18990,
                    gpu_pci_slot=SLOT, engine="bline", bline_preset="qwen4-35b-a3b-24gb", aliases=["q"]),
        ModelConfig(name="llama", path=str(tmp_path / "small.gguf"), port=18991, gpu_pci_slot=SLOT),
    ]
    return cfg


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda name, **_k: f"/usr/bin/{name}")
    monkeypatch.setattr("arc_llama.bline_runtime._dri_group_ids", lambda: [44])
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0)
    return make_cfg(tmp_path)


def _env(argv: list[str]) -> dict[str, str | None]:
    pairs = [argv[i + 1].partition("=") for i, arg in enumerate(argv) if arg == "-e"]
    return {name: value if eq else None for name, eq, value in pairs}


# -- settings -----------------------------------------------------------------


def test_llama_cpp_users_see_nothing_of_bline_in_their_config(tmp_path: Path) -> None:
    saved = Config(models=[ModelConfig(name="m", path="/m.gguf", port=1, gpu_pci_slot=SLOT)]).to_toml_dict()
    assert "bline" not in saved
    assert not {"engine", "drafter_path", "bline_preset"} & set(saved["models"][0])


def test_a_config_from_the_first_version_still_loads(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[bline]\nmode = "docker"\nimage = "ghcr.io/nxtlvlyt/b-line:latest"\nbinary = ""\nwsl_distro = ""\n')
    assert load_config(path).bline.image.endswith(":latest")


@pytest.mark.parametrize("image", ["a b", "--privileged x", "x\n", 3])
def test_a_strange_image_is_refused(image: object) -> None:
    with pytest.raises(ValueError, match="bline.image"):
        BLineConfig(image=image)  # type: ignore[arg-type]


# -- the docker command -------------------------------------------------------


@LINUX
def test_the_container_is_pinned_closed_in_and_text_only(cfg: Config) -> None:
    model = cfg.models[0]
    model.env = {"HF_TOKEN": "hush", "XEN_VISION": "1", "XEN_SLOTS": "2"}
    plan = build_plan(cfg, model, cfg.gpus[0])
    line = " ".join(plan.argv)
    assert plan.argv[plan.argv.index("scripts/start-server.sh") - 1] == NEWEST.image
    for part in ("--pull=never", "--init", "--rm", "--cap-drop ALL", "no-new-privileges:true", "--ulimit core=0",
                 "-p 127.0.0.1:18990:18990", "--api-key-file /run/xen/api-key", ":/run/xen/api-key:ro"):
        assert part in line
    env = _env(plan.argv)
    assert (env["XEN_VISION"], env["XEN_MEDIA_URLS"], env["XEN_VISION_FFMPEG"]) == ("0", "0", "")
    assert env["ZE_AFFINITY_MASK"] == "1"
    assert "ONEAPI_DEVICE_SELECTOR" not in env
    # Docker reads these from its own environment, so the value is in no log or process list.
    assert env["HF_TOKEN"] is None and "hush" not in line
    assert plan.env["HF_TOKEN"] == "hush"
    assert plan.auth_token and plan.auth_token not in line


@LINUX
def test_a_small_pc_gets_the_low_memory_settings_unless_the_model_says_otherwise(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 31.0)
    cfg.models[0].env = {"XEN_PREFIX_CACHE_GIB": "5"}
    env = _env(build_plan(cfg, cfg.models[0], cfg.gpus[0]).argv)
    assert env["XEN_PLE_RESIDENT"] == "0"
    assert env["XEN_PREFIX_CACHE_GIB"] is None


@LINUX
def test_glimmer_starts_with_our_settings_for_its_card(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    glimmer = next(m for m in bline.BLINE_MODELS if m.settings)
    model, gpu = cfg.models[0], cfg.gpus[0]
    qwen4 = _env(build_plan(cfg, model, gpu).argv)
    assert qwen4["XEN_MODEL_ENV"] and not set(glimmer.settings) & set(qwen4)
    model.bline_preset = glimmer.preset
    plan = build_plan(cfg, model, gpu)
    env = _env(plan.argv)
    assert env["XEN_MODEL_ENV"] == ""  # no preset of theirs may change what we picked
    assert env.items() >= glimmer.settings.items() and env["XEN_DRAFTER_TREE_WIDE"] == "15"
    assert env["XEN_VISION"] == "0" and "scripts/start-server.sh" in plan.argv
    assert f"{model.path}:/models/models/{glimmer.folder}:ro" in plan.argv
    gpu.vram_mb = 32_624
    model.env = {"XEN_SLOTS": "2", "XEN_VISION": "1"}
    monkeypatch.setattr("arc_llama.bline_runtime._host_ram_gib", lambda: 31.0)
    env = _env(build_plan(cfg, model, gpu).argv)
    assert (env["XEN_DRAFTER_TREE_WIDE"], env["XEN_SLOTS"], env["XEN_VISION"]) == ("23", None, "0")


@LINUX
def test_two_arc_llamas_never_share_a_container_name(cfg: Config, tmp_path: Path) -> None:
    first = build_plan(cfg, cfg.models[0], cfg.gpus[0]).container
    cfg.paths.state_dir = str(tmp_path / "test-copy")
    assert build_plan(cfg, cfg.models[0], cfg.gpus[0]).container != first


@LINUX
@pytest.mark.parametrize(("change", "says"), [
    (lambda c: setattr(c.bline, "image", "ghcr.io/nxtlvlyt/b-line:latest"), "isn't one Arc Llama has tried"),
    (lambda c: setattr(c.bline, "image", NEWEST.image[:-4] + "0000"), "isn't one Arc Llama has tried"),
    (lambda c: setattr(c.bline, "image", ""), "isn't installed yet"),
    (lambda c: setattr(c.models[0], "bline_preset", "../../etc/x"), "no settings named"),
])
def test_only_an_approved_image_and_preset_start(cfg: Config, change, says: str) -> None:
    change(cfg)
    with pytest.raises(bline.BLineError, match=says):
        build_plan(cfg, cfg.models[0], cfg.gpus[0])


@LINUX
def test_bline_never_starts_without_its_key(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arc_llama.launcher.check_gpu_ownership", lambda *a, **k: None)
    started = MagicMock()
    monkeypatch.setattr("arc_llama.launcher.subprocess.Popen", started)
    plan = build_plan(cfg, cfg.models[0], cfg.gpus[0])
    assert plan.key_file is not None
    plan.auth_token = None
    with pytest.raises(bline.BLineError, match="without a key"):
        LlamaServer(plan).start()
    plan.auth_token = "k"
    monkeypatch.setattr("arc_llama.bline_runtime.os.open", MagicMock(side_effect=PermissionError))
    with pytest.raises(PermissionError):
        LlamaServer(plan).start()
    started.assert_not_called()


@LINUX
def test_the_key_file_is_private_and_replaces_the_folder_docker_leaves(tmp_path: Path) -> None:
    key = tmp_path / "keys" / "a.key"
    key.mkdir(parents=True)
    bline.write_key_file(key, "token")
    assert key.read_text() == "token"
    assert key.stat().st_mode & 0o777 == 0o600


# -- real starts and stops ----------------------------------------------------


@LINUX
@pytest.mark.parametrize(
    "scenario", ["reload", "switch", "two-models", "crash", "stop-while-loading", "died-while-loading", "two-copies",
                 "docker-down", "docker-hangs", "delete", "website", "changed-file", "withdrawn", "watchdog"]
)
def test_real_starts_and_stops(tmp_path: Path, scenario: str) -> None:
    if scenario == "died-while-loading" and shutil.which("pgrep") is None:
        pytest.skip("needs pgrep")
    probe = Path(__file__).parent / "fixtures" / "bline_probe.py"
    done = subprocess.run(
        [sys.executable, str(probe), str(tmp_path / "probe"), scenario], capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr[-3000:]


# -- next to llama.cpp --------------------------------------------------------


@LINUX
def test_a_missing_docker_leaves_the_other_models_working(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda *_a, **_k: None)
    router = Router(cfg)
    assert router.resolve("qwen4") is None
    assert router.resolve("llama") is not None


@LINUX
async def test_a_missing_docker_is_named_and_installing_it_is_enough(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda *_a, **_k: None)
    router = Router(cfg)
    with pytest.raises(StartupFailureError, match="needs Docker"):
        await router.ensure_active("qwen4")
    assert await router.rebuild_model("qwen4") == (False, False)
    monkeypatch.setattr("arc_llama.bline_runtime.shutil.which", lambda *_a, **_k: "/usr/bin/docker")
    assert await router.rebuild_model("qwen4") == (True, False)


@LINUX
def test_preflight_wants_the_model_folder(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("arc_llama.preflight._check_runtime", lambda *_a: None)
    monkeypatch.setattr("arc_llama.preflight._check_port", lambda *_a, **_k: None)
    model, gpu = cfg.models[0], cfg.gpus[0]
    plan = build_plan(cfg, model, gpu)
    preflight_launch(model, gpu, plan)
    Path(model.drafter_path).rmdir()
    with pytest.raises(StartupFailureError, match="not found"):
        preflight_launch(model, gpu, plan)


def _process(root: Path, pid: int, comm: str, port: int) -> None:
    (root / str(pid) / "fdinfo").mkdir(parents=True)
    (root / str(pid) / "comm").write_text(comm + "\n")
    (root / str(pid) / "cmdline").write_bytes(f"/opt/xenithium-server\0--host\0::\0--port\0{port}\0".encode())
    (root / str(pid) / "fdinfo" / "5").write_text(f"drm-pdev:\t{SLOT}\ndrm-total-vram0:\t9 GiB\n")


def test_the_card_check_knows_bline_and_leaves_our_own_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _process(tmp_path, 41, "xenithium-serve", 18990)
    monkeypatch.setattr(gpu_ownership, "_PROC_ROOT", tmp_path)
    monkeypatch.setattr(gpu_ownership, "sys", SimpleNamespace(platform="linux"))
    ours = gpu_ownership.container_engine_pids({18990})
    assert ours == {41}
    gpu_ownership.check_gpu_ownership(SLOT, ours)
    assert gpu_ownership.container_engine_pids({18991}) == set()
    with pytest.raises(StartupFailureError, match="PID 41"):
        gpu_ownership.check_gpu_ownership(SLOT)


def test_llama_cpp_upkeep_leaves_bline_models_alone(cfg: Config) -> None:
    canary = pick_canary_model(cfg)
    assert canary is not None and canary.name == "llama"
    tuner = Autotuner(cfg, MagicMock(), version="test")
    for _ in range(cfg.tune.min_uses + 1):
        tuner.bump_use("qwen4")
    assert tuner._pick_candidate() is None


async def test_tuning_bline_says_why_not(cfg: Config) -> None:
    report = await tune_model("http://127.0.0.1:1", "qwen4", cfg=cfg)
    assert report.error == bline.NO_TUNING


def test_the_page_gets_plain_sentences_for_tune_and_edit(cfg: Config, tmp_path: Path) -> None:
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    headers = {"Authorization": "Bearer secret"}
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        tune = client.post("/admin/tune/qwen4", headers=headers)
        assert (tune.status_code, tune.json()["detail"]) == (400, bline.NO_TUNING)
        edit = client.post("/admin/models/qwen4/edit", headers=headers, json={"ctx": 4096})
        assert edit.status_code == 400 and "B-Line sets itself up" in edit.json()["detail"]
        idle = client.post("/admin/models/qwen4/edit", headers=headers, json={"idle_unload_minutes": 5})
        assert idle.status_code == 200, idle.text
        assert cfg.models[0].recipe == {}
        vector = client.post("/v1/embeddings", headers=headers, json={"model": "qwen4", "input": "x"})
        assert vector.status_code == 400 and "no embeddings" in vector.json()["detail"]
        listed = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert "embedding" not in str(listed["qwen4"])
        assert listed["llama"]["metadata"]["capabilities"] == ["chat", "completion"]


def test_delete_takes_the_model_and_its_drafter_and_nothing_else(cfg: Config, tmp_path: Path) -> None:
    model, root = cfg.models[0], tmp_path / "models" / "bline" / "qwen4"
    model.path, model.drafter_path = str(root / "w4"), str(root / "drafter")
    files = bline.model_files(model)
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 2_000_000 if path.name == "model.safetensors" else b"x")
    assert file_readiness(model)["available"]
    keep = root.parent / "mine.txt"
    keep.write_text("not theirs")
    assert set(deletable_files(cfg, model)) == set(files) and len(files) == 66
    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        gone = client.request(
            "DELETE", "/admin/library/models/qwen4?delete_files=true", headers={"Authorization": "Bearer secret"},
        )
    assert gone.status_code == 200, gone.text
    assert gone.json()["deleted_files"] == 66 and gone.json()["freed_mb"] == 1
    assert not root.exists() and keep.exists()


@LINUX
def test_an_alias_reaches_bline_under_the_name_it_serves(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("arc_llama.launcher.stop_container", lambda *_a: True)
    sent: list[tuple[str | None, str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append((json.loads(request.content)["model"], request.headers["authorization"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})

    app = create_app(cfg, config_path=tmp_path / "config.toml")
    with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
        router = app.state.router
        srv = router._servers["qwen4"]

        async def ready(*_a: object, **_k: object):
            return cfg.models[0], srv

        monkeypatch.setattr(router, "ensure_active", ready)
        real = httpx.AsyncClient
        monkeypatch.setattr(
            "arc_llama.server.httpx.AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(respond)),
        )
        for name in ("qwen4", "q", "QWEN4"):
            client.post("/v1/chat/completions", json={"model": name, "messages": [{"role": "user", "content": "hi"}]})
    assert sent == [("qwen4", f"Bearer {srv.plan.auth_token}")] * 3


# -- requests that would keep B-Line busy for good, and where its key may go ---

TREE = {"$defs": {"node": {"type": "object", "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                                                            "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}}}},
        "$ref": "#/$defs/node"}
LOOP = {"$defs": {"a": {"anyOf": [{"$ref": "#/$defs/b"}, {"type": "null"}]}, "b": {"$ref": "#/$defs/a"}},
        "type": "object", "properties": {"x": {"$ref": "#/$defs/a"}}}
WIDE = {"$defs": {f"d{i}": {"anyOf": [{"$ref": f"#/$defs/d{i + 1}"}] * 2} for i in range(40)} | {"d40": {"type": "string"}},
        "$ref": "#/$defs/d0"}
LONG = {"$defs": {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(20_000)}, "$ref": "#/$defs/d0"}


def _asks(schema: dict) -> list[dict]:
    return [
        {"tools": [{"type": "function", "function": {"name": "t", "parameters": schema}}]},
        {"tools": [{"name": "t", "parameters": schema}]},
        {"response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": schema}}},
        {"guided_json": schema},
        {"guided_json": json.dumps(schema)},
        {"structured_outputs": {"json": schema}},
    ]


@pytest.mark.parametrize("schema", [LOOP, WIDE, LONG, {"$ref": "#"}], ids=["loop", "wide", "long", "itself"])
def test_a_schema_that_gets_nowhere_is_spotted_wherever_it_sits(schema: dict) -> None:
    assert [bline.endless_schema(body) for body in _asks(schema)] == [True] * 6


def test_trees_and_a_hundred_large_tools_are_fine() -> None:
    big = {"type": "object", "properties": {f"p{i}": {"type": "string", "description": "d", "enum": ["a", "b"]} for i in range(60)}}
    tools = [{"type": "function", "function": {"name": f"t{i}", "description": "{", "parameters": big}} for i in range(100)]
    assert not any(bline.endless_schema(body) for body in _asks(TREE))
    assert not bline.endless_schema({"tools": tools})
    assert not bline.endless_schema({"messages": [{"role": "user", "content": "hi"}], "tools": None})


def _nested_types(depth: int) -> dict:
    schema: dict = {}
    for _ in range(depth):
        schema = {"type": [schema, {}]}
    return schema


def _loop(name: str) -> dict:
    return {"$defs": {name: {"$ref": f"#/$defs/{name}"}}, "type": "object", "properties": {"x": {"$ref": f"#/$defs/{name}"}}}


def _tool(schema: dict, **around: object) -> dict:
    return {"type": "function", "function": {"name": "t", "parameters": schema}, **around}


FINE = {"$defs": {"a": {"type": "string"}, "b": {"type": "string"}}}


@pytest.mark.parametrize("body", [
    {"tools": [_tool(_loop("a/b"))]},
    {"tools": [_tool(_loop("a~1b"))]},
    {"tools": [_tool(_loop("a"), items=1)]},
    {"tools": [_tool({"$defs": {"a": {"$ref": "#/$defs/b"}}}), _tool({"$defs": {"b": {"$ref": "#/$defs/a"}}})], "tool_choice": "required"},
    {"guided_json": '{"$defs": {"a": {}, "a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}'},
    {"guided_json": "[" * 100_000},
    {"tools": [_tool({"$defs": {"a": {"$ref": "#/$defs/b"}}}), _tool({"$defs": {"b": {"$ref": "#/$defs/a"}}}, input_schema=FINE),
               {"function": {"parameters": FINE}}], "functions": [{"parameters": FINE}], "tool_choice": "required"},
    {"guided_json": r'{"$ref": "#/$defs/\ud801", "$defs": {"\ud800": {"$ref": "#/$defs/\ud801"}}}'},
    {"guided_json": {"type": ["object"] * 8, "properties": {"a": {"type": "string"}}}},
    {"tools": [_tool({"$defs": {"x": {}}, "anyOf": [{"$ref": "#/$defs/x"}] * 800}),
               _tool({"$defs": {"x": {"anyOf": [{"type": "string"}] * 600}}})], "tool_choice": "required"},
], ids=["slash in a name", "tilde in a name", "junk around it", "split over two tools", "a key twice", "too deep to read",
        "split, with a decoy", "half a character", "a type many times", "wide once merged"])
def test_a_loop_cant_hide_behind_how_bline_reads_a_schema(body: dict) -> None:
    assert bline.endless_schema(body)


@pytest.mark.parametrize("schema", [
    {"$defs": {"wide": {"anyOf": [1] * 200_000}}, "prefixItems": [{"$ref": "#/$defs/wide"}] * 1000},
    {"$defs": {"x": {}}, "prefixItems": [{"$ref": "#" + "/a" * 200_000}] * 1000},
    _nested_types(3000),
], ids=["wide", "long ref", "nested types"])
def test_the_check_itself_stays_quick(schema: dict) -> None:
    began = time.monotonic()
    bline.endless_schema({"guided_json": schema})
    assert time.monotonic() - began < 2


def test_a_chain_of_names_is_fine() -> None:
    chain = {"$defs": {f"d{i}": {"$ref": f"#/$defs/d{i + 1}"} for i in range(50)} | {"d50": {"type": "string"}}, "$ref": "#/$defs/d0"}
    assert not any(bline.endless_schema(body) for body in _asks(chain))


def test_an_object_in_between_is_enough() -> None:
    assert not any(bline.endless_schema(body) for body in _asks({"type": "object", "additionalProperties": {"$ref": "#"}}))


def test_only_bline_turns_an_endless_schema_down(cfg: Config) -> None:
    server = create_app(cfg)
    body = {"messages": [{"role": "user", "content": "hi"}], **_asks(LOOP)[0]}
    with TestClient(server) as client:
        for path, asked in (
            ("/v1/chat/completions", body),
            ("/v1/messages", {**body, "max_tokens": 5, "tools": [{"name": "t", "input_schema": LOOP}]}),
            ("/api/chat", {**body, "tools": [], "format": LOOP}),
        ):
            answer = client.post(path, json={"model": "q", **asked}, headers={"Authorization": "Bearer secret"})
            assert answer.status_code == 400 and "refers back to itself" in answer.text, (path, answer.text)
