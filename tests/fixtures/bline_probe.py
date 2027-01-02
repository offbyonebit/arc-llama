"""Real starts and stops of a B-Line model against fake_docker.py. Every process here is our own."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import httpx

from arc_llama.bline_runtime import BLINE_MODELS, BLINE_RELEASES, BLineFiles
from arc_llama.config import Config, GPUConfig, ModelConfig
from arc_llama.failures import StartupFailureError
from arc_llama.gpu_ownership import container_engine_pids
from arc_llama.router import Router
from arc_llama.runtime import RuntimeAsset
from arc_llama.server import create_app

SLOT = "0000:03:00.0"
LLAMA_SERVER = '''#!{python}
import http.server, sys
if "--port" not in sys.argv: sys.exit(0)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Length", "16"); self.end_headers()
        self.wfile.write(b'{{"status": "ok"}}')
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


FILES = {"model": b"model", "drafter": b"drafter"}
LISTED = {
    part: BLineFiles("maker/repo", "abc", (RuntimeAsset("a.bin", "", len(data), "abc", hashlib.sha256(data).hexdigest()),))
    for part, data in FILES.items()
}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def make_config(root: Path) -> Config:
    ports = root / "ports.json"
    if not ports.exists():
        root.mkdir(parents=True, exist_ok=True)
        (root / "bin").mkdir()
        shutil.copy(Path(__file__).with_name("fake_docker.py"), root / "bin" / "docker")
        (root / "bin" / "docker").chmod(0o755)
        (root / "llama-server").write_text(LLAMA_SERVER.format(python=sys.executable))
        (root / "llama-server").chmod(0o755)
        (root / "model").mkdir()
        (root / "drafter").mkdir()
        for part, data in FILES.items():
            (root / part / "a.bin").write_bytes(data)
        (root / "small.gguf").write_bytes(b"GGUF" + bytes(200))
        ports.write_text(json.dumps([free_port(), free_port()]))
    os.environ["FAKE_DOCKER"] = str(root)
    os.environ["PATH"] = f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}"
    bline, llama = json.loads(ports.read_text())
    cfg = Config(gpus=[GPUConfig(pci_slot=SLOT, sycl_index=0, arch="battlemage", vram_mb=24382, name="B60")])
    cfg.paths.state_dir = str(root / "state")
    cfg.paths.llama_server = str(root / "llama-server")
    cfg.server.admin_token = "secret"
    cfg.bline.image = BLINE_RELEASES[0].image
    cfg.models = [
        ModelConfig(name="qwen4", path=str(root / "model"), drafter_path=str(root / "drafter"), port=bline,
                    gpu_pci_slot=SLOT, engine="bline", bline_preset="qwen4-35b-a3b-24gb"),
        ModelConfig(name="llama", path=str(root / "small.gguf"), port=llama, gpu_pci_slot=SLOT),
    ]
    return cfg


def engines(cfg: Config) -> set[int]:
    return container_engine_pids({cfg.models[0].port})


def answers(router: Router) -> bool:
    plan = router._servers["qwen4"].plan
    headers = {"Authorization": f"Bearer {plan.auth_token}"}
    return httpx.post(f"{plan.backend_url}/v1/chat/completions", json={}, headers=headers).status_code == 200


def gone(cfg: Config, router: Router) -> bool:
    key = router._servers["qwen4"].plan.key_file
    return not engines(cfg) and key is not None and not key.exists() and not (Path(cfg.paths.state_dir).parent / "killed").exists()


async def reload_model(cfg: Config) -> None:
    os.environ["FAKE_LOAD"] = "1"  # slow start
    router = Router(cfg)
    for _ in range(2):
        await router.ensure_active("qwen4")
        assert answers(router)
        assert await router.stop_one("qwen4")
        assert gone(cfg, router)


async def changed_file(cfg: Config) -> None:
    """A model file that isn't what was checked starts nothing, and the model works again once it's right."""
    router, path = Router(cfg), Path(cfg.models[0].path) / "a.bin"
    await router.ensure_active("qwen4")
    await router.stop_one("qwen4")
    path.write_bytes(b"m0del")
    try:
        await router.ensure_active("qwen4")
    except StartupFailureError as exc:
        assert "changed since it was checked" in exc.message, exc.message
    else:
        raise AssertionError("started on a changed file")
    assert gone(cfg, router)
    path.write_bytes(FILES["model"])
    await router.ensure_active("qwen4")
    assert answers(router)
    await router.shutdown()


async def withdrawn(cfg: Config) -> None:
    """A version that was withdrawn while Arc Llama runs isn't started again."""
    router = Router(cfg)
    await router.ensure_active("qwen4")
    await router.stop_one("qwen4")
    with mock.patch("arc_llama.bline_runtime.tried_releases", lambda _cfg: ()):
        try:
            await router.ensure_active("qwen4")
        except StartupFailureError as exc:
            assert "withdrawn" in exc.message, exc.message
        else:
            raise AssertionError("started a withdrawn version")
        assert gone(cfg, router)
    await router.ensure_active("qwen4")
    os.kill(router._servers["qwen4"].process.pid, signal.SIGKILL)  # the container stays, as when Arc Llama dies
    router._servers["qwen4"].process.wait()
    router._servers["qwen4"]._release_resident_lock()
    assert engines(cfg)
    with mock.patch("arc_llama.bline_runtime.tried_releases", lambda _cfg: ()):
        await Router(cfg).clear_leftovers()  # refused, but still ours to stop
    assert not engines(cfg)


async def watchdog(cfg: Config) -> None:
    """The restart after a crash checks what a normal load checks."""
    router, path = Router(cfg), Path(cfg.models[0].path) / "a.bin"
    await router.ensure_active("qwen4")
    await router.watchdog.tick()
    path.write_bytes(b"m0del")
    pid = int(next(Path(cfg.paths.state_dir).parent.glob("*.pid")).read_text())
    os.kill(pid, signal.SIGKILL)
    router._servers["qwen4"].process.wait()
    await router.watchdog.tick()
    assert not engines(cfg) and "changed since" in (router.watchdog.error("qwen4") or "")
    path.write_bytes(FILES["model"])
    router.watchdog.states["qwen4"].next_attempt = 0
    await router.watchdog.tick()
    assert answers(router)
    await router.shutdown()


async def switch(cfg: Config) -> None:
    router = Router(cfg)
    for _ in range(3):
        await router.ensure_active("qwen4")
        assert answers(router) and router.running_models() == ["qwen4"]
        await router.ensure_active("llama")
        assert gone(cfg, router) and router.running_models() == ["llama"]
    await router.shutdown()


async def two_models(cfg: Config) -> None:
    glimmer = next(m for m in BLINE_MODELS if m.settings)
    cfg.models.append(replace(cfg.models[0], name="glimmer", bline_preset=glimmer.preset, port=free_port()))
    ports = {m.name: m.port for m in cfg.models}
    router = Router(cfg)
    for name in ("qwen4", "glimmer", "qwen4", "glimmer", "llama"):
        await router.ensure_active(name)
        assert router.running_models() == [name]
        for other in ("qwen4", "glimmer"):
            assert len(container_engine_pids({ports[other]})) == (other == name), (name, other)
    await router.shutdown()


async def crash(cfg: Config) -> None:
    os.environ["FAKE_CRASH"] = "1"
    router = Router(cfg, log_dir=Path(cfg.paths.state_dir))
    try:
        await router.ensure_active("qwen4")
    except StartupFailureError as exc:
        assert exc.message.startswith("B-Line exited"), exc.message
        assert "no usable card" in exc.details["log_tail"]
    else:
        raise AssertionError("a crash went unnoticed")
    assert gone(cfg, router)
    del os.environ["FAKE_CRASH"]
    router = Router(cfg)
    await router.ensure_active("qwen4")
    assert answers(router)
    await router.shutdown()
    assert gone(cfg, router)


async def stop_while_loading(cfg: Config) -> None:
    for delay in (0.0, 0.05, 1.0):
        os.environ["FAKE_LOAD"] = "60"
        router = Router(cfg)
        load = asyncio.create_task(router.ensure_active("qwen4"))
        while not router._servers["qwen4"].is_running:
            await asyncio.sleep(0.01)
        await asyncio.sleep(delay)
        began = time.monotonic()
        await router.stop_one("qwen4", force=True)
        assert time.monotonic() - began < 8
        try:
            await load
        except StartupFailureError:
            pass
        assert gone(cfg, router), delay


async def died_while_loading(cfg: Config) -> None:
    os.environ["FAKE_LOAD"] = "60"
    child = subprocess.Popen([sys.executable, __file__, str(Path(cfg.paths.state_dir).parent), "load-forever"])
    while not engines(cfg):
        await asyncio.sleep(0.05)
    # Take `docker run` first, as when the whole session is killed, so nothing passes the news on.
    docker_run = int(subprocess.check_output(["pgrep", "-P", str(child.pid)]).split()[0])
    os.kill(docker_run, signal.SIGKILL)
    child.kill()
    child.wait()
    assert engines(cfg), "the stand-in should leave its container running"
    os.environ["FAKE_LOAD"] = "0"
    router = Router(cfg)
    await router.clear_leftovers()
    assert not engines(cfg)
    await router.ensure_active("qwen4")
    assert answers(router)
    # Now only `docker run` dies, and either model has to load after it.
    for name in ("qwen4", "llama"):
        os.kill(router._servers["qwen4"].process.pid, signal.SIGKILL)
        router._servers["qwen4"].process.wait()
        assert engines(cfg)
        await router.ensure_active(name)
        assert len(engines(cfg)) == (name == "qwen4")
    await router.shutdown()
    assert gone(cfg, router)


async def two_copies(cfg: Config) -> None:
    for single in (True, False):
        cfg.server.single_resident = single
        router = Router(cfg)
        await router.ensure_active("qwen4")
        await Router(cfg).clear_leftovers()  # a second Arc Llama starting up
        assert answers(router), single
        await router.shutdown()


async def docker_down(cfg: Config) -> None:
    root = Path(cfg.paths.state_dir).parent
    router = Router(cfg)
    await router.ensure_active("qwen4")
    (root / "down").touch()
    for step in (lambda: router.stop_one("qwen4"), lambda: router.ensure_active("llama")):
        try:
            await step()
        except StartupFailureError as exc:
            assert "has not exited" in exc.message, exc.message
        else:
            raise AssertionError("said it stopped an engine that is still running")
        assert engines(cfg)
        if router._servers["qwen4"].is_running:  # and now `docker run` dies too
            os.kill(router._servers["qwen4"].process.pid, signal.SIGKILL)
            router._servers["qwen4"].process.wait()
    (root / "down").unlink()
    await router.ensure_active("llama")
    assert gone(cfg, router)
    await router.shutdown()
    # With no engine left, a dead Docker keeps nobody waiting.
    (root / "down").touch()
    await Router(cfg).ensure_active("llama")


async def docker_hangs(cfg: Config) -> None:
    (Path(cfg.paths.state_dir).parent / "hang").touch()
    cfg.models.append(replace(cfg.models[0], name="again", port=free_port()))
    began = time.monotonic()
    await Router(cfg).clear_leftovers()
    assert time.monotonic() - began < 10


async def delete(cfg: Config) -> None:
    app = create_app(cfg, config_path=Path(cfg.paths.state_dir).parent / "config.toml")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 5))
    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        router, port = app.state.router, cfg.models[0].port
        await router.ensure_active("qwen4")
        os.kill(router._servers["qwen4"].process.pid, signal.SIGKILL)
        router._servers["qwen4"].process.wait()
        assert engines(cfg)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", timeout=30) as client:
            reply = await client.delete("/admin/library/models/qwen4", headers={"Authorization": "Bearer secret"})
        assert reply.status_code == 200, reply.text
        assert not container_engine_pids({port})


async def website(cfg: Config) -> None:
    """A website gets nothing from B-Line, whichever port it tries, and B-Line's key goes to no proxy."""
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        os.environ[name] = f"http://127.0.0.1:{free_port()}"  # nobody there, so using it fails
    for name in ("NO_PROXY", "no_proxy"):
        os.environ.pop(name, None)
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 5))
    async with app.router.lifespan_context(app):
        await app.state.started.wait()
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:11437", timeout=30) as client:
            for stream in (False, True):
                body = {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
                text = {"Origin": "https://evil.example", "Content-Type": "text/plain"}
                refused = await client.post("/v1/chat/completions", content=json.dumps(body), headers=text)
                assert refused.status_code == 403, refused.text
                assert bool(engines(cfg)) == stream  # and it loads nothing
                reply = await client.post("/v1/chat/completions", json=body)
                assert reply.status_code == 200, reply.text
                assert not any(name.startswith("access-control") for name in reply.headers), reply.headers
        url = app.state.router._servers["qwen4"].plan.backend_url
        async with httpx.AsyncClient(trust_env=False) as straight:
            assert (await straight.post(f"{url}/v1/chat/completions", json=body)).status_code == 401


async def load_forever(cfg: Config) -> None:
    await Router(cfg).ensure_active("qwen4")


async def main() -> None:
    cfg = make_config(Path(sys.argv[1]))
    with (
        mock.patch("arc_llama.launcher.host_memory_pressure", lambda *_a, **_kw: None),
        mock.patch("arc_llama.bline_runtime._host_ram_gib", lambda: 62.0),
        mock.patch("arc_llama.bline_runtime._load_file_list", lambda _name: LISTED),
    ):
        await {
            "reload": reload_model, "switch": switch, "two-models": two_models, "crash": crash, "stop-while-loading": stop_while_loading,
            "died-while-loading": died_while_loading, "two-copies": two_copies, "load-forever": load_forever,
            "docker-down": docker_down, "docker-hangs": docker_hangs, "delete": delete,
            "website": website, "changed-file": changed_file, "withdrawn": withdrawn, "watchdog": watchdog,
        }[sys.argv[2]](cfg)


asyncio.run(main())
