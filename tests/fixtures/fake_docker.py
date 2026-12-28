#!/usr/bin/env python3
"""A stand-in for `docker` whose containers are real processes that outlive the `docker run` that made them.

FAKE_DOCKER is its folder. The engine reads FAKE_LOAD (seconds to load) and FAKE_CRASH.
"""

import fcntl
import http.server
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["FAKE_DOCKER"])


def alive(name: str) -> bool:
    """The engine holds a lock on its own file for as long as it lives."""
    try:
        with open(ROOT / name, "a") as mark:
            fcntl.flock(mark, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True


def engine(name: str, has_init: bool, key: str) -> None:
    signal.alarm(60)  # a broken test can't leave this running
    (ROOT / f"{name}.pid").write_text(str(os.getpid()))
    mark = open(ROOT / name, "a")
    fcntl.flock(mark, fcntl.LOCK_EX)
    Path("/proc/self/comm").write_text("xenithium-serve")
    port = int(sys.argv[sys.argv.index("--port") + 1])
    if os.environ.get("FAKE_CRASH"):
        sys.exit("engine: no usable card")
    # B-Line only listens to "stop" once it has loaded. As a container's first process it
    # ignores it until then, unless --init puts a small process in front.
    signal.signal(signal.SIGTERM, signal.SIG_DFL if has_init else signal.SIG_IGN)
    loaded_at = time.time() + float(os.environ.get("FAKE_LOAD", "0"))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200 if time.time() >= loaded_at else 503)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200 if self.headers["Authorization"] == f"Bearer {key}" else 401)
            self.send_header("Access-Control-Allow-Origin", "*")  # as B-Line does
            self.send_header("Content-Length", "0")
            self.end_headers()

    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main(argv: list[str]) -> int:
    if argv[0] == "--engine":
        engine(argv[1], argv[2] == "1", argv[3])
        return 0
    if (ROOT / "hang").exists():
        time.sleep(30)
    if (ROOT / "down").exists() and argv[0] != "run":
        print("Cannot connect to the Docker daemon", file=sys.stderr)
        return 1
    if argv[0] == "run":
        name = argv[argv.index("--name") + 1]
        if alive(name):
            print(f"Conflict. The container name {name} is already in use", file=sys.stderr)
            return 125
        mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"]
        key_file = Path(next(m for m in mounts if m.endswith(":/run/xen/api-key:ro")).split(":")[0])
        if not key_file.is_file():
            key_file.mkdir()  # as Docker does
            print("engine: refusing to start without a key", file=sys.stderr)
            return 1
        port = next(arg for arg in argv if arg.startswith("XEN_PORT=")).split("=")[1]
        proc = subprocess.Popen(
            [sys.executable, __file__, "--engine", name, str(int("--init" in argv)), key_file.read_text(), "--port", port],
            start_new_session=True,
        )
        signal.signal(signal.SIGTERM, lambda *_: proc.terminate())
        return 1 if proc.wait() else 0
    if argv[0] == "stop":
        name, wait = argv[-1], float(argv[argv.index("-t") + 1])
        if not alive(name):
            print("No such container", file=sys.stderr)
            return 1
        pid = int((ROOT / f"{name}.pid").read_text())
        os.kill(pid, signal.SIGTERM)
        deadline = time.time() + wait
        while alive(name) and time.time() < deadline:
            time.sleep(0.02)
        if alive(name):
            (ROOT / "killed").touch()
            os.kill(pid, signal.SIGKILL)
        return 0
    if argv[0] == "ps":
        name = argv[argv.index("--filter") + 1].removeprefix("name=^/").removesuffix("$").replace("\\", "")
        if alive(name):
            print("abc123")
    return 0


sys.exit(main(sys.argv[1:]))
