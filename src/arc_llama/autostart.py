"""Per-user Windows login startup and the console-free server entry point."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import locale
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import click

from arc_llama.config import default_state_dir

NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"
OWNER = "Arc Llama login startup v1: "
SYSTEMD_SERVICE_NAME = "arc-llama.service"
SYSTEMD_DESCRIPTION = "arc-llama OpenAI-compatible router"
SYSTEMD_MARKER = "# Managed by arc-llama autostart v1"
LINGER_HINT = "To keep running after logout (or start without logging in): loginctl enable-linger"

_LEGACY_SYSTEMD_UNIT_RE = re.compile(
    r"\A\[Unit\]\n"
    r"Description=[^\n]*\n"
    r"After=network\.target\n"
    r"\n"
    r"\[Service\]\n"
    r"Type=simple\n"
    r'ExecStart="(?:\\.|[^"\\\n])*" serve\n'
    r"Restart=on-failure\n"
    r"RestartSec=5\n"
    r"\n"
    r"\[Install\]\n"
    r"WantedBy=default\.target\n\Z"
)


def _system32(name: str) -> Path:
    return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name


def _text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\0" in data[:64]:
        return data.decode("utf-16-le", errors="replace")
    return data.decode(locale.getpreferredencoding(False), errors="replace")


def _run(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, input=b"", capture_output=True, check=False, timeout=30,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _check(result: subprocess.CompletedProcess[bytes]) -> None:
    if result.returncode:
        raise ValueError(_text(result.stderr or result.stdout).strip() or "Windows command failed")


def _identity(config: Path) -> tuple[str, str, str]:
    result = _run([str(_system32("whoami.exe")), "/user", "/fo", "csv", "/nh"])
    _check(result)
    rows = list(csv.reader(_text(result.stdout).splitlines()))
    sid = rows[0][1].strip() if rows and len(rows[0]) > 1 else ""
    if not re.fullmatch(r"S-\d+(?:-\d+)+", sid):
        raise ValueError("Could not determine the current Windows user SID")
    digest = hashlib.sha256((sid + "\n" + os.path.normcase(str(config))).encode()).hexdigest()
    return sid, "ArcLlama-" + digest[:16], OWNER + digest


def _command(config: Path, log: Path) -> tuple[str, str]:
    python = Path(sys.executable).absolute()
    windowed = python.with_name("pythonw.exe")
    args = subprocess.list2cmdline(["-m", "arc_llama.autostart", "--config", str(config), "--log-file", str(log)])
    if windowed.is_file():
        return str(windowed), args
    powershell = _system32("WindowsPowerShell") / "v1.0" / "powershell.exe"
    if not powershell.is_file():
        raise ValueError("pythonw.exe is missing and Windows PowerShell is unavailable for hidden startup")
    # Preserve native argument quoting inside literal PowerShell strings.
    exe = str(python).replace("'", "''")
    native_args = args.replace("'", "''")
    directory = str(config.parent if config.parent.is_dir() else Path.home()).replace("'", "''")
    script = f"$p = Start-Process -FilePath '{exe}' -ArgumentList '{native_args}' -WorkingDirectory '{directory}' -WindowStyle Hidden -Wait -PassThru -ErrorAction Stop; exit $p.ExitCode"
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    return str(powershell), f"-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand {encoded}"


def _xml(config: Path, sid: str, marker: str, command: str, arguments: str) -> bytes:
    root = ET.Element("Task", {"xmlns": NS, "version": "1.2"})
    ET.SubElement(ET.SubElement(root, "RegistrationInfo"), "Description").text = marker
    trigger = ET.SubElement(ET.SubElement(root, "Triggers"), "LogonTrigger")
    ET.SubElement(trigger, "Enabled").text = "true"
    ET.SubElement(trigger, "UserId").text = sid
    principal = ET.SubElement(ET.SubElement(root, "Principals"), "Principal", {"id": "User"})
    for key, value in (("UserId", sid), ("LogonType", "InteractiveToken"), ("RunLevel", "LeastPrivilege")):
        ET.SubElement(principal, key).text = value
    settings = ET.SubElement(root, "Settings")
    for key, value in (("MultipleInstancesPolicy", "IgnoreNew"), ("DisallowStartIfOnBatteries", "false"),
                       ("StopIfGoingOnBatteries", "false"), ("ExecutionTimeLimit", "PT0S"), ("Enabled", "true")):
        ET.SubElement(settings, key).text = value
    action = ET.SubElement(ET.SubElement(root, "Actions", {"Context": "User"}), "Exec")
    for key, value in (("Command", command), ("Arguments", arguments),
                       ("WorkingDirectory", str(config.parent if config.parent.is_dir() else Path.home()))):
        ET.SubElement(action, key).text = value
    return ET.tostring(root, encoding="utf-16", xml_declaration=True)


def systemd_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def build_systemd_unit(executable: str, config: Path, description: str = SYSTEMD_DESCRIPTION) -> str:
    return (
        f"{SYSTEMD_MARKER}\n"
        "[Unit]\n"
        f"Description={description}\n"
        "After=network.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={systemd_quote(executable)} --config {systemd_quote(str(config))} serve\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def is_managed_systemd_unit(text: str) -> bool:
    if text.splitlines()[:1] == [SYSTEMD_MARKER]:
        return True
    return _LEGACY_SYSTEMD_UNIT_RE.fullmatch(text) is not None


def _run_systemctl(*args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    systemctl = shutil.which("systemctl")
    if not systemctl:
        raise ValueError("systemctl is not available")
    return subprocess.run(
        [systemctl, "--user", *args],
        input="",
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def _check_systemctl(result: subprocess.CompletedProcess[str]) -> None:
    if result.returncode:
        raise ValueError((result.stderr or result.stdout).strip() or "systemctl command failed")


def systemd_unit_dir() -> Path:
    default = Path.home() / ".config" / "systemd" / "user"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if not xdg:
        return default
    candidate = Path(xdg) / "systemd" / "user"
    if candidate == default:
        return default
    try:
        result = _run_systemctl("show", "-p", "UnitPath", timeout=15)
    except (OSError, subprocess.SubprocessError, ValueError):
        return default
    if result.returncode != 0:
        return default
    for line in result.stdout.splitlines():
        if line.startswith("UnitPath="):
            raw = line.split("=", 1)[1].strip()
            candidate_str = str(candidate)
            candidate_resolved = candidate.resolve()
            for entry in raw.split():
                if entry == candidate_str or Path(entry).resolve() == candidate_resolved:
                    return candidate
            break
    return default


def _default_executable() -> str:
    arc = shutil.which("arc-llama")
    return arc if arc else str(Path(sys.argv[0]).resolve())


def _read_unit_state(unit_path: Path) -> tuple[bool, bool, str]:
    if not unit_path.exists() and not unit_path.is_symlink():
        return False, False, ""
    try:
        text = unit_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return True, False, ""
    return True, is_managed_systemd_unit(text), text


def _exec_start_from_unit(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("ExecStart="):
            return line.split("=", 1)[1]
    return ""


def _linux_autostart(action: str, config: Path, *, executable: Callable[[], str]) -> None:
    unit_dir = systemd_unit_dir()
    unit_path = unit_dir / SYSTEMD_SERVICE_NAME
    exists, owned, text = _read_unit_state(unit_path)
    if action == "status":
        if not exists:
            click.echo(f"{SYSTEMD_SERVICE_NAME}: not installed ({unit_path}).")
            return
        states = []
        for query in ("is-enabled", "is-active"):
            try:
                res = _run_systemctl(query, SYSTEMD_SERVICE_NAME, timeout=15)
                state = (res.stdout or res.stderr).strip().splitlines()[0] if (res.stdout or res.stderr).strip() else "unknown"
            except (OSError, subprocess.SubprocessError, ValueError):
                state = "unknown"
            states.append(state)
        click.echo(
            f"{SYSTEMD_SERVICE_NAME}: exists, {states[0]}, {states[1]} ({'managed' if owned else 'unmanaged'})."
        )
        click.echo(f"Unit: {unit_path}")
        exec_start = _exec_start_from_unit(text)
        if exec_start:
            click.echo(f"ExecStart: {exec_start}")
        return
    if exists and not owned:
        raise ValueError(f"Refusing to change unmanaged unit file: {unit_path}")
    if action == "disable":
        if not exists:
            click.echo(f"Nothing removed; {unit_path} does not exist.")
            return
        _check_systemctl(_run_systemctl("disable", "--now", SYSTEMD_SERVICE_NAME))
        unit_path.unlink()
        _check_systemctl(_run_systemctl("daemon-reload"))
        click.echo(f"Disabled and removed {SYSTEMD_SERVICE_NAME} ({unit_path}).")
        return
    unit = build_systemd_unit(executable(), config)
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    unit_path.write_text(unit, encoding="utf-8")
    _check_systemctl(_run_systemctl("daemon-reload"))
    _check_systemctl(_run_systemctl("enable", "--now", SYSTEMD_SERVICE_NAME))
    click.echo(f"Enabled {SYSTEMD_SERVICE_NAME} ({unit_path}).")
    exec_start = _exec_start_from_unit(unit)
    if exec_start:
        click.echo(f"ExecStart: {exec_start}")
    click.echo(LINGER_HINT)


def register_autostart_commands(
    cli: click.Group,
    *,
    is_windows: Callable[[], bool],
    is_linux: Callable[[], bool] | None = None,
    executable: Callable[[], str] | None = None,
) -> None:
    linux_check = is_linux if is_linux is not None else (lambda: sys.platform.startswith("linux"))
    resolve_exec = executable if executable is not None else _default_executable

    @cli.command("autostart")
    @click.argument("action", type=click.Choice(["enable", "disable", "status"]))
    @click.pass_context
    def autostart(ctx: click.Context, action: str) -> None:
        """Start automatically for the current user (Windows login task or Linux systemd --user)."""
        if not is_windows():
            if not linux_check():
                click.echo("Automatic login startup is unavailable here. Use arc-llama systemd.")
                return
            try:
                config = Path(ctx.obj["config_path"]).expanduser().resolve()
                _linux_autostart(action, config, executable=resolve_exec)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                raise click.ClickException(str(exc)) from exc
            return
        try:
            config = Path(ctx.obj["config_path"]).expanduser().resolve()
            sid, name, marker = _identity(config)
            tool = str(_system32("schtasks.exe"))
            query = _run([tool, "/Query", "/TN", name, "/XML"])
            task = ET.fromstring(_text(query.stdout)) if query.returncode == 0 else None
            owned = task is not None and task.findtext("t:RegistrationInfo/t:Description", namespaces={"t": NS}) == marker
            if action == "status":
                if task is None:
                    click.echo("Startup task not found or unavailable: " + _text(query.stderr or query.stdout).strip())
                    return
                enabled = task.findtext("t:Settings/t:Enabled", "true", {"t": NS}) != "false"
                enabled = enabled and task.findtext("t:Triggers/t:LogonTrigger/t:Enabled", "true", {"t": NS}) != "false"
                command = task.findtext("t:Actions/t:Exec/t:Command", "", {"t": NS})
                args = task.findtext("t:Actions/t:Exec/t:Arguments", "", {"t": NS})
                click.echo(f"{name}: exists, {'enabled' if enabled else 'disabled'} ({'managed' if owned else 'unmanaged'}).")
                click.echo("Command: " + subprocess.list2cmdline([command]) + " " + args)
                return
            if task is not None and not owned:
                raise ValueError("Refusing to change an unmanaged task with this name")
            if action == "disable":
                if task is None:
                    click.echo("Nothing removed; no readable startup task was found. " + _text(query.stderr or query.stdout).strip())
                    return
                _check(_run([tool, "/Delete", "/TN", name, "/F"]))
                click.echo("Removed the login startup task; an already running server continues until stopped.")
                return
            log = default_state_dir() / "autostart" / (name + ".log")
            command, args = _command(config, log)
            with tempfile.TemporaryDirectory(prefix="arc-autostart-") as folder:
                definition = Path(folder) / "task.xml"
                definition.write_bytes(_xml(config, sid, marker, command, args))
                # A failed query never authorizes overwriting an unreadable task.
                _check(_run([tool, "/Create", "/TN", name, "/XML", str(definition), *(["/F"] if owned else [])]))
            click.echo(f"Enabled {name} for your next Windows login.")
            click.echo("Command: " + subprocess.list2cmdline([command]) + " " + args)
            click.echo(f"Log: {log}")
        except (OSError, subprocess.SubprocessError, ValueError, ET.ParseError) as exc:
            raise click.ClickException(str(exc)) from exc


def _serve(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Background server entry point")
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-file", required=True, type=Path)
    args = parser.parse_args(argv)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    from arc_llama.launcher import _rotate_log

    _rotate_log(args.log_file)
    with args.log_file.open("a", encoding="utf-8", buffering=1) as log, open(os.devnull, encoding="utf-8") as stdin:
        previous = sys.stdin, sys.stdout, sys.stderr, sys.argv
        sys.stdin, sys.stdout, sys.stderr = stdin, log, log
        sys.argv = ["arc-llama", "--config", args.config, "serve"]
        try:
            # pythonw has no standard streams; configure them before Rich and uvicorn import.
            from arc_llama.cli import main

            main()
        finally:
            sys.stdin, sys.stdout, sys.stderr, sys.argv = previous


if __name__ == "__main__":
    _serve()
