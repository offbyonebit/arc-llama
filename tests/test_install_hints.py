from __future__ import annotations

import pytest
from rich.console import Console

from arc_llama.install_hint import detect_install_method, install_command


@pytest.mark.parametrize(
    ("prefix", "exe", "expected"),
    [
        ("/home/u/.local/share/pipx/venvs/arc-llama", "/home/u/.local/share/pipx/venvs/arc-llama/bin/python", "pipx"),
        ("C:\\Users\\u\\pipx\\venvs\\arc-llama", "C:\\Users\\u\\pipx\\venvs\\arc-llama\\Scripts\\python.exe", "pipx"),
        ("/home/u/.local/share/uv/tools/arc-llama", "/home/u/.local/share/uv/tools/arc-llama/bin/python", "uv"),
        ("C:\\Users\\u\\AppData\\Roaming\\uv\\tools\\arc-llama", "C:\\uv\\tools\\arc-llama\\Scripts\\python.exe", "uv"),
        ("/home/u/.local/share/pipx/venvs/arc-llama-dev", "/home/u/.local/share/pipx/venvs/arc-llama-dev/bin/python", "pip"),
        ("/home/u/.local/share/uv/tools/arc-llama-dev", "/home/u/.local/share/uv/tools/arc-llama-dev/bin/python", "pip"),
        ("/opt/venv", "/opt/venv/bin/python", "pip"),
    ],
)
def test_detect_install_method(prefix: str, exe: str, expected: str) -> None:
    assert detect_install_method(sys_prefix=prefix, sys_executable=exe) == expected


@pytest.mark.parametrize(
    ("prefix", "upgrade_cmd", "extra_cmd"),
    [
        ("/home/u/.local/share/pipx/venvs/arc-llama", "pipx upgrade arc-llama", 'pipx install --force "arc-llama[semantic,tui]"'),
        ("/home/u/.local/share/uv/tools/arc-llama", "uv tool upgrade arc-llama", 'uv tool install --upgrade "arc-llama[semantic,tui]"'),
        ("/opt/venv", "pip install -U arc-llama", 'pip install "arc-llama[semantic,tui]"'),
    ],
)
def test_install_command_preserves_existing_extras_and_uses_double_quotes(
    prefix: str, upgrade_cmd: str, extra_cmd: str
) -> None:
    assert install_command(upgrade=True, sys_prefix=prefix, sys_executable=prefix) == upgrade_cmd
    cmd = install_command("tui", sys_prefix=prefix, sys_executable=prefix, installed_extras=["semantic"])
    assert cmd == extra_cmd
    assert "'" not in cmd


def test_rich_console_keeps_brackets_literal() -> None:
    console = Console(record=True, width=120)
    cmd = install_command("tui", sys_prefix="/opt/venv", sys_executable="/opt/venv/bin/python", installed_extras=[])
    console.print(f"arc-llama TUI requires textual. Install with: {cmd}", style="red", markup=False)
    output = console.export_text()
    assert 'arc-llama[tui]' in output
    assert '"' in output


def test_detect_installed_extras_guards_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from arc_llama.install_hint import detect_installed_extras

    def fake_find_spec(name: str):
        if name == "textual":
            raise ValueError("textual.__spec__ is None")
        return object() if name == "fastembed" else None

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    assert detect_installed_extras() == ["semantic"]
