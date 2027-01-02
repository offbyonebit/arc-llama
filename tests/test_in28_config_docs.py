"""Verify docs/configuration.md lists every config, recipe, and env setting in the right table."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from arc_llama import config as cfg_mod
from arc_llama import recipes as rec_mod

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DOC = ROOT / "docs" / "configuration.md"
SRC_DIR = ROOT / "src" / "arc_llama"

_SECTION_CLASSES: dict[str, type] = {
    "[server]": cfg_mod.ServerConfig,
    "[paths]": cfg_mod.PathsConfig,
    "[tune]": cfg_mod.TuneConfig,
    "[workload]": cfg_mod.WorkloadConfig,
    "[agent]": cfg_mod.AgentConfig,
    "[bline]": cfg_mod.BLineConfig,
    "[[gpus]]": cfg_mod.GPUConfig,
    "[[models]]": cfg_mod.ModelConfig,
    "[[upstreams]]": cfg_mod.UpstreamConfig,
    "[[mcp_servers]]": cfg_mod.MCPServerConfig,
    "[[profiles]]": cfg_mod.ProfileConfig,
    "[models.recipe]": rec_mod.LaunchRecipe,
}

_MANAGED_MODEL_FIELDS = frozenset(
    {
        "tune_state",
        "tuned_at",
        "tune_fingerprint",
        "tune_error",
        "import_source",
        "import_link_path",
    }
)
_MANAGED_RECIPE_FIELDS = frozenset({"speculation_result"})
_EXTRA_USER_RECIPE_FIELDS = frozenset({"spec_draft_name", "split_gpus"})
_RUNTIME_ONLY_CONFIG_FIELDS = frozenset(
    {
        "unknown_keys",
        "file_admin_token",
        "admin_token_from_env",
        "model_saved_settings",
        "disk_base",
        "disk_path",
    }
)

_ENV_READ_PATTERNS = (
    re.compile(r"""(?:os\.)?environ\.(?:get|pop|setdefault)\([^)]*?(ARC_LLAMA_[A-Z0-9_]+)"""),
    re.compile(r"""(?:os\.)?environ\[\s*["'](ARC_LLAMA_[A-Z0-9_]+)["']\s*\]"""),
    re.compile(r"""["'](ARC_LLAMA_[A-Z0-9_]+)["']\s+in\s+(?:os\.)?environ"""),
    re.compile(r"""(?:os\.)?getenv\(\s*["'](ARC_LLAMA_[A-Z0-9_]+)["']"""),
    re.compile(r"""envvar\s*=\s*(?:\[[^\]]*)?["'](ARC_LLAMA_[A-Z0-9_]+)["']"""),
    re.compile(r"""RUN_SWITCH\s*=\s*["'](ARC_LLAMA_[A-Z0-9_]+)["']"""),
)


def _parse_section_tables(markdown: str) -> dict[str, set[str]]:
    """Return mapping of ``## heading`` -> first-column backticked names from its table."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in markdown.splitlines():
        heading = re.match(r"^##\s+(.+?)\s*$", line)
        if heading:
            current = heading.group(1).strip().strip("`")
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)

    parsed: dict[str, set[str]] = {}
    for title, lines in sections.items():
        names: set[str] = set()
        in_table = False
        header_skipped = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                if not in_table:
                    in_table = True
                    header_skipped = False
                    continue
                if not header_skipped:
                    if re.fullmatch(r"[\|\s:\-]+", stripped):
                        header_skipped = True
                        continue
                first_cell = stripped.split("|", 2)[1].strip()
                match = re.fullmatch(r"`([^`]+)`", first_cell)
                if match:
                    names.add(match.group(1))
            elif in_table and stripped:
                # Only read the first table in each section.
                break
        parsed[title] = names
    return parsed


def _parse_managed_table(markdown: str) -> set[tuple[str, str]]:
    """Return ``(section, setting)`` pairs from the 'Managed by Arc Llama' table."""
    in_section = False
    in_table = False
    header_skipped = False
    entries: set[tuple[str, str]] = set()
    for line in markdown.splitlines():
        heading = re.match(r"^##\s+(.+?)\s*$", line)
        if heading:
            if in_section:
                break
            in_section = heading.group(1).strip().startswith("Managed by Arc Llama")
            continue
        if not in_section:
            continue
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            if not in_table:
                in_table = True
                continue
            if not header_skipped and re.fullmatch(r"[\|\s:\-]+", stripped):
                header_skipped = True
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if len(cells) >= 2:
                setting_m = re.fullmatch(r"`([^`]+)`", cells[0])
                section_m = re.fullmatch(r"`([^`]+)`", cells[1])
                if setting_m and section_m:
                    entries.add((section_m.group(1), setting_m.group(1)))
        elif in_table and stripped:
            break
    return entries


def _code_env_vars() -> set[str]:
    found: set[str] = set()
    for path in sorted(SRC_DIR.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for pattern in _ENV_READ_PATTERNS:
            found.update(pattern.findall(text))
    return found


def _check_docs(
    markdown: str,
    *,
    section_fields: dict[str, set[str]],
    managed_fields: set[tuple[str, str]],
    env_vars: set[str],
) -> tuple[list[str], list[str]]:
    tables = _parse_section_tables(markdown)
    managed = _parse_managed_table(markdown)
    missing: list[str] = []
    stale: list[str] = []

    top_level = tables.get("Top-level", set())
    if "version" not in top_level:
        missing.append("Top-level.version")
    for name in sorted(top_level - {"version"}):
        stale.append(f"Top-level.{name}")

    for section, expected in section_fields.items():
        documented = tables.get(section)
        if documented is None:
            missing.append(f"section {section}")
            continue
        for name in sorted(expected - documented):
            missing.append(f"{section}.{name}")
        for name in sorted(documented - expected):
            stale.append(f"{section}.{name}")

    for pair in sorted(managed_fields - managed):
        missing.append(f"managed {pair[0]}.{pair[1]}")
    for pair in sorted(managed - managed_fields):
        stale.append(f"managed {pair[0]}.{pair[1]}")

    documented_env = tables.get("Environment variables", set())
    for name in sorted(env_vars - documented_env):
        missing.append(f"env.{name}")
    for name in sorted(documented_env - env_vars):
        stale.append(f"env.{name}")

    return missing, stale


def _expected_fields() -> tuple[dict[str, set[str]], set[tuple[str, str]]]:
    section_fields: dict[str, set[str]] = {}
    for section, cls in _SECTION_CLASSES.items():
        names = {f.name for f in dataclasses.fields(cls)}
        if section == "[[models]]":
            names -= _MANAGED_MODEL_FIELDS
        elif section == "[models.recipe]":
            names = (names | _EXTRA_USER_RECIPE_FIELDS) - _MANAGED_RECIPE_FIELDS
        section_fields[section] = names

    managed_fields = {("[[models]]", f) for f in _MANAGED_MODEL_FIELDS} | {
        ("[models.recipe]", f) for f in _MANAGED_RECIPE_FIELDS
    }
    return section_fields, managed_fields


def test_every_config_dataclass_is_checked() -> None:
    """Guard against adding a new dataclass in config.py without mapping its table."""
    covered = (set(_SECTION_CLASSES.values()) - {rec_mod.LaunchRecipe}) | {cfg_mod.Config}
    actual = {
        obj
        for obj in vars(cfg_mod).values()
        if dataclasses.is_dataclass(obj) and isinstance(obj, type) and obj.__module__ == cfg_mod.__name__
    }
    assert actual == covered
    config_fields = {f.name for f in dataclasses.fields(cfg_mod.Config)} - _RUNTIME_ONLY_CONFIG_FIELDS
    assert config_fields == {
        "version",
        "server",
        "paths",
        "tune",
        "workload",
        "agent",
        "bline",
        "gpus",
        "models",
        "upstreams",
        "mcp_servers",
        "profiles",
    }


def test_configuration_md_documents_every_setting_and_env_var() -> None:
    markdown = CONFIG_DOC.read_text(encoding="utf-8")
    section_fields, managed_fields = _expected_fields()
    env_vars = _code_env_vars()
    assert "ARC_LLAMA_ISSUE_URL" not in env_vars  # constant, not an env var
    missing, stale = _check_docs(
        markdown,
        section_fields=section_fields,
        managed_fields=managed_fields,
        env_vars=env_vars,
    )
    assert not missing, f"Undocumented settings: {missing}"
    assert not stale, f"Stale settings in docs/configuration.md: {stale}"


def test_checker_catches_fake_undocumented_setting_and_ignores_prose() -> None:
    markdown = CONFIG_DOC.read_text(encoding="utf-8") + "\nMentions `fake_prose_setting` in prose.\n"
    section_fields, managed_fields = _expected_fields()
    section_fields["[server]"] = set(section_fields["[server]"]) | {"fake_prose_setting"}
    env_vars = _code_env_vars() | {"ARC_LLAMA_FAKE_SWITCH"}
    missing, stale = _check_docs(
        markdown,
        section_fields=section_fields,
        managed_fields=managed_fields,
        env_vars=env_vars,
    )
    assert "[server].fake_prose_setting" in missing
    assert "env.ARC_LLAMA_FAKE_SWITCH" in missing
    assert not stale

    with pytest.raises(AssertionError):
        assert not missing

    with_stale = markdown.replace(
        "| `version` | `1` |",
        "| `fake_top` | `0` | Fake. | Never. |\n| `version` | `1` |",
        1,
    )
    missing2, stale2 = _check_docs(
        with_stale,
        section_fields=_expected_fields()[0],
        managed_fields=managed_fields,
        env_vars=_code_env_vars(),
    )
    assert not missing2
    assert "Top-level.fake_top" in stale2
