"""Verify docs links, docs/README.md index coverage, and troubleshooting error strings."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
SRC_DIR = ROOT / "src" / "arc_llama"

_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_ERROR_LINE_RE = re.compile(r"^>\s+\*\*Error:\*\*\s+`([^`]+)`\s*$")


def _slugify(heading: str) -> str:
    heading = re.sub(r"<[^>]+>", "", heading).strip().lower()
    heading = heading.replace("`", "")
    heading = re.sub(r"[^\w\s-]", "", heading)
    return re.sub(r"-+", "-", re.sub(r"\s+", "-", heading)).strip("-")


def _anchors_for(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    anchors = set(re.findall(r'<a\s+(?:name|id)=["\']([^"\']+)["\']', text))
    seen: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            base = _slugify(match.group(2))
            count = seen.get(base, -1) + 1
            seen[base] = count
            anchors.add(base if count == 0 else f"{base}-{count}")
    return anchors


def _strip_fenced_blocks(text: str) -> str:
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if fence is None:
            match = re.match(r"(`{3,}|~{3,})", stripped)
            if match:
                fence = match.group(1)
                out.append("\n")
                continue
            out.append(line)
        else:
            if stripped.startswith(fence) and stripped.strip(fence[0]).strip() == "":
                fence = None
            out.append("\n")
    return "".join(out)


def test_all_intra_repo_doc_links_and_anchors_resolve() -> None:
    md_files = [ROOT / "README.md", ROOT / "CHANGELOG.md"] + sorted(DOCS_DIR.rglob("*.md"))
    broken: list[str] = []
    for path in md_files:
        text = _strip_fenced_blocks(path.read_text(encoding="utf-8", errors="replace"))
        for match in _LINK_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            raw = " ".join(match.group(1).split()).split(" ", 1)[0]
            if not raw or raw.startswith("mailto:"):
                continue
            if raw.startswith("#"):
                target, fragment = path, raw[1:]
            elif raw.startswith(("http://", "https://")):
                gh = re.match(
                    r"https://github\.com/offbyonebit/arc-llama/(?:blob|tree)/main/([^#?]+)(?:#(.+))?",
                    raw,
                )
                if not gh:
                    continue
                target, fragment = ROOT / gh.group(1), gh.group(2)
                if not target.exists():
                    broken.append(f"{path.relative_to(ROOT)}:{lineno}: missing {raw}")
                    continue
            else:
                parts = raw.split("#", 1)
                rel_part = parts[0].split("?")[0]
                fragment = parts[1] if len(parts) > 1 else None
                target = (path.parent / rel_part).resolve() if rel_part else path
                if not target.exists():
                    broken.append(f"{path.relative_to(ROOT)}:{lineno}: missing {raw}")
                    continue
            if fragment and target.suffix == ".md":
                anchors = _anchors_for(target)
                if fragment not in anchors and fragment.lower() not in anchors:
                    broken.append(
                        f"{path.relative_to(ROOT)}:{lineno}: missing anchor #{fragment} in {target.relative_to(ROOT)}"
                    )
    assert not broken, "Broken doc links:\n" + "\n".join(broken)


def test_docs_index_lists_every_active_doc_page() -> None:
    index_text = (DOCS_DIR / "README.md").read_text(encoding="utf-8")
    linked = {
        match.group(1).split("#", 1)[0]
        for match in _LINK_RE.finditer(index_text)
        if not match.group(1).startswith(("http://", "https://", "#"))
    }
    expected = {
        str(p.relative_to(DOCS_DIR).as_posix())
        for p in sorted(DOCS_DIR.glob("*.md"))
        if p.name != "README.md"
    } | {
        str(p.relative_to(DOCS_DIR).as_posix())
        for p in sorted((DOCS_DIR / "integrations").glob("*.md"))
    }
    missing = sorted(expected - linked)
    assert not missing, f"docs/README.md is missing active docs: {missing}"


def test_troubleshooting_error_texts_exist_in_source() -> None:
    troubleshooting = (DOCS_DIR / "troubleshooting.md").read_text(encoding="utf-8")
    snippets = [
        match.group(1)
        for line in troubleshooting.splitlines()
        if (match := _ERROR_LINE_RE.match(line.strip()))
    ]
    assert len(snippets) >= 15, f"Expected >= 15 Arc Llama error snippets, found {len(snippets)}"
    assert "externally-managed-environment" not in snippets  # pip message, excluded explicitly

    haystack = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(SRC_DIR.rglob("*.py")) + sorted((SRC_DIR / "data").glob("*.json"))
    )
    missing = [snippet for snippet in snippets if snippet not in haystack]
    assert not missing, f"Error strings in docs/troubleshooting.md not found in src/: {missing}"
