"""Tests for PG18: unreadable/image-only PDF attachments return a clear 422 error."""

from __future__ import annotations

import sys
import types

import pytest
from fastapi.testclient import TestClient

from arc_llama.config import Config
from arc_llama.server import create_app


@pytest.mark.parametrize("pages", [[""], ["", "  ", "\t"]])
def test_parse_pdf_rejects_image_only_pdfs(monkeypatch: pytest.MonkeyPatch, pages: list[str]) -> None:
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakePdfReader:
        def __init__(self, _stream) -> None:
            self.pages = [FakePage(t) for t in pages]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    app = create_app(Config(), plugins=[])
    with TestClient(app) as client:
        resp = client.post(
            "/admin/parse-pdf",
            files={"file": ("scan.pdf", b"%PDF-1.4\nfake", "application/pdf")},
        )
    assert resp.status_code == 422
    assert resp.json()["detail"] == "This PDF is pictures only. Attach the pages as images."


def test_parse_pdf_accepts_pdf_with_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePage:
        def extract_text(self) -> str:
            return "Readable paragraph."

    class FakePdfReader:
        def __init__(self, _stream) -> None:
            self.pages = [FakePage()]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = FakePdfReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    app = create_app(Config(), plugins=[])
    with TestClient(app) as client:
        resp = client.post(
            "/admin/parse-pdf",
            files={"file": ("notes.pdf", b"%PDF-1.4\nfake", "application/pdf")},
        )
    assert resp.status_code == 200
    assert resp.json() == {"filename": "notes.pdf", "text": "Readable paragraph."}
