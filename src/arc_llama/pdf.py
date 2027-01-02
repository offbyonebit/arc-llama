"""Shared PDF text extraction helper for uploads and Messages API documents."""

from __future__ import annotations

import io

from fastapi import HTTPException

MAX_PDF_BYTES = 50 * 1024 * 1024


def load_pdf_reader():
    """Return pypdf.PdfReader or raise HTTPException(501) if pypdf is missing."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="PDF parsing is not available; install pypdf: pip install pypdf",
        ) from exc
    return PdfReader


def extract_pdf_text(data: bytes) -> str:
    """Extract concatenated page text from PDF bytes using optional pypdf.

    Raises HTTPException with 413 (too large), 501 (pypdf missing), or
    422 (corrupt/unparseable or image-only PDF).
    """
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be under 50 MB")
    reader_cls = load_pdf_reader()
    try:
        reader = reader_cls(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse PDF: {exc}") from exc
    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="This PDF is pictures only. Attach the pages as images.",
        )
    return text
