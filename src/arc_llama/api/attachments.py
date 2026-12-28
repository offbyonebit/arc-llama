"""Chat Office text uploads reuse Work's optional readers without adding parsers."""
from __future__ import annotations

import asyncio
import io
import tempfile
import zipfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect

# Match the existing chat PDF upload limit; also bound the expanded Office archive.
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# Room for the multipart headers around the file.
_FORM_OVERHEAD_BYTES = 64 * 1024


@asynccontextmanager
async def uploaded_file(request: Request) -> AsyncIterator[UploadFile]:
    """Open the uploaded ``file``. Call it inside the route, once the caller is allowed.

    Never declare an ``UploadFile`` or form parameter on a route instead. FastAPI
    then writes the whole upload to disk before it runs the route's ``Depends``,
    so a caller without the admin token could fill the disk.
    """
    length = request.headers.get("content-length", "")
    if "transfer-encoding" in request.headers or not length.isdecimal():
        raise HTTPException(status_code=411, detail="Uploads must state their size (Content-Length)")
    if len(length) > 12 or int(length) > MAX_UPLOAD_BYTES + _FORM_OVERHEAD_BYTES:
        raise HTTPException(status_code=413, detail="The file must be under 50 MB")
    try:
        form = await request.form(max_files=1)
    except ClientDisconnect as exc:
        raise HTTPException(status_code=400, detail="The upload was cut off") from exc
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=422, detail="Send the document as a form field named 'file'")
        yield file
    finally:
        await form.close()


def _extract(content: bytes, suffix: str) -> str:
    from arc_llama.agent.documents import _READERS, _clip

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if sum(entry.file_size for entry in archive.infolist()) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Expanded document must be under 50 MB")
    with tempfile.TemporaryDirectory(prefix="arc-chat-document-") as folder:
        path = Path(folder) / ("upload" + suffix)
        path.write_bytes(content)
        return _clip(_READERS[suffix](path))


def register_attachment_routes(app: FastAPI, *, require_admin: Callable[..., Any]) -> None:
    @app.post("/admin/parse-document")
    async def parse_document(request: Request, _auth: None = Depends(require_admin)) -> dict[str, str]:
        from arc_llama.agent.tools import ToolError

        try:
            async with uploaded_file(request) as file:
                suffix = Path(file.filename or "").suffix.lower()
                if suffix not in {".docx", ".xlsx", ".pptx"}:
                    raise HTTPException(status_code=400, detail="Supported documents: .docx, .xlsx and .pptx")
                content = await file.read(MAX_UPLOAD_BYTES + 1)
                if len(content) > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Document must be under 50 MB")
                text = await asyncio.to_thread(_extract, content, suffix)
                return {"filename": file.filename or "document", "text": text}
        except HTTPException:
            raise
        except ToolError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Could not read this Office document") from exc
