"""Office uploads exercise the existing readers with small, in-test documents."""
from __future__ import annotations

import asyncio
import io
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from arc_llama.api import attachments
from arc_llama.config import Config, PathsConfig, ServerConfig
from arc_llama.server import _require_admin, create_app

HEADERS = {"Authorization": "Bearer secret"}


@pytest.fixture
def client():
    app = FastAPI()
    app.state.cfg = Config(server=ServerConfig(admin_token="secret"))
    attachments.register_attachment_routes(app, require_admin=_require_admin)
    with TestClient(app) as client:
        yield client


def office(suffix):
    stream = io.BytesIO()
    if suffix == ".docx":
        docx = pytest.importorskip("docx")
        document = docx.Document()
        document.add_heading("Controlled Word title", 1)
        document.add_paragraph("A small Word attachment.")
        document.save(stream)
    elif suffix == ".xlsx":
        openpyxl = pytest.importorskip("openpyxl")
        book = openpyxl.Workbook()
        book.active.title = "Controlled totals"
        book.active.append(["Item", "Cost"])
        book.active.append(["Example", "=2+3"])
        book.save(stream)
        book.close()
    else:
        pptx = pytest.importorskip("pptx")
        presentation = pptx.Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[0])
        slide.shapes.title.text = "Controlled slide title"
        presentation.save(stream)
    return stream.getvalue()


@pytest.mark.parametrize("suffix,expected", [
    (".docx", "A small Word attachment."), (".xlsx", "=2+3"), (".pptx", "Controlled slide title"),
])
def test_office_upload_extracts_existing_reader_text(client, suffix, expected):
    response = client.post("/admin/parse-document", files={"file": ("controlled" + suffix, office(suffix))}, headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["filename"] == "controlled" + suffix
    assert expected in response.json()["text"]


def test_office_upload_auth_and_unsupported_or_corrupt(client):
    assert client.post("/admin/parse-document", files={"file": ("x.docx", b"x")}).status_code == 401
    assert client.post("/admin/parse-document", files={"file": ("x.exe", b"x")}, headers=HEADERS).status_code == 400
    assert client.post("/admin/parse-document", files={"file": ("x.docx", b"broken")}, headers=HEADERS).status_code == 422


def test_office_upload_bounds_compressed_and_expanded_size(client, monkeypatch):
    monkeypatch.setattr(attachments, "MAX_UPLOAD_BYTES", 1024)
    response = client.post("/admin/parse-document", files={"file": ("x.docx", b"x" * 1025)}, headers=HEADERS)
    assert response.status_code == 413
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "x" * 4096)
    assert len(stream.getvalue()) < 1024
    response = client.post("/admin/parse-document", files={"file": ("x.docx", stream.getvalue())}, headers=HEADERS)
    assert response.status_code == 413


def test_missing_optional_reader_is_clear(client, monkeypatch):
    from arc_llama.agent import documents
    from arc_llama.agent.tools import ToolError

    content = office(".docx")

    def missing(_module):
        raise ToolError("docx is not installed. " + documents.INSTALL_HINT)

    monkeypatch.setattr(documents, "_library", missing)
    response = client.post("/admin/parse-document", files={"file": ("x.docx", content)}, headers=HEADERS)
    assert response.status_code == 501
    detail = response.json()["detail"]
    assert documents.INSTALL_HINT in detail
    assert "arc-llama[" in detail and "documents" in detail


UPLOADS = ["/admin/parse-document", "/admin/parse-pdf"]


@pytest.fixture
def app(tmp_path):
    return create_app(
        Config(server=ServerConfig(admin_token="secret"), paths=PathsConfig(state_dir=tmp_path))
    )


def upload_bytes_read(app, path, headers, chunks=8, keep=None):
    """Send an upload piece by piece and count what the app takes in before it answers."""
    chunk = b"x" * 65536
    head = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.pdf"\r\n\r\n'
    pieces = [head, *[chunk] * chunks, b"\r\n--b--\r\n"]
    size = str(sum(map(len, pieces)))
    del pieces[keep:]
    sent = {"bytes": 0, "status": None}

    async def receive():
        if sent["status"] or not pieces:
            return {"type": "http.disconnect"}
        piece = pieces.pop(0)
        sent["bytes"] += len(piece)
        return {"type": "http.request", "body": piece, "more_body": bool(pieces) or keep is not None}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]

    fields = {"content-type": "multipart/form-data; boundary=b", "content-length": size, **headers}
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": [(k.encode(), v.encode()) for k, v in fields.items() if v is not None],
        "client": ("192.0.2.7", 5000), "server": ("192.0.2.1", 11437),
    }
    asyncio.run(app(scope, receive, send))
    return sent["status"], sent["bytes"]


@pytest.mark.parametrize("path", UPLOADS)
@pytest.mark.parametrize("headers,status", [
    ({}, 401),
    ({"authorization": "Bearer wrong"}, 403),
    ({"authorization": "Bearer secret", "content-length": str(60 * 1024 * 1024)}, 413),
    ({"authorization": "Bearer secret", "content-length": "9" * 5000}, 413),
    ({"authorization": "Bearer secret", "content-length": None}, 411),
    ({"authorization": "Bearer secret", "transfer-encoding": "chunked"}, 411),
])
def test_refused_upload_is_not_read(app, path, headers, status):
    assert upload_bytes_read(app, path, headers) == (status, 0)


@pytest.mark.parametrize("path", UPLOADS)
def test_cut_off_upload_is_no_crash(app, path):
    status, _ = upload_bytes_read(app, path, {"authorization": "Bearer secret"}, keep=3)
    assert status == 400


def test_no_route_takes_in_a_body_before_its_checks(app):
    # A body parameter makes FastAPI read the body before it runs Depends(...).
    found = {route.path for route in app.routes if getattr(route, "body_field", None)}
    assert not found
    assert set(UPLOADS) <= {getattr(route, "path", None) for route in app.routes}


def test_pdf_upload_still_works(app):
    pypdf = pytest.importorskip("pypdf")
    writer, stream = pypdf.PdfWriter(), io.BytesIO()
    writer.add_blank_page(width=72, height=72)
    writer.write(stream)
    client = TestClient(app, headers=HEADERS)

    def post(name, content, field="file"):
        return client.post("/admin/parse-pdf", files={field: (name, content)})

    blank_resp = post("page.pdf", stream.getvalue())
    assert blank_resp.status_code == 422
    assert blank_resp.json()["detail"] == "This PDF is pictures only. Attach the pages as images."
    assert post("page.txt", b"x").status_code == 400
    assert post("page.pdf", b"broken").status_code == 422
    assert post("page.pdf", b"x", field="other").status_code == 422
