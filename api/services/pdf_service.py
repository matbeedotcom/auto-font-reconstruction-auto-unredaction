import uuid
import shutil
from pathlib import Path
from datetime import datetime, timezone

import fitz

from api.config import UPLOAD_DIR, RENDER_DIR
from api.models import DocumentMeta, DocumentStatus, PageInfo


# In-memory document registry
_documents: dict[str, DocumentMeta] = {}


def list_documents() -> list[DocumentMeta]:
    return list(_documents.values())


def get_document(doc_id: str) -> DocumentMeta | None:
    return _documents.get(doc_id)


def get_pdf_path(doc_id: str) -> Path:
    return UPLOAD_DIR / f"{doc_id}.pdf"


def upload_document(filename: str, file_bytes: bytes) -> DocumentMeta:
    doc_id = uuid.uuid4().hex[:12]
    pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
    pdf_path.write_bytes(file_bytes)

    doc = fitz.open(str(pdf_path))
    page_count = doc.page_count
    doc.close()

    meta = DocumentMeta(
        id=doc_id,
        filename=filename,
        page_count=page_count,
        upload_time=datetime.now(timezone.utc),
        status=DocumentStatus.UPLOADED,
    )
    _documents[doc_id] = meta
    return meta


def delete_document(doc_id: str) -> bool:
    if doc_id not in _documents:
        return False
    del _documents[doc_id]
    pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
    if pdf_path.exists():
        pdf_path.unlink()
    render_dir = RENDER_DIR / doc_id
    if render_dir.exists():
        shutil.rmtree(render_dir)
    return True


def get_page_info(doc_id: str, page_num: int) -> PageInfo | None:
    pdf_path = get_pdf_path(doc_id)
    if not pdf_path.exists():
        return None
    doc = fitz.open(str(pdf_path))
    if page_num >= doc.page_count:
        doc.close()
        return None
    page = doc[page_num]
    info = PageInfo(
        page_num=page_num,
        width=page.rect.width,
        height=page.rect.height,
    )
    doc.close()
    return info


def render_page_image(doc_id: str, page_num: int, zoom: float = 2.0) -> bytes | None:
    """Render a page as PNG bytes, with caching."""
    cache_dir = RENDER_DIR / doc_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"page_{page_num}_z{zoom}.png"

    if cache_file.exists():
        return cache_file.read_bytes()

    pdf_path = get_pdf_path(doc_id)
    if not pdf_path.exists():
        return None

    doc = fitz.open(str(pdf_path))
    if page_num >= doc.page_count:
        doc.close()
        return None

    page = doc[page_num]
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    png_bytes = pix.tobytes("png")
    doc.close()

    cache_file.write_bytes(png_bytes)
    return png_bytes


def update_status(doc_id: str, status: DocumentStatus):
    if doc_id in _documents:
        _documents[doc_id].status = status
