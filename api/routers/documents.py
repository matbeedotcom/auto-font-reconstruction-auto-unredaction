from fastapi import APIRouter, UploadFile, File, HTTPException

from api.models import DocumentMeta, DocumentUploadResponse
from api.services import pdf_service
from api.config import MAX_UPLOAD_SIZE_MB

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "File must be a PDF")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File exceeds {MAX_UPLOAD_SIZE_MB}MB limit")

    meta = pdf_service.upload_document(file.filename, contents)
    return DocumentUploadResponse(
        id=meta.id,
        filename=meta.filename,
        page_count=meta.page_count,
    )


@router.get("", response_model=list[DocumentMeta])
async def list_documents():
    return pdf_service.list_documents()


@router.get("/{doc_id}", response_model=DocumentMeta)
async def get_document(doc_id: str):
    meta = pdf_service.get_document(doc_id)
    if meta is None:
        raise HTTPException(404, "Document not found")
    return meta


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    if not pdf_service.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"ok": True}
