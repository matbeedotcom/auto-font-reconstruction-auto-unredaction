from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from api.models import PageInfo
from api.services import pdf_service

router = APIRouter(prefix="/api/documents/{doc_id}/pages", tags=["pages"])


@router.get("/{page_num}/image")
async def get_page_image(doc_id: str, page_num: int, zoom: float = Query(2.0)):
    meta = pdf_service.get_document(doc_id)
    if meta is None:
        raise HTTPException(404, "Document not found")
    if page_num < 0 or page_num >= meta.page_count:
        raise HTTPException(400, f"Page {page_num} out of range (0-{meta.page_count - 1})")

    png_bytes = pdf_service.render_page_image(doc_id, page_num, zoom)
    if png_bytes is None:
        raise HTTPException(500, "Failed to render page")
    return Response(content=png_bytes, media_type="image/png")


@router.get("/{page_num}/info", response_model=PageInfo)
async def get_page_info(doc_id: str, page_num: int):
    info = pdf_service.get_page_info(doc_id, page_num)
    if info is None:
        raise HTTPException(404, "Page not found")
    return info
