from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from api.models import AnalysisJobStatus, AnalysisResult
from api.services import pdf_service, analysis_service
from api.config import ANALYSIS_ZOOM

router = APIRouter(prefix="/api/documents/{doc_id}", tags=["analysis"])


class AnalyzeRequest(BaseModel):
    page_num: int = 0
    zoom: float = ANALYSIS_ZOOM


@router.post("/analyze", response_model=AnalysisJobStatus)
async def start_analysis(doc_id: str, req: AnalyzeRequest = AnalyzeRequest()):
    meta = pdf_service.get_document(doc_id)
    if meta is None:
        raise HTTPException(404, "Document not found")
    if req.page_num < 0 or req.page_num >= meta.page_count:
        raise HTTPException(400, f"Page {req.page_num} out of range")

    status = await analysis_service.start_analysis(doc_id, req.page_num, req.zoom)
    return status


@router.get("/analyze/status", response_model=AnalysisJobStatus)
async def get_analysis_status(doc_id: str, page_num: int = Query(0)):
    status = analysis_service.get_job_status(doc_id, page_num)
    if status is None:
        raise HTTPException(404, "No analysis job found")
    return status


@router.get("/analysis", response_model=AnalysisResult)
async def get_analysis_result(doc_id: str, page_num: int = Query(0)):
    result = analysis_service.get_result(doc_id, page_num)
    if result is None:
        raise HTTPException(404, "Analysis not complete or not found")
    return result
