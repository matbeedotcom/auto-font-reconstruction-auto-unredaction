import sys
import time
import asyncio
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# Add project root to path so we can import src.font_ai
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.font_ai.edge_artifact_analyzer import EdgeArtifactAnalyzer

from api.config import DEBUG_DIR
from api.models import (
    AnalysisJobStatus, AnalysisResult, AnalysisStatus,
    RedactionResult, RedactionRect, EdgeInfo, CharCandidate,
    DocumentStatus,
)
from api.services import pdf_service


_analyzer = EdgeArtifactAnalyzer()
_executor = ThreadPoolExecutor(max_workers=2)
_jobs: dict[str, AnalysisJobStatus] = {}
_results: dict[str, AnalysisResult] = {}


def _job_key(doc_id: str, page_num: int) -> str:
    return f"{doc_id}:{page_num}"


def get_job_status(doc_id: str, page_num: int) -> AnalysisJobStatus | None:
    return _jobs.get(_job_key(doc_id, page_num))


def get_result(doc_id: str, page_num: int) -> AnalysisResult | None:
    return _results.get(_job_key(doc_id, page_num))


def _convert_candidates(raw: list) -> list[CharCandidate]:
    return [CharCandidate(char=c[0], confidence=float(c[1])) for c in raw]


def _convert_result(raw: dict, index: int) -> RedactionResult:
    rect = raw["rect"]
    edges = {}
    for edge_name in ("left", "right", "top", "bottom"):
        e = raw["edges"][edge_name]
        edges[edge_name] = EdgeInfo(
            has_artifacts=e["has_artifacts"],
            strength=float(e["strength"]),
            candidates=_convert_candidates(e.get("candidates", [])),
            raw_coverage=float(e.get("raw_coverage", 0.0)),
            coverage=float(e.get("coverage", 0.0)),
        )
    return RedactionResult(
        index=index,
        rect=RedactionRect(x0=rect[0], y0=rect[1], x1=rect[2], y1=rect[3]),
        width=float(raw["width"]),
        height=float(raw["height"]),
        context_before=raw["context_before"],
        context_after=raw["context_after"],
        estimated_chars_min=raw["estimated_chars_min"],
        estimated_chars_max=raw["estimated_chars_max"],
        estimated_chars_avg=raw["estimated_chars_avg"],
        has_artifacts=raw["has_artifacts"],
        artifact_strength=float(raw["artifact_strength"]),
        edges=edges,
        first_char_candidates=_convert_candidates(raw.get("first_char_candidates", [])),
        last_char_candidates=_convert_candidates(raw.get("last_char_candidates", [])),
        ascender_candidates=_convert_candidates(raw.get("ascender_candidates", [])),
        descender_candidates=_convert_candidates(raw.get("descender_candidates", [])),
    )


def _run_analysis(doc_id: str, pdf_path: str, page_num: int, zoom: float):
    key = _job_key(doc_id, page_num)
    try:
        _jobs[key].status = AnalysisStatus.RUNNING
        pdf_service.update_status(doc_id, DocumentStatus.ANALYZING)

        debug_dir = str(DEBUG_DIR / doc_id)
        start = time.time()
        raw_results = _analyzer.analyze_all_redactions(
            pdf_path,
            page_num=page_num,
            zoom=zoom,
            save_debug=True,
            debug_dir=debug_dir,
        )
        elapsed = time.time() - start

        redactions = [_convert_result(r, i) for i, r in enumerate(raw_results)]
        _results[key] = AnalysisResult(
            document_id=doc_id,
            page_num=page_num,
            redaction_count=len(redactions),
            redactions=redactions,
            analysis_time_seconds=round(elapsed, 2),
        )
        _jobs[key].status = AnalysisStatus.COMPLETE
        _jobs[key].progress = 1.0
        pdf_service.update_status(doc_id, DocumentStatus.ANALYZED)

    except Exception as e:
        logger.error(f"Analysis failed for {doc_id}: {e}", exc_info=True)
        _jobs[key].status = AnalysisStatus.ERROR
        _jobs[key].error = str(e)
        pdf_service.update_status(doc_id, DocumentStatus.ERROR)


async def start_analysis(doc_id: str, page_num: int = 0, zoom: float = 16.0):
    key = _job_key(doc_id, page_num)

    # If already running, return existing status
    existing = _jobs.get(key)
    if existing and existing.status == AnalysisStatus.RUNNING:
        return existing

    pdf_path = str(pdf_service.get_pdf_path(doc_id))
    _jobs[key] = AnalysisJobStatus(
        document_id=doc_id,
        page_num=page_num,
        status=AnalysisStatus.PENDING,
        progress=0.0,
    )

    loop = asyncio.get_event_loop()
    loop.run_in_executor(_executor, _run_analysis, doc_id, pdf_path, page_num, zoom)
    return _jobs[key]


def get_debug_dir(doc_id: str) -> Path:
    """Get the debug output directory for a document's analysis."""
    debug_base = DEBUG_DIR / doc_id
    if not debug_base.exists():
        return debug_base
    # The analyzer creates a subdir named after the PDF stem
    pdf_path = pdf_service.get_pdf_path(doc_id)
    pdf_stem = pdf_path.stem
    subdir = debug_base / pdf_stem
    if subdir.exists():
        return subdir
    return debug_base
