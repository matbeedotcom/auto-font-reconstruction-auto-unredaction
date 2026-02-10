from pydantic import BaseModel
from enum import Enum
from datetime import datetime


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    ANALYZING = "analyzing"
    ANALYZED = "analyzed"
    ERROR = "error"


class AnalysisStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    ERROR = "error"


class DocumentMeta(BaseModel):
    id: str
    filename: str
    page_count: int
    upload_time: datetime
    status: DocumentStatus


class DocumentUploadResponse(BaseModel):
    id: str
    filename: str
    page_count: int


class PageInfo(BaseModel):
    page_num: int
    width: float
    height: float


class CharCandidate(BaseModel):
    char: str
    confidence: float


class EdgeInfo(BaseModel):
    has_artifacts: bool
    strength: float = 0.0
    candidates: list[CharCandidate] = []
    raw_coverage: float = 0.0
    coverage: float = 0.0


class RedactionRect(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class RedactionResult(BaseModel):
    index: int
    rect: RedactionRect
    width: float
    height: float
    context_before: str
    context_after: str
    estimated_chars_min: int
    estimated_chars_max: int
    estimated_chars_avg: int
    has_artifacts: bool
    artifact_strength: float
    edges: dict[str, EdgeInfo]
    first_char_candidates: list[CharCandidate]
    last_char_candidates: list[CharCandidate]
    ascender_candidates: list[CharCandidate]
    descender_candidates: list[CharCandidate]


class AnalysisJobStatus(BaseModel):
    document_id: str
    page_num: int
    status: AnalysisStatus
    progress: float = 0.0
    error: str | None = None


class AnalysisResult(BaseModel):
    document_id: str
    page_num: int
    redaction_count: int
    redactions: list[RedactionResult]
    analysis_time_seconds: float
