export interface DocumentMeta {
  id: string;
  filename: string;
  page_count: number;
  upload_time: string;
  status: "uploaded" | "analyzing" | "analyzed" | "error";
}

export interface DocumentUploadResponse {
  id: string;
  filename: string;
  page_count: number;
}

export interface PageInfo {
  page_num: number;
  width: number;
  height: number;
}

export interface CharCandidate {
  char: string;
  confidence: number;
}

export interface EdgeInfo {
  has_artifacts: boolean;
  strength: number;
  candidates: CharCandidate[];
  raw_coverage: number;
  coverage: number;
}

export interface RedactionRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface RedactionResult {
  index: number;
  rect: RedactionRect;
  width: number;
  height: number;
  context_before: string;
  context_after: string;
  estimated_chars_min: number;
  estimated_chars_max: number;
  estimated_chars_avg: number;
  has_artifacts: boolean;
  artifact_strength: number;
  edges: Record<string, EdgeInfo>;
  first_char_candidates: CharCandidate[];
  last_char_candidates: CharCandidate[];
  ascender_candidates: CharCandidate[];
  descender_candidates: CharCandidate[];
}

export interface AnalysisJobStatus {
  document_id: string;
  page_num: number;
  status: "pending" | "running" | "complete" | "error";
  progress: number;
  error: string | null;
}

export interface AnalysisResult {
  document_id: string;
  page_num: number;
  redaction_count: number;
  redactions: RedactionResult[];
  analysis_time_seconds: number;
}
