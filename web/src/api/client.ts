import type {
  DocumentMeta,
  DocumentUploadResponse,
  PageInfo,
  AnalysisJobStatus,
  AnalysisResult,
} from "./types";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000/api";

async function fetchJSON<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

export async function uploadDocument(
  file: File
): Promise<DocumentUploadResponse> {
  const form = new FormData();
  form.append("file", file);
  return fetchJSON(`${API}/documents/upload`, { method: "POST", body: form });
}

export async function listDocuments(): Promise<DocumentMeta[]> {
  return fetchJSON(`${API}/documents`);
}

export async function getDocument(docId: string): Promise<DocumentMeta> {
  return fetchJSON(`${API}/documents/${docId}`);
}

export async function deleteDocument(docId: string): Promise<void> {
  await fetch(`${API}/documents/${docId}`, { method: "DELETE" });
}

export function pageImageUrl(
  docId: string,
  pageNum: number,
  zoom: number = 2
): string {
  return `${API}/documents/${docId}/pages/${pageNum}/image?zoom=${zoom}`;
}

export async function getPageInfo(
  docId: string,
  pageNum: number
): Promise<PageInfo> {
  return fetchJSON(`${API}/documents/${docId}/pages/${pageNum}/info`);
}

export async function startAnalysis(
  docId: string,
  pageNum: number = 0,
  zoom: number = 16
): Promise<AnalysisJobStatus> {
  return fetchJSON(`${API}/documents/${docId}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ page_num: pageNum, zoom }),
  });
}

export async function getAnalysisStatus(
  docId: string,
  pageNum: number = 0
): Promise<AnalysisJobStatus> {
  return fetchJSON(
    `${API}/documents/${docId}/analyze/status?page_num=${pageNum}`
  );
}

export async function getAnalysisResult(
  docId: string,
  pageNum: number = 0
): Promise<AnalysisResult> {
  return fetchJSON(
    `${API}/documents/${docId}/analysis?page_num=${pageNum}`
  );
}

export function edgeImageUrl(
  docId: string,
  redactionIdx: number,
  edgeType: string,
  variant: string = "raw"
): string {
  return `${API}/documents/${docId}/redactions/${redactionIdx}/edges/${edgeType}/image?variant=${variant}`;
}

export function artifactImageUrl(
  docId: string,
  redactionIdx: number,
  variant: string = "only"
): string {
  return `${API}/documents/${docId}/redactions/${redactionIdx}/artifacts?variant=${variant}`;
}

export function overlayImageUrl(
  docId: string,
  redactionIdx: number
): string {
  return `${API}/documents/${docId}/redactions/${redactionIdx}/overlay`;
}

export function previewImageUrl(
  docId: string,
  redactionIdx: number,
  opacity: number = 0.2
): string {
  return `${API}/documents/${docId}/redactions/${redactionIdx}/preview?opacity=${opacity}`;
}
