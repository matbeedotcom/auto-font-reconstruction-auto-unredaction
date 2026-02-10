import { useState, useCallback, useEffect } from "react";
import type { DocumentUploadResponse, RedactionResult } from "./api/types";
import { useAnalysis } from "./hooks/useAnalysis";
import { DocumentUpload } from "./components/DocumentUpload";
import { PageViewer } from "./components/PageViewer";
import { AnalysisProgress } from "./components/AnalysisProgress";
import { RedactionDetail } from "./components/RedactionDetail";
import "./App.css";

const PAGE_ZOOM = 2;

function App() {
  const [docId, setDocId] = useState<string | null>(null);
  const [docName, setDocName] = useState<string>("");
  const [selectedRedaction, setSelectedRedaction] = useState<number | null>(
    null
  );

  const { status, result, error, startAnalysis } = useAnalysis(docId);

  const handleUploaded = useCallback((doc: DocumentUploadResponse) => {
    setDocId(doc.id);
    setDocName(doc.filename);
    setSelectedRedaction(null);
  }, []);

  const handleAnalyze = useCallback(() => {
    startAnalysis(0);
  }, [startAnalysis]);

  const handleNewDoc = useCallback(() => {
    setDocId(null);
    setDocName("");
    setSelectedRedaction(null);
  }, []);

  const redactions: RedactionResult[] = result?.redactions ?? [];
  const selectedData =
    selectedRedaction !== null
      ? redactions.find((r) => r.index === selectedRedaction) ?? null
      : null;

  // Keyboard navigation: arrows to cycle redactions, Escape to deselect
  useEffect(() => {
    if (redactions.length === 0) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSelectedRedaction(null);
        return;
      }
      if (e.key === "ArrowDown" || e.key === "ArrowRight") {
        e.preventDefault();
        setSelectedRedaction((prev) => {
          if (prev === null) return redactions[0].index;
          const idx = redactions.findIndex((r) => r.index === prev);
          return redactions[(idx + 1) % redactions.length].index;
        });
      }
      if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
        e.preventDefault();
        setSelectedRedaction((prev) => {
          if (prev === null) return redactions[redactions.length - 1].index;
          const idx = redactions.findIndex((r) => r.index === prev);
          return redactions[(idx - 1 + redactions.length) % redactions.length]
            .index;
        });
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [redactions]);

  return (
    <div className="app">
      <header className="app-header">
        <h1>PDF Redaction Analyzer</h1>
        {docName && <span className="doc-name">{docName}</span>}
        {docId && (
          <button className="btn-new-doc" onClick={handleNewDoc}>
            New Document
          </button>
        )}
      </header>

      <div className="app-body">
        {!docId ? (
          <div className="upload-area">
            <DocumentUpload onUploaded={handleUploaded} />
          </div>
        ) : (
          <>
            <div className="toolbar">
              <AnalysisProgress
                status={status}
                error={error}
                onStart={handleAnalyze}
                analyzed={!!result}
              />
              {result && (
                <span className="redaction-count">
                  {result.redaction_count} redactions found (
                  {result.analysis_time_seconds.toFixed(1)}s)
                </span>
              )}
            </div>

            <div className="main-content">
              <div
                className={`viewer-area ${selectedData ? "with-detail" : ""}`}
              >
                <PageViewer
                  docId={docId}
                  pageNum={0}
                  zoom={PAGE_ZOOM}
                  redactions={redactions}
                  selectedRedaction={selectedRedaction}
                  onSelectRedaction={setSelectedRedaction}
                />
              </div>

              {selectedData && docId && (
                <RedactionDetail
                  docId={docId}
                  redaction={selectedData}
                  onClose={() => setSelectedRedaction(null)}
                />
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export default App;
