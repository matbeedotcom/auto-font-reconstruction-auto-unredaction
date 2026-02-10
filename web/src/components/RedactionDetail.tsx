import type { RedactionResult } from "../api/types";
import { previewImageUrl, overlayImageUrl, artifactImageUrl } from "../api/client";
import { EdgeViewer } from "./EdgeViewer";

interface Props {
  docId: string;
  redaction: RedactionResult;
  onClose: () => void;
}

export function RedactionDetail({ docId, redaction: r, onClose }: Props) {
  return (
    <div className="detail-panel">
      <div className="detail-header">
        <h3>Redaction #{r.index}</h3>
        <button className="btn-close" onClick={onClose}>
          &times;
        </button>
      </div>

      <div className="detail-context">
        <span className="ctx-before">{r.context_before || "\u2026"}</span>
        <span className="ctx-redacted">
          [REDACTED ~{r.estimated_chars_avg} chars]
        </span>
        <span className="ctx-after">{r.context_after || "\u2026"}</span>
      </div>

      <div className="detail-meta">
        <span>
          Size: {r.width.toFixed(1)} &times; {r.height.toFixed(1)} pt
        </span>
        <span>
          Est. chars: {r.estimated_chars_min}&ndash;{r.estimated_chars_max}
        </span>
        {r.has_artifacts && (
          <span className="has-artifacts-badge">
            Artifacts detected (strength:{" "}
            {(r.artifact_strength * 100).toFixed(0)}%)
          </span>
        )}
      </div>

      {r.has_artifacts && (
        <div className="detail-preview">
          <h4>Redaction Preview</h4>
          <img
            src={previewImageUrl(docId, r.index)}
            alt="Redaction preview with candidates"
            className="preview-img"
          />
        </div>
      )}

      {r.has_artifacts && (
        <div className="detail-overlay">
          <h4>Candidate Overlay</h4>
          <img
            src={overlayImageUrl(docId, r.index)}
            alt="Candidate overlay"
            className="overlay-img"
          />
        </div>
      )}

      {r.has_artifacts && (
        <div className="detail-artifacts">
          <h4>Artifacts Only</h4>
          <img
            src={artifactImageUrl(docId, r.index, "highlighted")}
            alt="Artifacts highlighted"
            className="artifact-img"
          />
        </div>
      )}

      <div className="detail-edges">
        <h4>Edge Analysis</h4>
        {(["left", "right", "top", "bottom"] as const).map((edge) => (
          <EdgeViewer
            key={edge}
            docId={docId}
            redactionIdx={r.index}
            edgeType={edge}
            edge={r.edges[edge]}
          />
        ))}
      </div>
    </div>
  );
}
