import { useState } from "react";
import type { EdgeInfo } from "../api/types";
import { edgeImageUrl } from "../api/client";
import { CandidateList } from "./CandidateList";

interface Props {
  docId: string;
  redactionIdx: number;
  edgeType: string;
  edge: EdgeInfo;
}

const VARIANTS = ["raw", "enhanced", "filtered", "inverted"] as const;

export function EdgeViewer({ docId, redactionIdx, edgeType, edge }: Props) {
  const [variant, setVariant] = useState<string>("raw");

  if (!edge.has_artifacts && edge.strength === 0) return null;

  return (
    <div className="edge-viewer">
      <div className="edge-header">
        <span className="edge-label">{edgeType}</span>
        {edge.has_artifacts ? (
          <span className="badge badge-artifact">
            artifacts (str: {(edge.strength * 100).toFixed(0)}%, cov:{" "}
            {(edge.coverage * 100).toFixed(0)}%)
          </span>
        ) : (
          <span className="badge badge-none">no artifacts</span>
        )}
      </div>

      {edge.has_artifacts && (
        <>
          <CandidateList
            label={
              edgeType === "left"
                ? "First character"
                : edgeType === "right"
                ? "Last character"
                : edgeType === "top"
                ? "Ascender"
                : "Descender"
            }
            candidates={edge.candidates}
          />

          <div className="edge-images">
            <div className="variant-tabs">
              {VARIANTS.map((v) => (
                <button
                  key={v}
                  className={`variant-tab ${variant === v ? "active" : ""}`}
                  onClick={() => setVariant(v)}
                >
                  {v}
                </button>
              ))}
            </div>
            <img
              className="edge-img"
              src={edgeImageUrl(docId, redactionIdx, edgeType, variant)}
              alt={`${edgeType} ${variant}`}
            />
          </div>
        </>
      )}
    </div>
  );
}
