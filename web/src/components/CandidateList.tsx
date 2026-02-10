import type { CharCandidate } from "../api/types";

interface Props {
  label: string;
  candidates: CharCandidate[];
}

export function CandidateList({ label, candidates }: Props) {
  if (candidates.length === 0) return null;

  const maxConf = Math.max(...candidates.map((c) => c.confidence), 0.01);

  return (
    <div className="candidate-list">
      <h4>{label}</h4>
      {candidates.map((c, i) => (
        <div key={i} className="candidate-row">
          <span className="candidate-char">{c.char}</span>
          <div className="candidate-bar-bg">
            <div
              className="candidate-bar-fill"
              style={{ width: `${(c.confidence / maxConf) * 100}%` }}
            />
          </div>
          <span className="candidate-pct">
            {(c.confidence * 100).toFixed(0)}%
          </span>
        </div>
      ))}
    </div>
  );
}
