import type { AnalysisJobStatus } from "../api/types";

interface Props {
  status: AnalysisJobStatus | null;
  error: string | null;
  onStart: () => void;
  analyzed: boolean;
}

export function AnalysisProgress({ status, error, onStart, analyzed }: Props) {
  const isRunning =
    status?.status === "pending" || status?.status === "running";

  return (
    <div className="analysis-bar">
      {!status && !analyzed && (
        <button className="btn-analyze" onClick={onStart}>
          Analyze Redactions
        </button>
      )}
      {isRunning && (
        <div className="analysis-running">
          <div className="spinner" />
          <span>Analyzing redactions...</span>
        </div>
      )}
      {error && <div className="analysis-error">Error: {error}</div>}
      {analyzed && !isRunning && (
        <span className="analysis-done">Analysis complete</span>
      )}
    </div>
  );
}
