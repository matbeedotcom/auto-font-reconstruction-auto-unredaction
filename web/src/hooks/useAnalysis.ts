import { useState, useEffect, useRef, useCallback } from "react";
import type { AnalysisJobStatus, AnalysisResult } from "../api/types";
import {
  startAnalysis as apiStartAnalysis,
  getAnalysisStatus,
  getAnalysisResult,
} from "../api/client";

export function useAnalysis(docId: string | null) {
  const [status, setStatus] = useState<AnalysisJobStatus | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const intervalRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (intervalRef.current !== null) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, []);

  // Clean up on unmount or docId change
  useEffect(() => {
    return stopPolling;
  }, [docId, stopPolling]);

  const startAnalysis = useCallback(
    async (pageNum: number = 0) => {
      if (!docId) return;
      setError(null);
      setResult(null);

      try {
        const jobStatus = await apiStartAnalysis(docId, pageNum);
        setStatus(jobStatus);

        // Start polling
        stopPolling();
        intervalRef.current = window.setInterval(async () => {
          try {
            const s = await getAnalysisStatus(docId, pageNum);
            setStatus(s);
            if (s.status === "complete") {
              stopPolling();
              const r = await getAnalysisResult(docId, pageNum);
              setResult(r);
            } else if (s.status === "error") {
              stopPolling();
              setError(s.error || "Analysis failed");
            }
          } catch (e) {
            stopPolling();
            setError(String(e));
          }
        }, 1500);
      } catch (e) {
        setError(String(e));
      }
    },
    [docId, stopPolling]
  );

  return { status, result, error, startAnalysis };
}
