// Loads the results of a completed run once (they never change afterwards).

import { useCallback, useEffect, useState } from "react";

import { ApiError, isAbort } from "../api/client";
import { getResults } from "../api/runs";
import type { ResultsResponse } from "../api/types";
import { resultsErrorMessage } from "../lib/messages";

export type ResultsLoad =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; results: ResultsResponse };

/**
 * `onNotCompleted` is called when the server says the run is not complete after all
 * (409), so the page can show the run's real status instead.
 */
export function useResults(runId: string, onNotCompleted: () => void) {
  const [load, setLoad] = useState<ResultsLoad>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getResults(runId, controller.signal).then(
      (results) => setLoad({ kind: "ready", results }),
      (error: unknown) => {
        if (isAbort(error)) return;
        if (error instanceof ApiError && error.code === "not_completed") {
          onNotCompleted();
          return;
        }
        setLoad({ kind: "error", message: resultsErrorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [runId, attempt, onNotCompleted]);

  const reload = useCallback(() => {
    setLoad({ kind: "loading" });
    setAttempt((n) => n + 1);
  }, []);

  return { load, reload };
}
