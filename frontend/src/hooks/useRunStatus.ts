// Loads a run's status and polls it while the backend is working on it.
//
// - One request at a time: the next poll is scheduled only after the previous one
//   has finished, so requests never overlap and there is never more than one timer.
// - Polling stops in stable states (see `isActive`) and on unmount or a new run id;
//   pending requests are aborted, and late answers are ignored.
// - A failed poll keeps the last known status and retries with a growing delay, so a
//   network hiccup is never shown as a failed or completed run.
// - 404 means the run does not exist; polling stops.
//
// The caller should mount this per run id (e.g. `key={runId}`), so state never
// carries over from another run.

import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, isAbort } from "../api/client";
import { getRun, retryRun } from "../api/runs";
import { RUN_ID_PATTERN, type RunStatusResponse } from "../api/types";
import { isNotFound, loadRunErrorMessage, retryErrorMessage } from "../lib/messages";
import { isActive } from "../lib/steps";

export const POLL_INTERVAL_MS = 1500;
export const MAX_RETRY_DELAY_MS = 15_000;

export type RunLoad =
  | { kind: "loading" }
  | { kind: "not_found" }
  | { kind: "error"; message: string }
  | { kind: "ready"; run: RunStatusResponse; stale: boolean };

export interface RunStatusState {
  load: RunLoad;
  /** Load again, e.g. after an error or a change made by this page (restarts polling). */
  reload: () => void;
  /** Show a status the server just returned (e.g. after starting verification) and follow it. */
  follow: (run: RunStatusResponse) => void;
  /** POST /retry for a failed or interrupted run, then follow it again. */
  retry: () => void;
  retrying: boolean;
  retryError: string | null;
}

export function useRunStatus(runId: string, pollMs: number = POLL_INTERVAL_MS): RunStatusState {
  const valid = RUN_ID_PATTERN.test(runId);
  const [load, setLoad] = useState<RunLoad>(() => (valid ? { kind: "loading" } : { kind: "not_found" }));
  // Bumped to start a new polling loop (after "Try again" or a successful retry).
  const [generation, setGeneration] = useState(0);
  const lastRun = useRef<RunStatusResponse | null>(null);

  useEffect(() => {
    if (!valid) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | null = null;
    let failures = 0;

    const poll = async () => {
      controller = new AbortController();
      try {
        const run = await getRun(runId, controller.signal);
        if (stopped) return;
        failures = 0;
        lastRun.current = run;
        setLoad({ kind: "ready", run, stale: false });
        if (isActive(run.status)) timer = setTimeout(poll, pollMs);
      } catch (error) {
        if (stopped || isAbort(error)) return;
        if (isNotFound(error)) {
          lastRun.current = null;
          setLoad({ kind: "not_found" });
          return;
        }
        const known = lastRun.current;
        if (known === null) {
          setLoad({ kind: "error", message: loadRunErrorMessage(error) });
          return;
        }
        // Keep showing the last known status, marked as possibly out of date.
        failures += 1;
        setLoad({ kind: "ready", run: known, stale: true });
        timer = setTimeout(poll, Math.min(pollMs * 2 ** failures, MAX_RETRY_DELAY_MS));
      }
    };

    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      controller?.abort();
    };
  }, [runId, valid, pollMs, generation]);

  const reload = useCallback(() => {
    setLoad((current) => (current.kind === "error" ? { kind: "loading" } : current));
    setGeneration((n) => n + 1);
  }, []);

  const follow = useCallback((run: RunStatusResponse) => {
    lastRun.current = run;
    setLoad({ kind: "ready", run, stale: false });
    setGeneration((n) => n + 1);
  }, []);

  // --- Retry ------------------------------------------------------------------------

  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const retryController = useRef<AbortController | null>(null);

  useEffect(() => () => retryController.current?.abort(), []);

  const retry = useCallback(() => {
    if (retryController.current !== null) return; // a retry is already on its way
    const controller = new AbortController();
    retryController.current = controller;
    setRetrying(true);
    setRetryError(null);
    retryRun(runId, controller.signal)
      .then(follow) // follow the restarted phase
      .catch((error: unknown) => {
        if (isAbort(error)) return;
        if (error instanceof ApiError && error.code === "not_failed") {
          // The run is no longer failed (e.g. retried elsewhere): just show it again.
          setGeneration((n) => n + 1);
          return;
        }
        setRetryError(retryErrorMessage(error));
      })
      .finally(() => {
        if (controller.signal.aborted) return;
        retryController.current = null;
        setRetrying(false);
      });
  }, [runId, follow]);

  return { load, reload, follow, retry, retrying, retryError };
}
