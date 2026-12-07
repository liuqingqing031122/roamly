// Step states derived from the backend's run status. Nothing is estimated: a step is
// shown as done, current, or not started only from `status`, `phase`, and `step`.
//
// Backend steps (roamly.run_pipeline.STEPS):
//   1 Extracting claims, 2 Resolving places, 3 Confirming places   (preparation)
//   4 Fetching official websites, 5 Extracting evidence,
//   6 Verifying claims, 7 Generating report                        (verification)
// Phase A ("prepare") runs steps 1-2; step 3 is the person's review of places.
// Phase B ("verify") starts again at step 1, reusing the saved files of steps 1-3.

import type { RunStatus, RunStatusResponse } from "../api/types";

export type StepState = "done" | "current" | "waiting" | "stopped" | "pending";

export interface StepView {
  number: number;
  label: string;
  state: StepState;
}

export interface StepGroup {
  title: string;
  steps: StepView[];
}

const LABELS: Record<number, string> = {
  1: "Extracting travel claims",
  2: "Matching places",
  3: "Reviewing place matches",
  4: "Fetching official websites",
  5: "Finding evidence",
  6: "Checking claims",
  7: "Writing the report",
};

export const STEP_COUNT = 7;
const LAST_PREPARATION_STEP = 3;

/** Statuses in which the backend is still working, so the page keeps polling. */
export const ACTIVE_STATUSES: readonly RunStatus[] = ["preparing", "verifying"];

export function isActive(status: RunStatus): boolean {
  return ACTIVE_STATUSES.includes(status);
}

export function stepLabel(step: number): string {
  return LABELS[step] ?? `Step ${step}`;
}

/** `done` steps are 1..done; `current` (if any) has the given state. */
function marks(run: Pick<RunStatusResponse, "status" | "phase" | "step">): {
  done: number;
  current: number | null;
  state: StepState;
} {
  const step = run.step;
  const verifyStep = step !== null && step > LAST_PREPARATION_STEP ? step : null;
  switch (run.status) {
    case "preparing":
      return { done: step === null ? 0 : step - 1, current: step, state: "current" };
    case "needs_confirmation":
      return { done: 2, current: 3, state: "waiting" };
    case "ready_to_verify":
      return { done: LAST_PREPARATION_STEP, current: null, state: "current" };
    case "verifying":
      // Steps 1-3 are reused at the start of verification; they are already done.
      return verifyStep === null
        ? { done: LAST_PREPARATION_STEP, current: null, state: "current" }
        : { done: verifyStep - 1, current: verifyStep, state: "current" };
    case "completed":
      return { done: STEP_COUNT, current: null, state: "current" };
    case "failed":
    case "interrupted":
      if (run.phase === "prepare") {
        return { done: step === null ? 0 : step - 1, current: step, state: "stopped" };
      }
      return verifyStep === null
        ? { done: LAST_PREPARATION_STEP, current: null, state: "stopped" }
        : { done: verifyStep - 1, current: verifyStep, state: "stopped" };
  }
}

export function stepGroups(run: Pick<RunStatusResponse, "status" | "phase" | "step">): StepGroup[] {
  const { done, current, state } = marks(run);
  const view = (number: number): StepView => ({
    number,
    label: stepLabel(number),
    state: number <= done ? "done" : number === current ? state : "pending",
  });
  return [
    { title: "Preparation", steps: [1, 2, 3].map(view) },
    { title: "Verification", steps: [4, 5, 6, 7].map(view) },
  ];
}

/** What a screen reader hears for each state (colour and icons are not enough). */
export const STATE_TEXT: Record<StepState, string> = {
  done: "Completed",
  current: "In progress",
  waiting: "Waiting for you",
  stopped: "Stopped",
  pending: "Not started",
};

/** The first part of a destination: "Porto, Portugal" -> "Porto". */
export function placeName(destination: string): string {
  const first = destination.split(",")[0]?.trim();
  return first || destination.trim();
}
