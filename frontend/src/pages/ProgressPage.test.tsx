import { act, fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { POLL_INTERVAL_MS } from "../hooks/useRunStatus";
import {
  apiError,
  json,
  mockFetch,
  placesResponse,
  RUN_ID,
  runStatus,
  type Call,
} from "../test/api";
import { renderApp } from "../test/render";

const RUN_PATH = `/runs/${RUN_ID}`;

/** Lets timers and pending promises run (fake timers only). */
async function advance(ms = 0) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

const statusCalls = (calls: Call[]) =>
  calls.filter((c) => c.method === "GET" && c.url === `/api/runs/${RUN_ID}`);

/** Replies to status requests in order; the last reply repeats. */
function statusSequence(...replies: (() => Response | Promise<Response>)[]) {
  let n = 0;
  return () => replies[Math.min(n++, replies.length - 1)]!();
}

beforeEach(() => {
  vi.useFakeTimers();
});

describe("Progress page", () => {
  it("polls while preparing and stops when places need confirmation", async () => {
    const next = statusSequence(
      () => json(200, runStatus({ step: 1 })),
      () => json(200, runStatus({ step: 2, step_title: "Resolving places" })),
      () => json(200, runStatus({ status: "needs_confirmation", step: 2 })),
    );
    const { calls } = mockFetch((call) =>
      call.url.endsWith("/places")
        ? json(200, placesResponse([
            { name: "Livraria Lello", pending: false },
            { name: "Clérigos Tower", pending: true },
          ]))
        : next(),
    );
    renderApp(RUN_PATH);

    await advance();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Preparing your Porto guide",
    );
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent(
      "Extracting travel claimsIn progress",
    );

    await advance(POLL_INTERVAL_MS);
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent(
      "Matching placesIn progress",
    );
    expect(screen.getByText("Step 2 of 7: Matching places.")).toBeInTheDocument();

    await advance(POLL_INTERVAL_MS);
    expect(
      screen.getByText("Some places need your confirmation before we continue."),
    ).toBeInTheDocument();
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent(
      "Reviewing place matchesWaiting for you",
    );
    // The review opens on the same page, with the place that needs a decision.
    expect(screen.getByRole("group", { name: /Clérigos Tower/ })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: /Livraria Lello/ })).not.toBeInTheDocument();

    const polled = statusCalls(calls).length;
    await advance(POLL_INTERVAL_MS * 10);
    expect(statusCalls(calls)).toHaveLength(polled);
    expect(polled).toBe(3);
  });

  it("never sends overlapping requests", async () => {
    let open = 0;
    let most = 0;
    mockFetch(async () => {
      open += 1;
      most = Math.max(most, open);
      await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS * 3)); // a slow server
      open -= 1;
      return json(200, runStatus());
    });
    renderApp(RUN_PATH);

    await advance(POLL_INTERVAL_MS * 20);

    expect(most).toBe(1);
  });

  it("shows a refreshed ready_to_verify run without polling", async () => {
    const { calls } = mockFetch(() => json(200, runStatus({ status: "ready_to_verify", step: 2 })));
    renderApp(RUN_PATH);

    await advance();
    expect(screen.getByText("Your places are confirmed. Verification is the next step.")).toBeInTheDocument();
    await advance(POLL_INTERVAL_MS * 5);

    expect(statusCalls(calls)).toHaveLength(1);
    expect(calls.every((c) => c.method === "GET")).toBe(true);
  });

  it("follows verification progress", async () => {
    const next = statusSequence(
      () => json(200, runStatus({ status: "verifying", phase: "verify", step: 5 })),
      () => json(200, runStatus({ status: "verifying", phase: "verify", step: 6 })),
    );
    mockFetch(next);
    renderApp(RUN_PATH);

    await advance();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Checking your Porto guide");
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Finding evidence");

    await advance(POLL_INTERVAL_MS);
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Checking claims");
  });

  it("shows Run not found for an unknown run and stops", async () => {
    const { calls } = mockFetch(() => apiError(404, "run_not_found", "No such run."));
    renderApp(RUN_PATH);

    await advance();
    expect(screen.getByRole("heading", { name: "Run not found" })).toBeInTheDocument();
    await advance(POLL_INTERVAL_MS * 5);
    expect(calls).toHaveLength(1);
  });

  it("does not request a run id the server could not have made", async () => {
    const { fetchMock } = mockFetch(() => json(200, runStatus()));
    renderApp("/runs/not-a-run");

    await advance();

    expect(screen.getByRole("heading", { name: "Run not found" })).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("keeps the last status through a network error, then recovers", async () => {
    const next = statusSequence(
      () => json(200, runStatus({ step: 1 })),
      () => Promise.reject(new TypeError("Failed to fetch")),
      () => json(200, runStatus({ step: 2 })),
    );
    mockFetch(next);
    renderApp(RUN_PATH);
    await advance();

    await advance(POLL_INTERVAL_MS);

    // Not shown as failed or completed: the last known status stays, marked as stale.
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Preparing your Porto guide",
    );
    expect(screen.getByText("Reconnecting…")).toBeInTheDocument();
    expect(screen.queryByText(/Something went wrong/)).not.toBeInTheDocument();

    await advance(POLL_INTERVAL_MS * 2); // the retry waits a little longer
    expect(screen.queryByText("Reconnecting…")).not.toBeInTheDocument();
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Matching places");
  });

  it("offers to try again when the first load fails", async () => {
    const next = statusSequence(
      () => Promise.reject(new TypeError("Failed to fetch")),
      () => json(200, runStatus({ status: "needs_confirmation", step: 2 })),
    );
    mockFetch((call) => (call.url.endsWith("/places") ? json(200, placesResponse([])) : next()));
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("We couldn't reach Roamly");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await advance();

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Your Porto guide needs a quick review",
    );
  });

  it("retries a failed preparation and follows it again", async () => {
    let status = runStatus({ status: "failed", step: 1, error: "Step 1/7 (extracting claims) failed: HTTP 500 from https://api.example" });
    const { calls } = mockFetch((call) => {
      if (call.method === "POST") {
        status = runStatus({ status: "preparing", step: null, message: "Starting…" });
        return json(202, status);
      }
      return json(200, status);
    });
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "We couldn't finish preparing your Porto guide",
    );
    expect(screen.getByText(/Roamly stopped while extracting travel claims/)).toBeInTheDocument();
    // The server's error text is not shown.
    expect(document.body).not.toHaveTextContent("api.example");
    expect(screen.getByText("Stopped")).toBeInTheDocument();
    await advance(POLL_INTERVAL_MS * 3);
    expect(statusCalls(calls)).toHaveLength(1);

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await advance();

    expect(calls.filter((c) => c.method === "POST").map((c) => c.url)).toEqual([
      `/api/runs/${RUN_ID}/retry`,
    ]);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent(
      "Preparing your Porto guide",
    );
    status = runStatus({ step: 2 });
    await advance(POLL_INTERVAL_MS);
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Matching places");
  });

  it("offers to resume an interrupted preparation", async () => {
    mockFetch((call) =>
      call.method === "POST"
        ? apiError(409, "run_busy", "This run is busy. Try again when it has finished.")
        : json(200, runStatus({ status: "interrupted", step: 2 })),
    );
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByText("This run was interrupted.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Resume preparation" }));
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("This run is still busy.");
    expect(screen.getByRole("button", { name: "Resume preparation" })).toBeEnabled();
  });

  it("stops polling when the page is left", async () => {
    const { calls, fetchMock } = mockFetch(() => json(200, runStatus()));
    const { unmount } = renderApp(RUN_PATH);
    await advance(POLL_INTERVAL_MS);
    const polled = fetchMock.mock.calls.length;

    unmount();
    await advance(POLL_INTERVAL_MS * 10);

    expect(fetchMock.mock.calls).toHaveLength(polled);
    expect(statusCalls(calls).length).toBeGreaterThan(0);
  });
});
