import { describe, expect, it } from "vitest";

import { apiError, candidate, json, mockFetch, place, places, RUN_ID, runStatus } from "../test/api";
import { ApiError } from "./client";
import { createRun, endpoints, getRun, parsePlaces, retryRun, safeHref } from "./runs";

async function failure(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    expect(error).toBeInstanceOf(ApiError);
    return error as ApiError;
  }
  throw new Error("expected the request to fail");
}

describe("API client", () => {
  it("posts JSON and returns the parsed response", async () => {
    const { calls } = mockFetch(() => json(202, { run_id: RUN_ID, status: "preparing" }));

    const run = await createRun({ destination: "Porto", guide_text: "Guide" });

    expect(run).toEqual({ run_id: RUN_ID, status: "preparing" });
    expect(calls).toEqual([
      { url: "/api/runs", method: "POST", body: { destination: "Porto", guide_text: "Guide" } },
    ]);
  });

  it("uses the central endpoints", async () => {
    const { calls } = mockFetch(() => json(202, runStatus()));

    await getRun(RUN_ID);
    await retryRun(RUN_ID);

    expect(calls.map((c) => [c.method, c.url])).toEqual([
      ["GET", endpoints.run(RUN_ID)],
      ["POST", `/api/runs/${RUN_ID}/retry`],
    ]);
  });

  it("reads the backend's error code but never its message", async () => {
    mockFetch(() =>
      apiError(503, "not_configured", "The server is not configured: ROAMLY_LLM_API_KEY is not set."),
    );

    const error = await failure(createRun({ destination: "Porto", guide_text: "Guide" }));

    expect([error.kind, error.status, error.code]).toEqual(["http", 503, "not_configured"]);
    expect(error.message).not.toContain("ROAMLY_LLM_API_KEY");
  });

  it("treats a failed fetch as a network error", async () => {
    mockFetch(() => Promise.reject(new TypeError("Failed to fetch")));

    expect((await failure(getRun(RUN_ID))).kind).toBe("network");
  });

  it("treats an empty 500 from the dev proxy as a network error", async () => {
    mockFetch(() => new Response("", { status: 500, headers: { "Content-Type": "text/plain" } }));

    expect((await failure(getRun(RUN_ID))).kind).toBe("network");
  });

  it("keeps the backend's own 500 as an HTTP error", async () => {
    mockFetch(() => apiError(500, "internal_error", "Internal server error."));

    const error = await failure(getRun(RUN_ID));

    expect([error.kind, error.code]).toEqual(["http", "internal_error"]);
  });

  it("reports a 4xx without a JSON body as an HTTP error", async () => {
    mockFetch(() => new Response("Not Found", { status: 404 }));

    const error = await failure(getRun(RUN_ID));

    expect([error.kind, error.status, error.code]).toEqual(["http", 404, null]);
  });

  it.each([
    ["not JSON", () => new Response("<html>", { status: 200 })],
    ["not an object", () => json(200, ["preparing"])],
    ["an unknown status", () => json(200, runStatus({ status: "done" as never }))],
    ["a missing field", () => json(200, { ...runStatus(), destination: undefined })],
  ])("rejects a 2xx response that is %s", async (_, reply) => {
    mockFetch(reply);

    expect((await failure(getRun(RUN_ID))).kind).toBe("invalid_response");
  });

  it("rejects a created run with a malformed id", async () => {
    mockFetch(() => json(202, { run_id: "../../etc", status: "preparing" }));

    const error = await failure(createRun({ destination: "Porto", guide_text: "Guide" }));

    expect(error.kind).toBe("invalid_response");
  });

  it("reports cancelled requests as aborted", async () => {
    mockFetch(() => new Promise<Response>(() => {}));
    const controller = new AbortController();

    const pending = getRun(RUN_ID, controller.signal);
    controller.abort();

    expect((await failure(pending)).kind).toBe("aborted");
  });
});

describe("Place parsing", () => {
  it("accepts the server's place view and rejects a malformed one", () => {
    const valid = places([place({ candidates: [candidate()] })]);
    expect(parsePlaces(valid).places[0]!.candidates[0]!.provider_id).toBe("nominatim:node/1");

    const broken = places([place({ candidates: [candidate()] })]);
    (broken.places[0]!.candidates[0] as unknown as Record<string, unknown>).provider_id = 7;
    expect(() => parsePlaces(broken)).toThrow();
    expect(() => parsePlaces({ ...valid, editable: "yes" })).toThrow();
  });

  it("opens only plain http(s) website links", () => {
    expect(safeHref("https://www.livrarialello.pt/")).toBe("https://www.livrarialello.pt/");
    expect(safeHref("http://example.org/a?b=c")).toBe("http://example.org/a?b=c");
    expect(safeHref("javascript:alert(1)")).toBeNull();
    expect(safeHref("data:text/html,hi")).toBeNull();
    expect(safeHref("www.example.org")).toBeNull();
    expect(safeHref(null)).toBeNull();
  });
});
