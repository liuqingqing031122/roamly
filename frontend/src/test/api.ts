// Test helpers: a mocked `fetch` and sample API responses. No test reaches a server.

import { vi } from "vitest";

import type {
  CandidateView,
  ClaimResultView,
  PlaceView,
  PlacesResponse,
  ResultsResponse,
  RunStatusResponse,
  SegmentView,
} from "../api/types";

export const RUN_ID = "20261202-101500-a1b2c3";

export interface Call {
  url: string;
  method: string;
  body: unknown;
}

type Reply = Response | Promise<Response>;
export type Handler = (call: Call) => Reply;

/** Replaces `fetch`; aborted requests reject like the real one. */
export function mockFetch(handler: Handler) {
  const calls: Call[] = [];
  const fetchMock = vi.fn((input: RequestInfo | URL, init: RequestInit = {}) => {
    const call: Call = {
      url: String(input),
      method: init.method ?? "GET",
      body: typeof init.body === "string" ? JSON.parse(init.body) : undefined,
    };
    calls.push(call);
    const signal = init.signal;
    if (signal?.aborted) return Promise.reject(abortError());
    return new Promise<Response>((resolve, reject) => {
      signal?.addEventListener("abort", () => reject(abortError()));
      Promise.resolve(handler(call)).then(resolve, reject);
    });
  });
  vi.stubGlobal("fetch", fetchMock);
  return { fetchMock, calls };
}

function abortError(): DOMException {
  return new DOMException("The operation was aborted.", "AbortError");
}

export function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

export function apiError(status: number, code: string, message: string): Response {
  return json(status, { error: { code, message } });
}

/** A promise that settles when the test says so. */
export function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

export function runStatus(overrides: Partial<RunStatusResponse> = {}): RunStatusResponse {
  return {
    run_id: RUN_ID,
    status: "preparing",
    phase: "prepare",
    step: 1,
    total_steps: 7,
    step_title: "Extracting claims",
    message: "Extracting claims…",
    destination: "Porto, Portugal",
    created_at: "2026-12-02T10:15:00Z",
    updated_at: "2026-12-02T10:15:02Z",
    error: null,
    summary: null,
    searches_used: 0,
    search_limit: 20,
    ...overrides,
  };
}

export function placesResponse(names: { name: string; pending: boolean }[]) {
  return {
    run_id: RUN_ID,
    destination: "Porto, Portugal",
    editable: true,
    places: names.map(({ name, pending }, index) => ({
      index,
      place_name: name,
      claim_ids: [`claim-${index + 1}`],
      status: pending ? "unresolved" : "resolved",
      reason: pending ? "no_match" : "unique_match",
      needs_confirmation: pending,
      hint: pending ? "no_exact_match" : null,
      candidates: [],
      searches: [],
      decision: null,
      selected_provider_id: null,
    })),
    searches_used: 0,
    search_limit: 20,
  };
}

export function candidate(overrides: Partial<CandidateView> = {}): CandidateView {
  return {
    provider_id: "nominatim:node/1",
    name: "Livraria Lello",
    display_name: "Livraria Lello, Rua das Carmelitas, Porto, Portugal",
    category: "shop:books",
    area: "inside",
    website: "https://www.livrarialello.pt",
    website_url: "https://www.livrarialello.pt/",
    ...overrides,
  };
}

export function place(overrides: Partial<PlaceView> = {}): PlaceView {
  return {
    index: 0,
    place_name: "Lello Bookshop",
    claim_ids: ["claim-1"],
    status: "unresolved",
    reason: "no_match",
    needs_confirmation: true,
    hint: "no_exact_match",
    candidates: [],
    searches: [],
    decision: null,
    selected_provider_id: null,
    ...overrides,
  };
}

export function places(list: PlaceView[], overrides: Partial<PlacesResponse> = {}): PlacesResponse {
  return {
    run_id: RUN_ID,
    destination: "Porto, Portugal",
    editable: true,
    places: list,
    searches_used: 0,
    search_limit: 20,
    ...overrides,
  };
}

// --- Results ----------------------------------------------------------------------------

/** Segments from [text, claim ids] pieces; offsets in code points, like the server. */
export function segmentsOf(pieces: [string, string[]][]): SegmentView[] {
  let at = 0;
  return pieces.map(([text, claim_ids]) => {
    const start = at;
    at += Array.from(text).length;
    return { start, end: at, text, claim_ids };
  });
}

export function claimResult(overrides: Partial<ClaimResultView> = {}): ClaimResultView {
  return {
    claim_id: "claim-1",
    place_name: "Livraria Lello",
    claim_type: "opening_hours",
    original_excerpt: "Livraria Lello opens at 9am every day.",
    normalized_statement: "Livraria Lello opens at 9am every day.",
    scope: ["every day"],
    label: "Supported",
    status: "completed",
    verdict: "supported",
    explanation: "The website lists opening hours from 9:00 every day.",
    reason_text: null,
    evidence: [
      {
        evidence_id: "ev-1",
        excerpt: "Aberto todos os dias, das 9h00 às 19h00.",
        source_url: "https://www.livrarialello.pt/en/visit",
        retrieved_at: "2026-12-07T10:20:00Z",
        cited: true,
      },
    ],
    checked_url: "https://www.livrarialello.pt/en/visit",
    retrieved_at: "2026-12-07T10:20:00Z",
    anchor: { start: 19, end: 57, occurrences: 1 },
    ...overrides,
  };
}

export const GUIDE_TEXT =
  "Day 1 in Porto 🌅\n\nLivraria Lello opens at 9am every day. Book tickets online.\n\nThe Majestic Café is closed on Sundays.\n";

/**
 * A guide with every case: paragraphs and an emoji, overlapping claims (2 and 3 share
 * text), a claim that is not in the text (5), untrusted HTML, and an unsafe link.
 */
export function resultsResponse(overrides: Partial<ResultsResponse> = {}): ResultsResponse {
  return {
    run_id: RUN_ID,
    destination: "Porto, Portugal",
    guide_text: GUIDE_TEXT,
    summary: {
      total: 5,
      supported: 1,
      contradicted: 1,
      unable_to_verify: 1,
      not_verified: 1,
      verification_failed: 1,
      completed_checks: 3,
    },
    retrieved_from: "2026-12-07T10:20:00Z",
    retrieved_to: "2026-12-07T10:22:00Z",
    claims: [
      claimResult(),
      claimResult({
        claim_id: "claim-2",
        claim_type: "reservation",
        original_excerpt: "Book tickets online.",
        normalized_statement: "Tickets for Livraria Lello must be booked online.",
        scope: [],
        label: "Contradicted",
        verdict: "contradicted",
        explanation: "The website says tickets are sold at the door. <script>alert(1)</script>",
        evidence: [
          {
            evidence_id: "ev-2",
            excerpt: "Bilhetes à venda na <b>porta</b>.",
            source_url: "javascript:alert(1)",
            retrieved_at: "2026-12-07T10:21:00Z",
            cited: true,
          },
          {
            evidence_id: "ev-3",
            excerpt: "Visitas guiadas disponíveis.",
            source_url: "https://www.livrarialello.pt/en/tickets",
            retrieved_at: "2026-12-07T10:21:00Z",
            cited: false,
          },
        ],
        checked_url: "https://www.livrarialello.pt/en/tickets",
        anchor: { start: 58, end: 78, occurrences: 1 },
      }),
      claimResult({
        claim_id: "claim-3",
        place_name: "Livraria Lello tours",
        claim_type: "reservation",
        original_excerpt: "Book tickets online.",
        normalized_statement: "Tours must be booked online.",
        scope: [],
        label: "Unable to Verify",
        verdict: "insufficient_evidence",
        explanation: null,
        reason_text: "The official website was checked, but nothing about this was found.",
        evidence: [],
        anchor: { start: 58, end: 78, occurrences: 1 },
      }),
      claimResult({
        claim_id: "claim-4",
        place_name: "Majestic Café",
        claim_type: "closure",
        original_excerpt: "closed on Sundays",
        normalized_statement: "The Majestic Café is closed on Sundays.",
        scope: ["on Sundays"],
        label: "Not Verified",
        status: "not_verified",
        verdict: null,
        explanation: null,
        reason_text: "Not verified: the place was not confirmed, so its website was not fetched.",
        evidence: [],
        checked_url: null,
        retrieved_at: null,
        anchor: { start: 101, end: 118, occurrences: 1 },
      }),
      claimResult({
        claim_id: "claim-5",
        place_name: "Torre dos Clérigos",
        original_excerpt: "Open late on Fridays.",
        normalized_statement: "Torre dos Clérigos is open late on Fridays.",
        scope: ["on Fridays"],
        label: "Verification Failed",
        status: "failed",
        verdict: null,
        explanation: null,
        reason_text: "The check could not be completed. Try again later.",
        evidence: [],
        checked_url: null,
        retrieved_at: null,
        anchor: null,
      }),
    ],
    segments: segmentsOf([
      ["Day 1 in Porto 🌅\n\n", []],
      ["Livraria Lello opens at 9am every day.", ["claim-1"]],
      [" ", []],
      ["Book tickets online.", ["claim-2", "claim-3"]],
      ["\n\nThe Majestic Café is ", []],
      ["closed on Sundays", ["claim-4"]],
      [".\n", []],
    ]),
    ...overrides,
  };
}
