// The run endpoints used by the browser UI. All paths are relative, so in development they go
// through the Vite proxy to the local API.

import {
  expectNullableString,
  expectNumber,
  expectObject,
  expectOneOf,
  expectString,
  ShapeError,
  request,
} from "./client";
import {
  RUN_ID_PATTERN,
  RUN_STATUSES,
  type AnchorView,
  type CandidateView,
  type ClaimResultView,
  type EvidenceView,
  type ConfirmationResponse,
  type CreateRunRequest,
  type CreateRunResponse,
  type Decision,
  type MatchHint,
  type PlaceView,
  type PlacesResponse,
  type ResultsResponse,
  type LanguageCode,
  type SegmentView,
  type TranslationItemView,
  type TranslationResponse,
  TRANSLATION_LANGUAGES,
  type RunStatusResponse,
  type SearchResponse,
  type SearchView,
  type SummaryView,
} from "./types";

export const endpoints = {
  runs: () => "/api/runs",
  run: (runId: string) => `/api/runs/${encodeURIComponent(runId)}`,
  places: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/places`,
  search: (runId: string, index: number) =>
    `/api/runs/${encodeURIComponent(runId)}/places/${index}/search`,
  confirmation: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/confirmation`,
  verify: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/verify`,
  retry: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/retry`,
  results: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/results`,
  translations: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/translations`,
  report: (runId: string) => `/api/runs/${encodeURIComponent(runId)}/report.md`,
} as const;

export function createRun(input: CreateRunRequest, signal?: AbortSignal): Promise<CreateRunResponse> {
  return request(endpoints.runs(), {
    method: "POST",
    body: input,
    signal,
    parse: parseCreateRun,
  });
}

export function getRun(runId: string, signal?: AbortSignal): Promise<RunStatusResponse> {
  return request(endpoints.run(runId), { signal, parse: parseRunStatus });
}

export function getPlaces(runId: string, signal?: AbortSignal): Promise<PlacesResponse> {
  return request(endpoints.places(runId), { signal, parse: parsePlaces });
}

/** Searches another name for a place that needs confirmation (counts toward the limit). */
export function searchPlace(
  runId: string,
  index: number,
  name: string,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  return request(endpoints.search(runId, index), {
    method: "POST",
    body: { name },
    signal,
    parse: parseSearch,
  });
}

/** Sends every decision at once; the server checks each against its saved results. */
export function confirmPlaces(
  runId: string,
  decisions: Decision[],
  signal?: AbortSignal,
): Promise<ConfirmationResponse> {
  return request(endpoints.confirmation(runId), {
    method: "PUT",
    body: { decisions },
    signal,
    parse: parseConfirmation,
  });
}

/** The results of a completed run (409 `not_completed` otherwise). */
export function getResults(runId: string, signal?: AbortSignal): Promise<ResultsResponse> {
  return request(endpoints.results(runId), { signal, parse: parseResults });
}

/** Translations of a completed run's explanations and evidence (may take a few seconds). */
export function translateResults(
  runId: string,
  language: LanguageCode,
  signal?: AbortSignal,
): Promise<TranslationResponse> {
  return request(endpoints.translations(runId), {
    method: "POST",
    body: { language },
    signal,
    parse: parseTranslations,
  });
}

/** Starts verification of a run whose places are ready (POST, 202). */
export function startVerification(runId: string, signal?: AbortSignal): Promise<RunStatusResponse> {
  return request(endpoints.verify(runId), { method: "POST", signal, parse: parseRunStatus });
}

/** Restarts the phase of a failed or interrupted run (POST, 202). */
export function retryRun(runId: string, signal?: AbortSignal): Promise<RunStatusResponse> {
  return request(endpoints.retry(runId), { method: "POST", signal, parse: parseRunStatus });
}

// --- Parsers ----------------------------------------------------------------------
// Only the fields the UI relies on are checked; unknown extra fields are ignored.

export function parseCreateRun(data: unknown): CreateRunResponse {
  const body = expectObject(data, "response");
  const runId = expectString(body.run_id, "run_id");
  if (!RUN_ID_PATTERN.test(runId)) throw new ShapeError("run_id has an unexpected format");
  return { run_id: runId, status: expectOneOf(body.status, RUN_STATUSES, "status") };
}

export function parseRunStatus(data: unknown): RunStatusResponse {
  const body = expectObject(data, "response");
  const step = body.step === null ? null : expectNumber(body.step, "step");
  return {
    run_id: expectString(body.run_id, "run_id"),
    status: expectOneOf(body.status, RUN_STATUSES, "status"),
    phase: expectOneOf(body.phase, ["prepare", "verify"] as const, "phase"),
    step,
    total_steps: expectNumber(body.total_steps, "total_steps"),
    step_title: expectNullableString(body.step_title, "step_title"),
    message: expectNullableString(body.message, "message"),
    destination: expectString(body.destination, "destination"),
    created_at: expectString(body.created_at, "created_at"),
    updated_at: expectString(body.updated_at, "updated_at"),
    error: expectNullableString(body.error, "error"),
    summary: body.summary === null || body.summary === undefined ? null : parseSummary(body.summary),
    searches_used: expectNumber(body.searches_used, "searches_used"),
    search_limit: expectNumber(body.search_limit, "search_limit"),
  };
}

export function parseSummary(data: unknown): SummaryView {
  const body = expectObject(data, "summary");
  const count = (key: keyof SummaryView) => expectNumber(body[key], `summary.${key}`);
  return {
    total: count("total"),
    supported: count("supported"),
    contradicted: count("contradicted"),
    unable_to_verify: count("unable_to_verify"),
    not_verified: count("not_verified"),
    verification_failed: count("verification_failed"),
    completed_checks: count("completed_checks"),
  };
}

const AREAS = ["inside", "outside", "unknown"] as const;
const RESOLUTION_STATUSES = ["resolved", "ambiguous", "unresolved"] as const;
const REASONS = [
  "unique_match",
  "multiple_matches",
  "area_unverified",
  "outside_destination",
  "no_match",
  "lookup_failed",
  "manually_confirmed",
] as const;
const HINTS = ["no_candidates", "no_exact_match"] as const;

function expectBoolean(value: unknown, what: string): boolean {
  if (typeof value !== "boolean") throw new ShapeError(`${what} is not a boolean`);
  return value;
}

function expectList<T>(value: unknown, what: string, item: (data: unknown, what: string) => T): T[] {
  if (!Array.isArray(value)) throw new ShapeError(`${what} is not a list`);
  return value.map((data, n) => item(data, `${what}[${n}]`));
}

function parseHint(value: unknown, what: string): MatchHint | null {
  return value === null ? null : expectOneOf(value, HINTS, what);
}

function parseCandidate(data: unknown, what: string): CandidateView {
  const body = expectObject(data, what);
  return {
    provider_id: expectString(body.provider_id, `${what}.provider_id`),
    name: expectString(body.name, `${what}.name`),
    display_name: expectString(body.display_name, `${what}.display_name`),
    category: expectNullableString(body.category, `${what}.category`),
    area: expectOneOf(body.area, AREAS, `${what}.area`),
    website: expectNullableString(body.website, `${what}.website`),
    website_url: expectNullableString(body.website_url, `${what}.website_url`),
  };
}

function parseSearchView(data: unknown, what: string): SearchView {
  const body = expectObject(data, what);
  return {
    name: expectString(body.name, `${what}.name`),
    hint: parseHint(body.hint, `${what}.hint`),
    candidates: expectList(body.candidates, `${what}.candidates`, parseCandidate),
  };
}

function parsePlace(data: unknown, what: string): PlaceView {
  const body = expectObject(data, what);
  return {
    index: expectNumber(body.index, `${what}.index`),
    place_name: expectString(body.place_name, `${what}.place_name`),
    claim_ids: expectList(body.claim_ids, `${what}.claim_ids`, expectString),
    status: expectOneOf(body.status, RESOLUTION_STATUSES, `${what}.status`),
    reason: expectOneOf(body.reason, REASONS, `${what}.reason`),
    needs_confirmation: expectBoolean(body.needs_confirmation, `${what}.needs_confirmation`),
    hint: parseHint(body.hint, `${what}.hint`),
    candidates: expectList(body.candidates, `${what}.candidates`, parseCandidate),
    searches: expectList(body.searches, `${what}.searches`, parseSearchView),
    decision:
      body.decision === null
        ? null
        : expectOneOf(body.decision, ["chosen", "skipped"] as const, `${what}.decision`),
    selected_provider_id: expectNullableString(body.selected_provider_id, `${what}.selected_provider_id`),
  };
}

export function parsePlaces(data: unknown): PlacesResponse {
  const body = expectObject(data, "response");
  return {
    run_id: expectString(body.run_id, "run_id"),
    destination: expectString(body.destination, "destination"),
    editable: expectBoolean(body.editable, "editable"),
    places: expectList(body.places, "places", parsePlace),
    searches_used: expectNumber(body.searches_used, "searches_used"),
    search_limit: expectNumber(body.search_limit, "search_limit"),
  };
}

export function parseSearch(data: unknown): SearchResponse {
  const body = expectObject(data, "response");
  return {
    index: expectNumber(body.index, "index"),
    name: expectString(body.name, "name"),
    repeated: expectBoolean(body.repeated, "repeated"),
    hint: parseHint(body.hint, "hint"),
    candidates: expectList(body.candidates, "candidates", parseCandidate),
    searches_used: expectNumber(body.searches_used, "searches_used"),
    search_limit: expectNumber(body.search_limit, "search_limit"),
  };
}

export function parseConfirmation(data: unknown): ConfirmationResponse {
  const body = expectObject(data, "response");
  return {
    run_id: expectString(body.run_id, "run_id"),
    status: expectOneOf(body.status, RUN_STATUSES, "status"),
    places: expectList(body.places, "places", parsePlace),
  };
}

// --- Results ----------------------------------------------------------------------

function parseAnchor(data: unknown, what: string): AnchorView | null {
  if (data === null) return null;
  const body = expectObject(data, what);
  return {
    start: expectNumber(body.start, `${what}.start`),
    end: expectNumber(body.end, `${what}.end`),
    occurrences: expectNumber(body.occurrences, `${what}.occurrences`),
  };
}

function parseSegment(data: unknown, what: string): SegmentView {
  const body = expectObject(data, what);
  return {
    start: expectNumber(body.start, `${what}.start`),
    end: expectNumber(body.end, `${what}.end`),
    text: expectString(body.text, `${what}.text`),
    claim_ids: expectList(body.claim_ids, `${what}.claim_ids`, expectString),
  };
}

function parseEvidence(data: unknown, what: string): EvidenceView {
  const body = expectObject(data, what);
  return {
    evidence_id: expectString(body.evidence_id, `${what}.evidence_id`),
    excerpt: expectString(body.excerpt, `${what}.excerpt`),
    source_url: expectNullableString(body.source_url, `${what}.source_url`),
    retrieved_at: expectString(body.retrieved_at, `${what}.retrieved_at`),
    cited: expectBoolean(body.cited, `${what}.cited`),
  };
}

const CLAIM_TYPES = ["opening_hours", "reservation", "closure"] as const;
const VERIFICATION_STATUSES = ["completed", "not_verified", "failed"] as const;
const FACT_VERDICTS = ["supported", "contradicted", "insufficient_evidence"] as const;

function parseClaimResult(data: unknown, what: string): ClaimResultView {
  const body = expectObject(data, what);
  return {
    claim_id: expectString(body.claim_id, `${what}.claim_id`),
    place_name: expectString(body.place_name, `${what}.place_name`),
    claim_type: expectOneOf(body.claim_type, CLAIM_TYPES, `${what}.claim_type`),
    original_excerpt: expectString(body.original_excerpt, `${what}.original_excerpt`),
    normalized_statement: expectString(body.normalized_statement, `${what}.normalized_statement`),
    scope: expectList(body.scope, `${what}.scope`, expectString),
    label: expectString(body.label, `${what}.label`),
    status: expectOneOf(body.status, VERIFICATION_STATUSES, `${what}.status`),
    verdict:
      body.verdict === null ? null : expectOneOf(body.verdict, FACT_VERDICTS, `${what}.verdict`),
    explanation: expectNullableString(body.explanation, `${what}.explanation`),
    reason_text: expectNullableString(body.reason_text, `${what}.reason_text`),
    evidence: expectList(body.evidence, `${what}.evidence`, parseEvidence),
    checked_url: expectNullableString(body.checked_url, `${what}.checked_url`),
    retrieved_at: expectNullableString(body.retrieved_at, `${what}.retrieved_at`),
    anchor: parseAnchor(body.anchor, `${what}.anchor`),
  };
}

export function parseResults(data: unknown): ResultsResponse {
  const body = expectObject(data, "response");
  const claims = expectList(body.claims, "claims", parseClaimResult);
  if (new Set(claims.map((c) => c.claim_id)).size !== claims.length) {
    throw new ShapeError("claims have duplicate ids");
  }
  return {
    run_id: expectString(body.run_id, "run_id"),
    destination: expectString(body.destination, "destination"),
    guide_text: expectString(body.guide_text, "guide_text"),
    summary: parseSummary(body.summary),
    retrieved_from: expectNullableString(body.retrieved_from, "retrieved_from"),
    retrieved_to: expectNullableString(body.retrieved_to, "retrieved_to"),
    claims,
    segments: expectList(body.segments, "segments", parseSegment),
  };
}

function parseTranslationItem(data: unknown, what: string): TranslationItemView {
  const body = expectObject(data, what);
  const status = expectOneOf(body.status, ["translated", "same_language", "unavailable"] as const, `${what}.status`);
  const text = expectNullableString(body.text, `${what}.text`);
  if ((status === "translated") !== (text !== null)) throw new ShapeError(`${what}.text does not match its status`);
  return { id: expectString(body.id, `${what}.id`), status, text };
}

export function parseTranslations(data: unknown): TranslationResponse {
  const body = expectObject(data, "response");
  return {
    run_id: expectString(body.run_id, "run_id"),
    language: expectOneOf(body.language, TRANSLATION_LANGUAGES, "language"),
    items: expectList(body.items, "items", parseTranslationItem),
  };
}

/** A link the page may open: only plain http(s) URLs, checked again on the client. */
export function safeHref(url: string | null): string | null {
  if (url === null) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}
