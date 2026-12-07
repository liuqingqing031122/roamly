// Types of the Roamly web API responses used by the frontend.
// They mirror backend/src/roamly/web/schemas.py; keep both in sync.

/** Limits enforced by the backend (CreateRunRequest). */
export const MAX_GUIDE_CHARS = 30_000; // roamly.cli.MAX_SOURCE_CHARS
export const MAX_DESTINATION_CHARS = 200; // MAX_NAME_CHARS

export const RUN_STATUSES = [
  "preparing",
  "needs_confirmation",
  "ready_to_verify",
  "verifying",
  "completed",
  "failed",
  "interrupted",
] as const;

export type RunStatus = (typeof RUN_STATUSES)[number];
export type RunPhase = "prepare" | "verify";

/** Run ids made by the server: `YYYYMMDD-HHMMSS-xxxxxx` (RUN_ID_PATTERN). */
export const RUN_ID_PATTERN = /^\d{8}-\d{6}-[0-9a-f]{6}$/;

export interface CreateRunRequest {
  guide_text: string;
  destination: string;
}

export interface CreateRunResponse {
  run_id: string;
  status: RunStatus;
}

export interface SummaryView {
  total: number;
  supported: number;
  contradicted: number;
  unable_to_verify: number;
  not_verified: number;
  verification_failed: number;
  completed_checks: number;
}

export interface RunStatusResponse {
  run_id: string;
  status: RunStatus;
  phase: RunPhase;
  /** The pipeline step (1-based) most recently started, or null before the first one. */
  step: number | null;
  total_steps: number;
  step_title: string | null;
  message: string | null;
  destination: string;
  created_at: string;
  updated_at: string;
  /**
   * A short server message for failed or interrupted runs. It can include pipeline
   * details, so the UI shows its own explanation instead.
   */
  error: string | null;
  summary: SummaryView | null;
  searches_used: number;
  search_limit: number;
}

export type AreaCheck = "inside" | "outside" | "unknown";
export type ResolutionStatus = "resolved" | "ambiguous" | "unresolved";
export type ResolutionReason =
  | "unique_match"
  | "multiple_matches"
  | "area_unverified"
  | "outside_destination"
  | "no_match"
  | "lookup_failed"
  | "manually_confirmed";
export type MatchHint = "no_candidates" | "no_exact_match";

export interface CandidateView {
  provider_id: string;
  name: string;
  display_name: string;
  category: string | null;
  area: AreaCheck;
  /** As recorded for the place; plain text, never used as a link. */
  website: string | null;
  /** A safe, public http(s) link, or null. */
  website_url: string | null;
}

export interface SearchView {
  name: string;
  hint: MatchHint | null;
  candidates: CandidateView[];
}

export interface PlaceView {
  index: number;
  place_name: string;
  claim_ids: string[];
  status: ResolutionStatus;
  reason: ResolutionReason;
  needs_confirmation: boolean;
  hint: MatchHint | null;
  candidates: CandidateView[];
  searches: SearchView[];
  decision: "chosen" | "skipped" | null;
  selected_provider_id: string | null;
}

export interface PlacesResponse {
  run_id: string;
  destination: string;
  editable: boolean;
  places: PlaceView[];
  searches_used: number;
  search_limit: number;
}

export interface SearchRequest {
  name: string;
}

export interface SearchResponse {
  index: number;
  name: string;
  /** The same name was already searched for this place; the result is shown again. */
  repeated: boolean;
  hint: MatchHint | null;
  candidates: CandidateView[];
  searches_used: number;
  search_limit: number;
}

/**
 * A decision for one place, by reference only: the server looks the candidate up in
 * its own saved results, so no candidate data or website is ever sent.
 */
export type Decision =
  | {
      index: number;
      action: "choose";
      provider_id: string;
      /** The manual search the candidate came from; omitted for the original candidates. */
      search_name?: string;
    }
  | { index: number; action: "skip" };

export interface ConfirmationRequest {
  decisions: Decision[];
}

export interface ConfirmationResponse {
  run_id: string;
  status: RunStatus;
  places: PlaceView[];
}

/** Limits enforced by the backend for manual searches (SearchRequest). */
export const MAX_SEARCH_NAME_CHARS = 200; // MAX_NAME_CHARS

// --- Results (GET /api/runs/{id}/results) --------------------------------------------

export type ClaimType = "opening_hours" | "reservation" | "closure";
export type VerificationStatus = "completed" | "not_verified" | "failed";
export type FactVerdict = "supported" | "contradicted" | "insufficient_evidence";

/**
 * Where a claim's excerpt is in the guide, in Unicode code points (not UTF-16 units),
 * so the UI never slices strings with it: it renders `segments` instead.
 */
export interface AnchorView {
  start: number;
  end: number;
  occurrences: number;
}

/** A consecutive piece of the guide; in order, the segments are the whole guide. */
export interface SegmentView {
  start: number;
  end: number;
  text: string;
  claim_ids: string[];
}

export interface EvidenceView {
  evidence_id: string;
  /** Verbatim text from a website: untrusted, shown as plain text only. */
  excerpt: string;
  source_url: string | null;
  retrieved_at: string;
  /** The result relies on it. */
  cited: boolean;
}

export interface ClaimResultView {
  claim_id: string;
  place_name: string;
  claim_type: ClaimType;
  original_excerpt: string;
  normalized_statement: string;
  scope: string[];
  /** The backend's technical label; the UI uses its own wording. */
  label: string;
  status: VerificationStatus;
  verdict: FactVerdict | null;
  /** Written by the AI model for completed checks: plain text only. */
  explanation: string | null;
  /** Why there is no verdict, or why nothing was found. */
  reason_text: string | null;
  evidence: EvidenceView[];
  checked_url: string | null;
  retrieved_at: string | null;
  anchor: AnchorView | null;
}

export interface ResultsResponse {
  run_id: string;
  destination: string;
  guide_text: string;
  summary: SummaryView;
  retrieved_from: string | null;
  retrieved_to: string | null;
  claims: ClaimResultView[];
  segments: SegmentView[];
}

// --- Translations (POST /api/runs/{id}/translations) ---------------------------------

/** Languages the server translates into (roamly.translation.LANGUAGES). */
export const TRANSLATION_LANGUAGES = ["en", "zh-Hans", "es", "fr", "de", "ja"] as const;
export type LanguageCode = (typeof TRANSLATION_LANGUAGES)[number];
export type TranslationStatus = "translated" | "same_language" | "unavailable";

/**
 * A translation of one shown text, for reading only. Ids: "<claim>/explanation",
 * "<claim>/reason", "<claim>/evidence/<evidence id>".
 */
export interface TranslationItemView {
  id: string;
  status: TranslationStatus;
  /** AI-generated: plain text only, and only when status is "translated". */
  text: string | null;
}

export interface TranslationResponse {
  run_id: string;
  language: LanguageCode;
  items: TranslationItemView[];
}

/** The backend's error body: {"error": {"code", "message"}}. */
export interface ErrorBody {
  code: string;
  message: string;
}
