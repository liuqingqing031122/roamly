// How verification results are worded and ordered for people. Everything here is
// derived from the saved results only: nothing is estimated or invented.

import type { ClaimResultView, ResultsResponse, SegmentView } from "../api/types";

/** One outcome per claim, in plain language. */
export type Outcome =
  | "needs_correction" // contradicted by the official website
  | "couldnt_confirm" // the website was checked but neither confirmed nor contradicted it
  | "not_checked" // there was nothing to check (e.g. the place was skipped, no website)
  | "unavailable" // the check itself failed
  | "supported";

/** Outcome groups for the summary and the list filter. */
export type OutcomeGroup = "needs_correction" | "unconfirmed" | "supported";

export const OUTCOME_LABEL: Record<Outcome, string> = {
  supported: "Supported",
  needs_correction: "Needs Correction",
  couldnt_confirm: "Couldn't Confirm",
  not_checked: "Not Checked",
  unavailable: "Check Unavailable",
};

/** What each outcome means, in one sentence. */
export const OUTCOME_MEANING: Record<Outcome, string> = {
  supported: "The official website says the same as your guide.",
  needs_correction: "The official website says something different from your guide.",
  couldnt_confirm:
    "The official website was checked, but it didn't clearly confirm or contradict this detail.",
  not_checked: "This detail wasn't compared with an official website.",
  unavailable: "Roamly tried to check this detail, but the check didn't work.",
};

export const GROUP_LABEL: Record<OutcomeGroup, string> = {
  needs_correction: "Needs Correction",
  unconfirmed: "Not Confirmed",
  supported: "Supported",
};

export function outcomeOf(claim: Pick<ClaimResultView, "status" | "verdict">): Outcome {
  switch (claim.status) {
    case "not_verified":
      return "not_checked";
    case "failed":
      return "unavailable";
    case "completed":
      if (claim.verdict === "supported") return "supported";
      if (claim.verdict === "contradicted") return "needs_correction";
      return "couldnt_confirm";
  }
}

export function groupOf(outcome: Outcome): OutcomeGroup {
  if (outcome === "supported") return "supported";
  if (outcome === "needs_correction") return "needs_correction";
  return "unconfirmed";
}

/** Most actionable first: corrections, then anything unconfirmed, then supported. */
const PRIORITY: Record<Outcome, number> = {
  needs_correction: 0,
  couldnt_confirm: 1,
  not_checked: 2,
  unavailable: 3,
  supported: 4,
};

/** The claims by priority; claims of the same outcome keep their order in the guide. */
export function byPriority(claims: ClaimResultView[]): ClaimResultView[] {
  return claims
    .map((claim, n) => ({ claim, n }))
    .sort((a, b) => PRIORITY[outcomeOf(a.claim)] - PRIORITY[outcomeOf(b.claim)] || a.n - b.n)
    .map(({ claim }) => claim);
}

/** The most serious outcome among several claims (for text shared by them). */
export function mostSerious(outcomes: Outcome[]): Outcome {
  return outcomes.reduce((worst, o) => (PRIORITY[o] < PRIORITY[worst] ? o : worst), "supported");
}

// --- Summary --------------------------------------------------------------------------

export interface Counts {
  total: number;
  supported: number;
  needsCorrection: number;
  couldntConfirm: number;
  notChecked: number;
  unavailable: number;
  /** couldntConfirm + notChecked + unavailable */
  unconfirmed: number;
}

/** Counted from the claims themselves, so the numbers always match the list. */
export function countOutcomes(claims: ClaimResultView[]): Counts {
  const counts = { supported: 0, needs_correction: 0, couldnt_confirm: 0, not_checked: 0, unavailable: 0 };
  for (const claim of claims) counts[outcomeOf(claim)] += 1;
  return {
    total: claims.length,
    supported: counts.supported,
    needsCorrection: counts.needs_correction,
    couldntConfirm: counts.couldnt_confirm,
    notChecked: counts.not_checked,
    unavailable: counts.unavailable,
    unconfirmed: counts.couldnt_confirm + counts.not_checked + counts.unavailable,
  };
}

const details = (n: number) => (n === 1 ? "1 detail" : `${n} details`);

/**
 * A heading and one short sentence about the findings. Corrections come first; a
 * guide with corrections is never called accurate, and unconfirmed details are never
 * described as wrong.
 */
export function summaryMessage(counts: Counts): { heading: string; text: string } {
  const { total, supported, needsCorrection, unconfirmed } = counts;
  if (total === 0) {
    return {
      heading: "No details to check",
      text: "Roamly found no opening hours, closures, or reservation rules to check in this guide.",
    };
  }
  if (needsCorrection > 0) {
    const also = unconfirmed > 0 ? `; ${details(unconfirmed)} couldn't be confirmed either way` : "";
    return {
      heading: needsCorrection === 1 ? "1 detail needs correction" : `${needsCorrection} details need correction`,
      text: `The official website says something different, so check ${needsCorrection === 1 ? "it" : "them"} before you travel${also}.`,
    };
  }
  if (unconfirmed > 0) {
    return supported > 0
      ? {
          heading: "Some details couldn't be confirmed",
          text: `${supported} of ${total} matched official websites; the other ${unconfirmed} couldn't be confirmed, which doesn't mean ${unconfirmed === 1 ? "it's" : "they're"} wrong.`,
        }
      : {
          heading: "Nothing could be confirmed",
          text: `Roamly couldn't confirm ${total === 1 ? "this detail" : "these details"}, which doesn't mean ${total === 1 ? "it's" : "they're"} wrong.`,
        };
  }
  return {
    heading: total === 1 ? "The detail matched official sources" : "Every detail matched official sources",
    text: "They matched at the time of checking; opening hours and rules can change.",
  };
}

/** The detail shown first: the first correction, else the first unconfirmed, else the first. */
export function firstToShow(claims: ClaimResultView[]): ClaimResultView | undefined {
  return byPriority(claims)[0];
}

// --- The guide ------------------------------------------------------------------------

/**
 * The segments to show. They must be the whole guide in order; if they are not (which
 * the server never sends), the guide is shown without highlights rather than altered.
 * Claim ids the results don't contain are dropped.
 */
export function guideSegments(results: ResultsResponse): { segments: SegmentView[]; intact: boolean } {
  const known = new Set(results.claims.map((c) => c.claim_id));
  const joined = results.segments.map((s) => s.text).join("");
  if (joined !== results.guide_text) {
    return {
      segments: [{ start: 0, end: 0, text: results.guide_text, claim_ids: [] }],
      intact: false,
    };
  }
  return {
    segments: results.segments.map((s) => ({ ...s, claim_ids: s.claim_ids.filter((id) => known.has(id)) })),
    intact: true,
  };
}

/** Claims that are highlighted somewhere in the guide. */
export function highlightedIds(segments: SegmentView[]): Set<string> {
  return new Set(segments.flatMap((s) => s.claim_ids));
}

export const CLAIM_TYPE_LABEL: Record<ClaimResultView["claim_type"], string> = {
  opening_hours: "Opening hours",
  reservation: "Reservations",
  closure: "Closures",
};
