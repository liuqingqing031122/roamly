import { describe, expect, it } from "vitest";

import { claimResult, GUIDE_TEXT, resultsResponse, segmentsOf } from "../test/api";
import {
  byPriority,
  countOutcomes,
  firstToShow,
  guideSegments,
  mostSerious,
  outcomeOf,
  summaryMessage,
  type Counts,
} from "./results";

function counts(partial: Partial<Counts>): Counts {
  const c = { supported: 0, needsCorrection: 0, couldntConfirm: 0, notChecked: 0, unavailable: 0, ...partial };
  const unconfirmed = c.couldntConfirm + c.notChecked + c.unavailable;
  return { ...c, unconfirmed, total: c.supported + c.needsCorrection + unconfirmed };
}

describe("Outcomes", () => {
  it("names every result in plain language", () => {
    expect(outcomeOf({ status: "completed", verdict: "supported" })).toBe("supported");
    expect(outcomeOf({ status: "completed", verdict: "contradicted" })).toBe("needs_correction");
    expect(outcomeOf({ status: "completed", verdict: "insufficient_evidence" })).toBe("couldnt_confirm");
    expect(outcomeOf({ status: "not_verified", verdict: null })).toBe("not_checked");
    expect(outcomeOf({ status: "failed", verdict: null })).toBe("unavailable");
  });

  it("lists corrections first and keeps the guide order within each outcome", () => {
    const order = byPriority(resultsResponse().claims).map((c) => c.claim_id);
    expect(order).toEqual(["claim-2", "claim-3", "claim-4", "claim-5", "claim-1"]);
    expect(mostSerious(["supported", "couldnt_confirm", "needs_correction"])).toBe("needs_correction");
  });

  it("counts outcomes from the claims", () => {
    expect(countOutcomes(resultsResponse().claims)).toEqual({
      total: 5,
      supported: 1,
      needsCorrection: 1,
      couldntConfirm: 1,
      notChecked: 1,
      unavailable: 1,
      unconfirmed: 3,
    });
  });
});

describe("Summary message", () => {
  it("puts corrections first, in one sentence, and never calls the guide accurate", () => {
    const message = summaryMessage(counts({ supported: 4, needsCorrection: 1, couldntConfirm: 2 }));
    expect(message.heading).toBe("1 detail needs correction");
    expect(message.text).toBe(
      "The official website says something different, so check it before you travel; 2 details couldn't be confirmed either way.",
    );
    expect(message.text).not.toMatch(/reliable|accurate|correct\b/i);
    expect(message.text.split(". ")).toHaveLength(1);
    expect(summaryMessage(counts({ needsCorrection: 2 })).text).toBe(
      "The official website says something different, so check them before you travel.",
    );
  });

  it("does not describe unconfirmed details as wrong", () => {
    const some = summaryMessage(counts({ supported: 2, notChecked: 1 }));
    expect(some.heading).toBe("Some details couldn't be confirmed");
    expect(some.text).toBe("2 of 3 matched official websites; the other 1 couldn't be confirmed, which doesn't mean it's wrong.");

    const none = summaryMessage(counts({ couldntConfirm: 2, unavailable: 1 }));
    expect(none.heading).toBe("Nothing could be confirmed");
    expect(none.text).toBe("Roamly couldn't confirm these details, which doesn't mean they're wrong.");
    expect(none.text).not.toMatch(/incorrect|differ|correction/i);
  });

  it("only says everything matched when it did", () => {
    const all = summaryMessage(counts({ supported: 3 }));
    expect(all.heading).toBe("Every detail matched official sources");
    expect(all.text).toBe("They matched at the time of checking; opening hours and rules can change.");
    expect(summaryMessage(counts({ supported: 1 })).heading).toBe("The detail matched official sources");
    expect(summaryMessage(counts({})).heading).toBe("No details to check");
  });

  it("shows the most actionable detail first", () => {
    expect(firstToShow(resultsResponse().claims)?.claim_id).toBe("claim-2");
    const [supported, , unconfirmed] = resultsResponse().claims;
    expect(firstToShow([supported!, unconfirmed!])?.claim_id).toBe("claim-3");
    expect(firstToShow([supported!])?.claim_id).toBe("claim-1");
    expect(firstToShow([])).toBeUndefined();
  });
});

describe("Guide segments", () => {
  it("keeps the server's segments when they are the whole guide", () => {
    const results = resultsResponse();
    const { segments, intact } = guideSegments(results);
    expect(intact).toBe(true);
    expect(segments.map((s) => s.text).join("")).toBe(GUIDE_TEXT);
  });

  it("shows the guide unchanged, without highlights, if the segments don't match it", () => {
    const results = resultsResponse({ segments: segmentsOf([["Something else", ["claim-1"]]]) });
    const { segments, intact } = guideSegments(results);
    expect(intact).toBe(false);
    expect(segments).toEqual([{ start: 0, end: 0, text: GUIDE_TEXT, claim_ids: [] }]);
  });

  it("drops claim ids the results don't contain", () => {
    const results = resultsResponse({
      claims: [claimResult()],
      segments: segmentsOf([[GUIDE_TEXT, ["claim-1", "claim-9"]]]),
    });
    expect(guideSegments(results).segments[0]!.claim_ids).toEqual(["claim-1"]);
  });
});
