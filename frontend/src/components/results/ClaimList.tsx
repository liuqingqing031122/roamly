// Every checked detail, most actionable first, with a filter by outcome group. It is
// also the way in for keyboard and screen reader users, and it holds details whose
// wording couldn't be highlighted in the guide.

import { useState } from "react";

import type { ClaimResultView } from "../../api/types";
import {
  byPriority,
  CLAIM_TYPE_LABEL,
  GROUP_LABEL,
  groupOf,
  outcomeOf,
  type Counts,
  type OutcomeGroup,
} from "../../lib/results";
import { Card } from "../ui";
import { OutcomeBadge } from "./Outcome";

type Filter = "all" | OutcomeGroup;

interface ClaimListProps {
  claims: ClaimResultView[];
  counts: Counts;
  numbers: Map<string, number>;
  highlighted: Set<string>;
  selectedId: string | null;
  onSelect: (claimId: string, trigger: HTMLElement) => void;
}

export function ClaimList({ claims, counts, numbers, highlighted, selectedId, onSelect }: ClaimListProps) {
  const [filter, setFilter] = useState<Filter>("all");
  const filters: { value: Filter; label: string; count: number }[] = [
    { value: "all", label: "All", count: counts.total },
    { value: "needs_correction", label: GROUP_LABEL.needs_correction, count: counts.needsCorrection },
    { value: "unconfirmed", label: GROUP_LABEL.unconfirmed, count: counts.unconfirmed },
    { value: "supported", label: GROUP_LABEL.supported, count: counts.supported },
  ];
  const shown = byPriority(claims).filter((c) => filter === "all" || groupOf(outcomeOf(c)) === filter);

  return (
    <Card className="p-0! sm:p-0!">
      <details className="group [&_summary::-webkit-details-marker]:hidden">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 rounded-3xl px-6 py-5 hover:bg-white/30 sm:px-8">
        <div>
          <h2 id="all-details" className="font-display text-2xl font-medium tracking-tight">
            All checks <span className="tabular-nums">({counts.total})</span>
          </h2>
          <span className="mt-0.5 block text-sm text-ink-muted">{overview(counts)}</span>
        </div>
        <svg
          aria-hidden="true"
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="size-5 shrink-0 text-ink-muted transition-transform group-open:rotate-180"
        >
          <path d="M4 6l4 4 4-4" />
        </svg>
      </summary>
      <div className="px-6 pb-6 sm:px-8 sm:pb-8">
      <p className="text-sm text-ink-muted">Corrections are listed first.</p>
      <div role="group" aria-label="Show details" className="mt-3 flex flex-wrap gap-2">
        {filters.map((f) => (
          <button
            key={f.value}
            type="button"
            aria-pressed={filter === f.value}
            onClick={() => setFilter(f.value)}
            className="rounded-full border border-line-strong/60 px-3.5 py-1.5 text-sm font-medium transition-colors hover:bg-white/60 aria-pressed:border-accent aria-pressed:bg-accent aria-pressed:text-white"
          >
            {f.label} <span className="tabular-nums">({f.count})</span>
          </button>
        ))}
      </div>

      {shown.length === 0 ? (
        <p className="mt-5 text-ink-muted">No details in this group.</p>
      ) : (
        <ul aria-labelledby="all-details" className="mt-5 divide-y divide-line border-y border-line">
          {shown.map((claim) => {
            const number = numbers.get(claim.claim_id);
            const selected = claim.claim_id === selectedId;
            return (
              <li key={claim.claim_id} className={`py-4 ${selected ? "bg-oat-field/70" : ""}`}>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="flex size-6 items-center justify-center rounded-full bg-ink/75 text-xs font-semibold text-oat tabular-nums">
                    <span className="sr-only">Detail </span>
                    {number}
                  </span>
                  <OutcomeBadge outcome={outcomeOf(claim)} />
                  <span className="text-sm text-ink-muted">{CLAIM_TYPE_LABEL[claim.claim_type]}</span>
                </div>
                <p className="mt-2 font-semibold">{claim.place_name}</p>
                <p className="mt-0.5 text-ink-muted">{claim.normalized_statement}</p>
                {!highlighted.has(claim.claim_id) && (
                  <p className="mt-1 text-sm text-ink-muted">Not highlighted in the guide.</p>
                )}
                <button
                  type="button"
                  onClick={(event) => onSelect(claim.claim_id, event.currentTarget)}
                  aria-pressed={selected}
                  className="mt-2 text-sm font-semibold text-accent-strong underline underline-offset-2 hover:text-accent"
                >
                  {selected ? "Showing details" : "Show details"}
                  <span className="sr-only"> for detail {number}, {claim.place_name}</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      </div>
      </details>
    </Card>
  );
}

/** "1 needs correction · 2 not confirmed · 3 supported", leaving out zeros. */
function overview(counts: Counts): string {
  return [
    counts.needsCorrection && `${counts.needsCorrection} ${counts.needsCorrection === 1 ? "needs" : "need"} correction`,
    counts.unconfirmed && `${counts.unconfirmed} not confirmed`,
    counts.supported && `${counts.supported} supported`,
  ]
    .filter(Boolean)
    .join(" · ");
}
