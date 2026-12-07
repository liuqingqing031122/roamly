// One checked detail. By default: the outcome, the short explanation (or the reason
// there is no result), and the official page. Everything else (the guide's wording,
// the checked statement, every evidence excerpt, and retrieval dates) is one click
// away under "View evidence"; nothing is left out.
//
// Explanations (written by the AI model) and evidence (copied from websites) are
// untrusted: they are rendered as plain text, and only safe http(s) links are shown.

import { forwardRef } from "react";

import { safeHref } from "../../api/runs";
import type { ClaimResultView, EvidenceView } from "../../api/types";
import { CLAIM_TYPE_LABEL, OUTCOME_MEANING, outcomeOf } from "../../lib/results";
import { formatDateTime } from "./ResultsSummary";
import { OutcomeBadge } from "./Outcome";
import { EvidenceTranslation, LanguagePicker, ReadableText, useReading } from "./Translation";

interface ClaimDetailProps {
  claim: ClaimResultView;
  number: number;
  /** Other claims sharing the activated text, to switch between them. */
  siblings: { claimId: string; number: number; label: string }[];
  onSwitch: (claimId: string) => void;
  highlighted: boolean;
}

export const ClaimDetail = forwardRef<HTMLHeadingElement, ClaimDetailProps>(function ClaimDetail(
  { claim, number, siblings, onSwitch, highlighted },
  headingRef,
) {
  const outcome = outcomeOf(claim);
  const cited = claim.evidence.filter((e) => e.cited);
  const other = claim.evidence.filter((e) => !e.cited);
  const checked = safeHref(claim.checked_url);
  // The model's explanation for completed checks, else the reason there is no verdict,
  // else what the outcome means (part of the English UI, not translated).
  const why = claim.explanation
    ? { id: `${claim.claim_id}/explanation`, text: claim.explanation }
    : claim.reason_text
      ? { id: `${claim.claim_id}/reason`, text: claim.reason_text }
      : null;
  const reading = useReading();
  const translating = reading.language !== "original";

  return (
    <article aria-labelledby={`detail-${claim.claim_id}`} className="space-y-4">
      <header className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <OutcomeBadge outcome={outcome} />
          <span className="text-sm text-ink-muted">
            Detail {number} · {CLAIM_TYPE_LABEL[claim.claim_type]}
          </span>
        </div>
        <h3
          id={`detail-${claim.claim_id}`}
          ref={headingRef}
          tabIndex={-1}
          className="font-display text-xl leading-snug font-medium focus:outline-none"
        >
          {claim.place_name}
        </h3>
      </header>

      {why ? (
        <ReadableText key={`${why.id}-${reading.language}`} id={why.id} original={why.text} />
      ) : (
        <p className="leading-relaxed">{OUTCOME_MEANING[outcome]}</p>
      )}

      {checked && (
        <p className="text-sm">
          <span className="text-ink-muted">Official source: </span>
          <ExternalLink href={checked} />
        </p>
      )}

      {siblings.length > 0 && (
        <div className="rounded-xl border border-line bg-oat-field px-4 py-3 text-sm">
          <p>This text belongs to more than one detail.</p>
          <ul className="mt-2 flex flex-wrap gap-2">
            {siblings.map((s) => (
              <li key={s.claimId}>
                <button
                  type="button"
                  onClick={() => onSwitch(s.claimId)}
                  className="rounded-full border border-line-strong/60 px-3 py-1 font-medium hover:bg-white/60"
                >
                  Show detail {s.number} ({s.label})
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <LanguagePicker label="Read in" />

      <details className="group rounded-xl border border-line bg-oat-field/60 [&_summary::-webkit-details-marker]:hidden">
        <summary className="flex cursor-pointer list-none items-center justify-between gap-2 rounded-xl px-4 py-3 text-sm font-semibold text-accent-strong hover:bg-white/50">
          <span>
            View evidence
            {claim.evidence.length > 0 && (
              <span className="font-normal text-ink-muted"> ({claim.evidence.length})</span>
            )}
          </span>
          <Chevron />
        </summary>
        <div className="space-y-4 border-t border-line px-4 pt-3 pb-4">
          <section>
            <h4 className="text-xs font-semibold tracking-[0.14em] text-ink-muted uppercase">Your guide says</h4>
            <blockquote className="mt-2 border-l-2 border-line-strong/60 pl-3 font-display whitespace-pre-wrap">
              {claim.original_excerpt}
            </blockquote>
            <p className="mt-2 text-sm text-ink-muted">
              Checked as: {claim.normalized_statement}
              {claim.scope.length > 0 && <> ({claim.scope.join(", ")})</>}
            </p>
            {!highlighted && (
              <p className="mt-2 text-sm text-ink-muted">This wording isn't highlighted because it couldn't be found in the guide text.</p>
            )}
            {claim.anchor && claim.anchor.occurrences > 1 && (
              <p className="mt-2 text-sm text-ink-muted">
                This wording appears {claim.anchor.occurrences} times in your guide; the first one is highlighted.
              </p>
            )}
          </section>

          <section>
            <h4 className="text-xs font-semibold tracking-[0.14em] text-ink-muted uppercase">
              From the official website
            </h4>
            {claim.evidence.length === 0 ? (
              <p className="mt-2 text-sm text-ink-muted">No excerpts about this detail were found.</p>
            ) : (
              <>
                <p className="mt-1 text-sm text-ink-muted">
                  Quoted as published, in the website's language.
                  {translating && " AI translations are for reading only and may contain mistakes; the original is what was checked."}
                </p>
                <EvidenceList claimId={claim.claim_id} items={cited} label={other.length > 0 ? "Used for this result" : null} />
                <EvidenceList claimId={claim.claim_id} items={other} label={cited.length > 0 ? "Also found" : null} />
              </>
            )}
          </section>

          {claim.retrieved_at && (
            <p className="text-sm text-ink-muted">Website visited {formatDateTime(claim.retrieved_at)}</p>
          )}
        </div>
      </details>
    </article>
  );
});

function EvidenceList({
  claimId,
  items,
  label,
}: {
  claimId: string;
  items: EvidenceView[];
  label: string | null;
}) {
  if (items.length === 0) return null;
  return (
    <div className="mt-3">
      {label && <p className="text-sm font-semibold">{label}</p>}
      <ul className="mt-2 space-y-3">
        {items.map((item) => {
          const href = safeHref(item.source_url);
          return (
            <li key={item.evidence_id} className="rounded-xl border border-line bg-oat-field px-4 py-3">
              <blockquote className="text-[0.95rem] leading-relaxed break-words whitespace-pre-line">
                {item.excerpt}
              </blockquote>
              <EvidenceTranslation id={`${claimId}/evidence/${item.evidence_id}`} />
              <p className="mt-2 text-sm text-ink-muted">
                {href && (
                  <>
                    Source: <ExternalLink href={href} />
                    {" · "}
                  </>
                )}
                Retrieved {formatDateTime(item.retrieved_at)}
              </p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Chevron() {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="size-4 shrink-0 transition-transform group-open:rotate-180"
    >
      <path d="M4 6l4 4 4-4" />
    </svg>
  );
}

function ExternalLink({ href }: { href: string }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="break-all text-accent-strong underline underline-offset-2 hover:text-accent"
    >
      {displayUrl(href)}
      <span className="sr-only"> (opens in a new tab)</span>
    </a>
  );
}

function displayUrl(href: string): string {
  const url = new URL(href);
  const path = url.pathname === "/" ? "" : url.pathname;
  return `${url.hostname.replace(/^www\./, "")}${path}`;
}
