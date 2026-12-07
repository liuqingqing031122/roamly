// The printable report (A4) behind "Download PDF". It is built only from the loaded
// results and the translations already loaded for the chosen language: printing never
// asks for anything. The browser turns it into a PDF ("Save as PDF"), with system fonts
// for every script and clickable links.
//
// It is rendered outside the app root while printing; print CSS (index.css) then shows
// only the report. All guide, model, and website text is plain text.

import { createPortal } from "react-dom";

import { safeHref } from "../../api/runs";
import type { ClaimResultView, LanguageCode, ResultsResponse, SegmentView } from "../../api/types";
import {
  byPriority,
  CLAIM_TYPE_LABEL,
  OUTCOME_LABEL,
  OUTCOME_MEANING,
  outcomeOf,
  summaryMessage,
  type Counts,
} from "../../lib/results";
import { formatDate, formatDateTime } from "./ResultsSummary";
import { languageLabel } from "./Translation";

export interface PrintTranslation {
  language: LanguageCode;
  /** The translation of a shown text, or null when there is none to use. */
  translated: (id: string) => string | null;
}

interface PrintReportProps {
  results: ResultsResponse;
  segments: SegmentView[];
  numbers: Map<string, number>;
  counts: Counts;
  /** Null for the original-language report. */
  translation: PrintTranslation | null;
}

export function PrintReport(props: PrintReportProps) {
  return createPortal(<Report {...props} />, document.body);
}

function Report({ results, segments, numbers, counts, translation }: PrintReportProps) {
  const message = summaryMessage(counts);
  const visited = visitedText(results.retrieved_from, results.retrieved_to);

  return (
    <article className="print-report" aria-label="Printable verification report" data-testid="print-report">
      <header className="pr-keep border-b border-[#c9c0ab] pb-4">
        <p className="text-[9pt] font-semibold tracking-[0.25em] text-[#3a5644] uppercase">Roamly</p>
        <h1 className="mt-1 font-display text-[22pt] leading-tight">Verification report: {results.destination}</h1>
        <p className="mt-2 text-[9.5pt] text-[#5c5a50]">
          Run {results.run_id}
          {visited && <> · Official websites visited {visited}</>}
        </p>
        <p className="mt-1 text-[9.5pt] text-[#5c5a50]">
          {translation
            ? `Explanations and official evidence include AI translations into ${languageLabel(translation.language)}, for reference only. The original texts are included and are what was checked.`
            : "Explanations and official evidence are shown in their original language."}
        </p>
      </header>

      <section className="pr-keep mt-6">
        <h2 className="font-display text-[15pt]">{message.heading}</h2>
        <p className="mt-1">{message.text}</p>
        <table className="mt-3 w-full border-collapse text-[10pt]">
          <tbody>
            {(
              [
                ["Needs Correction", counts.needsCorrection],
                ["Couldn't Confirm", counts.couldntConfirm],
                ["Not Checked", counts.notChecked],
                ["Check Unavailable", counts.unavailable],
                ["Supported", counts.supported],
              ] as const
            ).map(([label, value]) => (
              <tr key={label} className="border-b border-[#e3dccb]">
                <th scope="row" className="py-1 text-left font-normal">{label}</th>
                <td className="py-1 text-right font-semibold tabular-nums">{value}</td>
              </tr>
            ))}
            <tr>
              <th scope="row" className="py-1 text-left font-semibold">Details checked</th>
              <td className="py-1 text-right font-semibold tabular-nums">{counts.total}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="mt-8">
        <h2 className="pr-keep-next font-display text-[15pt]">Your guide</h2>
        <p className="mt-1 text-[9pt] text-[#5c5a50]">
          Exactly as entered. Checked details are underlined and numbered.
        </p>
        <div data-testid="print-guide" className="mt-3 font-display text-[11pt] leading-[1.7] break-words whitespace-pre-wrap">
          {segments.map((segment, n) => {
            if (segment.claim_ids.length === 0) return <span key={n}>{segment.text}</span>;
            const last = segment.claim_ids.filter((id) => isLastPiece(segments, n, id)).map((id) => numbers.get(id));
            return (
              <span
                key={n}
                data-numbers={last.length > 0 ? last.join(",") : undefined}
                className="pr-mark underline decoration-[#8e887a] decoration-1 underline-offset-[3px]"
              >
                {segment.text}
              </span>
            );
          })}
        </div>
      </section>

      <section className="mt-8">
        <h2 className="pr-keep-next font-display text-[15pt]">Checked details</h2>
        {byPriority(results.claims).map((claim) => (
          <ClaimReport
            key={claim.claim_id}
            claim={claim}
            number={numbers.get(claim.claim_id) ?? 0}
            translation={translation}
          />
        ))}
      </section>

      <footer className="pr-keep mt-8 border-t border-[#c9c0ab] pt-3 text-[8.5pt] text-[#5c5a50]">
        Roamly compares travel details with official websites at the time shown. Opening
        hours, prices, and rules can change, so confirm anything important before you travel.
        AI translations are for reference only; the original official text is authoritative.
      </footer>
    </article>
  );
}

function ClaimReport({
  claim,
  number,
  translation,
}: {
  claim: ClaimResultView;
  number: number;
  translation: PrintTranslation | null;
}) {
  const outcome = outcomeOf(claim);
  const whyId = claim.explanation ? `${claim.claim_id}/explanation` : `${claim.claim_id}/reason`;
  const why = claim.explanation ?? claim.reason_text;
  const checked = safeHref(claim.checked_url);

  return (
    <section data-testid="print-claim" className="pr-claim mt-5 border-t border-[#e3dccb] pt-4">
      {/* The heading, outcome, and quoted text stay on one page. */}
      <div className="pr-keep">
      <h3 className="text-[11.5pt] font-semibold">
        {number}. {claim.place_name}{" "}
        <span className="font-normal text-[#5c5a50]">· {CLAIM_TYPE_LABEL[claim.claim_type]}</span>
      </h3>
      <p className="mt-1 text-[10.5pt]">
        <span className="font-semibold">{OUTCOME_LABEL[outcome]}</span>
        <span className="text-[#5c5a50]"> — {OUTCOME_MEANING[outcome]}</span>
      </p>

      <Label>Your guide says</Label>
      <p className="border-l-2 border-[#c9c0ab] pl-3 font-display whitespace-pre-wrap">{claim.original_excerpt}</p>
      <p className="mt-1 text-[9.5pt] text-[#5c5a50]">
        Checked as: {claim.normalized_statement}
        {claim.scope.length > 0 && <> ({claim.scope.join(", ")})</>}
      </p>
      </div>

      {why && (
        <>
          <Label>{claim.explanation ? "What Roamly found" : "Why there is no result"}</Label>
          <Translatable id={whyId} original={why} translation={translation} />
        </>
      )}

      {checked && (
        <p className="mt-2 text-[9.5pt]">
          Official source: <PrintLink href={checked} />
          {claim.retrieved_at && <span className="text-[#5c5a50]"> · visited {formatDateTime(claim.retrieved_at)}</span>}
        </p>
      )}

      {claim.evidence.length > 0 && (
        <>
          <Label>From the official website</Label>
          <ul className="space-y-2.5">
            {claim.evidence.map((item) => {
              const href = safeHref(item.source_url);
              return (
                <li key={item.evidence_id} className="pr-keep rounded border border-[#e3dccb] px-3 py-2">
                  <p className="text-[9pt] text-[#5c5a50]">
                    {item.cited ? "Used for this result" : "Also found"} · original text
                  </p>
                  <p className="whitespace-pre-line">{item.excerpt}</p>
                  {translation && (
                    <EvidenceTranslation
                      id={`${claim.claim_id}/evidence/${item.evidence_id}`}
                      translation={translation}
                    />
                  )}
                  <p className="mt-1 text-[9pt] text-[#5c5a50]">
                    {href && (
                      <>
                        Source: <PrintLink href={href} /> ·{" "}
                      </>
                    )}
                    retrieved {formatDateTime(item.retrieved_at)}
                  </p>
                </li>
              );
            })}
          </ul>
        </>
      )}
    </section>
  );
}

/** A Roamly text, with its translation first when there is one, and always the original. */
function Translatable({
  id,
  original,
  translation,
}: {
  id: string;
  original: string;
  translation: PrintTranslation | null;
}) {
  const translated = translation?.translated(id) ?? null;
  if (!translation || translated === null) {
    return (
      <>
        <p className="whitespace-pre-line">{original}</p>
        {translation && <NoTranslation />}
      </>
    );
  }
  return (
    <>
      <p lang={translation.language} className="whitespace-pre-line">{translated}</p>
      <p className="mt-0.5 text-[8.5pt] text-[#5c5a50]">AI translation ({languageLabel(translation.language)}). Original:</p>
      <p className="text-[9.5pt] whitespace-pre-line text-[#5c5a50]">{original}</p>
    </>
  );
}

function EvidenceTranslation({ id, translation }: { id: string; translation: PrintTranslation }) {
  const translated = translation.translated(id);
  if (translated === null) return <NoTranslation />;
  return (
    <div className="mt-1.5 border-l-2 border-dashed border-[#8e887a] pl-2.5">
      <p className="text-[8.5pt] text-[#5c5a50]">AI translation ({languageLabel(translation.language)})</p>
      <p lang={translation.language} className="whitespace-pre-line">{translated}</p>
    </div>
  );
}

function NoTranslation() {
  return <p className="mt-0.5 text-[8.5pt] text-[#5c5a50]">No AI translation available; the original is shown.</p>;
}

function Label({ children }: { children: string }) {
  return (
    <p className="pr-keep-next mt-3 mb-1 text-[8.5pt] font-semibold tracking-[0.12em] text-[#5c5a50] uppercase">
      {children}
    </p>
  );
}

/** The full URL as the link text, so it can be read on paper as well as clicked. */
function PrintLink({ href }: { href: string }) {
  return (
    <a href={href} className="break-all text-[#3a5644] underline">
      {href}
    </a>
  );
}

function isLastPiece(segments: SegmentView[], index: number, claimId: string): boolean {
  return !segments.slice(index + 1).some((s) => s.claim_ids.includes(claimId));
}

function visitedText(from: string | null, to: string | null): string | null {
  if (!from) return null;
  const a = formatDate(from);
  const b = to ? formatDate(to) : a;
  return a === b ? `on ${a}` : `between ${a} and ${b}`;
}
