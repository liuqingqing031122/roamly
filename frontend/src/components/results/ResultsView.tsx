// The results of a completed run: a summary, the annotated guide, the selected
// detail, and the list of all details. On wide screens the detail sits beside the
// guide; on narrow screens it opens in a modal dialog.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { endpoints } from "../../api/runs";
import type { ResultsResponse } from "../../api/types";
import { useResults } from "../../hooks/useResults";
import { useTranslations } from "../../hooks/useTranslations";
import {
  countOutcomes,
  firstToShow,
  guideSegments,
  highlightedIds,
  OUTCOME_LABEL,
  outcomeOf,
  type Outcome,
} from "../../lib/results";
import { placeName } from "../../lib/steps";
import { Button, ButtonLink, Card, Notice, Spinner } from "../ui";
import { ClaimDetail } from "./ClaimDetail";
import { ClaimList } from "./ClaimList";
import { GuideText } from "./GuideText";
import { OutcomeBadge } from "./Outcome";
import { ResultsSummary } from "./ResultsSummary";
import { PdfExport, usePrint } from "./PdfExport";
import { PrintReport } from "./PrintReport";
import { LanguagePicker, TranslationProvider } from "./Translation";

export function Results({ runId, onNotCompleted }: { runId: string; onNotCompleted: () => void }) {
  const { load, reload } = useResults(runId, onNotCompleted);

  if (load.kind === "loading") {
    return (
      <Card>
        <p role="status" className="flex items-center gap-3 text-ink-muted">
          <Spinner className="size-5 text-accent" />
          Loading your results…
        </p>
      </Card>
    );
  }
  if (load.kind === "error") {
    return (
      <Card>
        <Notice tone="danger" role="alert" title="We couldn't load your results">
          {load.message}
        </Notice>
        <Button className="mt-4" onClick={reload}>
          Try again
        </Button>
      </Card>
    );
  }
  return <ResultsView results={load.results} />;
}

const WIDE_QUERY = "(min-width: 1024px)";

/** Whether the detail can sit beside the guide (assumed when media queries are unavailable). */
function useWide(): boolean {
  const [query] = useState(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia(WIDE_QUERY)
      : null,
  );
  const [wide, setWide] = useState(() => query?.matches ?? true);
  useEffect(() => {
    if (!query) return;
    const update = () => setWide(query.matches);
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, [query]);
  return wide;
}

interface Selection {
  claimId: string;
  /** All claims sharing the activated guide text (the selected one included). */
  group: string[];
}

export function ResultsView({ results }: { results: ResultsResponse }) {
  const wide = useWide();
  const translations = useTranslations(results.run_id);
  const printing = usePrint(`Roamly report – ${placeName(results.destination)} – ${results.run_id}`);
  // On wide screens the most important detail is shown straight away; on narrow ones
  // nothing opens until the person taps a highlight.
  const [selection, setSelection] = useState<Selection | null>(() => {
    const first = wide ? firstToShow(results.claims) : undefined;
    return first ? { claimId: first.claim_id, group: [first.claim_id] } : null;
  });
  const trigger = useRef<HTMLElement | null>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const focusPending = useRef(false);

  const { segments, intact } = useMemo(() => guideSegments(results), [results]);
  const counts = useMemo(() => countOutcomes(results.claims), [results]);
  const numbers = useMemo(() => new Map(results.claims.map((c, n) => [c.claim_id, n + 1])), [results]);
  const outcomes = useMemo(
    () => new Map<string, Outcome>(results.claims.map((c) => [c.claim_id, outcomeOf(c)])),
    [results],
  );
  const highlighted = useMemo(() => highlightedIds(segments), [segments]);
  const present = (["needs_correction", "couldnt_confirm", "not_checked", "unavailable", "supported"] as Outcome[]).filter(
    (o) => [...outcomes.values()].includes(o),
  );

  const claim = selection ? results.claims.find((c) => c.claim_id === selection.claimId) : undefined;

  const select = useCallback((claimId: string, group: string[], from: HTMLElement) => {
    trigger.current = from;
    focusPending.current = true;
    setSelection({ claimId, group });
  }, []);

  const close = useCallback(() => {
    setSelection(null);
    trigger.current?.focus();
  }, []);

  // Move focus to the detail that was opened, so it is read next.
  useEffect(() => {
    if (!selection || !focusPending.current) return;
    focusPending.current = false;
    if (wide) {
      headingRef.current?.focus();
      return;
    }
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) {
      if (typeof dialog.showModal === "function") dialog.showModal();
      else dialog.setAttribute("open", "");
    }
    headingRef.current?.focus();
  }, [selection, wide]);

  // Leaving the narrow layout closes the dialog; the detail then shows beside the guide.
  useEffect(() => {
    if (wide && dialogRef.current?.open) dialogRef.current.close();
  }, [wide]);

  const detail = claim && (
    <ClaimDetail
      ref={headingRef}
      claim={claim}
      number={numbers.get(claim.claim_id) ?? 0}
      highlighted={highlighted.has(claim.claim_id)}
      siblings={(selection?.group ?? [])
        .filter((id) => id !== claim.claim_id)
        .map((id) => ({
          claimId: id,
          number: numbers.get(id) ?? 0,
          label: OUTCOME_LABEL[outcomes.get(id) ?? "couldnt_confirm"],
        }))}
      onSwitch={(id) => {
        focusPending.current = true;
        setSelection((current) => (current ? { ...current, claimId: id } : current));
      }}
    />
  );

  return (
    <TranslationProvider value={translations}>
    <div className="space-y-6">
      <ResultsSummary
        counts={counts}
        results={results}
        actions={
          <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
            <LanguagePicker />
            <PdfExport print={printing.print} busy={printing.request !== null} error={printing.error} />
          </div>
        }
      />

      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <div className="space-y-6">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-display text-2xl font-medium tracking-tight">Your guide</h2>
              {highlighted.size > 0 && (
                <p className="inline-flex items-center gap-2 rounded-full bg-accent px-3.5 py-1.5 text-sm font-medium text-white">
                  <TapIcon />
                  Tap highlighted text to see what we found.
                </p>
              )}
            </div>
            {present.length > 0 && (
              <ul aria-label="Highlight key" className="mt-3 flex flex-wrap gap-2">
                {present.map((o) => (
                  <li key={o}>
                    <OutcomeBadge outcome={o} />
                  </li>
                ))}
              </ul>
            )}
            {!intact && (
              <Notice tone="info" className="mt-4">
                The checked details couldn't be placed in your text, so they are listed below
                instead.
              </Notice>
            )}
            <div className="mt-5 rounded-2xl border border-line bg-oat-field px-5 py-5 sm:px-7 sm:py-6">
              <GuideText
                segments={segments}
                numbers={numbers}
                outcomes={outcomes}
                selectedId={selection?.claimId ?? null}
                onSelect={(group, from) => select(group[0]!, group, from)}
              />
            </div>
          </Card>

          <ClaimList
            claims={results.claims}
            counts={counts}
            numbers={numbers}
            highlighted={highlighted}
            selectedId={selection?.claimId ?? null}
            onSelect={(id, from) => select(id, [id], from)}
          />
        </div>

        {wide && (
          <aside aria-label="Selected detail" className="lg:sticky lg:top-6">
            <Card className="max-h-[calc(100dvh-3rem)] overflow-y-auto">
              {detail ?? <EmptyDetail />}
            </Card>
          </aside>
        )}
      </div>

      {!wide && (
        <dialog
          ref={dialogRef}
          aria-label="Selected detail"
          onClose={close}
          className="m-0 mt-auto max-h-[88dvh] w-full max-w-none overflow-y-auto rounded-t-3xl bg-oat p-6 text-ink shadow-[0_-20px_50px_-20px_rgb(0_0_0/0.5)] backdrop:bg-forest/60"
        >
          <div className="mb-4 flex justify-end">
            <button
              type="button"
              onClick={() => dialogRef.current?.close()}
              className="rounded-full border border-line-strong/60 px-4 py-1.5 text-sm font-semibold hover:bg-white/60"
            >
              Close
            </button>
          </div>
          {detail}
        </dialog>
      )}

      <div className="flex flex-wrap items-center justify-between gap-4 px-1">
        <ButtonLink to="/" variant="primary">
          Check another guide
        </ButtonLink>
        <a
          href={endpoints.report(results.run_id)}
          download={`roamly-report-${results.run_id}.md`}
          className="text-sm text-mist underline underline-offset-2 hover:text-oat focus-visible:outline-white"
        >
          Download Markdown report (for developers)
        </a>
      </div>
      {printing.request && (
        <PrintReport
          results={results}
          segments={segments}
          numbers={numbers}
          counts={counts}
          translation={
            printing.request.language === "original"
              ? null
              : { language: printing.request.language, translated: translations.translated }
          }
        />
      )}
    </div>
    </TranslationProvider>
  );
}

function TapIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className="size-4 shrink-0">
      <path d="M6.5 8V3.2a1.2 1.2 0 0 1 2.4 0V7.5l3 .6a1.5 1.5 0 0 1 1.2 1.7l-.5 3.2a1.5 1.5 0 0 1-1.5 1.3H8.4a1.5 1.5 0 0 1-1.2-.6L4.3 10a1.1 1.1 0 0 1 1.6-1.5z" />
    </svg>
  );
}

function EmptyDetail() {
  return (
    <div className="space-y-2 py-2">
      <h3 className="font-display text-xl font-medium">Details</h3>
      <p className="text-ink-muted">
        Select a highlighted part of your guide, or a detail in the list, to see the result,
        the explanation, and the evidence from the official website.
      </p>
    </div>
  );
}
