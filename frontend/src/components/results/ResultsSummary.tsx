import type { ReactNode } from "react";

import type { ResultsResponse } from "../../api/types";
import { summaryMessage, type Counts } from "../../lib/results";
import { Card } from "../ui";
import { OutcomeIcon } from "./Outcome";

/** The findings at a glance: one sentence and three compact counts. */
export function ResultsSummary({
  counts,
  results,
  actions,
}: {
  counts: Counts;
  results: ResultsResponse;
  /** Controls shown at the top of the card (the language picker). */
  actions?: ReactNode;
}) {
  const message = summaryMessage(counts);
  const breakdown = [
    counts.couldntConfirm && `${counts.couldntConfirm} couldn't confirm`,
    counts.notChecked && `${counts.notChecked} not checked`,
    counts.unavailable && `${counts.unavailable} unavailable`,
  ].filter(Boolean);

  return (
    <Card className="space-y-4 p-5! sm:p-7!">
      <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
        <div className="min-w-0 flex-1 basis-80">
          <h2 className="font-display text-2xl font-medium tracking-tight">{message.heading}</h2>
          <p className="mt-1 text-ink-muted">{message.text}</p>
        </div>
        {actions}
      </div>

      <dl className="grid grid-cols-3 gap-2 sm:gap-3">
        <Tile
          label="Needs Correction"
          value={counts.needsCorrection}
          icon={<OutcomeIcon outcome="needs_correction" className="size-3.5" />}
          tone="bg-danger-soft text-danger"
        />
        <Tile
          label="Not Confirmed"
          value={counts.unconfirmed}
          icon={<OutcomeIcon outcome="couldnt_confirm" className="size-3.5" />}
          tone="bg-attention-soft text-attention"
          note={breakdown.length > 1 ? breakdown.join(" · ") : undefined}
        />
        <Tile
          label="Supported"
          value={counts.supported}
          icon={<OutcomeIcon outcome="supported" className="size-3.5" />}
          tone="bg-accent-soft text-accent-strong"
        />
      </dl>

      {results.retrieved_from && (
        <p className="text-xs text-ink-muted">
          Websites visited {retrievedText(results.retrieved_from, results.retrieved_to)}. Information
          can change.
        </p>
      )}
    </Card>
  );
}

function Tile({
  label,
  value,
  icon,
  tone,
  note,
}: {
  label: string;
  value: number;
  icon: ReactNode;
  tone: string;
  note?: string;
}) {
  return (
    <div className="rounded-2xl border border-line bg-oat-field px-3 py-2.5 sm:px-4">
      <dt className="flex flex-col items-start gap-1 text-xs leading-tight font-semibold sm:flex-row sm:items-center sm:gap-1.5 sm:text-sm">
        <span className={`flex size-5 shrink-0 items-center justify-center rounded-full ${tone}`}>{icon}</span>
        {label}
      </dt>
      <dd className="mt-0.5 font-display text-2xl font-medium tabular-nums">{value}</dd>
      {note && <dd className="text-xs leading-snug text-ink-muted">{note}</dd>}
    </div>
  );
}

function retrievedText(from: string, to: string | null): string {
  const a = formatDate(from);
  const b = to ? formatDate(to) : a;
  return a === b ? `on ${a}` : `between ${a} and ${b}`;
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}
