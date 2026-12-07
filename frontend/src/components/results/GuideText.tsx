// The person's guide exactly as they wrote it, with checked details highlighted.
//
// The text comes from `segments`, rendered in order: their texts together are the
// whole guide, so nothing is sliced with offsets (the server counts code points, not
// UTF-16 units) and every character and whitespace is kept (`white-space: pre-wrap`).
// Highlights are inline <mark> elements with a button role, so long excerpts wrap
// like the rest of the text; they work with the keyboard (Enter or Space).

import type { KeyboardEvent } from "react";

import type { SegmentView } from "../../api/types";
import { mostSerious, OUTCOME_LABEL, type Outcome } from "../../lib/results";
import { HIGHLIGHT } from "./Outcome";

interface GuideTextProps {
  segments: SegmentView[];
  /** The number shown for each claim (1-based, in claim order). */
  numbers: Map<string, number>;
  outcomes: Map<string, Outcome>;
  selectedId: string | null;
  /** `claimIds` are all claims sharing the activated text, the first one is shown. */
  onSelect: (claimIds: string[], trigger: HTMLElement) => void;
}

export function GuideText({ segments, numbers, outcomes, selectedId, onSelect }: GuideTextProps) {
  // Each claim's number is shown once, after the last piece of its text.
  const lastPiece = new Map<string, number>();
  segments.forEach((segment, n) => segment.claim_ids.forEach((id) => lastPiece.set(id, n)));

  return (
    <div className="font-display text-lg leading-[1.85] break-words whitespace-pre-wrap text-ink">
      {segments.map((segment, n) => {
        const ids = segment.claim_ids;
        if (ids.length === 0) return <span key={n}>{segment.text}</span>;

        const outcome = mostSerious(ids.map((id) => outcomes.get(id) ?? "couldnt_confirm"));
        const ending = ids.filter((id) => lastPiece.get(id) === n).map((id) => numbers.get(id));
        const selected = selectedId !== null && ids.includes(selectedId);
        const name = ids
          .map((id) => `Detail ${numbers.get(id)}, ${OUTCOME_LABEL[outcomes.get(id) ?? "couldnt_confirm"]}`)
          .join("; ");
        const activate = (element: HTMLElement) => onSelect(ids, element);
        const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            activate(event.currentTarget);
          }
        };

        return (
          <mark
            key={n}
            role="button"
            tabIndex={0}
            aria-label={`${name}: ${segment.text.trim()}`}
            aria-pressed={selected}
            data-numbers={ending.length > 0 ? ending.join(",") : undefined}
            onClick={(event) => activate(event.currentTarget)}
            onKeyDown={onKeyDown}
            className={`cursor-pointer rounded-[3px] px-0.5 text-ink underline underline-offset-[5px] transition-shadow [-webkit-box-decoration-break:clone] [box-decoration-break:clone] decoration-[1.5px] hover:decoration-[2.5px] hover:shadow-[0_0_0_2px_rgb(0_0_0/0.12)] focus-visible:outline-offset-2 ${HIGHLIGHT[outcome]} ${
              selected ? "shadow-[0_0_0_2px_var(--color-ink)] decoration-[2.5px]" : ""
            } ${
              ending.length > 0
                ? "after:ml-1 after:inline-block after:leading-normal after:rounded-full after:bg-ink/75 after:px-1.5 after:align-[0.35em] after:font-sans after:text-[0.65rem] after:font-semibold after:text-oat after:no-underline after:content-[attr(data-numbers)]"
                : ""
            }`}
          >
            {segment.text}
          </mark>
        );
      })}
    </div>
  );
}
