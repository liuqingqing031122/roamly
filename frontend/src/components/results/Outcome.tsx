// Outcome badges and highlight styles. Every outcome has its own icon and underline
// style as well as a soft colour, so colour is never the only signal.

import { OUTCOME_LABEL, type Outcome } from "../../lib/results";

/** Classes for guide text covered by a claim with this outcome. */
export const HIGHLIGHT: Record<Outcome, string> = {
  supported: "bg-accent-soft decoration-accent decoration-solid",
  needs_correction: "bg-danger-soft decoration-danger decoration-wavy",
  couldnt_confirm: "bg-attention-soft decoration-attention decoration-dashed",
  not_checked: "bg-attention-soft decoration-attention decoration-dotted",
  unavailable: "bg-attention-soft decoration-attention decoration-dotted",
};

const BADGE: Record<Outcome, string> = {
  supported: "bg-accent-soft text-accent-strong",
  needs_correction: "bg-danger-soft text-danger",
  couldnt_confirm: "bg-attention-soft text-attention",
  not_checked: "bg-attention-soft text-attention",
  unavailable: "bg-attention-soft text-attention",
};

export function OutcomeBadge({ outcome, className = "" }: { outcome: Outcome; className?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold whitespace-nowrap ${BADGE[outcome]} ${className}`}
    >
      <OutcomeIcon outcome={outcome} />
      {OUTCOME_LABEL[outcome]}
    </span>
  );
}

export function OutcomeIcon({ outcome, className = "size-3.5" }: { outcome: Outcome; className?: string }) {
  const common = {
    "aria-hidden": true,
    viewBox: "0 0 16 16",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 2,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    className: `shrink-0 ${className}`,
  };
  switch (outcome) {
    case "supported":
      return (
        <svg {...common}>
          <path d="M3.5 8.5l3 3 6-7" />
        </svg>
      );
    case "needs_correction":
      return (
        <svg {...common}>
          <path d="M8 3.5v5.5" />
          <path d="M8 12.2v.3" />
        </svg>
      );
    case "couldnt_confirm":
      return (
        <svg {...common}>
          <path d="M5.8 5.8a2.3 2.3 0 1 1 3.2 2.1c-.6.3-1 .8-1 1.5v.4" />
          <path d="M8 12.4v.2" />
        </svg>
      );
    case "not_checked":
      return (
        <svg {...common}>
          <path d="M4 8h8" />
        </svg>
      );
    case "unavailable":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="5" />
          <path d="M4.6 11.4l6.8-6.8" />
        </svg>
      );
  }
}
