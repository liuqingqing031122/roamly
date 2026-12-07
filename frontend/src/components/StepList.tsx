import type { StepGroup, StepState } from "../lib/steps";
import { STATE_TEXT } from "../lib/steps";
import { Spinner } from "./ui";

/** The run's steps, each with an icon and a written state (not colour alone). */
export function StepList({ groups }: { groups: StepGroup[] }) {
  return (
    <div className="grid gap-8 md:grid-cols-2 md:gap-10">
      {groups.map((group) => (
        <section key={group.title} aria-labelledby={`steps-${group.title}`}>
          <h2
            id={`steps-${group.title}`}
            className="font-sans text-xs font-semibold tracking-[0.18em] text-ink-muted uppercase"
          >
            {group.title}
          </h2>
          <ol className="relative mt-4 space-y-4">
            {/* A thin line connecting the steps. */}
            <span
              aria-hidden="true"
              className="absolute top-4 bottom-4 left-[0.95rem] border-l border-line"
            />
            {group.steps.map((step) => (
              <li
                key={step.number}
                aria-current={step.state === "current" || step.state === "waiting" ? "step" : undefined}
                className="relative flex items-start gap-3"
              >
                <StepIcon state={step.state} />
                <div className="min-w-0">
                  <p className={step.state === "pending" ? "text-ink-muted" : "font-semibold text-ink"}>
                    {step.label}
                  </p>
                  <p className={`text-sm ${STATE_COLOURS[step.state]}`}>{STATE_TEXT[step.state]}</p>
                </div>
              </li>
            ))}
          </ol>
        </section>
      ))}
    </div>
  );
}

const STATE_COLOURS: Record<StepState, string> = {
  done: "text-accent-strong",
  current: "text-accent-strong",
  waiting: "text-attention",
  stopped: "text-danger",
  pending: "text-ink-muted",
};

function StepIcon({ state }: { state: StepState }) {
  const base = "relative mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-full";
  switch (state) {
    case "done":
      return (
        <span className={`${base} bg-accent text-white`} aria-hidden="true">
          <svg viewBox="0 0 16 16" className="size-4" fill="none">
            <path d="M3.5 8.5l3 3 6-7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
      );
    case "current":
      return (
        <span className={`${base} border border-accent bg-oat-field text-accent`} aria-hidden="true">
          <Spinner className="size-4" />
        </span>
      );
    case "waiting":
      // A pause mark: the run waits for the person.
      return (
        <span className={`${base} border border-attention/50 bg-attention-soft text-attention`} aria-hidden="true">
          <svg viewBox="0 0 16 16" className="size-3.5" fill="currentColor">
            <rect x="4" y="3.5" width="2.5" height="9" rx="1" />
            <rect x="9.5" y="3.5" width="2.5" height="9" rx="1" />
          </svg>
        </span>
      );
    case "stopped":
      return (
        <span className={`${base} border border-danger/60 bg-danger-soft text-danger`} aria-hidden="true">
          <svg viewBox="0 0 16 16" className="size-4" fill="none">
            <path d="M5 5l6 6M11 5l-6 6" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
        </span>
      );
    case "pending":
      return (
        <span className={`${base} border border-line-strong/60 bg-oat-field`} aria-hidden="true">
          <span className="size-1.5 rounded-full bg-ink-muted/50" />
        </span>
      );
  }
}
