import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { useNavigate } from "react-router";

import { createRun } from "../api/runs";
import { MAX_GUIDE_CHARS } from "../api/types";
import { PhotoBackdrop, PhotoHero } from "../components/HeroPhoto";
import { Button, Notice } from "../components/ui";
import { createRunErrorMessage } from "../lib/messages";
import { countChars, validateRun, type FormErrors } from "../lib/validation";

const STEPS = [
  {
    title: "Find the details",
    text: "Roamly picks out checkable details such as opening hours, closures, and reservation rules.",
  },
  {
    title: "Match each place",
    text: "It looks up the places you mention, and asks you when a match isn't certain.",
  },
  {
    title: "Check official sources",
    text: "It compares each detail with what the place's official website says.",
  },
];

export function InputPage() {
  const navigate = useNavigate();
  const [destination, setDestination] = useState("");
  const [guide, setGuide] = useState("");
  const [errors, setErrors] = useState<FormErrors>({});
  const [submitted, setSubmitted] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  const inFlight = useRef(false);
  const controller = useRef<AbortController | null>(null);
  const destinationRef = useRef<HTMLInputElement>(null);
  const guideRef = useRef<HTMLTextAreaElement>(null);
  const ids = { destination: useId(), guide: useId() };

  useEffect(() => {
    document.title = "Roamly · Check your travel guide";
    // Opening /#check directly (or refreshing it) lands on the form, as the CTA does.
    if (window.location.hash === "#check") document.getElementById("check")?.scrollIntoView?.();
    return () => controller.current?.abort();
  }, []);

  const length = countChars(guide);
  const overLimit = length > MAX_GUIDE_CHARS;

  // After the first submit attempt, errors follow the fields as the person edits them.
  const update = (nextDestination: string, nextGuide: string) => {
    if (submitted) setErrors(validateRun(nextDestination, nextGuide));
  };

  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (inFlight.current) return;
    setSubmitted(true);
    setSubmitError(null);
    const found = validateRun(destination, guide);
    setErrors(found);
    if (found.destination) {
      destinationRef.current?.focus();
      return;
    }
    if (found.guide) {
      guideRef.current?.focus();
      return;
    }

    inFlight.current = true;
    setSubmitting(true);
    controller.current = new AbortController();
    try {
      const run = await createRun(
        { destination: destination.trim(), guide_text: guide },
        controller.current.signal,
      );
      navigate(`/runs/${run.run_id}`);
    } catch (error) {
      if (controller.current?.signal.aborted) return;
      setSubmitError(createRunErrorMessage(error));
      inFlight.current = false;
      setSubmitting(false);
    }
  };

  const describe = (...parts: (string | false)[]) => parts.filter(Boolean).join(" ") || undefined;

  return (
    <>
      <PhotoBackdrop />
      <PhotoHero>
        <div className="mx-auto max-w-3xl px-5 py-28 text-center text-white">
          <p className="text-xs font-semibold tracking-[0.35em] text-white uppercase [text-shadow:0_1px_10px_rgb(0_0_0/0.55)] sm:text-sm">
            Travel reality check
          </p>
          <h1 className="mt-5 font-display text-[2.6rem] leading-[1.05] font-medium tracking-tight text-balance [text-shadow:0_2px_24px_rgb(0_0_0/0.35)] sm:text-6xl lg:text-7xl">
            Travel plans, checked against official sources.
          </h1>
          <p className="mx-auto mt-6 max-w-xl text-lg text-white [text-shadow:0_1px_3px_rgb(0_0_0/0.35),0_1px_14px_rgb(0_0_0/0.5)] sm:text-xl">
            Paste your travel guide and let Roamly check important details against official
            websites.
          </p>
          <a
            href="#check"
            className="mt-10 inline-flex min-h-12 items-center gap-2 rounded-full bg-white/95 px-7 py-3 font-semibold text-accent-strong shadow-[0_10px_30px_-10px_rgb(0_0_0/0.5)] transition-colors hover:bg-white focus-visible:outline-white"
          >
            Check My Travel Guide
            <svg aria-hidden="true" viewBox="0 0 16 16" className="size-4" fill="none">
              <path d="M8 3v10M3.5 8.5 8 13l4.5-4.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </a>
        </div>
      </PhotoHero>

      <section
        id="check"
        aria-label="Check your travel guide"
        className="scroll-mt-4 bg-forest-tint px-4 py-16 sm:px-6 sm:py-24"
      >
        <div className="mx-auto grid max-w-6xl items-start gap-12 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-16">
          <div className="order-2 lg:order-1 lg:pt-4">
            <h2 id="how-heading" className="font-display text-3xl font-medium tracking-tight text-oat">
              How it works
            </h2>
            <p className="mt-3 text-oat/90">
              Roamly reads your guide the way a careful friend would, then checks it at the
              source.
            </p>
            <ol aria-labelledby="how-heading" className="mt-8 space-y-7">
              {STEPS.map((step, n) => (
                <li key={step.title} className="flex gap-5">
                  <span
                    aria-hidden="true"
                    className="font-display text-2xl leading-none text-fern tabular-nums"
                  >
                    0{n + 1}
                  </span>
                  <div>
                    <p className="font-semibold text-oat">{step.title}</p>
                    <p className="mt-1 text-oat/90">{step.text}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>

          {/* Frosted glass over the photo (see .glass-card in index.css). */}
          <div className="glass-card order-1 rounded-3xl p-6 shadow-[0_30px_60px_-28px_rgb(0_0_0/0.55)] sm:p-9 lg:order-2">
        <form noValidate onSubmit={onSubmit} aria-labelledby="form-heading" className="space-y-5">
          <h2 id="form-heading" className="font-display text-3xl font-medium tracking-tight">
            Check a guide
          </h2>

          <div>
            <label htmlFor={ids.destination} className="block font-semibold">
              Destination
            </label>
            <p id={`${ids.destination}-hint`} className="mt-1 text-sm text-ink-muted">
              The city and country your guide is about, for example Porto, Portugal.
            </p>
            <input
              ref={destinationRef}
              id={ids.destination}
              name="destination"
              type="text"
              autoComplete="off"
              spellCheck={false}
              required
              aria-required="true"
              aria-invalid={errors.destination ? true : undefined}
              aria-describedby={describe(
                `${ids.destination}-hint`,
                !!errors.destination && `${ids.destination}-error`,
              )}
              value={destination}
              onChange={(event) => {
                setDestination(event.target.value);
                update(event.target.value, guide);
              }}
              placeholder="Porto, Portugal"
              className="mt-2 bg-oat-field/90 block w-full rounded-xl border border-[#8e887a] focus:border-accent px-4 py-2.5 text-base placeholder:text-ink-muted/70 aria-invalid:border-danger"
            />
            {errors.destination && (
              <p id={`${ids.destination}-error`} className="mt-2 text-sm font-medium text-danger">
                {errors.destination}
              </p>
            )}
          </div>

          <div>
            <label htmlFor={ids.guide} className="block font-semibold">
              Travel guide
            </label>
            <p id={`${ids.guide}-hint`} className="mt-1 text-sm text-ink-muted">
              Paste an itinerary, a blog excerpt, or a list of recommendations.
            </p>
            <textarea
              ref={guideRef}
              id={ids.guide}
              name="guide"
              rows={11}
              required
              aria-required="true"
              aria-invalid={errors.guide ? true : undefined}
              aria-describedby={describe(
                `${ids.guide}-hint`,
                `${ids.guide}-count`,
                !!errors.guide && `${ids.guide}-error`,
              )}
              value={guide}
              onChange={(event) => {
                setGuide(event.target.value);
                update(destination, event.target.value);
              }}
              placeholder={
                "Paste your itinerary, blog excerpt, or travel recommendations here.\n\n" +
                "For example: “Start the day at the old market — it opens at 8am and is " +
                "closed on Sundays. Book the tower visit online in advance.”"
              }
              className="mt-2 bg-oat-field/90 leading-relaxed block min-h-60 w-full resize-y rounded-xl border border-[#8e887a] focus:border-accent px-4 py-3 text-base placeholder:text-ink-muted/70 aria-invalid:border-danger"
            />
            <div className="mt-2 flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
              {errors.guide ? (
                <p id={`${ids.guide}-error`} className="text-sm font-medium text-danger">
                  {errors.guide}
                </p>
              ) : (
                <span />
              )}
              <p
                id={`${ids.guide}-count`}
                className={`ml-auto text-sm tabular-nums ${overLimit ? "font-semibold text-danger" : "text-ink-muted"}`}
              >
                {length.toLocaleString("en")} / {MAX_GUIDE_CHARS.toLocaleString("en")} characters
              </p>
            </div>
          </div>

          {submitError && (
            <Notice tone="danger" role="alert" title="We couldn't start the check">
              {submitError}
            </Notice>
          )}

          <div className="space-y-3">
            <Button type="submit" busy={submitting} className="w-full sm:w-auto">
              {submitting ? "Starting your check…" : "Analyse My Guide"}
            </Button>
            <p className="text-sm text-ink-muted">
              Your guide is sent to the Roamly server, which uses an AI model to find claims and
              then visits official websites to check them.
            </p>
          </div>
        </form>
          </div>
        </div>
      </section>
    </>
  );
}
