import { useEffect, useRef, useState } from "react";
import { useParams } from "react-router";

import { ApiError, isAbort } from "../api/client";
import { startVerification } from "../api/runs";
import type { RunStatusResponse } from "../api/types";
import { PlaceReview } from "../components/PlaceReview";
import { Results } from "../components/results/ResultsView";
import { StepList } from "../components/StepList";
import { Button, ButtonLink, Card, Notice, Spinner } from "../components/ui";
import { useRunStatus, type RunStatusState } from "../hooks/useRunStatus";
import { verifyErrorMessage } from "../lib/messages";
import { isActive, placeName, stepGroups, stepLabel, STEP_COUNT } from "../lib/steps";

export function ProgressPage() {
  const { runId = "" } = useParams();
  // A new run id mounts a fresh tracker, so no state or request carries over.
  return <RunProgress key={runId} runId={runId} />;
}

function RunProgress({ runId }: { runId: string }) {
  const status = useRunStatus(runId);
  const { load } = status;

  useEffect(() => {
    document.title =
      load.kind === "ready"
        ? `Roamly · ${placeName(load.run.destination)} guide`
        : load.kind === "not_found"
          ? "Roamly · Run not found"
          : "Roamly";
  }, [load]);

  switch (load.kind) {
    case "loading":
      return (
        <Card className="mx-auto max-w-3xl">
          <p role="status" className="flex items-center gap-3 text-ink-muted">
            <Spinner className="size-5 text-accent" />
            Loading your run…
          </p>
        </Card>
      );
    case "not_found":
      return (
        <Card className="mx-auto max-w-3xl">
          <h1 className="font-display text-3xl font-medium tracking-tight">Run not found</h1>
          <p className="mt-3 text-ink-muted">
            We couldn't find this run. The link may be incomplete, or the run was created by
            a different Roamly server.
          </p>
          <ButtonLink to="/" variant="primary" className="mt-6">
            Check a new guide
          </ButtonLink>
        </Card>
      );
    case "error":
      return (
        <Card className="mx-auto max-w-3xl">
          <h1 className="font-display text-3xl font-medium tracking-tight">
            We couldn't load this run
          </h1>
          <Notice tone="danger" role="alert" className="mt-4">
            {load.message}
          </Notice>
          <div className="mt-6 flex flex-wrap gap-3">
            <Button onClick={status.reload}>Try again</Button>
            <ButtonLink to="/">Check a new guide</ButtonLink>
          </div>
        </Card>
      );
    case "ready":
      return <RunView run={load.run} stale={load.stale} status={status} />;
  }
}

// --- Run view ---------------------------------------------------------------------

function RunView({
  run,
  stale,
  status,
}: {
  run: RunStatusResponse;
  stale: boolean;
  status: RunStatusState;
}) {
  const city = placeName(run.destination);
  const copy = statusCopy(run, city);
  const completed = run.status === "completed";

  return (
    <div className={`mx-auto space-y-6 ${completed ? "max-w-6xl" : "max-w-3xl"}`}>
      <header className="text-center">
        <p className="text-xs font-semibold tracking-[0.3em] text-fern uppercase">
          {run.destination}
        </p>
        <h1 className="mx-auto mt-2 max-w-2xl font-display text-3xl leading-tight font-medium tracking-tight text-balance text-oat sm:text-4xl">
          {copy.heading}
        </h1>
        <p className="mx-auto mt-3 max-w-xl text-mist sm:text-lg">{copy.lead}</p>
        {/* One polite announcement per change of status or step. */}
        <p role="status" className="sr-only">
          {liveText(run)}
        </p>
      </header>

      {stale && (
        <Notice tone="info" role="status" title="Reconnecting…">
          We're having trouble getting the latest progress, so what you see may be out of
          date. Roamly keeps trying automatically.
        </Notice>
      )}

      <StatusPanel run={run} status={status} />

      {/* Once the run is complete, the results replace the progress steps. */}
      {!completed && (
        <Card>
          <StepList groups={stepGroups(run)} />
        </Card>
      )}

      <dl className="flex flex-wrap justify-center gap-x-8 gap-y-2 px-1 text-center text-sm text-mist">
        <div className="flex gap-2">
          <dt>Run</dt>
          <dd className="font-mono text-oat">{run.run_id}</dd>
        </div>
        <div className="flex gap-2">
          <dt>Started</dt>
          <dd className="text-oat">
            <time dateTime={run.created_at}>{formatTime(run.created_at)}</time>
          </dd>
        </div>
        <div className="basis-full">
          {isActive(run.status)
            ? "This page updates automatically. You can refresh or come back to this link later."
            : "You can come back to this link later."}
        </div>
      </dl>
    </div>
  );
}

function StatusPanel({ run, status }: { run: RunStatusResponse; status: RunStatusState }) {
  switch (run.status) {
    case "preparing":
      return null;
    case "verifying":
      return null;
    case "needs_confirmation":
      return (
        <>
          <Notice tone="attention" title="Some places need your confirmation before we continue.">
            Your run is saved, so you can also come back to this link later.
          </Notice>
          <PlaceReview runId={run.run_id} onChanged={status.reload} />
        </>
      );
    case "ready_to_verify":
      return <VerifyPanel runId={run.run_id} status={status} />;
    case "completed":
      return <Results runId={run.run_id} onNotCompleted={status.reload} />;
    case "failed":
    case "interrupted":
      return <ProblemPanel run={run} status={status} />;
  }
}

function ProblemPanel({ run, status }: { run: RunStatusResponse; status: RunStatusState }) {
  const interrupted = run.status === "interrupted";
  const preparing = run.phase === "prepare";
  const where = run.step === null ? null : stepLabel(run.step).toLowerCase();

  // Retry restarts the phase that stopped, on the same run: a failed verification is
  // verified again without repeating the preparation.
  const label = status.retrying
    ? "Restarting…"
    : preparing
      ? interrupted
        ? "Resume preparation"
        : "Try again"
      : "Retry Verification";

  return (
    <Notice
      tone={interrupted ? "attention" : "danger"}
      title={interrupted ? "This run was interrupted." : "Something went wrong."}
    >
      <p>
        {interrupted
          ? "The Roamly server stopped while it was working on your guide, for example because it was restarted."
          : `${where ? `Roamly stopped while ${where}.` : "Roamly couldn't finish this run."} This can happen when the AI service or a website doesn't respond.`}{" "}
        Your guide and the steps already finished are saved.
      </p>
      <div className="mt-4 space-y-3">
        <Button onClick={status.retry} busy={status.retrying}>
          {label}
        </Button>
        {status.retryError && (
          <p role="alert" className="text-sm font-medium text-danger">
            {status.retryError}
          </p>
        )}
      </div>
    </Notice>
  );
}

function VerifyPanel({ runId, status }: { runId: string; status: RunStatusState }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inFlight = useRef(false);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  const start = async () => {
    if (inFlight.current) return; // one request, however often the button is pressed
    inFlight.current = true;
    setBusy(true);
    setError(null);
    controller.current = new AbortController();
    try {
      status.follow(await startVerification(runId, controller.current.signal));
    } catch (failure) {
      if (isAbort(failure)) return;
      if (failure instanceof ApiError && failure.code === "not_ready") {
        status.reload(); // already started or changed elsewhere: show the run as it is
        return;
      }
      setError(verifyErrorMessage(failure));
      inFlight.current = false;
      setBusy(false);
    }
  };

  return (
    <Notice tone="success" title="Your places are confirmed. Verification is the next step.">
      <p>
        Roamly will visit the official websites of your places and compare them with your
        guide. This can take a few minutes, and you can leave this page and come back.
      </p>
      <div className="mt-4 space-y-3">
        <Button onClick={() => void start()} busy={busy}>
          {busy ? "Starting…" : "Start Verification"}
        </Button>
        {error && (
          <p role="alert" className="text-sm font-medium text-danger">
            {error}
          </p>
        )}
      </div>
    </Notice>
  );
}

// --- Text ---------------------------------------------------------------------------

function statusCopy(run: RunStatusResponse, city: string): { heading: string; lead: string } {
  switch (run.status) {
    case "preparing":
      return {
        heading: `Preparing your ${city} guide`,
        lead: "Roamly is finding the details to check and matching the places you mention.",
      };
    case "needs_confirmation":
      return {
        heading: `Your ${city} guide needs a quick review`,
        lead: "Roamly found your claims, but couldn't match every place with certainty.",
      };
    case "ready_to_verify":
      return {
        heading: `Your ${city} guide is ready to verify`,
        lead: "Every place has a match or was skipped.",
      };
    case "verifying":
      return {
        heading: `Checking your ${city} guide`,
        lead: "Roamly is comparing your guide with official websites.",
      };
    case "completed":
      return {
        heading: `Your ${city} guide has been checked`,
        lead: "Here is what the official websites say.",
      };
    case "failed":
      return {
        heading:
          run.phase === "prepare"
            ? `We couldn't finish preparing your ${city} guide`
            : `We couldn't finish checking your ${city} guide`,
        lead: "The run stopped before it was finished.",
      };
    case "interrupted":
      return {
        heading:
          run.phase === "prepare"
            ? `Preparing your ${city} guide was interrupted`
            : `Checking your ${city} guide was interrupted`,
        lead: "The run stopped before it was finished.",
      };
  }
}

function liveText(run: RunStatusResponse): string {
  if (isActive(run.status)) {
    return run.step === null
      ? "Starting."
      : `Step ${run.step} of ${STEP_COUNT}: ${stepLabel(run.step)}.`;
  }
  return {
    needs_confirmation: "Some places need your confirmation.",
    ready_to_verify: "Your places are ready to verify.",
    completed: "Your guide has been checked.",
    failed: "The run failed.",
    interrupted: "The run was interrupted.",
    preparing: "",
    verifying: "",
  }[run.status];
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}
