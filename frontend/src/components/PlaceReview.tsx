// Place confirmation (run status "needs_confirmation"): for every place Roamly could
// not match with certainty, the person chooses a candidate, searches another name, or
// skips the place. All decisions are sent together. Only references (place index,
// provider id, and the search the candidate came from) are sent, never candidate data.

import { useCallback, useEffect, useId, useRef, useState, type FormEvent } from "react";

import { ApiError, isAbort } from "../api/client";
import { confirmPlaces, getPlaces, safeHref, searchPlace } from "../api/runs";
import {
  MAX_SEARCH_NAME_CHARS,
  type CandidateView,
  type Decision,
  type MatchHint,
  type PlaceView,
  type PlacesResponse,
  type SearchView,
} from "../api/types";
import { confirmErrorMessage, placesErrorMessage, searchErrorMessage } from "../lib/messages";
import { Button, Card, Notice, Spinner } from "./ui";

/** A person's choice for one place, before it is sent. */
export type Choice =
  | { kind: "choose"; providerId: string; searchName: string | null }
  | { kind: "skip" };

interface SearchState {
  query: string;
  busy: boolean;
  error: string | null;
  /** A polite announcement after a search ("3 places found…"). */
  status: string | null;
}

const EMPTY_SEARCH: SearchState = { query: "", busy: false, error: null, status: null };

type Load =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; data: PlacesResponse };

interface PlaceReviewProps {
  runId: string;
  /** The run changed on the server (confirmed, or no longer waiting): reload its status. */
  onChanged: () => void;
}

export function PlaceReview({ runId, onChanged }: PlaceReviewProps) {
  const [load, setLoad] = useState<Load>({ kind: "loading" });
  const [attempt, setAttempt] = useState(0);
  const [choices, setChoices] = useState<Record<number, Choice>>({});
  const [searches, setSearches] = useState<Record<number, SearchView[]>>({});
  const [searchStates, setSearchStates] = useState<Record<number, SearchState>>({});
  const [usage, setUsage] = useState({ used: 0, limit: 0 });
  const [confirming, setConfirming] = useState(false);
  const [confirmError, setConfirmError] = useState<{ message: string; reload: boolean } | null>(null);

  const confirmInFlight = useRef(false);
  const confirmController = useRef<AbortController | null>(null);
  // The latest search request per place; older answers are ignored.
  const searchControllers = useRef(new Map<number, AbortController>());

  // --- Loading --------------------------------------------------------------------

  useEffect(() => {
    const controller = new AbortController();
    getPlaces(runId, controller.signal).then(
      (data) => {
        if (!data.editable) {
          onChanged(); // already confirmed elsewhere: the run status will say what is next
          return;
        }
        setLoad({ kind: "ready", data });
        setUsage({ used: data.searches_used, limit: data.search_limit });
        setSearches(Object.fromEntries(data.places.map((p) => [p.index, latestByName(p.searches)])));
        // Choices that no longer match the reloaded results are dropped.
        setChoices((current) => keepValidChoices(current, data.places));
      },
      (error: unknown) => {
        if (isAbort(error)) return;
        if (error instanceof ApiError && error.status === 409) {
          onChanged();
          return;
        }
        setLoad({ kind: "error", message: placesErrorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [runId, attempt, onChanged]);

  useEffect(() => {
    const controllers = searchControllers.current;
    return () => {
      confirmController.current?.abort();
      controllers.forEach((controller) => controller.abort());
    };
  }, []);

  const reloadPlaces = useCallback(() => {
    setLoad({ kind: "loading" });
    setConfirmError(null);
    setAttempt((n) => n + 1);
  }, []);

  // --- Searching ------------------------------------------------------------------

  const updateSearch = (index: number, change: Partial<SearchState>) =>
    setSearchStates((current) => ({
      ...current,
      [index]: { ...(current[index] ?? EMPTY_SEARCH), ...change },
    }));

  const search = async (index: number, query: string) => {
    const name = query.trim();
    if (!name) {
      updateSearch(index, { error: "Enter a name to search for.", status: null });
      return;
    }
    if (name.length > MAX_SEARCH_NAME_CHARS || /[\r\n]/.test(name)) {
      updateSearch(index, { error: searchErrorMessage(new ApiError("http", 422, "invalid_request")), status: null });
      return;
    }
    searchControllers.current.get(index)?.abort();
    const controller = new AbortController();
    searchControllers.current.set(index, controller);
    updateSearch(index, { busy: true, error: null, status: null });
    try {
      const result = await searchPlace(runId, index, name, controller.signal);
      if (searchControllers.current.get(index) !== controller) return; // a newer search won
      const view: SearchView = { name: result.name, hint: result.hint, candidates: result.candidates };
      setSearches((current) => ({
        ...current,
        [index]: [...(current[index] ?? []).filter((s) => s.name !== view.name), view],
      }));
      setChoices((current) => {
        const choice = current[index];
        // A choice from an earlier search with the same name must still be in the results.
        if (
          choice?.kind === "choose" &&
          choice.searchName === view.name &&
          !view.candidates.some((c) => c.provider_id === choice.providerId)
        ) {
          const next = { ...current };
          delete next[index];
          return next;
        }
        return current;
      });
      setUsage({ used: result.searches_used, limit: result.search_limit });
      const found =
        result.candidates.length === 1
          ? `1 place found for “${result.name}”.`
          : `${result.candidates.length} places found for “${result.name}”.`;
      updateSearch(index, {
        busy: false,
        status: result.repeated ? `${found} You searched this name before.` : found,
      });
    } catch (error) {
      if (isAbort(error) || searchControllers.current.get(index) !== controller) return;
      if (error instanceof ApiError) {
        if (error.code === "search_limit") setUsage((u) => ({ ...u, used: u.limit }));
        // The server counts a search even when the lookup itself fails.
        if (error.code === "search_failed" || error.code === "not_configured") {
          setUsage((u) => ({ ...u, used: Math.min(u.used + 1, u.limit) }));
        }
        if (error.status === 409 && error.code === "not_confirming") {
          onChanged();
          return;
        }
      }
      updateSearch(index, { busy: false, error: searchErrorMessage(error) });
    } finally {
      if (searchControllers.current.get(index) === controller) searchControllers.current.delete(index);
    }
  };

  // --- Confirming -----------------------------------------------------------------

  if (load.kind === "loading") {
    return (
      <Card>
        <p role="status" className="flex items-center gap-3 text-ink-muted">
          <Spinner className="size-5 text-accent" />
          Loading the places to review…
        </p>
      </Card>
    );
  }
  if (load.kind === "error") {
    return (
      <Card>
        <Notice tone="danger" role="alert" title="We couldn't load the places">
          {load.message}
        </Notice>
        <Button className="mt-4" onClick={reloadPlaces}>
          Try again
        </Button>
      </Card>
    );
  }

  const places = load.data.places;
  const pending = places.filter((p) => p.needs_confirmation);
  const automatic = places.filter((p) => !p.needs_confirmation);
  const decided = pending.filter((p) => choices[p.index] !== undefined).length;
  const complete = decided === pending.length;
  const searchesLeft = Math.max(usage.limit - usage.used, 0);

  const confirm = async () => {
    if (confirmInFlight.current || !complete) return;
    const decisions: Decision[] = pending.map((place) => toDecision(place.index, choices[place.index]!));
    confirmInFlight.current = true;
    setConfirming(true);
    setConfirmError(null);
    const controller = new AbortController();
    confirmController.current = controller;
    try {
      await confirmPlaces(runId, decisions, controller.signal);
      onChanged(); // the run is now ready to verify
    } catch (error) {
      if (isAbort(error)) return;
      if (error instanceof ApiError && error.status === 409 && error.code !== "run_busy") {
        onChanged(); // already confirmed, or no longer waiting: show the run as it is
        return;
      }
      const reload = error instanceof ApiError && error.status === 422;
      setConfirmError({ message: confirmErrorMessage(error), reload });
      confirmInFlight.current = false;
      setConfirming(false);
    }
  };

  return (
    <section aria-labelledby="review-heading" className="space-y-4">
      <Card className="space-y-2">
        <h2 id="review-heading" className="font-display text-2xl font-medium tracking-tight">
          Review places
        </h2>
        <p className="text-ink-muted">
          For each place, choose the match your guide means, search another name, or skip it.
          Skipped places aren't checked.
        </p>
        <p className="text-sm text-ink-muted" aria-live="polite">
          Searches used: <span className="font-semibold text-ink tabular-nums">{usage.used}</span> of{" "}
          <span className="tabular-nums">{usage.limit}</span> for this run
        </p>
      </Card>

      <ol className="space-y-4" aria-label="Places to review">
        {pending.map((place) => (
          <li key={place.index}>
            <PlaceCard
              place={place}
              destination={load.data.destination}
              searches={searches[place.index] ?? []}
              choice={choices[place.index]}
              onChoose={(choice) => setChoices((current) => ({ ...current, [place.index]: choice }))}
              searchState={searchStates[place.index] ?? EMPTY_SEARCH}
              onQuery={(query) => updateSearch(place.index, { query })}
              onSearch={(query) => void search(place.index, query)}
              searchesLeft={searchesLeft}
              disabled={confirming}
            />
          </li>
        ))}
      </ol>

      {automatic.length > 0 && (
        <Card>
          <h3 className="font-semibold">Matched automatically</h3>
          <p className="mt-1 text-sm text-ink-muted">
            These places were matched with certainty and don't need a review.
          </p>
          <ul className="mt-3 flex flex-wrap gap-2">
            {automatic.map((place) => (
              <li
                key={place.index}
                className="flex items-center gap-1.5 rounded-full border border-line bg-oat-field px-3 py-1 text-sm"
              >
                <CheckIcon />
                {place.place_name}
              </li>
            ))}
          </ul>
        </Card>
      )}

      <Card className="space-y-4">
        <p id="decided-count" className="text-ink-muted">
          <span className="font-semibold text-ink tabular-nums">
            {decided} of {pending.length}
          </span>{" "}
          {pending.length === 1 ? "place" : "places"} decided.
          {!complete && " Choose a match or skip each place to continue."}
        </p>
        {confirmError && (
          <Notice tone="danger" role="alert" title="Your choices weren't saved">
            <p>{confirmError.message}</p>
            {confirmError.reload && (
              <Button variant="secondary" className="mt-3" onClick={reloadPlaces}>
                Reload places
              </Button>
            )}
          </Notice>
        )}
        <Button
          onClick={() => void confirm()}
          disabled={!complete}
          busy={confirming}
          aria-describedby="decided-count"
          className="w-full sm:w-auto"
        >
          {confirming ? "Saving your choices…" : "Confirm all places"}
        </Button>
      </Card>
    </section>
  );
}

// --- One place ----------------------------------------------------------------------

interface PlaceCardProps {
  place: PlaceView;
  destination: string;
  searches: SearchView[];
  choice: Choice | undefined;
  onChoose: (choice: Choice) => void;
  searchState: SearchState;
  onQuery: (query: string) => void;
  onSearch: (query: string) => void;
  searchesLeft: number;
  disabled: boolean;
}

function PlaceCard({
  place,
  destination,
  searches,
  choice,
  onChoose,
  searchState,
  onQuery,
  onSearch,
  searchesLeft,
  disabled,
}: PlaceCardProps) {
  const id = useId();
  const radioName = `place-${place.index}-${id}`;
  const searchId = `${id}-search`;
  // The newest search first: it is what the person just asked for.
  const newestFirst = [...searches].reverse();
  const outOfSearches = searchesLeft <= 0;

  const submitSearch = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!searchState.busy && !outOfSearches) onSearch(searchState.query);
  };

  return (
    <Card className="space-y-4 p-5! sm:p-6!">
      <fieldset disabled={disabled} className="min-w-0 space-y-4">
        <legend className="float-left w-full">
          <span className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <span className="font-display text-xl font-medium">{place.place_name}</span>
            <DecisionBadge choice={choice} />
          </span>
        </legend>
        <p className="clear-left text-sm text-ink-muted">{reasonText(place, destination)}</p>

        {newestFirst.map((result) => (
          <CandidateGroup
            key={`search-${result.name}`}
            title={`Results for “${result.name}”`}
            hint={result.hint}
            name={result.name}
            candidates={result.candidates}
            searchName={result.name}
            radioName={radioName}
            choice={choice}
            onChoose={onChoose}
          />
        ))}
        {place.candidates.length > 0 && (
          <CandidateGroup
            title={searches.length > 0 ? "Found when your guide was prepared" : "Possible matches"}
            hint={place.hint}
            name={place.place_name}
            candidates={place.candidates}
            searchName={null}
            radioName={radioName}
            choice={choice}
            onChoose={onChoose}
          />
        )}
        {place.candidates.length === 0 && searches.length === 0 && (
          <p className="rounded-xl border border-line bg-oat-field px-4 py-3 text-sm">
            {hintText("no_candidates", place.place_name)} Try another name below, or skip this place.
          </p>
        )}

        <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-line px-4 py-3 has-[:checked]:border-accent has-[:checked]:bg-oat-field">
          <input
            type="radio"
            name={radioName}
            checked={choice?.kind === "skip"}
            onChange={() => onChoose({ kind: "skip" })}
            className="mt-1 size-4 accent-accent"
          />
          <span>
            <span className="font-semibold">Skip this place</span>
            <span className="block text-sm text-ink-muted">
              Its claims won't be checked against an official website.
            </span>
          </span>
        </label>
      </fieldset>

      <form onSubmit={submitSearch} className="border-t border-line pt-4" noValidate>
        <label htmlFor={searchId} className="block text-sm font-semibold">
          Search another name
        </label>
        <p id={`${searchId}-hint`} className="text-sm text-ink-muted">
          For example the official or local name of the place.
          {outOfSearches && " This run has no searches left."}
        </p>
        <div className="mt-2 flex flex-col gap-2 sm:flex-row">
          <input
            id={searchId}
            type="text"
            autoComplete="off"
            spellCheck={false}
            maxLength={MAX_SEARCH_NAME_CHARS}
            value={searchState.query}
            onChange={(event) => onQuery(event.target.value)}
            disabled={disabled || outOfSearches}
            aria-invalid={searchState.error ? true : undefined}
            aria-describedby={`${searchId}-hint${searchState.error ? ` ${searchId}-error` : ""}`}
            placeholder={place.place_name}
            className="block min-w-0 flex-1 rounded-xl border border-line-strong bg-oat-field px-4 py-2 text-base placeholder:text-ink-muted/70 focus:border-accent disabled:opacity-60 aria-invalid:border-danger"
          />
          <Button
            type="submit"
            variant="secondary"
            busy={searchState.busy}
            disabled={disabled || outOfSearches}
          >
            {searchState.busy ? "Searching…" : "Search"}
          </Button>
        </div>
        {searchState.error && (
          <p id={`${searchId}-error`} role="alert" className="mt-2 text-sm font-medium text-danger">
            {searchState.error}
          </p>
        )}
        <p role="status" className="sr-only">
          {searchState.status}
        </p>
      </form>
    </Card>
  );
}

function CandidateGroup({
  title,
  hint,
  name,
  candidates,
  searchName,
  radioName,
  choice,
  onChoose,
}: {
  title: string;
  hint: MatchHint | null;
  name: string;
  candidates: CandidateView[];
  searchName: string | null;
  radioName: string;
  choice: Choice | undefined;
  onChoose: (choice: Choice) => void;
}) {
  return (
    <div>
      <p className="text-xs font-semibold tracking-[0.14em] text-ink-muted uppercase">{title}</p>
      {hint && <p className="mt-1 text-sm text-ink-muted">{hintText(hint, name)}</p>}
      {candidates.length > 0 && (
        <ul className="mt-2 space-y-2">
          {candidates.map((candidate) => {
            const checked =
              choice?.kind === "choose" &&
              choice.providerId === candidate.provider_id &&
              choice.searchName === searchName;
            const href = safeHref(candidate.website_url);
            return (
              <li
                key={candidate.provider_id}
                className="rounded-xl border border-line has-[:checked]:border-accent has-[:checked]:bg-oat-field"
              >
                <label className="flex cursor-pointer items-start gap-3 px-4 pt-3 pb-2">
                  <input
                    type="radio"
                    name={radioName}
                    checked={checked}
                    onChange={() =>
                      onChoose({ kind: "choose", providerId: candidate.provider_id, searchName })
                    }
                    className="mt-1 size-4 shrink-0 accent-accent"
                  />
                  <span className="min-w-0">
                    <span className="font-semibold">{candidate.name || "Unnamed place"}</span>
                    {categoryText(candidate.category) && (
                      <span className="text-sm text-ink-muted"> · {categoryText(candidate.category)}</span>
                    )}
                    <span className="block text-sm break-words text-ink-muted">
                      {candidate.display_name}
                    </span>
                    <span className="mt-0.5 block text-sm">{AREA_TEXT[candidate.area]}</span>
                  </span>
                </label>
                {href && (
                  <p className="px-4 pb-3 pl-11 text-sm">
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="break-all text-accent-strong underline underline-offset-2 hover:text-accent"
                    >
                      {displayUrl(href)}
                      <span className="sr-only"> (official website of {candidate.name}, opens in a new tab)</span>
                    </a>
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function DecisionBadge({ choice }: { choice: Choice | undefined }) {
  const text = choice === undefined ? "Not decided" : choice.kind === "skip" ? "Skipped" : "Match chosen";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold ${
        choice === undefined ? "bg-attention-soft text-attention" : "bg-accent-soft text-accent-strong"
      }`}
    >
      {choice !== undefined && <CheckIcon />}
      {text}
    </span>
  );
}

function CheckIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 16 16" className="size-3.5 shrink-0 text-accent-strong" fill="none">
      <path d="M3.5 8.5l3 3 6-7" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

// --- Helpers ------------------------------------------------------------------------

const AREA_TEXT: Record<CandidateView["area"], string> = {
  inside: "In your destination",
  outside: "Outside your destination",
  unknown: "Location not confirmed",
};

function reasonText(place: PlaceView, destination: string): string {
  switch (place.reason) {
    case "multiple_matches":
      return "Several places have this name. Choose the one your guide means.";
    case "area_unverified":
      return `One place has this name, but we couldn't confirm it is in ${destination}.`;
    case "outside_destination":
      return `Places with this name were found, but not in ${destination}.`;
    case "no_match":
      return "No place with exactly this name was found.";
    case "lookup_failed":
      return "The place search didn't work when your guide was prepared. Try searching again.";
    default:
      return "Roamly couldn't match this place with certainty.";
  }
}

function hintText(hint: MatchHint, name: string): string {
  return hint === "no_candidates"
    ? `No places were found for “${name}”.`
    : `None of these is named exactly “${name}”. Check the address before choosing.`;
}

/** "amenity:cafe" -> "cafe". */
function categoryText(category: string | null): string | null {
  if (!category) return null;
  const value = category.split(":").pop()?.replace(/_/g, " ").trim();
  return value || null;
}

function displayUrl(href: string): string {
  const url = new URL(href);
  const path = url.pathname === "/" ? "" : url.pathname;
  return `${url.hostname.replace(/^www\./, "")}${path}`;
}

/** One view per searched name, the latest one (the server checks choices against it). */
function latestByName(searches: SearchView[]): SearchView[] {
  const byName = new Map<string, SearchView>();
  for (const search of searches) {
    byName.delete(search.name);
    byName.set(search.name, search);
  }
  return [...byName.values()];
}

function keepValidChoices(choices: Record<number, Choice>, places: PlaceView[]): Record<number, Choice> {
  const kept: Record<number, Choice> = {};
  for (const place of places) {
    const choice = choices[place.index];
    if (!choice || !place.needs_confirmation) continue;
    if (choice.kind === "skip") {
      kept[place.index] = choice;
      continue;
    }
    const pool =
      choice.searchName === null
        ? place.candidates
        : (latestByName(place.searches).find((s) => s.name === choice.searchName)?.candidates ?? []);
    if (pool.some((c) => c.provider_id === choice.providerId)) kept[place.index] = choice;
  }
  return kept;
}

export function toDecision(index: number, choice: Choice): Decision {
  if (choice.kind === "skip") return { index, action: "skip" };
  return choice.searchName === null
    ? { index, action: "choose", provider_id: choice.providerId }
    : { index, action: "choose", provider_id: choice.providerId, search_name: choice.searchName };
}
