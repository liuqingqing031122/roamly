// The browser workflow after Phase A: reviewing places, starting verification, following
// it, retrying it, and the completed run. The API is a small in-memory fake.

import { act, fireEvent, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { PlaceView, PlacesResponse, RunStatusResponse, SearchResponse } from "../api/types";
import { POLL_INTERVAL_MS } from "../hooks/useRunStatus";
import {
  apiError,
  candidate,
  deferred,
  json,
  mockFetch,
  place,
  places,
  resultsResponse,
  RUN_ID,
  runStatus,
  type Call,
} from "../test/api";
import { renderApp } from "../test/render";

const RUN_PATH = `/runs/${RUN_ID}`;
const BASE = `/api/runs/${RUN_ID}`;

async function advance(ms = 0) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

const LELLO = candidate();
const LELLO_ELSEWHERE = candidate({
  provider_id: "nominatim:node/2",
  name: "Lello",
  display_name: "Lello, Lisbon, Portugal",
  category: "amenity:cafe",
  area: "outside",
  website: "javascript:alert(1)",
  website_url: "javascript:alert(1)", // never trusted as a link, even if sent
});
const MAJESTIC = candidate({
  provider_id: "nominatim:node/3",
  name: "Majestic Café",
  display_name: "Majestic Café, Rua de Santa Catarina, Porto, Portugal",
  category: "amenity:cafe",
  website: null,
  website_url: null,
});

function reviewPlaces(): PlaceView[] {
  return [
    place({
      index: 0,
      place_name: "Lello Bookshop",
      status: "ambiguous",
      reason: "multiple_matches",
      candidates: [LELLO, LELLO_ELSEWHERE],
    }),
    place({ index: 1, place_name: "Torre dos Clérigos", status: "resolved", reason: "unique_match", needs_confirmation: false, hint: null }),
    place({ index: 2, place_name: "Majestic Cafe", hint: "no_candidates" }),
  ];
}

/** A fake API: tests change `server` fields and read `calls`. */
function fakeServer(start: Partial<RunStatusResponse> = {}) {
  const server = {
    run: runStatus({ status: "needs_confirmation", step: 2, ...start }),
    places: places(reviewPlaces()) as PlacesResponse,
    search: (name: string): Response | Promise<Response> =>
      json(200, {
        index: 2,
        name,
        repeated: false,
        hint: null,
        candidates: [MAJESTIC],
        searches_used: server.run.searches_used + 1,
        search_limit: 20,
      } satisfies SearchResponse),
    confirm: (): Response | Promise<Response> => {
      server.run = { ...server.run, status: "ready_to_verify" };
      return json(200, { run_id: RUN_ID, status: "ready_to_verify", places: [] });
    },
    verify: (): Response | Promise<Response> => {
      server.run = runStatus({ status: "verifying", phase: "verify", step: null });
      return json(202, server.run);
    },
    retry: (): Response | Promise<Response> => {
      server.run = runStatus({ status: "verifying", phase: "verify", step: null });
      return json(202, server.run);
    },
  };
  const { calls, fetchMock } = mockFetch((call) => {
    if (call.url === BASE && call.method === "GET") return json(200, server.run);
    if (call.url === `${BASE}/places`) return json(200, server.places);
    if (call.url.startsWith(`${BASE}/places/`) && call.url.endsWith("/search")) {
      return server.search((call.body as { name: string }).name);
    }
    if (call.url === `${BASE}/confirmation`) return server.confirm();
    if (call.url === `${BASE}/verify`) return server.verify();
    if (call.url === `${BASE}/retry`) return server.retry();
    if (call.url === `${BASE}/results`) return json(200, resultsResponse());
    return apiError(404, "not_found", "Not Found");
  });
  return { server, calls, fetchMock };
}

const posts = (calls: Call[]) => calls.filter((c) => c.method !== "GET");
const card = (name: string) => screen.getByRole("group", { name: new RegExp(name) });
const confirmButton = () => screen.getByRole("button", { name: /Confirm all places|Saving/ });

beforeEach(() => {
  vi.useFakeTimers();
});

describe("Place review", () => {
  it("loads the places and their candidates", async () => {
    fakeServer();
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("heading", { name: "Review places" })).toBeInTheDocument();
    const lello = card("Lello Bookshop");
    expect(within(lello).getByText("Several places have this name. Choose the one your guide means.")).toBeInTheDocument();
    expect(within(lello).getByText("Livraria Lello")).toBeInTheDocument();
    expect(within(lello).getByText("Livraria Lello, Rua das Carmelitas, Porto, Portugal")).toBeInTheDocument();
    expect(within(lello).getByText("In your destination")).toBeInTheDocument();
    expect(within(lello).getByText("Outside your destination")).toBeInTheDocument();
    // Only safe websites become links, and they open safely in a new tab.
    const links = within(lello.closest("li")!).getAllByRole("link");
    expect(links).toHaveLength(1);
    expect(links[0]).toHaveAttribute("href", "https://www.livrarialello.pt/");
    expect(links[0]).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();

    expect(within(card("Majestic Cafe")).getByText(/No places were found for “Majestic Cafe”/)).toBeInTheDocument();
    // The automatically matched place is shown, but cannot be changed.
    expect(screen.getByText("Matched automatically")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: /Torre dos Clérigos/ })).not.toBeInTheDocument();
    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 0 of 20 for this run");
  });

  it("confirms all places only when each one has a decision", async () => {
    const { calls } = fakeServer();
    renderApp(RUN_PATH);
    await advance();

    expect(confirmButton()).toBeDisabled();
    expect(screen.getByText(/places decided/)).toHaveTextContent("0 of 2 places decided.");

    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Livraria Lello/ }));
    expect(within(card("Lello Bookshop")).getByText("Match chosen")).toBeInTheDocument();
    expect(confirmButton()).toBeDisabled();

    fireEvent.click(within(card("Majestic Cafe")).getByRole("radio", { name: /Skip this place/ }));
    expect(within(card("Majestic Cafe")).getByText("Skipped")).toBeInTheDocument();
    expect(screen.getByText(/places decided/)).toHaveTextContent("2 of 2 places decided.");
    expect(confirmButton()).toBeEnabled();

    fireEvent.click(confirmButton());
    await advance();

    expect(posts(calls)).toEqual([
      {
        url: `${BASE}/confirmation`,
        method: "PUT",
        body: {
          decisions: [
            { index: 0, action: "choose", provider_id: "nominatim:node/1" },
            { index: 2, action: "skip" },
          ],
        },
      },
    ]);
    // The run status is loaded again and shows the next step.
    expect(screen.getByRole("button", { name: "Start Verification" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Review places" })).not.toBeInTheDocument();
  });

  it("sends the confirmation once, however often it is pressed", async () => {
    const reply = deferred<Response>();
    const { server, calls } = fakeServer();
    server.confirm = () => reply.promise;
    renderApp(RUN_PATH);
    await advance();
    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Skip/ }));
    fireEvent.click(within(card("Majestic Cafe")).getByRole("radio", { name: /Skip/ }));

    fireEvent.click(confirmButton());
    fireEvent.click(confirmButton());
    await advance();

    expect(confirmButton()).toHaveAttribute("aria-busy", "true");
    expect(posts(calls)).toHaveLength(1);
    server.run = { ...server.run, status: "ready_to_verify" };
    reply.resolve(json(200, { run_id: RUN_ID, status: "ready_to_verify", places: [] }));
    await advance();
    expect(screen.getByRole("button", { name: "Start Verification" })).toBeInTheDocument();
  });

  it("searches another name and chooses one of its results", async () => {
    const { calls } = fakeServer();
    renderApp(RUN_PATH);
    await advance();
    const majestic = card("Majestic Cafe").closest("li")!;

    fireEvent.change(within(majestic).getByLabelText("Search another name"), {
      target: { value: "  Majestic Café  " },
    });
    fireEvent.click(within(majestic).getByRole("button", { name: "Search" }));
    await advance();

    expect(posts(calls)[0]).toEqual({
      url: `${BASE}/places/2/search`,
      method: "POST",
      body: { name: "Majestic Café" },
    });
    expect(within(majestic).getByText("Results for “Majestic Café”")).toBeInTheDocument();
    expect(within(majestic).getByText("1 place found for “Majestic Café”.")).toBeInTheDocument();
    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 1 of 20");

    fireEvent.click(within(majestic).getByRole("radio", { name: /Majestic Café/ }));
    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Skip/ }));
    fireEvent.click(confirmButton());
    await advance();

    expect(posts(calls)[1]!.body).toEqual({
      decisions: [
        { index: 0, action: "skip" },
        { index: 2, action: "choose", provider_id: "nominatim:node/3", search_name: "Majestic Café" },
      ],
    });
  });

  it("sends one search at a time per place and shows only its answer", async () => {
    const reply = deferred<Response>();
    const { server, calls } = fakeServer();
    server.search = () => reply.promise;
    renderApp(RUN_PATH);
    await advance();
    const majestic = card("Majestic Cafe").closest("li")!;
    const input = within(majestic).getByLabelText("Search another name");

    fireEvent.change(input, { target: { value: "Majestic" } });
    fireEvent.submit(input.closest("form")!);
    fireEvent.change(input, { target: { value: "Cafe Majestic" } });
    fireEvent.submit(input.closest("form")!);
    await advance();

    expect(within(majestic).getByRole("button", { name: /Searching/ })).toBeDisabled();
    expect(posts(calls)).toHaveLength(1);
    reply.resolve(
      json(200, {
        index: 2,
        name: "Majestic",
        repeated: true,
        hint: "no_exact_match",
        candidates: [MAJESTIC],
        searches_used: 1,
        search_limit: 20,
      }),
    );
    await advance();
    expect(within(majestic).getAllByText(/Results for/)).toHaveLength(1);
    expect(within(majestic).getByText("Results for “Majestic”")).toBeInTheDocument();
    expect(within(majestic).getByText(/None of these is named exactly “Majestic”/)).toBeInTheDocument();
    expect(within(majestic).getByText(/You searched this name before/)).toBeInTheDocument();
  });

  it("checks the search name before sending it", async () => {
    const { calls } = fakeServer();
    renderApp(RUN_PATH);
    await advance();
    const majestic = card("Majestic Cafe").closest("li")!;

    fireEvent.click(within(majestic).getByRole("button", { name: "Search" }));

    expect(within(majestic).getByRole("alert")).toHaveTextContent("Enter a name to search for.");
    expect(within(majestic).getByLabelText("Search another name")).toHaveAttribute("aria-invalid", "true");
    expect(posts(calls)).toHaveLength(0);
  });

  it("explains a failed search and lets the person try again", async () => {
    const { server } = fakeServer();
    const normal = server.search;
    server.search = () => apiError(502, "search_failed", "The place search failed. Try again.");
    renderApp(RUN_PATH);
    await advance();
    const majestic = card("Majestic Cafe").closest("li")!;
    const input = within(majestic).getByLabelText("Search another name");

    fireEvent.change(input, { target: { value: "Majestic" } });
    fireEvent.click(within(majestic).getByRole("button", { name: "Search" }));
    await advance();

    expect(within(majestic).getByRole("alert")).toHaveTextContent("The place search didn't work this time.");
    expect(document.body).not.toHaveTextContent("The place search failed. Try again.");
    // The server counts the failed search too.
    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 1 of 20");

    server.search = normal;
    fireEvent.click(within(majestic).getByRole("button", { name: "Search" }));
    await advance();
    expect(within(majestic).queryByRole("alert")).not.toBeInTheDocument();
    expect(within(majestic).getByText("Results for “Majestic”")).toBeInTheDocument();
  });

  it("stops searching at the run's search limit", async () => {
    const { server, calls } = fakeServer();
    server.places = places(reviewPlaces(), { searches_used: 19 });
    server.search = () => apiError(429, "search_limit", "This run has used all 20 manual searches.");
    renderApp(RUN_PATH);
    await advance();
    const majestic = card("Majestic Cafe").closest("li")!;

    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 19 of 20");
    fireEvent.change(within(majestic).getByLabelText("Search another name"), { target: { value: "Majestic" } });
    fireEvent.click(within(majestic).getByRole("button", { name: "Search" }));
    await advance();

    expect(within(majestic).getByRole("alert")).toHaveTextContent("This run has used all of its searches.");
    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 20 of 20");
    for (const button of screen.getAllByRole("button", { name: "Search" })) expect(button).toBeDisabled();
    expect(screen.getAllByText(/This run has no searches left./).length).toBeGreaterThan(0);
    // Choosing and skipping still work.
    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Skip/ }));
    fireEvent.click(within(card("Majestic Cafe")).getByRole("radio", { name: /Skip/ }));
    expect(confirmButton()).toBeEnabled();
    expect(posts(calls)).toHaveLength(1);
  });

  it("restores earlier searches after a refresh", async () => {
    const { server } = fakeServer();
    const list = reviewPlaces();
    list[2] = { ...list[2]!, searches: [{ name: "Majestic Café", hint: null, candidates: [MAJESTIC] }] };
    server.places = places(list, { searches_used: 1 });
    renderApp(RUN_PATH);
    await advance();

    const majestic = card("Majestic Cafe");
    expect(within(majestic).getByText("Results for “Majestic Café”")).toBeInTheDocument();
    expect(within(majestic).getByRole("radio", { name: /Majestic Café/ })).not.toBeChecked();
    expect(screen.getByText(/Searches used:/)).toHaveTextContent("Searches used: 1 of 20");
  });

  it("shows the run as it is when it was already confirmed", async () => {
    const { server, calls } = fakeServer();
    server.confirm = () => {
      server.run = { ...server.run, status: "ready_to_verify" };
      return apiError(409, "already_confirmed", "The places are already confirmed.");
    };
    renderApp(RUN_PATH);
    await advance();
    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Skip/ }));
    fireEvent.click(within(card("Majestic Cafe")).getByRole("radio", { name: /Skip/ }));

    fireEvent.click(confirmButton());
    await advance();

    expect(screen.getByRole("button", { name: "Start Verification" })).toBeInTheDocument();
    expect(calls.filter((c) => c.url === BASE).length).toBe(2); // the status was reloaded
  });

  it("explains a refused confirmation and offers to reload the places", async () => {
    const { server, calls } = fakeServer();
    server.confirm = () =>
      apiError(422, "unknown_candidate", "Place 0: the chosen candidate is not among its search results.");
    renderApp(RUN_PATH);
    await advance();
    fireEvent.click(within(card("Lello Bookshop")).getByRole("radio", { name: /Livraria Lello/ }));
    fireEvent.click(within(card("Majestic Cafe")).getByRole("radio", { name: /Skip/ }));

    fireEvent.click(confirmButton());
    await advance();

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Some choices weren't accepted.");
    expect(alert).not.toHaveTextContent("candidate is not among");
    expect(confirmButton()).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: "Reload places" }));
    await advance();
    expect(calls.filter((c) => c.url === `${BASE}/places`)).toHaveLength(2);
    // Choices that are still valid are kept.
    expect(within(card("Lello Bookshop")).getByRole("radio", { name: /Livraria Lello/ })).toBeChecked();
  });

  it("offers to try again when the places cannot be loaded", async () => {
    const { server } = fakeServer();
    let failing = true;
    const { fetchMock } = mockFetch((call) => {
      if (call.url === `${BASE}/places`) {
        return failing ? Promise.reject(new TypeError("Failed to fetch")) : json(200, server.places);
      }
      return json(200, server.run);
    });
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("We couldn't reach Roamly");
    failing = false;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await advance();
    expect(screen.getByRole("heading", { name: "Review places" })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalled();
  });
});

describe("Verification", () => {
  it("starts verification once and follows its progress to the end", async () => {
    const reply = deferred<Response>();
    const { server, calls } = fakeServer({ status: "ready_to_verify" });
    server.verify = () => reply.promise;
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Your Porto guide is ready to verify");
    const start = screen.getByRole("button", { name: "Start Verification" });
    fireEvent.click(start);
    fireEvent.click(start);
    await advance();
    expect(screen.getByRole("button", { name: /Starting/ })).toBeDisabled();
    expect(posts(calls)).toEqual([{ url: `${BASE}/verify`, method: "POST", body: undefined }]);

    server.run = runStatus({ status: "verifying", phase: "verify", step: 4 });
    reply.resolve(json(202, runStatus({ status: "verifying", phase: "verify", step: null })));
    await advance();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Checking your Porto guide");
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Fetching official websitesIn progress");

    server.run = runStatus({ status: "verifying", phase: "verify", step: 6 });
    await advance(POLL_INTERVAL_MS);
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Checking claims");

    server.run = runStatus({
      status: "completed",
      phase: "verify",
      step: 7,
      summary: {
        total: 4,
        supported: 2,
        contradicted: 1,
        unable_to_verify: 1,
        not_verified: 0,
        verification_failed: 0,
        completed_checks: 4,
      },
    });
    await advance(POLL_INTERVAL_MS);
    // The results open on the same page.
    expect(screen.getByRole("heading", { name: "1 detail needs correction" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Your guide" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Check another guide" })).toHaveAttribute("href", "/");

    const polled = calls.length;
    await advance(POLL_INTERVAL_MS * 5);
    expect(calls).toHaveLength(polled); // polling stops when the run is complete
    expect(posts(calls)).toHaveLength(1);
  });

  it("explains a busy run and lets the person start again", async () => {
    const { server } = fakeServer({ status: "ready_to_verify" });
    server.verify = () => apiError(409, "run_busy", "This run is busy. Try again when it has finished.");
    renderApp(RUN_PATH);
    await advance();

    fireEvent.click(screen.getByRole("button", { name: "Start Verification" }));
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("This run is still busy.");
    expect(screen.getByRole("button", { name: "Start Verification" })).toBeEnabled();
  });

  it("reloads the run when it was already started elsewhere", async () => {
    const { server } = fakeServer({ status: "ready_to_verify" });
    server.verify = () => {
      server.run = runStatus({ status: "verifying", phase: "verify", step: 5 });
      return apiError(409, "not_ready", "This run is not ready to be verified.");
    };
    renderApp(RUN_PATH);
    await advance();

    fireEvent.click(screen.getByRole("button", { name: "Start Verification" }));
    await advance();

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Checking your Porto guide");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it.each([
    ["failed", "Something went wrong."],
    ["interrupted", "This run was interrupted."],
  ] as const)("retries a %s verification on the same run", async (status, title) => {
    const { server, calls } = fakeServer({
      status,
      phase: "verify",
      step: 5,
      error: "Step 5/7 (extracting evidence) failed: timeout at https://secret.example",
    });
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByText(title)).toBeInTheDocument();
    expect(document.body).not.toHaveTextContent("secret.example");
    fireEvent.click(screen.getByRole("button", { name: "Retry Verification" }));
    await advance();

    // The existing retry endpoint restarts verification: no new run, no new preparation.
    expect(posts(calls)).toEqual([{ url: `${BASE}/retry`, method: "POST", body: undefined }]);
    expect(screen.getByTestId("location")).toHaveTextContent(RUN_PATH);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Checking your Porto guide");
    server.run = runStatus({ status: "verifying", phase: "verify", step: 5 });
    await advance(POLL_INTERVAL_MS);
    expect(screen.getByRole("listitem", { current: "step" })).toHaveTextContent("Finding evidence");
  });

  it("explains when a retry is refused because the run is busy", async () => {
    const { server } = fakeServer({ status: "failed", phase: "verify", step: 6 });
    server.retry = () => apiError(409, "run_busy", "This run is busy. Try again when it has finished.");
    renderApp(RUN_PATH);
    await advance();

    fireEvent.click(screen.getByRole("button", { name: "Retry Verification" }));
    await advance();

    expect(screen.getByRole("alert")).toHaveTextContent("This run is still busy.");
    expect(screen.getByRole("button", { name: "Retry Verification" })).toBeEnabled();
  });

  it("restores a completed run after a refresh without polling", async () => {
    const { calls } = fakeServer({
      status: "completed",
      phase: "verify",
      step: 7,
      summary: {
        total: 1,
        supported: 1,
        contradicted: 0,
        unable_to_verify: 0,
        not_verified: 0,
        verification_failed: 0,
        completed_checks: 1,
      },
    });
    renderApp(RUN_PATH);
    await advance();

    expect(screen.getByRole("heading", { name: "Your guide" })).toBeInTheDocument();
    await advance(POLL_INTERVAL_MS * 5);
    expect(calls.map((c) => c.url)).toEqual([BASE, `${BASE}/results`]);
  });
});
