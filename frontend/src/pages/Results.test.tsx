// The results page of a completed run. The API is mocked; no test reaches a server.

import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ResultsResponse } from "../api/types";
import {
  apiError,
  deferred,
  GUIDE_TEXT,
  json,
  mockFetch,
  resultsResponse,
  RUN_ID,
  runStatus,
  type Call,
} from "../test/api";
import { renderApp } from "../test/render";

const RUN_PATH = `/runs/${RUN_ID}`;
const BASE = `/api/runs/${RUN_ID}`;

const COMPLETED = runStatus({
  status: "completed",
  phase: "verify",
  step: 7,
  summary: {
    total: 5,
    supported: 1,
    contradicted: 1,
    unable_to_verify: 1,
    not_verified: 1,
    verification_failed: 1,
    completed_checks: 3,
  },
});

function serve(results: () => Response | Promise<Response> = () => json(200, resultsResponse())) {
  return mockFetch((call: Call) => (call.url === `${BASE}/results` ? results() : json(200, COMPLETED)));
}

async function open(results?: () => Response | Promise<Response>) {
  const mock = serve(results);
  renderApp(RUN_PATH);
  await screen.findByRole("heading", { name: "Your guide" });
  return mock;
}

/** The annotated guide's container. */
function guide(): HTMLElement {
  return screen.getAllByRole("button", { name: /^Detail 1, Supported/ })[0]!.parentElement!;
}

const detailPanel = () => screen.getByRole("complementary", { name: "Selected detail" });

describe("Results page", () => {
  it("summarises the findings, corrections first", async () => {
    await open();

    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Your Porto guide has been checked");
    expect(screen.getByRole("heading", { name: "1 detail needs correction" })).toBeInTheDocument();
    expect(
      screen.getByText(
        "The official website says something different, so check it before you travel; 3 details couldn't be confirmed either way.",
      ),
    ).toBeInTheDocument();
    const summary = screen.getByRole("heading", { name: "1 detail needs correction" }).closest(".rounded-3xl") as HTMLElement;
    const tiles = within(summary).getAllByRole("term").map((t) => [t.textContent, t.nextElementSibling?.textContent]);
    expect(tiles).toEqual([
      ["Needs Correction", "1"],
      ["Not Confirmed", "3"],
      ["Supported", "1"],
    ]);
    expect(screen.getByText("1 couldn't confirm · 1 not checked · 1 unavailable")).toBeInTheDocument();
    expect(screen.getByText(/Websites visited on 7 December 2026/)).toBeInTheDocument();
    // The progress steps are replaced by the results.
    expect(screen.queryByText("Preparation")).not.toBeInTheDocument();
  });

  it("shows the guide exactly as entered, with every highlight in place", async () => {
    await open();

    expect(guide().textContent).toBe(GUIDE_TEXT);
    expect(guide()).toHaveClass("whitespace-pre-wrap");
    const marks = within(guide()).getAllByRole("button");
    expect(marks.map((m) => m.textContent)).toEqual([
      "Livraria Lello opens at 9am every day.",
      "Book tickets online.",
      "closed on Sundays",
    ]);
    // Shared text names both details and takes the more serious style.
    expect(marks[1]).toHaveAccessibleName(
      "Detail 2, Needs Correction; Detail 3, Couldn't Confirm: Book tickets online.",
    );
    expect(marks[1]).toHaveClass("decoration-wavy");
    expect(marks[2]).toHaveClass("decoration-dotted");
    expect(marks[1]).toHaveAttribute("data-numbers", "2,3");
  });

  it("shows the most important detail straight away and says how to see the others", async () => {
    await open();

    expect(screen.getByText("Tap highlighted text to see what we found.")).toBeInTheDocument();
    const panel = detailPanel();
    expect(within(panel).getByRole("heading", { level: 3, name: "Livraria Lello" })).toBeInTheDocument();
    expect(within(panel).getByText("Needs Correction")).toBeInTheDocument();
    expect(within(panel).getByText("Official source:")).toBeInTheDocument();
    // Shown, not announced: focus stays where the person is.
    expect(within(panel).getByRole("heading", { level: 3 })).not.toHaveFocus();
    expect(within(guide()).getByRole("button", { name: /^Detail 2/ })).toHaveAttribute("aria-pressed", "true");
    expect(within(guide()).getByRole("button", { name: /^Detail 1/ })).toHaveAttribute("aria-pressed", "false");
  });

  it("opens a detail from the guide, with its evidence as plain text", async () => {
    await open();

    fireEvent.click(within(guide()).getByRole("button", { name: /^Detail 2/ }));

    const panel = detailPanel();
    expect(within(panel).getByRole("heading", { level: 3, name: "Livraria Lello" })).toHaveFocus();
    expect(within(panel).getByText("Needs Correction")).toBeInTheDocument();
    // The rest is behind "View evidence", collapsed at first but never left out.
    const evidence = within(panel).getByText("View evidence").closest("details")!;
    expect(evidence).not.toHaveAttribute("open");
    expect(within(panel).getByText("View evidence").parentElement).toHaveTextContent("View evidence (2)");
    expect(within(evidence).getByText("Checked as: Tickets for Livraria Lello must be booked online.")).toBeInTheDocument();
    expect(within(evidence).getAllByText(/Retrieved 7 Dec 2026/)).toHaveLength(2);
    // The model's explanation and the website text are never interpreted as HTML.
    expect(within(panel).getByText("The website says tickets are sold at the door. <script>alert(1)</script>")).toBeInTheDocument();
    expect(within(evidence).getByText("Bilhetes à venda na <b>porta</b>.")).toBeInTheDocument();
    expect(document.querySelector("script, b")).toBeNull();
    // Cited evidence first; only safe links.
    expect(within(panel).getByText("Used for this result")).toBeInTheDocument();
    expect(within(panel).getByText("Also found")).toBeInTheDocument();
    const links = within(panel).getAllByRole("link");
    expect(links.map((a) => a.getAttribute("href"))).toEqual([
      "https://www.livrarialello.pt/en/tickets",
      "https://www.livrarialello.pt/en/tickets",
    ]);
    for (const link of links) expect(link).toHaveAttribute("rel", "noopener noreferrer");
    expect(document.querySelector('a[href^="javascript"]')).toBeNull();
    expect(within(guide()).getByRole("button", { name: /^Detail 2/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("switches between details that share text", async () => {
    await open();
    fireEvent.click(within(guide()).getByRole("button", { name: /^Detail 2/ }));

    fireEvent.click(within(detailPanel()).getByRole("button", { name: "Show detail 3 (Couldn't Confirm)" }));

    const panel = detailPanel();
    expect(within(panel).getByRole("heading", { level: 3, name: "Livraria Lello tours" })).toBeInTheDocument();
    expect(within(panel).getByText("The official website was checked, but nothing about this was found.")).toBeInTheDocument();
    expect(within(panel).getByRole("button", { name: "Show detail 2 (Needs Correction)" })).toBeInTheDocument();
  });

  it("opens highlights with the keyboard", async () => {
    await open();
    const mark = within(guide()).getByRole("button", { name: /^Detail 4/ });

    expect(mark).toHaveAttribute("tabindex", "0");
    fireEvent.keyDown(mark, { key: "Enter" });
    expect(within(detailPanel()).getByText("Not Checked")).toBeInTheDocument();
    expect(
      within(detailPanel()).getByText("Not verified: the place was not confirmed, so its website was not fetched."),
    ).toBeInTheDocument();

    fireEvent.keyDown(within(guide()).getByRole("button", { name: /^Detail 1/ }), { key: " " });
    expect(within(detailPanel()).getByRole("heading", { level: 3, name: "Livraria Lello" })).toBeInTheDocument();
    expect(within(detailPanel()).getByText("Supported")).toBeInTheDocument();
  });

  it("lists every detail by priority, with filters and the unhighlighted one", async () => {
    await open();
    const all = screen.getByText(/^All checks/).closest("details")!;
    expect(all).not.toHaveAttribute("open"); // collapsed at first
    expect(within(all).getByText("1 needs correction · 3 not confirmed · 1 supported")).toBeInTheDocument();
    const list = within(all).getByRole("list", { name: "All checks (5)" });

    const places = () => within(list).getAllByRole("listitem").map((li) => li.querySelector("p")!.textContent);
    expect(places()).toEqual([
      "Livraria Lello",
      "Livraria Lello tours",
      "Majestic Café",
      "Torre dos Clérigos",
      "Livraria Lello",
    ]);
    expect(within(list).getByText("Not highlighted in the guide.")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Needs Correction (1)" }));
    expect(screen.getByRole("button", { name: "Needs Correction (1)" })).toHaveAttribute("aria-pressed", "true");
    expect(places()).toEqual(["Livraria Lello"]);
    fireEvent.click(screen.getByRole("button", { name: "Not Confirmed (3)" }));
    expect(places()).toEqual(["Livraria Lello tours", "Majestic Café", "Torre dos Clérigos"]);

    // The unhighlighted detail is still reachable from the list.
    fireEvent.click(within(list).getByRole("button", { name: /Show details for detail 5/ }));
    const panel = detailPanel();
    expect(within(panel).getByText("Check Unavailable")).toBeInTheDocument();
    expect(within(panel).getByText("The check could not be completed. Try again later.")).toBeInTheDocument();
    expect(within(panel).getByText(/couldn't be found in the guide text/)).toBeInTheDocument();
  });

  it("offers the Markdown report only as a secondary export", async () => {
    await open();

    const report = screen.getByRole("link", { name: "Download Markdown report (for developers)" });
    expect(report).toHaveAttribute("href", `${BASE}/report.md`);
    expect(screen.getByRole("link", { name: "Check another guide" })).toHaveAttribute("href", "/");
  });

  it("explains a failed load and tries again", async () => {
    let fail = true;
    serve(() => (fail ? Promise.reject(new TypeError("Failed to fetch")) : json(200, resultsResponse())));
    renderApp(RUN_PATH);

    expect(await screen.findByRole("alert")).toHaveTextContent("We couldn't reach Roamly");
    fail = false;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Your guide" })).toBeInTheDocument();
  });

  it("rejects malformed results instead of showing them", async () => {
    const broken = resultsResponse() as unknown as Record<string, unknown>;
    broken.claims = [{ ...(resultsResponse().claims[0] as object), verdict: "maybe" }];
    serve(() => json(200, broken));
    renderApp(RUN_PATH);

    expect(await screen.findByRole("alert")).toHaveTextContent("Roamly sent a response we didn't understand");
  });

  it("shows the run's real status when it is not completed after all", async () => {
    let status = COMPLETED;
    mockFetch((call) => {
      if (call.url === `${BASE}/results`) {
        status = runStatus({ status: "verifying", phase: "verify", step: 6 });
        return apiError(409, "not_completed", "This run has not completed.");
      }
      return json(200, status);
    });
    renderApp(RUN_PATH);

    expect(await screen.findByRole("heading", { level: 1, name: "Checking your Porto guide" })).toBeInTheDocument();
  });

  it("opens the detail in a dialog on narrow screens and returns focus", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: false,
      media: query,
      addEventListener: () => {},
      removeEventListener: () => {},
    }));
    const showModal = vi.fn(function (this: HTMLDialogElement) {
      this.setAttribute("open", "");
    });
    const close = vi.fn(function (this: HTMLDialogElement) {
      this.removeAttribute("open");
      this.dispatchEvent(new Event("close"));
    });
    const proto = HTMLDialogElement.prototype;
    const original = {
      showModal: Object.getOwnPropertyDescriptor(proto, "showModal"),
      close: Object.getOwnPropertyDescriptor(proto, "close"),
    };
    Object.defineProperty(proto, "showModal", { value: showModal, configurable: true, writable: true });
    Object.defineProperty(proto, "close", { value: close, configurable: true, writable: true });
    try {
      await open();
      expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
      const mark = within(guide()).getByRole("button", { name: /^Detail 1/ });

      fireEvent.click(mark);
      expect(showModal).toHaveBeenCalledTimes(1);
      const dialog = screen.getByRole("dialog", { name: "Selected detail" });
      expect(within(dialog).getByRole("heading", { level: 3, name: "Livraria Lello" })).toHaveFocus();

      await act(async () => {
        fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
      });
      expect(close).toHaveBeenCalled();
      expect(mark).toHaveFocus();
    } finally {
      for (const [name, descriptor] of Object.entries(original)) {
        if (descriptor) Object.defineProperty(proto, name, descriptor);
        else delete (proto as unknown as Record<string, unknown>)[name];
      }
    }
  });

  it("restores the results after a refresh", async () => {
    const { calls } = await open();

    expect(calls.map((c) => c.url)).toEqual([BASE, `${BASE}/results`]);
    const results: ResultsResponse = resultsResponse();
    expect(screen.getAllByRole("button", { name: /^Detail/ })).toHaveLength(results.segments.filter((s) => s.claim_ids.length).length);
  });
});

// --- Translation ------------------------------------------------------------------------

const ZH = {
  run_id: RUN_ID,
  language: "zh-Hans",
  items: [
    { id: "claim-1/explanation", status: "translated", text: "网站列出的开放时间为每天 9:00 起。" },
    { id: "claim-1/evidence/ev-1", status: "translated", text: "每天开放，9h00 至 19h00。" },
    { id: "claim-2/explanation", status: "translated", text: "网站说门票在门口出售。<script>alert(1)</script>" },
    { id: "claim-2/evidence/ev-2", status: "translated", text: "门票在<b>门口</b>出售。" },
    { id: "claim-2/evidence/ev-3", status: "unavailable", text: null },
    { id: "claim-3/reason", status: "same_language", text: null },
  ],
};

const FR = {
  run_id: RUN_ID,
  language: "fr",
  items: [{ id: "claim-2/explanation", status: "translated", text: "Le site indique que les billets sont vendus à l'entrée." }],
};

function serveWithTranslations(translate: (language: string) => Response | Promise<Response>) {
  return mockFetch((call: Call) => {
    if (call.url === `${BASE}/results`) return json(200, resultsResponse());
    if (call.url === `${BASE}/translations`) return translate((call.body as { language: string }).language);
    return json(200, COMPLETED);
  });
}

const translationCalls = (calls: Call[]) => calls.filter((c) => c.url === `${BASE}/translations`);
const pickers = () => screen.getAllByRole("combobox");
const topPicker = () => screen.getByLabelText("Read results in");
const detailPicker = () => within(detailPanel()).getByLabelText("Read in");

describe("Reading results in another language", () => {
  it("shows the originals and asks for nothing by default", async () => {
    const { calls } = serveWithTranslations(() => json(200, ZH));
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    expect(pickers()).toHaveLength(2);
    expect(topPicker()).toHaveValue("original");
    expect(detailPicker()).toHaveValue("original");
    expect(translationCalls(calls)).toHaveLength(0);
    expect(screen.queryByText("AI translation")).not.toBeInTheDocument();
  });

  it("translates explanations and evidence, keeping every original", async () => {
    const reply = deferred<Response>();
    const { calls } = serveWithTranslations(() => reply.promise);
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    fireEvent.change(topPicker(), { target: { value: "zh-Hans" } });

    expect(translationCalls(calls)).toEqual([
      { url: `${BASE}/translations`, method: "POST", body: { language: "zh-Hans" } },
    ]);
    expect(screen.getAllByText("Translating…").length).toBeGreaterThan(0);
    // While translating, everything stays readable in the original.
    const panel = detailPanel();
    expect(within(panel).getByText(/^The website says tickets are sold at the door\./)).toBeInTheDocument();

    await act(async () => reply.resolve(json(200, ZH)));

    expect(detailPicker()).toHaveValue("zh-Hans"); // one shared choice
    const explanation = within(panel).getByText("网站说门票在门口出售。<script>alert(1)</script>");
    expect(explanation).toHaveAttribute("lang", "zh-Hans");
    expect(document.querySelector("script, b")).toBeNull();
    expect(within(panel).getAllByText("AI translation").length).toBeGreaterThan(0);
    // The English explanation is one click away.
    expect(within(panel).queryByText(/^The website says tickets are sold at the door\./)).not.toBeInTheDocument();
    fireEvent.click(within(panel).getByRole("button", { name: "Show original" }));
    expect(within(panel).getByText(/^The website says tickets are sold at the door\./)).toBeInTheDocument();

    // Evidence: the original excerpt stays, the translation is added below it.
    const evidence = within(panel).getByText("View evidence").closest("details")!;
    expect(within(evidence).getByText("Bilhetes à venda na <b>porta</b>.")).toBeInTheDocument();
    expect(within(evidence).getByText("门票在<b>门口</b>出售。")).toHaveAttribute("lang", "zh-Hans");
    expect(within(evidence).getByText("Visitas guiadas disponíveis.")).toBeInTheDocument();
    expect(within(evidence).getByText("No translation is available for this excerpt.")).toBeInTheDocument();
    expect(within(evidence).getByText(/the original is what was checked/)).toBeInTheDocument();

    // The guide, outcomes, and links don't change.
    expect(guide().textContent).toBe(GUIDE_TEXT);
    expect(within(panel).getByText("Needs Correction")).toBeInTheDocument();
    expect(within(panel).getAllByRole("link")[0]).toHaveAttribute("href", "https://www.livrarialello.pt/en/tickets");
  });

  it("changes language from the detail and reuses translations already loaded", async () => {
    const { calls } = serveWithTranslations((language) => json(200, language === "fr" ? FR : ZH));
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    fireEvent.change(detailPicker(), { target: { value: "zh-Hans" } });
    await screen.findByText("网站说门票在门口出售。<script>alert(1)</script>");
    expect(topPicker()).toHaveValue("zh-Hans");

    fireEvent.change(detailPicker(), { target: { value: "fr" } });
    await screen.findByText("Le site indique que les billets sont vendus à l'entrée.");
    fireEvent.change(topPicker(), { target: { value: "zh-Hans" } });
    expect(screen.getByText("网站说门票在门口出售。<script>alert(1)</script>")).toBeInTheDocument();

    fireEvent.change(topPicker(), { target: { value: "original" } });
    expect(screen.queryByText("AI translation")).not.toBeInTheDocument();
    expect(translationCalls(calls).map((c) => (c.body as { language: string }).language)).toEqual(["zh-Hans", "fr"]);
  });

  it("never shows a late answer for a language no longer chosen", async () => {
    const chinese = deferred<Response>();
    serveWithTranslations((language) => (language === "zh-Hans" ? chinese.promise : json(200, FR)));
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    fireEvent.change(topPicker(), { target: { value: "zh-Hans" } });
    fireEvent.change(topPicker(), { target: { value: "fr" } });
    await screen.findByText("Le site indique que les billets sont vendus à l'entrée.");
    await act(async () => chinese.resolve(json(200, ZH)));

    expect(screen.queryByText(/网站/)).not.toBeInTheDocument();
    expect(topPicker()).toHaveValue("fr");
  });

  it("keeps the originals when translation fails, and tries again on request", async () => {
    let fail = true;
    const { calls } = serveWithTranslations(() =>
      fail ? apiError(502, "translation_failed", "The translation failed: HTTP 401 sk-secret") : json(200, ZH),
    );
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    fireEvent.change(topPicker(), { target: { value: "zh-Hans" } });
    expect((await screen.findAllByText(/Translation unavailable right now\./)).length).toBeGreaterThan(0);
    expect(document.body).not.toHaveTextContent("sk-secret");
    expect(within(detailPanel()).getByText(/^The website says tickets are sold at the door\./)).toBeInTheDocument();
    // The page still works.
    fireEvent.click(within(guide()).getByRole("button", { name: /^Detail 1/ }));
    expect(within(detailPanel()).getByRole("heading", { level: 3, name: "Livraria Lello" })).toBeInTheDocument();

    fail = false;
    fireEvent.click(within(detailPanel()).getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("网站列出的开放时间为每天 9:00 起。")).toBeInTheDocument();
    expect(translationCalls(calls)).toHaveLength(2);
  });

  it("treats a malformed translation answer as unavailable", async () => {
    serveWithTranslations(() =>
      json(200, { ...ZH, items: [{ id: "claim-2/explanation", status: "translated", text: null }] }),
    );
    renderApp(RUN_PATH);
    await screen.findByRole("heading", { name: "Your guide" });

    fireEvent.change(topPicker(), { target: { value: "zh-Hans" } });

    expect((await screen.findAllByText(/Translation unavailable right now\./)).length).toBeGreaterThan(0);
    expect(within(detailPanel()).getByText(/^The website says tickets are sold at the door\./)).toBeInTheDocument();
  });

  it("remembers the chosen language", async () => {
    window.localStorage.setItem("roamly.readingLanguage", "zh-Hans");
    const { calls } = serveWithTranslations(() => json(200, ZH));
    renderApp(RUN_PATH);

    expect(await screen.findByText("网站说门票在门口出售。<script>alert(1)</script>")).toBeInTheDocument();
    expect(topPicker()).toHaveValue("zh-Hans");
    expect(translationCalls(calls)).toHaveLength(1);

    fireEvent.change(topPicker(), { target: { value: "original" } });
    expect(window.localStorage.getItem("roamly.readingLanguage")).toBeNull();
  });
});
