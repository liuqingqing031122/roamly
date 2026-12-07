// "Download PDF": the printable report and the print flow. The browser's print dialog
// is replaced by a stub that captures the report as it would be printed.

import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ResultsResponse } from "../api/types";
import {
  apiError,
  claimResult,
  deferred,
  GUIDE_TEXT,
  json,
  mockFetch,
  resultsResponse,
  RUN_ID,
  runStatus,
  segmentsOf,
  type Call,
} from "../test/api";
import { renderApp } from "../test/render";

const RUN_PATH = `/runs/${RUN_ID}`;
const BASE = `/api/runs/${RUN_ID}`;
const COMPLETED = runStatus({ status: "completed", phase: "verify", step: 7 });

const ZH = {
  run_id: RUN_ID,
  language: "zh-Hans",
  items: [
    { id: "claim-1/explanation", status: "translated", text: "网站列出的开放时间为每天 9:00 起。" },
    { id: "claim-1/evidence/ev-1", status: "translated", text: "每天开放，9h00 至 19h00。" },
    { id: "claim-2/explanation", status: "translated", text: "网站说门票在门口出售。<script>alert(1)</script>" },
    { id: "claim-2/evidence/ev-2", status: "translated", text: "门票在<b>门口</b>出售。" },
    { id: "claim-2/evidence/ev-3", status: "unavailable", text: null },
    { id: "claim-3/reason", status: "translated", text: "已查看官网，但没有找到相关内容。" },
  ],
};

function serve({
  results = resultsResponse(),
  translate = () => json(200, ZH),
}: {
  results?: ResultsResponse;
  translate?: (language: string) => Response | Promise<Response>;
} = {}) {
  return mockFetch((call: Call) => {
    if (call.url === `${BASE}/results`) return json(200, results);
    if (call.url === `${BASE}/translations`) return translate((call.body as { language: string }).language);
    return json(200, COMPLETED);
  });
}

interface Printed {
  report: HTMLElement;
  printing: boolean;
  title: string;
}

/** Replaces window.print: records the report as printed, then ends printing. */
function stubPrint() {
  const printed: Printed[] = [];
  const print = vi.fn(() => {
    const report = document.querySelector<HTMLElement>('[data-testid="print-report"]');
    if (!report) throw new Error("no report to print");
    printed.push({
      report: report.cloneNode(true) as HTMLElement,
      printing: document.documentElement.classList.contains("roamly-printing"),
      title: document.title,
    });
    window.dispatchEvent(new Event("afterprint"));
  });
  vi.stubGlobal("print", print);
  return { print, printed };
}

async function openResults() {
  renderApp(RUN_PATH);
  await screen.findByRole("heading", { name: "Your guide" });
}

const downloadButton = () => screen.getByRole("button", { name: /Download PDF|Preparing PDF/ });
const picker = () => screen.getByLabelText("Read results in");

async function download(print: ReturnType<typeof stubPrint>["print"], times = 1) {
  fireEvent.click(downloadButton());
  await waitFor(() => expect(print).toHaveBeenCalledTimes(times));
}

afterEach(() => {
  document.documentElement.classList.remove("roamly-printing");
});

describe("PDF report", () => {
  it("prints every part of the results in the original language", async () => {
    const { calls } = serve();
    const { print, printed } = stubPrint();
    await openResults();
    const titleBefore = document.title;

    await download(print);

    const { report, printing, title } = printed[0]!;
    expect(printing).toBe(true);
    expect(title).toBe(`Roamly report – Porto – ${RUN_ID}`);
    const page = within(report);
    expect(page.getByRole("heading", { level: 1 })).toHaveTextContent("Verification report: Porto, Portugal");
    expect(report).toHaveTextContent(`Run ${RUN_ID} · Official websites visited on 7 December 2026`);
    expect(page.getByText("Explanations and official evidence are shown in their original language.")).toBeTruthy();
    expect(page.getByRole("heading", { level: 2, name: "1 detail needs correction" })).toBeTruthy();
    expect(page.getByRole("row", { name: "Needs Correction 1" })).toBeTruthy();
    expect(page.getByRole("row", { name: "Details checked 5" })).toBeTruthy();

    // The guide, character for character (numbers are added by print CSS only).
    expect(page.getByTestId("print-guide").textContent).toBe(GUIDE_TEXT);

    // Every claim, the unhighlighted one too, most actionable first.
    const claims = page.getAllByTestId("print-claim");
    expect(claims.map((c) => c.querySelector("h3")!.textContent)).toEqual([
      "2. Livraria Lello · Reservations",
      "3. Livraria Lello tours · Reservations",
      "4. Majestic Café · Closures",
      "5. Torre dos Clérigos · Opening hours",
      "1. Livraria Lello · Opening hours",
    ]);
    const correction = within(claims[0]!);
    expect(correction.getByText("Needs Correction")).toBeTruthy();
    expect(correction.getByText("Book tickets online.")).toBeTruthy();
    expect(correction.getByText("The website says tickets are sold at the door. <script>alert(1)</script>")).toBeTruthy();
    expect(correction.getByText("Bilhetes à venda na <b>porta</b>.")).toBeTruthy();
    expect(within(claims[2]!).getByText(/^Not verified: the place was not confirmed/)).toBeTruthy();
    expect(within(claims[3]!).getByText("The check could not be completed. Try again later.")).toBeTruthy();
    expect(report.querySelector("script, b")).toBeNull();
    expect(report).not.toHaveTextContent("AI translation (");

    // Only safe links, shown in full so they can be read on paper.
    const links = page.getAllByRole("link");
    expect(links.length).toBeGreaterThan(0);
    for (const link of links) {
      expect(link.getAttribute("href")).toMatch(/^https:\/\//);
      expect(link).toHaveTextContent(link.getAttribute("href")!);
    }
    expect(report.querySelector('a[href^="javascript"]')).toBeNull();
    expect(report).toHaveTextContent(/AI translations are for reference only; the original official text is authoritative\./);
    expect(report).toHaveTextContent(/Opening hours, prices, and rules can change/);

    // After printing the page is as before, and nothing was translated for the PDF.
    await waitFor(() => expect(screen.queryByTestId("print-report")).not.toBeInTheDocument());
    expect(document.documentElement).not.toHaveClass("roamly-printing");
    expect(document.title).toBe(titleBefore);
    expect(calls.some((c) => c.url.endsWith("/translations"))).toBe(false);
  });

  it("prints the loaded translations next to every original", async () => {
    const { calls } = serve();
    const { print, printed } = stubPrint();
    await openResults();
    fireEvent.change(picker(), { target: { value: "zh-Hans" } });
    await screen.findByText("网站说门票在门口出售。<script>alert(1)</script>");

    await download(print);

    const report = printed[0]!.report;
    expect(report).toHaveTextContent("AI translations into 简体中文, for reference only");
    const claims = within(report).getAllByTestId("print-claim");
    const correction = within(claims[0]!);
    expect(correction.getByText("网站说门票在门口出售。<script>alert(1)</script>")).toHaveAttribute("lang", "zh-Hans");
    expect(correction.getByText("The website says tickets are sold at the door. <script>alert(1)</script>")).toBeTruthy();
    expect(correction.getByText("Bilhetes à venda na <b>porta</b>.")).toBeTruthy();
    expect(correction.getByText("门票在<b>门口</b>出售。")).toHaveAttribute("lang", "zh-Hans");
    // An excerpt without a translation says so; it is never passed off as translated.
    expect(correction.getByText("Visitas guiadas disponíveis.")).toBeTruthy();
    expect(correction.getByText("No AI translation available; the original is shown.")).toBeTruthy();
    expect(within(report).getByTestId("print-guide").textContent).toBe(GUIDE_TEXT);
    // The PDF used the translations already loaded: one request, made by the picker.
    expect(calls.filter((c) => c.url.endsWith("/translations"))).toHaveLength(1);
  });

  it("explains a translated PDF that isn't ready and offers the original", async () => {
    const reply = deferred<Response>();
    serve({ translate: () => reply.promise });
    const { print, printed } = stubPrint();
    await openResults();
    fireEvent.change(picker(), { target: { value: "ja" } });

    fireEvent.click(downloadButton());

    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The 日本語 PDF isn't ready yet: the translations are still loading.");
    expect(print).not.toHaveBeenCalled();

    fireEvent.click(within(alert).getByRole("button", { name: "Download the original-language PDF" }));
    await waitFor(() => expect(print).toHaveBeenCalledTimes(1));
    expect(printed[0]!.report).toHaveTextContent("shown in their original language");
    expect(printed[0]!.report).not.toHaveTextContent("AI translation (");
    await act(async () => reply.resolve(json(200, { ...ZH, language: "ja", items: [] })));
  });

  it("explains a translated PDF that can't be made when translation failed", async () => {
    serve({ translate: () => apiError(502, "translation_failed", "The translation failed.") });
    const { print } = stubPrint();
    await openResults();
    fireEvent.change(picker(), { target: { value: "fr" } });
    await screen.findAllByText(/Translation unavailable right now\./);

    fireEvent.click(downloadButton());

    expect(screen.getByRole("alert")).toHaveTextContent(
      "The Français PDF isn't available because the translations couldn't be loaded.",
    );
    expect(print).not.toHaveBeenCalled();
    // Choosing another language clears the note.
    fireEvent.change(picker(), { target: { value: "original" } });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    await download(print);
  });

  it("keeps Chinese, Japanese, and emoji text exactly", async () => {
    const guide = "東京ガイド 🗼\n\n浅草寺は毎日6時に開門します。\n中文：每天开放。\n";
    const excerpt = "浅草寺は毎日6時に開門します。";
    const results = resultsResponse({
      guide_text: guide,
      claims: [
        claimResult({
          original_excerpt: excerpt,
          place_name: "浅草寺",
          evidence: [
            {
              evidence_id: "ev-1",
              excerpt: "本堂 6:00〜17:00（10月〜3月は6:30〜）",
              source_url: "https://www.senso-ji.jp/about/",
              retrieved_at: "2026-12-07T10:20:00Z",
              cited: true,
            },
          ],
          checked_url: "https://www.senso-ji.jp/about/",
        }),
      ],
      segments: segmentsOf([
        ["東京ガイド 🗼\n\n", []],
        [excerpt, ["claim-1"]],
        ["\n中文：每天开放。\n", []],
      ]),
    });
    serve({ results });
    const { print, printed } = stubPrint();
    await openResults();

    await download(print);

    const report = within(printed[0]!.report);
    expect(report.getByTestId("print-guide").textContent).toBe(guide);
    expect(report.getByText("本堂 6:00〜17:00（10月〜3月は6:30〜）")).toBeTruthy();
    expect(report.getAllByRole("link", { name: "https://www.senso-ji.jp/about/" }).length).toBeGreaterThan(0);
  });

  it("prints a long guide in full", async () => {
    const paragraphs = Array.from({ length: 300 }, (_, n) => `Day ${n + 1}: a long walk past the old market and the river. `.repeat(2));
    const guide = paragraphs.join("\n\n");
    expect(guide.length).toBeGreaterThan(29_000);
    const excerpt = paragraphs[150]!.trim();
    const start = guide.indexOf(excerpt);
    const results = resultsResponse({
      guide_text: guide,
      claims: [claimResult({ original_excerpt: excerpt })],
      segments: segmentsOf([
        [guide.slice(0, start), []],
        [excerpt, ["claim-1"]],
        [guide.slice(start + excerpt.length), []],
      ]),
    });
    serve({ results });
    const { print, printed } = stubPrint();
    await openResults();

    await download(print);

    expect(within(printed[0]!.report).getByTestId("print-guide").textContent).toBe(guide);
  });

  it("marks the blocks that the A4 print styles keep together", async () => {
    // The page size and break rules live in index.css (@media print), which tests can't
    // load; they target these classes and elements, checked here.
    serve();
    const { print, printed } = stubPrint();
    await openResults();

    await download(print);

    const report = printed[0]!.report;
    expect(report).toHaveClass("print-report");
    for (const claim of within(report).getAllByTestId("print-claim")) {
      expect(claim).toHaveClass("pr-claim");
      // Heading, outcome, and quoted text form one unbreakable block.
      const head = claim.firstElementChild!;
      expect(head).toHaveClass("pr-keep");
      expect(head.querySelector("h3")).not.toBeNull();
      // Each evidence excerpt is a list item (kept whole).
      for (const item of claim.querySelectorAll("ul > li")) expect(item.tagName).toBe("LI");
    }
    expect(report.querySelector("header")).toHaveClass("pr-keep");
    expect(report.querySelector("footer")).toHaveClass("pr-keep");
  });

  it("explains when the browser can't print", async () => {
    serve();
    vi.stubGlobal("print", () => {
      throw new Error("blocked");
    });
    await openResults();

    fireEvent.click(downloadButton());

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Your browser couldn't open the print dialog. Use its Print command and choose “Save as PDF”.",
    );
    expect(screen.queryByTestId("print-report")).not.toBeInTheDocument();
    expect(downloadButton()).toBeEnabled();
    expect(document.documentElement).not.toHaveClass("roamly-printing");
  });

  it("shows that the PDF is being prepared", async () => {
    serve();
    const pending: (() => void)[] = [];
    vi.stubGlobal("print", () => pending.push(() => window.dispatchEvent(new Event("afterprint"))));
    await openResults();

    fireEvent.click(downloadButton());

    expect(downloadButton()).toHaveTextContent("Preparing PDF…");
    expect(downloadButton()).toBeDisabled();
    await waitFor(() => expect(pending).toHaveLength(1));
    await act(async () => pending[0]!());
    expect(downloadButton()).toHaveTextContent("Download PDF");
  });
});
