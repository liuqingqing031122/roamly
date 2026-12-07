// "Download PDF": prints the report (PrintReport) through the browser, which saves it
// as a PDF. A translated report is offered only when the chosen language's
// translations have loaded; otherwise the page says so and offers the original-language
// report instead, so untranslated text is never passed off as translated.

import { useCallback, useEffect, useState } from "react";

import type { ReadingLanguage } from "../../hooks/useTranslations";
import { languageLabel, useReading } from "./Translation";

const PRINTING_CLASS = "roamly-printing";

export type PrintRequest = { language: ReadingLanguage } | null;

/**
 * The print in progress. While `request` is set, the report is mounted; once it is,
 * the print dialog opens, and the report is removed again after printing.
 */
export function usePrint(title: string) {
  const [request, setRequest] = useState<PrintRequest>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!request) return;
    const root = document.documentElement;
    const previousTitle = document.title;
    root.classList.add(PRINTING_CLASS);
    document.title = title; // browsers suggest the title as the PDF file name
    const done = () => setRequest(null);
    window.addEventListener("afterprint", done);
    // Let the report render before the dialog opens.
    const timer = window.setTimeout(() => {
      try {
        if (typeof window.print !== "function") throw new Error("print unavailable");
        window.print();
      } catch {
        setError(
          "Your browser couldn't open the print dialog. Use its Print command and choose “Save as PDF”.",
        );
        setRequest(null);
      }
    }, 50);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("afterprint", done);
      root.classList.remove(PRINTING_CLASS);
      document.title = previousTitle;
    };
  }, [request, title]);

  const print = useCallback((language: ReadingLanguage) => {
    setError(null);
    setRequest({ language });
  }, []);

  return { request, print, error };
}

export function PdfExport({
  print,
  busy,
  error,
}: {
  print: (language: ReadingLanguage) => void;
  busy: boolean;
  error: string | null;
}) {
  const reading = useReading();
  const [notReadyFor, setNotReadyFor] = useState<ReadingLanguage | null>(null);
  const ready = reading.language === "original" || reading.load.kind === "ready";
  // The note is about the language it was shown for; a new choice starts afresh.
  const notReady = notReadyFor !== null && notReadyFor === reading.language && !ready;

  const download = () => {
    if (ready) {
      setNotReadyFor(null);
      print(reading.language);
    } else {
      setNotReadyFor(reading.language);
    }
  };

  return (
    <div className="space-y-2">
      <button
        type="button"
        onClick={download}
        disabled={busy}
        aria-busy={busy || undefined}
        className="inline-flex items-center gap-2 rounded-full border border-line-strong/60 bg-oat-field px-3.5 py-1 text-sm font-semibold text-ink hover:bg-white/60 disabled:cursor-wait disabled:opacity-70"
      >
        <DownloadIcon />
        {busy ? "Preparing PDF…" : "Download PDF"}
      </button>
      {notReady && (
        <div role="alert" className="max-w-xs rounded-xl border border-line bg-oat-field px-3 py-2 text-sm">
          <p>
            {reading.load.kind === "loading"
              ? `The ${languageLabel(reading.language)} PDF isn't ready yet: the translations are still loading.`
              : `The ${languageLabel(reading.language)} PDF isn't available because the translations couldn't be loaded.`}
          </p>
          <button
            type="button"
            onClick={() => {
              setNotReadyFor(null);
              print("original");
            }}
            className="mt-1 font-semibold text-accent-strong underline underline-offset-2"
          >
            Download the original-language PDF
          </button>
        </div>
      )}
      {error && (
        <p role="alert" className="max-w-xs text-sm text-danger">
          {error}
        </p>
      )}
    </div>
  );
}

function DownloadIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" className="size-3.5">
      <path d="M8 2.5v8M4.5 7.5 8 11l3.5-3.5M3 13.5h10" />
    </svg>
  );
}
