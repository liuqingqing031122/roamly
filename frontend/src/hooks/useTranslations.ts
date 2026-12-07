// The reader's language for a run's results, and the translations for it.
//
// "original" (the default) shows everything as it is and makes no request. Another
// language asks the server once per run and language; answers are kept in memory, so
// switching back and forth makes no new request. A newer choice aborts an older
// request, so a late answer never replaces the one for the current language. A failure
// only means the originals are shown.

import { useCallback, useEffect, useState } from "react";

import { isAbort } from "../api/client";
import { translateResults } from "../api/runs";
import { TRANSLATION_LANGUAGES, type LanguageCode, type TranslationItemView } from "../api/types";
import { translationErrorMessage } from "../lib/messages";

export type ReadingLanguage = "original" | LanguageCode;

export type TranslationLoad =
  | { kind: "off" }
  | { kind: "loading" }
  | { kind: "ready"; items: Map<string, TranslationItemView> }
  | { kind: "error"; message: string };

const STORAGE_KEY = "roamly.readingLanguage";

function storedLanguage(): ReadingLanguage {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY);
    return value && (TRANSLATION_LANGUAGES as readonly string[]).includes(value)
      ? (value as LanguageCode)
      : "original";
  } catch {
    return "original";
  }
}

function storeLanguage(language: ReadingLanguage): void {
  try {
    if (language === "original") window.localStorage.removeItem(STORAGE_KEY);
    else window.localStorage.setItem(STORAGE_KEY, language);
  } catch {
    // A convenience only.
  }
}

export interface Translations {
  language: ReadingLanguage;
  setLanguage: (language: ReadingLanguage) => void;
  load: TranslationLoad;
  retry: () => void;
  /** The translation of a shown text, when there is one to show. */
  translated: (id: string) => string | null;
  /** Whether a text was sent but has no usable translation. */
  unavailable: (id: string) => boolean;
}

type Answer = { items: Map<string, TranslationItemView> } | { error: string };

export function useTranslations(runId: string): Translations {
  const [language, setLanguageState] = useState<ReadingLanguage>(storedLanguage);
  // One answer per language, kept for the life of the page (switching back is free).
  const [answers, setAnswers] = useState<Partial<Record<LanguageCode, Answer>>>({});
  const answered = language !== "original" && answers[language] !== undefined;

  useEffect(() => {
    if (language === "original" || answered) return;
    const controller = new AbortController();
    translateResults(runId, language, controller.signal).then(
      (response) => {
        if (response.language !== language) return;
        const items = new Map(response.items.map((item) => [item.id, item]));
        setAnswers((current) => ({ ...current, [language]: { items } }));
      },
      (error: unknown) => {
        if (isAbort(error)) return;
        const message = translationErrorMessage(error);
        setAnswers((current) => ({ ...current, [language]: { error: message } }));
      },
    );
    return () => controller.abort();
  }, [runId, language, answered]);

  const setLanguage = useCallback((next: ReadingLanguage) => {
    storeLanguage(next);
    setLanguageState(next);
  }, []);

  // Forget a failed answer, so it is asked for again.
  const retry = useCallback(() => {
    if (language === "original") return;
    setAnswers((current) => {
      const next = { ...current };
      delete next[language];
      return next;
    });
  }, [language]);

  const answer = language === "original" ? undefined : answers[language];
  const load: TranslationLoad =
    language === "original"
      ? { kind: "off" }
      : answer === undefined
        ? { kind: "loading" }
        : "error" in answer
          ? { kind: "error", message: answer.error }
          : { kind: "ready", items: answer.items };

  const item = (id: string) => (load.kind === "ready" ? load.items.get(id) : undefined);

  return {
    language,
    setLanguage,
    load,
    retry,
    translated: (id) => {
      const found = item(id);
      return found?.status === "translated" ? found.text : null;
    },
    unavailable: (id) => item(id)?.status === "unavailable",
  };
}
