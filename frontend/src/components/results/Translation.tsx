// Reading results in another language. One shared state (a context) drives every
// language picker on the page, so changing it anywhere changes it everywhere.
// Translations are AI-generated and shown as plain text next to the originals, which
// always stay available.

import { createContext, useContext, useId, useState } from "react";

import type { LanguageCode } from "../../api/types";
import type { ReadingLanguage, Translations } from "../../hooks/useTranslations";
import { Spinner } from "../ui";

export const LANGUAGE_OPTIONS: { value: ReadingLanguage; label: string }[] = [
  { value: "original", label: "Original" },
  { value: "en", label: "English" },
  { value: "zh-Hans", label: "简体中文" },
  { value: "es", label: "Español" },
  { value: "fr", label: "Français" },
  { value: "de", label: "Deutsch" },
  { value: "ja", label: "日本語" },
];

/** BCP 47 tags for the `lang` attribute of translated text. */
const LANG_ATTRIBUTE: Record<LanguageCode, string> = {
  en: "en",
  "zh-Hans": "zh-Hans",
  es: "es",
  fr: "fr",
  de: "de",
  ja: "ja",
};

export function languageLabel(language: ReadingLanguage): string {
  return LANGUAGE_OPTIONS.find((o) => o.value === language)?.label ?? language;
}

const TranslationContext = createContext<Translations | null>(null);

export const TranslationProvider = TranslationContext.Provider;

/** The page's translations; a no-op "original" outside a provider. */
export function useReading(): Translations {
  return (
    useContext(TranslationContext) ?? {
      language: "original",
      setLanguage: () => {},
      load: { kind: "off" },
      retry: () => {},
      translated: () => null,
      unavailable: () => false,
    }
  );
}

/** A compact "Read results in" select, with a quiet loading or error state beside it. */
export function LanguagePicker({ label = "Read results in", className = "" }: { label?: string; className?: string }) {
  const reading = useReading();
  const id = useId();
  return (
    <div className={`flex flex-wrap items-center gap-x-2 gap-y-1 text-sm ${className}`}>
      <label htmlFor={id} className="text-ink-muted">
        {label}
      </label>
      {/* The native arrow sits against the rounded edge, so it is replaced by our own
          chevron inside the pill (the select keeps its native behaviour). */}
      <span className="relative inline-flex">
        <select
          id={id}
          value={reading.language}
          onChange={(event) => reading.setLanguage(event.target.value as ReadingLanguage)}
          className="appearance-none rounded-full border border-line-strong/60 bg-oat-field py-1 pr-8 pl-3 font-medium text-ink hover:bg-white/60 focus:border-accent"
        >
          {LANGUAGE_OPTIONS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
        <svg
          aria-hidden="true"
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="pointer-events-none absolute top-1/2 right-3 size-3.5 -translate-y-1/2 text-ink-muted"
        >
          <path d="M4 6l4 4 4-4" />
        </svg>
      </span>
      <TranslationStatus />
    </div>
  );
}

function TranslationStatus() {
  const { load, retry } = useReading();
  if (load.kind === "loading") {
    return (
      <span role="status" className="inline-flex items-center gap-1.5 text-ink-muted">
        <Spinner className="size-3.5" />
        Translating…
      </span>
    );
  }
  if (load.kind === "error") {
    return (
      <span role="status" className="text-ink-muted">
        {load.message}{" "}
        <button type="button" onClick={retry} className="font-semibold text-accent-strong underline underline-offset-2">
          Try again
        </button>
      </span>
    );
  }
  return null;
}

/**
 * A Roamly text (explanation or reason): the translation when there is one, labelled as
 * AI-made, with the original one click away.
 */
export function ReadableText({ id, original }: { id: string; original: string }) {
  const reading = useReading();
  const [showOriginal, setShowOriginal] = useState(false);
  const translation = reading.translated(id);
  if (translation === null || reading.language === "original") {
    return <p className="leading-relaxed whitespace-pre-line">{original}</p>;
  }
  return (
    <div>
      <p lang={LANG_ATTRIBUTE[reading.language]} className="leading-relaxed whitespace-pre-line">
        {translation}
      </p>
      <p className="mt-1.5 flex flex-wrap items-center gap-x-2 text-xs text-ink-muted">
        <AiTag />
        <button
          type="button"
          aria-expanded={showOriginal}
          onClick={() => setShowOriginal((v) => !v)}
          className="font-semibold text-accent-strong underline underline-offset-2"
        >
          {showOriginal ? "Hide original" : "Show original"}
        </button>
      </p>
      {showOriginal && (
        <p className="mt-2 border-l-2 border-line-strong/50 pl-3 text-sm leading-relaxed whitespace-pre-line text-ink-muted">
          {original}
        </p>
      )}
    </div>
  );
}

/** The translation of an official excerpt, shown under the original (never instead of it). */
export function EvidenceTranslation({ id }: { id: string }) {
  const reading = useReading();
  if (reading.language === "original") return null;
  const translation = reading.translated(id);
  if (translation !== null) {
    return (
      <div className="mt-2 rounded-lg border border-dashed border-line-strong/50 bg-white/40 px-3 py-2">
        <p className="mb-1 text-xs text-ink-muted">
          <AiTag /> · {languageLabel(reading.language)}
        </p>
        <p lang={LANG_ATTRIBUTE[reading.language as LanguageCode]} className="text-[0.95rem] leading-relaxed break-words whitespace-pre-line">
          {translation}
        </p>
      </div>
    );
  }
  if (reading.unavailable(id)) {
    return <p className="mt-2 text-xs text-ink-muted">No translation is available for this excerpt.</p>;
  }
  return null;
}

function AiTag() {
  return (
    <span className="inline-flex items-center rounded-full bg-ink/8 px-2 py-0.5 text-[0.7rem] font-semibold tracking-wide text-ink-muted uppercase">
      AI translation
    </span>
  );
}
