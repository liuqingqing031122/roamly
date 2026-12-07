// Shared building blocks of the Roamly design system. Pages compose these instead of
// styling buttons, cards, and messages one by one.

import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Link, type LinkProps } from "react-router";

function cx(...classes: (string | false | null | undefined)[]): string {
  return classes.filter(Boolean).join(" ");
}

// --- Card -------------------------------------------------------------------------

/** A plain oat card for content on the forest-green page. */
export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cx(
        "rounded-3xl border border-white/10 bg-oat p-6 shadow-[0_24px_48px_-28px_rgb(0_0_0/0.55)] sm:p-8",
        className,
      )}
    >
      {children}
    </div>
  );
}

// --- Buttons ----------------------------------------------------------------------

type Variant = "primary" | "secondary";

const BUTTON_BASE =
  "inline-flex min-h-11 items-center justify-center gap-2 rounded-full px-6 py-2.5 text-base font-semibold transition-colors disabled:cursor-not-allowed";

const BUTTON_VARIANTS: Record<Variant, string> = {
  primary: "bg-accent text-white hover:bg-accent-strong disabled:bg-accent/60",
  secondary:
    "border border-line-strong bg-oat-field text-ink hover:bg-white/60 disabled:text-ink-muted",
};

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  /** Shows a spinner and marks the button busy; it is also disabled. */
  busy?: boolean;
}

export function Button({
  variant = "primary",
  busy = false,
  disabled,
  className,
  children,
  type = "button",
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      className={cx(BUTTON_BASE, BUTTON_VARIANTS[variant], className)}
      {...props}
    >
      {busy && <Spinner className="size-4" />}
      {children}
    </button>
  );
}

export function ButtonLink({
  variant = "secondary",
  className,
  ...props
}: LinkProps & { variant?: Variant }) {
  return <Link className={cx(BUTTON_BASE, BUTTON_VARIANTS[variant], className)} {...props} />;
}

// --- Notices ----------------------------------------------------------------------

export type Tone = "info" | "success" | "attention" | "danger";

const TONES: Record<Tone, string> = {
  info: "border-line bg-oat-field",
  success: "border-accent/25 bg-accent-soft",
  attention: "border-attention/20 bg-attention-soft",
  danger: "border-danger/25 bg-danger-soft",
};

const TONE_TITLES: Record<Tone, string> = {
  info: "text-ink",
  success: "text-accent-strong",
  attention: "text-attention",
  danger: "text-danger",
};

interface NoticeProps {
  tone: Tone;
  title?: string;
  children?: ReactNode;
  /** "alert" for errors that need attention now, "status" for polite updates. */
  role?: "alert" | "status";
  className?: string;
}

export function Notice({ tone, title, children, role, className }: NoticeProps) {
  return (
    <div
      role={role}
      className={cx("rounded-2xl border px-4 py-3 text-ink sm:px-5 sm:py-4", TONES[tone], className)}
    >
      {title && <p className={cx("font-semibold", TONE_TITLES[tone])}>{title}</p>}
      {children && <div className={cx(title && "mt-1", "text-[0.95rem] leading-relaxed")}>{children}</div>}
    </div>
  );
}

// --- Spinner and helpers ----------------------------------------------------------

/** A decorative spinner; it only turns when the person allows motion. */
export function Spinner({ className }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 24 24"
      fill="none"
      className={cx("motion-safe:animate-spin", className)}
    >
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="3" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

export function VisuallyHidden({ children }: { children: ReactNode }) {
  return <span className="sr-only">{children}</span>;
}
