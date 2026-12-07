import type { ReactNode } from "react";
import { Link, useLocation } from "react-router";

export function Layout({ children }: { children: ReactNode }) {
  // The homepage opens with a full-bleed photograph: the header floats over it, and the
  // page manages its own width. Other pages sit on plain forest green.
  const home = useLocation().pathname === "/";

  return (
    <div className="flex min-h-dvh flex-col overflow-x-clip">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-10 focus:rounded-full focus:bg-oat focus:px-4 focus:py-2"
      >
        Skip to content
      </a>
      <header className={home ? "absolute inset-x-0 top-0 z-10" : "border-b border-forest-line"}>
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <Link
            to="/"
            className="flex items-center gap-2 rounded-md text-white no-underline focus-visible:outline-white"
          >
            <Mark />
            <span className="font-display text-2xl font-semibold tracking-tight">Roamly</span>
          </Link>
          <p className={`hidden text-sm sm:block ${home ? "text-white/85" : "text-mist"}`}>
            Travel guides, checked at the source
          </p>
        </div>
      </header>
      <main
        id="main"
        className={home ? "flex-1" : "mx-auto w-full max-w-6xl flex-1 px-4 py-10 sm:px-6 sm:py-14"}
      >
        {children}
      </main>
      <footer className="border-t border-forest-line bg-forest">
        <p className="mx-auto max-w-3xl px-4 py-6 text-center text-sm text-mist sm:px-6">
          Roamly compares travel details with official websites. Information can change, so
          confirm anything important before you travel.
        </p>
      </footer>
    </div>
  );
}

/** The Roamly mark: a simple compass in the accent colour (decorative). */
function Mark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 32 32" className="size-7">
      <circle cx="16" cy="16" r="15" className="fill-accent" />
      <path d="M16 7l3.2 9L16 25l-3.2-9z" fill="#fffdf9" />
      <circle cx="16" cy="16" r="1.8" className="fill-accent" />
    </svg>
  );
}
