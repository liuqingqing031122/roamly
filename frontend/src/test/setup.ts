import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

afterEach(() => {
  cleanup();
  try {
    window.localStorage.clear(); // e.g. the remembered reading language
  } catch {
    // Not available: nothing to clear.
  }
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
