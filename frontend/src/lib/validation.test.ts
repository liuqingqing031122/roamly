import { describe, expect, it } from "vitest";

import { countChars, validateRun } from "./validation";

describe("form validation", () => {
  it("counts code points like the backend", () => {
    expect(countChars("café")).toBe(4);
    expect(countChars("🙂🙂")).toBe(2); // two UTF-16 pairs, two characters
    expect(countChars("a\r\nb")).toBe(3);
  });

  it("requires both fields", () => {
    expect(validateRun("  ", "\n \t")).toEqual({
      destination: "Enter a destination, for example Porto, Portugal.",
      guide: "Paste the travel guide you'd like to check.",
    });
  });

  it("accepts the limits and refuses one more character", () => {
    expect(validateRun("P".repeat(200), "g".repeat(30_000))).toEqual({});

    const errors = validateRun("P".repeat(201), "g".repeat(30_001));

    expect(errors.destination).toMatch(/200 characters or fewer/);
    expect(errors.guide).toBe(
      "Your guide is 30,001 characters long. Shorten it to 30,000 characters or fewer.",
    );
  });

  it("refuses control characters but allows tabs and line breaks in guides", () => {
    expect(validateRun("Porto", "Day 1:\tLello\r\nDay 2")).toEqual({});
    expect(validateRun("Porto", "Lello\u0007").guide).toMatch(/control characters/);
    expect(validateRun("Por\u0000to", "Guide").destination).toMatch(/single line/);
  });
});
