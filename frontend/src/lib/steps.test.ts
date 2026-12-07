import { describe, expect, it } from "vitest";

import type { RunPhase, RunStatus } from "../api/types";
import { isActive, placeName, stepGroups } from "./steps";

function states(status: RunStatus, phase: RunPhase, step: number | null): string[] {
  return stepGroups({ status, phase, step }).flatMap((group) => group.steps.map((s) => s.state));
}

describe("step states", () => {
  it("marks the current preparation step", () => {
    expect(states("preparing", "prepare", null)).toEqual(Array(7).fill("pending"));
    expect(states("preparing", "prepare", 1)).toEqual(["current", ...Array(6).fill("pending")]);
    expect(states("preparing", "prepare", 2)).toEqual([
      "done",
      "current",
      ...Array(5).fill("pending"),
    ]);
  });

  it("waits for the person at the place review", () => {
    expect(states("needs_confirmation", "prepare", 2)).toEqual([
      "done",
      "done",
      "waiting",
      ...Array(4).fill("pending"),
    ]);
  });

  it("completes preparation when the places are ready", () => {
    expect(states("ready_to_verify", "prepare", 2)).toEqual([
      ...Array(3).fill("done"),
      ...Array(4).fill("pending"),
    ]);
  });

  it("keeps preparation done while verification reuses steps 1-3", () => {
    expect(states("verifying", "verify", 2)).toEqual([
      ...Array(3).fill("done"),
      ...Array(4).fill("pending"),
    ]);
    expect(states("verifying", "verify", 5)).toEqual([
      ...Array(4).fill("done"),
      "current",
      "pending",
      "pending",
    ]);
  });

  it("marks every step done when completed", () => {
    expect(states("completed", "verify", 7)).toEqual(Array(7).fill("done"));
  });

  it("marks the step where a run stopped", () => {
    expect(states("failed", "prepare", 2)).toEqual(["done", "stopped", ...Array(5).fill("pending")]);
    expect(states("interrupted", "prepare", null)).toEqual(Array(7).fill("pending"));
    expect(states("failed", "verify", 4)).toEqual([
      ...Array(3).fill("done"),
      "stopped",
      ...Array(3).fill("pending"),
    ]);
  });

  it("polls only while the backend works", () => {
    const active = (["preparing", "verifying"] as const).map(isActive);
    const stable = (
      ["needs_confirmation", "ready_to_verify", "completed", "failed", "interrupted"] as const
    ).map(isActive);

    expect(active).toEqual([true, true]);
    expect(stable).toEqual([false, false, false, false, false]);
  });

  it("shortens the destination to its first part", () => {
    expect(placeName("Porto, Portugal")).toBe("Porto");
    expect(placeName("Lisbon")).toBe("Lisbon");
    expect(placeName(", Portugal")).toBe(", Portugal");
  });
});
