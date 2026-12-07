import { fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { apiError, deferred, json, mockFetch, RUN_ID, runStatus } from "../test/api";
import { renderApp } from "../test/render";

function fields() {
  return {
    destination: screen.getByLabelText("Destination"),
    guide: screen.getByLabelText("Travel guide"),
    submit: screen.getByRole("button", { name: /Analyse My Guide|Starting your check/ }),
  };
}

async function fillIn(destination: string, guide: string) {
  const user = userEvent.setup();
  const { destination: place, guide: text } = fields();
  await user.type(place, destination);
  // Pasting a guide is the usual way in, and much faster than typing it.
  text.focus();
  await user.paste(guide);
  return user;
}

describe("Input page", () => {
  it("shows the headline and the form", () => {
    mockFetch(() => json(500, {}));
    renderApp("/");

    expect(
      screen.getByRole("heading", { level: 1, name: "Travel plans, checked against official sources." }),
    ).toBeInTheDocument();
    expect(screen.getByText("0 / 30,000 characters")).toBeInTheDocument();
  });

  it("links the hero call to action to the form", () => {
    mockFetch(() => json(500, {}));
    renderApp("/");

    const cta = screen.getByRole("link", { name: "Check My Travel Guide" });

    expect(cta).toHaveAttribute("href", "#check");
    expect(document.getElementById("check")).toContainElement(fields().destination);
  });

  it("validates the form without sending anything", async () => {
    const { fetchMock } = mockFetch(() => json(202, {}));
    renderApp("/");
    const user = userEvent.setup();

    await user.click(fields().submit);

    const { destination, guide } = fields();
    expect(destination).toHaveAccessibleDescription(/Enter a destination/);
    expect(destination).toHaveAttribute("aria-invalid", "true");
    expect(guide).toHaveAccessibleDescription(/Paste the travel guide/);
    expect(destination).toHaveFocus();
    expect(fetchMock).not.toHaveBeenCalled();

    // Errors follow the fields once the person starts fixing them.
    await user.type(destination, "Porto");
    expect(destination).not.toHaveAttribute("aria-invalid");
    expect(guide).toHaveAttribute("aria-invalid", "true");
  });

  it("refuses a guide over the limit and focuses it", async () => {
    const { fetchMock } = mockFetch(() => json(202, {}));
    renderApp("/");
    const user = userEvent.setup();
    await user.type(fields().destination, "Porto, Portugal");
    fireEvent.change(fields().guide, { target: { value: "a".repeat(30_001) } });

    expect(screen.getByText("30,001 / 30,000 characters")).toBeInTheDocument();
    await user.click(fields().submit);

    expect(fields().guide).toHaveFocus();
    expect(fields().guide).toHaveAccessibleDescription(/30,001 characters long/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("creates a run and opens its progress page", async () => {
    const { calls } = mockFetch((call) =>
      call.method === "POST"
        ? json(202, { run_id: RUN_ID, status: "preparing" })
        : json(200, runStatus({ status: "needs_confirmation", step: 2 })),
    );
    renderApp("/");
    const user = await fillIn("  Porto, Portugal ", "Day 1: Livraria Lello opens at 9am.");

    await user.click(fields().submit);

    expect(await screen.findByTestId("location")).toHaveTextContent(`/runs/${RUN_ID}`);
    expect(calls[0]).toEqual({
      url: "/api/runs",
      method: "POST",
      body: { destination: "Porto, Portugal", guide_text: "Day 1: Livraria Lello opens at 9am." },
    });
    expect(
      await screen.findByRole("heading", { name: "Your Porto guide needs a quick review" }),
    ).toBeInTheDocument();
  });

  it("sends only one request while a run is being created", async () => {
    const reply = deferred<Response>();
    const { fetchMock } = mockFetch((call) =>
      call.method === "POST" ? reply.promise : json(200, runStatus()),
    );
    renderApp("/");
    const user = await fillIn("Porto", "Guide text");

    await user.click(fields().submit);
    const busy = screen.getByRole("button", { name: /Starting your check/ });
    expect(busy).toBeDisabled();
    expect(busy).toHaveAttribute("aria-busy", "true");
    fireEvent.submit(busy.closest("form")!);
    fireEvent.submit(busy.closest("form")!);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    reply.resolve(json(202, { run_id: RUN_ID, status: "preparing" }));
    expect(await screen.findByTestId("location")).toHaveTextContent(`/runs/${RUN_ID}`);
  });

  it("shows a friendly message for an API error, never the server's text", async () => {
    mockFetch(() =>
      apiError(503, "not_configured", "The server is not configured: ROAMLY_LLM_API_KEY is not set."),
    );
    renderApp("/");
    const user = await fillIn("Porto", "Guide text");

    await user.click(fields().submit);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The Roamly server isn't fully set up yet");
    expect(document.body).not.toHaveTextContent("ROAMLY_LLM_API_KEY");
    // The person can try again.
    expect(fields().submit).toBeEnabled();
    expect(screen.getByTestId("location")).toHaveTextContent(/^\/$/);
  });

  it("explains a network failure", async () => {
    mockFetch(() => Promise.reject(new TypeError("Failed to fetch")));
    renderApp("/");
    const user = await fillIn("Porto", "Guide text");

    await user.click(fields().submit);

    expect(await screen.findByRole("alert")).toHaveTextContent("We couldn't reach Roamly");
  });

  it("explains a request the server refused", async () => {
    mockFetch(() => apiError(422, "invalid_request", "guide_text: Value error, x"));
    renderApp("/");
    const user = await fillIn("Porto", "Guide text");

    await user.click(fields().submit);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Some details weren't accepted");
    expect(alert).not.toHaveTextContent("guide_text");
  });
});
