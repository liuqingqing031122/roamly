# MCP demo checklist (Claude Desktop)

A manual check of the Roamly MCP server in Claude Desktop. Part A costs nothing. Part B
starts a real run and **makes paid DeepSeek calls**; do it only when you mean to.

Setup is described in the README ([MCP server](../README.md#mcp-server-claude-desktop)).
The automated, offline equivalent is `uv run pytest tests/test_mcp_*.py` in `backend/`.

## Before you start

- [ ] `backend/`: `uv sync --extra mcp` has run once.
- [ ] `claude_desktop_config.json` has the `roamly` entry with the absolute `uv` path, the
      absolute `backend` directory, and only `ROAMLY_API_URL` in `env` (no API key).
- [ ] Claude Desktop was restarted after editing the configuration.

## Part A: no-cost checks

None of these steps calls an LLM, Nominatim, or a website.

1. **Tools are discovered.** With Docker not yet running, open a new chat and the tools
   menu. Expect a `roamly` server with six tools: `start_verification`,
   `get_verification_status`, `search_place`, `confirm_places`, `continue_verification`,
   `get_verification_result`. (The server starts without the API.)
2. **Backend unavailable.** Ask: "Check the status of Roamly run 20260101-000000-abcdef."
   Approve `get_verification_status`. Expect an error starting with `api_unreachable`
   that says to start Docker.
3. **Start the API.** `docker compose up --build -d` from the repository root; open
   http://127.0.0.1:8080 to confirm it runs.
4. **Unknown run.** Repeat step 2. Expect `run_not_found` (the API answered; nothing ran).
5. **Malformed run id.** Ask for the status of run `../../etc`. Expect an error before
   any request (`invalid_run_id` or an argument validation error).
6. **Optional: not configured.** Only if the API's `.env` has an empty
   `ROAMLY_LLM_API_KEY`: ask Claude to start a verification of any short text. Expect
   `not_configured … Nothing was run.` With a real key in `.env`, skip this step: it
   would start a paid run.
7. **Logs.** `~/Library/Logs/Claude/mcp-server-roamly.log` (macOS) shows only
   diagnostics, never a key or a guide text.

## Part B: a real run (paid DeepSeek calls)

Cost grows with the number of claims and pages. Use a short guide with one or two
claims. Repeating the same guide later reuses the caches in the `roamly-data` volume,
so a second identical run makes few or no new calls.

8. **Start.** Paste a short guide and ask Claude to check it, for example:

   > Check this Porto guide with Roamly, destination "Porto, Portugal":
   > "Clérigos Tower is open every day from 9am to 7pm. Tickets can only be bought online."

   Claude should ask before calling `start_verification` (**paid**: claim extraction,
   plus Nominatim searches). Expect a `run_id`, a `web_url`, and a status.
9. **Status and polling.** Ask Claude to check the status until it is no longer
   `preparing`. Expect `needs_confirmation` or `ready_to_verify`, with a `next_step`.
10. **Place confirmation (if needed).** For `needs_confirmation`, Claude must list each
    place in `places_to_confirm` with its candidates and **ask you** to choose or skip.
    Check that Claude does not pick a candidate by itself. Optionally ask it to
    `search_place` under another name (Nominatim, no LLM). Give your decision; Claude
    calls `confirm_places` with exactly that. You can also review the same places at
    `web_url` in the browser instead.
11. **Verify.** Claude should ask before `continue_verification` (**paid**: website
    fetches and several LLM calls). Poll the status until `completed`.
12. **Results.** Ask for the results. `get_verification_result` (no cost) returns each
    claim's outcome, explanation, verbatim evidence quotes, and source URLs.

## Checking that citations and evidence are preserved (no cost)

- [ ] Open `web_url`: each claim's outcome, explanation, and evidence match Claude's
      summary.
- [ ] Ask for `format: "report"` and compare with "Download Markdown report (for developers)" at `web_url`: the
      Markdown is identical.
- [ ] Every Supported or Contradicted claim has at least one quote marked `cited` with a
      `source_url`; open the URL and find the quote on the page (it may be in Portuguese).
- [ ] Claude presents Unable to Verify as "not enough evidence", not as false.

## If something goes wrong

| Symptom | Meaning and fix |
| --- | --- |
| No `roamly` tools in Claude Desktop | Check the config JSON, the absolute `uv` path, and the `--directory` path; read the MCP log; restart Claude Desktop. |
| `api_unreachable` / `api_timeout` | Docker is not running, or `ROAMLY_API_URL` points elsewhere: `docker compose up -d`, then `docker compose ps`. |
| `not_configured` | The API's `.env` lacks `ROAMLY_LLM_API_KEY` or `ROAMLY_NOMINATIM_USER_AGENT`; fill it in and `docker compose up -d` again. Nothing was run. |
| `failed` with a step error | Read `error`; after fixing the cause, `continue_verification` resumes (may make paid calls). |
| `interrupted` | The API restarted during a phase; `continue_verification` resumes. |
| `unknown_candidate`, `incomplete_confirmation` | The decisions did not match the listed candidates; ask Claude to show the places again and decide each one. |
| `roamly-mcp: ROAMLY_API_URL …` in the log | The URL is not a plain loopback `http` address; use `http://127.0.0.1:8080`. |
