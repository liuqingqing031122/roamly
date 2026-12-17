# Roamly

[![CI](https://github.com/liuqingqing031122/roamly/actions/workflows/ci.yml/badge.svg)](https://github.com/liuqingqing031122/roamly/actions/workflows/ci.yml)

**Verify before you go. Adapt when plans change.**

Roamly is an in-development AI-powered travel intelligence assistant designed to help independent travellers check potentially outdated or inaccurate claims in travel guides. Its first milestone is an **evidence-grounded Travel Reality Checker**; later versions will assess itinerary feasibility and suggest minimal changes when plans are disrupted.

> **Status:** Planning / early development. Features described below are targets, not implemented capabilities.

## The problem

Travel recommendations often contain time-sensitive statements about opening hours, closures, and reservation requirements. A traveller may rely on an old post without knowing whether those details still apply. Roamly aims to turn such statements into checkable claims and provide transparent, source-linked assessments rather than unsupported answers.

## MVP: Travel Reality Checker

The intended workflow is:

1. **Import** a publicly accessible travel-guide URL or paste guide text. If a URL cannot be read, retain the link and request pasted content.
2. **Extract** named places and claims about opening hours, closures, and reservation requirements, preserving the exact source passage.
3. **Review** extracted claims. Roamly recommends up to three high-priority supported claims; users can edit place identification and change the selection before verification.
4. **Retrieve** relevant evidence, prioritising official venue information when available and recording source URLs and retrieval times.
5. **Verify** each selected claim against evidence and report **Supported**, **Contradicted**, **Potentially Outdated**, or **Unable to Verify**, with explanations and citations.

Verification is sensitive to the intended visit date. When no date is supplied, results concern general rules and must not imply a guarantee for a specific day.

## What makes this project interesting

- **Evidence-grounded verification:** distinguish the original claim, retrieved evidence, and the system's conclusion.
- **Uncertainty-aware output:** abstain when evidence is insufficient or a place cannot be identified confidently.
- **Human-in-the-loop review:** let users correct extracted claims and choose which ones to verify.
- **Measurable quality:** evaluate claim extraction, evidence relevance, verdict accuracy, citation support, latency, and cost.
- **Safe external-content handling:** treat retrieved pages as untrusted data, enforce URL-fetching safeguards, and avoid bypassing access restrictions.

## Roadmap

| Phase                            | Scope                                                                                           | Status      |
| -------------------------------- | ----------------------------------------------------------------------------------------------- | ----------- |
| **V1 — Reality Checker**         | Import, claim extraction, place resolution, evidence retrieval, verification report, evaluation | Planned     |
| **V1.5 — Itinerary Feasibility** | Check time, distance, opening-hour, and route constraints                                       | Future      |
| **V2 — Disruption Copilot**      | Suggest minimal itinerary changes after user-reported disruptions                               | Future      |
| **V3 — Proactive Monitoring**    | With permission, monitor relevant changes and propose updates                                   | Exploratory |

## Development approach

Roamly will use **AI-assisted development** where useful for scaffolding, implementation suggestions, test generation, debugging, and code review. The developer remains responsible for requirements, architecture, validating generated code, security, and final decisions. Tools and concrete lessons learned will be documented as they are actually used.

## Evaluation plan

A small manually labelled dataset will cover supported claims, contradictions, insufficient evidence, ambiguous places, and stale information. Initial metrics will include extraction precision/recall, evidence relevance, verdict accuracy, citation support, and failure analysis. Results will be published only after tests have been run.

**Verification baseline (Phase 0).** `backend/eval_data/verification_v1/` holds 26 claim-verification cases checked against frozen official-page snapshots. `uv run roamly-verify-eval check` validates the dataset offline. `uv run roamly-verify-eval run` scores the reviewed cases and reports:

- verdict accuracy and a confusion matrix;
- the unable-to-verify rate;
- evidence and citation metrics;
- place-resolution outcomes;
- tokens and latency.

Every case is pending human review, so no baseline numbers exist yet. See [verification evaluation](docs/verification_evaluation.md).

**Multi-page retrieval (Phase 1).** Roamly now also reads relevant linked pages of each official site, such as hours, tickets, and FAQ pages. Discovery stays on the same host and respects robots.txt and the existing safety checks. The pages are split into evidence chunks, and BM25 retrieves the best chunks for each claim. Citations point to the page that holds the evidence.

- `--retrieval single-page` keeps the original homepage-only pipeline as the baseline.
- `uv run roamly-verify-eval retrieval` measures retrieval offline, with no LLM calls.

See [retrieval](docs/retrieval.md).

**Evidence agent (Phase 2, opt-in).** `--retrieval agent` (or `ROAMLY_RETRIEVAL=agent`) lets an LLM with native function calling decide, for each claim, whether the retrieved passages are enough. If they are not, it can search the official site's links, fetch more pages of the same confirmed site, and retrieve again. The limits are fixed: turns, tool calls, pages, tokens, and time. Evidence extraction and verification are unchanged. A claim whose agent fails falls back to the multi-page result. See [evidence agent](docs/agent.md).

**MCP server (Phase 4).** `roamly-mcp` lets MCP clients such as Claude Desktop start runs, confirm places with the user, and read results with their evidence, through six tools over stdio that call the local Roamly API. See [MCP server](#mcp-server-claude-desktop).

## Documentation

See [MVP requirements](docs/requirements.md) for user stories, acceptance criteria, constraints, and the initial delivery plan.

## Tech stack

**Implemented:** Python 3.12, uv, FastAPI, Pydantic, pytest, Ruff; React, TypeScript, Vite; Docker Compose and GitHub Actions CI; an MCP server (official Python SDK, stdio).

**Planned:**

- **Frontend:** React with TypeScript.
- **Persistence:** SQLite.
- **LLM integration:** provider-independent client interface; DeepSeek is the initial development provider.

No framework is adopted solely for the sake of using it. See [Architecture](docs/architecture.md) for rationale.

## Local setup

Requires [uv](https://docs.astral.sh/uv/). Run the commands from `backend/`.

```bash
uv sync
uv run pytest
```

The whole flow runs with one command (needs `ROAMLY_LLM_API_KEY`, `ROAMLY_NOMINATIM_USER_AGENT`, and an interactive terminal for place confirmation):

```bash
uv run roamly-run tests/fixtures/porto_guide.txt --destination "Porto, Portugal" --run-dir .roamly_runs/porto-demo
```

Every step's result is saved in the run directory (`extraction.json`, `places.json`, `places.confirmed.json`, `pages.json`, `evidence.json`, `verification.json`, `report.md`, plus `guide.txt` and `run.json`). If the run stops, for example when place confirmation is cancelled, continue it with the same command plus `--resume`; saved steps are reused only if they still match the guide, the destination, each other, and the configured LLM model (`ROAMLY_LLM_MODEL`). A browser UI is in progress; see below.

### Local web app

The browser UI lives in `frontend/` (React, TypeScript, Vite, Tailwind CSS). It needs Node.js 20 or newer and the backend API below. Node 24 is the reference version: `frontend/.nvmrc` sets it for local tools such as nvm and for CI, while the Docker build pins its own image in `frontend/Dockerfile`; keep the two aligned when upgrading. Install once:

```bash
cd frontend
npm install
```

Start the two servers in two terminals:

```bash
# Terminal 1, from backend/ (needs ROAMLY_LLM_API_KEY and ROAMLY_NOMINATIM_USER_AGENT)
uv run roamly-web     # API on http://127.0.0.1:8000

# Terminal 2, from frontend/
npm run dev           # app on http://127.0.0.1:5173
```

Open http://127.0.0.1:5173. The Vite dev server forwards every `/api/...` request to `http://127.0.0.1:8000`, so the browser only talks to one origin and the API needs no CORS. The proxy keeps the browser's Host header (`127.0.0.1:5173` or `localhost:5173`), which the API's local-only Host check accepts. The frontend has no environment variables and never sees the API key; all secrets stay in the backend's environment.

Frontend checks, from `frontend/`: `npm test` (Vitest, API calls mocked), `npm run typecheck`, `npm run lint`, and `npm run build`.

The whole workflow runs in the browser: create a run, follow Phase A, review the places Roamly could not match (choose a candidate, search another name, or skip), confirm them, start verification, and follow it. When the run completes, the same page shows the results: a short summary of what was found, the guide exactly as entered with each checked detail highlighted, and the outcome, explanation, official-website evidence, and checked page of any detail you select. A list of all details puts those that need correction first. The Markdown report is still available as a secondary download for developers. A "Read results in" picker (at the top, and in each detail) shows Roamly's explanations and the official-website evidence in English, Chinese, Spanish, French, German, or Japanese. Translations are made by the configured LLM only when a language is chosen (the default is "Original"), cached in `.roamly_cache/translations/`, labelled as AI translations, and shown next to the originals, which stay visible; a translation that changes a number, URL, e-mail address, or currency symbol is discarded. Translation is for reading only: results, verdicts, evidence, and run files never change. "Download PDF" prints an A4 report (summary, the full guide with numbered checked details, every detail with its outcome, explanation, official evidence, clickable source links, and visit dates, and a disclaimer) through the browser: choose "Save as PDF" in the print dialog. It uses the chosen reading language only when its translations have already loaded (originals are always included); otherwise the page offers the original-language PDF. Making a PDF never calls the LLM. A failed or interrupted run can be retried from its page, on the same run.

Current limitations (M6.4): the interface itself is in English; translations take a few seconds the first time (the request waits for them); place choices are kept only until they are confirmed (refreshing the review page keeps earlier searches but not unsent choices); a detail whose wording appears several times in the guide is highlighted at its first occurrence only; a run is only reachable through its link (there is no run history).

### Docker (local)

The same web app runs in two containers: `frontend` (nginx with the built React app, forwarding `/api/` to the API) and `backend` (the FastAPI app, one worker). It needs Docker with Compose v2. From the repository root:

```bash
cp .env.example .env   # then put your real ROAMLY_LLM_API_KEY and contact in .env
docker compose up --build -d
```

Open http://127.0.0.1:8080. Stop with `docker compose down`.

- **Local only.** The app is published on `127.0.0.1:8080` only, and the backend has no host port. nginx refuses requests whose Host is not `localhost` or `127.0.0.1`, and the API keeps its own Host check. There is no authentication, so do not publish it on a network.
- **Secrets.** `.env` is git-ignored and is read when the containers start; it is never copied into an image and there are no build arguments. `.env.example` holds empty values only; until they are filled in, the web app refuses to start a run. Anything that runs the containers with a real key can make paid LLM calls. `docker compose config` without `--quiet` prints the resolved configuration, including the values from `.env` such as the API key; to validate the configuration, use `docker compose config --quiet`.
- **Data.** Caches and runs (`.roamly_cache/`, `.roamly_runs/`, including web runs) are kept in the Docker volume `roamly-data`, mounted at `/data`; they survive `down` and rebuilds. `docker compose down --volumes` deletes them. They are separate from the files of a local `uv run` in `backend/`.
- **One worker.** Web runs use in-process locks and background threads, so the backend must keep one uvicorn worker and one container.

The command-line pipeline runs in the backend image too. Mount the guide and keep a terminal (`-it`) for place confirmation; the run directory is saved in the volume:

```bash
docker compose run --rm -it -v "$PWD/backend/tests/fixtures:/guides:ro" backend \
  roamly-run /guides/porto_guide.txt --destination "Porto, Portugal" --run-dir .roamly_runs/porto-demo
```

`scripts/docker_smoke.sh` builds both images and checks them offline with the placeholders of `.env.example`, in a separate compose project (`roamly-smoke`, port 18080, its own volume, removed afterwards): health, `/api/` forwarding, React routes, Host rejection by nginx and by the API, non-root users, no published backend port, persistence across `down`/`up`, and that no `.env` file or key is in the images. It creates no run, so it makes no LLM, Nominatim, or website request.

### Continuous integration

`.github/workflows/ci.yml` runs on pushes to `main`, on pull requests, and manually. Three jobs: backend (`uv sync --locked`, pytest, `ruff check`, `ruff format --check`), frontend (Node from `frontend/.nvmrc`; `npm ci`, typecheck, lint, test, build), and Docker (`scripts/docker_smoke.sh`). It uses no secrets and publishes no images; actions are pinned to commit SHAs.

### MCP server (Claude Desktop)

Roamly can also be used from an MCP client such as Claude Desktop. The MCP server exposes the web app's verification workflow as six tools, so you can paste a guide into a chat, review places with Claude, and read the results with their evidence.

```
Claude Desktop ──MCP over stdio──> roamly-mcp ──HTTP──> http://127.0.0.1:8080/api ──> FastAPI (Docker)
```

`roamly-mcp` is a thin client. It never runs the pipeline and holds no API key: every tool call is an HTTP request to the running Roamly API, which owns the runs, their locks, and all secrets. Runs started from Claude are ordinary web runs, so they can also be opened in the browser (`web_url`).

| Tool | What it does | Cost |
| --- | --- | --- |
| `start_verification` | Start a run from a guide text and a destination | Paid LLM call (claim extraction) and Nominatim searches |
| `get_verification_status` | Progress, and each place with the OpenStreetMap object and official website that will be checked; while places need confirmation, the unmatched places and their candidates | None (reads the local API) |
| `search_place` | Search Nominatim under another name for one unmatched place | Nominatim search; no LLM |
| `confirm_places` | Record the user's choice (or skip) for every unmatched place | None |
| `continue_verification` | Verify once places are settled, or resume a failed or interrupted run | Website fetches and several paid LLM calls |
| `get_verification_result` | Outcomes with explanations, verbatim evidence quotes, and source URLs (`summary`), or the Markdown report (`report`) | None |

**Setup** (macOS paths; use your own absolute paths):

1. Start the app with Docker as described above (`.env` with your real key, `docker compose up --build -d`) and check that http://127.0.0.1:8080 opens. The tools only work while it runs.
2. Install the backend with the MCP extra once, from `backend/`: `uv sync --extra mcp`. (Claude Desktop should not have to download packages on its first start.)
3. Find the absolute path of uv with `which uv` (e.g. `/opt/homebrew/bin/uv`); Claude Desktop does not use your shell's `PATH`.
4. In Claude Desktop, open Settings → Developer → Edit Config, which opens `~/Library/Application Support/Claude/claude_desktop_config.json`, and add:

   ```json
   {
     "mcpServers": {
       "roamly": {
         "command": "/opt/homebrew/bin/uv",
         "args": [
           "--directory", "/absolute/path/to/roamly/backend",
           "run", "--extra", "mcp", "roamly-mcp"
         ],
         "env": { "ROAMLY_API_URL": "http://127.0.0.1:8080" }
       }
     }
   }
   ```

5. Restart Claude Desktop. The six Roamly tools appear in the chat's tools menu.

**Configuration.** `roamly-mcp` reads one setting, `ROAMLY_API_URL` (default `http://127.0.0.1:8080`, the Docker frontend; use `http://127.0.0.1:8000` with `uv run roamly-web`). It must be a plain `http://127.0.0.1:<port>` or `http://localhost:<port>` address: other hosts, `https`, credentials, paths, queries, and fragments are refused at startup, redirects are never followed, and proxy settings are ignored, so a guide is only ever sent to this machine. Prefer `127.0.0.1`: `localhost` may resolve to IPv6 `::1`, where Docker publishes nothing.

**Secrets and cost.** The DeepSeek key belongs only in the backend's `.env`. Never put it in `claude_desktop_config.json`: the MCP server does not need it and removes `ROAMLY_LLM_API_KEY` from its own environment if it finds it. `start_verification` and `continue_verification` make paid LLM calls, and `search_place` queries Nominatim; their descriptions say so, and Claude Desktop normally asks for permission before a tool runs. Approve these each time rather than allowing them permanently. Tool annotations are hints for the client, not a cost control; the API's own limits still apply (guide length, 20 manual searches per run, agent mode only if enabled in the API's environment).

**Workflow.** `start_verification` returns at once; Roamly works in the background, and Claude polls `get_verification_status` (there is no push notification). Each result has a `next_step` that says what to do. If a place could not be matched, the status lists its candidates (`provider_id`, and `search_name` for candidates from `search_place`). Claude must show them to you and send only your decisions with `confirm_places`; the API accepts only candidates it saved itself, so neither Claude nor anyone else can supply a place or a website. The decisions are final for that run. Then `continue_verification` runs the checks, and `get_verification_result` returns each claim's outcome. "Unable to Verify" means the official websites did not give enough evidence, not that the claim is false.

**Errors.** Tool errors are returned to Claude as `isError` results of the form `code: message`, followed by a next step, for example `run_not_found`, `unknown_candidate`, `not_configured` (the API's `.env` is incomplete; nothing was run), or `api_unreachable` (start Docker). Diagnostics of `roamly-mcp` go to stderr, which Claude Desktop keeps in its MCP logs (on macOS usually `~/Library/Logs/Claude/mcp-server-roamly.log`); stdout carries only MCP messages.

**Limitations.** Local use only (stdio; no remote hosting or authentication). Runs are found by `run_id` only; there is no run list. The server cannot prove that a decision was made by a person; the safeguards are the tool descriptions, the client's approval prompt, and the API's candidate check. `web_url` opens only when the API URL is the Docker frontend. A summary keeps every evidence quote in full, so a guide with many claims gives a long result. Offline tests: `uv run pytest tests/test_mcp_*.py`. A manual demo checklist is in [docs/mcp_demo.md](docs/mcp_demo.md).

### Local web API

The same pipeline is available as a JSON API, used by the browser UI. It is for local use only: it binds to `127.0.0.1`, has no authentication, and must not be exposed to a network.

```bash
uv run roamly-web   # http://127.0.0.1:8000, API docs at /docs
```

Workflow: `POST /api/runs` with `{"guide_text", "destination"}` (returns a `run_id`), poll `GET /api/runs/{run_id}` until `needs_confirmation` or `ready_to_verify`, review `GET /api/runs/{run_id}/places`, optionally search another name with `POST /api/runs/{run_id}/places/{index}/search`, send every decision at once with `PUT /api/runs/{run_id}/confirmation`, start `POST /api/runs/{run_id}/verify`, poll until `completed`, then read `GET /api/runs/{run_id}/results` or `GET /api/runs/{run_id}/report.md`; `POST /api/runs/{run_id}/translations` with `{"language"}` translates a completed run's explanations and evidence for reading. A `failed` or `interrupted` run (for example after a server restart) continues with `POST /api/runs/{run_id}/retry`. Web runs are saved in `.roamly_runs/web/<run_id>/`. The same environment variables as for `roamly-run` are needed.

The steps can also be run one by one:

1. Extract claims (calls the LLM; set `ROAMLY_LLM_API_KEY`, never commit it). The result is printed as JSON; local run outputs go to the git-ignored `.roamly_runs/`:

   ```bash
   mkdir -p .roamly_runs
   uv run roamly-extract tests/fixtures/porto_guide.txt > .roamly_runs/extraction.json
   ```

2. Resolve the places of those claims with OpenStreetMap Nominatim. The public instance requires a User-Agent that identifies the application, allows at most one request per second, and requires caching ([usage policy](https://operations.osmfoundation.org/policies/nominatim/)); lookups are cached in `.roamly_cache/places/`.

   ```bash
   export ROAMLY_NOMINATIM_USER_AGENT="roamly-dev/0.1 (<your contact>)"
   uv run roamly-resolve .roamly_runs/extraction.json --destination "Porto, Portugal" --output .roamly_runs/places.json
   ```

   Each place is `resolved`, `ambiguous` (several candidates; a person must choose), or `unresolved`. Nothing is resolved without `--destination`. Place data © OpenStreetMap contributors (ODbL).

3. Confirm places that were not resolved. For each `ambiguous` or `unresolved` place, choose a candidate by number, search again under another name (for example "Livraria Lello" for "Lello Bookshop"), skip it, or quit without saving. The result is written to a new file; the input is kept:

   ```bash
   uv run roamly-confirm .roamly_runs/places.json
   # saved as .roamly_runs/places.confirmed.json
   ```

   Manually confirmed places are `resolved` with reason `manually_confirmed`.

   `unresolved` does not always mean nothing was found: automatic matching needs the exact name, so a place listed under another name or language (for example "Clérigos Tower" for "Torre dos Clérigos") is shown with "No exact name match. Review the candidates below." When there are no candidates at all, try a local name, an alternative spelling, or a shorter name. Searching the same name again shows the same cached result.

4. Fetch the official website (home page only) of each resolved place. robots.txt is respected; set `ROAMLY_FETCH_USER_AGENT` to identify yourself (default `Roamly/0.1 ...`). A fetched page is raw material for evidence, not a verified claim:

   ```bash
   uv run roamly-fetch .roamly_runs/places.confirmed.json --output .roamly_runs/pages.json
   ```

   Pages are cached in `.roamly_cache/pages/`; use `--refresh` to download again or `--no-cache` to bypass the cache. Do not point the fetcher at arbitrary user-supplied URLs: DNS rebinding is not yet prevented (see the architecture document, §9).

5. Extract evidence excerpts for each claim from the fetched pages (calls the LLM; cached in `.roamly_cache/evidence/`). Excerpts are copied verbatim from the website, in its language; they are candidate evidence, not a verdict:

   ```bash
   uv run roamly-extract-evidence .roamly_runs/pages.json --output .roamly_runs/evidence.json
   ```

6. Verify each claim against its own evidence (calls the LLM once per claim with evidence; cached in `.roamly_cache/verification/`). Each claim gets `supported`, `contradicted`, or `insufficient_evidence` with a short explanation and the cited evidence; claims whose page was unavailable are `not_verified`, and failed LLM calls are reported separately:

   ```bash
   uv run roamly-verify .roamly_runs/evidence.json --output .roamly_runs/verification.json
   ```

   A verdict is an LLM's reading of official-website excerpts, checked only for structure and citations; `insufficient_evidence` does not mean the claim is false.

7. Write a Markdown report for readers (no LLM call, no network access, no API key needed). Verdicts are shown as Supported, Contradicted, or Unable to Verify; claims that could not be checked are Not Verified, and errors are Verification Failed:

   ```bash
   uv run roamly-report .roamly_runs/verification.json --output .roamly_runs/report.md
   ```

`tests/fixtures/porto_guide.txt` is a short sample guide with real Porto places for manual testing; its statements have not been fact-checked.
