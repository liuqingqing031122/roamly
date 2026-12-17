# Roamly — Architecture

**Version:** 0.1 (draft)
**Scope:** V1 Travel Reality Checker MVP
**Related:** [Requirements](requirements.md) · [Roadmap](roadmap.md)

Each section is marked **Implemented** or **Planned**. Planned designs are intentions, not commitments, and are revised as milestones are delivered.

## 1. Overview and design principles

Roamly turns time-sensitive statements in travel guides into checkable claims, retrieves evidence, and reports transparent, appropriately uncertain verdicts.

- **Fixed workflow, not an autonomous agent.** The pipeline is a linear sequence with one human review step. This keeps behaviour predictable, testable, and cheap.
- **LLMs interpret language; deterministic code makes decisions.** LLM calls extract claims and assess individual evidence passages. Priority selection, citation validation, verdict aggregation, and date rules are plain Python and unit-tested.
- **Types describe structure, not truth.** Pydantic models guarantee field presence, types, and allowed values. They do not guarantee that an excerpt exists in the source or that a claim is semantically correct; those properties are enforced by post-processing steps (see §6).
- **Replaceable external dependencies.** LLM, search, place lookup, and URL fetching sit behind small interfaces so tests run on fakes and fixtures at zero API cost.
- **Honest output.** Missing or ambiguous evidence produces a qualified or "Unable to Verify" result, never invented facts or citations.

## 2. End-to-end workflow (Planned)

```
import (URL or text) → extract claims → resolve places → [user review] → retrieve evidence → verify → report
```

The user review step is a natural pause between HTTP requests; state is persisted between steps, so no workflow engine is required.

## 3. Technology stack

| Concern | Choice | Status | Rationale |
| --- | --- | --- | --- |
| Language / packaging | Python 3.12, uv | Implemented | Fast, reproducible environments with a lock file |
| Web framework | FastAPI | Implemented | Pydantic-native request/response schemas, built-in OpenAPI docs |
| Data models | Pydantic v2 | Implemented | One model definition for API schemas, LLM output validation, and domain objects |
| Testing | pytest | Implemented | Standard, simple fixtures and parametrisation |
| Lint / format | ruff | Implemented | Single fast tool for linting, import sorting, and formatting |
| LLM | DeepSeek initially, behind `LLMClient`; called with httpx (no SDK) | Implemented (M1.3) | See §7 and decision D-006 |
| Persistence | SQLite | Planned (M2+) | Zero-ops; sufficient for traceability requirements |
| HTML fetch / extraction | httpx, trafilatura | Planned (M5) | Timeouts, streaming size limits, manual redirect handling for SSRF safety |
| Place lookup | OpenStreetMap Nominatim, behind the `PlaceSearch` protocol | Implemented (M2.2) | Free public instance with a strict usage policy; paid alternatives remain an option |
| Web search | To be decided | Planned (M5) | Open question |
| Frontend | React, TypeScript, Vite, Tailwind CSS, React Router; native `fetch`; Vitest and Testing Library | Implemented (M6.2a–M6.4) | Typed client against the existing API; no state library or component framework, see §8 Frontend and D-024 |

## 4. Module layout

Current (**Implemented**):

```
backend/
  pyproject.toml, uv.lock, .python-version
  src/roamly/
    main.py               # FastAPI app (GET /health, web API) and `roamly-web`
    domain.py             # Core domain models
    extraction.py         # Extraction schemas and deterministic post-processing
    extraction_prompt.py  # Versioned extraction prompt
    extraction_cache.py   # On-disk cache of validated extraction output
    pipeline.py           # Orchestration: prompt → LLM or cache → post-processing
    cli.py                # `roamly-extract` command
    places.py             # M2.1: place resolution schemas, PlaceSearch protocol, resolver
    places_nominatim.py   # M2.2: Nominatim adapter for PlaceSearch (rate limit, disk cache)
    places_cli.py         # M2.3: `roamly-resolve` command
    places_confirm.py     # M2.4: `roamly-confirm` interactive manual confirmation
    web_fetch.py          # M3.1: SourcePage schema, safe official-website fetching, cache
    web_fetch_cli.py      # M3.1: `roamly-fetch` command
    evidence_prompt.py    # M3.2: versioned evidence extraction prompt
    evidence.py           # M3.2: evidence schemas, chunking, validation, cache
    evidence_cli.py       # M3.2: `roamly-extract-evidence` command
    verification_prompt.py  # M4: versioned verification prompt
    verification.py       # M4: verdict schemas, validation, cache
    verification_cli.py   # M4: `roamly-verify` command
    report.py             # M5.1: deterministic Markdown report from a verification file
    report_cli.py         # M5.1: `roamly-report` command
    run_pipeline.py       # M5.2: end-to-end run in one run directory, with resume
    run_cli.py            # M5.2: `roamly-run` command
    web/
      schemas.py          # M6.1: request and response models of the web API
      runs.py             # M6.1: web runs, background phases, status, locks, confirmation
      results.py          # M6.1: user-facing results with anchors into the guide
      api.py              # M6.1: routes, error format, body limit, local Host check
    evaluation/
      dataset.py          # Load and validate labelled datasets (read-only)
      runner.py           # Run the extraction pipeline over every case
      predictions.py      # Stored run format: save and reload predictions offline
      matching.py         # Offline one-to-one matching of expected and predicted claims
      git_info.py         # Best-effort Git commit and dirty state for run metadata
      cli.py              # `roamly-eval run` and `roamly-eval show` commands
    llm/
      __init__.py         # LLMClient protocol, errors, FakeLLMClient
      deepseek.py         # DeepSeek adapter
  tests/                  # One test module per source module
```

Frontend (**Implemented**, M6.2a–M6.4; see §8 Frontend):

```
frontend/
  package.json, vite.config.ts, tsconfig*.json, eslint.config.js, index.html
  src/
    main.tsx, App.tsx     # entry point and routes: / and /runs/:runId
    index.css             # Tailwind and the design tokens (@theme)
    api/                  # types.ts (mirrors web/schemas.py), client.ts (fetch + ApiError), runs.ts (endpoints, parsers)
    hooks/                # useRunStatus (status polling, follow, retry), useResults, useTranslations
    lib/                  # steps.ts (step states), results.ts (outcomes, summary text, ordering), validation.ts, messages.ts (friendly errors)
    components/           # Layout, StepList, PlaceReview (place confirmation), HeroPhoto, ui.tsx (Card, Button, Notice, Spinner)
      results/            # ResultsView, ResultsSummary, GuideText, ClaimDetail, ClaimList, Outcome, Translation
    pages/                # InputPage, ProgressPage (+ tests next to them)
    test/                 # setup, mocked fetch, render helper
```

Planned additions, introduced only when a milestone needs them:

```
  src/roamly/
    selection.py   # M2: deterministic claim preselection
    retrieval/     # M3: evidence providers, chunking, ranking
    verification/  # M4: evidence assessment, citation checks, verdict aggregation
    ingestion/     # M5: URL policy, safe fetching, content extraction
    api/           # M5: HTTP routers (thin orchestration only)
```

`domain.py` stays a single module until it grows enough to justify a package.

## 5. Domain model

### Implemented (`backend/src/roamly/domain.py`)

- **Claim:** `id`, `place_name`, `claim_type` (`opening_hours` | `reservation` | `closure`), `original_excerpt`, `normalized_statement`, `scope`.
- **Evidence:** `id`, `claim_id`, `source_url` (`HttpUrl`), `source_title`, `content_excerpt`, `retrieved_at`.
- **VerificationResult:** `claim_id`, `verdict` (`Supported` | `Contradicted` | `Potentially Outdated` | `Unable to Verify`), `explanation`, `evidence_ids`. A validator requires at least one evidence ID for `Supported` and `Contradicted` (NFR-01).

### Implemented in M1 (`backend/src/roamly/extraction.py`)

- **Claim.scope:** `list[str]`, empty by default. Each item is a temporal or applicability qualifier explicitly stated in the source (e.g. `["in summer"]`, `["on weekends", "only during summer"]`); items are combined with AND. Dates are never inferred; parsing is deferred to verification (M4). `ExtractedClaim` also accepts `null` or a single string from the LLM and converts them to a list; post-processing drops blank items. See the [annotation guidelines](extraction_annotation_guidelines.md) for the full rules.
- **ExtractedClaim** (in `extraction.py`): the untrusted LLM output schema.
  - `place_name: str | None` — `None` when the place cannot be determined from the source or its explicit context. Place names must never be invented.
  - `claim_type`: the three supported types plus `unsupported`.
  - `assertion_kind`: `policy` (a general rule) or `observation` (a one-time experience, e.g. "I visited on Monday").
  - `original_excerpt`, `normalized_statement`, `scope`.
- **SkippedClaim:** an `ExtractedClaim` plus a `reason`: `unsupported_type`, `observation`, `missing_place`, `excerpt_not_found`, or `duplicate`.
- **ExtractionResult:** `claims: list[Claim]` and `skipped: list[SkippedClaim]`.

`ExtractedClaim` and `Claim` are deliberately separate (decision D-004). `Claim` is only constructed by extraction post-processing, so downstream code can rely on every `Claim` having a supported type, a stated place, a policy assertion, and an excerpt found in the source. IDs are assigned by the system, never taken from LLM output.

### Implemented in M2.1 (`backend/src/roamly/places.py`)

- `PlaceCandidate`: one provider-neutral search result (`provider`, `provider_id`, `name`, `display_name`, coordinates, administrative `areas`, optional `category` and `website`).
- `PlaceResolution`: one per distinct normalized place name, linked to its claims through `claim_ids`. `status` is `resolved`, `ambiguous`, or `unresolved`, with a `reason`; `place` is set only when resolved; all search `candidates` are kept for manual confirmation.
- `resolve_places(extraction, destination, search)` makes one search per distinct place name. A place is resolved only when exactly one candidate has the same normalized name and lies in the user-provided destination (every comma-separated destination part equals one of the candidate's areas). Partial or missing area information needs confirmation; candidates clearly elsewhere are never chosen. A `PlaceSearchError` makes only that place `unresolved` (`lookup_failed`).
- `NominatimSearch` (`places_nominatim.py`, M2.2) implements `PlaceSearch` with the Nominatim Search API (`format=jsonv2`, `addressdetails=1`, `extratags=1`, `accept-language=en`). It follows the public usage policy: an identifying User-Agent is required (`ROAMLY_NOMINATIM_USER_AGENT`), requests are spaced by at least one second per instance, successful responses (including empty ones) are cached on disk under `.roamly_cache/places/` without expiry, and the base URL is configurable (`ROAMLY_NOMINATIM_URL`). `areas` come from the address levels `suburb` to `country`; `provider_id` is `osm_type/osm_id`. Timeouts, transport errors, non-200 responses, and malformed responses raise `PlaceSearchError`; other exceptions propagate. Output that shows place data must credit © OpenStreetMap contributors (ODbL).
- `roamly-resolve` (`places_cli.py`, M2.3) reads the JSON printed by `roamly-extract`, resolves its places with `NominatimSearch`, prints one block per place (status, reason, claims, every candidate with its address and area check), and with `--output` saves a `PlaceResolutionFile` (format version, destination, the full `ExtractionResult`, resolutions, OSM attribution) as the self-contained input for evidence retrieval. Exit code 2 means at least one lookup failed; re-running retries only those, since successful lookups are cached.
- `roamly-confirm` (`places_confirm.py`, M2.4) walks through every `ambiguous` or `unresolved` place of a resolution file. The person picks a candidate by number (with a yes/no check), searches Nominatim under another name, skips, or quits without saving; automatically resolved places are not shown. A confirmed place becomes `resolved` with reason `manually_confirmed` and a `confirmation` record (the original automatic reason and the search name, if any); place name and claim IDs are kept, and the extraction is not changed. The result is written to a new file (`<input>.confirmed.json` by default) in the same `PlaceResolutionFile` format; replacing the input needs `--overwrite` and a final confirmation.
- `Claim` is unchanged; resolutions refer to claims by ID. Only resolved or user-confirmed places proceed to evidence retrieval.

### Implemented in M3.1 (`backend/src/roamly/web_fetch.py`)

- `PageFetch`: the outcome of fetching one URL — `status` (`fetched`, `skipped`, `failed`) with a `reason` (e.g. `no_website`, `unsafe_url`, `timeout`, `http_error`, `not_html`, `too_large`, `no_text`) and `error` detail, `requested_url` (normalized) and `final_url` (after redirects), `http_status`, `title`, readable `text` (capped at 100,000 characters, `text_truncated`), `fetched_at`, and `from_cache`. `fetched` means only that the page was retrieved; it says nothing about whether a claim is true (evidence extraction is M3.2, verification M4).
- `SourcePage` extends `PageFetch` with the place (`place_name`, `place_id` as `provider:provider_id`), its `claim_ids`, the stored `website` value, and `source_type` (`official_website`).
- `WebsiteFetcher` downloads one HTML page with httpx and extracts visible text with the standard-library HTML parser (scripts, styles, `noscript`, templates, SVG, and iframes dropped; one line per block element). No JavaScript rendering. Successful downloads are cached as raw HTML under `.roamly_cache/pages/` with their original download time; failures are never cached; `refresh` re-downloads. `fetch_official_websites` makes one `SourcePage` per place: places that are not resolved or have no website are skipped, and a failure affects only its own place.
- robots.txt: before each request (including every redirect hop), the origin's robots.txt is fetched once per run with the same URL and address checks, and the rules for the User-Agent's product token (or `*`) are applied with a small RFC 9309 matcher (longest match, `*` and `$` wildcards, Allow wins ties; `urllib.robotparser` lacks wildcards). A 4xx robots.txt means no rules; a 5xx, timeout, network error, or unsafe redirect means nothing on that origin is fetched (`failed` / `robots_unavailable`). A disallowed page is `skipped` / `robots_disallowed` and never requested. Cached pages are served without a new robots.txt check.
- The User-Agent is `Roamly/0.1 (...)` by default and can be set with `ROAMLY_FETCH_USER_AGENT`; its product token (the text before the first `/`) is what robots.txt groups are matched against.
- `roamly-fetch` reads a place resolution file and saves a `SourcePageFile` (the place file plus the pages) with `--output`; `--no-cache` and `--refresh` bypass the cache (no TTL).
- `domain.Evidence` (one excerpt for one claim) is unchanged; it is produced from these pages in M3.2.

### Implemented in M3.2 (`backend/src/roamly/evidence.py`)

- One LLM call per fetched page (prompt `evidence-v1`) receives all of that page's claims and the page text, each in delimiters, and returns `ExtractedEvidenceList` (`claim_id`, `excerpts`) — untrusted output. Pages longer than 30,000 characters are split on line boundaries into chunks with 1,000 characters of overlap, one call each, so no text is silently dropped.
- Deterministic validation keeps an excerpt only if it occurs in the text that was sent (whitespace-equivalent, reusing `find_excerpt`; the stored excerpt is the page span), belongs to a claim of that page, is not a duplicate, and is within 5 per claim. Rejected output is listed as `EvidenceIssue` (`unknown_claim_id`, `excerpt_not_found`, `duplicate`, `too_many_excerpts`); nothing is repaired or replaced.
- `ClaimEvidence` (one per claim) has `status` `found`, `none_found` (checked, nothing relevant or valid), `page_unavailable` (reason `no_page` or the page's own reason, e.g. `robots_disallowed`; no LLM call), or `failed` (`llm_error` or `missing_from_response`), plus `source_type`, `source_url` (final URL), `fetched_at`, and `evidence` as `domain.Evidence` records (unchanged model; `retrieved_at` is the page's download time). `found` means relevant passages exist, not that the claim is true.
- `EvidenceCache` (`.roamly_cache/evidence/`) stores the validated LLM output keyed by prompt version and text, response schema, model settings, and the hash of the full user prompt (claims and chunk text); validation re-runs on every hit; LLM failures are not cached.
- `roamly-extract-evidence` reads a pages file and saves an `EvidenceFile` (prompt version, model settings, the pages file, claim results, issues) with `--output`; the summary shows one-line excerpt previews, never full page text.

### Planned for later milestones

User confirmation of ambiguous places, `TravelSource`, `Analysis` (a check session with optional destination and visit date), per-evidence assessments, and usage/cost records. Fields such as `published_at`, `source_type`, `limitations`, `verified_at`, and model/prompt version are added when the milestone that uses them begins. A `place_id` on `Claim` is added only when persistence needs it.

## 6. LLM versus deterministic responsibilities (Planned)

| Step | LLM | Deterministic Python |
| --- | --- | --- |
| URL validation, fetching, content extraction | | ✓ |
| Claim and place extraction; policy vs observation | ✓ | Excerpt substring check (runs of whitespace are equivalent), type filtering, missing-place check, de-duplication, ID assignment |
| Place resolution | Optional disambiguation | ✓ candidate lookup and ambiguity detection |
| Preselection of at most three claims | | ✓ closure > reservation > opening hours, then source order |
| Query construction, retrieval, ranking | | ✓ |
| Per-evidence stance assessment | ✓ | Citation check: quoted text must exist in the evidence |
| Verdict aggregation, date and holiday rules | | ✓ |
| Cost and latency recording, evaluation metrics | | ✓ |

A typical run with three claims needs about five LLM calls: one or two for extraction and up to three for verification.

## 7. LLM integration (Implemented, M1)

- **Abstraction.** A small `LLMClient` protocol with one structured-output method: given a system prompt, a user prompt, and a Pydantic schema, return a validated instance plus token usage. Failures raise `LLMError` subclasses (`LLMAPIError` for network, timeout, and HTTP errors; `LLMResponseError` for empty, truncated, invalid, or schema-mismatched output) instead of returning empty results. Pipeline code depends only on this protocol and contains no provider-specific behaviour.
- **Implementations.**
  - `FakeLLMClient` — returns predefined outputs and records calls; used by unit and contract tests.
  - `DeepSeekClient` — the initial provider for local development and the M1 extraction evaluation. It is not a permanent dependency; OpenAI or Anthropic may be used for deployment or provider comparison.
- **Configuration.** `ROAMLY_LLM_PROVIDER` (only `deepseek` is supported; the default), `ROAMLY_LLM_MODEL` (default `deepseek-flash`), and `ROAMLY_LLM_API_KEY`. API keys and `.env` files are never committed and never appear in error messages or cache entries.
- **Structured output.** DeepSeek offers JSON mode (`response_format: json_object`), which guarantees syntactically valid JSON but not schema conformance, and may occasionally return empty content. The adapter therefore appends the response model's JSON Schema to the system prompt, disables thinking mode, and validates every response with Pydantic. Real-API behaviour still needs to be confirmed by a manual smoke test.
- **Prompt versioning.** Each prompt has a version constant (currently `extraction-v2`, which changed `scope` to a list) that is part of the cache key.
- **Input limit.** The CLI rejects guide text longer than 30,000 characters before any LLM call or cache access, bounding the cost of a single run.

### Extraction caching (Implemented, M1.3)

Caching lives at the extraction layer (`ExtractionCache` in `extraction_cache.py`), not in a generic `CachedLLMClient` wrapper as originally planned (decision D-008). A generic wrapper sees only prompts and a response type; the extraction layer knows the prompt version and response schema and can make them explicit parts of the key.

- **What is cached.** The Pydantic-validated `ExtractedClaims` returned by the LLM, not the final `ExtractionResult`. The LLM output is the expensive, non-deterministic part; post-processing is cheap and deterministic. Caching the raw validated output means post-processing runs again on every cache hit, so fixes to post-processing rules apply to cached data without new API calls, and accepted claims and skip reasons are never stale.
- **Cache key.** SHA-256 over a canonical JSON object containing:
  - the cache format version;
  - the prompt version and a hash of the system prompt text (so prompt edits without a version bump still miss);
  - a hash of the `ExtractedClaims` JSON Schema (the response schema version);
  - the model settings that affect output (provider, model, response format, thinking mode, temperature, max tokens);
  - a hash of the source text.
- **Writes.** Only successfully validated responses are written; API errors and invalid responses propagate and are never cached. Writes are atomic (temporary file plus rename). A failed write is logged and does not discard the result.
- **Reads.** A missing entry is a miss. An unreadable or invalid entry is logged, treated as a miss, and overwritten by the next successful call.
- **No TTL.** Entries never expire. Extraction depends only on the source text and the configuration in the key, not on facts that change over time. Verification results (M4), which depend on live external evidence, must not reuse this cache without an expiry policy.
- **Stored data.** Entries store hashes of the source text and prompt, not the full guide text. However, the cached claims contain verbatim `original_excerpt` passages and normalized statements derived from the guide, so cache files can hold fragments of user-submitted content. The cache directory (default `.roamly_cache/extractions/`) is local and excluded from git.

## 8. Verification (Implemented, M4)

M4 judges each claim against the evidence that M3.2 extracted for that claim. It accesses no website and searches for nothing new.

- **Verdicts.** `supported` (the evidence supports the complete claim, including every qualifier), `contradicted` (the evidence explicitly conflicts with the claim for the same period and conditions), and `insufficient_evidence` (anything else: partial support, a missing condition, ambiguity, unresolved conflicts, or no evidence). `insufficient_evidence` never means the claim is false. These are not the four `domain.Verdict` values of the requirements (FR-14): `Potentially Outdated` needs publication dates and is not produced, and `Unable to Verify` is split into `insufficient_evidence` and the `not_verified` status. `domain.Verdict` and `domain.VerificationResult` are unchanged and unused so far.
- **One LLM call per claim with evidence** (prompt `verification-v1`). The user message holds the claim (id, place, type, statement, scope) and only that claim's evidence (id, URL, verbatim excerpt), each in delimiters. The model returns `LLMVerification` (`claim_id`, `verdict`, `explanation`, `evidence_ids`) — untrusted output. The prompt forbids outside knowledge, unstated assumptions, partial support counted as support, absence counted as contradiction, and invented ids, and asks the model to say in the explanation when a verdict rests on an inference (for example that days missing from a schedule are closed days).
- **Deterministic validation** rejects the whole output (status `failed`, the output kept as `rejected_output`) if the claim id differs, the verdict is not one of the three values, the explanation is empty, a cited id is unknown (`unknown_evidence_id`) or belongs to another claim (`other_claim_evidence_id`), or a `supported`/`contradicted` verdict cites nothing. Duplicate cited ids are merged. Validation checks structure and references only; it cannot tell whether the judgement is right or whether the explanation matches the verdict.
- **Status versus verdict.** `ClaimVerification.status` describes the process and `verdict` the facts; a verdict exists only when the status is `completed`.
  - `completed`: an LLM verdict, or `insufficient_evidence` with reason `no_evidence_found` when M3.2 checked the page and found nothing (no LLM call).
  - `not_verified`: M3.2 had nothing to check (`page_unavailable`) or evidence extraction failed (`evidence_extraction_failed`); no verdict and no LLM call. The M3.2 status and reason are kept as `evidence_status` and `evidence_reason`, so "could not check" is never reported as "checked and found nothing".
  - `failed`: the LLM call failed (`llm_error`) or its output was rejected; no verdict. Other claims are unaffected.
- **Input checks.** Evidence records must match the claims one to one, each evidence item must belong to the claim it is listed under, and evidence ids must be unique; otherwise the input is refused before any LLM call.
- **Output.** `roamly-verify` saves a `VerificationFile` (prompt version, model settings, the full evidence file, one `ClaimVerification` per claim with `explanation`, cited `evidence_ids`, their `source_urls`, and `error` where relevant). It prints the verdict counts and the not-verified and failed counts separately. Exit code 2 means at least one claim failed.
- **Cache.** `VerificationCache` (`.roamly_cache/verification/`) stores the raw `LLMVerification`, keyed by the prompt version and text, response schema, model settings, and the hash of the full user prompt (claim, scope, evidence ids, URLs, and excerpts). Only output that passed validation is stored; LLM errors and rejected output are not, so re-running retries them. Validation runs again on every hit. No TTL: the verdict depends only on the inputs in the key, and new evidence produces a new key. `--no-cache` bypasses it.
- **Not implemented:** visit-date and holiday rules (AC-12), `Potentially Outdated`, aggregation across several sources, and confidence scores.

### Verification report (Implemented, M5.1)

`report.py` turns a saved `VerificationFile` into a Markdown report (`render_report`, with `summarize` for the counts). It is deterministic: no LLM call, no network access, and no new judgement; the M4 verdicts and explanations are shown unchanged.

- **Display labels only:** `supported` → Supported, `contradicted` → Contradicted, `insufficient_evidence` → Unable to Verify, status `not_verified` → Not Verified, status `failed` → Verification Failed. "Checks completed" counts only claims with a verdict.
- **Content:** header (destination, report generation time, and the range of website retrieval times, all in UTC), a summary table with the three non-verdict categories explained, one section per claim in the saved order (the guide's original excerpt, the normalized statement when it differs, scope, label, M4 explanation, the cited excerpts verbatim with their own source URL and retrieval time, then excerpts found but not cited), the exact upstream reason for Not Verified, a fixed, non-technical message for Verification Failed (one for LLM call errors, one for rejected LLM output; the raw error stays only in the verification file), the checked page for claims without evidence, fixed limitations, and the OpenStreetMap attribution.
- **Untrusted text** (claims, excerpts, titles, explanations, errors) is escaped: inline markup characters are backslash-escaped, single-line fields are flattened, excerpts become blockquotes with block markers at line starts escaped, and control characters are removed. Only `http`/`https` URLs with a host become links; characters that could end a link target are percent-encoded. Other URLs are shown as escaped text.
- **Input checks:** every result must have its claim and evidence record, and every cited id must exist; otherwise the report is refused.
- `roamly-report FILE [--output report.md] [--overwrite]` prints the report, or saves it (UTF-8, atomic, never replacing a file without `--overwrite`) and prints the counts. It needs no API key.

### End-to-end run (Implemented, M5.2)

`roamly-run guide.txt --destination "Porto, Portugal"` runs all seven steps by calling the existing stage functions in-process (no subprocesses): `extract_claims`, `resolve_places`, `confirm_places`, `fetch_official_websites`, `extract_evidence`, `verify_claims`, and `render_report`. The only refactor is `confirm_places` (and `pending_places`), extracted from the `roamly-confirm` command, whose behaviour is unchanged.

- **Run directory** (default `.roamly_runs/<UTC time>-<guide name>/`, or `--run-dir`; git-ignored): `run.json` (guide SHA-256, guide file name, destination, creation time, and the LLM of step 1), `guide.txt` (exact copy of the guide text as read), then `extraction.json`, `places.json`, `places.confirmed.json`, `pages.json`, `evidence.json`, `verification.json`, and `report.md`. Each stage file embeds its upstream file, so claim ids link the guide excerpts, places, evidence, verdicts, and report for a later UI. A directory that is not empty is never reused without `--resume`.
- **Place confirmation** reuses the `roamly-confirm` session. Only `resolved` places (automatic unique match or manual confirmation) are fetched; skipped places stay unresolved and their claims become Not Verified. Quitting (or end of input, Ctrl-C) stops the run before fetching, with exit code 3. Without an interactive terminal the run stops with exit code 4 and names the places; they can be confirmed with `roamly-confirm <run>/places.json` (its default output is `places.confirmed.json`) and the run resumed.
- **Resume** (`--resume --run-dir DIR`) is conservative. The guide's hash and the destination must match `run.json`, and `guide.txt` must be unchanged. Each existing stage file is reused only if it loads, embeds exactly the upstream file, and (for evidence and verification) was made with the current prompt version; `places.confirmed.json` may differ from `places.json` only where an unresolved place was manually confirmed. Anything else refuses the resume with the file name, without changing any file. A missing file is computed again, together with every later step (whose files are replaced). The report is always written again.
- **LLM model on resume.** The LLM steps must have been made with the LLM that is configured now: provider and model from `ROAMLY_LLM_PROVIDER` and `ROAMLY_LLM_MODEL` (or their defaults), read without an API key. `extraction.json` is compared with `extraction_llm` in `run.json` (recorded when step 1 succeeds); `evidence.json` and `verification.json` with their own `model_settings`. A different provider or model refuses the resume with both names. A file without a usable record (a `run.json` written before `extraction_llm` existed) is not reused either; deleting `extraction.json` and the later files computes them again and records the model. Other settings (temperature, token limit) are fixed in code and not compared.
- **Failures.** A step that cannot run (missing API key or User-Agent, failed claim extraction, inconsistent data) stops the run with the step number; files of earlier steps are kept, so `--resume` continues from there. LLM errors are shown by type and HTTP status only. Failures of single places, pages, or claims are handled inside the stages as before and do not stop the run. "Pipeline completed" is printed only after `report.md` is saved.
- **Explaining unmatched places.** The step 2 summary adds how many unresolved places have candidates (with no exact name match) and how many have none. During confirmation (shared by `roamly-confirm` and `roamly-run`), a place without candidates shows "No candidates found." with a tip to try a local name, an alternative spelling, or a shorter name; a place whose candidates all have other names shows "No exact name match. Review the candidates below." Searching again for a name already searched for that place (equal after `normalize_name`) shows a note that the cached result will be shown again; the search still runs as before. These are display changes only: reasons such as `no_match`, the schema, Nominatim parameters, the cache, and the matching rules are unchanged.
- **Caches.** Each step uses its usual cache under `.roamly_cache/`; `--no-cache` disables all of them. Logging is limited to warnings, so the terminal shows progress lines and short counts only.

### Web API (Implemented, M6.1)

A local JSON API for the coming browser UI, served by `uv run roamly-web` (127.0.0.1:8000, one worker). It reuses the pipeline of `roamly-run`; nothing of claim extraction, place resolution, evidence, or verification is reimplemented.

- **Shared pipeline.** `run_pipeline.py` now has `create_run` (writes `guide.txt` and `run.json`), `prepare_places` (steps 1-2, then stop), and `finish_run` (all steps, resuming like `--resume`). Both read the guide and destination from the run directory, so every consistency and LLM-model check of M5.2 applies. `check_confirmation` is public. `roamly-run` is unchanged and still calls `run_pipeline`. `places_confirm.match_hint` and `initial_searched_names` give the terminal and the API the same hints and repeated-search rule.
- **Workflow.** `POST /api/runs` (guide text and destination; 202 with a server-made `run_id`) starts Phase A in a background thread. The browser polls `GET /api/runs/{id}`. `GET .../places` lists every place with its candidates, hint (`no_candidates`, `no_exact_match`), and manual searches. `POST .../places/{index}/search` searches another name. `PUT .../confirmation` takes one decision per place that needs confirmation (`choose` with `provider_id` and optional `search_name`, or `skip`). `POST .../verify` starts Phase B; `POST .../retry` repeats a failed or interrupted phase. `GET .../results` and `GET .../report.md` are available once the run is completed.
- **Status** (`web.json` in the run directory, written atomically): `preparing`, `needs_confirmation`, `ready_to_verify`, `verifying`, `completed`, `failed`, plus `interrupted`, which is derived: a saved `preparing` or `verifying` whose phase is not running in this process (for example after a restart). The background task updates step and message from the pipeline's `say` lines. `completed` is set only by a successful Phase B, never inferred from `report.md`. A run needing no confirmation goes straight to `ready_to_verify`.
- **Run directories.** `.roamly_runs/web/<run_id>/`, separate from CLI runs. `run_id` is `YYYYMMDD-HHMMSS-<6 hex>`, generated by the server and checked against that pattern; a directory counts as a run only with a `web.json` directly under the web root. No path is ever taken from a request.
- **Concurrency.** One in-process lock per run. Search, confirmation, verify, and retry take it without waiting and answer 409 `run_busy` when it is held; a background phase holds it until it ends. Reads do not lock. All Nominatim requests of the process (automatic lookups and manual searches) go through one shared client behind one lock (`SerializedSearch`), so the one-second interval applies across runs.
- **Place confirmation.** The client sends references only; unknown fields (such as a candidate object or a website) are rejected. A `provider_id` must be among the candidates the server saved for that place: the automatic lookup in `places.json`, or the latest manual search under that exact `search_name` for that place, whose candidates are stored in `web.json`. Confirming never searches again. All decisions are validated together (every pending place exactly once, no automatically resolved place, known candidates), then applied with `confirm_resolution`, checked with `check_confirmation`, and written once to `places.confirmed.json`, which is never overwritten. Manual searches: names of at most 200 characters, explicit requests only, at most 20 per run (failed searches count), with the run's own destination. Candidates carry `website` (the recorded value, as plain text) and `website_url`, a link the browser may open: `safe_url` plus no credentials, no `localhost`, and no non-public IP literal (no DNS lookup), else null. Neither is read back from clients or used for fetching.
- **Results.** A view, not the saved files: destination, the guide text, summary counts, claims in order with label, status, verdict, M4 explanation (completed checks only), a plain `reason_text` (from the report module; never the raw error or `rejected_output`), evidence excerpts with `safe_url` source URLs and retrieval times, the checked page, and an `anchor` `{start, end, occurrences}` in Unicode code points. The first occurrence of the exact `original_excerpt` is anchored (excerpts may span lines). `segments` split the whole guide at every anchor boundary; each piece lists all claims covering it, so overlapping excerpts share pieces.
- **Safety.** Errors are `{"error": {"code", "message"}}` with short messages; pipeline errors lose local paths; unexpected errors become `internal_error` (details only in the server log). Request bodies over 256 KiB get 413. Only `127.0.0.1` and `localhost` Host headers are accepted (400 `invalid_host`), which also blocks DNS rebinding against the API. A Vite dev proxy works either way: by default it forwards the browser's `localhost:5173`, and with `changeOrigin: true` it sends `127.0.0.1:8000`; the port is ignored. Guide text: at most 30,000 characters, line endings normalised as when the CLI reads a file. No CORS headers: the UI is expected behind the dev server's proxy. `POST /api/runs` returns 503 when `ROAMLY_LLM_API_KEY` or `ROAMLY_NOMINATIM_USER_AGENT` is missing.
- **Limits.** One process and one worker only (locks and the running-phase set are in memory); a restart interrupts running phases (retry resumes them). No authentication, no users, no listing or deleting of runs, no CORS. The SSRF residual risk of §9 still applies, so the server must not be exposed beyond the local machine. Anchors use code-point offsets; a JavaScript UI should render `segments` (which carry their text) rather than slice with UTF-16 offsets.

### Frontend (Implemented, M6.2a–M6.4)

A React single-page app in `frontend/`, served in development by Vite on `127.0.0.1:5173`, which proxies `/api` to the API on `127.0.0.1:8000` (no CORS; `changeOrigin` is false, so the API's Host check sees the browser's local Host, and Vite's own host check refuses other names). M6.2a covers creating a run and following Phase A; M6.2b adds place confirmation, starting and retrying verification, and a completion view, so the whole workflow runs in the browser. M6.3 shows the results of a completed run on the same page.

- **Routes.** `/` is the input page (destination and guide, validated like `CreateRunRequest`: at most 200 and 30,000 characters counted in code points, no control characters). `/runs/:runId` is the progress page; the run id in the URL is the only state, so refreshing or reopening the link loads the run again. Ids that do not match the server's pattern are shown as not found without a request.
- **API client.** `api/client.ts` wraps `fetch` and turns every failure into an `ApiError` with a kind (`http` with status and backend `code`, `network`, `invalid_response`, `aborted`). A 5xx without the backend's JSON error body counts as `network`, since the Vite proxy answers an empty 500 when the API is down. Responses are shape-checked before use. Server messages and the status `error` field are never displayed (the latter can contain pipeline details); pages choose their own text from kind and code. Nothing is logged.
- **Polling.** `useRunStatus` polls `GET /api/runs/{id}` every 1.5 s while the status is `preparing` or `verifying` and stops in every other state. The next request is scheduled only after the previous one finishes, so requests never overlap; unmounting or a new run id aborts the request and clears the timer, and late answers are ignored. A failed poll keeps the last known status, marked as possibly out of date, and retries with a growing delay (up to 15 s); a 404 shows "Run not found" and stops.
- **Steps.** Shown from `status`, `phase`, and `step` only, with no estimated percentages or times: preparation (claims, places, place review by the person) and verification (websites, evidence, checks, report). Each step has a written state (Completed, In progress, Waiting for you, Stopped, Not started), not colour alone.
- **Place confirmation.** In `needs_confirmation` the page loads `GET /places` and shows each place that needs a decision with its candidates (name, category, address, area check, and `website_url` as a link only if it is a plain http(s) URL, checked again on the client). The person chooses one candidate, skips the place, or searches another name (`POST /places/{index}/search`; one request per place at a time, usage shown from the API's `searches_used`/`search_limit`, and the limit disables searching). Earlier searches are restored from `places[].searches` after a refresh; unsent choices are not. Automatically resolved places are listed read-only. "Confirm all places" is enabled only when every pending place has a decision, and sends `PUT /confirmation` with references only (`index`, `action`, `provider_id`, and `search_name` for a candidate from a manual search). A 409 reloads the run status; a 422 offers to reload the places.
- **Verification.** In `ready_to_verify`, "Start Verification" sends one `POST /verify` and follows the returned status with the existing polling (a `not_ready` conflict reloads the status). A failed or interrupted run, in either phase, is restarted with `POST /retry` on the same run id, so a failed verification never repeats Phase A. `run_busy` and other errors are explained in the page's own words. A completed run shows its results (below).
- **Results (M6.3).** A completed run loads `GET /results` once (strictly shape-checked; a 409 `not_completed` reloads the status) and replaces the progress steps with: a summary (a generated sentence that puts contradicted details first, never calls a guide with corrections accurate, and never describes unconfirmed details as wrong, plus counts for Needs Correction, Not Confirmed, and Supported); the annotated guide; the selected detail; and a list of all details sorted by priority (Needs Correction, then Couldn't Confirm / Not Checked / Check Unavailable, then Supported, each in guide order) with a filter. Outcomes use plain labels: supported → Supported, contradicted → Needs Correction, insufficient_evidence → Couldn't Confirm, not_verified → Not Checked, failed → Check Unavailable. The guide is rendered from `segments[].text` in order (never sliced with the server's code-point offsets) with `white-space: pre-wrap`, so every character is kept; if the segments do not add up to `guide_text`, the guide is shown unhighlighted. Highlights are inline `<mark role="button">` elements (Enter or Space), styled by outcome with a soft colour and a distinct underline (solid, wavy, dashed, dotted) and numbered; text shared by several claims takes the most serious style and lets the detail switch between them. Claims without an anchor appear only in the list. The detail (side panel on wide screens, native modal `<dialog>` on narrow ones, focus moved to it and returned on close) shows the outcome and its meaning, the excerpt and the checked statement, the model's explanation or the reason there is no result, the evidence (cited first) and the checked page. Explanations and evidence are rendered as plain text; links pass `safeHref` (http(s) only) and open with `rel="noopener noreferrer"`. The Markdown report is a secondary developer download. To keep the page light: the summary is one generated sentence over three compact counts; on wide screens the most actionable detail (first correction, else first unconfirmed, else first supported) is shown beside the guide on load, without moving focus, while narrow screens open nothing until a highlight is tapped; a hint ("Tap highlighted text to see what we found.") sits by the guide; the detail shows the outcome, the short explanation or reason, and the official source, with the guide's wording, checked statement and scope, all evidence excerpts, and retrieval dates under a native `<details>` "View evidence"; and the full list is a collapsed "All checks" `<details>`.
- **Translation for reading (M6.4).** A "Read results in" select in the summary and a "Read in" select in the detail share one state (a React context; remembered in `localStorage` as a convenience). "Original" (the default) makes no request. Another language calls `POST /api/runs/{id}/translations` once per page and language (`useTranslations`; answers kept in memory, a newer choice aborts an older request). Translated explanations and reasons replace the English text with an "AI translation" tag and a "Show original" toggle; translated evidence appears under the original excerpt, which always stays. Failures show a quiet "Translation unavailable … Try again" next to the selects; the originals stay. The backend (`translation.py`) translates exactly the texts `/results` shows, with the configured LLM client (JSON output validated against `TranslationOutput`), in batches of at most 20 texts / 6,000 characters, at most 2,000 characters per text and 40,000 per request, one translation per run and language at a time and two overall. There is no language detection: the model reports `same_language`; English explanations and reasons are not sent for English readers because they are written in English. Each translation must keep the source's numbers (as values), URLs, e-mail addresses, and currency symbols and add no number, else it is dropped ("unavailable"). Checked translations are cached per prompt version, model, language, and text in `.roamly_cache/translations/` (re-checked on read). Errors: 409 `not_completed`, 422 for an unknown language, 503 `not_configured` (only when a model call is needed), 502 `translation_failed` when every model call failed. Nothing of the run is written.
- **PDF export (M6.5).** Browser printing, chosen over a server-side PDF library because it needs no dependency or bundled fonts: system fonts cover Latin, Chinese, and Japanese, and browsers keep links clickable. "Download PDF" mounts `PrintReport` (a portal next to `#root`), adds `roamly-printing` to `<html>` (print CSS then hides the app and shows only the report on A4 with `@page`, break-avoid rules for headers, claim heads, and evidence items, and a CJK-capable font stack), sets the document title as the suggested file name, calls `window.print()`, and unmounts on `afterprint`. The report is built from the loaded results and, for a chosen language, only translations already loaded: if they are still loading or failed, the page says the translated PDF isn't ready and offers the original-language one. Each Roamly text shows its translation (labelled) with the original; every evidence excerpt is printed in the original, with its translation below when there is one, or a note that there is none. The guide is printed from `segments` (claim numbers come from print CSS, so the text stays exact), claims in priority order, links as full URLs that pass `safeHref`. Trade-off: the user saves via the print dialog, and output varies slightly between browsers.
- **Design system.** Tokens in `index.css` (`@theme`): the homepage is a full-viewport photo with a frosted-glass form; other pages are deep forest green with oat cards, a sage accent, and charcoal text, without decoration; text colours meet WCAG AA. Shared `Card`, `Button`, `Notice`, and `Spinner` components; the spinner only turns when motion is allowed, and all animation is disabled under `prefers-reduced-motion`.
- **Tests.** Vitest with jsdom and Testing Library, `fetch` mocked and fake timers for polling; no request reaches a server.

## 9. Security (URL fetching implemented in M3.1; the rest planned)

- **URL fetching (NFR-03):** HTTP(S) only; block private, loopback, and link-local addresses, including after redirects; cap response size and time. Access restrictions are never bypassed. Implemented in `web_fetch.py`: only http/https on default ports and without credentials; `localhost` and every address that is not global (private, loopback, link-local, shared, reserved, multicast, IPv4-mapped) are refused, for the first URL and for each redirect hop, which is followed manually (at most 5); responses are limited to 2 MB and 30 seconds. robots.txt (RFC 9309) is checked for every origin before each request, including redirect hops; see M3.1 below.
- **Residual SSRF risk — DNS rebinding (not prevented):** the host is resolved for the check and again by httpx when it connects, so a name whose DNS answer changes between the two (a public address first, then a private one) can still reach an internal address. SSRF protection is therefore **not complete**. Usage limits until this is fixed: only fetch website values from place data (OpenStreetMap or a person's confirmation), never arbitrary URLs from untrusted users; do not run the fetcher on a host where internal services or a cloud metadata endpoint must stay unreachable, or add network egress rules there. Fix options: (1) a custom `httpcore` network backend whose `connect_tcp` resolves, checks, and connects to the checked IP (TLS still verifies the hostname); `httpx.HTTPTransport` does not accept a network backend, so this needs either the private `_pool` attribute or a small custom transport; (2) a third-party httpx SSRF guard, none of which was mature enough to adopt as of 2026-11; (3) egress filtering at the network level, which is the most robust and needed for any public deployment.
- **Prompt injection (NFR-04):** retrieved and user-supplied text is delimited as data, verification calls expose no tools, outputs are schema-validated, and citations are checked against stored evidence.
- **Secrets and data minimisation (NFR-08):** keys come from the environment only; full user content is not logged unnecessarily.

## 10. Testing and evaluation strategy

| Layer | Purpose | Runs in CI | Status |
| --- | --- | --- | --- |
| Unit | Deterministic logic and model validation | Yes | Implemented |
| Contract | Pipeline steps with `FakeLLMClient`, mocked HTTP, and fixtures; covers acceptance criteria | Yes | Implemented (M1) |
| Recorded | Replay cached real-model responses for prompt regression | Yes | Planned (M1.3) |
| Live | Real APIs and websites, marked `@pytest.mark.live` | No (manual) | Planned |
| Evaluation | Metrics on labelled datasets; reports numbers, not pass/fail | No (manual) | Runner and claim matching implemented (M1.4b); scoring planned |

Evaluation runs are separated from scoring. `roamly-eval run` passes each dataset case through the normal extraction pipeline (`extract_claims`, including the cache and post-processing) and saves one new JSON file per run: the full `ExtractionResult` or the error for each case ID, plus the dataset name, path, and SHA-256, the prompt version and system-prompt hash, the client's non-secret model settings, timestamps, the Git HEAD commit and whether the working tree had uncommitted changes when the run started (`null` when unavailable), and per-case LLM calls, cache hits, and token usage. A failing case is recorded and the run continues. Ground truth is not copied into run files. `roamly-eval show` and `roamly-eval match` read saved runs without calling an LLM. Existing run files are never replaced unless `--overwrite` is given.

Claim matching (`roamly-eval match RUN_FILE`, matcher `matching-v1`) implements the *detection matching* defined in the [annotation guidelines](extraction_annotation_guidelines.md) §5 (version 1.1). It pairs expected and accepted predicted claims one-to-one before any scoring. It refuses to run if the dataset's SHA-256 differs from the one recorded in the run, matches only the cases in the run, and keeps failed cases as failed. A pair is a candidate only when both excerpts overlap in the source; statements are then compared by token overlap with venue names removed. Same-venue candidates with similar statements are confirmed automatically, and a type mismatch requires a higher similarity, so a matched pair can still have a wrong type or scope for strict scoring and Level 2 to report. Candidates with a different venue, only moderate similarity, or a close competitor, including one predicted claim that covers several expected claims, are marked `needs_review` and are not counted as matched or unmatched until a person decides. The result is saved next to the run file with the dataset and run hashes.

Planned follow-ups, recorded here so that scoring is built consistently:

- **Thresholds.** The `matching-v1` similarity thresholds are initial heuristics, checked only on dataset v1 and hand-written test cases, not on large real-world data. Any change to the matching rules or thresholds must bump `MATCHER_VERSION` so results stay comparable.
- **Human review.** Decisions on `needs_review` pairs will be stored in a separate review JSON file keyed by case ID, expected claim ID, and predicted claim ID. Generated matching files are never edited, so matching can be re-run at any time.
- **Merged claims.** Automatic matching stays one-to-one. Scoring must handle a predicted claim that covers several expected claims explicitly and must never count it as several true positives.
- **Two Level 1 views.** Scoring will report detection metrics (all detection matches) and strict extraction metrics (matches that also have the correct venue and claim type), as defined in the guidelines §5.

**Verification evaluation (Phase 0).** `roamly-verify-eval` (`evaluation/verification_*.py`) evaluates verification on `backend/eval_data/verification_v1/`. Each case is one claim with the official page text it must be checked against, stored as a SHA-256-checked snapshot.

- **Running a case.** The runner calls `extract_evidence` and `verify_claims` unchanged, on the snapshot rather than a live fetch. When a case records a place search, the runner also replays it through `resolve_places` with `FakePlaceSearch`, so a run needs no network.
- **Human confirmation.** Confirmation is represented by the confirmed place recorded in the dataset; nothing is guessed.
- **Unsupported claim types.** Claim types the pipeline does not support are reported as `not_checked`, without an LLM call.
- **What is scored.** Only human-reviewed cases are scored. `--include-pending` marks a run as provisional.
- **Outputs.** Each run writes a JSON file, holding every case's evidence, verdict, and usage together with the metrics, and a Markdown report.

Metric definitions and annotation rules are in [verification evaluation](verification_evaluation.md).

**Retrieval evaluation (Phase 1).** `roamly-verify-eval retrieval` chunks each case's snapshots as the pipeline does and ranks the chunks for the claim, with no LLM and no network. It reports the following, which are retrieval figures and not verdict accuracy:

- hit@k: a ground-truth quote lies whole within one of the top-k chunks;
- MRR;
- chunk integrity;
- mean context size.

These are compared against the single-page baseline. `roamly-verify-eval run --retrieval multi-page` runs the verdict evaluation with retrieval. See [retrieval](retrieval.md).

Acceptance criteria are implemented first with synthetic fixtures; live-web tests remain separate, as required by the requirements document.

## 11. Cost control

Fake clients by default in tests, an on-disk response cache, at most three verified claims per run, truncated evidence (top-k passages), recorded token usage per step, and manually triggered live tests and evaluations.

## 12. Decision log

| ID | Date | Decision | Rationale |
| --- | --- | --- | --- |
| D-001 | 2026-10-24 | Use a fixed Python workflow; do not adopt LangGraph for the MVP | The pipeline is linear and the human review pause maps onto HTTP request boundaries; revisit for V2 if loops or tool selection appear |
| D-002 | 2026-10-26 | Backend uses Python 3.12, uv, FastAPI, pytest with a `src/` layout under `backend/` | Simple, reproducible setup; leaves room for a separate frontend |
| D-003 | 2026-10-27 | Milestones M1–M6 map to requirements §11 items 1–6; M0 is the foundation stage. Domain models belong to M0 | Corrects earlier labelling of the domain-model work as "M1" |
| D-004 | 2026-10-27 | Separate untrusted `ExtractedClaim` (LLM output) from validated `Claim` | Keeps a clear trust boundary; downstream code relies on post-processing invariants; skip reasons support failure analysis |
| D-005 | 2026-10-27 | Keep `domain.py` as a single module for now | Few models; split into a package when size justifies it |
| D-006 | 2026-10-27 | DeepSeek is the initial LLM provider for development and the M1 evaluation, accessed only through `LLMClient` and configured via environment variables | Existing API credits; provider independence allows switching to OpenAI or Anthropic later; structured-output support to be verified in M1.3 |
| D-007 | 2026-10-27 | Add ruff for linting and formatting | Low-cost consistency from the start |
| D-008 | 2026-10-29 | Cache validated `ExtractedClaims` in an extraction-level `ExtractionCache` instead of a generic `CachedLLMClient`; re-run post-processing on every hit; no TTL | The key must include the prompt version and response schema, which only the extraction layer knows; caching pre-post-processing output keeps results consistent with current rules; extraction does not depend on time-sensitive facts |
| D-009 | 2026-10-29 | Put extraction orchestration in `pipeline.py` and expose it through the `roamly-extract` CLI; limit input to 30,000 characters | Avoids a circular import between `extraction.py` and `extraction_cache.py`; the limit bounds per-run LLM cost |
| D-010 | 2026-11-18 | Evaluation runner reuses `extract_claims` unchanged and stores predictions as versioned run files separate from scoring; token usage is recorded by wrapping the `LLMClient` | One extraction path for production and evaluation; scoring can be iterated without new API calls; the pipeline needs no evaluation-specific changes |
| D-011 | 2026-11-19 | Claim matching is deterministic and separate from scoring: excerpt overlap is required, statement similarity decides, type and scope differences do not block a match, and uncertain or merged pairs go to `needs_review` instead of being guessed. Annotation guidelines 1.1 define this as detection matching and keep the 1.0 same-type rule as strict extraction scoring. Human review decisions will be stored in separate review files | Keeps detection metrics independent of field errors (a wrong type is a quality error, not a missed claim) while preserving the stricter view; uncertain cases are surfaced for human review rather than silently counted as true or false positives; thresholds are initial heuristics, so the matcher is versioned |
| D-012 | 2026-11-24 | Place resolution (M2.1) is deterministic and conservative: exact match on normalized names, a user-provided destination checked against the candidate's administrative areas, one search per distinct place name, and `resolved` only for a single same-name candidate confirmed inside the destination; everything else is `ambiguous` or `unresolved` with all candidates kept. Search providers sit behind a `PlaceSearch` protocol | A wrong place silently invalidates every later verdict, so uncertainty is surfaced for confirmation instead of guessed; the area check needs no extra API call and is easy to test; Nominatim (M2.2) or a paid provider can be plugged in without changing the resolver |
| D-013 | 2026-11-24 | Use the public Nominatim instance through `NominatimSearch`, with a per-instance one-second request interval, a disk cache of raw responses keyed by base URL and all query parameters, and no automatic retries | Free and sufficient for the few place names in one guide; caching and rate limiting are required by the usage policy; storing raw responses lets mapping fixes apply to cached entries; failed lookups are not cached, so re-running retries them |
| D-014 | 2026-11-24 | Keep extraction and place resolution as two commands joined by a file (`roamly-extract guide.txt > extraction.json`, then `roamly-resolve extraction.json`); the resolution file embeds the extraction result | No change to the M1 CLI; resolution can be re-run with another destination without new LLM calls; later steps need only one file |
| D-015 | 2026-11-24 | Excerpt validation treats any run of whitespace (spaces, line breaks, tabs) as equal to any other; everything else must match exactly. An accepted claim stores the matching source span as `original_excerpt` | Guides wrap lines, and the LLM joins them with spaces, so exact matching rejected correct excerpts (3 of 5 claims in the Porto smoke test). Storing the source span keeps every `Claim` excerpt an exact substring of the source, which evaluation matching and citation display rely on |
| D-016 | 2026-11-24 | Record manual place confirmation in the existing `PlaceResolution`: a new reason `manually_confirmed` (status `resolved`) plus an optional `confirmation` field; confirmation is an interactive terminal menu that writes a new file | Additive and backward compatible (older files load unchanged); later steps treat both kinds of `resolved` alike but can always tell a person's choice from an automatic match; no UI, database, or session state is needed for the MVP |
| D-017 | 2026-11-24 | Official websites are fetched by a dedicated `WebsiteFetcher` into page-level `SourcePage` records (separate from claim-level `Evidence`), with manual redirect handling and a public-address check per hop, standard-library text extraction, and a raw-HTML disk cache without expiry | Keeps retrieval outcomes (fetched, skipped, failed) apart from claim verification; manual redirects are the simplest way to apply the SSRF check to every hop; no new dependencies; caching raw HTML lets text-extraction fixes apply to cached pages |
| D-018 | 2026-11-26 | Respect robots.txt with a minimal RFC 9309 matcher, conservatively (unretrievable robots.txt blocks the origin); make the fetch User-Agent configurable (`ROAMLY_FETCH_USER_AGENT`); do not fix DNS rebinding yet but document it as a residual SSRF risk with usage limits | Site owners' crawl rules are honoured without a crawler framework; the standard-library parser ignores wildcards, which could fetch disallowed pages; a rebinding fix needs private httpx internals or a custom transport, so it waits for an explicit decision |
| D-019 | 2026-11-26 | Extract evidence with one LLM call per page (all its claims), validate excerpts deterministically against the page text, keep `domain.Evidence` unchanged and wrap it in a per-claim `ClaimEvidence` status, and cache raw LLM output per prompt hash | Fewer calls than one per claim; cross-language selection needs the LLM, but only verbatim page spans are accepted, so translations or invented text cannot become evidence; per-claim statuses keep "nothing found" separate from "LLM failed" and "no page"; validation changes apply to cached output |
| D-020 | 2026-11-29 | Verify each claim with one LLM call over only its own M3.2 evidence; three verdicts (`supported`, `contradicted`, `insufficient_evidence`) separate from a process status (`completed`, `not_verified`, `failed`); claims without evidence never reach the LLM; any invalid reference rejects the whole output; cache only validated output | Per-claim calls make it impossible to mix evidence between claims; keeping status and verdict apart stops "could not check" from looking like a fact; a partly invalid answer is not trustworthy, so it is reported, not repaired; `domain.Verdict` is left unchanged until the four-verdict report of the requirements is designed (M5) |
| D-021 | 2026-11-29 | Generate the user report deterministically from the saved verification file, with display labels mapped from M4 results (`insufficient_evidence` shown as Unable to Verify; `not_verified` and `failed` shown separately and not counted as completed); no `Potentially Outdated` | The report must not re-judge claims; keeping "could not check" and "check failed" apart from "not enough evidence" keeps the report honest; requirements labels are used for display without changing the M4 schema |
| D-022 | 2026-12-01 | Run the whole flow in-process from one command, saving every step in a run directory; resume by validating each saved file against its upstream file and the run's inputs, refusing on any mismatch instead of recomputing silently | Stage functions already take and return the saved models, so no subprocesses or new schemas are needed; embedded upstream data makes consistency checks exact without extra state; refusing is safer than guessing which results are still valid |
| D-023 | 2026-12-01 | Serve a local web API that splits the run into Phase A (`prepare_places`), browser confirmation, and Phase B (`finish_run`), running phases in background threads with polling, per-run in-process locks, and status in a `web.json` beside the pipeline files; confirmations reference candidates the server saved and never accept candidate data | Reuses the CLI pipeline and its resume checks unchanged; threads and polling are enough for one local user and survive page reloads; saving search snapshots lets a choice be verified without a new Nominatim request and keeps client-supplied URLs out of the fetcher |
| D-026 | 2026-12-10 | Phase 2 evidence agent: opt-in `--retrieval agent`, a hand-written bounded tool-calling loop per claim with four tools (search links, fetch page, BM25 retrieve, submit chunk ids) using DeepSeek's native function calling. Evidence extraction and verification stay deterministic; failure or any limit falls back to fixed multi-page RAG. No LangGraph or LangChain | One module (about 700 lines including tool schemas, prompt and docstrings) holds the loop with explicit limits, validation and traces; a framework would add dependencies without removing any of them. Restricting fetches to the recorded same-site link index and submissions to retrieved chunk ids keeps the place confirmation, the scope, and citation provenance intact (revisits D-001) |
| D-025 | 2026-12-08 | Phase 1 retrieval. Discover linked pages on the official host only, choosing links by visitor-information keywords with page, depth, and time limits and per-hop scope checks. Chunk the readable text on heading and data-line boundaries. Rank chunks per claim with BM25 plus claim-type topic expansion, and make one evidence call per claim over the top-k chunks with the unchanged prompt. Keep the single-page pipeline as a selectable baseline. No vector database, framework, or embeddings | Facts often live on sub-pages. Keyword links and BM25 are small, deterministic, offline-testable, and need no model download or paid API. Topic words bridge the most common English-to-Portuguese gap. Excerpt validation per retrieved chunk keeps every citation on the page that holds it. A `Retriever` protocol leaves room for embeddings once a reviewed baseline shows they are needed |
| D-024 | 2026-12-02 | Build the browser UI as a React + TypeScript single-page app with Vite, Tailwind CSS, and React Router, using native `fetch`, a small typed client, and plain hooks for polling; serve it in development behind Vite's `/api` proxy | The API already exposes everything as JSON, so a static SPA needs no server-side rendering; a typed client and hooks cover one page of polling without a state or query library; the proxy keeps a single origin, so the API needs no CORS and its local-only Host check still applies |
| D-027 | 2026-12-15 | Phase 3: run locally with Docker Compose as two containers: unprivileged nginx serving the built SPA and forwarding `/api/` to a FastAPI container (one uvicorn worker, one replica, non-root, data in the named volume `roamly-data` at `/data`). Only the frontend is published, on `127.0.0.1:8080`; nginx refuses any Host but `localhost` and `127.0.0.1`, and the API keeps its own `LocalHostOnly` check. Secrets come from `.env` at run time only. GitHub Actions runs the offline backend and frontend checks and builds and smoke-tests both images with placeholder settings; nothing is published | nginx does in production what the Vite proxy does in development, so the API still needs no CORS and no backend code changed; web runs use in-process locks and threads, so more workers or replicas would break them; the volume keeps caches and web runs across restarts. Containers do not fix the DNS-rebinding risk of §9; the only other service on the compose network is the frontend. No registry, cloud deployment, database, or authentication yet |
| D-028 | 2026-12-15 | Phase 4: an MCP server (`roamly-mcp`, official Python SDK as the optional `mcp` extra) over stdio for local clients such as Claude Desktop, as a thin HTTP client of the running Roamly API (`ROAMLY_API_URL`, loopback `http` origins only, no redirects, no proxies). Six tools map onto the existing endpoints: start, status (with the places to confirm), search a place, confirm places, verify or retry, and results (compact summary or the Markdown report). API errors become `isError` tool results with the API's code and a next step. Place decisions are sent by reference only and must come from the user | The API already owns each run: its locks and the running phase live in one process, and a run seen from another process as `preparing` or `verifying` is reported as `interrupted`, so a second owner importing `WebRuns` would misreport and race the web app. Over HTTP there is one owner: runs survive restarts of the MCP client, the LLM key stays in the API's `.env` instead of the client's configuration, and input validation, the Host check, candidate checks, SSRF and robots rules, and safe error messages are all reused unchanged. Costs: the API must be running (`docker compose up`), progress is polled, and the server cannot prove that a decision came from a person (the tool descriptions, the client's approval prompt, and the API's candidate check are the safeguards). stdio needs no port or authentication; Streamable HTTP and remote hosting are out of scope |

## 13. Open questions

- Web search provider and its usage terms.
- ~~Frontend approach~~ — decided: React + TypeScript (D-024).
- Deployment target (beyond local Docker, D-027) and the LLM provider used for deployment.
- Initial language and destination coverage.
- Whether reports persist across sessions in the first release.
- Exact verdict aggregation rules, including handling of unknown publication dates and conflicting sources.
