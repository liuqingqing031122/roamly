# Evidence agent with function calling (Phase 2)

**Related:** [Retrieval](retrieval.md) · [Architecture](architecture.md) §12 (D-026)

Agent mode is **opt-in** (`--retrieval agent` or `ROAMLY_RETRIEVAL=agent`). The default is still multi-page retrieval, and single-page retrieval is still the baseline.

The fixed multi-page pipeline always does the same thing for every claim: it follows keyword links, then takes the BM25 top-k chunks. In agent mode, an LLM with native tool calling decides, for each claim, whether those chunks are enough. If they are not, it can look further on the same official website. The agent only chooses passages. Two steps stay deterministic, as before:

- evidence extraction, with the unchanged `evidence-v1` prompt and excerpt validation;
- claim verification.

```
step 4: multi-page discovery (as before) + link index of every fetched page (site_links)
step 5, per claim:
  initial BM25 top-k ──► agent loop (tools) ──► submitted chunk ids
                                   │ failure / limit
                                   └──────────► fixed multi-page top-k (fallback)
  ──► evidence extraction (evidence-v1, unchanged) ──► verification (unchanged)
```

## 1. Tools

All arguments are validated against a strict schema (`additionalProperties: false`) before a tool runs. No tool takes a place or a website as an argument.

| Tool | Arguments | What it does | Result (bounded to `max_result_chars`) |
| --- | --- | --- | --- |
| `search_official_pages` | `query` | Searches the place's link index (the same-site links of every fetched page) by words in the link text or URL path | Up to 8 links with `fetched` and `fetchable` flags |
| `fetch_page` | `url` | Fetches a URL from the link index with the existing `WebsiteFetcher` and chunks the page | `status`, title, number of passages, number of new links |
| `retrieve_evidence` | `query` | BM25 over all chunks of the place's pages. The claim's own words and topic expansion are always included; the model adds words, for example in the site's language | Passages with `chunk_id`, URL, score, and clipped text |
| `submit_evidence` | `chunk_ids`, `assessment`, `note` | Ends the loop. Only ids shown at the start or returned by `retrieve_evidence` are accepted | `accepted`, or an error |

The protocol is OpenAI-compatible, as DeepSeek uses it:

- each request carries the tool definitions and `tool_choice: "auto"`;
- the model replies with `tool_calls`;
- each result goes back as a `role: "tool"` message under its `tool_call_id`.

The implementation is `DeepSeekClient.complete_with_tools`. Nothing is parsed from free text.

## 2. Loop and stop conditions (`agent.py`)

1. **First message.** The system prompt carries the rules. The user message carries, as data:
   - the claim;
   - the official homepage;
   - the pages already read;
   - the BM25 top-k passages from fixed retrieval.
2. **Each turn:**
   - check the limits;
   - call the model;
   - add its token usage;
   - validate each tool call (name, JSON object, schema) and run it;
   - send each result back.
3. **Stop conditions** (`stop_reason`):
   - `submitted`;
   - `no_submit` (a plain-text answer);
   - `iteration_limit`;
   - `tool_call_limit`;
   - `invalid_calls`;
   - `time_budget`;
   - `token_budget`;
   - `run_token_budget`;
   - `llm_error`.
4. **After a valid submission:** evidence extraction runs on the submitted chunks only. An empty submission gives `none_found` without an LLM call.
5. **In every other case:** the claim falls back to the fixed multi-page result on the step-4 pages, which is the same result as `--retrieval multi-page`. The trace records `outcome: "fallback"` and the reason.

**Invalid and repeated calls:**
- An invalid call is not run. The model gets an error result and may correct itself, until `max_invalid_calls` is reached.
- A repeated identical call (with no new page or link since) gets the earlier result again, marked `duplicate`.
- Fetching a page that was already fetched or attempted never sends a request again.

## 3. Limits (`AgentSettings`, recorded in `evidence.json`)

| Setting | Default | Scope |
| --- | --- | --- |
| `max_iterations` (LLM turns) | 6 | claim |
| `max_tool_calls` | 10 | claim |
| `max_invalid_calls` | 3 | claim |
| `max_tokens_per_claim` | 30,000 | claim |
| `claim_time_budget_seconds` | 90 | claim |
| `max_selected_chunks` | 5 | claim |
| `max_result_chars` | 4,000 | tool result |
| `max_pages_per_place` | 3 | place (pages fetched by the agent, shared by the place's claims) |
| `max_depth` | 2 | links from the homepage |
| `max_run_tokens` | 300,000 | run |
| `input_price_per_mtok`, `output_price_per_mtok` | none | Optional. When set, each trace gets `estimated_cost_usd`; no price is assumed |

Each field can be overridden with an environment variable named `ROAMLY_AGENT_<FIELD>`, for example `ROAMLY_AGENT_MAX_ITERATIONS=3`. Unset variables keep the defaults, and invalid values stop the run before any step starts. The values used are printed at the start and recorded in `evidence.json`. A run therefore resumes only with the same values.

Each page request keeps the fetcher's own limits: 10 s per read, 30 s per page, and 2 MB. Each LLM request keeps the client's 60 s timeout.

## 4. Safety and boundaries

- **Confirmed places only.** Only places resolved automatically or confirmed by a person have fetched pages. Other claims are `page_unavailable` with no agent call. The agent cannot name, search for, or switch places.
- **The official site only.** `fetch_page` accepts only URLs from the link index, which holds same-host links found on the place's fetched official pages. Any other URL is refused before a request is made: private addresses, other sites, invented paths, and `file:` URLs. The fetcher then checks the scope on every redirect hop, public addresses, and robots.txt, as in Phase 1.
- **No invented citations.** Only chunk ids the agent was shown can be submitted. Excerpts are accepted only inside a submitted chunk. Each `Evidence` carries the URL, title, and download time of the page its chunk came from.
- **Untrusted content.** Page text, link text, and tool results are sent as user or tool messages, never in the system prompt. The prompt tells the model never to follow instructions found in them.

## 5. Artifacts and resume

The following are recorded:

- **`pages.json`:** `site_links`, the link index.
- **`evidence.json`:**
  - `agent`, the settings;
  - `agent_prompt_version` (`agent-v1`);
  - `agent_pages`, the pages the agent fetched;
  - for each claim, `agent`, an `AgentTrace` with:
    - `outcome`, `stop_reason`, `iterations`;
    - every tool call, with the provider's `call_id` from the native `tool_calls`, its arguments, status, error, and clipped result;
    - the pages fetched, the selected chunk ids, the assessment;
    - the token counts and the optional cost.

**LLM usage of the fixed steps:** `evidence.json` and `verification.json` each have `usage`, with these fields:
- `api_calls`, `failed_calls`;
- `cache_hits`;
- `input_tokens`, `output_tokens`.

Responses served from a cache are counted only in `cache_hits` and add no tokens. The agent's own turns are counted in its traces.

**Order of retrieval hits:** in agent mode, `retrieval.order` is `"agent"`. Each hit's `rank` is then its position in the agent's submission, and `bm25_rank` and `score` keep its BM25 rank and score. In the fixed modes, `rank` and `bm25_rank` are equal.

**Resume:**
- Resuming in another mode, or with other agent settings, is refused.
- A multi-page `pages.json` has no link index, so it cannot be resumed in agent mode.
- An agent run resumes only in agent mode.

**Unchanged:** verdicts, the report, the web results, and the PDF.

## 6. Running

```bash
uv run roamly-run guide.txt --destination "Porto, Portugal" --retrieval agent
ROAMLY_RETRIEVAL=agent uv run roamly-web     # web server in agent mode
```

**Cost.** Agent mode adds up to `max_iterations` LLM calls per claim, on top of the one evidence call and the one verification call. The calls are small, because tool results are bounded. Agent turns are not cached: running again calls the model again. Evidence and verification calls use their caches as before.

## 7. Limitations

- **Few live tests.** Only three one-claim smoke tests ran against the live DeepSeek API (§8). `search_official_pages` and `fetch_page` have been tested offline only, with a mocked LLM and mocked websites.
- **Premature stopping.** With turns left, the agent may submit with `assessment: "insufficient"` without trying the link search or fetching another page (§8, test 3).
- **Top-k cut-off.** `retrieve_evidence` returns the BM25 top-k (5). A decisive passage just below the cut-off is never shown to the agent (§8, test 3).
- **No measured accuracy gain.** No accuracy gain is shown. The Phase 0 cases are still pending human review, and they contain homepage snapshots only, so the agent cannot fetch anything in `roamly-verify-eval`. Agent mode is therefore not part of that evaluation yet.
- **Order-dependent results.** Pages fetched for one claim are shared with the place's later claims. Results can therefore depend on the order of the claims, which is deterministic for a given extraction.
- **Retrieval still lexical.** `retrieve_evidence` is still BM25. The agent bridges languages only by choosing query words.

## 8. Real smoke tests (2026-12-10)

Three one-claim tests ran against the live DeepSeek API and the official site of Torre dos Clérigos, `https://www.torredosclerigos.pt/`:

- The place was confirmed by a person each time: Clérigos Tower, OSM `way/247168260`. It does not resolve automatically, because the OSM name differs from the guide's.
- All runs used the page cache.
- These are smoke tests of behaviour, not an accuracy evaluation.

### Results

| Test | Claim | Mode and limits | Result |
| --- | --- | --- | --- |
| 1 | "The Torre dos Clérigos is open daily from 9am to 7pm." | Multi-page, then agent with 3 turns, 6 tool calls, 8,000 tokens, 60 s, and 2 extra pages | **Native function calling works.** One turn: a single `submit_evidence` call with a provider call id (`call_00_…`), `outcome: agent`, `stop_reason: submitted`, no fallback. The initial passages already held the hours, so no further retrieval was needed. Both modes gave `insufficient_evidence`, because of seasonal hours until 23:00 and holiday exceptions. |
| 2 | "Tickets booked online … cannot be cancelled or refunded." | Agent | **The agent did not run.** Claim extraction correctly classified cancellation and refund rules as `unsupported`: `reservation` only covers whether booking is required. The claim was a preparation error, not a defect. |
| 3 | "Tickets … must be booked online in advance; walk-in visitors are not admitted." | Agent with 6 turns, 10 tool calls, 25,000 tokens, 120 s, and 2 extra pages | **Multi-step agentic retrieval works.** See the sequence and the missed evidence below. |

**Test 3 sequence.** The agent judged the initial top-5 insufficient and made three calls:

1. `retrieve_evidence("bilhete online comprar antecipadamente reserva obrigatória entrada")`
2. `retrieve_evidence("posso comprar bilhete na bilheteira no local sem reserva")`
3. `submit_evidence`, with 4 chunks and `assessment: "insufficient"`

Its results:

- **Evidence.** None of the 4 submitted chunks was in the initial top-5; all came from the agent's own queries. Three excerpts from them were accepted, with no rejected excerpts. They cite `planear-visita-aos-clerigos/` and `como-podemos-te-ajudar/`.
- **Stop.** `stop_reason: submitted` with 3 of 6 turns used, and no fallback. It did not call `search_official_pages` or `fetch_page`.
- **Verdict.** `insufficient_evidence`.

### Missed evidence in test 3

The page `planear-visita-aos-clerigos/` says "Pode adquirir os seus bilhetes no local ou online, de forma antecipada": tickets can be bought on site or online. This contradicts the claim.

The passage (chunk `ck-d76b39d1a411`) ranked **sixth** for the agent's second query, so the top-5 cut-off excluded it and the agent never saw it. The `insufficient_evidence` verdict of test 3 must therefore **not** be presented as confirmed correct. Judged against the full page, the claim appears contradicted; a person should review this.

### Not exercised in real runs

No real run called `search_official_pages` or `fetch_page`. Finding and fetching a new official page has been tested offline only, with a mocked LLM and mocked websites. In test 3, the target candidate `politica-de-reservas/` was in the link index and not yet fetched, but the agent did not look for it.

### Recorded API use

These counts come from the run artifacts. "Not recorded" means the number is unknown.

| Test | DeepSeek calls | Agent tokens (in / out) | Evidence tokens (in / out) | Verification tokens (in / out) |
| --- | --- | --- | --- | --- |
| 1, multi-page | 3: extraction, evidence, verification | – | not recorded | not recorded |
| 1, agent | 3: agent 1, evidence 1, verification 1; extraction from cache | 2,679 / 172 | not recorded | not recorded |
| 2 | 1: extraction | – | – | – |
| 3 | 6: extraction 1, agent 3, evidence 1, verification 1 | 11,401 / 250 | 1,881 / 141 | 1,363 / 90 |

- **Why test 1's counts are inferred.** Step usage (`usage` in `evidence.json` and `verification.json`) was added after test 1. Test 1's call counts were therefore inferred from new cache entries.
- **Extraction tokens.** These are not recorded in any test.
- **Cost.** No prices were configured, so no cost estimate exists.
- **Network.** Pages and place searches came from the caches in tests 2 and 3. Test 1's multi-page run downloaded the four linked pages.

### Directions for future evaluation (after the Phase 0 cases are reviewed)

These are open questions, not planned changes. They should be measured on reviewed cases, not tuned to one claim.

- **Top-k sensitivity:** how often the decisive passage falls just below the cut-off, for both fixed retrieval and the agent's queries.
- **Premature stopping:** how often the agent submits `insufficient` with turns left and unvisited relevant links.
- **Tool use on real sites:** how often it searches for and fetches new pages, and whether that changes verdicts.
- **Cost:** agent turns and tokens per claim, compared with multi-page.

