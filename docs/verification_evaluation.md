# Verification evaluation (Phase 0 baseline)

**Related:** [Architecture](architecture.md) §10 · [Extraction annotation guidelines](extraction_annotation_guidelines.md)

This evaluation measures how well Roamly verifies a travel-guide claim against official evidence. It gives a baseline for later changes (more claim types, multi-page retrieval, an agent) to be compared against. It is small on purpose and runs from the command line; there is no dashboard.

## 1. What is evaluated

Each case gives the pipeline one claim and the official page the claim must be checked against. The runner calls the production stage functions unchanged:

1. **Place resolution** (`resolve_places`). This runs only when the case records a real place search, and it replays the recorded candidates offline.
2. **Evidence extraction** (`extract_evidence`) on the frozen page text.
3. **Verification** (`verify_claims`).

The evaluation covers verification only. Claim extraction has its own evaluation (`roamly-eval` with `extraction_eval_v1`), so here the claims are given rather than extracted. Page fetching is replaced by stored snapshots, which keeps every run reproducible and free of network access.

**Human confirmation.** Roamly never verifies a place that a person has not confirmed. In the evaluation, that confirmation is recorded in the dataset (`place.confirmed_name` and `place.source_ids`), and verification always uses it. Nothing is guessed. When a case also records the place search (`place.resolution`), the automatic step is scored on its own: it either resolved correctly, resolved to a wrong place, or left the place for a person.

**Claim types the pipeline does not check yet.** An example is `admission_pricing`. These cases are kept in the dataset and reported as `not_checked`, without any LLM call. They show the gap that Phase 1 is meant to close, measured on the same cases.

## 2. Files

```
backend/eval_data/verification_v1/
  dataset.json                 cases, sources, and review state
  sources/*.txt                frozen readable text of each official page
backend/eval_runs/             run outputs (JSON + Markdown), not committed
```

Each snapshot is the readable text that `web_fetch.extract_text` produced from the page, byte for byte as the pipeline read it. Its SHA-256 is stored in `dataset.json` and checked on every load. The SHA-256 of `dataset.json` therefore identifies the whole dataset version, and every run records it.

Snapshots contain text from third-party websites. Check whether you may publish them before you make the repository public.

## 3. Case format

```json
{
  "id": "ver-007",
  "categories": ["opening_hours"],
  "input": {"guide_text": "Livraria Lello opens at 10am.", "destination": "Porto, Portugal",
            "origin": "written_for_evaluation"},
  "claim": {"place_name": "Livraria Lello", "claim_type": "opening_hours",
            "original_excerpt": "Livraria Lello opens at 10am.",
            "normalized_statement": "Livraria Lello opens at 10am.", "scope": []},
  "place": {"confirmed_name": "Livraria Lello", "source_ids": ["lello-home"], "resolution": null},
  "expected": {"verdict": "contradicted",
               "evidence": [{"source_id": "lello-home",
                             "quote": "Livraria Lello\naberto diariamente, 09:00 - 19:30"}],
               "rationale": "The bookshop opens at 09:00, not 10am."},
  "review": {"status": "pending_review", "reviewer": null, "reviewed_at": null, "notes": "..."}
}
```

- `categories` takes one or more of the following values: `opening_hours`, `closing_days`, `reservation`, `admission_pricing`, `ambiguous_place`, `insufficient_evidence`. They are used for the per-category breakdown.
- `input.origin` records where the guide text came from:
  - `real_run`: text that was checked with Roamly.
  - `written_for_evaluation`: a short sentence written for this dataset.
- `claim.original_excerpt` must occur in `input.guide_text`. Runs of whitespace count as equal.
- `place.resolution` is optional. It holds the provider's recorded candidates and `correct_candidate_ids`. An empty list means that none of the candidates is the right place.
- `expected.evidence` holds exact passages of the case's snapshots, again with runs of whitespace counting as equal. When several passages would each justify the verdict, list them all; a match with any one of them counts.

**Validation.** `roamly-verify-eval check` rejects the whole file if any of the following is true:

- a field is unknown or a value is malformed;
- two cases or two sources share an id;
- an excerpt or quote is not in its text;
- a snapshot is missing or has changed;
- a `reviewed` case is incomplete.

## 4. Ground truth and annotation rules

### 4.1 Principles

- **Ground truth is the expected verdict for the snapshot.** It is what a careful person concludes from that official text as it was retrieved, not what is true about the venue today.
- **Large-language-model (LLM) output is never ground truth.** A case drafted with AI help stays `pending_review` until a person has checked the verdict, the quotes, and the rationale against the snapshot.
- **Only `reviewed` cases are scored.** A `pending_review` case is used only in an explicitly provisional run (`--include-pending`), and the report then carries a warning. A `rejected` case is never used and needs a note explaining why.

### 4.2 Verdicts

These follow the verification semantics:

- **`supported`**: the snapshot supports the whole claim, including every qualifier (days, times, "only", "online", "in advance").
- **`contradicted`**: the snapshot states something incompatible with the claim for the same place, period, and conditions.
- **`insufficient_evidence`**: anything else. This includes partial or ambiguous evidence, and information that is missing. Missing information is not a contradiction.

For `supported` and `contradicted`, give at least one quote. For `insufficient_evidence`, leave `evidence` empty and describe any partly relevant passages in the `rationale`.

### 4.3 Inference from schedules

A complete weekly schedule that omits a day (for example, "Monday to Saturday 9:00–23:00") can be read as saying that the place is closed on the omitted day. The draft cases ver-005 and ver-015 use this reading and flag it. The reviewer decides whether the reading holds and either keeps the label or changes it to `insufficient_evidence`. Whatever is decided, apply it the same way to every case.

### 4.4 Watch for traps

Some text on a page looks like the claim but describes something else. For example, customer-service hours are not opening hours, and "free entry" for an event does not mean free entry to the venue. Cases that test this say so in their review notes.

## 5. Metrics

Every ratio is reported with its numerator and denominator. When the denominator is 0, the value is shown as "n/a" and never as 0.

### 5.1 Definitions

| Metric | Definition | Status |
| --- | --- | --- |
| Verdict accuracy | predicted verdict = expected verdict, over all scored cases; no verdict counts as wrong | Reliable once cases are reviewed |
| Verdict rate (coverage) | cases with any verdict / scored cases | Reliable |
| Accuracy when a verdict is given | correct / cases with a verdict | Reliable |
| Confusion matrix | rows: expected verdict; columns: the three verdicts and "no_verdict" | Reliable |
| Per-verdict precision and recall | standard, per verdict label | Reliable, but small n |
| Unable-to-verify rate | predicted `insufficient_evidence` or no verdict, with a breakdown | Reliable |
| Evidence retrieval recall | cases with ground-truth quotes (and a checked claim type) where any retrieved excerpt matches a quote | Depends on the human quotes |
| Citation support | `supported`/`contradicted` predictions on cases with quotes where a cited excerpt matches a quote | Depends on the human quotes |
| Citation validity | cited excerpts that occur in the case's snapshots | Reliable; guaranteed by the pipeline's own validation, so it works as a regression check |
| Place resolution | among cases with a recorded search: resolved correctly, resolved wrongly, or left for a person | Reliable; deterministic and offline |
| LLM calls and tokens | from the provider's reported usage | Reliable |
| Latency | per case, evidence extraction and verification only, for cases that made an LLM call | Reliable for this scope |
| Cost | tokens × the prices given with `--input-price` and `--output-price` (USD per million tokens) | Only when prices are given; the cheaper price for cached input is ignored |

### 5.2 Predicted labels without a verdict

| Label | Meaning |
| --- | --- |
| `not_checked` | The claim type is not supported by the pipeline. |
| `not_verified` | No evidence could be checked, for example because evidence extraction failed. |
| `failed` | The verification step failed. |
| `error` | The case raised an exception. |

### 5.3 How an excerpt matches a quote

An excerpt matches a quote when, after runs of whitespace are collapsed, one contains the other. Matching compares text, not position. A short excerpt that appears several times on a page therefore matches wherever it appears.

### 5.4 Not computed

- End-to-end latency, including page fetching and place search.
- Confidence intervals; the dataset is too small.
- Anything about claim extraction; that is covered by the extraction evaluation.

## 6. Review workflow

1. Run `uv run roamly-verify-eval check` from `backend/`. It lists every case with its status and anything it still lacks.
2. For each case, open the snapshot in `eval_data/verification_v1/sources/` and read the claim. Then decide the verdict yourself, following §4.
3. Fix `expected.verdict`, `expected.evidence`, or `expected.rationale` if needed. Then set the review fields:

   ```json
   "review": {"status": "reviewed", "reviewer": "<name>", "reviewed_at": "YYYY-MM-DD", "notes": "..."}
   ```

   To exclude a case, use `"status": "rejected"` and give the reason in `notes`.
4. Run `check` again. A reviewed case that is incomplete makes the file invalid, with a message naming the case.
5. When labels change after a baseline run, increase `version` in `dataset.json`.

## 7. Running

From `backend/`:

```bash
uv run roamly-verify-eval check                      # validate; no LLM, no network
uv run roamly-verify-eval run                        # reviewed cases only
uv run roamly-verify-eval run --include-pending      # PROVISIONAL, for a dry run of the setup
uv run roamly-verify-eval run --case ver-007 --case ver-012
uv run roamly-verify-eval run --input-price <USD/M> --output-price <USD/M>
uv run roamly-verify-eval report eval_runs/<run>.json   # render the Markdown again, offline
uv run roamly-verify-eval run --retrieval multi-page    # Phase 1: BM25 over chunks instead of the whole page
uv run roamly-verify-eval retrieval --include-pending   # Phase 1: retrieval hit@k, offline, no LLM
```

**Before a run.** `run` needs `ROAMLY_LLM_API_KEY`, like the other commands. Before it makes any call, it prints the maximum number of calls (about two per checkable case) and asks for confirmation. Pass `--yes` to skip the question, for example in a script. Responses are cached in `.roamly_cache/evidence` and `.roamly_cache/verification`, so a second run with the same prompts and model costs nothing. Use `--no-cache` to make every call again.

**Output.** Each run writes `eval_runs/<dataset>__<version>__<timestamp>.json`, which holds every case's evidence, verdict, usage, and the metrics, together with a Markdown report next to it.

**Comparing runs.** Compare runs only when they share a dataset SHA-256. Each run also records the following, which tell you what changed between two runs:

- the prompt versions and their hashes;
- the model settings, which never include the API key;
- the Git commit, and whether there were uncommitted changes.

## 8. Limitations

- The dataset is small: 26 cases from the official homepages of three venues in Porto, all in Portuguese. Per-category numbers rest on two to eleven cases.
- In the default single-page mode, the pipeline reads one page per claim (the first source). Phase 1 adds `run --retrieval multi-page`, which retrieves the top-k chunks of all of a case's snapshots. The snapshots are homepages, though, so discovery of linked pages is not exercised by this dataset (see [retrieval](retrieval.md)).
- Each claim is verified on its own. In the app, evidence extraction sees all of a page's claims in one call, which can give slightly different results.
- Expected verdicts describe the snapshots of 2026-11-26. They are not a statement about the venues today.
