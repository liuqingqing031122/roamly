# Multi-page evidence retrieval (Phase 1)

**Related:** [Architecture](architecture.md) §5, §9, §12 (D-025) · [Verification evaluation](verification_evaluation.md)

Before Phase 1, Roamly read only the homepage of each confirmed place and sent the whole page to the evidence-extraction model. Opening hours, ticket prices, and booking rules often sit on sub-pages, so they were never seen. Phase 1 adds a small retrieval step:

```
Claim → confirmed place → page discovery → fetch pages → chunking → BM25 retrieval (per claim)
      → evidence extraction (unchanged prompt) → verification (unchanged) → verdict + citations
```

The single-page pipeline is kept unchanged as the comparison baseline (`--retrieval single-page`).

## 1. Page discovery (`site_crawl.py`)

The homepage is fetched exactly as before. Its links are then filtered, and a few are fetched with the same `WebsiteFetcher`, so the same safety checks, robots.txt rules, size limits, and page cache apply.

| Rule | Detail |
| --- | --- |
| Scope | Same host as the homepage's final URL, ignoring `www.`. Every request, including each redirect hop, must stay in scope; otherwise the page is skipped as `out_of_scope` and the off-site URL is never requested. A cached page whose final URL is off-site is refused the same way. |
| Safety | Inherited from the fetcher: http(s) only, default ports, no credentials, every host must resolve to public addresses (checked per hop), 2 MB and 30 s per page. |
| robots.txt | Checked for every request (RFC 9309, as in M3.1). |
| Relevance | A link is followed only if its text or URL path contains a visitor-information word: hours, closures, tickets, prices, reservations, visit, FAQ, in EN/PT/ES/FR/IT/DE (`text_terms.LINK_TERMS`). Links to files (PDF, images, ...) are never followed. |
| Limits (`CrawlSettings`) | `max_extra_pages` 4, `max_depth` 1, `max_links_per_page` 300, `site_time_budget_seconds` 60. Requests are sequential. |
| Duplicates | Each URL is requested at most once per place. A page whose final URL or text equals one already kept is dropped. |
| Failures | A failed linked page is logged and ignored. With no relevant links, or when all of them fail, the result is exactly the single-page result. |

Every relevant link and what happened to it (`fetched`, `duplicate`, `skipped`, `failed`, `not_attempted`) is saved in `pages.json` as `crawl_log`. Linked pages are ordinary `SourcePage` records with `page_role: "linked"`, `found_on`, `link_text`, and `depth`.

## 2. Chunking (`chunking.py`)

Chunking works on the readable text (one block per line), so it applies to live pages and to stored snapshots alike.

- A heading-like line (short, no sentence punctuation, no times, prices, or day names) starts a new section once the current section has content.
- A data line (a digit, a currency sign, or a weekday or month name) never starts a section. A schedule, its exceptions ("exceto 25 de dezembro"), and a price list therefore stay with their heading.
- Sections are packed into chunks of about 600 characters. Only a section longer than 1,200 characters is split, and then on line boundaries.
- Every chunk is an exact span of the page text, with `char_start`/`char_end`, the page URL and title, and a stable id derived from the URL, the position, and the text.

## 3. Retrieval (`retrieval.py`, `text_terms.py`)

- **Query.** The query is built from the claim's statement and scope, with weight 1. The topic words of the claim type are added with weight 0.5; for `opening_hours`, for example, these include *horário*, *aberto*, *todos os dias* and the weekday names. This is how an English claim can match a Portuguese page.
- **Tokens.** Text is lower-cased and accents are removed. Times are normalised ("7pm" → 19, "09h00" → 9, 0), a light plural `-s` is stripped, and a small multilingual stopword list is removed.
- **BM25.** Okapi BM25 (k1 = 1.2, b = 0.75) runs over the chunks of the claim's own place only, with the page title indexed alongside each chunk. Chunks with no matching term are never returned, and ties keep page order.
- **Interface.** `Retriever.retrieve(query, chunks, top_k) -> list[ScoredChunk]`. `Query.text` holds the plain claim text, so an embedding or hybrid retriever can implement the same protocol without changes to the callers.
- **Trace.** Each `ClaimEvidence` stores a `RetrievalTrace` with:
  - the settings;
  - the pages searched;
  - the number of chunks;
  - the query terms;
  - each hit: rank, score, chunk id, URL, offsets, matched terms, and the evidence ids taken from it.

## 4. Evidence and citations (`evidence.extract_evidence_retrieved`)

- **One call per claim.** For each claim, the top-k chunks (default 5) are joined in page order, separated by a blank line, and sent with the unchanged `evidence-v1` prompt in a single LLM call.
- **No call without a match.** If no chunk matches the claim, the result is `none_found` and no LLM call is made.
- **Validation.** An excerpt is accepted only if it occurs entirely within one retrieved chunk. An excerpt that spans two chunks, or that comes from a chunk that was not retrieved, is rejected as `excerpt_not_found`.
- **Citations.** Each `Evidence` carries the URL, title, and download time of the page its chunk came from. Verification is unchanged, so a verdict's `source_urls` point to the page that holds the cited text.
- **Statuses.** `page_unavailable`, `failed`, and `none_found` keep their earlier meanings. The record's `source_url` is the homepage.

**Trade-off.** The app now makes one evidence call per claim instead of one per page. Each call is much smaller, though: up to 5 chunks of about 600–1,200 characters, against up to 30,000 characters of page text before. The verdict semantics and the human confirmation step are unchanged.

## 5. Running

```bash
uv run roamly-run guide.txt --destination "Porto, Portugal"                          # multi-page (default)
uv run roamly-run guide.txt --destination "Porto, Portugal" --retrieval single-page  # baseline
```

- **Web server.** The web server reads `ROAMLY_RETRIEVAL` (`multi-page`, the default, or `single-page`).
- **Recorded settings.** The settings are saved in `pages.json` (`crawl`) and `evidence.json` (`retrieval`).
- **Resuming.** `--resume` with another mode or other settings is refused. Runs made before Phase 1 resume only with `--retrieval single-page`.

**Evaluation (offline, no LLM):**

```bash
uv run roamly-verify-eval retrieval --include-pending           # hit@k, MRR, context size; PROVISIONAL
uv run roamly-verify-eval run --retrieval multi-page --top-k 5  # verdicts with retrieval (LLM calls)
```

## 6. Known limitations

- **Lexical retrieval does not translate.** Words that are neither in the claim nor in the topic lists only match themselves. For example, "wheelchair" never matches *cadeira de rodas*. The topic lists are hand-written and incomplete.
- **Look-alike passages.** Text that resembles the claim can outrank the real evidence, such as the customer-support hours on the Lello homepage when the claim is about opening hours. Retrieval keeps the right chunk in the top 5 on the current data, but telling the two apart is left to the model.
- **Small, homepage-only evaluation data.** The Phase 0 dataset contains homepage snapshots only, so page discovery is tested with offline fixtures, not on real sites.
- **Pages rendered by JavaScript** have no readable text and are not crawled further.
- **Duplicate redirects.** A link that redirects to a page already fetched is downloaded again before it is recognised as a duplicate.

## 7. Embeddings (not implemented)

A multilingual embedding retriever would address the translation gap directly, for example matching "wheelchair access" with *acesso para cadeiras de rodas*. It could be added behind the same `Retriever` protocol, alone or as a hybrid with BM25.

It is not part of Phase 1 for three reasons:

- it needs either a model download (hundreds of MB) or a paid embedding API;
- BM25 with topic expansion already keeps the evidence in the top 5 on the current, provisional data;
- there is no reviewed baseline yet to show that it would help.

Revisit it once the reviewed baseline shows retrieval misses that are caused by vocabulary.
