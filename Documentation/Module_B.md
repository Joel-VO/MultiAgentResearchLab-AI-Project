# Module B: Literature and Knowledge Base (Technical Documentation)

Project: Multi-Agent Research Laboratory and Peer-Review Board (Group 5)

## 1. Scope

| Part | Files | Responsibility |
|---|---|---|
| B0 | `manifest.py`, `clients.py`, `seeds.py`, `references.py`, `fulltext.py`, `dedupe.py`, `embed.py`, `assemble.py`, `pipeline.py` | Data acquisition: seeds, references, full text, dedup, embeddings |
| B1 | `b1_discovery.py` | Best-first citation expansion under a hard paper budget |
| B2 | `quote_check.py`, `b2a_review.py`, `b2b_review.py`, `b2_merge.py`, `compare_models.py` (+ `b2a_step.py`, `b2/pipeline.py`) | LLM paper reviews with verified evidence |
| Contract | `interface.py` | B to C interface (`KBHandle`, `KnowledgeBase`, `ModuleBResult`) |
| Integration | `module_b.py` | `run_module_b()` chaining B0, B2, B3, B4 |

Not part of this document: B3 (graph construction: `b3_graph.py`, `b3_normalize.py`) and B4 (conflict detection: `b4_conflicts.py`, `b4_openreview.py`), which are a teammate's steps; `module_b.py` only calls them.

## 2. Architecture

Module B turns a research topic and a few seed papers into a knowledge base: a set of relevant papers, a vector for each paper, a structured review for each paper, a graph, and a list of conflicts. Work is done in steps; every step reads and writes files in `runs/<run_id>/` and is wrapped by the manifest (3.1), so each step can be re-run or inspected on its own.

```
ResearchRequest (topic, seed_papers, budget)
        |
        v
+====================== run_b0  (B0 + B1) ===========================+
| [1] b0_seeds -------> seeds.json                                    |
|        |                                                            |
| [2] b0_references --> references.json                               |
|        |                                                            |
| [B1] b1_discovery --> discovery.json      (reads 1 and 2)           |
|        |                                                            |
| [3] b0_fulltext ----> fulltext/           (reads 1)                 |
|        |                                                            |
| [4] b0_dedupe ------> canonical_papers.json, alias_map.json,        |
|        |              dedupe_log.json, citation_edges.json          |
| [5] b0_embed -------> embeddings.npy, ids.json, topic.npy,          |
|        |              embedding_status.json                         |
| [6] b0_assemble ----> papers.json, paper_records.json,              |
|                       b0_report.json      (9 quality gates)         |
+=====================================================================+
        |
        v
+============ run_b2 =============+
| B2a  non-seed papers (abstract)  |
| B2b  seed papers (full text)     |
| b2_merge --> reviews.json        |
+==================================+
        |
        v
 B3 --> graph.json  --> B4 --> conflicts.json          (teammate's steps)
        |
        v
 ModuleBResult(kb: KBHandle, reviews, conflicts, ledger_entries) --> Module C
```

Module B depends on Module A (see Module_A_Documentation.md): `config.py` by every file (thresholds, paths, `RUN_FILES`, `config_hash`); `cache.py` by `clients.py` (S2 and arXiv replies), `fulltext.py` (HTML and extraction results), `embed.py` (vectors) and `llm_client.py` (answers); `llm_client.py` by B2a, B2b, `compare_models.py` and B4.

## 3. Components

| Sub | File | Reads | Writes |
|---|---|---|---|
| 3.1 | `manifest.py` | (wraps all steps) | `manifest.json`, `.staging/` |
| 3.2 | `clients.py` | (library) | `raw_replies/` |
| 3.3 | `seeds.py` | request | `seeds.json` |
| 3.4 | `references.py` | `seeds.json` | `references.json` |
| 3.5 | `b1_discovery.py` | seeds, references | `discovery.json` |
| 3.6 | `fulltext.py` | `seeds.json` | `fulltext/` |
| 3.7 | `dedupe.py` | seeds, discovery | canonical, alias map, log, edges |
| 3.8 | `embed.py` | `canonical_papers.json` | embeddings, ids, topic, status |
| 3.9 | `assemble.py`, `pipeline.py` | all of the above | `papers.json`, `paper_records.json`, `b0_report.json` |
| 3.10 | `quote_check.py` | (library) | none |
| 3.11 | `b2a_review.py` | title, abstract | `PaperReview` |
| 3.12 | `b2b_review.py` | full text | `reviews_b2b.json`, records |
| 3.13 | `b2_merge.py` | papers, b2a, b2b | `reviews.json` |
| 3.14 | `compare_models.py` | `papers.json` | `model_compare/` |

### 3.1 `manifest.py`: step execution framework

Every B0, B1 and B2b step runs through `run_step`. The manifest (`manifest.json`) records for each step its status, a fingerprint of what it depended on, and the hashes of its output files. The fingerprint is the settings hash from `config_hash(step)`, the SHA-256 of each input file, and a hash of any extra inputs (for example the topic or the seed list).

```
run_step(manifest, step, fn, outputs, inputs, extra_inputs, validate)
   |
   v
compute fingerprint
   |
   v
status == done AND same fingerprint AND output hashes match disk ?
   | yes --> SKIP (return the stored result)
   | no
   v
status = running --> fn(.staging/<step>/) --> validate(staging) --> all outputs exist?
   | any problem --> status = failed (staging kept for diagnostics), raise
   | ok
   v
os.replace(staging file --> run folder) --> status = done   (written LAST)
```

Because the files are moved into place only after validation and "done" is written last, a crash leaves either the old files or the new files, never a mix. Status values are `running` (also what a crash leaves behind), `done`, `failed` and `stale`. `validate_prior_state()` re-hashes the outputs of every `done` step and marks a step `stale` if an output changed or vanished. Supporting helpers: `atomic_write_text/bytes/json` (temporary file, `fsync`, `os.replace`), `hash_path` (a file, or a folder by names and contents), `hash_json` (key order ignored), and the errors `MissingInputError` and `StepValidationError`. A step function must write only to its staging folder and store records by key, so running it twice gives the same result.

### 3.2 `clients.py`: external APIs

`S2Client` offers `get_paper` (by `ARXIV:<id>`, `DOI:<doi>` or S2 id), `search_title` and `get_references` (paginated, 100 per page, returns `{references, partial, skipped_no_id}`). `ArxivClient.get_metadata` fetches the Atom feed and parses it with `parse_arxiv_feed`; it is only a backup for missing abstracts. Every call passes through the same protections:

```
request --> cache hit? --yes--> return
              | no
              v
          throttle (S2: 1 s, arXiv: 3 s between calls)
              v
          call_with_retry --> HTTP call
              v
          raw reply saved (runs/<id>/raw_replies/)
              v
          normalise to the paper dict --> cache.set --> return
```

| HTTP result | Behaviour |
|---|---|
| 200 | return |
| 404 | `NotFound` at once; cached for 24 h as "not found" |
| 429, 500, 502, 503, 504 | retry after 1 s, 2 s, 4 s (or `Retry-After`, at most 30 s) |
| other 4xx | `HttpError` at once |
| network error, timeout | retry |

Whatever the source, every paper leaves this file as the same dict: `key, s2_id, arxiv_id, doi, title, abstract, year, venue, citation_count, authors, open_access_pdf_url`. The temporary `key` uses the best identifier available (`s2:`, then `arxiv:`, then `doi:`, then `title:<sha1>`). ID helpers: `normalize_arxiv_id`, `normalize_doi`, `looks_like_s2_id`, `normalize_title`.

### 3.3 `seeds.py`: step 1, resolve the seed papers

`classify_seed` decides what the user typed, and each kind has its own lookup:

| Input kind | Detected by | Lookup | Confidence |
|---|---|---|---|
| arXiv id | regex (new and old format) | S2 `ARXIV:<id>`; fallback arXiv API (flag `not_in_semantic_scholar`) | 1.0 |
| DOI | regex | S2 `DOI:<doi>` | 1.0 |
| S2 id | 40 hex characters | S2 paper id | 1.0 |
| title | anything else | S2 search (5 candidates), best `SequenceMatcher` ratio on normalised titles | the score |

For titles the match score is always logged: below 0.80 the seed is unresolved, from 0.80 to 0.92 it is accepted with the flag `confirm_title_match` (a human should confirm), and at 0.92 or above it is accepted. A missing abstract is fetched from the arXiv API; if still missing the flag `no_abstract` is set and embedding uses the title only. Other flags: `no_arxiv_id` (no ar5iv or arXiv-PDF full text) and `no_s2_id` (references cannot be fetched). A network failure marks only that seed unresolved (`lookup_error`).

Across all seeds: seeds sharing an identifier are merged into the first, some unresolved seeds give a warning, and **all** unresolved raises `NoUsableSeedsError` and fails the step.

### 3.4 `references.py`: step 2, what the seeds cite

For each seed the step fetches the papers it cites (backward citations only), at most 200 per seed. If the paper has more, `partial = True` is recorded. The output has `stubs` (cited non-seed papers, each with `cited_by_seeds`), `edges` (citing paper to cited paper) and a status per seed: `ok`, `unavailable` (no S2 id) or `error` (network failure for this seed; the others continue). Edges are stored as a set of pairs, so repeats and self-edges are impossible; when the same stub appears twice, the version with an abstract wins; a seed cited by another seed keeps its seed record. If no seed reaches `ok`, the step fails, because B1 would have nothing to expand.

### 3.5 `b1_discovery.py`: which papers enter the knowledge base

B1 starts from the seeds, follows citations, scores every paper it meets, keeps the relevant ones and always opens the most promising paper next (best-first search). The central design is to separate relevance from popularity: `anchor` decides who is accepted, `priority` only decides the order in which accepted papers are expanded.

| Score (all in [0,1]) | Formula | Role |
|---|---|---|
| `topic_sim` | 0.4 x cos(topic, title) + 0.6 x cos(topic, title+abstract) | closeness to the topic |
| `seed_sim` | max over seeds of cos(paper, seed); all per-seed values are stored | closeness to the nearest seed |
| `anchor` | 0.5 x topic_sim + 0.5 x seed_sim | relevance, decides acceptance |
| `cite_score` | min(1, log1p(citations / max(year_now - year, 1)) / log1p(100)); 0.3 if unknown (flag `cite_missing`) | popularity |
| `priority` | 0.65 x anchor + 0.15 x cite_score + 0.20 x parent_best | orders the expansion queue only |

`parent_best` is the highest priority of an expanded citing paper (a seed counts as 1.0) and can only increase.

The budget is a hard limit and is split before any API call, so no trimming is needed afterwards (an impossible combination raises `B1ConfigError`):

| Quantity | Formula |
|---|---|
| `max_papers` | request value, else 40 + 50 x n_seeds |
| `explore_slots` | round(EXPLORE_FRACTION x max_papers), default fraction 0 |
| `normal_cap` | max_papers - explore_slots |
| `guarantee_budget` | min(floor(0.30 x max_papers), normal_cap - n_seeds) |
| `Q` (guaranteed per seed) | min(PHASE0_QUOTA 20, fanout 20, guarantee_budget // n_seeds) |
| `max_expansions` | ceil(1.5 x max_papers) |

A paper is accepted through one of four doors:

| Door | Condition | Purpose |
|---|---|---|
| `anchor` | anchor >= 0.35 | normal relevance |
| `seed_sim` | seed_sim >= 0.60 | protects the neighbours of an off-topic seed |
| `guaranteed` | top-Q references of each seed by similarity to that seed, no threshold | every seed contributes |
| `explore` | Phase 2 only | disabled by default |

```
SETUP   embed topic and seeds; seeds get depth 0, priority 1.0; plan the budget
   |
PHASE 0 (1) guaranteed children of EVERY seed first (ranked by similarity to that seed)
   |    (2) other references of each seed go through the doors (up to fanout, best anchor first)
   |    (3) seeds marked expanded (reference lists come from references.json, no new API call)
   |    (4) expand each guaranteed child: fetch refs, score, accept the best through the doors
   v
PHASE 1 loop on a max-heap ordered by (-priority, depth, key):
   |      stop if expansions >= max_expansions      --> "max_expansions"
   |      stop if accepted >= normal_cap            --> "max_papers"
   |      pop best (stale duplicate entries skipped); heap empty --> "frontier_empty"
   |      fetch references, score new papers in ONE embedding batch
   |      accept up to fanout through the doors, ranked by anchor
   v
PHASE 2 (only if explore_slots > 0)
   |      pool = rejected papers with anchor >= 0.25 and novelty >= 0.10
   |      novelty = 1 - max cosine to an accepted paper
   |      rank by (bridge, novelty, anchor); fill the explore slots
   v
FINISH  BFS reachability (reached_from, primary_origin), drop edges to rejected papers,
        run invariant checks, write discovery.json
```

Further rules:
- **Expansion limit:** a paper may be expanded if `depth < min(max_depth 2, ABS_MAX_DEPTH 4)`, or if `anchor >= 0.65` and `depth < 4`.
- **Found again:** the link is a set, all citers are kept, the shortest depth wins, the priority only rises, and the paper is re-queued if its priority or depth improved.
- **Bridge:** 1 if the papers citing a candidate are reached from at least two seeds.
- **Determinism:** ties are broken by depth, then by key.
- **Invariants checked at the end:** cap respected; every seed that has references was expanded; guaranteed papers are unique, at most Q per seed and within the guarantee budget; every accepted paper is reachable from a seed.

The output `discovery.json` has the same shape as `references.json` (`stubs`, `edges`, accepted papers only), plus `scores` (every number for every judged paper, **including rejected ones**) and `meta` (stop reason, expansions, accepted-by counts, seed coverage, pairwise seed similarity, settings). `replay_doors()` re-tests other thresholds offline from the stored scores, without any API call or encoder, which is how the placeholder thresholds can be calibrated.

### 3.6 `fulltext.py`: step 3, full text of the seeds

Downloading a page is not the same as getting usable text: converted HTML or PDF can lose sections, drop tables, garble characters or even be the wrong paper. So every source gets a report card, and a short or empty text is never counted as success.

```
seed has an arXiv id? --no--> has_full_text = False (no_arxiv_id)
   | yes
   v
ar5iv HTML ---- ok ----------------------------------------> use it
   | degraded or failed (kept as a candidate)
   v
arXiv PDF ------ ok ---------------------------------------> stop
   | not ok
   v
S2 openAccessPdf (only if the URL differs)
   |
   v
pick_best(candidates) = min(status rank, warning penalty, source rank)
   |   penalty: critical = 10, minor = 1, info = 0;  rank: ar5iv < arXiv PDF < S2 PDF
   | best is "failed" --> has_full_text = False (abstract-only, attempt log kept)
   v
fulltext/<stem>.txt + <stem>.json (report card) + index.json
```

Classification is the same for HTML and PDF: any hard failure gives `failed`; any critical warning, or at least two minor warnings, gives `degraded`; otherwise `ok`. Info notes are recorded but never counted.

| Check | HTML (ar5iv) | PDF |
|---|---|---|
| Hard failure | `ar5iv_error_page`; `too_short` (under 3000 chars); `title_mismatch` (word overlap under 0.8) | `too_short`; `low_text_per_page` (under 500); `title_mismatch` (first page) |
| Critical warning | `low_coverage` (extracted / page text under 0.5); `few_sections` (under 3); `no_abstract_or_intro`; `conversion_errors` (more than 5 error spans) | `high_garbage` (over 0.05); `low_readable_words` (under 0.8); `few_sections` |
| Minor warning | `no_abstract_heading`; `no_intro_heading`; `no_references_section`; `equations_lost`; `tables_lost`; `conversion_errors` (5 or fewer) | `no_references_section`; `pdf_reader_fallback` (pypdf used) |
| Info | none | `header_footer_removed`; `equations_unreliable` |

Extraction details:
- **HTML:** math is kept as LaTeX taken from the `alttext` attribute (`$...$`); data tables are written row by row with `|`; text in wrappers the extractor does not understand is not emitted, which lowers coverage and so shows up as a warning instead of passing silently.
- **PDF:** read with PyMuPDF (pypdf as fallback); on two-column pages `order_blocks` reads full-width blocks as separators, then the left column, then the right; running headers and footers are removed when they repeat on at least half of the pages; hyphenated line breaks are joined; text is NFKC-normalised.
- **Download:** retry and throttle as in 3.2; PDFs are stored in `pdf_cache/` (SHA-256 plus metadata), limited to 30 MB, checked for the `%PDF-` signature; a failed download is remembered for 24 h, then retried.
- **Caching:** extraction results are cached under (raw hash, extractor version). `normalize_for_matching` is defined here and reused by the B2 quote check.

### 3.7 `dedupe.py`: step 4, merge duplicates and assign ids

Two mistakes must be avoided: merging two different papers with similar titles for good (too eager), and keeping the preprint and the published version as two papers (too shy). Pairs of records are therefore judged by strength of evidence:

| Level | Evidence | Result | Confidence |
|---|---|---|---|
| 1 | same DOI, arXiv id or S2 id | merge | 1.0 |
| 2 | identical normalised title, same first-author surname, years differ by at most 1 | merge | 0.9 |
| 3 | title `SequenceMatcher` ratio at least 0.95 (compared only within blocks sharing the first or last 3 title words); also an identical title with different authors or years | candidate only, never merged | the ratio |

Titles shorter than 15 normalised characters are too generic and never match on title.

```
seeds.json + discovery.json
   --> collect records (seeds first, then stubs)
   --> judge pairs (levels 1 to 3), apply overrides (undo / merge)
   --> union-find over the "merged" decisions (earliest record is the root)
   --> number the groups P1..Pn by first record (deterministic)
   --> merge fields of each group, remap citation edges (drop self-loops and repeats)
```

Within a merged group the primary record is chosen by (is seed, has abstract, has S2 id, order); blanks are filled from the other records, the maximum citation count is kept, disagreeing identifiers are recorded as `id_conflicts`, and `cited_by_seeds` is recomputed from the final edges. Nothing is destroyed: `dedupe_log.json` records every decision (status `merged`, `candidate` or `undone`) with rule, evidence and confidence; `alias_map.json` maps every original key to its final `P#`; and an optional hand-written `dedupe_overrides.json` can undo a merge or promote a candidate. The other outputs are `canonical_papers.json` and `citation_edges.json`. Final ids are given after B1, so rejected papers never leave gaps.

### 3.8 `embed.py`: step 5, text to vectors

The model is `BAAI/bge-m3` (1024 dimensions) on CPU with batch size 8 and maximum sequence length 512. The input text is `title + "\n\n" + abstract`; title only or abstract only are allowed and flagged (`title_only`, `abstract_only`), and a paper with neither is skipped (`missing_input`). The topic is embedded with the same model. Every vector is L2-normalised, so the dot product of two vectors equals their cosine similarity; NaN, infinite or all-zero vectors raise an error.

Each text's raw vector is cached under (text hash, model, revision, settings) and saved immediately, so a re-run or a duplicate text costs nothing, and the model is only loaded if something is not cached. `EmbeddingStore` keeps `ids[i]` aligned with matrix row `i` (the row order required by `interface.py`), refuses to add existing ids, and saves float32 `.npy`. Outputs are `embeddings.npy`, `ids.json` (embedded papers only), `topic.npy` and `embedding_status.json` (per paper `embedded` or `skipped`, with flags). The step validates that shapes line up, values are finite, norms are 1 within 1e-3, the topic vector has the same size, and the status file agrees with `ids.json`.

### 3.9 `assemble.py` and `pipeline.py`: final gates and runner

`assemble.py` builds `papers.json` (exactly the `PaperMeta` shape), `paper_records.json` (provenance: aliases, merge evidence, possible duplicates, seed resolution, full-text attempts, B1 scores, embedding status) and `b0_report.json` (counts, warnings, gate results). It commits only if all nine gates pass; otherwise the diagnostics stay in the staging folder.

| # | Gate | Checks |
|---|---|---|
| 1 | `steps_intact` | upstream steps are `done` and their output hashes are unchanged |
| 2 | `seed_resolved` | at least one seed |
| 3 | `paper_ids` | ids are P1..Pn without gaps; every paper has a title |
| 4 | `alias_map` | covers every original record; points at existing ids |
| 5 | `edges_valid` | known papers, no self-loops, no repeats |
| 6 | `vectors_valid` | rows match ids, finite, unit length, topic size equal, every seed embedded |
| 7 | `embedding_status` | every paper accounted for; agrees with `ids.json` |
| 8 | `fulltext_files` | `has_full_text` papers have a non-empty text file, status ok or degraded, and are seeds |
| 9 | `paper_meta` | field names and types match `PaperMeta` (also checked with `interface.PaperMeta`) |

`pipeline.py` only calls the steps in order: `run_b0(request, run_id, root, force, stop_after, ...)`. The request (topic, de-duplicated seeds, normalised budget) is saved to `request.json`; services (clients, fetcher, embedder) can be injected for tests. `force` marks every step stale and `stop_after` stops after a named step. A failing step raises `B0Error(step, cause)` and later steps do not run; after fixing the cause, calling `run_b0` again skips the finished steps. A command-line interface is provided (`--topic`, `--seed` repeatable, `--seeds-file`, `--run-id`, `--force`, `--stop-after`).

### 3.10 `quote_check.py`: evidence verification

An LLM can write a claim that sounds right but is not in the paper, so every claim must carry a quote, and plain code (no AI) checks that the quote exists in the text. Both the quote and the text are cleaned with the same function, `normalize_for_matching` (NFKC, curly quotes, dashes, line-end hyphens, spaces, lowercase), so harmless typography differences cause no false misses.
- `quote_supported(quote, texts)` requires at least 5 words, at most 300 characters, no `...` or `…` (a stitched-together quote), and the normalised quote must be a substring of one of the normalised source texts.
- `name_supported(name, texts)` requires at least 2 characters and a whole word or phrase match after folding case, hyphens, slashes, underscores and spacing ("Question-Answering" equals "question answering").

### 3.11 `b2a_review.py`: abstract review for non-seed papers

Each non-seed paper is reviewed from its title and abstract with a single LLM call, followed by plain-code checks.

```
title + abstract --> clean_abstract (tags, "Abstract:" prefix, spaces, max 3000 chars)
   --> ONE LLM call (ReviewDraftB2a)
   --> quote check on idea / method / pros ; name check on methods / datasets / metrics
   --> more than 50% of claims failed? --yes--> ask once more, listing the missing quotes; keep the better answer
   --> PaperReview + ReviewOutcome
   LLMError --> empty review, status "failed"      (LLMConfigError is NOT caught: it stops the run)
```

| Form field | Check | If it fails |
|---|---|---|
| `idea`, `method` (`{text, quote}`) | quote verified | `"not stated"` |
| `pros` (list of `{text, quote}`) | quote verified | item dropped |
| `methods`, `datasets`, `metrics` | name must appear in title or abstract | dropped |
| `concepts` | none (topic labels); de-duplicated, at most 8 | n/a |
| `cons`, `future_work` | not requested (abstracts rarely state them) | stay `[]` |

`evidence_quotes` uses the keys `idea`, `method` and `pros.<i>` (index in the final list). `ReviewOutcome` has the status `ok`, `empty` (nothing supported) or `failed` (LLM unusable), and records claims and entities made and kept, whether it retried, tokens, seconds and whether the answer was cached.

### 3.12 `b2b_review.py`: full-text review for seed papers

Seed papers are read from their full text. A 30-page paper is too long for a small model in one call, so the paper is cut into sections and three small calls each read only the sections they need.

```
full text --> split_sections --> drop_tail (cut references / appendix / acknowledgements, keep "limitations")
   --> route sections to calls A, B, C by heading keywords
   --> for each call: build the prompt (abstract + routed sections, input cap split equally per section)
         --> LLM call --> verify quotes against the text the model SAW
         --> failed claims --> ONE targeted correction call (FixDraft) --> re-verify --> still failing: dropped
         --> name check (methods, datasets, metrics)
   --> assemble PaperReview + record
   no text, or all 3 calls failed --> fallback to the B2a abstract review
```

| Call | Fields | Sections routed by heading keyword |
|---|---|---|
| A | `idea`, `method`, `concepts` | introduction, background, overview, approach, method, model, architecture, framework, problem, preliminar |
| B | `pros` (max 6), `methods`, `datasets`, `metrics` | experiment, evaluation, result, setup, implementation, baseline, dataset, ablation, analysis, comparison, conclusion |
| C | `cons` (max 5), `future_work` (max 5), authors' own statements only | limitation, discussion, conclusion, future work, broader impact, error analysis |

- **Routing fallback:** a heading without a keyword inherits the route of the heading above; a call whose routed text is under 1500 characters receives the whole paper (flag `<L>_routed_by_fallback`).
- **Input cap:** 40,000 characters per call, truncation flagged `<L>_truncated`.
- **Record status:** `ok`, `partial` (some call failed) or `fallback_abstract` (flags `no_full_text`, `all_calls_failed`). The record also holds claims made and kept, quote pass rate, provenance per claim (call, section, quote, word overlap), the `weak_overlap` list and the dropped claims.
- **Word overlap** (share of the claim's words with 4 or more letters that appear in its quote) is diagnostic only: below 0.3 a claim is listed, never dropped.
- **Outputs:** `reviews_b2b.json` and `reviews_b2b_records.json`.

### 3.13 `b2_merge.py`: one `reviews.json`

B3 and the `KBHandle` expect one review per paper. A seed paper takes its B2b review (which itself falls back to B2a), a non-seed paper takes its B2a review, and a paper with neither gets an empty `PaperReview`, so every paper has an entry. Each entry is re-validated as `PaperReview`, so a wrong shape fails loudly.

### 3.14 `compare_models.py`: choosing the local LLM

The script runs the same sampled abstracts (N papers with an abstract of at least 150 characters, fixed random seed 0, seeds excluded by default) through several model nicknames using `review_paper`. A model that cannot be reached or is still `SET_ME` is skipped with a message. It prints one table with quote pass rate, claims kept per paper, entity pass rate, failed, empty and retried counts, average tokens and seconds, and the estimated minutes for 150 papers, plus the agreement between models (mean Jaccard overlap of extracted dataset, metric and method names). Outputs are `summary.json`, `<model>.json` per model and `side_by_side.md` (the first 5 papers with every model's review, for manual judging), because the numbers alone can hide a model that says very little.

## 4. Key design decisions

| Decision | Rationale |
|---|---|
| Fingerprinted, staged, atomically committed steps (manifest) | Crash-safe, resumable, and re-runs automatically when a setting or input file changes |
| Every LLM claim needs a quote verified by string matching | Removes hallucinated claims without a second LLM; unverified claims are dropped (empty preferred over wrong) |
| B1: acceptance by `anchor`, expansion order by `priority`, budget split up front | Citation counts cannot displace more relevant papers; hard cap needs no trimming; guaranteed children make every seed contribute |
| Full text gets a validated report card, with a candidate fallback chain | Downloaded text can be incomplete or the wrong paper; only verified text reaches the LLM |

## 5. Limitations

- **Coverage of the literature:** discovery follows backward citations only, inside a fixed paper budget, and depends on Semantic Scholar coverage and rate limits. Recent or uncited papers, and papers missing from S2, are not found.
- **Relevance judgement:** relevance is an embedding-similarity proxy (BGE-M3, 512 tokens) with uncalibrated placeholder thresholds, so some off-topic papers are accepted and some relevant ones rejected until the thresholds are tuned on real runs.
- **Depth of understanding:** only seed papers are read in full; all other papers are reviewed from title and abstract, so their reviews are shallow and `cons` and `future_work` stay empty.
- **LLM quality:** the reviewer is a small local model (8B). The quote check proves that a quote exists, not that the claim is correct, so reviews can be sparse (many claims dropped) and can still contain misreadings that carry a valid quote.
- **Text-based matching:** deduplication, entity checks and section routing rely on string and heading rules without synonym or entity canonicalisation. Duplicates whose titles differ at both ends, differently written dataset names and unusual paper layouts can be missed or mis-routed.
- **Full-text extraction:** depends on ar5iv and PDF layout (the HTML selectors were tested on synthetic pages only); tables and formulas can be lost, and only seeds with an arXiv id get full text.
- **Evaluation and scale:** there is no ground-truth benchmark for discovery or review quality, so quality is judged by internal checks only; the pipeline runs sequentially on one local machine with CPU embeddings, so large corpora are slow.
