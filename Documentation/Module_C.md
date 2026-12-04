# Module C: Gap Mining and Hypothesis Generation

## Purpose

Module C identifies research gaps from the literature knowledge base and turns selected gaps into scored, testable research hypotheses. It also supports revising an existing hypothesis in response to reviewer feedback.

The implementation is split across two files:

-   `module_C_hypothesis/hypothesizer.py` contains gap mining, gap selection, evidence/context construction, multi-agent discussion orchestration, hypothesis scoring, and hypothesis revision.
-   `module_C_hypothesis/classes.py` defines the LLM-facing data models, agent prompts, discussion formatting, the `ResearchAgent` class, and the synthesis call.

Module C depends on Module A for structured LLM calls and configuration, and on Module B for the literature knowledge base, paper reviews, and conflicts.

## Workflow

The main workflow is:

1.  **Mine gaps** with `mine_gaps(...)`. A deterministinc rule-based function identifies candidate gaps from conflicts, future-work statements, sparse regions, and missing method-dataset/metric combinations.
2.  **Select promising gaps** with `select_gaps(...)`. This balances gap-source diversity and topic relevance.
3.  **Generate hypotheses** with `hypothesise(...)`. Researcher agents propose and revise candidates, critic agents challenge them, and a lead agent synthesises the final candidates.
4.  **Revise a hypothesis** later with `revise_hypothesis(...)` when a review task requests revision.

Typical usage:

``` python
gaps = mine_gaps(kb, reviews, conflicts, request)

hypotheses = hypothesise(
    kb,
    reviews,
    conflicts,
    request,
    gaps,
    embed_fn=embed_fn,
)

revised = revise_hypothesis(
    hypothesis,
    task_text,
    weaknesses,
    kb,
    request,
    embed_fn=embed_fn,
)
```

The example is schematic: the concrete types and objects must come from the other modules.

## Dependencies

### From Module A

Module C imports the following configuration values from `module_A_tooling.config`:

| Setting | Used for |
|--|--|
| `C_K_ITERATIONS` |  Number of researcher/critic discussion rounds. |
| `C_MAX_ABSTRACT_CHARS` | Maximum abstract characters inserted into prompts. |
| `C_MAX_EVIDENCE_PAPERS` | Evidence-paper limit per gap or revision. |
| `C_MAX_GAPS` | Maximum gaps receiving agent discussions. |
| `C_MAX_GAPS_MINED` | Default cap when mining gaps. |
| `C_N_AGENTS` | Number of agents per gap discussion. |
| `C_PROMPT_VERSION` | Version passed to structured LLM calls. |
| `C_SCORE_WEIGHTS` | Weights for novelty, evidence support, feasibility, and LLM judgement. |
| `C_VOCAB_SIZE` | Number of vocabulary terms retained per type. |
| `C_Z_HYPOTHESES` | Maximum final hypotheses returned. |

Increasing the number of selected gaps, agents, or iterations increases LLM usage. The estimated number of calls per run is `C_MAX_GAPS * (C_N_AGENTS * C_K_ITERATIONS + 1)`.

This is an estimate because failed calls, fallback paths, and the actual number of selected gaps can change the observed count.

LLM calls use `llm_structured(...)` imported from `module_A_tooling.llm_client`, which is expected to provide schema validation, retries, and caching. Calls specify the configured roles `hypothesis_agents`, `hypothesis_lead`, and `hypothesis_revise` as appropriate. `LLMClient` can be supplied to the public functions and agent methods.

### From Module B

The implementation uses:

-   `KnowledgeBase`, `PaperReview`, `Conflict`, and `open_kb` from     `module_B_literature_kg.interface`
-   `Gap`, `Hypothesis`, and `ResearchRequest` from     `module_A_tooling.schemas`

The `kb` argument may be either an already-open `KnowledgeBase` or a handle accepted by `open_kb(...)`. The helper `_as_kb(...)` normalises it.

## Function reference

| Function | File | Summary |
|----------|------|---------|
| `_as_kb` | `module_C_hypothesis/hypothesizer.py` | Opens a KB handle or passes through an existing `KnowledgeBase`. |
| `_all_reviews` | `module_C_hypothesis/hypothesizer.py` | Merges KB reviews with supplied reviews for valid KB papers. |
| `_topic_relevance` | `module_C_hypothesis/hypothesizer.py` | Computes paper-to-topic cosine similarities. |
| `_key` | `module_C_hypothesis/hypothesizer.py` | Case-folds and whitespace-normalises text. |
| `mine_gaps` | `module_C_hypothesis/hypothesizer.py` | Mines rule-based research gaps. |
| `select_gaps` | `module_C_hypothesis/hypothesizer.py` | Selects a diverse, relevance-ranked subset of gaps. |
| `kb_vocabulary` | `module_C_hypothesis/hypothesizer.py` | Extracts common method, dataset, and metric names. |
| `evidence_ids` | `module_C_hypothesis/hypothesizer.py` | Builds a bounded evidence-paper list for a gap. |
| `gap_context` | `module_C_hypothesis/hypothesizer.py` | Builds the prompt context for one gap. |
| `normalize_candidate` | `module_C_hypothesis/hypothesizer.py` | Validates and cleans an LLM candidate. |
| `discuss_gap` | `module_C_hypothesis/hypothesizer.py` | Runs researcher/critic rounds and lead synthesis. |
| `hypothesise` | `module_C_hypothesis/hypothesizer.py` | Generates, deduplicates, scores, and ranks hypotheses. |
| `revise_hypothesis` | `module_C_hypothesis/hypothesizer.py` | Revises one hypothesis after reviewer feedback. |
| `render_discussion` | `module_C_hypothesis/classes.py` | Renders discussion dictionaries as compact text. |
| `ResearchAgent.respond` | `module_C_hypothesis/classes.py` | Produces one structured researcher or critic turn. |
| `synthesise` | `module_C_hypothesis/classes.py` | Requests final candidates from the synthesis lead. |

## Gap mining

### `mine_gaps(kb, reviews, conflicts, request, *, max_gaps=C_MAX_GAPS_MINED) -> list[Gap]`

Mines candidate gaps using four rule-based sources, in the following priority priority order:

| Priority | Source | Rule |
|--|--|--|
| 1 | `conflict` | Creates a gap for each Module B conflict. The description distinguishes conflicting findings from reviewer disagreement. |
| 2 | `future_work` | Groups identical future-work statements across reviews into one gap and records the contributing paper IDs. |
| 3 | `sparse_region` | Finds concept-layer nodes connected to exactly one paper and describes the concept as barely explored in the request topic. |
| 4 | `missing_combination` | Finds method-dataset and method-metric pairs whose components each occur in at least two papers but never occur together in the reviewed corpus. |

#### Gap ordering and cap

Paper relevance is computed as cosine similarity between each paper embedding and the knowledge-base topic vector. Conflicts are considered first. The remaining gap sources receive an equal integer share of `max_gaps`; within each source, gaps are ordered by the mean topic relevance of their associated papers. The combined list is truncated to `max_gaps`.

The returned `Gap` objects receive sequential IDs (`G1`, `G2`, ...), a source, a description, and associated paper IDs.

**Limitation:** A `missing_combination` gap is explicitly a corpus-level observation. It is not proof that the combination has never been studied anywhere. Similarly, a sparse region means sparse coverage in this knowledge base, not necessarily in the entire literature.

## Gap selection

### `select_gaps(gaps, n, kb) -> list[Gap]`

Chooses up to `n` gaps for the more expensive LLM discussion stage.

-   Gaps are grouped by the four source categories.
-   Within each source, gaps are sorted by descending mean topic
    relevance of their associated papers.
-   Selection proceeds round-robin in `GAP_SOURCES` priority order:
    conflict, future work, missing combination, sparse region.
-   Selection stops when `n` gaps have been chosen or all source queues
    are empty.

This round-robin policy encourages source diversity rather than simply selecting the globally most relevant gaps.

## Evidence and prompt context

### `kb_vocabulary(kb, size=C_VOCAB_SIZE) -> dict[str, list[str]]`

Builds separate vocabularies for methods, datasets, and metrics. For each type, it ranks graph nodes by in-degree (descending), with the name as a tie-breaker, and returns up to `size` names.

The vocabulary is included in prompts so that proposed hypotheses use terminology already represented in the knowledge base.

### `evidence_ids(gap, kb, limit=C_MAX_EVIDENCE_PAPERS) -> list[str]`

Starts with the gap's valid paper IDs, limited to `limit`. If there is room, it adds nearest-neighbour papers to the first gap paper using `kb.closest_to_paper(...)`, avoiding duplicates, until the limit is reached or no more neighbours are available.

### `gap_context(request, gap, kb, reviews, conflicts, paper_ids, vocab) -> str`

Builds the compact text context supplied to the agents. It includes:

-   Research topic and gap ID, source, and description.
-   Evidence paper IDs, titles, year, and venue when available.
-   Review idea, method, datasets, metrics, and up to three future-work items when a review exists.
-   A truncated abstract when available.
-   Conflicts involving any of the selected evidence papers.
-   The knowledge-base method, dataset, and metric vocabularies.
-   The required hypothesis format and score ranges.

The prompt instructs agents to use only the supplied evidence papers and their IDs. It also warns that a gap in the available corpus does not establish global novelty.

## Multi-agent hypothesis generation

### `hypothesise(...) -> list[Hypothesis]`

``` python
hypothesise(
    kb,
    reviews: list[PaperReview],
    conflicts: list[Conflict],
    request: ResearchRequest,
    gaps: list[Gap],
    *,
    embed_fn=None,
    n_agents=C_N_AGENTS,
    k_iterations=C_K_ITERATIONS,
    z_hypotheses=C_Z_HYPOTHESES,
    max_gaps=C_MAX_GAPS,
    weights=None,
    client=None,
) -> list[Hypothesis]
```
The function requires:

-   `n_agents >= 2`, so that at least one researcher and one critic can
    be created.
-   `k_iterations >= 1`
-   `z_hypotheses >= 1`
-   `max_gaps >= 1`

The score-weight dictionary must have exactly the same keys as `C_SCORE_WEIGHTS`, contain no negative values, and have a positive total. The weights are normalised to sum to one.

#### Per gap discussion

The function selects at most `max_gaps` gaps using `select_gaps(...)`. For each selected gap, it builds the evidence context and calls `discuss_gap(...)`.

The number of critics is:

``` python
n_critics = max(1, n_agents // 2)
```

The remaining agents are researchers. Each agent has a name, a role (`researcher` or `critic`), and a private message memory.

For each iteration, researchers act first and critics act second:

1.  Researchers propose hypotheses in the first round.
2.  In later rounds, researchers revise, defend, or drop their candidates in response to the discussion.
3.  Critics challenge the round's proposals. They are instructed to identify novelty, evidence, testability, or paper-ID problems and provide at most three critiques per turn.
4.  After all rounds, the synthesis lead reviews the full discussion and returns up to `z_hypotheses` candidates.

The LLM output is schema-validated using Pydantic models through `llm_structured(...)`.

## Candidate validation and normalisation

### `normalize_candidate(c, valid_ids, gap_id) -> Optional[dict]`

Converts a `CandidateDraft` into an internal candidate dictionary.

A candidate is discarded if its statement or testable prediction is empty. Otherwise:

-   The gap ID is attached.
-   Text fields are stripped.
-   Supporting paper IDs are restricted to IDs present in the knowledge
    base and deduplicated while preserving order.
-   Empty assumptions are removed.
-   `evidence_support`, `feasibility`, and `llm_judge` are converted to
    finite floats and clamped to the interval `[0, 1]`. Non-finite
    values become `0.0`.

This prevents the final result from retaining unsupported paper IDs or out-of-range scores supplied by the model.

## Deduplication and scoring

After candidates from all selected gaps are collected:

1.  Candidates are sorted by descending `evidence_support`.
2.  Exact textual duplicates are removed after case-folding and whitespace normalisation.
3.  If `embed_fn` is provided, candidate statement embeddings are L2-normalised. A candidate is removed if its cosine similarity with an already-kept candidate exceeds `0.95`.

The first candidate retained among duplicates is therefore the one with the higher evidence-support score.

### Score components

Each unique candidate receives four score components:

  
| Component | Meaning |
|--|--|
| `novelty` | Estimated distance from the nearest paper in the knowledge base. |
| `evidence_support` | Agent-assessed support from the evidence papers. |
| `feasibility` | Agent-assessed ability to test the hypothesis using the listed resources and a modest budget. |
| `llm_judge` | Agent's overall judgement of scientific value. |
  

When `embed_fn` is supplied, novelty is computed as:

``` python
novelty = clamp(1.0 - nearest_paper_similarity, 0.0, 1.0)
```

using `kb.closest_to_text(statement, 1)`. If no nearest paper is returned, novelty is `1.0`.

When `embed_fn` is not supplied, novelty is assigned the neutral fallback value `0.5`.

The final score is the weighted sum `S = w_n * N + w_e * E + w_f * F + w_j * J`

where the weights are taken from the supplied `weights` or `C_SCORE_WEIGHTS`, then normalised to sum to one. The result is sorted in descending score order.

The function returns at most `z_hypotheses` `Hypothesis` objects, assigned IDs `H1`, `H2`, ... and status `candidate`. Each result contains its source `gap_id`, statement, testable prediction, rationale, supporting paper IDs, assumptions, score parts, and rounded score.

**Limitation:** novelty is an embedding-based proxy for similarity to the current knowledge base. It is not a guarantee of global research novelty. Without `embed_fn`, every candidate receives the same novelty value of `0.5`.

## Hypothesis revision

### `revise_hypothesis(hypothesis, task_text, weaknesses, kb, request, *, embed_fn=None, client=None) -> Hypothesis`

Revises one existing hypothesis in response to a reviewer task.

The prompt includes:

-   Research topic.
-   Current hypothesis, prediction, and rationale.
-   Reviewer task and listed weaknesses.
-   Up to `C_MAX_EVIDENCE_PAPERS` valid supporting papers, including truncated abstracts.
-   The knowledge-base method, dataset, and metric vocabularies.

The LLM is instructed to preserve evidence-supported content, correct identified problems, keep the claim specific and falsifiable, and avoid inventing paper IDs.

The result is rejected if the statement or prediction is empty. Supporting paper IDs are filtered against the knowledge base. If the revised draft contains no valid supporting IDs, the original hypothesis's supporting IDs are retained.

The returned object is a copy of the original `Hypothesis` with updated statement, prediction, rationale, supporting papers, and assumptions. Its status becomes `revised`. Existing score parts are retained, except novelty is recomputed when `embed_fn` is available. The final score is recomputed using the configured score weights.

## LLM-facing classes (`module_C_hypothesis/classes.py`)

### Pydantic models

| Model | Fields | Purpose |
|--|--|--|
| `CandidateDraft` | `statement`, `testable_prediction`, `rationale`, `supporting_paper_ids`, `assumptions`, `evidence_support`, `feasibility`, `llm_judge` | One proposed hypothesis before code adds its gap ID and final score.             
|`Critique` | `target`, `issue`, `suggestion` | A critic's assessmentof a hypothesis or agent.
| `ResearcherTurn` | `message`, `hypotheses` | Structured researcher response.
| `CriticTurn` | `message`, `critiques` | Structured critic response.
| `SynthesisOut` | `hypotheses` | Structured output from the synthesis lead.
| `RevisedDraft` | `statement`, `testable_prediction`, `rationale`, `supporting_paper_ids`, `assumptions` | Structured output for a single-hypothesis revision.

The three candidate score fields are floats intended to represent values from zero to one. The source defines them as floats and communicates their intended range in prompts. `normalize_candidate(...)` clamps them before they enter the generation result.

### Prompt roles

-   `RESEARCHER_SYSTEM`: proposes specific, falsifiable hypotheses and revises them after criticism.
-   `CRITIC_SYSTEM`: checks novelty, evidence support, testability, and paper-ID correctness; asks for no more than three critiques.
-   `LEAD_SYSTEM`: synthesises the discussion, addresses critiques, drops candidates with fatal flaws, and supplies the final `llm_judge` score.
-   `REVISE_SYSTEM`: revises a single hypothesis after peer review.

All prompts share `COMMON_RULES`: use only supplied evidence papers, cite only supplied IDs, do not invent results or quotations, do not treat corpus gaps as proof of global novelty, and return one JSON object only.

### `ResearchAgent`

``` python
ResearchAgent(name: str, role: Literal["researcher", "critic"], memory: list[str] = [])
```

`memory` is private to the agent instance and stores its earlier message text. Each call uses at most the last three stored messages.

#### `respond(...) -> dict`

``` python
respond(
    *,
    context: str,
    discussion: list[dict],
    round_no: int,
    client: Optional[LLMClient] = None,
) -> dict
```

Builds the agent prompt from the gap context, the agent's recent memory, and the discussion so far. It calls `llm_structured(...)` with the appropriate schema and role `hypothesis_agents`.

The returned dictionary contains `round`, `agent`, `role`, and `message`, plus either:

-   `hypotheses`: serialised `CandidateDraft` objects for a researcher,
    or
-   `critiques`: serialised `Critique` objects for a critic.

Only the plain message text is appended to the agent's private memory.

### `render_discussion(messages) -> str`

Converts discussion dictionaries into compact readable lines. Each message includes agent name, role, round, and message text. Researcher hypotheses are rendered with statement, prediction, and paper IDs; critiques are rendered with target, issue, and suggestion. An empty discussion becomes `(nothing yet)`.

### `synthesise(context, discussion, z, client=None) -> SynthesisOut`

Builds the lead prompt from the gap context and complete rendered discussion, requests at most `z` hypotheses, and calls `llm_structured(...)` with the `SynthesisOut` schema and role `hypothesis_lead`.

## Implementation summary and limitations

-   Gap mining is heuristic and depends on the contents and graph structure of the current knowledge base.
-   `mine_gaps(...)` does not call an LLM; the agent discussion and revision stages do.
-   Evidence selection tops up from neighbours of the first paper associated with a gap. It does not search for neighbours of every paper in the gap.
-   The prompt constrains agents to the supplied evidence corpus, but the code cannot independently verify whether a scientific claim is true.
-   `evidence_support`, `feasibility`, and `llm_judge` are LLM-provided assessments, not measured experimental outcomes.
-   The novelty score is relative to the current knowledge base and depends on the quality and compatibility of `embed_fn` and the KB embeddings.
-   Semantic deduplication is only enabled when `embed_fn` is provided, and uses a strict cosine-similarity threshold greater than `0.95`.
-   The final result contains at most `z_hypotheses` hypotheses across all selected gaps, not that many per gap.
-   The implementation shown does not return discussion transcripts or the collected failure list from `hypothesise(...)`.

