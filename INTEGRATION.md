# Integration contracts (LangGraph orchestrator)

`module_A_tooling/orchestrator.py` connects the modules in one LangGraph `StateGraph`. Each node
calls **one entry point** of a module, checks what comes back against the **contract type** below,
and writes it into `LabState`. If a module returns the wrong shape, the run stops with a
`ContractError` that names the module, the expected type and the field that failed.

This file tells each module owner exactly what to expose. Nothing in your module has to import the
orchestrator. Just make your entry point match the signature and return type below.

```
START → B → C → D.CSP ─(no proposal)───────────────────────────────────────→ A.report → END
                  └──→ F.Belief → E ──→ F.Reviewer → D.RL ─(stop)─────────→ A.report
                                  ↑                     │
                 E / F.read_paper / C.revise / D.address ←┘ (LinUCB action, masked by the D.1 tracker)
```

Every node also appends tagged entries to the evidence ledger (`module_A_tooling/ledger.py`), which the
reviewer reads and the report is built from.

Run it from the repo root:

```bash
python -m module_A_tooling.orchestrator --topic "..." --seed 2309.11495 --seed "Self-Refine" --max-papers 20
pytest tests/test_orchestrator.py      # offline: B, C, D and LLM calls stubbed with the contract types
pytest tests/test_integration.py       # offline: REAL C, D, E, F; only B and the LLM server are faked
```

## Where the contract types come from

| Type | Defined in |
|---|---|
| `ResearchRequest`, `Budget`, `Resources`, `Gap`, `Hypothesis`, `Proposal`, `ProposalRejection`, `ExperimentResult`, `Evidence`, `BeliefState`, `Review`, `RevisionTask`, `LedgerEntry`, `Task`, `Observation`, `Action` | `module_A_tooling/schemas.py` (DESIGN §3: single source of truth) |
| `KBHandle`, `PaperMeta`, `PaperReview`, `Conflict`, `ModuleBResult` | `module_B_literature_kg/interface.py` |

The root `schemas.py` and `config.py` are re-export shims; define types and settings only in
`module_A_tooling/`. LLM calls outside Module B go through `module_A_tooling.llm_client.llm_structured(system,
prompt, schema, role=...)`; `config.LLM_ROLES` maps each role to a model.

You may return your own Pydantic class: the check validates the **fields**, not the class. Extra
fields are ignored (and so are lost). A missing required field, or a value outside a `Literal`,
fails the check.

## Contracts by module

### B: Literature, KB, conflicts. **Matches**

```python
# module_B_literature_kg/module_b.py
def run_module_b(request: ResearchRequest) -> ModuleBResult      # files go to runs/<request.id>/
# ModuleBResult (interface.py):
#   kb: KBHandle                       all six paths must exist on disk
#   reviews: list[PaperReview]         one per paper, written to kb.reviews_path too
#   conflicts: list[Conflict]
#   ledger_entries: list[LedgerEntry]  may be []
```

B0 → B2 (reviews) → B3 (graph with dataset/method/metric nodes) → B4 (conflicts). Every step is
skipped when nothing changed, so a crashed run resumes. Reviewer-score conflicts need a hand-written
`openreview_scores.json` (no fetcher yet).

### C: Gaps and hypotheses. **Matches**

```python
# module_C_hypothesis/hypothesizer.py
def mine_gaps(kb: KBHandle, reviews: list[PaperReview], conflicts: list[Conflict],
              request: ResearchRequest) -> list[Gap]
def hypothesise(kb: KBHandle, reviews: list[PaperReview], conflicts: list[Conflict],
                request: ResearchRequest, gaps: list[Gap], *, embed_fn=None) -> list[Hypothesis]
```
The orchestrator passes the five arguments positionally plus `embed_fn` (the KB's embedding model,
used for novelty and near-duplicate removal). Only the `C_MAX_GAPS` best gaps get an agent discussion;
LLM calls ≈ `C_MAX_GAPS * (C_N_AGENTS * C_K_ITERATIONS + 1)` (27 with the defaults in config).
Hypothesis IDs are `H1..`, `supporting_paper_ids` are KB IDs only.

### D.CSP: Proposals. **Matches**

```python
# module_D_workflow_csp_rl/csp.py
def build_proposals(hypotheses: list[Hypothesis], kb: KnowledgeBase, resources: Resources,
                    catalog=None, allow_unknown_license=False
                    ) -> tuple[list[Proposal], list[ProposalRejection]]
```
`kb` is the opened KB (`open_kb(handle, embed_fn)`), so `closest_to_text` works. `catalog=None` uses
`config.DATASET_CATALOG`. The orchestrator binds `allow_unknown_license=True` while
`config.EXPERIMENT_MODE == "simulated"` (nothing is downloaded); such proposals list
"license (unknown, accepted for a simulated run)". Proposal IDs are `PR-<hypothesis id>`, and
`higher_is_better` is set from the metric name and copied by E into every result.

### F.Belief. **Matches**

```python
# module_F_reviewer_belief/belief.py
def candidate_paper_ids(hypothesis: Hypothesis, kb: KnowledgeBase, conflicts: list[Conflict],
                        k: int = BELIEF_K_CLOSEST, exclude=()) -> list[str]
def literature_evidence(hypothesis: Hypothesis, paper: PaperMeta, review: PaperReview | None,
                        proposal: Proposal) -> Evidence | None
def compute_belief(h_id: str, evidence: list[Evidence]) -> BeliefState
def rank(beliefs: list[BeliefState]) -> list[BeliefState]        # best first
def experiment_evidence(result: ExperimentResult) -> Evidence | None
def paired_interval(result: ExperimentResult) -> tuple[mean, low, high] | None
```
Candidates per hypothesis = supporting papers + the `BELIEF_K_CLOSEST` closest KB papers + both papers of any
conflict touching them (DESIGN F.1). The top of `rank` becomes the selected hypothesis. After every
experiment, paper read or revision, `compute_belief` is re-run over all evidence.

### E: Experimenter. **Matches**

```python
# module_E_experimenter/runner.py
def run_experiment(proposal: Proposal, hypothesis: Hypothesis, task: RevisionTask | None = None,
                   sim: SimParams = ..., result_id: str = ...) -> ExperimentResult
```
The orchestrator passes `sim=SimParams(rng_seed=n)` and `result_id=f"E{n}"` (n = run number), so
repeated runs draw different noise. `task` is the open revision task chosen by the controller, or
`None` for the first run.

### F.Reviewer. **Matches**

```python
# module_F_reviewer_belief/reviewer.py
def review(hypothesis: Hypothesis, proposal: Proposal, results: list[ExperimentResult],
           belief: BeliefState, open_tasks: list[RevisionTask], review_id: str,
           used_task_ids: list[str] = (), ledger: list[LedgerEntry] = ()) -> Review
```
`results` are all runs of the selected proposal so far, `open_tasks` are tasks not yet closed,
`review_id = f"R{n}"`, `used_task_ids` every task ID issued so far (closed ones too), so new
task IDs are unique across the run, and `ledger` the excerpt for this hypothesis (weaknesses may cite
its IDs). The reviewer is not called when the last action produced nothing new (DESIGN 9.1 #3).

### C: Revision (RL action `revise_hypothesis`). **Matches**

```python
# module_C_hypothesis/hypothesizer.py
def revise_hypothesis(hypothesis: Hypothesis, task_text: str, weaknesses: list[str], kb: KBHandle,
                      request: ResearchRequest, *, embed_fn=None) -> Hypothesis   # same ID, status "revised"
```
Afterwards all literature for the hypothesis is re-labelled and its experiment evidence is neutralised
(the old runs no longer test the new prediction).

### D.3: Controller. **Matches**

```python
# module_D_workflow_csp_rl/rl_controller.py
load_policy() -> LinUCB          # select(x, allowed_indices) -> index; update(index, x, reward)
```
Each round the controller builds one workflow `Task` per action (preconditions such as `proposal_ready`,
`open_task:baseline`; `est_cost` from `config.ACTION_COSTS`), masks the actions the D.1 tracker does not
allow, featurizes the state (9 numbers, DESIGN D.3), lets LinUCB choose, picks the target by rule and
rewards the previous decision. A failed run's task is re-queued once with a reduced batch size, then
masked. Stop: `MAX_ROUNDS`, budget exhausted, nothing allowed, or no open critical task and the top
hypothesis not preliminary. `python -m module_D_workflow_csp_rl.train_rl` retrains on LabSim.

### A: Report. **Matches**

```python
# module_A_tooling/report.py
def generate_report(state: LabState) -> Path      # runs/<id>/report/report.pdf (report.tex without TeX)
```
Built from the ledger with a Jinja2 LaTeX template: claims keep tag and sources, invalid citations are
removed and listed, blocked words are softened for preliminary hypotheses, all model text is escaped.

## LabState (what each node writes)

| Key | Type | Written by |
|---|---|---|
| `request` | `ResearchRequest` | input |
| `kb` | `KBHandle` | B |
| `paper_reviews`, `conflicts` | `dict[id, PaperReview / Conflict]` | B |
| `gaps`, `hypotheses` | `dict[id, Gap / Hypothesis]` | C (F.Belief sets the selected one's `status`) |
| `proposals` / `rejections` | `dict[id, Proposal]` / `list[ProposalRejection]` | D.CSP |
| `evidence`, `beliefs` | `dict[id, Evidence]`, `dict[hypothesis_id, BeliefState]` | F.Belief, E, F.read_paper, C.revise |
| `selected_hypothesis_id`, `selected_proposal_id` | `str` | F.Belief |
| `experiments` | `dict[id, ExperimentResult]` | E |
| `reviews` / `revision_tasks` / `closed_task_ids` | `list[Review]` / `dict[id, RevisionTask]` / `list[str]` | F.Reviewer |
| `round` | `int` (finished review rounds) | F.Reviewer |
| `budget_left` | `float` (run-budget units) | E (first run), D.RL |
| `facts`, `tasks` | `dict[name, bool]`, `dict[id, Task]` | D.RL and every action node (D.1 tracker) |
| `next_action`, `last_outcome`, `stop_reason` | `dict \| None`, `dict \| None`, `str \| None` | D.RL / action nodes / D.RL |
| `rl_log` | `dict["S1".., RLStep]` (reward filled in one step later) | D.RL |
| `ledger` | `list[LedgerEntry]` | every node |
| `report_path` | `str` | A.report |

Dicts are merged by ID (a node returns only new or changed objects). `reviews`, `rejections`,
`closed_task_ids` and `ledger` are append-only. Runs are checkpointed in `runs/<id>/checkpoints.db`
(`run_lab(..., checkpoint=True)`, `stream_lab`): re-running the same request ID resumes a crashed run.

## Not built yet

Real (non-simulated) experiments: A's `run_code` sandbox, the `fetch_dataset` permission gate with
LangGraph `interrupt`, and E's experiment scripts and design critic. `read_paper` labels the next KB paper;
it does not extend the KB with a new Semantic Scholar search.
