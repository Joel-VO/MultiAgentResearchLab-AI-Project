# Integration gap analysis: Multi-Agent Research Lab (DESIGN.md + README.md)

> **Status (2026-11-30, branch `phase1-unblock`).** Done: every P0 item (#1-#9), P1 #10-#16, P2 #17-#18,
> P3 #23 (docs) and #25 (REF_SEEDS; reviewer skip). A live end-to-end run (2 seeds, 10 papers, qwen3:8b) produces
> `report.pdf`. Open: #19 scenario harness (LabSim covers the six scenario families for the controller only),
> #20 E design critic, #21 OpenReview fetcher, #22 true sparse-region gaps, #24 file cleanup (`schemas.patch`,
> `SCHEMA_CHANGES.md`, `requirements-before-cpu.txt`), 9 Module B tests that assume the pre-calibration
> `B1_DEFAULT_BUDGET`, and the CSP-drift issue in DESIGN 9.1 #4.

## Context
The six modules (A–F) were built mostly in isolation. A LangGraph orchestrator exists
(`module_A_tooling/orchestrator.py`), but the system cannot run end to end. This document lists
every edit needed to reach the integrated system DESIGN.md describes, plus a minimal Streamlit UI
(topic/core prompt + seed papers in, PDF/LaTeX report out). It ranks the edits by importance and
by workload. **This is analysis only: no code changes were made.**

Decisions locked with the user:
- Experiments: **simulated only**. `mode="real"`, the Docker sandbox, `fetch_dataset` and `interrupt` stay out of scope as documented stubs.
- Report: **LaTeX → PDF** with Jinja2 + `latexmk` (pdflatex and latexmk are installed). Ship the `.tex` alone if the compile fails.
- **D.3 RL (LinUCB + LabSim) is required.**
- LLM providers: **experimenter (E) stays local on Ollama**. The reviewer (F.2) and the other heavy roles (C agents, B4 conflict NLI, F evidence labels) move to **Groq**.

---

## 1. Current state (verified by importing every entry point and running pytest)

Test suite: **126 passed, 6 failed, 9 files fail to import** (no network, no Ollama needed).

| Module | Approx. done | Works today | Hard blockers |
|---|---|---|---|
| A Tooling | ~35% | `LLMClient` (OpenAI-compatible, cached, schema-validated), SQLite `Cache`, big `config.py`, orchestrator skeleton with contract checks | No ledger API, `check_citations` or real `generate_report` (placeholder `report.md` only). No Groq. No checkpointer. Two configs and two schema files that disagree |
| B Literature/KB | ~85–90% | B0→B1→B2→B3→B4 chained in `module_b.py:run_module_b`. Resumable, well tested | `bs4` missing from requirements, so the import fails. Every request shares run folder `run_001`. No OpenReview fetcher |
| C Hypotheses | ~40% written, **0% runnable** | Gap-mining logic and agent-discussion design | Imports a deleted module, many undefined names, raw `OllamaClient`, about 4,000 LLM calls per run with the current defaults |
| D Workflow/CSP/RL | ~40% | D.1 tracker (standalone, tested). D.2 CSP solver | CSP rejections fail the contract. No dataset catalog, so **every hypothesis is rejected**. Tracker not wired in. **D.3 does not exist** (`rl_controller.py`, `labsim.py`) |
| E Experimenter | ~60% (sim scope) | Paired-seed simulator, `ExperimentResult` | Imports a deleted module. Ignores `higher_is_better`. No design critic. No scenario harness |
| F Belief/Reviewer | ~85% | Beta-Bernoulli, t-interval evidence, quote check, rule-based fallback review | Imports a deleted module and a function that no longer exists (`llm_structured`). Revision-task ID reuse bug. No ledger excerpt |

**Overall: about 50% of the DESIGN scope (simulated) is done.** The remaining work splits about
45% integration and fixes, 35% new components (RL, report, UI) and 20% fidelity and polish.

---

## 2. Findings by priority

Workload: **S** ≤ 0.5 day · **M** 1–2 days · **L** 3–4 days · **XL** 5+ days (one developer).

### P0: Blockers (no end-to-end run is possible until all are fixed)

| # | Issue (where) | Fix | Load |
|---|---|---|---|
| 1 | **Deleted `module_A_tooling.local_llm_inference` is still imported** by `module_C_hypothesis/classes.py:6`, `hypothesizer.py:3`, `module_E_experimenter/runner.py:18`, `module_F_reviewer_belief/belief.py:18`, `reviewer.py:13` and `tests/test_ef_standalone.py:8`. `llm_structured` no longer exists anywhere. This breaks `test_e_f`, `test_orchestrator` and `test_ef_standalone` | Add `llm_structured(role, system, prompt, schema)` to `module_A_tooling/llm_client.py` as a thin wrapper over `LLMClient.call`, keyed by a **role** name (see #11). Switch E, F and C to it. Then delete the legacy `OllamaClient` | S |
| 2 | **Module C cannot be imported or run** (`hypothesizer.py`). Bugs: `from classes` (wrong package path); `Any` and `math` not imported; `mine_gaps` uses the undefined names `kbhandle`, `valid_ids` and `conflict`; `KnowledgeBase(kbhandle)` should be `open_kb(kb)`; `_normalize_candidate` is never defined; `lead.llm.generate()` returns a str, so `.get` fails; `classes.ResearchRequest` is a dummy. LLM calls bypass Module A, so there is no cache and no schema validation | Repair the code. Define Pydantic `AgentMessage` and `SynthesisOut` schemas and call through `llm_structured`. Use the shared `ResearchRequest`, `Gap` and `Hypothesis`. Hypothesis IDs `H1..`, and `supporting_paper_ids` limited to KB IDs | M |
| 2b | **C cost explosion.** Defaults `n_agents=8`, `k_iterations=5`, `max_gaps=50` mean 8 × 2 phases × 5 rounds × 50 gaps ≈ **4,000 calls** plus 50 lead calls. Prompts also embed up to 40 discussion messages as JSON, which overflows the context window. That is impossible on Groq rate limits | Rank gaps (conflict > future_work frequency > missing_combination > sparse) and develop only the top `C_MAX_GAPS` (≈5). Defaults of 4 agents × 3 rounds (DESIGN §7 example). Summarise the discussion instead of dumping it. Put all of these in config | M |
| 3 | **CSP contract and catalog** (`module_D_workflow_csp_rl/csp.py`). (a) Rejections return `Proposal(status="rejected")`, which raises `ContractError` (INTEGRATION.md). (b) The orchestrator passes no `catalog`, so every dataset gets license `unknown` and is pruned: **all hypotheses are rejected**. (c) `MIN_METHOD_RELEVANCE` token matching against LLM-extracted method names can empty the method domain. (d) Tunables are local constants | (a) Return `ProposalRejection`-shaped objects. (b) Add `DATASET_CATALOG` to config and, for simulated mode, `ALLOW_UNKNOWN_LICENSE_IN_SIM=True`, logged as an `assumption` ledger entry. (c) Fall back to the top-k methods by embedding similarity. (d) Move `NOVELTY_MAX_SIM` and the others to config | M |
| 4 | **`higher_is_better` is lost.** `module_A_tooling/schemas.Proposal` lacks the field, so `conform` drops it. E then hard-codes `True`, which gives the wrong sign for loss, error or latency metrics | Add the field to `Proposal`. E copies it into `ExperimentResult` | S |
| 5 | **Two configs and two schema files disagree.** Root `config.py` (`GENERATOR_MODEL="llama3.1:8b"`, `DEFAULT_LICENSES` includes cc-by-sa) vs `module_A_tooling/config.py` (`qwen3:8b`, different `DEFAULT_LICENSES`, duplicate `MAX_ROUNDS`). The orchestrator imports `DEFAULT_LICENSES` from both (lines 27 and 31). Root `schemas.py` (used by D, the tracker, and the orchestrator's `Gap`/`ResearchRequest`/`Resources`) conflicts with `module_A_tooling/schemas.py` (used by E and F): `Proposal`, `Hypothesis.status` (`superseded` vs `revised`), `Evidence.source_kind`, `RevisionTask.review_id`, `Review` | Make `module_A_tooling/schemas.py` the single source (DESIGN §3). Move `ResearchRequest`, `Budget`, `Resources`, `Gap`, `Task`, `Observation`, `Action`, `Scenario`, `ScenarioReport` and the `LabState` helpers into it. Turn the root `schemas.py` and `config.py` into re-export shims (DESIGN says one `config.py`). Update the imports in D, the tracker, the orchestrator and the tests | M |
| 6 | **Dependencies and install.** `beautifulsoup4` is missing, which breaks the B import and 6 test files. `streamlit` and `jinja2` are not listed. `install.sh` is empty | Update `requirements.txt`. Have `install.sh` pull the Ollama model, pre-download BGE-M3, create `runs/` and check for `GROQ_API_KEY` and `latexmk` | S |
| 7 | **Run-folder collision.** The orchestrator calls `run_module_b(request)`, so B always writes to `runs/run_001`, while the report goes to `runs/<request.id>`. Different topics overwrite each other, and the UI would clash | Pass `run_id=request.id`. Also set `Budget.max_papers` explicitly: `None` becomes 40 + 50 × seeds (140 papers, so 140 LLM reviews) | S |
| 8 | **Reviewer task-ID reuse** (`reviewer.py:_next_task_id`) checks open tasks only, so it raises `ContractError` from round 3 onward | Pass all known task IDs, or continue the numbering from the run | S |
| 9 | **Stale tests.** `test_dedupe`/`test_embed` StepTests fail because the fixtures don't write `seeds.json`/`discovery.json`, which B1 now needs. `test_csp.py:219` imports the old path `module_B_literature_kg.b3_graph` | Update the fixtures and the import | S |

**P0 total ≈ 5–6 days.** Milestone: `python -m module_A_tooling.orchestrator --topic … --seed …`
completes and writes a (placeholder) report.

### P1: Core DESIGN fidelity (required for a "fully integrated" claim)

| # | Area | What's missing | Load |
|---|---|---|---|
| 10 | **LLM roles + Groq** (`llm_client.py`, config) | `LocalServer` already speaks the OpenAI chat format, so Groq (`https://api.groq.com/openai/v1`) needs: an `api_key_env` spec field with a Bearer header (and `validate()` must allow it), a `ROLE_MODELS` map (`experimenter→local`; `reviewer`, `hypothesis_agents`, `evidence_label`, `b4_conflicts→groq_*`; B2 bulk reviews configurable), 429 handling that honours `Retry-After` (today's 1/2/4 s backoff is too short for Groq limits), `structured_output="json_object"` fallback for Groq models without strict json_schema, and token/cost totals per role | M |
| 11 | **Evidence ledger** (Module A + every node) | Only B writes entries (conflicts). Needed: a `ledger` helper (`add`, `get(hypothesis_id=…, tag=…)`) and entries from C (hypothesis, assumptions), D (CSP rejection reasons, license assumption), F.Belief (each evidence item with its quote as `fact`, belief summary), E (result: mean gain, CI, seeds; failures) and F.Reviewer (weaknesses). The reviewer must also **receive the ledger excerpt** (DESIGN F.2 input; not passed today) | M |
| 12 | **F.Belief candidate set** (orchestrator `belief` node) | Uses only `h.supporting_paper_ids`. DESIGN also requires `kb.closest_to_text(h.statement, k)` and both papers of every conflict that touches the candidates. `open_kb` is called without `embed_fn`. The Jaccard similarity should use `b3_normalize.normalize_name` | S–M |
| 13 | **D.1 tracker in the loop** | The tracker is tested but not called. Needed: workflow `Task` templates (`build_kb → hypotheses → proposal` with effects `dataset_selected`, `metric_selected`, `proposal_ready` → `experiment` with effect `evidence_obtained` → review → report), `facts` and `budget_left` in `LabState`, a failed E run calls `finish_task(success=False)` then `requeue_task` (the DESIGN §7.8 replanning step), revision tasks become tracker tasks with `action_type` and `est_cost`, and `allowed_actions` becomes the RL mask | M |
| 14 | **D.3 RL controller** (new `rl_controller.py`, `labsim.py`, train/eval script) | `LinUCB` and `featurize` (9-dim vector), the target rule (highest-severity open task of the chosen type), `LabSim.reset/step` (cost table, E's simulator plus F's `compute_belief`, a hand-written review score), the reward from config weights, training over N episodes, weights saved as `.npz`, deployment with a lower `alpha`, and evaluation against 3 baselines (cheapest-first, reviewer-order, largest-gain) on held-out scenarios (cumulative reward, cost, correct final direction). Replaces the rule-based `controller` node. Stop conditions per DESIGN (rounds, budget, no open critical task and top hypothesis not preliminary) | **XL** |
| 15 | **Loop re-entry nodes** | `read_paper`: label the next unread KB paper closest to H, then rerun F.Belief. `revise_hypothesis`: new C entry `revise_hypothesis(h, task, kb)`, status `revised`, literature re-labelled, experiments kept only if the prediction is unchanged. `analyse_errors`: E analysis run. `address_comment`: ledger note plus close the task. Conditional edges `D.RL → {E, F.Belief, C}` | M–L |
| 16 | **Smaller loop items** | Skip the reviewer when nothing changed (DESIGN 9.1 #3; saves Groq calls). `SqliteSaver` checkpointer with `thread_id=request.id` (resume, UI progress) | S |

**P1 total ≈ 10–12 days** (RL alone ≈ 5).

### P2: Output (report + UI)

| # | Item | Spec | Load |
|---|---|---|---|
| 17 | **`generate_report` → LaTeX/PDF** (new `module_A_tooling/report.py` + `templates/report.tex.j2`; replaces `write_placeholder_report`) | **Built from the ledger.** Sections: request (topic, seeds, budget, stop reason); KB summary (paper count, top concepts, conflicts); hypotheses table (score parts, CSP verdict, belief mean and CI, **PRELIMINARY** badge); per-hypothesis claims grouped by tag with source IDs; experiments table; review rounds and open tasks; RL action trace; bibliography of cited `P*` papers only. Rules: `check_citations` validates every P/E ID against the KB and experiments, removes invalid ones and logs them; "established/proven/confirmed" is blocked for preliminary hypotheses; **all LLM text is LaTeX-escaped**. Compile with `latexmk -pdf -interaction=nonstopmode -halt-on-error` and a timeout. On failure keep `report.tex` plus the log | M |
| 18 | **Streamlit UI** (`app.py` at repo root; register it in README/DESIGN per the repo rules) | Inputs: topic/core prompt (`text_area`) and seed papers (one per line: arXiv ID, DOI or title). Collapsed "Advanced" panel: max papers, max rounds, GPU budget, licenses. Preflight: Ollama reachable, `GROQ_API_KEY` set, `latexmk` present. Run calls `build_lab_graph().stream(..., stream_mode="updates")` and shows per-node progress in `st.status`. Output: download buttons for `report.pdf` and `report.tex`, plus a short summary (top hypothesis, belief, stop reason). Blocking run with state in `st.session_state`; no auth and no multi-user handling | S–M |

**P2 total ≈ 3 days.** Can start once P0 and the ledger (#11) are done; the UI can run in parallel with D.3.

### P3: Fidelity and polish (lower importance)

| # | Item | Load |
|---|---|---|
| 19 | E evaluation harness: 6 DESIGN scenarios (related prior work, limited resources, contradictory evidence, weak hypotheses, failed experiments, conflicting reviews) over KB fixtures, returning `ScenarioReport`. Shares scenario definitions with LabSim | M |
| 20 | E design critic pass (DESIGN E); experimenter LLM through `llm_structured` with role `experimenter` (local) | S |
| 21 | B reviewer-disagreement: an OpenReview fetcher that writes `openreview_scores.json` (`openreview-py` is listed but unused); LLM summary of the disagreement points | M |
| 22 | C gaps: a true "sparse region" (low-density similarity-graph area near `topic_vector`, per DESIGN; the code uses single-paper concepts) and the "limitations" source from `PaperReview.cons` | S–M |
| 23 | Docs: the README repo-layout table uses wrong directory names (`module_a_tooling`, `module_B_literature_kg_literature_kb`, …); INTEGRATION.md is stale (says B is not implemented; entry point is now `module_b.py`); `module_D_workflow_csp_rl/README.md` is a standalone hand-in doc; update the DESIGN §2 model table (Groq roles) | S |
| 24 | Cleanup: remove `schemas.patch`, `SCHEMA_CHANGES.md` and `requirements-before-cpu.txt` (or move them to docs); duplicate imports at `orchestrator.py:27-32`; `ROOT_DIR` points at `module_A_tooling/`, so `runs/` and `cache.db` land inside the package (move them to the repo root) | S |
| 25 | Tuning (DESIGN 9.1): `CI_WIDTH_MAX=0.4` is nearly unreachable, so most runs end "preliminary". Calibrate it on the scenarios | S |

**P3 total ≈ 5 days.**

---

## 3. Importance × workload matrix

| | **S** | **M** | **L/XL** |
|---|---|---|---|
| **Critical** | #1 LLM shim, #4 higher_is_better, #6 deps, #7 run_id, #8 task IDs | #2/#2b Module C, #3 CSP, #5 schema/config merge, #11 ledger, #17 report | — |
| **High** | #9 stale tests, #16 reviewer skip + checkpointer | #10 Groq roles, #12 belief candidates, #13 tracker, #18 UI | #14 RL (XL), #15 re-entry (M–L) |
| **Medium/Low** | #20, #23, #24, #25 | #19 harness, #21 OpenReview, #22 gaps | — |

Total remaining ≈ **23–26 developer-days**. The shortest path to a demoable system (UI → PDF,
rule-based controller) is P0 + #10 + #11 + #12 + #17 + #18 ≈ **11 days**. Adding RL (#13–#15)
brings it to about 18 days.

---

## 4. Recommended order (dependency-driven)

1. **Phase 1, Unblock (P0):** #6 → #5 → #1 → #4 → #3 → #2/#2b → #7 → #8 → #9. Exit test: offline `pytest` is green and one live orchestrator run finishes.
2. **Phase 2, Wire the data:** #10 Groq/roles → #11 ledger → #12 belief candidates → #16.
3. **Phase 3, Output:** #17 report (needs the ledger) → #18 Streamlit UI.
4. **Phase 4, Control:** #13 tracker → #14 LinUCB + LabSim (train and evaluate offline first; it needs only E's simulator and F's `compute_belief`, so it **can start in parallel with Phase 1**) → #15 re-entry nodes.
5. **Phase 5, Polish:** #19–#25, update README/INTEGRATION/DESIGN.

Parallel tracks by module owner: B (#6, #7, #21) · C (#2, #2b, #15 revise, #22) · D (#3, #13, #14) · E/F (#1, #4, #8, #12, #19, #20) · A (#5, #10, #11, #17, #18).

## 5. Key files
- Edit: `module_A_tooling/{orchestrator.py, llm_client.py, config.py, schemas.py}`, `config.py`, `schemas.py`, `module_C_hypothesis/{hypothesizer.py, classes.py}`, `module_D_workflow_csp_rl/{csp.py, tracker.py}`, `module_E_experimenter/runner.py`, `module_F_reviewer_belief/{belief.py, reviewer.py}`, `requirements.txt`, `install.sh`, `README.md`, `INTEGRATION.md`
- New: `module_A_tooling/report.py` (+ `templates/report.tex.j2`), `module_A_tooling/ledger.py`, `module_D_workflow_csp_rl/{rl_controller.py, labsim.py}`, `module_E_experimenter/harness.py`, `app.py`
- Reuse: `LLMClient.call` and `Cache` (A), `open_kb`/`KnowledgeBase` and `normalize_name` (B), `conform` and `Modules` stubs (orchestrator), `compute_belief` and `paired_interval` (F), `SimParams` and `run_experiment` (E, inside LabSim), tracker `allowed_actions` and `eligible_tasks_for_action` (D.1), `Observation.to_vector` (root schemas, for `featurize`)

## 6. Verification (once implemented)
- `pytest tests/`, all offline: existing tests plus new ones for the report (LaTeX escaping, preliminary-word block, invalid citation removal), C with a fake LLM provider, LabSim/LinUCB (beats random and the baselines on held-out scenarios), and tracker integration (a failed run triggers a requeue).
- `tests/test_orchestrator.py` runs a full stubbed loop with the RL controller and produces a `.tex`.
- Live smoke run: the DESIGN §7 topic, 2 seeds, `max_papers≈20`, `max_rounds=2`, which should produce `runs/<id>/report.pdf`.
- `streamlit run app.py`: enter the topic and seeds, watch the node progress, download the PDF and `.tex`.
