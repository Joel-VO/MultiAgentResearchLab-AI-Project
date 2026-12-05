# Contributions

This project is a multi-agent research lab split into six modules (A to F). Most modules were built in
parallel by different people during October and November 2026, then joined into one pipeline at the end
of November. This file gives a broad picture of who built what.

For how the system works, see `DESIGN.md`. For per-module documentation, see the `Documentation/` folder.
For the rules each module must follow at its hand-off, see `INTEGRATION.md`.

## At a glance

| Person | Area | Main pieces |
|---|---|---|
| Joel Varghese Oommen | Project setup, Modules E and F, integration | repo and design setup, experimenter, belief model, reviewer, orchestrator, ledger, RL controller, report, web app |
| Hariteja Tatavarthi | Module B (lead), Module A tooling | Module B interface, literature search pipeline, paper reviews, settings, cache, shared LLM client |
| Likan Kumar Sahoo | Module B | knowledge graph, conflict detection, OpenReview reader |
| Himprakash Deka | Module C | multi-agent hypothesis generation |
| Vikash Kumar Mishra | Module C | gap mining |
| Vishal Verma | Module D.1 | workflow tracker |
| Abhishek Dubey | Module D.2 | constraint solver (CSP) |
| Samiksha Mahapatra | Modules E and F | first version of the experimenter and evaluator |

## Joel Varghese Oommen (A26CS08013)

**Project setup.** Created the repository and its basics: license, README, `.gitignore`, requirements and
the first version of `DESIGN.md`, the plan the whole team built against. Wrote the first settings file, a
first client for running models locally through Ollama (later replaced by the shared LLM client), and a
starter set of shared data types so every module could begin from the same shapes.

**Modules E and F.** Built the working versions, starting from Sumi's first draft:

- **E, the experimenter** (`module_E_experimenter/runner.py`): runs an experiment for a proposal. For now it
  simulates the results, with paired baseline and method scores per seed and random failures.
- **F.1, the belief model** (`module_F_reviewer_belief/belief.py`): keeps a running estimate of how likely
  each hypothesis is to be true, from experiments and papers. Paper labels must quote the abstract word for
  word, or they are thrown away.
- **F.2, the reviewer** (`module_F_reviewer_belief/reviewer.py`): an LLM peer reviewer that scores the work,
  lists weaknesses and raises revision tasks, with a rule-based fallback so the loop never stops there.
- Example inputs (`samples.py`) and tests (`tests/test_e_f.py`, `tests/test_ef_standalone.py`).

**Integration.** Wrote `INTEGRATION.md` and started the orchestrator, then did the main integration
(Pull Request #4), which joined the six modules into one pipeline:

- one source for the shared data types and settings, and LLM "roles" that can run locally or on Groq;
- the evidence ledger, which the report is built from;
- the full LangGraph loop, with checks at every hand-off and saved progress so a crashed run can resume;
- the RL controller (D.3), its training simulator LabSim and the training script;
- the LaTeX/PDF report, the Streamlit web app and `install.sh`;
- new tests, including a full integration test.

**Cleanup and documentation.** Removed stale files (Pull Request #5) and wrote `Documentation/Module_E.md`,
`Documentation/Module_F.md`, `Documentation/Integration.md` and the step-by-step run guide in the README.

## Hariteja Tatavarthi (A26CS08016)

**Module B interface.** Defined Module B's contract with the rest of the system
(`module_B_literature_kg/interface.py`): the paper, review and conflict types, and how other modules open
and query the knowledge base. Updated `DESIGN.md` to match.

**Module A tooling.** Wrote the main settings file (`module_A_tooling/config.py`), the SQLite cache
(`cache.py`) and the shared LLM client (`llm_client.py`), which replaced the earlier Ollama-only client and
is now used by every module.

**Literature pipeline (B0).** Built the part that turns seed papers into a set of related papers: resolving
the seeds, searching outward through citations, removing duplicates, computing embeddings, fetching full
text and keeping a manifest so steps can resume. Came with a large test suite under `tests/Module_B/`.

**Paper discovery (B1).** Built the step that decides which papers enter the knowledge base (`module_B_literature_kg/b0/b1_discovery.py`). It follows the seeds' citations best-first, scores every paper for relevance to the topic and the seeds, and keeps the relevant ones inside a fixed paper budget. Every score, including those of rejected papers, is saved in `discovery.json`, so the thresholds can be tuned later without new API calls.

**Paper reviews (B2).** Built the structured review of each paper (`b2/`), including its own quote check and a tool for comparing models. Papers that are not seeds are reviewed from their title and abstract only, while seed papers are reviewed from their full text, cut into sections and read in focused calls.

**Putting Module B together.** Wired the B3 and B4 steps into the pipeline, wrote the single entry point
`module_b.py`, and adjusted the orchestrator and config for Module B. Also wrote analysis scripts for tuning
the paper search (`tests/compare_discovery.py`, `tests/run_anchor_weight.py`).

During integration, Module B was given one run folder per request and configurable retries for Semantic
Scholar (see `Documentation/Integration.md`).

## Likan Kumar Sahoo (26CS06017)

Built Module B's knowledge graph and conflict detection:

- **B3, knowledge graph** (`b3/b3_graph.py`, `b3/b3_normalize.py`): connects papers by citation and by
  similarity, with name cleaning so the same dataset or method written two ways counts once.
- **B4, conflicts** (`b4/b4_conflicts.py`): finds papers whose findings contradict each other.
- **OpenReview reader** (`b4/b4_openreview.py`): reads reviewer scores, for spotting reviewer disagreement.

These were later moved into their own sub-folders and connected to the pipeline as part of Module B.

## Himprakash Deka (26CS06011)

**Module C, hypothesis generation.** Set up the Module C package. Built the multi-agent hypothesizer (`module_C_hypothesis/hypothesizer.py`, `classes.py`), in which researcher and critic agents discuss each gap over several rounds and a lead agent writes the final hypotheses, and the other helper functions and classes in the module.

**Documentation.** Wrote `Documentation/Module_C.md` and updated the README's setup steps.

During integration, Module C was adapted to the shared LLM client and data contracts, the number of LLM calls per run was reduced, and a hypothesis revision step was added for the loop (see `Documentation/Integration.md`).

**Final Presentation** Recorded, Edited and voiced the final presentation for the submission.

## Vikash Kumar Mishra (26CS06013)
**Module C, Gap Miner.** Built the gap miner, which finds open questions in the literature by looking for conflicting claims, future work statements, sparse regions of the knowledge graph, missing combinations of methods, datasets and metrics (`module_C_hypothesis/hypothesizer.py`).

## Vishal Verma (26CS06015)

**D.1, workflow tracker** (`module_D_workflow_csp_rl/tracker.py`). Decides which steps are allowed to run:
it checks each task's preconditions and the budget, tracks attempts, and puts a failed task back in the queue
so it can be retried. Wrote its tests (`tests/test_tracker.py`) and usage notes
(`module_D_workflow_csp_rl/README.md`).

During integration, the tracker was connected to the loop and now decides which actions the RL controller is
allowed to choose.


## Abhishek Dubey (A26CS06011)

**D.2, constraint solver** (`module_D_workflow_csp_rl/csp.py`). Turns a hypothesis into a concrete,
runnable proposal (dataset, method, baseline, metric) or rejects it with clear reasons. It uses no LLM, so
its answers are repeatable and every rejection can be explained. Main pieces:

- **The constraint problem.** The choices are dataset, metric, method and baseline, and the options come
  straight from the concept nodes in Module B's knowledge graph. Options that can never work are removed
  first (disallowed or unknown license, over the GPU-hour budget, sensitive data without ethics clearance,
  a method unrelated to the hypothesis). A backtracking search then looks for a valid combination.
- **Rules it enforces.** Novelty (too close to an existing paper means rejected), license, compute budget,
  ethics, and compatibility: the metric and the baseline must both appear with the chosen dataset in the
  literature, and the baseline must differ from the method.
- **Reading the hypothesis.** A sentence like "X improves Y over Z" is split so that X becomes the method
  and Z the baseline. The best matching options are tried first, so the proposal follows what the
  hypothesis actually says.
- **Useful output.** An accepted proposal carries the estimated GPU hours, whether higher or lower metric
  values are better, and a constraint report. A rejected one carries the reasons that stopped it, which
  Module C can use to revise the hypothesis.
- **Checked against the other modules.** Confirmed that it uses the shared types in `schemas.py` and works
  on graphs built by Module B's own graph builder, and identified what still has to be supplied for real
  runs (a dataset license and cost catalog, and a text-embedding function for the novelty check).

**Tests** (`tests/test_csp.py`, 22 tests). They cover the project scenarios that apply to this module:
closely related prior work, limited resources, licensing and ethics, and compatibility. They include the
exact novelty threshold, a budget that forces a cheaper dataset, and a run on a real graph produced by
Module B. The tests also caught and fixed a bug where the solver could swap the method and baseline roles.

During integration, the solver's rejections were put in the agreed format and unknown dataset licenses were
allowed for simulated runs (see `Documentation/Integration.md`).

## Samiksha Mahapatra (MS.R, Audit)

Wrote the first version of Modules E and F: an experiment runner, an evaluator and a standalone test script.
Then added docstrings and moved the tests into the `tests/` folder. This was the starting point for the
working versions of E and F.

## Shared work

- `DESIGN.md`: started by Joel, with Module B's sections and interface updates by Hariteja, and later updates
  during integration.
- `README.md`: Joel, Hariteja and Himprakash.

## Timeline

- **27 September 2026**: repository created.
- **9–12 October**: project setup, settings and Ollama client, starter data types; first version of E and F;
  Module B interface; Module C started.
- **16–30 October**: Module C gap miner and hypothesizer; D.1 tracker; D.2 constraint solver; Module A
  config and cache; B0 literature pipeline; B3, B4 and OpenReview reader; working versions of E and F.
- **10 November**: integration plan and the first orchestrator.
- **14–23 November**: shared LLM client, B2 paper reviews, Module B working end to end.
- **30 November**: integration merge (Pull Request #4). The full pipeline runs from seed papers to a PDF
  report.
- **4 December**: cleanup (Pull Request #5) and module documentation.
