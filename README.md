# Multi-Agent Research Laboratory and Peer-Review Board

A multi-agent system that takes a research topic and a few seed papers and works through the research process: it builds a literature knowledge base, proposes hypotheses, designs and runs experiments, reviews its own work, and writes a report in which every claim is tagged and sourced.

The full architecture, interfaces and a worked example are in [`DESIGN.md`](DESIGN.md).

## What it does

Given a request such as *"Improve the factual reliability of question answering with a verification agent"* plus two seed papers, the system:

1. **Builds a knowledge base** by searching outward from the seed papers over the citation graph, then reviews each paper and flags contradictory findings and reviewer disagreement.
2. **Finds gaps and proposes hypotheses** through a multi-agent discussion grounded in the knowledge base.
3. **Turns hypotheses into feasible proposals** (dataset, method, baselines, metric) with a constraint solver, rejecting those that duplicate existing work or break resource limits.
4. **Ranks hypotheses by belief**, a Bayesian estimate of how likely each is to be supported, with an uncertainty interval that updates as evidence arrives.
5. **Runs experiments** (real or simulated) in a sandbox, then has a reviewer agent critique the results and issue typed revision tasks.
6. **Loops** with a learned controller choosing the next action (read a paper, add a baseline, run an ablation, revise the hypothesis) until the budget or round limit is reached.
7. **Writes a report** assembled from an evidence ledger, where each claim is tagged as fact, hypothesis, assumption or speculation.

## Design principles

- **Grounded:** hypotheses, labels and reviews are tied to papers or experiment results. Evidence labels must quote the source abstract, or they are discarded.
- **Honest about uncertainty:** hypotheses with thin evidence are marked *preliminary* and cannot be described as established in the report.
- **Controlled execution:** code runs in a sandbox with no network access, and datasets are downloaded only after the user approves source, size and license.
- **Modular:** six modules with fixed input and output types that communicate only through a shared state object and the ledger.

## Modules

| Module | What it does |
|---|---|
| **A: Tooling and Report Generation** | Shared infrastructure: LLM client with schema validation, shared state and ledger, sandboxed code execution, dataset permission gate, citation checking, final report |
| **B: Literature, Knowledge Base, and Conflict Detection** | Best-first citation search, knowledge graph (citation and mutual-kNN similarity edges), structured paper reviews, conflict detection |
| **C: Hypothesis Generation** | Gap mining and multi-agent hypothesis generation with scoring |
| **D: Workflow Tracker, CSP, and RL Controller** | Which steps may run and replanning on failure, proposal construction as a constraint problem, and a LinUCB controller trained on a process simulator (LabSim) |
| **E: Experimenter and Evaluation Harness** | Experiment design and runs (real or simulated), and the scenario harness for testing the whole system |
| **F: Reviewer and Belief Model** | Beta-Bernoulli belief model over literature and experiment evidence, and the structured peer review |

## Tech stack

- **Orchestration:** LangGraph over a single shared state, with a SQLite checkpointer
- **Models:** Ollama (local) and Groq (hosted), with the model for each role set in `config.py`
- **Storage:** networkx graph, NumPy embeddings, SQLite cache
- **Validation:** Pydantic schemas on every LLM call

## How to run it (step by step)

### Prerequisites

- Python 3.12
- [Ollama](https://ollama.com), which runs the language model on your machine
- A TeX installation with `latexmk`, for the PDF report (without it you get only the `.tex` source)
- Optional: a [Groq](https://console.groq.com/docs/models) API key and a
  [Semantic Scholar](https://www.semanticscholar.org/product/api) API key

### Every time you run it

**Step 1. Start Ollama in its own terminal and leave it running.** Its context must be at least as large as
`config.LLM_MODELS[...]["context_tokens"]`, because Ollama silently cuts longer prompts. For qwen3:8b on an
8 GB GPU:

```bash
OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

### One-time setup

**Step 2. Get the code.**

```bash
git clone https://github.com/Joel-VO/MultiAgentResearchLab-AI-Project.git
cd MultiAgentResearchLab-AI-Project
```

**Step 3. Create a virtual environment and install the Python packages.**

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Step 4. Login to huggingface.** This is needed to download the BGE-M3 embedding model (about 2.2 GB). If you don't have a Hugging Face account, create one at https://huggingface.co/join. Then run the following command and follow the instructions to log in. The `--force` flag ensures that any existing credentials are overwritten.

```bash
hf auth login --force
```


**Step 5. Download the models.** This pulls qwen3:8b into Ollama, downloads the BGE-M3 embedding model
(about 2.2 GB) and checks the optional tools.

```bash
bash install.sh
```

**Step 6 (optional). Add API keys.** Put them in a `.env` file at the repo root (gitignored, loaded by
`config.py`) or export them in your shell:

```bash
GROQ_API_KEY=...   # optional: moves the reviewer, hypothesis agents and evidence labels to Groq (LAB_USE_GROQ=0 keeps all local)
S2_API_KEY=...     # optional but recommended: without it Semantic Scholar rate-limits title search (HTTP 429);
                   # give seed papers as arXiv IDs or DOIs in that case
```

### Every time you run it

**Step 7. In a second terminal, activate the environment.**

```bash
cd MultiAgentResearchLab-AI-Project
source venv/bin/activate
```

**Step 8. Start a run, using either the web UI or the command line.** Both run the same pipeline.

Web UI (research direction and seed papers in, PDF/LaTeX report out). It opens in your browser and checks
your setup (Ollama, models, keys, LaTeX) before a run:

```bash
streamlit run app.py
```

Command line:

```bash
python -m module_A_tooling.orchestrator --topic "Improve the factual reliability of question answering with a verification agent" \
    --seed 2309.11495 --seed 2303.17651 --max-papers 20 --max-rounds 3
```

For a quick first try, use `--max-papers 5 --max-rounds 1`.

**Step 9. Find the results.** Each run writes to `module_A_tooling/runs/<request id>/`:

- `report/report.pdf` and `report/report.tex`: the final report
- Module B's files: knowledge base, paper reviews, graph and conflicts
- `checkpoints.db`: the LangGraph checkpoint. If a run crashes, re-run the same command with
  `--request-id <id>` to resume it.

A 20-paper run with local models takes roughly 15-40 minutes.

Experiments are **simulated** (`config.EXPERIMENT_MODE`); real runs need Module A's sandbox and dataset gate,
which are not built yet.

All settings (models by role, budgets, thresholds) are constants in `module_A_tooling/config.py`
(the root `config.py` re-exports them).

### Other commands

**RL controller.** `module_D_workflow_csp_rl/linucb_weights.npz` is the LinUCB policy trained on the LabSim
simulator. Retrain and compare with the baselines after changing the reward, costs or LabSim:

```bash
python -m module_D_workflow_csp_rl.train_rl          # writes linucb_weights.npz and rl_eval.json
```

**Tests** (offline: no Ollama, internet or embedding model):

```bash
pytest tests/                       # everything
pytest tests/test_integration.py    # real C, D, E, F, controller and report; only B and the LLM server faked
python -m tests.test_ef_standalone  # live demo of E and F on the DESIGN.md Section 7 example (needs Ollama)
```

## Repo layout

One package per module. Directory names follow `DESIGN.md` (module letter plus module name).

| Module | Directory | Contents |
|---|---|---|
| A | `module_A_tooling/` | `schemas.py` (shared types), `config.py`, `llm_client.py` (role-based LLM calls, cache, Groq), `ledger.py`, `orchestrator.py` (LangGraph), `report.py` + `templates/` (LaTeX report) |
| B | `module_B_literature_kg/` | `module_b.py` (entry point), `b0/` search, dedupe, embeddings; `b2/` paper reviews; `b3/` knowledge graph; `b4/` conflicts; `interface.py` (KB types and queries) |
| C | `module_C_hypothesis/` | `hypothesizer.py` (gap mining, multi-agent discussion, scoring, revision), `classes.py` (agents) |
| D | `module_D_workflow_csp_rl/` | `tracker.py` (D.1), `csp.py` (D.2), `rl_controller.py`, `labsim.py`, `train_rl.py` (D.3) |
| E | `module_E_experimenter/` | `runner.py` (design + simulated runs), `samples.py` |
| F | `module_F_reviewer_belief/` | `belief.py` (F.1), `reviewer.py` (F.2) |
| UI | `app.py` | Streamlit front end |

Rules:

- Modules talk to each other only through `LabState` and the ledger (Module A). Do not import one module's internals from another.
- Keep one module per directory. Sub-parts (D.1, D.2, F.1, ...) are files inside their module, named after the sub-part.
- If you add code that does not fit an existing module, say so in the PR and add it to `DESIGN.md` rather than creating an unlisted directory.

## Limitations
* The system as is is deterministic

## Contributing

### Keep dependencies and ignored files current

Update these in the same commit as the change that needs them:

- **`requirements.txt`**: any package added, removed or version-pinned.
- **`install.sh`**: any new setup step (system package, model pull, folder creation, env var).
- **`.gitignore`**: any new generated or local file (caches, SQLite files, embeddings, downloaded datasets, run outputs, `.env`, API keys).

### Keep the design current

If an edit changes the structure, update `DESIGN.md` in the same commit. That means a new, renamed, merged or removed module; a changed input or output type; or a changed pipeline step. Keep module letters, names and directory names in sync with it.

Code that only fills in the existing design does not need a `DESIGN.md` change.
## License

This project is released under the [MIT License](LICENSE).

In short, anyone may use, copy, modify, merge, publish, distribute, sublicense and sell copies of the software, for private or commercial purposes, provided that:

- the copyright notice and the MIT license text are included in all copies or substantial portions of the software; and
- it is understood that the software is provided "as is", without warranty of any kind, and the authors are not liable for any claim, damages or other liability arising from its use.

Third-party dependencies (see `requirements.txt`) and the models and datasets you use with this project keep their own licenses and terms; check them before redistributing anything.
