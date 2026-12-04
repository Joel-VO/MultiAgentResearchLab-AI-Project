# How the modules fit together

This document explains how the six modules are joined into one pipeline: who runs when, how data moves
between them, and what keeps one module's mistake from quietly breaking the next. For the exact input and
output types of each module, see `INTEGRATION.md` at the repo root. This document is about the *logic*.

Almost all of it lives in one file: `module_A_tooling/orchestrator.py`.

## The big picture

The modules never call each other. Each one is a **step** in a graph, and the steps share one **state**,
a single dictionary that holds everything the run knows so far. A step reads what it needs from the state,
does its work, and returns only the pieces it changed. The orchestrator merges those changes back in and
moves on to the next step.

The graph is built with LangGraph. Here is the flow:

```
START
  │
  ▼
B_literature ──► C_hypotheses ──► D_csp ──(no proposal passed)──────────────────────► A_report ──► END
                                    │                                                  ▲
                                    ▼                                                  │
                                 F_belief ──► E_experiment ──► F_review ──► D_controller ──(stop)
                                                  ▲                               │
                                                  │      the controller picks one │
                                                  ├──── E_experiment ◄────────────┤
                                                  ├──── F_read_paper ◄────────────┤
                                                  ├──── C_revise     ◄────────────┤
                                                  └──── D_address    ◄────────────┘
                                                     (each of these then goes to F_review)
```

In words:

1. **B** builds the knowledge base from the seed papers.
2. **C** finds gaps in it and turns them into hypotheses.
3. **D (CSP)** turns each hypothesis into a doable proposal, or rejects it. If nothing survives, we go
   straight to the report.
4. **F (belief)** reads the literature for each surviving hypothesis, scores them, and picks the best one.
5. **E** runs the first experiment on it.
6. **F (reviewer)** reviews the results and raises revision tasks.
7. **D (controller)** decides what to do next, or decides to stop.
8. The chosen action runs, then it's back to the reviewer, and around again.
9. **A** writes the report.

## The shared state (`LabState`)

The state is a dictionary with a fixed set of keys. Each key has one owner, the step that writes it:

| Key | Written by | What it holds |
|---|---|---|
| `request` | start | topic, seed papers, budget |
| `kb`, `paper_reviews`, `conflicts` | B | the knowledge base handle, a review per paper, contradictions between papers |
| `gaps`, `hypotheses` | C (and C_revise) | research gaps and the hypotheses built from them |
| `proposals`, `rejections` | D.CSP | accepted plans, and why the others were rejected |
| `evidence`, `beliefs`, `selected_hypothesis_id` | F.belief (and E, read_paper, revise) | every piece of evidence, the belief per hypothesis, which one we're testing |
| `experiments` | E | every experiment result |
| `reviews`, `revision_tasks`, `closed_task_ids` | F.reviewer | reviews, tasks raised, tasks closed |
| `tasks`, `facts`, `next_action`, `rl_log` | D.tracker and D.controller | workflow bookkeeping and the controller's decisions |
| `round`, `budget_left`, `stop_reason` | reviewer, controller | progress counters |
| `ledger` | every step | the evidence ledger (see below) |
| `report_path` | A | where the PDF ended up |

Two merge rules matter:

- **Collections keyed by ID** (hypotheses, evidence, experiments, …) are *merged*. A step can return just
  `{"H3": new_version}` and the other hypotheses stay as they were.
- **Logs** (`ledger`, `reviews`, `rejections`, `closed_task_ids`) are *append-only*. Steps add to them;
  nobody rewrites history.

## Checking every hand-off (`conform`)

Every time a module returns something, the orchestrator checks it against the agreed type before it goes
into the state. If Module C returns a hypothesis with a missing field, the run stops right there with a
`ContractError` that names the module, the expected type and the field that failed, instead of crashing
three steps later somewhere confusing.

The check compares *fields*, not Python classes. A module can use its own class as long as the fields
match, and extra fields are simply dropped.

## Plugging modules in (`Modules`)

The orchestrator doesn't import the modules directly. It holds a `Modules` object with one entry per
module function (`run_module_b`, `hypothesise`, `build_proposals`, `run_experiment`, `review`, and so on).
By default each entry points at the real code, loaded only when first called. That has two benefits:

- **One broken module doesn't stop the graph from being built.** You get a clear error when that step is
  reached, naming the function that couldn't load.
- **Tests can swap in fakes.** `tests/test_orchestrator.py` replaces every module with a stub, and
  `tests/test_integration.py` uses the real C, D, E and F with only B and the LLM faked.

## The loop, in more detail

### The first pass

`F_belief` runs once, for all proposals. For each hypothesis it picks candidate papers, has them labelled,
computes the belief, then ranks all hypotheses by the **bottom** of their belief range and marks the top
one `selected`. From here on, the loop works on that single hypothesis.

`E_experiment` then runs the main experiment straight away, with no controller decision needed.

### Each round after that

1. **`F_review`** writes a review. To save LLM calls, it's skipped if the last action produced nothing new
   (for example, a paper that turned out to be neutral). A review increases the round counter.

2. **`D_controller`** does four things:
   - **Scores the last decision.** It compares the state before and after: did the review score go up, did
     the belief range narrow, did the action succeed, what did it cost? That reward is logged, and the RL
     policy learns from it.
   - **Checks whether to stop.** It stops after `MAX_ROUNDS` (3) rounds, when the budget can't cover even
     the cheapest action, or when the hypothesis is no longer preliminary and no critical task is open.
   - **Works out what's allowed.** The workflow tracker (D.1) turns each possible action into a task with
     preconditions and checks them. For example, `add_baseline` needs an open baseline task, and
     `read_paper` needs an unread paper.
   - **Picks the action.** The LinUCB policy (D.3) chooses the action *type*; a fixed rule then picks the
     *target*, the most severe open task of that type. The cost comes off the budget.

3. **The chosen action runs:**

   | Action | Step | What happens |
   |---|---|---|
   | `run_experiment`, `add_baseline`, `ablation`, `analyse_errors` | `E_experiment` | E runs an experiment of that kind; F turns it into evidence and updates the belief |
   | `read_paper` | `F_read_paper` | F labels the next closest unread paper and updates the belief |
   | `revise_hypothesis` | `C_revise` | C rewrites the hypothesis; F re-labels all its papers and sets old experiment evidence to neutral |
   | `address_comment` | `D_address` | the task is closed with a note in the ledger, no new evidence |

4. Back to `F_review`.

### Failure and retries

If an experiment fails, the tracker marks its task as failed and puts it back in the queue with a "reduced
batch" flag (as long as it has attempts left). The retry runs with half the failure chance. Once a task
runs out of attempts, the controller is no longer allowed to pick it. This is the "replanning" step from
`DESIGN.md`.

If C's revision fails, the task stays open and a note goes in the ledger. If the reviewer's LLM fails,
Module F writes a rule-based review instead. The loop is designed never to stop just because one model call
went wrong. The exception is a configuration error, such as the model server being unreachable: that stops
the run, because carrying on would only produce garbage.

## The evidence ledger

Every step writes short, tagged statements to the ledger (`module_A_tooling/ledger.py`):

- **fact**: something measured or quoted (a paper's verified quote, an experiment's gain, a belief value)
- **hypothesis**: a claim we're testing
- **assumption**: something we're taking on trust (unknown dataset license, simulated results)
- **speculation**: a reviewer's opinion

Each entry records its sources (paper IDs `P…`, experiment IDs `E…`) and which module wrote it. The report
is built **only from the ledger**, so anything in the report can be traced back to where it came from. The
reviewer also gets the recent ledger entries, so its weaknesses can point to them.

## Saving progress and resuming

Each run gets its own folder, `module_A_tooling/runs/<request id>/`. Module B writes its files there, and
LangGraph saves the state after every step to `checkpoints.db` in the same folder. If a run crashes,
starting it again with the same request ID (`--request-id`) picks up from the last finished step. A run
that already finished won't restart, because its append-only logs would be duplicated; start a new
request instead.

## Settings and models

All settings are in `module_A_tooling/config.py`. Each LLM call names a **role** (`experimenter`,
`reviewer`, `evidence_label`, the hypothesis agents, and so on), and the config maps each role to a model.
By default everything runs locally on Ollama. If `GROQ_API_KEY` is set, the heavy roles (reviewer,
evidence labels, hypothesis agents) move to Groq's larger models, while the experimenter stays local.

## Changing or adding a module

1. Keep the function signature from `INTEGRATION.md`, or update that file and `conform` will enforce the
   new shape.
2. Return only the state keys your step owns.
3. Write ledger entries for anything the report should be able to say.
4. If you add a new step, add it to `Modules`, add a node and its edges in `build_lab_graph`, and add a
   stubbed test in `tests/test_orchestrator.py`.

## How to check that the integration still works

```bash
pytest tests/test_orchestrator.py    # whole graph with every module stubbed
pytest tests/test_integration.py     # real C, D, E, F, controller and report; B and the LLM faked
pytest tests/                        # everything
```

## Known gaps

- Experiments are simulated with a fixed effect of +2%, so the loop runs end to end but the experiment
  numbers aren't real.
- The CSP can pick a dataset or metric the hypothesis didn't mention, so the experiment tests something
  slightly different from the claim.
- What the RL policy learns during a real run isn't saved, so the next run starts again from the LabSim
  training.
- The E design critic, the scenario test harness and the OpenReview fetcher are not built yet.
