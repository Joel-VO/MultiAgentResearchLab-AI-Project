# Module E: Experimenter

Code: `module_E_experimenter/runner.py` (the experimenter) and `module_E_experimenter/samples.py` (example inputs).

## What it is for

By the time the pipeline reaches Module E, we already have a hypothesis (from Module C) and a concrete plan
for testing it (a *proposal* from Module D: which dataset, which method, which baselines, which metric).
Module E's job is to run that test and hand back the numbers.

Right now the experiments are **simulated**. There is no code that actually trains or evaluates a model yet.
E generates believable-looking results with a small random model. That is enough to exercise the rest of the
system (belief, reviewer, RL controller, report), but it means the numbers are not real findings. More on that
under "Limits" below.

## What goes in and what comes out

There is one entry point:

```python
run_experiment(proposal, hypothesis, task=None, sim=None, n_seeds=3,
               mode="simulated", use_llm=True, client=None, result_id="E1") -> ExperimentResult
```

**In:**

- `proposal`: what to test (dataset, method, baselines, metric, and whether higher is better for that metric).
- `hypothesis`: the claim being tested. Only used to write the design text.
- `task` (optional): a revision task from the reviewer, such as "add a stronger baseline". Its type decides
  what kind of experiment this is.
- `sim`: the simulator settings (see below).
- `n_seeds`: how many times to repeat the run. The default is 3 (`MIN_SEEDS` in the config).
- `result_id`: the ID to stamp on the result, like `E1`, `E2`, and so on.

**Out:** an `ExperimentResult`, which holds:

- `kind`: `main`, `baseline`, `ablation` or `analysis`
- `design`: a short text describing the experiment
- `metrics` and `baseline_metrics`: one number per seed for the method and for the baseline
- `status`: `ok` or `failed`, plus an `error` message if it failed
- `task_id`: which reviewer task this run was answering, if any

## How a run works, step by step

1. **Work out the kind of experiment.** No task means it's the main experiment. A `baseline` task gives a
   baseline run, an `ablation` task an ablation run, and an `analysis` task an analysis run.

2. **Write the design text.** E asks the local LLM (role `experimenter`, usually qwen3 on Ollama) for a
   description of the experiment in at most three sentences: what is compared, how, and what result would
   support the hypothesis. If the model is down or returns something unusable, E falls back to a fixed
   template like *"[main] Evaluate 'X' against Y on Z, measuring accuracy over 3 seeds."* Either way the run
   carries on.

3. **Maybe crash.** With probability `p_fail` (10% by default) the run "fails" with a simulated out-of-memory
   error and returns straight away with `status="failed"`. This exists so the rest of the system has to deal
   with failed runs, which the workflow tracker does by retrying with a smaller batch.

4. **Generate the numbers.** For each seed:
   - the baseline score is drawn around `baseline_mean` (0.60), with some noise;
   - the method's score is **the same baseline score plus a gain**, where the gain is drawn around
     `true_effect` (0.02), with the same amount of noise.

   Building the method score on top of the same baseline draw is deliberate. It pairs the two numbers per
   seed, the way a real experiment compares two systems on the same data split. Module F later looks at the
   per-seed *differences*, which is a fairer comparison than two separate averages.

5. **Respect the metric's direction.** For metrics where lower is better (error rate, latency, loss), the
   gain is subtracted instead of added, so "the method is better" still means what it should.

## The simulator settings (`SimParams`)

| Setting | Default | Meaning |
|---|---|---|
| `true_effect` | 0.02 | How much better the method really is. Zero or negative means the hypothesis is false. |
| `noise` | 0.01 | How much each seed wobbles. |
| `baseline_mean` | 0.60 | The typical baseline score. |
| `p_fail` | 0.1 | Chance that a run crashes. |
| `rng_seed` | 0 | Makes the random draws repeatable. |

## Where E is used

- **In the main loop** (`module_A_tooling/orchestrator.py`, the `E_experiment` node). It runs once straight
  after the belief step, then again whenever the RL controller chooses `run_experiment`, `add_baseline`,
  `ablation` or `analyse_errors`. Each run gets a new `rng_seed`, so repeated runs don't produce identical
  numbers. After a failed run, the retry gets half the failure chance (the "reduced batch" replanning step).
- **In LabSim** (`module_D_workflow_csp_rl/labsim.py`), the fake lab used to train the RL controller. There
  the LLM is switched off and `true_effect` varies by scenario, so the controller sees both true and false
  hypotheses.

## Trying it on its own

`samples.py` holds the worked example from `DESIGN.md` Section 7: one hypothesis (a separate
retrieval-grounded verifier beats self-verification on TruthfulQA), its proposal, three reviewer tasks and
four papers. You can run E and F on it without the rest of the pipeline:

```bash
python -m tests.test_ef_standalone     # live demo, needs Ollama running
pytest tests/test_e_f.py               # offline tests, no LLM needed
```

## Limits (read this before trusting a result)

- **The numbers are made up.** The main loop always uses the default `true_effect` of 0.02. So every
  hypothesis, on any topic, comes out about 2% better than its baseline. That says nothing about whether
  the idea actually works.
- **The design text doesn't change the result.** The LLM writes a description, but the numbers come only
  from `SimParams`.
- **The design critic isn't built.** `DESIGN.md` describes a second agent that checks the design (does it
  isolate the claimed effect, are the baselines fair). That pass isn't implemented yet.
- **No real mode.** `mode="real"` raises `NotImplementedError`. Real runs need Module A's sandbox and dataset
  permission step, plus two or three parameterised experiment scripts that the experimenter fills in.

## Additional Implementation Notes

### ExperimentResult details

The returned `ExperimentResult` also records:
- `proposal_id` and `hypothesis_id`: IDs of the associated proposal and hypothesis.
- `mode`: execution mode (`simulated`).
- `seed_indices`: indices of the seeds used, from `0` to `n_seeds - 1`.
- `n_samples`: set to `N_SAMPLES` (500). This does not represent 500 seeds or 500 individually generated observations.

Other fields follow the shared schema in `module_A_tooling/schemas.py`.

### Experiment kinds: implementation vs. intent

Although the runner supports `main`, `baseline`, `ablation`, and `analysis` experiment kinds, these currently affect only the result metadata and design prompt.

They do not trigger distinct experimental procedures:
- `baseline` does not execute a separately selected baseline experiment.
- `ablation` does not remove any model components.
- `analysis` does not perform a separate error-analysis procedure.

All kinds currently use the same simulated metric-generation process.

### LLM implementation

When enabled, experiment-design generation uses Module A's `llm_structured()` function with the `experimenter` role and a `DesignDraft` schema. The prompt includes the hypothesis, experiment kind, dataset, method, baselines, metric, seed count, and optional reviewer task.

If the LLM call fails or returns empty text, the runner retains the template-generated design.

### Shared dependencies and integration

Module E uses the shared `Proposal`, `Hypothesis`, `RevisionTask`, and `ExperimentResult` schemas from `module_A_tooling/schemas.py`, along with Module A's shared LLM client and configuration.

Failed-run retries are handled externally by the workflow tracker/controller. Module F consumes eligible experiment results and converts them into evidence for subsequent belief updates.