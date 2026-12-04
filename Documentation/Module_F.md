# Module F: Belief and Reviewer

Code: `module_F_reviewer_belief/belief.py` (F.1, the belief model) and
`module_F_reviewer_belief/reviewer.py` (F.2, the reviewer).

Module F has two jobs:

1. **Belief (F.1):** keep track of how likely each hypothesis is to be true, given everything we've seen so
   far, and say how sure we are.
2. **Reviewer (F.2):** act like a peer reviewer. Read the hypothesis, the experiments and the current belief,
   point out weaknesses, and hand out concrete revision tasks.

---

## Part 1: the belief model (F.1)

### The idea

Think of it as a scorecard with two columns, **for** and **against**. Each piece of evidence (a paper or an
experiment) puts some points in one column. A strong, relevant piece of evidence adds a lot; a weak,
loosely related one adds a little. Neutral evidence adds nothing.

From the two totals we get:

- **the belief**: roughly, the share of points in the "for" column (a number between 0 and 1);
- **a range around it** (a 90% interval): how much that number could move with more evidence. Little
  evidence gives a wide range; lots of consistent evidence gives a narrow one.

Statistically this is a Beta distribution that starts at Beta(1, 1), which means "no idea, anything from 0
to 1 is equally likely". Each piece of evidence adds its weight to α (for) or β (against).

### Where evidence comes from

**From experiments** (`experiment_evidence`). No LLM is involved here, just arithmetic.

1. For each seed, take *method score minus baseline score*. If lower is better for this metric, flip the
   sign.
2. Average those differences and build a 90% interval around the average (a t-interval, which suits a small
   number of seeds).
3. Read the interval:
   - entirely above zero → **supports** the hypothesis
   - entirely below zero → **contradicts** it
   - crosses zero → **neutral** (we can't tell)
4. The weight depends on how many seeds were used: `min(1, seeds / 3)`. Three or more seeds count fully.

Failed runs and `analysis` runs don't produce evidence. An analysis run explains results; it doesn't test
the claim.

**From papers** (`candidate_paper_ids` and `literature_evidence`).

1. **Choose which papers to read.** We take the papers Module C cited for the hypothesis, plus the 5 papers
   in the knowledge base whose text is closest to the hypothesis (`BELIEF_K_CLOSEST`), plus both papers of
   any conflict that touches one of those. The last part matters: if two papers disagree, we want to see
   both sides, not only the one that agrees with us.
2. **Ask the LLM to label each paper** (role `evidence_label`, temperature 0). It answers whether the paper
   supports, contradicts or says nothing about the hypothesis; whether the evidence is *direct* (same
   intervention, same kind of outcome) or *indirect* (related idea, different task, weaker proxy); and it
   must **quote one sentence from the abstract** to back up the label.
3. **Check the quote.** If that sentence isn't actually in the abstract (ignoring case and spacing), the
   label is thrown away. This is the main guard against the model inventing evidence. Papers with no
   abstract are skipped without calling the model, since they could never pass the check.
4. **Work out the weight**: `type × reliability × similarity`
   - *type*: 1.0 for direct, 0.3 for indirect
   - *reliability*: half from having a publication venue, half from citation count (1,000 citations counts
     as fully reliable, on a log scale)
   - *similarity*: how much the paper's datasets, metrics and methods overlap with our proposal's. Names are
     cleaned first, so "Truthful-QA" and "truthful qa" count as the same thing.

### When a hypothesis is "preliminary"

A hypothesis is marked **preliminary** if the 90% range is wider than 0.4 (`CI_WIDTH_MAX`), or if the total
evidence weight is below 3 (`MIN_WEIGHT`). Preliminary results are labelled as such in the report, and the
report refuses to describe them with words like "proven" or "established".

### Ranking hypotheses

`rank` sorts hypotheses by the **bottom** of their range, not by the middle. A hypothesis at 0.70 with a
range of 0.65 to 0.75 beats one at 0.80 with a range of 0.30 to 0.95. The second might be better, but we
can't tell yet, and we'd rather bet on the one we're sure about.

### A real example

From the test run in `module_A_tooling/runs/RQ-49447bc6/`:

- Experiment E1 gave an average gain of +0.0208, with a 90% interval of −0.0015 to +0.0430. The interval
  crosses zero, so E1 counted as **neutral** and added nothing.
- The papers added a little support: α = 1.10, β = 1.00.
- Result: belief **0.52**, range **0.07 to 0.95**, total weight 0.10, so **preliminary**. In plain words,
  "we still basically don't know".

---

## Part 2: the reviewer (F.2)

### What it does

Once per round, after an experiment or another action, the reviewer reads a short summary of where things
stand and writes a structured review:

- 2–3 **strengths** and 2–3 **weaknesses**. Every weakness must point to an experiment ID (like `E1`) or a
  ledger entry, or start with "Assumption:". This keeps it from criticising things that aren't on record.
- **Questions** for the authors.
- **Scores** from 0 to 10 for novelty, soundness, evidence, clarity and overall.
- **Closed tasks**: earlier revision tasks that the new results have dealt with.
- Up to 3 **new revision tasks**, each with a type and a severity:

| Type | Meaning |
|---|---|
| `baseline` | add or strengthen a baseline |
| `ablation` | remove a component to see what it contributes |
| `analysis` | break down existing results (errors, categories) |
| `revise_hypothesis` | the claim itself has to change |
| `other` | anything else |

Severity is **critical** (blocks any conclusion), **major** (weakens it) or **minor** (polish).

These tasks drive the rest of the loop. The RL controller (Module D) counts the open tasks by type and
picks the next action from them.

### What the reviewer sees

`summarise` builds a compact text for the model: the hypothesis and its prediction, the proposal, each
experiment with its gain and interval **already calculated** (small models are bad at maths), the current
belief, the open tasks, and the last 15 ledger entries for this hypothesis.

### Rules enforced in code, not left to the model

- **Task IDs** (`T1`, `T2`, …) are assigned in code and never reused within a run, even after a task is
  closed. Reusing them used to crash the pipeline from round 3; the orchestrator now also checks for it.
- A task is **closed automatically** when a successful experiment was run for it, even if the model forgot
  to say so.
- The model can only close tasks that are actually open.
- Scores are clamped to the 0–10 range.

### If the model fails

The loop should never stop because the reviewer had a bad moment. If the LLM call fails or keeps returning
invalid output, `fallback_review` writes a simple rule-based review instead:

- it notes a failed run as a weakness;
- if the belief is still preliminary, it says so and adds a "stronger baseline" task (if there isn't one
  already);
- it scores everything with one number: `3 + 6 × (bottom of the belief range) + 2 × (share of runs that
  succeeded)`, capped at 10.

---

## Where F is used in the loop

| Step in the orchestrator | What F does there |
|---|---|
| `F_belief` (after Module D) | Labels the candidate papers for every proposed hypothesis, computes all beliefs, ranks them and picks the top one to test. |
| `E_experiment` | Turns the new result into evidence and updates the belief. |
| `F_read_paper` (RL action) | Labels one more unread paper and updates the belief. |
| `C_revise` (RL action) | After the hypothesis is reworded, re-labels every paper for the new wording and sets old experiment evidence to neutral, since those runs tested the old claim. |
| `F_review` | Writes the review. It is skipped (no LLM call) when the last action produced nothing new. |

## Settings (in `module_A_tooling/config.py`)

| Setting | Value | Meaning |
|---|---|---|
| `REF_SEEDS` | 3 | seeds needed for an experiment to count fully |
| `CI_WIDTH_MAX` | 0.4 | wider range than this → preliminary |
| `MIN_WEIGHT` | 3.0 | less total evidence than this → preliminary |
| `C_REF` | 1000 | citations that count as fully reliable |
| `BELIEF_K_CLOSEST` | 5 | extra nearby papers to read per hypothesis |
| roles `evidence_label`, `reviewer` | local strict model, or Groq's large model if `GROQ_API_KEY` is set | which model does the labelling and reviewing |

## Tests

```bash
pytest tests/test_e_f.py              # offline: belief maths, quote check, task IDs, fallback review
python -m tests.test_ef_standalone    # live demo on the DESIGN.md example (needs Ollama)
```

## Known weak spots

- **The reviewer can treat simulated runs as real evidence.** The report says results are simulated, but the
  reviewer's text may still say "E1 provides direct evidence". It is never told the numbers are fake.
- **Almost everything ends up preliminary.** A total weight of 3 is hard to reach: a direct paper with
  average reliability and similarity adds maybe 0.3–0.5. With 10–20 papers most runs finish preliminary.
  `CI_WIDTH_MAX` and `MIN_WEIGHT` need tuning on real runs.
- **Similarity depends on the proposal matching the hypothesis.** If Module D picks a dataset the hypothesis
  never mentioned, every paper's similarity drops and so does its weight.

## Additional Implementation Notes

### Experiment evidence: implementation details

The `paired_interval()` function has a few important constraints:

- It uses only the first metric in `result.metrics`; multiple metrics are not combined.
- It requires at least two paired method/baseline values to calculate a t-interval.
- Failed runs, missing metric data, mismatched array lengths, and insufficient paired values produce no interval and therefore no experiment evidence.
- The result kind (`baseline` or `ablation`) does not independently change how evidence is calculated.

### Literature evidence: weighting details

The reliability and similarity calculations have the following implementation details:

- **Reliability:** combines venue presence (1.0 when present, 0.6 otherwise) and citation count, with the citation component increasing logarithmically up to `C_REF`.
- **Similarity:** uses Jaccard overlap between the paper review's methods, datasets and metrics and the proposal's method, dataset, metric and baselines.
- If either the paper review or proposal is missing, similarity defaults to 0.5. If both exist but have no overlapping settings, similarity is 0.

The LLM-generated explanation (`reason`) is used in the labeling process but is not stored in the resulting `Evidence` object.

### Quote validation and LLM errors

Quote validation checks whether the supplied sentence occurs in the abstract after lowercasing, whitespace normalization and limited punctuation stripping. This verifies the quote's presence, not whether the LLM interpreted the paper correctly.

Papers without abstracts are skipped. Invalid quotes and ordinary labeling errors are logged and discarded, while `LLMConfigError` is re-raised.

### Reviewer: enforced rules vs. prompt instructions

Not every reviewer requirement is independently validated by code.

- Score values are clamped to the 0–10 range.
- Requested closed-task IDs are accepted only if they belong to currently open tasks.
- Successful experiments automatically close matching open tasks through their `task_id`.
- New task IDs are allocated in code, using previously issued IDs supplied through `used_task_ids`.

However, the requested number of strengths and weaknesses, and the requirement that weaknesses reference recorded evidence or explicit assumptions, are prompt instructions rather than independently enforced validation rules.

Callers should supply all previously issued task IDs, including closed tasks, through `used_task_ids` to maintain uniqueness across rounds.

### Additional function reference

| Function | Responsibility |
|---|---|
| `evidence_weight()` | Calculates the combined evidence weight. |
| `addressed_task_ids()` | Identifies open tasks addressed by successful experiments. |
| `reliability()` | Calculates paper reliability from venue and citation information. |
| `similarity()` | Measures overlap between paper settings and proposal settings. |

### Additional limitations

- The nearest-paper selection depends on available embeddings. If embedding lookup raises `RuntimeError`, that selection step is skipped.
- Quote verification establishes textual presence, not factual correctness or relevance.
- The reviewer does not independently validate all content requirements in its generated review.
- The Beta distribution uses weighted evidence as a heuristic; its credible interval should not be interpreted as a calibrated measure of real-world hypothesis certainty.