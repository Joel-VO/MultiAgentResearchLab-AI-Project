"""
Module C: gap mining and hypothesis generation (DESIGN.md Module C).

    mine_gaps(kb, reviews, conflicts, request)               rule-based, no LLM   -> list[Gap]
    hypothesise(kb, reviews, conflicts, request, gaps, ...)  multi-agent, LLM     -> list[Hypothesis]
    revise_hypothesis(h, task_text, weaknesses, kb, request)  one LLM call        -> Hypothesis (status "revised")

hypothesise() develops only the C_MAX_GAPS most promising gaps (one per source first, ordered by
how close their papers are to the topic). Per gap, researcher agents propose and revise, critic
agents challenge them for C_K_ITERATIONS rounds, then a lead synthesises the final candidates.
LLM calls per run ~ C_MAX_GAPS * (C_N_AGENTS * C_K_ITERATIONS + 1); all settings are in config.
"""
import math
from collections import defaultdict
from typing import Callable, Optional

import numpy as np

from pydantic import BaseModel

from module_A_tooling.config import (C_K_ITERATIONS, C_MAX_ABSTRACT_CHARS, C_MAX_EVIDENCE_PAPERS,
                                     C_MAX_GAPS, C_MAX_GAPS_MINED, C_N_AGENTS, C_PROMPT_VERSION,
                                     C_SCORE_WEIGHTS, C_VOCAB_SIZE, C_Z_HYPOTHESES)
from module_A_tooling.llm_client import LLMClient, LLMConfigError, LLMError, llm_structured
from module_A_tooling.schemas import Gap, Hypothesis, ResearchRequest
from module_B_literature_kg.interface import Conflict, KnowledgeBase, PaperReview, open_kb
from module_C_hypothesis.classes import CandidateDraft, ResearchAgent, synthesise

GAP_SOURCES = ("conflict", "future_work", "missing_combination", "sparse_region")   # priority order
CONCEPT_EDGES = {"has_concept": "concept", "has_method": "method", "has_dataset": "dataset",
                 "has_metric": "metric"}


# --------------------------------------------------------------------------- helpers


def _as_kb(kb, embed_fn: Optional[Callable] = None) -> KnowledgeBase:
    """Accepts a KBHandle (what LabState holds) or an already opened KnowledgeBase."""
    return kb if isinstance(kb, KnowledgeBase) else open_kb(kb, embed_fn=embed_fn)


def _all_reviews(kb: KnowledgeBase, reviews: list[PaperReview]) -> dict[str, PaperReview]:
    """KB reviews, overridden by the reviews passed in (only for papers that are in the KB)."""
    valid = set(kb.ids)
    out = {pid: r for pid in kb.ids if (r := kb.get_review(pid)) is not None}
    out.update({r.paper_id: r for r in reviews if r.paper_id in valid})
    return out


def _topic_relevance(kb: KnowledgeBase) -> dict[str, float]:
    """Cosine of each paper to the topic vector (rows are L2-normalised)."""
    t = np.asarray(kb.topic_vector, dtype=float)
    t = t / (np.linalg.norm(t) or 1.0)
    sims = np.asarray(kb.embeddings, dtype=float) @ t
    return {pid: float(s) for pid, s in zip(kb.ids, sims)}


def _key(text: str) -> str:
    return " ".join(str(text).casefold().split())


# --------------------------------------------------------------------------- gap mining


def mine_gaps(kb, reviews: list[PaperReview], conflicts: list[Conflict], request: ResearchRequest,
              *, max_gaps: int = C_MAX_GAPS_MINED) -> list[Gap]:
    """Rule-based gaps from the KB. Conflicts come first; every other source gets an equal share of
    max_gaps, filled with the gaps whose papers are closest to the topic."""
    kb = _as_kb(kb)
    valid_ids = set(kb.ids)
    relevance = _topic_relevance(kb)
    all_reviews = _all_reviews(kb, reviews)
    by_source: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()

    def add(source: str, description: str, paper_ids) -> None:
        ids = sorted({p for p in paper_ids if p in valid_ids})
        description = description.strip()
        if not ids or not description or (source, _key(description)) in seen:
            return
        seen.add((source, _key(description)))
        by_source[source].append((description, ids))

    # 1. conflicts found by Module B
    for c in conflicts:
        label = "Conflicting findings" if c.type == "finding" else "Reviewer disagreement"
        add("conflict", f"{label}: {c.summary}. Evidence: {c.evidence_text}", c.paper_ids)

    # 2. future work stated by the papers (identical items from several papers become one gap)
    future: dict[str, tuple[str, set[str]]] = {}
    for r in all_reviews.values():
        for item in r.future_work:
            if item.strip():
                text, ids = future.setdefault(_key(item), (item.strip(), set()))
                ids.add(r.paper_id)
    for text, ids in future.values():
        add("future_work", f"Unaddressed future work: {text}", ids)

    # 3. sparse regions: concept-layer nodes that only one paper connects to
    coverage: dict[str, set[str]] = defaultdict(set)
    for pid in kb.ids:
        if pid in kb.graph:
            for _, target, attrs in kb.graph.out_edges(pid, data=True):
                if attrs.get("kind") in CONCEPT_EDGES:
                    coverage[target].add(pid)
    for node, ids in sorted(coverage.items()):
        if len(ids) == 1:
            attrs = kb.graph.nodes[node]
            add("sparse_region",
                f"The {attrs.get('type', 'concept')} '{attrs.get('name', node)}' is connected to only one "
                f"paper in the knowledge base; its role in '{request.topic}' is barely explored.", ids)

    # 4. missing combinations: a method and a dataset/metric that each appear in >= 2 papers, never together
    papers_of: dict[str, dict[str, set[str]]] = {t: defaultdict(set) for t in ("method", "dataset", "metric")}
    seen_pairs: set[tuple[str, str]] = set()
    for r in all_reviews.values():
        names = {t: {_key(v) for v in getattr(r, f"{t}s") if v.strip()} for t in papers_of}
        for t, values in names.items():
            for v in values:
                papers_of[t][v].add(r.paper_id)
        seen_pairs |= {(m, x) for m in names["method"] for x in names["dataset"] | names["metric"]}
    for target in ("dataset", "metric"):
        for method, m_ids in papers_of["method"].items():
            for name, t_ids in papers_of[target].items():
                if len(m_ids) >= 2 and len(t_ids) >= 2 and (method, name) not in seen_pairs:
                    add("missing_combination",
                        f"The method '{method}' and the {target} '{name}' each appear in several papers but "
                        f"never together; evaluating the combination may answer a question about "
                        f"'{request.topic}' (a corpus-level observation, not proof of global novelty).",
                        m_ids | t_ids)

    # cap: conflicts first, then an equal share per other source, most topic-relevant first
    def score(item):
        return -float(np.mean([relevance.get(p, 0.0) for p in item[1]]))

    share = max(1, max_gaps // len(GAP_SOURCES))
    picked: list[tuple[str, str, list[str]]] = []
    for source in GAP_SOURCES:
        items = sorted(by_source[source], key=score)
        limit = max_gaps if source == "conflict" else share
        picked += [(source, d, ids) for d, ids in items[:limit]]
    picked = picked[:max_gaps]
    return [Gap(id=f"G{i}", source=s, description=d, paper_ids=ids)
            for i, (s, d, ids) in enumerate(picked, start=1)]


def select_gaps(gaps: list[Gap], n: int, kb: KnowledgeBase) -> list[Gap]:
    """The n gaps worth an (expensive) agent discussion: round-robin over sources in priority order,
    most topic-relevant first within a source, so the selection is diverse."""
    relevance = _topic_relevance(kb)
    queues = {s: sorted((g for g in gaps if g.source == s),
                        key=lambda g: -float(np.mean([relevance.get(p, 0.0) for p in g.paper_ids] or [0.0])))
              for s in GAP_SOURCES}
    out: list[Gap] = []
    while len(out) < n and any(queues.values()):
        for s in GAP_SOURCES:
            if queues[s] and len(out) < n:
                out.append(queues[s].pop(0))
    return out


# --------------------------------------------------------------------------- prompt context


def kb_vocabulary(kb: KnowledgeBase, size: int = C_VOCAB_SIZE) -> dict[str, list[str]]:
    """The most used method / dataset / metric names of the KB. Hypotheses that use these exact names
    can be turned into proposals by D.CSP, whose domains are these nodes."""
    counts: dict[str, dict[str, int]] = {"method": {}, "dataset": {}, "metric": {}}
    for node, attrs in kb.graph.nodes(data=True):
        t = attrs.get("type")
        if t in counts:
            counts[t][attrs.get("name") or str(node).split(":", 1)[-1]] = kb.graph.in_degree(node)
    return {t: [n for n, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:size]] for t, c in counts.items()}


def evidence_ids(gap: Gap, kb: KnowledgeBase, limit: int = C_MAX_EVIDENCE_PAPERS) -> list[str]:
    """The gap's papers, topped up with the nearest neighbours of its first paper for context."""
    valid = set(kb.ids)
    ids = [p for p in gap.paper_ids if p in valid][:limit]
    if ids and len(ids) < limit:
        for sp in kb.closest_to_paper(ids[0], k=limit):
            if len(ids) >= limit:
                break
            if sp.paper_id not in ids:
                ids.append(sp.paper_id)
    return ids


def gap_context(request: ResearchRequest, gap: Gap, kb: KnowledgeBase, reviews: dict[str, PaperReview],
                conflicts: list[Conflict], paper_ids: list[str], vocab: dict[str, list[str]]) -> str:
    """Everything an agent needs about one gap, as compact text."""
    lines = [f"RESEARCH TOPIC: {request.topic}", f"GAP {gap.id} ({gap.source}): {gap.description}", "",
             "EVIDENCE PAPERS (cite only these IDs):"]
    for pid in paper_ids:
        m, r = kb.get_paper(pid), reviews.get(pid)
        lines.append(f"[{pid}] {m.title} ({m.year or 'n.d.'}{', ' + m.venue if m.venue else ''})")
        if r:
            lines.append(f"  idea: {r.idea} | method: {r.method}")
            lines.append(f"  datasets: {', '.join(r.datasets) or '-'} | metrics: {', '.join(r.metrics) or '-'}")
            if r.future_work:
                lines.append(f"  future work: {'; '.join(r.future_work[:3])}")
        if m.abstract:
            lines.append(f"  abstract: {m.abstract[:C_MAX_ABSTRACT_CHARS]}")
    related = [c for c in conflicts if set(c.paper_ids) & set(paper_ids)]
    if related:
        lines += ["", "KNOWN CONFLICTS:"] + [f"- {', '.join(c.paper_ids)}: {c.summary}" for c in related]
    lines += ["", "KB VOCABULARY (use these exact names for the method, the baseline, the dataset and the metric):",
              f"methods: {', '.join(vocab['method']) or '-'}",
              f"datasets: {', '.join(vocab['dataset']) or '-'}",
              f"metrics: {', '.join(vocab['metric']) or '-'}", "",
              "HYPOTHESIS FORMAT: statement like '<method> improves <metric> over <baseline> on <dataset>'; "
              "testable_prediction is an observable result that could prove the statement wrong; "
              "evidence_support, feasibility and llm_judge are numbers from 0 to 1."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- hypothesis generation


def normalize_candidate(c: CandidateDraft, valid_ids: set[str], gap_id: str) -> Optional[dict]:
    """Cleans one LLM candidate: drops it without a statement or prediction, keeps only KB paper IDs,
    clamps the scores to [0, 1]."""
    statement, prediction = c.statement.strip(), c.testable_prediction.strip()
    if not statement or not prediction:
        return None
    clamp = lambda x: max(0.0, min(1.0, float(x))) if math.isfinite(float(x)) else 0.0  # noqa: E731
    return {"gap_id": gap_id, "statement": statement, "testable_prediction": prediction,
            "rationale": c.rationale.strip(),
            "supporting_paper_ids": list(dict.fromkeys(p.strip() for p in c.supporting_paper_ids
                                                       if p.strip() in valid_ids)),
            "assumptions": [a.strip() for a in c.assumptions if a.strip()],
            "evidence_support": clamp(c.evidence_support), "feasibility": clamp(c.feasibility),
            "llm_judge": clamp(c.llm_judge)}


def discuss_gap(gap: Gap, context: str, valid_ids: set[str], *, n_agents: int, k_iterations: int,
                z_hypotheses: int, client: Optional[LLMClient], failures: list[str]) -> list[dict]:
    """Researchers propose/revise, critics challenge, for k rounds; then the lead synthesises.
    Falls back to the researchers' last candidates if the lead fails."""
    n_critics = max(1, n_agents // 2)
    agents = ([ResearchAgent(f"researcher_{i + 1}", "researcher") for i in range(n_agents - n_critics)]
              + [ResearchAgent(f"critic_{i + 1}", "critic") for i in range(n_critics)])
    discussion: list[dict] = []
    latest: dict[str, list[dict]] = {}                 # researcher -> its latest valid candidates

    for round_no in range(1, k_iterations + 1):
        for role in ("researcher", "critic"):
            for agent in (a for a in agents if a.role == role):
                try:
                    msg = agent.respond(context=context, discussion=discussion, round_no=round_no, client=client)
                except LLMConfigError:
                    raise
                except LLMError as e:
                    failures.append(f"{gap.id} round {round_no} {agent.name}: {e}")
                    continue
                discussion.append(msg)
                if role == "researcher":
                    cands = [normalize_candidate(CandidateDraft(**h), valid_ids, gap.id) for h in msg["hypotheses"]]
                    latest[agent.name] = [c for c in cands if c]

    try:
        out = synthesise(context, discussion, z_hypotheses, client=client)
        final = [c for h in out.hypotheses[:z_hypotheses] if (c := normalize_candidate(h, valid_ids, gap.id))]
        if final:
            return final
        failures.append(f"{gap.id} lead: no usable hypothesis")
    except LLMConfigError:
        raise
    except LLMError as e:
        failures.append(f"{gap.id} lead: {e}")
    return [c for cands in latest.values() for c in cands]


def hypothesise(kb, reviews: list[PaperReview], conflicts: list[Conflict], request: ResearchRequest,
                gaps: list[Gap], *, embed_fn: Optional[Callable] = None,
                n_agents: int = C_N_AGENTS, k_iterations: int = C_K_ITERATIONS,
                z_hypotheses: int = C_Z_HYPOTHESES, max_gaps: int = C_MAX_GAPS,
                weights: Optional[dict[str, float]] = None,
                client: Optional[LLMClient] = None) -> list[Hypothesis]:
    """Scored hypotheses H1..Hz, best first.

    score = w_n*novelty + w_e*evidence_support + w_f*feasibility + w_j*llm_judge (weights normalised),
    novelty = 1 - max cosine to any KB paper (needs embed_fn; 0.5 without it).
    """
    if n_agents < 2 or k_iterations < 1 or z_hypotheses < 1 or max_gaps < 1:
        raise ValueError("need n_agents >= 2 (a researcher and a critic), k_iterations, z_hypotheses, max_gaps >= 1")
    weights = dict(weights or C_SCORE_WEIGHTS)
    if set(weights) != set(C_SCORE_WEIGHTS) or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError(f"weights need exactly {sorted(C_SCORE_WEIGHTS)}, non-negative, with a positive sum")
    total = sum(weights.values())
    weights = {k: v / total for k, v in weights.items()}

    kb = _as_kb(kb, embed_fn)
    valid_ids = set(kb.ids)
    review_by_id = _all_reviews(kb, reviews)
    vocab = kb_vocabulary(kb)
    failures: list[str] = []

    candidates: list[dict] = []
    selected = select_gaps(gaps, max_gaps, kb)
    for n, gap in enumerate(selected, start=1):
        print(f"[Module C] gap {n}/{len(selected)} {gap.id} ({gap.source})")
        context = gap_context(request, gap, kb, review_by_id, conflicts, evidence_ids(gap, kb), vocab)
        candidates += discuss_gap(gap, context, valid_ids, n_agents=n_agents, k_iterations=k_iterations,
                                  z_hypotheses=z_hypotheses, client=client, failures=failures)
    for f in failures:
        print(f"[Module C] failed: {f}")

    # duplicates: same text, or (with embeddings) nearly the same meaning; keep the better supported one
    candidates.sort(key=lambda c: -c["evidence_support"])
    unique, vectors = [], []
    for c in candidates:
        if any(_key(c["statement"]) == _key(u["statement"]) for u in unique):
            continue
        if embed_fn is not None:
            v = np.asarray(embed_fn(c["statement"]), dtype=float)
            v = v / (np.linalg.norm(v) or 1.0)
            if any(float(v @ w) > 0.95 for w in vectors):
                continue
            vectors.append(v)
        unique.append(c)

    def novelty(statement: str) -> float:
        if embed_fn is None:
            return 0.5
        near = kb.closest_to_text(statement, 1)
        return max(0.0, min(1.0, 1.0 - near[0].score)) if near else 1.0

    ranked = []
    for c in unique:
        parts = {"novelty": novelty(c["statement"]), "evidence_support": c["evidence_support"],
                 "feasibility": c["feasibility"], "llm_judge": c["llm_judge"]}
        ranked.append((sum(weights[k] * parts[k] for k in weights), c, parts))
    ranked.sort(key=lambda x: -x[0])

    return [Hypothesis(id=f"H{i}", gap_ids=[c["gap_id"]], statement=c["statement"],
                       testable_prediction=c["testable_prediction"], rationale=c["rationale"],
                       supporting_paper_ids=c["supporting_paper_ids"], assumptions=c["assumptions"],
                       score_parts=parts, score=round(float(score), 4), status="candidate")
            for i, (score, c, parts) in enumerate(ranked[:z_hypotheses], start=1)]


# --------------------------------------------------------------------------- revision (RL action revise_hypothesis)


REVISE_SYSTEM = (
    "You revise a research hypothesis after peer review. Keep what the evidence supports, change what the "
    "reviewer showed to be wrong, and keep the claim specific and falsifiable. Use only the evidence papers "
    "given and the KB vocabulary for method, baseline, dataset and metric names. Never invent paper IDs. "
    "Reply with one JSON object and nothing else."
)


class RevisedDraft(BaseModel):
    statement: str
    testable_prediction: str
    rationale: str
    supporting_paper_ids: list[str]
    assumptions: list[str]


def revise_hypothesis(hypothesis: Hypothesis, task_text: str, weaknesses: list[str], kb,
                      request: ResearchRequest, *, embed_fn: Optional[Callable] = None,
                      client: Optional[LLMClient] = None) -> Hypothesis:
    """Rewrites one hypothesis for a revise_hypothesis task. Same ID, status "revised", novelty recomputed.
    Raises LLMError if the model keeps failing (the task then stays open)."""
    kb = _as_kb(kb, embed_fn)
    valid = set(kb.ids)
    vocab = kb_vocabulary(kb)
    papers = [p for p in hypothesis.supporting_paper_ids if p in valid][:C_MAX_EVIDENCE_PAPERS]
    lines = [f"RESEARCH TOPIC: {request.topic}", f"CURRENT HYPOTHESIS: {hypothesis.statement}",
             f"CURRENT PREDICTION: {hypothesis.testable_prediction}", f"RATIONALE: {hypothesis.rationale}",
             f"REVIEWER TASK: {task_text}", "REVIEWER WEAKNESSES:"] + [f"- {w}" for w in weaknesses] + [
             "", "EVIDENCE PAPERS:"]
    for pid in papers:
        m = kb.get_paper(pid)
        lines.append(f"[{pid}] {m.title}: {m.abstract[:C_MAX_ABSTRACT_CHARS]}")
    lines += ["", f"KB VOCABULARY: methods: {', '.join(vocab['method']) or '-'}; datasets: "
              f"{', '.join(vocab['dataset']) or '-'}; metrics: {', '.join(vocab['metric']) or '-'}",
              "Return the revised hypothesis."]
    draft = llm_structured(REVISE_SYSTEM, "\n".join(lines), RevisedDraft, role="hypothesis_revise",
                           client=client, version=C_PROMPT_VERSION)
    if not draft.statement.strip() or not draft.testable_prediction.strip():
        raise LLMError("revision returned an empty statement or prediction")
    parts = dict(hypothesis.score_parts)
    if embed_fn is not None:
        near = kb.closest_to_text(draft.statement, 1)
        parts["novelty"] = max(0.0, min(1.0, 1.0 - near[0].score)) if near else 1.0
    weights = {k: v / sum(C_SCORE_WEIGHTS.values()) for k, v in C_SCORE_WEIGHTS.items()}
    score = sum(weights[k] * parts.get(k, 0.5) for k in weights)
    return hypothesis.model_copy(update={
        "statement": draft.statement.strip(), "testable_prediction": draft.testable_prediction.strip(),
        "rationale": draft.rationale.strip(),
        "supporting_paper_ids": [p for p in dict.fromkeys(draft.supporting_paper_ids) if p in valid]
        or hypothesis.supporting_paper_ids,
        "assumptions": [a.strip() for a in draft.assumptions if a.strip()],
        "score_parts": parts, "score": round(float(score), 4), "status": "revised"})
