"""
Evidence ledger (DESIGN.md Section 3 and Module A). Every claim the report may make is a LedgerEntry with
a tag (fact / hypothesis / assumption / speculation), its source IDs (papers P*, experiments E*) and the
module that produced it. LabState.ledger is append-only; an entry re-added with the same ID replaces the
older one when read through `current()` (e.g. the latest belief of a hypothesis).

Builders turn module outputs into entries, so every node writes the ledger the same way.
"""
import re
from typing import Iterable, Optional

from module_A_tooling.schemas import (BeliefState, Evidence, ExperimentResult, Hypothesis, LedgerEntry,
                                      Proposal, ProposalRejection, Review)


# --------------------------------------------------------------------------- reading


def current(ledger: Iterable[LedgerEntry]) -> list[LedgerEntry]:
    """Latest version of every entry ID, in first-seen order."""
    latest: dict[str, LedgerEntry] = {}
    for e in ledger:
        latest[e.id] = e
    return list(latest.values())


def get(ledger: Iterable[LedgerEntry], *, hypothesis_id: Optional[str] = None, tag: Optional[str] = None,
        produced_by: Optional[str] = None, include_general: bool = False) -> list[LedgerEntry]:
    """Filtered current entries. include_general also keeps entries with no hypothesis_id (e.g. conflicts)."""
    out = []
    for e in current(ledger):
        if hypothesis_id is not None and e.hypothesis_id != hypothesis_id and not (
                include_general and e.hypothesis_id is None):
            continue
        if tag is not None and e.tag != tag:
            continue
        if produced_by is not None and not e.produced_by.startswith(produced_by):
            continue
        out.append(e)
    return out


# --------------------------------------------------------------------------- builders


def hypothesis_entries(h: Hypothesis) -> list[LedgerEntry]:
    out = [LedgerEntry(id=f"L-{h.id}", claim=h.statement, tag="hypothesis", source_ids=h.supporting_paper_ids,
                       produced_by="C.hypothesise", confidence=round(h.score, 3), hypothesis_id=h.id)]
    out += [LedgerEntry(id=f"L-{h.id}-A{i}", claim=a, tag="assumption", produced_by="C.hypothesise",
                        hypothesis_id=h.id) for i, a in enumerate(h.assumptions, start=1)]
    return out


def proposal_entries(p: Proposal) -> list[LedgerEntry]:
    out = [LedgerEntry(id=f"L-{p.id}", tag="fact", produced_by="D.CSP", hypothesis_id=p.hypothesis_id,
                       claim=(f"Proposal {p.id}: test '{p.method}' against {', '.join(p.baselines)} on {p.dataset}, "
                              f"metric {p.metric} ({'higher' if p.higher_is_better else 'lower'} is better); "
                              f"constraints satisfied: {', '.join(p.constraint_report.satisfied)}."))]
    if any("unknown" in c for c in p.constraint_report.satisfied):
        out.append(LedgerEntry(id=f"L-{p.id}-license", tag="assumption", produced_by="D.CSP",
                               hypothesis_id=p.hypothesis_id,
                               claim=f"The license of {p.dataset} was not verified; acceptable only because the "
                                     "experiments are simulated."))
    return out


def rejection_entry(r: ProposalRejection) -> LedgerEntry:
    return LedgerEntry(id=f"L-reject-{r.hypothesis_id}", tag="fact", produced_by="D.CSP",
                       hypothesis_id=r.hypothesis_id,
                       claim=f"{r.hypothesis_id} was rejected by the constraint solver: {'; '.join(r.reasons)}.")


def evidence_entry(e: Evidence, title: str = "") -> LedgerEntry:
    """A literature label: the quote is verified verbatim in the abstract; the direction is the LLM's reading."""
    what = f"{e.source_id}" + (f" ({title})" if title else "")
    claim = (f"{what} {_verb(e.direction)} {e.hypothesis_id} ({e.type} evidence)"
             + (f': "{e.quote}"' if e.quote else "."))
    return LedgerEntry(id=f"L-EV-{e.id}", claim=claim, tag="fact", source_ids=[e.source_id],
                       produced_by="F.belief.literature", hypothesis_id=e.hypothesis_id,
                       confidence=round(e.reliability * e.similarity, 3))


def experiment_entry(r: ExperimentResult, interval: Optional[tuple[float, float, float]]) -> LedgerEntry:
    mode = "simulated" if r.mode == "simulated" else "real"
    if r.status != "ok":
        claim = f"Run {r.id} [{r.kind}] failed ({r.error}); it is not evidence about the hypothesis."
    elif interval is None:
        claim = f"Run {r.id} [{r.kind}] finished without a paired comparison ({len(r.seeds)} seeds, {mode})."
    else:
        mean, lo, hi = interval
        metric = next(iter(r.metrics), "metric")
        claim = (f"Run {r.id} [{r.kind}] ({mode}, {len(r.seeds)} seeds): mean paired gain in {metric} "
                 f"{mean:+.4f}, 90% CI [{lo:+.4f}, {hi:+.4f}]"
                 + (" (sign flipped: lower is better)" if not r.higher_is_better else "") + ".")
    return LedgerEntry(id=f"L-{r.id}", claim=claim, tag="fact", source_ids=[r.id], produced_by="E.experiment",
                       hypothesis_id=r.hypothesis_id)


def simulation_assumption(hypothesis_id: str) -> LedgerEntry:
    return LedgerEntry(id=f"L-{hypothesis_id}-simulated", tag="assumption", produced_by="E.experiment",
                       hypothesis_id=hypothesis_id,
                       claim="Experiment results come from a simulator (true effect and noise are scenario "
                             "parameters), not from real runs; they illustrate the loop, not the world.")


def belief_entry(b: BeliefState) -> LedgerEntry:
    """Re-added with the same ID after every update, so current() gives the latest belief."""
    return LedgerEntry(id=f"L-belief-{b.hypothesis_id}", tag="fact", produced_by="F.belief",
                       hypothesis_id=b.hypothesis_id, confidence=round(b.mean, 3),
                       claim=(f"Belief that {b.hypothesis_id} holds: mean {b.mean:.2f}, 90% CI "
                              f"[{b.ci_low:.2f}, {b.ci_high:.2f}], evidence weight {b.total_weight:.2f}"
                              + (" (PRELIMINARY)." if b.preliminary else ".")))


def review_entries(rv: Review) -> list[LedgerEntry]:
    """Reviewer weaknesses are opinions: 'Assumption: ...' -> assumption, anything else -> speculation."""
    out = []
    for i, w in enumerate(rv.weaknesses, start=1):
        is_assumption = w.strip().lower().startswith("assumption")
        out.append(LedgerEntry(id=f"L-{rv.id}-W{i}", claim=w, tag="assumption" if is_assumption else "speculation",
                               produced_by="F.reviewer", hypothesis_id=rv.hypothesis_id,
                               source_ids=sorted(set(_ids_in(w)))))
    return out


def note(id: str, claim: str, *, tag: str = "fact", produced_by: str, hypothesis_id: Optional[str] = None,
         source_ids: Iterable[str] = ()) -> LedgerEntry:
    return LedgerEntry(id=id, claim=claim, tag=tag, produced_by=produced_by, hypothesis_id=hypothesis_id,
                       source_ids=list(source_ids))


def _verb(direction: str) -> str:
    return {"support": "supports", "contradict": "contradicts"}.get(direction, "is neutral towards")


def _ids_in(text: str) -> list[str]:
    return re.findall(r"\b(?:P|E)\d+\b|\bL-[\w.:-]+", text)
