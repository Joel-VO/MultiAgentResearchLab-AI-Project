"""
Module A: final report (DESIGN.md Module A, "Report generation").

    generate_report(state) -> path of report.pdf (or report.tex if no TeX compiler is usable)

The report is assembled from the evidence ledger, not written freely:
- every claim keeps its tag (fact / hypothesis / assumption / speculation) and its source IDs;
- every citation passes check_citations: IDs not in the KB (P*) or the run's experiments (E*) are removed
  from the text and listed in the "Citation check" section;
- a hypothesis whose belief is preliminary cannot be described as established: blocked words
  (config.BLOCKED_WORDS_PRELIMINARY) in its claims are softened and the change is logged;
- all model-written text is LaTeX-escaped and folded to ASCII (pdflatex-safe).
The LaTeX source is rendered with Jinja2 (templates/report.tex.j2) and compiled with latexmk.
"""
import re
import shutil
import subprocess
import unicodedata
from datetime import date
from pathlib import Path
from typing import Iterable, Optional

import jinja2

from module_A_tooling import ledger as L
from module_A_tooling.config import (BLOCKED_WORDS_PRELIMINARY, EXPERIMENT_MODE, LLM_ROLES,
                                     REPORT_COMPILE_TIMEOUT_SECONDS, run_dir)
from module_A_tooling.schemas import CitationCheck

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
CITATION = re.compile(r"\b([PE]\d+)\b")
SOFTER = {"established": "suggested", "proven": "suggested", "proves": "suggests", "confirmed": "indicated",
          "confirms": "indicates", "definitively": "tentatively", "conclusively": "tentatively",
          "demonstrates conclusively": "suggests"}
TAG_ORDER = ["fact", "hypothesis", "assumption", "speculation"]
TAG_TITLE = {"fact": "Facts", "hypothesis": "Hypotheses", "assumption": "Assumptions", "speculation": "Speculation"}


# --------------------------------------------------------------------------- text safety


_ASCII = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "--",
          "…": "...", "−": "-", "×": "x", "≤": "<=", "≥": ">=", "→": "->",
          "±": "+/-", "α": "alpha", "β": "beta", " ": " "}
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
        "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}"}


def ascii_fold(text: str) -> str:
    text = "".join(_ASCII.get(c, c) for c in str(text))
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def tex(text) -> str:
    """Escape any text for LaTeX (after folding to ASCII)."""
    return "".join(_TEX.get(c, c) for c in ascii_fold("" if text is None else text))


# --------------------------------------------------------------------------- rules


def check_citations(text: str, valid_ids: Iterable[str]) -> CitationCheck:
    """DESIGN 10 (Module A): which cited paper/experiment IDs exist in this run."""
    valid = set(valid_ids)
    cited = list(dict.fromkeys(CITATION.findall(text)))
    return CitationCheck(valid=[c for c in cited if c in valid], invalid=[c for c in cited if c not in valid])


def soften(text: str) -> tuple[str, list[str]]:
    """Replace words that would present a preliminary result as settled. Returns (text, words replaced)."""
    hits = []

    def sub(m):
        word = m.group(0)
        hits.append(word)
        new = SOFTER.get(word.lower(), "suggested")
        return new.capitalize() if word[0].isupper() else new

    pattern = r"\b(" + "|".join(re.escape(w) for w in sorted(BLOCKED_WORDS_PRELIMINARY, key=len, reverse=True)) + r")\b"
    return re.sub(pattern, sub, text, flags=re.I), hits


class Checker:
    """Applies the citation and preliminary rules to every piece of text that goes into the report."""

    def __init__(self, valid_ids: Iterable[str]):
        self.valid = set(valid_ids)
        self.removed: list[tuple[str, str]] = []        # (id, where)
        self.softened: list[tuple[str, str]] = []       # (word, where)

    def text(self, raw: str, where: str, preliminary: bool = False) -> str:
        out = str(raw or "")
        for bad in check_citations(out, self.valid).invalid:
            self.removed.append((bad, where))
            out = re.sub(rf"\b{bad}\b", "[citation removed]", out)
        if preliminary:
            out, hits = soften(out)
            self.softened += [(h, where) for h in hits]
        return out

    def ids(self, ids: Iterable[str], where: str) -> list[str]:
        keep = []
        for i in ids:
            if CITATION.fullmatch(i) and i not in self.valid:
                self.removed.append((i, where))
            else:
                keep.append(i)
        return keep


# --------------------------------------------------------------------------- context


def build_context(state: dict) -> dict:
    """Everything the template needs, already checked; text is NOT yet escaped (the template uses |tex)."""
    from module_B_literature_kg.interface import open_kb   # B's published interface

    request = state["request"]
    kb = open_kb(state["kb"]) if state.get("kb") else None
    experiments = state.get("experiments", {})
    valid = set(kb.ids if kb else []) | set(experiments)
    chk = Checker(valid)
    beliefs, hyps = state.get("beliefs", {}), state.get("hypotheses", {})
    ledger = state.get("ledger", [])
    selected = state.get("selected_hypothesis_id")

    def prelim(hid: Optional[str]) -> bool:
        b = beliefs.get(hid) if hid else None
        return b is None or b.preliminary

    def claims(entries, hid=None):
        """Grouped by tag; the same claim made twice (e.g. a weakness repeated by later reviews) is listed once,
        with the union of its sources."""
        out: dict[str, dict[str, dict]] = {t: {} for t in TAG_ORDER}
        for e in entries:
            text = chk.text(e.claim, e.id, prelim(hid or e.hypothesis_id))
            item = out[e.tag].setdefault(" ".join(text.casefold().split()),
                                         {"id": e.id, "claim": text, "sources": [], "by": e.produced_by})
            item["sources"] += [s for s in chk.ids(e.source_ids, e.id) if s not in item["sources"]]
        return [(t, TAG_TITLE[t], list(out[t].values())) for t in TAG_ORDER if out[t]]

    order = sorted(hyps.values(), key=lambda h: (h.id != selected, -(beliefs[h.id].ci_low if h.id in beliefs else -1), h.id))
    hyp_rows, hyp_sections = [], []
    for h in order:
        b = beliefs.get(h.id)
        rejection = next((r for r in state.get("rejections", []) if r.hypothesis_id == h.id), None)
        proposal = next((p for p in state.get("proposals", {}).values() if p.hypothesis_id == h.id), None)
        hyp_rows.append({"id": h.id, "statement": chk.text(h.statement, h.id, prelim(h.id)), "score": h.score,
                         "status": h.status, "csp": "accepted" if proposal else ("rejected" if rejection else "-"),
                         "belief": b, "selected": h.id == selected})
        entries = [e for e in L.get(ledger, hypothesis_id=h.id) if not e.id.startswith("L-RL-")]
        hyp_sections.append({
            "h": h, "belief": b, "selected": h.id == selected, "preliminary": prelim(h.id),
            "statement": chk.text(h.statement, h.id, prelim(h.id)),
            "prediction": chk.text(h.testable_prediction, h.id, prelim(h.id)),
            "rationale": chk.text(h.rationale, h.id, prelim(h.id)),
            "proposal": proposal, "rejection": rejection, "claims": claims(entries, h.id)})

    exp_rows = []
    pi = _paired_interval()
    for r in experiments.values():
        iv = pi(r) if r.status == "ok" else None
        exp_rows.append({"r": r, "interval": iv})

    open_ids = {t.id for t in state.get("revision_tasks", {}).values()} - set(state.get("closed_task_ids", []))
    reviews = [{"rv": rv, "strengths": [chk.text(s, rv.id, prelim(rv.hypothesis_id)) for s in rv.strengths],
                "weaknesses": [chk.text(w, rv.id, prelim(rv.hypothesis_id)) for w in rv.weaknesses]}
               for rv in state.get("reviews", [])]
    open_tasks = [t for t in state.get("revision_tasks", {}).values() if t.id in open_ids]

    cited = sorted({i for e in L.current(ledger) for i in e.source_ids if i.startswith("P") and i in valid}
                   | {p for h in hyps.values() for p in h.supporting_paper_ids if p in valid}, key=_num)
    references = [kb.get_paper(p) for p in cited] if kb else []
    general = [e for e in L.current(ledger) if e.hypothesis_id is None]
    kb_summary = _kb_summary(kb) if kb else None

    top = beliefs.get(selected) if selected else None
    rl = list(state.get("rl_log", {}).values()) if isinstance(state.get("rl_log"), dict) else list(state.get("rl_log", []))
    budget_total = request.resources.run_budget
    return {
        "request": request, "today": date.today().isoformat(), "stop_reason": state.get("stop_reason") or "n/a",
        "rounds": state.get("round", 0), "budget_used": budget_total - state.get("budget_left", budget_total),
        "budget_total": budget_total, "mode": EXPERIMENT_MODE, "roles": sorted(LLM_ROLES.items()),
        "selected": hyps.get(selected) if selected else None, "top_belief": top,
        "hyp_rows": hyp_rows, "hyp_sections": hyp_sections, "rejections": state.get("rejections", []),
        "experiments": exp_rows, "reviews": reviews, "open_tasks": open_tasks, "rl": rl,
        "general_claims": claims(general), "kb": kb_summary, "references": references,
        "usage": _usage(), "removed": chk.removed, "softened": chk.softened,
        "gaps": list(state.get("gaps", {}).values()),
    }


def _paired_interval():
    from module_F_reviewer_belief.belief import paired_interval     # F's published function
    return paired_interval


def _usage() -> list[dict]:
    from module_A_tooling.llm_client import usage_summary
    return usage_summary()


def _num(pid: str) -> int:
    return int(pid[1:]) if pid[1:].isdigit() else 0


def _kb_summary(kb) -> dict:
    top = {}
    for t in ("dataset", "method", "metric", "concept"):
        nodes = [(kb.graph.in_degree(n), d.get("name") or n) for n, d in kb.graph.nodes(data=True) if d.get("type") == t]
        top[t] = [name for _, name in sorted(nodes, key=lambda x: (-x[0], x[1]))[:10]]
    seeds = [kb.get_paper(p) for p in kb.ids if kb.get_paper(p).is_seed]
    edges = {"cites": 0, "similar": 0}
    for _, _, d in kb.graph.edges(data=True):
        if d.get("kind") in edges:
            edges[d["kind"]] += 1
    return {"n_papers": len(kb.ids), "seeds": seeds, "top": top, "n_cites": edges["cites"],
            "n_similar": edges["similar"] // 2}


# --------------------------------------------------------------------------- render + compile


def render_tex(state: dict) -> str:
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)), autoescape=False, undefined=jinja2.StrictUndefined,
        block_start_string=r"\BLOCK{", block_end_string="}", variable_start_string=r"\VAR{",
        variable_end_string="}", comment_start_string=r"\#{", comment_end_string="}",
        line_statement_prefix="%%", line_comment_prefix="%#", trim_blocks=True, lstrip_blocks=True)
    env.filters["tex"] = tex
    env.filters["num"] = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"
    env.filters["signed"] = lambda x, d=4: "-" if x is None else f"{x:+.{d}f}"
    return env.get_template("report.tex.j2").render(**build_context(state))


def compile_pdf(tex_path: Path, timeout: float = REPORT_COMPILE_TIMEOUT_SECONDS) -> Optional[Path]:
    """latexmk -pdf; returns the PDF path, or None (log kept next to the .tex) if TeX is missing or fails."""
    if shutil.which("latexmk") is None:
        print("[Module A] latexmk not found: keeping report.tex only")
        return None
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={tex_path.parent}",
           tex_path.name]
    try:
        proc = subprocess.run(cmd, cwd=tex_path.parent, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[Module A] latexmk timed out after {timeout}s: keeping report.tex")
        return None
    pdf = tex_path.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        print(f"[Module A] LaTeX compile failed (see {tex_path.with_suffix('.log').name}): keeping report.tex")
        return None
    subprocess.run(["latexmk", "-c", f"-outdir={tex_path.parent}", tex_path.name], cwd=tex_path.parent,
                   capture_output=True, timeout=60)
    return pdf


def generate_report(state: dict, out_dir: Optional[Path] = None, compile: bool = True) -> Path:
    """DESIGN 10 (Module A). Writes report.tex (and report.pdf) to runs/<request id>/report/."""
    out = Path(out_dir or run_dir(state["request"].id) / "report")
    out.mkdir(parents=True, exist_ok=True)
    tex_path = out / "report.tex"
    tex_path.write_text(render_tex(state), encoding="utf-8")
    pdf = compile_pdf(tex_path) if compile else None
    return pdf or tex_path
