"""
Streamlit front end for the research lab: a research direction and seed papers in, a PDF/LaTeX report out.

    streamlit run app.py

Everything else (search, hypotheses, experiments, reviews, controller) runs through the same LangGraph
graph as the command line (module_A_tooling/orchestrator.py); this file only collects the request, shows
progress per graph node and offers the report for download.
"""
import os
import shutil
from pathlib import Path

import requests
import streamlit as st

from module_A_tooling.config import (DEFAULT_LICENSES, LLM_MODELS, LLM_ROLES, MAX_ROUNDS, RUNS_DIR, S2_API_KEY,
                                     USE_GROQ)
from module_A_tooling.schemas import Budget, ResearchRequest, Resources

NODE_LABELS = {
    "B_literature": "B · knowledge base", "C_hypotheses": "C · hypotheses", "D_csp": "D · proposals (CSP)",
    "F_belief": "F · belief", "E_experiment": "E · experiment", "F_read_paper": "F · read paper",
    "C_revise": "C · revise hypothesis", "D_address": "D · address comment", "F_review": "F · review",
    "D_controller": "D · controller", "A_report": "A · report"}


# --------------------------------------------------------------------------- checks


def check_environment() -> list[tuple[bool, str, str]]:
    """(ok, label, detail) for everything a run needs. Errors block the run; warnings do not."""
    out = []
    local = {LLM_MODELS[n]["model"] for n in LLM_ROLES.values() if not LLM_MODELS[n].get("api_key_env")}
    base = next((LLM_MODELS[n]["base_url"] for n in LLM_ROLES.values() if not LLM_MODELS[n].get("api_key_env")), None)
    try:
        served = {m["id"] for m in requests.get(f"{base}/models", timeout=3).json().get("data", [])}
        missing = sorted(local - served)
        out.append((not missing, "Local LLM server",
                    f"missing models: {', '.join(missing)} (run: ollama pull ...)" if missing else ", ".join(sorted(local))))
    except Exception:
        out.append((False, "Local LLM server", f"not reachable at {base}: start Ollama"))
    out.append((True, "Groq (reviewer, agents, labels)",
                "on: GROQ_API_KEY set" if USE_GROQ else "off: all roles run locally (set GROQ_API_KEY to use it)"))
    out.append((True, "Semantic Scholar key",
                "set" if S2_API_KEY else "not set: give seeds as arXiv IDs or DOIs (title search is rate-limited)"))
    out.append((True, "PDF compiler", "latexmk found" if shutil.which("latexmk") else "not found: you get report.tex only"))
    return out


# --------------------------------------------------------------------------- progress text


def describe(node: str, upd: dict) -> str:
    if node == "B_literature":
        return f"{len(upd.get('paper_reviews', {}))} papers reviewed, {len(upd.get('conflicts', {}))} conflicts found"
    if node == "C_hypotheses":
        return f"{len(upd.get('gaps', {}))} gaps mined, {len(upd.get('hypotheses', {}))} hypotheses proposed"
    if node == "D_csp":
        return f"{len(upd.get('proposals', {}))} proposals accepted, {len(upd.get('rejections', []))} hypotheses rejected"
    if node == "F_belief":
        hid = upd.get("selected_hypothesis_id")
        b = upd.get("beliefs", {}).get(hid)
        return f"selected {hid}" + (f": belief {b.mean:.2f} [{b.ci_low:.2f}, {b.ci_high:.2f}]" if b else "")
    if node == "E_experiment":
        r = next(iter(upd.get("experiments", {}).values()), None)
        return f"{r.id} [{r.kind}] {r.status}" if r else "experiment"
    if node == "F_review":
        rv = (upd.get("reviews") or [None])[-1]
        return f"{rv.id}: overall {rv.scores.get('overall', 0):.1f}/10, {len(rv.revision_tasks)} new task(s)" \
            if rv else "skipped (nothing new to review)"
    if node == "D_controller":
        a = upd.get("next_action")
        return f"next: {a['type']}" + (f" for {a['target_id']}" if a.get("target_id") else "") if a \
            else f"stop: {upd.get('stop_reason')}"
    if node == "A_report":
        return Path(upd.get("report_path", "")).name or "report"
    note = (upd.get("last_outcome") or {}).get("note")
    return note or "done"


# --------------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Research Lab", page_icon="🔬", layout="centered")
    st.title("Multi-Agent Research Lab")
    st.caption("Give a research direction and a few seed papers. The lab builds a literature knowledge base, proposes "
               "and tests hypotheses (simulated experiments), reviews its own work and writes a sourced report.")

    with st.sidebar:
        st.subheader("Environment")
        checks = check_environment()
        for ok, label, detail in checks:
            (st.success if ok else st.error)(f"**{label}**: {detail}")
        blocked = not all(ok for ok, *_ in checks)
        st.subheader("Previous reports")
        reports = sorted(RUNS_DIR.glob("*/report/report.pdf"), key=os.path.getmtime, reverse=True)[:10]
        for p in reports:
            st.download_button(p.parent.parent.name, p.read_bytes(), file_name=f"{p.parent.parent.name}.pdf",
                               mime="application/pdf", key=f"prev-{p}")
        if not reports:
            st.caption("none yet")

    with st.form("request"):
        topic = st.text_area("Research direction", height=90,
                             placeholder="Improve the factual reliability of question answering with a verification agent")
        seeds = st.text_area("Seed papers (one per line: arXiv ID, DOI or title)", height=90,
                             placeholder="2309.11495\n2303.17651")
        with st.expander("Advanced"):
            c1, c2, c3 = st.columns(3)
            max_papers = c1.number_input("Max papers", 5, 200, 20, help="each paper costs one LLM review")
            max_depth = c2.number_input("Search depth", 1, 3, 1)
            max_rounds = c3.number_input("Review rounds", 1, 6, MAX_ROUNDS)
            c4, c5 = st.columns(2)
            gpu_hours = c4.number_input("GPU hours", 0.5, 1000.0, 10.0)
            licenses = c5.multiselect("Allowed dataset licenses", sorted({*DEFAULT_LICENSES, "cc-by-sa-3.0", "mit"}),
                                      DEFAULT_LICENSES)
        submitted = st.form_submit_button("Run the lab", type="primary", disabled=blocked)

    if submitted:
        seed_list = [s.strip() for s in seeds.splitlines() if s.strip()]
        if not topic.strip() or not seed_list:
            st.warning("Give a research direction and at least one seed paper.")
            return
        from module_A_tooling.orchestrator import ContractError, stream_lab
        request = ResearchRequest(topic=topic.strip(), seed_papers=seed_list,
                                  budget=Budget(max_papers=int(max_papers), max_depth=int(max_depth)),
                                  resources=Resources(compute_budget_gpu_hours=float(gpu_hours), time_budget_hours=24,
                                                      licenses_allowed=licenses or DEFAULT_LICENSES))
        st.info(f"Run {request.id} started. Keep this tab open: a 20-paper run takes roughly 15-40 minutes.")
        state: dict = {}
        with st.status("Running the lab...", expanded=True) as status:
            try:
                for node, upd, state in stream_lab(request, max_rounds=int(max_rounds), checkpoint=True):
                    st.write(f"**{NODE_LABELS.get(node, node)}**: {describe(node, upd)}")
                status.update(label="Finished", state="complete")
            except ContractError as e:
                status.update(label="Stopped: a module returned the wrong data", state="error")
                st.error(str(e))
            except Exception as e:                         # noqa: BLE001 - show anything to the user
                status.update(label=f"Stopped: {type(e).__name__}", state="error")
                st.exception(e)
        st.session_state["last_state"] = state

    state = st.session_state.get("last_state")
    if state and state.get("report_path"):
        st.subheader("Result")
        hid = state.get("selected_hypothesis_id")
        if hid:
            h, b = state["hypotheses"][hid], state["beliefs"].get(hid)
            st.markdown(f"**Leading hypothesis {hid}:** {h.statement}")
            if b:
                c1, c2, c3 = st.columns(3)
                c1.metric("Belief (mean)", f"{b.mean:.2f}")
                c2.metric("90% interval", f"{b.ci_low:.2f} - {b.ci_high:.2f}")
                c3.metric("Status", "preliminary" if b.preliminary else "supported by evidence")
        st.caption(f"Stopped: {state.get('stop_reason')} · rounds: {state.get('round', 0)} · "
                   f"experiments: {len(state.get('experiments', {}))} (simulated)")
        report = Path(state["report_path"])
        tex = report.with_suffix(".tex")
        c1, c2 = st.columns(2)
        if report.suffix == ".pdf":
            c1.download_button("Download report (PDF)", report.read_bytes(), file_name=f"{state['request'].id}.pdf",
                               mime="application/pdf", type="primary")
        if tex.exists():
            c2.download_button("Download LaTeX source", tex.read_bytes(), file_name=f"{state['request'].id}.tex",
                               mime="application/x-tex")


if __name__ == "__main__":
    main()
