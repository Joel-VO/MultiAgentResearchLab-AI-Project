"""Module C agent types: one ResearchAgent (researcher or critic) and the JSON forms its LLM fills.

Every call goes through Module A's `llm_structured` (schema validation, retries, cache), using the
roles "hypothesis_agents" and "hypothesis_lead" from config.LLM_ROLES.
"""
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel

from module_A_tooling.config import C_PROMPT_VERSION
from module_A_tooling.llm_client import LLMClient, llm_structured


# --------------------------------------------------------------------------- what the LLM fills


class CandidateDraft(BaseModel):
    """One hypothesis as an agent writes it. IDs and the final score are added in code."""
    statement: str
    testable_prediction: str
    rationale: str
    supporting_paper_ids: list[str]
    assumptions: list[str]
    evidence_support: float        # 0-1: how well the evidence papers support it
    feasibility: float             # 0-1: testable with the listed datasets/methods on a modest budget
    llm_judge: float               # 0-1: the agent's overall judgement of its scientific value


class Critique(BaseModel):
    target: str                    # the hypothesis (or agent) being criticised
    issue: str
    suggestion: str


class ResearcherTurn(BaseModel):
    message: str
    hypotheses: list[CandidateDraft]


class CriticTurn(BaseModel):
    message: str
    critiques: list[Critique]


class SynthesisOut(BaseModel):
    hypotheses: list[CandidateDraft]


# --------------------------------------------------------------------------- prompts


COMMON_RULES = (
    "Use ONLY the evidence papers given; cite them by their IDs (e.g. P3) and never invent IDs, "
    "results or quotations. A gap in this small corpus does not prove global novelty. "
    "Reply with one JSON object and nothing else."
)

RESEARCHER_SYSTEM = (
    "You are {name}, a researcher in a multi-agent AI research lab. You propose specific, falsifiable "
    "hypotheses that address a research gap, and you revise them when critics find problems. "
    + COMMON_RULES
)

CRITIC_SYSTEM = (
    "You are {name}, a critic in a multi-agent AI research lab. You challenge the hypotheses on the "
    "table: is it already shown by one of the evidence papers (novelty)? Is a claim unsupported by the "
    "evidence? Is the prediction untestable or vague? Are paper IDs used wrongly? Give at most 3 "
    "critiques, each naming the hypothesis it targets. " + COMMON_RULES
)

LEAD_SYSTEM = (
    "You are the synthesis lead of a multi-agent AI research lab. You read the whole discussion about one "
    "research gap and return the strongest hypotheses, rewritten so that they answer the critiques. Drop "
    "candidates with fatal flaws. Score llm_judge yourself. " + COMMON_RULES
)

RESEARCHER_TASK_FIRST = "Propose 1 or 2 hypotheses that address the gap."
RESEARCHER_TASK_REVISE = ("Revise your hypotheses in reply to the critiques above: fix, defend or drop each. "
                          "Return your current 1 or 2 best hypotheses.")
CRITIC_TASK = "Critique the hypotheses proposed in this round."


def render_discussion(messages: list[dict]) -> str:
    """Discussion messages as short text lines (much shorter than JSON for the model to read)."""
    lines = []
    for m in messages:
        lines.append(f"{m['agent']} ({m['role']}, round {m['round']}): {m['message']}")
        for h in m.get("hypotheses", []):
            lines.append(f"  - HYPOTHESIS: {h['statement']} | PREDICTION: {h['testable_prediction']} "
                         f"| PAPERS: {', '.join(h['supporting_paper_ids']) or 'none'}")
        for c in m.get("critiques", []):
            lines.append(f"  - CRITIQUE of '{c['target']}': {c['issue']} -> {c['suggestion']}")
    return "\n".join(lines) or "(nothing yet)"


# --------------------------------------------------------------------------- the agent


@dataclass
class ResearchAgent:
    """One agent identity with a private memory of its own earlier messages (per gap)."""
    name: str
    role: Literal["researcher", "critic"]
    memory: list[str] = field(default_factory=list)

    def respond(self, *, context: str, discussion: list[dict], round_no: int,
                client: Optional[LLMClient] = None) -> dict:
        """One turn. Returns a discussion message dict; raises LLMError if the model keeps failing."""
        if self.role == "researcher":
            system, schema = RESEARCHER_SYSTEM, ResearcherTurn
            task = RESEARCHER_TASK_FIRST if round_no == 1 else RESEARCHER_TASK_REVISE
        else:
            system, schema, task = CRITIC_SYSTEM, CriticTurn, CRITIC_TASK
        memory = "\n".join(f"- {m}" for m in self.memory[-3:]) or "(none)"
        prompt = (f"{context}\n\nYOUR EARLIER MESSAGES:\n{memory}\n\n"
                  f"DISCUSSION SO FAR:\n{render_discussion(discussion)}\n\n"
                  f"ROUND {round_no}. YOUR TASK: {task}")
        out = llm_structured(system.format(name=self.name), prompt, schema, role="hypothesis_agents",
                             client=client, version=C_PROMPT_VERSION)
        message = {"round": round_no, "agent": self.name, "role": self.role, "message": out.message.strip()}
        if isinstance(out, ResearcherTurn):
            message["hypotheses"] = [h.model_dump() for h in out.hypotheses]
        else:
            message["critiques"] = [c.model_dump() for c in out.critiques]
        self.memory.append(message["message"])
        return message


def synthesise(context: str, discussion: list[dict], z: int, client: Optional[LLMClient] = None) -> SynthesisOut:
    """The lead's final call for one gap."""
    prompt = (f"{context}\n\nFULL DISCUSSION:\n{render_discussion(discussion)}\n\n"
              f"YOUR TASK: return at most {z} hypotheses for this gap.")
    return llm_structured(LEAD_SYSTEM, prompt, SynthesisOut, role="hypothesis_lead",
                          client=client, version=C_PROMPT_VERSION)
