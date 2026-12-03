"""LLM-as-judge with Claude, and how well it agrees with the human raters.

The judge sees the same task a human sees: the viewer profile and two lists.
Two safeguards against known LLM-judge biases:

* Every task is judged twice, once in each order. If the two answers point to
  different *models*, the judge is responding to position, not content, and
  the result is recorded as a tie.
* The output is constrained to a JSON schema (structured outputs), so there is
  no free-text parsing.

The point is calibration, not replacement: run the judge on tasks humans have
already rated, measure agreement (Cohen's kappa against the human majority),
and only then decide whether it is good enough to pre-screen future studies.

Needs the ``anthropic`` package and credentials (``ant auth login`` or
ANTHROPIC_API_KEY). The client is passed in, so tests use a fake one.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from .data import Dataset, Task

MODEL = "claude-opus-5-5"

SYSTEM = """You evaluate recommendation lists for a streaming service.
You will see a viewer profile and two ranked lists of up to ten titles.
Pick the list this viewer would be more satisfied with. Consider, in order:
1. Suitability: nothing above the profile's maturity level (kids profiles must only see kids titles).
2. Relevance to the genres the viewer likes and what they recently watched.
3. Not repeating titles the viewer has already watched.
4. Variety: not ten near-identical titles.
Answer "tie" only if the lists are genuinely equivalent for this viewer."""

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One or two sentences."},
        "choice": {"type": "string", "enum": ["first", "second", "tie"]},
    },
    "required": ["reason", "choice"],
    "additionalProperties": False,
}


def render(ds: Dataset, profile_id: str, first: tuple[str, ...],
           second: tuple[str, ...]) -> str:
    p = ds.profiles[profile_id]

    def fmt(ids):
        lines = []
        for i, tid in enumerate(ids, 1):
            t = ds.titles[tid]
            lines.append(f"{i}. {t.name} ({t.year}; {', '.join(t.genres)}; {t.maturity})")
        return "\n".join(lines)

    watched = ", ".join(ds.titles[t].name for t in p.recently_watched) or "none"
    return (f"Viewer profile\n- Kids profile: {'yes' if p.is_kids else 'no'}\n"
            f"- Likes: {', '.join(p.liked_genres)}\n- Recently watched: {watched}\n\n"
            f"First list:\n{fmt(first)}\n\nSecond list:\n{fmt(second)}")


def ask(client, prompt: str) -> str:
    """One judge call. Returns first | second | tie."""
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        return "tie"
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["choice"]


def judge_task(client, ds: Dataset, t: Task) -> dict:
    """Judge both orders and return a model-level verdict for the task."""
    fwd = ask(client, render(ds, t.profile_id, t.left, t.right))
    rev = ask(client, render(ds, t.profile_id, t.right, t.left))
    # Map each answer to a screen side, then to a model.
    side_fwd = {"first": "left", "second": "right", "tie": "tie"}[fwd]
    side_rev = {"first": "right", "second": "left", "tie": "tie"}[rev]
    consistent = side_fwd == side_rev
    choice = side_fwd if consistent else "tie"
    return {"choice": choice, "forward": fwd, "reverse": rev, "consistent": consistent}


def cohen_kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


@dataclass
class JudgeAgreement:
    n: int
    accuracy: float
    kappa: float | None
    position_consistency: float | None


def compare(judge_model_labels: dict[str, str], human_majority: dict[str, str],
            consistency: dict[str, bool] | None = None) -> JudgeAgreement | None:
    """Both dicts map task_id -> B | A | tie. Tasks where humans split are skipped."""
    pairs = [(judge_model_labels[t], h) for t, h in human_majority.items()
             if t in judge_model_labels and h != "split"]
    if not pairs:
        return None
    cons = None
    if consistency:
        cons = sum(consistency.values()) / len(consistency)
    return JudgeAgreement(len(pairs), sum(a == b for a, b in pairs) / len(pairs),
                          cohen_kappa(pairs), cons)
