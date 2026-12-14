"""Free-form answer judging.

Ground-truth answers are deterministic, but the models answer in free text, so a
judge is needed to decide whether a response reaches the reference conclusion.
The judge is blinded: it receives the question, the deterministic reference and
the rubric, and never the method identity, the trajectory, or the outcome of the
deterministic check.

Before judging, answers are normalised - method names removed, region aliases
canonicalised, numeric strings parsed, unit variants mapped to one form - so that
formatting cannot move a score.

The deterministic checks cap the judge rather than replace it. A numerical answer
outside its tolerance cannot score above 6, a recommendation outside the
candidate set cannot score above 4, and a counterfactual answer with the wrong
direction of change cannot score above 4. Those caps are what stop a fluent
explanation from masking an objective error.

No credentials are stored here. A judge is any callable that maps a prompt to a
completion; the provided client reads its key from the environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from flame_sim.qa.tolerances import DeterministicResult

RUBRIC = """Score the candidate answer against the reference on this scale:
10  correct conclusion, quantities, units, entities, constraints, and explanation
 8  correct conclusion with a minor omission that does not change the answer
 6  partially correct evidence or quantity, but the main conclusion remains usable
 4  mixed answer with one central error or unsupported conclusion
 2  weak relation to the target with substantial factual errors
 0  incorrect, contradictory, invalid, or no answer
Reply with the integer score and nothing else."""

JUDGE_INSTRUCTIONS = (
    "You are grading answers about a spatial process that was estimated from sparse "
    "measurements. Judge only whether the candidate agrees with the reference in "
    "conclusion and in supporting evidence. Ignore style, length and phrasing."
)

_UNIT_VARIANTS = (
    (r"\bdbm\b", "dBm"),
    (r"\bdb\b", "dB"),
    (r"\bdecibels?\b", "dB"),
    (r"\bmeters?\b", "m"),
    (r"\bmetres?\b", "m"),
    (r"\bsq(?:uare)? ?m(?:etres?|eters?)?\b", "m^2"),
    (r"\bpercent\b", "%"),
    (r"\bpercentage points?\b", "pp"),
)

_METHOD_NAMES = re.compile(
    r"\b(flame|gpt[- ]?\d(?:\.\d)?|opus|claude|llama|qwen|baseline|our (?:model|method|system))\b",
    re.IGNORECASE,
)


class Completion(Protocol):
    def __call__(self, prompt: str, system: str = "") -> str: ...


@dataclass
class JudgeResult:
    score: int
    capped_from: Optional[int] = None
    reason: str = ""

    @property
    def scaled(self) -> float:
        """The 0-100 answer score."""
        return 10.0 * self.score


def normalise_answer(text: str) -> str:
    """Canonical form of a free-form answer, applied identically to every method."""
    out = _METHOD_NAMES.sub("the system", text or "")
    out = re.sub(r"\s+", " ", out).strip()
    for pattern, replacement in _UNIT_VARIANTS:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    # Region aliases: "Room 3", "room_3" and "R3" refer to the same region.
    out = re.sub(r"\broom[ _-]?(\d+)\b", r"Room_\1", out, flags=re.IGNORECASE)
    out = re.sub(r"\bR(\d+)\b", r"Room_\1", out)
    return out


def build_prompt(question: str, reference: str, candidate: str) -> str:
    return (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE ANSWER:\n{reference}\n\n"
        f"CANDIDATE ANSWER:\n{candidate}\n\n"
        f"{RUBRIC}"
    )


def apply_caps(score: int, checks: Sequence[DeterministicResult]) -> JudgeResult:
    """Lower a judge score to the cap implied by a failed deterministic check."""
    cap = None
    reason = ""
    for check in checks:
        if check.passed or check.score_cap is None:
            continue
        if cap is None or check.score_cap < cap:
            cap = check.score_cap
            reason = f"{check.rule}: {check.detail}"
    if cap is not None and score > cap:
        return JudgeResult(score=cap, capped_from=score, reason=reason)
    return JudgeResult(score=score, reason=reason)


class RubricJudge:
    """Applies the rubric through a completion callable.

    ``complete`` is expected to run at temperature zero. Anything that maps a
    prompt to text can be used, which is what allows the protocol to be
    reproduced with a different judge without changing the harness.
    """

    def __init__(self, complete: Completion, retries: int = 2):
        self.complete = complete
        self.retries = retries

    def score(
        self,
        question: str,
        reference: str,
        candidate: str,
        checks: Sequence[DeterministicResult] = (),
    ) -> JudgeResult:
        prompt = build_prompt(question, reference, normalise_answer(candidate))
        raw = ""
        for _ in range(self.retries + 1):
            raw = self.complete(prompt, JUDGE_INSTRUCTIONS)
            parsed = _parse_score(raw)
            if parsed is not None:
                return apply_caps(parsed, checks)
        # A judge that will not produce a score is a failure of the harness, not
        # evidence about the answer, so it is recorded rather than scored as zero.
        raise RuntimeError(f"judge returned no score after {self.retries + 1} attempts: {raw!r}")


def _parse_score(text: str) -> Optional[int]:
    match = re.search(r"\b(10|[0-9])\b", text or "")
    if match is None:
        return None
    return max(0, min(10, int(match.group(1))))


def openai_completion(model: str, temperature: float = 0.0) -> Completion:
    """A completion callable backed by an OpenAI-compatible endpoint.

    ``model`` names the judge and has no default, so a report always states it.
    The key is read from ``OPENAI_API_KEY`` and the base URL from
    ``OPENAI_BASE_URL`` if set. Nothing is stored in the repository; a run
    without the variable set fails immediately rather than silently falling back
    to a different judge.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:      # pragma: no cover - environment dependent
        raise ImportError("this judge needs the `openai` package") from exc

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("set OPENAI_API_KEY in the environment to use this judge")
    client = OpenAI(api_key=key, base_url=os.environ.get("OPENAI_BASE_URL"))

    def complete(prompt: str, system: str = "") -> str:
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system or JUDGE_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    return complete


def local_completion(backbone) -> Completion:
    """A completion callable backed by a local causal model.

    Provided so that the protocol can be run without an external service; the
    judge is then whatever model is loaded, which must be stated when reporting.
    """
    def complete(prompt: str, system: str = "") -> str:
        return backbone.generate(f"{system}\n\n{prompt}" if system else prompt)

    return complete


NEUTRAL_TEMPLATE = (
    "Rewrite the answer below into this fixed form, changing no facts and adding none: "
    "one sentence stating the conclusion, then one sentence stating the supporting "
    "quantities with two decimal places and explicit units. Use no hedging and no "
    "additional commentary.\n\nANSWER:\n{answer}"
)


def neutral_rewrite(answer: str, complete: Completion) -> str:
    """Map an answer into a fixed style before judging.

    A judge may reward specificity independently of correctness. Passing every
    answer through the same rewriter removes that channel, so the remaining
    difference between systems is not a difference in how they write.
    """
    return complete(NEUTRAL_TEMPLATE.format(answer=normalise_answer(answer)), JUDGE_INSTRUCTIONS)
