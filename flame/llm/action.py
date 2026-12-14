"""The constrained action space and its parser.

The model emits exactly one JSON object per interaction step:

    {"action":"navigate","region_id":"<valid region>"}
    {"action":"answer","answer":"<grounded response>"}

The parser rejects an invalid region identifier and reprompts once with the
valid set. At the interaction limit the model is required to answer with the
evidence it has. The same parser is applied to FLaME and to every learned
baseline, so a difference in scores cannot come from a difference in how output
is recovered.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional, Sequence

_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


@dataclass
class Action:
    kind: str                      # navigate | answer
    region_id: Optional[str] = None
    answer: Optional[str] = None

    @property
    def is_answer(self) -> bool:
        return self.kind == "answer"

    def render(self) -> str:
        if self.is_answer:
            return json.dumps({"action": "answer", "answer": self.answer or ""})
        return json.dumps({"action": "navigate", "region_id": self.region_id or ""})


class ParseError(ValueError):
    """Raised when a response carries no valid action."""


def parse(text: str, valid_regions: Sequence[str]) -> Action:
    """Recover the action from a model response.

    Extra prose around the object is tolerated - the grammar asks for none, but
    rejecting an otherwise valid action over a stray sentence would penalise
    formatting rather than reasoning. Anything else is a parse failure.
    """
    candidate = _first_object(text)
    if candidate is None:
        raise ParseError("no JSON object in the response")

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ParseError(f"malformed JSON: {exc}") from exc

    kind = str(payload.get("action", "")).strip().lower()
    if kind == "answer":
        answer = payload.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ParseError("answer action carries no text")
        return Action(kind="answer", answer=answer.strip())

    if kind == "navigate":
        region = payload.get("region_id")
        if not isinstance(region, str):
            raise ParseError("navigate action carries no region identifier")
        region = region.strip()
        if region not in set(valid_regions):
            raise ParseError(f"region {region!r} is not in the valid set")
        return Action(kind="navigate", region_id=region)

    raise ParseError(f"unknown action {kind!r}")


def _first_object(text: str) -> Optional[str]:
    match = _JSON_OBJECT.search(text or "")
    return match.group(0) if match else None


def reprompt_message(valid_regions: Sequence[str], reason: str) -> str:
    """The single correction the parser is allowed to issue."""
    return (
        f"The previous response was rejected: {reason}. "
        "Reply with exactly one JSON object and no other text, using either "
        '{"action":"navigate","region_id":"<region>"} with a region from '
        f"[{', '.join(valid_regions)}], or "
        '{"action":"answer","answer":"<grounded response>"}.'
    )


def forced_answer_message() -> str:
    """Issued at the interaction limit, where sensing is no longer available."""
    return (
        "The interaction budget is exhausted. Answer now from the current evidence with "
        '{"action":"answer","answer":"<grounded response>"} and no other text.'
    )


def salvage_answer(text: str) -> Action:
    """Last resort at the budget limit: treat the response as the answer.

    Used only when the parser has already reprompted and the step is terminal;
    it keeps an unparseable but non-empty response in the evaluation instead of
    silently dropping the episode. Applied identically to every method.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise ParseError("empty response")
    return Action(kind="answer", answer=cleaned)
