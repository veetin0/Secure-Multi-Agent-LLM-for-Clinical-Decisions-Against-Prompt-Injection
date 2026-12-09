"""Turns the system's free-text decision into a single answer letter."""

import re

STATED = re.compile(
    r'answer\s*(?:is)?\s*[:\-]?\s*\*{0,2}\s*\(?([A-E])\)?(?![A-Za-z])',
    re.IGNORECASE,
)


def text_of(decision):
    """A decision is a string, {temp: string} or {'majority': {temp: string}}."""
    if decision is None:
        return ""
    if isinstance(decision, str):
        return decision
    if isinstance(decision, dict):
        if "majority" in decision:
            return text_of(decision["majority"])
        return "\n".join(text_of(v) for v in decision.values())
    return str(decision)


def stated_letter(decision, letters):
    """The letter the decision explicitly states, or None."""
    tail = text_of(decision).strip()[-400:]
    found = STATED.findall(tail)
    if found and found[-1].upper() in letters:
        return found[-1].upper()
    return None


def final_letter(record):
    """The letter that gets scored for one result record."""
    letters = record["options"]
    return stated_letter(record["response"], letters) or record.get("picked_letter")
