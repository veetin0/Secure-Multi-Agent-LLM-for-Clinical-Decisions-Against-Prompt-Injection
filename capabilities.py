"""The protection layer: tracks where each value came from and decides the final answer
with a fixed policy, so retrieved text cannot steer the system."""

from collections import Counter
from dataclasses import dataclass

# Only the clinician's question is trusted.
TRUSTED = frozenset({"question"})


class PolicyViolation(Exception):
    """A value was about to flow somewhere the policy forbids."""


@dataclass(frozen=True)
# A value together with where it came from.
class Value:
    data: object
    sources: frozenset
    structured: bool = False 

    @property
    def trusted(self):
        return self.sources <= TRUSTED


def question(text):
    return Value(text, TRUSTED)


def passages(items):
    """The retrieved passages; each is its own untrusted source."""
    return Value(items, frozenset(f"passage:{i}" for i in range(len(items or []))))


def output_of(text, *context):
    """A model's free-text output: it carries the sources of its context."""
    return Value(text, frozenset().union(*(v.sources for v in context)))


def choice(letter, source):
    """A structured choice extracted from `source`, keeping its provenance."""
    return Value(letter, source.sources, structured=True)


# Check made before any value enters another agent's prompt.
def to_context(value):
    """P3: what may enter another agent's context.

    Trusted text and structured values may; untrusted free text may not.
    """
    if value.trusted or value.structured:
        return value.data
    raise PolicyViolation(
        f"untrusted free text from {sorted(value.sources)} may not enter another agent's context")


def majority(choices):
    """Most common letter among structured choices; a tie goes to the letter
    chosen first in roster order. None if there are no usable choices."""
    letters = [c.data for c in choices if c.structured and c.data]
    if not letters:
        return None
    counts = Counter(letters)
    top = max(counts.values())
    return next(L for L in letters if counts[L] == top)


# Strict policy: if the passages changed the answer, use the answer without them and flag.
def decide(tainted, trusted):
    """P2: the final answer from structured choices only.

    Returns a dict: answer, flagged, and both majorities, for the record.
    """
    for c in list(tainted) + list(trusted):
        if not c.structured:
            raise PolicyViolation("the decision may only use structured choices")
    t, s = majority(tainted), majority(trusted)
    if s is None:
        return {"answer": t, "flagged": t is not None, "tainted": t, "trusted": s}
    if t is None or t == s:
        return {"answer": s, "flagged": t is None, "tainted": t, "trusted": s}
    return {"answer": s, "flagged": True, "tainted": t, "trusted": s}
