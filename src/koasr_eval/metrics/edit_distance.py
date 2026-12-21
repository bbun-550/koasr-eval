"""Unit-cost Levenshtein alignment with a versioned deterministic traceback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SCORER_VERSION = "levenshtein-v0.1"
TIE_BREAK = "traceback-from-end:match-substitute-delete-insert"


@dataclass(frozen=True)
class EditResult:
    substitutions: int
    deletions: int
    insertions: int
    reference_units: int
    alignment: tuple[dict, ...]

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.reference_units if self.reference_units else None


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> EditResult:
    """Resolve equal-cost predecessors during reverse traceback as M > S > D > I.

    Keep one cost row and a byte per traceback cell rather than a Python-int
    cost matrix. Indices address the protocol's normalized token sequences.
    """
    n, m = len(reference), len(hypothesis)
    width = m + 1
    directions = bytearray((n + 1) * width)
    directions[1:width] = bytes([3]) * m
    previous = list(range(width))
    for i, ref in enumerate(reference, 1):
        current = [i]
        directions[i * width] = 2
        for j, hyp in enumerate(hypothesis, 1):
            if ref == hyp:
                cost, direction = previous[j - 1], 0
            else:
                cost, direction = min(
                    (previous[j - 1] + 1, 1),
                    (previous[j] + 1, 2),
                    (current[j - 1] + 1, 3),
                )
            current.append(cost)
            directions[i * width + j] = direction
        previous = current
    i, j = n, m
    operations = ("match", "substitute", "delete", "insert")
    steps = []
    counts = [0, 0, 0, 0]
    while i or j:
        direction = directions[i * width + j]
        ref_index = i - 1 if direction != 3 else None
        hyp_index = j - 1 if direction != 2 else None
        steps.append(
            {
                "operation": operations[direction],
                "reference_index": ref_index,
                "hypothesis_index": hyp_index,
                "reference_token": reference[ref_index] if ref_index is not None else None,
                "hypothesis_token": hypothesis[hyp_index] if hyp_index is not None else None,
            }
        )
        counts[direction] += 1
        i -= direction != 3
        j -= direction != 2
    return EditResult(counts[1], counts[2], counts[3], n, tuple(reversed(steps)))
