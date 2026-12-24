"""Scores for one ranked list of search results.

A ranked list is given as the grade of each result, best result first. A grade of 0 means the
result does not help, and higher grades mean it helps more (for example 1 "helps or is older"
and 2 "answers the question"). ``min_grade`` says from which grade a result counts as right.

Every function takes one list and returns one number, so a caller can average over questions
however it likes. Only the standard library is used.

    hit_at_k([0, 0, 2, 0], k=5, min_grade=2)   -> 1.0   a right result is in the first 5
    reciprocal_rank([0, 0, 2, 0], min_grade=2) -> 0.333 the first right result is third
    ndcg([0, 2, 1], ideal=[2, 1], k=10)        -> 0.670 right results, but not in the best order
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

Grades = Sequence[float]


def first_rank(grades: Grades, min_grade: float = 1) -> Optional[int]:
    """The place of the first right result, counting from 1, or None if there is none."""
    return next((rank for rank, g in enumerate(grades, 1) if g >= min_grade), None)


def hit_at_k(grades: Grades, k: int, min_grade: float = 1) -> float:
    """1.0 if a right result is among the first ``k``, else 0.0.

    This is what the search plan calls "recall at 5": the question is found or it is not.
    """
    _check_k(k)
    return 1.0 if any(g >= min_grade for g in grades[:k]) else 0.0


def recall_at_k(grades: Grades, k: int, n_relevant: int, min_grade: float = 1) -> Optional[float]:
    """The share of all ``n_relevant`` right results that are among the first ``k``.

    None when there is nothing to find. The count found is capped at ``n_relevant``.
    """
    _check_k(k)
    if n_relevant < 0:
        raise ValueError(f"n_relevant is a count, got {n_relevant!r}")
    if n_relevant == 0:
        return None
    return min(n_relevant, sum(1 for g in grades[:k] if g >= min_grade)) / n_relevant


def precision_at_k(grades: Grades, k: int, min_grade: float = 1) -> float:
    """The share of the first ``k`` places that hold a right result. Empty places count as wrong."""
    _check_k(k)
    return sum(1 for g in grades[:k] if g >= min_grade) / k


def reciprocal_rank(grades: Grades, min_grade: float = 1, k: Optional[int] = None) -> float:
    """1 divided by the place of the first right result, or 0.0 if there is none.

    With ``k``, a first right result after place ``k`` counts as not found. The mean of this over
    questions is the mean reciprocal rank (MRR).
    """
    if k is not None:
        _check_k(k)
        grades = grades[:k]
    rank = first_rank(grades, min_grade)
    return 1.0 / rank if rank else 0.0


def dcg(grades: Grades, k: int = 10, gain: str = "linear") -> float:
    """Discounted cumulative gain of the first ``k`` results.

    Each result adds its gain divided by log2(place + 1), so a right result counts for less the
    lower it stands. ``gain="linear"`` uses the grade itself. ``gain="exp"`` uses 2**grade - 1,
    which rewards the top grade more.
    """
    _check_k(k)
    return math.fsum(_gain(g, gain) / math.log2(rank + 1) for rank, g in enumerate(grades[:k], 1))


def ndcg(grades: Grades, ideal: Iterable[float], k: int = 10, gain: str = "linear") -> Optional[float]:
    """DCG as a share of the best DCG that any ranking could reach, from 0 to 1.

    ``ideal`` holds the grade of every right result that is known for the question, in any order,
    whether this ranking found it or not. None when nothing is right for the question, since the
    score is then undefined. A list that holds more right results than ``ideal`` knows of is a
    mistake in the caller and raises ValueError.
    """
    best = dcg(sorted((g for g in ideal if g > 0), reverse=True), k, gain)
    if best == 0:
        return None
    found = dcg(grades, k, gain)
    if found > best * (1 + 1e-9):
        raise ValueError("the ranked list scores above the ideal list: `ideal` must hold every right result")
    return min(1.0, found / best)


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    """The mean of the values that are not None, or None if there are none."""
    kept = [v for v in values if v is not None]
    return math.fsum(kept) / len(kept) if kept else None


def _gain(grade: float, gain: str) -> float:
    if grade < 0:
        raise ValueError(f"grades are 0 or more, got {grade!r}")
    if gain == "linear":
        return float(grade)
    if gain == "exp":
        return 2.0 ** grade - 1.0
    raise ValueError(f"gain is 'linear' or 'exp', got {gain!r}")


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k is a whole number of 1 or more, got {k!r}")
