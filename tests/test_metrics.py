"""metrics.py against cases worked by hand."""
import math

import pytest

from evalkit import metrics as M


def test_first_rank_and_hit():
    grades = [0, 1, 0, 2, 0]
    assert M.first_rank(grades) == 2
    assert M.first_rank(grades, min_grade=2) == 4
    assert M.first_rank([0, 0]) is None
    assert M.first_rank([]) is None
    assert M.hit_at_k(grades, 3, min_grade=2) == 0.0
    assert M.hit_at_k(grades, 4, min_grade=2) == 1.0
    assert M.hit_at_k(grades, 5, min_grade=2) == 1.0
    assert M.hit_at_k(grades, 1) == 0.0
    assert M.hit_at_k([], 5) == 0.0


def test_recall_and_precision_by_hand():
    grades = [2, 0, 1, 0, 2]
    # three right results exist in all; two of them (grades 2 and 1) are in the first three places
    assert M.recall_at_k(grades, 3, n_relevant=3) == pytest.approx(2 / 3)
    assert M.recall_at_k(grades, 5, n_relevant=3) == 1.0
    assert M.recall_at_k(grades, 5, n_relevant=4) == 0.75
    assert M.recall_at_k(grades, 3, n_relevant=2, min_grade=2) == 0.5
    assert M.recall_at_k(grades, 5, n_relevant=0) is None
    assert M.precision_at_k(grades, 5) == 0.6
    assert M.precision_at_k([2], 5) == 0.2          # the four empty places count as wrong


def test_reciprocal_rank_by_hand():
    assert M.reciprocal_rank([0, 0, 2, 1], min_grade=2) == pytest.approx(1 / 3)
    assert M.reciprocal_rank([0, 1, 2]) == 0.5
    assert M.reciprocal_rank([0, 1, 2], min_grade=2) == pytest.approx(1 / 3)
    assert M.reciprocal_rank([2]) == 1.0
    assert M.reciprocal_rank([0, 0, 0]) == 0.0
    assert M.reciprocal_rank([0, 0, 2], k=2) == 0.0  # third place does not count within the first two
    assert M.reciprocal_rank([0, 0, 2], k=3) == pytest.approx(1 / 3)


def test_dcg_by_hand():
    # 2/log2(3) + 1/log2(4) = 1.26186 + 0.5
    assert M.dcg([0, 2, 1]) == pytest.approx(2 / math.log2(3) + 0.5)
    assert M.dcg([0, 2, 1]) == pytest.approx(1.76186, abs=1e-5)
    # with 2**grade - 1 the gains are 3 and 1
    assert M.dcg([0, 2, 1], gain="exp") == pytest.approx(3 / math.log2(3) + 0.5)
    assert M.dcg([0, 0, 2], k=2) == 0.0
    assert M.dcg([]) == 0.0


def test_ndcg_by_hand():
    # found 1.76186; the best order [2, 1] gives 2 + 1/log2(3) = 2.63093; ratio 0.66967
    assert M.ndcg([0, 2, 1], ideal=[2, 1]) == pytest.approx(0.66967, abs=1e-5)
    assert M.ndcg([0, 2, 1], ideal=[1, 2]) == pytest.approx(0.66967, abs=1e-5)   # the order of `ideal` is free
    # exp gain: found 3/log2(3) + 0.5 = 2.39279, best 3 + 1/log2(3) = 3.63093
    assert M.ndcg([0, 2, 1], ideal=[2, 1], gain="exp") == pytest.approx(2.39279 / 3.63093, abs=1e-5)
    assert M.ndcg([2, 1, 0], ideal=[2, 1]) == 1.0
    assert M.ndcg([0, 0, 0], ideal=[2, 1]) == 0.0
    # a right result that the ranking missed still counts in the ideal: 2 / (2 + 2/log2(3))
    assert M.ndcg([2, 0, 0], ideal=[2, 2]) == pytest.approx(2 / (2 + 2 / math.log2(3)))
    # nothing is right for the question: undefined
    assert M.ndcg([0, 0], ideal=[]) is None
    assert M.ndcg([0, 0], ideal=[0, 0]) is None


def test_ndcg_cutoff():
    # only the first k places of both lists count: at k = 1 the best is 2 and the list has 0 there
    assert M.ndcg([0, 2], ideal=[2], k=1) == 0.0
    assert M.ndcg([2, 0], ideal=[2, 2, 2], k=1) == 1.0


def test_ndcg_refuses_a_list_better_than_its_ideal():
    with pytest.raises(ValueError):
        M.ndcg([2, 2], ideal=[2])


def test_mean_skips_none():
    assert M.mean([1.0, None, 0.0]) == 0.5
    assert M.mean([None]) is None
    assert M.mean([]) is None


@pytest.mark.parametrize("call", [
    lambda: M.hit_at_k([1], 0), lambda: M.dcg([1], k=-1), lambda: M.dcg([-1]), lambda: M.dcg([1], gain="other"),
    lambda: M.recall_at_k([1], 1, n_relevant=-1), lambda: M.precision_at_k([1], True),
])
def test_bad_arguments_raise(call):
    with pytest.raises(ValueError):
        call()
