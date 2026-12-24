"""Statistics for comparing models on the same tasks, with repeated runs.

The unit is the task. A model's score on a task is the mean of its runs on that task, and a
model's score is the mean of its task scores. Two models are compared on the tasks they both ran.

Fixed interface (see ``docs/design.md``)::

    stats.task_means(records, value="reward") -> {model: {task_id: mean over repeats}}
    stats.bootstrap_mean(records, model, value="reward", n=10000, seed=0) -> (mean, low, high)
    stats.paired_diff(records, model_a, model_b, value="reward", n=10000, seed=0)
        -> dict(diff, low, high, p, n_tasks)
    stats.holm(pvalues) -> list
    stats.mcnemar_exact(b, c) -> p
    stats.wilson(k, n) -> (low, high)

Added to that, without changing it:

- ``by`` says what an "arm" is. The default is ``"model"``. ``by="setup"`` compares setups, and
  ``by=("model", "setup")`` compares each pair of the two. The names given as ``model``,
  ``model_a`` and ``model_b`` are then values of that field (or tuples of values).
- ``value`` is ``"reward"``, another field (``"cost_usd"``, ``"wall_s"``), a dotted path
  (``"tokens.output"``), a key of ``scores`` or ``extra``, or a function of the record.
- A run whose value is None is left out. An eval that wants a failed run to count as 0 has to
  write 0.

Records can be ``RunRecord`` objects, or dicts with the same keys.

The exact tests (:func:`mcnemar_exact`, :func:`fisher_exact`, :func:`wilson`, :func:`holm`,
:func:`cohen_kappa`) use only the standard library. The resampling functions need numpy.
"""
from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:  # numpy is an optional extra of the package; only the resampling functions need it
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

By = Union[str, Sequence[str], Callable[[Any], Any]]
Value = Union[str, Callable[[Any], Any]]

#: With this many tasks or fewer that differ, the sign-flip test goes through every pattern of
#: signs and the p-value is exact. Above it, patterns are drawn at random.
EXACT_FLIP_TASKS = 20


# ---------------------------------------------------------------------------------------------
# Reading values out of records
# ---------------------------------------------------------------------------------------------

_MISSING = object()


def _get(rec: Any, name: str) -> Any:
    """A field of a record, which is a dict or an object. A method of the object is not a field."""
    if isinstance(rec, dict):
        return rec.get(name, _MISSING)
    found = getattr(rec, name, _MISSING)
    return _MISSING if callable(found) else found


def _descend(found: Any, path: str) -> Any:
    while path:
        if not isinstance(found, dict):
            return _MISSING
        first, _, path = path.partition(".")
        found = found.get(first, _MISSING)
    return found


def _lookup(rec: Any, name: str) -> Any:
    first, _, rest = name.partition(".")
    found = _get(rec, first)
    if found is not _MISSING:
        return _descend(found, rest)
    for holder in ("scores", "extra"):
        inside = _get(rec, holder)
        if isinstance(inside, dict):
            if name in inside:
                return inside[name]
            if first in inside:
                found = _descend(inside[first], rest)
                if found is not _MISSING:
                    return found
    return _MISSING


def value_of(rec: Any, value: Value = "reward") -> Optional[float]:
    """The number that ``value`` names in one record, or None if the record has none.

    A name is looked up as a field of the record first, then in ``scores``, then in ``extra``.
    ``"tokens.output"`` reads a key inside a dict field. True and False count as 1 and 0.
    """
    found = value(rec) if callable(value) else _lookup(rec, value)
    if found is None or found is _MISSING:
        return None
    if isinstance(found, bool):
        return 1.0 if found else 0.0
    if not isinstance(found, (int, float)):
        raise TypeError(f"value {value!r} is not a number in this record: {found!r}")
    return None if math.isnan(found) else float(found)


def arm_of(rec: Any, by: By = "model") -> Any:
    """What a record is compared as: one field, a tuple of fields, or what a function returns."""
    if callable(by):
        return by(rec)
    if isinstance(by, str):
        found = _get(rec, by)
        return None if found is _MISSING else found
    return tuple(None if _get(rec, name) is _MISSING else _get(rec, name) for name in by)


def task_values(records: Iterable[Any], value: Value = "reward", by: By = "model") -> Dict[Any, Dict[str, List[float]]]:
    """``{arm: {task_id: [value of each run]}}``, the runs in the order of their ``repeat``."""
    found: Dict[Any, Dict[str, List[Tuple[int, int, float]]]] = {}
    for position, rec in enumerate(records):
        x = value_of(rec, value)
        if x is None:
            continue
        repeat = _get(rec, "repeat")
        repeat = 0 if repeat is _MISSING or repeat is None else repeat
        task = _get(rec, "task_id")
        if task is _MISSING:
            raise ValueError(f"a record has no task_id: {rec!r}")
        found.setdefault(arm_of(rec, by), {}).setdefault(task, []).append((repeat, position, x))
    return {arm: {task: [x for _, _, x in sorted(runs)] for task, runs in tasks.items()} for arm, tasks in found.items()}


def task_means(records: Iterable[Any], value: Value = "reward", by: By = "model") -> Dict[Any, Dict[str, float]]:
    """``{model: {task_id: mean over repeats}}``."""
    return {arm: {task: math.fsum(runs) / len(runs) for task, runs in tasks.items()}
            for arm, tasks in task_values(records, value, by).items()}


# ---------------------------------------------------------------------------------------------
# Exact tests and intervals (standard library only)
# ---------------------------------------------------------------------------------------------

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test for two methods scored on the same items.

    ``b`` is the number of items only the first method got right and ``c`` the number only the
    second got right. Items both got right or both got wrong carry no information and are not
    counted. Under no difference each of the ``b + c`` items is a fair coin, so the p-value is the
    chance of a split at least this uneven: twice the lower tail of Binomial(b + c, 1/2), at most 1.

    Example: 6 against 1 gives 2 * (1 + 7) / 2**7 = 0.125.
    """
    if b < 0 or c < 0 or int(b) != b or int(c) != c:
        raise ValueError(f"b and c are counts of 0 or more, got {b!r} and {c!r}")
    b, c = int(b), int(c)
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test for ``k1`` of ``n1`` against ``k2`` of ``n2`` (unpaired).

    The p-value is the total chance of every table that is no more likely than the one seen,
    with the totals held fixed. Example: 25 of 30 against 28 of 30 gives 0.42.
    """
    for k, n in ((k1, n1), (k2, n2)):
        if not 0 <= k <= n:
            raise ValueError(f"need 0 <= k <= n, got {k} of {n}")
    total = k1 + k2
    denominator = math.comb(n1 + n2, total)

    def chance(x: int) -> float:
        return math.comb(n1, x) * math.comb(n2, total - x) / denominator

    seen = chance(k1)
    return min(1.0, math.fsum(p for p in map(chance, range(max(0, total - n2), min(total, n1) + 1))
                              if p <= seen * (1 + 1e-9)))


def _z(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level!r}")
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson(k: int, n: int, level: float = 0.95) -> Tuple[float, float]:
    """The Wilson score interval for a rate of ``k`` out of ``n``.

    It stays inside 0 to 1 and behaves well for small ``n`` and for rates near 0 or 1, which the
    plain "plus or minus two standard errors" interval does not. With ``n = 0`` it is (0, 1).
    """
    if n < 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got {k} of {n}")
    if n == 0:
        return 0.0, 1.0
    z = _z(level)
    p = k / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # at k = 0 and k = n the interval ends exactly at 0 and 1; rounding must not push it past them
    low = 0.0 if k == 0 else max(0.0, middle - half)
    high = 1.0 if k == n else min(1.0, middle + half)
    return low, high


def holm(pvalues: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm's step-down correction for several tests, returned in the order given.

    The smallest of ``m`` p-values is multiplied by ``m``, the next by ``m - 1`` and so on, and
    each adjusted value is at least as large as the one before it and at most 1. A test whose
    adjusted p-value is under 0.05 holds at the 0.05 level over the whole family.
    A None (a test that could not be run) stays None and is not counted in ``m``.
    """
    order = sorted((i for i, p in enumerate(pvalues) if p is not None), key=lambda i: pvalues[i])
    out: List[Optional[float]] = [None] * len(pvalues)
    running = 0.0
    for place, i in enumerate(order):
        p = pvalues[i]
        if not 0 <= p <= 1:
            raise ValueError(f"p-values are between 0 and 1, got {p!r}")
        running = max(running, min(1.0, (len(order) - place) * p))
        out[i] = running
    return out


def cohen_kappa(first: Sequence[Any], second: Sequence[Any], weights: Optional[str] = None,
                categories: Optional[Sequence[Any]] = None) -> float:
    """Agreement of two readers on the same items, beyond what chance would give.

    1 is full agreement and 0 is what two readers with these habits would reach by chance.
    ``weights="linear"`` or ``"quadratic"`` counts a near miss on an ordered scale (0, 1, 2) as
    partly right. ``categories`` gives the scale in order; by default it is the sorted values seen.
    If both readers gave every item the same single grade, the result is 1.
    """
    if len(first) != len(second):
        raise ValueError("the two readers must have judged the same items")
    if not first:
        return float("nan")
    cats = list(categories) if categories is not None else sorted(set(first) | set(second))
    place = {c: i for i, c in enumerate(cats)}
    k, n = len(cats), len(first)
    table = [[0] * k for _ in range(k)]
    for a, b in zip(first, second):
        table[place[a]][place[b]] += 1
    rows = [sum(r) / n for r in table]
    cols = [sum(table[i][j] for i in range(k)) / n for j in range(k)]

    def cost(i: int, j: int) -> float:
        if weights is None:
            return 0.0 if i == j else 1.0
        if k == 1:
            return 0.0
        d = abs(i - j) / (k - 1)
        if weights == "linear":
            return d
        if weights == "quadratic":
            return d * d
        raise ValueError(f"weights is None, 'linear' or 'quadratic', got {weights!r}")

    seen = math.fsum(cost(i, j) * table[i][j] / n for i in range(k) for j in range(k))
    by_chance = math.fsum(cost(i, j) * rows[i] * cols[j] for i in range(k) for j in range(k))
    if by_chance == 0:
        return 1.0
    return 1.0 - seen / by_chance


# ---------------------------------------------------------------------------------------------
# Resampling (numpy)
# ---------------------------------------------------------------------------------------------

def _need_numpy() -> None:
    if np is None:
        raise ImportError("this function needs numpy: pip install numpy (or the package's 'stats' extra)")


def _tail(level: float) -> Tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level!r}")
    return 50 * (1 - level), 50 * (1 + level)


def _matrix(per_task: Sequence[Sequence[float]]):
    """Runs as a tasks-by-runs array padded with zeros, and the number of runs of each task."""
    counts = np.array([len(runs) for runs in per_task], dtype=np.int64)
    values = np.zeros((len(per_task), int(counts.max())), dtype=np.float64)
    for row, runs in zip(values, per_task):
        row[:len(runs)] = runs
    return values, counts


def _resampled_means(values, counts, picked, rng):
    """For task indices ``picked`` (draws by slots), the mean of each task's runs drawn again with replacement."""
    most = values.shape[1]
    if most == 1:
        return values[picked, 0]
    c = counts[picked]
    run = np.minimum((rng.random(picked.shape + (most,)) * c[..., None]).astype(np.int64), c[..., None] - 1)
    used = np.arange(most) < c[..., None]
    return (values[picked[..., None], run] * used).sum(axis=-1) / c


def _bootstrap(per_task_by_arm: Sequence[Sequence[Sequence[float]]], n: int, seed: int):
    """``n`` bootstrap means for each arm over the same redrawn tasks: an array of arms by ``n``.

    Tasks are drawn with replacement, the same draw for every arm, and then each arm's runs within
    a drawn task are drawn with replacement, apart for each arm.
    """
    _need_numpy()
    rng = np.random.default_rng(seed)
    packed = [_matrix(per_task) for per_task in per_task_by_arm]
    tasks = len(per_task_by_arm[0])
    out = np.empty((len(packed), n), dtype=np.float64)
    widest = max(v.shape[1] for v, _ in packed)
    step = max(1, int(4_000_000 // max(1, tasks * widest)))
    for start in range(0, n, step):
        stop = min(n, start + step)
        picked = rng.integers(0, tasks, size=(stop - start, tasks))
        for a, (values, counts) in enumerate(packed):
            out[a, start:stop] = _resampled_means(values, counts, picked, rng).mean(axis=1)
    return out


def bootstrap_mean(records: Iterable[Any], model: Any, value: Value = "reward", n: int = 10000, seed: int = 0,
                   by: By = "model", level: float = 0.95) -> Tuple[float, float, float]:
    """A model's mean over tasks, with a bootstrap interval: ``(mean, low, high)``.

    Each of the ``n`` resamples draws tasks with replacement and then, inside each drawn task,
    draws that task's runs with replacement. So the interval covers both which tasks were picked
    and the run-to-run noise. The ends are percentiles of the resampled means.
    """
    tasks = task_values(records, value, by).get(model)
    if not tasks:
        raise ValueError(f"no records with a value for {value!r} where {by!r} is {model!r}")
    per_task = [tasks[t] for t in sorted(tasks, key=str)]
    mean = math.fsum(math.fsum(runs) / len(runs) for runs in per_task) / len(per_task)
    low, high = np.percentile(_bootstrap([per_task], n, seed)[0], _tail(level))
    return mean, float(low), float(high)


def sign_flip(diffs: Sequence[float], n: int = 10000, seed: int = 0) -> float:
    """Two-sided sign-flip (permutation) test that paired differences average zero.

    If two models were the same, each task's difference could as well have had the other sign.
    The p-value is the share of sign patterns whose mean is at least as far from zero as the one
    seen. With up to ``EXACT_FLIP_TASKS`` non-zero differences every pattern is counted and the
    p-value is exact. With more, ``n`` random patterns are drawn and the p-value is
    ``(1 + count) / (n + 1)``. On 0 or 1 outcomes with one run each, the exact form is the same
    test as :func:`mcnemar_exact`.
    """
    _need_numpy()
    d = np.asarray([x for x in diffs if x != 0], dtype=np.float64)
    if d.size == 0:
        return 1.0
    seen = abs(d.sum())
    edge = seen * (1 - 1e-12) - 1e-12
    if d.size <= EXACT_FLIP_TASKS:
        sums = np.zeros(1)
        for x in d:
            sums = np.concatenate((sums + x, sums - x))
        return float(np.mean(np.abs(sums) >= edge))
    rng = np.random.default_rng(seed)
    count = 0
    step = max(1, int(4_000_000 // d.size))
    for start in range(0, n, step):
        signs = rng.integers(0, 2, size=(min(step, n - start), d.size), dtype=np.int8) * 2 - 1
        count += int(np.sum(np.abs(signs @ d) >= edge))
    return (1 + count) / (n + 1)


def _paired(records: Iterable[Any], a: Any, b: Any, value: Value, by: By):
    values = task_values(records, value, by)
    ta, tb = values.get(a, {}), values.get(b, {})
    common = sorted(set(ta) & set(tb), key=str)
    return common, [ta[t] for t in common], [tb[t] for t in common]


def paired_diff(records: Iterable[Any], model_a: Any, model_b: Any, value: Value = "reward", n: int = 10000,
                seed: int = 0, by: By = "model", level: float = 0.95) -> Dict[str, Any]:
    """Model A minus model B on the tasks both ran.

    Returns a dict with:

    - ``diff``: the mean over tasks of (A's task mean minus B's task mean)
    - ``low``, ``high``: a bootstrap interval for it. Tasks are redrawn as pairs, so a hard task is
      hard for both, and each model's runs are redrawn inside each task.
    - ``p``: the two-sided :func:`sign_flip` p-value on the per-task differences
    - ``n_tasks``: the number of tasks both ran
    - ``mean_a``, ``mean_b``: each model's mean on those tasks
    - ``a_higher``, ``b_higher``, ``ties``: how many tasks went each way

    With no task in common the numbers are NaN and ``n_tasks`` is 0.
    """
    _need_numpy()
    common, runs_a, runs_b = _paired(records, model_a, model_b, value, by)
    if not common:
        nan = float("nan")
        return dict(diff=nan, low=nan, high=nan, p=nan, n_tasks=0, mean_a=nan, mean_b=nan, a_higher=0, b_higher=0, ties=0)
    means_a = [math.fsum(r) / len(r) for r in runs_a]
    means_b = [math.fsum(r) / len(r) for r in runs_b]
    d = [x - y for x, y in zip(means_a, means_b)]
    boot = _bootstrap([runs_a, runs_b], n, seed)
    low, high = np.percentile(boot[0] - boot[1], _tail(level))
    return dict(diff=math.fsum(d) / len(d), low=float(low), high=float(high), p=sign_flip(d, n, seed),
                n_tasks=len(common), mean_a=math.fsum(means_a) / len(common), mean_b=math.fsum(means_b) / len(common),
                a_higher=sum(x > 0 for x in d), b_higher=sum(x < 0 for x in d), ties=sum(x == 0 for x in d))


def paired_ratio(records: Iterable[Any], model_a: Any, model_b: Any, value: Value = "cost_usd", n: int = 10000,
                 seed: int = 0, by: By = "model", level: float = 0.95) -> Dict[str, Any]:
    """A's cost, tokens or time as a multiple of B's, on the tasks both ran.

    Such numbers are skewed, so they are compared on a log scale: ``ratio`` is the geometric mean
    over tasks of (A's mean on the task divided by B's), with a bootstrap interval ``low`` to
    ``high`` and a sign-flip ``p`` for "the ratio is 1". A task where either mean is not above
    zero cannot be put on a log scale. It is left out and counted in ``dropped``.
    """
    _need_numpy()
    common, runs_a, runs_b = _paired(records, model_a, model_b, value, by)
    keep = [i for i in range(len(common)) if math.fsum(runs_a[i]) > 0 and math.fsum(runs_b[i]) > 0]
    dropped = len(common) - len(keep)
    if not keep:
        nan = float("nan")
        return dict(ratio=nan, low=nan, high=nan, p=nan, n_tasks=0, dropped=dropped)
    runs_a, runs_b = [runs_a[i] for i in keep], [runs_b[i] for i in keep]
    logs = [math.log(math.fsum(x) / len(x)) - math.log(math.fsum(y) / len(y)) for x, y in zip(runs_a, runs_b)]
    rng = np.random.default_rng(seed)
    (va, ca), (vb, cb) = _matrix(runs_a), _matrix(runs_b)
    picked = rng.integers(0, len(keep), size=(n, len(keep)))
    ma, mb = _resampled_means(va, ca, picked, rng), _resampled_means(vb, cb, picked, rng)
    with np.errstate(divide="ignore", invalid="ignore"):
        # a task whose redrawn runs are all zero has no log; it is skipped in that resample
        boot = np.nanmean(np.where((ma > 0) & (mb > 0), np.log(ma) - np.log(mb), np.nan), axis=1)
    low, high = np.nanpercentile(boot, _tail(level))
    return dict(ratio=math.exp(math.fsum(logs) / len(logs)), low=float(math.exp(low)), high=float(math.exp(high)),
                p=sign_flip(logs, n, seed), n_tasks=len(keep), dropped=dropped)


def mcnemar(records: Iterable[Any], model_a: Any, model_b: Any, value: Value = "reward", by: By = "model") -> Dict[str, Any]:
    """The exact McNemar test read straight from records, for a 0 or 1 outcome with one run per task.

    Returns ``only_a``, ``only_b``, ``both``, ``neither``, ``n_tasks`` and ``p``. If a task's mean
    is neither 0 nor 1 (repeated runs that disagree, or a graded score) this is the wrong test and
    a ValueError says so: use :func:`paired_diff`.
    """
    means = task_means(records, value, by)
    ta, tb = means.get(model_a, {}), means.get(model_b, {})
    common = sorted(set(ta) & set(tb), key=str)
    for t in common:
        for x in (ta[t], tb[t]):
            if x not in (0.0, 1.0):
                raise ValueError(f"task {t!r} has a score of {x}, not 0 or 1; use paired_diff for such scores")
    only_a = sum(ta[t] == 1 and tb[t] == 0 for t in common)
    only_b = sum(ta[t] == 0 and tb[t] == 1 for t in common)
    both = sum(ta[t] == 1 and tb[t] == 1 for t in common)
    return dict(only_a=only_a, only_b=only_b, both=both, neither=len(common) - only_a - only_b - both,
                n_tasks=len(common), p=mcnemar_exact(only_a, only_b))


def rerun_spread(records: Iterable[Any], value: Value = "reward", by: By = "model") -> Dict[Any, Dict[str, Any]]:
    """How much a model's score moves between runs of the same tasks. One dict per arm:

    - ``tasks``: tasks with at least one run. ``tasks_repeated``: tasks with two or more.
    - ``repeats``: the largest number of runs any task has.
    - ``run_totals``: for run 1, run 2, ... the total over the tasks that have every run
      (``tasks_complete`` of them). This is "the same benchmark, run again".
    - ``mixed``, ``mixed_share``: repeated tasks whose runs did not all give the same value.
    - ``flip_rate``: the chance that two runs of the same task differ, averaged over repeated tasks.
    - ``sd_within``: the pooled standard deviation of runs within a task.

    With no repeated task the shares are NaN.
    """
    out: Dict[Any, Dict[str, Any]] = {}
    for arm, tasks in task_values(records, value, by).items():
        repeated = {t: runs for t, runs in tasks.items() if len(runs) >= 2}
        most = max(len(runs) for runs in tasks.values())
        complete = [runs for runs in tasks.values() if len(runs) == most]
        mixed = sum(1 for runs in repeated.values() if max(runs) != min(runs))
        flips = []
        squares, freedom = 0.0, 0
        for runs in repeated.values():
            pairs = list(combinations(runs, 2))
            flips.append(sum(x != y for x, y in pairs) / len(pairs))
            mean = math.fsum(runs) / len(runs)
            squares += math.fsum((x - mean) ** 2 for x in runs)
            freedom += len(runs) - 1
        nan = float("nan")
        out[arm] = dict(
            tasks=len(tasks), tasks_repeated=len(repeated), repeats=most, tasks_complete=len(complete),
            run_totals=[math.fsum(runs[r] for runs in complete) for r in range(most)],
            mixed=mixed, mixed_share=mixed / len(repeated) if repeated else nan,
            flip_rate=math.fsum(flips) / len(flips) if flips else nan,
            sd_within=math.sqrt(squares / freedom) if freedom else nan)
    return out
