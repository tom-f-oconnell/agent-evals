"""How many tasks and runs does a comparison need? Power for paired designs with repeated runs.

"Power" is the chance that a test at the 0.05 level shows a difference that is really there.
Four questions are answered here:

- :func:`mcnemar_power`: two methods scored right or wrong on the same items, one run each
  (for example two search rankings on the same questions). Computed exactly, no simulation.
- :func:`paired_power`: two models on the same tasks, each task run several times, tested with
  the sign-flip test of ``stats.paired_diff``. Simulated.
- :func:`ratio_power`: is one setup cheaper than another (tokens, dollars, seconds)? Simulated.
- :func:`rerun_noise`: how far apart do two runs of the same model on the same tasks land?

The simulations use numpy. From a shell::

    python -m evalkit.power mcnemar --n 15 36 51 --only-a 0.40 --only-b 0.07
    python -m evalkit.power paired --tasks 20 25 30 --repeats 1 3 --rates 0.90 0.75 --task-sd 2
    python -m evalkit.power ratio --tasks 36 72 --ratio 0.8 --log-sd 0.5
    python -m evalkit.power rerun --tasks 30 --rate 0.83 --task-sd 2
"""
from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Sequence

try:  # numpy is an optional extra of the package; only the simulations need it
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from evalkit import stats


# ---------------------------------------------------------------------------------------------
# Exact McNemar: no simulation needed
# ---------------------------------------------------------------------------------------------

def _log_binomial(n: int, k: int, p: float) -> float:
    if p <= 0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def _largest_rejected_split(m: int, alpha: float) -> int:
    """With m items that only one method got right, the largest count for the losing side at which
    the exact McNemar test still rejects, or -1 if no split of m does."""
    best = -1
    for k in range(m // 2 + 1):
        if stats.mcnemar_exact(k, m - k) < alpha:
            best = k
        else:
            break
    return best


def mcnemar_power(n: int, only_a: float, only_b: float, alpha: float = 0.05) -> float:
    """The chance that the exact McNemar test rejects at ``alpha`` with ``n`` items.

    ``only_a`` is the chance that only method A gets an item right, and ``only_b`` the chance that
    only B does. Items both or neither get right do not enter the test. The answer is exact: it
    adds up the chance of every outcome in which the test rejects.

    With ``only_a == only_b`` this is the chance of a false alarm, which for an exact test is below
    ``alpha``, often well below.
    """
    if n < 0 or only_a < 0 or only_b < 0 or only_a + only_b > 1 + 1e-12:
        raise ValueError("need n >= 0, and two chances of 0 or more that add up to at most 1")
    either = only_a + only_b
    if either == 0 or n == 0:
        return 0.0
    share = only_a / either
    total = 0.0
    for m in range(1, n + 1):
        k = _largest_rejected_split(m, alpha)
        if k < 0:
            continue
        chance_m = math.exp(_log_binomial(n, m, either))
        if chance_m == 0.0:
            continue
        # A's count among the m is Binomial(m, share); the test rejects when either side has k or fewer
        low = math.fsum(math.exp(_log_binomial(m, j, share)) for j in range(k + 1))
        high = math.fsum(math.exp(_log_binomial(m, m - j, share)) for j in range(k + 1))
        total += chance_m * (low + high)
    return min(1.0, total)


def mcnemar_items_needed(only_a: float, only_b: float, power: float = 0.8, alpha: float = 0.05,
                         limit: int = 2000, hold: int = 10) -> Optional[int]:
    """The smallest number of items from which the power is at least ``power``.

    The power of an exact test does not rise smoothly with the number of items. It can dip a
    little when one more item is added, so the answer is the first count from which the power
    stays at or above the target for the next ``hold`` counts too. None if ``limit`` is not enough.
    """
    run_start = None
    for n in range(1, limit + hold + 1):
        if mcnemar_power(n, only_a, only_b, alpha) >= power:
            run_start = n if run_start is None else run_start
            if n - run_start >= hold:
                return run_start if run_start <= limit else None
        else:
            run_start = None
    return None


# ---------------------------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------------------------

def _need_numpy() -> None:
    if np is None:
        raise ImportError("the simulations need numpy: pip install numpy (or the package's 'stats' extra)")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ability_for(rate: float, spread: float) -> float:
    """The ability (on the logit scale) at which a model passes ``rate`` of all tasks on average,
    when task difficulty is normal with standard deviation ``spread`` on that scale."""
    if not 0 < rate < 1:
        raise ValueError(f"a pass rate must be between 0 and 1, got {rate!r}")
    z = np.linspace(-8.0, 8.0, 8001)
    w = np.exp(-0.5 * z * z)
    w /= w.sum()
    low, high = -40.0, 40.0
    for _ in range(80):
        middle = (low + high) / 2
        if float((_sigmoid(middle - spread * z) * w).sum()) < rate:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _flip_pvalues(d, flips: int, rng):
    """Two-sided sign-flip p-values for each row of ``d`` (experiments by tasks), all rows tested
    against the same ``flips`` random sign patterns."""
    tasks = d.shape[1]
    signs = rng.integers(0, 2, size=(flips, tasks)).astype(np.float64) * 2 - 1
    seen = np.abs(d.sum(axis=1))
    out = np.empty(d.shape[0])
    step = max(1, int(4_000_000 // flips))
    for start in range(0, d.shape[0], step):
        part = d[start:start + step]
        null = np.abs(part @ signs.T)
        out[start:start + step] = (1 + (null >= seen[start:start + step, None] * (1 - 1e-12) - 1e-12).sum(axis=1)) / (flips + 1)
    return out


def paired_power(tasks: int, repeats: int, rate_a: float, rate_b: float, task_sd: float = 1.0,
                 model_task_sd: float = 0.0, alpha: float = 0.05, sims: int = 2000, flips: int = 1000,
                 seed: int = 0) -> Dict[str, float]:
    """The chance of showing that model A and model B differ, for pass or fail tasks.

    The model of the world: each task has a difficulty, normal with standard deviation ``task_sd``
    on the logit scale and shared by both models, so a hard task is hard for both.
    ``model_task_sd`` adds a part of the difficulty that each model has to itself (a task that
    happens to suit one model). A model passes any one run of a task with the chance that its
    ability and the task's difficulty give, and ``rate_a`` and ``rate_b`` are the average pass
    rates over tasks. Every model runs every task ``repeats`` times.

    The test is the one ``stats.paired_diff`` reports: a two-sided sign-flip test on the per-task
    differences of mean pass rates, here with ``flips`` random sign patterns.

    Returns ``power`` (the share of ``sims`` simulated experiments with p below ``alpha``),
    ``se`` (the simulation's own standard error of that share), ``mean_diff`` (the average
    observed difference) and ``sd_diff`` (how much the observed difference varies between
    experiments, so about two of these is the half width of an interval).
    """
    _need_numpy()
    if tasks < 1 or repeats < 1:
        raise ValueError("need at least one task and one run")
    rng = np.random.default_rng(seed)
    spread = math.hypot(task_sd, model_task_sd)
    ability_a, ability_b = ability_for(rate_a, spread), ability_for(rate_b, spread)
    shared = rng.normal(0.0, task_sd, size=(sims, tasks)) if task_sd else np.zeros((sims, tasks))

    def passed(ability: float):
        own = rng.normal(0.0, model_task_sd, size=(sims, tasks)) if model_task_sd else 0.0
        return rng.binomial(repeats, _sigmoid(ability - shared - own)) / repeats

    d = passed(ability_a) - passed(ability_b)
    power = float(np.mean(_flip_pvalues(d, flips, rng) < alpha))
    means = d.mean(axis=1)
    return dict(power=power, se=math.sqrt(max(power * (1 - power), 0.0) / sims), mean_diff=float(means.mean()),
                sd_diff=float(means.std()))


def ratio_power(tasks: int, ratio: float, log_sd: float, alpha: float = 0.05, sims: int = 2000, flips: int = 1000,
                seed: int = 0) -> Dict[str, float]:
    """The chance of showing that one setup uses a different amount (tokens, dollars, seconds).

    Per task, the log of (A's amount divided by B's) is taken as normal with mean ``log(ratio)``
    and standard deviation ``log_sd``. A ``ratio`` of 0.8 is a 20 percent saving. The test is the
    sign-flip test of ``stats.paired_ratio``. Returns ``power`` and ``se`` as :func:`paired_power`.
    """
    _need_numpy()
    if ratio <= 0 or log_sd < 0 or tasks < 1:
        raise ValueError("need a ratio above 0, a standard deviation of 0 or more and at least one task")
    rng = np.random.default_rng(seed)
    d = rng.normal(math.log(ratio), log_sd, size=(sims, tasks))
    power = float(np.mean(_flip_pvalues(d, flips, rng) < alpha))
    return dict(power=power, se=math.sqrt(max(power * (1 - power), 0.0) / sims))


def rerun_noise(tasks: int, rate: float, task_sd: float = 1.0, sims: int = 4000, seed: int = 0) -> Dict[str, object]:
    """How far apart two runs of the same model on the same tasks land, with nothing changed.

    Returns ``sd_total`` (the standard deviation of the number of tasks passed between reruns)
    and ``differ_by`` (for 1, 2, 3 and 4 tasks, the chance that two reruns differ by at least
    that many). A gap between two models that is no larger than this is not evidence.
    """
    _need_numpy()
    rng = np.random.default_rng(seed)
    chance = _sigmoid(ability_for(rate, task_sd) - rng.normal(0.0, task_sd, size=(sims, tasks)))
    gap = np.abs(rng.binomial(1, chance).sum(axis=1) - rng.binomial(1, chance).sum(axis=1))
    return dict(sd_total=float(np.sqrt((chance * (1 - chance)).sum(axis=1)).mean()),
                differ_by={k: float(np.mean(gap >= k)) for k in (1, 2, 3, 4)})


def wilson_half_width(n: int, rate: float, level: float = 0.95) -> float:
    """Half the width of the Wilson interval when ``rate`` of ``n`` items are right."""
    low, high = stats.wilson(round(rate * n), n, level)
    return (high - low) / 2


# ---------------------------------------------------------------------------------------------
# Tables for a shell
# ---------------------------------------------------------------------------------------------

def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def mcnemar_table(ns: Sequence[int], only_a: float, only_b: float, alpha: float = 0.05) -> str:
    lines = [_row(["items", "power"]), "|---:|---:|"]
    lines += [_row([n, f"{mcnemar_power(n, only_a, only_b, alpha):.2f}"]) for n in ns]
    return "\n".join(lines)


def paired_table(tasks: Sequence[int], repeats: Sequence[int], rate_a: float, rate_b: float, **options) -> str:
    lines = [_row(["tasks"] + [f"{r} run{'s' if r > 1 else ''}" for r in repeats]), "|---:|" + "---:|" * len(repeats)]
    for t in tasks:
        lines.append(_row([t] + [f"{paired_power(t, r, rate_a, rate_b, **options)['power']:.2f}" for r in repeats]))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evalkit.power", description="Power of paired comparisons.")
    sub = ap.add_subparsers(dest="what", required=True)
    m = sub.add_parser("mcnemar", help="two methods, right or wrong on the same items, one run each (exact)")
    m.add_argument("--n", type=int, nargs="+", required=True, help="numbers of items")
    m.add_argument("--only-a", type=float, required=True, help="chance that only A gets an item right")
    m.add_argument("--only-b", type=float, required=True, help="chance that only B gets an item right")
    p = sub.add_parser("paired", help="two models on the same pass or fail tasks, with repeated runs (simulated)")
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--repeats", type=int, nargs="+", default=[1, 3])
    p.add_argument("--rates", type=float, nargs=2, required=True, metavar=("A", "B"), help="the two average pass rates")
    p.add_argument("--task-sd", type=float, default=1.0, help="spread of task difficulty on the logit scale (default 1)")
    p.add_argument("--model-task-sd", type=float, default=0.0, help="spread of the part each model has to itself")
    r = sub.add_parser("ratio", help="does one setup use less (tokens, dollars, seconds)? (simulated)")
    r.add_argument("--tasks", type=int, nargs="+", required=True)
    r.add_argument("--ratio", type=float, required=True, help="true ratio, for example 0.8 for a 20 percent saving")
    r.add_argument("--log-sd", type=float, required=True, help="spread of the per-task log ratio")
    n = sub.add_parser("rerun", help="how far apart two runs of one model land (simulated)")
    n.add_argument("--tasks", type=int, nargs="+", required=True)
    n.add_argument("--rate", type=float, required=True)
    n.add_argument("--task-sd", type=float, default=1.0)
    for s in (m, p, r, n):
        s.add_argument("--alpha", type=float, default=0.05)
    for s in (p, r, n):
        s.add_argument("--sims", type=int, default=2000)
        s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.what == "mcnemar":
        print(mcnemar_table(a.n, a.only_a, a.only_b, a.alpha))
    elif a.what == "paired":
        print(paired_table(a.tasks, a.repeats, a.rates[0], a.rates[1], task_sd=a.task_sd, model_task_sd=a.model_task_sd,
                           alpha=a.alpha, sims=a.sims, seed=a.seed))
    elif a.what == "ratio":
        print(_row(["tasks", "power"]) + "\n|---:|---:|")
        for t in a.tasks:
            print(_row([t, f"{ratio_power(t, a.ratio, a.log_sd, a.alpha, a.sims, seed=a.seed)['power']:.2f}"]))
    else:
        print(_row(["tasks", "SD of the total", "differ by 1 or more", "by 2 or more", "by 3 or more"]) + "\n|---:|---:|---:|---:|---:|")
        for t in a.tasks:
            out = rerun_noise(t, a.rate, a.task_sd, a.sims, a.seed)
            print(_row([t, f"{out['sd_total']:.2f}"] + [f"{out['differ_by'][k]:.2f}" for k in (1, 2, 3)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
