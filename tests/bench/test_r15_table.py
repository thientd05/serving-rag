"""Tests of bench/quality/r15_table.py: the numpy bootstrap matches a plain-Python reference of the same estimator, the
subset containing the best, and the round-2 selection rule (top-1 by worst-case damage only, whatever its class).
  .venv/bin/python -m pytest tests/bench/test_r15_table.py -q
"""
import random
import statistics

import numpy as np

from bench.quality import r15_table as rt  # noqa: E402


def ref_stats(ps):
    """Plain-Python paired bootstrap of the relative drop (acc_full - acc_cfg) / acc_full over (full, cfg) 0/1 pairs:
    5 000 resamples per seed 0-4, upper bound = sorted resamples[4750], median over the seeds."""
    ups = []
    for seed in range(5):
        random.seed(seed)
        bs = []
        for _ in range(5000):
            smp = random.choices(ps, k=len(ps))
            bf = sum(p[0] for p in smp)
            bs.append((bf - sum(p[1] for p in smp)) / bf)
        ups.append(sorted(bs)[4750])
    f, s = sum(p[0] for p in ps), sum(p[1] for p in ps)
    return dict(d=(f - s) / f, up=statistics.median(ups))


def sample(n, acc, flips, seed):
    rng = np.random.default_rng(seed)
    full = (rng.random(n) < acc).astype(np.int32)
    cfg = full.copy()
    f = rng.choice(n, flips, replace=False)
    cfg[f] = 1 - cfg[f]
    return full, cfg


def test_bootstrap_matches_reference():
    full, cfg = sample(350, 0.35, 12, 1)
    d, lo, up = rt.drop_bounds(full, cfg)
    ref = ref_stats(list(zip(full.tolist(), cfg.tolist())))
    assert abs(d - ref["d"]) < 1e-12
    assert abs(up - ref["up"]) < 0.006          # same estimator, different random streams
    assert lo < d < up


def test_best_subset_keeps_ties_drops_clear_losers():
    rng = np.random.default_rng(0)
    base = (rng.random(5000) < 0.35).astype(np.int32)
    tie = base.copy()
    tie[np.flatnonzero(base == 1)[-20:]] = 0        # 20 lost + 20 gained: same accuracy, discordant pairs
    tie[np.flatnonzero(base == 0)[-20:]] = 1
    worse = base.copy()
    ones = np.flatnonzero(base == 1)[:200]
    worse[ones] = 0                                  # 200 fewer correct answers: clearly worse
    S = rt.best_subset(np.stack([base, tie, worse]), ["a", "b", "c"])
    assert S == {"a", "b"}


def res_of(ups, cls, ds=(0, 0, 0, 0, 0)):
    return {t: {"up": u, "cls": c, "d": d} for t, u, c, d in zip("abcde", ups, cls, ds)}


def test_select_top1_only(monkeypatch):
    cfgs = list("abcde")
    c = np.zeros((5, 10), dtype=np.int32)
    monkeypatch.setattr(rt, "best_subset", lambda c, names: {"b", "e"})
    # several PASS: still only the smallest upper bound
    top, S = rt.select(res_of([3, 1, 2, 4, 5], ["PASS"] * 4 + ["FAIL"]), cfgs, c)
    assert top == "b" and S == {"b", "e"}
    # none pass: the top-1 by worst-case damage still enters
    top, _ = rt.select(res_of([5, 4, 3, 2, 1], ["FAIL"] * 5), cfgs, c)
    assert top == "e"
    # tie on upper bound: smaller drop wins
    top, _ = rt.select(res_of([1, 1, 2, 3, 4], ["PASS"] * 5, ds=(0.02, 0.01, 0, 0, 0)), cfgs, c)
    assert top == "b"
