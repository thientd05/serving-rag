"""Round-1.5 verdicts (reports/quality_accept.md §3i, pre-registered 2026-10-30 before any r15 measurement).

  .venv/bin/python bench/r15_table.py            # results/quality_r15 + LLM-judge verdicts (results/judge/out)

Data: musique_r15 + wikimqa_r15 (bench/data_r15.py), every config of bench/run_r15.sh, one machine, one job.
Correct = LLM-judge verdict (rubric v2, §3e blind 3-panel re-judge of deciding answers, §3g consistency rule).
Statistics: paired bootstrap over questions, 5 000 resamples, seeds 0-4, median of the seed results (numpy version
of bench/accept_table.stats: same estimator, percentile index 4750 / 250 of the sorted resamples).
  drop      = (acc_full - acc_cfg) / acc_full vs the reference full run (batch 1, REF)
  m_full    = mean one-sided 95 % upper bound of drop over the 3 pairs of the 3 full runs (b1, b4-shuf1, b8-shuf2)
  M         = 1 % + m_full
  class     PASS: upper95 <= M; FAIL: lower95 > M; else INCONCLUSIVE   (non-inferiority reading, Piaggio et al. 2012)
Selection for round 2 (docs/decisions.md 2026-10-30, replaces the k = 3 rule of the same day; full always enters):
  only the top-1 by worst-case damage (smallest upper95; ties: smaller drop, then name), whatever its class; flagged
  "below the desired threshold" if not PASS. Printed for information only, not used to select: S = configs not shown
  worse than any other config (for every other j, the one-sided upper bound of (acc_i - acc_j) at level
  1 - 0.05 / (m - 1), Bonferroni over the m - 1 rivals, is >= 0) -- the subset that contains the best (Gupta,
  Technometrics 7:225-245, 1965; Hsu, Ann. Statist. 12:1136-1144, 1984); |S| > 1 means the top-1 is not
  statistically separated from the other members of S.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows, judge_verdicts, _judge_key  # noqa: E402

DS = ("musique_r15", "wikimqa_r15")
EXP = "quality_r15"
REF = "full_sep-sA"
FULLS = (REF, "full_sep-sA-b4-shuf1", "full_sep-sA-b8-shuf2")
N_BOOT, SEEDS, ALPHA = 5000, range(5), 0.05


def load(exp=EXP):
    by = {}
    for r in rows(exp):
        if r["ds"] in DS:
            by.setdefault(r["_key"].rsplit("-" + r["ds"], 1)[0], {})[r["id"]] = r
    return by


def correct_matrix(by, tags, V):
    """(question ids, 0/1 matrix tags x questions) over the questions every tag answered."""
    ids = sorted(set.intersection(*(set(by[t]) for t in tags)))
    miss = [(t, i) for t in tags for i in ids if _judge_key(i, by[t][i]["output"]) not in V]
    if miss:
        sys.exit(f"{len(miss)} unjudged answers (first {miss[0]}): run the judge first")
    return ids, np.array([[V[_judge_key(i, by[t][i]["output"])] for i in ids] for t in tags], dtype=np.int32)


def boot_sums(c, seed):
    """Per-resample correct counts, shape (N_BOOT, rows of c)."""
    rng = np.random.default_rng(seed)
    n = c.shape[1]
    out = np.empty((N_BOOT, c.shape[0]), dtype=np.int64)
    for b0 in range(0, N_BOOT, 250):
        idx = rng.integers(0, n, (min(250, N_BOOT - b0), n))
        out[b0:b0 + idx.shape[0]] = c[:, idx].sum(axis=2).T
    return out


def drop_bounds(full, cfg):
    """(drop, lower95, upper95) of (acc_full - acc_cfg) / acc_full, one-sided 95 % each, median over seeds."""
    c = np.stack([full, cfg])
    lo, up = [], []
    for s in SEEDS:
        bs = boot_sums(c, s)
        d = np.sort((bs[:, 0] - bs[:, 1]) / bs[:, 0])
        lo.append(d[int(0.05 * N_BOOT)])
        up.append(d[int(0.95 * N_BOOT)])
    return (full.sum() - cfg.sum()) / full.sum(), float(np.median(lo)), float(np.median(up))


def best_subset(c, names):
    """Names i such that, for every j != i, the Bonferroni one-sided upper bound of acc_i - acc_j is >= 0."""
    m = len(names)
    q = 1 - ALPHA / max(1, m - 1)
    ups = []
    for s in SEEDS:
        bs = boot_sums(c, s) / c.shape[1]
        diff = bs[:, :, None] - bs[:, None, :]             # resample x i x j: acc_i - acc_j
        ups.append(np.quantile(diff, q, axis=0))
    up = np.median(np.stack(ups), axis=0)
    return {names[i] for i in range(m) if all(up[i, j] >= 0 for j in range(m) if j != i)}


def main():
    V = judge_verdicts()
    by = load()
    if not all(t in by for t in FULLS):
        sys.exit(f"missing full runs: {[t for t in FULLS if t not in by]}")
    cfgs = sorted(t for t in by if t not in FULLS)
    ids, c = correct_matrix(by, list(FULLS) + cfgs, V)
    print(f"# {len(ids)} questions answered by all {len(FULLS) + len(cfgs)} runs; full accuracy "
          + ", ".join(f"{t} {c[i].mean():.3f}" for i, t in enumerate(FULLS)))
    pairs = [(0, 1), (0, 2), (1, 2)]
    nf = [drop_bounds(c[a], c[b])[2] for a, b in pairs]
    mf = float(np.mean(nf))
    M = 0.01 + mf
    print("# m_full pairs: " + ", ".join(f"{FULLS[a]} vs {FULLS[b]} {100*u:.2f}%" for (a, b), u in zip(pairs, nf)))
    print(f"# m_full = {100*mf:.2f}%  =>  M = 1% + m_full = {100*M:.2f}%")
    res = {}
    for j, t in enumerate(cfgs):
        d, lo, up = drop_bounds(c[0], c[3 + j])
        lost = int(((c[0] == 1) & (c[3 + j] == 0)).sum())
        gained = int(((c[0] == 0) & (c[3 + j] == 1)).sum())
        cls = "PASS" if up <= M else "FAIL" if lo > M else "INCONCLUSIVE"
        res[t] = dict(d=d, lo=lo, up=up, lost=lost, gained=gained, cls=cls)
    print(f"{'config':52s} {'drop':>6s} {'lower95':>8s} {'upper95':>8s} {'worst':>6s} {'lost/gained':>11s}  class")
    for t in sorted(cfgs, key=lambda t: res[t]["up"]):
        r = res[t]
        print(f"{t:52s} {100*r['d']:+6.2f} {100*r['lo']:+8.2f} {100*r['up']:+8.2f} {100*(r['up']-mf):+6.2f} "
              f"{r['lost']:5d}/{r['gained']:<5d}  {r['cls']}")
    top, S = select(res, cfgs, c[3:])
    print(f"# subset containing the best (Bonferroni, level {1 - ALPHA / max(1, len(cfgs) - 1):.4f}, information only): "
          f"{sorted(S)}")
    flag = "" if res[top]["cls"] == "PASS" else " (below the desired threshold)"
    print(f"# round 2: full + top-1 {top}{flag}")


def select(res, cfgs, c):
    """(top-1 config, subset S) per the round-2 rule of the module docstring; c = correct matrix of cfgs (same
    order)."""
    top = min(cfgs, key=lambda t: (res[t]["up"], res[t]["d"], t))
    return top, best_subset(c, cfgs)

if __name__ == "__main__":
    main()
