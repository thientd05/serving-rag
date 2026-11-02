"""Relative quality drop vs full_sep-sA by LLM judge (rubric v2): (acc_full - acc_sys) / acc_full on the same questions,
paired bootstrap 95% CI (5000 resamples over questions, seed 0) and the one-sided 95% upper bound (= 95th percentile,
for a non-inferiority check against a margin). Per dataset (paper6 sets) and pooled over MuSiQue + 2Wiki.
Rows selected as in bench/sig_table.py (partial-hit rows excluded). Unjudged answers count as wrong and are reported.
Pooled rows also print lost/gained and the one-sided upper bound for bootstrap seeds 0-4 vs a 3% threshold.
  python3 bench/quality_rel.py <tag> [<tag>...]                     (2026-10-23)
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows, judge_verdicts, _judge_key  # noqa: E402

DS = ("musique_paper6", "wikimqa_paper6")
V = judge_verdicts()
by = {}
for r in rows("quality"):
    if r["ds"] in DS:
        if r.get("lmc_hit_tokens") is not None and r["prompt_tokens"] - r["lmc_hit_tokens"] > 200:
            continue
        by.setdefault(r["_key"].rsplit("-" + r["ds"], 1)[0], {}).setdefault(r["ds"], {})[r["id"]] = r


def verdict(r):
    return V.get(_judge_key(r["id"], r["output"]))


def upper95(pairs, seed):
    """One-sided 95% upper bound of the relative drop (5000 paired resamples)."""
    random.seed(seed)
    bs = []
    for _ in range(5000):
        smp = random.choices(pairs, k=len(pairs))
        bf = sum(p[0] for p in smp)
        bs.append((bf - sum(p[1] for p in smp)) / bf)
    return sorted(bs)[4750]


def line(name, pairs):
    """pairs: list of (full_ok, sys_ok) in {0, 1}."""
    n = len(pairs)
    f, s = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    random.seed(0)
    bs = []
    for _ in range(5000):
        smp = random.choices(pairs, k=n)
        bf = sum(p[0] for p in smp)
        bs.append((bf - sum(p[1] for p in smp)) / bf)
    bs.sort()
    return (f"{name:56s} n={n:3d} acc full {100*f/n:4.1f}% sys {100*s/n:4.1f}%  rel_drop={100*(f-s)/f:+5.1f}% "
            f"[{100*bs[125]:+5.1f},{100*bs[4875]:+5.1f}] upper95(1-sided)={100*bs[4750]:+5.1f}%")


def main(tags):
    base = by["full_sep-sA"]
    for t in tags:
        pooled, unj = [], 0
        for ds in DS:
            if ds not in by.get(t, {}):
                continue
            ids = [i for i in by[t][ds] if i in base[ds]]
            pairs = []
            for i in ids:
                vf, vs = verdict(base[ds][i]), verdict(by[t][ds][i])
                unj += (vf is None) + (vs is None)
                pairs.append((int(vf == 1), int(vs == 1)))
            pooled += pairs
            print(line(f"{ds[:7]} {t}", pairs))
        if pooled:
            ups = [upper95(pooled, sd) for sd in range(5)]
            lost = sum(1 for p in pooled if p[0] and not p[1])
            gained = sum(1 for p in pooled if p[1] and not p[0])
            print(line(f"pooled  {t}", pooled) + (f"  UNJUDGED={unj}" if unj else ""))
            print(f"        lost/gained {lost}/{gained}  upper95 seeds 0-4: " + " ".join(f"{100*u:+.1f}%" for u in ups)
                  + "  <=3%: " + ("PASS" if max(ups) <= 0.03 else "fail" if min(ups) > 0.03 else "border"))


if __name__ == "__main__":
    main(sys.argv[1:])
