"""KV-cache quantization vs full: relative judge-accuracy drop pooled over MuSiQue 150 + 2Wiki 200 (*_paper6) and the
verdict at acceptance thresholds T in {1, 2, 5} % (user, 2026-10-23: rule = one-sided 95% upper bound of the drop
<= T, non-inferiority; the bound already carries the run-to-run flips, so no noise is added to T).
  reference  = full_sep-sA rerun in results/<exp> (same host and job as the variants: A/B on one machine)
  rel drop   = (acc_ref - acc_var) / acc_ref on the same questions; paired bootstrap 95% CI (5000, seed 0) and the
               one-sided 95% upper bound
  noise      = full run twice (reference vs full_sep-sA of results/quality, 2026-10-16, another host), printed for
               information only
  verdict    = upper95 <= T; upper95 is also shown for bootstrap seeds 0-4 (stability of borderline calls)
Unjudged answers make the script stop (judge first: python3 -c "import analyze; analyze.judge_todo('<exp>')").
  python3 bench/kvq_verdict.py [--exp quality_kvq]                                  (2026-10-23)
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows, judge_verdicts, _judge_key  # noqa: E402

DS = ("musique_paper6", "wikimqa_paper6")
REF = "full_sep-sA"
V = judge_verdicts()


def load(exp):
    by = {}
    for r in rows(exp):
        if r["ds"] in DS:
            by.setdefault(r["_key"].rsplit("-" + r["ds"], 1)[0], {}).setdefault(r["ds"], {})[r["id"]] = r
    return by


def pairs(a, b):
    """[(ok_a, ok_b)] over the questions both systems answered, pooled over DS."""
    out, unj = [], []
    for ds in DS:
        for i in sorted(set(a.get(ds, {})) & set(b.get(ds, {}))):
            va, vb = (V.get(_judge_key(i, x[ds][i]["output"])) for x in (a, b))
            unj += [i for v in (va, vb) if v is None]
            out.append((int(va == 1), int(vb == 1)))
    if unj:
        sys.exit(f"{len(unj)} unjudged answers, e.g. {unj[:3]}: run the judge first")
    return out


def rel(ps, seed=0):
    n = len(ps)
    f, s = sum(p[0] for p in ps), sum(p[1] for p in ps)
    random.seed(seed)
    bs = []
    for _ in range(5000):
        smp = random.choices(ps, k=n)
        bf = sum(p[0] for p in smp)
        bs.append((bf - sum(p[1] for p in smp)) / bf)
    bs.sort()
    lost = sum(1 for p in ps if p[0] and not p[1])
    gained = sum(1 for p in ps if p[1] and not p[0])
    return dict(n=n, acc_ref=f / n, acc=s / n, d=(f - s) / f, lo=bs[125], hi=bs[4875], up=bs[4750], lost=lost, gained=gained)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="quality_kvq")
    a = ap.parse_args()
    new, old = load(a.exp), load("quality")
    ref = new[REF]
    nz = rel(pairs(ref, old[REF]))
    print(f"# python3 bench/kvq_verdict.py --exp {a.exp}  (judge = results/judge/out, rubric v2)")
    print(f"reference {REF} ({a.exp}): n={nz['n']} acc={100*nz['acc_ref']:.1f}%")
    print(f"noise: old {REF} (results/quality) acc={100*nz['acc']:.1f}%  rel diff={100*nz['d']:+.1f}% "
          f"[{100*nz['lo']:+.1f},{100*nz['hi']:+.1f}] lost/gained {nz['lost']}/{nz['gained']} (information only)")
    th = (0.01, 0.02, 0.05)
    print(f"\n{'variant':40s} {'acc':>6s} {'rel drop [95% CI]':>24s} lost/gained  upper95 (seeds 0-4)        "
          + "  ".join(f"<= {100*t:.0f}%" for t in th))
    for tag in sorted(t for t in new if t != REF):
        ps = pairs(ref, new[tag])
        if len(ps) < 350:
            print(f"{tag:40s} only {len(ps)} questions (incomplete)")
        r = rel(ps)
        ups = [rel(ps, seed)["up"] for seed in range(5)]
        ok = ["PASS" if max(ups) <= t else ("fail" if min(ups) > t else "border") for t in th]
        print(f"{tag:40s} {100*r['acc']:5.1f}% {100*r['d']:+6.1f}% [{100*r['lo']:+5.1f},{100*r['hi']:+5.1f}] "
              f"{r['lost']:3d}/{r['gained']:<3d}   " + " ".join(f"{100*u:+4.1f}" for u in ups) + "   "
              + "  ".join(f"{o:>6s}" for o in ok))

if __name__ == "__main__":
    main()
