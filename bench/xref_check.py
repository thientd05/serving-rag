"""Cross-machine reference check for the r1c re-measure (reports/quality_accept.md §3d, pre-registered 2026-10-24).
1. full of quality_r1c (machine 108582) vs the 6 full runs of machine 109442 (5 of quality_noise + full of quality_r1b):
   if these cross-machine pairs fall inside the range of the same-machine pairs, both machines share one reference.
2. TurboQuant K3V4 / 3-bit of quality_r1c vs every 109442 full run: mean upper bound = the value "seen from 109442",
   reported next to the official same-machine number. Same statistics as bench/accept_table.py.
  python3 bench/xref_check.py
"""
import itertools
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accept_table as at  # noqa: E402


def acc(rows):
    return sum(at.V.get(at._judge_key(i, rows[ds][i]["output"])) == 1 for ds in at.DS for i in rows.get(ds, {}))


def main():
    noise, r1b, r1c = at.load("quality_noise"), at.load("quality_r1b"), at.load("quality_r1c")
    ref109 = {f"109442 {t[len(at.REF):] or 'b1'}": r for t, r in noise.items() if t.startswith(at.REF)}
    ref109["109442 r1b-full"] = r1b[at.REF]
    same = {k: v for k, v in ref109.items() if k != "109442 r1b-full"}
    sups = [at.stats(at.pairs(a, b))["up"] for a, b in itertools.combinations(same.values(), 2)]
    mfull = statistics.mean(sups)
    thr = 0.01 + mfull
    full108 = r1c[at.REF]
    print(f"threshold 1% + m_full = {100*thr:.2f}%   (m_full {100*mfull:.2f}%, same-machine pairs "
          f"{100*min(sups):.2f}-{100*max(sups):.2f}%)")
    print(f"judge-correct: 108582 full {acc(full108)}/350; 109442 full " +
          ", ".join(f"{acc(r)}" for r in ref109.values()))
    print("\n# 1. full 108582 vs full 109442 (cross-machine)")
    ups = []
    for k, r in ref109.items():
        s = at.stats(at.pairs(r, full108))
        ups.append(s["up"])
        print(f"   {k:22s} vs 108582 full  lost/gained {s['lost']}/{s['gained']}  upper95 {100*s['up']:.2f}%")
    print(f"   mean {100*statistics.mean(ups):.2f}%  range {100*min(ups):.2f}..{100*max(ups):.2f}%")
    print("\n# 2. quant on 108582: official (vs 108582 full) and seen from 109442 (vs each 109442 full)")
    for name, tag in at.R1C:
        if tag not in r1c:
            print(f"   {name}: no rows yet")
            continue
        s0 = at.stats(at.pairs(full108, r1c[tag]))
        xs = [at.stats(at.pairs(r, r1c[tag])) for r in ref109.values()]
        mx = statistics.mean(x["up"] for x in xs)
        print(f"   {name:36s} official {100*s0['up']:.2f}% ({s0['lost']}/{s0['gained']}) "
              f"{'PASS' if s0['up'] <= thr else 'fail'}  |  from 109442 mean {100*mx:.2f}% "
              f"(range {100*min(x['up'] for x in xs):.2f}..{100*max(x['up'] for x in xs):.2f}) "
              f"{'PASS' if mx <= thr else 'fail'}")


if __name__ == "__main__":
    main()
