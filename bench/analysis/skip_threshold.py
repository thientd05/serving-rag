"""When does blending a request cost more than recomputing it? (offline, from the phase-2a serving runs; no GPU)

CacheBlend's LMCache code has a knob for this that it never uses: blend_min_tokens (LMC v1/config.py:157, default 256;
TODO "skipping blending if hit too short" at compute/blend/blender.py:46). archive/lmcache_proto/reports/p2a.md §5 measured that blending a
request that loads < 10% of its prompt is slower than full recompute (0.79 vs 0.54 s p50). This script finds the
loaded-token count where blend and full cost the same, from requests served ALONE (the previous request of the same
run was done before this one arrived), so TTFT = service time without queueing or batching, in both runs, same request.

    .venv/bin/python bench/analysis/skip_threshold.py > results/skip_threshold_2026-10-22.txt
"""
import collections
import glob
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# blend tags = the final 2a path (`-st`); full runs that cover the same request indices (bench/serving/serve2a.py --start)
PAIRS = [("musique", "blend-r0.16-cpu24-st-musique", ["full-musique", "full-s1000-musique"]),
         ("musique", "blend-r0.16-cpu16-disk200-st-musique", ["full-s1000-musique", "full-musique"]),
         ("wikimqa", "blend-r0.16-cpu24-st-wikimqa", ["full-wikimqa"]),
         ("wikimqa", "blend-r0.16-cpu16-disk200-st-wikimqa", ["full-wikimqa", "full-r15-wikimqa"])]
EDGES = [0, 100, 200, 400, 600, 800, 1000, 1200, 1500, 2000, 10 ** 6]


def load():
    runs = collections.defaultdict(dict)   # tag -> (rate, idx) -> record
    for f in glob.glob(str(ROOT / "results/serve2a/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "_key" in r:
                runs[r["_key"][:r["_key"].rfind("-rate")]][(r["rate"], r["idx"])] = r
    return runs


def alone(run):
    """(rate, idx) of requests that arrived after the previous request of the same rate was done."""
    out = set()
    by_rate = collections.defaultdict(list)
    for (rate, idx), r in run.items():
        by_rate[rate].append(r)
    for rate, rs in by_rate.items():
        rs.sort(key=lambda r: r["arrive_s"])
        last_done = -1.0
        for r in rs:
            if r["arrive_s"] >= last_done:
                out.add((rate, r["idx"]))
            last_done = max(last_done, r["done_s"])
    return out


def main():
    runs = load()
    print(__doc__.split("\n\n    ")[0])
    for ds, btag, ftags in PAIRS:
        b = runs[btag]
        f = {}
        for t in ftags:
            for k, r in runs[t].items():
                f.setdefault(k, r)
        ab, af = alone(b), set().union(*(alone(runs[t]) for t in ftags))
        rows = []
        for k, r in b.items():
            if k in f and k in ab and k in af and "b2a" in r:
                rows.append((r["b2a"]["loaded_tokens"], r["prompt_tokens"], r["ttft_s"], f[k]["ttft_s"]))
        print(f"\n{ds} {btag} vs {'/'.join(ftags)}: {len(rows)} requests served alone in both runs (all rates)")
        print(f"  {'loaded tokens':>14s} {'n':>5s} {'prompt':>7s} {'blend p50':>9s} {'full p50':>8s} "
              f"{'blend-full p50':>14s} {'share blend slower':>18s}")
        for lo, hi in zip(EDGES, EDGES[1:]):
            g = [x for x in rows if lo <= x[0] < hi]
            if len(g) < 5:
                continue
            d = [x[2] - x[3] for x in g]
            print(f"  {f'[{lo}, {hi})' if hi < 10 ** 6 else f'>= {lo}':>14s} {len(g):5d} {st.median(x[1] for x in g):7.0f} "
                  f"{st.median(x[2] for x in g):9.3f} {st.median(x[3] for x in g):8.3f} {st.median(d):+14.3f} "
                  f"{sum(x > 0 for x in d) / len(d):18.0%}")
        # policy "blend only if loaded >= T, else recompute": service time on the requests served alone (TTFT of the
        # system the policy picks, same request), F1 on every paired request (F1 does not depend on timing)
        allp = [(r["b2a"]["loaded_tokens"], r["f1"], f[k]["f1"]) for k, r in b.items() if k in f and "b2a" in r]
        print(f"  policy: blend iff loaded >= T  {'T':>5s} {'skipped':>8s} {'service p50':>11s} {'mean':>6s} "
              f"{'p90':>6s} {'F1 (all paired)':>15s}   [full: service p50 / mean / p90, F1]")
        fs = sorted(x[3] for x in rows)
        for T in (0, 800, 1000, 1200, 1500, 2000, 10 ** 9):
            sv = sorted(x[2] if x[0] >= T else x[3] for x in rows)
            f1 = st.mean(x[1] if x[0] >= T else x[2] for x in allp)
            print(f"  {'':32s} {('inf' if T >= 10 ** 9 else T):>5} {sum(x[0] < T for x in allp) / len(allp):8.0%} "
                  f"{st.median(sv):11.3f} {st.mean(sv):6.3f} {sv[int(.9 * len(sv))]:6.3f} {f1:15.3f}")
        print(f"  {'':32s} (T = inf is full; full alone: p50 {st.median(fs):.3f} mean {st.mean(fs):.3f} "
              f"p90 {fs[int(.9 * len(fs))]:.3f}; n paired for F1 {len(allp)})")


if __name__ == "__main__":
    main()
