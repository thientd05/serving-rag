"""Tables of the cbe calibration run (scripts/jobs/run_cbe_cal.sh, reports/cbe_mapping.md §5), cbe vs the LMCache prototype.

    .venv/bin/python bench/analysis/analyze_cal.py > results/cal_tables_<date>.txt

C1 one-request TTFT (exp ttft_cal), C2 quality (quality_cbe vs quality2a, both vs full_sep of phase 1), C3 nsys
windows (results/nsys/cal_cbe_*), C4 serving point (serve2a: cbe vs the prototype's 2d run and full, same requests),
with the skip-blend policy applied offline to cbe's own numbers (bench/analysis/skip_threshold.py method).
"""
import collections
import glob
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from bench.analysis.analyze import rows  # noqa: E402
from bench.analysis import skip_threshold as SK  # noqa: E402


def by_tag(exp):
    out = collections.defaultdict(dict)
    for r in rows(exp):
        if "id" in r:
            out[r["_key"][:-len(str(r["id"])) - 1]][r["id"]] = r
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def paired(a, b, key, n_boot=2000):
    ids = sorted(set(a) & set(b))
    d = [a[i][key] - b[i][key] for i in ids]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(d) for _ in d) for _ in range(n_boot))
    return len(ids), st.mean(d), boots[int(.025 * n_boot)], boots[int(.975 * n_boot)]


def c1():
    t = by_tag("ttft_cal")
    print("== C1 one-request TTFT (wikimqa_paper6, 60 requests, same host, interleaved)")
    print(f"  {'tag':48s} {'n':>3s} {'TTFT p50':>8s} {'p90':>6s} {'score':>6s}")
    for tag, rs in sorted(t.items()):
        v = list(rs.values())
        print(f"  {tag:48s} {len(v):3d} {st.median(x['ttft_s'] for x in v):8.3f} {q([x['ttft_s'] for x in v], .9):6.3f} "
              f"{st.mean(x['score'] for x in v):6.3f}")
    for r in ("0.16", "0.8"):
        cb = next((v for k, v in t.items() if k.startswith(f"cbe-r{r}-")), None)
        pr = next((v for k, v in t.items() if k.startswith(f"blend-r{r}-") and k.endswith("-2a-wikimqa_paper6")
                   or k.startswith(f"blend-r{r}-") and "-2a" in k), None)
        if cb and pr:
            n, m, lo, hi = paired(cb, pr, "ttft_s")
            same = sum(cb[i]["output"] == pr[i]["output"] for i in set(cb) & set(pr))
            n2, m2, lo2, hi2 = paired(cb, pr, "score")
            print(f"  r={r}: cbe - prototype TTFT {m:+.3f} s [{lo:+.3f}, {hi:+.3f}] (n {n}); score {m2:+.3f} "
                  f"[{lo2:+.3f}, {hi2:+.3f}]; identical outputs {same}/{n}")


def c2():
    new, old, ph1 = by_tag("quality_cbe"), by_tag("quality2a"), by_tag("quality")
    print("\n== C2 quality (cbe vs prototype 2a, each vs full_sep-sA of phase 1)")
    full = {k: v for k, v in ph1.items() if k.startswith("full_sep-sA-")}
    for tag, rs in sorted(new.items()):
        ds = tag.rsplit("-", 1)[-1]
        f = full.get(f"full_sep-sA-{ds}")
        p = old.get(f"blend-r0.16-cl1-sA-2a-{ds}")
        line = f"  {tag:48s} n {len(rs):3d} score {st.mean(x['score'] for x in rs.values()):.3f}"
        if f:
            n, m, lo, hi = paired(rs, f, "score")
            line += f"  vs full_sep {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        if p:
            n, m, lo, hi = paired(rs, p, "score")
            line += f"  vs prototype {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (prototype vs full_sep: see p2a.md §7)"
        print(line)


def c3():
    print("\n== C3 nsys windows (start_load_kv) of cbe")
    for f in sorted(glob.glob(str(ROOT / "results/nsys/cal_cbe_*windows.txt"))):
        print(f"  {Path(f).name}:")
        for line in open(f):
            print("    " + line.rstrip())


def c4():
    runs = SK.load()
    cb = {k: v for t, rs in runs.items() if t.startswith("cbe-") and "-smoke" not in t for k, v in rs.items()}
    if not cb:
        print("\n== C4: no cbe serving rows")
        return
    pr = runs.get("blend-r0.16-cpu16-disk200-st-musique", {})
    fu = dict(runs.get("full-s1000-musique", {}))
    for k, v in runs.get("full-musique", {}).items():
        fu.setdefault(k, v)
    print("\n== C4 Fig. 14 point, MuSiQue, same requests (TTFT from arrival, s)")
    for name, run in (("cbe", cb), ("prototype 2d", pr), ("full", fu)):
        common = [k for k in cb if k in run]
        v = [run[k] for k in common]
        if not v:
            continue
        hit = [x["lookup"]["hit_segments"] - 1 for x in v if x.get("lookup")]
        print(f"  {name:14s} n {len(v):4d} p50 {st.median(x['ttft_s'] for x in v):.3f} p90 {q([x['ttft_s'] for x in v], .9):.3f} "
              f"p99 {q([x['ttft_s'] for x in v], .99):.3f} F1 {st.mean(x['f1'] for x in v):.3f}"
              + (f" chunk hit {sum(hit) / (6 * len(hit)):.1%}" if hit else ""))
    al_c, al_p = SK.alone(cb), SK.alone(pr)
    both = [k for k in cb if k in pr and k in al_c and k in al_p and k in fu]
    if both:
        print(f"  served alone in both runs: {len(both)}; service p50 cbe {st.median(cb[k]['ttft_s'] for k in both):.3f} "
              f"prototype {st.median(pr[k]['ttft_s'] for k in both):.3f} full {st.median(fu[k]['ttft_s'] for k in both):.3f}; "
              f"cbe faster in {sum(cb[k]['ttft_s'] < pr[k]['ttft_s'] for k in both) / len(both):.0%}")
    # skip-blend policy on cbe's own numbers (bench/analysis/skip_threshold.py): blend iff loaded >= T, else full's time / F1
    al_f = SK.alone(fu)
    rows_ = [(cb[k]["b2a"]["loaded_tokens"], cb[k]["ttft_s"], fu[k]["ttft_s"]) for k in cb
             if k in fu and k in al_c and k in al_f and cb[k].get("b2a")]
    allp = [(cb[k]["b2a"]["loaded_tokens"], cb[k]["f1"], fu[k]["f1"]) for k in cb if k in fu and cb[k].get("b2a")]
    if rows_:
        print(f"  skip policy on cbe numbers (served alone n {len(rows_)}):   T  service p50  mean   p90   F1(all)")
        for T in (0, 500, 800, 1000, 1200, 1500, 2000, 10 ** 9):
            sv = [b if l >= T else f for l, b, f in rows_]
            f1 = st.mean(b if l >= T else f for l, b, f in allp)
            print(f"  {'':52s} {('inf' if T >= 10 ** 9 else T):>5} {st.median(sv):11.3f} {st.mean(sv):6.3f} "
                  f"{q(sv, .9):6.3f} {f1:7.3f}")
        print("  blend - full by loaded tokens (served alone):")
        for lo, hi in zip(SK.EDGES, SK.EDGES[1:]):
            g = [(b - f) for l, b, f in rows_ if lo <= l < hi]
            if len(g) >= 5:
                print(f"    [{lo}, {hi}) n {len(g):4d} median {st.median(g):+.3f}  blend slower {sum(x > 0 for x in g) / len(g):.0%}")


if __name__ == "__main__":
    c1()
    c2()
    c3()
    c4()
