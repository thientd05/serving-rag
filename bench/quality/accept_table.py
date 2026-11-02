"""Acceptance table for every quality-losing method (CacheBlend r, KV-cache quantization), user's rule 2026-10-23:
  pass  <=>  upper95(method vs full) <= T + noise
  upper95 = one-sided 95% upper bound of the relative judge-accuracy drop (acc_full - acc_sys) / acc_full, pooled over
            MuSiQue 150 + 2Wiki 200 (*_paper6), paired bootstrap 5000 resamples; median over seeds 0-4
  noise   = upper95 of full vs full (full itself fluctuates); two measurements:
            N1 = full_sep-sA rerun on machine 94602 (682f7f0:results/quality_kvq, 2026-10-23) vs full_sep-sA (results/quality,
                 2026-10-16, another host): the same config run twice
            N2 = full without separator vs full_sep-sA (results/quality): a harmless prompt change
Each method is compared with the full run of its own experiment (CacheBlend: results/quality; KV quant: quality_kvq;
round-1 batch A, W4A8 / top-k / TurboQuant 3-bit: quality_r1a; batch B, W4A8-FP8 x TurboQuant: quality_r1b). Methods without rows yet are skipped.
  python3 bench/quality/accept_table.py                                                              (2026-10-23)
"""
import random
import statistics
import sys

from bench.analysis.analyze import rows, judge_verdicts, _judge_key  # noqa: E402

DS = ("musique_paper6", "wikimqa_paper6")
REF = "full_sep-sA"
V = judge_verdicts()
THRESH = (0.01, 0.02, 0.03, 0.05)
CB = [("CacheBlend r=0 (reuse)", "reuse-r0.0-cl0-sA-rg"), ("CacheBlend r=0.16", "blend-r0.16-cl1-sA-rg"),
      ("CacheBlend r=0.3", "blend-r0.3-cl1-sA-rg"), ("CacheBlend r=0.5", "blend-r0.5-cl1-sA-rg"),
      ("CacheBlend r=0.8", "blend-r0.8-cl1-sA-rg"),
      ("(needs cbe change) mask exact r=0.5", "blend-r0.5-cl1-sA-mexact-rg"),
      ("(needs cbe change) HKVD exact r=0.5", "blend-r0.16-cl1-sA-rg-Ehkvd0.5cl1k"),
      ("(needs cbe change) ProphetKV r=0.5", "blend-r0.16-cl1-sA-rg-Eprophet0.5")]
KVQ = [("KV FP8", "full_sep-sA-kvfp8"), ("KV TurboQuant K8V4", "full_sep-sA-kvturboquant_k8v4"),
       ("KV TurboQuant 4-bit", "full_sep-sA-kvturboquant_4bit_nc"),
       ("KV INT8 per-token-head", "full_sep-sA-kvint8_per_token_head"),
       ("KV FP8 per-token-head", "full_sep-sA-kvfp8_per_token_head"),
       ("KV INT4 per-token-head", "full_sep-sA-kvint4_per_token_head")]


R1A = [("W4A8 FP8 activations", "full_sep-sA-a8fp8"), ("W4A8 INT8 activations", "full_sep-sA-a8int8"),
       ("MoE top-k 6", "full_sep-sA-topk6"), ("MoE top-k 7", "full_sep-sA-topk7"),
       ("KV TurboQuant K3V4", "full_sep-sA-kvturboquant_k3v4_nc"),
       ("KV TurboQuant 3-bit", "full_sep-sA-kvturboquant_3bit_nc")]


# re-measure of the two cross-machine TurboQuant 3-bit variants of R1A, full rerun in the same job (2026-10-23)
R1C = [("KV TurboQuant K3V4 (same machine)", "full_sep-sA-kvturboquant_k3v4_nc"),
       ("KV TurboQuant 3-bit (same machine)", "full_sep-sA-kvturboquant_3bit_nc")]
R1B = [("W4A8 FP8 + TurboQuant 4-bit", "full_sep-sA-kvturboquant_4bit_nc-a8fp8"),
       ("W4A8 FP8 + TurboQuant K8V4", "full_sep-sA-kvturboquant_k8v4-a8fp8"),
       ("W4A8 FP8 + TurboQuant K3V4", "full_sep-sA-kvturboquant_k3v4_nc-a8fp8"),
       ("W4A8 FP8 + TurboQuant 3-bit", "full_sep-sA-kvturboquant_3bit_nc-a8fp8")]


def load(exp, partial_filter=False):
    by = {}
    for r in rows(exp):
        if r["ds"] in DS:
            if partial_filter and r.get("lmc_hit_tokens") is not None and r["prompt_tokens"] - r["lmc_hit_tokens"] > 200:
                continue  # partial-hit rows excluded, as bench/quality/sig_table.py
            by.setdefault(r["_key"].rsplit("-" + r["ds"], 1)[0], {}).setdefault(r["ds"], {})[r["id"]] = r
    return by


def pairs(a, b):
    out = []
    for ds in DS:
        for i in sorted(set(a.get(ds, {})) & set(b.get(ds, {}))):
            va, vb = (V.get(_judge_key(i, x[ds][i]["output"])) for x in (a, b))
            if va is None or vb is None:
                sys.exit(f"unjudged answer for {ds} {i}: run the judge first")
            out.append((int(va == 1), int(vb == 1)))
    return out


def stats(ps):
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
    return dict(n=len(ps), d=(f - s) / f, up=statistics.median(ups), up_lo=min(ups), up_hi=max(ups),
                lost=sum(1 for p in ps if p[0] and not p[1]), gained=sum(1 for p in ps if p[1] and not p[0]))


def full_runs(old, kvq, r1a, r1b):
    """Every full_sep run on all 350 questions on the noise machine (Czechia 109442, quality_noise; 151023 was
    unavailable, user 2026-10-23, changed before any noise result): batch / order variants
    (682f7f0:reports/quality_accept.md §1b). The references of other machines are not used."""
    # same machine only (user, 2026-10-23): cross-machine pairs are not full's run-to-run noise
    runs = {}
    noise = load("quality_noise")
    for tag, rows in noise.items():
        if tag.startswith(REF):
            runs[f"109442 {tag[len(REF):] or 'b1'}"] = rows
    return {k: v for k, v in runs.items() if sum(len(x) for x in v.values()) >= 350}


def m_full(runs, verbose=True):
    """Pre-registered noise: mean over all pairs of full runs of the one-sided 95% upper bound (median over seeds)."""
    import itertools
    ups = []
    for (a, ra), (b, rb) in itertools.combinations(runs.items(), 2):
        s = stats(pairs(ra, rb))
        ups.append(s["up"])
        if verbose:
            print(f"   pair {a:28s} vs {b:28s} lost/gained {s['lost']}/{s['gained']} upper95 {100*s['up']:.2f}%")
    return statistics.mean(ups), len(ups)


def main():
    old, kvq, r1a, r1b = (load("quality", partial_filter=True), load("quality_kvq"), load("quality_r1a"),
                          load("quality_r1b"))
    r1c = load("quality_r1c")
    runs = full_runs(old, kvq, r1a, r1b)
    print(f"# pre-registered noise m_full (quality_accept.md §1b) over {len(runs)} full runs:")
    if len(runs) >= 2:
        mf, npairs = m_full(runs)
        print(f"m_full = {100*mf:.2f}% over {npairs} pairs  =>  threshold 1% + m_full = {100*(0.01+mf):.2f}%")
    else:
        mf = None
        print(f"m_full: only {len(runs)} same-machine full run(s) in quality_noise yet; column T1+mfull not shown")
    n1 = stats(pairs(kvq[REF], old[REF]))
    n2 = stats(pairs(old[REF], old["full"]))
    print("# python3 bench/quality/accept_table.py  (judge = results/judge/out, rubric v2)")
    for name, s in (("N1 full rerun (same config, 94602 vs 2026-10-16)", n1), ("N2 full without separator", n2)):
        print(f"noise {name:52s} n={s['n']} drop {100*s['d']:+.1f}% lost/gained {s['lost']}/{s['gained']} "
              f"upper95 {100*s['up']:+.1f}% (seeds {100*s['up_lo']:+.1f}..{100*s['up_hi']:+.1f})")
    cols = ([("T1+mfull", 0.01 + mf)] if mf is not None else []) + \
        [(f"T{100*t:.0f}+N1", t + n1["up"]) for t in THRESH] + [(f"T{100*t:.0f}+N2", t + n2["up"]) for t in THRESH]
    print("\nthresholds: " + "  ".join(f"{c}={100*e:.1f}%" for c, e in cols))
    print(f"\n{'method':38s} {'n':>4s} {'drop':>7s} {'lost/gained':>11s} {'upper95':>8s}  " + " ".join(f"{c:>7s}" for c, _ in cols))
    for group, ref, items in (("CacheBlend (ref full_sep-sA, results/quality)", old[REF], [(n, old[t]) for n, t in CB]),
                              ("KV quantization (ref full_sep-sA, 682f7f0:results/quality_kvq)", kvq[REF],
                               [(n, kvq[t]) for n, t in KVQ]),
                              ("Round 1 batch A (ref full_sep-sA, 682f7f0:results/quality_r1a)", r1a.get(REF, {}),
                               [(n, r1a[t]) for n, t in R1A if t in r1a]),
                              ("Round 1 batch B, combinations (ref full_sep-sA, 682f7f0:results/quality_r1b)", r1b.get(REF, {}),
                               [(n, r1b[t]) for n, t in R1B if t in r1b]),
                              ("Round 1 re-measure, same machine (ref full_sep-sA, 682f7f0:results/quality_r1c)", r1c.get(REF, {}),
                               [(n, r1c[t]) for n, t in R1C if t in r1c])):
        if not ref:
            continue
        print(f"-- {group}")
        for name, sysrows in items:
            s = stats(pairs(ref, sysrows))
            print(f"{name:38s} {s['n']:4d} {100*s['d']:+6.1f}% {s['lost']:5d}/{s['gained']:<5d} {100*s['up']:+7.1f}%  "
                  + " ".join(f"{'PASS' if s['up'] <= e else 'fail':>7s}" for _, e in cols))


if __name__ == "__main__":
    main()
