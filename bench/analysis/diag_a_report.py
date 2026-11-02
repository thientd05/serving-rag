"""Tables for the temporary report of diagnosis step A (scripts/jobs/run_diag_a.sh, 2026-10-31): results/diag_a -> stdout
(markdown). Exploratory numbers, one non-standard machine, --per 300.
  python3 bench/analysis/diag_a_report.py > /tmp/diag_a_tables.md
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra"))
from ckpt import _read_jsonl  # noqa: E402

D = ROOT / "results" / "diag_a"


def rows():
    out = {}
    for p in sorted(D.glob("*.jsonl")):
        if p.name == "_invalid.jsonl":
            continue
        for r in _read_jsonl(p)[0]:
            if "_key" in r:
                out[r["_key"]] = r
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def fit(steps):
    """Least squares dt ~ a + b * prefill_tokens + c * decode_reqs over consecutive busy steps (dt = gap to the next
    schedule() call; with async scheduling the gap is the step period, not one kernel time: an ESTIMATE)."""
    import numpy as np
    X, y = [], []
    for s0, s1 in zip(steps, steps[1:]):
        if s0[1] > 0 and s1[1] > 0:
            dt = s1[0] - s0[0]
            if 0 < dt < 5:
                X.append([1.0, s0[1] - s0[2], s0[2]])
                y.append(dt)
    if len(y) < 20:
        return None
    coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    return {"n": len(y), "a_ms": 1e3 * coef[0], "ms_per_1k_prefill": 1e6 * coef[1], "ms_per_decode_req": 1e3 * coef[2],
            "dt_p50_ms": 1e3 * q(y, 0.5), "dt_p90_ms": 1e3 * q(y, 0.9)}


def main():
    R = rows()
    print("## Memory probe\n")
    print("| gmu | ok | KV pool (tokens) | rc | OOM lines |\n|---|---|---|---|---|")
    for k, r in sorted(R.items()):
        if k.startswith("mem-"):
            print(f"| {r['gmu']} | {r['ok']} | {r.get('pool_tokens')} | {r['rc']} | {'; '.join(r.get('oom_lines') or [])[:120]} |")
    tags = sorted({k.rsplit("-probe", 1)[0] for k in R if "-probe" in k})
    for tag in tags:
        probes = sorted((r for k, r in R.items() if k.startswith(tag + "-probe")), key=lambda r: r["probe"])
        print(f"\n## {tag}\n")
        print("| probe | rate | pass | aborted | n | TTFT q99 (s) | TTFT > 2 s | fluidity < 0.9 | pass_prob |"
              "\n|---|---|---|---|---|---|---|---|---|")
        for p in probes:
            print(f"| {p['probe']} | {p['rate']} | {p['pass']} | {p['aborted']} | {p['n']} | "
                  f"{p.get('ttft_q') and round(p['ttft_q'], 2)} | {p.get('ttft_slow')} | {p.get('fluidity_bad')} | "
                  f"{p.get('pass_prob')} |")
        ok = [p["rate"] for p in probes if p["pass"]]
        bad = [p["rate"] for p in probes if not p["pass"]]
        print(f"\nKnee: max pass {max(ok, default=None)}, min fail {min(bad, default=None)} req/s.\n")
        reqs = [r for k, r in R.items() if k.startswith(tag + "-p") and "-probe" not in k]
        if reqs:
            pt = [r["prompt_tokens"] for r in reqs]
            ot = [r["out_tokens"] for r in reqs]
            print(f"Requests: {len(reqs)}, prompt tokens mean {statistics.mean(pt):.0f} (p10 {q(pt, .1)}, p90 "
                  f"{q(pt, .9)}), output tokens mean {statistics.mean(ot):.1f}, cached tokens mean "
                  f"{statistics.mean(r.get('cached_tokens') or 0 for r in reqs):.0f}.\n")
        print("| probe | rate | steps | KV usage max | KV p90 | preempt | running max | waiting max | steps w/ prefill |"
              " prefill tok/step | fit: base ms | ms / 1K prefill tok | ms / decode req | step p50 / p90 ms |"
              "\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for p in probes:
            f = D / "sched" / f"{tag}-p{p['probe']}.json"
            if not f.exists():
                continue
            st = json.loads(f.read_text())["steps"]
            if not st:
                continue
            busy = [s for s in st if s[1] > 0]
            pf = [s[1] - s[2] for s in busy]
            m = fit(st) or {}
            print(f"| {p['probe']} | {p['rate']} | {len(st)} | {max(s[6] for s in st):.1%} | {q([s[6] for s in st], .9):.1%} | "
                  f"{st[-1][7] - st[0][7]} | {max(s[4] for s in st)} | {max(s[5] for s in st)} | "
                  f"{sum(1 for x in pf if x > 0) / max(1, len(busy)):.0%} | {statistics.mean(pf) if pf else 0:.0f} | "
                  f"{m.get('a_ms', float('nan')):.1f} | {m.get('ms_per_1k_prefill', float('nan')):.1f} | "
                  f"{m.get('ms_per_decode_req', float('nan')):.2f} | "
                  f"{m.get('dt_p50_ms', float('nan')):.0f} / {m.get('dt_p90_ms', float('nan')):.0f} |")


if __name__ == "__main__":
    main()
