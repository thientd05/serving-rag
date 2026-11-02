"""Where does the time go in a serve2a probe? From a --sched-log file (results/<exp>/sched/<tag>-p<k>.json, columns
t, tokens, decode_reqs, sched_reqs, running, waiting, kv_usage, preempt) prints: share of wall time in steps with a
prefill chunk vs decode-only steps, decode-only step duration by batch size, KV usage and waiting queue over time.
Step duration = gap to the next schedule() call: with async scheduling the scheduler runs one step ahead of the GPU,
so this is an ESTIMATE of GPU step time (682f7f0:reports/diag_a.md §2.3); gaps > 1 s (idle) are dropped.
  python3 bench/profiling/sched_breakdown.py results/tune_full3/sched/<file>.json
"""
import json
import statistics as st
import sys


def main(path):
    d = json.load(open(path))
    cols = d["cols"]
    rows = [dict(zip(cols, s)) for s in d["steps"]]
    steps = []
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        if a["tokens"] > 0 and dt < 1.0:
            steps.append((a, dt))
    tot = sum(dt for _, dt in steps)
    pre = [(a, dt) for a, dt in steps if a["tokens"] > a["decode_reqs"]]
    dec = [(a, dt) for a, dt in steps if a["tokens"] == a["decode_reqs"]]
    span = rows[-1]["t"] - rows[0]["t"]
    print(f"{path.split('/')[-1][:90]}")
    print(f"  wall {span:.0f} s, busy {tot:.0f} s ({tot / span:.0%}); steps {len(steps)}: with prefill {len(pre)} "
          f"({sum(dt for _, dt in pre) / tot:.0%} of busy time, median {st.median(dt for _, dt in pre) * 1e3:.0f} ms, "
          f"prefill tokens/step {st.mean(a['tokens'] - a['decode_reqs'] for a, _ in pre):.0f}), decode-only "
          f"{len(dec)} ({sum(dt for _, dt in dec) / tot:.0%}, median {st.median(dt for _, dt in dec) * 1e3:.0f} ms)")
    by = {}
    for a, dt in dec:
        by.setdefault(a["decode_reqs"], []).append(dt)
    print("  decode-only step ms by batch: " + ", ".join(
        f"{b}:{st.median(v) * 1e3:.0f}" for b, v in sorted(by.items()) if len(v) >= 20))
    run = [r["running"] for r in rows]
    print(f"  running mean {st.mean(run):.1f} max {max(run)}; waiting mean {st.mean(r['waiting'] for r in rows):.1f} "
          f"max {max(r['waiting'] for r in rows)}; KV usage mean {st.mean(r['kv_usage'] for r in rows):.0%}, "
          f"time at >= 95 %: {sum(1 for r in rows if r['kv_usage'] >= 0.95) / len(rows):.0%}; "
          f"preemptions {rows[-1]['preempt'] - rows[0]['preempt']}")
    # when requests wait, is it KV (usage high) or the seq cap (running == cap)?
    w = [r for r in rows if r["waiting"] > 0]
    if w:
        print(f"  while requests wait ({len(w) / len(rows):.0%} of steps): KV >= 95 % in "
              f"{sum(1 for r in w if r['kv_usage'] >= 0.95) / len(w):.0%}, running == 16 in "
              f"{sum(1 for r in w if r['running'] >= 16) / len(w):.0%}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
