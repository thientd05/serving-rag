"""Phase 2a summaries straight from results/ (no number typed by hand).

  python3 bench/analyze2a.py quality                     # 2a vs phase 1 per dataset: F1, Δ vs full_sep, TTFT
  python3 bench/analyze2a.py serve [exp]                 # Fig. 14: per (system, ds, rate) TTFT, served/s, F1, hits
  python3 bench/analyze2a.py capacity_gt musique blend 1.0   # exit 0 iff served/s at its highest rate > 1.0
"""
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from analyze import rows  # noqa: E402


def by_tag(exp):
    out = defaultdict(dict)
    for r in rows(exp):
        if "ds" in r and "id" in r:
            tag = r["_key"][: r["_key"].rfind(r["ds"]) + len(r["ds"])]
            out[tag][r["id"]] = r
    return out


def boot(d, n=2000, seed=0):
    rnd = random.Random(seed)
    m = [st.mean(rnd.choices(d, k=len(d))) for _ in range(n)]
    m.sort()
    return m[int(0.025 * n)], m[int(0.975 * n)]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def quality():
    """Pairs: phase-2a tag vs its phase-1 counterpart (results/quality), both vs full_sep-sA of phase 1."""
    new, old = by_tag("quality2a"), by_tag("quality")
    print(f"{'2a tag':44s} {'n':>4s} {'score':>6s} {'Δ vs full_sep [95% CI]':>26s} {'ph1 same cfg':>12s} "
          f"{'same out':>8s} {'TTFT p50':>8s} {'ph1 p50':>8s} {'loaded':>7s} {'forced':>6s} {'recomp':>6s}")
    for tag in sorted(new):
        rs = new[tag]
        ds = next(iter(rs.values()))["ds"]
        full = old.get(f"full_sep-sA-{ds}", {})
        base = tag.replace("-2a", "-rg").replace("-sodd", "") if "-b" not in tag else None
        ph1 = old.get(base, {}) if base else {}
        ids = sorted(set(rs) & set(full))
        d = [rs[i]["score"] - full[i]["score"] for i in ids]
        ci = boot(d) if len(d) > 5 else (float("nan"),) * 2
        same = [rs[i]["output"] == ph1[i]["output"] for i in rs if i in ph1]
        b2 = [r["b2a"] for r in rs.values() if r.get("b2a")]
        mean = lambda k: st.mean(x[k] / x["lmc_tokens"] for x in b2) if b2 and k in b2[0] else float("nan")
        p1 = [ph1[i]["ttft_s"] for i in ph1 if ph1[i].get("ttft_s")]
        print(f"{tag:44s} {len(rs):4d} {st.mean(r['score'] for r in rs.values()):6.3f} "
              f"{(st.mean(d) if d else float('nan')):+7.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] "
              f"{(st.mean(ph1[i]['score'] for i in ph1) if ph1 else float('nan')):12.3f} "
              f"{(sum(same) / len(same) if same else float('nan')):8.2f} "
              f"{q([r['ttft_s'] for r in rs.values() if r.get('ttft_s')], .5):8.3f} "
              f"{(q(p1, .5) if p1 else float('nan')):8.3f} {mean('loaded_tokens'):7.2f} {mean('forced_tokens'):6.2f} "
              f"{mean('recomputed'):6.2f}")


def serve_groups(exp="serve2a"):
    by = defaultdict(list)
    for r in rows(exp):
        if "ttft_s" in r and "rate" in r:
            tag = r["_key"][: r["_key"].rfind("-rate")]
            by[(r["ds"], tag, r["rate"])].append(r)
    return by


def served(v):
    return len(v) / (max(x["arrive_s"] + x["ttft_s"] for x in v) - min(x["arrive_s"] for x in v))


def chunk_hit(v):
    return sum(max(0, (x.get("lookup") or {}).get("hit_segments", 1) - 1) for x in v) / (6 * len(v))


def serve(exp="serve2a"):
    print(f"{'ds':8s} {'tag':28s} {'rate':>5s} {'n':>5s} {'TTFT mean':>9s} {'p50':>7s} {'p90':>7s} {'p99':>7s} "
          f"{'served/s':>8s} {'F1':>6s} {'chunk hit':>9s} {'loaded':>7s} {'forced':>7s} {'recomp':>7s}")
    for (ds, tag, rate), v in sorted(serve_groups(exp).items()):
        t = [x["ttft_s"] for x in v]
        b2 = [x["b2a"] for x in v if x.get("b2a")]
        m = lambda k: st.mean(x[k] / x["lmc_tokens"] for x in b2) if b2 else float("nan")
        hit = chunk_hit(v) if v[0]["system"] in ("blend", "cbe") else float("nan")
        print(f"{ds:8s} {tag:28s} {rate:5.2f} {len(v):5d} {st.mean(t):9.3f} {q(t, .5):7.3f} {q(t, .9):7.3f} "
              f"{q(t, .99):7.3f} {served(v):8.3f} {st.mean(x['f1'] for x in v):6.3f} {hit:9.1%} "
              f"{m('loaded_tokens'):7.2f} {m('forced_tokens'):7.2f} {m('recomputed'):7.2f}")


def capacity_gt(ds, system, thr, exp="serve2a"):
    g = [(rate, v) for (d, tag, rate), v in serve_groups(exp).items()
         if d == ds and v[0]["system"] == system and "-smoke" not in tag and "-nsys" not in tag]
    if not g:
        return False
    rate, v = max(g, key=lambda x: x[0])
    s = served(v)
    print(f"[analyze2a] {system} {ds}: served {s:.3f} req/s at offered {rate} (threshold {thr})")
    return s > thr


def _serve_sample(ds, start, n, exp="serve2a"):
    """Rows of requests [start, start + n) per system (full / prefix / blend), keyed by request index, whatever rate
    served them: the systems start timing at different indices on MuSiQue (full 0, prefix 100, blend 1000), and an
    answer does not depend on the load (up to run-to-run nondeterminism, reports/p2a.md §3)."""
    out = defaultdict(dict)
    for (d, tag, r_), v in serve_groups(exp).items():
        if d == ds and "-smoke" not in tag and "-nsys" not in tag:
            for x in v:
                if start <= x["idx"] < start + n:
                    out[x["system"]][x["idx"]] = x
    return out


def judge_serve_todo(ds, start, n):
    """Unjudged (question, answer) pairs of the serving sample -> results/judge/batches/serve_<ds>_<start>_<n>.jsonl
    (OUR CHOICE: a sample, requests [start, start + n) of every system; rubric results/judge/RUBRIC.md)."""
    import json
    from analyze import _judge_key, judge_verdicts
    from metrics import parse_generation
    V = judge_verdicts()
    reqs = [json.loads(l) for l in open(ROOT / "data/workload" / ds / "extended.jsonl")]
    todo = {}
    for sysn, rs in _serve_sample(ds, int(start), int(n)).items():
        for i, x in rs.items():
            k = _judge_key(f"{ds}-ext-{i}", x["output"])
            if k not in V:
                todo[k] = {"k": k, "question": reqs[i]["question"], "gold": reqs[i]["answers"],
                           "answer": parse_generation(x["output"]).strip()}
    path = ROOT / "results/judge/batches" / f"serve_{ds}_{start}_{n}.jsonl"
    with open(path, "w") as f:
        for k in sorted(todo):
            f.write(json.dumps(todo[k], ensure_ascii=False) + "\n")
    print(f"{len(todo)} unjudged pairs -> {path}")


def judge_serve(ds, start, n):
    """Accuracy by LLM judge and F1 side by side, and flips vs full on the same requests (McNemar)."""
    import math
    from analyze import _judge_key, judge_verdicts
    V = judge_verdicts()
    S = _serve_sample(ds, int(start), int(n))
    full = S.get("full", {})
    ok = lambda i, x: V.get(_judge_key(f"{ds}-ext-{i}", x["output"]))
    print(f"{ds} requests [{start}, {int(start) + int(n)}): system n F1 judge-acc lost gained p(McNemar) unjudged")
    for sysn in ("full", "prefix", "blend"):
        rs = S.get(sysn, {})
        if not rs:
            continue
        vs = {i: ok(i, x) for i, x in rs.items()}
        miss = sum(v is None for v in vs.values())
        acc = st.mean(v for v in vs.values() if v is not None) if miss < len(vs) else float("nan")
        lost = gained = 0
        for i in set(rs) & set(full):
            a, b = ok(i, full[i]), vs[i]
            if a is None or b is None:
                continue
            lost += a == 1 and b == 0
            gained += a == 0 and b == 1
        m = lost + gained
        p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, j) for j in range(min(lost, gained) + 1)) / 2 ** m)
        print(f"  {sysn:7s} {len(rs):4d} {st.mean(x['f1'] for x in rs.values()):.3f} {acc:.3f} {lost:4d} {gained:4d} "
              f"{p:.3f} {miss}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "quality":
        quality()
    elif cmd == "serve":
        serve(*sys.argv[2:3])
    elif cmd in ("judge_serve_todo", "judge_serve"):
        globals()[cmd](*sys.argv[2:5])
    elif cmd == "capacity_gt":
        sys.exit(0 if capacity_gt(sys.argv[2], sys.argv[3], float(sys.argv[4])) else 1)
    else:
        sys.exit(__doc__)
