"""Estimate (laptop, no GPU) of Fig. 14 with a store large enough for the paper's setup (RAM 128 GB + NVMe 1 TB,
CacheBlend §7.1), from our own per-request measurements in results/serve2a (Brazil 56438516, 2a final = "-st").

  python3 bench/est_store.py > results/est_store_2026-10-18.txt

Method (OUR CHOICES, every input measured or cited):
  1. Service time S given h = number of context chunks found in the store: empirical pool over all measured blend-st
     requests (rates 0.6-1.5), S_i = first_token_i - max(arrive_i, first_token_{i-1}) (FIFO departure recursion, so a
     request prefilled in the same batch as the previous one gets ~0: batching gain kept), grouped by lookup
     hit_segments - 1. Full: same recursion on full rows. (Idle-arrival TTFTs were tried first and rejected: they
     overestimated the measured 24 GB run by 25-80 %; the L4 lowers its clock while idle.)
  2. h per request for a store of C GiB: LRU simulation over extended.jsonl, 48 MiB per chunk (bench/sim_store.py).
  3. Disk: S += loaded tokens x 96 KiB / BW, serial (no overlap with compute: pessimistic). BW 4.8 GB/s = paper's NVMe
     (§7.1); 2.0 GB/s = low end of vast disk listings (PLAN.md §2a.4: 1.8-2.7 GB/s). Loaded tokens per h: measured mean.
  4. Prefix (paper's definition: KV of matched prefix chunks free, no loading delay): S_full x (1 - share of prompt
     loaded at that many chunks). A prefix chunk's KV depends on every chunk before it, so chunk k is reusable only if
     the same sequence chunks[:k+1] was stored before: separate LRU over prefix tuples, one chunk of KV each, same
     capacity (vLLM APC / SGLang radix-tree semantics).
  5. Load: single FIFO server, Poisson arrivals with serve2a's seeds (rng(k), k = rate index), 1000 requests per rate,
     request indices 1000.. (after the paper's 1K warm-up). Checked first against the measured 24 GB run (rows "check").
Not modelled: vLLM batching of concurrent prefills (B6), decode interference, LMCache disk-backend overheads beyond BW.
"""
import collections
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from analyze2a import q, serve_groups  # noqa: E402
from sim_store import MIB_PER_CHUNK  # noqa: E402

RATES = [0.6, 0.9, 1.2, 1.5]
KV_B_PER_TOK = 96 * 1024  # CLAUDE.md: 48 x 2 x 4 x 128 x 2 B


def services(v):
    v, out, last = sorted(v, key=lambda x: x["arrive_s"]), [], -1e9
    for x in v:
        ft = x["arrive_s"] + x["ttft_s"]
        out.append((x, max(0.0, ft - max(x["arrive_s"], last))))
        last = max(last, ft)
    return out


def idle(v, gap=1.5):
    v, out, last = sorted(v, key=lambda x: x["arrive_s"]), [], -1e9
    for x in v:
        if x["arrive_s"] - last >= gap:
            out.append(x)
        last = max(last, x["arrive_s"] + x["ttft_s"])
    return out


def per_request(reqs, cap, hi):
    """(hits, prefix hits) per request index under LRU with `cap` chunks."""
    lru, plru, out = collections.OrderedDict(), collections.OrderedDict(), []
    for cs in reqs[:hi]:
        h = [c in lru for c in cs]
        p = next((k for k in range(len(cs)) if tuple(cs[:k + 1]) not in plru), len(cs))
        out.append((sum(h), p))
        for store, keys in ((lru, cs), (plru, [tuple(cs[:k + 1]) for k in range(len(cs))])):
            for c in keys:
                store[c] = 1
                store.move_to_end(c)
                while len(store) > cap:
                    store.popitem(last=False)
    return out


def fifo(arrive, serve):
    t, out = 0.0, []
    for a, s in zip(arrive, serve):
        t = max(t, a) + s
        out.append(t - a)
    return out


def main():
    G = serve_groups()
    print(__doc__.split("\n\n")[1])
    for ds in ("musique", "wikimqa"):
        reqs = [json.loads(l)["chunk_ids"] for l in open(ROOT / "data/workload" / ds / "extended.jsonl")]
        bl = [xs for r in RATES for xs in services(G[(ds, f"blend-r0.16-cpu24-st-{ds}", r)])]
        fu = [s for r in RATES if (ds, f"full-{ds}", r) in G for _, s in services(G[(ds, f"full-{ds}", r)])]
        allb = [x for (d, t, r), v in G.items() if d == ds and t == f"blend-r0.16-cpu24-st-{ds}" for x in v]
        pool = collections.defaultdict(list)
        for x, s in bl:
            pool[min(6, x["lookup"]["hit_segments"] - 1)].append(s)
        loaded = {h: st.mean(x["b2a"]["loaded_tokens"] for x in allb if min(6, x["lookup"]["hit_segments"] - 1) == h)
                  for h in range(7)}
        prompt = st.mean(x["prompt_tokens"] for x in allb)
        lfrac = {h: st.mean(x["b2a"]["loaded_tokens"] / x["prompt_tokens"] for x in allb
                            if min(6, x["lookup"]["hit_segments"] - 1) == h) for h in range(7)}
        print(f"\n== {ds}: prompt {prompt:.0f} tok; full service p50 {st.median(fu):.3f} s (n {len(fu)})")
        print("   h chunks hit: n, service p50 / mean (s), loaded tokens and share of prompt (mean over all blend-st rows)")
        for h in range(7):
            p = pool[h]
            print(f"   h={h}: n {len(p):3d}  {st.median(p) if p else float('nan'):.3f} / "
                  f"{st.mean(p) if p else float('nan'):.3f}  loaded {loaded[h]:.0f} ({lfrac[h]:.0%})")
        for h in range(7):  # thin bins (< 8 idle samples): borrow the neighbour toward fewer hits (slower, pessimistic)
            if len(pool[h]) < 8:
                pool[h] = pool[h] + pool[h - 1]
        rng = np.random.default_rng(0)
        hdr = f"   {'scenario':34s} {'chunk hit':>9s} " + " ".join(f"{'p50@' + str(r):>8s} {'p90':>6s}" for r in RATES)
        meas = {}
        for tag in (f"full-{ds}", f"blend-r0.16-cpu24-st-{ds}", f"prefix-{ds}"):
            meas[tag] = {r: G[(ds, tag, r)] for r in RATES if (ds, tag, r) in G}

        def row(name, hit, ttfts):
            cells = " ".join(f"{q(t, .5):8.2f} {q(t, .9):6.2f}" if t else f"{'—':>8s} {'—':>6s}" for t in ttfts)
            print(f"   {name:34s} {hit:>9s} {cells}")

        print(hdr)
        row("measured full", "—", [[x["ttft_s"] for x in meas[f"full-{ds}"].get(r, [])] for r in RATES])
        row("measured blend 2a (24 GB)", "", [[x["ttft_s"] for x in meas[f"blend-r0.16-cpu24-st-{ds}"].get(r, [])]
                                          for r in RATES])
        for gib, label in ((24, "24 GiB (check vs measured)"), (100, "100 GiB"), (200, "200 GiB"), (10**6, "all chunks")):
            cap = int(gib * 1024 / MIB_PER_CHUNK)
            hp = per_request(reqs, cap, 1000 + 1000 * len(RATES))
            for bw, bwl in ((None, "RAM"), (4.8e9, "NVMe 4.8 GB/s"), (2.0e9, "disk 2.0 GB/s")):
                if gib == 24 and bw:
                    continue
                res, hits, sf, sp = [], [], [], []
                for k, rate in enumerate(RATES):
                    idx = range(1000 + k * 1000, 2000 + k * 1000)
                    arrive = np.cumsum(np.random.default_rng(k).exponential(1.0 / rate, 1000))
                    s_b = [rng.choice(pool[hp[i][0]]) + (loaded[hp[i][0]] * KV_B_PER_TOK / bw if bw else 0)
                           for i in idx]
                    hits += [hp[i][0] for i in idx]
                    res.append(fifo(arrive, s_b))
                    if bw is None:
                        s_f = [rng.choice(fu) for _ in idx]
                        s_p = [s * (1 - lfrac[hp[i][1]]) if hp[i][1] else s for s, i in zip(s_f, idx)]
                        sf.append(fifo(arrive, s_f))
                        sp.append(fifo(arrive, s_p))
                row(f"blend {label}, {bwl}", f"{sum(hits) / (6 * len(hits)):.1%}", res)
                if bw is None:
                    pre = sum(hp[i][1] for i in range(1000, 1000 + 1000 * len(RATES))) / (6000 * len(RATES))
                    row(f"  model full ({label})", "—", sf)
                    row(f"  prefix ideal, paper ({label})", f"{pre:.1%}", sp)


if __name__ == "__main__":
    main()
