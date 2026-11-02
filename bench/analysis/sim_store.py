"""Offline LRU simulation of the KV store on the Fig. 14 extended workload (no GPU, no model).

  python3 bench/analysis/sim_store.py > 682f7f0:results/sim_store_2026-10-18.txt

Question: what chunk hit rate can the blend path reach once lookup is per segment (A14 fixed), as a function of
store capacity, and what does today's prefix-matching lookup reach? Each request touches its 6 chunk ids in
order; a chunk is a hit if it is in the store when the request arrives; after the request all 6 are inserted /
refreshed (LRU). Only chunk segments are counted (the shared instruction head and the query are not).

Capacity in chunks: one 512-token chunk = 512 x 96 KiB (FP16 KV, CLAUDE.md) = 48 MiB; LMCache CPU store 8 GB holds
~170 chunks (682f7f0:archive/lmcache_proto/reports/phase1_summary.md:62). Simplifications (OUR CHOICES): exact LRU over whole chunks (LMCache
evicts per layer key, v1/storage_backend/local_cpu_backend.py), no query segments in the store (they are today,
A22), every chunk stored after its request (today it is not for middle misses / split prefills, A16/A17).
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB_PER_CHUNK = 512 * 96 / 1024


def simulate(reqs, cap, lo, hi):
    lru = collections.OrderedDict()
    hit = prefix = tot = 0
    for i, cs in enumerate(reqs[:hi]):
        h = [c in lru for c in cs]
        if i >= lo:
            hit += sum(h)
            tot += len(cs)
            for x in h:
                if not x:
                    break
                prefix += 1
        for c in cs:
            lru[c] = 1
            lru.move_to_end(c)
            while len(lru) > cap:
                lru.popitem(last=False)
    return hit / tot, prefix / tot


def main():
    print("ds       store_GiB  cap_chunks  window      chunk_hit(per-segment)  prefix_hit(today)")
    for ds in ["musique", "wikimqa"]:
        reqs = [json.loads(l)["chunk_ids"] for l in open(ROOT / "data/workload" / ds / "extended.jsonl")]
        for hi in (2000, 6000):
            u = {c for r in reqs[:hi] for c in r}
            print(f"{ds:8} unique chunks in first {hi}: {len(u)} = {len(u) * MIB_PER_CHUNK / 1024:.0f} GiB")
        for gib in (8, 24, 40, 10**6):
            cap = int(gib * 1024 / MIB_PER_CHUNK)
            for lo, hi in ((1000, 2000), (1000, 6000)):
                h, p = simulate(reqs, cap, lo, hi)
                g = "inf" if gib >= 10**6 else gib
                print(f"{ds:8} {g:>9}  {cap if gib < 10**6 else 'inf':>10}  {lo}-{hi:<6}  {h:22.1%}  {p:17.1%}")


if __name__ == "__main__":
    main()
