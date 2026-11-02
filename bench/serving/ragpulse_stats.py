"""Distribution of retrieved passages per request in the RAGPulse trace (Wang et al., arXiv 2511.12979 v1;
github.com/flashserve/RAGPulse @ 7da286b, data/0_trace.jsonl + 2_passages.jsonl, MIT). Counts len(passages_ids)
and their token total; also input/output length.  python3 -I bench/serving/ragpulse_stats.py data/raw/ragpulse"""
import collections, json, statistics, sys
from pathlib import Path

d = Path(sys.argv[1])
plen = {r["passage_id"]: r["token_length"] for r in map(json.loads, open(d / "2_passages.jsonl"))}
rows = [json.loads(l) for l in open(d / "0_trace.jsonl")]
k = [len(r["hash_ids"]["passages_ids"]) for r in rows]
ptok = [sum(plen.get(p, 0) for p in r["hash_ids"]["passages_ids"]) for r in rows]
miss = sum(p not in plen for r in rows for p in r["hash_ids"]["passages_ids"])
n = len(rows)
print(f"requests {n}, passage ids missing from 2_passages: {miss}")
c = collections.Counter(k)
print("passages/request: share")
for kk in sorted(c):
    print(f"  {kk:3}: {c[kk]:6} ({c[kk] / n:6.1%})")
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
for name, xs in [("passages/request", k), ("passage tokens/request", ptok),
                 ("input_length", [r["input_length"] for r in rows]), ("output_length", [r["output_length"] for r in rows]),
                 ("tokens/passage", list(plen.values()))]:
    print(f"{name:24} mean {statistics.mean(xs):8.1f}  p50 {q(xs, .5):6}  p90 {q(xs, .9):6}  p99 {q(xs, .99):6}  max {max(xs)}")
wp = [r for r in rows if r["hash_ids"]["passages_ids"]]
print(f"requests with >=1 passage: {len(wp)} ({len(wp) / n:.1%}); among them passages mean "
      f"{statistics.mean(len(r['hash_ids']['passages_ids']) for r in wp):.2f}")
