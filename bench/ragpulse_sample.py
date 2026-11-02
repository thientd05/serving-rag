"""How representative are the nested probe samples (first n rows of the shuffled RAGPulse trace, bench/ragpulse.py)
of the whole trace (plain shuffle vs the stratified order that is used)? Prints mean / p50 / p90 / p99 of input and output lengths and the share of requests with retrieved
passages, for the whole trace and for the n of each grid rate (serve2a.grid_n, --per 300, 600 s).
  python3 bench/ragpulse_sample.py > results/ragpulse_sample_<date>.txt
"""
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ragpulse  # noqa: E402
from serve2a import grid_n, grid_rate  # noqa: E402


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def line(name, rs):
    i = [r["input_length"] for r in rs]
    o = [r["output_length"] for r in rs]
    pas = sum(bool(r["hash_ids"]["passages_ids"]) for r in rs) / len(rs)
    se = st.stdev(o) / len(o) ** 0.5
    return (f"{name:>22} n={len(rs):6}  in mean {st.mean(i):6.0f} p50 {q(i, .5):6} p90 {q(i, .9):6} p99 {q(i, .99):6}"
            f"  out mean {st.mean(o):5.0f} (se {se:4.0f}) p50 {q(o, .5):5} p90 {q(o, .9):5}  passages {pas:.2f}")


allr = ragpulse.rows()
print(line("whole trace", allr))
for name, order in (("plain shuffle", ragpulse.shuffled()), ("stratified (used)", ragpulse.ordered())):
    print(f"--- {name}, seed {ragpulse.SHUFFLE_SEED}")
    for j in (16, 18, 20, 22, 24, 28, 32, 40):
        print(line(f"{grid_rate(j)} req/s first", order[:grid_n(j, 300, 600)]))
