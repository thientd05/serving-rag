"""Win rule of the CUDA port of the TQGQA stage 1 (reports/round3.md §15b, fixed 2026-12-18 before iteration 2):
a CUDA variant beats the Triton kernel when, on the sum over B 8 / 16 / 32, it is >= 5 % faster than the best Triton
config (gqa_fp16_kv16_w4 / _w2, median over rounds) AND faster than it in >= 6 of the 7 interleaved rounds.
  python bench/analysis/cuda_port_rule.py results/round3/bench_decode_turboquant_4bit_nc_<tag>.json
"""
import json
import statistics as st
import sys

BS = (8, 16, 32)


def main(path):
    d = json.load(open(path))
    rows = {r["B"]: r for r in d["rows"] if r["B"] in BS}
    names = [k for k, v in rows[BS[0]].items() if isinstance(v, dict) and "rounds" in v and v["rounds"]]
    R = min(len(rows[B][n]["rounds"]) for B in BS for n in names)
    per_round = {n: [sum(rows[B][n]["rounds"][i] for B in BS) for i in range(R)] for n in names}
    med = {n: sum(rows[B][n]["ms"] for B in BS) for n in names}
    tri = [n for n in names if n.startswith("gqa_")]
    best_tri = min(tri, key=med.get)
    print(f"{d['gpu']}  rounds {R}  best Triton {best_tri}: sum B{BS} = {med[best_tri]:.3f} ms")
    print(f"{'variant':22s} {'sum ms':>8s} {'vs Triton':>9s} {'wins':>5s}  per B (median ms)")
    for n in sorted(names, key=med.get):
        wins = sum(a < b for a, b in zip(per_round[n], per_round[best_tri]))
        gain = 1 - med[n] / med[best_tri]
        ok = (not n.startswith("gqa_")) and gain >= 0.05 and wins >= 6
        print(f"{n:22s} {med[n]:8.3f} {gain * 100:+8.1f}% {wins:3d}/{R}  "
              + " ".join(f"{rows[B][n]['ms']:.3f}" for B in BS)
              + f"  err {max(rows[B][n]['max_abs_err'] for B in BS):.1e}" + ("  WIN" if ok else ""))
    sd = {n: st.pstdev(per_round[n]) / st.mean(per_round[n]) for n in names}
    print("round-to-round spread (std/mean of the per-round sums): "
          + ", ".join(f"{n} {sd[n] * 100:.1f}%" for n in sorted(names, key=med.get)[:4]))


if __name__ == "__main__":
    main(sys.argv[1])
