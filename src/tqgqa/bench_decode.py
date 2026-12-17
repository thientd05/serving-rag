"""Microbenchmark of TurboQuant decode attention for one layer (round 3): vLLM v0.31.0's
triton_turboquant_decode_attention vs tqgqa stage 1 variants (+ vLLM stage 2), on a real TurboQuant cache written by
vLLM's store kernel (tests/tqgqa/test_decode.py _setup). Shapes: Qwen3-30B-A3B (32 Q / 4 KV heads, head_dim 128,
docs/config.md), block 32, NUM_KV_SPLITS 32 (vLLM's default max_num_kv_splits), batch x context sweep.
CUDA-event timing, median of --iters after warm-up; also the effective bandwidth = packed KV bytes read / time
(the packed cache is the only operand that grows with batch x context).
  python src/tqgqa/bench_decode.py [--dtype turboquant_4bit_nc] [--tag T] -> results/round3/bench_decode_<dtype>[_T].json
  (--tag: a new file instead of overwriting an earlier run's; a laptop run once overwrote the L4 file, 2026-12-18)
"""
import argparse
import json
import random
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))   # tests/ is not an installed package (pyproject.toml)
sys.path.insert(0, str(ROOT / "infra"))
from tests.tqgqa.test_decode import _ours, _ref, _setup  # noqa: E402

VARIANTS = {   # name -> kwargs of tests.tqgqa.test_decode._ours
    "gqa_ieee_kv16_w4": dict(dot_precision="ieee", block_kv=16, num_warps=4),
    "gqa_tf32_kv16_w4": dict(dot_precision="tf32", block_kv=16, num_warps=4),
    "gqa_fp16_kv16_w4": dict(dot_precision="fp16", block_kv=16, num_warps=4),
    "gqa_fp16_kv32_w4": dict(dot_precision="fp16", block_kv=32, num_warps=4),
    "gqa_fp16_kv64_w4": dict(dot_precision="fp16", block_kv=64, num_warps=4),
    "gqa_fp16_kv32_w8": dict(dot_precision="fp16", block_kv=32, num_warps=8),
    "gqa_fp16_kv16_w2": dict(dot_precision="fp16", block_kv=16, num_warps=2),
    # CUDA port of the same stage 1 (decode_cuda.py, user 2026-12-18): fp32 FMA, K/V tiles fp32 / fp16 in shared memory
    "cuda_f32tiles": dict(impl="cuda", half_tiles=False),
    "cuda_f16tiles": dict(impl="cuda", half_tiles=True),
    # v2: tensor cores (mma.sync m16n8k8), warp-independent tiles of 8 * nb tokens, warps per (b, kv head, split)
    **{f"mma_w{w}_nb{nb}": dict(impl="cuda_mma", warps=w, nb=nb) for w in (1, 2, 4) for nb in (2, 4)},
    **{f"mmak16_w{w}_nb{nb}": dict(impl="cuda_mma", warps=w, nb=nb, k16=True) for w in (1, 2, 4) for nb in (2, 4)},
}


def timed(fn, iters):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return st.median(ts)


def sweep(a):
    """Round-3 tuning of the GQA kernel's launch (fp16 dots): BLOCK_KV x num_warps x num_stages x NUM_KV_SPLITS at
    the batch sizes of the new knee (max_num_seqs 32, reports/round3.md §9). -> results/round3/sweep_<dtype>.json"""
    import itertools
    from ckpt import atomic_write
    rows = []
    for B in (int(x) for x in a.batches.split(",")):
        stp = _setup(a.dtype, B, [a.ctx] * B)
        cfg, kv = stp[0], stp[3]
        nbytes = B * a.ctx * kv.shape[2] * cfg.slot_size_aligned
        ref = _ref(*stp).float()
        r = {"B": B, "ctx": a.ctx, "kv_bytes": nbytes, "vllm_ms": timed(lambda: _ref(*stp), a.iters), "var": {}}
        for kvb, w, nst, S in itertools.product((8, 16, 32), (2, 4, 8), (1, 2, 3), (8, 16, 32)):
            name = f"kv{kvb}_w{w}_st{nst}_s{S}"
            kw = dict(dot_precision="fp16", block_kv=kvb, num_warps=w, num_stages=nst)
            try:
                err = (_ours(*stp, S=S, **kw).float() - ref).abs().max().item()
                r["var"][name] = {"ms": timed(lambda: _ours(*stp, S=S, **kw), a.iters), "max_abs_err": err}
            except Exception as e:   # noqa: BLE001 (out of shared memory / registers on this GPU)
                r["var"][name] = {"error": repr(e)[:160]}
        rows.append(r)
        ok = sorted((v["ms"], k) for k, v in r["var"].items() if "ms" in v)
        print(f"B={B:2d}: vLLM {r['vllm_ms']:.3f} ms; best " + ", ".join(
            f"{k} {ms:.3f} ({nbytes / ms / 1e6:.0f} GB/s, err {r['var'][k]['max_abs_err']:.1e})" for ms, k in ok[:5]),
            flush=True)
    d = ROOT / "results/round3"
    d.mkdir(parents=True, exist_ok=True)
    atomic_write(d / f"sweep_{a.dtype}{'_' + a.tag if a.tag else ''}.json",
                 json.dumps({"gpu": torch.cuda.get_device_name(), "dtype": a.dtype, "rows": rows}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="turboquant_4bit_nc")
    ap.add_argument("--batches", default="1,4,8,12,16")
    ap.add_argument("--ctx", type=int, default=2900)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--splits", default="4,8,16,32,64", help="NUM_KV_SPLITS values for vLLM's own kernel")
    ap.add_argument("--sweep", action="store_true", help="launch-parameter sweep of the GQA kernel (fp16)")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    ap.add_argument("--rounds", type=int, default=1, help="interleaved timing rounds per variant (random order)")
    ap.add_argument("--only", default="", help="comma-separated variant-name prefixes to run (default: all)")
    a = ap.parse_args()
    if a.sweep:
        return sweep(a)
    from ckpt import atomic_write
    rows = []
    for B in (int(x) for x in a.batches.split(",")):
        stp = _setup(a.dtype, B, [a.ctx] * B)
        cfg, kv = stp[0], stp[3]
        nbytes = B * a.ctx * kv.shape[2] * cfg.slot_size_aligned
        ref = _ref(*stp).float()
        r = {"B": B, "ctx": a.ctx, "kv_bytes": nbytes, "vllm_ms": timed(lambda: _ref(*stp), a.iters)}
        # vLLM's own kernel at other split counts: a config flag, attention_config.tq_max_kv_splits_for_cuda_graph
        # (vllm/config/attention.py:64 v0.31.0, default 32) = round-3 rung 1 (flags) before any kernel of ours
        r["vllm_splits"] = {}
        for S in (int(x) for x in a.splits.split(",") if x):
            err = (_ref(*stp, S=S).float() - ref).abs().max().item()
            r["vllm_splits"][S] = {"ms": timed(lambda: _ref(*stp, S=S), a.iters), "max_abs_err": err}
        names = [n for n in VARIANTS if not a.only or any(n.startswith(x) for x in a.only.split(","))]
        for name in list(names):
            try:
                err = (_ours(*stp, **VARIANTS[name]).float() - ref).abs().max().item()
                r[name] = {"max_abs_err": err, "rounds": []}
            except Exception as e:   # noqa: BLE001 (a variant that does not compile on this GPU)
                r[name] = {"error": repr(e)[:200]}
                names.remove(name)
        # --rounds > 1: every round times every variant once, in a fresh random order (seeded by B and round), so a
        # slow phase of the GPU (clocks, a noisy neighbour) hits all variants alike; ms = median over rounds
        for rd in range(a.rounds):
            order = list(names)
            random.Random(B * 1000 + rd).shuffle(order)
            for name in order:
                kw = VARIANTS[name]
                r[name]["rounds"].append(timed(lambda: _ours(*stp, **kw), a.iters))
        for name in names:
            r[name]["ms"] = st.median(r[name]["rounds"])
        rows.append(r)
        best = min((v["ms"], k) for k, v in r.items() if isinstance(v, dict) and "ms" in v)
        print(f"B={B:2d} ctx {a.ctx}: vLLM {r['vllm_ms']:.3f} ms ({nbytes / r['vllm_ms'] / 1e6:.1f} GB/s); "
              f"best {best[1]} {best[0]:.3f} ms ({nbytes / best[0] / 1e6:.1f} GB/s); vLLM by splits "
              + ", ".join(f"{S}: {v['ms']:.3f}" for S, v in r["vllm_splits"].items()), flush=True)
    out = {"gpu": torch.cuda.get_device_name(), "dtype": a.dtype, "rows": rows}
    d = ROOT / "results/round3"
    d.mkdir(parents=True, exist_ok=True)
    atomic_write(d / f"bench_decode_{a.dtype}{'_' + a.tag if a.tag else ''}.json", json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
