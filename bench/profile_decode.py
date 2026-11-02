"""Round 3 profile (PLAN.md; user 2026-11-02): where does a decode step of a configuration spend its GPU time?

Batch of --batch prompts of --ctx tokens of real text (MuSiQue r15 contexts, data/quality/musique_r15.jsonl: real text,
since random token ids decode ~24 % faster, reports/tune_full.md), generated twice under torch.profiler (CUPTI kernel
trace; ncu is blocked on vast, docs/environment.md): once with 1 output token (prefill only) and once with 1 + --gen
tokens. Decode time per kernel group = second run - first run, divided by --gen steps. Engine flags = the round-0/2
start configuration except prefix caching OFF (the two runs must both prefill).
  python bench/profile_decode.py --tag full
  python bench/profile_decode.py --tag c11 --kv-dtype turboquant_4bit_nc --marlin-input fp8
Writes results/round3/profile_<tag>.json (+ per-kernel table on stdout).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "infra"))

GROUPS = [   # (group, regex on the kernel name), first match wins
    ("attn_tq_decode", r"_tq_decode_stage1|tq_decode|_fwd_kernel_stage2"),
    ("attn_tq_store", r"turboquant_store|_tq_store|tq_fused_store"),
    ("attn_tq_prefill_dequant", r"_tq_full_dequant|dequant_kv"),
    ("attn_flash", r"flash|fmha|FlashAttn"),
    ("moe_marlin", r"[Mm]arlin.*[Mm]oe|moe.*[Mm]arlin|fused_marlin_moe"),
    ("gemm_marlin", r"[Mm]arlin"),
    ("moe_route_align", r"moe_align|topk|moe_sum|count_and_sort|fused_topk|grouped_topk|router"),
    ("act_quant", r"quant|fp8|scaled_fp8|per_token"),
    ("gemm_other", r"gemm|cutlass|sm80_|sm89_|ampere|cublas|matmul"),
    ("norm_rope_act", r"rms|norm|rotary|silu|act_and_mul|gelu"),
    ("sampling_misc", r".*"),
]


def group_of(name):
    for g, rx in GROUPS:
        if re.search(rx, name):
            return g
    return "sampling_misc"


def kernel_times(prof):
    out = {}
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if t and getattr(e, "device_type", None) is not None and str(e.device_type).endswith("CUDA"):
            out[e.key] = (out.get(e.key, (0.0, 0))[0] + t, out.get(e.key, (0.0, 0))[1] + e.count)
    return out   # name -> (us, count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--marlin-input", choices=["fp8"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2900)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--eager", action="store_true", help="enforce_eager (no CUDA graphs)")
    ap.add_argument("--engine", default='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, '
                    '"max_num_batched_tokens": 2048, "max_num_seqs": 16}')
    a = ap.parse_args()
    if a.marlin_input:
        os.environ["VLLM_MARLIN_INPUT_DTYPE"] = a.marlin_input
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import SamplingParams
    from common import make_llm
    from ckpt import atomic_write

    kw = {**json.loads(a.engine), "enable_prefix_caching": False, "enforce_eager": a.eager}
    if a.kv_dtype != "auto":
        kw["kv_cache_dtype"] = a.kv_dtype
    llm = make_llm(**kw)
    tok = llm.get_tokenizer()
    rows = [json.loads(l) for l in open(ROOT / "data/quality/musique_r15.jsonl")]
    prompts = []
    for r in rows:
        ids = tok.encode("".join(r["chunks"]), add_special_tokens=False)
        if len(ids) >= a.ctx:
            prompts.append({"prompt_token_ids": ids[:a.ctx]})
        if len(prompts) == 2 * a.batch:
            break
    assert len(prompts) == 2 * a.batch, f"only {len(prompts)} contexts >= {a.ctx} tokens"
    sp1 = SamplingParams(max_tokens=1, temperature=0)
    spn = SamplingParams(max_tokens=1 + a.gen, temperature=0, ignore_eos=True)
    llm.generate(prompts[:2], spn, use_tqdm=False)   # warm-up (compile, graphs)
    res = {}
    for name, ps, sp in (("prefill", prompts[:a.batch], sp1), ("prefill_decode", prompts[a.batch:], spn)):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            llm.generate(ps, sp, use_tqdm=False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        res[name] = {"wall_s": wall, "kernels": kernel_times(prof)}
    dec = {}
    for k in set(res["prefill"]["kernels"]) | set(res["prefill_decode"]["kernels"]):
        d = res["prefill_decode"]["kernels"].get(k, (0, 0))[0] - res["prefill"]["kernels"].get(k, (0, 0))[0]
        dec[k] = d / a.gen / 1000.0   # ms per decode step
    groups = {}
    for k, v in dec.items():
        groups[group_of(k)] = groups.get(group_of(k), 0.0) + v
    wall_step = (res["prefill_decode"]["wall_s"] - res["prefill"]["wall_s"]) / a.gen * 1000
    out = {"tag": a.tag, "args": vars(a), "engine": kw, "wall_ms_per_decode_step": wall_step,
           "gpu_ms_per_decode_step": sum(dec.values()), "groups_ms": dict(sorted(groups.items(), key=lambda x: -x[1])),
           "top_kernels_ms": dict(sorted(dec.items(), key=lambda x: -x[1])[:40]), "raw": res}
    d = ROOT / "results/round3"
    d.mkdir(parents=True, exist_ok=True)
    atomic_write(d / f"profile_{a.tag}.json", json.dumps(out, indent=1))
    print(f"[profile] {a.tag}: batch {a.batch} ctx {a.ctx}: wall {wall_step:.1f} ms/step, kernels "
          f"{out['gpu_ms_per_decode_step']:.1f} ms/step")
    for g, v in out["groups_ms"].items():
        print(f"  {g:24s} {v:8.2f} ms/step")
    for k, v in list(out["top_kernels_ms"].items())[:15]:
        print(f"  {v:8.3f}  {k[:110]}")


if __name__ == "__main__":
    main()
