"""P1.1 smoke test + memory budget, P1.2 microbenchmarks (H1, H2). One process per (dtype, rep).

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/profiling/p1_layers.py --act w4a16 --rep 0
  VLLM_MARLIN_INPUT_DTYPE=fp8 ... --act fp8 --rep 0         (W4A8-FP8 Marlin, vLLM PR #24722)

Records (results/p1_layers/*.jsonl, resumable by key):
  mem-<act>             weights / KV-cache budget as vLLM allocated them (G1: memory budget)
  smoke-<act>-<i>       3 musique cases, full prefill, output + F1 (sanity that W4A16 runs and answers)
  moe-<act>-L<l>-T<t>   CUDA-event time of one MoE block (layer.mlp) on T random tokens   -> H1
  attnproj-<act>-T<t>   qkv_proj + o_proj of one layer on T tokens                          -> per-layer budget
  prefill-<act>-T<t>    wall time of a full prefill of T tokens (max_tokens=1), MFU          -> H2

MFU formula (PLAN.md "Công thức H2"): FLOP = 2 * 2.73e9 * T + 393216 * T^2 (attention: 48 layers x 32 heads
x 128 dim x 2 matmuls x 2 FLOP x T^2/2), peak 121e12 (L4 datasheet dense FP16 tensor). Wall time includes
scheduling and sampling of one token, so this MFU is a lower bound.
"""
import argparse
import os
import random
import time

import torch

from bench.common import Ledger, cuda_time, env_meta, gpu_log, load_quality, make_llm, tokenize_chunks
from bench.metrics import f1_max

TOKENS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
PREFILL = [512, 1024, 2048, 3072, 4096, 6144, 8192]
ACTIVE_PARAMS, ATTN_COEF, PEAK = 2.73e9, 393216, 121e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", choices=["w4a16", "fp8"], required=True)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "needs the model in this process"
    assert (os.environ.get("VLLM_MARLIN_INPUT_DTYPE") == "fp8") == (a.act == "fp8")
    tag = f"{a.act}{'-eager' if a.eager else ''}-r{a.rep}"
    led = Ledger("p1_layers", meta={**env_meta(), "act": a.act, "eager": a.eager, "rep": a.rep})
    with gpu_log(f"p1_layers-{tag}") as glog:
        t0 = time.time()
        llm = make_llm(enforce_eager=a.eager)
        load_s = time.time() - t0
        eng = llm.llm_engine
        cfg = eng.vllm_config
        tok = llm.get_tokenizer()

        if not led.done(f"mem-{tag}"):
            cc = cfg.cache_config
            free, total = torch.cuda.mem_get_info()
            wbytes = llm.apply_model(lambda m: sum(p.numel() * p.element_size() for p in m.parameters())
                                     + sum(b.numel() * b.element_size() for b in m.buffers()))[0]
            led.add(f"mem-{tag}", {"kind": "mem", "weights_gib": wbytes / 2**30, "num_gpu_blocks": cc.num_gpu_blocks,
                                   "block_size": cc.block_size, "kv_tokens": cc.num_gpu_blocks * cc.block_size,
                                   "gpu_mem_util": cfg.cache_config.gpu_memory_utilization,
                                   "free_gib_after_init": free / 2**30, "total_gib": total / 2**30,
                                   "engine_init_s": load_s, "gpu_log": glog})

        from vllm import SamplingParams
        rows = load_quality("musique", limit=3)
        for i, row in enumerate(rows):
            key = f"smoke-{tag}-{i}"
            if led.done(key):
                continue
            ids = sum(tokenize_chunks(tok, row), [])
            out = llm.generate([{"prompt_token_ids": ids}], SamplingParams(temperature=0, max_tokens=32),
                               use_tqdm=False)[0].outputs[0].text
            led.add(key, {"kind": "smoke", "prompt_tokens": len(ids), "output": out,
                          "answers": row["answers"], "f1": f1_max(out, row["answers"], tok)})

        from vllm.forward_context import set_forward_context

        def bench_layers(model):
            res = []
            layers = model.model.layers
            hd = model.config.hidden_size
            for t in TOKENS:
                h = torch.randn(t, hd, device="cuda", dtype=torch.bfloat16) * 0.5
                with set_forward_context(None, cfg, num_tokens=t):
                    for l in (0, 24, 47):
                        res.append(("moe", l, t, cuda_time(lambda: layers[l].mlp(h))))
                    a_ = layers[0].self_attn
                    o_in = torch.randn(t, a_.q_size, device="cuda", dtype=torch.bfloat16)
                    res.append(("attnproj", 0, t, cuda_time(lambda: (a_.qkv_proj(h), a_.o_proj(o_in)))))
            return res

        if not all(led.done(f"moe-{tag}-L0-T{t}") for t in TOKENS):
            with torch.inference_mode():
                for kind, l, t, tm in llm.apply_model(bench_layers)[0]:
                    key = f"{kind}-{tag}-L{l}-T{t}" if kind == "moe" else f"{kind}-{tag}-T{t}"
                    if not led.done(key):
                        led.add(key, {"kind": kind, "layer": l, "tokens": t, "experts_per_token": 8,
                                      "tokens_per_expert_uniform": t * 8 / 128, **tm, "gpu_log": glog})

        rng = random.Random(0)
        vocab = tok.vocab_size
        for t in PREFILL:
            key = f"prefill-{tag}-T{t}"
            if led.done(key):
                continue
            ids = [rng.randrange(1000, vocab - 1000) for _ in range(t)]
            sp = SamplingParams(temperature=0, max_tokens=1)
            for _ in range(2):
                llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
            ts = []
            for _ in range(7):
                torch.cuda.synchronize()
                s = time.perf_counter()
                llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - s) * 1e3)
            ts.sort()
            flop = 2 * ACTIVE_PARAMS * t + ATTN_COEF * t * t
            led.add(key, {"kind": "prefill", "tokens": t, "ms_p50": ts[3], "ms_p10": ts[0], "ms_p90": ts[-1],
                          "flop": flop, "mfu_lower_bound": flop / (ts[3] / 1e3) / PEAK, "gpu_log": glog})
    led.close()


if __name__ == "__main__":
    main()
