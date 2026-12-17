"""Round 3 (user 2026-12-17): is the decode-step MoE (Marlin) at the memory-bandwidth wall?

Counts, per decode step and per layer, how many DISTINCT experts the batch routes to, so that
  minimum weight bytes per step = sum over layers of (distinct experts x bytes of one expert)
and effective MoE bandwidth = those bytes / MoE kernel time of the same batch (profile_decode.py, same job + machine).
Near the measured VRAM copy bandwidth (231 GB/s, docs/environment.md) => memory bound; well below => either the kernel
reads more than the minimum or it is latency bound (only ncu tells these apart).

Same batch as profile_decode.py's "prefill_decode" run (prompts[batch:2*batch] of MuSiQue r15, --ctx tokens each,
1 + --gen tokens, greedy, ignore_eos). Expert ids come from vLLM's router capture hook (BaseRouter.set_capture_fn,
vllm/model_executor/layers/fused_moe/router/base_router.py:184,296 in v0.31.0; the hook vLLM's own
enable_return_routed_experts binds, routed_experts_capturer.py bind_routed_experts_capturer), here in eager mode so the
Python hook runs every step. Routing does not depend on CUDA graphs; the timing comes from the profile_decode.py run.
A step with exactly --batch tokens counts as a pure decode step (all requests past prefill; a prefill chunk of exactly
that size is unlikely and would show up as an outlier).
Bytes of one expert = sum of the safetensors tensor sizes under model.layers.<L>.mlp.experts.<E>. (packed weights +
scales + shapes), read from the file headers of MODEL_DIR.
  TQGQA=fp16 python bench/profiling/moe_routing.py --tag c11_gqa --kv-dtype turboquant_4bit_nc --marlin-input fp8
Writes results/round3/moe_routing_<tag>.json.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra"))

STEPS = []   # one dict per forward pass: {"n": tokens, "layers": {layer: ids tensor (cpu) or distinct count}}
SMALL = 64   # steps of at most this many tokens keep their raw ids (a decode step of --batch; padding would show here)


def expert_bytes(model_dir):
    """{layer: [bytes of expert 0, 1, ...]} from the safetensors headers (8-byte LE length + JSON)."""
    rx = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.")
    out = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            m = rx.match(k)
            if m and isinstance(v, dict):
                L, E = int(m.group(1)), int(m.group(2))
                b = v["data_offsets"][1] - v["data_offsets"][0]
                out.setdefault(L, {}).setdefault(E, 0)
                out[L][E] += b
    return {L: [d[E] for E in sorted(d)] for L, d in sorted(out.items())}


def summarize(steps, eb, batch, E=128, k=8):
    """Distinct experts per (pure decode step, layer) and the minimum weight bytes per step."""
    small = [s for s in steps if s["n"] <= SMALL and len(s["layers"]) == len(eb)]
    dec = [s for s in small if s["n"] == batch]
    layers = sorted(eb)
    one = {L: sum(eb[L]) / len(eb[L]) for L in layers}   # mean bytes of one expert of layer L
    distinct = [[int(s["layers"][L].unique().numel()) for L in layers] for s in dec]   # [step][layer]
    bytes_step = sorted(sum(d * one[L] for d, L in zip(row, layers)) for row in distinct)
    n = len(bytes_step)
    return {
        "steps_total": len(steps), "step_sizes": [s["n"] for s in steps], "decode_steps": len(dec),
        "expert_bytes_per_layer_mean": one, "expert_mb_mean": sum(one.values()) / len(one) / 1e6,
        "expert_bytes_min_max": [min(min(v) for v in eb.values()), max(max(v) for v in eb.values())],
        "distinct_per_layer_mean": [sum(r[i] for r in distinct) / n for i in range(len(layers))] if n else [],
        "distinct_mean": sum(map(sum, distinct)) / (n * len(layers)) if n else None,
        # reference: the batch's batch x top-k picks independent and uniform over E experts
        "distinct_uniform_reference": E * (1 - (1 - k / E) ** batch),
        "min_weight_bytes_per_step": {"mean": sum(bytes_step) / n, "p10": bytes_step[n // 10],
                                      "p90": bytes_step[n * 9 // 10]} if n else None,
        "distinct_per_step_layer": distinct,
        "small_steps_n": [s["n"] for s in small],
        "ids_small_steps": [[s["layers"][L].tolist() for L in layers] for s in small],   # [step][layer][token][k]
    }

def bind(model, batch):
    """Attach a capture fn to every MoE router (in layer order); returns the number bound."""
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    seen, routers = set(), []
    for name, m in model.named_modules():
        r = getattr(m, "router", None)
        if isinstance(r, BaseRouter) and id(r) not in seen:
            seen.add(id(r))
            li = re.search(r"layers\.(\d+)\.", name)
            routers.append((int(li.group(1)) if li else len(routers), r))
    first = min(L for L, _ in routers)

    def make(L):
        def fn(topk_ids):
            if L == first:
                STEPS.append({"n": int(topk_ids.shape[0]), "layers": {}})
            s = STEPS[-1]
            # small (decode-sized) steps keep the raw ids for later analysis; prefill chunks only the distinct count
            s["layers"][L] = topk_ids.to("cpu", copy=True) if topk_ids.shape[0] <= SMALL else int(
                topk_ids.unique().numel())
        return fn

    for L, r in routers:
        r.set_capture_fn(make(L))
    return len(routers)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--marlin-input", choices=["fp8"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2900)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--engine", default='{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, '
                    '"max_num_batched_tokens": 2048, "max_num_seqs": 16}')
    a = ap.parse_args()
    if a.marlin_input:
        os.environ["VLLM_MARLIN_INPUT_DTYPE"] = a.marlin_input
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # the hook and STEPS live in this process
    from vllm import SamplingParams
    from bench.common import MODEL_DIR, make_llm
    from ckpt import atomic_write

    eb = expert_bytes(MODEL_DIR)
    assert len(eb) == 48 and all(len(v) == 128 for v in eb.values()), {L: len(v) for L, v in eb.items()}
    kw = {**json.loads(a.engine), "enable_prefix_caching": False, "enforce_eager": True}
    if a.kv_dtype != "auto":
        kw["kv_cache_dtype"] = a.kv_dtype
    llm = make_llm(**kw)
    nb = llm.apply_model(lambda m: bind(m, a.batch))
    print(f"[moe_routing] capture bound on {nb} routers", flush=True)
    assert nb == [48], nb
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
    spn = SamplingParams(max_tokens=1 + a.gen, temperature=0, ignore_eos=True)
    STEPS.clear()
    llm.generate(prompts[a.batch:], spn, use_tqdm=False)   # = profile_decode.py's "prefill_decode" batch

    out = {"tag": a.tag, "args": vars(a), "engine": kw, "model_dir": MODEL_DIR, **summarize(STEPS, eb, a.batch)}
    atomic_write(ROOT / f"results/round3/moe_routing_{a.tag}.json", json.dumps(out))
    w = out["min_weight_bytes_per_step"]
    if w is None:
        sys.exit(f"[moe_routing] no pure decode step of {a.batch} tokens; step sizes {out['step_sizes'][:60]}")
    print(f"[moe_routing] {a.tag}: {out['steps_total']} steps, {out['decode_steps']} pure decode steps of {a.batch}; "
          f"distinct experts per layer {out['distinct_mean']:.1f} (uniform-random reference "
          f"{out['distinct_uniform_reference']:.1f}); min weight bytes per step {w['mean'] / 1e9:.2f} GB "
          f"(p10 {w['p10'] / 1e9:.2f}, p90 {w['p90'] / 1e9:.2f}); one expert {out['expert_mb_mean']:.3f} MB")


if __name__ == "__main__":
    main()
