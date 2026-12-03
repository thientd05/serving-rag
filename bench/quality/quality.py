"""Quality + TTFT per request on the chunked QA sets (evaluation protocol of CacheBlend §7.1: prompts, F1, chunking).

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/quality/quality.py --system full_sep --ds musique_r15 --exp quality_r15

Systems:
  full       vLLM, prefix caching off, prompt = chunks concatenated (as the CB evaluation scripts)
  full_sep   same, with the separator SEP_STR between chunks (every round-0..3 quality row)
  prefix     vLLM APC: before each request the prefix + first chunk is prefilled once, then the full prompt is timed
TTFT = first_token_ts - scheduled_ts of the request (engine timestamps), as CB first_token_time -
first_scheduled_time (example/blend_musique.py:110).
"""
import argparse
import os
import sys
import time

from bench.common import Ledger, env_meta, gpu_log, load_quality, make_llm, tokenize_chunks  # noqa: E402
from bench.metrics import score  # noqa: E402

# Separator between context chunks of every "-sA" row since 2026-10-15; kept so that prompts stay identical to all
# earlier rows.
SEP_STR = "# #"
SEP_TAG = "-sA"


def ttft(out):
    m = out.metrics
    if m is None or not m.first_token_ts:
        return None
    return m.first_token_ts - m.scheduled_ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["full", "full_sep", "prefix"], required=True)
    ap.add_argument("--ds", nargs="+", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--batch", type=int, default=1, help="requests prefilled together (Fig. 15c)")
    ap.add_argument("--kv-dtype", default="auto",
                    help="vLLM kv_cache_dtype (vllm/config/cache.py:39 in v0.31.0), e.g. fp8, int4_per_token_head; "
                         "tag suffix -kv<dtype> (KV-cache quantization, 2026-10-23)")
    ap.add_argument("--marlin-input", choices=["fp8", "int8"],
                    help="W4A8: VLLM_MARLIN_INPUT_DTYPE (vllm/envs.py:1545, marlin_utils.py:720 in v0.31.0; fp8 only on "
                         "sm89/sm12x); tag suffix -a8<dtype> (2026-10-23)")
    ap.add_argument("--marlin-scope", choices=["moe", "dense"],
                    help="with --marlin-input: 8-bit activations only for MoE experts or only for dense (attention) "
                         "Marlin layers, by patching get_marlin_input_dtype where it is imported (compressed_tensors_wNa16.py:142 "
                         "dense with layer name; compressed_tensors_moe_wna16.py:124 MoE with layer name; marlin_moe.py:577 MoE "
                         "kernel without name -> treated as MoE). Needs VLLM_ENABLE_V1_MULTIPROCESSING=0. Tag -<scope>")
    ap.add_argument("--model", help="other HF model id (same Qwen3 chat markers), e.g. RedHatAI/Qwen3-8B-quantized.w4a16 "
                    "for the W4A8-INT8 diagnosis; tokenizer from the same repo; tag prefix <basename>__")
    ap.add_argument("--fake-act8", choices=["int8", "fp8"],
                    help="W4A8-INT8 diagnosis: per-token fake quantization (quantize + dequantize, as Marlin quantizes "
                         "activations) of the inputs of --fake-scope layers, kernels stay W4A16 BF16. Hooks via "
                         "LLM.apply_model (entrypoints/llm.py:603); needs --eager (compiled graphs skip Python hooks). "
                         "Tag -fake<dtype><scope>")
    ap.add_argument("--fake-scope", choices=["dense", "moe"], default="dense",
                    help="dense: attention qkv_proj and o_proj inputs; moe: the FusedMoE input (w13 side only)")
    ap.add_argument("--shuffle", type=int, help="process the questions in a random order (seed), so batches (--batch) "
                    "group different requests: full's run-to-run variation (noise of 682f7f0:reports/quality_accept.md §1b); "
                    "tag -shuf<seed>")
    ap.add_argument("--topk", type=int, help="MoE experts per token via hf_overrides num_experts_per_tok "
                    "(qwen3_moe.py:207 reads config.num_experts_per_tok; model default 8); tag suffix -topk<N>")
    ap.add_argument("--mnbt", type=int, help="max_num_batched_tokens (token budget per step): below the prompt length "
                    "every prompt is prefilled in chunks, as when serving (round 0-3 config: 2048); tag suffix -mnbt<N> "
                    "(reports/round3.md §8b: does TurboQuant lose quality on chunked prefill?)")
    ap.add_argument("--exp", default="quality_r15", help="results/<exp>/ ledger")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    kw = dict(enforce_eager=a.eager, disable_log_stats=False)
    if a.system == "prefix":
        kw["enable_prefix_caching"] = True
    if a.kv_dtype != "auto":
        kw["kv_cache_dtype"] = a.kv_dtype
    if a.marlin_input:  # read when the Marlin MoE / linear layers are built, i.e. inside make_llm below
        os.environ["VLLM_MARLIN_INPUT_DTYPE"] = a.marlin_input
    if a.marlin_scope:
        assert a.marlin_input and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
        import importlib
        from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
        orig, seen = mu.get_marlin_input_dtype, {}

        def scoped(prefix=None):
            is_moe = prefix is None or ".mlp" in prefix
            dt = orig(prefix) if is_moe == (a.marlin_scope == "moe") else None
            key = "moe(no-name)" if prefix is None else prefix.split(".")[-1]
            if key not in seen:
                seen[key] = str(dt)
                print(f"[marlin-scope] {key}: {dt}", flush=True)
            return dt
        for mod in ("vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16",
                    "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe."
                    "compressed_tensors_moe_wna16",
                    "vllm.model_executor.layers.fused_moe.experts.marlin_moe"):
            setattr(importlib.import_module(mod), "get_marlin_input_dtype", scoped)
    if a.topk:
        kw["hf_overrides"] = {"num_experts_per_tok": a.topk}
    if a.mnbt:
        kw["max_num_batched_tokens"] = a.mnbt
    if a.model:
        kw.update(model=a.model, tokenizer=a.model)
    sys_tag = a.system
    if a.system != "full":
        sys_tag += SEP_TAG
    if a.eager:
        sys_tag += "-eager"
    if a.batch > 1:
        sys_tag += f"-b{a.batch}"
    if a.kv_dtype != "auto":
        sys_tag += f"-kv{a.kv_dtype}"
    if a.marlin_input:
        sys_tag += f"-a8{a.marlin_input}" + (f"-{a.marlin_scope}" if a.marlin_scope else "")
    if a.topk:
        sys_tag += f"-topk{a.topk}"
    if a.shuffle is not None:
        sys_tag += f"-shuf{a.shuffle}"
    if a.fake_act8:
        assert a.eager, "--fake-act8 needs --eager"
        sys_tag += f"-fake{a.fake_act8}{a.fake_scope}"
    if a.mnbt:
        sys_tag += f"-mnbt{a.mnbt}"
    if os.environ.get("TQGQA"):  # round 3: GQA-grouped TurboQuant decode (src/tqgqa/plugin.py, registered in make_llm)
        sys_tag += f"-tqgqa{os.environ['TQGQA']}"
    if a.model:
        sys_tag = a.model.split("/")[-1] + "__" + sys_tag  # no "/": the tag is also a file name (gpu_log)
    led = Ledger(a.exp, meta={**env_meta(), "system": a.system,
                                  "eager": a.eager, "sep": SEP_STR, "kv_dtype": a.kv_dtype,
                                  "marlin_input": a.marlin_input, "marlin_scope": a.marlin_scope, "topk": a.topk,
                                  "fake_act8": a.fake_act8, "shuffle": a.shuffle, "fake_scope": a.fake_scope if a.fake_act8 else None,
                                  "model_override": a.model})
    from vllm import SamplingParams
    with gpu_log(f"quality-{sys_tag}") as glog:
        llm = make_llm(**kw)
        if a.fake_act8:
            print(f"[fake-act8] hooked {llm.apply_model(install_fake_act8(a.fake_act8, a.fake_scope))} modules",
                  flush=True)
        tok = llm.get_tokenizer()
        sep = tok.encode(SEP_STR, add_special_tokens=False)
        warm = SamplingParams(temperature=0, max_tokens=1)
        for ds in a.ds:
            rows = load_quality(ds, a.limit)
            if a.shuffle is not None:
                import random
                random.Random(a.shuffle).shuffle(rows)
            todo = list(led.todo(rows, key=lambda row: f"{sys_tag}-{row['id']}"))
            for b in range(0, len(todo), a.batch):
                group = todo[b:b + a.batch]
                prompts, t0 = [], time.time()
                for key, row in group:
                    chunks = tokenize_chunks(tok, row)
                    if a.system == "full":
                        ids = sum(chunks, [])
                    else:
                        ids = chunks[0]
                        for c in chunks[1:]:
                            ids = ids + sep + c
                    if a.system == "prefix":
                        llm.generate([{"prompt_token_ids": chunks[0] + sep + chunks[1]}], warm, use_tqdm=False)
                    prompts.append((key, row, ids, len(chunks) - 2))
                prep_s = time.time() - t0
                sps = [SamplingParams(temperature=0, max_tokens=p[1]["max_tokens"]) for p in prompts]
                outs = llm.generate([{"prompt_token_ids": p[2]} for p in prompts], sps, use_tqdm=False)
                for (key, row, ids, nch), out in zip(prompts, outs):
                    text = out.outputs[0].text
                    led.add(key, {"system": a.system, "ds": ds, "id": row["id"], "batch": a.batch,
                                  "prompt_tokens": len(ids), "n_chunks": nch, "ttft_s": ttft(out), "prep_s": prep_s,
                                  "output": text, "score": score(row, text, tok), "metric": row["metric"],
                                  "gpu_log": glog})
    led.close()


def install_fake_act8(dtype, scope):
    """Returns f(model) -> number of hooked modules: forward pre-hooks that replace the first input x of the scoped
    layers by its per-token fake-quantized copy (int8: symmetric absmax / 127, rounded and clamped; fp8: absmax / 448,
    cast to float8_e4m3fn and back), i.e. the activation numerics of Marlin W4A8 without its INT8 kernel."""
    import torch

    def fq(x):
        s = x.abs().amax(-1, keepdim=True).float().clamp(min=1e-8)
        if dtype == "int8":
            s = s / 127.0
            return ((x.float() / s).round().clamp(-127, 127) * s).to(x.dtype)
        s = s / 448.0
        return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)

    def hook(mod, args, kwargs):
        if args:
            return (fq(args[0]),) + tuple(args[1:]), kwargs
        key = "hidden_states" if "hidden_states" in kwargs else next(iter(kwargs))
        return args, {**kwargs, key: fq(kwargs[key])}

    def install(model):
        n = 0
        for name, m in model.named_modules():
            if (scope == "dense" and name.endswith(("qkv_proj", "o_proj"))) or \
                    (scope == "moe" and name.endswith("mlp.experts")):
                m.register_forward_pre_hook(hook, with_kwargs=True)
                n += 1
        return n
    return install


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # background threads can keep the process alive after an exception (seen in p1b)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
