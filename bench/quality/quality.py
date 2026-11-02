"""Quality + TTFT per request for the baselines and CacheBlend (Fig. 12 / Fig. 15-16 equivalents), batch size 1.

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/quality/quality.py --system full --ds musique
  ... --system blend --r 0.16 --ds musique

Systems (PLAN.md P1.3 / P2.2; paper baselines §7.1):
  full       full KV recompute: vLLM, prefix caching off, prompt = chunks concatenated (as CB scripts)
  full_sep   same, with the LMCache separator between chunks: the exact token sequence the blend systems see,
             so blend-vs-full quality deltas are on identical prompts
  prefix     prefix caching: vLLM APC (KV stays in GPU memory = the paper's idealized zero-load-time assumption,
             §7.1). Before each request the prefix + first chunk is prefilled once, then the full prompt is timed
  blend      CacheBlend: LMCache in-process blender + blend/patch.py, check layer --check-layer, ratio --r.
             Every chunk is first prefilled on its own (stored in LMCache CPU memory), then the full prompt runs
  reuse      full KV reuse: the same blender with check layer 0 and r = 0. LMCache keeps at least one token
             (max(topk_num, 1), LMC blender.py:99), so one token per request is recomputed: an approximation of
             PromptCache-style reuse, recorded as such.
TTFT = first_token_ts - scheduled_ts of the request (engine timestamps), as CB first_token_time -
first_scheduled_time (example/blend_musique.py:110).

Phase 2a (--b2a): blend/fix2a.py on (tag suffix "-2a"); each row gets the blend's per-request numbers ("b2a": tokens
loaded / forced / recomputed, lookup hit) and the store numbers; invariants I2/I4 of bench/guard.py stop the run
(exit 3). --store-only odd stores the instruction head and every other context chunk (1st, 3rd, ...) before the
prompt, so the blend meets missed segments in the middle (A5 test, PLAN.md §2a.3 G3; tag suffix "-sodd").
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # blend/ (PUSH_R15=1): repo root
from bench.common import Ledger, env_meta, gpu_log, load_quality, make_llm, tokenize_chunks  # noqa: E402
from bench.metrics import score  # noqa: E402

# LMCache's default blend_special_str is " # # " (lmcache/v1/config.py:158), but values read from the environment
# are stripped (lmcache/v1/config_base.py:149), so LMCache actually splits on "# #". Use the stripped form
# everywhere so prompt separators equal SegmentTokenDatabase.sep_tokens (blend/patch.py). Rows tagged without
# the "-sA" suffix used " # # " and got 0 LMCache hits (logs/p1b.log, 2026-10-15): invalid as blend results.
SEP_STR = "# #"
SEP_TAG = "-sA"

# Chat markers that replace the Qwen3 ones of bench/quality/data.py (USER, ASSISTANT), and whether BOS starts the prompt.
TEMPLATES = {
    "mistral": ("[INST] ", " [/INST]", True),  # CB blend_musique.py:46,54
    # chat_template.jinja of amd/gemma-4-26B-A4B-it-w4a16-llmcompressor rendered for one user turn with
    # enable_thinking=false (its default): "<bos><|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    "gemma": ("<|turn>user\n", "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", True),
}


def lmcache_env(r, check_layer, store="cpu"):
    """LMCache in-process blending config. store: "cpu" (LOCAL_CPU) or "disk" (LOCAL_DISK only, CPU tier off).
    LMCache v0.5.6 has no GPU storage tier (lmcache/v1/config.py:91-113), unlike the original repo which kept
    old KV in GPU memory."""
    os.environ.update({
        "LMCACHE_CHUNK_SIZE": "256",  # LMCache example value (examples/blend_in_process/blend.py:28)
        "LMCACHE_ENABLE_BLENDING": "True",
        "LMCACHE_BLEND_SPECIAL_STR": SEP_STR,
        "LMCACHE_USE_LAYERWISE": "True",
        "LMCACHE_BLEND_CHECK_LAYERS": str(check_layer),
        "LMCACHE_BLEND_RECOMPUTE_RATIOS": str(r),
        "LMCACHE_LOCAL_CPU": "True",
        "LMCACHE_LOG_LEVEL": "WARNING",  # INFO logs one line per request (542k lines in logs/p1b.log)
        "LMCACHE_MAX_LOCAL_CPU_SIZE": os.environ.get("LMCACHE_MAX_LOCAL_CPU_SIZE", "20"),
    })
    if os.environ.get("BLEND_DISK_GB"):  # CPU tier + write-through disk tier, read by blend/fix2a.py get_objects
        os.environ.update({"LMCACHE_LOCAL_DISK": os.environ.get("BLEND_DISK_DIR", "file:///root/kv_disk/"),
                           "LMCACHE_MAX_LOCAL_DISK_SIZE": os.environ["BLEND_DISK_GB"],
                           "LMCACHE_EXTRA_CONFIG": '{"disk_io_threads": 8}'})  # writer threads (default 4)
    if store == "disk":  # as LMCache examples/blend_in_process/blend.py:41-51
        os.environ.update({"LMCACHE_LOCAL_CPU": "False", "LMCACHE_MAX_LOCAL_CPU_SIZE": "5",
                           "LMCACHE_LOCAL_DISK": "file:///root/kv_cache/", "LMCACHE_MAX_LOCAL_DISK_SIZE": "60"})


def lmc_engine():
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.cache_engine import LMCacheEngineBuilder
    return LMCacheEngineBuilder.get(ENGINE_NAME)


def ttft(out):
    m = out.metrics
    if m is None or not m.first_token_ts:
        return None
    return m.first_token_ts - m.scheduled_ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["full", "full_sep", "prefix", "blend", "reuse", "cbe"], required=True)
    ap.add_argument("--min-load", type=int, default=0,
                    help="cbe: skip-blend threshold in loaded tokens (0: always blend, as the LMCache quality runs)")
    ap.add_argument("--ds", nargs="+", required=True)
    ap.add_argument("--r", type=float, default=0.16)
    ap.add_argument("--check-layer", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--batch", type=int, default=1, help="requests prefilled together (Fig. 15c)")
    ap.add_argument("--store", choices=["cpu", "disk"], default="cpu", help="LMCache tier (Fig. 17)")
    ap.add_argument("--gaps", choices=["lmcache", "force"], default="lmcache", help="blend/patch.py item 7")
    ap.add_argument("--dev", choices=["k", "v"], default="k", help="deviation tensor, blend/patch.py item 7")
    ap.add_argument("--mask", choices=["bottom_right", "exact"], default="bottom_right", help="blend/patch.py item 7")
    ap.add_argument("--chunk-ctx", choices=["none", "prefix"], default="none",
                    help="what each reusable chunk is prefilled behind when stored: nothing (LMCache example) or "
                         "the prompt's instruction prefix, like CB computes each chunk behind BOS "
                         "(example/blend_musique.py:70-81) and PromptCache prepends a buffer (paper §7.1)")
    ap.add_argument("--rope-gpu", action="store_true", help="blend/patch.py item 9 (fix variant)")
    ap.add_argument("--engine", default="", help="blend/patch.py item 11: blend/engine.py spec(s), e.g. prophet:r=0.2; "
                                                "several separated by ';' run one after the other in this process")
    ap.add_argument("--cpu-gb", help="LMCache CPU store size in GB (default: env or 20); tag suffix -cpu<N> (A10b)")
    ap.add_argument("--mistral", action="store_true",
                    help="control run on the paper's Mistral-7B-Instruct-v0.2 (§7.1): Mistral [INST] template instead "
                         "of the Qwen3 chat markers, and BOS at the start of the prompt (CB blend_musique.py:46,54)")
    ap.add_argument("--gemma", action="store_true",
                    help="Gemma 4 chat markers + BOS (TEMPLATES); text-only engine (vision/audio towers not loaded)")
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
                    "group different requests: full's run-to-run variation (noise of reports/quality_accept.md §1b); "
                    "tag -shuf<seed>")
    ap.add_argument("--topk", type=int, help="MoE experts per token via hf_overrides num_experts_per_tok "
                    "(qwen3_moe.py:207 reads config.num_experts_per_tok; model default 8); tag suffix -topk<N>")
    ap.add_argument("--mnbt", type=int, help="max_num_batched_tokens (token budget per step): below the prompt length "
                    "every prompt is prefilled in chunks, as when serving (round 0-3 config: 2048); tag suffix -mnbt<N> "
                    "(reports/round3.md §8b: does TurboQuant lose quality on chunked prefill?)")
    ap.add_argument("--exp", default="quality", help="results/<exp>/ ledger (p3_nsys for profiled runs)")
    ap.add_argument("--b2a", action="store_true", help="phase 2a fixes (blend/fix2a.py), tag suffix -2a")
    ap.add_argument("--store-only", choices=["all", "odd"], default="all",
                    help="chunks stored before the prompt: all, or head + every other context chunk (A5 test)")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    if a.system == "reuse":
        a.r, a.check_layer = 0.0, 0
    blending = a.system in ("blend", "reuse", "cbe")
    use_cbe = a.system == "cbe"   # our engine, src/cbe/ (no LMCache): same chunk stores, same prompts
    tmpl = TEMPLATES["mistral"] if a.mistral else TEMPLATES["gemma"] if a.gemma else None
    kw = dict(enforce_eager=a.eager, disable_log_stats=False)
    if a.gemma:  # skips the towers (vllm v0.31.0 interfaces.py:337-348, config/multimodal.py:519)
        kw["language_model_only"] = True
    if a.b2a:
        assert blending and not a.engine, "--b2a is for the LMCache blend path"
        os.environ["BLEND_2A"] = "1"
    if use_cbe:
        assert not a.engine and not a.b2a and a.store == "cpu" and a.gaps == "lmcache" and a.dev == "k" \
            and a.mask == "bottom_right", "cbe runs the phase-2a semantics only"
        import cbe
        from transformers import AutoTokenizer
        cbe.install()
        from bench.common import TOKENIZER
        sep_ids = AutoTokenizer.from_pretrained(TOKENIZER).encode(SEP_STR, add_special_tokens=False)
        kw.update(kv_transfer_config=cbe.kv_config(sep=sep_ids, r=a.r, check_layer=a.check_layer,
                                                   cpu_gb=float(a.cpu_gb or 20), min_load_tokens=a.min_load))
    elif blending:
        if a.cpu_gb:
            os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = a.cpu_gb
        lmcache_env(a.r, a.check_layer, a.store)
        os.environ.update({"BLEND_GAPS": a.gaps, "BLEND_DEV": a.dev, "BLEND_MASK": a.mask,
                           "BLEND_ROPE_GPU": "1" if a.rope_gpu else "0", "BLEND_ENGINE": a.engine})
        import blend.patch
        blend.patch.apply()
        if a.b2a:
            from bench.guard import install_log_guard
            install_log_guard()
        from vllm.config import KVTransferConfig
        kw.update(kv_transfer_config=KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both"))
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
    sys_tag = f"{a.system}-r{a.r}-cl{a.check_layer}" if blending else a.system
    if a.system != "full":
        sys_tag += SEP_TAG
    if a.eager:
        sys_tag += "-eager"
    if a.batch > 1:
        sys_tag += f"-b{a.batch}"
    if a.store != "cpu":
        sys_tag += f"-{a.store}"
    if blending and a.gaps != "lmcache":
        sys_tag += f"-g{a.gaps}"
    if blending and a.dev != "k":
        sys_tag += f"-d{a.dev}"
    if blending and a.mask != "bottom_right":
        sys_tag += f"-m{a.mask}"
    if blending and a.chunk_ctx != "none":
        sys_tag += f"-c{a.chunk_ctx}"
    if blending and a.rope_gpu:
        sys_tag += "-rg"
    if blending and a.cpu_gb:
        sys_tag += f"-cpu{a.cpu_gb}"
    if a.b2a:
        sys_tag += "-2a"
    if use_cbe and a.min_load:
        sys_tag += f"-ml{a.min_load}"
    if a.store_only != "all":
        sys_tag += f"-s{a.store_only}"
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
    base_tag = sys_tag
    specs = a.engine.split(";") if a.engine else [""]
    led = Ledger(a.exp, meta={**env_meta(), "system": a.system, "r": a.r, "check_layer": a.check_layer,
                                  "eager": a.eager, "sep": SEP_STR, "store": a.store,
                                  "gaps": a.gaps, "dev": a.dev, "mask": a.mask, "chunk_ctx": a.chunk_ctx,
                                  "rope_gpu": a.rope_gpu, "lmc_cpu_gb": os.environ.get("LMCACHE_MAX_LOCAL_CPU_SIZE"),
                                  "engine": a.engine, "b2a": a.b2a, "b2a_off": os.environ.get("BLEND_2A_OFF", ""),
                                  "store_only": a.store_only, "kv_dtype": a.kv_dtype,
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
        for spec, ds in [(sp, d) for sp in specs for d in a.ds]:
            if spec:  # several engine specs share one loaded engine (blend/patch.py set_engine)
                import blend.patch as bp
                from blend.engine import parse_spec
                bp.set_engine(spec)
                sys_tag = f"{base_tag}-E{parse_spec(spec).tag}"
            rows = load_quality(ds, a.limit)
            if a.shuffle is not None:
                import random
                random.Random(a.shuffle).shuffle(rows)
            todo = list(led.todo(rows, key=lambda row: f"{sys_tag}-{row['id']}"))
            if tmpl:
                from bench.quality.data import ASSISTANT, USER
                for _, row in todo:
                    row["chunks"][0] = row["chunks"][0].replace(USER, tmpl[0])
                    row["chunks"][-1] = row["chunks"][-1].replace(ASSISTANT, tmpl[1])
            for b in range(0, len(todo), a.batch):
                group = todo[b:b + a.batch]
                prompts, t0 = [], time.time()
                for key, row in group:
                    chunks = tokenize_chunks(tok, row)
                    if tmpl and tmpl[2]:
                        chunks[0] = [tok.bos_token_id] + chunks[0]
                    if a.system == "full":
                        ids = sum(chunks, [])
                    else:
                        ids = chunks[0]
                        for c in chunks[1:]:
                            ids = ids + sep + c
                    if a.system == "prefix":
                        llm.generate([{"prompt_token_ids": chunks[0] + sep + chunks[1]}], warm, use_tqdm=False)
                    hit = None
                    if blending:
                        if a.chunk_ctx == "none":
                            pre = [c for c in chunks[:-1]]  # every reusable chunk computed on its own
                            if a.store_only == "odd":  # head + 1st, 3rd, ... context chunk: misses in between
                                pre = [chunks[0]] + chunks[1:-1][0::2]
                        else:  # behind the instruction prefix; LMCache stores both segments of each prompt
                            pre = [chunks[0]] + [chunks[0] + sep + c for c in chunks[1:-1]]
                        if a.engine:  # storing chunks is not a measured blend: load only (blend/patch.py item 11)
                            bp._engine["on"] = False
                        for c in pre:
                            llm.generate([{"prompt_token_ids": c}], warm, use_tqdm=False)
                        if a.engine:
                            bp._engine["on"] = True
                        if use_cbe:   # stored context tokens of this prompt, as the cbe lookup will see them
                            from cbe import connector as cc
                            from cbe import segments as sg
                            cc.sync_stores()
                            hit = sum(s.n for s in sg.split(ids, sep)[0] if cc.SHARED["store"].contains(s.key))
                        else:  # what the scheduler-side lookup sees (it ignores the query segment, patch item 6)
                            hit = lmc_engine().lookup(ids[: len(ids) - len(chunks[-1]) - len(sep)])
                        if hit == 0:  # fail fast: a blend run without hits silently measures full recompute
                            raise RuntimeError(f"{key}: LMCache lookup hit 0 of {len(ids)} tokens after storing chunks")
                    prompts.append((key, row, ids, len(chunks) - 2, hit))
                prep_s = time.time() - t0
                sps = [SamplingParams(temperature=0, max_tokens=p[1]["max_tokens"]) for p in prompts]
                if a.engine:
                    import blend.patch as bp
                    bp.ENGINE_STATS.clear()
                    os.environ["BLEND_MAX_NEW"] = str(prompts[0][1]["max_tokens"])
                    os.environ["BLEND_STOP_IDS"] = ",".join(str(t) for t in {tok.eos_token_id,
                                                                            tok.convert_tokens_to_ids("<|im_end|>")}
                                                            if t is not None and t >= 0)
                if a.b2a:  # entries of the chunk-store prompts above are not needed
                    from blend import fix2a
                    fix2a.STATS.clear()
                    fix2a.LOOKUP.clear()
                if use_cbe:
                    from cbe import connector as cc
                    cc.STATS.clear()
                    cc.LOOKUP.clear()
                outs = llm.generate([{"prompt_token_ids": p[2]} for p in prompts], sps, use_tqdm=False)
                est = [x for x in bp.ENGINE_STATS if not x.get("skipped_no_query")] if a.engine else []
                if a.engine and len(est) != len(prompts):
                    # LMCache did not load this request (seen 2026-10-17 amid its "Double unpin" pin-count warnings,
                    # logs/p2methods3.log): the answer is a plain full prefill, not the method. Do not record it; the
                    # Ledger retries the key on the next run.
                    print(f"[quality] WARNING engine ran {len(est)} times for {len(prompts)} prompts "
                          f"({[p[0] for p in prompts]}): not recorded", flush=True)
                    continue
                for j, ((key, row, ids, nch, hit), out) in enumerate(zip(prompts, outs)):
                    text = out.outputs[0].text
                    extra = {}
                    if use_cbe:
                        from cbe import connector as cc
                        from bench.guard import check_output, fail
                        b2 = cc.pop_stats(cc.STATS, out.request_id)
                        if b2 is None or b2.get("skipped") and not a.min_load:
                            fail("I1", f"{key}: cbe did not blend request {out.request_id}")
                        check_output(sys_tag, key, ttft(out), text, a.system)
                        extra["b2a"] = b2
                    if a.b2a:
                        from blend import fix2a
                        from bench.guard import check_output, fail
                        b2 = fix2a.pop_stats(fix2a.STATS, out.request_id)
                        if b2 is None:
                            fail("I1", f"{key}: blend request {out.request_id} was not loaded by LMCache")
                        check_output(sys_tag, key, ttft(out), text, a.system)
                        extra["b2a"] = b2
                    if est and "gen_ids" in est[j]:  # engine-generated answer (APE): score that one
                        extra["vllm_output"] = text
                        text = tok.decode(est[j]["gen_ids"], skip_special_tokens=True)
                    led.add(key, {"system": a.system, "ds": ds, "id": row["id"], "r": a.r,
                                  "check_layer": a.check_layer, "batch": a.batch, "prompt_tokens": len(ids),
                                  "n_chunks": nch, "ttft_s": ttft(out), "prep_s": prep_s, "output": text,
                                  "score": score(row, text, tok), "metric": row["metric"], "lmc_hit_tokens": hit,
                                  "gpu_log": glog, **({"engine": est[j]} if est else {}), **extra})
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
        os._exit(1)  # LMCache background threads keep the process alive after an exception (seen in p1b)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
