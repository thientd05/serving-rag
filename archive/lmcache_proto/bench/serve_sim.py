"""TTFT under load on Musique/2WikiMQA extended (Fig. 14 equivalent), in-process engine driven step by step.

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/serve_sim.py --system blend --ds musique --rate 0.4

Paper (§7.1-7.2): 6000 requests (1500 original + 4500 similar), top-6 chunks in random order, results of the
first 1K requests skipped because the KV store starts empty; Fig. 14 plots delay vs request rate for
CacheBlend, full KV recompute and prefix caching.

How this driver runs it (OUR CHOICES, recorded in each row's meta):
  arrivals   Poisson at --rate req/s (exponential gaps, seed 0), the default of `vllm bench serve`
             (vllm/benchmarks/serve.py:424, burstiness 1)
  warm-up    the first --skip requests are replayed back to back without arrival pacing and not recorded:
             the paper discards them anyway, and the KV store ends in the same state, at a fraction of the
             GPU time. On a restart, every request before the first unrecorded one is replayed the same way,
             so the store is warm again before timing resumes.
  TTFT       wall time from the request's scheduled arrival to its first output token (includes queueing)
  systems    full   = vLLM, no prefix caching
             prefix = vLLM APC: KV stays in GPU memory, so loading is free as in the paper's idealized prefix
                      caching (§7.1), but capacity is the GPU KV pool, not RAM+SSD
             blend  = LMCache in-process CacheBlend (blend/patch.py), CPU store, check layer 1, --r
                      --rope-gpu: with the B12 fix (blend/patch.py item 9), tag "blend-rg"; default off = LMCache
Prompt: QA template of bench/data.py (musique / wikimqa prefix + query prompt), chunks joined by the LMCache
separator for every system so all systems see identical tokens.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import Ledger, env_meta, gpu_log, make_llm  # noqa: E402
from bench.data import ASSISTANT, QA_PROMPTS, USER, normalize_question  # noqa: E402
from quality import SEP_STR, lmcache_env  # noqa: E402


def build_prompts(tok, ds):
    chunks = [json.loads(l)["text"] for l in open(ROOT / "data/workload" / ds / "chunks.jsonl")]
    reqs = [json.loads(l) for l in open(ROOT / "data/workload" / ds / "extended.jsonl")]
    prefix, query = QA_PROMPTS[ds]
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    sep, head = enc(SEP_STR), enc(USER + prefix)
    cache = {}
    out = []
    for r in reqs:
        ids = list(head)
        for c in r["chunk_ids"]:
            if c not in cache:
                cache[c] = enc(chunks[c])
            ids += sep + cache[c]
        ids += sep + enc(f"{query}{normalize_question(r['question'])}\nAnswer:" + ASSISTANT)
        out.append(ids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["full", "prefix", "blend"], required=True)
    ap.add_argument("--ds", choices=["musique", "wikimqa"], required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--skip", type=int, default=1000)
    ap.add_argument("--r", type=float, default=0.16)
    ap.add_argument("--rope-gpu", action="store_true", help="blend/patch.py item 9 (B12 fix variant)")
    ap.add_argument("--max-tokens", type=int, default=32)  # QA output length, CB blend_musique.py:103
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    kw = dict(disable_log_stats=False)
    if a.system == "blend":
        lmcache_env(a.r, 1)
        os.environ["BLEND_ROPE_GPU"] = "1" if a.rope_gpu else "0"
        import blend.patch
        blend.patch.apply()
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    if a.system == "prefix":
        kw["enable_prefix_caching"] = True
    cpu_gb = os.environ.get("LMCACHE_MAX_LOCAL_CPU_SIZE") if a.system == "blend" else None  # LMCache store size
    tag = (f"{a.system}{'-rg' if a.rope_gpu else ''}{f'-r{a.r}' if a.system == 'blend' else ''}"
           f"{f'-cpu{cpu_gb}' if cpu_gb not in (None, '8') else ''}-{a.ds}-rate{a.rate}")
    led = Ledger("serve", meta={**env_meta(), "system": a.system, "ds": a.ds, "rate": a.rate, "r": a.r,
                                "rope_gpu": a.rope_gpu, "lmc_cpu_gb": cpu_gb, "n": a.n, "skip": a.skip, "arrivals": "poisson seed 0"})
    keys = [f"{tag}-{i}" for i in range(a.n)]
    first = next((i for i in range(a.skip, a.n) if not led.done(keys[i])), None)
    if first is None:
        print(f"[serve] {tag}: all done")
        return
    from vllm import SamplingParams
    with gpu_log(f"serve-{tag}") as glog:
        llm = make_llm(**kw)
        eng = llm.llm_engine
        prompts = build_prompts(llm.get_tokenizer(), a.ds)[: a.n]
        sp = SamplingParams(temperature=0, max_tokens=a.max_tokens)

        t0 = time.time()  # warm-up replay: everything before `first`, back to back, not recorded
        llm.generate([{"prompt_token_ids": p} for p in prompts[:first]], sp, use_tqdm=False)
        warm_s = time.time() - t0
        print(f"[serve] {tag}: replayed {first} requests in {warm_s:.0f}s, timing from #{first}")

        gaps = np.random.default_rng(0).exponential(1.0 / a.rate, a.n)
        arrive = np.cumsum(gaps) - np.cumsum(gaps)[first]  # request `first` arrives at t = 0
        start = time.time()
        nxt, pending = first, {}
        while nxt < a.n or eng.has_unfinished_requests():
            now = time.time() - start
            while nxt < a.n and arrive[nxt] <= now:
                eng.add_request(str(nxt), {"prompt_token_ids": prompts[nxt]}, sp)
                pending[str(nxt)] = nxt
                nxt += 1
            if not eng.has_unfinished_requests():
                time.sleep(max(0.0, min(arrive[nxt] - now, 0.05)))
                continue
            for o in eng.step():
                i = pending.get(o.request_id)
                if i is not None and o.outputs and len(o.outputs[0].token_ids) >= 1:
                    t = time.time() - start
                    led.add(keys[i], {"idx": i, "ttft_s": t - arrive[i], "arrive_s": float(arrive[i]),
                                      "prompt_tokens": len(prompts[i]), "warm_replayed": first,
                                      # tokens vLLM did not compute (local + external/LMCache hits); added for A14,
                                      # field of vLLM RequestOutput, not yet checked on a GPU run
                                      "cached_tokens": getattr(o, "num_cached_tokens", None), "warm_s": warm_s,
                                      "gpu_log": glog})
                    del pending[o.request_id]
    led.close()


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
