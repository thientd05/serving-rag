"""Decode step time vs batch size at long context, per KV / activation configuration (round-2 screening, 2026-10-23).
B requests of --ctx prompt tokens are added at once (ignore_eos, --gen output tokens); the engine is stepped by hand
and every step's wall time is logged. Once every request has its first token (all prefills done), each step is a pure
decode step of the B requests: its median / p10 / p90 duration is the decode step time at batch B. No lossless
setting of round 2 makes a pure decode step faster than this (CUDA graphs are on, as by default), so it is a lower
bound under load; with the 150 ms/token deadline of the SLO it bounds the usable concurrency of each configuration.
Batches whose KV would not fit the pool are skipped and recorded as such.
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/decode_curve.py [--kv-dtype X] [--marlin-input fp8]
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Ledger, env_meta, gpu_log, make_llm  # noqa: E402
from prompts import build_prompts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--marlin-input", choices=["fp8", "int8"])
    ap.add_argument("--batches", default="1,2,4,6,8,12,16,20,24")
    ap.add_argument("--ctx", type=int, default=5500, help="prompt tokens per request (MuSiQue top-12 median ~5.5K)")
    ap.add_argument("--gen", type=int, default=40, help="output tokens per request")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--pool-tokens", type=int, help="fallback KV pool size when the engine does not expose it "
                    "(measured earlier: logs/kvq, logs/r1a, logs/r1b 'GPU KV cache size')")
    ap.add_argument("--exp", default="decode_curve")
    a = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    if a.marlin_input:
        os.environ["VLLM_MARLIN_INPUT_DTYPE"] = a.marlin_input
    tag = f"kv{a.kv_dtype}" + (f"-a8{a.marlin_input}" if a.marlin_input else "")
    batches = [int(x) for x in a.batches.split(",")]
    led = Ledger(a.exp, meta={**env_meta(), "kv_dtype": a.kv_dtype, "marlin_input": a.marlin_input, "ctx": a.ctx,
                              "gen": a.gen})
    todo = [(b, r) for b in batches for r in range(a.reps) if not led.done(f"{tag}-b{b}-rep{r}")]
    if not todo:
        print(f"[decode_curve] {tag}: all done", flush=True)
        return
    from vllm import SamplingParams
    kw = dict(max_num_seqs=max(batches), enable_prefix_caching=False, disable_log_stats=True)
    if a.kv_dtype != "auto":
        kw["kv_cache_dtype"] = a.kv_dtype
    with gpu_log(f"decode_curve-{tag}") as glog:
        llm = make_llm(**kw)
        eng = llm.llm_engine
        cc = eng.vllm_config.cache_config
        pool = (cc.num_gpu_blocks or 0) * (cc.block_size or 0) or a.pool_tokens
        tok = llm.get_tokenizer()
        # real long prompts (MuSiQue extended top-12), cut to exactly --ctx tokens; distinct prompts so nothing is shared
        prompts = [p[: a.ctx] for p in build_prompts(tok, "musique", "extended_top12")[:400] if len(p) >= a.ctx]
        assert len(prompts) >= max(batches), f"only {len(prompts)} prompts of >= {a.ctx} tokens"
        sp = SamplingParams(temperature=0, max_tokens=a.gen, ignore_eos=True)
        print(f"[decode_curve] {tag}: KV pool {pool} tokens; {len(prompts)} prompts", flush=True)
        off = 0
        for b, rep in todo:
            key = f"{tag}-b{b}-rep{rep}"
            if pool is not None and b * (a.ctx + a.gen) > pool:
                led.add(key, {"tag": tag, "batch": b, "rep": rep, "skipped": "exceeds KV pool", "pool_tokens": pool})
                print(f"[decode_curve] {key}: skipped, {b} x {a.ctx + a.gen} > pool {pool}", flush=True)
                continue
            ids = [str(off + j) for j in range(b)]
            for j, rid in enumerate(ids):
                eng.add_request(rid, {"prompt_token_ids": prompts[(off + j) % len(prompts)]}, sp)
            off += b
            n_tok = {rid: 0 for rid in ids}
            steps = []   # (t_end, all_decoding, dt)
            t_prev = time.perf_counter()
            t0 = t_prev
            t_first_all = None   # all b requests have their first token: prefill time of the batch
            while eng.has_unfinished_requests():
                all_dec = all(v >= 1 for v in n_tok.values())   # every prefill done before this step
                outs = eng.step()
                t = time.perf_counter()
                for o in outs:
                    if o.request_id in n_tok and o.outputs:
                        n_tok[o.request_id] = len(o.outputs[0].token_ids)
                still = sum(1 for v in n_tok.values() if v < a.gen)
                if t_first_all is None and all(v >= 1 for v in n_tok.values()):
                    t_first_all = t - t0
                # pure decode step of the full batch: all prefills done before it, and all b requests still running
                steps.append((t - t_prev, all_dec and still == b))
                t_prev = t
            dec = sorted(dt for dt, ok in steps if ok)
            q = lambda p: dec[min(len(dec) - 1, int(p * len(dec)))] if dec else None
            row = {"tag": tag, "batch": b, "rep": rep, "ctx": a.ctx, "gen": a.gen, "pool_tokens": pool,
                   "decode_steps": len(dec), "step_p50": q(0.5), "step_p10": q(0.1), "step_p90": q(0.9),
                   "step_mean": statistics.mean(dec) if dec else None, "prefill_all_s": t_first_all,
                   "total_s": t_prev - t0, "gpu_log": glog}
            led.add(key, row)
            print(f"[decode_curve] {key}: {len(dec)} decode steps, p50 {row['step_p50']} p10 {row['step_p10']} "
                  f"p90 {row['step_p90']} (total {row['total_s']:.1f}s)", flush=True)
    led.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
