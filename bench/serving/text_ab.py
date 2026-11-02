"""Does random-token text (RAGPulse replay, bench/ragpulse.py) run at the same speed as real text? Hypothesis under
test (2026-10-31): MoE routing differs on random tokens, so kernel times differ. A/B on one engine, same lengths:
  real    the first N MuSiQue extended prompts (bench/prompts.py, real Wikipedia chunks + question)
  random  for each real prompt, uniform random token ids of the same length (ragpulse.VOCAB)
  english for each real prompt, the same length of English cut from the RAGPulse text stream (ragpulse._tokens; real
          words, no meaning: the RAGPulse replay text since 2026-10-31)
Prefill: batches of B prompts, max_tokens 1; decode: B prompts, 256 tokens forced (ignore_eos). Real and random batches
alternate (R, X, R, X, ...), REPS times; results/text_ab/ keeps every timing; the summary prints medians and the
random / real ratio. APC off, so repeated prompts are recomputed.
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/text_ab.py
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from common import Ledger, env_meta, gpu_log, make_llm  # noqa: E402
from prompts import build_prompts  # noqa: E402
import ragpulse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--exp", default="text_ab")
    a = ap.parse_args()
    led = Ledger(a.exp, meta={**env_meta(), **vars(a)})
    from vllm import SamplingParams
    with gpu_log("text_ab"):
        llm = make_llm(enable_prefix_caching=False, max_num_batched_tokens=2048)
        tok = llm.get_tokenizer()
        real = build_prompts(tok, "musique")[:a.n]
        rng = np.random.default_rng(0)
        rand = [rng.integers(0, ragpulse.VOCAB, len(p)).tolist() for p in real]
        eng = [ragpulse._tokens(1000 + k, len(p), "english").tolist() for k, p in enumerate(real)]
        pre = SamplingParams(temperature=0, max_tokens=1)
        dec = SamplingParams(temperature=0, max_tokens=a.decode_tokens, ignore_eos=True)
        llm.generate([{"prompt_token_ids": p} for p in real[:a.batch]], pre, use_tqdm=False)   # warm-up
        for rep in range(a.reps):
            for b in range(0, a.n, a.batch):
                for kind, ps in (("real", real), ("random", rand), ("english", eng)):
                    for phase, sp in (("prefill", pre), ("decode", dec)):
                        key = f"{phase}-{kind}-r{rep}-b{b}"
                        if led.done(key):
                            continue
                        batch = [{"prompt_token_ids": p} for p in ps[b:b + a.batch]]
                        t0 = time.perf_counter()
                        llm.generate(batch, sp, use_tqdm=False)
                        led.add(key, {"phase": phase, "kind": kind, "rep": rep, "b": b, "s": time.perf_counter() - t0,
                                      "tokens": sum(len(p) for p in ps[b:b + a.batch])})
    rows = [r for r in led.rows() if "phase" in r]
    for phase in ("prefill", "decode"):
        # paired by (rep, batch): same lengths
        pair = {(r["rep"], r["b"]): {} for r in rows if r["phase"] == phase}
        for r in rows:
            if r["phase"] == phase:
                pair[(r["rep"], r["b"])][r["kind"]] = r["s"]
        for kind in ("random", "english"):
            med = {k: statistics.median(r["s"] for r in rows if r["phase"] == phase and r["kind"] == k)
                   for k in ("real", kind) if any(r["kind"] == k for r in rows)}
            ratio = sorted(v[kind] / v["real"] for v in pair.values() if kind in v and "real" in v)
            if not ratio:
                continue
            print(f"[text_ab] {phase}: median real {med['real']:.3f}s {kind} {med[kind]:.3f}s; paired {kind}/real "
                  f"p10 {ratio[len(ratio) // 10]:.3f} median {statistics.median(ratio):.3f} "
                  f"p90 {ratio[9 * len(ratio) // 10]:.3f} (n={len(ratio)})", flush=True)
    led.close()


if __name__ == "__main__":
    main()
