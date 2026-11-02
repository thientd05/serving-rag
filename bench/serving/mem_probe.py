"""Largest safe gpu_memory_utilization for full BF16 and its KV pool (diagnosis step A, 2026-10-31).

As step 1 of vLLM's benchmarks/auto_tune (README "How It Works" 1, v0.31.0): start high and go down until the engine
starts and serves; here it must also serve one batch of 16 MuSiQue top-12 prompts (~5.5K tokens, the longest
workload) with the serving flags, so that the activation peak of a full step is exercised. Each level runs in its own
process (an OOM must not poison the next try). Rows: results/diag_a, key mem-gmu<G>-<flags>.
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/mem_probe.py --levels 0.98,0.96,0.94,0.92
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from common import Ledger, env_meta, make_llm  # noqa: E402

EXP = "diag_a"


def one(gmu, engine):
    from vllm import SamplingParams
    from prompts import build_prompts
    t0 = time.time()
    llm = make_llm(gpu_memory_utilization=gmu, enable_prefix_caching=True, **engine)
    cc = llm.llm_engine.vllm_config.cache_config
    pool = cc.num_gpu_blocks * cc.block_size
    ps = build_prompts(llm.get_tokenizer(), "musique", "extended_top12")[:16]
    llm.generate([{"prompt_token_ids": p} for p in ps], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
    print("MEMPROBE " + json.dumps({"gmu": gmu, "pool_tokens": pool, "num_gpu_blocks": cc.num_gpu_blocks,
                                    "block_size": cc.block_size, "prompts": len(ps),
                                    "prompt_tokens_mean": sum(map(len, ps)) / len(ps), "s": time.time() - t0}),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="0.98,0.96,0.94,0.92")
    ap.add_argument("--engine", default='{"max_num_batched_tokens": 2048}')
    ap.add_argument("--one", type=float, help="internal: try one level in this process")
    a = ap.parse_args()
    engine = json.loads(a.engine)
    if a.one is not None:
        one(a.one, engine)
        return
    tag = "".join(f"-{k}{v}" for k, v in sorted(engine.items()))
    led = Ledger(EXP, meta={**env_meta(), "engine": engine, "step": "mem_probe"})
    for g in (float(x) for x in a.levels.split(",")):
        key = f"mem-gmu{g}{tag}"
        if led.done(key):
            r = led._done[key]
            print(f"[mem_probe] {key} done: ok={r['ok']}", flush=True)
            if r["ok"]:
                break
            continue
        p = subprocess.run([sys.executable, __file__, "--one", str(g), "--engine", a.engine],
                           capture_output=True, text=True, env=os.environ)
        sys.stdout.write(p.stdout[-4000:])
        sys.stderr.write(p.stderr[-4000:])
        res = next((json.loads(l[9:]) for l in p.stdout.splitlines() if l.startswith("MEMPROBE ")), None)
        err = [l for l in (p.stderr + p.stdout).splitlines() if "OutOfMemory" in l or "out of memory" in l][-3:]
        led.add(key, {"gmu": g, "engine": engine, "ok": p.returncode == 0 and res is not None, "rc": p.returncode,
                      **(res or {}), "oom_lines": err})
        print(f"[mem_probe] {key}: rc={p.returncode} {res}", flush=True)
        if p.returncode == 0 and res is not None:
            break
    led.close()


if __name__ == "__main__":
    main()
