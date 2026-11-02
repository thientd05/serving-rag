"""Shared helpers for experiments on the rented L4: engine construction, dataset loading, GPU clock/power log.

Every experiment records through infra/ckpt.Ledger with meta from env_meta(): the host's probe numbers
(PCIe H2D/D2H, VRAM copy BW from results/env/<vast_id>.json, written by infra/setup_remote.sh) and the
path of the clock/power log, since clocks cannot be locked on vast (CLAUDE.md).
"""
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "infra"))
from ckpt import Ledger, atomic_write  # noqa: E402,F401

MODEL_DIR = os.environ.get("MODEL_DIR", "/root/models/w4a16")
MODEL_ID = os.environ.get("MODEL_ID", "RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16")
TOKENIZER = os.environ.get("TOKENIZER", "Qwen/Qwen3-30B-A3B-Instruct-2507")


def env_meta():
    vid = os.environ.get("CONTAINER_ID")
    env = ROOT / "results/env" / f"{vid}.json"
    meta = {"model": MODEL_ID}
    if env.exists():
        e = json.load(open(env))
        meta.update(probe=e.get("probe"), packages=e.get("packages"), nvidia_smi=e.get("nvidia_smi"))
    else:
        meta["probe"] = None  # setup_remote.sh not run on this host: PCIe-dependent numbers are not usable
    return meta


@contextmanager
def gpu_log(name):
    """nvidia-smi sampling every 200 ms into logs/gpu/<name>-<utc>.csv while the block runs."""
    d = ROOT / "logs/gpu"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.csv"
    q = "timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active"
    with open(path, "w") as f:
        p = subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv", "-lms", "200"], stdout=f,
                             stderr=subprocess.DEVNULL)
    try:
        yield str(path.relative_to(ROOT))
    finally:
        p.terminate()
        p.wait()


def load_quality(name, limit=None):
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{name}.jsonl")]
    return rows[:limit] if limit else rows


def tokenize_chunks(tok, row):
    """Per-chunk token ids (each chunk encoded on its own, as CB example/blend_musique.py:27-29)."""
    return [tok.encode(c, add_special_tokens=False) for c in row["chunks"]]


LLM_DEFAULTS = dict(model=MODEL_DIR, tokenizer=TOKENIZER, max_model_len=16384, gpu_memory_utilization=0.92,
                    enable_prefix_caching=False, seed=0, max_num_seqs=16)


def make_llm(**kw):
    from vllm import LLM
    if os.environ.get("TQGQA"):  # round 3: GQA-grouped TurboQuant decode, vLLM backend registry (tqgqa/plugin.py)
        sys.path.insert(0, str(ROOT))
        import tqgqa.plugin
        tqgqa.plugin.register()
        print(f"[tqgqa] TURBOQUANT backend overridden (TQGQA={os.environ['TQGQA']})", flush=True)
    return LLM(**{**LLM_DEFAULTS, **kw})


def make_async_llm(**kw):
    """AsyncLLM (engine core in its own process, as `vllm serve`) with make_llm's arguments; call it inside a running
    event loop. usage_context LLM_CLASS as in LLM (vllm/entrypoints/llm.py:344 in v0.31.0): the defaults of
    max_num_batched_tokens / max_num_seqs depend on it (engine/arg_utils.py:2861-2917, 3034-3070), and
    AsyncLLM.from_engine_args would use ENGINE_CONTEXT (v1/engine/async_llm.py:267), which has no entry there."""
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM
    return AsyncLLM.from_engine_args(AsyncEngineArgs(**{**LLM_DEFAULTS, **kw}), usage_context=UsageContext.LLM_CLASS)


def cuda_time(fn, warmup=3, iters=10):
    """Median/p10/p90 ms of fn() with CUDA events (no ncu on vast, CLAUDE.md)."""
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]
    return {"ms_p50": q(0.5), "ms_p10": q(0.1), "ms_p90": q(0.9), "iters": iters}
