"""End-to-end correctness of the GQA-grouped TurboQuant decode (tqgqa/plugin.py) before any throughput challenge
(round 3, reports/round3.md §3: "phải kiểm end-to-end trước khi dùng").

Config 1.1 after round 2 (results/tune_c11/refine_final.json: + KV turboquant_4bit_nc + W4A8 FP8), prefix cache off,
greedy. Two workloads per variant:
  short  first --n MuSiQue rows of data/quality/musique_r15.jsonl, full prompt (chunks concatenated, as bench/quality.py
         --system full), the row's max_tokens; F1 by bench/metrics.py score()
  long   first 16 of those prompts, 256 tokens with ignore_eos: where does greedy decoding first diverge from base?
Variants (one process each, the backend is chosen when the engine is built):
  base     vLLM's kernel
  base_b4  vLLM's kernel, max_num_seqs 4: other batch composition => the numeric noise every config change carries
           (reports/tune_full.md §2: greedy output changes with batching)
  gqa      TQGQA=fp16 (tqgqa/plugin.py registered through register_backend)
  python tqgqa/e2e_check.py --variant base|base_b4|gqa   -> results/round3/e2e_<variant>.json
  python tqgqa/e2e_check.py --compare                    -> table on stdout + results/round3/e2e_compare.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "infra"))
OUT = ROOT / "results/round3"
ENGINE = {"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048,
          "max_num_seqs": 16}


def run(variant, n):
    os.environ["VLLM_MARLIN_INPUT_DTYPE"] = "fp8"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if variant == "gqa":
        os.environ["TQGQA"] = "fp16"
        import tqgqa.plugin
        tqgqa.plugin.register()
    from vllm import SamplingParams
    from ckpt import atomic_write
    from common import load_quality, make_llm, tokenize_chunks
    from metrics import score
    kw = {**ENGINE, "kv_cache_dtype": "turboquant_4bit_nc", "enable_prefix_caching": False}
    if variant == "base_b4":
        kw["max_num_seqs"] = 4
    llm = make_llm(**kw)
    # proof the override is live: tqgqa's _decode_attention runs in Python at least while CUDA graphs are captured
    impl = f"tqgqa calls {sys.modules['tqgqa.plugin'].CALLS[0]}" if variant == "gqa" else "vllm"
    if variant == "gqa":
        assert sys.modules["tqgqa.plugin"].CALLS[0] > 0, "TQGQA registered but never called: backend not overridden"
    tok = llm.get_tokenizer()
    rows = load_quality("musique_r15", n)
    ids = [sum(tokenize_chunks(tok, r), []) for r in rows]
    outs = llm.generate([{"prompt_token_ids": x} for x in ids],
                        [SamplingParams(temperature=0, max_tokens=r["max_tokens"]) for r in rows], use_tqdm=False)
    short = {r["id"]: {"text": o.outputs[0].text, "f1": score(r, o.outputs[0].text, tok)} for r, o in zip(rows, outs)}
    outs = llm.generate([{"prompt_token_ids": x} for x in ids[:16]],
                        SamplingParams(temperature=0, max_tokens=256, ignore_eos=True), use_tqdm=False)
    long = {r["id"]: list(o.outputs[0].token_ids) for r, o in zip(rows[:16], outs)}
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_write(OUT / f"e2e_{variant}.json", json.dumps({"variant": variant, "engine": kw, "backend": impl,
                                                          "short": short, "long": long}))
    f1 = sum(v["f1"] for v in short.values()) / len(short)
    print(f"[e2e] {variant}: backend {impl}; {len(short)} short, F1 {f1:.4f}", flush=True)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def compare():
    from ckpt import atomic_write
    d = {v: json.loads((OUT / f"e2e_{v}.json").read_text()) for v in ("base", "base_b4", "gqa")}
    base = d["base"]
    res = {}
    for v in ("base_b4", "gqa"):
        s, ls = d[v]["short"], d[v]["long"]
        same = sum(s[k]["text"] == base["short"][k]["text"] for k in base["short"]) / len(base["short"])
        fd = [first_diff(ls[k], base["long"][k]) for k in base["long"]]
        res[v] = {"backend": d[v]["backend"], "f1": sum(x["f1"] for x in s.values()) / len(s),
                  "identical_short": same, "first_diff_long": fd,
                  "first_diff_long_median": sorted(fd)[len(fd) // 2]}
    res["base"] = {"backend": base["backend"], "f1": sum(x["f1"] for x in base["short"].values()) / len(base["short"])}
    atomic_write(OUT / "e2e_compare.json", json.dumps(res, indent=1))
    print(f"base F1 {res['base']['f1']:.4f} ({res['base']['backend']})")
    for v in ("base_b4", "gqa"):
        r = res[v]
        print(f"{v:8s} F1 {r['f1']:.4f}; short answers identical to base {r['identical_short']:.1%}; long: first "
              f"token differing from base, median {r['first_diff_long_median']} of 256 ({r['backend']}): "
              f"{r['first_diff_long']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["base", "base_b4", "gqa"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    compare() if a.compare else run(a.variant, a.n)
