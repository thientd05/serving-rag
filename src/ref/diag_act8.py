"""Why does W4A8-INT8 (VLLM_MARLIN_INPUT_DTYPE=int8) give garbage on Qwen3-30B-A3B while W4A8-FP8 works
(reports/quality_accept.md §3b)? Hypothesis H2 (LLM.int8(), Dettmers et al. 2022; SmoothQuant, Xiao et al. ICML 2023):
activation outlier channels make plain per-token symmetric INT8 round most values to 0, while FP8 e4m3 keeps them
through its exponent. Laptop test on Qwen3-0.6B (fp16): fake-quantize the input of every nn.Linear except lm_head,
per token, as Marlin W4A8 quantizes activations (marlin_utils.py:741 per_token_quant_int8; FP8 per-token QuantFP8),
weights untouched, and compare greedy answers / first-token KL with the unquantized model. Also records per-token
outlier stats (max|x| / median|x|) of the Linear inputs.
  python3 src/ref/diag_act8.py --n 20 [--model Qwen/Qwen3-8B --exp diag_act8_8b]                                                           (2026-10-23)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra"))
from ckpt import Ledger  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"


def fq_int8(x):
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127.0
    return (x / s).round().clamp(-127, 127) * s


def fq_fp8(x):
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 448.0
    return (x / s).to(torch.float8_e4m3fn).to(x.dtype) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ds", default="musique_paper6")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--exp", default="diag_act8")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16 if "8B" in a.model else torch.float16).cuda().eval()  # no accelerate on vast
    mode = {"q": None}
    stats = []

    def hook(mod, args):
        x = args[0]
        if mode["q"] == "stats":
            ax = x.detach().abs().float().reshape(-1, x.shape[-1])
            ratio = ax.amax(-1) / ax.median(-1).values.clamp(min=1e-6)
            frac0 = ((ax / ax.amax(-1, keepdim=True).clamp(min=1e-8) * 127).round() == 0).float().mean(-1)
            stats.append((ratio.median().item(), ratio.max().item(), frac0.mean().item()))
            return None
        if mode["q"] is None:
            return None
        return ((fq_int8 if mode["q"] == "int8" else fq_fp8)(x),) + tuple(args[1:])

    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and "lm_head" not in name:
            m.register_forward_pre_hook(hook)
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{a.ds}.jsonl")][: a.n]
    led = Ledger(a.exp, meta={"model": a.model, "ds": a.ds})
    for key, row in led.todo(rows, key=lambda r: r["id"]):
        ids = tok("".join(row["chunks"]), return_tensors="pt").input_ids.cuda()
        out = {}
        with torch.no_grad():
            for q in (None, "int8", "fp8"):
                mode["q"] = q
                logits = model(ids, logits_to_keep=1).logits[0, -1].float()
                gen = model.generate(ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:]
                out[q or "fp16"] = (torch.log_softmax(logits, -1), tok.decode(gen, skip_special_tokens=True).strip())
            stats.clear()
            mode["q"] = "stats"
            model(ids, logits_to_keep=1)
        ref_lp = out["fp16"][0]
        res = {"id": row["id"], "tokens": ids.shape[1], "answer_fp16": out["fp16"][1]}
        for q in ("int8", "fp8"):
            lp = out[q][0]
            res[f"kl_{q}"] = float((ref_lp.exp() * (ref_lp - lp)).sum())
            res[f"answer_{q}"] = out[q][1]
            res[f"same_{q}"] = out[q][1] == out["fp16"][1]
        res["outlier_ratio_median"] = float(torch.tensor([s[0] for s in stats]).median())
        res["outlier_ratio_max"] = max(s[1] for s in stats)
        res["int8_frac_zero_mean"] = float(torch.tensor([s[2] for s in stats]).mean())
        led.add(key, res)
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "id"}, flush=True)
    led.close()


if __name__ == "__main__":
    main()
