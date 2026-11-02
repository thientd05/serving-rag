"""Is the KL floor of blend at every r < 1 the bottom-right mask? (phase-2 diagnosis, laptop GPU, after ref/diag_sink.py)

  .venv/bin/python -m ref.diag_mask --model Qwen/Qwen3-0.6B --limit 20

Observation (results/diagattn_*, diagsink_*): KL at the last prompt token stays ~1.4-2.3 (Qwen3-0.6B) for r = 0.16,
0.5 and 0.8 although the attention deviation of the query rows falls 10x, and is exactly 0 at r = 1. With query rows
scattered over the prompt, the bottom-right mask used by both codes [CB xformers.py:220, LMC flash_attn.py:91] lets
recomputed context tokens see later tokens (A4, ref/test_cacheblend.py); only r = 1 removes that. The original repo
has an exact mask commented out [CB xformers.py:219]. On Qwen3-30B-A3B the exact mask did not recover F1 (n = 90,
p2_diagnosis §2), but F1 at n = 90 is coarse; KL here is sharper.

Variants <how>_r<r>_<mask>, old KV as ref/diag_sink.py (std = chunks on their own, instr = behind the instruction
prefix), mask in {br (bottom-right, both codes), exact (causal at the original positions)}.
Rows go through infra/ckpt.py (results/diagmask_<model>/), resumable.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "infra"))
sys.path.insert(0, str(ROOT))
from ckpt import Ledger  # noqa: E402
from ref.cacheblend import RefQwen3Moe, blend  # noqa: E402
from ref.diag import QWEN3_NO_THINK, load  # noqa: E402
from ref.diag_sink import old_kv  # noqa: E402

VARIANTS = (("std", 0.16, "bottom_right"), ("std", 0.16, "exact"), ("std", 0.8, "bottom_right"),
            ("std", 0.8, "exact"), ("instr", 0.16, "exact"))
SHORT = {"bottom_right": "br", "exact": "exact"}


@torch.no_grad()
def run_one(ref, tok, row, think, variants=VARIANTS, cl=1):
    chunks = [tok.encode(c, add_special_tokens=False) for c in row["chunks"]]
    if think:
        chunks[-1] = chunks[-1] + tok.encode(QWEN3_NO_THINK, add_special_tokens=False)
    ans = tok.encode(row["answers"][0], add_special_tokens=False)
    ctx = [t for c in chunks[:-1] for t in c]
    q0 = len(ctx)
    a0 = q0 + len(chunks[-1])
    ids = ctx + chunks[-1] + ans
    N = len(ids)
    forced = list(range(q0, N))
    nf, nq = N - q0, a0 - q0
    dev = ref.m.embed_tokens.weight.device
    logits, _ = ref.prefill(ids, logits_pos=torch.tensor([a0 - 1], device=dev))
    lp_full = torch.log_softmax(logits[0].float(), -1)
    out = {"prompt_tokens": N, "q0": q0}
    pfx = {"std": (), "instr": chunks[0]}
    for how in dict.fromkeys(v[0] for v in variants):
        old = old_kv(ref, chunks[:-1], pfx[how])
        old = [(torch.cat([k, k.new_zeros((nf,) + k.shape[1:])]), torch.cat([v, v.new_zeros((nf,) + v.shape[1:])]))
               for k, v in old]
        for h, r, mask in variants:
            if h != how:
                continue
            res = blend(ref, ids, old, r=r, check_layers=(cl,), deviation="v", mask=mask, forced=forced, keep_kv=False)
            lp = torch.log_softmax(res.logits_forced[nq - 1].float(), -1)
            out[f"{how}_r{r}_{SHORT[mask]}"] = {"kl": torch.sum(lp_full.exp() * (lp_full - lp)).item(),
                                                "top1": bool(lp_full.argmax() == lp.argmax())}
        del old
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ds", default="musique_paper6")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--variants", default=None, help="how:r:mask,... (default VARIANTS); needs --tag")
    ap.add_argument("--tag", default="", help="suffix of the experiment name, one per variant set")
    a = ap.parse_args()
    assert (a.variants is None) == (not a.tag), "a new variant set goes to its own experiment (--tag)"
    variants = VARIANTS if a.variants is None else tuple(
        (h, float(r), mk) for h, r, mk in (v.split(":") for v in a.variants.split(",")))
    tok, m = load(a.model, getattr(torch, a.dtype), a.device)
    ref = RefQwen3Moe(m)
    think = "Qwen3" in a.model and "2507" not in a.model  # as ref/diag.py
    name = a.model.split("/")[-1].replace(".", "_")
    led = Ledger(f"diagmask{a.tag}_{name}", meta={"model": a.model, "ds": a.ds, "dtype": a.dtype,
                                             "variants": [list(v) for v in variants], "think": think,
                                             "check_layer": 1, "deviation": "v"})
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{a.ds}.jsonl")][: a.limit]
    for key, row in led.todo(rows, key=lambda row: f"{a.dtype}-{row['id']}"):
        res = run_one(ref, tok, row, think, variants)
        led.add(key, {"id": row["id"], **res})
        print(f"{key}: " + " ".join(f"{k}={v['kl']:.3f}" for k, v in res.items() if isinstance(v, dict)), flush=True)
        torch.cuda.empty_cache()
    led.close()


if __name__ == "__main__":
    main()
