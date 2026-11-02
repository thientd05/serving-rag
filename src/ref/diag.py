"""Diagnose why CacheBlend loses quality on Qwen3 (phase-2 step 1, laptop GPU, no rented GPU).

  .venv/bin/python -m ref.diag --model Qwen/Qwen3-0.6B --limit 20
  .venv/bin/python -m ref.diag --model Qwen/Qwen2.5-0.5B-Instruct --limit 20

Same reference CacheBlend as ref/cacheblend.py (HKVD, one check layer, V deviation, bottom-right mask) on real
small models, so families can be compared without vLLM/LMCache. The prompt is the *_paper6 QA prompt (bench/data.py)
without separators; every chunk except the query is computed on its own, the query chunk and the gold answer are
always recomputed (forced). Generation is replaced by teacher forcing on the first gold answer, because F1 of small
models is too noisy at n = 20-50.

Per request and variant, against full prefill of the same tokens:
  d_nll      mean NLL per answer token, blend minus full (> 0: blend is worse)
  top1       argmax at the last prompt token equals full's (first output token unchanged)
  kl         KL(full || blend) of the next-token distribution at the last prompt token
  hdev[l]    relative deviation of the residual stream after layer l at the query tokens, mean over tokens
Variants:
  blend_r<r>   HKVD as in the codes (check layer 1, V deviation, top r)
  oracle_r<r>  same number of tokens, chosen by the true V deviation (old vs full KV) averaged over layers > check
               layer: an upper bound on what *selection* alone can recover (diagnostic, not a proposed algorithm)
  reuse        r = 0: only the query and answer are recomputed
Also per request: KV deviation profile (median relative V deviation, top-15% share) as in bench/analyze.py kvdebug.
Rows go through infra/ckpt.py (results/diag_<model>/), so a rerun only does the missing requests.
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
from ref.cacheblend import RefQwen3Moe, blend, build_old_kv  # noqa: E402

QWEN3_NO_THINK = "<think>\n\n</think>\n\n"  # Qwen3 hybrid chat template, enable_thinking=False


def load(model, dtype, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    m = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, attn_implementation="eager").to(device).eval()
    return tok, m


def rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6))


@torch.no_grad()
def run_one(ref, tok, row, rs, think, cl=1):
    chunks = [tok.encode(c, add_special_tokens=False) for c in row["chunks"]]
    if think:
        chunks[-1] = chunks[-1] + tok.encode(QWEN3_NO_THINK, add_special_tokens=False)
    ans = tok.encode(row["answers"][0], add_special_tokens=False)
    ctx = [t for c in chunks[:-1] for t in c]
    q0 = len(ctx)                       # first query token
    a0 = q0 + len(chunks[-1])           # first answer token
    ids = ctx + chunks[-1] + ans
    N = len(ids)
    forced = list(range(q0, N))
    nq = a0 - q0                        # query tokens among the forced ones
    dev = ref.m.embed_tokens.weight.device

    full_tr = []
    fpos = torch.arange(q0, N, device=dev)
    logits, full_kv = ref.prefill(ids, trace=full_tr, trace_pos=fpos, logits_pos=fpos)
    lp_full = torch.log_softmax(logits.float(), -1)  # rows = positions q0..N-1, like blend's forced rows
    tgt = torch.as_tensor(ans, device=dev)
    nll_full = -lp_full[nq - 1:nq - 1 + len(ans)].gather(1, tgt[:, None]).mean().item()

    old = build_old_kv(ref, chunks[:-1])
    pad = N - q0
    old = [(torch.cat([k, k.new_zeros((pad,) + k.shape[1:])]), torch.cat([v, v.new_zeros((pad,) + v.shape[1:])]))
           for k, v in old]

    # KV deviation profile over context tokens (layers after the check layer) and the oracle ranking
    vdev = torch.stack([rel(old[l][1][:q0].float(), full_kv[l][1][:q0].float()).mean(-1) for l in range(len(old))])
    prof = {}
    for l in sorted({cl, len(old) // 4, len(old) // 2, 3 * len(old) // 4, len(old) - 1}):
        d = vdev[l]
        sq = torch.sort(d ** 2, descending=True).values
        prof[l] = {"v_med": round(d.median().item(), 4), "top15": round((sq[: int(0.15 * len(sq))].sum() / sq.sum()).item(), 4)}
    oracle_score = vdev[cl + 1:].mean(0)
    del full_kv

    out = {"prompt_tokens": N, "answer_tokens": len(ans), "nll_full": nll_full, "kv_profile": prof}
    variants = [(f"blend_r{r}", r, None) for r in rs] + [("reuse", 0.0, None)]
    variants += [(f"oracle_r{r}", r, torch.topk(oracle_score, int(q0 * r)).indices) for r in rs if 0 < r < 1]
    for name, r, sel in variants:
        tr = []
        res = blend(ref, ids, old, r=r, check_layers=(cl,), deviation="v", forced=forced, select=sel, trace=tr,
                    keep_kv=False)
        lp = torch.log_softmax(res.logits_forced.float(), -1)  # rows = forced positions q0..N-1
        nll = -lp[nq - 1:nq - 1 + len(ans)].gather(1, tgt[:, None]).mean().item()
        p_full, p_bl = lp_full[nq - 1], lp[nq - 1]
        kl = torch.sum(p_full.exp() * (p_full - p_bl)).item()
        hdev = [round(rel(b[:nq], f[:nq]).mean().item(), 4) for b, f in zip(tr, full_tr)]
        out[name] = {"d_nll": nll - nll_full, "top1": bool(p_full.argmax() == p_bl.argmax()), "kl": kl,
                     "hdev": hdev, "n_sel": len(res.selected)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ds", default="musique_paper6")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--r", type=float, nargs="+", default=[0.16, 1.0])
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tok, m = load(a.model, getattr(torch, a.dtype), a.device)
    ref = RefQwen3Moe(m)
    think = "Qwen3" in a.model and "2507" not in a.model  # hybrid-thinking checkpoints expect the empty think block
    name = a.model.split("/")[-1].replace(".", "_")
    led = Ledger(f"diag_{name}", meta={"model": a.model, "ds": a.ds, "dtype": a.dtype, "r": a.r, "think": think,
                                         "check_layer": 1, "deviation": "v", "mask": "bottom_right"})
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{a.ds}.jsonl")][: a.limit]
    for key, row in led.todo(rows, key=lambda row: f"{a.dtype}-{row['id']}"):
        res = run_one(ref, tok, row, a.r, think)
        led.add(key, {"id": row["id"], **res})
        b = res.get("blend_r0.16", {})
        print(f"{key}: N={res['prompt_tokens']} nll_full={res['nll_full']:.3f} "
              f"d_nll r0.16={b.get('d_nll', float('nan')):+.3f} reuse={res['reuse']['d_nll']:+.3f}", flush=True)
        torch.cuda.empty_cache()
    led.close()


if __name__ == "__main__":
    main()
