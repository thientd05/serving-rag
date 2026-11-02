"""Attention-level diagnosis of CacheBlend's quality loss on Qwen3 (phase-2 step 1, laptop GPU, follows ref/diag.py).

  .venv/bin/python -m ref.diag_attn --model Qwen/Qwen3-0.6B --limit 20
  .venv/bin/python -m ref.diag_attn --model Qwen/Qwen2.5-0.5B-Instruct --limit 20

Same prompt/blend setup as ref/diag.py (musique_paper6, no separators, query + gold answer always recomputed, HKVD at
check layer 1 on V, bottom-right mask). All attention numbers are at the query rows (the tokens whose output matters),
over all heads; per layer.

  full stats   attention sparsity of full prefill (paper §4.2 explains why ~15% suffices by attention sparsity):
               ent (entropy, nats), ctx (mass on context tokens), top15 (share of the context mass held by the top 15%
               context keys), sink (mass on key 0)
  dattn        attention deviation, the paper's own target quantity (§4.1: L2 norm of A_i - A_i^full; Fig. 6 plots its
               mean over layers against r): mean over heads and query rows of the row-wise L2 norm
  kl, top1     as ref/diag.py, at the last prompt token
Variants:
  blend_r<r>   r in {0 (= full reuse), 0.16, 0.5, 0.8}: does the small model reproduce the 30B's curve (flat up to 0.5)?
  noise<K|V><s> no chunking at all: the *full* KV of the passages with relative noise s on K or on V only
               (x + s*|x|*u, u a random unit vector per token and KV head; layers after the check layer, like reuse).
               Same relative perturbation on both models => compares the models' sensitivity, independent of HKVD.
               The first chunk (instruction prefix, which holds the attention sink at key 0) is left exact, as in a
               real blend where it sits at the start of the prompt. s in {0.1, 0.3} is our choice (measured real V
               deviation is 0.3-0.85, K 0.2-0.45: p2_diagnosis §3, §8).
  noiseKall0.3 the same on K but over the first chunk too (incl. the sink): sensitivity to a perturbed sink; a real
               blend never does this (added 2026-10-16 after the sink took ~50% of the query attention in Qwen3-0.6B)
Rows go through infra/ckpt.py (results/diagattn_<model>/), resumable.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "infra"))
sys.path.insert(0, str(ROOT))
from ckpt import Ledger  # noqa: E402
from ref.cacheblend import RefQwen3Moe, blend, build_old_kv  # noqa: E402
from ref.diag import QWEN3_NO_THINK, load  # noqa: E402

RS = (0.0, 0.16, 0.5, 0.8)
NOISE = (("K", 0.1), ("K", 0.3), ("V", 0.1), ("V", 0.3), ("Kall", 0.3))


class AttnRec:
    """on_attn hook: gathers, per layer, the probs of the query rows (the last nf rows are the forced ones, query
    first) and hands [H, nq, N] to `on_layer(layer, A)`."""
    def __init__(self, ref, nf, nq, on_layer):
        self.nkv, self.nf, self.nq, self.on_layer = ref.nkv, nf, nq, on_layer
        self.parts, self.layer = [], 0

    def __call__(self, j, p):
        n = p.shape[1]
        self.parts.append(p[:, n - self.nf:n - self.nf + self.nq])
        if j == self.nkv - 1:
            self.on_layer(self.layer, torch.cat(self.parts))
            self.parts, self.layer = [], self.layer + 1


def full_stats(A, q0):
    c = A[..., :q0]
    k = max(1, int(0.15 * q0))
    return {"ent": round(-(A * A.clamp_min(1e-12).log()).sum(-1).mean().item(), 4),
            "ctx": round(c.sum(-1).mean().item(), 4),
            "top15": round((c.topk(k, dim=-1).values.sum(-1) / c.sum(-1).clamp_min(1e-12)).mean().item(), 4),
            "sink": round(A[..., 0].mean().item(), 4)}


def perturb(x, s, lo, hi, gen):
    """Rows lo..hi-1 of x [N, H, D] get relative noise s in a random direction (per token and head)."""
    u = torch.randn(x[lo:hi].shape, generator=gen, device="cpu").to(x.device, torch.float32)
    u = u / u.norm(dim=-1, keepdim=True)
    y = x.clone()
    y[lo:hi] = (x[lo:hi].float() + s * x[lo:hi].float().norm(dim=-1, keepdim=True) * u).to(x.dtype)
    return y


@torch.no_grad()
def run_one(ref, tok, row, think, seed, rs=RS, noise=NOISE, cl=1):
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

    A_full, stats = [], []

    def keep(l, A):
        stats.append(full_stats(A, q0))
        A_full.append(A)

    ref.on_attn = AttnRec(ref, nf, nq, keep)
    fpos = torch.tensor([a0 - 1], device=dev)  # last prompt token
    logits, full_kv = ref.prefill(ids, logits_pos=fpos)
    ref.on_attn = None
    lp_full = torch.log_softmax(logits[0].float(), -1)

    def measure(old, r):
        dattn = []
        ref.on_attn = AttnRec(ref, nf, nq,
                              lambda l, A: dattn.append(round((A - A_full[l]).norm(dim=-1).mean().item(), 4)))
        res = blend(ref, ids, old, r=r, check_layers=(cl,), deviation="v", forced=forced, keep_kv=False)
        ref.on_attn = None
        lp = torch.log_softmax(res.logits_forced[nq - 1].float(), -1)
        return {"kl": torch.sum(lp_full.exp() * (lp_full - lp)).item(), "top1": bool(lp_full.argmax() == lp.argmax()),
                "dattn": dattn, "n_sel": len(res.selected)}

    def pad(kv):
        p = N - q0
        return [(torch.cat([k[:q0], k.new_zeros((p,) + k.shape[1:])]), torch.cat([v[:q0], v.new_zeros((p,) + v.shape[1:])]))
                for k, v in kv]

    out = {"prompt_tokens": N, "q0": q0, "nq": nq, "full": stats}
    old = pad(build_old_kv(ref, chunks[:-1]))
    for r in rs:
        out[f"blend_r{r}"] = measure(old, r)
    del old
    gen = torch.Generator().manual_seed(seed)
    for which, s in noise:  # nothing selected (r = 0), like reuse
        lo = 0 if which.endswith("all") else len(chunks[0])
        noisy = pad([(perturb(k, s, lo, q0, gen), v) if which.startswith("K") else (k, perturb(v, s, lo, q0, gen))
                     for k, v in full_kv])
        out[f"noise{which}{s}"] = measure(noisy, 0.0)
        del noisy
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ds", default="musique_paper6")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tok, m = load(a.model, getattr(torch, a.dtype), a.device)
    ref = RefQwen3Moe(m)
    think = "Qwen3" in a.model and "2507" not in a.model  # as ref/diag.py
    name = a.model.split("/")[-1].replace(".", "_")
    led = Ledger(f"diagattn_{name}", meta={"model": a.model, "ds": a.ds, "dtype": a.dtype, "r": list(RS),
                                             "noise": [list(x) for x in NOISE], "think": think, "check_layer": 1,
                                             "deviation": "v", "mask": "bottom_right"})
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{a.ds}.jsonl")][: a.limit]
    for i, (key, row) in enumerate(led.todo(rows, key=lambda row: f"{a.dtype}-{row['id']}")):
        res = run_one(ref, tok, row, think, seed=zlib.crc32(key.encode()))
        led.add(key, {"id": row["id"], **res})
        print(f"{key}: N={res['prompt_tokens']} KL r0.16={res['blend_r0.16']['kl']:.3f} "
              f"noiseK0.3={res['noiseK0.3']['kl']:.3f} noiseV0.3={res['noiseV0.3']['kl']:.3f}", flush=True)
        torch.cuda.empty_cache()
    led.close()


if __name__ == "__main__":
    main()
