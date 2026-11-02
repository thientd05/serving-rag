"""Does each standalone chunk's first token turn into a spurious attention sink? (phase-2 diagnosis, laptop GPU)

  .venv/bin/python -m ref.diag_sink --model Qwen/Qwen3-0.6B --limit 20

Observation that motivates it (results/diagattn_Qwen3-0_6B): the query rows put ~47% of their attention on key 0 in
full prefill (an attention sink). A chunk computed on its own starts at position 0, so its first token may get
sink-like KV, which the full prefill does not have there; a blend then shows 6 extra sinks to the query.
The original CacheBlend computes each chunk behind BOS and drops the BOS row [CB example/blend_musique.py:70-82,
s_start_1_len = 1 at :51], so with Mistral the sink is BOS, not the chunk's first token. Qwen has no BOS.

Same setup as ref/diag_attn.py (musique_paper6, query + gold answer forced, HKVD check layer 1 on V, bottom-right mask).
How the old KV of passage chunks 1..k is computed (chunk 0, the instruction prefix, starts the prompt in every case):
  std    on its own (as LMCache and our runs so far)
  bos    behind one token, the prompt's first token <|im_start|>, as the analog of CB's BOS (our choice: Qwen has none)
  instr  behind the whole instruction prefix (chunk 0, ~43 tokens), as tried on Qwen3-30B in p2_diagnosis §2
Per variant <how>_r<r>, r in {0, 0.16}: kl, top1, dattn (as ref/diag_attn.py) and cs (query attention mass on the
first tokens of passage chunks 1..k, per layer); also cs of full prefill.
Rows go through infra/ckpt.py (results/diagsink_<model>/), resumable.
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
from ref.cacheblend import RefQwen3Moe, blend, chunk_kv  # noqa: E402
from ref.diag import QWEN3_NO_THINK, load  # noqa: E402
from ref.diag_attn import AttnRec  # noqa: E402

RS = (0.0, 0.16)
HOWS = ("std", "bos", "instr")


@torch.no_grad()
def old_kv(ref, chunks, pfx):
    """Chunk 0 on its own (it starts the prompt); chunks 1.. behind `pfx`; RoPE-shifted to their prompt positions."""
    ks, vs, start = [[] for _ in ref.layers], [[] for _ in ref.layers], 0
    for i, c in enumerate(chunks):
        kv, local = chunk_kv(ref, c, pfx if i else ())
        for j, (k, v) in enumerate(kv):
            ks[j].append(ref.rope_shift(k, start - local))
            vs[j].append(v)
        start += len(c)
    return [(torch.cat(k), torch.cat(v)) for k, v in zip(ks, vs)]


@torch.no_grad()
def run_one(ref, tok, row, think, rs=RS, hows=HOWS, cl=1):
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
    starts, s = [], len(chunks[0])
    for c in chunks[1:-1]:
        starts.append(s)
        s += len(c)
    starts_t = torch.tensor(starts, device=dev)

    A_full, cs_full = [], []

    def keep(l, A):
        A_full.append(A)
        cs_full.append(round(A[..., starts_t].sum(-1).mean().item(), 4))

    ref.on_attn = AttnRec(ref, nf, nq, keep)
    logits, _ = ref.prefill(ids, logits_pos=torch.tensor([a0 - 1], device=dev))
    ref.on_attn = None
    lp_full = torch.log_softmax(logits[0].float(), -1)

    def measure(old, r):
        dattn, cs = [], []

        def rec(l, A):
            dattn.append(round((A - A_full[l]).norm(dim=-1).mean().item(), 4))
            cs.append(round(A[..., starts_t].sum(-1).mean().item(), 4))
        ref.on_attn = AttnRec(ref, nf, nq, rec)
        res = blend(ref, ids, old, r=r, check_layers=(cl,), deviation="v", forced=forced, keep_kv=False)
        ref.on_attn = None
        lp = torch.log_softmax(res.logits_forced[nq - 1].float(), -1)
        return {"kl": torch.sum(lp_full.exp() * (lp_full - lp)).item(), "top1": bool(lp_full.argmax() == lp.argmax()),
                "dattn": dattn, "cs": cs}

    out = {"prompt_tokens": N, "q0": q0, "n_chunks": len(starts), "cs_full": cs_full}
    pfx = {"std": (), "bos": ids[:1], "instr": chunks[0]}
    for how in hows:
        old = old_kv(ref, chunks[:-1], pfx[how])
        old = [(torch.cat([k, k.new_zeros((nf,) + k.shape[1:])]), torch.cat([v, v.new_zeros((nf,) + v.shape[1:])]))
               for k, v in old]
        for r in rs:
            out[f"{how}_r{r}"] = measure(old, r)
        del old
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
    led = Ledger(f"diagsink_{name}", meta={"model": a.model, "ds": a.ds, "dtype": a.dtype, "r": list(RS),
                                             "hows": list(HOWS), "think": think, "check_layer": 1, "deviation": "v",
                                             "mask": "bottom_right"})
    rows = [json.loads(l) for l in open(ROOT / "data/quality" / f"{a.ds}.jsonl")][: a.limit]
    for key, row in led.todo(rows, key=lambda row: f"{a.dtype}-{row['id']}"):
        res = run_one(ref, tok, row, think)
        led.add(key, {"id": row["id"], **res})
        print(f"{key}: N={res['prompt_tokens']} KL std/bos/instr r0.16 = "
              + " / ".join(f"{res[h + '_r0.16']['kl']:.3f}" for h in HOWS)
              + f"  cs full {sum(res['cs_full']) / len(res['cs_full']):.3f} std r0 "
              f"{sum(res['std_r0.0']['cs']) / len(res['std_r0.0']['cs']):.3f}", flush=True)
        torch.cuda.empty_cache()
    led.close()


if __name__ == "__main__":
    main()
