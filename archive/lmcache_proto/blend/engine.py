"""Own selective-recompute engine for non-prefix KV reuse (phase 2, methods beyond LMCache's HKVD).

LMCache's in-process blender interleaves loading and computing layer by layer and picks tokens at one check layer
(LMC v0.5.6 compute/blend/blender.py:60-121). ProphetKV needs the query to run through *all* layers on the reused KV
before any token is chosen, which that loop cannot do. So LMCache only loads the old (RoPE-fixed) KV into vLLM's paged
memory, as for full reuse, and this engine then recomputes the chosen context tokens directly on the paged KV with the
model's own layers. vLLM computes the query tokens afterwards as usual (full attention over the paged KV).

Methods (spec "name:key=val,..."; every method recomputes the separator gaps, whose loaded KV is zero
[LMC gpu_connectors.py:915-917], and never the first segment, which starts the prompt and is exact):
  hkvd:r=0.16,cl=1,dev=k     CacheBlend [P §4.3]: all tokens up to check layer cl, then the top r by squared deviation
                             of K (LMCache, blender.py:87-101) or V (original repo, xformers.py:209-211) at cl.
                             Layers <= cl write fresh KV for every token (as the original repo; LMCache keeps the old
                             KV of unselected tokens at cl).
  grad:1=0.3,8=0.2,16=0.16   gradual filtering [P §4.3, Fig. 9]: at layer l keep the top r_l (fraction of all context
                             tokens) of the current set by deviation at l; r_l must not increase. The paper gives no
                             r_l values: they are our choice.
  epic:k=32 | epic:r=0.16    EPIC / LegoLink [arXiv 2410.15332]: recompute the first k tokens (or the first ceil(r*len)
                             tokens) of every reused chunk, at all layers.
  prophet:r=0.2              ProphetKV [arXiv 2602.02579 §4.2-4.3]: Stage I runs the query tokens through all layers on
                             the reused KV; alpha_l(t) = attention of the query to context token t, averaged over query
                             tokens (Eq. 2) and, our choice where the text is silent, over heads; alpha(t) = mean over
                             layers (Eq. 7). Stage II recomputes the top r context tokens at all layers.
  full                       recompute every context token (r = 1): must reproduce full prefill.
Common keys: mask=exact|br (attention of recomputed tokens: causal at original positions, or bottom-right aligned as
flash_attn_varlen(causal=True) in LMCache, compute/attention/flash_attn.py:91).
Budgets count context tokens excluding forced ones: int(r * candidates), as CB xformers.py:209 / LMC blender.py:98.
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- spec
@dataclass
class Spec:
    name: str
    r: float = 0.16
    cl: int = 1
    dev: str = "k"
    k: int = 0
    mask: str = "exact"
    sched: dict = field(default_factory=dict)  # grad: layer -> ratio
    T: float = 1.0      # APE temperature on reused context keys (generation by the engine)
    S: float = 1.0      # APE scaling of the reused context's attention mass
    gen: bool = False   # the engine generates the answer itself (needed for APE; T = S = 1 is a plain check)

    @property
    def generates(self):
        return self.gen or self.T != 1.0 or self.S != 1.0

    @property
    def tag(self):
        s = {"hkvd": f"hkvd{self.r}cl{self.cl}{self.dev}", "full": "full", "prophet": f"prophet{self.r}",
             "epic": f"epic{'k' + str(self.k) if self.k else self.r}",
             "grad": "grad" + "_".join(f"{l}-{v}" for l, v in sorted(self.sched.items()))}[self.name]
        s += "" if self.mask == "exact" else "-br"
        if self.T != 1.0 or self.S != 1.0:
            s += f"-T{self.T}S{self.S}"
        elif self.gen:
            s += "-gen"
        return s


def parse_spec(text):
    name, _, rest = text.partition(":")
    sp = Spec(name)
    for kv in filter(None, rest.split(",")):
        key, val = kv.split("=")
        if name == "grad" and key.isdigit():
            sp.sched[int(key)] = float(val)
        elif key in ("r", "T", "S"):
            setattr(sp, key, float(val))
        elif key == "gen":
            sp.gen = val not in ("0", "false")
        elif key in ("cl", "k"):
            setattr(sp, key, int(val))
        elif key in ("dev", "mask"):
            setattr(sp, key, val)
        else:
            raise ValueError(f"unknown key {key} in {text}")
    assert sp.name in ("hkvd", "grad", "epic", "prophet", "full"), sp.name
    assert sp.mask in ("exact", "br") and sp.dev in ("k", "v")
    if sp.name == "grad":
        vals = [sp.sched[l] for l in sorted(sp.sched)]
        assert vals and all(a >= b for a, b in zip(vals, vals[1:])), "gradual ratios must not increase"
    return sp


# ---------------------------------------------------------------------------------------------- model ops
class VllmQwen3Ops:
    """vLLM Qwen3 / Qwen3-MoE decoder layers (vllm/model_executor/models/qwen3_moe.py Qwen3MoeAttention.forward,
    Qwen3MoeDecoderLayer.forward). State = (hidden, residual) as in vLLM's fused residual RMSNorm."""

    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        a = self.layers[0].self_attn
        self.nh, self.nkv, self.hd = a.num_heads, a.num_kv_heads, a.head_dim
        self.scale = getattr(a, "scaling", self.hd ** -0.5)

    def embed(self, ids):
        m = self.model
        if hasattr(m, "embed_input_ids"):
            h = m.embed_input_ids(ids)
        elif hasattr(m, "get_input_embeddings"):
            h = m.get_input_embeddings(ids)
        else:
            h = m.model.embed_tokens(ids)
        return (h, None)

    @staticmethod
    def index(state, idx):
        h, res = state
        return (h[idx], None if res is None else res[idx])

    def qkv(self, i, state, pos):
        L = self.layers[i]
        a = L.self_attn
        h, res = state
        if res is None:
            res = h
            x = L.input_layernorm(h)
        else:
            x, res = L.input_layernorm(h, res)
        qkv, _ = a.qkv_proj(x)
        q, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        n = q.shape[0]
        q = a.q_norm(q.view(n, self.nh, self.hd)).view(n, -1)
        k = a.k_norm(k.view(n, self.nkv, self.hd)).view(n, -1)
        q, k = a.rotary_emb(pos, q, k)
        return q.view(n, self.nh, self.hd), k.view(n, self.nkv, self.hd), v.view(n, self.nkv, self.hd), res

    def post(self, i, res, attn):
        L = self.layers[i]
        o, _ = L.self_attn.o_proj(attn.reshape(attn.shape[0], -1))
        h, res = L.post_attention_layernorm(o, res)
        return (L.mlp(h), res)

    def logits(self, state):
        h, res = state
        x, _ = self.model.model.norm(h, res)  # Qwen3MoeModel.forward's final norm (qwen3_moe.py:517)
        return self.model.compute_logits(x)


class RefOps:
    """Same interface over ref/cacheblend.py's RefQwen3Moe (HF weights), for CPU tests. State = (residual stream,)."""

    def __init__(self, ref):
        self.ref = ref
        self.layers = ref.layers
        self.nh, self.nkv, self.hd = ref.nh, ref.nkv, ref.hd
        self.scale = self.hd ** -0.5

    def embed(self, ids):
        return (self.ref.m.embed_tokens(ids),)

    @staticmethod
    def index(state, idx):
        return (state[0][idx],)

    def qkv(self, i, state, pos):
        L = self.layers[i]
        q, k, v = self.ref.qkv(L, L.input_layernorm(state[0]), pos)
        return q, k, v, state[0]

    def post(self, i, res, attn):
        L = self.layers[i]
        h = res + L.self_attn.o_proj(attn.reshape(attn.shape[0], -1))
        return (h + self.ref.mlp(L, L.post_attention_layernorm(h)),)

    def logits(self, state):
        return self.ref.logits(state[0])


# ---------------------------------------------------------------------------------------------- KV stores
class DenseKV:
    """Per-layer K, V [N, Hkv, D] tensors (tests)."""

    def __init__(self, kv):
        self.kv = [(k.clone(), v.clone()) for k, v in kv]

    def get(self, i):
        return self.kv[i]

    def put(self, i, idx, k, v):
        self.kv[i][0][idx] = k.to(self.kv[i][0].dtype)
        self.kv[i][1][idx] = v.to(self.kv[i][1].dtype)


class PagedKV:
    """vLLM 0.31 paged layers [NB, BS, NH, 2*HS] (K = [..., :HS], V = [..., HS:], vllm/v1/kv_cache_layout.py:15-28),
    addressed by slot = block * BS + offset for the context tokens (as blend/patch.py kv_transfer_cs)."""

    def __init__(self, kvcaches, slot_mapping):
        self.kvc = kvcaches
        s = slot_mapping.long()
        assert bool((s >= 0).all()), "context tokens must all have slots"
        bs = kvcaches[0].shape[1]
        self.blk, self.off = s // bs, s % bs
        self.hs = kvcaches[0].shape[3] // 2

    def get(self, i):
        x = self.kvc[i][self.blk, self.off]
        return x[..., :self.hs], x[..., self.hs:]

    def put(self, i, idx, k, v):
        kv = self.kvc[i]
        kv[self.blk[idx], self.off[idx]] = torch.cat([k, v], dim=-1).to(kv.dtype)


# ---------------------------------------------------------------------------------------------- attention
ROWS = 256  # query rows per masked attention call: SDPA with a mask may fall back to the math kernel, which
             # materializes [Hq, rows, N] (a 1900-row partial-hit query OOMed on L4, logs/p2methods2.log 2026-10-17)


def attend(q, q_pos, K, V, mask, scale, causal_full=False):
    """q [n, Hq, D] at positions q_pos over keys K, V [N, Hkv, D] at positions 0..N-1."""
    n, N = q.shape[0], K.shape[0]
    kt, vt = K.transpose(0, 1)[None], V.transpose(0, 1)[None]
    if causal_full:
        out = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kt, vt, is_causal=True, scale=scale,
                                             enable_gqa=True)
        return out[0].transpose(0, 1)  # [n, Hq, D]
    keys = torch.arange(N, device=q.device)[None, :]
    outs = []
    for a in range(0, n, ROWS):
        b = min(n, a + ROWS)
        if mask == "exact":
            allowed = keys <= q_pos[a:b, None]
        else:  # bottom-right aligned: row j sees keys <= j + N - n
            allowed = keys <= torch.arange(a, b, device=q.device)[:, None] + (N - n)
        o = F.scaled_dot_product_attention(q[a:b].transpose(0, 1)[None], kt, vt, attn_mask=allowed[None, None],
                                           scale=scale, enable_gqa=True)
        outs.append(o[0].transpose(0, 1))
    return torch.cat(outs)


def attn_probs_cols(q, K, scale, n_ctx):
    """Query rows attending to K (context first, then the query rows themselves, causal among them):
    returns the attention mass on each context column averaged over query rows and heads, [n_ctx] fp32."""
    n, N = q.shape[0], K.shape[0]
    g = q.shape[1] // K.shape[1]
    Kr = K.repeat_interleave(g, dim=1).float()
    tot = torch.zeros(n_ctx, dtype=torch.float32, device=q.device)
    for a in range(0, n, ROWS):
        b = min(n, a + ROWS)
        s = torch.einsum("nhd,khd->hnk", q[a:b].float(), Kr) * scale
        qi = torch.arange(a, b, device=q.device)[:, None] + n_ctx
        s = s.masked_fill(~(torch.arange(N, device=q.device)[None, :] <= qi)[None], float("-inf"))
        tot += torch.softmax(s, dim=-1)[..., :n_ctx].sum(dim=(0, 1))
    return tot / (n * q.shape[1])


# ---------------------------------------------------------------------------------------------- engine
def chunk_starts(is_gap, first_len):
    """First token of every reused segment except the first one (which starts the prompt); is_gap: CPU bool mask."""
    n = len(is_gap)
    return [p for p in range(first_len, n) if not is_gap[p] and (p == 0 or is_gap[p - 1])]


def first_segment_len(n_ctx, is_gap_cpu):
    gi = torch.where(is_gap_cpu)[0]
    return int(gi[0]) if len(gi) else n_ctx


@torch.no_grad()
def run(ops, store, ctx_ids, spec, gaps=None, query_ids=None, stats=None, first_len=None, seg_starts=None):
    """Recompute part of the context KV in `store` (already holding the reused KV of tokens 0..n_ctx-1).
    gaps: separator indices (zero KV, always recomputed); first_len: length of the first segment (exact KV, never
    recomputed), default = up to the first gap. seg_starts: first token of each reused segment after the first
    (default: derived from the gaps). query_ids: prompt tokens after the context (prophet).
    Returns the recomputed context indices."""
    dev = ctx_ids.device
    n = len(ctx_ids)
    pos = torch.arange(n, device=dev)
    is_gap = torch.zeros(n, dtype=torch.bool)
    if gaps is not None and len(gaps):
        is_gap[torch.as_tensor(gaps).cpu().long()] = True
    first = first_segment_len(n, is_gap) if first_len is None else first_len
    forced = torch.where(is_gap)[0].to(dev)
    cand = torch.ones(n, dtype=torch.bool, device=dev)
    cand[:first] = False  # exact already
    cand[forced] = False
    n_cand = int(cand.sum())
    L = len(ops.layers)

    def budget(r):
        return int(n_cand * r)

    def finish(sel):
        return torch.sort(torch.cat([sel, forced]).unique()).values

    # ---- initial set and the layer where restriction starts
    if spec.name == "full":
        sel, start_full = torch.arange(n, device=dev), L  # everything at all layers
    elif spec.name in ("hkvd", "grad"):
        sel, start_full = None, None
    elif spec.name == "epic":
        starts = chunk_starts(is_gap, first) if seg_starts is None else list(seg_starts)
        ends = starts[1:] + [n]
        picks = []
        for s0, e0 in zip(starts, ends):
            seg = [p for p in range(s0, e0) if not is_gap[p]]
            kk = spec.k if spec.k else math.ceil(spec.r * len(seg))
            picks += seg[:kk]
        sel = finish(torch.tensor(picks, dtype=torch.long, device=dev))
    elif spec.name == "prophet":
        assert query_ids is not None and len(query_ids), "prophet needs the query tokens"
        qn = len(query_ids)
        qpos = torch.arange(n, n + qn, device=dev)
        state = ops.embed(query_ids)
        alpha = torch.zeros(n, dtype=torch.float32, device=dev)
        for i in range(L):
            q, k, v, res = ops.qkv(i, state, qpos)
            Kc, Vc = store.get(i)
            K = torch.cat([Kc, k.to(Kc.dtype)])
            V = torch.cat([Vc, v.to(Vc.dtype)])
            alpha += attn_probs_cols(q, K, ops.scale, n)
            out = attend(q, qpos, K, V, "exact", ops.scale)
            state = ops.post(i, res, out)
        alpha /= L
        score = alpha.masked_fill(~cand, float("-inf"))
        kk = budget(spec.r)
        top = torch.topk(score, kk).indices if kk > 0 else torch.empty(0, dtype=torch.long, device=dev)
        sel = finish(top)
        if stats is not None:
            stats["prophet_alpha_top"] = float(alpha[top].sum()) if kk else 0.0

    # ---- recompute pass over layers
    if spec.name in ("hkvd", "grad"):
        state = ops.embed(ctx_ids)
        cur = torch.arange(n, device=dev)
        sched = {spec.cl: spec.r} if spec.name == "hkvd" else spec.sched
        last_check = max(sched)
        for i in range(L):
            q, k, v, res = ops.qkv(i, state, pos[cur])
            if i in sched:
                Ko, Vo = store.get(i)
                new, old = (k, Ko[cur]) if spec.dev == "k" else (v, Vo[cur])
                d = ((new.float() - old.float()) ** 2).sum(dim=(1, 2))
                ok = cand[cur]
                d = d.masked_fill(~ok, float("-inf"))
                kk = min(budget(sched[i]), int(ok.sum()))
                top = torch.topk(d, kk).indices if kk > 0 else torch.empty(0, dtype=torch.long, device=dev)
                keep = torch.sort(torch.cat([top, torch.where(torch.isin(cur, forced))[0]]).unique()).values
                full_layer = len(cur) == n
                if full_layer:  # every token computed at this layer: fresh KV for all (as the original repo)
                    store.put(i, cur, k, v)
                q, k, v, res = q[keep], k[keep], v[keep], res[keep]  # (vLLM's fused norm mutated `state`)
                cur = cur[keep]
                if not len(cur):  # nothing to recompute (e.g. only the exact first segment): keep the rest old
                    break
                if not full_layer:
                    store.put(i, cur, k, v)
            else:
                store.put(i, cur, k, v)
            K, V = store.get(i)
            causal = len(cur) == n
            out = attend(q, pos[cur], K, V, spec.mask, ops.scale, causal_full=causal)
            state = ops.post(i, res, out)
        sel = cur
    elif spec.name in ("epic", "prophet", "full") and len(sel):
        state = ops.embed(ctx_ids[sel])
        for i in range(L):
            q, k, v, res = ops.qkv(i, state, pos[sel])
            store.put(i, sel, k, v)
            K, V = store.get(i)
            out = attend(q, pos[sel], K, V, spec.mask, ops.scale, causal_full=len(sel) == n)
            state = ops.post(i, res, out)
    if stats is not None:
        stats.update(n_ctx=n, n_sel=int(len(sel)), n_forced=int(len(forced)), n_cand=n_cand, first=first)
    return sel


@torch.no_grad()
def forward_query(ops, store, n_ctx, query_ids):
    """What vLLM does after blending, for tests: the query tokens over the stored context KV (exact causal).
    Returns the final state of the query rows."""
    dev = query_ids.device
    qpos = torch.arange(n_ctx, n_ctx + len(query_ids), device=dev)
    state = ops.embed(query_ids)
    for i in range(len(ops.layers)):
        q, k, v, res = ops.qkv(i, state, qpos)
        Kc, Vc = store.get(i)
        out = attend(q, qpos, torch.cat([Kc, k]), torch.cat([Vc, v]), "exact", ops.scale)
        state = ops.post(i, res, out)
    return state


# ---------------------------------------------------------------------------------------------- generation + APE
def ape_attend(q, q_pos, Kc, Vc, scaled, Kt, Vt, t_pos, scale, T, S):
    """APE [arXiv 2502.05431 §4.4 Eq. 5] for query/generated rows q [m, Hq, D] at q_pos: context keys with
    `scaled` (bool [n_ctx]) get logits / T and their total mass Z^S; the other context keys (shared prefix, separator
    gaps, recomputed tokens as in PSR, arXiv 2603.20218 §5) and the tail keys Kt (query + generated, positions t_pos,
    causal) attend normally. T = S = 1 is exact softmax attention."""
    g = q.shape[1] // Kc.shape[1]
    acc = torch.promote_types(q.dtype, torch.float32)  # fp32 on GPU (bf16 inputs), fp64 in the CPU tests
    qf = q.to(acc)

    def scores(K):
        return torch.einsum("mhd,khd->hmk", qf, K.repeat_interleave(g, dim=1).to(acc)) * scale

    sc = scores(Kc)                                   # [H, m, n_ctx]
    st_ = scores(Kt).masked_fill(~(t_pos[None, :] <= q_pos[:, None])[None], float("-inf"))
    sA = sc[..., scaled] / T
    sB = torch.cat([sc[..., ~scaled], st_], dim=-1)
    VA = Vc[scaled].repeat_interleave(g, dim=1).to(acc)
    VB = torch.cat([Vc[~scaled], Vt]).repeat_interleave(g, dim=1).to(acc)
    lA, lB = torch.logsumexp(sA, -1), torch.logsumexp(sB, -1)          # [H, m]
    oA = torch.einsum("hmk,khd->mhd", torch.softmax(sA, -1), VA)
    oB = torch.einsum("hmk,khd->mhd", torch.softmax(sB, -1), VB)
    wA, wB = S * lA, lB
    mx = torch.maximum(wA, wB)
    wA, wB = torch.exp(wA - mx).T[..., None], torch.exp(wB - mx).T[..., None]  # [m, H, 1]
    if not bool(scaled.any()):
        return oB.to(q.dtype)
    return ((wA * oA + wB * oB) / (wA + wB)).to(q.dtype)


@torch.no_grad()
def generate(ops, store, n_ctx, query_ids, spec, recomputed, max_new, stop_ids, first_len, gaps=None):
    """Greedy answer from the stored context KV: query prefill + decode, with APE (spec.T, spec.S) on the reused
    context keys that were not recomputed (first segment, gaps and `recomputed` attend normally). Returns token ids."""
    dev = query_ids.device
    L = len(ops.layers)
    scaled = torch.ones(n_ctx, dtype=torch.bool, device=dev)
    scaled[:first_len] = False
    if gaps is not None and len(gaps):
        scaled[torch.as_tensor(gaps, device=dev).long()] = False
    if recomputed is not None and len(recomputed):
        scaled[recomputed] = False
    ctx_kv = [store.get(i) for i in range(L)]
    tail = [None] * L
    rows, pos, out = query_ids, torch.arange(n_ctx, n_ctx + len(query_ids), device=dev), []
    for _ in range(max_new):
        state = ops.embed(rows)
        for i in range(L):
            q, k, v, res = ops.qkv(i, state, pos)
            Kc, Vc = ctx_kv[i]
            k, v = k.to(Kc.dtype), v.to(Vc.dtype)
            tail[i] = (k, v, pos) if tail[i] is None else (torch.cat([tail[i][0], k]), torch.cat([tail[i][1], v]),
                                                           torch.cat([tail[i][2], pos]))
            o = ape_attend(q, pos, Kc, Vc, scaled, tail[i][0], tail[i][1], tail[i][2], ops.scale, spec.T, spec.S)
            state = ops.post(i, res, o)
        nxt = int(ops.logits(ops.index(state, torch.tensor([len(rows) - 1], device=dev)))[-1].argmax())
        if nxt in stop_ids:
            break
        out.append(nxt)
        rows, pos = torch.tensor([nxt], device=dev), pos[-1:] + 1
    return out
