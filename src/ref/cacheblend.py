"""Reference CacheBlend on Qwen3-MoE, plain PyTorch, one request at a time.

Runs the layers of a HF `Qwen3MoeForCausalLM` by hand so that every blend step is explicit. Tests compare
it to the HF forward and to full prefill (tests/ref/test_cacheblend.py). It is the correctness oracle for the
vLLM/LMCache integration (P2.1); it is not meant to be fast.

Knobs exist to reproduce the two existing implementations (sources in PLAN.md):
  deviation  "v"       : squared V difference, original repo   [CB vllm_blend/vllm/attention/backends/xformers.py:209-211]
             "k"       : squared post-RoPE K difference, LMCache [LMC lmcache/v1/compute/blend/blender.py:89-101]
  check_kv   "fresh"   : check-layer attention uses freshly computed K/V of all tokens (CB: the partial
                         update is commented out, xformers.py:232-235)
             "old"     : old K/V with the selected rows replaced, also at the check layer (LMC blender.py:116-119)
  mask       "exact"   : selected token at position p sees keys at positions <= p
             "bottom_right": query i of n sees keys j <= i + (N - n), what both codes use
                         [CB xformers.py:220 LowerTriangularFromBottomRightMask; LMC flash_attn varlen causal=True]
  forced     indices always recomputed and excluded from top-k (CB appends suffix_len last tokens;
             blend_musique.py:62 computes suffix_len = len([q_ids+s_end]) = 1, so only the last token)
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RefQwen3Moe:
    """Works for any HF decoder with the Llama layout (Qwen3 dense/MoE, Qwen2/2.5, Llama, Mistral): q_norm/k_norm
    (Qwen3's per-head QK-norm, transformers models/qwen3/modeling_qwen3.py:229-230) are applied only if present."""
    def __init__(self, hf_model):
        self.m = hf_model.model
        self.lm_head = hf_model.lm_head
        cfg = hf_model.config
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads  # Qwen2 has no head_dim
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, hd
        self.layers = self.m.layers
        self.on_attn = None  # diagnostics: called as on_attn(j, p) with fp32 probs [g, n, N] of KV head j

    # ---- primitives -------------------------------------------------------------------------------
    def cos_sin(self, pos, like):
        cos, sin = self.m.rotary_emb(like, pos[None])  # [1, T, D]
        return cos[0, :, None, :], sin[0, :, None, :]  # [T, 1, D]

    def rope(self, x, pos):
        """x [T, H, D] at positions pos [T] (neox style, as HF/vLLM Qwen3)."""
        cos, sin = self.cos_sin(pos, x)
        return x * cos + rotate_half(x) * sin

    def rope_shift(self, k, delta):
        """Move post-RoPE keys by `delta` positions: R(p + d) = R(d) R(p). How LMCache fixes positions of
        reused chunks; the original repo instead caches pre-RoPE K and rotates at blend time (llama.py:177-183)."""
        d = torch.full((k.shape[0],), delta, dtype=torch.long, device=k.device)
        return self.rope(k, d)

    def qkv(self, layer, h, pos):
        a = layer.self_attn
        T = h.shape[0]
        q = a.q_proj(h).view(T, self.nh, self.hd)
        k = a.k_proj(h).view(T, self.nkv, self.hd)
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        v = a.v_proj(h).view(T, self.nkv, self.hd)
        return self.rope(q, pos), self.rope(k, pos), v

    def attend(self, q, k, v, q_pos, mask):
        """q [n, Hq, D] for query positions q_pos; k, v [N, Hkv, D] for positions 0..N-1."""
        n, N = q.shape[0], k.shape[0]
        if mask == "exact":
            allowed = torch.arange(N)[None, :] <= q_pos.cpu()[:, None]
        elif mask == "bottom_right":
            allowed = torch.arange(N)[None, :] <= torch.arange(n)[:, None] + (N - n)
        else:
            raise ValueError(mask)
        allowed = allowed.to(q.device)
        g = self.nh // self.nkv
        out = torch.empty_like(q)
        for j in range(self.nkv):  # one KV head (and its g query heads) at a time: bounded memory for long prompts
            qs = q[:, j * g:(j + 1) * g]
            s = torch.einsum("qhd,kd->hqk", qs, k[:, j]) * self.hd ** -0.5
            s = s.masked_fill(~allowed[None], float("-inf"))
            p = F.softmax(s.float(), dim=-1)
            if self.on_attn is not None:
                self.on_attn(j, p)
            p = p.to(q.dtype)
            out[:, j * g:(j + 1) * g] = torch.einsum("hqk,kd->qhd", p, v[:, j])
        return out.reshape(n, self.nh * self.hd)

    def mlp(self, layer, h):
        return layer.mlp(h[None])[0]

    def logits(self, h_last):
        return self.lm_head(self.m.norm(h_last))

    # ---- full prefill -----------------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids, start=0, trace=None, trace_pos=None, logits_pos=None):
        """Standard causal prefill of `ids` at positions start..start+T-1 (start > 0 only for tests).
        Returns logits [T, V] and per-layer (K post-RoPE, V). If `trace` is a list, appends per layer the residual
        stream after the layer at `trace_pos` (diagnostics). `logits_pos` limits the LM head to those positions
        (a 150K vocabulary over a few thousand tokens does not fit a 4 GB laptop GPU)."""
        dev = self.m.embed_tokens.weight.device
        ids = torch.as_tensor(ids, device=dev)
        pos = torch.arange(start, start + len(ids), device=dev)
        h = self.m.embed_tokens(ids)
        kv = []
        for layer in self.layers:
            x = layer.input_layernorm(h)
            q, k, v = self.qkv(layer, x, pos)
            kv.append((k, v))
            # keys of this call only: when start > 0 the earlier positions are absent (used by chunk precompute)
            o = self.attend(q, k, v, pos - start, "exact")
            h = h + layer.self_attn.o_proj(o)
            h = h + self.mlp(layer, layer.post_attention_layernorm(h))
            if trace is not None:
                trace.append(h[trace_pos].float().cpu())
        if logits_pos is not None:
            h = h[logits_pos]
        return self.lm_head(self.m.norm(h)), kv


@dataclass
class BlendResult:
    logits_last: torch.Tensor  # [V], logits of the last prompt token (drives the first output token)
    kv: list                   # per layer (K post-RoPE, V) over all N tokens, i.e. what decode would read
    selected: torch.Tensor     # recomputed token indices (sorted, forced ones included)
    deviation: torch.Tensor    # [N] deviation at the check layer (forced tokens set to -inf)
    logits_forced: torch.Tensor = None  # [len(forced), V], logits at the forced positions (diagnostics)


@torch.no_grad()
def chunk_kv(ref, chunk_ids, prefix_ids=()):
    """KV of one chunk computed on its own, as if it started the prompt after `prefix_ids`
    (CB computes each chunk behind BOS and keeps only the chunk rows, blend_musique.py:70-81).
    Returns per-layer (K post-RoPE at local positions len(prefix)..., V) for the chunk rows only."""
    ids = list(prefix_ids) + list(chunk_ids)
    _, kv = ref.prefill(ids)
    p = len(prefix_ids)
    return [(k[p:], v[p:]) for k, v in kv], p


@torch.no_grad()
def build_old_kv(ref, chunks, prefix_ids=()):
    """Concatenate independently computed chunk KVs and fix their positions with a RoPE shift."""
    ks, vs, start = [[] for _ in ref.layers], [[] for _ in ref.layers], 0
    for c in chunks:
        kv, local = chunk_kv(ref, c, prefix_ids)
        for i, (k, v) in enumerate(kv):
            ks[i].append(ref.rope_shift(k, start - local))
            vs[i].append(v)
        start += len(c)
    return [(torch.cat(k), torch.cat(v)) for k, v in zip(ks, vs)]


@torch.no_grad()
def blend(ref, ids, old_kv, r, check_layers=(1,), deviation="v", check_kv="fresh", mask="bottom_right",
          forced=None, select=None, trace=None, keep_kv=True):
    """Selective recompute (HKVD) over a prompt whose old KV comes from independently computed chunks.

    Layers before the first check layer recompute every token. At the check layer, the r fraction of
    non-forced tokens with the largest KV deviation (plus `forced`) is kept; later layers compute Q/K/V
    and the MLP for those tokens only and read the old KV for the rest. One check layer, like both codes
    (the paper's gradual filtering over several layers, §4.3, is not in either code).

    Diagnostics only: `select` (indices) replaces the top-k choice at the check layer (e.g. an oracle set);
    `trace` (list) receives per layer the residual stream after the layer at the forced positions."""
    assert len(check_layers) == 1, "only single-layer selection is implemented (as in CB and LMCache)"
    cl = check_layers[0]
    dev_ = ref.m.embed_tokens.weight.device
    ids = torch.as_tensor(ids, device=dev_)
    N = len(ids)
    forced = torch.as_tensor(sorted(forced if forced is not None else [N - 1]), dtype=torch.long, device=dev_)
    pos = torch.arange(N, device=dev_)
    sel = pos  # tokens still being computed
    h = ref.m.embed_tokens(ids)
    kv_out, dev = [], None
    for i, layer in enumerate(ref.layers):
        x = layer.input_layernorm(h)
        q, k, v = ref.qkv(layer, x, pos[sel])
        if i < cl:
            K, V = k, v
            q_sel = q
        elif i == cl:
            d_src = (v, old_kv[i][1]) if deviation == "v" else (k, old_kv[i][0])
            acc = torch.promote_types(d_src[0].dtype, torch.float32)  # codes use fp32; keep fp64 in tests
            dev = ((d_src[0].to(acc) - d_src[1].to(acc)) ** 2).sum(dim=(1, 2))
            dev[forced] = float("-inf")
            n_cand = N - len(forced)
            topk = int(n_cand * r)  # truncation as in CB xformers.py:209 and LMC blender.py:98
            if select is not None:
                top = torch.as_tensor(select, dtype=torch.long, device=dev_)
            else:
                top = torch.topk(dev, k=topk).indices if topk > 0 else torch.empty(0, dtype=torch.long, device=dev_)
            new_sel = torch.sort(torch.cat([top, forced]).unique()).values
            if check_kv == "fresh":
                K, V = k, v
            else:
                K, V = old_kv[i][0].clone(), old_kv[i][1].clone()
                K[new_sel], V[new_sel] = k[new_sel], v[new_sel]
            q_sel = q[new_sel]
            h = h[new_sel]
            sel = new_sel
        else:
            K, V = old_kv[i][0].clone(), old_kv[i][1].clone()
            K[sel], V[sel] = k, v
            q_sel = q
        if keep_kv:
            kv_out.append((K, V))
        o = ref.attend(q_sel, K, V, pos[sel], mask if i >= cl else "exact")
        h = h + layer.self_attn.o_proj(o)
        h = h + ref.mlp(layer, layer.post_attention_layernorm(h))
        if trace is not None:
            trace.append(h[torch.searchsorted(sel, forced)].float().cpu())
    assert sel[-1] == N - 1, "the last prompt token must be recomputed to produce the first output token"
    hf = h[torch.searchsorted(sel, forced)]
    return BlendResult(ref.logits(h[-1]), kv_out, sel, dev, ref.logits(hf))
