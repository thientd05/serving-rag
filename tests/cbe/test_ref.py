"""cbe.blend_rows against src/ref/cacheblend.py (our plain-PyTorch CacheBlend reference, CacheBlend §4), on a tiny Qwen
model in float64 on CPU: same KV as the reference's HKVD blend, and a batch equals its requests blended one by one.

Reference settings = cbe's semantics: deviation on K at check layer 1 against the loaded KV, bottom-right mask, missed
segments forced (recomputed at every layer), zero KV at separators and missed tokens, one query token forced last.
"""
import pytest
import torch
import torch.nn.functional as F

from cbe.blend import Plan, blend_rows, cumsum0
from ref.cacheblend import RefQwen3Moe, blend as ref_blend, build_old_kv


@pytest.fixture(autouse=True, scope="module")
def _float64_default():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tiny(arch):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
              intermediate_size=96, rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
              attn_implementation="eager")
    m = Qwen2ForCausalLM(Qwen2Config(**kw)) if arch == "qwen2" else Qwen3ForCausalLM(Qwen3Config(head_dim=8, **kw))
    return RefQwen3Moe(m.eval())


class RefOps:
    """blend_rows ops over the reference model. State = (residual stream,)."""

    def __init__(self, ref):
        self.ref, self.layers = ref, ref.layers
        self.scale = ref.hd ** -0.5

    def embed(self, ids):
        return (self.ref.m.embed_tokens(ids),)

    def qkv(self, i, state, pos):
        L = self.layers[i]
        q, k, v = self.ref.qkv(L, L.input_layernorm(state[0]), pos)
        return q, k, v, state[0]

    def post(self, i, res, attn):
        L = self.layers[i]
        h = res + L.self_attn.o_proj(attn.reshape(attn.shape[0], -1))
        return (h + self.ref.mlp(L, L.post_attention_layernorm(h)),)


def attn_ref(scale):
    """Causal varlen attention in the input dtype, bottom-right aligned: query row j of n_q sees keys <= j + n_k - n_q."""
    def attn(q, k, v, cu_q, cu_k, mq, mk, l):
        outs = []
        cq, ck = cu_q.tolist(), cu_k.tolist()
        for i in range(len(cq) - 1):
            qq, kk, vv = q[cq[i]:cq[i + 1]], k[ck[i]:ck[i + 1]], v[ck[i]:ck[i + 1]]
            nq, nk = qq.shape[0], kk.shape[0]
            m = torch.arange(nk)[None, :] <= (torch.arange(nq)[:, None] + nk - nq)
            o = F.scaled_dot_product_attention(qq.transpose(0, 1)[None], kk.transpose(0, 1)[None],
                                               vv.transpose(0, 1)[None], attn_mask=m[None, None], scale=scale,
                                               enable_gqa=True)
            outs.append(o[0].transpose(0, 1))
        return torch.cat(outs)
    return attn


class DenseSource:
    """Per request, per layer old (K, V) [n, Hkv, D] already at their positions; gaps zeroed as the loader does;
    done(l) keeps the final rows of layer l."""

    def __init__(self, plans, old):
        self.plans, self.old, self.out, self.cur = plans, old, {}, None

    def layer(self, l):
        ks, vs = [], []
        for p, kv in zip(self.plans, self.old):
            k, v = kv[l][0].clone(), kv[l][1].clone()
            if p.gaps:
                k[p.gaps], v[p.gaps] = 0, 0
            ks.append(k)
            vs.append(v)
        self.cur = (torch.cat(ks), torch.cat(vs))
        return self.cur

    def done(self, l):
        self.out[l] = (self.cur[0].clone(), self.cur[1].clone())


def ctx_layout(seed, lens=(7, 12, 15, 11), sep_len=2):
    """Context = seg0 + sep + seg1 + sep + ...; returns ids, segment (start, end), separator positions."""
    g = torch.Generator().manual_seed(seed)
    ids, segs, seps = [], [], []
    for i, n in enumerate(lens):
        if i:
            seps.extend(range(len(ids), len(ids) + sep_len))
            ids += [127] * sep_len
        segs.append((len(ids), len(ids) + n))
        ids += torch.randint(0, 120, (n,), generator=g).tolist()
    return ids, segs, seps


def make_plan(ids, segs, seps, miss, rid="r"):
    p = Plan(rid, ids, list(range(len(ids))))
    p.forced = [i for j in miss for i in range(*segs[j])]
    p.gaps = sorted(set(seps) | set(p.forced))
    return p


def old_kv(ref, ids, segs, seps):
    """Every segment (and separator) computed on its own and RoPE-shifted to its position."""
    cuts = sorted(list(segs) + [(p, p + 1) for p in seps])
    return build_old_kv(ref, [ids[a:b] for a, b in cuts])


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
@pytest.mark.parametrize("miss", [(), (2,), (1, 3)])
def test_blend_rows_matches_reference(arch, miss):
    ref = tiny(arch)
    ids, segs, seps = ctx_layout(1)
    n = len(ids)
    old = old_kv(ref, ids, segs, seps)
    p = make_plan(ids, segs, seps, miss)
    ops = RefOps(ref)
    src = DenseSource([p], [old])
    r, cl = 0.3, 1
    st = blend_rows(ops, src, [p], r, cl, attn_ref(ops.scale), len(ref.layers), device=torch.device("cpu"))
    assert st[0]["recomputed"] == len(p.forced) + int((n - len(p.forced)) * r)
    pad = []   # the reference sees one query token appended and forced
    for k, v in old:
        k2, v2 = torch.cat([k, k[:1] * 0]), torch.cat([v, v[:1] * 0])
        k2[p.gaps], v2[p.gaps] = 0, 0
        pad.append((k2, v2))
    want = ref_blend(ref, ids + [5], pad, r, check_layers=(cl,), deviation="k", check_kv="old",
                     mask="bottom_right", forced=p.forced + [n])
    for l in range(len(ref.layers)):
        K, V = src.out[l]
        if l >= cl:
            assert torch.allclose(K, want.kv[l][0][:n], atol=1e-5), l
            assert torch.allclose(V, want.kv[l][1][:n], atol=1e-5), l
        else:   # layer 0: loaded KV for hits, zeros at separators, fresh KV for missed tokens
            hit = [i for i in range(n) if i not in p.gaps]
            assert torch.allclose(K[hit], old[l][0][hit]) and torch.allclose(V[hit], old[l][1][hit])
            assert not K[seps].any() and not V[seps].any()
            if p.forced:
                assert torch.allclose(K[p.forced], want.kv[l][0][p.forced], atol=1e-5)
                assert torch.allclose(V[p.forced], want.kv[l][1][p.forced], atol=1e-5)


@pytest.mark.parametrize("cap", [8192, 40, 1])
def test_batch_equals_one_by_one(cap):
    """Three requests blended together (rows in groups of <= cap) give each request's KV unchanged."""
    ref = tiny("qwen3")
    ops = RefOps(ref)
    attn = attn_ref(ops.scale)
    cases = [(1, (), (7, 12, 15, 11)), (2, (1,), (5, 9, 20)), (3, (0, 2), (8, 6, 10, 13, 4))]
    plans, olds = [], []
    for seed, miss, lens in cases:
        ids, segs, seps = ctx_layout(seed, lens)
        plans.append(make_plan(ids, segs, seps, miss, f"r{seed}"))
        olds.append(old_kv(ref, ids, segs, seps))
    L = len(ref.layers)
    src = DenseSource(plans, olds)
    blend_rows(ops, src, plans, 0.25, 1, attn, L, rows_cap=cap, device=torch.device("cpu"))
    off = cumsum0([p.n for p in plans])
    for b, (p, o) in enumerate(zip(plans, olds)):
        s1 = DenseSource([p], [o])
        blend_rows(ops, s1, [p], 0.25, 1, attn, L, device=torch.device("cpu"))
        for l in range(L):
            assert torch.allclose(src.out[l][0][off[b]:off[b + 1]], s1.out[l][0], atol=1e-10), (b, l)
            assert torch.allclose(src.out[l][1][off[b]:off[b + 1]], s1.out[l][1], atol=1e-10), (b, l)
