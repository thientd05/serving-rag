"""CPU tests of blend/engine.py against ref/cacheblend.py on tiny random Qwen3 (QK-norm) and Qwen2 models, fp64
(the reference softmax runs in fp32 like the codes, ref/cacheblend.py attend, hence atol 1e-5):
  .venv/bin/python -m pytest -q blend/test_engine.py"""
import pytest
import torch

from blend import engine as E
from ref.cacheblend import RefQwen3Moe, blend, build_old_kv


@pytest.fixture(autouse=True, scope="module")
def _float64_default():
    """float64 for this module only (a module-level set_default_dtype leaked into the other test files)."""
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


def setup(arch):
    ref = tiny(arch)
    torch.manual_seed(1)
    chunks = [torch.randint(0, 128, (n,)).tolist() for n in (7, 12, 15, 11)]
    query = torch.randint(0, 128, (6,))
    ctx = torch.tensor(sum(chunks, []))
    ids = torch.cat([ctx, query])
    old = build_old_kv(ref, chunks)
    return ref, chunks, ctx, query, ids, old


def logits_after(ref, ops, old, ctx, query, spec, **kw):
    store = E.DenseKV(old)
    sel = E.run(ops, store, ctx, E.parse_spec(spec), query_ids=query, first_len=7, seg_starts=[7, 19, 34], **kw)
    st = E.forward_query(ops, store, len(ctx), query)
    return ops.logits(st)[-1], sel, store


ARCH = ["qwen2", "qwen3"]


@pytest.mark.parametrize("arch", ARCH)
@pytest.mark.parametrize("spec", ["full", "hkvd:r=1.0", "prophet:r=1.0", "grad:1=1.0,2=1.0", "epic:r=1.0"])
def test_full_recompute_matches_prefill(arch, spec):
    ref, chunks, ctx, query, ids, old = setup(arch)
    want, _ = ref.prefill(ids)
    got, _, _ = logits_after(ref, E.RefOps(ref), old, ctx, query, spec)
    assert torch.allclose(got, want[-1], atol=1e-5)


@pytest.mark.parametrize("arch", ARCH)
@pytest.mark.parametrize("cl", [1, 2])  # at layer 0 old = fresh up to rounding: ranking is noise
def test_hkvd_matches_reference(arch, cl):
    ref, chunks, ctx, query, ids, old = setup(arch)
    forced = list(range(len(ctx), len(ids)))
    pad = [(torch.cat([k, k.new_zeros((len(query),) + k.shape[1:])]), torch.cat([v, v.new_zeros((len(query),) + v.shape[1:])]))
           for k, v in old]
    got, sel, _ = logits_after(ref, E.RefOps(ref), old, ctx, query, f"hkvd:r=0.3,cl={cl},dev=v")
    # selection: top by the reference's check-layer V deviation among candidates (first chunk excluded)
    dev = blend(ref, ids, pad, r=1.0, check_layers=(cl,), deviation="v", mask="exact", forced=forced).deviation
    d = dev[:len(ctx)].clone()
    d[:7] = float("-inf")
    want_sel = torch.sort(torch.topk(d, int((len(ctx) - 7) * 0.3)).indices).values
    assert torch.equal(sel, want_sel)
    res = blend(ref, ids, pad, r=0.3, check_layers=(cl,), deviation="v", mask="exact", forced=forced,
                select=want_sel)
    assert torch.allclose(got, res.logits_last, atol=1e-5)


@pytest.mark.parametrize("arch", ARCH)
@pytest.mark.parametrize("spec", ["epic:k=3", "prophet:r=0.25"])
def test_fixed_selection_matches_reference(arch, spec):
    """Methods that fix the set before layer 0 = reference blend with that set chosen at check layer 0."""
    ref, chunks, ctx, query, ids, old = setup(arch)
    forced = list(range(len(ctx), len(ids)))
    pad = [(torch.cat([k, k.new_zeros((len(query),) + k.shape[1:])]), torch.cat([v, v.new_zeros((len(query),) + v.shape[1:])]))
           for k, v in old]
    got, sel, _ = logits_after(ref, E.RefOps(ref), old, ctx, query, spec)
    if spec.startswith("epic"):
        assert sel.tolist() == [7, 8, 9, 19, 20, 21, 34, 35, 36]  # first 3 of every chunk but the first
    res = blend(ref, ids, pad, r=0.0, check_layers=(0,), mask="exact", forced=forced, select=sel)
    assert torch.allclose(got, res.logits_last, atol=1e-5)


@pytest.mark.parametrize("arch", ARCH)
def test_prophet_scores(arch):
    """Stage I score = query attention on the reused KV, mean over query rows, heads and layers."""
    ref, chunks, ctx, query, ids, old = setup(arch)
    ops = E.RefOps(ref)
    n = len(ctx)
    qpos = torch.arange(n, n + len(query))
    state, alpha = ops.embed(query), torch.zeros(n)
    for i in range(len(ops.layers)):
        q, k, v, res = ops.qkv(i, state, qpos)
        K, V = torch.cat([old[i][0], k]), torch.cat([old[i][1], v])
        g = ops.nh // ops.nkv
        s = torch.einsum("nhd,khd->hnk", q, K.repeat_interleave(g, 1)) * ops.scale
        s = s.masked_fill(torch.arange(len(K))[None, None, :] > qpos[None, :, None], float("-inf"))
        alpha += torch.softmax(s, -1)[..., :n].mean((0, 1))
        state = ops.post(i, res, E.attend(q, qpos, K, V, "exact", ops.scale))
    alpha[:7] = float("-inf")
    want = torch.sort(torch.topk(alpha, int((n - 7) * 0.25)).indices).values
    sel = E.run(ops, E.DenseKV(old), ctx, E.parse_spec("prophet:r=0.25"), query_ids=query, first_len=7)
    assert torch.equal(sel, want)


@pytest.mark.parametrize("arch", ARCH)
def test_gaps_forced_and_bottom_right_differs(arch):
    ref, chunks, ctx, query, ids, old = setup(arch)
    gaps = [7, 8, 20]  # pretend separators: zero KV, must be recomputed
    old_g = [(k.clone(), v.clone()) for k, v in old]
    for k, v in old_g:
        k[gaps], v[gaps] = 0, 0
    ops = E.RefOps(ref)
    for spec in ("hkvd:r=0.0", "prophet:r=0.0", "epic:k=1"):
        sel = E.run(ops, E.DenseKV(old_g), ctx, E.parse_spec(spec), gaps=gaps, query_ids=query)
        assert set(gaps) <= set(sel.tolist()) and min(sel.tolist()) >= 7
    a, _, _ = logits_after(ref, ops, old, ctx, query, "hkvd:r=0.3")
    b, _, _ = logits_after(ref, ops, old, ctx, query, "hkvd:r=0.3,mask=br")
    assert not torch.allclose(a, b)


def test_paged_store_roundtrip():
    torch.manual_seed(0)
    nb, bs, nh, hs, n = 5, 4, 2, 3, 13
    kvc = [torch.randn(nb, bs, nh, 2 * hs) for _ in range(2)]
    slots = torch.randperm(nb * bs)[:n]
    st = E.PagedKV(kvc, slots)
    K, V = st.get(1)
    blk, off = slots // bs, slots % bs
    assert torch.equal(K, kvc[1][blk, off, :, :hs]) and torch.equal(V, kvc[1][blk, off, :, hs:])
    idx = torch.tensor([2, 5])
    st.put(0, idx, torch.ones(2, nh, hs), 2 * torch.ones(2, nh, hs))
    K0, V0 = st.get(0)
    assert torch.all(K0[idx] == 1) and torch.all(V0[idx] == 2)


def test_spec_parsing():
    assert E.parse_spec("hkvd:r=0.16,cl=1,dev=k").tag == "hkvd0.16cl1k"
    assert E.parse_spec("prophet:r=0.2,mask=br").tag == "prophet0.2-br"
    assert E.parse_spec("grad:1=0.3,8=0.2").tag == "grad1-0.3_8-0.2"
    with pytest.raises(AssertionError):
        E.parse_spec("grad:1=0.1,8=0.2")


def test_ape_attend_formula():
    """T = S = 1 is plain attention; otherwise matches APE Eq. 5 written out directly."""
    torch.manual_seed(0)
    Hq, Hkv, D, n, t, m = 4, 2, 8, 10, 3, 2
    q = torch.randn(m, Hq, D)
    Kc, Vc, Kt, Vt = torch.randn(n, Hkv, D), torch.randn(n, Hkv, D), torch.randn(t, Hkv, D), torch.randn(t, Hkv, D)
    t_pos = torch.arange(n, n + t)
    q_pos = torch.tensor([n + 1, n + 2])
    scaled = torch.zeros(n, dtype=torch.bool)
    scaled[3:8] = True
    plain = E.attend(q, q_pos, torch.cat([Kc, Kt]), torch.cat([Vc, Vt]), "exact", D ** -0.5)
    assert torch.allclose(E.ape_attend(q, q_pos, Kc, Vc, scaled, Kt, Vt, t_pos, D ** -0.5, 1.0, 1.0), plain, atol=1e-10)
    T, S = 0.7, 0.8
    got = E.ape_attend(q, q_pos, Kc, Vc, scaled, Kt, Vt, t_pos, D ** -0.5, T, S)
    g = Hq // Hkv
    for j in range(m):
        for h in range(Hq):
            kv = h // g
            a_ctx = torch.exp(q[j, h] @ Kc[scaled, kv].T * D ** -0.5 / T)
            ok_t = t_pos <= q_pos[j]
            a_n = torch.exp(torch.cat([q[j, h] @ Kc[~scaled, kv].T, q[j, h] @ Kt[ok_t, kv].T]) * D ** -0.5)
            Z = a_ctx.sum()
            num = (a_ctx * Z ** (S - 1)) @ Vc[scaled, kv] + a_n @ torch.cat([Vc[~scaled, kv], Vt[ok_t, kv]])
            assert torch.allclose(got[j, h], num / (Z ** S + a_n.sum()), atol=1e-10)


@pytest.mark.parametrize("arch", ARCH)
def test_engine_generation_matches_greedy(arch):
    """full recompute + engine generation with T = S = 1 = greedy decoding with full prefill."""
    ref, chunks, ctx, query, ids, old = setup(arch)
    ops = E.RefOps(ref)
    store = E.DenseKV(old)
    spec = E.parse_spec("full:gen=1")
    sel = E.run(ops, store, ctx, spec, query_ids=query, first_len=7, seg_starts=[7, 19, 34])
    got = E.generate(ops, store, len(ctx), query, spec, sel, 5, set(), 7)
    seq, want = ids.tolist(), []
    for _ in range(5):
        lg, _ = ref.prefill(seq)
        nxt = int(lg[-1].argmax())
        want.append(nxt)
        seq.append(nxt)
    assert got == want
    ape = E.generate(ops, E.DenseKV(old), len(ctx), query, E.parse_spec("hkvd:r=0.2,T=0.5,S=0.5"), None, 5, set(), 7)
    assert len(ape) == 5 and E.parse_spec("hkvd:T=0.5,S=0.5").tag == "hkvd0.16cl1k-T0.5S0.5"


def test_row_chunking_is_exact(monkeypatch):
    torch.manual_seed(0)
    q, K, V = torch.randn(7, 4, 8), torch.randn(12, 2, 8), torch.randn(12, 2, 8)
    pos = torch.arange(5, 12)
    full = {m: E.attend(q, pos, K, V, m, 0.3) for m in ("exact", "br")}
    cols = E.attn_probs_cols(q, K, 0.3, 5)
    monkeypatch.setattr(E, "ROWS", 2)
    for m in ("exact", "br"):
        assert torch.allclose(E.attend(q, pos, K, V, m, 0.3), full[m], atol=1e-12)
    assert torch.allclose(E.attn_probs_cols(q, K, 0.3, 5), cols, atol=1e-12)


@pytest.mark.parametrize("arch", ARCH)
def test_hkvd_with_nothing_to_recompute(arch):
    """Context = only the exact first segment: nothing is recomputed after the check layer; layers <= cl rewrite the
    same (exact) KV up to rounding."""
    ref, chunks, ctx, query, ids, old = setup(arch)
    store = E.DenseKV(old)
    sel = E.run(E.RefOps(ref), store, ctx[:7], E.parse_spec("hkvd:r=0.16"), query_ids=query, first_len=7)
    assert len(sel) == 0 and all(torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[1], b[1], atol=1e-5)
                                  for a, b in zip(store.kv, old))
