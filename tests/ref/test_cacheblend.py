"""P0.3 tests of the reference CacheBlend on a randomly initialised, shrunk Qwen3-MoE (CPU, float64).

  .venv/bin/python -m pytest -q tests/ref/test_cacheblend.py
"""
import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from ref.cacheblend import RefQwen3Moe, blend, build_old_kv


@pytest.fixture(autouse=True, scope="module")
def _float64_default():
    """float64 for this module only (a module-level set_default_dtype leaked into the other test files)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tiny_model(seed=0):
    # Same structure as Qwen/Qwen3-30B-A3B-Instruct-2507 (GQA 8:1, q/k norm, top-k MoE with norm_topk_prob,
    # every layer sparse), sizes shrunk. initializer_range is raised from 0.02 so attention is not uniform
    # and KV deviations are not vanishingly small on random weights.
    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=8,
                         num_key_value_heads=1, head_dim=16, num_experts=8, num_experts_per_tok=2,
                         moe_intermediate_size=32, norm_topk_prob=True, decoder_sparse_step=1,
                         mlp_only_layers=[], rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
                         experts_implementation="eager", attn_implementation="eager")
    m = Qwen3MoeForCausalLM(cfg).eval()
    return m, RefQwen3Moe(m)


@pytest.fixture(scope="module")
def model():
    return tiny_model()


def prompt(seed=1, n_chunks=4, chunk_len=12, prefix_len=5, suffix_len=6, vocab=128):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda n: torch.randint(0, vocab, (n,), generator=g).tolist()
    chunks = [rnd(prefix_len)] + [rnd(chunk_len) for _ in range(n_chunks)] + [rnd(suffix_len)]
    return chunks, sum(chunks, [])


def test_reference_matches_hf(model):
    hf, ref = model
    _, ids = prompt()
    with torch.no_grad():
        want = hf(torch.tensor([ids])).logits[0]
    got, _ = ref.prefill(ids)
    torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)


def test_rope_shift(model):
    _, ref = model
    _, ids = prompt()
    _, kv_at_0 = ref.prefill(ids[:10])
    _, kv_at_37 = ref.prefill(ids[:10], start=37)  # same tokens, only positions differ
    for (k0, v0), (k37, v37) in zip(kv_at_0, kv_at_37):
        # HF's rotary embedding builds cos/sin in fp32 even for fp64 models, hence fp32-level tolerance
        torch.testing.assert_close(ref.rope_shift(k0, 37), k37, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(v0, v37, rtol=1e-5, atol=1e-5)  # relative-position invariance, same tolerance


@pytest.mark.parametrize("deviation", ["v", "k"])
@pytest.mark.parametrize("check_kv", ["fresh", "old"])
@pytest.mark.parametrize("mask", ["exact", "bottom_right"])
def test_full_recompute_equals_prefill(model, deviation, check_kv, mask):
    _, ref = model
    chunks, ids = prompt()
    old = build_old_kv(ref, chunks)
    res = blend(ref, ids, old, r=1.0, deviation=deviation, check_kv=check_kv, mask=mask)
    want_logits, want_kv = ref.prefill(ids)
    assert len(res.selected) == len(ids)
    torch.testing.assert_close(res.logits_last, want_logits[-1])
    for (k, v), (wk, wv) in zip(res.kv, want_kv):
        torch.testing.assert_close(k, wk)
        torch.testing.assert_close(v, wv)


def test_first_chunk_has_zero_deviation(model):
    # The first chunk is a true prefix: its independently computed KV equals the full-prompt KV.
    _, ref = model
    chunks, ids = prompt()
    old = build_old_kv(ref, chunks)
    res = blend(ref, ids, old, r=0.25, deviation="k")
    n0 = len(chunks[0])
    assert torch.all(res.deviation[:n0] < 1e-9)  # fp rounding only (fp32 RoPE tables, different shapes)
    assert torch.all(res.deviation[n0:-1] > 1e-3)  # every later token attended across a chunk boundary


@pytest.mark.parametrize("r", [0.05, 0.16, 0.5])
def test_hkvd_selects_topk_of_deviation(model, r):
    _, ref = model
    chunks, ids = prompt()
    old = build_old_kv(ref, chunks)
    res = blend(ref, ids, old, r=r, deviation="v")
    N = len(ids)
    k = int((N - 1) * r)
    want = set(torch.topk(res.deviation[:-1], k).indices.tolist()) | {N - 1}
    assert set(res.selected.tolist()) == want
    # deviation recomputed independently from the full-prefill V at the check layer
    _, full_kv = ref.prefill(ids)
    dev = ((full_kv[1][1] - old[1][1]) ** 2).sum(dim=(1, 2))
    torch.testing.assert_close(res.deviation[:-1], dev[:-1])


def test_unselected_tokens_keep_old_kv(model):
    _, ref = model
    chunks, ids = prompt()
    old = build_old_kv(ref, chunks)
    res = blend(ref, ids, old, r=0.2)
    rest = torch.ones(len(ids), dtype=torch.bool)
    rest[res.selected] = False
    for i in range(2, len(ref.layers)):
        torch.testing.assert_close(res.kv[i][0][rest], old[i][0][rest])
        torch.testing.assert_close(res.kv[i][1][rest], old[i][1][rest])


def test_bottom_right_mask_lets_queries_see_later_tokens(model):
    # H5 mechanism: with sparse queries the bottom-right-aligned causal mask is not the causal mask.
    _, ref = model
    q_pos = torch.tensor([3, 10, 11])  # 3 selected queries among N = 12 keys
    N, n = 12, 3
    exact = torch.arange(N)[None, :] <= q_pos[:, None]
    br = torch.arange(N)[None, :] <= torch.arange(n)[:, None] + (N - n)
    assert br[0].sum() == 10 and exact[0].sum() == 4  # the query at position 3 sees keys 4..9 too
    assert torch.equal(exact[1:], br[1:])


def test_masks_differ_only_when_selection_is_sparse(model):
    _, ref = model
    chunks, ids = prompt()
    old = build_old_kv(ref, chunks)
    a = blend(ref, ids, old, r=0.3, mask="exact")
    b = blend(ref, ids, old, r=0.3, mask="bottom_right")
    assert torch.equal(a.selected, b.selected)
    assert not torch.allclose(a.logits_last, b.logits_last)


def test_recompute_ratio_moves_logits_toward_full_prefill(model):
    # Not a quality claim (random weights); checks that the knob behaves monotonically at the ends.
    _, ref = model
    chunks, ids = prompt(n_chunks=6)
    old = build_old_kv(ref, chunks)
    want, _ = ref.prefill(ids)
    err = {r: (blend(ref, ids, old, r=r, mask="exact").logits_last - want[-1]).abs().max().item()
           for r in (0.0, 0.5, 1.0)}
    assert err[1.0] < 1e-9 < err[0.0]
    assert err[0.5] < err[0.0]


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_dense_models_match_hf_and_full(arch):
    """The reference also runs dense decoders with (Qwen3) and without (Qwen2) per-head QK-norm, used by
    src/ref/diag.py to compare the two families: prefill must match HF, and blend at r = 1.0 must match prefill."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=2,
              intermediate_size=96, rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
              attn_implementation="eager")
    if arch == "qwen2":
        m = Qwen2ForCausalLM(Qwen2Config(**kw)).eval()
    else:
        m = Qwen3ForCausalLM(Qwen3Config(head_dim=8, **kw)).eval()
    ref = RefQwen3Moe(m)
    ids = torch.randint(0, 128, (40,))
    with torch.no_grad():
        want = m(ids[None]).logits[0]
    got, _ = ref.prefill(ids)
    assert torch.allclose(got, want, atol=1e-8)
    chunks = [ids[:10].tolist(), ids[10:25].tolist(), ids[25:].tolist()]
    old = build_old_kv(ref, chunks)
    res = blend(ref, ids, old, r=1.0, mask="exact", forced=list(range(35, 40)))
    assert torch.allclose(res.logits_last, want[-1], atol=1e-8)
    assert torch.allclose(res.logits_forced, want[35:40], atol=1e-8)
