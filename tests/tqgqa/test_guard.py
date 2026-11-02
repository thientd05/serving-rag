"""Prefill fast-path guard of src/tqgqa/backend.py (vLLM PR #46461; reports/round3.md §8e): which metadata reaches vLLM's
TurboQuantAttentionImpl._prefill_attention. CPU only, but imports the real vLLM (v0.31.0) => run on the GPU host.

  python -m pytest -q tests/tqgqa/test_guard.py
"""
import pytest
import torch

pytest.importorskip("vllm")
from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionImpl, TurboQuantMetadata  # noqa: E402

from tqgqa import backend  # noqa: E402


def meta(q_lens, seq_lens, pad=0):
    qsl = torch.tensor([0] + q_lens + [0] * pad).cumsum(0).to(torch.int32)
    sl = torch.tensor(seq_lens + [0] * pad, dtype=torch.int32)
    return TurboQuantMetadata(seq_lens=sl, slot_mapping=torch.zeros(1), block_table=torch.zeros(1),
                              query_start_loc=qsl, max_query_len=max(q_lens), max_seq_len=max(seq_lens),
                              is_prefill=True, query_start_loc_cpu=qsl, seq_lens_cpu=sl)


@pytest.fixture
def seen(monkeypatch):
    out = []
    monkeypatch.setattr(TurboQuantAttentionImpl, "_prefill_attention",
                        lambda self, q, k, v, kv, m, *a, **kw: out.append(m))
    return out


def run(m):
    impl = object.__new__(backend.TQGQAAttentionImpl)
    impl._prefill_attention(None, None, None, None, m, None, None)


@pytest.mark.parametrize("q,s,guard", [
    ([3000, 2800], [3000, 2800], False),        # fresh prompts only: fast path is right, keep it
    ([808, 3000], [3000, 3000], True),          # r3e case: continuation of C next to a fresh D with |D| >= |C|
    ([808, 3100], [3000, 3100], True),          # fresh D longer than C
    ([808, 2900], [3000, 2900], False),         # maxima differ: vLLM already takes the per-request loop
    ([1000], [3000], False),                    # continuation alone: maxima differ
])
def test_guard(seen, q, s, guard):
    before = backend.GUARD[0]
    m = meta(q, s)
    run(m)
    assert (seen[-1].max_query_len == 0) == guard
    assert seen[-1].max_query_len == (0 if guard else m.max_query_len)
    assert backend.GUARD[0] - before == int(guard)
    assert seen[-1].max_seq_len == m.max_seq_len and seen[-1].seq_lens_cpu is m.seq_lens_cpu


def test_padding_is_not_a_continuation(seen):
    run(meta([3000, 2800], [3000, 2800], pad=3))
    assert seen[-1].max_query_len == 3000


def test_no_cpu_copies_falls_back_to_device_tensors(seen):
    m = meta([808, 3000], [3000, 3000])
    m.query_start_loc_cpu = m.seq_lens_cpu = None
    run(m)
    assert seen[-1].max_query_len == 0


def test_guard_off_counts_but_keeps_vllm_behaviour(seen, monkeypatch):
    monkeypatch.setattr(backend, "GUARD_ON", False)
    before = backend.GUARD[0]
    run(meta([808, 3000], [3000, 3000]))
    assert seen[-1].max_query_len == 3000 and backend.GUARD[0] == before + 1
