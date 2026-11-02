"""CPU tests of the cbe engine (no vLLM on the laptop: the connector runs on stand-in base classes).

  .venv/bin/python -m pytest -q cbe
"""
import os
import sys
import types
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from cbe import segments as SG
from cbe.blend import Loader, Plan, blend_rows, paged_view
from cbe.rope import apply_rope, cos_sin_table, rope_, rotate_by
from cbe.store import Store


# ------------------------------------------------------------------ segments
def test_split_context_and_query():
    sep = [9, 9]
    toks = [1, 2] + sep + [3, 4, 5] + sep + [6] + sep + [7, 8]
    segs, ctx = SG.split(toks, sep)
    assert [(s.start, s.end) for s in segs] == [(0, 2), (4, 7), (9, 10)]
    assert ctx == 10                                    # the query [7, 8] after the last separator is left out
    again, _ = SG.split([3, 4, 5] + sep + [1] + sep + [0], sep)
    assert again[0].key == segs[1].key                  # a chunk keeps its key wherever it is
    one, ctx1 = SG.split([3, 4, 5], sep)               # a chunk sent alone (bench/quality/quality.py): all context
    assert [(s.start, s.end) for s in one] == [(0, 3)] and ctx1 == 3 and one[0].key == segs[1].key
    assert SG.find_seps([9, 9, 9], sep) == [0]          # no overlapping matches


# ------------------------------------------------------------------ rope
def test_rotate_by_moves_keys_to_new_positions():
    torch.manual_seed(0)
    cs = cos_sin_table(8, 4096, 1e4)
    x = torch.randn(5, 2, 8)
    old = torch.tensor([3, 10, 100, 7, 2000])
    new = torch.tensor([50, 4, 100, 3000, 0])
    k = apply_rope(x, old, cs)
    rotate_by(k, new - old, cs)
    assert torch.allclose(k, apply_rope(x, new, cs), atol=1e-4)


def test_rope_inverse_undoes_forward():
    torch.manual_seed(0)
    cs = cos_sin_table(8, 4096, 1e6)
    x, pos = torch.randn(5, 2, 8), torch.tensor([0, 7, 300, 4000, 2])
    y = rope_(x.clone(), pos, cs)
    assert torch.allclose(y, apply_rope(x, pos, cs), atol=1e-5)
    assert torch.allclose(rope_(y, pos, cs, inverse=True), x, atol=1e-5)


# ------------------------------------------------------------------ store
def small_store(tmp=None, disk_tokens=0, cpu_tokens=12, L=2, exclusive=False, ahead_tokens=0, move=True):
    tb = L * 2 * 4 * 4                                  # one token, every layer, K and V, D = 4 float32
    return Store(L, 1, 4, torch.float32, cpu_bytes=cpu_tokens * tb, disk_dir=str(tmp) if tmp else None,
                 disk_bytes=disk_tokens * tb, pin_memory=False, exclusive=exclusive, demote_bytes=ahead_tokens * tb,
                 move_on_read=move)


def put(st, key, n, pos0=0, seed=0):
    e = st.reserve(key, n, pos0)
    assert e is not None
    g = torch.Generator().manual_seed(seed)
    vals = torch.randn(st.L, 2, n, st.D, generator=g, dtype=st.dtype)
    write_rows(st, e, vals)
    st.commit(e)
    return e, vals


def write_rows(st, e, vals):                            # vals [L, 2, n, D] in token order
    for l in range(st.L):
        for t, k, v in st.kv(e, l):
            k.copy_(vals[l, 0, t:t + k.shape[0]])
            v.copy_(vals[l, 1, t:t + k.shape[0]])


def read_rows(st, e):
    return torch.stack([torch.stack([torch.cat([k for _, k, _ in st.kv(e, l)]), torch.cat([v for _, _, v in st.kv(e, l)])])
                        for l in range(st.L)])


def test_arena_first_fit_extents_and_merge():
    from cbe.store import Arena
    A = Arena(10)
    assert (A.alloc(4), A.alloc(3), A.alloc(3), A.alloc(1)) == ([(0, 4)], [(4, 3)], [(7, 3)], None)
    A.free([(0, 4)])
    A.free([(7, 3)])                                    # free: [0, 4) and [7, 10), no single range of 6
    assert A.largest() == 4 and A.alloc(6) == [(0, 4), (7, 2)]   # largest first, returned in address order
    assert A.alloc(2) is None and A.alloc(1) == [(9, 1)]
    assert A.alloc(2, max_extents=1) is None
    A.free([(0, 4), (7, 2), (9, 1)])
    A.free([(4, 3)])                                    # merges with both neighbours
    assert A.starts == [0] and A.size == {0: 10} and A.used == 0


def test_cpu_lru_whole_chunks_exact_size_pins_and_busy():
    st = small_store()                                  # 12 token rows
    put(st, b"a", 6)
    put(st, b"b", 6)                                    # full
    c, _ = put(st, b"c", 2)                             # evicts a whole (LRU); takes 2 rows, not a slot
    assert not st.contains(b"a") and b"a" not in st.index and c.ext == [(0, 2)] and st.arena.largest() == 4
    assert st.pin("r", [b"b", b"zz"]) == [True, False]
    d, _ = put(st, b"d", 4)                             # fits the 4 rows left: no eviction
    assert d.ext == [(2, 4)] and st.contains(b"c")
    held = st.acquire(b"d")                             # busy
    assert st.reserve(b"f", 8, 0) is None               # c goes, b pinned, d busy: 2 free rows only
    st.release([held])
    st.unpin("r")
    f = st.reserve(b"f", 8, 0)                          # b goes: [0, 2) + [6, 12) = 8 rows in two extents, d stays
    assert f is not None and f.ext == [(0, 2), (6, 6)] and st.contains(b"d") and st.stats["store_dropped"] == 1
    assert st.arena.used == 12


def test_disk_tier_exact_bytes_write_evict_read_back(tmp_path):
    st = small_store(tmp_path, disk_tokens=16)
    a, va = put(st, b"a", 6, seed=1)                    # written through
    st.drain()
    assert a.path and os.path.getsize(a.path) == 6 * st.tok_bytes and st.disk_used == 6 * st.tok_bytes
    put(st, b"b", 4, seed=2)
    put(st, b"c", 4, seed=3)                            # CPU full of a(6)+b(4): c evicts a, a stays on disk
    st.drain()
    assert a.ext is None and st.contains(b"a")
    e = st.acquire(b"a")                                # back into a CPU range, reads planned
    assert e is a and e.reads
    st.flush_reads()
    for l in range(st.L):
        assert st.wait_layer(e, l)
    assert torch.equal(read_rows(st, e), va)
    st.release([e])
    assert e.busy == 0 and not e.reads
    put(st, b"d", 4, seed=4)                            # disk holds 16 rows: a(6) b(4) c(4) -> d pushes out a
    st.drain()
    assert st.disk_used <= st.disk_cap and b"a" not in st.disk_lru


def test_disk_read_back_into_two_extents(tmp_path):
    st = small_store(tmp_path, disk_tokens=64)
    a, va = put(st, b"a", 6, seed=1)
    for key, n in ((b"b", 3), (b"c", 3), (b"d", 4), (b"e", 2)):
        st.drain()                                      # a chunk being written is busy, so never evicted: wait
        put(st, key, n)                                 # full after c: a [0, 6) b [6, 9) c [9, 12); d evicts a
    st.drain()                                          # (to disk only): d [0, 4), e [4, 6)
    st.pin("r", [b"b"])
    e = st.acquire(b"a")                                # c then d go: free [0, 4) + [9, 12), no 6-row range
    assert e.ext == [(0, 4), (9, 2)]
    st.flush_reads()
    assert all(st.wait_layer(e, l) for l in range(st.L))
    assert torch.equal(read_rows(st, e), va)
    st.release([e])


def test_exclusive_tiers_demote_move_and_capacity(tmp_path):
    st = small_store(tmp_path, disk_tokens=18, cpu_tokens=12, exclusive=True, ahead_tokens=6)
    a, va = put(st, b"a", 6, seed=1)                    # the CPU tail (6 rows ahead): a is written ahead, still in CPU
    st.drain()
    assert a.ext is not None and a.path and st.disk_used == 6 * st.tok_bytes
    b, _ = put(st, b"b", 6, seed=2)                     # CPU full (a, b); the tail is a: b not written yet
    st.drain()
    assert b.path is None
    c, vc = put(st, b"c", 6, seed=3)                    # evicts a (on disk): a disk-only, then b becomes the tail
    st.drain()
    assert a.ext is None and a.path and b.path and st.contains(b"a")
    d, _ = put(st, b"d", 6, seed=4)                     # evicts b (on disk); c is the tail -> c written
    st.drain()                                          # disk a, b + c (written ahead, 18 rows); CPU c, d
    assert all(st.contains(k) for k in (b"a", b"b", b"c", b"d")) and st.stats["evict_lost"] == 0
    assert c.ext is not None and c.path and st.disk_used == 18 * st.tok_bytes
    e = st.acquire(b"a")                                # read back from disk; CPU evicts c (it is on disk)
    st.flush_reads()
    assert all(st.wait_layer(e, l) for l in range(st.L))
    assert torch.equal(read_rows(st, e), va)
    assert e.path is None and st.stats["disk_moved"] == 1   # moved up: no disk copy any more
    st.release([e])
    st.drain()   # reading a back evicted c (on disk) from the CPU; writing the new tail d ahead filled the disk, so
    # its LRU chunk b left (a's disk copy is dropped only once a is read): a CPU, c disk, d both
    assert c.ext is None and c.path and d.ext is not None and d.path and not st.contains(b"b")
    assert st.disk_used == 12 * st.tok_bytes and st.stats["evict_lost"] == 0


def test_exclusive_keep_on_read_writes_once(tmp_path):
    st = small_store(tmp_path, disk_tokens=24, cpu_tokens=12, exclusive=True, ahead_tokens=6, move=False)
    a, va = put(st, b"a", 6, seed=1)
    for k in (b"b", b"c"):
        st.drain()
        put(st, k, 6)                                   # a written ahead, then evicted: disk-only
    st.drain()
    assert a.ext is None and a.path
    e = st.acquire(b"a")
    st.flush_reads()
    assert all(st.wait_layer(e, l) for l in range(st.L)) and torch.equal(read_rows(st, e), va)
    st.release([e])
    assert e.path and e.ext is not None and st.stats["disk_moved"] == 0   # kept: both tiers, no rewrite later
    path, used = e.path, st.disk_used
    put(st, b"d", 6)                                    # evicting a again needs no write
    st.drain()
    assert a.path == path and st.disk_used >= used


def test_exclusive_eviction_prefers_written_chunks(tmp_path):
    st = small_store(tmp_path, disk_tokens=24, cpu_tokens=12, exclusive=True, ahead_tokens=0)   # no write ahead
    put(st, b"a", 6)
    put(st, b"b", 6)
    st.drain()
    put(st, b"c", 6)                                    # nothing on disk: the LRU chunk a is lost
    assert not st.contains(b"a") and st.stats["evict_lost"] == 1


def test_lost_file_marks_entry_bad_and_drops_it(tmp_path):
    st = small_store(tmp_path, disk_tokens=32)
    a, _ = put(st, b"a", 6)
    st.drain()
    put(st, b"b", 4)
    put(st, b"c", 4)
    st.drain()
    os.remove(a.path)
    e = st.acquire(b"a")
    st.flush_reads()
    assert not st.wait_layer(e, 0)
    st.release([e])
    assert b"a" not in st.index and st.stats["disk_read_fail"] >= 1



# ------------------------------------------------------------------ loader
def test_loader_rope_gaps_and_paged_write():
    torch.manual_seed(0)
    L, nkv, hd, bs = 2, 2, 8, 4
    st = Store(L, nkv, hd, torch.float32, cpu_bytes=40 * L * 2 * nkv * hd * 4, pin_memory=False)
    cs = cos_sin_table(hd, 256, 1e4)
    xa, xb = torch.randn(L, 6, nkv, hd), torch.randn(L, 5, nkv, hd)
    va, vb = torch.randn(L, 6, nkv, hd), torch.randn(L, 5, nkv, hd)

    def stored(key, x, v):                      # the store keeps K before RoPE
        n = x.shape[1]
        e = st.reserve(key, n, 0)
        if key == b"a":                         # two extents, not in address order
            e.ext = [(30, 2), (20, 4)]       # rows the arena never hands out here (a, b use 0..10)
        for l in range(L):
            k = x[l]
            for t, hk, hv in st.kv(e, l):
                hk.copy_(k.reshape(n, -1)[t:t + hk.shape[0]])
                hv.copy_(v[l].reshape(n, -1)[t:t + hk.shape[0]])
        st.commit(e)
        return st.acquire(key)

    ea, eb = stored(b"a", xa, va), stored(b"b", xb, vb)
    n = 13                                      # A at 0..5, separator 6..7, B at 8..12
    p = Plan("r", list(range(n)), list(range(n)))
    p.hits = [(0, 6, ea), (8, 13, eb)]
    p.gaps = [6, 7]
    paged = [torch.zeros(4, nkv, bs, 2 * hd) for _ in range(L)]      # logical [NB, NH, BS, 2*HS]
    views = [paged_view(t, bs, nkv, hd) for t in paged]
    src = Loader([p], st, views, bs, cs, hd, nkv, hd, overlap=False)
    for l in range(L):
        K, V = src.layer(l)
        assert torch.allclose(K[0:6], apply_rope(xa[l], torch.arange(6), cs), atol=1e-5)
        assert torch.allclose(K[8:13], apply_rope(xb[l], torch.arange(8, 13), cs), atol=1e-4)
        assert not K[6:8].any() and not V[6:8].any()
        assert torch.equal(V[8:13], vb[l])
        src.done(l)
        got = views[l][torch.arange(n) // bs, torch.arange(n) % bs]
        assert torch.allclose(got[..., :hd], K) and torch.allclose(got[..., hd:], V)


# ------------------------------------------------------------------ connector (scheduler side) on stand-in vLLM bases
@pytest.fixture
def conn_mod(monkeypatch):
    base = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")

    class KVConnectorBase_V1:
        def __init__(self, vllm_config, role, kv_cache_config):
            self._kv_transfer_config = vllm_config.kv_transfer_config
            self._connector_metadata = None

        def _get_connector_metadata(self):
            return self._connector_metadata

        def bind_connector_metadata(self, m):
            self._connector_metadata = m

    base.KVConnectorBase_V1, base.KVConnectorMetadata = KVConnectorBase_V1, type("KVConnectorMetadata", (), {})
    base.KVConnectorRole = SimpleNamespace(SCHEDULER=0, WORKER=1)
    names = ["vllm", "vllm.distributed", "vllm.distributed.kv_transfer", "vllm.distributed.kv_transfer.kv_connector",
             "vllm.distributed.kv_transfer.kv_connector.v1"]
    for nm in names:
        monkeypatch.setitem(sys.modules, nm, types.ModuleType(nm))
    monkeypatch.setitem(sys.modules, base.__name__, base)
    sys.modules.pop("cbe.connector", None)
    import cbe.connector as C
    C.SHARED.update(store=None, store_busy={}, delayed=set())
    yield C
    sys.modules.pop("cbe.connector", None)


def make_conn(C, sep, bs=4, **extra):
    hf = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=1, head_dim=4, hidden_size=8, num_attention_heads=2)
    extra.setdefault("min_load_tokens", 0)
    cfg = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"sep": sep, **extra}),
                          cache_config=SimpleNamespace(block_size=bs),
                          model_config=SimpleNamespace(hf_config=hf, dtype=torch.float32, model=""))
    C.SHARED["store"] = Store(2, 1, 4, torch.float32, cpu_bytes=80 * 2 * 2 * 4 * 4,
                              pin_memory=False)
    return C.CBEConnector(cfg, 0, None)


def sched_out(new=(), cached=None, n_sched=None):
    cr = cached or SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[], resumed_req_ids=set())
    return SimpleNamespace(scheduled_new_reqs=list(new), scheduled_cached_reqs=cr, num_scheduled_tokens=n_sched or {})


def test_connector_lookup_load_store_and_delayed_free(conn_mod):
    C = conn_mod
    sep = [9, 9]
    toks = [1, 2, 3] + sep + [4, 5, 6, 7, 8] + sep + [10, 11] + sep + [12, 13]
    c = make_conn(C, sep)
    st = C.SHARED["store"]
    segs, ctx = SG.split(toks, sep)                 # (0,3) (5,10) (12,14), query from 16
    for s in (segs[0], segs[2]):                    # chunks 0 and 2 stored, chunk 1 not
        e = st.reserve(s.key, s.n, 0)
        st.commit(e)
    req = SimpleNamespace(request_id="r1", prompt_token_ids=toks)
    L, asy = c.get_num_new_matched_tokens(req, 0)
    assert (L, asy) == (14, False)                  # end of the last stored segment; sync load
    assert C.LOOKUP["r1"]["hit_segments"] == 2 and st.index[segs[0].key].pins == 1
    c.update_state_after_alloc(req, None, L)
    blocks = [7, 3, 5, 1, 2]
    nr = SimpleNamespace(req_id="r1", prompt_token_ids=toks, block_ids=(blocks,), num_computed_tokens=L)
    meta = c.build_connector_meta(sched_out([nr], n_sched={"r1": len(toks) - L}))
    (ld,) = meta.loads
    assert ld.ids == toks[:14] and [(s.start, s.end) for s in ld.segs] == [(0, 3), (5, 10), (12, 14)]
    assert ld.slots[:6] == [28, 29, 30, 31, 12, 13]  # block 7 then block 3 (bs 4)
    (sr,) = meta.stores                              # prefill ends in this step: chunk 1 is new
    assert [(s.start, s.end) for s in sr.segs] == [(5, 10)] and len(sr.slots) == 10
    C.SHARED["store_busy"]["r1"] = 1                # its store copy still running
    assert c.request_finished(req, blocks) == (True, None) and "r1" in C.SHARED["delayed"]
    assert st.index[segs[0].key].pins == 0          # pins released at the end of the request
    # a chunk sent alone is stored, never loaded
    solo = SimpleNamespace(request_id="r2", prompt_token_ids=[4, 5, 6, 7, 8, 0])
    assert c.get_num_new_matched_tokens(solo, 0) == (0, False)
    nr2 = SimpleNamespace(req_id="r2", prompt_token_ids=solo.prompt_token_ids, block_ids=([0, 4],),
                          num_computed_tokens=0)
    meta2 = c.build_connector_meta(sched_out([nr2], n_sched={"r2": 6}))
    assert not meta2.loads and [(s.start, s.end) for s in meta2.stores[0].segs] == [(0, 6)]


def test_connector_skips_blend_below_min_load_tokens(conn_mod):
    C = conn_mod
    sep = [9, 9]
    toks = [1, 2, 3] + sep + [4, 5, 6, 7, 8] + sep + [12, 13]
    c = make_conn(C, sep, min_load_tokens=4)
    st = C.SHARED["store"]
    segs, _ = SG.split(toks, sep)                   # (0,3) (5,10), query from 12
    st.commit(st.reserve(segs[0].key, segs[0].n, 0))
    req = SimpleNamespace(request_id="r1", prompt_token_ids=toks)
    assert c.get_num_new_matched_tokens(req, 0) == (0, False)      # 3 hit tokens < 4: vLLM computes all
    assert C.STATS["r1"]["skipped"] and st.index[segs[0].key].pins == 0
    nr = SimpleNamespace(req_id="r1", prompt_token_ids=toks, block_ids=([0, 1, 2, 3],), num_computed_tokens=0)
    meta = c.build_connector_meta(sched_out([nr], n_sched={"r1": len(toks)}))
    assert not meta.loads and [(s.start, s.end) for s in meta.stores[0].segs] == [(5, 10)]   # the new chunk is stored
    st.commit(st.reserve(segs[1].key, segs[1].n, 5))
    req2 = SimpleNamespace(request_id="r2", prompt_token_ids=toks)
    assert c.get_num_new_matched_tokens(req2, 0) == (10, False)    # 8 hit tokens: blend


# ------------------------------------------------------------------ CUDA paths (laptop GPU; skipped without CUDA)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_loader_overlap_on_cuda_matches_expected():
    torch.manual_seed(0)
    L, nkv, hd, bs, dev = 3, 2, 8, 4, torch.device("cuda")
    st = Store(L, nkv, hd, torch.float32, cpu_bytes=40 * L * 2 * nkv * hd * 4, pin_memory=True)
    cs = cos_sin_table(hd, 256, 1e4).to(dev)
    x, v = torch.randn(L, 7, nkv, hd), torch.randn(L, 7, nkv, hd)
    e = st.reserve(b"a", 7, 0)
    for l in range(L):
        k = x[l]                                    # stored before RoPE
        for t, hk, hv in st.kv(e, l):
            hk.copy_(k.reshape(7, -1)[t:t + hk.shape[0]])
            hv.copy_(v[l].reshape(7, -1)[t:t + hk.shape[0]])
    st.commit(e)
    e = st.acquire(b"a")
    n = 10                                          # separator 0..2, chunk at 3..9 (delta 3)
    p = Plan("r", list(range(n)), [4 * 2 + t for t in range(n)])   # blocks 2.. of the paged cache
    p.hits, p.gaps = [(3, 10, e)], [0, 1, 2]
    paged = [torch.zeros(6, nkv, bs, 2 * hd, device=dev) for _ in range(L)]
    views = [paged_view(t, bs, nkv, hd) for t in paged]
    src = Loader([p], st, views, bs, cs, hd, nkv, hd, overlap=True)
    for l in range(L):
        K, V = src.layer(l)
        src.done(l)
    torch.cuda.synchronize()
    slots = torch.tensor(p.slots)
    for l in range(L):
        got = views[l][slots // bs, slots % bs].cpu()
        assert torch.allclose(got[3:, :, :hd], apply_rope(x[l], torch.arange(3, 10), cs.cpu()), atol=1e-4)
        assert torch.equal(got[3:, :, hd:], v[l]) and not got[:3].any()


@cuda
def test_connector_store_copies_and_delayed_free_on_cuda(conn_mod):
    C = conn_mod
    sep = [9, 9]
    c = make_conn(C, sep)
    st = Store(2, 1, 4, torch.float32, cpu_bytes=80 * 2 * 2 * 4 * 4, pin_memory=True)
    C.SHARED["store"] = st
    dev = torch.device("cuda")
    bs = 4
    paged = [torch.randn(8, 1, bs, 8, device=dev) for _ in range(2)]   # logical [NB, NH, BS, 2*HS]
    c.register_kv_caches({f"model.layers.{i}.self_attn.attn": t for i, t in enumerate(paged)})
    cs = cos_sin_table(4, 64, 1e4, device=dev)
    c.rope_cache = (cs, 4)
    toks = [1, 2, 3, 4, 5, 6] + sep + [7, 8]
    segs, _ = SG.split(toks, sep)
    slots = C.slots_of([5, 2], 6, bs)
    c._store([C.StoreReq("r1", segs, slots)])
    assert C.SHARED["store_busy"] == {"r1": 1}
    req = SimpleNamespace(request_id="r1", prompt_token_ids=toks)
    assert c.request_finished(req, [5, 2]) == (True, None)
    torch.cuda.synchronize()
    done, _ = c.get_finished({"r1"})
    assert done == {"r1"} and not C.SHARED["store_busy"]
    e = st.index[segs[0].key]
    assert e.visible and e.pos0 == 0
    s = torch.tensor(slots)
    for l, kv in enumerate(c.paged):
        rows = kv[s // bs, s % bs].cpu()             # [6, 1, 8]
        (t, hk, hv), = st.kv(e, l)
        k0 = rope_(rows[:, :, :4].clone(), torch.arange(6), cs.cpu(), inverse=True)   # K back from positions 0..5
        assert torch.allclose(hk, k0.reshape(6, -1), atol=1e-5) and torch.equal(hv, rows[:, :, 4:].reshape(6, -1))


@cuda
def test_loader_vllm_ops_equal_pytorch_path_at_qwen3_sizes():
    """With vLLM's ops (CBE_VLLM_LIB on the laptop, vLLM itself on L4): same rows as the PyTorch path."""
    from cbe import vops
    if not vops.available():
        pytest.skip("vLLM ops not loaded (set CBE_VLLM_LIB)")
    torch.manual_seed(0)
    L, nkv, hd, bs, dev, dt = 3, 4, 128, 16, torch.device("cuda"), torch.bfloat16
    st = Store(L, nkv, hd, dt, cpu_bytes=200 * L * 2 * nkv * hd * 2, pin_memory=True)
    cs = cos_sin_table(hd, 4096, 1e6, dtype=torch.float32, device=dev)
    xs = {}
    for key, n in ((b"a", 70), (b"b", 50)):
        e = st.reserve(key, n, 0)
        if key == b"a":
            st.arena.free(e.ext)
            e.ext = [(150, 30), (100, 40)]          # two extents, not in address order (free rows of the arena)
        xs[key] = torch.randn(L, 2, n, nkv * hd, dtype=dt)
        write_rows(st, e, xs[key])
        st.commit(e)
    ea, eb = st.acquire(b"a"), st.acquire(b"b")
    n = 130                                          # a at 0..69, gap 70..74, b at 75..124, gap 125..129 (missed)
    p = Plan("r", list(range(n)), [3 * bs + t for t in range(n)])
    p.hits, p.gaps = [(0, 70, ea), (75, 125, eb)], list(range(70, 75)) + list(range(125, 130))
    out = {}
    for fast in (True, False):
        paged = [torch.zeros(12, nkv, bs, 2 * hd, dtype=dt, device=dev) for _ in range(L)]
        views = [paged_view(t, bs, nkv, hd) for t in paged]
        src = Loader([p], st, views, bs, cs, hd, nkv, hd, overlap=True, fast=fast)
        assert src.fast == fast and src.fast_write == fast
        for l in range(L):
            src.layer(l)
            src.done(l)
        torch.cuda.synchronize()
        out[fast] = torch.stack(paged).float()
    d = (out[True] - out[False]).abs()
    assert d.max() <= 0.0625 and (d > 0).float().mean() < 0.05     # bf16 rotary kernel vs fp32 reference
    k_ref = apply_rope(xs[b"b"][1, 0].view(50, nkv, hd).float().cuda(), torch.arange(75, 125, device=dev), cs)
    got = paged_view(out[True][1], bs, nkv, hd)[torch.arange(3 * bs + 75, 3 * bs + 125, device=dev) // bs,
                                                torch.arange(3 * bs + 75, 3 * bs + 125, device=dev) % bs]
    assert torch.allclose(got[..., :hd], k_ref, atol=0.07)
    gap = torch.tensor(list(range(70, 75)) + list(range(125, 130)), device=dev) + 3 * bs
    for l in range(L):
        assert not paged_view(out[True][l], bs, nkv, hd)[gap // bs, gap % bs].any()
