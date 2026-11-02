"""CPU tests of blend/fix2a.py (phase 2a). No GPU, no vLLM:
  CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q blend/test_fix2a.py

1. blend_rows (the batched blend) against ref/cacheblend.py's blend with LMCache's semantics (K deviation, old KV at
   the check layer, bottom-right mask) and missed segments forced (A5); a batch equals its requests run one by one (B6).
2. Segment-wise lookup / load / store on a real LMCacheEngine + LocalCPUBackend + SegmentTokenDatabase (Qwen3
   tokenizer, separator "# #"), GPU copies mocked: A14, A19, A20, A18 (pins), A16/A17/A22 (store), make_req_meta.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
from unittest.mock import MagicMock
import os
import time
import threading

import pytest
import torch

from blend import engine as E
from blend import fix2a as F2
from ref.cacheblend import build_old_kv, blend as ref_blend

from blend.test_engine import tiny


# ------------------------------------------------------------------------------------------------ 1. blend core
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
    forced = [i for j in miss for i in range(*segs[j])]
    p = F2.Plan(rid, ids, torch.arange(len(ids)))
    p.forced = forced
    p.gaps = sorted(set(seps) | set(forced))
    return p


def old_kv(ref, ids, segs, seps):
    """Every segment (and separator) computed on its own and RoPE-shifted to its position (ref.build_old_kv)."""
    pieces, cuts = [], sorted([s for s in segs] + [(p, p + 1) for p in seps])
    for a, b in cuts:
        pieces.append(ids[a:b])
    return build_old_kv(ref, pieces)


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
@pytest.mark.parametrize("miss", [(), (2,), (1, 3)])
def test_blend_rows_matches_reference(arch, miss):
    torch.set_default_dtype(torch.float64)
    ref = tiny(arch)
    ids, segs, seps = ctx_layout(1)
    n = len(ids)
    old = old_kv(ref, ids, segs, seps)
    p = make_plan(ids, segs, seps, miss)
    ops = E.RefOps(ref)
    src = F2.DenseSource([p], [old])
    r, cl = 0.3, 1
    attn = lambda q, k, v, cq, ck, mq, mk, l: F2.ref_attn(q, k, v, cq, ck, mq, mk, l, ops.scale)
    st = F2.blend_rows(ops, src, [p], r, cl, attn, len(ref.layers), rows_cap=8192, device=torch.device("cpu"))
    assert st[0]["recomputed"] == len(p.forced) + int((n - len(p.forced)) * r)
    # reference: one query token appended and forced, gaps zero-filled as LMCache does
    q_tok = [5]
    pad = []
    for k, v in old:
        k2, v2 = torch.cat([k, k[:1] * 0]), torch.cat([v, v[:1] * 0])
        k2[p.gaps], v2[p.gaps] = 0, 0
        pad.append((k2, v2))
    want = ref_blend(ref, ids + q_tok, pad, r, check_layers=(cl,), deviation="k", check_kv="old",
                     mask="bottom_right", forced=p.forced + [n])
    for l in range(len(ref.layers)):
        K, V = src.out[l]
        if l >= cl:
            assert torch.allclose(K, want.kv[l][0][:n], atol=1e-5), l
            assert torch.allclose(V, want.kv[l][1][:n], atol=1e-5), l
        else:  # layer 0: loaded KV for hit tokens, zeros at separators, fresh KV for missed tokens (A5)
            hit = [i for i in range(n) if i not in p.gaps]
            assert torch.allclose(K[hit], old[l][0][hit]) and torch.allclose(V[hit], old[l][1][hit])
            assert not K[seps].any() and not V[seps].any()
            if p.forced:
                assert torch.allclose(K[p.forced], want.kv[l][0][p.forced], atol=1e-5)
                assert torch.allclose(V[p.forced], want.kv[l][1][p.forced], atol=1e-5)
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("cap", [8192, 40, 1])
def test_batch_equals_one_by_one(cap):
    """B6: three requests blended together (rows split in groups of <= cap) give each request's KV unchanged."""
    torch.set_default_dtype(torch.float64)
    ref = tiny("qwen3")
    ops = E.RefOps(ref)
    attn = lambda q, k, v, cq, ck, mq, mk, l: F2.ref_attn(q, k, v, cq, ck, mq, mk, l, ops.scale)
    cases = [(1, (), (7, 12, 15, 11)), (2, (1,), (5, 9, 20)), (3, (0, 2), (8, 6, 10, 13, 4))]
    plans, olds = [], []
    for seed, miss, lens in cases:
        ids, segs, seps = ctx_layout(seed, lens)
        plans.append(make_plan(ids, segs, seps, miss, f"r{seed}"))
        olds.append(old_kv(ref, ids, segs, seps))
    L = len(ref.layers)
    src = F2.DenseSource(plans, olds)
    F2.blend_rows(ops, src, plans, 0.25, 1, attn, L, rows_cap=cap, device=torch.device("cpu"))
    off = F2.cumsum0([p.n for p in plans])
    for b, (p, o) in enumerate(zip(plans, olds)):
        s1 = F2.DenseSource([p], [o])
        F2.blend_rows(ops, s1, [p], 0.25, 1, attn, L, device=torch.device("cpu"))
        for l in range(L):
            assert torch.allclose(src.out[l][0][off[b]:off[b + 1]], s1.out[l][0], atol=1e-10), (b, l)
            assert torch.allclose(src.out[l][1][off[b]:off[b + 1]], s1.out[l][1], atol=1e-10), (b, l)
    torch.set_default_dtype(torch.float32)


def test_groups_by():
    assert F2.groups_by([3, 3, 3], 6) == [(0, 2), (2, 3)]
    assert F2.groups_by([10, 1], 4) == [(0, 1), (1, 2)]
    assert F2.groups_by([1], 1) == [(0, 1)]


def test_paged_write_matches_shim():
    """PagedLoader.done's write (two index_put on K/V halves) = blend/patch.py kv_transfer_cs (tested shim)."""
    from blend.patch import kv_transfer_cs
    torch.manual_seed(0)
    NB, BS, NH, HS, T = 6, 4, 2, 8, 9
    slots = torch.randperm(NB * BS)[:T]
    K, V = torch.randn(T, NH, HS), torch.randn(T, NH, HS)
    a = torch.zeros(NB, BS, NH, 2 * HS)
    kv_transfer_cs(torch.stack([K.reshape(T, -1), V.reshape(T, -1)]), a, slots, to_paged=True)
    b = torch.zeros(NB, BS, NH, 2 * HS)
    b[..., :HS][slots // BS, slots % BS] = K
    b[..., HS:][slots // BS, slots % BS] = V
    assert torch.equal(a, b)


# ------------------------------------------------------------------------------------------------ 2. LMCache engine
LOCATION = "LocalCPUBackend"
NL, D = 3, 8   # layers, NH*HS of the fake model


class SyncSM:
    """StorageManager with production contains/unpin/get/put/allocate over one CPU backend, no threads
    (pattern of LMC tests/v1/test_retrieve_pin_ownership.py:96-108)."""


@pytest.fixture
def env(monkeypatch):
    from lmcache.observability import LMCStatsMonitor, PrometheusLogger
    from lmcache.v1.cache_engine import LMCacheEngine
    import lmcache.v1.cache_engine as cem
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
    from lmcache.v1.memory_management import TensorMemoryObj
    from lmcache.v1.metadata import LMCacheMetadata
    from lmcache.v1.pin_monitor import PinMonitor
    from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
    from lmcache.v1.storage_backend.storage_manager import StorageManager
    from lmcache.v1.token_database import SegmentTokenDatabase
    stats = MagicMock(spec=LMCStatsMonitor)
    monkeypatch.setattr(LMCStatsMonitor, "GetOrCreate", MagicMock(return_value=stats))
    monkeypatch.setattr(PrometheusLogger, "GetOrCreate", MagicMock())
    monkeypatch.setattr(TensorMemoryObj, "monitor", stats)
    monkeypatch.setattr(cem, "InitializeUsageContext", MagicMock())
    monkeypatch.setattr(cem.multiprocessing, "set_start_method", MagicMock())
    monkeypatch.setenv("BLEND_2A", "1")
    cfg = LMCacheEngineConfig.from_defaults(chunk_size=256, local_cpu=True, enable_async_loading=False,
                                            use_layerwise=True, enable_blending=True, blend_special_str="# #",
                                            py_enable_gc=True, lmcache_instance_id="test_fix2a")
    PinMonitor.GetOrCreate(cfg)
    md = LMCacheMetadata(model_name="Qwen/Qwen3-0.6B", world_size=1, local_world_size=1, worker_id=0,
                         local_worker_id=0, kv_dtype=torch.float32, kv_shape=(NL, 2, 256, 1, D), chunk_size=256)
    db = SegmentTokenDatabase(cfg, md)
    db.sep_tokens = torch.tensor(db.tokenizer.encode("# #"))  # blend/patch.py item 2 (no BOS in Qwen3)
    db.sep_len = len(db.sep_tokens)
    gc = MagicMock()
    gc.get_shape = lambda n: torch.Size([2, n, D])
    eng = LMCacheEngine(cfg, md, db, gc, MagicMock(), MagicMock())
    class Alloc(AdHocMemoryAllocator):
        def batched_allocate(self, shapes, dtypes, batch_size, fmt=None, allocator_type=None):
            return [self.allocate(shapes, dtypes, fmt) for _ in range(batch_size)]

    backend = LocalCPUBackend(cfg, dst_device="cpu", memory_allocator=Alloc(device="cpu"))

    class SM(StorageManager):
        def __init__(self):
            self.storage_backends = OrderedDict([(LOCATION, backend)])
            self.allocator_backend = backend
            self._freeze, self._freeze_lock = False, threading.RLock()
            self._bypassed_backends, self._bypass_lock = set(), threading.RLock()
            self.internal_copy_stream = None

    eng.storage_manager = SM()
    sep = db.sep_tokens.tolist()
    tok = db.tokenizer
    segs_txt = ["Answer from the passages.", "Paris is in France.", "Rome is in Italy, a country.",
                "Berlin is the capital of Germany.", "Question: where is Rome? Answer:"]
    enc = [tok.encode(s) for s in segs_txt]
    ids, spans = [], []
    for i, e in enumerate(enc):
        if i:
            ids += sep
        spans.append((len(ids), len(ids) + len(e)))
        ids += e
    yield dict(eng=eng, backend=backend, db=db, ids=ids, spans=spans, sep=sep, gc=gc)
    backend.hot_cache.clear()
    PinMonitor.DestroyInstance()


def put_segment(env, j, layers=None):
    """Store segment j (all layers, or only `layers`) with dummy KV; returns the objects."""
    from lmcache.v1.memory_allocators.ad_hoc_memory_allocator import AdHocMemoryAllocator
    from lmcache.v1.memory_management import MemoryFormat
    eng, b = env["eng"], env["backend"]
    s, e = env["spans"][j]
    keys = next(k for a, z, k in F2.segments(eng, env["ids"]) if a == s)
    out = []
    for l, k in enumerate(keys):
        if layers is not None and l not in layers:
            continue
        o = AdHocMemoryAllocator(device="cpu").allocate([torch.Size([2, e - s, D])], [torch.float32],
                                                        fmt=MemoryFormat.KV_2TD)
        o.tensor.fill_(j + l / 10)
        o.metadata.cached_positions = torch.arange(e - s)
        b.submit_put_task(k, o)
        o.ref_count_down()
        out.append(o)
    return out


def counts(objs):
    return [(o.metadata.pin_count, o.get_ref_count()) for o in objs]


def test_context_end(env):
    db, ids, spans = env["db"], env["ids"], env["spans"]
    assert F2.context_end(db, ids) == spans[-1][0] - len(env["sep"])
    assert F2.context_end(db, ids[:spans[0][1]]) == spans[0][1]  # one segment: all context
    assert [s for s, e, _ in F2.segments(env["eng"], ids)] == [s for s, _ in spans]


def test_lookup_per_segment_and_partial_unpin(env):
    """A14: a miss in the middle does not stop the lookup; A19: the partially stored segment releases its pins."""
    eng, ids, spans = env["eng"], env["ids"], env["spans"]
    full = {j: put_segment(env, j) for j in (0, 1, 3)}
    part = put_segment(env, 2, layers=[0])           # only layer 0 of segment 2
    ctx = ids[:F2.context_end(env["db"], ids)]
    # LMCache v0.5.6 as is: prefix match (A14) and a leaked pin on the partial segment (A19)
    assert eng.lookup(ctx, lookup_id="X", pin=True) == spans[1][1]
    assert counts(part) == [(1, 1)]
    eng.lookup_unpin("X")
    part[0].unpin()
    assert counts(part) == [(0, 1)] and counts(full[3]) == [(0, 1)] * NL
    assert F2.lookup(eng, ctx, lookup_id="A", pin=True) == spans[3][1]
    for j in (0, 1, 3):
        assert counts(full[j]) == [(1, 1)] * NL
    assert counts(part) == [(0, 1)]
    st = F2.LOOKUP.pop("A")
    assert st["hit_segments"] == 3 and st["segments"] == 4
    assert st["hit_tokens"] == sum(spans[j][1] - spans[j][0] for j in (0, 1, 3))
    eng.lookup_unpin("A")
    for j in (0, 1, 3):
        assert counts(full[j]) == [(0, 1)] * NL


def test_plan_forces_missed_and_survives_evicted_layer(env):
    """A5: missed segment tokens are forced; A20: a segment that lost a layer after lookup becomes a miss."""
    eng, ids, spans, b = env["eng"], env["ids"], env["spans"], env["backend"]
    objs = {j: put_segment(env, j) for j in (0, 1, 2, 3)}
    ctx = ids[:spans[3][1]]
    assert F2.lookup(eng, ctx, lookup_id="A", pin=True) == spans[3][1]
    key_l2 = next(k for a, z, k in F2.segments(eng, ids) if a == spans[1][0])[2]
    b.hot_cache.pop(key_l2)                          # layer 2 of segment 1 evicted behind the lookup's back
    p = F2.plan_request(eng, "A", ctx, torch.arange(len(ctx)))
    assert [s for s, _, _ in p.hits] == [spans[0][0], spans[2][0], spans[3][0]]
    assert p.forced == list(range(*spans[1]))
    seps = [i for i in range(len(ctx)) if not any(s <= i < e for s, e in spans)]
    assert p.gaps == sorted(seps + p.forced)
    assert counts(objs[0]) == [(1, 2)] * NL          # lookup pin + plan reference
    assert counts(objs[1])[:2] == [(1, 1)] * 2       # references of the incomplete segment given back
    F2.release([p])
    eng.lookup_unpin("A")
    for j in (0, 2, 3):
        assert counts(objs[j]) == [(0, 1)] * NL


def test_shared_chunk_pins_balanced(env, caplog):
    """A18: two requests share a chunk; loading one never touches the pins of the other; no double unpin."""
    eng, ids, spans = env["eng"], env["ids"], env["spans"]
    objs = put_segment(env, 1)
    put_segment(env, 0)
    ctx = ids[:spans[1][1]]
    F2.lookup(eng, ctx, lookup_id="A", pin=True)
    F2.lookup(eng, ctx, lookup_id="B", pin=True)
    assert counts(objs) == [(2, 1)] * NL
    pa = F2.plan_request(eng, "A", ctx, torch.arange(len(ctx)))
    F2.release([pa])
    eng.lookup_unpin("A")
    assert counts(objs) == [(1, 1)] * NL             # B still holds its pin until its own cleanup
    pb = F2.plan_request(eng, "B", ctx, torch.arange(len(ctx)))
    F2.release([pb])
    eng.lookup_unpin("B")
    assert counts(objs) == [(0, 1)] * NL
    assert "Double unpin" not in caplog.text


@pytest.mark.parametrize("st", [True, False])
def test_store_skips_query_and_stored_segments(env, monkeypatch, st):
    """A22: the query segment is not stored; A16: a middle segment missing (or partial) is stored at last prefill.
    st: the 2a copy path writes each stored token's K/V row from its paged slot (False: LMCache's batched_from_gpu)."""
    monkeypatch.setenv("BLEND_2A_ST", "1")  # part st is opt-in (blend/fix2a.py enabled)
    if not st:
        monkeypatch.setenv("BLEND_2A_OFF", "st")
    eng, ids, spans, gc = env["eng"], env["ids"], env["spans"], env["gc"]
    put_segment(env, 0)
    put_segment(env, 1)
    put_segment(env, 2, layers=[0])
    seen = {}

    def from_gpu(objs, starts, ends, **kw):
        seen.update(starts=starts, ends=ends, slots=kw["slot_mapping"])
        for l in range(NL):
            for o in objs[l]:
                o.tensor.fill_(100 + l)
            yield
        yield

    gc.batched_from_gpu = from_gpu
    torch.manual_seed(0)
    BS = 4
    kvc = [torch.randn(len(ids) // BS + 2, BS, 1, 2 * D) for _ in range(NL)]
    slots = torch.randperm((len(ids) // BS + 2) * BS)[:len(ids)]
    g = F2.store_layer(eng, ids, None, slot_mapping=slots, kvcaches=kvc, req_id="A")
    for _ in range(NL + 1):
        next(g)
    with pytest.raises(StopIteration):
        next(g)
    if st:
        for j in (2, 3):
            s0, e0 = spans[j]
            key = next(k for a, z, k in F2.segments(eng, ids) if a == s0)
            for l in range(NL):
                if (j, l) == (2, 0):  # stored before the request: put keeps the existing object
                    continue
                o = env["backend"].hot_cache[key[l]]
                rows = kvc[l][slots[s0:e0] // BS, slots[s0:e0] % BS, 0]
                assert torch.equal(o.tensor[0], rows[:, :D]) and torch.equal(o.tensor[1], rows[:, D:])
                assert torch.equal(o.metadata.cached_positions, torch.arange(s0, e0))
    else:
        assert seen["starts"] == [spans[2][0], spans[3][0]] and seen["ends"] == [spans[2][1], spans[3][1]]
        assert len(seen["slots"]) == F2.context_end(env["db"], ids)
    assert F2.STORED.pop("A") == {"segments": 2, "tokens": sum(spans[j][1] - spans[j][0] for j in (2, 3))}
    ctx = ids[:F2.context_end(env["db"], ids)]
    assert F2.lookup(eng, ctx) == spans[3][1]                # every context segment now complete
    assert F2.lookup(eng, ids) == spans[3][1]                    # the query segment itself was never stored


@dataclass
class Tracker:
    req_id: str
    prompt_len: int
    token_ids: list
    allocated_block_ids: list
    skip_save: bool = False
    request_configs: dict = None
    disagg_spec: object = None


@dataclass
class Meta:
    req_id: str
    token_ids: list
    slot_mapping: torch.Tensor
    is_last_prefill: bool = False
    save_spec: object = None
    load_spec: object = None
    disagg_spec: object = None
    request_configs: dict = None


@dataclass
class Save:
    skip_leading_tokens: int
    can_save: bool


def test_req_meta_saves_once_at_last_prefill():
    """A17: a chunked prefill (300 + 300 tokens) loads with every computed token and saves the full prompt once."""
    t = Tracker("A", 600, list(range(300)), [0, 1, 2, 3, 4])   # block size 64: 320 slots
    m = F2.make_req_meta(t, 64, load_spec="L", ReqMeta=Meta, SaveSpec=Save)
    assert len(m.token_ids) == 300 and not m.save_spec.can_save and m.load_spec == "L"
    assert torch.equal(m.slot_mapping, torch.arange(300))
    t.token_ids += list(range(300, 600))
    t.allocated_block_ids += [7, 8, 9, 10, 11]
    m = F2.make_req_meta(t, 64, load_spec=None, ReqMeta=Meta, SaveSpec=Save)
    assert m.save_spec.can_save and m.save_spec.skip_leading_tokens == 0 and len(m.token_ids) == 600
    assert m.slot_mapping[320].item() == 7 * 64
    t.token_ids.append(1)                                      # decode step
    assert F2.make_req_meta(t, 64, load_spec=None, ReqMeta=Meta, SaveSpec=Save) is None


@pytest.fixture
def disk_env(env, tmp_path):
    """env plus a real LMCache LocalDiskBackend (write-through tier behind the CPU store, as in a CPU + disk run)."""
    import asyncio
    import time
    from lmcache.v1.config import LMCacheEngineConfig
    from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    cfg = LMCacheEngineConfig.from_defaults(chunk_size=256, local_cpu=True, local_disk=str(tmp_path),
                                            max_local_disk_size=1, lmcache_instance_id="test_fix2a_disk")
    disk = LocalDiskBackend(cfg, loop, env["backend"], dst_device="cpu")
    env["eng"].storage_manager.storage_backends["LocalDiskBackend"] = disk

    def flush(n):
        t = time.time()
        while len(disk.dict) < n and time.time() - t < 10:
            time.sleep(0.01)
        assert len(disk.dict) == n

    yield dict(env, disk=disk, flush=flush)
    disk.close()
    loop.call_soon_threadsafe(loop.stop)


def seg_keys(env, j):
    return next(k for a, z, k in F2.segments(env["eng"], env["ids"]) if a == env["spans"][j][0])


@pytest.mark.parametrize("lazy", [False, True])
def test_disk_tier_lookup_plan_and_pins(disk_env, monkeypatch, lazy):
    """Part disk: a segment wholly or partly evicted from the CPU tier is still a hit, its layers are read from disk
    (right values, CPU tier refilled), pins on both tiers are balanced, a vanished file makes the segment a miss."""
    env = disk_env
    if not lazy:
        monkeypatch.setenv("BLEND_2A_OFF", "lazy")
    eng, ids, spans, b, disk = env["eng"], env["ids"], env["spans"], env["backend"], env["disk"]
    objs = {j: put_segment(env, j) for j in range(4)}
    for j in range(4):
        for k, o in zip(seg_keys(env, j), objs[j]):
            disk.submit_put_task(k, o)
    env["flush"](4 * NL)
    for k in seg_keys(env, 1) + seg_keys(env, 2)[:2] + seg_keys(env, 3):  # whole 1 and 3, layers 0-1 of 2
        b.hot_cache.pop(k).ref_count_down()
    ctx = ids[:spans[3][1]]
    assert F2.lookup(eng, ctx, lookup_id="A", pin=True) == spans[3][1]
    assert F2.LOOKUP.pop("A")["hit_segments"] == 4
    if not lazy:
        os.remove(disk.dict[seg_keys(env, 3)[1]].path)  # file of segment 3, layer 1 lost after the lookup
    p = F2.plan_request(eng, "A", ctx, torch.arange(len(ctx)))
    if lazy:  # every stored segment is planned as a hit; nothing waited for yet
        assert [s for s, _, _ in p.hits] == [spans[j][0] for j in range(4)] and p.forced == []
        assert p.disk_objs == 2 * NL + 2  # segment 1 and 3 whole, layers 0-1 of segment 2
        F2.release([p])
        eng.lookup_unpin("A")
        assert all(b.contains(k) for j in (1, 2, 3) for k in seg_keys(env, j))  # whole again in the CPU tier
        return
    assert [s for s, _, _ in p.hits] == [spans[j][0] for j in range(3)]
    assert p.forced == list(range(*spans[3]))
    assert p.disk_objs == NL + 2 and p.disk_bytes > 0  # segment 1 whole, layers 0-1 of 2; 3 lost a file: miss
    got = dict((s, o) for s, _, o in p.hits)
    for j in (1, 2):
        for l, o in enumerate(got[spans[j][0]]):
            assert torch.allclose(o.tensor, torch.full_like(o.tensor, j + l / 10))
    F2.release([p])  # writes the disk-read layers back
    assert all(b.contains(k) for j in (1, 2) for k in seg_keys(env, j))  # whole chunks back in the CPU tier
    assert not any(b.contains(k) for k in seg_keys(env, 3))
    eng.lookup_unpin("A")
    pins = [disk.dict[k].pin_count for j in range(4) for k in seg_keys(env, j) if k in disk.dict]
    assert pins and set(pins) == {0}
    assert counts(objs[0]) == [(0, 1)] * NL


def test_disk_tier_store_skips_split_segment(disk_env):
    """A segment whose layers are split over CPU and disk counts as stored (no duplicate store)."""
    env = disk_env
    b, disk = env["backend"], env["disk"]
    objs = put_segment(env, 0)
    for k, o in zip(seg_keys(env, 0), objs):
        disk.submit_put_task(k, o)
    env["flush"](NL)
    b.hot_cache.pop(seg_keys(env, 0)[-1]).ref_count_down()  # CPU keeps layers 0..NL-2, the last one only on disk
    n_hit, mapping = env["eng"].storage_manager.batched_contains(seg_keys(env, 0), None, False)
    assert n_hit == NL and len(mapping) == 2
    keys = [k for _, _, ks in F2.segments(env["eng"], env["ids"][:env["spans"][0][1]]) for k in ks]
    assert F2.lookup(env["eng"], env["ids"][:env["spans"][0][1]], lookup_id="S", pin=True) == env["spans"][0][1]
    env["eng"].lookup_unpin("S")
    assert disk.dict[keys[-1]].pin_count == 0 and objs[0].metadata.pin_count == 0


def test_disk_put_evicts_lru_without_full_scan(disk_env, monkeypatch):
    """disk_submit_put_task: a full disk evicts its oldest unpinned entries (never pinned ones) and never sums the
    whole dict (LMC's O(N) pre-check, local_disk_backend.py:386-401)."""
    env = disk_env
    disk = env["disk"]
    monkeypatch.setattr(type(disk), "submit_put_task", F2.disk_submit_put_task)
    objs = {j: put_segment(env, j) for j in range(4)}
    # the ad hoc allocator of the fixture reports physical size 0; the real one reports the aligned byte size
    monkeypatch.setattr(type(objs[0][0]), "get_physical_size", lambda o: o.tensor.numel() * o.tensor.element_size())
    size = {j: sum(o.get_physical_size() for o in objs[j]) for j in range(4)}
    disk.max_cache_size = max(size[0] + size[1], size[1] + size[2])  # segment 2 fits only once segment 0 is gone
    for j in (0, 1):
        for k, o in zip(seg_keys(env, j), objs[j]):
            disk.submit_put_task(k, o)
    env["flush"](2 * NL)
    for k in seg_keys(env, 1):
        disk.dict[k].pin()

    class NoScan(OrderedDict):
        def values(self):
            raise AssertionError("full scan of the disk dict")

    disk.dict = NoScan(disk.dict)
    for k, o in zip(seg_keys(env, 2), objs[2]):
        disk.submit_put_task(k, o)
    time.sleep(0.5)
    assert all(k in disk.dict for k in seg_keys(env, 1))       # pinned: kept
    assert not any(k in disk.dict for k in seg_keys(env, 0))   # oldest unpinned: evicted
    assert all(k in disk.dict for k in seg_keys(env, 2))
    assert disk.current_cache_size <= disk.max_cache_size
    for k in seg_keys(env, 1):
        disk.dict[k].unpin()


def test_lazy_waits_per_layer_and_fails_loudly(disk_env, monkeypatch):
    """Part lazy: layer l is waited for only when touched; a read failing after planning stops the run (I1)."""
    import concurrent.futures as cf
    env = disk_env
    eng, ids, spans, b, disk = env["eng"], env["ids"], env["spans"], env["backend"], env["disk"]
    objs = put_segment(env, 0)
    for k, o in zip(seg_keys(env, 0), objs):
        disk.submit_put_task(k, o)
    env["flush"](NL)
    for k in seg_keys(env, 0):
        b.hot_cache.pop(k).ref_count_down()
    gate = threading.Event()
    real = F2._read_layer

    def slow(disk_, key, o, m):  # layer 0 at once, the others only after the gate opens
        if key != seg_keys(env, 0)[0]:
            gate.wait(5)
        return real(disk_, key, o, m)

    monkeypatch.setattr(F2, "_read_layer", slow)
    ctx = ids[:spans[0][1]]
    assert F2.lookup(eng, ctx, lookup_id="L", pin=True) == spans[0][1]
    p = F2.plan_request(eng, "L", ctx, torch.arange(len(ctx)))
    lz = p.hits[0][2]
    assert not lz.futs  # nothing submitted before the step flushes (or a layer is touched)
    F2.flush_reads()
    assert torch.allclose(lz[0].tensor, torch.full_like(lz[0].tensor, 0.0))  # did not wait for layers 1..
    assert not lz.futs[1].done()
    gate.set()
    assert torch.allclose(lz[NL - 1].tensor, torch.full_like(lz[NL - 1].tensor, (NL - 1) / 10))
    F2.release([p])
    eng.lookup_unpin("L")
    bad = cf.Future()
    bad.set_result(False)
    lz2 = F2.LazyLayers([None], [0], None, disk, ["k"])
    lz2.futs[0] = bad
    monkeypatch.setattr(F2, "fail", lambda inv, msg: (_ for _ in ()).throw(RuntimeError(inv)))
    with pytest.raises(RuntimeError, match="I1"):
        lz2[0]


def test_flush_reads_layer_major_across_requests(monkeypatch):
    """Reads planned for two requests are submitted layer 0 of both, then layer 1 of both, ..."""
    order = []

    class Pool:
        def submit(self, fn, disk, key, o, m):
            order.append(key)
            f = __import__("concurrent.futures").futures.Future()
            f.set_result(True)
            return f

    monkeypatch.setattr(F2, "_pool", lambda: Pool())
    a = F2.LazyLayers([None] * 3, [0, 1, 2], None, None, ["a0", "a1", "a2"])
    b = F2.LazyLayers([None] * 3, [0, 1, 2], None, None, ["b0", "b1", "b2"])
    F2._pending_reads.extend((l, a, None, f"a{l}", None, None) for l in range(3))
    F2._pending_reads.extend((l, b, None, f"b{l}", None, None) for l in range(3))
    F2.flush_reads()
    assert order == ["a0", "b0", "a1", "b1", "a2", "b2"] and not F2._pending_reads
