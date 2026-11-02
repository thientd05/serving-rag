"""Phase 2a: fixes of LMCache v0.5.6 in-process CacheBlend + structural changes without custom kernels (PLAN.md §2a.1).

Enabled by blend.patch.apply() when BLEND_2A=1 (bench/quality.py --b2a, bench/serve2a.py). Parts can be switched
off one by one with BLEND_2A_OFF=<comma list of part names>; off = the LMCache v0.5.6 behaviour (+ blend/patch.py).
Sources: LMCache v0.5.6 @ 3e11e10 ("LMC"), vLLM v0.31.0 @ db9527a, both in third_party/.

Parts (names for BLEND_2A_OFF):
  seg    A14 + A5 + A18 + A19 + A20: segment-wise lookup and load.
         - lookup: every segment is checked on its own (LMC v1/cache_engine.py:1219-1243 returns at the first miss);
           it returns the end of the last fully hit segment. A segment hit on only some layers releases the pins it
           just took (A19, LMC :1227-1243 kept them, never unpinned).
         - load: LMCache's retrieve_layer stops at the first miss too (LMC :1082). Here every segment of the loaded
           range [0, L) is looked up again, all 48 layer objects are taken with a reference (get_blocking) before any
           copy: a segment with a missing layer is a miss instead of a KeyError (A20, LMC local_cpu_backend.py:234).
           Lookup pins are left alone; only the request cleanup releases them (A18: LMC retrieve_layer unpinned every
           pinned object it loaded, cache_engine.py:1139-1141, then wait_for_save unpinned again -> "Double unpin").
         - recompute: tokens of a missed segment have no KV (LMC zero-fills gaps, gpu_connectors.py:915-917, A5).
           They are always recomputed: their first layers get fresh KV and they join the top-r set at the check layer
           on top of the r budget, which counts the other tokens (int(r * n_other), as LMC blender.py:98 with no miss).
  query  A10b + A22: the query segment (last of >= 2 segments) is never looked up nor stored. In blend mode the
         scheduler's lookup client sends raw tokens and the server looks them up with the engine's token DB
         (LMC v1/lookup_client/lmcache_lookup_client.py:102-135, 250-260), so patch.py item 6 (client DB only) had
         no effect: it is cut in the client before sending; the store cuts it too.
  store  A16 + A17: the KV of a request is stored once, at its last prefill step, for every context segment not yet
         in the store (all 48 layers checked, LMC store_layer checks layer 0 only, cache_engine.py:697-700).
         LMCache started saving at num_saved_tokens = lmcache_cached_tokens (vllm_v1_adapter.py:193,247), so a
         recomputed middle segment was never stored (A16), and a non-final chunked-prefill step saved a
         256-aligned prefix whose last segment was cut and hashed wrong (vllm_v1_adapter.py:337,351-355, A17).
  b6     blend of all loading requests of an engine step together (one layer loop; varlen attention per request;
         MoE etc. on the concatenated rows), instead of one request after the other (LMC vllm_v1_adapter.py:820-873).
         Rows per layer call are capped at BLEND_ROWS (default 8192 = max_num_batched_tokens, logs/pcie.log:31, the
         size vLLM profiles its activation memory for). Off: same code, one request per call.
  b1     loading controller [CacheBlend §5]: KV of layer l+1 is copied host->device and RoPE-fixed on a side stream
         while layer l computes, ordered by events; no torch.cuda.synchronize() per layer (LMC gpu_connectors.py:898,
         B1/B2). Off: copies on the compute stream.
  st     (added 2026-10-18 after the Fig. 14 nsys; opt-in with BLEND_2A_ST=1) the store's device -> host copies
         without LMCache's shim and per-layer synchronize(), one host wait per request (store_copies).
         Off: LMCache batched_from_gpu.
BLEND_SYNC_DEBUG=1: torch.cuda.set_sync_debug_mode("warn") inside the blend and store windows, and every distinct
synchronizing PyTorch call site is printed once with its Python stack ("SYNCDEBUG"), to locate the host syncs nsys
still counts (B13s).
  B13s (always): no host synchronization inside the blend: every index (positions, gaps, missed tokens, slots,
         cu_seqlens) is built on the host and copied once; top-k sizes are host integers; no boolean indexing
         (LMC kv_transfer shim and gap mask did ~146 device->host syncs per request, reports/bottlenecks.md §1).
  B12 (always): the RoPE cos/sin table lives on the GPU (patch.py item 9 forced on).
Also always: the last layer's attention output and MLP are not computed (only its KV is kept; LMC computes them and
drops them, models/base.py:96 TODO); the blend runs with forward_context.is_padding cleared (patch.py item 5).

Unchanged LMCache semantics (so the numbers compare with phase 1): K deviation after RoPE at check layer 1, r of the
tokens, bottom-right aligned causal attention of the selected rows (flash_attn_varlen causal=True, A4), old KV for
the unselected rows also at the check layer, separators zero-filled and not forced, layer 0 keeps the loaded KV of
hit tokens. A23 (KV of a chunk stored in the context of the first request using it) is kept, by choice.

Per-request numbers for the drivers (M2) go to STATS[req_id]; invariant failures call fail() -> exit code 3
(bench/guard.py, PLAN.md §2a.2).
"""
import os
import sys
import time
from dataclasses import dataclass, field

import torch

PARTS = ("seg", "query", "store", "b6", "b1", "st", "lazy")  # lazy: disk reads overlapped with the blend (part disk)
STATS = {}     # internal vLLM request id -> per-request numbers of the blend (M2)
LOOKUP = {}    # lookup id (= request id) -> numbers of the scheduler-side lookup
STORED = {}    # request id -> {"segments": n, "tokens": n} stored at its last prefill
COUNT = {"blend_calls": 0, "blend_requests": 0}


def enabled(part):
    off = {x.strip() for x in os.environ.get("BLEND_2A_OFF", "").split(",") if x.strip()}
    assert not off - set(PARTS), f"unknown BLEND_2A_OFF parts {off - set(PARTS)}"
    if part == "st" and os.environ.get("BLEND_2A_ST") != "1":  # opt-in until measured (added mid-run, 2026-10-18)
        return False
    return os.environ.get("BLEND_2A") == "1" and part not in off


def fail(inv, msg):
    """Invariant broken (PLAN.md §2a.2): say so on stdout and stop the process with code 3 (no retry, infra/job.sh)."""
    print(f"GUARD {inv}: {msg}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(3)


def pop_stats(table, ext_id):
    """Entry of an engine request by the id the driver gave (vLLM appends '-<8 hex>' internally,
    vllm/v1/engine/input_processor.py:330-338)."""
    for k in list(table):
        if k == ext_id or k.startswith(f"{ext_id}-"):
            return table.pop(k)
    return None


# ------------------------------------------------------------------------------------------------ segments
def sep_starts(db, tokens):
    """Start positions of the separator in `tokens` (same matching as LMC SegmentTokenDatabase, token_database.py:470-490)."""
    t = torch.as_tensor(list(tokens) if not torch.is_tensor(tokens) else tokens, dtype=torch.long).cpu()
    n = db.sep_len
    if n == 0 or len(t) < n:
        return []
    return (t.unfold(0, n, 1) == db.sep_tokens).all(dim=1).nonzero(as_tuple=True)[0].tolist()


def context_end(db, tokens):
    """End of the reusable context: the start of the last separator (the query segment follows it). A prompt with a
    single segment (a chunk stored on its own, bench/quality.py) is all context."""
    s = sep_starts(db, tokens)
    return s[-1] if s else len(tokens)


def segments(engine, tokens):
    """(start, end, per-layer keys) of every segment, LMCache's own split and hashing."""
    return [(s, e, key.split_layers(engine.num_layers))
            for s, e, key in engine.token_database.process_tokens(tokens=tokens) if e > s]


# ------------------------------------------------------------------------------------------------ lookup (A14, A19)
def lookup(engine, tokens, lookup_id=None, pin=False, search_range=None, request_configs=None):
    """Segment-wise version of LMCacheEngine.lookup for layerwise blending (token path)."""
    if not engine.is_healthy():
        return 0
    sm = engine.storage_manager
    st = engine.stats_monitor.on_lookup_request(len(tokens))
    search_range = engine.retrieve_locations if search_range is None else search_range
    res = hit_tok = hit_seg = nseg = 0
    try:
        for s, e, keys in segments(engine, tokens):
            nseg += 1
            n_hit, mapping = sm.batched_contains(keys, search_range, pin)
            if n_hit == engine.num_layers:  # with a disk tier the layers may be split over CPU and disk (part disk)
                if pin:
                    assert lookup_id is not None, "lookup_id is required when pin is True"
                    for loc, ks in mapping.items():
                        engine.lookup_pins[lookup_id][loc].extend(ks)
                res, hit_tok, hit_seg = e, hit_tok + e - s, hit_seg + 1
            elif pin:  # A19: a partial hit pinned some layers; release exactly those
                for loc, ks in mapping.items():
                    sm.batched_unpin(ks, [loc])
        return res
    finally:
        engine.stats_monitor.on_lookup_finished(st, res)
        if pin:
            sm.touch_cache()
        if lookup_id is not None:
            LOOKUP[lookup_id] = {"end": res, "hit_tokens": hit_tok, "hit_segments": hit_seg, "segments": nseg,
                                 "tokens": len(tokens)}


# ------------------------------------------------------------------------------------------------ store (A16, A17, A22)
def store_layer(engine, tokens, mask=None, **kwargs):
    """Layerwise store of every context segment of `tokens` that is not fully in the store (generator with the
    contract of LMCacheEngine.store_layer: one yield per layer, then a final one, LMC cache_engine.py:604-797)."""
    assert mask is None or bool(mask.all()), "2a store saves whole prompts (save_spec.skip_leading_tokens = 0)"
    sm, gc = engine.storage_manager, engine.gpu_connector
    cut = context_end(engine.token_database, tokens) if enabled("query") else len(tokens)
    tokens = tokens[:cut]
    kwargs["slot_mapping"] = kwargs["slot_mapping"][:cut]
    starts, ends, keys, objs = [], [], [], []
    for s, e, ks in segments(engine, tokens) if cut else []:
        n_hit, _ = sm.batched_contains(ks, engine.retrieve_locations, False)
        if n_hit == engine.num_layers:
            continue
        mo = sm.batched_allocate(gc.get_shape(e - s), engine.metadata.kv_dtype, batch_size=engine.num_layers,
                                 fmt=engine.fmt, busy_loop=False)
        if mo is None:  # store full of pinned objects: LMCache gives up the same way (cache_engine.py:714-719)
            print("[fix2a] store: CPU store under pressure, segment not stored", flush=True)
            break
        starts.append(s)
        ends.append(e)
        keys.append(ks)
        objs.append(mo)
    rid = kwargs.get("req_id")
    if rid is not None:
        STORED[rid] = {"segments": len(keys), "tokens": sum(e - s for s, e in zip(starts, ends))}
    if not keys:
        for _ in range(engine.num_layers):
            yield
        yield
        return
    objs = [list(row) for row in zip(*objs)]  # layer-major, as LMC :755-756
    keys = [list(row) for row in zip(*keys)]
    if enabled("st"):
        yield from store_copies(engine, keys, objs, starts, ends, kwargs["kvcaches"], kwargs["slot_mapping"])
        return
    gen = gc.batched_from_gpu(objs, starts, ends, **kwargs)
    next(gen)
    for layer in range(engine.num_layers):
        yield
        next(gen)
        sm.batched_put(keys[layer], objs[layer], location=engine.store_location)
    yield


_store_streams = {}


def store_copies(engine, keys, objs, starts, ends, kvcaches, slot_mapping):
    """Part st: device -> host copies of the stored segments without LMCache's per-layer synchronization and shim.

    LMCache's layerwise store (VLLMBufferLayerwiseGPUConnector.batched_from_gpu, LMC gpu_connectors.py:963-1076) runs
    the A7 PyTorch shim (boolean index on the slots: a device -> host sync) and store_stream.synchronize() after every
    layer: nsys under load (2026-10-18, results/nsys/g6_blend_load_*) gives ~366 ms of save_kv_layer per request for
    ~190 MB, against ~7 ms at the measured 26 GB/s. Here the slot rows are gathered once per layer on a side stream
    that waits for the compute stream (event), copied into the pinned LMCache objects with non_blocking, and the host
    waits once, at the request's last save step (wait_for_save), before the objects are put. Same contract as
    store_layer: one yield per layer, then a final one."""
    from lmcache.v1.gpu_connector.kv_format.contiguity import attempt_permute_to_contiguous_view
    kvc = attempt_permute_to_contiguous_view(list(kvcaches))
    dev = kvc[0].device
    bs, hs = kvc[0].shape[1], kvc[0].shape[3] // 2
    stg = Stage(dev)
    i_rows = stg.add(i for s, e in zip(starts, ends) for i in range(s, e))
    rows = stg.upload()[i_rows]
    slots = slot_mapping[rows].long()
    blk, off = slots // bs, slots % bs
    cuda = dev.type == "cuda"
    if cuda:
        stream = _store_streams.setdefault(dev, torch.cuda.Stream(device=dev))
        stream.wait_stream(torch.cuda.current_stream(dev))  # the indices above come from the compute stream
    for j, (s, e) in enumerate(zip(starts, ends)):
        pos = torch.arange(s, e, device=dev, dtype=torch.int64)  # positions at store time, as LMC :1017-1022
        for layer_objs in objs:
            layer_objs[j].metadata.cached_positions = pos
    seg = cumsum0([e - s for s, e in zip(starts, ends)])
    dbg = cuda and os.environ.get("BLEND_SYNC_DEBUG") == "1"
    for layer in range(engine.num_layers):
        if dbg:
            torch.cuda.set_sync_debug_mode("warn")
        ctx = torch.cuda.stream(stream) if cuda else _null()
        if cuda:
            stream.wait_stream(torch.cuda.current_stream(dev))  # this layer's KV has just been written
        with ctx:
            x = kvc[layer][blk, off]  # [T, NH, 2*HS]
            for j, o in enumerate(objs[layer]):
                t = o.tensor
                t[0].copy_(x[seg[j]:seg[j + 1], :, :hs].reshape(t.shape[1], -1), non_blocking=cuda)
                t[1].copy_(x[seg[j]:seg[j + 1], :, hs:].reshape(t.shape[1], -1), non_blocking=cuda)
        if dbg:
            torch.cuda.set_sync_debug_mode(0)
        yield
    if cuda:
        stream.synchronize()
    for layer in range(engine.num_layers):
        engine.storage_manager.batched_put(keys[layer], objs[layer], location=engine.store_location)
    yield


def make_req_meta(tracker, block_size, load_spec, ReqMeta, SaveSpec, save_decode_cache=False):
    """ReqMeta.from_request_tracker for 2a (vllm_v1_adapter.py:292-435): the token ids / slots of every computed prompt
    token (loading needs [0, lmcache_cached_tokens) whole, A17), and one save of the full prompt at the last prefill."""
    n = min(len(tracker.token_ids), tracker.prompt_len)
    last = len(tracker.token_ids) >= tracker.prompt_len
    skip = (tracker.skip_save or (tracker.request_configs or {}).get("lmcache.skip_save", False)
            or getattr(tracker, "b2a_saved", False))
    save = last and not skip and tracker.disagg_spec is None
    if save:
        tracker.b2a_saved = True
    if not save and load_spec is None:
        return None
    blocks = torch.tensor(tracker.allocated_block_ids, dtype=torch.long)
    assert n <= len(blocks) * block_size, f"{tracker.req_id}: {n} tokens > {len(blocks)} blocks of {block_size}"
    slots = (torch.arange(block_size, dtype=torch.long)[None, :] + blocks[:, None] * block_size).flatten()[:n]
    return ReqMeta(req_id=tracker.req_id, token_ids=list(tracker.token_ids[:n]), slot_mapping=slots,
                   is_last_prefill=last, save_spec=SaveSpec(0, save), load_spec=load_spec,
                   disagg_spec=tracker.disagg_spec, request_configs=tracker.request_configs)


# ------------------------------------------------------------------------------------------------ load plan
@dataclass
class Plan:
    """One request to blend: its context tokens [0, n) = [0, lmcache_cached_tokens)."""
    req_id: str
    ids: list
    slots: torch.Tensor                       # CPU long [n], vLLM slot of every token
    hits: list = field(default_factory=list)  # (start, end, [memory obj per layer]) of loaded segments
    forced: list = field(default_factory=list)  # positions of missed segments (recomputed at every layer)
    gaps: list = field(default_factory=list)    # positions without loaded KV (separators + missed segments)
    disk_objs: int = 0                          # layer objects read from the disk tier (part disk)
    disk_bytes: int = 0
    disk_s: float = 0.0                         # host time blocked on disk reads (sync: all of it; lazy: waits)
    disk_back: list = field(default_factory=list)  # (cpu backend, keys, LazyLayers) written back at release

    @property
    def n(self):
        return len(self.ids)

    def budget(self, r):
        """Rows recomputed after the check layer: missed tokens + int(r * other tokens) (at least 1, LMC blender.py:98)."""
        return min(self.n, len(self.forced) + max(int((self.n - len(self.forced)) * r), 1))


_disk_pool = []


class LazyLayers:
    """Memory objects of one segment, one per layer; the layers in `read` come from disk reads still in flight.
    lz[l] waits only for layer l (PagedLoader touches objs[l] when it loads layer l, one layer ahead of the compute
    with b1), so the disk reads overlap the blend of the earlier layers: the loading controller of CacheBlend §5 for
    the storage tier. A read that fails after planning cannot turn into a miss any more: invariant I1 stops the run
    (the lookup pinned these keys on disk, local_disk_backend.py:226-235, so eviction cannot remove them)."""

    def __init__(self, objs, read, plan, disk, keys, wait=True):
        self.objs, self.read, self.plan, self.disk, self.keys = objs, read, plan, disk, keys
        self.futs = {}                               # layer -> future, set by flush_reads
        self.wait = set(read) if wait else set()     # layers read from disk and not waited for yet

    def __len__(self):
        return len(self.objs)

    def __contains__(self, x):
        return False  # planned as a hit: no layer is None (plan_request tests `None not in got`)

    def __getitem__(self, l):
        if l in self.wait:
            if l not in self.futs:
                flush_reads()
            t0 = time.perf_counter()
            ok = self.futs.pop(l).result()
            if self.plan is not None:
                self.plan.disk_s += time.perf_counter() - t0
            self.wait.discard(l)
            if not ok:
                fail("I1", f"disk read of layer {l} failed after planning ({self.keys[l]})")
        return self.objs[l]

    def __iter__(self):
        return (self[l] for l in range(len(self.objs)))


def _pool():
    if not _disk_pool:
        from concurrent.futures import ThreadPoolExecutor
        _disk_pool.append(ThreadPoolExecutor(int(os.environ.get("BLEND_DISK_THREADS", "16")), "fix2a-disk"))
    return _disk_pool[0]


_pending_reads = []  # (layer, LazyLayers, disk, key, obj, meta) planned in this engine step, not yet submitted


def flush_reads():
    """Submit the planned disk reads of every request of the step layer-major: with B6 one blend batch needs layer l
    of all its requests before layer l + 1 of any, so per-request order would make request 2 wait for all 48 layers
    of request 1 (~68 ms per MuSiQue request on 56524703) before its layer 0."""
    pool = _pool()
    _pending_reads.sort(key=lambda j: j[0])  # stable: request order kept within a layer
    for l, lz, disk, key, o, m in _pending_reads:
        lz.futs[l] = pool.submit(_read_layer, disk, key, o, m)
    _pending_reads.clear()


def _read_layer(disk, key, o, m):
    disk.read_file(key, o.byte_array, m.path)
    with disk.disk_lock:
        ok = key in disk.dict  # read_file drops the key when the file is gone (local_disk_backend.py:820-824)
        if ok:
            disk.cache_policy.update_on_hit(key, disk.dict)
    o.metadata.cached_positions = m.cached_positions
    return ok


def get_objects(sm, key_lists, p=None):
    """A referenced memory object (or None) for every key of every segment. Without a disk tier: StorageManager.get.
    With LocalDiskBackend (part disk): layers in the CPU tier are taken from there; the other layers of a segment
    are read from disk into one batched_allocate of the CPU tier, in layer order over a thread pool, and written back
    at release, so the chunk is whole again in the CPU tier. Whole chunks matter: LocalCPUBackend.batched_allocate
    evicts a chunk only when every layer of it is there and evictable (local_cpu_backend.py:812-831); single-object
    allocations evict single layers (:697-708) and leave partial chunks that block eviction for good (smoke 2d #2 on
    56524703: 88 of 100 requests could not store). LMCache's own StorageManager.get reads one file at a time
    (storage_manager.py:437-459, 0.77 GB/s measured vs 5.6 GB/s with 16 threads). Part lazy (default): the reads
    are waited for per layer while blending (LazyLayers); BLEND_2A_OFF=lazy waits for all of them here (2d runs)."""
    disk = sm.storage_backends.get("LocalDiskBackend")
    if disk is None:
        return [[sm.get(k) for k in ks] for ks in key_lists]
    cpu = sm.storage_backends["LocalCPUBackend"]
    out = [[cpu.get_blocking(k) for k in ks] for ks in key_lists]
    todo = [i for i, row in enumerate(out) if None in row]
    if not todo:
        return out
    t0 = time.perf_counter()
    segs = []  # (i, objs, missing layers, metas)
    for i in todo:
        row, keys = out[i], key_lists[i]
        miss = [l for l, o in enumerate(row) if o is None]
        with disk.disk_lock:
            metas = {l: disk.dict.get(keys[l]) for l in miss}
        alloc = None
        if None not in metas.values():
            m = metas[miss[0]]
            alloc = cpu.batched_allocate(m.shape, m.dtype, batch_size=len(row), fmt=m.fmt, busy_loop=False)
        if alloc is None:  # not on disk either, or no CPU memory now: the segment is a miss
            for o in row:
                if o is not None:
                    o.ref_count_down()
            out[i] = [None] * len(row)
            continue
        for l, o in enumerate(alloc):
            if l in metas:
                row[l] = o
            else:
                o.ref_count_down()  # this layer is in the CPU tier already
        segs.append((i, row, miss, metas))
    if not segs:
        return out
    lazy = enabled("lazy")
    lzs = {i: LazyLayers(row, miss, p, disk, key_lists[i], wait=lazy) for i, row, miss, metas in segs}
    for i, row, miss, metas in segs:
        _pending_reads.extend((l, lzs[i], disk, key_lists[i][l], row[l], metas[l]) for l in miss)
    if not lazy:  # sync (BLEND_2A_OFF=lazy, as in the 2d runs): submit and wait now
        flush_reads()
    for i, row, miss, metas in segs:
        lz = lzs[i]
        if not lazy and not all([lz.futs.pop(l).result() for l in miss]):  # sync: a lost file is still a miss
            for o in row:
                o.ref_count_down()
            out[i] = [None] * len(row)
            continue
        out[i] = lz
        if p is not None:
            p.disk_objs += len(miss)
            p.disk_bytes += sum(len(row[l].byte_array) for l in miss)
            p.disk_back.append((cpu, key_lists[i], lz))
    if p is not None and not lazy:
        p.disk_s = time.perf_counter() - t0
    return out


def disk_submit_put_task(self, key, memory_obj, on_complete_callback=None):
    """LocalDiskBackend.submit_put_task without its O(N) pre-check (LMC local_disk_backend.py:386-401 sums the size of
    every evictable entry on each put once the disk is full: 1.9 ms per put at 20 k objects, 19.7 ms at 200 k, x ~288
    puts per request, all in the engine thread; smoke 2d on 56524703: TTFT p50 78 s). Eviction is the same LRU loop
    (:405-418); when no candidate is left the put is dropped as there (:409-413). Difference: a put that cannot fit
    may evict some entries before giving up (the pre-check avoided that)."""
    import asyncio
    with self.disk_lock:
        if key in self.dict:
            self.cache_policy.update_on_hit(key, self.dict)
            return None
    size = memory_obj.get_physical_size()
    ok = registered = False
    try:
        with self.disk_lock:
            if key in self.dict:
                self.cache_policy.update_on_hit(key, self.dict)
                return None
            if size > self.max_cache_size or not self.disk_worker.try_insert_put_task(key):
                return None
            registered = True
            while self.current_cache_size + size > self.max_cache_size:
                ev = self.cache_policy.get_evict_candidates(self.dict, num_candidates=1)
                if not ev:
                    print("[fix2a] disk store: no eviction candidate, segment layer not stored", flush=True)
                    return None
                for k in ev:
                    self.current_cache_size -= self.dict[k].size
                self.batched_remove(ev, force=False)
            self.current_cache_size += size
            self.cache_policy.update_on_put(key)
            ok = True
    finally:
        if registered and not ok:
            self.disk_worker.remove_put_task(key)
    memory_obj.ref_count_up()
    asyncio.run_coroutine_threadsafe(
        self.disk_worker.submit_task("put", self.async_save_bytes_to_disk, key=key, memory_obj=memory_obj,
                                     on_complete_callback=on_complete_callback), self.loop)


def plan_request(engine, req_id, ids, slots):
    """Take a reference on every layer object of every stored segment of ids (A20); the rest is forced (A5)."""
    sm = engine.storage_manager
    p = Plan(req_id, list(ids), slots)
    covered = torch.zeros(len(ids), dtype=torch.bool)
    segs = list(segments(engine, ids))
    for (s, e, keys), got in zip(segs, get_objects(sm, [keys for _, _, keys in segs], p)):
        if None not in got:
            p.hits.append((s, e, got))
            covered[s:e] = True
        else:
            for o in got:
                if o is not None:
                    o.ref_count_down()
            p.forced.extend(range(s, e))
    p.gaps = (~covered).nonzero(as_tuple=True)[0].tolist()
    return p


def release(plans):
    for p in plans:
        for cpu, keys, lz in p.disk_back:  # whole chunk complete in the CPU tier again (see get_objects)
            cpu.batched_submit_put_task([keys[l] for l in lz.read], [lz[l] for l in lz.read])
        p.disk_back = []
        for _, _, objs in p.hits:
            for o in objs:
                o.ref_count_down()
        p.hits = []


# ------------------------------------------------------------------------------------------------ blend core
def groups_by(sizes, cap):
    """Contiguous ranges [a, b) of requests whose sizes sum to <= cap (a single larger request gets its own range)."""
    out, a, tot = [], 0, 0
    for i, s in enumerate(sizes):
        if i > a and tot + s > cap:
            out.append((a, i))
            a, tot = i, 0
        tot += s
    out.append((a, len(sizes)))
    return out


class Stage:
    """Host-built int64 index arrays copied to the device in one non-blocking transfer (B13s)."""

    def __init__(self, device):
        self.device, self.parts = device, []

    def add(self, xs):
        self.parts.append(list(xs))
        return len(self.parts) - 1

    def upload(self):
        sizes = [len(x) for x in self.parts]
        flat = torch.tensor([v for x in self.parts for v in x] or [0], dtype=torch.long,
                            pin_memory=self.device.type == "cuda")
        dev = flat.to(self.device, non_blocking=True)
        out, a = [], 0
        for s in sizes:
            out.append(dev[a:a + s])
            a += s
        return out


def cumsum0(xs):
    out = [0]
    for x in xs:
        out.append(out[-1] + x)
    return out


def st_slice(st, a, b):
    return tuple(x[a:b] for x in st)


def st_cat(sts):
    return tuple(torch.cat([s[j] for s in sts]) for j in range(len(sts[0])))


def blend_rows(ops, src, plans, r, cl, attn, n_layers, rows_cap=8192, device=None):
    """Selective recompute of a batch of requests on their loaded KV (LMCache HKVD semantics, see module doc).

    ops     embed / qkv / post / index (blend/engine.py VllmQwen3Ops or RefOps)
    src     src.layer(l) -> (K, V) [T, Hkv, D], the loaded, RoPE-fixed, gap-zeroed KV of layer l for all requests
            (rows of request b at off[b]); src.done(l) after the rows of layer l are final (written to paged memory)
    attn    attn(q, k, v, cu_q, cu_k, max_q, max_k, l): causal varlen attention, bottom-right aligned per sequence
    Returns per-request stats (rows recomputed)."""
    device = device or ops_device(ops)
    n = [p.n for p in plans]
    off = cumsum0(n)
    kb = [p.budget(r) for p in plans]
    g1, g2 = groups_by(n, rows_cap), groups_by(kb, rows_cap)
    stg = Stage(device)
    ids_i = stg.add(t for p in plans for t in p.ids)
    pos_i = stg.add(i for p in plans for i in range(p.n))
    f_i = [stg.add(off[b] - off[a] + f for b in range(a, c) for f in plans[b].forced) for a, c in g1]
    cu1_i = [stg.add(cumsum0(n[a:c])) for a, c in g1]
    cuq_i = [stg.add(cumsum0(kb[a:c])) for a, c in g1]
    cu2q_i = [stg.add(cumsum0(kb[a:c])) for a, c in g2]
    cu2k_i = [stg.add(cumsum0(n[a:c])) for a, c in g2]
    dv = stg.upload()
    ids_all, pos_all = dv[ids_i], dv[pos_i]
    forced = [dv[i] if len(dv[i]) else None for i in f_i]
    cu1 = [dv[i].int() for i in cu1_i]
    cuq = [dv[i].int() for i in cuq_i]
    cu2q, cu2k = [dv[i].int() for i in cu2q_i], [dv[i].int() for i in cu2k_i]

    state = [ops.embed(ids_all[off[a]:off[c]]) for a, c in g1]
    per_req = [None] * len(plans)   # (state rows, local selected positions) per request after the check layer
    state2 = sel2 = pos2 = None
    for l in range(n_layers):
        K, V = src.layer(l)
        if l <= cl:
            for gi, (a, c) in enumerate(g1):
                A, B = off[a], off[c]
                q, k, v, res = ops.qkv(l, state[gi], pos_all[A:B])
                fl = forced[gi]
                if l < cl:
                    if fl is not None:  # A5: missed tokens get their fresh KV (LMCache leaves zeros)
                        K[A + fl], V[A + fl] = k[fl], v[fl]
                    m = max(n[a:c])
                    state[gi] = ops.post(l, res, attn(q, k, v, cu1[gi], cu1[gi], m, m, l))
                    continue
                d = ((k.float() - K[A:B].float()) ** 2).sum(dim=(1, 2))
                if fl is not None:
                    d.index_fill_(0, fl, float("inf"))  # no host scalar copy (B13s)
                sels = []
                for b in range(a, c):
                    x, y = off[b] - A, off[b + 1] - A
                    sels.append(torch.sort(torch.topk(d[x:y], kb[b]).indices).values + x)
                sel = torch.cat(sels)
                K[A + sel], V[A + sel] = k[sel], v[sel]
                o = attn(q[sel], K[A:B], V[A:B], cuq[gi], cu1[gi], max(kb[a:c]), max(n[a:c]), l)
                st = ops.post(l, res[sel], o)
                ko = cumsum0(kb[a:c])
                for j, b in enumerate(range(a, c)):
                    per_req[b] = (st_slice(st, ko[j], ko[j + 1]), sels[j] - (off[b] - A))
            if l == cl:
                state2 = [st_cat([per_req[b][0] for b in range(a, c)]) for a, c in g2]
                pos2 = [torch.cat([per_req[b][1] for b in range(a, c)]) for a, c in g2]
                sel2 = [torch.cat([per_req[b][1] + off[b] for b in range(a, c)]) for a, c in g2]
                state = per_req = None
        else:
            for gi, (a, c) in enumerate(g2):
                A, B = off[a], off[c]
                q, k, v, res = ops.qkv(l, state2[gi], pos2[gi])
                K[sel2[gi]], V[sel2[gi]] = k, v
                if l == n_layers - 1:  # only this layer's KV is used afterwards
                    continue
                o = attn(q, K[A:B], V[A:B], cu2q[gi], cu2k[gi], max(kb[a:c]), max(n[a:c]), l)
                state2[gi] = ops.post(l, res, o)
        src.done(l)
    return [{"recomputed": kb[b], "forced": len(plans[b].forced), "n": n[b]} for b in range(len(plans))]


def ops_device(ops):
    return next(ops.layers[0].parameters()).device


def ref_attn(q, k, v, cu_q, cu_k, mq, mk, l, scale):
    """CPU reference of flash_attn_varlen(causal=True): per sequence, row j of n_q sees keys <= j + n_k - n_q."""
    from blend.engine import attend
    outs = []
    cq, ck = cu_q.tolist(), cu_k.tolist()
    for i in range(len(cq) - 1):
        outs.append(attend(q[cq[i]:cq[i + 1]], None, k[ck[i]:ck[i + 1]], v[ck[i]:ck[i + 1]], "br", scale))
    return torch.cat(outs)


class DenseSource:
    """Test source: per request, per layer old (K, V) [n, Hkv, D] already at the right positions; gaps zero-filled
    like the loader; done(l) keeps a copy of the final rows of layer l."""

    def __init__(self, plans, old):
        self.plans, self.old, self.out = plans, old, {}
        self.cur = None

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


# ------------------------------------------------------------------------------------------------ GPU source
class PagedLoader:
    """Loads the stored KV of the planned requests layer by layer into two device buffers (ping-pong), fixes RoPE
    (LMCache's fused kernel, old -> new positions, LMC gpu_connectors.py:906-913), zero-fills gaps (:915-917), and on
    done(l) writes the rows into vLLM's paged layer [NB, BS, NH, 2*HS] (K = [..., :HS], V = [..., HS:],
    vllm/v1/kv_cache_layout.py:15-28). With overlap, copies and RoPE run on a side stream, one layer ahead (b1)."""

    def __init__(self, plans, kvcaches, rope, n_layers, nkv, hd, overlap):
        # vLLM 0.31 hands out a logical [NB, NH, BS, 2*HS] view whose physical order is [NB, BS, NH, 2*HS];
        # LMCache permutes it back by strides before any use (LMC gpu_connectors.py:137-145, kv_format/contiguity.py:43)
        from lmcache.v1.gpu_connector.kv_format.contiguity import attempt_permute_to_contiguous_view
        kvcaches = attempt_permute_to_contiguous_view(list(kvcaches))
        assert kvcaches[0].dim() == 4 and kvcaches[0].shape[2] == nkv and kvcaches[0].shape[3] == 2 * hd, \
            f"unexpected paged KV layer {tuple(kvcaches[0].shape)} stride {kvcaches[0].stride()}"
        dev = kvcaches[0].device
        self.kvc, self.rope, self.L, self.nkv, self.hd = kvcaches, rope, n_layers, nkv, hd
        T = sum(p.n for p in plans)
        dt = plans[0].hits[0][2][0].tensor.dtype if plans[0].hits else kvcaches[0].dtype
        self.K = [torch.empty(T, nkv * hd, dtype=dt, device=dev) for _ in range(2)]
        self.V = [torch.empty(T, nkv * hd, dtype=dt, device=dev) for _ in range(2)]
        self.copies, rows, gaps, blk, offs = [], [], [], [], []
        bs = kvcaches[0].shape[1]
        a = 0
        for p in plans:
            for s, e, objs in p.hits:
                self.copies.append((a + s, a + e, objs))
            gaps.extend(a + g for g in p.gaps)
            sl = p.slots.tolist()
            assert min(sl) >= 0, f"{p.req_id}: negative slot in the loaded range"
            blk.extend(x // bs for x in sl)
            offs.extend(x % bs for x in sl)
            rows.extend(range(p.n))
            a += p.n
        stg = Stage(dev)
        i_new, i_gap, i_blk, i_off = stg.add(rows), stg.add(gaps), stg.add(blk), stg.add(offs)
        dv = stg.upload()
        self.new_pos, self.blk, self.off = dv[i_new], dv[i_blk], dv[i_off]
        self.gaps = dv[i_gap] if gaps else None
        self.old_pos = torch.zeros(T, dtype=torch.long, device=dev)
        for x, y, objs in self.copies:
            cp = objs[0].metadata.cached_positions
            assert cp is not None and len(cp) == y - x, "stored segment without its positions"
            self.old_pos[x:y] = cp.to(dev, non_blocking=True)
        self.stream = torch.cuda.Stream(device=dev) if overlap else None
        if self.stream is not None:  # the indices above were copied / written on the compute stream (race seen on
            self.stream.wait_stream(torch.cuda.current_stream(dev))  # 56432932, gone with CUDA_LAUNCH_BLOCKING=1)
        self.loaded, self.free = {}, {}

    def _load(self, l):
        s = l % 2
        K, V = self.K[s], self.V[s]
        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _null()
        with ctx:
            if self.stream is not None and s in self.free:
                self.stream.wait_event(self.free[s])
            for x, y, objs in self.copies:
                t = objs[l].tensor
                K[x:y].copy_(t[0], non_blocking=True)
                V[x:y].copy_(t[1], non_blocking=True)
            self.rope(self.old_pos, self.new_pos, K)
            if self.gaps is not None:  # index_fill_: `K[gaps] = 0` copies the scalar host -> device and syncs (B13s,
                K.index_fill_(0, self.gaps, 0)  # BLEND_SYNC_DEBUG on 56438516: 2 syncs per layer, 96 per request)
                V.index_fill_(0, self.gaps, 0)
            ev = torch.cuda.Event()
            ev.record()
            self.loaded[l] = ev

    def layer(self, l):
        if l == 0:
            self._load(0)
        if self.stream is not None and l + 1 < self.L:
            self._load(l + 1)
        torch.cuda.current_stream().wait_event(self.loaded.pop(l))  # without overlap: issued in done(l - 1)
        s = l % 2
        return self.K[s].view(-1, self.nkv, self.hd), self.V[s].view(-1, self.nkv, self.hd)

    def done(self, l):
        s = l % 2
        kv = self.kvc[l]
        hs = kv.shape[3] // 2
        kv[..., :hs][self.blk, self.off] = self.K[s].view(-1, self.nkv, self.hd).to(kv.dtype)
        kv[..., hs:][self.blk, self.off] = self.V[s].view(-1, self.nkv, self.hd).to(kv.dtype)
        ev = torch.cuda.Event()
        ev.record()
        self.free[s] = ev
        if self.stream is None and l + 1 < self.L:
            self._load(l + 1)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def flash_attn_fn(blender):
    """flash_attn_varlen through LMCache's backend of each layer (LMC compute/attention/flash_attn.py:50-108): the
    metadata carries cu_seqlens of several sequences; the call itself has no batch-1 assumption."""
    from lmcache.v1.compute.attention.metadata import LMCFlashAttnMetadata
    be = blender.layerwise_model.lmc_attn_layers

    def attn(q, k, v, cu_q, cu_k, mq, mk, l):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = torch.empty_like(q)
        meta = LMCFlashAttnMetadata(query_start_loc=cu_q, seq_lens=cu_k, cu_seqlens_k=cu_k, max_query_len=mq,
                                    max_seq_len=mk)
        return be[l].forward_contiguous(q, k, v, out, meta)

    return attn


# ------------------------------------------------------------------------------------------------ worker entry
_pending_release = []  # (event, plans) released in wait_for_save, once the copies they feed are done


def blend_step(conn, requests, kvcaches, forward_context):
    """Replaces the blending part of LMCacheConnectorV1Impl.start_load_kv (LMC vllm_v1_adapter.py:794-840)."""
    from blend.engine import VllmQwen3Ops
    eng, bl = conn.lmcache_engine, conn.blender
    plans = []
    for r in requests:
        ls = r.load_spec
        if ls is None or not ls.can_load:
            continue
        L = ls.lmcache_cached_tokens
        if ls.vllm_cached_tokens:  # prefix caching is off in every 2a run: a local hit means a broken assumption
            fail("I1", f"{r.req_id}: vllm_cached_tokens={ls.vllm_cached_tokens} with blending (A12 path)")
        if len(r.token_ids) < L:
            fail("I1", f"{r.req_id}: {len(r.token_ids)} token ids < {L} tokens to load")
        if r.is_last_prefill and enabled("query") and L > context_end(eng.token_database, r.token_ids):
            fail("I2", f"{r.req_id}: {L} tokens to load cover the query segment (A10b)")
        p = plan_request(eng, r.req_id, r.token_ids[:L], r.slot_mapping[:L])
        lk = LOOKUP.pop(r.req_id, None)
        loaded = sum(e - s for s, e, _ in p.hits)
        if lk is not None and loaded < lk["hit_tokens"]:
            release(plans + [p])
            fail("I1", f"{r.req_id}: lookup hit {lk['hit_tokens']} tokens, only {loaded} loadable "
                       f"({len(p.hits)}/{lk['hit_segments']} segments)")
        if not p.hits:
            release(plans + [p])
            fail("I1", f"{r.req_id}: {L} tokens to load but no stored segment")
        STATS[r.req_id] = {"lmc_tokens": L, "loaded_tokens": loaded, "forced_tokens": len(p.forced),
                           "gap_tokens": len(p.gaps), "lookup": lk, "disk_objs": p.disk_objs,
                           "disk_bytes": p.disk_bytes, "disk_s": p.disk_s}
        plans.append(p)
    flush_reads()  # part lazy: all planned disk reads of this step, layer-major across requests
    if not plans:
        return
    t0 = time.perf_counter()
    ops = VllmQwen3Ops(bl.layerwise_model.vllm_model)
    r_ = bl.common_metadata.recomp_ratios[0]
    cl = bl.common_metadata.check_layers[0]
    assert len(bl.common_metadata.check_layers) == 1
    cap = int(os.environ.get("BLEND_ROWS", "8192"))
    batches = groups_by([p.n for p in plans], int(os.environ.get("BLEND_BATCH_TOKENS", "32768"))) \
        if enabled("b6") else [(i, i + 1) for i in range(len(plans))]
    ctx = forward_context
    dbg = os.environ.get("BLEND_SYNC_DEBUG") == "1"
    if dbg:
        torch.cuda.set_sync_debug_mode("warn")
    saved = ctx.is_padding if ctx is not None else None
    if ctx is not None:
        ctx.is_padding = None
    try:
        for a, c in batches:
            ps = plans[a:c]
            src = PagedLoader(ps, kvcaches, bl.layerwise_model.fused_rotary_emb, ops_layers(ops), ops.nkv, ops.hd,
                              overlap=enabled("b1"))
            st = blend_rows(ops, src, ps, r_, cl, flash_attn_fn(bl), ops_layers(ops), cap, kvcaches[0].device)
            for p, s in zip(ps, st):
                STATS[p.req_id].update(recomputed=s["recomputed"], batch=c - a, disk_s=p.disk_s)
    finally:
        if dbg:
            torch.cuda.set_sync_debug_mode(0)
        if ctx is not None:
            ctx.is_padding = saved
    ev = torch.cuda.Event()
    ev.record()
    _pending_release.append((ev, plans))
    COUNT["blend_calls"] += 1
    COUNT["blend_requests"] += len(plans)
    dt = time.perf_counter() - t0
    for p in plans:
        STATS[p.req_id]["blend_host_s"] = dt


def ops_layers(ops):
    return len(ops.layers)


def release_done():
    while _pending_release:
        ev, plans = _pending_release.pop(0)
        ev.synchronize()
        release(plans)


# ------------------------------------------------------------------------------------------------ install
def install():
    """Monkey-patch LMCache v0.5.6 + its vLLM adapter (called by blend.patch.apply() when BLEND_2A=1)."""
    import lmcache.integration.vllm.vllm_v1_adapter as ada
    import lmcache.v1.cache_engine as ce
    import lmcache.v1.lookup_client.lmcache_lookup_client as slc
    from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend
    from lmcache.v1.token_database import SegmentTokenDatabase

    LocalDiskBackend.submit_put_task = disk_submit_put_task  # only used when a disk tier is configured

    if enabled("seg"):
        orig_lookup = ce.LMCacheEngine.lookup

        def lookup_(self, tokens=None, hashes=None, offsets=None, search_range=None, lookup_id=None, pin=False,
                    request_configs=None):
            if tokens is not None and self.use_layerwise and isinstance(self.token_database, SegmentTokenDatabase):
                return lookup(self, tokens, lookup_id, pin, search_range, request_configs)
            return orig_lookup(self, tokens, hashes, offsets, search_range, lookup_id, pin, request_configs)

        ce.LMCacheEngine.lookup = lookup_

    if enabled("query"):
        orig_client_lookup = slc.LMCacheLookupClient.lookup

        def client_lookup(self, token_ids, lookup_id, request_configs=None):
            if self.enable_blending:
                cut = context_end(self.token_database, token_ids)
                if cut == 0:
                    return 0
                token_ids = list(token_ids[:cut])
            return orig_client_lookup(self, token_ids, lookup_id, request_configs)

        slc.LMCacheLookupClient.lookup = client_lookup

    if enabled("store"):
        orig_store_layer = ce.LMCacheEngine.store_layer

        def store_layer_(self, tokens, mask=None, **kwargs):
            if isinstance(self.token_database, SegmentTokenDatabase):
                return store_layer(self, tokens, mask, **kwargs)
            return orig_store_layer(self, tokens, mask, **kwargs)

        ce.LMCacheEngine.store_layer = store_layer_
        orig_from_tracker = ada.ReqMeta.from_request_tracker

        def from_request_tracker(tracker, block_size, lmcache_chunk_size=256, load_spec=None,
                                 discard_partial_chunks=True, save_decode_cache=False):
            return make_req_meta(tracker, block_size, load_spec, ada.ReqMeta, ada.SaveSpec, save_decode_cache)

        ada.ReqMeta.from_request_tracker = staticmethod(from_request_tracker)
        install.orig_from_tracker = orig_from_tracker

    if enabled("seg"):
        orig_start = ada.LMCacheConnectorV1Impl.start_load_kv

        def start_load_kv(self, forward_context, **kwargs):
            if not (self.use_layerwise and self.enable_blending):
                return orig_start(self, forward_context, **kwargs)
            self.current_layer = 0
            if len(self.kv_caches) == 0:
                self._init_kv_caches_from_forward_context(forward_context)
            meta = self._parent._get_connector_metadata()
            self.layerwise_retrievers = []
            if forward_context.attn_metadata is None or self.lmcache_engine is None:
                return
            with torch.cuda.nvtx.range("start_load_kv"):  # the window bench/nsys_win.py cuts (LMC annotates it too)
                blend_step(self, meta.requests, list(self.kv_caches.values()), forward_context)

        ada.LMCacheConnectorV1Impl.start_load_kv = start_load_kv

        orig_wait = ada.LMCacheConnectorV1Impl.wait_for_save

        def wait_for_save(self):
            out = orig_wait(self)
            release_done()
            return out

        ada.LMCacheConnectorV1Impl.wait_for_save = wait_for_save
    if os.environ.get("BLEND_SYNC_DEBUG") == "1":
        import traceback
        import warnings
        seen = set()

        def show(message, category, filename, lineno, file=None, line=None):
            if "synchronizing" not in str(message):
                return orig_show(message, category, filename, lineno, file, line)
            stack = traceback.format_stack(limit=12)[:-1]
            key = "".join(stack[-4:])
            if key not in seen:
                seen.add(key)
                print(f"SYNCDEBUG #{len(seen)}: {message}\n" + "".join(stack), flush=True)

        orig_show = warnings.showwarning
        warnings.showwarning = show
        warnings.simplefilter("always")
    print(f"[fix2a] installed: {[p for p in PARTS if enabled(p)]}", flush=True)
