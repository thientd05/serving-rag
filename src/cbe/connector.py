"""vLLM v1 KV connector of the engine (vllm/distributed/kv_transfer/kv_connector/v1/base.py, vLLM 0.31.0).

    from cbe import kv_config, install;  install()        # before LLM(...): hooks Worker.load_model
    LLM(..., kv_transfer_config=kv_config(r=0.16, cpu_gb=16, disk_gb=200, sep=tok.encode("# #", ...)))

In-process only (VLLM_ENABLE_V1_MULTIPROCESSING=0): the scheduler-side and worker-side connector share one Store and
the model through module globals; that is how every 2a run was made (LMCache needed a ZMQ lookup server instead).

Step flow
  scheduler  get_num_new_matched_tokens: split the prompt (src/cbe/segments.py), pin the stored segments, report
             L = end of the last stored context segment as loadable, synchronously (load_kv_async False), so vLLM
             sets has_sync_kv_loads and calls start_load_kv before the forward (vllm/v1/worker/gpu/kv_connector.py
             :74, scheduler.py:1293-1295). vLLM computes the tokens after L itself.
             build_connector_meta: per loading request its tokens [0, L) and their slots; per request whose prefill
             ends in this step the context segments to store and their slots.
  worker     start_load_kv: plan (hits / missed segments / gaps), Loader + blend_rows -> blended KV of [0, L) in the
             paged cache (src/cbe/blend.py). wait_for_save (after the forward): device -> host copies of the segments to
             store on a side stream, committed to the store when done; request_finished keeps the blocks of a request
             whose copy is still running until get_finished reports it (the base class contract).
No per-layer hook (wait_for_layer_load / save_kv_layer) is used, so no PIECEWISE CUDA graph requirement (base.py
requires_piecewise_for_cudagraph).
"""
import re
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (KVConnectorBase_V1, KVConnectorMetadata,
                                                               KVConnectorRole)

from cbe import segments as SG
from cbe import vops
from cbe.rope import rope_
from cbe.blend import Loader, Plan, blend_rows, groups_by, paged_view
from cbe.model import MODEL, Qwen3Ops, flash_attn
from cbe.store import Store
from cbe.tq import TQLayer, block_table_of

# min_load_tokens: blend a request only if it can load at least this many tokens, else let vLLM recompute it (its new
# chunks are still stored). LMCache has this knob unused (blend_min_tokens, LMC v1/config.py:157, default 256; TODO at
# compute/blend/blender.py:46). 1500 = where blend and full cost the same on the phase-2a path, same requests served
# alone: blend is slower in 96-100% of requests loading < 1000 tokens and faster in 66-76% of those loading >= 2000
# (682f7f0:bench/analysis/skip_threshold.py -> 682f7f0:results/skip_threshold_2026-10-22.txt). Re-derive it from cbe's own numbers (its fixed
# blend cost is not measured yet): T ~ fixed blend cost / ((1 - r) x full prefill cost per token).
DEFAULTS = dict(r=0.16, check_layer=1, sep=None, min_load_tokens=1500, cpu_gb=16.0, disk_gb=0.0, disk_dir="/root/cbe_kv",
                read_threads=2, disk_move=False, rows_cap=8192, batch_tokens=32768, overlap=True)
# read_threads 2: with the per-thread entry groups of src/cbe/store.py flush_reads, 2 threads x 8 layers per read were the
# best on the laptop (682f7f0:src/cbe/bench_disk.py, 2026-10-23; 8 threads were slower than 1: GIL). The old 16 was harmless only
# while one job read a whole step. disk_move False: a chunk read back from disk keeps its file (src/cbe/store.py
# move_on_read): ~118 vs ~350 MB written per top-12 request (sim), since reads at ~0.2-0.5 GB/s under the move
# policy's writes were 90 % of the blend window on vast 57270164 (2026-10-23, 8 requests: a hypothesis, not measured
# without the writes)
STATS, LOOKUP, STORED = {}, {}, {}   # per request numbers for the drivers (bench/serving/serve2a.py fields of phase 2a)
SHARED = {"store": None, "store_busy": {}, "delayed": set()}


def pop_stats(table, ext_id):
    """Entry by the id the driver gave (vLLM appends '-<8 hex>', vllm/v1/engine/input_processor.py:330-338)."""
    for k in list(table):
        if k == ext_id or k.startswith(f"{ext_id}-"):
            return table.pop(k)
    return None


def fail(inv, msg):
    """Invariant broken (bench/guard.py): print and exit with code 3 (infra/job.sh does not retry it)."""
    import os
    import sys
    print(f"GUARD {inv}: {msg}", flush=True)
    sys.stdout.flush()
    os._exit(3)


def sync_stores():
    """Wait for every device -> host store copy and commit it (drivers: the next lookup sees the chunks just sent)."""
    w = SHARED.get("worker")
    if w is not None:
        torch.cuda.synchronize()
        w._poll()


def get_store(vllm_config, cfg):
    if SHARED["store"] is None:
        hf = vllm_config.model_config.hf_config
        hd = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        SHARED["store"] = Store(hf.num_hidden_layers, hf.num_key_value_heads, hd, vllm_config.model_config.dtype,
                                cpu_bytes=int(cfg["cpu_gb"] * (1 << 30)),
                                disk_dir=cfg["disk_dir"], disk_bytes=int(cfg["disk_gb"] * (1 << 30)),
                                read_threads=int(cfg["read_threads"]), move_on_read=bool(cfg["disk_move"]))
    return SHARED["store"]


def slots_of(block_ids, n, bs):
    return [block_ids[t // bs] * bs + t % bs for t in range(n)]


@dataclass
class LoadReq:
    req_id: str
    ids: list
    slots: list
    segs: list          # Segment inside [0, L)


@dataclass
class StoreReq:
    req_id: str
    segs: list          # Segment to store
    slots: list         # slots of tokens [0, max end)


@dataclass
class CBEMeta(KVConnectorMetadata):
    loads: list = field(default_factory=list)
    stores: list = field(default_factory=list)


class CBEConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        cfg = dict(DEFAULTS)
        cfg.update(self._kv_transfer_config.kv_connector_extra_config or {})
        assert cfg["sep"], "kv_connector_extra_config['sep']: separator token ids (bench/quality/quality.py SEP_STR)"
        self.cfg, self.sep = cfg, list(cfg["sep"])
        # slots are block * block_size + offset of the request's single block table: one KV cache group expected. With
        # TurboQuant the boundary layers stay in the model dtype but share the block pool (one group, block size raised
        # to 32 by vllm/platforms/interface.py:711-819 before the connector is built, v1/executor/uniproc_executor.py:75,
        # v1/worker/gpu_worker.py:802)
        if kv_cache_config is not None:
            assert len(kv_cache_config.kv_cache_groups) == 1, \
                f"cbe needs one KV cache group, got {len(kv_cache_config.kv_cache_groups)}"
        self.bs = vllm_config.cache_config.block_size
        self.vllm_config = vllm_config
        # scheduler side
        self.reqs = {}        # req_id -> {"tokens", "segs", "ctx", "blocks", "stored"}
        self.need_load = {}   # req_id -> L
        # worker side
        self.paged = None
        self.side = None
        self.inflight_loads = []   # (event, entries)
        self.inflight_stores = []  # (event, entries, req_id)

    # ================================================================= scheduler side
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        store = get_store(self.vllm_config, self.cfg)
        tokens = list(request.prompt_token_ids or [])
        segs, ctx = SG.split(tokens, self.sep)
        self.reqs[rid] = {"tokens": tokens, "segs": segs, "ctx": ctx, "blocks": [], "stored": False}
        if num_computed_tokens or ctx >= len(tokens):  # local prefix hit (APC is off in our runs) / store-only prompt
            store.unpin(rid)
            return 0, False
        hits = store.pin(rid, [s.key for s in segs])
        last = max((i for i, h in enumerate(hits) if h), default=-1)
        L = segs[last].end if last >= 0 else 0
        hit_tokens = sum(s.n for s, h in zip(segs, hits) if h)
        skip = 0 < L and hit_tokens < int(self.cfg["min_load_tokens"])
        LOOKUP[rid] = {"end": L, "hit_tokens": hit_tokens, "hit_segments": sum(hits), "segments": len(segs),
                       "tokens": len(tokens), "skipped": skip}
        if L == 0 or skip:
            store.unpin(rid)
            if skip:
                STATS[rid] = {"skipped": True, "lookup": LOOKUP.pop(rid), "lmc_tokens": 0, "loaded_tokens": 0,
                              "forced_tokens": 0, "gap_tokens": 0, "recomputed": 0}
            return 0, False
        return L, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            self.need_load[request.request_id] = num_external_tokens

    def build_connector_meta(self, scheduler_output):
        meta = CBEMeta()
        so = scheduler_output
        for nr in so.scheduled_new_reqs:
            r = self.reqs.get(nr.req_id)
            if r is None:  # not seen by get_num_new_matched_tokens (cannot happen with num_computed_tokens == 0)
                toks = list(nr.prompt_token_ids or [])
                segs, ctx = SG.split(toks, self.sep)
                r = self.reqs[nr.req_id] = {"tokens": toks, "segs": segs, "ctx": ctx, "blocks": [], "stored": False}
            r["blocks"] = list(nr.block_ids[0])
            self._maybe_load(meta, nr.req_id, r)
            self._maybe_store(meta, nr.req_id, r, nr.num_computed_tokens + so.num_scheduled_tokens.get(nr.req_id, 0))
        cr = so.scheduled_cached_reqs
        for i, rid in enumerate(cr.req_ids):
            r = self.reqs.get(rid)
            if r is None:
                continue
            nb = cr.new_block_ids[i]
            if rid in cr.resumed_req_ids:   # preempted and rescheduled: block ids are the full list again
                r["blocks"] = list(nb[0]) if nb is not None else []
                self._maybe_load(meta, rid, r)
            elif nb is not None:
                r["blocks"].extend(nb[0])
            self._maybe_store(meta, rid, r, cr.num_computed_tokens[i] + so.num_scheduled_tokens.get(rid, 0))
        self.need_load.clear()
        return meta

    def _maybe_load(self, meta, rid, r):
        L = self.need_load.get(rid)
        if not L:
            return
        segs = [s for s in r["segs"] if s.end <= L]
        meta.loads.append(LoadReq(rid, r["tokens"][:L], slots_of(r["blocks"], L, self.bs), segs))

    def _maybe_store(self, meta, rid, r, done_tokens):
        if r["stored"] or not r["segs"] or done_tokens < len(r["tokens"]):
            return
        r["stored"] = True  # once, at the step where the prefill ends (A16 / A17 of phase 2a)
        store = get_store(self.vllm_config, self.cfg)
        segs = [s for s in r["segs"] if not store.contains(s.key)]
        if segs:
            n = max(s.end for s in segs)
            meta.stores.append(StoreReq(rid, segs, slots_of(r["blocks"], n, self.bs)))

    def request_finished(self, request, block_ids):
        rid = request.request_id
        get_store(self.vllm_config, self.cfg).unpin(rid)
        self.reqs.pop(rid, None)
        if SHARED["store_busy"].get(rid):   # its device -> host store copy still reads these blocks
            SHARED["delayed"].add(rid)
            return True, None
        return False, None

    # ================================================================= worker side
    def bind_connector_metadata(self, connector_metadata):
        """Called before every forward (vllm/v1/worker/gpu/kv_connector.py:71). A preempted request frees its blocks
        without request_finished, so this step's forward may rewrite blocks a store copy of an earlier step still reads
        on the side stream: the compute stream waits for those copies first (a device-side wait)."""
        super().bind_connector_metadata(connector_metadata)
        if self.inflight_stores:
            cur = torch.cuda.current_stream()
            for ev, _, _ in self.inflight_stores:
                cur.wait_event(ev)

    def register_kv_caches(self, kv_caches):
        def idx(name):
            m = re.search(r"layers\.(\d+)\.", name)
            assert m, f"cannot find the layer index in {name}"
            return int(m.group(1))

        hf = self.vllm_config.model_config.hf_config
        hd = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        names = sorted(kv_caches, key=idx)
        assert [idx(n) for n in names] == list(range(len(names))), "one KV cache tensor per layer expected"
        cc = self.vllm_config.cache_config
        cdt = getattr(cc, "cache_dtype", "auto")
        assert cdt == "auto" or cdt.startswith("turboquant_"), f"cbe: KV cache dtype {cdt} not supported"
        skip = {str(s) for s in (getattr(cc, "kv_cache_dtype_skip_layers", None) or [])}
        nkv = hf.num_key_value_heads
        self.paged = [TQLayer(kv_caches[n], cdt, nkv, hd, self.bs)
                      if cdt.startswith("turboquant_") and str(idx(n)) not in skip
                      else paged_view(kv_caches[n], self.bs, nkv, hd) for n in names]
        for p in self.paged:   # the block axis of every layer has the scheduler's block size
            assert (p.kv if isinstance(p, TQLayer) else p).shape[1] == self.bs, "paged block size != cache_config"
        SHARED["worker"] = self

    def start_load_kv(self, forward_context, **kwargs):
        self._poll()
        meta = self._get_connector_metadata()
        if not meta.loads:
            return
        with torch.cuda.nvtx.range("start_load_kv"):
            self._blend(meta.loads, forward_context)

    def _plan(self, store, lr):
        p = Plan(lr.req_id, lr.ids, lr.slots)
        covered = [False] * len(lr.ids)
        entries = []
        for s in lr.segs:
            e = store.acquire(s.key)
            if e is not None and e.n == s.n:
                p.hits.append((s.start, s.end, e))
                entries.append(e)
                for t in range(s.start, s.end):
                    covered[t] = True
            else:
                if e is not None:
                    store.release([e])
                p.forced.extend(range(s.start, s.end))
        p.gaps = [t for t, c in enumerate(covered) if not c]
        store.unpin(lr.req_id)   # the busy marks of acquire hold the entries from here on
        return p, entries

    def _blend(self, loads, forward_context):
        store = get_store(self.vllm_config, self.cfg)
        cfg = self.cfg
        plans, held = [], []
        for lr in loads:
            p, entries = self._plan(store, lr)
            lk = LOOKUP.pop(lr.req_id, None)
            loaded = sum(e - s for s, e, _ in p.hits)
            if lk is not None and loaded < lk["hit_tokens"]:
                fail("I1", f"{lr.req_id}: lookup hit {lk['hit_tokens']} tokens, only {loaded} loadable")
            STATS[lr.req_id] = {"lmc_tokens": p.n, "loaded_tokens": loaded, "forced_tokens": len(p.forced),
                                "gap_tokens": len(p.gaps), "lookup": lk,
                                "disk_objs": sum(store.L for _, _, e in p.hits if e.reads)}
            plans.append(p)
            held.extend(entries)
        if store.disk_cap:
            store.flush_reads()
        t0 = time.perf_counter()
        ops = Qwen3Ops(MODEL["model"])
        attn = flash_attn(ops)
        rot = ops.rotary
        batches = groups_by([p.n for p in plans], int(cfg["batch_tokens"]))
        saved = getattr(forward_context, "is_padding", None)
        if forward_context is not None and hasattr(forward_context, "is_padding"):
            # the MoE router slices is_padding to its own token count, sized for the scheduled batch
            # (vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:21-22, blend/patch.py item 5)
            forward_context.is_padding = None
        try:
            for a, c in batches:
                ps = plans[a:c]
                src = Loader(ps, store, self.paged, self.bs, rot.cos_sin_cache, rot.rotary_dim, ops.nkv, ops.hd,
                             overlap=bool(cfg["overlap"]), on_bad=self._on_bad)
                st = blend_rows(ops, src, ps, float(cfg["r"]), int(cfg["check_layer"]), attn, len(ops.layers),
                                int(cfg["rows_cap"]), self.paged[0].device)
                for p, s in zip(ps, st):
                    STATS[p.req_id].update(recomputed=s["recomputed"], batch=c - a, disk_s=p.disk_s,
                                           fast=src.fast, fast_write=src.fast_write)
        finally:
            if forward_context is not None and hasattr(forward_context, "is_padding"):
                forward_context.is_padding = saved
        ev = torch.cuda.Event()
        ev.record()
        self.inflight_loads.append((ev, held))
        dt = time.perf_counter() - t0
        for p in plans:
            STATS[p.req_id]["blend_host_s"] = dt

    @staticmethod
    def _on_bad(p, ent, l):
        fail("I1", f"{p.req_id}: disk read of layer {l} failed after planning")

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return

    def wait_for_save(self):
        meta = self._get_connector_metadata()
        if meta.stores:
            self._store(meta.stores)
        self._poll()

    def _rope_cache(self):
        """(cos_sin_cache, rotary_dim) of the model (tests set self.rope_cache)."""
        rc = getattr(self, "rope_cache", None)
        if rc is None:
            rot = Qwen3Ops(MODEL["model"]).rotary
            rc = self.rope_cache = (rot.cos_sin_cache, rot.rotary_dim)
        return rc

    def _store(self, stores):
        """Device -> host copies of the new segments on the side stream. Keys go to the store BEFORE RoPE (rotated
        back from their positions here, off the TTFT path; the loader rotates them to their new positions)."""
        store = get_store(self.vllm_config, self.cfg)
        dev = self.paged[0].device
        if self.side is None:
            self.side = torch.cuda.Stream(device=dev)
        self.side.wait_stream(torch.cuda.current_stream(dev))  # this step's forward wrote the KV being copied
        nkv = self.paged[0].shape[2]
        hd = store.D // nkv
        cos_sin, rot_dim = self._rope_cache()
        fast = vops.available() and store.pool.is_pinned()
        if fast and getattr(self, "cs_fast", None) is None:
            self.cs_fast = cos_sin.to(store.dtype)
        rb = store.row_bytes
        for sr in stores:
            todo = []
            for s in sr.segs:
                e = store.reserve(s.key, s.n, s.start)
                if e is not None:
                    todo.append((s, e))
            STORED[sr.req_id] = {"segments": len(todo), "tokens": sum(s.n for s, _ in todo)}
            if not todo:
                continue
            rows = [t for s, _ in todo for t in range(s.start, s.end)]
            n = len(rows)
            blk = torch.tensor([sr.slots[t] // self.bs for t in rows], dtype=torch.long, pin_memory=True)
            off = torch.tensor([sr.slots[t] % self.bs for t in rows], dtype=torch.long, pin_memory=True)
            pos = torch.tensor(rows, dtype=torch.long, pin_memory=True)
            if fast:   # one batched copy per layer and K / V: device rows a.. -> the entry's extents
                src, dst, size = [], [], []
                for h in (0, 1):
                    a = 0
                    for s, e in todo:
                        t = 0
                        for x, m in e.ext:
                            src.append((h, (a + t) * rb))
                            dst.append(store.pool.data_ptr() + (h * store.C + x) * rb)
                            size.append(m * rb)
                            t += m
                        a += s.n
                dst0, size = torch.tensor(dst, dtype=torch.int64), torch.tensor(size, dtype=torch.int64)
                stride = 2 * store.C * rb
            with torch.cuda.stream(self.side):
                blk, off, pos = (x.to(dev, non_blocking=True) for x in (blk, off, pos))
                if fast:
                    kbuf = torch.empty(2, n, store.D, dtype=store.dtype, device=dev)
                    sp = torch.tensor([kbuf.data_ptr() + h * n * rb + o for h, o in src], dtype=torch.int64)
                if any(isinstance(kv, TQLayer) for kv in self.paged):
                    n_pre = max(rows) + 1
                    bt = block_table_of(sr.slots, n_pre, self.bs, dev)
                for l, kv in enumerate(self.paged):
                    if isinstance(kv, TQLayer):   # packed slots: vLLM's dequant of the prefix, then the rows to store
                        kq, vq = kv.read(bt, n_pre)
                        g = torch.cat([kq[pos], vq[pos]], dim=-1).to(store.dtype)
                    else:
                        g = kv[blk, off]                       # [n, NH, 2*HS]
                    if fast:
                        kbuf[0].copy_(g[..., :hd].reshape(n, -1))
                        kbuf[1].copy_(g[..., hd:].reshape(n, -1))
                        vops.rope(pos, kbuf[0], hd, self.cs_fast, inverse=True)
                        vops.batch_copy(sp, dst0 + l * stride, size)
                        continue
                    k = g[..., :hd].reshape(n, nkv, hd)
                    rope_(k, pos, cos_sin, rot_dim, inverse=True)
                    k = k.reshape(n, -1)
                    v = g[..., hd:].reshape(n, -1)
                    a = 0
                    for s, e in todo:
                        for t, hk, hv in store.kv(e, l):
                            m = hk.shape[0]
                            hk.copy_(k[a + t:a + t + m], non_blocking=True)
                            hv.copy_(v[a + t:a + t + m], non_blocking=True)
                        a += s.n
                ev = torch.cuda.Event()
                ev.record()
            SHARED["store_busy"][sr.req_id] = SHARED["store_busy"].get(sr.req_id, 0) + 1
            self.inflight_stores.append((ev, [e for _, e in todo], sr.req_id))

    def _poll(self):
        store = SHARED["store"]
        if store is None:
            return
        keep = []
        for ev, entries in self.inflight_loads:
            if ev.query():
                store.release(entries)
            else:
                keep.append((ev, entries))
        self.inflight_loads = keep
        keep = []
        for ev, entries, rid in self.inflight_stores:
            if ev.query():
                for e in entries:
                    store.commit(e)
                SHARED["store_busy"][rid] -= 1
                if not SHARED["store_busy"][rid]:
                    del SHARED["store_busy"][rid]
            else:
                keep.append((ev, entries, rid))
        self.inflight_stores = keep

    def get_finished(self, finished_req_ids):
        self._poll()
        done = {r for r in SHARED["delayed"] if r not in SHARED["store_busy"]}
        SHARED["delayed"] -= done
        return (done or None), None
