"""Selective recompute of loaded chunk KV (HKVD, CacheBlend §4) for a batch of requests, and the layer loader.

blend_rows (tested against src/ref/cacheblend.py in tests/cbe/test_ref.py): check layer cl, K deviation after RoPE, top r of
the non-missed tokens + every token of a missed segment (recomputed at every layer), bottom-right causal attention of
the selected rows as the original code (LowerTriangularFromBottomRightMask, CB xformers.py), the last layer's attention
and MLP skipped (only its KV is used afterwards), all indices built on the host and copied once (no host sync inside
the layer loop).

Loader feeds it layer by layer from the store's CPU pool: host -> device copies on a side stream one layer ahead of
the compute (CacheBlend §5 loading controller, b1), each layer waiting only for its own disk read when the chunk came
from disk; then RoPE at the new positions (the store keeps keys before RoPE, src/cbe/rope.py) and zero KV for tokens
without stored KV (separators, missed segments); done(l) writes the final rows into
vLLM's paged layer. With vLLM's ops (src/cbe/vops.py) a layer is one batched copy call for every extent of every chunk,
one rotary kernel and one paged-write kernel, instead of 2 copies per extent, ~12 PyTorch ops and 2 index writes.
"""
import time
from dataclasses import dataclass, field

import torch

from cbe import vops
from cbe.rope import rope_
from cbe.tq import TQLayer


@dataclass
class Plan:
    """One request to blend: its context tokens [0, n) are loaded (hits) or recomputed (forced, gaps)."""
    req_id: str
    ids: list
    slots: list                                   # vLLM slot of every token [0, n)
    hits: list = field(default_factory=list)      # (start, end, store Entry)
    forced: list = field(default_factory=list)    # positions of missed segments (recomputed at every layer)
    gaps: list = field(default_factory=list)      # positions without stored KV (separators + missed segments)
    disk_s: float = 0.0                           # host time blocked on disk reads

    @property
    def n(self):
        return len(self.ids)

    def budget(self, r):
        """Rows recomputed after the check layer: missed tokens + int(r * other tokens) (at least one)."""
        return min(self.n, len(self.forced) + max(int((self.n - len(self.forced)) * r), 1))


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
    """Selective recompute of a batch of requests on their loaded KV (HKVD, see module doc).

    ops     embed / qkv / post (src/cbe/model.py Qwen3Ops, or the test reference ops)
    src     src.layer(l) -> (K, V) [T, Hkv, D], the loaded, RoPE-fixed, gap-zeroed KV of layer l for all requests
            (rows of request b at off[b]); src.done(l) after the rows of layer l are final (written to paged memory)
    attn    attn(q, k, v, cu_q, cu_k, max_q, max_k, l): causal varlen attention, bottom-right aligned per sequence
    Returns per-request stats (rows recomputed)."""
    device = device or next(ops.layers[0].parameters()).device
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
                    if fl is not None:  # missed tokens get their fresh KV, not zeros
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




def paged_view(kv, block_size, nkv, hd):
    """vLLM 0.31 hands each layer as a logical [NB, NH, BS, 2*HS] tensor whose physical order may differ
    (vllm/v1/kv_cache_layout.py); index it as [NB, BS, NH, 2*HS] (K = [..., :HS], V = [..., HS:]) by its sizes."""
    assert kv.dim() == 4 and kv.shape[3] == 2 * hd, f"unexpected paged KV layer {tuple(kv.shape)}"
    if kv.shape[1] == block_size and kv.shape[2] == nkv:
        return kv
    assert kv.shape[1] == nkv and kv.shape[2] == block_size, f"cannot place block/head axes in {tuple(kv.shape)}"
    return kv.permute(0, 2, 1, 3)


class Loader:
    """src for blend_rows over the store's CPU pool (see module doc). plans: Plan with hits (start, end, Entry)."""

    def __init__(self, plans, store, paged, block_size, cos_sin, rot_dim, nkv, hd, overlap=True, on_bad=None,
                 fast=None):
        dev = paged[0].device
        self.store, self.paged, self.L, self.nkv, self.hd = store, paged, store.L, nkv, hd
        self.cos_sin, self.rot = cos_sin, rot_dim
        self.on_bad = on_bad
        T = sum(p.n for p in plans)
        self.K = [torch.empty(T, nkv * hd, dtype=store.dtype, device=dev) for _ in range(2)]
        self.V = [torch.empty(T, nkv * hd, dtype=store.dtype, device=dev) for _ in range(2)]
        self.copies = []   # (plan, entry, dst row): rows [dst, dst + n) <- the entry's CPU extents
        pos, gaps, blk, off, slots = [], [], [], [], []
        a = 0
        for p in plans:
            for s, e, ent in p.hits:
                assert e - s == ent.n
                self.copies.append((p, ent, a + s))
            pos.extend(range(p.n))                # position of each row in its own prompt
            gaps.extend(a + g for g in p.gaps)
            for x in p.slots:
                assert x >= 0, f"{p.req_id}: negative slot in the loaded range"
                blk.append(x // block_size)
                off.append(x % block_size)
            slots.extend(p.slots)
            a += p.n
        stg = Stage(dev)
        i_p, i_g, i_b, i_o, i_s = stg.add(pos), stg.add(gaps), stg.add(blk), stg.add(off), stg.add(slots)
        dv = stg.upload()
        self.pos, self.blk, self.off, self.slots = dv[i_p], dv[i_b], dv[i_o], dv[i_s]
        self.gaps = dv[i_g] if gaps else None
        self.fast = (vops.available() and dev.type == "cuda" and store.pool.is_pinned()) if fast is None else fast
        # vLLM's paged write launches min(heads x head_dim, 512) threads and, for this layout (head stride 2 x
        # head_dim), steps heads by threads / 32: below 32 it never ends (csrc/libtorch_stable/cache_kernels.cu:886,
        # HND branch; found with the 2 x 8 test model). Qwen3: 4 x 128.
        self.fast_write = self.fast and nkv * hd >= 32
        if self.fast:
            self._plan_copies(store)
            self.cs_fast = cos_sin.to(store.dtype)
            self.one = torch.ones((), dtype=torch.float32, device=dev)
        self.stream = torch.cuda.Stream(device=dev) if overlap and dev.type == "cuda" else None
        if self.stream is not None:  # the indices above are copied on the compute stream
            self.stream.wait_stream(torch.cuda.current_stream(dev))
        self.loaded, self.free = {}, {}

    def _load(self, l):
        s = l % 2
        K, V = self.K[s], self.V[s]
        ctx = torch.cuda.stream(self.stream) if self.stream is not None else _null()
        with ctx:
            if self.stream is not None and s in self.free:
                self.stream.wait_event(self.free[s])
            for p, ent, dst in self.copies:
                if ent.reads:
                    t0 = time.perf_counter()
                    ok = self.store.wait_layer(ent, l)
                    p.disk_s += time.perf_counter() - t0
                    if not ok and self.on_bad is not None:
                        self.on_bad(p, ent, l)
                if not self.fast:
                    for t, k, v in self.store.kv(ent, l):
                        K[dst + t:dst + t + k.shape[0]].copy_(k, non_blocking=True)
                        V[dst + t:dst + t + k.shape[0]].copy_(v, non_blocking=True)
            if self.fast:
                if self.n_copies:
                    vops.batch_copy(self.src0 + l * self.layer_stride, self.dst[s], self.sizes)
                vops.rope(self.pos, K, self.hd, self.cs_fast)
            else:
                rope_(K.view(-1, self.nkv, self.hd), self.pos, self.cos_sin, self.rot)
            if self.gaps is not None:  # index_fill_: K[gaps] = 0 copies a host scalar and syncs (B13s)
                K.index_fill_(0, self.gaps, 0)
                V.index_fill_(0, self.gaps, 0)
            if self.stream is not None:
                ev = torch.cuda.Event()
                ev.record()
                self.loaded[l] = ev

    def _plan_copies(self, store):
        """Byte addresses of every extent copy of layer 0 (K then V); layer l adds l x layer_stride to the sources."""
        rb, C = store.row_bytes, store.C
        base = store.pool.data_ptr()
        src, dst, size = [], [], []
        for h in (0, 1):
            for _, ent, d in self.copies:
                t = 0
                for a, m in ent.ext:
                    src.append(base + (h * C + a) * rb)
                    dst.append((h, (d + t) * rb))
                    size.append(m * rb)
                    t += m
        self.n_copies = len(size)
        self.layer_stride = 2 * C * rb
        self.src0 = torch.tensor(src, dtype=torch.int64)
        self.sizes = torch.tensor(size, dtype=torch.int64)
        self.dst = [torch.tensor([(self.K[s] if h == 0 else self.V[s]).data_ptr() + o for h, o in dst],
                                 dtype=torch.int64) for s in (0, 1)]

    def layer(self, l):
        if l == 0:
            self._load(0)
        if self.stream is not None and l + 1 < self.L:
            self._load(l + 1)
        if self.stream is not None:
            torch.cuda.current_stream().wait_event(self.loaded.pop(l))
        s = l % 2
        return self.K[s].view(-1, self.nkv, self.hd), self.V[s].view(-1, self.nkv, self.hd)

    def done(self, l):
        s = l % 2
        kv = self.paged[l]
        hd = self.hd
        if isinstance(kv, TQLayer):   # TurboQuant layer: vLLM's own quantizing store (src/cbe/tq.py)
            kv.write(self.K[s].view(-1, self.nkv, hd), self.V[s].view(-1, self.nkv, hd), self.slots)
        elif self.fast_write and kv.dtype == self.K[s].dtype:
            vops.paged_write(self.K[s].view(-1, self.nkv, hd), self.V[s].view(-1, self.nkv, hd), kv[..., :hd],
                             kv[..., hd:], self.slots, self.one)
        else:
            kv[..., :hd][self.blk, self.off] = self.K[s].view(-1, self.nkv, hd).to(kv.dtype)
            kv[..., hd:][self.blk, self.off] = self.V[s].view(-1, self.nkv, hd).to(kv.dtype)
        if self.stream is not None:
            ev = torch.cuda.Event()
            ev.record()
            self.free[s] = ev
        elif l + 1 < self.L:
            self._load(l + 1)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
