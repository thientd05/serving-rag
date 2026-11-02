"""Two-tier chunk KV store: a pinned CPU pool and an optional disk tier (CacheBlend §7.1 keeps KV in RAM + SSD).

CPU tier: one pinned buffer allocated once, layer-major: pool[l, 0 (K) / 1 (V), t, D] for C token rows,
D = num_kv_heads x head_dim. A chunk of n tokens holds exactly n rows, the same rows in every layer, as a few extents
(Arena: one range by first fit when one is free; else pieces of the largest free ranges, at most MAX_EXTENTS, as a
file system places a file), so a layer of a chunk is one contiguous K block and one V block per extent: two copies
per chunk per layer in the common case, no padding, and no room lost to fragmentation (the single-range version lost
1.3-1.5 points of chunk hit to it, 682f7f0:results/sim_cbe_store_2026-10-22.txt). The first version cut the pool into
slots of 512 tokens; chunks average 464 (MuSiQue) / 410 (2Wiki) tokens, so it held 10-25% fewer chunks than
exact-size allocation: 3-8 points lower chunk hit on a 24 GB store (682f7f0:bench/analysis/sim_cbe_store.py). The whole chunk is
evicted at once (LRU), so a chunk is never left with some layers only (per-layer eviction leaves partial chunks
that can block eviction for good).

Disk tier: one file per chunk of exactly its bytes, layer-major (K rows then V rows of layer l, then layer l + 1),
written in the background. Exclusive tiers (default): a chunk lives in the CPU tier or on disk, not both, so the store
holds CPU + disk bytes of chunks (write-through holds only the disk's: every chunk is on disk). A chunk goes to disk
when it reaches the CPU LRU tail (the oldest `demote_bytes` are kept written ahead, so an eviction frees its rows at
once), and leaves the disk when it is read back. The chunks written ahead are on both tiers, so the store holds
CPU + disk - demote_bytes. On the Fig. 14 workloads, CPU 45 + disk 155 GiB exclusive hits as
many chunks as 16 + 200 GiB write-through (MuSiQue 84.0 / 92.3 / 95.2 / 97.1 % at 0.6-1.5 req/s), with 2-2.5x more
of them from RAM, for ~2.6x the disk writes (simulation 2026-10-23, same LRU and token lengths as
682f7f0:bench/analysis/sim_cbe_store.py). Write-through (exclusive=False) is the earlier policy. A layer of a chunk is one
preadv straight into the K and V rows of its CPU extents, so loads wait layer by layer (CacheBlend §5 loading controller).
Space is counted on insert / delete, O(1) per write (not by summing the entries on each put, O(N) once full).

Entry states: visible (lookups may hit it) once its store copy is done; pinned by lookups (Store.pin) until the
request's load is planned or the request ends; busy while copies, reads or the disk write use it. Pinned or busy
entries are never evicted from either tier. All index changes hold Store.lock (I/O threads call back into it).
"""
import bisect
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import torch


MAX_EXTENTS = 8


class Arena:
    """Rows [0, cap) handed out as extents [(start, rows)]: first fit of one range when possible, else pieces of the
    largest free ranges; free ranges kept in address order and merged with free neighbours."""

    def __init__(self, cap):
        self.cap, self.used = cap, 0
        self.starts, self.size = [0], {0: cap}   # free ranges: sorted starts, start -> length

    def _take(self, i, n):
        a = self.starts[i]
        m = self.size.pop(a)
        if m > n:
            self.starts[i] = a + n
            self.size[a + n] = m - n
        else:
            del self.starts[i]
        self.used += n
        return a

    def alloc(self, n, max_extents=MAX_EXTENTS):
        """[(start, rows)] summing to n, or None (not enough free rows in <= max_extents pieces)."""
        for i, a in enumerate(self.starts):
            if self.size[a] >= n:
                return [(self._take(i, n), n)]
        if self.cap - self.used < n:
            return None
        big = sorted(self.starts, key=lambda a: -self.size[a])[:max_extents]
        if sum(self.size[a] for a in big) < n:
            return None
        out, need = [], n
        for a in big:
            m = min(self.size[a], need)
            out.append((self._take(self.starts.index(a), m), m))
            need -= m
            if not need:
                return sorted(out)

    def free(self, extents):
        for a, n in extents:
            self._free(a, n)

    def _free(self, a, n):
        self.used -= n
        i = bisect.bisect_left(self.starts, a)
        if i < len(self.starts) and self.starts[i] == a + n:   # merge with the next free range
            n += self.size.pop(self.starts.pop(i))
        if i > 0 and self.starts[i - 1] + self.size[self.starts[i - 1]] == a:   # and with the previous one
            self.size[self.starts[i - 1]] += n
        else:
            self.starts.insert(i, a)
            self.size[a] = n

    def largest(self):
        return max(self.size.values(), default=0)


def pinned_empty(shape, dtype):
    """Page-locked tensor of exactly its size. torch.empty(pin_memory=True) goes through PyTorch's caching host
    allocator, which rounds a block up to the next power of two: a 36 GiB CPU tier took 64 GiB (shmem 68.7 GB, vast
    57270164, 2026-10-23) and 47 GiB was OOM-killed in a 67.7 GiB cgroup. Register ordinary memory instead
    (cudaHostRegister, the path PYTORCH_CUDA_ALLOC_CONF=pinned_use_cuda_host_register takes)."""
    t = torch.empty(shape, dtype=dtype)
    if not torch.cuda.is_available():
        return t
    nbytes = t.numel() * t.element_size()
    rc = torch.cuda.cudart().cudaHostRegister(t.data_ptr(), nbytes, 0)
    assert int(rc) == 0, f"cudaHostRegister of {nbytes} B failed: {rc}"
    return t


class Entry:
    __slots__ = ("key", "n", "pos0", "ext", "path", "writing", "fbytes", "pins", "busy", "visible", "reads", "bad", "fd")

    def __init__(self, key, n, pos0):
        self.key, self.n, self.pos0 = key, n, pos0
        self.ext = None      # CPU extents [(first row, rows)] in token order, or None (on disk only)
        self.writing = False # a disk write of it is in flight
        self.path = None     # disk file once written
        self.fbytes = 0
        self.pins = 0
        self.busy = 0
        self.visible = False
        self.reads = {}      # layer -> Future of the disk read into its CPU extents still in flight
        self.bad = False     # a disk read failed after the entry was planned
        self.fd = None       # open while its layers are being read


class Store:
    def __init__(self, n_layers, n_kv_heads, head_dim, dtype, cpu_bytes=16 << 30, disk_dir=None, disk_bytes=0,
                 read_threads=2, write_threads=2, pin_memory=True, exclusive=True, demote_bytes=4 << 30,
                 layers_per_read=8, move_on_read=True):
        self.L, self.D, self.dtype = n_layers, n_kv_heads * head_dim, dtype
        self.row_bytes = self.D * torch.empty((), dtype=dtype).element_size()
        self.tok_bytes = self.L * 2 * self.row_bytes          # one token, every layer, K and V
        self.C = int(cpu_bytes // self.tok_bytes)
        assert self.C > 0, f"CPU tier of {cpu_bytes} B holds no token of {self.tok_bytes} B"
        self.pool = pinned_empty((self.L, 2, self.C, self.D), dtype) if pin_memory else \
            torch.empty((self.L, 2, self.C, self.D), dtype=dtype)
        self.u8 = self.pool.view(-1).view(torch.uint8).numpy()   # byte view for file I/O, same memory
        self.arena = Arena(self.C)
        self.index = {}                    # key -> Entry
        self.cpu_lru = OrderedDict()       # key -> Entry with CPU extents, oldest first
        self.disk_lru = OrderedDict()      # key -> Entry with a file
        self.req_pins = {}                 # request id -> [Entry]
        self.lock = threading.RLock()
        self.disk_dir, self.disk_cap, self.disk_used = disk_dir, int(disk_bytes), 0
        if disk_dir and self.disk_cap:
            os.makedirs(disk_dir, exist_ok=True)
            for f in os.listdir(disk_dir):  # files of an earlier process: not in the index, not counted
                if f.endswith(".kv"):
                    os.remove(os.path.join(disk_dir, f))
            self.readers = ThreadPoolExecutor(read_threads, "cbe-read")
            self._rt = read_threads
            self.lpr = max(1, int(layers_per_read))   # consecutive layers of a chunk per preadv (one GIL release each)
            self.writers = ThreadPoolExecutor(write_threads, "cbe-write")
            self._wt = write_threads
        else:
            self.disk_cap = 0
        self.pending = []                  # (layer, Entry) disk reads planned in this step, not yet submitted
        # exclusive: a chunk lives in one tier (see module doc); else write-through (every stored chunk also on disk)
        self.exclusive = bool(exclusive and self.disk_cap)
        self.move = move_on_read   # exclusive: drop the disk copy of a chunk read back (else keep it: fewer writes)
        self.ahead = int(demote_bytes // self.tok_bytes)   # rows at the CPU LRU tail kept written ahead of eviction
        self.stats = {"evict_cpu": 0, "evict_disk": 0, "store_dropped": 0, "disk_dropped": 0, "disk_read_fail": 0,
                      "evict_lost": 0, "disk_moved": 0}

    # ------------------------------------------------------------------ geometry
    def kv(self, e, l):
        """[(token offset in the chunk, K rows, V rows)] of layer l of e, one per extent (views of the CPU pool)."""
        out, t = [], 0
        for a, m in e.ext:
            out.append((t, self.pool[l, 0, a:a + m], self.pool[l, 1, a:a + m]))
            t += m
        return out

    def bufs(self, e, l):
        """Byte views of layer l of e in file order: K rows of every extent, then V rows."""
        rb = self.row_bytes
        return [self.u8[((l * 2 + h) * self.C + a) * rb:((l * 2 + h) * self.C + a + m) * rb]
                for h in (0, 1) for a, m in e.ext]

    # ------------------------------------------------------------------ scheduler side
    def contains(self, key):
        with self.lock:
            e = self.index.get(key)
            return e is not None and e.visible and (e.ext is not None or e.path is not None) and not e.bad

    def pin(self, req_id, keys):
        """Pin the hits among `keys` for request req_id (replacing what the request held) and refresh their LRU
        position; returns one bool per key."""
        with self.lock:
            self.unpin(req_id)
            hits, held = [], []
            for k in keys:
                ok = self.contains(k)
                hits.append(ok)
                if ok:
                    e = self.index[k]
                    e.pins += 1
                    held.append(e)
                    if k in self.cpu_lru:
                        self.cpu_lru.move_to_end(k)
                    if k in self.disk_lru:
                        self.disk_lru.move_to_end(k)
            if held:
                self.req_pins[req_id] = held
            return hits

    def unpin(self, req_id):
        with self.lock:
            for e in self.req_pins.pop(req_id, []):
                e.pins -= 1
                self._maybe_forget(e)

    # ------------------------------------------------------------------ worker side: load
    def acquire(self, key):
        """Entry ready to copy from (CPU extents, maybe still being filled from disk: wait_layer), marked busy; None if
        it is gone or no CPU rows can be found for a disk-only entry (the caller recomputes the segment)."""
        with self.lock:
            e = self.index.get(key)
            if e is None or not e.visible or e.bad:
                return None
            if e.ext is None:
                if e.path is None:
                    return None
                e.busy += 1          # held during _alloc: its evictions / demotions must not free e's file
                ext = self._alloc(e.n)
                e.busy -= 1
                if ext is None:
                    return None
                e.ext = ext
                self.cpu_lru[key] = e
                e.busy += 1          # the reads below
                e.reads = {l: None for l in range(self.L)}
                self.pending.extend((l, e) for l in range(self.L))
            e.busy += 1
            return e

    def flush_reads(self):
        """Submit the disk reads planned in this step as ONE job: kernel readahead of every file first
        (posix_fadvise WILLNEED: the device works in parallel, no Python thread involved), then one preadv per
        (layer, entry) from the page cache, layer-major across entries (a batched blend needs layer l of all its
        requests before layer l + 1 of any). Python reader threads contend for the GIL with the host-bound layer loop:
        16 threads cost ~56 ms per 151 MB on the laptop (2026-10-19), more than synchronous reads; so the entries of a
        step are split over read_threads jobs only (one per thread, each with its own per-layer futures): one reader
        reached ~1-1.5 GB/s under load on vast 57241050, whose disk reads 0.79 GB/s with 1 thread and 2.79 GB/s with
        16 (682f7f0:results/serve2a C4 rows, logs/cal/c4_disk.log). Each preadv reads layers_per_read consecutive layers of an
        entry (the GIL is released for the whole range). On the laptop (682f7f0:src/cbe/bench_disk.py, 6 chunks = 265 MB, host-bound
        loop of 80 ms) 2 threads x 8 layers: 126 ms vs 135 ms with 1 x 1 (2026-10-23; run-to-run spread ~10 ms)."""
        with self.lock:
            if not self.pending:
                return
            ents = list(dict.fromkeys(e for _, e in self.pending))
            layers = sorted({l for l, _ in self.pending})
            self.pending = []
            groups = [ents[i::self._rt] for i in range(min(self._rt, len(ents)))]
            jobs = []
            for g in groups:
                futs = {l: Future() for l in layers}
                for e in g:
                    for l in layers:
                        if l in e.reads:
                            e.reads[l] = futs[l]
                jobs.append((g, futs))
        for g, futs in jobs:
            self.readers.submit(self._read_step, g, layers, futs)

    def _read_step(self, ents, layers, futs):
        """Every future of the step is set, whatever fails (a waiter never hangs); a failed read marks its entry bad."""
        try:
            for e in ents:
                try:
                    e.fd = os.open(e.path, os.O_RDONLY)
                    os.posix_fadvise(e.fd, 0, 0, os.POSIX_FADV_WILLNEED)
                except (OSError, TypeError):
                    e.fd = None
            runs, cur = [], []
            for l in layers:   # runs of <= lpr consecutive layers: one preadv per (run, entry)
                if cur and (l != cur[-1] + 1 or len(cur) == self.lpr):
                    runs.append(cur)
                    cur = []
                cur.append(l)
            if cur:
                runs.append(cur)
            for run in runs:
                ok = True
                for e in ents:
                    ls = [l for l in run if l in e.reads]
                    if ls:
                        ok &= self._read_layers(e, ls)
                for l in run:
                    futs[l].set_result(ok)
        finally:
            for f in futs.values():
                if not f.done():
                    for e in ents:
                        e.bad = True
                    f.set_result(False)
            for e in ents:
                if e.fd is not None:
                    os.close(e.fd)
                    e.fd = None

    def wait_layer(self, e, l):
        """Block until layer l of e is in its CPU extents; False if that read failed."""
        f = e.reads.get(l)
        if f is None and l in e.reads:   # planned, not submitted yet
            self.flush_reads()
            f = e.reads.get(l)
        if f is None:
            return not e.bad
        f.result()                   # shared by the entries of the step: e's own outcome is e.bad
        ok = not e.bad
        with self.lock:
            e.reads.pop(l, None)
            if not e.reads:
                e.busy -= 1          # all reads of the entry done
                if self.exclusive and self.move and not e.bad and e.path is not None:
                    self._drop_disk(e)   # moved up: the chunk now lives in the CPU tier only
                    self.stats["disk_moved"] += 1
        return ok

    def release(self, entries):
        """End of a load: wait for reads never waited for (outside the lock: a failing read takes it), then drop the
        busy mark; an entry whose read failed leaves both tiers."""
        for e in entries:
            for l in list(e.reads):
                self.wait_layer(e, l)
        with self.lock:
            for e in entries:
                e.busy -= 1
                if e.bad and e.busy == 0:
                    self._drop(e)
                self._maybe_forget(e)

    def drain(self):
        """Wait for every disk write (tests, shutdown)."""
        if self.disk_cap:
            self.writers.shutdown(wait=True)
            self.writers = ThreadPoolExecutor(self._wt, "cbe-write")

    # ------------------------------------------------------------------ worker side: store
    def reserve(self, key, n, pos0):
        """New entry with CPU extents for a store whose device -> host copy is about to be issued (busy, invisible),
        or None (already stored, being stored, or no room can be freed)."""
        with self.lock:
            if key in self.index:
                return None
            ext = self._alloc(n)
            if ext is None:
                self.stats["store_dropped"] += 1
                return None
            e = Entry(key, n, pos0)
            e.ext, e.busy = ext, 1
            self.index[key] = e
            self.cpu_lru[key] = e
            return e

    def commit(self, e):
        """The store copy of e is done: make it visible; write it through to disk, or (exclusive) keep the CPU LRU
        tail written ahead of eviction."""
        with self.lock:
            e.visible = True
            if self.disk_cap and not self.exclusive:
                self._write_async(e)
            e.busy -= 1
            self._demote()

    def _write_async(self, e):
        nbytes = e.n * self.tok_bytes
        if not self._fit_disk(nbytes):
            return False
        e.fbytes = nbytes
        self.disk_used += nbytes
        e.busy += 1              # the write
        e.writing = True
        self.writers.submit(self._write, e)
        return True

    def _demote(self):
        """Exclusive tiers: the oldest `ahead` rows of the CPU LRU get a disk copy (written in the background), so the
        chunk evicted next is already on disk and its rows can be freed at once."""
        if not self.exclusive:
            return
        acc = 0
        for e in list(self.cpu_lru.values()):
            if acc >= self.ahead:
                break
            acc += e.n
            if e.path is None and not e.writing and not e.reads and e.visible and not e.bad:
                if not self._write_async(e):
                    break

    # ------------------------------------------------------------------ internals
    def _alloc(self, n):
        """Extents of n free rows; evicts whole chunks, least recently used first, until they fit."""
        if n > self.C:
            return None
        while True:
            ext = self.arena.alloc(n)
            if ext is not None:
                return ext
            victim = first = None
            for v in self.cpu_lru.values():   # least recently used first; exclusive: one already on disk if any
                if v.pins == 0 and v.busy == 0:
                    first = first or v
                    if not self.exclusive or v.path is not None:
                        victim = v
                        break
            victim = victim or first
            if victim is None:
                return None
            if self.exclusive and victim.path is None:
                self.stats["evict_lost"] += 1      # the demotion fell behind: this chunk leaves the store
            self._free_cpu(victim)
            self.stats["evict_cpu"] += 1
            self._maybe_forget(victim)
            self._demote()

    def _free_cpu(self, e):
        del self.cpu_lru[e.key]
        self.arena.free(e.ext)
        e.ext = None

    def _fit_disk(self, nbytes):
        while self.disk_used + nbytes > self.disk_cap:
            victim = next((v for v in self.disk_lru.values() if v.pins == 0 and v.busy == 0), None)
            if victim is None:
                self.stats["disk_dropped"] += 1
                return False
            del self.disk_lru[victim.key]
            try:
                os.remove(victim.path)
            except FileNotFoundError:
                pass
            self.disk_used -= victim.fbytes
            victim.path, victim.fbytes = None, 0
            self.stats["evict_disk"] += 1
            self._maybe_forget(victim)
        return True

    def _drop(self, e):
        if e.ext is not None:
            self._free_cpu(e)
        if e.path is not None:
            self._drop_disk(e)

    def _drop_disk(self, e):
        self.disk_lru.pop(e.key, None)
        try:
            os.remove(e.path)
        except FileNotFoundError:
            pass
        self.disk_used -= e.fbytes
        e.path, e.fbytes = None, 0

    def _maybe_forget(self, e):
        if e.ext is None and e.path is None and e.busy == 0 and e.pins == 0 and self.index.get(e.key) is e:
            del self.index[e.key]

    def _write(self, e):
        path = os.path.join(self.disk_dir, e.key.hex() + ".kv")
        try:
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
            try:  # layer-major: K then V rows of layer l, then layer l + 1 (one read per layer, _read_layer)
                for l in range(self.L):  # e is busy: its rows are neither evicted nor rewritten meanwhile
                    bufs = self.bufs(e, l)
                    want = sum(len(b) for b in bufs)
                    if os.writev(fd, bufs) != want:
                        raise OSError("short write")
                # written pages need not stay cached; DONTNEED drops only clean pages, so write them back first:
                # dirty page cache counts in the container's memory cgroup next to the pinned CPU tier, and the
                # exclusive tiers write ~2.6x more (likely OOM kill, rc 137, job slo on 57241050, 2026-10-23)
                os.fdatasync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            ok = True
        except OSError:
            ok = False
        with self.lock:
            e.writing = False
            if ok:
                e.path = path
                self.disk_lru[e.key] = e
            else:
                self.disk_used -= e.fbytes
                e.fbytes = 0
            e.busy -= 1
            self._maybe_forget(e)

    def _read_layers(self, e, ls):
        """Consecutive layers ls of e: the file is layer-major (_write), so they are one contiguous range, read with
        one preadv into the K and V rows of its CPU extents (the GIL is released for the whole range)."""
        try:
            if e.fd is None:
                raise OSError(f"cannot open {e.path}")
            assert ls == list(range(ls[0], ls[0] + len(ls)))
            bufs = [b for l in ls for b in self.bufs(e, l)]
            want = sum(len(b) for b in bufs)
            got = os.preadv(e.fd, bufs, ls[0] * (want // len(ls)))
            if got != want:
                raise OSError(f"short read {got} of {want}")
            return True
        except (OSError, TypeError):
            with self.lock:
                e.bad = True
                self.stats["disk_read_fail"] += 1
            return False

    def close(self):
        if self.disk_cap:
            self.readers.shutdown(wait=True)
            self.writers.shutdown(wait=True)


def done_future(v=True):
    f = Future()
    f.set_result(v)
    return f
