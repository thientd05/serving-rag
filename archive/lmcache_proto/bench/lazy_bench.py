"""Laptop GPU check of part lazy (blend/fix2a.py LazyLayers + flush_reads) before renting: does the per-layer disk
read really hide behind the layer loop? Real files on the local disk (page cache dropped with posix_fadvise), the real
PagedLoader (b1 overlap), a dummy GPU op per layer standing in for the blend of one layer (~4 ms: 180 ms blend window
/ 48 layers under load on 56438516, reports/bottlenecks.md §5). No model, no vLLM.

  .venv/bin/python bench/lazy_bench.py --dir <scratch dir> [--reqs 2] [--tokens 2700]

Prints the loop time with all KV already in RAM (floor), with sync reads (read all, then loop: the 2d runs) and
with lazy reads; lazy should be close to the floor when the per-layer read time < the per-layer compute.
"""
import argparse
import os
import shutil
import statistics as st
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from blend import fix2a as F2  # noqa: E402

NL, NKV, HD = 48, 4, 128  # Qwen3-30B-A3B (CLAUDE.md)


class Meta:
    def __init__(self, n):
        self.cached_positions = torch.arange(n)


class Obj:
    """Stand-in for an LMCache MemoryObj: pinned [2, n, NKV*HD] fp16 tensor, byte view, metadata."""

    def __init__(self, n):
        self.tensor = torch.empty(2, n, NKV * HD, dtype=torch.float16).pin_memory()
        self.byte_array = memoryview(self.tensor.numpy()).cast("B")
        self.metadata = Meta(n)

    def ref_count_down(self):
        pass


class DiskMeta:
    def __init__(self, path, n):
        self.path, self.cached_positions = path, torch.arange(n)


class Disk:
    """The parts of LocalDiskBackend that _read_layer uses (read_file as in local_disk_backend.py:799-816)."""

    def __init__(self):
        self.dict, self.disk_lock = {}, threading.Lock()
        self.cache_policy = type("P", (), {"update_on_hit": staticmethod(lambda k, d: None)})()

    def read_file(self, key, buffer, path):
        with open(path, "rb") as f:
            f.readinto(buffer)


def drop(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reqs", type=int, default=2, help="requests blended in one step (B6)")
    ap.add_argument("--tokens", type=int, default=2700, help="loaded tokens per request (MuSiQue extended ~2.7K)")
    ap.add_argument("--seg", type=int, default=512)
    ap.add_argument("--layer-ms", type=float, default=4.0)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--launch-ops", type=int, default=0,
                    help="tiny GPU ops per layer: a host-bound layer loop like the real blend (GPU busy 42%%, H4)")
    a = ap.parse_args()
    need = 4 * a.reqs * a.tokens * 2048 * NL  # files + ~3 live pinned copies, 2048 B per token per layer
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024
    if need > avail // 2:  # the laptop has 7 GB; an OOM on 2026-10-19 killed another process of the user
        sys.exit(f"needs ~{need / 1e9:.1f} GB, only {avail / 1e9:.1f} GB available: lower --reqs/--tokens")
    if os.environ.get("BENCH_SWITCH_MS"):
        sys.setswitchinterval(float(os.environ["BENCH_SWITCH_MS"]) / 1e3)
    dev = torch.device("cuda")
    d = Path(a.dir)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    disk = Disk()
    segs_per_req = (a.tokens + a.seg - 1) // a.seg
    reqs = []  # per request: [(start, end, keys)]
    for r in range(a.reqs):
        segs, s = [], 0
        for j in range(segs_per_req):
            n = min(a.seg, a.tokens - s)
            keys = []
            for l in range(NL):
                k = f"r{r}s{j}l{l}"
                path = d / f"{k}.pt"
                o = Obj(n)
                o.tensor.normal_()
                with open(path, "wb") as f:
                    f.write(o.byte_array)
                disk.dict[k] = DiskMeta(str(path), n)
                keys.append(k)
            segs.append((s, s + n, keys))
            s += n
        reqs.append(segs)
    os.sync()
    paths = [m.path for m in disk.dict.values()]
    mb = sum(os.path.getsize(p) for p in paths) / 1e6
    T = a.tokens * a.reqs
    kv = [torch.zeros(T // 16 + 1, 16, NKV, 2 * HD, dtype=torch.float16, device=dev) for _ in range(NL)]
    w = torch.randn(512, 512, device=dev, dtype=torch.float16)  # GTX 1650: no tensor cores, 4096^2 took 415 ms
    x = torch.randn(512, 512, device=dev, dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        x @ w
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / 200 * 1e3
    reps = max(1, round(a.layer_ms / per))

    z = torch.zeros(8, device=dev)

    def plans_for(mode):
        """mode ram: objects already filled; sync / lazy: through LazyLayers with real reads."""
        plans, base = [], 0
        for r, segs in enumerate(reqs):
            p = F2.Plan(f"r{r}", list(range(a.tokens)), torch.arange(base, base + a.tokens))
            for s, e, keys in segs:
                objs = [Obj(e - s) for _ in keys]
                if mode == "ram":
                    for k, o in zip(keys, objs):
                        disk.read_file(k, o.byte_array, disk.dict[k].path)
                    p.hits.append((s, e, objs))
                    continue
                lz = F2.LazyLayers(objs, list(range(NL)), p, disk, keys, wait=True)
                F2._pending_reads.extend((l, lz, disk, keys[l], objs[l], disk.dict[keys[l]]) for l in range(NL))
                p.hits.append((s, e, lz))
            plans.append(p)
            base += a.tokens
        return plans

    def run(mode):
        import gc
        gc.collect()
        plans = plans_for(mode)
        drop(paths)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        F2.flush_reads()
        if mode == "sync":
            for p in plans:
                for _, _, lz in p.hits:
                    list(lz)
        ld = F2.PagedLoader(plans, kv, lambda o, n, k: None, NL, NKV, HD, overlap=True)
        y = x
        for l in range(NL):
            K, V = ld.layer(l)
            for _ in range(reps):
                y = y @ w
            for _ in range(a.launch_ops):  # host-bound: launch cost >> kernel time
                z.add_(1)
            y[0, :8].add_(K[0, 0, :8])  # depend on the loaded layer
            ld.done(l)
        torch.cuda.synchronize()
        out = time.perf_counter() - t0, sum(p.disk_s for p in plans)
        del ld, plans
        return out

    for mode in ("ram", "sync", "lazy"):
        run(mode)  # warm-up
    res = {m: [run(m) for _ in range(a.trials)] for m in ("ram", "sync", "lazy")}
    print(f"[lazy_bench] {a.reqs} requests x {a.tokens} tokens, {len(paths)} files, {mb:.0f} MB per step, "
          f"dummy layer {reps * per:.1f} ms x {NL}, {F2.os.environ.get('BLEND_DISK_THREADS', '16')} threads")
    for m, v in res.items():
        print(f"  {m:5s} loop {st.median(t for t, _ in v) * 1e3:7.1f} ms (min {min(t for t, _ in v) * 1e3:.1f}), "
              f"host blocked on disk {st.median(b for _, b in v) * 1e3:6.1f} ms")
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
