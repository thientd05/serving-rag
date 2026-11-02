"""Laptop check of the cbe disk tier against a host-bound layer loop (the real blend: GPU busy ~42%, H4): are the
reads hidden without taking the loop's time (GIL)? 16 Python reader threads lose ~56 ms per 151 MB to the GIL in
the same loop on this laptop (2026-10-19), hence one reader job per step with kernel readahead.

  .venv/bin/python -m cbe.bench_disk --dir <scratch> [--chunks 6 --tokens 450 --launch-ops 300]

Modes: ram (KV already in the CPU pool: the floor), sync (all layers read before the loop), lazy (cbe: kernel readahead,
one reader job per step, the loop waits per layer).
"""
import argparse
import os
import shutil
import statistics as st
import sys
import time

import torch

from cbe.store import Entry, Store

NL, NKV, HD = 48, 4, 128


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=450)
    ap.add_argument("--layer-ms", type=float, default=1.0)
    ap.add_argument("--launch-ops", type=int, default=300)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--read-threads", type=int, default=2)
    ap.add_argument("--layers-per-read", type=int, default=8)
    a = ap.parse_args()
    S = a.tokens
    per = NL * 2 * S * NKV * HD * 2
    need = 3 * a.chunks * per
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024
    if need > avail // 2:  # 7 GB laptop; an OOM on 2026-10-19 killed another process of the user
        sys.exit(f"needs ~{need / 1e9:.1f} GB, {avail / 1e9:.1f} GB available")
    shutil.rmtree(a.dir, ignore_errors=True)
    wdir = a.dir.rstrip("/") + "_w"   # a Store removes the .kv files it finds in its dir: write elsewhere, move after
    shutil.rmtree(wdir, ignore_errors=True)
    w = Store(NL, NKV, HD, torch.bfloat16, cpu_bytes=a.chunks * per, disk_dir=wdir, disk_bytes=4 * a.chunks * per,
              exclusive=False, pin_memory=False)
    keys = [f"c{i}".encode() for i in range(a.chunks)]
    for k in keys:
        e = w.reserve(k, a.tokens, 0)
        for a_, m_ in e.ext:
            w.pool[:, :, a_:a_ + m_].normal_()
        w.commit(e)
    w.drain()
    files = {k: (w.index[k].path, w.index[k].fbytes) for k in keys}
    mb = sum(f for _, f in files.values()) / 1e6
    del w
    st_ = Store(NL, NKV, HD, torch.bfloat16, cpu_bytes=a.chunks * per, read_threads=a.read_threads,
                layers_per_read=a.layers_per_read, disk_dir=a.dir,
                disk_bytes=4 * a.chunks * per, pin_memory=True, exclusive=False)
    for k, (p_, n_) in list(files.items()):
        files[k] = (os.path.join(a.dir, os.path.basename(p_)), n_)
        shutil.move(p_, files[k][0])
    shutil.rmtree(wdir, ignore_errors=True)
    dev = torch.device("cuda")
    z = torch.zeros(8, device=dev)
    m = torch.randn(512, 512, device=dev, dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        m @ m
    torch.cuda.synchronize()
    reps = max(1, round(a.layer_ms / ((time.perf_counter() - t0) / 100 * 1e3)))
    K = torch.empty(a.chunks * S, NKV * HD, dtype=torch.bfloat16, device=dev)

    def reset():
        for k in keys:
            e = st_.index.get(k)
            if e is not None and e.ext is not None:
                st_._free_cpu(e)
            if e is None:
                e = Entry(k, a.tokens, 0)
                e.path, e.fbytes, e.visible = files[k][0], files[k][1], True
                st_.index[k] = e
                st_.disk_lru[k] = e
            fd = os.open(e.path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)

    def run(mode):
        reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ents = [st_.acquire(k) for k in keys]
        st_.flush_reads()
        blocked = 0.0
        if mode in ("sync", "ram"):
            tb = time.perf_counter()
            for e in ents:
                for l in range(NL):
                    st_.wait_layer(e, l)
            blocked = time.perf_counter() - tb
            if mode == "ram":  # the floor: reads done and not timed
                torch.cuda.synchronize()
                t0 = time.perf_counter()
        y = m
        for l in range(NL):
            for j, e in enumerate(ents):
                if mode == "lazy":
                    tb = time.perf_counter()
                    st_.wait_layer(e, l)
                    blocked += time.perf_counter() - tb
                for t, k, _ in st_.kv(e, l):
                    K[j * S + t:j * S + t + k.shape[0]].copy_(k, non_blocking=True)
            for _ in range(reps):
                y = y @ m
            for _ in range(a.launch_ops):
                z.add_(1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        st_.release(ents)
        return dt, (0.0 if mode == "ram" else blocked)

    for mode in ("ram", "sync", "lazy"):
        run(mode)
    res = {mode: [run(mode) for _ in range(a.trials)] for mode in ("ram", "sync", "lazy")}
    print(f"[cbe.bench_disk] {a.chunks} chunks x {a.tokens} tokens = {mb:.0f} MB, layer {reps} matmuls + "
          f"{a.launch_ops} launches x {NL}, readers {a.read_threads} x {a.layers_per_read} layers/read + kernel readahead")
    for mode, v in res.items():
        print(f"  {mode:5s} loop {st.median(t for t, _ in v) * 1e3:7.1f} ms (min {min(t for t, _ in v) * 1e3:.1f}), "
              f"host blocked on disk {st.median(b for _, b in v) * 1e3:6.1f} ms")
    st_.close()
    shutil.rmtree(a.dir, ignore_errors=True)


if __name__ == "__main__":
    main()
