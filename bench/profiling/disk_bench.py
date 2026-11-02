"""Read bandwidth of the container disk in LMCache's pattern (archive/lmcache_proto/reports/p2a.md §10): one file per layer object, ~1 MiB
each (a ~512-token segment x 2048 B per token per layer = 4 KV heads x 128 x 2 (K, V) x 2 B), read by a thread pool
(blend/fix2a.py get_objects, BLEND_DISK_THREADS). The page cache is dropped per file with posix_fadvise(DONTNEED)
after fsync, so reads hit the device (drop_caches needs root on the host). The vast listing is not trusted
(CLAUDE.md): this number decides whether the CPU + disk Fig. 14 run goes on.

  python bench/disk_bench.py --dir /root/kv_disk_bench --gib 16 --min-gbs 1.5     # exit 3 below --min-gbs
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Ledger, env_meta  # noqa: E402

FILE = 1 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/kv_disk_bench")
    ap.add_argument("--gib", type=float, default=16)
    ap.add_argument("--threads", default="1,4,16")
    ap.add_argument("--min-gbs", type=float, default=1.5)
    a = ap.parse_args()
    d = Path(a.dir)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    n = int(a.gib * 1024)
    buf = os.urandom(FILE)
    t0 = time.perf_counter()
    for i in range(n):
        fd = os.open(d / f"{i}.pt", os.O_CREAT | os.O_WRONLY, 0o644)
        os.write(fd, buf)
        os.close(fd)
    os.sync()
    w = n * FILE / (time.perf_counter() - t0) / 1e9
    for i in range(n):
        fd = os.open(d / f"{i}.pt", os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    led = Ledger("disk_bench", meta={**env_meta(), "dir": a.dir, "file_bytes": FILE, "files": n})
    res = {"write_gbs": w}
    order = list(range(n))
    for th in [int(x) for x in a.threads.split(",")]:
        bufs = [bytearray(FILE) for _ in range(th)]

        def rd(i):
            with open(d / f"{i}.pt", "rb", buffering=0) as f:
                f.readinto(bufs[i % th])
            fd = os.open(d / f"{i}.pt", os.O_RDONLY)  # drop again: the next thread count must hit the device too
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)

        part = order[: n // len(a.threads.split(","))] if th == 1 else order
        t0 = time.perf_counter()
        with ThreadPoolExecutor(th) as ex:
            list(ex.map(rd, part))
        res[f"read_gbs_t{th}"] = len(part) * FILE / (time.perf_counter() - t0) / 1e9
    led.add(f"disk-{os.environ.get('CONTAINER_ID', 'local')}-{int(time.time())}", res)
    led.close()
    print("[disk_bench] " + " ".join(f"{k} {v:.2f}" for k, v in res.items()) + " GB/s", flush=True)
    shutil.rmtree(d, ignore_errors=True)
    best = max(v for k, v in res.items() if k.startswith("read"))
    if best < a.min_gbs:
        print(f"GUARD DISK: best read {best:.2f} GB/s < {a.min_gbs} GB/s", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
