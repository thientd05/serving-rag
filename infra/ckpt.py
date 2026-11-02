"""Crash-safe, resumable result logging. Every experiment script records results through this.

Layout: results/<exp>/<utc>-<host>-<pid>.jsonl, one file per process run.
  - A run only ever appends to its own file, so copying result dirs between laptop and
    remote (infra/remote.py push/pull) can never clobber rows written elsewhere.
  - Each row is flushed + fsynced before the next item starts: a crash, power loss or
    preemption loses at most the item in flight.
  - Finished keys = union over all files in the dir, so a restart on the same or another
    machine skips everything already done. A torn last line (writer died mid-write) is skipped.
  - The first line of each file is a {"_meta": ...} row: host, GPU, driver, PCIe link, argv.

    from infra.ckpt import Ledger
    led = Ledger("moe_microbench", meta={"h2d_gbps": 25.4})
    for key, cfg in led.todo(configs, key=lambda c: f"{c['dtype']}-t{c['tokens']}-rep{c['rep']}"):
        led.add(key, {"ms": bench(cfg), **cfg})
    rows = led.rows()   # every finished row, for analysis

Large outputs (tensors, KV dumps, nsys reports) go through atomic_write(), never a bare open(..., "wb").

Invalidating rows found wrong after the fact: append {"_key": ..., "_t": ..., "reason": ...} (the row's own _t) to
results/<exp>/_invalid.jsonl. Rows are never deleted; an invalidated row counts as not done (so it is re-run, and the
re-run row with the same key is valid) and rows() leaves it out.
"""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _gpu_meta():
    q = "name,driver_version,pcie.link.gen.max,pcie.link.width.max,memory.total"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.splitlines() or None


def machine_meta():
    return {"host": socket.gethostname(), "vast_id": os.environ.get("CONTAINER_ID"),
            "gpu": _gpu_meta(), "argv": sys.argv, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _read_jsonl(path):
    rows, torn = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                torn += 1  # only possible on the last line of a run that died mid-write
    return rows, torn


def invalid_keys(exp_dir):
    p = Path(exp_dir) / "_invalid.jsonl"
    if not p.exists():
        return set()
    return {(r["_key"], r["_t"]) for r in _read_jsonl(p)[0]}


class Ledger:
    def __init__(self, exp, meta=None, results_dir=RESULTS):
        self.dir = Path(results_dir) / exp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {**machine_meta(), **(meta or {})}
        self._f = None
        self._done = {}
        self.invalid = invalid_keys(self.dir)
        for p in sorted(self.dir.glob("*.jsonl")):
            if p.name == "_invalid.jsonl":
                continue
            rows, torn = _read_jsonl(p)
            if torn:
                print(f"[ckpt] {p.name}: skipped {torn} torn line(s)", file=sys.stderr)
            for r in rows:
                if "_key" in r and (r["_key"], r.get("_t")) not in self.invalid:
                    self._done[r["_key"]] = r

    def done(self, key):
        return key in self._done

    def todo(self, items, key):
        """Yield (key, item) for items not finished yet; prints how many are skipped."""
        items = list(items)
        pending = [(key(it), it) for it in items if key(it) not in self._done]
        if len(pending) < len(items):
            print(f"[ckpt] {self.dir.name}: {len(items) - len(pending)}/{len(items)} done, resuming", file=sys.stderr)
        yield from pending

    def add(self, key, row):
        if self._f is None:  # create the file lazily so runs with nothing to do leave no empty files
            name = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{socket.gethostname()}-{os.getpid()}.jsonl"
            self._f = open(self.dir / name, "a", encoding="utf-8")
            self._write({"_meta": self.meta})
        row = {"_key": key, "_t": round(time.time(), 3), **row}
        self._write(row)
        self._done[key] = row

    def _write(self, obj):
        self._f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def rows(self):
        return list(self._done.values())

    def close(self):
        if self._f:
            self._f.close()
            self._f = None


def atomic_write(path, data):
    """Write bytes/str so readers see either the old file or the complete new one, never a partial one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
