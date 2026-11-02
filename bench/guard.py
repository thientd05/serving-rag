"""Stop-and-fix invariants of phase 2a (PLAN.md §2a.2). A broken invariant prints "GUARD <I#>: ..." and exits with
code 3; infra/job.sh does not retry code 3 and infra/watch_events.sh reports the line.

  I1  tokens loaded = tokens the lookup reported, per request          -> blend/fix2a.py blend_step (in the engine)
  I2  no blend output with TTFT < 0.1 s or empty text; the hit part never covers the query segment
  I3  sliding F1 over 50 requests: blend not below full (same requests) by more than 0.15
  I4  no "Double unpin" / "Mismatch in tokens" / "skip blend" / Traceback / CPU store giving up / leaked MemoryObj in
      the log. NOT "Failed to batched allocate": LMCache logs it on every allocation attempt in a full store right
      before it evicts (LMC v1/memory_management.py:1540-1550 -> tensor_memory_allocator.py:155-160 returns None ->
      local_cpu_backend.py:795-840 evicts and retries; 149 566 such lines in logs/ of phase 1). It is counted only.
  I5  after warm-up, measured chunk hit rate >= 0.8 x the LRU simulation (bench/sim_store.py) at the same store size

  python3 bench/guard.py logscan logs/<job>.log [--from-line N]     # I4 over a log (also run by bench/run_2a.sh)
"""
import json
import logging
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FATAL = re.compile(r"Double unpin|Mismatch in tokens|skip blend|Traceback|CPU store under pressure|"
                   r"being garbage collected with ref_count|^GUARD ")
COUNTED = re.compile(r"Failed to batched allocate")


def fail(inv, msg):
    print(f"GUARD {inv}: {msg}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(3)


class LogGuard(logging.Handler):
    """In-process I4: attached to the lmcache logger; a fatal message stops the run at once."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.counted = 0

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:  # a broken log call must not hide the run
            return
        if COUNTED.search(msg):
            self.counted += 1
        elif FATAL.search(msg):
            fail("I4", msg[:300])


def install_log_guard():
    h = LogGuard()
    logging.getLogger("lmcache").addHandler(h)
    return h


def check_output(tag, i, ttft, text, system):
    """I2 (output part), blend only: prefix caching can legitimately answer in < 0.1 s when vLLM's APC holds all
    but the query (2Wiki prefix request 1093 on 56438516: 0.098 s)."""
    if system not in ("blend", "cbe"):
        return
    if ttft is not None and ttft < 0.1:
        fail("I2", f"{tag} request {i}: TTFT {ttft:.3f} s < 0.1 s (A10/A10b symptom)")
    if not text.strip():
        fail("I2", f"{tag} request {i}: empty output")


def check_f1_window(tag, rows, full_rows, win=100, tol=0.15):
    """I3: rows / full_rows: {idx: f1}. Every window of `win` consecutive common indices.
    win 100, not the 50 of PLAN.md §2a.2: per-request F1 differences have sd ~0.35, so a 50-request mean has sd ~0.05
    and some of ~100 sliding windows fall 0.15 below even without any KV error (2Wiki blend 1260..1309: -0.133 before
    and -0.159 after the store change with 46/50 identical outputs, 2026-10-18). Garbage KV gives F1 ~ 0, far below."""
    common = sorted(set(rows) & set(full_rows))
    if len(common) < win:
        return
    for a in range(0, len(common) - win + 1, max(1, win // 5)):
        w = common[a:a + win]
        d = sum(rows[i] for i in w) / win - sum(full_rows[i] for i in w) / win
        if d < -tol:
            fail("I3", f"{tag}: F1 over requests {w[0]}..{w[-1]} is {d:+.3f} vs full (> {tol} lower)")


def sim_hit(ds, store_gib, lo, hi, workload="extended"):
    """bench/sim_store.py chunk hit rate (per-segment lookup) for requests [lo, hi)."""
    sys.path.insert(0, str(ROOT / "bench"))
    import sim_store
    reqs = [json.loads(l)["chunk_ids"] for l in open(ROOT / "data/workload" / ds / f"{workload}.jsonl")]
    cap = int(store_gib * 1024 / sim_store.MIB_PER_CHUNK)
    return sim_store.simulate(reqs, cap, lo, hi)[0]


def check_hit_rate(tag, measured, simulated, frac=0.8):
    """I5."""
    if measured < frac * simulated:
        fail("I5", f"{tag}: chunk hit rate {measured:.1%} < {frac} x simulated {simulated:.1%} (A16/A17/A22?)")


def logscan(path, from_line=0):
    bad, counted = [], 0
    with open(path, errors="replace", newline="\n") as f:  # count lines as wc -l does (\r of progress bars)
        for n, line in enumerate(f):
            if n < from_line:
                continue
            if COUNTED.search(line):
                counted += 1
            elif FATAL.search(line):
                bad.append(f"{n + 1}: {line.rstrip()[:300]}")
    return bad, counted


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "logscan":
        start = int(sys.argv[sys.argv.index("--from-line") + 1]) if "--from-line" in sys.argv else 0
        bad, counted = logscan(sys.argv[2], start)
        print(f"[guard] logscan {sys.argv[2]} from line {start}: {len(bad)} fatal, "
              f"{counted} 'Failed to batched allocate' (counted only)")
        for b in bad[:20]:
            print("  " + b)
        if bad:
            print(f"GUARD I4: {len(bad)} fatal line(s) in {sys.argv[2]}", flush=True)
            sys.exit(3)
    else:
        sys.exit(__doc__)
