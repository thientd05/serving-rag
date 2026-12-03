"""Stop-and-fix invariants. A broken invariant prints "GUARD <I#>: ..." and exits with code 3; infra/job.sh does not
retry code 3 and infra/watch_events.sh reports the line.

  I3  sliding F1 window: a system not below full (same requests) by more than 0.15
  I4  no Traceback / GUARD line in the job log (logscan)
  S1  (bench/serving/serve2a.py sanity) the configuration does not break the model

  python3 bench/guard.py logscan logs/<job>.log [--from-line N]     # I4 over a log (682f7f0:scripts/jobs/run_slo.sh)
"""
import os
import re
import sys

FATAL = re.compile(r"Traceback|^GUARD ")


def fail(inv, msg):
    print(f"GUARD {inv}: {msg}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(3)


def check_f1_window(tag, rows, full_rows, win=100, tol=0.15):
    """I3: rows / full_rows: {idx: f1}. Every window of `win` consecutive common indices.
    win 100, not 50: per-request F1 differences have sd ~0.35, so a 50-request mean has sd ~0.05 and some of ~100
    sliding windows fall 0.15 below by chance. Garbage output gives F1 ~ 0, far below."""
    common = sorted(set(rows) & set(full_rows))
    if len(common) < win:
        return
    for a in range(0, len(common) - win + 1, max(1, win // 5)):
        w = common[a:a + win]
        d = sum(rows[i] for i in w) / win - sum(full_rows[i] for i in w) / win
        if d < -tol:
            fail("I3", f"{tag}: F1 over requests {w[0]}..{w[-1]} is {d:+.3f} vs full (> {tol} lower)")


def logscan(path, from_line=0):
    bad = []
    with open(path, errors="replace", newline="\n") as f:  # count lines as wc -l does (\r of progress bars)
        for n, line in enumerate(f):
            if n >= from_line and FATAL.search(line):
                bad.append(f"{n + 1}: {line.rstrip()[:300]}")
    return bad


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "logscan":
        start = int(sys.argv[sys.argv.index("--from-line") + 1]) if "--from-line" in sys.argv else 0
        bad = logscan(sys.argv[2], start)
        print(f"[guard] logscan {sys.argv[2]} from line {start}: {len(bad)} fatal")
        for b in bad[:20]:
            print("  " + b)
        if bad:
            print(f"GUARD I4: {len(bad)} fatal line(s) in {sys.argv[2]}", flush=True)
            sys.exit(3)
    else:
        sys.exit(__doc__)
