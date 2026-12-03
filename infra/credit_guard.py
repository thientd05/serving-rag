"""Keep results safe and stop paying before the vast credit runs out (runs on the laptop, detached from any interactive session).

  setsid nohup python3 infra/credit_guard.py --min 0.75 --every 600 >> logs/credit_guard.log 2>&1 &

Every --every seconds: pull results/ + logs/ of every running instance to the laptop (remote.py pull, --update,
nothing deleted), then read the credit. When credit <= --min: pull once more, destroy every instance, exit.
Margin: --min 0.75 at $0.41/h is ~1.8 h of runtime, far more than one pull + destroy needs.
Results are resumable: every experiment writes through infra/ckpt.py Ledger with keys fixed by its config, so a
later rerun on a fresh instance (`remote.py push` sends the laptop's results first) only does the missing part.
Needs the laptop on; if it is off, the instance's own autostop (remote.py, 20 min after the last job) still applies.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "infra"))
import rent  # noqa: E402


def log(msg):
    print(f"[credit_guard {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def pull(iid):
    r = subprocess.run([sys.executable, str(ROOT / "infra/remote.py"), "--id", str(iid), "pull"],
                       capture_output=True, text=True, timeout=1800)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=float, default=0.75, help="destroy all instances at or below this credit ($)")
    ap.add_argument("--every", type=int, default=600, help="seconds between checks")
    a = ap.parse_args()
    log(f"start: min ${a.min:.2f}, every {a.every}s")
    while True:
        try:
            insts = rent.vast("show", "instances") or []
            ids = [i["id"] for i in insts]
            pulled = {i: pull(i) for i in ids if any(x["id"] == i and x.get("actual_status") == "running" for x in insts)}
            credit = rent.vast("show", "user")["credit"]
            rate = sum(i.get("dph_total", 0) for i in insts)
            log(f"credit ${credit:.2f}, {len(ids)} instance(s) ${rate:.3f}/h, pulled {pulled}")
            if not ids:
                log("no instance left: exit")
                return
            if credit <= a.min:
                log(f"credit ${credit:.2f} <= ${a.min:.2f}: final pull, then destroy {ids}")
                for i in ids:
                    ok = any(pull(i) for _ in range(3))
                    log(f"final pull {i}: {'ok' if ok else 'FAILED 3x (destroying anyway: credit)'}")
                for i in ids:
                    subprocess.run(["vastai", "destroy", "instance", str(i), "-y"])
                log("destroyed; exit")
                return
        except (Exception, SystemExit) as e:  # a failed check (rent.vast exits on CLI errors) must not kill the guard
            log(f"check failed: {e!r}")
        time.sleep(a.every)


if __name__ == "__main__":
    main()
