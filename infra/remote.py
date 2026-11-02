#!/usr/bin/env python3
"""Run resumable jobs on the rented vast instance and keep results safe on the laptop.

Jobs run detached on the remote (setsid + nohup), so closing the laptop or losing SSH does not
kill them. If the container restarts (interruptible pause/resume, host reboot), the onstart
hook infra/autoresume.sh relaunches unfinished jobs, and each job resumes from its results
(infra/ckpt.py). Results flow remote -> laptop with `pull`; nothing is ever deleted on either side.

  python3 infra/remote.py run moe -- python3 bench/moe_microbench.py   # push code, launch job "moe"
  python3 infra/remote.py status                                        # jobs, last log lines
  python3 infra/remote.py pull                                          # results/ + logs/ -> laptop
  python3 infra/remote.py watch --every 5 --down                        # pull every 5 min; when all
                                                                        # jobs finished: pull, rent.py down
  python3 infra/remote.py push                                          # code (+ results the remote lacks)

After the laptop was off: `status` (or `rent.py status`). If the instance was autostopped
(infra/job.sh), `vastai start instance <id>`, then `pull`, then `rent.py down`.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rent  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RDIR = "/root/serving-rag"
SSH_OPTS = ["-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "StrictHostKeyChecking=accept-new"]
LEAN_EXCLUDES = ["data/quality", "data/raw/*.json", "data/raw/*.jsonl", "chunk_emb.npy", "similar_*.jsonl",
                 "figures", "report.html", "reports", "docs", "blend", "PLAN.md"]
# src/ (cbe, ref, tqgqa: 0.3 MB) is always pushed since 2026-11-02: setup_remote.sh `pip install -e .` needs every
# package directory of pyproject.toml
# PUSH_R15=1 (round 1.5, scripts/jobs/run_r15.sh): lean + its two datasets + blend/; results/ is never read, so not pushed.
# rsync applies the first matching rule, so the includes come before data/quality/* and LEAN_EXCLUDES' data/quality
R15_INCLUDES = ["data/quality/", "data/quality/musique_r15.jsonl", "data/quality/wikimqa_r15.jsonl",
                "data/quality/r15_meta.json"]
R15_BLEND = "archive/lmcache_proto/blend"


def push_filters():
    """rsync filter args of the code push (PUSH_LEAN / PUSH_R15 from the environment)."""
    f = [f"--exclude={e}" for e in EXCLUDES]
    if os.environ.get("PUSH_R15") == "1":
        f += [f"--include={i}" for i in R15_INCLUDES] + ["--exclude=data/quality/*"]
    if os.environ.get("PUSH_LEAN") == "1" or os.environ.get("PUSH_R15") == "1":
        f += [f"--exclude={e}" for e in LEAN_EXCLUDES]
    return f
# never shipped by push: big or remote-generated (results go separately, without overwriting)
EXCLUDES = [".venv", ".venv-*", "venv", "archive", "third_party", "models", "kv_cache", "__pycache__", "*.nsys-rep", "*.sqlite", "build",
            "jobs", "logs", "results", ".claude", ".vscode", ".*_r15_emb.npz", "*.egg-info"]
BOOTSTRAP = ("(command -v rsync >/dev/null && python3 -m pip --version >/dev/null 2>&1) || (apt-get update -qq && "
             "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync python3-pip >/dev/null); "
             "command -v vastai >/dev/null || python3 -m pip install -q vastai")


class Remote:
    def __init__(self, iid=None):
        insts = rent.vast("show", "instances") or []
        if iid:
            insts = [i for i in insts if i["id"] == iid]
        if not insts:
            sys.exit("no instance (rent one with `infra/rent.py up <profile>`)")
        if len(insts) > 1:
            sys.exit(f"several instances {[i['id'] for i in insts]}; pass --id")
        self.inst = insts[0]
        self.iid = self.inst["id"]
        if self.inst.get("actual_status") != "running":
            sys.exit(f"instance {self.iid} is '{self.inst.get('actual_status')}', not running. "
                     f"Results stay on its disk: `vastai start instance {self.iid}`, then pull.")
        *ssh, self.target = rent.ssh_cmd(self.iid).split()
        self.ssh = ssh + SSH_OPTS

    def sh(self, script, check=True, capture=False):
        r = subprocess.run(self.ssh + [self.target, script], text=True, capture_output=capture)
        if check and r.returncode:
            sys.exit(f"remote command failed (rc={r.returncode}): {script}\n{r.stderr if capture else ''}")
        return r

    def rsync(self, src, dst, *extra):
        cmd = ["rsync", "-az", "--out-format=%n", "-e", shlex.join(self.ssh), *extra, src, dst]
        r = subprocess.run(cmd, text=True, capture_output=True)
        if r.returncode:
            sys.exit(f"rsync failed (rc={r.returncode}):\n{r.stderr}")
        return [f for f in r.stdout.split() if not f.endswith("/")]

    def push(self):
        self.sh(BOOTSTRAP)
        self.sh(f"mkdir -p {RDIR}/results {RDIR}/jobs {RDIR}/logs")
        # PUSH_LEAN=1 (2026-10-31: ~40 KB/s through the vast SSH proxy of the $0.10 hosts): skip the data the round-2
        # RAGPulse jobs never read; PUSH_RESULTS=a,b pushes only those results/ subdirectories
        r15 = os.environ.get("PUSH_R15") == "1"
        self.rsync(f"{ROOT}/", f"{self.target}:{RDIR}/", *push_filters())
        if r15:  # bench/quality/quality.py --system blend/reuse imports blend.* from the repo root (archive/lmcache_proto/README.md)
            self.rsync(f"{ROOT}/{R15_BLEND}/", f"{self.target}:{RDIR}/blend/", "--exclude=__pycache__",
                       "--exclude=test_*.py")
            self.push_hf_token()
            return
        # --ignore-existing: a result file the remote already has may be longer than our copy and
        # still be appended to; overwriting it would lose rows.
        (ROOT / "results").mkdir(exist_ok=True)
        only = [d for d in os.environ.get("PUSH_RESULTS", "").split(",") if d]
        for d in only or [""]:
            if d:
                self.sh(f"mkdir -p {RDIR}/results/{d}")
            self.rsync(f"{ROOT}/results/{d}/" if d else f"{ROOT}/results/", f"{self.target}:{RDIR}/results/{d}/" if d
                       else f"{self.target}:{RDIR}/results/", "--ignore-existing")
        self.push_hf_token()

    def push_hf_token(self):
        """Copy the laptop's HuggingFace token (written by `hf auth login`) to the default token path on the remote,
        mode 600, through ssh stdin (never on a command line, in the repo or in a log): `hf download` reads it, so
        model downloads are authenticated (unauthenticated ones ran at 2-3 MB/s on 2026-10-31 vs ~60 MB/s the night
        before, logs/tune.log vs logs/diaga.log). No token file: nothing happens."""
        tok = Path.home() / ".cache/huggingface/token"
        if not tok.is_file():
            return
        r = subprocess.run(self.ssh + [self.target, "umask 077 && mkdir -p /root/.cache/huggingface && "
                                       "cat > /root/.cache/huggingface/token"], stdin=open(tok, "rb"),
                           capture_output=True)
        if r.returncode:
            print(f"warning: HF token not copied (rc={r.returncode})", file=sys.stderr)

    def pull(self):
        new = []
        for d in ("results", "logs"):
            (ROOT / d).mkdir(exist_ok=True)
            # remote files are append-only supersets of our copies; no --delete, nothing local is lost.
            # --update: with two hosts, one may hold a stale pushed copy of the other's file; never let it
            # overwrite a newer local copy (seen 2026-10-16: dev's copy of a pcie Fig. 14 ledger, 131 vs 269 rows)
            new += self.rsync(f"{self.target}:{RDIR}/{d}/", f"{ROOT}/{d}/", "--update")
        self.sh(f"touch {RDIR}/jobs/.pulled")
        return new

    def jobs(self):
        """name -> 'running' | 'done rc=..' | 'dead' (not finished and nobody holds its lock)."""
        script = (f"cd {RDIR} 2>/dev/null || exit 0; for c in jobs/*.cmd; do [ -e \"$c\" ] || continue; n=$(basename \"$c\" .cmd); "
                  "if [ -f jobs/$n.done ]; then s=\"done $(cat jobs/$n.done)\"; "
                  "elif flock -n jobs/$n.lock true 2>/dev/null; then s=dead; else s=running; fi; echo \"$n|$s\"; done")
        out = self.sh(script, capture=True).stdout
        return dict(line.split("|", 1) for line in out.splitlines() if "|" in line)


def cmd_run(r, name, command, env):
    if r.jobs().get(name) == "running":
        sys.exit(f"job '{name}' is running; wait or pick another name")
    r.push()
    q = shlex.quote
    env_lines = "".join(f"{k}={q(v)}\n" for k, v in env.items())
    r.sh(f"cd {RDIR} && printf %s {q(command)} > jobs/{name}.cmd && printf %s {q(env_lines)} > jobs/{name}.env "
         f"&& rm -f jobs/{name}.done && (setsid nohup infra/job.sh {name} >> logs/{name}.log 2>&1 < /dev/null &)")
    time.sleep(3)
    print(f"job '{name}' launched on {r.iid}: {r.jobs().get(name)}")


def cmd_status(r):
    print(f"instance {r.iid} {r.inst['gpu_name']} {r.inst.get('actual_status')} ${r.inst.get('dph_total', 0):.3f}/h")
    for name, st in r.jobs().items():
        print(f"\n== {name}: {st}")
        print(r.sh(f"tail -n 5 {RDIR}/logs/{name}.log 2>/dev/null", check=False, capture=True).stdout.rstrip())


def cmd_watch(iid, every, down):
    while True:
        try:
            r = Remote(iid)
            new = r.pull()
            jobs = r.jobs()
            print(f"[{time.strftime('%H:%M:%S')}] pulled {len(new)} file(s); jobs: {jobs or 'none'}", flush=True)
            if any(s == "dead" for s in jobs.values()):
                print("  'dead' = unfinished and not running (autoresume did not relaunch it); "
                      "relaunch with `remote.py run NAME -- ...`", flush=True)
            elif jobs and all(s.startswith("done") for s in jobs.values()):
                if down:
                    print("all jobs finished and pulled; destroying instance")
                    rent.down()
                return
        except SystemExit as e:  # unreachable / paused instance: keep trying, results stay on its disk
            print(f"[{time.strftime('%H:%M:%S')}] {e}", flush=True)
        time.sleep(every * 60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["push", "run", "pull", "status", "watch"])
    p.add_argument("name", nargs="?", help="job name (run)")
    p.add_argument("command", nargs=argparse.REMAINDER, help="after --: the resumable command (run)")
    p.add_argument("--id", type=int, help="instance id when several exist")
    p.add_argument("--every", type=float, default=5, help="watch: minutes between pulls")
    p.add_argument("--down", action="store_true", help="watch: destroy the instance once every job finished")
    p.add_argument("--autostop", choices=["stop", "destroy", "none"], default="stop",
                   help="run: what the remote does after AUTOSTOP_MIN idle minutes (see infra/job.sh)")
    p.add_argument("--autostop-min", type=int, default=20)
    p.add_argument("--tries", type=int, default=3, help="run: attempts before giving up")
    a = p.parse_args()
    if a.cmd == "watch":
        cmd_watch(a.id, a.every, a.down)
        sys.exit()
    r = Remote(a.id)
    if a.cmd == "run":
        cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
        if not a.name or not cmd:
            sys.exit("usage: remote.py run NAME -- COMMAND...")
        cmd_run(r, a.name, shlex.join(cmd),
                {"AUTOSTOP": a.autostop, "AUTOSTOP_MIN": str(a.autostop_min), "JOB_TRIES": str(a.tries)})
    elif a.cmd == "push":
        r.push()
    elif a.cmd == "pull":
        print("\n".join(r.pull()) or "nothing new")
    else:
        cmd_status(r)
