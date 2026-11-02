#!/usr/bin/env python3
"""Rent the cheapest vast.ai GPU that fits a task profile, or tear it down.

Profiles:
  dev    cheapest L4, any PCIe        -> porting, correctness, compute-only benchmarks
  pcie   cheapest L4, PCIe >= 20 GB/s -> anything that moves KV over PCIe, final TTFT numbers
  proxy  cheapest sm_89 GPU >= 24 GB  -> fallback when no L4 is free (correctness only, never final numbers)

Defaults to interruptible (bid) pricing; pass --ondemand when a run must not be paused.

  python3 infra/rent.py search pcie        # show candidates, rent nothing
  python3 infra/rent.py up dev             # rent + wait + print ssh command
  python3 infra/rent.py status
  python3 infra/rent.py down               # destroy ALL instances (stops billing)
"""
import argparse
import json
import subprocess
import sys
import time

PROFILES = {
    "dev": "gpu_name=L4 num_gpus=1 rentable=true",
    "pcie": "gpu_name=L4 num_gpus=1 rentable=true pcie_bw>=20",
    "proxy": "compute_cap=890 num_gpus=1 rentable=true gpu_ram>=23",
    # round 1 (quality only, model-dependent): cheapest L4 incl. unverified hosts (user 2026-10-23); driver >= 580
    # for vLLM 0.31's CUDA 13 build (docs/environment.md)
    # inet_down_cost is $/GB: every rental downloads ~21 GB (model 16.7 GB + env), so Texas 154371 at $0.02/GB paid
    # ~$0.42/rental in bandwidth vs ~$0.05 of GPU time (vast invoices 2026-10-23); cap it at $0.005/GB
    "cheap": "gpu_name=L4 num_gpus=1 rentable=true verified=any driver_version>=580.0.0 reliability>0.9 "
             "inet_down_cost<=0.005",
    # CPU + disk KV store (reports/p2a.md §10): 200 GiB store + model/env, `up disk --disk 300`
    "disk": "gpu_name=L4 num_gpus=1 rentable=true pcie_bw>=20 disk_space>=300",
}
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu22.04"
# Runs on container start. 1) Some hosts ship /root/.ssh with modes sshd rejects ("bad ownership or
# modes"). 2) CONTAINER_ID/CONTAINER_API_KEY may be missing in SSH sessions; persist them so jobs
# can stop their own instance (https://docs.vast.ai/guides/reference/faq/instances).
# 3) Relaunch unfinished jobs after a restart (infra/autoresume.sh, see infra/remote.py).
ONSTART = ("chown -R root:root /root/.ssh; chmod 755 /root; chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys; "
           "env | grep -E '^CONTAINER_(ID|API_KEY)=' >> /etc/environment; "
           "[ -x /root/serving-rag/infra/autoresume.sh ] && /root/serving-rag/infra/autoresume.sh")
SSH_KEY = "~/.ssh/vast"
BID_MARGIN = 1.05  # bid slightly above min_bid so we are not the first to be paused


def vast(*args):
    out = subprocess.run(["vastai", *args, "--raw"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"vastai {' '.join(args)} failed:\n{out.stderr or out.stdout}")
    return json.loads(out.stdout) if out.stdout.strip() else None


def search(profile, ondemand):
    offers = vast("search", "offers", PROFILES[profile], "--type", "on-demand" if ondemand else "bid", "-o", "dph")
    for o in offers:
        o["_price"] = o["dph_total"] if ondemand else (o.get("min_bid") or o["dph_total"]) * BID_MARGIN
    return sorted(offers, key=lambda o: o["_price"])


def show(offers):
    for o in offers:
        print(f"{o['id']:>10} {o['gpu_name']:<12} ${o['_price']:.3f}/h  pcie {o.get('pcie_bw') or 0:5.1f} GB/s  "
              f"ram {o['cpu_ram'] / 1024:4.0f} GB  disk {o.get('disk_bw') or 0:5.0f} MB/s  "
              f"rel {o.get('reliability2', 0):.3f}  down ${(o.get('inet_down_cost') or 0):.4f}/GB  "
              f"(~${(o.get('inet_down_cost') or 0) * 21:.2f}/rental)  {o.get('geolocation')}")


def ssh_cmd(iid):
    """Direct port (vastai ssh-url) if it accepts connections, else vast's ssh proxy (ssh_host:ssh_port): machine
    136725 (2026-10-30) refused the direct port while the proxy worked."""
    url = subprocess.run(["vastai", "ssh-url", str(iid)], capture_output=True, text=True).stdout.strip()
    host, port = url.removeprefix("ssh://").split("@")[1].rsplit(":", 1)
    base = f"ssh -i {SSH_KEY} -o IdentitiesOnly=yes"
    probe = subprocess.run([*base.split(), "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=accept-new",
                            "-o", "BatchMode=yes", "-p", port, f"root@{host}", "true"], capture_output=True)
    if probe.returncode == 255:
        inst = next((i for i in vast("show", "instances") or [] if i["id"] == int(iid)), {})
        if inst.get("ssh_host") and inst.get("ssh_port"):
            host, port = inst["ssh_host"], str(inst["ssh_port"])
    return f"{base} -p {port} root@{host}"


def up(profile, ondemand, disk, exclude=(), machine=None):
    offers = [o for o in search(profile, ondemand) if o.get("machine_id") not in exclude]
    if machine:  # standard machine first, then the backup (CLAUDE.md: 151023 standard, 94602 backup, 2026-10-23)
        for m in machine:
            mine = [o for o in offers if o.get("machine_id") == m]
            if mine:
                offers = mine
                break
        else:
            offers = []
    if not offers:
        sys.exit(f"no offer for profile '{profile}' right now; retry later or use 'proxy'")
    o = offers[0]
    show([o])
    args = ["create", "instance", str(o["id"]), "--image", IMAGE, "--disk", str(disk),
            "--ssh", "--direct", "--onstart-cmd", ONSTART]
    if not ondemand:
        args += ["--bid_price", f"{o['_price']:.4f}"]
    iid = vast(*args)["new_contract"]
    print(f"instance {iid} created, waiting for it to boot...")
    for _ in range(80):
        inst = vast("show", "instance", str(iid)) or {}
        st = inst.get("actual_status")
        if st == "running":
            break
        # a host that cannot create the container flips the instance to stopped while still "loading"
        # (machine 109442, 2026-10-16: `vastai logs` = "No such container"): give up early instead of 20 min
        if inst.get("intended_status") == "stopped":
            sys.exit(f"instance {iid} on machine {inst.get('machine_id')} stopped while {st}: destroy it "
                     f"(`vastai destroy instance {iid} -y`) and retry with --exclude-machine {inst.get('machine_id')}")
        time.sleep(15)
    else:
        sys.exit(f"instance {iid} did not reach running; check `vastai show instance {iid}` or run `down`")
    cmd = ssh_cmd(iid)
    for _ in range(12):  # sshd can lag a little behind 'running'
        if subprocess.run(cmd.split() + ["-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=accept-new", "true"],
                          capture_output=True).returncode == 0:
            break
        time.sleep(15)
    # the RAM vast lists can be wrong (host 56133769: listed 25 GB, cgroup memory.max 54 GiB, CLAUDE.md): read the
    # container's own limit; bench/run_2a.sh sizes the LMCache CPU store from it
    lim = subprocess.run(cmd.split() + ["-o", "ConnectTimeout=15", "cat /sys/fs/cgroup/memory.max; "
                                        "awk '/MemTotal/{print $2*1024}' /proc/meminfo"],
                         capture_output=True, text=True).stdout.split()
    if lim:
        vals = [int(x) for x in lim if x.isdigit()]
        print(f"container RAM limit: {min(vals) / 2**30:.1f} GiB (cgroup memory.max / MemTotal: {lim})")
    print(f"ready: {cmd}")


def status():
    for i in vast("show", "instances") or []:
        print(f"{i['id']} {i['gpu_name']} {i.get('actual_status')} ${i.get('dph_total', 0):.3f}/h "
              f"{'interruptible' if i.get('is_bid') else 'on-demand'}")
    print(f"credit: ${vast('show', 'user')['credit']:.2f}")


def down():
    for i in vast("show", "instances") or []:
        subprocess.run(["vastai", "destroy", "instance", str(i["id"]), "-y"], check=True)
    status()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["search", "up", "status", "down"])
    p.add_argument("profile", nargs="?", default="dev", choices=PROFILES)
    p.add_argument("--ondemand", action="store_true", help="on-demand instead of interruptible")
    p.add_argument("--machine", type=int, nargs="*", help="rent only on these vast machine ids, first available wins "
                   "(standard machine then backup: --machine 151023 94602)")
    p.add_argument("--disk", type=int, default=60, help="GB; model ~17 GB + env ~15 GB + KV files")
    p.add_argument("--exclude-machine", type=int, nargs="*", default=[], help="vast machine ids to skip (broken hosts)")
    a = p.parse_args()
    if a.cmd == "search":
        show(search(a.profile, a.ondemand))
    elif a.cmd == "up":
        up(a.profile, a.ondemand, a.disk, set(a.exclude_machine), a.machine)
    else:
        {"status": status, "down": down}[a.cmd]()
