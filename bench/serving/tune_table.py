"""Markdown rows of a bench/serving/tune.py exp's challenge results (results/<exp>/cfg/*-c*.json), in finishing order, with the
flag(s) that differ from the start configuration."""
import glob
import json
import os
import sys

EXP = sys.argv[1] if len(sys.argv) > 1 else "tune_c11"   # usage: .venv/bin/python bench/serving/tune_table.py tune_c11
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results", EXP, "cfg")
start = json.load(open(glob.glob(f"{base}/*-full.json")[0]))["cfg"]
fs = sorted((f for f in glob.glob(f"{base}/*-c*.json") if not f.endswith(".search.json")), key=os.path.getmtime)
for f in fs:
    r = json.load(open(f))
    c = r["cfg"]
    diff = {k: v for k, v in c["engine"].items() if start["engine"].get(k) != v}
    diff.update({k: None for k in start["engine"] if k not in c["engine"]})
    if c["apc"] != start["apc"]:
        diff["enable_prefix_caching"] = c["apc"]
    for k, v in c["env"].items():
        if start["env"].get(k) != v:
            diff[k] = v
    flag = ", ".join(f"{k}" for k in diff) or "(start)"
    val = ", ".join("mặc định" if v is None else str(v) for v in diff.values())
    if r.get("error") is not None:
        print(f"| {flag} | {val} | **LỖI** (rc {r['error']}) | |")
        continue
    hi = r["challenge"][1] if r.get("challenge") else r.get("hi")
    p = (r.get("probe_rows") or {}).get(str(hi), {})
    res = "ĐẠT" if p.get("pass") else "TRƯỢT"
    print(f"| {flag} | {val} | {res}, n = {p.get('n')} | TTFT q99 {p.get('ttft_q', float('nan')):.1f} s; "
          f"{p.get('fluidity_bad')} trượt decode (q01 {p.get('fluidity_q', float('nan')):.2f}); "
          f"{r.get('preempt')} preempt; lo={r.get('lo')} hi={r.get('hi')} |")
