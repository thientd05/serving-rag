"""Round-2 tuning of one system by coordinate descent (PLAN.md "Quy trình tune của vòng 2"; flags and domains of
docs/decisions.md 2026-10-24 / 2026-10-30 / 2026-10-31): change one flag, keep the others; keep the best value; next
flag; sweep the whole list again until a sweep changes nothing (or --passes sweeps).

Each configuration is one `bench/serving/serve2a.py --grid` search on the RAGPulse trace under the SLO (TTFT 10 s level,
user 2026-10-31), --sched-log for preemption counts:
  - the start configuration: a full grid search from --j0;
  - every candidate CHALLENGES the incumbent (serve2a --challenge LO,HI, where the incumbent passed LO and failed HI):
    it is probed at HI first, on the same requests and arrivals the incumbent failed on (grid window = index);
    pass -> better, it searches up to its own knee and becomes the incumbent; fail -> stop, the incumbent (the
    earlier value) stays, so a change needs one grid step (~9 %) of evidence. (Until 2026-10-31 ~14:10 a failing
    candidate was also probed at LO to tell a tie from a loss; dropped by the user: it never changed a decision.)
Resume: every finished search leaves results/<exp>/cfg/<id>.json (atomic); serve2a resumes a search from its Ledger;
the driver replays its decisions from those files, so a restart redoes nothing. A configuration that fails twice
(e.g. a backend that does not support the model) is recorded as an error and loses.

  python3 bench/serving/tune.py --exp tune_full            # on the GPU host, via infra/remote.py run
  python3 bench/serving/tune.py --exp tune_full --dry-run  # print the plan / the decisions so far
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra"))
from ckpt import atomic_write  # noqa: E402

# Start point (docs/decisions.md 2026-10-24): max_num_batched_tokens 2048 (vLLM API-server default on GPUs < 70 GiB,
# engine/arg_utils.py:2878-2886), max_num_seqs 16 (bench/common.py LLM_DEFAULTS), gpu_memory_utilization 0.92, APC on.
START = {"engine": {"max_num_batched_tokens": 2048, "max_num_seqs": 16}, "env": {}, "apc": "on"}
# Round 2 of a lossy configuration (user 2026-11-01 ~22:20: config 1.1 = TQ 4-bit + W4A8 FP8): main() sets these from
# --sys / --start / --skip / --block-sizes; the defaults reproduce the round-0 (full BF16) sweep exactly.
SYS_ARGS = []                 # extra bench/serving/serve2a.py args of the system, e.g. --kv-dtype turboquant_4bit_nc
SKIP = set()                  # sweep stages left out (e.g. attention_backend: TurboQuant runs only on its own backend)
BLOCK_SIZES = (32, 64)        # block_size sweep values besides the vLLM default


def stages(cfg, preempt):
    """(flag name, candidate configurations) in sweep order for incumbent cfg. Domains: vLLM v0.31.0 sources cited in
    docs/decisions.md. Values equal to the incumbent's are skipped by the caller."""
    e = cfg["engine"]
    mnbt, seqs = e.get("max_num_batched_tokens"), e.get("max_num_seqs")

    def eng(**kv):  # engine patch; None removes the key (vLLM default)
        ne = {**e, **kv}
        return {**cfg, "engine": {k: v for k, v in ne.items() if v is not None}}

    out = [
        ("max_num_batched_tokens", [eng(max_num_batched_tokens=v) for v in (512, 768, 1024, 1536, 2048, 4096)]),
        ("max_num_seqs", [eng(max_num_seqs=v, max_num_active_seqs=None) for v in (8, 16, 32, 64, 128, 256)]),
        ("max_num_active_seqs", [eng(max_num_active_seqs=v) for v in (None, 8, 16, 32, 64) if v is None or v < seqs]),
        ("long_prefill_token_threshold",
         [eng(long_prefill_token_threshold=v, long_prefill_token_threshold_adaptive=None)
          for v in (None, 128, 256, 512, 1024) if v is None or v < mnbt]),
        ("long_prefill_token_threshold_adaptive",
         [eng(long_prefill_token_threshold_adaptive=v) for v in (None, True)] if e.get("long_prefill_token_threshold")
         else []),
        ("enable_prefix_caching", [{**cfg, "apc": v} for v in ("on", "off")]),
        ("attention_backend", [eng(attention_backend=v) for v in (None, "FLASH_ATTN", "FLASHINFER", "TRITON_ATTN")]),
        ("moe_backend", [eng(moe_backend=v) for v in (None, "triton", "marlin", "humming")]),
        ("performance_mode", [eng(performance_mode=v) for v in (None, "interactivity")]),
        ("block_size", [eng(block_size=v) for v in (None, *BLOCK_SIZES)]),
        ("VLLM_MARLIN_USE_ATOMIC_ADD",
         [{**cfg, "env": {k: v for k, v in {**cfg["env"], "VLLM_MARLIN_USE_ATOMIC_ADD": x}.items() if v is not None}}
          for x in (None, "1")]),
    ]
    # only when the incumbent's search saw preemptions (docs/decisions.md: gpu_memory_utilization only on preemption);
    # largest first (user 2026-10-31): the run is KV-bound, so if both 0.95 and 0.98 beat 0.92, trying 0.98 first means
    # one knee search, and 0.95 then only loses one cheap challenge (0.98 starts and serves: 682f7f0:reports/diag_a.md §2.1)
    out.append(("gpu_memory_utilization",
                [eng(gpu_memory_utilization=v) for v in (0.98, 0.95, None)] if preempt else []))
    return [(f, c) for f, c in out if f not in SKIP]


def canon(cfg):
    return json.dumps(cfg, sort_keys=True)


def cfg_id(cfg):
    return hashlib.sha1(canon(cfg).encode()).hexdigest()[:12]


def args_of(cfg, a, chal, res_path, max_probes):
    cmd = [sys.executable, str(ROOT / "bench/serving/serve2a.py"), "--system", "full", "--ds", "ragpulse", "--exp", a.exp,
           "--slo", a.slo, "--per", str(a.per), "--grid", str(a.j0), "--max-probes", str(max_probes),
           "--result-file", str(res_path), "--apc", cfg["apc"], "--sched-log", *SYS_ARGS]
    if cfg["engine"]:
        cmd += ["--engine", json.dumps(cfg["engine"], sort_keys=True)]
    if cfg["env"]:
        cmd += ["--env", json.dumps(cfg["env"], sort_keys=True)]
    if chal:
        cmd += ["--challenge", f"{chal[0]},{chal[1]}"]
    return cmd


def run(cfg, a, chal, runner, max_probes):
    """Search result of cfg challenging (LO, HI) (None: full search), cached in results/<exp>/cfg/<id>-<chal>.json.
    serve2a keys its probes by configuration and grid index only, so a later challenge of the same configuration
    reuses the probes it already ran (same requests, same arrivals); max_probes is raised accordingly by the caller."""
    d = ROOT / "results" / a.exp / "cfg"
    name = f"{cfg_id(cfg)}-{'full' if chal is None else f'c{chal[0]}_{chal[1]}'}"
    path = d / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    res_path = d / f"{name}.search.json"
    rc = None
    for attempt in range(2):
        rc = runner(args_of(cfg, a, chal, res_path, max_probes))
        if rc == 0 and res_path.exists():
            break
        print(f"[tune] {canon(cfg)} attempt {attempt + 1} rc={rc}", flush=True)
    if rc == 0 and res_path.exists():
        r = {**json.loads(res_path.read_text()), "cfg": cfg, "challenge": list(chal) if chal else None}
    else:
        r = {"cfg": cfg, "challenge": list(chal) if chal else None, "error": rc, "lo": None, "hi": None}
    d.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(r, sort_keys=True))
    return r


def better(cand, inc):
    """The candidate passed where the incumbent failed (its search started by probing the incumbent's hi)."""
    return cand.get("lo") is not None and inc.get("hi") is not None and cand["lo"] >= inc["hi"]


def surv(r, j):
    """Requests completed in r's probe at grid index j before it ended (aborted at the first miss beyond p99, or all of
    them): the tie-break signal (user 2026-10-31)."""
    p = (r.get("probe_rows") or {}).get(str(j)) if j is not None else None
    return p.get("n") if p else None


def adopt(cand, inc):
    """(adopt?, why): better = passes where the incumbent failed; TIE RULE (user 2026-10-31, no threshold): a
    candidate that also failed at the incumbent's hi but completed MORE requests of that probe (same requests, same
    arrivals) before failing is kept too: it is not worse on the grid and better on the finer signal."""
    if better(cand, inc):
        return True, "win"
    s_c, s_i = surv(cand, inc.get("hi")), inc.get("surv")
    if cand.get("error") is None and cand.get("lo") is None and s_c is not None and s_i is not None and s_c > s_i:
        return True, f"tie-break {s_i}->{s_c}"
    return False, ""


def incumbent(a, runner, cfg, lo, hi):  # noqa: ARG001 (runner kept for symmetry with run)
    """Incumbent record with its own survival at hi, read from its full search (cached)."""
    path = ROOT / "results" / a.exp / "cfg" / f"{cfg_id(cfg)}-full.json"
    s_i = surv(json.loads(path.read_text()), hi) if path.exists() else None
    return {"lo": lo, "hi": hi, "surv": s_i}


def tune(a, runner):
    inc_cfg = START
    inc = run(inc_cfg, a, None, runner, a.max_probes)
    assert inc.get("error") is None, f"start configuration failed: {inc}"
    log = [{"flag": "start", "cfg": inc_cfg, "lo": inc["lo"], "hi": inc["hi"]}]
    changed = False
    for sweep in range(a.passes):
        changed = False
        for flag in [f for f, _ in stages(inc_cfg, 0)]:
            # candidates from the CURRENT incumbent (a win earlier in this sweep changes them)
            cands = dict(stages(inc_cfg, inc.get("preempt", 0))).get(flag, [])
            for c in cands:
                if canon(c) == canon(inc_cfg):
                    continue
                assert inc["hi"] is not None, "incumbent passed the top of the grid: nothing left to compare"
                chal = (inc["lo"] if inc["lo"] is not None else -1, inc["hi"])
                # probes of earlier sweeps of the same configuration count towards serve2a's cap
                r = run(c, a, chal, runner, a.max_probes * (sweep + 1))
                won = better(r, inc)
                log.append({"sweep": sweep, "flag": flag, "cfg": c, "lo": r.get("lo"), "hi": r.get("hi"),
                            "error": r.get("error"), "won": won, "surv": surv(r, chal[1]),
                            "inc_surv": surv(inc, chal[1]), "inc_cfg": inc_cfg})
                print(f"[tune] sweep {sweep} {flag}: {canon(c)} lo={r.get('lo')} hi={r.get('hi')} "
                      f"err={r.get('error')} {'WINS' if won else ''}", flush=True)
                if won:
                    inc_cfg, inc, changed = c, r, True
            atomic_write(ROOT / "results" / a.exp / "tune_log.json", json.dumps(log, indent=1, sort_keys=True))
        if not changed:
            break
    final = {"cfg": inc_cfg, "lo": inc["lo"], "hi": inc["hi"], "sweeps": sweep + 1, "converged": not changed,
             "preempt": inc.get("preempt")}
    atomic_write(ROOT / "results" / a.exp / "tune_final.json", json.dumps(final, indent=1, sort_keys=True))
    print(f"[tune] FINAL {final}", flush=True)
    return final


# Refinement of the continuous flags after the sweeps converged (user 2026-10-31): the sweep only picks among its
# coarse points (x1.3-x2 apart, OUR CHOICE), so the optimum may lie between two of them. For each flag: bisect
# between the incumbent value and its neighbours in the sweep domain (beyond an end: halve / double), each midpoint a
# challenger as in the sweeps; a win moves the incumbent and the next bisection is around it. ROUNDS per flag.
REFINE = {   # flag -> (sweep domain, rounding step, constraint on the value given the engine args)
    "max_num_batched_tokens": ((512, 768, 1024, 1536, 2048, 4096), 16, lambda v, e: True),
    "max_num_seqs": ((8, 16, 32, 64, 128, 256), 1, lambda v, e: True),
    "max_num_active_seqs": ((8, 16, 32, 64), 1, lambda v, e: v < e.get("max_num_seqs", 16)),
    "long_prefill_token_threshold": ((128, 256, 512, 1024), 16,
                                     lambda v, e: v < e.get("max_num_batched_tokens", 2048)),
}
ROUNDS = 2


def midpoints(v, domain, step):
    lo = max([d for d in domain if d < v], default=v / 2)
    hi = min([d for d in domain if d > v], default=v * 2)
    out = []
    for m in ((lo + v) / 2, (v + hi) / 2):
        m = int(round(m / step) * step)
        if m != v and m > 0 and m not in out:
            out.append(m)
    return out


def tie_overrides(log, inc_cfg, inc_hi):
    """Stopping rule (user 2026-10-31): only real wins start another sweep; ties are folded in ONCE at the end. From
    the sweep log, per flag the value that, challenging the FINAL incumbent at its hi, survived more requests than the
    incumbent did (tie rule); several values of one flag: the longest survivor. -> engine/env overrides for combo()."""
    best = {}
    for e in log:
        if e.get("flag") in (None, "start") or e.get("won") or e.get("error") is not None:
            continue
        if e.get("inc_cfg") != inc_cfg or e.get("hi") != inc_hi or e.get("surv") is None or e.get("inc_surv") is None:
            continue
        if e["surv"] > e["inc_surv"] and e["surv"] > best.get(e["flag"], (None, -1))[1]:
            best[e["flag"]] = (e["cfg"], e["surv"])
    over = {}
    for flag, (cfg, _) in best.items():
        for k, v in cfg["engine"].items():
            if inc_cfg["engine"].get(k) != v:
                over[k] = v
        for k, v in cfg["env"].items():
            if inc_cfg["env"].get(k) != v:
                over.setdefault("_env", {})[k] = v
        if cfg["apc"] != inc_cfg["apc"]:
            over["_apc"] = cfg["apc"]
    return over


def combo(a, runner, overrides):
    """One challenge of the tuned configuration with several flag values applied together (user 2026-10-31): values
    that lost alone but outlasted the incumbent on the same requests may win combined, which coordinate descent never
    tries. A win replaces the incumbent for the refinement (results/<exp>/combo_final.json)."""
    fin = json.loads((ROOT / "results" / a.exp / "tune_final.json").read_text())
    inc_cfg = fin["cfg"]
    inc = fin.get("inc") or incumbent(a, runner, inc_cfg, fin["lo"], fin["hi"])
    over = dict(overrides)
    env, apc = over.pop("_env", {}), over.pop("_apc", inc_cfg["apc"])
    c = {"apc": apc, "engine": {**inc_cfg["engine"], **over}, "env": {**inc_cfg["env"], **env}}
    chal = (inc["lo"] if inc["lo"] is not None else -1, inc["hi"])
    r = run(c, a, chal, runner, a.max_probes * (a.passes + 1))
    assert r.get("error") is None, f"combination failed to run: {r}"   # an error is not a verdict: fix, rerun
    ok, why = adopt(r, inc)
    if ok:
        inc_cfg = c
        inc = {"lo": r["lo"], "hi": r["hi"], "surv": surv(r, r["hi"])} if why == "win" else \
            {**inc, "surv": surv(r, inc["hi"])}
    out = {"cfg": inc_cfg, "lo": inc["lo"], "hi": inc["hi"], "inc": inc, "tried": c, "tried_lo": r.get("lo"),
           "tried_hi": r.get("hi"), "tried_surv": surv(r, chal[1]), "adopted": ok, "why": why}
    atomic_write(ROOT / "results" / a.exp / "combo_final.json", json.dumps(out, indent=1, sort_keys=True))
    print(f"[tune] combo {canon(c)} lo={r.get('lo')} hi={r.get('hi')} surv={surv(r, chal[1])} vs {inc.get('surv')}"
          f" {why or 'not adopted'}", flush=True)
    return out


def refine(a, runner):
    src = ROOT / "results" / a.exp / "combo_final.json"   # the combination's verdict, when one was tried
    fin = json.loads((src if src.exists() else ROOT / "results" / a.exp / "tune_final.json").read_text())
    inc_cfg = fin["cfg"]
    inc = fin.get("inc") or incumbent(a, runner, inc_cfg, fin["lo"], fin["hi"])
    log = []
    for flag, (domain, step, ok) in REFINE.items():
        if inc_cfg["engine"].get(flag) is None:   # flag at the vLLM default (off / unset): nothing to bisect
            continue
        dom = sorted(domain)
        for rnd in range(ROUNDS):
            v = inc_cfg["engine"][flag]
            won = False
            for m in midpoints(v, dom, step):
                if not ok(m, inc_cfg["engine"]):
                    continue
                c = {**inc_cfg, "engine": {**inc_cfg["engine"], flag: m}}
                chal = (inc["lo"] if inc["lo"] is not None else -1, inc["hi"])
                r = run(c, a, chal, runner, a.max_probes * (a.passes + 1))
                w, why = adopt(r, inc)   # win, or the tie rule (user 2026-10-31)
                log.append({"flag": flag, "round": rnd, "value": m, "from": v, "lo": r.get("lo"), "hi": r.get("hi"),
                            "surv": surv(r, chal[1]), "inc_surv": inc.get("surv"), "error": r.get("error"),
                            "adopted": w, "why": why})
                print(f"[tune] refine {flag} round {rnd}: {v} -> {m} lo={r.get('lo')} hi={r.get('hi')} "
                      f"surv={surv(r, chal[1])} vs {inc.get('surv')} {why}", flush=True)
                if w:
                    inc = {"lo": r["lo"], "hi": r["hi"], "surv": surv(r, r["hi"])} if why == "win" else \
                        {**inc, "surv": surv(r, inc["hi"])}
                    inc_cfg, won = c, True
                    break
                dom = sorted(set(dom) | {m})   # a losing midpoint becomes the next bracket's end
            if won:
                dom = sorted(set(dom) | {v})
            else:
                break
        atomic_write(ROOT / "results" / a.exp / "refine_log.json", json.dumps(log, indent=1, sort_keys=True))
    final = {"cfg": inc_cfg, "lo": inc["lo"], "hi": inc["hi"], "inc": inc, "from_tune": fin}
    atomic_write(ROOT / "results" / a.exp / "refine_final.json", json.dumps(final, indent=1, sort_keys=True))
    print(f"[tune] REFINED {final['cfg']} lo={final['lo']} hi={final['hi']}", flush=True)
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="tune_full")
    ap.add_argument("--slo", default="10,0.15,0.9")
    ap.add_argument("--per", type=int, default=300)
    ap.add_argument("--j0", type=int, default=16, help="grid index of the start search (16 = 0.5 req/s)")
    ap.add_argument("--max-probes", type=int, default=8)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--combo", help="JSON engine overrides tried together against results/<exp>/tune_final.json, or "
                    "'auto': the tie-rule values of the sweep log (stopping rule, user 2026-10-31)")
    ap.add_argument("--refine", action="store_true", help="bisect the continuous flags around results/<exp>/"
                    "tune_final.json (run after the sweeps)")
    ap.add_argument("--sys", default="[]", help="JSON list of extra serve2a args of the system (lossy techniques), "
                    "e.g. '[\"--kv-dtype\", \"turboquant_4bit_nc\", \"--marlin-input\", \"fp8\"]'")
    ap.add_argument("--start", help="JSON start configuration {engine, env, apc} (default: START)")
    ap.add_argument("--skip", default="", help="comma list of sweep stages to leave out")
    ap.add_argument("--block-sizes", default="32,64", help="block_size sweep values besides the vLLM default")
    ap.add_argument("--dry-run", action="store_true", help="never run serve2a: missing searches count as errors "
                    "(nothing is written)")
    a = ap.parse_args()
    global START, SKIP, BLOCK_SIZES
    SYS_ARGS[:] = json.loads(a.sys)
    if a.start:
        START = json.loads(a.start)
    SKIP = {x for x in a.skip.split(",") if x}
    BLOCK_SIZES = tuple(int(x) for x in a.block_sizes.split(",") if x)

    def runner(cmd):
        print("[tune] RUN " + " ".join(cmd), flush=True)
        if a.dry_run:
            raise SystemExit("dry run: stopping at the first configuration without a cached result")
        try:   # a hung engine must not stall the tuning: 3 h is > 8 probes of 300 requests at 0.125 req/s (40 min)
            return subprocess.call(cmd, timeout=3 * 3600)
        except subprocess.TimeoutExpired:
            print("[tune] TIMEOUT after 3 h", flush=True)
            return -9
    if a.combo == "auto":   # the stopping rule's end step: ties of the sweeps, folded in once
        fin = json.loads((ROOT / "results" / a.exp / "tune_final.json").read_text())
        log = json.loads((ROOT / "results" / a.exp / "tune_log.json").read_text())
        over = tie_overrides(log, fin["cfg"], fin["hi"])
        print(f"[tune] ties to fold in: {over}", flush=True)
        if over:
            combo(a, runner, over)
    elif a.combo:
        combo(a, runner, json.loads(a.combo))
    elif a.refine:
        refine(a, runner)
    else:
        tune(a, runner)


if __name__ == "__main__":
    main()
