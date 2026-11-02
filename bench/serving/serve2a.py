"""Fig. 14 for phase 2a: TTFT under load on MuSiQue / 2WikiMQA extended, several request rates in one process.

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/serving/serve2a.py --system blend --ds musique --rates 0.6,0.9,1.2

Paper (§7.1-7.2): 6000 requests (1500 original + 4500 similar), top-6 chunks in random order, results of the first
1K requests skipped because the KV store starts empty; Fig. 14 plots delay vs request rate.

Differences to bench/serve_sim.py (phase 1), PLAN.md §2a.1 M1-M4 (OUR CHOICES, recorded in every row's meta):
  M3  one process per system: the first --warm requests are replayed back to back (not recorded), then rate k
      serves requests [warm + k*per, warm + (k+1)*per) with Poisson arrivals (exponential gaps, seed 0 + k, as
      `vllm bench serve`, vllm/benchmarks/serve.py:424), and the engine drains before the next rate starts.
      Warm-up: blend 1000 (the paper's 1K); prefix 100 (vLLM's APC lives in the GPU KV pool, 38 480 tokens
      = ~12 prompts of ~3.1K, results/p1_layers, so older requests are evicted anyway); full none (nothing cached).
      After a crash the --warm requests right before the first unrecorded one are replayed, then timing resumes.
  M1  every row keeps the output text and its F1 (max over the gold answers, CB utils.py; similar queries carry the
      original's answers, data/workload/*/extended.jsonl).
  M2  hit rates counted per request (blend/fix2a.py): chunk segments hit at lookup, tokens loaded / forced /
      recomputed; not vLLM's "External prefix cache hit rate", which after A14 also counts forced misses.
Invariants (bench/guard.py, exit 3): I1 in the engine, I2 per output, I3 F1 window vs full rows of the same
requests (when the full system already ran), I4 log handler, I5 chunk hit rate of the first rate vs bench/analysis/sim_store.py.
TTFT = wall time from the request's scheduled arrival to its first output token (includes queueing).
Systems: full (vLLM, no prefix caching), prefix (vLLM APC), blend (LMCache in-process CacheBlend + blend/patch.py +
blend/fix2a.py, CPU store LMCACHE_MAX_LOCAL_CPU_SIZE GB, check layer 1, --r).
Harness (--harness, 2026-10-30): step = LLMEngine in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0), this script calls
eng.step(); async = AsyncLLM with the engine core in its own process, as `vllm serve` (full / prefix only):

  python bench/serving/serve2a.py --system full --harness async --ds musique --slo 2,0.15,0.9
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))   # blend/: PUSH_R15=1 copy at the repo root, not installed
from bench.common import TOKENIZER, Ledger, env_meta, gpu_log, make_async_llm, make_llm  # noqa: E402
from bench.metrics import f1_max  # noqa: E402
from bench.quality.quality import SEP_STR, lmcache_env  # noqa: E402
from bench.serving.prompts import build_prompts, requests  # noqa: E402
from bench import guard  # noqa: E402

WARM = {"full": 0, "prefix": 100, "blend": 1000, "cbe": 1000}
ENGINES = []  # AsyncLLM engines, shut down before os._exit (their engine core runs in a child process)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["full", "prefix", "blend", "cbe"], required=True)  # cbe: our engine, src/cbe/
    ap.add_argument("--ds", choices=["musique", "wikimqa", "ragpulse"], required=True,
                    help="ragpulse: real RAG trace, random tokens per hash id, forced output lengths (bench/serving/ragpulse.py)")
    ap.add_argument("--rates", help="comma list, served in this order (or --slo: binary search of the rate)")
    ap.add_argument("--slo", help="binary search of the largest Poisson rate meeting the SLO (MLPerf Inference server "
                    "scenario: max Poisson rate under p99 bounds); probes of --per requests each, on disjoint request "
                    "windows. 3 values TTFT_s,DEADLINE_s,X (SLO of 2026-10-23, reports/slo_sources.md): --slo-q "
                    "quantile of TTFT <= TTFT_s and at most 1 - slo_q of the requests with fluidity < X, fluidity = "
                    "share of decode tokens on time against per-token deadlines DEADLINE_s (slack up to SLACK_TTFT, "
                    "deadline growing to DT_HI for later first tokens, see decode_deadline), with carried slack and reset after a miss (Etalon, arXiv 2407.07000 §4.1). 2 values TTFT_s,TPOT_s: the old MLPerf-style check "
                    "(quantiles of TTFT and per-request mean TPOT)")
    ap.add_argument("--slo-q", type=float, default=0.99)
    ap.add_argument("--grid", type=int, help="with --slo: search on the rate grid GRID_BASE * 2^(j / GRID_STEPS) from "
                    "index J (instead of --search); every probe serves the FIRST n(j) requests (see --min-duration), "
                    "so a higher rate is the same requests arriving faster plus later ones (user 2026-10-31), with "
                    "arrival seed j: configurations are compared on the same requests and arrivals at each rate; the "
                    "prefix cache is reset before each probe")
    ap.add_argument("--challenge", help="with --grid: LO,HI = grid indices where the incumbent configuration passed / "
                    "failed; probe HI first: pass -> search upward, fail -> stop (the incumbent stays)")
    ap.add_argument("--max-probes", type=int, default=8, help="with --grid (a knee 3 doublings away takes 8)")
    ap.add_argument("--min-duration", type=float, default=600.0,
                    help="with --grid: a probe at rate r serves the first max(--per, ceil(MIN_DURATION * r)) requests "
                         "(MLPerf *.Server.min_duration = 600000 ms, loadgen/mlperf.conf @ 3fbc329): long enough for a "
                         "slight overload to build a queue")
    ap.add_argument("--result-file", help="with --grid: write the search result (JSON) here when the search is done")
    ap.add_argument("--env", default="", help='extra environment variables as JSON, e.g. \'{"VLLM_MARLIN_USE_ATOMIC_ADD": '
                    '"1"}\'; each one goes into the tag (-e<key><value>)')
    ap.add_argument("--search", default="0.5,10,0.1", help="first rate, max probes, stop when hi - lo <= this (req/s)")
    ap.add_argument("--per", type=int, default=1000, help="requests per rate")
    ap.add_argument("--warm", type=int, help="requests replayed before timing; default: blend 1000, prefix 100, full 0")
    ap.add_argument("--start", type=int, help="first timed request index (default = --warm; MuSiQue runs of 2026-10-18 "
                                               "used the default, so systems were timed on different requests)")
    ap.add_argument("--r", type=float, default=0.16)
    ap.add_argument("--max-tokens", type=int, default=32)  # QA output length, CB blend_musique.py:103
    ap.add_argument("--exp", default="serve2a")
    ap.add_argument("--tag", default="", help="extra tag (smoke runs)")
    ap.add_argument("--workload", default="extended", help="data/workload/<ds>/<workload>.jsonl (bench/serving/prompts.py); "
                    "tag suffix -<workload> unless extended")
    # round-2 flags (docs/decisions.md 2026-10-24): APC is on by default in vLLM 0.31 (vllm/engine/arg_utils.py:2956);
    # the CacheBlend baseline turned it off (PLAN.md "Full KV recompute"). Tag suffix -apc when on, so the earlier
    # full rows (APC off, no suffix) keep their keys.
    ap.add_argument("--apc", choices=["on", "off"], default="on", help="prefix caching for --system full")
    ap.add_argument("--engine", default="", help='extra vLLM engine args as JSON, e.g. \'{"max_num_batched_tokens": '
                    '2048}\'; each one goes into the tag (-<key><value>)')
    # round-2 candidates (reports/quality_accept.md §3e), same flags and tags as bench/quality/quality.py
    ap.add_argument("--kv-dtype", default="auto",
                    help="vLLM kv_cache_dtype (vllm/config/cache.py:39 in v0.31.0), e.g. turboquant_4bit_nc, "
                         "turboquant_k8v4; tag suffix -kv<dtype>")
    ap.add_argument("--marlin-input", choices=["fp8"],
                    help="W4A8: VLLM_MARLIN_INPUT_DTYPE (vllm/envs.py:1545, marlin_utils.py:720 in v0.31.0); tag "
                         "suffix -a8<dtype>. int8 is not offered: Marlin INT8 gives garbage (reports/quality_accept.md §3b)")
    ap.add_argument("--harness", choices=["step", "async"], default="step",
                    help="step: LLMEngine in this process, needs VLLM_ENABLE_V1_MULTIPROCESSING=0 (blend / cbe patch "
                         "it in-process); async: AsyncLLM, engine core in a child process as `vllm serve` (vllm/v1/"
                         "engine/async_llm.py:180), full / prefix only; tag suffix -async")
    ap.add_argument("--sched-log", action="store_true",
                    help="step harness: log every scheduler step (time, scheduled tokens, decode requests, running / "
                         "waiting, KV usage, preemptions so far) to results/<exp>/sched/<tag>-p<k>.json per probe "
                         "(diagnosis of what saturates the engine, 2026-10-31)")
    a = ap.parse_args()
    assert not a.sched_log or a.harness == "step", "--sched-log reads the scheduler in this process"
    if a.harness == "step":
        assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    else:
        assert a.system in ("full", "prefix"), "--harness async: blend / cbe patch vLLM in this process"
    assert (a.kv_dtype == "auto" and not a.marlin_input) or a.system in ("full", "prefix"), \
        "--kv-dtype / --marlin-input: round-2 candidates run on full / prefix"
    warm = WARM[a.system] if a.warm is None else a.warm
    slo = [float(x) for x in a.slo.split(",")] if a.slo else None
    assert slo is None or len(slo) in (2, 3), "--slo TTFT,TPOT or TTFT,DEADLINE,X"
    assert a.grid is None or len(slo or []) == 3, "--grid needs a 3-value --slo"
    chal = tuple(int(x) for x in a.challenge.split(",")) if a.challenge else None
    s_first, s_max, s_tol = (float(x) for x in a.search.split(","))
    s_max = int(s_max)
    rates = [float(x) for x in a.rates.split(",")] if not slo else []
    assert rates or slo, "--rates or --slo"
    start = warm if a.start is None else a.start
    kw = dict(disable_log_stats=False)
    # SERVE_ASYNC=0: vLLM's async scheduling off (it is on by default unless incompatible, vllm/config/vllm.py:1576);
    # hypothesis under test: with it, a step's outputs come back after the next step, whose synchronous blend then
    # delays other requests' first token (slo probe 0, 2026-10-23)
    if os.environ.get("SERVE_ASYNC") == "0":
        kw["async_scheduling"] = False
    cpu_gb = disk_gb = None
    if a.system == "blend":
        os.environ["BLEND_2A"] = "1"
        lmcache_env(a.r, 1)
        cpu_gb = os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"]
        disk_gb = os.environ.get("BLEND_DISK_GB")  # write-through disk tier behind the CPU store (archive/lmcache_proto/reports/p2a.md §10)
        import blend.patch
        blend.patch.apply()
        from blend import fix2a
        from vllm.config import KVTransferConfig
        kw["kv_transfer_config"] = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    stm = None
    if a.system == "blend":
        stm = fix2a
    if a.system == "cbe":  # the engine of src/cbe/ (no LMCache); store sizes from CBE_CPU_GB / CBE_DISK_GB / CBE_DISK_DIR
        import cbe
        from transformers import AutoTokenizer
        cpu_gb = os.environ.get("CBE_CPU_GB", "16")
        disk_gb = os.environ.get("CBE_DISK_GB") or None
        sep = AutoTokenizer.from_pretrained(TOKENIZER).encode(SEP_STR, add_special_tokens=False)
        cbe.install()
        min_load = os.environ.get("CBE_MIN_LOAD")   # skip-blend threshold (src/cbe/connector.py DEFAULTS when unset)
        extra = {} if min_load is None else {"min_load_tokens": int(min_load)}
        kw["kv_transfer_config"] = cbe.kv_config(sep=sep, r=a.r, cpu_gb=float(cpu_gb), disk_gb=float(disk_gb or 0),
                                                 disk_dir=os.environ.get("CBE_DISK_DIR", "/root/cbe_kv"), **extra)
    lg = guard.install_log_guard()
    if a.system == "prefix" or (a.system == "full" and a.apc == "on"):
        kw["enable_prefix_caching"] = True
    if a.kv_dtype != "auto":
        kw["kv_cache_dtype"] = a.kv_dtype
    if a.marlin_input:  # read when the Marlin layers are built; the async engine core inherits the environment
        os.environ["VLLM_MARLIN_INPUT_DTYPE"] = a.marlin_input
    env = json.loads(a.env) if a.env else {}
    os.environ.update({k: str(v) for k, v in env.items()})  # before the engine is built (child processes inherit)
    if os.environ.get("TQGQA"):  # round 3: GQA-grouped TurboQuant decode via vLLM's backend registry (src/tqgqa/plugin.py)
        assert a.harness != "async", "TQGQA registers in this process; the async engine core would not see it"
        import tqgqa.plugin
        tqgqa.plugin.register()
    if a.ds == "ragpulse":  # longest trace row 26 125 + its output (bench/serving/ragpulse_stats.py); 16384 drops 66 rows
        kw["max_model_len"] = 32768
    engine = json.loads(a.engine) if a.engine else {}
    assert not set(engine) & set(kw), f"--engine overrides {set(engine) & set(kw)}"
    kw.update(engine)
    st = "-st" if a.system == "blend" and os.environ.get("BLEND_2A_ST") == "1" else ""  # blend/fix2a.py part st
    dk = f"-disk{disk_gb}" if disk_gb else ""
    if disk_gb and a.system == "blend":
        from blend import fix2a as _f2
        dk += "-lz" if _f2.enabled("lazy") else ""  # part lazy (2e) vs the sync disk reads of the 2d runs
    if a.system == "cbe":
        dk = f"-disk{disk_gb}" if disk_gb else ""
        dk += f"-ml{os.environ['CBE_MIN_LOAD']}" if os.environ.get("CBE_MIN_LOAD") is not None else ""
    wl = "" if a.workload == "extended" else f"-{a.workload}"
    if os.environ.get("SERVE_ASYNC") == "0":
        wl += "-noasync"
    if a.system == "full" and a.apc == "on":
        wl += "-apc"
    wl += f"-kv{a.kv_dtype}" if a.kv_dtype != "auto" else ""
    wl += f"-a8{a.marlin_input}" if a.marlin_input else ""
    wl += "-async" if a.harness == "async" else ""
    flat = lambda v: "".join(f"{kk}{vv}" for kk, vv in sorted(v.items())) if isinstance(v, dict) else v  # noqa: E731
    wl += "".join(f"-{k}{flat(v)}" for k, v in sorted(engine.items()))  # dict values (attention_config): no braces
    wl += "".join(f"-e{k}{v}" for k, v in sorted(env.items()))
    if slo:
        wl += f"-slo{a.slo.replace(',', '_')}q{a.slo_q}p{a.per}"
    sys_tag = f"{a.system}{f'-r{a.r}-cpu{cpu_gb}{dk}' if a.system in ('blend', 'cbe') else ''}{st}{a.tag}{wl}-{a.ds}"
    meta = {**env_meta(), "system": a.system, "ds": a.ds, "rates": rates, "per": a.per, "warm": warm, "start": start, "r": a.r,
            "lmc_cpu_gb": cpu_gb, "lmc_disk_gb": disk_gb, "sep": SEP_STR, "arrivals": "poisson, seed 0 + rate index",
            "b2a_off": os.environ.get("BLEND_2A_OFF", ""), "b2a_st": bool(st), "blend_rows": os.environ.get("BLEND_ROWS", "8192")}
    meta.update(slo=slo, slo_q=a.slo_q, search=a.search, apc=a.apc, engine=engine, kv_dtype=a.kv_dtype, env=env,
                min_duration=a.min_duration, ragpulse_shuffle_seed=0 if a.ds == "ragpulse" else None,
                grid=a.grid, challenge=chal, max_probes=a.max_probes, grid_rate=f"{GRID_BASE} * 2^(j/{GRID_STEPS})",
                marlin_input=a.marlin_input, harness=a.harness,
                v1_multiprocessing=os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"))
    led = Ledger(a.exp, meta=meta)
    keys = {}
    PK, PS = ("g", "gprobe") if a.grid is not None else ("p", "probe")   # request / probe-summary key infixes

    def window(k):
        """(first request index, number of requests) of probe k: nested prefixes on the grid, disjoint otherwise."""
        if a.grid is not None:
            return start, grid_n(k, a.per, a.min_duration)
        return start + k * a.per, a.per
    if a.grid is not None:
        n_total = start + grid_n(GRID_MAX, a.per, a.min_duration)
        gp = {r["probe"]: r for r in led.rows() if r.get("_key", "").startswith(f"{sys_tag}-gprobe")}
        plan = grid_plan(gp, a.grid, chal, a.max_probes)
        if plan is None:
            res = grid_result(gp)
            print(f"[serve2a] {sys_tag}: grid search done: {res}", flush=True)
            write_result(a.result_file, sys_tag, res, gp)
            return
        first = window(plan)[0]
    elif slo:  # probes so far (resume): summaries replay the search decisions
        probes = {r["probe"]: r for r in led.rows() if r.get("_key", "").startswith(f"{sys_tag}-probe")}
        plan = search_plan(probes, s_first, s_max, s_tol)
        n_total = start + a.per * s_max
        if plan is None:
            print(f"[serve2a] {sys_tag}: search done: {search_result(probes)}", flush=True)
            return
        k0, _ = plan
        first = next(i for i in range(start + k0 * a.per, start + (k0 + 1) * a.per)
                     if not led.done(f"{sys_tag}-p{k0}-{i}"))
    else:
        n_total = start + a.per * len(rates)
        for k, rate in enumerate(rates):
            for i in range(start + k * a.per, start + (k + 1) * a.per):
                keys[i] = f"{sys_tag}-rate{rate}-{i}"
        todo = [i for i in sorted(keys) if not led.done(keys[i])]
        if not todo:
            print(f"[serve2a] {sys_tag}: all done", flush=True)
            return
        first = todo[0]
    full_f1 = {}
    if a.system != "full":
        for r in led.rows():
            if r.get("system") == "full" and r.get("ds") == a.ds and "f1" in r and \
                    r.get("workload", "extended") == a.workload:
                full_f1[r["idx"]] = r["f1"]
    reqs = requests(a.ds, a.workload) if a.ds != "ragpulse" else None
    delta = a.ds == "ragpulse"
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    with gpu_log(f"serve2a-{sys_tag}") as glog:
        if a.harness == "step":
            llm = make_llm(**kw)
            tok = llm.get_tokenizer()
            eng = llm.llm_engine
            if a.sched_log:
                sched_hook(eng)
        else:  # one event loop for the whole run: AsyncLLM's output handler task lives on it between probes
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            eng = loop.run_until_complete(in_loop(make_async_llm, **kw))
            ENGINES.append(eng)
            tok = eng.get_tokenizer()
        if a.ds == "ragpulse":
            from bench.serving import ragpulse
            prompts = ragpulse.Prompts(n_total)
            assert len(prompts) == n_total, (len(prompts), n_total)
            if a.harness == "step" and not led.done(f"{sys_tag}-sanity"):
                led.add(f"{sys_tag}-sanity", sanity(llm, tok))
                SCHED["steps"] = []   # keep the sanity check out of the first probe's scheduler log
            # forced trace output lengths; DELTA as a streaming `vllm serve` client (no cumulative copies per step)
            sp_of = lambda i: SamplingParams(temperature=0, max_tokens=prompts.out_len(i), ignore_eos=True,  # noqa: E731
                                             output_kind=RequestOutputKind.DELTA)
        else:
            prompts = build_prompts(tok, a.ds, a.workload)[:n_total]
        sp = SamplingParams(temperature=0, max_tokens=a.max_tokens)
        if a.ds != "ragpulse":
            sp_of = lambda i: sp  # noqa: E731
        # LLM.generate sets output_kind = FINAL_ONLY on the params it is given, in place
        # (vllm/entrypoints/offline_utils.py:569): the warm-up must not share `sp`, else every timed request reports
        # only when it ends and "TTFT" is the time to the last token. Before 2026-10-23 every run with a warm-up
        # (blend, cbe, prefix) was measured that way; full (no warm-up) was not.
        sp_warm = SamplingParams(temperature=0, max_tokens=a.max_tokens)
        lo = max(0, first - warm) if warm else first
        t0 = time.time()
        if warm and first > lo:
            wp = [{"prompt_token_ids": p} for p in prompts[lo:first]]
            if a.harness == "step":
                llm.generate(wp, sp_warm, use_tqdm=False)
            else:  # all at once, as LLM.generate adds them all before stepping
                loop.run_until_complete(drain(eng, wp, sp_warm, f"warm{lo}-"))
        assert sp.output_kind == RequestOutputKind.CUMULATIVE, sp.output_kind
        warm_s = time.time() - t0
        print(f"[serve2a] {sys_tag}: replayed {first - lo} requests [{lo}, {first}) in {warm_s:.0f}s", flush=True)
        if a.system == "cbe":
            from cbe import connector as stm  # imports vLLM: only after the engine is built
        if stm is not None:
            stm.STATS.clear()
            stm.LOOKUP.clear()
            stm.STORED.clear()
        def next_probe():
            if a.grid is not None:
                while True:
                    g = {r["probe"]: r for r in led.rows() if r.get("_key", "").startswith(f"{sys_tag}-gprobe")}
                    j = grid_plan(g, a.grid, chal, a.max_probes)
                    if j is None:
                        res = grid_result(g)
                        print(f"[serve2a] {sys_tag}: grid search done: {res}", flush=True)
                        write_result(a.result_file, sys_tag, res, g)
                        return
                    w0, wn = window(j)
                    keys.clear()
                    for i in range(w0, w0 + wn):
                        keys[i] = f"{sys_tag}-g{j}-{i}"
                    yield j, grid_rate(j)
            if not slo:
                yield from enumerate(rates)
                return
            while True:
                pr = {r["probe"]: r for r in led.rows() if r.get("_key", "").startswith(f"{sys_tag}-probe")}
                plan = search_plan(pr, s_first, s_max, s_tol)
                if plan is None:
                    print(f"[serve2a] {sys_tag}: search done: {search_result(pr)}", flush=True)
                    return
                kk, rr = plan
                for i in range(start + kk * a.per, start + (kk + 1) * a.per):
                    keys[i] = f"{sys_tag}-p{kk}-{i}"
                yield kk, rr

        for k, rate in next_probe():
            w0, wn = window(k)
            idx = [i for i in range(w0, w0 + wn) if not led.done(keys[i])]
            allowed = int((1 - a.slo_q) * wn) if slo else None
            done_k = [r for r in led.rows() if r.get("_key", "").startswith(f"{sys_tag}-{PK}{k}-")] if slo else []
            # one counter per criterion: each may miss on at most `allowed` requests (they are separate quantiles)
            viol = {c: sum(1 for r in done_k if violates(r, slo, c)) for c in ("ttft", "decode")}
            if not idx:
                if slo:
                    write_probe(led, sys_tag, k, rate, slo, a.slo_q, wn, False, PK, PS)
                continue
            gaps = np.random.default_rng(k).exponential(1.0 / rate, wn)
            base = w0
            if a.grid is not None:   # nested windows: KV cached by the previous probe must not help this one
                ok_reset = eng.reset_prefix_cache() if a.harness == "step" else \
                    loop.run_until_complete(eng.reset_prefix_cache())
                if not ok_reset:
                    print(f"[serve2a] WARNING: prefix cache reset failed before probe {k}", flush=True)
            arrive = {i: float(np.cumsum(gaps)[i - base] - np.cumsum(gaps)[idx[0] - base]) for i in idx}
            pre0 = SCHED["preempt"]
            t_start = time.time()  # wall clock of this rate (not `start`, the first timed request index)
            done_rows = []

            def over():  # the q-quantile already misses the SLO
                return slo is not None and max(viol.values()) > allowed

            def on_output(p, o, t):
                """One cumulative RequestOutput of request p seen at time t (s since t_start); records the row when
                the request finished and returns whether it did."""
                if p["first"] is None and o.outputs and len(o.outputs[0].token_ids) >= 1:
                    p["first"] = t
                if o.outputs:  # tokens new in this step all arrive now (DELTA: this step's tokens only)
                    new = o.outputs[0].token_ids
                    p["tok_t"] += [t] * (len(new) if delta else len(new) - len(p["tok_t"]))
                    if delta and len(p.setdefault("text", "")) < 200:
                        p["text"] += o.outputs[0].text
                if not o.finished:
                    return False
                i = p["i"]
                text = p.get("text", "")[:200] if delta else o.outputs[0].text
                n_out = len(p["tok_t"]) if delta else len(o.outputs[0].token_ids)
                row = {"system": a.system, "ds": a.ds, "workload": a.workload, "rate": rate, "idx": i,
                       "ttft_s": p["first"] - arrive[i], "out_tokens": n_out,
                       # TPOT as MLPerf / vLLM bench serve: (last token - first token) / (output tokens - 1)
                       "tpot_s": (t - p["first"]) / (n_out - 1) if n_out > 1 else None,
                       "arrive_s": arrive[i], "done_s": t, "prompt_tokens": len(prompts[i]),
                       "tok_t": [round(x, 4) for x in p["tok_t"]],
                       "cached_tokens": getattr(o, "num_cached_tokens", None), "output": text,
                       "f1": f1_max(text, reqs[i]["answers"], tok) if reqs else None,
                       "orig": reqs[i].get("orig") if reqs else None,
                       "warm_replayed": first - lo, "warm_s": warm_s, "gpu_log": glog,
                       "lmc_failed_alloc_lines": lg.counted}
                if stm is not None:
                    b2 = stm.pop_stats(stm.STATS, o.request_id)
                    lk = b2["lookup"] if b2 else stm.pop_stats(stm.LOOKUP, o.request_id)
                    row.update(b2a=b2, lookup=lk, stored=stm.pop_stats(stm.STORED, o.request_id))
                guard.check_output(sys_tag, i, row["ttft_s"], text, a.system)
                if slo:
                    if len(slo) == 3:
                        row["fluidity"] = fluidity(row["tok_t"], slo[1], row["arrive_s"])
                    row.update(probe=k, slo_viol=violates(row, slo))
                    for c in viol:
                        viol[c] += violates(row, slo, c)
                led.add(keys[i], row)
                done_rows.append(row)
                return True

            if a.harness == "step":
                aborted = serve_step(eng, idx, arrive, t_start, prompts, sp_of, on_output, over)
            else:
                aborted = loop.run_until_complete(serve_async(eng, idx, arrive, t_start, prompts, sp_of, on_output,
                                                              over))
            summarize(sys_tag, rate, done_rows)
            if slo:
                write_probe(led, sys_tag, k, rate, slo, a.slo_q, wn, aborted, PK, PS,
                            {"preempt": SCHED["preempt"] - pre0} if a.sched_log else None)
            if a.sched_log:
                sched_dump(led.dir / "sched" / f"{sys_tag}-p{k}.json", t_start, rate)
            if a.system != "full" and full_f1:
                mine = {r["idx"]: r["f1"] for r in led.rows() if r.get("system") == a.system and
                        r.get("ds") == a.ds and r["_key"].startswith(sys_tag)}
                guard.check_f1_window(f"{sys_tag}@{rate}", mine, full_f1)
            if stm is not None and k == 0 and len(done_rows) >= min(200, a.per):
                hit = chunk_hit(done_rows)
                gb = float(disk_gb or cpu_gb)  # the disk tier holds every stored object (write-through)
                sim = guard.sim_hit(a.ds, gb, start, start + a.per, a.workload)
                print(f"[serve2a] {sys_tag}: chunk hit {hit:.1%} vs simulated {sim:.1%} ({gb:g} GB)", flush=True)
                guard.check_hit_rate(sys_tag, hit, sim)
    led.close()


def sanity(llm, tok, n=16):
    """RAGPulse text is random, so a configuration that breaks the model (wrong kernel, garbage output) would still
    be timed: before timing, answer the first n MuSiQue extended questions (real text, max_tokens 32, greedy) and stop
    with GUARD S1 (exit 3) if the mean F1 is below 0.1 (full BF16 scored 0.41 on these questions, 11 of the 16
    in results/diag_a/20261030T172734-df65578a0f9d-3355.jsonl; garbage output scores ~0)."""
    from vllm import SamplingParams
    rq = requests("musique")[:n]
    pr = build_prompts(tok, "musique")[:n]
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in pr], SamplingParams(temperature=0, max_tokens=32),
                        use_tqdm=False)
    f1 = [f1_max(o.outputs[0].text, r["answers"], tok) for o, r in zip(outs, rq)]
    row = {"sanity_f1": statistics.mean(f1), "n": n, "s": time.time() - t0, "outputs": [o.outputs[0].text for o in outs]}
    print(f"[serve2a] sanity: MuSiQue F1 {row['sanity_f1']:.3f} on {n} questions, e.g. {row['outputs'][:3]}", flush=True)
    if row["sanity_f1"] < 0.1:
        guard.fail("S1", f"MuSiQue F1 {row['sanity_f1']:.3f} < 0.1: the configuration breaks the model")
    return row


def serve_step(eng, idx, arrive, t_start, prompts, sp_of, on_output, over):
    """Serve requests idx at their arrival times (s after t_start) by calling eng.step() (LLMEngine in this process);
    returns whether the probe was aborted."""
    pending, nxt, aborted = {}, 0, False
    while nxt < len(idx) or eng.has_unfinished_requests():
        now = time.time() - t_start
        if not aborted and over():
            # the q-quantile already misses the SLO: stop the probe (MLPerf would run it to the end; this
            # only saves GPU time, the verdict cannot change), drop what is queued or running
            aborted = True
            nxt = len(idx)
            if pending:
                eng.abort_request(list(pending))
                pending.clear()
            continue
        while nxt < len(idx) and arrive[idx[nxt]] <= now:
            i = idx[nxt]
            eng.add_request(str(i), {"prompt_token_ids": prompts[i]}, sp_of(i))
            pending[str(i)] = {"i": i, "first": None, "tok_t": []}
            nxt += 1
        if not eng.has_unfinished_requests():
            if nxt < len(idx):
                time.sleep(max(0.0, min(arrive[idx[nxt]] - now, 0.05)))
            continue
        for o in eng.step():
            p = pending.get(o.request_id)
            if p is not None and on_output(p, o, time.time() - t_start):
                del pending[o.request_id]
    return aborted


async def serve_async(eng, idx, arrive, t_start, prompts, sp_of, on_output, over):
    """serve_step for AsyncLLM: one task per request, started at its arrival time; tokens are timed when this process
    receives them (as a client of `vllm serve` would). Same early stop: once over() holds, no new request starts and
    the running ones are cancelled, which aborts them in vLLM (AsyncLLM.generate, v1/engine/async_llm.py:747)."""
    tasks, stop = [], asyncio.Event()

    async def one(i):
        p = {"i": i, "first": None, "tok_t": []}
        async for o in eng.generate({"prompt_token_ids": prompts[i]}, sp_of(i), str(i)):
            if on_output(p, o, time.time() - t_start) and over() and not stop.is_set():
                stop.set()
                for t in tasks:
                    if t is not asyncio.current_task():
                        t.cancel()

    if over():
        stop.set()
    for i in idx:
        wait = arrive[i] - (time.time() - t_start)
        if wait > 0 and not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), wait)
            except asyncio.TimeoutError:
                pass
        if stop.is_set():
            break
        tasks.append(asyncio.create_task(one(i)))
    res = await asyncio.gather(*tasks, return_exceptions=True)
    err = [r for r in res if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError)]
    if err:
        raise err[0]
    return stop.is_set()


async def drain(eng, prompts, sp, prefix):
    """Run prompts to completion on an AsyncLLM, all submitted at once (warm-up)."""
    async def one(j, p):
        async for _ in eng.generate(p, sp, f"{prefix}{j}"):
            pass
    await asyncio.gather(*(one(j, p) for j, p in enumerate(prompts)))


async def in_loop(fn, **kw):
    """fn(**kw) inside the running event loop (AsyncLLM starts its output tasks there, async_llm.py:205-211)."""
    return fn(**kw)


SCHED = {"preempt": 0, "steps": []}
SCHED_COLS = ["t", "tokens", "decode_reqs", "sched_reqs", "running", "waiting", "kv_usage", "preempt"]


def sched_hook(eng):
    """Wrap the in-process scheduler (VLLM_ENABLE_V1_MULTIPROCESSING=0: LLMEngine.engine_core is an InprocClient whose
    .engine_core is the EngineCore, v1/engine/core_client.py:363 in v0.31.0) so that every schedule() call
    (v1/engine/core.py:640,697) appends one row of SCHED_COLS, and every _preempt_request (v1/core/sched/
    scheduler.py:1538) is counted. A request scheduled for exactly 1 token is counted as decode (no spec decode)."""
    sched = eng.engine_core.engine_core.scheduler
    pre, sch = sched._preempt_request, sched.schedule

    def preempt(*args, **kw):
        SCHED["preempt"] += 1
        return pre(*args, **kw)

    def schedule(*args, **kw):
        so = sch(*args, **kw)
        n = so.num_scheduled_tokens
        run, wait = sched.get_request_counts()
        SCHED["steps"].append([round(time.time(), 4), so.total_num_scheduled_tokens, sum(1 for v in n.values() if v == 1),
                               len(n), run, wait, round(sched.get_kv_cache_usage(), 4), SCHED["preempt"]])
        return so

    sched._preempt_request, sched.schedule = preempt, schedule


def sched_dump(path, t_start, rate):
    """Write this probe's scheduler steps (t relative to t_start), print a short diagnosis, clear the buffer."""
    from bench.common import atomic_write
    st = [[round(s[0] - t_start, 4)] + s[1:] for s in SCHED["steps"]]
    SCHED["steps"] = []
    atomic_write(path, json.dumps({"cols": SCHED_COLS, "rate": rate, "steps": st}))
    if st:
        busy = [s for s in st if s[1] > 0]
        pf = [s[1] - s[2] for s in busy]
        print(f"[serve2a] sched {path.stem}: {len(st)} steps, KV usage max {max(s[6] for s in st):.1%} "
              f"p90 {quantile([s[6] for s in st], 0.9):.1%}, preemptions {st[-1][7] - st[0][7]}, running max "
              f"{max(s[4] for s in st)}, waiting max {max(s[5] for s in st)}, steps with prefill "
              f"{sum(1 for p in pf if p > 0) / max(1, len(busy)):.1%}, prefill tokens/step mean "
              f"{statistics.mean(pf) if pf else 0:.0f}, waiting mean first / last third "
              f"{statistics.mean(s[5] for s in st[:len(st) // 3] or st):.1f} / "
              f"{statistics.mean(s[5] for s in st[-(len(st) // 3):] or st):.1f}", flush=True)


# Decode deadlines by time to first token t (user 2026-10-31, docs/decisions.md; our convention built on Etalon §4.1):
# t < SLACK_TTFT: deadlines start at arrival + SLACK_TTFT (the unused TTFT time is slack for later tokens);
# t >= SLACK_TTFT: deadlines start at the first token, no slack, and the per-token deadline grows linearly from the
# --slo deadline at SLACK_TTFT to DT_HI at TTFT_HI (MLPerf Llama2-70B TPOT 200 ms ~ Brysbaert average reader).
SLACK_TTFT, TTFT_HI, DT_HI = 2.0, 10.0, 0.200


def decode_deadline(t, deadline):
    """Per-token decode deadline for a request whose first token came t s after arrival."""
    if t < SLACK_TTFT:
        return deadline
    return deadline + (DT_HI - deadline) * min(t - SLACK_TTFT, TTFT_HI - SLACK_TTFT) / (TTFT_HI - SLACK_TTFT)


def fluidity(tok_t, deadline, arrive=None):
    """Share of decode tokens (all but the first) that meet their deadline. Token i is due at
    anchor_time + (i - anchor) * dt; an early token leaves slack for the next ones (the anchor stays), a late
    token becomes the new anchor (Etalon §4.1: deadlines reset after a miss, so one stall counts once). With arrive
    (same clock as tok_t) the first anchor and dt follow the rule above; without it the anchor is the first token and
    dt = deadline. None when the request produced fewer than 2 tokens."""
    if len(tok_t) < 2:
        return None
    t_anchor, dt = tok_t[0], deadline
    if arrive is not None:
        t = tok_t[0] - arrive
        dt = decode_deadline(t, deadline)
        if t < SLACK_TTFT:
            t_anchor = arrive + SLACK_TTFT
    anchor, ok = 0, 0
    for i in range(1, len(tok_t)):
        if tok_t[i] <= t_anchor + (i - anchor) * dt + 1e-9:
            ok += 1
        else:
            anchor, t_anchor = i, tok_t[i]
    return ok / (len(tok_t) - 1)


def violates(r, slo, crit=None):
    """Request-level miss of the SLO: crit "ttft", "decode", or None for either."""
    t = r["ttft_s"] > slo[0]
    if len(slo) == 3:
        f = r.get("fluidity")
        d = f is not None and f < slo[2]
    else:
        d = r.get("tpot_s") is not None and r["tpot_s"] > slo[1]
    return {"ttft": t, "decode": d, None: t or d}[crit]


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def probe_pass(rows, slo, q, per):
    """(pass, details) for one probe's request rows. 3-value SLO: at most int((1 - q) * n) requests with TTFT > slo[0]
    and at most int((1 - q) * n) with fluidity < slo[2] (the same counts as the early abort in the probe loop).
    2-value SLO (old runs): q-quantiles of TTFT and TPOT within slo."""
    tq = quantile([r["ttft_s"] for r in rows], q)
    if len(slo) == 3:
        fl = [r.get("fluidity") for r in rows if r.get("fluidity") is not None]
        slow = sum(1 for r in rows if r["ttft_s"] > slo[0])
        bad = sum(1 for f in fl if f < slo[2])
        ok = len(rows) >= per and slow <= int((1 - q) * len(rows)) and bad <= int((1 - q) * len(fl))
        return ok, {"ttft_q": tq, "ttft_slow": slow, "fluidity_bad": bad,
                    "fluidity_q": quantile(fl, 1 - q) if fl else None}
    pq = quantile([r["tpot_s"] for r in rows if r.get("tpot_s") is not None], q)
    ok = len(rows) >= per and tq is not None and tq <= slo[0] and (pq is None or pq <= slo[1])
    return ok, {"ttft_q": tq, "tpot_q": pq}


def pass_prob(rows, slo, q, n_boot=500, seed=0):
    """Share of bootstrap resamples of the probe's requests that pass: the probe verdict's uncertainty from having
    `per` requests only (0.1 < p < 0.9 = too close to call)."""
    if not rows:
        return None
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_boot):
        smp = [rows[j] for j in rng.integers(0, len(rows), len(rows))]
        hits += probe_pass(smp, slo, q, len(smp))[0]
    return hits / n_boot


def write_probe(led, tag, k, rate, slo, q, per, aborted, pk="p", ps="probe", extra=None):
    """Probe summary: pass iff all `per` requests completed and probe_pass holds; an aborted probe failed (one
    criterion already missed on more than (1 - q) * per requests, so the verdict could not change)."""
    rows = [r for r in led.rows() if r.get("_key", "").startswith(f"{tag}-{pk}{k}-")]
    ok, det = probe_pass(rows, slo, q, per)
    ok = ok and not aborted
    pp = None if aborted else pass_prob(rows, slo, q)
    s = {"probe": k, "rate": rate, "pass": ok, "aborted": aborted, "n": len(rows), **det, "pass_prob": pp,
         "uncertain": pp is not None and 0.1 < pp < 0.9,
         "viol": sum(r.get("slo_viol", False) for r in rows), "slo": slo, "q": q}
    s.update(extra or {})
    led.add(f"{tag}-{ps}{k}", s)
    print(f"[serve2a] {tag} probe {k}: rate {rate:.3f} {'PASS' if ok else 'FAIL'} n={len(rows)} {det} "
          f"pass_prob={pp}{' UNCERTAIN' if s['uncertain'] else ''}{' (aborted)' if aborted else ''}", flush=True)


def search_plan(probes, first, max_probes, tol):
    """(next probe index, its rate) or None when done: double the rate until a probe fails, then bisect between the
    largest passing and the smallest failing rate until they are within tol (or max_probes are used)."""
    k = len(probes)
    if k >= max_probes:
        return None
    hist = [probes[i] for i in sorted(probes)]
    fails = [p["rate"] for p in hist if not p["pass"]]
    passes = [p["rate"] for p in hist if p["pass"]]
    if not fails:
        return k, round(first * 2 ** k, 4)
    hi = min(fails)
    lo = max([r for r in passes if r < hi], default=0.0)
    if hi - lo <= tol:
        return None
    return k, round((lo + hi) / 2 if lo > 0 else hi / 2, 4)


def search_result(probes):
    """Throughput = largest passing rate; the true value lies in [max_pass_rate, min_fail_rate] (search resolution),
    and probes whose bootstrap pass probability is within (0.1, 0.9) are listed: near those rates the verdict is
    within sampling noise."""
    passes = [p["rate"] for p in probes.values() if p["pass"]]
    fails = [p["rate"] for p in probes.values() if not p["pass"]]
    return {"max_pass_rate": max(passes, default=None), "min_fail_rate": min(fails, default=None),
            "uncertain_rates": sorted(p["rate"] for p in probes.values() if p.get("uncertain")),
            "probes": len(probes)}


# Rate grid of --grid (2026-10-31): ~9 % steps, 0.125 req/s at j = 0, 1 at 24, 2 at 32, 8 at 48
GRID_BASE, GRID_STEPS, GRID_MAX = 0.125, 8, 48


def grid_rate(j):
    return round(GRID_BASE * 2 ** (j / GRID_STEPS), 4)


def grid_n(j, per, min_duration):
    """Requests of the probe at grid index j: at least `per`, and at least min_duration seconds of arrivals."""
    import math
    return max(per, math.ceil(min_duration * grid_rate(j)))


def grid_plan(probes, j0, chal=None, max_probes=8):
    """Next grid index to probe, or None when done. probes: {j: summary with "pass"}.
    No challenge: start at j0; up by 8 (x2 rate) while passing, down by 8 while failing, then bisect the indices
    until the largest pass and the smallest fail are adjacent (resolution one grid step, ~9 %).
    Challenge (LO, HI = where the incumbent passed / failed): probe HI; if it passes, the candidate is better and its
    knee is found by galloping search upward from HI (HI + 1, HI + 3, HI + 7, ...: Bentley & Yao, "An almost optimal
    algorithm for unbounded searching", IPL 5(3), 1976), then bisection; most wins are by 1-2 steps, which this
    settles in 1-3 probes instead of 4 (user 2026-10-31); if it fails, stop: the incumbent stays either way, so telling a tie from a loss would only
    cost a probe (user 2026-10-31: drop it; before that, a failing candidate was also probed at LO)."""
    if len(probes) >= max_probes:
        return None
    ok = sorted(j for j, p in probes.items() if p["pass"])
    bad = sorted(j for j, p in probes.items() if not p["pass"])
    if chal is not None:
        lo, hi = chal
        if hi not in probes:
            return min(hi, GRID_MAX)
        if not probes[hi]["pass"]:
            return None
    if not probes:
        return j0
    if not bad:
        if ok[-1] >= GRID_MAX:
            return None
        if chal is not None:   # galloping from HI: k passes at or above HI -> next HI + 2^k - 1
            k = sum(1 for j in ok if j >= chal[1])
            return min(chal[1] + 2 ** k - 1, GRID_MAX)
        return min(ok[-1] + 8, GRID_MAX)
    if not ok:
        return max(bad[0] - 8, 0) if bad[0] > 0 else None
    lo_j = max([j for j in ok if j < bad[0]], default=None)
    if lo_j is None:   # every pass lies above the smallest fail (noise): bisect below that fail
        return max(bad[0] - 8, 0) if bad[0] > 0 and bad[0] - 8 not in probes else None
    if bad[0] - lo_j <= 1:
        return None
    return (lo_j + bad[0]) // 2


def grid_result(probes):
    """lo = largest passing index below the smallest failing one (None if none), hi = smallest failing index."""
    ok = [j for j, p in probes.items() if p["pass"]]
    bad = [j for j, p in probes.items() if not p["pass"]]
    hi = min(bad, default=None)
    lo = max([j for j in ok if hi is None or j < hi], default=None)
    return {"lo": lo, "hi": hi, "lo_rate": None if lo is None else grid_rate(lo),
            "hi_rate": None if hi is None else grid_rate(hi), "probes": len(probes),
            "uncertain": sorted(j for j, p in probes.items() if p.get("uncertain")),
            "preempt": sum(p.get("preempt", 0) or 0 for p in probes.values())}


def write_result(path, tag, res, probes):
    if not path:
        return
    from bench.common import atomic_write
    atomic_write(Path(path), json.dumps({"tag": tag, **res, "probe_rows": {str(j): probes[j] for j in sorted(probes)}},
                                        default=str))


def chunk_hit(rows):
    """Context chunks (segments after the instruction head; the query is not a segment) hit at lookup / all."""
    hit = tot = 0
    for r in rows:
        lk = r.get("lookup")
        tot += lk["segments"] - 1 if lk else 6   # context segments = segments after the instruction head
        if lk:
            hit += max(0, lk["hit_segments"] - 1)
    return hit / max(1, tot)


def summarize(tag, rate, rows):
    if not rows:
        return
    t = sorted(r["ttft_s"] for r in rows)
    q = lambda p: t[min(len(t) - 1, int(p * len(t)))]
    span = max(r["done_s"] for r in rows) - min(r["arrive_s"] for r in rows)
    print(f"[serve2a] {tag} rate {rate}: n={len(rows)} TTFT p50 {q(0.5):.2f} p90 {q(0.9):.2f} s, "
          f"F1 {statistics.mean(r['f1'] for r in rows) if rows[0]['f1'] is not None else float('nan'):.3f}, served {len(rows) / span:.3f} req/s"
          + (f", chunk hit {chunk_hit(rows):.1%}" if rows[0].get("system") in ("blend", "cbe") else ""), flush=True)


def shutdown_engines():
    """os._exit skips atexit and __del__: stop the AsyncLLM engine core child process explicitly."""
    for e in ENGINES:
        try:
            e.shutdown()
        except Exception:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        shutdown_engines()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)  # LMCache background threads keep the process alive after an exception (seen in p1b)
    shutdown_engines()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
