"""Summaries straight from results/ (no numbers typed by hand).

  python3 bench/analyze.py p1        # memory budget, MoE latency vs tokens (H1), prefill MFU (H2)
  python3 bench/analyze.py quality   # mean score / TTFT per (system, dataset), bootstrap 95% CI of score delta
  python3 bench/analyze.py kvdebug results/kvdebug_layers.jsonl   # per-layer KV deviation profile (A11)
  python3 bench/analyze.py diag diag_Qwen3-0_6B   # ref/diag.py: blend vs full on small models (teacher forcing)
  python3 bench/analyze.py serve     # Fig. 14: TTFT (arrival -> first token) per (system, dataset, rate)
"""
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rows(exp):
    sys.path.insert(0, str(ROOT / "infra"))
    from ckpt import invalid_keys
    bad = invalid_keys(ROOT / "results" / exp)
    out = []
    for f in sorted((ROOT / "results" / exp).glob("*.jsonl")):
        if f.name == "_invalid.jsonl":
            continue
        meta = None
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if "_meta" in r:
                meta = r["_meta"]
            elif (r.get("_key"), r.get("_t")) not in bad:
                r["_file_meta"] = meta
                out.append(r)
    return out


def p1():
    rs = rows("p1_layers")
    for r in rs:
        if r.get("kind") == "mem":
            print(f"[mem] {r['_key']}: weights {r['weights_gib']:.2f} GiB, KV {r['kv_tokens']} tokens "
                  f"({r['num_gpu_blocks']} blocks x {r['block_size']}), free after init {r['free_gib_after_init']:.2f} "
                  f"of {r['total_gib']:.2f} GiB, engine init {r['engine_init_s']:.0f}s")
    for r in rs:
        if r.get("kind") == "smoke":
            print(f"[smoke] {r['_key']}: {r['prompt_tokens']} tok, f1={r['f1']:.2f} out={r['output']!r} gold={r['answers']}")
    moe = defaultdict(list)
    for r in rs:
        if r.get("kind") == "moe":
            act = r["_key"].split("-")[1]
            moe[(act, r["layer"], r["tokens"])].append(r["ms_p50"])
    if moe:
        print("\n[H1] MoE block latency (median over reps of per-run p50), ms; us/token")
        acts = sorted({k[0] for k in moe})
        toks = sorted({k[2] for k in moe})
        print("tokens " + " ".join(f"{a + ' L' + str(l):>14}" for a in acts for l in (0, 24, 47)))
        for t in toks:
            cells = []
            for a in acts:
                for l in (0, 24, 47):
                    v = moe.get((a, l, t))
                    cells.append(f"{st.median(v):8.3f} {1e3 * st.median(v) / t:5.1f}" if v else " " * 14)
            print(f"{t:6d} " + " ".join(cells))
    pre = defaultdict(list)
    for r in rs:
        if r.get("kind") == "prefill":
            pre[(r["_key"].split("-")[1], r["tokens"])].append(r)
    if pre:
        print("\n[H2] full prefill (wall, max_tokens=1): ms p50, MFU lower bound (PLAN.md formula, 121 TFLOPS)")
        for (a, t), v in sorted(pre.items()):
            print(f"{a:6s} T={t:5d}  {st.median(x['ms_p50'] for x in v):8.1f} ms  "
                  f"MFU {st.median(x['mfu_lower_bound'] for x in v):.3f}  ({len(v)} reps)")


def boot_ci(d, n=2000, seed=0):
    rng = random.Random(seed)
    ms = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def quality(exp="quality"):
    """Deltas are paired per request: blend/reuse/prefix vs full_sep with the same separator (identical tokens);
    full_sep vs full isolates the separator's own effect. Tags without "-sA" used " # # " (0 LMCache hits)."""
    rs = [r for r in rows(exp) if "score" in r]
    by = defaultdict(dict)
    for r in rs:
        tag = r["_key"][: -len(r["id"]) - 1]  # key = f"{sys_tag}-{row id}"
        by[(tag, r["ds"])][r["id"]] = r
    print(f"{'system':28s} {'dataset':16s} {'n':>4s} {'score':>7s} {'Δ vs base [95% CI]':>28s} {'TTFT p50 s':>10s}")
    for (tag, ds), d in sorted(by.items(), key=lambda x: (x[0][1], x[0][0])):
        base_tag = "full_sep-sA" if "-sA" in tag else ("full_sep" if tag != "full_sep" else "full")
        if tag == "full_sep-sA":
            base_tag = "full"
        base = by.get((base_tag, ds), {})
        common = [i for i in d if i in base]
        delta = ""
        if common and tag not in ("full",):
            diffs = [d[i]["score"] - base[i]["score"] for i in common]
            lo, hi = boot_ci(diffs)
            delta = f"{st.mean(diffs):+.3f} [{lo:+.3f},{hi:+.3f}] vs {base_tag}"
        tt = [r["ttft_s"] for r in d.values() if r.get("ttft_s") is not None]
        print(f"{tag:28s} {ds:16s} {len(d):4d} {st.mean(r['score'] for r in d.values()):7.3f} {delta:>28s} "
              f"{st.median(tt) if tt else float('nan'):10.3f}")


def serve(exp="serve"):
    """Fig. 14 equivalent: one row per (system, dataset, rate); only timed requests are recorded (warm-up skipped)."""
    # served/s: timed requests / (last first-token time - first arrival); equals the offered rate when the system
    # keeps up, and is the system's capacity when it saturates
    served = lambda v: len(v) / (max(x["arrive_s"] + x["ttft_s"] for x in v) - min(x["arrive_s"] for x in v))
    by = defaultdict(list)
    for r in rows(exp):
        if "ttft_s" in r:
            m = r["_file_meta"] or {}
            by[(m.get("ds"), m.get("rate"), m.get("system") + ("-rg" if m.get("rope_gpu") else "")
               + (f"-cpu{m['lmc_cpu_gb']}" if m.get("lmc_cpu_gb") not in (None, "8") else ""), m.get("r"))].append(r)
    print(f"{'dataset':8s} {'rate':>5s} {'system':14s} {'n':>5s} {'TTFT mean':>9s} {'p50':>7s} {'p90':>7s} {'p99':>7s} "
          f"{'tok':>6s} {'served/s':>8s} host")
    for (ds, rate, sysn, rr), v in sorted(by.items(), key=lambda x: tuple(str(y) for y in x[0])):
        t = sorted(x["ttft_s"] for x in v)
        q = lambda p: t[min(len(t) - 1, int(p * len(t)))]
        m = v[0]["_file_meta"] or {}
        host = f"{m.get('vast_id')} H2D {(m.get('probe') or {}).get('h2d_gbps')} GB/s"
        print(f"{ds:8s} {rate:5.2f} {sysn + (f'-r{rr}' if sysn.startswith('blend') else ''):14s} {len(t):5d} {st.mean(t):9.3f} "
              f"{q(.5):7.3f} {q(.9):7.3f} {q(.99):7.3f} {st.mean(x['prompt_tokens'] for x in v):6.0f} {served(v):8.3f} {host}")


def _ranks(x):
    order = sorted(range(len(x)), key=x.__getitem__)
    r = [0] * len(x)
    for i, j in enumerate(order):
        r[j] = i
    return r


def _spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def kvdebug(path, top=0.15):
    """Relative deviation |KV_chunk-alone - KV_full-context| / |KV_full-context| per token (blend/patch.py item 8,
    r=1.0 run). Gap tokens (separators, no cached KV) excluded. Rows: layer x request, in file order."""
    rs = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rs:
        by[r["layer"]].append(r)
    nreq = min(len(v) for v in by.values())
    keep = lambda r: [i for i in range(r["n"]) if i not in set(r["gaps"])]
    base = {j: by[1][j] for j in range(nreq)} if 1 in by else None
    print(f"{path}: {nreq} requests, {len(by)} layers; top share = fraction of sum(V dev^2) in the top {top:.0%} tokens")
    print(f"{'layer':>5s} {'V med':>6s} {'K med':>6s} {'top share V':>11s} {'Spearman V vs L1':>16s}")
    for L in sorted(by):
        vm, km, sh, sp = [], [], [], []
        for j in range(nreq):
            r = by[L][j]
            idx = keep(r)
            v = [r["v_rel"][i] for i in idx]
            vm.append(st.median(v)); km.append(st.median(r["k_rel"][i] for i in idx))
            sq = sorted((x * x for x in v), reverse=True)
            sh.append(sum(sq[: int(top * len(sq))]) / sum(sq))
            if base is not None:
                sp.append(_spearman(v, [base[j]["v_rel"][i] for i in idx]))
        print(f"{L:5d} {st.mean(vm):6.3f} {st.mean(km):6.3f} {st.mean(sh):11.3f} {st.mean(sp) if sp else float('nan'):16.3f}")


def diag(*exps):
    """ref/diag.py rows: per variant mean d_nll (answer NLL/token, blend - full) with bootstrap CI, first-token
    agreement, KL at the last prompt token, query hidden-state deviation at 25/50/75/100% depth; KV profile."""
    for exp in exps:
        rs = [r for r in rows(exp) if "nll_full" in r]
        if not rs:
            continue
        print(f"== {exp}: n={len(rs)}, mean NLL full {st.mean(r['nll_full'] for r in rs):.3f}, "
              f"prompt {st.mean(r['prompt_tokens'] for r in rs):.0f} tok")
        names = [k for k in rs[0] if isinstance(rs[0][k], dict) and "d_nll" in rs[0][k]]
        print(f"  {'variant':14s} {'d_nll [95% CI]':>26s} {'top1':>5s} {'KL':>6s}  hdev@25/50/75/100%")
        for v in names:
            d = [r[v]["d_nll"] for r in rs]
            lo, hi = boot_ci(d)
            L = len(rs[0][v]["hdev"])
            hd = [st.mean(r[v]["hdev"][min(L - 1, int(f * L))] for r in rs) for f in (0.25, 0.5, 0.75, 1.0)]
            print(f"  {v:14s} {st.mean(d):+8.3f} [{lo:+.3f},{hi:+.3f}] {st.mean(r[v]['top1'] for r in rs):5.2f} "
                  f"{st.mean(r[v]['kl'] for r in rs):6.3f}  " + " ".join(f"{x:.3f}" for x in hd))
        prof = defaultdict(list)
        for r in rs:
            for l, x in r["kv_profile"].items():
                prof[int(l)].append(x)
        print("  KV profile (layer: V med / top-15% share): " + ", ".join(
            f"L{l}: {st.mean(x['v_med'] for x in v):.2f}/{st.mean(x['top15'] for x in v):.2f}" for l, v in sorted(prof.items())))


def diagattn(*exps):
    """ref/diag_attn.py rows: full-prefill attention sparsity at the query rows, then per variant KL / first-token
    agreement and attention deviation (paper §4.1, mean over layers as Fig. 6, and at 25/50/75/100% depth)."""
    for exp in exps:
        rs = [r for r in rows(exp) if "full" in r]
        if not rs:
            continue
        L = len(rs[0]["full"])
        at = [min(L - 1, int(f * L)) for f in (0.25, 0.5, 0.75, 1.0)]
        print(f"== {exp}: n={len(rs)}, prompt {st.mean(r['prompt_tokens'] for r in rs):.0f} tok, {L} layers")
        for k in ("ent", "ctx", "top15", "sink"):
            print(f"  full {k:5s} @25/50/75/100%: " + " ".join(f"{st.mean(r['full'][l][k] for r in rs):.3f}" for l in at)
                  + f"   mean over layers {st.mean(st.mean(x[k] for x in r['full']) for r in rs):.3f}")
        names = [k for k in rs[0] if isinstance(rs[0][k], dict) and "dattn" in rs[0][k]]
        print(f"  {'variant':14s} {'KL [95% CI]':>24s} {'top1':>5s} {'dattn mean':>10s}  dattn@25/50/75/100%")
        for v in names:
            kl = [r[v]["kl"] for r in rs]
            lo, hi = boot_ci(kl)
            da = st.mean(st.mean(r[v]["dattn"]) for r in rs)
            print(f"  {v:14s} {st.mean(kl):7.3f} [{lo:.3f},{hi:.3f}] {st.mean(r[v]['top1'] for r in rs):5.2f} "
                  f"{da:10.4f}  " + " ".join(f"{st.mean(r[v]['dattn'][l] for r in rs):.4f}" for l in at))


def diagsink(*exps):
    """ref/diag_sink.py rows: per variant (old KV of passages computed std / behind <|im_start|> / behind the
    instruction prefix) KL, first-token agreement, attention deviation and the query's attention mass on chunk starts."""
    for exp in exps:
        rs = [r for r in rows(exp) if "cs_full" in r]
        if not rs:
            continue
        L = len(rs[0]["cs_full"])
        at = [min(L - 1, int(f * L)) for f in (0.25, 0.5, 0.75, 1.0)]
        print(f"== {exp}: n={len(rs)}, prompt {st.mean(r['prompt_tokens'] for r in rs):.0f} tok, "
              f"{st.mean(r['n_chunks'] for r in rs):.0f} passage chunks, {L} layers")
        print(f"  full: mass on chunk starts mean {st.mean(st.mean(r['cs_full']) for r in rs):.4f}  @25/50/75/100%: "
              + " ".join(f"{st.mean(r['cs_full'][l] for r in rs):.4f}" for l in at))
        names = [k for k in rs[0] if isinstance(rs[0][k], dict) and "cs" in rs[0][k]]
        print(f"  {'variant':12s} {'KL [95% CI]':>24s} {'top1':>5s} {'dattn':>7s} {'cs mean':>8s}  cs@25/50/75/100%")
        for v in names:
            kl = [r[v]["kl"] for r in rs]
            lo, hi = boot_ci(kl)
            print(f"  {v:12s} {st.mean(kl):7.3f} [{lo:.3f},{hi:.3f}] {st.mean(r[v]['top1'] for r in rs):5.2f} "
                  f"{st.mean(st.mean(r[v]['dattn']) for r in rs):7.4f} {st.mean(st.mean(r[v]['cs']) for r in rs):8.4f}  "
                  + " ".join(f"{st.mean(r[v]['cs'][l] for r in rs):.4f}" for l in at))


def diagmask(*exps):
    """ref/diag_mask.py rows: KL / first-token agreement per variant (old KV std|instr, r, mask br|exact)."""
    for exp in exps:
        rs = [r for r in rows(exp) if "q0" in r]
        if not rs:
            continue
        print(f"== {exp}: n={len(rs)}, prompt {st.mean(r['prompt_tokens'] for r in rs):.0f} tok")
        for v in [k for k in rs[0] if isinstance(rs[0][k], dict) and "kl" in rs[0][k]]:
            kl = [r[v]["kl"] for r in rs]
            lo, hi = boot_ci(kl)
            print(f"  {v:18s} KL {st.mean(kl):6.3f} [{lo:.3f},{hi:.3f}]  top1 {st.mean(r[v]['top1'] for r in rs):.2f}")


def methods(exp="quality", ref="blend-r0.16-cl1-sA-rg-Ehkvd0.16cl1k"):
    """Phase-2 method rows (engine, tag "-E<spec>") on the paper6 sets: per system and dataset, paired delta vs
    full_sep-sA (all requests, and B0-filtered = requests where full_sep scores > 0, as recommended by arXiv
    2609.31415 §4.1), paired delta vs the engine HKVD control `ref`, TTFT p50 and engine time p50."""
    R = rows(exp)
    by = defaultdict(dict)
    partial = defaultdict(int)
    for r in R:
        if r["ds"].endswith("_paper6"):
            # partial LMCache hit (lookup stopped at a missing segment, A14): the uncached chunks are recomputed by
            # vLLM as if they were query, so the row is not the method under test. Full hits leave query + sep ~60
            if r.get("lmc_hit_tokens") is not None and r["prompt_tokens"] - r["lmc_hit_tokens"] > 200:
                partial[r["_key"].rsplit("-" + r["ds"], 1)[0]] += 1
                continue
            by[(r["_key"].rsplit("-" + r["ds"], 1)[0], r["ds"])][r["id"]] = r
    if partial:
        print("excluded partial-hit rows:", dict(partial))
    tags = sorted({t for t, _ in by if "-E" in t or t in ("blend-r0.16-cl1-sA-rg", "blend-r0.8-cl1-sA-rg")})
    print(f"{'system':42s} {'ds':15s} {'n':>4s} {'F1':>6s} {'d vs full [CI]':>24s} {'d B0':>7s} {'d vs ctrl [CI]':>24s} "
          f"{'TTFT':>6s} {'eng s':>6s}")
    for ds in ("musique_paper6", "wikimqa_paper6"):
        base, ctrl = by.get(("full_sep-sA", ds), {}), by.get((ref, ds), {})
        for t in tags:
            cur = by.get((t, ds))
            if not cur:
                continue
            ids = [i for i in cur if i in base]
            d = [cur[i]["score"] - base[i]["score"] for i in ids]
            lo, hi = boot_ci(d)
            b0 = [cur[i]["score"] - base[i]["score"] for i in ids if base[i]["score"] > 0]
            ic = [i for i in cur if i in ctrl]
            dc = [cur[i]["score"] - ctrl[i]["score"] for i in ic]
            clo, chi = boot_ci(dc) if dc else (float("nan"), float("nan"))
            eng = [cur[i]["engine"]["engine_s"] for i in cur if "engine" in cur[i]]
            print(f"{t:42s} {ds:15s} {len(ids):4d} {st.mean(cur[i]['score'] for i in ids):6.3f} "
                  f"{st.mean(d):+.3f} [{lo:+.3f},{hi:+.3f}] {st.mean(b0) if b0 else float('nan'):+7.3f} "
                  f"{(st.mean(dc) if dc else float('nan')):+.3f} [{clo:+.3f},{chi:+.3f}] "
                  f"{st.median(cur[i]['ttft_s'] for i in cur):6.3f} {(st.median(eng) if eng else float('nan')):6.3f}")


def _judge_key(rid, output):
    import hashlib
    sys.path.insert(0, str(ROOT / "bench"))
    from metrics import parse_generation
    return hashlib.sha1(f"{rid}\x00{parse_generation(output).strip()}".encode()).hexdigest()[:12]


def judge_verdicts():
    """LLM-judge verdicts (results/judge/out/*.jsonl, rubric results/judge/RUBRIC.md): key -> 0/1."""
    out = {}
    for f in sorted((ROOT / "results/judge/out").glob("*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            out[r["k"]] = int(r["v"])
    return out


# judged sets: the 350 round-1 questions and the round-1.5 sets (bench/data_r15.py, 2026-10-30)
JUDGE_DS = ("musique_paper6", "wikimqa_paper6", "musique_r15", "wikimqa_r15")


def judge_todo(*exps):
    """Write results/judge/batches/new_<n>.jsonl with the (question, answer) pairs of `exps` not judged yet."""
    import re
    V = judge_verdicts()
    sys.path.insert(0, str(ROOT / "bench"))
    from metrics import parse_generation
    Q = {}
    for ds in JUDGE_DS:
        if not (ROOT / "data/quality" / f"{ds}.jsonl").exists():
            continue
        for l in open(ROOT / "data/quality" / f"{ds}.jsonl"):
            r = json.loads(l)
            Q[r["id"]] = (re.search(r"Question:(.*?)\nAnswer:", r["chunks"][-1], re.S).group(1).strip(), r["answers"])
    todo = {}
    for exp in exps or ("quality",):
        for r in rows(exp):
            if r["ds"] in JUDGE_DS:
                k = _judge_key(r["id"], r["output"])
                if k not in V:
                    todo[k] = (r["id"], parse_generation(r["output"]).strip())
    n = len(list((ROOT / "results/judge/batches").glob("new_*.jsonl")))
    path = ROOT / "results/judge/batches" / f"new_{n}.jsonl"
    if todo:
        with open(path, "w") as f:
            for k, (i, a) in sorted(todo.items()):
                f.write(json.dumps({"k": k, "question": Q[i][0], "gold": Q[i][1], "answer": a}) + "\n")
    print(f"{len(todo)} unjudged pairs" + (f" -> {path}" if todo else ""))


def flips(exp="quality", defn="cover", *tags):
    """Paired correct/incorrect flips vs full_sep-sA (user's proposal, 2026-10-17): among the questions full answers
    correctly, how many does a system lose, and how many full misses does it gain; exact two-sided McNemar test on
    (lost, gained). Counting both directions removes the bias of looking at the full-correct set only (lucky full
    answers flip back on any rerun: r = 0.8 loses ~6 and gains ~6-10). correct = "cover": a normalized gold alias is a
    substring of the normalized first answer line (metrics.parse_generation); "f1": F1 >= 0.5; "judge": LLM-judge verdict
    (results/judge, Claude subagents, blinded, rubric results/judge/RUBRIC.md). Partial-hit rows
    are excluded as in methods()."""
    import math
    sys.path.insert(0, str(ROOT / "bench"))
    from metrics import normalize_answer, parse_generation
    gold = {}
    for ds in ("musique_paper6", "wikimqa_paper6"):
        for l in open(ROOT / "data/quality" / f"{ds}.jsonl"):
            r = json.loads(l)
            gold[r["id"]] = r["answers"]

    V = judge_verdicts() if defn == "judge" else {}

    def ok(r):
        if defn == "judge":
            return V[_judge_key(r["id"], r["output"])] == 1
        if defn == "f1":
            return r["score"] >= 0.5
        pred = normalize_answer(parse_generation(r["output"]))
        return any(normalize_answer(a) and normalize_answer(a) in pred for a in gold[r["id"]])

    def mcnemar(b, c):
        n = b + c
        return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

    by = defaultdict(dict)
    for r in rows(exp):
        if r["ds"].endswith("_paper6") and not (r.get("lmc_hit_tokens") is not None
                                                and r["prompt_tokens"] - r["lmc_hit_tokens"] > 200):
            by[(r["_key"].rsplit("-" + r["ds"], 1)[0], r["ds"])][r["id"]] = r
    sel = tags or sorted({t for t, _ in by if t.startswith(("blend", "reuse"))})
    for ds in ("musique_paper6", "wikimqa_paper6"):
        base = by[("full_sep-sA", ds)]
        print(f"== {ds} (correct = {defn}): full correct {sum(map(ok, base.values()))}/{len(base)}")
        for t in sel:
            cur = by.get((t, ds))
            if not cur:
                continue
            ids = [i for i in cur if i in base]
            if len(ids) < len(base) * 0.9:
                continue
            fc = sum(ok(base[i]) for i in ids)
            lost = sum(ok(base[i]) and not ok(cur[i]) for i in ids)
            gain = sum(not ok(base[i]) and ok(cur[i]) for i in ids)
            acc = sum(ok(cur[i]) for i in ids) / len(ids)
            print(f"  {t:46s} n={len(ids):3d} acc {acc:.3f} lost {lost:3d}/{fc} ({lost / max(1, fc):4.0%}) gained {gain:3d} "
                  f"net {lost - gain:+3d} ({(lost - gain) / len(ids):+.1%} of questions) McNemar p={mcnemar(lost, gain):.3f}")


if __name__ == "__main__":
    {"p1": p1, "quality": quality, "serve": serve, "kvdebug": kvdebug, "diag": diag,
     "diagattn": diagattn, "diagsink": diagsink, "diagmask": diagmask, "methods": methods, "flips": flips, "judge_todo": judge_todo}[sys.argv[1]](*sys.argv[2:])
