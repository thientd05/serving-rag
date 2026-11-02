"""Blind re-judge of the answers that decide lost/gained (reports/quality_accept.md §3e, 2026-10-24).
  python3 bench/rejudge_build.py build      -> results/judge/rejudge/items_NN.jsonl (shuffled, ~115 items each)
  python3 bench/rejudge_build.py majority   -> results/judge/out/zzz_rejudge_majority.jsonl + agreement stats
Panels write results/judge/rejudge/p{1,2,3}_NN.jsonl ({"k","v","note"}).
Consistency rule (reports/quality_accept.md §3g, 2026-10-30): answers to one question that are equal after
normalize_answer get one verdict; each group with different effective verdicts is re-judged as one item.
  python3 bench/rejudge_build.py cbuild     -> results/judge/consistency/items.jsonl + groups.json
  python3 bench/rejudge_build.py cmajority  -> results/judge/out/zzzz_consistency.jsonl + agreement stats
Panels write results/judge/consistency/p{1,2,3}.jsonl.
"""
import hashlib
import collections
import glob
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accept_table as at  # noqa: E402
from metrics import normalize_answer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results/judge/rejudge"
SIZE = 115


def batches_text():
    B = {}
    for f in glob.glob(str(ROOT / "results/judge/batches/*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            B[r["k"]] = r
    return B


def scope():
    J = at._judge_key
    old, kvq, r1a, r1b, r1c, noise = (at.load("quality", partial_filter=True), at.load("quality_kvq"),
                                      at.load("quality_r1a"), at.load("quality_r1b"), at.load("quality_r1c"),
                                      at.load("quality_noise"))
    pairs = []
    for d, lst in ((old, at.CB), (kvq, at.KVQ), (r1a, at.R1A), (r1b, at.R1B), (r1c, at.R1C)):
        pairs += [(d[at.REF], d[t]) for _, t in lst if t in d and at.REF in d]
    pairs += list(itertools.combinations([v for k, v in noise.items() if k.startswith(at.REF)], 2))
    keys = set()
    for a, b in pairs:
        for ds in at.DS:
            for i in set(a.get(ds, {})) & set(b.get(ds, {})):
                if a[ds][i]["output"] != b[ds][i]["output"]:
                    keys |= {J(i, a[ds][i]["output"]), J(i, b[ds][i]["output"])}
    # every answer of a group judged inconsistently (same question, same normalized answer, different verdicts)
    B = batches_text()
    grp = collections.defaultdict(list)
    for k, r in B.items():
        if k in at.V:
            grp[(r["question"], normalize_answer(r["answer"].split("\n")[0]))].append(k)
    for ks in grp.values():
        if len({at.V[k] for k in ks}) > 1:
            keys |= set(ks)
    return sorted(keys), B, len(pairs)


def build():
    keys, B, npairs = scope()
    missing = [k for k in keys if k not in B]
    assert not missing, f"{len(missing)} keys without text"
    random.Random(20261024).shuffle(keys)
    n = (len(keys) + SIZE - 1) // SIZE
    for j in range(n):
        with open(D / f"items_{j:02d}.jsonl", "w") as f:
            for k in keys[j::n]:
                r = B[k]
                f.write(json.dumps({"k": k, "question": r["question"], "gold": r["gold"], "answer": r["answer"]}) + "\n")
    print(f"{npairs} comparisons, {len(keys)} answers -> {n} batches in {D}")


def majority():
    items = {}
    for f in sorted(D.glob("items_*.jsonl")):
        for l in open(f):
            items[json.loads(l)["k"]] = f.name
    P = {}
    for p in (1, 2, 3):
        P[p] = {}
        for f in sorted(D.glob(f"p{p}_*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                P[p][r["k"]] = int(r["v"])
    miss = {p: len(set(items) - set(P[p])) for p in P}
    if any(miss.values()):
        sys.exit(f"missing verdicts per panel: {miss}")
    out = ROOT / "results/judge/out/zzz_rejudge_majority.jsonl"
    agree3 = flip = 0
    with open(out, "w") as f:
        for k in sorted(items):
            vs = [P[p][k] for p in (1, 2, 3)]
            v = int(sum(vs) >= 2)
            agree3 += len(set(vs)) == 1
            flip += at.V.get(k) is not None and at.V[k] != v
            f.write(json.dumps({"k": k, "v": v, "note": f"rejudge majority {vs}"}) + "\n")
    pa = {f"p{a}-p{b}": sum(P[a][k] == P[b][k] for k in items) / len(items) for a, b in ((1, 2), (1, 3), (2, 3))}
    print(f"{len(items)} answers; all 3 panels agree {agree3} ({100*agree3/len(items):.1f}%); pairwise "
          + ", ".join(f"{k} {100*v:.1f}%" for k, v in pa.items())
          + f"; majority differs from old verdict on {flip} ({100*flip/len(items):.1f}%) -> {out}")


C = ROOT / "results/judge/consistency"


def conflict_groups():
    """{group id: (question, gold, normalized answer, [keys])} for every (question, normalized first line) group whose
    effective verdicts (after every override in results/judge/out) differ."""
    B = batches_text()
    grp = collections.defaultdict(list)
    for k, r in B.items():
        if k in at.V:
            grp[(r["question"], normalize_answer(r["answer"].split("\n")[0]))].append(k)
    out = {}
    for (q, na), ks in grp.items():
        if len({at.V[k] for k in ks}) > 1:
            gid = hashlib.sha1(f"{q}\x00{na}".encode()).hexdigest()[:12]
            out[gid] = (q, B[ks[0]]["gold"], na, sorted(ks))
    return out, len(grp)


def cbuild():
    G, ngrp = conflict_groups()
    C.mkdir(parents=True, exist_ok=True)
    ids = sorted(G)
    random.Random(20261030).shuffle(ids)
    with open(C / "items.jsonl", "w") as f:
        for g in ids:
            q, gold, na, _ = G[g]
            f.write(json.dumps({"k": g, "question": q, "gold": gold, "answer": na}) + "\n")
    json.dump({g: {"keys": G[g][3], "old": [at.V[k] for k in G[g][3]]} for g in ids}, open(C / "groups.json", "w"),
              indent=1)
    print(f"{ngrp} (question, normalized answer) groups, {len(G)} with different verdicts "
          f"({sum(len(v[3]) for v in G.values())} answers) -> {C / 'items.jsonl'}")


def cmajority():
    groups = json.load(open(C / "groups.json"))
    P = {}
    for p in (1, 2, 3):
        P[p] = {}
        for l in open(C / f"p{p}.jsonl"):
            r = json.loads(l)
            P[p][r["k"]] = int(r["v"])
    miss = {p: len(set(groups) - set(P[p])) for p in P}
    if any(miss.values()):
        sys.exit(f"missing verdicts per panel: {miss}")
    out = ROOT / "results/judge/out/zzzz_consistency.jsonl"
    agree3 = changed = 0
    with open(out, "w") as f:
        for g in sorted(groups):
            vs = [P[p][g] for p in (1, 2, 3)]
            v = int(sum(vs) >= 2)
            agree3 += len(set(vs)) == 1
            for k, old in zip(groups[g]["keys"], groups[g]["old"]):
                changed += old != v
                f.write(json.dumps({"k": k, "v": v, "note": f"consistency group {g} majority {vs}"}) + "\n")
    n = sum(len(x["keys"]) for x in groups.values())
    print(f"{len(groups)} groups ({n} answers); all 3 panels agree on {agree3}; {changed} answers change verdict -> {out}")


if __name__ == "__main__":
    {"build": build, "majority": majority, "cbuild": cbuild, "cmajority": cmajority}[sys.argv[1]]()
