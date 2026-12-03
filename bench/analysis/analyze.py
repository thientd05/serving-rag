"""Shared loaders of results/ (no numbers typed by hand): ledger rows and LLM-judge verdicts.

  python3 bench/analysis/analyze.py judge_todo quality_r15   # (question, answer) pairs not judged yet -> judge batch
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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


def _judge_key(rid, output):
    import hashlib
    from bench.metrics import parse_generation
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


# judged sets: the 5 000-question sets (bench/quality/data_r15.py, 2026-10-30)
JUDGE_DS = ("musique_r15", "wikimqa_r15")


def judge_todo(*exps):
    """Write results/judge/batches/new_<n>.jsonl with the (question, answer) pairs of `exps` not judged yet."""
    import re
    V = judge_verdicts()
    from bench.metrics import parse_generation
    Q = {}
    for ds in JUDGE_DS:
        if not (ROOT / "data/quality" / f"{ds}.jsonl").exists():
            continue
        for l in open(ROOT / "data/quality" / f"{ds}.jsonl"):
            r = json.loads(l)
            Q[r["id"]] = (re.search(r"Question:(.*?)\nAnswer:", r["chunks"][-1], re.S).group(1).strip(), r["answers"])
    todo = {}
    for exp in exps or ("quality_r15",):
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


if __name__ == "__main__":
    {"judge_todo": judge_todo}[sys.argv[1]](*sys.argv[2:])
