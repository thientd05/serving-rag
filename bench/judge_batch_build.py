"""Blind judge batches for the answers of one or more tags on the 5 000-question set that have no verdict yet
(reports/greedy.md; prompt results/judge/PROMPT.md "First pass"). Same keys as bench/analyze.py _judge_key: identical
answers to one question share a key and are judged once. Shuffled with random.Random(20261101), ~SIZE items/batch.

  python3 bench/judge_batch_build.py PREFIX SIZE TAG [TAG ...]   -> results/judge/batches/PREFIX_NN.jsonl
  python3 bench/judge_batch_build.py --check PREFIX              -> compare items with existing batches PREFIX_* (k ->
                                                                    question/gold/answer), no write
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import _judge_key, judge_verdicts  # noqa: E402
from metrics import parse_generation  # noqa: E402
from r15_table import DS, load  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/judge/batches"


def questions():
    """id -> (question, gold aliases) from the prompts of data/quality/<ds>.jsonl (text after the last 'Question:')."""
    q = {}
    for ds in DS:
        for l in open(ROOT / f"data/quality/{ds}.jsonl"):
            r = json.loads(l)
            m = re.search(r"Question:\s*(.*?)\nAnswer:", r["chunks"][-1], re.S)
            q[r["id"]] = (m.group(1).strip(), r["answers"])
    return q


def items(tags, skip_judged=True):
    by, Q, V = load(), questions(), judge_verdicts() if skip_judged else {}
    out = {}
    for t in tags:
        for i, r in by[t].items():
            k = _judge_key(i, r["output"])
            if k not in V and k not in out:
                out[k] = {"k": k, "question": Q[i][0], "gold": Q[i][1], "answer": parse_generation(r["output"]).strip()}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        old = {}
        for f in sorted(OUT.glob(f"{sys.argv[2]}_*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                old[r["k"]] = r
        new = items(list(load()), skip_judged=False)
        diff = [k for k in old if k not in new or new[k] != old[k]]
        print(f"{len(old)} old items, {len(diff)} differ" + (f"; first: {old[diff[0]]} vs {new.get(diff[0])}" if diff else ""))
        sys.exit(1 if diff else 0)
    prefix, size, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    it = list(items(tags).values())
    random.Random(20261101).shuffle(it)
    nb = max(1, round(len(it) / size))
    for b in range(nb):
        part = it[b::nb]
        with open(OUT / f"{prefix}_{b:02d}.jsonl", "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
        print(f"{prefix}_{b:02d}: {len(part)}")
    print(f"{len(it)} unjudged answers in {nb} batches")
