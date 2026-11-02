"""Prompts of the Fig. 14 workloads (CacheBlend §7.1: Musique / 2WikiMQA extended): instruction head, the retrieved
chunks in their random order, the question; every segment separated by SEP_STR (src/cbe/segments.py splits on it).

  workload  extended         top-6 chunks per request (bench/serving/workload.py, the paper's setting)
            extended_top12   top-12 (Fig. 15a's largest chunk count; the paper's 6 is the input limit of Llama-70B,
                             its footnote 8), same queries, same retrieval
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from bench.quality.data import ASSISTANT, QA_PROMPTS, USER, normalize_question  # noqa: E402

SEP_STR = "# #"   # segment separator, the same string in every measured run (bench/quality/quality.py SEP_STR)


def requests(ds, workload="extended"):
    return [json.loads(l) for l in open(ROOT / "data/workload" / ds / f"{workload}.jsonl")]


def build_prompts(tok, ds, workload="extended"):
    chunks = [json.loads(l)["text"] for l in open(ROOT / "data/workload" / ds / "chunks.jsonl")]
    prefix, query = QA_PROMPTS[ds]
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    sep, head = enc(SEP_STR), enc(USER + prefix)
    cache = {}
    out = []
    for r in requests(ds, workload):
        ids = list(head)
        for c in r["chunk_ids"]:
            if c not in cache:
                cache[c] = enc(chunks[c])
            ids += sep + cache[c]
        ids += sep + enc(f"{query}{normalize_question(r['question'])}\nAnswer:" + ASSISTANT)
        out.append(ids)
    return out
