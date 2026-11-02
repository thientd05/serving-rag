"""Round-1.5 quality sets (682f7f0:reports/quality_accept.md §3i, 2026-10-30): ~5 000 questions in the format of the *_paper6
sets (bench/quality/data.py qa_paper6), from the same splits.

  .venv/bin/python -m bench.quality.data_r15     # -> data/quality/{musique_r15,wikimqa_r15}.jsonl + data/quality/r15_meta.json

Questions: every MuSiQue answerable v1.0 dev question (2 417, all that exist) and 5 000 - 2 417 = 2 583 2WikiMultihopQA
validation questions sampled with random.Random(20261030) (bench/serving/workload.py loaders, same files and hashes).

Context, OUR CHOICES (the CB inputs cannot be rebuilt: their ctxs are lower-cased ~400-word windows over several
consecutive dev paragraphs, chosen by an undocumented retriever; checked 2026-10-30 on CB inputs/musique_s.json):
  - the question's own paragraphs, "{title}\\n\\n{text}\\n\\n" in dataset order (CB utils.py:45, bench/serving/workload.py),
    split into 512-token chunks (langchain split_text_on_tokens, Qwen3 tokenizer, overlap 0), as qa_paper6;
  - own chunks > 6: the 6 nearest to the question by L2 (all-mpnet-base-v2), as qa_paper6;
  - own chunks < 6: all own chunks + the nearest FULL-LENGTH (512-token) chunks of OTHER questions of the same set,
    up to 6, so the prompt stays near the ~3.1K tokens of the *_paper6 sets (6 x 512); filling with any chunk gave
    2Wiki prompts of 1.6K tokens on average (tail chunks are short; first build, 2026-10-30). A retrieval over the whole chunk DB (bench/serving/workload.py)
    was rejected: 19.5 % of MuSiQue queries get none of their own chunks in the top-6 (data/workload, 2026-10-30),
    so the answer is often absent and a quality test would mostly measure retrieval misses;
  - chunks shuffled with random.Random(case index), as qa_paper6. Prompts and answers as bench/quality/data.py.
"""
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from bench.quality.data import ASSISTANT, QA_PROMPTS, USER, normalize_question
from bench.serving.workload import LOADERS, embed, splitter, top_k_l2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/quality"
N_TOTAL, K, SEED = 5000, 6, 20261030


def cases():
    mus = list(LOADERS["musique"]())
    wiki = list(LOADERS["wikimqa"]())
    pick = sorted(random.Random(SEED).sample(range(len(wiki)), N_TOTAL - len(mus)))
    return {"musique": mus, "wikimqa": [wiki[i] for i in pick]}, {"musique": len(mus), "wikimqa": len(wiki)}


def build(name, rows, split, tok):
    own = [split("".join(f"{t}\n\n{p}\n\n" for t, p in paras)) for _, _, _, paras in rows]
    flat, owner = [], []
    for i, cs in enumerate(own):
        flat += cs
        owner += [i] * len(cs)
    owner = np.array(owner)
    full_len = np.flatnonzero([len(tok.encode(c, add_special_tokens=False)) >= 512 for c in flat])
    cache = OUT / f".{name}_r15_emb.npz"   # embeddings take ~10 min on the laptop GPU; key = the exact texts
    key = hashlib.sha1(json.dumps([flat, [q for _, q, _, _ in rows]]).encode()).hexdigest()
    if cache.exists() and str(np.load(cache)["key"]) == key:
        emb, qemb = np.load(cache)["emb"], np.load(cache)["qemb"]
    else:
        emb, qemb = embed(flat), embed([q for _, q, _, _ in rows])
        np.savez(cache, emb=emb, qemb=qemb, key=key)
    prefix, query = QA_PROMPTS[name]
    start, stats = 0, {"own_ge6": 0, "filled": 0, "fill_chunks": 0}
    for i, ((qid, q, answers, _), cs) in enumerate(zip(rows, own)):
        idx = np.arange(start, start + len(cs))
        start += len(cs)
        if len(cs) > K:
            ids = idx[top_k_l2(qemb[i:i + 1], emb[idx], K)[0]].tolist()
            stats["own_ge6"] += 1
        elif len(cs) == K:
            ids = idx.tolist()
            stats["own_ge6"] += 1
        else:  # nearest chunks of other questions, closest first
            near = full_len[top_k_l2(qemb[i:i + 1], emb[full_len], K + len(cs))[0]]
            fill = [int(j) for j in near if owner[j] != i][:K - len(cs)]
            ids = idx.tolist() + fill
            stats["filled"] += 1
            stats["fill_chunks"] += len(fill)
        random.Random(i).shuffle(ids)
        yield {"id": f"{name}_r15-{i}", "qid": qid, "chunks": [USER + prefix, *[flat[j] for j in ids],
               f"{query}{normalize_question(q)}\nAnswer:" + ASSISTANT],
               "answers": answers, "max_tokens": 32, "metric": "f1",
               "own_chunks": len(cs), "n_own_used": sum(1 for j in ids if owner[j] == i)}
    print(name, stats, flush=True)


def main():
    from transformers import AutoTokenizer
    from bench.serving.workload import TOK_MODEL
    split, tok = splitter(), AutoTokenizer.from_pretrained(TOK_MODEL)
    sets, sizes = cases()
    meta = {"n_total": N_TOTAL, "k": K, "seed": SEED, "split_sizes": sizes,
            "sources": json.load(open(ROOT / "data/workload/meta.json"))["sources"]}
    for name, rows in sets.items():
        path = OUT / f"{name}_r15.jsonl"
        n = 0
        with open(path, "w") as f:
            for row in build(name, rows, split, tok):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
        meta[name] = n
        print(f"{path}: {n} rows", flush=True)
    json.dump(meta, open(OUT / "r15_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
