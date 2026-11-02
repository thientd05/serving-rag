"""Musique / 2WikiMQA extended workloads of CacheBlend §7.1 (throughput, Fig. 14) and the paper-style
top-6 quality requests of §7.2 (Fig. 12).

  .venv/bin/python -m bench.serving.workload base               # sample queries, chunk DB, top-6 for the originals
  .venv/bin/python -m bench.serving.workload extended --similar data/workload/similar_{ds}.jsonl
                                                        # + 3 similar queries per query -> 6000 requests

Paper (§7.1): "randomly pick 1500 queries in the Musique and 2WikiMQA datasets each and build a context chunk
database by splitting each query's context into 512-token chunks with Langchain. For each query, we use GPT4
API to generate 3 more similar queries. In the 6000 queries (1500 original + 4500 simulated), we retrieve the
top-6 chunks based on L2 distance, in a random order." §7.2: embeddings by SentenceTransformers.

OUR CHOICES (paper does not say), recorded in data/workload/meta.json:
  split      MuSiQue answerable v1.0 dev (dgslibisey/MuSiQue @ c8f4f8c), 2WikiMultihopQA validation
             (framolfese/2WikiMultihopQA @ fe713bf): all 150 / 200 CB inputs/ questions come from these splits
  sampling   random.Random(0).sample, then the request order is the sampled order (shuffled once with seed 1)
  context    each paragraph formatted "{title}\\n\\n{text}\\n\\n" as CB example/utils.py:45, concatenated in
             dataset order, split with langchain split_text_on_tokens, Qwen3 tokenizer, 512 tokens, overlap 0
  embedding  sentence-transformers/all-mpnet-base-v2 = LangChain HuggingFaceEmbeddings default
             (langchain_huggingface/embeddings/huggingface.py:30-32, master @ 7264ceb), on query text / chunk text;
             fp32 on the laptop GPU; the model truncates inputs at 384 word pieces, so only the start of a
             512-token chunk is embedded
  retrieval  exact L2 over the whole chunk DB of the dataset (no ANN index)
  order      the 6 retrieved chunks are shuffled with a per-request seed (paper: "in a random order")
"""
import argparse
import ast
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "third_party/qa_raw"
OUT = ROOT / "data/workload"
TOK_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
EMB_MODEL = "sentence-transformers/all-mpnet-base-v2"
N_QUERIES, TOP_K, CHUNK = 1500, 6, 512


def load_musique():
    for l in open(RAW / "musique_ans_v1.0_dev.jsonl"):
        ex = json.loads(l)
        paras = [(p["title"], p["paragraph_text"]) for p in ex["paragraphs"]]
        yield ex["id"], ex["question"], [ex["answer"], *ex["answer_aliases"]], paras


def load_2wiki():
    import pyarrow.parquet as pq
    for ex in pq.read_table(RAW / "2wiki_validation.parquet").to_pylist():
        ctx = ast.literal_eval(ex["context"]) if isinstance(ex["context"], str) else ex["context"]
        paras = [(t, "".join(s)) for t, s in zip(ctx["title"], ctx["sentences"])]
        yield ex["id"], ex["question"], [ex["answer"]], paras


LOADERS = {"musique": load_musique, "wikimqa": load_2wiki}


def splitter():
    from langchain_text_splitters.base import Tokenizer, split_text_on_tokens
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_MODEL)
    spec = Tokenizer(chunk_overlap=0, tokens_per_chunk=CHUNK, decode=tok.decode,
                     encode=lambda t: tok.encode(t, add_special_tokens=False))
    return lambda text: split_text_on_tokens(text=text, tokenizer=spec)


_EMB = None


def embed(texts):
    global _EMB
    import torch
    from sentence_transformers import SentenceTransformer
    if _EMB is None:  # load once: reloading per call exhausted the 4 GB laptop GPU
        _EMB = SentenceTransformer(EMB_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    m = _EMB
    # max_seq_length of this model is 384 word pieces: longer chunks are truncated (as through LangChain)
    return m.encode(texts, batch_size=16, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def top_k_l2(q, db, k):
    # ||q - c||^2 = ||q||^2 - 2 q.c + ||c||^2 ; ||q||^2 is constant per row
    d = (db ** 2).sum(1)[None, :] - 2 * q @ db.T
    idx = np.argpartition(d, k, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(np.take_along_axis(d, idx, 1), 1), 1)


def base(ds):
    rows = list(LOADERS[ds]())
    picked = sorted(random.Random(0).sample(range(len(rows)), N_QUERIES))
    split = splitter()
    queries, chunks = [], []
    for i in picked:
        qid, q, answers, paras = rows[i]
        text = "".join(f"{t}\n\n{p}\n\n" for t, p in paras)
        first = len(chunks)
        chunks += split(text)
        queries.append({"qid": qid, "question": q, "answers": answers, "own_chunks": list(range(first, len(chunks)))})
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    with open(OUT / ds / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps({"text": c}, ensure_ascii=False) + "\n")
    with open(OUT / ds / "queries.jsonl", "w") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    np.save(OUT / ds / "chunk_emb.npy", embed(chunks))
    print(ds, "queries", len(queries), "chunks", len(chunks))


def retrieve(ds, items, name, k=TOP_K):
    """items: list of {"question", ...}; writes requests with top-k chunk ids in random order."""
    db = np.load(OUT / ds / "chunk_emb.npy")
    qe = embed([it["question"] for it in items])
    top = top_k_l2(qe, db, k)
    with open(OUT / ds / f"{name}.jsonl", "w") as f:
        for n, (it, t) in enumerate(zip(items, top)):
            ids = t.tolist()
            random.Random(n).shuffle(ids)
            f.write(json.dumps({**it, "chunk_ids": ids}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "extended", "top_k"])
    ap.add_argument("--k", type=int, default=12, help="top_k: chunks per request (Fig. 15a: 3 / 6 / 9 / 12)")
    ap.add_argument("--ds", nargs="+", default=["musique", "wikimqa"])
    ap.add_argument("--similar", help="jsonl per dataset with {qid, similar: [3 questions]}, '{ds}' is replaced")
    a = ap.parse_args()
    for ds in a.ds:
        if a.cmd == "top_k":  # the extended requests (same questions, same order) with top-k chunks; writes
            # extended_top{k}.jsonl. Paper: top-6 is the input limit of Llama-70B (footnote 8), Fig. 15a varies 3-12
            items = [{x: v for x, v in json.loads(l).items() if x != "chunk_ids"}
                     for l in open(OUT / ds / "extended.jsonl")]
            retrieve(ds, items, f"extended_top{a.k}", a.k)
            continue
        if a.cmd == "base":
            base(ds)
            qs = [json.loads(l) for l in open(OUT / ds / "queries.jsonl")]
            retrieve(ds, [{"qid": q["qid"], "question": q["question"], "answers": q["answers"], "orig": True}
                          for q in qs], "top6_original")
        else:
            qs = [json.loads(l) for l in open(OUT / ds / "queries.jsonl")]
            sim = {r["qid"]: r["similar"] for r in map(json.loads, open(a.similar.format(ds=ds)))}
            items = []
            for q in qs:
                assert len(sim[q["qid"]]) == 3, q["qid"]
                items.append({"qid": q["qid"], "question": q["question"], "answers": q["answers"], "orig": True})
                items += [{"qid": q["qid"], "question": s, "answers": q["answers"], "orig": False}
                          for s in sim[q["qid"]]]
            random.Random(1).shuffle(items)
            retrieve(ds, items, "extended")
    meta = {"n_queries": N_QUERIES, "top_k": TOP_K, "chunk_tokens": CHUNK, "embedding": EMB_MODEL,
            "tokenizer": TOK_MODEL, "sampling_seed": 0, "order_seed": 1,
            "sources": {"musique": "dgslibisey/MuSiQue@c8f4f8c musique_ans_v1.0_dev.jsonl sha256 15fa6379",
                        "wikimqa": "framolfese/2WikiMultihopQA@fe713bf validation parquet sha256 408e2dbb"}}
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
