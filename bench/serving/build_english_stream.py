"""Real English token stream for the RAGPulse replay (user 2026-10-31: real-language text instead of random token
ids, after bench/serving/text_ab.py measured ~24 % faster decode on random ids, reports/workload_mix.md).
Source: every chunk text of the MuSiQue and 2WikiMQA extended stores (data/workload/{musique,wikimqa}/chunks.jsonl,
Wikipedia paragraphs, bench/serving/workload.py), each encoded on its own with the Qwen3 tokenizer and concatenated in file
order. bench/serving/ragpulse.py cuts the token sequence of a hash id from this stream at an offset fixed by the hash id, so a
hash id is the same English text in every request; joined segments are grammatical English without meaning.
  python3 bench/serving/build_english_stream.py      # -> data/raw/ragpulse_text/stream.npy (+ meta.json)
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/ragpulse_text"
TOKENIZER = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    srcs = [ROOT / "data/workload/musique/chunks.jsonl", ROOT / "data/workload/wikimqa/chunks.jsonl"]
    ids = []
    for s in srcs:
        for line in open(s):
            ids += tok.encode(json.loads(line)["text"], add_special_tokens=False)
    arr = np.asarray(ids, dtype=np.int32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "stream.npy", arr)
    meta = {"tokens": int(arr.size), "tokenizer": TOKENIZER, "max_id": int(arr.max()),
            "sources": {str(s.relative_to(ROOT)): hashlib.sha256(s.read_bytes()).hexdigest()[:16] for s in srcs},
            "sha256_stream": hashlib.sha256(arr.tobytes()).hexdigest()[:16]}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main()
