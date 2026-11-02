"""RAGPulse workload for throughput (user 2026-10-31, docs/decisions.md): a real RAG trace whose text was replaced by
hash ids (Wang et al., "RAGPulse", Findings of EMNLP 2026 / arXiv 2511.12979; github.com/flashserve/RAGPulse @
7da286b, MIT; files in data/raw/ragpulse/).

Prompt of trace row i, as the authors' replay (example/single_online_instance/preprocess_data.py @ 7da286b):
  - components in the trace's key order sys_prompt, passages_ids, history, web_search, user_input (the same order on
    all 34 987 rows), each hash id -> a fixed random token sequence of its token_length; ids are unique across the five
    files, so one id is the same tokens in every request (prefix sharing and passage reuse are kept);
  - TEXT "english" (default since 2026-10-31, user): the hash id's tokens are a slice of a real English token stream
    (Wikipedia paragraphs of the MuSiQue / 2WikiMQA stores, bench/serving/build_english_stream.py) at an offset fixed by the
    hash id; joined, the prompt is real English without meaning. Reason: on random token ids decode ran ~24 % faster
    than on real text (bench/serving/text_ab.py, reports/workload_mix.md).
    TEXT "random" (the authors' way, used until then): token ids uniform in [0, VOCAB) like their
    random.randint(0, vocab_size - 1) over vocab.json (Qwen2/3 BPE: 151 643 regular tokens), numpy generator seeded by
    the hash id (theirs: unseeded `random`);
    OUR CHOICE in both: token ids fed directly (theirs: decoded to text and re-tokenized, which changes the lengths);
  - input_length exceeds the sum of the components by 4-12 tokens on most rows (template tokens, not in the trace):
    OUR CHOICE, that many fixed random tokens (seed = their count) are appended, so the prompt has input_length tokens.
Output: output_length tokens, forced with ignore_eos (the trace's real answer lengths).
Order (user 2026-10-31): every probe serves a PREFIX of one fixed random order of the trace rows (serve2a --grid), so
each prefix must look like the whole trace. The trace order does not (its first rows are the first weeks, shorter
prompts), nor does a plain shuffle at the probe sizes near the knee (seed 0: mean output 319 vs 359 tokens at
n = 300). OUR CHOICE: stratified random order with proportional allocation (Cochran, Sampling Techniques, 3rd ed.
1977, ch. 5): 10 x 10 strata on the input-length and output-length deciles, rows shuffled within a stratum, and the
order interleaves strata by their quantile position (row m of a stratum of size s at key (m + u_s) / s, u_s uniform),
so every prefix holds each stratum in proportion (results/ragpulse_sample_2026-10-31.txt). Arrival times come from serve2a (Poisson at
the probed rate), not from the trace timestamps.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data/raw/ragpulse"
FILES = ["1_sys_prompt.jsonl", "2_passages.jsonl", "3_history.jsonl", "4_user_input.jsonl", "5_web_search.jsonl"]
KEYS = ["sys_prompt", "passages_ids", "history", "web_search", "user_input"]
VOCAB = 151643   # Qwen3 tokenizer vocab.json size (regular BPE tokens); ids >= this are special tokens
PAD_SEED = 1 << 40   # seed space of the template padding, disjoint from hash ids (< 2^17)


@lru_cache(maxsize=1)
def lengths(d=DIR):
    out = {}
    for f in FILES:
        for line in open(Path(d) / f):
            k, n = list(json.loads(line).values())
            assert k not in out, f"hash id {k} in two files"
            out[k] = n
    return out


def rows(d=DIR, n=None):
    """Trace rows in file (= timestamp) order."""
    out = []
    with open(Path(d) / "0_trace.jsonl") as f:
        for line in f:
            out.append(json.loads(line))
            if n is not None and len(out) >= n:
                break
    return out


SHUFFLE_SEED = 0


def shuffled(d=DIR, seed=SHUFFLE_SEED):
    """All trace rows in one fixed random order."""
    rs = rows(d)
    return [rs[i] for i in np.random.default_rng(seed).permutation(len(rs))]


def ordered(d=DIR, seed=SHUFFLE_SEED, k=10):
    """All trace rows in the stratified random order of the module doc."""
    rs = rows(d)
    rng = np.random.default_rng(seed)
    o = np.array([r["output_length"] for r in rs])
    i = np.array([r["input_length"] for r in rs])
    cut = np.linspace(0, 1, k + 1)[1:-1]
    cell = np.searchsorted(np.quantile(o, cut), o, side="right") * k + \
        np.searchsorted(np.quantile(i, cut), i, side="right")
    keys = []
    for c in range(k * k):
        members = rng.permutation(np.where(cell == c)[0])
        u = rng.random()
        keys += [((m + u) / len(members), c, int(x)) for m, x in enumerate(members)]
    keys.sort()
    return [rs[x] for _, _, x in keys]


TEXT = "english"
STREAM = ROOT / "data/raw/ragpulse_text/stream.npy"


@lru_cache(maxsize=1)
def stream():
    return np.load(STREAM)


def _tokens(seed, n, text=None):
    if (text or TEXT) == "random":
        return np.random.default_rng(seed).integers(0, VOCAB, n, dtype=np.int32)
    s = stream()
    off = (int(seed) * 2654435761) % (len(s) - n + 1)   # Knuth's multiplicative hash: a fixed offset per seed
    return s[off:off + n]


def prompt_ids(row, d=DIR, cache=None):
    """Token ids of one trace row (see module doc)."""
    L = lengths(d)
    cache = {} if cache is None else cache
    parts = []
    for k in KEYS:
        for h in row["hash_ids"][k]:
            if h not in cache:
                cache[h] = _tokens(h, L[h])
            parts.append(cache[h])
    pad = row["input_length"] - sum(len(x) for x in parts)
    assert pad >= 0, (row["input_length"], pad)
    if pad:
        parts.append(_tokens(PAD_SEED + pad, pad))
    return np.concatenate(parts).tolist()


class Prompts:
    """Lazy list of the first n prompts: built when indexed (a list of all ~15K prompts would take GBs of Python
    ints); the per-hash token arrays (int32) are cached."""

    def __init__(self, n, d=DIR, seed=SHUFFLE_SEED):
        self.rows, self.d, self.cache = ordered(d, seed)[:n], d, {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return prompt_ids(self.rows[i], self.d, self.cache)

    def out_len(self, i):
        return max(1, self.rows[i]["output_length"])
