"""Prompt segmentation for chunk-wise KV reuse (CacheBlend §3, non-prefix reuse).

A RAG prompt is   head SEP chunk_1 SEP chunk_2 ... SEP query   (bench/quality/quality.py builds it so). Every segment between
separators is cached on its own, keyed by the hash of its tokens only (not of what precedes it), so a chunk is found
wherever it appears. The last segment (the query) is never looked up nor stored: CacheBlend always computes it
(CB xformers.py:212-213); caching it would serve a stale query KV on MultiNews, whose query text repeats.
Separator tokens belong to no segment ("gaps").

The separator is matched as a token sequence over the whole prompt (no token is dropped as a BOS: Qwen3 has none).
"""
import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    key: bytes      # blake2b-128 of the int32 token ids

    @property
    def n(self):
        return self.end - self.start


def find_seps(tokens, sep):
    """Start positions of non-overlapping occurrences of the token sequence `sep` in `tokens`."""
    t = np.asarray(tokens, dtype=np.int64)
    m = len(sep)
    if m == 0 or len(t) < m:
        return []
    w = np.lib.stride_tricks.sliding_window_view(t, m)
    hits = np.nonzero((w == np.asarray(sep, dtype=np.int64)).all(axis=1))[0].tolist()
    out, last = [], -m
    for h in hits:
        if h >= last + m:
            out.append(h)
            last = h
    return out


def key_of(tokens):
    return hashlib.blake2b(np.asarray(tokens, dtype=np.int32).tobytes(), digest_size=16).digest()


def split(tokens, sep):
    """(context segments, context end). The context ends at the last separator. A prompt without separator is one
    segment and all context: that is how bench/quality/quality.py stores a chunk (it sends the chunk alone, at positions
    0..n-1); such a prompt is only stored, never loaded (vLLM must compute at least one token itself)."""
    s = find_seps(tokens, sep)
    if not s:
        return ([Segment(0, len(tokens), key_of(tokens))] if len(tokens) else []), len(tokens)
    bounds, a = [], 0
    for x in s:
        bounds.append((a, x))
        a = x + len(sep)
    segs = [Segment(a, b, key_of(tokens[a:b])) for a, b in bounds if b > a]
    return segs, s[-1]
