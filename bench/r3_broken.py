"""Round 3 broken-answer check (reports/round3.md §8b-§8d): F1 drop vs a reference tag + broken-answer count.

  .venv/bin/python bench/r3_broken.py REF_EXP:REF_TAG EXP:TAG [EXP:TAG ...]

For each EXP:TAG, over the questions both it and the reference answered:
  F1        mean F1 (field "score", metric f1)
  drop      (F1_ref - F1_cfg) / F1_ref, with a two-sided 95 % paired bootstrap interval (2 000 resamples, seed 0,
            percentiles 2.5 / 97.5) -- the estimator used for every 1 000-question row of §8c-§8d
  broken    answers whose output starts with "assistant" (the §8d symptom: the model answers another question)
  same      answers identical to the reference, character for character
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r15_table import load  # noqa: E402

N_BOOT, SEED = 2000, 0


def stats(ref, cfg):
    ids = sorted(set(ref) & set(cfg))
    a = np.array([ref[i]["score"] for i in ids])
    b = np.array([cfg[i]["score"] for i in ids])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), (N_BOOT, len(ids)))
    d = (a[idx].mean(1) - b[idx].mean(1)) / a[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    broken = sum(cfg[i]["output"].lstrip().startswith("assistant") for i in ids)
    same = np.mean([ref[i]["output"] == cfg[i]["output"] for i in ids])
    return len(ids), a.mean(), b.mean(), (a.mean() - b.mean()) / a.mean(), lo, hi, broken, same


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cache = {}

    def get(spec):
        exp, tag = spec.split(":", 1)
        if exp not in cache:
            cache[exp] = load(exp)
        if tag not in cache[exp]:
            sys.exit(f"{tag} not in {exp}: {sorted(cache[exp])}")
        return cache[exp][tag]

    ref = get(sys.argv[1])
    print(f"reference {sys.argv[1]}")
    for spec in sys.argv[2:]:
        n, fr, fc, dr, lo, hi, br, same = stats(ref, get(spec))
        print(f"{spec}: n {n}  F1 {fr:.4f} -> {fc:.4f}  drop {100 * dr:.2f} % [{100 * lo:.2f}, {100 * hi:.2f}]  "
              f"broken {br}  same {100 * same:.1f} %")


if __name__ == "__main__":
    main()
