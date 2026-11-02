"""Quality drop of a config vs full batch 1 on the 5 000-question set (reports/greedy.md), LLM-judge verdicts as in
bench/r15_table.py (same paired bootstrap: 5 000 resamples, seeds 0-4, median; one-sided 95 % bounds) + lost/gained
+ F1 alongside (memory eval-correctness-flips).

  .venv/bin/python bench/greedy_drop.py <tag> [<tag> ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import judge_verdicts  # noqa: E402
from r15_table import REF, correct_matrix, drop_bounds, load  # noqa: E402

by, V = load(), judge_verdicts()
for tag in sys.argv[1:]:
    ids, c = correct_matrix(by, [REF, tag], V)
    d, lo, up = drop_bounds(c[0], c[1])
    lost, gained = int(((c[0] == 1) & (c[1] == 0)).sum()), int(((c[0] == 0) & (c[1] == 1)).sum())
    f = np.array([[by[t][i]["score"] for i in ids] for t in (REF, tag)])
    print(f"{tag}\n  n={len(ids)}  judge acc full {c[0].mean():.4f}  cfg {c[1].mean():.4f}  drop {100 * d:+.2f} % "
          f"[lower95 {100 * lo:+.2f}, upper95 {100 * up:+.2f}]  lost/gained {lost}/{gained}\n"
          f"  F1 full {f[0].mean():.4f}  cfg {f[1].mean():.4f}  drop {100 * (f[0].mean() - f[1].mean()) / f[0].mean():+.2f} %")
    for ds in ("musique_r15", "wikimqa_r15"):
        m = np.array([by[REF][i]["ds"] == ds for i in ids])
        print(f"  {ds}: n={m.sum()} judge acc full {c[0][m].mean():.4f} cfg {c[1][m].mean():.4f}")
