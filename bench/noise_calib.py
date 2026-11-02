"""Quality drop and answer flips of configs vs full b1 on the 5 000-question set, calibrated by full-vs-full noise
(user 2026-11-01; reports/greedy.md). Noise = the three full runs pre-registered in reports/quality_accept.md §3i
(bench/r15_table.py FULLS: b1, b4-shuf1, b8-shuf2). Same estimator as bench/r15_table.py:
  m_full  = mean one-sided 95 % upper bound of the drop over the 3 full pairs;  worst = upper95 - m_full
  flips   = questions whose judge verdict differs from full b1 (lost + gained), as "flips" in Dutta et al.,
            "Accuracy is Not All You Need", NeurIPS 2024 (arXiv 2407.09141); flip noise = mean over the 3 full pairs
Only the given tags + FULLS are intersected (bench/r15_table.py main() would also take partial runs such as g1).

  .venv/bin/python bench/noise_calib.py <tag> [<tag> ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import judge_verdicts  # noqa: E402
from r15_table import FULLS, correct_matrix, drop_bounds, load  # noqa: E402


def flips(a, b):
    return int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())


by, V = load(), judge_verdicts()
tags = sys.argv[1:]
missing = [t for t in (*FULLS, *tags) if t not in by]
if missing:
    sys.exit(f"missing runs: {missing}")
ids, c = correct_matrix(by, [*FULLS, *tags], V)
n = len(ids)
print(f"# {n} questions answered by all runs; judge accuracy " + ", ".join(f"{t} {c[i].mean():.4f}" for i, t in enumerate(FULLS)))
pairs = [(0, 1), (0, 2), (1, 2)]
ups, fl = [], []
for a, b in pairs:
    d, lo, up = drop_bounds(c[a], c[b])
    l, g = flips(c[a], c[b])
    ups.append(up)
    fl.append(l + g)
    print(f"  noise {FULLS[a]} vs {FULLS[b]}: drop {100 * d:+.2f} % [lower95 {100 * lo:+.2f}, upper95 {100 * up:+.2f}]"
          f"  lost/gained {l}/{g}  flips {l + g} ({100 * (l + g) / n:.2f} %)")
mf, fn = float(np.mean(ups)), float(np.mean(fl))
print(f"# m_full = {100 * mf:.2f} %   flip noise = {fn:.1f} ({100 * fn / n:.2f} %)")
for j, t in enumerate(tags):
    x = c[len(FULLS) + j]
    d, lo, up = drop_bounds(c[0], x)
    l, g = flips(c[0], x)
    print(f"{t}\n  drop {100 * d:+.2f} % [lower95 {100 * lo:+.2f}, upper95 {100 * up:+.2f}]  worst = upper95 - m_full "
          f"{100 * (up - mf):+.2f} %\n  lost/gained {l}/{g}  flips {l + g} ({100 * (l + g) / n:.2f} %)  minus noise "
          f"{l + g - fn:+.1f} ({100 * (l + g - fn) / n:+.2f} %)  x noise {(l + g) / fn:.1f}" if fn else "")
