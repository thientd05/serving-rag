"""Pick APE's (T, S) on the tuning split (first 50 musique_paper6 requests) of the round-3 sweep, as APE picks them
on a small validation set (arXiv 2502.05431 §5: greedy search in [0.1, 1]). Objective (our choice): share of answers
identical to full_sep's after normalization (recovering full prefill, less noisy than gold F1 at n = 50); gold-F1
delta breaks ties. Prints the table, then the chosen engine spec on the last line.
  python3 bench/ape_select.py [base_spec]"""
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows  # noqa: E402
from metrics import normalize_answer  # noqa: E402

base = sys.argv[1] if len(sys.argv) > 1 else "hkvd:r=0.16,cl=1,dev=k"
R = rows("quality")
full = {r["id"]: r for r in R if r["_key"].startswith("full_sep-sA-musique_paper6-")}
tune = {f"musique_paper6-{i}" for i in range(50)}
groups = {}
for r in R:
    m = re.search(r"-cprefix-rg-Ehkvd0\.16cl1k-(gen|T([\d.]+)S([\d.]+))-musique_paper6-", r["_key"])
    if m and r["id"] in tune and r["id"] in full:
        TS = (1.0, 1.0) if m.group(1) == "gen" else (float(m.group(2)), float(m.group(3)))
        groups.setdefault(TS, []).append(r)
res = []
for TS, rs in sorted(groups.items()):
    agree = st.mean(normalize_answer(r["output"]) == normalize_answer(full[r["id"]]["output"]) for r in rs)
    d = st.mean(r["score"] - full[r["id"]]["score"] for r in rs)
    res.append((agree, d, TS, len(rs)))
    print(f"T={TS[0]} S={TS[1]} n={len(rs)} agree_with_full={agree:.3f} dF1={d:+.3f}")
agree, d, (T, S), n = max(res, key=lambda x: (x[0], x[1]))
print(f"{base},T={T},S={S}" if (T, S) != (1.0, 1.0) else f"{base},gen=1")
