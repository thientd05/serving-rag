"""Per tag and dataset (paper6 sets): judge net loss vs full_sep-sA as % of questions with a bootstrap 95% CI
(5000 resamples, seed 0), and the share of answers identical to full_sep's after normalization. Partial-hit rows
are excluded as in analyze.methods(). Noise floor reference: tag "full" (no separator) vs full_sep-sA.
  python3 bench/sig_table.py <tag> [<tag>...]                      (2026-10-17)
APE tuning/held-out split (first 50 musique requests tune bench/ape_select.py):
  python3 bench/sig_table.py --ape"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows, judge_verdicts, _judge_key, boot_ci  # noqa: E402
from metrics import normalize_answer, parse_generation  # noqa: E402

V = judge_verdicts()
by = {}
for r in rows("quality"):
    if r["ds"].endswith("_paper6"):
        if r.get("lmc_hit_tokens") is not None and r["prompt_tokens"] - r["lmc_hit_tokens"] > 200:
            continue
        by.setdefault(r["_key"].rsplit("-" + r["ds"], 1)[0], {}).setdefault(r["ds"], {})[r["id"]] = r
ok = lambda r: V.get(_judge_key(r["id"], r["output"]))  # noqa: E731
same = lambda a, b: normalize_answer(parse_generation(a["output"])) == normalize_answer(parse_generation(b["output"]))  # noqa: E731


def line(t, ds, ids):
    base, cur = by["full_sep-sA"][ds], by[t][ds]
    d = [(ok(base[i]) == 1) - (ok(cur[i]) == 1) for i in ids]
    random.seed(0)
    bs = sorted(sum(random.choices(d, k=len(d))) / len(d) for _ in range(5000))
    f = [cur[i]["score"] - base[i]["score"] for i in ids]
    lo, hi = boot_ci(f)
    print(f"{ds[:7]} {t:48s} n={len(ids):3d} net_loss={100*sum(d)/len(d):+5.1f}% [{100*bs[125]:+5.1f},{100*bs[4875]:+5.1f}]"
          f" same_as_full={100*sum(same(cur[i], base[i]) for i in ids)/len(ids):3.0f}%  dF1={sum(f)/len(f):+.3f} [{lo:+.3f},{hi:+.3f}]")


if sys.argv[1:] == ["--ape"]:
    P = "blend-r0.16-cl1-sA-cprefix-rg-Ehkvd0.16cl1k"
    tune = {f"musique_paper6-{i}" for i in range(50)}
    for name, sel in (("tune (first 50)", lambda i: i in tune), ("held-out", lambda i: i not in tune)):
        ids = sorted(i for i in by[P + "-T0.9S0.9"]["musique_paper6"] if sel(i) and i in by[P]["musique_paper6"])
        print("==", name)
        for t in (P, P + "-T0.9S0.9"):
            line(t, "musique_paper6", ids)
else:
    for ds in ("musique_paper6", "wikimqa_paper6"):
        for t in sys.argv[1:]:
            if ds in by.get(t, {}):
                line(t, ds, [i for i in by[t][ds] if i in by["full_sep-sA"][ds]])
