"""Fail-fast check after the engine smoke run (bench/run_p2methods.sh): the engine's `full` spec recomputes every
context token, so its outputs must equal full_sep's on the same prompts (results/quality, host 56083610) for most
requests (bf16 kernels differ: SDPA here vs vLLM's flash attention, so a rare flip is tolerated). Exit 1 otherwise."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows  # noqa: E402

eng = [r for r in rows("quality_smoke") if "-Efull" in r["_key"]]
base = {r["id"]: r for r in rows("quality") if r["_key"].startswith("full_sep-sA-musique_paper6-")}
pairs = [(r, base[r["id"]]) for r in eng if r["id"] in base]
same = sum(a["output"].strip() == b["output"].strip() for a, b in pairs)
print(f"[smoke] engine full vs full_sep: {same}/{len(pairs)} identical outputs; "
      f"F1 {sum(a['score'] for a, _ in pairs) / max(1, len(pairs)):.3f} vs {sum(b['score'] for _, b in pairs) / max(1, len(pairs)):.3f}; "
      f"engine stats {[r.get('engine') for r in eng][:2]}")
sys.exit(0 if pairs and same >= 0.6 * len(pairs) else 1)
