"""Fail-fast check for engine-side generation (bench/run_p2methods3.sh): with full recompute and T = S = 1 the
engine's greedy answer must equal vLLM's own greedy answer for the same request (kept as vllm_output) on most
requests (bf16 kernels differ, so a rare flip is tolerated). Exit 1 otherwise."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import rows  # noqa: E402

rs = [r for r in rows("quality_smoke") if "-Efull-gen" in r["_key"]]
same = sum(r["output"].strip() == r.get("vllm_output", "").strip() for r in rs)
print(f"[gen-smoke] engine answer == vLLM answer: {same}/{len(rs)}; examples "
      f"{[(r['output'][:30], r.get('vllm_output', '')[:30]) for r in rs[:3]]}")
sys.exit(0 if rs and same >= 0.6 * len(rs) else 1)
