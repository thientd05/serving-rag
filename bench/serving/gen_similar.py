"""Generate 3 similar queries per sampled query (Musique / 2WikiMQA extended, §7.1).

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python bench/gen_similar.py      # on the L4
  -> results/similar/*.jsonl (ledger), then data/workload/similar_{ds}.jsonl for bench/workload.py extended

Paper: "For each query, we use GPT4 API to generate 3 more similar queries." The user chose (2026-10-15) to
use our own model, Qwen3-30B-A3B-Instruct-2507 W4A16, instead of GPT-4. The paper gives no prompt; the prompt
below is OUR CHOICE. Greedy decoding; if a reply does not parse into 3 distinct questions, it is retried with
temperature 0.7 (seeds 1..3) and the attempt that parsed is recorded.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import Ledger, env_meta, make_llm  # noqa: E402

PROMPT = ("Write 3 new questions that are similar to the question below: same topic and same kind of "
          "information asked, but each worded differently. Output exactly 3 lines, one question per line, "
          "with no numbering and no other text.\n\nQuestion: {q}")


def parse(text, q):
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", l).strip() for l in text.strip().splitlines()]
    out = []
    for l in lines:
        if l and l.lower() != q.lower() and l not in out:
            out.append(l)
    return out[:3] if len(out) >= 3 else None


def main():
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    from vllm import SamplingParams
    led = Ledger("similar", meta={**env_meta(), "prompt": PROMPT})
    llm = make_llm(max_model_len=4096, max_num_seqs=128)
    for ds in ("musique", "wikimqa"):
        qs = [json.loads(l) for l in open(ROOT / "data/workload" / ds / "queries.jsonl")]
        todo = [q for q in qs if not led.done(f"{ds}-{q['qid']}")]
        for attempt, sp in enumerate([SamplingParams(temperature=0, max_tokens=200)] +
                                     [SamplingParams(temperature=0.7, seed=s, max_tokens=200) for s in (1, 2, 3)]):
            if not todo:
                break
            msgs = [[{"role": "user", "content": PROMPT.format(q=q["question"])}] for q in todo]
            outs = llm.chat(msgs, sp, use_tqdm=False)
            left = []
            for q, o in zip(todo, outs):
                sim = parse(o.outputs[0].text, q["question"])
                if sim:
                    led.add(f"{ds}-{q['qid']}", {"ds": ds, "qid": q["qid"], "question": q["question"],
                                                 "similar": sim, "attempt": attempt, "raw": o.outputs[0].text})
                else:
                    left.append(q)
            print(f"[similar] {ds} attempt {attempt}: {len(todo) - len(left)} parsed, {len(left)} left")
            todo = left
        rows = {r["qid"]: r for r in led.rows() if r.get("ds") == ds}
        missing = [q["qid"] for q in qs if q["qid"] not in rows]
        if missing:
            print(f"[similar] {ds}: {len(missing)} queries without 3 parsable questions: {missing[:5]}")
        with open(ROOT / "data/workload" / f"similar_{ds}.jsonl", "w") as f:
            for q in qs:
                if q["qid"] in rows:
                    f.write(json.dumps({"qid": q["qid"], "similar": rows[q["qid"]]["similar"]}, ensure_ascii=False) + "\n")
    led.close()


if __name__ == "__main__":
    main()
