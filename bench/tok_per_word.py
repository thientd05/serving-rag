"""Qwen3 tokens per English word on the gold answers in data/quality/, to turn a reading speed (words/min) into a
TPOT deadline (reports/slo_sources.md §2). Words = whitespace split; tokens = tokenizer without special tokens.
All gold answers of each dataset are counted (not only the first). Laptop, CPU only.

  python bench/tok_per_word.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from infra.ckpt import Ledger  # noqa: E402

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DATASETS = ["musique", "wikimqa", "samsum", "multinews"]


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    led = Ledger("slo_tok_per_word", meta={"model": MODEL})
    for key, ds in led.todo(DATASETS, key=lambda d: d):
        n = words = tokens = 0
        for line in open(Path("data/quality") / f"{ds}.jsonl", encoding="utf-8"):
            for ans in json.loads(line)["answers"]:
                n += 1
                words += len(ans.split())
                tokens += len(tok(ans, add_special_tokens=False).input_ids)
        led.add(key, {"ds": ds, "answers": n, "words": words, "tokens": tokens, "tok_per_word": round(tokens / words, 4)})
    for r in sorted(led._done.values(), key=lambda r: DATASETS.index(r["ds"])):
        print(f"{r['ds']:10s} answers {r['answers']:5d} words {r['words']:6d} tokens {r['tokens']:6d} "
              f"tok/word {r['tok_per_word']:.3f}")


if __name__ == "__main__":
    main()
