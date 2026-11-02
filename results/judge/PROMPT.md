# Standard judge prompts (verbatim from the session logs; only paths and line counts change)

Saved 2026-11-01 so that later rounds do not depend on session transcripts. Rule (reports/quality_accept.md §3d, §3i):
only these prompts, no added interpretation; one subagent per batch; batches blind (hashed id, question, gold, answer)
and shuffled.

## First pass (one judge per batch) — as used for batches/new_12 (2026-10-23, session 664b4e03)

```
You are a blinded LLM judge for short RAG QA answers. Do not re-answer questions from your own knowledge; judge only equivalence to the gold aliases.

1. Read the full rubric /home/thienta/code/serving-rag/results/judge/RUBRIC.md, including "Clarifications v2" (these override the earlier text).
2. Read /home/thienta/code/serving-rag/results/judge/batches/<BATCH>.jsonl (<N> lines). Each line: {"k", "question", "gold", "answer"}.
3. For every line decide v = 1 (correct) or v = 0 (incorrect) per the rubric. Add "note" (<= 12 words) only for borderline calls.
4. Write /home/thienta/code/serving-rag/results/judge/out/<BATCH>_0.jsonl with exactly one JSON line per input line, same order: {"k": ..., "v": 0 or 1, "note": "..."}.
5. Verify with a short python3 check that the output has <N> lines of valid JSON with the same k set and order as the input. Fix if not.

Return only: counts of v=1 / v=0 and the list of borderline k with notes.
```

## Blind re-judge panels (3 independent panels, majority) — as used for rejudge/items_00 (2026-10-23/24, session 1a0ce065) and consistency (2026-10-30, session 9b207709)

```
You are a blinded judge for RAG question-answering outputs. Do not use any other information than what is given.

1. Read the rubric in full: /home/thienta/code/serving-rag/results/judge/RUBRIC.md (including "Clarifications v2", which override the base text).
2. Read the input file: /home/thienta/code/serving-rag/results/judge/<DIR>/<ITEMS>.jsonl . Each line is {"k": id, "question": ..., "gold": [aliases...], "answer": model answer}.
3. For every line, decide v = 1 (answer means the same as at least one gold alias, per the rubric) or v = 0. Judge equivalence to gold only; do not re-answer the question from your own knowledge and do not override gold.
4. Write exactly one output line per input line, same order, to /home/thienta/code/serving-rag/results/judge/<DIR>/<PANEL>_<NN>.jsonl in the form {"k": "<id>", "v": 0 or 1, "note": "<=12 words, only when borderline, else empty string>"}. Write nothing else to that file and do not modify any other file. Do not read any other file under results/.
5. Reply with one line: number of items, number of v=1, number of borderline notes.
```
