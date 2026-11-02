"""Predict which answers of a quality run hit the TurboQuant prefill fast-path bug (reports/round3.md §8e).

  .venv/bin/python bench/quality/r3_sched_sim.py LEDGER.jsonl [--budget 8192] [--batch 4]

Suspect (vllm/v1/attention/backends/turboquant_attn.py:740, v0.31.0): `_prefill_attention` runs flash-attn over the
current step's K/V only ("first-chunk prefill") when `max_query_len == max_seq_len` -- a test on the maxima over the
prefill requests, not on every request. In a step that holds a continuation chunk of request C (seq_len = |C| > q_len)
next to a fresh prompt D scheduled whole or as a first chunk (q_len = seq_len >= |C|), the maxima are equal, so C's
chunk attends only to itself and never to its cached prefix. The mixed decode/prefill branch (:644-645) builds the same
maxima (max_query_len of the whole batch, max_seq_len over the prefills).

This replays the scheduler of bench/quality/quality.py runs offline: groups of --batch consecutive questions (ledger order,
one dataset at a time, all submitted together, no prefix caching for full_sep), FCFS token budget per step, running
requests first (decodes 1 token, partial prefills the rest of their prompt), then waiting requests, chunked when the
budget runs out (vllm/v1/core/sched/scheduler.py, v0.31.0). Requests are assumed not to finish while others of their
group still prefill (a prefill lasts 2-3 steps, answers are longer). Prints the confusion table of predicted vs
observed broken answers (output starts with "assistant").
"""
import argparse
import json


def simulate(lens, budget):
    """Indices of requests that get a continuation chunk in a step whose prefill maxima are equal."""
    done = [0] * len(lens)          # prompt tokens computed
    running, waiting, hit = [], list(range(len(lens))), set()
    while waiting or any(done[i] < lens[i] for i in running):
        left, step = budget, []    # step: (req, q_len, seq_len) of prefill requests
        for i in running:
            if done[i] >= lens[i]:
                left -= 1           # decode
                continue
            q = min(lens[i] - done[i], left)
            if q > 0:
                step.append((i, q, done[i] + q))
                left -= q
        while waiting and left > 0:
            i = waiting.pop(0)
            q = min(lens[i], left)
            step.append((i, q, q))
            left -= q
            running.append(i)
        if step and max(q for _, q, _ in step) == max(s for _, _, s in step):
            hit |= {i for i, q, s in step if q < s}
        for i, q, _ in step:
            done[i] += q
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger")
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, open(a.ledger)) if "_key" in r]
    tab = {(p, o): 0 for p in (0, 1) for o in (0, 1)}
    for ds in dict.fromkeys(r["ds"] for r in rows):
        rs = [r for r in rows if r["ds"] == ds]
        for b in range(0, len(rs), a.batch):
            g = rs[b:b + a.batch]
            hit = simulate([r["prompt_tokens"] for r in g], a.budget)
            for j, r in enumerate(g):
                tab[(int(j in hit), int(r["output"].lstrip().startswith("assistant")))] += 1
    print(f"{a.ledger}: {len(rows)} answers, budget {a.budget}, batch {a.batch}")
    print(f"  predicted broken & broken {tab[1, 1]}   predicted broken & clean {tab[1, 0]}")
    print(f"  predicted clean  & broken {tab[0, 1]}   predicted clean  & clean {tab[0, 0]}")


if __name__ == "__main__":
    main()
