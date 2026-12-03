# bench: measurement harness

Everything that produces a number. Each script writes through `infra/ckpt.py`, so an interrupted run resumes where
it stopped.

## serving/: throughput under SLO

- `serve2a.py`: replays a workload against vLLM at Poisson arrival rates and checks the SLO per request: TTFT p99 and
  a per-token decode deadline with Etalon-style fluidity (p99 request has ≥ 90 % of tokens on time). `--grid` searches
  the rate grid `0.125 × 2^(j/8)` req/s; `--challenge LO,HI` probes a candidate at the rate the incumbent failed.
- `tune.py`: coordinate-descent tuning of vLLM flags; each candidate challenges the incumbent and must win a full
  grid step (~9 %) to be adopted. `tune_table.py` prints the challenge results.
- `ragpulse*.py`, `build_english_stream.py`: the RAGPulse production trace (lengths and content hashes only), with
  each hash replaced by real English text of the same token length.
- `tok_per_word.py`, `text_ab.py`: tokens per word (for the reading-speed deadline),
  synthetic vs real text A/B.
- `workload.py`, `prompts.py`, `gen_similar.py`: the MuSiQue / 2WikiMQA workload of CacheBlend §7.1 (top-6 chunks,
  3 similar queries per question); `serve2a.py` uses it for the model sanity check before timing.

## quality/: accuracy on 5 000 multi-hop questions

- `data_r15.py`: builds the set (all MuSiQue answerable dev + 2WikiMultihopQA, 6 × 512-token chunks each); prompts
  and F1 (`data.py`, `../metrics.py`) follow the evaluation protocol of CacheBlend §7.1.
- `quality.py`: runs a configuration (`--kv-dtype`, `--marlin-input`, `--topk`, `--system`) and records answers and F1.
- `judge_batch_build.py`: LLM-judge batches (only unjudged answers).
- `r15_table.py`, `greedy_drop.py`, `noise_calib.py`: accuracy drop vs baseline with paired-bootstrap bounds, answer
  flips, and the run-to-run noise floor from three baseline reruns.
- `r3_broken.py`, `r3_sched_sim.py`: the chunked-prefill bug hunt; the second replays the scheduler to predict which
  answers hit the faulty fast path.

## profiling/

- `profile_decode.py`: torch.profiler (CUPTI) breakdown of one decode step into kernel groups (attention, MoE, GEMM…),
  with or without CUDA graphs.
- `sched_breakdown.py`: decode-step time vs batch size and prefill/decode time share from vLLM scheduler logs.

## analysis/

- `readme_figures.py`: the figures in the main README, recomputed from `results/`.
- `analyze.py`: shared loading of ledger rows and LLM-judge verdicts.

`common.py` builds engines and logs GPU clocks/power; `guard.py` holds stop-and-fix invariants (exit code 3);
`metrics.py` holds the QA metrics.
