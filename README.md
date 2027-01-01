# serving-rag

**LLM inference optimization: Qwen3-30B-A3B (INT4 MoE) on a single NVIDIA L4, on top of vLLM.** The target is the
highest request rate that still meets a latency SLO, replaying a production RAG trace.

> **Status: active.** Round 3 of 4 (kernel work); latest results 2026-12-31 (final configuration re-measured on one machine and
> LLM-judged). Next steps in the [Roadmap](#roadmap).

> **Report:** a full write-up in Vietnamese is in progress: [bao_cao_TaDinhThien_20235839.pdf](bao_cao_TaDinhThien_20235839.pdf) (source: [bao_cao_TaDinhThien_20235839.docx](bao_cao_TaDinhThien_20235839.docx)).
> An English version will follow soon.

Profile-driven optimization: measure where GPU time goes, find the actual bottleneck, then fix the cheapest layer that
removes it (engine flags → built-in ops → CUDA graphs → custom kernel). No new algorithms; only published methods and
vLLM's official extension points, with every decision backed by a measurement, a source line or a paper section.

![Max throughput under SLO](docs/img/throughput_under_slo_t4.png)

## Optimization log

| Step | Change | Throughput under SLO | vs. baseline | Decode step | of which attention |
|---|---|---|---|---|---|
| 0 | BF16 KV cache, vLLM flags tuned (round 0) | 0.354 req/s | — | 55.1 ms | 22.6 ms |
| 1 | TurboQuant 4-bit KV, stock vLLM kernel (rounds 1–2) | 0.229 req/s | −35 % | 101.6 ms | 62.0 ms |
| 2 | + GQA-grouped Triton decode-attention kernel (round 3) | 0.459 req/s | +30 % | 52.6 ms | 14.6 ms |
| 3 | + `max_num_seqs` 16 → 32, re-tuned after the kernel | **0.545 req/s** | **+54 %** | | |

Throughput: highest passing step of a ~9 % arrival-rate grid, all on the same L4 machine (`results/r4_fin/`; steps 0
and 3 passed 3/3 runs interleaved in one job). Decode step: wall time per step at a fixed 16 requests × 2 900 tokens,
CUDA graphs on (`results/round3/profile_full.json`, `profile_c11_tqonly.json`, `profile_gqa_w4a16_moe.json`). Step 1
shrinks the KV cache 3.1× but is slower, because vLLM's TurboQuant decode kernel is inefficient on this GPU; step 2
fixes that kernel.

## Highlights

| | Result |
|---|---|
| Throughput under SLO | **0.545 req/s vs 0.354 req/s (+54 %)** over the best-tuned BF16-KV vLLM baseline, same machine, both passing 3/3 runs interleaved in one job, real RAG trace |
| KV cache footprint | **3.1× smaller** (TurboQuant 4-bit KV); KV capacity is no longer a limit (≤ 46 % used at the round-2 knee) |
| Custom kernel | GQA-grouped TurboQuant decode attention in Triton: **up to 3.9× faster per layer**, effective bandwidth **22 → 85 GB/s**; full-model decode step **102 → 53 ms** at 16 requests |
| Quality | LLM-judge accuracy of the final configuration on 5 000 multi-hop QA questions: **45.44 % vs 45.66 %, no measurable drop** (0.48 %, one-sided 95 % bounds [−0.48, 1.41]); answer flips 1.4× the baseline's run-to-run noise |
| Correctness bug in vLLM | Root-caused a TurboQuant prefill fast-path bug that silently corrupted ~10 % of answers in batched chunked-prefill runs; predicted every corrupted answer from a scheduler simulation; fixed via a backend subclass carrying the guard of vLLM PR #46461 |
| Integration | Zero changes to vLLM source: the kernel plugs in through `register_backend` (attention backend registry) |

## Setup

| Component | Value |
|---|---|
| Model | Qwen3-30B-A3B-Instruct-2507: MoE, 128 experts / top-8, 48 layers, GQA 32 Q / 4 KV heads × 128; weights W4A16 g128 (RedHatAI) |
| Hardware | 1 × NVIDIA L4 24 GB (Ada, sm_89, 300 GB/s DRAM; 231 GB/s measured copy bandwidth), rented on vast.ai |
| Software | vLLM 0.31.0, PyTorch 2.13, Triton 3.7.1 (pinned in `infra/setup_remote.sh`, recorded per run in `results/env/`) |
| Workload | [RAGPulse](https://arxiv.org/abs/2511.12979) trace from a production university RAG system: mean prompt 3 647 tokens, mean answer 359 tokens, 0/6/12 retrieved chunks. The trace publishes lengths and content hashes only, so each hash is replaced by real English text of the same length; arrivals are Poisson |
| Throughput metric | Highest Poisson arrival rate that meets the SLO, searched on a 0.125 × 2^(j/8) req/s grid (~9 % steps), ≥ 600 s per trial (MLPerf Server style) |
| SLO | TTFT p99 ≤ 10 s; per-token decode deadline 150 ms (fast reading speed), p99 request has ≥ 90 % of tokens on time ([Etalon](https://arxiv.org/abs/2407.07000) fluidity) |
| Quality set | 5 000 questions: all 2 417 MuSiQue (answerable dev) + 2 583 2WikiMultihopQA, 6 × 512-token chunks each; prompts, chunking and F1 follow the evaluation protocol of CacheBlend [1] §7.1 |
| Quality metrics | F1, LLM judge, and correctness flips vs baseline ([Dutta et al., NeurIPS 2024](https://arxiv.org/abs/2407.09141)); paired bootstrap CIs; run-to-run noise floor measured from three baseline reruns |

All A/B comparisons run on the same machine in the same job.

## What was done

The project runs in four rounds.

**Round 0: tune the lossless baseline.** Coordinate-descent search over vLLM scheduler/memory flags, each candidate
challenging the incumbent at the rate it just failed. Knee: 0.354 req/s pass / 0.386 fail. No flag moved it a full
grid step. Scheduler logs show the GPU is ~100 % busy at the knee, ~75 % of it in decode, and each decode step grows
by ~3.4 ms per request in the batch. A bytes-moved estimate puts about half of that growth on KV reads, so decode
looks memory-bandwidth bound (weights + KV).

**Round 1: pick a lossy technique, with statistics.** A ladder of published techniques available in vLLM:
TurboQuant KV quantization (4-bit / K3V4 / 3-bit), Marlin W4A8-FP8, and expert top-k reduction (8 → 7 → 6). Each
configuration is scored on the 5 000-question set against the baseline's own noise floor (0.48 % accuracy drop,
2.5 % answer flips between reruns). TurboQuant 4-bit KV shows no measurable accuracy drop, alone or with W4A8 FP8; K3V4
and 3-bit KV and expert pruning show real losses (2.3 % to 9.1 % accuracy drop). Picked: TurboQuant 4-bit KV alone
(smallest upper bound, 0.21 %, and fewest flips, 1.5× noise); W4A8 FP8 on top changes no accuracy (+0.04 %, CI
[−1.15, 1.23]) but raises flips to 2.1× noise.

**Round 2: the winner under load.** TurboQuant 4-bit KV on the round-0 flags was **35 % slower** than the baseline
(0.229 req/s pass / 0.25 fail): it fails on decode deadlines, not on KV capacity (≤ 46 % used), and each request adds
~8.2 ms to a decode step vs ~3.2 ms for BF16 KV (scheduler logs, same job). That points at the decode kernel.

**Round 3: fix the bottleneck kernel.** Details: [src/tqgqa/](src/tqgqa/)

![Decode attention kernel and decode-step breakdown](docs/img/decode_kernel_t4.png)

![GQA grouping](docs/img/gqa_grouping.svg)

1. *Locate.* A torch.profiler (CUPTI) breakdown of one decode step (16 requests × 2 900 tokens, CUDA graphs on)
   attributes 39 of the extra 46 ms (55.1 → 101.6 ms) to TurboQuant attention (22.6 → 62.0 ms); MoE barely moves.
2. *Diagnose.* A one-layer microbenchmark shows vLLM's kernel reaches only ~22 GB/s (~7 % of L4 peak), so it is not
   bandwidth bound. Its grid is (batch, query head, split): with GQA 32/4, every packed KV slot is unpacked,
   centroid-gathered and dequantized **8 times**, once per query head sharing it.
3. *Cheapest rung first.* Split-count flag (4–64): no gain. A built-in grouped kernel exists only for ROCm. CUDA graphs
   already on.
4. *Kernel.* [src/tqgqa/decode.py](src/tqgqa/decode.py) launches on (batch, **KV head**, split): one program
   dequantizes a KV tile once and scores it against all 8 query heads with `tl.dot` (fp16 operands, fp32 accumulate),
   writing vLLM's partial-output layout so vLLM's own stage-2 reduction is reused. Max abs error vs vLLM ≤ 1.5e-3;
   CUDA-graph capturable. [src/tqgqa/plugin.py](src/tqgqa/plugin.py) registers it through vLLM's attention backend
   registry as a subclass that overrides only the decode path.
5. *Re-tune.* With decode cheap (~2.3 ms per extra request, 91 ms at 32 requests), `max_num_seqs` 32 pays off:
   0.459 → **0.545 req/s (3/3 runs), +54 % over the baseline**, 2.4× round 2. Above it, the larger batch makes decode
   steps miss the deadline again (0.595 req/s fails).

The idea of grouping GQA heads in TurboQuant decode is not new: vLLM's ROCm path does it, and three open upstream PRs
(#40792, #48235, #53060) propose it for CUDA with different scopes. This repo is an independent implementation for
the `turboquant_4bit_nc` preset (GQA = 8) measured on Ada.

### A silent correctness bug in vLLM's TurboQuant backend

While measuring quality with batched requests, ~10 % of TurboQuant answers were broken (the model answered as if it had
no documents): F1 −11.5 % [8.5, 14.6] on 1 000 questions, while BF16 KV in the same mode was fine. Root cause: the
backend takes its "every request is a first chunk" prefill fast path by comparing the *batch-max* query length to the
*batch-max* context length instead of checking per request. When the second chunk of a prompt shares a step with a
longer new prompt, that chunk attends only to itself and loses its cached prefix. A replay of the scheduler's decisions
predicted the broken set exactly (every broken answer inside the predicted set, none outside). The fix from open vLLM
PR #46461 is applied through the same registered backend subclass; after it, zero broken answers under the triggering
conditions. The measurements are reported upstream on
[vLLM PR #67789](https://github.com/vllm-project/vllm/pull/67789#issuecomment-7371512384).

## Repository layout

```
src/
  tqgqa/      GQA-grouped TurboQuant decode attention (Triton) + vLLM backend plugin, microbenchmark, e2e check
bench/
  serving/    load generator on the RAGPulse trace, SLO binary search, coordinate-descent tuner
  quality/    5 000-question quality runs, LLM-judge batching, paired bootstrap, flip/noise analysis
  profiling/  decode-step profiler (CUPTI groups), scheduler-log breakdown
  analysis/   figure generation
tests/        pytest (63 tests: Triton + CUDA kernels vs vLLM reference, prefill guard, SLO logic, tuner decisions, bootstrap, MoE routing count)
infra/        rent / run / pull / destroy on vast.ai; crash-safe, resumable result ledger (ckpt.py)
scripts/jobs/ one shell script per GPU job
results/      raw measurements with machine metadata (append-only JSONL ledgers)
docs/img/     README figures
bao_cao_TaDinhThien_20235839.pdf   project report in Vietnamese, in progress (bao_cao_TaDinhThien_20235839.docx: Word version); English version coming
```

## Reproducing

```bash
# on an L4 host: idempotent setup (venv, pinned vLLM 0.31.0, model download, `pip install -e .`, PCIe/VRAM probe)
bash infra/setup_remote.sh

# one-layer kernel microbenchmark -> results/round3/bench_decode_turboquant_4bit_nc.json
python src/tqgqa/bench_decode.py --dtype turboquant_4bit_nc

# the final measurement job: quality of the final config on the 5 000-question set, knees of TurboQuant 4-bit with the
# stock and the grouped kernel, then baseline vs final configuration interleaved 3x (results/r4_fin/)
bash scripts/jobs/run_final.sh

# one throughput probe by hand: final configuration at 0.545 req/s (grid step 17)
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python bench/serving/serve2a.py --system full --ds ragpulse --slo 10,0.15,0.9 --per 300 --max-probes 1 --apc on \
  --engine '{"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1536, "max_num_batched_tokens": 2048, "max_num_seqs": 32}' \
  --kv-dtype turboquant_4bit_nc --env '{"TQGQA": "fp16"}' --exp demo --grid 17 --challenge 16,17

# tests (vLLM required for tests/tqgqa)
python -m pytest -q

# figures
python bench/analysis/readme_figures.py
```

Experiments are crash-safe: every script writes through `infra/ckpt.py` with keys derived from the config, so a rerun
does only the missing work. On vast.ai, jobs run via `infra/remote.py run`, which pulls results and destroys the
instance when done. Datasets under `data/` are not committed; build scripts are in `bench/quality/` and `bench/serving/`.

## Roadmap

- [ ] Nsight Compute analysis of the grouped kernel (occupancy, DRAM throughput, stall reasons) on a host with
  profiler access
- [ ] Marlin MoE tiles at decode shapes: MoE is now ~51 % of the decode step
- [x] LLM-judge score of the final configuration on the 5 000-question set (2026-12-31)
- [ ] Repeated final measurement with error bars (so far: 3/3 passes at the reported step, interleaved with the baseline)
- [ ] Rerun on the latest vLLM release

## Limitations

- Knees are pass / fail steps on a ~9 % grid, not yet a measurement with error bars. The baseline and the final
  configuration each passed their reported step 3/3 times in one job; the final configuration passes close to the SLO
  edge (2–3 decode-deadline misses per 328 requests, the limit is 3); intermediate steps were probed once.
- The grouped kernel's fp16 dot products change some answers: paired against the stock vLLM kernel (both TurboQuant
  4-bit), LLM-judge accuracy is 1.26 % lower, one-sided 95 % bounds [0.31, 2.21], although the final configuration
  shows no measurable drop against the BF16 baseline. A tf32 variant (smaller error, slower) is not yet measured.
- Hardware counters (Nsight Compute) are blocked inside vast.ai containers; further kernel work waits for a host with
  profiler access.
- The quality set uses ≤ 32-token answers; the throughput trace has ~359-token answers.

## Repository guide

Each part has its own README: [src/tqgqa/](src/tqgqa/) (the kernel),
[bench/](bench/) (measurement harness), [infra/](infra/) (rented-GPU runs), [results/](results/) (raw data).
Development started in October 2026; the git history starts from a snapshot on 2026-11-02.

## References

1. J. Yao et al. *CacheBlend: Fast LLM Serving for RAG with Cached Knowledge Fusion.* EuroSys 2025. arXiv:2405.16444
2. Z. Wang et al. *RAGPulse: A Real-World RAG Workload Capturing Authentic Temporal Reuse Patterns.* arXiv:2511.12979
3. MLCommons. *MLPerf Inference rules* (Server scenario, Llama2-70B latency targets).
4. A. Dutta et al. *Accuracy is Not All You Need.* NeurIPS 2024. arXiv:2407.09141
5. A. Agrawal et al. *Etalon: Holistic Performance Evaluation Framework for LLM Inference Systems.* arXiv:2407.07000
6. vLLM 0.31.0: TurboQuant KV cache (`v1/attention/backends/turboquant_attn.py`), Marlin W4A8 (PR #24722).

## License

[Apache-2.0](LICENSE)
