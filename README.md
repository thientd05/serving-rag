# serving-rag

**LLM inference optimization: Qwen3-30B-A3B (INT4 MoE) on a single NVIDIA L4, on top of vLLM.** The target is the
highest request rate that still meets a latency SLO on a production RAG workload.

> **Status: active.** Round 3 of 4 (kernel work); latest results 2026-11-02. Next steps in the [Roadmap](#roadmap).

Profile-driven optimization: measure where GPU time goes, find the actual bottleneck, then fix the cheapest layer that
removes it (engine flags → built-in ops → CUDA graphs → custom kernel). No new algorithms; only published methods and
vLLM's official extension points, with every decision backed by a measurement, a source line or a paper section.

![Max throughput under SLO](docs/img/throughput_under_slo.png)

## Optimization log

| Step | Change | Throughput under SLO | vs. baseline | Decode step | of which attention |
|---|---|---|---|---|---|
| 0 | BF16 KV cache, vLLM flags tuned (round 0) | 0.354 req/s | — | 55.1 ms | 22.6 ms |
| 1 | TurboQuant 4-bit KV + W4A8 FP8, stock vLLM kernel (rounds 1–2) | 0.229 req/s | −35 % | 103.1 ms | 59.5 ms |
| 2 | + GQA-grouped Triton decode-attention kernel (round 3) | 0.459 req/s | +30 % | 51.7 ms | 12.6 ms |
| 3 | + `max_num_seqs` 16 → 32, re-tuned after the kernel | **0.545 req/s** | **+54 %** | | |

Throughput: highest passing step of a ~9 % arrival-rate grid, same L4 machine. Decode step: wall time per step at a
fixed 16 requests × 2 900 tokens, CUDA graphs on (`results/round3/profile_*.json`). Step 1 shrinks the KV cache 3.1×
but is slower, because vLLM's TurboQuant decode kernel is inefficient on this GPU; step 2 fixes that kernel.

## Highlights

| | Result |
|---|---|
| Throughput under SLO | **0.545 req/s vs 0.354 req/s (+54 %)** over the best-tuned BF16-KV vLLM baseline, same machine, real RAG trace |
| KV cache footprint | **3.1× smaller** (TurboQuant 4-bit KV); KV capacity is no longer a limit (≤ 48 % used at the knee) |
| Custom kernel | GQA-grouped TurboQuant decode attention in Triton: **up to 3.9× faster per layer**, effective bandwidth **22 → 85 GB/s**; full-model decode step **103 → 52 ms** at 16 requests |
| Quality | F1 on 5 000 multi-hop QA questions **unchanged vs baseline** (0.4524 vs 0.4523; drop −0.03 %, one-sided 95 % bounds [−1.15, 1.07]) |
| Correctness bug in vLLM | Root-caused a TurboQuant prefill fast-path bug that silently corrupts ~10 % of answers under chunked prefill; predicted every corrupted answer from a scheduler simulation; fixed via a backend subclass |
| Integration | Zero changes to vLLM source: the kernel plugs in through `register_backend` (attention backend registry) |

## Setup

| Component | Value |
|---|---|
| Model | Qwen3-30B-A3B-Instruct-2507: MoE, 128 experts / top-8, 48 layers, GQA 32 Q / 4 KV heads × 128; weights W4A16 g128 (RedHatAI) |
| Hardware | 1 × NVIDIA L4 24 GB (Ada, sm_89, 300 GB/s DRAM; 231 GB/s measured copy bandwidth), rented on vast.ai |
| Software | vLLM 0.31.0, PyTorch 2.13, Triton 3.7.1 (pinned in `infra/setup_remote.sh`, recorded per run in `results/env/`) |
| Workload | [RAGPulse](https://arxiv.org/abs/2511.12979) trace from a production university RAG system: mean prompt 3 647 tokens, mean answer 359 tokens, 0/6/12 retrieved chunks |
| Throughput metric | Highest Poisson arrival rate that meets the SLO, searched on a 0.125 × 2^(j/8) req/s grid (~9 % steps), ≥ 600 s per trial (MLPerf Server style) |
| SLO | TTFT p99 ≤ 10 s; per-token decode deadline 150 ms (fast reading speed), p99 request has ≥ 90 % of tokens on time ([Etalon](https://arxiv.org/abs/2407.07000) fluidity) |
| Quality set | 5 000 questions: all 2 417 MuSiQue (answerable dev) + 2 583 2WikiMultihopQA, 6 × 512-token chunks each (CacheBlend §7.1 protocol) |
| Quality metrics | F1, LLM judge, and correctness flips vs baseline ([Dutta et al., NeurIPS 2024](https://arxiv.org/abs/2407.09141)); paired bootstrap CIs; run-to-run noise floor measured from three baseline reruns |

All A/B comparisons run on the same machine in the same job.

## What was done

The project runs in four rounds ([PLAN.md](PLAN.md)).

**Round 0: tune the lossless baseline.** Coordinate-descent search over vLLM scheduler/memory flags, each candidate
challenging the incumbent at the rate it just failed. Knee: 0.354 req/s pass / 0.386 fail. No flag moved it a full
grid step. Scheduler logs show the GPU is ~100 % busy at the knee, ~75 % of it in decode, and each decode step grows
by ~3.4 ms per request in the batch: decode is memory-bandwidth bound (weights + KV). → [reports/tune_full.md](reports/tune_full.md)

**Round 1: pick a lossy technique, with statistics.** A ladder of published techniques available in vLLM:
TurboQuant KV quantization (4-bit / K3V4 / 3-bit), Marlin W4A8-FP8, and expert top-k reduction (8 → 7 → 6). Each
configuration is scored on the 5 000-question set against the baseline's own noise floor (0.48 % accuracy drop,
2.5 % answer flips between reruns). TurboQuant 4-bit KV (+ W4A8 FP8) shows no measurable accuracy drop; 3-bit KV and
expert pruning show real losses (2.3 % to 9.1 % accuracy drop). → [reports/greedy.md](reports/greedy.md)

**Round 2: tune the winner.** TurboQuant 4-bit + W4A8 FP8 was **35 % slower** than the baseline (0.229 req/s): each
request adds ~7.8 ms to a decode step vs ~3.2 ms for BF16 KV. No flag fixed it, pointing at a kernel. → [reports/tune_c11.md](reports/tune_c11.md)

**Round 3: fix the bottleneck kernel.** → [reports/round3.md](reports/round3.md)

![Decode attention kernel and decode-step breakdown](docs/img/decode_kernel.png)

![GQA grouping](docs/img/gqa_grouping.svg)

1. *Locate.* A torch.profiler (CUPTI) breakdown of one decode step (16 requests × 2 900 tokens, CUDA graphs on)
   attributes 37 of the extra 48 ms to TurboQuant decode attention; W4A8 FP8 contributes ~1.5 ms.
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
5. *Re-tune.* With decode cheap, `max_num_seqs` 32 (harmful before the kernel) now pays off: **0.545 req/s sustained,
   +54 % over the baseline**, 2.4× round 2. Above it, the larger batch makes decode steps miss the deadline again.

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
conditions. → [reports/round3.md](reports/round3.md) §8c–8e, §13

### Extension: CacheBlend does not transfer to Qwen3

Before the four rounds, [CacheBlend](https://arxiv.org/abs/2405.16444) (non-prefix KV reuse for RAG) was implemented as
a vLLM KV connector ([src/cbe/](src/cbe/)). On Qwen3-30B-A3B it is 1.6× faster on TTFT at r = 0.16 but loses 0.04–0.07
F1, and every fix within the paper's scope recovers only ~0.02. The same harness keeps quality on Mistral-7B, the
paper's model, so the loss is a property of Qwen3 (QK-norm is a suspect, not isolated). → [reports/cacheblend.md](reports/cacheblend.md)

## Repository layout

```
src/
  tqgqa/      GQA-grouped TurboQuant decode attention (Triton) + vLLM backend plugin, microbenchmark, e2e check
  cbe/        CacheBlend engine as a vLLM KV connector (extension)
  ref/        PyTorch reference CacheBlend on a small Qwen3-MoE + attention diagnostics
bench/
  serving/    load generator on the RAGPulse trace, SLO binary search, coordinate-descent tuner
  quality/    5 000-question quality runs, LLM-judge batching, paired bootstrap, flip/noise analysis
  profiling/  decode-step profiler (CUPTI groups), scheduler-log breakdown
  analysis/   figure generation (report.html, README)
tests/        pytest (117 tests: kernel vs vLLM reference, SLO logic, tuner decisions, CacheBlend)
infra/        rent / run / pull / destroy on vast.ai; crash-safe, resumable result ledger (ckpt.py)
scripts/jobs/ one shell script per GPU job
results/      raw measurements with machine metadata (append-only JSONL ledgers)
reports/      analysis per round
figures/      figures of report.html
```

## Reproducing

```bash
# on an L4 host: idempotent setup (venv, pinned vLLM 0.31.0, model download, `pip install -e .`, PCIe/VRAM probe)
bash infra/setup_remote.sh

# one-layer kernel microbenchmark -> results/round3/bench_decode_turboquant_4bit_nc.json
python src/tqgqa/bench_decode.py --dtype turboquant_4bit_nc

# throughput under SLO, TurboQuant 4-bit + W4A8 FP8, with and without the grouped kernel (round-3 job)
export VLLM_ENABLE_V1_MULTIPROCESSING=0
SYS='["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'
python bench/serving/tune.py --exp r3_tqgqa --sys "$SYS" --combo '{}'
python bench/serving/tune.py --exp r3_tqgqa --sys "$SYS" --combo '{"_env": {"TQGQA": "fp16"}}'

# tests (vLLM required for tests/tqgqa)
python -m pytest -q

# figures
python bench/analysis/readme_figures.py && python bench/analysis/make_figures.py
```

Experiments are crash-safe: every script writes through `infra/ckpt.py` with keys derived from the config, so a rerun
does only the missing work. On vast.ai, jobs run via `infra/remote.py run`, which pulls results and destroys the
instance when done. Datasets under `data/` are not committed; build scripts are in `bench/quality/` and `bench/serving/`.

## Roadmap

- [ ] Nsight Compute analysis of the grouped kernel (occupancy, DRAM throughput, stall reasons) on a host with
  profiler access
- [ ] Marlin MoE tiles at decode shapes: MoE is now ~51 % of the decode step
- [ ] Repeated final measurement with error bars, and the LLM-judge score of the final configuration
- [ ] Rerun on the latest vLLM release

## Limitations

- Knees come from one search on a ~9 % grid, not yet a repeated measurement with error bars; the 0.595 req/s step of
  the final configuration passes only marginally, so 0.545 req/s is reported.
- The LLM-judge score of the final configuration (grouped kernel, fp16 dot products) is still pending; its outputs
  differ from vLLM's kernel more than batching noise does (76 % vs 90 % identical answers), although F1 is unchanged.
- Hardware counters (Nsight Compute) are blocked inside vast.ai containers; further kernel work waits for a host with
  profiler access.
- The quality set uses ≤ 32-token answers; the throughput trace has ~359-token answers.

## Documentation

The detailed lab notebook is written in Vietnamese: [report.html](report.html) (paper-style report with all figures),
[reports/](reports/) (per-round analysis), [docs/](docs/) (decisions, verified facts with `file:line` sources,
environment notes).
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
