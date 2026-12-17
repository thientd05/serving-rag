# tqgqa: GQA-grouped TurboQuant decode attention

A Triton replacement for stage 1 of vLLM 0.31's TurboQuant decode attention, plugged into vLLM without forking it.

![GQA grouping](../../docs/img/gqa_grouping.svg)

## Why

vLLM's CUDA path (`vllm/v1/attention/ops/triton_turboquant_decode.py`) launches on a `(batch, query head, split)`
grid. Qwen3-30B-A3B has 32 query heads sharing 4 KV heads, so every packed KV slot is unpacked, centroid-gathered and
dequantized 8 times. Measured on an L4, the kernel reaches ~22 GB/s (~7 % of peak) and does not get faster with
more splits.

## What

- `decode.py`: `_tq_decode_stage1_gqa` launches on `(batch, KV head, split)`. One program dequantizes a
  `BLOCK_KV × D` tile once and scores it against all 8 query heads with `tl.dot` (group padded to 16 rows; fp16
  operands, fp32 accumulate). Same math as vLLM's kernel (MSE keys + norm correction, 4/3-bit values) and the same
  `mid_o` layout, so vLLM's own stage-2 reduction finishes the job. No host sync, so it is CUDA-graph capturable.
- `plugin.py`: `register()` re-registers vLLM's `TURBOQUANT` attention backend (`register_backend`) with a subclass
  that swaps only the decode stage-1 call. KV store, prefill, metadata and CUDA-graph buffers stay vLLM's.
- `backend.py`: the registered backend subclass. It also carries the prefill fast-path guard from vLLM PR #46461
  (see the main README); `backend_r3g.py` is the earlier version without the guard, kept for A/B runs.
- `csrc/tq_decode_gqa.cu` + `decode_cuda.py`: a CUDA port of the same stage 1 (same arguments, same `mid_o`), for
  A/B against the Triton kernel, which stays the default. Grid `(batch, KV head, split)`, 128 threads, 32-token
  tiles: K/V decoded into shared memory, warp = query head and lane = token for the scores and the online softmax,
  thread = output dim for `P @ V`; fp32 FMA (no tensor cores), K/V tiles fp32 or fp16. Built by nvcc into a plain
  shared library and called with ctypes on torch's stream (vLLM 0.31's torch is CUDA 13, the image's nvcc 12.8, and
  `torch.utils.cpp_extension` refuses the mismatch); CUDA-graph capturable. HEAD_DIM 128, GQA group 4 or 8.
  On an L4 it is correct (max abs error vs vLLM ≤ 4.9 × 10⁻⁴ with fp32 tiles) but 1.6× slower than the Triton kernel
  at 16 requests (0.461 vs 0.280 ms; vLLM's kernel: 1.059 ms), `results/round3/bench_decode_*_cuda.json`.
- `bench_decode.py`: one-layer microbenchmark vs vLLM's kernel on a real TurboQuant cache, sweeping batch and launch
  parameters; writes `results/round3/bench_decode_<dtype>[_<tag>].json`.
- `e2e_check.py`: end-to-end greedy generation with and without the kernel on the full model.

## Results (L4, `turboquant_4bit_nc`, 2 900-token context)

| Requests | vLLM kernel | Grouped | Speed-up | Effective bandwidth |
|---|---|---|---|---|
| 1 | 0.189 ms | 0.126 ms | 1.5× | 8 → 12 GB/s |
| 8 | 0.597 ms | 0.213 ms | 2.8× | 21 → 59 GB/s |
| 16 | 1.149 ms | 0.291 ms | 3.9× | 22 → 85 GB/s |

Max absolute error vs vLLM's kernel ≤ 1.5 × 10⁻³. Full-model decode step at 16 requests: 103.1 → 51.7 ms.

## Use

```bash
export TQGQA=fp16                 # dot precision: fp16 (fastest on L4) | tf32 | ieee
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python -c "import tqgqa.plugin; tqgqa.plugin.register()"   # before the engine is built
python src/tqgqa/bench_decode.py --dtype turboquant_4bit_nc
pytest tests/tqgqa                # kernel vs vLLM reference + prefill guard
```

`bench/serving/serve2a.py` calls `register()` automatically when `TQGQA` is set.
