"""Round 3, rung 4 (docs/decisions.md 2026-11-02; reports/round3.md §3): plug tqgqa's GQA-grouped stage 1 into vLLM's
TurboQuant attention backend through the official backend registry, register_backend(AttentionBackendEnum.TURBOQUANT,
...) (vllm/v1/attention/backends/registry.py:273-307 in v0.31.0). Nothing else of vLLM changes: KV store, prefill,
metadata builder, CUDA-graph buffers and stage 2 (_fwd_kernel_stage2) stay vLLM's; only the CUDA Triton decode path of
TurboQuantAttentionImpl._decode_attention (turboquant_attn.py:1101-1223) swaps _tq_decode_stage1 for
tqgqa.decode._tq_decode_stage1_gqa. Grid (B, Hk, NUM_KV_SPLITS) with the fixed split count of the backend, no host sync
=> capturable by CUDA graphs like the original.

  TQGQA=fp16 | tf32 | ieee   dot precision of stage 1 (src/tqgqa/bench_decode.py: fp16 fastest on the L4)
  import tqgqa.plugin; tqgqa.plugin.register()   before the engine is built (engine core in-process:
                                                 VLLM_ENABLE_V1_MULTIPROCESSING=0, as bench/serving/serve2a.py's step harness)
bench/serving/serve2a.py calls register() when TQGQA is set (env of the tune config, so the result tag carries -eTQGQA<prec>).
"""

import os

import torch

from tqgqa.decode import tq_decode_stage1_gqa

CALLS = [0]   # Python-side calls of the override (eager steps + CUDA-graph captures); e2e_check asserts > 0
# launch parameters: default = best of r3's microbench on the L4 at B >= 4 (results/round3/bench_decode_turboquant_4bit_nc
# .json); overridable for the round-3 sweep (src/tqgqa/bench_decode.py --sweep). TQGQA_SPLITS <= the backend's
# tq_max_kv_splits_for_cuda_graph (32): the CUDA-graph workspace buffers are sized by it.
BLOCK_KV = int(os.environ.get("TQGQA_KV", 16))
NUM_WARPS = int(os.environ.get("TQGQA_WARPS", 4))
NUM_STAGES = int(os.environ.get("TQGQA_STAGES", 1))
SPLITS = int(os.environ.get("TQGQA_SPLITS", 0))   # 0: the backend's count


def tq_decode_attention_gqa(query, kv_cache, block_table, seq_lens, Pi, centroids, scale, mse_bits, key_packed_size,
                            value_quant_bits, norm_correction=False, PiT=None, mid_o_buf=None, output_buf=None,
                            lse_buf=None, buf_holder=None, max_num_kv_splits=32, dot_precision="fp16"):
    """triton_turboquant_decode_attention (triton_turboquant_decode.py:486-623, v0.31.0, MSE-key path) with stage 1
    replaced; same arguments, buffers and output."""
    from vllm.v1.attention.ops.triton_decode_attention import _fwd_kernel_stage2
    from vllm.v1.attention.ops.triton_turboquant_decode import _get_layout
    B, Hq, D = query.shape
    device = query.device
    cfg = _get_layout(D, mse_bits, value_quant_bits, key_packed_size)
    if PiT is None:
        PiT = Pi.T.contiguous()
    q_rot = (query.float() @ PiT).contiguous()
    S = min(SPLITS, max_num_kv_splits) if SPLITS else max_num_kv_splits
    if mid_o_buf is not None and mid_o_buf.shape[0] >= B and mid_o_buf.shape[2] >= S:
        mid_o = mid_o_buf[:B, :Hq, :S, :]
    else:
        mid_o = torch.empty(B, Hq, S, D + 1, dtype=torch.float32, device=device)
        if buf_holder is not None:
            buf_holder._tq_mid_o_buf = mid_o
    tq_decode_stage1_gqa(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, scale=scale, mse_bits=mse_bits,
                         key_packed_size=key_packed_size, value_quant_bits=value_quant_bits,
                         mse_bytes=cfg["mse_bytes"], val_data_bytes=cfg["val_data_bytes"],
                         norm_correction=norm_correction, block_kv=BLOCK_KV, num_warps=NUM_WARPS,
                         dot_precision=dot_precision, num_stages=NUM_STAGES)
    out_dtype = query.dtype
    if output_buf is not None and output_buf.shape[0] >= B and output_buf.dtype == out_dtype:
        output = output_buf[:B, :Hq, :D]
    else:
        output = torch.empty(B, Hq, D, dtype=out_dtype, device=device)
        if buf_holder is not None:
            buf_holder._tq_output_buf = output
    if lse_buf is not None and lse_buf.shape[0] >= B:
        lse = lse_buf[:B, :Hq]
    else:
        lse = torch.empty(B, Hq, dtype=torch.float32, device=device)
        if buf_holder is not None:
            buf_holder._tq_lse_buf = lse
    _fwd_kernel_stage2[(B, Hq)](mid_o, output, lse, seq_lens, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                                output.stride(0), output.stride(1), lse.stride(0), NUM_KV_SPLITS=S,
                                BLOCK_DV=cfg["BLOCK_D"], Lv=D, OUTPUT_FP16=1 if out_dtype == torch.float16 else 0,
                                num_warps=4, num_stages=2)
    return output


def register():
    """Override the TURBOQUANT backend with the GQA-grouped decode (idempotent, safe to call in every process). The
    classes live in src/tqgqa/backend.py at module level: vLLM resolves backends by module + __qualname__
    (vllm/v1/attention/backend.py:97, v0.31.0), so they cannot be built inside a function."""
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    # TQGQA_MODULE=tqgqa.backend_r3g: the pre-guard code of r3f/r3g, verbatim (scripts/jobs/run_round3o.sh)
    module = os.environ.get("TQGQA_MODULE", "tqgqa.backend")
    assert module in ("tqgqa.backend", "tqgqa.backend_r3g"), module
    register_backend(AttentionBackendEnum.TURBOQUANT, f"{module}.TQGQAAttentionBackend")
