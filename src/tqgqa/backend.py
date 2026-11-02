"""TurboQuant backend whose CUDA Triton decode uses tqgqa's GQA-grouped stage 1 (registered by src/tqgqa/plugin.py
register(); see its docstring). Module-level classes: vLLM resolves backends by module + __qualname__.

Also carries the prefill fast-path guard of vLLM PR #46461 (open, not merged as of 2026-11-02), whatever TQGQA is:
TurboQuantAttentionImpl._prefill_attention runs flash-attn over the current step's K/V only when max_query_len ==
max_seq_len (turboquant_attn.py:740, v0.31.0, same on main), a test on the maxima; a continuation chunk sharing the
step with a fresh prompt at least as long then drops its cached prefix (reports/round3.md §8e).
  TQGQA=vllm        keep vLLM's decode kernel, only the guard (to test the guard alone)
  TQGQA_GUARD=0     no guard = vLLM's behaviour (same-job A/B of the guard's throughput cost)
"""
import atexit
import dataclasses
import os

import torch
from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend, TurboQuantAttentionImpl
from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

from tqgqa import plugin

PREC = os.environ.get("TQGQA", "fp16")
assert PREC in ("fp16", "tf32", "ieee", "vllm"), PREC
GUARD_ON = os.environ.get("TQGQA_GUARD", "1") != "0"
GUARD = [0]   # prefill steps (x layers) the guard sent (or, with TQGQA_GUARD=0, would have sent) to the per-request path
# bench/quality/quality.py and bench/serving/serve2a.py end with os._exit (no atexit): also log when the count reaches a power of two


def _report():
    print(f"[tqgqa] prefill fast-path guard {'on' if GUARD_ON else 'OFF'}: continuation under the fast-path test "
          f"{GUARD[0]} times (steps x layers)", flush=True)


atexit.register(_report)


def has_continuation(m):
    """Any prefill request with q_len != seq_len (cached prefix), from the CPU copies: no GPU sync (PR #46461)."""
    if m.query_start_loc_cpu is None or m.seq_lens_cpu is None:
        qsl, sl = m.query_start_loc.cpu(), m.seq_lens.cpu()
    else:
        qsl, sl = m.query_start_loc_cpu, m.seq_lens_cpu
    n = min(qsl.shape[0] - 1, sl.shape[0])   # padded entries: q_len 0, seq_len 0
    return bool(((qsl[1:n + 1] - qsl[:n]) != sl[:n]).any())


class TQGQAAttentionImpl(TurboQuantAttentionImpl):
    def _prefill_attention(self, query, key, value, kv_cache, attn_metadata, Pi, centroids, PiT=None, layer=None):
        m = attn_metadata
        if m.max_query_len == m.max_seq_len and has_continuation(m):
            GUARD[0] += 1
            if GUARD[0] & (GUARD[0] - 1) == 0:
                _report()
            if GUARD_ON:
                m = dataclasses.replace(m, max_query_len=0)   # fails :740, so the per-request loop (:793-904) runs
        return super()._prefill_attention(query, key, value, kv_cache, m, Pi, centroids, PiT, layer)

    def _decode_attention(self, query, kv_cache, attn_metadata, Pi, centroids, PiT=None, layer=None):
        tq = self.tq_config
        # same eligibility as the vLLM Triton path we replace; FP8 keys and the ROCm FlyDSL path stay vLLM's
        if PREC == "vllm" or self._use_flydsl or tq.key_fp8 or tq.effective_value_quant_bits not in (3, 4):
            return super()._decode_attention(query, kv_cache, attn_metadata, Pi, centroids, PiT, layer)
        plugin.CALLS[0] += 1
        B, S, Hq, D = query.shape[0], self.max_num_kv_splits, self.num_heads, self.head_size
        mid_o_buf = output_buf = lse_buf = None
        if is_workspace_manager_initialized():   # as turboquant_attn.py:1119-1127
            mid_o_buf, output_buf, lse_buf = current_workspace_manager().get_simultaneous(
                ((B, Hq, S, D + 1), torch.float32), ((B, Hq, D), query.dtype), ((B, Hq), torch.float32))
        return plugin.tq_decode_attention_gqa(
            query, kv_cache, attn_metadata.block_table, attn_metadata.seq_lens, Pi, centroids, self.scale,
            tq.key_mse_bits, tq.key_packed_size, tq.effective_value_quant_bits,
            norm_correction=tq.norm_correction, PiT=PiT, mid_o_buf=mid_o_buf, output_buf=output_buf,
            lse_buf=lse_buf, buf_holder=layer, max_num_kv_splits=S, dot_precision=PREC)


class TQGQAAttentionBackend(TurboQuantAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return TQGQAAttentionImpl
