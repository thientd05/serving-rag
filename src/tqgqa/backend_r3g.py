# VERBATIM copy of src/tqgqa/backend.py at commit 3917470 (the code r3f/r3g ran, before the prefill guard), kept only to
# re-run that exact code next to the guarded one (scripts/jobs/run_round3o.sh; reports/round3.md §8e). Select with
# TQGQA_MODULE=tqgqa.backend_r3g (src/tqgqa/plugin.py register()). Do not edit.
"""TurboQuant backend whose CUDA Triton decode uses tqgqa's GQA-grouped stage 1 (registered by src/tqgqa/plugin.py
register(); see its docstring). Module-level classes: vLLM resolves backends by module + __qualname__."""
import os

import torch
from vllm.v1.attention.backends.turboquant_attn import TurboQuantAttentionBackend, TurboQuantAttentionImpl
from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

from tqgqa import plugin

PREC = os.environ.get("TQGQA", "fp16")
assert PREC in ("fp16", "tf32", "ieee"), PREC


class TQGQAAttentionImpl(TurboQuantAttentionImpl):
    def _decode_attention(self, query, kv_cache, attn_metadata, Pi, centroids, PiT=None, layer=None):
        tq = self.tq_config
        # same eligibility as the vLLM Triton path we replace; FP8 keys and the ROCm FlyDSL path stay vLLM's
        if self._use_flydsl or tq.key_fp8 or tq.effective_value_quant_bits not in (3, 4):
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
