"""vLLM's own CUDA ops for the glue of the blend, with PyTorch fallbacks (laptop CPU tests).

The engine stands on vLLM: where vLLM already has a kernel for a step of the loader / store, cbe calls it instead of
a chain of PyTorch ops (PLAN.md §2b, rung 2). Each one is the op vLLM itself uses for the same job (vLLM 0.31.0):
  batch_copy   swap_blocks_batch: a batch of host <-> device copies in one driver call (cuMemcpyBatchAsync on
               CUDA >= 12.8); vLLM's CPU KV offload copies with it (vllm/v1/kv_offload/cpu/gpu_worker.py:33-65)
  paged_write  reshape_and_cache_flash: K and V rows into the paged cache by slot, one kernel; the flash-attn backend
               writes every layer's KV with it (vllm/v1/attention/backends/flash_attn.py:1523-1541)
  rope         rotary_embedding (neox), forward or inverse, in place: what RotaryEmbedding.forward_cuda calls
               (vllm/_custom_ops.py:210-234)
Checked against the PyTorch paths on the laptop GPU (sm_75) with the vLLM 0.31 wheel's library: equal for
batch_copy / paged_write, rope within one bf16 ulp (tests/cbe/test_cbe.py, vLLM-op tests).

Loading: in the engine, vLLM has registered the ops (torch.ops._C, torch.ops._C_cache_ops) by import. On the laptop
(no vLLM install), CBE_VLLM_LIB=<site-packages of a venv with the vllm wheel and nvidia-cuda-runtime 13> loads the
library by hand (tests only).
"""
import ctypes
import glob
import os

import torch

_STATE = {"tried": False, "ok": False}


def available():
    if not _STATE["tried"]:
        _STATE["tried"] = True
        try:
            import vllm._custom_ops  # noqa: F401  (registers the ops)
        except Exception:
            lib = os.environ.get("CBE_VLLM_LIB")
            if lib:
                try:
                    for so in glob.glob(os.path.join(lib, "nvidia/cu13/lib/libcudart.so.13")):
                        ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                    torch.ops.load_library(os.path.join(lib, "vllm/_C_stable_libtorch.abi3.so"))
                except Exception:
                    pass
        try:
            _STATE["ok"] = (torch.cuda.is_available() and hasattr(torch.ops._C_cache_ops, "swap_blocks_batch")
                            and hasattr(torch.ops._C_cache_ops, "reshape_and_cache_flash")
                            and hasattr(torch.ops._C, "rotary_embedding"))
        except Exception:
            _STATE["ok"] = False
    return _STATE["ok"]


def batch_copy(src_ptrs, dst_ptrs, sizes):
    """Copies src_ptrs[i] -> dst_ptrs[i] of sizes[i] bytes on the current stream (int64 CPU tensors)."""
    torch.ops._C_cache_ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes, False)


def paged_write(k, v, key_cache, value_cache, slots, scale):
    """k, v [T, H, D] into the paged cache views [NB, BS, H, D] at slots [T] (int64, device); same dtype ('auto')."""
    torch.ops._C_cache_ops.reshape_and_cache_flash(k, v, key_cache, value_cache, slots, "auto", scale, scale)


def rope(pos, x, head_dim, cos_sin, inverse=False):
    """In place: x [T, H * head_dim] rotated (neox) at positions pos [T] (int64, device); cos_sin in x.dtype."""
    if inverse:
        torch.ops._C.rotary_embedding(pos, x, None, head_dim, cos_sin, True, 0, True)
    else:
        torch.ops._C.rotary_embedding(pos, x, None, head_dim, cos_sin, True)
