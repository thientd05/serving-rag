"""CUDA port of tqgqa.decode's stage 1 (user 2026-12-18): csrc/tq_decode_gqa.cu, same arguments and mid_o layout as
tq_decode_stage1_gqa, so vLLM's stage 2 reduces it unchanged. The Triton kernel (decode.py) stays the default; this is
an A/B alternative (tests/tqgqa/test_decode.py, src/tqgqa/bench_decode.py).

Built with nvcc into a plain shared library (cudart static) and called through ctypes on torch's current stream,
not torch.utils.cpp_extension: vLLM 0.31's torch is built for CUDA 13 (nvidia_cuda_runtime 13.4 in the venv) while the
vast image's nvcc is 12.8 (infra/rent.py IMAGE), and cpp_extension refuses a CUDA major mismatch. Kernel launches go
to the driver stream, so CUDA graph capture works (test_cuda_graph_capture).
  NVCC=<path>              compiler (default: nvcc on PATH, else $CUDA_HOME/bin/nvcc, else /usr/local/cuda/bin/nvcc)
  TQGQA_CUDA_BUILD=<dir>   build cache (default: build/tqgqa_cuda at the repo root); one .so per (source hash, sm)
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

SRC = Path(__file__).with_name("csrc") / "tq_decode_gqa.cu"
BUILD = Path(os.environ.get("TQGQA_CUDA_BUILD", Path(__file__).resolve().parents[2] / "build" / "tqgqa_cuda"))
_LIB = {}


def _nvcc():
    if os.environ.get("NVCC"):
        return os.environ["NVCC"]
    for c in (shutil.which("nvcc"), Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"):
        if c and Path(c).exists():
            return str(c)
    raise RuntimeError("nvcc not found (set NVCC)")


def _lib():
    cc = "".join(map(str, torch.cuda.get_device_capability()))
    if cc not in _LIB:
        so = BUILD / f"tq_decode_gqa_{hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]}_sm{cc}.so"
        if not so.exists():
            BUILD.mkdir(parents=True, exist_ok=True)
            tmp = so.with_name(f"{so.name}.{os.getpid()}.tmp")
            subprocess.run([_nvcc(), "-O3", "-std=c++17", f"-arch=sm_{cc}", "-shared", "-Xcompiler", "-fPIC",
                            str(SRC), "-o", str(tmp)], check=True)
            os.replace(tmp, so)   # concurrent builders: last rename wins, same bytes
        lib = ctypes.CDLL(str(so))
        head = [ctypes.c_void_p] * 6 + [ctypes.POINTER(ctypes.c_int64)] + [ctypes.c_int] * 11 + [ctypes.c_float]
        for name, tail in (("tq_decode_stage1_gqa_cuda", [ctypes.c_int]),
                           ("tq_decode_stage1_gqa_mma_cuda", [ctypes.c_int] * 3)):
            f = getattr(lib, name)
            f.restype = ctypes.c_int
            f.argtypes = head + tail + [ctypes.c_void_p]
        _LIB[cc] = lib
    return _LIB[cc]


def _strides(q_rot, kv_cache, block_table, mid_o):
    return (ctypes.c_int64 * 9)(q_rot.stride(0), q_rot.stride(1), kv_cache.stride(0), kv_cache.stride(1),
                                kv_cache.stride(2), block_table.stride(0), mid_o.stride(0), mid_o.stride(1),
                                mid_o.stride(2))


def _check(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, mse_bits, value_quant_bits, groups):
    B, Hq, D = q_rot.shape
    Hk = kv_cache.shape[2]
    assert D == 128 and Hq % Hk == 0 and Hq // Hk in groups, f"HEAD_DIM 128 and GQA group in {groups} only"
    assert mse_bits in (3, 4) and value_quant_bits in (3, 4), "FP8 keys / values not handled"
    assert centroids.numel() == 1 << mse_bits and centroids.dtype == torch.float32 and centroids.is_contiguous()
    assert q_rot.dtype == torch.float32 and q_rot.stride(2) == 1 and mid_o.dtype == torch.float32 \
        and mid_o.stride(3) == 1
    assert kv_cache.dtype == torch.uint8 and kv_cache.stride(3) == 1   # v2's 2-byte loads: every slot even
    assert kv_cache.data_ptr() % 2 == 0 and all(kv_cache.stride(i) % 2 == 0 for i in range(3))
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()


def tq_decode_stage1_gqa_cuda(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, *, scale, mse_bits,
                              key_packed_size, value_quant_bits, mse_bytes, val_data_bytes, norm_correction,
                              half_tiles=False):
    """Stage 1 into mid_o [B, Hq, S, D + 1] (S = mid_o.shape[2]); arguments as tq_decode_stage1_gqa.
    half_tiles: fp16 decoded K/V tiles in shared memory (fp32 math), else fp32."""
    B, Hq, D = q_rot.shape
    Hk, bs, S = kv_cache.shape[2], kv_cache.shape[1], mid_o.shape[2]
    _check(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, mse_bits, value_quant_bits, (4, 8))
    err = _lib().tq_decode_stage1_gqa_cuda(
        q_rot.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), centroids.data_ptr(),
        mid_o.data_ptr(), _strides(q_rot, kv_cache, block_table, mid_o), B, Hq, Hk, S, bs, mse_bits, mse_bytes,
        key_packed_size, value_quant_bits, val_data_bytes, 1 if norm_correction else 0, float(scale),
        1 if half_tiles else 0, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"tq_decode_stage1_gqa_cuda: cudaError {err}")
    return mid_o


def tq_decode_stage1_gqa_mma_cuda(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, *, scale, mse_bits,
                                  key_packed_size, value_quant_bits, mse_bytes, val_data_bytes, norm_correction,
                                  warps=4, nb=2, k16=False):
    """v2 (tensor cores, mma.sync m16n8k8, sm_75+): arguments as tq_decode_stage1_gqa_cuda; GQA group 8 only.
    warps: warps per (batch, KV head, split) in {1, 2, 4}; nb: 8-token blocks per warp tile in {2, 4};
    k16: m16n8k16 instructions (sm_80+, half the mma count; two k8 below sm_80), else m16n8k8."""
    B, Hq, D = q_rot.shape
    Hk, bs, S = kv_cache.shape[2], kv_cache.shape[1], mid_o.shape[2]
    _check(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, mse_bits, value_quant_bits, (8,))
    err = _lib().tq_decode_stage1_gqa_mma_cuda(
        q_rot.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), centroids.data_ptr(),
        mid_o.data_ptr(), _strides(q_rot, kv_cache, block_table, mid_o), B, Hq, Hk, S, bs, mse_bits, mse_bytes,
        key_packed_size, value_quant_bits, val_data_bytes, 1 if norm_correction else 0, float(scale), warps, nb,
        1 if k16 else 0, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"tq_decode_stage1_gqa_mma_cuda: cudaError {err}")
    return mid_o
