"""TurboQuant paged KV layers (vLLM 0.31 --kv-cache-dtype turboquant_*) for the engine.

With a TurboQuant KV cache, vLLM keeps the first and last 2 attention layers in the model dtype
(vllm/engine/arg_utils.py:2236-2245, TurboQuantConfig.get_boundary_skip_layers) and stores every other layer as one
packed uint8 slot per (token, KV head): K = Lloyd-Max indices of the Hadamard-rotated unit key + fp16 norm (or FP8 keys),
V = uniform codes + fp16 scale/zero (model_executor/layers/quantization/turboquant/config.py key_packed_size,
value_packed_size). The engine touches the paged cache at two places, and both go through vLLM's own kernels here, in
the same way the TurboQuant backend calls them (v1/attention/backends/turboquant_attn.py):

  write(k, v, slots)   blended K / V rows -> packed slots: triton_turboquant_store, the store the backend runs for every
                       new token (_store_kv, :677-721), with the per-layer constants of _ensure_on_device (:451-467).
  read(block_table, n) packed slots of positions [0, n) of one sequence -> K / V: _tq_full_dequant_kv, then the inverse
                       Hadamard rotation in fp16, i.e. exactly what the backend's continuation prefill attends to
                       (_continuation_prefill, :931-1056, non-SoA branch).

So a reused chunk's K is quantized when vLLM first computes it, read back with vLLM's dequant when the chunk is stored,
and quantized again when it is loaded at its new position (RoPE moves it): reused keys carry two quantization errors,
fresh keys one. Values are not rotated by RoPE, so their second quantization starts from values already on the grid.

The FlyDSL (ROCm gfx950) SoA layout is not supported (asserted).
"""
import math

import torch


class TQLayer:
    """One TurboQuant paged layer. kv: the tensor vLLM registers for the layer, logical [NB, NH, BS, C] uint8 with
    physical layout LBNHC (turboquant_attn.py:161), C = slot_size_aligned."""

    def __init__(self, kv, cache_dtype, nkv, hd, block_size):
        from vllm.model_executor.layers.quantization.turboquant.centroids import get_centroids
        from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
        from vllm.v1.attention.backends.turboquant_attn import _build_hadamard
        from vllm.v1.attention.ops.flydsl_turboquant_decode import is_flydsl_available
        assert not is_flydsl_available(), "TurboQuant SoA (FlyDSL) layout is not supported by cbe"
        self.cfg = cfg = TurboQuantConfig.from_cache_dtype(cache_dtype, hd)
        assert kv.dtype == torch.uint8 and kv.dim() == 4 and kv.shape[3] == cfg.slot_size_aligned, \
            f"unexpected TurboQuant paged layer {tuple(kv.shape)} {kv.dtype} for {cache_dtype}"
        # the backend's view (do_kv_cache_update, turboquant_attn.py:521-522): (B, H, N, C) -> (B, N, H, C)
        if kv.shape[1] == nkv and kv.shape[2] == block_size:
            kv = kv.transpose(1, 2)
        assert kv.shape[1] == block_size and kv.shape[2] == nkv, f"cannot place block/head axes in {tuple(kv.shape)}"
        self.kv, self.nkv, self.hd, self.bs = kv, nkv, hd, block_size
        self.device = kv.device
        dev = kv.device
        # turboquant_attn.py:451-467 (_ensure_on_device): shared Hadamard, Lloyd-Max centroids and their midpoints
        H = _build_hadamard(hd, str(dev))
        self.PiT, self.Pi_half = H, H.to(torch.float16)
        self.centroids = get_centroids(hd, cfg.centroid_bits).to(device=dev, dtype=torch.float32)
        c_sorted, _ = self.centroids.sort()
        self.midpoints = (c_sorted[:-1] + c_sorted[1:]) / 2
        self.mse_bytes = math.ceil(hd * cfg.key_mse_bits / 8) if not cfg.key_fp8 else hd   # turboquant_attn.py:348-352
        self.val_data_bytes = math.ceil(hd * cfg.effective_value_quant_bits / 8)

    @property
    def dtype(self):
        return self.kv.dtype

    def write(self, k, v, slots):
        """k, v [N, NH, D] (model dtype, post-RoPE) into slots [N] (int64, device)."""
        from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store
        cfg = self.cfg
        triton_turboquant_store(k, v, self.kv, slots, self.PiT, self.midpoints, mse_bits=cfg.key_mse_bits,
                                key_packed_size=cfg.key_packed_size,
                                value_quant_bits=cfg.effective_value_quant_bits, key_fp8=cfg.key_fp8)

    def read(self, block_table, n):
        """K, V [n, NH, D] fp16 of positions [0, n) of the sequence whose blocks are block_table [1, nb] (int32,
        device), as the backend's continuation prefill dequantizes them."""
        from vllm.triton_utils import triton
        from vllm.v1.attention.ops.triton_turboquant_decode import _tq_full_dequant_kv, _use_fp8_e4b15
        cfg, D, Hk, bs = self.cfg, self.hd, self.nkv, self.bs
        alloc_len = math.ceil(n / bs) * bs
        assert block_table.shape[1] * bs >= alloc_len, "block table shorter than the positions read"
        k_cached = torch.empty(1, Hk, alloc_len, D, dtype=torch.float16, device=self.device)
        v_cached = torch.empty(1, Hk, alloc_len, D, dtype=torch.float16, device=self.device)
        kv = self.kv
        _tq_full_dequant_kv[(alloc_len, Hk)](
            kv, block_table, self.centroids, k_cached, v_cached,
            k_cached.stride(0), k_cached.stride(1), k_cached.stride(2),
            v_cached.stride(0), v_cached.stride(1), v_cached.stride(2),
            kv.stride(0), kv.stride(1), kv.stride(2), block_table.stride(0),
            HEAD_DIM=D, BLOCK_SIZE=bs, NUM_KV_HEADS=Hk, MSE_BYTES=self.mse_bytes, KPS=cfg.key_packed_size,
            VQB=cfg.effective_value_quant_bits, VAL_DATA_BYTES=self.val_data_bytes, MSE_BITS=cfg.key_mse_bits,
            KEY_FP8=1 if cfg.key_fp8 else 0, BLOCK_D=triton.next_power_of_2(D),
            NORM_CORRECTION=1 if cfg.norm_correction else 0, FP8_E4B15=_use_fp8_e4b15(self.device.index or 0),
            num_warps=4)
        if not cfg.key_fp8:   # inverse rotation of MSE keys, fp16 GEMM as the backend (:1031-1037)
            k = (k_cached[0, :, :n, :].reshape(-1, D) @ self.Pi_half).reshape(Hk, n, D).transpose(0, 1)
        else:
            k = k_cached[0, :, :n, :].transpose(0, 1)
        return k, v_cached[0, :, :n, :].transpose(0, 1)


def block_table_of(slots, n, bs, device):
    """[1, ceil(n / bs)] int32 block table of a sequence from the slots of its tokens [0, n) (slot = block * bs + t % bs,
    src/cbe/connector.py slots_of); asserts that the slots have that form."""
    nb = math.ceil(n / bs)
    bt = [slots[i * bs] // bs for i in range(nb)]
    for t in range(n):
        assert slots[t] == bt[t // bs] * bs + t % bs, f"slot {slots[t]} of token {t} is not block-major"
    return torch.tensor([bt], dtype=torch.int32, device=device)
