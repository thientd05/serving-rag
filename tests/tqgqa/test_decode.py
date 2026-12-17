"""tqgqa stage 1 (Triton, and its CUDA port decode_cuda.py) + vLLM stage 2 against vLLM's triton_turboquant_decode_attention (v0.31.0) on a real TurboQuant cache
written by vLLM's own store kernel. Runs on the GPU host (real vLLM) or on the laptop with the kernel-only shim
(PYTHONPATH=<shim>: vllm.platforms / triton_utils stubs + the v0.31.0 kernel files, see reports/round3.md).

  python -m pytest -q tests/tqgqa/test_decode.py
"""
import math

import pytest
import torch

from tqgqa.decode import tq_decode_stage1_gqa
from tqgqa.decode_cuda import tq_decode_stage1_gqa_cuda, tq_decode_stage1_gqa_mma_cuda

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _setup(cache_dtype, B, seq_lens, Hq=32, Hk=4, D=128, bs=32, seed=0):
    from vllm.model_executor.layers.quantization.turboquant.centroids import get_centroids
    from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
    from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    cfg = TurboQuantConfig.from_cache_dtype(cache_dtype, D)
    H = torch.tensor([[1.0]])
    while H.shape[0] < D:   # turboquant_attn.py:116-120 (_build_hadamard_cached)
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    H = (H / math.sqrt(D)).to(dev)
    cent = get_centroids(D, cfg.centroid_bits).to(dev, torch.float32)
    cs, _ = cent.sort()
    mid = (cs[:-1] + cs[1:]) / 2
    nbs = [math.ceil(L / bs) for L in seq_lens]
    nb_tot = sum(nbs) + 3
    kv = torch.zeros(nb_tot, bs, Hk, cfg.slot_size_aligned, dtype=torch.uint8, device=dev)
    perm = torch.randperm(nb_tot - 1, generator=g, device=dev) + 1   # scattered blocks, block 0 unused
    bt = torch.zeros(B, max(nbs), dtype=torch.int32, device=dev)
    a = 0
    for b, n in enumerate(nbs):
        bt[b, :n] = perm[a:a + n].int()
        a += n
    for b, L in enumerate(seq_lens):
        k = torch.randn(L, Hk, D, generator=g, device=dev, dtype=torch.float16) * 2
        v = torch.randn(L, Hk, D, generator=g, device=dev, dtype=torch.float16)
        t = torch.arange(L, device=dev)
        slots = (bt[b, t // bs].long() * bs + t % bs)
        triton_turboquant_store(k, v, kv, slots, H, mid, mse_bits=cfg.key_mse_bits, key_packed_size=cfg.key_packed_size,
                                value_quant_bits=cfg.effective_value_quant_bits, key_fp8=cfg.key_fp8)
    q = torch.randn(B, Hq, D, generator=g, device=dev, dtype=torch.float16)
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    return cfg, H, cent, kv, bt, sl, q


def _ours(cfg, H, cent, kv, bt, sl, q, S=32, impl="triton", **kw):
    """impl: "triton" (decode.py, kw: dot_precision / block_kv / num_warps / num_stages), "cuda" (decode_cuda.py v1,
    kw: half_tiles) or "cuda_mma" (v2, kw: warps / nb)."""
    from vllm.v1.attention.ops.triton_decode_attention import _fwd_kernel_stage2
    from vllm.v1.attention.ops.triton_turboquant_decode import _get_layout
    B, Hq, D = q.shape
    lay = _get_layout(D, cfg.key_mse_bits, cfg.effective_value_quant_bits, cfg.key_packed_size)
    q_rot = (q.float() @ H.T.contiguous()).contiguous()
    mid_o = torch.empty(B, Hq, S, D + 1, dtype=torch.float32, device=q.device)
    stage1 = {"triton": tq_decode_stage1_gqa, "cuda": tq_decode_stage1_gqa_cuda,
              "cuda_mma": tq_decode_stage1_gqa_mma_cuda}[impl]
    stage1(q_rot, kv, bt, sl, cent, mid_o, scale=1 / math.sqrt(D), mse_bits=cfg.key_mse_bits,
                         key_packed_size=cfg.key_packed_size, value_quant_bits=cfg.effective_value_quant_bits,
                         mse_bytes=lay["mse_bytes"], val_data_bytes=lay["val_data_bytes"],
                         norm_correction=cfg.norm_correction, **kw)
    out = torch.empty(B, Hq, D, dtype=q.dtype, device=q.device)
    lse = torch.empty(B, Hq, dtype=torch.float32, device=q.device)
    _fwd_kernel_stage2[(B, Hq)](mid_o, out, lse, sl, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                                out.stride(0), out.stride(1), lse.stride(0), NUM_KV_SPLITS=S, BLOCK_DV=lay["BLOCK_D"],
                                Lv=D, OUTPUT_FP16=1 if q.dtype == torch.float16 else 0, num_warps=4, num_stages=2)
    return out


def _ref(cfg, H, cent, kv, bt, sl, q, S=32):
    from vllm.v1.attention.ops.triton_turboquant_decode import triton_turboquant_decode_attention
    D = q.shape[2]
    return triton_turboquant_decode_attention(q, kv, bt, sl, H, cent, 1 / math.sqrt(D), cfg.key_mse_bits,
                                              cfg.key_packed_size, cfg.effective_value_quant_bits,
                                              key_fp8=cfg.key_fp8, norm_correction=cfg.norm_correction,
                                              PiT=H.T.contiguous(), max_num_kv_splits=S)


@pytest.mark.parametrize("cache_dtype", ["turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc"])
@pytest.mark.parametrize("seq_lens", [[1], [33], [17, 3001, 64, 950], [2900] * 16])
def test_matches_vllm(cache_dtype, seq_lens):
    st = _setup(cache_dtype, len(seq_lens), seq_lens)
    ref = _ref(*st).float()
    for prec, tol in (("ieee", 2e-3), ("tf32", 2e-2), ("fp16", 2e-2)):
        out = _ours(*st, dot_precision=prec).float()
        err = (out - ref).abs().max().item()
        assert err < tol, f"{cache_dtype} {seq_lens[:4]} {prec}: max abs err {err:.2e}"


@pytest.mark.parametrize("cache_dtype", ["turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc"])
@pytest.mark.parametrize("seq_lens", [[1], [33], [17, 3001, 64, 950], [2900] * 16])
def test_cuda_matches_vllm(cache_dtype, seq_lens):
    """CUDA port, same cases and tolerances as the Triton kernel's ieee (fp32 tiles) / fp16 (fp16 tiles) paths."""
    st = _setup(cache_dtype, len(seq_lens), seq_lens)
    ref = _ref(*st).float()
    for half, tol in ((False, 2e-3), (True, 2e-2)):
        out = _ours(*st, impl="cuda", half_tiles=half).float()
        err = (out - ref).abs().max().item()
        assert err < tol, f"{cache_dtype} {seq_lens[:4]} half_tiles={half}: max abs err {err:.2e}"


@pytest.mark.parametrize("cache_dtype", ["turboquant_4bit_nc", "turboquant_k3v4_nc", "turboquant_3bit_nc"])
@pytest.mark.parametrize("seq_lens", [[1], [33], [17, 3001, 64, 950], [2900] * 16])
def test_cuda_mma_matches_vllm(cache_dtype, seq_lens):
    """CUDA v2 (tensor cores, fp16 operands): the Triton fp16 tolerance, every warps x nb launch."""
    st = _setup(cache_dtype, len(seq_lens), seq_lens)
    ref = _ref(*st).float()
    for warps in (1, 2, 4):
        for nb in (2, 4):
            for k16 in (False, True):
                out = _ours(*st, impl="cuda_mma", warps=warps, nb=nb, k16=k16).float()
                err = (out - ref).abs().max().item()
                assert err < 2e-2, f"{cache_dtype} {seq_lens[:4]} warps={warps} nb={nb} k16={k16}: err {err:.2e}"


def test_cuda_graph_capture():
    """The ctypes launch goes to torch's current stream: captured by a CUDA graph and replayed on new inputs."""
    from vllm.v1.attention.ops.triton_turboquant_decode import _get_layout
    cfg, H, cent, kv, bt, sl, q = _setup("turboquant_4bit_nc", 4, [17, 3001, 64, 950])
    D = q.shape[2]
    lay = _get_layout(D, cfg.key_mse_bits, cfg.effective_value_quant_bits, cfg.key_packed_size)
    kw = dict(scale=1 / math.sqrt(D), mse_bits=cfg.key_mse_bits, key_packed_size=cfg.key_packed_size,
              value_quant_bits=cfg.effective_value_quant_bits, mse_bytes=lay["mse_bytes"],
              val_data_bytes=lay["val_data_bytes"], norm_correction=cfg.norm_correction)
    q_rot = (q.float() @ H.T.contiguous()).contiguous()
    mid = torch.zeros(4, q.shape[1], 32, D + 1, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):   # warm-up (and the nvcc build) outside the capture
        tq_decode_stage1_gqa_cuda(q_rot, kv, bt, sl, cent, mid, **kw)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tq_decode_stage1_gqa_cuda(q_rot, kv, bt, sl, cent, mid, **kw)
    q_rot.copy_(torch.randn_like(q_rot))
    mid.zero_()
    g.replay()
    torch.cuda.synchronize()
    want = torch.zeros_like(mid)
    tq_decode_stage1_gqa_cuda(q_rot, kv, bt, sl, cent, want, **kw)
    assert torch.equal(mid, want)
