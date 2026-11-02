"""GQA-grouped TurboQuant decode attention, stage 1 (round 3, PLAN.md; user 2026-11-02 ~00:50).

vLLM v0.31.0's CUDA path (vllm/v1/attention/ops/triton_turboquant_decode.py:552-553) launches stage 1 on a
(B, Hq, NUM_KV_SPLITS) grid with BLOCK_KV = 4 and num_warps = 1: every query head unpacks, centroid-gathers and
dequantizes its KV head's slots on its own, so with Qwen3-30B-A3B (32 Q / 4 KV heads, docs/config.md) each packed KV
slot is decoded 8 times per step. vLLM's ROCm FlyDSL decode (turboquant_attn.py:1129-1166) already groups the GQA heads;
this is the same idea for CUDA in Triton: grid (B, Hk, NUM_KV_SPLITS), one program decodes a BLOCK_KV x D tile once and
scores it against all KV_GROUP_SIZE query heads with tl.dot (group padded to 16 rows, tl.dot's minimum).

Same math as _tq_decode_stage1 (MSE keys + norm correction, uniform 4- or 3-bit values), same mid_o layout
[B, Hq, NUM_KV_SPLITS, D + 1] (partial output + log-sum-exp), so vLLM's own stage 2 (_fwd_kernel_stage2) reduces it.
FP8 keys are not handled (asserted; the 4bit_nc / k3v4_nc / 3bit_nc presets use MSE keys).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tq_decode_stage1_gqa(
    Q_rot_ptr,        # [B, Hq, D] float32 (query @ Pi^T)
    KV_cache_ptr,     # [num_blocks, block_size, Hk, slot] uint8
    Block_table_ptr,  # [B, max_num_blocks] int32
    Seq_lens_ptr,     # [B] int32
    Centroids_ptr,    # [n_centroids] float32
    Mid_o_ptr,        # [B, Hq, NUM_KV_SPLITS, D + 1] float32
    stride_qb, stride_qh,
    stride_cache_block, stride_cache_pos, stride_cache_head,
    stride_bt_b,
    stride_mid_b, stride_mid_h, stride_mid_s,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    KV_GROUP_SIZE: tl.constexpr,
    G_PAD: tl.constexpr,          # KV_GROUP_SIZE padded to >= 16 (tl.dot)
    MSE_BITS: tl.constexpr,
    MSE_BYTES: tl.constexpr,
    KPS: tl.constexpr,
    VQB: tl.constexpr,
    VAL_DATA_BYTES: tl.constexpr,
    ATTN_SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    NORM_CORRECTION: tl.constexpr,
    DOT_PRECISION: tl.constexpr,  # "ieee" (exact fp32) or "tf32"
    DOT_FP16: tl.constexpr,       # 1: fp16 operands, fp32 accumulate (tensor cores on sm_75+)
):
    bid = tl.program_id(0)
    kv_head = tl.program_id(1)
    sid = tl.program_id(2)

    seq_len = tl.load(Seq_lens_ptr + bid)
    split_len = tl.cdiv(seq_len, NUM_KV_SPLITS)
    split_start = split_len * sid
    split_end = tl.minimum(split_start + split_len, seq_len)
    if split_start >= split_end:
        return

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < HEAD_DIM
    g_offs = tl.arange(0, G_PAD)
    g_mask = g_offs < KV_GROUP_SIZE
    kv_range = tl.arange(0, BLOCK_KV)

    # the group's query rows [G_PAD, BLOCK_D]
    hids = kv_head * KV_GROUP_SIZE + g_offs
    q_ptrs = Q_rot_ptr + bid * stride_qb + hids[:, None] * stride_qh + d_offs[None, :]
    q = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    mse_bit_off = d_offs * MSE_BITS
    mse_byte_idx = mse_bit_off // 8
    mse_bit_shift = mse_bit_off % 8
    mse_mask = (1 << MSE_BITS) - 1
    if VQB == 3:
        val_bit_off = d_offs * 3
        val_byte_idx = val_bit_off // 8
        val_bit_shift = val_bit_off % 8

    m_prev = tl.full([G_PAD], -float("inf"), tl.float32)
    l_prev = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, BLOCK_D], tl.float32)
    bt_base = bid * stride_bt_b

    for start_n in range(split_start, split_end, BLOCK_KV):
        kv_offs = start_n + kv_range
        kv_mask = kv_offs < split_end
        page_idx = kv_offs // BLOCK_SIZE
        page_off = kv_offs % BLOCK_SIZE
        block_nums = tl.load(Block_table_ptr + bt_base + page_idx, mask=kv_mask, other=0).to(tl.int64)
        slot_bases = (block_nums * stride_cache_block + page_off.to(tl.int64) * stride_cache_pos
                      + tl.cast(kv_head, tl.int64) * stride_cache_head)
        m2 = kv_mask[:, None] & d_mask[None, :]

        # keys: MSE indices -> centroids (unit vectors after norm correction) [BLOCK_KV, BLOCK_D]
        a0 = slot_bases[:, None] + mse_byte_idx[None, :]
        if MSE_BITS == 4:  # nibble never straddles a byte: one load (same bits as the general two-byte path)
            r0 = tl.load(KV_cache_ptr + a0, mask=m2, other=0).to(tl.int32)
            idx = (r0 >> mse_bit_shift[None, :]) & mse_mask
        else:
            r0 = tl.load(KV_cache_ptr + a0, mask=m2, other=0).to(tl.int32)
            r1 = tl.load(KV_cache_ptr + a0 + 1, mask=m2, other=0).to(tl.int32)
            idx = ((r0 | (r1 << 8)) >> mse_bit_shift[None, :]) & mse_mask
        c = tl.load(Centroids_ptr + idx, mask=m2, other=0.0)
        if NORM_CORRECTION:
            cn = tl.sum(tl.where(d_mask[None, :], c * c, 0.0), axis=1)
            c = c * (1.0 / tl.sqrt(cn + 1e-16))[:, None]
        nb = slot_bases + MSE_BYTES
        n_lo = tl.load(KV_cache_ptr + nb, mask=kv_mask, other=0).to(tl.uint16)
        n_hi = tl.load(KV_cache_ptr + nb + 1, mask=kv_mask, other=0).to(tl.uint16)
        norms = (n_lo | (n_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        # scores [G_PAD, BLOCK_KV]
        if DOT_FP16:
            s = tl.dot(q.to(tl.float16), tl.trans(c.to(tl.float16)))
        else:
            s = tl.dot(q, tl.trans(c), input_precision=DOT_PRECISION)
        s = s * (norms * ATTN_SCALE)[None, :]
        s = tl.where(kv_mask[None, :], s, -float("inf"))

        m_new = tl.maximum(tl.max(s, 1), m_prev)
        re = tl.exp(m_prev - m_new)
        p = tl.exp(s - m_new[:, None])

        # values [BLOCK_KV, BLOCK_D]
        vb = slot_bases + KPS
        if VQB == 3:
            va = vb[:, None] + val_byte_idx[None, :]
            v0 = tl.load(KV_cache_ptr + va, mask=m2, other=0).to(tl.int32)
            v1 = tl.load(KV_cache_ptr + va + 1, mask=m2, other=0).to(tl.int32)
            vi = (((v0 | (v1 << 8)) >> val_bit_shift[None, :]) & 0x7).to(tl.float32)
        else:
            vr = tl.load(KV_cache_ptr + vb[:, None] + (d_offs // 2)[None, :], mask=m2, other=0).to(tl.int32)
            vi = ((vr >> ((d_offs % 2) * 4)[None, :]) & 0xF).to(tl.float32)
        sb = vb + VAL_DATA_BYTES
        s_lo = tl.load(KV_cache_ptr + sb, mask=kv_mask, other=0).to(tl.uint16)
        s_hi = tl.load(KV_cache_ptr + sb + 1, mask=kv_mask, other=0).to(tl.uint16)
        z_lo = tl.load(KV_cache_ptr + sb + 2, mask=kv_mask, other=0).to(tl.uint16)
        z_hi = tl.load(KV_cache_ptr + sb + 3, mask=kv_mask, other=0).to(tl.uint16)
        vs = (s_lo | (s_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        vz = (z_lo | (z_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        vals = vi * vs[:, None] + vz[:, None]
        vals = tl.where(m2, vals, 0.0)

        if DOT_FP16:
            pv = tl.dot(p.to(tl.float16), vals.to(tl.float16))
        else:
            pv = tl.dot(p, vals, input_precision=DOT_PRECISION)
        acc = acc * re[:, None] + pv
        l_prev = l_prev * re + tl.sum(p, 1)
        m_prev = m_new

    safe_l = tl.where(l_prev > 0.0, l_prev, 1.0)
    out = Mid_o_ptr + bid * stride_mid_b + hids * stride_mid_h + sid * stride_mid_s
    tl.store(out[:, None] + d_offs[None, :], acc / safe_l[:, None], mask=g_mask[:, None] & d_mask[None, :])
    tl.store(out + HEAD_DIM, m_prev + tl.log(safe_l), mask=g_mask)


def tq_decode_stage1_gqa(q_rot, kv_cache, block_table, seq_lens, centroids, mid_o, *, scale, mse_bits, key_packed_size,
                         value_quant_bits, mse_bytes, val_data_bytes, norm_correction, block_kv=16, num_warps=4,
                         dot_precision="ieee", num_stages=1):
    """dot_precision: "ieee" / "tf32" (fp32 operands) or "fp16" (fp16 operands, fp32 accumulation)."""
    """Stage 1 into mid_o [B, Hq, S, D + 1] (S = mid_o.shape[2]); arguments as vLLM's _tq_decode_stage1."""
    B, Hq, D = q_rot.shape
    Hk, bs = kv_cache.shape[2], kv_cache.shape[1]
    g = Hq // Hk
    assert value_quant_bits in (3, 4), "FP8 values not handled"
    S = mid_o.shape[2]
    _tq_decode_stage1_gqa[(B, Hk, S)](
        q_rot, kv_cache, block_table, seq_lens, centroids, mid_o,
        q_rot.stride(0), q_rot.stride(1),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        block_table.stride(0),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        HEAD_DIM=D, BLOCK_SIZE=bs, NUM_KV_SPLITS=S, KV_GROUP_SIZE=g, G_PAD=max(16, triton.next_power_of_2(g)),
        MSE_BITS=mse_bits, MSE_BYTES=mse_bytes, KPS=key_packed_size, VQB=value_quant_bits,
        VAL_DATA_BYTES=val_data_bytes, ATTN_SCALE=scale, BLOCK_D=triton.next_power_of_2(D), BLOCK_KV=block_kv,
        NORM_CORRECTION=1 if norm_correction else 0,
        DOT_PRECISION="ieee" if dot_precision == "fp16" else dot_precision, DOT_FP16=dot_precision == "fp16",
        num_warps=num_warps, num_stages=num_stages)
    return mid_o
