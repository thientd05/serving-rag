// CUDA port of tqgqa.decode._tq_decode_stage1_gqa (round 3; user 2026-12-18): same math, same inputs, same mid_o
// layout [B, Hq, NUM_KV_SPLITS, D + 1] (partial output + log-sum-exp), so vLLM's stage 2 (_fwd_kernel_stage2) reduces
// it. The Triton kernel stays the default; this one is an A/B alternative (src/tqgqa/decode_cuda.py).
//
// Grid (B, Hk, NUM_KV_SPLITS), 128 threads, HEAD_DIM 128 only (Qwen3-30B-A3B, docs/config.md). Per tile of T = 32 tokens:
//   1. decode: thread -> (token tid / 4, dims [(tid % 4) * 32, +32)): MSE key indices -> centroids, 3/4-bit values ->
//      v * scale + zero, into shared memory; the 4 threads of a token reduce sum(c^2) for the norm correction
//   2. scores: warp w owns heads w, w + 4, ...; lane = token: s = <q_g, c_t> * norm_t * scale / |c_t|, then the online
//      softmax of that head with warp shuffles (no extra pass)
//   3. P @ V: thread = output dim, accumulators for all G heads in registers
// fp32 FMA throughout (no tensor cores); KT = type of the decoded K/V tiles in shared memory (float, or __half to fit
// more blocks per SM). Masked tokens: score -inf, K/V rows 0, as the Triton kernel.
#include <cuda_fp16.h>
#include <cstdint>

namespace {

constexpr int D = 128;    // head dim
constexpr int T = 32;     // tokens per tile (= warp size: lane <-> token in step 2)
constexpr int NT = 128;   // threads per block (4 warps)

__device__ __forceinline__ float ld_half(const uint8_t* p) {
  return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

__device__ __forceinline__ float warp_max(float x) {
  for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}

__device__ __forceinline__ float warp_sum(float x) {
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

template <typename KT> __device__ __forceinline__ KT to_kt(float x);
template <> __device__ __forceinline__ float to_kt<float>(float x) { return x; }
template <> __device__ __forceinline__ __half to_kt<__half>(float x) { return __float2half_rn(x); }
__device__ __forceinline__ float from_kt(float x) { return x; }
__device__ __forceinline__ float from_kt(__half x) { return __half2float(x); }

template <int G, int MSE_BITS, int VQB, bool NC, typename KT>
__global__ void __launch_bounds__(NT) tq_stage1_gqa(
    const float* __restrict__ q_rot,       // [B, Hq, D] float32 (query @ Pi^T)
    const uint8_t* __restrict__ kv,        // [num_blocks, block_size, Hk, slot] uint8
    const int32_t* __restrict__ bt,        // [B, max_num_blocks] int32
    const int32_t* __restrict__ seq_lens,  // [B] int32
    const float* __restrict__ centroids,   // [2^MSE_BITS] float32
    float* __restrict__ mid_o,             // [B, Hq, S, D + 1] float32
    int64_t sqb, int64_t sqh, int64_t scb, int64_t scp, int64_t sch, int64_t sbt,
    int64_t smb, int64_t smh, int64_t sms,
    int block_size, int num_splits, int mse_bytes, int kps, int val_data_bytes, float scale) {
  static_assert(G % 4 == 0, "warp w owns heads w, w + 4, ...");
  constexpr int HPW = G / 4;   // heads per warp
  __shared__ float qs[G][D];
  constexpr int KPAD = 4 / sizeof(KT);   // one 32-bit bank of padding: lane t reads row t at the same d, conflict-free
  __shared__ KT ks[T][D + KPAD];
  __shared__ KT vs[T][D];
  __shared__ float ps[G][T];
  __shared__ float kn[T];      // norm * scale (/ |c| with norm correction)
  __shared__ float re_s[G];
  __shared__ float ls[G], ms[G];
  __shared__ float cent[1 << MSE_BITS];

  const int b = blockIdx.x, h = blockIdx.y, sid = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int seq_len = seq_lens[b];
  const int split_len = (seq_len + num_splits - 1) / num_splits;
  const int start = split_len * sid;
  const int end = min(start + split_len, seq_len);
  if (start >= end) return;

  for (int i = tid; i < G * D; i += NT) qs[i / D][i % D] = q_rot[b * sqb + (int64_t)(h * G + i / D) * sqh + i % D];
  if (tid < (1 << MSE_BITS)) cent[tid] = centroids[tid];

  float m_run[HPW], l_run[HPW], acc[G];
#pragma unroll
  for (int k = 0; k < HPW; ++k) { m_run[k] = -INFINITY; l_run[k] = 0.f; }
#pragma unroll
  for (int g = 0; g < G; ++g) acc[g] = 0.f;

  const int tt = tid >> 2, d0 = (tid & 3) * 32;   // decode role
  for (int t0 = start; t0 < end; t0 += T) {
    __syncthreads();   // qs/cent written; previous tile's ks/vs/ps consumed

    // 1. decode one token's 32 dims of K and V
    const int pos = t0 + tt;
    float csq = 0.f, kscale = 0.f;
    if (pos < end) {
      const int64_t blk = bt[b * sbt + pos / block_size];
      const uint8_t* slot = kv + blk * scb + (int64_t)(pos % block_size) * scp + (int64_t)h * sch;
#pragma unroll 8
      for (int j = 0; j < 32; ++j) {
        const int d = d0 + j;
        const int bo = d * MSE_BITS;
        unsigned r = slot[bo >> 3];
        if (MSE_BITS != 4) r |= (unsigned)slot[(bo >> 3) + 1] << 8;   // 3-bit index may straddle two bytes
        const float c = cent[(r >> (bo & 7)) & ((1u << MSE_BITS) - 1)];
        ks[tt][d] = to_kt<KT>(c);
        csq += c * c;
      }
      kscale = ld_half(slot + mse_bytes) * scale;
      const uint8_t* vb = slot + kps;
      const float vsc = ld_half(vb + val_data_bytes), vz = ld_half(vb + val_data_bytes + 2);
#pragma unroll 8
      for (int j = 0; j < 32; ++j) {
        const int d = d0 + j;
        unsigned vi;
        if (VQB == 4) {
          vi = (vb[d >> 1] >> ((d & 1) * 4)) & 0xF;
        } else {
          const int bo = d * 3;
          vi = ((vb[bo >> 3] | ((unsigned)vb[(bo >> 3) + 1] << 8)) >> (bo & 7)) & 0x7;
        }
        vs[tt][d] = to_kt<KT>((float)vi * vsc + vz);
      }
    } else {
#pragma unroll 8
      for (int j = 0; j < 32; ++j) { ks[tt][d0 + j] = to_kt<KT>(0.f); vs[tt][d0 + j] = to_kt<KT>(0.f); }
    }
    csq += __shfl_xor_sync(0xffffffffu, csq, 1);   // the 4 threads of a token are lanes 4k..4k+3 of one warp
    csq += __shfl_xor_sync(0xffffffffu, csq, 2);
    if ((tid & 3) == 0) kn[tt] = NC ? kscale * (1.f / sqrtf(csq + 1e-16f)) : kscale;
    __syncthreads();

    // 2. scores + online softmax: warp owns head g = warp + 4k, lane = token
    const bool valid = t0 + lane < end;
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
      const int g = warp + 4 * k;
      float s = 0.f;
#pragma unroll 16
      for (int d = 0; d < D; ++d) s = fmaf(qs[g][d], from_kt(ks[lane][d]), s);
      s = valid ? s * kn[lane] : -INFINITY;
      const float m_new = fmaxf(m_run[k], warp_max(s));
      const float re = __expf(m_run[k] - m_new);
      const float p = __expf(s - m_new);
      l_run[k] = l_run[k] * re + warp_sum(p);
      m_run[k] = m_new;
      ps[g][lane] = p;
      if (lane == 0) re_s[g] = re;
    }
    __syncthreads();

    // 3. acc[g][d = tid] = acc * re + sum_t p[g][t] * v[t][d]
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float a = acc[g] * re_s[g];
#pragma unroll 8
      for (int t = 0; t < T; ++t) a = fmaf(ps[g][t], from_kt(vs[t][tid]), a);
      acc[g] = a;
    }
  }

#pragma unroll
  for (int k = 0; k < HPW; ++k)
    if (lane == 0) { ls[warp + 4 * k] = l_run[k]; ms[warp + 4 * k] = m_run[k]; }
  __syncthreads();
  float* out = mid_o + b * smb + (int64_t)h * G * smh + sid * sms;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const float l = ls[g] > 0.f ? ls[g] : 1.f;
    out[g * smh + tid] = acc[g] / l;
  }
  if (tid < G) {
    const float l = ls[tid] > 0.f ? ls[tid] : 1.f;
    out[tid * smh + D] = ms[tid] + logf(l);
  }
}

template <int G, int MSE_BITS, int VQB, bool NC, typename KT>
cudaError_t launch(const void* q, const void* kv, const void* bt, const void* sl, const void* cent, void* mid,
                   const int64_t* st, int B, int Hk, int S, int bs, int mse_bytes, int kps, int vdb, float scale,
                   cudaStream_t stream) {
  tq_stage1_gqa<G, MSE_BITS, VQB, NC, KT><<<dim3(B, Hk, S), NT, 0, stream>>>(
      (const float*)q, (const uint8_t*)kv, (const int32_t*)bt, (const int32_t*)sl, (const float*)cent, (float*)mid,
      st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], bs, S, mse_bytes, kps, vdb, scale);
  return cudaGetLastError();
}

template <int G, typename KT>
cudaError_t dispatch_bits(int mse_bits, int vqb, int nc, const void* q, const void* kv, const void* bt,
                          const void* sl, const void* cent, void* mid, const int64_t* st, int B, int Hk, int S,
                          int bs, int mse_bytes, int kps, int vdb, float scale, cudaStream_t stream) {
#define TQ_CASE(MB, VB, N)                                                                                        \
  if (mse_bits == MB && vqb == VB && (nc != 0) == N)                                                              \
    return launch<G, MB, VB, N, KT>(q, kv, bt, sl, cent, mid, st, B, Hk, S, bs, mse_bytes, kps, vdb, scale, stream);
  TQ_CASE(4, 4, true) TQ_CASE(4, 4, false) TQ_CASE(3, 4, true) TQ_CASE(3, 4, false)
  TQ_CASE(3, 3, true) TQ_CASE(3, 3, false) TQ_CASE(4, 3, true) TQ_CASE(4, 3, false)
#undef TQ_CASE
  return cudaErrorInvalidValue;
}

}  // namespace

// strides (elements): [q b, q h, cache block, cache pos, cache head, block table b, mid b, mid h, mid split]
// half_tiles: 0 = fp32 K/V tiles in shared memory, 1 = fp16. Returns a cudaError_t (0 = ok).
extern "C" int tq_decode_stage1_gqa_cuda(const void* q_rot, const void* kv, const void* bt, const void* seq_lens,
                                         const void* centroids, void* mid_o, const int64_t* strides, int B, int Hq,
                                         int Hk, int S, int block_size, int mse_bits, int mse_bytes,
                                         int key_packed_size, int value_quant_bits, int val_data_bytes,
                                         int norm_correction, float scale, int half_tiles, void* stream) {
  const int G = Hq / Hk;
  cudaStream_t s = (cudaStream_t)stream;
#define TQ_G(GG)                                                                                                  \
  if (G == GG)                                                                                                    \
    return half_tiles ? dispatch_bits<GG, __half>(mse_bits, value_quant_bits, norm_correction, q_rot, kv, bt,     \
                                                  seq_lens, centroids, mid_o, strides, B, Hk, S, block_size,      \
                                                  mse_bytes, key_packed_size, val_data_bytes, scale, s)          \
                      : dispatch_bits<GG, float>(mse_bits, value_quant_bits, norm_correction, q_rot, kv, bt,      \
                                                 seq_lens, centroids, mid_o, strides, B, Hk, S, block_size,       \
                                                 mse_bytes, key_packed_size, val_data_bytes, scale, s);
  TQ_G(4) TQ_G(8)
#undef TQ_G
  return cudaErrorInvalidValue;
}

// ---------------------------------------------------------------------------------------------------------------
// v2 (2026-12-18, after v1 measured 1.6x slower than Triton on the L4, reports/round3.md §15a): tensor cores via
// mma.sync.m16n8k8 (f16 in, f32 accumulate; sm_75+), one warp = one independent stream of 8*NB-token tiles (no block
// barrier in the loop), WARPS warps per (b, kv head, split) merged once at the end. Hypotheses it tests (not yet
// measured): v1 spends its time in scalar FMA + shared-memory traffic (H1) and byte loads (H2) that Triton avoids
// with tl.dot on tensor cores.
//   scores  S[16 x 8 tokens] = Q[16 (8 heads + 8 zero rows) x 128] . K^T  : A = Q (registers, loaded once),
//           B = K^T built straight from the packed bytes (lane = token gid, dims tig*32 .. +32; 4-bit keys: one shared
//           table lookup per byte gives the two fp16 centroids of a B register)
//   P . V   O^T[16 dims x 8 heads] = V^T[16 dims x 8 tokens] . P^T     : B = P^T is exactly the C fragment of S
//           (head gid, tokens tig*2, tig*2+1), so no shuffle; A = V^T from the packed bytes (lane dims gid*16 .. +16)
// Dims are permuted consistently inside each product (a dot product does not care), so each lane reads contiguous
// bytes with 2-byte loads (every slot field offset is even, slot_size_aligned is even).
namespace {

__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(b0));
}

// two k8 products fused into one k16 instruction (sm_80+): (a0, a1, b0) then (a2, a3, b1), same accumulator
__device__ __forceinline__ void mma_k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  mma_m16n8k8(d, a0, a1, b0);
  mma_m16n8k8(d, a2, a3, b1);
#endif
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) { return h2u(__floats2half2_rn(lo, hi)); }

// N bytes (even, 2-byte aligned) -> little-endian words; one spare word so a bit field may straddle the last one
template <int N> struct Bytes { uint32_t w[(N + 3) / 4 + 1]; };

template <int N> __device__ __forceinline__ Bytes<N> ld_bytes(const uint8_t* p, bool ok) {
  Bytes<N> r;
#pragma unroll
  for (int i = 0; i < (N + 3) / 4 + 1; ++i) r.w[i] = 0;
  if (ok) {
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
#pragma unroll
    for (int i = 0; i < N / 2; ++i) r.w[i >> 1] |= (uint32_t)__ldg(q + i) << ((i & 1) * 16);
  }
  return r;
}

template <int W, int N> __device__ __forceinline__ uint32_t field(const Bytes<N>& b, int bit) {
  const int i = bit >> 5, sh = bit & 31;
  uint32_t v = b.w[i] >> sh;
  if (sh + W > 32) v |= b.w[i + 1] << (32 - sh);
  return v & ((1u << W) - 1);
}

__device__ __forceinline__ float ld_half_ok(const uint8_t* p, bool ok) {
  return ok ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p)))) : 0.f;
}

template <int MSE_BITS, int VQB, int WARPS, int NB, bool K16>
__global__ void __launch_bounds__(WARPS * 32) tq_stage1_gqa_mma(
    const float* __restrict__ q_rot, const uint8_t* __restrict__ kv, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ seq_lens, const float* __restrict__ centroids, float* __restrict__ mid_o,
    int64_t sqb, int64_t sqh, int64_t scb, int64_t scp, int64_t sch, int64_t sbt,
    int64_t smb, int64_t smh, int64_t sms,
    int block_size, int num_splits, int mse_bytes, int kps, int val_data_bytes, float scale, int nc) {
  constexpr int G = 8;                     // query heads per KV head (= the 8 real rows of the A operand)
  constexpr int TT = NB * 8;               // tokens per warp tile
  constexpr int KB = 32 * MSE_BITS / 8;    // key bytes per lane and token (32 dims)
  constexpr int VB = 16 * VQB / 8;         // value bytes per lane and token (16 dims)
  __shared__ __half2 pair[MSE_BITS == 4 ? 256 : 1];   // byte -> (centroid lo nibble, centroid hi nibble)
  __shared__ float sq2[MSE_BITS == 4 ? 256 : 1];      // byte -> c_lo^2 + c_hi^2 (fp32, for the norm correction)
  __shared__ float cent[1 << MSE_BITS];
  __shared__ float mo[WARPS > 1 ? WARPS : 1][WARPS > 1 ? G : 1][WARPS > 1 ? D : 1];
  __shared__ float mm[WARPS][G], ml[WARPS][G];

  const int b = blockIdx.x, h = blockIdx.y, sid = blockIdx.z, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
  const int seq_len = seq_lens[b];
  const int split_len = (seq_len + num_splits - 1) / num_splits;
  const int start = split_len * sid;
  const int end = min(start + split_len, seq_len);
  if (start >= end) return;   // uniform over the block

  if (tid < (1 << MSE_BITS)) cent[tid] = centroids[tid];
  __syncthreads();
  if (MSE_BITS == 4)
    for (int i = tid; i < 256; i += WARPS * 32) {
      const float lo = cent[i & 15], hi = cent[i >> 4];
      pair[i] = __floats2half2_rn(lo, hi);
      sq2[i] = lo * lo + hi * hi;
    }
  __syncthreads();

  // A = Q: row gid = head h*G + gid, k-step kk holds dims tig*32 + kk*2 + {0, 1}; rows 8..15 are zero (a1 = 0)
  uint32_t qa[16];
  {
    const float* qp = q_rot + b * sqb + (int64_t)(h * G + gid) * sqh + tig * 32;
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) qa[kk] = pack2(qp[kk * 2], qp[kk * 2 + 1]);
  }

  float m_run = -INFINITY, l_part = 0.f;   // head gid (replicated over its 4 lanes); l_part: this lane's tokens only
  float o[8][4];                            // O^T m-tile mt: rows = dims gid*16 + mt*2 (+1), cols = heads tig*2 (+1)
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;

  const int32_t* btb = bt + b * sbt;
  const uint8_t* kvh = kv + (int64_t)h * sch;
  for (int t0 = start + warp * TT; t0 < end; t0 += WARPS * TT) {
    // ---- issue every global load of the tile first
    Bytes<KB> kbytes[NB];
    Bytes<VB> vbytes[NB][2];
    float knorm[NB], vsc[NB][2], vz[NB][2];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int pk = t0 + nb * 8 + gid;    // K: token gid of this n-block
      const bool okk = pk < end;
      const int64_t blk = okk ? (int64_t)btb[pk / block_size] : 0;
      const uint8_t* sk = kvh + blk * scb + (int64_t)(pk % block_size) * scp;
      kbytes[nb] = ld_bytes<KB>(sk + tig * KB, okk);
      knorm[nb] = ld_half_ok(sk + mse_bytes, okk);
#pragma unroll
      for (int i = 0; i < 2; ++i) {         // V: tokens tig*2 + i, block number from the lane that loaded it as K
        const int tv = tig * 2 + i, pv = t0 + nb * 8 + tv;
        const bool okv = pv < end;
        const int64_t vblk = __shfl_sync(0xffffffffu, blk, tv * 4);
        const uint8_t* sv = kvh + vblk * scb + (int64_t)(pv % block_size) * scp + kps;
        vbytes[nb][i] = ld_bytes<VB>(sv + gid * VB, okv);
        vsc[nb][i] = ld_half_ok(sv + val_data_bytes, okv);
        vz[nb][i] = ld_half_ok(sv + val_data_bytes + 2, okv);
      }
    }

    // ---- scores
    float s[NB][2];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      uint32_t kb[16];
      float csq = 0.f;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        if (MSE_BITS == 4) {
          const uint32_t byte = field<8>(kbytes[nb], kk * 8);
          kb[kk] = h2u(pair[byte]);
          csq += sq2[byte];
        } else {
          const float c0 = cent[field<MSE_BITS>(kbytes[nb], kk * 2 * MSE_BITS)];
          const float c1 = cent[field<MSE_BITS>(kbytes[nb], (kk * 2 + 1) * MSE_BITS)];
          kb[kk] = pack2(c0, c1);
          csq += c0 * c0 + c1 * c1;
        }
      }
      csq += __shfl_xor_sync(0xffffffffu, csq, 1);
      csq += __shfl_xor_sync(0xffffffffu, csq, 2);
      const float kn = knorm[nb] * scale * (nc ? 1.f / sqrtf(csq + 1e-16f) : 1.f);   // token gid
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      if (K16) {
#pragma unroll
        for (int kk = 0; kk < 16; kk += 2) mma_k16(acc, qa[kk], 0u, qa[kk + 1], 0u, kb[kk], kb[kk + 1]);
      } else {
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) mma_m16n8k8(acc, qa[kk], 0u, kb[kk]);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {         // acc[i] = S[head gid][token tig*2 + i]
        const float kni = __shfl_sync(0xffffffffu, kn, (tig * 2 + i) * 4);
        s[nb][i] = t0 + nb * 8 + tig * 2 + i < end ? acc[i] * kni : -INFINITY;
      }
    }

    // ---- online softmax of head gid (a tile always holds >= 1 valid token, so m_new is finite)
    float mx = -INFINITY;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) mx = fmaxf(mx, fmaxf(s[nb][0], s[nb][1]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float m_new = fmaxf(m_run, mx);
    const float re = __expf(m_run - m_new);
    m_run = m_new;
    float p[NB][2], psum = 0.f;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 2; ++i) { p[nb][i] = __expf(s[nb][i] - m_new); psum += p[nb][i]; }
    l_part = l_part * re + psum;
    const float re0 = __shfl_sync(0xffffffffu, re, tig * 8), re1 = __shfl_sync(0xffffffffu, re, tig * 8 + 4);
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) { o[mt][0] *= re0; o[mt][1] *= re1; o[mt][2] *= re0; o[mt][3] *= re1; }

    // ---- O^T += V^T . P^T (K16: n-blocks nb, nb + 1 as the two k8 halves of one instruction)
    uint32_t pb[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) pb[nb] = pack2(p[nb][0], p[nb][1]);
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      uint32_t va[NB][2];   // [n-block][a0: dim gid*16 + mt*2, a1: + 1], tokens tig*2, tig*2 + 1
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        float v[2][2];   // [token i][dim j]
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            v[i][j] = (float)field<VQB>(vbytes[nb][i], (mt * 2 + j) * VQB) * vsc[nb][i] + vz[nb][i];
        va[nb][0] = pack2(v[0][0], v[1][0]);
        va[nb][1] = pack2(v[0][1], v[1][1]);
      }
      if (K16) {
#pragma unroll
        for (int nb = 0; nb < NB; nb += 2)
          mma_k16(o[mt], va[nb][0], va[nb][1], va[nb + 1][0], va[nb + 1][1], pb[nb], pb[nb + 1]);
      } else {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) mma_m16n8k8(o[mt], va[nb][0], va[nb][1], pb[nb]);
      }
    }
  }

  float l = l_part + __shfl_xor_sync(0xffffffffu, l_part, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);   // head gid
  float* out = mid_o + b * smb + (int64_t)h * G * smh + sid * sms;
  if (WARPS == 1) {
    const float l0 = __shfl_sync(0xffffffffu, l, tig * 8), l1 = __shfl_sync(0xffffffffu, l, tig * 8 + 4);
    const float i0 = 1.f / (l0 > 0.f ? l0 : 1.f), i1 = 1.f / (l1 > 0.f ? l1 : 1.f);
    float* o0 = out + (tig * 2) * smh + gid * 16;
    float* o1 = o0 + smh;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      o0[mt * 2] = o[mt][0] * i0; o1[mt * 2] = o[mt][1] * i1;
      o0[mt * 2 + 1] = o[mt][2] * i0; o1[mt * 2 + 1] = o[mt][3] * i1;
    }
    if (tig == 0) out[gid * smh + D] = m_run + logf(l > 0.f ? l : 1.f);
  } else {
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      const int d = gid * 16 + mt * 2;
      mo[warp][tig * 2][d] = o[mt][0]; mo[warp][tig * 2 + 1][d] = o[mt][1];
      mo[warp][tig * 2][d + 1] = o[mt][2]; mo[warp][tig * 2 + 1][d + 1] = o[mt][3];
    }
    if (tig == 0) { mm[warp][gid] = m_run; ml[warp][gid] = l; }
    __syncthreads();
    for (int i = tid; i < G * D; i += WARPS * 32) {
      const int g = i / D, d = i % D;
      float M = -INFINITY;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) M = fmaxf(M, mm[w][g]);
      float L = 0.f, O = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        const float e = __expf(mm[w][g] - M);   // a warp without tiles: m = -inf -> 0
        L += ml[w][g] * e;
        O += mo[w][g][d] * e;
      }
      L = L > 0.f ? L : 1.f;
      out[g * smh + d] = O / L;
      if (d == 0) out[g * smh + D] = M + logf(L);
    }
  }
}

template <int MSE_BITS, int VQB, int WARPS, int NB, bool K16>
cudaError_t launch_mma(const void* q, const void* kv, const void* bt, const void* sl, const void* cent, void* mid,
                       const int64_t* st, int B, int Hk, int S, int bs, int mse_bytes, int kps, int vdb, float scale,
                       int nc, cudaStream_t stream) {
  tq_stage1_gqa_mma<MSE_BITS, VQB, WARPS, NB, K16><<<dim3(B, Hk, S), WARPS * 32, 0, stream>>>(
      (const float*)q, (const uint8_t*)kv, (const int32_t*)bt, (const int32_t*)sl, (const float*)cent, (float*)mid,
      st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7], st[8], bs, S, mse_bytes, kps, vdb, scale, nc);
  return cudaGetLastError();
}

}  // namespace

// v2 entry: GQA group 8 only; warps in {1, 2, 4}, nb (8-token n-blocks per warp tile) in {2, 4};
// k16: 1 = m16n8k16 instructions (sm_80+; two k8 below that), 0 = m16n8k8
extern "C" int tq_decode_stage1_gqa_mma_cuda(const void* q_rot, const void* kv, const void* bt, const void* seq_lens,
                                             const void* centroids, void* mid_o, const int64_t* strides, int B,
                                             int Hq, int Hk, int S, int block_size, int mse_bits, int mse_bytes,
                                             int key_packed_size, int value_quant_bits, int val_data_bytes,
                                             int norm_correction, float scale, int warps, int nb, int k16,
                                             void* stream) {
  if (Hq != 8 * Hk) return cudaErrorInvalidValue;
  cudaStream_t s = (cudaStream_t)stream;
#define TQ_M(MB, VB, W, N)                                                                                        \
  if (mse_bits == MB && value_quant_bits == VB && warps == W && nb == N)                                          \
    return (k16 ? launch_mma<MB, VB, W, N, true> : launch_mma<MB, VB, W, N, false>)(q_rot, kv, bt, seq_lens, centroids, mid_o, strides, B, Hk, S, block_size,     \
                                    mse_bytes, key_packed_size, val_data_bytes, scale, norm_correction, s);
#define TQ_MW(MB, VB) TQ_M(MB, VB, 1, 2) TQ_M(MB, VB, 2, 2) TQ_M(MB, VB, 4, 2) \
                      TQ_M(MB, VB, 1, 4) TQ_M(MB, VB, 2, 4) TQ_M(MB, VB, 4, 4)
  TQ_MW(4, 4) TQ_MW(3, 4) TQ_MW(3, 3) TQ_MW(4, 3)
#undef TQ_MW
#undef TQ_M
  return cudaErrorInvalidValue;
}
