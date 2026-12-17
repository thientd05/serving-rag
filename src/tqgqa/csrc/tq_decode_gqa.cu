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
