// Prefill mHC fused kernels (DSV41_MHC_PREFILL_FUSED=1): bitwise replica of
// mhc_post_tilelang + mhc_pre_delayed_tilelang's layer_input & coefficient stages.
//
// In prefill (T > 24), stock vLLM streams residual [T, 4, 5120] bf16 (335.5 MB at T=8192)
// through three separate kernels per sublayer:
//   1. mhc_post_tilelang (read residual_prev 335 MB + x 84 MB, write residual 335 MB)
//   2. tf32_hc_prenorm_gemm (read residual 335 MB -> mixes, sqrsum)
//   3. MHC_PRE_NORM_KERNEL / TileLang (read residual 335 MB -> layer_input 84 MB + coefs)
//
// mhc_prefill_post_li fuses (1) and the layer_input half of (3) into one CTA per token
// (256 threads, 10.3 KiB smem), saving the entire 335.5 MB residual read of (3) per sublayer.
// mhc_prefill_coef computes the coefficients (sigmoids + 20-step Sinkhorn) for any n_splits
// using 1 warp per token (~15 us), eliminating TileLang mhc_pre_big_fuse_with_norm in prefill.
// All arithmetic (FMA order, bf16x2 RNE rounding, TileLang sumsq order, Sinkhorn butterflies)
// is identical to mhc_det.cu, so every output bit matches stock.

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define DEV __device__ __forceinline__
#define NORM_H 5120

DEV u32 bf16x2_rn(float lo, float hi) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV float bf16_lo(u32 w) { return __uint_as_float(w << 16); }
DEV float bf16_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
DEV uint2 ldcg_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

DEV float rowsum4(float v) {
  const float a1 = __shfl_xor_sync(0xffffffffu, v, 1);
  const float a2 = __shfl_xor_sync(0xffffffffu, v, 2);
  const float a3 = __shfl_xor_sync(0xffffffffu, v, 3);
  return __fadd_rn(__fadd_rn(v, a2), __fadd_rn(a1, a3));
}
DEV float colsum4(float v) {
  const float a4 = __shfl_xor_sync(0xffffffffu, v, 4);
  const float a8 = __shfl_xor_sync(0xffffffffu, v, 8);
  const float a12 = __shfl_xor_sync(0xffffffffu, v, 12);
  return __fadd_rn(__fadd_rn(v, a8), __fadd_rn(a4, a12));
}

// Fused mhc_post + layer_input RMSNorm: grid (T,), block (256,).
// Inputs: comb_prev [T, 4, 4] f32, post_prev [T, 4] f32, resid_prev [T, 4, 5120] bf16,
//         xin [T, 5120] bf16, pre_mix_in [T, 4] f32 (or nullptr), norm_w [5120] bf16.
// Outputs: resid_out [T, 4, 5120] bf16, layer_input [T, 5120] bf16.
extern "C" __global__ void __launch_bounds__(256, 3)
    mhc_prefill_post_li(const float* __restrict__ comb_prev, const float* __restrict__ post_prev,
                        const u16* __restrict__ resid_prev, const u16* __restrict__ xin,
                        const float* __restrict__ pre_mix_in, const u16* __restrict__ norm_w,
                        u16* __restrict__ resid_out, u16* __restrict__ layer_input,
                        const float norm_eps) {
  __shared__ __align__(16) u16 rounded_s[NORM_H];
  __shared__ float part_s[64];
  __shared__ float rsqrt_s;

  const int tok = blockIdx.x;
  const int lt = threadIdx.x;

  // Load per-token mixing matrices and norm weights.
  const float4 a0 = *(const float4*)(comb_prev + (size_t)tok * 16 + 0);
  const float4 a1 = *(const float4*)(comb_prev + (size_t)tok * 16 + 4);
  const float4 a2 = *(const float4*)(comb_prev + (size_t)tok * 16 + 8);
  const float4 a3 = *(const float4*)(comb_prev + (size_t)tok * 16 + 12);
  const float4 cc = *(const float4*)(post_prev + (size_t)tok * 4);
  const float a[4][4] = {{a0.x, a0.y, a0.z, a0.w}, {a1.x, a1.y, a1.z, a1.w},
                         {a2.x, a2.y, a2.z, a2.w}, {a3.x, a3.y, a3.z, a3.w}};
  const float c[4] = {cc.x, cc.y, cc.z, cc.w};

  float pre[4] = {1.f, 0.f, 0.f, 0.f};
  if (pre_mix_in != nullptr) {
    const float4 pm = *(const float4*)(pre_mix_in + (size_t)tok * 4);
    pre[0] = pm.x; pre[1] = pm.y; pre[2] = pm.z; pre[3] = pm.w;
  }

  uint2 wv[5];
#pragma unroll
  for (int q = 0; q < 5; ++q) wv[q] = ldcg_u2(norm_w + 4 * (lt + 256 * q));

  const u16* rp = resid_prev + (size_t)tok * 4 * NORM_H;
  const u16* xp = xin + (size_t)tok * NORM_H;
  u16* ro = resid_out + (size_t)tok * 4 * NORM_H;

#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int p = 4 * (lt + 256 * q);
    const uint2 dv = *(const uint2*)(xp + p);
    const float d[4] = {bf16_lo(dv.x), bf16_hi(dv.x), bf16_lo(dv.y), bf16_hi(dv.y)};
    float b[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint2 bv = *(const uint2*)(rp + i * NORM_H + p);
      b[i][0] = bf16_lo(bv.x);
      b[i][1] = bf16_hi(bv.x);
      b[i][2] = bf16_lo(bv.y);
      b[i][3] = bf16_hi(bv.y);
    }
    uint2 xv[4];
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float acc = __fmaf_rn(c[o], d[e], __fmul_rn(a[0][o], b[0][e]));
#pragma unroll
        for (int i = 1; i < 4; ++i) acc = __fmaf_rn(a[i][o], b[i][e], acc);
        v[e] = acc;
      }
      const uint2 out_u2 = make_uint2(bf16x2_rn(v[0], v[1]), bf16x2_rn(v[2], v[3]));
      *(uint2*)(ro + o * NORM_H + p) = out_u2;
      xv[o] = out_u2;
    }
    float ol[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float acc = 0.f;
#pragma unroll
      for (int hc = 0; hc < 4; ++hc) {
        const u32 w = (e < 2) ? xv[hc].x : xv[hc].y;
        acc = __fmaf_rn(pre[hc], (e & 1) ? bf16_hi(w) : bf16_lo(w), acc);
      }
      ol[e] = acc;
    }
    *(uint2*)(rounded_s + p) = make_uint2(bf16x2_rn(ol[0], ol[1]), bf16x2_rn(ol[2], ol[3]));
  }
  __syncthreads();

  if (lt < 64) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int hb = 0; hb < 5; ++hb) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint4 v = *(const uint4*)(rounded_s + hb * 1024 + half * 512 + lt * 8);
        const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float f = (e & 1) ? bf16_hi(w[e >> 1]) : bf16_lo(w[e >> 1]);
          acc[half * 8 + e] = __fmaf_rn(f, f, acc[half * 8 + e]);
        }
      }
    }
    float sq = 0.f;
#pragma unroll
    for (int rv = 0; rv < 16; ++rv) sq = __fadd_rn(sq, acc[(rv & 1) * 8 + (rv >> 1)]);
    part_s[lt] = sq;
  }
  __syncthreads();

  if (lt < 32) {
    float y = __fadd_rn(part_s[lt], part_s[lt + 32]);
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 16));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 8));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 4));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 2));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 1));
    if (lt == 0) rsqrt_s = rsqrtf(__fadd_rn(__fdiv_rn(y, (float)NORM_H), norm_eps));
  }
  __syncthreads();

  const float r = rsqrt_s;
  u16* lo = layer_input + (size_t)tok * NORM_H;
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int p = 4 * (lt + 256 * q);
    const uint2 rv = *(const uint2*)(rounded_s + p);
    const float o0 = __fmul_rn(__fmul_rn(bf16_lo(rv.x), r), bf16_lo(wv[q].x));
    const float o1 = __fmul_rn(__fmul_rn(bf16_hi(rv.x), r), bf16_hi(wv[q].x));
    const float o2 = __fmul_rn(__fmul_rn(bf16_lo(rv.y), r), bf16_lo(wv[q].y));
    const float o3 = __fmul_rn(__fmul_rn(bf16_hi(rv.y), r), bf16_hi(wv[q].y));
    *(uint2*)(lo + p) = make_uint2(bf16x2_rn(o0, o1), bf16x2_rn(o2, o3));
  }
}

// Coefficient reduction + Sinkhorn for any n_splits: grid (T,), block (32,).
extern "C" __global__ void __launch_bounds__(32)
    mhc_prefill_coef(const float* __restrict__ mixes_p, const float* __restrict__ sqr_p,
                     const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
                     float* __restrict__ post_mix, float* __restrict__ comb_mix,
                     float* __restrict__ pre_mix_out, const int T, const int n_splits,
                     const float rms_numel, const float rms_eps, const float hc_pre_eps,
                     const float sk_eps, const float post_mult, const int sk_repeat) {
  __shared__ float mixes_s[24];
  const int tok = blockIdx.x;
  const int lane = threadIdx.x;

  const float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
  const float bpre = hc_base[lane & 3], bpost = hc_base[4 + (lane & 3)];
  const float bsk = hc_base[(lane & 15) + 8];

  float rms = 0.f;
  for (int s = 0; s < n_splits; ++s) rms = __fadd_rn(rms, sqr_p[(size_t)s * T + tok]);
  rms = rsqrtf(__fadd_rn(__fdiv_rn(rms, rms_numel), rms_eps));
  const int j = lane % 24;
  float mix = 0.f;
  for (int s = 0; s < n_splits; ++s) mix = __fadd_rn(mix, mixes_p[((size_t)s * T + tok) * 24 + j]);
  mix = __fmul_rn(mix, rms);
  if (lane < 24) mixes_s[lane] = mix;
  __syncwarp();

  if (lane < 4) {
    const float e0 = expf(__fsub_rn(0.f, __fmaf_rn(mixes_s[lane], s0, bpre)));
    pre_mix_out[(size_t)tok * 4 + lane] = __fadd_rn(__fdiv_rn(1.f, __fadd_rn(1.f, e0)), hc_pre_eps);
    const float e1 = expf(__fsub_rn(0.f, __fmaf_rn(mixes_s[lane + 4], s1, bpost)));
    post_mix[(size_t)tok * 4 + lane] = __fmul_rn(__fdiv_rn(1.f, __fadd_rn(1.f, e1)), post_mult);
  }
  const int c = (lane & 15) + 8;
  float cm = __fmaf_rn(mixes_s[c], s2, bsk);
  float rmax = fmaxf(-__int_as_float(0x7f800000), cm);
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
  cm = expf(__fsub_rn(cm, rmax));
  cm = __fadd_rn(__fdiv_rn(cm, rowsum4(__fadd_rn(0.f, cm))), sk_eps);
  cm = __fdiv_rn(cm, __fadd_rn(colsum4(__fadd_rn(0.f, cm)), sk_eps));
  for (int it = 0; it < sk_repeat - 1; ++it) {
    cm = __fdiv_rn(cm, __fadd_rn(rowsum4(__fadd_rn(0.f, cm)), sk_eps));
    cm = __fdiv_rn(cm, __fadd_rn(colsum4(__fadd_rn(0.f, cm)), sk_eps));
  }
  if (lane < 16) comb_mix[(size_t)tok * 16 + lane] = cm;
}

// Standalone mhc_post (for Engram layers 1 & 14 and final aux/output post): grid (T,), block (256,).
extern "C" __global__ void __launch_bounds__(256, 3)
    mhc_prefill_post_only(const float* __restrict__ comb_prev, const float* __restrict__ post_prev,
                          const u16* __restrict__ resid_prev, const u16* __restrict__ xin,
                          u16* __restrict__ resid_out) {
  const int tok = blockIdx.x;
  const int lt = threadIdx.x;

  const float4 a0 = *(const float4*)(comb_prev + (size_t)tok * 16 + 0);
  const float4 a1 = *(const float4*)(comb_prev + (size_t)tok * 16 + 4);
  const float4 a2 = *(const float4*)(comb_prev + (size_t)tok * 16 + 8);
  const float4 a3 = *(const float4*)(comb_prev + (size_t)tok * 16 + 12);
  const float4 cc = *(const float4*)(post_prev + (size_t)tok * 4);
  const float a[4][4] = {{a0.x, a0.y, a0.z, a0.w}, {a1.x, a1.y, a1.z, a1.w},
                         {a2.x, a2.y, a2.z, a2.w}, {a3.x, a3.y, a3.z, a3.w}};
  const float c[4] = {cc.x, cc.y, cc.z, cc.w};

  const u16* rp = resid_prev + (size_t)tok * 4 * NORM_H;
  const u16* xp = xin + (size_t)tok * NORM_H;
  u16* ro = resid_out + (size_t)tok * 4 * NORM_H;

#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int p = 4 * (lt + 256 * q);
    const uint2 dv = *(const uint2*)(xp + p);
    const float d[4] = {bf16_lo(dv.x), bf16_hi(dv.x), bf16_lo(dv.y), bf16_hi(dv.y)};
    float b[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint2 bv = *(const uint2*)(rp + i * NORM_H + p);
      b[i][0] = bf16_lo(bv.x);
      b[i][1] = bf16_hi(bv.x);
      b[i][2] = bf16_lo(bv.y);
      b[i][3] = bf16_hi(bv.y);
    }
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float acc = __fmaf_rn(c[o], d[e], __fmul_rn(a[0][o], b[0][e]));
#pragma unroll
        for (int i = 1; i < 4; ++i) acc = __fmaf_rn(a[i][o], b[i][e], acc);
        v[e] = acc;
      }
      *(uint2*)(ro + o * NORM_H + p) = make_uint2(bf16x2_rn(v[0], v[1]), bf16x2_rn(v[2], v[3]));
    }
  }
}

// Standalone layer_input RMSNorm half of mhc_pre_delayed (for Layer 0 and Engram layers 1 & 14):
// grid (T,), block (256,). Eliminates all remaining TileLang mhc_pre_big_fuse_with_norm JIT in prefill.
extern "C" __global__ void __launch_bounds__(256, 3)
    mhc_prefill_li_only(const u16* __restrict__ resid_in, const float* __restrict__ pre_mix_in,
                        const u16* __restrict__ norm_w, u16* __restrict__ layer_input,
                        const float norm_eps) {
  __shared__ __align__(16) u16 rounded_s[NORM_H];
  __shared__ float part_s[64];
  __shared__ float rsqrt_s;

  const int tok = blockIdx.x;
  const int lt = threadIdx.x;

  float pre[4] = {1.f, 0.f, 0.f, 0.f};
  if (pre_mix_in != nullptr) {
    const float4 pm = *(const float4*)(pre_mix_in + (size_t)tok * 4);
    pre[0] = pm.x; pre[1] = pm.y; pre[2] = pm.z; pre[3] = pm.w;
  }

  uint2 wv[5];
#pragma unroll
  for (int q = 0; q < 5; ++q) wv[q] = ldcg_u2(norm_w + 4 * (lt + 256 * q));

  const u16* ri = resid_in + (size_t)tok * 4 * NORM_H;
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int p = 4 * (lt + 256 * q);
    uint2 xv[4];
#pragma unroll
    for (int hc = 0; hc < 4; ++hc) xv[hc] = *(const uint2*)(ri + hc * NORM_H + p);
    float ol[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float acc = 0.f;
#pragma unroll
      for (int hc = 0; hc < 4; ++hc) {
        const u32 w = (e < 2) ? xv[hc].x : xv[hc].y;
        acc = __fmaf_rn(pre[hc], (e & 1) ? bf16_hi(w) : bf16_lo(w), acc);
      }
      ol[e] = acc;
    }
    *(uint2*)(rounded_s + p) = make_uint2(bf16x2_rn(ol[0], ol[1]), bf16x2_rn(ol[2], ol[3]));
  }
  __syncthreads();

  if (lt < 64) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int hb = 0; hb < 5; ++hb) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint4 v = *(const uint4*)(rounded_s + hb * 1024 + half * 512 + lt * 8);
        const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float f = (e & 1) ? bf16_hi(w[e >> 1]) : bf16_lo(w[e >> 1]);
          acc[half * 8 + e] = __fmaf_rn(f, f, acc[half * 8 + e]);
        }
      }
    }
    float sq = 0.f;
#pragma unroll
    for (int rv = 0; rv < 16; ++rv) sq = __fadd_rn(sq, acc[(rv & 1) * 8 + (rv >> 1)]);
    part_s[lt] = sq;
  }
  __syncthreads();

  if (lt < 32) {
    float y = __fadd_rn(part_s[lt], part_s[lt + 32]);
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 16));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 8));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 4));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 2));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 1));
    if (lt == 0) rsqrt_s = rsqrtf(__fadd_rn(__fdiv_rn(y, (float)NORM_H), norm_eps));
  }
  __syncthreads();

  const float r = rsqrt_s;
  u16* lo = layer_input + (size_t)tok * NORM_H;
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int p = 4 * (lt + 256 * q);
    const uint2 rv = *(const uint2*)(rounded_s + p);
    const float o0 = __fmul_rn(__fmul_rn(bf16_lo(rv.x), r), bf16_lo(wv[q].x));
    const float o1 = __fmul_rn(__fmul_rn(bf16_hi(rv.x), r), bf16_hi(wv[q].x));
    const float o2 = __fmul_rn(__fmul_rn(bf16_lo(rv.y), r), bf16_lo(wv[q].y));
    const float o3 = __fmul_rn(__fmul_rn(bf16_hi(rv.y), r), bf16_hi(wv[q].y));
    *(uint2*)(lo + p) = make_uint2(bf16x2_rn(o0, o1), bf16x2_rn(o2, o3));
  }
}
