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
DEV float bf16f(u16 v) { return __uint_as_float(((u32)v) << 16); }
DEV uint4 ldcs_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV void stcs_u4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV uint4 ldcg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV void mma_tf32(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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


#define MEGA_SX_STRIDE 264

// Shared body for mhc_prefill_mega (WITH_POST=true) and mhc_prefill_li_mega (WITH_POST=false).
// Fuses mhc_post (in-place safe) + layer_input RMSNorm + TF32 hc_prenorm_gemm + sqrsum + 20-step Sinkhorn
// in a single pass at 1 CTA/SM (grid (T+15)/16, block 256). Reads mhc_det's exact packed RNE-TF32 fn
// layout [10 stages][48 ctas][2 kb][1280 B] directly (0 extra VRAM). Streaming ld.cs/st.cs on resid/xin
// keeps the 7.5 MiB active layer_input working set + 1.17 MiB fnp pinned in L2 (~93% BW SOL at T=8192).
template <bool WITH_POST>
DEV void mega_prefill_body(
    const float* __restrict__ comb_prev,
    const float* __restrict__ post_prev,
    const u16* __restrict__ resid_in,
    const u16* __restrict__ xin,
    const float* __restrict__ pre_mix_in,
    const u16* __restrict__ norm_w,
    const unsigned char* __restrict__ fnp,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    u16* __restrict__ resid_out,
    u16* __restrict__ layer_input,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float* __restrict__ pre_out,
    const int T,
    const float norm_eps,
    const float rms_eps,
    const float hc_pre_eps,
    const float sk_eps,
    const float post_mult,
    const int sk_repeat) {
  union {
    u16 x[4][16][MEGA_SX_STRIDE];  // 33,792 B
    float red[8][16][25];          // 12,800 B (reused after K loop)
  } __shared__ __align__(16) sm;

  __shared__ float s_a[16][16];
  __shared__ float s_c[16][4];
  __shared__ float s_pre[16][4];
  __shared__ float s_hc_scale[3];
  __shared__ float s_hc_base[24];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tok0 = blockIdx.x * 16;

  if constexpr (WITH_POST) {
    if (tid < 256) {
      const int r = tid >> 4;
      const int c = tid & 15;
      const int tok = tok0 + r;
      s_a[r][c] = (tok < T) ? comb_prev[(size_t)tok * 16 + c] : 0.f;
    }
    if (tid < 64) {
      const int r = tid >> 2;
      const int c = tid & 3;
      const int tok = tok0 + r;
      s_c[r][c] = (tok < T) ? post_prev[(size_t)tok * 4 + c] : 0.f;
    }
  }
  if (tid < 64) {
    const int r = tid >> 2;
    const int c = tid & 3;
    const int tok = tok0 + r;
    if (pre_mix_in != nullptr) {
      s_pre[r][c] = (tok < T) ? pre_mix_in[(size_t)tok * 4 + c] : 0.f;
    } else {
      s_pre[r][c] = (c == 0) ? 1.f : 0.f;
    }
  }
  if (tid < 24) s_hc_base[tid] = hc_base[tid];
  if (tid < 3) s_hc_scale[tid] = hc_scale[tid];
  __syncthreads();

  float a_w[2][4][4];
  float c_w[2][4];
  float pre_w[2][4];
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = 2 * warp + rr;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      pre_w[rr][i] = s_pre[r][i];
      if constexpr (WITH_POST) {
        c_w[rr][i] = s_c[r][i];
#pragma unroll
        for (int j = 0; j < 4; ++j) a_w[rr][i][j] = s_a[r][i * 4 + j];
      }
    }
  }

  const int g = lane >> 2;
  const int t = lane & 3;
  const int w_hc = warp >> 1;
  const int w_kh_base = (warp & 1) * 128;
  const bool r0_ok = (tok0 + g) < T;
  const bool r1_ok = (tok0 + g + 8) < T;

  float d[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float sqr0 = 0.f, sqr1 = 0.f;
  float li_sq[2] = {0.f, 0.f};

  for (int s = 0; s < 20; ++s) {
    const int h0 = s * 256;
    const int p = h0 + 8 * lane;

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int r = 2 * warp + rr;
      const int tok = tok0 + r;
      if (tok < T) {
        const u16* rp = resid_in + (size_t)tok * 4 * NORM_H + p;
        u32 xv[4][4];
        if constexpr (WITH_POST) {
          u16* ro = resid_out + (size_t)tok * 4 * NORM_H + p;
          const uint4 dv = ldcs_u4(xin + (size_t)tok * NORM_H + p);
          const u32 dw[4] = {dv.x, dv.y, dv.z, dv.w};
          uint4 bv4[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) bv4[i] = ldcs_u4(rp + i * NORM_H);
#pragma unroll
          for (int pair = 0; pair < 4; ++pair) {
            const float d0 = bf16_lo(dw[pair]), d1 = bf16_hi(dw[pair]);
            float b0[4], b1[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const u32 bw = (pair == 0) ? bv4[i].x : (pair == 1) ? bv4[i].y : (pair == 2) ? bv4[i].z : bv4[i].w;
              b0[i] = bf16_lo(bw);
              b1[i] = bf16_hi(bw);
            }
#pragma unroll
            for (int o = 0; o < 4; ++o) {
              float v0 = __fmaf_rn(c_w[rr][o], d0, __fmul_rn(a_w[rr][0][o], b0[0]));
              float v1 = __fmaf_rn(c_w[rr][o], d1, __fmul_rn(a_w[rr][0][o], b1[0]));
#pragma unroll
              for (int i = 1; i < 4; ++i) {
                v0 = __fmaf_rn(a_w[rr][i][o], b0[i], v0);
                v1 = __fmaf_rn(a_w[rr][i][o], b1[i], v1);
              }
              xv[o][pair] = bf16x2_rn(v0, v1);
            }
          }
#pragma unroll
          for (int o = 0; o < 4; ++o) {
            const uint4 out_u4 = make_uint4(xv[o][0], xv[o][1], xv[o][2], xv[o][3]);
            stcs_u4(ro + o * NORM_H, out_u4);
            *(uint4*)(&sm.x[o][r][8 * lane]) = out_u4;
          }
        } else {
#pragma unroll
          for (int o = 0; o < 4; ++o) {
            const uint4 bv = ldcs_u4(rp + o * NORM_H);
            *(uint4*)(&sm.x[o][r][8 * lane]) = bv;
            xv[o][0] = bv.x; xv[o][1] = bv.y; xv[o][2] = bv.z; xv[o][3] = bv.w;
          }
        }
        u32 ol_w[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
          for (int hc = 0; hc < 4; ++hc) {
            acc0 = __fmaf_rn(pre_w[rr][hc], bf16_lo(xv[hc][pair]), acc0);
            acc1 = __fmaf_rn(pre_w[rr][hc], bf16_hi(xv[hc][pair]), acc1);
          }
          const u32 rw = bf16x2_rn(acc0, acc1);
          ol_w[pair] = rw;
          const float f0 = bf16_lo(rw), f1 = bf16_hi(rw);
          li_sq[rr] = __fmaf_rn(f0, f0, li_sq[rr]);
          li_sq[rr] = __fmaf_rn(f1, f1, li_sq[rr]);
        }
        *(uint4*)(layer_input + (size_t)tok * NORM_H + p) = make_uint4(ol_w[0], ol_w[1], ol_w[2], ol_w[3]);
      }
    }
    __syncthreads();

    // TF32 hc_prenorm_gemm + sqrsum reading mhc_det's stage-major packed fn [10][48][2][1280].
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int idx = s * 4 + (warp & 1) * 2 + sub;
      const int split = w_hc * 4 + (idx / 20);
      const int kb = idx - (idx / 20) * 20;
      const int st = kb >> 1;
      const int j = kb & 1;
      uint4 h0_b[3], h1_b[3];
      uint2 lo_b[3];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        const int cta = split * 3 + nt;
        const unsigned char* blk = fnp + (size_t)((st * 48 + cta) * 2 + j) * 1280;
        h0_b[nt] = __ldg(reinterpret_cast<const uint4*>(blk + lane * 16));
        h1_b[nt] = __ldg(reinterpret_cast<const uint4*>(blk + 512 + lane * 16));
        lo_b[nt] = __ldg(reinterpret_cast<const uint2*>(blk + 1024 + lane * 8));
      }
      const u16* xr0 = &sm.x[w_hc][g][w_kh_base + sub * 64];
      const u16* xr1 = &sm.x[w_hc][g + 8][w_kh_base + sub * 64];
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k = ks * 8 + t;
        const float fa0 = r0_ok ? bf16f(xr0[k]) : 0.f;
        const float fa2 = r0_ok ? bf16f(xr0[k + 4]) : 0.f;
        const float fa1 = r1_ok ? bf16f(xr1[k]) : 0.f;
        const float fa3 = r1_ok ? bf16f(xr1[k + 4]) : 0.f;
        sqr0 = __fadd_rn(sqr0, __fmaf_rn(fa0, fa0, __fmul_rn(fa2, fa2)));
        sqr1 = __fadd_rn(sqr1, __fmaf_rn(fa1, fa1, __fmul_rn(fa3, fa3)));
        const u32 ua0 = __float_as_uint(fa0), ua1 = __float_as_uint(fa1);
        const u32 ua2 = __float_as_uint(fa2), ua3 = __float_as_uint(fa3);
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
          const u32 hw = (ks == 0) ? h0_b[nt].x : (ks == 1) ? h0_b[nt].y : (ks == 2) ? h0_b[nt].z : (ks == 3) ? h0_b[nt].w
                       : (ks == 4) ? h1_b[nt].x : (ks == 5) ? h1_b[nt].y : (ks == 6) ? h1_b[nt].z : h1_b[nt].w;
          const u32 nib = (ks < 4 ? lo_b[nt].x : lo_b[nt].y) >> (8 * (ks & 3));
          const u32 b0 = (hw << 16) | ((nib & 7u) << 13);
          const u32 b1 = (hw & 0xffff0000u) | (((nib >> 4) & 7u) << 13);
          mma_tf32(d[nt], ua0, ua1, ua2, ua3, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  sqr0 = __fadd_rn(sqr0, __shfl_xor_sync(0xffffffffu, sqr0, 2));
  sqr0 = __fadd_rn(sqr0, __shfl_xor_sync(0xffffffffu, sqr0, 1));
  sqr1 = __fadd_rn(sqr1, __shfl_xor_sync(0xffffffffu, sqr1, 2));
  sqr1 = __fadd_rn(sqr1, __shfl_xor_sync(0xffffffffu, sqr1, 1));

#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    sm.red[warp][g][nt * 8 + 2 * t] = d[nt][0];
    sm.red[warp][g][nt * 8 + 2 * t + 1] = d[nt][1];
    sm.red[warp][g + 8][nt * 8 + 2 * t] = d[nt][2];
    sm.red[warp][g + 8][nt * 8 + 2 * t + 1] = d[nt][3];
  }
  if (t == 0) {
    sm.red[warp][g][24] = sqr0;
    sm.red[warp][g + 8][24] = sqr1;
  }
  __syncthreads();

  const float sc0 = s_hc_scale[0], sc1 = s_hc_scale[1], sc2 = s_hc_scale[2];
  const float bpre = s_hc_base[lane & 3];
  const float bpost = s_hc_base[4 + (lane & 3)];
  const float bsk = s_hc_base[(lane & 15) + 8];
  const int j = lane % 24;

#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = 2 * warp + rr;
    const int tok = tok0 + r;
    if (tok < T) {
      float sq_tot = 0.f;
      float mix = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        sq_tot = __fadd_rn(sq_tot, sm.red[w][r][24]);
        mix = __fadd_rn(mix, sm.red[w][r][j]);
      }
      const float rms = rsqrtf(__fadd_rn(__fdiv_rn(sq_tot, (float)(4 * NORM_H)), rms_eps));
      mix = __fmul_rn(mix, rms);
      const float m_pre = __shfl_sync(0xffffffffu, mix, lane & 3);
      const float m_post = __shfl_sync(0xffffffffu, mix, 4 + (lane & 3));
      const float m_sk = __shfl_sync(0xffffffffu, mix, 8 + (lane & 15));
      if (lane < 4) {
        const float e0 = expf(__fsub_rn(0.f, __fmaf_rn(m_pre, sc0, bpre)));
        pre_out[(size_t)tok * 4 + lane] = __fadd_rn(__fdiv_rn(1.f, __fadd_rn(1.f, e0)), hc_pre_eps);
        const float e1 = expf(__fsub_rn(0.f, __fmaf_rn(m_post, sc1, bpost)));
        post_out[(size_t)tok * 4 + lane] = __fmul_rn(__fdiv_rn(1.f, __fadd_rn(1.f, e1)), post_mult);
      }
      float cm = __fmaf_rn(m_sk, sc2, bsk);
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
      if (lane < 16) comb_out[(size_t)tok * 16 + lane] = cm;

      float y = li_sq[rr];
      y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 16));
      y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 8));
      y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 4));
      y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 2));
      y = __fadd_rn(y, __shfl_xor_sync(0xffffffffu, y, 1));
      const float rinv = rsqrtf(__fadd_rn(__fdiv_rn(y, (float)NORM_H), norm_eps));
      u16* lo = layer_input + (size_t)tok * NORM_H;
      for (int s = 0; s < 20; ++s) {
        const int p = s * 256 + 8 * lane;
        const uint4 rv = *(const uint4*)(lo + p);
        const uint4 wv = ldcg_u4(norm_w + p);
        const u32 rw[4] = {rv.x, rv.y, rv.z, rv.w};
        const u32 ww[4] = {wv.x, wv.y, wv.z, wv.w};
        u32 ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float o0 = __fmul_rn(__fmul_rn(bf16_lo(rw[k]), rinv), bf16_lo(ww[k]));
          const float o1 = __fmul_rn(__fmul_rn(bf16_hi(rw[k]), rinv), bf16_hi(ww[k]));
          ow[k] = bf16x2_rn(o0, o1);
        }
        stcs_u4(lo + p, make_uint4(ow[0], ow[1], ow[2], ow[3]));
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 1)
mhc_prefill_mega(
    const float* __restrict__ comb_prev, const float* __restrict__ post_prev,
    const u16* __restrict__ resid_in, const u16* __restrict__ xin,
    const float* __restrict__ pre_mix_in, const u16* __restrict__ norm_w,
    const unsigned char* __restrict__ fnp, const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base, u16* __restrict__ resid_out,
    u16* __restrict__ layer_input, float* __restrict__ post_out,
    float* __restrict__ comb_out, float* __restrict__ pre_out,
    const int T, const float norm_eps, const float rms_eps,
    const float hc_pre_eps, const float sk_eps, const float post_mult, const int sk_repeat) {
  mega_prefill_body<true>(
      comb_prev, post_prev, resid_in, xin, pre_mix_in, norm_w, fnp, hc_scale, hc_base,
      resid_out, layer_input, post_out, comb_out, pre_out, T, norm_eps, rms_eps,
      hc_pre_eps, sk_eps, post_mult, sk_repeat);
}

extern "C" __global__ void __launch_bounds__(256, 1)
mhc_prefill_li_mega(
    const u16* __restrict__ resid_in, const float* __restrict__ pre_mix_in,
    const u16* __restrict__ norm_w, const unsigned char* __restrict__ fnp,
    const float* __restrict__ hc_scale, const float* __restrict__ hc_base,
    u16* __restrict__ layer_input, float* __restrict__ post_out,
    float* __restrict__ comb_out, float* __restrict__ pre_out,
    const int T, const float norm_eps, const float rms_eps,
    const float hc_pre_eps, const float sk_eps, const float post_mult, const int sk_repeat) {
  mega_prefill_body<false>(
      nullptr, nullptr, resid_in, nullptr, pre_mix_in, norm_w, fnp, hc_scale, hc_base,
      nullptr, layer_input, post_out, comb_out, pre_out, T, norm_eps, rms_eps,
      hc_pre_eps, sk_eps, post_mult, sk_repeat);
}
