// Blackwell sm_121a zero-padding fused MXFP4 MoE GEMV for DSpark draft layers.
// Reads DeepGemmFP4Experts weights (w13, w13_sf, w2, w2_sf) directly in-place
// with 0 MiB weight duplication and zero 64/128-row DeepGEMM padding waste.
//
// Pipeline per layer (all CUDA-graph capturable, zero host syncs):
//   1. group_pairs_kernel: groups M*topk (token, expert) pairs by unique expert.
//   2. quant_x_and_zero_out_kernel: normalizes bf16 x[M, H] per 32-element block
//      into half x_f16[M, H] (|x_f16| <= 256, preventing FP16 dot overflow) +
//      fp32 x_s[M, H/32], and zeroes fp32 out_fp32[M, H].
//   3. fc1_swiglu_kernel: streams w13 + w13_sf for ONLY active unique experts,
//      computes gate & up with native Blackwell e2m1x2->f16x2 conversion and
//      hfma2, fuses clamped SwiGLU + bf16 rounding + 32-block normalization
//      directly into inter_f16[M*topk, I] + inter_s[M*topk, I/32].
//   4. fc2_reduce_kernel: streams w2 + w2_sf for ONLY active unique experts
//      (4-lane sub-warps, exact K=1152=9*4*32 with 100% lane utilization),
//      multiplies by router topk_w, and atomicAdds into L2-resident out_fp32.
//   5. cast_fp32_to_bf16_kernel: vectorized float2 -> bfloat162 into output.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kMaxExperts = 512;
constexpr int kMaxPairs = 256;
constexpr int kFc1Chunk = 2;   // 97-99% of active experts at M<=20 have cnt<=2
constexpr int kFc2Chunk = 4;   // 4 * 2.45 KB = 9.8 KB smem -> high occupancy

__device__ __forceinline__ float ue8m0_to_f32(uint32_t u8) {
    // IEEE 754 e8m0fnu: 1..254 -> 2^(u8 - 127); 0 -> 2^-127 (0x00400000 subnormal).
    uint32_t bits = u8 ? (u8 << 23) : 0x00400000u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ __half2 cvt_e2m1x2(uint32_t byte_val) {
    __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return __half2(raw);
}

// Compute dot(32 x e2m1 weights in uint4, 32 x half in 4 uint4s) -> float.
__device__ __forceinline__ float dot32_fp4_f16(
    const uint4 w_vec,
    const uint4 x0,
    const uint4 x1,
    const uint4 x2,
    const uint4 x3
) {
    __half2 acc0 = __float2half2_rn(0.0f);
    __half2 acc1 = __float2half2_rn(0.0f);

    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
    const __half2* h2 = reinterpret_cast<const __half2*>(&x2);
    const __half2* h3 = reinterpret_cast<const __half2*>(&x3);

    uint32_t w = w_vec.x;
    acc0 = __hfma2(cvt_e2m1x2(w & 0xFFu), h0[0], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 8) & 0xFFu), h0[1], acc1);
    acc0 = __hfma2(cvt_e2m1x2((w >> 16) & 0xFFu), h0[2], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 24) & 0xFFu), h0[3], acc1);

    w = w_vec.y;
    acc0 = __hfma2(cvt_e2m1x2(w & 0xFFu), h1[0], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 8) & 0xFFu), h1[1], acc1);
    acc0 = __hfma2(cvt_e2m1x2((w >> 16) & 0xFFu), h1[2], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 24) & 0xFFu), h1[3], acc1);

    w = w_vec.z;
    acc0 = __hfma2(cvt_e2m1x2(w & 0xFFu), h2[0], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 8) & 0xFFu), h2[1], acc1);
    acc0 = __hfma2(cvt_e2m1x2((w >> 16) & 0xFFu), h2[2], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 24) & 0xFFu), h2[3], acc1);

    w = w_vec.w;
    acc0 = __hfma2(cvt_e2m1x2(w & 0xFFu), h3[0], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 8) & 0xFFu), h3[1], acc1);
    acc0 = __hfma2(cvt_e2m1x2((w >> 16) & 0xFFu), h3[2], acc0);
    acc1 = __hfma2(cvt_e2m1x2((w >> 24) & 0xFFu), h3[3], acc1);

    __half2 sum = __hadd2(acc0, acc1);
    return __low2float(sum) + __high2float(sum);
}

// Kernel 1: Group (token, expert) pairs by unique active expert (single CTA, ~2 us).
__global__ void group_pairs_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ uniq_e,
    int32_t* __restrict__ e_start,
    int32_t* __restrict__ pair_tok,
    float* __restrict__ pair_w,
    int32_t* __restrict__ num_uniq_out,
    int M,
    int top_k,
    int E
) {
    __shared__ int32_t counts[kMaxExperts];
    __shared__ int32_t write_pos[kMaxExperts];

    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) {
        counts[e] = 0;
    }
    __syncthreads();

    int total_pairs = M * top_k;
    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int e = topk_ids[p];
        if (e >= 0 && e < E) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    // Compact non-zero experts and compute prefix sums (E <= 512 -> < 0.5 us on thread 0).
    if (tid == 0) {
        int u = 0;
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            int c = counts[e];
            if (c > 0) {
                uniq_e[u] = e;
                e_start[u] = acc;
                write_pos[e] = acc;
                acc += c;
                ++u;
            }
        }
        e_start[u] = acc;
        num_uniq_out[0] = u;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += blockDim.x) {
        int e = topk_ids[p];
        if (e >= 0 && e < E) {
            int dst = atomicAdd(&write_pos[e], 1);
            pair_tok[dst] = p / top_k;
            pair_w[dst] = topk_weights[p];
        }
    }
}

// Kernel 2: Quantize bf16 x[M, H] per 32-element block into half x_f16[M, H] +
// fp32 x_s[M, H/32] (|x_f16| <= 256.0), and zero out_fp32[M, H].
__global__ void quant_x_and_zero_out_kernel(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ x_f16,
    float* __restrict__ x_s,
    float* __restrict__ out_fp32,
    int M,
    int H
) {
    int k_blocks = H >> 5;
    int total_warps = M * k_blocks;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= total_warps) return;

    int t = warp_global / k_blocks;
    int b = warp_global - t * k_blocks;
    int idx = t * H + (b << 5) + lane;

    float v = __bfloat162float(x[idx]);
    out_fp32[idx] = 0.0f;

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    float inv_s = (amax > 0.0f) ? (256.0f / amax) : 0.0f;
    float s = (amax > 0.0f) ? (amax * (1.0f / 256.0f)) : 1.0f;
    x_f16[idx] = __float2half(v * inv_s);
    if (lane == 0) {
        x_s[t * k_blocks + b] = s;
    }
}

// Kernel 3: Fused FC1 (gate + up) + clamped SwiGLU + 32-block normalization for inter.
// Grid: (I / 32, max_uniq), Block: 256 (8 warps).
// Assumes H % 128 == 0, H <= 8192 (k_steps <= 8), I % 32 == 0.
template <int kH>
__global__ void __launch_bounds__(256, 3) fc1_swiglu_kernel(
    const __half* __restrict__ x_f16,
    const float* __restrict__ x_s,
    const uint8_t* __restrict__ w13,
    const int32_t* __restrict__ w13_sf,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ e_start,
    const int32_t* __restrict__ pair_tok,
    const int32_t* __restrict__ num_uniq_ptr,
    __half* __restrict__ inter_f16,
    float* __restrict__ inter_s,
    int I,
    int64_t sf_se,
    int64_t sf_sn,
    int64_t sf_sk,
    float clamp_limit
) {
    constexpr int kBlocks = kH / 32;      // 160 for H=5120
    constexpr int kSteps = kBlocks / 32;  // 5 for H=5120 (exact!)
    constexpr int kPacks = kBlocks / 4;   // 40 for H=5120
    static_assert(kH % 1024 == 0, "kH must be multiple of 1024");

    int u = blockIdx.y;
    if (u >= num_uniq_ptr[0]) return;

    int e = uniq_e[u];
    int p0 = e_start[u];
    int p1 = e_start[u + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;

    int cta_n = blockIdx.x;
    int n_base = cta_n << 5;  // 32 output rows per CTA
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    // Bank-conflict-free SMEM layout for x_f16: [chunk][k_step][4][32] uint4.
    // Total SMEM for kH=5120, kFc1Chunk=2:
    //   x_smem: 2 * 5 * 4 * 32 * 16 = 20,480 B
    //   xs_smem: 2 * 160 * 4        =  1,280 B
    //   sf_smem: 64 * 40 * 4        = 10,240 B
    //   y_smem:  2 * 32 * 4         =    256 B
    //   TOTAL                       = 32,256 B -> 3 CTAs/SM (96.7 KB <= 101 KB)!
    __shared__ uint4 x_smem[kFc1Chunk][kSteps][4][32];
    __shared__ float xs_smem[kFc1Chunk][kBlocks];
    __shared__ uint32_t sf_smem[64][kPacks];
    __shared__ float y_smem[kFc1Chunk][32];

    // Cooperatively load w13_sf for gate (rows 0..31) and up (rows 32..63).
    // sf_sn == 1 so adjacent lanes read consecutive int32 -> 100% 128B coalesced.
    const int32_t* sf_e = w13_sf + static_cast<int64_t>(e) * sf_se;
    constexpr int kTotalSf = 64 * kPacks;
    for (int idx = tid; idx < kTotalSf; idx += 256) {
        int r32 = idx & 31;
        int pack_gu = idx >> 5;  // 0 .. 2*kPacks - 1
        int gu = (pack_gu >= kPacks) ? 1 : 0;
        int kp = gu ? (pack_gu - kPacks) : pack_gu;
        int row = n_base + gu * I + r32;
        uint32_t val = static_cast<uint32_t>(
            sf_e[static_cast<int64_t>(kp) * sf_sk + static_cast<int64_t>(row) * sf_sn]);
        sf_smem[gu * 32 + r32][kp] = val;
    }

    const int64_t w_row_bytes = kH >> 1;  // 2560 B
    const uint4* w_e = reinterpret_cast<const uint4*>(
        w13 + static_cast<int64_t>(e) * (2 * I) * w_row_bytes);
    constexpr int kRowU4 = kH / 32;       // 160 uint4s per row
    const int n_blocks_I = I >> 5;

    for (int c0 = 0; c0 < cnt; c0 += kFc1Chunk) {
        int c_len = cnt - c0;
        if (c_len > kFc1Chunk) c_len = kFc1Chunk;

        // Cooperative load of x_f16 & x_s for c_len tokens into transposed SMEM.
        constexpr int kXu4PerTok = kH / 8;  // 640 uint4s per token
        for (int c = 0; c < c_len; ++c) {
            int tok = pair_tok[p0 + c0 + c];
            const uint4* x_src = reinterpret_cast<const uint4*>(
                x_f16 + static_cast<int64_t>(tok) * kH);
            for (int idx = tid; idx < kXu4PerTok; idx += 256) {
                int kb = idx >> 2;
                int j = idx & 3;
                int ks = kb >> 5;
                int lk = kb & 31;
                x_smem[c][ks][j][lk] = x_src[idx];
            }
            if (tid < kBlocks) {
                xs_smem[c][tid] = x_s[tok * kBlocks + tid];
            }
        }
        __syncthreads();

        // Each of the 8 warps handles 4 row pairs: r = wid, wid+8, wid+16, wid+24.
        if (c_len == 1) {
            for (int it = 0; it < 4; ++it) {
                int r = wid + it * 8;
                const uint4* w_gate = w_e + static_cast<int64_t>(n_base + r) * kRowU4;
                const uint4* w_up = w_e + static_cast<int64_t>(n_base + I + r) * kRowU4;

                float g_acc = 0.0f;
                float u_acc = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < kSteps; ++ks) {
                    int kb = (ks << 5) + lane;
                    uint4 x0 = x_smem[0][ks][0][lane];
                    uint4 x1 = x_smem[0][ks][1][lane];
                    uint4 x2 = x_smem[0][ks][2][lane];
                    uint4 x3 = x_smem[0][ks][3][lane];
                    float xs = xs_smem[0][kb];

                    uint4 wg = __ldg(&w_gate[kb]);
                    uint32_t gs_pack = sf_smem[r][kb >> 2];
                    float gws = ue8m0_to_f32((gs_pack >> ((kb & 3) * 8)) & 0xFFu);
                    g_acc = fmaf(dot32_fp4_f16(wg, x0, x1, x2, x3), gws * xs, g_acc);

                    uint4 wu = __ldg(&w_up[kb]);
                    uint32_t us_pack = sf_smem[32 + r][kb >> 2];
                    float uws = ue8m0_to_f32((us_pack >> ((kb & 3) * 8)) & 0xFFu);
                    u_acc = fmaf(dot32_fp4_f16(wu, x0, x1, x2, x3), uws * xs, u_acc);
                }

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, off);
                    u_acc += __shfl_xor_sync(0xFFFFFFFFu, u_acc, off);
                }
                if (lane == 0) {
                    float g = (clamp_limit > 0.0f) ? fminf(g_acc, clamp_limit) : g_acc;
                    float up = (clamp_limit > 0.0f)
                                   ? fminf(fmaxf(u_acc, -clamp_limit), clamp_limit)
                                   : u_acc;
                    float y = (g / (1.0f + __expf(-g))) * up;
                    y_smem[0][r] = __bfloat162float(__float2bfloat16(y));
                }
            }
        } else {
            // c_len == 2: load each weight ONCE and reuse across both tokens without spilling!
            for (int it = 0; it < 4; ++it) {
                int r = wid + it * 8;
                const uint4* w_gate = w_e + static_cast<int64_t>(n_base + r) * kRowU4;
                const uint4* w_up = w_e + static_cast<int64_t>(n_base + I + r) * kRowU4;

                float g_acc0 = 0.0f, g_acc1 = 0.0f;
                float u_acc0 = 0.0f, u_acc1 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < kSteps; ++ks) {
                    int kb = (ks << 5) + lane;
                    uint4 wg = __ldg(&w_gate[kb]);
                    uint4 wu = __ldg(&w_up[kb]);
                    uint32_t gs_pack = sf_smem[r][kb >> 2];
                    uint32_t us_pack = sf_smem[32 + r][kb >> 2];
                    float gws = ue8m0_to_f32((gs_pack >> ((kb & 3) * 8)) & 0xFFu);
                    float uws = ue8m0_to_f32((us_pack >> ((kb & 3) * 8)) & 0xFFu);

                    {
                        uint4 x0 = x_smem[0][ks][0][lane];
                        uint4 x1 = x_smem[0][ks][1][lane];
                        uint4 x2 = x_smem[0][ks][2][lane];
                        uint4 x3 = x_smem[0][ks][3][lane];
                        float xs0 = xs_smem[0][kb];
                        g_acc0 = fmaf(dot32_fp4_f16(wg, x0, x1, x2, x3), gws * xs0, g_acc0);
                        u_acc0 = fmaf(dot32_fp4_f16(wu, x0, x1, x2, x3), uws * xs0, u_acc0);
                    }
                    {
                        uint4 x0 = x_smem[1][ks][0][lane];
                        uint4 x1 = x_smem[1][ks][1][lane];
                        uint4 x2 = x_smem[1][ks][2][lane];
                        uint4 x3 = x_smem[1][ks][3][lane];
                        float xs1 = xs_smem[1][kb];
                        g_acc1 = fmaf(dot32_fp4_f16(wg, x0, x1, x2, x3), gws * xs1, g_acc1);
                        u_acc1 = fmaf(dot32_fp4_f16(wu, x0, x1, x2, x3), uws * xs1, u_acc1);
                    }
                }

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    g_acc0 += __shfl_xor_sync(0xFFFFFFFFu, g_acc0, off);
                    u_acc0 += __shfl_xor_sync(0xFFFFFFFFu, u_acc0, off);
                    g_acc1 += __shfl_xor_sync(0xFFFFFFFFu, g_acc1, off);
                    u_acc1 += __shfl_xor_sync(0xFFFFFFFFu, u_acc1, off);
                }
                if (lane == 0) {
                    float g0 = (clamp_limit > 0.0f) ? fminf(g_acc0, clamp_limit) : g_acc0;
                    float up0 = (clamp_limit > 0.0f)
                                    ? fminf(fmaxf(u_acc0, -clamp_limit), clamp_limit)
                                    : u_acc0;
                    float y0 = (g0 / (1.0f + __expf(-g0))) * up0;
                    y_smem[0][r] = __bfloat162float(__float2bfloat16(y0));

                    float g1 = (clamp_limit > 0.0f) ? fminf(g_acc1, clamp_limit) : g_acc1;
                    float up1 = (clamp_limit > 0.0f)
                                    ? fminf(fmaxf(u_acc1, -clamp_limit), clamp_limit)
                                    : u_acc1;
                    float y1 = (g1 / (1.0f + __expf(-g1))) * up1;
                    y_smem[1][r] = __bfloat162float(__float2bfloat16(y1));
                }
            }
        }

        __syncthreads();

        // Warp 0..c_len-1 normalizes the 32-element output block directly into inter_f16 + inter_s!
        if (wid < c_len) {
            int p = p0 + c0 + wid;
            float v = y_smem[wid][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float inv_s = (amax > 0.0f) ? (256.0f / amax) : 0.0f;
            float s = (amax > 0.0f) ? (amax * (1.0f / 256.0f)) : 1.0f;
            inter_f16[static_cast<int64_t>(p) * I + n_base + lane] = __float2half(v * inv_s);
            if (lane == 0) {
                inter_s[p * n_blocks_I + cta_n] = s;
            }
        }
        if (c0 + kFc1Chunk < cnt) {
            __syncthreads();
        }
    }
}

// Kernel 4: FC2 + weighted FP32 atomicAdd into L2-resident out_fp32.
// Grid: (H / 64, max_uniq), Block: 256 (64 sub-warps of 4 lanes).
// Exact K=1152=36 blocks -> 9 steps of 4 lanes, 100% lane utilization!
template <int kI>
__global__ void __launch_bounds__(256, 4) fc2_reduce_kernel(
    const __half* __restrict__ inter_f16,
    const float* __restrict__ inter_s,
    const uint8_t* __restrict__ w2,
    const int32_t* __restrict__ w2_sf,
    const int32_t* __restrict__ uniq_e,
    const int32_t* __restrict__ e_start,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ pair_w,
    const int32_t* __restrict__ num_uniq_ptr,
    float* __restrict__ out_fp32,
    int H,
    int64_t sf_se,
    int64_t sf_sn,
    int64_t sf_sk
) {
    constexpr int kBlocks = kI / 32;      // 36 for I=1152
    constexpr int kSteps = kBlocks / 4;   // 9 for I=1152 (exact!)
    constexpr int kPacks = kBlocks / 4;   // 9 for I=1152
    static_assert(kI % 128 == 0, "kI must be multiple of 128");

    int u = blockIdx.y;
    if (u >= num_uniq_ptr[0]) return;

    int e = uniq_e[u];
    int p0 = e_start[u];
    int p1 = e_start[u + 1];
    int cnt = p1 - p0;
    if (cnt <= 0) return;

    int n_base = blockIdx.x << 6;  // 64 output rows per CTA
    int tid = threadIdx.x;
    int sw = tid >> 2;             // 0..63 sub-warp = output row
    int sl = tid & 3;              // 0..3 lane within sub-warp

    // Total SMEM for kI=1152, kFc2Chunk=4:
    //   x_smem:  4 * 9 * 4 * 4 * 16 =  9,216 B
    //   xs_smem: 4 * 36 * 4         =    576 B
    //   sf_smem: 64 * 9 * 4         =  2,304 B
    //   TOTAL                       = 12,096 B -> 6+ CTAs/SM!
    __shared__ uint4 x_smem[kFc2Chunk][kSteps][4][4];
    __shared__ float xs_smem[kFc2Chunk][kBlocks];
    __shared__ uint32_t sf_smem[64][kPacks];

    // Cooperatively load w2_sf for 64 rows x 9 packs = 576 int32 (100% coalesced).
    const int32_t* sf_e = w2_sf + static_cast<int64_t>(e) * sf_se;
    constexpr int kTotalSf = 64 * kPacks;
    for (int idx = tid; idx < kTotalSf; idx += 256) {
        int r = idx & 63;
        int kp = idx >> 6;
        uint32_t val = static_cast<uint32_t>(
            sf_e[static_cast<int64_t>(kp) * sf_sk + static_cast<int64_t>(n_base + r) * sf_sn]);
        sf_smem[r][kp] = val;
    }

    const int64_t w_row_bytes = kI >> 1;  // 576 B
    const uint4* w_row = reinterpret_cast<const uint4*>(
        w2 + (static_cast<int64_t>(e) * H + (n_base + sw)) * w_row_bytes);

    for (int c0 = 0; c0 < cnt; c0 += kFc2Chunk) {
        int c_len = cnt - c0;
        if (c_len > kFc2Chunk) c_len = kFc2Chunk;

        constexpr int kXu4PerTok = kI / 8;  // 144 uint4s per token
        for (int c = 0; c < c_len; ++c) {
            int p = p0 + c0 + c;
            const uint4* x_src = reinterpret_cast<const uint4*>(
                inter_f16 + static_cast<int64_t>(p) * kI);
            if (tid < kXu4PerTok) {
                int kb = tid >> 2;
                int j = tid & 3;
                int ks = kb >> 2;
                int lk = kb & 3;
                x_smem[c][ks][j][lk] = x_src[tid];
            }
            if (tid < kBlocks) {
                xs_smem[c][tid] = inter_s[p * kBlocks + tid];
            }
        }
        __syncthreads();

        if (c_len == 1) {
            float acc = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) {
                int kb = (ks << 2) + sl;
                uint4 wv = __ldg(&w_row[kb]);
                uint32_t sp = sf_smem[sw][ks];
                float ws = ue8m0_to_f32((sp >> (sl * 8)) & 0xFFu);
                float xs = xs_smem[0][kb];
                float d = dot32_fp4_f16(
                    wv,
                    x_smem[0][ks][0][sl],
                    x_smem[0][ks][1][sl],
                    x_smem[0][ks][2][sl],
                    x_smem[0][ks][3][sl]);
                acc = fmaf(d, ws * xs, acc);
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            if (sl == 0) {
                int p = p0 + c0;
                int tok = pair_tok[p];
                float rw = pair_w[p];
                atomicAdd(&out_fp32[static_cast<int64_t>(tok) * H + n_base + sw], acc * rw);
            }
        } else if (c_len == 2) {
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) {
                int kb = (ks << 2) + sl;
                uint4 wv = __ldg(&w_row[kb]);
                uint32_t sp = sf_smem[sw][ks];
                float ws = ue8m0_to_f32((sp >> (sl * 8)) & 0xFFu);
                float d0 = dot32_fp4_f16(
                    wv,
                    x_smem[0][ks][0][sl], x_smem[0][ks][1][sl],
                    x_smem[0][ks][2][sl], x_smem[0][ks][3][sl]);
                float d1 = dot32_fp4_f16(
                    wv,
                    x_smem[1][ks][0][sl], x_smem[1][ks][1][sl],
                    x_smem[1][ks][2][sl], x_smem[1][ks][3][sl]);
                acc0 = fmaf(d0, ws * xs_smem[0][kb], acc0);
                acc1 = fmaf(d1, ws * xs_smem[1][kb], acc1);
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
            if (sl == 0) {
                int pA = p0 + c0;
                int pB = p0 + c0 + 1;
                atomicAdd(&out_fp32[static_cast<int64_t>(pair_tok[pA]) * H + n_base + sw], acc0 * pair_w[pA]);
                atomicAdd(&out_fp32[static_cast<int64_t>(pair_tok[pB]) * H + n_base + sw], acc1 * pair_w[pB]);
            }
        } else {
            float acc[kFc2Chunk] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < kSteps; ++ks) {
                int kb = (ks << 2) + sl;
                uint4 wv = __ldg(&w_row[kb]);
                uint32_t sp = sf_smem[sw][ks];
                float ws = ue8m0_to_f32((sp >> (sl * 8)) & 0xFFu);
                for (int c = 0; c < c_len; ++c) {
                    float d = dot32_fp4_f16(
                        wv,
                        x_smem[c][ks][0][sl], x_smem[c][ks][1][sl],
                        x_smem[c][ks][2][sl], x_smem[c][ks][3][sl]);
                    acc[c] = fmaf(d, ws * xs_smem[c][kb], acc[c]);
                }
            }
            for (int c = 0; c < c_len; ++c) {
                acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 2);
                acc[c] += __shfl_xor_sync(0xFFFFFFFFu, acc[c], 1);
                if (sl == 0) {
                    int p = p0 + c0 + c;
                    atomicAdd(&out_fp32[static_cast<int64_t>(pair_tok[p]) * H + n_base + sw], acc[c] * pair_w[p]);
                }
            }
        }

        if (c0 + kFc2Chunk < cnt) {
            __syncthreads();
        }
    }
}

// Kernel 5: Vectorized FP32 -> BF16 cast.
__global__ void cast_fp32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n_pairs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    float2 v = reinterpret_cast<const float2*>(src)[idx];
    reinterpret_cast<__nv_bfloat162*>(dst)[idx] = __float22bfloat162_rn(v);
}

}  // namespace

void dspark_mxfp4_moe_forward(
    torch::Tensor x,            // [M, H] bf16 contiguous
    torch::Tensor w13,          // [E, 2*I, H/2] uint8/int8 contiguous
    torch::Tensor w13_sf,       // [E, 2*I, H/128] int32 strided
    torch::Tensor w2,           // [E, H, I/2] uint8/int8 contiguous
    torch::Tensor w2_sf,        // [E, H, I/128] int32 strided
    torch::Tensor topk_ids,     // [M, topk] int32 contiguous
    torch::Tensor topk_weights, // [M, topk] float32 contiguous
    torch::Tensor out,          // [M, H] bf16 contiguous
    // Pre-allocated persistent scratch buffers (CUDA-graph safe, zero allocs):
    torch::Tensor ws_i32,       // [3 * kMaxPairs + 2] int32
    torch::Tensor ws_pair_w,    // [kMaxPairs] float32
    torch::Tensor ws_x_f16,     // [M_max, H] float16
    torch::Tensor ws_x_s,       // [M_max, H/32] float32
    torch::Tensor ws_inter_f16, // [kMaxPairs, I] float16
    torch::Tensor ws_inter_s,   // [kMaxPairs, I/32] float32
    torch::Tensor ws_out_fp32,  // [M_max, H] float32
    double clamp_limit
) {
    const int M = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int E = static_cast<int>(w13.size(0));
    const int I = static_cast<int>(w13.size(1)) / 2;
    const int top_k = static_cast<int>(topk_ids.size(1));

    TORCH_CHECK(H == 5120 && I == 1152,
                "dspark_mxfp4_moe_forward specialized for H=5120, I=1152 (got ", H, ", ", I, ")");
    TORCH_CHECK(E <= kMaxExperts && M * top_k <= kMaxPairs,
                "E or M*top_k exceeds scratch capacity");
    TORCH_CHECK(x.is_contiguous() && w13.is_contiguous() && w2.is_contiguous() &&
                topk_ids.is_contiguous() && topk_weights.is_contiguous() && out.is_contiguous(),
                "Inputs must be contiguous");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int32_t* uniq_e = ws_i32.data_ptr<int32_t>();
    int32_t* e_start = uniq_e + kMaxPairs;
    int32_t* pair_tok = e_start + (kMaxPairs + 1);
    int32_t* num_uniq = pair_tok + kMaxPairs;

    // 1. Group pairs by unique expert.
    group_pairs_kernel<<<1, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        uniq_e,
        e_start,
        pair_tok,
        ws_pair_w.data_ptr<float>(),
        num_uniq,
        M,
        top_k,
        E);

    // 2. Normalize x into x_f16 + x_s and zero out_fp32.
    int total_warps = M * (H / 32);
    int q_blocks = (total_warps + 3) / 4;  // 4 warps = 128 threads per CTA
    quant_x_and_zero_out_kernel<<<q_blocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__half*>(ws_x_f16.data_ptr<at::Half>()),
        ws_x_s.data_ptr<float>(),
        ws_out_fp32.data_ptr<float>(),
        M,
        H);

    int max_uniq = (M * top_k < E) ? (M * top_k) : E;

    // 3. Fused FC1 + SwiGLU + inter quantization.
    dim3 fc1_grid(I / 32, max_uniq, 1);
    fc1_swiglu_kernel<5120><<<fc1_grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(ws_x_f16.data_ptr<at::Half>()),
        ws_x_s.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w13.data_ptr()),
        w13_sf.data_ptr<int32_t>(),
        uniq_e,
        e_start,
        pair_tok,
        num_uniq,
        reinterpret_cast<__half*>(ws_inter_f16.data_ptr<at::Half>()),
        ws_inter_s.data_ptr<float>(),
        I,
        w13_sf.stride(0),
        w13_sf.stride(1),
        w13_sf.stride(2),
        static_cast<float>(clamp_limit));

    // 4. FC2 + weighted FP32 reduction.
    dim3 fc2_grid(H / 64, max_uniq, 1);
    fc2_reduce_kernel<1152><<<fc2_grid, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(ws_inter_f16.data_ptr<at::Half>()),
        ws_inter_s.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w2.data_ptr()),
        w2_sf.data_ptr<int32_t>(),
        uniq_e,
        e_start,
        pair_tok,
        ws_pair_w.data_ptr<float>(),
        num_uniq,
        ws_out_fp32.data_ptr<float>(),
        H,
        w2_sf.stride(0),
        w2_sf.stride(1),
        w2_sf.stride(2));

    // 5. Cast out_fp32 -> out bf16.
    int n_pairs = (M * H) / 2;
    cast_fp32_to_bf16_kernel<<<(n_pairs + 255) / 256, 256, 0, stream>>>(
        ws_out_fp32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        n_pairs);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &dspark_mxfp4_moe_forward, "Blackwell MXFP4 MoE GEMV for DSpark");
}
