// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Modified for DeepSeek-V4.1-Flash-1017 EXL3 Perf7 Wave 2 (GB10 sm_121a):
//   - Derived from FlashInfer sparse_mla_sm120/prefill_kernel.cuh (NVIDIA BSD-3-Clause;
//     flashinfer-ai/flashinfer v0.6.18 commit 39c024e2b5a17679ce442c7a31fd10e13e07df2b, Apache-2.0).
//   - Inverse-RoPE + MXFP8 F8_128x4 swizzle math adapted from vLLM (Apache-2.0).
//   - Preserves USE_L2_HINT=true (evict_first) on KV bulk gathers (empirically faster on GB10)
//     and fuses warp-shuffle inverse-RoPE + exact IEEE-754 bit-ceil UE8M0 quantization +
//     direct [4, M_bucket, 4096] FP8 and F8_128x4 swizzled int32 scale stores into the
//     attention epilogue.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "flashinfer/attention/sparse_mla_sm120/prefill_kernel.cuh"

namespace dsv41_mla_f8 {

template <typename PosT>
struct FusedF8Params {
  const PosT* positions;
  const float* cos_sin_cache;
  uint8_t* out_f8;
  int32_t* scale_i32;
  int tok_offset;
  size_t cache_stride_pos;
  size_t out_stride_g;
  size_t sf_stride_g;
};

// Exact IEEE-754 power-of-2 ceil UE8M0 helper (zero ex2.approx drift, bit-exact with Triton).
__device__ __forceinline__ uint32_t fp32_to_ue8m0_ceil(float v) {
  uint32_t bits = __float_as_uint(v);
  uint32_t exp_u = (bits >> 23) & 0xFFu;
  if ((bits & 0x7FFFFFu) != 0u) exp_u += 1u;
  return (exp_u > 254u) ? 254u : exp_u;
}

// Warp-shuffle inverse-RoPE + MXFP8 F8_128x4 direct epilogue out of staging_bf16[16][512].
// Each of the 8 math warps processes 2 heads (mwarp and mwarp + 8) for 1 token (s_i).
// Supports both int64_t (vLLM runtime) and int32_t positions and multi-chunk tok_offset.
template <typename PosT>
__device__ __forceinline__ void epilogue_staging_to_inv_rope_f8_128x4(
    const bf16* __restrict__ staging_bf16,
    const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    uint8_t* __restrict__ out_f8,
    int32_t* __restrict__ scale_i32,
    int num_tokens,
    int s_i,
    int tok_offset,
    int g_h_start,
    size_t cache_stride_pos,
    size_t out_stride_g,
    size_t sf_stride_g,
    int mwarp,
    int lane) {
  constexpr int STAGING_STRIDE = 512;
  constexpr int NUM_K_TILES = 32;  // 4096 / 128
  if (s_i >= num_tokens) return;

  const int out_tok = tok_offset + s_i;
  const int64_t pos = static_cast<int64_t>(__ldg(positions + s_i));
  const float* cs_row = cos_sin_cache + static_cast<size_t>(pos) * cache_stride_pos;

  const int m_tile = out_tok >> 7;
  const int m_quad = (out_tok >> 5) & 3;
  const int m_lane = out_tok & 31;

#pragma unroll
  for (int h_pass = 0; h_pass < 2; ++h_pass) {
    const int h = mwarp + h_pass * 8;  // 0..15
    const int g_head = g_h_start + h;
    const int woa_g = g_head >> 3;
    const int h_in_g = g_head & 7;

    const bf16* src_row = staging_bf16 + h * STAGING_STRIDE;
    uint8_t* dst_row = out_f8 + static_cast<size_t>(woa_g) * out_stride_g +
                       static_cast<size_t>(out_tok) * 4096 + static_cast<size_t>(h_in_g) * 512;
    int32_t* sf_base = scale_i32 + static_cast<size_t>(woa_g) * sf_stride_g +
                       static_cast<size_t>(m_tile) * (NUM_K_TILES * 128) +
                       static_cast<size_t>(m_lane) * 4 + m_quad;

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      uint32_t packed_sf = 0u;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int blk = kt * 4 + b;  // 0..15 (16 blocks of 32 dims = 512)
        const int d = blk * 32 + lane;
        float x = __bfloat162float(src_row[d]);
        if (blk >= 14) {
          // Exact inverse-RoPE via 1-cycle warp XOR shuffle (partner = lane ^ 1).
          const float partner = __shfl_xor_sync(0xffffffffu, x, 1);
          const int rope_local = (blk - 14) * 32 + lane;
          const int cs_idx = rope_local >> 1;
          const float cos_v = __ldg(cs_row + cs_idx);
          const float sin_v = __ldg(cs_row + 32 + cs_idx);
          x = ((rope_local & 1) == 0) ? (x * cos_v + partner * sin_v) : (x * cos_v - partner * sin_v);
        }
        float amax = fabsf(x);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale_raw = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const uint32_t ue8m0 = fp32_to_ue8m0_ceil(scale_raw);
        const float inv_scale = 1.0f / __uint_as_float(ue8m0 << 23);
        const float qv = fminf(fmaxf(x * inv_scale, -448.0f), 448.0f);
        dst_row[d] = __nv_fp8_e4m3(qv).__x;
        packed_sf |= (ue8m0 << (b * 8));
      }
      if (lane == 0) {
        const int k_tile = h_in_g * 4 + kt;
        sf_base[static_cast<size_t>(k_tile) * 128] = static_cast<int32_t>(packed_sf);
      }
    }
  }
}

template <ModelType MT, ComputeMode CM, int NUM_HEADS, int TOPK, int PAGE_BLOCK_SIZE,
          bool DUAL_CACHE, int PAGE_BLOCK_SIZE_EXTRA, int MG_N_HG_T, bool ASSUME_FULL_TILES,
          typename PosT>
__device__ __forceinline__ void prefill_mg_fused_f8_impl(
    const bf16* __restrict__ Q, const uint8_t* __restrict__ KV_cache,
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ KV_cache_extra,  // nullptr when !DUAL_CACHE
    const int32_t* __restrict__ indices_extra,   // nullptr when !DUAL_CACHE
    [[maybe_unused]] bf16* __restrict__ output, [[maybe_unused]] float* __restrict__ out_lse,
    const float* __restrict__ attn_sink,  // [NUM_HEADS], nullable
    const PrefillColdParams& cold, const FusedF8Params<PosT>& f8p) {
  constexpr int MG_N_HG = MG_N_HG_T;
  constexpr int MG_HEADS_PER_CTA = MG_N_HG_T * HPB;

  const float sm_scale = cold.sm_scale;
  const int num_tokens = cold.num_tokens;
  const size_t stride_kv_block = cold.stride_kv_block;
  [[maybe_unused]] const size_t stride_kv_block_extra =
      DUAL_CACHE ? cold.stride_kv_block_extra : (size_t)0;
  using KV = KVCacheTraits<MT>;
  // CT pinned to FP8: XV always uses FP8 W; CM only flips the QK side.
  using CT = ComputeTraits<MT, ComputeMode::FP8>;
  using LMG = SmemLayoutMG<MT, CM>;
  using SMG = SmemPtrsMG<MT, CM>;

  static constexpr int NI = TOPK / BI;
  static_assert(NUM_HEADS % MG_HEADS_PER_CTA == 0 || (MG_N_HG_T == 1 && NUM_HEADS < HPB),
                "NUM_HEADS must fill MG_HEADS_PER_CTA, except a single padded head group");
  static constexpr int REPLICATE_H = (NUM_HEADS + MG_HEADS_PER_CTA - 1) / MG_HEADS_PER_CTA;
  static constexpr int VALID_HPB = (NUM_HEADS < HPB) ? NUM_HEADS : HPB;
  static constexpr int QK_NOPE_KSTEPS = KV::QUANT_TILE / 32;
  static constexpr bool USE_WFP8_ROW_XOR = DUAL_CACHE && (PAGE_BLOCK_SIZE_EXTRA == 2);

  const int s_i = blockIdx.x / REPLICATE_H;
  const int h_tile = blockIdx.x % REPLICATE_H;
  const int h_start = h_tile * MG_HEADS_PER_CTA;
  if (s_i >= num_tokens) return;

  [[maybe_unused]] int topk_len =
      ASSUME_FULL_TILES ? TOPK : (cold.topk_length ? __ldg(cold.topk_length + s_i) : TOPK);
  if constexpr (!ASSUME_FULL_TILES) {
    topk_len = topk_len < 0 ? 0 : (topk_len > TOPK ? TOPK : topk_len);
  }
  const int actual_ni = ASSUME_FULL_TILES ? NI : ((topk_len + BI - 1) / BI);
  const int main_ni = ASSUME_FULL_TILES ? NI : actual_ni;

  // Dual-cache runtime lengths.
  [[maybe_unused]] int topk_len_extra = 0;
  [[maybe_unused]] int topk_extra_declared = 0;
  int ni_total = main_ni;
  if constexpr (DUAL_CACHE) {
    topk_extra_declared = cold.topk_extra;
    if constexpr (ASSUME_FULL_TILES) {
      topk_len_extra = topk_extra_declared;
    } else {
      topk_len_extra =
          cold.topk_length_extra ? __ldg(cold.topk_length_extra + s_i) : topk_extra_declared;
      topk_len_extra =
          topk_len_extra < 0
              ? 0
              : (topk_len_extra > topk_extra_declared ? topk_extra_declared : topk_len_extra);
    }
    ni_total = main_ni + (topk_len_extra + BI - 1) / BI;
  }
  // Runtime-length variants skip empty main rows before switching to the
  // secondary cache; fulltile variants intentionally consume all declared rows.
  const int loop_bound = DUAL_CACHE ? ni_total : actual_ni;

  const int warp_rank = threadIdx.x / 32;
  const int wy = warp_rank / 4;

  extern __shared__ char smem_raw[];
  auto sm = SMG::init(smem_raw);

  if (threadIdx.x == 0) {
    mbarrier_init(sm.mbar_kv(0), 1);
    mbarrier_init(sm.mbar_kv(1), 1);
  }
  bar_sync_t<3, BLOCK_THREADS>();

  // ── IO warps ────────────────────────────────────────────────────
  if (wy == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(32));

    const int io_tid = threadIdx.x - N_MATH_WARPS * 32;
    const int32_t* idx_base = indices + (size_t)s_i * TOPK;
    [[maybe_unused]] const int32_t* idx_base_extra = nullptr;
    if constexpr (DUAL_CACHE) {
      idx_base_extra = indices_extra + (size_t)s_i * topk_extra_declared;
    }
    const uint64_t kv_l2_policy = create_l2_evict_first_policy();

    if constexpr (ASSUME_FULL_TILES) {
      io_gather_scales<MT, PAGE_BLOCK_SIZE>(sm.kv_scale_buf(0), idx_base, KV_cache, io_tid,
                                            stride_kv_block);
      __threadfence_block();
      io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>(
          sm.kv_buf(0), idx_base, KV_cache, sm.mbar_kv(0), io_tid, stride_kv_block, kv_l2_policy);
#pragma unroll 1
      for (int ti = 0; ti < loop_bound; ti++) {
        if (ti + 1 < loop_bound) {
          if constexpr (DUAL_CACHE) {
            const bool next_main = (ti + 1) < NI;
            const int32_t* next_idx =
                next_main ? (idx_base + (ti + 1) * BI) : (idx_base_extra + (ti + 1 - NI) * BI);
            if (next_main) {
              io_gather_scales<MT, PAGE_BLOCK_SIZE>(sm.kv_scale_buf((ti + 1) & 1), next_idx,
                                                    KV_cache, io_tid, stride_kv_block);
              __threadfence_block();
              io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>(sm.kv_buf((ti + 1) & 1), next_idx,
                                                             KV_cache, sm.mbar_kv((ti + 1) & 1),
                                                             io_tid, stride_kv_block, kv_l2_policy);
            } else {
              io_gather_scales<MT, PAGE_BLOCK_SIZE_EXTRA>(sm.kv_scale_buf((ti + 1) & 1), next_idx,
                                                          KV_cache_extra, io_tid,
                                                          stride_kv_block_extra);
              __threadfence_block();
              io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE_EXTRA, true>(
                  sm.kv_buf((ti + 1) & 1), next_idx, KV_cache_extra, sm.mbar_kv((ti + 1) & 1),
                  io_tid, stride_kv_block_extra, kv_l2_policy);
            }
          } else {
            const int32_t* next_idx = idx_base + (ti + 1) * BI;
            io_gather_scales<MT, PAGE_BLOCK_SIZE>(sm.kv_scale_buf((ti + 1) & 1), next_idx, KV_cache,
                                                  io_tid, stride_kv_block);
            __threadfence_block();
            io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>(sm.kv_buf((ti + 1) & 1), next_idx,
                                                           KV_cache, sm.mbar_kv((ti + 1) & 1),
                                                           io_tid, stride_kv_block, kv_l2_policy);
          }
        }
        bar_sync_alt<1, 5, BLOCK_THREADS>(ti & 1);
      }
    } else {
      auto issue_tile = [&](int logical_ti, int buf) {
        if constexpr (DUAL_CACHE) {
          const bool is_main_tile = logical_ti < main_ni;
          const int32_t* tile_idx = is_main_tile ? (idx_base + logical_ti * BI)
                                                 : (idx_base_extra + (logical_ti - main_ni) * BI);
          if (is_main_tile) {
            io_gather_scales<MT, PAGE_BLOCK_SIZE>(sm.kv_scale_buf(buf), tile_idx, KV_cache, io_tid,
                                                  stride_kv_block);
            __threadfence_block();
            io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>(sm.kv_buf(buf), tile_idx, KV_cache,
                                                           sm.mbar_kv(buf), io_tid, stride_kv_block,
                                                           kv_l2_policy);
          } else {
            io_gather_scales<MT, PAGE_BLOCK_SIZE_EXTRA>(
                sm.kv_scale_buf(buf), tile_idx, KV_cache_extra, io_tid, stride_kv_block_extra);
            __threadfence_block();
            io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE_EXTRA, true>(
                sm.kv_buf(buf), tile_idx, KV_cache_extra, sm.mbar_kv(buf), io_tid,
                stride_kv_block_extra, kv_l2_policy);
          }
        } else {
          const int32_t* tile_idx = idx_base + logical_ti * BI;
          io_gather_scales<MT, PAGE_BLOCK_SIZE>(sm.kv_scale_buf(buf), tile_idx, KV_cache, io_tid,
                                                stride_kv_block);
          __threadfence_block();
          io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>(sm.kv_buf(buf), tile_idx, KV_cache,
                                                         sm.mbar_kv(buf), io_tid, stride_kv_block,
                                                         kv_l2_policy);
        }
      };

      if (loop_bound > 0) issue_tile(0, 0);

#pragma unroll 1
      for (int ti = 0; ti < loop_bound; ti++) {
        if (ti + 1 < loop_bound) {
          issue_tile(ti + 1, (ti + 1) & 1);
        }
        bar_sync_alt<1, 5, BLOCK_THREADS>(ti & 1);
      }
    }

    // ── Math warps ──────────────────────────────────────────────────
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(232));

    const int lane = threadIdx.x & 31;
    const int mwarp = warp_rank;
    const int gid = lane >> 2, tid = lane & 3;
    const float sm_scale_log2e = sm_scale * LOG2E;
    const int32_t* idx_base = indices + (size_t)s_i * TOPK;
    [[maybe_unused]] const int32_t* idx_base_extra = nullptr;
    if constexpr (DUAL_CACHE) {
      idx_base_extra = indices_extra + (size_t)s_i * topk_extra_declared;
    }

    // ── Quantize Q for both groups ─────────────────────────────
#pragma unroll
    for (int g = 0; g < MG_N_HG; g++) {
      const bf16* q_base_g =
          Q + (size_t)s_i * NUM_HEADS * KV::D_QK + (size_t)(h_start + g * HPB) * KV::D_QK;
      if constexpr (CM == ComputeMode::BF16) {
        load_q_bf16_to_smem<MT, MATH_THREADS>(sm.q_nope_bf16(g), sm.q_rope() + g * HPB * D_ROPE,
                                              q_base_g, VALID_HPB);
      } else {
        quantize_q_to_smem<MT, MATH_THREADS>(sm.q_nope_fp8(g), sm.q_nope_sc(g),
                                             sm.q_rope() + g * HPB * D_ROPE, q_base_g,
                                             sm.reduce_buf(), VALID_HPB);
      }
    }

    // Preload Q rope to registers for both groups
    QRopeRegs q_rope_regs[MG_N_HG];
#pragma unroll
    for (int g = 0; g < MG_N_HG; g++)
      q_rope_regs[g] = preload_q_rope_regs(sm.q_rope() + g * HPB * D_ROPE, lane);

    for (int i = threadIdx.x; i < MG_N_HG * HPB; i += MATH_THREADS) sm.m_smem()[i] = -1e30f;

    // Per-group accumulators
    float acc_o[MG_N_HG][CT::ACC_TILES][4];
#pragma unroll
    for (int g = 0; g < MG_N_HG; g++)
#pragma unroll
      for (int t = 0; t < CT::ACC_TILES; t++)
        acc_o[g][t][0] = acc_o[g][t][1] = acc_o[g][t][2] = acc_o[g][t][3] = 0.f;

    float acc_rope[MG_N_HG][4];
#pragma unroll
    for (int g = 0; g < MG_N_HG; g++)
      acc_rope[g][0] = acc_rope[g][1] = acc_rope[g][2] = acc_rope[g][3] = 0.f;

    // Deferred row_sum accumulators (register-only, no smem per tile)
    float warp_l_partial[MG_N_HG][2] = {};

    bar_sync_t<2, MATH_THREADS>();
    if constexpr (ASSUME_FULL_TILES) {
      mbarrier_wait_parity(sm.mbar_kv(0), 0);
    } else {
      if (loop_bound > 0) mbarrier_wait_parity(sm.mbar_kv(0), 0);
    }

    // ── Main loop ───────────────────────────────────────────────
#pragma unroll 1
    for (int ti = 0; ti < loop_bound; ti++) {
      uint8_t* kv_smem = sm.kv_buf(ti & 1);
      const int qk_nb = mwarp * ENTRIES_PER_WARP;
      uint8_t* kv_warp_base = kv_smem + qk_nb * KV::KV_SMEM_STRIDE;

      // Per-tile data source. Single-cache: always main. Dual: route on phase.
      const int32_t* ib;
      const uint8_t* kv_global;
      size_t stride_kv_block_now;
      bool is_main = true;
      if constexpr (DUAL_CACHE) {
        is_main = (ti < main_ni);
        ib = is_main ? (idx_base + ti * BI) : (idx_base_extra + (ti - main_ni) * BI);
        kv_global = is_main ? KV_cache : KV_cache_extra;
        stride_kv_block_now = is_main ? stride_kv_block : stride_kv_block_extra;
      } else {
        ib = idx_base + ti * BI;
        kv_global = KV_cache;
        stride_kv_block_now = stride_kv_block;
      }

      // Entry base: only gid's entry needed (rope prefetch + QK rope)
      const uint8_t* entry_base_gid;
      {
        const int idx = ib[qk_nb + gid];
        if constexpr (DUAL_CACHE) {
          if (is_main) {
            entry_base_gid =
                prefill_kv_entry_base<MT, PAGE_BLOCK_SIZE>(KV_cache, idx, stride_kv_block);
          } else {
            entry_base_gid = prefill_kv_entry_base<MT, PAGE_BLOCK_SIZE_EXTRA>(
                KV_cache_extra, idx, stride_kv_block_extra);
          }
        } else {
          entry_base_gid =
              prefill_kv_entry_base<MT, PAGE_BLOCK_SIZE>(KV_cache, idx, stride_kv_block);
        }
      }

      KVRopePrefetch rope_pf = prefetch_kv_rope(
          reinterpret_cast<const bf16*>(entry_base_gid + KV::KV_ROPE_GMEM_OFFSET), lane);

      // Init per-group w_head_sc_all
      for (int i = threadIdx.x; i < MG_N_HG * CT::N_V_CHUNKS * HPB; i += MATH_THREADS)
        sm.w_head_sc_all()[i] = 0.f;

      // ── QK + softmax for both groups ────────────────────────
      float w_grp[MG_N_HG][4];
      float vsc_cache[CT::N_V_CHUNKS][2];

      // BF16 MG: both head groups consume the same KV B operand. Fuse them so
      // FP8->BF16 KV dequantization runs once per K step.
      if constexpr (CM == ComputeMode::BF16 && MG_N_HG == 2) {
        const uint8_t* kv_gid_base = kv_warp_base + gid * KV::KV_SMEM_STRIDE;
        float qk_grp[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

#pragma unroll
        for (int blk = 0; blk < KV::NUM_SCALES; blk++) {
          float scale_f;
          if constexpr (KV::SCALE_IN_KV_SMEM) {
            scale_f = reinterpret_cast<const float*>(kv_gid_base + KV::D_NOPE)[blk];
          } else {
            scale_f = ue8m0_to_fp32(
                sm.kv_scale_buf(ti & 1)[(qk_nb + gid) * KV::SCALE_BYTES_PER_TOKEN + blk]);
          }
#pragma unroll
          for (int ks = 0; ks < KV::QUANT_TILE / 16; ks++) {
            int ko = blk * KV::QUANT_TILE + ks * 16;
            uint16_t p0 = *reinterpret_cast<const uint16_t*>(kv_gid_base + ko + 2 * tid);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(kv_gid_base + ko + 2 * tid + 8);
            uint32_t f16x2_0, f16x2_1;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2_0) : "h"(p0));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2_1) : "h"(p1));
            __half2 h2_0 = *reinterpret_cast<__half2*>(&f16x2_0);
            __half2 h2_1 = *reinterpret_cast<__half2*>(&f16x2_1);
            float fk0 = __low2float(h2_0) * scale_f, fk1 = __high2float(h2_0) * scale_f;
            float fk2 = __low2float(h2_1) * scale_f, fk3 = __high2float(h2_1) * scale_f;
            uint32_t b0, b1;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b0) : "f"(fk1), "f"(fk0));
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b1) : "f"(fk3), "f"(fk2));

            uint32_t a00, a01, a02, a03;
            ldmatrix_load_A_bf16(a00, a01, a02, a03, sm.q_nope_bf16(0) + ko, KV::Q_NOPE_BF16_STRIDE,
                                 lane);
            MmaBf16Result r0 = mma_bf16_m16n8k16(a00, a01, a02, a03, b0, b1, qk_grp[0][0],
                                                 qk_grp[0][1], qk_grp[0][2], qk_grp[0][3]);
            qk_grp[0][0] = r0.d0;
            qk_grp[0][1] = r0.d1;
            qk_grp[0][2] = r0.d2;
            qk_grp[0][3] = r0.d3;

            uint32_t a10, a11, a12, a13;
            ldmatrix_load_A_bf16(a10, a11, a12, a13, sm.q_nope_bf16(1) + ko, KV::Q_NOPE_BF16_STRIDE,
                                 lane);
            MmaBf16Result r1 = mma_bf16_m16n8k16(a10, a11, a12, a13, b0, b1, qk_grp[1][0],
                                                 qk_grp[1][1], qk_grp[1][2], qk_grp[1][3]);
            qk_grp[1][0] = r1.d0;
            qk_grp[1][1] = r1.d1;
            qk_grp[1][2] = r1.d2;
            qk_grp[1][3] = r1.d3;
          }
        }

#pragma unroll
        for (int g = 0; g < 2; g++) {
          float* qk = qk_grp[g];
          compute_qk_rope(qk, q_rope_regs[g], rope_pf);

          {
            int e0 = qk_nb + tid * 2, e1 = e0 + 1;
            if (ib[e0] < 0) {
              qk[0] = -1e30f;
              qk[2] = -1e30f;
            }
            if (ib[e1] < 0) {
              qk[1] = -1e30f;
              qk[3] = -1e30f;
            }
            if constexpr (DUAL_CACHE && !ASSUME_FULL_TILES) {
              if (is_main) {
                if (cold.topk_length != nullptr) {
                  int a0 = ti * BI + e0, a1 = ti * BI + e1;
                  if (a0 >= topk_len) {
                    qk[0] = -1e30f;
                    qk[2] = -1e30f;
                  }
                  if (a1 >= topk_len) {
                    qk[1] = -1e30f;
                    qk[3] = -1e30f;
                  }
                }
              } else {
                int a0 = (ti - main_ni) * BI + e0, a1 = (ti - main_ni) * BI + e1;
                if (a0 >= topk_len_extra) {
                  qk[0] = -1e30f;
                  qk[2] = -1e30f;
                }
                if (a1 >= topk_len_extra) {
                  qk[1] = -1e30f;
                  qk[3] = -1e30f;
                }
              }
            } else if constexpr (!DUAL_CACHE && !ASSUME_FULL_TILES) {
              if (cold.topk_length != nullptr) {
                int a0 = ti * BI + e0, a1 = ti * BI + e1;
                if (a0 >= topk_len) {
                  qk[0] = -1e30f;
                  qk[2] = -1e30f;
                }
                if (a1 >= topk_len) {
                  qk[1] = -1e30f;
                  qk[3] = -1e30f;
                }
              }
            }
          }

          float s[4] = {qk[0] * sm_scale_log2e, qk[1] * sm_scale_log2e, qk[2] * sm_scale_log2e,
                        qk[3] * sm_scale_log2e};

          float lm0, lm1;
          softmax_warp_max(s, lm0, lm1);
          if (tid == 0) {
            sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid] = lm0;
            sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid + 8] = lm1;
          }
          w_grp[g][0] = s[0];
          w_grp[g][1] = s[1];
          w_grp[g][2] = s[2];
          w_grp[g][3] = s[3];
        }
      } else {
#pragma unroll
        for (int g = 0; g < MG_N_HG; g++) {
          const uint8_t* kv_gid_base = kv_warp_base + gid * KV::KV_SMEM_STRIDE;

          // QK nope MMA. BF16: m16n8k16 with per-thread FP8→BF16 dequant on KV.
          float qk[4] = {0.f, 0.f, 0.f, 0.f};
          if constexpr (CM == ComputeMode::BF16) {
#pragma unroll
            for (int blk = 0; blk < KV::NUM_SCALES; blk++) {
              float scale_f;
              if constexpr (KV::SCALE_IN_KV_SMEM) {
                scale_f = reinterpret_cast<const float*>(kv_gid_base + KV::D_NOPE)[blk];
              } else {
                scale_f = ue8m0_to_fp32(
                    sm.kv_scale_buf(ti & 1)[(qk_nb + gid) * KV::SCALE_BYTES_PER_TOKEN + blk]);
              }
#pragma unroll
              for (int ks = 0; ks < KV::QUANT_TILE / 16; ks++) {
                int ko = blk * KV::QUANT_TILE + ks * 16;
                uint32_t a0, a1, a2, a3;
                ldmatrix_load_A_bf16(a0, a1, a2, a3, sm.q_nope_bf16(g) + ko, KV::Q_NOPE_BF16_STRIDE,
                                     lane);
                uint16_t p0 = *reinterpret_cast<const uint16_t*>(kv_gid_base + ko + 2 * tid);
                uint16_t p1 = *reinterpret_cast<const uint16_t*>(kv_gid_base + ko + 2 * tid + 8);
                uint32_t f16x2_0, f16x2_1;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2_0) : "h"(p0));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2_1) : "h"(p1));
                __half2 h2_0 = *reinterpret_cast<__half2*>(&f16x2_0);
                __half2 h2_1 = *reinterpret_cast<__half2*>(&f16x2_1);
                float fk0 = __low2float(h2_0) * scale_f, fk1 = __high2float(h2_0) * scale_f;
                float fk2 = __low2float(h2_1) * scale_f, fk3 = __high2float(h2_1) * scale_f;
                uint32_t b0, b1;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b0) : "f"(fk1), "f"(fk0));
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b1) : "f"(fk3), "f"(fk2));
                MmaBf16Result r =
                    mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, qk[0], qk[1], qk[2], qk[3]);
                qk[0] = r.d0;
                qk[1] = r.d1;
                qk[2] = r.d2;
                qk[3] = r.d3;
              }
            }
          } else {
#pragma unroll
            for (int blk = 0; blk < KV::NUM_SCALES; blk++) {
              uint8_t sfa =
                  fp32_to_ue8m0(sm.q_nope_sc(g)[(gid + (lane & 1) * 8) * KV::NUM_SCALES + blk]);
              float acc0, acc1, acc2, acc3;
              init_qk_acc<KV::SCALE_FORMAT>(qk, acc0, acc1, acc2, acc3);
              const uint8_t* k_scale_base;
              if constexpr (KV::SCALE_IN_KV_SMEM) {
                k_scale_base = kv_gid_base + KV::D_NOPE;
              } else {
                k_scale_base = sm.kv_scale_buf(ti & 1) + (qk_nb + gid) * KV::SCALE_BYTES_PER_TOKEN;
              }
              uint8_t sfb = qk_k_scale_selector<KV>(k_scale_base, blk);
#pragma unroll
              for (int ks = 0; ks < QK_NOPE_KSTEPS; ks++) {
                int ko = blk * KV::QUANT_TILE + ks * 32;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_load_A_fp8(a0, a1, a2, a3, sm.q_nope_fp8(g) + ko, KV::Q_NOPE_STRIDE, lane);
                ldmatrix_load_B_fp8(b0, b1, kv_warp_base + ko, KV::KV_SMEM_STRIDE, lane);
                MmaFp8Result r = mma_fp8_block_scaled_m16n8k32(a0, a1, a2, a3, b0, b1, acc0, acc1,
                                                               acc2, acc3, sfa, sfb);
                acc0 = r.d0;
                acc1 = r.d1;
                acc2 = r.d2;
                acc3 = r.d3;
              }
              const uint8_t* e0_base = kv_warp_base + (size_t)(tid * 2) * KV::KV_SMEM_STRIDE;
              const uint8_t* e1_base = e0_base + KV::KV_SMEM_STRIDE;
              commit_qk_acc<KV>(qk, acc0, acc1, acc2, acc3, e0_base + KV::D_NOPE,
                                e1_base + KV::D_NOPE, blk);
            }
          }

          // QK rope (reuses prefetched B operands)
          compute_qk_rope(qk, q_rope_regs[g], rope_pf);

          // Invalid index masking + topk_length overflow. Dual splits per phase
          // (main: absolute ti*BI+e vs topk_len; extra: relative
          // (ti-main_ni)*BI+e vs topk_len_extra).
          {
            int e0 = qk_nb + tid * 2, e1 = e0 + 1;
            if (ib[e0] < 0) {
              qk[0] = -1e30f;
              qk[2] = -1e30f;
            }
            if (ib[e1] < 0) {
              qk[1] = -1e30f;
              qk[3] = -1e30f;
            }
            if constexpr (DUAL_CACHE && !ASSUME_FULL_TILES) {
              if (is_main) {
                if (cold.topk_length != nullptr) {
                  int a0 = ti * BI + e0, a1 = ti * BI + e1;
                  if (a0 >= topk_len) {
                    qk[0] = -1e30f;
                    qk[2] = -1e30f;
                  }
                  if (a1 >= topk_len) {
                    qk[1] = -1e30f;
                    qk[3] = -1e30f;
                  }
                }
              } else {
                int a0 = (ti - main_ni) * BI + e0, a1 = (ti - main_ni) * BI + e1;
                if (a0 >= topk_len_extra) {
                  qk[0] = -1e30f;
                  qk[2] = -1e30f;
                }
                if (a1 >= topk_len_extra) {
                  qk[1] = -1e30f;
                  qk[3] = -1e30f;
                }
              }
            } else if constexpr (!DUAL_CACHE && !ASSUME_FULL_TILES) {
              if (cold.topk_length != nullptr) {
                int a0 = ti * BI + e0, a1 = ti * BI + e1;
                if (a0 >= topk_len) {
                  qk[0] = -1e30f;
                  qk[2] = -1e30f;
                }
                if (a1 >= topk_len) {
                  qk[1] = -1e30f;
                  qk[3] = -1e30f;
                }
              }
            }
          }

          float s[4] = {qk[0] * sm_scale_log2e, qk[1] * sm_scale_log2e, qk[2] * sm_scale_log2e,
                        qk[3] * sm_scale_log2e};

          float lm0, lm1;
          softmax_warp_max(s, lm0, lm1);
          if (tid == 0) {
            sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid] = lm0;
            sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid + 8] = lm1;
          }
          w_grp[g][0] = s[0];
          w_grp[g][1] = s[1];
          w_grp[g][2] = s[2];
          w_grp[g][3] = s[3];
        }
      }
      bar_sync_t<2, MATH_THREADS>();

      // Cross-warp max for both groups
      if (threadIdx.x < MG_N_HG * HPB) {
        int g = threadIdx.x / HPB, h = threadIdx.x % HPB;
        float old_m = sm.m_smem()[g * SMG::ML_GRP_STRIDE + h], tm = -1e30f;
#pragma unroll
        for (int w = 0; w < N_MATH_WARPS; w++)
          tm = fmaxf(tm, sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + w * HPB + h]);
        float nm = fmaxf(old_m, tm);
        float alpha = exp2f(old_m - nm);
        sm.m_smem()[g * SMG::ML_GRP_STRIDE + h] = nm;
        sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + h] = alpha;
        sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + HPB + h] = nm;
      }
      bar_sync_t<2, MATH_THREADS>();

      // V scales are shared by both head groups; cache them once for the tile.
      const int e0i = qk_nb + tid * 2, e1i = e0i + 1;
      const uint8_t* e0_base = kv_warp_base + tid * 2 * KV::KV_SMEM_STRIDE;
      const uint8_t* e1_base = e0_base + KV::KV_SMEM_STRIDE;
#pragma unroll
      for (int vc = 0; vc < CT::N_V_CHUNKS; vc++) {
        if constexpr (KV::SCALE_IN_KV_SMEM) {
          vsc_cache[vc][0] = reinterpret_cast<const float*>(e0_base + KV::D_NOPE)[vc];
          vsc_cache[vc][1] = reinterpret_cast<const float*>(e1_base + KV::D_NOPE)[vc];
        } else {
          vsc_cache[vc][0] =
              ue8m0_to_fp32(sm.kv_scale_buf(ti & 1)[e0i * KV::SCALE_BYTES_PER_TOKEN + vc]);
          vsc_cache[vc][1] =
              ue8m0_to_fp32(sm.kv_scale_buf(ti & 1)[e1i * KV::SCALE_BYTES_PER_TOKEN + vc]);
        }
      }

      // Rescale and exponentiate weights for both groups.
#pragma unroll
      for (int g = 0; g < MG_N_HG; g++) {
        float alpha0 = sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + gid];
        float alpha1 = sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + gid + 8];
        float nm0 = sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + HPB + gid];
        float nm1 = sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + HPB + gid + 8];

        if (alpha0 < 1.0f || alpha1 < 1.0f) {
#pragma unroll
          for (int t = 0; t < CT::ACC_TILES; t++) {
            acc_o[g][t][0] *= alpha0;
            acc_o[g][t][1] *= alpha0;
            acc_o[g][t][2] *= alpha1;
            acc_o[g][t][3] *= alpha1;
          }
          if constexpr (KV::V_HAS_ROPE) {
            acc_rope[g][0] *= alpha0;
            acc_rope[g][1] *= alpha0;
            acc_rope[g][2] *= alpha1;
            acc_rope[g][3] *= alpha1;
          }
          warp_l_partial[g][0] *= alpha0;
          warp_l_partial[g][1] *= alpha1;
        }

        float w0 = exp2f(w_grp[g][0] - nm0), w1 = exp2f(w_grp[g][1] - nm0);
        float w2 = exp2f(w_grp[g][2] - nm1), w3 = exp2f(w_grp[g][3] - nm1);
        w_grp[g][0] = w0;
        w_grp[g][1] = w1;
        w_grp[g][2] = w2;
        w_grp[g][3] = w3;

        float ls0, ls1;
        softmax_warp_sum(w0, w1, w2, w3, ls0, ls1);
        warp_l_partial[g][0] += ls0;
        warp_l_partial[g][1] += ls1;

        // V-scale max for W quantization.
#pragma unroll
        for (int vc = 0; vc < CT::N_V_CHUNKS; vc++) {
          float vsc0 = vsc_cache[vc][0], vsc1 = vsc_cache[vc][1];
          float ws00 = w0 * vsc0, ws01 = w1 * vsc1;
          float ws10 = w2 * vsc0, ws11 = w3 * vsc1;
          atomicMax(
              reinterpret_cast<int*>(&sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid]),
              __float_as_int(fmaxf(ws00, ws01)));
          atomicMax(reinterpret_cast<int*>(
                        &sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid + 8]),
                    __float_as_int(fmaxf(ws10, ws11)));
        }
      }
      bar_sync_t<2, MATH_THREADS>();

      // Normalize w_head_sc_all (both groups)
      for (int i = threadIdx.x; i < MG_N_HG * CT::N_V_CHUNKS * HPB; i += MATH_THREADS)
        sm.w_head_sc_all()[i] = fmaxf(sm.w_head_sc_all()[i], 1e-10f) / FP8_MAX;
      bar_sync_t<2, MATH_THREADS>();

      // ── XV nope MMA (per-vc barrier, D2 direct B) ────────────
      {
        if constexpr (KV::SCALE_FORMAT == ScaleFormat::ARBITRARY_FP32) {
#pragma unroll
          for (int vc = 0; vc < CT::N_V_CHUNKS; vc++) {
            uint8_t* wfp8_parity = sm.w_fp8() + (vc & 1) * SMG::WFP8_PARITY_STRIDE;
            float vsc0 = vsc_cache[vc][0], vsc1 = vsc_cache[vc][1];
            float xv_acc[MG_N_HG][CT::NT_PER_WARP_XV][4] = {0};
#pragma unroll
            for (int wpass = 0; wpass < 2; ++wpass) {
              if (wpass > 0) bar_sync_t<2, MATH_THREADS>();
#pragma unroll
              for (int g = 0; g < MG_N_HG; g++) {
                float* vc_sc = sm.w_head_sc_all() + g * SMG::WSC_GRP_STRIDE + vc * HPB;
                uint8_t* cur_wfp8 = wfp8_parity + g * SMG::WFP8_GRP_SIZE;
                float si0 = 1.f / vc_sc[gid], si1 = 1.f / vc_sc[gid + 8];
                float w0 = w_grp[g][0], w1 = w_grp[g][1];
                float w2 = w_grp[g][2], w3 = w_grp[g][3];
                float wn00 = w0 * vsc0 * si0, wn01 = w1 * vsc1 * si0;
                float wn10 = w2 * vsc0 * si1, wn11 = w3 * vsc1 * si1;
                Fp8WeightQuad wq =
                    quantize_weight_quad_for_pass<KV::SCALE_FORMAT>(wn00, wn01, wn10, wn11, wpass);
                int wrow0 = gid, wrow1 = gid + 8;
                if constexpr (USE_WFP8_ROW_XOR) {
                  wrow0 = wfp8_row_xor(wrow0);
                  wrow1 = wfp8_row_xor(wrow1);
                }
                cur_wfp8[wrow0 * (BI + 16) + e0i] = wq.h0_e0;
                cur_wfp8[wrow0 * (BI + 16) + e1i] = wq.h0_e1;
                cur_wfp8[wrow1 * (BI + 16) + e0i] = wq.h1_e0;
                cur_wfp8[wrow1 * (BI + 16) + e1i] = wq.h1_e1;
              }
              bar_sync_t<2, MATH_THREADS>();

#pragma unroll
              for (int g = 0; g < MG_N_HG; g++) {
                uint8_t* cur_wfp8 = wfp8_parity + g * SMG::WFP8_GRP_SIZE;
#pragma unroll
                for (int nt = 0; nt < CT::NT_PER_WARP_XV; nt++) {
                  int dim = vc * CT::V_CHUNK + mwarp * (CT::NT_PER_WARP_XV * 8) + nt * 8;
#pragma unroll
                  for (int kstep = 0; kstep < CT::XV_KSTEPS; kstep++) {
                    int ko = kstep * 32;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_load_A_fp8_layout<USE_WFP8_ROW_XOR>(a0, a1, a2, a3, cur_wfp8 + ko,
                                                                 BI + 16, lane);
                    d2_load_b_fp8<KV::KV_SMEM_STRIDE>(b0, b1, kv_smem, kstep * 32, dim, lane);
                    MmaFp8Result r =
                        mma_fp8_m16n8k32(a0, a1, a2, a3, b0, b1, xv_acc[g][nt][0], xv_acc[g][nt][1],
                                         xv_acc[g][nt][2], xv_acc[g][nt][3]);
                    xv_acc[g][nt][0] = r.d0;
                    xv_acc[g][nt][1] = r.d1;
                    xv_acc[g][nt][2] = r.d2;
                    xv_acc[g][nt][3] = r.d3;
                  }
                }
              }
            }

#pragma unroll
            for (int g = 0; g < MG_N_HG; g++) {
              float* vc_sc = sm.w_head_sc_all() + g * SMG::WSC_GRP_STRIDE + vc * HPB;
#pragma unroll
              for (int nt = 0; nt < CT::NT_PER_WARP_XV; nt++) {
                int ti_acc = vc * CT::NT_PER_WARP_XV + nt;
                float sc0 = vc_sc[gid], sc1 = vc_sc[gid + 8];
                acc_o[g][ti_acc][0] += xv_acc[g][nt][0] * sc0;
                acc_o[g][ti_acc][1] += xv_acc[g][nt][1] * sc0;
                acc_o[g][ti_acc][2] += xv_acc[g][nt][2] * sc1;
                acc_o[g][ti_acc][3] += xv_acc[g][nt][3] * sc1;
              }
            }
          }
        } else {
#pragma unroll
          for (int vc = 0; vc < CT::N_V_CHUNKS; vc++) {
            // W_FP8 ping-pong: writes go to buf[vc&1], reads go to same buf;
            // next vc writes to buf[(vc+1)&1] in parallel with this vc's reads.
            uint8_t* wfp8_parity = sm.w_fp8() + (vc & 1) * SMG::WFP8_PARITY_STRIDE;
            float vsc0 = vsc_cache[vc][0], vsc1 = vsc_cache[vc][1];
#pragma unroll
            for (int g = 0; g < MG_N_HG; g++) {
              float* vc_sc = sm.w_head_sc_all() + g * SMG::WSC_GRP_STRIDE + vc * HPB;
              uint8_t* cur_wfp8 = wfp8_parity + g * SMG::WFP8_GRP_SIZE;
              float si0 = 1.f / vc_sc[gid], si1 = 1.f / vc_sc[gid + 8];
              float w0 = w_grp[g][0], w1 = w_grp[g][1];
              float w2 = w_grp[g][2], w3 = w_grp[g][3];
              float ws00 = w0 * vsc0, ws01 = w1 * vsc1;
              float ws10 = w2 * vsc0, ws11 = w3 * vsc1;
              // vc_sc already bounds the normalized weights; FP8 conversion saturates rounding
              // overshoot.
              __nv_fp8_e4m3 f00(ws00 * si0);
              __nv_fp8_e4m3 f01(ws01 * si0);
              __nv_fp8_e4m3 f10(ws10 * si1);
              __nv_fp8_e4m3 f11(ws11 * si1);
              int wrow0 = gid, wrow1 = gid + 8;
              if constexpr (USE_WFP8_ROW_XOR) {
                wrow0 = wfp8_row_xor(wrow0);
                wrow1 = wfp8_row_xor(wrow1);
              }
              cur_wfp8[wrow0 * (BI + 16) + e0i] = f00.__x;
              cur_wfp8[wrow0 * (BI + 16) + e1i] = f01.__x;
              cur_wfp8[wrow1 * (BI + 16) + e0i] = f10.__x;
              cur_wfp8[wrow1 * (BI + 16) + e1i] = f11.__x;
            }
            bar_sync_t<2, MATH_THREADS>();

            // Both head groups use the same V B operand for a given chunk/dim.
            if constexpr (MG_N_HG == 2) {
              float* vc_sc0 = sm.w_head_sc_all() + vc * HPB;
              float* vc_sc1 = sm.w_head_sc_all() + SMG::WSC_GRP_STRIDE + vc * HPB;
              uint8_t* cur_wfp8_g0 = wfp8_parity;
              uint8_t* cur_wfp8_g1 = wfp8_parity + SMG::WFP8_GRP_SIZE;
#pragma unroll
              for (int nt = 0; nt < CT::NT_PER_WARP_XV; nt++) {
                int ti_acc = vc * CT::NT_PER_WARP_XV + nt;
                int dim = vc * CT::V_CHUNK + mwarp * (CT::NT_PER_WARP_XV * 8) + nt * 8;
                float xv0[4] = {0.f, 0.f, 0.f, 0.f};
                float xv1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kstep = 0; kstep < CT::XV_KSTEPS; kstep++) {
                  int ko = kstep * 32;
                  uint32_t b0, b1;
                  d2_load_b_fp8<KV::KV_SMEM_STRIDE>(b0, b1, kv_smem, kstep * 32, dim, lane);
                  uint32_t a00, a01, a02, a03;
                  ldmatrix_load_A_fp8_layout<USE_WFP8_ROW_XOR>(a00, a01, a02, a03, cur_wfp8_g0 + ko,
                                                               BI + 16, lane);
                  uint32_t a10, a11, a12, a13;
                  ldmatrix_load_A_fp8_layout<USE_WFP8_ROW_XOR>(a10, a11, a12, a13, cur_wfp8_g1 + ko,
                                                               BI + 16, lane);

                  MmaFp8Result r0 =
                      mma_fp8_m16n8k32(a00, a01, a02, a03, b0, b1, xv0[0], xv0[1], xv0[2], xv0[3]);
                  xv0[0] = r0.d0;
                  xv0[1] = r0.d1;
                  xv0[2] = r0.d2;
                  xv0[3] = r0.d3;

                  MmaFp8Result r1 =
                      mma_fp8_m16n8k32(a10, a11, a12, a13, b0, b1, xv1[0], xv1[1], xv1[2], xv1[3]);
                  xv1[0] = r1.d0;
                  xv1[1] = r1.d1;
                  xv1[2] = r1.d2;
                  xv1[3] = r1.d3;
                }
                float sc00 = vc_sc0[gid], sc01 = vc_sc0[gid + 8];
                acc_o[0][ti_acc][0] += xv0[0] * sc00;
                acc_o[0][ti_acc][1] += xv0[1] * sc00;
                acc_o[0][ti_acc][2] += xv0[2] * sc01;
                acc_o[0][ti_acc][3] += xv0[3] * sc01;

                float sc10 = vc_sc1[gid], sc11 = vc_sc1[gid + 8];
                acc_o[1][ti_acc][0] += xv1[0] * sc10;
                acc_o[1][ti_acc][1] += xv1[1] * sc10;
                acc_o[1][ti_acc][2] += xv1[2] * sc11;
                acc_o[1][ti_acc][3] += xv1[3] * sc11;
              }
            } else {
#pragma unroll
              for (int g = 0; g < MG_N_HG; g++) {
                float* vc_sc = sm.w_head_sc_all() + g * SMG::WSC_GRP_STRIDE + vc * HPB;
                uint8_t* cur_wfp8 = wfp8_parity + g * SMG::WFP8_GRP_SIZE;
#pragma unroll
                for (int nt = 0; nt < CT::NT_PER_WARP_XV; nt++) {
                  int ti_acc = vc * CT::NT_PER_WARP_XV + nt;
                  int dim = vc * CT::V_CHUNK + mwarp * (CT::NT_PER_WARP_XV * 8) + nt * 8;
                  float xv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                  for (int kstep = 0; kstep < CT::XV_KSTEPS; kstep++) {
                    int ko = kstep * 32;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_load_A_fp8_layout<USE_WFP8_ROW_XOR>(a0, a1, a2, a3, cur_wfp8 + ko,
                                                                 BI + 16, lane);
                    d2_load_b_fp8<KV::KV_SMEM_STRIDE>(b0, b1, kv_smem, kstep * 32, dim, lane);
                    MmaFp8Result r =
                        mma_fp8_m16n8k32(a0, a1, a2, a3, b0, b1, xv[0], xv[1], xv[2], xv[3]);
                    xv[0] = r.d0;
                    xv[1] = r.d1;
                    xv[2] = r.d2;
                    xv[3] = r.d3;
                  }
                  float sc0 = vc_sc[gid], sc1 = vc_sc[gid + 8];
                  acc_o[g][ti_acc][0] += xv[0] * sc0;
                  acc_o[g][ti_acc][1] += xv[1] * sc0;
                  acc_o[g][ti_acc][2] += xv[2] * sc1;
                  acc_o[g][ti_acc][3] += xv[3] * sc1;
                }
              }
            }
            // W_FP8 ping-pong keeps adjacent chunks in different buffers; the
            // surrounding visibility barriers cover each chunk.
          }
        }
      }

      // ── XV rope BF16 MMA (DSV4, both groups) ──────────────
      if constexpr (KV::V_HAS_ROPE) {
        bar_sync_t<2, MATH_THREADS>();
        if constexpr (DUAL_CACHE) {
          if (is_main) {
            xv_rope_mma_mg<MT, PAGE_BLOCK_SIZE, MG_N_HG>(acc_rope, w_grp, ib, kv_global, mwarp,
                                                         lane, stride_kv_block_now,
                                                         reinterpret_cast<bf16*>(sm.w_fp8()));
          } else {
            xv_rope_mma_mg<MT, PAGE_BLOCK_SIZE_EXTRA, MG_N_HG>(acc_rope, w_grp, ib, kv_global,
                                                               mwarp, lane, stride_kv_block_now,
                                                               reinterpret_cast<bf16*>(sm.w_fp8()));
          }
        } else {
          xv_rope_mma_mg<MT, PAGE_BLOCK_SIZE, MG_N_HG>(acc_rope, w_grp, ib, kv_global, mwarp, lane,
                                                       stride_kv_block_now,
                                                       reinterpret_cast<bf16*>(sm.w_fp8()));
        }
      }
      bar_arrive_alt<1, 5, BLOCK_THREADS>(ti & 1);
      if (ti + 1 < loop_bound) {
        const int next_phase = ((ti + 1) >> 1) & 1;
        mbarrier_wait_parity(sm.mbar_kv((ti + 1) & 1), next_phase);
      }
    }

// ── Finalize deferred row_sum ───────────────────────────────
// Write warp_l_partial to smem for cross-warp reduction
#pragma unroll
    for (int g = 0; g < MG_N_HG; g++) {
      if (tid == 0) {
        sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid] = warp_l_partial[g][0];
        sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + mwarp * HPB + gid + 8] = warp_l_partial[g][1];
      }
    }
    bar_sync_t<2, MATH_THREADS>();

    if (threadIdx.x < MG_N_HG * HPB) {
      int g = threadIdx.x / HPB, h = threadIdx.x % HPB;
      float ts = 0.f;
#pragma unroll
      for (int w = 0; w < N_MATH_WARPS; w++)
        ts += sm.reduce_buf()[g * SMG::REDUCE_GRP_STRIDE + w * HPB + h];
      sm.l_smem()[g * SMG::ML_GRP_STRIDE + h] = ts;
    }
    bar_sync_t<2, MATH_THREADS>();

    // ── Epilogue: BF16 output for both groups (serial) ─────────
    // Reuse kv_bufs[0] for BF16 staging (16KB needed, 29-33KB available)
    bf16* staging_bf16 = reinterpret_cast<bf16*>(sm.kv_buf(0));
    constexpr int BF16_STAGING_STRIDE = D_V;
    constexpr size_t h_stride = D_V;
    constexpr size_t token_stride = (size_t)NUM_HEADS * D_V;

#pragma unroll
    for (int g = 0; g < MG_N_HG; g++) {
      // attn_sink folded into the normalizer (FlashMLA V4 convention).
      // See SG epilogue for full derivation.
      float il0, il1;
      if (cold.attn_sink != nullptr) {
        int h0 = h_start + g * HPB + gid;
        float s0 = __ldg(cold.attn_sink + h0) * LOG2E;
        float d0 = sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid] +
                   exp2f(s0 - sm.m_smem()[g * SMG::ML_GRP_STRIDE + gid]);
        il0 = (d0 > 0.f) ? (1.f / d0) : 0.f;
        if constexpr (VALID_HPB > 8) {
          float s1 = __ldg(cold.attn_sink + h0 + 8) * LOG2E;
          float d1 = sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid + 8] +
                     exp2f(s1 - sm.m_smem()[g * SMG::ML_GRP_STRIDE + gid + 8]);
          il1 = (d1 > 0.f) ? (1.f / d1) : 0.f;
        } else {
          il1 = 0.f;
        }
      } else {
        il0 = (sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid] > 0.f)
                  ? (1.f / sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid])
                  : 0.f;
        if constexpr (VALID_HPB > 8) {
          il1 = (sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid + 8] > 0.f)
                    ? (1.f / sm.l_smem()[g * SMG::ML_GRP_STRIDE + gid + 8])
                    : 0.f;
        } else {
          il1 = 0.f;
        }
      }

#pragma unroll
      for (int t = 0; t < CT::ACC_TILES; t++) {
        constexpr int _NT8 = CT::NT_PER_WARP_XV * 8;
        int c = t / CT::NT_PER_WARP_XV, lnt = t % CT::NT_PER_WARP_XV;
        int d0 = c * CT::V_CHUNK + mwarp * _NT8 + lnt * 8 + tid * 2;
        staging_bf16[gid * BF16_STAGING_STRIDE + d0] = __float2bfloat16(acc_o[g][t][0] * il0);
        staging_bf16[gid * BF16_STAGING_STRIDE + d0 + 1] = __float2bfloat16(acc_o[g][t][1] * il0);
        staging_bf16[(gid + 8) * BF16_STAGING_STRIDE + d0] = __float2bfloat16(acc_o[g][t][2] * il1);
        staging_bf16[(gid + 8) * BF16_STAGING_STRIDE + d0 + 1] =
            __float2bfloat16(acc_o[g][t][3] * il1);
      }

      if constexpr (KV::V_HAS_ROPE) {
        int n_start = mwarp * 8;
        int d0 = KV::D_NOPE + n_start + tid * 2;
        staging_bf16[gid * BF16_STAGING_STRIDE + d0] = __float2bfloat16(acc_rope[g][0] * il0);
        staging_bf16[gid * BF16_STAGING_STRIDE + d0 + 1] = __float2bfloat16(acc_rope[g][1] * il0);
        staging_bf16[(gid + 8) * BF16_STAGING_STRIDE + d0] = __float2bfloat16(acc_rope[g][2] * il1);
        staging_bf16[(gid + 8) * BF16_STAGING_STRIDE + d0 + 1] =
            __float2bfloat16(acc_rope[g][3] * il1);
      }
      bar_sync_t<2, MATH_THREADS>();

      // Fused warp-shuffle inverse-RoPE + exact IEEE-754 UE8M0 F8_128x4 direct epilogue.
      // Eliminates BF16 O write + read + standalone Triton inv-RoPE quant kernel.
      {
        const int g_h_start = h_start + g * HPB;
        epilogue_staging_to_inv_rope_f8_128x4<PosT>(
            staging_bf16, f8p.positions, f8p.cos_sin_cache, f8p.out_f8, f8p.scale_i32,
            num_tokens, s_i, f8p.tok_offset, g_h_start, f8p.cache_stride_pos,
            f8p.out_stride_g, f8p.sf_stride_g, mwarp, lane);
      }

      // LSE write omitted in fused F8 wo_a path (out_lse is unused).

      if (g < MG_N_HG - 1) bar_sync_t<2, MATH_THREADS>();
    }
  }
}

}  // namespace dsv41_mla_f8
