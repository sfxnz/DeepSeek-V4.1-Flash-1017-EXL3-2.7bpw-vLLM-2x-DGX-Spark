// Multi-CTA Fused DSpark sequential Markov gather-dot + argmax + confidence head.
// NVRTC-compiled via mhc_det_rt.Module (zero nvcc build wait, 100% CUDA-graph capturable).
//
// Wave 1's 1-CTA/request kernel scanned 1024 candidates serially on 1 SM (~1.03 ms/step C1).
// Wave 2 splits candidate scoring across P CTAs per request (default P=16 -> 16 CTAs on C1,
// 64 CTAs on C4, ~64 candidates/CTA = 8 candidates/warp), followed by a 1-CTA/req reduction
// + fused confidence head per step (zero atomics, uniform barriers, ~0.05-0.08 ms/step total).
//
// Numerics:
// - BF16 weights widened to FP32, FP32 FMA dot products, tie-broken by lowest global token id
//   (matching full-vocab torch.argmax).
// - Confidence head: dot([head_hidden, markov_embed], conf_w) + optional bias -> sigmoid.

typedef unsigned int u32;
typedef unsigned short u16;

#define DEV __device__ __forceinline__

DEV float bf16f(u16 v) { return __uint_as_float(((u32)v) << 16); }

DEV float warp_sum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

// Stage 1: Score partition p of m_cand candidates for request r at sequential step `step`.
// Grid: (n_parts, num_reqs), Block: (256,) = 8 warps.
extern "C" __global__ void __launch_bounds__(256)
    dspark_markov_part_bf16(
        const int* __restrict__ packed_cands,
        const u16* __restrict__ markov_w1,
        const u16* __restrict__ markov_w2,
        const int* __restrict__ input_ids,
        const long long* __restrict__ anchor_idx,
        const long long* __restrict__ draft_tokens,
        float* __restrict__ part_val,
        int* __restrict__ part_id,
        const int step,
        const int n_spec,
        const int m_cand,
        const int n_parts,
        const int rank_dim,
        const int vocab_size,
        const float scale,
        const int draft_stride) {
  __shared__ float s_me[512];
  __shared__ float s_best_val[8];
  __shared__ int s_best_id[8];
  __shared__ int s_prev;

  const int p = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    s_prev = (step == 0)
                 ? input_ids[anchor_idx[r]]
                 : (int)draft_tokens[(size_t)r * draft_stride + (step - 1)];
  }
  __syncthreads();

  const int tok_prev = s_prev;
  for (int d = tid; d < rank_dim; d += 256) {
    s_me[d] = (tok_prev >= 0 && tok_prev < vocab_size)
                  ? bf16f(markov_w1[(size_t)tok_prev * rank_dim + d])
                  : 0.0f;
  }
  __syncthreads();

  const int chunk = (m_cand + n_parts - 1) / n_parts;
  const int c_start = p * chunk;
  const int c_end = (c_start + chunk < m_cand) ? (c_start + chunk) : m_cand;

  float best_v = -__int_as_float(0x7f800000);
  int best_id = vocab_size;
  const size_t row_base = ((size_t)r * n_spec + step) * (size_t)m_cand;

  for (int c = c_start + warp; c < c_end; c += 8) {
    const size_t off2 = (row_base + (size_t)c) * 2;
    const int cid = packed_cands[off2];
    const float base_v = __int_as_float(packed_cands[off2 + 1]);
    if (cid >= 0 && cid < vocab_size) {
      const u16* w2_row = markov_w2 + (size_t)cid * rank_dim;
      float dot = 0.0f;
      for (int d = lane; d < rank_dim; d += 32) {
        dot = __fmaf_rn(bf16f(w2_row[d]), s_me[d], dot);
      }
      dot = warp_sum(dot);
      if (lane == 0) {
        const float score = __fmaf_rn(scale, dot, base_v);
        if (score > best_v || (score == best_v && cid < best_id)) {
          best_v = score;
          best_id = cid;
        }
      }
    }
  }

  if (lane == 0) {
    s_best_val[warp] = best_v;
    s_best_id[warp] = best_id;
  }
  __syncthreads();

  if (tid == 0) {
    float wv = s_best_val[0];
    int wid = s_best_id[0];
    for (int w = 1; w < 8; ++w) {
      const float v = s_best_val[w];
      const int id = s_best_id[w];
      if (v > wv || (v == wv && id < wid)) {
        wv = v;
        wid = id;
      }
    }
    const size_t out_off = (size_t)r * n_parts + p;
    part_val[out_off] = wv;
    part_id[out_off] = wid;
  }
}

// Stage 2: Reduce n_parts partial winners + compute optional confidence head for step `step`.
// Grid: (num_reqs,), Block: (256,).
extern "C" __global__ void __launch_bounds__(256)
    dspark_markov_reduce_bf16(
        const float* __restrict__ part_val,
        const int* __restrict__ part_id,
        const u16* __restrict__ markov_w1,
        const int* __restrict__ input_ids,
        const long long* __restrict__ anchor_idx,
        const u16* __restrict__ head_hidden,
        const long long* __restrict__ sample_indices,
        const float* __restrict__ conf_w,
        const float* __restrict__ conf_b,
        long long* __restrict__ draft_tokens_out,
        float* __restrict__ conf_out,
        const int step,
        const int n_spec,
        const int n_parts,
        const int rank_dim,
        const int hidden_dim,
        const int vocab_size,
        const int draft_stride,
        const int conf_stride,
        const int do_conf) {
  __shared__ float s_conf_warp[8];
  __shared__ int s_prev;

  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    s_prev = (step == 0)
                 ? input_ids[anchor_idx[r]]
                 : (int)draft_tokens_out[(size_t)r * draft_stride + (step - 1)];
    const size_t base = (size_t)r * n_parts;
    float wv = part_val[base];
    int wid = part_id[base];
    for (int p = 1; p < n_parts; ++p) {
      const float v = part_val[base + p];
      const int id = part_id[base + p];
      if (v > wv || (v == wv && id < wid)) {
        wv = v;
        wid = id;
      }
    }
    if (wid < 0 || wid >= vocab_size) {
      wid = 0;
    }
    draft_tokens_out[(size_t)r * draft_stride + step] = (long long)wid;
  }
  __syncthreads();

  if (do_conf && conf_w != nullptr && conf_out != nullptr) {
    const int tok_prev = s_prev;
    const long long sidx = sample_indices[(size_t)r * n_spec + step];
    const u16* h_row = head_hidden + (size_t)sidx * hidden_dim;
    float csum = 0.0f;
    for (int d = tid; d < hidden_dim; d += 256) {
      csum = __fmaf_rn(bf16f(h_row[d]), conf_w[d], csum);
    }
    if (tok_prev >= 0 && tok_prev < vocab_size) {
      const u16* w1_row = markov_w1 + (size_t)tok_prev * rank_dim;
      for (int d = tid; d < rank_dim; d += 256) {
        csum = __fmaf_rn(bf16f(w1_row[d]), conf_w[hidden_dim + d], csum);
      }
    }
    csum = warp_sum(csum);
    if (lane == 0) {
      s_conf_warp[warp] = csum;
    }
    __syncthreads();
    if (tid == 0) {
      float total = 0.0f;
      for (int w = 0; w < 8; ++w) {
        total = __fadd_rn(total, s_conf_warp[w]);
      }
      if (conf_b != nullptr) {
        total = __fadd_rn(total, conf_b[0]);
      }
      conf_out[(size_t)r * conf_stride + step] = 1.0f / (1.0f + expf(-total));
    }
  }
}
