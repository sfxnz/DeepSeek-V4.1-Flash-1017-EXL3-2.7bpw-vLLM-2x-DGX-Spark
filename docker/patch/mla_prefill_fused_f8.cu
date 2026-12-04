// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// SM120/SM121a Sparse MLA Prefill Fused Inverse-RoPE + MXFP8 F8_128x4 Extension.
// Derived from FlashInfer sparse_mla_sm120/prefill_kernel.cuh (NVIDIA BSD-3-Clause;
// flashinfer-ai/flashinfer v0.6.18 commit 39c024e2b5a17679ce442c7a31fd10e13e07df2b, Apache-2.0).
// Inverse-RoPE + MXFP8 F8_128x4 swizzle math adapted from vLLM (Apache-2.0).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include "mla_prefill_fused_f8.cuh"

namespace dsv41_mla_f8 {

static constexpr int kABI = 1;
static constexpr int kNumHeads = 32;
static constexpr int kSwaTopK = 128;
static constexpr int kPageBlockSize = 64;
static constexpr int kHeadDim = 512;
static constexpr int kKvLogicalBytes = 584;
static constexpr int kNumGroups = 4;
static constexpr int kGroupDim = 4096;
static constexpr int kNumKTiles = 32;  // 4096 / 128

template <bool DUAL_CACHE, typename PosT>
__global__ void __launch_bounds__(BLOCK_THREADS, 1)
mla_prefill_mg_fused_f8_kernel(
    const bf16* __restrict__ Q,
    const uint8_t* __restrict__ KV_cache,
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ KV_cache_extra,
    const int32_t* __restrict__ indices_extra,
    const float* __restrict__ attn_sink,
    PrefillColdParams cold,
    FusedF8Params<PosT> f8p) {
  prefill_mg_fused_f8_impl<ModelType::DSV4, ComputeMode::BF16, kNumHeads, kSwaTopK, kPageBlockSize,
                           DUAL_CACHE, kPageBlockSize, 2, false, PosT>(
      Q, KV_cache, indices, KV_cache_extra, indices_extra, nullptr, nullptr, attn_sink, cold, f8p);
}

template <bool DUAL_CACHE, typename PosT>
static void dispatch_fused_f8(
    const torch::Tensor& Q,
    const torch::Tensor& kv_swa,
    const torch::Tensor& swa_idx,
    const torch::Tensor& swa_len,
    const c10::optional<torch::Tensor>& kv_extra,
    const c10::optional<torch::Tensor>& extra_idx,
    const c10::optional<torch::Tensor>& extra_len,
    const c10::optional<torch::Tensor>& sink,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin,
    const torch::Tensor& out_f8,
    const torch::Tensor& scale_i32,
    double sm_scale,
    int64_t tok_offset) {
  constexpr size_t SMEM_BYTES = SmemLayoutMG<ModelType::DSV4, ComputeMode::BF16>::TOTAL;
  const int dev_idx = Q.get_device();
  static bool smem_set[16] = {false};
  if (dev_idx >= 0 && dev_idx < 16 && !smem_set[dev_idx]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        mla_prefill_mg_fused_f8_kernel<DUAL_CACHE, PosT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(SMEM_BYTES)));
    smem_set[dev_idx] = true;
  } else if (dev_idx < 0 || dev_idx >= 16) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        mla_prefill_mg_fused_f8_kernel<DUAL_CACHE, PosT>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(SMEM_BYTES)));
  }

  const int T = static_cast<int>(Q.size(0));
  if (T == 0) return;

  PrefillColdParams cold{};
  cold.sm_scale = static_cast<float>(sm_scale);
  cold.num_tokens = T;
  cold.stride_kv_block = static_cast<size_t>(kv_swa.stride(0));
  cold.stride_kv_block_extra = DUAL_CACHE ? static_cast<size_t>(kv_extra->stride(0)) : 0;
  cold.topk_extra = DUAL_CACHE ? static_cast<int>(extra_idx->size(1)) : 0;
  cold.attn_sink = sink.has_value() ? sink->data_ptr<float>() : nullptr;
  cold.topk_length = swa_len.data_ptr<int32_t>();
  cold.topk_length_extra = DUAL_CACHE ? extra_len->data_ptr<int32_t>() : nullptr;

  FusedF8Params<PosT> f8p{};
  f8p.positions = positions.data_ptr<PosT>();
  f8p.cos_sin_cache = cos_sin.data_ptr<float>();
  f8p.out_f8 = reinterpret_cast<uint8_t*>(out_f8.data_ptr());
  f8p.scale_i32 = scale_i32.data_ptr<int32_t>();
  f8p.tok_offset = static_cast<int>(tok_offset);
  f8p.cache_stride_pos = static_cast<size_t>(cos_sin.stride(0));
  f8p.out_stride_g = static_cast<size_t>(out_f8.stride(0));
  f8p.sf_stride_g = static_cast<size_t>(scale_i32.stride(0));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
  mla_prefill_mg_fused_f8_kernel<DUAL_CACHE, PosT><<<T, BLOCK_THREADS, SMEM_BYTES, stream>>>(
      reinterpret_cast<const bf16*>(Q.data_ptr()),
      kv_swa.data_ptr<uint8_t>(),
      swa_idx.data_ptr<int32_t>(),
      DUAL_CACHE ? kv_extra->data_ptr<uint8_t>() : nullptr,
      DUAL_CACHE ? extra_idx->data_ptr<int32_t>() : nullptr,
      cold.attn_sink,
      cold,
      f8p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool DUAL_CACHE>
static void launch_common(
    const torch::Tensor& Q,
    const torch::Tensor& kv_swa,
    const torch::Tensor& swa_idx,
    const torch::Tensor& swa_len,
    const c10::optional<torch::Tensor>& kv_extra,
    const c10::optional<torch::Tensor>& extra_idx,
    const c10::optional<torch::Tensor>& extra_len,
    const c10::optional<torch::Tensor>& sink,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin,
    const torch::Tensor& out_f8,
    const torch::Tensor& scale_i32,
    double sm_scale,
    int64_t tok_offset) {
  c10::cuda::CUDAGuard device_guard(Q.device());

  TORCH_CHECK(Q.is_cuda() && Q.is_contiguous(), "Q must be contiguous CUDA tensor");
  TORCH_CHECK(Q.scalar_type() == torch::kBFloat16, "Q must be bfloat16");
  TORCH_CHECK(Q.dim() == 3 && Q.size(1) == kNumHeads && Q.size(2) == kHeadDim,
              "Q must have shape [T, 32, 512]");
  const int64_t T = Q.size(0);

  TORCH_CHECK(kv_swa.is_cuda() && kv_swa.scalar_type() == torch::kUInt8,
              "kv_swa must be uint8 CUDA tensor");
  TORCH_CHECK(kv_swa.dim() == 4 && kv_swa.size(1) == kPageBlockSize &&
                  kv_swa.size(2) == 1 && kv_swa.size(3) == kKvLogicalBytes,
              "kv_swa must have shape [num_blocks, 64, 1, 584]");
  TORCH_CHECK(kv_swa.stride(3) == 1 && kv_swa.stride(1) == kKvLogicalBytes,
              "kv_swa inner dims must be contiguous");

  TORCH_CHECK(swa_idx.is_cuda() && swa_idx.is_contiguous() && swa_idx.scalar_type() == torch::kInt32,
              "swa_idx must be contiguous int32 CUDA tensor");
  TORCH_CHECK(swa_idx.dim() == 2 && swa_idx.size(0) == T && swa_idx.size(1) == kSwaTopK,
              "swa_idx must have shape [T, 128]");

  TORCH_CHECK(swa_len.is_cuda() && swa_len.is_contiguous() && swa_len.scalar_type() == torch::kInt32,
              "swa_len must be contiguous int32 CUDA tensor");
  TORCH_CHECK(swa_len.dim() == 1 && swa_len.size(0) == T, "swa_len must have shape [T]");

  if constexpr (DUAL_CACHE) {
    TORCH_CHECK(kv_extra.has_value() && extra_idx.has_value() && extra_len.has_value(),
                "Dual-cache fused MLA requires kv_extra, extra_idx, extra_len");
    TORCH_CHECK(kv_extra->is_cuda() && kv_extra->scalar_type() == torch::kUInt8,
                "kv_extra must be uint8 CUDA tensor");
    TORCH_CHECK(kv_extra->dim() == 4 && kv_extra->size(1) == kPageBlockSize &&
                    kv_extra->size(2) == 1 && kv_extra->size(3) == kKvLogicalBytes,
                "kv_extra must have shape [num_blocks, 64, 1, 584]");
    TORCH_CHECK(kv_extra->stride(3) == 1 && kv_extra->stride(1) == kKvLogicalBytes,
                "kv_extra inner dims must be contiguous");
    TORCH_CHECK(extra_idx->is_cuda() && extra_idx->is_contiguous() &&
                    extra_idx->scalar_type() == torch::kInt32,
                "extra_idx must be contiguous int32 CUDA tensor");
    TORCH_CHECK(extra_idx->dim() == 2 && extra_idx->size(0) == T && extra_idx->size(1) > 0,
                "extra_idx must have shape [T, topk_extra]");
    TORCH_CHECK(extra_len->is_cuda() && extra_len->is_contiguous() &&
                    extra_len->scalar_type() == torch::kInt32,
                "extra_len must be contiguous int32 CUDA tensor");
    TORCH_CHECK(extra_len->dim() == 1 && extra_len->size(0) == T,
                "extra_len must have shape [T]");
  }

  if (sink.has_value()) {
    TORCH_CHECK(sink->is_cuda() && sink->is_contiguous() && sink->scalar_type() == torch::kFloat32,
                "sink must be contiguous float32 CUDA tensor");
    TORCH_CHECK(sink->numel() == kNumHeads, "sink must have 32 elements");
  }

  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 &&
                  positions.size(0) == T,
              "positions must be contiguous 1D CUDA tensor of length T");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64 || positions.scalar_type() == torch::kInt32,
              "positions must be int64 or int32");

  TORCH_CHECK(cos_sin.is_cuda() && cos_sin.scalar_type() == torch::kFloat32 && cos_sin.dim() == 2 &&
                  cos_sin.size(1) == 64 && cos_sin.stride(1) == 1,
              "cos_sin must be CUDA float32 [max_pos, 64] with unit inner stride");

  TORCH_CHECK(out_f8.is_cuda() && out_f8.is_contiguous(), "out_f8 must be contiguous CUDA tensor");
  TORCH_CHECK(out_f8.scalar_type() == torch::kFloat8_e4m3fn || out_f8.scalar_type() == torch::kUInt8,
              "out_f8 must be float8_e4m3fn or uint8");
  TORCH_CHECK(out_f8.dim() == 3 && out_f8.size(0) == kNumGroups && out_f8.size(2) == kGroupDim,
              "out_f8 must have shape [4, M_bucket, 4096]");
  const int64_t m_bucket = out_f8.size(1);
  TORCH_CHECK(m_bucket > 0 && (m_bucket % 128) == 0, "out_f8 M_bucket must be a positive multiple of 128");
  TORCH_CHECK(tok_offset >= 0 && tok_offset + T <= m_bucket,
              "tok_offset + T exceeds out_f8 M_bucket");

  const int64_t need_sf_i32 = (m_bucket / 128) * kNumKTiles * 128;
  TORCH_CHECK(scale_i32.is_cuda() && scale_i32.is_contiguous() &&
                  scale_i32.scalar_type() == torch::kInt32,
              "scale_i32 must be contiguous int32 CUDA tensor");
  TORCH_CHECK(scale_i32.dim() == 2 && scale_i32.size(0) == kNumGroups &&
                  scale_i32.size(1) == need_sf_i32,
              "scale_i32 must have shape [4, (M_bucket/128)*32*128]");

  if (positions.scalar_type() == torch::kInt64) {
    dispatch_fused_f8<DUAL_CACHE, int64_t>(
        Q, kv_swa, swa_idx, swa_len, kv_extra, extra_idx, extra_len, sink,
        positions, cos_sin, out_f8, scale_i32, sm_scale, tok_offset);
  } else {
    dispatch_fused_f8<DUAL_CACHE, int32_t>(
        Q, kv_swa, swa_idx, swa_len, kv_extra, extra_idx, extra_len, sink,
        positions, cos_sin, out_f8, scale_i32, sm_scale, tok_offset);
  }
}

void launch_dual_fused_f8(
    torch::Tensor Q,
    torch::Tensor kv_swa,
    torch::Tensor swa_idx,
    torch::Tensor swa_len,
    torch::Tensor kv_extra,
    torch::Tensor extra_idx,
    torch::Tensor extra_len,
    c10::optional<torch::Tensor> sink,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor out_f8,
    torch::Tensor scale_i32,
    double sm_scale,
    int64_t tok_offset) {
  launch_common<true>(
      Q, kv_swa, swa_idx, swa_len, kv_extra, extra_idx, extra_len, sink,
      positions, cos_sin, out_f8, scale_i32, sm_scale, tok_offset);
}

void launch_swa_fused_f8(
    torch::Tensor Q,
    torch::Tensor kv_swa,
    torch::Tensor swa_idx,
    torch::Tensor swa_len,
    c10::optional<torch::Tensor> sink,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor out_f8,
    torch::Tensor scale_i32,
    double sm_scale,
    int64_t tok_offset) {
  launch_common<false>(
      Q, kv_swa, swa_idx, swa_len, c10::nullopt, c10::nullopt, c10::nullopt, sink,
      positions, cos_sin, out_f8, scale_i32, sm_scale, tok_offset);
}

}  // namespace dsv41_mla_f8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("ABI") = dsv41_mla_f8::kABI;
  m.def("launch_dual_fused_f8", &dsv41_mla_f8::launch_dual_fused_f8,
        "SM120 dual-cache (SWA + compressed) sparse MLA prefill with fused inv-RoPE + F8_128x4 output",
        py::arg("Q"), py::arg("kv_swa"), py::arg("swa_idx"), py::arg("swa_len"),
        py::arg("kv_extra"), py::arg("extra_idx"), py::arg("extra_len"),
        py::arg("sink"), py::arg("positions"), py::arg("cos_sin"),
        py::arg("out_f8"), py::arg("scale_i32"), py::arg("sm_scale"),
        py::arg("tok_offset") = 0);
  m.def("launch_swa_fused_f8", &dsv41_mla_f8::launch_swa_fused_f8,
        "SM120 SWA-only sparse MLA prefill with fused inv-RoPE + F8_128x4 output",
        py::arg("Q"), py::arg("kv_swa"), py::arg("swa_idx"), py::arg("swa_len"),
        py::arg("sink"), py::arg("positions"), py::arg("cos_sin"),
        py::arg("out_f8"), py::arg("scale_i32"), py::arg("sm_scale"),
        py::arg("tok_offset") = 0);
}
