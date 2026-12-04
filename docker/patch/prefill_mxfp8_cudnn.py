"""Prefill MXFP8 cuDNN routing + wo_a 4x mm_mxfp8_cudnn with fixed M-bucketing and prewarm (DSV41_PREFILL_MXFP8_CUDNN=1).

Wave 1 falsification on GB10 sm_121a (perf7/microbench/mxfp8_backends.json) proved:
  1. FlashInfer mm_mxfp8 backend="cudnn" beats b12x by up to 3.27x at large prefill M
     (qkv_a 3.27x 166.9 TF, shared_gu 3.15x 174.9 TF = 90.2% FP8 SOL, wo_b 1.12-1.20x,
     wq_b 1.08-1.11x, shared_dn 1.10x) with max_abs=0.0 bit-exact parity using identical
     F8_128x4 swizzled scales (+108.16 ms / 8K chunk). b12x remains faster on engram_wkv
     (K=6144, N=12800) and small M (<512), and dense_gemv handles decode M <= 32.
  2. For wo_a grouped MXFP8 ([4, M, 4096] x [4, 1024, 4096], recipe=(1,1,32)),
     4x flashinfer.mm_mxfp8(..., backend="cudnn") runs in 1.694 ms (162.2 TF, 3.30x)
     vs DeepGEMM fp8_einsum 5.597 ms (49.1 TF) -> +78.05 ms / 8K chunk.
     (NOTE: flashinfer.bmm_mxfp8 corrupts M % 128 != 0 on SM121 and is NEVER used.)
  3. Wave 2 M-bucketing + prewarm (kills 1,510 ms 16K remainder-M plan-build stalls +
     253 MiB mid-prefill plan cache leak, AND aligns M=8188 -> 8192 so wo_b jumps from
     97.6 TF to 152+ TF):
     Zero-pad A (M) up to fixed 128-aligned buckets {512, 1024, 2048, 2688, 4096, 4352,
     6144, 8192} (and round up to multiples of 512 for M > 8192; zero arbitrary cap),
     slice out[:M] back, and pre-warm all 8 buckets once after graph capture for every
     model MXFP8 (K, N) on main_stream.
  4. Wave 2 fused MLA handoff:
     When mla_prefill_fused_f8 produces [4, M_bucket, 4096] FP8 + F8_128x4 scales directly
     inside the SM120 attention epilogue, deep_gemm_fp8_o_proj consumes them straight into
     4x mm_mxfp8(cudnn) and skips the standalone Triton inv-RoPE + quant pass completely.

Safety:
  - Never activates during CUDA graph capture.
  - Only activates for M >= DSV41_PREFILL_MXFP8_CUDNN_MIN_M (default 512).
  - Self-checks dense cudnn vs b12x once on first large-M call (max_abs <= 1e-2) and
    self-checks wo_a 4x cudnn vs DeepGEMM once on first large-M call (rel_rms <= 0.02);
    any failure or runtime exception disarms the failing sub-path cleanly to stock.
  - Zero arbitrary limits: M < min_m stays on b12x; M > 8192 rounds up to next 512 multiple.

Attribution (AGENTS.md Sec 8):
  - FlashInfer mm_mxfp8 / cuDNN backend: flashinfer-ai/flashinfer (Apache-2.0).
  - Inverse-RoPE + UE8M0 quantization math adapted from vLLM
    vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py (Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

LOG_ENGAGED = (
    "dsv41: prefill mxfp8 cudnn dense self-check ok",
    "dsv41: prefill mxfp8 cudnn wo_a self-check ok",
)
LOG_DISARMED = (
    "dsv41: prefill mxfp8 cudnn dense DISABLED ->",
    "dsv41: prefill mxfp8 cudnn wo_a DISABLED ->",
)
LOG_ENGAGED_DENSE = LOG_ENGAGED[0]
LOG_ENGAGED_WOA = LOG_ENGAGED[1]
LOG_DISARMED_DENSE = LOG_DISARMED[0]
LOG_DISARMED_WOA = LOG_DISARMED[1]

ENV = "DSV41_PREFILL_MXFP8_CUDNN"
ENV_WOA = "DSV41_PREFILL_WOA_CUDNN"
ENV_MIN_M = "DSV41_PREFILL_MXFP8_CUDNN_MIN_M"
ENV_PREWARM = "DSV41_PREFILL_MXFP8_PREWARM"

DEFAULT_MIN_M = 512
# Fixed 128-aligned M buckets so F8_128x4 scales align cleanly without repacking and
# unseen remainder M (e.g. 7867, 7963, 8094, 7715, 2670, 8188) never triggers runtime
# cuDNN plan rebuilds. 4352 = 4096 + 256 avoids padding 4K+chat prompts (~4120 tokens)
# all the way to 6144 (+49% wasted compute). M > 8192 rounds up to 512-row increments.
CUDNN_M_BUCKETS: tuple[int, ...] = (512, 1024, 2048, 2688, 4096, 4352, 6144, 8192)
PREWARM_BUCKETS: tuple[int, ...] = CUDNN_M_BUCKETS

# Shapes where b12x beat cudnn in Wave 1 empirical measurements (engram.wkv):
KEEP_B12X_SHAPES: frozenset[tuple[int, int]] = frozenset({
    (6144, 12800),
    (6144, 25600),
})

_FUSED_WOA_TLS = threading.local()

_STATE: dict[str, Any] = {
    "dense_armed": False,
    "dense_checked": False,
    "woa_armed": False,
    "woa_checked": False,
    "prewarm_done": False,
    "min_m": DEFAULT_MIN_M,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def woa_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    raw = env.get(ENV_WOA, "")
    if raw == "":
        return enabled(env)
    return raw == "1"


def prewarm_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    raw = env.get(ENV_PREWARM, "")
    if raw == "":
        return enabled(env)
    return raw == "1"


def min_m(env=None) -> int:
    env = os.environ if env is None else env
    val = int(env.get(ENV_MIN_M, "") or DEFAULT_MIN_M)
    if val < 1:
        raise ValueError(f"{ENV_MIN_M}={val} must be >= 1")
    return val


def select_cudnn_bucket(m: int, buckets: tuple[int, ...] = CUDNN_M_BUCKETS) -> int:
    """Select the smallest 128-aligned cuDNN M bucket >= m (unbounded above buckets[-1])."""
    if m <= 0:
        raise ValueError(f"m must be >= 1, got {m}")
    for b in buckets:
        if m <= b:
            return b
    # Above the largest static bucket, quantize to 512-row increments (no arbitrary cap).
    return ((m + 511) // 512) * 512


def select_mm_backend(
    m: int,
    k: int,
    n: int,
    *,
    is_capturing: bool = False,
    armed: bool = True,
    threshold_m: int = DEFAULT_MIN_M,
) -> str:
    """Pure routing policy: returns 'cudnn' for large eager prefill GEMMs, else 'auto'."""
    if not armed or is_capturing or m < threshold_m:
        return "auto"
    if (k, n) in KEEP_B12X_SHAPES:
        return "auto"
    return "cudnn"


def pad_mxfp8_for_cudnn(a_mx, a_sf, m: int, m_bucket: int, k: int):
    """Zero-pad quantized MXFP8 activations [m, k] and 1D F8_128x4 scales to m_bucket.

    Because F8_128x4 is 128-row-tile major and m_bucket % 128 == 0, padding a_sf is a
    zero-copy pass-through whenever ceil(m / 128) == m_bucket // 128 (e.g. 8188 -> 8192
    or 2670 -> 2688), and a flat tail zero-append otherwise (e.g. 7715 -> 8192).
    """
    import torch

    if m_bucket <= m:
        return a_mx, a_sf
    if m_bucket % 128 != 0:
        raise ValueError(f"m_bucket={m_bucket} must be a multiple of 128")

    a_pad = torch.empty((m_bucket, k), dtype=a_mx.dtype, device=a_mx.device)
    a_pad[:m].copy_(a_mx)
    a_pad[m:].zero_()

    k_padded = ((k // 32 + 3) // 4) * 4
    need_sf = m_bucket * k_padded
    if a_sf.ndim == 1 and int(a_sf.numel()) == need_sf:
        return a_pad, a_sf

    sf_flat = a_sf.reshape(-1)
    have_sf = int(sf_flat.numel())
    if have_sf == need_sf:
        return a_pad, sf_flat
    if have_sf > need_sf:
        return a_pad, sf_flat[:need_sf]

    sf_pad = torch.empty((need_sf,), dtype=sf_flat.dtype, device=sf_flat.device)
    sf_pad[:have_sf].copy_(sf_flat)
    sf_pad[have_sf:].zero_()
    return a_pad, sf_pad


def stash_fused_woa(
    o_ptr: int,
    pos_ptr: int,
    m: int,
    m_bucket: int,
    n_groups: int,
    heads_per_group: int,
    x_q_gtd,
    x_sf_g,
) -> None:
    """Thread-local handoff from mla_prefill_fused_f8 to deep_gemm_fp8_o_proj."""
    _FUSED_WOA_TLS.pending = (
        o_ptr,
        pos_ptr,
        m,
        m_bucket,
        n_groups,
        heads_per_group,
        x_q_gtd,
        x_sf_g,
    )


def clear_fused_woa() -> None:
    """Clear any pending fused MLA -> wo_a handoff on this thread."""
    _FUSED_WOA_TLS.pending = None


def consume_fused_woa(o, positions, n_groups: int, heads_per_group: int, m: int):
    """Consume pending fused MLA output iff it matches (o, positions, m, G, H/G).

    Always clears the thread-local slot so a mismatched entry can never leak across layers.
    """
    pending = getattr(_FUSED_WOA_TLS, "pending", None)
    if pending is None:
        return None
    _FUSED_WOA_TLS.pending = None
    o_ptr, pos_ptr, pm, m_bucket, pg, phg, x_q_gtd, x_sf_g = pending
    if (
        o_ptr == int(o.data_ptr())
        and pos_ptr == int(positions.data_ptr())
        and pm == m
        and pg == n_groups
        and phg == heads_per_group
    ):
        return m_bucket, x_q_gtd, x_sf_g
    return None


def woa_cudnn_ready(wo_a, n_groups: int, o_lora_rank: int, einsum_recipe: tuple[int, int, int]) -> bool:
    """True iff wo_a cuDNN is armed, self-checked, and ready to consume fused MLA FP8 output."""
    if not _STATE["woa_armed"] or not _STATE["woa_checked"]:
        return False
    if einsum_recipe != (1, 1, 32):
        return False
    import torch
    from vllm.models.deepseek_v4.nvidia.ops import o_proj as o_proj_mod

    if wo_a.weight.dtype == torch.bfloat16 and hasattr(o_proj_mod, "_woa_try_requant"):
        o_proj_mod._woa_try_requant(wo_a, n_groups, o_lora_rank)
    if wo_a.weight.dtype != torch.float8_e4m3fn:
        return False
    return _get_woa_swizzled_weights(wo_a, n_groups, o_lora_rank) is not None


def f8_128x4_int32_offset(pid_token: int, k_tile: int, num_k_tiles: int) -> int:
    """Exact int32 index inside one group's F8_128x4 swizzled UE8M0 scale buffer.

    Matches vllm's swizzle_mxfp8_scale:
      sf_padded [num_m_tiles, 4 (m_quad), 32 (m_lane), num_k_tiles, 4 (k_sub)] uint8
      -> transpose(1, 3) -> [num_m_tiles, num_k_tiles, 32 (m_lane), 4 (m_quad), 4 (k_sub)]
    Packing 4 little-endian k_sub UE8M0 bytes into one int32 collapses the last dim.
    """
    m_tile = pid_token >> 7
    m_quad = (pid_token >> 5) & 3
    m_lane = pid_token & 31
    return m_tile * (num_k_tiles * 128) + k_tile * 128 + m_lane * 4 + m_quad


def swizzle_packed_ue8m0_reference(sf_u8_2d, m: int, k: int):
    """Reference CPU/GPU swizzle of linear [M, K//32] uint8 UE8M0 scales to 1D F8_128x4."""
    import torch

    num_m_tiles = (m + 127) // 128
    num_k_tiles = (k + 127) // 128
    m_pad = num_m_tiles * 128
    k_pad = num_k_tiles * 4
    scale_cols = k // 32
    padded = torch.zeros((m_pad, k_pad), dtype=torch.uint8, device=sf_u8_2d.device)
    padded[:m, :scale_cols] = sf_u8_2d
    return (
        padded.view(num_m_tiles, 4, 32, num_k_tiles, 4)
        .transpose(1, 3)
        .contiguous()
        .view(-1)
    )


def _disarm_dense(reason: str) -> None:
    if _STATE["dense_armed"]:
        _STATE["dense_armed"] = False
        print(f"dsv41: prefill mxfp8 cudnn dense DISABLED -> auto/b12x ({reason})", flush=True)  # LOG_DISARMED


def _disarm_woa(reason: str) -> None:
    if _STATE["woa_armed"]:
        _STATE["woa_armed"] = False
        print(f"dsv41: prefill mxfp8 cudnn wo_a DISABLED -> DeepGEMM ({reason})", flush=True)  # LOG_DISARMED


_TRITON_INV_ROPE_KERNEL = None


def _get_inv_rope_swizzled_kernel():
    """Lazily define Triton kernel emitting [G, M_bucket, D] fp8 + direct F8_128x4 swizzled scales."""
    global _TRITON_INV_ROPE_KERNEL
    if _TRITON_INV_ROPE_KERNEL is not None:
        return _TRITON_INV_ROPE_KERNEL

    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["num_tokens", "num_m_tiles"])
    def _fused_inv_rope_mxfp8_swizzled_per_head(
        o_ptr,
        positions_ptr,
        cos_sin_cache_ptr,
        out_ptr,
        scale_ptr,  # int32 view of [G, num_m_tiles, num_k_tiles, 32, 4]
        num_tokens,
        num_m_tiles,
        heads_per_group: tl.constexpr,
        o_stride_token,
        o_stride_head,
        cache_stride_pos,
        out_stride_group,
        out_stride_token,
        scale_stride_group,  # num_m_tiles * num_k_tiles * 128 (in int32 elements)
        num_k_tiles: tl.constexpr,
        fp8_max: tl.constexpr,
        eps: tl.constexpr,
        QUANT_GROUP_SIZE: tl.constexpr,
        CHUNKS_PER_HEAD: tl.constexpr,
        NOPE_DIM: tl.constexpr,
        HALF_ROPE: tl.constexpr,
    ):
        pid_token = tl.program_id(0).to(tl.int64)
        pid_gh = tl.program_id(1).to(tl.int64)
        o_stride_token = o_stride_token.to(tl.int64)
        o_stride_head = o_stride_head.to(tl.int64)
        cache_stride_pos = cache_stride_pos.to(tl.int64)
        out_stride_group = out_stride_group.to(tl.int64)
        out_stride_token = out_stride_token.to(tl.int64)
        scale_stride_group = scale_stride_group.to(tl.int64)

        g = pid_gh // heads_per_group
        head_in_group = pid_gh % heads_per_group
        qb_start = head_in_group * CHUNKS_PER_HEAD

        m_tile = pid_token >> 7
        m_quad = (pid_token >> 5) & 3
        m_lane = pid_token & 31
        packed_offsets = tl.arange(0, CHUNKS_PER_HEAD // 4)
        k_tiles = head_in_group * (CHUNKS_PER_HEAD // 4) + packed_offsets
        scale_addrs = (
            scale_ptr
            + g * scale_stride_group
            + m_tile * (num_k_tiles * 128)
            + k_tiles * 128
            + m_lane * 4
            + m_quad
        )
        HEAD_DIM: tl.constexpr = CHUNKS_PER_HEAD * QUANT_GROUP_SIZE
        offsets = tl.arange(0, HEAD_DIM)
        out_base = (
            out_ptr
            + g * out_stride_group
            + pid_token * out_stride_token
            + qb_start * QUANT_GROUP_SIZE
        )

        # Pad rows in [num_tokens, num_m_tiles * 128): zero both FP8 row and F8_128x4 scale slots.
        if pid_token >= num_tokens:
            tl.store(out_base + offsets, tl.zeros((HEAD_DIM,), dtype=tl.float8e4nv))
            tl.store(scale_addrs, tl.zeros((CHUNKS_PER_HEAD // 4,), dtype=tl.int32))
            return

        input_base = o_ptr + pid_token * o_stride_token + pid_gh * o_stride_head
        x = tl.load(input_base + offsets).to(tl.float32)

        rope_abs_start: tl.constexpr = NOPE_DIM
        pos = tl.load(positions_ptr + pid_token)
        cache_base = cos_sin_cache_ptr + pos * cache_stride_pos
        is_rope = offsets >= rope_abs_start
        rope_local = offsets - rope_abs_start

        x_partner = tl.load(input_base + (offsets ^ 1), mask=is_rope, other=0.0).to(tl.float32)
        cs_idx = tl.maximum(rope_local >> 1, 0)
        cos_v = tl.load(cache_base + cs_idx, mask=is_rope, other=1.0)
        sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope, other=0.0)
        x_add = x * cos_v + x_partner * sin_v
        x_sub = x * cos_v - x_partner * sin_v
        is_even = (rope_local & 1) == 0
        rotated = tl.where(is_even, x_add, x_sub)
        x = tl.where(is_rope, rotated, x)

        x_2d = tl.reshape(tl.abs(x), (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE))
        block_absmax = tl.maximum(tl.max(x_2d, axis=1), eps)
        scale_raw = block_absmax * (1.0 / fp8_max)
        scales = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

        scales_exp = tl.reshape(
            tl.broadcast_to(
                tl.reshape(scales, (CHUNKS_PER_HEAD, 1)),
                (CHUNKS_PER_HEAD, QUANT_GROUP_SIZE),
            ),
            (HEAD_DIM,),
        )
        x_quant = tl.clamp(x / scales_exp, -fp8_max, fp8_max).to(tl.float8e4nv)

        tl.store(out_base + offsets, x_quant)

        scale_bits = scales.to(tl.int32, bitcast=True)
        ue8m0_bytes = (scale_bits >> 23) & 0xFF
        packed_val = tl.sum(
            tl.reshape(ue8m0_bytes, (CHUNKS_PER_HEAD // 4, 4))
            << (tl.arange(0, 4)[None, :] * 8),
            axis=1,
        )
        tl.store(scale_addrs, packed_val)

    _TRITON_INV_ROPE_KERNEL = _fused_inv_rope_mxfp8_swizzled_per_head
    return _TRITON_INV_ROPE_KERNEL


def fused_inv_rope_mxfp8_swizzled(
    o,
    positions,
    cos_sin_cache,
    *,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
    quant_group_size: int = 32,
    m_bucket: int | None = None,
):
    """Return (out_gtd [G, M_out, D] fp8, scale_g [G, m_pad * k_pad] uint8 F8_128x4 swizzled)."""
    import torch

    num_tokens, num_heads, head_dim = o.shape
    assert num_heads == n_groups * heads_per_group
    assert head_dim == nope_dim + rope_dim
    assert quant_group_size == 32 and head_dim % 128 == 0

    d = heads_per_group * head_dim
    chunks_per_head = head_dim // quant_group_size
    if m_bucket is None:
        num_m_tiles = (num_tokens + 127) // 128
        m_padded = num_m_tiles * 128
        m_out = num_tokens
    else:
        assert m_bucket >= num_tokens and m_bucket % 128 == 0
        m_padded = m_bucket
        num_m_tiles = m_bucket // 128
        m_out = m_bucket

    num_k_tiles = (d // quant_group_size) // 4  # 128 // 4 = 32 for d=4096
    group_int32_elems = num_m_tiles * num_k_tiles * 128

    out_buf = torch.empty((n_groups, m_out, d), dtype=torch.float8_e4m3fn, device=o.device)
    scale_i32 = torch.empty((n_groups, group_int32_elems), dtype=torch.int32, device=o.device)

    kern = _get_inv_rope_swizzled_kernel()
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    # Launch over m_padded rows; if m_out == num_tokens, clamp writes in the unpadded case.
    # For m_bucket (m_out == m_padded), kernel zeroes both out_buf[num_tokens:m_padded] and scale_i32.
    if m_out < m_padded:
        # Backward-compatible unbucketed path: only zero scales beyond num_tokens.
        out_buf_full = torch.empty((n_groups, m_padded, d), dtype=torch.float8_e4m3fn, device=o.device)
        grid = (m_padded, n_groups * heads_per_group)
        kern[grid](
            o,
            positions,
            cos_sin_cache,
            out_buf_full,
            scale_i32,
            num_tokens,
            num_m_tiles,
            heads_per_group=heads_per_group,
            o_stride_token=o.stride(0),
            o_stride_head=o.stride(1),
            cache_stride_pos=cos_sin_cache.stride(0),
            out_stride_group=out_buf_full.stride(0),
            out_stride_token=out_buf_full.stride(1),
            scale_stride_group=scale_i32.stride(0),
            num_k_tiles=num_k_tiles,
            fp8_max=fp8_max,
            eps=1e-10,
            QUANT_GROUP_SIZE=quant_group_size,
            CHUNKS_PER_HEAD=chunks_per_head,
            NOPE_DIM=nope_dim,
            HALF_ROPE=rope_dim // 2,
            num_stages=1,
            num_warps=1,
        )
        return out_buf_full[:, :num_tokens, :].contiguous(), scale_i32.view(torch.uint8).reshape(n_groups, -1)

    grid = (m_padded, n_groups * heads_per_group)
    kern[grid](
        o,
        positions,
        cos_sin_cache,
        out_buf,
        scale_i32,
        num_tokens,
        num_m_tiles,
        heads_per_group=heads_per_group,
        o_stride_token=o.stride(0),
        o_stride_head=o.stride(1),
        cache_stride_pos=cos_sin_cache.stride(0),
        out_stride_group=out_buf.stride(0),
        out_stride_token=out_buf.stride(1),
        scale_stride_group=scale_i32.stride(0),
        num_k_tiles=num_k_tiles,
        fp8_max=fp8_max,
        eps=1e-10,
        QUANT_GROUP_SIZE=quant_group_size,
        CHUNKS_PER_HEAD=chunks_per_head,
        NOPE_DIM=nope_dim,
        HALF_ROPE=rope_dim // 2,
        num_stages=1,
        num_warps=1,
    )
    return out_buf, scale_i32.view(torch.uint8).reshape(n_groups, -1)


def _get_woa_swizzled_weights(wo_a, n_groups: int, o_lora_rank: int):
    """Cache per-group column-major weight views and F8_128x4 swizzled UE8M0 scales on wo_a."""
    cached = getattr(wo_a, "_dsv41_woa_cudnn_cache", None)
    if cached is not None:
        return cached
    import torch

    w = wo_a.weight  # [n_groups, o_lora_rank, k] float8_e4m3fn
    ws = wo_a.weight_scale if hasattr(wo_a, "weight_scale") else wo_a.weight_scale_inv
    if w.dim() != 3 or int(w.shape[0]) != n_groups or int(w.shape[1]) != o_lora_rank:
        return None
    k = int(w.shape[2])
    if k % 128 != 0 or o_lora_rank % 128 != 0:
        return None

    # Convert fp32 power-of-two scale, float8_e8m0fnu, or uint8 UE8M0 -> uint8 UE8M0 [G, N, K//32]
    fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if ws.dtype == torch.float32:
        ws_u8 = ((ws.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    elif fp8_e8m0 is not None and ws.dtype == fp8_e8m0:
        ws_u8 = ws.contiguous().view(torch.uint8)
    elif ws.dtype == torch.uint8:
        ws_u8 = ws.contiguous()
    else:
        return None
    if ws_u8.shape != (n_groups, o_lora_rank, k // 32):
        return None

    w_cols = []
    w_sfs = []
    for g in range(n_groups):
        wg = w[g].contiguous()
        w_cols.append(wg.transpose(0, 1))  # [K, N] col-major view
        w_sfs.append(swizzle_packed_ue8m0_reference(ws_u8[g], o_lora_rank, k))
    cached = (w_cols, w_sfs)
    wo_a._dsv41_woa_cudnn_cache = cached
    return cached


def collect_prewarm_shapes(model, *, include_woa: bool = True) -> list[tuple[int, int]]:
    """Collect unique prefill MXFP8 (K, N) shapes from model modules for cuDNN plan prewarm.

    Skips KEEP_B12X_SHAPES, lm_head (N > 32768), and dspark_main_proj (K > 8192) which never
    execute at large prefill M (lm_head runs on logits_indices; dspark_main_proj is sliced to M<=128).
    """
    import torch

    shapes: set[tuple[int, int]] = set()
    for mod in model.modules():
        w = getattr(mod, "weight", None)
        if w is None or not isinstance(w, torch.Tensor):
            continue
        if w.ndim == 2 and w.dtype == torch.float8_e4m3fn and hasattr(mod, "weight_scale"):
            n, k = int(w.shape[0]), int(w.shape[1])
            if (
                k >= 128
                and n >= 32
                and k % 32 == 0
                and k <= 8192
                and n <= 32768
                and (k, n) not in KEEP_B12X_SHAPES
            ):
                shapes.add((k, n))
        elif include_woa and w.ndim == 3 and int(w.shape[0]) == 4:
            # wo_a grouped projection [4, o_lora_rank=1024, k=4096] (may still be bf16 before first call)
            n, k = int(w.shape[1]), int(w.shape[2])
            if k >= 128 and n >= 32 and k % 32 == 0 and k <= 8192 and n <= 32768:
                shapes.add((k, n))
    return sorted(shapes)


def prewarm_model_cudnn_plans(
    model,
    device=None,
    *,
    buckets: tuple[int, ...] = PREWARM_BUCKETS,
    stream=None,
) -> int:
    """Pre-build cuDNN MXFP8 execution plans for all static prefill M buckets so live prefill has 0 build stalls."""
    from contextlib import nullcontext
    import flashinfer
    import torch

    shapes = collect_prewarm_shapes(model, include_woa=woa_enabled())
    if not shapes or not buckets:
        return 0
    if device is None:
        device = next((p.device for p in model.parameters() if p.is_cuda), torch.device("cuda"))
    max_m = max(buckets)
    max_k = max(k for k, _ in shapes)
    max_n = max(n for _, n in shapes)
    max_k_padded = ((max_k // 32 + 3) // 4) * 4
    max_n_padded = ((max_n + 127) // 128) * 128

    t0 = time.monotonic()
    plans_built = 0
    stream_ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with stream_ctx:
        a_pool = torch.zeros((max_m * max_k,), dtype=torch.float8_e4m3fn, device=device)
        b_pool = torch.zeros((max_n * max_k,), dtype=torch.float8_e4m3fn, device=device)
        a_sf_pool = torch.full((max_m * max_k_padded,), 127, dtype=torch.uint8, device=device)
        b_sf_pool = torch.full((max_n_padded * max_k_padded,), 127, dtype=torch.uint8, device=device)
        out_pool = torch.empty((max_m * max_n,), dtype=torch.bfloat16, device=device)
        try:
            for k, n in shapes:
                k_padded = ((k // 32 + 3) // 4) * 4
                n_padded = ((n + 127) // 128) * 128
                b_view = b_pool[: n * k].view(n, k).transpose(0, 1)
                b_sf = b_sf_pool[: n_padded * k_padded]
                for m_b in buckets:
                    a_view = a_pool[: m_b * k].view(m_b, k)
                    a_sf = a_sf_pool[: m_b * k_padded]
                    out_view = out_pool[: m_b * n].view(m_b, n)
                    flashinfer.mm_mxfp8(
                        a_view,
                        b_view,
                        a_sf,
                        b_sf,
                        out=out_view,
                        out_dtype=torch.bfloat16,
                        backend="cudnn",
                    )
                    plans_built += 1
            torch.cuda.synchronize(device)
        finally:
            del a_pool, b_pool, a_sf_pool, b_sf_pool, out_pool
            torch.cuda.empty_cache()

    dt_ms = (time.monotonic() - t0) * 1000.0
    print(
        f"dsv41: prefill mxfp8 cudnn prewarm ok ({len(shapes)} shapes x {len(buckets)} buckets "
        f"= {plans_built} plans in {dt_ms:.1f} ms, buckets={list(buckets)})",
        flush=True,
    )
    return plans_built


def _install_dense() -> str:
    import torch
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutlassMxfp8LinearKernel,
    )
    from vllm.model_executor.layers.fusion.quant_activation import as_quantized_activation
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    cls = FlashInferCutlassMxfp8LinearKernel
    if getattr(cls.apply_weights, "_dsv41_prefill_cudnn", False):
        return "dense already installed"

    orig_apply = cls.apply_weights
    _STATE["dense_armed"] = True
    _STATE["dense_checked"] = False
    _STATE["min_m"] = min_m()

    def apply_weights(self, layer, x, bias=None):
        if not _STATE["dense_armed"] or torch.cuda.is_current_stream_capturing():
            return orig_apply(self, layer, x, bias)

        weight = layer.weight
        n, k = int(weight.shape[0]), int(weight.shape[1])
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            input_mxfp8, input_scale = qa.data, qa.scale
            out_dtype, input_shape = qa.orig_dtype, qa.orig_shape
            m = int(input_mxfp8.shape[0])
        else:
            out_dtype, input_shape = x.dtype, x.shape
            m = int(x.numel() // k) if k > 0 else 0

        backend = select_mm_backend(
            m, k, n, is_capturing=False, armed=_STATE["dense_armed"], threshold_m=_STATE["min_m"]
        )
        if backend != "cudnn":
            return orig_apply(self, layer, x, bias)

        try:
            if qa is None:
                input_mxfp8, input_scale = mxfp8_e4m3_quantize(
                    x.view(-1, k), is_sf_swizzled_layout=True
                )
            m_bucket = select_cudnn_bucket(m)
            a_pad, sf_pad = pad_mxfp8_for_cudnn(input_mxfp8, input_scale, m, m_bucket, k)
            w_contig = weight if weight.is_contiguous() else weight.contiguous()
            w_scale = layer.weight_scale
            output_pad = vllm_flashinfer.mm_mxfp8(
                a_pad,
                w_contig.t(),
                sf_pad,
                w_scale,
                out_dtype=out_dtype,
                backend="cudnn",
            )
            output = output_pad[:m]
            if not _STATE["dense_checked"]:
                ref = vllm_flashinfer.mm_mxfp8(
                    input_mxfp8,
                    w_contig.t(),
                    input_scale,
                    w_scale,
                    out_dtype=out_dtype,
                    backend="auto",
                )
                max_abs = float((output.float() - ref.float()).abs().max().item())
                if not torch.isfinite(output).all().item() or max_abs > 1e-2:
                    _disarm_dense(f"self-check mismatch M={m} M_b={m_bucket} K={k} N={n} max_abs={max_abs:.4e}")
                    output = ref
                else:
                    _STATE["dense_checked"] = True
                    print(
                        f"dsv41: prefill mxfp8 cudnn dense self-check ok (M={m}, M_b={m_bucket}, K={k}, N={n}, "
                        f"max_abs={max_abs:.2e}, min_m={_STATE['min_m']})",
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001
            _disarm_dense(repr(exc)[:240])
            return orig_apply(self, layer, x, bias)

        if bias is not None:
            output = output + bias
        return output.view((*input_shape[:-1], n))

    apply_weights._dsv41_prefill_cudnn = True
    apply_weights.__wrapped__ = orig_apply
    cls.apply_weights = apply_weights
    return (
        f"dense mm_mxfp8 cudnn armed (min_m={_STATE['min_m']}, "
        f"buckets={list(CUDNN_M_BUCKETS)}, keep_b12x={sorted(KEEP_B12X_SHAPES)})"
    )


WOA_CALLER_MODULES: tuple[str, ...] = (
    "vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse",
    "vllm.models.deepseek_v4_1.nvidia.flashmla",
    "vllm.models.deepseek_v4.nvidia.flashinfer_sparse",
    "vllm.models.deepseek_v4.nvidia.flashmla",
)


def rebind_woa_callers(wrapped_fn, orig_fn) -> int:
    """Rebind direct `from ...o_proj import deep_gemm_fp8_o_proj` bindings in already-loaded callers."""
    import sys

    rebound = 0
    for mod_name in WOA_CALLER_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, "deep_gemm_fp8_o_proj", None) is orig_fn:
            mod.deep_gemm_fp8_o_proj = wrapped_fn
            rebound += 1
    return rebound


def _install_woa() -> str:
    import flashinfer
    import torch
    from vllm.models.deepseek_v4.nvidia.ops import o_proj as o_proj_mod

    cur_fn = o_proj_mod.deep_gemm_fp8_o_proj
    if getattr(cur_fn, "_dsv41_woa_cudnn", False):
        n_reb = rebind_woa_callers(cur_fn, cur_fn.__wrapped__)
        return f"wo_a already installed (rebound {n_reb} caller(s))"

    orig_fn = cur_fn
    _STATE["woa_armed"] = True
    _STATE["woa_checked"] = False
    threshold_m = _STATE["min_m"]

    def deep_gemm_fp8_o_proj(
        o,
        positions,
        cos_sin_cache,
        wo_a,
        wo_b,
        *,
        n_groups: int,
        heads_per_group: int,
        nope_dim: int,
        rope_dim: int,
        o_lora_rank: int,
        einsum_recipe: tuple[int, int, int],
        tma_aligned_scales: bool,
    ):
        m = int(o.shape[0])
        fused = consume_fused_woa(o, positions, n_groups, heads_per_group, m)
        if (
            not _STATE["woa_armed"]
            or m < threshold_m
            or einsum_recipe != (1, 1, 32)
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

        # On first eager call per layer, fix_o_proj_woa_fp8 requants emulated BF16 wo_a in-place
        # to float8_e4m3fn [n_groups, o_lora_rank, k] + float32 weight_scale [n_groups, o_lora_rank, k//32].
        if wo_a.weight.dtype == torch.bfloat16 and hasattr(o_proj_mod, "_woa_try_requant"):
            o_proj_mod._woa_try_requant(wo_a, n_groups, o_lora_rank)

        if wo_a.weight.dtype != torch.float8_e4m3fn:
            return orig_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

        cached = _get_woa_swizzled_weights(wo_a, n_groups, o_lora_rank)
        if cached is None:
            return orig_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

        try:
            w_cols, w_sfs = cached
            if fused is not None:
                m_bucket, x_q_gtd, x_sf_g = fused
            else:
                m_bucket = select_cudnn_bucket(m)
                x_q_gtd, x_sf_g = fused_inv_rope_mxfp8_swizzled(
                    o, positions, cos_sin_cache,
                    n_groups=n_groups, heads_per_group=heads_per_group,
                    nope_dim=nope_dim, rope_dim=rope_dim, quant_group_size=32,
                    m_bucket=m_bucket,
                )
            z_g = torch.empty((n_groups, m_bucket, o_lora_rank), device=o.device, dtype=torch.bfloat16)
            for g in range(n_groups):
                flashinfer.mm_mxfp8(
                    x_q_gtd[g],
                    w_cols[g],
                    x_sf_g[g],
                    w_sfs[g],
                    out=z_g[g],
                    out_dtype=torch.bfloat16,
                    backend="cudnn",
                )
            z = z_g[:, :m, :].transpose(0, 1).contiguous()  # [M, n_groups, o_lora_rank]
            out = wo_b(z.flatten(1))

            if not _STATE["woa_checked"]:
                ref = orig_fn(
                    o, positions, cos_sin_cache, wo_a, wo_b,
                    n_groups=n_groups, heads_per_group=heads_per_group,
                    nope_dim=nope_dim, rope_dim=rope_dim,
                    o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                    tma_aligned_scales=tma_aligned_scales,
                )
                diff = out.float() - ref.float()
                max_abs = float(diff.abs().max().item())
                rms = float(torch.sqrt((diff * diff).mean()).item())
                ref_rms = float(torch.sqrt((ref.float() ** 2).mean()).item()) + 1e-12
                rel_rms = rms / ref_rms
                if not torch.isfinite(out).all().item() or rel_rms > 0.02:
                    _disarm_woa(f"self-check mismatch M={m} M_b={m_bucket} rel_rms={rel_rms:.4e} max_abs={max_abs:.4e}")
                    return ref
                _STATE["woa_checked"] = True
                print(
                    f"dsv41: prefill mxfp8 cudnn wo_a self-check ok (M={m}, M_b={m_bucket}, G={n_groups}, "
                    f"N={o_lora_rank}, rel_rms={rel_rms:.4e}, max_abs={max_abs:.4e})",
                    flush=True,
                )
            return out
        except Exception as exc:  # noqa: BLE001
            _disarm_woa(repr(exc)[:240])
            return orig_fn(
                o, positions, cos_sin_cache, wo_a, wo_b,
                n_groups=n_groups, heads_per_group=heads_per_group,
                nope_dim=nope_dim, rope_dim=rope_dim,
                o_lora_rank=o_lora_rank, einsum_recipe=einsum_recipe,
                tma_aligned_scales=tma_aligned_scales,
            )

    deep_gemm_fp8_o_proj._dsv41_woa_cudnn = True
    deep_gemm_fp8_o_proj.__wrapped__ = orig_fn
    o_proj_mod.deep_gemm_fp8_o_proj = deep_gemm_fp8_o_proj
    n_reb = rebind_woa_callers(deep_gemm_fp8_o_proj, orig_fn)
    return f"wo_a 4x mm_mxfp8 cudnn armed (min_m={threshold_m}, buckets={list(CUDNN_M_BUCKETS)}, rebound {n_reb} caller(s))"


def install_prewarm() -> str:
    """Wrap GPUModelRunner.capture_model to pre-build cuDNN MXFP8 plans for PREWARM_BUCKETS once at boot."""
    if not enabled() or not prewarm_enabled():
        return "prewarm disabled"

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    orig_capture = GPUModelRunner.capture_model
    if getattr(orig_capture, "_dsv41_cudnn_prewarm", False):
        return "prewarm already installed"

    def _capture_with_prewarm(self, *args, **kwargs):
        res = orig_capture(self, *args, **kwargs)
        if not _STATE["prewarm_done"] and getattr(self, "model", None) is not None:
            _STATE["prewarm_done"] = True
            try:
                prewarm_model_cudnn_plans(
                    self.model,
                    getattr(self, "device", None),
                    stream=getattr(self, "main_stream", None),
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"dsv41: prefill mxfp8 cudnn prewarm skipped ({exc!r})",
                    flush=True,
                )
        return res

    _capture_with_prewarm._dsv41_cudnn_prewarm = True
    _capture_with_prewarm.__wrapped__ = orig_capture
    GPUModelRunner.capture_model = _capture_with_prewarm
    return f"prewarm armed (buckets={list(PREWARM_BUCKETS)})"


def install_dense() -> str:
    """Install dense mm_mxfp8 cuDNN routing only (safe when o_proj is not yet imported)."""
    return _install_dense()


def install_woa() -> str:
    """Install/rebind wo_a 4x mm_mxfp8_cudnn across o_proj and all caller modules."""
    if not woa_enabled():
        return "wo_a disabled"
    _STATE["min_m"] = min_m()
    return _install_woa()


def install() -> str:
    """Install Track A1 dense + wo_a prefill MXFP8 cuDNN routing."""
    parts = [_install_dense()]
    if woa_enabled():
        parts.append(_install_woa())
    return "; ".join(parts)
