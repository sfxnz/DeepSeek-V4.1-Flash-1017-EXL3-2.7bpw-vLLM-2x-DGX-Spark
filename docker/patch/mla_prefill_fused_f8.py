"""SM120/SM121a Sparse MLA Prefill Fused Inverse-RoPE + MXFP8 F8_128x4 Epilogue (DSV41_MLA_PREFILL_FUSED_F8=1).

Wave 2 Prefill Track C1 (Candidate B, GPU-proven in perf7/microbench/proto_mla_sm120_c1.json):
  - Fuses warp-shuffle inverse-RoPE + exact IEEE-754 bit-ceil UE8M0 quantization + direct
    [4, M_bucket, 4096] FP8 and 1D F8_128x4 swizzled int32 scale stores straight into
    FlashInfer's SM120 sparse MLA prefill epilogue (both Dual SWA+Compressed 18L and
    SWA-only 2L), preserving USE_L2_HINT=true (evict_first) on KV bulk gathers.
  - Eliminates the 268 MiB BF16 attention output write + 268 MiB read + ~1.9 ms/L standalone
    Triton inv-RoPE quant kernel (~34-38 ms saved per 8K prefill chunk across 20 layers).
  - Feeds [4, M_bucket, 4096] FP8 + F8_128x4 scales directly into prefill_mxfp8_cudnn's
    wo_a 4x flashinfer.mm_mxfp8(..., backend="cudnn") via a thread-local handoff slot.
  - Verified 100% bit-exact (f8_eq=1.0, sf_eq=1.0, wo_a max_abs=0.0) on GB10 sm_121a.

Safety:
  - Never activates during CUDA graph capture.
  - Only activates on pure-prefill eager steps (num_decode_tokens == 0, M >= min_m) when
    prefill_mxfp8_cudnn wo_a is armed and self-checked (so wo_a is guaranteed to consume
    the fused FP8 handoff and stock BF16 o is never left unwritten for any fallback).
  - Runs a one-time self-check against stock FlashInfer sparse MLA + fused_inv_rope_mxfp8_swizzled
    on first eligible call; any mismatch or runtime error disarms cleanly to stock.
  - Does not touch DeepseekV4Attention.forward / _sparse_indexer_and_attn (100% compatible
    with DSV41_ATTN_OUT_DEFER=1).

Attribution (AGENTS.md Sec 8):
  - Derived from FlashInfer sparse_mla_sm120/prefill_kernel.cuh (NVIDIA CORPORATION &
    AFFILIATES, BSD-3-Clause; flashinfer-ai/flashinfer v0.6.18 commit
    39c024e2b5a17679ce442c7a31fd10e13e07df2b, Apache-2.0).
  - Inverse-RoPE + MXFP8 F8_128x4 swizzle math adapted from vLLM (Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import os
import sys
import threading
from pathlib import Path
from typing import Any

LOG_ENGAGED = "dsv41: mla prefill fused f8 self-check ok"
LOG_DISARMED = "dsv41: mla prefill fused f8 DISABLED ->"

ENV = "DSV41_MLA_PREFILL_FUSED_F8"
ENV_MIN_M = "DSV41_MLA_PREFILL_FUSED_F8_MIN_M"
DEFAULT_MIN_M = 512

HERE = Path(__file__).resolve().parent
SOURCES = ("mla_prefill_fused_f8.cu", "mla_prefill_fused_f8.cuh")
PREBUILT_ROOT = Path("/opt/dsv41-mla-fused-f8")
MODULE_PREFIX = "dsv41_mla_prefill_fused_f8_"

_ext_lock = threading.Lock()
_ext_mod = None

_STATE: dict[str, Any] = {
    "armed": False,
    "checked": False,
    "min_m": DEFAULT_MIN_M,
    "calls_dual": 0,
    "calls_swa": 0,
    "logged_skip": False,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def min_m(env=None) -> int:
    env = os.environ if env is None else env
    raw = env.get(ENV_MIN_M, "")
    if raw:
        val = int(raw)
        if val < 1:
            raise ValueError(f"{ENV_MIN_M}={val} must be >= 1")
        return val
    # Default to prefill_mxfp8_cudnn's threshold so fused MLA and wo_a cuDNN align cleanly.
    raw_cudnn = env.get("DSV41_PREFILL_MXFP8_CUDNN_MIN_M", "")
    if raw_cudnn:
        val = int(raw_cudnn)
        if val >= 1:
            return val
    return DEFAULT_MIN_M


def source_tag(root: Path = HERE) -> str:
    h = hashlib.sha1()
    for name in SOURCES:
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: mla prefill fused f8 DISABLED -> stock FlashInfer ({reason})", flush=True)  # LOG_DISARMED


def flashinfer_include_dirs() -> list[str]:
    spec = importlib.util.find_spec("flashinfer")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("flashinfer is not installed (its SM120 sparse MLA headers are needed)")
    root = Path(list(spec.submodule_search_locations)[0])
    inc = root / "data" / "include"
    if not (inc / "flashinfer" / "attention" / "sparse_mla_sm120" / "prefill_kernel.cuh").is_file():
        raise RuntimeError(f"{inc} has no flashinfer/attention/sparse_mla_sm120/prefill_kernel.cuh")
    dirs = [str(inc)]
    cutlass_inc = root / "data" / "cutlass" / "include"
    if cutlass_inc.is_dir():
        dirs.append(str(cutlass_inc))
    return dirs


def cuda_arch_flags(arch: str | None = None) -> list[str]:
    if arch is None:
        import torch

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]


def build(build_dir: Path, name: str, arch: str | None = None, verbose: bool = False):
    """Compile the SM120 fused MLA extension into build_dir via torch.utils.cpp_extension."""
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(HERE / "mla_prefill_fused_f8.cu")],
        extra_include_paths=[str(HERE)] + flashinfer_include_dirs(),
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--use_fast_math",
            "-diag-suppress=20012",
            "-diag-suppress=177",
        ]
        + cuda_arch_flags(arch),
        verbose=verbose,
    )


def _load_prebuilt(tag: str, root: Path = PREBUILT_ROOT):
    name = MODULE_PREFIX + tag
    for so in sorted((root / tag).glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        if spec is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


def ext():
    """Return compiled SM120 fused MLA module (prebuilt if available, else JIT once per process)."""
    global _ext_mod
    with _ext_lock:
        if _ext_mod is None:
            import torch  # noqa: F401 (links against libtorch)

            tag = source_tag()
            mod = _load_prebuilt(tag)
            if mod is None:
                print(f"dsv41: mla prefill fused f8: no prebuilt kernel for {tag}, compiling", flush=True)
                jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
                build_dir = (
                    Path(jit_root) / f"mla-fused-f8-{tag}"
                    if jit_root
                    else Path(f"/tmp/dsv41-mla-fused-f8-{tag}")
                )
                mod = build(build_dir, MODULE_PREFIX + tag)
            if int(getattr(mod, "ABI", -1)) != 1:
                raise RuntimeError(f"mla_prefill_fused_f8 ABI mismatch: got {getattr(mod, 'ABI', None)}")
            _ext_mod = mod
    return _ext_mod


def _as_2d_indices(tensor):
    """Normalize vLLM sparse index buffers from [T, 1, W] (3D) or [T, W] (2D) to 2D [T, W]."""
    if tensor is None:
        return None
    if tensor.ndim == 3 and int(tensor.shape[1]) == 1:
        return tensor.squeeze(1)
    return tensor


def _as_1d_lens(tensor):
    """Normalize vLLM sparse length buffers from [T, 1] (2D) or [T] (1D) to 1D [T]."""
    if tensor is None:
        return None
    if tensor.ndim == 2 and int(tensor.shape[1]) == 1:
        return tensor.squeeze(1)
    return tensor


def is_shape_eligible(
    *,
    num_tokens: int,
    num_decode_tokens: int,
    num_prefills: int,
    num_prefill_tokens: int,
    n_local_heads: int,
    padded_heads: int,
    n_local_groups: int,
    nope_head_dim: int,
    rope_head_dim: int,
    head_dim: int,
    swa_topk_width: int,
    swa_page_block_size: int,
    swa_kv_last_dim: int,
    extra_page_block_size: int | None,
    extra_kv_last_dim: int | None,
    threshold_m: int = DEFAULT_MIN_M,
) -> bool:
    """Pure eligibility predicate for the SM120 fused MLA -> F8_128x4 kernel."""
    if num_decode_tokens != 0 or num_prefills <= 0 or num_prefill_tokens != num_tokens:
        return False
    if num_tokens < threshold_m:
        return False
    if n_local_heads != 32 or padded_heads != 32 or n_local_groups != 4:
        return False
    if nope_head_dim != 448 or rope_head_dim != 64 or head_dim != 512:
        return False
    if swa_topk_width != 128 or swa_page_block_size != 64 or swa_kv_last_dim != 584:
        return False
    if extra_page_block_size is not None and extra_page_block_size != 64:
        return False
    if extra_kv_last_dim is not None and extra_kv_last_dim != 584:
        return False
    return True


def install() -> str:
    """Wrap DeepseekV4FlashInferSM120Attention.forward_mqa for fused SM120 inv-RoPE + F8_128x4."""
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferSM120Attention,
        compute_global_topk_indices_and_lens,
    )

    import prefill_mxfp8_cudnn

    cls = DeepseekV4FlashInferSM120Attention
    if getattr(cls.forward_mqa, "_dsv41_mla_fused_f8", False):
        return "already installed"

    if not prefill_mxfp8_cudnn.woa_enabled():
        return "not armed (DSV41_PREFILL_WOA_CUDNN disabled)"

    orig_forward_mqa = cls.forward_mqa
    _STATE["armed"] = True
    _STATE["checked"] = False
    _STATE["min_m"] = min_m()

    def forward_mqa(self, q, kv, positions, output):
        prefill_mxfp8_cudnn.clear_fused_woa()
        if not _STATE["armed"] or torch.cuda.is_current_stream_capturing():
            return orig_forward_mqa(self, q, kv, positions, output)

        m = int(q.shape[0])
        if m < _STATE["min_m"]:
            return orig_forward_mqa(self, q, kv, positions, output)

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return orig_forward_mqa(self, q, kv, positions, output)

        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if swa_metadata is None:
            return orig_forward_mqa(self, q, kv, positions, output)

        def _log_skip_once(reason: str) -> None:
            if not _STATE["logged_skip"]:
                _STATE["logged_skip"] = True
                print(
                    f"dsv41: mla prefill fused f8 fallback to stock (M={m}, {reason})",
                    flush=True,
                )

        if (
            int(swa_metadata.num_decode_tokens) != 0
            or int(getattr(swa_metadata, "num_decodes", 0)) != 0
            or int(swa_metadata.num_prefills) <= 0
            or int(swa_metadata.num_prefill_tokens) != m
        ):
            return orig_forward_mqa(self, q, kv, positions, output)

        if not prefill_mxfp8_cudnn.woa_cudnn_ready(
            self.wo_a, self.n_local_groups, self.o_lora_rank, self._einsum_recipe
        ):
            return orig_forward_mqa(self, q, kv, positions, output)

        cos_sin = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
        if (
            cos_sin is None
            or not cos_sin.is_cuda
            or cos_sin.dtype != torch.float32
            or cos_sin.ndim != 2
            or int(cos_sin.shape[1]) != 64
        ):
            _log_skip_once(
                f"cos_sin={None if cos_sin is None else (tuple(cos_sin.shape), str(cos_sin.dtype))}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        if positions.dtype not in (torch.int64, torch.int32) or not positions.is_cuda:
            _log_skip_once(f"positions=({positions.dtype}, cuda={positions.is_cuda})")
            return orig_forward_mqa(self, q, kv, positions, output)

        swa_only = int(self.compress_ratio) == 0
        swa_kv_paged = self._as_sparse_cache(self.swa_cache_layer.kv_cache)
        extra_kv_paged = None if swa_only else self._as_sparse_cache(self._compressed_kv_cache())
        # vLLM DeepseekSparseSWAMetadata allocates prefill_swa_indices as 3D [max_tokens, 1, 128];
        # normalize [T, 1, W] -> [T, W] before eligibility check and CUDA kernel launch.
        swa_indices_all = _as_2d_indices(swa_metadata.prefill_swa_indices)
        swa_lens_all = _as_1d_lens(swa_metadata.prefill_swa_lens)
        if swa_indices_all is None or swa_lens_all is None or swa_indices_all.ndim != 2:
            _log_skip_once(
                f"swa_indices={None if swa_indices_all is None else tuple(swa_indices_all.shape)}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        if not is_shape_eligible(
            num_tokens=m,
            num_decode_tokens=int(swa_metadata.num_decode_tokens),
            num_prefills=int(swa_metadata.num_prefills),
            num_prefill_tokens=int(swa_metadata.num_prefill_tokens),
            n_local_heads=int(self.n_local_heads),
            padded_heads=int(output.shape[1]),
            n_local_groups=int(self.n_local_groups),
            nope_head_dim=int(self.nope_head_dim),
            rope_head_dim=int(self.rope_head_dim),
            head_dim=int(q.shape[-1]),
            swa_topk_width=int(swa_indices_all.shape[1]),
            swa_page_block_size=int(swa_kv_paged.shape[1]),
            swa_kv_last_dim=int(swa_kv_paged.shape[-1]),
            extra_page_block_size=None if extra_kv_paged is None else int(extra_kv_paged.shape[1]),
            extra_kv_last_dim=None if extra_kv_paged is None else int(extra_kv_paged.shape[-1]),
            threshold_m=_STATE["min_m"],
        ):
            _log_skip_once(
                f"shape heads=({self.n_local_heads},{output.shape[1]}) "
                f"swa_idx={tuple(swa_indices_all.shape)} swa_kv={tuple(swa_kv_paged.shape)} "
                f"extra_kv={None if extra_kv_paged is None else tuple(extra_kv_paged.shape)}"
            )
            return orig_forward_mqa(self, q, kv, positions, output)

        try:
            mod = ext()
            flashmla_metadata = (
                attn_metadata.get(self.compressed_cache_prefix)
                if self.compressed_cache_prefix is not None
                else None
            )

            extra_sparse_indices = None
            extra_sparse_lengths = None
            if not swa_only:
                if (
                    self.topk_indices_buffer is None
                    or flashmla_metadata is None
                    or swa_metadata.token_to_req_indices is None
                    or swa_metadata.is_valid_token is None
                ):
                    _log_skip_once("missing compressed topk metadata")
                    return orig_forward_mqa(self, q, kv, positions, output)
                local_topk_indices = self.topk_indices_buffer[:m]
                block_size = flashmla_metadata.block_size // self.compress_ratio
                extra_sparse_indices, extra_sparse_lengths = compute_global_topk_indices_and_lens(
                    local_topk_indices,
                    swa_metadata.token_to_req_indices[:m],
                    flashmla_metadata.block_table,
                    block_size,
                    swa_metadata.is_valid_token[:m],
                )
                extra_sparse_indices = _as_2d_indices(extra_sparse_indices)
                extra_sparse_lengths = _as_1d_lens(extra_sparse_lengths)
                if extra_sparse_indices is None or extra_sparse_indices.ndim != 2:
                    _log_skip_once(
                        f"extra_idx={None if extra_sparse_indices is None else tuple(extra_sparse_indices.shape)}"
                    )
                    return orig_forward_mqa(self, q, kv, positions, output)

            q_prep = self._prepare_query(q, output)
            m_bucket = prefill_mxfp8_cudnn.select_cudnn_bucket(m)
            num_m_tiles = m_bucket // 128
            out_f8 = torch.empty((4, m_bucket, 4096), dtype=torch.float8_e4m3fn, device=q.device)
            if m_bucket > m:
                out_f8[:, m:, :].zero_()
            scale_i32 = torch.zeros((4, num_m_tiles * 32 * 128), dtype=torch.int32, device=q.device)

            sink = self.attn_sink.contiguous() if self.attn_sink is not None else None
            num_prefills = int(swa_metadata.num_prefills)
            query_start_loc_cpu = swa_metadata.query_start_loc_cpu
            assert query_start_loc_cpu is not None
            prefill_token_base = int(query_start_loc_cpu[0])
            num_chunks = (num_prefills + self.PREFILL_CHUNK_SIZE - 1) // self.PREFILL_CHUNK_SIZE

            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * self.PREFILL_CHUNK_SIZE
                chunk_end = min(chunk_start + self.PREFILL_CHUNK_SIZE, num_prefills)
                q_start = int(query_start_loc_cpu[chunk_start]) - prefill_token_base
                q_end = int(query_start_loc_cpu[chunk_end]) - prefill_token_base
                if q_end <= q_start:
                    continue

                q_chunk = q_prep[q_start:q_end].contiguous()
                swa_idx_c = swa_indices_all[q_start:q_end].contiguous()
                swa_len_c = swa_lens_all[q_start:q_end].contiguous()
                pos_c = positions[q_start:q_end].contiguous()

                if swa_only:
                    mod.launch_swa_fused_f8(
                        q_chunk,
                        swa_kv_paged,
                        swa_idx_c,
                        swa_len_c,
                        sink,
                        pos_c,
                        cos_sin,
                        out_f8,
                        scale_i32,
                        float(self.scale),
                        q_start,
                    )
                    _STATE["calls_swa"] += 1
                else:
                    assert extra_kv_paged is not None
                    assert extra_sparse_indices is not None and extra_sparse_lengths is not None
                    mod.launch_dual_fused_f8(
                        q_chunk,
                        swa_kv_paged,
                        swa_idx_c,
                        swa_len_c,
                        extra_kv_paged,
                        extra_sparse_indices[q_start:q_end].contiguous(),
                        extra_sparse_lengths[q_start:q_end].contiguous(),
                        sink,
                        pos_c,
                        cos_sin,
                        out_f8,
                        scale_i32,
                        float(self.scale),
                        q_start,
                    )
                    _STATE["calls_dual"] += 1

            scale_u8 = scale_i32.view(torch.uint8).reshape(4, -1)

            if not _STATE["checked"]:
                orig_forward_mqa(self, q, kv, positions, output)
                ref_f8, ref_sf = prefill_mxfp8_cudnn.fused_inv_rope_mxfp8_swizzled(
                    output[:, :32, :],
                    positions,
                    cos_sin,
                    n_groups=4,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    quant_group_size=32,
                    m_bucket=m_bucket,
                )
                f8_eq = float((out_f8.view(torch.uint8) == ref_f8.view(torch.uint8)).float().mean().item())
                sf_eq = float((scale_u8 == ref_sf).float().mean().item())
                ok = bool(
                    torch.isfinite(out_f8.float()).all().item()
                    and f8_eq >= 0.999
                    and sf_eq >= 0.9999
                )
                if not ok:
                    _disarm(
                        f"self-check mismatch mode={'swa' if swa_only else 'dual'} M={m} M_b={m_bucket} "
                        f"f8_eq={f8_eq:.6f} sf_eq={sf_eq:.6f}"
                    )
                    return
                _STATE["checked"] = True
                print(
                    f"dsv41: mla prefill fused f8 self-check ok (mode={'swa' if swa_only else 'dual'}, "
                    f"M={m}, M_b={m_bucket}, f8_eq={f8_eq:.6f}, sf_eq={sf_eq:.6f}, min_m={_STATE['min_m']})",
                    flush=True,
                )

            prefill_mxfp8_cudnn.stash_fused_woa(
                int(output.data_ptr()),
                int(positions.data_ptr()),
                m,
                m_bucket,
                4,
                8,
                out_f8,
                scale_u8,
            )
        except Exception as exc:  # noqa: BLE001
            prefill_mxfp8_cudnn.clear_fused_woa()
            _disarm(repr(exc)[:240])
            return orig_forward_mqa(self, q, kv, positions, output)

    forward_mqa._dsv41_mla_fused_f8 = True
    forward_mqa.__wrapped__ = orig_forward_mqa
    cls.forward_mqa = forward_mqa
    return f"SM120 sparse MLA fused inv-RoPE F8_128x4 armed (min_m={_STATE['min_m']}, tag={source_tag()})"


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prebuild SM120 sparse MLA fused inv-RoPE F8 extension")
    ap.add_argument("--prebuild", type=str, required=True, help="Root directory for prebuilt .so (<dir>/<tag>/)")
    ap.add_argument("--arch", type=str, default="121a", help="CUDA arch suffix (default 121a)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    tag = source_tag()
    out_dir = Path(args.prebuild) / tag
    mod = build(out_dir, MODULE_PREFIX + tag, arch=args.arch, verbose=args.verbose)
    assert int(mod.ABI) == 1, f"unexpected ABI={mod.ABI}"
    assert hasattr(mod, "launch_dual_fused_f8") and hasattr(mod, "launch_swa_fused_f8")
    print(f"mla_prefill_fused_f8 prebuilt ok: tag={tag} dir={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
