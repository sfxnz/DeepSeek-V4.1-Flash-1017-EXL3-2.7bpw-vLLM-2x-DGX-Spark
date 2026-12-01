#!/usr/bin/env python3
"""Blackwell sm_121a zero-padding MXFP4 MoE GEMV for DSpark draft layers.

DSV41_DSPARK_MXFP4_GEMV=1 routes DSpark's 3 MXFP4 MoE layers (E=128, topk=3,
H=5120, I_local=1152) at decode batch sizes (M <= 32) from DeepGemmFP4Experts
(which pads every active expert to 64/128 rows, moving ~123 MB/layer of padding
traffic at M=20) to the zero-padding fused Blackwell kernel in
dspark_mxfp4_moe.cu.

Reads DeepGemmFP4Experts' in-place packed weights (w1, w1_scale, w2, w2_scale)
with 0 MiB weight duplication, skips per_token_group_quant_fp8 (operates at
W4A16 precision, ~28x lower rel-RMS vs FP32 reference than W4A8 DeepGEMM),
fuses clamped SwiGLU + intermediate quantization, and captures cleanly into
DSpark's FULL CUDA graphs.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import sys
import threading
from pathlib import Path

ENV_FLAG = "DSV41_DSPARK_MXFP4_GEMV"
ENV_VERIFY = "DSV41_DSPARK_MXFP4_GEMV_VERIFY"
PREBUILT_ROOT = Path("/opt/dsv41-dspark-mxfp4-moe")
MODULE_PREFIX = "dsv41_dspark_mxfp4_moe_"
MAX_M = 32
MAX_PAIRS = 256
MAX_EXPERTS = 512

LOG_ENGAGED = "dsv41: dspark mxfp4 moe gemv armed"
LOG_DISARMED = "dsv41: dspark mxfp4 moe gemv DISABLED ->"

_EXT = None
_EXT_LOCK = threading.Lock()
_SCRATCH: dict[int, tuple] = {}
_VERIFIED = False
_DISARMED = False
_SKIP_LOGGED = False


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def _cu_path() -> Path:
    return Path(__file__).resolve().with_name("dspark_mxfp4_moe.cu")


def _src_tag() -> str:
    return hashlib.sha256(_cu_path().read_bytes()).hexdigest()[:12]


def _load_prebuilt(name: str):
    if not PREBUILT_ROOT.is_dir():
        return None
    for so in sorted(PREBUILT_ROOT.glob(f"{name}*.so")):
        spec = importlib.util.spec_from_file_location(name, so)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    return None


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _EXT_LOCK:
        if _EXT is not None:
            return _EXT
        name = f"{MODULE_PREFIX}{_src_tag()}"
        mod = _load_prebuilt(name)
        if mod is None:
            from torch.utils.cpp_extension import load

            cache_root = Path(os.environ.get("DSV41_JIT_CACHE_DIR") or "/tmp/dsv41-jit")
            build_dir = cache_root / name
            build_dir.mkdir(parents=True, exist_ok=True)
            mod = load(
                name=name,
                sources=[str(_cu_path())],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_121a,code=sm_121a",
                    "--use_fast_math",
                ],
                verbose=False,
            )
        _EXT = mod
        return mod


def prebuild(out_dir: str | Path = PREBUILT_ROOT) -> Path:
    """Compile the extension into out_dir at image build time."""
    from torch.utils.cpp_extension import load

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{MODULE_PREFIX}{_src_tag()}"
    load(
        name=name,
        sources=[str(_cu_path())],
        build_directory=str(out),
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_121a,code=sm_121a",
            "--use_fast_math",
        ],
        verbose=True,
    )
    sos = sorted(out.glob(f"{name}*.so"))
    if not sos:
        raise RuntimeError(f"prebuild produced no {name}*.so in {out}")
    return sos[0]


def _get_scratch(device, H: int, I: int):
    import torch

    dev_idx = device.index if device.index is not None else 0
    bufs = _SCRATCH.get(dev_idx)
    if bufs is not None:
        return bufs
    bufs = (
        torch.empty(3 * MAX_PAIRS + 2, dtype=torch.int32, device=device),
        torch.empty(MAX_PAIRS, dtype=torch.float32, device=device),
        torch.empty((MAX_M, H), dtype=torch.float16, device=device),
        torch.empty((MAX_M, H // 32), dtype=torch.float32, device=device),
        torch.empty((MAX_PAIRS, I), dtype=torch.float16, device=device),
        torch.empty((MAX_PAIRS, I // 32), dtype=torch.float32, device=device),
        torch.empty((MAX_M, H), dtype=torch.float32, device=device),
    )
    _SCRATCH[dev_idx] = bufs
    return bufs


def _reject_reason(
    impl,
    hidden_states,
    w1,
    w2,
    topk_ids,
    topk_weights,
    activation,
    expert_map,
    apply_router_weight_on_input: bool,
    shared_experts,
) -> str | None:
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import DeepGemmFP4Experts

    if _DISARMED:
        return "disarmed"
    experts = impl.fused_experts
    if not isinstance(experts, DeepGemmFP4Experts):
        return "not_dg_fp4"
    if type(impl.prepare_finalize).__name__ != "MoEPrepareAndFinalizeNoDPEPModular":
        return f"pf={type(impl.prepare_finalize).__name__}"
    if expert_map is not None:
        return "expert_map"
    if apply_router_weight_on_input:
        return "router_w_on_input"
    if shared_experts is not None and impl.prepare_finalize.supports_async():
        return "async_shared_experts"
    if activation != MoEActivation.SILU:
        return f"act={activation}"
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        return f"x_dtype={hidden_states.dtype}"
    if experts.w1_scale is None or experts.w2_scale is None:
        return "scales_none"
    if experts.w1_scale.dtype != torch.int32 or experts.w2_scale.dtype != torch.int32:
        return f"scale_dtype={experts.w1_scale.dtype},{experts.w2_scale.dtype}"
    M, H = hidden_states.shape
    E = w1.shape[0]
    I = w1.shape[1] // 2
    top_k = topk_ids.shape[1]
    if H != 5120 or I != 1152 or w1.shape[2] != H // 2 or w2.shape[1] != H or w2.shape[2] != I // 2:
        return f"shape=M{M},H{H},I{I},w1={tuple(w1.shape)},w2={tuple(w2.shape)}"
    if not (1 <= M <= MAX_M and E <= MAX_EXPERTS and M * top_k <= MAX_PAIRS):
        return f"bounds=M{M},E{E},topk{top_k}"
    return None


def install(env=None) -> str:
    env = os.environ if env is None else env
    if not enabled(env):
        return "off"
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl

    if getattr(FusedMoEKernelModularImpl.apply, "_dsv41_dspark_mxfp4", False):
        return "already installed"

    # Eagerly load/compile extension before CUDA graph capture starts.
    try:
        ext = _get_ext()
    except Exception as exc:  # noqa: BLE001
        print(f"dsv41: dspark mxfp4 moe gemv DISABLED -> build/load failed: {exc!r}", flush=True)
        return "disarmed"

    verify_first = (env.get(ENV_VERIFY, "1") or "1") != "0"
    stock_apply = FusedMoEKernelModularImpl.apply

    def apply(
        self,
        hidden_states,
        w1,
        w2,
        topk_ids,
        topk_weights,
        activation=None,
        global_num_experts: int = -1,
        expert_map=None,
        apply_router_weight_on_input: bool = False,
        shared_experts=None,
        shared_experts_input=None,
    ):
        global _VERIFIED, _DISARMED, _SKIP_LOGGED
        import torch
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        if activation is None:
            activation = MoEActivation.SILU

        reason = _reject_reason(
            self,
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            activation,
            expert_map,
            apply_router_weight_on_input,
            shared_experts,
        )
        if reason is not None:
            if (
                not _SKIP_LOGGED
                and reason not in ("not_dg_fp4", "disarmed")
                and not reason.startswith("bounds=")
                and not torch.cuda.is_current_stream_capturing()
            ):
                _SKIP_LOGGED = True
                print(f"dsv41: dspark mxfp4 moe bypass ({reason})", flush=True)
            return stock_apply(
                self,
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                apply_router_weight_on_input=apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

        experts = self.fused_experts
        x = hidden_states.contiguous()
        tids = topk_ids.to(torch.int32).contiguous() if topk_ids.dtype != torch.int32 else topk_ids.contiguous()
        tw = topk_weights.to(torch.float32).contiguous() if topk_weights.dtype != torch.float32 else topk_weights.contiguous()
        out = torch.empty_like(x)
        clamp = float(experts.gemm1_clamp_limit) if experts.gemm1_clamp_limit is not None else 0.0
        ws = _get_scratch(x.device, x.shape[1], w1.shape[1] // 2)

        ext.forward(
            x,
            w1.view(torch.int8),
            experts.w1_scale,
            w2.view(torch.int8),
            experts.w2_scale,
            tids,
            tw,
            out,
            ws[0],
            ws[1],
            ws[2],
            ws[3],
            ws[4],
            ws[5],
            ws[6],
            clamp,
        )

        # One-time eager numerical check against stock DeepGemmFP4Experts outside graph capture.
        if verify_first and not _VERIFIED and not torch.cuda.is_current_stream_capturing():
            ref = stock_apply(
                self,
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                apply_router_weight_on_input=apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
            a = out.float().flatten()
            b = ref.float().flatten()
            finite = bool(torch.isfinite(a).all().item())
            norm_b = float(b.norm().item())
            cos = 1.0 if norm_b == 0.0 else float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
            if not finite or cos < 0.98:
                _DISARMED = True
                print(
                    f"{LOG_DISARMED} self-check failed (M={x.shape[0]} finite={finite} cos={cos:.5f})",
                    flush=True,
                )
                return ref
            _VERIFIED = True
            print(
                f"dsv41: dspark mxfp4 moe gemv verified vs DeepGemmFP4Experts (M={x.shape[0]} cos={cos:.5f})",
                flush=True,
            )

        return out

    apply._dsv41_dspark_mxfp4 = True
    FusedMoEKernelModularImpl.apply = apply
    print(f"dsv41: dspark mxfp4 moe gemv armed (H=5120 I=1152 M<={MAX_M} tag={_src_tag()})", flush=True)
    return "armed"


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "prebuild":
        out = sys.argv[2] if len(sys.argv) >= 3 else PREBUILT_ROOT
        so = prebuild(out)
        print(f"prebuilt {so}")
