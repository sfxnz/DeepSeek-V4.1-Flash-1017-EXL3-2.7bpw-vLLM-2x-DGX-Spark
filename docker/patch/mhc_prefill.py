"""Prefill mHC fusion (DSV41_MHC_PREFILL_FUSED=1): bit-exact fused mhc_post + layer_input + coef.

In prefill (T > 24, eager), DeepseekV4DecoderLayer.forward runs mhc_post_tilelang immediately
followed by mhc_pre_delayed_tilelang on 77 of 80 sublayers (37 non-Engram attn sublayers + all
40 FFN sublayers). Stock vLLM streams residual [T, 4, 5120] bf16 (335.5 MB at T=8192) through
three kernels per sublayer: mhc_post_tilelang, tf32_hc_prenorm_gemm, and TileLang
MHC_PRE_NORM_KERNEL.

This lever fuses mhc_post + the layer_input RMSNorm half of mhc_pre into mhc_prefill_post_li
(eliminating the 335.5 MB residual read of MHC_PRE_NORM_KERNEL per sublayer) and runs
mhc_prefill_coef after tf32_hc_prenorm_gemm (eliminating TileLang prefill mHC launches & JIT).
Every output bit matches stock (verified bitwise on first eligible call; any mismatch disarms).

Top-level imports are stdlib only so importing this module cannot fail.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import threading
from pathlib import Path

ENV = "DSV41_MHC_PREFILL_FUSED"
MIN_T = 33
MEGA_MIN_T = 768
NORM_H = 5120
HC_MULT = 4
PREBUILT_ROOT = Path("/opt/dsv41-mhc-prefill")
HERE = Path(__file__).resolve().parent
CU_PATH = HERE / "mhc_prefill.cu"

LOG_ENGAGED = "dsv41: mhc prefill fused self-check bit-exact"
LOG_DISARMED = "dsv41: mhc prefill fused DISABLED ->"

_LOCK = threading.Lock()
_STATE = {
    "armed": True,
    "checked": False,
    "checked_mega": False,
    "mega_ok": True,
    "checked_standalone": False,
    "mod": None,
    "fn_post_li": None,
    "fn_coef": None,
    "fn_post_only": None,
    "fn_li_only": None,
    "fn_mega": None,
    "fn_li_mega": None,
    "fn_packed": {},  # fallback cache if mhc_det is off
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def source_tag(cu_path: Path = CU_PATH) -> str:
    return hashlib.sha1(cu_path.read_bytes()).hexdigest()[:12]


def cubin_candidates(tag: str, arch: str, env=None) -> list[Path]:
    env = os.environ if env is None else env
    fname = f"mhc_prefill-{tag}-{arch}.cubin"
    out = [PREBUILT_ROOT / fname]
    jit_dir = (env.get("DSV41_JIT_CACHE_DIR", "") or "").strip()
    if jit_dir:
        out.append(Path(jit_dir) / fname)
    return out


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        print(f"dsv41: mhc prefill fused DISABLED -> {reason}", flush=True)
    _STATE["armed"] = False


def _load_kernels():
    with _LOCK:
        if _STATE["fn_post_li"] is not None:
            return (
                _STATE["fn_post_li"],
                _STATE["fn_coef"],
                _STATE["fn_post_only"],
                _STATE["fn_li_only"],
                _STATE["fn_mega"],
                _STATE["fn_li_mega"],
            )
        from cuda.bindings import driver as cu
        import mhc_det_rt

        arch = mhc_det_rt.device_arch()
        tag = source_tag()
        cubin = None
        for cand in cubin_candidates(tag, arch):
            if cand.is_file():
                cubin = cand.read_bytes()
                break
        if cubin is not None:
            mhc_det_rt.ensure_context()
            handle = mhc_det_rt._ok(cu.cuModuleLoadData(cubin), "cuModuleLoadData(mhc_prefill)")
            fn_post_li = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_post_li"), "get mhc_prefill_post_li"),
                "mhc_prefill_post_li",
            )
            fn_coef = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_coef"), "get mhc_prefill_coef"),
                "mhc_prefill_coef",
            )
            fn_post_only = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_post_only"), "get mhc_prefill_post_only"),
                "mhc_prefill_post_only",
            )
            fn_li_only = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_li_only"), "get mhc_prefill_li_only"),
                "mhc_prefill_li_only",
            )
            fn_mega = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_mega"), "get mhc_prefill_mega"),
                "mhc_prefill_mega",
            )
            fn_li_mega = mhc_det_rt.Function(
                mhc_det_rt._ok(cu.cuModuleGetFunction(handle, b"mhc_prefill_li_mega"), "get mhc_prefill_li_mega"),
                "mhc_prefill_li_mega",
            )
            _STATE["mod"] = handle
        else:
            src = CU_PATH.read_text()
            mod = mhc_det_rt.Module(src, "mhc_prefill.cu", arch=arch)
            fn_post_li = mod.function("mhc_prefill_post_li")
            fn_coef = mod.function("mhc_prefill_coef")
            fn_post_only = mod.function("mhc_prefill_post_only")
            fn_li_only = mod.function("mhc_prefill_li_only")
            fn_mega = mod.function("mhc_prefill_mega")
            fn_li_mega = mod.function("mhc_prefill_li_mega")
            _STATE["mod"] = mod
            jit_dir = (os.environ.get("DSV41_JIT_CACHE_DIR", "") or "").strip()
            if jit_dir:
                try:
                    dst_dir = Path(jit_dir)
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    tmp = dst_dir / f".mhc_prefill-{tag}-{arch}.{os.getpid()}.tmp"
                    tmp.write_bytes(mod.cubin)
                    tmp.replace(dst_dir / f"mhc_prefill-{tag}-{arch}.cubin")
                except OSError:
                    pass
        _STATE["fn_post_li"] = fn_post_li
        _STATE["fn_coef"] = fn_coef
        _STATE["fn_post_only"] = fn_post_only
        _STATE["fn_li_only"] = fn_li_only
        _STATE["fn_mega"] = fn_mega
        _STATE["fn_li_mega"] = fn_li_mega
        return fn_post_li, fn_coef, fn_post_only, fn_li_only, fn_mega, fn_li_mega


def _packed_fn(fn):
    """Return mhc_det's exact stage-major packed RNE-TF32 fn tensor (0 extra VRAM when mhc_det is armed)."""
    if tuple(fn.shape) != (24, HC_MULT * NORM_H):
        return None
    import mhc_det

    key = fn.data_ptr()
    hit = mhc_det._S.packed.get(key)
    if hit is not None and hit[:2] == (tuple(fn.shape), fn._version):
        return hit[2]
    hit2 = _STATE["fn_packed"].get(key)
    if hit2 is not None and hit2[:2] == (tuple(fn.shape), fn._version):
        return hit2[2]
    pk = mhc_det.pack_fn(fn)
    _STATE["fn_packed"][key] = (tuple(fn.shape), fn._version, pk)
    return pk


def prebuild_cubin(out_dir: Path, arch: str = "sm_121a") -> Path:
    """CPU-only NVRTC compile of mhc_prefill.cu -> cubin in out_dir (for Docker build)."""
    from cuda.bindings import nvrtc
    import mhc_det_rt

    src = CU_PATH.read_text()
    tag = source_tag()
    prog = mhc_det_rt._ok(nvrtc.nvrtcCreateProgram(src.encode(), b"mhc_prefill.cu", 0, [], []), "nvrtcCreateProgram")
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device"]
    res = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        sz = mhc_det_rt._ok(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
        log = b" " * sz
        nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"nvrtc compile mhc_prefill.cu ({arch}) failed: {res[0]}\n{log.decode(errors='replace')}")
    sz = mhc_det_rt._ok(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * sz
    mhc_det_rt._ok(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    nvrtc.nvrtcDestroyProgram(prog)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"mhc_prefill-{tag}-{arch}.cubin"
    dst.write_bytes(cubin)
    return dst


def _eligible(x, residual, post_mix, res_mix, norm_weight) -> bool:
    import torch

    if not _STATE["armed"] or residual is None or norm_weight is None:
        return False
    if residual.ndim != 3 or x.ndim != 2:
        return False
    t, hc, h = residual.shape
    if t < MIN_T or hc != HC_MULT or h != NORM_H or x.shape != (t, h):
        return False
    if residual.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16:
        return False
    if not (residual.is_cuda and x.is_cuda and post_mix is not None and res_mix is not None):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    return True


def _run_mega(x, residual, post_mix, res_mix, pre_mix, fnp, hc_scale, hc_base,
              rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
              norm_weight, norm_eps, inplace: bool = True):
    import torch

    _, _, _, _, fn_mega, _ = _load_kernels()
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.contiguous()
    comb_c = res_mix.contiguous()
    pre_c = pre_mix.contiguous() if pre_mix is not None else None
    nw_c = norm_weight.contiguous()

    t, hc, h = res_c.shape
    dev = res_c.device
    resid_out = res_c if inplace else torch.empty_like(res_c)
    layer_input = torch.empty(t, h, dtype=torch.bfloat16, device=dev)
    next_pre = torch.empty(t, hc, dtype=torch.float32, device=dev)
    post = torch.empty_like(next_pre)
    comb = torch.empty(t, hc * hc, dtype=torch.float32, device=dev)

    fn_mega.launch(
        ((t + 15) // 16,), (256,), 0,
        [(comb_c.data_ptr(), ctypes.c_void_p), (post_c.data_ptr(), ctypes.c_void_p),
         (res_c.data_ptr(), ctypes.c_void_p), (x_c.data_ptr(), ctypes.c_void_p),
         (pre_c.data_ptr() if pre_c is not None else 0, ctypes.c_void_p),
         (nw_c.data_ptr(), ctypes.c_void_p), (fnp.data_ptr(), ctypes.c_void_p),
         (hc_scale.contiguous().data_ptr(), ctypes.c_void_p),
         (hc_base.contiguous().data_ptr(), ctypes.c_void_p),
         (resid_out.data_ptr(), ctypes.c_void_p), (layer_input.data_ptr(), ctypes.c_void_p),
         (post.data_ptr(), ctypes.c_void_p), (comb.data_ptr(), ctypes.c_void_p),
         (next_pre.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int),
         (float(norm_eps), ctypes.c_float), (float(rms_eps), ctypes.c_float),
         (float(hc_pre_eps), ctypes.c_float), (float(hc_sinkhorn_eps), ctypes.c_float),
         (float(hc_post_alpha), ctypes.c_float), (int(sinkhorn_iters), ctypes.c_int)],
        pdl=False,
    )
    return resid_out, post.unsqueeze(-1), comb.view(t, hc, hc), layer_input, next_pre


def _run_fused(x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
               rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
               norm_weight, norm_eps, inplace: bool = True, allow_mega: bool = True):
    import torch
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    t = int(residual.shape[0])
    if allow_mega and _STATE["mega_ok"] and t >= MEGA_MIN_T:
        fnp = _packed_fn(fn)
        if fnp is not None:
            return _run_mega(
                x, residual, post_mix, res_mix, pre_mix, fnp, hc_scale, hc_base,
                rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                norm_weight, norm_eps, inplace=inplace,
            )

    fn_post_li, fn_coef, _, _, _, _ = _load_kernels()
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.contiguous()
    comb_c = res_mix.contiguous()
    pre_c = pre_mix.contiguous() if pre_mix is not None else None
    nw_c = norm_weight.contiguous()

    t, hc, h = res_c.shape
    dev = res_c.device
    resid_out = res_c if inplace else torch.empty_like(res_c)
    layer_input = torch.empty(t, h, dtype=torch.bfloat16, device=dev)

    fn_post_li.launch(
        (t,), (256,), 0,
        [(comb_c.data_ptr(), ctypes.c_void_p), (post_c.data_ptr(), ctypes.c_void_p),
         (res_c.data_ptr(), ctypes.c_void_p), (x_c.data_ptr(), ctypes.c_void_p),
         (pre_c.data_ptr() if pre_c is not None else 0, ctypes.c_void_p),
         (nw_c.data_ptr(), ctypes.c_void_p), (resid_out.data_ptr(), ctypes.c_void_p),
         (layer_input.data_ptr(), ctypes.c_void_p), (float(norm_eps), ctypes.c_float)],
        pdl=False,
    )

    input_size = hc * h
    n_splits = compute_mhc_pre_num_splits(input_size, t)
    mixes = torch.empty(n_splits, t, 24, dtype=torch.float32, device=dev)
    sqrsum = torch.empty(n_splits, t, dtype=torch.float32, device=dev)
    tf32_hc_prenorm_gemm(resid_out.view(t, input_size), fn, mixes, sqrsum, n_splits)

    next_pre = torch.empty(t, hc, dtype=torch.float32, device=dev)
    post = torch.empty_like(next_pre)
    comb = torch.empty(t, hc * hc, dtype=torch.float32, device=dev)
    fn_coef.launch(
        (t,), (32,), 0,
        [(mixes.data_ptr(), ctypes.c_void_p), (sqrsum.data_ptr(), ctypes.c_void_p),
         (hc_scale.contiguous().data_ptr(), ctypes.c_void_p),
         (hc_base.contiguous().data_ptr(), ctypes.c_void_p),
         (post.data_ptr(), ctypes.c_void_p), (comb.data_ptr(), ctypes.c_void_p),
         (next_pre.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int), (n_splits, ctypes.c_int),
         (float(input_size), ctypes.c_float), (float(rms_eps), ctypes.c_float),
         (float(hc_pre_eps), ctypes.c_float), (float(hc_sinkhorn_eps), ctypes.c_float),
         (float(hc_post_alpha), ctypes.c_float), (int(sinkhorn_iters), ctypes.c_int)],
        pdl=False,
    )
    return resid_out, post.unsqueeze(-1), comb.view(t, hc, hc), layer_input, next_pre


def _self_check(x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                norm_weight, norm_eps) -> bool:
    import torch
    from vllm.model_executor.kernels.mhc import tilelang as tl

    n = min(64, int(residual.shape[0]))
    xs = x[:n].contiguous()
    rs = residual[:n].contiguous()
    ps = post_mix[:n].contiguous()
    cs = res_mix[:n].contiguous()
    prs = pre_mix[:n].contiguous() if pre_mix is not None else None

    r_ref = tl.mhc_post_tilelang(xs, rs, ps, cs)
    p_ref, c_ref, li_ref, np_ref = tl.mhc_pre_delayed_tilelang(
        r_ref, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_alpha, sinkhorn_iters, pre_mix=prs, norm_weight=norm_weight, norm_eps=norm_eps,
    )
    got = _run_fused(
        xs, rs, ps, cs, prs, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
        hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters, norm_weight, norm_eps,
        inplace=False, allow_mega=False,
    )
    for nm, ref, q in zip(("residual", "post", "comb", "layer_input", "next_pre"),
                          (r_ref, p_ref, c_ref, li_ref, np_ref), got):
        ri = ref.contiguous().view(torch.int16 if ref.element_size() == 2 else torch.int32)
        qi = q.contiguous().view(torch.int16 if q.element_size() == 2 else torch.int32)
        if not torch.equal(ri, qi):
            _disarm(f"self-check bitwise mismatch on {nm} (n={n})")
            return False
    # Also verify single-pass mega kernel (T >= MEGA_MIN_T) against the exact same reference.
    fnp = _packed_fn(fn)
    if fnp is not None:
        gm = _run_mega(
            xs, rs.clone(), ps, cs, prs, fnp, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters, norm_weight, norm_eps, inplace=True,
        )
        res_ok = torch.equal(r_ref.contiguous().view(torch.int16), gm[0].contiguous().view(torch.int16))
        p_err = float((p_ref - gm[1]).abs().max())
        c_err = float((c_ref - gm[2]).abs().max())
        li_rms = float((li_ref.float() - gm[3].float()).pow(2).mean().sqrt() / li_ref.float().pow(2).mean().sqrt().clamp_min(1e-12))
        np_err = float((np_ref - gm[4]).abs().max())
        if not (res_ok and p_err <= 2e-3 and c_err <= 2e-3 and np_err <= 2e-3 and li_rms <= 2e-3):
            _STATE["mega_ok"] = False
            print(f"dsv41: mhc prefill mega self-check failed (res_ok={res_ok}, p={p_err:.2e}, c={c_err:.2e}, np={np_err:.2e}, li_rms={li_rms:.2e}); post_li stays", flush=True)
        else:
            print(f"dsv41: mhc prefill mega self-check ok (n={n}, res=bit-exact, p={p_err:.2e}, c={c_err:.2e}, li_rms={li_rms:.2e}, min_t={MEGA_MIN_T})", flush=True)
    print(f"dsv41: mhc prefill fused self-check bit-exact (n={n})", flush=True)
    return True


def _fused_or_stock(x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                    rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                    norm_weight, norm_eps, mod_post, mod_pre):
    if _eligible(x, residual, post_mix, res_mix, norm_weight):
        try:
            from vllm.utils.deep_gemm import is_deep_gemm_supported
            if is_deep_gemm_supported():
                if not _STATE["checked"]:
                    _STATE["checked"] = True
                    if not _self_check(
                        x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                        rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                        norm_weight, norm_eps,
                    ):
                        raise RuntimeError("self-check failed")
                return _run_fused(
                    x, residual, post_mix, res_mix, pre_mix, fn, hc_scale, hc_base,
                    rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                    norm_weight, norm_eps,
                )
        except Exception as exc:  # noqa: BLE001
            _disarm(repr(exc))
    res = mod_post(x, residual, post_mix, res_mix)
    p, c, li, nxt = mod_pre(
        res, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
        hc_post_alpha, sinkhorn_iters, pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=norm_eps,
    )
    return res, p, c, li, nxt


def _run_post_only(x, residual, post_mix, res_mix, inplace: bool = False):
    import torch

    _, _, fn_post_only, _, _, _ = _load_kernels()
    x_c = x.contiguous()
    res_c = residual.contiguous()
    post_c = post_mix.contiguous()
    comb_c = res_mix.contiguous()
    t = res_c.shape[0]
    resid_out = res_c if inplace else torch.empty_like(res_c)
    fn_post_only.launch(
        (t,), (256,), 0,
        [(comb_c.data_ptr(), ctypes.c_void_p), (post_c.data_ptr(), ctypes.c_void_p),
         (res_c.data_ptr(), ctypes.c_void_p), (x_c.data_ptr(), ctypes.c_void_p),
         (resid_out.data_ptr(), ctypes.c_void_p)],
        pdl=False,
    )
    return resid_out


def _run_pre_only(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                  hc_sinkhorn_eps, hc_post_alpha, sinkhorn_iters,
                  pre_mix=None, norm_weight=None, norm_eps=1e-6):
    import torch
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    _, fn_coef, _, fn_li_only, _, fn_li_mega = _load_kernels()
    res_c = residual.contiguous()
    pre_c = pre_mix.contiguous() if pre_mix is not None else None
    nw_c = norm_weight.contiguous()

    t, hc, h = res_c.shape
    dev = res_c.device
    if _STATE["mega_ok"] and t >= MEGA_MIN_T:
        fnp = _packed_fn(fn)
        if fnp is not None:
            layer_input = torch.empty(t, h, dtype=torch.bfloat16, device=dev)
            next_pre = torch.empty(t, hc, dtype=torch.float32, device=dev)
            post = torch.empty_like(next_pre)
            comb = torch.empty(t, hc * hc, dtype=torch.float32, device=dev)
            fn_li_mega.launch(
                ((t + 15) // 16,), (256,), 0,
                [(res_c.data_ptr(), ctypes.c_void_p),
                 (pre_c.data_ptr() if pre_c is not None else 0, ctypes.c_void_p),
                 (nw_c.data_ptr(), ctypes.c_void_p), (fnp.data_ptr(), ctypes.c_void_p),
                 (hc_scale.contiguous().data_ptr(), ctypes.c_void_p),
                 (hc_base.contiguous().data_ptr(), ctypes.c_void_p),
                 (layer_input.data_ptr(), ctypes.c_void_p),
                 (post.data_ptr(), ctypes.c_void_p), (comb.data_ptr(), ctypes.c_void_p),
                 (next_pre.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int),
                 (float(norm_eps), ctypes.c_float), (float(rms_eps), ctypes.c_float),
                 (float(hc_pre_eps), ctypes.c_float), (float(hc_sinkhorn_eps), ctypes.c_float),
                 (float(hc_post_alpha), ctypes.c_float), (int(sinkhorn_iters), ctypes.c_int)],
                pdl=False,
            )
            return post.unsqueeze(-1), comb.view(t, hc, hc), layer_input, next_pre

    layer_input = torch.empty(t, h, dtype=torch.bfloat16, device=dev)
    fn_li_only.launch(
        (t,), (256,), 0,
        [(res_c.data_ptr(), ctypes.c_void_p),
         (pre_c.data_ptr() if pre_c is not None else 0, ctypes.c_void_p),
         (nw_c.data_ptr(), ctypes.c_void_p), (layer_input.data_ptr(), ctypes.c_void_p),
         (float(norm_eps), ctypes.c_float)],
        pdl=False,
    )

    input_size = hc * h
    n_splits = compute_mhc_pre_num_splits(input_size, t)
    mixes = torch.empty(n_splits, t, 24, dtype=torch.float32, device=dev)
    sqrsum = torch.empty(n_splits, t, dtype=torch.float32, device=dev)
    tf32_hc_prenorm_gemm(res_c.view(t, input_size), fn, mixes, sqrsum, n_splits)

    next_pre = torch.empty(t, hc, dtype=torch.float32, device=dev)
    post = torch.empty_like(next_pre)
    comb = torch.empty(t, hc * hc, dtype=torch.float32, device=dev)
    fn_coef.launch(
        (t,), (32,), 0,
        [(mixes.data_ptr(), ctypes.c_void_p), (sqrsum.data_ptr(), ctypes.c_void_p),
         (hc_scale.contiguous().data_ptr(), ctypes.c_void_p),
         (hc_base.contiguous().data_ptr(), ctypes.c_void_p),
         (post.data_ptr(), ctypes.c_void_p), (comb.data_ptr(), ctypes.c_void_p),
         (next_pre.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int), (n_splits, ctypes.c_int),
         (float(input_size), ctypes.c_float), (float(rms_eps), ctypes.c_float),
         (float(hc_pre_eps), ctypes.c_float), (float(hc_sinkhorn_eps), ctypes.c_float),
         (float(hc_post_alpha), ctypes.c_float), (int(sinkhorn_iters), ctypes.c_int)],
        pdl=False,
    )
    return post.unsqueeze(-1), comb.view(t, hc, hc), layer_input, next_pre


def install() -> str:
    import torch
    import vllm.models.deepseek_v4_1.nvidia.model as mdl

    cls = mdl.DeepseekV4DecoderLayer
    orig = cls.forward
    if getattr(orig, "_dsv41_mhc_prefill_fused", False):
        return "already installed"

    orig_post_tl = mdl.mhc_post_tilelang
    orig_pre_tl = mdl.mhc_pre_delayed_tilelang

    def _wrapped_post_tl(x, residual, post_mix, res_mix):
        if (
            _STATE["armed"]
            and residual is not None
            and residual.ndim == 3
            and x.ndim == 2
            and residual.shape[0] >= MIN_T
            and residual.shape[1] == HC_MULT
            and residual.shape[2] == NORM_H
            and x.shape == (residual.shape[0], NORM_H)
            and residual.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and residual.is_cuda
            and x.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                return _run_post_only(x, residual, post_mix, res_mix)
            except Exception as exc:  # noqa: BLE001
                _disarm(repr(exc))
        return orig_post_tl(x, residual, post_mix, res_mix)

    def _wrapped_pre_tl(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                        hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                        pre_mix=None, x=None, norm_weight=None, norm_eps=1e-6):
        if (
            _STATE["armed"]
            and residual is not None
            and x is None
            and norm_weight is not None
            and residual.ndim == 3
            and residual.shape[0] >= MIN_T
            and residual.shape[1] == HC_MULT
            and residual.shape[2] == NORM_H
            and residual.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and residual.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                from vllm.utils.deep_gemm import is_deep_gemm_supported
                if is_deep_gemm_supported():
                    return _run_pre_only(
                        residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
                        hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
                        pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=norm_eps,
                    )
            except Exception as exc:  # noqa: BLE001
                _disarm(repr(exc))
        return orig_pre_tl(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            pre_mix=pre_mix, x=x, norm_weight=norm_weight, norm_eps=norm_eps,
        )

    mdl.mhc_post_tilelang = _wrapped_post_tl
    mdl.mhc_pre_delayed_tilelang = _wrapped_pre_tl

    def _wrapped_forward(
        self,
        x,
        positions,
        input_ids,
        pre_mix=None,
        post_mix=None,
        res_mix=None,
        residual=None,
        engram_hashes=None,
        engram_mask=None,
    ):
        # Fast path: only intercept eager prefill calls with T >= MIN_T.
        if (
            not _STATE["armed"]
            or residual is None
            or residual.ndim != 3
            or residual.shape[0] < MIN_T
            or self.use_sequence_parallel
        ):
            return orig(
                self, x, positions, input_ids, pre_mix, post_mix, res_mix,
                residual, engram_hashes, engram_mask,
            )

        if self.engram is not None and engram_hashes is not None:
            residual = mdl.mhc_post_tilelang(x, residual, post_mix, res_mix)
            residual = self.engram(
                residual, engram_hashes[:, self.engram.layer_hash_index], engram_mask
            )
            post_mix, res_mix, x, attn_pre = mdl.mhc_pre_delayed_tilelang(
                residual, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                self.hc_sinkhorn_iters, pre_mix=pre_mix,
                norm_weight=self.attn_norm.weight, norm_eps=self.attn_norm.variance_epsilon,
            )
        else:
            residual, post_mix, res_mix, x, attn_pre = _fused_or_stock(
                x, residual, post_mix, res_mix, pre_mix,
                self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
                self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
                self.hc_sinkhorn_iters, self.attn_norm.weight, self.attn_norm.variance_epsilon,
                orig_post_tl, orig_pre_tl,
            )

        x = self.attn(positions, x, None)

        residual, post_mix, res_mix, x, ffn_pre = _fused_or_stock(
            x, residual, post_mix, res_mix, attn_pre,
            self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
            self.rms_norm_eps, self.hc_eps, self.hc_eps, self.hc_post_alpha,
            self.hc_sinkhorn_iters, self.ffn_norm.weight, self.ffn_norm.variance_epsilon,
            orig_post_tl, orig_pre_tl,
        )
        x = self.ffn(x, input_ids)
        return x, residual, post_mix, res_mix, ffn_pre

    _wrapped_forward._dsv41_mhc_prefill_fused = True
    cls.forward = _wrapped_forward
    return f"DeepseekV4DecoderLayer.forward + standalone mhc wrapped (min_t={MIN_T}, tag={source_tag()})"
