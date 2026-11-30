#!/usr/bin/env python3
"""Standalone GPU check + timing for T2-3 mhc_prefill_fused (mhc_prefill.cu) vs stock prefill mHC.

Compares:
  stock : mhc_post_tilelang + mhc_pre_delayed_tilelang (DeepGEMM tf32_hc_prenorm_gemm + TileLang MHC_PRE_NORM_KERNEL)
  fused : mhc_prefill_post_li + tf32_hc_prenorm_gemm + mhc_prefill_coef (eliminates 335 MB residual read + TileLang)

Checks bit-exactness of all 5 outputs (residual, post_mix, comb_mix, layer_input, next_pre_mix)
and measures median ms/sublayer (and 40-sublayer 8K chunk delta) at T = 64, 512, 2048, 4096, 8192.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docker/patch"))

import mhc_det_rt  # noqa: E402

RMS_EPS, HC_EPS, POST_ALPHA, SINKHORN = 1e-20, 1e-6, 2.0, 20


def load_mod():
    src = (ROOT / "docker/patch/mhc_prefill.cu").read_text()
    mod = mhc_det_rt.Module(src, "mhc_prefill.cu")
    return mod.function("mhc_prefill_post_li"), mod.function("mhc_prefill_coef")


def run_fused(fn_post_li, fn_coef, x_sub, resid_prev, post_prev, comb_prev, pre_prev,
              fn_w, hc_scale, hc_base, norm_w):
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    t, hc, h = resid_prev.shape
    dev = resid_prev.device
    resid_out = torch.empty_like(resid_prev)
    layer_input = torch.empty(t, h, dtype=torch.bfloat16, device=dev)
    fn_post_li.launch(
        (t,), (256,), 0,
        [(comb_prev.data_ptr(), ctypes.c_void_p), (post_prev.data_ptr(), ctypes.c_void_p),
         (resid_prev.data_ptr(), ctypes.c_void_p), (x_sub.data_ptr(), ctypes.c_void_p),
         (pre_prev.data_ptr() if pre_prev is not None else 0, ctypes.c_void_p),
         (norm_w.data_ptr(), ctypes.c_void_p), (resid_out.data_ptr(), ctypes.c_void_p),
         (layer_input.data_ptr(), ctypes.c_void_p), (float(RMS_EPS), ctypes.c_float)],
        pdl=False,
    )
    input_size = hc * h
    n_splits = compute_mhc_pre_num_splits(input_size, t)
    mixes = torch.empty(n_splits, t, 24, dtype=torch.float32, device=dev)
    sqrsum = torch.empty(n_splits, t, dtype=torch.float32, device=dev)
    tf32_hc_prenorm_gemm(resid_out.view(t, input_size), fn_w, mixes, sqrsum, n_splits)
    next_pre = torch.empty(t, hc, dtype=torch.float32, device=dev)
    post = torch.empty_like(next_pre)
    comb = torch.empty(t, hc * hc, dtype=torch.float32, device=dev)
    fn_coef.launch(
        (t,), (32,), 0,
        [(mixes.data_ptr(), ctypes.c_void_p), (sqrsum.data_ptr(), ctypes.c_void_p),
         (hc_scale.data_ptr(), ctypes.c_void_p), (hc_base.data_ptr(), ctypes.c_void_p),
         (post.data_ptr(), ctypes.c_void_p), (comb.data_ptr(), ctypes.c_void_p),
         (next_pre.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int), (n_splits, ctypes.c_int),
         (float(input_size), ctypes.c_float), (float(RMS_EPS), ctypes.c_float),
         (float(HC_EPS), ctypes.c_float), (float(HC_EPS), ctypes.c_float),
         (float(POST_ALPHA), ctypes.c_float), (int(SINKHORN), ctypes.c_int)],
        pdl=False,
    )
    return resid_out, post.unsqueeze(-1), comb.view(t, hc, hc), layer_input, next_pre


def run_stock(x_sub, resid_prev, post_prev, comb_prev, pre_prev, fn_w, hc_scale, hc_base, norm_w):
    from vllm.model_executor.kernels.mhc import tilelang as tl

    resid = tl.mhc_post_tilelang(x_sub, resid_prev, post_prev, comb_prev)
    post, comb, li, nxt = tl.mhc_pre_delayed_tilelang(
        resid, fn_w, hc_scale, hc_base, RMS_EPS, HC_EPS, HC_EPS, POST_ALPHA, SINKHORN,
        pre_mix=pre_prev, norm_weight=norm_w, norm_eps=RMS_EPS,
    )
    return resid, post, comb, li, nxt


def bench(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="64,512,2048,4096,8192")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    fn_post_li, fn_coef = load_mod()
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(42)
    fn_w = torch.randn(24, 20480, device=dev, generator=g, dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device=dev, dtype=torch.float32)
    hc_base = torch.randn(24, device=dev, generator=g, dtype=torch.float32) * 0.1
    norm_w = torch.randn(5120, device=dev, generator=g, dtype=torch.bfloat16)

    results = {}
    for t in [int(x) for x in args.ts.split(",")]:
        x_sub = torch.randn(t, 5120, device=dev, generator=g, dtype=torch.bfloat16)
        resid_prev = torch.randn(t, 4, 5120, device=dev, generator=g, dtype=torch.bfloat16)
        post_prev = torch.rand(t, 4, 1, device=dev, generator=g, dtype=torch.float32)
        comb_prev = torch.rand(t, 4, 4, device=dev, generator=g, dtype=torch.float32)
        pre_prev = torch.rand(t, 4, device=dev, generator=g, dtype=torch.float32)

        ref = run_stock(x_sub, resid_prev, post_prev, comb_prev, pre_prev, fn_w, hc_scale, hc_base, norm_w)
        got = run_fused(fn_post_li, fn_coef, x_sub, resid_prev, post_prev, comb_prev, pre_prev, fn_w, hc_scale, hc_base, norm_w)
        names = ("residual", "post", "comb", "layer_input", "next_pre")
        eq = {}
        for nm, r, q in zip(names, ref, got):
            ri = r.contiguous().view(torch.int16 if r.element_size() == 2 else torch.int32)
            qi = q.contiguous().view(torch.int16 if q.element_size() == 2 else torch.int32)
            eq[nm] = bool(torch.equal(ri, qi))

        ms_stock = bench(lambda: run_stock(x_sub, resid_prev, post_prev, comb_prev, pre_prev, fn_w, hc_scale, hc_base, norm_w))
        ms_fused = bench(lambda: run_fused(fn_post_li, fn_coef, x_sub, resid_prev, post_prev, comb_prev, pre_prev, fn_w, hc_scale, hc_base, norm_w))
        row = {
            "bitwise": eq,
            "all_bitwise": all(eq.values()),
            "stock_ms": round(ms_stock, 3),
            "fused_ms": round(ms_fused, 3),
            "speedup": round(ms_stock / ms_fused, 3),
            "saved_ms_40sub": round((ms_stock - ms_fused) * 40, 1),
        }
        results[str(t)] = row
        print(f"T={t:5d}  bitwise={row['all_bitwise']} ({eq})  stock={ms_stock:.3f} ms  fused={ms_fused:.3f} ms  ({row['speedup']:.3f}x, -{row['saved_ms_40sub']} ms/40sub)", flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
    assert all(r["all_bitwise"] for r in results.values()), "Bitwise check failed!"


if __name__ == "__main__":
    main()
