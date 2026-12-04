#!/usr/bin/env python3
"""Perf7 Track A2: DSpark fast draft path (local top-k AllGather, fused Markov, wkv slice).

Two independent, lossless/bit-exact DSpark optimizations:

1. Local per-rank top-k before TP AllGather + 1-kernel fused Markov/argmax/confidence
   (`DSV41_DSPARK_LOCAL_TOPK=512`, 0 = off):
   - Stock draft LM head computes [B*k, 64640] per rank then runs a full-vocab
     AllGather over RoCE (1.29 MB C1 / 5.17 MB C4) before topk(256) and ~35
     sequential Markov + argmax + confidence launches.
   - Instead, each rank runs local topk(K_local) on its 64,640-row shard, packs
     (global_id: int32, base_logit_f32_bits: int32) into [B*k, K_local, 2] int32,
     and AllGathers ONLY 20 KB (C1) / 80 KB (C4) per rank (64x smaller).
   - On greedy steps (`draft_logits is None`), runs the single-launch NVRTC kernel
     `dspark_fused_markov_greedy_bf16` (1 CTA/req, 8 warps) covering all n_spec
     Markov gather-dots, argmax tie-breaking, and optional confidence_head.
   - On probabilistic steps (`draft_logits is not None`, e.g. L.A.I.L T=0.2), keeps
     the 64x smaller AllGather and hands the 2*K_local gathered candidates to the
     stock `apply_markov_bias_gathered` + `gumbel_sample` path (zero dist drift).

2. Zero-copy `wkv` row slice in `DSparkDeepseekV4Model.precompute_and_store_context_kv`
   (`DSV41_DSPARK_WKV_SLICE=1`, 0 = off):
   - Stock `precompute_and_store_context_kv` runs full `fused_wqa_wkv` ([1792, 5120]
     = 9.17 MB/layer) and immediately discards the first 1280 `wq_a` rows.
   - Because q_lora_rank=1280 (10*128) and head_dim=512 (4*128) are exact multiples
     of both FlashInfer's F8_128x4 swizzle tile (128) and dense_gemv's COMPACT32
     scale group (32), slicing rows [1280:1792] is a ZERO-COPY contiguous view for
     both weights and scales (3.5x fewer bytes read across all 3 draft layers).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

ENV_LOCAL_TOPK = "DSV41_DSPARK_LOCAL_TOPK"
ENV_WKV_SLICE = "DSV41_DSPARK_WKV_SLICE"
ENV_FUSED_MARKOV = "DSV41_DSPARK_FUSED_MARKOV"
ENV_MARKOV_PARTS = "DSV41_DSPARK_MARKOV_PARTS"

LOG_ENGAGED_MARKOV = "dsv41: dspark local topk + fused markov engaged"
LOG_DISARMED_MARKOV = "dsv41: dspark local topk DISABLED ->"
LOG_ENGAGED_WKV = "dsv41: dspark wkv slice engaged"
LOG_DISARMED_WKV = "dsv41: dspark wkv slice DISABLED ->"
LOG_DISARMED = (
    "dsv41: dspark local topk DISABLED ->",
    "dsv41: dspark wkv slice DISABLED ->",
)

HERE = Path(__file__).resolve().parent
MARKOV_CU = HERE / "dspark_fused_markov.cu"

_MARKOV_MOD = None
_MARKOV_FNS = None
_WKV_VERIFIED = False
_WKV_DISARMED = False
_MARKOV_VERIFIED = False
_MARKOV_DISARMED = False


def local_topk_from_env(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_LOCAL_TOPK, "0") or "0").strip()
    k = int(raw)
    if k < 0:
        raise ValueError(f"{ENV_LOCAL_TOPK}={k}: must be >= 0")
    return k


def wkv_slice_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_WKV_SLICE, "0") or "0").strip() == "1"


def fused_markov_from_env(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FUSED_MARKOV, "1") or "1").strip() == "1"


def markov_parts_from_env(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get(ENV_MARKOV_PARTS, "16") or "16").strip()
    p = int(raw)
    if p < 1 or p > 64:
        raise ValueError(f"{ENV_MARKOV_PARTS}={p}: must be in [1, 64]")
    return p


def compute_wkv_slice_bounds(total_out: int, q_lora_rank: int) -> tuple[int, int] | None:
    """Validate zero-copy F8_128x4 and COMPACT32 alignment for wkv row slice.

    Returns (start_row, wkv_rows) if aligned to 128 rows and positive, else None.
    """
    wkv_rows = total_out - q_lora_rank
    if q_lora_rank <= 0 or wkv_rows <= 0:
        return None
    if (q_lora_rank % 128) != 0 or (wkv_rows % 128) != 0:
        return None
    return q_lora_rank, wkv_rows


def _get_fused_markov_fns():
    global _MARKOV_MOD, _MARKOV_FNS
    if _MARKOV_FNS is not None:
        return _MARKOV_FNS
    from mhc_det_rt import Module

    src = MARKOV_CU.read_text(encoding="utf-8")
    _MARKOV_MOD = Module(src, "dspark_fused_markov.cu")
    _MARKOV_FNS = (
        _MARKOV_MOD.function("dspark_markov_part_bf16"),
        _MARKOV_MOD.function("dspark_markov_reduce_bf16"),
    )
    return _MARKOV_FNS


def slice_swizzled_mxfp8_scale(weight_scale, n_total: int, start_row: int, wkv_rows: int):
    """Zero-copy 1D F8_128x4 swizzled scale slice for 128-row-aligned rows [start_row:start_row+wkv_rows].

    FlashInfer mm_mxfp8 requires 1D b_descale for F8_128x4 swizzled scales (a 2D tensor
    is interpreted as non-swizzled [K//32, N]).
    """
    ws_blocks = weight_scale.reshape(n_total // 128, -1)
    return ws_blocks[start_row // 128 : (start_row + wkv_rows) // 128].reshape(-1)


def _slice_wkv_linear(linear, q_lora_rank: int, main_x):
    """Run MXFP8 linear on only rows [q_lora_rank:N] of fused_wqa_wkv, bit-exact."""
    import torch

    weight = getattr(linear, "weight", None)
    weight_scale = getattr(linear, "weight_scale", None)
    if weight is None or weight_scale is None or weight.dim() != 2:
        return None
    n_total, k_dim = int(weight.shape[0]), int(weight.shape[1])
    bounds = compute_wkv_slice_bounds(n_total, q_lora_rank)
    if bounds is None or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous():
        return None
    start_row, wkv_rows = bounds
    w_wkv = weight[start_row : start_row + wkv_rows]

    # Fast path 1: dense_gemv when armed on fused_wqa_wkv and M fits an armed bucket.
    armed = getattr(linear, "_dsv41_gemv", None)
    if armed is not None and main_x.dtype == torch.bfloat16:
        x2d = main_x.reshape(-1, k_dim)
        m = int(x2d.shape[0])
        if (
            0 < m
            and x2d.stride(1) == 1
            and (x2d.stride(0) % 8) == 0
            and (x2d.data_ptr() % 16) == 0
            and armed.smode == 0
        ):
            pl = armed.plan(m)
            if pl is not None:
                import dense_gemv as dg

                w_w, st_w, mr_w, _ = pl
                ext = dg._ext()
                grid_wkv = getattr(linear, "_dsv41_wkv_grids", None)
                if grid_wkv is None:
                    grid_wkv = {}
                    linear._dsv41_wkv_grids = grid_wkv
                gkey = (w_w, st_w, armed.kc, mr_w)
                grid = grid_wkv.get(gkey)
                if grid is None:
                    grid = int(ext.plan_grid(w_w, st_w, armed.kc, mr_w, 0, 0, wkv_rows, k_dim))
                    grid_wkv[gkey] = grid
                if grid >= 1:
                    s_wkv = armed.scales[start_row // 32 : (start_row + wkv_rows) // 32]
                    y = torch.empty((m, wkv_rows), dtype=torch.bfloat16, device=weight.device)
                    ext.gemv(
                        x2d, None, None, w_wkv.view(torch.uint8), s_wkv, 0, y,
                        w_w, st_w, armed.kc, mr_w, grid, dg.PDL,
                    )
                    return y.view(*main_x.shape[:-1], wkv_rows)

    # Fast path 2: FlashInfer mm_mxfp8 on zero-copy 1D F8_128x4 swizzled scale slice.
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.utils import flashinfer as vllm_flashinfer

    ws_wkv = slice_swizzled_mxfp8_scale(weight_scale, n_total, start_row, wkv_rows)
    x2d = main_x.reshape(-1, k_dim)
    xq, xs = mxfp8_e4m3_quantize(x2d, is_sf_swizzled_layout=True)
    y = vllm_flashinfer.mm_mxfp8(
        xq, w_wkv.t(), xs, ws_wkv, out_dtype=torch.bfloat16, backend="auto"
    )
    return y.view(*main_x.shape[:-1], wkv_rows)


def _install_wkv_slice() -> str:
    from vllm.models.deepseek_v4_1.nvidia import dspark as dspark_mod

    cls = dspark_mod.DSparkDeepseekV4Model
    if getattr(cls.precompute_and_store_context_kv, "_dsv41_wkv_slice", False):
        return "already installed"

    orig_fn = cls.precompute_and_store_context_kv

    def precompute_and_store_context_kv_sliced(
        self, main_x, context_positions, context_slot_mappings=None
    ):
        global _WKV_VERIFIED, _WKV_DISARMED
        import torch

        if _WKV_DISARMED:
            return orig_fn(self, main_x, context_positions, context_slot_mappings)

        for i, layer in enumerate(self.layers):
            slot_mapping = None if context_slot_mappings is None else context_slot_mappings[i]
            attn = layer.attn
            try:
                kv = _slice_wkv_linear(attn.fused_wqa_wkv, int(attn.q_lora_rank), main_x)
            except Exception as exc:  # noqa: BLE001
                _WKV_DISARMED = True
                print(
                    f"dsv41: dspark wkv slice DISABLED -> layer {i} error ({exc!r}); full fused_wqa_wkv stays",
                    flush=True,
                )
                kv = None
            if kv is None:
                qr_kv, _ = attn.fused_wqa_wkv(main_x)
                kv = qr_kv[..., attn.q_lora_rank :]
            elif not _WKV_VERIFIED and not torch.cuda.is_current_stream_capturing():
                ref_full, _ = attn.fused_wqa_wkv(main_x)
                ref_kv = ref_full[..., attn.q_lora_rank :].contiguous()
                if not torch.equal(kv.contiguous().view(torch.int16), ref_kv.view(torch.int16)):
                    _WKV_DISARMED = True
                    print(
                        f"dsv41: dspark wkv slice DISABLED -> bitwise mismatch on layer {i}; full fused_wqa_wkv stays",
                        flush=True,
                    )
                    kv = ref_kv
                else:
                    _WKV_VERIFIED = True
                    print(
                        f"dsv41: dspark wkv slice engaged: rows [{attn.q_lora_rank}:{attn.fused_wqa_wkv.weight.shape[0]}] "
                        f"bitwise verified (3.5x weight cut)",
                        flush=True,
                    )
            kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            dspark_mod._insert_context_kv(attn, kv, context_positions, slot_mapping)

    precompute_and_store_context_kv_sliced._dsv41_wkv_slice = True
    cls.precompute_and_store_context_kv = precompute_and_store_context_kv_sliced
    return "hooked DSparkDeepseekV4Model.precompute_and_store_context_kv"


def _resolve_anchor_idx(spec, n_spec: int):
    """Return per-batch-draft anchor index tensor if active, else spec._anchor_idx."""
    pbd = getattr(spec, "_dsv41_pbd_anchors", None)
    if isinstance(pbd, dict) and n_spec in pbd:
        return pbd[n_spec]
    return spec._anchor_idx


def _lmhead_vocab_bounds(lm_head, tp_rank: int, v_local: int, vocab_size: int) -> tuple[int, int]:
    """Return (vocab_start, valid_local) for ParallelLMHead using shard_indices."""
    shard_indices = getattr(lm_head, "shard_indices", None)
    if shard_indices is not None and hasattr(shard_indices, "org_vocab_start_index"):
        vocab_start = int(shard_indices.org_vocab_start_index)
        vocab_end = int(
            getattr(shard_indices, "org_vocab_end_index", min(vocab_size, vocab_start + v_local))
        )
    else:
        vocab_start = int(getattr(lm_head, "shard_offset", tp_rank * v_local))
        vocab_end = min(vocab_size, vocab_start + v_local)
    valid_local = max(0, min(v_local, vocab_end - vocab_start, vocab_size - vocab_start))
    return vocab_start, valid_local


def _local_lmhead_topk_allgather(spec, sample_hidden, k_local: int):
    """Compute local-shard lm_head logits, take local topk(k_local), and AllGather."""
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    lm_head = spec.model.lm_head
    lp = spec.model.logits_processor
    normed = spec.model.model.norm(sample_hidden)
    local_logits = lm_head.quant_method.apply(lm_head, normed, None)
    if lp.scale != 1.0:
        local_logits = local_logits * lp.scale

    v_local = int(local_logits.shape[-1])
    k_eff = min(k_local, v_local)
    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    vocab_size = int(spec.vocab_size)
    vocab_start, valid_local = _lmhead_vocab_bounds(lm_head, tp_rank, v_local, vocab_size)

    # Mask any padded tail beyond real shard vocab range.
    if valid_local < v_local:
        local_logits[:, valid_local:] = float("-inf")

    loc_vals, loc_idx = local_logits.topk(k_eff, dim=-1)
    global_ids = (loc_idx.to(torch.int32) + int(vocab_start)).contiguous()
    if valid_local < v_local:
        global_ids = torch.where(loc_idx < valid_local, global_ids, torch.full_like(global_ids, -1))
    vals_bits = loc_vals.to(torch.float32).contiguous().view(torch.int32)
    packed_2d = torch.stack((global_ids, vals_bits), dim=-1).reshape(global_ids.shape[0], k_eff * 2).contiguous()

    if tp_size > 1:
        gathered_2d = get_tp_group().all_gather(packed_2d, dim=-1)
    else:
        gathered_2d = packed_2d
    packed_all = gathered_2d.view(global_ids.shape[0], k_eff * tp_size, 2).contiguous()
    return packed_all, k_eff * tp_size


def _run_fused_markov_greedy(spec, num_reqs: int, head_hidden, packed_all, m_cand: int, n_spec: int) -> None:
    import torch

    vocab_size = int(spec.vocab_size)
    markov_head = spec.model.model.markov_head
    w1 = markov_head.markov_w1.weight
    w2 = markov_head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        raise RuntimeError(f"fused markov requires bf16 weights, got {w1.dtype}/{w2.dtype}")
    if not w1.is_contiguous() or not w2.is_contiguous():
        raise RuntimeError("fused markov requires contiguous markov_w1 and markov_w2")
    if w1.dim() != 2 or w2.dim() != 2 or w1.shape[1] != w2.shape[1]:
        raise RuntimeError(f"unexpected markov weight shapes {tuple(w1.shape)} vs {tuple(w2.shape)}")
    if int(w1.shape[0]) < vocab_size or int(w2.shape[0]) < vocab_size:
        raise RuntimeError(f"markov vocab rows ({w1.shape[0]}, {w2.shape[0]}) < vocab_size ({vocab_size})")
    rank_dim = int(w1.shape[1])
    if rank_dim > 512:
        raise RuntimeError(f"markov_rank={rank_dim} exceeds 512 smem cap")

    if packed_all.dtype != torch.int32 or not packed_all.is_contiguous():
        raise RuntimeError(f"packed_all must be contiguous int32, got {packed_all.dtype}")
    if packed_all.numel() < num_reqs * n_spec * m_cand * 2:
        raise RuntimeError("packed_all buffer smaller than num_reqs * n_spec * m_cand * 2")

    input_ids = spec.input_buffers.input_ids
    if input_ids.dtype != torch.int32 or not input_ids.is_contiguous():
        raise RuntimeError(f"input_ids must be contiguous int32, got {input_ids.dtype}")

    anchor_idx = _resolve_anchor_idx(spec, n_spec)
    if anchor_idx.dtype != torch.int64 or not anchor_idx.is_contiguous() or anchor_idx.numel() < num_reqs:
        raise RuntimeError(
            f"anchor_idx must be contiguous int64 with >= {num_reqs} elems, "
            f"got {anchor_idx.dtype} ({anchor_idx.numel()})"
        )

    if head_hidden.dtype != torch.bfloat16 or head_hidden.dim() != 2:
        raise RuntimeError(f"head_hidden must be 2D bf16, got {head_hidden.dtype} {tuple(head_hidden.shape)}")
    if not head_hidden.is_contiguous():
        head_hidden = head_hidden.contiguous()
    hidden_dim = int(head_hidden.shape[-1])

    sample_indices = spec.sample_indices
    if (
        sample_indices.dtype != torch.int64
        or not sample_indices.is_contiguous()
        or sample_indices.numel() < num_reqs * n_spec
    ):
        raise RuntimeError(
            f"sample_indices must be contiguous int64 with >= {num_reqs * n_spec} elems, got {sample_indices.dtype}"
        )

    draft_tokens = spec.draft_tokens
    if (
        draft_tokens.dtype != torch.int64
        or draft_tokens.dim() != 2
        or draft_tokens.stride(1) != 1
        or draft_tokens.shape[0] < num_reqs
        or draft_tokens.shape[1] < n_spec
    ):
        raise RuntimeError(
            f"draft_tokens must be row-contiguous int64 >= ({num_reqs}, {n_spec}), "
            f"got {draft_tokens.dtype} {tuple(draft_tokens.shape)} stride={draft_tokens.stride()}"
        )

    do_conf = 1 if (spec.enable_adaptive_verification and spec.model.model.confidence_head is not None) else 0
    conf_w_ptr = 0
    conf_b_ptr = 0
    conf_out_ptr = 0
    conf_stride = 0
    if do_conf:
        ch = spec.model.model.confidence_head
        if not bool(getattr(ch, "with_markov", True)):
            raise RuntimeError("fused markov confidence head requires with_markov=True")
        cw = ch.proj.weight.view(-1)
        if cw.dtype != torch.float32 or not cw.is_contiguous():
            raise RuntimeError(f"confidence_head weight must be contiguous fp32, got {cw.dtype}")
        if cw.numel() != hidden_dim + rank_dim:
            raise RuntimeError(
                f"confidence_head weight numel={cw.numel()} != hidden_dim+rank_dim ({hidden_dim + rank_dim})"
            )
        conf_w_ptr = cw.data_ptr()
        cb = getattr(ch.proj, "bias", None)
        if cb is not None:
            cb_flat = cb.view(-1)
            if cb_flat.dtype != torch.float32 or not cb_flat.is_contiguous() or cb_flat.numel() < 1:
                raise RuntimeError(f"confidence_head bias must be contiguous fp32, got {cb_flat.dtype}")
            conf_b_ptr = cb_flat.data_ptr()
        conf_out = spec.draft_token_confidence_probs
        if (
            conf_out.dtype != torch.float32
            or conf_out.dim() != 2
            or conf_out.stride(1) != 1
            or conf_out.shape[0] < num_reqs
            or conf_out.shape[1] < n_spec
        ):
            raise RuntimeError(
                f"draft_token_confidence_probs must be row-contiguous fp32 >= ({num_reqs}, {n_spec}), "
                f"got {conf_out.dtype} {tuple(conf_out.shape)}"
            )
        conf_out_ptr = conf_out.data_ptr()
        conf_stride = int(conf_out.stride(0))

    n_parts = min(markov_parts_from_env(), max(1, m_cand))
    max_r = max(num_reqs, int(getattr(spec, "max_num_reqs", num_reqs)))
    p_val = getattr(spec, "_dsv41_markov_part_val", None)
    p_id = getattr(spec, "_dsv41_markov_part_id", None)
    if (
        p_val is None
        or p_id is None
        or p_val.shape[0] < max_r
        or p_val.shape[1] != n_parts
        or p_val.device != draft_tokens.device
    ):
        p_val = torch.empty((max_r, n_parts), dtype=torch.float32, device=draft_tokens.device)
        p_id = torch.empty((max_r, n_parts), dtype=torch.int32, device=draft_tokens.device)
        spec._dsv41_markov_part_val = p_val
        spec._dsv41_markov_part_id = p_id

    fn_part, fn_red = _get_fused_markov_fns()
    scale_f = float(spec.model.logits_processor.scale)
    draft_stride = int(draft_tokens.stride(0))
    for step in range(n_spec):
        fn_part.launch(
            (n_parts, num_reqs),
            (256,),
            0,
            [
                (packed_all.data_ptr(), ctypes.c_void_p),
                (w1.data_ptr(), ctypes.c_void_p),
                (w2.data_ptr(), ctypes.c_void_p),
                (input_ids.data_ptr(), ctypes.c_void_p),
                (anchor_idx.data_ptr(), ctypes.c_void_p),
                (draft_tokens.data_ptr(), ctypes.c_void_p),
                (p_val.data_ptr(), ctypes.c_void_p),
                (p_id.data_ptr(), ctypes.c_void_p),
                (int(step), ctypes.c_int),
                (int(n_spec), ctypes.c_int),
                (int(m_cand), ctypes.c_int),
                (int(n_parts), ctypes.c_int),
                (int(rank_dim), ctypes.c_int),
                (int(vocab_size), ctypes.c_int),
                (scale_f, ctypes.c_float),
                (draft_stride, ctypes.c_int),
            ],
            pdl=False,
        )
        fn_red.launch(
            (num_reqs,),
            (256,),
            0,
            [
                (p_val.data_ptr(), ctypes.c_void_p),
                (p_id.data_ptr(), ctypes.c_void_p),
                (w1.data_ptr(), ctypes.c_void_p),
                (input_ids.data_ptr(), ctypes.c_void_p),
                (anchor_idx.data_ptr(), ctypes.c_void_p),
                (head_hidden.data_ptr(), ctypes.c_void_p),
                (sample_indices.data_ptr(), ctypes.c_void_p),
                (conf_w_ptr, ctypes.c_void_p),
                (conf_b_ptr, ctypes.c_void_p),
                (draft_tokens.data_ptr(), ctypes.c_void_p),
                (conf_out_ptr, ctypes.c_void_p),
                (int(step), ctypes.c_int),
                (int(n_spec), ctypes.c_int),
                (int(n_parts), ctypes.c_int),
                (int(rank_dim), ctypes.c_int),
                (int(hidden_dim), ctypes.c_int),
                (int(vocab_size), ctypes.c_int),
                (draft_stride, ctypes.c_int),
                (int(conf_stride), ctypes.c_int),
                (int(do_conf), ctypes.c_int),
            ],
            pdl=False,
        )


def _run_torch_gathered_markov_greedy(spec, num_reqs: int, sample_hidden, packed_all, m_cand: int, n_spec: int) -> None:
    """Pure PyTorch greedy Markov on 64x-smaller gathered candidates (DSV41_DSPARK_FUSED_MARKOV=0)."""
    import torch

    c_ids = packed_all[..., 0].to(torch.int64).view(num_reqs, n_spec, m_cand)
    c_vals = packed_all[..., 1].view(torch.float32).view(num_reqs, n_spec, m_cand)
    anchor_idx = _resolve_anchor_idx(spec, n_spec)
    prev = spec.input_buffers.input_ids[anchor_idx[:num_reqs]]
    w2 = spec.model.model.markov_head.markov_w2.weight
    sc = float(spec.model.logits_processor.scale)
    me_list = []
    for i in range(n_spec):
        me = spec.model.markov_embed(prev)
        if spec.enable_adaptive_verification:
            me_list.append(me)
        ids_i = c_ids[:, i]
        valid = (ids_i >= 0) & (ids_i < spec.vocab_size)
        w2_g = w2[ids_i.clamp(0, spec.vocab_size - 1)]
        dots = torch.bmm(w2_g.float(), me.float().unsqueeze(-1)).squeeze(-1)
        scores = torch.where(valid, c_vals[:, i] + sc * dots, torch.full_like(dots, float("-inf")))
        best_pos = scores.argmax(dim=-1)
        picked = ids_i.gather(1, best_pos.unsqueeze(-1)).squeeze(-1)
        spec.draft_tokens[:num_reqs, i] = picked
        prev = picked
    if spec.enable_adaptive_verification:
        conf = spec.model.compute_confidence(
            sample_hidden, torch.stack(me_list, dim=1).flatten(0, 1)
        )
        spec.draft_token_confidence_probs[:num_reqs, :n_spec] = conf.view(num_reqs, n_spec)


def _install_local_topk_markov(k_local: int) -> str:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if getattr(DSparkSpeculator._sample_sequential, "_dsv41_local_topk", False):
        return "already installed"

    orig_sample = DSparkSpeculator._sample_sequential
    use_fused = fused_markov_from_env()
    n_parts = markov_parts_from_env()

    def _sample_sequential_fast(self, num_reqs: int, head_hidden):
        global _MARKOV_VERIFIED, _MARKOV_DISARMED
        import torch

        if _MARKOV_DISARMED or self.model.draft_id_to_target_id is not None:
            return orig_sample(self, num_reqs, head_hidden)

        n_spec = int(self.num_speculative_steps)
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]

        try:
            packed_all, m_cand = _local_lmhead_topk_allgather(self, sample_hidden, k_local)
        except Exception as exc:  # noqa: BLE001
            _MARKOV_DISARMED = True
            print(f"dsv41: dspark local topk DISABLED -> local topk failed ({exc!r}); stock stays", flush=True)
            return orig_sample(self, num_reqs, head_hidden)

        if self.draft_logits is None:
            if not use_fused:
                _run_torch_gathered_markov_greedy(self, num_reqs, sample_hidden, packed_all, m_cand, n_spec)
                if not _MARKOV_VERIFIED and not torch.cuda.is_current_stream_capturing():
                    _MARKOV_VERIFIED = True
                    print(
                        f"dsv41: dspark local topk + fused markov engaged (k_local={k_local}, m_cand={m_cand}, torch-gathered greedy)",
                        flush=True,
                    )
                return

            # Greedy fast path: multi-CTA fused Markov gather-dot + argmax + confidence.
            try:
                _run_fused_markov_greedy(self, num_reqs, head_hidden, packed_all, m_cand, n_spec)
            except Exception as exc:  # noqa: BLE001
                _MARKOV_DISARMED = True
                print(f"dsv41: dspark local topk DISABLED -> fused kernel failed ({exc!r}); stock stays", flush=True)
                return orig_sample(self, num_reqs, head_hidden)

            if not _MARKOV_VERIFIED and not torch.cuda.is_current_stream_capturing():
                got_toks = self.draft_tokens[:num_reqs, :n_spec].clone()
                got_conf = (
                    self.draft_token_confidence_probs[:num_reqs, :n_spec].clone()
                    if self.enable_adaptive_verification
                    else None
                )
                # Reference PyTorch check on the exact same gathered candidates
                c_ids = packed_all[..., 0].to(torch.int64).view(num_reqs, n_spec, m_cand)
                c_vals = packed_all[..., 1].view(torch.float32).view(num_reqs, n_spec, m_cand)
                anchor_idx = _resolve_anchor_idx(self, n_spec)
                prev = self.input_buffers.input_ids[anchor_idx[:num_reqs]]
                ref_toks = torch.empty_like(got_toks)
                me_list = []
                w2 = self.model.model.markov_head.markov_w2.weight
                sc = float(self.model.logits_processor.scale)
                for i in range(n_spec):
                    me = self.model.markov_embed(prev).float()
                    me_list.append(me)
                    w2_g = w2[c_ids[:, i].clamp(0, self.vocab_size - 1)].float()
                    dots = torch.bmm(w2_g, me.unsqueeze(-1)).squeeze(-1)
                    scores = c_vals[:, i] + sc * dots
                    best_pos = scores.argmax(dim=-1)
                    picked = c_ids[:, i].gather(1, best_pos.unsqueeze(-1)).squeeze(-1).to(ref_toks.dtype)
                    ref_toks[:, i] = picked
                    prev = picked
                toks_ok = torch.equal(got_toks, ref_toks)
                conf_ok = True
                if got_conf is not None:
                    ref_conf = self.model.compute_confidence(
                        sample_hidden, torch.stack(me_list, dim=1).flatten(0, 1).to(sample_hidden.dtype)
                    ).view(num_reqs, n_spec)
                    conf_ok = float((got_conf - ref_conf).abs().max().item()) <= 1e-4
                if not (toks_ok and conf_ok):
                    _MARKOV_DISARMED = True
                    print(
                        f"dsv41: dspark local topk DISABLED -> self-check mismatch (toks_ok={toks_ok}, conf_ok={conf_ok}); "
                        "stock stays",
                        flush=True,
                    )
                    return orig_sample(self, num_reqs, head_hidden)
                _MARKOV_VERIFIED = True
                print(
                    f"dsv41: dspark local topk + fused markov engaged (k_local={k_local}, m_cand={m_cand}, "
                    f"multi-CTA P={n_parts} greedy+conf verified)",
                    flush=True,
                )
            return

        # Probabilistic (temperature > 0, e.g. L.A.I.L): keep 64x smaller AllGather,
        # scatter gathered candidates into a -inf dense buffer for stock gumbel_sample.
        c_ids = packed_all[..., 0].to(torch.int64).view(num_reqs, n_spec, m_cand)
        c_vals = packed_all[..., 1].view(torch.float32).to(head_hidden.dtype).view(num_reqs, n_spec, m_cand)
        buf = getattr(self, "_dsv41_fast_dense_logits", None)
        if buf is None or buf.shape[0] < num_reqs or buf.shape[1] < n_spec:
            buf = torch.full(
                (max(num_reqs, self.max_num_reqs), max(n_spec, self.num_speculative_steps), self.vocab_size),
                float("-inf"),
                dtype=head_hidden.dtype,
                device=head_hidden.device,
            )
            self._dsv41_fast_dense_logits = buf
        dense = buf[:num_reqs, :n_spec]
        dense.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        anchor_idx = _resolve_anchor_idx(self, n_spec)
        prev = self.input_buffers.input_ids[anchor_idx[:num_reqs]]
        for i in range(n_spec):
            markov_embed = self.model.markov_embed(prev)
            if self.enable_adaptive_verification:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.model.markov_head.apply_bias_gathered(
                markov_embed,
                dense[:, i],
                c_vals[:, i],
                c_ids[:, i],
                self.model.logits_processor.scale,
            )
            draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i
        if self.enable_adaptive_verification:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence.view(num_reqs, n_spec)

    _sample_sequential_fast._dsv41_local_topk = True
    DSparkSpeculator._sample_sequential = _sample_sequential_fast
    return f"hooked DSparkSpeculator._sample_sequential (k_local={k_local})"


def install_wkv_slice(env=None) -> str:
    env = os.environ if env is None else env
    if not wkv_slice_from_env(env):
        return "off"
    return "wkv_slice:" + _install_wkv_slice()


def install_local_topk(env=None) -> str:
    env = os.environ if env is None else env
    k_local = local_topk_from_env(env)
    if k_local <= 0:
        return "off"
    return "local_topk:" + _install_local_topk_markov(k_local)


def install(env=None) -> str:
    env = os.environ if env is None else env
    parts: list[str] = []
    if wkv_slice_from_env(env):
        parts.append("wkv_slice:" + _install_wkv_slice())
    k_local = local_topk_from_env(env)
    if k_local > 0:
        parts.append("local_topk:" + _install_local_topk_markov(k_local))
    return "; ".join(parts) if parts else "off"
