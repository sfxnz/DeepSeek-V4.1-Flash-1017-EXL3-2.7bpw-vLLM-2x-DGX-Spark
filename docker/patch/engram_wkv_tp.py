"""Engram wkv column-parallel across the TP ranks (DSV41_ENGRAM_WKV_TP=1, default off).

Each Engram layer (layers 1 and 14) projects its gathered n-gram rows [T, 6144]
with wkv, a ReplicatedLinear [25600, 6144] MXFP8: every TP rank reads the whole
157 MB weight per layer (r3 profile: 758 us per call, 2 calls a step, 1.57 ms at
214 GB/s). With the lever the Engram module gets a ColumnParallelLinear
(gather_output=True) instead: each rank loads (the stock column-parallel loader
narrows the checkpoint tensors) and reads its 12800 output rows, and one
all-gather puts the [T, 25600] kv on every rank. The production MXFP8 GEMM
(mm_mxfp8, backend auto -> b12x on sm_121) computes each output column the same
way whatever N is, so the gathered kv is bit-identical to the replicated one
(kernel_study/fusion_host/engram_wkv_shard_check.py: layers 1 and 14, M 1..2048,
128 cases, 0 bits differ). The GEMM goes 802 -> 443 us cold at M=4; the gather
of [4, 12800] bf16 per rank is ~20-30 us (the Engram embed gather of 24 KiB takes
18.4 us in the r3 trace). Each rank also holds half the weight (-79 MB a layer).

It applies only with TP > 1, no sequence parallelism (every rank must hold every
token), no Engram DP and an output width that splits into whole 128-row tiles
per rank; otherwise the stock ReplicatedLinear stays and one line says why.

Safety: right after the sharded layer's weights are processed (vLLM's
process_weights_after_loading, before the profile run; every rank processes the
modules in the same order) the layer checks itself. Each rank all-gathers its
weight and swizzled-scale shards, which is the stock replicated weight byte for
byte (the F8_128x4 scale swizzle is 128-row-tile major and a shard is a whole
number of tiles), runs probe rows at M 1, 4, 8 and 64 through the sharded GEMM
plus the all-gather and through the stock kernel on the gathered full weight,
and compares raw bf16 bits. The collectives run in the same order on every rank
whatever happens locally (a local failure contributes zeros and a failed
verdict), and the verdict is all-reduced, so the ranks cannot diverge. Pass ->
LOG_ENGAGED and the full copy is freed. Fail -> LOG_DISARMED and the layer keeps
the gathered full weight and runs the stock replicated GEMM (no gather) from
then on.

Top-level imports are stdlib only. decode_levers.install() calls install() when
the env is on.
"""

from __future__ import annotations

import os

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: engram wkv column-parallel self-check bit-exact"
LOG_ENGAGED_COLLAPSE = "dsv41: engram wkv key-collapse self-check bit-exact"
LOG_DISARMED = "dsv41: engram wkv column-parallel DISABLED ->"

ENV_COLLAPSE = "DSV41_ENGRAM_WKV_COLLAPSE"
TILE_ROWS = 128  # F8_128x4 scale swizzle tile (mxfp8_utils.swizzle_mxfp8_scale)
PROBE_M = (1, 4, 8, 64)
PROBE_SEED = 20260925
_STATE = {"sharded": 0, "engaged": 0, "disarmed": 0, "collapsed": 0}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get("DSV41_ENGRAM_WKV_TP", "0") or "0") == "1"


def collapse_enabled(env=None) -> bool:
    """DSV41_ENGRAM_WKV_COLLAPSE=1: 5x AllGather cut via key-collapse TP=2 sharding."""
    env = os.environ if env is None else env
    return (env.get(ENV_COLLAPSE, "0") or "0") == "1"


def collapse_refuse_reason(
    tp_size: int,
    sequence_parallel: bool,
    dp_size: int,
    hc_mult: int,
    dim: int,
    out_features: int,
) -> str | None:
    """Why key-collapse sharding cannot activate (None: eligible)."""
    base = refuse_reason(tp_size, sequence_parallel, dp_size, out_features)
    if base is not None:
        return base
    if tp_size != 2:
        return f"key-collapse requires TP=2, got TP={tp_size}"
    if hc_mult % 2 != 0 or hc_mult < 2:
        return f"hc_mult={hc_mult} not divisible by 2"
    if out_features != (hc_mult + 1) * dim:
        return f"out_features={out_features} != (hc_mult+1)*dim={(hc_mult + 1) * dim}"
    if dim % (2 * TILE_ROWS) != 0:
        return f"dim={dim} half-value ({dim // 2}) is not a multiple of {TILE_ROWS}-row F8_128x4 tiles"
    return None


def collapse_row_slices(tp_rank: int, hc_mult: int, dim: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((key_start, key_end), (val_start, val_end)) checkpoint row slices for tp_rank in {0, 1}."""
    half_hc = hc_mult // 2
    half_dim = dim // 2
    k0 = tp_rank * half_hc * dim
    k1 = (tp_rank + 1) * half_hc * dim
    v0 = hc_mult * dim + tp_rank * half_dim
    v1 = v0 + half_dim
    return (k0, k1), (v0, v1)


def reorder_collapse_shards_to_full(
    torch,
    gathered_w,
    gathered_s,
    *,
    hc_mult: int,
    dim: int,
):
    """Reassemble full [out_features, K] weight and 1D F8_128x4 swizzled scale from 2 key-collapse shards.

    Each rank's shard packs [half_hc * dim keys, dim // 2 value] (both exact multiples of 128 rows).
    Because F8_128x4 scale swizzle is 128-row-tile major, splitting each rank's 1D scale buffer at
    (half_hc * dim) / (half_hc * dim + dim // 2) recovers the exact full swizzled scale.
    """
    half_keys = (hc_mult // 2) * dim
    half_val = dim // 2
    shard_rows = half_keys + half_val
    w2 = gathered_w.view(2, shard_rows, -1)
    w_full = torch.cat([w2[0, :half_keys], w2[1, :half_keys], w2[0, half_keys:], w2[1, half_keys:]], dim=0)

    s_per_rank = gathered_s.numel() // 2
    s2 = gathered_s.view(2, s_per_rank)
    s_keys = (s_per_rank * half_keys) // shard_rows
    s_full = torch.cat([s2[0, :s_keys], s2[1, :s_keys], s2[0, s_keys:], s2[1, s_keys:]], dim=0)
    return w_full.contiguous(), s_full.contiguous()


def refuse_reason(tp_size: int, sequence_parallel: bool, dp_size: int, out_features: int) -> str | None:
    """Why wkv must stay replicated (None: it can be column-parallel)."""
    if tp_size < 2:
        return f"TP={tp_size}"
    if sequence_parallel:
        return "sequence parallelism (a rank holds only its own tokens)"
    if dp_size != 1:
        return f"Engram DP={dp_size}"
    if out_features % (tp_size * TILE_ROWS):
        return f"{out_features} rows do not split into {tp_size} shards of whole {TILE_ROWS}-row tiles"
    return None


def probe_inputs(torch, k: int, device):
    """The same bf16 rows on every rank (fixed-seed fp32 CPU draws, whatever the default dtype)."""
    g = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    return [
        (torch.randn(m, k, generator=g, dtype=torch.float32) * 2.0).to(torch.bfloat16).to(device)
        for m in PROBE_M
    ]


def contributions(torch, layer, xs):
    """This rank's side of every all-gather, in order: weight and scale bytes, then
    the sharded GEMM output per probe. A local failure gives zeros of the right
    shape (the gathers must still run) and an error string."""
    err = None
    out = [layer.weight.data.contiguous().view(torch.uint8), layer.weight_scale.data.contiguous().view(torch.uint8).view(-1)]
    for x in xs:
        try:
            if err is not None:
                raise RuntimeError("skipped after an earlier failure")
            y = layer.quant_method.apply(layer, x)
        except Exception as exc:  # noqa: BLE001 - reported through the verdict
            err = err or repr(exc)
            y = torch.zeros((x.shape[0], layer.output_size_per_partition), dtype=torch.bfloat16, device=x.device)
        out.append(y.contiguous())
    return out, err


def verdict(torch, full_layer, xs, gathered_outputs, err):
    """(ok, why): the gathered sharded outputs vs the stock GEMM on the full weight."""
    if err is not None:
        return False, err
    try:
        for x, got in zip(xs, gathered_outputs):
            ref = full_layer.forward(x)
            if got.shape != ref.shape or not torch.equal(got.view(torch.int16), ref.view(torch.int16)):
                return False, f"sharded + all-gather != replicated GEMM (M={x.shape[0]})"
    except Exception as exc:  # noqa: BLE001
        return False, repr(exc)
    return True, ""


def make_full_layer_class(torch):
    class ReplicatedWkv(torch.nn.Module):
        """The stock replicated GEMM on a full weight: the sharded layer's own
        quant method (the stock kernel's apply_weights) on the gathered weight and
        swizzled scale. No quant_method attribute on purpose: vLLM's post-load pass
        must not process these tensors a second time."""

        def __init__(self, sharded, weight, weight_scale):
            super().__init__()
            self._method = sharded.quant_method
            self.input_size = sharded.input_size
            self.output_size = sharded.output_size
            self.prefix = sharded.prefix
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)

        def forward(self, x):
            return self._method.apply(self, x)

    return ReplicatedWkv


def self_check(torch, engram, layer, all_gather, all_reduce_sum, full_layer_cls) -> bool:
    """Rank-symmetric check of one sharded wkv (see the module docstring). True: engaged."""
    xs = probe_inputs(torch, layer.input_size, layer.weight.device)
    local, err = contributions(torch, layer, xs)
    w_full = all_gather(local[0], 0).view(layer.weight.dtype)
    s_full = all_gather(local[1], 0).view(layer.weight_scale.dtype)
    gathered = [all_gather(y, -1) for y in local[2:]]
    full = full_layer_cls(layer, w_full, s_full)
    ok, why = verdict(torch, full, xs, gathered, err)
    bad = torch.tensor([0 if ok else 1], dtype=torch.int32, device=layer.weight.device)
    ranks_bad = int(all_reduce_sum(bad).item())
    if ranks_bad == 0:
        _STATE["engaged"] += 1
        print(
            "dsv41: engram wkv column-parallel self-check bit-exact (%s: %d of %d rows per rank, M %s)"
            % (layer.prefix, layer.output_size_per_partition, layer.output_size, "/".join(map(str, PROBE_M))),
            flush=True,
        )
        return True
    engram.wkv = full
    _STATE["disarmed"] += 1
    print(
        "dsv41: engram wkv column-parallel DISABLED -> stock replicated GEMM on the gathered weight "
        "(%s; %d rank(s) failed; here: %s)" % (layer.prefix, ranks_bad, why or "ok"),
        flush=True,
    )
    return False


_COLLAPSE_KERNELS = None


def _get_collapse_kernels():
    """Lazily compile Triton kernels for Track B1 local key-collapse and gate*value apply."""
    global _COLLAPSE_KERNELS
    if _COLLAPSE_KERNELS is not None:
        return _COLLAPSE_KERNELS

    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["num_kv_tokens"])
    def _engram_local_gate_kernel(
        hidden_states,
        keys_local,
        q_weight,
        k_weight,
        token_mask,
        gate_out,
        num_kv_tokens,
        hc_offset,
        hidden_stride_t,
        hidden_stride_h,
        hidden_stride_d,
        keys_stride_t,
        keys_stride_d,
        q_stride_h,
        q_stride_d,
        k_stride_h,
        k_stride_d,
        mask_stride,
        gate_stride_t,
        gate_stride_h,
        eps,
        clamp_value,
        DIM: tl.constexpr,
        LOCAL_HC: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        token_idx = (pid // LOCAL_HC).to(tl.int64)
        local_hc = pid % LOCAL_HC
        hc_idx = hc_offset + local_hc
        source_valid = token_idx < num_kv_tokens

        dim_offsets = tl.arange(0, BLOCK_SIZE)
        dim_valid = dim_offsets < DIM
        hidden = tl.load(
            hidden_states + token_idx * hidden_stride_t + hc_idx * hidden_stride_h + dim_offsets * hidden_stride_d,
            mask=dim_valid,
            other=0.0,
        ).to(tl.float32)
        key = tl.load(
            keys_local + token_idx * keys_stride_t + (local_hc * DIM + dim_offsets) * keys_stride_d,
            mask=source_valid & dim_valid,
            other=0.0,
        ).to(tl.float32)
        q = tl.load(q_weight + hc_idx * q_stride_h + dim_offsets * q_stride_d, mask=dim_valid, other=0.0).to(tl.float32)
        k = tl.load(k_weight + hc_idx * k_stride_h + dim_offsets * k_stride_d, mask=dim_valid, other=0.0).to(tl.float32)

        hidden_rms = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / DIM + eps)
        key_rms = tl.rsqrt(tl.sum(key * key, axis=0) / DIM + eps)
        dot = tl.sum(hidden * q * k * key, axis=0)
        dot *= hidden_rms * key_rms * tl.rsqrt(DIM * 1.0)
        gate_input = tl.sqrt(tl.maximum(tl.abs(dot), clamp_value))
        gate_input = tl.where(dot < 0.0, -gate_input, gate_input)
        gate = tl.sigmoid(gate_input)
        if HAS_MASK:
            active = tl.load(token_mask + token_idx * mask_stride, mask=source_valid, other=0)
            gate = tl.where(active, gate, 0.0)
        tl.store(gate_out + token_idx * gate_stride_t + local_hc * gate_stride_h, gate)

    @triton.jit(do_not_specialize=["num_kv_tokens"])
    def _engram_apply_gate_value_kernel(
        hidden_states,
        gates,
        value,
        output,
        num_kv_tokens,
        hidden_stride_t,
        hidden_stride_h,
        hidden_stride_d,
        gate_stride_t,
        gate_stride_h,
        val_stride_t,
        val_stride_d,
        output_stride_t,
        output_stride_h,
        output_stride_d,
        DIM: tl.constexpr,
        HC_MULT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        token_idx = (pid // HC_MULT).to(tl.int64)
        hc_idx = pid % HC_MULT
        source_valid = token_idx < num_kv_tokens

        dim_offsets = tl.arange(0, BLOCK_SIZE)
        dim_valid = dim_offsets < DIM
        hidden = tl.load(
            hidden_states + token_idx * hidden_stride_t + hc_idx * hidden_stride_h + dim_offsets * hidden_stride_d,
            mask=dim_valid,
            other=0.0,
        ).to(tl.float32)
        gate = tl.load(gates + token_idx * gate_stride_t + hc_idx * gate_stride_h)
        val = tl.load(
            value + token_idx * val_stride_t + dim_offsets * val_stride_d,
            mask=source_valid & dim_valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            output + token_idx * output_stride_t + hc_idx * output_stride_h + dim_offsets * output_stride_d,
            hidden + gate * val,
            mask=dim_valid,
        )

    _COLLAPSE_KERNELS = (_engram_local_gate_kernel, _engram_apply_gate_value_kernel, triton)
    return _COLLAPSE_KERNELS


def _collapse_post_wkv(engram, hidden_states, kv_local, token_mask, tp_rank, all_gather, inplace: bool = False):
    """Execute Track B1 local key-collapse -> tiny AllGather(gate 64KB + value 84MB) -> apply."""
    import torch

    num_tokens, hc_mult, dim = hidden_states.shape
    if num_tokens == 0:
        return hidden_states if inplace else torch.empty_like(hidden_states)

    local_hc = hc_mult // 2
    hc_offset = tp_rank * local_hc
    keys_local = kv_local[:, : local_hc * dim]
    val_local = kv_local[:, local_hc * dim :].contiguous()
    num_kv_tokens = int(kv_local.shape[0])

    gate_kern, apply_kern, triton = _get_collapse_kernels()
    block_size = triton.next_power_of_2(dim)
    num_warps = 8 if block_size >= 2048 else 4

    gate_local = torch.empty((num_tokens, local_hc), dtype=torch.float32, device=hidden_states.device)
    mask = token_mask if token_mask is not None else hidden_states
    gate_kern[(num_tokens * local_hc,)](
        hidden_states, keys_local, engram.q_weight, engram.k_weight, mask, gate_local,
        num_kv_tokens, hc_offset,
        hidden_states.stride(0), hidden_states.stride(1), hidden_states.stride(2),
        keys_local.stride(0), keys_local.stride(1),
        engram.q_weight.stride(0), engram.q_weight.stride(1),
        engram.k_weight.stride(0), engram.k_weight.stride(1),
        token_mask.stride(0) if token_mask is not None else 0,
        gate_local.stride(0), gate_local.stride(1),
        engram.eps, engram.clamp_value,
        DIM=dim, LOCAL_HC=local_hc, BLOCK_SIZE=block_size,
        HAS_MASK=token_mask is not None, num_warps=num_warps,
    )

    gates_full = all_gather(gate_local, dim=-1)
    val_full = all_gather(val_local, dim=-1)

    output = hidden_states if inplace else torch.empty_like(hidden_states)
    apply_kern[(num_tokens * hc_mult,)](
        hidden_states, gates_full, val_full, output, num_kv_tokens,
        hidden_states.stride(0), hidden_states.stride(1), hidden_states.stride(2),
        gates_full.stride(0), gates_full.stride(1),
        val_full.stride(0), val_full.stride(1),
        output.stride(0), output.stride(1), output.stride(2),
        DIM=dim, HC_MULT=hc_mult, BLOCK_SIZE=block_size, num_warps=num_warps,
    )
    return output


def slice_collapse_param(torch, loaded_weight, tp_rank: int, hc_mult: int, dim: int, full_out: int):
    """Slice a full checkpoint tensor (weight [25600, K] or [32, 32] block scale [800, K//32]) for tp_rank."""
    (k0, k1), (v0, v1) = collapse_row_slices(tp_rank, hc_mult, dim)
    loaded_rows = int(loaded_weight.shape[0])
    if loaded_rows <= 0 or full_out % loaded_rows != 0:
        raise ValueError(f"collapse loader: full_out={full_out} not divisible by loaded rows={loaded_rows}")
    row_div = full_out // loaded_rows
    if any(x % row_div != 0 for x in (k0, k1, v0, v1)):
        raise ValueError(
            f"collapse loader: row slices {(k0, k1, v0, v1)} not divisible by row_div={row_div}"
        )
    rk0, rk1 = k0 // row_div, k1 // row_div
    rv0, rv1 = v0 // row_div, v1 // row_div
    return loaded_weight[rk0:rk1], loaded_weight[rv0:rv1]


def load_collapse_param(torch, param_data, loaded_weight, tp_rank: int, hc_mult: int, dim: int, full_out: int) -> None:
    """Slice and copy a full checkpoint weight or blockwise scale tensor into a key-collapse shard.

    Handles:
      - Full-row weights ([25600, K], row_div=1 -> [12800, K]).
      - Compact [32, 32] blockwise scales ([800, K//32], row_div=32 -> [400, K//32]).
      - KMxfp8Static expanded scales ([800, K//32], row_div=32 -> [12800, K//32] via repeat_interleave(32, dim=0)).
      - float8_e8m0fnu -> uint8 raw exponent byte view.
    """
    src = loaded_weight
    if torch is not None:
        fp8_e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if fp8_e8m0 is not None and src.dtype == fp8_e8m0 and param_data.dtype == torch.uint8:
            src = src.view(torch.uint8)
    part_k, part_v = slice_collapse_param(torch, src, tp_rank, hc_mult, dim, full_out)
    row_div = full_out // int(src.shape[0])
    shard_rows = int(part_k.shape[0]) + int(part_v.shape[0])
    if row_div > 1 and int(param_data.shape[0]) == shard_rows * row_div:
        if hasattr(part_k, "repeat_interleave"):
            part_k = part_k.repeat_interleave(row_div, dim=0)
            part_v = part_v.repeat_interleave(row_div, dim=0)
        else:
            part_k = part_k.repeat(row_div, axis=0)
            part_v = part_v.repeat(row_div, axis=0)
    rk_len = int(part_k.shape[0])
    rv_len = int(part_v.shape[0])
    assert rk_len + rv_len == int(param_data.shape[0]), (
        f"collapse loader shape mismatch: part_k={rk_len} + part_v={rv_len} != param={int(param_data.shape[0])} "
        f"(src={tuple(src.shape)}, row_div={row_div})"
    )
    if hasattr(param_data, "copy_"):
        param_data[:rk_len].copy_(part_k)
        param_data[rk_len:].copy_(part_v)
    else:
        param_data[:rk_len] = part_k
        param_data[rk_len:] = part_v


def _attach_collapse_weight_loaders(layer, tp_rank: int, hc_mult: int, dim: int) -> None:
    """Override weight/weight_scale loaders on ColumnParallelLinear to load key-collapse row slices."""
    import torch

    full_out = (hc_mult + 1) * dim

    def _make_loader():
        def _loader(param, loaded_weight, *args, **kwargs):
            load_collapse_param(torch, param.data, loaded_weight, tp_rank, hc_mult, dim, full_out)
        return _loader

    for attr in ("weight", "weight_scale", "weight_scale_inv"):
        p = getattr(layer, attr, None)
        if p is not None and hasattr(p, "weight_loader"):
            p.weight_loader = _make_loader()


def collapse_self_check(torch, engram, layer, tp_rank, all_gather, all_reduce_sum, full_layer_cls) -> bool:
    """Rank-symmetric bit-exact self-check for key-collapse wkv sharding."""
    xs = probe_inputs(torch, layer.input_size, layer.weight.device)
    local_w = layer.weight.data.contiguous().view(torch.uint8)
    local_s = layer.weight_scale.data.contiguous().view(torch.uint8).view(-1)
    w_all = all_gather(local_w, 0)
    s_all = all_gather(local_s, 0)
    w_full, s_full = reorder_collapse_shards_to_full(
        torch, w_all, s_all, hc_mult=int(engram.hc_mult), dim=int(engram.dim)
    )
    w_full = w_full.view(layer.weight.dtype)
    s_full = s_full.view(layer.weight_scale.dtype)
    full = full_layer_cls(layer, w_full, s_full)

    ok = True
    why = ""
    try:
        from vllm.models.deepseek_v4_1.common.engram import _fused_engram_post_wkv_kernel
        from vllm.triton_utils import triton

        g_h = torch.Generator(device="cpu").manual_seed(PROBE_SEED + 1)
        dim = int(engram.dim)
        hc_mult = int(engram.hc_mult)
        block_size = triton.next_power_of_2(dim)
        num_warps = 8 if block_size >= 2048 else 4
        for x in xs:
            m = int(x.shape[0])
            h = (torch.randn(m, hc_mult, dim, generator=g_h, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(x.device)
            kv_loc = layer.quant_method.apply(layer, x)
            got = _collapse_post_wkv(engram, h, kv_loc, None, tp_rank, all_gather, inplace=False)

            kv_ref = full.forward(x)
            ref = torch.empty_like(h)
            _fused_engram_post_wkv_kernel[(m * hc_mult,)](
                h, kv_ref, engram.q_weight, engram.k_weight, h, ref, m,
                h.stride(0), h.stride(1), h.stride(2),
                kv_ref.stride(0), kv_ref.stride(1),
                engram.q_weight.stride(0), engram.q_weight.stride(1),
                engram.k_weight.stride(0), engram.k_weight.stride(1),
                0, ref.stride(0), ref.stride(1), ref.stride(2),
                engram.eps, engram.clamp_value,
                DIM=dim, HC_MULT=hc_mult, BLOCK_SIZE=block_size, HAS_MASK=False, num_warps=num_warps,
            )
            if got.shape != ref.shape or not torch.equal(got.view(torch.int16), ref.view(torch.int16)):
                ok = False
                why = f"key-collapse != replicated post_wkv (M={m})"
                break
    except Exception as exc:  # noqa: BLE001
        ok = False
        why = repr(exc)

    bad = torch.tensor([0 if ok else 1], dtype=torch.int32, device=layer.weight.device)
    ranks_bad = int(all_reduce_sum(bad).item())
    if ranks_bad == 0:
        _STATE["engaged"] += 1
        _STATE["collapsed"] += 1
        engram._dsv41_wkv_collapse = True
        print(
            "%s (%s: %d of %d rows/rank, 5x AllGather cut, M %s)"
            % (LOG_ENGAGED, layer.prefix, layer.output_size_per_partition, layer.output_size, "/".join(map(str, PROBE_M))),
            flush=True,
        )
        print(f"{LOG_ENGAGED_COLLAPSE} ({layer.prefix}: rank {tp_rank})", flush=True)
        return True
    engram.wkv = full
    engram._dsv41_wkv_collapse = False
    _STATE["disarmed"] += 1
    print(
        "%s stock replicated GEMM on the gathered weight (%s; %d rank(s) failed; here: %s)"
        % (LOG_DISARMED, layer.prefix, ranks_bad, why or "ok"),
        flush=True,
    )
    return False


def install() -> str:
    """Wrap Engram.__init__: column-parallel wkv (or Track B1 key-collapse when DSV41_ENGRAM_WKV_COLLAPSE=1)."""
    import torch
    import vllm.distributed as vllm_dist
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
        tensor_model_parallel_all_reduce,
    )
    from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear
    from vllm.models.deepseek_v4_1.common import engram as eng

    get_tp_rank = getattr(vllm_dist, "get_tensor_model_parallel_rank", lambda: 0)

    cls = eng.Engram
    if getattr(cls.__init__, "_dsv41_wkv_tp", False):
        return "already installed"
    orig_init = cls.__init__
    orig_forward = getattr(cls, "forward", None)
    full_layer_cls = make_full_layer_class(torch)
    want_collapse = collapse_enabled() and orig_forward is not None

    def arm_check(engram, layer, use_collapse: bool, tp_rank: int):
        method = layer.quant_method
        orig_process = method.process_weights_after_loading

        def process_weights_after_loading(lyr):
            orig_process(lyr)
            if lyr is layer and not getattr(layer, "_dsv41_wkv_checked", False):
                layer._dsv41_wkv_checked = True
                if use_collapse:
                    collapse_self_check(
                        torch, engram, layer, tp_rank,
                        tensor_model_parallel_all_gather,
                        tensor_model_parallel_all_reduce, full_layer_cls,
                    )
                else:
                    self_check(
                        torch, engram, layer, tensor_model_parallel_all_gather,
                        tensor_model_parallel_all_reduce, full_layer_cls,
                    )

        method.process_weights_after_loading = process_weights_after_loading

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._dsv41_wkv_collapse = False
        old = self.wkv
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tp_rank() if tp_size > 1 else 0
        why = None
        if type(old) is not ReplicatedLinear or old.bias is not None or old.return_bias:
            why = f"wkv is {type(old).__name__} (bias {old.bias is not None}, return_bias {old.return_bias})"
        why = why or refuse_reason(
            tp_size,
            bool(self.use_sequence_parallel),
            int(self.embed_tokens.dp_size),
            int(old.output_size),
        )
        if why is not None:
            print(f"dsv41: engram wkv stays replicated ({old.prefix}): {why}", flush=True)
            return

        use_collapse = (
            want_collapse
            and collapse_refuse_reason(
                tp_size,
                bool(self.use_sequence_parallel),
                int(self.embed_tokens.dp_size),
                int(self.hc_mult),
                int(self.dim),
                int(old.output_size),
            )
            is None
        )
        new = ColumnParallelLinear(
            old.input_size,
            old.output_size,
            bias=False,
            gather_output=not use_collapse,
            quant_config=old.quant_config,
            prefix=old.prefix,
            return_bias=False,
        )
        if use_collapse:
            _attach_collapse_weight_loaders(new, tp_rank, int(self.hc_mult), int(self.dim))
        self.wkv = new  # the replicated parameters are freed here
        del old
        arm_check(self, new, use_collapse, tp_rank)
        _STATE["sharded"] += 1
        mode_tag = "key-collapse (5x AllGather cut)" if use_collapse else "gathered"
        print(
            "dsv41: engram wkv column-parallel armed (%s: %d of %d rows per rank, %s)"
            % (new.prefix, new.output_size_per_partition, new.output_size, mode_tag),
            flush=True,
        )

    def forward(self, hidden_states, hash_ids, token_mask=None):
        if not getattr(self, "_dsv41_wkv_collapse", False):
            return orig_forward(self, hidden_states, hash_ids, token_mask)
        kv_local = self.wkv(self.embed(hash_ids).flatten(-2))
        tp_rank = get_tp_rank()
        # Match engram_post_inplace.py:160: never mutate hidden_states in-place during CUDA graph
        # capture or small decode (T <= 64).
        inplace = (
            (os.environ.get("DSV41_ENGRAM_POST_INPLACE", "0") or "0") == "1"
            and int(hidden_states.shape[0]) > 64
            and not torch.cuda.is_current_stream_capturing()
        )
        return _collapse_post_wkv(
            self, hidden_states, kv_local, token_mask, tp_rank,
            tensor_model_parallel_all_gather, inplace=inplace,
        )

    __init__._dsv41_wkv_tp = True
    cls.__init__ = __init__
    if want_collapse:
        cls.forward = forward
    mode_desc = "key-collapse 5x AllGather cut" if want_collapse else "column-parallel"
    return f"Engram.__init__ wrapped (wkv {mode_desc}, checked after loading)"
