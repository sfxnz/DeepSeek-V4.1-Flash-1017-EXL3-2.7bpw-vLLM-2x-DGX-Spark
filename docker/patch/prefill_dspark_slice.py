"""Prefill DSpark context-KV slicing + intermediate-chunk draft skip (DSV41_PREFILL_DSPARK_SLICE=1).

In stock vLLM (dflash/speculator.py:346-428), DSpark runs combine_hidden_states
(main_proj: [T, 15360] x [15360, 5120] -> ~26 ms at T=8188), 3x SWA KV projections
(~21 ms), and draft generation + lm_head (~15 ms) on EVERY chunk of a multi-chunk
prefill, even intermediate chunks where num_sampled == 0.

Because DSpark uses sliding_window=128 SWA stored in the 43 SWA groups retained at
PREFIX_CACHE_RETENTION_INTERVAL (default 4096), only two sets of positions in any
chunk can EVER be attended to by DSpark (either on a subsequent chunk, at decode
start, or on a future prefix-cache hit at a retained 4096-token boundary):
  1. For every retention boundary B = k * retention_interval with pos_start < B <= pos_end:
     the sliding_window (128) positions ending at B - 1: [max(pos_start, B - W), B).
  2. The trailing sliding_window (128) positions of the chunk itself:
     [max(pos_start, pos_end - W), pos_end).
     (Essential for BOTH the final chunk's decode start AND intermediate chunks whose
      end e.g. 8188 feeds a retention boundary like 8192 in the next chunk!)

Additionally, when ALL requests in the batch are strictly intermediate prefill chunks
(num_computed + num_sched < prefill_len -> zero sampled tokens this step), we skip
_build_draft_attn_metadata + _generate_draft + lm_head + Markov sampling completely
and return self.draft_tokens[:num_reqs] immediately after storing the sliced context KV.

Result:
  - Cuts ~8,188 rows -> ~256 rows (3.1%) on 8K prefill chunks (~58-63 ms/chunk saved,
    ~26 ms saved on 4K prefill).
  - 100% prefix-cache coherent at every PREFIX_CACHE_RETENTION_INTERVAL checkpoint.
  - Zero GPU syncs (uses pure CPU numpy arrays on InputBatch).
  - Never activates during dummy_run / profiling / CUDA graph capture.

Attribution (AGENTS.md Sec 8):
  - Hooks vLLM DFlashSpeculator.propose (vllm-project/vllm, Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import os
from typing import Any

LOG_ENGAGED = "dsv41: prefill dspark slice engaged"
LOG_DISARMED = "dsv41: prefill dspark slice DISABLED ->"

ENV = "DSV41_PREFILL_DSPARK_SLICE"
ENV_MIN_TOKENS = "DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS"
DEFAULT_MIN_TOKENS = 256

_STATE: dict[str, Any] = {
    "armed": False,
    "logged": False,
    "min_tokens": DEFAULT_MIN_TOKENS,
    "chunks_sliced": 0,
    "drafts_skipped": 0,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def min_tokens(env=None) -> int:
    env = os.environ if env is None else env
    val = int(env.get(ENV_MIN_TOKENS, "") or DEFAULT_MIN_TOKENS)
    if val < 1:
        raise ValueError(f"{ENV_MIN_TOKENS}={val} must be >= 1")
    return val


def compute_keep_indices(
    query_start_loc_np,
    num_computed_tokens_np,
    prefill_len_np,
    num_reqs: int,
    num_target_tokens: int,
    *,
    sliding_window: int = 128,
    retention_interval: int = 4096,
) -> tuple[list[int], bool]:
    """Compute sorted batch-row indices to retain for DSpark SWA context KV + all_intermediate flag.

    Args:
        query_start_loc_np: [num_reqs + 1] cumulative token offsets into batch.
        num_computed_tokens_np: [num_reqs] tokens already computed BEFORE this step
            (note: input_batch.num_computed_tokens_np holds pre-step computed count).
        prefill_len_np: [num_reqs] total prefill length per request.
        num_reqs: active requests in batch.
        num_target_tokens: total active target tokens in batch.
        sliding_window: DSpark SWA window (128).
        retention_interval: PREFIX_CACHE_RETENTION_INTERVAL (4096; 0 disables checkpoints).

    Returns:
        (keep_indices, all_intermediate_prefill)
          - keep_indices: sorted list of unique row indices in [0, num_target_tokens).
          - all_intermediate_prefill: True iff EVERY request in the batch has
            pos_end < prefill_len_np[r] (no token is sampled on this step).
    """
    keep_ranges: list[tuple[int, int]] = []
    all_intermediate = num_reqs > 0

    for r in range(num_reqs):
        q0 = int(query_start_loc_np[r])
        q1 = int(query_start_loc_np[r + 1])
        n_sched = q1 - q0
        if n_sched <= 0:
            continue

        pos_start = int(num_computed_tokens_np[r])
        pos_end = pos_start + n_sched
        p_len = int(prefill_len_np[r])
        if pos_end >= p_len:
            all_intermediate = False

        # Small scheduled span: keep all rows for this request (e.g. decode req in mixed batch).
        if n_sched <= sliding_window:
            keep_ranges.append((q0, q1))
            continue

        req_spans: list[tuple[int, int]] = []
        # 1) Keep sliding_window positions ending at every retention boundary B in (pos_start, pos_end].
        if retention_interval > 0:
            first_k = (pos_start // retention_interval) + 1
            b = first_k * retention_interval
            while b <= pos_end:
                lo_pos = max(pos_start, b - sliding_window)
                hi_pos = b
                req_spans.append((q0 + (lo_pos - pos_start), q0 + (hi_pos - pos_start)))
                b += retention_interval

        # 2) Always keep the trailing sliding_window positions of this request's chunk
        #    (covers decode start on final chunk AND cross-chunk SWA tail for next chunk's checkpoint).
        tail_lo = max(pos_start, pos_end - sliding_window)
        req_spans.append((q0 + (tail_lo - pos_start), q1))

        # Merge overlapping/adjacent spans within this request.
        req_spans.sort()
        for a, b_idx in req_spans:
            a = max(q0, min(a, num_target_tokens))
            b_idx = max(a, min(b_idx, num_target_tokens))
            if b_idx <= a:
                continue
            if keep_ranges and a <= keep_ranges[-1][1]:
                keep_ranges[-1] = (keep_ranges[-1][0], max(keep_ranges[-1][1], b_idx))
            else:
                keep_ranges.append((a, b_idx))

    keep_indices: list[int] = []
    for a, b_idx in keep_ranges:
        keep_indices.extend(range(a, b_idx))
    return keep_indices, all_intermediate


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: prefill dspark slice DISABLED -> stock propose ({reason})", flush=True)  # LOG_DISARMED


def install() -> str:
    """Wrap DFlashSpeculator.propose to slice large prefill chunks to SWA checkpoint+tail windows."""
    import inspect
    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
    from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        DFlashSpeculator,
        prepare_dflash_inputs,
    )

    cls = DFlashSpeculator
    if getattr(cls.propose, "_dsv41_prefill_dspark_slice", False):
        return "already installed"

    orig_propose = cls.propose
    sig_params = tuple(inspect.signature(orig_propose).parameters)
    required = ("self", "input_batch", "last_hidden_states", "aux_hidden_states", "dummy_run")
    if any(p not in sig_params for p in required):
        _disarm(f"DFlashSpeculator.propose signature drift: {sig_params}")
        return "not installed (signature drift)"

    _STATE["armed"] = True
    _STATE["min_tokens"] = min_tokens()

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
    ):
        num_target_tokens = int(input_batch.num_tokens)
        if (
            not _STATE["armed"]
            or dummy_run
            or skip_attn_for_dummy_run
            or is_profile
            or num_target_tokens < _STATE["min_tokens"]
            or torch.cuda.is_current_stream_capturing()
            or not getattr(input_batch, "has_prefill", False)
        ):
            return orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=dp_sync, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
            )

        try:
            num_reqs = int(input_batch.num_reqs)
            hf_cfg = getattr(self.draft_model_config, "hf_config", None)
            window = int(getattr(hf_cfg, "sliding_window", 128) or 128)
            retention = int(
                getattr(self.vllm_config.cache_config, "prefix_cache_retention_interval", 4096) or 0
            )
            keep_list, all_intermediate = compute_keep_indices(
                input_batch.query_start_loc_np,
                input_batch.num_computed_tokens_np,
                input_batch.prefill_len_np,
                num_reqs,
                num_target_tokens,
                sliding_window=window,
                retention_interval=retention,
            )
        except Exception as exc:  # noqa: BLE001
            _disarm(f"index compute failed: {exc!r}")
            return orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=dp_sync, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
            )

        # If almost all rows are kept anyway and we still need draft generation, take stock path.
        if len(keep_list) >= num_target_tokens and not all_intermediate:
            return orig_propose(
                self, input_batch, attn_metadata, slot_mappings,
                last_hidden_states, aux_hidden_states, num_sampled, num_rejected,
                last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=dp_sync, dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs, is_profile=is_profile,
            )

        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = int(input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item())
        self.draft_max_seq_len = min(max_seq_len + self.num_query_per_req, self.max_model_len)

        # Prepare context_positions and _context_slot_mappings via stock Triton kernel (~15 us)
        # BEFORE slicing hidden states, so slot mappings match target positions identically.
        assert self.draft_kv_cache_group_id >= 0
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            prepare_dflash_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[gid],
                self.context_positions,
                self._context_slot_mappings[i],
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[gid],
                self.block_tables.kernel_block_sizes[gid],
                self.block_tables.cp_rank,
                self.block_tables.cp_size,
                self.block_tables.cp_interleave,
                self.parallel_drafting_token_id,
                self.num_query_per_req,
                self.num_speculative_steps,
                self.max_num_reqs,
                self.max_num_tokens,
                self.max_model_len,
                self.sample_from_anchor,
            )

        if keep_list:
            keep_idx = torch.tensor(keep_list, dtype=torch.int64, device=last_hidden_states.device)
            if aux_hidden_states:
                sliced_aux = [h.index_select(0, keep_idx) for h in aux_hidden_states]
                main_x = self.model.combine_hidden_states(torch.cat(sliced_aux, dim=-1))
            else:
                main_x = last_hidden_states.index_select(0, keep_idx)

            ctx_pos = self.context_positions.index_select(0, keep_idx)
            if self._layer_group_idx is not None:
                ctx_slots = [
                    self._context_slot_mappings[gidx].index_select(0, keep_idx)
                    for gidx in self._layer_group_idx
                ]
            else:
                ctx_slots = self._context_slot_mappings[0].index_select(0, keep_idx)

            self.model.precompute_and_store_context_kv(main_x, ctx_pos, ctx_slots)

        _STATE["chunks_sliced"] += 1
        if not _STATE["logged"]:
            _STATE["logged"] = True
            print(
                f"dsv41: prefill dspark slice engaged (T={num_target_tokens} -> kept={len(keep_list)}, "
                f"window={window}, retention={retention}, all_intermediate={all_intermediate})",
                flush=True,
            )

        # Intermediate prefill chunks sample 0 tokens: skip draft forward + lm_head + Markov!
        if all_intermediate:
            _STATE["drafts_skipped"] += 1
            return self.draft_tokens[:num_reqs]

        # Final chunk (or mixed chunk with decode reqs): run normal draft generation.
        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(dp_sync, num_reqs, self.num_query_per_req)
            if dp_sync is not None
            else (None, num_query_tokens)
        )
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=self.num_query_per_req,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            dp_sync=batch_sync,
        )
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        num_tokens_padded = batch_desc.num_tokens
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )
        draft_attn_metadata = self._build_draft_attn_metadata(
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs_padded,
            num_tokens_padded=num_tokens_padded,
            seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=self._group_causal,
        )
        draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
            self.block_tables.slot_mappings[:, :num_tokens_padded],
            self.kv_cache_config,
        )
        self._prepare_eplb_forward(num_query_tokens)
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )
        return self.draft_tokens[:num_reqs]

    propose._dsv41_prefill_dspark_slice = True
    propose.__wrapped__ = orig_propose
    cls.propose = propose
    return f"DFlashSpeculator.propose wrapped (min_tokens={_STATE['min_tokens']})"
