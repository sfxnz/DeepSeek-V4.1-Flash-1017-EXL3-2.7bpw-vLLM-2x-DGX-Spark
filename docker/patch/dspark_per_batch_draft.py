#!/usr/bin/env python3
"""Per-batch DSpark draft width matching dynamic SD tiers (DSV41_DSPARK_PER_BATCH_DRAFT=1).

When NUM_SPECULATIVE_TOKENS_PER_BATCH is configured (e.g. 1-2:5,3-4:3), stock
vLLM's AsyncScheduler sets request.spec_token_ids to k_c = dynamic_sd_lookup[num_reqs]
for the next step (5 at C1-C2, 3 at C3-C4), so columns k_c..k_max-1 drafted by
DSpark are discarded immediately. Yet stock DSparkSpeculator still runs all
k_max=5 query rows per request (M=20 at C4, ~8.5 ms in MoE + 5 Markov steps)
instead of k_c=3 (M=12, ~4.5 ms + 3 Markov steps), wasting ~4.8 ms/step on C4.

This patch makes DSparkSpeculator draft exactly k_c = dynamic_sd_lookup[num_reqs]
tokens per request:
  1. Filters DFlashCudaGraphManager capture descriptors to the exact (s, s*k_c)
     pairs used at runtime (4 draft graphs instead of 8: (1,5),(2,10),(3,9),(4,12)),
     saving capture time and VRAM.
  2. Runs prepare_dflash_inputs, attention metadata, and FULL graph dispatch at
     uniform_token_count = k_c for each batch size s.
  3. Runs _sample_sequential / _sample_sequential_topk for n_spec = k_c steps
     using precomputed anchor indices for k_c, and zeroes trailing confidence
     columns k_c..k_max-1 so dspark_adaptive.py stays exact.
  4. Keeps k_max during dummy_run memory profiling so VRAM headroom stays conservative.
"""

from __future__ import annotations

import os
from itertools import groupby

ENV_FLAG = "DSV41_DSPARK_PER_BATCH_DRAFT"
LOG_ENGAGED = "dsv41: dspark per-batch draft armed"
LOG_DISARMED = "dsv41: dspark per-batch draft DISABLED ->"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def install(env=None) -> str:
    env = os.environ if env is None else env
    if not enabled(env):
        return "off"

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    if getattr(DSparkSpeculator.__init__, "_dsv41_pbd", False):
        return "already installed"

    stock_init = DSparkSpeculator.__init__
    stock_init_cg = DSparkSpeculator.init_cudagraph_manager
    stock_propose = DSparkSpeculator.propose
    stock_generate_draft = DSparkSpeculator._generate_draft

    def __init__(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
        self._dsv41_pbd_lookup: list[int] | None = None
        self._dsv41_pbd_anchors: dict[int, object] = {}
        self._dsv41_pbd_max_k: int = int(self.num_speculative_steps)
        self._dsv41_pbd_active_k: int = int(self.num_speculative_steps)

        spec = self.speculative_config
        if (
            spec is not None
            and spec.uses_dynamic_speculative_decoding()
            and getattr(self, "sample_from_anchor", False)
        ):
            import torch

            lookup = build_dynamic_sd_schedule_lookup(
                spec.num_speculative_tokens_per_batch_size,
                vllm_max_batch_size=self.max_num_reqs,
                vllm_num_speculative_tokens=self._dsv41_pbd_max_k,
            )
            # Only activate if tiers actually vary below max_k and stay >= 1.
            if all(k >= 1 for k in lookup[1:]) and len(set(lookup[1:])) > 1:
                self._dsv41_pbd_lookup = lookup
                for k in sorted(set(lookup[1:])):
                    self._dsv41_pbd_anchors[k] = (
                        torch.arange(self.max_num_reqs, dtype=torch.int64, device=self.device) * k
                    )
                tiers_desc = ",".join(f"{s}:{lookup[s]}" for s in range(1, self.max_num_reqs + 1))
                print(f"dsv41: dspark per-batch draft armed (tiers={tiers_desc})", flush=True)
            else:
                print(
                    "dsv41: dspark per-batch draft DISABLED -> tiers do not vary below max_k",
                    flush=True,
                )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        stock_init_cg(self, cudagraph_mode)
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        mgr = getattr(self, "query_cudagraph_manager", None)
        if lookup is None or mgr is None or not mgr.needs_capture():
            return
        # Restrict FULL draft capture descriptors to the exact (s, s*k_c, k_c) pairs.
        full_descs = mgr._capture_descs.get(CUDAGraphMode.FULL)
        if not full_descs:
            return
        wanted = []
        for num_active_loras in mgr.lora_capture_cases:
            for s in range(1, self.max_num_reqs + 1):
                k_c = lookup[s]
                wanted.append(
                    BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.FULL,
                        num_tokens=s * k_c,
                        num_reqs=s,
                        uniform_token_count=k_c,
                        num_active_loras=num_active_loras,
                    )
                )
        wanted.sort(key=lambda d: d.num_tokens, reverse=True)
        mgr._capture_descs[CUDAGraphMode.FULL] = wanted
        # Rebuild _candidates cleanly from the filtered _capture_descs.
        mgr._candidates.clear()
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            mode_descs = tuple(reversed(mgr._capture_descs.get(mode, [])))
            for num_active_loras in mgr.lora_capture_cases:
                lora_descs = [d for d in mode_descs if d.num_active_loras == num_active_loras]
                current_range_start = 0
                for num_tokens, group in groupby(lora_descs, lambda d: d.num_tokens):
                    matching = list(group)
                    for i in range(current_range_start, num_tokens + 1):
                        key = (i, num_active_loras)
                        mgr._candidates.setdefault(key, []).extend(matching)
                    current_range_start = num_tokens + 1

    def _sample_with_k(self, num_reqs: int, head_hidden, n_spec: int) -> None:
        import torch

        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        anchor_idx = self._dsv41_pbd_anchors.get(n_spec, self._anchor_idx)
        prev = self.input_buffers.input_ids[anchor_idx[:num_reqs]]

        if self._draft_topk is not None:
            base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
            base_logits.fill_(float("-inf"))
            for i in range(n_spec):
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                logits_i = self.model.apply_markov_bias_gathered(
                    markov_embed,
                    base_logits[:, i],
                    base_values[:, i],
                    draft_indices[:, i],
                )
                draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i
        else:
            for i in range(n_spec):
                markov_embed = self.model.markov_embed(prev)
                if self.enable_adaptive_verification:
                    confidence_markov_embeds.append(markov_embed)
                bias = self.model.markov_bias(markov_embed)
                logits_i = base_logits[:, i] + bias
                draft_sampled_i = self._sample_logits(logits_i, idx_map[:, i], sample_pos[:, i], i)
                self.draft_tokens[:num_reqs, i] = draft_sampled_i
                prev = draft_sampled_i

        if self.enable_adaptive_verification:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence.view(num_reqs, n_spec)
            if n_spec < self._dsv41_pbd_max_k:
                self.draft_token_confidence_probs[:num_reqs, n_spec:].zero_()

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        if lookup is None:
            return stock_generate_draft(
                self,
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
        n_spec = num_tokens_padded // num_reqs if num_reqs > 0 else self._dsv41_pbd_max_k
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        _sample_with_k(self, num_reqs, head_hidden, n_spec)

    def propose(self, input_batch, *args, **kwargs):
        lookup = getattr(self, "_dsv41_pbd_lookup", None)
        if lookup is None:
            return stock_propose(self, input_batch, *args, **kwargs)
        dummy_run = bool(kwargs.get("dummy_run", False))
        skip_attn = bool(kwargs.get("skip_attn_for_dummy_run", False))
        num_reqs = input_batch.num_reqs
        if (dummy_run and skip_attn) or not (1 <= num_reqs < len(lookup)):
            k_c = self._dsv41_pbd_max_k
        else:
            k_c = lookup[num_reqs]
        prev_q = self.num_query_per_req
        prev_s = self.num_speculative_steps
        self.num_query_per_req = k_c
        self.num_speculative_steps = k_c
        try:
            return stock_propose(self, input_batch, *args, **kwargs)
        finally:
            self.num_query_per_req = prev_q
            self.num_speculative_steps = prev_s

    __init__._dsv41_pbd = True
    DSparkSpeculator.__init__ = __init__
    DSparkSpeculator.init_cudagraph_manager = init_cudagraph_manager
    DSparkSpeculator._generate_draft = _generate_draft
    DSparkSpeculator.propose = propose
    return "hooks bound to DSparkSpeculator"
