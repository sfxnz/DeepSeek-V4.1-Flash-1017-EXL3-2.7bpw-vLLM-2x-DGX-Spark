#!/usr/bin/env python3
"""Perf7 Wave 2 Decode Track C1: Chained 2-Block DSpark (mode1_b1_self_kv).

Wave 1 falsification (`perf7/microbench/f_dspark_block2_results.json`, #62):
  - STRONG GO (`go_gate_pass=True`, 206 live steps, 0 swap-out).
  - Reusing Block-1's existing self-KV at [P..P+4] (`mode1_b1_self_kv`, 0 ms pre-pass)
    delivers +3.82 extra accepted tokens given Block-1 5/5 (9.82/11, 9.59 tok/step
    overall vs 5.88 baseline, +63% tok/step) on structured output while `min(b1_conf)
    >= 0.80` triggers 0/119 (0.0%) on prose/prose_long (0 ms overhead on prose).

Architecture:
  1. Zero extra draft CUDA graphs:
     - Block-2 reuses the exact existing captured `query_cudagraph_manager` `B*k_base`
       full graph (0 MiB extra graph memory, 0 s extra startup capture), bookended by
       two ~10 us Triton kernels (`_prepare_block2_tokens_kernel` + per-group
       `_prepare_block2_slots_kernel` and `_commit_block2_drafts_kernel`).
  2. Zero CPU-GPU sync & exact TP=2 lockstep:
     - `Block2SchedulerGate` tracks causal per-request acceptance streaks on CPU
       (`enter_streak=2`, `exit_misses=1`, `b2_zero_backoff=2`, `cooldown=4`).
     - Both TP ranks compute the exact same per-request Block-2 depth deterministically
       from `scheduler_output` and CPU `num_computed_tokens_np`, so NCCL AllReduces
       inside the 3 draft layers never diverge.
     - Per-request GPU confidence gate (`min(b1_conf) >= tau_b1_min`) and null-block-0
       slot guard (`bid <= 0` -> `PAD_SLOT_ID = -1` and `gate_ok = 0`) execute on GPU
       with zero host syncs.
  3. Clean composition with `sam_draft_ext`, `prefill_dspark_slice`, `ttft_early_token0`,
     and `dspark_adaptive`:
     - SAM B2 takes priority on verbatim/code/RAG spans (0 ms GPU cost); Block-2 fills
       non-copy high-confidence structured spans where SAM returns [].
     - Shared max-composed `req_states.draft_tokens` (`k_wide`), `load_model()` sampler
       widening, and temporary `decode_query_len` bump in `prepare_inputs` (restored in
       `finally:` so `dummy_run` CUDA graph capture sizes stay intact).
  4. No arbitrary hard caps (AGENTS.md Sec 9):
     - Default `DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH="1-2:4,3-4:2"` targets exact captured
       verify graphs M=10 (C1 k=9), M=20 (C2 k=9), M=24 (C3 k=7), M=32 (C4 k=7) inside
       `P2B_WIDE_ROWS=32`, and accepts any custom batch/depth ranges via env.

Top-level imports are stdlib only.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field

ENV_FLAG = "DSV41_DSPARK_BLOCK2"
ENV_TAU_B1_MIN = "DSV41_DSPARK_BLOCK2_TAU_B1"
ENV_TAU_B2_TOK = "DSV41_DSPARK_BLOCK2_TAU_B2_TOK"
ENV_ENTER_STREAK = "DSV41_DSPARK_BLOCK2_ENTER_STREAK"
ENV_EXIT_MISSES = "DSV41_DSPARK_BLOCK2_EXIT_MISSES"
ENV_B2_ZERO_BACKOFF = "DSV41_DSPARK_BLOCK2_ZERO_BACKOFF"
ENV_COOLDOWN_STEPS = "DSV41_DSPARK_BLOCK2_COOLDOWN"
ENV_DEPTH_BY_BATCH = "DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH"

# Default targets exact captured target verify graphs M=10 (C1 k=9) and M=20 (C2 k=9)
# without forcing M=32 capture (which regresses C4 struct and ptoks=25..31 TTFT by +29ms).
DEFAULT_DEPTH_BY_BATCH = "1-2:4"

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: dspark block2 worker armed"
LOG_ENGAGED_SCHED = "dsv41: dspark block2 scheduler armed"
LOG_ENGAGED_WORKER = LOG_ENGAGED
LOG_DISARMED = "dsv41: dspark block2 DISABLED ->"

_TRITON_KERNELS = None
_B2_DISARMED = False


def parse_depth_by_batch(spec: str) -> tuple[tuple[int, int, int], ...]:
    """Parse '1-2:4,3-4:2' into sorted (lo_b, hi_b, k_b2) ranges (no arbitrary hard caps)."""
    text = (spec or "").strip()
    if not text:
        return ()
    ranges: list[tuple[int, int, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"invalid {ENV_DEPTH_BY_BATCH} entry {part!r}: expected 'lo-hi:k' or 'b:k'")
        b_part, k_part = part.split(":", 1)
        k_val = int(k_part.strip())
        if k_val < 0:
            raise ValueError(f"negative Block-2 depth {k_val} in {part!r}")
        if "-" in b_part:
            lo_s, hi_s = b_part.split("-", 1)
            lo_b, hi_b = int(lo_s.strip()), int(hi_s.strip())
        else:
            lo_b = hi_b = int(b_part.strip())
        if lo_b < 1 or hi_b < lo_b:
            raise ValueError(f"invalid batch range {b_part!r} in {part!r}")
        ranges.append((lo_b, hi_b, k_val))
    ranges.sort()
    return tuple(ranges)


@dataclass(frozen=True)
class Block2Config:
    enabled: bool = False
    tau_b1_min: float = 0.80
    tau_b2_tok: float = 0.0
    enter_streak: int = 2
    exit_misses: int = 1
    b2_zero_backoff: int = 2
    cooldown_steps: int = 4
    depth_by_batch: tuple[tuple[int, int, int], ...] = field(
        default_factory=lambda: parse_depth_by_batch(DEFAULT_DEPTH_BY_BATCH)
    )

    def depth_for_batch(self, batch_size: int, k_base: int = 5) -> int:
        if not self.enabled or batch_size < 1 or k_base < 1:
            return 0
        for lo_b, hi_b, k_val in self.depth_by_batch:
            if lo_b <= batch_size <= hi_b:
                return min(k_val, k_base)
        return 0

    def max_extra_for_k(self, k_base: int = 5) -> int:
        if not self.enabled or not self.depth_by_batch or k_base < 1:
            return 0
        return min(k_base, max(k_val for _, _, k_val in self.depth_by_batch))


def config_from_env(env=None) -> Block2Config:
    env = os.environ if env is None else env
    on = (env.get(ENV_FLAG, "0") or "0").strip() == "1"
    tau_b1 = float((env.get(ENV_TAU_B1_MIN, "0.80") or "0.80").strip())
    tau_b2 = float((env.get(ENV_TAU_B2_TOK, "0.0") or "0.0").strip())
    enter_streak = int((env.get(ENV_ENTER_STREAK, "2") or "2").strip())
    exit_misses = int((env.get(ENV_EXIT_MISSES, "1") or "1").strip())
    zero_backoff = int((env.get(ENV_B2_ZERO_BACKOFF, "2") or "2").strip())
    cooldown = int((env.get(ENV_COOLDOWN_STEPS, "4") or "4").strip())
    depth_spec = env.get(ENV_DEPTH_BY_BATCH, DEFAULT_DEPTH_BY_BATCH)
    if not (0.0 <= tau_b1 <= 1.0) or not (0.0 <= tau_b2 <= 1.0):
        raise ValueError(f"thresholds must be in [0, 1], got tau_b1={tau_b1}, tau_b2={tau_b2}")
    if enter_streak < 1 or exit_misses < 1 or zero_backoff < 1 or cooldown < 0:
        raise ValueError("hysteresis counts must be >= 1 and cooldown >= 0")
    ranges = parse_depth_by_batch(depth_spec)
    if on and not any(k > 0 for _, _, k in ranges):
        on = False
    return Block2Config(
        enabled=on,
        tau_b1_min=tau_b1,
        tau_b2_tok=tau_b2,
        enter_streak=enter_streak,
        exit_misses=exit_misses,
        b2_zero_backoff=zero_backoff,
        cooldown_steps=cooldown,
        depth_by_batch=ranges,
    )


# ---------------------------------------------------------------------------
# Causal Hysteresis Gate (shared by EngineCore Scheduler & TP=2 Worker shadow)
# ---------------------------------------------------------------------------

@dataclass
class _ReqBlock2State:
    armed: bool = False
    full_hit_streak: int = 0
    miss_streak: int = 0
    b2_zero_streak: int = 0
    cooldown_left: int = 0
    last_scheduled_b2: int = 0
    last_computed: int = -1


class Block2SchedulerGate:
    """Per-request causal Block-2 hysteresis state machine (pure CPU, ~0.2 us/step)."""

    def __init__(self, cfg: Block2Config) -> None:
        self.cfg = cfg
        self._reqs: dict[str, _ReqBlock2State] = {}

    def on_add_request(self, req_id: str) -> None:
        self._reqs[req_id] = _ReqBlock2State()

    def on_remove_request(self, req_id: str) -> None:
        self._reqs.pop(req_id, None)

    def prune_to_active(self, active_req_ids: set[str]) -> None:
        if len(self._reqs) > len(active_req_ids) + 64:
            for rid in list(self._reqs):
                if rid not in active_req_ids:
                    del self._reqs[rid]

    def on_committed_step(
        self,
        req_id: str,
        num_new_tokens: int,
        k_base: int,
        scheduled_b2: int | None = None,
    ) -> None:
        st = self._reqs.get(req_id)
        if st is None:
            st = _ReqBlock2State()
            self._reqs[req_id] = st
        accepted = max(0, int(num_new_tokens) - 1)
        actual_b2 = st.last_scheduled_b2 if scheduled_b2 is None else max(0, int(scheduled_b2))

        if st.cooldown_left > 0:
            st.cooldown_left -= 1

        if accepted >= k_base:
            st.full_hit_streak += 1
            st.miss_streak = 0
            if actual_b2 > 0:
                extra_acc = accepted - k_base
                if extra_acc <= 0:
                    st.b2_zero_streak += 1
                    if st.b2_zero_streak >= self.cfg.b2_zero_backoff:
                        st.armed = False
                        st.full_hit_streak = 0
                        st.b2_zero_streak = 0
                        st.cooldown_left = self.cfg.cooldown_steps
                else:
                    st.b2_zero_streak = 0
                    st.cooldown_left = 0
            if st.cooldown_left == 0 and st.full_hit_streak >= self.cfg.enter_streak:
                st.armed = True
        else:
            st.full_hit_streak = 0
            st.miss_streak += 1
            if st.armed and st.miss_streak >= self.cfg.exit_misses:
                st.armed = False
                st.b2_zero_streak = 0
        if scheduled_b2 is None:
            st.last_scheduled_b2 = 0

    def observe_worker_computed(self, req_id: str, num_computed: int, k_base: int, is_prefill: bool) -> None:
        """TP=2 deterministic worker-side update from CPU num_computed_tokens_np."""
        st = self._reqs.get(req_id)
        if st is None:
            st = _ReqBlock2State(last_computed=int(num_computed))
            self._reqs[req_id] = st
            return
        if is_prefill:
            st.last_computed = int(num_computed)
            st.armed = False
            st.full_hit_streak = 0
            st.miss_streak = 0
            return
        delta = int(num_computed) - st.last_computed
        st.last_computed = int(num_computed)
        if delta > 0:
            self.on_committed_step(req_id, delta, k_base)

    def mark_scheduled_b2(self, req_id: str, k_b2: int) -> None:
        st = self._reqs.get(req_id)
        if st is not None:
            st.last_scheduled_b2 = max(0, int(k_b2))

    def is_armed(self, req_id: str) -> bool:
        st = self._reqs.get(req_id)
        return bool(st is not None and st.armed and st.cooldown_left == 0)

    def select_extension_mode(
        self,
        req_id: str,
        sam_ext: list[int],
        batch_size: int,
        k_base: int,
        remaining_tokens_budget: int | None = None,
        use_structured_output: bool = False,
    ) -> tuple[str, int, list[int]]:
        """Arbitrate cleanly between SAM B2 (0 ms GPU) and Block-2 DSpark."""
        if use_structured_output:
            return "none", 0, []
        if sam_ext:
            return "sam", len(sam_ext), list(sam_ext)
        if not self.cfg.enabled or not self.is_armed(req_id):
            return "none", 0, []
        k_b2 = self.cfg.depth_for_batch(batch_size, k_base=k_base)
        if remaining_tokens_budget is not None:
            k_b2 = min(k_b2, max(0, int(remaining_tokens_budget) - k_base))
        if k_b2 <= 0:
            return "none", 0, []
        self.mark_scheduled_b2(req_id, k_b2)
        return "block2", k_b2, [-1] * k_b2


def resolve_worker_block2_depths(
    req_ids: list[str],
    scheduled_spec_decode_tokens: dict[str, list[int]] | None,
    worker_gate: Block2SchedulerGate | None,
    cfg: Block2Config,
    k_base: int,
    has_prefill: bool,
    has_structured_output: bool = False,
    next_spec_tokens: int = 0,
) -> tuple[bool, list[int]]:
    """TP=2 lockstep deterministic per-request Block-2 depth decision (pure CPU).

    - Prefill / structured-output / disabled batches -> all 0.
    - Primary async signal: EngineCore sets `scheduler_output.num_spec_tokens_to_schedule =
      k_base + k_b2` (native dataclass field serialized identically to both TP ranks) when
      at least one decode request is armed for Block-2 on step t+1. Every non-SAM request
      receives `k_b2` here while GPU `_prepare_block2_tokens_kernel` gates each request
      individually on `min(b1_conf) >= tau_b1_min` and `bid > 0`.
    - Sync fallback: if `next_spec_tokens <= k_base`, checks whether `sched_drafts` carries
      explicit Block-2 placeholders (`all(t < 0)` in `[k_base:]`).
    """
    num_reqs = len(req_ids)
    if not cfg.enabled or k_base <= 0 or num_reqs <= 0 or has_prefill or has_structured_output:
        return False, [0] * num_reqs
    sched = scheduled_spec_decode_tokens or {}
    next_extra = min(max(0, int(next_spec_tokens) - k_base), k_base) if next_spec_tokens > k_base else 0
    per_req: list[int] = []
    any_b2 = False
    for rid in req_ids:
        toks = sched.get(rid)
        has_sam_tail = bool(toks and len(toks) > k_base and any(t >= 0 for t in toks[k_base:]))
        if has_sam_tail:
            # SAM extension already owns this request at 0 ms GPU cost.
            per_req.append(0)
            continue
        if next_extra > 0:
            per_req.append(next_extra)
            any_b2 = True
            if worker_gate is not None:
                worker_gate.mark_scheduled_b2(rid, next_extra)
        elif toks and len(toks) > k_base:
            # Explicit Block-2 placeholders (all < 0 in [k_base:]).
            k_req = min(len(toks) - k_base, k_base)
            per_req.append(k_req)
            if k_req > 0:
                any_b2 = True
                if worker_gate is not None:
                    worker_gate.mark_scheduled_b2(rid, k_req)
        else:
            per_req.append(0)
    return any_b2, per_req


# ---------------------------------------------------------------------------
# GPU Triton Bookend Kernels (~25 us total, 0 CPU-GPU syncs, null-block-0 safe)
# ---------------------------------------------------------------------------

def get_block2_triton_kernels():
    """Compile and cache the 3 tiny Triton kernels lazily on GPU."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    from vllm.triton_utils import tl, triton

    @triton.jit
    def _prepare_block2_tokens_kernel(
        b1_draft_ptr,
        b1_draft_stride,
        b1_conf_ptr,
        b1_conf_stride,
        input_ids_ptr,
        positions_ptr,
        seq_lens_ptr,
        sample_pos_ptr,
        req_k_b2_ptr,
        saved_b1_draft_ptr,
        saved_b1_conf_ptr,
        gate_ok_ptr,
        noise_token_id,
        max_model_len,
        tau_b1_min,
        k_base: tl.constexpr,
        K_BLOCK: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, K_BLOCK)
        m = offs < k_base

        d1 = tl.load(b1_draft_ptr + r * b1_draft_stride + offs, mask=m, other=0)
        c1 = tl.load(b1_conf_ptr + r * b1_conf_stride + offs, mask=m, other=1.0)
        tl.store(saved_b1_draft_ptr + r * k_base + offs, d1, mask=m)
        tl.store(saved_b1_conf_ptr + r * k_base + offs, c1, mask=m)

        d_last = tl.load(b1_draft_ptr + r * b1_draft_stride + (k_base - 1)).to(tl.int32)
        new_ids = tl.where(offs == 0, d_last, noise_token_id)
        base_tok = r * k_base + offs
        tl.store(input_ids_ptr + base_tok, new_ids, mask=m)

        old_pos = tl.load(positions_ptr + base_tok, mask=m, other=0)
        new_pos = old_pos + k_base
        in_len = new_pos < max_model_len
        clamped_pos = tl.where(in_len, new_pos, max_model_len - 1)
        tl.store(positions_ptr + base_tok, clamped_pos, mask=m)
        tl.store(sample_pos_ptr + base_tok, clamped_pos + 1, mask=m)

        old_seq = tl.load(seq_lens_ptr + r)
        new_seq = tl.minimum(old_seq + k_base, max_model_len)
        tl.store(seq_lens_ptr + r, new_seq)

        k_req = tl.load(req_k_b2_ptr + r)
        c1_min = tl.min(tl.where(m, c1, 2.0), axis=0)
        oob_cnt = tl.sum(tl.where(m & (offs < k_req), tl.where(in_len, 0, 1), 0), axis=0)
        ok = (k_req > 0) & (c1_min >= tau_b1_min) & (oob_cnt == 0)
        tl.store(gate_ok_ptr + r, ok.to(tl.int8))

    @triton.jit
    def _prepare_block2_slots_kernel(
        positions_ptr,
        block_table_ptr,
        bt_stride,
        slot_map_ptr,
        req_k_b2_ptr,
        gate_ok_ptr,
        max_blocks_per_req,
        block_size,
        max_model_len,
        PAD_SLOT_ID: tl.constexpr,
        k_base: tl.constexpr,
        K_BLOCK: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, K_BLOCK)
        m = offs < k_base
        base_tok = r * k_base + offs

        k_req = tl.load(req_k_b2_ptr + r)
        pos = tl.load(positions_ptr + base_tok, mask=m, other=0)
        bnum = pos // block_size
        in_bt = m & (pos >= 0) & (pos < max_model_len) & (bnum >= 0) & (bnum < max_blocks_per_req)
        bid = tl.load(block_table_ptr + r * bt_stride + bnum, mask=in_bt, other=0)
        valid_slot = in_bt & (bid > 0)
        # Gate KV writes on (offs < k_req) so non-Block-2 rows (e.g. SAM k_req==0) and
        # unused Block-2 tail slots write PAD_SLOT_ID and never touch KV blocks.
        slot = tl.where(valid_slot & (offs < k_req), bid * block_size + (pos % block_size), PAD_SLOT_ID)
        tl.store(slot_map_ptr + base_tok, slot, mask=m)

        bad_cnt = tl.sum(tl.where(m & (offs < k_req), tl.where(valid_slot, 0, 1), 0), axis=0)
        if bad_cnt > 0:
            tl.store(gate_ok_ptr + r, tl.zeros((), dtype=tl.int8))

    @triton.jit
    def _commit_block2_drafts_kernel(
        saved_b1_draft_ptr,
        saved_b1_conf_ptr,
        b2_draft_ptr,
        b2_draft_stride,
        b2_conf_ptr,
        b2_conf_stride,
        req_k_b2_ptr,
        gate_ok_ptr,
        wide_draft_ptr,
        wide_draft_stride,
        restore_conf_ptr,
        restore_conf_stride,
        tau_b2_tok,
        k_base: tl.constexpr,
        k_wide: tl.constexpr,
        K_BLOCK: tl.constexpr,
    ):
        r = tl.program_id(0)
        ok = tl.load(gate_ok_ptr + r) != 0
        k_req = tl.load(req_k_b2_ptr + r)

        offs = tl.arange(0, K_BLOCK)
        mb = offs < k_base
        d1 = tl.load(saved_b1_draft_ptr + r * k_base + offs, mask=mb, other=0)
        c1 = tl.load(saved_b1_conf_ptr + r * k_base + offs, mask=mb, other=0.0)
        tl.store(wide_draft_ptr + r * wide_draft_stride + offs, d1, mask=mb)
        tl.store(restore_conf_ptr + r * restore_conf_stride + offs, c1, mask=mb)

        d2 = tl.load(b2_draft_ptr + r * b2_draft_stride + offs, mask=mb, other=0)
        c2 = tl.load(b2_conf_ptr + r * b2_conf_stride + offs, mask=mb, other=0.0)
        below = mb & (c2 < tau_b2_tok)
        first_bad = tl.min(tl.where(below, offs, k_base), axis=0)
        keep2 = ok & mb & (offs < k_req) & (offs < first_bad) & ((k_base + offs) < k_wide)
        # Never write -1 into GPU draft_tokens (combine_sampled_and_draft_tokens and
        # rejection_sampler index directly by draft_token); 0 is valid in-vocab and lossless.
        out2 = tl.where(keep2, d2, 0)
        tl.store(
            wide_draft_ptr + r * wide_draft_stride + k_base + offs,
            out2,
            mask=mb & ((k_base + offs) < k_wide),
        )
        # Clear any columns past 2*k_base (e.g. when SAM widens k_wide to 15) with valid id 0.
        tail_start = 2 * k_base
        if tail_start < k_wide:
            for col in range(tail_start, k_wide):
                tl.store(wide_draft_ptr + r * wide_draft_stride + col, 0)

    _TRITON_KERNELS = (
        _prepare_block2_tokens_kernel,
        _prepare_block2_slots_kernel,
        _commit_block2_drafts_kernel,
    )
    return _TRITON_KERNELS


# ---------------------------------------------------------------------------
# Wide Spec-Decode Metrics Compatibility (k_wide > num_spec_tokens)
# ---------------------------------------------------------------------------

def _patch_wide_spec_metrics() -> None:
    """Allow SpecDecodingStats and RequestSpecDecodeMetrics to record k > k_base safely.

    Keeps aggregate num_draft_tokens / num_accepted_tokens exact (so mean acceptance
    length reflects true Block-2 / SAM tokens/step) while keeping fixed-width per-pos
    arrays compatible with SpecDecodingLogging and SpecDecodingProm.
    """
    try:
        from vllm.v1.spec_decode.metrics import SpecDecodingStats

        if not getattr(SpecDecodingStats.observe_draft, "_dsv41_wide_safe", False):
            def _observe_draft_wide(self, num_draft_tokens: int, num_accepted_tokens: int):
                self.num_drafts += 1
                self.num_draft_tokens += num_draft_tokens
                self.num_accepted_tokens += num_accepted_tokens
                n_acc = min(int(num_accepted_tokens), len(self.num_accepted_tokens_per_pos))
                for i in range(n_acc):
                    self.num_accepted_tokens_per_pos[i] += 1
                n_dr = min(int(num_draft_tokens), len(self.num_draft_tokens_per_pos))
                for i in range(n_dr):
                    self.num_draft_tokens_per_pos[i] += 1

            _observe_draft_wide._dsv41_wide_safe = True
            SpecDecodingStats.observe_draft = _observe_draft_wide
    except Exception:  # noqa: BLE001
        pass

    try:
        from vllm.v1.metrics.stats import RequestSpecDecodeMetrics

        if not getattr(RequestSpecDecodeMetrics.observe, "_dsv41_wide_safe", False):
            orig_req_observe = RequestSpecDecodeMetrics.observe

            @functools.wraps(orig_req_observe)
            def _req_observe_wide(self, num_draft_tokens: int, num_accepted: int, detailed: bool = False):
                if num_accepted >= len(self.histogram):
                    self.histogram.extend([0] * (num_accepted + 1 - len(self.histogram)))
                return orig_req_observe(self, num_draft_tokens, num_accepted, detailed=detailed)

            _req_observe_wide._dsv41_wide_safe = True
            RequestSpecDecodeMetrics.observe = _req_observe_wide
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# EngineCore Scheduler Hooks
# ---------------------------------------------------------------------------

def _install_scheduler_hooks(cfg: Block2Config) -> str:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    _patch_wide_spec_metrics()
    if getattr(Scheduler, "_dsv41_b2_installed", False):
        return "already installed"

    orig_init = Scheduler.__init__
    orig_add = Scheduler.add_request
    orig_finish = Scheduler.finish_requests
    orig_preempt = Scheduler._preempt_request
    orig_update_from_output = Scheduler.update_from_output
    orig_update_out = Scheduler._update_request_with_output
    orig_update_drafts = Scheduler.update_draft_token_ids
    orig_async_after = AsyncScheduler._update_after_schedule

    def sched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._dsv41_b2 = Block2SchedulerGate(cfg)
        print(
            f"dsv41: dspark block2 scheduler armed (tau_b1={cfg.tau_b1_min}, "
            f"enter_streak={cfg.enter_streak}, depth={cfg.depth_by_batch})",
            flush=True,
        )

    def sched_add(self, request, *args, **kwargs):
        out = orig_add(self, request, *args, **kwargs)
        gate = getattr(self, "_dsv41_b2", None)
        if gate is not None:
            gate.on_add_request(request.request_id)
        return out

    def sched_finish(self, request_ids, *args, **kwargs):
        gate = getattr(self, "_dsv41_b2", None)
        if gate is not None:
            ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            for rid in ids:
                gate.on_remove_request(rid)
        return orig_finish(self, request_ids, *args, **kwargs)

    def sched_preempt(self, request, *args, **kwargs):
        gate = getattr(self, "_dsv41_b2", None)
        if gate is not None:
            gate.on_remove_request(request.request_id)
        return orig_preempt(self, request, *args, **kwargs)

    def sched_update_from_output(self, scheduler_output, model_runner_output, *args, **kwargs):
        prev = getattr(self, "_dsv41_b2_commit_sched", None)
        self._dsv41_b2_commit_sched = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        try:
            return orig_update_from_output(self, scheduler_output, model_runner_output, *args, **kwargs)
        finally:
            self._dsv41_b2_commit_sched = prev

    def sched_update_out(self, request, new_token_ids, *args, **kwargs):
        new_toks, stopped = orig_update_out(self, request, new_token_ids, *args, **kwargs)
        gate = getattr(self, "_dsv41_b2", None)
        if gate is not None:
            if stopped:
                gate.on_remove_request(request.request_id)
            else:
                k_base = int(self.num_spec_tokens)
                commit_sched = getattr(self, "_dsv41_b2_commit_sched", None)
                if commit_sched is not None:
                    comm_toks = commit_sched.get(request.request_id)
                    # Exact Block-2 count of the committing step (immune to async pipeline lag).
                    committed_b2 = (
                        len(comm_toks) - k_base
                        if (comm_toks and len(comm_toks) > k_base and all(t < 0 for t in comm_toks[k_base:]))
                        else 0
                    )
                else:
                    committed_b2 = None
                gate.on_committed_step(request.request_id, len(new_toks), k_base, scheduled_b2=committed_b2)
        return new_toks, stopped

    def sched_update_drafts(self, draft_token_ids, *args, **kwargs):
        k_base = int(self.num_spec_tokens)
        raw_lists = getattr(draft_token_ids, "draft_token_ids", None)
        req_ids = getattr(draft_token_ids, "req_ids", ())
        if raw_lists is not None and k_base > 0:
            for i, toks in enumerate(raw_lists):
                if len(toks) <= k_base:
                    continue
                req = self.requests.get(req_ids[i]) if i < len(req_ids) else None
                if req is not None and getattr(req, "use_structured_output", False):
                    raw_lists[i] = toks[:k_base]
                    continue
                # Trim trailing -1 padding while preserving valid contiguous Block-2 prefix.
                end = k_base
                while end < len(toks) and toks[end] >= 0:
                    end += 1
                if req is not None:
                    rem = max(0, int(req.max_tokens) - len(req.output_token_ids) - 1)
                    end = min(end, max(k_base, rem))
                raw_lists[i] = toks[:end]
        orig_update_drafts(self, draft_token_ids, *args, **kwargs)
        gate = getattr(self, "_dsv41_b2", None)
        if gate is not None and k_base > 0:
            for rid in req_ids:
                req = self.requests.get(rid)
                if req is not None and len(req.spec_token_ids) > k_base:
                    gate.mark_scheduled_b2(rid, len(req.spec_token_ids) - k_base)

    def async_after_schedule(self, scheduler_output, *args, **kwargs):
        orig_async_after(self, scheduler_output, *args, **kwargs)
        gate = getattr(self, "_dsv41_b2", None)
        if gate is None:
            return
        k_base = int(getattr(self, "num_spec_tokens", 0) or 0)
        if k_base <= 0:
            return
        sched_toks = scheduler_output.num_scheduled_tokens
        batch_size = len(sched_toks)
        max_b2_next = 0
        for req_id in sched_toks:
            req = self.requests.get(req_id)
            if req is None or req.is_prefill_chunk:
                continue
            # If SAM already extended req.spec_token_ids past k_base, SAM keeps priority!
            if len(req.spec_token_ids) != k_base:
                continue
            rem = max(0, int(req.max_tokens) - len(req.output_token_ids) - int(req.num_output_placeholders) - 1)
            mode, k_b2, ext = gate.select_extension_mode(
                req_id,
                [],
                batch_size=batch_size,
                k_base=k_base,
                remaining_tokens_budget=rem,
                use_structured_output=bool(getattr(req, "use_structured_output", False)),
            )
            if mode == "block2" and k_b2 > 0:
                req.spec_token_ids = list(req.spec_token_ids) + ext
                if k_b2 > max_b2_next:
                    max_b2_next = k_b2
        # Signal both TP=2 worker ranks in exact lockstep via native dataclass field.
        if max_b2_next > 0:
            scheduler_output.num_spec_tokens_to_schedule = k_base + max_b2_next

    Scheduler.__init__ = sched_init
    Scheduler.add_request = sched_add
    Scheduler.finish_requests = sched_finish
    Scheduler._preempt_request = sched_preempt
    Scheduler.update_from_output = sched_update_from_output
    Scheduler._update_request_with_output = sched_update_out
    Scheduler.update_draft_token_ids = sched_update_drafts
    AsyncScheduler._update_after_schedule = async_after_schedule
    Scheduler._dsv41_b2_installed = True
    return "scheduler hooks installed"


# ---------------------------------------------------------------------------
# GPU Worker + Speculator Hooks
# ---------------------------------------------------------------------------

def _widen_samplers_for_block2(runner) -> None:
    """Widen RejectionSampler and Sampler capacities created during load_model()."""
    k_base = int(getattr(runner, "_dsv41_b2_k_base", 0) or 0)
    k_wide = int(getattr(runner, "_dsv41_b2_k_wide", 0) or 0)
    if k_base <= 0 or k_wide <= k_base:
        return
    rs = getattr(runner, "rejection_sampler", None)
    if rs is not None and hasattr(rs, "num_speculative_steps"):
        rs.num_speculative_steps = max(int(rs.num_speculative_steps), k_wide)
    smp = getattr(runner, "sampler", None)
    if smp is not None and hasattr(smp, "num_speculative_tokens"):
        smp.num_speculative_tokens = max(int(smp.num_speculative_tokens), 1 + k_wide)


def _prepare_with_block2(runner, cfg: Block2Config, orig_prepare, *args, **kwargs):
    """Temporarily bump decode_query_len for Block-2 batches and update TP=2 shadow gate."""
    scheduler_output = args[0] if args else kwargs.get("scheduler_output")
    k_base = int(getattr(runner, "_dsv41_b2_k_base", 0) or 0)
    sched_drafts = (
        getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        if scheduler_output is not None
        else None
    )
    max_drafts = max((len(t) for t in sched_drafts.values()), default=0) if sched_drafts else 0
    if k_base > 0 and max_drafts > k_base and hasattr(runner, "decode_query_len"):
        orig_dql = int(runner.decode_query_len)
        runner.decode_query_len = max(orig_dql, 1 + max_drafts)
        try:
            input_batch = orig_prepare(runner, *args, **kwargs)
        finally:
            runner.decode_query_len = orig_dql
    else:
        input_batch = orig_prepare(runner, *args, **kwargs)

    # Stash exact TP=2 lockstep per-req Block-2 depths for propose().
    gate = getattr(runner, "_dsv41_b2_worker_gate", None)
    spec = getattr(runner, "speculator", None)
    if spec is not None and k_base > 0 and input_batch is not None:
        req_ids = list(getattr(input_batch, "req_ids", ()))
        num_reqs = int(getattr(input_batch, "num_reqs", len(req_ids)))
        req_ids = req_ids[:num_reqs]
        has_prefill = bool(getattr(input_batch, "has_prefill", False))
        has_struct = bool(getattr(scheduler_output, "has_structured_output_requests", False))
        next_k = int(getattr(scheduler_output, "num_spec_tokens_to_schedule", k_base) or k_base)
        any_b2, per_req = resolve_worker_block2_depths(
            req_ids,
            sched_drafts,
            gate,
            cfg,
            k_base,
            has_prefill,
            has_struct,
            next_spec_tokens=next_k,
        )
        spec._dsv41_b2_pending = (any_b2, per_req)
    return input_batch


def _wrap_speculator_propose_block2(speculator, cfg: Block2Config, max_extra: int, base_cls=None) -> bool:
    """Wrap propose cleanly (composing with prefill_dspark_slice, dspark_adaptive, sam_draft_ext)."""
    spec_cls = type(speculator)
    if base_cls is None:
        base_cls = next((c for c in spec_cls.__mro__ if "propose" in c.__dict__), spec_cls)
    target_cls = spec_cls if "propose" in spec_cls.__dict__ else base_cls
    if getattr(target_cls.propose, "_dsv41_b2_wrapped", False):
        return False

    orig_propose = target_cls.propose

    @functools.wraps(orig_propose)
    def propose_block2(
        spec_self,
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
        global _B2_DISARMED
        import torch

        out = orig_propose(
            spec_self,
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
            dp_sync=dp_sync,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
        )

        k_base = int(spec_self.num_speculative_steps)
        k_wide = max(int(getattr(spec_self, "_dsv41_wide_k", 0) or 0), k_base + max_extra)
        r = int(out.shape[0])
        wide_buf = getattr(spec_self, "_dsv41_b2_wide_buf", None)
        if wide_buf is None or wide_buf.shape[0] < r or wide_buf.shape[1] != k_wide:
            wide_buf = torch.zeros(
                (max(spec_self.max_num_reqs, r), k_wide),
                dtype=out.dtype,
                device=out.device,
            )
            spec_self._dsv41_b2_wide_buf = wide_buf
            spec_self._dsv41_b2_tail_dirty = False

        pending = getattr(spec_self, "_dsv41_b2_pending", (False, ()))
        spec_self._dsv41_b2_pending = (False, ())
        any_b2, per_req = pending

        can_run_b2 = (
            not _B2_DISARMED
            and any_b2
            and not dummy_run
            and not skip_attn_for_dummy_run
            and not is_profile
            and bool(getattr(spec_self, "enable_adaptive_verification", False))
            and getattr(spec_self, "draft_token_confidence_probs", None) is not None
            and getattr(spec_self, "draft_logits", None) is None
            and getattr(spec_self, "sample_from_anchor", False)
            and int(getattr(spec_self, "num_query_per_req", 0)) == k_base
            and len(per_req) == r
            and k_base > 0
            and k_base <= 8
            and k_wide > k_base
            and getattr(spec_self, "draft_kv_cache_group_id", -1) >= 0
            and not torch.cuda.is_current_stream_capturing()
        )

        if not can_run_b2:
            if out.dim() == 2 and out.shape[1] < k_wide:
                copy_cols = int(out.shape[1])
                wide_buf[:r, :copy_cols].copy_(out)
                if getattr(spec_self, "_dsv41_b2_tail_dirty", False) and copy_cols < k_wide:
                    wide_buf[:r, copy_cols:k_wide].zero_()
                    spec_self._dsv41_b2_tail_dirty = False
                return wide_buf[:r]
            return out

        # Execute Block-2 using mode1_b1_self_kv by replaying the exact captured B*k_base graph.
        try:
            from vllm.config.compilation import CUDAGraphMode
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID
            from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
            from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp

            fn_tok, fn_slots, fn_commit = get_block2_triton_kernels()
            k_block = 1 << (k_base - 1).bit_length()
            if k_block < 8:
                k_block = 8
            dev = out.device
            max_r = max(spec_self.max_num_reqs, r)

            # Preallocate tiny scratch buffers once (0 dynamic allocs after first trigger).
            s_d1 = getattr(spec_self, "_dsv41_b2_s_d1", None)
            if s_d1 is None or s_d1.shape[0] < max_r:
                s_d1 = torch.empty((max_r, k_base), dtype=spec_self.draft_tokens.dtype, device=dev)
                s_c1 = torch.empty((max_r, k_base), dtype=torch.float32, device=dev)
                s_rk = torch.empty((max_r,), dtype=torch.int32, device=dev)
                s_ok = torch.empty((max_r,), dtype=torch.int8, device=dev)
                spec_self._dsv41_b2_s_d1 = s_d1
                spec_self._dsv41_b2_s_c1 = s_c1
                spec_self._dsv41_b2_s_rk = s_rk
                spec_self._dsv41_b2_s_ok = s_ok
            else:
                s_c1 = spec_self._dsv41_b2_s_c1
                s_rk = spec_self._dsv41_b2_s_rk
                s_ok = spec_self._dsv41_b2_s_ok

            s_rk[:r].copy_(torch.tensor(per_req, dtype=torch.int32, device="cpu"), non_blocking=True)

            # 1a) Save Block-1 drafts/conf & advance input_ids/positions/seq_lens/sample_pos.
            fn_tok[(r,)](
                spec_self.draft_tokens,
                spec_self.draft_tokens.stride(0),
                spec_self.draft_token_confidence_probs,
                spec_self.draft_token_confidence_probs.stride(0),
                spec_self.input_buffers.input_ids,
                spec_self.input_buffers.positions,
                spec_self.input_buffers.seq_lens,
                spec_self.sample_pos,
                s_rk,
                s_d1,
                s_c1,
                s_ok,
                int(spec_self.parallel_drafting_token_id),
                int(spec_self.max_model_len),
                float(cfg.tau_b1_min),
                k_base=k_base,
                K_BLOCK=k_block,
            )

            # 1b) Update slot_mappings for EVERY draft KV group with null-block-0 guard.
            for gid in spec_self.draft_kv_cache_group_ids:
                bt = spec_self.block_tables.input_block_tables[gid]
                bs = int(spec_self.block_tables.kernel_block_sizes[gid])
                fn_slots[(r,)](
                    spec_self.input_buffers.positions,
                    bt,
                    bt.stride(0),
                    spec_self.block_tables.slot_mappings[gid],
                    s_rk,
                    s_ok,
                    int(bt.shape[1]),
                    bs,
                    int(spec_self.max_model_len),
                    PAD_SLOT_ID=int(PAD_SLOT_ID),
                    k_base=k_base,
                    K_BLOCK=k_block,
                )

            # 2) Replay the EXACT SAME captured B*k_base draft CUDA graph!
            num_query_tokens = r * k_base
            saved_max_seq = spec_self.draft_max_seq_len
            b2_seq_ub = (input_batch.seq_lens_cpu_upper_bound + k_base).clamp(max=spec_self.max_model_len)
            spec_self.draft_max_seq_len = min(int(b2_seq_ub[:r].max().item()) + k_base, spec_self.max_model_len)
            try:
                batch_sync, num_batch_tokens = (
                    spec_self._build_uniform_batch_dp_sync(dp_sync, r, k_base)
                    if dp_sync is not None
                    else (None, num_query_tokens)
                )
                batch_desc, batch_sync = dispatch_cg_and_sync_dp(
                    spec_self.query_cudagraph_manager,
                    r,
                    num_batch_tokens,
                    uniform_token_count=k_base,
                    dp_size=spec_self.dp_size,
                    dp_rank=spec_self.dp_rank,
                    need_eager=False,
                    dp_sync=batch_sync,
                )
                num_reqs_padded = batch_desc.num_reqs or r
                num_tokens_padded = batch_desc.num_tokens
                num_tokens_across_dp = (
                    batch_sync.num_tokens_across_dp if batch_sync is not None else None
                )
                draft_attn_metadata = spec_self._build_draft_attn_metadata(
                    num_reqs=r,
                    num_reqs_padded=num_reqs_padded,
                    num_tokens_padded=num_tokens_padded,
                    seq_lens_cpu_upper_bound=b2_seq_ub,
                    step=k_base,
                    causal=spec_self._group_causal,
                )
                draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
                    spec_self.block_tables.slot_mappings[:, :num_tokens_padded],
                    spec_self.kv_cache_config,
                )
                spec_self._prepare_eplb_forward(num_query_tokens)
                if batch_desc.cg_mode == CUDAGraphMode.FULL:
                    assert spec_self.query_cudagraph_manager is not None
                    spec_self.query_cudagraph_manager.run_fullgraph(batch_desc)
                else:
                    spec_self._generate_draft(
                        r,
                        num_tokens_padded,
                        draft_attn_metadata,
                        draft_slot_mappings_by_layer,
                        num_tokens_across_dp=num_tokens_across_dp,
                        cudagraph_runtime_mode=batch_desc.cg_mode,
                    )
            finally:
                spec_self.draft_max_seq_len = saved_max_seq

            # 3) Commit [b1_drafts, gated_b2_drafts, -1...] & restore Block-1 confidences.
            fn_commit[(r,)](
                s_d1,
                s_c1,
                spec_self.draft_tokens,
                spec_self.draft_tokens.stride(0),
                spec_self.draft_token_confidence_probs,
                spec_self.draft_token_confidence_probs.stride(0),
                s_rk,
                s_ok,
                wide_buf,
                wide_buf.stride(0),
                spec_self.draft_token_confidence_probs,
                spec_self.draft_token_confidence_probs.stride(0),
                float(cfg.tau_b2_tok),
                k_base=k_base,
                k_wide=k_wide,
                K_BLOCK=k_block,
            )
            # Restore spec_self.draft_tokens[:r, :k_base] to Block-1 for any external reader.
            spec_self.draft_tokens[:r, :k_base].copy_(s_d1[:r])
            spec_self._dsv41_b2_tail_dirty = True
            return wide_buf[:r]
        except Exception as exc:  # noqa: BLE001
            _B2_DISARMED = True
            print(f"dsv41: dspark block2 DISABLED -> runtime error ({exc!r}); Block-1 stays", flush=True)
            copy_cols = min(int(out.shape[1]), k_wide)
            wide_buf[:r, :copy_cols].copy_(out[:, :copy_cols])
            if copy_cols < k_wide:
                wide_buf[:r, copy_cols:k_wide].zero_()
            return wide_buf[:r]

    propose_block2._dsv41_b2_wrapped = True
    target_cls.propose = propose_block2
    return True


def _install_worker_hooks(cfg: Block2Config) -> str:
    from vllm.v1.worker.gpu import model_runner as mr

    runner_cls = mr.GPUModelRunner
    if getattr(runner_cls, "_dsv41_b2_installed", False):
        return "already installed"

    orig_init = runner_cls.__init__
    orig_load_model = runner_cls.load_model
    orig_prepare = runner_cls.prepare_inputs

    def worker_init(self, *args, **kwargs):
        import torch

        orig_init(self, *args, **kwargs)
        k_base = int(self.num_speculative_steps)
        max_extra = cfg.max_extra_for_k(k_base)
        if k_base > 0 and max_extra > 0 and self.speculator is not None:
            cur_dt = self.req_states.draft_tokens
            cur_w = int(cur_dt.shape[1])
            k_wide = max(cur_w, k_base + max_extra)
            self._dsv41_b2_k_base = k_base
            self._dsv41_b2_k_wide = k_wide
            self._dsv41_b2_worker_gate = Block2SchedulerGate(cfg)
            self.speculator._dsv41_wide_k = k_wide
            if cur_w < k_wide:
                dt = torch.zeros(self.max_num_reqs, k_wide, dtype=cur_dt.dtype, device=self.device)
                dt[:, :cur_w].copy_(cur_dt)
                self.req_states.draft_tokens = dt
            try:
                from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

                base_cls = DFlashSpeculator if isinstance(self.speculator, DFlashSpeculator) else None
            except Exception:  # noqa: BLE001
                base_cls = None
            _wrap_speculator_propose_block2(self.speculator, cfg, max_extra, base_cls=base_cls)
            print(
                f"dsv41: dspark block2 worker armed (k_base={k_base}, k_wide={k_wide}, "
                f"tau_b1={cfg.tau_b1_min}, depth={cfg.depth_by_batch})",
                flush=True,
            )

    def worker_load_model(self, *args, **kwargs):
        out = orig_load_model(self, *args, **kwargs)
        _widen_samplers_for_block2(self)
        return out

    def worker_prepare(self, *args, **kwargs):
        return _prepare_with_block2(self, cfg, orig_prepare, *args, **kwargs)

    runner_cls.__init__ = worker_init
    runner_cls.load_model = worker_load_model
    runner_cls.prepare_inputs = worker_prepare
    runner_cls._dsv41_b2_installed = True
    return "worker hooks installed (reuses captured B*k_base draft graph; widens samplers at load_model)"


def install_scheduler(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: dspark block2 DISABLED -> {exc}", flush=True)
        return "disarmed"
    if not cfg.enabled:
        return "off"
    return _install_scheduler_hooks(cfg)


def install_worker(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: dspark block2 DISABLED -> {exc}", flush=True)
        return "disarmed"
    if not cfg.enabled:
        return "off"
    return _install_worker_hooks(cfg)


def install(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: dspark block2 DISABLED -> {exc}", flush=True)
        return "disarmed"
    if not cfg.enabled:
        return "off"
    parts = []
    try:
        parts.append(_install_scheduler_hooks(cfg))
    except Exception as exc:  # noqa: BLE001
        parts.append(f"sched_skip({exc!r})")
    try:
        parts.append(_install_worker_hooks(cfg))
    except Exception as exc:  # noqa: BLE001
        parts.append(f"worker_skip({exc!r})")
    return "; ".join(parts)
