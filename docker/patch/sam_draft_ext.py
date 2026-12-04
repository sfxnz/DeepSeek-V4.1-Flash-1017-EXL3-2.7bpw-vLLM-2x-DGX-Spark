#!/usr/bin/env python3
"""Perf7 Track B2: Zero-GPU-compute causal Suffix Automaton (SAM) draft extension past k=5.

Extends DSpark (k_base=5) speculative drafts up to k_base + max_extra (e.g. K=10..15)
using an online O(1)-amortized Suffix Automaton maintained per request on CPU in
EngineCore (~2.4 us/step) and verified losslessly by the target model.

Offline replay results (`perf7/microbench/f_sam_replay_results.json`):
- code_edit_agent: +73.2% C1 tok/s (E[acc] 4.64 -> 9.28, 95.3% trigger, 92.0% prec)
- rag_quote_json:  +30.9% C1 tok/s (E[acc] 4.38 -> 6.18, 63.3% trigger, 79.5% prec)
- prose / structured_count / selfcons: 0.0% to +0.3% (zero regression)

Attribution & License:
- Design inspired by Snowflake Arctic Inference Suffix Decoding and upstream vLLM
  suffix_decoding (Apache-2.0): https://github.com/snowflakedb/ArcticInference
- Online Suffix Automaton construction: Blumer et al. (1985).
- Clean-room stdlib implementation; top-level imports are stdlib only.

Environment variables:
- DSV41_SAM_DRAFT_EXT=1          Enable SAM draft extension (default 0 until qualified).
- DSV41_SAM_MAX_EXTRA=10         Max extra SAM tokens past k_base (default 10; 0 disables).
- DSV41_SAM_MIN_MATCH=4          Minimum causal suffix match length to trigger (default 4).
- DSV41_SAM_SPEC_FACTOR=1.0      Arctic-style adaptive cap: propose <= int(factor * match_len).
- DSV41_SAM_PATTERN_WIN=32       Trailing token window queried against SAM (default 32).
- DSV41_SAM_HYSTERESIS_MISS=3    Consecutive low-acceptance misses before brief cooldown (default 3).
- DSV41_SAM_COOLDOWN_STEPS=2     Steps to pause SAM after miss streak (default 2).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field

ENV_FLAG = "DSV41_SAM_DRAFT_EXT"
ENV_MAX_EXTRA = "DSV41_SAM_MAX_EXTRA"
ENV_MIN_MATCH = "DSV41_SAM_MIN_MATCH"
ENV_SPEC_FACTOR = "DSV41_SAM_SPEC_FACTOR"
ENV_PATTERN_WIN = "DSV41_SAM_PATTERN_WIN"
ENV_HYST_MISS = "DSV41_SAM_HYSTERESIS_MISS"
ENV_COOLDOWN = "DSV41_SAM_COOLDOWN_STEPS"

LOG_ENGAGED_SCHED = "dsv41: sam draft ext scheduler armed"
LOG_ENGAGED_WORKER = "dsv41: sam draft ext worker armed"
LOG_DISARMED = "dsv41: sam draft ext DISABLED ->"


@dataclass(frozen=True)
class SAMConfig:
    enabled: bool = False
    max_extra: int = 10
    min_match_len: int = 4
    spec_factor: float = 1.0
    pattern_window: int = 32
    hysteresis_miss: int = 3
    cooldown_steps: int = 2


def config_from_env(env=None) -> SAMConfig:
    env = os.environ if env is None else env
    on = (env.get(ENV_FLAG, "0") or "0").strip() == "1"
    max_extra = int((env.get(ENV_MAX_EXTRA, "10") or "10").strip())
    min_match = int((env.get(ENV_MIN_MATCH, "4") or "4").strip())
    spec_factor = float((env.get(ENV_SPEC_FACTOR, "1.0") or "1.0").strip())
    pattern_win = int((env.get(ENV_PATTERN_WIN, "32") or "32").strip())
    hyst_miss = int((env.get(ENV_HYST_MISS, "3") or "3").strip())
    cooldown = int((env.get(ENV_COOLDOWN, "2") or "2").strip())
    if max_extra < 0:
        raise ValueError(f"{ENV_MAX_EXTRA}={max_extra}: must be >= 0")
    if min_match < 1:
        raise ValueError(f"{ENV_MIN_MATCH}={min_match}: must be >= 1")
    if spec_factor <= 0.0:
        raise ValueError(f"{ENV_SPEC_FACTOR}={spec_factor}: must be > 0")
    if pattern_win < min_match:
        raise ValueError(f"{ENV_PATTERN_WIN}={pattern_win} < {ENV_MIN_MATCH}={min_match}")
    if hyst_miss < 1 or cooldown < 0:
        raise ValueError(f"bad hysteresis ({hyst_miss}, {cooldown})")
    if max_extra == 0:
        on = False
    return SAMConfig(
        enabled=on,
        max_extra=max_extra,
        min_match_len=min_match,
        spec_factor=spec_factor,
        pattern_window=pattern_win,
        hysteresis_miss=hyst_miss,
        cooldown_steps=cooldown,
    )


@dataclass
class _SAMNode:
    length: int = 0
    link: int = -1
    endpos: int = -1
    transitions: dict[int, int] = field(default_factory=dict)


class CausalSuffixAutomaton:
    """Online O(1)-amortized Suffix Automaton over integer token IDs.

    Strictly causal: only fed prompt tokens and verified committed outputs.
    Tracks the freshest `endpos` along suffix links so queries jump directly
    to the most recent occurrence in the request's token history.
    """

    def __init__(self) -> None:
        self.states: list[_SAMNode] = [_SAMNode(length=0, link=-1, endpos=-1)]
        self.last: int = 0
        self.tokens: list[int] = []

    def extend(self, tok: int) -> None:
        t = int(tok)
        pos = len(self.tokens)
        self.tokens.append(t)
        cur = len(self.states)
        self.states.append(_SAMNode(length=self.states[self.last].length + 1, link=0, endpos=pos))
        p = self.last
        while p != -1 and t not in self.states[p].transitions:
            self.states[p].transitions[t] = cur
            p = self.states[p].link
        if p != -1:
            q = self.states[p].transitions[t]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = len(self.states)
                self.states.append(
                    _SAMNode(
                        length=self.states[p].length + 1,
                        link=self.states[q].link,
                        endpos=self.states[q].endpos,
                        transitions=dict(self.states[q].transitions),
                    )
                )
                while p != -1 and self.states[p].transitions.get(t) == q:
                    self.states[p].transitions[t] = clone
                    p = self.states[p].link
                self.states[q].link = clone
                self.states[cur].link = clone
        u = self.states[cur].link
        while u > 0 and self.states[u].endpos < pos:
            self.states[u].endpos = pos
            u = self.states[u].link
        self.last = cur

    def extend_many(self, toks) -> None:
        for t in toks:
            self.extend(t)

    def query(
        self,
        pattern: list[int],
        min_match_len: int,
        max_tokens: int,
        skip_after_match: int = 0,
        spec_factor: float = 1.0,
    ) -> tuple[int, list[int]]:
        """Query longest causal suffix of `pattern` in history.

        `skip_after_match` skips `k_base` tokens when predicting asynchronously
        ahead of DSpark's own `k_base` slots. Caps output length to
        `min(max_tokens, int(spec_factor * match_len))` (Arctic-style adaptive cap).
        """
        n_toks = len(self.tokens)
        if not pattern or max_tokens <= 0 or n_toks < min_match_len + skip_after_match + 1:
            return 0, []

        st = 0
        cur_len = 0
        for tok in pattern:
            t = int(tok)
            while st != -1 and t not in self.states[st].transitions:
                st = self.states[st].link
                if st != -1:
                    cur_len = self.states[st].length
            if st == -1:
                st = 0
                cur_len = 0
            else:
                st = self.states[st].transitions[t]
                cur_len += 1

        while st > 0 and cur_len >= min_match_len:
            ep = self.states[st].endpos
            start = ep + 1 + skip_after_match
            if ep >= 0 and start < n_toks:
                cap = min(max_tokens, max(1, int(spec_factor * cur_len)))
                end = min(n_toks, start + cap)
                return cur_len, self.tokens[start:end]
            st = self.states[st].link
            if st > 0:
                cur_len = self.states[st].length
            else:
                break
        return 0, []


class RequestSAMTracker:
    """Per-request SAM + hysteresis controller managed by the scheduler."""

    def __init__(self, cfg: SAMConfig) -> None:
        self.cfg = cfg
        self._sams: dict[str, CausalSuffixAutomaton] = {}
        self._miss_streak: dict[str, int] = {}
        self._cooldown: dict[str, int] = {}
        self._last_proposed_extra: dict[str, int] = {}

    def on_add_request(self, req_id: str, prompt_token_ids) -> None:
        sam = CausalSuffixAutomaton()
        if prompt_token_ids:
            sam.extend_many(prompt_token_ids)
        self._sams[req_id] = sam
        self._miss_streak[req_id] = 0
        self._cooldown[req_id] = 0
        self._last_proposed_extra[req_id] = 0

    def on_remove_request(self, req_id: str) -> None:
        self._sams.pop(req_id, None)
        self._miss_streak.pop(req_id, None)
        self._cooldown.pop(req_id, None)
        self._last_proposed_extra.pop(req_id, None)

    def on_committed_tokens(self, req_id: str, new_token_ids: list[int], k_base: int) -> None:
        sam = self._sams.get(req_id)
        if sam is None or not new_token_ids:
            return
        sam.extend_many(new_token_ids)
        # Hysteresis feedback: if we proposed SAM tokens past k_base on the prior
        # step and target accepted <= k_base (zero SAM tokens accepted), increment
        # miss streak; any SAM hit resets streak to 0.
        last_ext = self._last_proposed_extra.get(req_id, 0)
        if last_ext > 0:
            if len(new_token_ids) > k_base + 1:
                self._miss_streak[req_id] = 0
            else:
                ms = self._miss_streak.get(req_id, 0) + 1
                self._miss_streak[req_id] = ms
                if ms >= self.cfg.hysteresis_miss:
                    self._cooldown[req_id] = self.cfg.cooldown_steps
                    self._miss_streak[req_id] = 0

    def propose_extension(
        self,
        req_id: str,
        k_base: int,
        dspark_drafts: list[int] | None = None,
        remaining_tokens_budget: int | None = None,
    ) -> list[int]:
        """Return 0..max_extra SAM continuation tokens past `k_base`.

        - Sync mode (`dspark_drafts` provided): queries `committed + dspark_drafts`
          and returns the immediate continuation past `dspark_drafts`.
        - Async mode (`dspark_drafts is None`): queries `committed` and returns the
          continuation at offset `k_base` (leaving slots `0..k_base-1` for DSpark).
        """
        sam = self._sams.get(req_id)
        if sam is None:
            return []
        cd = self._cooldown.get(req_id, 0)
        if cd > 0:
            self._cooldown[req_id] = cd - 1
            self._last_proposed_extra[req_id] = 0
            return []

        max_ext = self.cfg.max_extra
        if remaining_tokens_budget is not None:
            max_ext = min(max_ext, max(0, remaining_tokens_budget - k_base))
        if max_ext <= 0:
            self._last_proposed_extra[req_id] = 0
            return []

        if dspark_drafts:
            prefix_len = max(0, self.cfg.pattern_window - len(dspark_drafts))
            pat = sam.tokens[-prefix_len:] + list(dspark_drafts) if prefix_len > 0 else list(dspark_drafts)
            _, ext = sam.query(
                pat,
                min_match_len=self.cfg.min_match_len,
                max_tokens=max_ext,
                skip_after_match=0,
                spec_factor=self.cfg.spec_factor,
            )
        else:
            pat = sam.tokens[-self.cfg.pattern_window :]
            _, ext = sam.query(
                pat,
                min_match_len=self.cfg.min_match_len,
                max_tokens=max_ext,
                skip_after_match=k_base,
                spec_factor=self.cfg.spec_factor,
            )
        self._last_proposed_extra[req_id] = len(ext)
        return ext


def _patch_wide_spec_metrics() -> None:
    """Allow SpecDecodingStats and RequestSpecDecodeMetrics to record k > k_base safely."""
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


def _install_scheduler_hooks(cfg: SAMConfig) -> str:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    _patch_wide_spec_metrics()
    if getattr(Scheduler, "_dsv41_sam_installed", False):
        return "already installed"

    orig_init = Scheduler.__init__
    orig_add = Scheduler.add_request
    orig_finish = Scheduler.finish_requests
    orig_preempt = Scheduler._preempt_request
    orig_update_out = Scheduler._update_request_with_output
    orig_update_drafts = Scheduler.update_draft_token_ids
    orig_update_drafts_in_out = getattr(Scheduler, "update_draft_token_ids_in_output", None)
    orig_async_after = AsyncScheduler._update_after_schedule

    def sched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._dsv41_sam = RequestSAMTracker(cfg)
        print(
            f"dsv41: sam draft ext scheduler armed (max_extra={cfg.max_extra}, min_match={cfg.min_match_len}, "
            f"factor={cfg.spec_factor})",
            flush=True,
        )

    def sched_add(self, request, *args, **kwargs):
        out = orig_add(self, request, *args, **kwargs)
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is not None:
            tracker.on_add_request(request.request_id, getattr(request, "prompt_token_ids", None))
        return out

    def sched_finish(self, request_ids, *args, **kwargs):
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is not None:
            ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            for rid in ids:
                tracker.on_remove_request(rid)
        return orig_finish(self, request_ids, *args, **kwargs)

    def sched_preempt(self, request, *args, **kwargs):
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is not None:
            tracker.on_remove_request(request.request_id)
        return orig_preempt(self, request, *args, **kwargs)

    def sched_update_out(self, request, new_token_ids, *args, **kwargs):
        new_toks, stopped = orig_update_out(self, request, new_token_ids, *args, **kwargs)
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is not None:
            if stopped:
                tracker.on_remove_request(request.request_id)
            else:
                tracker.on_committed_tokens(request.request_id, new_toks, int(self.num_spec_tokens))
        return new_toks, stopped

    def sched_update_drafts(self, draft_token_ids, *args, **kwargs):
        k_base = int(self.num_spec_tokens)
        # Strip trailing -1 padding beyond k_base before stock grammar validation.
        raw_lists = getattr(draft_token_ids, "draft_token_ids", None)
        if raw_lists is not None and k_base > 0:
            for i, toks in enumerate(raw_lists):
                if len(toks) > k_base and all(t < 0 for t in toks[k_base:]):
                    raw_lists[i] = toks[:k_base]
        orig_update_drafts(self, draft_token_ids, *args, **kwargs)
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is None:
            return
        for req_id in draft_token_ids.req_ids:
            req = self.requests.get(req_id)
            if req is None or req.is_finished() or req.is_prefill_chunk:
                continue
            if getattr(req, "use_structured_output", False):
                continue  # keep grammar-validated drafts untouched
            cur = list(req.spec_token_ids)
            if len(cur) > k_base and all(t < 0 for t in cur[k_base:]):
                cur = cur[:k_base]
            if len(cur) < k_base or any(t < 0 for t in cur[:k_base]):
                continue
            rem = max(0, int(req.max_tokens) - len(req.output_token_ids) - 1)
            # SAM takes priority at 0 ms GPU cost; if no SAM match, preserve any Block-2 tail.
            ext = tracker.propose_extension(req_id, k_base, dspark_drafts=cur[:k_base], remaining_tokens_budget=rem)
            if ext:
                req.spec_token_ids = cur[:k_base] + ext
            else:
                req.spec_token_ids = cur

    def sched_update_drafts_in_out(self, draft_token_ids, scheduler_output, *args, **kwargs):
        k_base = int(self.num_spec_tokens)
        sched_spec = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
        saved_tails: dict[str, list[int]] = {}
        if sched_spec and k_base > 0:
            for req_id, ph in sched_spec.items():
                if len(ph) > k_base and any(t >= 0 for t in ph[k_base:]):
                    saved_tails[req_id] = list(ph[k_base:])
        orig_update_drafts_in_out(self, draft_token_ids, scheduler_output, *args, **kwargs)
        if saved_tails and sched_spec:
            for req_id, tail in saved_tails.items():
                cur = sched_spec.get(req_id)
                if cur is not None and len(cur) == k_base + len(tail):
                    cur[k_base:] = tail

    def async_after_schedule(self, scheduler_output, *args, **kwargs):
        orig_async_after(self, scheduler_output, *args, **kwargs)
        tracker = getattr(self, "_dsv41_sam", None)
        if tracker is None:
            return
        k_base = int(getattr(self, "num_spec_tokens", 0) or 0)
        if k_base <= 0:
            return
        any_b2_left = False
        for req_id in scheduler_output.num_scheduled_tokens:
            req = self.requests.get(req_id)
            if req is None or req.is_prefill_chunk or getattr(req, "use_structured_output", False):
                continue
            if len(req.spec_token_ids) < k_base:
                continue
            # Allow SAM to take priority over Block-2 (-1) placeholders at 0 ms GPU cost.
            if len(req.spec_token_ids) > k_base and any(t >= 0 for t in req.spec_token_ids[k_base:]):
                continue
            rem = max(0, int(req.max_tokens) - len(req.output_token_ids) - int(req.num_output_placeholders) - 1)
            ext = tracker.propose_extension(req_id, k_base, dspark_drafts=None, remaining_tokens_budget=rem)
            if ext:
                # Slots 0..k_base-1 remain -1 (filled by GPU DSpark); slots k_base.. carry SAM tokens.
                req.spec_token_ids = list(req.spec_token_ids[:k_base]) + ext
            elif len(req.spec_token_ids) > k_base:
                any_b2_left = True
        if not any_b2_left and int(getattr(scheduler_output, "num_spec_tokens_to_schedule", k_base)) > k_base:
            scheduler_output.num_spec_tokens_to_schedule = k_base

    Scheduler.__init__ = sched_init
    Scheduler.add_request = sched_add
    Scheduler.finish_requests = sched_finish
    Scheduler._preempt_request = sched_preempt
    Scheduler._update_request_with_output = sched_update_out
    Scheduler.update_draft_token_ids = sched_update_drafts
    if orig_update_drafts_in_out is not None:
        Scheduler.update_draft_token_ids_in_output = sched_update_drafts_in_out
    AsyncScheduler._update_after_schedule = async_after_schedule
    Scheduler._dsv41_sam_installed = True
    return "scheduler hooks installed"


def _wrap_speculator_propose(speculator, max_extra: int, base_cls=None) -> bool:
    """Wrap propose on the class that currently owns it so hooks compose cleanly.

    Never shadows a base-class wrap (e.g. prefill_dspark_slice on DFlashSpeculator.propose)
    and uses functools.wraps so inspect.signature remains verbatim for downstream hooks.
    """
    spec_cls = type(speculator)
    if base_cls is None:
        base_cls = next((c for c in spec_cls.__mro__ if "propose" in c.__dict__), spec_cls)
    target_cls = spec_cls if "propose" in spec_cls.__dict__ else base_cls
    if getattr(target_cls.propose, "_dsv41_sam_wide", False):
        return False

    orig_propose = target_cls.propose

    @functools.wraps(orig_propose)
    def propose_wide(spec_self, *args, **kwargs):
        out = orig_propose(spec_self, *args, **kwargs)
        k_base = int(spec_self.num_speculative_steps)
        k_wide = max(int(getattr(spec_self, "_dsv41_wide_k", 0) or 0), k_base + max_extra)
        if out.dim() == 2 and out.shape[1] < k_wide and max_extra > 0:
            import torch

            buf = getattr(spec_self, "_dsv41_sam_wide_buf", None)
            if buf is None or buf.shape[0] < out.shape[0] or buf.shape[1] != k_wide:
                buf = torch.zeros(
                    (max(spec_self.max_num_reqs, out.shape[0]), k_wide),
                    dtype=out.dtype,
                    device=out.device,
                )
                spec_self._dsv41_sam_wide_buf = buf
            r = out.shape[0]
            cols = int(out.shape[1])
            buf[:r, :cols].copy_(out)
            if cols < k_wide:
                buf[:r, cols:k_wide].zero_()
            return buf[:r]
        return out

    propose_wide._dsv41_sam_wide = True
    target_cls.propose = propose_wide
    return True


def _apply_sam_tails(runner, scheduler_output) -> None:
    """Copy SAM tail tokens [k_base:] into req_states.draft_tokens and pad unused tail with -1."""
    k_base = getattr(runner, "_dsv41_sam_k_base", 0)
    k_wide = getattr(runner, "_dsv41_sam_k_wide", 0)
    sched_drafts = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) if scheduler_output is not None else None
    if k_base <= 0 or k_wide <= k_base or not sched_drafts:
        return
    import torch

    req_id_to_index = runner.req_states.req_id_to_index
    dirty = getattr(runner, "_dsv41_sam_dirty_rows", None)
    if dirty is None:
        dirty = set()
        runner._dsv41_sam_dirty_rows = dirty
    dt = runner.req_states.draft_tokens
    for req_id, toks in sched_drafts.items():
        req_idx = req_id_to_index.get(req_id)
        if req_idx is None:
            continue
        n_tok = len(toks)
        n_copy = max(0, min(n_tok, k_wide) - k_base)
        if n_copy > 0:
            tail_vals = toks[k_base : k_base + n_copy]
            # Only copy real SAM tokens (non-negative); leave all-(-1) Block-2 placeholders
            # untouched so GPU-computed Block-2 drafts in req_states.draft_tokens survive!
            if any(t >= 0 for t in tail_vals):
                tail = torch.tensor(tail_vals, dtype=dt.dtype, device=dt.device)
                dt[req_idx, k_base : k_base + n_copy].copy_(tail, non_blocking=True)
                if k_base + n_copy < k_wide:
                    dt[req_idx, k_base + n_copy : k_wide].zero_()
                dirty.add(req_idx)
            else:
                dirty.discard(req_idx)
        elif req_idx in dirty:
            dt[req_idx, k_base:k_wide].zero_()
            dirty.discard(req_idx)


def _widen_samplers_for_sam(runner) -> None:
    """Widen RejectionSampler and Sampler capacities created during load_model()."""
    k_base = int(getattr(runner, "_dsv41_sam_k_base", 0) or 0)
    k_wide = int(getattr(runner, "_dsv41_sam_k_wide", 0) or 0)
    if k_base <= 0 or k_wide <= k_base:
        return
    rs = getattr(runner, "rejection_sampler", None)
    if rs is not None and hasattr(rs, "num_speculative_steps"):
        rs.num_speculative_steps = max(int(rs.num_speculative_steps), k_wide)
    smp = getattr(runner, "sampler", None)
    if smp is not None and hasattr(smp, "num_speculative_tokens"):
        smp.num_speculative_tokens = max(int(smp.num_speculative_tokens), 1 + k_wide)


def _prepare_with_sam(runner, orig_prepare, *args, **kwargs):
    """Copy SAM tails and temporarily widen decode_query_len for expand_idx_mapping."""
    scheduler_output = args[0] if args else kwargs.get("scheduler_output")
    _apply_sam_tails(runner, scheduler_output)
    k_base = int(getattr(runner, "_dsv41_sam_k_base", 0) or 0)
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
            return orig_prepare(runner, *args, **kwargs)
        finally:
            runner.decode_query_len = orig_dql
    return orig_prepare(runner, *args, **kwargs)


def _install_worker_hooks(cfg: SAMConfig) -> str:
    from vllm.v1.worker.gpu import model_runner as mr

    runner_cls = mr.GPUModelRunner
    if getattr(runner_cls, "_dsv41_sam_installed", False):
        return "already installed"

    orig_init = runner_cls.__init__
    orig_load_model = runner_cls.load_model
    orig_prepare = runner_cls.prepare_inputs

    def worker_init(self, *args, **kwargs):
        import torch

        orig_init(self, *args, **kwargs)
        k_base = int(self.num_speculative_steps)
        if k_base > 0 and self.speculator is not None:
            cur_dt = self.req_states.draft_tokens
            cur_w = int(cur_dt.shape[1])
            k_wide = max(cur_w, k_base + cfg.max_extra)
            self._dsv41_sam_k_base = k_base
            self._dsv41_sam_k_wide = k_wide
            self._dsv41_sam_dirty_rows = set()
            self.speculator._dsv41_wide_k = k_wide
            if cur_w < k_wide:
                dt = torch.zeros(self.max_num_reqs, k_wide, dtype=cur_dt.dtype, device=self.device)
                dt[:, :cur_w].copy_(cur_dt)
                self.req_states.draft_tokens = dt
            # Wrap propose AFTER orig_init so import-time DFlashSpeculator.propose hooks
            # (e.g. prefill_dspark_slice) and DSparkSpeculator.__init__ hooks compose cleanly.
            try:
                from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

                base_cls = DFlashSpeculator if isinstance(self.speculator, DFlashSpeculator) else None
            except Exception:  # noqa: BLE001
                base_cls = None
            _wrap_speculator_propose(self.speculator, cfg.max_extra, base_cls=base_cls)
            print(
                f"dsv41: sam draft ext worker armed (k_base={k_base}, k_wide={k_wide})",
                flush=True,
            )

    def worker_load_model(self, *args, **kwargs):
        out = orig_load_model(self, *args, **kwargs)
        _widen_samplers_for_sam(self)
        return out

    def worker_prepare(self, *args, **kwargs):
        return _prepare_with_sam(self, orig_prepare, *args, **kwargs)

    runner_cls.__init__ = worker_init
    runner_cls.load_model = worker_load_model
    runner_cls.prepare_inputs = worker_prepare
    runner_cls._dsv41_sam_installed = True
    return "worker hooks installed (speculator propose chains at worker_init; samplers widen at load_model)"


def install_scheduler(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: sam draft ext DISABLED -> {exc}", flush=True)
        return "disarmed"
    if not cfg.enabled:
        return "off"
    return _install_scheduler_hooks(cfg)


def install_worker(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: sam draft ext DISABLED -> {exc}", flush=True)
        return "disarmed"
    if not cfg.enabled:
        return "off"
    return _install_worker_hooks(cfg)


def install(env=None) -> str:
    try:
        cfg = config_from_env(env)
    except ValueError as exc:
        print(f"dsv41: sam draft ext DISABLED -> {exc}", flush=True)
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
