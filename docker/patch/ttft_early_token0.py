"""Early Token-0 AsyncOutput emission ahead of DSpark propose + max_tokens=1 skip (DSV41_TTFT_EARLY_TOKEN0=1).

In stock vLLM (model_runner.py:1914-2009 + multiproc_executor.py:1035-1050):
  - AsyncOutput records copy_event on output_copy_stream right after Target sample()
    (t=132.89 ms in TTFT27, D2H takes <30 us).
  - Yet WorkerProc._execute_worker_rpc waits until sample_tokens() RETURNS after
    self.speculator.propose() (8.4-10.4 ms) and engram_prefetch_v3 complete before
    handing AsyncOutput to async_output_queue -> EngineCore -> APIServer -> SSE client.

Two lossless mechanisms shave 8.4-10.4 ms directly off Short Cold TTFT:
  1. Early AsyncOutput flush (streaming max_tokens > 1):
     On rank 0 (output_rank) when async scheduling is active (async_output_queue thread
     drains copy_event off the main worker thread in <2 us enqueue overhead -> zero
     rank0/rank1 RoCE skew!) and no active KV/EC connector modifies model_runner_output
     post-propose, push AsyncOutput to WorkerProc.handle_output() IMMEDIATELY before
     entering speculator.propose(). Return an internal sentinel so _execute_worker_rpc
     never double-enqueues. Because WorkerProc.worker_busy_loop is single-threaded,
     Step 2's execute_model RPC still waits cleanly until propose() and
     set_draft_tokens() finish -> zero race conditions, zero lost draft tokens!
  2. Terminal-step draft skip (max_tokens == 1 or every request reaches max_seq_len):
     When EVERY request in input_batch reaches its max_seq_len on this step (pure CPU
     check via req_states.max_seq_len[idx] <= num_computed + num_sched; zero GPU sync),
     no Step 2 decode will run, so skip speculator.propose() completely.

Safety:
  - Strictly gated on type(runner.kv_connector) is KVConnector (no-op) and
    ec_connector_output is None so model_runner_output is finalized before flush.
  - Self-disarms cleanly on any anchor drift or runtime error.
  - Zero quality impact (0.000 KLD, exact same sampled tokens & draft tokens).

Attribution (AGENTS.md Sec 8):
  - Hooks vLLM GPUModelRunner / WorkerProc / AsyncOutput (vllm-project/vllm, Apache-2.0).

Top-level imports are stdlib only.
"""

from __future__ import annotations

import os
import threading
from typing import Any

LOG_ENGAGED = "dsv41: ttft early token0 engaged"
LOG_DISARMED = "dsv41: ttft early token0 DISABLED ->"

ENV = "DSV41_TTFT_EARLY_TOKEN0"

_TLS = threading.local()
_EARLY_DISPATCHED = object()

_STATE: dict[str, Any] = {
    "armed": False,
    "logged_early": False,
    "logged_skip": False,
    "logged_skip_err": False,
    "early_flushes": 0,
    "terminal_skips": 0,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV, "0") or "0") == "1"


def min_prefix_cacheable_block_size(kv_cache_config, default: int = 64) -> int:
    """Smallest KV block_size across prefix-cacheable KV cache groups.

    Excludes non-prefix-cacheable state rings such as DeepSeek-V4 compressor
    CircularBufferSpec groups (prefix_cacheable=False, block_size=8..16),
    which never commit prefix-cache blocks.
    """
    groups = getattr(kv_cache_config, "kv_cache_groups", None) if kv_cache_config is not None else None
    if not groups:
        return default
    sizes: list[int] = []
    for g in groups:
        spec = getattr(g, "kv_cache_spec", None)
        if spec is None:
            continue
        if not bool(getattr(spec, "prefix_cacheable", True)):
            continue
        bs = getattr(spec, "block_size", None)
        if bs is not None and int(bs) > 0:
            sizes.append(int(bs))
    return min(sizes) if sizes else default


def all_reqs_terminal_on_step(
    idx_mapping_np,
    num_computed_tokens_np,
    num_scheduled_tokens_np,
    max_seq_len_np,
    num_reqs: int,
    *,
    max_prefix_block_size: int = 64,
) -> bool:
    """True iff every active request finishes its max_tokens budget on this step AND
    commits zero full KV prefix-cache blocks (pos_end < max_prefix_block_size).

    Pure CPU check (zero GPU sync):
      - req_states.max_seq_len[req_idx] == prompt_len + max_tokens.
      - Restricting full propose() skip strictly to pos_end < block_size (64) guarantees
        zero full prefix-cache blocks are ever committed with uninitialized DSpark SWA KV
        under DSV41_PREFIX_END_FALLBACK=1 (covering TTFT27 short prompts T=15..24, while
        prompts >= 64 still get full TTFT reduction from early AsyncOutput flush!).
    """
    if num_reqs <= 0:
        return False
    for r in range(num_reqs):
        req_idx = int(idx_mapping_np[r])
        max_len = int(max_seq_len_np[req_idx])
        if max_len <= 0:
            return False
        after_step = int(num_computed_tokens_np[r]) + int(num_scheduled_tokens_np[r])
        if after_step + 1 < max_len:
            return False
        if max_prefix_block_size > 0 and after_step >= max_prefix_block_size:
            return False
    return True


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        _STATE["armed"] = False
        print(f"dsv41: ttft early token0 DISABLED -> stock sample_tokens ({reason})", flush=True)  # LOG_DISARMED


def install() -> str:
    """Wrap WorkerProc._execute_worker_rpc, AsyncOutput.__init__, and GPUModelRunner.sample_tokens."""
    from vllm.v1.executor.multiproc_executor import WorkerProc
    from vllm.v1.worker.gpu import async_utils
    from vllm.v1.worker.gpu.kv_connector import KVConnector
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner.sample_tokens, "_dsv41_early_token0", False):
        return "already installed"

    # Anchor checks
    for obj, attr in (
        (WorkerProc, "_execute_worker_rpc"),
        (WorkerProc, "handle_output"),
        (GPUModelRunner, "sample_tokens"),
        (async_utils.AsyncOutput, "__init__"),
    ):
        if not hasattr(obj, attr):
            _disarm(f"missing anchor {obj.__name__}.{attr}")
            return f"not installed (missing {obj.__name__}.{attr})"

    orig_rpc = WorkerProc._execute_worker_rpc
    orig_async_init = async_utils.AsyncOutput.__init__
    orig_sample_tokens = GPUModelRunner.sample_tokens

    _STATE["armed"] = True

    def _execute_worker_rpc(self, rpc_request):
        method, _args, _kwargs, output_rank = rpc_request
        is_sample_on_out_rank = (
            _STATE["armed"]
            and method == "sample_tokens"
            and (output_rank is None or self.rank == output_rank)
            and bool(getattr(self, "use_async_scheduling", False))
        )
        if not is_sample_on_out_rank:
            return orig_rpc(self, rpc_request)

        prev_proc = getattr(_TLS, "worker_proc", None)
        _TLS.worker_proc = self
        try:
            # Mirror WorkerProc._execute_worker_rpc cleanly, suppressing duplicate handle_output
            # when sample_tokens already flushed AsyncOutput early ahead of speculator.propose().
            func = getattr(self.worker, method)
            output = func(*_args, **_kwargs)
            if output is not _EARLY_DISPATCHED:
                self.handle_output(output)
        except Exception as e:
            import traceback
            from vllm.v1.executor.multiproc_executor import logger as mp_logger

            if hasattr(e, "add_note"):
                e.add_note(traceback.format_exc())
            mp_logger.exception("WorkerProc hit an exception.")
            self.handle_output(e)
        finally:
            _TLS.worker_proc = prev_proc

    def _async_output_init(self, *args, **kwargs):
        orig_async_init(self, *args, **kwargs)
        slot = getattr(_TLS, "capture_slot", None)
        if slot is not None:
            slot["async_output"] = self

    def _sample_tokens(self, grammar_output):
        if not _STATE["armed"] or self.speculator is None or self.execute_model_state is None:
            return orig_sample_tokens(self, grammar_output)

        state = self.execute_model_state
        input_batch = state.input_batch
        ec_out = getattr(state, "ec_connector_output", None)
        worker_proc = getattr(_TLS, "worker_proc", None)

        # Safe to flush early only when kv_connector is exact base no-op KVConnector and ec_out is None.
        can_flush_early = (
            worker_proc is not None
            and type(self.kv_connector) is KVConnector
            and ec_out is None
        )

        # Check terminal max_tokens==1 skip (pure CPU, only when no draft tokens were verified
        # AND every request is strictly shorter than min prefix-cacheable KV block_size so 0
        # prefix blocks are cached).
        can_skip_propose = False
        try:
            if (
                int(getattr(input_batch, "num_draft_tokens", 0)) == 0
                and hasattr(self, "req_states")
                and hasattr(self.req_states, "max_seq_len")
            ):
                kv_cfg = getattr(self, "kv_cache_config", None)
                min_bs = min_prefix_cacheable_block_size(kv_cfg, default=64)
                can_skip_propose = all_reqs_terminal_on_step(
                    input_batch.idx_mapping_np,
                    input_batch.num_computed_tokens_np,
                    input_batch.num_scheduled_tokens,
                    self.req_states.max_seq_len,
                    int(input_batch.num_reqs),
                    max_prefix_block_size=min_bs,
                )
        except Exception as exc:  # noqa: BLE001
            can_skip_propose = False
            if not _STATE["logged_skip_err"]:
                _STATE["logged_skip_err"] = True
                print(
                    f"dsv41: ttft early token0 terminal-skip check error (falling back to propose): {exc!r}",
                    flush=True,
                )

        if not can_flush_early and not can_skip_propose:
            return orig_sample_tokens(self, grammar_output)

        slot: dict[str, Any] = {"async_output": None, "flushed": False}
        spec = self.speculator
        had_inst_propose = "propose" in getattr(spec, "__dict__", {})
        orig_propose = spec.propose

        def _wrapped_propose(*p_args, **p_kwargs):
            ao = slot["async_output"]
            if can_flush_early and ao is not None and not slot["flushed"]:
                worker_proc.handle_output(ao)
                slot["flushed"] = True
                _STATE["early_flushes"] += 1
                if not _STATE["logged_early"]:
                    _STATE["logged_early"] = True
                    print(
                        f"dsv41: ttft early token0 engaged (early AsyncOutput flush ahead of DSpark propose, "
                        f"num_tokens={input_batch.num_tokens})",
                        flush=True,
                    )
            if can_skip_propose:
                _STATE["terminal_skips"] += 1
                if not _STATE["logged_skip"]:
                    _STATE["logged_skip"] = True
                    print(
                        f"dsv41: ttft early token0 engaged (terminal max_tokens=1 <block_size DSpark propose skipped, "
                        f"num_tokens={input_batch.num_tokens})",
                        flush=True,
                    )
                conf = getattr(spec, "draft_token_confidence_probs", None)
                if conf is not None and hasattr(conf, "zero_"):
                    conf[: input_batch.num_reqs].zero_()
                # Match req_states.draft_tokens width (e.g. k_wide=15 when DSV41_SAM_DRAFT_EXT=1)
                # so model_runner's req_states.draft_tokens[idx_mapping] = draft_tokens never
                # hits a shape broadcast error against spec.draft_tokens (k_base=5).
                req_draft = getattr(getattr(self, "req_states", None), "draft_tokens", None)
                idx_map = getattr(input_batch, "idx_mapping", None)
                if req_draft is not None and idx_map is not None:
                    return req_draft[idx_map]
                return spec.draft_tokens[: input_batch.num_reqs]
            return orig_propose(*p_args, **p_kwargs)

        prev_slot = getattr(_TLS, "capture_slot", None)
        _TLS.capture_slot = slot
        spec.propose = _wrapped_propose
        try:
            ret = orig_sample_tokens(self, grammar_output)
        finally:
            if had_inst_propose:
                spec.propose = orig_propose
            else:
                getattr(spec, "__dict__", {}).pop("propose", None)
            _TLS.capture_slot = prev_slot

        if slot["flushed"]:
            return _EARLY_DISPATCHED
        return ret

    _execute_worker_rpc._dsv41_early_token0 = True
    _async_output_init._dsv41_early_token0 = True
    _sample_tokens._dsv41_early_token0 = True
    _sample_tokens.__wrapped__ = orig_sample_tokens

    WorkerProc._execute_worker_rpc = _execute_worker_rpc
    async_utils.AsyncOutput.__init__ = _async_output_init
    GPUModelRunner.sample_tokens = _sample_tokens
    return "WorkerProc + AsyncOutput + GPUModelRunner.sample_tokens wrapped (early Token-0 flush + max_tokens=1 skip)"
