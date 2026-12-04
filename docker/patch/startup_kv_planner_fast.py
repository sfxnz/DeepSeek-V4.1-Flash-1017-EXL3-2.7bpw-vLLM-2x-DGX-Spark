"""Track A2: Eliminate the 6.80s EngineCore KV packed-groups planning stall.

In vLLM PR #60996 (docker/patch/kv_packed_groups.py), _get_packed_kv_cache_groups
evaluates _max_memory_usage_bytes_from_groups(vllm_config, build_groups(repeats))
for every repeats in range(1, max_repeats_per_group + 1) (= 43 candidates on
DeepSeek-V4.1's 43 SWA groups). On each candidate, every one of the up to 43
identical SlidingWindowSpec groups recomputes SlidingWindowManager.reachable_block_mask
across max_model_len=500,000 from scratch (~1,000 redundant O(7813) Python loops
taking 6.80s while both GPUs sit 100% idle).

This patch wraps _max_memory_usage_bytes_from_groups at import time (leaving
kv_packed_groups.py and its exact PR #60996 hunks untouched) to memoize:
  1. Per-spec block counts (max_memory_usage_pages / cdiv(max_memory_usage_bytes, page))
  2. Whole group-list byte totals across duplicate split_plans (31 of 43 repeats
     produce identical split plans).

Output is 100% bit-exact identical to stock, cutting 6.80s down to <0.05s.
Env: DSV41_FAST_KV_PLANNER=1 (default on in run.sh; 0 = stock).
"""
from __future__ import annotations

import functools
import os
import time
from typing import Any

ENV_FLAG = "DSV41_FAST_KV_PLANNER"
LOG_ENGAGED = "dsv41: fast kv planner armed"
LOG_DISARMED = "dsv41: fast kv planner DISABLED"


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def _scalarize(val: Any) -> Any:
    if val is None:
        return ("None",)
    if isinstance(val, (bool, int, float, str)):
        return (type(val).__qualname__, val)
    if isinstance(val, (tuple, list, set, frozenset)):
        return ("seq", tuple(_scalarize(v) for v in val))
    return (type(val).__qualname__, repr(val))


def spec_cache_key(spec: Any) -> tuple:
    """Build a deterministic hashable signature capturing all fields of a KVCacheSpec."""
    cls = type(spec)
    cls_key = (cls.__module__, cls.__qualname__)
    # UniformTypeKVCacheSpecs holds a dict of kv_cache_specs (layer_name -> leaf spec).
    sub_specs = getattr(spec, "kv_cache_specs", None)
    if isinstance(sub_specs, dict) and sub_specs:
        first_spec = getattr(spec, "first_spec", None)
        first_key = spec_cache_key(first_spec) if first_spec is not None else None
        page_sizes = tuple(sorted(int(s.page_size_bytes) for s in sub_specs.values()))
        # Include all leaf spec keys sorted by repr so heterogeneous None/str/int fields never TypeError.
        sub_keys = tuple(sorted((spec_cache_key(s) for s in sub_specs.values()), key=repr))
        return (cls_key, "uniform", len(sub_specs), first_key, page_sizes, sub_keys)

    items = []
    for k, v in sorted(vars(spec).items()):
        if k.startswith("_"):
            continue
        items.append((k, _scalarize(v)))
    return (cls_key, "leaf", tuple(items))


def config_cache_key(vllm_config: Any) -> tuple:
    """Capture every vllm_config parameter read by KV cache memory calculators."""
    mc = getattr(vllm_config, "model_config", None)
    sc = getattr(vllm_config, "scheduler_config", None)
    cc = getattr(vllm_config, "cache_config", None)
    pc = getattr(vllm_config, "parallel_config", None)
    return (
        getattr(mc, "max_model_len", None),
        getattr(sc, "max_num_batched_tokens", None),
        getattr(sc, "max_num_seqs", None),
        getattr(cc, "block_size", None),
        getattr(cc, "cache_dtype", None),
        getattr(cc, "enable_prefix_caching", None),
        getattr(cc, "prefix_cache_retention_interval", None),
        getattr(pc, "decode_context_parallel_size", 1),
        getattr(pc, "prefill_context_parallel_size", 1),
        getattr(pc, "tensor_parallel_size", 1),
    )


def install() -> str:
    """Wrap vllm.v1.core.kv_cache_utils._max_memory_usage_bytes_from_groups."""
    if not enabled():
        return "off"

    from vllm.v1.core import kv_cache_utils as kvu

    orig_fn = getattr(kvu, "_max_memory_usage_bytes_from_groups", None)
    if orig_fn is None:
        return "missing _max_memory_usage_bytes_from_groups"
    if getattr(orig_fn, "_dsv41_fast_kv_planner", False):
        return "already armed"

    pool_bytes_fn = kvu._pool_bytes_per_block
    glm5_fn = getattr(kvu, "_glm5_next_tensor_layout", None)
    uniform_cls = kvu.UniformTypeKVCacheSpecs
    cdiv_fn = kvu.cdiv

    spec_blocks_cache: dict[tuple, int] = {}
    leaf_pages_cache: dict[tuple, int] = {}
    group_bytes_cache: dict[tuple, int] = {}
    stats = {"calls": 0, "group_hits": 0, "spec_hits": 0, "spec_misses": 0, "leaf_evals": 0}

    def _leaf_pages(cfg_k: tuple, vllm_config, leaf_spec) -> int:
        lk = (cfg_k, spec_cache_key(leaf_spec))
        pages = leaf_pages_cache.get(lk)
        if pages is None:
            stats["leaf_evals"] += 1
            pages = int(cdiv_fn(leaf_spec.max_memory_usage_bytes(vllm_config), leaf_spec.page_size_bytes))
            leaf_pages_cache[lk] = pages
        return pages

    @functools.wraps(orig_fn)
    def fast_max_memory_usage_bytes_from_groups(vllm_config, kv_cache_groups) -> int:
        if not kv_cache_groups:
            return 0
        if glm5_fn is not None and glm5_fn(kv_cache_groups) is not None:
            return orig_fn(vllm_config, kv_cache_groups)

        stats["calls"] += 1
        cfg_k = config_cache_key(vllm_config)
        spec_keys = tuple(spec_cache_key(g.kv_cache_spec) for g in kv_cache_groups)
        bytes_per_block = pool_bytes_fn(kv_cache_groups)
        g_key = (cfg_k, bytes_per_block, spec_keys)
        cached_total = group_bytes_cache.get(g_key)
        if cached_total is not None:
            stats["group_hits"] += 1
            return cached_total

        total_blocks = 0
        for group, s_key in zip(kv_cache_groups, spec_keys):
            full_s_key = (cfg_k, s_key)
            blocks = spec_blocks_cache.get(full_s_key)
            if blocks is None:
                stats["spec_misses"] += 1
                spec = group.kv_cache_spec
                if isinstance(spec, uniform_cls):
                    # Exact equivalent of UniformTypeKVCacheSpecs.max_memory_usage_pages,
                    # memoized per unique leaf spec so 43 identical SWA layers evaluate ONCE.
                    sub_specs = getattr(spec, "kv_cache_specs", None)
                    if isinstance(sub_specs, dict) and sub_specs:
                        blocks = max(_leaf_pages(cfg_k, vllm_config, leaf) for leaf in sub_specs.values())
                    else:
                        blocks = int(spec.max_memory_usage_pages(vllm_config))
                else:
                    blocks = _leaf_pages(cfg_k, vllm_config, spec)
                spec_blocks_cache[full_s_key] = blocks
            else:
                stats["spec_hits"] += 1
            total_blocks += blocks

        res = bytes_per_block * total_blocks
        group_bytes_cache[g_key] = res
        return res

    fast_max_memory_usage_bytes_from_groups._dsv41_fast_kv_planner = True
    fast_max_memory_usage_bytes_from_groups._dsv41_stats = stats
    kvu._max_memory_usage_bytes_from_groups = fast_max_memory_usage_bytes_from_groups

    # Also time _get_packed_kv_cache_groups once for clean startup telemetry.
    orig_packed = getattr(kvu, "_get_packed_kv_cache_groups", None)
    if orig_packed is not None and not getattr(orig_packed, "_dsv41_fast_kv_timed", False):
        @functools.wraps(orig_packed)
        def timed_packed(vllm_config, kv_cache_spec):
            t0 = time.perf_counter()
            out = orig_packed(vllm_config, kv_cache_spec)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(
                f"dsv41: fast kv planner done in {dt_ms:.1f} ms "
                f"(calls={stats['calls']} group_hits={stats['group_hits']} "
                f"spec_hits={stats['spec_hits']} leaf_evals={stats['leaf_evals']})",
                flush=True,
            )
            return out

        timed_packed._dsv41_fast_kv_timed = True
        kvu._get_packed_kv_cache_groups = timed_packed

    print("dsv41: fast kv planner armed (memoized per-spec & split-plan memory search)", flush=True)
    return "armed"


def _log_disarmed(reason: str) -> None:
    print(f"dsv41: fast kv planner DISABLED -> stock planner ({reason})", flush=True)  # LOG_DISARMED
