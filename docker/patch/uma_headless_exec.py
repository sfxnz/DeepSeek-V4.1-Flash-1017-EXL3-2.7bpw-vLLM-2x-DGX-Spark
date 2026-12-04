"""Track A3(a): Direct in-process headless worker + post-capture UMA memory trim.

Eliminates two major UMA wastes on bottleneck spark2 (and trims spark1):
  1. Direct in-process headless worker (DSV41_HEADLESS_INPROC=1):
     When vLLM runs with --headless on a follower node with local_world_size == 1
     (spark2 in 2x DGX Spark TP=2), stock vLLM spawns a second full Python interpreter
     (Worker_TP1) and leaves pid=1 sleeping forever in start_worker_monitor(inline=True)
     holding 1,109 MiB PSS (1,319 MiB RSS) + an 11.8 MiB resource_tracker subprocess,
     plus ~5-6s of redundant cold Python/Torch/vLLM import.
     This patch intercepts MultiprocExecutor._init_executor / start_worker_monitor
     (AFTER serve.py logs "Launching vLLM ... headless multiproc executor" so
     run.sh WORKER_LAUNCH_MARK is preserved 100%) and runs WorkerProc.worker_main
     directly in pid=1!
  2. Post-capture UMA trim (DSV41_POST_CAPTURE_TRIM=1):
     Right after Worker.compile_or_warm_up_model finishes CUDA graph capture, purges
     any lazily materialized _LazyExl3Inners caches and runs gc.collect() +
     malloc_trim(0) to return glibc heap arenas to unified memory.

Envs: DSV41_HEADLESS_INPROC=1, DSV41_POST_CAPTURE_TRIM=1 (both default on in run.sh).
"""
from __future__ import annotations

import ctypes
import functools
import gc
import os
import threading
from typing import Any

ENV_INPROC = "DSV41_HEADLESS_INPROC"
ENV_TRIM = "DSV41_POST_CAPTURE_TRIM"
LOG_ENGAGED = "dsv41: headless in-process worker"
LOG_DISARMED = "dsv41: headless in-process worker DISABLED"


def inproc_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_INPROC, "0") or "0") == "1"


def trim_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_TRIM, "0") or "0") == "1"


class _NullReadyWriter:
    """Drop-in ready_pipe sink for in-process headless WorkerProc.worker_main."""

    def __init__(self) -> None:
        self.messages: list[Any] = []
        self.closed = False

    def send(self, msg: Any) -> None:
        self.messages.append(msg)

    def close(self) -> None:
        self.closed = True


def _malloc_trim() -> None:
    try:
        libc = ctypes.CDLL(None)
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
            libc.malloc_trim(0)
    except Exception:
        pass


def _read_proc_mem_summary() -> tuple[float, float]:
    """Return (MemAvailable_GiB, self_RSS_MiB) from /proc."""
    avail_gib = -1.0
    rss_mib = -1.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except OSError:
        pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_mib = int(line.split()[1]) / 1024.0
                    break
    except OSError:
        pass
    return avail_gib, rss_mib


def _is_eligible_inproc_headless(executor: Any) -> bool:
    """True only for single-GPU-per-node follower headless executor (spark2)."""
    if getattr(executor, "monitor_workers", True):
        return False
    pc = getattr(executor, "parallel_config", None)
    if pc is None:
        return False
    return (
        int(getattr(pc, "node_rank_within_dp", 0)) > 0
        and int(getattr(pc, "local_world_size", 0)) == 1
        and int(getattr(pc, "data_parallel_size_local", 1)) == 1
    )


def install_headless_inproc() -> str:
    """Run follower headless single-GPU WorkerProc directly in pid=1."""
    if not inproc_enabled():
        return "off"

    from vllm.v1.executor import multiproc_executor as mpe

    cls = mpe.MultiprocExecutor
    if getattr(cls._init_executor, "_dsv41_headless_inproc", False):
        return "already armed"

    orig_init_exec = cls._init_executor
    orig_start_mon = cls.start_worker_monitor

    @functools.wraps(orig_init_exec)
    def wrapped_init_executor(self) -> None:
        if not _is_eligible_inproc_headless(self):
            return orig_init_exec(self)

        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size, (
            f"world_size ({self.world_size}) != tp*pp*pcp ({tp_size}*{pp_size}*{pcp_size})"
        )
        mpe.set_multiprocessing_worker_envs(1)
        if hasattr(mpe, "aiter_requires_tcp_store") and mpe.aiter_requires_tcp_store():
            dist_init = mpe.get_distributed_init_method(mpe.get_loopback_ip(), mpe.get_open_port())
        else:
            dist_init = mpe.get_file_store_init_method()

        global_rank = self.local_world_size * self.parallel_config.node_rank_within_dp
        is_driver = self._is_driver_worker(global_rank)

        self.is_failed = False
        self.failure_callback = None
        self.rpc_broadcast_mq = None
        self.workers = []
        self.response_mqs = []
        self._dsv41_inproc_headless = True
        self._dsv41_inproc_omp = mpe.OMPProcessManager(self.vllm_config)
        self._dsv41_inproc_kwargs = {
            "vllm_config": self.vllm_config,
            "local_rank": 0,
            "rank": global_rank,
            "distributed_init_method": dist_init,
            "input_shm_handle": None,
            "ready_pipe": _NullReadyWriter(),
            "death_pipe": None,
            "shared_worker_lock": threading.Lock(),
            "is_driver_worker": is_driver,
            "inherited_fds": [],
        }
        print(
            f"dsv41: headless in-process worker: armed in pid={os.getpid()} rank={global_rank} "
            f"(no child spawn, reclaims ~1.12 GiB PSS)",
            flush=True,
        )

    @functools.wraps(orig_start_mon)
    def wrapped_start_monitor(self, inline: bool = False) -> None:
        if inline and getattr(self, "_dsv41_inproc_headless", False):
            kw = self._dsv41_inproc_kwargs
            omp = self._dsv41_inproc_omp
            gc.collect()
            _malloc_trim()
            print(
                f"dsv41: headless in-process worker: entering WorkerProc.worker_main directly in pid={os.getpid()} "
                f"rank={kw['rank']}",
                flush=True,
            )
            ready_pipe = kw["ready_pipe"]
            with omp.configure_omp_envs(rank=kw["rank"], local_rank=kw["local_rank"]):
                mpe.WorkerProc.worker_main(**kw)
            ready_str = getattr(mpe.WorkerProc, "READY_STR", "READY")
            reached_ready = any(
                isinstance(msg, dict) and msg.get("status") == ready_str
                for msg in ready_pipe.messages
            )
            if not reached_ready:
                print(
                    f"dsv41: headless in-process worker DISABLED -> exited before {ready_str} "
                    f"in pid={os.getpid()} rank={kw['rank']}",
                    flush=True,
                )  # LOG_DISARMED
                raise RuntimeError(
                    f"{LOG_ENGAGED}: WorkerProc.worker_main exited before signaling "
                    f"{ready_str} in pid={os.getpid()} rank={kw['rank']}"
                )
            return
        return orig_start_mon(self, inline=inline)

    wrapped_init_executor._dsv41_headless_inproc = True
    wrapped_start_monitor._dsv41_headless_inproc = True
    cls._init_executor = wrapped_init_executor
    cls.start_worker_monitor = wrapped_start_monitor
    return "armed"


def purge_lazy_exl3_caches(model: Any) -> int:
    """Clear any lazily materialized _LazyExl3Inners caches across all model modules."""
    cleared = 0
    if model is None or not hasattr(model, "modules"):
        return 0
    for mod in model.modules():
        inners = getattr(mod, "_exl3_inners", None)
        clear_fn = getattr(inners, "clear_cache", None)
        if callable(clear_fn):
            cleared += int(clear_fn())
    return cleared


def install_post_capture_trim() -> str:
    """Purge lazy EXL3 caches + gc.collect() + malloc_trim(0) after CUDA graph capture."""
    if not trim_enabled():
        return "off"

    from vllm.v1.worker.gpu_worker import Worker

    orig_compile = Worker.compile_or_warm_up_model
    if getattr(orig_compile, "_dsv41_post_capture_trim", False):
        return "already armed"

    @functools.wraps(orig_compile)
    def wrapped_compile(self, *args, **kwargs):
        res = orig_compile(self, *args, **kwargs)
        avail_before, rss_before = _read_proc_mem_summary()
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None) if runner is not None else None
        cleared = purge_lazy_exl3_caches(model)
        gc.collect()
        _malloc_trim()
        avail_after, rss_after = _read_proc_mem_summary()
        print(
            f"dsv41: post-capture trim done (lazy_inners_cleared={cleared}, "
            f"rss={rss_before:.1f}->{rss_after:.1f} MiB, "
            f"MemAvailable={avail_before:.2f}->{avail_after:.2f} GiB)",
            flush=True,
        )
        return res

    wrapped_compile._dsv41_post_capture_trim = True
    Worker.compile_or_warm_up_model = wrapped_compile
    return "armed"
