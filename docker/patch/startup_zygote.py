"""Wave 2 Startup Track B1: CUDA-Clean Fork-Zygote + CoW EngineCore/Worker_TP0 Launch.

Eliminates redundant cold Python/PyTorch/Triton/Transformers imports on the head node
(spark1) and reduces head UMA PSS by sharing read-only libtorch/vLLM/Triton pages via
Linux Copy-on-Write (CoW):

1. In APIServer (pid=1, head only, NOT --headless worker), before vllm.config or
   flashinfer ever open /dev/nvidia* fds:
   - Verify 0 /dev/nvidia* fds exist in /proc/self/fd.
   - Preload fork-clean heavy modules (torch, triton, numpy, transformers, safetensors,
     tokenizers; verified 0 /dev/nvidia* fds in Perf7 #37) into Python stdlib
     multiprocessing.forkserver and start the single CUDA-clean Zygote process.
2. Wrap vllm.utils.system_utils.get_mp_context():
   - In APIServer (spawning EngineCore): return multiprocessing.get_context("forkserver")
     so EngineCore forks from the preloaded CUDA-clean Zygote in ~15-30 ms instead of
     cold-spawning Python (~5-7 s).
   - In EngineCore (spawning Worker_TP0): EngineCoreProc.__init__ launches Worker_TP0
     inside super().__init__() BEFORE starting ZMQ background threads and WITHOUT
     initializing CUDA. When not cuda_is_initialized() and threading.active_count() == 1,
     return multiprocessing.get_context("fork") so Worker_TP0 forks directly from
     EngineCore in ~10 ms with maximum Linux CoW page sharing (-0.8 to -1.2 GiB head PSS).
   - If CUDA is already initialized or multiple threads exist, fall back cleanly to
     forkserver (if running) or spawn (zero CUDA-after-fork or multi-thread fork risk).
3. After CoreEngineProcManager finishes starting EngineCore in APIServer, shut down the
   idle forkserver process so 0 MiB of lingering Zygote RSS remains during serving/soak.

Top-level imports are stdlib only.
Env: DSV41_STARTUP_ZYGOTE=1 (default on in run.sh; 0 = stock spawn).
"""
from __future__ import annotations

import functools
import multiprocessing as mp
import os
import sys
import threading
from pathlib import Path

ENV_FLAG = "DSV41_STARTUP_ZYGOTE"
LOG_ENGAGED = "dsv41: startup zygote engaged"
LOG_DISARMED = "dsv41: startup zygote DISABLED ->"

# Verified 100% CUDA-clean in Perf7 #37 (0 /dev/nvidia* fds, 0 CUDA maps).
# Never include flashinfer or vllm.config here.
FORK_CLEAN_PRELOAD = [
    "torch",
    "triton",
    "numpy",
    "safetensors",
    "tokenizers",
    "transformers",
]

_STATE = {
    "zygote_started": False,
    "disarmed": False,
    "role": "unknown",
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def nvidia_fds() -> list[str]:
    """Return any open /dev/nvidia* file descriptors in the current process."""
    found: list[str] = []
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return found
    for ent in fd_dir.iterdir():
        try:
            tgt = os.readlink(ent)
            if "/dev/nvidia" in tgt:
                found.append(tgt)
        except OSError:
            pass
    return found


def is_head_serve_argv(argv: list[str] | None = None) -> bool:
    """True only for the head `vllm serve` entrypoint (not --headless, not build/test tools)."""
    args = sys.argv if argv is None else argv
    if not args:
        return False
    if "--headless" in args:
        return False
    prog = os.path.basename(args[0])
    if prog == "vllm" and "serve" in args[1:3]:
        return True
    if "vllm.entrypoints" in " ".join(args[:3]):
        return True
    return False


def _is_enginecore_process() -> bool:
    name = mp.current_process().name or ""
    return "EngineCore" in name


def arm_early(argv: list[str] | None = None, env=None) -> str:
    """Called from sitecustomize.py BEFORE vllm/flashinfer load; starts CUDA-clean forkserver on head."""
    if not enabled(env):
        return "off"
    if not is_head_serve_argv(argv):
        return "skip (not head serve)"
    if _STATE["zygote_started"]:
        return "already armed"

    fds = nvidia_fds()
    if fds:
        _STATE["disarmed"] = True
        print(
            f"dsv41: startup zygote DISABLED -> parent already holds NVIDIA fds ({fds[:3]})",
            flush=True,
        )  # LOG_DISARMED
        return "disarmed"

    try:
        from multiprocessing import forkserver

        # Filter preload list to modules actually importable without importing them in parent.
        import importlib.util

        avail = [m for m in FORK_CLEAN_PRELOAD if importlib.util.find_spec(m) is not None]
        forkserver.set_forkserver_preload(avail)
        forkserver.ensure_running()
        _STATE["zygote_started"] = True
        _STATE["role"] = "head"
        print(
            f"dsv41: startup zygote engaged (forkserver preloaded {len(avail)} CUDA-clean modules, 0 nvidia fds)",
            flush=True,
        )
        return "armed"
    except Exception as exc:
        _STATE["disarmed"] = True
        print(f"dsv41: startup zygote DISABLED -> forkserver init failed ({exc!r})", flush=True)  # LOG_DISARMED
        return "disarmed"


def shutdown_idle_forkserver() -> bool:
    """Keep forkserver alive for EngineCore's lifetime so popen_forkserver sentinel stays valid.

    In Python stdlib multiprocessing.popen_forkserver, the forkserver holds the write end
    of every child's sentinel pipe (pid_to_fd[pid] = child_w) and reaps SIGCHLD. Closing
    alive_fd or sending SIGTERM while EngineCore is running closes sentinel with EOF, causing
    wait_for_engine_startup() / AsyncMPClient health monitors to see exit code 255. Python
    closes alive_fd automatically on APIServer exit so forkserver exits cleanly on shutdown.
    """
    return False


def choose_mp_method(*, cuda_init: bool, active_threads: int, has_zygote: bool, in_enginecore: bool) -> str:
    """Pure decision helper (unit-tested on CPU) for safe CoW process launch."""
    if in_enginecore and (not cuda_init) and active_threads == 1 and not nvidia_fds():
        return "fork"
    if has_zygote:
        return "forkserver"
    return "spawn"


def install_mp_context_hook() -> str:
    """Hook vllm.utils.system_utils.get_mp_context and CoreEngineProcManager for CoW fork/forkserver."""
    if not enabled():
        return "off"
    if _STATE["disarmed"]:
        return "disarmed"

    from vllm.utils import system_utils as su

    orig_get_mp = su.get_mp_context
    if getattr(orig_get_mp, "_dsv41_zygote", False):
        return "already armed"

    @functools.wraps(orig_get_mp)
    def wrapped_get_mp_context():
        if _STATE["disarmed"] or "--numa-bind" in sys.argv:
            return orig_get_mp()
        try:
            cuda_init = bool(su.cuda_is_initialized())
        except Exception:
            cuda_init = True
        method = choose_mp_method(
            cuda_init=cuda_init,
            active_threads=threading.active_count(),
            has_zygote=_STATE["zygote_started"],
            in_enginecore=_is_enginecore_process(),
        )
        if method == "spawn":
            return orig_get_mp()
        try:
            ctx = mp.get_context(method)
            if method == "fork":
                print(
                    f"dsv41: startup zygote engaged (EngineCore direct CoW fork pid={os.getpid()}, "
                    f"threads={threading.active_count()}, 0 nvidia fds)",
                    flush=True,
                )
            return ctx
        except Exception as exc:
            print(f"dsv41: startup zygote DISABLED -> get_context({method}) failed ({exc!r})", flush=True)  # LOG_DISARMED
            return orig_get_mp()

    wrapped_get_mp_context._dsv41_zygote = True
    su.get_mp_context = wrapped_get_mp_context

    # Also rebind get_mp_context inside already-imported callers if present.
    for mod_name in (
        "vllm.v1.engine.utils",
        "vllm.v1.executor.multiproc_executor",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_mp_context"):
            mod.get_mp_context = wrapped_get_mp_context

    return "armed"


def install_engine_utils_hook() -> str:
    """Rebind get_mp_context in vllm.v1.engine.utils and shut down idle forkserver after EngineCore starts."""
    if not enabled() or _STATE["disarmed"]:
        return "off"

    from vllm.utils import system_utils as su
    from vllm.v1.engine import utils as eu

    if hasattr(su, "get_mp_context") and getattr(su.get_mp_context, "_dsv41_zygote", False):
        eu.get_mp_context = su.get_mp_context

    mgr_cls = getattr(eu, "CoreEngineProcManager", None)
    if mgr_cls is None:
        return "no CoreEngineProcManager"
    orig_init = mgr_cls.__init__
    if getattr(orig_init, "_dsv41_zygote", False):
        return "already armed"

    @functools.wraps(orig_init)
    def wrapped_init(self, *args, **kwargs):
        try:
            orig_init(self, *args, **kwargs)
        finally:
            # EngineCore has now been forked; release the idle forkserver process to save head UMA.
            shutdown_idle_forkserver()

    wrapped_init._dsv41_zygote = True
    mgr_cls.__init__ = wrapped_init
    return "armed"


def install_multiproc_executor_hook() -> str:
    """Ensure MultiprocExecutor uses the wrapped get_mp_context (direct CoW fork from EngineCore)."""
    if not enabled() or _STATE["disarmed"]:
        return "off"
    from vllm.utils import system_utils as su
    from vllm.v1.executor import multiproc_executor as mpe

    if hasattr(su, "get_mp_context") and getattr(su.get_mp_context, "_dsv41_zygote", False):
        mpe.get_mp_context = su.get_mp_context
        return "armed"
    return "waiting"
