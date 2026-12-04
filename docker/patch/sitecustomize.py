# install the apport exception handler if available
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()

import sys

if "/opt/dsv41-patch" not in sys.path:
    sys.path.insert(0, "/opt/dsv41-patch")

import os

def _dsv41_is_mp_helper() -> bool:
    """Skip vLLM/torch patching in helper subprocesses (mp helpers, humming nvrtc, opt-out)."""
    if os.environ.get("DSV41_SKIP_SITECUSTOMIZE", "0") == "1":
        return True
    try:
        cmd = open("/proc/self/cmdline", "rb").read()
    except OSError:
        return False
    if b"multiprocessing.forkserver" in cmd:
        return (os.environ.get("DSV41_STARTUP_ZYGOTE", "0") or "0") != "1"
    return (
        b"multiprocessing.resource_tracker" in cmd
        or b"humming.utils.nvrtc" in cmd
        or b"humming.ops.utils" in cmd
    )

_SKIP_MP_HELPER = _dsv41_is_mp_helper()

# Set NCCL_GRAPH_MIXING_SUPPORT before libnccl loads (pure stdlib env, zero imports).
if not _SKIP_MP_HELPER:
    if (os.environ.get("DSV41_NCCL_EAGER_TWIN", "0") or "0") == "1":
        os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "0"
    elif os.environ.get("NCCL_GRAPH_MIXING_SUPPORT") == "0":
        os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "1"
    # Content-addressed boot self-test cache (pure stdlib, ~5 ms; must run before patches read *_VERIFY).
    if (os.environ.get("DSV41_BOOT_SELFTEST_CACHE", "0") or "0") == "1":
        try:
            import startup_boot_cache as _dsv41_bc

            _dsv41_bc.apply_env_overrides()
        except Exception as _bc_err:
            print(f"dsv41: boot self-test cache init warn: {_bc_err!r}", file=sys.stderr, flush=True)
    # Wave 2 Startup Track B1: CUDA-clean forkserver zygote on head (pure stdlib, non-blocking).
    if (os.environ.get("DSV41_STARTUP_ZYGOTE", "0") or "0") == "1":
        try:
            import startup_zygote as _dsv41_zg

            _dsv41_zg.arm_early()
        except Exception as _zg_err:
            print(f"dsv41: startup zygote init warn: {_zg_err!r}", file=sys.stderr, flush=True)


class _PostImportHook:
    """Stdlib MetaPathFinder that fires monkey-patches only when their target module is imported.

    Avoids eagerly importing torch/vllm/flashinfer/deep_gemm/tilelang/exllamav3/humming into
    APIServer, EngineCore, and utility subprocesses (saves ~2+ GiB UMA and ~8-10s startup).
    """

    def __init__(self):
        self.hooks: dict[str, list[tuple[str, object, bool]]] = {}
        self._active: set[str] = set()

    def register(self, mod_name: str, patch_name: str, fn, required: bool = False) -> None:
        if _SKIP_MP_HELPER:
            return
        if mod_name in sys.modules:
            _patch(patch_name, fn, required=required)
            return
        self.hooks.setdefault(mod_name, []).append((patch_name, fn, required))

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.hooks or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            idx = sys.meta_path.index(self)
            spec = None
            for finder in sys.meta_path[idx + 1 :]:
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
            if spec is None or spec.loader is None:
                return None
            orig_loader = spec.loader
            callbacks = self.hooks.pop(fullname, [])
            if not callbacks:
                return spec

            class _WrappedLoader:
                def __getattr__(self, name):
                    return getattr(orig_loader, name)

                def create_module(self, s):
                    if hasattr(orig_loader, "create_module"):
                        return orig_loader.create_module(s)
                    return None

                def exec_module(self, module):
                    orig_loader.exec_module(module)
                    for pname, pfn, preq in callbacks:
                        _patch(pname, pfn, required=preq)

            spec.loader = _WrappedLoader()
            return spec
        finally:
            self._active.discard(fullname)


_POST_IMPORT_HOOK = _PostImportHook()
if not _SKIP_MP_HELPER:
    sys.meta_path.insert(0, _POST_IMPORT_HOOK)


def _on_import(mod_name: str, name: str, fn, required: bool = False) -> None:
    _POST_IMPORT_HOOK.register(mod_name, name, fn, required=required)

# Boot-log markers for tools/engagement_audit.py (run.sh post-ready audit).
LOG_DISARMED = ("dsv41-patch FAIL", " skipped: ")

_VLLM = "/usr/local/lib/python3.12/dist-packages/vllm"
# run.sh sets DSV41_PATCH_STRICT=1: a required patch that fails exits the
# process. Unset (docker build RUN steps, other images) it only prints FAIL.
_PATCH_STRICT = os.environ.get("DSV41_PATCH_STRICT", "0") == "1"


class _PatchSkip(Exception):
    """A patch body raises this when it does not apply (env off, file absent)."""


class _PatchAbsent(_PatchSkip):
    """The target file is missing: a skip, but a FAIL for a required patch."""


def _patch(name, fn, required=False):
    """Run one patch; print one 'dsv41-patch ok|skip|FAIL name' line to stderr."""
    if globals().get("_SKIP_MP_HELPER", False):
        return
    try:
        detail = fn()
    except _PatchSkip as exc:
        if required and isinstance(exc, _PatchAbsent):
            # A required patch whose file moved is image drift, not a skip.
            print(f"dsv41-patch FAIL {name}: {exc!r}", file=sys.stderr, flush=True)
            if _PATCH_STRICT:
                os._exit(1)
            return
        print(f"dsv41-patch skip {name}: {exc}", file=sys.stderr, flush=True)
        return
    except BaseException as exc:  # SystemExit is an apply() anchor miss
        print(f"dsv41-patch FAIL {name}: {exc!r}", file=sys.stderr, flush=True)
        if required and _PATCH_STRICT:
            os._exit(1)
        if not isinstance(exc, Exception):
            raise
        return
    print(f"dsv41-patch ok {name}" + (f": {detail}" if detail else ""), file=sys.stderr, flush=True)


def _rewrite(path, patch_source):
    """Rewrite a source file; write (tmp + os.replace) only when the text changes."""
    from pathlib import Path

    path = Path(path)
    if not path.is_file():
        raise _PatchAbsent(f"{path} absent")
    src = path.read_text()
    out = patch_source(src)
    if out == src:
        return "already applied"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(out)
        os.chmod(tmp, path.stat().st_mode & 0o7777)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return "rewritten"


def _sm120_rewrite(rel, fn_name):
    """_patch body: apply sm120_page.<fn_name> to <vllm>/<rel>."""

    def body():
        import sm120_page

        return _rewrite(f"{_VLLM}/{rel}", getattr(sm120_page, fn_name))

    return body


# DeepseekV4Model.forward stops keeping the previous layer's outputs alive through each layer call
# and the last DSpark tap's recon to the end of the forward (docker/patch/model_loop_release.py;
# bit-identical, -400 MiB at every layer's prefill peak at 8190 rows). DSV41_MODEL_LOOP_RELEASE=1
# rewrites models/deepseek_v4_1/nvidia/model.py here, before anything imports vLLM.
def _p_model_loop_release():
    import model_loop_release

    if not model_loop_release.enabled():
        if model_loop_release.restore(_VLLM, _rewrite) == "rewritten":
            print("dsv41: model loop release off: model.py restored to the image's loop", flush=True)
        raise _PatchSkip("DSV41_MODEL_LOOP_RELEASE is not 1")
    return model_loop_release.install(_VLLM, _rewrite)


_patch("model_loop_release", _p_model_loop_release)


# vLLM PR #60996 packed KV group sizing (docker/patch/kv_packed_groups.py): one layer-pattern repeat
# per KV-cache group, 50 groups on 46,080-byte blocks instead of 18 on 138,240 (3.875 GiB at
# max-model-len 500,000: 1,471,832 tokens instead of 964,308, CPU planner). DSV41_KV_PACKED_GROUPS=1 (run.sh
# default) rewrites v1/core/kv_cache_utils.py here, before anything imports vLLM; 0 keeps the image's
# planner. Required: an anchor miss is image drift.
def _p_kv_packed_groups():
    import kv_packed_groups

    if not kv_packed_groups.enabled():
        kv_packed_groups.refuse_stale(_VLLM)
        raise _PatchSkip("DSV41_KV_PACKED_GROUPS is not 1")
    return kv_packed_groups.install(_VLLM, _rewrite)


_patch("kv_packed_groups", _p_kv_packed_groups, required=True)


# Indexer expanded block table on first use (docker/patch/indexer_expanded_lazy.py): each indexer
# builder allocates B x (blocks per max-length request) x 4 B in __init__ that only the flattened decode
# branch reads, and SM120 native decode never takes it (122 MiB per ratio-2 and 244 MiB per ratio-1
# builder at 500,000 / 8192). DSV41_INDEXER_EXPANDED_TABLE_LAZY=1 (run.sh default) rewrites
# v1/attention/backends/mla/indexer.py before kernel_block_sizes below imports it; 0 keeps the stock
# allocation. Required: an anchor miss is image drift.
def _p_indexer_expanded_lazy():
    import indexer_expanded_lazy

    if not indexer_expanded_lazy.enabled():
        indexer_expanded_lazy.refuse_stale(_VLLM)
        raise _PatchSkip("DSV41_INDEXER_EXPANDED_TABLE_LAZY is not 1")
    return indexer_expanded_lazy.install(_VLLM, _rewrite)


_patch("indexer_expanded_lazy", _p_indexer_expanded_lazy, required=True)


# 16-bit grayscale images (docker/patch/image_16bit_gray.py): Pillow clamps I;16 to 255 when it converts to an
# 8-bit mode, so a 16-bit grayscale PNG reached the model almost white. DSV41_IMAGE_16BIT_GRAY=1 (run.sh default)
# rewrites multimodal/image.py convert_image_mode and the V4.1 processor's load_image here, before anything
# imports vLLM, to scale I;16* by 1/257 as the DeepSeek API does; 0 keeps (or puts back) the image's text.
# Required: an anchor miss is image drift.
def _p_image_16bit_gray():
    import image_16bit_gray

    if not image_16bit_gray.enabled():
        if "rewritten" in image_16bit_gray.restore(_VLLM, _rewrite):
            print("dsv41: image 16-bit gray off: the image's conversion restored", file=sys.stderr, flush=True)
        raise _PatchSkip("DSV41_IMAGE_16BIT_GRAY is not 1")
    return image_16bit_gray.install(_VLLM, _rewrite)


_patch("image_16bit_gray", _p_image_16bit_gray, required=True)


# --- pfg8 load tracer (Round 31): when DSV41_LOAD_PF_G8=1, sample the worker
# process every 10s during weight load: RSS, gc type census (top objects by
# retained count), torch tensor count, and main-thread stack. Writes
# /tmp/g8trace.log inside the container. Zero-risk: pure reads, env-gated.
def _p_g8_load_tracer():
    import os as _os_tr

    if _os_tr.environ.get("DSV41_LOAD_PF_G8", "0") == "1":
        import threading as _th_tr
        import time as _t_tr

        def _g8_tracer_loop():
            path = "/tmp/g8trace.log"
            with open(path, "a") as _fh:
                _fh.write(f"tracer start {_t_tr.time()}\n")
            while True:
                try:
                    _t_tr.sleep(10)
                    lines = []
                    with open("/proc/self/status") as _st:
                        for _ln in _st:
                            if _ln.startswith(("VmRSS:", "VmSwap:")):
                                lines.append(_ln.strip())
                    import gc

                    _stats = {}
                    for _o in gc.get_objects():
                        _t = type(_o).__name__
                        if _t in ("Tensor", "Parameter", "Storage", "dict", "list"):
                            _stats[_t] = _stats.get(_t, 0) + 1
                    lines.append("gc: " + repr(_stats))
                    try:
                        import torch as _torch_tr

                        lines.append(
                            f"torch cuda alloc={_torch_tr.cuda.memory_allocated()//2**20}MiB"
                        )
                    except Exception:
                        pass
                    # main thread stack
                    try:
                        for _th in _th_tr.enumerate():
                            if _th is not _th_tr.current_thread() and getattr(_th, "__dict__", None):
                                _f = sys._current_frames().get(_th.ident)
                                if _f is not None and _th.name == "MainThread":
                                    lines.append(
                                        "stack: "
                                        + "".join(
                                            f"{_fr.f_code.co_filename}:{_fr.f_lineno}:{_fr.f_code.co_name} "
                                            for _fr in [
                                                _f,
                                                *(_f.f_back for _ in range(0))
                                            ][:1]
                                        )
                                    )
                    except Exception:
                        pass
                    with open(path, "a") as _fh:
                        _fh.write(f"--- {_t_tr.time()}\n" + "\n".join(lines) + "\n")
                except Exception as _e:
                    try:
                        with open(path, "a") as _fh:
                            _fh.write(f"tracer err {_e!r}\n")
                    except Exception:
                        pass

        _th_tr.Thread(target=_g8_tracer_loop, daemon=True).start()
    else:
        raise _PatchSkip("DSV41_LOAD_PF_G8 is not 1")


_patch("g8_load_tracer", _p_g8_load_tracer)


# c1_graph_safe_adaptive is unwired. Extra-graphs and pin-budget=2 both
# failed L.A.I.L (22.5 and 21.1). 6-token-verify family is closed.

# SM120 MXFP8 Q/O: vLLM hardcodes mm_mxfp8 backend=cutlass. auto prefers
# b12x small-M tiles on SM120/SM121 and falls back to cutlass if needed.
def _p_prefer_b12x_mxfp8():
    from pathlib import Path as _P2

    from prefer_b12x_mxfp8 import apply as _apply_b12x_mxfp8

    _apply_b12x_mxfp8(
        _P2("/usr/local/lib/python3.12/dist-packages/vllm")
    )


_patch("prefer_b12x_mxfp8", _p_prefer_b12x_mxfp8)

# Dense MXFP8 at M<=8 on deep_gemm fp8_gemm_nt (DSV41_DENSE_DG_SMALLM=1,
# default off; shapes via DSV41_DENSE_DG_SHAPES). Layers self-test at load
# and stay on b12x on any failure.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pdg

        from dense_mxfp8_deepgemm import apply as _apply_dense_dg
        from dense_mxfp8_deepgemm import enabled_from_env as _dense_dg_enabled

        if _dense_dg_enabled():
            _apply_dense_dg(_Pdg("/usr/local/lib/python3.12/dist-packages/vllm"))
    except (Exception, SystemExit) as _dense_dg_err:  # SystemExit = anchor drift
        print(f"dsv41: dense deep_gemm small-M patch skipped: {_dense_dg_err!r}", flush=True)

# Dense MXFP8 at M<=8 on the bit-exact dsv41 GEMV (DSV41_DENSE_GEMV=1, default
# off; shapes via DSV41_DENSE_GEMV_SHAPES). Layers self-test bitwise vs b12x
# at load and stay on b12x on any failure; lmhead_mxfp8.py hooks the lm_head.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pgv

        from dense_gemv import apply as _apply_dense_gemv
        from dense_gemv import enabled_from_env as _dense_gemv_enabled

        if _dense_gemv_enabled():
            _apply_dense_gemv(_Pgv("/usr/local/lib/python3.12/dist-packages/vllm"))
    except (Exception, SystemExit) as _dense_gemv_err:  # SystemExit = anchor drift
        print(f"dsv41: dense GEMV patch skipped: {_dense_gemv_err!r}; b12x stays", flush=True)

# Indexer prefill gather workspace: stock max_model_len*40 entries (~5.3 GiB
# per rank at 1M ctx) locked for process life. DSV41_INDEXER_PREFILL_FACTOR=1
# right-sizes it to max_model_len*1 (~130 MB). Unset = stock no-op.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pw

        from indexer_workspace import apply as _apply_idx_ws

        _apply_idx_ws(_Pw("/usr/local/lib/python3.12/dist-packages/vllm"))
    except Exception as _idx_ws_err:
        print(f"dsv41: indexer workspace patch skipped: {_idx_ws_err!r}", flush=True)

# sm120_wo_a unwired. b12x wo_a_dense_gemm_mxfp8 waves 21.23/23.00; not
# faster than Emulation torch.bmm. wo_a is not the remaining 22ms.

# Two IO warps on DSV4 decode. Default off. Naive IO_WARPS=4 races mbarriers.
if not _SKIP_MP_HELPER:
    try:
        import os
        from pathlib import Path as _Pio

        if os.environ.get("DSV41_MLA_IO_WARPS", "0") == "2":
            from widen_mla_io2 import apply as _apply_mla_io2

            _apply_mla_io2(_Pio("/usr/local/lib/python3.12/dist-packages/flashinfer"))
            print("dsv41: MLA decode DSV4_IO_WARPS=2 linear io_tid", flush=True)
    except Exception as _mla_io2_err:
        print(f"dsv41: MLA IO=2 patch skipped: {_mla_io2_err!r}", flush=True)

# Tile32 MLA: workspace mid_out splits must match CAND_WINDOW. The JIT image
# already has WINDOW=32; stock _core.py still sizes scratch with split_tile=64.
def _p_mla_tile32_workspace():
    from pathlib import Path as _P

    from widen_mla_tile32 import apply as _apply_mla_tile32

    _fi = _P("/usr/local/lib/python3.12/dist-packages/flashinfer")
    _cuh = (
        _fi
        / "data/include/flashinfer/attention/sparse_mla_sm120/decode_dsv4_kernel.cuh"
    )
    if _cuh.is_file() and "DSV4_CAND_WINDOW = 32" in _cuh.read_text():
        _apply_mla_tile32(_fi)
    else:
        raise _PatchSkip("image kernel has no DSV4_CAND_WINDOW = 32")


_patch("mla_tile32_workspace", _p_mla_tile32_workspace)

# GB10 (SM120) persistent_topk oversubscribes at 2 decode rows (TopK=512).
# Patch installed vLLM before it imports. Qwen already excludes family 120
# for cooperative topk; V4.1 indexer still calls persistent_topk.
_patch(
    "persistent_topk",
    _sm120_rewrite("model_executor/layers/sparse_attn_indexer.py", "patch_persistent_topk_source"),
    required=True,
)
_patch(
    "kpool_persistent_topk",
    _sm120_rewrite("model_executor/layers/sparse_attn_indexer_kpool.py", "patch_kpool_persistent_topk_source"),
    required=True,
)


# Ragged decode batches in the sparse indexer (docker/patch/indexer_ragged_decode.py): vLLM 0.32rc1's
# needs_padded_path guard (sparse_attn_indexer.py:795-808). Uniform decode lengths with a token count
# that is not a multiple of the decode requests crash the uniform reshape; MAX_NUM_SEQS=4 adds batch shapes.
def _p_indexer_ragged_decode():
    import indexer_ragged_decode

    return _rewrite(f"{_VLLM}/{indexer_ragged_decode.REL}", indexer_ragged_decode.patch_source)


_patch("indexer_ragged_decode", _p_indexer_ragged_decode, required=True)

# PF-G8 loader re-index (results/2026-09-21-pfg8/BOOT-CHAIN-AUDIT.md):
# DSV41_LOAD_PF_G8=1 serves a G8 pack (trellis [NT/8][KT][8W]) — the loader
# must narrow the G8 dims (gate/up dim0, down dim1) or TP sharding reads the
# pack wrong. Install is idempotent; failure here means the image's
# vllm_exl3/exl3.py no longer matches the patch anchors — serving on would
# produce garbage, so abort the boot instead of falling back silently.
if not _SKIP_MP_HELPER:
    try:
        import os as _os_g8

        if _os_g8.environ.get("DSV41_LOAD_PF_G8", "0") == "1":
            from pathlib import Path as _Pg8

            from pfg8_loader_reindex import patch as _pfg8_patch
            from pfg8_loader_reindex import require_g8_pack as _pfg8_require

            _pfg8_require(sys.argv)

            _exl3_py = _Pg8(
                "/usr/local/lib/python3.12/dist-packages/vllm_exl3/exl3.py"
            )
            _t = _exl3_py.read_text()
            _out = _pfg8_patch(_t)
            if _out != _t:
                _exl3_py.write_text(_out)
                print("dsv41: pfg8 loader re-index installed", flush=True)
            else:
                print("dsv41: pfg8 loader re-index already present", flush=True)
    except SystemExit as _g8_exit:
        print(f"dsv41: FATAL pfg8 loader re-index failed: {_g8_exit}", flush=True)
        import os as _os_g8x

        _os_g8x._exit(1)
    except Exception as _g8_err:
        print(f"dsv41: FATAL pfg8 loader wiring error: {_g8_err!r}", flush=True)
        import os as _os_g8x

        _os_g8x._exit(1)

# PF-G8 fat-expert routing gate (BOOT-CHAIN-AUDIT.md R3, 2026-09-21): under
# DSV41_LOAD_PF_G8=1 the fat-GEMM/reconstruct fallback readers are
# stock-layout and must not run on a G8 pack. The kernel-side guard
# (exl3_fat_gemm TORCH_CHECK) is belt-and-braces; the primary gate is here:
# raise VLLM_EXL3_FAT_THRESHOLD to 2**30 unless the operator explicitly set
# it, so no expert is ever routed fat and all rows go through the G8-aware
# exl3_moe kernel. vllm_exl3.exl3 reads the env at import time, and
# load_general_plugins below imports it, so this must run first. Default
# (env unset) = untouched stock behavior with the stock threshold of 256.
if not _SKIP_MP_HELPER:
    try:
        import os as _os_fat

        if (
            _os_fat.environ.get("DSV41_LOAD_PF_G8", "0") == "1"
            and "VLLM_EXL3_FAT_THRESHOLD" not in _os_fat.environ
        ):
            _os_fat.environ["VLLM_EXL3_FAT_THRESHOLD"] = str(2**30)
            print("dsv41: pfg8 fat-expert routing OFF (VLLM_EXL3_FAT_THRESHOLD=2^30)", flush=True)
    except Exception as _fat_err:
        print(f"dsv41: FATAL pfg8 fat gate wiring error: {_fat_err!r}", flush=True)
        import os as _os_fat_x

        _os_fat_x._exit(1)

# Load vLLM general plugins lazily once vllm.config finishes importing
# (avoids circular ImportError inside vllm_exl3.exl3 when triggered mid-import
# of vllm.model_executor.layers.quantization or vllm.v1.engine, and avoids
# importing torch/vllm_exl3 in bare python3 subprocesses).
def _p_load_general_plugins():
    eng_mod = sys.modules.get("vllm.v1.engine")
    if eng_mod is not None and not hasattr(eng_mod, "EngineCoreEvent"):
        if "vllm.v1.engine.core" not in sys.modules:
            _on_import(
                "vllm.v1.engine.core",
                "load_general_plugins_deferred",
                _p_load_general_plugins,
            )
        return "deferred (vllm.v1.engine initializing)"

    from vllm.plugins import load_general_plugins

    load_general_plugins()


_on_import("vllm.config", "load_general_plugins", _p_load_general_plugins)

# DSV4.1 mapper picks weight_scale vs weight_scale_inv from
# quant_config.weight_block_size == [32, 32]. Exl3Config keeps that field
# inside non_routed_quantization, so copy it onto the config object.
def _p_exl3_weight_block_size():
    import vllm_exl3.exl3 as _exl3_mod

    if not getattr(_exl3_mod, "_VLLM_AVAILABLE", False):
        raise RuntimeError(
            "vllm_exl3.exl3 loaded with _VLLM_AVAILABLE=False (circular import stub)"
        )
    Exl3Config = _exl3_mod.Exl3Config

    _exl3_from_config = Exl3Config.from_config.__func__

    @classmethod
    def _exl3_from_config_with_block_size(cls, config):
        inst = _exl3_from_config(cls, config)
        nr = getattr(inst, "non_routed_quantization", None) or {}
        wbs = nr.get("weight_block_size") or config.get("weight_block_size")
        if wbs is not None:
            inst.weight_block_size = list(wbs)
        return inst

    Exl3Config.from_config = _exl3_from_config_with_block_size


_on_import("vllm_exl3.exl3", "exl3_weight_block_size", _p_exl3_weight_block_size, required=True)

# DSv4 sparse-MLA mixed warmup still dummy-forwards through DeepGEMM paged-MQA
# (block_kv must be 32 or 64) after autotune is disabled. Skip that warmup.
def _p_warmup_stubs():
    import vllm.model_executor.warmup.kernel_warmup as _kw

    _kw.deepseek_v4_sparse_mla_attention_warmup = lambda worker: None
    _kw.kernel_warmup = lambda worker: None


_on_import("vllm.model_executor.warmup.kernel_warmup", "warmup_stubs", _p_warmup_stubs, required=True)

# Graph capture still dummy-forwards DeepGEMM paged-MQA unless the warmup
# stubs above stay. Default serve sets DSV41_ALLOW_CUDA_GRAPHS=1 and
# ENFORCE_EAGER=0. Disk Engram rows are staged in prepare_inputs.
def _p_cudagraph_worker_stub():
    import os

    from vllm.v1.worker.gpu_worker import Worker
    from vllm.v1.worker.worker_base import CompilationTimes

    if os.environ.get("DSV41_ALLOW_CUDA_GRAPHS") != "1":
        Worker.compile_or_warm_up_model = lambda self: CompilationTimes(0.0, 0.0)
    else:
        raise _PatchSkip("DSV41_ALLOW_CUDA_GRAPHS=1")


_on_import("vllm.v1.worker.gpu_worker", "cudagraph_worker_stub", _p_cudagraph_worker_stub)

# mem-hygiene bundle (env-guarded no-ops when their envs are unset):
# 1) fadvise DONTNEED on shard files after weight load — the GB10 driver
#    allocates from MemFree and does not reclaim clean page cache
#    (DSV41_DROP_PAGE_CACHE=1).
# 2) torch.cuda.empty_cache() after long prefill chunks while MemAvailable is
#    under the floor (DSV41_PREFILL_EMPTY_CACHE_TOKENS / _MEMAVAIL_GIB), held
#    while a prompt is in flight (DSV41_PREFILL_EMPTY_CACHE_HOLD / _FLOOR_GIB / _GROWTH_MIB).
def _p_drop_page_cache():
    from drop_page_cache import install as _install_dpc

    _install_dpc()


def _p_prefill_empty_cache():
    from prefill_empty_cache import install as _install_pec

    _install_pec()


_on_import("vllm.v1.worker.gpu_worker", "drop_page_cache", _p_drop_page_cache)
_on_import("vllm.v1.worker.gpu_worker", "prefill_empty_cache", _p_prefill_empty_cache)


# 3) One vllm_exl3 fat-expert scratch set for every row bucket and K instead of
#    one per (bucket, K) held for the process life (docker/patch/fat_scratch_shared.py,
#    DSV41_FAT_SCRATCH_SHARED=1; bit-identical). Needs the plugin imported above.
def _p_fat_scratch_shared():
    import fat_scratch_shared

    if not fat_scratch_shared.enabled():
        raise _PatchSkip("DSV41_FAT_SCRATCH_SHARED is not 1")
    detail = fat_scratch_shared.install()
    if detail.startswith("disabled"):
        raise RuntimeError(detail)
    return detail


_on_import("vllm.v1.worker.gpu_worker", "fat_scratch_shared", _p_fat_scratch_shared)


# 4) Eager prefill steps (> 64 tokens): the attention output buffer is allocated after the indexer and
#    the projection outputs are dropped before o_proj (docker/patch/attn_out_defer.py,
#    DSV41_ATTN_OUT_DEFER=1); the Engram post-wkv kernel writes its output in place and optionally runs
#    the wkv GEMM per row chunk (docker/patch/engram_post_inplace.py, DSV41_ENGRAM_POST_INPLACE=1,
#    DSV41_ENGRAM_WKV_ROWS=N, self-checked bitwise on the first eager calls). Decode and graph capture
#    keep the stock code.
def _p_attn_out_defer():
    import attn_out_defer

    if not attn_out_defer.enabled():
        raise _PatchSkip("DSV41_ATTN_OUT_DEFER is not 1")
    detail = attn_out_defer.install()
    if detail.startswith("disabled"):
        raise RuntimeError(detail)
    return detail


_on_import("vllm.models.deepseek_v4_1.attention", "attn_out_defer", _p_attn_out_defer)


def _p_engram_post_inplace():
    import engram_post_inplace

    if not engram_post_inplace.enabled():
        raise _PatchSkip("DSV41_ENGRAM_POST_INPLACE is not 1 and DSV41_ENGRAM_WKV_ROWS is 0")
    detail = engram_post_inplace.install()
    if detail.startswith("disabled"):
        raise RuntimeError(detail)
    return detail


_on_import("vllm.v1.worker.gpu_worker", "engram_post_inplace", _p_engram_post_inplace)

# FlashInfer SM120 DSV4 decode is compiled only for page_block_size=64.
# Upstream V4.1 hardcodes SWA pages to 32 (DeepGEMM paged-MQA).
def _p_swa_page_coerce():
    from sm120_page import coerce_swa_block_size
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    _swa_init = DeepseekV4SWACache.__init__

    def _swa_init_sm120_page(self, *args, **kwargs):
        if "block_size" in kwargs:
            kwargs["block_size"] = coerce_swa_block_size(kwargs["block_size"])
        elif len(args) >= 7:
            args = list(args)
            args[6] = coerce_swa_block_size(args[6])
            args = tuple(args)
        return _swa_init(self, *args, **kwargs)

    DeepseekV4SWACache.__init__ = _swa_init_sm120_page


_on_import("vllm.v1.attention.backends.mla.sparse_swa", "swa_page_coerce", _p_swa_page_coerce, required=True)

# Indexer + compressed MLA share a packed KV group, so they must agree.
# DeepGEMM paged-MQA asserts block_kv in {32, 64}; FlashInfer DSV4 decode
# wants page 64. Upstream reports 128 on SM12, which then has no common size
# if only the indexer is pinned to 64.
def _p_kernel_block_sizes_idx():
    from sm120_page import indexer_kernel_block_sizes
    from vllm.v1.attention.backends.mla.indexer import DeepseekV4IndexerBackend

    _kbs = staticmethod(lambda: list(indexer_kernel_block_sizes()))
    DeepseekV4IndexerBackend.get_supported_kernel_block_sizes = _kbs


def _p_kernel_block_sizes_mla():
    from sm120_page import indexer_kernel_block_sizes
    from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferMLASparseBackend,
    )

    _kbs = staticmethod(lambda: list(indexer_kernel_block_sizes()))
    DeepseekV4FlashInferMLASparseBackend.get_supported_kernel_block_sizes = _kbs


_on_import("vllm.v1.attention.backends.mla.indexer", "kernel_block_sizes", _p_kernel_block_sizes_idx, required=True)
_on_import("vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse", "kernel_block_sizes_mla", _p_kernel_block_sizes_mla, required=True)

# compress_ratio=2 at manager 64 yields extra_page_block_size=32. SM120
# prefill (num_tokens>64) rejects that. Bump those specs to 128 so extra
# pages stay 64 and DeepGEMM still sees 128/2=64 states.
def _p_extra_page_bump():
    from dataclasses import replace

    from sm120_page import manager_block_for_flashinfer_extra
    from vllm.models.deepseek_v4_1.attention import (
        DeepseekV4Attention,
        DeepseekV4IndexerCache,
    )

    def _pin_extra_page(spec, compress_ratio: int):
        if spec is None:
            return spec
        new_bs = manager_block_for_flashinfer_extra(spec.block_size, compress_ratio)
        if new_bs == spec.block_size:
            return spec
        return replace(spec, block_size=new_bs)

    _attn_spec = DeepseekV4Attention.get_kv_cache_spec

    def _attn_spec_extra_page(self, vllm_config):
        return _pin_extra_page(
            _attn_spec(self, vllm_config), int(getattr(self, "compress_ratio", 1) or 1)
        )

    DeepseekV4Attention.get_kv_cache_spec = _attn_spec_extra_page

    _idx_spec = DeepseekV4IndexerCache.get_kv_cache_spec

    def _idx_spec_extra_page(self, vllm_config):
        return _pin_extra_page(
            _idx_spec(self, vllm_config), int(getattr(self, "compress_ratio", 1) or 1)
        )

    DeepseekV4IndexerCache.get_kv_cache_spec = _idx_spec_extra_page


_on_import("vllm.models.deepseek_v4_1.attention", "extra_page_bump", _p_extra_page_bump, required=True)

# Vision-on: keep hf_config.vision_max_n_token and vision_n_layers so VL
# weights load. SM120 dual-cache prefill only instantiates SWA topk=128.
# SWA index width stays window=128. Decode still uses window=128.
def _p_v41_config_vision():
    from sm120_page import (
        clamp_index_topk,
        language_model_only_from_env,
        text_only_max_image_tokens,
    )
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    _v41_cfg_init = DeepseekV41Config.__init__

    def _v41_cfg_init_vision(self, *args, **kwargs):
        _v41_cfg_init(self, *args, **kwargs)
        lm_only = language_model_only_from_env(sys.argv, os.environ)
        self.vision_max_n_token = text_only_max_image_tokens(
            getattr(self, "vision_max_n_token", 0), lm_only
        )
        idx_clamp = int(os.environ.get("DSV41_INDEX_TOPK", "0") or "0")
        text_cfg = getattr(self, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "index_topk"):
            text_cfg.index_topk = clamp_index_topk(
                getattr(text_cfg, "index_topk", 512), idx_clamp
            )
        if hasattr(self, "index_topk"):
            self.index_topk = clamp_index_topk(
                getattr(self, "index_topk", 512), idx_clamp
            )
    DeepseekV41Config.__init__ = _v41_cfg_init_vision


_on_import("vllm.transformers_utils.configs.deepseek_v41", "v41_config_vision", _p_v41_config_vision)

# Image-width rewrites only matter with vision on.
_lm_only = "--language-model-only" in sys.argv or os.environ.get("LANGUAGE_MODEL_ONLY", "0") == "1"
_patch(
    "swa_image_width",
    _sm120_rewrite("v1/attention/backends/mla/sparse_swa.py", "patch_swa_prefill_image_width_source"),
    required=not _lm_only,
)
_patch(
    "attention_image_width",
    _sm120_rewrite("models/deepseek_v4_1/attention.py", "patch_attention_image_width_source"),
    required=not _lm_only,
)
_patch(
    "native_indexer_decode",
    _sm120_rewrite("v1/attention/backends/mla/indexer.py", "patch_native_indexer_decode_source"),
    required=True,
)
_patch(
    "indexer_adaptive",
    _sm120_rewrite("v1/attention/backends/mla/indexer.py", "patch_indexer_adaptive_source"),
    required=True,
)
_patch(
    "indexer_short_context",
    _sm120_rewrite("models/deepseek_v4_1/attention.py", "patch_indexer_short_context_source"),
)

# DeepSeek-V4.1-Flash-1017 chat-encoder parity (docker/patch/chat_encoder_1017.py): tool-result-only
# user turns do not start a turn, content_blocks passthrough, placeholder check before merging, 1017
# reasoning-effort budgets. Rewrites the image's vllm/tokenizers/deepseek_v41{,_encoding}.py.
_patch("chat_encoder_1017", lambda: __import__("chat_encoder_1017").install(_VLLM, _rewrite), required=True)

# lm_head MXFP8 (b12x): DSV41_LMHEAD_MXFP8=1 + quantized tensor in the
# snapshot. Default-off; self-disarms (one line, never a crash) when the
# snapshot keeps the bf16 head. Halves the ~735 MB/call vocab-head weight
# stream (5.35 ms/step bf16 pair, DRAFT-AUX-13MS lever #1).
def _p_lmhead_mxfp8():
    import os as _os_lmh

    from lmhead_mxfp8 import enabled_from_env as _lmh_enabled, install as _lmh_install

    if not _lmh_enabled(_os_lmh.environ):
        raise _PatchSkip("DSV41_LMHEAD_MXFP8 is not 1")
    _lmh_install()


_on_import("vllm.v1.worker.gpu_worker", "lmhead_mxfp8", _p_lmhead_mxfp8)

# DSpark Markov scale. 1 = stock sequential bias. 0 = parallel backbone drafts.
def _p_dspark_markov_scale():
    import os

    from sm120_page import scale_markov_bias
    from vllm.models.deepseek_v4_1.nvidia.dspark import DSparkDeepseekV4ForCausalLM

    _markov_scale = float(os.environ.get("DSV41_DSPARK_MARKOV_SCALE", "1"))
    if _markov_scale != 1.0:
        _markov_bias = DSparkDeepseekV4ForCausalLM.markov_bias

        def _markov_bias_scaled(self, markov_embed):
            return scale_markov_bias(_markov_bias(self, markov_embed), _markov_scale)

        DSparkDeepseekV4ForCausalLM.markov_bias = _markov_bias_scaled
    else:
        raise _PatchSkip("DSV41_DSPARK_MARKOV_SCALE=1")


_on_import("vllm.v1.worker.gpu_worker", "dspark_markov_scale", _p_dspark_markov_scale)

# Optional decode-step census (draft graph, target forward, Engram staging).
def _p_step_census():
    import os

    if os.environ.get("DSV41_STEP_CENSUS", "0") == "1":
        from sm120_page import install_step_census

        install_step_census()
    else:
        raise _PatchSkip("DSV41_STEP_CENSUS is not 1")


_on_import("vllm.v1.worker.gpu_worker", "step_census", _p_step_census)

# Decode MHC prenorm split-K: DeepGEMM heuristic returns 16 at m=6.
def _p_mhc_decode_splits():
    import os

    if os.environ.get("DSV41_MHC_DECODE_SPLITS", "0") == "1":
        from sm120_page import decode_mhc_pre_num_splits
        from vllm.model_executor.kernels.mhc import tilelang as _mhc_tl
        from vllm.model_executor.kernels.mhc import warmup as _mhc_wu

        _mhc_splits = _mhc_wu.compute_mhc_pre_num_splits

        def _mhc_splits_decode(input_size: int, num_tokens: int) -> int:
            return decode_mhc_pre_num_splits(
                num_tokens, _mhc_splits(input_size, num_tokens)
            )

        _mhc_wu.compute_mhc_pre_num_splits = _mhc_splits_decode
        _mhc_tl.compute_mhc_pre_num_splits = _mhc_splits_decode
        print("dsv41: MHC decode prenorm splits collapsed to 1", flush=True)
    else:
        # N >= 2 is decode_levers' forced split-K (its own log line); 0 is stock.
        raise _PatchSkip(
            f"DSV41_MHC_DECODE_SPLITS={os.environ.get('DSV41_MHC_DECODE_SPLITS') or '0'}: "
            "this block only collapses at =1 (N >= 2 is decode_levers)"
        )


_on_import("vllm.v1.worker.gpu_worker", "mhc_decode_splits", _p_mhc_decode_splits)

# Host LRU for disk Engram rows. Staging still hashes on GPU; this skips
# NVMe pread+dequant on repeated file rows (overlapping n-grams).
def _p_engram_row_cache():
    import os

    if os.environ.get("DSV41_ENGRAM_CACHE", "0") == "1":
        from sm120_page import (
            engram_row_cache_split,
            engram_row_cache_store,
            fill_engram_cache_hits,
        )
        from vllm.models.deepseek_v4_1.common.engram_disk import DiskEngramTable

        _engram_cache: dict = {}
        _engram_order: list = []
        _engram_cap = int(os.environ.get("DSV41_ENGRAM_CACHE_ROWS", "32768"))
        _engram_gather = DiskEngramTable.gather_dequant

        def _cached_gather_dequant(self, rel, owned):
            keys = [int(x) for x in rel.reshape(-1).tolist()]
            hits, missing = engram_row_cache_split(_engram_cache, keys)
            fetched: dict = {}
            if missing:
                import torch

                miss_rel = rel.new_tensor(missing)
                own_map = {
                    int(k): bool(o)
                    for k, o in zip(keys, owned.reshape(-1).tolist())
                }
                miss_owned = owned.new_tensor([own_map[k] for k in missing])
                fetched_rows = _engram_gather(self, miss_rel, miss_owned)
                for i, k in enumerate(missing):
                    row = fetched_rows[i].detach().clone()
                    fetched[k] = row
                    engram_row_cache_store(
                        _engram_cache, _engram_order, k, row, _engram_cap
                    )
            rows = fill_engram_cache_hits(keys, hits, fetched)
            import torch

            return torch.stack(rows, 0)

        DiskEngramTable.gather_dequant = _cached_gather_dequant
        print("dsv41: Engram disk row cache enabled", flush=True)
    else:
        raise _PatchSkip("DSV41_ENGRAM_CACHE is not 1")


_on_import("vllm.v1.worker.gpu_worker", "engram_row_cache", _p_engram_row_cache)

# MHC prenorm: stock DeepGEMM uses 16 split-K at m=6. Forcing the TileLang
# GEMM (n_splits=1) is a separate path from DSV41_MHC_DECODE_SPLITS.
def _p_mhc_no_deepgemm():
    import os

    if os.environ.get("DSV41_MHC_NO_DEEPGEMM", "0") == "1":
        from vllm.model_executor.kernels.mhc import tilelang as _mhc_tl

        def _mhc_no_deep_gemm() -> bool:
            return False

        _mhc_tl.is_deep_gemm_supported = _mhc_no_deep_gemm
        print("dsv41: MHC prenorm uses TileLang GEMM not DeepGEMM", flush=True)
    else:
        raise _PatchSkip("DSV41_MHC_NO_DEEPGEMM is not 1")


_on_import("vllm.v1.worker.gpu_worker", "mhc_no_deepgemm", _p_mhc_no_deepgemm)

# Greedy propose, softmax verify. Allocate draft_logits on greedy DSpark
# and cache pre-temperature U+Markov logits, then argmax. Rejection then
# uses q=softmax(draft) instead of one-hot. Do not Gumbel-sample drafts.
if not _SKIP_MP_HELPER:
    try:
        import os

        from sm120_page import dspark_softmax_verify_from_env

        if dspark_softmax_verify_from_env(
            int(os.environ.get("DSV41_DSPARK_SOFTMAX_VERIFY", "0") or "0")
        ):
            import torch
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
                DSparkSpeculator,
            )

            _dspark_init = DSparkSpeculator.__init__

            def _dspark_init_logits_cache(self, *args, **kwargs):
                _dspark_init(self, *args, **kwargs)
                if self.draft_logits is None:
                    dtype, fill = self.draft_logits_spec(self.vllm_config)
                    self.draft_logits = torch.full(
                        (
                            self.max_num_reqs,
                            self.num_speculative_steps,
                            self.vocab_size,
                        ),
                        fill,
                        dtype=dtype,
                        device=self.device,
                    )
                self._zero_temperature = torch.zeros_like(self.temperature)

            DSparkSpeculator.__init__ = _dspark_init_logits_cache

            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

            def _sample_logits_greedy_cache(
                self, logits, idx_map, sample_pos, step
            ):
                if self._d2t_scatter_index is not None:
                    assert self._draft_scatter_buf is not None
                    buf = self._draft_scatter_buf[: logits.shape[0]]
                    buf.index_copy_(
                        1, self._d2t_scatter_index, logits.to(buf.dtype)
                    )
                    logits = buf
                # T=0 is plain argmax. gumbel_sample still caches pre-temperature
                # logits and skips idx_map < 0, which index_copy_ does not.
                return gumbel_sample(
                    logits,
                    idx_map,
                    self._zero_temperature,
                    self.seeds,
                    sample_pos - 1,
                    apply_temperature=True,
                    is_drafting=True,
                    logits_cache=self.draft_logits,
                    logits_cache_col=self._step_cols[step],
                    use_fp64=self.use_fp64_gumbel,
                )

            DSparkSpeculator._sample_logits = _sample_logits_greedy_cache
            print("dsv41: DSpark greedy propose, softmax verify", flush=True)
    except Exception as _softmax_verify_err:
        print(
            f"dsv41: DSpark softmax-verify wrap skipped: {_softmax_verify_err!r}",
            flush=True,
        )

# Gate Markov bias by the unused confidence head: logits = base + conf * bias.
if not _SKIP_MP_HELPER:
    try:
        import os

        from dspark_conf_gate import (
            apply_confidence_gate,
            dspark_conf_gate_from_env,
        )

        if dspark_conf_gate_from_env(
            int(os.environ.get("DSV41_DSPARK_CONF_GATE", "0") or "0")
        ):
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
                DSparkSpeculator,
            )

            _dspark_sample_seq = DSparkSpeculator._sample_sequential

            def _sample_sequential_conf_gate(self, num_reqs, head_hidden):
                if self._draft_topk is not None:
                    return _dspark_sample_seq(self, num_reqs, head_hidden)
                n_spec = self.num_speculative_steps
                num_sample = num_reqs * n_spec
                sample_hidden = head_hidden[self.sample_indices[:num_sample]]
                base_logits = self.model.compute_draft_logits(sample_hidden)
                vocab_size = base_logits.shape[-1]
                base_logits = base_logits.view(num_reqs, n_spec, vocab_size)
                idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
                sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
                hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
                prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
                for i in range(n_spec):
                    markov_embed = self.model.markov_embed(prev)
                    bias = self.model.markov_bias(markov_embed)
                    conf = self.model.compute_confidence(
                        hidden_by_step[:, i], markov_embed
                    )
                    logits_i = apply_confidence_gate(
                        base_logits[:, i], bias, conf
                    )
                    draft_sampled_i = self._sample_logits(
                        logits_i, idx_map[:, i], sample_pos[:, i], i
                    )
                    self.draft_tokens[:num_reqs, i] = draft_sampled_i
                    prev = draft_sampled_i

            DSparkSpeculator._sample_sequential = _sample_sequential_conf_gate
            print("dsv41: DSpark confidence-gated Markov", flush=True)
    except Exception as _conf_gate_err:
        print(
            f"dsv41: DSpark conf-gate wrap skipped: {_conf_gate_err!r}",
            flush=True,
        )

# Second DSpark pass: write pass-1 samples into noise query slots and
# replay _generate_draft so later hiddens attend to tokens, not the mask.
if not _SKIP_MP_HELPER:
    try:
        import os

        from dspark_refine_pass import (
            apply_refine_fill,
            dspark_refine_pass_from_env,
            refine_query_index,
        )

        if dspark_refine_pass_from_env(
            int(os.environ.get("DSV41_DSPARK_REFINE_PASS", "0") or "0")
        ):
            from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
                DSparkSpeculator,
            )

            _dspark_refine_init = DSparkSpeculator.__init__

            def _dspark_init_refine_idx(self, *args, **kwargs):
                _dspark_refine_init(self, *args, **kwargs)
                self._refine_idx = refine_query_index(
                    int(self.max_num_reqs),
                    int(self.num_query_per_req),
                    int(self.num_speculative_steps),
                    self.device,
                )

            DSparkSpeculator.__init__ = _dspark_init_refine_idx

            _dspark_generate_draft = DSparkSpeculator._generate_draft

            def _dspark_generate_draft_refine(
                self,
                num_reqs,
                *args,
                **kwargs,
            ):
                _dspark_generate_draft(self, num_reqs, *args, **kwargs)
                apply_refine_fill(
                    self.input_buffers.input_ids,
                    self.draft_tokens,
                    self._refine_idx,
                    int(num_reqs),
                )
                _dspark_generate_draft(self, num_reqs, *args, **kwargs)

            DSparkSpeculator._generate_draft = _dspark_generate_draft_refine
            print("dsv41: DSpark refine pass 2 on pass-1 query fill", flush=True)
    except Exception as _refine_pass_err:
        print(
            f"dsv41: DSpark refine-pass wrap skipped: {_refine_pass_err!r}",
            flush=True,
        )

# DSpark tail n-gram: keep draft pos 0..start_pos-1, fill the dead Markov
# tail from prompt-lookup of prefix+head. Graph-safe: runs after propose()
# returns, which is after FULL draft-graph replay.
if not _SKIP_MP_HELPER:
    try:
        import os

        from sm120_page import (
            dspark_tail_ngram_start_pos,
            overlay_ngram_on_draft_tail,
        )

        _tail_pos = dspark_tail_ngram_start_pos(
            int(os.environ.get("DSV41_DSPARK_TAIL_NGRAM", "0") or "0"),
            int(os.environ.get("DSV41_DSPARK_TAIL_NGRAM_POS", "3") or "3"),
        )
        if _tail_pos is not None:
            import torch
            from vllm.v1.worker.gpu.model_runner import GPUModelRunner

            _sample_tokens = GPUModelRunner.sample_tokens

            def _sample_tokens_tail_ngram(self, *args, **kwargs):
                spec = getattr(self, "speculator", None)
                orig_propose = spec.propose if spec is not None else None
                if orig_propose is None:
                    return _sample_tokens(self, *args, **kwargs)

                def _propose_overlay(input_batch, *a, **k):
                    drafts = orig_propose(input_batch, *a, **k)
                    try:
                        n_req = int(drafts.shape[0])
                        idx_np = input_batch.idx_mapping_np
                        computed = self.req_states.num_computed_tokens_np
                        ids = self.req_states.all_token_ids.gpu
                        prefixes = []
                        for i in range(n_req):
                            req_idx = int(idx_np[i])
                            slen = int(computed[req_idx])
                            if slen <= 0:
                                prefixes.append([])
                            else:
                                prefixes.append(
                                    [int(x) for x in ids[req_idx, :slen].tolist()]
                                )
                        cpu = drafts.detach().to("cpu").tolist()
                        merged = overlay_ngram_on_draft_tail(
                            cpu, prefixes, start_pos=_tail_pos
                        )
                        drafts.copy_(
                            torch.tensor(
                                merged, dtype=drafts.dtype, device=drafts.device
                            )
                        )
                    except Exception as _tail_err:
                        print(
                            f"dsv41: tail ngram overlay skipped: {_tail_err!r}",
                            flush=True,
                        )
                    return drafts

                spec.propose = _propose_overlay
                try:
                    return _sample_tokens(self, *args, **kwargs)
                finally:
                    spec.propose = orig_propose

            GPUModelRunner.sample_tokens = _sample_tokens_tail_ngram
            print(
                f"dsv41: DSpark tail ngram overlay start_pos={_tail_pos}",
                flush=True,
            )
    except Exception as _tail_ngram_err:
        print(
            f"dsv41: DSpark tail ngram wrap skipped: {_tail_ngram_err!r}",
            flush=True,
        )

# Restrict DSpark backbone logits to top-k before sequential Markov.
# Do not set hf_config.dspark_draft_topk: SpeculativeConfig only allows
# that field on Qwen3DSpark, and DeepSeek lacks apply_markov_bias_gathered.
# Mask in-place (fill_ + scatter_) so CUDA graph capture does not allocate
# a second full-vocab tensor. Dense _sample_sequential still runs.
if not _SKIP_MP_HELPER:
    try:
        import os

        from sm120_page import dspark_draft_topk_from_env

        _draft_k = dspark_draft_topk_from_env(
            int(os.environ.get("DSV41_DSPARK_DRAFT_TOPK", "0") or "0")
        )
        if _draft_k is not None:
            from vllm.models.deepseek_v4_1.nvidia.dspark import (
                DSparkDeepseekV4ForCausalLM,
            )

            _cdl = DSparkDeepseekV4ForCausalLM.compute_draft_logits

            def _cdl_topk(self, hidden_states):
                logits = _cdl(self, hidden_states)
                vals, idx = logits.topk(_draft_k, dim=-1)
                logits.fill_(float("-inf"))
                return logits.scatter_(-1, idx, vals)

            DSparkDeepseekV4ForCausalLM.compute_draft_logits = _cdl_topk
            print(
                f"dsv41: DSpark compute_draft_logits topk={_draft_k}",
                flush=True,
            )
    except Exception as _draft_topk_err:
        print(
            f"dsv41: DSpark compute_draft_logits wrap skipped: {_draft_topk_err!r}",
            flush=True,
        )

# Bake SM120 sparse-MLA chunks_per_block into the captured decode graph.
# Default 0 leaves FlashInfer AutoTuner/heuristic. A positive k is the
# cubin tactic (1..num_splits) and skips autotune.
if not _SKIP_MP_HELPER:
    try:
        import os

        from sm120_page import mla_chunks_per_block_from_env

        _mla_cpb = mla_chunks_per_block_from_env(
            int(os.environ.get("DSV41_MLA_CHUNKS_PER_BLOCK", "0") or "0")
        )
        if _mla_cpb is not None:
            import flashinfer.mla._sparse_mla_sm120 as _sm120_mla

            _sm120_decode = _sm120_mla.sparse_mla_sm120_decode_dsv4

            def _sm120_decode_cpb(*args, chunks_per_block=None, **kwargs):
                kwargs["chunks_per_block"] = _mla_cpb
                return _sm120_decode(*args, **kwargs)

            _sm120_mla.sparse_mla_sm120_decode_dsv4 = _sm120_decode_cpb
            print(
                f"dsv41: SM120 MLA chunks_per_block={_mla_cpb}",
                flush=True,
            )
    except Exception as _mla_cpb_err:
        print(
            f"dsv41: SM120 MLA chunks_per_block wrap skipped: {_mla_cpb_err!r}",
            flush=True,
        )

# Engram disk stager census: time the per-step NVMe gather phases. The
# inter-step gap is dominated by EngramDiskStager.stage (15-28 ms/step at
# L.A.I.L shapes); this census names the phase so the fast-stager patch can
# target it. Diagnostic only; enable with DSV41_ENGRAM_CENSUS=1.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pc

        from engram_stage_census import apply as _apply_engram_census

        _apply_engram_census(
            _Pc("/usr/local/lib/python3.12/dist-packages/vllm")
        )
    except Exception as _engram_census_err:
        print(f"dsv41: engram census skipped: {_engram_census_err!r}", flush=True)

# Engram fast stage: the 13 per-layer disk gathers run concurrently instead
# of serially. Trace forensics: ~25.6 ms/step of GPU idle is
# _read_rows Future.result lock-wait (cold NVMe rows in the serial loop).
# DSV41_ENGRAM_FAST_STAGE=1 default; self-check reverts on any mismatch.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pf

        from engram_stage_fast import apply as _apply_engram_fast

        _apply_engram_fast(
            _Pf("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1")
        )
    except Exception as _engram_fast_err:
        print(f"dsv41: engram fast stage skipped: {_engram_fast_err!r}", flush=True)

# Engram next-step prefetch: fadvise WILLNEED for the next decode chunk's
# rows, hashed on CPU at postprocess time so kernel readahead overlaps the
# draft graph. Advisory only (correctness never depends on it). Requires
# engram_stage_fast. DSV41_ENGRAM_PREFETCH=1 enables.
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pp

        from engram_prefetch_v3 import apply as _apply_engram_pf

        _apply_engram_pf(
            _Pp("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1"),
            _Pp("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py"),
            _Pp("/usr/local/lib/python3.12/dist-packages/vllm"),
        )
    except Exception as _engram_pf_err:
        print(f"dsv41: engram prefetch skipped: {_engram_pf_err!r}", flush=True)

# Engram CPU-side hash (Round 18 attribution fix): compute the next step's
# n-gram hashes on the host from a post-propose snapshot and delete the
# prepare_inputs D2H + hashes_ready.synchronize() (99.9% of the ~14.2
# ms/step GPU-idle pool). Bit-exact warmup verify + async canary; any
# mismatch self-disables to the stock path. DSV41_ENGRAM_CPU_HASH=1
# enables (default off). Requires the engram_stage_fast chain.
# cpu-hash (R20) and defer (R24) are reverted: their text installs only when
# one of them is enabled. Defer anchors on the cpu-hash stage text, so either
# flag installs both.
import os as _os_chd

_ENGRAM_CH_DEFER = (
    _os_chd.environ.get("DSV41_ENGRAM_CPU_HASH", "0") == "1"
    or _os_chd.environ.get("DSV41_ENGRAM_DEFER", "0") == "1"
)
if not _SKIP_MP_HELPER:
    try:
        if _ENGRAM_CH_DEFER:
            from pathlib import Path as _Pch

            from engram_cpu_hash import apply as _apply_cpu_hash

            _apply_cpu_hash(
                _Pch("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1"),
                _Pch("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py"),
            )
    except Exception as _cpu_hash_err:
        print(f"dsv41: engram cpu-hash skipped: {_cpu_hash_err!r}", flush=True)

# Engram gather v2 (Round 22 attribution fix): replace the stock chunk-pool
# _read_rows inside DiskEngramTable.gather_dequant with inline preadv
# per contiguous row run + the stock dequant math verbatim. The Round-22
# trace attributes ~7.5 ms/step of GPU idle to host execution of the
# gather loop (pool dispatch + per-row syscalls), NOT IO waits (read_w
# 0.1 ms, page-cached). DSV41_ENGRAM_GATHER_V2=1 enables (default off);
# one-shot bit-exact self-check, any error disarms to stock with one line.
# Requires the engram_stage_census chain (applies after it).
if not _SKIP_MP_HELPER:
    try:
        from pathlib import Path as _Pg

        from engram_gather_v2 import apply as _apply_gather_v2

        _apply_gather_v2(_Pg("/usr/local/lib/python3.12/dist-packages/vllm"))
    except Exception as _gather_v2_err:
        print(f"dsv41: engram gather v2 skipped: {_gather_v2_err!r}", flush=True)

# Engram stage defer (Round 23 chain): ONE persistent worker per rank
# gathers the NEXT step's rows off the critical path (v3-rule prediction,
# cpu-hash numpy mirror, v2 preadv gather into double-buffered pinned
# slots + side-stream H2D with proper wait-before-with ordering); stage()
# consumes the signaled buffer with a per-table DtoD at replay time and
# falls back to the sync v2 path on ANY anomaly (miss / late / mismatch ->
# ONE warning line, never a crash, never slower than sync).
# DSV41_ENGRAM_DEFER=1 enables (default off). Requires the full chain
# (prestage -> census -> fast -> v3 -> cpu-hash -> gather v2).
if not _SKIP_MP_HELPER:
    try:
        if _ENGRAM_CH_DEFER:
            from pathlib import Path as _Pd

            from engram_defer import apply as _apply_defer

            _apply_defer(
                _Pd("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1"),
                _Pd("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py"),
                _Pd("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model_state.py"),
            )
    except Exception as _defer_err:
        print(f"dsv41: engram defer skipped: {_defer_err!r}", flush=True)

# G8 stream feed (g8final r31): env-gated DSV41_LOAD_PF_G8=1 — drain the VL
# wrapper's sorted mapped list in place during load_weights so per-tensor H2D
# page pins are released as consumed (G8 boot OOM root cause; see
# docker/patch/g8_stream_feed.py). DSV41_STREAM_FEED=1 engages it on stock
# packs (default off). Idempotent; no-op unless one of the two flags is 1.
if not _SKIP_MP_HELPER:
    try:
        import os as _os_sf

        if (
            _os_sf.environ.get("DSV41_LOAD_PF_G8", "0") == "1"
            or _os_sf.environ.get("DSV41_STREAM_FEED", "0") == "1"
        ):
            from g8_stream_feed import install as _g8sf_install

            _g8sf_install()
    except SystemExit as _g8sf_exit:
        print(f"dsv41: FATAL g8 stream feed failed: {_g8sf_exit}", flush=True)
        import os as _os_sfx

        _os_sfx._exit(1)
    except Exception as _g8sf_err:
        print(f"dsv41: g8 stream feed skipped: {_g8sf_err!r}", flush=True)

# L2 warm-up of the next layer's qkv_a during the MoE all-reduce (docker/patch/ar_l2_prefetch.py).
def _p_ar_l2_prefetch():
    import ar_l2_prefetch

    state = ar_l2_prefetch.install()
    if state == "off":
        raise _PatchSkip("DSV41_AR_L2_PREFETCH is not 1")
    if state != "armed":
        raise RuntimeError(f"ar_l2_prefetch {state}")
    return state


_on_import("vllm.v1.worker.gpu_worker", "ar_l2_prefetch", _p_ar_l2_prefetch)


# PM QoS CPU wake-up latency request for the serve's lifetime (docker/patch/pm_qos.py).
def _p_pm_qos():
    import pm_qos

    state = pm_qos.install()
    if state == "off":
        raise _PatchSkip("DSV41_PM_QOS_US is not set")
    if state != "armed":
        raise RuntimeError(f"pm_qos {state}")
    return state


_on_import("vllm.v1.worker.gpu_worker", "pm_qos", _p_pm_qos)


# Double-buffered O_DIRECT safetensors loader + DSpark/VL shard filter (docker/patch/odirect_loader.py).
def _p_odirect_loader():
    import odirect_loader

    state = odirect_loader.install()
    if state == "off":
        raise _PatchSkip("DSV41_ODIRECT_LOAD is not 1")
    if state not in ("armed", "already armed"):
        raise RuntimeError(f"odirect_loader {state}")
    return state


_on_import("vllm.v1.worker.gpu_worker", "odirect_loader", _p_odirect_loader)


# NCCL graph mixing off behind an eager-only twin communicator (docker/patch/nccl_eager_twin.py).
# Env var NCCL_GRAPH_MIXING_SUPPORT is already set at top level; hook fires when cuda_communicator loads.
def _p_nccl_eager_twin():
    import nccl_eager_twin

    state = nccl_eager_twin.install()
    if state == "off":
        raise _PatchSkip("DSV41_NCCL_EAGER_TWIN is not 1")
    if state != "armed":
        raise RuntimeError(f"nccl_eager_twin {state}; NCCL graph mixing stays on")
    return state


_on_import("vllm.distributed.device_communicators.cuda_communicator", "nccl_eager_twin", _p_nccl_eager_twin)


# Prompt-end SWA prefix-cache fallback (docker/patch/prefix_end_fallback.py):
# DSV41_PREFIX_END_FALLBACK=1 (default) also keeps the SWA tail one hit unit below every
# reachable boundary (resends and at-N follow-ups always hit); 0 = stock e15. Scheduler
# side, with or without decoder replay.
def _p_prefix_end_fallback():
    import prefix_end_fallback

    state = prefix_end_fallback.install()
    if state == "off":
        raise _PatchSkip(f"{prefix_end_fallback.ENV}=0")
    return state


_on_import("vllm.v1.core.sched.scheduler", "prefix_end_fallback", _p_prefix_end_fallback)


# Decode-filled SWA blocks in the prefix cache (docker/patch/prefix_reply_retain.py):
# DSV41_PREFIX_REPLY_RETAIN=1 (default) lets a follow-up that repeats the assistant reply
# hit at the reply's end; 0 = stock e15. Scheduler side, with or without decoder replay.
def _p_prefix_reply_retain():
    import prefix_reply_retain

    state = prefix_reply_retain.install()
    if state == "off":
        raise _PatchSkip(f"{prefix_reply_retain.ENV}=0")
    return state


_on_import("vllm.v1.core.sched.scheduler", "prefix_reply_retain", _p_prefix_reply_retain)


# Decoder-side SWA bounded replay, the CED prefill skip (docker/patch/decoder_replay.py):
# DSV41_DECODER_REPLAY_ROWS=W (2670 exact, 128 upstream approximate, 0 off). Scheduler
# side installs cleanly in EngineCore without importing GPU/model modules; worker side
# installs in GPU Worker processes.
def _p_decoder_replay_sched():
    import decoder_replay

    state = decoder_replay.install_scheduler()
    if state == "off":
        raise _PatchSkip(f"{decoder_replay.ENV}=0")
    return state


def _p_decoder_replay():
    import decoder_replay

    state = decoder_replay.install_worker()
    if state == "off":
        raise _PatchSkip(f"{decoder_replay.ENV}=0")
    return state


_on_import("vllm.v1.core.sched.scheduler", "decoder_replay_sched", _p_decoder_replay_sched)
_on_import("vllm.v1.worker.gpu_worker", "decoder_replay", _p_decoder_replay)


# Prefill sharing for concurrent sessions (docker/patch/sched_prefill_cap.py): DSV41_SCHED_PREFILL_CAP=X
# caps each prefilling request at X tokens per step while the scheduler holds more than one request;
# DSV41_SCHED_DECODE_STEPS=n runs n decode-only steps after each step that carried prefill while a
# request decodes. Both 0 (default): stock scheduling, nothing patched.
def _p_sched_prefill_cap():
    import sched_prefill_cap

    state = sched_prefill_cap.install()
    if state == "off":
        raise _PatchSkip(f"{sched_prefill_cap.ENV_CAP} and {sched_prefill_cap.ENV_STEPS} are 0")
    if state not in ("armed", "already installed"):
        raise RuntimeError(f"sched_prefill_cap {state}")
    return state


_on_import("vllm.v1.core.sched.async_scheduler", "sched_prefill_cap", _p_sched_prefill_cap)


# Env-gated decode levers (docker/patch/decode_levers.py; each is off by default).
_on_import("vllm.v1.worker.gpu_worker", "decode_levers", lambda: __import__("decode_levers").install())


# Hide EngineCore post-init module imports behind Worker weight loading (saves ~9-12s cold start).
def _p_engine_core_prewarm():
    import functools
    import importlib
    import threading
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore.__init__, "_dsv41_prewarm", False):
        return "already installed"

    orig_init = EngineCore.__init__

    def _prewarm_worker():
        for mod in (
            "vllm.v1.core.kv_cache_utils",
            "vllm.v1.core.sched.scheduler",
            "vllm.v1.core.sched.async_scheduler",
            "vllm.v1.structured_output",
            "vllm.models.deepseek_v4_1.nvidia.model",
        ):
            try:
                importlib.import_module(mod)
            except Exception:
                pass

    @functools.wraps(orig_init)
    def wrapped_init(self, *args, **kwargs):
        # Delay 4s so Worker processes finish spawning before EngineCore uses idle CPU cores.
        timer = threading.Timer(4.0, _prewarm_worker)
        timer.daemon = True
        timer.start()
        try:
            return orig_init(self, *args, **kwargs)
        finally:
            timer.cancel()

    wrapped_init._dsv41_prewarm = True
    EngineCore.__init__ = wrapped_init
    return "armed"


_on_import("vllm.v1.engine.core", "engine_core_prewarm", _p_engine_core_prewarm)


# Engram compressed token-map disk cache (docker/patch/engram_tokmap_cache.py):
# avoids loading AutoTokenizer and scanning 129K vocab on both TP worker ranks per boot.
def _p_engram_tokmap_cache():
    import engram_tokmap_cache

    state = engram_tokmap_cache.install()
    if state == "off":
        raise _PatchSkip(f"{engram_tokmap_cache.ENV_FLAG}=0")
    return state


_on_import("vllm.v1.worker.gpu_worker", "engram_tokmap_cache", _p_engram_tokmap_cache)


# Hide APIServer post-init module imports behind Worker weight loading and defer lifespan freeze_gc_heap().
def _p_apiserver_prewarm():
    import contextlib
    import functools
    import gc
    import importlib
    import os
    import threading
    from vllm.entrypoints.launchers.api_server import entry

    if os.environ.get("DSV41_APISERVER_PREWARM", "1").strip() in ("", "0", "false", "False"):
        raise _PatchSkip("DSV41_APISERVER_PREWARM=0")
    orig_build = entry.build_async_engine_client_from_engine_args
    if getattr(orig_build, "_dsv41_apiserver_prewarm", False):
        return "already installed"

    def _prewarm_worker():
        for mod in (
            "vllm.entrypoints.launchers.app",
            "vllm.entrypoints.launchers.api_server.routers",
            "vllm.entrypoints.launchers.api_server.app_state",
            "vllm.renderers.online_renderer",
            "vllm.renderers.online_derenderer",
            "vllm.tool_parsers",
            "vllm.reasoning",
        ):
            try:
                importlib.import_module(mod)
            except Exception:
                pass
        try:
            gc.collect()
        except Exception:
            pass

    @contextlib.asynccontextmanager
    @functools.wraps(orig_build)
    async def wrapped_build(*args, **kwargs):
        timer = threading.Timer(5.0, _prewarm_worker)
        timer.daemon = True
        timer.start()
        try:
            async with orig_build(*args, **kwargs) as client:
                timer.cancel()
                yield client
        finally:
            timer.cancel()

    wrapped_build._dsv41_apiserver_prewarm = True
    entry.build_async_engine_client_from_engine_args = wrapped_build
    return "armed"


_on_import("vllm.entrypoints.launchers.api_server.entry", "apiserver_prewarm", _p_apiserver_prewarm)


def _p_apiserver_defer_gc_freeze():
    import os
    from vllm.entrypoints.launchers.utils import server_utils

    if os.environ.get("DSV41_APISERVER_PREWARM", "1").strip() in ("", "0", "false", "False"):
        raise _PatchSkip("DSV41_APISERVER_PREWARM=0")
    orig_freeze = server_utils.freeze_gc_heap
    if getattr(orig_freeze, "_dsv41_deferred", False):
        return "already installed"

    def _deferred_freeze_gc_heap():
        import asyncio
        import ctypes
        import time

        def _run():
            t0 = time.monotonic()
            orig_freeze()
            try:
                ctypes.CDLL(None).malloc_trim(0)
            except Exception:
                pass
            dt_ms = (time.monotonic() - t0) * 1000.0
            print(f"dsv41: apiserver deferred freeze_gc_heap+malloc_trim done ({dt_ms:.1f} ms)", flush=True)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            _run()
            return
        loop.call_later(2.0, _run)
        print("dsv41: apiserver freeze_gc_heap deferred 2.0s", flush=True)

    _deferred_freeze_gc_heap._dsv41_deferred = True
    server_utils.freeze_gc_heap = _deferred_freeze_gc_heap
    return "armed"


_on_import("vllm.entrypoints.launchers.utils.server_utils", "apiserver_defer_gc_freeze", _p_apiserver_defer_gc_freeze)


# Return freed glibc loader heap arenas to UMA right after Worker.load_model().
def _p_post_load_trim():
    import ctypes
    import functools
    import gc
    import os
    from vllm.v1.worker.gpu_worker import Worker

    if os.environ.get("DSV41_POST_LOAD_TRIM", "1").strip() in ("", "0", "false", "False"):
        raise _PatchSkip("DSV41_POST_LOAD_TRIM=0")
    orig_load = Worker.load_model
    if getattr(orig_load, "_dsv41_post_load_trim", False):
        return "already installed"

    @functools.wraps(orig_load)
    def wrapped_load(self, *args, **kwargs):
        res = orig_load(self, *args, **kwargs)
        gc.collect()
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except Exception:
            pass
        print("dsv41: post-load gc+malloc_trim done", flush=True)
        return res

    wrapped_load._dsv41_post_load_trim = True
    Worker.load_model = wrapped_load
    return "armed"


_on_import("vllm.v1.worker.gpu_worker", "post_load_trim", _p_post_load_trim)


# Perf7 Track A1: O(1) routed-expert load_weights + zero-sync EXL3 post-load & lazy inners.
def _p_startup_fast_load_model():
    import startup_fast_load

    state = startup_fast_load.install_model_load_weights()
    if state == "off":
        raise _PatchSkip(f"{startup_fast_load.ENV_FLAG}=0")
    return state


def _p_startup_fast_load_exl3():
    import startup_fast_load

    state = startup_fast_load.install_exl3_fast_load()
    if state == "off":
        raise _PatchSkip(f"{startup_fast_load.ENV_FLAG}=0")
    return state


_on_import("vllm.models.deepseek_v4_1.nvidia.model", "startup_fast_load_model", _p_startup_fast_load_model)
_on_import("vllm_exl3.exl3", "startup_fast_load_exl3", _p_startup_fast_load_exl3)


# Perf7 Track A2: Memoized KV packed-groups planner (kills 6.80s EngineCore stall).
def _p_startup_kv_planner_fast():
    import startup_kv_planner_fast

    state = startup_kv_planner_fast.install()
    if state == "off":
        raise _PatchSkip(f"{startup_kv_planner_fast.ENV_FLAG}=0")
    return state


_on_import("vllm.v1.core.kv_cache_utils", "startup_kv_planner_fast", _p_startup_kv_planner_fast)


# Perf7 Track A2: Commit boot self-test cache sentinel after capture_model succeeds.
def _p_startup_boot_cache_commit():
    import startup_boot_cache

    state = startup_boot_cache.install_worker_commit_hook()
    if state == "off":
        raise _PatchSkip(f"{startup_boot_cache.ENV_FLAG}=0")
    return state


_on_import("vllm.v1.worker.gpu_worker", "startup_boot_cache_commit", _p_startup_boot_cache_commit)


# Perf7 Track A3(a): Direct in-process headless worker (kills spark2 1.12 GiB dead pid=1) + post-capture trim.
def _p_uma_headless_inproc():
    import uma_headless_exec

    state = uma_headless_exec.install_headless_inproc()
    if state == "off":
        raise _PatchSkip(f"{uma_headless_exec.ENV_INPROC}=0")
    return state


def _p_uma_post_capture_trim():
    import uma_headless_exec

    state = uma_headless_exec.install_post_capture_trim()
    if state == "off":
        raise _PatchSkip(f"{uma_headless_exec.ENV_TRIM}=0")
    return state


_on_import("vllm.v1.executor.multiproc_executor", "uma_headless_inproc", _p_uma_headless_inproc)
_on_import("vllm.v1.worker.gpu_worker", "uma_post_capture_trim", _p_uma_post_capture_trim)


# Perf7 Track B2a: Rank-0-only resident Vision + RoCE embedding broadcast (-925.55 MiB on spark2).
def _p_vision_rank0_only():
    import vision_rank0_only

    state = vision_rank0_only.install()
    if state == "off":
        raise _PatchSkip(f"{vision_rank0_only.ENV_FLAG}=0 or MM_ENCODER_TP_MODE!=data")
    return state


_on_import("vllm.models.deepseek_v4_1.nvidia.vl_model", "vision_rank0_only", _p_vision_rank0_only)


# Perf7 Prefill/TTFT Track A1: dense mm_mxfp8(backend="cudnn") + wo_a 4x mm_mxfp8_cudnn.
def _p_prefill_mxfp8_cudnn_dense():
    import prefill_mxfp8_cudnn

    if not prefill_mxfp8_cudnn.enabled():
        raise _PatchSkip(f"{prefill_mxfp8_cudnn.ENV}=0")
    return prefill_mxfp8_cudnn.install_dense()


def _p_prefill_mxfp8_cudnn_woa():
    import prefill_mxfp8_cudnn

    if not prefill_mxfp8_cudnn.woa_enabled():
        raise _PatchSkip(f"{prefill_mxfp8_cudnn.ENV_WOA}=0")
    return prefill_mxfp8_cudnn.install_woa()


_on_import("vllm.model_executor.kernels.linear.mxfp8.flashinfer", "prefill_mxfp8_cudnn_dense", _p_prefill_mxfp8_cudnn_dense)
_on_import("vllm.models.deepseek_v4.nvidia.ops.o_proj", "prefill_mxfp8_cudnn_woa", _p_prefill_mxfp8_cudnn_woa)
_on_import("vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse", "prefill_mxfp8_cudnn_woa_rebind_sparse", _p_prefill_mxfp8_cudnn_woa)
_on_import("vllm.models.deepseek_v4_1.nvidia.flashmla", "prefill_mxfp8_cudnn_woa_rebind_mla", _p_prefill_mxfp8_cudnn_woa)
_on_import("vllm.models.deepseek_v4.nvidia.flashinfer_sparse", "prefill_mxfp8_cudnn_woa_rebind_v4_sparse", _p_prefill_mxfp8_cudnn_woa)
_on_import("vllm.models.deepseek_v4.nvidia.flashmla", "prefill_mxfp8_cudnn_woa_rebind_v4_mla", _p_prefill_mxfp8_cudnn_woa)


# Perf7 Prefill Track A2: DSpark SWA context-KV slicing + intermediate-chunk draft skip.
def _p_prefill_dspark_slice():
    import prefill_dspark_slice

    if not prefill_dspark_slice.enabled():
        raise _PatchSkip(f"{prefill_dspark_slice.ENV}=0")
    return prefill_dspark_slice.install()


_on_import("vllm.v1.worker.gpu.spec_decode.dflash.speculator", "prefill_dspark_slice", _p_prefill_dspark_slice)


# Perf7 TTFT Track B2: Early Token-0 AsyncOutput flush ahead of DSpark propose + <block_size terminal skip.
def _p_ttft_early_token0():
    import ttft_early_token0

    if not ttft_early_token0.enabled():
        raise _PatchSkip(f"{ttft_early_token0.ENV}=0")
    return ttft_early_token0.install()


_on_import("vllm.v1.worker.gpu.model_runner", "ttft_early_token0", _p_ttft_early_token0)


# Perf7 Decode Track A2: DSpark local top-k AllGather + 1-kernel fused Markov/argmax/confidence + zero-copy wkv slice.
def _p_dspark_fast_draft_topk():
    import dspark_fast_draft

    if dspark_fast_draft.local_topk_from_env() <= 0:
        raise _PatchSkip("DSV41_DSPARK_LOCAL_TOPK is 0")
    return dspark_fast_draft.install_local_topk()


def _p_dspark_fast_draft_wkv():
    import dspark_fast_draft

    if not dspark_fast_draft.wkv_slice_from_env():
        raise _PatchSkip("DSV41_DSPARK_WKV_SLICE is not 1")
    return dspark_fast_draft.install_wkv_slice()


_on_import("vllm.v1.worker.gpu.spec_decode.dspark.speculator", "dspark_fast_draft_topk", _p_dspark_fast_draft_topk)
_on_import("vllm.models.deepseek_v4_1.nvidia.dspark", "dspark_fast_draft_wkv", _p_dspark_fast_draft_wkv)


# Perf7 Decode Track B2: Causal SAM draft extension past k=5 (default off until live qualified).
def _p_sam_draft_ext_sched():
    import sam_draft_ext

    if not sam_draft_ext.config_from_env().enabled:
        raise _PatchSkip("DSV41_SAM_DRAFT_EXT is not 1")
    return sam_draft_ext.install_scheduler()


def _p_sam_draft_ext_worker():
    import sam_draft_ext

    if not sam_draft_ext.config_from_env().enabled:
        raise _PatchSkip("DSV41_SAM_DRAFT_EXT is not 1")
    return sam_draft_ext.install_worker()


_on_import("vllm.v1.core.sched.scheduler", "sam_draft_ext_sched", _p_sam_draft_ext_sched)
_on_import("vllm.v1.worker.gpu.model_runner", "sam_draft_ext_worker", _p_sam_draft_ext_worker)


# Perf7 Wave 2 Startup Track B1: CUDA-clean Zygote CoW fork/forkserver hooks.
def _p_startup_zygote_mp():
    import startup_zygote

    state = startup_zygote.install_mp_context_hook()
    if state in ("off", "disarmed"):
        raise _PatchSkip(f"{startup_zygote.ENV_FLAG}={state}")
    return state


def _p_startup_zygote_engine_utils():
    import startup_zygote

    state = startup_zygote.install_engine_utils_hook()
    if state in ("off", "disarmed"):
        raise _PatchSkip(f"{startup_zygote.ENV_FLAG}={state}")
    return state


def _p_startup_zygote_multiproc():
    import startup_zygote

    state = startup_zygote.install_multiproc_executor_hook()
    if state in ("off", "disarmed"):
        raise _PatchSkip(f"{startup_zygote.ENV_FLAG}={state}")
    return state


_on_import("vllm.utils.system_utils", "startup_zygote_mp", _p_startup_zygote_mp)
_on_import("vllm.v1.engine.utils", "startup_zygote_engine_utils", _p_startup_zygote_engine_utils)
_on_import("vllm.v1.executor.multiproc_executor", "startup_zygote_multiproc", _p_startup_zygote_multiproc)


# Perf7 Wave 2 Startup Track A2: Skip redundant boot GPU self-tests on verified cache hits.
def _make_boot_cache_skip(target_mod: str):
    def _body():
        import startup_boot_cache

        if not startup_boot_cache.is_cache_hit():
            raise _PatchSkip("boot self-test cache miss or off")
        mod = sys.modules.get(target_mod)
        if mod is None:
            raise _PatchSkip(f"{target_mod} not loaded")
        return startup_boot_cache.apply_module_cache_hit(target_mod, mod)

    return _body


for _bc_mod in (
    "dense_gemv",
    "mhc_det",
    "engram_wkv_tp",
    "dspark_fast_draft",
    "prefill_mxfp8_cudnn",
):
    _on_import(_bc_mod, f"startup_boot_cache_{_bc_mod}", _make_boot_cache_skip(_bc_mod))


# Perf7 Wave 2 KV Track B3: Opt-in O_DIRECT NVMe KV slab connector (HMA multi-group, default off).
def _p_nvme_kv_odirect_connector():
    import nvme_kv_odirect_connector

    state = nvme_kv_odirect_connector.install()
    if state == "off":
        raise _PatchSkip(f"{nvme_kv_odirect_connector.ENV_FLAG}=0")
    return state


_on_import(
    "vllm.distributed.kv_transfer.kv_connector.factory",
    "nvme_kv_odirect_connector",
    _p_nvme_kv_odirect_connector,
)


# Perf7 Wave 2 Prefill/TTFT: cuDNN MXFP8 prewarm + SM120 fused MLA->FP8/UE8M0 epilogue.
def _p_prefill_mxfp8_cudnn_prewarm():
    import prefill_mxfp8_cudnn

    if not (prefill_mxfp8_cudnn.enabled() and prefill_mxfp8_cudnn.prewarm_enabled()):
        raise _PatchSkip(f"{prefill_mxfp8_cudnn.ENV}=0 or {prefill_mxfp8_cudnn.ENV_PREWARM}=0")
    return prefill_mxfp8_cudnn.install_prewarm()


def _p_mla_prefill_fused_f8():
    import mla_prefill_fused_f8

    if not mla_prefill_fused_f8.enabled():
        raise _PatchSkip(f"{mla_prefill_fused_f8.ENV}=0")
    return mla_prefill_fused_f8.install()


_on_import("vllm.v1.worker.gpu.model_runner", "prefill_mxfp8_cudnn_prewarm", _p_prefill_mxfp8_cudnn_prewarm)
_on_import("vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse", "mla_prefill_fused_f8", _p_mla_prefill_fused_f8)


# Perf7 Wave 2 Decode/Spec Track C1: Chained 2-block DSpark (mode1_b1_self_kv).
def _p_dspark_block2_sched():
    import dspark_block2

    if not dspark_block2.config_from_env().enabled:
        raise _PatchSkip("DSV41_DSPARK_BLOCK2 is not 1")
    state = dspark_block2.install_scheduler()
    if state == "off":
        raise _PatchSkip("DSV41_DSPARK_BLOCK2 is not 1")
    return state


def _p_dspark_block2_worker():
    import dspark_block2

    if not dspark_block2.config_from_env().enabled:
        raise _PatchSkip("DSV41_DSPARK_BLOCK2 is not 1")
    state = dspark_block2.install_worker()
    if state == "off":
        raise _PatchSkip("DSV41_DSPARK_BLOCK2 is not 1")
    return state


_on_import("vllm.v1.core.sched.scheduler", "dspark_block2_sched", _p_dspark_block2_sched)
_on_import("vllm.v1.worker.gpu.model_runner", "dspark_block2_worker", _p_dspark_block2_worker)
