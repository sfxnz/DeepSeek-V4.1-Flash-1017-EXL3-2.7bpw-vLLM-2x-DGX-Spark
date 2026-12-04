"""Routed-MoE prefill on tensor cores, EXL3 trellis decoded once per row chunk (DSV41_MOE_PREFILL_TC=1, default off).

vllm_exl3's apply_exl3_fused_moe serves every routed-expert call above the native p2b decode cap (8 rows).
For an 8192-token chunk it costs ~110-115 ms per layer per rank on the 1017 pack (kernel_study/p2b_kbits/
prefill_kbits.py, kb-final-prefill.log), flat in K: exllamav3 exl3_moe decodes each 16x16 trellis tile once
per 16 routed rows, and experts with > 256 rows are reconstructed to fp16 (35 MB each) for cuBLAS.

With the lever, a call with >= DSV41_MOE_PREFILL_TC_MIN_ROWS token rows (default 9: every call the
native p2b decode kernels do not take; kernel_study/moe_prefill pm-time-small: faster than stock at every m
from 16 up) runs moe_prefill_tc.cuh instead: rows sorted by expert on the device (stable argsort, no host sync), a one-block
work list, then two persistent kernels whose warps decode each gate/up/down tile once per chunk of 64
(gate/up) or 128 (down) rows of one expert and feed it to every row of the chunk with mma.sync, fp32
accumulate. The decoded fp16 weights are ExLlamaV3's own (dq_dispatch); the input/output rotations are
ExLlamaV3's had_r_128 math; the activation is the fat path's (clamp, sigmoid(g) * g * u in fp32, fp16).
The K sum of each output runs in ascending order inside one CTA, and the six experts of a token meet in
fp32 atomic adds into the output, as today. Bits differ from the stock path (its exl3_moe keeps split-K
partial sums in fp16, its fat path is cuBLAS), so the gate is an error bound, not equality:

- self-check, first eager call of the process: synthetic rows on that layer's weights (hot experts that
  span several chunks, a one-row chunk, an invalid id) through both paths; max |d| / max |stock| <=
  TOL_MAX and rms(d) / rms(stock) <= TOL_RMS, else the lever disarms (LOG_DISARMED) and the stock path
  serves everything. Pass prints LOG_ENGAGED with the measured errors.
- the first DSV41_MOE_PREFILL_TC_VERIFY (default 2) real eager calls run both paths and compare the same
  way; a failure disarms and returns the stock output.
Never during CUDA graph capture (prefill runs eager; captured decode batches are native).

exllamav3 exl3_moe's scratch (concurrency x 2048 rows x (2 hidden + 2 intermediate) fp16, 294 MiB per rank,
one buffer shared by all layers) is no longer allocated at load: build_exl3_fused_state is rewritten (anchor
TEMPS_OLD, else it stays eager and LOG_DISARMED says so) to leave it unset, and the first stock call that
needs it (a disarmed lever, a call under DSV41_MOE_PREFILL_TC_MIN_ROWS, a captured batch the native kernels do
not take) allocates it once with LOG_TEMPS. The self-check / verify references borrow it and free it again.

The kernel is built ahead of time by docker/Dockerfile and docker/Dockerfile.e16 (prebuilt/<source hash>/), else
compiled at first use with torch.utils.cpp_extension against the installed ExLlamaV3's headers (~1-2 min per rank).
Top-level imports are stdlib only; decode_levers.install() calls install() when the env is on.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import threading
from pathlib import Path

# Boot-log markers for tools/engagement_audit.py.
LOG_ENGAGED = "dsv41: moe prefill tc self-check ok"
LOG_DISARMED = "dsv41: moe prefill tc DISABLED ->"

ENV = "DSV41_MOE_PREFILL_TC"
ENV_FUSE_SHARED = "DSV41_MOE_PREFILL_FUSE_SHARED"
DEFAULT_MIN_ROWS = 9
LOG_TEMPS = "dsv41: moe prefill tc: exl3_moe scratch allocated at the first stock call"
LOG_FUSE_SHARED = "dsv41: moe prefill tc fused shared_out accumulation engaged"
DEFAULT_VERIFY = 2
TOL_MAX = 2e-2
TOL_RMS = 5e-3
TOL_FP8_COS = 0.996
TOL_FP8_RMS = 0.08

HERE = Path(__file__).resolve().parent
SOURCES = ("moe_prefill_tc.cu", "moe_prefill_tc.cuh")
PREBUILT_ROOT = Path("/opt/dsv41-moe-prefill-tc")
MODULE_PREFIX = "dsv41_moe_prefill_tc_"

_FUSE_TLS = threading.local()
_STATE = {"armed": True, "bypass": False, "checked": False, "verify_left": DEFAULT_VERIFY,
          "min_rows": DEFAULT_MIN_ROWS, "bf16_out": False, "fp8_mode": 0, "fuse_shared": False,
          "fuse_shared_logged": False, "reasons": set(),
          "lazy_temps": False, "temps_logged": False}

# build_exl3_fused_state's exl3_moe scratch allocation (vllm_exl3 d3cfd39 + widen_p2b_kbits, e15-kbits), and
# its lazy replacement: the key is kept on the layer, the tensors come from ensure_temps().
TEMPS_OLD = """    key = (str(device), hidden, intermediate, concurrency)
    temps = _FUSED_TEMP_CACHE.get(key)
    if temps is None:
        temps = (
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, hidden), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
            torch.empty((concurrency, TEMP_ROWS_FUSED, intermediate), dtype=torch.float16, device=device),
        )
        _FUSED_TEMP_CACHE[key] = temps
    layer._exl3_fused_temps = temps
"""
TEMPS_NEW = """    key = (str(device), hidden, intermediate, concurrency)
    # dsv41 moe_prefill_tc: exl3_moe scratch allocated at the first stock call (moe_prefill_tc.ensure_temps).
    layer._exl3_fused_temps = _FUSED_TEMP_CACHE.get(key)
    layer._dsv41_temps_key = key
"""


def patch_build_source(src: str) -> str:
    """vllm_exl3 build_exl3_fused_state without the eager exl3_moe scratch."""
    if src.count(TEMPS_OLD) != 1:
        raise ValueError("build_exl3_fused_state scratch block not found verbatim")
    return src.replace(TEMPS_OLD, TEMPS_NEW)


def temps_bytes(key) -> int:
    _dev, hidden, intermediate, concurrency = key
    return 2 * concurrency * 2048 * (2 * hidden + 2 * intermediate)


def ensure_temps(exl3, layer, rows: int, borrow: bool = False) -> bool:
    """Give the layer exl3_moe's scratch before a stock call; True when this call allocated it."""
    if getattr(layer, "_exl3_fused_temps", None) is not None:
        return False
    key = getattr(layer, "_dsv41_temps_key", None)
    if key is None:
        return False  # not a lazily built layer (native-only build, or an older layer object)
    cache = exl3._FUSED_TEMP_CACHE
    made = key not in cache
    if made:
        import torch

        dev, hidden, intermediate, concurrency = key
        rows_cap = exl3.TEMP_ROWS_FUSED
        cache[key] = tuple(
            torch.empty((concurrency, rows_cap, n), dtype=torch.float16, device=torch.device(dev))
            for n in (hidden, hidden, intermediate, intermediate)
        )
        if not borrow and not _STATE["temps_logged"]:
            _STATE["temps_logged"] = True
            print(f"{LOG_TEMPS} ({temps_bytes(key) / 2**20:.0f} MiB per rank; a {rows}-row call)", flush=True)
    layer._exl3_fused_temps = cache[key]
    return made


def release_temps(exl3, layer) -> None:
    """Undo a borrow: the scratch goes back to the allocator."""
    key = getattr(layer, "_dsv41_temps_key", None)
    if key is not None:
        exl3._FUSED_TEMP_CACHE.pop(key, None)
        layer._exl3_fused_temps = None
_ext_lock = threading.Lock()
_ext_mod = None


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get("DSV41_MOE_PREFILL_TC", "0") or "0") == "1"


def bf16_out_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get("DSV41_MOE_PREFILL_BF16_OUT", "0") or "0") == "1"


def fp8_mode(env=None) -> int:
    env = os.environ if env is None else env
    raw = (env.get("DSV41_MOE_PREFILL_FP8", "0") or "0").strip()
    val = int(raw)
    if val not in (0, 1, 2):
        raise ValueError(f"DSV41_MOE_PREFILL_FP8={raw!r} (want 0, 1, or 2)")
    return val


def min_rows(env=None) -> int:
    env = os.environ if env is None else env
    return max(9, int(env.get("DSV41_MOE_PREFILL_TC_MIN_ROWS", "") or DEFAULT_MIN_ROWS))


def verify_calls(env=None) -> int:
    env = os.environ if env is None else env
    return max(0, int(env.get("DSV41_MOE_PREFILL_TC_VERIFY", "") or DEFAULT_VERIFY))


def source_tag(root: Path = HERE) -> str:
    h = hashlib.sha1()
    for name in SOURCES:
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


def _disarm(reason: str) -> None:
    if _STATE["armed"]:
        print(f"dsv41: moe prefill tc DISABLED -> {reason}", flush=True)  # LOG_DISARMED
    _STATE["armed"] = False


def _note(reason: str) -> None:
    """A call the kernel does not take (shape, codebook): one line per reason; the stock path serves it."""
    if reason not in _STATE["reasons"]:
        _STATE["reasons"].add(reason)
        print(f"dsv41: moe prefill tc DISABLED -> this call: {reason}", flush=True)  # LOG_DISARMED


def exllamav3_include_dirs() -> list[str]:
    spec = importlib.util.find_spec("exllamav3")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("exllamav3 is not installed (its extension headers are needed)")
    ext = Path(list(spec.submodule_search_locations)[0]) / "exllamav3_ext"
    if not (ext / "quant" / "exl3_dq.cuh").is_file():
        raise RuntimeError(f"{ext} has no quant/exl3_dq.cuh")
    return [str(ext), str(ext / "quant")]


def cuda_arch_flags(arch: str | None = None) -> list[str]:
    """-gencode for `arch` (e.g. "121a"), else for the current device."""
    if arch is None:
        import torch

        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]


def build(build_dir: Path, name: str, arch: str | None = None, verbose: bool = False):
    """Compile the extension into build_dir (torch.utils.cpp_extension, ninja)."""
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(HERE / "moe_prefill_tc.cu")],
        extra_include_paths=[str(HERE)] + exllamav3_include_dirs(),
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-diag-suppress=20012"] + cuda_arch_flags(arch),
        verbose=verbose,
    )


def _load_prebuilt(tag: str):
    name = MODULE_PREFIX + tag
    for so in sorted((PREBUILT_ROOT / tag).glob(f"{name}*.so")):
        loader = importlib.machinery.ExtensionFileLoader(name, str(so))
        spec = importlib.util.spec_from_file_location(name, str(so), loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        return mod
    return None


def ext():
    """The compiled module: prebuilt for these sources if the image has it, else built once per process."""
    global _ext_mod
    with _ext_lock:
        if _ext_mod is None:
            import torch  # noqa: F401  (the extension links against libtorch)

            tag = source_tag()
            mod = _load_prebuilt(tag)
            if mod is None:
                print(f"dsv41: moe prefill tc: no prebuilt kernel for {tag}, compiling (1-2 min)", flush=True)
                jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
                build_dir = Path(jit_root) / f"moe-prefill-tc-{tag}" if jit_root else Path(f"/tmp/dsv41-moe-prefill-tc-{tag}")
                mod = build(build_dir, MODULE_PREFIX + tag)
            if int(getattr(mod, "ABI", 0)) != 1:
                raise RuntimeError(f"unexpected kernel ABI {getattr(mod, 'ABI', None)}")
            _ext_mod = mod
        return _ext_mod


def unsupported(layer, x2d, inners) -> str | None:
    """Why this call cannot take the kernel, or None."""
    import torch

    if x2d.dim() != 2 or not x2d.is_cuda or x2d.dtype not in (torch.bfloat16, torch.float16):
        return f"x {tuple(x2d.shape)} {x2d.dtype}"
    hidden = int(x2d.shape[1])
    inter = int(getattr(layer, "_exl3_intermediate_local", -1))
    if hidden % 128 or inter <= 0 or inter % 128 or hidden != int(getattr(layer, "_exl3_hidden_size", hidden)):
        return f"hidden {hidden} / intermediate {inter} not multiples of 128"
    flags = tuple(getattr(layer, "_exl3_codebook_flags", ()))
    if flags != (True, False, True, False, True, False):
        return f"codebook flags {flags} (MCG only)"
    k, k_d = int(getattr(layer, "_exl3_k", -1)), int(getattr(layer, "_exl3_k_d", -1))
    if k not in (2, 3, 4) or k_d not in (2, 3, 4):
        return f"K_gu/K_d {k}/{k_d}"
    ptrs = getattr(layer, "_exl3_ptrs", None)
    if not isinstance(ptrs, dict) or any(n not in ptrs for n in PTR_NAMES):
        return "no pointer tables"
    if not 1 <= len(inners) <= 1024:
        return f"{len(inners)} local experts"
    return None


PTR_NAMES = ("gate_trellis", "gate_suh", "gate_svh", "up_trellis", "up_suh", "up_svh",
             "down_trellis", "down_suh", "down_svh")


def fuse_shared_enabled(env=None) -> bool:
    """DSV41_MOE_PREFILL_FUSE_SHARED=1: accumulate routed MoE directly into BF16 shared_out."""
    env = os.environ if env is None else env
    raw = env.get(ENV_FUSE_SHARED, "")
    if raw == "":
        return False
    return raw == "1"


def run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_topk_to_local, acc_out=None):
    """fp32 or bf16 [T, hidden] routed output (accumulating into acc_out when safe and BF16)."""
    import torch

    tokens, hidden = x2d.shape
    topk = int(ids.shape[-1])
    n_exp = len(inners)
    dev = x2d.device
    inter = int(layer._exl3_intermediate_local)
    local = map_topk_to_local(ids, n_exp, expert_map).reshape(-1)  # invalid -> n_exp, sorts last
    order = torch.argsort(local, stable=True)
    counts = torch.zeros(n_exp + 1, dtype=torch.long, device=dev)
    counts.scatter_add_(0, local, torch.ones_like(local))
    token_sorted = torch.div(order, topk, rounding_mode="floor").to(torch.int32)
    weight_sorted = weights.reshape(-1).to(torch.float16)[order]  # the stock path's fp16 routing weights
    slots = tokens * topk
    out_dtype = torch.bfloat16 if (_STATE["bf16_out"] and x2d.dtype == torch.bfloat16) else torch.float32
    use_acc = (
        acc_out is not None
        and out_dtype == torch.bfloat16
        and acc_out.is_cuda
        and acc_out.dtype == torch.bfloat16
        and tuple(acc_out.shape) == (tokens, hidden)
        and acc_out.is_contiguous()
        and acc_out.data_ptr() != x2d.data_ptr()
    )
    out = acc_out if use_acc else torch.zeros(tokens, hidden, dtype=out_dtype, device=dev)
    items1 = torch.empty(4 * (-(-slots // int(mod.MT1)) + n_exp), dtype=torch.int32, device=dev)
    items2 = torch.empty(4 * (-(-slots // int(mod.MT2)) + n_exp), dtype=torch.int32, device=dev)
    ctrl = torch.empty(4, dtype=torch.int32, device=dev)
    p = layer._exl3_ptrs
    lim = float(limit) if (limit is not None and limit > 0) else 0.0
    mode = int(_STATE["fp8_mode"])
    if mode in (1, 2):
        if mode == 1:
            a2 = torch.empty(slots, inter, dtype=torch.uint8, device=dev)
            a2_scale = torch.empty(inter // 128, slots, dtype=torch.float32, device=dev)
        else:
            a2 = torch.empty(slots, inter, dtype=torch.float16, device=dev)
            a2_scale = torch.empty(0, dtype=torch.float32, device=dev)
        mod.moe_prefill_tc_fp8(
            x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
            *(p[n] for n in PTR_NAMES), a2, a2_scale, items1, items2, ctrl,
            int(layer._exl3_k), int(layer._exl3_k_d), lim, mode,
        )
    else:
        a2 = torch.empty(slots, inter, dtype=torch.float16, device=dev)
        mod.moe_prefill_tc(
            x2d.contiguous(), out, token_sorted, weight_sorted.contiguous(), counts,
            *(p[n] for n in PTR_NAMES), a2, items1, items2, ctrl,
            int(layer._exl3_k), int(layer._exl3_k_d), lim,
        )
    return out


def compare(out, ref) -> tuple[bool, float, float]:
    """(ok, max |d| / max |ref|, rms(d) / rms(ref)) in fp64 over the finite entries; the non-finite
    entries must sit at the same positions in both."""
    import torch

    o, r = out.double(), ref.double()
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr):
        return False, float("inf"), float("inf")
    o, r = o[fr], r[fr]
    if r.numel() == 0:
        return True, 0.0, 0.0
    d = o - r
    mx = float(d.abs().max() / r.abs().max().clamp_min(1e-30))
    rms = float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-30))
    return (mx <= TOL_MAX and rms <= TOL_RMS), mx, rms


def compare_fp8(out, ref) -> tuple[bool, float, float]:
    """(ok, cos, rms(d) / rms(ref)) in fp64 for opt-in FP8 E4M3 prefill mode."""
    import torch

    o, r = out.double(), ref.double()
    fo, fr = torch.isfinite(o), torch.isfinite(r)
    if not torch.equal(fo, fr):
        return False, 0.0, float("inf")
    o, r = o[fr], r[fr]
    if r.numel() == 0:
        return True, 1.0, 0.0
    on = float(o.norm())
    rn = float(r.norm())
    if rn == 0.0 and on == 0.0:
        return True, 1.0, 0.0
    d = o - r
    cos = float(torch.dot(o, r) / max(on * rn, 1e-30))
    rms = float(d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-30))
    return (cos >= TOL_FP8_COS and rms <= TOL_FP8_RMS), cos, rms


def synthetic_case(n_exp: int, hidden: int, dtype, device, topk: int = 6, rows: int = 256):
    """Rows for the self-check: expert 0 in 150 rows (3 gate/up chunks, 2 down chunks), expert 1 in 129
    (a one-row down chunk), the rest spread; one invalid id. Distinct experts per row."""
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(1017)
    ids = torch.empty(rows, topk, dtype=torch.long)
    for t in range(rows):
        picks = []
        if t < 150:
            picks.append(0)
        if t < 129:
            picks.append(1 if n_exp > 1 else 0)
        while len(picks) < topk:
            e = int(torch.randint(0, n_exp, (1,), generator=g))
            if e not in picks or n_exp < topk:
                picks.append(e)
        ids[t] = torch.tensor(picks[:topk])
    ids[rows - 1, topk - 1] = -1
    x = (torch.randn(rows, hidden, generator=g) * 0.5).to(dtype)
    w = torch.rand(rows, topk, generator=g) + 0.05
    w = w / w.sum(dim=1, keepdim=True) * 2.5
    return x.to(device), ids.to(device), w.to(device)


def install_lazy_temps(exl3) -> str:
    """Rewrite build_exl3_fused_state (must run before the weights load) so exl3_moe's scratch is lazy."""
    import inspect

    fn = exl3.build_exl3_fused_state
    if getattr(fn, "_dsv41_lazy_temps", False):
        return "lazy"
    try:
        new_src = patch_build_source(inspect.getsource(fn))
    except (OSError, ValueError) as exc:
        print(f"dsv41: moe prefill tc DISABLED -> scratch: exl3_moe scratch stays eager ({exc})", flush=True)
        return "eager"
    exec(compile(new_src, f"{exl3.__file__} [dsv41 moe_prefill_tc]", "exec"), exl3.__dict__)
    exl3.__dict__["build_exl3_fused_state"]._dsv41_lazy_temps = True
    _STATE["lazy_temps"] = True
    return "lazy"


def install() -> str:
    import torch
    import vllm_exl3.exl3 as exl3

    orig = exl3.apply_exl3_fused_moe
    if getattr(orig, "_dsv41_moe_prefill_tc", False):
        return "already installed"
    _STATE["min_rows"] = min_rows()
    _STATE["verify_left"] = verify_calls()
    _STATE["bf16_out"] = bf16_out_enabled()
    _STATE["fp8_mode"] = fp8_mode()
    _STATE["fuse_shared"] = fuse_shared_enabled() and _STATE["bf16_out"]
    _STATE["fuse_shared_logged"] = False
    map_local = exl3.map_topk_to_local
    scratch = install_lazy_temps(exl3)

    def _score(out, ref) -> tuple[bool, str]:
        if _STATE["fp8_mode"] in (1, 2):
            ok, cos, rms = compare_fp8(out, ref)
            return ok, f"cos {cos:.6f}, rms_rel {rms:.3g}"
        ok, mx, rms = compare(out, ref)
        return ok, f"max_rel {mx:.3g}, rms_rel {rms:.3g}"

    def fallback(*args):
        """A stock call: exl3_moe's scratch exists from here on (allocated once, LOG_TEMPS)."""
        ensure_temps(exl3, args[3], int(args[0].shape[0]))
        return orig(*args)

    def stock(*args):
        """The stock path for a self-check / verify reference. It borrows exl3_moe's scratch when nothing holds
        it yet and drops its fat-expert scratch (persistent, ~0.2 GB per row bucket) afterwards."""
        layer = args[3]
        made = ensure_temps(exl3, layer, int(args[0].shape[0]), borrow=True)
        _STATE["bypass"] = True
        try:
            return orig(*args)
        finally:
            _STATE["bypass"] = False
            getattr(exl3, "_FAT_SCRATCH_CACHE", {}).clear()
            if made:
                release_temps(exl3, layer)

    def self_check(mod, layer, inners, x2d, limit) -> bool:
        x, ids, w = synthetic_case(len(inners), int(x2d.shape[1]), x2d.dtype, x2d.device)
        out = run(mod, x, ids, w, layer, inners, None, limit, map_local)
        ref = stock(x, ids, w, layer, inners, None, limit)
        ok, detail = _score(out, ref)
        if not ok:
            _disarm(f"self-check vs stock failed ({detail})")
            return False
        fp8_tag = f", fp8={_STATE['fp8_mode']}" if _STATE["fp8_mode"] else ""
        print(f"dsv41: moe prefill tc self-check ok (synthetic 256 rows vs stock: {detail}; "
              f"K_gu/K_d {layer._exl3_k}/{layer._exl3_k_d}; min rows {_STATE['min_rows']}, "
              f"verify {_STATE['verify_left']}, out={'bf16' if _STATE['bf16_out'] else 'fp32'}{fp8_tag})", flush=True)
        return True

    def apply_exl3_fused_moe(x2d, ids, weights, layer, inners, expert_map, limit=None):
        args = (x2d, ids, weights, layer, inners, expert_map, limit)
        if _STATE["bypass"]:
            return orig(*args)  # inside a reference call (stock's own 2048-row re-slices)
        if (not _STATE["armed"] or int(x2d.shape[0]) < _STATE["min_rows"]
                or torch.cuda.is_current_stream_capturing()):
            return fallback(*args)
        reason = unsupported(layer, x2d, inners)
        if reason is not None:
            _note(reason)
            return fallback(*args)
        # Only accumulate directly into shared_out once boot self-check and verify calls
        # are complete (isolated buffer during check/verify/fallback prevents any mutation).
        cand_acc = None
        if _STATE["fuse_shared"] and _STATE["checked"] and _STATE["verify_left"] == 0:
            cand_acc = getattr(_FUSE_TLS, "acc_out", None)
        try:
            mod = ext()
            if not _STATE["checked"]:
                _STATE["checked"] = True
                if not self_check(mod, layer, inners, x2d, limit):
                    return fallback(*args)
            if cand_acc is not None:
                out = run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_local, acc_out=cand_acc)
            else:
                out = run(mod, x2d, ids, weights, layer, inners, expert_map, limit, map_local)
        except Exception as exc:  # noqa: BLE001 - the stock path keeps serving
            _disarm(f"{type(exc).__name__}: {exc}"[:300])
            return fallback(*args)
        if cand_acc is not None and out is cand_acc:
            _FUSE_TLS.consumed = True
            if not _STATE["fuse_shared_logged"]:
                _STATE["fuse_shared_logged"] = True
                print(f"{LOG_FUSE_SHARED} (T={int(x2d.shape[0])}, H={int(x2d.shape[1])})", flush=True)
        if _STATE["verify_left"] > 0:
            _STATE["verify_left"] -= 1
            ref = stock(*args)
            ok, detail = _score(out, ref)
            if not ok:
                _disarm(f"verify of a {int(x2d.shape[0])}-row call failed ({detail})")
                return ref
        layer._exl3_last_apply = "prefill_tc"
        return out

    apply_exl3_fused_moe._dsv41_moe_prefill_tc = True
    apply_exl3_fused_moe.__wrapped__ = orig
    exl3.apply_exl3_fused_moe = apply_exl3_fused_moe

    fuse_detail = ""
    if _STATE["fuse_shared"]:
        fuse_detail = _install_fuse_shared_hooks(exl3)
    return (f"vllm_exl3 apply_exl3_fused_moe wrapped (min rows {_STATE['min_rows']}, "
            f"verify {_STATE['verify_left']}; self-check at the first eager call; "
            f"exl3_moe scratch {scratch}{fuse_detail})")


def _install_fuse_shared_hooks(exl3) -> str:
    """Wrap MoERunner.forward + Exl3MoEMethod.apply + MoERunner._maybe_apply_routed_scale_to_output.

    Keeps _apply_quant_method and _maybe_combine returning non-optional (shared_out, fused_out)
    so _maybe_combine's `assert shared_output is not None` and torch.ops.vllm.moe_forward_shared's
    schema stay 100% intact, then suppresses the duplicate `shared_output + fused_output` add
    right after _unpack(result) when dn_kernel_fp8 already accumulated routed output into shared_out.
    """
    try:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    except Exception:  # noqa: BLE001 - host unit tests without full vLLM runner
        return ""

    exl3_method_cls = getattr(exl3, "Exl3MoEMethod", None)
    if (
        exl3_method_cls is None
        or not hasattr(exl3_method_cls, "apply")
        or not hasattr(MoERunner, "forward")
        or not hasattr(MoERunner, "_apply_quant_method")
        or not hasattr(MoERunner, "_maybe_apply_routed_scale_to_output")
    ):
        return ""
    if getattr(MoERunner.forward, "_dsv41_fuse_shared", False):
        return "; fuse_shared already installed"

    orig_runner_forward = MoERunner.forward
    orig_runner_apply = MoERunner._apply_quant_method
    orig_maybe_scale = MoERunner._maybe_apply_routed_scale_to_output
    orig_exl3_apply = exl3_method_cls.apply

    def _wrapped_runner_forward(self, *args, **kwargs):
        prev_allow = getattr(_FUSE_TLS, "allow", False)
        prev_consumed = getattr(_FUSE_TLS, "consumed", False)
        prev_acc = getattr(_FUSE_TLS, "acc_out", None)
        _FUSE_TLS.allow = False
        _FUSE_TLS.consumed = False
        _FUSE_TLS.acc_out = None
        try:
            return orig_runner_forward(self, *args, **kwargs)
        finally:
            _FUSE_TLS.allow = prev_allow
            _FUSE_TLS.consumed = prev_consumed
            _FUSE_TLS.acc_out = prev_acc

    def _wrapped_runner_apply(
        self,
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids=None,
        shared_experts_overlapping=False,
    ):
        _FUSE_TLS.allow = (
            _STATE["armed"]
            and _STATE["fuse_shared"]
            and _STATE["checked"]
            and _STATE["verify_left"] == 0
            and not shared_experts_overlapping
            and self._shared_experts is not None
            and not getattr(self, "_fused_output_is_reduced", False)
            and float(getattr(self, "routed_scaling_factor", 1.0)) == 1.0
        )
        _FUSE_TLS.consumed = False
        _FUSE_TLS.acc_out = None
        try:
            return orig_runner_apply(
                self,
                hidden_states,
                router_logits,
                shared_experts_input,
                input_ids=input_ids,
                shared_experts_overlapping=shared_experts_overlapping,
            )
        finally:
            _FUSE_TLS.allow = False
            _FUSE_TLS.acc_out = None

    def _wrapped_exl3_apply(
        self,
        layer,
        x,
        topk_weights,
        topk_ids,
        shared_experts,
        shared_experts_input,
    ):
        if getattr(_FUSE_TLS, "allow", False) and shared_experts is not None:
            idx = getattr(shared_experts, "_output_idx", 0)
            outs = getattr(shared_experts, "_output", None)
            if isinstance(outs, list) and 0 <= idx < len(outs) and outs[idx] is not None:
                _FUSE_TLS.acc_out = outs[idx]
        try:
            return orig_exl3_apply(
                self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        finally:
            _FUSE_TLS.acc_out = None

    def _wrapped_maybe_scale(self, shared_output, fused_output):
        if (
            getattr(_FUSE_TLS, "consumed", False)
            and shared_output is not None
            and fused_output is not None
            and shared_output.data_ptr() == fused_output.data_ptr()
        ):
            _FUSE_TLS.consumed = False
            return None, fused_output
        return orig_maybe_scale(self, shared_output, fused_output)

    _wrapped_runner_forward._dsv41_fuse_shared = True
    _wrapped_runner_forward.__wrapped__ = orig_runner_forward
    _wrapped_runner_apply._dsv41_fuse_shared = True
    _wrapped_runner_apply.__wrapped__ = orig_runner_apply
    _wrapped_maybe_scale._dsv41_fuse_shared = True
    _wrapped_maybe_scale.__wrapped__ = orig_maybe_scale
    _wrapped_exl3_apply._dsv41_fuse_shared = True
    _wrapped_exl3_apply.__wrapped__ = orig_exl3_apply

    MoERunner.forward = _wrapped_runner_forward
    MoERunner._apply_quant_method = _wrapped_runner_apply
    MoERunner._maybe_apply_routed_scale_to_output = _wrapped_maybe_scale
    exl3_method_cls.apply = _wrapped_exl3_apply
    return "; fuse_shared armed"


def main(argv: list[str] | None = None) -> int:
    """Image build (docker/Dockerfile, docker/Dockerfile.e16): compile into <prebuild>/<source tag>/ without a GPU."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prebuild", type=Path, required=True)
    ap.add_argument("--arch", default="121a")
    args = ap.parse_args(argv)
    tag = source_tag()
    build(args.prebuild / tag, MODULE_PREFIX + tag, arch=args.arch, verbose=True)
    print(f"moe_prefill_tc prebuilt {args.prebuild / tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
