"""NVRTC compile + CUDA driver launch for the mHC det kernels.

cuda.bindings (cuda-python, in the serve image) only: no torch extension build, no nvcc.
A Module compiles one CUDA source for this GPU's sm_XYa and loads the cubin into the
current (torch primary) context. Function.launch uses cuLaunchKernelEx on torch's
current stream, so it is captured by torch.cuda.graph like any other kernel, and can
carry the programmatic-stream-serialization (PDL) attribute.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path

from cuda.bindings import driver as cu
from cuda.bindings import nvrtc

PREBUILT_DIR = Path("/opt/dsv41-mhc-det")


def _ok(res, what: str):
    err = res[0]
    if isinstance(err, nvrtc.nvrtcResult):
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"{what}: {err}")
    elif err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what}: {err}")
    return res[1] if len(res) == 2 else res[1:]


def device_arch() -> str:
    import torch

    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}a"


def ensure_context() -> None:
    """Make torch's primary context current on this thread (module loads need one)."""
    ctx = _ok(cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
    if int(ctx) != 0:
        return
    import torch

    torch.empty(1, device="cuda")  # torch creates and binds the primary context
    ctx = _ok(cu.cuCtxGetCurrent(), "cuCtxGetCurrent")
    if int(ctx) == 0:
        dev = _ok(cu.cuDeviceGet(torch.cuda.current_device()), "cuDeviceGet")
        _ok(cu.cuCtxSetCurrent(_ok(cu.cuDevicePrimaryCtxRetain(dev), "retain")), "cuCtxSetCurrent")


class Function:
    def __init__(self, handle, name: str) -> None:
        self.handle = handle
        self.name = name
        self._max_smem = 48 * 1024

    def reserve_smem(self, nbytes: int) -> None:
        if nbytes > self._max_smem:
            attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            _ok(cu.cuFuncSetAttribute(self.handle, attr, int(nbytes)), f"{self.name} smem {nbytes}")
            self._max_smem = int(nbytes)

    def launch(self, grid, block, smem: int, args, stream: int | None = None, pdl: bool = False) -> None:
        """args: [(value, ctypes type)]; stream: raw cudaStream_t (default torch current)."""
        if stream is None:
            import torch

            stream = torch.cuda.current_stream().cuda_stream
        self.reserve_smem(smem)
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (tuple(grid) + (1, 1))[:3]
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (tuple(block) + (1, 1))[:3]
        cfg.sharedMemBytes = int(smem)
        cfg.hStream = cu.CUstream(int(stream))
        if pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        values = tuple(v for v, _ in args)
        types = tuple(t for _, t in args)
        _ok(cu.cuLaunchKernelEx(cfg, self.handle, (values, types), 0), f"launch {self.name}")


def cubin_name(src: str, arch: str, opts=()) -> str:
    h = hashlib.sha256()
    h.update(arch.encode())
    h.update(b"\0")
    for o in opts:
        h.update(o.encode() if isinstance(o, str) else o)
        h.update(b"\0")
    h.update(src.encode())
    return f"mhc_det-{h.hexdigest()[:16]}.cubin"


def compile_cubin(src: str, name: str = "mhc_det.cu", opts=(), arch: str = "sm_121a") -> tuple[bytes, str]:
    """Compile CUDA source to cubin via NVRTC (CPU-only, no GPU context needed)."""
    prog = _ok(nvrtc.nvrtcCreateProgram(src.encode(), name.encode(), 0, [], []), "nvrtcCreateProgram")
    options = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", b"-default-device"]
    options += [o.encode() if isinstance(o, str) else o for o in opts]
    res = nvrtc.nvrtcCompileProgram(prog, len(options), options)
    size = _ok(nvrtc.nvrtcGetProgramLogSize(prog), "log size")
    log = b" " * size
    nvrtc.nvrtcGetProgramLog(prog, log)
    log_text = log.decode(errors="replace").rstrip("\x00 \n")
    if res[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        nvrtc.nvrtcDestroyProgram(prog)
        raise RuntimeError(f"nvrtc compile {name} ({arch}) failed: {res[0]}\n{log_text}")
    size = _ok(nvrtc.nvrtcGetCUBINSize(prog), "cubin size")
    cubin = b" " * size
    _ok(nvrtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    nvrtc.nvrtcDestroyProgram(prog)
    return cubin, log_text


class Module:
    def __init__(self, src: str, name: str = "mhc_det.cu", opts=(), arch: str | None = None) -> None:
        arch = arch or device_arch()
        cname = cubin_name(src, arch, opts)
        cubin = None
        self.log = ""
        prebuilt = PREBUILT_DIR / cname
        jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
        cache_path = Path(jit_root) / "mhc-det" / cname if jit_root else None
        if prebuilt.is_file():
            cubin = prebuilt.read_bytes()
        elif cache_path is not None and cache_path.is_file():
            cubin = cache_path.read_bytes()
        else:
            cubin, self.log = compile_cubin(src, name=name, opts=opts, arch=arch)
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache_path.with_name(f".{cname}.{os.getpid()}.tmp")
                    tmp.write_bytes(cubin)
                    os.replace(tmp, cache_path)
                except OSError:
                    pass
        self.cubin = cubin
        self.arch = arch
        ensure_context()
        self.handle = _ok(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
        self._fns: dict[str, Function] = {}

    def function(self, name: str) -> Function:
        fn = self._fns.get(name)
        if fn is None:
            fn = Function(_ok(cu.cuModuleGetFunction(self.handle, name.encode()), f"get {name}"), name)
            self._fns[name] = fn
        return fn


def main(argv: list[str] | None = None) -> int:
    """Image build (docker/Dockerfile.e17): precompile mhc_det.cu to cubin via NVRTC."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prebuild", type=Path, required=True)
    ap.add_argument("--arch", default="sm_121a")
    ap.add_argument("--src", type=Path, default=Path(__file__).with_name("mhc_det.cu"))
    args = ap.parse_args(argv)
    src = args.src.read_text()
    cubin, _ = compile_cubin(src, name=args.src.name, arch=args.arch)
    args.prebuild.mkdir(parents=True, exist_ok=True)
    out = args.prebuild / cubin_name(src, args.arch)
    out.write_bytes(cubin)
    print(f"mhc_det prebuilt {out} bytes={len(cubin)}")
    return 0


__all__ = ["Module", "Function", "device_arch", "ctypes", "compile_cubin", "cubin_name"]

if __name__ == "__main__":
    raise SystemExit(main())
