"""Track A1: Fast weight loading and zero-sync EXL3 post-load state builder.

Eliminates three cold-startup bottlenecks and ~300-500 MiB of Worker CPU RSS:
  1. O(1) routed-expert dispatch in DeepseekV4Model.load_weights and
     _exl3_routed_experts_loader: replaces the 1,152-entry linear substring scan
     per tensor (~106.2M checks across 184,320 tensors) with a pre-indexed
     dict keyed on "experts.<eid>.<proj>.", checking ".experts." before
     stacked_params_mapping and skipping is_pp_missing_parameter when pp=1.
  2. Zero-sync async Exl3MoEMethod._load_exl3: replaces 23,040 synchronous CUDA
     .item() stalls on peer gpu_rx mcg/mul1 scalars with async dest.copy_(),
     and uses non_blocking=True for pinned/CUDA trellis/suh/svh copies.
  3. Zero-sync vectorized Exl3MoEMethod.process_weights_after_loading:
     replaces 92,160 per-expert .item() syncs, 46,080 eager LinearEXL3 Python
     objects (15,360 dicts), and 15,360 torch.equal(gate.suh, up.suh) syncs
     with 1 vectorized GPU codebook check per layer, direct-stride GPU pointer
     tables (base_ptr + arange * stride_bytes), and a lazy _LazyExl3Inners
     Sequence that materializes individual experts only on demand.

Env: DSV41_FAST_LOAD=1 (default on in run.sh; 0 = stock vllm/vllm_exl3 loaders).
"""
from __future__ import annotations

import collections.abc
import ctypes
import functools
import hashlib
import os
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_FLAG = "DSV41_FAST_LOAD"
ENV_DIRECT_LOADER = "DSV41_DIRECT_LOADER"
LOG_ENGAGED = "dsv41: fast weight load armed"
LOG_DISARMED = "dsv41: fast weight load DISABLED"

HERE = Path(__file__).resolve().parent
DIRECT_CPP = HERE / "dsv41_direct_loader.cpp"
DIRECT_PREBUILT_DIR = Path("/opt/dsv41-direct-loader")
DIRECT_OP_FMT = "<IIQQQHHHHII"  # 48 bytes matching dsv41_direct_loader.cpp DirectSlotOp
DIRECT_OP_SIZE = struct.calcsize(DIRECT_OP_FMT)
SHARD_OP_FULL = 0
SHARD_OP_COL_TP = 1
SHARD_OP_ROW_TP = 2
SHARD_OP_SCALAR_I32 = 3

_DIRECT_LIB = None
_DIRECT_LIB_TRIED = False
_SCATTER_TLS = threading.local()

_EXL3_PARAM_SUFFIXES = (
    "w13_trellis",
    "w13_suh",
    "w13_svh",
    "w13_mcg",
    "w13_mul1",
    "w2_trellis",
    "w2_suh",
    "w2_svh",
    "w2_mcg",
    "w2_mul1",
)


def get_active_direct_scatter():
    """Return active DirectExl3ChunkScatter for current thread, or None."""
    return getattr(_SCATTER_TLS, "scatter", None)


@dataclass(frozen=True)
class _ParamSlot:
    param_id: int
    param_name: str
    dtype: Any
    elem_size: int
    shape: tuple[int, ...]
    strides_bytes: tuple[int, ...]
    tp_rank: int
    tp_size: int
    owner: Any
    suffix: str


class DirectExl3ChunkScatter:
    """Batch-scatters EXL3 routed-expert tensors in an odirect/RoCE chunk via C++17 libcuda."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        params_dict: dict[str, Any],
        expert_mapping: list[tuple[str, str, int, str]],
        exp_lookup: dict[str, list[tuple[str, str, int, str]]],
        exp_fallback: list[tuple[str, str, int, str]],
        resolve_tp_geom,
    ) -> None:
        self._lib = lib
        self._expert_mapping = expert_mapping
        self._exp_lookup = exp_lookup
        self._exp_fallback = exp_fallback
        self._slots: dict[str, _ParamSlot] = {}
        ptrs: list[int] = []
        self._device = None
        geom_cache: dict[int, tuple[int, int]] = {}

        for pname, param in params_dict.items():
            if not pname.endswith(_EXL3_PARAM_SUFFIXES):
                continue
            owner = getattr(param, "_exl3_owner", None)
            if owner is None or not param.is_cuda or not param.is_contiguous():
                continue
            oid = id(owner)
            geom = geom_cache.get(oid)
            if geom is None:
                geom = resolve_tp_geom(owner, param)
                geom_cache[oid] = geom
            tp_rank, tp_size = int(geom[0]), int(geom[1])
            elem_size = int(param.element_size())
            suffix = pname.rsplit("_", 1)[-1]
            pid = len(ptrs)
            ptrs.append(int(param.data_ptr()))
            if self._device is None:
                self._device = param.device
            self._slots[pname] = _ParamSlot(
                param_id=pid,
                param_name=pname,
                dtype=param.dtype,
                elem_size=elem_size,
                shape=tuple(int(d) for d in param.shape),
                strides_bytes=tuple(int(s) * elem_size for s in param.stride()),
                tp_rank=tp_rank,
                tp_size=tp_size,
                owner=owner,
                suffix=suffix,
            )

        self._num_params = len(ptrs)
        self._param_ptrs_c = (ctypes.c_uint64 * max(1, self._num_params))(*ptrs) if ptrs else None
        self.loaded_params: set[str] = set()
        self.total_ops: int = 0
        self.total_bytes: int = 0
        self.failed: bool = False

        fn = self._lib.dsv41_scatter_chunk_cuda
        fn.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        fn.restype = ctypes.c_int
        self._scatter_fn = fn

    @property
    def active(self) -> bool:
        return (not self.failed) and self._num_params > 0 and self._param_ptrs_c is not None

    def plan_entry(
        self,
        name: str,
        dt_str: str,
        shape: list[int],
        file_off: int,
        nbytes: int,
        dtype_map: dict[str, object],
    ) -> tuple[bytes | None, str | None, bool]:
        """Plan one chunk entry.

        Returns (packed_op_bytes, mapped_param_name, skip_entry).
        - (bytes, pname, False): handled by C++ scatter.
        - (None, None, True): expert belongs to another EP rank (skip cleanly).
        - (None, None, False): not eligible; leave in remaining_ents for Python.
        """
        if ".experts." not in name or nbytes <= 0:
            return None, None, False
        norm_name = name
        if norm_name.startswith("language_model.model."):
            norm_name = norm_name[len("language_model.model.") :]
        elif norm_name.startswith("model."):
            norm_name = norm_name[len("model.") :]

        candidates = lookup_expert_candidates(
            norm_name, self._exp_lookup, self._exp_fallback, self._expert_mapping
        )
        matched = None
        for param_name, weight_name, expert_id, shard_id in candidates:
            if weight_name in norm_name:
                matched = (param_name, weight_name, expert_id, shard_id)
                break
        if matched is None:
            return None, None, False

        param_name, weight_name, expert_id, shard_id = matched
        name_mapped = norm_name.replace(weight_name, param_name)
        slot = self._slots.get(name_mapped)
        if slot is None:
            return None, None, False

        local_id = slot.owner._map_global_expert_id_to_local_expert_id(expert_id)
        if local_id == -1:
            return None, None, True

        torch_dt = dtype_map.get(dt_str)
        if torch_dt is None or torch_dt != slot.dtype:
            return None, None, False

        tp_rank = slot.tp_rank
        tp_size = slot.tp_size
        es = slot.elem_size
        s_tuple = tuple(int(d) for d in shape)

        if shard_id in ("w1", "w3"):
            shard_idx = 0 if shard_id == "w1" else 1
            dst_byte_off = local_id * slot.strides_bytes[0] + shard_idx * slot.strides_bytes[1]
            dest_shape = slot.shape[2:]
            if slot.suffix in ("mcg", "mul1"):
                if es != 4 or nbytes < 4 or dest_shape != ():
                    return None, None, False
                shard_op, elem_bytes, dim0, dim1 = SHARD_OP_SCALAR_I32, 4, 1, 1
            elif slot.suffix == "trellis":
                if (
                    len(s_tuple) != 3
                    or tp_size <= 0
                    or (s_tuple[1] % tp_size) != 0
                    or dest_shape != (s_tuple[0], s_tuple[1] // tp_size, s_tuple[2])
                    or nbytes != s_tuple[0] * s_tuple[1] * s_tuple[2] * es
                ):
                    return None, None, False
                elem_bytes = s_tuple[2] * es
                if elem_bytes > 65535:
                    return None, None, False
                if tp_size == 1:
                    shard_op, dim0, dim1, elem_bytes = SHARD_OP_FULL, 1, 1, es
                else:
                    shard_op, dim0, dim1 = SHARD_OP_COL_TP, s_tuple[0], s_tuple[1]
            elif slot.suffix == "svh":
                if (
                    len(s_tuple) != 1
                    or tp_size <= 0
                    or (s_tuple[0] % tp_size) != 0
                    or dest_shape != (s_tuple[0] // tp_size,)
                    or nbytes != s_tuple[0] * es
                ):
                    return None, None, False
                shard_op = SHARD_OP_FULL if tp_size == 1 else SHARD_OP_ROW_TP
                elem_bytes, dim0, dim1 = es, s_tuple[0], 1
            elif slot.suffix == "suh":
                prod = 1
                for d in s_tuple:
                    prod *= d
                if dest_shape != s_tuple or nbytes != prod * es:
                    return None, None, False
                shard_op, elem_bytes, dim0, dim1 = SHARD_OP_FULL, es, 1, 1
            else:
                return None, None, False
        elif shard_id == "w2":
            dst_byte_off = local_id * slot.strides_bytes[0]
            dest_shape = slot.shape[1:]
            if slot.suffix in ("mcg", "mul1"):
                if es != 4 or nbytes < 4 or dest_shape != ():
                    return None, None, False
                shard_op, elem_bytes, dim0, dim1 = SHARD_OP_SCALAR_I32, 4, 1, 1
            elif slot.suffix == "trellis":
                if (
                    len(s_tuple) != 3
                    or tp_size <= 0
                    or (s_tuple[0] % tp_size) != 0
                    or dest_shape != (s_tuple[0] // tp_size, s_tuple[1], s_tuple[2])
                    or nbytes != s_tuple[0] * s_tuple[1] * s_tuple[2] * es
                ):
                    return None, None, False
                shard_op = SHARD_OP_FULL if tp_size == 1 else SHARD_OP_ROW_TP
                elem_bytes, dim0, dim1 = es, s_tuple[0], s_tuple[1] * s_tuple[2]
            elif slot.suffix == "suh":
                if (
                    len(s_tuple) != 1
                    or tp_size <= 0
                    or (s_tuple[0] % tp_size) != 0
                    or dest_shape != (s_tuple[0] // tp_size,)
                    or nbytes != s_tuple[0] * es
                ):
                    return None, None, False
                shard_op = SHARD_OP_FULL if tp_size == 1 else SHARD_OP_ROW_TP
                elem_bytes, dim0, dim1 = es, s_tuple[0], 1
            elif slot.suffix == "svh":
                prod = 1
                for d in s_tuple:
                    prod *= d
                if dest_shape != s_tuple or nbytes != prod * es:
                    return None, None, False
                shard_op, elem_bytes, dim0, dim1 = SHARD_OP_FULL, es, 1, 1
            else:
                return None, None, False
        else:
            return None, None, False

        op_bytes = pack_direct_slot_op(
            shard_id=0,
            dst_param_id=slot.param_id,
            file_off=file_off,
            nbytes=nbytes,
            dst_byte_off=dst_byte_off,
            shard_op=shard_op,
            tp_rank=tp_rank,
            tp_size=tp_size,
            elem_bytes=elem_bytes,
            dim0=dim0,
            dim1=dim1,
        )
        return op_bytes, slot.param_name, False

    def scatter_chunk(
        self,
        u8_buf,
        data_base: int,
        w_start: int,
        c_ents: list[tuple[str, str, list[int], int, int]],
        dtype_map: dict[str, object],
    ) -> list[tuple[str, str, list[int], int, int]]:
        """Scatter all eligible EXL3 expert entries in c_ents via C++17; return remaining entries."""
        if not self.active or not c_ents:
            return c_ents
        is_cuda = bool(u8_buf.is_cuda)
        if not is_cuda and not bool(u8_buf.is_pinned()):
            return c_ents

        ops_parts: list[bytes] = []
        chunk_loaded: set[str] = set()
        remaining: list[tuple[str, str, list[int], int, int]] = []
        buf_bytes = int(u8_buf.numel())

        for ent in c_ents:
            name, dt_str, shape, start, end = ent
            nbytes = end - start
            off = (data_base + start) - w_start
            if off < 0 or off + nbytes > buf_bytes:
                remaining.append(ent)
                continue
            op_bytes, mapped_pname, skip = self.plan_entry(
                name, dt_str, shape, off, nbytes, dtype_map
            )
            if skip:
                continue
            if op_bytes is None:
                remaining.append(ent)
            else:
                ops_parts.append(op_bytes)
                if mapped_pname is not None:
                    chunk_loaded.add(mapped_pname)

        if not ops_parts:
            return remaining

        import torch

        ops_blob = b"".join(ops_parts)
        ops_buf = ctypes.create_string_buffer(ops_blob, len(ops_blob))
        bytes_copied = ctypes.c_uint64(0)
        stream = torch.cuda.current_stream(self._device)
        rc = self._scatter_fn(
            ctypes.c_uint64(int(u8_buf.data_ptr())),
            ctypes.c_size_t(buf_bytes),
            ctypes.c_int(1 if is_cuda else 0),
            ctypes.cast(ops_buf, ctypes.c_void_p),
            ctypes.c_uint64(len(ops_parts)),
            self._param_ptrs_c,
            ctypes.c_uint32(self._num_params),
            ctypes.c_void_p(int(stream.cuda_stream)),
            ctypes.byref(bytes_copied),
        )
        if rc != 0:
            self.failed = True
            print(
                f"{LOG_DISARMED} -> direct_loader scatter rc={rc}, falling back to Python",
                flush=True,
            )
            return c_ents

        self.loaded_params.update(chunk_loaded)
        self.total_ops += len(ops_parts)
        self.total_bytes += int(bytes_copied.value)
        return remaining


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def direct_loader_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return enabled(env) and (env.get(ENV_DIRECT_LOADER, "0") or "0") == "1"


def direct_loader_so_name(src: Path = DIRECT_CPP) -> str:
    h = hashlib.sha1(src.read_bytes()).hexdigest()[:12]
    return f"dsv41_direct_loader_{h}.so"


def prebuild_direct_loader(out_dir: Path = DIRECT_PREBUILT_DIR, src: Path = DIRECT_CPP) -> Path:
    """Compile dsv41_direct_loader.cpp -> .so (called at Docker build or on demand)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / direct_loader_so_name(src)
    if so_path.is_file():
        return so_path
    tmp = out_dir / f".{so_path.name}.{os.getpid()}.tmp"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(tmp), "-ldl"],
        check=True,
    )
    os.replace(tmp, so_path)
    return so_path


def load_direct_loader_lib(prebuilt_dir: Path = DIRECT_PREBUILT_DIR) -> ctypes.CDLL | None:
    """Load prebuilt dsv41_direct_loader_<sha>.so (or compile into JIT cache if enabled)."""
    global _DIRECT_LIB, _DIRECT_LIB_TRIED
    if _DIRECT_LIB_TRIED:
        return _DIRECT_LIB
    _DIRECT_LIB_TRIED = True
    if not DIRECT_CPP.is_file():
        return None
    so_name = direct_loader_so_name(DIRECT_CPP)
    candidates = [prebuilt_dir / so_name]
    jit_root = os.environ.get("DSV41_JIT_CACHE_DIR", "").strip()
    if jit_root:
        candidates.append(Path(jit_root) / "direct-loader" / so_name)
    for cand in candidates:
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
                lib.dsv41_direct_loader_abi_version.restype = ctypes.c_int
                if lib.dsv41_direct_loader_abi_version() == 1:
                    _DIRECT_LIB = lib
                    return lib
            except OSError:
                continue
    if jit_root:
        try:
            so_path = prebuild_direct_loader(Path(jit_root) / "direct-loader", DIRECT_CPP)
            lib = ctypes.CDLL(str(so_path))
            lib.dsv41_direct_loader_abi_version.restype = ctypes.c_int
            if lib.dsv41_direct_loader_abi_version() == 1:
                _DIRECT_LIB = lib
                return lib
        except Exception:
            pass
    return None


def pack_direct_slot_op(
    *,
    shard_id: int,
    dst_param_id: int,
    file_off: int,
    nbytes: int,
    dst_byte_off: int,
    shard_op: int,
    tp_rank: int,
    tp_size: int,
    elem_bytes: int,
    dim0: int,
    dim1: int,
) -> bytes:
    return struct.pack(
        DIRECT_OP_FMT,
        shard_id,
        dst_param_id,
        file_off,
        nbytes,
        dst_byte_off,
        shard_op,
        tp_rank,
        tp_size,
        elem_bytes,
        dim0,
        dim1,
    )


def build_expert_lookup(
    expert_mapping: list[tuple[str, str, int, str]],
) -> tuple[dict[str, list[tuple[str, str, int, str]]], list[tuple[str, str, int, str]]]:
    """Index expert_mapping by substring starting at 'experts.' for O(1) dispatch."""
    lookup: dict[str, list[tuple[str, str, int, str]]] = {}
    fallback: list[tuple[str, str, int, str]] = []
    for mapping in expert_mapping:
        _, weight_name, _, _ = mapping
        idx = weight_name.find("experts.")
        if idx >= 0:
            key = weight_name[idx:]
            lookup.setdefault(key, []).append(mapping)
        else:
            fallback.append(mapping)
    return lookup, fallback


def lookup_expert_candidates(
    name: str,
    lookup: dict[str, list[tuple[str, str, int, str]]],
    fallback: list[tuple[str, str, int, str]],
    full_mapping: list[tuple[str, str, int, str]],
) -> list[tuple[str, str, int, str]]:
    """O(1) candidate lookup for '...experts.<id>.<proj>.<suffix>' with safe fallback."""
    pos = name.find("experts.")
    if pos >= 0:
        d1 = name.find(".", pos + 8)
        if d1 >= 0:
            d2 = name.find(".", d1 + 1)
            if d2 >= 0:
                hits = lookup.get(name[pos : d2 + 1])
                if hits is not None:
                    return hits
                hits = lookup.get(name[pos:d2])
                if hits is not None:
                    return hits
            else:
                hits = lookup.get(name[pos:])
                if hits is not None:
                    return hits
    if fallback:
        return fallback
    return full_mapping


def build_strided_exl3_ptrs(layer: Any, n_exp: int) -> dict[str, Any]:
    """Build GPU int64 pointer tables directly from stacked tensor base pointers and strides."""
    import torch

    device = layer.w13_trellis.device
    idx = torch.arange(n_exp, dtype=torch.int64, device=device)

    def _from_w13(tensor: torch.Tensor, sub: int) -> torch.Tensor:
        sub_view = tensor[:, sub]
        if sub_view.stride(0) < 0:
            raise RuntimeError("negative stride(0) unsupported in strided pointer table")
        base = int(sub_view.data_ptr())
        step = int(sub_view.stride(0)) * int(sub_view.element_size())
        if n_exp > 0 and int(tensor[0, sub].data_ptr()) != base:
            raise RuntimeError("w13 base pointer mismatch")
        return idx * step + base

    def _from_w2(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.stride(0) < 0:
            raise RuntimeError("negative stride(0) unsupported in strided pointer table")
        base = int(tensor.data_ptr())
        step = int(tensor.stride(0)) * int(tensor.element_size())
        if n_exp > 0 and int(tensor[0].data_ptr()) != base:
            raise RuntimeError("w2 base pointer mismatch")
        return idx * step + base

    ptrs = {
        "gate_trellis": _from_w13(layer.w13_trellis, 0),
        "gate_suh": _from_w13(layer.w13_suh, 0),
        "gate_svh": _from_w13(layer.w13_svh, 0),
        "up_trellis": _from_w13(layer.w13_trellis, 1),
        "up_suh": _from_w13(layer.w13_suh, 1),
        "up_svh": _from_w13(layer.w13_svh, 1),
        "down_trellis": _from_w2(layer.w2_trellis),
        "down_suh": _from_w2(layer.w2_suh),
        "down_svh": _from_w2(layer.w2_svh),
    }
    ptrs.update(
        {
            "gate_t_ptrs": ptrs["gate_trellis"],
            "gate_suh_ptrs": ptrs["gate_suh"],
            "gate_svh_ptrs": ptrs["gate_svh"],
            "up_t_ptrs": ptrs["up_trellis"],
            "up_suh_ptrs": ptrs["up_suh"],
            "up_svh_ptrs": ptrs["up_svh"],
            "down_t_ptrs": ptrs["down_trellis"],
            "down_suh_ptrs": ptrs["down_suh"],
            "down_svh_ptrs": ptrs["down_svh"],
        }
    )
    return ptrs


class _LazyExl3Inners(collections.abc.Sequence):
    """Lazy Sequence of per-expert EXL3 handles; avoids 46,080 eager LinearEXL3 objects."""

    def __init__(
        self,
        layer: Any,
        n_exp: int,
        make_linear_fn,
        codebook_flags: tuple[bool, bool, bool, bool, bool, bool],
        shared_suh_gpu: Any | None = None,
    ) -> None:
        self._layer = layer
        self._n_exp = n_exp
        self._make_linear = make_linear_fn
        # (gate_mcg, gate_mul1, up_mcg, up_mul1, down_mcg, down_mul1)
        self._flags = codebook_flags
        self._shared_suh_gpu = shared_suh_gpu
        self._shared_suh_cpu: list[bool] | None = None
        self._cache: dict[int, dict[str, Any]] = {}

    def __len__(self) -> int:
        return self._n_exp

    def __bool__(self) -> bool:
        return self._n_exp > 0

    def _shared_suh_for(self, idx: int) -> bool:
        if self._shared_suh_cpu is None and self._shared_suh_gpu is not None:
            self._shared_suh_cpu = [bool(v) for v in self._shared_suh_gpu.tolist()]
        if self._shared_suh_cpu is not None:
            return self._shared_suh_cpu[idx]
        import torch

        return bool(torch.equal(self._layer.w13_suh[idx, 0], self._layer.w13_suh[idx, 1]))

    def _materialize(self, idx: int) -> dict[str, Any]:
        cached = self._cache.get(idx)
        if cached is not None:
            return cached
        lay = self._layer
        g_mcg, g_mul1, u_mcg, u_mul1, d_mcg, d_mul1 = self._flags
        gate = self._make_linear(
            lay.w13_trellis[idx, 0],
            lay.w13_suh[idx, 0],
            lay.w13_svh[idx, 0],
            lay.w13_mcg[idx, 0] if g_mcg else None,
            lay.w13_mul1[idx, 0] if g_mul1 else None,
        )
        up = self._make_linear(
            lay.w13_trellis[idx, 1],
            lay.w13_suh[idx, 1],
            lay.w13_svh[idx, 1],
            lay.w13_mcg[idx, 1] if u_mcg else None,
            lay.w13_mul1[idx, 1] if u_mul1 else None,
        )
        down = self._make_linear(
            lay.w2_trellis[idx],
            lay.w2_suh[idx],
            lay.w2_svh[idx],
            lay.w2_mcg[idx] if d_mcg else None,
            lay.w2_mul1[idx] if d_mul1 else None,
        )
        pack = {
            "gate": gate,
            "up": up,
            "down": down,
            "_exl3_gate_up_shared_suh": self._shared_suh_for(idx),
        }
        self._cache[idx] = pack
        return pack

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._materialize(i) for i in range(*index.indices(self._n_exp))]
        idx = int(index)
        if idx < 0:
            idx += self._n_exp
        if idx < 0 or idx >= self._n_exp:
            raise IndexError(idx)
        return self._materialize(idx)

    def clear_cache(self) -> int:
        n = len(self._cache)
        self._cache.clear()
        return n


def vectorized_codebook_flags(
    w13_mcg: Any,
    w13_mul1: Any,
    w2_mcg: Any,
    w2_mul1: Any,
    check_fn=None,
) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Validate and extract uniform (mcg, mul1) flags across all experts in 1 GPU sync."""
    import torch

    if check_fn is not None:
        check_fn(w13_mcg, w13_mul1, "w13")
        check_fn(w2_mcg, w2_mul1, "w2")

    n_exp = int(w13_mcg.shape[0])
    if n_exp == 0:
        return (True, False, True, False, True, False)

    # Single vectorized consistency check + 6-marker summary transfer (1 sync total).
    if n_exp > 1:
        same = (
            (w13_mcg == w13_mcg[0:1]).all()
            & (w13_mul1 == w13_mul1[0:1]).all()
            & (w2_mcg == w2_mcg[0:1]).all()
            & (w2_mul1 == w2_mul1[0:1]).all()
        )
    else:
        same = torch.tensor(True, device=w13_mcg.device)

    summary = torch.stack(
        [
            same.to(torch.int64),
            (w13_mcg[0, 0].reshape(-1)[0] != 0).to(torch.int64),
            (w13_mul1[0, 0].reshape(-1)[0] != 0).to(torch.int64),
            (w13_mcg[0, 1].reshape(-1)[0] != 0).to(torch.int64),
            (w13_mul1[0, 1].reshape(-1)[0] != 0).to(torch.int64),
            (w2_mcg[0].reshape(-1)[0] != 0).to(torch.int64),
            (w2_mul1[0].reshape(-1)[0] != 0).to(torch.int64),
        ]
    ).tolist()

    if summary[0] == 0:
        raise RuntimeError("EXL3 experts disagree on codebook across layer")
    return tuple(bool(v) for v in summary[1:])


def install_model_load_weights() -> str:
    """Install O(1) expert_mapping lookup in DeepseekV4Model.load_weights."""
    if not enabled():
        return "off"

    import torch
    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor.models.utils import is_pp_missing_parameter
    from vllm.models.deepseek_v4_1.nvidia import model as dsv4_model

    cls = dsv4_model.DeepseekV4Model
    orig_load = cls.load_weights
    if getattr(orig_load, "_dsv41_fast_load", False):
        return "already armed"

    @functools.wraps(orig_load)
    def fast_load_weights(self, weights):
        stacked_params_mapping = (
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        )
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        pp_single = int(get_pp_group().world_size) == 1
        n_head = self.config.num_attention_heads
        n_local_head = n_head // tp_size
        head_rank_start = n_local_head * tp_rank
        head_rank_end = n_local_head * (tp_rank + 1)

        expert_mapping = self.get_expert_mapping()
        exp_lookup, exp_fallback = build_expert_lookup(expert_mapping)

        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not self.use_sequence_parallel
        )
        e8m0_dt = getattr(torch, "float8_e8m0fnu", None)

        scatter = None
        if pp_single and direct_loader_enabled():
            lib = load_direct_loader_lib()
            if lib is not None and int(lib.dsv41_cuda_driver_ready()) == 1:
                try:
                    from vllm_exl3 import exl3 as _exl3_mod

                    cand = DirectExl3ChunkScatter(
                        lib=lib,
                        params_dict=params_dict,
                        expert_mapping=expert_mapping,
                        exp_lookup=exp_lookup,
                        exp_fallback=exp_fallback,
                        resolve_tp_geom=_exl3_mod._resolve_tp_geometry,
                    )
                    if cand.active:
                        scatter = cand
                except Exception as exc:
                    print(
                        f"dsv41: fast weight load DISABLED -> direct_loader init ({exc!r})",
                        flush=True,
                    )

        prev_scatter = getattr(_SCATTER_TLS, "scatter", None)
        if scatter is not None:
            _SCATTER_TLS.scatter = scatter
        try:
            for name, loaded_weight in weights:
                if name.startswith(("vision.", "aligner.", "image_")):
                    dsv4_model.logger.warning_once("Skipping non-text weight: %s", name)
                    continue

                # Hot path (184,320 routed-expert tensors): check ".experts." FIRST + O(1) dict.
                if ".experts." in name:
                    if e8m0_dt is not None and "weight_scale" in name and loaded_weight.dtype == e8m0_dt:
                        loaded_weight = loaded_weight.view(torch.uint8)
                    candidates = lookup_expert_candidates(name, exp_lookup, exp_fallback, expert_mapping)
                    name_mapped = name
                    for param_name, weight_name, expert_id, expert_shard_id in candidates:
                        if weight_name not in name:
                            continue
                        name_mapped = name.replace(weight_name, param_name)
                        if not pp_single and is_pp_missing_parameter(name_mapped, self):
                            continue
                        param = params_dict[name_mapped]
                        success = param.weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            break
                    loaded_params.add(name_mapped)
                    continue

                if pad_shared_expert and ".shared_experts." in name:
                    loaded_weight = self._pad_shared_expert_weight(
                        self.quant_config, name, loaded_weight
                    )

                matched_stacked = False
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in name:
                        continue
                    mapped_name = name.replace(weight_name, param_name)
                    if not pp_single and is_pp_missing_parameter(mapped_name, self):
                        matched_stacked = True
                        break
                    if mapped_name not in params_dict:
                        head, _, leaf = mapped_name.rpartition(".")
                        suffixed = f"{head}.base_layer.{leaf}"
                        if suffixed in params_dict:
                            mapped_name = suffixed
                    param = params_dict[mapped_name]
                    param.weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(mapped_name)
                    matched_stacked = True
                    break
                if matched_stacked:
                    continue

                if "attn_sink" in name:
                    if not pp_single and is_pp_missing_parameter(name, self):
                        continue
                    narrow_weight = loaded_weight[head_rank_start:head_rank_end]
                    n = narrow_weight.shape[0]
                    params_dict[name][:n].copy_(narrow_weight)
                    loaded_params.add(name)
                    continue

                if not pp_single and is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    head, _, leaf = name.rpartition(".")
                    suffixed = f"{head}.base_layer.{leaf}"
                    if suffixed in params_dict:
                        name = suffixed
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)
        finally:
            if scatter is not None:
                _SCATTER_TLS.scatter = prev_scatter
                loaded_params.update(scatter.loaded_params)
                if scatter.total_ops > 0:
                    print(
                        f"dsv41: fast weight load direct C++ scatter done "
                        f"({scatter.total_ops} tensors, {scatter.total_bytes / 1e9:.2f} GB)",
                        flush=True,
                    )

        return loaded_params

    fast_load_weights._dsv41_fast_load = True
    cls.load_weights = fast_load_weights
    return "model.load_weights O(1)"


def install_exl3_fast_load() -> str:
    """Install zero-sync _load_exl3 and lazy/strided process_weights_after_loading."""
    if not enabled():
        return "off"

    import torch
    from vllm_exl3 import exl3 as exl3_mod

    cls = exl3_mod.Exl3MoEMethod
    if getattr(cls._load_exl3, "_dsv41_fast_load", False):
        return "already armed"

    orig_load_exl3 = cls._load_exl3
    orig_process = cls.process_weights_after_loading
    orig_routed_loader = getattr(exl3_mod, "_exl3_routed_experts_loader", None)

    @functools.wraps(orig_load_exl3)
    def fast_load_exl3(
        self,
        param,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str = "w1",
        expert_id: int = 0,
        return_success: bool = False,
    ):
        owner = getattr(param, "_exl3_owner", None)
        if owner is not None:
            local_id = owner._map_global_expert_id_to_local_expert_id(expert_id)
            if local_id == -1:
                return False if return_success else None
            expert_id = local_id

        geom = getattr(owner, "_dsv41_tp_geom", None) if owner is not None else None
        if geom is None:
            geom = exl3_mod._resolve_tp_geometry(owner, param)
            if owner is not None:
                owner._dsv41_tp_geom = geom
        tp_rank, tp_size = geom

        suffix = exl3_mod._suffix_from_mapped_name(weight_name)
        loaded = loaded_weight.detach()
        if not loaded.is_contiguous():
            loaded = loaded.contiguous()

        if suffix in ("mcg", "mul1"):
            if shard_id in ("w1", "w3"):
                dest = param.data[expert_id, 0 if shard_id == "w1" else 1]
            elif shard_id == "w2":
                dest = param.data[expert_id]
            else:
                raise ValueError(f"unknown EXL3 shard_id={shard_id}")
            if loaded.numel():
                src0 = loaded.reshape(-1)[0]
                if src0.is_cuda or src0.is_pinned():
                    dest.copy_(src0, non_blocking=True)
                else:
                    dest.fill_(int(src0.item()))
            else:
                dest.zero_()
            return True if return_success else None

        if shard_id in ("w1", "w3"):
            shard_idx = 0 if shard_id == "w1" else 1
            sharded = exl3_mod.shard_exl3_col(loaded, suffix, tp_rank, tp_size)
            dest = param.data[expert_id, shard_idx]
        elif shard_id == "w2":
            sharded = exl3_mod.shard_exl3_row(loaded, suffix, tp_rank, tp_size)
            dest = param.data[expert_id]
        else:
            raise ValueError(f"unknown EXL3 shard_id={shard_id}")

        if tuple(dest.shape) != tuple(sharded.shape):
            raise RuntimeError(
                f"EXL3 load shape mismatch {weight_name} shard={shard_id} "
                f"expert={expert_id}: dest {tuple(dest.shape)} != "
                f"loaded {tuple(sharded.shape)}"
            )
        dest.copy_(sharded, non_blocking=(sharded.is_cuda or sharded.is_pinned()))
        return True if return_success else None

    @functools.wraps(orig_process)
    def fast_process_weights_after_loading(self, layer) -> None:
        if not hasattr(layer, "w13_trellis"):
            return
        for pname in (
            "w13_trellis",
            "w13_suh",
            "w13_svh",
            "w13_mcg",
            "w13_mul1",
            "w2_trellis",
            "w2_suh",
            "w2_svh",
            "w2_mcg",
            "w2_mul1",
        ):
            getattr(layer, pname)._exl3_owner = layer

        n_exp = int(layer.w13_trellis.shape[0])
        flags = vectorized_codebook_flags(
            layer.w13_mcg,
            layer.w13_mul1,
            layer.w2_mcg,
            layer.w2_mul1,
            check_fn=exl3_mod._check_moe_codebook_markers,
        )
        layer._exl3_codebook_flags = flags

        # Compute gate/up shared_suh mask in ONE vectorized GPU op per layer (0 per-expert syncs).
        shared_suh_gpu = (layer.w13_suh[:, 0] == layer.w13_suh[:, 1]).all(dim=-1)
        inners = _LazyExl3Inners(
            layer=layer,
            n_exp=n_exp,
            make_linear_fn=exl3_mod.make_linear_exl3,
            codebook_flags=flags,
            shared_suh_gpu=shared_suh_gpu,
        )
        layer._exl3_inners = inners

        fused_ok = False
        fused_err = None
        backend = exl3_mod.get_moe_kernel_backend()
        if exl3_mod.fused_moe_enabled() or backend == "native":
            try:
                has_native = backend == "native" and exl3_mod.native_moe_kernel_available()
                has_exllamav3 = exl3_mod._exllamav3_moe_available()
                if has_native or has_exllamav3:
                    layer._exl3_ptrs = build_strided_exl3_ptrs(layer, n_exp)
                    device = layer.w13_trellis.device
                    hidden = int(layer._exl3_hidden_size)
                    intermediate = int(layer._exl3_intermediate_local)
                    try:
                        exllamav3_ext = exl3_mod.load_exllamav3_ext()
                    except Exception:
                        exllamav3_ext = None
                    idx = int(device.index) if device.index is not None else 0
                    if exllamav3_ext is not None and hasattr(exllamav3_ext, "exl3_moe_max_concurrency"):
                        concurrency = max(1, int(exllamav3_ext.exl3_moe_max_concurrency(idx)))
                    else:
                        concurrency = 0
                    lazy_temps = getattr(exl3_mod.build_exl3_fused_state, "_dsv41_lazy_temps", False)
                    if concurrency == 0:
                        layer._exl3_fused_temps = None
                        layer._exl3_fused_concurrency = 0
                    elif lazy_temps:
                        key = (str(device), hidden, intermediate, concurrency)
                        layer._exl3_fused_temps = exl3_mod._FUSED_TEMP_CACHE.get(key)
                        layer._dsv41_temps_key = key
                        layer._exl3_fused_concurrency = concurrency
                    else:
                        key = (str(device), hidden, intermediate, concurrency)
                        temps = exl3_mod._FUSED_TEMP_CACHE.get(key)
                        if temps is None:
                            tr = exl3_mod.TEMP_ROWS_FUSED
                            temps = (
                                torch.empty((concurrency, tr, hidden), dtype=torch.float16, device=device),
                                torch.empty((concurrency, tr, hidden), dtype=torch.float16, device=device),
                                torch.empty((concurrency, tr, intermediate), dtype=torch.float16, device=device),
                                torch.empty((concurrency, tr, intermediate), dtype=torch.float16, device=device),
                            )
                            exl3_mod._FUSED_TEMP_CACHE[key] = temps
                        layer._exl3_fused_temps = temps
                        layer._exl3_fused_concurrency = concurrency
                    layer._exl3_k = int(layer._exl3_bits)
                    layer._exl3_k_d = int(getattr(layer, "_exl3_bits_d", layer._exl3_bits))
                    fused_ok = True
                else:
                    fused_err = "no native or exllamav3 MoE kernel available"
            except Exception as exc:
                print(f"dsv41: fast weight load DISABLED -> stock fused_state ({exc!r})", flush=True)  # LOG_DISARMED
                fused_err = repr(exc)
                layer._exl3_ptrs = None

        if not self._logged and self.bits != self.quant_config.bits:
            exl3_mod.logger.info(
                "EXL3 per-layer K override: layer prefix %s uses bits=%d (base %d)",
                getattr(layer, "layer_name", None) or getattr(layer, "prefix", "?"),
                self.bits,
                self.quant_config.bits,
            )
        if not self._logged:
            if fused_ok:
                exl3_mod.logger.info(
                    "EXL3 MCG trellis engaged for routed experts: bits=%s "
                    "experts_local=%s hidden=%s intermediate_local=%s "
                    "fused_moe=exl3_moe concurrency=%s "
                    "(no BF16 expert reconstruct at load)",
                    self.bits,
                    n_exp,
                    layer._exl3_hidden_size,
                    layer._exl3_intermediate_local,
                    getattr(layer, "_exl3_fused_concurrency", "?"),
                )
            else:
                exl3_mod.logger.info(
                    "EXL3 MCG trellis engaged for routed experts: bits=%s "
                    "experts_local=%s hidden=%s intermediate_local=%s "
                    "fused_moe=python_loop (%s) "
                    "(no BF16 expert reconstruct at load)",
                    self.bits,
                    n_exp,
                    layer._exl3_hidden_size,
                    layer._exl3_intermediate_local,
                    fused_err or "EXL3_FUSED_MOE=0",
                )
            self._logged = True

    if orig_routed_loader is not None:
        @functools.wraps(orig_routed_loader)
        def fast_routed_experts_loader(layer):
            def load_weights(weights):
                try:
                    mapping = layer.get_expert_mapping(include_fused=True)
                except TypeError:
                    mapping = layer.get_expert_mapping()
                exp_lookup, exp_fallback = build_expert_lookup(mapping)
                layer_name = str(getattr(layer, "layer_name", ""))
                prefix_dot = f"{layer_name}." if layer_name else ""
                for expert_name, loaded_weight in weights:
                    qual_name = f"{prefix_dot}{expert_name}" if prefix_dot else expert_name
                    candidates = lookup_expert_candidates(qual_name, exp_lookup, exp_fallback, mapping)
                    for param_name, weight_name, expert_id, shard_id in candidates:
                        if weight_name not in qual_name:
                            continue
                        full_name = qual_name.replace(weight_name, param_name)
                        local_name = full_name.removeprefix(prefix_dot) if prefix_dot else full_name
                        param = getattr(layer, local_name, None)
                        if param is None:
                            if local_name.endswith(("w13_bias", "w2_bias")):
                                break
                            raise AttributeError(
                                f"EXL3 routed experts {layer_name!r} has no parameter "
                                f"{local_name!r} for checkpoint weight {qual_name!r}"
                            )
                        ok = param.weight_loader(
                            param=param,
                            loaded_weight=loaded_weight,
                            weight_name=full_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if ok:
                            yield local_name
                        break

            return load_weights

        exl3_mod._exl3_routed_experts_loader = fast_routed_experts_loader

    fast_load_exl3._dsv41_fast_load = True
    fast_process_weights_after_loading._dsv41_fast_load = True
    cls._load_exl3 = fast_load_exl3
    cls.process_weights_after_loading = fast_process_weights_after_loading
    print("dsv41: fast weight load armed (O(1) dispatch, async mcg/copy, lazy inners + strided ptrs)", flush=True)
    return "exl3 async+lazy"


def _cli(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--prebuild":
        out_dir = Path(argv[2]) if len(argv) >= 3 else DIRECT_PREBUILT_DIR
        so_path = prebuild_direct_loader(out_dir, DIRECT_CPP)
        lib = ctypes.CDLL(str(so_path))
        lib.dsv41_direct_loader_abi_version.restype = ctypes.c_int
        abi = int(lib.dsv41_direct_loader_abi_version())
        if abi != 1:
            raise RuntimeError(f"unexpected dsv41_direct_loader ABI version: {abi}")
        print(f"dsv41: prebuilt {so_path} (abi={abi})", flush=True)
        return 0
    print("Usage: startup_fast_load.py --prebuild [OUT_DIR]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv))
