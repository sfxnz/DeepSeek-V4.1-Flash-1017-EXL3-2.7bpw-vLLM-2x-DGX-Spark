"""Track B2a: Rank-0-only resident Vision encoder + RoCE embedding broadcast.

Under MM_ENCODER_TP_MODE=data, stock vLLM loads all 925.58 MiB (0.904 GiB) of
DeepseekV4ViT + DeepseekV4Aligner onto BOTH TP ranks, eating directly into bottleneck
spark2's UMA headroom (3.85 GiB soak min).

With DSV41_VISION_RANK0_ONLY=1 (TP world_size > 1, vision enabled):
  1. Rank 0 (spark1): keeps full DeepseekV4ViT + DeepseekV4Aligner (disable_tp=True
     under MM_ENCODER_TP_MODE=data) and sets self.use_data_parallel = False so ALL
     images execute locally on rank 0 with zero internal ViT TP collectives.
  2. Rank 1 (spark2): stubs DeepseekV4ViT and DeepseekV4Aligner during __init__
     (0 bytes allocated!), skips shard-1 pure-vision local NVMe read in odirect_loader,
     and filters vision.*/aligner.* keys in load_weights.
  3. embed_multimodal: rank 0 runs Vision + Aligner + _build_image_span locally and
     broadcasts the compact [N_img_tok, 5120] BF16 embeddings (<10 MiB, <0.5 ms over
     ConnectX-7 RoCE via tp_group.broadcast_object + tp_group.broadcast) to rank 1.

Zero runtime UMA burst during 4x256K soak, zero image TTFT penalty, bit-exact vision=Red,
and -925.55 MiB (-0.904 GiB) CUDA weights immediately reclaimed on bottleneck spark2.

Env: DSV41_VISION_RANK0_ONLY=1 (default on in run.sh; 0 = stock).
"""
from __future__ import annotations

import ctypes
import functools
import gc
import json
import mmap
import os
import struct
import time
from pathlib import Path
from typing import Any

ENV_FLAG = "DSV41_VISION_RANK0_ONLY"
ENV_LAZY_FLAG = "DSV41_VISION_LAZY_LOAD"
LOG_ENGAGED = "dsv41: vision rank0-only"
LOG_DISARMED = "dsv41: vision rank0-only DISABLED"

VISION_SKIP_PREFIXES = ("vision.", "aligner.")
_LAZY_VISION_SHARDS: list[str] = []
_ALIGN = 4096
_ODIR_WIN = 32 * 1024 * 1024


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    if (env.get("LANGUAGE_MODEL_ONLY", "0") or "0") == "1":
        return False
    # Rank-0-only Vision requires unsharded ViT weights (MM_ENCODER_TP_MODE=data -> disable_tp=True).
    if (env.get("MM_ENCODER_TP_MODE", "data") or "data") != "data":
        return False
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def lazy_enabled(env=None) -> bool:
    """Wave 2: also avoid holding 925.55 MiB Vision+Aligner resident on rank 0 (spark1) at boot."""
    env = os.environ if env is None else env
    if not enabled(env):
        return False
    return (env.get(ENV_LAZY_FLAG, "0") or "0") == "1"


def is_pure_vision_shard(path: str) -> bool:
    """Return True iff every tensor in safetensors shard starts with vision./aligner."""
    try:
        with open(path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
    except Exception:
        return False
    keys = [k for k in hdr.keys() if k != "__metadata__"]
    return bool(keys) and all(k.startswith(VISION_SKIP_PREFIXES) for k in keys)


def should_skip_local_shard(path: str) -> bool:
    """Called by odirect_loader on rem_files (after _coload_agree) to skip pure vision shard.

    - With DSV41_VISION_RANK0_ONLY=1 alone: skips on rank > 0 (spark2).
    - With DSV41_VISION_LAZY_LOAD=1 as well: skips on BOTH rank 0 and rank > 0 at boot
      (reclaiming 925.55 MiB on BOTH spark1 and spark2), recording shard path for on-demand O_DIRECT.
    """
    if not enabled():
        return False
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        if int(get_tensor_model_parallel_world_size()) <= 1:
            return False
        tp_rank = int(get_tensor_model_parallel_rank())
    except Exception:
        return False
    if not is_pure_vision_shard(path):
        return False
    if tp_rank == 0:
        if lazy_enabled():
            if path not in _LAZY_VISION_SHARDS:
                _LAZY_VISION_SHARDS.append(path)
            return True
        return False
    return True


def resolve_vision_shards(model_dir: str | Path | None = None) -> list[str]:
    """Return shard paths containing vision.*/aligner.* weights (cached from boot or scanned)."""
    if _LAZY_VISION_SHARDS:
        return list(_LAZY_VISION_SHARDS)
    if not model_dir:
        return []
    mdir = Path(model_dir)
    if not mdir.is_dir():
        return []
    found: list[str] = []
    for p in sorted(mdir.glob("*.safetensors")):
        try:
            with open(p, "rb") as fh:
                hdr_len = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hdr_len))
            if any(k.startswith(VISION_SKIP_PREFIXES) for k in hdr.keys() if k != "__metadata__"):
                found.append(str(p))
        except Exception:
            continue
    return found


def iter_vision_weights_odirect(shard_paths: list[str]):
    """Stream vision.*/aligner.* tensors via O_DIRECT (0 B page cache), falling back to safe_open."""
    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", torch.uint8),
        "U8": torch.uint8,
        "I32": torch.int32,
        "I64": torch.int64,
    }
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
    libc.pread.restype = ctypes.c_ssize_t
    o_direct = getattr(os, "O_DIRECT", 0)

    for st_path in shard_paths:
        used_odirect = False
        if o_direct:
            try:
                with open(st_path, "rb") as fh:
                    hdr_len = struct.unpack("<Q", fh.read(8))[0]
                    hdr = json.loads(fh.read(hdr_len))
                data_base = 8 + hdr_len
                entries = []
                for name, meta in hdr.items():
                    if name == "__metadata__" or not name.startswith(VISION_SKIP_PREFIXES):
                        continue
                    dt_str = meta["dtype"]
                    if dt_str not in dtype_map:
                        raise ValueError(f"unsupported dtype {dt_str}")
                    s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                    entries.append((s, e, name, dtype_map[dt_str], list(meta["shape"])))
                entries.sort(key=lambda x: x[0])
                if not entries:
                    continue
                fd = os.open(st_path, os.O_RDONLY | o_direct)
                try:
                    file_size = os.fstat(fd).st_size
                    # Read shard in 32 MiB aligned O_DIRECT chunks and yield exact tensor clones.
                    buf = mmap.mmap(-1, _ODIR_WIN)
                    try:
                        buf_addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
                        idx = 0
                        while idx < len(entries):
                            s0, e0, _, _, _ = entries[idx]
                            w_start = ((data_base + s0) // _ALIGN) * _ALIGN
                            w_end = ((data_base + e0 + _ALIGN - 1) // _ALIGN) * _ALIGN
                            batch = [entries[idx]]
                            idx += 1
                            while idx < len(entries):
                                _, en, _, _, _ = entries[idx]
                                cand_end = ((data_base + en + _ALIGN - 1) // _ALIGN) * _ALIGN
                                if cand_end - w_start <= _ODIR_WIN:
                                    w_end = max(w_end, cand_end)
                                    batch.append(entries[idx])
                                    idx += 1
                                else:
                                    break
                            need = w_end - w_start
                            if need > _ODIR_WIN:
                                big_sz = ((need + _ALIGN - 1) // _ALIGN) * _ALIGN
                                big_mm = mmap.mmap(-1, big_sz)
                                try:
                                    b_addr = ctypes.addressof(ctypes.c_char.from_buffer(big_mm))
                                    got = 0
                                    want = min(need, file_size - w_start)
                                    while got < want:
                                        r = libc.pread(fd, b_addr + got, big_sz - got, w_start + got)
                                        if r <= 0:
                                            raise OSError(ctypes.get_errno(), "O_DIRECT pread failed")
                                        got += r
                                    for s, e, name, dt, shape in batch:
                                        off = (data_base + s) - w_start
                                        t = torch.frombuffer(big_mm, dtype=torch.uint8, count=e - s, offset=off).view(dt).reshape(shape).clone()
                                        yield name, t
                                finally:
                                    big_mm.close()
                            else:
                                got = 0
                                want = min(need, file_size - w_start)
                                while got < want:
                                    r = libc.pread(fd, buf_addr + got, need - got, w_start + got)
                                    if r <= 0:
                                        raise OSError(ctypes.get_errno(), "O_DIRECT pread failed")
                                    got += r
                                for s, e, name, dt, shape in batch:
                                    off = (data_base + s) - w_start
                                    t = torch.frombuffer(buf, dtype=torch.uint8, count=e - s, offset=off).view(dt).reshape(shape).clone()
                                    yield name, t
                        used_odirect = True
                    finally:
                        buf.close()
                finally:
                    os.close(fd)
            except Exception:
                used_odirect = False
        if not used_odirect:
            from safetensors import safe_open

            with safe_open(st_path, framework="pt") as sf:
                for name in sf.keys():
                    if name.startswith(VISION_SKIP_PREFIXES):
                        yield name, sf.get_tensor(name)


def _dtype_from_name(name: str):
    import torch

    attr = name.removeprefix("torch.")
    dt = getattr(torch, attr, None)
    if dt is None:
        raise ValueError(f"Unknown torch dtype name in vision broadcast: {name!r}")
    return dt


def broadcast_embeddings_from_rank0(
    embeds: Any | None,
    tp_group: Any,
    device: Any,
) -> tuple[Any, ...]:
    """Broadcast a tuple/list of multimodal embedding tensors from TP rank 0 to all TP ranks."""
    import torch

    is_rank0 = int(tp_group.rank_in_group) == 0
    if is_rank0:
        if embeds is None:
            items: list[torch.Tensor] = []
        elif isinstance(embeds, torch.Tensor):
            items = [embeds]
        else:
            items = list(embeds)
        meta = [(tuple(int(d) for d in t.shape), str(t.dtype)) for t in items]
        tp_group.broadcast_object(meta, src=0)
        if not items:
            return tuple()
        # Pack into one contiguous uint8 byte buffer for a single RoCE broadcast regardless of dtype.
        byte_chunks = [t.contiguous().reshape(-1).view(torch.uint8) for t in items]
        flat = torch.cat(byte_chunks, dim=0) if len(byte_chunks) > 1 else byte_chunks[0]
        if not flat.is_cuda and device is not None:
            flat = flat.to(device=device)
        tp_group.broadcast(flat, src=0)
        return tuple(items)

    meta = tp_group.broadcast_object(None, src=0)
    if not meta:
        return tuple()
    total_bytes = 0
    specs = []
    for shape, dt_name in meta:
        dt = _dtype_from_name(dt_name)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * dt.itemsize
        specs.append((shape, dt, total_bytes, total_bytes + nbytes))
        total_bytes += nbytes

    flat = torch.empty(total_bytes, dtype=torch.uint8, device=device)
    tp_group.broadcast(flat, src=0)
    out = []
    for shape, dt, start, end in specs:
        chunk = flat[start:end].clone().view(dt).reshape(shape)
        out.append(chunk)
    return tuple(out)


def install() -> str:
    """Patch DeepseekV41ForCausalLM for rank-0-only resident Vision + RoCE broadcast."""
    if not enabled():
        return "off"

    import torch.nn as nn
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )
    from vllm.models.deepseek_v4_1.nvidia import vl_model

    cls = vl_model.DeepseekV41ForCausalLM
    if getattr(cls.__init__, "_dsv41_vision_rank0", False):
        return "already armed"

    orig_init = cls.__init__
    orig_embed_mm = cls.embed_multimodal
    orig_load_weights = cls.load_weights

    class _EmptyVisionStub(nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, *args, **kwargs):
            raise RuntimeError("Rank > 0 Vision stub called directly; embeddings must come from rank 0 broadcast")

    @functools.wraps(orig_init)
    def wrapped_init(self, *args, **kwargs) -> None:
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
        if tp_size <= 1:
            return orig_init(self, *args, **kwargs)

        # Verify ViT is configured with disable_tp=True (MM_ENCODER_TP_MODE=data) before stubbing rank > 0.
        vllm_cfg = kwargs.get("vllm_config")
        hf_cfg = getattr(getattr(vllm_cfg, "model_config", None), "hf_config", None)
        vit_dp = True
        if hf_cfg is not None and hasattr(vl_model, "is_vit_use_data_parallel"):
            try:
                vit_dp = bool(vl_model.is_vit_use_data_parallel(hf_cfg.vision_n_heads))
            except Exception:
                vit_dp = False
        if not vit_dp:
            print("dsv41: vision rank0-only DISABLED -> ViT not in data-parallel unsharded mode", flush=True)  # LOG_DISARMED
            return orig_init(self, *args, **kwargs)

        if tp_rank == 0:
            if lazy_enabled():
                # Wave 2: stub Vision+Aligner at boot on rank 0 (spark1) too (-925.55 MiB reclaimed!).
                # image_start/image_end/image_newline (60 KiB) stay resident; Vision+Aligner stream
                # on-demand from model-00001 via O_DIRECT (~80 ms) and free immediately after encoding.
                orig_vit = vl_model.DeepseekV4ViT
                orig_aligner = vl_model.DeepseekV4Aligner
                vl_model.DeepseekV4ViT = _EmptyVisionStub
                vl_model.DeepseekV4Aligner = _EmptyVisionStub
                try:
                    orig_init(self, *args, **kwargs)
                finally:
                    vl_model.DeepseekV4ViT = orig_vit
                    vl_model.DeepseekV4Aligner = orig_aligner
                self.use_data_parallel = False
                self._dsv41_vision_rank0_mode = "lazy_owner"
                mcfg = getattr(vllm_cfg, "model_config", None)
                self._dsv41_vision_lazy_ctx = {
                    "vllm_config": vllm_cfg,
                    "hf_config": hf_cfg,
                    "dtype": getattr(mcfg, "dtype", None),
                    "model_dir": str(getattr(mcfg, "model", "") or ""),
                    "vit_cls": orig_vit,
                    "aligner_cls": orig_aligner,
                }
                print(
                    "dsv41: vision rank0-only: rank 0 lazy on-demand Vision+Aligner "
                    "(-925.55 MiB CUDA weights reclaimed at boot)",
                    flush=True,
                )
                return
            orig_init(self, *args, **kwargs)
            # Keep Vision layers with disable_tp=True (from MM_ENCODER_TP_MODE=data),
            # but run all images locally on rank 0 without data-parallel split/all_gather.
            self.use_data_parallel = False
            self._dsv41_vision_rank0_mode = "owner"
            print("dsv41: vision rank0-only: rank 0 owns full Vision+Aligner (local encode + RoCE broadcast)", flush=True)
            return

        # Rank > 0 (spark2): stub DeepseekV4ViT & DeepseekV4Aligner before allocation -> 0 B Vision CUDA alloc.
        orig_vit = vl_model.DeepseekV4ViT
        orig_aligner = vl_model.DeepseekV4Aligner
        vl_model.DeepseekV4ViT = _EmptyVisionStub
        vl_model.DeepseekV4Aligner = _EmptyVisionStub
        try:
            orig_init(self, *args, **kwargs)
        finally:
            vl_model.DeepseekV4ViT = orig_vit
            vl_model.DeepseekV4Aligner = orig_aligner
        self.use_data_parallel = False
        self._dsv41_vision_rank0_mode = "follower"
        print(
            f"dsv41: vision rank0-only: rank {tp_rank} stubbed Vision+Aligner (-925.55 MiB CUDA weights reclaimed)",
            flush=True,
        )

    @functools.wraps(orig_load_weights)
    def wrapped_load_weights(self, weights):
        if getattr(self, "_dsv41_vision_rank0_mode", None) in ("follower", "lazy_owner"):
            def _filtered(it):
                for name, tensor in it:
                    if name.startswith(VISION_SKIP_PREFIXES):
                        continue
                    yield name, tensor

            return orig_load_weights(self, _filtered(weights))
        return orig_load_weights(self, weights)

    @functools.wraps(orig_embed_mm)
    def wrapped_embed_multimodal(self, **kwargs):
        mode = getattr(self, "_dsv41_vision_rank0_mode", None)
        if mode is None:
            return orig_embed_mm(self, **kwargs)

        tp_group = get_tp_group()
        # Resolve target CUDA device from language_model parameters (always present on all ranks).
        try:
            dev = next(self.language_model.parameters()).device
        except StopIteration:
            dev = None

        if mode == "owner":
            embeds = orig_embed_mm(self, **kwargs)
            out = broadcast_embeddings_from_rank0(embeds, tp_group, dev)
            return list(out) if not out else out

        if mode == "lazy_owner":
            image_input = self._parse_and_validate_image_input(**kwargs)
            if image_input is None:
                out = broadcast_embeddings_from_rank0((), tp_group, dev)
                return list(out) if not out else out

            import torch
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.models.utils import AutoWeightsLoader

            ctx = self._dsv41_vision_lazy_ctx
            shards = resolve_vision_shards(ctx.get("model_dir"))
            if not shards:
                raise RuntimeError(
                    f"dsv41: vision rank0-only lazy load could not find vision shards under {ctx.get('model_dir')!r}"
                )

            t0 = time.perf_counter()
            orig_stub_vit = self.vision
            orig_stub_aligner = self.aligner
            tmp_vit = None
            tmp_aligner = None
            holder = None
            try:
                vllm_cfg = ctx.get("vllm_config")
                hf_cfg = ctx.get("hf_config") or self.config
                dtype = ctx.get("dtype") or torch.bfloat16
                with torch.no_grad():
                    if vllm_cfg is not None:
                        with set_current_vllm_config(vllm_cfg):
                            tmp_vit = ctx["vit_cls"](hf_cfg)
                            tmp_aligner = ctx["aligner_cls"](hf_cfg)
                    else:
                        tmp_vit = ctx["vit_cls"](hf_cfg)
                        tmp_aligner = ctx["aligner_cls"](hf_cfg)
                    tmp_vit.to(device=dev, dtype=dtype).eval()
                    tmp_aligner.to(device=dev, dtype=dtype).eval()

                    holder = nn.Module()
                    holder.vision = tmp_vit
                    holder.aligner = tmp_aligner
                    raw_iter = iter_vision_weights_odirect(shards)
                    mapper = getattr(self, "hf_to_vllm_mapper", None)
                    mapped_iter = mapper.apply(raw_iter) if mapper is not None else raw_iter
                    AutoWeightsLoader(holder).load_weights(mapped_iter)

                    self.vision = tmp_vit
                    self.aligner = tmp_aligner
                    embeds = self._process_image_input(image_input)
                    out = broadcast_embeddings_from_rank0(embeds, tp_group, dev)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    print(
                        f"dsv41: vision rank0-only lazy encode done in {dt_ms:.1f} ms "
                        f"(O_DIRECT stream + encode + RoCE broadcast; freeing 925.55 MiB)",
                        flush=True,
                    )
                    return list(out) if not out else out
            finally:
                self.vision = orig_stub_vit
                self.aligner = orig_stub_aligner
                del tmp_vit, tmp_aligner, holder
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Follower rank: do not invoke stubbed Vision/Aligner; receive exact BF16 embeddings over RoCE.
        out = broadcast_embeddings_from_rank0(None, tp_group, dev)
        return list(out) if not out else out

    wrapped_init._dsv41_vision_rank0 = True
    wrapped_load_weights._dsv41_vision_rank0 = True
    wrapped_embed_multimodal._dsv41_vision_rank0 = True
    cls.__init__ = wrapped_init
    cls.load_weights = wrapped_load_weights
    cls.embed_multimodal = wrapped_embed_multimodal
    return "armed"
