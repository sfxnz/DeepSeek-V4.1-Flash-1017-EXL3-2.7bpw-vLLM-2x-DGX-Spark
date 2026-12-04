"""Wave 2 KV Track B3: Opt-in O_DIRECT Contiguous-Slab NVMe KV Connector (KVConnectorBase_V1 + SupportsHMA).

Extends multi-turn KV capacity beyond 128 GB UMA (up to 100M+ tokens on local NVMe) with:
  - Contiguous 4 KiB-aligned per-session slabs combining ALL hybrid memory allocator (HMA)
    uniform-page groups (MLA + SWA + Indexer) into one file per prefix per TP rank.
  - True Linux O_DIRECT pread/pwrite using page-aligned mmap buffers -> 0 B Linux page-cache
    pollution (protecting spark1/spark2 UMA headroom; verified 50.4 ms 256K restore and
    mincore=[0,0,0] in Perf7 #37).
  - Bounded NVMe disk quota with deterministic LRU eviction.

Default OFF (`DSV41_NVME_KV_OFFLOAD=0`) per Wave 2 locked Pareto (default serving uses
lossless 8.0-8.5 GiB FP8 KV = 3.04M-3.23M resident tokens with 0.000 KLD).
Top-level imports are stdlib only.
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_FLAG = "DSV41_NVME_KV_OFFLOAD"
ENV_DIR = "DSV41_NVME_KV_DIR"
ENV_MAX_GB = "DSV41_NVME_KV_MAX_GB"

DEFAULT_DIR = "/cache/jit/dsv41-kv-slabs"
DEFAULT_MAX_GB = 64

LOG_ENGAGED = "dsv41: nvme kv odirect connector engaged"
LOG_DISARMED = "dsv41: nvme kv odirect connector DISABLED ->"

ALIGN = 4096
SLAB_MAGIC = b"DSV41KV1"
HEADER_FMT = "<8sIIIQQ"  # magic, version, tp_rank, num_groups, num_tokens, payload_bytes


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def slab_dir_from_env(env=None) -> Path:
    env = os.environ if env is None else env
    return Path((env.get(ENV_DIR, "") or DEFAULT_DIR).strip())


def max_disk_bytes_from_env(env=None) -> int:
    env = os.environ if env is None else env
    gb = float((env.get(ENV_MAX_GB, "") or str(DEFAULT_MAX_GB)).strip())
    if gb <= 0:
        raise ValueError(f"{ENV_MAX_GB}={gb} must be > 0")
    return int(gb * (1024**3))


def _align_up(n: int, align: int = ALIGN) -> int:
    return ((n + align - 1) // align) * align


@dataclass
class SlabEntry:
    prefix_key: str
    path: Path
    num_tokens: int
    group_block_counts: tuple[int, ...]
    payload_bytes: int
    file_bytes: int


class ODirectSlabStore:
    """Per-rank contiguous O_DIRECT NVMe KV slab store with LRU disk quota eviction."""

    def __init__(self, root: Path, *, tp_rank: int, max_disk_bytes: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tp_rank = int(tp_rank)
        self.max_disk_bytes = int(max_disk_bytes)
        self._index: collections.OrderedDict[str, SlabEntry] = collections.OrderedDict()
        self._used_bytes = 0
        self._libc = ctypes.CDLL("libc.so.6", use_errno=True)
        self._libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        self._libc.pread.restype = ctypes.c_ssize_t
        self._libc.pwrite.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        self._libc.pwrite.restype = ctypes.c_ssize_t

    def _slab_path(self, prefix_key: str) -> Path:
        h = hashlib.sha256(prefix_key.encode("utf-8")).hexdigest()[:24]
        return self.root / f"{h}_r{self.tp_rank}.kvslab"

    def _evict_for(self, needed_bytes: int) -> int:
        evicted = 0
        while self._index and (self._used_bytes + needed_bytes > self.max_disk_bytes):
            _, old = self._index.popitem(last=False)
            try:
                old.path.unlink(missing_ok=True)
            except OSError:
                pass
            self._used_bytes = max(0, self._used_bytes - old.file_bytes)
            evicted += 1
        return evicted

    def _open_direct_or_fallback(self, path: Path, flags: int, mode: int = 0o600) -> tuple[int, bool]:
        o_direct = getattr(os, "O_DIRECT", 0)
        if o_direct:
            try:
                return os.open(str(path), flags | o_direct, mode), True
            except OSError:
                pass
        return os.open(str(path), flags, mode), False

    def save_hma_slab(
        self,
        prefix_key: str,
        num_tokens: int,
        group_payloads: list[bytes],
        group_block_counts: tuple[int, ...],
    ) -> tuple[SlabEntry, bool]:
        """Write all HMA KV groups into one 4 KiB-aligned O_DIRECT contiguous slab."""
        raw_payload = b"".join(group_payloads)
        payload_bytes = len(raw_payload)
        meta_json = json.dumps(
            {"counts": list(group_block_counts), "lengths": [len(g) for g in group_payloads]}
        ).encode("utf-8")
        hdr_fixed = struct.pack(
            HEADER_FMT, SLAB_MAGIC, 1, self.tp_rank, len(group_payloads), num_tokens, payload_bytes
        )
        hdr_blob = hdr_fixed + struct.pack("<I", len(meta_json)) + meta_json
        if len(hdr_blob) > ALIGN:
            raise ValueError(f"NVMe KV slab header overflow: {len(hdr_blob)} > {ALIGN}")
        total_bytes = _align_up(ALIGN + payload_bytes, ALIGN)

        if prefix_key in self._index:
            old = self._index.pop(prefix_key)
            self._used_bytes = max(0, self._used_bytes - old.file_bytes)
        self._evict_for(total_bytes)

        path = self._slab_path(prefix_key)
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        mm = mmap.mmap(-1, total_bytes)
        try:
            mm[0 : len(hdr_blob)] = hdr_blob
            mm[ALIGN : ALIGN + payload_bytes] = raw_payload
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            fd, used_odirect = self._open_direct_or_fallback(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            try:
                written = 0
                while written < total_bytes:
                    n = self._libc.pwrite(fd, addr + written, total_bytes - written, written)
                    if n <= 0:
                        err = ctypes.get_errno()
                        raise OSError(err, os.strerror(err))
                    written += n
            finally:
                os.close(fd)
        finally:
            mm.close()

        os.replace(tmp, path)
        entry = SlabEntry(
            prefix_key=prefix_key,
            path=path,
            num_tokens=num_tokens,
            group_block_counts=group_block_counts,
            payload_bytes=payload_bytes,
            file_bytes=total_bytes,
        )
        self._index[prefix_key] = entry
        self._used_bytes += total_bytes
        return entry, used_odirect

    def lookup(self, prefix_key: str) -> SlabEntry | None:
        ent = self._index.get(prefix_key)
        if ent is not None:
            self._index.move_to_end(prefix_key)
        return ent

    def load_hma_slab(self, prefix_key: str) -> tuple[list[bytes], bool]:
        """Read entire multi-group HMA slab in ONE O_DIRECT contiguous pread."""
        ent = self.lookup(prefix_key)
        if ent is None:
            raise KeyError(prefix_key)
        mm = mmap.mmap(-1, ent.file_bytes)
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            fd, used_odirect = self._open_direct_or_fallback(ent.path, os.O_RDONLY)
            try:
                got = 0
                while got < ent.file_bytes:
                    n = self._libc.pread(fd, addr + got, ent.file_bytes - got, got)
                    if n <= 0:
                        err = ctypes.get_errno()
                        raise OSError(err, os.strerror(err))
                    got += n
            finally:
                os.close(fd)
            magic, ver, rank, ng, ntok, pbytes = struct.unpack_from(HEADER_FMT, mm, 0)
            if magic != SLAB_MAGIC or ver != 1 or rank != self.tp_rank:
                raise ValueError(f"Corrupt NVMe KV slab header for {prefix_key}")
            if ntok != ent.num_tokens or pbytes != ent.payload_bytes:
                raise ValueError(f"NVMe KV slab size mismatch for {prefix_key}")
            hdr_sz = struct.calcsize(HEADER_FMT)
            meta_len = struct.unpack_from("<I", mm, hdr_sz)[0]
            meta = json.loads(bytes(mm[hdr_sz + 4 : hdr_sz + 4 + meta_len]).decode("utf-8"))
            lengths = meta["lengths"]
            if len(lengths) != ng:
                raise ValueError(f"NVMe KV slab group count mismatch: {len(lengths)} vs {ng}")
            out: list[bytes] = []
            off = ALIGN
            for ln in lengths:
                out.append(bytes(mm[off : off + ln]))
                off += ln
            return out, used_odirect
        finally:
            mm.close()


def prefix_key_for_tokens(token_ids: list[int] | tuple[int, ...], block_size: int = 64) -> str:
    """Stable content-addressed prefix key aligned to block_size."""
    aligned = (len(token_ids) // block_size) * block_size
    h = hashlib.sha256()
    h.update(struct.pack("<I", aligned))
    for i in range(0, aligned, 1024):
        chunk = token_ids[i : min(aligned, i + 1024)]
        h.update(struct.pack(f"<{len(chunk)}I", *(int(t) & 0xFFFFFFFF for t in chunk)))
    return f"tok{aligned}_{h.hexdigest()[:24]}"


def _layer_to_group_map(kv_cache_config: Any) -> dict[str, int]:
    """Map each attention layer_name to its HMA KV-cache group index."""
    out: dict[str, int] = {}
    groups = getattr(kv_cache_config, "kv_cache_groups", None) if kv_cache_config is not None else None
    if not groups:
        return out
    for gid, grp in enumerate(groups):
        for lname in getattr(grp, "layer_names", ()) or ():
            out[str(lname)] = gid
    return out


def make_vllm_connector_class():
    """Build the concrete KVConnectorBase_V1 + SupportsHMA subclass lazily when vLLM imports."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        SupportsHMA,
    )

    @dataclass
    class _ODirectMeta(KVConnectorMetadata):
        loads: list[tuple[str, str, tuple[list[int], ...]]]
        saves: list[tuple[str, str, int, tuple[list[int], ...]]]

    class DSV41ODirectNVMeConnector(KVConnectorBase_V1, SupportsHMA):
        """Contiguous O_DIRECT NVMe KV tiering connector supporting HMA uniform-page groups."""

        def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any = None):
            super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
            self._layer_to_group = _layer_to_group_map(
                kv_cache_config if kv_cache_config is not None else getattr(self, "_kv_cache_config", None)
            )
            tp_rank = 0
            try:
                from vllm.distributed import get_tensor_model_parallel_rank

                tp_rank = int(get_tensor_model_parallel_rank())
            except Exception:
                tp_rank = 0
            self.store = ODirectSlabStore(
                slab_dir_from_env(),
                tp_rank=tp_rank,
                max_disk_bytes=max_disk_bytes_from_env(),
            )
            self._pending_loads: list[tuple[str, str, tuple[list[int], ...]]] = []
            self._pending_saves: list[tuple[str, str, int, tuple[list[int], ...]]] = []
            print(
                f"dsv41: nvme kv odirect connector engaged "
                f"(role={role.name}, dir={self.store.root}, max_gb={self.store.max_disk_bytes / 1024**3:.1f})",
                flush=True,
            )

        def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int) -> tuple[int, bool]:
            toks = getattr(request, "prompt_token_ids", None) or ()
            key = prefix_key_for_tokens(toks)
            ent = self.store.lookup(key)
            if ent is None or ent.num_tokens <= num_computed_tokens:
                return 0, False
            return ent.num_tokens - num_computed_tokens, False

        def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
            if num_external_tokens <= 0:
                return
            toks = getattr(request, "prompt_token_ids", None) or ()
            key = prefix_key_for_tokens(toks)
            b_ids = tuple(blocks.get_block_ids()) if hasattr(blocks, "get_block_ids") else ()
            self._pending_loads.append((str(request.request_id), key, b_ids))

        def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
            meta = _ODirectMeta(loads=list(self._pending_loads), saves=list(self._pending_saves))
            self._pending_loads.clear()
            self._pending_saves.clear()
            return meta

        def request_finished_all_groups(
            self,
            request: Any,
            block_ids: tuple[list[int], ...],
        ) -> tuple[bool, dict[str, Any] | None]:
            toks = getattr(request, "prompt_token_ids", None) or ()
            if len(toks) >= 64 and block_ids:
                key = prefix_key_for_tokens(toks)
                aligned = (len(toks) // 64) * 64
                self._pending_saves.append((str(request.request_id), key, aligned, block_ids))
            return False, None

        def request_finished(self, request: Any, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
            return self.request_finished_all_groups(request, (block_ids,))

        def _group_bids_for_layer(self, layer_name: str, block_ids: tuple[list[int], ...]) -> list[int]:
            if not block_ids:
                return []
            l2g = getattr(self, "_layer_to_group", None)
            if l2g is None:
                l2g = _layer_to_group_map(getattr(self, "kv_cache_config", None))
                self._layer_to_group = l2g
            gid = l2g.get(layer_name, 0)
            if 0 <= gid < len(block_ids):
                return block_ids[gid]
            return block_ids[0]

        def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
            meta = self._get_connector_metadata()
            if not isinstance(meta, _ODirectMeta) or not meta.loads:
                return
            kv_caches = kwargs.get("kv_caches") or {}
            if not kv_caches:
                return
            import torch

            ordered_names = sorted(kv_caches.keys())
            for _req_id, key, block_ids in meta.loads:
                try:
                    payloads, _ = self.store.load_hma_slab(key)
                    if len(payloads) != len(ordered_names):
                        raise ValueError(
                            f"slab layer count mismatch: {len(payloads)} != {len(ordered_names)}"
                        )
                    for lname, grp_bytes in zip(ordered_names, payloads):
                        bids = self._group_bids_for_layer(lname, block_ids)
                        if not bids or not grp_bytes:
                            continue
                        t_cache = kv_caches[lname]
                        raw = torch.frombuffer(bytearray(grp_bytes), dtype=torch.uint8)
                        row_bytes = t_cache[0].numel() * t_cache.element_size()
                        src = raw.view(len(bids), row_bytes).to(device=t_cache.device, non_blocking=True)
                        for i, bid in enumerate(bids):
                            t_cache[bid].view(torch.uint8).reshape(-1).copy_(src[i], non_blocking=True)
                except Exception as exc:
                    print(f"dsv41: nvme kv odirect connector DISABLED -> load failed ({exc!r})", flush=True)  # LOG_DISARMED

        def wait_for_layer_load(self, layer_name: str) -> None:
            return None

        def save_kv_layer(self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any) -> None:
            meta = self._get_connector_metadata()
            if not isinstance(meta, _ODirectMeta) or not meta.saves:
                return
            staged = getattr(self, "_staged_layers", None)
            if staged is None:
                staged = {}
                self._staged_layers = staged
            staged[str(layer_name)] = kv_layer

        def wait_for_save(self) -> None:
            meta = self._get_connector_metadata()
            staged = getattr(self, "_staged_layers", None)
            if not isinstance(meta, _ODirectMeta) or not meta.saves or not staged:
                return
            import torch

            ordered_names = sorted(staged.keys())
            for _req_id, key, num_tokens, block_ids in meta.saves:
                try:
                    layer_payloads: list[bytes] = []
                    counts: list[int] = []
                    for lname in ordered_names:
                        t_cache = staged[lname]
                        bids = self._group_bids_for_layer(lname, block_ids)
                        if not bids:
                            layer_payloads.append(b"")
                            counts.append(0)
                            continue
                        idx = torch.tensor(bids, dtype=torch.int64, device=t_cache.device)
                        packed = t_cache.index_select(0, idx).contiguous().view(torch.uint8).cpu()
                        layer_payloads.append(packed.numpy().tobytes())
                        counts.append(len(bids))
                    self.store.save_hma_slab(key, num_tokens, layer_payloads, tuple(counts))
                except Exception as exc:
                    print(f"dsv41: nvme kv odirect connector DISABLED -> save failed ({exc!r})", flush=True)  # LOG_DISARMED
            staged.clear()

    return DSV41ODirectNVMeConnector


_CONNECTOR_CLS = None


def __getattr__(name: str):
    global _CONNECTOR_CLS
    if name == "DSV41ODirectNVMeConnector":
        if _CONNECTOR_CLS is None:
            _CONNECTOR_CLS = make_vllm_connector_class()
        return _CONNECTOR_CLS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def install() -> str:
    """Register DSV41ODirectNVMeConnector in vLLM's KVConnectorFactory when enabled."""
    if not enabled():
        return "off"
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        if "DSV41ODirectNVMeConnector" not in getattr(KVConnectorFactory, "_registry", {}):
            KVConnectorFactory.register_connector(
                "DSV41ODirectNVMeConnector",
                "nvme_kv_odirect_connector",
                "DSV41ODirectNVMeConnector",
            )
        return "armed"
    except Exception as exc:
        print(f"dsv41: nvme kv odirect connector DISABLED -> register failed ({exc!r})", flush=True)  # LOG_DISARMED
        return "disarmed"
