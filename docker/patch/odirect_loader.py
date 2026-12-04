"""O_DIRECT double-buffered safetensors shard loader + DSpark/target shard index filtering.

Eliminates Linux buffered-I/O page-cache contention (648 MB/s + 5.5 GiB swap-out on spark1)
by reading non-Engram shards sequentially via O_DIRECT pread(2) into two reusable 128 MiB
page-aligned anonymous mmap buffers (256 MiB fixed UMA footprint, 0 bytes Linux page cache),
overlapped with GPU weight copies on a 1-thread I/O worker.

Also filters safetensors shards via model.safetensors.index.json:
- DSparkDeepseekV4ForCausalLM opens only shards containing `mtp.*` (3 of 48 shards, ~-22 s).
- DeepseekV41ForCausalLM skips shards containing ONLY `mtp.*` (dropped by vl_model mapper).

Engram shards (containing `.engram.embed.weight` / `.engram.embed.scale`) and shards with
single tensors > 128 MiB (e.g. embed.weight 1.32 GB, lm_head.weight 341 MB) or unsupported
filesystems fall back transparently to stock safe_open.

Env: DSV41_ODIRECT_LOAD=1 (default on in run.sh; 0 = stock iterator).
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import functools
import gc
import hashlib
import json
import mmap
import os
import struct
import threading
import time
from pathlib import Path

ENV_FLAG = "DSV41_ODIRECT_LOAD"
ENV_COLOAD = "DSV41_ODIRECT_COLOAD"
LOG_ENGAGED = "dsv41: odirect weight loader armed"
LOG_COLOAD = "dsv41: odirect 2-node RoCE co-load"
LOG_DISARMED = "dsv41: odirect weight loader DISABLED"

ALIGN = 4096
WIN_SIZE = 128 * 1024 * 1024  # 128 MiB per buffer x 2 = 256 MiB fixed UMA footprint (covers 75 MiB main_proj)
ENGRAM_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")
STREAMED_PREFIXES = ("layers.", "embed.", "norm.", "lm_head.", "head.", "hc_head", "mtp.")

_TLS = threading.local()
_LIBC = None
_LOGGED_FILTER: set[str] = set()


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def coload_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_COLOAD, "0") or "0") == "1"


def _get_libc():
    global _LIBC
    if _LIBC is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        libc.pread.restype = ctypes.c_ssize_t
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
        _LIBC = libc
    return _LIBC


def _trim_heap() -> None:
    gc.collect()
    libc = _get_libc()
    if hasattr(libc, "malloc_trim"):
        try:
            libc.malloc_trim(0)
        except Exception:
            pass


def _dtype_map() -> dict[str, object]:
    import torch

    m: dict[str, object] = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }
    for key, attr in (
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
        ("F8_E8M0", "float8_e8m0fnu"),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            m[key] = dt
    return m


def parse_safetensors_header(path: str) -> tuple[int, bool, list[tuple[str, str, list[int], int, int]]]:
    """Return (data_base, has_engram, [(name, dtype_str, shape, start, end), ...]) sorted by start."""
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len))
    data_base = 8 + hdr_len
    has_engram = False
    entries: list[tuple[str, str, list[int], int, int]] = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if k.endswith(ENGRAM_SUFFIXES):
            has_engram = True
        off = v["data_offsets"]
        entries.append((k, v["dtype"], list(v["shape"]), int(off[0]), int(off[1])))
    entries.sort(key=lambda x: x[3])
    return data_base, has_engram, entries


def filter_shards_for_model(hf_folder: str, hf_weights_files: list[str], model) -> list[str]:
    """Filter safetensors shards via model.safetensors.index.json for DSpark or VL target."""
    if model is None or len(hf_weights_files) <= 1:
        return hf_weights_files
    cls_name = type(model).__name__
    if cls_name not in ("DSparkDeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"):
        return hf_weights_files
    index_path = Path(hf_folder) / "model.safetensors.index.json"
    if not index_path.is_file():
        return hf_weights_files
    try:
        wm = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(wm, dict) or not wm:
            return hf_weights_files
    except Exception:
        return hf_weights_files

    by_shard: dict[str, list[str]] = {}
    for k, shard in wm.items():
        by_shard.setdefault(shard, []).append(k)

    if cls_name == "DSparkDeepseekV4ForCausalLM":
        keep = {s for s, keys in by_shard.items() if any(k.startswith("mtp.") for k in keys)}
    else:
        # DeepseekV41ForCausalLM drops all mtp.* via hf_to_vllm_mapper ("mtp.": None).
        keep = {s for s, keys in by_shard.items() if any(not k.startswith("mtp.") for k in keys)}

    if not keep:
        return hf_weights_files
    filtered = [p for p in hf_weights_files if os.path.basename(p) in keep]
    if not filtered or len(filtered) == len(hf_weights_files):
        return hf_weights_files
    if cls_name not in _LOGGED_FILTER:
        _LOGGED_FILTER.add(cls_name)
        print(
            f"dsv41: shard filter ({cls_name}): {len(filtered)} of {len(hf_weights_files)} shards",
            flush=True,
        )
    return filtered


class _ODirectUnsupported(Exception):
    pass


def _pread_all(fd: int, buf_addr: int, count: int, offset: int, file_size: int) -> int:
    """Read up to `count` bytes (4096-aligned for O_DIRECT) at `offset` into `buf_addr`."""
    libc = _get_libc()
    want = min(count, max(0, file_size - offset))
    done = 0
    while done < want:
        # Keep remaining count 4096-aligned for O_DIRECT; kernel clamps at EOF.
        rem_aligned = ((count - done + ALIGN - 1) // ALIGN) * ALIGN
        n = libc.pread(fd, ctypes.c_void_p(buf_addr + done), ctypes.c_size_t(rem_aligned), ctypes.c_longlong(offset + done))
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            break
        done += n
    return done


def _plan_chunks(
    data_base: int,
    entries: list[tuple[str, str, list[int], int, int]],
    file_size: int,
    win_size: int = WIN_SIZE,
) -> list[tuple[int, int, list[tuple[str, str, list[int], int, int]]]]:
    """Group sorted entries into sequential 4096-aligned read windows <= win_size.

    Single tensors larger than win_size (e.g. embed.weight 1.32 GB, lm_head.weight 662 MB)
    get their own dedicated O_DIRECT chunk instead of falling back to buffered safe_open.
    """
    chunks: list[tuple[int, int, list[tuple[str, str, list[int], int, int]]]] = []
    cur: list[tuple[str, str, list[int], int, int]] = []
    win_start = 0
    win_end = 0
    eof_aligned = ((file_size + ALIGN - 1) // ALIGN) * ALIGN
    for ent in entries:
        f_start = data_base + ent[3]
        f_end = data_base + ent[4]
        t_start_al = (f_start // ALIGN) * ALIGN
        t_end_al = min(((f_end + ALIGN - 1) // ALIGN) * ALIGN, eof_aligned)
        if t_end_al - t_start_al > win_size:
            if cur:
                chunks.append((win_start, win_end, cur))
                cur = []
            chunks.append((t_start_al, t_end_al, [ent]))
            continue
        if not cur:
            win_start, win_end = t_start_al, t_end_al
            cur.append(ent)
        elif t_end_al - win_start <= win_size:
            win_end = max(win_end, t_end_al)
            cur.append(ent)
        else:
            chunks.append((win_start, win_end, cur))
            win_start, win_end = t_start_al, t_end_al
            cur = [ent]
    if cur:
        chunks.append((win_start, win_end, cur))
    return chunks


def iter_shard_odirect(
    st_file: str,
    bufs: list[mmap.mmap],
    buf_addrs: list[int],
    pool: concurrent.futures.ThreadPoolExecutor,
    *,
    engram_disk: bool,
    should_skip,
    local_expert_ids,
    dtype_map: dict[str, object],
    win_size: int = WIN_SIZE,
):
    """Yield (name, torch.Tensor) from one safetensors shard via double-buffered O_DIRECT."""
    data_base, _has_engram, entries = parse_safetensors_header(st_file)

    import torch

    filtered = []
    for ent in entries:
        name, dt_str = ent[0], ent[1]
        if should_skip(name, local_expert_ids):
            continue
        if engram_disk and name.endswith(ENGRAM_SUFFIXES):
            continue
        if dt_str not in dtype_map:
            raise _ODirectUnsupported(f"unsupported dtype {dt_str}")
        filtered.append(ent)

    if not filtered:
        return

    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct:
        raise _ODirectUnsupported("O_DIRECT unavailable")

    try:
        fd = os.open(st_file, os.O_RDONLY | o_direct)
    except OSError as exc:
        raise _ODirectUnsupported(f"open O_DIRECT failed: {exc}") from exc

    try:
        file_size = os.fstat(fd).st_size
        chunks = _plan_chunks(data_base, filtered, file_size, win_size=win_size)
        if not chunks:
            return

        def _read_chunk(slot: int, w_start: int, w_end: int) -> int:
            return _pread_all(fd, buf_addrs[slot], w_end - w_start, w_start, file_size)

        def _is_big(w_start: int, w_end: int) -> bool:
            return (w_end - w_start) > win_size

        def _read_big(w_start: int, w_end: int) -> mmap.mmap:
            sz = ((w_end - w_start + ALIGN - 1) // ALIGN) * ALIGN
            bm = mmap.mmap(-1, sz)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(bm))
            _pread_all(fd, addr, w_end - w_start, w_start, file_size)
            return bm

        # Read chunk 0 synchronously first so EINVAL (unsupported FS) triggers clean fallback
        # before any tensor is yielded from this shard.
        w0_start, w0_end, _ = chunks[0]
        cur_big: mmap.mmap | None = None
        try:
            if _is_big(w0_start, w0_end):
                cur_big = _read_big(w0_start, w0_end)
            else:
                _read_chunk(0, w0_start, w0_end)
        except OSError as exc:
            if cur_big is not None:
                cur_big.close()
            raise _ODirectUnsupported(f"O_DIRECT pread failed: {exc}") from exc

        next_fut = None
        is_pinned = bool(bufs) and isinstance(bufs[0], torch.Tensor)
        use_cuda_sync = is_pinned and bool(torch.cuda.is_available())
        if use_cuda_sync:
            default_stream = torch.cuda.current_stream()
            slot_evts = [torch.cuda.Event(), torch.cuda.Event()]
            slot_busy = [False, False]
        else:
            default_stream = None
            slot_evts = None
            slot_busy = None
        try:
            for idx, (w_start, w_end, c_ents) in enumerate(chunks):
                slot = idx & 1
                next_slot = (idx + 1) & 1
                if idx > 0:
                    assert next_fut is not None
                    res = next_fut.result()
                    next_fut = None
                    if isinstance(res, mmap.mmap):
                        cur_big = res
                if idx + 1 < len(chunks):
                    wn_start, wn_end, _ = chunks[idx + 1]
                    if _is_big(wn_start, wn_end):
                        next_fut = pool.submit(_read_big, wn_start, wn_end)
                    else:
                        if use_cuda_sync and slot_busy[next_slot]:
                            slot_evts[next_slot].synchronize()
                            slot_busy[next_slot] = False
                        next_fut = pool.submit(_read_chunk, next_slot, wn_start, wn_end)

                is_big_cur = _is_big(w_start, w_end)
                buf = cur_big if is_big_cur else bufs[slot]
                try:
                    if isinstance(buf, torch.Tensor):
                        yield from _yield_chunk_from_u8(buf, data_base, w_start, c_ents, dtype_map)
                    else:
                        for name, dt_str, shape, start, end in c_ents:
                            torch_dt = dtype_map[dt_str]
                            nbytes = end - start
                            if nbytes == 0:
                                t = torch.empty(shape, dtype=torch_dt)
                            else:
                                off = (data_base + start) - w_start
                                t = torch.frombuffer(buf, dtype=torch.uint8, count=nbytes, offset=off).view(torch_dt).reshape(shape)
                                if not name.startswith(STREAMED_PREFIXES):
                                    t = t.clone()
                            yield name, t
                            del t
                finally:
                    if is_big_cur and cur_big is not None:
                        if use_cuda_sync:
                            default_stream.synchronize()
                        try:
                            cur_big.close()
                        except BufferError:
                            pass
                        cur_big = None
                    elif not is_big_cur and use_cuda_sync:
                        slot_evts[slot].record(default_stream)
                        slot_busy[slot] = True
        finally:
            if next_fut is not None:
                try:
                    res = next_fut.result()
                    if isinstance(res, mmap.mmap):
                        res.close()
                except Exception:
                    pass
            if use_cuda_sync:
                try:
                    default_stream.synchronize()
                except Exception:
                    pass
            if cur_big is not None:
                try:
                    cur_big.close()
                except BufferError:
                    pass
    finally:
        os.close(fd)


def _fallback_safe_open(st_file: str, *, engram_disk: bool, should_skip, local_expert_ids):
    from safetensors import safe_open

    _, _, entries = parse_safetensors_header(st_file)
    keys = [e[0] for e in entries]
    with safe_open(st_file, framework="pt") as f:
        for name in keys:
            if should_skip(name, local_expert_ids):
                continue
            if engram_disk and name.endswith(ENGRAM_SUFFIXES):
                continue
            yield name, f.get_tensor(name)


def _plan_coload_shard(
    st_file: str,
    *,
    engram_disk: bool,
    should_skip,
    local_expert_ids,
    dtype_map: dict[str, object],
    win_size: int = WIN_SIZE,
):
    """Return shard metadata dict if eligible for 2-node RoCE co-load, else None."""
    data_base, _has_engram, entries = parse_safetensors_header(st_file)
    filtered = []
    for ent in entries:
        name, dt_str = ent[0], ent[1]
        if should_skip(name, local_expert_ids):
            continue
        if engram_disk and name.endswith(ENGRAM_SUFFIXES):
            continue
        if dt_str not in dtype_map:
            return None
        filtered.append(ent)
    if not filtered:
        return None
    file_size = os.path.getsize(st_file)
    chunks = _plan_chunks(data_base, filtered, file_size, win_size=win_size)
    if not chunks:
        return None
    if any((w_end - w_start) > win_size for w_start, w_end, _ in chunks):
        return None
    return {
        "path": st_file,
        "basename": os.path.basename(st_file),
        "data_base": data_base,
        "file_size": file_size,
        "chunks": chunks,
    }


def _coload_agree(tp_group, eligible_metas: list[dict], o_direct_ok: bool) -> bool:
    """Confirm both TP ranks see the exact same eligible shard plan and O_DIRECT works."""
    import torch
    import torch.distributed as dist

    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        return False
    h = hashlib.sha256()
    for m in eligible_metas:
        h.update(f"{m['basename']}:{m['file_size']}:{len(m['chunks'])};".encode())
    sig = int.from_bytes(h.digest()[:8], "little", signed=False) & ((1 << 62) - 1)
    rank = int(tp_group.rank_in_group)
    local_state = torch.tensor([1 if o_direct_ok else 0, sig], dtype=torch.int64)
    gathered = [torch.zeros_like(local_state) for _ in range(2)]
    dist.all_gather(gathered, local_state, group=cpu_group)
    if int(gathered[0][0]) != 1 or int(gathered[1][0]) != 1:
        return False
    return int(gathered[0][1]) == int(gathered[1][1])


def _yield_chunk_from_u8(
    u8_buf,
    data_base: int,
    w_start: int,
    c_ents: list[tuple[str, str, list[int], int, int]],
    dtype_map: dict[str, object],
):
    """Yield tensor views directly from a uint8 CPU pinned or CUDA buffer (zero intermediate copy)."""
    import torch

    try:
        import startup_fast_load as _sfl

        scatter = _sfl.get_active_direct_scatter()
        if scatter is not None and scatter.active:
            c_ents = scatter.scatter_chunk(u8_buf, data_base, w_start, c_ents, dtype_map)
    except Exception:
        pass

    is_cuda = u8_buf.is_cuda
    for name, dt_str, shape, start, end in c_ents:
        torch_dt = dtype_map[dt_str]
        nbytes = end - start
        if nbytes == 0:
            t = torch.empty(shape, dtype=torch_dt)
        else:
            off = (data_base + start) - w_start
            raw = u8_buf[off : off + nbytes]
            if off % torch_dt.itemsize != 0:
                raw = raw.clone()
            t = raw.view(torch_dt).reshape(shape)
            if not name.startswith(STREAMED_PREFIXES):
                t = t.cpu().clone() if is_cuda else t.clone()
        yield name, t
        del t


def _yield_chunk_from_buf(
    buf_obj,
    data_base: int,
    w_start: int,
    c_ents: list[tuple[str, str, list[int], int, int]],
    dtype_map: dict[str, object],
):
    import torch

    if isinstance(buf_obj, torch.Tensor):
        yield from _yield_chunk_from_u8(buf_obj, data_base, w_start, c_ents, dtype_map)
        return
    for name, dt_str, shape, start, end in c_ents:
        torch_dt = dtype_map[dt_str]
        nbytes = end - start
        if nbytes == 0:
            t = torch.empty(shape, dtype=torch_dt)
        else:
            off = (data_base + start) - w_start
            t = torch.frombuffer(buf_obj, dtype=torch.uint8, count=nbytes, offset=off).view(torch_dt).reshape(shape)
            if not name.startswith(STREAMED_PREFIXES):
                t = t.clone()
        yield name, t
        del t


def _iter_pair_coload(
    meta_a: dict,
    meta_b: dict,
    rank: int,
    pynccl,
    comm_stream,
    bufs: list,
    buf_addrs: list[int],
    gpu_tx,
    gpu_rx,
    pool: concurrent.futures.ThreadPoolExecutor,
    dtype_map: dict[str, object],
):
    """Rank 0 reads meta_a while Rank 1 reads meta_b via O_DIRECT; exchange over RoCE, yield direct CUDA D2D."""
    import torch

    peer = 1 - rank
    my_meta = meta_a if rank == 0 else meta_b
    peer_meta = meta_b if rank == 0 else meta_a
    my_chunks = my_meta["chunks"]
    peer_chunks = peer_meta["chunks"]
    my_fsize = my_meta["file_size"]
    peer_fsize = peer_meta["file_size"]
    my_base = my_meta["data_base"]
    peer_base = peer_meta["data_base"]
    n_steps = max(len(my_chunks), len(peer_chunks))
    o_direct = getattr(os, "O_DIRECT", 0)
    fd = os.open(my_meta["path"], os.O_RDONLY | o_direct)
    try:
        def _read_chunk(slot: int, w_start: int, w_end: int) -> int:
            return _pread_all(fd, buf_addrs[slot], w_end - w_start, w_start, my_fsize)

        next_fut = None
        if my_chunks:
            w0_s, w0_e, _ = my_chunks[0]
            next_fut = pool.submit(_read_chunk, 0, w0_s, w0_e)

        default_stream = torch.cuda.current_stream(gpu_tx.device)
        rx_ready_evt = torch.cuda.Event()
        rx_consumed_evt = torch.cuda.Event()
        tx_done_evts = [torch.cuda.Event(), torch.cuda.Event()]
        local_done_evts = [torch.cuda.Event(), torch.cuda.Event()]
        slot_busy = [False, False]
        rx_used = False
        is_pinned = isinstance(bufs[0], torch.Tensor)
        try:
            for idx in range(n_steps):
                slot = idx & 1
                next_slot = (idx + 1) & 1
                has_my = idx < len(my_chunks)
                has_peer = idx < len(peer_chunks)

                if has_my:
                    assert next_fut is not None
                    next_fut.result()
                    next_fut = None
                    my_ws, my_we, my_ents = my_chunks[idx]
                    my_len = min(my_we, my_fsize) - my_ws
                else:
                    my_ws = my_we = my_len = 0
                    my_ents = ()

                if has_peer:
                    peer_ws, peer_we, peer_ents = peer_chunks[idx]
                    peer_len = min(peer_we, peer_fsize) - peer_ws
                else:
                    peer_ws = peer_we = peer_len = 0
                    peer_ents = ()

                # 1) Async H2D (pinned DMA) + bidirectional RoCE on comm_stream.
                if has_my or has_peer:
                    if has_my:
                        with torch.cuda.stream(comm_stream):
                            if is_pinned:
                                gpu_tx[:my_len].copy_(bufs[slot][:my_len], non_blocking=True)
                            else:
                                my_u8 = torch.frombuffer(bufs[slot], dtype=torch.uint8, count=my_len)
                                gpu_tx[:my_len].copy_(my_u8, non_blocking=False)
                                del my_u8
                    if has_peer and rx_used:
                        comm_stream.wait_event(rx_consumed_evt)
                    pynccl.group_start()
                    if has_my:
                        pynccl.send(gpu_tx[:my_len], dst=peer, stream=comm_stream)
                    if has_peer:
                        pynccl.recv(gpu_rx[:peer_len], src=peer, stream=comm_stream)
                    pynccl.group_end()
                    if has_my:
                        tx_done_evts[slot].record(comm_stream)
                    if has_peer:
                        rx_ready_evt.record(comm_stream)

                # 2) Kick off next O_DIRECT read into next_slot once its prior consumers finish.
                if idx + 1 < len(my_chunks):
                    if slot_busy[next_slot]:
                        tx_done_evts[next_slot].synchronize()
                        local_done_evts[next_slot].synchronize()
                        slot_busy[next_slot] = False
                    n_ws, n_we, _ = my_chunks[idx + 1]
                    next_fut = pool.submit(_read_chunk, next_slot, n_ws, n_we)

                # 3) Consume local chunk on default_stream while RoCE runs on comm_stream.
                if has_my:
                    yield from _yield_chunk_from_buf(bufs[slot], my_base, my_ws, my_ents, dtype_map)
                    local_done_evts[slot].record(default_stream)
                    slot_busy[slot] = True

                # 4) Consume peer chunk directly from gpu_rx (GPU D2D, zero D2H round-trip).
                if has_peer:
                    default_stream.wait_event(rx_ready_evt)
                    yield from _yield_chunk_from_u8(gpu_rx, peer_base, peer_ws, peer_ents, dtype_map)
                    rx_consumed_evt.record(default_stream)
                    rx_used = True

            default_stream.synchronize()
            comm_stream.synchronize()
        finally:
            if next_fut is not None:
                try:
                    next_fut.result()
                except Exception:
                    pass
    finally:
        os.close(fd)


def _try_setup_coload(
    sorted_files: list[str],
    *,
    engram_disk: bool,
    should_skip,
    local_expert_ids,
    dtype_map: dict[str, object],
):
    """Return (tp_group, pynccl, pairs, local_files) or None if co-load cannot engage."""
    if not coload_enabled() or local_expert_ids is not None or len(sorted_files) < 2:
        return None
    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct:
        return None
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        if int(getattr(tp_group, "world_size", 1)) != 2:
            return None
        dev_comm = getattr(tp_group, "device_communicator", None)
        pynccl = getattr(dev_comm, "pynccl_comm", None) if dev_comm is not None else None
        if pynccl is None or getattr(pynccl, "disabled", True):
            return None
    except Exception:
        return None

    vision_r0_only = False
    _is_pure_vision = None
    try:
        import vision_rank0_only as _vr0

        if _vr0.enabled():
            vision_r0_only = True
            _is_pure_vision = _vr0.is_pure_vision_shard
    except Exception:
        pass

    eligible: list[dict] = []
    local_files: list[str] = []
    for st_file in sorted_files:
        # Route pure-vision shards symmetrically to local_files on BOTH ranks so _coload_agree
        # matches and rank > 0 skips reading them via vision_rank0_only.should_skip_local_shard().
        if vision_r0_only and _is_pure_vision is not None and _is_pure_vision(st_file):
            local_files.append(st_file)
            continue
        meta = _plan_coload_shard(
            st_file,
            engram_disk=engram_disk,
            should_skip=should_skip,
            local_expert_ids=local_expert_ids,
            dtype_map=dtype_map,
        )
        if meta is None:
            local_files.append(st_file)
        else:
            eligible.append(meta)

    if len(eligible) < 2:
        return None

    # Pair similar-sized shards so neither rank sits idle on a mismatched shard pair.
    eligible.sort(key=lambda m: (-m["file_size"], m["basename"]))
    if len(eligible) & 1:
        local_files.append(eligible.pop()["path"])

    # Probe O_DIRECT on the first eligible shard before starting NCCL P2P.
    o_direct_ok = False
    try:
        probe_fd = os.open(eligible[0]["path"], os.O_RDONLY | o_direct)
        try:
            probe_buf = mmap.mmap(-1, ALIGN)
            try:
                probe_addr = ctypes.addressof(ctypes.c_char.from_buffer(probe_buf))
                _pread_all(probe_fd, probe_addr, ALIGN, 0, eligible[0]["file_size"])
                o_direct_ok = True
            finally:
                probe_buf.close()
        finally:
            os.close(probe_fd)
    except OSError:
        o_direct_ok = False

    if not _coload_agree(tp_group, eligible, o_direct_ok):
        return None

    pairs = [(eligible[i], eligible[i + 1]) for i in range(0, len(eligible), 2)]
    return tp_group, pynccl, pairs, local_files


def install() -> str:
    """Wrap DefaultModelLoader and safetensors_weights_iterator for O_DIRECT + shard filtering."""
    if not enabled():
        return "off"

    from tqdm.auto import tqdm
    from vllm.model_executor.model_loader import default_loader as dl_mod
    from vllm.model_executor.model_loader import weight_utils as wu_mod

    if getattr(wu_mod.safetensors_weights_iterator, "_dsv41_odirect", False):
        return "already armed"

    orig_iter = wu_mod.safetensors_weights_iterator
    orig_load_weights = dl_mod.DefaultModelLoader.load_weights
    orig_prepare = dl_mod.DefaultModelLoader._prepare_weights

    @functools.wraps(orig_load_weights)
    def wrapped_load_weights(self, model, model_config):
        prev = getattr(_TLS, "model", None)
        _TLS.model = model
        try:
            return orig_load_weights(self, model, model_config)
        finally:
            _TLS.model = prev

    @functools.wraps(orig_prepare)
    def wrapped_prepare(self, *args, **kwargs):
        hf_folder, hf_weights_files, use_safetensors = orig_prepare(self, *args, **kwargs)
        if use_safetensors:
            model = getattr(_TLS, "model", None)
            hf_weights_files = filter_shards_for_model(hf_folder, hf_weights_files, model)
        return hf_folder, hf_weights_files, use_safetensors

    @functools.wraps(orig_iter)
    def wrapped_iter(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool,
        safetensors_load_strategy: str | None = None,
        local_expert_ids: set[int] | None = None,
        *,
        safetensors_prefetch_num_threads: int = wu_mod.DEFAULT_SAFETENSORS_PREFETCH_NUM_THREADS,
        safetensors_prefetch_block_size: int = wu_mod.DEFAULT_SAFETENSORS_PREFETCH_BLOCK_SIZE,
    ):
        if safetensors_load_strategy not in (None, "odirect"):
            yield from orig_iter(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids=local_expert_ids,
                safetensors_prefetch_num_threads=safetensors_prefetch_num_threads,
                safetensors_prefetch_block_size=safetensors_prefetch_block_size,
            )
            return

        sorted_files = sorted(hf_weights_files, key=wu_mod._natural_sort_key)
        engram_disk = os.environ.get("DSV41_ENGRAM_DISK", "0") == "1"
        dtype_map = _dtype_map()
        # Prefer 4K-aligned CUDA pinned buffers for 2.3x faster H2D DMA (50.3 vs 21.5 GB/s).
        bufs: list = []
        buf_addrs: list[int] = []
        used_pinned = False
        try:
            import torch as _t_pin

            if _t_pin.cuda.is_available():
                cand = [
                    _t_pin.empty(WIN_SIZE, dtype=_t_pin.uint8, pin_memory=True),
                    _t_pin.empty(WIN_SIZE, dtype=_t_pin.uint8, pin_memory=True),
                ]
                if all(c.data_ptr() % ALIGN == 0 for c in cand):
                    bufs = cand
                    buf_addrs = [int(c.data_ptr()) for c in cand]
                    used_pinned = True
                else:
                    del cand
        except Exception:
            bufs = []
            buf_addrs = []
        if not bufs:
            bufs = [mmap.mmap(-1, WIN_SIZE), mmap.mmap(-1, WIN_SIZE)]
            buf_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs]
        odirect_shards = 0
        coload_shards = 0
        fallback_shards = 0
        t_load_start = time.perf_counter()
        coload_plan = _try_setup_coload(
            sorted_files,
            engram_disk=engram_disk,
            should_skip=wu_mod.should_skip_weight,
            local_expert_ids=local_expert_ids,
            dtype_map=dtype_map,
        )
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                if coload_plan is not None:
                    import torch

                    tp_group, pynccl, pairs, local_files = coload_plan
                    rank = int(tp_group.rank_in_group)
                    dev = pynccl.device
                    gpu_tx = torch.empty(WIN_SIZE, dtype=torch.uint8, device=dev)
                    gpu_rx = torch.empty(WIN_SIZE, dtype=torch.uint8, device=dev)
                    comm_stream = torch.cuda.Stream(device=dev)
                    t_co0 = time.perf_counter()
                    co_bytes = sum(a["file_size"] + b["file_size"] for a, b in pairs)
                    try:
                        for meta_a, meta_b in tqdm(
                            pairs,
                            desc="Loading safetensors pairs (2-node O_DIRECT+RoCE co-load)",
                            disable=not wu_mod.enable_tqdm(use_tqdm_on_load),
                            bar_format=wu_mod._BAR_FORMAT,
                        ):
                            yield from _iter_pair_coload(
                                meta_a,
                                meta_b,
                                rank,
                                pynccl,
                                comm_stream,
                                bufs,
                                buf_addrs,
                                gpu_tx,
                                gpu_rx,
                                pool,
                                dtype_map,
                            )
                            coload_shards += 2
                    finally:
                        del gpu_tx, gpu_rx, comm_stream
                        torch.cuda.empty_cache()
                    dt_co = max(time.perf_counter() - t_co0, 1e-6)
                    print(
                        f"{LOG_COLOAD} done ({len(pairs)} pairs = {coload_shards} shards, "
                        f"{co_bytes / 1e9:.2f} GB in {dt_co:.2f}s = {co_bytes / dt_co / 1e9:.2f} GB/s)",
                        flush=True,
                    )
                    rem_files = local_files
                else:
                    rem_files = sorted_files

                for st_file in tqdm(
                    rem_files,
                    desc="Loading safetensors checkpoint shards (O_DIRECT)",
                    disable=not wu_mod.enable_tqdm(use_tqdm_on_load),
                    bar_format=wu_mod._BAR_FORMAT,
                ):
                    try:
                        import vision_rank0_only as _vr0

                        if _vr0.should_skip_local_shard(st_file):
                            print(
                                f"dsv41: odirect skipped local pure-vision shard ({os.path.basename(st_file)})",
                                flush=True,
                            )
                            continue
                    except Exception:
                        pass
                    try:
                        yield from iter_shard_odirect(
                            st_file,
                            bufs,
                            buf_addrs,
                            pool,
                            engram_disk=engram_disk,
                            should_skip=wu_mod.should_skip_weight,
                            local_expert_ids=local_expert_ids,
                            dtype_map=dtype_map,
                        )
                        odirect_shards += 1
                    except _ODirectUnsupported:
                        fallback_shards += 1
                        yield from _fallback_safe_open(
                            st_file,
                            engram_disk=engram_disk,
                            should_skip=wu_mod.should_skip_weight,
                            local_expert_ids=local_expert_ids,
                        )
        finally:
            if not used_pinned:
                for b in bufs:
                    try:
                        b.close()
                    except BufferError:
                        pass
            bufs.clear()
            if used_pinned:
                try:
                    import torch as _t_ec

                    _t_ec.cuda.empty_cache()
                except Exception:
                    pass
            _trim_heap()
        print(
            f"dsv41: odirect load done ({coload_shards} co-load, {odirect_shards} local O_DIRECT, "
            f"{fallback_shards} safe_open fallback; {time.perf_counter() - t_load_start:.2f}s)",
            flush=True,
        )

    wrapped_iter._dsv41_odirect = True
    dl_mod.DefaultModelLoader.load_weights = wrapped_load_weights
    dl_mod.DefaultModelLoader._prepare_weights = wrapped_prepare
    wu_mod.safetensors_weights_iterator = wrapped_iter
    dl_mod.safetensors_weights_iterator = wrapped_iter
    print(f"{LOG_ENGAGED} (double-buffered {WIN_SIZE >> 20} MiB x 2, DSpark/VL shard filter)", flush=True)
    return "armed"
