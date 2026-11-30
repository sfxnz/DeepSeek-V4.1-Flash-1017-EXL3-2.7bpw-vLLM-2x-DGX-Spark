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
import json
import mmap
import os
import struct
import threading
from pathlib import Path

ENV_FLAG = "DSV41_ODIRECT_LOAD"
LOG_ENGAGED = "dsv41: odirect weight loader armed"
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


def _get_libc():
    global _LIBC
    if _LIBC is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        libc.pread.restype = ctypes.c_ssize_t
        _LIBC = libc
    return _LIBC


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
        try:
            for idx, (w_start, w_end, c_ents) in enumerate(chunks):
                slot = idx & 1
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
                        next_fut = pool.submit(_read_chunk, (idx + 1) & 1, wn_start, wn_end)

                is_big_cur = _is_big(w_start, w_end)
                buf = cur_big if is_big_cur else bufs[slot]
                try:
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
                        try:
                            cur_big.close()
                        except BufferError:
                            pass
                        cur_big = None
        finally:
            if next_fut is not None:
                try:
                    res = next_fut.result()
                    if isinstance(res, mmap.mmap):
                        res.close()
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
        bufs = [mmap.mmap(-1, WIN_SIZE), mmap.mmap(-1, WIN_SIZE)]
        buf_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs]
        odirect_shards = 0
        fallback_shards = 0
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for st_file in tqdm(
                    sorted_files,
                    desc="Loading safetensors checkpoint shards (O_DIRECT)",
                    disable=not wu_mod.enable_tqdm(use_tqdm_on_load),
                    bar_format=wu_mod._BAR_FORMAT,
                ):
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
            for b in bufs:
                try:
                    b.close()
                except BufferError:
                    pass
        print(
            f"dsv41: odirect load done ({odirect_shards} O_DIRECT shards, {fallback_shards} safe_open fallback)",
            flush=True,
        )

    wrapped_iter._dsv41_odirect = True
    dl_mod.DefaultModelLoader.load_weights = wrapped_load_weights
    dl_mod.DefaultModelLoader._prepare_weights = wrapped_prepare
    wu_mod.safetensors_weights_iterator = wrapped_iter
    dl_mod.safetensors_weights_iterator = wrapped_iter
    print(f"{LOG_ENGAGED} (double-buffered {WIN_SIZE >> 20} MiB x 2, DSpark/VL shard filter)", flush=True)
    return "armed"
