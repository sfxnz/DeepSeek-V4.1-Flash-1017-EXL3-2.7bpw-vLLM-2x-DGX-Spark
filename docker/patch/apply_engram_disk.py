#!/usr/bin/env python3
"""Patch official dsv41-flash Engram + weight iterator for disk tables.

Idempotent. Run against the files in the pinned vLLM image.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

MARKER = "DSV41_ENGRAM_DISK disk-backed Engram"
MARKER_V2 = "DSV41_ENGRAM_DISK_V2"

IMPORT_OLD = "import torch\nfrom torch import nn\n"
IMPORT_NEW = (
    "import torch\nfrom torch import nn\n\n"
    "# --- " + MARKER + " ---\n"
    "from vllm.models.deepseek_v4_1.common.engram_disk import (\n"
    "    DiskEngramTable,\n"
    "    engram_disk_enabled,\n"
    ")\n"
)

SIG_OLD = """        block_size: int = 32,
        cpu_offload: bool = False,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()"""

SIG_NEW = """        block_size: int = 32,
        cpu_offload: bool = False,
        model_dir: str | None = None,
        layer_id: int | None = None,
    ):
        super().__init__()
        self.disk: DiskEngramTable | None = None
        if engram_disk_enabled():
            cpu_offload = False
        tp_size = get_tensor_model_parallel_world_size()"""

ALLOC_OLD = """        kwargs = {"device": "cpu", "pin_memory": True} if cpu_offload else {}
        self.weight = nn.Parameter("""

ALLOC_NEW = """        kwargs = {"device": "cpu", "pin_memory": True} if cpu_offload else {}
        if engram_disk_enabled():
            if model_dir is None or layer_id is None:
                raise RuntimeError("DSV41_ENGRAM_DISK=1 needs model_dir and layer_id")
            self.disk = DiskEngramTable(model_dir, layer_id, dim, block_size)
            # 1-row placeholders as buffers so AutoWeightsLoader does not see
            # uninitialized Parameters. The iterator skips embed tensors.
            self.register_buffer(
                "weight",
                torch.zeros(1, dim, dtype=torch.float8_e4m3fn, device="cpu"),
                persistent=False,
            )
            self.register_buffer(
                "weight_scale_inv",
                torch.zeros(1, dim // block_size, dtype=torch.uint8, device="cpu"),
                persistent=False,
            )
            return
        self.weight = nn.Parameter("""

LOOKUP_OLD = """        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        weight, scales = self._storage()"""

LOOKUP_NEW = """        rows = indices.shape[0] * self.part_n_hash_cols
        if not rows:
            return
        if self.disk is not None:
            self._disk_lookup(indices, out)
            return
        weight, scales = self._storage()"""

FWD_OLD = """    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        \"\"\"indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim]
        bf16, gathered from all shards for this replica's tokens.\"\"\""""

FWD_NEW = """    def _disk_lookup(self, indices: torch.Tensor, out: torch.Tensor) -> None:
        \"\"\"Host gather + dequant, then H2D into `out` ([T, local_heads, dim] bf16).\"\"\"
        t = indices.shape[0]
        local_heads = self.part_n_hash_cols
        ids = indices.detach().to("cpu", dtype=torch.int64)
        head_end = min(self.head_start + local_heads, self.n_hash_cols)
        local = ids[:, self.head_start:head_end]
        if local.shape[1] < local_heads:
            pad = torch.full((t, local_heads - local.shape[1]), -1, dtype=torch.int64)
            local = torch.cat([local, pad], dim=1)
        rows = local.reshape(-1)
        owned = (rows >= self.vocab_start_idx) & (rows < self.vocab_end_idx)
        # HF shards store the full unsharded table; file rows are global ids.
        file_rows = torch.where(owned, rows, torch.zeros_like(rows))
        assert self.disk is not None
        deq = self.disk.gather_dequant(file_rows, owned)
        out[:t].copy_(deq.view(t, local_heads, self.dim))

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        \"\"\"indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim]
        bf16, gathered from all shards for this replica's tokens.\"\"\""""

CTOR_OLD = """            cpu_offload=engram_config.cpu_offload if engram_config else True,
        )"""

CTOR_NEW = """            cpu_offload=False if engram_disk_enabled() else (
                engram_config.cpu_offload if engram_config else True
            ),
            model_dir=get_current_vllm_config().model_config.model,
            layer_id=layout.layer_ids[layer_hash_index],
        )"""

WU_HELPERS_ANCHOR = "def safetensors_weights_iterator("

WU_HELPERS = '''# --- ''' + MARKER_V2 + ''' helpers ---
def _dsv41_shard_plan(path: str) -> tuple[bool, list[str] | None]:
    """Read safetensors JSON header: (has_engram_table, keys_sorted_by_file_offset)."""
    import json
    import struct

    try:
        with open(path, "rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hdr_len))
    except Exception:
        return False, None
    items = []
    has_engram = False
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if k.endswith((".engram.embed.weight", ".engram.embed.scale")):
            has_engram = True
        off = v.get("data_offsets", (0, 0))[0] if isinstance(v, dict) else 0
        items.append((off, k))
    items.sort(key=lambda x: x[0])
    return has_engram, [k for _, k in items]


def _dsv41_fadvise(path: str, advice: int) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, advice)
        finally:
            os.close(fd)
    except OSError:
        pass


def _dsv41_prefetch_next(files: list[str], idx: int) -> None:
    if idx + 1 >= len(files):
        return
    nxt = files[idx + 1]
    has_eng, _ = _dsv41_shard_plan(nxt)
    if has_eng:
        return
    threading.Thread(
        target=_dsv41_fadvise,
        args=(nxt, os.POSIX_FADV_WILLNEED),
        daemon=True,
    ).start()


def safetensors_weights_iterator('''

WU_LOOP_OLD = """    leftover_state_dict: dict[str, torch.Tensor] = {}
    for st_file in tqdm(
        sorted_files,
        desc=loading_desc,
        disable=not enable_tqdm(use_tqdm_on_load),
        bar_format=_BAR_FORMAT,
    ):
        if safetensors_load_strategy == "eager":
            with open(st_file, "rb") as f:
                state_dict = load(f.read())
            for name, param in state_dict.items():
                if not should_skip_weight(name, local_expert_ids):
                    yield name, param"""

WU_LOOP_NEW = """    leftover_state_dict: dict[str, torch.Tensor] = {}
    _engram_disk = os.environ.get("DSV41_ENGRAM_DISK", "0") == "1"
    for _st_idx, st_file in enumerate(
        tqdm(
            sorted_files,
            desc=loading_desc,
            disable=not enable_tqdm(use_tqdm_on_load),
            bar_format=_BAR_FORMAT,
        )
    ):
        _has_engram, _ordered_keys = _dsv41_shard_plan(st_file)
        _dsv41_prefetch_next(sorted_files, _st_idx)
        if safetensors_load_strategy == "eager":
            # """ + MARKER + """ (""" + MARKER_V2 + """ eager-safe)
            if _engram_disk and _has_engram:
                with safe_open(st_file, framework="pt") as f:
                    _keys = _ordered_keys if _ordered_keys is not None else list(f.keys())
                    for name in _keys:
                        if should_skip_weight(name, local_expert_ids):
                            continue
                        if name.endswith((".engram.embed.weight", ".engram.embed.scale")):
                            continue
                        yield name, f.get_tensor(name)
            else:
                with open(st_file, "rb") as f:
                    state_dict = load(f.read())
                _keys = _ordered_keys if _ordered_keys is not None else list(state_dict.keys())
                for name in _keys:
                    param = state_dict.pop(name, None)
                    if param is None:
                        continue
                    if not should_skip_weight(name, local_expert_ids):
                        yield name, param
                del state_dict
                _dsv41_fadvise(st_file, os.POSIX_FADV_DONTNEED)"""

WU_ELSE_ORIG = """        else:
            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():  # noqa: SIM118
                    if should_skip_weight(name, local_expert_ids):
                        continue
                    param = f.get_tensor(name)
                    yield name, param"""

WU_ELSE_V1 = """        else:
            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():  # noqa: SIM118
                    if should_skip_weight(name, local_expert_ids):
                        continue
                    # """ + MARKER + """
                    if os.environ.get("DSV41_ENGRAM_DISK", "0") == "1" and name.endswith(
                        (".engram.embed.weight", ".engram.embed.scale")
                    ):
                        continue
                    param = f.get_tensor(name)
                    yield name, param"""

WU_ELSE_V2 = """        else:
            # """ + MARKER + """ (""" + MARKER_V2 + """ monotonic-offset + per-shard drop)
            if not _has_engram:
                _dsv41_fadvise(st_file, os.POSIX_FADV_SEQUENTIAL)
            with safe_open(st_file, framework="pt") as f:
                _keys = _ordered_keys if _ordered_keys is not None else list(f.keys())
                for name in _keys:
                    if should_skip_weight(name, local_expert_ids):
                        continue
                    if _engram_disk and name.endswith(
                        (".engram.embed.weight", ".engram.embed.scale")
                    ):
                        continue
                    param = f.get_tensor(name)
                    yield name, param
            if not _has_engram:
                _dsv41_fadvise(st_file, os.POSIX_FADV_DONTNEED)"""


def _once(src: str, old: str, new: str, label: str) -> str:
    if MARKER in src and old not in src:
        return src
    if old not in src:
        raise SystemExit(f"apply_engram_disk: missing marker {label}")
    return src.replace(old, new, 1)


def patch_engram(src: str) -> str:
    src = src.replace(
        "rel = torch.where(owned, rows - self.vocab_start_idx, torch.zeros_like(rows))\n"
        "        assert self.disk is not None\n"
        "        deq = self.disk.gather_dequant(rel, owned)",
        "file_rows = torch.where(owned, rows, torch.zeros_like(rows))\n"
        "        assert self.disk is not None\n"
        "        deq = self.disk.gather_dequant(file_rows, owned)",
    )
    if (
        MARKER in src
        and "DiskEngramTable" in src
        and "_disk_lookup" in src
        and "rows - self.vocab_start_idx" not in src
    ):
        return src
    src = _once(src, IMPORT_OLD, IMPORT_NEW, "import")
    src = _once(src, SIG_OLD, SIG_NEW, "sig")
    src = _once(src, ALLOC_OLD, ALLOC_NEW, "alloc")
    src = _once(src, LOOKUP_OLD, LOOKUP_NEW, "lookup")
    src = _once(src, FWD_OLD, FWD_NEW, "fwd")
    src = _once(src, CTOR_OLD, CTOR_NEW, "ctor")
    return src


WU_OLD = """                    if should_skip_weight(name, local_expert_ids):
                        continue
                    param = f.get_tensor(name)
                    yield name, param"""

WU_NEW = """                    if should_skip_weight(name, local_expert_ids):
                        continue
                    # """ + MARKER + """
                    if os.environ.get("DSV41_ENGRAM_DISK", "0") == "1" and name.endswith(
                        (".engram.embed.weight", ".engram.embed.scale")
                    ):
                        continue
                    param = f.get_tensor(name)
                    yield name, param"""


def patch_weight_utils(src: str) -> str:
    if MARKER_V2 in src:
        return src
    if "import os" not in src:
        raise SystemExit("apply_engram_disk: weight_utils has no import os")
    if WU_HELPERS_ANCHOR in src and WU_LOOP_OLD in src:
        src = _once(src, WU_HELPERS_ANCHOR, WU_HELPERS, "weight_iter_helpers")
        src = _once(src, WU_LOOP_OLD, WU_LOOP_NEW, "weight_iter_eager")
        if WU_ELSE_V1 in src:
            src = src.replace(WU_ELSE_V1, WU_ELSE_V2, 1)
        elif WU_ELSE_ORIG in src:
            src = src.replace(WU_ELSE_ORIG, WU_ELSE_V2, 1)
        else:
            raise SystemExit("apply_engram_disk: missing marker weight_iter_else")
        return src
    if MARKER in src:
        return src
    return _once(src, WU_OLD, WU_NEW, "weight_iter")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engram", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument(
        "--disk-module",
        type=Path,
        default=Path(__file__).with_name("engram_disk.py"),
    )
    args = ap.parse_args()
    dest = args.engram.parent / "engram_disk.py"
    if args.disk_module.resolve() != dest.resolve():
        shutil.copy2(args.disk_module, dest)
    args.engram.write_text(patch_engram(args.engram.read_text()))
    args.weights.write_text(patch_weight_utils(args.weights.read_text()))
    print(f"apply_engram_disk: patched {args.engram} and {args.weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
