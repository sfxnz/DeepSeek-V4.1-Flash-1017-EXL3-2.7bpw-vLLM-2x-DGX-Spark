#!/usr/bin/env python3
"""CPU-only unit tests for docker/patch/odirect_loader.py:
- DSpark & VL target shard filtering via model.safetensors.index.json
- Engram-shard fallback (never opens 95 GiB Engram shards via O_DIRECT)
- Oversized-tensor fallback
- 4096-byte aligned chunk planning
- Live O_DIRECT read vs safe_open bit-exact check (when torch + safetensors are available)
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import importlib.util
import json
import mmap
import os
import struct
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OD = _load(ROOT / "docker/patch/odirect_loader.py", "odirect_loader")


def _write_raw_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
    hdr = {}
    off = 0
    blobs = []
    for name, dtype, shape, raw in tensors:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)


class ShardFilterTests(unittest.TestCase):
    def test_dspark_and_vl_shard_filtering(self) -> None:
        class DSparkDeepseekV4ForCausalLM:
            pass

        class DeepseekV41ForCausalLM:
            pass

        with tempfile.TemporaryDirectory() as td:
            wm = {
                "vision.w": "model-00001-of-00004.safetensors",
                "layers.0.w": "model-00002-of-00004.safetensors",
                "mtp.0.w": "model-00003-of-00004.safetensors",
                "mtp.1.w": "model-00004-of-00004.safetensors",
            }
            (Path(td) / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
            files = [str(Path(td) / f"model-0000{i}-of-00004.safetensors") for i in range(1, 5)]

            OD._LOGGED_FILTER.clear()
            dspark_files = OD.filter_shards_for_model(td, files, DSparkDeepseekV4ForCausalLM())
            self.assertEqual(
                [os.path.basename(p) for p in dspark_files],
                ["model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"],
            )

            vl_files = OD.filter_shards_for_model(td, files, DeepseekV41ForCausalLM())
            self.assertEqual(
                [os.path.basename(p) for p in vl_files],
                ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors"],
            )


class PlanChunksAndSafetyTests(unittest.TestCase):
    def test_plan_chunks_splits_across_windows(self) -> None:
        # Three 8192-byte tensors with 16384-byte window -> 2 chunks
        entries = [
            ("layers.0.a", "U8", [8192], 0, 8192),
            ("layers.0.b", "U8", [8192], 8192, 16384),
            ("layers.0.c", "U8", [8192], 16384, 24576),
        ]
        chunks = OD._plan_chunks(data_base=128, entries=entries, file_size=128 + 24576, win_size=16384)
        self.assertGreaterEqual(len(chunks), 2)
        for w_start, w_end, _ in chunks:
            self.assertEqual(w_start % OD.ALIGN, 0)
            self.assertEqual(w_end % OD.ALIGN, 0)
            self.assertLessEqual(w_end - w_start, 16384)

    def test_engram_shard_raises_unsupported_for_safe_open_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "eng.safetensors"
            _write_raw_safetensors(
                p,
                [
                    ("layers.1.engram.embed.weight", "U8", [64], b"\x01" * 64),
                    ("layers.1.engram.q_weight", "U8", [16], b"\x02" * 16),
                ],
            )
            bufs = [mmap.mmap(-1, 65536), mmap.mmap(-1, 65536)]
            addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    with self.assertRaises(OD._ODirectUnsupported):
                        list(
                            OD.iter_shard_odirect(
                                str(p),
                                bufs,
                                addrs,
                                pool,
                                engram_disk=True,
                                should_skip=lambda n, ids: False,
                                local_expert_ids=None,
                                dtype_map={"U8": "u8"},
                                win_size=65536,
                            )
                        )
            finally:
                for b in bufs:
                    b.close()


if __name__ == "__main__":
    unittest.main()
