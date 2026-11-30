#!/usr/bin/env python3
"""CPU-only unit tests for Stage 1 (e17-startup) patches: Engram-safe eager load,
monotonic offset ordering, shard-local streaming partition, and prebuilt/JIT cache paths."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


APPLY_ENGRAM = _load(ROOT / "docker/patch/apply_engram_disk.py", "apply_engram_disk")
FEED = _load(ROOT / "docker/patch/g8_stream_feed.py", "g8_stream_feed")


def _write_fake_safetensors(path: Path, entries: list[tuple[str, int, int]]) -> None:
    """Write a minimal valid safetensors header (entries: (name, start, end))."""
    hdr = {
        name: {"dtype": "F32", "shape": [(end - start) // 4], "data_offsets": [start, end]}
        for name, start, end in entries
    }
    raw = json.dumps(hdr).encode("utf-8")
    max_end = max((end for _, _, end in entries), default=0)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        if max_end:
            fh.seek(8 + len(raw) + max_end - 1)
            fh.write(b"\x00")


class WeightUtilsV2Tests(unittest.TestCase):
    def _synthetic_weight_utils(self, already_v1: bool) -> str:
        else_block = APPLY_ENGRAM.WU_ELSE_V1 if already_v1 else APPLY_ENGRAM.WU_ELSE_ORIG
        return (
            "import os\n"
            "import threading\n"
            "def safetensors_weights_iterator(sorted_files, safetensors_load_strategy=None, local_expert_ids=None):\n"
            + APPLY_ENGRAM.WU_LOOP_OLD
            + "\n"
            + else_block
            + "\n"
        )

    def test_patch_v0_and_v1_idempotent(self) -> None:
        for already_v1 in (False, True):
            with self.subTest(already_v1=already_v1):
                src = self._synthetic_weight_utils(already_v1)
                p1 = APPLY_ENGRAM.patch_weight_utils(src)
                self.assertIn(APPLY_ENGRAM.MARKER_V2, p1)
                self.assertIn(APPLY_ENGRAM.MARKER, p1)
                compile(p1, "weight_utils.py", "exec")
                p2 = APPLY_ENGRAM.patch_weight_utils(p1)
                self.assertEqual(p1, p2)

    def test_eager_skips_engram_shard_read_and_orders_by_offset(self) -> None:
        src = APPLY_ENGRAM.patch_weight_utils(self._synthetic_weight_utils(True))
        with tempfile.TemporaryDirectory() as td:
            eng_file = Path(td) / "model-00047-of-00048.safetensors"
            norm_file = Path(td) / "model-00003-of-00048.safetensors"
            _write_fake_safetensors(
                eng_file,
                [
                    ("layers.1.engram.embed.weight", 0, 64),
                    ("layers.1.engram.embed.scale", 64, 96),
                    ("layers.1.engram.wkv.weight", 96, 112),
                    ("layers.1.engram.q_weight", 112, 128),
                ],
            )
            # Out-of-alphabetical offset order: z_first at offset 0, a_second at offset 16.
            _write_fake_safetensors(
                norm_file,
                [
                    ("layers.0.a_second", 16, 32),
                    ("layers.0.z_first", 0, 16),
                ],
            )

            eager_reads: list[str] = []

            class _FakeSafeOpen:
                def __init__(self, path, framework="pt"):
                    self.path = path

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def keys(self):
                    return ["layers.1.engram.q_weight", "layers.1.engram.embed.weight"]

                def get_tensor(self, name):
                    return f"mmap:{name}"

            def _fake_load(raw_bytes):
                return {"layers.0.a_second": "eager:a", "layers.0.z_first": "eager:z"}

            real_open = open

            def _tracking_open(path, mode="r", *a, **kw):
                fh = real_open(path, mode, *a, **kw)
                if str(path) == str(eng_file) and mode == "rb":
                    # Only the 8-byte header read is allowed, never a full-file read()
                    orig_read = fh.read

                    def _guarded_read(n=-1):
                        if n == -1:
                            eager_reads.append(str(path))
                            raise AssertionError("eager must never full-read an Engram shard")
                        return orig_read(n)

                    fh.read = _guarded_read  # type: ignore[method-assign]
                return fh

            ns = {
                "open": _tracking_open,
                "tqdm": lambda xs, **kw: xs,
                "loading_desc": "",
                "enable_tqdm": lambda x: False,
                "use_tqdm_on_load": False,
                "_BAR_FORMAT": "",
                "load": _fake_load,
                "safe_open": _FakeSafeOpen,
                "should_skip_weight": lambda n, ids: False,
            }
            exec(compile(src, "weight_utils.py", "exec"), ns)

            with mock.patch.dict(os.environ, {"DSV41_ENGRAM_DISK": "1"}):
                out = list(
                    ns["safetensors_weights_iterator"](
                        [str(norm_file), str(eng_file)],
                        safetensors_load_strategy="eager",
                    )
                )
            self.assertEqual(eager_reads, [])
            self.assertEqual(
                [name for name, _ in out],
                [
                    "layers.0.z_first",
                    "layers.0.a_second",
                    "layers.1.engram.wkv.weight",
                    "layers.1.engram.q_weight",
                ],
            )


class ShardLocalStreamFeedTests(unittest.TestCase):
    def test_language_model_streams_in_shard_order_and_contiguous(self) -> None:
        class _W:
            __slots__ = ("__weakref__",)

        fake_vl = (
            "from __future__ import annotations\n"
            "from typing import Iterable\n"
            "class AutoWeightsLoader:\n"
            "    probe = None\n"
            "    def __init__(self, m): pass\n"
            "    def load_weights(self, w): return AutoWeightsLoader.probe(w)\n"
            "class _M:\n"
            "    def apply(self, w): yield from w\n"
            "class Wrapper:\n"
            "    hf_to_vllm_mapper = _M()\n"
            + FEED.INSTALL_OLD
            + "\n        return loaded_params\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vl_model.py"
            p.write_text(fake_vl)
            with mock.patch.dict(os.environ, {"DSV41_VL_MODEL_PATH": str(p)}), \
                    contextlib.redirect_stdout(io.StringIO()):
                FEED.install()
            mod = _load(p, "fake_vl_e17")

            def _probe(weights):
                names, refs, retained = [], [], []
                for name, w in weights:
                    names.append(name)
                    refs.append(weakref.ref(w))
                    retained.append(sum(r() is not None for r in refs[:-1]))
                return names, retained

            mod.AutoWeightsLoader.probe = staticmethod(_probe)
            # Simulate shard 1 (vision/aligner), shard 2 (image_* + embed), shard 3 (layers out of alpha order)
            feed_names = (
                "vision.b",
                "aligner.a",
                "language_model.model.layers.10.w",
                "image_start",
                "language_model.model.layers.2.w",
                "language_model.model.layers.1.w",
            )
            feed = ((n, _W()) for n in feed_names)
            with mock.patch.dict(os.environ, {"DSV41_STREAM_FEED": "1"}):
                names, retained = mod.Wrapper().load_weights(feed)
            # All language_model.* streamed first in exact incoming order (NOT alphabetically sorted!)
            self.assertEqual(
                names,
                [
                    "language_model.model.layers.10.w",
                    "language_model.model.layers.2.w",
                    "language_model.model.layers.1.w",
                    "aligner.a",
                    "image_start",
                    "vision.b",
                ],
            )
            self.assertEqual(max(retained), 0)


if __name__ == "__main__":
    unittest.main()
