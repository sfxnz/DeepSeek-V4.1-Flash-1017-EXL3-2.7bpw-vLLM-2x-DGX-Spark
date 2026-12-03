"""Host unit tests for docker/patch/engram_tokmap_cache.py (CPU only, no vLLM required)."""

from __future__ import annotations

import io
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
sys.path.insert(0, str(PATCH))
import engram_tokmap_cache as etc  # noqa: E402


class FakeTensor:
    """Minimal torch.Tensor stand-in so the test runs on hosts without PyTorch."""

    def __init__(self, data, dtype="int32", device="cpu"):
        self._data = list(data)
        self.dtype = dtype
        self.device = device
        self.ndim = 1

    def numel(self):
        return len(self._data)

    def __getitem__(self, idx):
        val = self._data[idx]
        return types.SimpleNamespace(item=lambda: val)

    def detach(self):
        return self

    def cpu(self):
        return FakeTensor(self._data, dtype=self.dtype, device="cpu")

    def to(self, dtype=None, device=None):
        return FakeTensor(
            self._data,
            dtype=self.dtype if dtype is None else dtype,
            device=self.device if device is None else device,
        )

    def contiguous(self):
        return self

    def __eq__(self, other):
        return (
            isinstance(other, FakeTensor)
            and self._data == other._data
            and self.dtype == other.dtype
            and self.device == other.device
        )


def make_fake_torch():
    import pickle

    mod = types.ModuleType("torch")
    mod.int32 = "int32"
    mod.Tensor = FakeTensor
    mod.default_device = "cuda:0"
    mod.get_default_device = lambda: mod.default_device
    mod.tensor = lambda data, dtype="int32": FakeTensor(data, dtype=dtype, device=mod.default_device)

    def save(obj, path):
        with open(path, "wb") as f:
            pickle.dump(obj, f)

    def load(path, map_location=None, weights_only=True):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and isinstance(payload.get("token_map"), FakeTensor):
            payload["token_map"] = payload["token_map"].to(device=map_location or "cpu")
        return payload

    mod.save = save
    mod.load = load
    return mod


def make_fake_engram(calls: list[str], fake_torch):
    class FakeModule:
        def __init__(self):
            self._buffers = {}

        def register_buffer(self, name, tensor, persistent=True):
            self._buffers[name] = tensor
            setattr(self, name, tensor)

    class NgramHashState(FakeModule):
        def __init__(self, vllm_config, layout, swa_cache_module):
            super().__init__()
            calls.append("orig_init")
            self.layout = layout
            self.swa_cache_module = swa_cache_module
            self.block_size = swa_cache_module.block_size
            self.lookback_depth = layout.max_ngram_size - 1
            self.use_slot_cache = not vllm_config.use_v2_model_runner
            self._cache = None
            self._kv_cache_ref = None
            token_map = [i % layout.compressed_vocab_size for i in range(16)]
            self.pad_id = token_map[layout.pad_token_id]
            multipliers = compute_hash_multipliers(
                layout.layer_ids, layout.max_ngram_size, layout.compressed_vocab_size
            )
            self.register_buffer("token_map", fake_torch.tensor(token_map, dtype=fake_torch.int32), persistent=False)
            self.register_buffer("primes", fake_torch.tensor(layout.primes), persistent=False)
            self.register_buffer("offsets", layout.offsets, persistent=False)
            self.register_buffer("multipliers", multipliers, persistent=False)

    def compute_hash_multipliers(layer_ids, max_ngram_size, vocab_size):
        return fake_torch.tensor([len(layer_ids), max_ngram_size, vocab_size], dtype=fake_torch.int32)

    return types.SimpleNamespace(
        NgramHashState=NgramHashState,
        compute_hash_multipliers=compute_hash_multipliers,
    )


class EngramTokmapCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tok_dir = Path(self.tmp.name) / "tok"
        self.tok_dir.mkdir()
        (self.tok_dir / "tokenizer.json").write_text('{"version":"1.0","vocab":{"a":0}}')
        self.cache_dir = Path(self.tmp.name) / "cache"
        self.fake_torch = make_fake_torch()
        self.vllm_cfg = types.SimpleNamespace(
            use_v2_model_runner=True,
            model_config=types.SimpleNamespace(tokenizer=str(self.tok_dir), revision="2.7bpw-mcg-hq"),
        )
        self.layout = types.SimpleNamespace(
            compressed_vocab_size=10,
            pad_token_id=3,
            max_ngram_size=3,
            layer_ids=(1, 14),
            primes=[11, 13],
            offsets=FakeTensor([0, 11]),
        )
        self.swa = types.SimpleNamespace(block_size=64)

    def test_miss_saves_and_hit_skips_orig_init_bitwise_identical(self) -> None:
        calls: list[str] = []
        eng = make_fake_engram(calls, self.fake_torch)
        env = {etc.ENV_FLAG: "1", etc.ENV_CACHE_DIR: str(self.cache_dir)}
        with mock.patch.dict(sys.modules, {"torch": self.fake_torch}):
            self.assertEqual(etc.install(eng, env=env), "armed")
            self.assertEqual(etc.install(eng, env=env), "already installed")
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                h1 = eng.NgramHashState(self.vllm_cfg, self.layout, self.swa)
            self.assertEqual(calls, ["orig_init"])
            self.assertIn(etc.LOG_SAVED, buf1.getvalue())

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                h2 = eng.NgramHashState(self.vllm_cfg, self.layout, self.swa)
            self.assertEqual(calls, ["orig_init"], "cache hit must bypass orig_init / AutoTokenizer")
            self.assertIn(etc.LOG_HIT, buf2.getvalue())
            self.assertEqual(h1.token_map, h2.token_map)
            self.assertEqual(h2.token_map.device, "cuda:0")
            self.assertEqual(h1.pad_id, h2.pad_id)
            self.assertEqual(h1.primes, h2.primes)
            self.assertEqual(h1.offsets, h2.offsets)
            self.assertEqual(h1.multipliers, h2.multipliers)
            self.assertEqual(h1.block_size, h2.block_size)
            self.assertEqual(h1.lookback_depth, h2.lookback_depth)
            self.assertEqual(h1.use_slot_cache, h2.use_slot_cache)

    def test_corrupt_cache_and_tokenizer_change_fallback(self) -> None:
        calls: list[str] = []
        eng = make_fake_engram(calls, self.fake_torch)
        env = {etc.ENV_FLAG: "1", etc.ENV_CACHE_DIR: str(self.cache_dir)}
        with mock.patch.dict(sys.modules, {"torch": self.fake_torch}):
            etc.install(eng, env=env)
            key = etc.cache_key(str(self.tok_dir), "2.7bpw-mcg-hq", 10)
            cpath = etc.cache_path(key, env=env)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(b"corrupted-not-pickle")
            eng.NgramHashState(self.vllm_cfg, self.layout, self.swa)
            self.assertEqual(calls, ["orig_init"])

            # Mutating tokenizer.json changes the key and forces a rebuild.
            (self.tok_dir / "tokenizer.json").write_text('{"version":"2.0","vocab":{"b":0}}')
            eng.NgramHashState(self.vllm_cfg, self.layout, self.swa)
            self.assertEqual(calls, ["orig_init", "orig_init"])

    def test_disabled_env_skips_install(self) -> None:
        calls: list[str] = []
        eng = make_fake_engram(calls, self.fake_torch)
        self.assertEqual(etc.install(eng, env={etc.ENV_FLAG: "0"}), "off")


if __name__ == "__main__":
    unittest.main()
