"""CPU unit tests for Perf7 Track A1/A2/A3(a)/B2a startup, UMA, and Vision patches."""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
if str(PATCH) not in sys.path:
    sys.path.insert(0, str(PATCH))

import startup_boot_cache as sbc  # noqa: E402
import startup_fast_load as sfl  # noqa: E402
import startup_kv_planner_fast as skv  # noqa: E402
import startup_zygote as szg  # noqa: E402
import uma_headless_exec as uhe  # noqa: E402
import vision_rank0_only as vr0  # noqa: E402
import nvme_kv_odirect_connector as nkv  # noqa: E402
import odirect_loader as odl  # noqa: E402

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a minimal valid safetensors file header with zeroed payload bytes."""
    hdr = {}
    off = 0
    for name, (dt, shape, nbytes) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    raw_hdr = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw_hdr)))
        fh.write(raw_hdr)
        fh.write(b"\x00" * off)


class TrackA1FastLoadTests(unittest.TestCase):
    def test_o1_expert_lookup_matches_linear_scan_for_all_384_experts(self) -> None:
        mapping = []
        for eid in range(384):
            mapping.append(("experts.w13_", f"experts.{eid}.w1.", eid, "w1"))
            mapping.append(("experts.w13_", f"experts.{eid}.w3.", eid, "w3"))
            mapping.append(("experts.w2_", f"experts.{eid}.w2.", eid, "w2"))
        lookup, fallback = sfl.build_expert_lookup(mapping)
        self.assertEqual(len(lookup), 1152)
        self.assertEqual(fallback, [])

        for eid in (0, 1, 17, 191, 383):
            for proj, want_param, want_shard in (
                ("w1", "experts.w13_", "w1"),
                ("w2", "experts.w2_", "w2"),
                ("w3", "experts.w13_", "w3"),
            ):
                for suffix in ("trellis", "suh", "svh", "mcg"):
                    name = f"layers.19.ffn.experts.{eid}.{proj}.{suffix}"
                    cands = sfl.lookup_expert_candidates(name, lookup, fallback, mapping)
                    self.assertEqual(len(cands), 1)
                    p_name, w_name, got_eid, got_shard = cands[0]
                    self.assertEqual((p_name, got_eid, got_shard), (want_param, eid, want_shard))
                    self.assertIn(w_name, name)

        # Fallback on unrecognized pattern returns full mapping cleanly.
        weird = sfl.lookup_expert_candidates("layers.0.ffn.custom_weight", lookup, fallback, mapping)
        self.assertIs(weird, mapping)

    @unittest.skipUnless(HAS_TORCH, "torch not installed on host")
    def test_strided_exl3_ptrs_exact_match(self) -> None:
        n_exp = 16
        lay = types.SimpleNamespace(
            w13_trellis=torch.empty((n_exp, 2, 4, 4, 32), dtype=torch.int16),
            w13_suh=torch.empty((n_exp, 2, 64), dtype=torch.float16),
            w13_svh=torch.empty((n_exp, 2, 64), dtype=torch.float16),
            w2_trellis=torch.empty((n_exp, 4, 4, 32), dtype=torch.int16),
            w2_suh=torch.empty((n_exp, 64), dtype=torch.float16),
            w2_svh=torch.empty((n_exp, 64), dtype=torch.float16),
        )
        ptrs = sfl.build_strided_exl3_ptrs(lay, n_exp)
        expected = {
            "gate_trellis": [lay.w13_trellis[e, 0].data_ptr() for e in range(n_exp)],
            "gate_suh": [lay.w13_suh[e, 0].data_ptr() for e in range(n_exp)],
            "gate_svh": [lay.w13_svh[e, 0].data_ptr() for e in range(n_exp)],
            "up_trellis": [lay.w13_trellis[e, 1].data_ptr() for e in range(n_exp)],
            "up_suh": [lay.w13_suh[e, 1].data_ptr() for e in range(n_exp)],
            "up_svh": [lay.w13_svh[e, 1].data_ptr() for e in range(n_exp)],
            "down_trellis": [lay.w2_trellis[e].data_ptr() for e in range(n_exp)],
            "down_suh": [lay.w2_suh[e].data_ptr() for e in range(n_exp)],
            "down_svh": [lay.w2_svh[e].data_ptr() for e in range(n_exp)],
        }
        for k, want in expected.items():
            self.assertEqual(ptrs[k].tolist(), want, k)
        self.assertTrue(torch.equal(ptrs["gate_t_ptrs"], ptrs["gate_trellis"]))
        self.assertTrue(torch.equal(ptrs["down_svh_ptrs"], ptrs["down_svh"]))

    @unittest.skipUnless(HAS_TORCH, "torch not installed on host")
    def test_vectorized_codebook_flags_and_lazy_inners(self) -> None:
        n_exp = 12
        w13_mcg = torch.full((n_exp, 2, 1), -12345, dtype=torch.int32)
        w13_mul1 = torch.zeros((n_exp, 2, 1), dtype=torch.int32)
        w2_mcg = torch.full((n_exp, 1), -12345, dtype=torch.int32)
        w2_mul1 = torch.zeros((n_exp, 1), dtype=torch.int32)
        flags = sfl.vectorized_codebook_flags(w13_mcg, w13_mul1, w2_mcg, w2_mul1)
        self.assertEqual(flags, (True, False, True, False, True, False))

        # Expert disagreement must fail loud.
        bad_w2_mcg = w2_mcg.clone()
        bad_w2_mcg[5, 0] = 0
        with self.assertRaises(RuntimeError):
            sfl.vectorized_codebook_flags(w13_mcg, w13_mul1, bad_w2_mcg, w2_mul1)

        # Lazy inners: 0 eager calls, exact shared_suh, negative index, clear_cache().
        calls = []

        def fake_make_linear(trellis, suh, svh, mcg, mul1):
            calls.append((trellis.data_ptr(), mcg is not None, mul1 is not None))
            return types.SimpleNamespace(trellis=trellis, suh=suh, svh=svh, mcg=mcg is not None, mul1=mul1 is not None, K=2)

        suh = torch.randn((n_exp, 2, 32), dtype=torch.float16)
        suh[3, 1].copy_(suh[3, 0])  # expert 3 shares gate/up suh
        lay = types.SimpleNamespace(
            w13_trellis=torch.empty((n_exp, 2, 2, 2, 32), dtype=torch.int16),
            w13_suh=suh,
            w13_svh=torch.empty((n_exp, 2, 32), dtype=torch.float16),
            w13_mcg=w13_mcg,
            w13_mul1=w13_mul1,
            w2_trellis=torch.empty((n_exp, 2, 2, 32), dtype=torch.int16),
            w2_suh=torch.empty((n_exp, 32), dtype=torch.float16),
            w2_svh=torch.empty((n_exp, 32), dtype=torch.float16),
            w2_mcg=w2_mcg,
            w2_mul1=w2_mul1,
        )
        shared_gpu = (lay.w13_suh[:, 0] == lay.w13_suh[:, 1]).all(dim=-1)
        inners = sfl._LazyExl3Inners(lay, n_exp, fake_make_linear, flags, shared_suh_gpu=shared_gpu)
        self.assertEqual(len(inners), n_exp)
        self.assertTrue(bool(inners))
        self.assertEqual(len(calls), 0)  # zero eager LinearEXL3 objects

        p3 = inners[3]
        self.assertTrue(p3["_exl3_gate_up_shared_suh"])
        self.assertEqual(len(calls), 3)
        self.assertIs(inners[3], p3)  # cached
        self.assertEqual(len(calls), 3)
        p_last = inners[-1]
        self.assertFalse(p_last["_exl3_gate_up_shared_suh"])
        self.assertEqual(len(calls), 6)
        self.assertEqual(inners.clear_cache(), 2)
        self.assertEqual(len(inners._cache), 0)

    def test_fast_process_weights_sets_mixed_k_and_k_d(self) -> None:
        # Exercise fast_process_weights_after_loading directly with mixed-K (_exl3_bits=3, _exl3_bits_d=2)
        # so regression of layer._exl3_k_d (needed by moe_prefill_tc and p2b_coop_df) is impossible.
        class _FakeTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.device = types.SimpleNamespace(index=0)

            def __getitem__(self, item):
                return self

            def __eq__(self, other):
                return self

            def all(self, dim=None):
                return self

        class _FakeExl3MoEMethod:
            def __init__(self, bits, bits_d=None):
                self.bits = bits
                if bits_d is not None:
                    self.bits_d = bits_d
                self.quant_config = types.SimpleNamespace(bits=bits)
                self._logged = False

            def _load_exl3(self, *args, **kwargs):
                pass

            def process_weights_after_loading(self, layer):
                pass

        fake_exl3 = types.ModuleType("vllm_exl3.exl3")
        fake_exl3.Exl3MoEMethod = _FakeExl3MoEMethod
        fake_exl3.get_moe_kernel_backend = lambda: "native"
        fake_exl3.fused_moe_enabled = lambda: True
        fake_exl3.native_moe_kernel_available = lambda: True
        fake_exl3._exllamav3_moe_available = lambda: False
        fake_exl3.load_exllamav3_ext = lambda: types.SimpleNamespace(exl3_moe_max_concurrency=lambda idx: 8)
        fake_exl3._FUSED_TEMP_CACHE = {}
        fake_exl3.build_exl3_fused_state = types.SimpleNamespace(_dsv41_lazy_temps=True)
        fake_exl3._check_moe_codebook_markers = lambda *a, **k: None
        fake_exl3.make_linear_exl3 = lambda *a, **k: None
        fake_exl3.logger = types.SimpleNamespace(info=lambda *a, **k: None)

        fake_vllm_exl3 = types.ModuleType("vllm_exl3")
        fake_vllm_exl3.exl3 = fake_exl3

        fake_pkgs = {
            "vllm_exl3": fake_vllm_exl3,
            "vllm_exl3.exl3": fake_exl3,
        }
        if not HAS_TORCH:
            fake_pkgs["torch"] = types.ModuleType("torch")

        saved_mods = {k: sys.modules.get(k) for k in fake_pkgs}
        orig_vec = sfl.vectorized_codebook_flags
        orig_ptrs = sfl.build_strided_exl3_ptrs
        orig_env = os.environ.get("DSV41_FAST_LOAD")
        try:
            sys.modules.update(fake_pkgs)
            os.environ["DSV41_FAST_LOAD"] = "1"
            sfl.vectorized_codebook_flags = lambda *a, **k: (True, False, True, False, True, False)
            sfl.build_strided_exl3_ptrs = lambda layer, n_exp: {"ok": True}
            status = sfl.install_exl3_fast_load()
            self.assertEqual(status, "exl3 async+lazy")

            def _make_layer(bits: int, bits_d: int | None):
                lay = types.SimpleNamespace(
                    w13_trellis=_FakeTensor((4, 2, 1, 1, 32)),
                    w13_suh=_FakeTensor((4, 2, 32)),
                    w13_svh=_FakeTensor((4, 2, 32)),
                    w13_mcg=_FakeTensor((4, 2, 1)),
                    w13_mul1=_FakeTensor((4, 2, 1)),
                    w2_trellis=_FakeTensor((4, 1, 1, 32)),
                    w2_suh=_FakeTensor((4, 32)),
                    w2_svh=_FakeTensor((4, 32)),
                    w2_mcg=_FakeTensor((4, 1)),
                    w2_mul1=_FakeTensor((4, 1)),
                    _exl3_bits=bits,
                    _exl3_hidden_size=5120,
                    _exl3_intermediate_local=768,
                )
                if bits_d is not None:
                    lay._exl3_bits_d = bits_d
                return lay

            mixed_layer = _make_layer(3, 2)
            _FakeExl3MoEMethod(3, 2).process_weights_after_loading(mixed_layer)
            self.assertEqual(mixed_layer._exl3_k, 3)
            self.assertEqual(mixed_layer._exl3_k_d, 2)
            self.assertEqual(mixed_layer._exl3_fused_concurrency, 8)
            self.assertIsNone(mixed_layer._exl3_fused_temps)
            self.assertEqual(mixed_layer._dsv41_temps_key, (str(mixed_layer.w13_trellis.device), 5120, 768, 8))

            uniform_layer = _make_layer(2, None)
            _FakeExl3MoEMethod(2, None).process_weights_after_loading(uniform_layer)
            self.assertEqual(uniform_layer._exl3_k, 2)
            self.assertEqual(uniform_layer._exl3_k_d, 2)
        finally:
            sfl.vectorized_codebook_flags = orig_vec
            sfl.build_strided_exl3_ptrs = orig_ptrs
            if orig_env is None:
                os.environ.pop("DSV41_FAST_LOAD", None)
            else:
                os.environ["DSV41_FAST_LOAD"] = orig_env
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TrackA2KvPlannerAndBootCacheTests(unittest.TestCase):
    def test_spec_and_config_cache_keys_distinguish_params(self) -> None:
        s1 = types.SimpleNamespace(block_size=64, page_size_bytes=37440, sliding_window=128)
        s2 = types.SimpleNamespace(block_size=64, page_size_bytes=37440, sliding_window=128)
        s3 = types.SimpleNamespace(block_size=64, page_size_bytes=37440, sliding_window=256)
        self.assertEqual(skv.spec_cache_key(s1), skv.spec_cache_key(s2))
        self.assertNotEqual(skv.spec_cache_key(s1), skv.spec_cache_key(s3))

        # Regression for #128: heterogeneous UniformTypeKVCacheSpecs sub-specs with None vs str/int
        # fields must produce deterministic hashable keys without TypeError in sorted().
        leaf_a = types.SimpleNamespace(block_size=64, page_size_bytes=37440, tag=None, sliding_window=128)
        leaf_b = types.SimpleNamespace(block_size=64, page_size_bytes=37440, tag="mla", sliding_window=None)
        u_ab = types.SimpleNamespace(
            first_spec=leaf_a,
            kv_cache_specs={"a": leaf_a, "b": leaf_b},
        )
        u_ba = types.SimpleNamespace(
            first_spec=leaf_a,
            kv_cache_specs={"b": leaf_b, "a": leaf_a},
        )
        self.assertEqual(skv.spec_cache_key(u_ab), skv.spec_cache_key(u_ba))

        cfg1 = types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=500000),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=4),
            cache_config=types.SimpleNamespace(block_size=64, cache_dtype="fp8_ds_mla", enable_prefix_caching=True, prefix_cache_retention_interval=4096),
            parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1, tensor_parallel_size=2),
        )
        cfg2 = types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=500000),
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=4),
            cache_config=types.SimpleNamespace(block_size=64, cache_dtype="fp8_ds_mla", enable_prefix_caching=True, prefix_cache_retention_interval=8192),
            parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1, tensor_parallel_size=2),
        )
        self.assertNotEqual(skv.config_cache_key(cfg1), skv.config_cache_key(cfg2))

    def test_kv_planner_memoization_bit_exact_and_reduces_calls(self) -> None:
        eval_calls = {"n": 0}

        class FakeUniformSpec:
            def __init__(self, specs: dict):
                self.kv_cache_specs = specs
                self.first_spec = next(iter(specs.values()))
                self.page_size_bytes = sum(s.page_size_bytes for s in specs.values())

            def max_memory_usage_pages(self, cfg):
                return max(
                    (s.max_memory_usage_bytes(cfg) + s.page_size_bytes - 1) // s.page_size_bytes
                    for s in self.kv_cache_specs.values()
                )

        class FakeLeafSpec:
            def __init__(self, page_size_bytes: int, block_size: int, sliding_window: int | None):
                self.page_size_bytes = page_size_bytes
                self.block_size = block_size
                self.sliding_window = sliding_window

            def max_memory_usage_bytes(self, cfg):
                eval_calls["n"] += 1
                if self.sliding_window:
                    pages = (cfg.model_config.max_model_len // cfg.cache_config.prefix_cache_retention_interval) * 2 + 15
                    return pages * self.page_size_bytes
                return self.page_size_bytes * (cfg.model_config.max_model_len // self.block_size)

        # Install into a fake vllm.v1.core.kv_cache_utils module
        fake_kvu = types.ModuleType("vllm.v1.core.kv_cache_utils")
        fake_kvu.UniformTypeKVCacheSpecs = FakeUniformSpec
        fake_kvu.cdiv = lambda a, b: (a + b - 1) // b
        fake_kvu._pool_bytes_per_block = lambda gs: max(g.kv_cache_spec.page_size_bytes for g in gs)

        def stock_mem(cfg, groups):
            bpb = fake_kvu._pool_bytes_per_block(groups)
            tot = 0
            for g in groups:
                s = g.kv_cache_spec
                if isinstance(s, FakeUniformSpec):
                    tot += s.max_memory_usage_pages(cfg)
                else:
                    tot += fake_kvu.cdiv(s.max_memory_usage_bytes(cfg), s.page_size_bytes)
            return bpb * tot

        fake_kvu._max_memory_usage_bytes_from_groups = stock_mem

        saved_mods = {}
        for mn in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.kv_cache_utils"):
            saved_mods[mn] = sys.modules.get(mn)
        try:
            sys.modules["vllm"] = types.ModuleType("vllm")
            sys.modules["vllm.v1"] = types.ModuleType("vllm.v1")
            sys.modules["vllm.v1.core"] = types.ModuleType("vllm.v1.core")
            sys.modules["vllm.v1.core"].kv_cache_utils = fake_kvu
            sys.modules["vllm.v1.core.kv_cache_utils"] = fake_kvu

            orig_env = os.environ.get(skv.ENV_FLAG)
            os.environ[skv.ENV_FLAG] = "1"
            try:
                self.assertEqual(skv.install(), "armed")
            finally:
                if orig_env is None:
                    os.environ.pop(skv.ENV_FLAG, None)
                else:
                    os.environ[skv.ENV_FLAG] = orig_env

            cfg = types.SimpleNamespace(
                model_config=types.SimpleNamespace(max_model_len=500000),
                scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8192, max_num_seqs=4),
                cache_config=types.SimpleNamespace(block_size=64, cache_dtype="fp8_ds_mla", enable_prefix_caching=True, prefix_cache_retention_interval=4096),
                parallel_config=types.SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1, tensor_parallel_size=2),
            )
            # Simulate 43 SWA groups using exact PR #60996 strided slicing (pattern_repeats[i::num_groups])
            swa_names = [f"swa_{i}" for i in range(43)]
            swa_spec = FakeLeafSpec(37440, 64, 128)
            mla_spec = FakeLeafSpec(37440, 128, None)
            idx_spec = FakeLeafSpec(8640, 128, None)
            for repeats in range(1, 44):
                n_swa_g = (43 + repeats - 1) // repeats
                groups = []
                for gi in range(n_swa_g):
                    g_names = swa_names[gi::n_swa_g]
                    groups.append(types.SimpleNamespace(
                        layer_names=g_names,
                        kv_cache_spec=FakeUniformSpec({n: swa_spec for n in g_names}),
                    ))
                groups.append(types.SimpleNamespace(
                    layer_names=["mla_2", "idx_2"],
                    kv_cache_spec=FakeUniformSpec({"mla_2": mla_spec, "idx_2": idx_spec}),
                ))
                got = fake_kvu._max_memory_usage_bytes_from_groups(cfg, groups)
                # Verify exact equality against stock_mem
                before = eval_calls["n"]
                want = stock_mem(cfg, groups)
                eval_calls["n"] = before  # exclude reference check from memo counter
                self.assertEqual(got, want, f"mismatch at repeats={repeats}")

            stats = fake_kvu._max_memory_usage_bytes_from_groups._dsv41_stats
            self.assertEqual(stats["calls"], 43)
            self.assertGreaterEqual(stats["group_hits"], 25)
            # Only 3 unique leaf specs (swa, mla, idx) evaluated across all 43 x 43 = ~1,850 layer refs!
            self.assertEqual(stats["leaf_evals"], 3)
            self.assertEqual(eval_calls["n"], 3)
        finally:
            for mn, prev in saved_mods.items():
                if prev is None:
                    sys.modules.pop(mn, None)
                else:
                    sys.modules[mn] = prev

    def test_boot_selftest_cache_hit_miss_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "patch"
            mdir = root / "model"
            cdir = root / "cache"
            pdir.mkdir()
            mdir.mkdir()
            (pdir / "a.py").write_text("x = 1\n", encoding="utf-8")
            (mdir / "config.json").write_text('{"bits": 2}\n', encoding="utf-8")

            env1: dict[str, str] = {}
            hit1, sig1, sp1 = sbc.apply_env_overrides(
                cache_dir=cdir, patch_dir=pdir, image_id="img001", model_path=str(mdir), env=env1
            )
            self.assertFalse(hit1)
            self.assertEqual(env1, {})

            sbc.write_sentinel(sig1, sp1)
            env2 = {"DSV41_MOE_PREP_VERIFY": "9"}  # explicit user override must win
            hit2, sig2, _ = sbc.apply_env_overrides(
                cache_dir=cdir, patch_dir=pdir, image_id="img001", model_path=str(mdir), env=env2
            )
            self.assertTrue(hit2)
            self.assertEqual(sig1, sig2)
            self.assertEqual(env2["DSV41_MOE_PREFILL_TC_VERIFY"], "0")
            self.assertEqual(env2["DSV41_MOE_PREP_VERIFY"], "9")

            # Editing 1 byte of ANY patch file invalidates immediately.
            (pdir / "a.py").write_text("x = 2\n", encoding="utf-8")
            env3: dict[str, str] = {}
            hit3, sig3, _ = sbc.apply_env_overrides(
                cache_dir=cdir, patch_dir=pdir, image_id="img001", model_path=str(mdir), env=env3
            )
            self.assertFalse(hit3)
            self.assertNotEqual(sig3, sig1)
            self.assertEqual(env3, {})

    def test_boot_selftest_cache_ignores_dotfiles_and_model_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "patch"
            mdir = root / "model"
            pdir.mkdir()
            mdir.mkdir()
            (pdir / "a.py").write_text("x = 1\n", encoding="utf-8")
            (mdir / "config.json").write_text('{"bits": 2}\n', encoding="utf-8")

            sig_clean = sbc.compute_boot_signature(image_id="img", model_path=str(mdir), patch_dir=pdir)
            # Worker writes .patch_sha into patch_dir; signature must match head byte-for-byte.
            (pdir / ".patch_sha").write_text("deadbeef\n", encoding="utf-8")
            (pdir / ".hidden_dir").mkdir()
            (pdir / ".hidden_dir" / "junk.txt").write_text("ignored\n", encoding="utf-8")
            sig_with_dots = sbc.compute_boot_signature(image_id="img", model_path=str(mdir), patch_dir=pdir)
            self.assertEqual(sig_clean, sig_with_dots)

            # MODEL_PATH must not be consulted (only DSV41_SERVE_MODEL or argv).
            self.assertEqual(sbc._detect_model_path(argv=["vllm"], env={"MODEL_PATH": "/bad"}), "")
            self.assertEqual(
                sbc._detect_model_path(argv=["vllm"], env={"DSV41_SERVE_MODEL": "/ok", "MODEL_PATH": "/bad"}),
                "/ok",
            )


class TrackA3HeadlessAndB2aVisionTests(unittest.TestCase):
    def test_headless_inproc_eligibility_and_purge(self) -> None:
        ok_exec = types.SimpleNamespace(
            monitor_workers=False,
            parallel_config=types.SimpleNamespace(node_rank_within_dp=1, local_world_size=1, data_parallel_size_local=1),
        )
        self.assertTrue(uhe._is_eligible_inproc_headless(ok_exec))

        head_exec = types.SimpleNamespace(
            monitor_workers=False,
            parallel_config=types.SimpleNamespace(node_rank_within_dp=0, local_world_size=1, data_parallel_size_local=1),
        )
        self.assertFalse(uhe._is_eligible_inproc_headless(head_exec))

        multi_gpu_exec = types.SimpleNamespace(
            monitor_workers=False,
            parallel_config=types.SimpleNamespace(node_rank_within_dp=1, local_world_size=2, data_parallel_size_local=1),
        )
        self.assertFalse(uhe._is_eligible_inproc_headless(multi_gpu_exec))

        monitored_exec = types.SimpleNamespace(
            monitor_workers=True,
            parallel_config=types.SimpleNamespace(node_rank_within_dp=1, local_world_size=1, data_parallel_size_local=1),
        )
        self.assertFalse(uhe._is_eligible_inproc_headless(monitored_exec))

        w = uhe._NullReadyWriter()
        w.send({"status": "READY"})
        w.close()
        self.assertTrue(w.closed)
        self.assertEqual(len(w.messages), 1)

    def test_headless_inproc_raises_when_worker_exits_before_ready(self) -> None:
        class _DummyOmp:
            def __init__(self, cfg):
                self.cfg = cfg

            def configure_omp_envs(self, rank=0, local_rank=0):
                class _Ctx:
                    def __enter__(self_inner):
                        return None

                    def __exit__(self_inner, *exc):
                        return False

                return _Ctx()

        behavior = {"send_ready": False}

        class _FakeWorkerProc:
            READY_STR = "READY"

            @staticmethod
            def worker_main(**kwargs):
                rp = kwargs.pop("ready_pipe")
                if behavior["send_ready"]:
                    rp.send({"status": "READY"})
                rp.close()
                # Mirrors vLLM WorkerProc.worker_main catching Exception and returning None.
                return None

        class _FakeExecutor:
            def __init__(self):
                self.monitor_workers = False
                self.local_world_size = 1
                self.world_size = 2
                self.vllm_config = types.SimpleNamespace()
                self.parallel_config = types.SimpleNamespace(
                    node_rank_within_dp=1,
                    local_world_size=1,
                    data_parallel_size_local=1,
                    distributed_executor_backend="mp",
                )

            def _get_parallel_sizes(self):
                return (2, 1, 1)

            def _is_driver_worker(self, rank):
                return False

            def _init_executor(self):
                raise AssertionError("orig _init_executor should not be called")

            def start_worker_monitor(self, inline=False):
                raise AssertionError("orig start_worker_monitor should not be called")

        fake_mpe = types.ModuleType("vllm.v1.executor.multiproc_executor")
        fake_mpe.MultiprocExecutor = _FakeExecutor
        fake_mpe.WorkerProc = _FakeWorkerProc
        fake_mpe.OMPProcessManager = _DummyOmp
        fake_mpe.set_multiprocessing_worker_envs = lambda n: None
        fake_mpe.get_distributed_init_method = lambda ip, port: f"tcp://{ip}:{port}"
        fake_mpe.get_file_store_init_method = lambda: "file:///tmp/x"
        fake_mpe.get_open_port = lambda: 12345

        fake_pkgs = {
            "vllm": types.ModuleType("vllm"),
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.executor": types.ModuleType("vllm.v1.executor"),
            "vllm.v1.executor.multiproc_executor": fake_mpe,
        }
        saved_mods = {k: sys.modules.get(k) for k in fake_pkgs}
        orig_env = os.environ.get("DSV41_HEADLESS_INPROC")
        try:
            sys.modules.update(fake_pkgs)
            os.environ["DSV41_HEADLESS_INPROC"] = "1"
            self.assertEqual(uhe.install_headless_inproc(), "armed")

            ex_fail = _FakeExecutor()
            ex_fail._init_executor()
            with self.assertRaises(RuntimeError):
                ex_fail.start_worker_monitor(inline=True)

            behavior["send_ready"] = True
            ex_ok = _FakeExecutor()
            ex_ok._init_executor()
            ex_ok.start_worker_monitor(inline=True)
        finally:
            if orig_env is None:
                os.environ.pop("DSV41_HEADLESS_INPROC", None)
            else:
                os.environ["DSV41_HEADLESS_INPROC"] = orig_env
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_odirect_coload_routes_pure_vision_shard_to_local_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_vis = root / "model-00001-of-00003.safetensors"
            p_t1 = root / "model-00002-of-00003.safetensors"
            p_t2 = root / "model-00003-of-00003.safetensors"
            _write_fake_safetensors(p_vis, {"vision.blocks.0.w": ("BF16", [64], 128), "aligner.w": ("BF16", [64], 128)})
            _write_fake_safetensors(p_t1, {"layers.0.attn.wq": ("BF16", [64], 128)})
            _write_fake_safetensors(p_t2, {"layers.1.attn.wq": ("BF16", [64], 128)})

            fake_ps = types.ModuleType("vllm.distributed.parallel_state")
            fake_tp = types.SimpleNamespace(
                world_size=2,
                rank_in_group=1,
                device_communicator=types.SimpleNamespace(
                    pynccl_comm=types.SimpleNamespace(disabled=False)
                ),
            )
            fake_ps.get_tp_group = lambda: fake_tp
            fake_pkgs = {
                "vllm": types.ModuleType("vllm"),
                "vllm.distributed": types.ModuleType("vllm.distributed"),
                "vllm.distributed.parallel_state": fake_ps,
            }
            saved_mods = {k: sys.modules.get(k) for k in fake_pkgs}
            orig_agree = odl._coload_agree
            orig_open = os.open
            orig_pread = odl._pread_all
            saved_env = {k: os.environ.get(k) for k in ("DSV41_ODIRECT_COLOAD", "DSV41_VISION_RANK0_ONLY", "LANGUAGE_MODEL_ONLY", "MM_ENCODER_TP_MODE")}
            try:
                sys.modules.update(fake_pkgs)
                os.environ["DSV41_ODIRECT_COLOAD"] = "1"
                os.environ["DSV41_VISION_RANK0_ONLY"] = "1"
                os.environ["LANGUAGE_MODEL_ONLY"] = "0"
                os.environ["MM_ENCODER_TP_MODE"] = "data"
                odl._coload_agree = lambda tp_group, eligible, ok: True
                # Strip O_DIRECT during probe so tmpfs works in unit test.
                os.open = lambda path, flags, *a, **k: orig_open(path, flags & ~getattr(os, "O_DIRECT", 0), *a, **k)
                odl._pread_all = lambda fd, addr, length, offset, fsize: length

                res = odl._try_setup_coload(
                    [str(p_vis), str(p_t1), str(p_t2)],
                    engram_disk=False,
                    should_skip=lambda name, ids: False,
                    local_expert_ids=None,
                    dtype_map={"BF16": "bf16"},
                )
                self.assertIsNotNone(res)
                _, _, pairs, local_files = res
                self.assertEqual(len(pairs), 1)
                pair_paths = {pairs[0][0]["path"], pairs[0][1]["path"]}
                self.assertEqual(pair_paths, {str(p_t1), str(p_t2)})
                self.assertIn(str(p_vis), local_files)
                self.assertNotIn(str(p_vis), pair_paths)
            finally:
                odl._coload_agree = orig_agree
                os.open = orig_open
                odl._pread_all = orig_pread
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                for k, v in saved_mods.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

    def test_odirect_iter_shard_cuda_event_sync_on_pinned_buffers(self) -> None:
        # Verify iter_shard_odirect synchronizes slot_evts[next_slot] BEFORE overwriting a pinned
        # slot on chunk 2 and synchronizes default_stream before returning across shards.
        events_log: list[str] = []

        class _FakeStream:
            def synchronize(self):
                events_log.append("stream_sync")

        class _FakeEvent:
            _seq = 0

            def __init__(self):
                self.id = _FakeEvent._seq
                _FakeEvent._seq += 1

            def record(self, stream):
                events_log.append(f"record_{self.id}")

            def synchronize(self):
                events_log.append(f"evt_sync_{self.id}")

        class _FakeTensor:
            is_cuda = False

            def __init__(self, slot_id):
                self.slot_id = slot_id

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = _FakeTensor
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda: _FakeStream(),
            Event=_FakeEvent,
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "three_chunks.safetensors"
            # 3 tensors of 12 KiB each with win_size=16 KiB: every chunk fits in win_size
            # (non-big, uses pinned bufs[0]/bufs[1]) while no two adjacent tensors share one window.
            _write_fake_safetensors(
                p,
                {
                    "layers.0.a": ("U8", [12288], 12288),
                    "layers.0.b": ("U8", [12288], 12288),
                    "layers.0.c": ("U8", [12288], 12288),
                },
            )
            saved_torch = sys.modules.get("torch")
            orig_open = os.open
            orig_pread = odl._pread_all
            orig_yield = odl._yield_chunk_from_u8
            try:
                sys.modules["torch"] = fake_torch
                os.open = lambda path, flags, *a, **k: orig_open(path, flags & ~getattr(os, "O_DIRECT", 0), *a, **k)

                def _fake_pread(fd, addr, length, offset, fsize):
                    events_log.append(f"pread_slot_{addr}")
                    return length

                def _fake_yield(u8_buf, data_base, w_start, c_ents, dtype_map):
                    events_log.append(f"yield_slot_{u8_buf.slot_id}")
                    for ent in c_ents:
                        yield ent[0], u8_buf

                odl._pread_all = _fake_pread
                odl._yield_chunk_from_u8 = _fake_yield
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    out = list(
                        odl.iter_shard_odirect(
                            str(p),
                            [_FakeTensor(0), _FakeTensor(1)],
                            [0, 1],
                            pool,
                            engram_disk=False,
                            should_skip=lambda n, ids: False,
                            local_expert_ids=None,
                            dtype_map={"U8": "u8"},
                            win_size=16384,
                        )
                    )
                self.assertEqual([n for n, _ in out], ["layers.0.a", "layers.0.b", "layers.0.c"])
                # Chunk 0 yields slot 0 -> records event 0 -> before chunk 2 preads slot 0,
                # evt_sync_0 MUST precede the second pread_slot_0!
                first_record_0 = events_log.index("record_0")
                evt_sync_0 = events_log.index("evt_sync_0")
                pread_slot_0_indices = [i for i, e in enumerate(events_log) if e == "pread_slot_0"]
                self.assertGreaterEqual(len(pread_slot_0_indices), 2, events_log)
                second_pread_0 = pread_slot_0_indices[1]
                self.assertLess(first_record_0, evt_sync_0, events_log)
                self.assertLess(evt_sync_0, second_pread_0, events_log)
                # Final stream_sync MUST happen before returning.
                self.assertEqual(events_log[-1], "stream_sync", events_log)
            finally:
                odl._pread_all = orig_pread
                odl._yield_chunk_from_u8 = orig_yield
                os.open = orig_open
                if saved_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = saved_torch

    def test_vision_rank0_env_guard_and_pure_shard_check(self) -> None:
        self.assertTrue(vr0.enabled({"DSV41_VISION_RANK0_ONLY": "1", "LANGUAGE_MODEL_ONLY": "0", "MM_ENCODER_TP_MODE": "data"}))
        self.assertFalse(vr0.enabled({"DSV41_VISION_RANK0_ONLY": "1", "LANGUAGE_MODEL_ONLY": "1", "MM_ENCODER_TP_MODE": "data"}))
        self.assertFalse(vr0.enabled({"DSV41_VISION_RANK0_ONLY": "1", "LANGUAGE_MODEL_ONLY": "0", "MM_ENCODER_TP_MODE": "weights"}))
        self.assertFalse(vr0.enabled({"DSV41_VISION_RANK0_ONLY": "0", "MM_ENCODER_TP_MODE": "data"}))

        with tempfile.TemporaryDirectory() as td:
            p_vis = Path(td) / "vis.safetensors"
            p_mix = Path(td) / "mix.safetensors"
            _write_fake_safetensors(p_vis, {
                "vision.blocks.0.w": ("BF16", [4], 8),
                "aligner.w1.weight": ("BF16", [4], 8),
            })
            _write_fake_safetensors(p_mix, {
                "vision.blocks.0.w": ("BF16", [4], 8),
                "embed.weight": ("BF16", [4], 8),
            })
            self.assertTrue(vr0.is_pure_vision_shard(str(p_vis)))
            self.assertFalse(vr0.is_pure_vision_shard(str(p_mix)))

    @unittest.skipUnless(HAS_TORCH, "torch not installed on host")
    def test_vision_broadcast_embeddings_bitwise_roundtrip(self) -> None:
        wire: dict[str, object] = {}

        class MockTPGroup:
            def __init__(self, rank: int):
                self.rank_in_group = rank

            def broadcast_object(self, obj=None, src=0):
                if self.rank_in_group == src:
                    wire["obj"] = obj
                    return obj
                return wire["obj"]

            def broadcast(self, tensor, src=0):
                if self.rank_in_group == src:
                    wire["tensor"] = tensor.clone()
                else:
                    tensor.copy_(wire["tensor"])
                return tensor

        e1 = torch.randn((144, 64), dtype=torch.bfloat16)
        e2 = torch.randn((256, 64), dtype=torch.bfloat16)
        out0 = vr0.broadcast_embeddings_from_rank0((e1, e2), MockTPGroup(0), device="cpu")
        out1 = vr0.broadcast_embeddings_from_rank0(None, MockTPGroup(1), device="cpu")
        self.assertEqual(len(out0), 2)
        self.assertEqual(len(out1), 2)
        self.assertTrue(torch.equal(out0[0], out1[0]))
        self.assertTrue(torch.equal(out0[1], out1[1]))

        # Empty list roundtrip
        wire.clear()
        self.assertEqual(vr0.broadcast_embeddings_from_rank0([], MockTPGroup(0), device="cpu"), ())
        self.assertEqual(vr0.broadcast_embeddings_from_rank0(None, MockTPGroup(1), device="cpu"), ())


class RunShAndHygieneTests(unittest.TestCase):
    def test_run_sh_syntax_and_no_arbitrary_limits(self) -> None:
        subprocess.run(["bash", "-n", str(ROOT / "run.sh")], check=True)

        # Sec 9: MAX_NUM_SEQS > 4 and k > 5 must pass VALIDATE_ONLY=1 without FORCE_UNSAFE_CTX=1.
        env = dict(os.environ)
        env.pop("FORCE_UNSAFE_CTX", None)
        env.update({
            "VALIDATE_ONLY": "1",
            "MAX_NUM_SEQS": "8",
            "NUM_SPECULATIVE_TOKENS": "10",
            "NUM_SPECULATIVE_TOKENS_PER_BATCH": "0",
        })
        r1 = subprocess.run(["bash", str(ROOT / "run.sh")], env=env, capture_output=True, text=True)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("seqs=8 spec_tokens=10", r1.stdout)

        # Per-batch tiers with k > 5 must also pass.
        env2 = dict(os.environ)
        env2.pop("FORCE_UNSAFE_CTX", None)
        env2.update({
            "VALIDATE_ONLY": "1",
            "MAX_NUM_SEQS": "4",
            "NUM_SPECULATIVE_TOKENS_PER_BATCH": "1-2:10,3-4:7",
        })
        r2 = subprocess.run(["bash", str(ROOT / "run.sh")], env=env2, capture_output=True, text=True)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("[1,2,10],[3,4,7]", r2.stdout)

    def test_new_patch_env_vars_forwarded_in_run_sh(self) -> None:
        run_txt = (ROOT / "run.sh").read_text(encoding="utf-8")
        m = re.search(r"FORWARD_ENVS=\((.*?)\n\)", run_txt, re.S)
        self.assertIsNotNone(m)
        fwd = {line.strip().split("=", 1)[0] for line in m.group(1).splitlines() if "=" in line}
        for name in (
            "DSV41_FAST_LOAD",
            "DSV41_FAST_KV_PLANNER",
            "DSV41_BOOT_SELFTEST_CACHE",
            "DSV41_IMAGE_ID",
            "DSV41_SERVE_MODEL",
            "DSV41_HEADLESS_INPROC",
            "DSV41_POST_CAPTURE_TRIM",
            "DSV41_VISION_RANK0_ONLY",
            "DSV41_VISION_LAZY_LOAD",
            "DSV41_STARTUP_ZYGOTE",
            "DSV41_DIRECT_LOADER",
            "DSV41_NVME_KV_OFFLOAD",
            "DSV41_NVME_KV_DIR",
            "DSV41_NVME_KV_MAX_GB",
        ):
            self.assertIn(name, fwd, f"missing {name} from FORWARD_ENVS in run.sh")

    def test_run_sh_ssh_mux_path_under_unix_path_max(self) -> None:
        run_txt = (ROOT / "run.sh").read_text(encoding="utf-8")
        m = re.search(r"init_ssh_mux\(\)\s*\{.*?\n\}", run_txt, re.S)
        self.assertIsNotNone(m)
        script = f'WORKER_HOST="spark2"\n{m.group(0)}\ninit_ssh_mux\nprintf "%s" "$SSH_MUX_SOCK"\n'
        r = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
        sock = r.stdout
        self.assertTrue(sock.startswith("/tmp/dsv41-ssh-"), sock)
        self.assertLess(len(sock.encode("utf-8")), 108, f"SSH_MUX_SOCK too long ({len(sock)}): {sock}")

    def test_zero_em_dashes_in_new_files(self) -> None:
        new_files = [
            PATCH / "startup_fast_load.py",
            PATCH / "startup_kv_planner_fast.py",
            PATCH / "startup_boot_cache.py",
            PATCH / "startup_zygote.py",
            PATCH / "dsv41_direct_loader.cpp",
            PATCH / "uma_headless_exec.py",
            PATCH / "vision_rank0_only.py",
            PATCH / "nvme_kv_odirect_connector.py",
            ROOT / "NOTICE",
            ROOT / "tests" / "test_perf7_startup_uma.py",
        ]
        for p in new_files:
            self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), f"em dash found in {p}")


class Wave2StartupUmaKvTests(unittest.TestCase):
    def test_startup_zygote_decision_and_argv(self) -> None:
        # Head serve vs headless worker vs utility scripts
        self.assertTrue(szg.is_head_serve_argv(["/usr/local/bin/vllm", "serve", "model"]))
        self.assertFalse(szg.is_head_serve_argv(["/usr/local/bin/vllm", "serve", "model", "--headless"]))
        self.assertFalse(szg.is_head_serve_argv(["python3", "-c", "print(1)"]))

        # EngineCore direct CoW fork only when CUDA is clean and single-threaded
        self.assertEqual(
            szg.choose_mp_method(cuda_init=False, active_threads=1, has_zygote=False, in_enginecore=True),
            "fork",
        )
        self.assertEqual(
            szg.choose_mp_method(cuda_init=True, active_threads=1, has_zygote=False, in_enginecore=True),
            "spawn",
        )
        self.assertEqual(
            szg.choose_mp_method(cuda_init=False, active_threads=2, has_zygote=False, in_enginecore=True),
            "spawn",
        )
        # Head APIServer uses forkserver when zygote is running
        self.assertEqual(
            szg.choose_mp_method(cuda_init=False, active_threads=3, has_zygote=True, in_enginecore=False),
            "forkserver",
        )
        self.assertEqual(
            szg.choose_mp_method(cuda_init=False, active_threads=1, has_zygote=False, in_enginecore=False),
            "spawn",
        )
        self.assertIsInstance(szg.nvidia_fds(), list)

    def test_startup_zygote_preserves_forkserver_for_enginecore_sentinel(self) -> None:
        # Regression for #138: forkserver owns EngineCore's popen_forkserver sentinel pipe;
        # shutdown_idle_forkserver() must NOT close alive_fd or SIGTERM forkserver while serving.
        from multiprocessing import forkserver

        r_fd, w_fd = os.pipe()
        fake_srv = types.SimpleNamespace(
            _forkserver_pid=999999,
            _forkserver_alive_fd=w_fd,
            _forkserver_address="/tmp/fake-fs",
        )
        orig_srv = getattr(forkserver, "_forkserver", None)
        orig_kill = os.kill
        orig_started = szg._STATE["zygote_started"]
        killed = []
        try:
            forkserver._forkserver = fake_srv
            szg._STATE["zygote_started"] = True
            os.kill = lambda pid, sig: killed.append((pid, sig))
            self.assertFalse(szg.shutdown_idle_forkserver())
            self.assertEqual(killed, [])
            self.assertEqual(fake_srv._forkserver_pid, 999999)
            self.assertEqual(fake_srv._forkserver_alive_fd, w_fd)
            self.assertTrue(szg._STATE["zygote_started"])
        finally:
            forkserver._forkserver = orig_srv
            os.kill = orig_kill
            szg._STATE["zygote_started"] = orig_started
            os.close(w_fd)
            os.close(r_fd)

    def test_direct_loader_cpp_compile_and_cpu_manifest_parity(self) -> None:
        import ctypes

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "so"
            so_path = sfl.prebuild_direct_loader(out_dir, sfl.DIRECT_CPP)
            self.assertTrue(so_path.is_file())
            lib = ctypes.CDLL(str(so_path))
            lib.dsv41_direct_loader_abi_version.restype = ctypes.c_int
            self.assertEqual(int(lib.dsv41_direct_loader_abi_version()), 1)

            # Build deterministic synthetic shard covering FULL, COL_TP, ROW_TP, SCALAR_I32.
            shard_path = Path(td) / "shard0.bin"
            full_src = bytes(range(64))
            # COL_TP: dim0=4, dim1=6, elem_bytes=2 -> row_bytes=12, total=48 bytes
            col_src = bytes((i * 7 + 3) & 0xFF for i in range(48))
            # ROW_TP: dim0=4, dim1=3, elem_bytes=2 -> 24 bytes
            row_src = bytes((i * 11 + 5) & 0xFF for i in range(24))
            # SCALAR_I32: 4 bytes
            scalar_src = struct.pack("<i", -1234567)

            off_full = 0
            off_col = len(full_src)
            off_row = off_col + len(col_src)
            off_scalar = off_row + len(row_src)
            shard_path.write_bytes(full_src + col_src + row_src + scalar_src)

            for tp_rank in (0, 1):
                dst_full = ctypes.create_string_buffer(len(full_src))
                dst_col = ctypes.create_string_buffer(24)  # 4 * 3 * 2
                dst_row = ctypes.create_string_buffer(12)  # 2 * 3 * 2
                dst_scalar = ctypes.create_string_buffer(4)

                ops = b"".join([
                    sfl.pack_direct_slot_op(
                        shard_id=0, dst_param_id=0, file_off=off_full, nbytes=len(full_src),
                        dst_byte_off=0, shard_op=sfl.SHARD_OP_FULL, tp_rank=tp_rank, tp_size=2,
                        elem_bytes=1, dim0=1, dim1=1,
                    ),
                    sfl.pack_direct_slot_op(
                        shard_id=0, dst_param_id=1, file_off=off_col, nbytes=len(col_src),
                        dst_byte_off=0, shard_op=sfl.SHARD_OP_COL_TP, tp_rank=tp_rank, tp_size=2,
                        elem_bytes=2, dim0=4, dim1=6,
                    ),
                    sfl.pack_direct_slot_op(
                        shard_id=0, dst_param_id=2, file_off=off_row, nbytes=len(row_src),
                        dst_byte_off=0, shard_op=sfl.SHARD_OP_ROW_TP, tp_rank=tp_rank, tp_size=2,
                        elem_bytes=2, dim0=4, dim1=3,
                    ),
                    sfl.pack_direct_slot_op(
                        shard_id=0, dst_param_id=3, file_off=off_scalar, nbytes=4,
                        dst_byte_off=0, shard_op=sfl.SHARD_OP_SCALAR_I32, tp_rank=tp_rank, tp_size=2,
                        elem_bytes=4, dim0=1, dim1=1,
                    ),
                ])
                hdr = struct.pack("<8sIIIIQ", b"DSV41LM1", 1, tp_rank, 2, 4, 4)
                manifest = hdr + ops
                mbuf = ctypes.create_string_buffer(manifest, len(manifest))
                shard_arr = (ctypes.c_char_p * 1)(str(shard_path).encode("utf-8"))
                ptrs = (ctypes.c_uint64 * 4)(
                    ctypes.addressof(dst_full),
                    ctypes.addressof(dst_col),
                    ctypes.addressof(dst_row),
                    ctypes.addressof(dst_scalar),
                )
                scratch = ctypes.create_string_buffer(4096)
                ops_done = ctypes.c_uint64(0)
                bytes_copied = ctypes.c_uint64(0)

                rc = lib.dsv41_execute_manifest_cpu(
                    mbuf,
                    ctypes.c_size_t(len(manifest)),
                    shard_arr,
                    ctypes.c_uint32(1),
                    ptrs,
                    ctypes.c_uint32(4),
                    scratch,
                    ctypes.c_size_t(4096),
                    ctypes.byref(ops_done),
                    ctypes.byref(bytes_copied),
                )
                self.assertEqual(rc, 0)
                self.assertEqual(ops_done.value, 4)
                self.assertEqual(bytes_copied.value, 64 + 24 + 12 + 4)
                self.assertEqual(dst_full.raw, full_src)
                # Verify COL_TP row-by-row slice
                want_col = b"".join(
                    col_src[r * 12 + tp_rank * 6 : r * 12 + (tp_rank + 1) * 6] for r in range(4)
                )
                self.assertEqual(dst_col.raw, want_col)
                # Verify ROW_TP half-slice
                want_row = row_src[tp_rank * 12 : (tp_rank + 1) * 12]
                self.assertEqual(dst_row.raw, want_row)
                self.assertEqual(dst_scalar.raw, scalar_src)

    def test_direct_exl3_chunk_scatter_plan_entry(self) -> None:
        # Pure CPU verification of DirectExl3ChunkScatter.plan_entry across all EXL3 suffixes.
        class _FakeParam:
            def __init__(self, shape, dtype, elem_size, owner):
                self.shape = shape
                self.dtype = dtype
                self._es = elem_size
                self.is_cuda = True
                self._exl3_owner = owner

            def is_contiguous(self):
                return True

            def element_size(self):
                return self._es

            def stride(self):
                st = [1] * len(self.shape)
                for i in range(len(self.shape) - 2, -1, -1):
                    st[i] = st[i + 1] * self.shape[i + 1]
                return tuple(st)

            def data_ptr(self):
                return 0x100000

            @property
            def device(self):
                return "cuda:0"

        class _FakeOwner:
            def _map_global_expert_id_to_local_expert_id(self, eid: int) -> int:
                return eid if eid < 4 else -1

        owner = _FakeOwner()
        fake_lib = types.SimpleNamespace(dsv41_scatter_chunk_cuda=types.SimpleNamespace())
        dtype_map = {"I16": "i16", "F16": "f16", "I32": "i32"}
        params = {
            "layers.3.ffn.experts.w13_trellis": _FakeParam((4, 2, 8, 6, 32), "i16", 2, owner),
            "layers.3.ffn.experts.w13_suh": _FakeParam((4, 2, 128), "f16", 2, owner),
            "layers.3.ffn.experts.w13_svh": _FakeParam((4, 2, 64), "f16", 2, owner),
            "layers.3.ffn.experts.w13_mcg": _FakeParam((4, 2), "i32", 4, owner),
            "layers.3.ffn.experts.w2_trellis": _FakeParam((4, 4, 12, 32), "i16", 2, owner),
            "layers.3.ffn.experts.w2_suh": _FakeParam((4, 64), "f16", 2, owner),
            "layers.3.ffn.experts.w2_svh": _FakeParam((4, 128), "f16", 2, owner),
        }
        mapping = []
        for eid in range(6):
            mapping.append(("experts.w13_", f"experts.{eid}.w1.", eid, "w1"))
            mapping.append(("experts.w13_", f"experts.{eid}.w3.", eid, "w3"))
            mapping.append(("experts.w2_", f"experts.{eid}.w2.", eid, "w2"))
        exp_lookup, exp_fallback = sfl.build_expert_lookup(mapping)
        scatter = sfl.DirectExl3ChunkScatter(
            lib=fake_lib,
            params_dict=params,
            expert_mapping=mapping,
            exp_lookup=exp_lookup,
            exp_fallback=exp_fallback,
            resolve_tp_geom=lambda o, p: (1, 2),
        )
        self.assertTrue(scatter.active)

        # w1 trellis -> COL_TP (dim0=8, dim1=12, elem_bytes=32*2=64)
        op, pname, skip = scatter.plan_entry(
            "layers.3.ffn.experts.2.w1.trellis", "I16", [8, 12, 32], 128, 8 * 12 * 32 * 2, dtype_map
        )
        self.assertFalse(skip)
        self.assertEqual(pname, "layers.3.ffn.experts.w13_trellis")
        self.assertIsNotNone(op)
        unpacked = struct.unpack(sfl.DIRECT_OP_FMT, op)
        self.assertEqual(unpacked[5], sfl.SHARD_OP_COL_TP)
        self.assertEqual((unpacked[6], unpacked[7], unpacked[8], unpacked[9], unpacked[10]), (1, 2, 64, 8, 12))

        # w2 trellis -> ROW_TP (dim0=8, dim1=12*32=384, elem_bytes=2)
        op2, pname2, skip2 = scatter.plan_entry(
            "layers.3.ffn.experts.1.w2.trellis", "I16", [8, 12, 32], 0, 8 * 12 * 32 * 2, dtype_map
        )
        self.assertFalse(skip2)
        self.assertEqual(pname2, "layers.3.ffn.experts.w2_trellis")
        u2 = struct.unpack(sfl.DIRECT_OP_FMT, op2)
        self.assertEqual(u2[5], sfl.SHARD_OP_ROW_TP)
        self.assertEqual((u2[8], u2[9], u2[10]), (2, 8, 384))

        # w3 mcg -> SCALAR_I32
        op3, pname3, skip3 = scatter.plan_entry(
            "layers.3.ffn.experts.0.w3.mcg", "I32", [1], 0, 4, dtype_map
        )
        self.assertFalse(skip3)
        self.assertEqual(pname3, "layers.3.ffn.experts.w13_mcg")
        self.assertEqual(struct.unpack(sfl.DIRECT_OP_FMT, op3)[5], sfl.SHARD_OP_SCALAR_I32)

        # Remote EP expert (eid=5 -> local_id=-1) -> skipped cleanly
        op4, pname4, skip4 = scatter.plan_entry(
            "layers.3.ffn.experts.5.w1.trellis", "I16", [8, 12, 32], 0, 8 * 12 * 32 * 2, dtype_map
        )
        self.assertTrue(skip4)
        self.assertIsNone(op4)

        # Dtype mismatch -> falls back cleanly (skip=False, op=None)
        op5, pname5, skip5 = scatter.plan_entry(
            "layers.3.ffn.experts.0.w1.trellis", "F16", [8, 12, 32], 0, 8 * 12 * 32 * 2, dtype_map
        )
        self.assertFalse(skip5)
        self.assertIsNone(op5)

    def test_vision_lazy_load_skips_rank0_shard_and_records_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vis_shard = Path(td) / "model-00001-of-00048.safetensors"
            _write_fake_safetensors(
                vis_shard,
                {"vision.blocks.0.weight": ("BF16", [4, 4], 32), "aligner.proj.weight": ("BF16", [4, 4], 32)},
            )
            rank_box = {"rank": 0, "world": 2}
            fake_dist = types.ModuleType("vllm.distributed")
            fake_dist.get_tensor_model_parallel_rank = lambda: rank_box["rank"]
            fake_dist.get_tensor_model_parallel_world_size = lambda: rank_box["world"]
            fake_vllm = types.ModuleType("vllm")
            fake_vllm.distributed = fake_dist
            saved_mods = {k: sys.modules.get(k) for k in ("vllm", "vllm.distributed")}

            orig_rank0 = os.environ.get(vr0.ENV_FLAG)
            orig_lazy = os.environ.get(vr0.ENV_LAZY_FLAG)
            orig_mm = os.environ.get("MM_ENCODER_TP_MODE")
            orig_lmo = os.environ.get("LANGUAGE_MODEL_ONLY")
            vr0._LAZY_VISION_SHARDS.clear()
            try:
                sys.modules["vllm"] = fake_vllm
                sys.modules["vllm.distributed"] = fake_dist
                os.environ[vr0.ENV_FLAG] = "1"
                os.environ[vr0.ENV_LAZY_FLAG] = "1"
                os.environ["MM_ENCODER_TP_MODE"] = "data"
                os.environ["LANGUAGE_MODEL_ONLY"] = "0"
                self.assertTrue(vr0.lazy_enabled())
                self.assertTrue(vr0.should_skip_local_shard(str(vis_shard)))
                self.assertIn(str(vis_shard), vr0._LAZY_VISION_SHARDS)
                self.assertEqual(vr0.resolve_vision_shards(None), [str(vis_shard)])

                # With DSV41_VISION_LAZY_LOAD=0, rank 0 does NOT skip while rank 1 still skips.
                os.environ[vr0.ENV_LAZY_FLAG] = "0"
                self.assertFalse(vr0.lazy_enabled())
                rank_box["rank"] = 0
                self.assertFalse(vr0.should_skip_local_shard(str(vis_shard)))
                rank_box["rank"] = 1
                self.assertTrue(vr0.should_skip_local_shard(str(vis_shard)))
            finally:
                vr0._LAZY_VISION_SHARDS.clear()
                for k, prev in saved_mods.items():
                    if prev is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = prev
                for k, v in (
                    (vr0.ENV_FLAG, orig_rank0),
                    (vr0.ENV_LAZY_FLAG, orig_lazy),
                    ("MM_ENCODER_TP_MODE", orig_mm),
                    ("LANGUAGE_MODEL_ONLY", orig_lmo),
                ):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_boot_cache_apply_module_cache_hit_preserves_audit_markers(self) -> None:
        orig_env = os.environ.get(sbc.ENV_FLAG)
        orig_hit = sbc._STATE.get("hit")
        try:
            os.environ[sbc.ENV_FLAG] = "1"
            sbc._STATE["hit"] = True

            # dense_gemv
            dg = types.SimpleNamespace(
                _selftest=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
                _woa_selftest=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
                _check_preq=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
                _preq_checked={},
            )
            self.assertEqual(sbc.apply_module_cache_hit("dense_gemv", dg), "cached dense_gemv")
            self.assertIn("cached", dg._selftest())
            self.assertIn("cached", dg._woa_selftest())
            self.assertTrue(dg._check_preq(types.SimpleNamespace(key="k1"), None, None))
            self.assertTrue(dg._preq_checked["k1"])

            # mhc_det
            md = types.SimpleNamespace(
                _selftest_gemm=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
                _selftest_post_norm_li=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
            )
            self.assertEqual(sbc.apply_module_cache_hit("mhc_det", md), "cached mhc_det")
            self.assertIsNone(md._selftest_gemm())
            self.assertIsNone(md._selftest_post_norm_li())

            # engram_wkv_tp (must set engram._dsv41_wkv_collapse=True and increment _STATE counters!)
            ew_state = {"engaged": 0, "collapsed": 0, "disarmed": 0}
            ew = types.SimpleNamespace(
                _STATE=ew_state,
                self_check=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
                collapse_self_check=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")),
            )
            fake_engram = types.SimpleNamespace(_dsv41_wkv_collapse=False)
            self.assertEqual(sbc.apply_module_cache_hit("engram_wkv_tp", ew), "cached engram_wkv_tp")
            self.assertTrue(ew.self_check(None, fake_engram, types.SimpleNamespace(prefix="L0")))
            self.assertTrue(ew.collapse_self_check(None, fake_engram, types.SimpleNamespace(prefix="L0"), 0))
            self.assertTrue(fake_engram._dsv41_wkv_collapse)
            self.assertEqual(ew_state["engaged"], 2)
            self.assertEqual(ew_state["collapsed"], 1)

            # dspark_fast_draft
            df = types.SimpleNamespace(_WKV_VERIFIED=False, _MARKOV_VERIFIED=False)
            self.assertEqual(sbc.apply_module_cache_hit("dspark_fast_draft", df), "cached dspark_fast_draft")
            self.assertTrue(df._WKV_VERIFIED)
            self.assertTrue(df._MARKOV_VERIFIED)

            # prefill_mxfp8_cudnn (repeated install_woa rebinds must print once, not 5x)
            import contextlib
            import io

            pm_state = {"dense_armed": False, "dense_checked": False, "woa_armed": False, "woa_checked": False}

            def _fake_dense():
                pm_state["dense_armed"] = True
                return "armed"

            def _fake_woa():
                pm_state["woa_armed"] = True
                return "armed"

            pm = types.SimpleNamespace(_STATE=pm_state, install_dense=_fake_dense, install_woa=_fake_woa)
            self.assertEqual(sbc.apply_module_cache_hit("prefill_mxfp8_cudnn", pm), "cached prefill_mxfp8_cudnn")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(pm.install_dense(), "armed")
                for _ in range(5):
                    self.assertEqual(pm.install_woa(), "armed")
            self.assertTrue(pm_state["dense_checked"])
            self.assertTrue(pm_state["woa_checked"])
            self.assertEqual(buf.getvalue().count("wo_a self-check ok"), 1)
        finally:
            sbc._STATE["hit"] = orig_hit
            if orig_env is None:
                os.environ.pop(sbc.ENV_FLAG, None)
            else:
                os.environ[sbc.ENV_FLAG] = orig_env

    def test_nvme_kv_odirect_slab_store_roundtrip_and_lru(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Each small slab is 4 KiB header + 4 KiB aligned payload = 8192 B.
            # Quota = 16384 B holds exactly 2 slabs; a 3rd evicts the LRU slab.
            store = nkv.ODirectSlabStore(Path(td) / "slabs", tp_rank=0, max_disk_bytes=16384)
            p0 = bytes((i * 13 + 7) & 0xFF for i in range(1500))
            p1 = bytes((i * 29 + 3) & 0xFF for i in range(2500))
            p2 = bytes((i * 5 + 1) & 0xFF for i in range(1000))
            p3 = bytes((i * 17 + 9) & 0xFF for i in range(1200))

            ent1, _ = store.save_hma_slab("sess_a", 128, [p0, p1], (2, 2))
            self.assertEqual(ent1.file_bytes, 8192)
            self.assertIsNotNone(store.lookup("sess_a"))
            got_a, _ = store.load_hma_slab("sess_a")
            self.assertEqual(got_a, [p0, p1])

            store.save_hma_slab("sess_b", 64, [p2], (1,))
            self.assertEqual(store._used_bytes, 16384)

            # Touch sess_a so sess_b becomes LRU, then write sess_c -> evicts sess_b.
            self.assertIsNotNone(store.lookup("sess_a"))
            store.save_hma_slab("sess_c", 64, [p3], (1,))
            self.assertIsNotNone(store.lookup("sess_a"))
            self.assertIsNone(store.lookup("sess_b"))
            self.assertIsNotNone(store.lookup("sess_c"))
            got_c, _ = store.load_hma_slab("sess_c")
            self.assertEqual(got_c, [p3])
            self.assertLessEqual(store._used_bytes, 16384)

            # Verify HMA layer-to-group mapping across >group_count layers
            fake_kvc = types.SimpleNamespace(
                kv_cache_groups=[
                    types.SimpleNamespace(layer_names=["L0.swa", "L1.swa", "L3.swa"]),
                    types.SimpleNamespace(layer_names=["L2.mla", "L2.idx", "L5.mla"]),
                ]
            )
            l2g = nkv._layer_to_group_map(fake_kvc)
            self.assertEqual(l2g["L0.swa"], 0)
            self.assertEqual(l2g["L3.swa"], 0)
            self.assertEqual(l2g["L2.mla"], 1)
            self.assertEqual(l2g["L5.mla"], 1)
            self.assertEqual(len(l2g), 6)

    def test_sitecustomize_defers_general_plugins_during_partial_v1_engine_import(self) -> None:
        # Regression test for #126: EngineCore forked from Zygote imports vllm.v1.engine
        # before vllm.config finishes; loading general plugins mid-init poisons vllm_exl3._VLLM_AVAILABLE.
        sc_src = (PATCH / "sitecustomize.py").read_text(encoding="utf-8")
        ns: dict = {}
        # Load sitecustomize.py with DSV41_SKIP_SITECUSTOMIZE=1 so we can unit-test its helpers directly.
        orig_skip = os.environ.get("DSV41_SKIP_SITECUSTOMIZE")
        os.environ["DSV41_SKIP_SITECUSTOMIZE"] = "1"
        try:
            exec(compile(sc_src, str(PATCH / "sitecustomize.py"), "exec"), ns)
        finally:
            if orig_skip is None:
                os.environ.pop("DSV41_SKIP_SITECUSTOMIZE", None)
            else:
                os.environ["DSV41_SKIP_SITECUSTOMIZE"] = orig_skip

        load_calls = {"n": 0}
        deferred_hooks = []
        ns["_on_import"] = lambda mod, name, fn, required=False: deferred_hooks.append((mod, name))

        fake_plugins = types.ModuleType("vllm.plugins")
        fake_plugins.load_general_plugins = lambda: load_calls.__setitem__("n", load_calls["n"] + 1)
        fake_partial_eng = types.ModuleType("vllm.v1.engine")
        fake_exl3_bad = types.ModuleType("vllm_exl3.exl3")
        fake_exl3_bad._VLLM_AVAILABLE = False

        saved = {
            k: sys.modules.get(k)
            for k in ("vllm.plugins", "vllm.v1.engine", "vllm.v1.engine.core", "vllm_exl3", "vllm_exl3.exl3")
        }
        try:
            sys.modules["vllm.plugins"] = fake_plugins
            sys.modules["vllm.v1.engine"] = fake_partial_eng
            sys.modules.pop("vllm.v1.engine.core", None)

            # Partial vllm.v1.engine (no EngineCoreEvent yet) -> must defer and NOT call load_general_plugins.
            res = ns["_p_load_general_plugins"]()
            self.assertIn("deferred", str(res))
            self.assertEqual(load_calls["n"], 0)
            self.assertEqual(deferred_hooks, [("vllm.v1.engine.core", "load_general_plugins_deferred")])

            # Once EngineCoreEvent is defined -> must call load_general_plugins cleanly.
            fake_partial_eng.EngineCoreEvent = object
            ns["_p_load_general_plugins"]()
            self.assertEqual(load_calls["n"], 1)

            # Belt-and-braces: _p_exl3_weight_block_size must reject _VLLM_AVAILABLE=False loudly.
            fake_vllm_exl3 = types.ModuleType("vllm_exl3")
            fake_vllm_exl3.exl3 = fake_exl3_bad
            sys.modules["vllm_exl3"] = fake_vllm_exl3
            sys.modules["vllm_exl3.exl3"] = fake_exl3_bad
            with self.assertRaises(RuntimeError):
                ns["_p_exl3_weight_block_size"]()
        finally:
            for k, prev in saved.items():
                if prev is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = prev


if __name__ == "__main__":
    unittest.main()
