"""Unit tests & GPU parity/sanitizer harness for Perf7 prefill throughput & short cold TTFT levers.

Covers:
  - Track A1 (Wave 1+2): prefill_mxfp8_cudnn (routing policy, fixed 128-aligned M-bucketing,
    unbounded M > 8192 scaling, F8_128x4 swizzled scale indexing & padding, fused wo_a handoff,
    model prewarm shape collection)
  - Track C1 (Wave 2): mla_prefill_fused_f8 (env/min_m, source_tag, NVIDIA BSD-3-Clause license
    headers, shape eligibility, engagement_audit markers)
  - Track B1: engram_wkv_tp key-collapse sharding (row slices, F8_128x4 shard reassembly, exact gate math)
  - Track A2: prefill_dspark_slice (SWA checkpoint+tail keep indices across chunk/retention boundaries)
  - Track A3: moe_prefill_tc fused shared_out accumulation (aliasing/dtype/verify/fallback guards)
  - Track A4: engram_native_stage cold short-prefill vs warm C1/C4 decode detection + gateway fast-path
  - Track B2 (Wave 1+2): ttft_early_token0 (early AsyncOutput flush ordering, no double-enqueue,
    CircularBufferSpec non-prefix-cacheable exclusion for max_tokens=1 DSpark skip on TP0 & TP1)
  - Standing rules: stdlib-only top-level imports, zero em dashes (U+2014).

Usage:
  Host CPU unit tests:
    python3 tests/test_perf7_prefill_ttft.py
  GPU bit-exact parity + compute-sanitizer harness (inside container under flock):
    python3 tests/test_perf7_prefill_ttft.py --gpu-parity
"""

from __future__ import annotations

import ast
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
GATEWAY = ROOT / "gateway"
sys.path.insert(0, str(PATCH))
sys.path.insert(0, str(GATEWAY))

import engram_native_stage as ens  # noqa: E402
import engram_wkv_tp as wtp  # noqa: E402
import mla_prefill_fused_f8 as mpf  # noqa: E402
import moe_prefill_tc as mtc  # noqa: E402
import prefill_dspark_slice as pds  # noqa: E402
import prefill_mxfp8_cudnn as pmc  # noqa: E402
import ttft_early_token0 as tet  # noqa: E402


class StandingRulesTests(unittest.TestCase):
    FILES = (
        PATCH / "prefill_mxfp8_cudnn.py",
        PATCH / "prefill_dspark_slice.py",
        PATCH / "ttft_early_token0.py",
        PATCH / "mla_prefill_fused_f8.py",
        PATCH / "mla_prefill_fused_f8.cu",
        PATCH / "mla_prefill_fused_f8.cuh",
        PATCH / "moe_prefill_tc.py",
        PATCH / "engram_wkv_tp.py",
        PATCH / "engram_native_stage.py",
        GATEWAY / "dsv41_gateway.py",
    )

    def test_zero_em_dashes(self) -> None:
        for p in self.FILES:
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"em dash found in {p}")

    def test_new_patch_modules_stdlib_only_top_level(self) -> None:
        for p in (
            PATCH / "prefill_mxfp8_cudnn.py",
            PATCH / "prefill_dspark_slice.py",
            PATCH / "ttft_early_token0.py",
            PATCH / "mla_prefill_fused_f8.py",
        ):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            mods = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
            mods |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.module}
            non_std = mods - set(sys.stdlib_module_names)
            self.assertEqual(non_std, set(), f"non-stdlib top-level imports in {p}: {non_std}")

    def test_engagement_audit_literal_markers(self) -> None:
        for mod, path in (
            (pmc, PATCH / "prefill_mxfp8_cudnn.py"),
            (tet, PATCH / "ttft_early_token0.py"),
            (mpf, PATCH / "mla_prefill_fused_f8.py"),
        ):
            src = path.read_text(encoding="utf-8")
            for attr in ("LOG_ENGAGED", "LOG_DISARMED"):
                val = getattr(mod, attr)
                markers = (val,) if isinstance(val, str) else tuple(val)
                for m in markers:
                    self.assertGreaterEqual(
                        src.count(m), 2, f"{path.name}: {attr} marker {m!r} must be defined and printed literally"
                    )


class TrackA1PrefillMxfp8CudnnTests(unittest.TestCase):
    def test_env_helpers(self) -> None:
        self.assertFalse(pmc.enabled({}))
        self.assertTrue(pmc.enabled({"DSV41_PREFILL_MXFP8_CUDNN": "1"}))
        self.assertTrue(pmc.woa_enabled({"DSV41_PREFILL_MXFP8_CUDNN": "1"}))
        self.assertFalse(pmc.woa_enabled({"DSV41_PREFILL_MXFP8_CUDNN": "1", "DSV41_PREFILL_WOA_CUDNN": "0"}))
        self.assertTrue(pmc.prewarm_enabled({"DSV41_PREFILL_MXFP8_CUDNN": "1"}))
        self.assertFalse(pmc.prewarm_enabled({"DSV41_PREFILL_MXFP8_CUDNN": "1", "DSV41_PREFILL_MXFP8_PREWARM": "0"}))
        self.assertEqual(pmc.min_m({}), 512)
        self.assertEqual(pmc.min_m({"DSV41_PREFILL_MXFP8_CUDNN_MIN_M": "256"}), 256)
        with self.assertRaises(ValueError):
            pmc.min_m({"DSV41_PREFILL_MXFP8_CUDNN_MIN_M": "0"})

    def test_select_cudnn_bucket_and_no_arbitrary_cap(self) -> None:
        # All static buckets must be multiples of 128 for F8_128x4 alignment,
        # and PREWARM_BUCKETS covers every static bucket so 4K/16K/short prefills hit 0 plan builds.
        self.assertEqual(pmc.PREWARM_BUCKETS, pmc.CUDNN_M_BUCKETS)
        self.assertIn(4352, pmc.CUDNN_M_BUCKETS)
        for b in pmc.CUDNN_M_BUCKETS:
            self.assertEqual(b % 128, 0)
        for b in pmc.PREWARM_BUCKETS:
            self.assertIn(b, pmc.CUDNN_M_BUCKETS)

        cases = (
            (1, 512),
            (512, 512),
            (513, 1024),
            (1024, 1024),
            (1500, 2048),
            (2670, 2688),
            (2688, 2688),
            (3500, 4096),
            (4096, 4096),
            # 4K doc + chat template (~4120 tokens) must NOT jump to 6144 (+49% wasted compute)
            (4120, 4352),
            (4352, 4352),
            (4353, 6144),
            (5000, 6144),
            (7715, 8192),
            (7867, 8192),
            (7963, 8192),
            (8094, 8192),
            (8188, 8192),
            (8192, 8192),
            # Unbounded above 8192 (AGENTS.md Sec 9: no arbitrary cap)
            (8193, 8704),
            (12288, 12288),
            (16384, 16384),
        )
        for m, want in cases:
            got = pmc.select_cudnn_bucket(m)
            self.assertEqual(got, want, f"M={m}: got {got}, want {want}")
            self.assertEqual(got % 128, 0)
        with self.assertRaises(ValueError):
            pmc.select_cudnn_bucket(0)

    def test_select_mm_backend_policy(self) -> None:
        # Large eager prefill shapes -> cudnn
        for k, n in ((5120, 1856), (1280, 16384), (4096, 5120), (5120, 2304), (1152, 5120), (15360, 5120)):
            for m in (512, 2670, 4096, 8188):
                self.assertEqual(pmc.select_mm_backend(m, k, n), "cudnn", (m, k, n))
        # Small M (< 512) -> auto (b12x / dense_gemv)
        for m in (1, 6, 24, 128, 256, 511):
            self.assertEqual(pmc.select_mm_backend(m, 5120, 1856), "auto")
        # CUDA graph capture -> never cudnn
        self.assertEqual(pmc.select_mm_backend(8188, 5120, 1856, is_capturing=True), "auto")
        # engram_wkv stays on b12x (empirically faster at M=8188/4096)
        self.assertEqual(pmc.select_mm_backend(8188, 6144, 12800), "auto")
        self.assertEqual(pmc.select_mm_backend(8188, 6144, 25600), "auto")
        # Disarmed -> auto
        self.assertEqual(pmc.select_mm_backend(8188, 5120, 1856, armed=False), "auto")

    def test_fused_woa_tls_handoff(self) -> None:
        class _FakePtr:
            def __init__(self, ptr: int):
                self._ptr = ptr

            def data_ptr(self) -> int:
                return self._ptr

        pmc.clear_fused_woa()
        o = _FakePtr(0x1000)
        pos = _FakePtr(0x2000)
        xq, xsf = object(), object()
        pmc.stash_fused_woa(0x1000, 0x2000, 8188, 8192, 4, 8, xq, xsf)
        got = pmc.consume_fused_woa(o, pos, 4, 8, 8188)
        self.assertEqual(got, (8192, xq, xsf))
        # Consumed once -> second call returns None
        self.assertIsNone(pmc.consume_fused_woa(o, pos, 4, 8, 8188))
        # Mismatch clears slot so stale tensor cannot leak to later layer
        pmc.stash_fused_woa(0x1000, 0x2000, 8188, 8192, 4, 8, xq, xsf)
        self.assertIsNone(pmc.consume_fused_woa(_FakePtr(0x9999), pos, 4, 8, 8188))
        self.assertIsNone(pmc.consume_fused_woa(o, pos, 4, 8, 8188))

    def test_f8_128x4_direct_swizzle_offset_exact(self) -> None:
        """Verify f8_128x4_int32_offset matches swizzle_mxfp8_scale byte-for-byte for M % 128 != 0."""
        rng = np.random.default_rng(7)
        k = 4096
        scale_cols = k // 32  # 128
        num_k_tiles = scale_cols // 4  # 32
        for m in (128, 512, 2670, 7715, 8188):
            sf_2d = rng.integers(1, 255, size=(m, scale_cols), dtype=np.uint8)
            num_m_tiles = (m + 127) // 128
            m_pad = num_m_tiles * 128
            padded = np.zeros((m_pad, num_k_tiles * 4), dtype=np.uint8)
            padded[:m, :scale_cols] = sf_2d
            ref_u8 = padded.reshape(num_m_tiles, 4, 32, num_k_tiles, 4).transpose(0, 3, 2, 1, 4).reshape(-1)

            got_i32 = np.zeros(num_m_tiles * num_k_tiles * 128, dtype=np.int32)
            for pid_tok in range(m_pad):
                for kt in range(num_k_tiles):
                    idx = pmc.f8_128x4_int32_offset(pid_tok, kt, num_k_tiles)
                    if pid_tok >= m:
                        got_i32[idx] = 0
                    else:
                        b0, b1, b2, b3 = (int(sf_2d[pid_tok, kt * 4 + j]) for j in range(4))
                        val = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                        got_i32[idx] = np.int32(np.uint32(val))
            got_u8 = got_i32.view(np.uint8)
            self.assertTrue(np.array_equal(got_u8, ref_u8), f"F8_128x4 mismatch at M={m}")

    def test_rebind_woa_callers_all_four_modules(self) -> None:
        orig_fn = object()
        wrapped_fn = object()
        saved = {m: sys.modules.get(m) for m in pmc.WOA_CALLER_MODULES}
        try:
            for m in pmc.WOA_CALLER_MODULES:
                mod = types.ModuleType(m)
                mod.deep_gemm_fp8_o_proj = orig_fn
                sys.modules[m] = mod
            n_reb = pmc.rebind_woa_callers(wrapped_fn, orig_fn)
            self.assertEqual(n_reb, 4)
            for m in pmc.WOA_CALLER_MODULES:
                self.assertIs(sys.modules[m].deep_gemm_fp8_o_proj, wrapped_fn)
        finally:
            for m, v in saved.items():
                if v is None:
                    sys.modules.pop(m, None)
                else:
                    sys.modules[m] = v


class TrackC1MlaPrefillFusedF8Tests(unittest.TestCase):
    def test_env_and_source_tag_and_license_headers(self) -> None:
        self.assertFalse(mpf.enabled({}))
        self.assertTrue(mpf.enabled({"DSV41_MLA_PREFILL_FUSED_F8": "1"}))
        self.assertEqual(mpf.min_m({}), 512)
        self.assertEqual(mpf.min_m({"DSV41_PREFILL_MXFP8_CUDNN_MIN_M": "1024"}), 1024)
        self.assertEqual(mpf.min_m({"DSV41_MLA_PREFILL_FUSED_F8_MIN_M": "768", "DSV41_PREFILL_MXFP8_CUDNN_MIN_M": "1024"}), 768)
        with self.assertRaises(ValueError):
            mpf.min_m({"DSV41_MLA_PREFILL_FUSED_F8_MIN_M": "0"})

        tag = mpf.source_tag()
        self.assertEqual(len(tag), 12)
        self.assertEqual(tag, mpf.source_tag())

        for fname in mpf.SOURCES:
            txt = (PATCH / fname).read_text(encoding="utf-8")
            self.assertIn("NVIDIA CORPORATION & AFFILIATES", txt)
            self.assertIn("BSD-3-Clause", txt)
        # Production Cand B MUST preserve USE_L2_HINT=true (evict_first)
        cuh_txt = (PATCH / "mla_prefill_fused_f8.cuh").read_text(encoding="utf-8")
        self.assertIn("io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE, true>", cuh_txt)
        self.assertIn("io_bulk_gather_tile<MT, PAGE_BLOCK_SIZE_EXTRA, true>", cuh_txt)
        # Production launcher MUST use current CUDA stream and reinterpret_cast for float8_e4m3fn
        cu_txt = (PATCH / "mla_prefill_fused_f8.cu").read_text(encoding="utf-8")
        self.assertIn("getCurrentCUDAStream", cu_txt)
        self.assertIn("reinterpret_cast<uint8_t*>(out_f8.data_ptr())", cu_txt)

    def test_is_shape_eligible_guards(self) -> None:
        base = dict(
            num_tokens=8188,
            num_decode_tokens=0,
            num_prefills=1,
            num_prefill_tokens=8188,
            n_local_heads=32,
            padded_heads=32,
            n_local_groups=4,
            nope_head_dim=448,
            rope_head_dim=64,
            head_dim=512,
            swa_topk_width=128,
            swa_page_block_size=64,
            swa_kv_last_dim=584,
            extra_page_block_size=64,
            extra_kv_last_dim=584,
            threshold_m=512,
        )
        # Dual cache eligible
        self.assertTrue(mpf.is_shape_eligible(**base))
        # SWA-only eligible
        self.assertTrue(mpf.is_shape_eligible(**{**base, "extra_page_block_size": None, "extra_kv_last_dim": None}))
        # Mixed decode+prefill rejected
        self.assertFalse(mpf.is_shape_eligible(**{**base, "num_decode_tokens": 1}))
        # Below threshold rejected
        self.assertFalse(mpf.is_shape_eligible(**{**base, "num_tokens": 256, "num_prefill_tokens": 256}))
        # Widened vision SWA topk width rejected cleanly
        self.assertFalse(mpf.is_shape_eligible(**{**base, "swa_topk_width": 256}))
        # Non-64 page block rejected cleanly
        self.assertFalse(mpf.is_shape_eligible(**{**base, "swa_page_block_size": 32}))
        self.assertFalse(mpf.is_shape_eligible(**{**base, "extra_page_block_size": 32}))
        # Non-32 heads rejected cleanly
        self.assertFalse(mpf.is_shape_eligible(**{**base, "padded_heads": 64}))

    def test_as_2d_indices_and_1d_lens_normalization(self) -> None:
        # vLLM DeepseekSparseSWAMetadata allocates prefill_swa_indices as 3D [T, 1, 128]
        idx_3d = np.zeros((8192, 1, 128), dtype=np.int32)
        idx_2d = mpf._as_2d_indices(idx_3d)
        self.assertEqual(idx_2d.shape, (8192, 128))
        # Already-2D [T, 128] passes through unchanged
        idx_plain = np.zeros((8192, 128), dtype=np.int32)
        self.assertEqual(mpf._as_2d_indices(idx_plain).shape, (8192, 128))
        # Non-singleton middle dim [T, 2, 128] stays 3D so caller rejects it safely
        idx_bad = np.zeros((8192, 2, 128), dtype=np.int32)
        self.assertEqual(mpf._as_2d_indices(idx_bad).ndim, 3)
        self.assertIsNone(mpf._as_2d_indices(None))

        lens_2d = np.zeros((8192, 1), dtype=np.int32)
        self.assertEqual(mpf._as_1d_lens(lens_2d).shape, (8192,))
        lens_1d = np.zeros((8192,), dtype=np.int32)
        self.assertEqual(mpf._as_1d_lens(lens_1d).shape, (8192,))
        self.assertIsNone(mpf._as_1d_lens(None))


class TrackB1EngramWkvCollapseTests(unittest.TestCase):
    def test_collapse_eligibility_and_row_slices(self) -> None:
        self.assertIsNone(wtp.collapse_refuse_reason(2, False, 1, 4, 5120, 25600))
        self.assertIsNotNone(wtp.collapse_refuse_reason(4, False, 1, 4, 5120, 25600))
        self.assertIsNotNone(wtp.collapse_refuse_reason(2, True, 1, 4, 5120, 25600))
        self.assertIsNotNone(wtp.collapse_refuse_reason(2, False, 2, 4, 5120, 25600))
        self.assertIsNotNone(wtp.collapse_refuse_reason(2, False, 1, 4, 5000, 25000))

        s0 = wtp.collapse_row_slices(0, 4, 5120)
        s1 = wtp.collapse_row_slices(1, 4, 5120)
        self.assertEqual(s0, ((0, 10240), (20480, 23040)))
        self.assertEqual(s1, ((10240, 20480), (23040, 25600)))
        for (k0, k1), (v0, v1) in (s0, s1):
            for x in (k0, k1, v0, v1):
                self.assertEqual(x % 128, 0)

    def test_reorder_collapse_shards_to_full_roundtrip(self) -> None:
        hc_mult, dim, k = 4, 256, 128
        out_dim = (hc_mult + 1) * dim
        rng = np.random.default_rng(11)
        w_full_np = rng.integers(0, 255, size=(out_dim, k), dtype=np.uint8)
        tile_bytes = 512
        s_tiles = rng.integers(0, 255, size=(out_dim // 128, tile_bytes), dtype=np.uint8)
        s_full_np = s_tiles.reshape(-1)

        w_shards, s_shards = [], []
        for r in (0, 1):
            (k0, k1), (v0, v1) = wtp.collapse_row_slices(r, hc_mult, dim)
            w_shards.append(np.concatenate([w_full_np[k0:k1], w_full_np[v0:v1]], axis=0))
            s_shards.append(np.concatenate([s_tiles[k0 // 128 : k1 // 128], s_tiles[v0 // 128 : v1 // 128]], axis=0).reshape(-1))

        class _NPWrap:
            def __init__(self, a):
                self.a = a
            def view(self, *sh):
                return _NPWrap(self.a.reshape(*sh))
            def numel(self):
                return self.a.size
            def contiguous(self):
                return self
            def __getitem__(self, idx):
                return _NPWrap(self.a[idx])

        fake_t = types.SimpleNamespace(
            cat=lambda xs, dim=0: _NPWrap(np.concatenate([x.a for x in xs], axis=dim))
        )
        gw = _NPWrap(np.concatenate(w_shards, axis=0))
        gs = _NPWrap(np.concatenate(s_shards, axis=0))
        w_rec, s_rec = wtp.reorder_collapse_shards_to_full(fake_t, gw, gs, hc_mult=hc_mult, dim=dim)
        self.assertTrue(np.array_equal(w_rec.a, w_full_np))
        self.assertTrue(np.array_equal(s_rec.a, s_full_np))

    def test_blockwise_32x32_scale_loader_slices_800x192(self) -> None:
        full_scale = np.arange(800 * 192, dtype=np.uint32).reshape(800, 192)
        k0, v0 = wtp.slice_collapse_param(None, full_scale, tp_rank=0, hc_mult=4, dim=5120, full_out=25600)
        k1, v1 = wtp.slice_collapse_param(None, full_scale, tp_rank=1, hc_mult=4, dim=5120, full_out=25600)
        self.assertEqual((k0.shape, v0.shape), ((320, 192), (80, 192)))
        self.assertEqual((k1.shape, v1.shape), ((320, 192), (80, 192)))
        reassembled = np.concatenate([k0, k1, v0, v1], axis=0)
        self.assertTrue(np.array_equal(reassembled, full_scale))

        compact0 = np.zeros((400, 192), dtype=np.uint32)
        wtp.load_collapse_param(None, compact0, full_scale, tp_rank=0, hc_mult=4, dim=5120, full_out=25600)
        self.assertTrue(np.array_equal(compact0[:320], k0))
        self.assertTrue(np.array_equal(compact0[320:], v0))

        full_u8 = (np.arange(800 * 192, dtype=np.uint32).reshape(800, 192) % 251).astype(np.uint8)
        expanded_full = full_u8.repeat(32, axis=0)
        exp0 = np.zeros((12800, 192), dtype=np.uint8)
        exp1 = np.zeros((12800, 192), dtype=np.uint8)
        wtp.load_collapse_param(None, exp0, full_u8, tp_rank=0, hc_mult=4, dim=5120, full_out=25600)
        wtp.load_collapse_param(None, exp1, full_u8, tp_rank=1, hc_mult=4, dim=5120, full_out=25600)
        self.assertTrue(np.array_equal(exp0[:10240], expanded_full[0:10240]))
        self.assertTrue(np.array_equal(exp0[10240:], expanded_full[20480:23040]))
        self.assertTrue(np.array_equal(exp1[:10240], expanded_full[10240:20480]))
        self.assertTrue(np.array_equal(exp1[10240:], expanded_full[23040:25600]))

        full_w = np.zeros((25600, 4), dtype=np.uint8)
        wk0, wv0 = wtp.slice_collapse_param(None, full_w, tp_rank=0, hc_mult=4, dim=5120, full_out=25600)
        self.assertEqual((wk0.shape, wv0.shape), ((10240, 4), (2560, 4)))


class TrackA2PrefillDsparkSliceTests(unittest.TestCase):
    def test_intermediate_chunk0_preserves_4096_and_cross_chunk_tail(self) -> None:
        qsl = np.array([0, 8188], dtype=np.int32)
        comp = np.array([0], dtype=np.int32)
        plen = np.array([24000], dtype=np.int32)
        keep, all_inter = pds.compute_keep_indices(qsl, comp, plen, 1, 8188, sliding_window=128, retention_interval=4096)
        self.assertTrue(all_inter)
        expected = list(range(3968, 4096)) + list(range(8060, 8188))
        self.assertEqual(keep, expected)
        self.assertEqual(len(keep), 256)

    def test_intermediate_chunk1_finishes_8192_and_keeps_12288_and_tail(self) -> None:
        qsl = np.array([0, 8188], dtype=np.int32)
        comp = np.array([8188], dtype=np.int32)
        plen = np.array([24000], dtype=np.int32)
        keep, all_inter = pds.compute_keep_indices(qsl, comp, plen, 1, 8188, sliding_window=128, retention_interval=4096)
        self.assertTrue(all_inter)
        expected = list(range(0, 4)) + list(range(3972, 4100)) + list(range(8060, 8188))
        self.assertEqual(keep, expected)

    def test_final_chunk_sets_all_intermediate_false(self) -> None:
        qsl = np.array([0, 7624], dtype=np.int32)
        comp = np.array([16376], dtype=np.int32)
        plen = np.array([24000], dtype=np.int32)
        keep, all_inter = pds.compute_keep_indices(qsl, comp, plen, 1, 7624, sliding_window=128, retention_interval=4096)
        self.assertFalse(all_inter)
        expected = list(range(0, 8)) + list(range(3976, 4104)) + list(range(7496, 7624))
        self.assertEqual(keep, expected)

    def test_mixed_decode_and_prefill_batch(self) -> None:
        qsl = np.array([0, 1, 4097], dtype=np.int32)
        comp = np.array([500, 0], dtype=np.int32)
        plen = np.array([500, 8192], dtype=np.int32)
        keep, all_inter = pds.compute_keep_indices(qsl, comp, plen, 2, 4097, sliding_window=128, retention_interval=4096)
        self.assertFalse(all_inter)
        self.assertEqual(keep, [0] + list(range(3969, 4097)))

    def test_retention_disabled_keeps_only_tail(self) -> None:
        qsl = np.array([0, 8188], dtype=np.int32)
        comp = np.array([0], dtype=np.int32)
        plen = np.array([8188], dtype=np.int32)
        keep, all_inter = pds.compute_keep_indices(qsl, comp, plen, 1, 8188, sliding_window=128, retention_interval=0)
        self.assertFalse(all_inter)
        self.assertEqual(keep, list(range(8060, 8188)))


class TrackA3MoePrefillFuseSharedTests(unittest.TestCase):
    def test_fuse_shared_env_flag(self) -> None:
        self.assertFalse(mtc.fuse_shared_enabled({}))
        self.assertFalse(mtc.fuse_shared_enabled({"DSV41_MOE_PREFILL_FUSE_SHARED": "0"}))
        self.assertTrue(mtc.fuse_shared_enabled({"DSV41_MOE_PREFILL_FUSE_SHARED": "1"}))

    def test_fuse_shared_preserves_maybe_combine_and_skips_duplicate_add(self) -> None:
        class FakeTensor:
            def __init__(self, val: float):
                self.val = val
            def data_ptr(self) -> int:
                return id(self)
            def __add__(self, other):
                return FakeTensor(self.val + other.val)

        class FakeSharedExperts:
            def __init__(self):
                self._output = [None, None]
                self._output_idx = 0
            def compute(self):
                self._output[0] = FakeTensor(10.0)
            @property
            def output(self):
                out = self._output[0]
                self._output[0] = None
                return out

        class FakeExl3Method:
            def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
                acc = getattr(mtc._FUSE_TLS, "acc_out", None)
                if acc is not None:
                    acc.val += 5.0
                    mtc._FUSE_TLS.consumed = True
                    return acc
                return FakeTensor(5.0)

        class FakeMoERunner:
            def __init__(self):
                self._shared_experts = FakeSharedExperts()
                self.shared_experts = self._shared_experts
                self._fused_output_is_reduced = False
                self.routed_scaling_factor = 1.0
                self._exl3 = FakeExl3Method()

            def _apply_quant_method(self, hidden_states, router_logits, shared_experts_input,
                                    input_ids=None, shared_experts_overlapping=False):
                self._shared_experts.compute()
                fused = self._exl3.apply(None, hidden_states, None, None, self._shared_experts, shared_experts_input)
                return self._shared_experts.output, fused

            def _maybe_combine(self, shared_output, hidden_states):
                assert shared_output is not None
                return shared_output, hidden_states

            def _maybe_apply_routed_scale_to_output(self, shared_output, fused_output):
                return shared_output, fused_output

            def forward(self, x):
                so, fo = self._apply_quant_method(x, x, x)
                so, fo = self._maybe_combine(so, fo)
                so, fo = self._maybe_apply_routed_scale_to_output(so, fo)
                return (so + fo) if so is not None else fo

        orig_mods = {k: sys.modules.get(k) for k in (
            "vllm", "vllm.model_executor", "vllm.model_executor.layers",
            "vllm.model_executor.layers.fused_moe", "vllm.model_executor.layers.fused_moe.runner",
            "vllm.model_executor.layers.fused_moe.runner.moe_runner",
        )}
        saved_state = dict(mtc._STATE)
        try:
            for k in orig_mods:
                sys.modules[k] = types.ModuleType(k)
            sys.modules["vllm.model_executor.layers.fused_moe.runner.moe_runner"].MoERunner = FakeMoERunner
            fake_exl3 = types.SimpleNamespace(Exl3MoEMethod=FakeExl3Method)
            mtc._STATE.update(armed=True, fuse_shared=True, checked=True, verify_left=0)
            res_msg = mtc._install_fuse_shared_hooks(fake_exl3)
            self.assertIn("fuse_shared armed", res_msg)

            runner = FakeMoERunner()
            out = runner.forward(FakeTensor(1.0))
            self.assertEqual(out.val, 15.0)
            mtc._STATE["verify_left"] = 1
            out2 = runner.forward(FakeTensor(1.0))
            self.assertEqual(out2.val, 15.0)
        finally:
            mtc._STATE.clear()
            mtc._STATE.update(saved_state)
            for k, v in orig_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


class TrackA4EngramNativeAndGatewayTests(unittest.TestCase):
    def test_cold_short_prefill_vs_warm_decode_guard(self) -> None:
        st_c1 = types.SimpleNamespace(_early_cur=types.SimpleNamespace(
            num_reqs=1, query_start_loc_np=np.array([0, 6], dtype=np.int32)
        ))
        self.assertFalse(ens.is_cold_short_prefill(st_c1, 6))

        st_c4 = types.SimpleNamespace(_early_cur=types.SimpleNamespace(
            num_reqs=4, query_start_loc_np=np.array([0, 6, 12, 18, 24], dtype=np.int32)
        ))
        self.assertFalse(ens.is_cold_short_prefill(st_c4, 24))

        st_p15 = types.SimpleNamespace(_early_cur=types.SimpleNamespace(
            num_reqs=1, query_start_loc_np=np.array([0, 15], dtype=np.int32)
        ))
        self.assertTrue(ens.is_cold_short_prefill(st_p15, 15))
        st_p24 = types.SimpleNamespace(_early_cur=types.SimpleNamespace(
            num_reqs=1, query_start_loc_np=np.array([0, 24], dtype=np.int32)
        ))
        self.assertTrue(ens.is_cold_short_prefill(st_p24, 24))

        self.assertFalse(ens.is_cold_short_prefill(types.SimpleNamespace(), 15))
        self.assertEqual(ens.PARALLEL_MIN_TOKENS, 8)

    def test_gateway_short_body_fast_path_classifier(self) -> None:
        src = (GATEWAY / "dsv41_gateway.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        gw_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Gateway")
        fn_node = next(n for n in gw_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_is_short_convert_body")
        fn_node.decorator_list = []
        ns = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<gw>", "exec"), ns)  # noqa: S102
        is_short = ns["_is_short_convert_body"]
        self.assertTrue(is_short({"model": "m", "messages": [{"role": "user", "content": "Say hello"}]}))
        self.assertFalse(is_short({"model": "m", "messages": [{"role": "user", "content": "x" * 3000}]}))


class TrackB2EarlyToken0Tests(unittest.TestCase):
    def test_min_prefix_cacheable_block_size_excludes_circular_buffer_rings(self) -> None:
        """DeepSeek-V4 compressor rings have CircularBufferSpec(block_size=8, prefix_cacheable=False)."""
        def _grp(bs: int, pc: bool):
            return types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=bs, prefix_cacheable=pc))

        kv_cfg = types.SimpleNamespace(
            kv_cache_groups=[
                _grp(64, True),   # SWA
                _grp(128, True),  # ratio-2 MLA + indexer
                _grp(64, True),   # ratio-1 MLA + indexer
                _grp(8, False),   # compressor CircularBufferSpec ring!
                _grp(16, False),  # wider CircularBufferSpec ring
            ]
        )
        self.assertEqual(tet.min_prefix_cacheable_block_size(kv_cfg), 64)
        self.assertEqual(tet.min_prefix_cacheable_block_size(None), 64)
        self.assertEqual(tet.min_prefix_cacheable_block_size(types.SimpleNamespace(kv_cache_groups=[_grp(8, False)])), 64)

    def test_all_reqs_terminal_on_step(self) -> None:
        idx = np.array([2], dtype=np.int32)
        max_seq = np.array([0, 0, 25, 0], dtype=np.int32)  # prompt=24, max_tokens=1 -> max_seq=25
        self.assertTrue(tet.all_reqs_terminal_on_step(idx, np.array([0]), np.array([24]), max_seq, 1, max_prefix_block_size=64))
        max_seq64 = np.array([0, 0, 65, 0], dtype=np.int32)
        self.assertFalse(tet.all_reqs_terminal_on_step(idx, np.array([0]), np.array([64]), max_seq64, 1, max_prefix_block_size=64))
        max_seq2 = np.array([0, 0, 26, 0], dtype=np.int32)
        self.assertFalse(tet.all_reqs_terminal_on_step(idx, np.array([0]), np.array([24]), max_seq2, 1, max_prefix_block_size=64))
        max_seq3 = np.array([0, 0, 8193, 0], dtype=np.int32)
        self.assertFalse(tet.all_reqs_terminal_on_step(idx, np.array([0]), np.array([4096]), max_seq3, 1, max_prefix_block_size=64))

    def test_early_flush_order_and_max_tokens_1_skip_both_ranks(self) -> None:
        """Simulate WorkerProc + GPUModelRunner + AsyncOutput with CircularBufferSpec rings present."""
        events: list[str] = []

        class FakeKVConnector:
            pass

        class FakeAsyncOutput:
            def __init__(self, payload):
                self.payload = payload

        class FakeSpeculator:
            def __init__(self):
                self.draft_tokens = np.zeros((4, 5), dtype=np.int64)

            def propose(self, *_a, **_kw):
                events.append("propose_start")
                events.append("propose_end")
                return np.full((1, 15), 7, dtype=np.int64)

        class FakeRunner:
            def __init__(self, max_tokens: int, prompt_len: int = 24):
                self.kv_connector = FakeKVConnector()
                self.speculator = FakeSpeculator()
                self.kv_cache_config = types.SimpleNamespace(
                    kv_cache_groups=[
                        types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=64, prefix_cacheable=True)),
                        types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=128, prefix_cacheable=True)),
                        types.SimpleNamespace(kv_cache_spec=types.SimpleNamespace(block_size=8, prefix_cacheable=False)),
                    ]
                )
                self.req_states = types.SimpleNamespace(max_seq_len=np.array([prompt_len + max_tokens], dtype=np.int32))
                self.execute_model_state = types.SimpleNamespace(
                    input_batch=types.SimpleNamespace(
                        num_reqs=1,
                        num_tokens=prompt_len,
                        num_draft_tokens=0,
                        idx_mapping=np.array([0], dtype=np.int32),
                        idx_mapping_np=np.array([0], dtype=np.int32),
                        num_computed_tokens_np=np.array([0], dtype=np.int32),
                        num_scheduled_tokens=np.array([prompt_len], dtype=np.int32),
                    ),
                    ec_connector_output=None,
                )
                self.req_states.draft_tokens = np.full((4, 15), -1, dtype=np.int64)
                self.speculator.draft_tokens = np.zeros((4, 5), dtype=np.int64)

            def sample_tokens(self, grammar_output):
                ao = FakeAsyncOutput("TOKEN_0")
                events.append("async_output_created")
                drafted = self.speculator.propose()
                if drafted is not None and drafted.shape[1] == self.req_states.draft_tokens.shape[1]:
                    self.req_states.draft_tokens[self.execute_model_state.input_batch.idx_mapping] = drafted
                elif drafted is not None:
                    raise ValueError(f"draft width mismatch: {drafted.shape} vs {self.req_states.draft_tokens.shape}")
                events.append("sample_tokens_return")
                return ao

        class FakeWorkerProc:
            def __init__(self, runner, rank: int = 0):
                self.rank = rank
                self.use_async_scheduling = True
                self.worker = runner
                self.handled: list[object] = []

            def handle_output(self, out):
                events.append("handle_output")
                self.handled.append(out)

            def _execute_worker_rpc(self, rpc_request):
                method, args, kwargs, output_rank = rpc_request
                out = getattr(self.worker, method)(*args, **kwargs)
                if output_rank is None or self.rank == output_rank:
                    self.handle_output(out)

        orig_mods = {k: sys.modules.get(k) for k in (
            "vllm", "vllm.v1", "vllm.v1.executor", "vllm.v1.executor.multiproc_executor",
            "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.async_utils",
            "vllm.v1.worker.gpu.kv_connector", "vllm.v1.worker.gpu.model_runner",
        )}
        try:
            for k in orig_mods:
                sys.modules[k] = types.ModuleType(k)
            sys.modules["vllm.v1.executor.multiproc_executor"].WorkerProc = FakeWorkerProc
            sys.modules["vllm.v1.worker.gpu.async_utils"].AsyncOutput = FakeAsyncOutput
            sys.modules["vllm.v1.worker.gpu.kv_connector"].KVConnector = FakeKVConnector
            sys.modules["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = FakeRunner

            tet._STATE["armed"] = False
            tet.install()

            # Case 1: max_tokens=16 (ptoks=24) -> handle_output fires BEFORE propose_start, ONLY ONCE!
            runner16 = FakeRunner(max_tokens=16, prompt_len=24)
            wp16 = FakeWorkerProc(runner16, rank=0)
            wp16._execute_worker_rpc(("sample_tokens", (None,), {}, 0))
            self.assertEqual(
                events,
                ["async_output_created", "handle_output", "propose_start", "propose_end", "sample_tokens_return"],
            )
            self.assertEqual(len(wp16.handled), 1)
            self.assertEqual(wp16.handled[0].payload, "TOKEN_0")
            self.assertNotIn("propose", runner16.speculator.__dict__)

            # Case 2: max_tokens=1 (ptoks=24 < 64 even with CircularBufferSpec(8)) on rank 0 -> propose skipped!
            events.clear()
            runner1_r0 = FakeRunner(max_tokens=1, prompt_len=24)
            wp1_r0 = FakeWorkerProc(runner1_r0, rank=0)
            wp1_r0._execute_worker_rpc(("sample_tokens", (None,), {}, 0))
            self.assertEqual(events, ["async_output_created", "handle_output", "sample_tokens_return"])
            self.assertEqual(len(wp1_r0.handled), 1)
            self.assertNotIn("propose", runner1_r0.speculator.__dict__)

            # Case 3: max_tokens=1 (ptoks=24) on non-output rank 1 -> propose MUST ALSO be skipped (0 NCCL skew)!
            events.clear()
            runner1_r1 = FakeRunner(max_tokens=1, prompt_len=24)
            wp1_r1 = FakeWorkerProc(runner1_r1, rank=1)
            wp1_r1._execute_worker_rpc(("sample_tokens", (None,), {}, 0))
            self.assertEqual(events, ["async_output_created", "sample_tokens_return"])
            self.assertEqual(len(wp1_r1.handled), 0)
            self.assertNotIn("propose", runner1_r1.speculator.__dict__)
        finally:
            for k, v in orig_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v


def run_gpu_parity() -> int:
    """Live GPU parity + compute-sanitizer harness for Wave 2 prefill kernels (run inside container under flock)."""
    import flashinfer
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
    from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_sparse_mla_dsv4

    assert torch.cuda.is_available(), "CUDA required for --gpu-parity"
    dev = torch.device("cuda")
    torch.manual_seed(42)

    mod = mpf.ext()
    print(f"[gpu-parity] loaded mla_prefill_fused_f8 tag={mpf.source_tag()} ABI={mod.ABI}", flush=True)

    # 1. Verify prefill_mxfp8_cudnn bucketed padding on unseen remainder M shapes
    for m, k, n in ((2670, 5120, 1856), (7715, 4096, 5120), (8188, 4096, 5120)):
        m_b = pmc.select_cudnn_bucket(m)
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
        w = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
        a_mx, a_sf = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
        w_mx, w_sf = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=True)
        a_pad, sf_pad = pmc.pad_mxfp8_for_cudnn(a_mx, a_sf, m, m_b, k)
        out_pad = flashinfer.mm_mxfp8(a_pad, w_mx.t(), sf_pad, w_sf, out_dtype=torch.bfloat16, backend="cudnn")
        out = out_pad[:m]
        ref = flashinfer.mm_mxfp8(a_mx, w_mx.t(), a_sf, w_sf, out_dtype=torch.bfloat16, backend="auto")
        diff = out.float() - ref.float()
        max_abs = float(diff.abs().max().item())
        rel_rms = float(torch.sqrt((diff * diff).mean()).item()) / (
            float(torch.sqrt((ref.float() ** 2).mean()).item()) + 1e-12
        )
        assert torch.isfinite(out).all().item() and rel_rms <= 1e-3, (
            f"dense pad mismatch M={m}: rel_rms={rel_rms:.4e} max_abs={max_abs:.4e}"
        )
        print(
            f"[gpu-parity] dense pad M={m} -> M_b={m_b} ({k}x{n}) OK rel_rms={rel_rms:.4e} max_abs={max_abs:.4e}",
            flush=True,
        )

    # 2. Verify mla_prefill_fused_f8 SWA-only (multi-chunk tok_offset) and Dual (remainder M)
    def _make_fp8_ds_mla_kv(num_blocks: int):
        # fp8_ds_mla block layout: 64*576 data+rope bytes followed by 64*8 segregated scale bytes.
        kv_flat = torch.zeros((num_blocks, 64 * 584), dtype=torch.uint8, device=dev)
        rows = kv_flat[:, : 64 * 576].view(num_blocks, 64, 576)
        data = (torch.randn((num_blocks, 64, 448), dtype=torch.float32, device=dev) * 0.5).to(torch.float8_e4m3fn)
        rope = (torch.randn((num_blocks, 64, 64), dtype=torch.bfloat16, device=dev) * 0.5).view(torch.uint8)
        rows[..., :448] = data.view(torch.uint8)
        rows[..., 448:576] = rope
        kv_flat[:, 64 * 576 :] = 127  # UE8M0 scale = 2^(127-127) = 1.0
        return kv_flat.view(num_blocks, 64, 1, 584)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    cos_sin = torch.randn((16384, 64), dtype=torch.float32, device=dev)
    sink = torch.randn((32,), dtype=torch.float32, device=dev) * 0.1
    wo_a_w = [(torch.randn((1024, 4096), dtype=torch.bfloat16, device=dev) * 0.1) for _ in range(4)]
    wo_a_q = [mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=True) for w in wo_a_w]
    w_cols = [q.t() for q, _ in wo_a_q]
    w_sfs = [sf for _, sf in wo_a_q]
    sm_scale = 1.0 / (512.0 ** 0.5)

    for mode, m, split_at in (("swa", 2670, 1000), ("dual", 2670, 0), ("dual", 8188, 0)):
        m_b = pmc.select_cudnn_bucket(m)
        n_blocks = (m + 63) // 64 + 4
        q = torch.randn((m, 32, 512), dtype=torch.bfloat16, device=dev) * 0.25
        kv_swa = _make_fp8_ds_mla_kv(n_blocks)
        positions = torch.arange(m, dtype=torch.int64, device=dev)
        swa_idx = torch.zeros((m, 128), dtype=torch.int32, device=dev)
        swa_len = torch.empty((m,), dtype=torch.int32, device=dev)
        for t in range(m):
            lo = max(0, t - 127)
            ln = t - lo + 1
            swa_len[t] = ln
            swa_idx[t, :ln] = torch.arange(lo, t + 1, dtype=torch.int32, device=dev)

        kv_extra = _make_fp8_ds_mla_kv(n_blocks) if mode == "dual" else None
        extra_idx = None
        extra_len = None
        if mode == "dual":
            topk_e = 512
            extra_idx = torch.randint(0, m, (m, topk_e), dtype=torch.int32, device=dev)
            extra_len = torch.full((m,), topk_e, dtype=torch.int32, device=dev)

        # Stock FlashInfer BF16 O + Triton fused_inv_rope_mxfp8_swizzled(m_bucket=m_b)
        ref_o = torch.empty((m, 32, 512), dtype=torch.bfloat16, device=dev)
        flashinfer_trtllm_batch_decode_sparse_mla_dsv4(
            query=q,
            swa_kv_cache=kv_swa,
            workspace_buffer=ws,
            sparse_indices=swa_idx,
            compressed_kv_cache=kv_extra,
            out=ref_o,
            bmm1_scale=sm_scale,
            sinks=sink,
            kv_layout="NHD",
            swa_topk_lens=swa_len,
            extra_sparse_indices=extra_idx,
            extra_sparse_topk_lens=extra_len,
        )
        ref_f8, ref_sf = pmc.fused_inv_rope_mxfp8_swizzled(
            ref_o, positions, cos_sin,
            n_groups=4, heads_per_group=8, nope_dim=448, rope_dim=64, quant_group_size=32,
            m_bucket=m_b,
        )

        # Production fused SM120 kernel (including multi-chunk tok_offset test when split_at > 0)
        out_f8 = torch.empty((4, m_b, 4096), dtype=torch.float8_e4m3fn, device=dev)
        if m_b > m:
            out_f8[:, m:, :].zero_()
        scale_i32 = torch.zeros((4, (m_b // 128) * 32 * 128), dtype=torch.int32, device=dev)

        chunks = ((0, split_at), (split_at, m)) if split_at > 0 else ((0, m),)
        for s0, s1 in chunks:
            if mode == "swa":
                mod.launch_swa_fused_f8(
                    q[s0:s1].contiguous(), kv_swa, swa_idx[s0:s1].contiguous(), swa_len[s0:s1].contiguous(),
                    sink, positions[s0:s1].contiguous(), cos_sin, out_f8, scale_i32, sm_scale, s0,
                )
            else:
                mod.launch_dual_fused_f8(
                    q[s0:s1].contiguous(), kv_swa, swa_idx[s0:s1].contiguous(), swa_len[s0:s1].contiguous(),
                    kv_extra, extra_idx[s0:s1].contiguous(), extra_len[s0:s1].contiguous(),
                    sink, positions[s0:s1].contiguous(), cos_sin, out_f8, scale_i32, sm_scale, s0,
                )
        got_sf = scale_i32.view(torch.uint8).reshape(4, -1)

        f8_eq = float((out_f8.view(torch.uint8) == ref_f8.view(torch.uint8)).float().mean().item())
        sf_eq = float((got_sf == ref_sf).float().mean().item())
        assert f8_eq == 1.0 and sf_eq == 1.0, f"{mode} M={m} parity failed: f8_eq={f8_eq} sf_eq={sf_eq}"

        # Verify end-to-end 4x mm_mxfp8(cudnn) matches bit-exact
        z_got = torch.empty((4, m_b, 1024), dtype=torch.bfloat16, device=dev)
        z_ref = torch.empty((4, m_b, 1024), dtype=torch.bfloat16, device=dev)
        for g in range(4):
            flashinfer.mm_mxfp8(out_f8[g], w_cols[g], got_sf[g], w_sfs[g], out=z_got[g], out_dtype=torch.bfloat16, backend="cudnn")
            flashinfer.mm_mxfp8(ref_f8[g], w_cols[g], ref_sf[g], w_sfs[g], out=z_ref[g], out_dtype=torch.bfloat16, backend="cudnn")
        wo_max_abs = float((z_got[:, :m, :].float() - z_ref[:, :m, :].float()).abs().max().item())
        assert wo_max_abs == 0.0, f"{mode} M={m} wo_a max_abs={wo_max_abs}"
        print(
            f"[gpu-parity] mla_prefill_fused_f8 mode={mode} M={m} -> M_b={m_b} split={split_at} "
            f"OK f8_eq={f8_eq:.6f} sf_eq={sf_eq:.6f} wo_a_max_abs={wo_max_abs:.1e}",
            flush=True,
        )

    torch.cuda.synchronize(dev)
    print("[gpu-parity] ALL CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    if "--gpu-parity" in sys.argv:
        raise SystemExit(run_gpu_parity())
    unittest.main()
