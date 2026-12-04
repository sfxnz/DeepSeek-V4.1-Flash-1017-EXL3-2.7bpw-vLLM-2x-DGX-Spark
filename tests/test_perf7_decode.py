#!/usr/bin/env python3
"""Perf7 Decode / DSpark / mHC / SAM unit tests (CPU-only by default) + GPU parity CLI.

Covers:
  - Track A1: dense_gemv M<=24/32 streaming-activation ring configs, GB10 smem bounds,
    kTable compilation alignment, and M>32 clean fallback.
  - Track A2: dspark_fast_draft (local top-k, wkv 128-row alignment), dspark_fused_markov.cu,
    and moe_prep_fused + dspark_adaptive fused remap safety & fallback.
  - Track B3(c): mhc_det_post_norm_li kernel & DeepseekV4DecoderLayer.forward source patch
    verified verbatim against tests/fixtures/dsv41_model_e13.pin.py.
  - Track B2: sam_draft_ext.py causal Suffix Automaton, Arctic adaptive cap, async lookahead,
    hysteresis cooldown/recovery, and budget clamping.
  - Standing invariants: stdlib-only top-level imports and zero em dashes (U+2014).

Optional GPU parity & compute-sanitizer check (for @gpu-profiler under flock):
  python3 tests/test_perf7_decode.py --gpu-parity
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "docker" / "patch"
FIX = ROOT / "tests" / "fixtures"
if str(PATCH) not in sys.path:
    sys.path.insert(0, str(PATCH))

import dense_gemv as dg  # noqa: E402
import dspark_adaptive as da  # noqa: E402
import dspark_block2 as db2  # noqa: E402
import dspark_fast_draft as dfd  # noqa: E402
import mhc_det  # noqa: E402
import moe_prep_fused as mpf  # noqa: E402
import sam_draft_ext as sde  # noqa: E402

GB10_OPTIN_SMEM = 101376  # 99 KiB max dynamic shared memory per SM on sm_121a


def _use_stream_act(w: int, s: int, kc: int, smode: int, mr: int) -> bool:
    return (kc == 512) and ((mr >= 24) or (mr >= 16 and w >= 3))


def _smem_bytes(w: int, s: int, kc: int, smode: int, mr: int, k: int) -> int:
    kbs = kc // 32
    a_bytes = 16 * kc
    sc_bytes = ((kbs + 15) // 16 * 16) if smode == 0 else (16 * kbs)
    stage_bytes = (a_bytes + sc_bytes + 127) & ~127
    if _use_stream_act(w, s, kc, smode, mr):
        act_slot = (mr * kc + ((mr * kbs + 15) & ~15) + 127) & ~127
        return w * s * stage_bytes + 2 * act_slot
    return w * s * stage_bytes + mr * k + ((mr * (k >> 5) + 15) & ~15)


class TrackA1DenseGemvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cu_src = (PATCH / "dense_gemv_kernel.cu").read_text(encoding="utf-8")
        table = self.cu_src.split("static const Entry kTable[] = {", 1)[1].split("};", 1)[0]
        self.compiled = {
            (int(w), int(s), int(kc), 0 if sm == "COMPACT32" else 1, int(mr))
            for w, s, kc, sm, mr in re.findall(
                r"DSV41_GEMV_BOTH_INPUTS\((\d+), (\d+), (\d+), (COMPACT32|TILE), (\d+)\)", table
            )
        }

    def test_fast_crossover_boundaries_within_smem(self) -> None:
        self.assertEqual(dg.MAX_M, 24)
        self.assertEqual(dg.WOA_MAX_M, 20)
        expected_caps = {
            "qkv_a": 16,
            "wq_b": 20,
            "wo_b": 20,
            "shared_gate_up": 16,
            "shared_down": 24,
            "engram_wkv": 8,
            "engram_wkv_tp": 8,
            "main_proj": 4,
            "lm_head": 8,
        }
        for (k, n), (name, kc, smode, buckets) in dg.CONFIGS.items():
            cap = expected_caps[name]
            self.assertIsNotNone(dg.pick(buckets, cap), f"{name} missing M={cap} bucket")
            self.assertIsNone(dg.pick(buckets, cap + 1), f"{name} must route M>{cap} to faster b12x")
            for max_m, w, s, mr in buckets:
                self.assertIn((w, s, kc, smode, mr), self.compiled, f"{name} M<={max_m} not in kTable")
                smem = _smem_bytes(w, s, kc, smode, mr, k)
                self.assertLessEqual(
                    smem, GB10_OPTIN_SMEM, f"{name} M<={max_m} smem={smem} exceeds GB10 {GB10_OPTIN_SMEM}"
                )

    def test_woa_fast_cap_within_smem(self) -> None:
        name, kc, smode, buckets = dg.WOA_CONFIG
        self.assertIsNotNone(dg.pick(buckets, 20))
        self.assertIsNone(dg.pick(buckets, 21))
        for max_m, w, s, mr in buckets:
            self.assertIn((w, s, kc, smode, mr), self.compiled, f"{name} M<={max_m}")
            smem = _smem_bytes(w, s, kc, smode, mr, dg.WOA_K)
            self.assertLessEqual(smem, GB10_OPTIN_SMEM)

    def test_single_smem_attr_and_unified_stream_ring_present(self) -> None:
        self.assertEqual(self.cu_src.count("cudaFuncSetAttribute("), 1)
        self.assertIn("use_stream_act", self.cu_src)
        self.assertIn("act_stage_chunked", self.cu_src)
        self.assertIn("unified barrier: step s consumed", self.cu_src)


class TrackA2DSparkFastDraftTests(unittest.TestCase):
    def test_env_parsing(self) -> None:
        self.assertEqual(dfd.local_topk_from_env({}), 0)
        self.assertEqual(dfd.local_topk_from_env({"DSV41_DSPARK_LOCAL_TOPK": "512"}), 512)
        with self.assertRaises(ValueError):
            dfd.local_topk_from_env({"DSV41_DSPARK_LOCAL_TOPK": "-1"})
        self.assertFalse(dfd.wkv_slice_from_env({}))
        self.assertTrue(dfd.wkv_slice_from_env({"DSV41_DSPARK_WKV_SLICE": "1"}))
        self.assertTrue(dfd.fused_markov_from_env({}))
        self.assertFalse(dfd.fused_markov_from_env({"DSV41_DSPARK_FUSED_MARKOV": "0"}))
        self.assertEqual(dfd.markov_parts_from_env({}), 16)
        self.assertEqual(dfd.markov_parts_from_env({"DSV41_DSPARK_MARKOV_PARTS": "32"}), 32)
        with self.assertRaises(ValueError):
            dfd.markov_parts_from_env({"DSV41_DSPARK_MARKOV_PARTS": "0"})

    def test_wkv_slice_alignment(self) -> None:
        self.assertEqual(dfd.compute_wkv_slice_bounds(1792, 1280), (1280, 512))
        self.assertIsNone(dfd.compute_wkv_slice_bounds(1792, 1200))  # not 128-aligned
        self.assertIsNone(dfd.compute_wkv_slice_bounds(1280, 1280))  # zero wkv rows
        self.assertIsNone(dfd.compute_wkv_slice_bounds(1792, 0))

    def test_wkv_slice_swizzled_scale_is_1d_and_exact(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available on host")
        # 1792 = 14*128 rows, K=5120 -> 160 scale cols = 40*4 tiles
        full_2d = (torch.arange(1792 * 160, dtype=torch.int64) % 251).to(torch.uint8).view(1792, 160)
        # Replicate FlashInfer F8_128x4 swizzle on CPU: [N//128, 128, K_sc//4, 4] -> permute -> flatten 1D
        def _swz_1d(s2d):
            n, ks = s2d.shape
            return s2d.view(n // 128, 4, 32, ks // 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(-1)

        ws_full = _swz_1d(full_2d)
        ws_sliced = dfd.slice_swizzled_mxfp8_scale(ws_full, 1792, 1280, 512)
        ws_ref = _swz_1d(full_2d[1280:1792])
        self.assertEqual(ws_sliced.dim(), 1)
        self.assertEqual(tuple(ws_sliced.shape), (512 * 160,))
        self.assertTrue(ws_sliced.is_contiguous())
        self.assertTrue(torch.equal(ws_sliced, ws_ref))

    def test_fused_markov_cu_signature(self) -> None:
        src = (PATCH / "dspark_fused_markov.cu").read_text(encoding="utf-8")
        self.assertIn("dspark_markov_part_bf16", src)
        self.assertIn("dspark_markov_reduce_bf16", src)
        self.assertIn("long long* __restrict__ draft_tokens_out", src)
        self.assertIn("(long long)wid", src)
        self.assertIn("s_best_val[8]", src)
        self.assertIn("conf_out", src)

    def test_lmhead_vocab_bounds_uses_shard_indices(self) -> None:
        class _ShardIdx:
            org_vocab_start_index = 64640
            org_vocab_end_index = 129280

        class _LMHead:
            shard_indices = _ShardIdx()

        start, valid = dfd._lmhead_vocab_bounds(_LMHead(), tp_rank=0, v_local=64640, vocab_size=129280)
        self.assertEqual((start, valid), (64640, 64640))

        # Padded last shard: org_vocab_end_index < start + v_local
        class _PaddedShardIdx:
            org_vocab_start_index = 64640
            org_vocab_end_index = 129000

        class _PaddedLMHead:
            shard_indices = _PaddedShardIdx()

        self.assertEqual(
            dfd._lmhead_vocab_bounds(_PaddedLMHead(), tp_rank=1, v_local=64640, vocab_size=129280),
            (64640, 64360),
        )

    def test_resolve_anchor_idx_prefers_pbd(self) -> None:
        class _Spec:
            _anchor_idx = "base_anchor"
            _dsv41_pbd_anchors = {5: "pbd_anchor_5"}

        self.assertEqual(dfd._resolve_anchor_idx(_Spec(), 5), "pbd_anchor_5")
        self.assertEqual(dfd._resolve_anchor_idx(_Spec(), 3), "base_anchor")

    def test_fused_markov_dtype_and_confidence_guards(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available on host")
        from types import SimpleNamespace

        def _make_spec(*, dt_dtype=torch.int64, with_markov=True, conf_dim=64 + 16):
            w1 = torch.zeros((32, 16), dtype=torch.bfloat16)
            w2 = torch.zeros((32, 16), dtype=torch.bfloat16)
            ch = SimpleNamespace(
                with_markov=with_markov,
                proj=SimpleNamespace(weight=torch.zeros((1, conf_dim), dtype=torch.float32), bias=None),
            )
            return SimpleNamespace(
                vocab_size=32,
                enable_adaptive_verification=True,
                input_buffers=SimpleNamespace(input_ids=torch.zeros((16,), dtype=torch.int32)),
                _anchor_idx=torch.zeros((4,), dtype=torch.int64),
                sample_indices=torch.arange(10, dtype=torch.int64),
                draft_tokens=torch.zeros((4, 5), dtype=dt_dtype),
                draft_token_confidence_probs=torch.zeros((4, 5), dtype=torch.float32),
                model=SimpleNamespace(
                    logits_processor=SimpleNamespace(scale=1.0),
                    model=SimpleNamespace(
                        markov_head=SimpleNamespace(
                            markov_w1=SimpleNamespace(weight=w1),
                            markov_w2=SimpleNamespace(weight=w2),
                        ),
                        confidence_head=ch,
                    ),
                ),
            )

        packed = torch.zeros((5, 8, 2), dtype=torch.int32)
        head = torch.zeros((10, 64), dtype=torch.bfloat16)

        # Rejects int32 draft_tokens (64-bit pointer safety).
        with self.assertRaisesRegex(RuntimeError, "int64"):
            dfd._run_fused_markov_greedy(_make_spec(dt_dtype=torch.int32), 1, head, packed, 8, 5)
        # Rejects confidence_head with with_markov=False.
        with self.assertRaisesRegex(RuntimeError, "with_markov=True"):
            dfd._run_fused_markov_greedy(_make_spec(with_markov=False, conf_dim=64), 1, head, packed, 8, 5)
        # Rejects wrong confidence_head weight dim.
        with self.assertRaisesRegex(RuntimeError, "numel"):
            dfd._run_fused_markov_greedy(_make_spec(with_markov=True, conf_dim=64), 1, head, packed, 8, 5)

    def test_moe_prep_fused_remap_controls_and_eager_vs_capture(self) -> None:
        self.assertTrue(mpf.fuse_remap_enabled({}))
        self.assertFalse(mpf.fuse_remap_enabled({"DSV41_MOE_PREP_FUSE_REMAP": "0"}))
        self.assertEqual(mpf.fused_remap_max_rows(), 24)
        self.assertFalse(mpf.is_fused_remap_active())

        # Temporarily simulate armed fused remap state to verify eager m>=9 vs capture m<=24.
        saved = dict(mpf._STATE)
        try:
            mpf._STATE["armed"] = True
            mpf._STATE["fuse_remap"] = True
            mpf._STATE["remap_provider"] = lambda n: (None, None)
            mpf._STATE["remap_max_rows"] = 24
            # Eager m<=8: moe_prefill_tc never intercepts -> fused remap ON.
            self.assertTrue(mpf.should_fuse_remap_for(6, capturing=False))
            self.assertTrue(mpf.should_fuse_remap_for(8, capturing=False))
            # Eager 9<=m<=24: moe_prefill_tc may intercept -> fused remap OFF (router remap runs).
            self.assertFalse(mpf.should_fuse_remap_for(9, capturing=False))
            self.assertFalse(mpf.should_fuse_remap_for(16, capturing=False))
            self.assertFalse(mpf.should_fuse_remap_for(24, capturing=False))
            # Inside CUDA graph capture m<=24: moe_prefill_tc falls back -> fused remap ON.
            self.assertTrue(mpf.should_fuse_remap_for(9, capturing=True))
            self.assertTrue(mpf.should_fuse_remap_for(24, capturing=True))
            # Above max_rows -> OFF even in capture.
            self.assertFalse(mpf.should_fuse_remap_for(25, capturing=True))
            # Dynamic disarm -> OFF everywhere immediately.
            mpf._STATE["armed"] = False
            self.assertFalse(mpf.should_fuse_remap_for(6, capturing=False))
            self.assertFalse(mpf.should_fuse_remap_for(24, capturing=True))
        finally:
            mpf._STATE.clear()
            mpf._STATE.update(saved)

    def test_adaptive_remap_live_disarm_and_eager_m9_fallback(self) -> None:
        # Pure-Python mock verifying AdaptiveVerify.remap honors shared eager/capture predicate
        # and automatically resumes if moe_prep_fused disarms dynamically.
        class _FakeTensor:
            def __init__(self, n: int):
                self.shape = (n, 6)
                self._n = n
                self.calls = []

            def numel(self) -> int:
                return self._n

            def __getitem__(self, sl):
                return self

            def unsqueeze(self, d):
                return self

            def masked_fill(self, m, v):
                self.calls.append(("masked_fill", v))
                return self

            def index_select(self, d, s):
                self.calls.append(("index_select", d))
                return self

        av = object.__new__(da.AdaptiveVerify)
        av.src = _FakeTensor(64)
        av.masked = _FakeTensor(64)
        av.fused_remap_max_rows = 24
        active = [True]
        capturing = [False]
        av._fused_remap_active_fn = lambda: active[0]
        av._fused_remap_for_fn = lambda n: active[0] and n <= 24 and (n <= 8 or capturing[0])

        # Eager m=6: fused remap active -> router remap skipped (0 kernel calls).
        w6, ids6 = _FakeTensor(6), _FakeTensor(6)
        av.remap(w6, ids6)
        self.assertEqual(w6.calls, [])
        self.assertEqual(ids6.calls, [])

        # Eager m=16 (9..24): moe_prefill_tc may intercept -> router remap MUST run!
        w16, ids16 = _FakeTensor(16), _FakeTensor(16)
        av.remap(w16, ids16)
        self.assertEqual(len(w16.calls), 1)
        self.assertEqual(len(ids16.calls), 1)

        # Captured graph m=24: router remap skipped (baked into _moe_prep_kernel).
        capturing[0] = True
        w24, ids24 = _FakeTensor(24), _FakeTensor(24)
        av.remap(w24, ids24)
        self.assertEqual(w24.calls, [])
        self.assertEqual(ids24.calls, [])

        # Prefill m=32: router remap runs normally.
        w32, ids32 = _FakeTensor(32), _FakeTensor(32)
        av.remap(w32, ids32)
        self.assertEqual(len(w32.calls), 1)
        self.assertEqual(len(ids32.calls), 1)

        # If moe_prep_fused disarms, router remap resumes immediately on m<=8 and captured m=24.
        active[0] = False
        av.remap(w6, ids6)
        self.assertEqual(len(w6.calls), 1)
        self.assertEqual(len(ids6.calls), 1)


class TrackB3cMhcPostNormLiTests(unittest.TestCase):
    def test_kernel_defined_in_mhc_det_cu(self) -> None:
        src = (PATCH / "mhc_det.cu").read_text(encoding="utf-8")
        self.assertIn("mhc_det_post_norm_li", src)
        self.assertIn("norm_li_finish_from_rounded", src)

    def test_patch_decoder_layer_forward_on_pinned_model(self) -> None:
        pin = (FIX / "dsv41_model_e13.pin.py").read_text(encoding="utf-8")
        tree = ast.parse(pin)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4DecoderLayer")
        fwd = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        src = "".join(pin.splitlines(keepends=True)[fwd.lineno - 1 : fwd.end_lineno])

        patched = mhc_det.patch_decoder_layer_forward_source(src)
        ast.parse(patched)
        self.assertEqual(patched.count("_dsv41_mhc_post_and_pre("), 2)
        # Engram path remains unfused so engram runs strictly between post and pre.
        self.assertIn("residual = self.engram(", patched)
        # Idempotent
        self.assertEqual(mhc_det.patch_decoder_layer_forward_source(patched), patched)
        # Refuses drifted source
        with self.assertRaises(ValueError):
            mhc_det.patch_decoder_layer_forward_source(src.replace("self.hc_ffn_fn", "self.hc_mlp_fn"))

    def test_fuse_env_default_on(self) -> None:
        self.assertTrue(mhc_det.fuse_post_li_from_env({}))
        self.assertFalse(mhc_det.fuse_post_li_from_env({"DSV41_MHC_DET_FUSE_POST_LI": "0"}))


class TrackB2SamDraftExtTests(unittest.TestCase):
    def test_config_from_env(self) -> None:
        c0 = sde.config_from_env({})
        self.assertFalse(c0.enabled)
        c1 = sde.config_from_env({"DSV41_SAM_DRAFT_EXT": "1", "DSV41_SAM_MAX_EXTRA": "10", "DSV41_SAM_MIN_MATCH": "4"})
        self.assertTrue(c1.enabled)
        self.assertEqual(c1.max_extra, 10)
        self.assertEqual(c1.min_match_len, 4)
        c_zero = sde.config_from_env({"DSV41_SAM_DRAFT_EXT": "1", "DSV41_SAM_MAX_EXTRA": "0"})
        self.assertFalse(c_zero.enabled)
        with self.assertRaises(ValueError):
            sde.config_from_env({"DSV41_SAM_MIN_MATCH": "0"})

    def test_sam_causality_freshest_endpos_and_cap(self) -> None:
        sam = sde.CausalSuffixAutomaton()
        # Two occurrences of [10, 20, 30, 40]: first followed by [1, 2, 3], second by [7, 8, 9, 10, 11]
        sam.extend_many([10, 20, 30, 40, 1, 2, 3, 99, 10, 20, 30, 40, 7, 8, 9, 10, 11])
        mlen, ext = sam.query([10, 20, 30, 40], min_match_len=4, max_tokens=10, spec_factor=1.0)
        self.assertEqual(mlen, 4)
        # Arctic cap: min(10, int(1.0 * 4)) = 4 tokens from freshest occurrence!
        self.assertEqual(ext, [7, 8, 9, 10])

        # Async lookahead skip_after_match=5
        sam2 = sde.CausalSuffixAutomaton()
        sam2.extend_many(list(range(100, 130)))
        mlen2, ext2 = sam2.query([100, 101, 102, 103, 104, 105], min_match_len=4, max_tokens=10, skip_after_match=5)
        self.assertEqual(mlen2, 6)
        self.assertEqual(ext2, [111, 112, 113, 114, 115, 116])

        # Strictly causal: pattern matching only at end of stream yields []
        mlen3, ext3 = sam2.query([126, 127, 128, 129], min_match_len=4, max_tokens=5)
        self.assertEqual((mlen3, ext3), (0, []))

    def test_tracker_hysteresis_and_budget(self) -> None:
        cfg = sde.SAMConfig(enabled=True, max_extra=10, min_match_len=4, hysteresis_miss=2, cooldown_steps=2)
        tr = sde.RequestSAMTracker(cfg)
        prompt = list(range(1, 50))
        tr.on_add_request("r1", prompt)
        # Match [10..15] -> returns continuation starting at 16
        ext = tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15], remaining_tokens_budget=20)
        self.assertEqual(ext[:5], [16, 17, 18, 19, 20])
        # Simulate 2 consecutive SAM misses (only <=5 tokens accepted) -> enters 2-step cooldown
        tr.on_committed_tokens("r1", [11, 12], k_base=5)
        tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15], remaining_tokens_budget=20)
        tr.on_committed_tokens("r1", [11], k_base=5)
        # Cooldown step 1 & 2 return empty
        self.assertEqual(tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15]), [])
        self.assertEqual(tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15]), [])
        # Cooldown expired -> resumes proposing, clamped by remaining_tokens_budget=7 -> at most 2 extra
        ext_after = tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15], remaining_tokens_budget=7)
        self.assertEqual(len(ext_after), 2)
        tr.on_remove_request("r1")
        self.assertEqual(tr.propose_extension("r1", k_base=5, dspark_drafts=[11, 12, 13, 14, 15]), [])

    def test_monotonic_counting_zero_false_triggers(self) -> None:
        sam = sde.CausalSuffixAutomaton()
        # Unique ascending tokens never repeat a 4-gram
        for i in range(1, 200):
            _, ext = sam.query([i - 3, i - 2, i - 1, i], min_match_len=4, max_tokens=10)
            self.assertEqual(ext, [])
            sam.extend(i)

    def test_sam_propose_wrap_composes_without_shadowing_and_clears_tail(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available on host")
        import inspect
        from types import SimpleNamespace

        # 1. Verify _wrap_speculator_propose wraps base DFlash class without shadowing
        #    on subclass DSpark and preserves exact inspect.signature for prefill_dspark_slice.
        events = []

        class _BaseDFlash:
            num_speculative_steps = 5
            max_num_reqs = 4

            def propose(self, input_batch, last_hidden_states, aux_hidden_states, dummy_run=False):
                events.append("base")
                return torch.arange(5, dtype=torch.int64).unsqueeze(0)

        class _SubDSpark(_BaseDFlash):
            pass

        spec = _SubDSpark()
        self.assertTrue(sde._wrap_speculator_propose(spec, max_extra=4, base_cls=_BaseDFlash))
        self.assertNotIn("propose", _SubDSpark.__dict__)
        self.assertEqual(
            tuple(inspect.signature(_BaseDFlash.propose).parameters),
            ("self", "input_batch", "last_hidden_states", "aux_hidden_states", "dummy_run"),
        )
        # Simulate prefill_dspark_slice wrapping _BaseDFlash.propose AFTER sam_draft_ext:
        orig_p = _BaseDFlash.propose

        def _slice_hook(self, input_batch, last_hidden_states, aux_hidden_states, dummy_run=False):
            events.append("slice")
            return orig_p(self, input_batch, last_hidden_states, aux_hidden_states, dummy_run=dummy_run)

        _BaseDFlash.propose = _slice_hook
        out = spec.propose("b", "h", "a", dummy_run=False)
        self.assertEqual(events, ["slice", "base"])
        self.assertEqual(tuple(out.shape), (1, 9))
        self.assertEqual(out[0, :5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(out[0, 5:].tolist(), [0, 0, 0, 0])

        # 2. Verify _apply_sam_tails zero-pads unused tail [k_base + n_copy : k_wide],
        #    clears stale SAM tail on subsequent step when n_copy == 0, and NEVER clobbers
        #    GPU-written Block-2 tokens when sched_drafts carries all-(-1) placeholders.
        runner = SimpleNamespace(
            _dsv41_sam_k_base=5,
            _dsv41_sam_k_wide=9,
            _dsv41_sam_dirty_rows=set(),
            req_states=SimpleNamespace(
                req_id_to_index={"r0": 0},
                draft_tokens=torch.full((2, 9), 99, dtype=torch.int64),
            ),
        )
        sde._apply_sam_tails(runner, SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5, 70, 71]}))
        self.assertEqual(runner.req_states.draft_tokens[0, 5:].tolist(), [70, 71, 0, 0])
        # Block-2 all-(-1) placeholders leave existing GPU draft_tokens[0, 5:] untouched.
        runner.req_states.draft_tokens[0, 5:] = torch.tensor([81, 82, 83, 84], dtype=torch.int64)
        sde._apply_sam_tails(runner, SimpleNamespace(scheduled_spec_decode_tokens={"r0": [-1] * 9}))
        self.assertEqual(runner.req_states.draft_tokens[0, 5:].tolist(), [81, 82, 83, 84])
        # Next SAM step followed by base-k step clears stale SAM tail to 0.
        sde._apply_sam_tails(runner, SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5, 70]}))
        sde._apply_sam_tails(runner, SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5]}))
        self.assertEqual(runner.req_states.draft_tokens[0, 5:].tolist(), [0, 0, 0, 0])

        # 3. Verify _widen_samplers_for_sam widens rejection_sampler & sampler after load_model.
        runner.rejection_sampler = SimpleNamespace(num_speculative_steps=5)
        runner.sampler = SimpleNamespace(num_speculative_tokens=6)
        sde._widen_samplers_for_sam(runner)
        self.assertEqual(runner.rejection_sampler.num_speculative_steps, 9)
        self.assertEqual(runner.sampler.num_speculative_tokens, 10)

        # 4. Verify _prepare_with_sam accepts batch_desc as keyword arg, temporarily bumps
        #    decode_query_len for SAM steps, and restores it cleanly (including on exception).
        runner.decode_query_len = 6
        seen_dql = []

        def _orig_prepare(self, scheduler_output, batch_req_state, batch_desc):
            seen_dql.append((self.decode_query_len, batch_desc))
            return "ok"

        # Normal k=5 step leaves decode_query_len untouched at 6.
        res1 = sde._prepare_with_sam(
            runner, _orig_prepare,
            SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5]}),
            "state", batch_desc="desc5",
        )
        self.assertEqual(res1, "ok")
        self.assertEqual(seen_dql[-1], (6, "desc5"))
        self.assertEqual(runner.decode_query_len, 6)

        # SAM-extended step (len=8 > k_base=5) temporarily bumps decode_query_len to 9 then restores 6.
        res2 = sde._prepare_with_sam(
            runner, _orig_prepare,
            SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5, 70, 71, 72]}),
            "state", batch_desc="desc8",
        )
        self.assertEqual(res2, "ok")
        self.assertEqual(seen_dql[-1], (9, "desc8"))
        self.assertEqual(runner.decode_query_len, 6)

        # Exception inside orig_prepare still restores decode_query_len to 6.
        def _boom_prepare(self, *a, **kw):
            seen_dql.append((self.decode_query_len, "boom"))
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            sde._prepare_with_sam(
                runner, _boom_prepare,
                SimpleNamespace(scheduled_spec_decode_tokens={"r0": [1, 2, 3, 4, 5, 70, 71, 72, 73]}),
                "state", batch_desc="desc9",
            )
        self.assertEqual(seen_dql[-1], (10, "boom"))
        self.assertEqual(runner.decode_query_len, 6)

    def test_engagement_audit_markers_present_literally(self) -> None:
        tools_dir = ROOT / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import engagement_audit as ea

        for name in ("dspark_fast_draft.py", "sam_draft_ext.py", "dspark_block2.py"):
            p = PATCH / name
            src = p.read_text(encoding="utf-8")
            found = ea.markers(p)
            self.assertIn("LOG_DISARMED", found, name)
            for marker in found.get("LOG_ENGAGED", ()) + found["LOG_DISARMED"]:
                self.assertGreaterEqual(src.count(marker), 2, f"{name}: {marker!r}")


class TrackC1DSparkBlock2Tests(unittest.TestCase):
    def test_env_and_depth_by_batch_no_hard_cap(self) -> None:
        cfg_off = db2.config_from_env({})
        self.assertFalse(cfg_off.enabled)
        self.assertEqual(cfg_off.depth_for_batch(1, 5), 0)

        cfg = db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1"})
        self.assertTrue(cfg.enabled)
        self.assertAlmostEqual(cfg.tau_b1_min, 0.80)
        self.assertEqual(cfg.depth_for_batch(1, 5), 4)
        self.assertEqual(cfg.depth_for_batch(2, 5), 4)
        self.assertEqual(cfg.depth_for_batch(3, 5), 0)
        self.assertEqual(cfg.depth_for_batch(4, 5), 0)
        self.assertEqual(cfg.depth_for_batch(5, 5), 0)
        self.assertEqual(cfg.max_extra_for_k(5), 4)

        # No arbitrary batch ceiling: user can enable B=1..128 via env.
        cfg_wide = db2.config_from_env({
            "DSV41_DSPARK_BLOCK2": "1",
            "DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH": "1-128:5",
        })
        self.assertEqual(cfg_wide.depth_for_batch(64, 5), 5)
        self.assertEqual(cfg_wide.depth_for_batch(128, 5), 5)

        with self.assertRaises(ValueError):
            db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1", "DSV41_DSPARK_BLOCK2_TAU_B1": "1.5"})
        with self.assertRaises(ValueError):
            db2.parse_depth_by_batch("4-2:3")

    def test_hysteresis_and_sam_first_arbitration(self) -> None:
        cfg = db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1"})
        gate = db2.Block2SchedulerGate(cfg)
        gate.on_add_request("r1")
        self.assertFalse(gate.is_armed("r1"))

        # Prose steps (< 5 accepted) never arm Block-2.
        for tok_cnt in (2, 3, 4, 3, 2):
            gate.on_committed_step("r1", tok_cnt, k_base=5)
            self.assertFalse(gate.is_armed("r1"))

        # Two consecutive 5/5 hits arm Block-2.
        gate.on_committed_step("r1", 6, k_base=5)
        self.assertFalse(gate.is_armed("r1"))
        gate.on_committed_step("r1", 6, k_base=5)
        self.assertTrue(gate.is_armed("r1"))

        # SAM takes priority at 0 ms GPU cost when SAM returns a match.
        mode, k_ext, ext = gate.select_extension_mode("r1", [101, 102, 103], batch_size=1, k_base=5)
        self.assertEqual((mode, k_ext, ext), ("sam", 3, [101, 102, 103]))

        # When SAM returns [], Block-2 emits [-1]*4 placeholders for B=1 and 0 for default B=4.
        mode1, k1, ext1 = gate.select_extension_mode("r1", [], batch_size=1, k_base=5)
        self.assertEqual((mode1, k1, ext1), ("block2", 4, [-1, -1, -1, -1]))
        mode4, k4, ext4 = gate.select_extension_mode("r1", [], batch_size=4, k_base=5)
        self.assertEqual((mode4, k4, ext4), ("none", 0, []))

        # Structured output requests stay on k_base.
        self.assertEqual(
            gate.select_extension_mode("r1", [], batch_size=1, k_base=5, use_structured_output=True),
            ("none", 0, []),
        )

        # Two consecutive 0-extra Block-2 steps trigger backoff + cooldown.
        gate.on_committed_step("r1", 6, k_base=5, scheduled_b2=4)  # 5 accepted, 0 extra -> b2_zero_streak=1
        self.assertTrue(gate.is_armed("r1"))
        gate.on_committed_step("r1", 6, k_base=5, scheduled_b2=4)  # 5 accepted, 0 extra -> backoff + cooldown=4
        self.assertFalse(gate.is_armed("r1"))

        # Single miss disarms immediately once re-armed.
        gate.on_add_request("r2")
        gate.on_committed_step("r2", 6, k_base=5, scheduled_b2=0)
        gate.on_committed_step("r2", 6, k_base=5, scheduled_b2=0)
        self.assertTrue(gate.is_armed("r2"))
        gate.on_committed_step("r2", 4, k_base=5, scheduled_b2=0)
        self.assertFalse(gate.is_armed("r2"))

    def test_async_pipeline_lag_never_false_locks_block2(self) -> None:
        cfg = db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1"})
        gate = db2.Block2SchedulerGate(cfg)
        gate.on_add_request("r1")

        req_spec_len = 5
        in_flight: list[int] = []
        k9_steps = 0
        total_drafted = 0
        total_accepted = 0
        committed_steps = 0
        for _ in range(25):
            k_sched = req_spec_len
            in_flight.append(k_sched)
            if k_sched == 9:
                k9_steps += 1
            # AsyncScheduler schedules next step BEFORE current step's output commits!
            _, k_b2, _ = gate.select_extension_mode("r1", [], batch_size=1, k_base=5)
            req_spec_len = 5 + k_b2
            if len(in_flight) >= 2:
                prev_k = in_flight.pop(0)
                committed_steps += 1
                total_drafted += prev_k
                total_accepted += prev_k
                gate.on_committed_step(
                    "r1", 1 + prev_k, k_base=5, scheduled_b2=max(0, prev_k - 5),
                )
        # Steps 0..3 are k=5 (enter_streak=2 + 1-step async lag), then all 21 remaining steps stay k=9!
        self.assertEqual(k9_steps, 21)
        self.assertGreaterEqual(total_drafted / committed_steps, 8.2)
        self.assertGreaterEqual(1.0 + total_accepted / committed_steps, 9.2)
        self.assertTrue(gate.is_armed("r1"))

    def test_worker_lockstep_resolution_and_prepare_restore(self) -> None:
        from types import SimpleNamespace

        cfg = db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1"})
        gate = db2.Block2SchedulerGate(cfg)

        # Prose step: next_spec_tokens == 5 -> 0 GPU Block-2 triggers.
        any_b2, per_req = db2.resolve_worker_block2_depths(
            ["r0", "r1"], {"r0": [-1] * 5, "r1": [-1] * 5}, gate, cfg, k_base=5,
            has_prefill=False, has_structured_output=False, next_spec_tokens=5,
        )
        self.assertFalse(any_b2)
        self.assertEqual(per_req, [0, 0])

        # Async EngineCore signal next_spec_tokens == 9 with r0 SAM-owned, r1 Block-2.
        any_b2, per_req = db2.resolve_worker_block2_depths(
            ["r0", "r1"], {"r0": [-1] * 5 + [42, 43], "r1": [-1] * 5}, gate, cfg, k_base=5,
            has_prefill=False, has_structured_output=False, next_spec_tokens=9,
        )
        self.assertTrue(any_b2)
        self.assertEqual(per_req, [0, 4])

        # Prefill or structured-output batch always suppresses Block-2.
        self.assertEqual(
            db2.resolve_worker_block2_depths(["r0"], {}, gate, cfg, 5, has_prefill=True, next_spec_tokens=9),
            (False, [0]),
        )
        self.assertEqual(
            db2.resolve_worker_block2_depths(["r0"], {}, gate, cfg, 5, has_prefill=False, has_structured_output=True, next_spec_tokens=9),
            (False, [0]),
        )

        # Verify _widen_samplers_for_block2 and _prepare_with_block2 restore decode_query_len.
        spec = SimpleNamespace(_dsv41_b2_pending=(False, ()))
        runner = SimpleNamespace(
            _dsv41_b2_k_base=5,
            _dsv41_b2_k_wide=9,
            _dsv41_b2_worker_gate=gate,
            speculator=spec,
            rejection_sampler=SimpleNamespace(num_speculative_steps=5),
            sampler=SimpleNamespace(num_speculative_tokens=6),
            decode_query_len=6,
        )
        db2._widen_samplers_for_block2(runner)
        self.assertEqual(runner.rejection_sampler.num_speculative_steps, 9)
        self.assertEqual(runner.sampler.num_speculative_tokens, 10)

        seen = []

        def _orig_prepare(self, scheduler_output, batch_req_state, batch_desc):
            seen.append(self.decode_query_len)
            return SimpleNamespace(req_ids=["r0"], num_reqs=1, has_prefill=False)

        so = SimpleNamespace(
            scheduled_spec_decode_tokens={"r0": [-1] * 9},
            has_structured_output_requests=False,
            num_spec_tokens_to_schedule=9,
        )
        db2._prepare_with_block2(runner, cfg, _orig_prepare, so, "st", batch_desc="d9")
        self.assertEqual(seen, [10])
        self.assertEqual(runner.decode_query_len, 6)
        self.assertEqual(spec._dsv41_b2_pending, (True, [4]))

    def test_wide_spec_metrics_compatibility(self) -> None:
        try:
            from vllm.v1.metrics.stats import RequestSpecDecodeMetrics
            from vllm.v1.spec_decode.metrics import SpecDecodingStats
        except ImportError:
            self.skipTest("vllm metrics not available on host")
        db2._patch_wide_spec_metrics()
        st = SpecDecodingStats.new(5)
        st.observe_draft(num_draft_tokens=9, num_accepted_tokens=8)
        self.assertEqual(st.num_drafts, 1)
        self.assertEqual(st.num_draft_tokens, 9)
        self.assertEqual(st.num_accepted_tokens, 8)
        self.assertEqual(len(st.num_accepted_tokens_per_pos), 5)
        self.assertEqual(st.num_accepted_tokens_per_pos, [1, 1, 1, 1, 1])

        rm = RequestSpecDecodeMetrics.new(5)
        rm.observe(num_draft_tokens=9, num_accepted=8)
        self.assertEqual(len(rm.histogram), 9)
        self.assertEqual(rm.histogram[8], 1)

    def test_requires_adaptive_verification_and_non_null_conf_probs(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available on host")

        cfg = db2.config_from_env({"DSV41_DSPARK_BLOCK2": "1"})

        class _FakeSpec:
            num_speculative_steps = 5
            max_num_reqs = 4
            draft_logits = None
            sample_from_anchor = True
            num_query_per_req = 5
            draft_kv_cache_group_id = 0
            enable_adaptive_verification = False
            draft_token_confidence_probs = torch.empty((4, 5), dtype=torch.float32)

            def propose(
                self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, num_sampled, num_rejected, last_sampled,
                next_prefill_tokens, temperature, seeds, dp_sync=None, dummy_run=False,
                skip_attn_for_dummy_run=False, mm_inputs=None, is_profile=False,
            ):
                return torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.int64)

        spec = _FakeSpec()
        db2._wrap_speculator_propose_block2(spec, cfg, max_extra=4, base_cls=_FakeSpec)
        # Even with any_b2=True pending, enable_adaptive_verification=False must bypass Block-2
        # (never reading uninitialized draft_token_confidence_probs or invoking Triton).
        spec._dsv41_b2_pending = (True, [4])
        out = spec.propose(None, None, None, None, None, None, None, None, None, None, None)
        self.assertEqual(tuple(out.shape), (1, 9))
        self.assertEqual(out[0].tolist(), [11, 12, 13, 14, 15, 0, 0, 0, 0])
        self.assertFalse(db2._B2_DISARMED)


class StandingInvariantsTests(unittest.TestCase):
    def test_zero_em_dashes_in_all_owned_files(self) -> None:
        owned = [
            PATCH / "dense_gemv_kernel.cu",
            PATCH / "dense_gemv.py",
            PATCH / "dspark_fused_markov.cu",
            PATCH / "dspark_fast_draft.py",
            PATCH / "dspark_block2.py",
            PATCH / "dspark_adaptive.py",
            PATCH / "moe_prep_fused.py",
            PATCH / "mhc_det.cu",
            PATCH / "mhc_det.py",
            PATCH / "sam_draft_ext.py",
            Path(__file__).resolve(),
        ]
        for p in owned:
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(txt.count("\u2014"), 0, f"Em dash found in {p.name}")

    def test_stdlib_top_level_imports(self) -> None:
        for mod_name in ("dspark_fast_draft.py", "dspark_block2.py", "sam_draft_ext.py", "moe_prep_fused.py"):
            tree = ast.parse((PATCH / mod_name).read_text(encoding="utf-8"))
            mods = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    mods.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods.add(node.module.split(".")[0])
            self.assertFalse(mods & {"torch", "triton", "vllm", "numpy"}, f"{mod_name} imports {mods}")


def run_gpu_parity() -> int:
    """GPU kernel parity & compute-sanitizer harness (invoked by @gpu-profiler under flock)."""
    import ctypes
    import time
    import torch
    from mhc_det_rt import Module

    assert torch.cuda.is_available(), "CUDA required for --gpu-parity"
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(20261203)

    # 1. NVRTC compile + verify multi-CTA split-K dspark_markov_{part,reduce}_bf16
    print("[gpu-parity] 1/4 dspark_markov_{part,reduce}_bf16 (P=16 split-K)...")
    mod_m = Module((PATCH / "dspark_fused_markov.cu").read_text(), "dspark_fused_markov.cu")
    fn_part = mod_m.function("dspark_markov_part_bf16")
    fn_red = mod_m.function("dspark_markov_reduce_bf16")
    V, R, H, n_spec, m_cand, n_parts = 4096, 256, 5120, 5, 1024, 16
    w1 = torch.randn(V, R, generator=gen, device=dev).to(torch.bfloat16)
    w2 = torch.randn(V, R, generator=gen, device=dev).to(torch.bfloat16)
    conf_w = torch.randn(H + R, generator=gen, device=dev, dtype=torch.float32) * 0.02
    for B in (1, 4):
        cand_ids = torch.randint(0, V, (B, n_spec, m_cand), generator=gen, device=dev, dtype=torch.int32)
        cand_vals = torch.randn(B, n_spec, m_cand, generator=gen, device=dev, dtype=torch.float32)
        packed = torch.stack((cand_ids, cand_vals.view(torch.int32)), dim=-1).contiguous()
        input_ids = torch.randint(0, V, (B * n_spec,), generator=gen, device=dev, dtype=torch.int32)
        anchor_idx = torch.arange(B, device=dev, dtype=torch.int64) * n_spec
        head_hidden = torch.randn(B * n_spec, H, generator=gen, device=dev).to(torch.bfloat16)
        sample_indices = torch.arange(B * n_spec, device=dev, dtype=torch.int64)
        got_toks = torch.empty((B, n_spec), dtype=torch.int64, device=dev)
        got_conf = torch.empty((B, n_spec), dtype=torch.float32, device=dev)
        part_val = torch.empty((B, n_parts), dtype=torch.float32, device=dev)
        part_id = torch.empty((B, n_parts), dtype=torch.int32, device=dev)

        def _launch_all_steps():
            for s in range(n_spec):
                fn_part.launch(
                    (n_parts, B), (256,), 0,
                    [
                        (packed.data_ptr(), ctypes.c_void_p),
                        (w1.data_ptr(), ctypes.c_void_p),
                        (w2.data_ptr(), ctypes.c_void_p),
                        (input_ids.data_ptr(), ctypes.c_void_p),
                        (anchor_idx.data_ptr(), ctypes.c_void_p),
                        (got_toks.data_ptr(), ctypes.c_void_p),
                        (part_val.data_ptr(), ctypes.c_void_p),
                        (part_id.data_ptr(), ctypes.c_void_p),
                        (s, ctypes.c_int), (n_spec, ctypes.c_int), (m_cand, ctypes.c_int),
                        (n_parts, ctypes.c_int), (R, ctypes.c_int), (V, ctypes.c_int),
                        (1.0, ctypes.c_float), (int(got_toks.stride(0)), ctypes.c_int),
                    ],
                )
                fn_red.launch(
                    (B,), (256,), 0,
                    [
                        (part_val.data_ptr(), ctypes.c_void_p),
                        (part_id.data_ptr(), ctypes.c_void_p),
                        (w1.data_ptr(), ctypes.c_void_p),
                        (input_ids.data_ptr(), ctypes.c_void_p),
                        (anchor_idx.data_ptr(), ctypes.c_void_p),
                        (head_hidden.data_ptr(), ctypes.c_void_p),
                        (sample_indices.data_ptr(), ctypes.c_void_p),
                        (conf_w.data_ptr(), ctypes.c_void_p),
                        (0, ctypes.c_void_p),
                        (got_toks.data_ptr(), ctypes.c_void_p),
                        (got_conf.data_ptr(), ctypes.c_void_p),
                        (s, ctypes.c_int), (n_spec, ctypes.c_int), (n_parts, ctypes.c_int),
                        (R, ctypes.c_int), (H, ctypes.c_int), (V, ctypes.c_int),
                        (int(got_toks.stride(0)), ctypes.c_int), (int(got_conf.stride(0)), ctypes.c_int),
                        (1, ctypes.c_int),
                    ],
                )

        _launch_all_steps()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _launch_all_steps()
        torch.cuda.synchronize()
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        # Reference
        prev = input_ids[anchor_idx]
        ref_toks = torch.empty_like(got_toks)
        ref_conf = torch.empty_like(got_conf)
        for s in range(n_spec):
            me = w1[prev.long()].float()
            w2g = w2[cand_ids[:, s].long()].float()
            dots = torch.bmm(w2g, me.unsqueeze(-1)).squeeze(-1)
            scores = cand_vals[:, s] + dots
            best_p = scores.argmax(dim=-1)
            picked = cand_ids[:, s].gather(1, best_p.unsqueeze(-1)).squeeze(-1).to(torch.int64)
            ref_toks[:, s] = picked
            h_s = head_hidden[sample_indices.view(B, n_spec)[:, s]].float()
            logit = (torch.cat([h_s, me], dim=-1) * conf_w.unsqueeze(0)).sum(dim=-1)
            ref_conf[:, s] = torch.sigmoid(logit)
            prev = picked
        torch.cuda.synchronize()
        assert torch.equal(got_toks, ref_toks), f"Markov token mismatch B={B}"
        err = float((got_conf - ref_conf).abs().max().item())
        assert err <= 1e-4, f"Markov conf max_abs={err} B={B}"
        print(f"  B={B}: tokens EXACT, conf max_abs={err:.2e}, avg={avg_ms:.3f} ms/5-step")

    # 2. Verify dspark_block2 Triton bookend kernels (null-block-0 guard, mixed SAM k_req=0, conf gate/restore)
    print("[gpu-parity] 2/4 dspark_block2 Triton bookend kernels...")
    fn_tok, fn_slots, fn_commit = db2.get_block2_triton_kernels()
    B2, kb, kw, bs, max_len = 4, 5, 9, 16, 4096
    b1_d = torch.tensor(
        [
            [11, 12, 13, 14, 15],
            [21, 22, 23, 24, 25],
            [31, 32, 33, 34, 35],
            [41, 42, 43, 44, 45],
        ],
        dtype=torch.int64, device=dev,
    )
    b1_c = torch.tensor(
        [
            [0.95, 0.96, 0.97, 0.98, 0.99],
            [0.95, 0.40, 0.96, 0.97, 0.98],
            [0.95, 0.96, 0.97, 0.98, 0.99],
            [0.99, 0.99, 0.99, 0.99, 0.99],
        ],
        dtype=torch.float32, device=dev,
    )
    in_ids = torch.zeros(B2 * kb, dtype=torch.int32, device=dev)
    pos = torch.tensor([10, 11, 12, 13, 14] * B2, dtype=torch.int64, device=dev)
    seq_lens = torch.tensor([15] * B2, dtype=torch.int32, device=dev)
    spos = torch.zeros(B2 * kb, dtype=torch.int64, device=dev)
    # Row 3 is a mixed-batch SAM row (k_req == 0): must write PAD_SLOT_ID on all 5 slots.
    req_k = torch.tensor([4, 4, 4, 0], dtype=torch.int32, device=dev)
    s_d1 = torch.empty((B2, kb), dtype=torch.int64, device=dev)
    s_c1 = torch.empty((B2, kb), dtype=torch.float32, device=dev)
    s_ok = torch.empty((B2,), dtype=torch.int8, device=dev)
    fn_tok[(B2,)](
        b1_d, b1_d.stride(0), b1_c, b1_c.stride(0), in_ids, pos, seq_lens, spos,
        req_k, s_d1, s_c1, s_ok, 999, max_len, 0.80, k_base=kb, K_BLOCK=8,
    )
    bt = torch.tensor([[1, 2, 3], [1, 2, 3], [1, 0, 3], [1, 2, 3]], dtype=torch.int32, device=dev)
    smap = torch.full((B2 * kb,), -99, dtype=torch.int64, device=dev)
    fn_slots[(B2,)](pos, bt, bt.stride(0), smap, req_k, s_ok, 3, bs, max_len, PAD_SLOT_ID=-1, k_base=kb, K_BLOCK=8)
    b2_d = torch.tensor(
        [
            [110, 111, 112, 113, 114],
            [210, 211, 212, 213, 214],
            [310, 311, 312, 313, 314],
            [410, 411, 412, 413, 414],
        ],
        dtype=torch.int64, device=dev,
    )
    b2_c = torch.full((B2, kb), 0.92, dtype=torch.float32, device=dev)
    wide = torch.full((B2, kw), -7, dtype=torch.int64, device=dev)
    restored_c = torch.zeros_like(b1_c)
    fn_commit[(B2,)](
        s_d1, s_c1, b2_d, b2_d.stride(0), b2_c, b2_c.stride(0), req_k, s_ok,
        wide, wide.stride(0), restored_c, restored_c.stride(0), 0.0, k_base=kb, k_wide=kw, K_BLOCK=8,
    )
    torch.cuda.synchronize()
    assert s_ok.tolist() == [1, 0, 0, 0], f"unexpected gate_ok={s_ok.tolist()}"
    assert wide[0].tolist() == [11, 12, 13, 14, 15, 110, 111, 112, 113], f"row0={wide[0].tolist()}"
    assert wide[1].tolist() == [21, 22, 23, 24, 25, 0, 0, 0, 0], f"row1={wide[1].tolist()}"
    assert wide[2].tolist() == [31, 32, 33, 34, 35, 0, 0, 0, 0], f"row2={wide[2].tolist()}"
    assert wide[3].tolist() == [41, 42, 43, 44, 45, 0, 0, 0, 0], f"row3={wide[3].tolist()}"
    assert smap[0:5].tolist() == [31, 32, 33, 34, -1], f"row0 smap={smap[0:5].tolist()}"
    assert smap[10:15].tolist() == [31, -1, -1, -1, -1], f"null-block-0 smap={smap[10:15].tolist()}"
    assert smap[15:20].tolist() == [-1, -1, -1, -1, -1], f"sam-row smap={smap[15:20].tolist()}"
    assert torch.equal(restored_c, b1_c), "Block-1 conf restore mismatch"
    print("  dspark_block2 bookends: gate_ok + null-block-0 + sam-pad + zero-pad + conf-restore EXACT")

    # 3. NVRTC compile + verify mhc_det_post_norm_li bitwise vs (mhc_det_post -> mhc_det_norm_li)
    print("[gpu-parity] 3/4 mhc_det_post_norm_li...")
    dk = mhc_det.DetKernels()
    norm_w = torch.randn(5120, generator=gen, device=dev).to(torch.bfloat16)
    dummy_f = torch.zeros(16, 32, 24, device=dev, dtype=torch.float32)
    dummy_s = torch.zeros(16, 32, device=dev, dtype=torch.float32)
    dummy_hcs = torch.ones(3, device=dev, dtype=torch.float32)
    dummy_hcb = torch.zeros(24, device=dev, dtype=torch.float32)
    for t in (1, 4, 16, 24, 32):
        resid = (torch.randn(t, 4, 5120, generator=gen, device=dev) * 4).to(torch.bfloat16)
        xin = (torch.randn(t, 5120, generator=gen, device=dev) * 2).to(torch.bfloat16)
        pmix = (2 * torch.sigmoid(torch.randn(t, 4, 1, generator=gen, device=dev))).contiguous()
        cmix = torch.softmax(torch.randn(t, 4, 4, generator=gen, device=dev) * 3, -1).contiguous()
        pre_in = torch.softmax(torch.randn(t, 4, generator=gen, device=dev), -1).contiguous()
        ref_r = mhc_det.det_post(dk, xin, resid, pmix, cmix)
        ref_li = torch.empty((t, 5120), dtype=torch.bfloat16, device=dev)
        dk.norm(
            dummy_f[:, :t], dummy_s[:, :t], dummy_hcs, dummy_hcb, ref_r, pre_in, norm_w,
            torch.empty(t, 4, device=dev), torch.empty(t, 16, device=dev), ref_li,
            torch.empty(t, 4, device=dev), 20480.0, 1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6, part="li",
        )
        got_r = torch.empty_like(resid)
        got_li = torch.empty_like(ref_li)
        dk.post_norm_li(xin, resid, pmix, cmix, got_r, pre_in, norm_w, got_li, 1e-6)
        torch.cuda.synchronize()
        assert torch.equal(got_r.view(torch.int16), ref_r.view(torch.int16)), f"post_norm_li resid diff T={t}"
        assert torch.equal(got_li.view(torch.int16), ref_li.view(torch.int16)), f"post_norm_li li diff T={t}"
        print(f"  T={t:2d}: residual & layer_input BITWISE EXACT")

    # 4. Build + verify dense_gemv active fast buckets bitwise vs FlashInfer b12x
    print("[gpu-parity] 4/4 dense_gemv active fast buckets bitwise vs b12x...")
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
        swizzle_mxfp8_scale,
    )
    from vllm.utils import flashinfer as vllm_flashinfer

    ext = dg._ext()
    for (k, n), m_list in [
        ((5120, 1792), (1, 6, 16)),
        ((4096, 5120), (1, 6, 16, 20)),
        ((1280, 16384), (1, 6, 16, 20)),
        ((1152, 5120), (1, 6, 16, 24)),
        ((5120, 64640), (1, 6, 8)),
    ]:
        name, kc, smode, buckets = dg.CONFIGS[(k, n)]
        w_bf16 = torch.randn(n, k, generator=gen, device=dev).to(torch.bfloat16)
        wq, ws_2d = mxfp8_e4m3_quantize(w_bf16, is_sf_swizzled_layout=False)
        if smode == 0:
            ws_2d = ws_2d.view(n // 32, 32, k // 32)[:, :1, :].expand(n // 32, 32, k // 32).reshape(n, k // 32).contiguous()
        ws_swz = swizzle_mxfp8_scale(ws_2d, n, k)
        kscales = dg.build_scales(ws_2d, n, k, kc, smode)
        for m in m_list:
            w_cfg, s_cfg, mr_cfg = dg.pick(buckets, m)
            grid = int(ext.plan_grid(w_cfg, s_cfg, kc, mr_cfg, smode, 0, n, k))
            assert grid >= 1, f"{name} M={m} grid=0"
            x = torch.randn(m, k, generator=gen, device=dev).to(torch.bfloat16)
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            ref = vllm_flashinfer.mm_mxfp8(xq, wq.t(), xs, ws_swz, out_dtype=torch.bfloat16, backend="auto")
            got = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            ext.gemv(x, None, None, wq.view(torch.uint8), kscales, smode, got, w_cfg, s_cfg, kc, mr_cfg, grid, False)
            torch.cuda.synchronize()
            assert torch.equal(got.view(torch.int16), ref.view(torch.int16)), f"{name} M={m} BF16 diff"
        print(f"  {name:16s} ({k}x{n}): M={list(m_list)} BITWISE EXACT vs b12x")

    print("ALL GPU PARITY CHECKS PASS")
    return 0


if __name__ == "__main__":
    if "--gpu-parity" in sys.argv:
        raise SystemExit(run_gpu_parity())
    unittest.main()
