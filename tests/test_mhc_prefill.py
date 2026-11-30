#!/usr/bin/env python3
"""CPU-only unit tests for docker/patch/mhc_prefill.py and mhc_prefill.cu."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docker/patch"))

import mhc_prefill as mp  # noqa: E402


class MhcPrefillTests(unittest.TestCase):
    def test_enabled(self):
        self.assertFalse(mp.enabled({}))
        self.assertFalse(mp.enabled({"DSV41_MHC_PREFILL_FUSED": "0"}))
        self.assertTrue(mp.enabled({"DSV41_MHC_PREFILL_FUSED": "1"}))

    def test_source_tag_and_cubin_candidates(self):
        tag = mp.source_tag()
        self.assertEqual(len(tag), 12)
        c0 = mp.cubin_candidates(tag, "sm_121a", {})
        self.assertEqual(len(c0), 1)
        self.assertEqual(c0[0], Path(f"/opt/dsv41-mhc-prefill/mhc_prefill-{tag}-sm_121a.cubin"))
        c1 = mp.cubin_candidates(tag, "sm_121a", {"DSV41_JIT_CACHE_DIR": "/cache/jit/dsv41"})
        self.assertEqual(len(c1), 2)
        self.assertEqual(c1[1], Path(f"/cache/jit/dsv41/mhc_prefill-{tag}-sm_121a.cubin"))

    def test_cu_has_expected_entries_and_no_em_dash(self):
        cu = (ROOT / "docker/patch/mhc_prefill.cu").read_text()
        py = (ROOT / "docker/patch/mhc_prefill.py").read_text()
        self.assertIn("mhc_prefill_post_li(", cu)
        self.assertIn("mhc_prefill_coef(", cu)
        self.assertNotIn("\u2014", cu)
        self.assertNotIn("\u2014", py)

    def test_wired_in_decode_levers_and_run_sh(self):
        dl = (ROOT / "docker/patch/decode_levers.py").read_text()
        rsh = (ROOT / "run.sh").read_text()
        self.assertIn("DSV41_MHC_PREFILL_FUSED", dl)
        self.assertIn("_install_mhc_prefill", dl)
        self.assertIn("DSV41_MHC_PREFILL_FUSED=", rsh)


if __name__ == "__main__":
    unittest.main()
