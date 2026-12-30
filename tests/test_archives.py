"""Exercise the published, offline data without importing Torch or RDKit."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import pandas as pd

from unified.design import ROOT
from unified.reconcile import compare_cpu
from unified.replay import PUBLISHED, unpack, verify


class Archives(unittest.TestCase):
    def test_unified(self):
        verify(PUBLISHED, None, PUBLISHED / "predictions.zip")

    def test_cpu_tables(self):
        published = pd.read_csv(ROOT / "results/solubility_comparison.csv")
        pd.testing.assert_frame_equal(compare_cpu(), published, rtol=0, atol=1e-9)

    def test_weights(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "solubility_cpu/check_weights.py")],
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"),
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(result.stdout.count("n=50 "), 8)

    def test_reject_unexpected_members(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "invalid.zip"
            with ZipFile(file, "w") as z:
                z.writestr("../outside.txt", "unexpected")
            with self.assertRaisesRegex(ValueError, "108 pairs"):
                unpack(file, Path(d) / "extracted")
            self.assertFalse((Path(d) / "outside.txt").exists())
