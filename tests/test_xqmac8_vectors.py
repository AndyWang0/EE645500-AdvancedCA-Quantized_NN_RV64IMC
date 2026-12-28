"""Golden-model tests independent of HDL simulator availability."""

import importlib.util
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gen_xqmac8_vectors", ROOT / "scripts/gen_xqmac8_vectors.py")
vectors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vectors)


class Xqmac8VectorsTests(unittest.TestCase):
    def test_vcs_default_timescale_matches_testbench(self):
        source = ast.parse((ROOT / "scripts/run_xqmac8_rtl_tests.py").read_text())
        constants = {node.value for node in ast.walk(source)
                     if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        self.assertIn("-timescale=1ns/1ps", constants)
        self.assertTrue((ROOT / "tests/rtl/tb_xqmac8.sv").read_text().startswith("`timescale 1ns/1ps"))

    def test_count_and_determinism(self):
        self.assertEqual(vectors.build_vectors(), vectors.build_vectors())
        self.assertEqual(len(vectors.build_vectors()), 1027)

    def test_extrema_and_wraparound(self):
        rows = vectors.build_vectors(0)
        self.assertEqual(rows[5][3], 18)
        self.assertEqual(rows[6][3], 131072)
        self.assertEqual(rows[7][3], (-130048) & vectors.MASK)
        self.assertEqual(rows[8][3], 0x8000000000000007)
        self.assertEqual(rows[9][3], 0x7ffffffffffffff8)
        self.assertEqual(rows[10][3], 7)

    def test_all_reference_results_via_signed_bytes(self):
        for acc, a, w, expected in vectors.build_vectors():
            a_bytes, w_bytes = a.to_bytes(8, "little"), w.to_bytes(8, "little")
            dot = sum(int.from_bytes(a_bytes[i:i+1], "little", signed=True) *
                      int.from_bytes(w_bytes[i:i+1], "little", signed=True) for i in range(8))
            self.assertEqual(expected, (acc + dot) & vectors.MASK)


if __name__ == "__main__":
    unittest.main()
