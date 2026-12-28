"""Portable simulator-result protocol: reject crashes and false positives."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_xqmac8_rtl_tests import validate_result

PASS = "PASS xqmac8 vectors=1027\n"
FAIL = "FAIL xqmac8 mismatch case=0 expected=002f actual=002e\nFatal: mismatch\n"


class Xqmac8ResultTests(unittest.TestCase):
    def test_positive_result(self):
        validate_result(0, PASS, 1027)

    def test_vcs_zero_exit_and_icarus_nonzero_fatal(self):
        for code in (0, 1, 255):
            validate_result(code, FAIL, 1027, "mismatch case=0")

    def test_exit_status_alone_never_proves_negative(self):
        for code in (0, 1, 255):
            with self.assertRaises(RuntimeError):
                validate_result(code, "Fatal: license or simulator error\n", 1027, "mismatch case=0")

    def test_wrong_failure_reason_is_rejected(self):
        with self.assertRaises(RuntimeError):
            validate_result(0, FAIL, 1027, "count expected=1027 actual=0")

    def test_failure_is_not_positive_even_with_zero_exit(self):
        with self.assertRaises(RuntimeError):
            validate_result(0, FAIL, 1027)

    def test_contradictory_or_duplicate_markers(self):
        for output in (PASS + FAIL, PASS + PASS, FAIL + FAIL):
            for expected in (None, "mismatch case=0"):
                with self.assertRaises(RuntimeError):
                    validate_result(0, output, 1027, expected)

    def test_signal_crash_is_rejected_even_after_marker(self):
        with self.assertRaises(RuntimeError):
            validate_result(-11, FAIL, 1027, "mismatch case=0")

    def test_fatal_or_bad_count_after_positive_marker(self):
        for output in (PASS + "Fatal: internal failure\n", "PASS xqmac8 vectors=1026\n"):
            with self.assertRaises(RuntimeError):
                validate_result(0, output, 1027)

    def test_positive_nonzero_exit_is_rejected(self):
        with self.assertRaises(RuntimeError):
            validate_result(1, PASS, 1027)


if __name__ == "__main__":
    unittest.main()
