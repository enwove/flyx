# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""tools/compare_bits.py on files the test writes: equal, different, missing, new, run-to-run and skipped tests."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[2] / "tools/compare_bits.py"


def write(folder: Path, name: str, lines: list[str]) -> str:
    path = folder / name
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return str(path)


def compare(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], text=True, capture_output=True)


A = "test_gdn_recur 1 2 #0 00000000000000aa"
B = "test_gdn_recur 1 2 #1 00000000000000bb"
C = "test_qsa_select #0 00000000000000cc"


class CompareBitsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_equal_with_new_tests(self):
        base = write(self.dir, "base", [A, B])
        new = write(self.dir, "new", [A, B, "test_dsa_select 3 #0 0123456789abcdef"])
        result = compare(base, new)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("2 of 2 copies equal", result.stdout)
        self.assertIn("1 new", result.stdout)

    def test_different_and_missing(self):
        base = write(self.dir, "base", [A, B, C])
        new = write(self.dir, "new", [A, "test_gdn_recur 1 2 #1 00000000000000bd"])
        result = compare(base, new)
        self.assertEqual(result.returncode, 1)
        self.assertIn("DIFFERENT: test_gdn_recur 1 2 #1", result.stdout)
        self.assertIn("MISSING", result.stdout)

    def test_repeated_keys_are_apart(self):
        # the same test run twice: its second run's copies are lines of their own
        base = write(self.dir, "base", [A, A.replace("aa", "a1")])
        new = write(self.dir, "new", [A, A.replace("aa", "a2")])
        result = compare(base, new)
        self.assertEqual(result.returncode, 1)
        self.assertIn("(run 2)", result.stdout)

    def test_run_to_run_copies_are_not_compared(self):
        base = write(self.dir, "base", [A, B])
        again = write(self.dir, "again", [A, B.replace("bb", "b1")])
        new = write(self.dir, "new", [A, B.replace("bb", "b2")])
        result = compare(base, new, "--again", again)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("varies run to run", result.stdout)

    def test_a_varying_copy_leaves_its_whole_test_out(self):
        # the base runs disagree on one copy of test_gdn_recur and on how many copies it made: none of its copies
        # is compared, the other tests' are
        base = write(self.dir, "base", [A, B, C])
        again = write(self.dir, "again", [A.replace("aa", "a1"), C])
        new = write(self.dir, "new", [A.replace("aa", "a2"), C])
        result = compare(base, new, "--again", again)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("varies run to run (not compared): test_gdn_recur 1 2", result.stdout)
        self.assertIn("1 of 1 copies equal", result.stdout)

    def test_skip_test(self):
        base = write(self.dir, "base", [A, B, C])
        new = write(self.dir, "new", [A, B, C.replace("cc", "cd")])
        self.assertEqual(compare(base, new).returncode, 1)
        result = compare(base, new, "--skip-test", "^test_qsa_")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("1 skipped", result.stdout)

    def test_partial_run(self):
        base = write(self.dir, "base", [A, B, C])
        new = write(self.dir, "new", [C])
        self.assertEqual(compare(base, new).returncode, 1)
        self.assertEqual(compare(base, new, "--partial").returncode, 0)
        # a test the partial run did run must still have every copy
        new = write(self.dir, "new2", [A, C])
        self.assertEqual(compare(base, new, "--partial").returncode, 1)

    def test_not_a_bits_file(self):
        base = write(self.dir, "base", ["PASSED (0 failures)"])
        self.assertEqual(compare(base, base).returncode, 2)


if __name__ == "__main__":
    unittest.main()
