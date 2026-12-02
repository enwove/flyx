# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Calibration text validation parity between tools/plan_calibrate.py and core/plan/chooser.cpp."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import plan_calibrate as pc


class PlanCalibrateDecodeTest(unittest.TestCase):
    def test_round_trip(self):
        c = pc.new_calibration()
        c["machine"] = 0x0123456789ABCDEF
        c["mapped_eff"] = 0.745
        c["cpu_miss"] = 0.8
        c["pass_ms"][pc.CPU] = 228.0
        c["pass_row_extra_ms"][pc.CPU] = -0.05
        c["switch_ms"][pc.MAPPED][pc.CPU] = 310.0
        c["measured_rounds"][pc.CPU] = 7
        d = pc.decode_calibration(pc.encode_calibration(c))
        self.assertEqual(d["machine"], c["machine"])
        self.assertAlmostEqual(d["mapped_eff"], 0.745)
        self.assertAlmostEqual(d["cpu_miss"], 0.8)
        self.assertAlmostEqual(d["pass_ms"][pc.CPU], 228.0)
        self.assertAlmostEqual(d["pass_row_extra_ms"][pc.CPU], -0.05)
        self.assertAlmostEqual(d["switch_ms"][pc.MAPPED][pc.CPU], 310.0)
        self.assertEqual(d["measured_rounds"][pc.CPU], 7)

    def test_machine_hex_prefix_accepted(self):
        for token, want in [("1f", 0x1F), ("0x1f", 0x1F), ("0X1F", 0x1F), ("0xffffffffffffffff", (1 << 64) - 1)]:
            with self.subTest(token=token):
                d = pc.decode_calibration(f"flyx plan calibration 1\nmachine {token}\n")
                self.assertEqual(d["machine"], want)

    def test_signed_finite_fields_accepted(self):
        text = (
            "flyx plan calibration 1\n"
            "hybrid_rows -0.2\n"
            "gpu_rows_mpos -0.1\n"
            "pass_ms 0 0 0 -40\n"
            "pass_row_extra_ms 0 0 0 -0.05\n"
            "mapped_eff +1.5e-1\n"
            "dedup .25\n"
        )
        d = pc.decode_calibration(text)
        self.assertAlmostEqual(d["hybrid_rows"], -0.2)
        self.assertAlmostEqual(d["gpu_rows_mpos"], -0.1)
        self.assertAlmostEqual(d["pass_ms"][3], -40.0)
        self.assertAlmostEqual(d["pass_row_extra_ms"][3], -0.05)
        self.assertAlmostEqual(d["mapped_eff"], 0.15)
        self.assertAlmostEqual(d["dedup"], 0.25)

    def test_rejects_underscore_digits_and_malformed_inputs(self):
        bad_cases = [
            "not a calibration\n",
            "flyx plan calibration 1\nunknown_key 3\n",
            "flyx plan calibration 1\nmapped_eff nan\n",
            "flyx plan calibration 1\nmapped_eff inf\n",
            "flyx plan calibration 1\nmapped_eff 1e500\n",
            "flyx plan calibration 1\nmapped_eff -0.5\n",
            "flyx plan calibration 1\nmapped_eff 1_0\n",
            "flyx plan calibration 1\nmapped_eff 1.5_0\n",
            "flyx plan calibration 1\nmapped_eff 1e1_0\n",
            "flyx plan calibration 1\ncpu_miss 0\n",
            "flyx plan calibration 1\npass_fixed_ms -2\n",
            "flyx plan calibration 1\npass_ms 0 nan 0 0\n",
            "flyx plan calibration 1\npass_ms 0 1_0 0 0\n",
            "flyx plan calibration 1\npass_row_extra_ms 0 0 0 0.1_0\n",
            "flyx plan calibration 1\nswitch_ms 1 3 -1\n",
            "flyx plan calibration 1\nswitch_ms 1 3 nan\n",
            "flyx plan calibration 1\nswitch_ms 0_1 3 1.0\n",
            "flyx plan calibration 1\nswitch_ms 1 3 1_0.5\n",
            "flyx plan calibration 1\nmeasured_rounds 1 1_0\n",
            "flyx plan calibration 1\nmeasured_rounds 0_1 1\n",
            "flyx plan calibration 1\nmeasured_rounds 1 -1\n",
            "flyx plan calibration 1\nmeasured_rounds 1 2147483648\n",
            "flyx plan calibration 1\nmachine\n",
            "flyx plan calibration 1\nmachine xyz\n",
            "flyx plan calibration 1\nmachine 0\n",
            "flyx plan calibration 1\nmachine 0x0\n",
            "flyx plan calibration 1\nmachine 0x\n",
            "flyx plan calibration 1\nmachine -1\n",
            "flyx plan calibration 1\nmachine -0x1f\n",
            "flyx plan calibration 1\nmachine +0x1f\n",
            "flyx plan calibration 1\nmachine 1_f\n",
            "flyx plan calibration 1\nmachine 0x1_f\n",
            "flyx plan calibration 1\nmachine 10000000000000000\n",
            "flyx plan calibration 1\nmachine 1234 extra\n",
            "flyx plan calibration 1\nmapped_eff 0.8 trailing\n",
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pc.decode_calibration(bad)


if __name__ == "__main__":
    unittest.main()
