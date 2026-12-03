# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Replay a matched prompt with a QSA estimate above the measured prefill time."""

from pathlib import Path
import runpy
import unittest


TOOL = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/plan_calibrate.py"))


class PlanCalibrateTest(unittest.TestCase):
    def test_matched_prefill_keeps_observation(self):
        inputs = {
            "loaded": {"path": 1, "rounds": 0, "gpu_order": False, "pass_rows": 1024, "drafter": False},
            "rates": {"link": 1e6, "mapped": 0.0},
            "shape": {"states": 0, "kv_bytes": 0, "copy_bytes": 0, "expert_bytes": 0},
        }
        layout = {
            "fits": True, "device_positions": 8192, "strata_from": 8192, "hosted": 0,
            "qsa_sink": 576, "qsa_fetch_from": 1089, "qsa_prompt_bytes": 20000,
        }
        request = {"prompt_start": 8191, "prompt_rows": 1, "outputs": 0, "rows": 1, "tokens_per_round": 1}
        observed = {
            "path": 1, "rows": 1, "length": 8192, "round_ms": 10, "cold_pairs": 0,
            "prompt_start": 8191, "prompt_rows": 1, "passes": 1, "prompt_ms": 10,
        }
        candidate = TOOL["loaded_candidate"](inputs)
        forecast = TOOL["forecast_one"](inputs, TOOL["new_calibration"](), observed, request,
                                        candidate, layout, layout)
        self.assertEqual(forecast["prefill_ms"], 10)


if __name__ == "__main__":
    unittest.main()
