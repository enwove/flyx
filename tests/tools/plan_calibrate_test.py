# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Replay a matched prompt with a QSA estimate above the measured prefill time."""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


TOOL = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/plan_calibrate.py"))


class PlanCalibrateTest(unittest.TestCase):
    def test_staged_qsa_prices_each_pass_start(self):
        inputs = {
            "loaded": {"path": 1, "rounds": 0, "gpu_order": False, "pass_rows": 2048, "drafter": False},
            "rates": {"link": 1e6, "mapped": 0.0},
            "shape": {"states": 0, "kv_bytes": 0, "copy_bytes": 0, "expert_bytes": 0},
        }
        layout = {
            "fits": True, "device_positions": 65536, "strata_from": 65536, "hosted": 0,
            "qsa_sink": 2052, "qsa_fetch_from": 4101, "qsa_prompt_bytes": 1024, "qsa_stage_row_bytes": 576,
        }
        request = {"prompt_start": 32768, "prompt_rows": 2048, "outputs": 2, "rows": 1, "tokens_per_round": 1}
        observed = {
            "path": 1, "rows": 1, "length": 34817, "round_ms": 10, "cold_pairs": 0,
            "prompt_start": 32768, "prompt_rows": 2048, "passes": 1, "prompt_ms": 100,
        }
        candidate = dict(TOOL["loaded_candidate"](inputs), pass_rows=1024)
        replay = TOOL["forecast_one"](inputs, TOOL["new_calibration"](), observed, request,
                                      candidate, layout, layout)
        self.assertAlmostEqual(replay["prefill_ms"], 100 + 31740 * 576 / 1000)

    def test_calibration_can_fit_overhead_past_initial_search_range(self):
        fit = TOOL["fit"]
        with patch.dict(fit.__globals__, {"loss": lambda _, c: (c["cpu_round_ms"] - 50) ** 2}):
            c, _ = fit([])
        self.assertAlmostEqual(c["cpu_round_ms"], 50, delta=0.2)

    def test_calibration_reports_a_parameter_on_its_bound(self):
        fit = TOOL["fit"]
        bounds = []
        with patch.dict(fit.__globals__, {"loss": lambda _, c: (c["dedup"] - 2) ** 2}):
            fit([], on_bound=lambda *hit: bounds.append(hit))
        self.assertIn(("dedup", 1, "upper"), bounds)

    def test_switch_requires_three_times_its_cost_in_savings(self):
        incumbent = dict(prefill_ms=50, round_ms=10, whole_ms=100, switch_ms=0)
        candidate = dict(prefill_ms=45, round_ms=9, whole_ms=88.1, switch_ms=4)
        self.assertEqual(TOOL["choose"]([incumbent, candidate], 0), 0)
        candidate["whole_ms"] = 88
        self.assertEqual(TOOL["choose"]([incumbent, candidate], 0), 1)
        candidate["hypothetical"] = True
        self.assertEqual(TOOL["choose"]([incumbent, candidate], 0), 0)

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
