# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Calibration text validation parity and QSA matched-prefill replay tests for tools/plan_calibrate.py."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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

    def test_header_crlf_comments_and_long_zero_padded_numbers_accepted(self):
        d = pc.decode_calibration("flyx plan calibration 1 \t\r\n# comment\r\n  \t \r\nmachine 0x1f\r\n")
        self.assertEqual(d["machine"], 0x1F)
        zeros = "0" * 5000
        d = pc.decode_calibration(f"flyx plan calibration 1\nmachine 0x{zeros}1f\nmeasured_rounds 1 {zeros}7\n")
        self.assertEqual(d["machine"], 0x1F)
        self.assertEqual(d["measured_rounds"][1], 7)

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
            "",
            "not a calibration\n",
            "flyx plan calibration 10\n",
            "flyx plan calibration 1garbage\n",
            "flyx plan calibration 1 extra\n",
            "flyx plan calibration 1\v\n",
            "flyx plan calibration 1\n # indented comment\n",
            "flyx plan calibration 1\nmapped_eff 0.5\vmapped_eff 0.6\n",
            "flyx plan calibration 1\nmapped_eff 0.5\fmapped_eff 0.6\n",
            "flyx plan calibration 1\nmapped_eff\u00a00.5\n",
            "flyx plan calibration 1\nmapped_eff 0.5\u0085mapped_eff 0.6\n",
            "flyx plan calibration 1\nmapped_eff 0.5\u2028mapped_eff 0.6\n",
            "flyx plan calibration 1\nmapped_eff 0.5\u2029mapped_eff 0.6\n",
            "flyx plan calibration 1\nmapped_eff 0x1p0\n",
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
            "flyx plan calibration 1\nswitch_ms 1+2 3.0\n",
            "flyx plan calibration 1\nmeasured_rounds 1 1_0\n",
            "flyx plan calibration 1\nmeasured_rounds 0_1 1\n",
            "flyx plan calibration 1\nmeasured_rounds 1 -1\n",
            "flyx plan calibration 1\nmeasured_rounds 1 2147483648\n",
            "flyx plan calibration 1\nmeasured_rounds 1+2\n",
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


def _decode_corpus_payload(raw):
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        if raw[i] != "\\" or i + 1 >= n:
            out.append(ord(raw[i]))
            i += 1
            continue
        esc = raw[i + 1]
        i += 2
        if esc == "n":
            out.append(0x0A)
        elif esc == "r":
            out.append(0x0D)
        elif esc == "t":
            out.append(0x09)
        elif esc == "v":
            out.append(0x0B)
        elif esc == "f":
            out.append(0x0C)
        elif esc == "\\":
            out.append(0x5C)
        elif esc == "x":
            out.append(int(raw[i:i + 2], 16))
            i += 2
        elif esc == "R":
            m = re.match(r"([0-9]+):(.)", raw[i:])
            if not m or i + m.end() >= n or raw[i + m.end()] != ";":
                raise AssertionError(f"bad \\R escape at {raw[i:]!r}")
            out.extend(bytes([ord(m.group(2))]) * int(m.group(1)))
            i += m.end() + 1
        else:
            raise AssertionError(f"unknown escape \\{esc}")
    return bytes(out)


class PlanCalibrateSharedCorpusTest(unittest.TestCase):
    def test_shared_file_corpus(self):
        corpus_path = Path(__file__).resolve().parents[1] / "core" / "plan" / "calibration_corpus.txt"
        cases = []
        with open(corpus_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                kind, name, payload = line.split(" ", 2)
                self.assertIn(kind, ("ok", "bad"))
                cases.append((kind == "ok", name, _decode_corpus_payload(payload)))
        self.assertTrue(cases)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "case.calib"
            for expect_ok, name, raw in cases:
                p.write_bytes(raw)
                with self.subTest(case=name):
                    if expect_ok:
                        d = pc.read_calibration_file(p)
                        if name == "valid_basic":
                            self.assertEqual(d["machine"], 0x1F)
                            self.assertAlmostEqual(d["dedup"], 0.5)
                        elif name == "valid_signed_exp":
                            self.assertAlmostEqual(d["hybrid_rows"], -0.2)
                            self.assertAlmostEqual(d["mapped_eff"], 0.15)
                            self.assertAlmostEqual(d["dedup"], 0.25)
                        elif name == "valid_underflow":
                            self.assertEqual(d["dedup"], 0.0)
                    else:
                        with self.assertRaises(ValueError):
                            pc.read_calibration_file(p)
            # Confirm cmd_validate rejects bare CR and oversized files through the public CLI handler.
            for bad_name in ("bare_cr", "over_max_size"):
                raw = next(b for ok, n, b in cases if n == bad_name)
                p.write_bytes(raw)
                args = argparse.Namespace(records=[], calibration=str(p), holdout=False)
                with self.subTest(cli_rejects=bad_name):
                    with self.assertRaises(ValueError):
                        pc.cmd_validate(args)


class PlanCalibrateTest(unittest.TestCase):
    def test_matched_prefill_keeps_observation(self):
        inputs = {
            "loaded": {"path": 1, "rounds": 0, "gpu_order": False, "pass_rows": 1024, "drafter": False},
            "rates": {"link": 1e6, "mapped": 0.0},
            "shape": {"states": 0, "kv_bytes": 0, "copy_bytes": 0, "expert_bytes": 0},
        }
        layout = {
            "fits": True, "device_positions": 1024, "strata_from": 1024, "hosted": 0,
            "qsa_sink": 576, "qsa_prompt_bytes": 20000,
        }
        request = {"prompt_start": 1023, "prompt_rows": 1, "outputs": 0, "rows": 1, "tokens_per_round": 1}
        observed = {
            "path": 1, "rows": 1, "length": 1024, "round_ms": 10, "cold_pairs": 0,
            "prompt_start": 1023, "prompt_rows": 1, "passes": 1, "prompt_ms": 10,
        }
        candidate = pc.loaded_candidate(inputs)
        forecast = pc.forecast_one(inputs, pc.new_calibration(), observed, request,
                                   candidate, layout, layout)
        self.assertEqual(forecast["prefill_ms"], 10)

    def test_pre_rename_lent_scratch_record_parses_cleanly(self):
        # Blocking 7: tools/plan_calibrate.py must parse valid pre-rename records
        # carrying "lent_scratch" without raising KeyError.
        cand = {
            "prefill": 1, "decode": 1, "rounds": 0, "gpu_order": False,
            "pass_rows": 1024, "drafter": False, "drafter_freed": False,
            "lent_scratch": False,
        }
        cand_lent = dict(cand, lent_scratch=True, pass_rows=2048)
        self.assertNotIn("L", pc.cname(cand))
        self.assertIn("L", pc.cname(cand_lent))

        record = {
            "model": "tiny",
            "ctx": 2048,
            "prompts": [{
                "plan": {
                    "inputs": {
                        "machine": 0x1234,
                        "loaded": {
                            "path": 1, "rounds": 0, "gpu_order": False,
                            "pass_rows": 1024, "drafter": False,
                        },
                        "rates": {"link": 1e6, "mapped": 0.0, "ddr": []},
                        "shape": {
                            "states": 0, "kv_bytes": 0, "copy_bytes": 0,
                            "expert_bytes": 0, "moe_visits": 0, "topk": 0, "cold_set_bytes": 0,
                        },
                        "calibration": pc.encode_calibration(pc.new_calibration()),
                    },
                    "measured": {
                        "rows": 1, "length": 1024, "round_ms": 10.0,
                        "tokens_per_round": 1.0, "cold_pairs": 0,
                        "cpu_ms": 0.0, "prompt_rows": 1024, "passes": 1,
                        "prompt_start": 0, "prefill_ms": 10.0, "outputs": 1,
                    },
                    "matched": [{
                        "plan": "mapped-1024",
                        "candidate": cand,
                        "feasible": True,
                        "layout": {
                            "fits": True, "capacity": 2048, "device_positions": 2048,
                            "strata_from": 2048, "hosted_copies": 0, "copies": 0,
                            "room_delta": 0, "qsa_round_bytes": 0, "qsa_prompt_bytes": 0,
                            "qsa_sink": 0,
                        },
                        "round_ms": 10.0,
                        "ms_per_token": 10.0,
                        "prefill_ms": 10.0,
                        "switch_ms": 0.0,
                        "decode_ms": 10.0,
                        "whole_ms": 20.0,
                    }, {
                        "plan": "mapped-2048L",
                        "candidate": cand_lent,
                        "feasible": True,
                        "hypothetical": True,
                        "layout": {
                            "fits": True, "capacity": 2048, "device_positions": 2048,
                            "strata_from": 2048, "hosted_copies": 0, "copies": 0,
                            "room_delta": 0, "qsa_round_bytes": 0, "qsa_prompt_bytes": 0,
                            "qsa_sink": 0,
                        },
                        "round_ms": 10.0,
                        "ms_per_token": 10.0,
                        "prefill_ms": 10.0,
                        "switch_ms": 0.0,
                        "decode_ms": 10.0,
                        "whole_ms": 20.0,
                    }],
                },
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec_path = Path(tmp) / "pre_rename_record.json"
            rec_path.write_text(json.dumps(record), encoding="utf-8")
            tool_path = Path(__file__).resolve().parents[2] / "tools" / "plan_calibrate.py"
            proc = subprocess.run(
                [sys.executable, str(tool_path), "check", str(rec_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
