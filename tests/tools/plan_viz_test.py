# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/plan_viz.py (zero-GPU, pure Python stdlib)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "plan_viz.py"

spec = importlib.util.spec_from_file_location("plan_viz", TOOL_PATH)
assert spec and spec.loader
plan_viz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan_viz)


def sample_trace(*, with_prefill: bool = True, model_name: str = "Synthetic-MoE-16L.gguf") -> dict:
    trace = {
        "schema_version": 1,
        "model": {
            "name": model_name,
            "arch": "synthetic_moe",
            "file_bytes": 16 * 1024**3,
            "trained_ctx": 131072,
            "has_model_tree": True,
            "drafters": [{"name": "mtp", "widths": [1, 3, 7]}],
            "ple_table_bytes": 2 * 1024**3,
        },
        "workload": {
            "kv_pos": 32768,
            "prefill_rows": 16384 if with_prefill else 0,
            "decode_tokens": 256,
            "max_ctx": 49408,
            "kv_fp8": True,
            "expert_group": 1,
            "single_copy": False,
        },
        "hardware": {
            "vram_bytes": 12 * 1024**3,
            "pinned_bytes": 4 * 1024**3,
            "ram_bytes": 24 * 1024**3,
            "pcie_h2d_gbps": 50.0,
            "pcie_d2h_gbps": 46.0,
            "stage_bw_gbps": 28.0,
            "decode_copy_gbps": 50.0,
            "ddr_cap_gbps": 92.0,
            "disk_bw_gbps": 6.5,
            "hbm_bw_gbps": 800.0,
            "compute_tflops": 160.0,
        },
        "summary": {
            "total_weight_bytes": 14 * 1024**3,
            "session_state_bytes": 512 * 1024**2,
            "max_step_workspace_bytes": 1024**3,
            "bytes_by_kind": {
                "expert_group": 11 * 1024**3,
                "dense_weights": 2 * 1024**3,
                "embed_weights": 512 * 1024**2,
                "head_weights": 512 * 1024**2,
                "kv_exact": 512 * 1024**2,
                "fixed_weights": 2 * 1024**3,
            },
        },
        "model_tree": {
            "id": 0,
            "name": "root",
            "kind": "model",
            "physical_layer": -1,
            "dims": {"hidden": 2048},
            "total_weight_bytes": 14 * 1024**3,
            "total_state_bytes": 512 * 1024**2,
            "max_workspace_bytes": 1024**3,
            "children": [
                {
                    "id": 1,
                    "name": "embed",
                    "kind": "embed",
                    "physical_layer": -1,
                    "total_weight_bytes": 512 * 1024**2,
                    "total_state_bytes": 0,
                    "max_workspace_bytes": 0,
                    "inputs": [{"name": "token_ids", "shape": "[8192]", "dtype": "int32", "valid_bytes": 32768, "capacity_bytes": 32768, "scope": "pass", "persistent": False}],
                    "outputs": [{"name": "hidden", "port_type": "hidden_vector", "shape": "[8192, 2048]", "dtype": "fp32", "valid_bytes": 67108864, "capacity_bytes": 67108864, "scope": "pass", "persistent": False}],
                    "weights": [{"name": "tok_embd", "kind": "embed_weights", "dtype": "bf16", "bytes": 512 * 1024**2}],
                },
                {
                    "id": 2,
                    "name": "trunk",
                    "kind": "sequence",
                    "physical_layer": -1,
                    "total_weight_bytes": 13 * 1024**3,
                    "total_state_bytes": 512 * 1024**2,
                    "max_workspace_bytes": 1024**3,
                    "children": [
                        {
                            "id": 3,
                            "name": "L0",
                            "kind": "layer",
                            "physical_layer": 0,
                            "dims": {"hidden": 2048, "n_experts": 64, "top_k": 8},
                            "total_weight_bytes": 400 * 1024**2,
                            "total_state_bytes": 32 * 1024**2,
                            "max_workspace_bytes": 1024**3,
                            "inputs": [{"name": "hidden_in", "port_type": "activation", "shape": "[8192, 2048]", "dtype": "fp32", "valid_bytes": 67108864, "capacity_bytes": 67108864, "scope": "pass", "persistent": False}],
                            "outputs": [{"name": "hidden_out", "port_type": "activation", "shape": "[8192, 2048]", "dtype": "fp32", "valid_bytes": 67108864, "capacity_bytes": 67108864, "scope": "pass", "persistent": False}],
                            "states": [{"name": "kv_exact", "port_type": "kv_cache", "shape": "[49408, 2x2x256]", "dtype": "fp8_e4m3", "valid_bytes": 32 * 1024**2, "capacity_bytes": 32 * 1024**2, "scope": "session", "persistent": True}],
                            "prefill_placement": {"resident_bytes": 200 * 1024**2, "streamed_pinned_bytes": 100 * 1024**2, "streamed_pageable_bytes": 100 * 1024**2, "host_read_bytes": 0, "host_compute_bytes": 0, "resident_experts": 32, "total_experts": 64},
                            "decode_placement": {"resident_bytes": 300 * 1024**2, "streamed_pinned_bytes": 0, "streamed_pageable_bytes": 0, "host_read_bytes": 100 * 1024**2, "host_compute_bytes": 0, "resident_experts": 48, "total_experts": 64},
                            "step_work": {"step_index": 0, "flops": 1e12, "attn_flops": 2e11, "weight_read_bytes": 400 * 1024**2, "kv_read_bytes": 32 * 1024**2, "act_bytes": 67108864, "compute_ms": 8.5, "workspace_bytes": 1024**3},
                        }
                    ],
                },
            ],
        },
        "candidates": [
            {
                "rows": 16384, "pass_rows": 16384, "order": "layer_by_layer", "sub_rows": 4096,
                "pull_ahead": 1, "stage_ahead": 2, "feasible": True, "fail_kind": "none", "error": "",
                "total_ms": 1200.0, "pass_ms": 950.0, "compute_ms": 900.0, "exposed_transfer_ms": 50.0,
                "vmm_pass_ms": 0.0, "move_in_ms": 100.0, "decode_copy_back_ms": 150.0, "kv_reload_ms": 0.0,
                "transition_vmm_ms": 0.0, "held_vram_bytes": 11 * 1024**3, "resident_weight_bytes": 9 * 1024**3,
                "pinned_peak_bytes": 4 * 1024**3, "pageable_bytes": 5 * 1024**3, "private_host_ram_bytes": 5 * 1024**3,
                "h2d_total_bytes": 8 * 1024**3, "d2h_total_bytes": 256 * 1024**2, "stage_bytes_total": 4 * 1024**3,
                "walks_evaluated": 3,
            }
        ] if with_prefill else [],
        "prefill": {
            "ok": True,
            "shape": {"rows": 16384, "pass_rows": 16384, "order": "layer_by_layer", "sub_rows": 4096, "pull_ahead": 1, "stage_ahead": 2},
            "passes": [{"index": 0, "pos": 32768, "rows": 16384, "order": "layer_by_layer", "sub_rows": 4096, "last": True}],
            "timing": {
                "move_in_ms": 100.0, "pass_ms": 950.0, "compute_total_ms": 900.0, "exposed_transfer_total_ms": 50.0,
                "startup_stall_ms": 10.0, "h2d_total_ms": 160.0, "d2h_total_ms": 5.5, "stage_total_ms": 140.0,
                "vmm_pass_total_ms": 0.0, "decode_copy_back_ms": 150.0, "kv_reload_ms": 0.0, "transition_vmm_ms": 0.0,
                "ttft_ms": 1200.0, "total_cost_ms": 1200.0, "tail_overlapped_decode_bytes": 384 * 1024**2,
                "decode_only_weight_bytes": 2 * 1024**3, "non_overlappable_pinned_bytes": 1500 * 1024**2,
                "non_overlappable_pageable_bytes": 0, "kv_reload_bytes": 0,
                "h2d_total_bytes": 8 * 1024**3, "d2h_total_bytes": 256 * 1024**2, "stage_total_bytes": 4 * 1024**3,
            },
            "startup": {
                "stage_bytes": 256 * 1024**2, "pull_bytes": 256 * 1024**2,
                "stage_start_ms": 0.0, "stage_end_ms": 9.0, "pull_start_ms": 9.0, "pull_end_ms": 14.0,
                "ple_disk_bytes": 128 * 1024**2, "ple_disk_start_ms": -10.0, "ple_disk_end_ms": 10.0,
            },
            "steps": [
                {
                    "index": 0, "name": "L0 sub 0", "kind": "layer", "visit": 0, "physical_layer": 0,
                    "chunk": 0, "slice": 0, "rows": 4096, "pos_begin": 32768,
                    "comp_start_ms": 14.0, "comp_end_ms": 22.5, "compute_ms": 8.5,
                    "exposed_transfer_ms": 14.0, "stall_cause": "Startup H2D",
                    "vmm_ms": 0.0, "hosted_read_ms": 0.0,
                    "pull_start_ms": 14.0, "pull_end_ms": 18.0, "h2d_ms": 4.0, "h2d_bytes": 200 * 1024**2,
                    "stage_start_ms": 14.0, "stage_end_ms": 21.0, "stage_ms": 7.0, "stage_bytes": 200 * 1024**2,
                    "wb_start_ms": 22.5, "wb_end_ms": 24.0, "d2h_ms": 1.5, "d2h_bytes": 64 * 1024**2,
                    "live_bytes": 10 * 1024**3, "resident_bytes": 9 * 1024**3, "lent_bytes": 0,
                    "streamed_bytes": 400 * 1024**2, "prefetch_bytes": 200 * 1024**2,
                    "workspace_bytes": 1024**3, "workspace_offset": 0, "held_bytes": 11 * 1024**3,
                }
            ],
            "vram_layout": {
                "budget_bytes": 12 * 1024**3, "held_peak_bytes": 11 * 1024**3, "fixed_bytes": 64 * 1024**2,
                "arena_bytes": 2 * 1024**3, "resident_bytes": 9 * 1024**3, "prefill_pool_end_bytes": 11 * 1024**3,
                "d_dual_bytes": 2 * 1024**3, "decode_high_zone_bytes": 9 * 1024**3,
                "clobber_drop_bytes": 2 * 1024**3, "clobber_evict_bytes": 0,
                "peak_streamed_bytes": 600 * 1024**2, "peak_transient_bytes": 2 * 1024**3,
                "arena_blocks": [
                    {
                        "label": "L0 (32E)", "kind": "expert_group", "physical_layer": 0, "object_count": 32,
                        "acquire_step": 0, "release_step": 0, "t_start_ms": 14.0, "t_end_ms": 22.5,
                        "offset": 1024**3, "bytes": 200 * 1024**2, "host_tier": "pageable", "from_pull": True,
                    }
                ],
            },
            "host_ram": {
                "pinned_budget_bytes": 4 * 1024**3, "ram_budget_bytes": 24 * 1024**3,
                "pinned_peak_bytes": 4 * 1024**3, "pageable_bytes": 5 * 1024**3,
                "private_pageable_bytes": 5 * 1024**3, "stage_ring_bytes": 512 * 1024**2,
                "other_phase_host_bytes": 0, "pinned_weight_bytes": 3500 * 1024**2,
                "pageable_weight_bytes": 5 * 1024**3, "disk_fixed_bytes": 2 * 1024**3,
                "events": [
                    {"kind": "stage_ring", "label": "Stage L0", "step": 0, "physical_layer": 0, "t_start_ms": 14.0, "t_write_end_ms": 21.0, "t_end_ms": 22.5, "bytes": 200 * 1024**2}
                ],
            },
            "bandwidth_timeline": [
                {"t0": 14.0, "t1": 18.0, "h2d_gbps": 43.4, "d2h_gbps": 0.0, "stage_gbps": 24.3, "disk_gbps": 0.0, "ddr_used_gbps": 92.0, "ddr_throttled": True, "h2d_bg": False}
            ],
        } if with_prefill else {},
        "decode": {
            "ok": True,
            "error": "",
            "post_ctx": 49152 if with_prefill else 32768,
            "kv_indexed": False,
            "held_peak_bytes": 11 * 1024**3,
            "decode_tokens": 256,
            "plain_round": {"ok": True, "ms": 14.0, "cold_ms": 2.5, "expert_bytes": 400 * 1024**2, "cold_expert_bytes": 100 * 1024**2, "kv_read_bytes": 32 * 1024**2, "tok_per_s": 71.4},
            "drafter_rounds": [{"name": "mtp", "draft_width": 7, "verify_rows": 8, "round_ms": 38.0, "cold_ms": 15.0}],
            "projected_decode_ms": 3584.0,
            "projected_e2e_ms": 4784.0 if with_prefill else 3584.0,
            "layers": [],
        },
    }
    return trace


class PlanVizTest(unittest.TestCase):
    def test_validate_trace_accepts_valid_and_rejects_bad(self) -> None:
        tr = sample_trace()
        self.assertIs(plan_viz.validate_trace(tr), tr)
        with self.assertRaises(ValueError):
            plan_viz.validate_trace([])
        with self.assertRaises(ValueError):
            plan_viz.validate_trace({**tr, "schema_version": 99})
        missing = dict(tr)
        del missing["model_tree"]
        with self.assertRaises(ValueError):
            plan_viz.validate_trace(missing)

    def test_render_html_escapes_script_tag_and_title(self) -> None:
        tr = sample_trace(model_name='evil</script><img src=x>".gguf')
        out = plan_viz.render_html(tr, title='Title <"x">', default_tab="profile")
        self.assertIn("<!DOCTYPE html>", out)
        self.assertIn("<title>Title &lt;&quot;x&quot;&gt;</title>", out)
        # Embedded JSON must never contain an unescaped closing </script> sequence.
        self.assertNotIn("evil</script>", out)
        self.assertIn(r"evil<\/script>", out)
        self.assertIn('"profile"', out)
        self.assertNotIn("__TRACE_JSON__", out)
        self.assertNotIn("__PAGE_TITLE__", out)
        self.assertNotIn("__DEFAULT_TAB__", out)

    def test_render_html_rejects_invalid_tab(self) -> None:
        with self.assertRaises(ValueError):
            plan_viz.render_html(sample_trace(), default_tab="unknown")

    def test_cli_from_json_and_decode_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="plan-viz-test-") as tmp_str:
            tmp = Path(tmp_str)
            for name, with_pre in (("full", True), ("decode_only", False)):
                jp = tmp / f"{name}.json"
                hp = tmp / "nested" / f"{name}.html"
                jp.write_text(json.dumps(sample_trace(with_prefill=with_pre)), encoding="utf-8")
                rc = plan_viz.main([str(jp), "--from-json", "--tab", "profile", "-o", str(hp)])
                self.assertEqual(rc, 0)
                text = hp.read_text(encoding="utf-8")
                self.assertIn("Synthetic-MoE-16L.gguf", text)
                self.assertIn("svgTimeline", text)
                self.assertIn("svgVram", text)
                self.assertIn("svgRam", text)
                self.assertIn("svgBwDdr", text)

    def test_cli_error_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="plan-viz-err-") as tmp_str:
            bad = Path(tmp_str) / "bad.json"
            bad.write_text('{"schema_version": 2}', encoding="utf-8")
            rc = plan_viz.main([str(bad), "-o", str(Path(tmp_str) / "out.html")])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
