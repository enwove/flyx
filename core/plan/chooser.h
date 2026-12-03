// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-request plan chooser's cost model (unified planner, RFC section 3.8; migration steps 3 and 7b).  A request's
// plan is the cold-expert path of its prompt passes and of its decode, the NVFP4 rounds' kernels, the CPU path's order,
// the prompt passes' rows and whether the loaded drafter drafts.  For every candidate plan this prices the whole
// request: its fresh prompt rows on the prompt's path, a switch where the plan leaves the path the model runs, and the
// expected outputs times the predicted milliseconds per committed token on the decode path, each on that candidate's
// own session layout (its hosted low-bit copies, device positions and AUTO switch) and the machine's measured rates.
//
// The model of a decode round of R rows at length L (milliseconds):
//   G(L, R)  the GPU's own work (attention, the resident experts, the router): the same for every path, so measured
//            on the path that runs (its round less its cold-expert and bus terms) and carried to the others;
//   mapped   G + cold pairs x d(R) x expert bytes / mapped reads + exposed hosted scans + exact host rows;
//   hybrid   the mapped path with gate and up of its share of the cold experts on CPU workers (expert_path's split);
//   CPU      G + its spans' launch cost + visits x fixed cost + cold pairs x expert bytes / its dot rate x r(R)
//            + exposed hosted scans + exact host rows.
// Cold pairs (routed row-expert pairs not resident) come from the running path's counters, the other path's scaled by
// the measured miss ratio of the two placements; a hosted copy past the switch reads 576 B x L a state a round.  The
// calibration's figures are per machine, measured on forced-path cells (`Calibration`): neutral defaults predict
// from the probe rates alone.  Nothing here is a tuned constant: rates and calibrations are inputs.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/chooser_policy.h"

namespace flyx::plan {

// The cold-expert paths, numbered as the backends' expert_path option.
enum ColdPath : int { kNoPath = 0, kMapped = 1, kHybrid = 2, kCpuPath = 3 };
const char* cold_path_name(int path);

// One plan for a request.
struct Candidate {
  int prefill_path = kMapped, decode_path = kMapped;
  int rounds = 0;          // NVFP4 rounds' kernels: 0 mma, 1 vec, 2 q8
  bool gpu_order = false;  // the CPU path in the GPU's q8 order (expert_cpu_order=gpu)
  int pass_rows = 1024;    // prompt pass rows
  bool drafter = true;     // the loaded drafter drafts (false: plain decoding)
  // Plain decoding with the drafter's device memory given to the target's session (a load without it, or the drafter
  // released at a boundary): its layout can keep a copy the drafter's footprint hosts.
  bool drafter_freed = false;
  // The prompt's wider passes take their scratch from the session's unwritten reservation for the prompt only
  // (lending, RFC 4.3), not from the load's room: the layout stays the narrow pass's.
  bool lent_scratch = false;
  bool operator==(const Candidate&) const = default;
};
// "mapped>cpu-ggml mma 1024 w" (prefill>decode where they differ; "w" drafting, "p" plain, "P" plain on the
// drafter-free layout; "L" a lent wide pass).
std::string candidate_name(const Candidate& c);

// Where a candidate's load would place one session at the load's context (account()'s placement on its room).
struct Layout {
  bool fits = false;
  int ctx = 0, device_positions = 0, strata_from = 0, copies = 0, hosted = 0;
  int64_t room_delta = 0;  // its sessions' device room less the loaded plan's (bytes)
  // The load's own rule refuses it: beside a drafter the CPU path keeps plain decoding's split, which did not fit here.
  bool refused = false;
  uint64_t qsa_round_bytes = 0, qsa_prompt_bytes = 0;  // ABI 74's selected-group traffic per row
  int qsa_sink = 0;        // the earliest hosted QSA layer's device prefix
  int qsa_fetch_from = 0;  // first eligible query position, including the exact window
  std::optional<uint64_t> exact_host_row_bytes, hosted_copy_row_bytes;  // aggregate across caches, per position
};

// The model and its offload: MoE layer visits a token, experts a visit routes, the mean bytes of one expert (gate, up
// and down), the cold experts' bytes over every visit; a low-bit copy's and an exact position's bytes per position
// and full-attention state (indexed states contribute zero to the exact scan), and the number of full-attention states.
struct Shape {
  int moe_visits = 0, topk = 0, states = 0;
  double expert_bytes = 0, cold_set_bytes = 0;
  double copy_bytes = 0, kv_bytes = 0;
};

// The machine's rates, bytes/s (0: not measured).
struct Rates {
  double link = 0;          // pinned host-to-device copies (a hosted copy's scan)
  double mapped = 0;        // the GPU's reads of mapped host memory (0: link)
  double cpu[2] = {};       // the CPU path's cold dots: ggml's order, the GPU's q8 order
  double hybrid[3] = {};    // the hybrid's gate and up on the CPU, per rounds kernel (0 under mma)
};

// Per-machine calibration from forced-path cells (tools/plan_calibrate.py).  Defaults are neutral: the probe rates,
// every scan exposed, both placements missing alike, no fixed costs.
struct Calibration {
  uint64_t machine = 0;          // the backend's machine identity it was measured on (0: any)
  double mapped_eff = 1;         // achieved mapped reads / Rates::mapped
  double scan_eff = 1;           // achieved hosted-copy scans / Rates::link
  double mapped_exposed = 1;     // of a mapped round's scan time, the part that lengthens it
  double cpu_exposed = 1;        // ... a CPU-path round's
  double dedup = 0;              // d(R) = R^-dedup: distinct cold experts a round over its cold pairs (mapped reads)
  double cpu_eff = 1;            // achieved CPU path cold bytes / Rates::cpu at one row
  double cpu_rows = 0;           // r(R) = R^-cpu_rows: a cold pair's CPU cost at R rows over one row's
  double cpu_visit_ms = 0;       // the CPU path's fixed cost a MoE visit (handoff)
  double cpu_round_ms = 0;       // the CPU path's extra GPU-side cost a round (split spans, no graphs)
  double cpu_miss = 1;           // the CPU path's cold share of routed pairs over the mapped path's, same routes
  double hybrid_eff = 1;         // achieved hybrid cold time over expert_path's prediction
  double hybrid_rows = 0;        // ... times R^hybrid_rows: its CPU share works per row, the link's reads do not
  // G's shape: (R / R0)^gpu_rows across rows a round, and milliseconds per million positions read exactly (before
  // the switch) and through the copy (past it) at one row.
  double gpu_rows = 0, gpu_exact_ms = 0, gpu_strata_ms = 0;
  double gpu_rows_mpos = 0;  // the rows exponent's change per million positions of context (attention's share grows)
  double pass_ms[4] = {};        // a prompt pass's extra on a path (ColdPath index), over the shared pass model
  // A prompt row's extra on a path over the shared model (after A5's K3 the CPU path's staging is cheap a pass, its
  // rows dearer than the mapped path's: a per-pass extra alone fits neither pass size).
  double pass_row_extra_ms[4] = {};
  double pass_fixed_ms = 0;      // a prompt pass's path-independent cost: fixed part ...
  double pass_row_ms = 0;        // ... per row ...
  double pass_attn_ms = 0;       // ... and per row and 1M positions of context before it
  double switch_ms[4][4] = {};   // a switch's cost between paths (from, to; 0: not measured)
  // The rounds kernels this calibration measured on each path (bit r of measured_rounds[path]; 0: say nothing): a
  // candidate on another one is forecast but never chosen (its terms are extrapolated).
  int measured_rounds[4] = {};
};
// "flyx plan calibration 1" text: key value lines; false where the text is not one.
bool decode_calibration(const std::string& text, Calibration* out);
std::string encode_calibration(const Calibration& c);

// What the plan that ran did, from the backend's counters and the engine's timings: the basis the other candidates
// are predicted from.
struct Observed {
  int path = kNoPath;            // the path the rounds ran on
  int rows = 1;                  // rows a round (1 + drafts)
  int length = 0;                // the context the rounds read, mid-decode
  double round_ms = 0;           // measured mean round
  double tokens_per_round = 1;   // committed tokens a round
  double cold_pairs = 0;         // routed cold pairs a round (0: unknown)
  // On the mapped path or the hybrid: of the same routes, the CPU path's placement's cold pairs a round (0: unknown)
  double cold_pairs_cpu = 0;
  double cpu_ms = 0;             // the CPU path's cold work a round (0: unknown)
  // On the hybrid: whether its rounds handed whole pairs (the online take may choose the mode; -1: unknown, the load's).
  int hybrid_whole = -1;
  // The prompt: fresh rows, passes, the context before it, measured milliseconds (0: none).
  int prompt_rows = 0, passes = 0, prompt_start = 0;
  double prompt_ms = 0;
};

// One request: its fresh prompt rows and where they start, the expected outputs, the drafter's rows a round and
// committed tokens a round (plain decoding: 1 and 1).
struct RequestShape {
  int prompt_start = 0, prompt_rows = 0, outputs = 0;
  int rows = 1;
  double tokens_per_round = 1;
};

struct Forecast {
  Candidate plan;
  bool feasible = false;
  std::string why;                       // what made it infeasible, or its basis
  double round_ms = 0, ms_per_token = 0;
  double prefill_ms = 0, switch_ms = 0, decode_ms = 0, whole_ms = 0;
  // The decode round's parts (milliseconds): G, cold experts, hosted scans, exact host rows, the CPU path's fixed.
  double gpu_ms = 0, cold_ms = 0, scan_ms = 0, exact_ms = 0, fixed_ms = 0;
  Layout layout;
};

// The figures every forecast reads.
struct ChooserInputs {
  Shape shape;
  Rates rates;
  Calibration calib;
  int loaded_path = kMapped, loaded_rounds = 0, loaded_pass_rows = 1024;
  bool loaded_gpu_order = false, loaded_drafter = true;
  // The hybrid's modes the load takes (bit 1 gate|up, bit 2 whole pairs: flyx_cold_state::hybrid_modes); with both the
  // online take chooses the mode and a live plan only seeds it.
  int loaded_hybrid_modes = 0;
};
// The plan the model runs now (the incumbent).
Candidate loaded_candidate(const ChooserInputs& in);

// The decode round's milliseconds on `path` with `layout` at `length`, `rows` rows, `cold_pairs` routed cold pairs a
// round on that path, and G the GPU's own milliseconds; parts in *f.
double round_ms(const ChooserInputs& in, int path, int rounds, bool gpu_order, const Layout& layout, int length,
                int rows, double cold_pairs, double gpu_ms, Forecast* f);
// The path-dependent part of a round of `o` on its own path (what G is the rest of), with its measured CPU time where
// it has one.
double path_ms(const ChooserInputs& in, const Observed& o, const Layout& layout);
// G at the observed round: its measured milliseconds less its path's part (at least 0).
double gpu_ms_of(const ChooserInputs& in, const Observed& o, const Layout& layout);
// Routed cold pairs a round on `path` at `rows` rows, from what the observed path's counters say.
double cold_pairs_on(const ChooserInputs& in, const Observed& o, int path, int rows);
// A prompt's milliseconds on `path` in passes of `pass_rows`: the observed prompt's where it ran on that path with
// those rows, else the observed one with each pass's path extra and the calibration's pass model; 0 when nothing says.
double prompt_ms(const ChooserInputs& in, const Observed& o, int path, int pass_rows, int start, int rows,
                 double observed_qsa_ms = 0, double predicted_qsa_ms = 0);

// Every candidate's forecast for `req`: layouts[i] is candidates[i]'s layout; `o` the plan that ran (or the last one).
std::vector<Forecast> forecast(const ChooserInputs& in, const Observed& o, const RequestShape& req,
                               const std::vector<Candidate>& candidates, const std::vector<Layout>& layouts,
                               const Layout* observed_layout = nullptr);

// The guardrail (RFC 3.6: TTFT and inter-token time at most `slack` worse than the incumbent's) and the choice: the
// fastest feasible whole request; the incumbent unless another saves at least `min_gain` of it and three times its
// switch.  -1: none feasible.
int choose(std::vector<Forecast>* forecasts, int incumbent, double slack = kChooserLatencySlack,
           double min_gain = kPlanMinimumGain);

// The CPU's share of a visit's gate and up under the hybrid's split (expert_path's s, 0..1; 0: no hybrid kernel).
double hybrid_share(const Rates& r, int rounds);
// The hybrid's whole pairs (expert_hybrid=2: gate|up, the SiTU and down on the CPU in the GPU's order, from the mapped
// planes): their cold time over the mapped path's for the same bytes, a share of whole pairs at the CPU path's
// GPU-order rate beside the rest over the link, never faster than the CPU reads memory; 0: no such rate.  A hybrid
// candidate with gpu_order set is this mode (the CPU's arithmetic in the GPU's order), else the gate|up share.
double whole_pair_ratio(const Rates& r);
double whole_pair_share(const Rates& r);

// FLYX_PLAN=live: what a loaded model takes between requests without another representation.  Two of the plan's
// axes already have online controllers that act a round at a time (the hybrid's per-token take moves its share down
// to the plain mapped round; the speculation chooser drafts width 0), so a live plan does only what they cannot:
// seed the hybrid's take with the share the forecast gives (the hybrid's split where the plan decodes on the hybrid,
// low where it decodes mapped) for the slots the take has not measured, on a hybrid load, where the plan differs
// from the loaded one in nothing else; what the take measured outranks the forecast.
// The rest (the CPU path's own archive, another rounds kernel, wider prompt passes, the drafter's memory freed, a
// layout move) needs a representation change or a reload, not live (`why`).
struct LiveAction {
  bool live = false;                      // a plan_apply can give it
  int hybrid_start = -1, hybrid_cap = -1;  // flyx_cold_plan's
  int hybrid_mode = -1;  // ... a prior for the mode where the load takes both (1 gate|up, 2 whole pairs); -1 keeps it
  std::string why;                        // where not live
};
LiveAction live_action(const ChooserInputs& in, const Candidate& c);
// Two candidates a live plan cannot tell apart (a hybrid load's prompt is the mapped path's).
bool same_plan_live(const Candidate& x, const Candidate& y);

}  // namespace flyx::plan
