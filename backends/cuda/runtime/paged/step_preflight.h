// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A paged prefill pass's steps checked before any of its work (PagedPassScope::admit, pass_hooks.h): every step the
// traversal will open, in order, with the workspace its ops carve at their widest (carve_prefill_workspace over the
// step's nodes, regions/step_spans.h), against the step the published plan lists at that place and the workspace it
// declared.  The traversal opens its steps with the same needs, so what the check passed is what runs.  Plain C++: tested
// without a GPU (tests/backends/cuda/runtime/paged/step_preflight_test.cpp).
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace flyx::cuda::paged {

// A step a traversal opens: its identity (the plan's StepEntry kind, visit, slice) and the bytes its ops carve.
struct StepNeed {
  int kind = 0;
  int visit = -1;
  int slice = 0;
  size_t workspace_bytes = 0;
};

// A published step as the check reads it.
struct DeclaredStep {
  int kind = 0;
  int visit = -1;
  int slice = 0;
  size_t workspace_bytes = 0;  // the manifest's op sizing for the step (0: none declared)
  bool in_arena = false;       // packed in the streaming arena; else the fixed-VA workspace object backs it
};

struct StepPreflight {
  std::string error;           // "" when every step checked fits
  bool workspace = false;      // the error is a workspace that does not fit (else a step the plan lists elsewhere)
  size_t checked = 0;          // steps whose workspace was checked
  size_t arena = 0, fixed = 0;  // of them: in the arena, on the fixed VA
  bool stopped = false;        // a step the plan does not list at its place ended the check (not strict)
};

// Step i of `needs` against step i of `declared`.  An arena step takes no more than its packed bytes; a fixed-VA step no
// more than it declared (where it declared any) nor than the workspace object's reserved VA (`va_bytes`, where there
// is one): no byte of slack either way.  A step whose identity differs from the plan's at its place is an error when
// `strict` (begin_step would refuse it: paged weights and row results bind by the plan's step), else the check stops
// there and leaves the rest to begin_step.  Needs past the plan's steps are the same mismatch, and so, when `strict`,
// are plan steps past the needs: a pass that never opens them would leave the pulls its last step issues for them, their
// stagings and the tail preload's last step to finish_pass, after every kernel ran.
inline StepPreflight preflight_steps(const std::vector<DeclaredStep>& declared, const std::vector<StepNeed>& needs,
                                     bool has_va, size_t va_bytes, bool strict) {
  StepPreflight out;
  auto at = [](size_t i, int kind, int visit, int slice) {
    return "step " + std::to_string(i) + " (kind " + std::to_string(kind) + ", visit " + std::to_string(visit) +
           ", slice " + std::to_string(slice) + ")";
  };
  for (size_t i = 0; i < needs.size(); ++i) {
    const StepNeed& n = needs[i];
    if (i >= declared.size() || declared[i].kind != n.kind || declared[i].visit != n.visit ||
        declared[i].slice != n.slice) {
      if (!strict) {
        out.stopped = true;
        return out;
      }
      out.error = "prefill preflight: the traversal opens " + at(i, n.kind, n.visit, n.slice) + " where the plan " +
                  (i < declared.size()
                       ? "lists " + at(i, declared[i].kind, declared[i].visit, declared[i].slice)
                       : std::string("lists no more steps (") + std::to_string(declared.size()) + ")");
      return out;
    }
    const DeclaredStep& d = declared[i];
    if (d.in_arena) {
      if (n.workspace_bytes > d.workspace_bytes) {
        out.workspace = true;
        out.error = "prefill preflight: " + at(i, n.kind, n.visit, n.slice) + " carves " +
                    std::to_string(n.workspace_bytes) + " B of workspace, past the " +
                    std::to_string(d.workspace_bytes) + " B its plan packed in the arena";
        return out;
      }
      ++out.arena;
    } else {
      if (d.workspace_bytes > 0 && n.workspace_bytes > d.workspace_bytes) {
        out.workspace = true;
        out.error = "prefill preflight: " + at(i, n.kind, n.visit, n.slice) + " carves " +
                    std::to_string(n.workspace_bytes) + " B of fixed-VA workspace, past the " +
                    std::to_string(d.workspace_bytes) + " B its plan declared";
        return out;
      }
      if (has_va && n.workspace_bytes > va_bytes) {
        out.workspace = true;
        out.error = "prefill preflight: " + at(i, n.kind, n.visit, n.slice) + " carves " +
                    std::to_string(n.workspace_bytes) + " B of fixed-VA workspace, past the " +
                    std::to_string(va_bytes) + " B of address space the workspace reserved";
        return out;
      }
      ++out.fixed;
    }
    ++out.checked;
  }
  if (strict && declared.size() > needs.size()) {
    const DeclaredStep& d = declared[needs.size()];
    out.error = "prefill preflight: the plan lists " + std::to_string(declared.size()) + " steps, the traversal opens " +
                std::to_string(needs.size()) + ": it never opens " + at(needs.size(), d.kind, d.visit, d.slice);
  }
  return out;
}

// A refused check as the pass's admission throws it: a workspace that does not fit (std::out_of_range), else a step
// the plan lists elsewhere or never sees opened (std::logic_error).  Nothing when the check passed.
inline void throw_if_refused(const StepPreflight& checked) {
  if (checked.error.empty()) return;
  if (checked.workspace) throw std::out_of_range("PagedPassScope: " + checked.error);
  throw std::logic_error("PagedPassScope: " + checked.error);
}

// A pass started only once admitted: `start` runs only after `checked` passed (else the refusal throws and nothing
// started), and a `start` that throws partway runs `undo` before the exception leaves.  PagedPassScope starts its pass so
// in its constructor, which runs no destructor when it throws: `undo` is the only cleanup what `start` began gets.
template <class Start, class Undo>
void start_checked(const StepPreflight& checked, Start&& start, Undo&& undo) {
  throw_if_refused(checked);
  try {
    start();
  } catch (...) {
    undo();
    throw;
  }
}

}  // namespace flyx::cuda::paged
