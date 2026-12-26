// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

//! Rolling 600-second telemetry history buffers and derived inference/system metrics
//! matching `apps/flyx-server/dashboard/lib/telemetry.js`.

use crate::api::types::{
    EnginePhase, LoadStateKind, RecentRequest, TelemetrySnapshot,
};
use crate::api::worker::TelemetryPollDelta;
use std::collections::{BTreeMap, VecDeque};

pub const HISTORY_WINDOW_SECS: i64 = 600;
pub const HISTORY_WINDOW_F64: f64 = 600.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseTone {
    Neutral,
    Ok,
    Warn,
    Bad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayPhase {
    Connecting,
    None,
    Fetching,
    Loading,
    Unloaded,
    Idle,
    Prefill,
    Decode,
}

impl DisplayPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Connecting => "Connecting",
            Self::None => "No model",
            Self::Fetching => "Fetching",
            Self::Loading => "Loading",
            Self::Unloaded => "Unloaded",
            Self::Idle => "Idle",
            Self::Prefill => "Prefill",
            Self::Decode => "Decoding",
        }
    }

    pub fn tone(self) -> PhaseTone {
        match self {
            Self::Decode | Self::Prefill => PhaseTone::Ok,
            Self::Loading | Self::Fetching => PhaseTone::Warn,
            Self::None | Self::Unloaded => PhaseTone::Bad,
            Self::Idle | Self::Connecting => PhaseTone::Neutral,
        }
    }

    pub fn is_busy_inference(self) -> bool {
        matches!(self, Self::Prefill | Self::Decode)
    }

    pub fn is_busy_load(self) -> bool {
        matches!(self, Self::Fetching | Self::Loading)
    }
}

/// Resolves the UI phase matching `telemetry.js::phaseOf`.
pub fn display_phase(snap: Option<&TelemetrySnapshot>) -> DisplayPhase {
    let Some(t) = snap else {
        return DisplayPhase::Connecting;
    };
    match t.load.state {
        LoadStateKind::Fetching => return DisplayPhase::Fetching,
        LoadStateKind::Loading => return DisplayPhase::Loading,
        _ => {}
    }
    if t.model.id.as_deref().is_none_or(str::is_empty) {
        return DisplayPhase::None;
    }
    match t.state.phase {
        EnginePhase::Unloaded => DisplayPhase::Unloaded,
        EnginePhase::Loading => DisplayPhase::Loading,
        EnginePhase::Idle => DisplayPhase::Idle,
        EnginePhase::Prefill => DisplayPhase::Prefill,
        EnginePhase::Decode => DisplayPhase::Decode,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySplit {
    pub used: u64,
    pub total: u64,
    pub own: u64,
    pub others: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemorySummary {
    pub vram: Option<MemorySplit>,
    pub ram: Option<MemorySplit>,
}

/// Computes VRAM and host RAM attribution (FLYX vs other processes), matching `telemetry.js::memoryOf`.
pub fn memory_of(snap: &TelemetrySnapshot) -> MemorySummary {
    let vram = snap.device.as_ref().and_then(|d| {
        let total = d.mem_total.filter(|&v| v > 0)?;
        let used = d.mem_used.unwrap_or(0).min(total);
        let own_raw = snap
            .memory
            .ledger_used
            .saturating_add(snap.memory.runtime.unwrap_or(0));
        let own = own_raw.min(used);
        let others = used.saturating_sub(own);
        Some(MemorySplit {
            used,
            total,
            own,
            others,
        })
    });

    let ram = if snap.system.ram_total > 0 {
        let total = snap.system.ram_total;
        let used = total.saturating_sub(snap.system.ram_available);
        let proc_ram = snap.process.ram.unwrap_or(snap.process.rss);
        let own = proc_ram.min(used);
        let others = used.saturating_sub(own);
        Some(MemorySplit {
            used,
            total,
            own,
            others,
        })
    } else {
        None
    };

    MemorySummary { vram, ram }
}

/// Filters `recent` to requests finished after the currently served model was loaded.
pub fn served_recent(snap: &TelemetrySnapshot) -> Vec<&RecentRequest> {
    let Some(loaded_at) = snap.model.loaded_at else {
        return snap.recent.iter().collect();
    };
    snap.recent
        .iter()
        .filter(|r| r.finished_at >= loaded_at)
        .collect()
}

/// Time-to-first-token in seconds.
pub fn ttft_seconds(r: &RecentRequest) -> Option<f64> {
    r.ttft_ms
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|ms| ms / 1000.0)
}

/// Fresh prompt prefill throughput in tok/s.
pub fn prefill_rate(r: &RecentRequest) -> Option<f64> {
    if !r.prefill_ms.is_finite() || r.prefill_ms <= 0.0 {
        return None;
    }
    let fresh = r.prompt_tokens.saturating_sub(r.reused_tokens);
    if fresh == 0 {
        return None;
    }
    Some((fresh as f64 / r.prefill_ms) * 1000.0)
}

/// Prompt prefix cache hit percentage (`0.0..=100.0`).
pub fn cache_hit_pct(r: &RecentRequest) -> Option<f64> {
    if r.prompt_tokens == 0 {
        return None;
    }
    let frac = (r.reused_tokens as f64 / r.prompt_tokens as f64).clamp(0.0, 1.0);
    Some(frac * 100.0)
}

/// Speculative draft acceptance percentage (`0.0..=100.0`).
pub fn acceptance_pct(accepted: u32, drafted: u32) -> Option<f64> {
    if drafted == 0 {
        return None;
    }
    let frac = (accepted as f64 / drafted as f64).clamp(0.0, 1.0);
    Some(frac * 100.0)
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerSecondCounters {
    pub out: u32,
    pub pre: Option<u32>,
    pub rounds: Option<u32>,
    pub drafted: Option<u32>,
    pub accepted: Option<u32>,
}

impl PerSecondCounters {
    pub fn tokens_per_round(&self) -> Option<f64> {
        let rounds = self.rounds.filter(|&r| r > 0)?;
        Some(1.0 + self.accepted.unwrap_or(0) as f64 / rounds as f64)
    }

    pub fn acceptance(&self) -> Option<f64> {
        let _rounds = self.rounds.filter(|&r| r > 0)?;
        acceptance_pct(self.accepted.unwrap_or(0), self.drafted.unwrap_or(0))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MachineSample {
    pub t: f64,
    pub cpus: u32,
    pub cpu: Option<f64>,
    pub cpu_own: Option<f64>,
    pub ram: Option<u64>,
    pub ram_own: Option<u64>,
    pub ram_total: Option<u64>,
    pub disk_r: Option<f64>,
    pub disk_w: Option<f64>,
    pub h2d: Option<f64>,
    pub d2h: Option<f64>,
    pub gpu: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_limit: Option<f64>,
    pub clock: Option<i32>,
    pub vram: Option<u64>,
    pub vram_own: Option<u64>,
    pub vram_total: Option<u64>,
}

/// Stateful consecutive-poll differencer for CPU% and disk throughput (bytes/sec).
#[derive(Debug, Default, Clone)]
pub struct ConsecutivePollDiffer {
    prev_proc: Option<(f64, f64)>,
    prev_sys: Option<(f64, f64)>,
    prev_disk_r: Option<(f64, u64)>,
    prev_disk_w: Option<(f64, u64)>,
}

impl ConsecutivePollDiffer {
    pub fn diff(&mut self, snap: &TelemetrySnapshot) -> TelemetryPollDelta {
        let t = snap.sampled_at;
        let proc_cpu_pct = self.prev_proc.and_then(|(pt, pc)| {
            let dt = t - pt;
            if dt > 0.05 && snap.process.cpu_s >= pc {
                Some(((snap.process.cpu_s - pc) / dt) * 100.0)
            } else {
                None
            }
        });
        self.prev_proc = Some((t, snap.process.cpu_s));

        let sys_cpu_pct = self.prev_sys.and_then(|(pt, pc)| {
            let dt = t - pt;
            let cpus = snap.system.cpus.max(1) as f64;
            if dt > 0.05 && snap.system.cpu_s >= pc {
                Some((((snap.system.cpu_s - pc) / dt) / cpus * 100.0).clamp(0.0, 100.0))
            } else {
                None
            }
        });
        self.prev_sys = Some((t, snap.system.cpu_s));

        let disk_read_bytes_s = match (self.prev_disk_r, snap.system.disk_read_bytes) {
            (Some((pt, prev)), Some(cur)) if t - pt > 0.05 && cur >= prev => {
                Some((cur - prev) as f64 / (t - pt))
            }
            _ => None,
        };
        self.prev_disk_r = snap.system.disk_read_bytes.map(|v| (t, v));

        let disk_write_bytes_s = match (self.prev_disk_w, snap.system.disk_written_bytes) {
            (Some((pt, prev)), Some(cur)) if t - pt > 0.05 && cur >= prev => {
                Some((cur - prev) as f64 / (t - pt))
            }
            _ => None,
        };
        self.prev_disk_w = snap.system.disk_written_bytes.map(|v| (t, v));

        TelemetryPollDelta {
            proc_cpu_pct,
            sys_cpu_pct,
            disk_read_bytes_s,
            disk_write_bytes_s,
            state_changed: true,
        }
    }
}

/// 600-second (10-minute) rolling history buffers matching `telemetry.js::live`.
#[derive(Debug, Default, Clone)]
pub struct TelemetryHistory {
    pub by_second: BTreeMap<i64, PerSecondCounters>,
    pub system: VecDeque<MachineSample>,
}

impl TelemetryHistory {
    pub fn clear(&mut self) {
        self.by_second.clear();
        self.system.clear();
    }

    pub fn push(&mut self, snap: &TelemetrySnapshot, delta: &TelemetryPollDelta) {
        let base = snap.sampled_at.floor() as i64;
        let out_arr = &snap.rates.output_per_second;
        let n = out_arr.len();
        if n > 0 {
            for (i, &out_v) in out_arr.iter().enumerate() {
                let sec = base - (n as i64) + (i as i64);
                let entry = PerSecondCounters {
                    out: out_v,
                    pre: snap.rates.prefill_per_second.get(i).copied(),
                    rounds: snap.rates.rounds_per_second.get(i).copied(),
                    drafted: snap.rates.drafted_per_second.get(i).copied(),
                    accepted: snap.rates.accepted_per_second.get(i).copied(),
                };
                self.by_second.insert(sec, entry);
            }
        }
        let cutoff_sec = base - HISTORY_WINDOW_SECS;
        self.by_second.retain(|&k, _| k >= cutoff_sec);

        let mem = memory_of(snap);
        let cpus = snap.system.cpus.max(1);
        let cpu = delta.sys_cpu_pct;
        let cpu_own = match (cpu, delta.proc_cpu_pct) {
            (Some(all), Some(proc_pct)) => Some((proc_pct / cpus as f64).clamp(0.0, all)),
            _ => None,
        };
        let dev = snap.device.as_ref();
        let sample = MachineSample {
            t: snap.sampled_at,
            cpus,
            cpu,
            cpu_own,
            ram: mem.ram.map(|m| m.used),
            ram_own: mem.ram.map(|m| m.own),
            ram_total: mem.ram.map(|m| m.total),
            disk_r: delta.disk_read_bytes_s,
            disk_w: delta.disk_write_bytes_s,
            h2d: dev.and_then(|d| d.pcie_to_gpu_bytes_s),
            d2h: dev.and_then(|d| d.pcie_from_gpu_bytes_s),
            gpu: dev.and_then(|d| d.util),
            temp: dev.and_then(|d| d.temp_c),
            power: dev.and_then(|d| d.power_w),
            power_limit: dev.and_then(|d| d.power_limit_w),
            clock: dev.and_then(|d| d.sm_clock_mhz),
            vram: mem.vram.map(|m| m.used),
            vram_own: mem.vram.map(|m| m.own),
            vram_total: mem.vram.map(|m| m.total),
        };

        if let Some(last) = self.system.back()
            && sample.t < last.t
        {
            self.system.clear();
        }
        self.system.push_back(sample);
        let cutoff_t = snap.sampled_at - HISTORY_WINDOW_F64;
        while let Some(front) = self.system.front() {
            if front.t < cutoff_t {
                self.system.pop_front();
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::{DeviceStats, MemoryInfo, ProcessInfo, RatesInfo, SystemInfo};

    fn sample_snap(t: f64, cpu_s: f64, proc_cpu_s: f64, disk_r: u64, disk_w: u64) -> TelemetrySnapshot {
        TelemetrySnapshot {
            schema_version: 1,
            sampled_at: t,
            model: crate::api::types::TelemetryModelInfo {
                id: Some("qwen".into()),
                loaded: true,
                loaded_at: Some(900.0),
                ..Default::default()
            },
            state: crate::api::types::EngineStateInfo {
                phase: EnginePhase::Decode,
                ..Default::default()
            },
            rates: RatesInfo {
                output_per_second: vec![10, 20, 30],
                prefill_per_second: vec![0, 100, 0],
                rounds_per_second: vec![5, 10, 10],
                drafted_per_second: vec![20, 40, 40],
                accepted_per_second: vec![15, 20, 30],
                ..Default::default()
            },
            memory: MemoryInfo {
                ledger_used: 8_000_000_000,
                runtime: Some(1_000_000_000),
                ..Default::default()
            },
            device: Some(DeviceStats {
                mem_total: Some(24_000_000_000),
                mem_used: Some(12_000_000_000),
                util: Some(80.0),
                ..Default::default()
            }),
            process: ProcessInfo {
                cpu_s: proc_cpu_s,
                rss: 2_000_000_000,
                ram: Some(3_000_000_000),
            },
            system: SystemInfo {
                ram_total: 64_000_000_000,
                ram_available: 48_000_000_000,
                cpus: 8,
                cpu_s,
                disk_read_bytes: Some(disk_r),
                disk_written_bytes: Some(disk_w),
            },
            recent: vec![
                RecentRequest {
                    finished_at: 950.0,
                    prompt_tokens: 1000,
                    reused_tokens: 400,
                    ttft_ms: Some(150.0),
                    prefill_ms: 300.0,
                    drafted: 50,
                    accepted_drafts: 35,
                    ..Default::default()
                },
                RecentRequest {
                    finished_at: 800.0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn computes_phase_memory_and_request_metrics() {
        assert_eq!(display_phase(None), DisplayPhase::Connecting);
        let snap = sample_snap(1000.0, 100.0, 10.0, 0, 0);
        assert_eq!(display_phase(Some(&snap)), DisplayPhase::Decode);
        assert_eq!(display_phase(Some(&snap)).tone(), PhaseTone::Ok);

        let mem = memory_of(&snap);
        let vram = mem.vram.unwrap();
        assert_eq!(vram.own, 9_000_000_000);
        assert_eq!(vram.others, 3_000_000_000);
        let ram = mem.ram.unwrap();
        assert_eq!(ram.used, 16_000_000_000);
        assert_eq!(ram.own, 3_000_000_000);
        assert_eq!(ram.others, 13_000_000_000);

        let served = served_recent(&snap);
        assert_eq!(served.len(), 1);
        assert!((ttft_seconds(served[0]).unwrap() - 0.15).abs() < 1e-9);
        assert!((prefill_rate(served[0]).unwrap() - 2000.0).abs() < 1e-6);
        assert!((cache_hit_pct(served[0]).unwrap() - 40.0).abs() < 1e-6);
        assert!((acceptance_pct(35, 50).unwrap() - 70.0).abs() < 1e-6);
    }

    #[test]
    fn prunes_600s_rolling_history_and_diffs_cpu_disk() {
        let mut differ = ConsecutivePollDiffer::default();
        let mut hist = TelemetryHistory::default();

        let s1 = sample_snap(1000.0, 100.0, 10.0, 1_000_000, 500_000);
        let d1 = differ.diff(&s1);
        assert!(d1.sys_cpu_pct.is_none());
        hist.push(&s1, &d1);

        let s2 = sample_snap(1002.0, 108.0, 12.0, 5_000_000, 1_500_000);
        let d2 = differ.diff(&s2);
        // (8s / 2s) / 8 cores * 100 = 50%
        assert!((d2.sys_cpu_pct.unwrap() - 50.0).abs() < 1e-6);
        // 2s / 2s * 100 = 100% of 1 core
        assert!((d2.proc_cpu_pct.unwrap() - 100.0).abs() < 1e-6);
        assert!((d2.disk_read_bytes_s.unwrap() - 2_000_000.0).abs() < 1e-6);
        assert!((d2.disk_write_bytes_s.unwrap() - 500_000.0).abs() < 1e-6);
        hist.push(&s2, &d2);
        assert_eq!(hist.system.len(), 2);

        // Push a sample > 600s later -> old samples pruned
        let s3 = sample_snap(1700.0, 200.0, 20.0, 10_000_000, 2_000_000);
        let d3 = differ.diff(&s3);
        hist.push(&s3, &d3);
        assert_eq!(hist.system.len(), 1);
        assert!(hist.by_second.keys().all(|&k| k >= 1100));
    }
}
