//! Lagrangian Primal-Dual Multidimensional Knapsack Scheduler (`< 0.5 ms` per 10k jobs).
//!
//! Allocates finite small-pod multi-resource window capacity (`CPU`, `Net/Requests`,
//! `RAM <= 70% PodRAM`, `AI units`) plus hard per-program RPS compliance caps across
//! candidate jobs with three mandatory slices (`#8 §1.4`):
//! - **20% Delta Fast-Lane** (`m_delta >= 2.0`, fresh scope/subdomain/API changes)
//! - **10% Exploration Floor** (highest contextual epistemic uncertainty `sigma`)
//! - **70% EV Exploitation** (plus any unused capacity from the reserved slices so zero
//!   pod budget goes idle while never exceeding 100% of any dimension or program RPS cap).

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use lodestone_core::{PodBudget, Stage};

use crate::ev::{sanitize_nonneg, sanitize_range};

/// Multi-resource pod capacities for a single scheduling window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindowResourceCaps {
    /// Scheduling window length in seconds (e.g. `30.0`).
    pub window_secs: f64,
    /// Available normalized CPU pod-seconds in this window.
    pub cpu_pod_secs: f64,
    /// Maximum total outbound requests across all programs in this window.
    pub net_requests: f64,
    /// Concurrent active RAM ceiling in MiB (`<= 70%` of pod RAM).
    pub ram_mib: f64,
    /// Available Tier-1.5/2/3 AI compute/token units in this window.
    pub ai_units: f64,
}

impl WindowResourceCaps {
    /// Derives safe scheduling window caps directly from a [`PodBudget`].
    #[must_use]
    pub fn from_pod_budget(budget: &PodBudget, window_secs: f64) -> Self {
        let w = sanitize_range(window_secs, 1.0, 3600.0, 30.0);
        Self {
            window_secs: w,
            cpu_pod_secs: (budget.tokio_worker_threads.max(1) as f64) * w,
            net_requests: (budget.pod_max_rps.max(1.0)) * w,
            ram_mib: ((budget.ram_limit_mib as f64) * 0.70).max(256.0),
            ai_units: budget.ai_window_budget.max(1.0),
        }
    }
}

/// Candidate job evaluated by [`LagrangianKnapsackScheduler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateJob {
    /// Unique job identifier.
    pub job_id: String,
    /// Owning canonical program ID (for per-program RPS cap enforcement).
    pub program_id: String,
    /// Canonical asset identifier.
    pub asset_id: String,
    /// Target pipeline stage.
    pub stage: Stage,
    /// Online utility rate `U(p, a, s)` in `$/pod-sec`.
    pub utility_per_pod_sec: f64,
    /// Estimated normalized pod-second cost `C_scan`.
    pub estimated_cost_pod_sec: f64,
    /// Freshness multiplier `M_delta` (`>= 2.0` enters the 20% Delta Fast-Lane).
    pub m_delta: f64,
    /// Epistemic uncertainty `sigma = sqrt(phi^T A^{-1} phi)` for the 10% Exploration Floor.
    pub exploration_uncertainty: f64,
    /// Estimated CPU pod-second consumption.
    pub cpu_cost: f64,
    /// Estimated outbound HTTP/DNS request consumption.
    pub net_requests: f64,
    /// Estimated concurrent RAM footprint in MiB.
    pub ram_mib: f64,
    /// Estimated AI inference budget consumption.
    pub ai_cost: f64,
}

impl CandidateJob {
    /// Total expected reward `R_j = U_j * C_j` (USD), strictly finite and bounded.
    #[inline]
    #[must_use]
    pub fn expected_reward(&self) -> f64 {
        let u = sanitize_range(self.utility_per_pod_sec, 0.0, 1e9, 0.0);
        let c = sanitize_range(self.estimated_cost_pod_sec, 0.0, 1e6, 0.0);
        sanitize_range(u * c, 0.0, 1e12, 0.0)
    }

    /// Scales `utility_per_pod_sec` by a bounded `[1.0, 3.0]` proactive re-monitoring urgency
    /// multiplier from [`crate::whittle::WhittleRescanIndex`].
    #[must_use]
    pub fn with_whittle_urgency(mut self, urgency_multiplier: f64) -> Self {
        let mult = sanitize_range(urgency_multiplier, 1.0, 3.0, 1.0);
        let base_u = sanitize_range(self.utility_per_pod_sec, 0.0, 1e9, 0.0);
        self.utility_per_pod_sec = sanitize_range(base_u * mult, 0.0, 1e9, base_u);
        self
    }
}

/// Slice attribution explaining why a job was admitted by the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllocationSlice {
    /// Admitted inside the 20% Delta Fast-Lane reservation (`m_delta >= 2.0`).
    DeltaFastLane,
    /// Admitted inside the 10% Exploration Floor reservation.
    ExplorationFloor,
    /// Admitted inside the 70% (+ spillover) EV Exploitation pool.
    EvExploitation,
}

/// Admitted job entry inside [`ScheduledBatch`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledItem {
    /// Index of the job in the caller's `candidates` slice.
    pub candidate_index: usize,
    /// Copied job identifier.
    pub job_id: String,
    /// Slice that admitted this job.
    pub slice: AllocationSlice,
    /// Lagrangian efficiency score at admission time.
    pub knapsack_score: f64,
}

/// Output schedule and resource telemetry emitted by [`LagrangianKnapsackScheduler::schedule`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduledBatch {
    /// Ordered list of admitted jobs (Delta Fast-Lane -> Exploration -> EV Exploitation).
    pub admitted: Vec<ScheduledItem>,
    /// Total CPU pod-seconds consumed.
    pub cpu_used: f64,
    /// Total outbound requests consumed.
    pub net_used: f64,
    /// Total concurrent RAM MiB consumed.
    pub ram_used: f64,
    /// Total AI units consumed.
    pub ai_used: f64,
    /// Total expected reward across admitted jobs.
    pub total_expected_reward: f64,
    /// Marginal opportunity shadow price (`$/pod-sec`) fed into STADS optimal stopping (`#20` I2).
    pub marginal_shadow_price_usd_per_ps: f64,
    /// Count of jobs admitted per slice `[delta, explore, exploit]`.
    pub slice_counts: [usize; 3],
}

/// Scheduler configuration (20% Delta / 10% Exploration / 70% Exploitation defaults).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KnapsackConfig {
    /// Reserved fraction for Delta Fast-Lane (default `0.20`).
    pub delta_reserve_fraction: f64,
    /// Reserved fraction for Exploration Floor (default `0.10`).
    pub exploration_reserve_fraction: f64,
    /// Minimum `m_delta` threshold to qualify for Delta Fast-Lane (default `2.0`).
    pub delta_fast_lane_threshold: f64,
    /// Multiplicative-weights dual step size `eta` (default `0.15`).
    pub dual_step_eta: f64,
    /// Target utilization ratio for shadow price adjustment (default `0.85`).
    pub target_utilization: f64,
    /// Default per-program RPS cap when a program is absent from `program_max_rps` map.
    pub default_program_max_rps: f64,
}

impl Default for KnapsackConfig {
    fn default() -> Self {
        Self {
            delta_reserve_fraction: 0.20,
            exploration_reserve_fraction: 0.10,
            delta_fast_lane_threshold: 2.0,
            dual_step_eta: 0.15,
            target_utilization: 0.85,
            default_program_max_rps: 5.0,
        }
    }
}

/// Reusable flat scratch buffers avoiding repeated heap allocations across scheduling ticks.
#[derive(Debug, Clone, Default)]
struct SchedulerScratch {
    job_prog: Vec<u32>,
    prog_caps: Vec<f64>,
    prog_used: Vec<f64>,
    prog_min_net_delta: Vec<f64>,
    prog_min_net_exp: Vec<f64>,
    prog_min_net_exploit: Vec<f64>,
    prog_saturated: Vec<bool>,
    selected: Vec<bool>,
    delta_pool: Vec<(usize, f64)>,
    exp_pool: Vec<(usize, f64)>,
    exploit_pool: Vec<(usize, f64)>,
}

/// Fast dense program-ID indexer (`1`-entry last-hit inline cache + `128`-slot FNV-1a
/// direct-mapped cache in front of a SipHash `HashMap` fallback). Resolves `program_id -> usize`
/// once per job during the fused `O(N)` pass so admission passes index flat `Vec`s in `O(1)`.
struct ProgramIndexResolver<'a> {
    last: (&'a str, u32),
    cache: [(&'a str, u32); 128],
    map: Option<HashMap<&'a str, u32>>,
    program_max_rps: &'a BTreeMap<String, f64>,
    default_rps: f64,
    win_secs: f64,
}

impl<'a> ProgramIndexResolver<'a> {
    #[inline]
    fn new(program_max_rps: &'a BTreeMap<String, f64>, default_rps: f64, win_secs: f64) -> Self {
        Self {
            last: ("", u32::MAX),
            cache: [("", u32::MAX); 128],
            map: None,
            program_max_rps,
            default_rps,
            win_secs,
        }
    }

    #[inline]
    fn resolve(
        &mut self,
        pid_str: &'a str,
        prog_caps: &mut Vec<f64>,
        prog_used: &mut Vec<f64>,
        prog_min_net_delta: &mut Vec<f64>,
        prog_min_net_exp: &mut Vec<f64>,
        prog_min_net_exploit: &mut Vec<f64>,
    ) -> usize {
        if self.last.1 != u32::MAX && self.last.0 == pid_str {
            return self.last.1 as usize;
        }
        let slot = (fnv1a_64(pid_str.as_bytes()) as usize) & 127;
        let (cached_s, cached_id) = self.cache[slot];
        if cached_id != u32::MAX && cached_s == pid_str {
            self.last = (pid_str, cached_id);
            return cached_id as usize;
        }
        if cached_id == u32::MAX && self.map.is_none() {
            let id = prog_caps.len() as u32;
            let rps = match self.program_max_rps.get(pid_str).copied() {
                Some(v) if v.is_finite() => v.clamp(0.0, 10_000.0),
                _ => self.default_rps,
            };
            prog_caps.push(rps * self.win_secs);
            prog_used.push(0.0);
            prog_min_net_delta.push(f64::INFINITY);
            prog_min_net_exp.push(f64::INFINITY);
            prog_min_net_exploit.push(f64::INFINITY);
            self.cache[slot] = (pid_str, id);
            self.last = (pid_str, id);
            return id as usize;
        }

        let map = self.map.get_or_insert_with(|| {
            let mut m = HashMap::with_capacity(prog_caps.len().saturating_mul(2).max(32));
            for &(s, id) in &self.cache {
                if id != u32::MAX {
                    m.insert(s, id);
                }
            }
            m
        });
        let id = if let Some(&existing) = map.get(pid_str) {
            existing
        } else {
            let new_id = prog_caps.len() as u32;
            let rps = match self.program_max_rps.get(pid_str).copied() {
                Some(v) if v.is_finite() => v.clamp(0.0, 10_000.0),
                _ => self.default_rps,
            };
            prog_caps.push(rps * self.win_secs);
            prog_used.push(0.0);
            prog_min_net_delta.push(f64::INFINITY);
            prog_min_net_exp.push(f64::INFINITY);
            prog_min_net_exploit.push(f64::INFINITY);
            map.insert(pid_str, new_id);
            new_id
        };
        self.cache[slot] = (pid_str, id);
        self.last = (pid_str, id);
        id as usize
    }
}

/// Online Primal-Dual Lagrangian Multidimensional Knapsack Scheduler.
#[derive(Debug, Clone)]
pub struct LagrangianKnapsackScheduler {
    config: KnapsackConfig,
    /// Normalized dual shadow prices `[cpu, net, ram, ai]`, strictly positive.
    lambdas: [f64; 4],
    /// Reusable per-tick flat scratch buffers.
    scratch: SchedulerScratch,
}

impl Default for LagrangianKnapsackScheduler {
    fn default() -> Self {
        Self::new(KnapsackConfig::default())
    }
}

impl LagrangianKnapsackScheduler {
    /// Constructs a new scheduler with explicit [`KnapsackConfig`].
    #[must_use]
    pub fn new(config: KnapsackConfig) -> Self {
        Self {
            config,
            lambdas: [1.0, 1.0, 1.0, 1.0],
            scratch: SchedulerScratch::default(),
        }
    }

    /// Returns the current normalized dual shadow prices `[cpu, net, ram, ai]`.
    #[must_use]
    pub const fn dual_prices(&self) -> [f64; 4] {
        self.lambdas
    }

    /// Schedules a feasible subset of `candidates` within `caps` and `program_max_rps`.
    ///
    /// Uses single-pass fused pool construction, lazy stack-cached program indexing, reusable
    /// scratch buffers, and exact chunked `select_nth_unstable_by` partial top-K partitioning
    /// (with adaptive geometric spillover fallback) so 10,000+ candidates execute in
    /// sub-millisecond wall-clock time while producing the exact same optimal greedy order as
    /// a full sort.
    pub fn schedule(
        &mut self,
        caps: &WindowResourceCaps,
        program_max_rps: &BTreeMap<String, f64>,
        candidates: &[CandidateJob],
    ) -> ScheduledBatch {
        let cap_vec = [
            sanitize_nonneg(caps.cpu_pod_secs, 0.0).min(1e12),
            sanitize_nonneg(caps.net_requests, 0.0).min(1e12),
            sanitize_nonneg(caps.ram_mib, 0.0).min(1e12),
            sanitize_nonneg(caps.ai_units, 0.0).min(1e12),
        ];
        let win_secs = sanitize_range(caps.window_secs, 0.0, 86_400.0, 30.0);

        let n = candidates.len();
        if n == 0 || win_secs <= 0.0 || cap_vec.iter().all(|&c| c <= 0.0) {
            return ScheduledBatch {
                admitted: Vec::new(),
                cpu_used: 0.0,
                net_used: 0.0,
                ram_used: 0.0,
                ai_used: 0.0,
                total_expected_reward: 0.0,
                marginal_shadow_price_usd_per_ps: 0.0,
                slice_counts: [0; 3],
            };
        }

        let default_rps = if self.config.default_program_max_rps.is_finite() {
            self.config.default_program_max_rps.clamp(0.0, 10_000.0)
        } else {
            5.0
        };

        let scratch = &mut self.scratch;
        scratch.job_prog.clear();
        scratch.prog_caps.clear();
        scratch.prog_used.clear();
        scratch.prog_min_net_delta.clear();
        scratch.prog_min_net_exp.clear();
        scratch.prog_min_net_exploit.clear();
        scratch.prog_saturated.clear();
        scratch.selected.clear();
        scratch.selected.resize(n, false);
        scratch.delta_pool.clear();
        scratch.exp_pool.clear();
        scratch.exploit_pool.clear();

        if scratch.job_prog.capacity() < n {
            scratch.job_prog.reserve(n);
        }
        if scratch.exploit_pool.capacity() < n {
            scratch.exploit_pool.reserve(n);
        }
        if scratch.exp_pool.capacity() < n {
            scratch.exp_pool.reserve(n);
        }

        // Sanitized dual prices & inverse capacity weights (0.0 on zero-cap dimensions).
        for lam_slot in &mut self.lambdas {
            *lam_slot = sanitize_range(*lam_slot, 0.05, 50.0, 1.0);
        }
        let lam = self.lambdas;
        let inv_cap = [
            if cap_vec[0] > 0.0 {
                lam[0] / cap_vec[0]
            } else {
                0.0
            },
            if cap_vec[1] > 0.0 {
                lam[1] / cap_vec[1]
            } else {
                0.0
            },
            if cap_vec[2] > 0.0 {
                lam[2] / cap_vec[2]
            } else {
                0.0
            },
            if cap_vec[3] > 0.0 {
                lam[3] / cap_vec[3]
            } else {
                0.0
            },
        ];

        let delta_frac = sanitize_range(self.config.delta_reserve_fraction, 0.0, 0.50, 0.20);
        let exp_frac = sanitize_range(self.config.exploration_reserve_fraction, 0.0, 0.40, 0.10);
        let delta_thresh = sanitize_range(self.config.delta_fast_lane_threshold, 1.0, 21.0, 2.0);

        let mut delta_min_d = [f64::INFINITY; 4];
        let mut exp_min_d = [f64::INFINITY; 4];
        let mut exploit_min_d = [f64::INFINITY; 4];
        let mut prog_resolver = ProgramIndexResolver::new(program_max_rps, default_rps, win_secs);

        // Single fused O(N) pass over candidates: dense-index `program_id -> usize` once,
        // compute 1 hardware division per job, and track per-program minimum net demand per pool.
        for (idx, job) in candidates.iter().enumerate() {
            let pid = prog_resolver.resolve(
                job.program_id.as_str(),
                &mut scratch.prog_caps,
                &mut scratch.prog_used,
                &mut scratch.prog_min_net_delta,
                &mut scratch.prog_min_net_exp,
                &mut scratch.prog_min_net_exploit,
            );
            scratch.job_prog.push(pid as u32);

            let d = job_demands(job);
            let w = (d[0] * inv_cap[0] + d[1] * inv_cap[1] + d[2] * inv_cap[2] + d[3] * inv_cap[3])
                .max(1e-9);
            let inv_w = 1.0 / w;
            let rew = job.expected_reward();

            if delta_frac > 0.0 {
                let m_delta = sanitize_range(job.m_delta, 1.0, 21.0, 1.0);
                if m_delta >= delta_thresh {
                    let score = sanitize_range((rew + 1e-6 * m_delta) * inv_w, 0.0, 1e18, 0.0);
                    scratch.delta_pool.push((idx, score));
                    update_min_4(&mut delta_min_d, &d);
                    if d[1] < scratch.prog_min_net_delta[pid] {
                        scratch.prog_min_net_delta[pid] = d[1];
                    }
                }
            }
            if exp_frac > 0.0 {
                let sigma = sanitize_range(job.exploration_uncertainty, 0.0, 1e6, 0.0);
                if sigma > 0.0 {
                    let score = sanitize_range(sigma * inv_w, 0.0, 1e18, 0.0);
                    scratch.exp_pool.push((idx, score));
                    update_min_4(&mut exp_min_d, &d);
                    if d[1] < scratch.prog_min_net_exp[pid] {
                        scratch.prog_min_net_exp[pid] = d[1];
                    }
                }
            }
            if rew > 0.0 {
                let score = sanitize_range(rew * inv_w, 0.0, 1e18, 0.0);
                scratch.exploit_pool.push((idx, score));
                update_min_4(&mut exploit_min_d, &d);
                if d[1] < scratch.prog_min_net_exploit[pid] {
                    scratch.prog_min_net_exploit[pid] = d[1];
                }
            }
        }

        let num_progs = scratch.prog_caps.len();
        scratch.prog_saturated.resize(num_progs, false);

        let delta_lim = [
            cap_vec[0] * delta_frac,
            cap_vec[1] * delta_frac,
            cap_vec[2] * delta_frac,
            cap_vec[3] * delta_frac,
        ];
        let exp_lim = [
            cap_vec[0] * exp_frac,
            cap_vec[1] * exp_frac,
            cap_vec[2] * exp_frac,
            cap_vec[3] * exp_frac,
        ];

        let mut total_used = [0.0_f64; 4];
        let mut admitted: Vec<ScheduledItem> = Vec::new();
        let mut total_reward = 0.0_f64;
        let mut slice_counts = [0_usize; 3];

        // --- Pass 1: 20% Delta Fast-Lane (exact chunked partial top-K + O(1) program-cap skip) ---
        if !scratch.delta_pool.is_empty() {
            let mut active_progs = init_pool_program_saturation(
                &scratch.prog_used,
                &scratch.prog_caps,
                &scratch.prog_min_net_delta,
                &mut scratch.prog_saturated,
            );
            if active_progs > 0 {
                let mut delta_used = [0.0_f64; 4];
                let job_prog = &scratch.job_prog;
                let prog_caps = &scratch.prog_caps;
                let prog_used = &mut scratch.prog_used;
                let prog_min_net = &scratch.prog_min_net_delta;
                let prog_sat = &mut scratch.prog_saturated;
                let selected = &mut scratch.selected;
                process_pool_partial_topk(&mut scratch.delta_pool, 64, |idx, score| {
                    let pid = job_prog[idx] as usize;
                    if !prog_sat[pid] {
                        let job = &candidates[idx];
                        let d = job_demands(job);
                        if fits_4(&delta_used, &d, &delta_lim)
                            && fits_4(&total_used, &d, &cap_vec)
                            && fits_prog(prog_used[pid], d[1], prog_caps[pid])
                        {
                            add_4(&mut delta_used, &d);
                            add_4(&mut total_used, &d);
                            prog_used[pid] += d[1];
                            if !fits_prog(prog_used[pid], prog_min_net[pid], prog_caps[pid]) {
                                prog_sat[pid] = true;
                                active_progs = active_progs.saturating_sub(1);
                            }
                            selected[idx] = true;
                            total_reward += job.expected_reward();
                            slice_counts[0] += 1;
                            admitted.push(ScheduledItem {
                                candidate_index: idx,
                                job_id: job.job_id.clone(),
                                slice: AllocationSlice::DeltaFastLane,
                                knapsack_score: score,
                            });
                        }
                    }
                    active_progs > 0
                        && !is_saturated_4(&delta_used, &delta_min_d, &delta_lim)
                        && !is_saturated_4(&total_used, &delta_min_d, &cap_vec)
                });
            }
        }

        // --- Pass 2: 10% Exploration Floor (exact chunked partial top-K + O(1) program-cap skip) ---
        if !scratch.exp_pool.is_empty() {
            let mut active_progs = init_pool_program_saturation(
                &scratch.prog_used,
                &scratch.prog_caps,
                &scratch.prog_min_net_exp,
                &mut scratch.prog_saturated,
            );
            if active_progs > 0 {
                let mut exp_used = [0.0_f64; 4];
                let job_prog = &scratch.job_prog;
                let prog_caps = &scratch.prog_caps;
                let prog_used = &mut scratch.prog_used;
                let prog_min_net = &scratch.prog_min_net_exp;
                let prog_sat = &mut scratch.prog_saturated;
                let selected = &mut scratch.selected;
                process_pool_partial_topk(&mut scratch.exp_pool, 64, |idx, score| {
                    if !selected[idx] {
                        let pid = job_prog[idx] as usize;
                        if !prog_sat[pid] {
                            let job = &candidates[idx];
                            let d = job_demands(job);
                            if fits_4(&exp_used, &d, &exp_lim)
                                && fits_4(&total_used, &d, &cap_vec)
                                && fits_prog(prog_used[pid], d[1], prog_caps[pid])
                            {
                                add_4(&mut exp_used, &d);
                                add_4(&mut total_used, &d);
                                prog_used[pid] += d[1];
                                if !fits_prog(prog_used[pid], prog_min_net[pid], prog_caps[pid]) {
                                    prog_sat[pid] = true;
                                    active_progs = active_progs.saturating_sub(1);
                                }
                                selected[idx] = true;
                                total_reward += job.expected_reward();
                                slice_counts[1] += 1;
                                admitted.push(ScheduledItem {
                                    candidate_index: idx,
                                    job_id: job.job_id.clone(),
                                    slice: AllocationSlice::ExplorationFloor,
                                    knapsack_score: score,
                                });
                            }
                        }
                    }
                    active_progs > 0
                        && !is_saturated_4(&exp_used, &exp_min_d, &exp_lim)
                        && !is_saturated_4(&total_used, &exp_min_d, &cap_vec)
                });
            }
        }

        // --- Pass 3: 70% EV Exploitation (+ unused reservation spillover + O(1) program-cap skip) ---
        let mut best_rejected_u: Option<f64> = None;
        if !scratch.exploit_pool.is_empty() {
            let mut active_progs = init_pool_program_saturation(
                &scratch.prog_used,
                &scratch.prog_caps,
                &scratch.prog_min_net_exploit,
                &mut scratch.prog_saturated,
            );
            if active_progs > 0 {
                let job_prog = &scratch.job_prog;
                let prog_caps = &scratch.prog_caps;
                let prog_used = &mut scratch.prog_used;
                let prog_min_net = &scratch.prog_min_net_exploit;
                let prog_sat = &mut scratch.prog_saturated;
                let selected = &mut scratch.selected;
                process_pool_partial_topk(&mut scratch.exploit_pool, 256, |idx, score| {
                    if !selected[idx] {
                        let pid = job_prog[idx] as usize;
                        if !prog_sat[pid] {
                            let job = &candidates[idx];
                            let d = job_demands(job);
                            let prog_fits = fits_prog(prog_used[pid], d[1], prog_caps[pid]);
                            let pod_fits = fits_4(&total_used, &d, &cap_vec);
                            if pod_fits && prog_fits {
                                add_4(&mut total_used, &d);
                                prog_used[pid] += d[1];
                                if !fits_prog(prog_used[pid], prog_min_net[pid], prog_caps[pid]) {
                                    prog_sat[pid] = true;
                                    active_progs = active_progs.saturating_sub(1);
                                }
                                selected[idx] = true;
                                total_reward += job.expected_reward();
                                slice_counts[2] += 1;
                                admitted.push(ScheduledItem {
                                    candidate_index: idx,
                                    job_id: job.job_id.clone(),
                                    slice: AllocationSlice::EvExploitation,
                                    knapsack_score: score,
                                });
                            } else if prog_fits && !pod_fits && best_rejected_u.is_none() {
                                // Only global pod-capacity rejection sets the pod shadow price
                                // (Lagrangian complementary slackness; per-program RPS caps do not).
                                best_rejected_u =
                                    Some(sanitize_range(job.utility_per_pod_sec, 0.0, 1e9, 0.0));
                            }
                        }
                    }

                    active_progs > 0
                        && !(best_rejected_u.is_some()
                            && is_saturated_4(&total_used, &exploit_min_d, &cap_vec))
                });
            }
        }

        // Exact Lagrangian complementary slackness: 0.0 when no eligible job was blocked by
        // global pod capacity.
        let marginal_shadow_price_usd_per_ps = best_rejected_u.unwrap_or(0.0);

        // Multiplicative-weights dual shadow price update (NaN-safe).
        let eta = sanitize_range(self.config.dual_step_eta, 0.0, 1.0, 0.15);
        let target = sanitize_range(self.config.target_utilization, 0.1, 0.99, 0.85);
        for m in 0..4 {
            if cap_vec[m] > 0.0 {
                let util = (total_used[m] / cap_vec[m]).clamp(0.0, 2.0);
                let next_lam = self.lambdas[m] * (eta * (util - target)).exp();
                self.lambdas[m] = sanitize_range(next_lam, 0.05, 50.0, 1.0);
            }
        }

        ScheduledBatch {
            admitted,
            cpu_used: total_used[0],
            net_used: total_used[1],
            ram_used: total_used[2],
            ai_used: total_used[3],
            total_expected_reward: sanitize_nonneg(total_reward, 0.0),
            marginal_shadow_price_usd_per_ps,
            slice_counts,
        }
    }
}

#[inline]
fn job_demands(job: &CandidateJob) -> [f64; 4] {
    [
        sanitize_nonneg(job.cpu_cost, 0.0).min(1e12),
        sanitize_nonneg(job.net_requests, 0.0).min(1e12),
        sanitize_nonneg(job.ram_mib, 0.0).min(1e12),
        sanitize_nonneg(job.ai_cost, 0.0).min(1e12),
    ]
}

#[inline]
fn cmp_pool_entry(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

/// Visits `pool` in exact descending `(score, -candidate_index)` order using chunked
/// `select_nth_unstable_by` partial partitioning with geometric spillover doubling.
///
/// Stops immediately once `visit(idx, score)` returns `false`, guaranteeing bit-for-bit
/// identical results to sorting the entire slice while doing `O(N + K log K)` work when
/// only `K << N` top candidates are needed to saturate capacity.
fn process_pool_partial_topk<F>(pool: &mut [(usize, f64)], initial_chunk: usize, mut visit: F)
where
    F: FnMut(usize, f64) -> bool,
{
    let total = pool.len();
    let mut offset = 0_usize;
    let mut chunk = initial_chunk.max(16);

    while offset < total {
        let remaining = &mut pool[offset..];
        let take = chunk.min(remaining.len());
        if take < remaining.len() {
            remaining.select_nth_unstable_by(take, cmp_pool_entry);
        }
        let head = &mut remaining[..take];
        head.sort_unstable_by(cmp_pool_entry);

        for &(idx, score) in head.iter() {
            if !visit(idx, score) {
                return;
            }
        }

        offset += take;
        chunk = chunk.saturating_mul(2);
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn fits_dim(used: f64, demand: f64, limit: f64) -> bool {
    if limit <= 0.0 {
        demand <= 0.0
    } else {
        used + demand <= limit + 1e-9
    }
}

#[inline]
fn fits_4(used: &[f64; 4], demand: &[f64; 4], limit: &[f64; 4]) -> bool {
    fits_dim(used[0], demand[0], limit[0])
        && fits_dim(used[1], demand[1], limit[1])
        && fits_dim(used[2], demand[2], limit[2])
        && fits_dim(used[3], demand[3], limit[3])
}

#[inline]
fn fits_prog(used: f64, demand_net: f64, prog_cap: f64) -> bool {
    fits_dim(used, demand_net, prog_cap)
}

/// Initializes `prog_saturated` for one scheduling pool, returning the count of unsaturated
/// programs that have at least one eligible job in the pool.
#[inline]
fn init_pool_program_saturation(
    prog_used: &[f64],
    prog_caps: &[f64],
    pool_min_net: &[f64],
    prog_saturated: &mut [bool],
) -> usize {
    let mut active = 0_usize;
    for i in 0..prog_saturated.len() {
        let min_net = pool_min_net[i];
        let sat = !min_net.is_finite() || !fits_prog(prog_used[i], min_net, prog_caps[i]);
        prog_saturated[i] = sat;
        if !sat {
            active += 1;
        }
    }
    active
}

#[inline]
fn update_min_4(min_d: &mut [f64; 4], d: &[f64; 4]) {
    if d[0] < min_d[0] {
        min_d[0] = d[0];
    }
    if d[1] < min_d[1] {
        min_d[1] = d[1];
    }
    if d[2] < min_d[2] {
        min_d[2] = d[2];
    }
    if d[3] < min_d[3] {
        min_d[3] = d[3];
    }
}

#[inline]
fn is_saturated_4(used: &[f64; 4], min_d: &[f64; 4], limit: &[f64; 4]) -> bool {
    !fits_4(used, min_d, limit)
}

#[inline]
fn add_4(used: &mut [f64; 4], demand: &[f64; 4]) {
    used[0] += demand[0];
    used[1] += demand[1];
    used[2] += demand[2];
    used[3] += demand[3];
}

#[cfg(test)]
mod tests {
    use super::*;
    use lodestone_core::PodProfile;
    use proptest::prelude::*;
    use std::time::Instant;

    fn mk_job(
        id: usize,
        prog: &str,
        u: f64,
        m_delta: f64,
        sigma: f64,
        demands: [f64; 4],
    ) -> CandidateJob {
        CandidateJob {
            job_id: format!("job_{id}"),
            program_id: prog.into(),
            asset_id: format!("a{id}.example.com"),
            stage: Stage::TargetedDetection,
            utility_per_pod_sec: u,
            estimated_cost_pod_sec: 1.0,
            m_delta,
            exploration_uncertainty: sigma,
            cpu_cost: demands[0],
            net_requests: demands[1],
            ram_mib: demands[2],
            ai_cost: demands[3],
        }
    }

    #[test]
    fn enforces_20_10_70_reservations_and_program_rps_caps() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 100.0,
            net_requests: 100.0,
            ram_mib: 1000.0,
            ai_units: 100.0,
        };
        let mut rps = BTreeMap::new();
        rps.insert("h1:strict".into(), 1.0); // max 10 requests in 10s window
        rps.insert("h1:open".into(), 20.0);

        let mut jobs = Vec::new();
        // 5 fresh delta jobs (each 10 CPU / 10 net) -> 20% cap = 20 => admits 2 in DeltaFastLane
        for i in 0..5 {
            jobs.push(mk_job(i, "h1:open", 5.0, 3.5, 0.1, [10.0, 10.0, 50.0, 5.0]));
        }
        // 5 high-uncertainty exploration jobs (each 5 CPU / 5 net) -> 10% cap = 10 => admits 2 in ExplorationFloor
        for i in 5..10 {
            jobs.push(mk_job(i, "h1:open", 1.0, 1.0, 2.5, [5.0, 5.0, 20.0, 2.0]));
        }
        // 5 high-EV jobs on strict program (each 10 net) -> RPS cap allows at most 1!
        for i in 10..15 {
            jobs.push(mk_job(
                i,
                "h1:strict",
                500.0,
                1.0,
                0.0,
                [5.0, 10.0, 50.0, 2.0],
            ));
        }
        // 10 medium-EV exploitation jobs on open program
        for i in 15..25 {
            jobs.push(mk_job(
                i,
                "h1:open",
                40.0,
                1.0,
                0.0,
                [10.0, 10.0, 50.0, 5.0],
            ));
        }

        let batch = sched.schedule(&caps, &rps, &jobs);
        assert_eq!(batch.slice_counts[0], 2, "20% delta slice admits 2 jobs");
        assert_eq!(
            batch.slice_counts[1], 2,
            "10% exploration slice admits 2 jobs"
        );
        assert!(
            batch.slice_counts[2] >= 1,
            "70% exploitation slice admits jobs"
        );

        // Verify strict global conservation across all 4 dimensions
        assert!(batch.cpu_used <= caps.cpu_pod_secs + 1e-9);
        assert!(batch.net_used <= caps.net_requests + 1e-9);
        assert!(batch.ram_used <= caps.ram_mib + 1e-9);
        assert!(batch.ai_used <= caps.ai_units + 1e-9);

        // Verify strict per-program RPS compliance (`h1:strict` <= 10 net requests)
        let strict_net: f64 = batch
            .admitted
            .iter()
            .filter(|it| jobs[it.candidate_index].program_id == "h1:strict")
            .map(|it| jobs[it.candidate_index].net_requests)
            .sum();
        assert!(
            strict_net <= 10.0 + 1e-9,
            "strict program exceeded RPS cap: {strict_net}"
        );
        assert!(batch.marginal_shadow_price_usd_per_ps > 0.0);
    }

    #[test]
    fn schedules_10k_candidates_rapidly_without_budget_violation() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let budget = PodProfile::Standard4Gb.budget();
        let caps = WindowResourceCaps::from_pod_budget(&budget, 30.0);

        let mut rps = BTreeMap::new();
        for p in 0..20 {
            rps.insert(format!("h1:prog_{p}"), 5.0);
        }

        let mut jobs = Vec::with_capacity(10_000);
        for i in 0..10_000 {
            let p = format!("h1:prog_{}", i % 20);
            let m_delta = if i % 25 == 0 { 3.2 } else { 1.0 };
            let sigma = if i % 17 == 0 { 1.8 } else { 0.2 };
            let u = 1.0 + ((i * 37) % 100) as f64;
            jobs.push(mk_job(i, &p, u, m_delta, sigma, [0.5, 4.0, 24.0, 0.5]));
        }

        let t0 = Instant::now();
        let batch = sched.schedule(&caps, &rps, &jobs);
        let elapsed = t0.elapsed();
        let t1 = Instant::now();
        let _batch_warm = sched.schedule(&caps, &rps, &jobs);
        let elapsed_warm = t1.elapsed();
        eprintln!(
            "[knapsack_10k] cold={:.3}ms warm={:.3}ms admitted={}",
            elapsed.as_secs_f64() * 1000.0,
            elapsed_warm.as_secs_f64() * 1000.0,
            batch.admitted.len()
        );

        assert!(!batch.admitted.is_empty());
        assert!(batch.cpu_used <= caps.cpu_pod_secs + 1e-9);
        assert!(batch.net_used <= caps.net_requests + 1e-9);
        assert!(batch.ram_used <= caps.ram_mib + 1e-9);
        assert!(batch.ai_used <= caps.ai_units + 1e-9);
        assert!(batch.slice_counts[0] > 0, "delta fast lane must admit jobs");
        assert!(
            batch.slice_counts[1] > 0,
            "exploration floor must admit jobs"
        );
        assert!(batch.slice_counts[2] > 0, "exploitation must admit jobs");
        assert!(
            elapsed.as_millis() < 250,
            "10k knapsack scheduling unexpectedly slow: {:?}",
            elapsed
        );
    }

    #[test]
    fn empty_candidates_zero_budget_and_zero_max_rps_strict_enforcement() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let caps = WindowResourceCaps {
            window_secs: 30.0,
            cpu_pod_secs: 100.0,
            net_requests: 100.0,
            ram_mib: 512.0,
            ai_units: 50.0,
        };
        let mut rps = BTreeMap::new();
        rps.insert("h1:paused".into(), 0.0);
        rps.insert("h1:active".into(), 2.0);

        // 1. Empty candidates
        let empty = sched.schedule(&caps, &rps, &[]);
        assert!(empty.admitted.is_empty());
        assert_eq!(empty.marginal_shadow_price_usd_per_ps, 0.0);

        // 2. All-zero budget admits ZERO jobs, even zero-cost / tiny-cost jobs
        let zero_caps = WindowResourceCaps {
            window_secs: 30.0,
            cpu_pod_secs: 0.0,
            net_requests: 0.0,
            ram_mib: 0.0,
            ai_units: 0.0,
        };
        let tiny_jobs = vec![
            mk_job(0, "h1:active", 500.0, 4.0, 1.0, [0.0, 0.0, 0.0, 0.0]),
            mk_job(1, "h1:active", 500.0, 4.0, 1.0, [1e-8, 1e-8, 1e-8, 1e-8]),
        ];
        let zero_batch = sched.schedule(&zero_caps, &rps, &tiny_jobs);
        assert!(
            zero_batch.admitted.is_empty(),
            "all-zero budget must admit 0 jobs, got {}",
            zero_batch.admitted.len()
        );

        // 3. Partial zero budget (ai_units == 0) admits ai_cost == 0 and rejects ai_cost > 0
        let no_ai_caps = WindowResourceCaps {
            ai_units: 0.0,
            ..caps
        };
        let ai_jobs = vec![
            mk_job(0, "h1:active", 100.0, 1.0, 0.0, [1.0, 1.0, 10.0, 0.5]),
            mk_job(1, "h1:active", 50.0, 1.0, 0.0, [1.0, 1.0, 10.0, 0.0]),
        ];
        let no_ai_batch = sched.schedule(&no_ai_caps, &rps, &ai_jobs);
        assert_eq!(no_ai_batch.admitted.len(), 1);
        assert_eq!(no_ai_batch.admitted[0].candidate_index, 1);

        // 4. max_rps == 0.0 strictly blocks any job with net_requests > 0.0
        let rps_jobs = vec![
            mk_job(0, "h1:paused", 9_999.0, 5.0, 3.0, [1.0, 2.5, 10.0, 0.0]),
            mk_job(1, "h1:paused", 9_999.0, 5.0, 3.0, [1.0, 1e-6, 10.0, 0.0]),
            mk_job(2, "h1:active", 10.0, 1.0, 0.0, [1.0, 2.5, 10.0, 0.0]),
        ];
        let rps_batch = sched.schedule(&caps, &rps, &rps_jobs);
        assert_eq!(rps_batch.admitted.len(), 1);
        assert_eq!(rps_batch.admitted[0].candidate_index, 2);
    }

    #[test]
    fn marginal_shadow_price_obeys_complementary_slackness() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let idle_caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 1_000.0,
            net_requests: 1_000.0,
            ram_mib: 4_000.0,
            ai_units: 1_000.0,
        };
        let mut rps = BTreeMap::new();
        rps.insert("h1:strict".into(), 1.0); // 10 reqs / 10s window
        rps.insert("h1:open".into(), 50.0);

        // Case A: 99%-idle pod where h1:strict hits its per-program RPS cap on a $500/ps job.
        // Global pod shadow price MUST be 0.0 (NOT $500/ps!).
        let jobs_rps_only = vec![
            mk_job(0, "h1:strict", 500.0, 1.0, 0.0, [1.0, 10.0, 10.0, 0.0]),
            mk_job(1, "h1:strict", 500.0, 1.0, 0.0, [1.0, 10.0, 10.0, 0.0]),
            mk_job(2, "h1:open", 20.0, 1.0, 0.0, [1.0, 1.0, 10.0, 0.0]),
        ];
        let batch_idle = sched.schedule(&idle_caps, &rps, &jobs_rps_only);
        assert_eq!(batch_idle.admitted.len(), 2);
        assert_eq!(
            batch_idle.marginal_shadow_price_usd_per_ps, 0.0,
            "per-program RPS rejection on an idle pod must not poison global pod shadow price"
        );

        // Case B: All jobs fit with massive pod slack -> shadow price MUST be 0.0
        let batch_slack = sched.schedule(&idle_caps, &rps, &[jobs_rps_only[2].clone()]);
        assert_eq!(batch_slack.admitted.len(), 1);
        assert_eq!(batch_slack.marginal_shadow_price_usd_per_ps, 0.0);

        // Case C: Global pod CPU cap binds -> shadow price equals utility of best pod-rejected job
        let tight_caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 10.0,
            net_requests: 1_000.0,
            ram_mib: 4_000.0,
            ai_units: 1_000.0,
        };
        let jobs_bound = vec![
            mk_job(0, "h1:open", 120.0, 1.0, 0.0, [10.0, 1.0, 10.0, 0.0]),
            mk_job(1, "h1:open", 75.0, 1.0, 0.0, [10.0, 1.0, 10.0, 0.0]),
            mk_job(2, "h1:open", 25.0, 1.0, 0.0, [10.0, 1.0, 10.0, 0.0]),
        ];
        let batch_bound = sched.schedule(&tight_caps, &rps, &jobs_bound);
        assert_eq!(batch_bound.admitted.len(), 1);
        assert!((batch_bound.marginal_shadow_price_usd_per_ps - 75.0).abs() < 1e-9);
    }

    #[test]
    fn non_finite_inputs_infinite_mdelta_and_100_tick_dual_price_stability() {
        // NaN config + +Inf m_delta + f64::MAX reward overflow guard
        let nan_cfg = KnapsackConfig {
            delta_reserve_fraction: f64::NAN,
            exploration_reserve_fraction: f64::NAN,
            delta_fast_lane_threshold: f64::NAN,
            dual_step_eta: f64::NAN,
            target_utilization: f64::NAN,
            default_program_max_rps: f64::NAN,
        };
        let mut nan_sched = LagrangianKnapsackScheduler::new(nan_cfg);
        let caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 50.0,
            net_requests: 50.0,
            ram_mib: 500.0,
            ai_units: 50.0,
        };
        let mut giant = mk_job(
            0,
            "h1:giant",
            f64::MAX,
            f64::INFINITY,
            f64::INFINITY,
            [5.0, 5.0, 50.0, 5.0],
        );
        giant.estimated_cost_pod_sec = f64::MAX;
        assert!(giant.expected_reward().is_finite());

        let batch = nan_sched.schedule(&caps, &BTreeMap::new(), &[giant]);
        assert!(batch.total_expected_reward.is_finite());
        for it in &batch.admitted {
            assert!(it.knapsack_score.is_finite());
            // +Inf m_delta must NOT sneak into DeltaFastLane
            assert_ne!(it.slice, AllocationSlice::DeltaFastLane);
        }
        assert!(nan_sched
            .dual_prices()
            .iter()
            .all(|v| v.is_finite() && (0.05..=50.0).contains(v)));

        // 100 ticks overloaded + 100 ticks idle -> dual prices move monotonically and stay in [0.05, 50.0]
        let mut sched = LagrangianKnapsackScheduler::default();
        let initial = sched.dual_prices();
        assert_eq!(initial, [1.0, 1.0, 1.0, 1.0]);

        let heavy_jobs: Vec<CandidateJob> = (0..50)
            .map(|i| mk_job(i, "h1:heavy", 50.0, 1.0, 0.5, [10.0, 10.0, 100.0, 10.0]))
            .collect();
        let mut rps = BTreeMap::new();
        rps.insert("h1:heavy".into(), 100.0);

        for _ in 0..100 {
            let _ = sched.schedule(&caps, &rps, &heavy_jobs);
            let p = sched.dual_prices();
            assert!(p.iter().all(|v| v.is_finite() && (0.05..=50.0).contains(v)));
        }
        let overloaded = sched.dual_prices();
        assert!(overloaded.iter().all(|&v| v > 1.0));

        // 100 idle ticks (1 tiny job) decay dual prices toward 0.05 floor
        let tiny_job = vec![mk_job(
            0,
            "h1:heavy",
            1.0,
            1.0,
            0.0,
            [0.01, 0.01, 0.1, 0.01],
        )];
        for _ in 0..100 {
            let _ = sched.schedule(&caps, &rps, &tiny_job);
            let p = sched.dual_prices();
            assert!(p.iter().all(|v| v.is_finite() && (0.05..=50.0).contains(v)));
        }
        let cooled = sched.dual_prices();
        assert!(cooled.iter().all(|&v| v < 0.2));
    }

    #[test]
    fn partial_topk_with_adaptive_spillover_matches_exact_full_sort_and_many_programs() {
        // 200 distinct programs force cache collisions -> lazy HashMap fallback, and
        // tight per-program RPS caps force multi-chunk adaptive spillover past initial chunks!
        let mut sched = LagrangianKnapsackScheduler::default();
        let caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 400.0,
            net_requests: 600.0,
            ram_mib: 4_000.0,
            ai_units: 400.0,
        };
        let mut rps = BTreeMap::new();
        for p in 0..200 {
            // Very tight RPS on first 180 programs so top-K chunks reject many and must spill over!
            let cap = if p < 180 { 0.2 } else { 20.0 };
            rps.insert(format!("prog_{p}"), cap);
        }

        let mut jobs = Vec::with_capacity(2_500);
        for i in 0..2_500 {
            let p = format!("prog_{}", i % 200);
            let md = if i % 8 == 0 { 3.0 } else { 1.0 };
            let sig = if i % 5 == 0 { 1.5 } else { 0.0 };
            // Include repeated equal scores to test exact tie-breaking parity
            let u = 10.0 + ((i % 25) as f64) * 5.0;
            jobs.push(mk_job(i, &p, u, md, sig, [1.5, 2.0, 12.0, 1.0]));
        }

        // Also test Whittle urgency boosting on a specific candidate
        let boosted = jobs[0].clone().with_whittle_urgency(2.5);
        assert!((boosted.utility_per_pod_sec - jobs[0].utility_per_pod_sec * 2.5).abs() < 1e-9);

        let batch = sched.schedule(&caps, &rps, &jobs);

        // Reference full-sort check on pool ordering invariants:
        // Every slice's admitted items must be strictly non-increasing in (knapsack_score, -idx)
        for slice in [
            AllocationSlice::DeltaFastLane,
            AllocationSlice::ExplorationFloor,
            AllocationSlice::EvExploitation,
        ] {
            let items: Vec<&ScheduledItem> = batch
                .admitted
                .iter()
                .filter(|it| it.slice == slice)
                .collect();
            assert!(!items.is_empty(), "expected admissions in {slice:?}");
            for pair in items.windows(2) {
                let ord = cmp_pool_entry(
                    &(pair[0].candidate_index, pair[0].knapsack_score),
                    &(pair[1].candidate_index, pair[1].knapsack_score),
                );
                assert_ne!(
                    ord,
                    std::cmp::Ordering::Greater,
                    "out-of-order admission in {slice:?}: {:?} before {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }

        // Verify all 200 per-program RPS caps strictly respected
        for p in 0..200 {
            let pname = format!("prog_{p}");
            let used: f64 = batch
                .admitted
                .iter()
                .filter(|it| jobs[it.candidate_index].program_id == pname)
                .map(|it| jobs[it.candidate_index].net_requests)
                .sum();
            let max_allowed = rps[&pname] * caps.window_secs;
            assert!(
                used <= max_allowed + 1e-9,
                "{pname} exceeded cap: {used} > {max_allowed}"
            );
        }
        assert!(batch.cpu_used <= caps.cpu_pod_secs + 1e-9);
        assert!(batch.net_used <= caps.net_requests + 1e-9);
        assert!(batch.ram_used <= caps.ram_mib + 1e-9);
        assert!(batch.ai_used <= caps.ai_units + 1e-9);
    }

    #[test]
    fn partial_topk_is_bit_for_bit_identical_to_naive_full_sort_across_regimes() {
        /// Independent full-sort reference implementation of the 3-slice greedy knapsack.
        fn reference_full_sort_schedule(
            config: KnapsackConfig,
            lambdas: [f64; 4],
            caps: &WindowResourceCaps,
            program_max_rps: &BTreeMap<String, f64>,
            candidates: &[CandidateJob],
        ) -> (Vec<(usize, AllocationSlice)>, f64, f64) {
            let cap_vec = [
                sanitize_nonneg(caps.cpu_pod_secs, 0.0).min(1e12),
                sanitize_nonneg(caps.net_requests, 0.0).min(1e12),
                sanitize_nonneg(caps.ram_mib, 0.0).min(1e12),
                sanitize_nonneg(caps.ai_units, 0.0).min(1e12),
            ];
            let win_secs = sanitize_range(caps.window_secs, 0.0, 86_400.0, 30.0);
            let default_rps = config.default_program_max_rps.clamp(0.0, 10_000.0);
            let inv_cap = [
                if cap_vec[0] > 0.0 {
                    lambdas[0] / cap_vec[0]
                } else {
                    0.0
                },
                if cap_vec[1] > 0.0 {
                    lambdas[1] / cap_vec[1]
                } else {
                    0.0
                },
                if cap_vec[2] > 0.0 {
                    lambdas[2] / cap_vec[2]
                } else {
                    0.0
                },
                if cap_vec[3] > 0.0 {
                    lambdas[3] / cap_vec[3]
                } else {
                    0.0
                },
            ];
            let demands: Vec<[f64; 4]> = candidates
                .iter()
                .map(|j| {
                    [
                        sanitize_nonneg(j.cpu_cost, 0.0).min(1e12),
                        sanitize_nonneg(j.net_requests, 0.0).min(1e12),
                        sanitize_nonneg(j.ram_mib, 0.0).min(1e12),
                        sanitize_nonneg(j.ai_cost, 0.0).min(1e12),
                    ]
                })
                .collect();
            let denom: Vec<f64> = demands
                .iter()
                .map(|d| {
                    (d[0] * inv_cap[0] + d[1] * inv_cap[1] + d[2] * inv_cap[2] + d[3] * inv_cap[3])
                        .max(1e-9)
                })
                .collect();
            let mut prog_used: BTreeMap<&str, f64> = BTreeMap::new();
            let prog_cap = |p: &str| {
                program_max_rps
                    .get(p)
                    .copied()
                    .unwrap_or(default_rps)
                    .clamp(0.0, 10_000.0)
                    * win_secs
            };
            let delta_lim = cap_vec.map(|c| c * config.delta_reserve_fraction);
            let exp_lim = cap_vec.map(|c| c * config.exploration_reserve_fraction);

            let mut selected = vec![false; candidates.len()];
            let mut total_used = [0.0_f64; 4];
            let mut out = Vec::new();
            let mut total_rew = 0.0_f64;

            // Pass 1
            let mut p1: Vec<(usize, f64)> = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, j)| {
                    let md = sanitize_range(j.m_delta, 1.0, 21.0, 1.0);
                    (md >= config.delta_fast_lane_threshold).then_some((
                        i,
                        sanitize_range(
                            (j.expected_reward() + 1e-6 * md) / denom[i],
                            0.0,
                            1e18,
                            0.0,
                        ),
                    ))
                })
                .collect();
            p1.sort_unstable_by(cmp_pool_entry);
            let mut d_used = [0.0_f64; 4];
            for (i, _) in p1 {
                let d = demands[i];
                let p = candidates[i].program_id.as_str();
                let pu = *prog_used.get(p).unwrap_or(&0.0);
                if fits_4(&d_used, &d, &delta_lim)
                    && fits_4(&total_used, &d, &cap_vec)
                    && fits_prog(pu, d[1], prog_cap(p))
                {
                    add_4(&mut d_used, &d);
                    add_4(&mut total_used, &d);
                    *prog_used.entry(p).or_insert(0.0) += d[1];
                    selected[i] = true;
                    total_rew += candidates[i].expected_reward();
                    out.push((i, AllocationSlice::DeltaFastLane));
                }
            }

            // Pass 2
            let mut p2: Vec<(usize, f64)> = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, j)| {
                    let sig = sanitize_range(j.exploration_uncertainty, 0.0, 1e6, 0.0);
                    (!selected[i] && sig > 0.0)
                        .then_some((i, sanitize_range(sig / denom[i], 0.0, 1e18, 0.0)))
                })
                .collect();
            p2.sort_unstable_by(cmp_pool_entry);
            let mut e_used = [0.0_f64; 4];
            for (i, _) in p2 {
                let d = demands[i];
                let p = candidates[i].program_id.as_str();
                let pu = *prog_used.get(p).unwrap_or(&0.0);
                if fits_4(&e_used, &d, &exp_lim)
                    && fits_4(&total_used, &d, &cap_vec)
                    && fits_prog(pu, d[1], prog_cap(p))
                {
                    add_4(&mut e_used, &d);
                    add_4(&mut total_used, &d);
                    *prog_used.entry(p).or_insert(0.0) += d[1];
                    selected[i] = true;
                    total_rew += candidates[i].expected_reward();
                    out.push((i, AllocationSlice::ExplorationFloor));
                }
            }

            // Pass 3
            let mut p3: Vec<(usize, f64)> = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, j)| {
                    let rew = j.expected_reward();
                    (!selected[i] && rew > 0.0)
                        .then_some((i, sanitize_range(rew / denom[i], 0.0, 1e18, 0.0)))
                })
                .collect();
            p3.sort_unstable_by(cmp_pool_entry);
            let mut best_rej = None;
            for (i, _) in p3 {
                let d = demands[i];
                let p = candidates[i].program_id.as_str();
                let pu = *prog_used.get(p).unwrap_or(&0.0);
                let pf = fits_prog(pu, d[1], prog_cap(p));
                let cf = fits_4(&total_used, &d, &cap_vec);
                if pf && cf {
                    add_4(&mut total_used, &d);
                    *prog_used.entry(p).or_insert(0.0) += d[1];
                    selected[i] = true;
                    total_rew += candidates[i].expected_reward();
                    out.push((i, AllocationSlice::EvExploitation));
                } else if pf && !cf && best_rej.is_none() {
                    best_rej = Some(sanitize_range(
                        candidates[i].utility_per_pod_sec,
                        0.0,
                        1e9,
                        0.0,
                    ));
                }
            }
            (out, total_rew, best_rej.unwrap_or(0.0))
        }

        let mut rps = BTreeMap::new();
        for p in 0..12 {
            rps.insert(format!("p{p}"), if p < 4 { 0.5 } else { 8.0 });
        }
        let jobs: Vec<CandidateJob> = (0..1_200)
            .map(|i| {
                let p = format!("p{}", i % 12);
                let md = if i % 6 == 0 {
                    2.5 + (i % 4) as f64
                } else {
                    1.0
                };
                let sig = if i % 4 == 0 {
                    0.5 + (i % 5) as f64 * 0.4
                } else {
                    0.0
                };
                let u = 5.0 + ((i * 19) % 40) as f64;
                let cpu = 0.5 + (i % 7) as f64 * 0.7;
                let net = 1.0 + (i % 5) as f64 * 1.5;
                let ram = 8.0 + (i % 9) as f64 * 6.0;
                let ai = (i % 3) as f64 * 0.5;
                mk_job(i, &p, u, md, sig, [cpu, net, ram, ai])
            })
            .collect();

        for cap_scale in [0.15_f64, 1.0, 20.0] {
            let caps = WindowResourceCaps {
                window_secs: 10.0,
                cpu_pod_secs: 120.0 * cap_scale,
                net_requests: 200.0 * cap_scale,
                ram_mib: 1_500.0 * cap_scale,
                ai_units: 80.0 * cap_scale,
            };
            let mut sched = LagrangianKnapsackScheduler::default();
            let (ref_admitted, ref_rew, ref_shadow) = reference_full_sort_schedule(
                KnapsackConfig::default(),
                sched.dual_prices(),
                &caps,
                &rps,
                &jobs,
            );
            let fast = sched.schedule(&caps, &rps, &jobs);
            let fast_pairs: Vec<(usize, AllocationSlice)> = fast
                .admitted
                .iter()
                .map(|it| (it.candidate_index, it.slice))
                .collect();
            assert_eq!(
                fast_pairs, ref_admitted,
                "partial top-K differed from full sort at scale={cap_scale}"
            );
            assert!((fast.total_expected_reward - ref_rew).abs() < 1e-6);
            assert!((fast.marginal_shadow_price_usd_per_ps - ref_shadow).abs() < 1e-12);
        }
    }

    #[test]
    fn scratch_buffer_reuse_across_consecutive_10k_ticks_has_zero_state_leakage() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let budget = PodProfile::Standard4Gb.budget();
        let caps = WindowResourceCaps::from_pod_budget(&budget, 60.0);
        let mut rps = BTreeMap::new();
        for p in 0..10 {
            rps.insert(format!("prog:{p}"), 10.0);
        }
        let jobs: Vec<CandidateJob> = (0..10_000_usize)
            .map(|i| {
                mk_job(
                    i,
                    &format!("prog:{}", i % 10),
                    1.0 + ((i % 97) as f64) * 0.25,
                    if i % 10 == 0 { 3.5 } else { 1.0 },
                    ((i % 31) as f64) * 0.05,
                    [1.5, 8.0, 16.0, 0.25],
                )
            })
            .collect();

        for tick in 0..5 {
            let batch = sched.schedule(&caps, &rps, &jobs);
            assert!(!batch.admitted.is_empty(), "tick {tick} admitted nothing");
            assert!(batch.ram_used <= caps.ram_mib + 1e-9);
            assert!(batch.net_used <= caps.net_requests + 1e-9);
            assert!(batch.cpu_used <= caps.cpu_pod_secs + 1e-9);
            assert!(batch.ai_used <= caps.ai_units + 1e-9);
        }
    }

    proptest! {
        #[test]
        fn prop_knapsack_never_exceeds_pod_or_program_budgets(
            raw_jobs in prop::collection::vec(
                (0_usize..4, 0.0_f64..100.0, 1.0_f64..6.0, 0.0_f64..3.0, 0.1_f64..20.0, 0.1_f64..25.0, 1.0_f64..150.0, 0.0_f64..15.0),
                0..60
            )
        ) {
            let mut sched = LagrangianKnapsackScheduler::default();
            let caps = WindowResourceCaps {
                window_secs: 10.0,
                cpu_pod_secs: 80.0,
                net_requests: 100.0,
                ram_mib: 600.0,
                ai_units: 60.0,
            };
            let mut rps = BTreeMap::new();
            for p in 0..4 {
                rps.insert(format!("p{p}"), 3.0); // max 30 req per program in 10s
            }
            let jobs: Vec<CandidateJob> = raw_jobs
                .into_iter()
                .enumerate()
                .map(|(i, (p, u, md, sig, cpu, net, ram, ai))| {
                    mk_job(i, &format!("p{p}"), u, md, sig, [cpu, net, ram, ai])
                })
                .collect();
            let batch = sched.schedule(&caps, &rps, &jobs);
            prop_assert!(batch.cpu_used <= caps.cpu_pod_secs + 1e-6);
            prop_assert!(batch.net_used <= caps.net_requests + 1e-6);
            prop_assert!(batch.ram_used <= caps.ram_mib + 1e-6);
            prop_assert!(batch.ai_used <= caps.ai_units + 1e-6);
            for p in 0..4 {
                let pname = format!("p{p}");
                let used: f64 = batch
                    .admitted
                    .iter()
                    .filter(|it| jobs[it.candidate_index].program_id == pname)
                    .map(|it| jobs[it.candidate_index].net_requests)
                    .sum();
                prop_assert!(used <= 30.0 + 1e-6);
            }
        }
    }

    #[test]
    fn tight_single_program_rps_saturates_in_o1_with_zero_pod_shadow_price() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let caps = WindowResourceCaps {
            window_secs: 30.0,
            cpu_pod_secs: 600.0,
            net_requests: 1_500.0,
            ram_mib: 1_400.0,
            ai_units: 300.0,
        };
        let mut rps = BTreeMap::new();
        rps.insert("h1:tight".into(), 1.0); // max 30 requests in 30s window

        // 50,000 jobs all belonging to a single tight-RPS program (5 req each => max 6 admitted)
        let jobs: Vec<CandidateJob> = (0..50_000_usize)
            .map(|i| {
                let md = if i % 500 == 0 { 3.5 } else { 1.0 };
                let sig = if i % 300 == 0 { 2.0 } else { 0.0 };
                mk_job(
                    i,
                    "h1:tight",
                    10.0 + (i % 100) as f64,
                    md,
                    sig,
                    [1.0, 5.0, 10.0, 0.5],
                )
            })
            .collect();

        let t0 = Instant::now();
        let batch = sched.schedule(&caps, &rps, &jobs);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[knapsack_50k_tight_1prog] {elapsed_ms:.2} ms, admitted={}",
            batch.admitted.len()
        );

        assert_eq!(
            batch.admitted.len(),
            6,
            "30 req cap / 5 req per job = 6 jobs"
        );
        assert!((batch.net_used - 30.0).abs() < 1e-9);
        assert_eq!(
            batch.marginal_shadow_price_usd_per_ps, 0.0,
            "per-program RPS cap must not set global pod shadow price"
        );
    }

    #[test]
    fn dense_program_indexing_handles_over_128_programs_with_hashmap_spill() {
        let mut sched = LagrangianKnapsackScheduler::default();
        let caps = WindowResourceCaps {
            window_secs: 10.0,
            cpu_pod_secs: 200.0,
            net_requests: 500.0,
            ram_mib: 2_000.0,
            ai_units: 200.0,
        };
        let mut rps = BTreeMap::new();
        let mut jobs = Vec::new();
        for p in 0..200_usize {
            let pname = format!("h1:prog_{p:03}");
            rps.insert(pname.clone(), 0.5); // 5 req per program
            for j in 0..3_usize {
                jobs.push(mk_job(
                    p * 3 + j,
                    &pname,
                    20.0 + (p as f64) * 0.1,
                    if j == 0 { 2.5 } else { 1.0 },
                    if j == 1 { 1.2 } else { 0.0 },
                    [1.0, 5.0, 5.0, 0.5],
                ));
            }
        }
        let batch = sched.schedule(&caps, &rps, &jobs);
        assert!(!batch.admitted.is_empty());
        assert!(batch.net_used <= caps.net_requests + 1e-9);
        // Every program must admit at most 1 job (5 req <= 5 req cap)
        let mut per_prog: BTreeMap<&str, usize> = BTreeMap::new();
        for item in &batch.admitted {
            *per_prog
                .entry(jobs[item.candidate_index].program_id.as_str())
                .or_insert(0) += 1;
        }
        assert!(per_prog.values().all(|&c| c <= 1));
    }
}
