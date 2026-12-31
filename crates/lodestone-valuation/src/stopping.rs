//! STADS Good-Turing / Chao1 + Weitzman Pandora's Box Optimal Stopping (`#20` I2).
//!
//! Mathematically decides **when to stop probing** a saturated or dead `(asset, stage)`
//! using Böhme's STADS species-discovery estimators in a bounded `128`-slot sketch (`~2 KiB`):
//! - Smoothed **Good-Turing novelty probability**: `p_new = (f_1 + 1) / (n + 2)`
//! - Bias-corrected **Chao1 residual richness**: `S_rem = f_1 * max(f_1 - 1, 0) / (2 * (f_2 + 1))`
//! - **Coverage completeness**: `C_hat = S_obs / (S_obs + S_rem + 1e-9)`
//! - **Value-of-Information (VoI)**:
//!   `VoI(a, s) = V_prog(p, a) * p_new * p_vuln_given_new(s) * sqrt(1 - C_hat)`
//! - Stops when `n_probes >= n_min(s)` and either `VoI / delta_c < tau_stop * lambda_best_alt`
//!   or `consecutive_zero_novelty >= 6`, tracking cumulative `pod_hours_saved`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use lodestone_core::{blake3_prefix_u64, Stage, StoppingDecision};

use crate::ev::{sanitize_nonneg, sanitize_range};

/// Bounded per-`(asset, stage)` species sketch capacity (`~2 KiB`).
pub const MAX_SPECIES_SLOTS: usize = 128;

/// Maximum number of concurrent `(asset, stage)` stopping streams tracked in memory.
pub const MAX_STOPPING_STREAMS: usize = 16_384;

/// Number of 64-bit words in the fixed 256-byte 2-bit overflow counting sketch (`1,024` counters).
const OVERFLOW_WORDS: usize = 32;

/// Total 2-bit counter slots in the overflow sketch (`32 * 32 = 1,024`).
const OVERFLOW_SLOTS_MASK: usize = (OVERFLOW_WORDS * 32) - 1;

/// Composite key identifying an `(asset_id, stage)` stopping stream.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StoppingKey {
    /// Canonical asset identifier.
    pub asset_id: String,
    /// Pipeline stage.
    pub stage: Stage,
}

impl StoppingKey {
    /// Creates a new [`StoppingKey`].
    #[must_use]
    pub fn new(asset_id: impl Into<String>, stage: Stage) -> Self {
        Self {
            asset_id: asset_id.into(),
            stage,
        }
    }
}

/// Computes the deterministic 64-bit behavioral species key:
/// `BLAKE3(status_class || content_type || simhash_16b || route_template)[..8]`.
#[must_use]
pub fn behavioral_species_key(
    status_code: u16,
    content_type: &str,
    simhash_16b: u16,
    route_template: &str,
) -> u64 {
    let status_class = status_code / 100;
    let ct = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let material = format!("{status_class}|{ct}|{simhash_16b:04x}|{route_template}");
    blake3_prefix_u64(material.as_bytes())
}

/// Serializable STADS species sketch persisted inside `stage_watermarks`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoppingSketchState {
    /// Total probe outcomes observed on this `(asset, stage)`.
    pub n_probes: u64,
    /// Total distinct behavioral species observed (`S_obs`).
    pub s_obs: u64,
    /// Singletons (`f_1`): species observed exactly once.
    pub f1: u64,
    /// Doubletons (`f_2`): species observed exactly twice.
    pub f2: u64,
    /// Consecutive probes that failed to discover any new species.
    pub consecutive_zero_novelty: u32,
    /// Bounded 128-slot exact frequency sketch (`species_key -> observation_count`).
    pub species_counts: BTreeMap<u64, u32>,
    /// Fixed 256-byte 2-bit conservative-update Count-Min overflow sketch (`1,024` counters)
    /// ensuring species beyond `MAX_SPECIES_SLOTS` transition accurately `0 -> 1 -> 2 -> 3+`.
    #[serde(default)]
    pub overflow_sketch: [u64; OVERFLOW_WORDS],
}

impl StoppingSketchState {
    /// Records one probe observation with `species_key`, returning `true` if a novel species
    /// was discovered.
    pub fn observe(&mut self, species_key: u64) -> bool {
        self.n_probes = self.n_probes.saturating_add(1);

        if let Some(count) = self.species_counts.get_mut(&species_key) {
            let prev = *count;
            *count = prev.saturating_add(1);
            if prev == 1 {
                self.f1 = self.f1.saturating_sub(1);
                self.f2 = self.f2.saturating_add(1);
            } else if prev == 2 {
                self.f2 = self.f2.saturating_sub(1);
            }
            self.consecutive_zero_novelty = self.consecutive_zero_novelty.saturating_add(1);
            false
        } else if self.species_counts.len() < MAX_SPECIES_SLOTS {
            self.species_counts.insert(species_key, 1);
            self.s_obs = self.s_obs.saturating_add(1);
            self.f1 = self.f1.saturating_add(1);
            self.consecutive_zero_novelty = 0;
            true
        } else {
            // Exact 128-slot map is saturated: use fixed 256-byte 2-bit conservative-update
            // overflow sketch so repeated species #129+ transition cleanly f1 -> f2 -> >2.
            let prev = self.increment_overflow_2bit(species_key);
            match prev {
                0 => {
                    self.s_obs = self.s_obs.saturating_add(1);
                    self.f1 = self.f1.saturating_add(1);
                    self.consecutive_zero_novelty = 0;
                    true
                }
                1 => {
                    self.f1 = self.f1.saturating_sub(1);
                    self.f2 = self.f2.saturating_add(1);
                    self.consecutive_zero_novelty = self.consecutive_zero_novelty.saturating_add(1);
                    false
                }
                2 => {
                    self.f2 = self.f2.saturating_sub(1);
                    self.consecutive_zero_novelty = self.consecutive_zero_novelty.saturating_add(1);
                    false
                }
                _ => {
                    self.consecutive_zero_novelty = self.consecutive_zero_novelty.saturating_add(1);
                    false
                }
            }
        }
    }

    #[inline]
    fn get_overflow_slot(&self, slot: usize) -> u8 {
        let word = slot >> 5;
        let shift = (slot & 31) << 1;
        ((self.overflow_sketch[word] >> shift) & 0b11) as u8
    }

    #[inline]
    fn set_overflow_slot(&mut self, slot: usize, val: u8) {
        let word = slot >> 5;
        let shift = (slot & 31) << 1;
        let mask = !(0b11_u64 << shift);
        self.overflow_sketch[word] =
            (self.overflow_sketch[word] & mask) | (u64::from(val & 0b11) << shift);
    }

    /// Conservative-update Count-Min step across 2 independent 10-bit indices, returning the
    /// estimated previous count (`0`, `1`, `2`, or `3` for `>= 3`).
    fn increment_overflow_2bit(&mut self, species_key: u64) -> u8 {
        let h1 = (species_key as usize) & OVERFLOW_SLOTS_MASK;
        let mixed = splitmix64(species_key ^ 0x9E37_79B9_7F4A_7C15);
        let h2 = ((mixed >> 10) as usize) & OVERFLOW_SLOTS_MASK;

        let c1 = self.get_overflow_slot(h1);
        let c2 = self.get_overflow_slot(h2);
        let prev = c1.min(c2);
        let next = prev.saturating_add(1).min(3);
        if c1 == prev {
            self.set_overflow_slot(h1, next);
        }
        if c2 == prev {
            self.set_overflow_slot(h2, next);
        }
        prev
    }

    /// Smoothed Good-Turing novelty probability `p_new = (f_1 + 1) / (n + 2) in (0, 1]`.
    #[must_use]
    pub fn good_turing_p_new(&self) -> f64 {
        let num = (self.f1 as f64) + 1.0;
        let den = (self.n_probes as f64) + 2.0;
        (num / den).clamp(0.0, 1.0)
    }

    /// Bias-corrected Chao1 residual unseen species estimate `S_rem >= 0`.
    #[must_use]
    pub fn chao1_residual_richness(&self) -> f64 {
        let f1 = self.f1 as f64;
        let f2 = self.f2 as f64;
        if f1 <= 1.0 {
            return 0.0;
        }
        (f1 * (f1 - 1.0)) / (2.0 * (f2 + 1.0))
    }

    /// Estimated behavioral coverage completeness `C_hat in [0, 1]`.
    ///
    /// Combines Chao1 species completeness with the Good-Turing singleton coverage gap whenever
    /// `f_1 > 0` so discovering a brand-new singleton (`f_1 == 1, S_rem == 0`) never collapses
    /// `1 - C_hat` to `0.0`.
    #[must_use]
    pub fn coverage_hat(&self) -> f64 {
        if self.s_obs == 0 {
            return 0.0;
        }
        let s_obs = self.s_obs as f64;
        let s_rem = self.chao1_residual_richness();
        let c_chao = (s_obs / (s_obs + s_rem + 1e-9)).clamp(0.0, 1.0);
        if self.f1 > 0 {
            let c_gt = (1.0 - self.good_turing_p_new()).clamp(0.0, 1.0);
            c_chao.min(c_gt)
        } else {
            c_chao
        }
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Configuration for [`OptimalStoppingTracker`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoppingConfig {
    /// Minimum probes before early stopping can trigger, indexed by [`Stage::index`].
    pub min_probes_per_stage: [u64; 8],
    /// Conditional probability `p_vuln_given_new(stage)` per stage.
    pub p_vuln_given_new: [f64; 8],
    /// Opportunity-cost threshold multiplier `tau_stop` against Knapsack shadow price (default `0.50`).
    pub tau_stop: f64,
    /// Hard ceiling on consecutive zero-novelty probes once `n_probes >= n_min` (default `6`).
    pub max_consecutive_zero_novelty: u32,
}

impl Default for StoppingConfig {
    fn default() -> Self {
        Self {
            // S6 (CrawlAndArtifactDiff) = 8, S7 (TargetedDetection) = 12 per #20 I2.
            min_probes_per_stage: [6, 6, 4, 8, 8, 8, 12, 4],
            p_vuln_given_new: [0.02, 0.03, 0.02, 0.04, 0.05, 0.08, 0.14, 0.30],
            tau_stop: 0.50,
            max_consecutive_zero_novelty: 6,
        }
    }
}

/// Tracks STADS species-discovery estimators across active `(asset, stage)` streams and
/// computes Pandora's Box stopping verdicts plus cumulative `pod_hours_saved`.
///
/// Enforces bounded FIFO caps (`16_384`) on both `sketches` and `stopped_streams`.
#[derive(Debug, Clone, Default)]
pub struct OptimalStoppingTracker {
    config: StoppingConfig,
    sketches: BTreeMap<StoppingKey, StoppingSketchState>,
    sketch_order: VecDeque<StoppingKey>,
    stopped_streams: BTreeSet<StoppingKey>,
    stopped_order: VecDeque<StoppingKey>,
    cumulative_saved_pod_secs: f64,
    total_early_stops: u64,
}

impl OptimalStoppingTracker {
    /// Creates a new tracker with explicit [`StoppingConfig`].
    #[must_use]
    pub fn new(config: StoppingConfig) -> Self {
        Self {
            config,
            sketches: BTreeMap::new(),
            sketch_order: VecDeque::new(),
            stopped_streams: BTreeSet::new(),
            stopped_order: VecDeque::new(),
            cumulative_saved_pod_secs: 0.0,
            total_early_stops: 0,
        }
    }

    fn ensure_sketch_capacity(&mut self, incoming: &StoppingKey) {
        if self.sketches.contains_key(incoming) {
            return;
        }
        while self.sketches.len() >= MAX_STOPPING_STREAMS {
            if let Some(old) = self.sketch_order.pop_front() {
                self.sketches.remove(&old);
                self.stopped_streams.remove(&old);
            } else if let Some(first) = self.sketches.keys().next().cloned() {
                self.sketches.remove(&first);
                self.stopped_streams.remove(&first);
            } else {
                break;
            }
        }
        self.sketch_order.push_back(incoming.clone());
    }

    fn mark_stream_stopped(&mut self, key: &StoppingKey) -> bool {
        if self.stopped_streams.contains(key) {
            return false;
        }
        while self.stopped_streams.len() >= MAX_STOPPING_STREAMS {
            if let Some(old) = self.stopped_order.pop_front() {
                self.stopped_streams.remove(&old);
            } else if let Some(first) = self.stopped_streams.iter().next().cloned() {
                self.stopped_streams.remove(&first);
            } else {
                break;
            }
        }
        if self.stopped_order.len() > MAX_STOPPING_STREAMS.saturating_mul(2) {
            let active = &self.stopped_streams;
            self.stopped_order.retain(|k| active.contains(k));
        }
        self.stopped_order.push_back(key.clone());
        self.stopped_streams.insert(key.clone())
    }

    /// Returns the number of tracked `(asset, stage)` sketches currently retained in memory.
    #[must_use]
    pub fn tracked_sketch_count(&self) -> usize {
        self.sketches.len()
    }

    /// Returns the number of currently stopped stream keys retained in memory.
    #[must_use]
    pub fn stopped_stream_count(&self) -> usize {
        self.stopped_streams.len()
    }

    /// Records a probe outcome into the `(asset, stage)` STADS sketch, returning `true` if novel.
    pub fn record_probe(&mut self, key: &StoppingKey, species_key: u64) -> bool {
        self.ensure_sketch_capacity(key);
        let is_novel = self
            .sketches
            .entry(key.clone())
            .or_default()
            .observe(species_key);
        if is_novel {
            // A genuinely novel discovery reopens an actively resumed stream.
            self.stopped_streams.remove(key);
        }
        is_novel
    }

    /// Restores a previously persisted [`StoppingSketchState`] from `stage_watermarks`.
    pub fn restore_sketch(&mut self, key: StoppingKey, state: StoppingSketchState) {
        self.stopped_streams.remove(&key);
        self.ensure_sketch_capacity(&key);
        self.sketches.insert(key, state);
    }

    /// Exports the current sketch for `(asset, stage)` if present.
    #[must_use]
    pub fn get_sketch(&self, key: &StoppingKey) -> Option<&StoppingSketchState> {
        self.sketches.get(key)
    }

    /// Returns the candidate utility novelty multiplier (`1.0` while `n_probes < n_min`,
    /// `p_new` thereafter per `#20` I2).
    #[must_use]
    pub fn utility_novelty_multiplier(&self, key: &StoppingKey) -> f64 {
        let Some(sketch) = self.sketches.get(key) else {
            return 1.0;
        };
        let n_min = self.config.min_probes_per_stage[key.stage.index()];
        if sketch.n_probes < n_min {
            1.0
        } else {
            sketch.good_turing_p_new()
        }
    }

    /// Evaluates the Weitzman Pandora's Box + STADS stopping criterion for `key`.
    ///
    /// When [`StoppingDecision::OptimalStop`] is triggered, adds `saved_pod_secs` to
    /// [`Self::pod_hours_saved`].
    pub fn evaluate(
        &mut self,
        key: &StoppingKey,
        v_prog: f64,
        delta_c_pod_sec: f64,
        lambda_best_alt_usd_per_ps: f64,
        remaining_planned_probes: u64,
    ) -> StoppingDecision {
        self.ensure_sketch_capacity(key);
        let sketch = self.sketches.entry(key.clone()).or_default();
        let p_new = sketch.good_turing_p_new();
        let coverage_hat = sketch.coverage_hat();
        let sketch_f1 = sketch.f1;
        let sketch_n_probes = sketch.n_probes;
        let sketch_zero_nov = sketch.consecutive_zero_novelty;

        let v_clean = sanitize_nonneg(v_prog, 0.0).min(1e12);
        let dc = sanitize_range(delta_c_pod_sec, 1e-6, 1e6, 0.5);
        let lambda_alt = sanitize_nonneg(lambda_best_alt_usd_per_ps, 0.0).min(1e12);
        let tau_stop = sanitize_range(self.config.tau_stop, 0.0, 100.0, 0.50);
        let p_vuln = sanitize_range(
            self.config.p_vuln_given_new[key.stage.index()],
            0.0,
            1.0,
            0.05,
        );

        let residual_gap = (1.0 - coverage_hat)
            .max(if sketch_f1 > 0 { p_new } else { 0.0 })
            .clamp(0.0, 1.0);
        let residual_factor = residual_gap.sqrt();
        let voi = v_clean * p_new * p_vuln * residual_factor;
        let voi_per_pod_sec = if voi.is_finite() && voi >= 0.0 {
            voi / dc
        } else {
            0.0
        };

        let n_min = self.config.min_probes_per_stage[key.stage.index()];
        if sketch_n_probes < n_min {
            return StoppingDecision::Continue {
                coverage_hat,
                p_new,
                voi_per_pod_sec,
            };
        }

        let zero_nov_stop = sketch_zero_nov >= self.config.max_consecutive_zero_novelty;
        let voi_stop = lambda_alt > 0.0 && voi_per_pod_sec < tau_stop * lambda_alt;

        if zero_nov_stop || voi_stop {
            let reason = if zero_nov_stop {
                "consecutive_zero_novelty".to_string()
            } else {
                "voi_below_shadow_price".to_string()
            };
            let saved_pod_secs = if self.mark_stream_stopped(key) {
                let raw_saved = (remaining_planned_probes as f64) * dc;
                let bounded_saved = sanitize_range(raw_saved, 0.0, 1e12, 0.0);
                self.cumulative_saved_pod_secs += bounded_saved;
                self.total_early_stops = self.total_early_stops.saturating_add(1);
                bounded_saved
            } else {
                // Already stopped: avoid double-counting pod_hours_saved or total_early_stops.
                0.0
            };
            StoppingDecision::OptimalStop {
                coverage_hat,
                p_new,
                saved_pod_secs,
                reason,
            }
        } else {
            StoppingDecision::Continue {
                coverage_hat,
                p_new,
                voi_per_pod_sec,
            }
        }
    }

    /// Cumulative pod-hours saved across all early stops (for `lodestone scorecard` & UI).
    #[must_use]
    pub fn pod_hours_saved(&self) -> f64 {
        self.cumulative_saved_pod_secs / 3600.0
    }

    /// Total number of early stop decisions issued.
    #[must_use]
    pub const fn total_early_stops(&self) -> u64 {
        self.total_early_stops
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn saturated_static_host_stops_early_saving_over_70_percent_probes() {
        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("static.acme.example", Stage::CrawlAndArtifactDiff);
        let planned_total = 100_u64;
        let static_species = behavioral_species_key(200, "text/html; charset=utf-8", 0xABCD, "/");

        let mut executed = 0_u64;
        let mut stopped = false;
        for step in 0..planned_total {
            tracker.record_probe(&key, static_species);
            executed += 1;
            let remaining = planned_total - executed;
            match tracker.evaluate(&key, 400.0, 1.0, 5.0, remaining) {
                StoppingDecision::OptimalStop {
                    coverage_hat,
                    saved_pod_secs,
                    ..
                } => {
                    assert!(coverage_hat > 0.99);
                    assert!(
                        saved_pod_secs >= 70.0,
                        "expected >=70% probe savings, got {saved_pod_secs}"
                    );
                    stopped = true;
                    break;
                }
                StoppingDecision::Continue { .. } => {
                    assert!(step < 20, "saturated host took too long to stop");
                }
            }
        }

        assert!(stopped, "saturated host must trigger OptimalStop");
        assert!(executed <= 12, "executed too many probes: {executed}");
        assert!(tracker.pod_hours_saved() > 0.0);
        assert_eq!(tracker.total_early_stops(), 1);
    }

    #[test]
    fn diverse_api_keeps_exploring_past_min_probes() {
        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("api.acme.example", Stage::CrawlAndArtifactDiff);

        for i in 0..20_u64 {
            let sp =
                behavioral_species_key(200, "application/json", i as u16, &format!("/v1/r/{i}"));
            assert!(tracker.record_probe(&key, sp));
            let dec = tracker.evaluate(&key, 1200.0, 0.5, 2.0, 100 - i);
            assert!(
                matches!(dec, StoppingDecision::Continue { .. }),
                "diverse API with 100% novel responses should keep exploring at step {i}: {:?}",
                dec
            );
        }
    }

    #[test]
    fn f1_equals_1_novel_discovery_does_not_prematurely_stop() {
        // Exact #98 #6 counterexample: 7 probes on species A, then probe #8 discovers brand-new species B.
        // f1 == 1, f2 == 0, n == 8 >= n_min(CrawlAndArtifactDiff) == 8.
        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("edge.acme.example", Stage::CrawlAndArtifactDiff);
        let sp_a = behavioral_species_key(200, "text/html", 0x1111, "/");
        let sp_b = behavioral_species_key(200, "application/json", 0x2222, "/api/admin");

        for _ in 0..7 {
            tracker.record_probe(&key, sp_a);
        }
        assert!(tracker.record_probe(&key, sp_b));
        let sk = tracker.get_sketch(&key).expect("sketch exists");
        assert_eq!(sk.n_probes, 8);
        assert_eq!(sk.f1, 1);
        assert_eq!(sk.f2, 0);
        assert!(
            sk.coverage_hat() <= 0.85,
            "coverage_hat must not collapse to 1.0 when f1==1: {}",
            sk.coverage_hat()
        );

        let dec = tracker.evaluate(&key, 400.0, 1.0, 5.0, 50);
        assert!(
            matches!(dec, StoppingDecision::Continue { voi_per_pod_sec, .. } if voi_per_pod_sec > 2.5),
            "discovering a brand-new species at probe 8 must NOT trigger OptimalStop: {dec:?}"
        );
    }

    #[test]
    fn overflow_sketch_handles_over_128_species_and_stops_on_repeats() {
        // Exact #98 #6 counterexample #2: fill all 128 exact slots, then repeat species #129.
        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("rich-api.acme.example", Stage::CrawlAndArtifactDiff);

        for i in 0..MAX_SPECIES_SLOTS {
            let sp = behavioral_species_key(200, "application/json", i as u16, &format!("/s/{i}"));
            assert!(tracker.record_probe(&key, sp));
        }

        let sp_129 = behavioral_species_key(200, "application/json", 0xBEEF, "/s/129");
        // First observation of species #129 is novel
        assert!(tracker.record_probe(&key, sp_129));
        // Repeated observations transition f1 -> f2 -> >2 and trigger OptimalStop cleanly!
        let mut stopped = false;
        for step in 0..12 {
            assert!(
                !tracker.record_probe(&key, sp_129),
                "repeat {step} must not be novel"
            );
            if let StoppingDecision::OptimalStop { reason, .. } =
                tracker.evaluate(&key, 400.0, 1.0, 2.0, 100)
            {
                assert_eq!(reason, "consecutive_zero_novelty");
                stopped = true;
                break;
            }
        }
        assert!(
            stopped,
            "repeated overflow species #129 must trigger OptimalStop"
        );
        let sk = tracker.get_sketch(&key).expect("sketch exists");
        assert_eq!(sk.species_counts.len(), MAX_SPECIES_SLOTS);
    }

    #[test]
    fn repeated_evaluate_never_double_counts_and_guards_nan_tau_and_inf_saved() {
        let cfg = StoppingConfig {
            tau_stop: f64::NAN,
            ..StoppingConfig::default()
        };
        let mut tracker = OptimalStoppingTracker::new(cfg);
        let key = StoppingKey::new("dup-stop.example", Stage::CrawlAndArtifactDiff);
        let sp = behavioral_species_key(200, "text/plain", 0x0001, "/static");

        for _ in 0..10 {
            tracker.record_probe(&key, sp);
        }

        let first = tracker.evaluate(&key, 100.0, 1.0, 5.0, 3_600);
        match first {
            StoppingDecision::OptimalStop { saved_pod_secs, .. } => {
                assert!((saved_pod_secs - 3_600.0).abs() < 1e-9);
            }
            other => panic!("expected OptimalStop, got {other:?}"),
        }
        assert_eq!(tracker.total_early_stops(), 1);
        assert!((tracker.pod_hours_saved() - 1.0).abs() < 1e-9);

        // Second evaluate on already-stopped stream must NOT double-count
        let second = tracker.evaluate(&key, 100.0, 1.0, 5.0, 3_600);
        match second {
            StoppingDecision::OptimalStop { saved_pod_secs, .. } => {
                assert_eq!(saved_pod_secs, 0.0);
            }
            other => panic!("expected OptimalStop, got {other:?}"),
        }
        assert_eq!(tracker.total_early_stops(), 1);
        assert!((tracker.pod_hours_saved() - 1.0).abs() < 1e-9);

        // Huge remaining_planned_probes * huge delta_c never overflows to +Inf
        let key2 = StoppingKey::new("huge-rem.example", Stage::CrawlAndArtifactDiff);
        for _ in 0..10 {
            tracker.record_probe(&key2, sp);
        }
        let inf_guard = tracker.evaluate(&key2, 100.0, 1e300, 5.0, u64::MAX);
        match inf_guard {
            StoppingDecision::OptimalStop { saved_pod_secs, .. } => {
                assert!(saved_pod_secs.is_finite());
            }
            other => panic!("expected OptimalStop, got {other:?}"),
        }
        assert!(tracker.pod_hours_saved().is_finite());
    }

    #[test]
    fn sketch_estimators_restore_legacy_json_and_novelty_multiplier() {
        // n=0, f1=0, f2=0
        let empty = StoppingSketchState::default();
        assert!((empty.good_turing_p_new() - 0.5).abs() < 1e-12);
        assert_eq!(empty.chao1_residual_richness(), 0.0);
        assert_eq!(empty.coverage_hat(), 0.0);

        // f1 > 1 && f2 == 0 -> Chao1 = f1*(f1-1)/2
        let mut s = StoppingSketchState::default();
        s.observe(1);
        s.observe(2);
        s.observe(3);
        assert_eq!(s.f1, 3);
        assert_eq!(s.f2, 0);
        assert!((s.chao1_residual_richness() - 3.0).abs() < 1e-12);

        // f1 > 1 && f2 > 0
        s.observe(1); // species 1 becomes doubleton: f1=2, f2=1
        assert_eq!(s.f1, 2);
        assert_eq!(s.f2, 1);
        assert!((s.chao1_residual_richness() - 0.5).abs() < 1e-12);

        // Legacy JSON without `overflow_sketch` deserializes cleanly via #[serde(default)]
        let legacy_json = r#"{"n_probes":10,"s_obs":2,"f1":0,"f2":1,"consecutive_zero_novelty":4,"species_counts":{"1":8,"2":2}}"#;
        let restored: StoppingSketchState =
            serde_json::from_str(legacy_json).expect("legacy sketch JSON must deserialize");
        assert_eq!(restored.overflow_sketch, [0_u64; OVERFLOW_WORDS]);

        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("restored.example", Stage::CrawlAndArtifactDiff);
        // Absent key -> novelty multiplier is 1.0
        assert_eq!(tracker.utility_novelty_multiplier(&key), 1.0);

        tracker.restore_sketch(key.clone(), restored.clone());
        assert_eq!(tracker.get_sketch(&key), Some(&restored));
        // n_probes == 10 >= n_min(8) -> returns good_turing_p_new = (0 + 1) / (10 + 2)
        assert!((tracker.utility_novelty_multiplier(&key) - (1.0 / 12.0)).abs() < 1e-12);

        // Below n_min -> novelty multiplier stays 1.0
        let early_key = StoppingKey::new("early.example", Stage::TargetedDetection);
        tracker.record_probe(&early_key, 42);
        assert_eq!(tracker.utility_novelty_multiplier(&early_key), 1.0);
    }

    #[test]
    fn behavioral_species_key_normalizes_status_class_and_content_type_params() {
        let k1 = behavioral_species_key(200, "Text/HTML; charset=utf-8", 0x1234, "/login");
        let k2 = behavioral_species_key(201, "  text/html ; boundary=abc", 0x1234, "/login");
        let k_status = behavioral_species_key(404, "text/html", 0x1234, "/login");
        let k_hash = behavioral_species_key(200, "text/html", 0x5678, "/login");
        let k_route = behavioral_species_key(200, "text/html", 0x1234, "/admin");
        assert_eq!(k1, k2);
        assert_ne!(k1, k_status);
        assert_ne!(k1, k_hash);
        assert_ne!(k1, k_route);
    }

    #[test]
    fn novel_discovery_reopens_previously_stopped_stream() {
        let mut tracker = OptimalStoppingTracker::default();
        let key = StoppingKey::new("reopen.example", Stage::CrawlAndArtifactDiff);
        let sp_static = behavioral_species_key(200, "text/html", 0x1111, "/");
        let sp_new = behavioral_species_key(200, "application/json", 0x9999, "/v2/secret");

        for _ in 0..8 {
            tracker.record_probe(&key, sp_static);
        }
        assert!(matches!(
            tracker.evaluate(&key, 500.0, 1.0, 2.0, 40),
            StoppingDecision::OptimalStop { .. }
        ));
        assert_eq!(tracker.total_early_stops(), 1);

        // Discovering a genuinely new species reopens the stream cleanly
        assert!(tracker.record_probe(&key, sp_new));
        let reopened = tracker.evaluate(&key, 500.0, 1.0, 2.0, 40);
        assert!(
            matches!(reopened, StoppingDecision::Continue { .. }),
            "novel discovery must reopen stopped stream: {reopened:?}"
        );
    }

    proptest! {
        #[test]
        fn prop_stads_never_produces_nan_or_div_by_zero(
            keys in prop::collection::vec(0_u64..16_u64, 0..64),
            v_prog in prop_oneof![Just(f64::NAN), Just(0.0), 0.0_f64..1e6_f64],
            delta_c in prop_oneof![Just(f64::NAN), Just(0.0), -5.0_f64..50.0_f64],
            lambda_alt in prop_oneof![Just(f64::NAN), 0.0_f64..1000.0_f64],
        ) {
            let mut tracker = OptimalStoppingTracker::default();
            let sk = StoppingKey::new("prop.example", Stage::TargetedDetection);
            for k in keys {
                tracker.record_probe(&sk, k);
            }
            let dec = tracker.evaluate(&sk, v_prog, delta_c, lambda_alt, 50);
            match dec {
                StoppingDecision::Continue { coverage_hat, p_new, voi_per_pod_sec } => {
                    prop_assert!(coverage_hat.is_finite() && (0.0..=1.0).contains(&coverage_hat));
                    prop_assert!(p_new.is_finite() && (0.0..=1.0).contains(&p_new));
                    prop_assert!(voi_per_pod_sec.is_finite() && voi_per_pod_sec >= 0.0);
                }
                StoppingDecision::OptimalStop { coverage_hat, p_new, saved_pod_secs, .. } => {
                    prop_assert!(coverage_hat.is_finite() && (0.0..=1.0).contains(&coverage_hat));
                    prop_assert!(p_new.is_finite() && (0.0..=1.0).contains(&p_new));
                    prop_assert!(saved_pod_secs.is_finite() && saved_pod_secs >= 0.0);
                }
            }
        }
    }

    #[test]
    fn tracker_enforces_bounded_16384_fifo_caps_on_sketches_and_stopped_streams() {
        let mut tracker = OptimalStoppingTracker::default();
        let static_sp = behavioral_species_key(200, "text/html", 0x1111, "/");
        for i in 0..(MAX_STOPPING_STREAMS + 64) {
            let key = StoppingKey::new(format!("host-{i}.example"), Stage::CrawlAndArtifactDiff);
            tracker.record_probe(&key, static_sp);
        }
        assert_eq!(tracker.tracked_sketch_count(), MAX_STOPPING_STREAMS);
        assert!(tracker
            .get_sketch(&StoppingKey::new(
                "host-0.example",
                Stage::CrawlAndArtifactDiff
            ))
            .is_none());
        assert!(tracker
            .get_sketch(&StoppingKey::new(
                format!("host-{}.example", MAX_STOPPING_STREAMS + 63),
                Stage::CrawlAndArtifactDiff
            ))
            .is_some());

        // Trigger early stops across more than MAX_STOPPING_STREAMS distinct keys -> bounded!
        let mut tracker2 = OptimalStoppingTracker::new(StoppingConfig {
            min_probes_per_stage: [1; 8],
            max_consecutive_zero_novelty: 1,
            ..StoppingConfig::default()
        });
        for i in 0..(MAX_STOPPING_STREAMS + 32) {
            let key = StoppingKey::new(format!("stop-{i}.example"), Stage::CrawlAndArtifactDiff);
            tracker2.record_probe(&key, static_sp);
            tracker2.record_probe(&key, static_sp);
            let _ = tracker2.evaluate(&key, 100.0, 1.0, 5.0, 10);
        }
        assert_eq!(tracker2.tracked_sketch_count(), MAX_STOPPING_STREAMS);
        assert!(tracker2.stopped_stream_count() <= MAX_STOPPING_STREAMS);
    }
}
