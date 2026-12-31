//! Cross-Program Transfer Learning & Prior-Art Duplicate Avoidance (`#20` I5).
//!
//! Solves cold-start on newly onboarded programs and prevents wasted effort on over-mined
//! duplicates:
//! - **Boresight-Hydrated Stack->CWE Empirical Matrix** (with rich built-in OWASP/H1
//!   static fallback when `boresight` DB is absent): Empirical-Bayes `p(cwe | stack)`,
//!   `median_payout_usd(stack, cwe)`, and `prior_art_density`.
//! - **Pure-Rust Cross-Program Latent k-NN (`K = 8`, bounded ring `<= 4,096` `z_64` prototypes
//!   = `~1.2 MiB`, `< 0.15 ms` exact scan)**: queries strictly `program_hash != current` so
//!   behavioral fingerprints observed on Program A transfer immediately to cold-start Program B.
//! - **Calibrated Duplicate Risk (`DuplicateRiskScore`)**: combines local finding overlap,
//!   prior-art density, and cross-program prototype similarity to surface an explicit banner
//!   in `bounty-report-studio` dossiers without ever silently discarding a corroborated finding.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use serde::{Deserialize, Serialize};

use lodestone_core::{blake3_prefix_u64, DuplicateRiskScore};

use crate::ev::{sanitize_nonneg, sanitize_range};

/// Latent dimension matching Tier-1 LeJEPA (`d = 64`).
pub const LATENT_DIM: usize = 64;

/// Default maximum latent prototypes stored in the bounded ring (`<= 4,096`, `~1.2 MiB`).
pub const DEFAULT_MAX_PROTOTYPES: usize = 4_096;

/// Empirical stack-to-CWE prior entry hydrated from `boresight` or static OWASP fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StackCwePrior {
    /// Lowercased canonical stack label (e.g. `"graphql"`, `"spring"`, `"nextjs"`).
    pub stack: String,
    /// Canonical CWE identifier (e.g. `"CWE-639"`, `"CWE-918"`).
    pub cwe_id: String,
    /// Empirical conditional probability `p(cwe | stack) in (0, 1]`.
    pub probability: f64,
    /// Historical median payout (USD) for this `(stack, cwe)` pair.
    pub median_payout_usd: f64,
    /// Prior-art saturation density in `[0, 1]` (higher => more commonly reported/duped).
    pub prior_art_density: f64,
    /// Number of supporting H1/CVE records behind this prior.
    pub sample_count: u32,
}

/// Program- or stack-scoped prior-art disclosure record hydrated from `boresight`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorArtSummary {
    /// Canonical program ID or `"global"` for cross-program stack prior art.
    pub program_id: String,
    /// Canonical CWE identifier.
    pub cwe_id: String,
    /// Rule / vulnerability class / stack label.
    pub stack_or_rule: String,
    /// Count of previously disclosed HackerOne/CVE/local reports matching this cluster.
    pub disclosed_count: u32,
    /// Representative disclosed report handles/titles for the `DuplicateRiskBanner`.
    pub sample_refs: Vec<String>,
}

/// Stored behavioral prototype in SIGReg LeJEPA `R^64` latent space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentPrototype {
    /// 64-dimensional isotropic LeJEPA latent embedding (`len == 64`).
    pub z: Vec<f32>,
    /// Observed CWE identifiers associated with this behavioral archetype.
    pub cwe_ids: Vec<String>,
    /// Lowercased tech stack tags present on the prototype asset.
    pub stack_tags: Vec<String>,
    /// True if this prototype led to a valid corroborated/triaged finding.
    pub outcome_valid: bool,
    /// `ln(1 + bounty_usd)` reward magnitude.
    pub log_payout: f32,
    /// Deterministic `BLAKE3` 64-bit prefix of the originating `program_id`.
    pub program_hash: u64,
    /// UNIX timestamp (seconds) recorded.
    pub recorded_at_unix: i64,
}

/// Maximum safe `log_payout` stored/decoded (`exp(20) - 1 ~= $485M`, preventing `+Inf` overflow).
const MAX_LOG_PAYOUT: f64 = 20.0;

impl LatentPrototype {
    /// Constructs a [`LatentPrototype`] hashing `program_id` into `program_hash`.
    #[must_use]
    pub fn new(
        program_id: &str,
        z: [f32; LATENT_DIM],
        cwe_ids: Vec<String>,
        stack_tags: Vec<String>,
        outcome_valid: bool,
        bounty_usd: f64,
        recorded_at_unix: i64,
    ) -> Self {
        let log_payout = sanitize_range(
            (1.0 + sanitize_nonneg(bounty_usd, 0.0).min(1e12)).ln(),
            0.0,
            MAX_LOG_PAYOUT,
            0.0,
        ) as f32;
        let dedup_tags: Vec<String> = normalize_and_dedup_tags(stack_tags);
        Self {
            z: z.to_vec(),
            cwe_ids,
            stack_tags: dedup_tags,
            outcome_valid,
            log_payout,
            program_hash: blake3_prefix_u64(program_id.as_bytes()),
            recorded_at_unix,
        }
    }
}

fn normalize_and_dedup_tags<I>(tags: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
{
    let set: BTreeSet<String> = tags
        .into_iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    set.into_iter().collect()
}

/// Ranked CWE transfer recommendation used to seed `HypothesisLedger` priors on cold-start targets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CwePriorRecommendation {
    /// Canonical CWE identifier (e.g. `"CWE-639"`).
    pub cwe_id: String,
    /// Fused transfer prior probability in `(0, 1]`.
    pub prior_probability: f64,
    /// Expected payout (USD) blended from stack matrix and nearest cross-program prototypes.
    pub expected_payout_usd: f64,
    /// Supporting cross-program prototype + stack evidence weight.
    pub support_weight: f64,
    /// Origin label (`"knn_plus_stack"`, `"knn_transfer"`, or `"stack_matrix"`).
    pub source: String,
}

/// Pure-Rust bounded cross-program latent k-NN index (`<= 4,096` `z_64` prototypes).
#[derive(Debug, Clone)]
pub struct LatentPrototypeIndex {
    max_prototypes: usize,
    ring: VecDeque<LatentPrototype>,
}

impl Default for LatentPrototypeIndex {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MAX_PROTOTYPES)
    }
}

impl LatentPrototypeIndex {
    /// Creates an index bounded to `max_prototypes` entries (evicting oldest FIFO).
    #[must_use]
    pub fn with_capacity(max_prototypes: usize) -> Self {
        let cap = max_prototypes.clamp(16, 16_384);
        Self {
            max_prototypes: cap,
            ring: VecDeque::with_capacity(cap.min(1024)),
        }
    }

    /// Inserts a prototype, evicting the oldest slot if at capacity.
    ///
    /// Rejects prototypes whose latent vector does not have length `LATENT_DIM` or contains
    /// non-finite (`NaN`/`±Inf`) coordinates, and sanitizes `log_payout` and `stack_tags`.
    pub fn push(&mut self, mut proto: LatentPrototype) {
        if proto.z.len() != LATENT_DIM || !proto.z.iter().all(|v| v.is_finite()) {
            return;
        }
        proto.log_payout =
            sanitize_range(f64::from(proto.log_payout), 0.0, MAX_LOG_PAYOUT, 0.0) as f32;
        proto.stack_tags = normalize_and_dedup_tags(proto.stack_tags);
        while self.ring.len() >= self.max_prototypes {
            self.ring.pop_front();
        }
        self.ring.push_back(proto);
    }

    /// Returns the number of stored prototypes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// Returns `true` if no prototypes are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Returns all stored prototypes for persistence in `lodestone-store::latent_prototypes`.
    #[must_use]
    pub fn snapshot(&self) -> Vec<LatentPrototype> {
        self.ring.iter().cloned().collect()
    }

    /// Finds the `k` nearest **cross-program** (`program_hash != current_program_hash`) prototypes
    /// using exact squared Euclidean distance in SIGReg `R^64` space, with a deterministic total
    /// tie-breaker `(dist, Reverse(recorded_at_unix), program_hash, ring_idx)` maintained in a
    /// bounded `O(k)` max-heap (`O(N log k)` worst-case, zero full-ring sorting).
    #[must_use]
    pub fn query_cross_program_knn(
        &self,
        current_program_id: &str,
        query_z: &[f32; LATENT_DIM],
        k: usize,
    ) -> Vec<(f64, &LatentPrototype)> {
        if k == 0 || self.ring.is_empty() {
            return Vec::new();
        }
        let exclude_hash = blake3_prefix_u64(current_program_id.as_bytes());
        let cap = k.min(self.ring.len());
        let mut heap: BinaryHeap<KnnCandidate<'_>> = BinaryHeap::with_capacity(cap);

        for (ring_idx, proto) in self.ring.iter().enumerate() {
            if proto.program_hash == exclude_hash
                || proto.z.len() != LATENT_DIM
                || !proto.z.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let cand = KnnCandidate {
                dist: sq_l2_distance_64(query_z, &proto.z),
                ring_idx,
                proto,
            };
            if heap.len() < k {
                heap.push(cand);
            } else if let Some(mut worst) = heap.peek_mut() {
                if cand < *worst {
                    *worst = cand;
                }
            }
        }

        // `into_sorted_vec()` sorts ascending by `Ord`: best (`Less`) first, worst (`Greater`) last.
        heap.into_sorted_vec()
            .into_iter()
            .map(|c| (c.dist, c.proto))
            .collect()
    }
}

struct KnnCandidate<'a> {
    dist: f64,
    ring_idx: usize,
    proto: &'a LatentPrototype,
}

impl PartialEq for KnnCandidate<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for KnnCandidate<'_> {}

impl PartialOrd for KnnCandidate<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KnnCandidate<'_> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| {
                other
                    .proto
                    .recorded_at_unix
                    .cmp(&self.proto.recorded_at_unix)
            })
            .then_with(|| self.proto.program_hash.cmp(&other.proto.program_hash))
            .then_with(|| self.ring_idx.cmp(&other.ring_idx))
    }
}

/// Cross-program transfer learning & prior-art duplicate-risk engine (`#20` I5).
#[derive(Debug, Clone)]
pub struct TransferPriorEngine {
    /// Stack-to-CWE matrix keyed by lowercased stack tag.
    stack_matrix: BTreeMap<String, Vec<StackCwePrior>>,
    /// Prior-art disclosure index keyed by `(program_id, cwe_id)`.
    prior_art: BTreeMap<(String, String), PriorArtSummary>,
    /// Bounded cross-program latent k-NN index.
    prototypes: LatentPrototypeIndex,
    /// RBF kernel bandwidth `sigma_knn` in SIGReg `R^64` space (default `4.0`).
    knn_bandwidth: f64,
}

impl Default for TransferPriorEngine {
    fn default() -> Self {
        let mut engine = Self {
            stack_matrix: BTreeMap::new(),
            prior_art: BTreeMap::new(),
            prototypes: LatentPrototypeIndex::default(),
            knn_bandwidth: 4.0,
        };
        engine.seed_builtin_owasp_fallback();
        engine
    }
}

impl TransferPriorEngine {
    /// Hydrates empirical stack-to-CWE priors from `boresight` (merges/overrides static fallback).
    pub fn hydrate_stack_priors<I>(&mut self, priors: I)
    where
        I: IntoIterator<Item = StackCwePrior>,
    {
        for mut entry in priors {
            entry.stack = entry.stack.trim().to_ascii_lowercase();
            entry.cwe_id = entry.cwe_id.trim().to_ascii_uppercase();
            entry.probability = sanitize_range(entry.probability, 1e-4, 1.0, 0.1);
            entry.median_payout_usd = sanitize_nonneg(entry.median_payout_usd, 500.0);
            entry.prior_art_density = sanitize_range(entry.prior_art_density, 0.0, 1.0, 0.2);
            if entry.stack.is_empty() || entry.cwe_id.is_empty() {
                continue;
            }
            let bucket = self.stack_matrix.entry(entry.stack.clone()).or_default();
            if let Some(existing) = bucket.iter_mut().find(|e| e.cwe_id == entry.cwe_id) {
                *existing = entry;
            } else {
                bucket.push(entry);
            }
        }
    }

    /// Hydrates program- or global-level prior-art disclosure records from `boresight`.
    pub fn hydrate_prior_art<I>(&mut self, summaries: I)
    where
        I: IntoIterator<Item = PriorArtSummary>,
    {
        for mut s in summaries {
            s.cwe_id = s.cwe_id.trim().to_ascii_uppercase();
            if s.program_id.is_empty() || s.cwe_id.is_empty() {
                continue;
            }
            self.prior_art
                .insert((s.program_id.clone(), s.cwe_id.clone()), s);
        }
    }

    /// Records a cross-program behavioral prototype into the bounded k-NN ring.
    pub fn record_prototype(&mut self, proto: LatentPrototype) {
        self.prototypes.push(proto);
    }

    /// Returns a shared reference to the underlying [`LatentPrototypeIndex`].
    #[must_use]
    pub fn prototype_index(&self) -> &LatentPrototypeIndex {
        &self.prototypes
    }

    /// Recommends ranked CWE priors for a cold-start asset on `current_program_id`, fusing
    /// `K`-nearest cross-program latent prototypes (`program_hash != current`) with the
    /// stack-to-CWE Empirical-Bayes matrix.
    #[must_use]
    pub fn recommend_cwe_priors(
        &self,
        current_program_id: &str,
        query_z: Option<&[f32; LATENT_DIM]>,
        technologies: &[String],
        k_neighbors: usize,
    ) -> Vec<CwePriorRecommendation> {
        let mut accum: BTreeMap<String, CweAccumulator> = BTreeMap::new();
        let norm_techs: Vec<String> = technologies
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        // 1. Stack-to-CWE empirical matrix contribution
        for tech in &norm_techs {
            if let Some(entries) = self.stack_matrix.get(tech) {
                for entry in entries {
                    let slot = accum.entry(entry.cwe_id.clone()).or_default();
                    let w = 0.5 + (1.0 + f64::from(entry.sample_count)).ln() * 0.15;
                    slot.prob_num += entry.probability * w;
                    slot.payout_num += entry.median_payout_usd * w;
                    slot.weight_den += w;
                    slot.from_stack = true;
                }
            }
        }

        // 2. Cross-program latent k-NN contribution (or stack-matched prototype transfer if z is None)
        let exclude_hash = blake3_prefix_u64(current_program_id.as_bytes());
        let two_sigma_sq = 2.0 * self.knn_bandwidth * self.knn_bandwidth;

        if let Some(qz) = query_z {
            let neighbors =
                self.prototypes
                    .query_cross_program_knn(current_program_id, qz, k_neighbors.max(1));
            for (sq_dist, proto) in neighbors {
                let rbf = (-sq_dist / two_sigma_sq).exp();
                let stack_overlap = jaccard_sorted_unique(&norm_techs, &proto.stack_tags);
                let validity_boost = if proto.outcome_valid { 2.0 } else { 0.25 };
                let weight = (rbf * (1.0 + stack_overlap) * validity_boost).max(1e-4);
                let clamped_log_payout =
                    sanitize_range(f64::from(proto.log_payout), 0.0, MAX_LOG_PAYOUT, 0.0);
                let payout = clamped_log_payout.exp().saturating_sub_f64(1.0);
                let p_sig = if proto.outcome_valid { 0.85 } else { 0.10 };
                accumulate_proto_cwes(&mut accum, &proto.cwe_ids, p_sig, payout, weight);
            }
        } else if !norm_techs.is_empty() {
            // Stack-only cross-program prototype transfer when Tier-1 embedding is unavailable.
            for proto in self.prototypes.ring.iter() {
                if proto.program_hash == exclude_hash {
                    continue;
                }
                let stack_overlap = jaccard_sorted_unique(&norm_techs, &proto.stack_tags);
                if stack_overlap <= 0.0 {
                    continue;
                }
                let validity_boost = if proto.outcome_valid { 1.8 } else { 0.2 };
                let weight = stack_overlap * validity_boost;
                let clamped_log_payout =
                    sanitize_range(f64::from(proto.log_payout), 0.0, MAX_LOG_PAYOUT, 0.0);
                let payout = clamped_log_payout.exp().saturating_sub_f64(1.0);
                let p_sig = if proto.outcome_valid { 0.82 } else { 0.10 };
                accumulate_proto_cwes(&mut accum, &proto.cwe_ids, p_sig, payout, weight);
            }
        }

        let mut ranked: Vec<CwePriorRecommendation> = accum
            .into_iter()
            .filter_map(|(cwe_id, a)| {
                if a.weight_den <= 1e-9 {
                    return None;
                }
                // Posterior probability boosted gently by cross-program support saturation.
                let base_p = sanitize_range(a.prob_num / a.weight_den, 0.01, 0.99, 0.10);
                let support_conf = a.weight_den / (a.weight_den + 1.5);
                let prior_probability = (base_p * (0.5 + 0.5 * support_conf)).clamp(0.01, 0.99);
                let expected_payout_usd =
                    sanitize_range(a.payout_num / a.weight_den, 50.0, 1e9, 250.0);
                let source = match (a.from_knn, a.from_stack) {
                    (true, true) => "knn_plus_stack",
                    (true, false) => "knn_transfer",
                    (false, true) => "stack_matrix",
                    (false, false) => "fallback",
                }
                .to_string();
                Some(CwePriorRecommendation {
                    cwe_id,
                    prior_probability,
                    expected_payout_usd,
                    support_weight: sanitize_nonneg(a.weight_den, 0.0),
                    source,
                })
            })
            .collect();

        ranked.sort_unstable_by(|a, b| {
            let score_a = a.prior_probability * (1.0 + a.expected_payout_usd / 1000.0).ln();
            let score_b = b.prior_probability * (1.0 + b.expected_payout_usd / 1000.0).ln();
            score_b
                .total_cmp(&score_a)
                .then_with(|| a.cwe_id.cmp(&b.cwe_id))
        });
        ranked
    }

    /// Computes a calibrated [`DuplicateRiskScore`] and human-readable `DuplicateRiskBanner`
    /// from local finding-key matches and `boresight` prior-art overlap.
    #[must_use]
    pub fn assess_duplicate_risk(
        &self,
        program_id: &str,
        cwe_id: &str,
        technologies: &[String],
        local_similar_findings: u32,
    ) -> DuplicateRiskScore {
        let cwe_up = cwe_id.trim().to_ascii_uppercase();
        let mut prior_matches = local_similar_findings;
        let mut refs: Vec<String> = Vec::new();
        let mut prog_art_signal = 0.0_f64;

        if let Some(pa) = self
            .prior_art
            .get(&(program_id.to_string(), cwe_up.clone()))
        {
            prior_matches = prior_matches.saturating_add(pa.disclosed_count);
            prog_art_signal = (f64::from(pa.disclosed_count)
                / (f64::from(pa.disclosed_count) + 3.0))
                .clamp(0.0, 0.95);
            refs.extend(pa.sample_refs.iter().take(3).cloned());
        } else if let Some(global_pa) = self.prior_art.get(&("global".to_string(), cwe_up.clone()))
        {
            prior_matches = prior_matches.saturating_add(global_pa.disclosed_count);
            prog_art_signal = (f64::from(global_pa.disclosed_count)
                / (f64::from(global_pa.disclosed_count) + 8.0))
                .clamp(0.0, 0.70);
            refs.extend(global_pa.sample_refs.iter().take(2).cloned());
        }

        // Stack-matrix baseline prior-art density for this CWE
        let mut stack_density = 0.0_f64;
        for tech in technologies {
            let key = tech.trim().to_ascii_lowercase();
            if let Some(entries) = self.stack_matrix.get(&key) {
                for e in entries {
                    if e.cwe_id == cwe_up && e.prior_art_density > stack_density {
                        stack_density = e.prior_art_density;
                    }
                }
            }
        }

        let local_signal = if local_similar_findings == 0 {
            0.0
        } else {
            (f64::from(local_similar_findings) / (f64::from(local_similar_findings) + 1.5))
                .clamp(0.0, 0.95)
        };

        // Noisy-OR probability fusion across independent duplicate signals
        let combined =
            1.0 - (1.0 - local_signal) * (1.0 - prog_art_signal) * (1.0 - 0.45 * stack_density);
        let risk = sanitize_range(combined, 0.0, 0.99, 0.0);

        let ref_note = if refs.is_empty() {
            String::new()
        } else {
            format!(" [refs: {}]", refs.join(", "))
        };

        let banner = if risk > 0.70 {
            format!(
                "HIGH DUPLICATE RISK ({:.0}%): {prior_matches} overlapping prior-art/local reports for {cwe_up}{ref_note} — verify novelty & impact delta before submitting",
                risk * 100.0
            )
        } else if risk >= 0.35 {
            format!(
                "MODERATE DUPLICATE RISK ({:.0}%): {prior_matches} related prior reports for {cwe_up}{ref_note}",
                risk * 100.0
            )
        } else {
            format!(
                "LOW DUPLICATE RISK ({:.0}%): {prior_matches} related prior reports for {cwe_up}",
                risk * 100.0
            )
        };

        DuplicateRiskScore {
            risk,
            banner,
            prior_art_matches: prior_matches,
        }
    }

    fn seed_builtin_owasp_fallback(&mut self) {
        let builtins = [
            ("graphql", "CWE-639", 0.42, 2400.0, 0.35, 40),
            ("graphql", "CWE-200", 0.35, 900.0, 0.55, 50),
            ("graphql", "CWE-862", 0.38, 2800.0, 0.30, 35),
            ("nextjs", "CWE-863", 0.36, 2200.0, 0.25, 25),
            ("nextjs", "CWE-918", 0.32, 3000.0, 0.30, 30),
            ("nextjs", "CWE-601", 0.28, 600.0, 0.50, 30),
            ("spring", "CWE-918", 0.35, 3200.0, 0.40, 45),
            ("spring", "CWE-502", 0.26, 5500.0, 0.35, 30),
            ("spring", "CWE-200", 0.34, 1100.0, 0.60, 55),
            ("oauth", "CWE-601", 0.45, 2500.0, 0.45, 60),
            ("oauth", "CWE-352", 0.34, 1800.0, 0.40, 45),
            ("jwt", "CWE-347", 0.32, 3800.0, 0.30, 35),
            ("wordpress", "CWE-79", 0.48, 500.0, 0.75, 90),
            ("wordpress", "CWE-89", 0.24, 2200.0, 0.50, 40),
            ("php", "CWE-89", 0.28, 2000.0, 0.55, 60),
            ("php", "CWE-22", 0.25, 2400.0, 0.45, 45),
            ("aws_s3", "CWE-284", 0.40, 1800.0, 0.55, 50),
            ("nginx", "CWE-22", 0.22, 1600.0, 0.50, 40),
            ("nginx", "CWE-444", 0.20, 4200.0, 0.30, 25),
            ("rails", "CWE-639", 0.40, 2100.0, 0.35, 45),
            ("django", "CWE-639", 0.36, 1900.0, 0.35, 40),
            ("fastapi", "CWE-639", 0.38, 2000.0, 0.28, 25),
            ("express", "CWE-918", 0.30, 2600.0, 0.35, 35),
            ("express", "CWE-1321", 0.26, 2200.0, 0.30, 30),
        ];

        self.hydrate_stack_priors(builtins.into_iter().map(
            |(stack, cwe_id, probability, median_payout_usd, prior_art_density, sample_count)| {
                StackCwePrior {
                    stack: stack.into(),
                    cwe_id: cwe_id.into(),
                    probability,
                    median_payout_usd,
                    prior_art_density,
                    sample_count,
                }
            },
        ));
    }
}

#[derive(Default)]
struct CweAccumulator {
    prob_num: f64,
    payout_num: f64,
    weight_den: f64,
    knn_support: f64,
    from_knn: bool,
    from_stack: bool,
}

trait SaturatingSubF64 {
    fn saturating_sub_f64(self, rhs: f64) -> f64;
}

impl SaturatingSubF64 for f64 {
    fn saturating_sub_f64(self, rhs: f64) -> f64 {
        (self - rhs).max(0.0)
    }
}

fn sq_l2_distance_64(a: &[f32; LATENT_DIM], b: &[f32]) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..LATENT_DIM {
        let ai = f64::from(a[i]);
        let bi = f64::from(b[i]);
        if !ai.is_finite() || !bi.is_finite() {
            return 1e9;
        }
        let diff = ai - bi;
        sum += diff * diff;
    }
    if sum.is_finite() {
        sum
    } else {
        1e9
    }
}

fn accumulate_proto_cwes(
    accum: &mut BTreeMap<String, CweAccumulator>,
    cwe_ids: &[String],
    p_sig: f64,
    payout: f64,
    weight: f64,
) {
    let payout_w = payout.max(250.0) * weight;
    let prob_w = p_sig * weight;
    if cwe_ids.len() == 1 {
        let cwe = cwe_ids[0].trim().to_ascii_uppercase();
        if !cwe.is_empty() {
            let slot = accum.entry(cwe).or_default();
            slot.prob_num += prob_w;
            slot.payout_num += payout_w;
            slot.weight_den += weight;
            slot.knn_support += weight;
            slot.from_knn = true;
        }
        return;
    }
    let unique_cwes: BTreeSet<String> = cwe_ids
        .iter()
        .map(|c| c.trim().to_ascii_uppercase())
        .filter(|c| !c.is_empty())
        .collect();
    for cwe in unique_cwes {
        let slot = accum.entry(cwe).or_default();
        slot.prob_num += prob_w;
        slot.payout_num += payout_w;
        slot.weight_den += weight;
        slot.knn_support += weight;
        slot.from_knn = true;
    }
}

/// Zero-allocation two-pointer Jaccard similarity over two already-sorted, deduplicated slices.
#[inline]
fn jaccard_sorted_unique(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut inter = 0_usize;
    while i < a.len() && j < b.len() {
        match a[i].as_str().cmp(b[j].as_str()) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        ((inter as f64) / (union as f64)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prototype_z(seed: f32) -> [f32; LATENT_DIM] {
        let mut z = [0.0_f32; LATENT_DIM];
        for (i, slot) in z.iter_mut().enumerate() {
            *slot = seed + (i as f32) * 0.01;
        }
        z
    }

    #[test]
    fn cross_program_knn_transfers_cwe_639_to_cold_start_program_b() {
        let mut engine = TransferPriorEngine::default();
        let stack_x = vec!["custom-stack-x".to_string()];

        // Seed 20 Stack-X -> CWE-639 valid prototypes on Program A
        for i in 0..20 {
            let z = prototype_z(1.0 + (i as f32) * 0.005);
            engine.record_prototype(LatentPrototype::new(
                "hackerone:program_a",
                z,
                vec!["CWE-639".into()],
                stack_x.clone(),
                true,
                3500.0,
                1_700_000_000 + i,
            ));
        }

        // Cold-start Program B with matching Stack-X and latent vector must rank CWE-639 #1
        let query_z = prototype_z(1.02);
        let recs = engine.recommend_cwe_priors("hackerone:program_b", Some(&query_z), &stack_x, 8);
        assert!(!recs.is_empty());
        assert_eq!(recs[0].cwe_id, "CWE-639");
        assert!(recs[0].prior_probability > 0.65);
        assert_eq!(recs[0].source, "knn_transfer");

        // Program A itself must NOT match its own prototypes in cross-program k-NN
        let self_neighbors =
            engine
                .prototype_index()
                .query_cross_program_knn("hackerone:program_a", &query_z, 8);
        assert!(self_neighbors.is_empty());
    }

    #[test]
    fn high_prior_art_overlap_flags_duplicate_risk_above_075() {
        let mut engine = TransferPriorEngine::default();
        engine.hydrate_prior_art([PriorArtSummary {
            program_id: "hackerone:flagship".into(),
            cwe_id: "CWE-79".into(),
            stack_or_rule: "wordpress".into(),
            disclosed_count: 14,
            sample_refs: vec!["h1#123456".into(), "h1#234567".into()],
        }]);

        let score =
            engine.assess_duplicate_risk("hackerone:flagship", "CWE-79", &["wordpress".into()], 1);
        assert!(
            score.risk > 0.75,
            "expected high duplicate risk > 0.75, got {}",
            score.risk
        );
        assert!(score.banner.contains("HIGH DUPLICATE RISK"));
        assert!(score.banner.contains("h1#123456"));
        assert_eq!(score.prior_art_matches, 15);
    }

    #[test]
    fn prototype_ring_enforces_bounded_capacity() {
        let mut idx = LatentPrototypeIndex::with_capacity(32);
        for i in 0..100 {
            idx.push(LatentPrototype::new(
                &format!("h1:p{i}"),
                prototype_z(i as f32 * 0.01),
                vec!["CWE-918".into()],
                vec!["spring".into()],
                true,
                1000.0,
                i,
            ));
        }
        assert_eq!(idx.len(), 32);
    }

    #[test]
    fn hydrate_stack_priors_overrides_builtins_and_sanitizes_values() {
        let mut engine = TransferPriorEngine::default();
        engine.hydrate_stack_priors([
            StackCwePrior {
                stack: "  GraphQL ".into(),
                cwe_id: " cwe-639 ".into(),
                probability: 0.91,
                median_payout_usd: 9_500.0,
                prior_art_density: 0.12,
                sample_count: 120,
            },
            StackCwePrior {
                stack: "custom-wasm".into(),
                cwe_id: "cwe-787".into(),
                probability: f64::NAN,
                median_payout_usd: f64::NEG_INFINITY,
                prior_art_density: 5.0,
                sample_count: 10,
            },
            StackCwePrior {
                stack: "   ".into(),
                cwe_id: "CWE-79".into(),
                probability: 0.5,
                median_payout_usd: 500.0,
                prior_art_density: 0.5,
                sample_count: 1,
            },
        ]);

        let recs = engine.recommend_cwe_priors(
            "h1:cold",
            None,
            &["graphql".into(), "custom-wasm".into()],
            4,
        );
        let cwe639 = recs
            .iter()
            .find(|r| r.cwe_id == "CWE-639")
            .expect("CWE-639 present");
        assert!((cwe639.expected_payout_usd - 9_500.0).abs() < 1e-6);
        let cwe787 = recs
            .iter()
            .find(|r| r.cwe_id == "CWE-787")
            .expect("CWE-787 present");
        assert!(cwe787.prior_probability.is_finite() && cwe787.expected_payout_usd.is_finite());
    }

    #[test]
    fn zero_norm_tied_knn_deterministic_tie_breaking_and_snapshot_validation() {
        let mut idx = LatentPrototypeIndex::with_capacity(64);
        assert!(idx.is_empty());

        // Reject wrong-dim and non-finite prototypes
        idx.push(LatentPrototype {
            z: vec![0.0_f32; 16],
            cwe_ids: vec!["CWE-79".into()],
            stack_tags: vec!["php".into()],
            outcome_valid: true,
            log_payout: 5.0,
            program_hash: 1,
            recorded_at_unix: 100,
        });
        let mut nan_z = [0.0_f32; LATENT_DIM];
        nan_z[3] = f32::NAN;
        idx.push(LatentPrototype::new(
            "h1:nan",
            nan_z,
            vec!["CWE-79".into()],
            vec!["php".into()],
            true,
            1000.0,
            100,
        ));
        assert!(idx.is_empty(), "invalid/NaN prototypes must be rejected");

        // Insert 4 identical zero-norm prototypes at different timestamps & programs
        let zero = [0.0_f32; LATENT_DIM];
        idx.push(LatentPrototype::new(
            "h1:p_old",
            zero,
            vec!["CWE-1".into()],
            vec!["s".into()],
            true,
            500.0,
            1_000,
        ));
        idx.push(LatentPrototype::new(
            "h1:p_new_a",
            zero,
            vec!["CWE-2".into()],
            vec!["s".into()],
            true,
            500.0,
            2_000,
        ));
        idx.push(LatentPrototype::new(
            "h1:p_new_b",
            zero,
            vec!["CWE-3".into()],
            vec!["s".into()],
            true,
            500.0,
            2_000,
        ));
        idx.push(LatentPrototype::new(
            "h1:p_newest",
            zero,
            vec!["CWE-4".into()],
            vec!["s".into()],
            true,
            500.0,
            3_000,
        ));

        assert_eq!(idx.snapshot().len(), 4);
        assert!(idx
            .query_cross_program_knn("h1:target", &zero, 0)
            .is_empty());

        let first = idx.query_cross_program_knn("h1:target", &zero, 3);
        let second = idx.query_cross_program_knn("h1:target", &zero, 3);
        assert_eq!(first.len(), 3);
        // Must break ties deterministically: newest timestamp first, then ascending program_hash
        assert_eq!(first[0].1.recorded_at_unix, 3_000);
        assert_eq!(first[1].1.recorded_at_unix, 2_000);
        assert_eq!(first[2].1.recorded_at_unix, 2_000);
        assert!(first[1].1.program_hash <= first[2].1.program_hash);
        assert_eq!(
            first.iter().map(|(_, p)| &p.cwe_ids).collect::<Vec<_>>(),
            second.iter().map(|(_, p)| &p.cwe_ids).collect::<Vec<_>>()
        );
    }

    #[test]
    fn extreme_log_payout_and_duplicate_tags_never_overflow_or_inflate_jaccard() {
        let mut engine = TransferPriorEngine::default();
        // Inject extreme deserialized log_payout = 1000.0 (would exp() -> +Inf without clamp)
        engine.record_prototype(LatentPrototype {
            z: prototype_z(0.5).to_vec(),
            cwe_ids: vec!["CWE-918".into(), "cwe-918".into()],
            stack_tags: vec!["custom".into(); 10],
            outcome_valid: true,
            log_payout: 1_000.0,
            program_hash: blake3_prefix_u64(b"h1:source"),
            recorded_at_unix: 1_700_000_000,
        });

        let qz = prototype_z(0.5);
        let single_tag = engine.recommend_cwe_priors("h1:dest", Some(&qz), &["custom".into()], 4);
        let dup_tags =
            engine.recommend_cwe_priors("h1:dest", Some(&qz), &vec!["custom".into(); 10], 4);
        assert_eq!(single_tag.len(), 1);
        assert_eq!(dup_tags.len(), 1);
        assert!(single_tag[0].expected_payout_usd.is_finite());
        assert!(
            (single_tag[0].support_weight - dup_tags[0].support_weight).abs() < 1e-12,
            "duplicate tags must not inflate Jaccard/support_weight: single={}, dup={}",
            single_tag[0].support_weight,
            dup_tags[0].support_weight
        );

        // Stack-only transfer (query_z = None) must also stay finite and ignore duplicate tags
        let none_single = engine.recommend_cwe_priors("h1:dest", None, &["custom".into()], 4);
        let none_dup = engine.recommend_cwe_priors("h1:dest", None, &vec!["custom".into(); 10], 4);
        assert!(none_single[0].expected_payout_usd.is_finite());
        assert!((none_single[0].support_weight - none_dup[0].support_weight).abs() < 1e-12);
    }

    #[test]
    fn duplicate_risk_covers_global_fallback_and_all_banner_levels() {
        let mut engine = TransferPriorEngine::default();
        engine.hydrate_prior_art([PriorArtSummary {
            program_id: "global".into(),
            cwe_id: "CWE-918".into(),
            stack_or_rule: "spring".into(),
            disclosed_count: 10,
            sample_refs: vec!["cve-2025-0001".into()],
        }]);

        let low = engine.assess_duplicate_risk("h1:new", "CWE-999", &[], 0);
        assert!(low.risk < 0.35 && low.banner.contains("LOW DUPLICATE RISK"));

        let med = engine.assess_duplicate_risk("h1:new", "CWE-918", &["spring".into()], 0);
        assert!(
            (0.35..=0.70).contains(&med.risk) && med.banner.contains("MODERATE DUPLICATE RISK"),
            "got risk={}, banner={}",
            med.risk,
            med.banner
        );
        assert!(med.banner.contains("cve-2025-0001"));
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn prop_transfer_recommendations_and_dup_risk_always_finite_and_bounded(
                bounty in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), -100.0_f64..1e9_f64],
                local_hits in 0_u32..50_u32,
                tag_repeat in 1_usize..6_usize,
                valid in any::<bool>(),
            ) {
                let mut engine = TransferPriorEngine::default();
                let tags = vec!["graphql".to_string(); tag_repeat];
                engine.record_prototype(LatentPrototype::new(
                    "h1:src",
                    prototype_z(0.25),
                    vec!["CWE-639".into()],
                    tags.clone(),
                    valid,
                    bounty,
                    1_700_000_000,
                ));
                let qz = prototype_z(0.25);
                let recs = engine.recommend_cwe_priors("h1:dst", Some(&qz), &tags, 4);
                prop_assert!(!recs.is_empty());
                for r in &recs {
                    prop_assert!(r.prior_probability.is_finite() && (0.01..=0.99).contains(&r.prior_probability));
                    prop_assert!(r.expected_payout_usd.is_finite() && r.expected_payout_usd >= 50.0);
                    prop_assert!(r.support_weight.is_finite() && r.support_weight > 0.0);
                }
                let dup = engine.assess_duplicate_risk("h1:dst", "CWE-639", &tags, local_hits);
                prop_assert!(dup.risk.is_finite() && (0.0..=0.99).contains(&dup.risk));
                prop_assert!(!dup.banner.is_empty());
            }
        }
    }

    #[test]
    fn bounded_k_heap_and_two_pointer_jaccard_match_reference_bruteforce() {
        let mut engine = TransferPriorEngine::default();
        for i in 0..300_i64 {
            let mut z = [0.0_f32; LATENT_DIM];
            for (d, slot) in z.iter_mut().enumerate() {
                *slot = ((i % 17) as f32) * 0.1 + (d as f32) * 0.01;
            }
            let tags = match i % 4 {
                0 => vec!["graphql".into(), "nextjs".into()],
                1 => vec!["spring".into(), "kafka".into(), "graphql".into()],
                2 => vec!["rust".into()],
                _ => vec!["nextjs".into(), "envoy".into()],
            };
            let cwes = if i % 3 == 0 {
                vec!["CWE-639".into(), "CWE-862".into()]
            } else {
                vec!["CWE-918".into()]
            };
            engine.record_prototype(LatentPrototype::new(
                &format!("h1:prog_{}", i % 10),
                z,
                cwes,
                tags,
                i % 2 == 0,
                500.0 + (i as f64) * 10.0,
                1_700_000_000 + (i % 50),
            ));
        }

        let qz = prototype_z(0.5);
        let k = 8;
        let heap_res = engine
            .prototype_index()
            .query_cross_program_knn("h1:prog_0", &qz, k);
        assert_eq!(heap_res.len(), k);

        // Reference brute-force sort over snapshot
        let exclude = blake3_prefix_u64(b"h1:prog_0");
        let snap = engine.prototype_index().snapshot();
        let mut brute: Vec<(f64, usize, &LatentPrototype)> = snap
            .iter()
            .enumerate()
            .filter(|(_, p)| p.program_hash != exclude)
            .map(|(idx, p)| (sq_l2_distance_64(&qz, &p.z), idx, p))
            .collect();
        brute.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| b.2.recorded_at_unix.cmp(&a.2.recorded_at_unix))
                .then_with(|| a.2.program_hash.cmp(&b.2.program_hash))
                .then_with(|| a.1.cmp(&b.1))
        });
        brute.truncate(k);

        for (got, exp) in heap_res.iter().zip(brute.iter()) {
            assert!((got.0 - exp.0).abs() < 1e-12);
            assert_eq!(got.1, exp.2);
        }

        // Verify two-pointer sorted Jaccard parity with BTreeSet reference across all edge cases.
        let a: Vec<String> = vec!["alpha".into(), "gamma".into(), "zeta".into()];
        let b: Vec<String> = vec!["beta".into(), "gamma".into(), "omega".into(), "zeta".into()];
        assert!((jaccard_sorted_unique(&a, &b) - (2.0 / 5.0)).abs() < 1e-12);
        assert_eq!(jaccard_sorted_unique(&[], &b), 0.0);
        assert_eq!(jaccard_sorted_unique(&a, &[]), 0.0);

        // Verify query_z = None with empty technologies skips prototype scan cleanly.
        assert!(engine
            .recommend_cwe_priors("h1:prog_0", None, &[], 8)
            .is_empty());
        let stack_recs =
            engine.recommend_cwe_priors("h1:prog_0", None, &["graphql".into(), "envoy".into()], 8);
        assert!(!stack_recs.is_empty());
    }
}
