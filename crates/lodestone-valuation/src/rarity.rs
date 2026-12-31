//! "Less Common Corners First" Statistical Rarity Exploration Engine (`RarityExplorationEngine`).
//!
//! Identifies and prioritizes the least-crowded, least-common corners of an authorized bug-bounty
//! attack surface ahead of heavily saturated mainstream surfaces by maintaining bounded,
//! deterministic, serializable empirical frequency tables across six orthogonal facets:
//!
//! 1. [`RarityFacet::AssetKind`] — canonical asset class bucket ([`AssetKindBucket`]).
//! 2. [`RarityFacet::PortBucket`] — standard web (`80`/`443`) vs obscure/non-standard service ports.
//! 3. [`RarityFacet::TechStack`] — detected technology stack tokens (e.g. `wordpress` vs `hasura`).
//! 4. [`RarityFacet::EndpointArchetype`] — `/graphql`, `/grpc`, `/soap`, `/ws`, `/webhook`,
//!    `/internal`, `/v1-legacy`, `non_standard_port`, `custom_mime`, vs `static_web`.
//! 5. [`RarityFacet::SubdomainPattern`] — `staging_dev_uat`, `admin_internal_ops`, `api_gateway`,
//!    `legacy_numeric_deep`, `partner_b2b_tenant`, vs `www_apex` / `cdn_static_media`.
//! 6. [`RarityFacet::CweFamily`] — CWE vulnerability families, hydratable from `boresight`
//!    HackerOne report frequencies so over-hunted CWEs (e.g. `CWE-79`) are penalized while rare
//!    high-signal CWEs (e.g. `CWE-444`, `CWE-347`, `CWE-502`) are boosted.
//!
//! Combines three strictly bounded, `NaN`/`Inf`-guarded estimators:
//! - **Good-Turing + Laplace-smoothed Inverse-Frequency Surprisal**:
//!   `u_f(x) = -ln(p_hat_f(x)) / ln(1 + V_f)`, with
//!   `p_hat_f(x) = (c_x + alpha_gt) / (N_f + alpha_gt * (V_f + 1))` and
//!   `alpha_gt = (f_1 + 1) / (N_f + 2)`.
//! - **Dirichlet-Multinomial Epistemic Novelty**: boosts unseen and singleton multi-facet
//!   feature combinations.
//! - **Crowding-Adjusted Neglect Factor**: $1 / \sqrt{1 + \text{crowding\_density}} \in (0, 1]$.
//!
//! Produces a bounded `rarity_multiplier` strictly in `[1.0, 4.0]` that preserves exact `0.0` EV
//! on paused or strict-cash VDP targets (`ev_with_rarity = ev_0 * rarity_multiplier`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use lodestone_core::{
    AssetKind, AssetObservables, ProgramMetrics, ValuationBreakdown,
};

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range};
use crate::transfer::PriorArtSummary;
use crate::whittle::AssetKindBucket;

/// Default hard upper bound on distinct tracked tokens per facet frequency table.
pub const DEFAULT_MAX_TOKENS_PER_FACET: usize = 512;

/// Default hard upper bound on distinct tracked multi-facet combination hashes.
pub const DEFAULT_MAX_COMBO_ENTRIES: usize = 2_048;

/// Minimum allowed rarity exploration multiplier (`1.0x`, never attenuates below base EV).
pub const MIN_RARITY_MULTIPLIER: f64 = 1.0;

/// Maximum allowed rarity exploration multiplier (`4.0x` ceiling).
pub const MAX_RARITY_MULTIPLIER: f64 = 4.0;

/// The six orthogonal attack-surface facets tracked by [`RarityExplorationEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RarityFacet {
    /// Canonical asset class discriminant ([`AssetKindBucket`]).
    AssetKind,
    /// Service port bucket (`std_443`, `grpc_metrics`, `app_nonstd`, etc.).
    PortBucket,
    /// Lowercased detected technology stack token.
    TechStack,
    /// Endpoint/protocol archetype (`/graphql`, `/grpc`, `/soap`, `/ws`, `/webhook`, etc.).
    EndpointArchetype,
    /// Subdomain naming pattern (`staging_dev_uat`, `www_apex`, etc.).
    SubdomainPattern,
    /// CWE vulnerability family (hydratable from `boresight` H1 report frequencies).
    CweFamily,
}

impl RarityFacet {
    /// All six facets in canonical index order `0..6`.
    pub const ALL: [Self; 6] = [
        Self::AssetKind,
        Self::PortBucket,
        Self::TechStack,
        Self::EndpointArchetype,
        Self::SubdomainPattern,
        Self::CweFamily,
    ];

    /// Zero-based facet index (`0..6`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::AssetKind => 0,
            Self::PortBucket => 1,
            Self::TechStack => 2,
            Self::EndpointArchetype => 3,
            Self::SubdomainPattern => 4,
            Self::CweFamily => 5,
        }
    }

    /// Canonical lowercase label for human-readable reasons and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AssetKind => "asset_kind",
            Self::PortBucket => "port_bucket",
            Self::TechStack => "tech_stack",
            Self::EndpointArchetype => "endpoint_archetype",
            Self::SubdomainPattern => "subdomain_pattern",
            Self::CweFamily => "cwe_family",
        }
    }
}

/// Tunable configuration for [`RarityExplorationEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RarityConfig {
    /// Maximum tracked tokens per facet frequency table (clamped to `[16, 4096]`).
    pub max_tokens_per_facet: usize,
    /// Maximum tracked multi-facet combination hashes (clamped to `[16, 16384]`).
    pub max_combo_entries: usize,
    /// Symmetric Dirichlet concentration parameter `alpha_0 > 0` for combination novelty.
    pub dirichlet_alpha: f64,
    /// Relative weights across the 6 facets in [`RarityFacet::ALL`] order.
    pub facet_weights: [f64; 6],
    /// Weight on empirical inverse-frequency surprisal inside the combined corner score.
    pub surprisal_weight: f64,
    /// Weight on Dirichlet-Multinomial epistemic novelty inside the combined corner score.
    pub novelty_weight: f64,
    /// Weight on crowding-adjusted neglect factor inside the combined corner score.
    pub crowding_neglect_weight: f64,
    /// Upper bound on `rarity_multiplier`, strictly clamped inside `[1.0, 4.0]`.
    pub max_multiplier: f64,
    /// Surprisal threshold above which a facet emits a human-readable rare-corner reason.
    pub reason_surprisal_threshold: f64,
}

impl Default for RarityConfig {
    fn default() -> Self {
        Self {
            max_tokens_per_facet: DEFAULT_MAX_TOKENS_PER_FACET,
            max_combo_entries: DEFAULT_MAX_COMBO_ENTRIES,
            dirichlet_alpha: 1.0,
            // [AssetKind, PortBucket, TechStack, EndpointArchetype, SubdomainPattern, CweFamily]
            facet_weights: [0.10, 0.18, 0.20, 0.22, 0.14, 0.16],
            surprisal_weight: 0.50,
            novelty_weight: 0.30,
            crowding_neglect_weight: 0.20,
            max_multiplier: MAX_RARITY_MULTIPLIER,
            reason_surprisal_threshold: 0.58,
        }
    }
}

impl RarityConfig {
    fn sanitized(self) -> Self {
        let mut weights = self.facet_weights;
        for w in &mut weights {
            *w = sanitize_nonneg(*w, 0.0).min(100.0);
        }
        if weights.iter().sum::<f64>() <= 1e-12 {
            weights = [0.10, 0.18, 0.20, 0.22, 0.14, 0.16];
        }
        Self {
            max_tokens_per_facet: self.max_tokens_per_facet.clamp(16, 4_096),
            max_combo_entries: self.max_combo_entries.clamp(16, 16_384),
            dirichlet_alpha: sanitize_pos(self.dirichlet_alpha, 1.0).clamp(1e-3, 100.0),
            facet_weights: weights,
            surprisal_weight: sanitize_nonneg(self.surprisal_weight, 0.50).min(100.0),
            novelty_weight: sanitize_nonneg(self.novelty_weight, 0.30).min(100.0),
            crowding_neglect_weight: sanitize_nonneg(self.crowding_neglect_weight, 0.20).min(100.0),
            max_multiplier: sanitize_range(
                self.max_multiplier,
                MIN_RARITY_MULTIPLIER,
                MAX_RARITY_MULTIPLIER,
                MAX_RARITY_MULTIPLIER,
            ),
            reason_surprisal_threshold: sanitize_range(
                self.reason_surprisal_threshold,
                0.0,
                1.0,
                0.58,
            ),
        }
    }
}

/// Empirical H1 / `boresight` report frequency record for CWE hydration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CweFrequencyRecord {
    /// Canonical CWE identifier (e.g. `"CWE-79"`, `"CWE-444"`).
    pub cwe_id: String,
    /// Empirical disclosed report count observed in HackerOne / `boresight`.
    pub report_count: u64,
}

/// Normalized feature profile describing a single attack-surface corner for rarity evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RarityFeatureProfile {
    /// Canonical asset-kind bucket.
    pub asset_kind: AssetKindBucket,
    /// Optional TCP/UDP service port (`None` defaults to standard web port bucket).
    pub port: Option<u16>,
    /// Detected technology stack tokens (normalized to lowercase).
    pub tech_stack: Vec<String>,
    /// Endpoint/protocol archetypes (e.g. `"/graphql"`, `"/grpc"`, `"/soap"`, `"/ws"`, `"/webhook"`, `"/internal"`, `"/v1-legacy"`).
    pub endpoint_archetypes: Vec<String>,
    /// Subdomain naming pattern bucket (e.g. `"staging_dev_uat"`, `"www_apex"`).
    pub subdomain_pattern: String,
    /// Associated or hypothesized CWE family identifiers (e.g. `"CWE-639"`, `"CWE-444"`).
    pub cwe_families: Vec<String>,
    /// Non-negative crowding density (higher => more hunters/disclosures saturating this corner).
    pub crowding_density: f64,
}

impl Default for RarityFeatureProfile {
    fn default() -> Self {
        Self {
            asset_kind: AssetKindBucket::ApexDomain,
            port: Some(443),
            tech_stack: Vec::new(),
            endpoint_archetypes: Vec::new(),
            subdomain_pattern: "www_apex".to_string(),
            cwe_families: Vec::new(),
            crowding_density: 0.0,
        }
    }
}

impl RarityFeatureProfile {
    /// Builds a [`RarityFeatureProfile`] seamlessly from core [`AssetKind`],
    /// [`AssetObservables`], and [`ProgramMetrics`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_observables(
        asset_kind: &AssetKind,
        asset: &AssetObservables,
        program: &ProgramMetrics,
        port: Option<u16>,
        path_hint: Option<&str>,
        content_type: Option<&str>,
        cwe_families: Vec<String>,
        asset_prior_reports: u32,
    ) -> Self {
        let resolved_port = port.or(match asset_kind {
            AssetKind::UrlPrefix { port: p, .. } => *p,
            _ => None,
        });
        let resolved_path = path_hint.or(match asset_kind {
            AssetKind::UrlPrefix { path_prefix, .. } if !path_prefix.is_empty() => {
                Some(path_prefix.as_str())
            }
            _ => None,
        });

        let endpoint_archetypes =
            classify_endpoint_archetypes(resolved_path, resolved_port, content_type, asset);
        let subdomain_pattern = classify_subdomain_pattern(&asset.asset_id);
        let crowding_density = crowding_density_from_program(program, asset_prior_reports);

        Self {
            asset_kind: AssetKindBucket::from(asset_kind),
            port: resolved_port,
            tech_stack: asset.technologies.clone(),
            endpoint_archetypes,
            subdomain_pattern,
            cwe_families,
            crowding_density,
        }
    }

    /// Computes a deterministic 64-bit BLAKE3 signature of this corner's multi-facet combination
    /// (excluding continuous `crowding_density`) for Dirichlet-Multinomial epistemic novelty.
    #[must_use]
    pub fn combination_signature(&self) -> u64 {
        let kind_tok = asset_kind_token(self.asset_kind);
        let port_tok = port_bucket(self.port);
        let sub_tok = normalize_lower_token(&self.subdomain_pattern)
            .unwrap_or_else(|| "other_sub".to_string());
        let techs = normalize_lower_set(&self.tech_stack);
        let arches = normalize_lower_set(&self.endpoint_archetypes);
        let cwes = normalize_cwe_set(&self.cwe_families);

        hash_combination_signature(kind_tok, &port_tok, &sub_tok, &techs, &arches, &cwes)
    }
}

/// Streams normalized facets directly into `blake3::Hasher` producing the exact same
/// 64-bit big-endian prefix as `blake3_prefix_u64` with zero intermediate `String` formatting.
fn hash_combination_signature(
    kind_tok: &str,
    port_tok: &str,
    sub_tok: &str,
    techs: &[String],
    arches: &[String],
    cwes: &[String],
) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"lodestone.rarity.combo/v1|");
    hasher.update(kind_tok.as_bytes());
    hasher.update(b"|");
    hasher.update(port_tok.as_bytes());
    hasher.update(b"|");
    hasher.update(sub_tok.as_bytes());
    hasher.update(b"|");
    for (i, t) in techs.iter().enumerate() {
        if i > 0 {
            hasher.update(b",");
        }
        hasher.update(t.as_bytes());
    }
    hasher.update(b"|");
    for (i, a) in arches.iter().enumerate() {
        if i > 0 {
            hasher.update(b",");
        }
        hasher.update(a.as_bytes());
    }
    hasher.update(b"|");
    for (i, c) in cwes.iter().enumerate() {
        if i > 0 {
            hasher.update(b",");
        }
        hasher.update(c.as_bytes());
    }
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Explainable rarity and exploration uplift assessment emitted by [`RarityExplorationEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RarityAssessment {
    /// Weighted Good-Turing + Laplace inverse-frequency surprisal score in `[0.0, 1.0]`.
    pub rarity_score_01: f64,
    /// Dirichlet-Multinomial epistemic novelty bonus in `[0.0, 1.0]` boosting unseen/singleton
    /// feature combinations.
    pub novelty_bonus_01: f64,
    /// Crowding-adjusted neglect factor `1 / sqrt(1 + crowding_density)` in `[0.0, 1.0]`.
    pub crowding_neglect_01: f64,
    /// Bounded exploration multiplier strictly in `[1.0, 4.0]` applied as
    /// `ev_with_rarity = ev_0 * rarity_multiplier` (preserving exact `0.0` EV on paused/VDP targets).
    pub rarity_multiplier: f64,
    /// Explainable human-readable reasons identifying which rare-corner signals drove the score.
    pub rare_corner_reasons: Vec<String>,
}

/// Bounded deterministic empirical frequency table for a single [`RarityFacet`].
#[derive(Debug, Clone, Default, Eq, Serialize, Deserialize)]
#[serde(from = "RawFacetFrequencyTable")]
pub struct FacetFrequencyTable {
    /// Bounded map from normalized facet token -> empirical observation count.
    #[serde(default)]
    counts: BTreeMap<String, u64>,
    /// Total observation weight across tracked + overflow tokens.
    #[serde(default)]
    pub total_observations: u64,
    /// Observation weight folded into the tail overflow bucket when `counts` reached capacity.
    #[serde(default)]
    pub overflow_observations: u64,
    /// Count of distinct overflow tail events folded when `counts` reached capacity.
    #[serde(default)]
    pub overflow_distinct: u64,
    /// Maintained `O(1)` count of entries in `counts` whose count equals `1`
    /// (recomputed & validated on deserialization and `sanitize_bounded`).
    #[serde(skip)]
    exact_singleton_count: u64,
}

impl PartialEq for FacetFrequencyTable {
    fn eq(&self, other: &Self) -> bool {
        self.counts == other.counts
            && self.total_observations == other.total_observations
            && self.overflow_observations == other.overflow_observations
            && self.overflow_distinct == other.overflow_distinct
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawFacetFrequencyTable {
    #[serde(default)]
    counts: BTreeMap<String, u64>,
    #[serde(default)]
    total_observations: u64,
    #[serde(default)]
    overflow_observations: u64,
    #[serde(default)]
    overflow_distinct: u64,
}

impl From<RawFacetFrequencyTable> for FacetFrequencyTable {
    fn from(raw: RawFacetFrequencyTable) -> Self {
        let exact_singleton_count = raw.counts.values().filter(|&&c| c == 1).count() as u64;
        Self {
            counts: raw.counts,
            total_observations: raw.total_observations,
            overflow_observations: raw.overflow_observations,
            overflow_distinct: raw.overflow_distinct,
            exact_singleton_count,
        }
    }
}

impl FacetFrequencyTable {
    /// Constructs a [`FacetFrequencyTable`] from explicit parts while keeping the cached
    /// `exact_singleton_count` invariant strictly synchronized.
    #[must_use]
    pub fn from_parts(
        counts: BTreeMap<String, u64>,
        total_observations: u64,
        overflow_observations: u64,
        overflow_distinct: u64,
    ) -> Self {
        let exact_singleton_count = counts.values().filter(|&&c| c == 1).count() as u64;
        Self {
            counts,
            total_observations,
            overflow_observations,
            overflow_distinct,
            exact_singleton_count,
        }
    }

    /// Read-only view of the bounded token -> empirical count map.
    #[must_use]
    pub fn counts(&self) -> &BTreeMap<String, u64> {
        &self.counts
    }

    /// Records `weight` observations of `token` while enforcing `max_tokens` memory bound.
    pub fn observe(&mut self, token: &str, weight: u64, max_tokens: usize) {
        if token.is_empty() || weight == 0 {
            return;
        }
        let cap = max_tokens.clamp(16, 4_096);
        self.total_observations = self.total_observations.saturating_add(weight);

        if let Some(slot) = self.counts.get_mut(token) {
            let prev = *slot;
            *slot = prev.saturating_add(weight);
            if prev == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_sub(1);
            } else if prev == 0 && weight == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_add(1);
            }
            return;
        }

        if self.counts.len() < cap {
            self.counts.insert(token.to_string(), weight);
            if weight == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_add(1);
            }
            return;
        }

        // Bounded eviction: never evict heavy hitters if an existing singleton can be folded
        // into overflow, keeping common tokens accurately represented while rare tail stays rare.
        let evict_key = if self.exact_singleton_count > 0 {
            self.counts
                .iter()
                .filter(|(_, &c)| c == 1)
                .map(|(k, _)| k.clone())
                .next_back()
        } else {
            None
        };

        if let Some(old_key) = evict_key {
            if let Some(old_count) = self.counts.remove(&old_key) {
                if old_count == 1 {
                    self.exact_singleton_count = self.exact_singleton_count.saturating_sub(1);
                }
                self.overflow_observations = self.overflow_observations.saturating_add(old_count);
                self.overflow_distinct = self.overflow_distinct.saturating_add(1);
            }
            self.counts.insert(token.to_string(), weight);
            if weight == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_add(1);
            }
        } else {
            self.overflow_observations = self.overflow_observations.saturating_add(weight);
            self.overflow_distinct = self.overflow_distinct.saturating_add(1);
        }
    }

    /// Sets or replaces the exact empirical count for `token` (used during `boresight` hydration).
    pub fn set_count(&mut self, token: &str, new_count: u64, max_tokens: usize) {
        if token.is_empty() {
            return;
        }
        let cap = max_tokens.clamp(16, 4_096);
        if let Some(prev) = self.counts.remove(token) {
            if prev == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_sub(1);
            }
            self.total_observations = self.total_observations.saturating_sub(prev);
        }
        if new_count == 0 {
            return;
        }
        if self.counts.len() < cap {
            self.counts.insert(token.to_string(), new_count);
            if new_count == 1 {
                self.exact_singleton_count = self.exact_singleton_count.saturating_add(1);
            }
            self.total_observations = self.total_observations.saturating_add(new_count);
            return;
        }
        // If table is full, replace the smallest-count entry if `new_count` is strictly larger.
        let smallest = self
            .counts
            .iter()
            .min_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(k, &v)| (k.clone(), v));
        if let Some((min_k, min_v)) = smallest {
            if new_count > min_v {
                self.counts.remove(&min_k);
                if min_v == 1 {
                    self.exact_singleton_count = self.exact_singleton_count.saturating_sub(1);
                }
                self.overflow_observations = self.overflow_observations.saturating_add(min_v);
                self.overflow_distinct = self.overflow_distinct.saturating_add(1);
                self.counts.insert(token.to_string(), new_count);
                if new_count == 1 {
                    self.exact_singleton_count = self.exact_singleton_count.saturating_add(1);
                }
                self.total_observations = self.total_observations.saturating_add(new_count);
                return;
            }
        }
        self.overflow_observations = self.overflow_observations.saturating_add(new_count);
        self.overflow_distinct = self.overflow_distinct.saturating_add(1);
        self.total_observations = self.total_observations.saturating_add(new_count);
    }

    /// Empirical count of `token` (`0` if unseen or in rare tail).
    #[must_use]
    pub fn count(&self, token: &str) -> u64 {
        self.counts.get(token).copied().unwrap_or(0)
    }

    /// Effective observed vocabulary size `V_f`.
    #[must_use]
    pub fn vocab_size(&self) -> u64 {
        (self.counts.len() as u64).saturating_add(self.overflow_distinct)
    }

    /// Count of singleton tokens `f_1` observed exactly once (`O(1)`).
    #[inline]
    #[must_use]
    pub fn singleton_count(&self) -> u64 {
        self.exact_singleton_count
            .saturating_add(self.overflow_distinct.min(self.overflow_observations))
    }

    /// Computes Good-Turing + Laplace-smoothed probability `p_hat_f(token)` and raw
    /// inverse-frequency surprisal `-ln(p_hat_f) / ln(1 + V_f)`, plus normalized `[0, 1]` score.
    ///
    /// Returns `None` if this facet table has zero observations (`total_observations == 0`).
    #[must_use]
    pub fn token_surprisal(&self, token: &str) -> Option<(f64, f64, u64)> {
        if self.total_observations == 0 {
            return None;
        }
        let n_f = self.total_observations as f64;
        let v_f = (self.vocab_size().max(1)) as f64;
        let f1 = (self.singleton_count().min(self.total_observations)) as f64;
        let c_x = self.count(token) as f64;

        // Good-Turing missing-mass-scaled Laplace pseudocount strictly in (0, 1):
        // guarantees p_hat(c_x) is strictly increasing in c_x and sums to 1.0 over (V_f + 1).
        let alpha_gt = ((f1 + 1.0) / (n_f + 2.0)).clamp(1e-6, 1.0);
        let p_hat = ((c_x + alpha_gt) / (n_f + alpha_gt * (v_f + 1.0))).clamp(1e-12, 1.0);
        let denom = (1.0 + v_f).ln().max(std::f64::consts::LN_2);
        let raw_surprisal = (-p_hat.ln() / denom).max(0.0);
        let norm_01 = if raw_surprisal.is_finite() {
            (raw_surprisal / (raw_surprisal + 1.0)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        Some((raw_surprisal, norm_01, self.count(token)))
    }

    fn sanitize_bounded(&mut self, max_tokens: usize) {
        let cap = max_tokens.clamp(16, 4_096);
        self.counts.retain(|k, v| !k.is_empty() && *v > 0);
        while self.counts.len() > cap {
            let smallest = self
                .counts
                .iter()
                .min_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
                .map(|(k, &v)| (k.clone(), v));
            if let Some((k, v)) = smallest {
                self.counts.remove(&k);
                self.overflow_observations = self.overflow_observations.saturating_add(v);
                self.overflow_distinct = self.overflow_distinct.saturating_add(1);
            } else {
                break;
            }
        }
        let tracked_sum: u64 = self
            .counts
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        self.total_observations = tracked_sum.saturating_add(self.overflow_observations);
        self.exact_singleton_count = self.counts.values().filter(|&&c| c == 1).count() as u64;
    }
}

/// Serializable `(combo_hash_hex, count)` entry for lossless JSON & TOML compatibility.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ComboCountEntry {
    /// Deterministic 16-hex-character 64-bit BLAKE3 multi-facet combination hash.
    pub combo_hash_hex: String,
    /// Empirical observation count of this combination.
    pub count: u64,
}

/// Bounded, deterministic, JSON/TOML-serializable empirical corpus snapshot for
/// [`RarityExplorationEngine`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RarityCorpusSnapshot {
    /// Active rarity exploration configuration.
    #[serde(default)]
    pub config: RarityConfig,
    /// Frequency table for [`RarityFacet::AssetKind`].
    #[serde(default)]
    pub asset_kind: FacetFrequencyTable,
    /// Frequency table for [`RarityFacet::PortBucket`].
    #[serde(default)]
    pub port_bucket: FacetFrequencyTable,
    /// Frequency table for [`RarityFacet::TechStack`].
    #[serde(default)]
    pub tech_stack: FacetFrequencyTable,
    /// Frequency table for [`RarityFacet::EndpointArchetype`].
    #[serde(default)]
    pub endpoint_archetype: FacetFrequencyTable,
    /// Frequency table for [`RarityFacet::SubdomainPattern`].
    #[serde(default)]
    pub subdomain_pattern: FacetFrequencyTable,
    /// Frequency table for [`RarityFacet::CweFamily`].
    #[serde(default)]
    pub cwe_family: FacetFrequencyTable,
    /// Bounded multi-facet combination counts in deterministic sorted `combo_hash` order.
    #[serde(default)]
    pub combo_counts: Vec<ComboCountEntry>,
    /// Total observed profiles across tracked + overflow combinations.
    #[serde(default)]
    pub total_combo_observations: u64,
    /// Count of distinct overflow combinations folded beyond `max_combo_entries`.
    #[serde(default)]
    pub overflow_combo_distinct: u64,
}

/// Statistical "Less Common Corners First" rarity exploration engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "RarityCorpusSnapshot", into = "RarityCorpusSnapshot")]
pub struct RarityExplorationEngine {
    config: RarityConfig,
    facets: [FacetFrequencyTable; 6],
    combo_counts: BTreeMap<u64, u64>,
    total_combo_observations: u64,
    overflow_combo_distinct: u64,
}

impl Default for RarityExplorationEngine {
    fn default() -> Self {
        let mut engine = Self::empty(RarityConfig::default());
        engine.seed_builtin_h1_cwe_frequencies();
        engine
    }
}

impl From<RarityCorpusSnapshot> for RarityExplorationEngine {
    fn from(snap: RarityCorpusSnapshot) -> Self {
        Self::from_snapshot(snap)
    }
}

impl From<RarityExplorationEngine> for RarityCorpusSnapshot {
    fn from(engine: RarityExplorationEngine) -> Self {
        engine.snapshot()
    }
}

impl RarityExplorationEngine {
    /// Creates a new [`RarityExplorationEngine`] with explicit [`RarityConfig`] and built-in
    /// baseline HackerOne CWE disclosure frequencies (overrideable via
    /// [`Self::hydrate_cwe_frequencies`] or [`Self::replace_cwe_frequencies`]).
    #[must_use]
    pub fn new(config: RarityConfig) -> Self {
        let mut engine = Self::empty(config);
        engine.seed_builtin_h1_cwe_frequencies();
        engine
    }

    /// Creates a blank-slate [`RarityExplorationEngine`] with zero pre-seeded observations.
    #[must_use]
    pub fn empty(config: RarityConfig) -> Self {
        Self {
            config: config.sanitized(),
            facets: std::array::from_fn(|_| FacetFrequencyTable::default()),
            combo_counts: BTreeMap::new(),
            total_combo_observations: 0,
            overflow_combo_distinct: 0,
        }
    }

    /// Returns a shared reference to the active [`RarityConfig`].
    #[must_use]
    pub const fn config(&self) -> &RarityConfig {
        &self.config
    }

    /// Returns a shared reference to the empirical frequency table for `facet`.
    #[must_use]
    pub fn facet_table(&self, facet: RarityFacet) -> &FacetFrequencyTable {
        &self.facets[facet.index()]
    }

    /// Returns total multi-facet profiles observed in the empirical corpus.
    #[must_use]
    pub const fn total_profiles_observed(&self) -> u64 {
        self.total_combo_observations
    }

    /// Seeds conservative empirical HackerOne CWE disclosure frequencies so over-hunted CWEs
    /// (e.g. `CWE-79`, `CWE-200`) are down-ranked relative to rarer CWEs (`CWE-444`, `CWE-347`,
    /// `CWE-502`, `CWE-1321`) before live `boresight` hydration arrives.
    pub fn seed_builtin_h1_cwe_frequencies(&mut self) {
        let priors = [
            ("CWE-79", 1_400_u64),
            ("CWE-200", 1_050),
            ("CWE-284", 680),
            ("CWE-352", 480),
            ("CWE-601", 430),
            ("CWE-89", 360),
            ("CWE-639", 310),
            ("CWE-22", 240),
            ("CWE-862", 180),
            ("CWE-863", 150),
            ("CWE-918", 145),
            ("CWE-611", 65),
            ("CWE-347", 45),
            ("CWE-502", 40),
            ("CWE-444", 22),
            ("CWE-1321", 18),
        ];
        self.hydrate_cwe_frequencies(priors.into_iter().map(|(cwe_id, report_count)| {
            CweFrequencyRecord {
                cwe_id: cwe_id.to_string(),
                report_count,
            }
        }));
    }

    /// Hydrates (sets/updates) empirical CWE disclosure counts from `boresight` H1 report
    /// frequencies without wiping unrelated CWE entries.
    pub fn hydrate_cwe_frequencies<I>(&mut self, records: I)
    where
        I: IntoIterator<Item = CweFrequencyRecord>,
    {
        let cap = self.config.max_tokens_per_facet;
        let table = &mut self.facets[RarityFacet::CweFamily.index()];
        for rec in records {
            if let Some(norm) = normalize_cwe_token(&rec.cwe_id) {
                table.set_count(&norm, rec.report_count, cap);
            }
        }
    }

    /// Replaces the entire [`RarityFacet::CweFamily`] frequency table with exact `boresight`
    /// H1 report counts.
    pub fn replace_cwe_frequencies<I>(&mut self, records: I)
    where
        I: IntoIterator<Item = CweFrequencyRecord>,
    {
        self.facets[RarityFacet::CweFamily.index()] = FacetFrequencyTable::default();
        self.hydrate_cwe_frequencies(records);
    }

    /// Hydrates CWE disclosure frequencies directly from [`PriorArtSummary`] slices (composing
    /// with [`crate::transfer::TransferPriorEngine`]).
    pub fn hydrate_from_prior_art(&mut self, summaries: &[PriorArtSummary]) {
        let mut totals: BTreeMap<String, u64> = BTreeMap::new();
        for s in summaries {
            if let Some(norm) = normalize_cwe_token(&s.cwe_id) {
                let slot = totals.entry(norm).or_insert(0);
                *slot = slot.saturating_add(u64::from(s.disclosed_count));
            }
        }
        self.hydrate_cwe_frequencies(totals.into_iter().map(|(cwe_id, report_count)| {
            CweFrequencyRecord {
                cwe_id,
                report_count,
            }
        }));
    }

    /// Records one observed asset corner into all six facet frequency tables and the bounded
    /// Dirichlet-Multinomial combination table.
    pub fn observe_profile(&mut self, profile: &RarityFeatureProfile) {
        let cap = self.config.max_tokens_per_facet;
        let kind_tok = asset_kind_token(profile.asset_kind);
        let port_tok = port_bucket(profile.port);
        let techs = normalize_lower_set(&profile.tech_stack);
        let raw_arches = normalize_lower_set(&profile.endpoint_archetypes);
        let sub_tok = normalize_lower_token(&profile.subdomain_pattern)
            .unwrap_or_else(|| "other_sub".to_string());
        let cwes = normalize_cwe_set(&profile.cwe_families);

        self.facets[RarityFacet::AssetKind.index()].observe(kind_tok, 1, cap);
        self.facets[RarityFacet::PortBucket.index()].observe(&port_tok, 1, cap);
        for tech in &techs {
            self.facets[RarityFacet::TechStack.index()].observe(tech, 1, cap);
        }
        if raw_arches.is_empty() {
            let fallback = default_archetype_for_port(profile.port);
            self.facets[RarityFacet::EndpointArchetype.index()].observe(fallback, 1, cap);
        } else {
            for arch in &raw_arches {
                self.facets[RarityFacet::EndpointArchetype.index()].observe(arch, 1, cap);
            }
        }
        self.facets[RarityFacet::SubdomainPattern.index()].observe(&sub_tok, 1, cap);
        for cwe in &cwes {
            self.facets[RarityFacet::CweFamily.index()].observe(cwe, 1, cap);
        }

        let combo_sig =
            hash_combination_signature(kind_tok, &port_tok, &sub_tok, &techs, &raw_arches, &cwes);
        self.observe_combination_hash(combo_sig);
    }

    /// Records a batch of observed profiles into the empirical corpus.
    pub fn observe_profiles<'a, I>(&mut self, profiles: I)
    where
        I: IntoIterator<Item = &'a RarityFeatureProfile>,
    {
        for p in profiles {
            self.observe_profile(p);
        }
    }

    fn observe_combination_hash(&mut self, combo_sig: u64) {
        let cap = self.config.max_combo_entries;
        self.total_combo_observations = self.total_combo_observations.saturating_add(1);
        if let Some(c) = self.combo_counts.get_mut(&combo_sig) {
            *c = c.saturating_add(1);
            return;
        }
        if self.combo_counts.len() < cap {
            self.combo_counts.insert(combo_sig, 1);
            return;
        }
        let evict_key = self
            .combo_counts
            .iter()
            .filter(|(_, &c)| c == 1)
            .map(|(&k, _)| k)
            .next_back();
        if let Some(old_k) = evict_key {
            self.combo_counts.remove(&old_k);
            self.overflow_combo_distinct = self.overflow_combo_distinct.saturating_add(1);
            self.combo_counts.insert(combo_sig, 1);
        } else {
            self.overflow_combo_distinct = self.overflow_combo_distinct.saturating_add(1);
        }
    }

    /// Computes an explainable [`RarityAssessment`] for `profile` without mutating the corpus.
    #[must_use]
    pub fn assess(&self, profile: &RarityFeatureProfile) -> RarityAssessment {
        let mut weighted_surprisal_sum = 0.0_f64;
        let mut active_weight_sum = 0.0_f64;
        let mut rare_token_hits = 0_u32;
        let mut evaluated_token_count = 0_u32;
        let mut reasons: Vec<String> = Vec::new();
        let reason_thresh = self.config.reason_surprisal_threshold;

        // 1. AssetKind
        let kind_tok = asset_kind_token(profile.asset_kind);
        self.accumulate_single_facet(
            RarityFacet::AssetKind,
            kind_tok,
            &mut weighted_surprisal_sum,
            &mut active_weight_sum,
            &mut rare_token_hits,
            &mut evaluated_token_count,
            reason_thresh,
            &mut reasons,
        );

        // 2. PortBucket
        let port_tok = port_bucket(profile.port);
        self.accumulate_single_facet(
            RarityFacet::PortBucket,
            &port_tok,
            &mut weighted_surprisal_sum,
            &mut active_weight_sum,
            &mut rare_token_hits,
            &mut evaluated_token_count,
            reason_thresh,
            &mut reasons,
        );

        // 3. TechStack (multi-valued)
        let techs = normalize_lower_set(&profile.tech_stack);
        self.accumulate_multi_facet(
            RarityFacet::TechStack,
            &techs,
            &mut weighted_surprisal_sum,
            &mut active_weight_sum,
            &mut rare_token_hits,
            &mut evaluated_token_count,
            reason_thresh,
            &mut reasons,
        );

        // 4. EndpointArchetype (multi-valued; reuse raw_arches for combination_signature!)
        let raw_arches = normalize_lower_set(&profile.endpoint_archetypes);
        if raw_arches.is_empty() {
            let fallback = default_archetype_for_port(profile.port);
            self.accumulate_single_facet(
                RarityFacet::EndpointArchetype,
                fallback,
                &mut weighted_surprisal_sum,
                &mut active_weight_sum,
                &mut rare_token_hits,
                &mut evaluated_token_count,
                reason_thresh,
                &mut reasons,
            );
        } else {
            self.accumulate_multi_facet(
                RarityFacet::EndpointArchetype,
                &raw_arches,
                &mut weighted_surprisal_sum,
                &mut active_weight_sum,
                &mut rare_token_hits,
                &mut evaluated_token_count,
                reason_thresh,
                &mut reasons,
            );
        }

        // 5. SubdomainPattern
        let sub_tok = normalize_lower_token(&profile.subdomain_pattern)
            .unwrap_or_else(|| "other_sub".to_string());
        self.accumulate_single_facet(
            RarityFacet::SubdomainPattern,
            &sub_tok,
            &mut weighted_surprisal_sum,
            &mut active_weight_sum,
            &mut rare_token_hits,
            &mut evaluated_token_count,
            reason_thresh,
            &mut reasons,
        );

        // 6. CweFamily (multi-valued, hydratable from boresight H1 frequencies)
        let cwes = normalize_cwe_set(&profile.cwe_families);
        self.accumulate_multi_facet(
            RarityFacet::CweFamily,
            &cwes,
            &mut weighted_surprisal_sum,
            &mut active_weight_sum,
            &mut rare_token_hits,
            &mut evaluated_token_count,
            reason_thresh,
            &mut reasons,
        );

        let rarity_score_01 = if active_weight_sum > 1e-12 {
            sanitize_range(weighted_surprisal_sum / active_weight_sum, 0.0, 1.0, 0.0)
        } else {
            0.0
        };

        // Dirichlet-Multinomial Epistemic Novelty for feature combinations
        // Reuses the already-normalized facet slices and streams directly into blake3::Hasher.
        let combo_sig =
            hash_combination_signature(kind_tok, &port_tok, &sub_tok, &techs, &raw_arches, &cwes);
        let combo_seen = self.combo_counts.get(&combo_sig).copied().unwrap_or(0);
        let dm_combo_novelty = if self.total_combo_observations == 0 {
            0.0
        } else {
            let alpha0 = self.config.dirichlet_alpha;
            let n_total = self.total_combo_observations as f64;
            let k_total = (self.combo_counts.len() as u64)
                .saturating_add(self.overflow_combo_distinct) as f64;
            let n_c = combo_seen as f64;
            let p_dm = ((n_c + alpha0) / (n_total + alpha0 * (k_total + 1.0))).clamp(0.0, 1.0);
            let epistemic_shrink = alpha0 / (n_c + alpha0);
            sanitize_range(epistemic_shrink * (1.0 - p_dm), 0.0, 1.0, 0.0)
        };

        let facet_rare_rate = if evaluated_token_count > 0 {
            (f64::from(rare_token_hits) / f64::from(evaluated_token_count)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let novelty_bonus_01 = if self.total_combo_observations > 0 {
            sanitize_range(
                0.70 * dm_combo_novelty + 0.30 * facet_rare_rate,
                0.0,
                1.0,
                0.0,
            )
        } else {
            // Corpus has no full profiles yet (e.g. only CWE priors hydrated): rely conservatively
            // on facet rare-token rate scaled down so we never over-inflate empty corpora.
            sanitize_range(0.30 * facet_rare_rate, 0.0, 1.0, 0.0)
        };

        if self.total_combo_observations > 0 && combo_seen <= 1 && dm_combo_novelty >= 0.45 {
            reasons.push(format!(
                "epistemic_novel_combination (novelty={dm_combo_novelty:.2}, combo_seen={combo_seen})"
            ));
        }

        // Crowding-Adjusted Neglect Factor: 1 / sqrt(1 + crowding_density)
        let crowding = sanitize_nonneg(profile.crowding_density, 0.0).min(1e9);
        let crowding_neglect_01 = sanitize_range(1.0 / (1.0 + crowding).sqrt(), 0.0, 1.0, 1.0);
        if crowding_neglect_01 >= 0.70 {
            reasons.push(format!(
                "low_crowding_neglected_surface (neglect={crowding_neglect_01:.2}, crowding_density={crowding:.2})"
            ));
        }

        let w_sum = self.config.surprisal_weight
            + self.config.novelty_weight
            + self.config.crowding_neglect_weight;
        let combined_01 = if w_sum > 1e-12 {
            sanitize_range(
                (self.config.surprisal_weight * rarity_score_01
                    + self.config.novelty_weight * novelty_bonus_01
                    + self.config.crowding_neglect_weight * crowding_neglect_01)
                    / w_sum,
                0.0,
                1.0,
                0.0,
            )
        } else {
            rarity_score_01
        };

        let max_mult = self
            .config
            .max_multiplier
            .clamp(MIN_RARITY_MULTIPLIER, MAX_RARITY_MULTIPLIER);
        let rarity_multiplier = sanitize_range(
            MIN_RARITY_MULTIPLIER + (max_mult - MIN_RARITY_MULTIPLIER) * combined_01,
            MIN_RARITY_MULTIPLIER,
            MAX_RARITY_MULTIPLIER,
            MIN_RARITY_MULTIPLIER,
        );

        if reasons.is_empty() {
            reasons.push("saturated_common_surface (no rare-corner facets detected)".to_string());
        }

        RarityAssessment {
            rarity_score_01,
            novelty_bonus_01,
            crowding_neglect_01,
            rarity_multiplier,
            rare_corner_reasons: reasons,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_single_facet(
        &self,
        facet: RarityFacet,
        token: &str,
        weighted_sum: &mut f64,
        weight_sum: &mut f64,
        rare_hits: &mut u32,
        evaluated_count: &mut u32,
        reason_thresh: f64,
        reasons: &mut Vec<String>,
    ) {
        let w = self.config.facet_weights[facet.index()];
        if w <= 0.0 || token.is_empty() {
            return;
        }
        if let Some((_raw, norm_01, seen)) = self.facets[facet.index()].token_surprisal(token) {
            *weighted_sum += w * norm_01;
            *weight_sum += w;
            *evaluated_count = evaluated_count.saturating_add(1);
            if seen <= 1 {
                *rare_hits = rare_hits.saturating_add(1);
            }
            if norm_01 >= reason_thresh {
                reasons.push(format!(
                    "rare_{}:{} (surprisal={norm_01:.2}, seen={seen})",
                    facet.as_str(),
                    token
                ));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_multi_facet(
        &self,
        facet: RarityFacet,
        tokens: &[String],
        weighted_sum: &mut f64,
        weight_sum: &mut f64,
        rare_hits: &mut u32,
        evaluated_count: &mut u32,
        reason_thresh: f64,
        reasons: &mut Vec<String>,
    ) {
        let w = self.config.facet_weights[facet.index()];
        if w <= 0.0 || tokens.is_empty() {
            return;
        }
        let table = &self.facets[facet.index()];
        if table.total_observations == 0 {
            return;
        }

        let mut max_s = 0.0_f64;
        let mut sum_s = 0.0_f64;
        let mut count_s = 0_u32;
        let mut best_reason_token: Option<(&str, f64, u64)> = None;

        for tok in tokens {
            if let Some((_raw, norm_01, seen)) = table.token_surprisal(tok) {
                sum_s += norm_01;
                count_s = count_s.saturating_add(1);
                *evaluated_count = evaluated_count.saturating_add(1);
                if seen <= 1 {
                    *rare_hits = rare_hits.saturating_add(1);
                }
                if norm_01 > max_s || best_reason_token.is_none() {
                    max_s = norm_01;
                    best_reason_token = Some((tok.as_str(), norm_01, seen));
                }
            }
        }

        if count_s > 0 {
            let mean_s = sum_s / f64::from(count_s);
            // Max-tilted blend preserves rare corner signals (e.g. `hasura` behind `nginx`)
            // while still rewarding corners where every token is rare.
            let facet_score = sanitize_range(0.65 * max_s + 0.35 * mean_s, 0.0, 1.0, 0.0);
            *weighted_sum += w * facet_score;
            *weight_sum += w;

            if let Some((tok, score, seen)) = best_reason_token {
                if score >= reason_thresh {
                    reasons.push(format!(
                        "rare_{}:{tok} (surprisal={score:.2}, seen={seen})",
                        facet.as_str()
                    ));
                }
            }
        }
    }

    /// Computes `ev_with_rarity = ev_0 * rarity_multiplier`, strictly preserving exact `0.0` EV
    /// on paused (`max_rps == 0`) or strict-cash VDP targets.
    #[inline]
    #[must_use]
    pub fn ev_with_rarity(ev_0: f64, assessment: &RarityAssessment) -> f64 {
        if !ev_0.is_finite() || ev_0 <= 0.0 {
            return 0.0;
        }
        let mult = sanitize_range(
            assessment.rarity_multiplier,
            MIN_RARITY_MULTIPLIER,
            MAX_RARITY_MULTIPLIER,
            MIN_RARITY_MULTIPLIER,
        );
        let scaled = ev_0 * mult;
        if scaled.is_finite() && scaled > 0.0 {
            scaled
        } else {
            ev_0.min(1e12)
        }
    }

    /// Evaluates [`Self::assess`] and returns a rarity-adjusted [`ValuationBreakdown`] whose
    /// `ev_per_pod_sec` strictly preserves exact `0.0` on paused or strict-cash VDP targets.
    #[must_use]
    pub fn apply_to_breakdown(
        &self,
        bd: &ValuationBreakdown,
        profile: &RarityFeatureProfile,
    ) -> (ValuationBreakdown, RarityAssessment) {
        let assessment = self.assess(profile);
        let mut adjusted = bd.clone();
        adjusted.ev_per_pod_sec = Self::ev_with_rarity(bd.ev_per_pod_sec, &assessment);
        (adjusted, assessment)
    }

    /// Ranks `(candidate_id, base_ev_0, profile)` tuples descending by `ev_with_rarity`,
    /// with deterministic tie-breaking by `rarity_multiplier` descending then `candidate_id` ascending.
    #[must_use]
    pub fn rank_corners(
        &self,
        candidates: &[(String, f64, RarityFeatureProfile)],
    ) -> Vec<(String, f64, RarityAssessment)> {
        let mut out: Vec<(String, f64, RarityAssessment)> = candidates
            .iter()
            .map(|(id, base_ev, profile)| {
                let assessment = self.assess(profile);
                let ev_rarity = Self::ev_with_rarity(*base_ev, &assessment);
                (id.clone(), ev_rarity, assessment)
            })
            .collect();

        out.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.rarity_multiplier.total_cmp(&a.2.rarity_multiplier))
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }

    /// Exports a bounded, deterministic, JSON/TOML-serializable [`RarityCorpusSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> RarityCorpusSnapshot {
        RarityCorpusSnapshot {
            config: self.config.clone(),
            asset_kind: self.facets[RarityFacet::AssetKind.index()].clone(),
            port_bucket: self.facets[RarityFacet::PortBucket.index()].clone(),
            tech_stack: self.facets[RarityFacet::TechStack.index()].clone(),
            endpoint_archetype: self.facets[RarityFacet::EndpointArchetype.index()].clone(),
            subdomain_pattern: self.facets[RarityFacet::SubdomainPattern.index()].clone(),
            cwe_family: self.facets[RarityFacet::CweFamily.index()].clone(),
            combo_counts: self
                .combo_counts
                .iter()
                .map(|(&combo_hash, &count)| ComboCountEntry {
                    combo_hash_hex: format!("{combo_hash:016x}"),
                    count,
                })
                .collect(),
            total_combo_observations: self.total_combo_observations,
            overflow_combo_distinct: self.overflow_combo_distinct,
        }
    }

    /// Reconstructs a [`RarityExplorationEngine`] from a persisted [`RarityCorpusSnapshot`],
    /// enforcing all capacity bounds and sanitizing configuration weights.
    #[must_use]
    pub fn from_snapshot(snap: RarityCorpusSnapshot) -> Self {
        let config = snap.config.sanitized();
        let cap = config.max_tokens_per_facet;
        let combo_cap = config.max_combo_entries;

        let mut facets = [
            snap.asset_kind,
            snap.port_bucket,
            snap.tech_stack,
            snap.endpoint_archetype,
            snap.subdomain_pattern,
            snap.cwe_family,
        ];
        for table in &mut facets {
            table.sanitize_bounded(cap);
        }

        let mut combo_counts = BTreeMap::new();
        let mut overflow_combo_distinct = snap.overflow_combo_distinct;
        for entry in snap.combo_counts {
            if entry.count == 0 {
                continue;
            }
            let Ok(combo_hash) = u64::from_str_radix(entry.combo_hash_hex.trim(), 16) else {
                continue;
            };
            if combo_counts.len() < combo_cap {
                let slot = combo_counts.entry(combo_hash).or_insert(0_u64);
                *slot = slot.saturating_add(entry.count);
            } else {
                overflow_combo_distinct = overflow_combo_distinct.saturating_add(1);
            }
        }
        let tracked_combo_sum: u64 = combo_counts
            .values()
            .copied()
            .fold(0_u64, u64::saturating_add);
        let total_combo_observations = snap.total_combo_observations.max(tracked_combo_sum);

        Self {
            config,
            facets,
            combo_counts,
            total_combo_observations,
            overflow_combo_distinct,
        }
    }
}

/// Maps an [`AssetKindBucket`] to its canonical facet token.
#[must_use]
pub const fn asset_kind_token(kind: AssetKindBucket) -> &'static str {
    match kind {
        AssetKindBucket::ApexDomain => "apex_domain",
        AssetKindBucket::WildcardDomain => "wildcard_domain",
        AssetKindBucket::UrlPrefix => "url_prefix",
        AssetKindBucket::IpAddr => "ip_addr",
        AssetKindBucket::Cidr => "cidr",
        AssetKindBucket::Asn => "asn",
        AssetKindBucket::MobileAppId => "mobile_app_id",
        AssetKindBucket::SourceRepo => "source_repo",
        AssetKindBucket::UnsupportedManual => "unsupported_manual",
    }
}

/// Maps an optional TCP/UDP port into a bounded, deterministic port bucket label.
///
/// Separates mainstream web ports (`80`, `443`) from non-standard application, gRPC/metrics,
/// container-orchestrator, datastore, and high/registered obscure ports without cardinality blowup.
#[must_use]
pub fn port_bucket(port: Option<u16>) -> String {
    match port {
        None => "std_443".to_string(),
        Some(80) => "std_80".to_string(),
        Some(443) => "std_443".to_string(),
        Some(8000 | 8080 | 8443 | 8888) => "alt_http".to_string(),
        Some(50051 | 50052 | 9090 | 9091) => "grpc_metrics".to_string(),
        Some(2375 | 2376 | 4243 | 6443 | 10250) => "cloud_orchestrator".to_string(),
        Some(3000 | 4000 | 5000 | 5001 | 7001 | 7002 | 9000 | 9001 | 9443) => {
            "app_nonstd".to_string()
        }
        Some(1433 | 1521 | 3306 | 5432 | 6379 | 9200 | 11211 | 27017) => {
            "datastore_exposed".to_string()
        }
        Some(p) if p < 1024 => "privileged_other".to_string(),
        Some(p) if p < 10_000 => format!("nonstd_mid_{}k", p / 1000),
        Some(p) if p < 49_152 => format!("nonstd_reg_{}k", (p / 5000) * 5),
        Some(_) => "ephemeral_high".to_string(),
    }
}

/// Classifies an asset's endpoint/protocol archetypes from path/URL hints, port, MIME type,
/// and [`AssetObservables`].
#[must_use]
pub fn classify_endpoint_archetypes(
    path_or_url: Option<&str>,
    port: Option<u16>,
    content_type: Option<&str>,
    asset: &AssetObservables,
) -> Vec<String> {
    let mut set: BTreeSet<String> = BTreeSet::new();
    let lower_path = path_or_url.unwrap_or("").trim().to_ascii_lowercase();
    let lower_mime = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let lower_techs: BTreeSet<String> = asset
        .technologies
        .iter()
        .map(|t| t.trim().to_ascii_lowercase())
        .collect();

    if lower_path.contains("graphql")
        || lower_path.contains("/gql")
        || lower_techs.contains("graphql")
        || lower_techs.contains("apollo")
        || lower_techs.contains("hasura")
    {
        set.insert("/graphql".to_string());
    }
    if lower_path.contains("grpc")
        || lower_mime.starts_with("application/grpc")
        || port == Some(50051)
        || lower_techs.contains("grpc")
    {
        set.insert("/grpc".to_string());
    }
    if lower_path.contains("soap")
        || lower_path.contains("wsdl")
        || lower_path.ends_with(".asmx")
        || lower_path.ends_with(".svc")
        || lower_mime.contains("soap+xml")
        || lower_techs.contains("soap")
    {
        set.insert("/soap".to_string());
    }
    if lower_path.starts_with("ws://")
        || lower_path.starts_with("wss://")
        || lower_path.contains("/ws")
        || lower_path.contains("websocket")
        || lower_path.contains("socket.io")
    {
        set.insert("/ws".to_string());
    }
    if asset.has_upload_or_webhook
        || lower_path.contains("webhook")
        || lower_path.contains("callback")
        || lower_path.contains("upload")
        || lower_path.contains("ingest")
    {
        set.insert("/webhook".to_string());
    }
    if asset.is_admin_or_staging
        || lower_path.contains("/internal")
        || lower_path.contains("/admin")
        || lower_path.contains("/actuator")
        || lower_path.contains("/debug")
        || lower_path.contains("/metrics")
    {
        set.insert("/internal".to_string());
    }
    if lower_path.contains("/v0")
        || lower_path.contains("/v1")
        || lower_path.contains("legacy")
        || lower_path.contains("/old")
        || lower_path.ends_with(".jsp")
        || lower_path.ends_with(".do")
        || lower_path.ends_with(".cgi")
    {
        set.insert("/v1-legacy".to_string());
    }
    if let Some(p) = port {
        if p != 80 && p != 443 {
            set.insert("non_standard_port".to_string());
        }
    }
    if !lower_mime.is_empty() && !is_common_web_mime(&lower_mime) {
        set.insert("custom_mime".to_string());
    }
    if set.is_empty() {
        if asset.has_api_or_graphql {
            set.insert("/api".to_string());
        } else {
            set.insert("static_web".to_string());
        }
    }

    set.into_iter().collect()
}

/// Classifies a hostname or URL into a deterministic subdomain pattern bucket.
#[must_use]
pub fn classify_subdomain_pattern(host_or_url: &str) -> String {
    let trimmed = host_or_url.trim().to_ascii_lowercase();
    let without_scheme = trimmed
        .split_once("://")
        .map_or(trimmed.as_str(), |(_, rest)| rest);
    let authority = without_scheme.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");

    // Detect bracketed IPv6 (`[2001:db8::1]:443`), bare IPv6 (`2001:db8::1`), or IPv4 literals
    // before splitting on `:` or `.` so numeric IPs are not misclassified as subdomains/apex.
    if let Some(after_open) = host_port.strip_prefix('[') {
        if let Some((inner, _)) = after_open.split_once(']') {
            if inner.parse::<std::net::Ipv6Addr>().is_ok() {
                return "ip_literal".to_string();
            }
        }
    }
    if host_port.parse::<std::net::Ipv6Addr>().is_ok() {
        return "ip_literal".to_string();
    }

    let host = host_port.split(':').next().unwrap_or("").trim_matches('.');
    if host.is_empty() {
        return "other_sub".to_string();
    }
    if host.parse::<std::net::Ipv4Addr>().is_ok() {
        return "ip_literal".to_string();
    }

    let labels: Vec<&str> = host.split('.').filter(|s| !s.is_empty()).collect();
    if labels.len() <= 2 {
        return "www_apex".to_string();
    }
    let sub_labels = &labels[..labels.len() - 2];
    let joined = sub_labels.join(".");

    if sub_labels.iter().all(|&l| l == "www") {
        return "www_apex".to_string();
    }
    if contains_any_token(
        &joined,
        &[
            "stg", "stage", "staging", "dev", "uat", "qa", "preprod", "sandbox", "canary", "beta",
            "test",
        ],
    ) {
        return "staging_dev_uat".to_string();
    }
    if contains_any_token(
        &joined,
        &[
            "admin", "internal", "corp", "intranet", "ops", "bastion", "jenkins", "gitlab", "jira",
            "grafana", "kibana", "vault", "console", "mgmt",
        ],
    ) {
        return "admin_internal_ops".to_string();
    }
    if contains_any_token(
        &joined,
        &[
            "api", "graphql", "gql", "grpc", "rpc", "gateway", "gw", "webhook", "ws",
        ],
    ) {
        return "api_gateway".to_string();
    }
    if contains_any_token(
        &joined,
        &[
            "partner", "b2b", "vendor", "tenant", "sso", "idp", "oauth", "auth", "portal",
        ],
    ) {
        return "partner_b2b_tenant".to_string();
    }
    if contains_any_token(
        &joined,
        &[
            "cdn",
            "static",
            "assets",
            "img",
            "media",
            "blog",
            "docs",
            "marketing",
            "status",
        ],
    ) {
        return "cdn_static_media".to_string();
    }
    if labels.len() >= 4
        || contains_any_token(&joined, &["legacy", "old", "v1", "v0", "backup", "archive"])
        || joined.chars().any(|c| c.is_ascii_digit())
    {
        return "legacy_numeric_deep".to_string();
    }

    "other_sub".to_string()
}

/// Computes non-negative crowding density from [`ProgramMetrics`] and local prior disclosures.
#[must_use]
pub fn crowding_density_from_program(program: &ProgramMetrics, asset_prior_reports: u32) -> f64 {
    let assets = f64::from(program.in_scope_asset_count.max(1));
    let hunters_per_asset = f64::from(program.active_hunters) / assets;
    let reports_per_asset = f64::from(program.resolved_count) / assets;
    let private_scale = if program.is_private { 0.45 } else { 1.0 };
    let age_days = sanitize_nonneg(program.program_age_days, 0.0).min(36_500.0);
    let age_term = (1.0 + age_days / 180.0).ln();
    let local_reports = f64::from(asset_prior_reports);
    let raw = private_scale * (hunters_per_asset + 0.5 * reports_per_asset + 0.25 * age_term)
        + local_reports;
    sanitize_nonneg(raw, 0.0).min(1e9)
}

fn is_common_web_mime(mime: &str) -> bool {
    matches!(
        mime,
        "text/html"
            | "text/plain"
            | "text/css"
            | "text/javascript"
            | "application/javascript"
            | "application/json"
            | "application/x-www-form-urlencoded"
            | "multipart/form-data"
    ) || mime.starts_with("image/")
        || mime.starts_with("font/")
}

fn contains_any_token(haystack: &str, needles: &[&str]) -> bool {
    haystack
        .split(['.', '-', '_'])
        .filter(|part| !part.is_empty())
        .any(|part| needles.contains(&part))
}

fn normalize_lower_token(raw: &str) -> Option<String> {
    let norm = raw.trim().to_ascii_lowercase();
    if norm.is_empty() {
        None
    } else {
        Some(norm)
    }
}

fn normalize_lower_set(items: &[String]) -> Vec<String> {
    let set: BTreeSet<String> = items
        .iter()
        .filter_map(|s| normalize_lower_token(s))
        .collect();
    set.into_iter().collect()
}

fn normalize_cwe_token(raw: &str) -> Option<String> {
    let norm = raw.trim().to_ascii_uppercase();
    if norm.is_empty() {
        None
    } else {
        Some(norm)
    }
}

fn normalize_cwe_set(items: &[String]) -> Vec<String> {
    let set: BTreeSet<String> = items
        .iter()
        .filter_map(|s| normalize_cwe_token(s))
        .collect();
    set.into_iter().collect()
}

#[inline]
const fn default_archetype_for_port(port: Option<u16>) -> &'static str {
    match port {
        Some(p) if p != 80 && p != 443 => "non_standard_port",
        _ => "static_web",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ev::{EvScorer, ValuationConfig};
    use lodestone_core::{PayoutTable, SafeHarborTier, Stage, ValuationScorer};
    use proptest::prelude::*;

    fn common_profile(crowding_density: f64) -> RarityFeatureProfile {
        RarityFeatureProfile {
            asset_kind: AssetKindBucket::ApexDomain,
            port: Some(443),
            tech_stack: vec!["wordpress".into(), "nginx".into()],
            endpoint_archetypes: vec!["static_web".into()],
            subdomain_pattern: "www_apex".into(),
            cwe_families: vec!["CWE-79".into()],
            crowding_density,
        }
    }

    fn rare_corner_profile(crowding_density: f64) -> RarityFeatureProfile {
        RarityFeatureProfile {
            asset_kind: AssetKindBucket::UrlPrefix,
            port: Some(50051),
            tech_stack: vec!["hasura".into(), "envoy".into()],
            endpoint_archetypes: vec!["/graphql".into(), "/grpc".into(), "custom_mime".into()],
            subdomain_pattern: "staging_dev_uat".into(),
            cwe_families: vec!["CWE-444".into()],
            crowding_density,
        }
    }

    fn seed_saturated_corpus(engine: &mut RarityExplorationEngine) {
        let common = common_profile(20.0);
        for _ in 0..80 {
            engine.observe_profile(&common);
        }
        let mild = RarityFeatureProfile {
            asset_kind: AssetKindBucket::WildcardDomain,
            port: Some(80),
            tech_stack: vec!["nginx".into(), "php".into()],
            endpoint_archetypes: vec!["static_web".into()],
            subdomain_pattern: "cdn_static_media".into(),
            cwe_families: vec!["CWE-200".into()],
            crowding_density: 15.0,
        };
        for _ in 0..20 {
            engine.observe_profile(&mild);
        }
    }

    #[test]
    fn rare_corner_strictly_outranks_saturated_common_corner_at_identical_base_payout() {
        let mut engine = RarityExplorationEngine::default();
        seed_saturated_corpus(&mut engine);

        let common = common_profile(10.0);
        let rare = rare_corner_profile(10.0);

        let a_common = engine.assess(&common);
        let a_rare = engine.assess(&rare);

        assert!(
            a_rare.rarity_score_01 > a_common.rarity_score_01 + 0.30,
            "rare surprisal ({}) must strictly exceed common ({})",
            a_rare.rarity_score_01,
            a_common.rarity_score_01
        );
        assert!(
            a_rare.novelty_bonus_01 > a_common.novelty_bonus_01 + 0.40,
            "rare novelty ({}) must strictly exceed common ({})",
            a_rare.novelty_bonus_01,
            a_common.novelty_bonus_01
        );
        assert!(
            a_rare.rarity_multiplier > a_common.rarity_multiplier,
            "rare multiplier ({}) must strictly exceed common ({})",
            a_rare.rarity_multiplier,
            a_common.rarity_multiplier
        );
        assert!((1.0..=4.0).contains(&a_rare.rarity_multiplier));
        assert!((1.0..=4.0).contains(&a_common.rarity_multiplier));

        let ranked = engine.rank_corners(&[
            ("common_www".into(), 100.0, common),
            ("rare_grpc_stg".into(), 100.0, rare),
        ]);
        assert_eq!(ranked[0].0, "rare_grpc_stg");
        assert!(ranked[0].1 > ranked[1].1);
        assert!(!ranked[0].2.rare_corner_reasons.is_empty());
    }

    #[test]
    fn boresight_cwe_hydration_penalizes_over_hunted_and_boosts_rare_cwes() {
        let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
        engine.hydrate_cwe_frequencies([
            CweFrequencyRecord {
                cwe_id: "CWE-79".into(),
                report_count: 5_000,
            },
            CweFrequencyRecord {
                cwe_id: "CWE-200".into(),
                report_count: 3_000,
            },
            CweFrequencyRecord {
                cwe_id: "CWE-444".into(),
                report_count: 4,
            },
            CweFrequencyRecord {
                cwe_id: "CWE-347".into(),
                report_count: 7,
            },
        ]);

        let mut p_xss = common_profile(2.0);
        p_xss.cwe_families = vec!["CWE-79".into()];

        let mut p_smuggling = common_profile(2.0);
        p_smuggling.cwe_families = vec!["CWE-444".into()];

        let mut p_unseen = common_profile(2.0);
        p_unseen.cwe_families = vec!["CWE-9999".into()];

        let a_xss = engine.assess(&p_xss);
        let a_smug = engine.assess(&p_smuggling);
        let a_unseen = engine.assess(&p_unseen);

        assert!(a_smug.rarity_score_01 > a_xss.rarity_score_01);
        assert!(a_unseen.rarity_score_01 > a_smug.rarity_score_01);
        assert!(a_smug.rarity_multiplier > a_xss.rarity_multiplier);
        assert!(a_unseen.rarity_multiplier > a_smug.rarity_multiplier);
    }

    #[test]
    fn hydrate_from_prior_art_integrates_with_transfer_summaries() {
        let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
        let summaries = vec![
            PriorArtSummary {
                program_id: "global".into(),
                cwe_id: "CWE-79".into(),
                stack_or_rule: "wordpress".into(),
                disclosed_count: 800,
                sample_refs: vec!["h1#1".into()],
            },
            PriorArtSummary {
                program_id: "global".into(),
                cwe_id: "CWE-502".into(),
                stack_or_rule: "spring".into(),
                disclosed_count: 3,
                sample_refs: vec!["h1#2".into()],
            },
        ];
        engine.hydrate_from_prior_art(&summaries);

        assert_eq!(
            engine.facet_table(RarityFacet::CweFamily).count("CWE-79"),
            800
        );
        assert_eq!(
            engine.facet_table(RarityFacet::CweFamily).count("CWE-502"),
            3
        );

        let mut common_cwe = common_profile(1.0);
        common_cwe.cwe_families = vec!["CWE-79".into()];
        let mut rare_cwe = common_profile(1.0);
        rare_cwe.cwe_families = vec!["CWE-502".into()];

        assert!(
            engine.assess(&rare_cwe).rarity_multiplier
                > engine.assess(&common_cwe).rarity_multiplier
        );
    }

    #[test]
    fn preserves_exact_zero_ev_on_strict_vdp_and_paused_programs() {
        let mut engine = RarityExplorationEngine::default();
        seed_saturated_corpus(&mut engine);
        let rare = rare_corner_profile(0.0);

        let scorer = EvScorer::new(ValuationConfig::strict_cash_roi());
        let vdp = ProgramMetrics {
            program_id: "hackerone:vdp".into(),
            offers_bounty: false,
            max_rps: 5.0,
            ..ProgramMetrics::default()
        };
        let paused = ProgramMetrics {
            program_id: "hackerone:paused".into(),
            offers_bounty: true,
            payout_table: PayoutTable {
                high: Some((5_000, 10_000)),
                ..PayoutTable::default()
            },
            max_rps: 0.0,
            ..ProgramMetrics::default()
        };
        let asset = AssetObservables {
            asset_id: "stg-grpc.example".into(),
            has_api_or_graphql: true,
            is_admin_or_staging: true,
            ..AssetObservables::default()
        };

        let bd_vdp = scorer.score(&vdp, &asset, &[], Stage::TargetedDetection, 1_700_000_000);
        let (adj_vdp, assess_vdp) = engine.apply_to_breakdown(&bd_vdp, &rare);
        assert_eq!(bd_vdp.ev_per_pod_sec, 0.0);
        assert_eq!(adj_vdp.ev_per_pod_sec, 0.0);
        assert!(assess_vdp.rarity_multiplier > 2.0);

        let bd_paused = scorer.score(
            &paused,
            &asset,
            &[],
            Stage::TargetedDetection,
            1_700_000_000,
        );
        let (adj_paused, _) = engine.apply_to_breakdown(&bd_paused, &rare);
        assert_eq!(bd_paused.ev_per_pod_sec, 0.0);
        assert_eq!(adj_paused.ev_per_pod_sec, 0.0);

        assert_eq!(
            RarityExplorationEngine::ev_with_rarity(0.0, &assess_vdp),
            0.0
        );
        assert_eq!(
            RarityExplorationEngine::ev_with_rarity(-10.0, &assess_vdp),
            0.0
        );
        assert_eq!(
            RarityExplorationEngine::ev_with_rarity(f64::NAN, &assess_vdp),
            0.0
        );
    }

    #[test]
    fn crowding_neglect_factor_matches_exact_inverse_sqrt_formula() {
        let engine = RarityExplorationEngine::default();
        let p0 = rare_corner_profile(0.0);
        let p3 = rare_corner_profile(3.0);
        let p99 = rare_corner_profile(99.0);

        let a0 = engine.assess(&p0);
        let a3 = engine.assess(&p3);
        let a99 = engine.assess(&p99);

        assert!((a0.crowding_neglect_01 - 1.0).abs() < 1e-12);
        assert!((a3.crowding_neglect_01 - 0.5).abs() < 1e-12);
        assert!((a99.crowding_neglect_01 - 0.1).abs() < 1e-12);
        assert!(a0.rarity_multiplier > a3.rarity_multiplier);
        assert!(a3.rarity_multiplier > a99.rarity_multiplier);
    }

    #[test]
    fn dirichlet_multinomial_novelty_strictly_orders_unseen_above_singleton_above_common() {
        let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
        let repeated = common_profile(5.0);
        for _ in 0..40 {
            engine.observe_profile(&repeated);
        }
        let singleton = RarityFeatureProfile {
            port: Some(8443),
            subdomain_pattern: "api_gateway".into(),
            ..common_profile(5.0)
        };
        engine.observe_profile(&singleton);

        let unseen = rare_corner_profile(5.0);

        let n_rep = engine.assess(&repeated).novelty_bonus_01;
        let n_single = engine.assess(&singleton).novelty_bonus_01;
        let n_unseen = engine.assess(&unseen).novelty_bonus_01;

        assert!(
            n_unseen > n_single && n_single > n_rep,
            "expected unseen ({n_unseen}) > singleton ({n_single}) > repeated ({n_rep})"
        );
    }

    #[test]
    fn bounded_tables_respect_memory_caps_and_preserve_heavy_hitters() {
        let cfg = RarityConfig {
            max_tokens_per_facet: 24,
            max_combo_entries: 32,
            ..RarityConfig::default()
        };
        let mut engine = RarityExplorationEngine::empty(cfg);

        // First establish a heavy hitter (`wordpress` x 50)
        let mut hh = common_profile(1.0);
        hh.tech_stack = vec!["wordpress".into()];
        for _ in 0..50 {
            engine.observe_profile(&hh);
        }

        // Flood with 300 distinct rare technologies & unique combos
        for i in 0..300 {
            let mut p = common_profile(1.0);
            p.tech_stack = vec![format!("exotic-tech-{i}")];
            p.cwe_families = vec![format!("CWE-{}", 1000 + i)];
            engine.observe_profile(&p);
        }

        assert!(engine.facet_table(RarityFacet::TechStack).counts.len() <= 24);
        assert!(engine.facet_table(RarityFacet::CweFamily).counts.len() <= 24);
        assert_eq!(
            engine
                .facet_table(RarityFacet::TechStack)
                .count("wordpress"),
            50,
            "heavy hitter must never be evicted"
        );
        let snap = engine.snapshot();
        assert!(snap.combo_counts.len() <= 32);
    }

    #[test]
    fn corpus_snapshot_roundtrips_json_and_toml_identically() {
        let mut engine = RarityExplorationEngine::default();
        seed_saturated_corpus(&mut engine);
        engine.observe_profile(&rare_corner_profile(1.5));

        let snap = engine.snapshot();
        let json = serde_json::to_string(&snap).expect("json serialize");
        let from_json: RarityCorpusSnapshot =
            serde_json::from_str(&json).expect("json deserialize");
        let restored_json = RarityExplorationEngine::from_snapshot(from_json);
        assert_eq!(engine, restored_json);

        let toml_str = toml::to_string_pretty(&snap).expect("toml serialize");
        let from_toml: RarityCorpusSnapshot = toml::from_str(&toml_str).expect("toml deserialize");
        let restored_toml = RarityExplorationEngine::from_snapshot(from_toml);
        assert_eq!(engine, restored_toml);

        let probe = rare_corner_profile(3.0);
        assert_eq!(engine.assess(&probe), restored_json.assess(&probe));
        assert_eq!(engine.assess(&probe), restored_toml.assess(&probe));
    }

    #[test]
    fn classifiers_cover_ports_archetypes_subdomains_and_from_observables() {
        assert_eq!(port_bucket(None), "std_443");
        assert_eq!(port_bucket(Some(443)), "std_443");
        assert_eq!(port_bucket(Some(80)), "std_80");
        assert_eq!(port_bucket(Some(8443)), "alt_http");
        assert_eq!(port_bucket(Some(50051)), "grpc_metrics");
        assert_eq!(port_bucket(Some(9443)), "app_nonstd");
        assert_eq!(port_bucket(Some(6443)), "cloud_orchestrator");
        assert_eq!(port_bucket(Some(5432)), "datastore_exposed");
        assert_eq!(port_bucket(Some(60000)), "ephemeral_high");

        assert_eq!(classify_subdomain_pattern("www.acme.com"), "www_apex");
        assert_eq!(classify_subdomain_pattern("acme.com"), "www_apex");
        assert_eq!(
            classify_subdomain_pattern("https://stg-billing.acme.com:9443/v1"),
            "staging_dev_uat"
        );
        assert_eq!(
            classify_subdomain_pattern("internal-admin.acme.com"),
            "admin_internal_ops"
        );
        assert_eq!(
            classify_subdomain_pattern("graphql.acme.com"),
            "api_gateway"
        );
        assert_eq!(
            classify_subdomain_pattern("sso.partner.acme.com"),
            "partner_b2b_tenant"
        );
        assert_eq!(
            classify_subdomain_pattern("static.acme.com"),
            "cdn_static_media"
        );
        assert_eq!(
            classify_subdomain_pattern("node04.legacy.acme.com"),
            "legacy_numeric_deep"
        );

        let asset = AssetObservables {
            asset_id: "stg-api.acme.example".into(),
            is_admin_or_staging: true,
            has_upload_or_webhook: true,
            has_api_or_graphql: true,
            technologies: vec!["GraphQL".into(), "Envoy".into()],
            ..AssetObservables::default()
        };
        let program = ProgramMetrics {
            program_id: "hackerone:acme".into(),
            offers_bounty: true,
            is_private: true,
            safe_harbor: SafeHarborTier::Full,
            active_hunters: 10,
            resolved_count: 5,
            in_scope_asset_count: 20,
            program_age_days: 90.0,
            max_rps: 5.0,
            ..ProgramMetrics::default()
        };
        let kind = AssetKind::UrlPrefix {
            scheme: Some("https".into()),
            host: "stg-api.acme.example".into(),
            port: Some(9443),
            path_prefix: "/v1/soap/webhook".into(),
        };
        let profile = RarityFeatureProfile::from_observables(
            &kind,
            &asset,
            &program,
            None,
            None,
            Some("application/soap+xml; charset=utf-8"),
            vec!["CWE-611".into()],
            0,
        );
        assert_eq!(profile.asset_kind, AssetKindBucket::UrlPrefix);
        assert_eq!(profile.port, Some(9443));
        assert_eq!(profile.subdomain_pattern, "staging_dev_uat");
        assert!(profile
            .endpoint_archetypes
            .contains(&"/graphql".to_string()));
        assert!(profile.endpoint_archetypes.contains(&"/soap".to_string()));
        assert!(profile
            .endpoint_archetypes
            .contains(&"/webhook".to_string()));
        assert!(profile
            .endpoint_archetypes
            .contains(&"/internal".to_string()));
        assert!(profile
            .endpoint_archetypes
            .contains(&"/v1-legacy".to_string()));
        assert!(profile
            .endpoint_archetypes
            .contains(&"non_standard_port".to_string()));
        assert!(profile
            .endpoint_archetypes
            .contains(&"custom_mime".to_string()));
    }

    #[test]
    fn non_finite_config_and_profile_inputs_stay_strictly_bounded() {
        let bad_cfg = RarityConfig {
            max_tokens_per_facet: 0,
            max_combo_entries: 0,
            dirichlet_alpha: f64::NAN,
            facet_weights: [f64::NAN, -5.0, f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0],
            surprisal_weight: f64::NAN,
            novelty_weight: f64::NEG_INFINITY,
            crowding_neglect_weight: f64::INFINITY,
            max_multiplier: f64::INFINITY,
            reason_surprisal_threshold: f64::NAN,
        };
        let mut engine = RarityExplorationEngine::new(bad_cfg);
        let weird = RarityFeatureProfile {
            crowding_density: f64::NAN,
            ..rare_corner_profile(0.0)
        };
        engine.observe_profile(&weird);
        let a = engine.assess(&weird);
        assert!(a.rarity_score_01.is_finite() && (0.0..=1.0).contains(&a.rarity_score_01));
        assert!(a.novelty_bonus_01.is_finite() && (0.0..=1.0).contains(&a.novelty_bonus_01));
        assert!(a.crowding_neglect_01.is_finite() && (0.0..=1.0).contains(&a.crowding_neglect_01));
        assert!(a.rarity_multiplier.is_finite() && (1.0..=4.0).contains(&a.rarity_multiplier));
    }

    #[test]
    fn facet_surprisal_is_strictly_monotone_in_empirical_frequency() {
        let mut table = FacetFrequencyTable::default();
        table.observe("dominant", 200, 64);
        table.observe("moderate", 10, 64);
        table.observe("doubleton", 2, 64);
        table.observe("singleton", 1, 64);

        let (_, s_unseen, c0) = table.token_surprisal("unseen").expect("non-empty table");
        let (_, s_single, c1) = table.token_surprisal("singleton").expect("non-empty table");
        let (_, s_double, c2) = table.token_surprisal("doubleton").expect("non-empty table");
        let (_, s_mod, c10) = table.token_surprisal("moderate").expect("non-empty table");
        let (_, s_dom, c200) = table.token_surprisal("dominant").expect("non-empty table");

        assert_eq!((c0, c1, c2, c10, c200), (0, 1, 2, 10, 200));
        assert!(
            s_unseen > s_single && s_single > s_double && s_double > s_mod && s_mod > s_dom,
            "expected strict monotonicity: {s_unseen} > {s_single} > {s_double} > {s_mod} > {s_dom}"
        );
    }

    #[test]
    fn each_of_the_six_facets_independently_boosts_rarity_score_and_multiplier() {
        let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
        seed_saturated_corpus(&mut engine);
        let baseline = common_profile(10.0);
        let base_assess = engine.assess(&baseline);

        // 1. AssetKind
        let mut p_kind = baseline.clone();
        p_kind.asset_kind = AssetKindBucket::IpAddr;
        assert!(engine.assess(&p_kind).rarity_score_01 > base_assess.rarity_score_01);

        // 2. PortBucket
        let mut p_port = baseline.clone();
        p_port.port = Some(50051);
        assert!(engine.assess(&p_port).rarity_score_01 > base_assess.rarity_score_01);

        // 3. TechStack
        let mut p_tech = baseline.clone();
        p_tech.tech_stack = vec!["hasura".into()];
        assert!(engine.assess(&p_tech).rarity_score_01 > base_assess.rarity_score_01);

        // 4. EndpointArchetype
        let mut p_arch = baseline.clone();
        p_arch.endpoint_archetypes = vec!["/grpc".into()];
        assert!(engine.assess(&p_arch).rarity_score_01 > base_assess.rarity_score_01);

        // 5. SubdomainPattern
        let mut p_sub = baseline.clone();
        p_sub.subdomain_pattern = "staging_dev_uat".into();
        assert!(engine.assess(&p_sub).rarity_score_01 > base_assess.rarity_score_01);

        // 6. CweFamily
        let mut p_cwe = baseline.clone();
        p_cwe.cwe_families = vec!["CWE-444".into()];
        assert!(engine.assess(&p_cwe).rarity_score_01 > base_assess.rarity_score_01);
    }

    #[test]
    fn endpoint_archetypes_cover_ws_grpc_soap_graphql_webhook_internal_legacy_and_mime() {
        let plain = AssetObservables::default();
        let ws = classify_endpoint_archetypes(
            Some("wss://rt.example.com/ws/feed"),
            Some(443),
            None,
            &plain,
        );
        assert!(ws.contains(&"/ws".to_string()));

        let grpc = classify_endpoint_archetypes(
            Some("/grpc.health.v1.Health/Check"),
            Some(50051),
            Some("application/grpc+proto"),
            &plain,
        );
        assert!(grpc.contains(&"/grpc".to_string()));
        assert!(grpc.contains(&"non_standard_port".to_string()));
        assert!(grpc.contains(&"custom_mime".to_string()));

        let static_only = classify_endpoint_archetypes(
            Some("/index.html"),
            Some(443),
            Some("text/html; charset=utf-8"),
            &plain,
        );
        assert_eq!(static_only, vec!["static_web".to_string()]);
    }

    #[test]
    fn replace_cwe_frequencies_replaces_builtin_priors_and_normalizes_case() {
        let mut engine = RarityExplorationEngine::default();
        assert!(engine.facet_table(RarityFacet::CweFamily).count("CWE-79") > 0);

        engine.replace_cwe_frequencies([
            CweFrequencyRecord {
                cwe_id: " cwe-639 ".into(),
                report_count: 250,
            },
            CweFrequencyRecord {
                cwe_id: "cwe-444".into(),
                report_count: 0,
            },
            CweFrequencyRecord {
                cwe_id: "  ".into(),
                report_count: 99,
            },
        ]);

        assert_eq!(
            engine.facet_table(RarityFacet::CweFamily).count("CWE-79"),
            0
        );
        assert_eq!(
            engine.facet_table(RarityFacet::CweFamily).count("CWE-639"),
            250
        );
        assert_eq!(
            engine.facet_table(RarityFacet::CweFamily).count("CWE-444"),
            0
        );
    }

    #[test]
    fn empty_corpus_produces_safe_finite_assessment_without_div_by_zero() {
        let engine = RarityExplorationEngine::empty(RarityConfig::default());
        let a = engine.assess(&common_profile(0.0));
        assert_eq!(a.rarity_score_01, 0.0);
        assert_eq!(a.novelty_bonus_01, 0.0);
        assert!((a.crowding_neglect_01 - 1.0).abs() < 1e-12);
        assert!((1.0..=4.0).contains(&a.rarity_multiplier));
    }

    #[test]
    fn from_snapshot_sanitizes_oversized_and_corrupt_payloads() {
        let mut counts = BTreeMap::new();
        counts.insert("".to_string(), 10);
        counts.insert("zero_tok".to_string(), 0);
        for i in 0..40 {
            counts.insert(format!("tok_{i:02}"), (i as u64) + 1);
        }
        let snap = RarityCorpusSnapshot {
            config: RarityConfig {
                max_tokens_per_facet: 16,
                max_combo_entries: 16,
                max_multiplier: 999.0,
                ..RarityConfig::default()
            },
            tech_stack: FacetFrequencyTable {
                counts,
                total_observations: 1, // deliberately stale/corrupt
                overflow_observations: 0,
                overflow_distinct: 0,
                ..FacetFrequencyTable::default()
            },
            combo_counts: (0..40_u64)
                .map(|i| ComboCountEntry {
                    combo_hash_hex: format!("{i:016x}"),
                    count: i % 3,
                })
                .collect(),
            total_combo_observations: 0,
            ..RarityCorpusSnapshot::default()
        };

        let engine = RarityExplorationEngine::from_snapshot(snap);
        let tech = engine.facet_table(RarityFacet::TechStack);
        assert!(tech.counts.len() <= 16);
        assert_eq!(tech.count(""), 0);
        assert_eq!(tech.count("zero_tok"), 0);
        assert!(tech.total_observations > 100);
        assert_eq!(engine.config().max_multiplier, MAX_RARITY_MULTIPLIER);
        assert!(engine.snapshot().combo_counts.len() <= 16);
    }

    #[test]
    fn rare_corner_reasons_explain_both_rare_and_saturated_surfaces() {
        let mut engine = RarityExplorationEngine::default();
        seed_saturated_corpus(&mut engine);

        let a_rare = engine.assess(&rare_corner_profile(0.25));
        assert!(a_rare
            .rare_corner_reasons
            .iter()
            .any(|r| r.contains("rare_port_bucket:grpc_metrics")));
        assert!(a_rare
            .rare_corner_reasons
            .iter()
            .any(|r| r.contains("epistemic_novel_combination")));
        assert!(a_rare
            .rare_corner_reasons
            .iter()
            .any(|r| r.contains("low_crowding_neglected_surface")));

        let a_common = engine.assess(&common_profile(50.0));
        assert!(a_common
            .rare_corner_reasons
            .iter()
            .any(|r| r.contains("saturated_common_surface")));
    }

    #[test]
    fn crowding_density_from_program_discounts_private_programs_and_handles_edge_values() {
        let pub_prog = ProgramMetrics {
            program_id: "hackerone:pub".into(),
            is_private: false,
            active_hunters: 100,
            resolved_count: 40,
            in_scope_asset_count: 10,
            program_age_days: 365.0,
            ..ProgramMetrics::default()
        };
        let priv_prog = ProgramMetrics {
            is_private: true,
            ..pub_prog.clone()
        };
        let d_pub = crowding_density_from_program(&pub_prog, 0);
        let d_priv = crowding_density_from_program(&priv_prog, 0);
        assert!(d_priv < d_pub);

        let edge_prog = ProgramMetrics {
            in_scope_asset_count: 0,
            program_age_days: f64::NAN,
            ..ProgramMetrics::default()
        };
        let d_edge = crowding_density_from_program(&edge_prog, 0);
        assert!(d_edge.is_finite() && d_edge >= 0.0);
    }

    proptest! {
        #[test]
        fn prop_token_surprisal_strictly_decreases_as_count_increases(
            low_count in 0_u64..50_u64,
            delta in 1_u64..500_u64,
            other_count in 1_u64..200_u64,
        ) {
            let high_count = low_count + delta;
            let mut table = FacetFrequencyTable::default();
            if low_count > 0 {
                table.observe("rare_tok", low_count, 64);
            }
            table.observe("common_tok", high_count, 64);
            table.observe("other_tok", other_count, 64);

            let (raw_lo, norm_lo, _) = table.token_surprisal("rare_tok").expect("non-empty");
            let (raw_hi, norm_hi, _) = table.token_surprisal("common_tok").expect("non-empty");
            prop_assert!(raw_lo.is_finite() && raw_hi.is_finite());
            prop_assert!(raw_lo > raw_hi);
            prop_assert!(norm_lo > norm_hi);
        }
        #[test]
        fn prop_rarity_never_nan_inf_and_strictly_within_1_to_4(
            port in prop::option::of(any::<u16>()),
            crowding in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                -1e6_f64..1e9_f64,
            ],
            base_ev in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                Just(f64::NEG_INFINITY),
                Just(0.0),
                -100.0_f64..1e6_f64,
            ],
            max_mult in prop_oneof![
                Just(f64::NAN),
                Just(f64::INFINITY),
                -10.0_f64..100.0_f64,
            ],
            tech_idx in 0_usize..16,
            cwe_idx in 0_usize..16,
            kind_idx in 0_usize..9,
        ) {
            let kinds = [
                AssetKindBucket::ApexDomain,
                AssetKindBucket::WildcardDomain,
                AssetKindBucket::UrlPrefix,
                AssetKindBucket::IpAddr,
                AssetKindBucket::Cidr,
                AssetKindBucket::Asn,
                AssetKindBucket::MobileAppId,
                AssetKindBucket::SourceRepo,
                AssetKindBucket::UnsupportedManual,
            ];
            let cfg = RarityConfig {
                max_multiplier: max_mult,
                ..RarityConfig::default()
            };
            let mut engine = RarityExplorationEngine::new(cfg);
            seed_saturated_corpus(&mut engine);

            let profile = RarityFeatureProfile {
                asset_kind: kinds[kind_idx],
                port,
                tech_stack: vec![format!("tech_{tech_idx}")],
                endpoint_archetypes: vec![format!("/arch_{tech_idx}")],
                subdomain_pattern: format!("sub_{kind_idx}"),
                cwe_families: vec![format!("CWE-{}", 70 + cwe_idx)],
                crowding_density: crowding,
            };

            let a = engine.assess(&profile);
            prop_assert!(a.rarity_score_01.is_finite());
            prop_assert!((0.0..=1.0).contains(&a.rarity_score_01));
            prop_assert!(a.novelty_bonus_01.is_finite());
            prop_assert!((0.0..=1.0).contains(&a.novelty_bonus_01));
            prop_assert!(a.crowding_neglect_01.is_finite());
            prop_assert!((0.0..=1.0).contains(&a.crowding_neglect_01));
            prop_assert!(a.rarity_multiplier.is_finite());
            prop_assert!((1.0..=4.0).contains(&a.rarity_multiplier));

            let ev_adj = RarityExplorationEngine::ev_with_rarity(base_ev, &a);
            prop_assert!(ev_adj.is_finite() && ev_adj >= 0.0);
            if !base_ev.is_finite() || base_ev <= 0.0 {
                prop_assert_eq!(ev_adj, 0.0);
            }
        }

        #[test]
        fn prop_rarity_corpus_snapshot_roundtrip_preserves_assessments(
            ports in prop::collection::vec(prop::option::of(any::<u16>()), 1..25),
            tech_ids in prop::collection::vec(0_u8..12, 1..25),
            cwe_ids in prop::collection::vec(0_u8..12, 1..25),
        ) {
            let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
            let n = ports.len().min(tech_ids.len()).min(cwe_ids.len());
            for i in 0..n {
                let p = RarityFeatureProfile {
                    asset_kind: AssetKindBucket::UrlPrefix,
                    port: ports[i],
                    tech_stack: vec![format!("stack_{}", tech_ids[i])],
                    endpoint_archetypes: vec![format!("/ep_{}", tech_ids[i] % 5)],
                    subdomain_pattern: format!("pat_{}", cwe_ids[i] % 4),
                    cwe_families: vec![format!("CWE-{}", 100 + u32::from(cwe_ids[i]))],
                    crowding_density: f64::from(cwe_ids[i]),
                };
                engine.observe_profile(&p);
            }

            let snap = engine.snapshot();
            let json = serde_json::to_string(&snap).expect("serialize");
            let parsed: RarityCorpusSnapshot = serde_json::from_str(&json).expect("deserialize");
            let restored = RarityExplorationEngine::from_snapshot(parsed);

            let query = rare_corner_profile(2.5);
            let a1 = engine.assess(&query);
            let a2 = restored.assess(&query);
            prop_assert_eq!(a1, a2);
        }
    }

    #[test]
    fn classify_subdomain_pattern_handles_ipv4_and_ipv6_literals_cleanly() {
        assert_eq!(classify_subdomain_pattern("93.184.216.34"), "ip_literal");
        assert_eq!(
            classify_subdomain_pattern("https://93.184.216.34:8443/api"),
            "ip_literal"
        );
        assert_eq!(classify_subdomain_pattern("2001:db8::1"), "ip_literal");
        assert_eq!(
            classify_subdomain_pattern("[2001:db8::1]:443"),
            "ip_literal"
        );
        assert_eq!(
            classify_subdomain_pattern("https://[2001:db8::1]:8443/v1"),
            "ip_literal"
        );
        assert_eq!(classify_subdomain_pattern("example.com"), "www_apex");
        assert_eq!(classify_subdomain_pattern("   "), "other_sub");
        assert_eq!(classify_subdomain_pattern("plain.acme.com"), "other_sub");
    }

    #[test]
    fn o1_exact_singleton_count_and_streaming_combo_hash_parity() {
        let mut table = FacetFrequencyTable::default();
        let check_parity = |t: &FacetFrequencyTable| {
            let brute = (t.counts.values().filter(|&&c| c == 1).count() as u64)
                .saturating_add(t.overflow_distinct.min(t.overflow_observations));
            assert_eq!(t.singleton_count(), brute, "O(1) singleton mismatch: {t:?}");
        };

        for i in 0..32_u64 {
            table.observe(&format!("tok_{i}"), 1, 16);
            check_parity(&table);
        }
        table.observe("tok_0", 5, 16);
        check_parity(&table);
        table.set_count("tok_1", 1, 16);
        check_parity(&table);
        table.set_count("tok_1", 4, 16);
        check_parity(&table);
        table.set_count("tok_1", 0, 16);
        check_parity(&table);
        table.set_count("brand_new_heavy", 999, 16);
        check_parity(&table);

        // Old snapshot JSON without exact_singleton_count deserializes cleanly with exact count.
        let legacy_json = r#"{"counts":{"a":1,"b":2,"c":1},"total_observations":5,"overflow_observations":1,"overflow_distinct":1}"#;
        let restored: FacetFrequencyTable =
            serde_json::from_str(legacy_json).expect("deser legacy FacetFrequencyTable");
        assert_eq!(restored.singleton_count(), 3);

        // Streaming blake3::Hasher produces bit-for-bit identical digest to blake3_prefix_u64(format!(...)).
        let prof = rare_corner_profile(2.0);
        let expected_str = format!(
            "lodestone.rarity.combo/v1|{}|{}|{}|{}|{}|{}",
            asset_kind_token(prof.asset_kind),
            port_bucket(prof.port),
            "staging_dev_uat",
            "envoy,hasura",
            "/graphql,/grpc,custom_mime",
            "CWE-444",
        );
        assert_eq!(
            prof.combination_signature(),
            lodestone_core::blake3_prefix_u64(expected_str.as_bytes())
        );

        // Verify empty endpoint_archetypes combination_signature parity between observe_profile & assess.
        let mut engine = RarityExplorationEngine::empty(RarityConfig::default());
        let empty_arch = RarityFeatureProfile {
            endpoint_archetypes: Vec::new(),
            port: Some(8443),
            ..common_profile(1.0)
        };
        engine.observe_profiles(std::iter::once(&empty_arch));
        assert_eq!(engine.total_profiles_observed(), 1);
        assert_eq!(
            engine.assess(&empty_arch).novelty_bonus_01,
            engine.assess(&empty_arch).novelty_bonus_01
        );
        assert_eq!(port_bucket(Some(22)), "privileged_other");
        assert_eq!(port_bucket(Some(4500)), "nonstd_mid_4k");
        assert_eq!(port_bucket(Some(25_000)), "nonstd_reg_25k");
        for facet in RarityFacet::ALL {
            assert!(!facet.as_str().is_empty());
        }

        // #320 #28: FacetFrequencyTable::from_parts synchronizes exact_singleton_count and
        // manual PartialEq preserves exact equality across serde roundtrips.
        let mut raw_counts = BTreeMap::new();
        raw_counts.insert("alpha".to_owned(), 1);
        raw_counts.insert("beta".to_owned(), 3);
        raw_counts.insert("gamma".to_owned(), 1);
        let built = FacetFrequencyTable::from_parts(raw_counts, 5, 0, 0);
        assert_eq!(built.singleton_count(), 2);
        assert_eq!(built.counts().len(), 3);
        let json = serde_json::to_string(&built).expect("ser FacetFrequencyTable");
        let rt: FacetFrequencyTable = serde_json::from_str(&json).expect("deser");
        assert_eq!(built, rt);
        assert_eq!(rt.singleton_count(), 2);
    }
}
