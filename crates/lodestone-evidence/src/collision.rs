//! Prior-Art Duplicate-Collision Detector & Authorized Non-Colliding Hypothesis Pivot Engine
//! (`CollisionAvoidanceEngine`).
//!
//! Strictly defensive, analytical, and authorized bug-bounty research tooling:
//! - Detects when a candidate [`Finding`] or [`Hypothesis`] collides with already-disclosed
//!   prior art (e.g. `boresight`'s HackerOne corpus, published CVEs, or local `lodestone-store`
//!   findings) across five bounded finite similarity axes: parameterized endpoint-template
//!   Jaccard, CWE exact/family affinity, component overlap, corpus-IDF root-cause Jaccard, and
//!   optional LeJEPA `R^64` cosine similarity.
//! - Synthesizes ranked, genuinely distinct [`NonCollidingPivot`] research hypotheses across
//!   four analytical strategies (`BoresightLateral`, `IronforgeAuthzDrift`,
//!   `ChainGraphComposition` backed by live [`BayesianRiskPropagator`] and
//!   [`ChokePointMinCutAnalyzer`], and `MetamorphNoveltyGate` cosmetic-duplicate filtering).
//! - Generates ZERO offensive exploit payloads or evasion artifacts, and enforces
//!   `requires_gatekeeper_approval == true`, `requires_oracle_verification == true`, and
//!   `auto_submit_prohibited == true` on every emitted pivot.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use lodestone_core::{
    blake3_hex, deterministic_graph_node_id, ChainFinding, DuplicateRiskScore, Finding,
    FindingSeverity, Hypothesis, ProbeAction,
};
use reqwest::Url;
use serde::{Deserialize, Serialize};

use crate::chains::{
    BayesianRiskPropagator, BayesianRiskReport, ChainGraph, ChokePointMinCutAnalyzer,
    ChokePointRanking, RemediationCutPlan,
};
use crate::dedup::canonical_host_key;

/// Expected dimensionality of optional LeJEPA latent state vectors (`R^64`).
pub const LEJEPA_LATENT_DIM: usize = 64;

/// Default lower probability threshold for [`CollisionVerdict::PartialOverlap`].
pub const DEFAULT_PARTIAL_OVERLAP_THRESHOLD: f64 = 0.35;

/// Default lower probability threshold for [`CollisionVerdict::HighCollisionDuplicate`].
pub const DEFAULT_HIGH_COLLISION_THRESHOLD: f64 = 0.70;

/// Default maximum number of top prior-art matches retained in [`CollisionAssessment`].
pub const DEFAULT_MAX_TOP_MATCHES: usize = 10;

/// Compile-time attestation that automated submission of pivoted findings is prohibited.
pub const PIVOT_AUTO_SUBMIT_PROHIBITED: bool = true;

/// Minimum strict collision-probability drop required to accept any pivot.
const MIN_STRICT_DROP_EPS: f64 = 1e-6;

/// Minimum similarity score required for a prior-art match to count toward
/// [`DuplicateRiskScore::prior_art_matches`].
const PRIOR_ART_MATCH_COUNT_FLOOR: f64 = 0.25;

/// Stop-words excluded during root-cause tokenization so generic prose does not inflate overlap.
const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "for", "from", "has", "have",
    "in", "into", "is", "it", "its", "may", "of", "on", "or", "that", "the", "their", "this", "to",
    "under", "using", "via", "when", "where", "which", "with", "without",
];

/// Originating prior-art corpus for a [`PriorArtRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorArtSource {
    /// Publicly disclosed HackerOne report hydrated from `boresight`'s H1 corpus.
    #[serde(alias = "h1", alias = "boresight", alias = "hackerone")]
    BoresightH1,
    /// Published CVE, NVD, CISA KEV, or GHSA advisory.
    #[serde(alias = "cve", alias = "nvd", alias = "ghsa")]
    CveAdvisory,
    /// Previously tracked finding from the local `lodestone-store` SQLite ledger.
    #[serde(alias = "local", alias = "local_ledger", alias = "lodestone_store")]
    LocalStore,
    /// Vendor security bulletin or program-published known-issue disclosure.
    #[serde(alias = "vendor", alias = "known_issue")]
    VendorAdvisory,
}

impl PriorArtSource {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BoresightH1 => "boresight_h1",
            Self::CveAdvisory => "cve_advisory",
            Self::LocalStore => "local_store",
            Self::VendorAdvisory => "vendor_advisory",
        }
    }

    /// Returns `true` when disclosures from this source apply across programs for shared
    /// third-party components even when `program_slug` is empty.
    #[must_use]
    pub const fn is_cross_program_advisory(self) -> bool {
        matches!(self, Self::CveAdvisory | Self::VendorAdvisory)
    }
}

impl fmt::Display for PriorArtSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Thresholded prior-art duplicate collision classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionVerdict {
    /// Low overlap with prior art (`collision_prob < partial_overlap_threshold`).
    Clear,
    /// Moderate overlap (`partial_overlap_threshold <= collision_prob < high_collision_threshold`);
    /// verify novelty carefully or evaluate non-colliding pivots.
    PartialOverlap,
    /// High collision (`collision_prob >= high_collision_threshold`); likely duplicate of a
    /// disclosed report or existing local finding.
    HighCollisionDuplicate,
}

impl CollisionVerdict {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::PartialOverlap => "partial_overlap",
            Self::HighCollisionDuplicate => "high_collision_duplicate",
        }
    }
}

/// Analytical strategy that produced or validated a [`NonCollidingPivot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PivotSource {
    /// Statistical lateral pivot from a disclosed CWE to a correlated, non-colliding distinct CWE
    /// class on the same component/stack using `boresight` co-occurrence priors.
    BoresightLateral,
    /// White-box `SBM/v1` sibling-route pivot from a guarded/reported route to a distinct
    /// unguarded sibling route detected by `ironforge`.
    IronforgeAuthzDrift,
    /// Compound architectural chain pivot backed by live [`ChainGraph`],
    /// [`BayesianRiskPropagator`], and [`ChokePointMinCutAnalyzer`] with a distinct choke point.
    ChainGraphComposition,
    /// Structural novelty-gated pivot evaluated directly by [`MetamorphNoveltyGate`], rejecting
    /// cosmetic/rephrased duplicates while retaining verified distinct root causes.
    MetamorphNoveltyGate,
}

impl PivotSource {
    /// Canonical lowercase snake_case label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BoresightLateral => "boresight_lateral",
            Self::IronforgeAuthzDrift => "ironforge_authz_drift",
            Self::ChainGraphComposition => "chain_graph_composition",
            Self::MetamorphNoveltyGate => "metamorph_novelty_gate",
        }
    }
}

/// Explicit reason why a candidate pivot was filtered out during advisory synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PivotRejectionReason {
    /// Cosmetic or rephrased duplicate (same root cause + same component + no distinct chain).
    RejectedCosmeticDuplicate,
    /// The pivoted target CWE, endpoint, or compound chain itself collides with prior art.
    PivotedTargetAlsoCollides,
    /// Expected post-pivot collision probability did not strictly decrease by the required margin.
    InsufficientCollisionReduction,
    /// Compound chain lacked an independent companion or distinct remediation choke point.
    NoDistinctChainChokePoint,
    /// Pivot produced the exact same deterministic root-cause fingerprint as the colliding finding.
    DuplicateRootCauseFingerprint,
    /// Signal or hint belonged to a different program identifier.
    ProgramMismatch,
}

/// Outcome returned by [`MetamorphNoveltyGate::evaluate_pivot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum NoveltyGateVerdict {
    /// Pivot represents a genuinely distinct root cause or architectural chain with strictly lower
    /// expected prior-art collision probability.
    AcceptedNovel {
        /// Strict collision probability reduction (`original - post_pivot > 0`).
        collision_prob_reduction: f64,
        /// Root-cause token overlap between original candidate and pivot in `[0.0, 1.0]`.
        root_cause_overlap: f64,
        /// Calibrated composite novelty score in `(0.0, 1.0]`.
        novelty_score: f64,
    },
    /// Rejected as a cosmetic/rephrased duplicate of the original colliding finding.
    RejectedCosmeticDuplicate {
        /// Human-readable explanation of why the proposal is cosmetic.
        explanation: String,
        /// Measured root-cause token overlap in `[0.0, 1.0]`.
        root_cause_overlap: f64,
        /// True when component matched the colliding candidate.
        same_component: bool,
        /// True when backed by a distinct compound chain.
        has_distinct_chain: bool,
    },
    /// Rejected for failing a non-cosmetic novelty gate rule (e.g. target also collides).
    RejectedInsufficientNovelty {
        /// Specific machine-readable rejection reason.
        reason: PivotRejectionReason,
        /// Human-readable explanation of the gate failure.
        explanation: String,
    },
}

/// Prior-art disclosure or local finding record indexed by [`CollisionAvoidanceEngine`].
///
/// Hydratable via `serde` from `boresight`'s HackerOne corpus, CVE/NVD/GHSA advisories,
/// vendor known-issue bulletins, or local `lodestone-store` findings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorArtRecord {
    /// Stable report identifier (e.g. `"h1:1428571"`, `"CVE-2025-12345"`, or `finding_key`).
    pub report_id: String,
    /// Originating prior-art corpus.
    pub source: PriorArtSource,
    /// Program slug (e.g. `"acme"` or `"hackerone:acme"`; may be empty for cross-program CVEs).
    #[serde(default)]
    pub program_slug: String,
    /// Optional CWE identifier (e.g. `"CWE-639"`).
    #[serde(default)]
    pub cwe_id: Option<String>,
    /// Affected component, service, or technology stack label.
    #[serde(default)]
    pub component: String,
    /// Endpoint URL or path template (numeric/UUID path segments are normalized automatically).
    #[serde(default)]
    pub endpoint_template: String,
    /// Report or advisory title.
    #[serde(default)]
    pub title: String,
    /// Explicit root-cause tokens (augmented automatically with tokenized title terms).
    #[serde(default)]
    pub root_cause_tokens: Vec<String>,
    /// Optional 64-dimensional LeJEPA latent embedding (`R^64`).
    #[serde(default)]
    pub latent_vec_64: Option<Vec<f32>>,
    /// UNIX timestamp (seconds) when disclosed or locally recorded.
    #[serde(default)]
    pub disclosed_at_unix: i64,
}

impl PriorArtRecord {
    /// Hydrates a [`PriorArtRecord`] from a local [`Finding`] in `lodestone-store`.
    #[must_use]
    pub fn from_finding(
        finding: &Finding,
        component: impl Into<String>,
        mut root_cause_tokens: Vec<String>,
        latent_vec_64: Option<Vec<f32>>,
    ) -> Self {
        let comp = component.into();
        let resolved_component = if comp.trim().is_empty() {
            infer_component_from_url(&finding.target_url)
        } else {
            comp
        };
        if !finding.rule_id.trim().is_empty() {
            root_cause_tokens.push(finding.rule_id.clone());
        }
        if !finding.matcher_name.trim().is_empty() {
            root_cause_tokens.push(finding.matcher_name.clone());
        }
        let report_id = if finding.finding_key.trim().is_empty() {
            format!(
                "local:{}",
                &blake3_hex(
                    format!(
                        "{}|{}|{}",
                        finding.program_id, finding.target_url, finding.rule_id
                    )
                    .as_bytes()
                )[..24]
            )
        } else {
            finding.finding_key.clone()
        };
        Self {
            report_id,
            source: PriorArtSource::LocalStore,
            program_slug: finding.program_id.clone(),
            cwe_id: finding.cwe_id.clone(),
            component: resolved_component,
            endpoint_template: finding.target_url.clone(),
            title: finding.title.clone(),
            root_cause_tokens,
            latent_vec_64,
            disclosed_at_unix: finding.first_seen_unix,
        }
    }
}

/// Candidate finding or research hypothesis assessed for prior-art collision and pivot synthesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionCandidate {
    /// Stable candidate identifier (e.g. `finding.finding_key` or `hypothesis.id`).
    pub candidate_id: String,
    /// Owning program identifier (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Target URL or endpoint path.
    pub target_url: String,
    /// Affected component, service, or stack label.
    pub component: String,
    /// Optional CWE identifier (e.g. `"CWE-639"`).
    #[serde(default)]
    pub cwe_id: Option<String>,
    /// Optional CVE identifier.
    #[serde(default)]
    pub cve_id: Option<String>,
    /// Rule, template, or specialist identifier.
    #[serde(default)]
    pub rule_id: String,
    /// Human-readable title or hypothesis description.
    pub title: String,
    /// Assessed or projected severity tier.
    pub severity: FindingSeverity,
    /// Explicit root-cause tokens (augmented automatically with tokenized title/rule).
    #[serde(default)]
    pub root_cause_tokens: Vec<String>,
    /// Optional 64-dimensional LeJEPA latent embedding (`R^64`).
    #[serde(default)]
    pub latent_vec_64: Option<Vec<f32>>,
    /// Optional [`ChainGraph`] node ID corresponding to this candidate.
    #[serde(default)]
    pub graph_node_id: Option<String>,
}

impl CollisionCandidate {
    /// Builds a [`CollisionCandidate`] directly from a [`Finding`].
    #[must_use]
    pub fn from_finding(finding: &Finding) -> Self {
        let mut tokens = Vec::new();
        if !finding.rule_id.trim().is_empty() {
            tokens.push(finding.rule_id.clone());
        }
        if !finding.matcher_name.trim().is_empty() {
            tokens.push(finding.matcher_name.clone());
        }
        let graph_node_id = if finding.finding_key.trim().is_empty() {
            None
        } else {
            Some(deterministic_graph_node_id(
                &finding.program_id,
                "finding",
                &finding.finding_key,
            ))
        };
        let candidate_id = if finding.finding_key.trim().is_empty() {
            format!(
                "cand_{}",
                &blake3_hex(
                    format!(
                        "{}|{}|{}",
                        finding.program_id, finding.target_url, finding.rule_id
                    )
                    .as_bytes()
                )[..24]
            )
        } else {
            finding.finding_key.clone()
        };
        Self {
            candidate_id,
            program_id: finding.program_id.clone(),
            target_url: finding.target_url.clone(),
            component: infer_component_from_url(&finding.target_url),
            cwe_id: finding.cwe_id.clone(),
            cve_id: finding.cve_id.clone(),
            rule_id: finding.rule_id.clone(),
            title: finding.title.clone(),
            severity: finding.severity,
            root_cause_tokens: tokens,
            latent_vec_64: None,
            graph_node_id,
        }
    }

    /// Builds a [`CollisionCandidate`] directly from a [`Hypothesis`].
    #[must_use]
    pub fn from_hypothesis(hypothesis: &Hypothesis) -> Self {
        let cwe_id = normalize_cwe_id(&hypothesis.vuln_class);
        Self {
            candidate_id: hypothesis.id.clone(),
            program_id: hypothesis.program_id.clone(),
            target_url: hypothesis.target.clone(),
            component: infer_component_from_url(&hypothesis.target),
            cwe_id,
            cve_id: None,
            rule_id: hypothesis.vuln_class.clone(),
            title: format!(
                "Hypothesis {} on {}",
                hypothesis.vuln_class, hypothesis.target
            ),
            severity: FindingSeverity::Medium,
            root_cause_tokens: vec![hypothesis.vuln_class.clone()],
            latent_vec_64: None,
            graph_node_id: None,
        }
    }

    /// Overrides the component or technology stack label.
    #[must_use]
    pub fn with_component(mut self, component: impl Into<String>) -> Self {
        self.component = component.into();
        self
    }

    /// Appends explicit root-cause descriptor tokens.
    #[must_use]
    pub fn with_root_cause_tokens<I, S>(mut self, tokens: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.root_cause_tokens
            .extend(tokens.into_iter().map(Into::into));
        self
    }

    /// Attaches an optional 64-dimensional LeJEPA latent embedding (`R^64`).
    #[must_use]
    pub fn with_latent_vec_64(mut self, vec64: Vec<f32>) -> Self {
        self.latent_vec_64 = Some(vec64);
        self
    }

    /// Attaches an explicit [`ChainGraph`] node ID for chain-composition analysis.
    #[must_use]
    pub fn with_graph_node_id(mut self, node_id: impl Into<String>) -> Self {
        self.graph_node_id = Some(node_id.into());
        self
    }
}

/// Configuration weights and classification thresholds for [`CollisionAvoidanceEngine`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionConfig {
    /// Minimum `collision_prob` classified as [`CollisionVerdict::PartialOverlap`] (default `0.35`).
    pub partial_overlap_threshold: f64,
    /// Minimum `collision_prob` classified as [`CollisionVerdict::HighCollisionDuplicate`] (default `0.70`).
    pub high_collision_threshold: f64,
    /// Weight for normalized endpoint-template Jaccard axis (default `0.30`).
    pub weight_endpoint: f64,
    /// Weight for CWE exact/family similarity axis (default `0.25`).
    pub weight_cwe: f64,
    /// Weight for corpus-IDF root-cause token Jaccard axis (default `0.25`).
    pub weight_root_cause: f64,
    /// Weight for component/stack overlap axis (default `0.10`).
    pub weight_component: f64,
    /// Weight for optional LeJEPA `R^64` cosine similarity axis (default `0.10`).
    pub weight_latent: f64,
    /// Discount multiplier applied to `BoresightH1` / `LocalStore` records from a different program
    /// slug so unrelated programs do not trigger false same-program duplicates (default `0.35`).
    pub cross_program_discount: f64,
    /// Minimum secondary match similarity required to contribute Noisy-OR corroboration lift (default `0.45`).
    pub secondary_corroboration_floor: f64,
    /// Attenuation factor applied to secondary strong matches during corroboration (default `0.25`).
    pub secondary_corroboration_weight: f64,
    /// Maximum top prior-art matches retained per assessment (default `10`).
    pub max_top_matches: usize,
}

impl Default for CollisionConfig {
    fn default() -> Self {
        Self {
            partial_overlap_threshold: DEFAULT_PARTIAL_OVERLAP_THRESHOLD,
            high_collision_threshold: DEFAULT_HIGH_COLLISION_THRESHOLD,
            weight_endpoint: 0.30,
            weight_cwe: 0.25,
            weight_root_cause: 0.25,
            weight_component: 0.10,
            weight_latent: 0.10,
            cross_program_discount: 0.35,
            secondary_corroboration_floor: 0.45,
            secondary_corroboration_weight: 0.25,
            max_top_matches: DEFAULT_MAX_TOP_MATCHES,
        }
    }
}

impl CollisionConfig {
    /// Returns a sanitized copy with finite non-negative weights and ordered thresholds.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let mut partial = sanitize_unit_f64(
            self.partial_overlap_threshold,
            DEFAULT_PARTIAL_OVERLAP_THRESHOLD,
        )
        .clamp(0.05, 0.90);
        let mut high = sanitize_unit_f64(
            self.high_collision_threshold,
            DEFAULT_HIGH_COLLISION_THRESHOLD,
        )
        .clamp(0.10, 0.99);
        if high <= partial {
            high = (partial + 0.10).min(0.99);
            partial = (high - 0.10).max(0.05);
        }

        let mut w_ep = sanitize_nonneg_f64(self.weight_endpoint, 0.30);
        let mut w_cwe = sanitize_nonneg_f64(self.weight_cwe, 0.25);
        let mut w_rc = sanitize_nonneg_f64(self.weight_root_cause, 0.25);
        let mut w_comp = sanitize_nonneg_f64(self.weight_component, 0.10);
        let w_lat = sanitize_nonneg_f64(self.weight_latent, 0.10);
        if w_ep + w_cwe + w_rc + w_comp <= 1e-12 {
            w_ep = 0.30;
            w_cwe = 0.25;
            w_rc = 0.25;
            w_comp = 0.10;
        }

        Self {
            partial_overlap_threshold: partial,
            high_collision_threshold: high,
            weight_endpoint: w_ep,
            weight_cwe: w_cwe,
            weight_root_cause: w_rc,
            weight_component: w_comp,
            weight_latent: w_lat,
            cross_program_discount: sanitize_unit_f64(self.cross_program_discount, 0.35),
            secondary_corroboration_floor: sanitize_unit_f64(
                self.secondary_corroboration_floor,
                0.45,
            )
            .clamp(0.10, 0.95),
            secondary_corroboration_weight: sanitize_unit_f64(
                self.secondary_corroboration_weight,
                0.25,
            )
            .clamp(0.0, 0.50),
            max_top_matches: self.max_top_matches.clamp(1, 100),
        }
    }
}

/// Individual prior-art record overlap breakdown inside [`CollisionAssessment`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionMatch {
    /// Matched prior-art report identifier.
    pub report_id: String,
    /// Originating prior-art corpus.
    pub source: PriorArtSource,
    /// Weighted multi-axis similarity score in `[0.0, 1.0]`.
    pub similarity_score: f64,
    /// CWE affinity in `[0.0, 1.0]` (`1.0` exact, `0.60` same weakness family, `0.0` distinct).
    pub cwe_match: f64,
    /// Normalized parameterized endpoint-template Jaccard similarity in `[0.0, 1.0]`.
    pub endpoint_overlap: f64,
    /// Component/stack overlap in `[0.0, 1.0]`.
    pub component_overlap: f64,
    /// Corpus-IDF weighted root-cause token Jaccard in `[0.0, 1.0]`.
    pub root_cause_overlap: f64,
    /// Optional bounded finite LeJEPA `R^64` cosine similarity in `[-1.0, 1.0]`.
    pub latent_cosine: Option<f64>,
    /// True if the prior-art record targets the same program (or is a cross-program CVE/vendor advisory).
    pub same_program: bool,
    /// Normalized CWE identifier of the matched record, if any.
    pub matched_cwe_id: Option<String>,
    /// Normalized endpoint template of the matched record.
    pub normalized_endpoint: String,
}

/// Calibrated prior-art duplicate collision assessment produced by
/// [`CollisionAvoidanceEngine::assess_collision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionAssessment {
    /// Evaluated candidate identifier.
    pub candidate_id: String,
    /// Evaluated program identifier.
    pub program_id: String,
    /// Normalized endpoint template extracted from the candidate URL/path.
    pub normalized_endpoint_template: String,
    /// Deterministic BLAKE3 root-cause fingerprint of this candidate.
    pub root_cause_fingerprint: String,
    /// Calibrated probability in `[0.0, 1.0]` that this candidate collides with prior art.
    pub collision_prob: f64,
    /// Thresholded collision verdict.
    pub verdict: CollisionVerdict,
    /// Top prior-art matches sorted deterministically by descending `similarity_score`, then `report_id`.
    pub top_matches: Vec<CollisionMatch>,
    /// Sorted root-cause tokens shared with the highest-scoring prior-art matches.
    pub overlapping_root_causes: Vec<String>,
    /// Analytical explanation of overlap drivers or remaining novelty gap.
    pub novelty_gap_summary: String,
    /// Total prior-art records evaluated.
    pub corpus_size_scanned: usize,
}

impl CollisionAssessment {
    /// Converts this assessment into a [`DuplicateRiskScore`] for attaching to
    /// [`Finding::duplicate_risk`] and rendering in `bounty-report-studio` dossiers.
    #[must_use]
    pub fn to_duplicate_risk_score(&self) -> DuplicateRiskScore {
        let risk = sanitize_unit_f64(self.collision_prob, 0.0);
        let match_count = self
            .top_matches
            .iter()
            .filter(|m| m.similarity_score >= PRIOR_ART_MATCH_COUNT_FLOOR)
            .count();
        let prior_art_matches = u32::try_from(match_count).unwrap_or(u32::MAX);

        let top_refs: Vec<String> = self
            .top_matches
            .iter()
            .take(3)
            .map(|m| {
                format!(
                    "{} ({}, sim={:.2})",
                    m.report_id,
                    m.source.as_str(),
                    m.similarity_score
                )
            })
            .collect();

        let banner = if top_refs.is_empty() {
            format!(
                "[{}] collision_prob={:.2}; {}",
                self.verdict.as_str(),
                risk,
                self.novelty_gap_summary
            )
        } else {
            format!(
                "[{}] collision_prob={:.2}; top prior art: {}; {}",
                self.verdict.as_str(),
                risk,
                top_refs.join(", "),
                self.novelty_gap_summary
            )
        };

        DuplicateRiskScore {
            risk,
            banner,
            prior_art_matches,
        }
    }
}

/// Empirical CWE co-occurrence hint hydrated from `boresight`'s disclosed HackerOne corpus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoresightLateralHint {
    /// Colliding or already-disclosed source CWE (e.g. `"CWE-639"`).
    pub source_cwe: String,
    /// Statistically correlated, distinct target CWE to evaluate (e.g. `"CWE-918"`).
    pub target_cwe: String,
    /// Component or technology stack label where the statistical correlation holds.
    pub tech_stack: String,
    /// Empirical co-occurrence probability in `(0.0, 1.0]` observed in `boresight`.
    pub co_occurrence_prob: f64,
    /// Optional median historical bounty USD for `target_cwe` on this stack.
    #[serde(default)]
    pub median_bounty_usd: Option<u32>,
    /// Defensive analytical rationale explaining the distinct vulnerability class.
    pub analytical_rationale: String,
    /// Allowlisted non-destructive [`ProbeAction`] to verify the pivoted hypothesis.
    pub recommended_probe: ProbeAction,
    /// Distinct root-cause descriptor tokens associated with `target_cwe`.
    #[serde(default)]
    pub target_root_cause_tokens: Vec<String>,
}

/// White-box `ironforge` `SBM/v1` clone-drift / sibling-route authorization-drift signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IronforgeSiblingSignal {
    /// Stable `ironforge` signal identifier.
    pub signal_id: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical in-scope repository identifier (`repo:host/org/repo`).
    pub repo_canonical: String,
    /// Guarded or already-patched reference route (e.g. `"/api/v1/users/{id}/orders"`).
    pub reference_guarded_route: String,
    /// Distinct sibling route missing the authorization guard (e.g. `"/api/v1/users/{id}/export"`).
    pub sibling_unguarded_route: String,
    /// Owning controller, service, or component label.
    pub component: String,
    /// Missing guard predicate or middleware detected by `SBM/v1` Datalog rules.
    pub missing_guard: String,
    /// Optional CWE identifier for the sibling authorization drift (defaults to `"CWE-862"`).
    #[serde(default)]
    pub cwe_id: Option<String>,
    /// Repository-relative source file path.
    pub file_path: String,
    /// 1-based line number of the unguarded sibling handler.
    pub line: u32,
    /// Static Datalog analyzer confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Candidate alternative hypothesis submitted directly to [`MetamorphNoveltyGate`] evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProposedPivotHypothesis {
    /// Stable identifier for this proposed hypothesis.
    pub hypothesis_id: String,
    /// Target endpoint URL or route template.
    pub target_endpoint: String,
    /// Target component or stack label.
    pub component: String,
    /// Optional target CWE identifier.
    #[serde(default)]
    pub target_cwe: Option<String>,
    /// Human-readable title of the proposed alternative hypothesis.
    pub title: String,
    /// Explicit root-cause descriptor tokens.
    #[serde(default)]
    pub root_cause_tokens: Vec<String>,
    /// Defensive analytical rationale.
    pub rationale: String,
    /// Allowlisted non-destructive [`ProbeAction`] for verification.
    pub recommended_probe: ProbeAction,
    /// Optional 64-dimensional LeJEPA latent embedding (`R^64`).
    #[serde(default)]
    pub latent_vec_64: Option<Vec<f32>>,
}

/// Configurable rubric enforcing genuine root-cause novelty and rejecting cosmetic duplicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetamorphNoveltyGate {
    /// Minimum strict reduction `original_collision_prob - post_pivot_collision_prob` (default `0.05`).
    pub min_collision_prob_reduction: f64,
    /// Maximum allowed `expected_collision_prob_after_pivot` for an accepted pivot (default `0.60`).
    pub max_post_pivot_collision_prob: f64,
    /// Maximum root-cause token overlap with the colliding candidate on the same component when
    /// no distinct chain is present before flagging as cosmetic duplicate (default `0.75`).
    pub max_root_cause_overlap_with_original: f64,
    /// Require the pivoted hypothesis to carry a strictly distinct root-cause fingerprint (default `true`).
    pub require_distinct_fingerprint: bool,
    /// Require compound chain pivots to identify a distinct remediation choke point (default `true`).
    pub require_distinct_choke_point_for_chains: bool,
}

impl Default for MetamorphNoveltyGate {
    fn default() -> Self {
        Self {
            min_collision_prob_reduction: 0.05,
            max_post_pivot_collision_prob: 0.60,
            max_root_cause_overlap_with_original: 0.75,
            require_distinct_fingerprint: true,
            require_distinct_choke_point_for_chains: true,
        }
    }
}

/// Context passed into [`MetamorphNoveltyGate::evaluate_pivot`].
#[derive(Debug, Clone)]
pub struct NoveltyEvaluationInput<'a> {
    /// Prior-art assessment of the original colliding candidate.
    pub original_assessment: &'a CollisionAssessment,
    /// Component label of the original colliding candidate.
    pub original_component: &'a str,
    /// Optional normalized CWE of the original colliding candidate.
    pub original_cwe: Option<&'a str>,
    /// Tokenized root-cause set of the original colliding candidate.
    pub original_tokens: &'a BTreeSet<String>,
    /// Prior-art assessment of the virtual pivoted candidate.
    pub pivot_assessment: &'a CollisionAssessment,
    /// Component label of the pivoted candidate.
    pub pivot_component: &'a str,
    /// Optional normalized CWE of the pivoted candidate.
    pub pivot_cwe: Option<&'a str>,
    /// Tokenized root-cause set of the pivoted candidate.
    pub pivot_tokens: &'a BTreeSet<String>,
    /// True if backed by a verified multi-member compound [`ChainFinding`].
    pub has_distinct_chain: bool,
    /// True if [`ChokePointMinCutAnalyzer`] identified a distinct remediation choke point.
    pub has_distinct_choke_point: bool,
}

impl MetamorphNoveltyGate {
    /// Returns a sanitized copy with finite, strictly valid rubric bounds.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        Self {
            min_collision_prob_reduction: sanitize_unit_f64(
                self.min_collision_prob_reduction,
                0.05,
            )
            .clamp(MIN_STRICT_DROP_EPS, 0.95),
            max_post_pivot_collision_prob: sanitize_unit_f64(
                self.max_post_pivot_collision_prob,
                0.60,
            )
            .clamp(0.05, 0.95),
            max_root_cause_overlap_with_original: sanitize_unit_f64(
                self.max_root_cause_overlap_with_original,
                0.75,
            )
            .clamp(0.10, 0.99),
            require_distinct_fingerprint: self.require_distinct_fingerprint,
            require_distinct_choke_point_for_chains: self.require_distinct_choke_point_for_chains,
        }
    }

    /// Evaluates whether a proposed pivot represents a genuinely novel non-colliding hypothesis
    /// or must be rejected as a cosmetic duplicate / still-colliding target.
    #[must_use]
    pub fn evaluate_pivot(&self, input: &NoveltyEvaluationInput<'_>) -> NoveltyGateVerdict {
        let gate = self.sanitized();
        let orig_prob = sanitize_unit_f64(input.original_assessment.collision_prob, 0.0);
        let post_prob = sanitize_unit_f64(input.pivot_assessment.collision_prob, 1.0);

        let comp_sim = component_similarity(input.original_component, input.pivot_component);
        let same_component = comp_sim >= 0.85
            || (input.original_component.trim().is_empty()
                && input.pivot_component.trim().is_empty());

        let ep_sim = endpoint_template_similarity(
            &input.original_assessment.normalized_endpoint_template,
            &input.pivot_assessment.normalized_endpoint_template,
        );
        let same_endpoint = ep_sim >= 0.99;

        let cwe_sim = cwe_similarity(input.original_cwe, input.pivot_cwe);
        let same_cwe = match (
            input.original_cwe.and_then(normalize_cwe_id),
            input.pivot_cwe.and_then(normalize_cwe_id),
        ) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };

        let rc_overlap = plain_token_jaccard(input.original_tokens, input.pivot_tokens);
        let identical_fp = input.pivot_assessment.root_cause_fingerprint
            == input.original_assessment.root_cause_fingerprint;

        // 1. Explicit cosmetic-duplicate check: same root cause + same component + no distinct chain.
        if !input.has_distinct_chain {
            if identical_fp {
                return NoveltyGateVerdict::RejectedCosmeticDuplicate {
                    explanation: "identical root-cause fingerprint on the same component without a distinct compound chain".into(),
                    root_cause_overlap: rc_overlap,
                    same_component,
                    has_distinct_chain: false,
                };
            }
            if same_component && same_endpoint && same_cwe {
                return NoveltyGateVerdict::RejectedCosmeticDuplicate {
                    explanation: format!(
                        "cosmetic rephrasing on same component `{}` and normalized endpoint `{}` with unchanged CWE (root_cause_overlap={:.2})",
                        input.pivot_component,
                        input.pivot_assessment.normalized_endpoint_template,
                        rc_overlap
                    ),
                    root_cause_overlap: rc_overlap,
                    same_component,
                    has_distinct_chain: false,
                };
            }
            if same_component
                && rc_overlap >= gate.max_root_cause_overlap_with_original
                && (same_endpoint || cwe_sim >= 0.60)
            {
                return NoveltyGateVerdict::RejectedCosmeticDuplicate {
                    explanation: format!(
                        "high root-cause overlap ({:.2} >= {:.2}) on same component `{}` without a distinct architectural chain",
                        rc_overlap,
                        gate.max_root_cause_overlap_with_original,
                        input.pivot_component
                    ),
                    root_cause_overlap: rc_overlap,
                    same_component,
                    has_distinct_chain: false,
                };
            }
        } else if gate.require_distinct_choke_point_for_chains && !input.has_distinct_choke_point {
            return NoveltyGateVerdict::RejectedInsufficientNovelty {
                reason: PivotRejectionReason::NoDistinctChainChokePoint,
                explanation:
                    "compound chain did not yield a distinct remediation choke point in ChokePointMinCutAnalyzer"
                        .into(),
            };
        }

        // 2. Enforce strictly distinct root-cause fingerprint.
        if gate.require_distinct_fingerprint && identical_fp {
            return NoveltyGateVerdict::RejectedInsufficientNovelty {
                reason: PivotRejectionReason::DuplicateRootCauseFingerprint,
                explanation: "pivoted hypothesis produced the same root-cause fingerprint as the colliding candidate".into(),
            };
        }

        // 3. Reject if the pivoted target itself still collides heavily with prior art.
        if post_prob > gate.max_post_pivot_collision_prob {
            return NoveltyGateVerdict::RejectedInsufficientNovelty {
                reason: PivotRejectionReason::PivotedTargetAlsoCollides,
                explanation: format!(
                    "pivoted target itself collides with prior art (post_pivot_collision_prob={:.2} > max {:.2})",
                    post_prob, gate.max_post_pivot_collision_prob
                ),
            };
        }

        // 4. Enforce strict reduction: expected_collision_prob_after_pivot < original_collision_prob.
        let reduction = orig_prob - post_prob;
        if !(post_prob < orig_prob && reduction >= gate.min_collision_prob_reduction) {
            return NoveltyGateVerdict::RejectedInsufficientNovelty {
                reason: PivotRejectionReason::InsufficientCollisionReduction,
                explanation: format!(
                    "collision probability reduction {:.3} (from {:.3} to {:.3}) does not satisfy strict threshold {:.3}",
                    reduction, orig_prob, post_prob, gate.min_collision_prob_reduction
                ),
            };
        }

        // Composite bounded novelty score in (0.0, 1.0].
        let chain_bonus = if input.has_distinct_chain && input.has_distinct_choke_point {
            0.15
        } else {
            0.0
        };
        let raw_novelty = 0.45 * (1.0 - post_prob)
            + 0.30 * (1.0 - rc_overlap)
            + 0.25 * reduction.clamp(0.0, 1.0)
            + chain_bonus;
        let novelty_score = raw_novelty.clamp(1e-4, 1.0);

        NoveltyGateVerdict::AcceptedNovel {
            collision_prob_reduction: reduction.clamp(0.0, 1.0),
            root_cause_overlap: rc_overlap,
            novelty_score,
        }
    }
}

/// Live [`ChainGraph`], [`BayesianRiskPropagator`], and [`ChokePointMinCutAnalyzer`] evidence
/// backing a [`PivotSource::ChainGraphComposition`] recommendation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainCompositionEvidence {
    /// Deterministic chain identifier from [`ChainFinding::chain_id`].
    pub chain_id: String,
    /// Curated or cross-layer rule name that linked the capabilities.
    pub rule_name: String,
    /// Ordered finding/sink keys participating in the compound chain.
    pub member_finding_ids: Vec<String>,
    /// Independent, non-colliding companion keys composing with the candidate signal.
    pub independent_companion_ids: Vec<String>,
    /// Ordered capability sequence ending in the compound impact label.
    pub capability_path: Vec<String>,
    /// Combined estimated CVSS base score (`0.0..=10.0`).
    pub combined_cvss: f32,
    /// Combined severity label (`"low"`, `"medium"`, `"high"`, `"critical"`).
    pub combined_severity: String,
    /// Program aggregate sink risk from [`BayesianRiskPropagator`].
    pub bayesian_sink_risk: f64,
    /// Probability that at least one high-impact sink is compromised from [`BayesianRiskPropagator`].
    pub bayesian_any_sink_compromise_prob: f64,
    /// Distinct remediation choke-point `node_id` identified by [`ChokePointMinCutAnalyzer`].
    pub distinct_choke_point_node_id: Option<String>,
    /// Canonical key of the distinct remediation choke point.
    pub distinct_choke_point_key: Option<String>,
    /// Counterfactual sink-risk reduction percentage (`0.0..=100.0`) from remediating the choke point.
    pub choke_point_risk_drop_pct: f64,
    /// Percentage of total baseline sink risk eliminated by the program min-cut (`0.0..=100.0`).
    pub min_cut_risk_eliminated_pct: f64,
}

/// Optional multi-source context passed to [`CollisionAvoidanceEngine::propose_non_colliding_pivots`].
#[derive(Debug, Clone)]
pub struct PivotRequest<'a> {
    /// Optional `boresight` empirical CWE co-occurrence hints for lateral pivoting.
    pub lateral_hints: &'a [BoresightLateralHint],
    /// Optional `ironforge` `SBM/v1` sibling-route authorization-drift signals.
    pub sibling_signals: &'a [IronforgeSiblingSignal],
    /// Optional custom or researcher-proposed hypotheses to evaluate via [`MetamorphNoveltyGate`].
    pub custom_hypotheses: &'a [ProposedPivotHypothesis],
    /// Optional custom [`MetamorphNoveltyGate`] rubric (`None` uses [`MetamorphNoveltyGate::default`]).
    pub novelty_gate: Option<MetamorphNoveltyGate>,
    /// Optional live [`ChainGraph`] evaluated with [`BayesianRiskPropagator`] and
    /// [`ChokePointMinCutAnalyzer`].
    pub chain_graph: Option<&'a ChainGraph>,
    /// Maximum accepted pivots returned in [`PivotAdvisoryReport::pivots`] (default `12`).
    pub max_pivots: usize,
}

impl Default for PivotRequest<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> PivotRequest<'a> {
    /// Creates an empty [`PivotRequest`] with default rubric and `max_pivots = 12`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lateral_hints: &[],
            sibling_signals: &[],
            custom_hypotheses: &[],
            novelty_gate: None,
            chain_graph: None,
            max_pivots: 12,
        }
    }

    /// Attaches `boresight` lateral CWE hints.
    #[must_use]
    pub const fn with_lateral_hints(mut self, hints: &'a [BoresightLateralHint]) -> Self {
        self.lateral_hints = hints;
        self
    }

    /// Attaches `ironforge` `SBM/v1` sibling-route AuthZ-drift signals.
    #[must_use]
    pub const fn with_sibling_signals(mut self, signals: &'a [IronforgeSiblingSignal]) -> Self {
        self.sibling_signals = signals;
        self
    }

    /// Attaches custom hypotheses to filter through [`MetamorphNoveltyGate`].
    #[must_use]
    pub const fn with_custom_hypotheses(
        mut self,
        hypotheses: &'a [ProposedPivotHypothesis],
    ) -> Self {
        self.custom_hypotheses = hypotheses;
        self
    }

    /// Overrides the [`MetamorphNoveltyGate`] novelty rubric.
    #[must_use]
    pub const fn with_novelty_gate(mut self, gate: MetamorphNoveltyGate) -> Self {
        self.novelty_gate = Some(gate);
        self
    }

    /// Attaches a live [`ChainGraph`] for compound-chain pivot synthesis.
    #[must_use]
    pub const fn with_chain_graph(mut self, graph: &'a ChainGraph) -> Self {
        self.chain_graph = Some(graph);
        self
    }

    /// Sets the maximum number of accepted pivots returned.
    #[must_use]
    pub const fn with_max_pivots(mut self, max_pivots: usize) -> Self {
        self.max_pivots = max_pivots;
        self
    }
}

/// Ranked, verified non-colliding defensive research hypothesis pivot.
///
/// Always enforces `requires_gatekeeper_approval == true`, `requires_oracle_verification == true`,
/// and `auto_submit_prohibited == true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonCollidingPivot {
    /// Deterministic BLAKE3 pivot identifier.
    pub pivot_id: String,
    /// Analytical strategy that synthesized this pivot.
    pub source: PivotSource,
    /// Concise human-readable title of the pivoted hypothesis.
    pub title: String,
    /// Target component or technology stack.
    pub target_component: String,
    /// Normalized endpoint template targeted by the pivot.
    pub target_endpoint_template: String,
    /// Target normalized CWE identifier, if applicable.
    pub target_cwe: Option<String>,
    /// Distinct sorted root-cause descriptor tokens.
    pub root_cause_tokens: Vec<String>,
    /// Deterministic BLAKE3 root-cause fingerprint (strictly distinct from the colliding candidate).
    pub root_cause_fingerprint: String,
    /// Re-evaluated prior-art collision probability in `[0.0, 1.0]`, strictly below the original.
    pub expected_collision_prob_after_pivot: f64,
    /// Strict reduction `original_collision_prob - expected_collision_prob_after_pivot > 0`.
    pub collision_prob_reduction: f64,
    /// Calibrated novelty score in `(0.0, 1.0]`.
    pub novelty_score: f64,
    /// Composite deterministic ranking score in `[0.0, 1.0]`.
    pub priority_score: f64,
    /// Allowlisted non-destructive [`ProbeAction`] recommended for verification.
    pub recommended_probe: ProbeAction,
    /// Analytical rationale explaining why this pivot avoids the prior-art collision.
    pub analytical_rationale: String,
    /// Optional compound-chain evidence populated for [`PivotSource::ChainGraphComposition`].
    pub chain_evidence: Option<ChainCompositionEvidence>,
    /// Mandatory gatekeeper approval requirement (always `true`).
    pub requires_gatekeeper_approval: bool,
    /// Mandatory deterministic oracle verification requirement (always `true`).
    pub requires_oracle_verification: bool,
    /// Mandatory prohibition on automated platform submission (always `true`).
    pub auto_submit_prohibited: bool,
}

impl NonCollidingPivot {
    /// Verifies that all mandatory defensive governance & strict collision-reduction invariants hold.
    #[must_use]
    pub fn verify_safety_invariants(&self, original_collision_prob: f64) -> bool {
        self.requires_gatekeeper_approval
            && self.requires_oracle_verification
            && self.auto_submit_prohibited
            && self.expected_collision_prob_after_pivot.is_finite()
            && self.collision_prob_reduction.is_finite()
            && self.novelty_score.is_finite()
            && self.priority_score.is_finite()
            && (0.0..=1.0).contains(&self.expected_collision_prob_after_pivot)
            && original_collision_prob.is_finite()
            && self.expected_collision_prob_after_pivot < original_collision_prob
    }

    /// Converts this pivot into a new `Candidate` [`Hypothesis`] ready for gatekeeper approval
    /// and bounded non-destructive oracle probing.
    #[must_use]
    pub fn to_hypothesis(&self, program_id: &str, prior_prob: f64, probe_budget: u8) -> Hypothesis {
        let vuln_class = self
            .target_cwe
            .clone()
            .unwrap_or_else(|| self.source.as_str().to_owned());
        Hypothesis::new(
            program_id,
            self.target_endpoint_template.clone(),
            vuln_class,
            prior_prob,
            probe_budget,
        )
    }
}

/// Audit record for a candidate pivot filtered out by prior-art verification or
/// [`MetamorphNoveltyGate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RejectedPivot {
    /// Analytical source that generated the rejected candidate.
    pub source: PivotSource,
    /// Title of the rejected candidate pivot.
    pub title: String,
    /// Normalized endpoint template of the rejected candidate.
    pub target_endpoint_template: String,
    /// Optional target CWE of the rejected candidate.
    pub target_cwe: Option<String>,
    /// Re-evaluated post-pivot collision probability in `[0.0, 1.0]`.
    pub expected_collision_prob_after_pivot: f64,
    /// Machine-readable rejection reason.
    pub reason: PivotRejectionReason,
    /// Human-readable explanation of why the pivot was rejected.
    pub explanation: String,
}

/// Complete ranked pivot advisory report returned by
/// [`CollisionAvoidanceEngine::propose_non_colliding_pivots`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PivotAdvisoryReport {
    /// Original colliding candidate identifier.
    pub candidate_id: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Original candidate's calibrated prior-art collision probability.
    pub original_collision_prob: f64,
    /// Original candidate's collision verdict.
    pub original_verdict: CollisionVerdict,
    /// Accepted non-colliding pivots sorted deterministically by descending `priority_score`.
    pub pivots: Vec<NonCollidingPivot>,
    /// Rejected cosmetic duplicates and colliding/insufficient pivots with explicit explanations.
    pub rejected_pivots: Vec<RejectedPivot>,
    /// Live Noisy-OR Bayesian attack-graph risk report when `chain_graph` was provided.
    pub bayesian_risk_report: Option<BayesianRiskReport>,
    /// Live Dinic min-cut choke-point remediation plan when `chain_graph` was provided.
    pub remediation_cut_plan: Option<RemediationCutPlan>,
}

#[derive(Debug, Clone)]
struct IndexedPriorArt {
    record: PriorArtRecord,
    norm_program_slug: String,
    norm_cwe: Option<String>,
    norm_endpoint: String,
    endpoint_tokens: BTreeSet<String>,
    component_tokens: BTreeSet<String>,
    root_cause_tokens: BTreeSet<String>,
    latent_vec_64: Option<[f32; LEJEPA_LATENT_DIM]>,
}

/// Multi-signal prior-art duplicate collision detector and non-colliding hypothesis pivot advisor.
#[derive(Debug, Clone)]
pub struct CollisionAvoidanceEngine {
    config: CollisionConfig,
    records: BTreeMap<String, IndexedPriorArt>,
    token_doc_freq: BTreeMap<String, usize>,
}

impl Default for CollisionAvoidanceEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl CollisionAvoidanceEngine {
    /// Creates an empty [`CollisionAvoidanceEngine`] with default weights and thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(CollisionConfig::default())
    }

    /// Creates an empty [`CollisionAvoidanceEngine`] with explicit sanitized [`CollisionConfig`].
    #[must_use]
    pub fn with_config(config: CollisionConfig) -> Self {
        Self {
            config: config.sanitized(),
            records: BTreeMap::new(),
            token_doc_freq: BTreeMap::new(),
        }
    }

    /// Returns the active sanitized [`CollisionConfig`].
    #[must_use]
    pub const fn config(&self) -> &CollisionConfig {
        &self.config
    }

    /// Returns the number of indexed prior-art records currently loaded.
    #[must_use]
    pub fn corpus_len(&self) -> usize {
        self.records.len()
    }

    /// Ingests (or deterministically replaces by `report_id`) a single [`PriorArtRecord`],
    /// updating corpus IDF token frequencies incrementally.
    pub fn ingest_prior_art(&mut self, record: PriorArtRecord) {
        let key = if record.report_id.trim().is_empty() {
            format!(
                "prior_{}",
                &blake3_hex(
                    format!(
                        "{}|{}|{}|{}",
                        record.source.as_str(),
                        record.program_slug,
                        record.endpoint_template,
                        record.title
                    )
                    .as_bytes()
                )[..24]
            )
        } else {
            record.report_id.trim().to_owned()
        };

        if let Some(prev) = self.records.remove(&key) {
            for tok in &prev.root_cause_tokens {
                if let Some(cnt) = self.token_doc_freq.get_mut(tok) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.token_doc_freq.remove(tok);
                    }
                }
            }
        }

        let norm_program_slug = normalize_program_slug(&record.program_slug);
        let norm_cwe = record.cwe_id.as_deref().and_then(normalize_cwe_id);
        let norm_endpoint = normalize_endpoint_template(&record.endpoint_template);
        let endpoint_tokens = extract_endpoint_feature_tokens(&norm_endpoint);
        let component_tokens = tokenize_component(&record.component);
        let root_cause_tokens =
            build_root_cause_token_set(&record.root_cause_tokens, &record.title);
        let latent_vec_64 = record
            .latent_vec_64
            .as_deref()
            .and_then(parse_finite_latent_64);

        for tok in &root_cause_tokens {
            *self.token_doc_freq.entry(tok.clone()).or_insert(0) += 1;
        }

        let mut normalized_record = record;
        normalized_record.report_id = key.clone();

        self.records.insert(
            key,
            IndexedPriorArt {
                record: normalized_record,
                norm_program_slug,
                norm_cwe,
                norm_endpoint,
                endpoint_tokens,
                component_tokens,
                root_cause_tokens,
                latent_vec_64,
            },
        );
    }

    /// Ingests an iterator of [`PriorArtRecord`]s into the prior-art corpus.
    pub fn ingest_prior_art_batch<I>(&mut self, records: I)
    where
        I: IntoIterator<Item = PriorArtRecord>,
    {
        for rec in records {
            self.ingest_prior_art(rec);
        }
    }

    /// Convenience helper hydrating and indexing a local [`Finding`] from `lodestone-store`.
    pub fn ingest_local_finding(
        &mut self,
        finding: &Finding,
        component: impl Into<String>,
        root_cause_tokens: Vec<String>,
        latent_vec_64: Option<Vec<f32>>,
    ) {
        self.ingest_prior_art(PriorArtRecord::from_finding(
            finding,
            component,
            root_cause_tokens,
            latent_vec_64,
        ));
    }

    /// Evaluates multi-axis prior-art collision probability for a [`CollisionCandidate`].
    #[must_use]
    pub fn assess_collision(&self, candidate: &CollisionCandidate) -> CollisionAssessment {
        let cand_prog = normalize_program_slug(&candidate.program_id);
        let cand_cwe = candidate.cwe_id.as_deref().and_then(normalize_cwe_id);
        let cand_endpoint = normalize_endpoint_template(&candidate.target_url);
        let cand_endpoint_tokens = extract_endpoint_feature_tokens(&cand_endpoint);
        let cand_component_tokens = tokenize_component(&candidate.component);
        let cand_rc_tokens = build_candidate_root_cause_tokens(candidate);
        let cand_latent = candidate
            .latent_vec_64
            .as_deref()
            .and_then(parse_finite_latent_64);
        let root_cause_fingerprint = compute_root_cause_fingerprint(
            &candidate.component,
            cand_cwe.as_deref(),
            &cand_endpoint,
            &cand_rc_tokens,
        );

        let corpus_size = self.records.len();
        if corpus_size == 0 {
            return CollisionAssessment {
                candidate_id: candidate.candidate_id.clone(),
                program_id: candidate.program_id.clone(),
                normalized_endpoint_template: cand_endpoint,
                root_cause_fingerprint,
                collision_prob: 0.0,
                verdict: CollisionVerdict::Clear,
                top_matches: Vec::new(),
                overlapping_root_causes: Vec::new(),
                novelty_gap_summary: "no prior-art records indexed; candidate appears clear".into(),
                corpus_size_scanned: 0,
            };
        }

        let mut scored: Vec<(CollisionMatch, BTreeSet<String>)> = Vec::with_capacity(corpus_size);

        for rec in self.records.values() {
            let endpoint_overlap = endpoint_token_jaccard(
                &cand_endpoint,
                &cand_endpoint_tokens,
                &rec.norm_endpoint,
                &rec.endpoint_tokens,
                !candidate.target_url.trim().is_empty(),
                !rec.record.endpoint_template.trim().is_empty(),
            );
            let cwe_match = cwe_similarity(cand_cwe.as_deref(), rec.norm_cwe.as_deref());
            let component_overlap = token_set_jaccard(
                &cand_component_tokens,
                &rec.component_tokens,
                !candidate.component.trim().is_empty()
                    && candidate
                        .component
                        .trim()
                        .eq_ignore_ascii_case(rec.record.component.trim()),
            );
            let root_cause_overlap =
                self.idf_weighted_jaccard(&cand_rc_tokens, &rec.root_cause_tokens);
            let latent_cosine = match (cand_latent.as_ref(), rec.latent_vec_64.as_ref()) {
                (Some(a), Some(b)) => bounded_cosine_similarity_64(a, b),
                _ => None,
            };

            let mut weighted_sum = self.config.weight_endpoint * endpoint_overlap
                + self.config.weight_cwe * cwe_match
                + self.config.weight_root_cause * root_cause_overlap
                + self.config.weight_component * component_overlap;
            let mut active_weight = self.config.weight_endpoint
                + self.config.weight_cwe
                + self.config.weight_root_cause
                + self.config.weight_component;

            if let Some(cos) = latent_cosine {
                weighted_sum += self.config.weight_latent * cos.max(0.0);
                active_weight += self.config.weight_latent;
            }

            let base_sim = if active_weight > 1e-12 && weighted_sum.is_finite() {
                (weighted_sum / active_weight).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let same_program = if rec.norm_program_slug.is_empty() {
                rec.record.source.is_cross_program_advisory()
            } else {
                !cand_prog.is_empty() && cand_prog == rec.norm_program_slug
            };

            let program_factor = if same_program {
                1.0
            } else if rec.record.source.is_cross_program_advisory() {
                0.90
            } else {
                self.config.cross_program_discount
            };

            let similarity_score = sanitize_unit_f64(base_sim * program_factor, 0.0);

            let shared_tokens: BTreeSet<String> = cand_rc_tokens
                .intersection(&rec.root_cause_tokens)
                .cloned()
                .collect();

            scored.push((
                CollisionMatch {
                    report_id: rec.record.report_id.clone(),
                    source: rec.record.source,
                    similarity_score,
                    cwe_match,
                    endpoint_overlap,
                    component_overlap,
                    root_cause_overlap,
                    latent_cosine,
                    same_program,
                    matched_cwe_id: rec.norm_cwe.clone(),
                    normalized_endpoint: rec.norm_endpoint.clone(),
                },
                shared_tokens,
            ));
        }

        scored.sort_by(|(a, _), (b, _)| {
            b.similarity_score
                .total_cmp(&a.similarity_score)
                .then_with(|| a.report_id.cmp(&b.report_id))
                .then_with(|| a.source.cmp(&b.source))
        });

        let collision_prob = self.aggregate_collision_prob(&scored);
        let verdict = self.classify_verdict(collision_prob);

        let mut overlapping_set: BTreeSet<String> = BTreeSet::new();
        for (m, shared) in scored.iter().take(3) {
            if m.similarity_score >= PRIOR_ART_MATCH_COUNT_FLOOR {
                overlapping_set.extend(shared.iter().cloned());
            }
        }
        let overlapping_root_causes: Vec<String> = overlapping_set.into_iter().collect();

        let top_matches: Vec<CollisionMatch> = scored
            .into_iter()
            .take(self.config.max_top_matches)
            .filter(|(m, _)| m.similarity_score > 0.0)
            .map(|(m, _)| m)
            .collect();

        let novelty_gap_summary = build_novelty_gap_summary(
            verdict,
            collision_prob,
            &top_matches,
            &overlapping_root_causes,
        );

        CollisionAssessment {
            candidate_id: candidate.candidate_id.clone(),
            program_id: candidate.program_id.clone(),
            normalized_endpoint_template: cand_endpoint,
            root_cause_fingerprint,
            collision_prob,
            verdict,
            top_matches,
            overlapping_root_causes,
            novelty_gap_summary,
            corpus_size_scanned: corpus_size,
        }
    }

    /// Convenience wrapper evaluating prior-art collision directly for a [`Finding`].
    #[must_use]
    pub fn assess_finding_collision(&self, finding: &Finding) -> CollisionAssessment {
        let candidate = CollisionCandidate::from_finding(finding);
        self.assess_collision(&candidate)
    }

    /// Synthesizes ranked, genuinely distinct [`NonCollidingPivot`] recommendations across
    /// `BoresightLateral`, `IronforgeAuthzDrift`, `ChainGraphComposition`, and
    /// `MetamorphNoveltyGate`.
    ///
    /// Every accepted pivot is verified against the full prior-art corpus and [`MetamorphNoveltyGate`]
    /// to guarantee `expected_collision_prob_after_pivot < assessment.collision_prob`, distinct
    /// root-cause fingerprint, and mandatory defensive safety flags.
    #[must_use]
    pub fn propose_non_colliding_pivots(
        &self,
        assessment: &CollisionAssessment,
        candidate: &CollisionCandidate,
        request: &PivotRequest<'_>,
    ) -> PivotAdvisoryReport {
        let gate = request.novelty_gate.as_ref().map_or_else(
            MetamorphNoveltyGate::default,
            MetamorphNoveltyGate::sanitized,
        );

        let sanitized_base_prob = sanitize_unit_f64(assessment.collision_prob, 0.0);
        let mut clean_assessment = assessment.clone();
        clean_assessment.collision_prob = sanitized_base_prob;

        let orig_tokens = build_candidate_root_cause_tokens(candidate);
        let orig_cwe = candidate.cwe_id.as_deref().and_then(normalize_cwe_id);

        let mut accepted_by_fp: BTreeMap<String, NonCollidingPivot> = BTreeMap::new();
        let mut rejected_pivots: Vec<RejectedPivot> = Vec::new();

        // Strategy 1: BoresightLateral (distinct correlated CWEs on the same stack, verified non-colliding).
        self.synthesize_boresight_lateral_pivots(
            &clean_assessment,
            candidate,
            orig_cwe.as_deref(),
            &orig_tokens,
            request.lateral_hints,
            &gate,
            &mut accepted_by_fp,
            &mut rejected_pivots,
        );

        // Strategy 2: IronforgeAuthzDrift (distinct unguarded sibling routes from SBM/v1 clone-drift).
        self.synthesize_ironforge_sibling_pivots(
            &clean_assessment,
            candidate,
            orig_cwe.as_deref(),
            &orig_tokens,
            request.sibling_signals,
            &gate,
            &mut accepted_by_fp,
            &mut rejected_pivots,
        );

        // Strategy 3: ChainGraphComposition (live BayesianRiskPropagator + ChokePointMinCutAnalyzer).
        let (bayesian_risk_report, remediation_cut_plan) = if let Some(graph) = request.chain_graph
        {
            let propagator = BayesianRiskPropagator::new();
            let bayesian = propagator.propagate(graph, &candidate.program_id);
            let cut_analyzer = ChokePointMinCutAnalyzer::new();
            let cut_plan = cut_analyzer.analyze(graph, &candidate.program_id);
            let chains = graph.synthesize_chains(&candidate.program_id);

            self.synthesize_chain_composition_pivots(
                &clean_assessment,
                candidate,
                orig_cwe.as_deref(),
                &orig_tokens,
                &chains,
                &bayesian,
                &cut_plan,
                &gate,
                &mut accepted_by_fp,
                &mut rejected_pivots,
            );
            (Some(bayesian), Some(cut_plan))
        } else {
            (None, None)
        };

        // Strategy 4: MetamorphNoveltyGate direct evaluation of custom/reframed hypotheses.
        self.evaluate_custom_hypotheses(
            &clean_assessment,
            candidate,
            orig_cwe.as_deref(),
            &orig_tokens,
            request.custom_hypotheses,
            &gate,
            &mut accepted_by_fp,
            &mut rejected_pivots,
        );

        let mut pivots: Vec<NonCollidingPivot> = accepted_by_fp.into_values().collect();
        pivots.sort_by(|a, b| {
            b.priority_score
                .total_cmp(&a.priority_score)
                .then_with(|| {
                    a.expected_collision_prob_after_pivot
                        .total_cmp(&b.expected_collision_prob_after_pivot)
                })
                .then_with(|| a.pivot_id.cmp(&b.pivot_id))
        });
        pivots.truncate(request.max_pivots.clamp(1, 64));

        rejected_pivots.sort_by(|a, b| {
            a.source
                .cmp(&b.source)
                .then_with(|| a.reason.cmp(&b.reason))
                .then_with(|| a.title.cmp(&b.title))
                .then_with(|| a.target_endpoint_template.cmp(&b.target_endpoint_template))
        });

        PivotAdvisoryReport {
            candidate_id: candidate.candidate_id.clone(),
            program_id: candidate.program_id.clone(),
            original_collision_prob: clean_assessment.collision_prob,
            original_verdict: clean_assessment.verdict,
            pivots,
            rejected_pivots,
            bayesian_risk_report,
            remediation_cut_plan,
        }
    }

    /// Convenience wrapper proposing non-colliding pivots directly from a [`Finding`].
    #[must_use]
    pub fn propose_pivots_for_finding(
        &self,
        assessment: &CollisionAssessment,
        finding: &Finding,
        request: &PivotRequest<'_>,
    ) -> PivotAdvisoryReport {
        let candidate = CollisionCandidate::from_finding(finding);
        self.propose_non_colliding_pivots(assessment, &candidate, request)
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_boresight_lateral_pivots(
        &self,
        assessment: &CollisionAssessment,
        candidate: &CollisionCandidate,
        orig_cwe: Option<&str>,
        orig_tokens: &BTreeSet<String>,
        hints: &[BoresightLateralHint],
        gate: &MetamorphNoveltyGate,
        accepted: &mut BTreeMap<String, NonCollidingPivot>,
        rejected: &mut Vec<RejectedPivot>,
    ) {
        for hint in hints {
            let hint_src_cwe = normalize_cwe_id(&hint.source_cwe);
            let hint_tgt_cwe = normalize_cwe_id(&hint.target_cwe);
            let cwe_rel = cwe_similarity(orig_cwe, hint_src_cwe.as_deref());
            let stack_sim = component_similarity(&candidate.component, &hint.tech_stack);

            // Hint must relate either to the candidate's CWE/family or its component/stack.
            if cwe_rel < 0.60 && stack_sim < 0.30 {
                continue;
            }

            let target_component = if candidate.component.trim().is_empty() {
                hint.tech_stack.clone()
            } else {
                candidate.component.clone()
            };
            let target_cwe_label = hint_tgt_cwe
                .clone()
                .unwrap_or_else(|| hint.target_cwe.trim().to_owned());

            let mut pivot_tokens = hint.target_root_cause_tokens.clone();
            if pivot_tokens.is_empty() {
                pivot_tokens.push(format!(
                    "lateral_{}",
                    target_cwe_label.to_ascii_lowercase().replace('-', "_")
                ));
            }

            let title = format!(
                "Lateral pivot to {} on {} (correlated with {})",
                target_cwe_label, target_component, hint.source_cwe
            );
            let virtual_cand = CollisionCandidate {
                candidate_id: format!("{}:lateral:{}", candidate.candidate_id, target_cwe_label),
                program_id: candidate.program_id.clone(),
                target_url: candidate.target_url.clone(),
                component: target_component.clone(),
                cwe_id: hint_tgt_cwe.clone(),
                cve_id: None,
                rule_id: String::new(),
                title: title.clone(),
                severity: candidate.severity,
                root_cause_tokens: pivot_tokens,
                latent_vec_64: None,
                graph_node_id: None,
            };

            let pivot_assessment = self.assess_collision(&virtual_cand);
            let pivot_token_set = build_candidate_root_cause_tokens(&virtual_cand);
            let verdict = gate.evaluate_pivot(&NoveltyEvaluationInput {
                original_assessment: assessment,
                original_component: &candidate.component,
                original_cwe: orig_cwe,
                original_tokens: orig_tokens,
                pivot_assessment: &pivot_assessment,
                pivot_component: &target_component,
                pivot_cwe: hint_tgt_cwe.as_deref(),
                pivot_tokens: &pivot_token_set,
                has_distinct_chain: false,
                has_distinct_choke_point: false,
            });

            let co_prob = sanitize_unit_f64(hint.co_occurrence_prob, 0.25);
            let bounty_bonus = hint
                .median_bounty_usd
                .map_or(0.0, |b| (f64::from(b.min(25_000)) / 25_000.0) * 0.10);
            let signal_strength =
                (0.80 * co_prob + 0.10 * stack_sim + bounty_bonus).clamp(0.0, 1.0);

            record_pivot_verdict(
                PivotVerdictContext {
                    source: PivotSource::BoresightLateral,
                    title,
                    target_component,
                    target_cwe: hint_tgt_cwe,
                    pivot_token_set,
                    pivot_assessment,
                    recommended_probe: hint.recommended_probe,
                    analytical_rationale: hint.analytical_rationale.clone(),
                    signal_strength,
                    chain_evidence: None,
                    original_collision_prob: assessment.collision_prob,
                },
                verdict,
                accepted,
                rejected,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_ironforge_sibling_pivots(
        &self,
        assessment: &CollisionAssessment,
        candidate: &CollisionCandidate,
        orig_cwe: Option<&str>,
        orig_tokens: &BTreeSet<String>,
        signals: &[IronforgeSiblingSignal],
        gate: &MetamorphNoveltyGate,
        accepted: &mut BTreeMap<String, NonCollidingPivot>,
        rejected: &mut Vec<RejectedPivot>,
    ) {
        let cand_prog = normalize_program_slug(&candidate.program_id);

        for sig in signals {
            let sig_prog = normalize_program_slug(&sig.program_id);
            let sibling_ep = normalize_endpoint_template(&sig.sibling_unguarded_route);
            let target_cwe = sig
                .cwe_id
                .as_deref()
                .and_then(normalize_cwe_id)
                .or_else(|| Some("CWE-862".into()));
            let title = format!(
                "Sibling AuthZ drift on {} missing guard `{}` ({}:{})",
                sibling_ep, sig.missing_guard, sig.file_path, sig.line
            );

            if !cand_prog.is_empty() && !sig_prog.is_empty() && cand_prog != sig_prog {
                rejected.push(RejectedPivot {
                    source: PivotSource::IronforgeAuthzDrift,
                    title,
                    target_endpoint_template: sibling_ep,
                    target_cwe,
                    expected_collision_prob_after_pivot: assessment.collision_prob,
                    reason: PivotRejectionReason::ProgramMismatch,
                    explanation: format!(
                        "ironforge signal program `{}` does not match candidate program `{}`",
                        sig.program_id, candidate.program_id
                    ),
                });
                continue;
            }

            let ref_ep = normalize_endpoint_template(&sig.reference_guarded_route);
            let ref_overlap =
                endpoint_template_similarity(&assessment.normalized_endpoint_template, &ref_ep);
            let comp_overlap = component_similarity(&candidate.component, &sig.component);
            if ref_overlap < 0.25 && comp_overlap < 0.30 {
                continue;
            }

            let mut pivot_tokens = vec![
                "authz_drift".to_owned(),
                "sbm_v1_clone_drift".to_owned(),
                sig.missing_guard.clone(),
            ];
            for seg in extract_static_path_segments(&sibling_ep) {
                pivot_tokens.push(seg);
            }

            let target_component = if sig.component.trim().is_empty() {
                candidate.component.clone()
            } else {
                sig.component.clone()
            };

            let virtual_cand = CollisionCandidate {
                candidate_id: format!("{}:sibling:{}", candidate.candidate_id, sig.signal_id),
                program_id: candidate.program_id.clone(),
                target_url: sig.sibling_unguarded_route.clone(),
                component: target_component.clone(),
                cwe_id: target_cwe.clone(),
                cve_id: None,
                rule_id: String::new(),
                title: title.clone(),
                severity: FindingSeverity::High,
                root_cause_tokens: pivot_tokens,
                latent_vec_64: None,
                graph_node_id: None,
            };

            let pivot_assessment = self.assess_collision(&virtual_cand);
            let pivot_token_set = build_candidate_root_cause_tokens(&virtual_cand);
            let verdict = gate.evaluate_pivot(&NoveltyEvaluationInput {
                original_assessment: assessment,
                original_component: &candidate.component,
                original_cwe: orig_cwe,
                original_tokens: orig_tokens,
                pivot_assessment: &pivot_assessment,
                pivot_component: &target_component,
                pivot_cwe: target_cwe.as_deref(),
                pivot_tokens: &pivot_token_set,
                has_distinct_chain: false,
                has_distinct_choke_point: false,
            });

            let conf = sanitize_unit_f64(f64::from(sig.confidence), 0.50);
            let signal_strength =
                (0.70 * conf + 0.30 * ref_overlap.max(comp_overlap)).clamp(0.0, 1.0);
            let rationale = format!(
                "White-box ironforge SBM/v1 clone-drift analysis detected that sibling route `{}` in `{}` ({}:{}) lacks authorization guard `{}` enforced on reference route `{}`.",
                sibling_ep, sig.repo_canonical, sig.file_path, sig.line, sig.missing_guard, ref_ep
            );

            record_pivot_verdict(
                PivotVerdictContext {
                    source: PivotSource::IronforgeAuthzDrift,
                    title,
                    target_component,
                    target_cwe,
                    pivot_token_set,
                    pivot_assessment,
                    recommended_probe: ProbeAction::AuthzDiffCheck,
                    analytical_rationale: rationale,
                    signal_strength,
                    chain_evidence: None,
                    original_collision_prob: assessment.collision_prob,
                },
                verdict,
                accepted,
                rejected,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_chain_composition_pivots(
        &self,
        assessment: &CollisionAssessment,
        candidate: &CollisionCandidate,
        orig_cwe: Option<&str>,
        orig_tokens: &BTreeSet<String>,
        chains: &[ChainFinding],
        bayesian: &BayesianRiskReport,
        cut_plan: &RemediationCutPlan,
        gate: &MetamorphNoveltyGate,
        accepted: &mut BTreeMap<String, NonCollidingPivot>,
        rejected: &mut Vec<RejectedPivot>,
    ) {
        // Known prior-art report IDs & matched endpoints for the same program to filter out
        // companions that are themselves already disclosed/patched.
        let mut known_prior_ids: BTreeSet<String> = BTreeSet::new();
        for m in &assessment.top_matches {
            if m.similarity_score >= PRIOR_ART_MATCH_COUNT_FLOOR {
                known_prior_ids.insert(m.report_id.clone());
            }
        }
        for rec in self.records.values() {
            if rec.norm_program_slug == normalize_program_slug(&candidate.program_id)
                || rec.record.source.is_cross_program_advisory()
            {
                known_prior_ids.insert(rec.record.report_id.clone());
            }
        }

        let cand_host = canonical_host_key(&candidate.target_url);

        for chain in chains {
            // Check whether this chain involves the colliding candidate (directly by ID/URL or
            // via host/endpoint correspondence).
            let involves_candidate = chain.member_finding_ids.iter().any(|mid| {
                mid == &candidate.candidate_id
                    || normalize_endpoint_template(mid) == assessment.normalized_endpoint_template
                    || (!cand_host.is_empty() && canonical_host_key(mid) == cand_host)
            });
            if !involves_candidate {
                continue;
            }

            // Identify genuinely independent, non-colliding companion members in the chain.
            // Preserve valid same-host companions on distinct endpoints AND relative-URL
            // companions (where `cand_host` is empty), while still excluding bare host-only IDs
            // that merely repeat `cand_host`.
            let independent_companions: Vec<String> = chain
                .member_finding_ids
                .iter()
                .filter(|mid| {
                    *mid != &candidate.candidate_id
                        && !known_prior_ids.contains(*mid)
                        && normalize_endpoint_template(mid)
                            != assessment.normalized_endpoint_template
                        && (cand_host.is_empty() || !mid.trim().eq_ignore_ascii_case(&cand_host))
                })
                .cloned()
                .collect();

            let title = format!(
                "Compound chain `{}` ({}, CVSS {:.1})",
                chain.score.rule_name, chain.score.combined_severity, chain.score.combined_cvss
            );

            if independent_companions.is_empty() {
                rejected.push(RejectedPivot {
                    source: PivotSource::ChainGraphComposition,
                    title,
                    target_endpoint_template: assessment.normalized_endpoint_template.clone(),
                    target_cwe: orig_cwe.map(str::to_owned),
                    expected_collision_prob_after_pivot: assessment.collision_prob,
                    reason: PivotRejectionReason::NoDistinctChainChokePoint,
                    explanation: "chain contained no independent unpatched companion finding distinct from known prior art".into(),
                });
                continue;
            }

            // Locate the strongest distinct remediation choke point from live ChokePointMinCutAnalyzer.
            let distinct_choke =
                select_distinct_choke_point(cut_plan, chain, candidate, &known_prior_ids);
            let has_distinct_choke_point = distinct_choke.is_some();

            let (choke_node_id, choke_key, choke_drop_pct) = match distinct_choke {
                Some(cp) => (
                    Some(cp.node_id.clone()),
                    Some(cp.canonical_key.clone()),
                    sanitize_nonneg_f64(cp.counterfactual_risk_drop_pct, 0.0).clamp(0.0, 100.0),
                ),
                None => (None, None, 0.0),
            };

            let target_anchor = choke_key
                .clone()
                .or_else(|| independent_companions.first().cloned())
                .unwrap_or_else(|| chain.chain_id.clone());

            let target_endpoint = format!(
                "/chain/{}/{}",
                sanitize_path_segment(&chain.score.rule_name),
                sanitize_path_segment(&target_anchor)
            );
            let target_component = format!("chain:{}", chain.score.rule_name);

            let mut chain_tokens = vec![
                "compound_chain".to_owned(),
                chain.score.rule_name.clone(),
                target_anchor.clone(),
            ];
            for cap in &chain.capability_path {
                chain_tokens.push(cap.to_ascii_lowercase());
            }

            let target_cwe = infer_chain_target_cwe(&chain.score.rule_name);
            let virtual_cand = CollisionCandidate {
                candidate_id: format!("{}:chain:{}", candidate.candidate_id, chain.chain_id),
                program_id: candidate.program_id.clone(),
                target_url: target_endpoint.clone(),
                component: target_component.clone(),
                cwe_id: target_cwe.clone(),
                cve_id: None,
                rule_id: chain.score.rule_name.clone(),
                title: title.clone(),
                severity: severity_from_label(&chain.score.combined_severity),
                root_cause_tokens: chain_tokens,
                latent_vec_64: None,
                graph_node_id: choke_node_id.clone(),
            };

            let pivot_assessment = self.assess_collision(&virtual_cand);
            let pivot_token_set = build_candidate_root_cause_tokens(&virtual_cand);
            let verdict = gate.evaluate_pivot(&NoveltyEvaluationInput {
                original_assessment: assessment,
                original_component: &candidate.component,
                original_cwe: orig_cwe,
                original_tokens: orig_tokens,
                pivot_assessment: &pivot_assessment,
                pivot_component: &target_component,
                pivot_cwe: target_cwe.as_deref(),
                pivot_tokens: &pivot_token_set,
                has_distinct_chain: true,
                has_distinct_choke_point,
            });

            let bayesian_any = sanitize_unit_f64(bayesian.any_sink_compromise_prob, 0.0);
            let cvss_norm = sanitize_nonneg_f64(f64::from(chain.score.combined_cvss), 0.0)
                .clamp(0.0, 10.0)
                / 10.0;
            let drop_norm = (choke_drop_pct / 100.0).clamp(0.0, 1.0);
            let signal_strength =
                (0.40 * cvss_norm + 0.35 * bayesian_any + 0.25 * drop_norm).clamp(0.0, 1.0);

            let evidence = ChainCompositionEvidence {
                chain_id: chain.chain_id.clone(),
                rule_name: chain.score.rule_name.clone(),
                member_finding_ids: chain.member_finding_ids.clone(),
                independent_companion_ids: independent_companions,
                capability_path: chain.capability_path.clone(),
                combined_cvss: chain.score.combined_cvss,
                combined_severity: chain.score.combined_severity.clone(),
                bayesian_sink_risk: sanitize_nonneg_f64(bayesian.aggregate_sink_risk, 0.0),
                bayesian_any_sink_compromise_prob: bayesian_any,
                distinct_choke_point_node_id: choke_node_id,
                distinct_choke_point_key: choke_key.clone(),
                choke_point_risk_drop_pct: choke_drop_pct,
                min_cut_risk_eliminated_pct: sanitize_nonneg_f64(cut_plan.risk_eliminated_pct, 0.0)
                    .clamp(0.0, 100.0),
            };

            let rationale = format!(
                "Composes signal with independent unpatched chain member `{}` into `{}` (CVSS {:.1}, Bayesian P(any_sink)={:.2}, choke-point risk drop={:.1}%). {}",
                choke_key.as_deref().unwrap_or("companion"),
                chain.score.rule_name,
                chain.score.combined_cvss,
                bayesian_any,
                choke_drop_pct,
                chain.remediation_summary
            );

            record_pivot_verdict(
                PivotVerdictContext {
                    source: PivotSource::ChainGraphComposition,
                    title,
                    target_component,
                    target_cwe,
                    pivot_token_set,
                    pivot_assessment,
                    recommended_probe: infer_chain_probe_action(&chain.score.rule_name),
                    analytical_rationale: rationale,
                    signal_strength,
                    chain_evidence: Some(evidence),
                    original_collision_prob: assessment.collision_prob,
                },
                verdict,
                accepted,
                rejected,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_custom_hypotheses(
        &self,
        assessment: &CollisionAssessment,
        candidate: &CollisionCandidate,
        orig_cwe: Option<&str>,
        orig_tokens: &BTreeSet<String>,
        hypotheses: &[ProposedPivotHypothesis],
        gate: &MetamorphNoveltyGate,
        accepted: &mut BTreeMap<String, NonCollidingPivot>,
        rejected: &mut Vec<RejectedPivot>,
    ) {
        for hyp in hypotheses {
            let target_cwe = hyp.target_cwe.as_deref().and_then(normalize_cwe_id);
            let target_component = if hyp.component.trim().is_empty() {
                candidate.component.clone()
            } else {
                hyp.component.clone()
            };

            let virtual_cand = CollisionCandidate {
                candidate_id: format!("{}:custom:{}", candidate.candidate_id, hyp.hypothesis_id),
                program_id: candidate.program_id.clone(),
                target_url: hyp.target_endpoint.clone(),
                component: target_component.clone(),
                cwe_id: target_cwe.clone(),
                cve_id: None,
                rule_id: String::new(),
                title: hyp.title.clone(),
                severity: candidate.severity,
                root_cause_tokens: hyp.root_cause_tokens.clone(),
                latent_vec_64: hyp.latent_vec_64.clone(),
                graph_node_id: None,
            };

            let pivot_assessment = self.assess_collision(&virtual_cand);
            let pivot_token_set = build_candidate_root_cause_tokens(&virtual_cand);
            let verdict = gate.evaluate_pivot(&NoveltyEvaluationInput {
                original_assessment: assessment,
                original_component: &candidate.component,
                original_cwe: orig_cwe,
                original_tokens: orig_tokens,
                pivot_assessment: &pivot_assessment,
                pivot_component: &target_component,
                pivot_cwe: target_cwe.as_deref(),
                pivot_tokens: &pivot_token_set,
                has_distinct_chain: false,
                has_distinct_choke_point: false,
            });

            record_pivot_verdict(
                PivotVerdictContext {
                    source: PivotSource::MetamorphNoveltyGate,
                    title: hyp.title.clone(),
                    target_component,
                    target_cwe,
                    pivot_token_set,
                    pivot_assessment,
                    recommended_probe: hyp.recommended_probe,
                    analytical_rationale: hyp.rationale.clone(),
                    signal_strength: 0.65,
                    chain_evidence: None,
                    original_collision_prob: assessment.collision_prob,
                },
                verdict,
                accepted,
                rejected,
            );
        }
    }

    fn idf_weighted_jaccard(&self, a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let n_docs = (self.records.len() as f64) + 1.0;
        let mut inter_weight = 0.0_f64;
        let mut union_weight = 0.0_f64;

        for tok in a.union(b) {
            let df = self.token_doc_freq.get(tok).copied().unwrap_or(0) as f64;
            let idf = (n_docs / (df + 1.0)).ln() + 1.0;
            let w = if idf.is_finite() && idf > 0.0 {
                idf
            } else {
                1.0
            };
            union_weight += w;
            if a.contains(tok) && b.contains(tok) {
                inter_weight += w;
            }
        }

        if union_weight <= 1e-12 || !inter_weight.is_finite() || !union_weight.is_finite() {
            0.0
        } else {
            (inter_weight / union_weight).clamp(0.0, 1.0)
        }
    }

    fn aggregate_collision_prob(&self, scored: &[(CollisionMatch, BTreeSet<String>)]) -> f64 {
        let Some((top, _)) = scored.first() else {
            return 0.0;
        };
        let top_s = sanitize_unit_f64(top.similarity_score, 0.0);
        if top_s <= 0.0 {
            return 0.0;
        }
        let mut survival = (1.0 - top_s).clamp(0.0, 1.0);
        for (m, _) in scored.iter().skip(1) {
            let s = sanitize_unit_f64(m.similarity_score, 0.0);
            if s < self.config.secondary_corroboration_floor {
                break;
            }
            let lift = (s * self.config.secondary_corroboration_weight).clamp(0.0, 0.50);
            survival *= (1.0 - lift).clamp(0.0, 1.0);
        }
        (1.0 - survival).clamp(0.0, 1.0)
    }

    fn classify_verdict(&self, collision_prob: f64) -> CollisionVerdict {
        if collision_prob >= self.config.high_collision_threshold {
            CollisionVerdict::HighCollisionDuplicate
        } else if collision_prob >= self.config.partial_overlap_threshold {
            CollisionVerdict::PartialOverlap
        } else {
            CollisionVerdict::Clear
        }
    }
}

struct PivotVerdictContext {
    source: PivotSource,
    title: String,
    target_component: String,
    target_cwe: Option<String>,
    pivot_token_set: BTreeSet<String>,
    pivot_assessment: CollisionAssessment,
    recommended_probe: ProbeAction,
    analytical_rationale: String,
    signal_strength: f64,
    chain_evidence: Option<ChainCompositionEvidence>,
    original_collision_prob: f64,
}

fn record_pivot_verdict(
    ctx: PivotVerdictContext,
    verdict: NoveltyGateVerdict,
    accepted: &mut BTreeMap<String, NonCollidingPivot>,
    rejected: &mut Vec<RejectedPivot>,
) {
    let post_prob = sanitize_unit_f64(ctx.pivot_assessment.collision_prob, 1.0);
    match verdict {
        NoveltyGateVerdict::AcceptedNovel {
            collision_prob_reduction,
            novelty_score,
            ..
        } => {
            // Double-check strict reduction invariant defensively.
            if post_prob.total_cmp(&ctx.original_collision_prob) != std::cmp::Ordering::Less {
                rejected.push(RejectedPivot {
                    source: ctx.source,
                    title: ctx.title,
                    target_endpoint_template: ctx.pivot_assessment.normalized_endpoint_template,
                    target_cwe: ctx.target_cwe,
                    expected_collision_prob_after_pivot: post_prob,
                    reason: PivotRejectionReason::InsufficientCollisionReduction,
                    explanation: "expected post-pivot collision probability did not strictly decrease".into(),
                });
                return;
            }

            let priority_score = (0.45 * novelty_score
                + 0.30 * collision_prob_reduction.clamp(0.0, 1.0)
                + 0.25 * sanitize_unit_f64(ctx.signal_strength, 0.5))
            .clamp(0.0, 1.0);

            let id_material = format!(
                "lodestone.pivot/v1|{}|{}|{}",
                ctx.source.as_str(),
                ctx.pivot_assessment.root_cause_fingerprint,
                ctx.pivot_assessment.normalized_endpoint_template
            );
            let pivot_id = format!("piv_{}", &blake3_hex(id_material.as_bytes())[..24]);

            let pivot = NonCollidingPivot {
                pivot_id,
                source: ctx.source,
                title: ctx.title,
                target_component: ctx.target_component,
                target_endpoint_template: ctx.pivot_assessment.normalized_endpoint_template,
                target_cwe: ctx.target_cwe,
                root_cause_tokens: ctx.pivot_token_set.into_iter().collect(),
                root_cause_fingerprint: ctx.pivot_assessment.root_cause_fingerprint.clone(),
                expected_collision_prob_after_pivot: post_prob,
                collision_prob_reduction,
                novelty_score,
                priority_score,
                recommended_probe: ctx.recommended_probe,
                analytical_rationale: ctx.analytical_rationale,
                chain_evidence: ctx.chain_evidence,
                requires_gatekeeper_approval: true,
                requires_oracle_verification: true,
                auto_submit_prohibited: PIVOT_AUTO_SUBMIT_PROHIBITED,
            };

            let fp = pivot.root_cause_fingerprint.clone();
            match accepted.get(&fp) {
                Some(existing)
                    if existing.priority_score.total_cmp(&pivot.priority_score)
                        != std::cmp::Ordering::Less => {}
                _ => {
                    accepted.insert(fp, pivot);
                }
            }
        }
        NoveltyGateVerdict::RejectedCosmeticDuplicate { explanation, .. } => {
            rejected.push(RejectedPivot {
                source: ctx.source,
                title: ctx.title,
                target_endpoint_template: ctx.pivot_assessment.normalized_endpoint_template,
                target_cwe: ctx.target_cwe,
                expected_collision_prob_after_pivot: post_prob,
                reason: PivotRejectionReason::RejectedCosmeticDuplicate,
                explanation,
            });
        }
        NoveltyGateVerdict::RejectedInsufficientNovelty {
            reason,
            explanation,
        } => {
            rejected.push(RejectedPivot {
                source: ctx.source,
                title: ctx.title,
                target_endpoint_template: ctx.pivot_assessment.normalized_endpoint_template,
                target_cwe: ctx.target_cwe,
                expected_collision_prob_after_pivot: post_prob,
                reason,
                explanation,
            });
        }
    }
}

fn select_distinct_choke_point<'a>(
    cut_plan: &'a RemediationCutPlan,
    chain: &ChainFinding,
    candidate: &CollisionCandidate,
    known_prior_ids: &BTreeSet<String>,
) -> Option<&'a ChokePointRanking> {
    let member_set: BTreeSet<&str> = chain
        .member_finding_ids
        .iter()
        .map(String::as_str)
        .collect();

    let mut best: Option<&ChokePointRanking> = None;
    for ranking in &cut_plan.choke_point_rankings {
        if !member_set.contains(ranking.canonical_key.as_str()) {
            continue;
        }
        if ranking.canonical_key == candidate.candidate_id {
            continue;
        }
        if candidate
            .graph_node_id
            .as_deref()
            .is_some_and(|gid| gid == ranking.node_id)
        {
            continue;
        }
        if known_prior_ids.contains(&ranking.canonical_key) {
            continue;
        }
        if !ranking.counterfactual_risk_drop.is_finite() || ranking.counterfactual_risk_drop <= 0.0
        {
            continue;
        }

        let replace = match best {
            None => true,
            Some(cur) => ranking
                .in_min_cut
                .cmp(&cur.in_min_cut)
                .then_with(|| {
                    ranking
                        .counterfactual_risk_drop
                        .total_cmp(&cur.counterfactual_risk_drop)
                })
                .then_with(|| cur.node_id.cmp(&ranking.node_id))
                .is_gt(),
        };
        if replace {
            best = Some(ranking);
        }
    }
    best
}

// ============================================================================
// Pure Normalization, Similarity & Fingerprinting Primitives
// ============================================================================

/// Normalizes an HTTP URL or route path into a canonical parameterized endpoint template.
///
/// Strips scheme, host, query strings, fragments, and trailing slashes, lowercases static
/// segments, and replaces numeric IDs, UUIDs, long hex digests, prefixed resource IDs
/// (e.g. `usr_982134`), and route parameter placeholders (`{id}`, `:id`, `<id>`) with `{param}`.
///
/// Consequently `/users/123/orders`, `/users/999/orders`, and
/// `https://api.acme.test/users/550e8400-e29b-41d4-a716-446655440000/orders?page=2` all normalize
/// identically to `"/users/{param}/orders"`.
#[must_use]
pub fn normalize_endpoint_template(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "/".to_owned();
    }

    let raw_path = if let Ok(parsed) = Url::parse(trimmed) {
        if matches!(parsed.scheme(), "http" | "https" | "ws" | "wss") {
            parsed.path().to_owned()
        } else {
            strip_query_and_fragment(trimmed).to_owned()
        }
    } else {
        let stripped = strip_query_and_fragment(trimmed);
        if let Some(after_scheme) = stripped
            .strip_prefix("https://")
            .or_else(|| stripped.strip_prefix("http://"))
        {
            match after_scheme.find('/') {
                Some(idx) => after_scheme[idx..].to_owned(),
                None => "/".to_owned(),
            }
        } else {
            stripped.to_owned()
        }
    };

    let mut segments = Vec::new();
    for seg in raw_path.split('/') {
        let clean = seg.trim();
        if clean.is_empty() {
            continue;
        }
        let lower = clean.to_ascii_lowercase();
        if is_dynamic_path_segment(&lower) {
            segments.push("{param}".to_owned());
        } else {
            segments.push(lower);
        }
    }

    if segments.is_empty() {
        "/".to_owned()
    } else {
        format!("/{}", segments.join("/"))
    }
}

fn strip_query_and_fragment(s: &str) -> &str {
    let no_frag = s.split('#').next().unwrap_or(s);
    no_frag.split('?').next().unwrap_or(no_frag)
}

fn is_dynamic_path_segment(seg: &str) -> bool {
    if seg.is_empty() {
        return false;
    }
    // Existing route template markers: `{id}`, `:id`, `<id>`, `[id]`, `*`.
    if seg == "*"
        || seg.starts_with(':')
        || (seg.starts_with('{') && seg.ends_with('}'))
        || (seg.starts_with('<') && seg.ends_with('>'))
        || (seg.starts_with('[') && seg.ends_with(']'))
    {
        return true;
    }
    // Pure numeric ID (`123`, `999`, `0`).
    if seg.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    // Standard 36-char hyphenated UUID (`8-4-4-4-12` hex).
    if is_uuid_hyphenated(seg) {
        return true;
    }
    // Pure hexadecimal token of length >= 16 (32-char UUID without hyphens, ObjectId, SHA/BLAKE).
    if seg.len() >= 16 && seg.bytes().all(|b| b.is_ascii_hexdigit()) {
        return true;
    }
    // Prefixed entity identifier (`usr_12345`, `ord-998877`, `cus_9f8a7b6c5d`).
    if let Some((prefix, suffix)) = seg.split_once('_').or_else(|| seg.split_once('-')) {
        let valid_prefix =
            (2..=6).contains(&prefix.len()) && prefix.bytes().all(|b| b.is_ascii_alphabetic());
        if valid_prefix {
            let numeric_suffix = suffix.len() >= 3 && suffix.bytes().all(|b| b.is_ascii_digit());
            let hex_suffix = suffix.len() >= 8
                && suffix.bytes().all(|b| b.is_ascii_hexdigit())
                && suffix.bytes().filter(|b| b.is_ascii_digit()).count() >= 2;
            if numeric_suffix || hex_suffix {
                return true;
            }
        }
    }
    false
}

fn is_uuid_hyphenated(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (idx, &ch) in b.iter().enumerate() {
        let is_dash = matches!(idx, 8 | 13 | 18 | 23);
        if is_dash {
            if ch != b'-' {
                return false;
            }
        } else if !ch.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Computes Jaccard similarity in `[0.0, 1.0]` over two endpoint URLs or route templates after
/// parameter normalization.
#[must_use]
pub fn endpoint_template_similarity(a: &str, b: &str) -> f64 {
    let norm_a = normalize_endpoint_template(a);
    let norm_b = normalize_endpoint_template(b);
    let toks_a = extract_endpoint_feature_tokens(&norm_a);
    let toks_b = extract_endpoint_feature_tokens(&norm_b);
    endpoint_token_jaccard(
        &norm_a,
        &toks_a,
        &norm_b,
        &toks_b,
        !a.trim().is_empty(),
        !b.trim().is_empty(),
    )
}

fn extract_endpoint_feature_tokens(norm_endpoint: &str) -> BTreeSet<String> {
    let segs: Vec<&str> = norm_endpoint.split('/').filter(|s| !s.is_empty()).collect();
    let mut out = BTreeSet::new();
    for &seg in &segs {
        if seg != "{param}" {
            out.insert(format!("seg:{seg}"));
        }
    }
    for pair in segs.windows(2) {
        if let (Some(&s0), Some(&s1)) = (pair.first(), pair.get(1)) {
            out.insert(format!("bi:{s0}/{s1}"));
        }
    }
    out
}

fn extract_static_path_segments(norm_endpoint: &str) -> Vec<String> {
    norm_endpoint
        .split('/')
        .filter(|s| !s.is_empty() && *s != "{param}")
        .map(str::to_owned)
        .collect()
}

fn endpoint_token_jaccard(
    norm_a: &str,
    toks_a: &BTreeSet<String>,
    norm_b: &str,
    toks_b: &BTreeSet<String>,
    has_a: bool,
    has_b: bool,
) -> f64 {
    if !has_a || !has_b {
        return 0.0;
    }
    if norm_a == norm_b {
        return 1.0;
    }
    plain_token_jaccard(toks_a, toks_b)
}

/// Normalizes a CWE string (e.g. `"cwe-639"`, `"639"`, `"CWE-639: IDOR"`) into canonical
/// `"CWE-<num>"` format, returning `None` if no positive CWE number is present.
#[must_use]
pub fn normalize_cwe_id(raw: &str) -> Option<String> {
    let upper = raw.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return None;
    }
    let after_prefix = if let Some(idx) = upper.find("CWE-") {
        &upper[idx + 4..]
    } else if upper.bytes().all(|b| b.is_ascii_digit()) {
        upper.as_str()
    } else {
        return None;
    };
    let digits: String = after_prefix
        .bytes()
        .take_while(|b| b.is_ascii_digit())
        .map(char::from)
        .collect();
    let num: u32 = digits.parse().ok()?;
    if num == 0 {
        return None;
    }
    Some(format!("CWE-{num}"))
}

/// Maps a normalized or raw CWE identifier into its coarse defensive weakness family label.
#[must_use]
pub fn cwe_family(cwe: &str) -> Option<&'static str> {
    let norm = normalize_cwe_id(cwe)?;
    let num: u32 = norm.strip_prefix("CWE-")?.parse().ok()?;
    let family = match num {
        269 | 284 | 285 | 639 | 732 | 862 | 863 => "access_control",
        287 | 288 | 290 | 294 | 306 | 307 | 345 | 347 | 384 | 522 | 613 | 640 | 798 => {
            "authentication_session"
        }
        74 | 77 | 78 | 89 | 90 | 94 | 95 | 96 | 917 | 1336 => "injection",
        79 | 80 | 83 | 87 | 116 => "xss_client_injection",
        441 | 918 => "ssrf",
        346 | 352 | 601 | 942 => "redirect_csrf_cors",
        22 | 23 | 36 | 73 | 98 | 434 => "path_file_handling",
        502 | 611 | 776 | 915 | 1321 => "parser_deserialization",
        200 | 209 | 215 | 312 | 319 | 497 | 532 | 538 | 540 | 548 => "info_disclosure",
        362 | 367 | 472 | 840 | 841 => "business_logic_race",
        295 | 326 | 327 | 328 | 330 | 331 | 338 => "cryptography",
        16 | 276 | 350 | 668 | 923 => "dns_cloud_misconfig",
        93 | 113 | 444 | 524 | 525 => "http_smuggling_cache",
        _ => return None,
    };
    Some(family)
}

/// Computes CWE similarity in `[0.0, 1.0]`: `1.0` for exact CWE match, `0.60` for distinct CWEs
/// within the same defensive weakness family, and `0.0` otherwise.
#[must_use]
pub fn cwe_similarity(a: Option<&str>, b: Option<&str>) -> f64 {
    let (Some(na), Some(nb)) = (a.and_then(normalize_cwe_id), b.and_then(normalize_cwe_id)) else {
        return 0.0;
    };
    if na == nb {
        return 1.0;
    }
    match (cwe_family(&na), cwe_family(&nb)) {
        (Some(fa), Some(fb)) if fa == fb => 0.60,
        _ => 0.0,
    }
}

/// Computes bounded finite cosine similarity in `[-1.0, 1.0]` over two `R^64` LeJEPA vectors.
///
/// Returns `None` if either slice does not have length [`LEJEPA_LATENT_DIM`], contains any
/// non-finite (`NaN`/`±Inf`) coordinate, or has near-zero L2 norm (`< 1e-12`).
#[must_use]
pub fn bounded_cosine_similarity_64(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != LEJEPA_LATENT_DIM || b.len() != LEJEPA_LATENT_DIM {
        return None;
    }
    let mut dot = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a_sq += xf * xf;
        norm_b_sq += yf * yf;
    }
    if !dot.is_finite() || !norm_a_sq.is_finite() || !norm_b_sq.is_finite() {
        return None;
    }
    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if !denom.is_finite() || denom < 1e-12 {
        return None;
    }
    let cos = dot / denom;
    if !cos.is_finite() {
        return None;
    }
    Some(cos.clamp(-1.0, 1.0))
}

/// Computes a deterministic 64-hex BLAKE3 root-cause fingerprint over normalized component, CWE,
/// endpoint template, and sorted root-cause tokens.
#[must_use]
pub fn compute_root_cause_fingerprint(
    component: &str,
    cwe_id: Option<&str>,
    normalized_endpoint: &str,
    tokens: &BTreeSet<String>,
) -> String {
    let comp_tokens: Vec<String> = tokenize_component(component).into_iter().collect();
    let norm_cwe = cwe_id.and_then(normalize_cwe_id).unwrap_or_default();
    let mut material = String::from("lodestone.root_cause_fp/v1\0");
    material.push_str(&comp_tokens.join("-"));
    material.push('\0');
    material.push_str(&norm_cwe);
    material.push('\0');
    material.push_str(normalized_endpoint);
    material.push('\0');
    for (idx, tok) in tokens.iter().enumerate() {
        if idx > 0 {
            material.push(',');
        }
        material.push_str(tok);
    }
    blake3_hex(material.as_bytes())
}

// ============================================================================
// Internal Helper Routines
// ============================================================================

fn parse_finite_latent_64(slice: &[f32]) -> Option<[f32; LEJEPA_LATENT_DIM]> {
    if slice.len() != LEJEPA_LATENT_DIM {
        return None;
    }
    let mut out = [0.0_f32; LEJEPA_LATENT_DIM];
    for (dst, &src) in out.iter_mut().zip(slice.iter()) {
        if !src.is_finite() {
            return None;
        }
        *dst = src;
    }
    Some(out)
}

fn normalize_program_slug(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    trimmed
        .rsplit_once(':')
        .map_or(trimmed.as_str(), |(_, rhs)| rhs)
        .trim()
        .to_owned()
}

fn infer_component_from_url(url: &str) -> String {
    let host = canonical_host_key(url);
    if !host.is_empty() && host != "/" {
        return host;
    }
    let norm = normalize_endpoint_template(url);
    extract_static_path_segments(&norm)
        .into_iter()
        .next()
        .unwrap_or_else(|| "root".to_owned())
}

fn tokenize_component(raw: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for piece in raw.split(|c: char| !c.is_ascii_alphanumeric()) {
        let lower = piece.to_ascii_lowercase();
        if lower.len() >= 2 {
            out.insert(lower);
        }
    }
    out
}

fn component_similarity(a: &str, b: &str) -> f64 {
    let exact = !a.trim().is_empty() && a.trim().eq_ignore_ascii_case(b.trim());
    let ta = tokenize_component(a);
    let tb = tokenize_component(b);
    token_set_jaccard(&ta, &tb, exact)
}

fn token_set_jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>, exact_override: bool) -> f64 {
    if exact_override {
        return 1.0;
    }
    plain_token_jaccard(a, b)
}

fn plain_token_jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = a.union(b).count() as f64;
    if union <= 0.0 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

fn tokenize_text_into(text: &str, out: &mut BTreeSet<String>) {
    for raw_word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let lower = raw_word.trim_matches('_').to_ascii_lowercase();
        if lower.len() < 2 {
            continue;
        }
        if lower.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if STOP_WORDS.contains(&lower.as_str()) {
            continue;
        }
        out.insert(lower.clone());
        // Also split snake_case compound tokens into informative sub-tokens for cross-corpus recall.
        if lower.contains('_') {
            for sub in lower.split('_') {
                if sub.len() >= 2
                    && !sub.bytes().all(|b| b.is_ascii_digit())
                    && !STOP_WORDS.contains(&sub)
                {
                    out.insert(sub.to_owned());
                }
            }
        }
    }
}

fn build_root_cause_token_set(explicit_tokens: &[String], title: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for tok in explicit_tokens {
        tokenize_text_into(tok, &mut out);
    }
    tokenize_text_into(title, &mut out);
    out
}

fn build_candidate_root_cause_tokens(candidate: &CollisionCandidate) -> BTreeSet<String> {
    let mut out = build_root_cause_token_set(&candidate.root_cause_tokens, &candidate.title);
    if !candidate.rule_id.trim().is_empty() {
        tokenize_text_into(&candidate.rule_id, &mut out);
    }
    out
}

fn build_novelty_gap_summary(
    verdict: CollisionVerdict,
    collision_prob: f64,
    top_matches: &[CollisionMatch],
    overlapping_root_causes: &[String],
) -> String {
    let Some(best) = top_matches.first() else {
        return "no overlapping prior art detected across endpoint, CWE, component, or root-cause axes"
            .into();
    };
    match verdict {
        CollisionVerdict::HighCollisionDuplicate => format!(
            "high collision ({:.0}%) with {} ({}) — endpoint_overlap={:.2}, cwe_match={:.2}, root_cause_overlap={:.2}; shared root causes: [{}]; pivot to a distinct CWE, sibling route, or compound chain",
            collision_prob * 100.0,
            best.report_id,
            best.source.as_str(),
            best.endpoint_overlap,
            best.cwe_match,
            best.root_cause_overlap,
            overlapping_root_causes.join(", ")
        ),
        CollisionVerdict::PartialOverlap => format!(
            "partial overlap ({:.0}%) with {} ({}) — verify distinct root cause or leverage lateral/sibling/chain pivots; shared tokens: [{}]",
            collision_prob * 100.0,
            best.report_id,
            best.source.as_str(),
            overlapping_root_causes.join(", ")
        ),
        CollisionVerdict::Clear => format!(
            "low collision risk ({:.0}%, strongest reference {} at {:.2}); candidate demonstrates clear novelty gap",
            collision_prob * 100.0,
            best.report_id,
            best.similarity_score
        ),
    }
}

fn sanitize_unit_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

fn sanitize_nonneg_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback.max(0.0)
    }
}

fn sanitize_path_segment(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "node".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn severity_from_label(label: &str) -> FindingSeverity {
    match label.trim().to_ascii_lowercase().as_str() {
        "critical" => FindingSeverity::Critical,
        "high" => FindingSeverity::High,
        "medium" => FindingSeverity::Medium,
        "low" => FindingSeverity::Low,
        _ => FindingSeverity::Info,
    }
}

fn infer_chain_target_cwe(rule_name: &str) -> Option<String> {
    let lower = rule_name.to_ascii_lowercase();
    if lower.contains("oauth") || lower.contains("jwt") || lower.contains("session") {
        Some("CWE-287".into())
    } else if lower.contains("authz") || lower.contains("bola") || lower.contains("privilege") {
        Some("CWE-863".into())
    } else if lower.contains("exec") {
        Some("CWE-94".into())
    } else if lower.contains("cors") {
        Some("CWE-942".into())
    } else {
        Some("CWE-284".into())
    }
}

fn infer_chain_probe_action(rule_name: &str) -> ProbeAction {
    let lower = rule_name.to_ascii_lowercase();
    if lower.contains("oauth") || lower.contains("jwt") {
        ProbeAction::JwtOauthCheck
    } else if lower.contains("authz") || lower.contains("bola") {
        ProbeAction::AuthzDiffCheck
    } else if lower.contains("cors") {
        ProbeAction::CorsOriginCheck
    } else if lower.contains("takeover") || lower.contains("cname") {
        ProbeAction::TakeoverAudit
    } else if lower.contains("ironforge") || lower.contains("shearwall") {
        ProbeAction::WhiteboxStaticBridge
    } else {
        ProbeAction::HttpFingerprint
    }
}

// ============================================================================
// Comprehensive Unit & Property Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use lodestone_core::{FindingStatus, GraphEdge, GraphNode, Platform};
    use proptest::prelude::*;

    use super::*;
    use crate::chains::IronforgeSinkSignal;

    fn make_prior_h1(
        report_id: &str,
        program: &str,
        cwe: Option<&str>,
        component: &str,
        endpoint: &str,
        title: &str,
        tokens: &[&str],
    ) -> PriorArtRecord {
        PriorArtRecord {
            report_id: report_id.into(),
            source: PriorArtSource::BoresightH1,
            program_slug: program.into(),
            cwe_id: cwe.map(str::to_owned),
            component: component.into(),
            endpoint_template: endpoint.into(),
            title: title.into(),
            root_cause_tokens: tokens.iter().map(|s| (*s).to_owned()).collect(),
            latent_vec_64: None,
            disclosed_at_unix: 1_700_000_000,
        }
    }

    fn make_finding(
        key: &str,
        program: &str,
        url: &str,
        rule_id: &str,
        title: &str,
        cwe: Option<&str>,
        severity: FindingSeverity,
    ) -> Finding {
        Finding {
            finding_key: key.into(),
            program_id: program.into(),
            platform: Platform::HackerOne,
            target_url: url.into(),
            rule_id: rule_id.into(),
            matcher_name: "matcher_primary".into(),
            title: title.into(),
            severity,
            status: FindingStatus::Corroborated,
            cwe_id: cwe.map(str::to_owned),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "redacted".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_001_000,
            last_seen_unix: 1_700_001_000,
        }
    }

    fn unit_vec64(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0_f32; LEJEPA_LATENT_DIM];
        v[axis % LEJEPA_LATENT_DIM] = 1.0;
        v
    }

    #[test]
    fn endpoint_normalization_strips_numeric_uuid_hex_and_placeholder_params() {
        let expected = "/api/v1/users/{param}/orders";
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/123/orders"),
            expected
        );
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/999/orders/"),
            expected
        );
        assert_eq!(
            normalize_endpoint_template(
                "https://api.acme.test/api/v1/users/550e8400-e29b-41d4-a716-446655440000/orders?limit=50#top"
            ),
            expected
        );
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/{user_id}/orders"),
            expected
        );
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/:id/orders"),
            expected
        );
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/usr_982341/orders"),
            expected
        );
        assert_eq!(
            normalize_endpoint_template("/api/v1/users/deadbeefcafe0123456789abcdef0123/orders"),
            expected
        );
        // Version segments like v1/v2/oauth2 must NOT be stripped.
        assert_eq!(
            normalize_endpoint_template("/api/v2/oauth2/token"),
            "/api/v2/oauth2/token"
        );
    }

    #[test]
    fn endpoint_similarity_distinguishes_unrelated_parameterized_paths() {
        assert_eq!(
            endpoint_template_similarity("/users/123/orders", "/users/999/orders"),
            1.0
        );
        // Unrelated parameterized endpoints must NOT spuriously collide on bare `{param}`.
        assert_eq!(endpoint_template_similarity("/foo/123", "/bar/456"), 0.0);
        // Sibling path shares prefix (`api`, `v1`, `users`, `users/{param}`) -> moderate partial overlap.
        let sibling_sim = endpoint_template_similarity(
            "/api/v1/users/123/orders",
            "/api/v1/users/999/export-csv",
        );
        assert!(
            sibling_sim > 0.30 && sibling_sim < 0.85,
            "got {sibling_sim}"
        );
    }

    #[test]
    fn cwe_normalization_and_family_matching() {
        assert_eq!(normalize_cwe_id("cwe-639").as_deref(), Some("CWE-639"));
        assert_eq!(normalize_cwe_id("639").as_deref(), Some("CWE-639"));
        assert_eq!(
            normalize_cwe_id("CWE-639: Authorization Bypass").as_deref(),
            Some("CWE-639")
        );
        assert_eq!(normalize_cwe_id("CWE-0"), None);
        assert_eq!(normalize_cwe_id("not-a-cwe"), None);

        assert_eq!(cwe_similarity(Some("CWE-639"), Some("cwe-639")), 1.0);
        assert_eq!(cwe_similarity(Some("CWE-639"), Some("CWE-862")), 0.60);
        assert_eq!(cwe_similarity(Some("CWE-89"), Some("CWE-78")), 0.60);
        assert_eq!(cwe_similarity(Some("CWE-639"), Some("CWE-918")), 0.0);
        assert_eq!(cwe_similarity(Some("CWE-639"), None), 0.0);
    }

    #[test]
    fn bounded_cosine_similarity_64_handles_valid_orthogonal_opposite_and_malformed_vectors() {
        let a = unit_vec64(0);
        let b = unit_vec64(1);
        let neg_a: Vec<f32> = a.iter().map(|x| -x).collect();

        assert!((bounded_cosine_similarity_64(&a, &a).expect("same") - 1.0).abs() < 1e-12);
        assert!(bounded_cosine_similarity_64(&a, &b).expect("orth").abs() < 1e-12);
        assert!((bounded_cosine_similarity_64(&a, &neg_a).expect("opp") + 1.0).abs() < 1e-12);

        // Wrong length, zero vector, NaN, Inf all return None cleanly.
        assert_eq!(bounded_cosine_similarity_64(&[1.0; 63], &a), None);
        assert_eq!(bounded_cosine_similarity_64(&[0.0; 64], &a), None);
        let mut nan_v = a.clone();
        nan_v[7] = f32::NAN;
        assert_eq!(bounded_cosine_similarity_64(&nan_v, &a), None);
        let mut inf_v = a.clone();
        inf_v[7] = f32::INFINITY;
        assert_eq!(bounded_cosine_similarity_64(&inf_v, &a), None);
    }

    #[test]
    fn exact_and_parameterized_path_duplicate_detection_against_h1_prior_art() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:1428571",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/123/orders",
            "IDOR allowing unauthorized read of user orders",
            &["idor", "missing_owner_check", "orders"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "cand-orders-idor".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/999/orders?limit=25".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor_orders".into(),
            title: "IDOR reading another user orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };

        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);
        assert!(assessment.collision_prob >= 0.85);
        assert_eq!(
            assessment.normalized_endpoint_template,
            "/api/v1/users/{param}/orders"
        );
        assert_eq!(assessment.top_matches.len(), 1);
        assert_eq!(assessment.top_matches[0].report_id, "h1:1428571");
        assert_eq!(assessment.top_matches[0].endpoint_overlap, 1.0);
        assert_eq!(assessment.top_matches[0].cwe_match, 1.0);
        assert!(assessment
            .overlapping_root_causes
            .contains(&"missing_owner_check".to_owned()));

        let dup_risk = assessment.to_duplicate_risk_score();
        assert!((dup_risk.risk - assessment.collision_prob).abs() < 1e-12);
        assert_eq!(dup_risk.prior_art_matches, 1);
        assert!(dup_risk.banner.contains("h1:1428571"));
    }

    #[test]
    fn local_store_finding_hydration_and_duplicate_detection() {
        let mut engine = CollisionAvoidanceEngine::new();
        let existing = make_finding(
            "fk_existing_billing_idor",
            "hackerone:acme",
            "https://billing.acme.test/v2/accounts/101/invoices",
            "bola_invoice_read",
            "Cross-tenant invoice read via missing account check",
            Some("CWE-639"),
            FindingSeverity::High,
        );
        engine.ingest_local_finding(
            &existing,
            "billing.acme.test",
            vec!["missing_account_check".into(), "cross_tenant".into()],
            None,
        );

        let newly_found = make_finding(
            "fk_new_billing_idor",
            "hackerone:acme",
            "https://billing.acme.test/v2/accounts/555/invoices?format=json",
            "bola_invoice_read",
            "Cross-tenant invoice read via missing account check",
            Some("CWE-639"),
            FindingSeverity::High,
        );
        let assessment = engine.assess_finding_collision(&newly_found);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);
        assert_eq!(assessment.top_matches[0].source, PriorArtSource::LocalStore);
        assert_eq!(
            assessment.top_matches[0].report_id,
            "fk_existing_billing_idor"
        );
    }

    #[test]
    fn clear_partial_and_high_collision_thresholds_separation() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:5001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/12/orders",
            "IDOR missing owner check on orders",
            &["idor", "missing_owner_check", "orders"],
        ));

        // 1. Clear: distinct endpoint, CWE, component, and root cause.
        let clear_cand = CollisionCandidate {
            candidate_id: "c-clear".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://webhooks.acme.test/hooks/dispatch".into(),
            component: "webhook-worker".into(),
            cwe_id: Some("CWE-918".into()),
            cve_id: None,
            rule_id: "ssrf_webhook".into(),
            title: "SSRF via unvalidated webhook callback URL".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["ssrf".into(), "callback_url".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let a_clear = engine.assess_collision(&clear_cand);
        assert_eq!(a_clear.verdict, CollisionVerdict::Clear);
        assert!(a_clear.collision_prob < DEFAULT_PARTIAL_OVERLAP_THRESHOLD);

        // 2. PartialOverlap: same component & CWE family, sibling path, distinct root-cause tokens.
        let partial_cand = CollisionCandidate {
            candidate_id: "c-partial".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/88/invoices".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-862".into()),
            cve_id: None,
            rule_id: "missing_guard_invoices".into(),
            title: "Missing role check on user invoice download".into(),
            severity: FindingSeverity::Medium,
            root_cause_tokens: vec!["invoice_download".into(), "missing_role_guard".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let a_partial = engine.assess_collision(&partial_cand);
        assert_eq!(a_partial.verdict, CollisionVerdict::PartialOverlap);
        assert!(
            a_partial.collision_prob >= DEFAULT_PARTIAL_OVERLAP_THRESHOLD
                && a_partial.collision_prob < DEFAULT_HIGH_COLLISION_THRESHOLD,
            "got {}",
            a_partial.collision_prob
        );

        // 3. HighCollisionDuplicate: same parameterized path, CWE, component, root cause.
        let dup_cand = CollisionCandidate {
            candidate_id: "c-dup".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/777/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR missing owner check on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let a_dup = engine.assess_collision(&dup_cand);
        assert_eq!(a_dup.verdict, CollisionVerdict::HighCollisionDuplicate);
        assert!(a_dup.collision_prob >= DEFAULT_HIGH_COLLISION_THRESHOLD);
    }

    #[test]
    fn cross_program_h1_report_is_discounted_while_shared_cve_applies() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:other-999",
            "othercorp",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/12/orders",
            "IDOR missing owner check on orders",
            &["idor", "missing_owner_check", "orders"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-acme".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/44/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR missing owner check on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };

        let assessment = engine.assess_collision(&cand);
        assert_ne!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);
        assert!(!assessment.top_matches[0].same_program);
        assert!(assessment.collision_prob <= 0.36);

        // Now ingest a shared CVE advisory with empty program_slug affecting the same stack.
        engine.ingest_prior_art(PriorArtRecord {
            report_id: "CVE-2025-42424".into(),
            source: PriorArtSource::CveAdvisory,
            program_slug: String::new(),
            cwe_id: Some("CWE-639".into()),
            component: "orders-api".into(),
            endpoint_template: "/api/v1/users/{id}/orders".into(),
            title: "IDOR missing owner check on orders in orders-api".into(),
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            disclosed_at_unix: 1_700_000_500,
        });
        let with_cve = engine.assess_collision(&cand);
        assert_eq!(with_cve.verdict, CollisionVerdict::HighCollisionDuplicate);
        assert_eq!(with_cve.top_matches[0].report_id, "CVE-2025-42424");
        assert!(with_cve.top_matches[0].same_program);
    }

    #[test]
    fn multi_report_corroboration_lifts_prob_without_weak_noise_inflation() {
        let mut engine_one = CollisionAvoidanceEngine::new();
        engine_one.ingest_prior_art(make_prior_h1(
            "h1:1",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "Order access issue",
            &["orders", "access"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c1".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/9/invoices".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "access".into(),
            title: "Invoice access issue".into(),
            severity: FindingSeverity::Medium,
            root_cause_tokens: vec!["invoices", "access"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            latent_vec_64: None,
            graph_node_id: None,
        };
        let p_one = engine_one.assess_collision(&cand).collision_prob;
        assert!(p_one >= 0.45);

        // Adding 30 unrelated weak records must NOT inflate probability via corroboration.
        let mut engine_noisy = engine_one.clone();
        for i in 0..30 {
            engine_noisy.ingest_prior_art(make_prior_h1(
                &format!("h1:noise-{i}"),
                "acme",
                Some("CWE-79"),
                &format!("blog-widget-{i}"),
                &format!("/public/articles/{i}/comments"),
                "Reflected XSS in comment preview",
                &["xss", "html_escape"],
            ));
        }
        let p_noisy = engine_noisy.assess_collision(&cand).collision_prob;
        assert!((p_noisy - p_one).abs() < 0.08);

        // Adding a second strong matching record MUST strictly lift collision_prob.
        let mut engine_two = engine_one;
        engine_two.ingest_prior_art(make_prior_h1(
            "h1:2",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/2/orders",
            "Order access issue duplicate",
            &["orders", "access"],
        ));
        let p_two = engine_two.assess_collision(&cand).collision_prob;
        assert!(p_two > p_one, "expected {p_two} > {p_one}");
    }

    #[test]
    fn latent_vec_64_refines_collision_and_tolerates_missing_or_nan_embeddings() {
        let mut engine = CollisionAvoidanceEngine::new();
        let mut rec = make_prior_h1(
            "h1:lat-1",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "Order IDOR",
            &["idor", "orders"],
        );
        rec.latent_vec_64 = Some(unit_vec64(3));
        engine.ingest_prior_art(rec);

        let base = CollisionCandidate {
            candidate_id: "c-lat".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/2/invoices".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "Invoice IDOR".into(),
            severity: FindingSeverity::Medium,
            root_cause_tokens: vec!["idor".into(), "invoices".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };

        let same_lat = engine.assess_collision(&base.clone().with_latent_vec_64(unit_vec64(3)));
        let orth_lat = engine.assess_collision(&base.clone().with_latent_vec_64(unit_vec64(9)));
        assert!(same_lat.collision_prob > orth_lat.collision_prob);
        assert_eq!(same_lat.top_matches[0].latent_cosine, Some(1.0));
        assert_eq!(orth_lat.top_matches[0].latent_cosine, Some(0.0));

        // NaN vector must never leak NaN into collision_prob or latent_cosine.
        let mut bad = unit_vec64(3);
        bad[0] = f32::NAN;
        let nan_lat = engine.assess_collision(&base.with_latent_vec_64(bad));
        assert!(nan_lat.collision_prob.is_finite());
        assert_eq!(nan_lat.top_matches[0].latent_cosine, None);
    }

    #[test]
    fn reingesting_same_report_id_updates_corpus_and_idf_cleanly() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:dup-id",
            "acme",
            Some("CWE-79"),
            "frontend",
            "/search",
            "Old XSS title",
            &["xss_old"],
        ));
        engine.ingest_prior_art(make_prior_h1(
            "h1:dup-id",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "Updated IDOR title",
            &["idor_updated"],
        ));
        assert_eq!(engine.corpus_len(), 1);
        assert!(!engine.token_doc_freq.contains_key("xss_old"));
        assert_eq!(engine.token_doc_freq.get("idor_updated"), Some(&1));
    }

    #[test]
    fn deterministic_top_matches_ordering_regardless_of_ingestion_order() {
        let records = vec![
            make_prior_h1(
                "h1:200",
                "acme",
                Some("CWE-639"),
                "orders-api",
                "/api/v1/users/1/orders",
                "IDOR on user orders",
                &["idor", "orders"],
            ),
            make_prior_h1(
                "h1:100",
                "acme",
                Some("CWE-639"),
                "orders-api",
                "/api/v1/users/2/orders",
                "IDOR on user orders",
                &["idor", "orders"],
            ),
            make_prior_h1(
                "h1:300",
                "acme",
                Some("CWE-862"),
                "orders-api",
                "/api/v1/users/3/invoices",
                "Missing auth on invoices",
                &["invoices"],
            ),
        ];

        let mut fwd = CollisionAvoidanceEngine::new();
        fwd.ingest_prior_art_batch(records.clone());
        let mut rev = CollisionAvoidanceEngine::new();
        rev.ingest_prior_art_batch(records.into_iter().rev());

        let cand = CollisionCandidate {
            candidate_id: "c-det".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/9/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR on user orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };

        let a_fwd = fwd.assess_collision(&cand);
        let a_rev = rev.assess_collision(&cand);
        assert_eq!(a_fwd, a_rev);
        // Tie between h1:100 and h1:200 must break deterministically by ascending report_id.
        assert_eq!(a_fwd.top_matches[0].report_id, "h1:100");
        assert_eq!(a_fwd.top_matches[1].report_id, "h1:200");
    }

    #[test]
    fn duplicate_risk_score_conversion_preserves_bounds_and_banner() {
        let mut engine = CollisionAvoidanceEngine::new();
        let cand = CollisionCandidate {
            candidate_id: "empty-corpus".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/health".into(),
            component: "edge".into(),
            cwe_id: None,
            cve_id: None,
            rule_id: "probe".into(),
            title: "Probe".into(),
            severity: FindingSeverity::Info,
            root_cause_tokens: Vec::new(),
            latent_vec_64: None,
            graph_node_id: None,
        };
        let a = engine.assess_collision(&cand);
        let dr = a.to_duplicate_risk_score();
        assert_eq!(dr.risk, 0.0);
        assert_eq!(dr.prior_art_matches, 0);
        assert!(dr.banner.contains("clear"));

        engine.ingest_prior_art(make_prior_h1(
            "h1:99",
            "acme",
            Some("CWE-639"),
            "edge",
            "/health",
            "Probe",
            &["probe"],
        ));
        let a2 = engine.assess_collision(&cand);
        let dr2 = a2.to_duplicate_risk_score();
        assert!(dr2.risk > 0.5);
        assert_eq!(dr2.prior_art_matches, 1);
        assert!(dr2.banner.contains("h1:99"));
    }

    #[test]
    fn boresight_lateral_pivot_selects_non_colliding_cwe_and_skips_already_published_cwe() {
        let mut engine = CollisionAvoidanceEngine::new();
        // Both CWE-639 (IDOR) AND CWE-863 (BFLA) are already disclosed on orders-api!
        engine.ingest_prior_art(make_prior_h1(
            "h1:1001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/10/orders",
            "IDOR reading another user's orders",
            &["idor", "missing_owner_check", "orders"],
        ));
        engine.ingest_prior_art(make_prior_h1(
            "h1:1002",
            "acme",
            Some("CWE-863"),
            "orders-api",
            "/api/v1/users/10/orders",
            "Incorrect role check allowing non-admin order cancellation",
            &["bfla", "role_escalation", "order_cancel"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-idor".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/77/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR reading another user's orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);

        let hints = vec![
            // Already published CWE-863 -> MUST be skipped/rejected!
            BoresightLateralHint {
                source_cwe: "CWE-639".into(),
                target_cwe: "CWE-863".into(),
                tech_stack: "orders-api".into(),
                co_occurrence_prob: 0.72,
                median_bounty_usd: Some(3_000),
                analytical_rationale: "Check role escalation on order cancellation.".into(),
                recommended_probe: ProbeAction::AuthzDiffCheck,
                target_root_cause_tokens: vec![
                    "bfla".into(),
                    "role_escalation".into(),
                    "order_cancel".into(),
                ],
            },
            // Distinct non-colliding CWE-918 (SSRF in webhook callback) -> MUST be accepted!
            BoresightLateralHint {
                source_cwe: "CWE-639".into(),
                target_cwe: "CWE-918".into(),
                tech_stack: "orders-api".into(),
                co_occurrence_prob: 0.58,
                median_bounty_usd: Some(5_000),
                analytical_rationale: "Orders services with weak object checks frequently accept unvalidated webhook fulfillment callback URLs.".into(),
                recommended_probe: ProbeAction::RedirectCanaryCheck,
                target_root_cause_tokens: vec![
                    "ssrf".into(),
                    "fulfillment_webhook".into(),
                    "callback_url_fetch".into(),
                ],
            },
        ];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_lateral_hints(&hints),
        );

        assert_eq!(report.pivots.len(), 1);
        let pivot = &report.pivots[0];
        assert_eq!(pivot.source, PivotSource::BoresightLateral);
        assert_eq!(pivot.target_cwe.as_deref(), Some("CWE-918"));
        assert!(pivot.expected_collision_prob_after_pivot < assessment.collision_prob);
        assert!(pivot.verify_safety_invariants(assessment.collision_prob));

        // CWE-863 must appear in rejected_pivots as PivotedTargetAlsoCollides.
        assert!(report.rejected_pivots.iter().any(|r| {
            r.target_cwe.as_deref() == Some("CWE-863")
                && r.reason == PivotRejectionReason::PivotedTargetAlsoCollides
        }));
    }

    #[test]
    fn ironforge_authz_drift_pivots_to_unguarded_sibling_endpoint() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:2001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/100/orders",
            "IDOR reading orders endpoint",
            &["idor", "orders", "missing_owner_check"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-orders".into(),
            program_id: "hackerone:acme".into(),
            target_url: "https://api.acme.test/api/v1/users/999/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR reading orders endpoint".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into(), "missing_owner_check".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);

        let signals = vec![IronforgeSiblingSignal {
            signal_id: "sbm-drift-42".into(),
            program_id: "hackerone:acme".into(),
            repo_canonical: "repo:github.com/acme/orders-api".into(),
            reference_guarded_route: "/api/v1/users/{id}/orders".into(),
            sibling_unguarded_route: "/api/v2/exports/bulk-ledger-csv".into(),
            component: "orders-export-worker".into(),
            missing_guard: "require_tenant_owner_middleware".into(),
            cwe_id: Some("CWE-862".into()),
            file_path: "src/routes/exports.rs".into(),
            line: 147,
            confidence: 0.94,
        }];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_sibling_signals(&signals),
        );
        assert_eq!(report.pivots.len(), 1);
        let p = &report.pivots[0];
        assert_eq!(p.source, PivotSource::IronforgeAuthzDrift);
        assert_eq!(
            p.target_endpoint_template,
            "/api/v2/exports/bulk-ledger-csv"
        );
        assert_eq!(p.recommended_probe, ProbeAction::AuthzDiffCheck);
        assert!(p.expected_collision_prob_after_pivot < assessment.collision_prob);
        assert!(p.verify_safety_invariants(assessment.collision_prob));
    }

    #[test]
    fn ironforge_authz_drift_rejects_same_endpoint_disclosed_sibling_and_program_mismatch() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:3001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/100/orders",
            "IDOR on orders",
            &["idor", "orders"],
        ));
        engine.ingest_prior_art(make_prior_h1(
            "h1:3002",
            "acme",
            Some("CWE-862"),
            "orders-api",
            "/api/v1/users/100/receipts",
            "Authz drift missing guard_receipt on receipts",
            &[
                "authz_drift",
                "sbm_v1_clone_drift",
                "guard_receipt",
                "receipts",
            ],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-3001".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/222/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);

        let signals = vec![
            // Same endpoint + same CWE -> cosmetic duplicate.
            IronforgeSiblingSignal {
                signal_id: "sig-same".into(),
                program_id: "hackerone:acme".into(),
                repo_canonical: "repo:github.com/acme/orders-api".into(),
                reference_guarded_route: "/api/v1/users/{id}/orders".into(),
                sibling_unguarded_route: "/api/v1/users/555/orders".into(),
                component: "orders-api".into(),
                missing_guard: "guard_orders".into(),
                cwe_id: Some("CWE-639".into()),
                file_path: "src/orders.rs".into(),
                line: 20,
                confidence: 0.90,
            },
            // Sibling endpoint already disclosed in H1 -> PivotedTargetAlsoCollides.
            IronforgeSiblingSignal {
                signal_id: "sig-disclosed".into(),
                program_id: "hackerone:acme".into(),
                repo_canonical: "repo:github.com/acme/orders-api".into(),
                reference_guarded_route: "/api/v1/users/{id}/orders".into(),
                sibling_unguarded_route: "/api/v1/users/{id}/receipts".into(),
                component: "orders-api".into(),
                missing_guard: "guard_receipt".into(),
                cwe_id: Some("CWE-862".into()),
                file_path: "src/receipts.rs".into(),
                line: 55,
                confidence: 0.91,
            },
            // Different program -> ProgramMismatch.
            IronforgeSiblingSignal {
                signal_id: "sig-other-prog".into(),
                program_id: "hackerone:other".into(),
                repo_canonical: "repo:github.com/other/orders-api".into(),
                reference_guarded_route: "/api/v1/users/{id}/orders".into(),
                sibling_unguarded_route: "/api/v1/admin/dump".into(),
                component: "orders-api".into(),
                missing_guard: "guard_admin".into(),
                cwe_id: Some("CWE-862".into()),
                file_path: "src/admin.rs".into(),
                line: 10,
                confidence: 0.95,
            },
        ];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_sibling_signals(&signals),
        );
        assert!(report.pivots.is_empty());
        assert!(report
            .rejected_pivots
            .iter()
            .any(|r| r.reason == PivotRejectionReason::RejectedCosmeticDuplicate));
        assert!(report
            .rejected_pivots
            .iter()
            .any(|r| r.reason == PivotRejectionReason::PivotedTargetAlsoCollides));
        assert!(report
            .rejected_pivots
            .iter()
            .any(|r| r.reason == PivotRejectionReason::ProgramMismatch));
    }

    #[test]
    fn chain_graph_composition_pivots_with_live_bayesian_and_min_cut_evidence() {
        let program_id = "hackerone:acme";
        let f_redirect = make_finding(
            "fk_open_redirect",
            program_id,
            "https://app.acme.test/login/redirect",
            "open_redirect_next",
            "Open redirect on login next parameter",
            Some("CWE-601"),
            FindingSeverity::Low,
        );
        let f_oauth = make_finding(
            "fk_oauth_callback_bypass",
            program_id,
            "https://auth.acme.test/oauth/callback",
            "oauth_redirect_uri_bypass",
            "Weak OAuth redirect_uri prefix validation allowing token leakage",
            Some("CWE-287"),
            FindingSeverity::High,
        );

        let mut graph = ChainGraph::new();
        graph.ingest_finding(&f_redirect);
        graph.ingest_finding(&f_oauth);

        let mut engine = CollisionAvoidanceEngine::new();
        // The standalone open redirect is already a known disclosed low-severity H1 report.
        engine.ingest_prior_art(make_prior_h1(
            "h1:4001",
            "acme",
            Some("CWE-601"),
            "app.acme.test",
            "/login/redirect",
            "Open redirect on login next parameter",
            &["open_redirect", "open_redirect_next", "login", "redirect"],
        ));

        let cand = CollisionCandidate::from_finding(&f_redirect);
        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_chain_graph(&graph),
        );

        assert!(report.bayesian_risk_report.is_some());
        assert!(report.remediation_cut_plan.is_some());
        let bayes = report.bayesian_risk_report.as_ref().expect("bayesian");
        assert!(bayes.any_sink_compromise_prob > 0.0);

        assert_eq!(report.pivots.len(), 1);
        let pivot = &report.pivots[0];
        assert_eq!(pivot.source, PivotSource::ChainGraphComposition);
        assert!(pivot.expected_collision_prob_after_pivot < assessment.collision_prob);
        assert!(pivot.verify_safety_invariants(assessment.collision_prob));

        let ev = pivot.chain_evidence.as_ref().expect("chain evidence");
        assert_eq!(ev.rule_name, "open_redirect_oauth_account_takeover");
        assert!(ev.combined_cvss >= 9.0);
        assert!(ev.bayesian_any_sink_compromise_prob > 0.0);
        assert_eq!(
            ev.distinct_choke_point_key.as_deref(),
            Some("fk_oauth_callback_bypass")
        );
        assert!(ev.choke_point_risk_drop_pct > 0.0);
    }

    #[test]
    fn chain_graph_composition_sourcemap_to_ironforge_authz_drift_cross_layer() {
        let program_id = "hackerone:acme";
        let f_sourcemap = make_finding(
            "fk_exposed_sourcemap",
            program_id,
            "https://portal.acme.test/assets/app.js.map",
            "exposed_sourcemap",
            "Exposed production JS sourcemap revealing internal routes",
            Some("CWE-540"),
            FindingSeverity::Low,
        );
        let f_undoc = make_finding(
            "fk_undoc_admin_export",
            program_id,
            "https://portal.acme.test/api/v2/admin/export",
            "undocumented_route_discovery",
            "Undocumented internal admin export route",
            Some("CWE-200"),
            FindingSeverity::Medium,
        );

        let mut graph = ChainGraph::new();
        graph.ingest_finding(&f_sourcemap);
        graph.ingest_finding(&f_undoc);
        graph.ingest_ironforge_sink(&IronforgeSinkSignal {
            program_id: program_id.into(),
            signal_id: "ironforge_sink_admin_export".into(),
            repo_canonical: "repo:github.com/acme/portal".into(),
            route_pattern: "/api/v2/admin/export".into(),
            sink_kind: "authz_drift".into(),
            cwe_id: Some("CWE-862".into()),
            file_path: "src/admin/export.rs".into(),
            line: 88,
            confidence: 0.92,
        });

        // Connect sourcemap -> undocumented route URL directly so the 3-step chain is reachable.
        let sm_id = deterministic_graph_node_id(program_id, "finding", "fk_exposed_sourcemap");
        let undoc_id = deterministic_graph_node_id(program_id, "finding", "fk_undoc_admin_export");
        let undoc_url_id = deterministic_graph_node_id(
            program_id,
            "url",
            "https://portal.acme.test/api/v2/admin/export",
        );
        assert!(graph.add_edge(GraphEdge {
            src_node_id: sm_id,
            dst_node_id: undoc_id.clone(),
            relation: "DISCLOSES_ROUTE".into(),
            weight_millis: 50,
        }));
        assert!(graph.add_edge(GraphEdge {
            src_node_id: undoc_id,
            dst_node_id: undoc_url_id,
            relation: "TARGETS_URL".into(),
            weight_millis: 50,
        }));

        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:4501",
            "acme",
            Some("CWE-540"),
            "portal.acme.test",
            "/assets/app.js.map",
            "Exposed production JS sourcemap revealing internal routes",
            &["exposed_sourcemap", "sourcemap", "js_map"],
        ));

        let cand = CollisionCandidate::from_finding(&f_sourcemap);
        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.verdict, CollisionVerdict::HighCollisionDuplicate);

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_chain_graph(&graph),
        );
        assert!(report
            .pivots
            .iter()
            .any(|p| p.source == PivotSource::ChainGraphComposition));
        let chain_pivot = report
            .pivots
            .iter()
            .find(|p| p.source == PivotSource::ChainGraphComposition)
            .expect("chain pivot");
        let ev = chain_pivot.chain_evidence.as_ref().expect("chain evidence");
        assert!(ev.choke_point_risk_drop_pct > 0.0);
        assert!(ev.distinct_choke_point_key.is_some());
    }

    #[test]
    fn chain_graph_composition_rejects_chain_when_companion_already_disclosed() {
        let program_id = "hackerone:acme";
        let f_redirect = make_finding(
            "fk_open_redirect_2",
            program_id,
            "https://app.acme.test/login/redirect",
            "open_redirect_next",
            "Open redirect on login next parameter",
            Some("CWE-601"),
            FindingSeverity::Low,
        );
        let f_oauth = make_finding(
            "fk_oauth_already_disclosed",
            program_id,
            "https://auth.acme.test/oauth/callback",
            "oauth_redirect_uri_bypass",
            "Weak OAuth redirect_uri validation",
            Some("CWE-287"),
            FindingSeverity::High,
        );

        let mut graph = ChainGraph::new();
        graph.ingest_finding(&f_redirect);
        graph.ingest_finding(&f_oauth);

        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:5001",
            "acme",
            Some("CWE-601"),
            "app.acme.test",
            "/login/redirect",
            "Open redirect on login next parameter",
            &["open_redirect_next", "login", "redirect"],
        ));
        // Companion finding is ALSO already recorded in local prior art!
        engine.ingest_local_finding(&f_oauth, "auth.acme.test", vec!["oauth".into()], None);

        let cand = CollisionCandidate::from_finding(&f_redirect);
        let assessment = engine.assess_collision(&cand);
        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_chain_graph(&graph),
        );

        assert!(report.pivots.is_empty());
        assert!(report
            .rejected_pivots
            .iter()
            .any(|r| r.reason == PivotRejectionReason::NoDistinctChainChokePoint));
    }

    #[test]
    fn chain_graph_composition_preserves_same_host_and_relative_url_companions() {
        let program_id = "hackerone:acme";

        // (a) Same-host multi-endpoint chain:
        // https://app.acme.test/app.js.map -> https://app.acme.test/api/v2/admin/export
        let mut same_host_engine = CollisionAvoidanceEngine::new();
        same_host_engine.ingest_prior_art(make_prior_h1(
            "h1:samehost-1",
            "acme",
            Some("CWE-540"),
            "app.acme.test",
            "/app.js.map",
            "Exposed production JS sourcemap on app.acme.test",
            &["sourcemap", "js_map", "app"],
        ));
        let same_host_cand = CollisionCandidate {
            candidate_id: "https://app.acme.test/app.js.map".into(),
            program_id: program_id.into(),
            target_url: "https://app.acme.test/app.js.map".into(),
            component: "app.acme.test".into(),
            cwe_id: Some("CWE-540".into()),
            cve_id: None,
            rule_id: "exposed_sourcemap".into(),
            title: "Exposed production JS sourcemap on app.acme.test".into(),
            severity: FindingSeverity::Low,
            root_cause_tokens: vec!["sourcemap".into(), "js_map".into(), "app".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let same_host_assessment = same_host_engine.assess_collision(&same_host_cand);
        let mut same_host_graph = ChainGraph::new();
        let n_map = crate::chains::deterministic_node_id(
            program_id,
            "url",
            "https://app.acme.test/app.js.map",
        );
        let n_route = crate::chains::deterministic_node_id(
            program_id,
            "url",
            "https://app.acme.test/api/v2/admin/export",
        );
        assert!(same_host_graph.add_node_with_capabilities(
            lodestone_core::GraphNode {
                node_id: n_map.clone(),
                program_id: program_id.into(),
                kind: "url".into(),
                canonical_key: "https://app.acme.test/app.js.map".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            crate::chains::GraphLayer::ExternalAsm,
            &[crate::chains::CapabilityTag::ExposedSourcemap],
        ));
        assert!(same_host_graph.add_node_with_capabilities(
            lodestone_core::GraphNode {
                node_id: n_route.clone(),
                program_id: program_id.into(),
                kind: "url".into(),
                canonical_key: "https://app.acme.test/api/v2/admin/export".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            crate::chains::GraphLayer::ExternalAsm,
            &[crate::chains::CapabilityTag::UndocumentedRoute],
        ));
        assert!(same_host_graph.add_edge(lodestone_core::GraphEdge {
            src_node_id: n_map,
            dst_node_id: n_route,
            relation: "EMITS_JS".into(),
            weight_millis: 50,
        }));
        same_host_graph.ingest_ironforge_sink(&crate::chains::IronforgeSinkSignal {
            program_id: program_id.into(),
            signal_id: "https://app.acme.test/api/v2/admin/export-sink".into(),
            repo_canonical: "repo:github.com/acme/app".into(),
            route_pattern: "/api/v2/admin/export".into(),
            sink_kind: "authz_drift".into(),
            cwe_id: Some("CWE-862".into()),
            file_path: "src/admin/export.rs".into(),
            line: 42,
            confidence: 0.95,
        });

        let same_host_report = same_host_engine.propose_non_colliding_pivots(
            &same_host_assessment,
            &same_host_cand,
            &PivotRequest::new().with_chain_graph(&same_host_graph),
        );
        let same_host_pivot = same_host_report
            .pivots
            .iter()
            .find(|p| p.source == PivotSource::ChainGraphComposition)
            .expect("same-host multi-endpoint chain companion must be preserved");
        let same_host_ev = same_host_pivot
            .chain_evidence
            .as_ref()
            .expect("chain evidence");
        assert!(
            same_host_ev
                .independent_companion_ids
                .contains(&"https://app.acme.test/api/v2/admin/export".to_owned()),
            "same-host URL companion must not be dropped: {:?}",
            same_host_ev.independent_companion_ids
        );

        // (b) Relative-URL chain (`/v1/users/42` -> `/v1/admin/export`, both canonical_host_key == ""):
        let mut rel_engine = CollisionAvoidanceEngine::new();
        rel_engine.ingest_prior_art(make_prior_h1(
            "h1:rel-1",
            "acme",
            Some("CWE-200"),
            "api-svc",
            "/v1/users/7",
            "Info leak exposing internal user IDs on /v1/users",
            &["info_leak", "users", "id"],
        ));
        let rel_cand = CollisionCandidate {
            candidate_id: "/v1/users/42".into(),
            program_id: program_id.into(),
            target_url: "/v1/users/42".into(),
            component: "api-svc".into(),
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            rule_id: "info_leak_id".into(),
            title: "Info leak exposing internal user IDs on /v1/users".into(),
            severity: FindingSeverity::Low,
            root_cause_tokens: vec!["info_leak".into(), "users".into(), "id".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let rel_assessment = rel_engine.assess_collision(&rel_cand);
        let mut rel_graph = ChainGraph::new();
        let n_rel_src = crate::chains::deterministic_node_id(program_id, "url", "/v1/users/42");
        let n_rel_dst = crate::chains::deterministic_node_id(program_id, "url", "/v1/admin/export");
        assert!(rel_graph.add_node_with_capabilities(
            lodestone_core::GraphNode {
                node_id: n_rel_src.clone(),
                program_id: program_id.into(),
                kind: "url".into(),
                canonical_key: "/v1/users/42".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            crate::chains::GraphLayer::ExternalAsm,
            &[crate::chains::CapabilityTag::InfoLeakIdentifier],
        ));
        assert!(rel_graph.add_node_with_capabilities(
            lodestone_core::GraphNode {
                node_id: n_rel_dst.clone(),
                program_id: program_id.into(),
                kind: "url".into(),
                canonical_key: "/v1/admin/export".into(),
                scope_distance: 0,
                hop_depth: 1,
                metadata_json: "{}".into(),
            },
            crate::chains::GraphLayer::ExternalAsm,
            &[crate::chains::CapabilityTag::BolaIdorRead],
        ));
        assert!(rel_graph.add_edge(lodestone_core::GraphEdge {
            src_node_id: n_rel_src,
            dst_node_id: n_rel_dst,
            relation: "LINKS_TO".into(),
            weight_millis: 50,
        }));

        let rel_report = rel_engine.propose_non_colliding_pivots(
            &rel_assessment,
            &rel_cand,
            &PivotRequest::new().with_chain_graph(&rel_graph),
        );
        let rel_pivot = rel_report
            .pivots
            .iter()
            .find(|p| p.source == PivotSource::ChainGraphComposition)
            .expect("relative-URL chain companion must be preserved");
        let rel_ev = rel_pivot.chain_evidence.as_ref().expect("chain evidence");
        assert!(
            rel_ev
                .independent_companion_ids
                .contains(&"/v1/admin/export".to_owned()),
            "relative-URL companion must not be dropped: {:?}",
            rel_ev.independent_companion_ids
        );
    }

    #[test]
    fn metamorph_novelty_gate_rejects_cosmetic_rephrased_duplicates() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:6001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/10/orders",
            "IDOR missing owner check on orders",
            &["idor", "missing_owner_check", "orders"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-6001".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/999/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR missing owner check on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);

        let cosmetic_proposals = vec![
            // Cosmetic rephrasing on different numeric user ID (same normalized endpoint & CWE).
            ProposedPivotHypothesis {
                hypothesis_id: "cosmetic-1".into(),
                target_endpoint: "/api/v1/users/4242/orders?view=full".into(),
                component: "orders-api".into(),
                target_cwe: Some("CWE-639".into()),
                title: "Unauthorized customer order data access via altered numeric ID".into(),
                root_cause_tokens: vec!["customer_order_access".into(), "numeric_id".into()],
                rationale: "Rephrased title using a different numeric user ID.".into(),
                recommended_probe: ProbeAction::AuthzDiffCheck,
                latent_vec_64: None,
            },
            // Same root cause + same component + same CWE family with minor path tweak.
            ProposedPivotHypothesis {
                hypothesis_id: "cosmetic-2".into(),
                target_endpoint: "/api/v1/users/4242/orders/summary".into(),
                component: "orders-api".into(),
                target_cwe: Some("CWE-862".into()),
                title: "IDOR missing owner check on orders".into(),
                root_cause_tokens: vec![
                    "idor".into(),
                    "missing_owner_check".into(),
                    "orders".into(),
                ],
                rationale: "Same root cause on sub-view without distinct chain.".into(),
                recommended_probe: ProbeAction::AuthzDiffCheck,
                latent_vec_64: None,
            },
        ];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_custom_hypotheses(&cosmetic_proposals),
        );

        assert!(report.pivots.is_empty());
        assert_eq!(report.rejected_pivots.len(), 2);
        for rej in &report.rejected_pivots {
            assert_eq!(rej.reason, PivotRejectionReason::RejectedCosmeticDuplicate);
            assert!(!rej.explanation.is_empty());
        }
    }

    #[test]
    fn metamorph_novelty_gate_accepts_genuinely_distinct_custom_hypothesis() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:7001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/10/orders",
            "IDOR missing owner check on orders",
            &["idor", "missing_owner_check", "orders"],
        ));

        let cand = CollisionCandidate {
            candidate_id: "c-7001".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/999/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR missing owner check on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "missing_owner_check".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);

        let novel_proposal = vec![ProposedPivotHypothesis {
            hypothesis_id: "novel-graphql-batch".into(),
            target_endpoint: "/graphql/federation/introspect".into(),
            component: "graphql-gateway".into(),
            target_cwe: Some("CWE-200".into()),
            title: "Unauthenticated GraphQL schema & internal federation field exposure".into(),
            root_cause_tokens: vec!["graphql_introspection".into(), "federation_schema".into()],
            rationale: "Distinct component, endpoint, CWE, and root cause.".into(),
            recommended_probe: ProbeAction::GraphqlBoundaryCheck,
            latent_vec_64: None,
        }];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_custom_hypotheses(&novel_proposal),
        );
        assert_eq!(report.pivots.len(), 1);
        let p = &report.pivots[0];
        assert_eq!(p.source, PivotSource::MetamorphNoveltyGate);
        assert_ne!(p.root_cause_fingerprint, assessment.root_cause_fingerprint);
        assert!(p.expected_collision_prob_after_pivot < assessment.collision_prob);
        assert!(p.verify_safety_invariants(assessment.collision_prob));
    }

    #[test]
    fn every_accepted_pivot_enforces_safety_invariants_and_converts_to_hypothesis() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:8001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "IDOR on orders",
            &["idor", "orders"],
        ));
        let f = make_finding(
            "fk-8001",
            "hackerone:acme",
            "https://api.acme.test/api/v1/users/9/orders",
            "idor",
            "IDOR on orders",
            Some("CWE-639"),
            FindingSeverity::High,
        );
        let cand = CollisionCandidate::from_finding(&f).with_component("orders-api");
        let assessment = engine.assess_collision(&cand);

        let hints = vec![BoresightLateralHint {
            source_cwe: "CWE-639".into(),
            target_cwe: "CWE-347".into(),
            tech_stack: "orders-api".into(),
            co_occurrence_prob: 0.61,
            median_bounty_usd: Some(4_500),
            analytical_rationale: "Check JWT signature & JWKS kid validation.".into(),
            recommended_probe: ProbeAction::JwtOauthCheck,
            target_root_cause_tokens: vec!["jwt_signature".into(), "jwks_kid".into()],
        }];

        let report = engine.propose_pivots_for_finding(
            &assessment,
            &f,
            &PivotRequest::new().with_lateral_hints(&hints),
        );
        assert_eq!(report.pivots.len(), 1);
        let p = &report.pivots[0];
        assert!(p.requires_gatekeeper_approval);
        assert!(p.requires_oracle_verification);
        assert!(p.auto_submit_prohibited);
        const { assert!(PIVOT_AUTO_SUBMIT_PROHIBITED) };

        let hyp = p.to_hypothesis("hackerone:acme", 0.35, 8);
        assert_eq!(hyp.program_id, "hackerone:acme");
        assert_eq!(hyp.vuln_class, "CWE-347");
        assert_eq!(hyp.state, lodestone_core::HypothesisState::Candidate);
    }

    #[test]
    fn clear_zero_collision_candidate_does_not_emit_spurious_pivots() {
        let engine = CollisionAvoidanceEngine::new();
        let cand = CollisionCandidate {
            candidate_id: "c-zero".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/unique-feature".into(),
            component: "unique-svc".into(),
            cwe_id: Some("CWE-918".into()),
            cve_id: None,
            rule_id: "ssrf".into(),
            title: "Unique SSRF finding".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["ssrf".into(), "unique".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);
        assert_eq!(assessment.collision_prob, 0.0);
        assert_eq!(assessment.verdict, CollisionVerdict::Clear);

        let hints = vec![BoresightLateralHint {
            source_cwe: "CWE-918".into(),
            target_cwe: "CWE-639".into(),
            tech_stack: "unique-svc".into(),
            co_occurrence_prob: 0.80,
            median_bounty_usd: Some(2_000),
            analytical_rationale: "Unneeded lateral pivot.".into(),
            recommended_probe: ProbeAction::AuthzDiffCheck,
            target_root_cause_tokens: vec!["idor".into()],
        }];
        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_lateral_hints(&hints),
        );
        assert!(report.pivots.is_empty());
        assert_eq!(
            report.rejected_pivots[0].reason,
            PivotRejectionReason::InsufficientCollisionReduction
        );
    }

    #[test]
    fn hypothesis_conversion_constructor_populates_candidate_cleanly() {
        let hyp = Hypothesis::new(
            "hackerone:acme",
            "https://api.acme.test/v1/users/55/orders",
            "CWE-639",
            0.40,
            8,
        );
        let cand = CollisionCandidate::from_hypothesis(&hyp);
        assert_eq!(cand.candidate_id, hyp.id);
        assert_eq!(cand.cwe_id.as_deref(), Some("CWE-639"));
        assert_eq!(cand.component, "api.acme.test");
    }

    #[test]
    fn serde_roundtrip_for_all_public_dtos_and_source_aliases() {
        let json_h1 = r#"{
            "report_id": "h1:12345",
            "source": "h1",
            "program_slug": "acme",
            "cwe_id": "CWE-639",
            "component": "orders-api",
            "endpoint_template": "/api/v1/users/123/orders",
            "title": "IDOR on orders",
            "root_cause_tokens": ["idor", "orders"],
            "latent_vec_64": null,
            "disclosed_at_unix": 1700000000
        }"#;
        let parsed: PriorArtRecord = serde_json::from_str(json_h1).expect("parse alias h1");
        assert_eq!(parsed.source, PriorArtSource::BoresightH1);

        let json_cve = r#"{"report_id":"CVE-2025-1","source":"cve"}"#;
        let parsed_cve: PriorArtRecord = serde_json::from_str(json_cve).expect("parse alias cve");
        assert_eq!(parsed_cve.source, PriorArtSource::CveAdvisory);

        let json_local = r#"{"report_id":"fk-1","source":"local"}"#;
        let parsed_local: PriorArtRecord =
            serde_json::from_str(json_local).expect("parse alias local");
        assert_eq!(parsed_local.source, PriorArtSource::LocalStore);

        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(parsed);
        let cand = CollisionCandidate {
            candidate_id: "c-rt".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/999/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);
        let a_json = serde_json::to_string(&assessment).expect("serialize assessment");
        let a_back: CollisionAssessment =
            serde_json::from_str(&a_json).expect("deserialize assessment");
        assert_eq!(assessment, a_back);

        let gate = MetamorphNoveltyGate::default();
        let g_json = serde_json::to_string(&gate).expect("serialize gate");
        let g_back: MetamorphNoveltyGate = serde_json::from_str(&g_json).expect("deserialize gate");
        assert_eq!(gate, g_back);
    }

    #[test]
    fn sanitization_guards_against_nan_inf_and_inverted_thresholds() {
        let bad_cfg = CollisionConfig {
            partial_overlap_threshold: f64::NAN,
            high_collision_threshold: 0.10, // inverted vs default 0.35
            weight_endpoint: -5.0,
            weight_cwe: f64::INFINITY,
            weight_root_cause: f64::NAN,
            weight_component: 0.0,
            weight_latent: f64::NEG_INFINITY,
            cross_program_discount: f64::NAN,
            secondary_corroboration_floor: f64::INFINITY,
            secondary_corroboration_weight: -1.0,
            max_top_matches: 0,
        };
        let engine = CollisionAvoidanceEngine::with_config(bad_cfg);
        assert!(
            engine.config().partial_overlap_threshold < engine.config().high_collision_threshold
        );
        assert!(engine.config().max_top_matches >= 1);

        let bad_gate = MetamorphNoveltyGate {
            min_collision_prob_reduction: f64::NAN,
            max_post_pivot_collision_prob: f64::INFINITY,
            max_root_cause_overlap_with_original: -10.0,
            require_distinct_fingerprint: true,
            require_distinct_choke_point_for_chains: true,
        }
        .sanitized();
        assert!(bad_gate.min_collision_prob_reduction.is_finite());
        assert!(bad_gate.min_collision_prob_reduction > 0.0);
        assert!(bad_gate.max_post_pivot_collision_prob.is_finite());
        assert!(bad_gate.max_root_cause_overlap_with_original.is_finite());
    }

    #[test]
    fn chain_graph_with_non_remediable_node_rejects_without_choke_point() {
        let program_id = "hackerone:acme";
        let mut graph = ChainGraph::new();
        // Add an isolated entry node without a reachable high-impact sink -> no chain, no panic.
        let n_id = deterministic_graph_node_id(program_id, "finding", "fk_isolated");
        assert!(graph.add_node(GraphNode {
            node_id: n_id,
            program_id: program_id.into(),
            kind: "finding".into(),
            canonical_key: "fk_isolated".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        }));

        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:iso",
            "acme",
            Some("CWE-601"),
            "edge",
            "/redir",
            "Open redirect",
            &["redirect"],
        ));
        let cand = CollisionCandidate {
            candidate_id: "fk_isolated".into(),
            program_id: program_id.into(),
            target_url: "/redir".into(),
            component: "edge".into(),
            cwe_id: Some("CWE-601".into()),
            cve_id: None,
            rule_id: "redirect".into(),
            title: "Open redirect".into(),
            severity: FindingSeverity::Low,
            root_cause_tokens: vec!["redirect".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);
        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_chain_graph(&graph),
        );
        assert!(report.pivots.is_empty());
        assert!(report.bayesian_risk_report.is_some());
        assert!(report.remediation_cut_plan.is_some());
    }

    #[test]
    fn mutated_nan_assessment_input_never_produces_nan_pivots() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:9001",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "IDOR on orders",
            &["idor", "orders"],
        ));
        let cand = CollisionCandidate {
            candidate_id: "c-nan-in".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/2/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let mut bad_assessment = engine.assess_collision(&cand);
        bad_assessment.collision_prob = f64::NAN;

        let report =
            engine.propose_non_colliding_pivots(&bad_assessment, &cand, &PivotRequest::new());
        assert!(report.original_collision_prob.is_finite());
        assert_eq!(report.original_collision_prob, 0.0);
        assert!(report.pivots.is_empty());
    }

    #[test]
    fn cwe_family_covers_all_core_bug_bounty_classes() {
        assert_eq!(cwe_family("CWE-639"), Some("access_control"));
        assert_eq!(cwe_family("CWE-287"), Some("authentication_session"));
        assert_eq!(cwe_family("CWE-89"), Some("injection"));
        assert_eq!(cwe_family("CWE-79"), Some("xss_client_injection"));
        assert_eq!(cwe_family("CWE-918"), Some("ssrf"));
        assert_eq!(cwe_family("CWE-601"), Some("redirect_csrf_cors"));
        assert_eq!(cwe_family("CWE-22"), Some("path_file_handling"));
        assert_eq!(cwe_family("CWE-502"), Some("parser_deserialization"));
        assert_eq!(cwe_family("CWE-200"), Some("info_disclosure"));
        assert_eq!(cwe_family("CWE-362"), Some("business_logic_race"));
        assert_eq!(cwe_family("CWE-327"), Some("cryptography"));
        assert_eq!(cwe_family("CWE-350"), Some("dns_cloud_misconfig"));
        assert_eq!(cwe_family("CWE-444"), Some("http_smuggling_cache"));
        assert_eq!(cwe_family("CWE-99999"), None);
    }

    #[test]
    fn root_cause_fingerprint_is_deterministic_and_sensitive_to_axis_changes() {
        let mut t1 = BTreeSet::new();
        t1.insert("idor".into());
        t1.insert("orders".into());
        let fp1 = compute_root_cause_fingerprint(
            "orders-api",
            Some("CWE-639"),
            "/api/v1/users/{param}/orders",
            &t1,
        );
        let fp_same = compute_root_cause_fingerprint(
            "ORDERS_API",
            Some("cwe-639"),
            "/api/v1/users/{param}/orders",
            &t1,
        );
        assert_eq!(fp1, fp_same);
        assert_eq!(fp1.len(), 64);

        let fp_diff_cwe = compute_root_cause_fingerprint(
            "orders-api",
            Some("CWE-918"),
            "/api/v1/users/{param}/orders",
            &t1,
        );
        let fp_diff_ep = compute_root_cause_fingerprint(
            "orders-api",
            Some("CWE-639"),
            "/api/v1/users/{param}/export",
            &t1,
        );
        assert_ne!(fp1, fp_diff_cwe);
        assert_ne!(fp1, fp_diff_ep);
    }

    #[test]
    fn pivot_ranking_prefers_higher_priority_and_breaks_ties_deterministically() {
        let mut engine = CollisionAvoidanceEngine::new();
        engine.ingest_prior_art(make_prior_h1(
            "h1:rank-1",
            "acme",
            Some("CWE-639"),
            "orders-api",
            "/api/v1/users/1/orders",
            "IDOR on orders",
            &["idor", "orders"],
        ));
        let cand = CollisionCandidate {
            candidate_id: "c-rank".into(),
            program_id: "hackerone:acme".into(),
            target_url: "/api/v1/users/2/orders".into(),
            component: "orders-api".into(),
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            rule_id: "idor".into(),
            title: "IDOR on orders".into(),
            severity: FindingSeverity::High,
            root_cause_tokens: vec!["idor".into(), "orders".into()],
            latent_vec_64: None,
            graph_node_id: None,
        };
        let assessment = engine.assess_collision(&cand);

        let hints = vec![
            BoresightLateralHint {
                source_cwe: "CWE-639".into(),
                target_cwe: "CWE-79".into(),
                tech_stack: "orders-api".into(),
                co_occurrence_prob: 0.25,
                median_bounty_usd: Some(500),
                analytical_rationale: "Lower priority XSS lateral check.".into(),
                recommended_probe: ProbeAction::SafeParamProbe,
                target_root_cause_tokens: vec!["xss".into(), "reflected_html".into()],
            },
            BoresightLateralHint {
                source_cwe: "CWE-639".into(),
                target_cwe: "CWE-918".into(),
                tech_stack: "orders-api".into(),
                co_occurrence_prob: 0.90,
                median_bounty_usd: Some(10_000),
                analytical_rationale: "High priority SSRF webhook lateral check.".into(),
                recommended_probe: ProbeAction::RedirectCanaryCheck,
                target_root_cause_tokens: vec!["ssrf".into(), "metadata_egress".into()],
            },
        ];

        let report = engine.propose_non_colliding_pivots(
            &assessment,
            &cand,
            &PivotRequest::new().with_lateral_hints(&hints),
        );
        assert_eq!(report.pivots.len(), 2);
        assert_eq!(report.pivots[0].target_cwe.as_deref(), Some("CWE-918"));
        assert_eq!(report.pivots[1].target_cwe.as_deref(), Some("CWE-79"));
        assert!(report.pivots[0].priority_score >= report.pivots[1].priority_score);
    }

    #[test]
    fn prior_art_source_display_and_verdict_labels() {
        assert_eq!(PriorArtSource::BoresightH1.to_string(), "boresight_h1");
        assert_eq!(PriorArtSource::CveAdvisory.to_string(), "cve_advisory");
        assert_eq!(PriorArtSource::LocalStore.to_string(), "local_store");
        assert_eq!(
            PriorArtSource::VendorAdvisory.to_string(),
            "vendor_advisory"
        );
        assert_eq!(CollisionVerdict::Clear.as_str(), "clear");
        assert_eq!(CollisionVerdict::PartialOverlap.as_str(), "partial_overlap");
        assert_eq!(
            CollisionVerdict::HighCollisionDuplicate.as_str(),
            "high_collision_duplicate"
        );
        assert_eq!(PivotSource::BoresightLateral.as_str(), "boresight_lateral");
        assert_eq!(
            PivotSource::IronforgeAuthzDrift.as_str(),
            "ironforge_authz_drift"
        );
        assert_eq!(
            PivotSource::ChainGraphComposition.as_str(),
            "chain_graph_composition"
        );
        assert_eq!(
            PivotSource::MetamorphNoveltyGate.as_str(),
            "metamorph_novelty_gate"
        );
    }

    // ------------------------------------------------------------------------
    // Proptest Invariant Verification Suites
    // ------------------------------------------------------------------------

    fn arb_cwe() -> impl Strategy<Value = Option<String>> {
        prop_oneof![
            Just(None),
            Just(Some("CWE-639".into())),
            Just(Some("CWE-862".into())),
            Just(Some("CWE-863".into())),
            Just(Some("CWE-918".into())),
            Just(Some("CWE-79".into())),
            Just(Some("CWE-89".into())),
            Just(Some("CWE-287".into())),
            Just(Some("CWE-601".into())),
            Just(Some("CWE-200".into())),
        ]
    }

    fn arb_endpoint() -> impl Strategy<Value = String> {
        prop_oneof![
            (1u64..100_000).prop_map(|id| format!("/api/v1/users/{id}/orders")),
            (1u64..100_000).prop_map(|id| format!("/api/v1/users/{id}/invoices")),
            (1u64..100_000).prop_map(|id| format!("/api/v2/orgs/{id}/export")),
            Just("/graphql/mutations/webhook".into()),
            Just("/oauth/callback".into()),
            Just("/admin/reports/download".into()),
            Just("".into()),
        ]
    }

    fn arb_component() -> impl Strategy<Value = String> {
        prop_oneof![
            Just("orders-api".into()),
            Just("billing-svc".into()),
            Just("auth-gateway".into()),
            Just("webhook-worker".into()),
            Just("".into()),
        ]
    }

    fn arb_tokens() -> impl Strategy<Value = Vec<String>> {
        prop::collection::vec(
            prop_oneof![
                Just("idor".into()),
                Just("missing_owner_check".into()),
                Just("orders".into()),
                Just("ssrf".into()),
                Just("webhook_callback".into()),
                Just("oauth_redirect".into()),
                Just("jwt_kid".into()),
                Just("graphql_batch".into()),
                Just("authz_drift".into()),
            ],
            0..5,
        )
    }

    fn arb_opt_latent() -> impl Strategy<Value = Option<Vec<f32>>> {
        prop_oneof![
            Just(None),
            prop::collection::vec(-10.0f32..10.0f32, LEJEPA_LATENT_DIM..=LEJEPA_LATENT_DIM)
                .prop_map(Some),
            Just(Some(vec![f32::NAN; LEJEPA_LATENT_DIM])),
            Just(Some(vec![f32::INFINITY; LEJEPA_LATENT_DIM])),
            Just(Some(vec![1.0_f32; 12])),
        ]
    }

    proptest! {
        #[test]
        fn proptest_collision_prob_always_finite_in_unit_interval(
            records in prop::collection::vec(
                (arb_cwe(), arb_component(), arb_endpoint(), arb_tokens(), arb_opt_latent(), any::<bool>()),
                0..8
            ),
            cand_cwe in arb_cwe(),
            cand_comp in arb_component(),
            cand_ep in arb_endpoint(),
            cand_toks in arb_tokens(),
            cand_lat in arb_opt_latent(),
        ) {
            let mut engine = CollisionAvoidanceEngine::new();
            for (idx, (cwe, comp, ep, toks, lat, same_prog)) in records.into_iter().enumerate() {
                engine.ingest_prior_art(PriorArtRecord {
                    report_id: format!("h1:{idx}"),
                    source: if idx % 3 == 0 {
                        PriorArtSource::CveAdvisory
                    } else if idx % 3 == 1 {
                        PriorArtSource::LocalStore
                    } else {
                        PriorArtSource::BoresightH1
                    },
                    program_slug: if same_prog { "acme".into() } else { "other".into() },
                    cwe_id: cwe,
                    component: comp,
                    endpoint_template: ep,
                    title: format!("Prior report {idx}"),
                    root_cause_tokens: toks,
                    latent_vec_64: lat,
                    disclosed_at_unix: 1_700_000_000,
                });
            }

            let cand = CollisionCandidate {
                candidate_id: "prop-cand".into(),
                program_id: "hackerone:acme".into(),
                target_url: cand_ep,
                component: cand_comp,
                cwe_id: cand_cwe,
                cve_id: None,
                rule_id: "prop_rule".into(),
                title: "Property test candidate".into(),
                severity: FindingSeverity::High,
                root_cause_tokens: cand_toks,
                latent_vec_64: cand_lat,
                graph_node_id: None,
            };

            let assessment = engine.assess_collision(&cand);
            prop_assert!(assessment.collision_prob.is_finite());
            prop_assert!((0.0..=1.0).contains(&assessment.collision_prob));

            for m in &assessment.top_matches {
                prop_assert!(m.similarity_score.is_finite() && (0.0..=1.0).contains(&m.similarity_score));
                prop_assert!(m.cwe_match.is_finite() && (0.0..=1.0).contains(&m.cwe_match));
                prop_assert!(m.endpoint_overlap.is_finite() && (0.0..=1.0).contains(&m.endpoint_overlap));
                prop_assert!(m.component_overlap.is_finite() && (0.0..=1.0).contains(&m.component_overlap));
                prop_assert!(m.root_cause_overlap.is_finite() && (0.0..=1.0).contains(&m.root_cause_overlap));
                if let Some(cos) = m.latent_cosine {
                    prop_assert!(cos.is_finite() && (-1.0..=1.0).contains(&cos));
                }
            }

            let dup = assessment.to_duplicate_risk_score();
            prop_assert!(dup.risk.is_finite() && (0.0..=1.0).contains(&dup.risk));
        }

        #[test]
        fn proptest_accepted_pivots_strictly_reduce_collision_prob_and_preserve_invariants(
            records in prop::collection::vec(
                (arb_cwe(), arb_component(), arb_endpoint(), arb_tokens()),
                1..6
            ),
            cand_cwe in arb_cwe(),
            cand_comp in arb_component(),
            cand_ep in arb_endpoint(),
            cand_toks in arb_tokens(),
            hint_tgt_cwe in arb_cwe(),
            hint_prob in -2.0f64..2.0f64,
            sibling_ep in arb_endpoint(),
            sibling_conf in -1.0f32..2.0f32,
            custom_ep in arb_endpoint(),
            custom_comp in arb_component(),
            custom_cwe in arb_cwe(),
            custom_toks in arb_tokens(),
        ) {
            let mut engine = CollisionAvoidanceEngine::new();
            for (idx, (cwe, comp, ep, toks)) in records.into_iter().enumerate() {
                engine.ingest_prior_art(PriorArtRecord {
                    report_id: format!("h1:{idx}"),
                    source: PriorArtSource::BoresightH1,
                    program_slug: "acme".into(),
                    cwe_id: cwe,
                    component: comp,
                    endpoint_template: ep,
                    title: format!("Prior report {idx}"),
                    root_cause_tokens: toks,
                    latent_vec_64: None,
                    disclosed_at_unix: 1_700_000_000,
                });
            }

            let cand = CollisionCandidate {
                candidate_id: "prop-pivot-cand".into(),
                program_id: "hackerone:acme".into(),
                target_url: cand_ep.clone(),
                component: cand_comp.clone(),
                cwe_id: cand_cwe.clone(),
                cve_id: None,
                rule_id: "prop_rule".into(),
                title: "Candidate finding".into(),
                severity: FindingSeverity::High,
                root_cause_tokens: cand_toks,
                latent_vec_64: None,
                graph_node_id: None,
            };

            let assessment = engine.assess_collision(&cand);
            let hints = vec![BoresightLateralHint {
                source_cwe: cand_cwe.unwrap_or_else(|| "CWE-639".into()),
                target_cwe: hint_tgt_cwe.unwrap_or_else(|| "CWE-918".into()),
                tech_stack: cand_comp.clone(),
                co_occurrence_prob: hint_prob,
                median_bounty_usd: Some(2_500),
                analytical_rationale: "Lateral correlation check.".into(),
                recommended_probe: ProbeAction::HttpFingerprint,
                target_root_cause_tokens: vec!["distinct_lateral_cause".into()],
            }];
            let siblings = vec![IronforgeSiblingSignal {
                signal_id: "prop-sib-1".into(),
                program_id: "hackerone:acme".into(),
                repo_canonical: "repo:github.com/acme/app".into(),
                reference_guarded_route: cand_ep,
                sibling_unguarded_route: sibling_ep,
                component: cand_comp,
                missing_guard: "require_auth_guard".into(),
                cwe_id: Some("CWE-862".into()),
                file_path: "src/routes.rs".into(),
                line: 42,
                confidence: sibling_conf,
            }];
            let customs = vec![ProposedPivotHypothesis {
                hypothesis_id: "prop-custom-1".into(),
                target_endpoint: custom_ep,
                component: custom_comp,
                target_cwe: custom_cwe,
                title: "Custom alternative hypothesis".into(),
                root_cause_tokens: custom_toks,
                rationale: "Alternative root cause.".into(),
                recommended_probe: ProbeAction::SafeParamProbe,
                latent_vec_64: None,
            }];

            let report = engine.propose_non_colliding_pivots(
                &assessment,
                &cand,
                &PivotRequest::new()
                    .with_lateral_hints(&hints)
                    .with_sibling_signals(&siblings)
                    .with_custom_hypotheses(&customs),
            );

            prop_assert!(report.original_collision_prob.is_finite());
            for p in &report.pivots {
                prop_assert!(p.expected_collision_prob_after_pivot.is_finite());
                prop_assert!((0.0..=1.0).contains(&p.expected_collision_prob_after_pivot));
                prop_assert!(p.expected_collision_prob_after_pivot < assessment.collision_prob);
                prop_assert!(p.collision_prob_reduction.is_finite() && p.collision_prob_reduction > 0.0);
                prop_assert!(p.novelty_score.is_finite() && p.novelty_score > 0.0 && p.novelty_score <= 1.0);
                prop_assert!(p.priority_score.is_finite() && (0.0..=1.0).contains(&p.priority_score));
                prop_assert_ne!(&p.root_cause_fingerprint, &assessment.root_cause_fingerprint);
                prop_assert!(p.requires_gatekeeper_approval);
                prop_assert!(p.requires_oracle_verification);
                prop_assert!(p.auto_submit_prohibited);
                prop_assert!(p.verify_safety_invariants(assessment.collision_prob));
            }
        }

        #[test]
        fn proptest_endpoint_normalization_idempotent_and_numeric_invariant(
            id_a in 0u64..10_000_000,
            id_b in 0u64..10_000_000,
            seg1 in "[a-z]{3,8}",
            seg2 in "[a-z]{3,8}",
        ) {
            let p_a = format!("https://api.example.test/{seg1}/{id_a}/{seg2}?foo=bar#baz");
            let p_b = format!("/{seg1}/{id_b}/{seg2}/");
            let norm_a = normalize_endpoint_template(&p_a);
            let norm_b = normalize_endpoint_template(&p_b);
            prop_assert_eq!(&norm_a, &norm_b);
            prop_assert_eq!(normalize_endpoint_template(&norm_a), norm_a);
            prop_assert_eq!(endpoint_template_similarity(&p_a, &p_b), 1.0);
        }

        #[test]
        fn proptest_cosine_similarity_64_bounded_and_symmetric(
            a in prop::collection::vec(-100.0f32..100.0f32, LEJEPA_LATENT_DIM..=LEJEPA_LATENT_DIM),
            b in prop::collection::vec(-100.0f32..100.0f32, LEJEPA_LATENT_DIM..=LEJEPA_LATENT_DIM),
        ) {
            let ab = bounded_cosine_similarity_64(&a, &b);
            let ba = bounded_cosine_similarity_64(&b, &a);
            match (ab, ba) {
                (Some(x), Some(y)) => {
                    prop_assert!(x.is_finite() && (-1.0..=1.0).contains(&x));
                    prop_assert!((x - y).abs() < 1e-12);
                }
                (None, None) => {}
                _ => prop_assert!(false, "asymmetric None result"),
            }
            if let Some(self_sim) = bounded_cosine_similarity_64(&a, &a) {
                prop_assert!((self_sim - 1.0).abs() < 1e-9);
            }
        }
    }
}
