//! FIDES-Gated Cross-Program Authorized Blast-Radius Correlator (`BlastRadiusCorrelator`).
//!
//! Correlates strictly public, declassified, secret-free passive structural fingerprints across
//! all **authorized active programs** in the local workspace using an `O(k log P)` inverted index,
//! IDF-weighted affinity scoring, economic expected-value ranking, and portfolio vendor-concentration
//! Herfindahl-Hirschman Index (`HHI`) analytics.
//!
//! Hard information-flow and disclosure safety invariants:
//! - **FIDES Public-Only Gate**: Unconditionally rejects any facet carrying
//!   `Confidentiality::Internal`, `Confidentiality::Restricted`, or `Integrity::Low`. Only
//!   `Confidentiality::Public` + `Integrity >= Declassified` fingerprints are accepted.
//! - **Zero Secret Leakage**: Every facet token and abstract finding class is verified against
//!   [`SecretRedactor`], [`sanitize_ansi_cwe150`], and [`crate::sarif::scrub_for_disclosure`].
//!   Any token containing secrets, credentials, control bytes, or ANSI escapes is rejected fail-closed.
//! - **Hard Per-Program Isolation**: Program `A` credentials, raw bodies, and engagement evidence
//!   NEVER cross into Program `B`. Queries for `source_program_id = A` exclusively emit
//!   opportunities for distinct active programs `B != A`, and every [`CrossProgramOpportunity`]
//!   unconditionally enforces:
//!   - `requires_target_scope_recheck == true`
//!   - `requires_gatekeeper_approval == true`
//!   - `independent_oracle_required == true`
//!   - `auto_submit_prohibited == true`

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use lodestone_core::{
    blake3_hex, sanitize_ansi_cwe150, Confidentiality, FidesLabel, Integrity, SecretRedactor,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::sarif::scrub_for_disclosure;

/// Compile-time attestation that cross-program blast-radius opportunities NEVER auto-submit.
pub const BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED: bool = true;

/// Maximum byte length permitted for a single normalized passive fingerprint token.
pub const MAX_FACET_VALUE_BYTES: usize = 256;

/// Default maximum unique facets indexed per `(program_id, asset_canonical)` entry.
pub const DEFAULT_MAX_FACETS_PER_ASSET: usize = 64;

/// Default maximum total indexed assets (small-pod 2 GB RAM safety ceiling).
pub const DEFAULT_MAX_INDEXED_ASSETS: usize = 200_000;

/// Fail-closed validation errors emitted by [`BlastRadiusCorrelator`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BlastRadiusError {
    /// FIDES security label violated the `Confidentiality::Public` + `Integrity >= Declassified`
    /// boundary required for cross-program correlation.
    #[error("FIDES isolation gate rejected facet: {0}")]
    FidesRejected(String),
    /// Facet token or metadata was empty, malformed, oversized, or contained a secret/control sequence.
    #[error("invalid or secret-bearing fingerprint token rejected: {0}")]
    SecretOrInvalidFacet(String),
    /// Program or asset identifier was blank or failed safety validation.
    #[error("invalid identifier: {0}")]
    InvalidIdentifier(String),
    /// Correlator reached its configured bounded-memory asset capacity.
    #[error("blast-radius index asset capacity ({limit}) exceeded")]
    CapacityExceeded {
        /// Configured hard asset cap.
        limit: usize,
    },
}

/// Six strictly passive, public structural fingerprint facets indexed across authorized programs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "facet", content = "value", rename_all = "snake_case")]
pub enum FingerprintFacet {
    /// Public software/library CPE or version identifier (e.g. `"cpe:2.3:a:nginx:nginx:1.25.3"`).
    TechCpeVersion(String),
    /// BLAKE3 digest of a public static JavaScript bundle/chunk AST or normalized asset.
    JsChunkHash(String),
    /// BLAKE3 digest of a normalized public OpenAPI path+schema skeleton (zero values/secrets).
    OpenApiSkeletonHash(String),
    /// BLAKE3 digest of a normalized public GraphQL type/field introspection skeleton.
    GraphQlTypeHash(String),
    /// Public normalized TLS SAN/issuer or CNAME vendor target pattern (e.g. `"*.cdn-vendor.net"`).
    TlsOrCnamePattern(String),
    /// One of 4×16-bit LSH bands derived from `lodestone_core::tag_skeleton_simhash64`.
    BodySimHashBand {
        /// Band index in `0..=3`.
        band: u8,
        /// 16-bit slice of the 64-bit structural tag-skeleton SimHash.
        bits: u16,
    },
}

impl FingerprintFacet {
    /// Returns the intrinsic structural specificity weight of this facet family.
    ///
    /// Exact artifact skeleton hashes (`JsChunkHash`, `OpenApiSkeletonHash`, `GraphQlTypeHash`)
    /// carry weight `1.0`, while each of the 4 LSH `BodySimHashBand` slices carries `0.25` so
    /// all 4 bands together match a single structural skeleton weight (`1.0`).
    #[must_use]
    pub const fn specificity_weight(&self) -> f64 {
        match self {
            Self::JsChunkHash(_) | Self::OpenApiSkeletonHash(_) | Self::GraphQlTypeHash(_) => 1.0,
            Self::TechCpeVersion(_) => 0.90,
            Self::TlsOrCnamePattern(_) => 0.80,
            Self::BodySimHashBand { .. } => 0.25,
        }
    }

    /// Validates, normalizes, and verifies that this facet carries zero secrets or control chars.
    ///
    /// # Errors
    /// Returns [`BlastRadiusError::SecretOrInvalidFacet`] if the token is empty, oversized,
    /// contains control/ANSI bytes, contains secrets flagged by [`SecretRedactor`] /
    /// [`scrub_for_disclosure`], or uses an invalid `BodySimHashBand` index (`>= 4`).
    pub fn canonicalize_and_validate(&self) -> Result<Self, BlastRadiusError> {
        match self {
            Self::TechCpeVersion(raw) => {
                let clean = validate_clean_public_token("tech_cpe_version", raw)?;
                Ok(Self::TechCpeVersion(clean))
            }
            Self::JsChunkHash(raw) => {
                let clean = validate_clean_hash_token("js_chunk_hash", raw)?;
                Ok(Self::JsChunkHash(clean))
            }
            Self::OpenApiSkeletonHash(raw) => {
                let clean = validate_clean_hash_token("openapi_skeleton_hash", raw)?;
                Ok(Self::OpenApiSkeletonHash(clean))
            }
            Self::GraphQlTypeHash(raw) => {
                let clean = validate_clean_hash_token("graphql_type_hash", raw)?;
                Ok(Self::GraphQlTypeHash(clean))
            }
            Self::TlsOrCnamePattern(raw) => {
                let clean = validate_clean_public_token("tls_or_cname_pattern", raw)?;
                Ok(Self::TlsOrCnamePattern(clean))
            }
            Self::BodySimHashBand { band, bits } => {
                if *band >= 4 {
                    return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
                        "body_simhash_band index `{band}` out of range 0..=3"
                    )));
                }
                Ok(Self::BodySimHashBand {
                    band: *band,
                    bits: *bits,
                })
            }
        }
    }

    /// Derives a normalized vendor/technology cluster key when this facet identifies a stack or
    /// infrastructure provider (used for portfolio HHI concentration when no explicit vendor tag
    /// is supplied).
    #[must_use]
    pub fn inferred_vendor_key(&self) -> Option<String> {
        match self {
            Self::TechCpeVersion(cpe) => {
                // CPE 2.3 format: `cpe:2.3:a:<vendor>:<product>:<version>...`
                let parts: Vec<&str> = cpe.split(':').collect();
                if parts.len() >= 5 && parts[0] == "cpe" && parts[1] == "2.3" {
                    let vendor = parts[3].trim();
                    let product = parts[4].trim();
                    if !vendor.is_empty() && vendor != "*" {
                        return Some(if !product.is_empty() && product != "*" {
                            format!("cpe:{vendor}:{product}")
                        } else {
                            format!("cpe:{vendor}")
                        });
                    }
                }
                // Simple `product/version` or `vendor:product` fallback.
                let base = cpe.split(['/', '@']).next().unwrap_or(cpe).trim();
                if base.is_empty() {
                    None
                } else {
                    Some(format!("tech:{base}"))
                }
            }
            Self::TlsOrCnamePattern(pat) => {
                let trimmed = pat.trim_start_matches("*.").trim_end_matches('.');
                if trimmed.is_empty() {
                    None
                } else {
                    Some(format!("infra:{trimmed}"))
                }
            }
            _ => None,
        }
    }
}

/// Decomposes a 64-bit `tag_skeleton_simhash64` into its 4×16-bit LSH [`FingerprintFacet`] bands.
#[must_use]
pub const fn body_simhash_bands(simhash64: u64) -> [FingerprintFacet; 4] {
    [
        FingerprintFacet::BodySimHashBand {
            band: 0,
            bits: (simhash64 & 0xFFFF) as u16,
        },
        FingerprintFacet::BodySimHashBand {
            band: 1,
            bits: ((simhash64 >> 16) & 0xFFFF) as u16,
        },
        FingerprintFacet::BodySimHashBand {
            band: 2,
            bits: ((simhash64 >> 32) & 0xFFFF) as u16,
        },
        FingerprintFacet::BodySimHashBand {
            band: 3,
            bits: ((simhash64 >> 48) & 0xFFFF) as u16,
        },
    ]
}

/// Computes a deterministic domain-separated BLAKE3 hex digest over a public structural skeleton
/// (e.g., normalized OpenAPI paths, GraphQL schema SDL types, or static JS chunk AST).
#[must_use]
pub fn hash_public_skeleton(domain: &str, canonical_skeleton: &str) -> String {
    let mut material =
        Vec::with_capacity(domain.len() + canonical_skeleton.len() + "lodestone.fp/v1\0".len() + 1);
    material.extend_from_slice(b"lodestone.fp/v1\0");
    material.extend_from_slice(domain.as_bytes());
    material.push(0);
    material.extend_from_slice(canonical_skeleton.as_bytes());
    blake3_hex(&material)
}

/// A [`FingerprintFacet`] paired with its mandatory FIDES [`FidesLabel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabeledFacet {
    /// Passive structural fingerprint facet.
    pub facet: FingerprintFacet,
    /// FIDES `(Confidentiality, Integrity)` security label (MUST be `Public` + `>= Declassified`).
    pub label: FidesLabel,
}

impl LabeledFacet {
    /// Constructs a [`LabeledFacet`] carrying an explicit [`FidesLabel`].
    #[must_use]
    pub const fn new(facet: FingerprintFacet, label: FidesLabel) -> Self {
        Self { facet, label }
    }

    /// Convenience constructor for a public declassified passive facet (`Confidentiality::Public`,
    /// `Integrity::Declassified`).
    #[must_use]
    pub fn public_declassified(
        facet: FingerprintFacet,
        source: impl Into<String>,
        captured_at_unix: i64,
    ) -> Self {
        Self {
            facet,
            label: FidesLabel {
                confidentiality: Confidentiality::Public,
                integrity: Integrity::Declassified,
                provenance: lodestone_core::DataProvenance {
                    source: source.into(),
                    captured_at_unix,
                },
                secret_tainted: false,
            },
        }
    }
}

/// Authorized program metadata used to value and filter cross-program opportunities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgramPortfolioProfile {
    /// Canonical program identifier (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Only `active == true` programs may receive cross-program opportunity rankings.
    pub active: bool,
    /// Expected program bounty value `V_prog(B)` in USD (sanitized finite `>= 0.0`).
    pub expected_bounty_usd: f64,
    /// Default first-mover survival probability `P_first_mover` in `[0.0, 1.0]`.
    pub default_first_mover_prob: f64,
    /// Default duplicate/collision probability `p_collision` in `[0.0, 1.0]`.
    pub default_collision_prob: f64,
}

impl ProgramPortfolioProfile {
    /// Creates an active [`ProgramPortfolioProfile`] with conservative default probabilities.
    #[must_use]
    pub fn active(program_id: impl Into<String>, expected_bounty_usd: f64) -> Self {
        Self {
            program_id: program_id.into(),
            active: true,
            expected_bounty_usd: sanitize_nonneg_f64(expected_bounty_usd, 0.0),
            default_first_mover_prob: 0.75,
            default_collision_prob: 0.15,
        }
    }
}

/// Passive public fingerprint submission for an authorized in-scope asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthorizedAssetFingerprint {
    /// Owning authorized program identifier.
    pub program_id: String,
    /// Canonical public asset key (e.g. `"https://api.beta.example"` or `"app.beta.example"`).
    pub asset_canonical: String,
    /// FIDES-labeled passive structural facets observed on this asset.
    pub facets: Vec<LabeledFacet>,
    /// Optional asset-specific first-mover survival probability override in `[0.0, 1.0]`.
    pub first_mover_prob: Option<f64>,
    /// Optional asset-specific collision probability override in `[0.0, 1.0]`.
    pub collision_prob: Option<f64>,
    /// Optional normalized vendor/stack cluster tag for portfolio HHI calculation.
    pub vendor_cluster: Option<String>,
}

/// Cross-program blast-radius query derived from a verified finding class in Program `A`.
///
/// Contains ZERO raw bodies, credentials, or Program `A` engagement evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlastRadiusQuery {
    /// Originating program identifier `A` (strictly excluded from returned opportunities).
    pub source_program_id: String,
    /// Abstract vulnerability class or CWE identifier (e.g. `"CWE-639"`).
    pub source_finding_class: String,
    /// FIDES-labeled public passive structural facets describing the vulnerable stack/skeleton.
    pub source_facets: Vec<LabeledFacet>,
    /// Minimum IDF-weighted cosine similarity threshold in `(0.0, 1.0]` (default `0.15`).
    pub min_similarity: f64,
    /// Maximum ranked opportunities returned (default `32`).
    pub max_results: usize,
}

impl BlastRadiusQuery {
    /// Constructs a query with standard defaults (`min_similarity = 0.15`, `max_results = 32`).
    #[must_use]
    pub fn new(
        source_program_id: impl Into<String>,
        source_finding_class: impl Into<String>,
        source_facets: Vec<LabeledFacet>,
    ) -> Self {
        Self {
            source_program_id: source_program_id.into(),
            source_finding_class: source_finding_class.into(),
            source_facets,
            min_similarity: 0.15,
            max_results: 32,
        }
    }
}

/// Single vendor/stack share contributing to the portfolio Herfindahl-Hirschman Index (`HHI`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VendorConcentrationShare {
    /// Normalized vendor or technology cluster identifier.
    pub vendor_key: String,
    /// Count of active indexed assets attributed to this vendor cluster.
    pub asset_count: usize,
    /// Portfolio share $s_v \in [0.0, 1.0]$.
    pub share: f64,
}

/// Portfolio-level vendor concentration metrics derived via Herfindahl-Hirschman Index (`HHI`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortfolioHhiSummary {
    /// Total active indexed assets included in the concentration distribution.
    pub total_assets: usize,
    /// Distinct vendor/stack clusters observed.
    pub distinct_vendors: usize,
    /// Herfindahl-Hirschman Index $\sum_v s_v^2 \in [0.0, 1.0]$.
    pub hhi: f64,
    /// Effective number of independent vendors $1 / \text{HHI}$ (`0.0` if empty).
    pub effective_vendor_count: f64,
    /// Top vendor clusters sorted by descending share.
    pub top_vendor_shares: Vec<VendorConcentrationShare>,
}

/// Ranked cross-program opportunity in an authorized active program `B != A`.
///
/// Carries zero Program `A` credentials, raw bodies, or engagement evidence, and unconditionally
/// mandates independent scope re-verification, gatekeeper approval, oracle verification, and
/// human-only disclosure handoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossProgramOpportunity {
    /// Target authorized active program identifier (`B != source_program_id`).
    pub target_program_id: String,
    /// Canonical target asset identifier inside Program `B`.
    pub target_asset_canonical: String,
    /// Abstract vulnerability class or CWE tag to investigate independently.
    pub finding_class: String,
    /// Strictly public, declassified, secret-free passive facets that matched.
    pub matched_facets: Vec<FingerprintFacet>,
    /// IDF-weighted cosine affinity $\text{Sim}_{\text{IDF}}(S, a_B) \in [0.0, 1.0]$.
    pub idf_similarity: f64,
    /// Expected bounty value $V_{\text{prog}}(B)$ in USD.
    pub target_program_value_usd: f64,
    /// First-mover survival probability $P_{\text{first\_mover}}(B, a_B) \in [0.0, 1.0]$.
    pub first_mover_prob: f64,
    /// Prior-art collision probability $p_{\text{collision}}(B, a_B) \in [0.0, 1.0]$.
    pub collision_prob: f64,
    /// Expected blast-radius value:
    /// $\text{BlastEV} = \text{Sim}_{\text{IDF}} \cdot V_{\text{prog}}(B) \cdot P_{\text{first\_mover}} \cdot (1 - p_{\text{collision}})$.
    pub blast_ev_usd: f64,
    /// Mandatory fail-closed target scope AST recheck before any probe (`true`).
    pub requires_target_scope_recheck: bool,
    /// Mandatory `BehavioralGatekeeper` approval before any probe (`true`).
    pub requires_gatekeeper_approval: bool,
    /// Mandatory independent 3x+1 blind oracle verification inside Program `B` (`true`).
    pub independent_oracle_required: bool,
    /// Unconditional zero-auto-submission attestation (`true`).
    pub auto_submit_prohibited: bool,
}

impl CrossProgramOpportunity {
    /// Verifies all hard per-program isolation and compliance safety invariants on this opportunity.
    #[must_use]
    pub fn verify_isolation_invariants(&self, source_program_id: &str) -> bool {
        !self
            .target_program_id
            .trim()
            .eq_ignore_ascii_case(source_program_id.trim())
            && !self.target_program_id.trim().is_empty()
            && !self.target_asset_canonical.trim().is_empty()
            && self.requires_target_scope_recheck
            && self.requires_gatekeeper_approval
            && self.independent_oracle_required
            && self.auto_submit_prohibited
            && self.idf_similarity.is_finite()
            && (0.0..=1.0).contains(&self.idf_similarity)
            && self.first_mover_prob.is_finite()
            && (0.0..=1.0).contains(&self.first_mover_prob)
            && self.collision_prob.is_finite()
            && (0.0..=1.0).contains(&self.collision_prob)
            && self.blast_ev_usd.is_finite()
            && self.blast_ev_usd >= 0.0
    }
}

/// Complete cross-program blast-radius correlation report emitted by [`BlastRadiusCorrelator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlastRadiusReport {
    /// Originating program identifier `A` (excluded from all opportunities).
    pub source_program_id: String,
    /// Abstract vulnerability class or CWE tag queried.
    pub finding_class: String,
    /// Number of distinct other active programs evaluated (`B != A`).
    pub evaluated_programs: usize,
    /// Total candidate assets across `B != A` that shared at least one public facet.
    pub matched_assets: usize,
    /// Portfolio vendor-concentration Herfindahl-Hirschman Index (`HHI`) in `[0.0, 1.0]`.
    pub portfolio_hhi: f64,
    /// Effective independent vendor count `1 / HHI` (`0.0` if empty).
    pub effective_vendor_count: f64,
    /// Top vendor clusters contributing to `portfolio_hhi`.
    pub top_vendor_shares: Vec<VendorConcentrationShare>,
    /// Ranked cross-program opportunities sorted by descending `blast_ev_usd`.
    pub opportunities: Vec<CrossProgramOpportunity>,
    /// Always `true` — automated submission is unconditionally prohibited.
    pub auto_submit_prohibited: bool,
}

/// Configuration bounds for [`BlastRadiusCorrelator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlastRadiusConfig {
    /// Maximum unique facets stored per indexed asset (default `64`).
    pub max_facets_per_asset: usize,
    /// Hard upper bound on indexed assets (default `200_000`).
    pub max_indexed_assets: usize,
}

impl Default for BlastRadiusConfig {
    fn default() -> Self {
        Self {
            max_facets_per_asset: DEFAULT_MAX_FACETS_PER_ASSET,
            max_indexed_assets: DEFAULT_MAX_INDEXED_ASSETS,
        }
    }
}

#[derive(Debug, Clone)]
struct IndexedAsset {
    asset_canonical: String,
    facets: BTreeSet<FingerprintFacet>,
    first_mover_prob: Option<f64>,
    collision_prob: Option<f64>,
    resolved_vendor: String,
}

/// In-memory FIDES-gated inverted-index correlator across authorized active programs.
#[derive(Debug, Clone)]
pub struct BlastRadiusCorrelator {
    config: BlastRadiusConfig,
    programs: BTreeMap<String, ProgramPortfolioProfile>,
    assets: BTreeMap<(String, String), IndexedAsset>,
    inverted_index: BTreeMap<FingerprintFacet, BTreeSet<(String, String)>>,
    all_vendor_counts: BTreeMap<String, usize>,
    active_vendor_counts: BTreeMap<String, usize>,
    active_asset_total: usize,
    program_vendor_counts: BTreeMap<String, BTreeMap<String, usize>>,
}

impl Default for BlastRadiusCorrelator {
    fn default() -> Self {
        Self::new()
    }
}

impl BlastRadiusCorrelator {
    /// Creates a new [`BlastRadiusCorrelator`] with default small-pod memory bounds.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(BlastRadiusConfig::default())
    }

    /// Creates a new [`BlastRadiusCorrelator`] with explicit capacity bounds.
    #[must_use]
    pub fn with_config(mut config: BlastRadiusConfig) -> Self {
        config.max_facets_per_asset = config.max_facets_per_asset.clamp(1, 512);
        config.max_indexed_assets = config.max_indexed_assets.max(1);
        Self {
            config,
            programs: BTreeMap::new(),
            assets: BTreeMap::new(),
            inverted_index: BTreeMap::new(),
            all_vendor_counts: BTreeMap::new(),
            active_vendor_counts: BTreeMap::new(),
            active_asset_total: 0,
            program_vendor_counts: BTreeMap::new(),
        }
    }

    /// Returns the number of registered programs.
    #[must_use]
    pub fn program_count(&self) -> usize {
        self.programs.len()
    }

    /// Returns the total number of indexed authorized assets.
    #[must_use]
    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Returns the total number of distinct indexed structural facets.
    #[must_use]
    pub fn facet_count(&self) -> usize {
        self.inverted_index.len()
    }

    /// Registers or updates an authorized program's valuation & active status.
    ///
    /// # Errors
    /// Returns [`BlastRadiusError::InvalidIdentifier`] if `program_id` is blank or contains
    /// secrets/control characters.
    pub fn register_program(
        &mut self,
        mut profile: ProgramPortfolioProfile,
    ) -> Result<(), BlastRadiusError> {
        let pid = validate_clean_program_id("program_id", &profile.program_id)?;
        let was_active = self.programs.get(&pid).is_some_and(|prog| prog.active);
        let now_active = profile.active;
        profile.program_id = pid.clone();
        profile.expected_bounty_usd = sanitize_nonneg_f64(profile.expected_bounty_usd, 0.0);
        profile.default_first_mover_prob = sanitize_unit_f64(profile.default_first_mover_prob, 0.5);
        profile.default_collision_prob = sanitize_unit_f64(profile.default_collision_prob, 0.0);
        self.programs.insert(pid.clone(), profile);

        if was_active != now_active {
            if let Some(prog_vendors) = self.program_vendor_counts.get(&pid) {
                for (vendor, &cnt) in prog_vendors {
                    if now_active {
                        increment_vendor_count(&mut self.active_vendor_counts, vendor, cnt);
                        self.active_asset_total = self.active_asset_total.saturating_add(cnt);
                    } else {
                        decrement_vendor_count(&mut self.active_vendor_counts, vendor, cnt);
                        self.active_asset_total = self.active_asset_total.saturating_sub(cnt);
                    }
                }
            }
        }
        Ok(())
    }

    /// Indexes an authorized asset's strictly public, declassified, secret-free passive facets.
    ///
    /// Re-indexing the same `(program_id, asset_canonical)` atomically replaces its prior facet
    /// postings so stale fingerprints never linger.
    ///
    /// # Errors
    /// Returns:
    /// - [`BlastRadiusError::InvalidIdentifier`] if `program_id`, `asset_canonical`, or
    ///   `vendor_cluster` is empty or fails secret/control hygiene.
    /// - [`BlastRadiusError::FidesRejected`] if ANY facet is not `Confidentiality::Public` +
    ///   `Integrity >= Declassified`.
    /// - [`BlastRadiusError::SecretOrInvalidFacet`] if ANY facet token is empty, oversized,
    ///   malformed, or contains secret/control content.
    /// - [`BlastRadiusError::CapacityExceeded`] if inserting a new asset exceeds `max_indexed_assets`.
    pub fn index_asset(
        &mut self,
        submission: &AuthorizedAssetFingerprint,
    ) -> Result<usize, BlastRadiusError> {
        let pid = validate_clean_program_id("program_id", &submission.program_id)?;
        let asset = validate_clean_asset_canonical(&submission.asset_canonical)?;
        let vendor_cluster = match &submission.vendor_cluster {
            Some(v) => Some(validate_clean_public_token("vendor_cluster", v)?),
            None => None,
        };

        // Fail-closed validation of EVERY facet BEFORE mutating any index state.
        let mut validated = BTreeSet::new();
        for lf in &submission.facets {
            enforce_public_declassified_fides(&lf.label)?;
            let clean_facet = lf.facet.canonicalize_and_validate()?;
            if validated.len() < self.config.max_facets_per_asset {
                validated.insert(clean_facet);
            }
        }

        let key = (pid.clone(), asset.clone());
        let is_new = !self.assets.contains_key(&key);
        if is_new && self.assets.len() >= self.config.max_indexed_assets {
            return Err(BlastRadiusError::CapacityExceeded {
                limit: self.config.max_indexed_assets,
            });
        }

        let resolved_vendor = vendor_cluster
            .or_else(|| {
                validated
                    .iter()
                    .find_map(FingerprintFacet::inferred_vendor_key)
            })
            .unwrap_or_else(|| "unclassified".to_owned());
        let is_active_prog = self.programs.get(&pid).is_some_and(|prog| prog.active);

        // Remove previous postings and vendor counts if updating an existing asset.
        if let Some(prev) = self.assets.remove(&key) {
            for old_facet in prev.facets {
                if let Some(postings) = self.inverted_index.get_mut(&old_facet) {
                    postings.remove(&key);
                    if postings.is_empty() {
                        self.inverted_index.remove(&old_facet);
                    }
                }
            }
            decrement_vendor_count(&mut self.all_vendor_counts, &prev.resolved_vendor, 1);
            if let Some(prog_vendors) = self.program_vendor_counts.get_mut(&pid) {
                decrement_vendor_count(prog_vendors, &prev.resolved_vendor, 1);
                if prog_vendors.is_empty() {
                    self.program_vendor_counts.remove(&pid);
                }
            }
            if is_active_prog {
                decrement_vendor_count(&mut self.active_vendor_counts, &prev.resolved_vendor, 1);
                self.active_asset_total = self.active_asset_total.saturating_sub(1);
            }
        }

        let facet_len = validated.len();
        for facet in &validated {
            self.inverted_index
                .entry(facet.clone())
                .or_default()
                .insert(key.clone());
        }

        increment_vendor_count(&mut self.all_vendor_counts, &resolved_vendor, 1);
        increment_vendor_count(
            self.program_vendor_counts.entry(pid).or_default(),
            &resolved_vendor,
            1,
        );
        if is_active_prog {
            increment_vendor_count(&mut self.active_vendor_counts, &resolved_vendor, 1);
            self.active_asset_total = self.active_asset_total.saturating_add(1);
        }

        self.assets.insert(
            key,
            IndexedAsset {
                asset_canonical: asset,
                facets: validated,
                first_mover_prob: submission
                    .first_mover_prob
                    .map(|p| sanitize_unit_f64(p, 0.5)),
                collision_prob: submission.collision_prob.map(|p| sanitize_unit_f64(p, 0.0)),
                resolved_vendor,
            },
        );
        Ok(facet_len)
    }

    /// Computes portfolio vendor-concentration Herfindahl-Hirschman Index (`HHI`) across all
    /// indexed assets belonging to active programs (or all indexed assets if no programs have
    /// been explicitly registered as inactive) in `O(V_vendors)` time using incrementally
    /// maintained vendor counts.
    #[must_use]
    pub fn portfolio_hhi(&self) -> PortfolioHhiSummary {
        let (counts, total_assets) = if self.programs.is_empty() {
            (&self.all_vendor_counts, self.assets.len())
        } else {
            (&self.active_vendor_counts, self.active_asset_total)
        };

        if total_assets == 0 {
            return PortfolioHhiSummary {
                total_assets: 0,
                distinct_vendors: 0,
                hhi: 0.0,
                effective_vendor_count: 0.0,
                top_vendor_shares: Vec::new(),
            };
        }

        let denom = total_assets as f64;
        let distinct_vendors = counts.len();
        let mut hhi = 0.0_f64;
        // Because `counts` is a `BTreeMap`, keys are visited in strictly ascending lexicographical
        // order. Maintaining a sorted top-16 slice therefore needs only `count > top[15].1` to
        // replace the lowest slot (ties always favor the earlier, lexicographically smaller key).
        let mut top: Vec<(&str, usize)> = Vec::with_capacity(16);

        for (vendor_key, &asset_count) in counts {
            let share = (asset_count as f64) / denom;
            hhi += share * share;
            if top.len() < 16 {
                let pos = top
                    .iter()
                    .position(|&(_, c)| asset_count > c)
                    .unwrap_or(top.len());
                top.insert(pos, (vendor_key.as_str(), asset_count));
            } else if let Some(&(_, min_top_count)) = top.last() {
                if asset_count > min_top_count {
                    top.pop();
                    let pos = top
                        .iter()
                        .position(|&(_, c)| asset_count > c)
                        .unwrap_or(top.len());
                    top.insert(pos, (vendor_key.as_str(), asset_count));
                }
            }
        }

        let hhi = hhi.clamp(0.0, 1.0);
        let effective_vendor_count = if hhi > 1e-12 { 1.0 / hhi } else { 0.0 };
        let top_vendor_shares = top
            .into_iter()
            .map(|(vendor_key, asset_count)| VendorConcentrationShare {
                vendor_key: vendor_key.to_owned(),
                asset_count,
                share: (asset_count as f64) / denom,
            })
            .collect();

        PortfolioHhiSummary {
            total_assets,
            distinct_vendors,
            hhi,
            effective_vendor_count,
            top_vendor_shares,
        }
    }

    /// Correlates a FIDES-verified public structural query from Program `A` against all other
    /// active authorized programs `B != A` using `O(k log P)` inverted-index lookups and
    /// IDF-weighted cosine similarity, ranking opportunities by `BlastEV(B, a_B)`.
    ///
    /// # Errors
    /// Returns [`BlastRadiusError::InvalidIdentifier`], [`BlastRadiusError::FidesRejected`], or
    /// [`BlastRadiusError::SecretOrInvalidFacet`] if the query fails fail-closed hygiene or FIDES
    /// validation.
    pub fn correlate(
        &self,
        query: &BlastRadiusQuery,
    ) -> Result<BlastRadiusReport, BlastRadiusError> {
        const { assert!(BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED) };

        let source_pid = validate_clean_program_id("source_program_id", &query.source_program_id)?;
        let finding_class =
            validate_clean_public_token("source_finding_class", &query.source_finding_class)?;
        let min_sim = sanitize_unit_f64(query.min_similarity, 0.15).max(1e-6);
        let max_results = query.max_results.clamp(1, 512);

        // Enforce strict FIDES Public + >= Declassified + SecretRedactor gate on ALL query facets.
        let mut query_facets = BTreeSet::new();
        for lf in &query.source_facets {
            enforce_public_declassified_fides(&lf.label)?;
            let clean = lf.facet.canonicalize_and_validate()?;
            query_facets.insert(clean);
        }

        let hhi_summary = self.portfolio_hhi();
        let evaluated_programs = self
            .programs
            .values()
            .filter(|p| p.active && p.program_id != source_pid)
            .count();

        if query_facets.is_empty() {
            return Ok(BlastRadiusReport {
                source_program_id: source_pid,
                finding_class,
                evaluated_programs,
                matched_assets: 0,
                portfolio_hhi: hhi_summary.hhi,
                effective_vendor_count: hhi_summary.effective_vendor_count,
                top_vendor_shares: hhi_summary.top_vendor_shares,
                opportunities: Vec::new(),
                auto_submit_prohibited: BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
            });
        }

        // Compute IDF weights and collect candidate assets strictly from active programs B != A
        // via O(k log P) inverted-index postings lookup.
        let total_docs = self.assets.len().max(1) as f64;
        let mut query_weights: BTreeMap<FingerprintFacet, f64> = BTreeMap::new();
        let mut query_norm_sq = 0.0_f64;
        let mut candidate_hits: BTreeMap<(String, String), Vec<FingerprintFacet>> = BTreeMap::new();

        for qf in &query_facets {
            let df = self.inverted_index.get(qf).map_or(0, BTreeSet::len) as f64;
            let w = self.facet_weight_with_df(qf, total_docs, df);
            query_weights.insert(qf.clone(), w);
            query_norm_sq += w * w;

            if let Some(postings) = self.inverted_index.get(qf) {
                for (pid, asset_key) in postings {
                    if *pid == source_pid {
                        continue;
                    }
                    let Some(prog) = self.programs.get(pid) else {
                        continue;
                    };
                    if !prog.active {
                        continue;
                    }
                    candidate_hits
                        .entry((pid.clone(), asset_key.clone()))
                        .or_default()
                        .push(qf.clone());
                }
            }
        }

        let query_norm = query_norm_sq.sqrt();
        let matched_assets = candidate_hits.len();
        let mut opportunities = Vec::with_capacity(matched_assets);

        if query_norm > 0.0 {
            for ((pid, asset_key), mut matched_facets) in candidate_hits {
                let Some(asset) = self.assets.get(&(pid.clone(), asset_key.clone())) else {
                    continue;
                };
                let Some(prog) = self.programs.get(&pid) else {
                    continue;
                };
                if !prog.active || pid == source_pid {
                    continue;
                }

                // Compute asset L2 norm over its IDF-weighted facets.
                let mut asset_norm_sq = 0.0_f64;
                for af in &asset.facets {
                    let df = self.inverted_index.get(af).map_or(0, BTreeSet::len) as f64;
                    let w = self.facet_weight_with_df(af, total_docs, df);
                    asset_norm_sq += w * w;
                }
                let asset_norm = asset_norm_sq.sqrt();
                if asset_norm <= 0.0 {
                    continue;
                }

                let mut dot = 0.0_f64;
                for mf in &matched_facets {
                    let w = query_weights.get(mf).copied().unwrap_or(0.0);
                    dot += w * w;
                }
                let idf_similarity = (dot / (query_norm * asset_norm)).clamp(0.0, 1.0);
                if !idf_similarity.is_finite() || idf_similarity < min_sim {
                    continue;
                }

                let v_prog = sanitize_nonneg_f64(prog.expected_bounty_usd, 0.0);
                let p_first = asset
                    .first_mover_prob
                    .unwrap_or(prog.default_first_mover_prob);
                let p_coll = asset.collision_prob.unwrap_or(prog.default_collision_prob);
                let blast_ev_usd =
                    sanitize_nonneg_f64(idf_similarity * v_prog * p_first * (1.0 - p_coll), 0.0);

                matched_facets.sort();
                matched_facets.dedup();

                opportunities.push(CrossProgramOpportunity {
                    target_program_id: pid,
                    target_asset_canonical: asset.asset_canonical.clone(),
                    finding_class: finding_class.clone(),
                    matched_facets,
                    idf_similarity,
                    target_program_value_usd: v_prog,
                    first_mover_prob: p_first,
                    collision_prob: p_coll,
                    blast_ev_usd,
                    requires_target_scope_recheck: true,
                    requires_gatekeeper_approval: true,
                    independent_oracle_required: true,
                    auto_submit_prohibited: BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
                });
            }
        }

        opportunities.sort_by(|a, b| {
            b.blast_ev_usd
                .total_cmp(&a.blast_ev_usd)
                .then_with(|| b.idf_similarity.total_cmp(&a.idf_similarity))
                .then_with(|| a.target_program_id.cmp(&b.target_program_id))
                .then_with(|| a.target_asset_canonical.cmp(&b.target_asset_canonical))
        });
        opportunities.truncate(max_results);

        Ok(BlastRadiusReport {
            source_program_id: source_pid,
            finding_class,
            evaluated_programs,
            matched_assets,
            portfolio_hhi: hhi_summary.hhi,
            effective_vendor_count: hhi_summary.effective_vendor_count,
            top_vendor_shares: hhi_summary.top_vendor_shares,
            opportunities,
            auto_submit_prohibited: BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
        })
    }

    fn facet_weight_with_df(&self, facet: &FingerprintFacet, total_docs: f64, df: f64) -> f64 {
        let idf = (1.0 + (total_docs + 1.0) / (df + 1.0)).ln();
        let w = facet.specificity_weight() * idf;
        if w.is_finite() && w > 0.0 {
            w
        } else {
            0.0
        }
    }
}

fn enforce_public_declassified_fides(label: &FidesLabel) -> Result<(), BlastRadiusError> {
    if label.confidentiality != Confidentiality::Public {
        return Err(BlastRadiusError::FidesRejected(format!(
            "confidentiality `{:?}` is forbidden in cross-program index (strictly requires Public)",
            label.confidentiality
        )));
    }
    if label.integrity < Integrity::Declassified {
        return Err(BlastRadiusError::FidesRejected(format!(
            "integrity `{:?}` is below Declassified threshold",
            label.integrity
        )));
    }
    Ok(())
}

fn increment_vendor_count(counts: &mut BTreeMap<String, usize>, vendor: &str, delta: usize) {
    if delta == 0 {
        return;
    }
    if let Some(existing) = counts.get_mut(vendor) {
        *existing = existing.saturating_add(delta);
    } else {
        counts.insert(vendor.to_owned(), delta);
    }
}

fn decrement_vendor_count(counts: &mut BTreeMap<String, usize>, vendor: &str, delta: usize) {
    if delta == 0 {
        return;
    }
    let remove = if let Some(existing) = counts.get_mut(vendor) {
        *existing = existing.saturating_sub(delta);
        *existing == 0
    } else {
        false
    };
    if remove {
        counts.remove(vendor);
    }
}

fn validate_clean_program_id(field: &str, raw: &str) -> Result<String, BlastRadiusError> {
    // Validate secrets on original case BEFORE lowercasing so uppercase credential prefixes
    // (e.g. AWS keys) are never masked by normalization.
    let clean = validate_clean_identifier(field, raw)?;
    Ok(clean.to_ascii_lowercase())
}

fn validate_clean_identifier(field: &str, raw: &str) -> Result<String, BlastRadiusError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_FACET_VALUE_BYTES {
        return Err(BlastRadiusError::InvalidIdentifier(format!(
            "{field} must be 1..={MAX_FACET_VALUE_BYTES} bytes"
        )));
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(BlastRadiusError::InvalidIdentifier(format!(
            "{field} contains forbidden control characters"
        )));
    }
    if contains_secret_or_escape(trimmed) {
        return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
            "{field} failed SecretRedactor/disclosure hygiene check"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_clean_asset_canonical(raw: &str) -> Result<String, BlastRadiusError> {
    let clean = validate_clean_identifier("asset_canonical", raw)?;
    // Canonical public asset identifiers must never embed query strings, fragments, or userinfo.
    if clean.contains('?') || clean.contains('#') || clean.contains('@') {
        return Err(BlastRadiusError::SecretOrInvalidFacet(
            "asset_canonical must not contain query strings, fragments, or URL userinfo".into(),
        ));
    }
    Ok(clean)
}

fn validate_clean_public_token(field: &str, raw: &str) -> Result<String, BlastRadiusError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_FACET_VALUE_BYTES {
        return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
            "{field} must be 1..={MAX_FACET_VALUE_BYTES} bytes"
        )));
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
            "{field} contains forbidden control bytes"
        )));
    }
    if contains_secret_or_escape(trimmed) {
        return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
            "{field} triggered SecretRedactor/disclosure hygiene rejection"
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn validate_clean_hash_token(field: &str, raw: &str) -> Result<String, BlastRadiusError> {
    let clean = validate_clean_public_token(field, raw)?;
    // Accept hex digests (16..=128 hex chars) or `blake3:<hex>` / `sha256:<hex>` prefixed digests.
    let hex_part = clean
        .strip_prefix("blake3:")
        .or_else(|| clean.strip_prefix("sha256:"))
        .unwrap_or(&clean);
    if hex_part.len() < 16
        || hex_part.len() > 128
        || !hex_part.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(BlastRadiusError::SecretOrInvalidFacet(format!(
            "{field} must be a 16..=128 char hex digest"
        )));
    }
    Ok(clean)
}

fn unconditional_secret_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        // Unconditional linear-time `O(n)` boundary-free detector covering all credential
        // prefixes, private-key blocks, URI credentials, and unspaced query/kv secret keys
        // regardless of `_` presence, non-ASCII prefixes, or alphanumeric adjacency.
        Regex::new(concat!(
            r"(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}",
            r"|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}",
            r"|github_pat_[A-Za-z0-9_]{16,}",
            r"|glpat-[A-Za-z0-9_-]{16,}",
            r"|sk-(?:proj|svcacct|ant|admin|none)-[A-Za-z0-9_-]{12,}",
            r"|(?:^|[^a-zA-Z])sk-[A-Za-z0-9_-]{24,}",
            r"|sk-[A-Za-z0-9_]{24,}",
            r"|(?:sk|rk|pk)[_-](?:live|test)[_-][A-Za-z0-9_-]{8,}",
            r"|xox[baprs]-[A-Za-z0-9-]{12,}",
            r"|AIza[0-9A-Za-z_-]{20,}",
            r"|(?:hf|gsk)_[A-Za-z0-9]{20,}",
            r"|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.",
            r"|(?i:-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----)",
            r"|://[^\s/:@]*:[^\s/@]+@",
            r#"|(?i:(?:api[_-]?key|apikey|subscription[_-]?key|access[_-]?token|client[_-]?secret|client[_-]?assertion|refresh[_-]?token|id[_-]?token|auth[_-]?token|secret[_-]?key|private[_-]?key|session[_-]?id|session[_-]?token|csrf[_-]?token|xsrf[_-]?token|mcp[_-]?token|amz[_-]?security[_-]?token|private[_-]?token|password|passwd|pwd|secret|token|sig|signature|jwt)["']?[ \t]*[=:][ \t]*["']?[^\s&'"<>]{4,})"#,
        ))
        .ok()
    })
    .as_ref()
}

fn contains_secret_or_escape(value: &str) -> bool {
    if sanitize_ansi_cwe150(value) != value {
        return true;
    }
    if unconditional_secret_regex().is_some_and(|re| re.is_match(value)) {
        return true;
    }
    let redactor = SecretRedactor::new();
    if redactor.scrub(value) != value || scrub_for_disclosure(value) != value {
        return true;
    }
    if value.contains('_') {
        let spaced = value.replace('_', " ");
        if redactor.scrub(&spaced) != spaced || scrub_for_disclosure(&spaced) != spaced {
            return true;
        }
    }
    // Reject inline authorization/cookie headers or PEM headers unconditionally.
    let lower = value.to_ascii_lowercase();
    lower.contains("bearer ")
        || lower.contains("authorization:")
        || lower.contains("cookie:")
        || lower.contains("set-cookie:")
        || lower.contains("-----begin ")
}

fn sanitize_nonneg_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        fallback.max(0.0)
    }
}

fn sanitize_unit_f64(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use lodestone_core::{tag_skeleton_simhash64, DataProvenance};
    use proptest::prelude::*;

    use super::*;

    fn public_facet(f: FingerprintFacet) -> LabeledFacet {
        LabeledFacet::public_declassified(f, "passive:test", 1_700_000_000)
    }

    #[test]
    fn fides_gate_unconditionally_rejects_restricted_internal_low_and_secret_tokens() {
        let mut corr = BlastRadiusCorrelator::new();
        corr.register_program(ProgramPortfolioProfile::active("h1:alpha", 5_000.0))
            .expect("register alpha");

        let mk_label = |c: Confidentiality, i: Integrity| FidesLabel {
            confidentiality: c,
            integrity: i,
            provenance: DataProvenance {
                source: "test".into(),
                captured_at_unix: 1_700_000_000,
            },
            secret_tainted: false,
        };

        // 1. Confidentiality::Restricted rejected on index AND correlate.
        let restricted = LabeledFacet::new(
            FingerprintFacet::TechCpeVersion("cpe:2.3:a:nginx:nginx:1.25.3".into()),
            mk_label(Confidentiality::Restricted, Integrity::High),
        );
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:alpha".into(),
                asset_canonical: "api.alpha.test".into(),
                facets: vec![restricted.clone()],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::FidesRejected(_))
        ));
        assert!(matches!(
            corr.correlate(&BlastRadiusQuery::new(
                "h1:alpha",
                "CWE-639",
                vec![restricted]
            )),
            Err(BlastRadiusError::FidesRejected(_))
        ));

        // 2. Confidentiality::Internal rejected.
        let internal = LabeledFacet::new(
            FingerprintFacet::TechCpeVersion("cpe:2.3:a:nginx:nginx:1.25.3".into()),
            mk_label(Confidentiality::Internal, Integrity::High),
        );
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:alpha".into(),
                asset_canonical: "api.alpha.test".into(),
                facets: vec![internal],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::FidesRejected(_))
        ));

        // 3. Integrity::Low (un-declassified raw bytes) rejected.
        let raw_low = LabeledFacet::new(
            FingerprintFacet::TechCpeVersion("cpe:2.3:a:nginx:nginx:1.25.3".into()),
            mk_label(Confidentiality::Public, Integrity::Low),
        );
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:alpha".into(),
                asset_canonical: "api.alpha.test".into(),
                facets: vec![raw_low],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::FidesRejected(_))
        ));

        // 4. Secret-bearing tokens (GitHub PAT, Bearer token, API key, ANSI escape, and
        //    underscore-embedded AWS/GitHub/Stripe secrets bypassing `\b`) rejected!
        let gh_tok = ["ghp", "1234567890abcdefghijklmnopqrstuv1234"].join("_");
        let stripe_tok = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let synthetic_sk_dash = ["sk", "live", "supersecret999999"].join("-");
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let jwt_tok = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxIn0",
            "abcdefghijklmnop",
        ]
        .join(".");
        for secret_val in [
            gh_tok.clone(),
            format!("Bearer {jwt_tok}"),
            format!("x-api-key: {synthetic_sk_dash}"),
            "token=supersecrettoken123456".into(),
            "nginx\x1b[31m1.25".into(),
            "nginx\0evil".into(),
            format!("cpe:2.3:a:acme:my_{aws_tok}:1.0"),
            format!("cpe:2.3:a:acme:my_{aws_tok}_v1:1.0"),
            format!("svc_{gh_tok}.example"),
            format!("prod_{stripe_tok}"),
            format!("prod_{stripe_tok}_v2"),
        ] {
            let bad = public_facet(FingerprintFacet::TechCpeVersion(secret_val.clone()));
            assert!(
                matches!(
                    corr.index_asset(&AuthorizedAssetFingerprint {
                        program_id: "h1:alpha".into(),
                        asset_canonical: "api.alpha.test".into(),
                        facets: vec![bad],
                        first_mover_prob: None,
                        collision_prob: None,
                        vendor_cluster: None,
                    }),
                    Err(BlastRadiusError::SecretOrInvalidFacet(_))
                ),
                "secret/malformed token `{secret_val}` must be rejected fail-closed"
            );
        }

        // 5. Invalid BodySimHashBand index >= 4 rejected.
        let bad_band = public_facet(FingerprintFacet::BodySimHashBand {
            band: 4,
            bits: 0x1234,
        });
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:alpha".into(),
                asset_canonical: "api.alpha.test".into(),
                facets: vec![bad_band],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::SecretOrInvalidFacet(_))
        ));

        // Index remained cleanly empty after all rejected submissions (atomic fail-closed).
        assert_eq!(corr.asset_count(), 0);
        assert_eq!(corr.facet_count(), 0);
    }

    #[test]
    fn cross_program_correlator_ranks_by_idf_blast_ev_isolates_source_and_computes_hhi() {
        let mut corr = BlastRadiusCorrelator::new();

        // Register 3 active programs + 1 inactive program.
        corr.register_program(ProgramPortfolioProfile {
            program_id: "h1:source_a".into(),
            active: true,
            expected_bounty_usd: 4_000.0,
            default_first_mover_prob: 0.80,
            default_collision_prob: 0.10,
        })
        .expect("reg a");
        corr.register_program(ProgramPortfolioProfile {
            program_id: "h1:target_b_high_ev".into(),
            active: true,
            expected_bounty_usd: 10_000.0,
            default_first_mover_prob: 0.90,
            default_collision_prob: 0.10,
        })
        .expect("reg b");
        corr.register_program(ProgramPortfolioProfile {
            program_id: "h1:target_c_common".into(),
            active: true,
            expected_bounty_usd: 2_000.0,
            default_first_mover_prob: 0.50,
            default_collision_prob: 0.40,
        })
        .expect("reg c");
        corr.register_program(ProgramPortfolioProfile {
            program_id: "h1:inactive_d".into(),
            active: false,
            expected_bounty_usd: 50_000.0,
            default_first_mover_prob: 1.0,
            default_collision_prob: 0.0,
        })
        .expect("reg d");

        let rare_openapi = hash_public_skeleton("openapi", "/v2/billing/export:{id}:get");
        let common_cpe = "cpe:2.3:a:nginx:nginx:1.25.3".to_owned();
        let sim =
            tag_skeleton_simhash64("<html><body><main><form><input/></form></main></body></html>");
        let bands = body_simhash_bands(sim);

        // Source program A asset (must NEVER appear in its own correlation results).
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:source_a".into(),
            asset_canonical: "https://app.alpha.test".into(),
            facets: vec![
                public_facet(FingerprintFacet::OpenApiSkeletonHash(rare_openapi.clone())),
                public_facet(FingerprintFacet::TechCpeVersion(common_cpe.clone())),
                public_facet(bands[0].clone()),
                public_facet(bands[1].clone()),
                public_facet(bands[2].clone()),
                public_facet(bands[3].clone()),
            ],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("vendor-a".into()),
        })
        .expect("index a");

        // Active Program B shares the RARE OpenAPI skeleton + CPE + SimHash bands.
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:target_b_high_ev".into(),
            asset_canonical: "https://billing.beta.test".into(),
            facets: vec![
                public_facet(FingerprintFacet::OpenApiSkeletonHash(rare_openapi.clone())),
                public_facet(FingerprintFacet::TechCpeVersion(common_cpe.clone())),
                public_facet(bands[0].clone()),
                public_facet(bands[1].clone()),
                public_facet(bands[2].clone()),
                public_facet(bands[3].clone()),
            ],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("vendor-a".into()),
        })
        .expect("index b");

        // Active Program C shares ONLY common nginx CPE.
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:target_c_common".into(),
            asset_canonical: "https://edge.gamma.test".into(),
            facets: vec![
                public_facet(FingerprintFacet::TechCpeVersion(common_cpe.clone())),
                public_facet(FingerprintFacet::TlsOrCnamePattern(
                    "*.edge-cdn.test".into(),
                )),
            ],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("vendor-b".into()),
        })
        .expect("index c");

        // Inactive Program D shares everything, yet MUST be excluded because `active == false`.
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:inactive_d".into(),
            asset_canonical: "https://dead.delta.test".into(),
            facets: vec![
                public_facet(FingerprintFacet::OpenApiSkeletonHash(rare_openapi.clone())),
                public_facet(FingerprintFacet::TechCpeVersion(common_cpe.clone())),
            ],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("vendor-c".into()),
        })
        .expect("index d");

        let report = corr
            .correlate(&BlastRadiusQuery::new(
                "h1:source_a",
                "CWE-639",
                vec![
                    public_facet(FingerprintFacet::OpenApiSkeletonHash(rare_openapi)),
                    public_facet(FingerprintFacet::TechCpeVersion(common_cpe)),
                    public_facet(bands[0].clone()),
                    public_facet(bands[1].clone()),
                    public_facet(bands[2].clone()),
                    public_facet(bands[3].clone()),
                ],
            ))
            .expect("correlate");

        assert!(report.auto_submit_prohibited);
        assert_eq!(report.evaluated_programs, 2);
        assert_eq!(report.opportunities.len(), 2);

        // Source program A and inactive program D MUST NOT appear!
        assert!(report
            .opportunities
            .iter()
            .all(|o| o.verify_isolation_invariants("h1:source_a")));
        assert!(report
            .opportunities
            .iter()
            .all(|o| o.target_program_id != "h1:inactive_d"));

        // Exact match Program B outranks partial-match Program C.
        let top = &report.opportunities[0];
        let second = &report.opportunities[1];
        assert_eq!(top.target_program_id, "h1:target_b_high_ev");
        assert!((top.idf_similarity - 1.0).abs() < 1e-12);
        let expected_ev_b = 1.0 * 10_000.0 * 0.90 * (1.0 - 0.10);
        assert!((top.blast_ev_usd - expected_ev_b).abs() < 1e-9);
        assert!(top.blast_ev_usd > second.blast_ev_usd);

        // HHI over 3 active assets (2 in vendor-a, 1 in vendor-b): (2/3)^2 + (1/3)^2 = 5/9.
        let expected_hhi = (2.0_f64 / 3.0).powi(2) + (1.0_f64 / 3.0).powi(2);
        assert!((report.portfolio_hhi - expected_hhi).abs() < 1e-12);
        assert!((report.effective_vendor_count - (9.0 / 5.0)).abs() < 1e-12);
    }

    #[test]
    fn reindexing_asset_replaces_stale_facets_and_handles_nan_or_empty_gracefully() {
        let mut corr = BlastRadiusCorrelator::new();
        assert_eq!(corr.portfolio_hhi().hhi, 0.0);

        corr.register_program(ProgramPortfolioProfile {
            program_id: "h1:p1".into(),
            active: true,
            expected_bounty_usd: f64::NAN,
            default_first_mover_prob: f64::INFINITY,
            default_collision_prob: -5.0,
        })
        .expect("reg p1");
        corr.register_program(ProgramPortfolioProfile::active("h1:p2", 3_000.0))
            .expect("reg p2");

        let h_old = hash_public_skeleton("js", "old_bundle");
        let h_new = hash_public_skeleton("js", "new_bundle");
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:p2".into(),
            asset_canonical: "cdn.p2.test".into(),
            facets: vec![public_facet(FingerprintFacet::JsChunkHash(h_old.clone()))],
            first_mover_prob: Some(f64::NAN),
            collision_prob: Some(f64::INFINITY),
            vendor_cluster: None,
        })
        .expect("index old");
        // Re-index replacing old facet with new facet.
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:p2".into(),
            asset_canonical: "cdn.p2.test".into(),
            facets: vec![public_facet(FingerprintFacet::JsChunkHash(h_new.clone()))],
            first_mover_prob: Some(0.8),
            collision_prob: Some(0.1),
            vendor_cluster: None,
        })
        .expect("reindex new");

        // Stale facet must no longer match!
        let stale_rep = corr
            .correlate(&BlastRadiusQuery::new(
                "h1:p1",
                "CWE-79",
                vec![public_facet(FingerprintFacet::JsChunkHash(h_old))],
            ))
            .expect("stale correlate");
        assert!(stale_rep.opportunities.is_empty());

        let fresh_rep = corr
            .correlate(&BlastRadiusQuery::new(
                "h1:p1",
                "CWE-79",
                vec![public_facet(FingerprintFacet::JsChunkHash(h_new))],
            ))
            .expect("fresh correlate");
        assert_eq!(fresh_rep.opportunities.len(), 1);
        assert!(fresh_rep.opportunities[0].blast_ev_usd.is_finite());
    }

    #[test]
    fn all_six_facets_capacity_cap_and_zero_program_a_leakage_in_serialized_opportunities() {
        let mut corr = BlastRadiusCorrelator::with_config(BlastRadiusConfig {
            max_facets_per_asset: 16,
            max_indexed_assets: 2,
        });
        corr.register_program(ProgramPortfolioProfile::active("h1:prog_a", 1_000.0))
            .expect("reg a");
        corr.register_program(ProgramPortfolioProfile::active("h1:prog_b", 8_000.0))
            .expect("reg b");

        let gql_hash = hash_public_skeleton("graphql", "type Query { invoice(id: ID!): Invoice }");
        let js_hash = hash_public_skeleton("js", "chunk:checkout-v4");
        let oapi_hash = hash_public_skeleton("openapi", "/v1/invoices/{id}:get");
        let bands = body_simhash_bands(0xDEAD_BEEF_CAFE_BABE);

        let all_six = vec![
            public_facet(FingerprintFacet::TechCpeVersion(
                "cpe:2.3:a:acme:gateway:2.1.0".into(),
            )),
            public_facet(FingerprintFacet::JsChunkHash(js_hash)),
            public_facet(FingerprintFacet::OpenApiSkeletonHash(oapi_hash)),
            public_facet(FingerprintFacet::GraphQlTypeHash(gql_hash)),
            public_facet(FingerprintFacet::TlsOrCnamePattern(
                "*.edge-partner.example".into(),
            )),
            public_facet(bands[0].clone()),
        ];

        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:prog_a".into(),
            asset_canonical: "secret-internal-a.prog-a.test".into(),
            facets: all_six.clone(),
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: None,
        })
        .expect("index a");
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "h1:prog_b".into(),
            asset_canonical: "public-api.prog-b.test".into(),
            facets: all_six.clone(),
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: None,
        })
        .expect("index b");

        // Capacity cap of 2 rejects a 3rd distinct asset fail-closed.
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:prog_b".into(),
                asset_canonical: "overflow.prog-b.test".into(),
                facets: all_six.clone(),
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::CapacityExceeded { limit: 2 })
        ));

        let rep = corr
            .correlate(&BlastRadiusQuery::new("h1:prog_a", "CWE-639", all_six))
            .expect("correlate");
        assert_eq!(rep.opportunities.len(), 1);
        assert_eq!(rep.opportunities[0].matched_facets.len(), 6);
        let opp_json = serde_json::to_string(&rep.opportunities).expect("serialize opportunities");
        assert!(
            !opp_json.contains("secret-internal-a.prog-a.test"),
            "Program A asset identifier leaked into Program B opportunities: {opp_json}"
        );
        assert!(
            !opp_json.contains("h1:prog_a"),
            "Program A ID leaked into Program B opportunities: {opp_json}"
        );

        // Asset canonical with embedded query/userinfo/fragment must be rejected fail-closed.
        for bad_asset in [
            "https://user:pass@app.prog-b.test/v1",
            "https://app.prog-b.test/v1?api_key=short",
            "https://app.prog-b.test/v1#frag",
        ] {
            assert!(matches!(
                corr.index_asset(&AuthorizedAssetFingerprint {
                    program_id: "h1:prog_b".into(),
                    asset_canonical: bad_asset.into(),
                    facets: vec![],
                    first_mover_prob: None,
                    collision_prob: None,
                    vendor_cluster: None,
                }),
                Err(BlastRadiusError::SecretOrInvalidFacet(_))
            ));
        }
    }

    proptest! {
        #[test]
        fn proptest_hhi_bounded_in_unit_interval_and_opportunities_preserve_isolation(
            vendor_counts in prop::collection::vec(1usize..=8usize, 1..=6),
            bounty_b in 0.0_f64..25_000.0_f64,
            first_mover in 0.0_f64..1.0_f64,
            collision in 0.0_f64..1.0_f64,
            simhash in any::<u64>(),
        ) {
            let mut corr = BlastRadiusCorrelator::new();
            corr.register_program(ProgramPortfolioProfile::active("h1:src", 2_000.0))
                .expect("reg src");
            corr.register_program(ProgramPortfolioProfile {
                program_id: "h1:dst".into(),
                active: true,
                expected_bounty_usd: bounty_b,
                default_first_mover_prob: first_mover,
                default_collision_prob: collision,
            })
            .expect("reg dst");

            let bands = body_simhash_bands(simhash);
            let mut asset_idx = 0usize;
            for (v_idx, cnt) in vendor_counts.iter().enumerate() {
                for _ in 0..*cnt {
                    let pid = if asset_idx == 0 { "h1:src" } else { "h1:dst" };
                    corr.index_asset(&AuthorizedAssetFingerprint {
                        program_id: pid.into(),
                        asset_canonical: format!("asset-{asset_idx}.example.test"),
                        facets: bands.iter().cloned().map(public_facet).collect(),
                        first_mover_prob: None,
                        collision_prob: None,
                        vendor_cluster: Some(format!("vendor-{v_idx}")),
                    })
                    .expect("index");
                    asset_idx += 1;
                }
            }

            let hhi = corr.portfolio_hhi();
            let k = vendor_counts.len() as f64;
            prop_assert!(hhi.hhi.is_finite());
            prop_assert!(hhi.hhi >= (1.0 / k) - 1e-12);
            prop_assert!(hhi.hhi <= 1.0 + 1e-12);

            let report = corr
                .correlate(&BlastRadiusQuery::new(
                    "h1:src",
                    "CWE-639",
                    bands.into_iter().map(public_facet).collect(),
                ))
                .expect("correlate");
            prop_assert!(report.auto_submit_prohibited);
            for opp in &report.opportunities {
                prop_assert!(opp.verify_isolation_invariants("h1:src"));
                prop_assert_ne!(&opp.target_program_id, "h1:src");
            }
        }
    }

    #[test]
    fn invalid_identifier_and_secret_identifier_rejection_coverage() {
        let mut corr = BlastRadiusCorrelator::new();
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].join("");
        let oversized = "a".repeat(MAX_FACET_VALUE_BYTES + 1);

        // Blank, whitespace, oversized, and control-char program_id -> InvalidIdentifier.
        for bad_pid in [
            "",
            "   \t  ",
            oversized.as_str(),
            "h1:acme\x07",
            "h1:acme\x7f",
        ] {
            assert!(
                matches!(
                    corr.register_program(ProgramPortfolioProfile::active(bad_pid, 1_000.0)),
                    Err(BlastRadiusError::InvalidIdentifier(_))
                ),
                "expected InvalidIdentifier for register_program({bad_pid:?})"
            );
            assert!(
                matches!(
                    corr.correlate(&BlastRadiusQuery::new(bad_pid, "CWE-639", vec![])),
                    Err(BlastRadiusError::InvalidIdentifier(_))
                ),
                "expected InvalidIdentifier for correlate({bad_pid:?})"
            );
        }

        // Blank, oversized, and control-char asset_canonical -> InvalidIdentifier.
        for bad_asset in [
            "",
            "   ",
            oversized.as_str(),
            "api.acme.test\x01",
            "api\x7f.test",
        ] {
            assert!(
                matches!(
                    corr.index_asset(&AuthorizedAssetFingerprint {
                        program_id: "h1:acme".into(),
                        asset_canonical: bad_asset.into(),
                        facets: vec![],
                        first_mover_prob: None,
                        collision_prob: None,
                        vendor_cluster: None,
                    }),
                    Err(BlastRadiusError::InvalidIdentifier(_))
                ),
                "expected InvalidIdentifier for asset_canonical={bad_asset:?}"
            );
        }

        // Secret-bearing program_id and asset_canonical -> SecretOrInvalidFacet.
        assert!(matches!(
            corr.register_program(ProgramPortfolioProfile::active(&aws_tok, 1_000.0)),
            Err(BlastRadiusError::SecretOrInvalidFacet(_))
        ));
        assert!(matches!(
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:acme".into(),
                asset_canonical: format!("https://api.acme.test/{aws_tok}"),
                facets: vec![],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            }),
            Err(BlastRadiusError::SecretOrInvalidFacet(_))
        ));
    }

    #[test]
    fn case_insensitive_program_isolation_and_32_underscore_secret_rejection() {
        let mut corr = BlastRadiusCorrelator::new();
        corr.register_program(ProgramPortfolioProfile::active("HackerOne:Acme", 5_000.0))
            .expect("register mixed-case acme");
        corr.register_program(ProgramPortfolioProfile::active("HackerOne:Beta", 8_000.0))
            .expect("register mixed-case beta");

        let cpe = public_facet(FingerprintFacet::TechCpeVersion(
            "cpe:2.3:a:nginx:nginx:1.25.3".into(),
        ));
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "HACKERONE:ACME".into(),
            asset_canonical: "api.acme.test".into(),
            facets: vec![cpe.clone()],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("nginx".into()),
        })
        .expect("index acme");
        corr.index_asset(&AuthorizedAssetFingerprint {
            program_id: "hackerone:beta".into(),
            asset_canonical: "api.beta.test".into(),
            facets: vec![cpe.clone()],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("nginx".into()),
        })
        .expect("index beta");

        // Querying with lowercase or uppercase variants of Acme MUST NEVER return Acme assets.
        for src_variant in ["hackerone:acme", "HACKERONE:ACME", "  HackerOne:Acme  "] {
            let report = corr
                .correlate(&BlastRadiusQuery::new(
                    src_variant,
                    "CWE-639",
                    vec![cpe.clone()],
                ))
                .expect("correlate");
            assert_eq!(report.source_program_id, "hackerone:acme");
            assert_eq!(report.opportunities.len(), 1);
            assert_eq!(report.opportunities[0].target_program_id, "hackerone:beta");
            assert!(report.opportunities[0].verify_isolation_invariants(src_variant));
            assert!(!report.opportunities[0].verify_isolation_invariants("HACKERONE:BETA"));
        }

        // 32-underscore embedded AWS/GitHub/Stripe secrets must all be rejected in O(n).
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].join("");
        let gh_tok = ["ghp", "1234567890abcdefghijklmnopqrstuv1234"].join("_");
        let stripe_tok = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let pad32 = "_".repeat(32);

        for secret_facet in [
            format!("{pad32}x_{aws_tok}"),
            format!("{pad32}x_{aws_tok}_tail"),
            format!("{pad32}svc_{gh_tok}"),
            format!("{pad32}prod_{stripe_tok}_v2"),
        ] {
            let res = corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "hackerone:beta".into(),
                asset_canonical: "leak.beta.test".into(),
                facets: vec![public_facet(FingerprintFacet::TechCpeVersion(
                    secret_facet.clone(),
                ))],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            });
            assert!(
                matches!(res, Err(BlastRadiusError::SecretOrInvalidFacet(_))),
                "32-underscore secret `{secret_facet}` must be rejected fail-closed"
            );
        }

        // Benign 32-segment underscore facet succeeds rapidly without quadratic blowup.
        let benign_32 = (0..32)
            .map(|i| format!("s{i:02}"))
            .collect::<Vec<_>>()
            .join("_");
        assert!(corr
            .index_asset(&AuthorizedAssetFingerprint {
                program_id: "hackerone:beta".into(),
                asset_canonical: "benign.beta.test".into(),
                facets: vec![public_facet(FingerprintFacet::TechCpeVersion(benign_32))],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            })
            .is_ok());
    }

    #[test]
    fn incremental_hhi_matches_full_corpus_reference_across_mutations() {
        fn reference_hhi(corr: &BlastRadiusCorrelator) -> PortfolioHhiSummary {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut total = 0_usize;
            for ((pid, _), asset) in &corr.assets {
                if !corr.programs.is_empty() && !corr.programs.get(pid).is_some_and(|p| p.active) {
                    continue;
                }
                let vendor = asset.resolved_vendor.clone();
                *counts.entry(vendor).or_insert(0) += 1;
                total += 1;
            }
            if total == 0 {
                return PortfolioHhiSummary {
                    total_assets: 0,
                    distinct_vendors: 0,
                    hhi: 0.0,
                    effective_vendor_count: 0.0,
                    top_vendor_shares: Vec::new(),
                };
            }
            let denom = total as f64;
            let distinct_vendors = counts.len();
            let mut hhi = 0.0_f64;
            let mut shares = Vec::with_capacity(distinct_vendors);
            for (vendor_key, asset_count) in counts {
                let share = (asset_count as f64) / denom;
                hhi += share * share;
                shares.push(VendorConcentrationShare {
                    vendor_key,
                    asset_count,
                    share,
                });
            }
            let hhi = hhi.clamp(0.0, 1.0);
            let effective_vendor_count = if hhi > 1e-12 { 1.0 / hhi } else { 0.0 };
            shares.sort_by(|a, b| {
                b.share
                    .total_cmp(&a.share)
                    .then_with(|| a.vendor_key.cmp(&b.vendor_key))
            });
            shares.truncate(16);
            PortfolioHhiSummary {
                total_assets: total,
                distinct_vendors,
                hhi,
                effective_vendor_count,
                top_vendor_shares: shares,
            }
        }

        let mut corr = BlastRadiusCorrelator::new();
        assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));

        // 1. Index assets BEFORE any program is registered (uses all_vendor_counts).
        for i in 0..20_usize {
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: if i % 2 == 0 { "H1:Alpha" } else { "h1:beta" }.into(),
                asset_canonical: format!("a{i}.example.test"),
                facets: vec![public_facet(FingerprintFacet::TechCpeVersion(format!(
                    "cpe:2.3:a:v{i:02}:prod:1.0"
                )))],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            })
            .expect("index pre-reg");
            assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        }

        // 2. Register Alpha active (only Alpha assets counted now).
        corr.register_program(ProgramPortfolioProfile::active("h1:alpha", 2_000.0))
            .expect("reg alpha");
        assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        assert_eq!(corr.portfolio_hhi().total_assets, 10);

        // 3. Register Beta inactive -> active -> inactive -> active.
        corr.register_program(ProgramPortfolioProfile {
            program_id: "H1:BETA".into(),
            active: false,
            expected_bounty_usd: 3_000.0,
            default_first_mover_prob: 0.7,
            default_collision_prob: 0.1,
        })
        .expect("reg beta inactive");
        assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        assert_eq!(corr.portfolio_hhi().total_assets, 10);

        corr.register_program(ProgramPortfolioProfile::active("h1:beta", 3_000.0))
            .expect("activate beta");
        assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        assert_eq!(corr.portfolio_hhi().total_assets, 20);
        assert_eq!(corr.portfolio_hhi().top_vendor_shares.len(), 16);

        // 4. Re-index existing assets changing vendor_cluster so counts shift & drop to zero.
        for i in 0..6_usize {
            corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:alpha".into(),
                asset_canonical: format!("a{}.example.test", i * 2),
                facets: vec![],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: Some("dominant-vendor".into()),
            })
            .expect("reindex");
            assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        }
        assert_eq!(
            corr.portfolio_hhi().top_vendor_shares[0].vendor_key,
            "dominant-vendor"
        );
        assert_eq!(corr.portfolio_hhi().top_vendor_shares[0].asset_count, 6);

        // 5. Deactivate both programs -> empty active HHI.
        for pid in ["h1:alpha", "h1:beta"] {
            corr.register_program(ProgramPortfolioProfile {
                program_id: pid.into(),
                active: false,
                expected_bounty_usd: 1_000.0,
                default_first_mover_prob: 0.5,
                default_collision_prob: 0.1,
            })
            .expect("deactivate");
            assert_eq!(corr.portfolio_hhi(), reference_hhi(&corr));
        }
        assert_eq!(corr.portfolio_hhi().total_assets, 0);
        assert_eq!(corr.portfolio_hhi().hhi, 0.0);
    }

    #[test]
    fn unconditional_secret_detector_blocks_boundary_bypasses_without_benign_false_positives() {
        assert!(
            unconditional_secret_regex().is_some(),
            "unconditional secret regex must compile cleanly"
        );

        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let asia_tok = ["ASIA", "IOSFODNN7EXAMPLE"].concat();
        let slack_tok = ["xoxb", "1234567890", "abcdef1234567890"].join("-");
        let jwt_tok = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "sigvalue12345",
        ]
        .join(".");
        let openai_proj = ["sk", "proj", "1234567890abcdef1234"].join("-");
        let legacy_sk = ["sk", "1234567890abcdefghijklmnop1234"].join("-");
        let ant_tok = ["sk", "ant", "api03", "1234567890abcdef"].join("-");
        let sk_test = ["sk", "test", "51AbCdEfGhIjKlMnOpQr"].join("_");
        let rk_live = ["rk", "live", "51AbCdEfGhIjKlMnOpQr"].join("_");
        let pk_live = ["pk", "live", "51AbCdEfGhIjKlMnOpQr"].join("_");
        let gitlab_tok = ["glpat", "1234567890abcdefghij"].join("-");
        let gcp_tok = format!("{}{}", "AIzaSy", "DaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe");
        let hf_tok = ["hf", "1234567890abcdefghijklmnop"].join("_");
        let gsk_tok = ["gsk", "1234567890abcdefghijklmnop"].join("_");
        let gh_pat = ["github", "pat", "11AAAAAA0123456789abcdef"].join("_");
        let pem_hdr = ["-----BEGIN", "RSA", "PRIVATE KEY-----"].join(" ");

        let mut corr = BlastRadiusCorrelator::new();
        corr.register_program(ProgramPortfolioProfile::active("h1:sec", 4_000.0))
            .expect("reg");

        let bypass_reproducers = vec![
            "svc_api_key=supersecret123456".to_owned(),
            format!("é{aws_tok}"),
            format!("é{slack_tok}"),
            format!("é{jwt_tok}"),
            format!("prod_{aws_tok}1"),
            format!("v1{aws_tok}"),
            format!("x{asia_tok}z"),
            "xhttps://user:pass@db.internal".to_owned(),
            format!("v1{openai_proj}"),
            format!("v1{ant_tok}"),
            format!("v1{sk_test}"),
            format!("v1{rk_live}"),
            format!("v1{pk_live}"),
            format!("v1{gitlab_tok}"),
            format!("é{gcp_tok}"),
            format!("tenant{hf_tok}"),
            format!("tenant{gsk_tok}"),
            format!("v1{gh_pat}"),
            format!("prefix{pem_hdr}suffix"),
            "svc_client_secret:supersecret1234".to_owned(),
            // Wave F `#350 #3` 4 residual bypasses:
            format!("é{legacy_sk}"),
            format!("v1{legacy_sk}"),
            "redis://:supersecretpassword@redis.internal:6379".to_owned(),
            r#"svc_api_key="supersecret123456""#.to_owned(),
            "svc_api_key='supersecret123456'".to_owned(),
            r#"{"api_key":"supersecret123456"}"#.to_owned(),
            "éapi-key: supersecret123".to_owned(),
            "éocp-apim-subscription-key: supersecret123".to_owned(),
        ];

        for bad in bypass_reproducers {
            assert!(
                contains_secret_or_escape(&bad),
                "bypass reproducer `{bad}` MUST be rejected"
            );
            let res = corr.index_asset(&AuthorizedAssetFingerprint {
                program_id: "h1:sec".into(),
                asset_canonical: "app.sec.test".into(),
                facets: vec![public_facet(FingerprintFacet::TechCpeVersion(bad.clone()))],
                first_mover_prob: None,
                collision_prob: None,
                vendor_cluster: None,
            });
            assert!(
                matches!(res, Err(BlastRadiusError::SecretOrInvalidFacet(_))),
                "index_asset must reject `{bad}` fail-closed"
            );
        }

        // Benign tech/CPE/CVE/hostname/URL/hash facets MUST NOT trigger false positives.
        let benign_tokens = [
            "nginx",
            "openssl",
            "v1.2.3",
            "cpe:2.3:a:acme:app:1.0",
            "cpe:2.3:a:nginx:nginx:1.25.3",
            "cpe:2.3:a:openssl:openssl:3.0.14",
            "CVE-2025-12345",
            "CWE-639",
            "https://app.example.com",
            "https://api.example.com:8443/v2/health",
            "redis://redis.internal:6379/0",
            "*.cdn-vendor.net",
            "flask-sqlalchemy-extension-v3",
            "task-scheduler-worker-pool-v2",
            "disk-encryption-service-v1-0",
            "openid-connect-jwt-auth",
        ];
        for ok in benign_tokens {
            assert!(
                !contains_secret_or_escape(ok),
                "benign facet `{ok}` must NOT be flagged as secret"
            );
            assert!(
                corr.index_asset(&AuthorizedAssetFingerprint {
                    program_id: "h1:sec".into(),
                    asset_canonical: "app.sec.test".into(),
                    facets: vec![public_facet(FingerprintFacet::TechCpeVersion(
                        ok.to_owned()
                    ))],
                    first_mover_prob: None,
                    collision_prob: None,
                    vendor_cluster: None,
                })
                .is_ok(),
                "benign facet `{ok}` must index cleanly"
            );
        }
    }
}
