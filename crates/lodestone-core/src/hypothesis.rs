//! Typed Hypothesis-Driven Attack-Graph Finite State Machine (`HypothesisLedger`),
//! Bayesian log-odds belief updates, proof-sealed [`OracleProofReceipt`], and
//! [`CausalDeltaDiff`] fast-track descriptors.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::CoreError;
use crate::jcs::{blake3_hex, now_unix_secs};
use crate::redact::SecretRedactor;

/// Unique identifier for a tracked security hypothesis.
pub type HypothesisId = String;

/// Hard upper bound on `total_positive_attempts` in a valid [`OracleProofReceipt`].
pub const MAX_ORACLE_POSITIVE_ATTEMPTS: u8 = 10;

/// Lifecycle state of a [`Hypothesis`] inside [`HypothesisLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisState {
    /// Newly seeded from recon, delta diff, transfer prior, or Tier 1/2 suggestion.
    Candidate,
    /// Actively executing bounded safe probes (`probe_budget_remaining > 0`).
    Probing,
    /// Belief crossed verification threshold; awaiting deterministic replay/OOB oracle.
    AwaitingOracle,
    /// Promoted ONLY via a validated [`OracleProofReceipt`] (`positive_passes >= 2` & negative control rejected).
    Corroborated,
    /// Refuted by low posterior (`p < 0.04`), stagnant latent shifts, or negative-control failure.
    Refuted,
    /// Stopped when bounded probe budget (`8` Tier-1 / `16` Tier-2) reached zero.
    BudgetExhausted,
    /// Halted because of scope revocation, `PassiveOnly` policy, or WAF/tarpit compliance pause.
    BlockedCompliance,
}

impl HypothesisState {
    /// Canonical lowercase label for error reporting and audit logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Probing => "probing",
            Self::AwaitingOracle => "awaiting_oracle",
            Self::Corroborated => "corroborated",
            Self::Refuted => "refuted",
            Self::BudgetExhausted => "budget_exhausted",
            Self::BlockedCompliance => "blocked_compliance",
        }
    }

    /// Returns `true` if the state is terminal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Corroborated | Self::Refuted | Self::BudgetExhausted | Self::BlockedCompliance
        )
    }
}

/// Closed, allowlisted, non-destructive probe action selected by Tier-0/1/MPC planners.
///
/// Neither Tier-1 MPC nor Tier-2 SLMs may synthesize arbitrary shell commands; they rank
/// exclusively over this closed enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeAction {
    /// Passive DNS/CT/archive inspection only.
    PassiveInspect,
    /// HTTP/TLS baseline & header/security-control probe.
    HttpFingerprint,
    /// Scoped JS bundle / OpenAPI / GraphQL artifact extraction & semantic diff.
    ArtifactDiff,
    /// Context-mined binary-search safe parameter check.
    SafeParamProbe,
    /// CORS origin-reflection + `ACAC` check with negative control.
    CorsOriginCheck,
    /// Open-redirect / self-hosted OOB canary check.
    RedirectCanaryCheck,
    /// Read-only multi-role BOLA/IDOR/BFLA differential check.
    AuthzDiffCheck,
    /// JWT / JWKS / OIDC static configuration boundary check.
    JwtOauthCheck,
    /// Read-only dangling CNAME / NS / TXT-lock takeover check.
    TakeoverAudit,
    /// Safe GraphQL introspection / suggestion / auth boundary check.
    GraphqlBoundaryCheck,
    /// Signal-driven targeted Nuclei signed template batch.
    TargetedNuclei,
    /// White-box `ironforge` / `shearwall` repo analysis.
    WhiteboxStaticBridge,
}

/// Deterministic verification oracle category backing an [`OracleProofReceipt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleKind {
    /// 3x positive + 1x negative-control HTTP/TLS differential replay.
    HttpDifferentialReplay,
    /// Self-hosted `interactsh` out-of-band correlation match.
    OobInteractshCorrelation,
    /// Multi-role read-only BOLA/BFLA owner-canary & JSON schema replay.
    AuthzDifferentialReplay,
    /// DNS chain + TXT-lock + differential `Host:` negative-control takeover oracle.
    TakeoverDifferentialReplay,
    /// Deterministic white-box SAST/Datalog (`ironforge` / `shearwall`) proof.
    WhiteboxStaticProof,
}

/// Typed observation returned by a single bounded probe step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeObservation {
    /// Deterministic hash identifying `(action, target, probe_params)` to prevent repeat loops.
    pub action_hash: u64,
    /// Executed closed action kind.
    pub action: ProbeAction,
    /// Likelihood ratio `LR = P(obs | H) / P(obs | !H)`, clamped to `[0.05, 20.0]`.
    pub likelihood_ratio: f64,
    /// Euclidean shift `||z_{t+1} - z_t||_2` in LeJEPA latent space (`None` if Tier-1 inactive).
    pub latent_shift_l2: Option<f64>,
    /// Short redacted diagnostic summary.
    pub note: String,
}

/// Raw deterministic verification triplet evidence submitted to mint an [`OracleProofReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayTripletProof {
    /// Number of positive replay probes that matched (`>= 2` required; `3` is clean, `2` sets flaky warning).
    pub positive_passes: u8,
    /// Total positive replay attempts executed (`>= positive_passes`, `<= 10`, typically `3`).
    pub total_positive_attempts: u8,
    /// Mandatory negative control probe did NOT trigger the matcher (eliminates static/WAF FPs).
    pub negative_control_rejected: bool,
    /// Scope AST & `PinnedScopeResolver` confirmed target & IPs were authorized during replay.
    pub scope_allowed: bool,
    /// 64-hex SHA-256 digest of the canonical redacted evidence payload.
    pub evidence_sha256: String,
    /// 64-hex BLAKE3 digest of the redacted replay TX/RX transcript.
    pub transcript_blake3: String,
    /// Minimal secret-redacted reproducible HTTP/`curl` recipe.
    pub repro_recipe: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawOracleProofReceipt {
    receipt_id: String,
    oracle_kind: OracleKind,
    positive_passes: u8,
    total_positive_attempts: u8,
    negative_control_rejected: bool,
    scope_allowed: bool,
    evidence_sha256: String,
    transcript_blake3: String,
    repro_recipe: String,
    issued_at_unix: i64,
}

/// Cryptographically bound verification receipt required to promote any [`Hypothesis`] into
/// [`HypothesisState::Corroborated`].
///
/// Per `#27` Guardrail #1: fields are private (`#[non_exhaustive]`) and can only be constructed
/// through [`OracleProofReceipt::from_verified_triplet`] or validated deserialization
/// (`#[serde(try_from = "RawOracleProofReceipt")]`), which strictly enforces
/// `positive_passes >= 2`, majority pass ratio, `total_positive_attempts <= 10`,
/// `negative_control_rejected == true`, `scope_allowed == true`, valid 64-hex SHA-256 + BLAKE3
/// evidence digests, and matching deterministic `receipt_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawOracleProofReceipt")]
#[non_exhaustive]
pub struct OracleProofReceipt {
    receipt_id: String,
    oracle_kind: OracleKind,
    positive_passes: u8,
    total_positive_attempts: u8,
    negative_control_rejected: bool,
    scope_allowed: bool,
    evidence_sha256: String,
    transcript_blake3: String,
    repro_recipe: String,
    issued_at_unix: i64,
}

fn is_valid_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn compute_receipt_id(
    oracle_kind: OracleKind,
    evidence_sha256_lower: &str,
    transcript_blake3_lower: &str,
    issued_at_unix: i64,
) -> String {
    let id_material = format!(
        "{oracle_kind:?}:{evidence_sha256_lower}:{transcript_blake3_lower}:{issued_at_unix}"
    );
    format!("opr_{}", &blake3_hex(id_material.as_bytes())[..24])
}

struct ReceiptValidationInput<'a> {
    oracle_kind: OracleKind,
    positive_passes: u8,
    total_positive_attempts: u8,
    negative_control_rejected: bool,
    scope_allowed: bool,
    evidence_sha256: &'a str,
    transcript_blake3: &'a str,
    issued_at_unix: i64,
    provided_receipt_id: Option<&'a str>,
}

fn validate_receipt_fields(
    input: &ReceiptValidationInput<'_>,
) -> Result<(String, String, String), CoreError> {
    if input.positive_passes < 2 {
        return Err(CoreError::InvalidOracleProof(format!(
            "insufficient positive replay passes: {} (minimum 2 required)",
            input.positive_passes
        )));
    }
    if input.total_positive_attempts < input.positive_passes {
        return Err(CoreError::InvalidOracleProof(format!(
            "total_positive_attempts ({}) < positive_passes ({})",
            input.total_positive_attempts, input.positive_passes
        )));
    }
    if input.total_positive_attempts > MAX_ORACLE_POSITIVE_ATTEMPTS {
        return Err(CoreError::InvalidOracleProof(format!(
            "total_positive_attempts ({}) exceeds ceiling ({MAX_ORACLE_POSITIVE_ATTEMPTS})",
            input.total_positive_attempts
        )));
    }
    if u16::from(input.positive_passes) * 2 <= u16::from(input.total_positive_attempts) {
        return Err(CoreError::InvalidOracleProof(format!(
            "positive replay pass rate {}/{} does not achieve strict majority",
            input.positive_passes, input.total_positive_attempts
        )));
    }
    if !input.negative_control_rejected {
        return Err(CoreError::InvalidOracleProof(
            "negative control probe matched; candidate rejected as static/WAF false positive"
                .into(),
        ));
    }
    if !input.scope_allowed {
        return Err(CoreError::InvalidOracleProof(
            "replay probe was not confirmed in-scope".into(),
        ));
    }
    if !is_valid_hex64(input.evidence_sha256) {
        return Err(CoreError::InvalidOracleProof(
            "evidence_sha256 must be a valid 64-char hex digest".into(),
        ));
    }
    if !is_valid_hex64(input.transcript_blake3) {
        return Err(CoreError::InvalidOracleProof(
            "transcript_blake3 must be a valid 64-char hex digest".into(),
        ));
    }
    let norm_sha256 = input.evidence_sha256.to_ascii_lowercase();
    let norm_b3 = input.transcript_blake3.to_ascii_lowercase();
    let expected_id = compute_receipt_id(
        input.oracle_kind,
        &norm_sha256,
        &norm_b3,
        input.issued_at_unix,
    );
    if let Some(given_id) = input.provided_receipt_id {
        if given_id != expected_id {
            return Err(CoreError::InvalidOracleProof(format!(
                "forged or mismatched receipt_id `{given_id}` (expected `{expected_id}`)"
            )));
        }
    }
    Ok((expected_id, norm_sha256, norm_b3))
}

impl TryFrom<RawOracleProofReceipt> for OracleProofReceipt {
    type Error = CoreError;

    fn try_from(raw: RawOracleProofReceipt) -> Result<Self, Self::Error> {
        let (receipt_id, evidence_sha256, transcript_blake3) =
            validate_receipt_fields(&ReceiptValidationInput {
                oracle_kind: raw.oracle_kind,
                positive_passes: raw.positive_passes,
                total_positive_attempts: raw.total_positive_attempts,
                negative_control_rejected: raw.negative_control_rejected,
                scope_allowed: raw.scope_allowed,
                evidence_sha256: &raw.evidence_sha256,
                transcript_blake3: &raw.transcript_blake3,
                issued_at_unix: raw.issued_at_unix,
                provided_receipt_id: Some(&raw.receipt_id),
            })?;
        let scrubbed_recipe = SecretRedactor::new().scrub(&raw.repro_recipe);
        Ok(Self {
            receipt_id,
            oracle_kind: raw.oracle_kind,
            positive_passes: raw.positive_passes,
            total_positive_attempts: raw.total_positive_attempts,
            negative_control_rejected: raw.negative_control_rejected,
            scope_allowed: raw.scope_allowed,
            evidence_sha256,
            transcript_blake3,
            repro_recipe: scrubbed_recipe,
            issued_at_unix: raw.issued_at_unix,
        })
    }
}

impl OracleProofReceipt {
    /// Validates a [`ReplayTripletProof`] and mints a sealed [`OracleProofReceipt`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidOracleProof`] if any mandatory deterministic oracle
    /// invariant fails (`positive_passes < 2`, `total_positive_attempts > 10`, non-majority
    /// pass rate, `negative_control_rejected == false`, `scope_allowed == false`, or malformed
    /// 64-hex digests).
    pub fn from_verified_triplet(
        oracle_kind: OracleKind,
        proof: &ReplayTripletProof,
    ) -> Result<Self, CoreError> {
        let issued_at_unix = now_unix_secs();
        let (receipt_id, evidence_sha256, transcript_blake3) =
            validate_receipt_fields(&ReceiptValidationInput {
                oracle_kind,
                positive_passes: proof.positive_passes,
                total_positive_attempts: proof.total_positive_attempts,
                negative_control_rejected: proof.negative_control_rejected,
                scope_allowed: proof.scope_allowed,
                evidence_sha256: &proof.evidence_sha256,
                transcript_blake3: &proof.transcript_blake3,
                issued_at_unix,
                provided_receipt_id: None,
            })?;
        let scrubbed_recipe = SecretRedactor::new().scrub(&proof.repro_recipe);

        Ok(Self {
            receipt_id,
            oracle_kind,
            positive_passes: proof.positive_passes,
            total_positive_attempts: proof.total_positive_attempts,
            negative_control_rejected: proof.negative_control_rejected,
            scope_allowed: proof.scope_allowed,
            evidence_sha256,
            transcript_blake3,
            repro_recipe: scrubbed_recipe,
            issued_at_unix,
        })
    }

    /// Re-verifies every mandatory invariant on this receipt.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidOracleProof`] if any invariant is violated.
    pub fn verify_invariants(&self) -> Result<(), CoreError> {
        let _ = validate_receipt_fields(&ReceiptValidationInput {
            oracle_kind: self.oracle_kind,
            positive_passes: self.positive_passes,
            total_positive_attempts: self.total_positive_attempts,
            negative_control_rejected: self.negative_control_rejected,
            scope_allowed: self.scope_allowed,
            evidence_sha256: &self.evidence_sha256,
            transcript_blake3: &self.transcript_blake3,
            issued_at_unix: self.issued_at_unix,
            provided_receipt_id: Some(&self.receipt_id),
        })?;
        Ok(())
    }

    /// Unique receipt identifier.
    #[must_use]
    pub fn receipt_id(&self) -> &str {
        &self.receipt_id
    }

    /// Verification oracle kind.
    #[must_use]
    pub const fn oracle_kind(&self) -> OracleKind {
        self.oracle_kind
    }

    /// Positive replay pass count (`>= 2`).
    #[must_use]
    pub const fn positive_passes(&self) -> u8 {
        self.positive_passes
    }

    /// Total positive replay attempts.
    #[must_use]
    pub const fn total_positive_attempts(&self) -> u8 {
        self.total_positive_attempts
    }

    /// True if only 2 of 3 passes succeeded (flags `FlakyWarning` for human review).
    #[must_use]
    pub const fn is_flaky_warning(&self) -> bool {
        self.positive_passes < 3
    }

    /// Verified 64-hex SHA-256 digest of the canonical redacted evidence payload.
    #[must_use]
    pub fn evidence_sha256(&self) -> &str {
        &self.evidence_sha256
    }

    /// Verified 64-hex BLAKE3 digest of the redacted TX/RX transcript.
    #[must_use]
    pub fn transcript_blake3(&self) -> &str {
        &self.transcript_blake3
    }

    /// Secret-redacted reproducible HTTP/`curl` recipe.
    #[must_use]
    pub fn repro_recipe(&self) -> &str {
        &self.repro_recipe
    }

    /// Applies an additional scrubbing transformation to `repro_recipe` in place.
    ///
    /// `repro_recipe` is intentionally excluded from the deterministic `receipt_id` hash so
    /// disclosure-grade scrubbing preserves receipt verification invariants.
    pub fn scrub_repro_recipe_with(&mut self, scrub: impl FnOnce(&str) -> String) {
        self.repro_recipe = scrub(&self.repro_recipe);
    }

    /// UNIX timestamp (seconds) when the receipt was minted.
    #[must_use]
    pub const fn issued_at_unix(&self) -> i64 {
        self.issued_at_unix
    }
}

/// A single persisted hypothesis node in LODESTONE's attack-graph FSM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hypothesis {
    /// Unique hypothesis identifier.
    pub id: HypothesisId,
    /// Owning program identifier.
    pub program_id: String,
    /// Canonical target URL or asset identifier.
    pub target: String,
    /// Hypothesized vulnerability class / CWE tag (e.g. `"CWE-639"`, `"dangling_cname"`).
    pub vuln_class: String,
    /// Current FSM state.
    pub state: HypothesisState,
    /// Current log-odds `L_t = ln(p / (1 - p))`, clamped in `[-8.0, +8.0]`.
    pub log_odds: f64,
    /// Remaining bounded probe budget (`8` Tier-1 / `16` Tier-2).
    pub probe_budget_remaining: u8,
    /// Consecutive probes whose LeJEPA latent shift was `< 0.08`.
    pub stagnant_probe_streak: u8,
    /// Set of already-executed probe action hashes (rejects identical retries).
    pub seen_action_hashes: BTreeSet<u64>,
    /// Upstream hypotheses feeding a directed multi-step exploit chain.
    pub parent_hypothesis_ids: Vec<HypothesisId>,
    /// Sealed oracle receipt populated exclusively upon [`HypothesisState::Corroborated`].
    pub proof_receipt: Option<OracleProofReceipt>,
    /// Creation timestamp (UNIX seconds).
    pub created_at_unix: i64,
    /// Last update timestamp (UNIX seconds).
    pub updated_at_unix: i64,
}

fn sigmoid(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f64) -> f64 {
    if !p.is_finite() {
        return 0.0;
    }
    let clamped = p.clamp(1e-4, 1.0 - 1e-4);
    (clamped / (1.0 - clamped)).ln()
}

fn sanitize_likelihood_ratio(raw_lr: f64) -> f64 {
    if raw_lr.is_nan() || raw_lr < 0.0 {
        1.0
    } else if raw_lr == f64::INFINITY {
        20.0
    } else {
        raw_lr.clamp(0.05, 20.0)
    }
}

impl Hypothesis {
    /// Creates a new `Candidate` hypothesis with a bounded prior probability `prior_prob`
    /// and capped probe budget (`tier1_budget = 8`, `tier2_budget = 16`).
    ///
    /// Non-finite priors (`NaN`, `±Inf`) default safely to neutral `log_odds = 0.0` (`p = 0.5`).
    #[must_use]
    pub fn new(
        program_id: impl Into<String>,
        target: impl Into<String>,
        vuln_class: impl Into<String>,
        prior_prob: f64,
        probe_budget: u8,
    ) -> Self {
        let now = now_unix_secs();
        let clamped_budget = probe_budget.clamp(1, 16);
        let init_log_odds = logit(prior_prob);
        let safe_log_odds = if init_log_odds.is_finite() {
            init_log_odds.clamp(-8.0, 8.0)
        } else {
            0.0
        };
        Self {
            id: format!("hyp_{}", Uuid::now_v7().simple()),
            program_id: program_id.into(),
            target: target.into(),
            vuln_class: vuln_class.into(),
            state: HypothesisState::Candidate,
            log_odds: safe_log_odds,
            probe_budget_remaining: clamped_budget,
            stagnant_probe_streak: 0,
            seen_action_hashes: BTreeSet::new(),
            parent_hypothesis_ids: Vec::new(),
            proof_receipt: None,
            created_at_unix: now,
            updated_at_unix: now,
        }
    }

    /// Current posterior belief probability `p_t = sigmoid(log_odds) in (0, 1)`.
    #[must_use]
    pub fn belief_probability(&self) -> f64 {
        sigmoid(self.log_odds)
    }

    /// Records a single bounded probe observation, updating Bayesian log-odds and enforcing
    /// budget gating, duplicate-action rejection, early refutation, and finite-value invariants.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHypothesisTransition`] if the hypothesis is already terminal
    /// or `obs.action_hash` was already executed on this hypothesis.
    pub fn apply_probe_observation(
        &mut self,
        obs: &ProbeObservation,
    ) -> Result<HypothesisState, CoreError> {
        if self.state.is_terminal() {
            return Err(CoreError::InvalidHypothesisTransition {
                from: self.state.as_str(),
                to: "probing",
                detail: "cannot probe a terminal hypothesis".into(),
            });
        }
        // Check remaining budget BEFORE inserting `seen_action_hashes` so an unexecuted probe
        // never pollutes the dedup set.
        if self.probe_budget_remaining == 0 {
            self.state = HypothesisState::BudgetExhausted;
            self.updated_at_unix = now_unix_secs();
            return Ok(self.state);
        }
        if !self.seen_action_hashes.insert(obs.action_hash) {
            return Err(CoreError::InvalidHypothesisTransition {
                from: self.state.as_str(),
                to: "probing",
                detail: format!("duplicate probe action_hash {} rejected", obs.action_hash),
            });
        }

        self.state = HypothesisState::Probing;
        self.probe_budget_remaining = self.probe_budget_remaining.saturating_sub(1);

        if !self.log_odds.is_finite() {
            self.log_odds = 0.0;
        }
        let lr = sanitize_likelihood_ratio(obs.likelihood_ratio);
        self.log_odds = (self.log_odds + lr.ln()).clamp(-8.0, 8.0);

        if let Some(shift) = obs.latent_shift_l2 {
            if shift.is_finite() && shift >= 0.0 {
                if shift < 0.08 {
                    self.stagnant_probe_streak = self.stagnant_probe_streak.saturating_add(1);
                } else {
                    self.stagnant_probe_streak = 0;
                }
            }
        }

        let prob = self.belief_probability();
        if prob < 0.04 || self.stagnant_probe_streak >= 2 {
            self.state = HypothesisState::Refuted;
        } else if prob >= 0.75 {
            self.state = HypothesisState::AwaitingOracle;
        } else if self.probe_budget_remaining == 0 {
            self.state = HypothesisState::BudgetExhausted;
        }

        self.updated_at_unix = now_unix_secs();
        Ok(self.state)
    }

    /// Transitions a non-terminal hypothesis into [`HypothesisState::Corroborated`] ONLY upon
    /// receipt of a validated [`OracleProofReceipt`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHypothesisTransition`] if the hypothesis is already in any
    /// terminal state (`Corroborated`, `Refuted`, `BudgetExhausted`, `BlockedCompliance`), or
    /// [`CoreError::InvalidOracleProof`] if `receipt` fails invariant verification.
    pub fn promote_corroborated(&mut self, receipt: OracleProofReceipt) -> Result<(), CoreError> {
        if self.state.is_terminal() {
            return Err(CoreError::InvalidHypothesisTransition {
                from: self.state.as_str(),
                to: "corroborated",
                detail: "cannot promote a terminal hypothesis".into(),
            });
        }
        receipt.verify_invariants()?;
        self.proof_receipt = Some(receipt);
        self.state = HypothesisState::Corroborated;
        self.log_odds = 8.0;
        self.updated_at_unix = now_unix_secs();
        Ok(())
    }

    /// Marks a non-terminal hypothesis as [`HypothesisState::BlockedCompliance`]
    /// (e.g. scope revoked or WAF pause). Terminal states are immutable.
    pub fn mark_blocked_compliance(&mut self) {
        if !self.state.is_terminal() {
            self.state = HypothesisState::BlockedCompliance;
            self.updated_at_unix = now_unix_secs();
        }
    }

    /// Marks a non-terminal hypothesis as [`HypothesisState::Refuted`] (e.g. negative control
    /// failed in oracle). Terminal states are immutable.
    pub fn mark_refuted(&mut self) {
        if !self.state.is_terminal() {
            self.state = HypothesisState::Refuted;
            self.log_odds = -8.0;
            self.updated_at_unix = now_unix_secs();
        }
    }
}

/// In-memory typed attack-graph hypothesis ledger supporting acyclic directed parent-child chains.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HypothesisLedger {
    /// Active and historical hypotheses keyed by [`HypothesisId`].
    pub hypotheses: BTreeMap<HypothesisId, Hypothesis>,
}

impl HypothesisLedger {
    /// Creates an empty [`HypothesisLedger`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a hypothesis and returns its ID.
    pub fn insert(&mut self, hypothesis: Hypothesis) -> HypothesisId {
        let id = hypothesis.id.clone();
        self.hypotheses.insert(id.clone(), hypothesis);
        id
    }

    /// Looks up a hypothesis by ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&Hypothesis> {
        self.hypotheses.get(id)
    }

    /// Looks up a mutable hypothesis by ID.
    pub fn get_mut(&mut self, id: &str) -> Option<&mut Hypothesis> {
        self.hypotheses.get_mut(id)
    }

    /// Returns `true` if `candidate_ancestor` is already reachable by walking `parent_hypothesis_ids`
    /// upward from `start_id` (iterative DFS — zero recursion/stack-overflow hazard).
    fn has_ancestor(&self, start_id: &str, candidate_ancestor: &str) -> bool {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = vec![start_id];
        while let Some(curr) = stack.pop() {
            if curr == candidate_ancestor {
                return true;
            }
            if !visited.insert(curr) {
                continue;
            }
            if let Some(node) = self.hypotheses.get(curr) {
                for parent in &node.parent_hypothesis_ids {
                    if !visited.contains(parent.as_str()) {
                        stack.push(parent.as_str());
                    }
                }
            }
        }
        false
    }

    /// Links a directed edge `parent_id -> child_id` for multi-step attack-chain reasoning,
    /// enforcing DAG acyclicity (rejects self-loops and arbitrary multi-hop cycles).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHypothesisTransition`] if either ID is unknown,
    /// `parent_id == child_id`, or adding the edge would introduce a cycle.
    pub fn link_parent(&mut self, parent_id: &str, child_id: &str) -> Result<(), CoreError> {
        if parent_id == child_id {
            return Err(CoreError::InvalidHypothesisTransition {
                from: "parent",
                to: "child",
                detail: "self-loop hypothesis edge forbidden".into(),
            });
        }
        if !self.hypotheses.contains_key(parent_id) {
            return Err(CoreError::InvalidHypothesisTransition {
                from: "missing_parent",
                to: "child",
                detail: format!("parent hypothesis `{parent_id}` not found"),
            });
        }
        if !self.hypotheses.contains_key(child_id) {
            return Err(CoreError::InvalidHypothesisTransition {
                from: "parent",
                to: "missing_child",
                detail: format!("child hypothesis `{child_id}` not found"),
            });
        }
        // Adding `parent_id -> child_id` creates a cycle iff `child_id` is already an ancestor of `parent_id`.
        if self.has_ancestor(parent_id, child_id) {
            return Err(CoreError::InvalidHypothesisTransition {
                from: "parent",
                to: "child",
                detail: format!(
                    "cycle detected: `{child_id}` is already an ancestor of `{parent_id}`"
                ),
            });
        }
        if let Some(child) = self.hypotheses.get_mut(child_id) {
            if !child.parent_hypothesis_ids.iter().any(|p| p == parent_id) {
                child.parent_hypothesis_ids.push(parent_id.to_owned());
            }
        }
        Ok(())
    }
}

/// Diff-only micro-mission descriptor dispatched into the Knapsack's 20% Delta Fast-Lane
/// whenever fresh deploys, JS chunks, OpenAPI/GraphQL changes, or 403->200 flips are detected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalDeltaDiff {
    /// Source delta event ID.
    pub delta_event_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Base origin or host where the delta occurred.
    pub origin: String,
    /// Newly added HTTP/API/Next.js routes (only the diff, never the full app).
    pub added_routes: Vec<String>,
    /// Newly added GraphQL mutations or queries.
    pub added_graphql_ops: Vec<String>,
    /// Newly discovered Next.js server actions.
    pub added_server_actions: Vec<String>,
    /// Newly discovered shadow parameters.
    pub added_params: Vec<String>,
    /// Endpoints whose OpenAPI `security` requirement was removed or weakened.
    pub weakened_auth_routes: Vec<String>,
    /// UNIX timestamp (seconds) when the delta was detected (used for `ttfvb_secs`).
    pub detected_at_unix: i64,
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn valid_proof(passes: u8, neg_rejected: bool) -> ReplayTripletProof {
        ReplayTripletProof {
            positive_passes: passes,
            total_positive_attempts: 3,
            negative_control_rejected: neg_rejected,
            scope_allowed: true,
            evidence_sha256: "A".repeat(64),
            transcript_blake3: "B".repeat(64),
            repro_recipe: "curl -sS https://app.example.com/api/v1/item".into(),
        }
    }

    #[test]
    fn oracle_proof_receipt_rejects_weak_majority_or_forged_deserialization() {
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &valid_proof(1, true)
        )
        .is_err());
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &valid_proof(3, false)
        )
        .is_err());

        // Non-majority pass rate (2/4 = 50%, 2/10 = 20%) and > 10 attempts rejected.
        let mut non_majority = valid_proof(2, true);
        non_majority.total_positive_attempts = 4;
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &non_majority
        )
        .is_err());

        let mut too_many = valid_proof(8, true);
        too_many.total_positive_attempts = 11;
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &too_many
        )
        .is_err());

        let mut bad_scope = valid_proof(3, true);
        bad_scope.scope_allowed = false;
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &bad_scope
        )
        .is_err());

        let r2 = OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &valid_proof(2, true),
        )
        .expect("2/3 allowed with flaky warning");
        assert!(r2.is_flaky_warning());

        // Legitimate receipt survives serde roundtrip cleanly (even when input hex was uppercase!).
        let r3 = OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &valid_proof(3, true),
        )
        .expect("3/3 clean");
        assert!(!r3.is_flaky_warning());
        let json = serde_json::to_string(&r3).expect("serialize");
        let rt: OracleProofReceipt = serde_json::from_str(&json).expect("valid roundtrip");
        assert_eq!(rt, r3);

        // Forged JSON receipts MUST fail closed on deserialization!
        let forged_zero = r#"{
            "receipt_id": "opr_forged",
            "oracle_kind": "http_differential_replay",
            "positive_passes": 0,
            "total_positive_attempts": 0,
            "negative_control_rejected": false,
            "scope_allowed": false,
            "evidence_sha256": "",
            "transcript_blake3": "",
            "repro_recipe": "",
            "issued_at_unix": 0
        }"#;
        assert!(serde_json::from_str::<OracleProofReceipt>(forged_zero).is_err());

        // Valid fields but tampered receipt_id MUST fail closed!
        let mut tampered_val: serde_json::Value = serde_json::from_str(&json).expect("json");
        tampered_val["receipt_id"] = serde_json::json!("opr_000000000000000000000000");
        assert!(serde_json::from_value::<OracleProofReceipt>(tampered_val).is_err());

        // Valid fields + matching ID but negative_control_rejected flipped MUST fail!
        let mut tampered_neg: serde_json::Value = serde_json::from_str(&json).expect("json");
        tampered_neg["negative_control_rejected"] = serde_json::json!(false);
        assert!(serde_json::from_value::<OracleProofReceipt>(tampered_neg).is_err());
    }

    #[test]
    fn hypothesis_fsm_enforces_nan_safety_budget_order_terminal_immutability_and_dag() {
        // NaN prior must not poison log_odds.
        let mut h_nan = Hypothesis::new("h1:acme", "https://api.acme.test", "CWE-639", f64::NAN, 4);
        assert!(h_nan.log_odds.is_finite());
        assert_eq!(h_nan.log_odds, 0.0);
        // Negative latent shift & negative LR must not falsely refute or poison.
        let s_neg = h_nan
            .apply_probe_observation(&ProbeObservation {
                action_hash: 1,
                action: ProbeAction::HttpFingerprint,
                likelihood_ratio: -5.0,
                latent_shift_l2: Some(-0.5),
                note: "bad sensor".into(),
            })
            .expect("probe");
        assert_eq!(s_neg, HypothesisState::Probing);
        assert_eq!(h_nan.stagnant_probe_streak, 0);
        assert_eq!(h_nan.log_odds, 0.0);

        // +Inf LR saturates cleanly to upper clamp 20.0 -> AwaitingOracle.
        let s_inf = h_nan
            .apply_probe_observation(&ProbeObservation {
                action_hash: 2,
                action: ProbeAction::AuthzDiffCheck,
                likelihood_ratio: f64::INFINITY,
                latent_shift_l2: Some(1.5),
                note: "strong".into(),
            })
            .expect("inf probe");
        assert_eq!(s_inf, HypothesisState::AwaitingOracle);
        assert!(h_nan.log_odds.is_finite());

        // Zero budget before seen_action_hashes pollution.
        let mut h_zero = Hypothesis::new("h1:acme", "https://api.acme.test/z", "CWE-79", 0.5, 1);
        h_zero.probe_budget_remaining = 0;
        let st = h_zero
            .apply_probe_observation(&ProbeObservation {
                action_hash: 999,
                action: ProbeAction::PassiveInspect,
                likelihood_ratio: 1.0,
                latent_shift_l2: None,
                note: String::new(),
            })
            .expect("exhaust");
        assert_eq!(st, HypothesisState::BudgetExhausted);
        assert!(!h_zero.seen_action_hashes.contains(&999));

        // Terminal states are immutable: BudgetExhausted / Corroborated / Refuted / BlockedCompliance.
        let receipt = OracleProofReceipt::from_verified_triplet(
            OracleKind::AuthzDifferentialReplay,
            &valid_proof(3, true),
        )
        .expect("receipt");
        assert!(h_zero.promote_corroborated(receipt.clone()).is_err());
        h_zero.mark_refuted();
        assert_eq!(h_zero.state, HypothesisState::BudgetExhausted);
        h_zero.mark_blocked_compliance();
        assert_eq!(h_zero.state, HypothesisState::BudgetExhausted);

        h_nan
            .promote_corroborated(receipt.clone())
            .expect("promote ok");
        assert_eq!(h_nan.state, HypothesisState::Corroborated);
        assert!(h_nan.promote_corroborated(receipt).is_err());
        h_nan.mark_refuted();
        h_nan.mark_blocked_compliance();
        assert_eq!(h_nan.state, HypothesisState::Corroborated);

        // Multi-hop cycle detection in HypothesisLedger (A -> B -> C -> A rejected!).
        let mut ledger = HypothesisLedger::new();
        let a = ledger.insert(Hypothesis::new("p", "t1", "cwe", 0.3, 4));
        let b = ledger.insert(Hypothesis::new("p", "t2", "cwe", 0.3, 4));
        let c = ledger.insert(Hypothesis::new("p", "t3", "cwe", 0.3, 4));
        assert!(ledger.link_parent(&a, &a).is_err());
        ledger.link_parent(&a, &b).expect("a->b");
        ledger.link_parent(&b, &c).expect("b->c");
        assert!(ledger.link_parent(&c, &a).is_err());
        assert!(ledger.link_parent(&b, &a).is_err());
        assert!(ledger.link_parent("missing", &a).is_err());
        assert!(ledger.link_parent(&a, "missing").is_err());
    }

    #[test]
    fn hypothesis_fsm_enforces_dedup_early_refute_and_receipt_promotion() {
        let mut h = Hypothesis::new("h1:acme", "https://api.acme.test/v1/u/2", "CWE-639", 0.3, 8);
        let obs1 = ProbeObservation {
            action_hash: 42,
            action: ProbeAction::AuthzDiffCheck,
            likelihood_ratio: 10.0,
            latent_shift_l2: Some(1.2),
            note: "strong diff".into(),
        };
        let s1 = h.apply_probe_observation(&obs1).expect("probe 1");
        assert_eq!(s1, HypothesisState::AwaitingOracle);

        // Duplicate action_hash rejected.
        assert!(h.apply_probe_observation(&obs1).is_err());

        let receipt = OracleProofReceipt::from_verified_triplet(
            OracleKind::AuthzDifferentialReplay,
            &valid_proof(3, true),
        )
        .expect("receipt");
        h.promote_corroborated(receipt).expect("promote");
        assert_eq!(h.state, HypothesisState::Corroborated);

        // Stagnant latent shifts auto-refute after 2 probes.
        let mut h2 = Hypothesis::new("h1:acme", "https://static.acme.test/", "CWE-79", 0.25, 8);
        for hash in [1_u64, 2_u64] {
            let _ = h2
                .apply_probe_observation(&ProbeObservation {
                    action_hash: hash,
                    action: ProbeAction::HttpFingerprint,
                    likelihood_ratio: 1.0,
                    latent_shift_l2: Some(0.02),
                    note: "no shift".into(),
                })
                .expect("probe");
        }
        assert_eq!(h2.state, HypothesisState::Refuted);
    }

    proptest! {
        #[test]
        fn log_odds_always_finite_and_bounded(lrs in prop::collection::vec(-10.0_f64..1000.0, 1..12)) {
            let mut h = Hypothesis::new("p", "t", "cwe", 0.2, 16);
            for (idx, lr) in lrs.into_iter().enumerate() {
                if h.state.is_terminal() {
                    break;
                }
                let _ = h.apply_probe_observation(&ProbeObservation {
                    action_hash: idx as u64,
                    action: ProbeAction::HttpFingerprint,
                    likelihood_ratio: lr,
                    latent_shift_l2: Some(0.5),
                    note: String::new(),
                });
                prop_assert!(h.log_odds.is_finite());
                prop_assert!(h.log_odds >= -8.0 && h.log_odds <= 8.0);
                let p = h.belief_probability();
                prop_assert!(p > 0.0 && p < 1.0);
            }
        }
    }

    #[test]
    fn oracle_proof_receipt_scrub_repro_recipe_with_preserves_receipt_id() {
        let mut proof = valid_proof(3, true);
        proof.repro_recipe = "curl -sS 'https://api.example.com/v1?x=custom_token'".into();
        let mut receipt = OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &proof,
        )
        .expect("receipt");
        let id_before = receipt.receipt_id().to_owned();
        receipt.scrub_repro_recipe_with(|s| s.replace("custom_token", "<REDACTED>"));
        assert_eq!(receipt.receipt_id(), id_before);
        assert!(receipt.repro_recipe().contains("<REDACTED>"));
        assert!(!receipt.repro_recipe().contains("custom_token"));
        assert!(receipt.verify_invariants().is_ok());

        // Accessor & validation error branch coverage (`#317`).
        assert_eq!(receipt.oracle_kind(), OracleKind::HttpDifferentialReplay);
        assert_eq!(receipt.positive_passes(), 3);
        assert_eq!(receipt.total_positive_attempts(), 3);
        assert!(!receipt.is_flaky_warning());
        assert_eq!(receipt.evidence_sha256().len(), 64);
        assert_eq!(receipt.transcript_blake3().len(), 64);
        assert!(receipt.issued_at_unix() > 0);

        let mut bad_attempts = valid_proof(3, true);
        bad_attempts.total_positive_attempts = 2;
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &bad_attempts
        )
        .is_err());

        let mut bad_scope = valid_proof(3, true);
        bad_scope.scope_allowed = false;
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &bad_scope
        )
        .is_err());

        let mut bad_sha = valid_proof(3, true);
        bad_sha.evidence_sha256 = "short".into();
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &bad_sha
        )
        .is_err());

        let mut bad_b3 = valid_proof(3, true);
        bad_b3.transcript_blake3 = "short".into();
        assert!(OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &bad_b3
        )
        .is_err());

        // HypothesisLedger get/get_mut & terminal-state transition error coverage.
        let mut ledger = HypothesisLedger::new();
        let mut h = Hypothesis::new("h1:acme", "https://api.acme.test", "CWE-639", 0.5, 1);
        let hid = ledger.insert(h.clone());
        assert!(ledger.get(&hid).is_some());
        if let Some(hm) = ledger.get_mut(&hid) {
            hm.mark_blocked_compliance();
            assert_eq!(hm.state.as_str(), "blocked_compliance");
            // Probing a terminal hypothesis returns InvalidHypothesisTransition.
            assert!(hm
                .apply_probe_observation(&ProbeObservation {
                    action_hash: 99,
                    action: ProbeAction::HttpFingerprint,
                    likelihood_ratio: 1.5,
                    latent_shift_l2: None,
                    note: String::new(),
                })
                .is_err());
            // Promoting a terminal hypothesis returns InvalidHypothesisTransition.
            assert!(hm.promote_corroborated(receipt).is_err());
        }
        // Budget exhaustion path on final probe.
        let st = h
            .apply_probe_observation(&ProbeObservation {
                action_hash: 1,
                action: ProbeAction::HttpFingerprint,
                likelihood_ratio: 1.0,
                latent_shift_l2: None,
                note: String::new(),
            })
            .expect("probe");
        assert_eq!(st, HypothesisState::BudgetExhausted);
        assert_eq!(st.as_str(), "budget_exhausted");
        assert_eq!(HypothesisState::Candidate.as_str(), "candidate");
        assert_eq!(HypothesisState::Probing.as_str(), "probing");
        assert_eq!(HypothesisState::AwaitingOracle.as_str(), "awaiting_oracle");
        assert_eq!(HypothesisState::Corroborated.as_str(), "corroborated");
        assert_eq!(HypothesisState::Refuted.as_str(), "refuted");
    }
}
