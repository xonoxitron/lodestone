//! Closed-Form Collapsing Restless Bandit Whittle Rescan Index (`#93` Upgrade #2).
//!
//! Based on Whittle (1988, *J. Appl. Probab.* 25A:287–298) and Mate, Killian, Xu, Perrault,
//! Tambe (NeurIPS 2020, *Collapsing Bandits and Their Application to Public Health Interventions*,
//! `arXiv:2007.04432`), with online conjugate Beta transition learning (cf. Wang et al.,
//! `arXiv:2205.15372`).
//!
//! Models each monitored attack-surface asset as a 2-state belief-collapsing Markov arm:
//! - State `0` (`Stable`): no unprobed exposure/drift since last scan.
//! - State `1` (`Drifted`): asset has drifted (new route, cert, subdomain, auth change, or
//!   config exposure) awaiting discovery.
//!
//! Between active rescans, the unprobed belief evolves passively in closed form:
//!
//! $$b(\Delta t) = \pi_\infty + (b_0 - \pi_\infty)(p_{11} - p_{01})^{\Delta t}, \qquad
//!   \pi_\infty = \frac{p_{01}}{1 - p_{11} + p_{01}}$$
//!
//! When an arm satisfies the forward-threshold indexability condition $p_{11} \ge p_{01}$
//! ($\delta = p_{11} - p_{01} \in [0, 1)$), the exact Whittle index $W(b; p_{01}, p_{11}, \beta)$
//! (the unique passive subsidy at which active rescan and passive waiting have equal discounted
//! value under discount factor $\beta \in (0, 1)$) admits an $O(1)$ closed-form solution:
//!
//! - For $b \le \pi_\infty$:
//!   $$L(b) = \min\{k \ge 1 : \pi_\infty(1 - \delta^k) \ge b\}$$
//!   $$S_L = \pi_\infty \left(\frac{1 - \beta^{L-1}}{1 - \beta} - \delta \frac{1 - (\beta \delta)^{L-1}}{1 - \beta \delta}\right)$$
//!   $$W(b) = \frac{1 - \beta^L}{1 - \beta} b - \beta S_L$$
//! - For $b \ge \pi_\infty$:
//!   $$W(b) = \frac{b}{1 - \beta \delta}$$
//!
//! The index maps smoothly via the Michaelis–Menten saturation curve
//! $M_{\text{whittle}} = 1 + 2 \frac{W}{W + W_{\text{scale}}} \in [1.0, 3.0]$
//! into a bounded proactive re-monitoring urgency multiplier (`O(1)`, `< 50 ns`/asset, 0 `NaN`/`Inf`).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use lodestone_core::AssetKind;

use crate::ev::{sanitize_nonneg, sanitize_pos, sanitize_range};

/// Maximum number of tracked per-asset collapsing-bandit states in [`WhittleRescanIndex`].
pub const MAX_WHITTLE_ASSETS: usize = 16_384;

/// Maximum number of tracked `(program_id, AssetKind)` transition pools in [`WhittleRescanIndex`].
pub const MAX_WHITTLE_CLASSES: usize = 16_384;

/// Coarse asset-kind discriminant matching every variant of [`lodestone_core::AssetKind`].
///
/// Pools conjugate Beta drift transition statistics across all assets of the same kind within
/// a program (e.g. all `WildcardDomain` or `UrlPrefix` assets in `hackerone:acme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssetKindBucket {
    /// Exact apex or concrete FQDN (`AssetKind::ApexDomain`).
    ApexDomain,
    /// Wildcard domain (`AssetKind::WildcardDomain`).
    WildcardDomain,
    /// HTTP/HTTPS URL prefix (`AssetKind::UrlPrefix`).
    UrlPrefix,
    /// Literal IPv4/IPv6 address (`AssetKind::IpAddr`).
    IpAddr,
    /// Canonical CIDR range (`AssetKind::Cidr`).
    Cidr,
    /// Autonomous System Number (`AssetKind::Asn`).
    Asn,
    /// Mobile application bundle ID (`AssetKind::MobileAppId`).
    MobileAppId,
    /// Source code repository (`AssetKind::SourceRepo`).
    SourceRepo,
    /// Unsupported/manual asset class (`AssetKind::UnsupportedManual`).
    UnsupportedManual,
}

impl From<&AssetKind> for AssetKindBucket {
    fn from(kind: &AssetKind) -> Self {
        match kind {
            AssetKind::ApexDomain { .. } => Self::ApexDomain,
            AssetKind::WildcardDomain { .. } => Self::WildcardDomain,
            AssetKind::UrlPrefix { .. } => Self::UrlPrefix,
            AssetKind::IpAddr { .. } => Self::IpAddr,
            AssetKind::Cidr { .. } => Self::Cidr,
            AssetKind::Asn { .. } => Self::Asn,
            AssetKind::MobileAppId { .. } => Self::MobileAppId,
            AssetKind::SourceRepo { .. } => Self::SourceRepo,
            AssetKind::UnsupportedManual { .. } => Self::UnsupportedManual,
        }
    }
}

/// Composite key identifying a `(program_id, AssetKind)` transition-rate pool.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WhittleArmClassKey {
    /// Canonical program ID (e.g. `"hackerone:acme"`).
    pub program_id: String,
    /// Asset kind class for hierarchical pooling.
    pub asset_kind: AssetKindBucket,
}

impl WhittleArmClassKey {
    /// Creates a [`WhittleArmClassKey`] directly from a [`lodestone_core::AssetKind`].
    #[must_use]
    pub fn new(program_id: impl Into<String>, asset_kind: &AssetKind) -> Self {
        Self {
            program_id: program_id.into(),
            asset_kind: AssetKindBucket::from(asset_kind),
        }
    }

    /// Creates a [`WhittleArmClassKey`] from an explicit [`AssetKindBucket`].
    #[must_use]
    pub fn from_bucket(program_id: impl Into<String>, asset_kind: AssetKindBucket) -> Self {
        Self {
            program_id: program_id.into(),
            asset_kind,
        }
    }
}

/// Conjugate Beta pseudo-counts for a 2-state passive Markov transition kernel `(p_01, p_11)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BetaTransitionCounts {
    /// Beta success count for `Stable (0) -> Drifted (1)` transition (`alpha_01 > 0`).
    pub alpha_01: f64,
    /// Beta failure count for `Stable (0) -> Stable (0)` transition (`beta_01 > 0`).
    pub beta_01: f64,
    /// Beta success count for `Drifted (1) -> Drifted (1)` persistence (`alpha_11 > 0`).
    pub alpha_11: f64,
    /// Beta failure count for `Drifted (1) -> Stable (0)` self-resolution (`beta_11 > 0`).
    pub beta_11: f64,
}

impl Default for BetaTransitionCounts {
    fn default() -> Self {
        // Weakly informative forward-indexable prior: E[p_01] = 0.05, E[p_11] = 0.80.
        Self {
            alpha_01: 1.0,
            beta_01: 19.0,
            alpha_11: 8.0,
            beta_11: 2.0,
        }
    }
}

impl BetaTransitionCounts {
    /// Returns the sanitized posterior mean `p_01 = alpha_01 / (alpha_01 + beta_01) in (0, 1)`.
    #[must_use]
    pub fn p01_mean(&self) -> f64 {
        let a = sanitize_pos(self.alpha_01, 1.0).clamp(1e-6, 1e9);
        let b = sanitize_pos(self.beta_01, 19.0).clamp(1e-6, 1e9);
        (a / (a + b)).clamp(1e-6, 1.0 - 1e-6)
    }

    /// Returns the sanitized posterior mean `p_11 = alpha_11 / (alpha_11 + beta_11) in (0, 1)`.
    #[must_use]
    pub fn p11_mean(&self) -> f64 {
        let a = sanitize_pos(self.alpha_11, 8.0).clamp(1e-6, 1e9);
        let b = sanitize_pos(self.beta_11, 2.0).clamp(1e-6, 1e9);
        (a / (a + b)).clamp(1e-6, 1.0 - 1e-6)
    }

    /// Applies an exact single-window conjugate Beta transition observation.
    pub fn update_single_step(&mut self, prev_drifted: bool, now_drifted: bool) {
        self.sanitize_in_place();
        match (prev_drifted, now_drifted) {
            (false, true) => self.alpha_01 += 1.0,
            (false, false) => self.beta_01 += 1.0,
            (true, true) => self.alpha_11 += 1.0,
            (true, false) => self.beta_11 += 1.0,
        }
    }

    /// Applies a multi-window observation over `delta_windows >= 1.0` elapsed passive windows,
    /// bounding per-event survival weight to avoid one multi-month gap swamping the posterior.
    pub fn update_multi_window(
        &mut self,
        prev_drifted: bool,
        now_drifted: bool,
        delta_windows: f64,
    ) {
        self.sanitize_in_place();
        let w = sanitize_range(delta_windows, 1.0, 8.0, 1.0);
        match (prev_drifted, now_drifted) {
            (false, true) => {
                self.alpha_01 += 1.0;
                self.beta_01 += (w - 1.0).max(0.0);
            }
            (false, false) => {
                self.beta_01 += w;
            }
            (true, true) => {
                self.alpha_11 += w;
            }
            (true, false) => {
                self.beta_11 += 1.0;
                self.alpha_11 += (w - 1.0).max(0.0);
            }
        }
    }

    fn sanitize_in_place(&mut self) {
        self.alpha_01 = sanitize_pos(self.alpha_01, 1.0).clamp(1e-6, 1e9);
        self.beta_01 = sanitize_pos(self.beta_01, 19.0).clamp(1e-6, 1e9);
        self.alpha_11 = sanitize_pos(self.alpha_11, 8.0).clamp(1e-6, 1e9);
        self.beta_11 = sanitize_pos(self.beta_11, 2.0).clamp(1e-6, 1e9);
    }
}

/// Compact per-asset collapsing-bandit state (`32 B`, persisted inside `stage_watermarks`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WhittleAssetState {
    /// Collapsed drift belief right after the last probe (`0.0` = Stable, `1.0` = Drifted).
    pub last_belief: f64,
    /// UNIX timestamp (seconds) of the last completed scan/observation.
    pub last_probed_unix: i64,
    /// Total completed observations for this asset.
    pub observations: u64,
    /// Total drift/new-exposure observations for this asset.
    pub drift_events: u64,
}

impl WhittleAssetState {
    /// Creates a freshly observed asset state at `now_unix`.
    #[must_use]
    pub const fn new(drifted: bool, now_unix: i64) -> Self {
        Self {
            last_belief: if drifted { 1.0 } else { 0.0 },
            last_probed_unix: now_unix,
            observations: 1,
            drift_events: if drifted { 1 } else { 0 },
        }
    }
}

/// Configuration for [`WhittleRescanIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WhittleConfig {
    /// Discount factor `beta in (0, 1)` (default `0.90`).
    pub discount_beta: f64,
    /// Length of one discrete Markov passive window in seconds (default `3600.0` = 1 hour).
    pub window_secs: f64,
    /// Half-saturation scale `W_scale > 0` mapping `W(b)` to `[1.0, 3.0]` via
    /// `1 + 2 * W / (W + W_scale)` (`W == W_scale` yields `2.0x` urgency).
    pub urgency_scale: f64,
    /// Prior conjugate Beta transition counts for unseen `(program_id, AssetKind)` classes.
    #[serde(default)]
    pub default_prior: BetaTransitionCounts,
}

impl Default for WhittleConfig {
    fn default() -> Self {
        Self {
            discount_beta: 0.90,
            window_secs: 3600.0,
            urgency_scale: 1.0,
            default_prior: BetaTransitionCounts::default(),
        }
    }
}

/// Full diagnostic output emitted by [`WhittleRescanIndex::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WhittleEvaluation {
    /// Closed-form passive drift belief `b(delta_t) in [0, 1]`.
    pub belief: f64,
    /// Stationary passive drift probability `pi_inf in [0, 1]`.
    pub stationary_belief: f64,
    /// Posterior mean `p_01 = P(Drifted | Stable, passive)`.
    pub p01: f64,
    /// Posterior mean `p_11 = P(Drifted | Drifted, passive)`.
    pub p11: f64,
    /// True iff `p_11 >= p_01` (Mate et al. forward-threshold indexable).
    pub forward_indexable: bool,
    /// Exact closed-form Mate et al. Whittle index `W(b; p01, p11, beta) >= 0`.
    pub whittle_index: f64,
    /// Bounded proactive re-monitoring urgency multiplier strictly in `[1.0, 3.0]`.
    pub urgency_multiplier: f64,
}

/// Serializable entry for one `(program_id, AssetKind)` conjugate Beta transition pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhittleClassEntry {
    /// Composite class key.
    pub key: WhittleArmClassKey,
    /// Learned conjugate Beta counts.
    pub counts: BetaTransitionCounts,
}

/// Serializable entry for one tracked asset's collapsing-bandit state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WhittleAssetEntry {
    /// Canonical asset identifier.
    pub asset_id: String,
    /// Compact 32-byte per-asset state.
    pub state: WhittleAssetState,
}

/// JSON/TOML-friendly snapshot of [`WhittleRescanIndex`] for persistence in `stage_watermarks`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WhittleSnapshot {
    /// Active scheduler configuration.
    #[serde(default)]
    pub config: WhittleConfig,
    /// Learned `(program_id, AssetKind)` conjugate Beta transition tables.
    #[serde(default)]
    pub classes: Vec<WhittleClassEntry>,
    /// Tracked per-asset belief-collapse states.
    #[serde(default)]
    pub assets: Vec<WhittleAssetEntry>,
}

/// Closed-form Collapsing Restless Bandit re-monitoring urgency engine (`#93` Upgrade #2).
///
/// Tracks conjugate Beta drift transition counts per `(program_id, AssetKind)` and compact
/// per-asset observation states, computing exact Mate et al. (NeurIPS 2020) Whittle indices
/// in `O(1)` time (`< 50 ns`/asset). Enforces bounded FIFO caps (`16_384`) on both maps.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "WhittleSnapshot", into = "WhittleSnapshot")]
pub struct WhittleRescanIndex {
    config: WhittleConfig,
    classes: BTreeMap<WhittleArmClassKey, BetaTransitionCounts>,
    assets: BTreeMap<String, WhittleAssetState>,
    class_order: VecDeque<WhittleArmClassKey>,
    asset_order: VecDeque<String>,
}

impl PartialEq for WhittleRescanIndex {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.classes == other.classes
            && self.assets == other.assets
    }
}

impl Default for WhittleRescanIndex {
    fn default() -> Self {
        Self::new(WhittleConfig::default())
    }
}

impl From<WhittleSnapshot> for WhittleRescanIndex {
    fn from(snap: WhittleSnapshot) -> Self {
        Self::from_snapshot(snap)
    }
}

impl From<WhittleRescanIndex> for WhittleSnapshot {
    fn from(index: WhittleRescanIndex) -> Self {
        index.snapshot()
    }
}

impl WhittleRescanIndex {
    /// Constructs a new [`WhittleRescanIndex`] with explicit [`WhittleConfig`].
    #[must_use]
    pub fn new(config: WhittleConfig) -> Self {
        Self {
            config,
            classes: BTreeMap::new(),
            assets: BTreeMap::new(),
            class_order: VecDeque::new(),
            asset_order: VecDeque::new(),
        }
    }

    fn ensure_class_capacity(&mut self, key: &WhittleArmClassKey) {
        if self.classes.contains_key(key) {
            return;
        }
        while self.classes.len() >= MAX_WHITTLE_CLASSES {
            if let Some(old) = self.class_order.pop_front() {
                self.classes.remove(&old);
            } else if let Some(first) = self.classes.keys().next().cloned() {
                self.classes.remove(&first);
            } else {
                break;
            }
        }
        self.class_order.push_back(key.clone());
    }

    fn insert_new_asset(&mut self, asset_id: String, state: WhittleAssetState) {
        if !self.assets.contains_key(&asset_id) {
            while self.assets.len() >= MAX_WHITTLE_ASSETS {
                if let Some(old) = self.asset_order.pop_front() {
                    self.assets.remove(&old);
                } else if let Some(first) = self.assets.keys().next().cloned() {
                    self.assets.remove(&first);
                } else {
                    break;
                }
            }
            self.asset_order.push_back(asset_id.clone());
        }
        self.assets.insert(asset_id, state);
    }

    /// Returns a shared reference to the active [`WhittleConfig`].
    #[must_use]
    pub const fn config(&self) -> &WhittleConfig {
        &self.config
    }

    /// Returns the number of tracked per-asset states.
    #[must_use]
    pub fn tracked_asset_count(&self) -> usize {
        self.assets.len()
    }

    /// Returns the number of tracked `(program_id, AssetKind)` transition classes.
    #[must_use]
    pub fn tracked_class_count(&self) -> usize {
        self.classes.len()
    }

    /// Returns the learned conjugate Beta transition counts for `key`, or the configured prior.
    #[must_use]
    pub fn class_counts(&self, key: &WhittleArmClassKey) -> BetaTransitionCounts {
        self.classes
            .get(key)
            .copied()
            .unwrap_or(self.config.default_prior)
    }

    /// Returns the compact tracked state for `asset_id`, if previously observed.
    #[must_use]
    pub fn asset_state(&self, asset_id: &str) -> Option<WhittleAssetState> {
        self.assets.get(asset_id).copied()
    }

    /// Records a single-window transition observation directly into `(program_id, AssetKind)`.
    pub fn observe_transition(
        &mut self,
        class_key: &WhittleArmClassKey,
        prev_drifted: bool,
        now_drifted: bool,
    ) {
        self.ensure_class_capacity(class_key);
        let counts = self
            .classes
            .entry(class_key.clone())
            .or_insert(self.config.default_prior);
        counts.update_single_step(prev_drifted, now_drifted);
    }

    /// Records a completed rescan of `asset_id` at `now_unix`, updating both the per-asset
    /// collapsed belief and the `(program_id, AssetKind)` conjugate Beta transition kernel.
    pub fn observe_rescan(
        &mut self,
        class_key: &WhittleArmClassKey,
        asset_id: &str,
        drifted: bool,
        now_unix: i64,
    ) {
        let window_secs = sanitize_pos(self.config.window_secs, 3600.0).clamp(1.0, 86_400.0 * 30.0);

        if let Some(prev) = self.assets.get_mut(asset_id) {
            let transition_update = if now_unix >= prev.last_probed_unix {
                let dt_secs = now_unix.saturating_sub(prev.last_probed_unix) as f64;
                let dt_windows = (dt_secs / window_secs).max(1.0);
                let prev_drifted = prev.last_belief >= 0.5;
                prev.last_probed_unix = now_unix;
                prev.last_belief = if drifted { 1.0 } else { 0.0 };
                Some((prev_drifted, dt_windows))
            } else {
                None
            };
            prev.observations = prev.observations.saturating_add(1);
            if drifted {
                prev.drift_events = prev.drift_events.saturating_add(1);
            }
            if let Some((prev_drifted, dt_windows)) = transition_update {
                self.ensure_class_capacity(class_key);
                let counts = self
                    .classes
                    .entry(class_key.clone())
                    .or_insert(self.config.default_prior);
                counts.update_multi_window(prev_drifted, drifted, dt_windows);
            }
        } else {
            self.insert_new_asset(
                asset_id.to_string(),
                WhittleAssetState::new(drifted, now_unix),
            );
        }
    }

    /// Collapses `asset_id`'s belief back to `Stable (0.0)` at `now_unix` after an observed
    /// drift has been fully ingested and baselined.
    pub fn mark_baseline_synced(&mut self, asset_id: &str, now_unix: i64) {
        if let Some(state) = self.assets.get_mut(asset_id) {
            state.last_belief = 0.0;
            if now_unix > state.last_probed_unix {
                state.last_probed_unix = now_unix;
            }
        } else {
            self.insert_new_asset(
                asset_id.to_string(),
                WhittleAssetState::new(false, now_unix),
            );
        }
    }

    /// Evaluates the closed-form Whittle index and `[1.0, 3.0]` proactive re-monitoring urgency
    /// multiplier for `asset_id` in `class_key` at `now_unix` (or explicit `fallback_hours_since_scan`
    /// when `asset_id` has no stored timestamp yet).
    #[must_use]
    pub fn evaluate(
        &self,
        class_key: &WhittleArmClassKey,
        asset_id: &str,
        now_unix: i64,
        fallback_hours_since_scan: f64,
    ) -> WhittleEvaluation {
        let counts = self.class_counts(class_key);
        let p01 = counts.p01_mean();
        let p11 = counts.p11_mean();
        let window_secs = sanitize_pos(self.config.window_secs, 3600.0).clamp(1.0, 86_400.0 * 30.0);

        let (b0, delta_windows) = match self.assets.get(asset_id) {
            Some(st) => {
                let dt_secs = now_unix.saturating_sub(st.last_probed_unix).max(0) as f64;
                (
                    sanitize_range(st.last_belief, 0.0, 1.0, 0.0),
                    dt_secs / window_secs,
                )
            }
            None => {
                let hours = sanitize_nonneg(fallback_hours_since_scan, 0.0).min(87_600.0);
                (0.0, (hours * 3600.0) / window_secs)
            }
        };

        self.evaluate_raw(b0, p01, p11, delta_windows)
    }

    /// Evaluates the closed-form Whittle index directly from `(b0, p01, p11, delta_windows)`
    /// in `O(1)` time (`< 50 ns`/asset in release) without map lookup.
    #[inline]
    #[must_use]
    pub fn evaluate_raw(
        &self,
        b0: f64,
        p01: f64,
        p11: f64,
        delta_windows: f64,
    ) -> WhittleEvaluation {
        let b0_clean = sanitize_range(b0, 0.0, 1.0, 0.0);
        let p01_clean = sanitize_range(p01, 0.0, 1.0, 0.05);
        let p11_clean = sanitize_range(p11, 0.0, 1.0, 0.80);
        let beta = sanitize_range(self.config.discount_beta, 0.0, 0.9999, 0.90);
        let scale = sanitize_pos(self.config.urgency_scale, 1.0).clamp(1e-3, 1e6);
        let dt = sanitize_nonneg(delta_windows, 0.0);

        let forward_indexable = is_forward_indexable(p01_clean, p11_clean);
        let stationary_belief = stationary_drift_prob(p01_clean, p11_clean);

        // Fast exact O(1) closed-form path when starting from clean collapsed state `b0 == 0.0`
        // on a forward-indexable arm: shares `delta^(L-1)` between `b(dt)` and `(beta*delta)^(L-1)`
        // using a single branchless paired binary-exponentiation loop (0 libm pow/ln/round calls).
        let (belief, whittle_index) = if b0_clean == 0.0
            && dt > 0.0
            && beta > 1e-12
            && p11_clean > p01_clean + 1e-12
            && stationary_belief > 1e-12
        {
            let delta = (p11_clean - p01_clean).clamp(0.0, 1.0);
            let l_trunc = if dt <= 100_000.0 { dt as u32 } else { u32::MAX };
            if (1..=100_000).contains(&l_trunc) && (dt - f64::from(l_trunc)).abs() < 1e-12 {
                if l_trunc <= 1 {
                    let b = (stationary_belief * (1.0 - delta)).clamp(0.0, 1.0);
                    (b, b)
                } else {
                    let lm1 = l_trunc - 1;
                    let (delta_lm1, beta_lm1) = powu_pair_fast(delta, beta, lm1);
                    let delta_l = delta_lm1 * delta;
                    let b = (stationary_belief * (1.0 - delta_l)).clamp(0.0, 1.0);
                    let bd_lm1 = beta_lm1 * delta_lm1;
                    let w =
                        whittle_from_powers(b, stationary_belief, delta, beta, beta_lm1, bd_lm1);
                    (b, w)
                }
            } else {
                let b = evolve_passive_belief(0.0, p01_clean, p11_clean, dt);
                let w = if dt <= 1.0 {
                    b
                } else if dt > 100_000.0 {
                    whittle_closed_form_for_l_real(b, stationary_belief, delta, beta, dt.ceil())
                } else {
                    let l_u32 = (dt.ceil() as u32).max(2);
                    whittle_closed_form_for_l(b, stationary_belief, delta, beta, l_u32)
                };
                (b, w)
            }
        } else {
            let b = evolve_passive_belief(b0_clean, p01_clean, p11_clean, dt);
            let w = compute_whittle_index(b, p01_clean, p11_clean, beta);
            (b, w)
        };

        let urgency_multiplier = whittle_to_urgency_multiplier(whittle_index, scale);

        WhittleEvaluation {
            belief,
            stationary_belief,
            p01: p01_clean,
            p11: p11_clean,
            forward_indexable,
            whittle_index,
            urgency_multiplier,
        }
    }

    /// Convenience helper returning just the bounded `[1.0, 3.0]` proactive re-monitoring
    /// urgency multiplier for `asset_id`.
    #[must_use]
    pub fn urgency_multiplier(
        &self,
        class_key: &WhittleArmClassKey,
        asset_id: &str,
        now_unix: i64,
        fallback_hours_since_scan: f64,
    ) -> f64 {
        self.evaluate(class_key, asset_id, now_unix, fallback_hours_since_scan)
            .urgency_multiplier
    }

    /// Exports a deterministic JSON/TOML-serializable [`WhittleSnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> WhittleSnapshot {
        WhittleSnapshot {
            config: self.config,
            classes: self
                .classes
                .iter()
                .map(|(k, &v)| WhittleClassEntry {
                    key: k.clone(),
                    counts: v,
                })
                .collect(),
            assets: self
                .assets
                .iter()
                .map(|(id, &st)| WhittleAssetEntry {
                    asset_id: id.clone(),
                    state: st,
                })
                .collect(),
        }
    }

    /// Reconstructs a [`WhittleRescanIndex`] from a persisted [`WhittleSnapshot`], sanitizing
    /// all restored transition counts and beliefs against corrupt/non-finite payloads.
    #[must_use]
    pub fn from_snapshot(snap: WhittleSnapshot) -> Self {
        let mut cfg = snap.config;
        cfg.discount_beta = sanitize_range(cfg.discount_beta, 0.0, 0.9999, 0.90);
        cfg.window_secs = sanitize_pos(cfg.window_secs, 3600.0).clamp(1.0, 86_400.0 * 30.0);
        cfg.urgency_scale = sanitize_pos(cfg.urgency_scale, 1.0).clamp(1e-3, 1e6);
        cfg.default_prior.sanitize_in_place();

        let mut classes = BTreeMap::new();
        let mut class_order = VecDeque::new();
        for mut entry in snap.classes {
            entry.counts.sanitize_in_place();
            if !classes.contains_key(&entry.key) {
                if classes.len() >= MAX_WHITTLE_CLASSES {
                    continue;
                }
                class_order.push_back(entry.key.clone());
            }
            classes.insert(entry.key, entry.counts);
        }

        let mut assets = BTreeMap::new();
        let mut asset_order = VecDeque::new();
        for mut entry in snap.assets {
            entry.state.last_belief = sanitize_range(entry.state.last_belief, 0.0, 1.0, 0.0);
            if !assets.contains_key(&entry.asset_id) {
                if assets.len() >= MAX_WHITTLE_ASSETS {
                    continue;
                }
                asset_order.push_back(entry.asset_id.clone());
            }
            assets.insert(entry.asset_id, entry.state);
        }

        Self {
            config: cfg,
            classes,
            assets,
            class_order,
            asset_order,
        }
    }
}

/// Checks the Mate et al. (NeurIPS 2020) forward-threshold indexability condition `p_11 >= p_01`.
#[inline]
#[must_use]
pub fn is_forward_indexable(p01: f64, p11: f64) -> bool {
    p01.is_finite()
        && p11.is_finite()
        && (0.0..=1.0).contains(&p01)
        && (0.0..=1.0).contains(&p11)
        && p11 >= p01
}

/// Computes the stationary passive drift probability `pi_inf = p_01 / (1 - p_11 + p_01)`.
#[inline]
#[must_use]
pub fn stationary_drift_prob(p01: f64, p11: f64) -> f64 {
    let p01_c = sanitize_range(p01, 0.0, 1.0, 0.05);
    let p11_c = sanitize_range(p11, 0.0, 1.0, 0.80);
    let denom = 1.0 - p11_c + p01_c;
    if denom <= 1e-12 {
        // Absorbing degenerate chain (p01 == 0, p11 == 1): no unique stationary distribution.
        0.0
    } else {
        (p01_c / denom).clamp(0.0, 1.0)
    }
}

/// Closed-form passive belief evolution after `delta_windows >= 0` unprobed windows:
///
/// $$b(\Delta t) = \pi_\infty + (b_0 - \pi_\infty)(p_{11} - p_{01})^{\Delta t}$$
#[inline]
#[must_use]
pub fn evolve_passive_belief(b0: f64, p01: f64, p11: f64, delta_windows: f64) -> f64 {
    let b0_c = sanitize_range(b0, 0.0, 1.0, 0.0);
    let p01_c = sanitize_range(p01, 0.0, 1.0, 0.05);
    let p11_c = sanitize_range(p11, 0.0, 1.0, 0.80);
    let dt = sanitize_nonneg(delta_windows, 0.0);
    if dt <= 0.0 {
        return b0_c;
    }

    let delta = p11_c - p01_c;
    let denom = 1.0 - delta;
    if denom <= 1e-12 {
        // Absorbing chain (p01 == 0, p11 == 1): belief stays constant at b0.
        return b0_c;
    }
    let pi_inf = (p01_c / denom).clamp(0.0, 1.0);

    let factor = if delta > 0.0 {
        fast_pos_pow(delta, dt)
    } else if delta == 0.0 {
        0.0
    } else {
        // Anti-persistent arm (p11 < p01): safe real-valued continuation without NaN from negative base.
        let mag = fast_pos_pow(delta.abs(), dt);
        let rounded = dt.round();
        if (dt - rounded).abs() < 1e-9 {
            if rounded < ((1_u64 << 53) as f64) {
                let parity = (rounded as u64) & 1;
                if parity == 0 {
                    mag
                } else {
                    -mag
                }
            } else {
                // Every IEEE-754 f64 >= 2^53 has ULP >= 2.0 and is an exact even integer.
                mag
            }
        } else {
            mag * (std::f64::consts::PI * dt).cos()
        }
    };

    sanitize_range(pi_inf + (b0_c - pi_inf) * factor, 0.0, 1.0, pi_inf)
}

/// Inline branchless binary exponentiation by squaring (`O(log exp)`, zero libm call overhead).
#[inline]
fn powu_fast(mut base: f64, mut exp: u32) -> f64 {
    let mut acc = 1.0_f64;
    while exp > 0 {
        let mul = if (exp & 1) != 0 { base } else { 1.0 };
        acc *= mul;
        exp >>= 1;
        base *= base;
    }
    acc
}

/// Simultaneously computes `(a^exp, b^exp)` via one shared branchless binary-exponentiation loop
/// so both FP multiply chains execute in parallel with zero branch mispredictions.
#[inline]
fn powu_pair_fast(mut a: f64, mut b: f64, mut exp: u32) -> (f64, f64) {
    let mut acc_a = 1.0_f64;
    let mut acc_b = 1.0_f64;
    while exp > 0 {
        let bit = (exp & 1) != 0;
        acc_a *= if bit { a } else { 1.0 };
        acc_b *= if bit { b } else { 1.0 };
        exp >>= 1;
        a *= a;
        b *= b;
    }
    (acc_a, acc_b)
}

#[inline]
fn fast_pos_pow(base: f64, exp: f64) -> f64 {
    if exp <= 0.0 {
        return 1.0;
    }
    if base <= 0.0 {
        return 0.0;
    }
    if base >= 1.0 {
        return 1.0;
    }
    if exp <= 100_000.0 {
        let trunc = exp as u32;
        if (exp - f64::from(trunc)).abs() < 1e-12 {
            return powu_fast(base, trunc);
        }
    }
    let arg = exp * base.ln();
    if arg < -700.0 || !arg.is_finite() {
        0.0
    } else {
        arg.exp()
    }
}

#[inline]
fn whittle_from_powers(
    b: f64,
    pi_inf: f64,
    delta: f64,
    beta: f64,
    beta_lm1: f64,
    bd_lm1: f64,
) -> f64 {
    // Combine both reciprocals into a single hardware division for < 50 ns/asset latency.
    let one_minus_b = 1.0 - beta;
    let one_minus_bd = 1.0 - beta * delta;
    let inv_prod = 1.0 / (one_minus_b * one_minus_bd);
    let inv_one_minus_b = one_minus_bd * inv_prod;
    let inv_one_minus_bd = one_minus_b * inv_prod;
    let beta_l = beta_lm1 * beta;

    let s_l =
        pi_inf * ((1.0 - beta_lm1) * inv_one_minus_b - delta * (1.0 - bd_lm1) * inv_one_minus_bd);
    let w = (1.0 - beta_l) * inv_one_minus_b * b - beta * s_l;
    if w.is_finite() && w >= 0.0 {
        w
    } else {
        b
    }
}

#[inline]
fn whittle_closed_form_for_l(b: f64, pi_inf: f64, delta: f64, beta: f64, l_u32: u32) -> f64 {
    let lm1 = l_u32.saturating_sub(1).max(1);
    let (beta_lm1, bd_lm1) = powu_pair_fast(beta, beta * delta, lm1);
    whittle_from_powers(b, pi_inf, delta, beta, beta_lm1, bd_lm1)
}

#[inline]
fn whittle_closed_form_for_l_real(
    b: f64,
    pi_inf: f64,
    delta: f64,
    beta: f64,
    l_real: f64,
) -> f64 {
    if !l_real.is_finite() {
        return whittle_from_powers(b, pi_inf, delta, beta, 0.0, 0.0);
    }
    let lm1 = (l_real - 1.0).max(1.0);
    let beta_arg = lm1 * beta.ln();
    let beta_lm1 = if beta_arg < -700.0 || !beta_arg.is_finite() {
        0.0
    } else {
        beta_arg.exp()
    };
    let bd = beta * delta;
    let bd_arg = if bd > 0.0 {
        lm1 * bd.ln()
    } else {
        f64::NEG_INFINITY
    };
    let bd_lm1 = if bd_arg < -700.0 || !bd_arg.is_finite() {
        0.0
    } else {
        bd_arg.exp()
    };
    whittle_from_powers(b, pi_inf, delta, beta, beta_lm1, bd_lm1)
}

/// Exact `O(1)` closed-form Mate et al. (NeurIPS 2020) Whittle index `W(b; p01, p11, beta)`
/// for a 2-state belief-collapsing Markov arm.
///
/// For forward-threshold indexable arms (`p_11 >= p_01`), returns the exact passive subsidy `m`
/// at which rescanning (collapsing and resetting the baseline to `Stable`) equals passive waiting.
/// For anti-persistent arms (`p_11 < p_01`) or myopic discount (`beta == 0`), safely falls back
/// to the monotone myopic Whittle index `b`.
#[inline]
#[must_use]
pub fn compute_whittle_index(belief: f64, p01: f64, p11: f64, discount_beta: f64) -> f64 {
    let b = sanitize_range(belief, 0.0, 1.0, 0.0);
    let p01_c = sanitize_range(p01, 0.0, 1.0, 0.05);
    let p11_c = sanitize_range(p11, 0.0, 1.0, 0.80);
    let beta = sanitize_range(discount_beta, 0.0, 0.9999, 0.90);

    if b <= 0.0 || beta <= 1e-12 || p11_c <= p01_c + 1e-12 {
        return b;
    }

    let delta = (p11_c - p01_c).clamp(0.0, 1.0);
    let one_minus_delta = 1.0 - delta;
    if one_minus_delta <= 1e-12 {
        // Absorbing chain (p01 == 0, p11 == 1): exact discounted value of syncing drift = b / (1 - beta).
        return (b / (1.0 - beta)).max(0.0);
    }

    let pi_inf = (p01_c / one_minus_delta).clamp(0.0, 1.0);
    let inv_one_minus_bd = 1.0 / (1.0 - beta * delta);

    if pi_inf <= 1e-12 || b >= pi_inf {
        return (b * inv_one_minus_bd).max(0.0);
    }

    if b <= p01_c {
        // First hitting time L(b) = 1 => S_1 = 0 => W(b) = b.
        return b;
    }

    // Exact first hitting time L = ceil(ln(1 - b / pi_inf) / ln(delta)) >= 2.
    let one_minus_ratio = 1.0 - (b / pi_inf);
    if one_minus_ratio <= 1e-15 {
        return (pi_inf * inv_one_minus_bd).max(0.0);
    }

    let ln_delta = delta.ln();
    if !ln_delta.is_finite() || ln_delta >= 0.0 {
        return (b * inv_one_minus_bd).max(0.0);
    }

    let l_real = (one_minus_ratio.ln() / ln_delta).ceil();
    if !l_real.is_finite() || l_real > 100_000.0 {
        return whittle_closed_form_for_l_real(b, pi_inf, delta, beta, l_real);
    }

    let l_u32 = (l_real as u32).max(2);
    whittle_closed_form_for_l(b, pi_inf, delta, beta, l_u32)
}

/// Maps a non-negative Whittle index `W >= 0` into the bounded `[1.0, 3.0]` proactive
/// re-monitoring urgency multiplier via the smooth Michaelis–Menten saturation map:
/// `1.0 + 2.0 * W / (W + urgency_scale)`.
#[inline]
#[must_use]
pub fn whittle_to_urgency_multiplier(whittle_index: f64, urgency_scale: f64) -> f64 {
    let w = sanitize_nonneg(whittle_index, 0.0);
    let scale = sanitize_pos(urgency_scale, 1.0).clamp(1e-3, 1e6);
    let mult = 1.0 + 2.0 * (w / (w + scale));
    sanitize_range(mult, 1.0, 3.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::net::{IpAddr, Ipv4Addr};
    use std::time::Instant;

    /// Independent numerical Bellman Value Iteration oracle for verifying our closed-form
    /// Whittle index `W(b; p01, p11, beta)` satisfies `Q_m(b, active) == Q_m(b, passive)` at `m = W(b)`.
    fn bellman_q_gap(b: f64, p01: f64, p11: f64, beta: f64, subsidy_m: f64) -> f64 {
        // Discretize belief space [0, 1] onto a dense grid for independent verification.
        const N: usize = 2001;
        let mut v = vec![0.0_f64; N];
        let mut v_next = vec![0.0_f64; N];
        let step = 1.0 / ((N - 1) as f64);

        let interp = |vals: &[f64], x: f64| -> f64 {
            let clamped = x.clamp(0.0, 1.0);
            let pos = clamped / step;
            let i0 = (pos.floor() as usize).min(N - 2);
            let frac = pos - (i0 as f64);
            vals[i0] * (1.0 - frac) + vals[i0 + 1] * frac
        };

        for _ in 0..400 {
            let v_reset = interp(&v, p01);
            let mut max_diff = 0.0_f64;
            for (i, slot) in v_next.iter_mut().enumerate() {
                let x = (i as f64) * step;
                let tau_x = p01 + (p11 - p01) * x;
                let q_act = 1.0 + beta * v_reset;
                let q_pas = (1.0 - x) + subsidy_m + beta * interp(&v, tau_x);
                let best = q_act.max(q_pas);
                let diff = (best - v[i]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                *slot = best;
            }
            std::mem::swap(&mut v, &mut v_next);
            if max_diff < 1e-11 {
                break;
            }
        }

        let tau_b = p01 + (p11 - p01) * b;
        let q_act = 1.0 + beta * interp(&v, p01);
        let q_pas = (1.0 - b) + subsidy_m + beta * interp(&v, tau_b);
        q_act - q_pas
    }

    #[test]
    fn closed_form_whittle_index_matches_bellman_value_iteration_oracle() {
        let cases = [
            (0.05, 0.85, 0.90, 0.02),
            (0.05, 0.85, 0.90, 0.12),
            (0.05, 0.85, 0.90, 0.24),
            (0.05, 0.85, 0.90, 0.65),
            (0.15, 0.92, 0.85, 0.40),
            (0.15, 0.92, 0.85, 0.80),
            (0.20, 0.70, 0.95, 0.35),
            (0.10, 0.90, 0.90, 0.50), // exact stationary point pi_inf = 0.5
        ];

        for (p01, p11, beta, b) in cases {
            let w = compute_whittle_index(b, p01, p11, beta);
            let gap = bellman_q_gap(b, p01, p11, beta, w);
            assert!(
                gap.abs() < 1e-4,
                "Bellman indifference mismatch for (p01={p01}, p11={p11}, beta={beta}, b={b}): W={w}, Q_act - Q_pas={gap}"
            );
        }
    }

    #[test]
    fn closed_form_passive_belief_evolution_matches_recursive_markov_chain() {
        let p01 = 0.08;
        let p11 = 0.88;
        let pi = stationary_drift_prob(p01, p11);
        assert!((pi - 0.40).abs() < 1e-12);

        // From Stable (b0 = 0.0)
        let mut b_rec = 0.0_f64;
        for step in 0..=25_u32 {
            let b_cf = evolve_passive_belief(0.0, p01, p11, f64::from(step));
            assert!(
                (b_cf - b_rec).abs() < 1e-12,
                "step {step}: cf={b_cf}, rec={b_rec}"
            );
            b_rec = p01 + (p11 - p01) * b_rec;
        }

        // From Drifted (b0 = 1.0)
        let mut b_rec_hi = 1.0_f64;
        for step in 0..=25_u32 {
            let b_cf = evolve_passive_belief(1.0, p01, p11, f64::from(step));
            assert!(
                (b_cf - b_rec_hi).abs() < 1e-12,
                "hi step {step}: cf={b_cf}, rec={b_rec_hi}"
            );
            b_rec_hi = p01 + (p11 - p01) * b_rec_hi;
        }

        // Asymptotic convergence to pi_inf
        let b_inf = evolve_passive_belief(0.0, p01, p11, 500.0);
        assert!((b_inf - pi).abs() < 1e-12);
    }

    #[test]
    fn whittle_index_is_continuous_at_threshold_boundaries_and_stationary_point() {
        let p01 = 0.08;
        let p11 = 0.88;
        let beta = 0.92;
        let pi = stationary_drift_prob(p01, p11);
        let eps = 1e-9;

        for k in 1..=10_u32 {
            let bk = evolve_passive_belief(0.0, p01, p11, f64::from(k));
            let w_left = compute_whittle_index(bk - eps, p01, p11, beta);
            let w_at = compute_whittle_index(bk, p01, p11, beta);
            let w_right = compute_whittle_index(bk + eps, p01, p11, beta);
            assert!(
                (w_at - w_left).abs() < 1e-5 && (w_right - w_at).abs() < 1e-5,
                "discontinuity at b({k})={bk}: left={w_left}, at={w_at}, right={w_right}"
            );
        }

        // Continuity across b == pi_inf
        let w_below = compute_whittle_index(pi - 1e-8, p01, p11, beta);
        let w_pi = compute_whittle_index(pi, p01, p11, beta);
        let w_above = compute_whittle_index(pi + 1e-8, p01, p11, beta);
        assert!(
            (w_pi - w_below).abs() < 1e-5 && (w_above - w_pi).abs() < 1e-5,
            "discontinuity at pi_inf={pi}: below={w_below}, at={w_pi}, above={w_above}"
        );
    }

    #[test]
    fn monotonicity_in_elapsed_time_and_higher_churn_outpaces_quiet_assets() {
        let mut idx = WhittleRescanIndex::default();
        let now = 1_700_000_000_i64;
        let stable_key = WhittleArmClassKey::from_bucket("h1:stable", AssetKindBucket::ApexDomain);
        let churn_key =
            WhittleArmClassKey::from_bucket("h1:churny", AssetKindBucket::WildcardDomain);

        // Train low-churn vs high-churn transition posteriors
        for _ in 0..40 {
            idx.observe_transition(&stable_key, false, false);
        }
        for _ in 0..20 {
            idx.observe_transition(&churn_key, false, true);
            idx.observe_transition(&churn_key, true, true);
        }

        idx.mark_baseline_synced("quiet.example", now);
        idx.mark_baseline_synced("churn.example", now);

        // Strictly monotone urgency as elapsed time grows from 0h -> 72h
        let mut prev_mult = 0.0_f64;
        for hours in [0_i64, 1, 4, 12, 24, 72] {
            let t = now + hours * 3600;
            let eval = idx.evaluate(&churn_key, "churn.example", t, 0.0);
            assert!(eval.forward_indexable);
            assert!((1.0..=3.0).contains(&eval.urgency_multiplier));
            assert!(
                eval.urgency_multiplier > prev_mult,
                "expected strictly increasing urgency at {hours}h: {} <= {}",
                eval.urgency_multiplier,
                prev_mult
            );
            prev_mult = eval.urgency_multiplier;
        }

        // At equal elapsed time (12h), high-churn asset strictly outranks low-churn asset
        let t12 = now + 12 * 3600;
        let u_stable = idx.urgency_multiplier(&stable_key, "quiet.example", t12, 0.0);
        let u_churn = idx.urgency_multiplier(&churn_key, "churn.example", t12, 0.0);
        assert!(
            u_churn > u_stable + 0.3,
            "high-churn ({u_churn}) must strongly exceed low-churn ({u_stable})"
        );
    }

    #[test]
    fn special_cases_iid_myopic_indexability_and_nan_guards() {
        // i.i.d. arm (p11 == p01): W(b) == b exactly
        assert!(is_forward_indexable(0.3, 0.3));
        for b in [0.0, 0.15, 0.3, 0.7, 1.0] {
            let w = compute_whittle_index(b, 0.3, 0.3, 0.95);
            assert!((w - b).abs() < 1e-12, "i.i.d. arm mismatch at b={b}: {w}");
        }

        // Myopic beta == 0: W(b) == b
        let w_myopic = compute_whittle_index(0.42, 0.05, 0.90, 0.0);
        assert!((w_myopic - 0.42).abs() < 1e-12);

        // Anti-persistent arm (p11 < p01): not forward-indexable, safe monotone fallback, 0 NaN
        assert!(!is_forward_indexable(0.7, 0.2));
        let b_anti = evolve_passive_belief(0.1, 0.7, 0.2, 2.5);
        assert!(b_anti.is_finite() && (0.0..=1.0).contains(&b_anti));
        let w_anti = compute_whittle_index(b_anti, 0.7, 0.2, 0.90);
        assert!((w_anti - b_anti).abs() < 1e-12);

        // NaN / Inf inputs never produce NaN/Inf
        let idx = WhittleRescanIndex::default();
        let eval = idx.evaluate_raw(f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
        assert!(eval.belief.is_finite() && (0.0..=1.0).contains(&eval.belief));
        assert!(eval.whittle_index.is_finite() && eval.whittle_index >= 0.0);
        assert!(
            eval.urgency_multiplier.is_finite() && (1.0..=3.0).contains(&eval.urgency_multiplier)
        );
    }

    #[test]
    fn conjugate_beta_updates_all_asset_kinds_and_serde_snapshot_roundtrip() {
        let mut idx = WhittleRescanIndex::default();
        let kinds = [
            AssetKind::ApexDomain {
                domain: "a.example".into(),
            },
            AssetKind::WildcardDomain {
                base_domain: "example.com".into(),
                include_apex: true,
            },
            AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "api.example.com".into(),
                port: None,
                path_prefix: "/v1".into(),
            },
            AssetKind::IpAddr {
                ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10)),
            },
            AssetKind::Cidr {
                network: "203.0.113.0/24".into(),
            },
            AssetKind::Asn { asn: 64500 },
            AssetKind::MobileAppId {
                store: "ios".into(),
                app_id: "com.example.app".into(),
            },
            AssetKind::SourceRepo {
                host: "github.com".into(),
                org: "acme".into(),
                repo: "web".into(),
            },
            AssetKind::UnsupportedManual {
                raw_type: "hardware".into(),
            },
        ];

        let base_t = 1_700_100_000_i64;
        for (i, kind) in kinds.iter().enumerate() {
            let key = WhittleArmClassKey::new("h1:acme", kind);
            let asset = format!("asset_{i}");
            idx.observe_rescan(&key, &asset, false, base_t);
            idx.observe_rescan(&key, &asset, true, base_t + 3600);
            idx.observe_rescan(&key, &asset, true, base_t + 7200);
            idx.observe_rescan(&key, &asset, false, base_t + 10_800);

            let counts = idx.class_counts(&key);
            assert!(counts.alpha_01 > 1.0);
            assert!(counts.alpha_11 > 8.0);
            assert!(counts.beta_11 > 2.0);
            let st = idx.asset_state(&asset).expect("asset tracked");
            assert_eq!(st.observations, 4);
            assert_eq!(st.drift_events, 2);
            assert_eq!(st.last_belief, 0.0);
        }

        // JSON snapshot round-trip (verifies zero "key must be a string" serde errors)
        let json = serde_json::to_string(&idx).expect("serialize WhittleRescanIndex");
        let restored: WhittleRescanIndex =
            serde_json::from_str(&json).expect("deserialize WhittleRescanIndex");
        assert_eq!(idx, restored);

        let snap = idx.snapshot();
        let snap_toml = toml::to_string_pretty(&snap).expect("serialize WhittleSnapshot toml");
        let snap_parsed: WhittleSnapshot =
            toml::from_str(&snap_toml).expect("deserialize WhittleSnapshot toml");
        assert_eq!(snap, snap_parsed);
    }

    #[test]
    fn whittle_o1_latency_smoke_benchmark() {
        let idx = WhittleRescanIndex::default();
        let n = 20_000_u32;
        let t0 = Instant::now();
        let mut acc = 0.0_f64;
        for i in 0..n {
            let dt = f64::from(i % 72);
            let eval = idx.evaluate_raw(0.0, 0.08, 0.88, dt);
            acc += eval.urgency_multiplier;
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64 / f64::from(n);
        eprintln!("[whittle_eval] {elapsed_ns:.1} ns/asset (n={n})");
        assert!(acc > f64::from(n));
        // Even in unoptimized debug mode, O(1) evaluation finishes well under 5 us/asset
        // (and < 50 ns/asset in --release).
        assert!(
            elapsed_ns < 5_000.0,
            "Whittle eval unexpectedly slow: {elapsed_ns:.1} ns/asset"
        );
    }

    #[test]
    fn whittle_absorbing_and_boundary_transition_kernels() {
        // Absorbing clean + absorbing drifted: p01 = 0.0, p11 = 1.0 -> W(b) = b / (1 - beta)
        let w_abs = compute_whittle_index(0.5, 0.0, 1.0, 0.90);
        assert!((w_abs - 5.0).abs() < 1e-9, "got {w_abs}");
        assert!((evolve_passive_belief(0.4, 0.0, 1.0, 100.0) - 0.4).abs() < 1e-12);

        // Zero drift hazard with persistent drift: p01 = 0.0, p11 = 0.9 -> W(b) = b / (1 - 0.9*beta)
        let w_zero = compute_whittle_index(0.5, 0.0, 0.9, 0.90);
        let expected = 0.5 / (1.0 - 0.9 * 0.9);
        assert!(
            (w_zero - expected).abs() < 1e-9,
            "got {w_zero}, expected {expected}"
        );

        // Always-drifting deterministic arm: p01 = 1.0, p11 = 1.0 -> i.i.d. W(b) = b
        assert!((compute_whittle_index(0.7, 1.0, 1.0, 0.95) - 0.7).abs() < 1e-12);

        // Never-drifting deterministic arm: p01 = 0.0, p11 = 0.0 -> i.i.d. W(b) = b
        assert!((compute_whittle_index(0.7, 0.0, 0.0, 0.95) - 0.7).abs() < 1e-12);
    }

    #[test]
    fn from_snapshot_sanitizes_corrupt_nan_and_out_of_range_values() {
        let key = WhittleArmClassKey::from_bucket("h1:corrupt", AssetKindBucket::IpAddr);
        let corrupt = WhittleSnapshot {
            config: WhittleConfig {
                discount_beta: f64::NAN,
                window_secs: -50.0,
                urgency_scale: f64::INFINITY,
                default_prior: BetaTransitionCounts {
                    alpha_01: f64::NAN,
                    beta_01: -10.0,
                    alpha_11: f64::INFINITY,
                    beta_11: 0.0,
                },
            },
            classes: vec![WhittleClassEntry {
                key: key.clone(),
                counts: BetaTransitionCounts {
                    alpha_01: f64::NEG_INFINITY,
                    beta_01: f64::NAN,
                    alpha_11: 0.0,
                    beta_11: f64::NAN,
                },
            }],
            assets: vec![WhittleAssetEntry {
                asset_id: "203.0.113.5".into(),
                state: WhittleAssetState {
                    last_belief: f64::NAN,
                    last_probed_unix: 1_700_000_000,
                    observations: 3,
                    drift_events: 1,
                },
            }],
        };

        let idx = WhittleRescanIndex::from_snapshot(corrupt);
        let cfg = idx.config();
        assert!(cfg.discount_beta.is_finite() && (0.0..1.0).contains(&cfg.discount_beta));
        assert!(cfg.window_secs.is_finite() && cfg.window_secs >= 1.0);
        assert!(cfg.urgency_scale.is_finite() && cfg.urgency_scale > 0.0);

        let eval = idx.evaluate(&key, "203.0.113.5", 1_700_010_800, 3.0);
        assert!(eval.belief.is_finite() && (0.0..=1.0).contains(&eval.belief));
        assert!(eval.whittle_index.is_finite() && eval.whittle_index >= 0.0);
        assert!((1.0..=3.0).contains(&eval.urgency_multiplier));
    }

    #[test]
    fn evaluate_unseen_asset_uses_fallback_hours_and_ignores_out_of_order_timestamps() {
        let mut idx = WhittleRescanIndex::default();
        let key = WhittleArmClassKey::from_bucket("h1:unseen", AssetKindBucket::ApexDomain);

        // Unseen asset scales smoothly with fallback_hours_since_scan
        let u0 = idx.urgency_multiplier(&key, "brand-new.example", 1_700_000_000, 0.0);
        let u24 = idx.urgency_multiplier(&key, "brand-new.example", 1_700_000_000, 24.0);
        assert!((u0 - 1.0).abs() < 1e-12);
        assert!(u24 > u0 && u24 <= 3.0);

        // Observe at t=2000, then out-of-order older t=1000 must not panic, corrupt counts,
        // or overwrite `last_belief` with stale drift state (#273 #33).
        idx.observe_rescan(&key, "a.example", false, 2_000);
        let before_counts = idx.class_counts(&key);
        idx.observe_rescan(&key, "a.example", true, 1_000);
        assert_eq!(idx.class_counts(&key), before_counts);
        let st = idx.asset_state("a.example").expect("state exists");
        assert_eq!(st.last_probed_unix, 2_000);
        assert_eq!(st.last_belief, 0.0, "stale rescan must not overwrite last_belief");
        assert_eq!(st.observations, 2);

        // Tiny sub-1e-12 `dt` must stay continuous near 0.0 (never jump to full 1-window drift!).
        let tiny = idx.evaluate_raw(0.0, 0.05, 0.80, 5e-13);
        assert!(
            tiny.belief < 1e-9 && tiny.whittle_index < 1e-9,
            "tiny dt jumped discontinuously: {tiny:?}"
        );
    }

    #[test]
    fn whittle_continuous_across_100k_horizon_and_antipersistent_large_dt_parity() {
        // #273 #33: continuity across L = 100_000 / dt = 100_000 when delta is near 1.0
        // (previously jumped 5x-11x from ~0.90 to ~5.0 at L = 100_001).
        let idx = WhittleRescanIndex::default();
        let p01 = 1e-6;
        let p11 = 1.0 - 1e-6;
        let beta = 0.90;

        let e_100k = idx.evaluate_raw(0.0, p01, p11, 100_000.0);
        let e_100k_1 = idx.evaluate_raw(0.0, p01, p11, 100_001.0);
        let rel_b = (e_100k_1.belief - e_100k.belief).abs() / e_100k.belief.max(1e-12);
        let rel_w = (e_100k_1.whittle_index - e_100k.whittle_index).abs()
            / e_100k.whittle_index.max(1e-12);
        assert!(
            rel_b < 1e-4 && rel_w < 1e-4,
            "discontinuity at dt=100_000 -> 100_001: {e_100k:?} vs {e_100k_1:?}"
        );

        let w_direct_100k = compute_whittle_index(e_100k.belief, p01, p11, beta);
        let w_direct_100k_1 = compute_whittle_index(e_100k_1.belief, p01, p11, beta);
        let rel_direct =
            (w_direct_100k_1 - w_direct_100k).abs() / w_direct_100k.max(1e-12);
        assert!(
            rel_direct < 1e-4,
            "compute_whittle_index jump at L=100_000 -> 100_001: {w_direct_100k} vs {w_direct_100k_1}"
        );

        // #273 #33: anti-persistent arm (delta = -1.0) at dt = 2^64 (even float) must not
        // saturate `as u64` to odd `u64::MAX` and flip sign.
        let dt_2pow64 = 18_446_744_073_709_551_616.0_f64;
        let b_even = evolve_passive_belief(0.0, 1.0, 0.0, dt_2pow64);
        assert!(
            b_even.is_finite() && b_even < 1e-9,
            "2^64 is even so (-1)^(2^64) = +1 => b(2^64) == 0.0, got {b_even}"
        );
        // Verify odd/even parity below 2^53 works accurately.
        let b_odd = evolve_passive_belief(0.0, 1.0, 0.0, 3.0);
        assert!((b_odd - 1.0).abs() < 1e-12, "got {b_odd}");
        let b_ev2 = evolve_passive_belief(0.0, 1.0, 0.0, 4.0);
        assert!(b_ev2.abs() < 1e-12, "got {b_ev2}");
    }

    #[test]
    fn whittle_enforces_bounded_16384_caps_on_assets_and_classes() {
        let mut idx = WhittleRescanIndex::default();
        let key = WhittleArmClassKey::from_bucket("h1:cap", AssetKindBucket::ApexDomain);
        let now = 1_700_000_000_i64;
        for i in 0..(MAX_WHITTLE_ASSETS + 40) {
            idx.observe_rescan(&key, &format!("asset-{i}"), false, now + (i as i64));
        }
        assert_eq!(idx.tracked_asset_count(), MAX_WHITTLE_ASSETS);
        assert!(idx.asset_state("asset-0").is_none());
        assert!(idx
            .asset_state(&format!("asset-{}", MAX_WHITTLE_ASSETS + 39))
            .is_some());

        for i in 0..(MAX_WHITTLE_CLASSES + 40) {
            let ck =
                WhittleArmClassKey::from_bucket(format!("h1:prog-{i}"), AssetKindBucket::UrlPrefix);
            idx.observe_transition(&ck, false, true);
        }
        assert_eq!(idx.tracked_class_count(), MAX_WHITTLE_CLASSES);
    }

    proptest! {
        #[test]
        fn prop_whittle_always_finite_bounded_and_monotone_in_belief(
            p01 in prop_oneof![Just(f64::NAN), Just(0.0_f64), Just(1.0_f64), 0.0_f64..=1.0_f64],
            p11 in prop_oneof![Just(f64::NAN), Just(0.0_f64), Just(1.0_f64), 0.0_f64..=1.0_f64],
            beta in prop_oneof![Just(f64::NAN), Just(0.0_f64), 0.0_f64..=0.999_f64],
            b1 in 0.0_f64..=1.0_f64,
            b2 in 0.0_f64..=1.0_f64,
            dt in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), -5.0_f64..1000.0_f64],
        ) {
            let b_lo = b1.min(b2);
            let b_hi = b1.max(b2);

            let evolved = evolve_passive_belief(b_lo, p01, p11, dt);
            prop_assert!(evolved.is_finite() && (0.0..=1.0).contains(&evolved));

            let w_lo = compute_whittle_index(b_lo, p01, p11, beta);
            let w_hi = compute_whittle_index(b_hi, p01, p11, beta);
            prop_assert!(w_lo.is_finite() && w_lo >= 0.0);
            prop_assert!(w_hi.is_finite() && w_hi >= 0.0);
            prop_assert!(
                w_hi + 1e-9 >= w_lo,
                "monotonicity violated: W({b_lo})={w_lo} > W({b_hi})={w_hi} (p01={p01}, p11={p11}, beta={beta})"
            );

            let m_lo = whittle_to_urgency_multiplier(w_lo, 1.5);
            let m_hi = whittle_to_urgency_multiplier(w_hi, 1.5);
            prop_assert!(m_lo.is_finite() && (1.0..=3.0).contains(&m_lo));
            prop_assert!(m_hi.is_finite() && (1.0..=3.0).contains(&m_hi));
            prop_assert!(m_hi + 1e-12 >= m_lo);
        }
    }
}
