//! Tier-0 Quantitative Expected-Value (EV) Valuation Engine (`EV_0`).
//!
//! Computes an explainable, bounded **Expected Net USD per Normalized Pod-Second (`$/ps`)**
//! for every `(program, asset, deltas, stage)` tuple:
//!
//! $$\text{EV}_0(p, a, s) = \frac{V_{\text{prog}}(p, a) \cdot M_{\Delta}(a, t) \cdot R_{\text{surf}}(a) \cdot P_{\text{tech}}(a) \cdot \hat{p}_{\text{hit},0}(s)}{C_{\text{scan}}(p, a, s)}$$
//!
//! All sub-factors are sanitized against non-finite IEEE-754 inputs (`NaN`, `±Inf`) and
//! strictly bounded so no outlier can produce numerical overflow or `NaN` scores.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use lodestone_core::{
    AssetObservables, DeltaEvent, DeltaEventKind, PayoutTable, ProgramMetrics, SafeHarborTier,
    Stage, ValuationBreakdown, ValuationScorer,
};

/// Tunable configuration for Tier-0 quantitative valuation (TOML-serializable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValuationConfig {
    /// Global Empirical-Bayes severity discovery prior `[low, med, high, crit]`.
    pub severity_prior: [f64; 4],
    /// Empirical-Bayes shrinkage pseudo-count `tau_pi` toward `severity_prior`.
    pub severity_shrinkage_tau: f64,
    /// Imputed USD payout medians `[low, med, high, crit]` when a paid program omits a tier.
    pub default_tier_medians_usd: [f64; 4],
    /// Imputed USD expected payout when a paid program discloses no ranges at all.
    pub default_paid_median_usd: f64,
    /// Equivalent reputation/learning utility floor (USD) for pure VDP programs.
    pub vdp_utility_floor_usd: f64,
    /// VDP multiplier `gamma_VDP in [0.0, 1.0]` (`0.0` = strict cash-ROI only).
    pub vdp_multiplier: f64,
    /// Multiplier for `SafeHarborTier::Full`.
    pub safe_harbor_full_bonus: f64,
    /// Multiplier for `SafeHarborTier::Partial`.
    pub safe_harbor_partial_bonus: f64,
    /// Multiplier for `SafeHarborTier::None`.
    pub safe_harbor_none_penalty: f64,
    /// Reference triage SLA in hours (`T_ref,triage`).
    pub ref_triage_hours: f64,
    /// Reference payout SLA in hours (`T_ref,pay`).
    pub ref_bounty_hours: f64,
    /// Triage SLA hyperbolic decay exponent `eta_1`.
    pub triage_decay_eta: f64,
    /// Payout SLA hyperbolic decay exponent `eta_2`.
    pub bounty_decay_eta: f64,
    /// Anti-duplicate discount factor `kappa_fresh in [0.0, 0.95]` on brand-new asset deltas.
    pub freshness_anti_dup_factor: f64,
    /// Soft-cap ceiling `M_max` on `M_delta = 1 + M_max * tanh(sum / M_max)`.
    pub delta_max_boost: f64,
    /// Reference RPS used to normalize rate-limit drag (`1 + r_ref / r_max`).
    pub ref_rps: f64,
    /// Multiplier on EWMA 429/WAF block rate inside `C_scan`.
    pub waf_cost_lambda: f64,
    /// Stage baseline pod-second costs indexed by [`Stage::index`].
    pub stage_base_costs: [f64; 8],
    /// Stage prior yield hit-rates indexed by [`Stage::index`].
    pub stage_prior_hit_rates: [f64; 8],
    /// Optional per-technology static prior overrides (`tech_lowercase -> prior in [0, 2]`).
    #[serde(default)]
    pub stack_prior_overrides: BTreeMap<String, f64>,
}

impl Default for ValuationConfig {
    fn default() -> Self {
        Self {
            severity_prior: [0.35, 0.42, 0.18, 0.05],
            severity_shrinkage_tau: 10.0,
            default_tier_medians_usd: [100.0, 400.0, 1_500.0, 4_500.0],
            default_paid_median_usd: 650.0,
            vdp_utility_floor_usd: 50.0,
            vdp_multiplier: 0.05,
            safe_harbor_full_bonus: 1.08,
            safe_harbor_partial_bonus: 1.03,
            safe_harbor_none_penalty: 0.92,
            ref_triage_hours: 72.0,
            ref_bounty_hours: 336.0,
            triage_decay_eta: 0.25,
            bounty_decay_eta: 0.10,
            freshness_anti_dup_factor: 0.75,
            delta_max_boost: 6.0,
            ref_rps: 10.0,
            waf_cost_lambda: 4.0,
            // [Passive, DnsPost, CidrCdn, Port, HttpTls, CrawlDiff, Targeted, VerifyCvd]
            stage_base_costs: [0.20, 0.50, 0.25, 1.20, 0.80, 2.20, 3.50, 6.00],
            stage_prior_hit_rates: [0.08, 0.12, 0.10, 0.15, 0.22, 0.35, 0.50, 0.80],
            stack_prior_overrides: BTreeMap::new(),
        }
    }
}

impl ValuationConfig {
    /// Returns a strict cash-ROI configuration where pure VDP programs receive `EV_0 = 0.0`.
    #[must_use]
    pub fn strict_cash_roi() -> Self {
        Self {
            vdp_multiplier: 0.0,
            ..Self::default()
        }
    }

    /// Parses a [`ValuationConfig`] from TOML text.
    ///
    /// # Errors
    /// Returns [`toml::de::Error`] if the TOML document is malformed.
    pub fn from_toml_str(src: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(src)
    }

    /// Serializes this [`ValuationConfig`] into pretty TOML text.
    ///
    /// # Errors
    /// Returns [`toml::ser::Error`] if serialization fails.
    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }
}

/// Deterministic Tier-0 EV scorer implementing [`ValuationScorer`].
#[derive(Debug, Clone, Default)]
pub struct EvScorer {
    config: ValuationConfig,
}

impl EvScorer {
    /// Creates an [`EvScorer`] with explicit [`ValuationConfig`].
    #[must_use]
    pub fn new(config: ValuationConfig) -> Self {
        Self { config }
    }

    /// Returns a shared reference to the active [`ValuationConfig`].
    #[must_use]
    pub fn config(&self) -> &ValuationConfig {
        &self.config
    }

    /// Returns a mutable reference to the active [`ValuationConfig`] (e.g. to hydrate stack priors).
    pub fn config_mut(&mut self) -> &mut ValuationConfig {
        &mut self.config
    }

    /// Returns `(amplitude A_e, half_life_hours h_e)` for every [`DeltaEventKind`] variant.
    ///
    /// Exhaustively covers all 21 variants (no wildcard arm), including
    /// [`DeltaEventKind::ChaosSubdomainsChanged`] (`A_e = 2.8, h_e = 36h`).
    #[must_use]
    pub const fn delta_event_params(kind: DeltaEventKind) -> (f64, f64) {
        match kind {
            DeltaEventKind::ProgramLaunched => (4.0, 72.0),
            DeltaEventKind::ScopeAssetAdded => (3.5, 48.0),
            DeltaEventKind::ScopeAssetRemoved => (0.0, 1.0),
            DeltaEventKind::ExclusionAdded => (0.0, 1.0),
            DeltaEventKind::BountyUpgraded => (2.8, 96.0),
            DeltaEventKind::PolicyChanged => (0.8, 24.0),
            DeltaEventKind::SubdomainNewlyResolved => (2.5, 24.0),
            DeltaEventKind::ChaosSubdomainsChanged => (2.8, 36.0),
            DeltaEventKind::CertNewlyMinted => (2.6, 24.0),
            DeltaEventKind::StatusFlipOrPortOpened => (3.0, 18.0),
            DeltaEventKind::TlsOrHttpFpChanged => (1.6, 24.0),
            DeltaEventKind::JsBundleChanged => (2.2, 24.0),
            DeltaEventKind::OpenApiOrGraphQlChanged => (2.6, 36.0),
            DeltaEventKind::NewRouteAdded => (2.8, 24.0),
            DeltaEventKind::NewGraphQlMutation => (2.9, 24.0),
            DeltaEventKind::NewNextServerAction => (2.9, 24.0),
            DeltaEventKind::NewShadowParam => (2.4, 24.0),
            DeltaEventKind::AuthSchemeRemoved => (3.8, 18.0),
            DeltaEventKind::SourcemapExposed => (3.0, 24.0),
            DeltaEventKind::DanglingRecordDetected => (3.2, 24.0),
            DeltaEventKind::TemplateDeltaMatched => (3.4, 18.0),
        }
    }

    /// Computes `(M_delta, f_new_max)` from a slice of recent [`DeltaEvent`]s at `now_unix`.
    ///
    /// - `M_delta in [1.0, 1.0 + M_max]` (default `[1.0, 7.0]`)
    /// - `f_new_max in [0.0, 1.0]` is the strongest single-event recency decay factor,
    ///   used to discount duplicate probability on fresh assets.
    #[must_use]
    pub fn compute_delta_multiplier(&self, deltas: &[DeltaEvent], now_unix: i64) -> (f64, f64) {
        let m_max = sanitize_pos(self.config.delta_max_boost, 6.0).clamp(0.5, 20.0);
        let mut raw_sum = 0.0_f64;
        let mut f_new_max = 0.0_f64;

        for ev in deltas {
            let (amp, half_life_h) = Self::delta_event_params(ev.kind);
            if amp <= 0.0 || half_life_h <= 0.0 {
                continue;
            }
            let dt_secs = now_unix.saturating_sub(ev.detected_at_unix).max(0);
            let dt_hours = (dt_secs as f64) / 3600.0;
            let exponent = -(dt_hours / half_life_h);
            // Clamp exponent so exp2 never underflows/denormals weirdly.
            let decay = if exponent < -100.0 {
                0.0
            } else {
                2.0_f64.powf(exponent)
            };
            raw_sum += amp * decay;
            if decay > f_new_max {
                f_new_max = decay;
            }
        }

        let m_delta = 1.0 + m_max * (raw_sum / m_max).tanh();
        (
            sanitize_range(m_delta, 1.0, 1.0 + m_max, 1.0),
            sanitize_range(f_new_max, 0.0, 1.0, 0.0),
        )
    }

    /// Computes Empirical-Bayes severity-weighted expected payout `B_bar_p` (USD).
    #[must_use]
    pub fn compute_expected_payout_usd(&self, program: &ProgramMetrics) -> f64 {
        if !program.offers_bounty {
            return sanitize_nonneg(self.config.vdp_utility_floor_usd, 50.0);
        }

        let pi = self.shrunk_severity_weights(&program.historical_severity_counts);
        let tier_payouts = self.resolved_tier_payouts(&program.payout_table);

        let all_missing = program.payout_table.low.is_none()
            && program.payout_table.medium.is_none()
            && program.payout_table.high.is_none()
            && program.payout_table.critical.is_none();

        if all_missing {
            return sanitize_pos(self.config.default_paid_median_usd, 650.0);
        }

        let weighted: f64 = pi.iter().zip(tier_payouts.iter()).map(|(p, b)| p * b).sum();

        if weighted.is_finite() && weighted > 0.0 {
            weighted.min(10_000_000.0)
        } else {
            sanitize_pos(self.config.default_paid_median_usd, 650.0)
        }
    }

    /// Computes attack-surface richness multiplier `R_surf(a) in [exp(-1.6), exp(1.6)]`.
    #[must_use]
    pub fn compute_surface_richness(asset: &AssetObservables) -> f64 {
        let mut log_score = 0.0_f64;
        if asset.is_admin_or_staging {
            log_score += 0.60;
        }
        if asset.has_upload_or_webhook {
            log_score += 0.55;
        }
        if asset.has_api_or_graphql {
            log_score += 0.50;
        }
        if asset.is_non_cdn_origin {
            log_score += 0.45;
        }
        if asset.has_auth_or_sso {
            log_score += 0.45;
        }
        if asset.is_custom_app {
            log_score += 0.35;
        }
        if asset.is_unexpanded_wildcard {
            log_score += 0.30;
        }
        if asset.param_count > 0 {
            let param_term = (1.0 + f64::from(asset.param_count)).ln().min(2.4);
            log_score += 0.25 * param_term;
        }
        if asset.has_strict_waf {
            log_score -= 0.35;
        }
        if asset.is_static_or_parked {
            log_score -= 0.80;
        }

        log_score.clamp(-1.6, 1.6).exp()
    }

    /// Computes technology-stack vulnerability prior `P_tech(a) in [1.0, 4.0]`.
    #[must_use]
    pub fn compute_tech_prior(&self, asset: &AssetObservables) -> f64 {
        let epss = sanitize_range(asset.max_tech_epss, 0.0, 1.0, 0.0);
        let kev_term = if asset.has_kev_tech { 1.2 } else { 0.0 };

        let mut stack_prior_sum = 0.0_f64;
        for raw_tech in &asset.technologies {
            let key = raw_tech.trim().to_ascii_lowercase();
            if key.is_empty() {
                continue;
            }
            let p = self
                .config
                .stack_prior_overrides
                .get(&key)
                .copied()
                .map(|v| sanitize_range(v, 0.0, 2.0, 0.0))
                .unwrap_or_else(|| builtin_stack_prior(&key));
            stack_prior_sum += p;
        }

        let boost = (1.5 * epss + kev_term + 0.4 * stack_prior_sum).clamp(0.0, 3.0);
        1.0 + boost
    }

    /// Computes normalized pod-second scan/probe cost `C_scan(p, a, s) > 0`.
    ///
    /// For finite `program.max_rps <= 0.0`, floors `r_max` to `0.1` RPS so scan cost stays
    /// strictly monotonically non-increasing in `max_rps` (using the `5.0` RPS fallback only
    /// when `max_rps` is non-finite / unset).
    #[must_use]
    pub fn compute_scan_cost(
        &self,
        program: &ProgramMetrics,
        asset: &AssetObservables,
        stage: Stage,
    ) -> f64 {
        let c_base = sanitize_pos(self.config.stage_base_costs[stage.index()], 1.0);
        let r_ref = sanitize_pos(self.config.ref_rps, 10.0);
        let r_max = if program.max_rps.is_finite() {
            program.max_rps.clamp(0.1, 1000.0)
        } else {
            5.0
        };
        let block_rate = sanitize_range(asset.ewma_block_rate, 0.0, 1.0, 0.0);
        let waf_lambda = sanitize_nonneg(self.config.waf_cost_lambda, 4.0).min(20.0);

        let rps_drag = 1.0 + (r_ref / r_max);
        let waf_drag = 1.0 + (waf_lambda * block_rate);
        (c_base * rps_drag * waf_drag).clamp(1e-3, 1e6)
    }

    /// Evaluates [`ValuationScorer::score`] and applies a bounded `[1.0, 3.0]` proactive
    /// re-monitoring urgency multiplier from [`crate::whittle::WhittleRescanIndex`].
    ///
    /// Preserves exact `ev_per_pod_sec == 0.0` for strict-cash VDPs or zero-RPS paused programs.
    #[must_use]
    pub fn score_with_whittle_urgency(
        &self,
        program: &ProgramMetrics,
        asset: &AssetObservables,
        deltas: &[DeltaEvent],
        stage: Stage,
        now_unix: i64,
        whittle_urgency_multiplier: f64,
    ) -> ValuationBreakdown {
        let mut bd = self.score(program, asset, deltas, stage, now_unix);
        let mult = sanitize_range(whittle_urgency_multiplier, 1.0, 3.0, 1.0);
        if bd.ev_per_pod_sec > 0.0 {
            let scaled = bd.ev_per_pod_sec * mult;
            bd.ev_per_pod_sec = if scaled.is_finite() && scaled > 0.0 {
                scaled
            } else {
                bd.ev_per_pod_sec
            };
        }
        bd
    }

    /// Evaluates [`ValuationScorer::score`] and refines duplicate survival, SLA liquidity, and
    /// active duplicate-race urgency from [`crate::competition::CompetitionAssessment`].
    ///
    /// Preserves exact `ev_per_pod_sec == 0.0` for strict-cash VDPs or zero-RPS paused programs.
    #[must_use]
    pub fn score_with_competition(
        &self,
        program: &ProgramMetrics,
        asset: &AssetObservables,
        deltas: &[DeltaEvent],
        stage: Stage,
        now_unix: i64,
        assessment: &crate::competition::CompetitionAssessment,
    ) -> ValuationBreakdown {
        let mut bd = self.score(program, asset, deltas, stage, now_unix);
        if !bd.ev_per_pod_sec.is_finite() || bd.ev_per_pod_sec <= 0.0 || bd.v_prog <= 0.0 {
            return bd;
        }
        let old_v_prog = bd.v_prog;
        bd.unique_survival = sanitize_range(
            assessment.first_mover_survival,
            1e-4,
            1.0,
            bd.unique_survival,
        );
        bd.responsiveness_quality = sanitize_range(
            assessment.liquidity.sla_liquidity_factor,
            1e-4,
            1.0,
            bd.responsiveness_quality,
        );
        bd.v_prog = sanitize_nonneg(
            bd.expected_payout_usd
                * bd.bounty_multiplier
                * bd.safe_harbor_multiplier
                * bd.responsiveness_quality
                * bd.unique_survival,
            0.0,
        );
        let urgency = sanitize_range(
            assessment.race_urgency_multiplier,
            crate::competition::MIN_RACE_URGENCY_MULTIPLIER,
            crate::competition::MAX_RACE_URGENCY_MULTIPLIER,
            crate::competition::MIN_RACE_URGENCY_MULTIPLIER,
        );
        let scaled = bd.ev_per_pod_sec * (bd.v_prog / old_v_prog) * urgency;
        bd.ev_per_pod_sec = if scaled.is_finite() && scaled > 0.0 {
            scaled
        } else {
            0.0
        };
        bd
    }

    fn shrunk_severity_weights(&self, counts: &[u32; 4]) -> [f64; 4] {
        let mut prior = self.config.severity_prior;
        let prior_sum: f64 = prior.iter().map(|v| sanitize_nonneg(*v, 0.0)).sum();
        if prior_sum <= 1e-12 {
            prior = [0.35, 0.42, 0.18, 0.05];
        } else {
            for p in &mut prior {
                *p = sanitize_nonneg(*p, 0.0) / prior_sum;
            }
        }
        let tau = sanitize_pos(self.config.severity_shrinkage_tau, 10.0);
        let n_p: f64 = counts.iter().map(|&c| f64::from(c)).sum();
        let denom = n_p + tau;

        let mut out = [0.0_f64; 4];
        for i in 0..4 {
            out[i] = (f64::from(counts[i]) + tau * prior[i]) / denom;
        }
        out
    }

    fn resolved_tier_payouts(&self, table: &PayoutTable) -> [f64; 4] {
        let ranges = [table.low, table.medium, table.high, table.critical];
        let mut out = [0.0_f64; 4];
        for i in 0..4 {
            let fallback = sanitize_nonneg(self.config.default_tier_medians_usd[i], 100.0);
            out[i] = match ranges[i] {
                Some((a, b)) => {
                    let lo = f64::from(a.min(b));
                    let hi = f64::from(a.max(b));
                    if lo > 0.0 && hi > 0.0 {
                        (lo * hi).sqrt()
                    } else if hi > 0.0 {
                        0.5 * hi
                    } else {
                        fallback
                    }
                }
                None => fallback,
            };
        }
        out
    }

    fn compute_responsiveness_quality(&self, program: &ProgramMetrics) -> f64 {
        let valid = f64::from(program.resolved_count);
        let na_inf = f64::from(program.na_informative_count);
        let r_acc = (valid + 4.0) / (valid + na_inf + 6.0);

        let ref_triage = sanitize_pos(self.config.ref_triage_hours, 72.0);
        let ref_bounty = sanitize_pos(self.config.ref_bounty_hours, 336.0);
        let t_triage = program
            .median_triage_hours
            .map(|v| sanitize_nonneg(v, ref_triage).min(8_760.0))
            .unwrap_or(ref_triage);
        let t_bounty = program
            .median_bounty_hours
            .map(|v| sanitize_nonneg(v, ref_bounty).min(8_760.0))
            .unwrap_or(ref_bounty);

        let eta1 = sanitize_range(self.config.triage_decay_eta, 0.0, 2.0, 0.25);
        let eta2 = sanitize_range(self.config.bounty_decay_eta, 0.0, 2.0, 0.10);

        let q = r_acc
            * (1.0 + t_triage / ref_triage).powf(-eta1)
            * (1.0 + t_bounty / ref_bounty).powf(-eta2);
        sanitize_range(q, 1e-4, 1.0, 0.5)
    }

    fn compute_unique_survival(&self, program: &ProgramMetrics, f_new_max: f64) -> f64 {
        let asset_count = f64::from(program.in_scope_asset_count.max(1));
        let rho_p = f64::from(program.resolved_count) / asset_count;
        let h_p = f64::from(program.active_hunters) / asset_count;
        let age_months = sanitize_nonneg(program.program_age_days, 0.0).min(36_500.0) / 30.0;
        let private_discount = if program.is_private { 0.85 } else { 0.0 };

        let c_crowd =
            0.45 * (1.0 + rho_p).ln() + 0.35 * (1.0 + h_p).ln() + 0.25 * (1.0 + age_months).ln()
                - private_discount;

        let p_dup_base = sigmoid(-1.10 + c_crowd);
        let kappa = sanitize_range(self.config.freshness_anti_dup_factor, 0.0, 0.95, 0.75);
        let effective_dup = p_dup_base * (1.0 - kappa * sanitize_range(f_new_max, 0.0, 1.0, 0.0));
        sanitize_range(1.0 - effective_dup, 1e-4, 1.0, 0.5)
    }
}

impl ValuationScorer for EvScorer {
    fn score(
        &self,
        program: &ProgramMetrics,
        asset: &AssetObservables,
        deltas: &[DeltaEvent],
        stage: Stage,
        now_unix: i64,
    ) -> ValuationBreakdown {
        let expected_payout_usd = self.compute_expected_payout_usd(program);
        let bounty_multiplier = if program.offers_bounty {
            1.0
        } else {
            sanitize_range(self.config.vdp_multiplier, 0.0, 1.0, 0.05)
        };
        let safe_harbor_multiplier = match program.safe_harbor {
            SafeHarborTier::Full => {
                sanitize_range(self.config.safe_harbor_full_bonus, 0.5, 2.0, 1.08)
            }
            SafeHarborTier::Partial => {
                sanitize_range(self.config.safe_harbor_partial_bonus, 0.5, 2.0, 1.03)
            }
            SafeHarborTier::Unknown => 1.0,
            SafeHarborTier::None => {
                sanitize_range(self.config.safe_harbor_none_penalty, 0.2, 1.0, 0.92)
            }
        };

        let (m_delta, f_new_max) = self.compute_delta_multiplier(deltas, now_unix);
        let responsiveness_quality = self.compute_responsiveness_quality(program);
        let unique_survival = self.compute_unique_survival(program, f_new_max);

        let v_prog = sanitize_nonneg(
            expected_payout_usd
                * bounty_multiplier
                * safe_harbor_multiplier
                * responsiveness_quality
                * unique_survival,
            0.0,
        );

        let r_surf = Self::compute_surface_richness(asset);
        let p_tech = self.compute_tech_prior(asset);
        let c_scan = self.compute_scan_cost(program, asset, stage);
        let p_hit = sanitize_range(
            self.config.stage_prior_hit_rates[stage.index()],
            0.0,
            1.0,
            0.15,
        );

        let raw_ev = if program.max_rps.is_finite() && program.max_rps <= 0.0 {
            0.0
        } else {
            (v_prog * m_delta * r_surf * p_tech * p_hit) / c_scan
        };
        let ev_per_pod_sec = if raw_ev.is_finite() && raw_ev > 0.0 {
            raw_ev
        } else {
            0.0
        };

        ValuationBreakdown {
            expected_payout_usd,
            bounty_multiplier,
            safe_harbor_multiplier,
            responsiveness_quality,
            unique_survival,
            v_prog,
            m_delta,
            r_surf,
            p_tech,
            c_scan,
            ev_per_pod_sec,
        }
    }
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Sanitizes an arbitrary float to a finite non-negative value.
#[inline]
#[must_use]
pub(crate) fn sanitize_nonneg(val: f64, default: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else if val.is_finite() {
        0.0
    } else {
        default
    }
}

/// Sanitizes an arbitrary float to a strictly positive finite value.
#[inline]
#[must_use]
pub(crate) fn sanitize_pos(val: f64, default: f64) -> f64 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        default
    }
}

/// Sanitizes an arbitrary float into `[lo, hi]`, returning `default` if non-finite.
#[inline]
#[must_use]
pub(crate) fn sanitize_range(val: f64, lo: f64, hi: f64, default: f64) -> f64 {
    if val.is_finite() {
        val.clamp(lo, hi)
    } else {
        default.clamp(lo, hi)
    }
}

/// Built-in conservative empirical vulnerability density prior for common stacks.
fn builtin_stack_prior(tech: &str) -> f64 {
    match tech {
        "confluence" | "ivanti" | "citrix" | "exchange" | "fortinet" | "struts" => 1.15,
        "jenkins" | "gitlab" | "jira" | "sharepoint" | "tomcat" | "weblogic" => 0.90,
        "spring" | "spring-boot" | "java" | "php" | "wordpress" | "drupal" | "magento" => 0.75,
        "graphql" | "apollo" | "hasura" | "keycloak" | "oauth" | "saml" | "nextjs" => 0.65,
        "kubernetes" | "k8s" | "envoy" | "nginx" | "apache" | "rails" | "django" | "laravel" => {
            0.50
        }
        "express" | "fastapi" | "flask" | "go" | "dotnet" | "asp.net" => 0.40,
        _ => 0.15,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sample_program(offers_bounty: bool, high_payout: bool) -> ProgramMetrics {
        ProgramMetrics {
            program_id: "hackerone:acme".into(),
            offers_bounty,
            is_private: false,
            safe_harbor: SafeHarborTier::Full,
            payout_table: if high_payout {
                PayoutTable {
                    low: Some((500, 1_000)),
                    medium: Some((2_000, 5_000)),
                    high: Some((7_500, 15_000)),
                    critical: Some((20_000, 50_000)),
                }
            } else {
                PayoutTable {
                    low: Some((50, 150)),
                    medium: Some((250, 500)),
                    high: Some((750, 1_500)),
                    critical: Some((2_000, 4_000)),
                }
            },
            historical_severity_counts: [10, 12, 5, 2],
            resolved_count: 30,
            na_informative_count: 10,
            active_hunters: 40,
            program_age_days: 180.0,
            in_scope_asset_count: 15,
            median_triage_hours: Some(24.0),
            median_bounty_hours: Some(120.0),
            max_rps: 10.0,
        }
    }

    fn sample_asset() -> AssetObservables {
        AssetObservables {
            asset_id: "api.acme.example".into(),
            is_admin_or_staging: false,
            has_upload_or_webhook: true,
            has_api_or_graphql: true,
            is_non_cdn_origin: true,
            has_auth_or_sso: true,
            is_custom_app: true,
            is_unexpanded_wildcard: false,
            param_count: 12,
            has_strict_waf: false,
            is_static_or_parked: false,
            technologies: vec!["spring".into(), "graphql".into()],
            max_tech_epss: 0.45,
            has_kev_tech: false,
            ewma_block_rate: 0.02,
            hours_since_last_scan: 12.0,
        }
    }

    fn make_delta(kind: DeltaEventKind, detected_at_unix: i64) -> DeltaEvent {
        DeltaEvent {
            event_id: format!("ev_{:?}_{}", kind, detected_at_unix),
            program_id: "hackerone:acme".into(),
            kind,
            canonical_key: "api.acme.example".into(),
            detail_json: "{}".into(),
            detected_at_unix,
        }
    }

    #[test]
    fn config_round_trips_toml() {
        let cfg = ValuationConfig::default();
        let toml_str = cfg.to_toml_string().expect("serialize toml");
        let parsed = ValuationConfig::from_toml_str(&toml_str).expect("parse toml");
        assert_eq!(cfg, parsed);
    }

    #[test]
    fn vdp_strict_cash_roi_yields_exact_zero_ev() {
        let scorer = EvScorer::new(ValuationConfig::strict_cash_roi());
        let vdp = sample_program(false, false);
        let asset = sample_asset();
        let bd = scorer.score(&vdp, &asset, &[], Stage::TargetedDetection, 1_700_000_000);
        assert_eq!(bd.bounty_multiplier, 0.0);
        assert_eq!(bd.v_prog, 0.0);
        assert_eq!(bd.ev_per_pod_sec, 0.0);
    }

    #[test]
    fn chaos_subdomains_changed_matches_spec_params() {
        let (a_e, h_e) = EvScorer::delta_event_params(DeltaEventKind::ChaosSubdomainsChanged);
        assert!((a_e - 2.8).abs() < 1e-12);
        assert!((h_e - 36.0).abs() < 1e-12);

        let scorer = EvScorer::default();
        let now = 1_700_100_000;
        let fresh = make_delta(DeltaEventKind::ChaosSubdomainsChanged, now);
        let half_life = make_delta(DeltaEventKind::ChaosSubdomainsChanged, now - 36 * 3600);
        let (m_fresh, f_fresh) = scorer.compute_delta_multiplier(&[fresh], now);
        let (m_half, f_half) = scorer.compute_delta_multiplier(&[half_life], now);
        assert!(m_fresh > m_half);
        assert!((f_fresh - 1.0).abs() < 1e-9);
        assert!((f_half - 0.5).abs() < 1e-9);
        assert!(m_fresh <= 7.0 && m_half >= 1.0);
    }

    #[test]
    fn monotonic_payout_and_freshness_ordering() {
        let scorer = EvScorer::default();
        let now = 1_700_100_000;
        let low_prog = sample_program(true, false);
        let high_prog = sample_program(true, true);
        let asset = sample_asset();

        let bd_low = scorer.score(&low_prog, &asset, &[], Stage::TargetedDetection, now);
        let bd_high = scorer.score(&high_prog, &asset, &[], Stage::TargetedDetection, now);
        assert!(bd_high.ev_per_pod_sec > bd_low.ev_per_pod_sec);

        let fresh_ev = make_delta(DeltaEventKind::ScopeAssetAdded, now - 60);
        let stale_ev = make_delta(DeltaEventKind::ScopeAssetAdded, now - 200 * 3600);
        let bd_fresh = scorer.score(
            &high_prog,
            &asset,
            &[fresh_ev],
            Stage::TargetedDetection,
            now,
        );
        let bd_stale = scorer.score(
            &high_prog,
            &asset,
            &[stale_ev],
            Stage::TargetedDetection,
            now,
        );
        assert!(bd_fresh.m_delta > bd_stale.m_delta);
        assert!(bd_fresh.unique_survival > bd_stale.unique_survival);
        assert!(bd_fresh.ev_per_pod_sec > bd_stale.ev_per_pod_sec);
    }

    #[test]
    fn non_finite_extreme_inputs_never_produce_nan_or_inf() {
        let scorer = EvScorer::default();
        let prog = ProgramMetrics {
            program_id: "custom:weird".into(),
            offers_bounty: true,
            is_private: true,
            safe_harbor: SafeHarborTier::None,
            payout_table: PayoutTable {
                low: Some((u32::MAX, u32::MAX)),
                medium: Some((0, 0)),
                high: Some((u32::MAX, 0)),
                critical: None,
            },
            historical_severity_counts: [u32::MAX, u32::MAX, u32::MAX, u32::MAX],
            resolved_count: u32::MAX,
            na_informative_count: u32::MAX,
            active_hunters: u32::MAX,
            program_age_days: f64::NAN,
            in_scope_asset_count: 0,
            median_triage_hours: Some(f64::INFINITY),
            median_bounty_hours: Some(f64::NEG_INFINITY),
            max_rps: f64::NAN,
        };
        let asset = AssetObservables {
            asset_id: "weird.example".into(),
            max_tech_epss: f64::INFINITY,
            ewma_block_rate: f64::NAN,
            hours_since_last_scan: f64::NEG_INFINITY,
            param_count: u32::MAX,
            ..AssetObservables::default()
        };
        let deltas = vec![
            make_delta(DeltaEventKind::AuthSchemeRemoved, i64::MAX),
            make_delta(DeltaEventKind::ProgramLaunched, i64::MIN),
        ];
        let bd = scorer.score(
            &prog,
            &asset,
            &deltas,
            Stage::TargetedDetection,
            1_700_000_000,
        );
        assert!(bd.expected_payout_usd.is_finite());
        assert!(bd.v_prog.is_finite());
        assert!(bd.m_delta.is_finite() && (1.0..=7.0).contains(&bd.m_delta));
        assert!(bd.r_surf.is_finite() && bd.r_surf > 0.0);
        assert!(bd.p_tech.is_finite() && (1.0..=4.0).contains(&bd.p_tech));
        assert!(bd.c_scan.is_finite() && bd.c_scan > 0.0);
        assert!(bd.ev_per_pod_sec.is_finite() && bd.ev_per_pod_sec >= 0.0);
    }

    #[test]
    fn all_21_delta_event_kinds_have_valid_freshness_behavior() {
        let scorer = EvScorer::default();
        let now = 1_700_100_000_i64;
        let positive_kinds = [
            DeltaEventKind::ProgramLaunched,
            DeltaEventKind::ScopeAssetAdded,
            DeltaEventKind::BountyUpgraded,
            DeltaEventKind::PolicyChanged,
            DeltaEventKind::SubdomainNewlyResolved,
            DeltaEventKind::ChaosSubdomainsChanged,
            DeltaEventKind::CertNewlyMinted,
            DeltaEventKind::StatusFlipOrPortOpened,
            DeltaEventKind::TlsOrHttpFpChanged,
            DeltaEventKind::JsBundleChanged,
            DeltaEventKind::OpenApiOrGraphQlChanged,
            DeltaEventKind::NewRouteAdded,
            DeltaEventKind::NewGraphQlMutation,
            DeltaEventKind::NewNextServerAction,
            DeltaEventKind::NewShadowParam,
            DeltaEventKind::AuthSchemeRemoved,
            DeltaEventKind::SourcemapExposed,
            DeltaEventKind::DanglingRecordDetected,
            DeltaEventKind::TemplateDeltaMatched,
        ];
        for kind in positive_kinds {
            let (m, f) = scorer.compute_delta_multiplier(&[make_delta(kind, now)], now);
            assert!(m > 1.0 && m <= 7.0, "positive delta {kind:?} got m={m}");
            assert!((f - 1.0).abs() < 1e-9);
        }
        for revocation in [
            DeltaEventKind::ScopeAssetRemoved,
            DeltaEventKind::ExclusionAdded,
        ] {
            let (m, f) = scorer.compute_delta_multiplier(&[make_delta(revocation, now)], now);
            assert_eq!(m, 1.0, "revocation {revocation:?} must not boost EV");
            assert_eq!(f, 0.0);
        }
    }

    #[test]
    fn max_rps_zero_monotonicity_and_all_8_stages_scan_cost() {
        let scorer = EvScorer::default();
        let asset = sample_asset();
        let now = 1_700_100_000_i64;

        let mut p_zero = sample_program(true, true);
        p_zero.max_rps = 0.0;
        let mut p_neg = sample_program(true, true);
        p_neg.max_rps = -5.0;
        let mut p_tiny = sample_program(true, true);
        p_tiny.max_rps = 0.1;
        let mut p_fast = sample_program(true, true);
        p_fast.max_rps = 5.0;

        let c_zero = scorer.compute_scan_cost(&p_zero, &asset, Stage::TargetedDetection);
        let c_neg = scorer.compute_scan_cost(&p_neg, &asset, Stage::TargetedDetection);
        let c_tiny = scorer.compute_scan_cost(&p_tiny, &asset, Stage::TargetedDetection);
        let c_fast = scorer.compute_scan_cost(&p_fast, &asset, Stage::TargetedDetection);
        assert!((c_zero - c_tiny).abs() < 1e-12);
        assert!((c_neg - c_tiny).abs() < 1e-12);
        assert!(c_tiny > c_fast);

        let bd_zero = scorer.score(&p_zero, &asset, &[], Stage::TargetedDetection, now);
        let bd_neg = scorer.score(&p_neg, &asset, &[], Stage::TargetedDetection, now);
        let bd_tiny = scorer.score(&p_tiny, &asset, &[], Stage::TargetedDetection, now);
        let bd_fast = scorer.score(&p_fast, &asset, &[], Stage::TargetedDetection, now);
        assert_eq!(bd_zero.ev_per_pod_sec, 0.0);
        assert_eq!(bd_neg.ev_per_pod_sec, 0.0);
        assert!(bd_tiny.ev_per_pod_sec > 0.0);
        assert!(bd_fast.ev_per_pod_sec > bd_tiny.ev_per_pod_sec);

        let all_stages = [
            Stage::PassiveRecon,
            Stage::DnsAndPostGate,
            Stage::CidrCdnClassify,
            Stage::PortInventory,
            Stage::HttpTlsFingerprint,
            Stage::CrawlAndArtifactDiff,
            Stage::TargetedDetection,
            Stage::VerificationAndCvd,
        ];
        for stage in all_stages {
            let cost = scorer.compute_scan_cost(&p_fast, &asset, stage);
            let bd = scorer.score(&p_fast, &asset, &[], stage, now);
            assert!(
                cost > 0.0 && cost.is_finite(),
                "stage {stage:?} cost={cost}"
            );
            assert!(bd.ev_per_pod_sec > 0.0 && bd.ev_per_pod_sec.is_finite());
        }
    }

    #[test]
    fn expected_payout_handles_empty_reversed_zero_and_vdp_tables() {
        let scorer = EvScorer::default();

        // Empty payout table on paid program uses default_paid_median_usd (650.0)
        let mut p_empty = sample_program(true, false);
        p_empty.payout_table = PayoutTable::default();
        assert!((scorer.compute_expected_payout_usd(&p_empty) - 650.0).abs() < 1e-9);

        // Reversed ranges (hi, lo) must equal normal ranges (lo, hi)
        let mut p_norm = sample_program(true, false);
        p_norm.payout_table = PayoutTable {
            low: Some((100, 400)),
            medium: Some((500, 2_000)),
            high: Some((0, 4_000)),
            critical: Some((0, 0)),
        };
        let mut p_rev = p_norm.clone();
        p_rev.payout_table = PayoutTable {
            low: Some((400, 100)),
            medium: Some((2_000, 500)),
            high: Some((4_000, 0)),
            critical: Some((0, 0)),
        };
        let norm_usd = scorer.compute_expected_payout_usd(&p_norm);
        let rev_usd = scorer.compute_expected_payout_usd(&p_rev);
        assert!((norm_usd - rev_usd).abs() < 1e-9);
        assert!(norm_usd > 0.0 && norm_usd.is_finite());

        // VDP uses vdp_utility_floor_usd
        let vdp = sample_program(false, false);
        assert!((scorer.compute_expected_payout_usd(&vdp) - 50.0).abs() < 1e-9);
    }

    #[test]
    fn config_mut_surface_richness_tech_prior_vdp_modes_and_whittle_urgency() {
        let mut scorer = EvScorer::default();
        assert_eq!(scorer.config().vdp_multiplier, 0.05);
        scorer
            .config_mut()
            .stack_prior_overrides
            .insert("custom-erp".into(), 1.8);

        let mut asset = AssetObservables {
            asset_id: "erp.acme.example".into(),
            technologies: vec!["  ".into(), "custom-erp".into(), "unknown-stack".into()],
            max_tech_epss: 0.5,
            has_kev_tech: true,
            ..AssetObservables::default()
        };
        let p_tech = scorer.compute_tech_prior(&asset);
        assert!((1.0..=4.0).contains(&p_tech));
        assert!(
            p_tech > 2.5,
            "KEV + override should lift tech prior: {p_tech}"
        );

        // Surface richness bounds: rich vs static+WAF
        let rich_asset = AssetObservables {
            is_admin_or_staging: true,
            has_upload_or_webhook: true,
            has_api_or_graphql: true,
            is_non_cdn_origin: true,
            has_auth_or_sso: true,
            is_custom_app: true,
            is_unexpanded_wildcard: true,
            param_count: 500,
            ..AssetObservables::default()
        };
        let dull_asset = AssetObservables {
            has_strict_waf: true,
            is_static_or_parked: true,
            ..AssetObservables::default()
        };
        let r_rich = EvScorer::compute_surface_richness(&rich_asset);
        let r_dull = EvScorer::compute_surface_richness(&dull_asset);
        assert!((r_rich - 1.6_f64.exp()).abs() < 1e-9);
        assert!(r_dull < 0.4 && r_dull >= (-1.6_f64).exp() - 1e-9);

        // All 4 SafeHarborTier variants and VDP modes
        let now = 1_700_100_000_i64;
        for (tier, expected_mult) in [
            (SafeHarborTier::Full, 1.08),
            (SafeHarborTier::Partial, 1.03),
            (SafeHarborTier::Unknown, 1.00),
            (SafeHarborTier::None, 0.92),
        ] {
            let mut prog = sample_program(true, false);
            prog.safe_harbor = tier;
            let bd = scorer.score(&prog, &asset, &[], Stage::HttpTlsFingerprint, now);
            assert!((bd.safe_harbor_multiplier - expected_mult).abs() < 1e-9);
        }

        for vdp_mult in [0.0, 0.05, 0.5, 1.0, f64::NAN] {
            let cfg = ValuationConfig {
                vdp_multiplier: vdp_mult,
                ..ValuationConfig::default()
            };
            let sc = EvScorer::new(cfg);
            let bd = sc.score(
                &sample_program(false, false),
                &asset,
                &[],
                Stage::TargetedDetection,
                now,
            );
            assert!(bd.ev_per_pod_sec.is_finite() && bd.ev_per_pod_sec >= 0.0);
            if vdp_mult == 0.0 {
                assert_eq!(bd.ev_per_pod_sec, 0.0);
            } else {
                assert!(bd.ev_per_pod_sec > 0.0);
            }
        }

        // Whittle urgency scaling: clamped [1.0, 3.0], preserves 0.0 EV on paused/strict VDP
        asset.ewma_block_rate = 0.0;
        let prog = sample_program(true, true);
        let base = scorer.score(&prog, &asset, &[], Stage::TargetedDetection, now);
        let boosted = scorer.score_with_whittle_urgency(
            &prog,
            &asset,
            &[],
            Stage::TargetedDetection,
            now,
            2.5,
        );
        let clamped_hi = scorer.score_with_whittle_urgency(
            &prog,
            &asset,
            &[],
            Stage::TargetedDetection,
            now,
            99.0,
        );
        let clamped_nan = scorer.score_with_whittle_urgency(
            &prog,
            &asset,
            &[],
            Stage::TargetedDetection,
            now,
            f64::NAN,
        );
        assert!((boosted.ev_per_pod_sec - 2.5 * base.ev_per_pod_sec).abs() < 1e-9);
        assert!((clamped_hi.ev_per_pod_sec - 3.0 * base.ev_per_pod_sec).abs() < 1e-9);
        assert!((clamped_nan.ev_per_pod_sec - base.ev_per_pod_sec).abs() < 1e-9);

        let strict_vdp_scorer = EvScorer::new(ValuationConfig::strict_cash_roi());
        let strict_boosted = strict_vdp_scorer.score_with_whittle_urgency(
            &sample_program(false, false),
            &asset,
            &[],
            Stage::TargetedDetection,
            now,
            3.0,
        );
        assert_eq!(strict_boosted.ev_per_pod_sec, 0.0);

        // Malformed TOML returns Err
        assert!(ValuationConfig::from_toml_str("not valid toml = [[[").is_err());
    }

    #[test]
    fn delta_future_and_ancient_timestamps_and_zero_severity_prior_fallback() {
        let cfg = ValuationConfig {
            severity_prior: [0.0, 0.0, 0.0, 0.0],
            ..ValuationConfig::default()
        };
        let scorer = EvScorer::new(cfg);

        let now = 1_700_100_000_i64;
        // Future timestamp clamps dt_secs to 0 -> full decay = 1.0
        let future = make_delta(DeltaEventKind::AuthSchemeRemoved, now + 86_400);
        let (m_fut, f_fut) = scorer.compute_delta_multiplier(&[future], now);
        assert!((f_fut - 1.0).abs() < 1e-12);
        assert!(m_fut > 3.0 && m_fut <= 7.0);

        // Ancient timestamp (exponent < -100) decays cleanly to exact 0.0 -> M_delta = 1.0
        let ancient = make_delta(DeltaEventKind::AuthSchemeRemoved, now - 10_000 * 3600);
        let (m_old, f_old) = scorer.compute_delta_multiplier(&[ancient], now);
        assert_eq!(f_old, 0.0);
        assert_eq!(m_old, 1.0);

        // Zero severity_prior gracefully falls back to empirical defaults
        let prog = sample_program(true, true);
        let payout = scorer.compute_expected_payout_usd(&prog);
        assert!(payout.is_finite() && payout > 1_000.0);
    }

    #[test]
    fn private_program_and_faster_sla_strictly_increase_v_prog() {
        let scorer = EvScorer::default();
        let asset = sample_asset();
        let now = 1_700_100_000_i64;

        let public_prog = sample_program(true, true);
        let mut private_prog = public_prog.clone();
        private_prog.is_private = true;

        let bd_pub = scorer.score(&public_prog, &asset, &[], Stage::TargetedDetection, now);
        let bd_priv = scorer.score(&private_prog, &asset, &[], Stage::TargetedDetection, now);
        assert!(bd_priv.unique_survival > bd_pub.unique_survival);
        assert!(bd_priv.v_prog > bd_pub.v_prog);

        let mut slow_prog = public_prog.clone();
        slow_prog.median_triage_hours = Some(500.0);
        slow_prog.median_bounty_hours = Some(2_000.0);
        slow_prog.na_informative_count = 100;
        let bd_slow = scorer.score(&slow_prog, &asset, &[], Stage::TargetedDetection, now);
        assert!(bd_pub.responsiveness_quality > bd_slow.responsiveness_quality);
        assert!(bd_pub.v_prog > bd_slow.v_prog);
    }

    proptest! {
        #[test]
        fn prop_ev_always_finite_non_negative_and_bounded(
            offers_bounty in any::<bool>(),
            is_private in any::<bool>(),
            age_days in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), Just(f64::NEG_INFINITY), -1000.0_f64..100000.0_f64],
            max_rps in prop_oneof![Just(f64::NAN), Just(0.0_f64), -10.0_f64..1000.0_f64],
            epss in prop_oneof![Just(f64::NAN), Just(f64::INFINITY), -5.0_f64..5.0_f64],
            block_rate in prop_oneof![Just(f64::NAN), -2.0_f64..2.0_f64],
            delta_age_hrs in -100_i64..5000_i64,
            resolved in 0_u32..50000_u32,
            hunters in 0_u32..50000_u32,
            low_max in 0_u32..5000_u32,
            crit_max in 0_u32..500_000_u32,
        ) {
            let scorer = EvScorer::default();
            let prog = ProgramMetrics {
                program_id: "hackerone:prop".into(),
                offers_bounty,
                is_private,
                safe_harbor: SafeHarborTier::Full,
                payout_table: PayoutTable {
                    low: Some((0, low_max)),
                    medium: Some((100, 1000)),
                    high: Some((500, 5000)),
                    critical: Some((1000, crit_max)),
                },
                historical_severity_counts: [1, 2, 3, 4],
                resolved_count: resolved,
                na_informative_count: 5,
                active_hunters: hunters,
                program_age_days: age_days,
                in_scope_asset_count: 10,
                median_triage_hours: Some(48.0),
                median_bounty_hours: Some(240.0),
                max_rps,
            };
            let asset = AssetObservables {
                asset_id: "prop.example".into(),
                has_api_or_graphql: true,
                max_tech_epss: epss,
                ewma_block_rate: block_rate,
                ..AssetObservables::default()
            };
            let now = 1_700_000_000_i64;
            let ev = make_delta(DeltaEventKind::ChaosSubdomainsChanged, now - delta_age_hrs * 3600);
            let bd = scorer.score(&prog, &asset, &[ev], Stage::HttpTlsFingerprint, now);
            prop_assert!(bd.ev_per_pod_sec.is_finite());
            prop_assert!(bd.ev_per_pod_sec >= 0.0);
            prop_assert!(bd.m_delta >= 1.0 && bd.m_delta <= 7.0001);
            prop_assert!(bd.p_tech >= 1.0 && bd.p_tech <= 4.0001);
            prop_assert!(bd.r_surf > 0.19 && bd.r_surf < 5.0);
            prop_assert!(bd.c_scan > 0.0);
            prop_assert!(bd.unique_survival > 0.0 && bd.unique_survival <= 1.0);
            prop_assert!(bd.responsiveness_quality > 0.0 && bd.responsiveness_quality <= 1.0);
        }
    }
}
