//! `lodestone-valuation` — Tier-0 Quantitative Valuation, Contextual Bandit, Multidimensional
//! Knapsack Scheduler, STADS Optimal Stopping, and Cross-Program Transfer Learning.
//!
//! All modules are 100% pure safe Rust (`#![forbid(unsafe_code)]`), CPU-only, deterministic
//! under seeded replay, and numerically guarded against `NaN`/`Inf` across extreme inputs:
//! - [`ev`]: Empirical-Bayes `V_prog`, 21-event sub-additive `M_delta`, `R_surf`, `P_tech`,
//!   `C_scan`, and `EV_0` implementing [`lodestone_core::ValuationScorer`].
//! - [`bandit`]: Hierarchical discounted Beta-Gamma (`gamma = 0.985`, two-speed immediate +
//!   delayed attribution) + Direct-Cholesky 24×24 Contextual LinTS/LinUCB with join-semilattice
//!   CRDT merge for brokerless fleet sync.
//! - [`knapsack`]: Online Primal-Dual Lagrangian Multidimensional Knapsack Scheduler enforcing
//!   `PodBudget`, per-program RPS caps, and mandatory 20% Delta / 10% Exploration / 70% EV slices.
//! - [`stopping`]: STADS Good-Turing / Chao1 + Weitzman Pandora's Box Optimal Stopping (`#20` I2)
//!   with cumulative `pod_hours_saved` telemetry.
//! - [`transfer`]: Boresight-hydratable stack-to-CWE empirical matrix, bounded cross-program
//!   `R^64` latent k-NN transfer (`<= 4,096` prototypes), and calibrated duplicate-risk scoring (`#20` I5).
//! - [`whittle`]: Closed-form Collapsing Restless Bandit Whittle Rescan Index (Whittle 1988;
//!   Mate et al., NeurIPS 2020) for proactive re-monitoring of high-churn quiet assets.
//! - [`rarity`]: "Less Common Corners First" statistical rarity exploration engine combining
//!   Good-Turing + Laplace inverse-frequency surprisal across 6 attack-surface facets,
//!   Dirichlet-Multinomial epistemic combination novelty, and crowding-adjusted neglect.
//! - [`step_planner`]: Min-Step / Max-Bounty sequential decision planner (`ValuePerStepPlanner`)
//!   using Wald/SPRT reachability, expected remaining steps, collision survival, and shadow-price
//!   optimal stopping.
//! - [`competition`]: First-Mover Duplicate-Race & Program SLA-Liquidity Engine combining
//!   sub-critical Hawkes self-exciting crowd intensity, 8-point Gauss-Legendre Weibull-Hawkes
//!   survival, and Empirical-Bayes Gamma-Exponential program responsiveness / zombie detection.
//! - [`e_value`]: Safe Anytime-Valid Inference (SAVI) ONS betting-score test martingales,
//!   Wang-Ramdas fleet-wide e-BH False Discovery Rate control, and passive target-stress
//!   compliance martingales.
//! - [`eig_policy`]: Information-Theoretic Multi-Hypothesis Expected Information Gain planner
//!   (Lindley 1956) and passive black-box RBAC/ABAC/multi-tenant role-policy matrix invariant
//!   solver with marginal test-account ROI optimization.

#![forbid(unsafe_code)]

pub mod bandit;
pub mod competition;
pub mod e_value;
pub mod eig_policy;
pub mod ev;
pub mod knapsack;
pub mod rarity;
pub mod step_planner;
pub mod stopping;
pub mod transfer;
pub mod whittle;

pub use bandit::{
    build_context_vector, cholesky_decompose_spd, cholesky_solve, solve_lower,
    solve_upper_transpose, ArmPosterior, ArmSufficientStats, BanditArmKey, BanditConfig,
    BanditCrdtState, BanditFeedback, BanditQuote, ContextVec, ContextualBandit, DecisionSnapshot,
    DelayedOutcome, ExploreMode, FeedbackKind, ProxyOutcome, ShardSufficientStats, CONTEXT_DIM,
};
pub use competition::{
    integrate_weibull_hawkes_hazard, CompetitionAssessment, CompetitionConfig, CompetitionEngine,
    CompetitionRaceInput, CompetitionSnapshot, CrowdEventKind, HawkesProgramState,
    ProgramLiquidityAssessment, ProgramResponsivenessModel, ZombieProgramVerdict,
    DEFAULT_MAX_TRACKED_PROGRAMS, MAX_HALF_LIFE_HOURS, MAX_HAWKES_BRANCHING_RATIO,
    MAX_HAWKES_EXCITATION, MAX_RACE_URGENCY_MULTIPLIER, MIN_RACE_URGENCY_MULTIPLIER,
};
pub use e_value::{
    cmp_e_value_desc, ComplianceMartingaleConfig, ComplianceStressLevel,
    ComplianceStressMartingale, ComplianceThrottleAdvisory, EProcessConfig, EProcessDecision,
    EbhDiscovery, FdrCertificate, FleetEbhController, FleetHypothesisEValue, HypothesisEProcess,
    PassiveResponseTelemetry, DEFAULT_MAX_TRACKED_ORIGINS,
};
pub use eig_policy::{
    compute_eig_bits, compute_joint_eig_bits, default_action_compliance_risk, normalize_simplex,
    parameterize_resource_template, shannon_entropy_bits, BeliefUpdateResult, EigActionRanking,
    EigPlanDecision, EigPlannerConfig, EigPolicySummary, ExpectedInformationGainPlanner,
    JointHypothesisSpec, PolicyAnomaly, PolicyAnomalyKind, PolicyCellState, PolicyObservation,
    PolicyVerb, ProbeOutcomeBucket, RoleOrderEdge, RolePolicyMatrixSolver, TestAccountRoiPlan,
    TestAccountTier, TestAccountTierRoi, ALL_CLOSED_ACTIONS, EIG_POLICY_PASSIVE_ONLY,
    MAX_DIRICHLET_ENTRIES, MAX_JOINT_HYPOTHESES, MAX_POLICY_CELLS, NUM_OUTCOME_BUCKETS,
};
pub use ev::{EvScorer, ValuationConfig};
pub use knapsack::{
    AllocationSlice, CandidateJob, KnapsackConfig, LagrangianKnapsackScheduler, ScheduledBatch,
    ScheduledItem, WindowResourceCaps,
};
pub use lodestone_core;
pub use rarity::{
    asset_kind_token, classify_endpoint_archetypes, classify_subdomain_pattern,
    crowding_density_from_program, port_bucket, ComboCountEntry, CweFrequencyRecord,
    FacetFrequencyTable, RarityAssessment, RarityConfig, RarityCorpusSnapshot,
    RarityExplorationEngine, RarityFacet, RarityFeatureProfile, DEFAULT_MAX_COMBO_ENTRIES,
    DEFAULT_MAX_TOKENS_PER_FACET, MAX_RARITY_MULTIPLIER, MIN_RARITY_MULTIPLIER,
};
pub use step_planner::{
    compose_net_payout_usd, compose_net_payout_with_competition, default_action_info_gain,
    default_action_step_cost, default_corroboration_log_odds, expected_remaining_steps, logit,
    net_payout_from_breakdown, net_payout_from_breakdown_with_competition,
    wald_reachability_probability, RankedStepCandidate, StepCandidate, StepPlan, StepPlanDecision,
    StepPlannerConfig, ValuePerStepPlanner, DEFAULT_CORROBORATION_PROB,
    DEFAULT_MIN_INFO_GAIN_FLOOR, MAX_LOG_ODDS, MIN_LOG_ODDS,
};
pub use stopping::{
    behavioral_species_key, OptimalStoppingTracker, StoppingConfig, StoppingKey,
    StoppingSketchState, MAX_SPECIES_SLOTS, MAX_STOPPING_STREAMS,
};
pub use transfer::{
    CwePriorRecommendation, LatentPrototype, LatentPrototypeIndex, PriorArtSummary, StackCwePrior,
    TransferPriorEngine, DEFAULT_MAX_PROTOTYPES, LATENT_DIM,
};
pub use whittle::{
    compute_whittle_index, evolve_passive_belief, is_forward_indexable, stationary_drift_prob,
    whittle_to_urgency_multiplier, AssetKindBucket, BetaTransitionCounts, WhittleArmClassKey,
    WhittleAssetEntry, WhittleAssetState, WhittleClassEntry, WhittleConfig, WhittleEvaluation,
    WhittleRescanIndex, WhittleSnapshot, MAX_WHITTLE_ASSETS, MAX_WHITTLE_CLASSES,
};

#[cfg(test)]
mod integration_tests {
    use std::collections::BTreeMap;

    use lodestone_core::{
        AssetObservables, DeltaEvent, DeltaEventKind, PayoutTable, PodProfile, ProgramMetrics,
        SafeHarborTier, Stage, StoppingDecision, ValuationScorer,
    };

    use super::*;

    #[test]
    fn end_to_end_ev_bandit_knapsack_stopping_transfer_pipeline() {
        let scorer = EvScorer::default();
        let mut bandit = ContextualBandit::new("pod-0", BanditConfig::default());
        let mut scheduler = LagrangianKnapsackScheduler::default();
        let mut stopping = OptimalStoppingTracker::default();
        let transfer = TransferPriorEngine::default();

        let now = 1_700_200_000_i64;
        let program = ProgramMetrics {
            program_id: "hackerone:fintech".into(),
            offers_bounty: true,
            is_private: true,
            safe_harbor: SafeHarborTier::Full,
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_500, 5_000)),
                high: Some((8_000, 15_000)),
                critical: Some((25_000, 50_000)),
            },
            historical_severity_counts: [5, 10, 6, 2],
            resolved_count: 23,
            na_informative_count: 4,
            active_hunters: 15,
            program_age_days: 90.0,
            in_scope_asset_count: 12,
            median_triage_hours: Some(18.0),
            median_bounty_hours: Some(96.0),
            max_rps: 8.0,
        };
        let asset = AssetObservables {
            asset_id: "graphql.fintech.example".into(),
            has_api_or_graphql: true,
            has_auth_or_sso: true,
            is_non_cdn_origin: true,
            is_custom_app: true,
            technologies: vec!["graphql".into(), "nextjs".into()],
            max_tech_epss: 0.35,
            ..AssetObservables::default()
        };
        let deltas = vec![DeltaEvent {
            event_id: "ev_chaos_1".into(),
            program_id: program.program_id.clone(),
            kind: DeltaEventKind::ChaosSubdomainsChanged,
            canonical_key: asset.asset_id.clone(),
            detail_json: "{}".into(),
            detected_at_unix: now - 300,
        }];

        // 1. Score EV_0
        let bd = scorer.score(&program, &asset, &deltas, Stage::TargetedDetection, now);
        assert!(bd.ev_per_pod_sec > 0.0 && bd.m_delta > 2.0);

        // 2. Quote contextual bandit utility
        let phi = build_context_vector(
            &bd,
            &program,
            &asset,
            Stage::TargetedDetection,
            1.8,
            1.2,
            true,
        );
        let arm = BanditArmKey::new(&program.program_id, Stage::TargetedDetection);
        let quote = bandit.quote(
            arm,
            bd.ev_per_pod_sec,
            bd.c_scan,
            &phi,
            ExploreMode::DeterministicLinUcb,
        );
        assert!(quote.utility_per_pod_sec > 0.0);

        // 3. Schedule via Lagrangian Knapsack
        let budget = PodProfile::Small2Gb.budget();
        let caps = WindowResourceCaps::from_pod_budget(&budget, 30.0);
        let mut rps = BTreeMap::new();
        rps.insert(program.program_id.clone(), program.max_rps);

        let job = CandidateJob {
            job_id: quote.decision_id.clone(),
            program_id: program.program_id.clone(),
            asset_id: asset.asset_id.clone(),
            stage: Stage::TargetedDetection,
            utility_per_pod_sec: quote.utility_per_pod_sec,
            estimated_cost_pod_sec: bd.c_scan,
            m_delta: bd.m_delta,
            exploration_uncertainty: quote.uncertainty_sigma,
            cpu_cost: bd.c_scan,
            net_requests: 20.0,
            ram_mib: 120.0,
            ai_cost: 1.0,
        };
        let batch = scheduler.schedule(&caps, &rps, &[job]);
        assert_eq!(batch.admitted.len(), 1);
        assert_eq!(batch.admitted[0].slice, AllocationSlice::DeltaFastLane);

        // 4. Cold-start transfer priors recommend GraphQL/NextJS CWEs
        let recs = transfer.recommend_cwe_priors(&program.program_id, None, &asset.technologies, 8);
        assert!(!recs.is_empty());
        assert!(recs.iter().any(|r| r.cwe_id == "CWE-639"));

        // 5. Evaluate STADS stopping tracker with Knapsack marginal shadow price
        let sk = StoppingKey::new(&asset.asset_id, Stage::TargetedDetection);
        let sp = behavioral_species_key(200, "application/json", 0x1234, "/graphql");
        stopping.record_probe(&sk, sp);
        let stop_dec = stopping.evaluate(
            &sk,
            bd.v_prog,
            0.5,
            batch.marginal_shadow_price_usd_per_ps,
            40,
        );
        assert!(matches!(stop_dec, StoppingDecision::Continue { .. }));

        // Verify duplicate risk assessment produces a well-formed banner
        let dup =
            transfer.assess_duplicate_risk(&program.program_id, "CWE-639", &asset.technologies, 0);
        assert!((0.0..=1.0).contains(&dup.risk));
        assert!(!dup.banner.is_empty());

        // 6. Whittle Rescan Index proactive re-monitoring urgency wires cleanly into EV & Knapsack
        let mut whittle = WhittleRescanIndex::default();
        let wkey = WhittleArmClassKey::from_bucket(&program.program_id, AssetKindBucket::UrlPrefix);
        whittle.observe_rescan(&wkey, &asset.asset_id, false, now - 24 * 3600);
        whittle.observe_transition(&wkey, false, true);
        let urgency = whittle.urgency_multiplier(&wkey, &asset.asset_id, now, 24.0);
        assert!((1.0..=3.0).contains(&urgency) && urgency > 1.0);
        let boosted_bd = scorer.score_with_whittle_urgency(
            &program,
            &asset,
            &deltas,
            Stage::TargetedDetection,
            now,
            urgency,
        );
        assert!(boosted_bd.ev_per_pod_sec > bd.ev_per_pod_sec);

        // 7. Rarity Exploration ("Less Common Corners First") + ValuePerStepPlanner compose cleanly
        let mut rarity = RarityExplorationEngine::default();
        let common_corner = RarityFeatureProfile {
            asset_kind: AssetKindBucket::ApexDomain,
            port: Some(443),
            tech_stack: vec!["wordpress".into(), "nginx".into()],
            endpoint_archetypes: vec!["static_web".into()],
            subdomain_pattern: "www_apex".into(),
            cwe_families: vec!["CWE-79".into()],
            crowding_density: 18.0,
        };
        for _ in 0..40 {
            rarity.observe_profile(&common_corner);
        }
        let rare_corner = RarityFeatureProfile::from_observables(
            &lodestone_core::AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: asset.asset_id.clone(),
                port: Some(9443),
                path_prefix: "/graphql".into(),
            },
            &asset,
            &program,
            None,
            None,
            Some("application/x-protobuf"),
            vec!["CWE-444".into()],
            0,
        );
        let (rarity_bd, rare_assess) = rarity.apply_to_breakdown(&boosted_bd, &rare_corner);
        assert!(rarity_bd.ev_per_pod_sec > boosted_bd.ev_per_pod_sec);
        assert!((1.0..=4.0).contains(&rare_assess.rarity_multiplier));

        let v_net_rare = net_payout_from_breakdown(&boosted_bd, &rare_assess, urgency);
        let common_assess = rarity.assess(&common_corner);
        let v_net_common = net_payout_from_breakdown(&boosted_bd, &common_assess, 1.0);
        let planner = ValuePerStepPlanner::default();
        let plan = planner.plan_with_stopping_decision(
            &[
                StepCandidate {
                    target_id: "www.fintech.example".into(),
                    hypothesis_id: "hyp_common".into(),
                    candidate_action: lodestone_core::ProbeAction::CorsOriginCheck,
                    current_log_odds: 0.10,
                    expected_info_gain_delta_l: 0.60,
                    step_cost: default_action_step_cost(
                        lodestone_core::ProbeAction::CorsOriginCheck,
                    ),
                    expected_net_payout_usd: v_net_common,
                    collision_prob: 0.80,
                    rarity_multiplier: common_assess.rarity_multiplier,
                    is_current_target: true,
                },
                StepCandidate {
                    target_id: asset.asset_id.clone(),
                    hypothesis_id: "hyp_rare".into(),
                    candidate_action: lodestone_core::ProbeAction::GraphqlBoundaryCheck,
                    current_log_odds: 0.35,
                    expected_info_gain_delta_l: default_action_info_gain(
                        lodestone_core::ProbeAction::GraphqlBoundaryCheck,
                    ),
                    step_cost: default_action_step_cost(
                        lodestone_core::ProbeAction::GraphqlBoundaryCheck,
                    ),
                    expected_net_payout_usd: v_net_rare,
                    collision_prob: 0.05,
                    rarity_multiplier: rare_assess.rarity_multiplier,
                    is_current_target: false,
                },
            ],
            8,
            batch.marginal_shadow_price_usd_per_ps,
            Some("www.fintech.example"),
            Some(&stop_dec),
        );
        assert_eq!(plan.ranked[0].target_id, asset.asset_id);
        assert!(matches!(
            plan.decision,
            StepPlanDecision::PivotToRarerCorner { .. }
        ));

        // 8. Competition duplicate-race + SAVI e-process + fleet e-BH FDR + compliance martingale
        let mut comp = CompetitionEngine::default();
        comp.record_crowd_event(
            &program.program_id,
            CrowdEventKind::ChaosBroadcast,
            now - 300,
        );
        let comp_assess = comp.evaluate(
            &program,
            &CompetitionRaceInput {
                delta_age_hours: 1.5,
                investigation_lead_hours: 2.0,
                chaos_subdomain_count: 1_200,
                rarity_multiplier: rare_assess.rarity_multiplier,
                stale_queue_age_hours: Some(18.0),
                now_unix: now,
            },
        );
        assert!(comp_assess.first_mover_survival > 0.0 && comp_assess.first_mover_survival <= 1.0);
        assert_eq!(
            comp_assess.liquidity.verdict,
            ZombieProgramVerdict::ActiveResponsive
        );
        let comp_bd = scorer.score_with_competition(
            &program,
            &asset,
            &deltas,
            Stage::TargetedDetection,
            now,
            &comp_assess,
        );
        assert!(comp_bd.ev_per_pod_sec > 0.0);

        let v_net_comp = net_payout_from_breakdown_with_competition(
            &comp_bd,
            &rare_assess,
            urgency,
            &comp_assess,
        );
        assert!(v_net_comp > 0.0);

        let mut ep = HypothesisEProcess::default();
        let _ = ep.observe_score(0.85);
        let mut futility_dec = ep.decision();
        for _ in 0..16 {
            futility_dec = ep.observe_score(0.05);
            if matches!(futility_dec, EProcessDecision::FutilityPrune { .. }) {
                break;
            }
        }
        assert!(matches!(
            futility_dec,
            EProcessDecision::FutilityPrune { .. }
        ));
        let pruned_plan = planner.plan_with_e_process(
            &[StepCandidate {
                target_id: "www.fintech.example".into(),
                hypothesis_id: "hyp_dead".into(),
                candidate_action: lodestone_core::ProbeAction::CorsOriginCheck,
                current_log_odds: 0.10,
                expected_info_gain_delta_l: 0.50,
                step_cost: 0.60,
                expected_net_payout_usd: v_net_common,
                collision_prob: 0.10,
                rarity_multiplier: 1.0,
                is_current_target: true,
            }],
            8,
            batch.marginal_shadow_price_usd_per_ps,
            Some("www.fintech.example"),
            None,
            Some(&futility_dec),
        );
        assert!(matches!(
            pruned_plan.decision,
            StepPlanDecision::OptimalStop { ref reason, .. } if reason == "e_process_futility_prune"
        ));

        let cert = FleetEbhController::default().evaluate(&[
            FleetHypothesisEValue {
                program_id: program.program_id.clone(),
                hypothesis_id: "hyp_rare".into(),
                e_value: 80.0,
            },
            FleetHypothesisEValue {
                program_id: program.program_id.clone(),
                hypothesis_id: "hyp_dead".into(),
                e_value: ep.e_value(),
            },
        ]);
        assert_eq!(cert.discovered_count, 1);
        assert!(cert.guaranteed_fdr_upper_bound <= 0.05);

        let mut stress = ComplianceStressMartingale::default();
        let adv = stress.observe(
            "https://graphql.fintech.example",
            PassiveResponseTelemetry {
                status_code: 200,
                latency_ms: 95.0,
                baseline_latency_ms: 100.0,
            },
        );
        assert_eq!(adv.level, ComplianceStressLevel::Healthy);

        // 9. Joint EIG planning + passive role-policy matrix invariant solver
        let eig_planner = ExpectedInformationGainPlanner::default();
        let mut policy_solver = RolePolicyMatrixSolver::new();
        policy_solver.observe(&PolicyObservation {
            role_id: "unauth".into(),
            tenant_id: None,
            declared_privilege_rank: Some(0),
            resource_template: "https://graphql.fintech.example/api/v1/orgs/77/transfers/99".into(),
            verb: PolicyVerb::Get,
            state: PolicyCellState::Deny,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 5_000.0,
        });
        let eig_summary = policy_solver.summarize_with_eig(
            &asset.asset_id,
            &eig_planner,
            &[
                JointHypothesisSpec {
                    hypothesis_id: "hyp_bola".into(),
                    hypothesis_class: "bola_idor".into(),
                    prior_prob: 0.35,
                    expected_net_value_usd: 5_000.0,
                    is_null_hypothesis: false,
                },
                JointHypothesisSpec {
                    hypothesis_id: "hyp_null".into(),
                    hypothesis_class: "benign_null".into(),
                    prior_prob: 0.65,
                    expected_net_value_usd: 0.0,
                    is_null_hypothesis: true,
                },
            ],
            &ALL_CLOSED_ACTIONS,
            0,
            false,
        );
        assert!(eig_summary.passive_analysis_only);
        assert!(eig_summary.auto_submit_prohibited);
        assert!(matches!(
            eig_summary.eig_decision,
            EigPlanDecision::ExecuteAction { .. }
        ));
        assert!(eig_summary.test_account_roi.recommended_next_tier.is_some());
    }
}
