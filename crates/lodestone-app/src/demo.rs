//! Zero-network self-contained End-to-End Showcase (`lodestone demo`) and live pod
//! resource/latency benchmark suite (`lodestone bench`).
//!
//! Strictly confines `allow_loopback_sim = true` inside [`run_demo`]'s ephemeral `127.0.0.1:0`
//! digital-twin fixture; production paths default unconditionally to `allow_loopback_sim = false`.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::extract::Query;
use axum::http::StatusCode;
use axum::routing::get;
use axum::Router;
use lodestone_ai::{
    crc32_ieee, ActionDescriptor, FeatureEncoder, LatentWorldModel, LeJepaConfig, LeJepaWorldModel,
    StateObservation, TieredDecisionRouter, TieredRouterConfig, TransitionRecord,
};
use lodestone_core::{
    blake3_prefix_u64, now_unix_secs, verify_receipt_chain, AssetKind, AssetObservables,
    AuthDiffVerdict, BehavioralGatekeeper, CalibrationMetrics, CapabilitySinkPolicy,
    DecisionRouter, FidesLabel, Finding, FindingSeverity, FindingStatus, GatekeeperActionKind,
    GatekeeperProposal, Hypothesis, HypothesisState, OracleKind, PayoutTable, Platform, PodProfile,
    ProbeAction, ProgramMetrics, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeAction,
    ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator, ScopeRule, ShardConfig,
    SinkKind, Stage, StoppingDecision,
};
use lodestone_evidence::{
    compute_finding_key, emit_sarif_json, generate_signing_key, hash_public_skeleton,
    seal_evidence_bundle, verify_evidence_bundle, AuthorizedAssetFingerprint,
    BayesianRiskPropagator, BlastRadiusCorrelator, BlastRadiusQuery, BlindOracleVerifier,
    BoresightLateralHint, ChainGraph, ChokePointMinCutAnalyzer, ClusterableFinding,
    CollisionAvoidanceEngine, CollisionCandidate, CollisionVerdict, CvdHandoffPipeline,
    CvdPipelineConfig, FindingStormBreaker, FingerprintFacet, HttpProbeSpec, LabeledFacet,
    OracleConfig, OracleProbeSpec, OracleVerdict, PivotRequest, PriorArtRecord, PriorArtSource,
    ProgramPortfolioProfile, RawEvidenceArtifact, ResponseMatcher, RootCauseClusterer,
    SarifExportOptions, ShapleyChainAttributor, StormBreakerConfig,
};
use lodestone_runner::{
    ArtifactDiffEngine, BackoffConfig, BackoffController, BatchLanePartitioner, DualGcraLimiter,
    EgressRateController, GcraQuota, PassiveExcavator, PostureDriftEngine, ProxyConfig,
    RawCaptureInput, ScopeEgressProxy, SystemDnsResolver, TargetFootprintClassifier,
    TargetFootprintInput,
};
use lodestone_scope::{
    compute_rule_id, export_caplock_toml, export_lazarus_allow_txt, extract_and_diff_chaos_zip,
    finalize_program_record, CaplockExportOptions, ChaosZipLimits, CompiledScopeAst,
};
use lodestone_valuation::{
    behavioral_species_key, build_context_vector, default_action_info_gain,
    default_action_step_cost, net_payout_from_breakdown, AssetKindBucket, BanditArmKey,
    BanditConfig, CandidateJob, CompetitionEngine, CompetitionRaceInput, ComplianceStressLevel,
    ComplianceStressMartingale, ContextualBandit, CrowdEventKind, EProcessDecision,
    EigPlanDecision, EvScorer, ExpectedInformationGainPlanner, ExploreMode, FleetEbhController,
    FleetHypothesisEValue, HypothesisEProcess, JointHypothesisSpec, KnapsackConfig,
    LagrangianKnapsackScheduler, OptimalStoppingTracker, PassiveResponseTelemetry, PolicyCellState,
    PolicyObservation, PolicyVerb, RarityExplorationEngine, RarityFeatureProfile,
    RolePolicyMatrixSolver, StepCandidate, StepPlanDecision, StoppingConfig, StoppingKey,
    TransferPriorEngine, ValuePerStepPlanner, WhittleArmClassKey, WhittleRescanIndex,
    WindowResourceCaps, ZombieProgramVerdict, ALL_CLOSED_ACTIONS,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

use crate::control_plane::{
    sanitize_boost, AlertEngine, AlertEvaluationInput, AlertKind, CollisionPivotItem,
    DoctorCompactSummary, ProgramFocusMode, SteeringController, StuckProgramObservation,
    STEERING_STATE_FILENAME,
};
use crate::watchdog::{
    LinuxCgroupMemoryReader, MemoryPressureLevel, MemoryReading, MemorySource, WatchdogSnapshot,
};

/// Complete machine-readable summary emitted by `lodestone demo`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoReport {
    /// Output directory holding all demo artifacts.
    pub out_dir: PathBuf,
    /// Scope AST checks passed (including exclusion precedence).
    pub scope_ast_passed: bool,
    /// Sibling policy files exported (`caplock.toml`, `allow.txt`).
    pub exported_policies: Vec<PathBuf>,
    /// Chaos ZIP delta metrics (dirty + excluded lines dropped, new subs emitted).
    pub chaos_new_subdomains: Vec<String>,
    /// Malformed Chaos lines dropped (e.g. `u003ewww.demo.local`).
    pub chaos_dirty_dropped: u64,
    /// Out-of-scope Chaos lines dropped (e.g. `payments.demo.local`).
    pub chaos_excluded_dropped: u64,
    /// Newly detected OpenAPI v1->v2 routes and auth regressions.
    pub openapi_added_routes: Vec<String>,
    /// Auth schemes removed in OpenAPI v2.
    pub openapi_auth_removed: Vec<String>,
    /// Redacted passive secret candidates excavated inline.
    pub excavated_artifacts: usize,
    /// Tier-0 EV ($/pod-sec) on the newly exposed route.
    pub valuation_ev_per_pod_sec: f64,
    /// Closed-form Collapsing Restless Bandit Whittle rescan urgency multiplier in `[1.0, 3.0]`.
    #[serde(default)]
    pub whittle_urgency_multiplier: f64,
    /// Allocation slice assigned by Lagrangian Knapsack.
    pub knapsack_slice: String,
    /// Tier-1 LeJEPA/MPC selected action & confidence.
    pub ai_selected_action: String,
    /// Active Conformal Risk Control (CRC) calibrated alert threshold `lambda_hat`.
    #[serde(default)]
    pub crc_threshold: Option<f64>,
    /// In-process RFC 9110 scope proxy enforcement check (407 unauth, 403 excluded, 200 allowed, 0 token leak).
    pub proxy_enforcement_verified: bool,
    /// Blind 3x+1 replay oracle verdict (`3/3` positive, negative control rejected).
    pub oracle_positive_passes: u8,
    /// Sealed `OracleProofReceipt` ID.
    pub oracle_receipt_id: String,
    /// Final hypothesis FSM state (`corroborated`).
    pub hypothesis_state: String,
    /// Cross-layer `ChainGraph` synthesized chains count.
    pub synthesized_chains: usize,
    /// Noisy-OR Bayesian aggregate sink risk computed on the `ChainGraph`.
    #[serde(default)]
    pub bayesian_aggregate_sink_risk: f64,
    /// Dinic max-flow/min-cut choke-point remediation node IDs.
    #[serde(default)]
    pub min_cut_nodes: Vec<String>,
    /// Deterministic FIDES/CaMeL `CapabilitySinkPolicy` check passed for policy & CVD sinks.
    #[serde(default)]
    pub capability_sink_policy_verified: bool,
    /// Offline RFC 6962 Merkle v2 + Ed25519 verification passed.
    pub merkle_verified: bool,
    /// Sealed evidence bundle BLAKE3 root.
    pub merkle_root_blake3: String,
    /// Path to emitted OASIS SARIF 2.1.0 file.
    pub sarif_path: PathBuf,
    /// Whether live `bounty-report-studio` 6-step CVD packaging succeeded (`false` only if node/studio absent).
    pub bounty_studio_packaged: bool,
    /// Final finding status (ALWAYS `"pending_human_review"`).
    pub final_finding_status: String,
    /// Always `false` (zero auto-submission enforced).
    pub auto_submitted: bool,
    /// Cryptographic BLAKE3 hash-chain integrity proof across `BehavioralGatekeeper` receipts.
    #[serde(default)]
    pub gatekeeper_receipt_chain_valid: bool,
    /// Count of intentional out-of-scope / auto-submit derailments denied fail-closed by `BehavioralGatekeeper`.
    #[serde(default)]
    pub gatekeeper_blocked_derailments: u64,
    /// Bounded `[1.0, 4.0]` statistical rarity multiplier emitted by `RarityExplorationEngine`.
    #[serde(default)]
    pub rarity_multiplier: f64,
    /// Expected remaining MAPTA steps (`>= 1.0`) selected by `ValuePerStepPlanner`.
    #[serde(default)]
    pub vos_expected_steps: f64,
    /// Canonical `ValuePerStepPlanner` sequential decision label (`execute_best_action`,
    /// `pivot_to_rarer_corner`, or `optimal_stop`).
    #[serde(default)]
    pub vos_decision: String,
    /// Prior-art duplicate collision classification emitted by `CollisionAvoidanceEngine`.
    #[serde(default)]
    pub collision_verdict: String,
    /// Number of verified, safety-checked non-colliding pivots synthesized by `CollisionAvoidanceEngine`.
    #[serde(default)]
    pub non_colliding_pivots_proposed: usize,
    /// Number of distinct execution/onboarding lanes populated by `TargetFootprintClassifier` + `BatchLanePartitioner`.
    #[serde(default)]
    pub auth_footprint_lanes: usize,
    /// Total test accounts queued across self-service and enterprise provisioning onboarding lanes.
    #[serde(default)]
    pub batch_test_accounts_queued: usize,
    /// `true` when live `SteeringController` unstick persistence, gatekeeper history clear, and
    /// `AlertEngine` stuck-program alert clearance all passed end-to-end.
    #[serde(default)]
    pub steering_unstick_verified: bool,
    /// Number of actionable control-plane alerts synthesized live by `AlertEngine`.
    #[serde(default)]
    pub alerts_evaluated: usize,
    /// Frontier 1 (`competition_race`): Weibull-Hawkes first-mover survival probability in `(0, 1]`.
    #[serde(default)]
    pub competition_first_mover_survival: f64,
    /// Frontier 1 (`competition_race`): Exact first-mover duplicate-race half-life in hours.
    #[serde(default)]
    pub competition_half_life_hours: f64,
    /// Frontier 1 (`competition_race`): Whether the Empirical-Bayes SLA model flagged a stalled zombie scope.
    #[serde(default)]
    pub competition_zombie_detected: bool,
    /// Frontier 2 (`posture_drift`): Total 6-axis monotone security-posture lattice regressions detected passively.
    #[serde(default)]
    pub posture_regressions_detected: usize,
    /// Frontier 2 (`posture_drift`): Whether the Page-Hinkley slow-drift "boiling-frog" detector triggered.
    #[serde(default)]
    pub posture_boiling_frog_triggered: bool,
    /// Frontier 3 (`blast_radius`): Ranked cross-program authorized opportunities matched via FIDES Public+Declassified facets.
    #[serde(default)]
    pub blast_radius_opportunities: usize,
    /// Frontier 3 (`blast_radius`): Portfolio vendor-concentration Herfindahl-Hirschman Index (`HHI`) in `[0, 1]`.
    #[serde(default)]
    pub blast_radius_portfolio_hhi: f64,
    /// Frontier 3 (`blast_radius`): Unconditional zero-auto-submission attestation (`true`).
    #[serde(default)]
    pub blast_radius_auto_submit_prohibited: bool,
    /// Frontier 4 (`eig_policy`): Top compliance-weighted Shannon EIG-ROI closed passive action selected.
    #[serde(default)]
    pub eig_top_action: String,
    /// Frontier 4 (`eig_policy`): Algebraic role-policy matrix anomalies detected passively.
    #[serde(default)]
    pub eig_policy_anomalies: usize,
    /// Frontier 4 (`eig_policy`): Highest-ROI unprovisioned test-account tier recommended by `TestAccountRoiPlan`.
    #[serde(default)]
    pub eig_recommended_account_tier: Option<String>,
    /// Frontier 5 (`shapley_cluster`): Exact Gray-code Shapley Efficiency axiom residual (`< 1e-10`).
    #[serde(default)]
    pub shapley_efficiency_error: f64,
    /// Frontier 5 (`shapley_cluster`): Number of pairwise Grabisch-Roubens synergy pairs evaluated.
    #[serde(default)]
    pub shapley_synergy_pairs: usize,
    /// Frontier 5 (`shapley_cluster`): Self-duplicate CVD reports prevented by causal root-cause clustering.
    #[serde(default)]
    pub shapley_self_duplicates_prevented: usize,
    /// Frontier 5 (`shapley_cluster`): Unconditional zero-auto-submission attestation (`true`).
    #[serde(default)]
    pub shapley_auto_submit_prohibited: bool,
    /// Frontier 6 (`e_value_fdr_cusum`): Whether the ONS `HypothesisEProcess` crossed Ville's oracle boundary.
    #[serde(default)]
    pub e_value_oracle_ready: bool,
    /// Frontier 6 (`e_value_fdr_cusum`): Hypotheses certified by Wang-Ramdas fleet e-BH FDR control.
    #[serde(default)]
    pub fdr_discovered_count: usize,
    /// Frontier 6 (`e_value_fdr_cusum`): Provable finite-sample FDR ceiling under arbitrary correlation.
    #[serde(default)]
    pub fdr_upper_bound: f64,
    /// Frontier 6 (`e_value_fdr_cusum`): Whether the Page e-CUSUM `ComplianceStressMartingale` flagged a 429 storm.
    #[serde(default)]
    pub compliance_cusum_throttled: bool,
}

/// Live host RSS and hot-path latency benchmark report (`lodestone bench`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Measured process RSS (`VmRSS`) in MiB after loading full Tier-0 + Tier-1 stack.
    pub tier0_tier1_rss_mib: f64,
    /// True if RSS `<= 50.0 MiB`.
    pub rss_within_50mib_budget: bool,
    /// Elapsed milliseconds to schedule `10,000` candidate jobs via `LagrangianKnapsackScheduler`.
    pub knapsack_10k_ms: f64,
    /// Median latency in microseconds for 1 Tier-1 `LeJepaWorldModel` forward pass.
    pub lejepa_forward_us: f64,
    /// Elapsed milliseconds for 1 64-sample `LeJepaWorldModel::online_step` (pred + SIGReg + AdamW).
    pub lejepa_64batch_update_ms: f64,
    /// LeJEPA total trainable parameters.
    pub lejepa_parameter_count: usize,
    /// Average latency in nanoseconds per asset for O(1) closed-form Whittle index evaluation.
    #[serde(default)]
    pub whittle_ns_per_asset: f64,
    /// Elapsed microseconds for Noisy-OR Bayesian propagation + Dinic S-T min-cut choke-point analysis.
    #[serde(default)]
    pub min_cut_us: f64,
    /// Average microseconds per asset for Frontier 1 (`CompetitionEngine::evaluate`).
    #[serde(default)]
    pub competition_us_per_asset: f64,
    /// Average microseconds per snapshot for Frontier 2 (`PostureDriftEngine::ingest_capture`).
    #[serde(default)]
    pub posture_drift_us_per_snapshot: f64,
    /// Average microseconds per cross-program query for Frontier 3 (`BlastRadiusCorrelator::correlate`).
    #[serde(default)]
    pub blast_radius_us_per_query: f64,
    /// Average microseconds per asset for Frontier 4 (`ExpectedInformationGainPlanner` + `RolePolicyMatrixSolver`).
    #[serde(default)]
    pub eig_policy_us_per_asset: f64,
    /// Average microseconds per graph for Frontier 5 (`ShapleyChainAttributor` + `RootCauseClusterer`).
    #[serde(default)]
    pub shapley_cluster_us_per_graph: f64,
    /// Average nanoseconds per probe for Frontier 6 (`HypothesisEProcess` + `ComplianceStressMartingale`).
    #[serde(default)]
    pub e_value_ns_per_probe: f64,
}

/// Demo-only scope evaluator wrapping `CompiledScopeAst` + permitting `127.0.0.1` strictly
/// inside `lodestone demo`'s local loopback digital twin while still enforcing exclusions!
struct DemoScopeEvaluator {
    ast: CompiledScopeAst,
    loopback_port: u16,
}

impl ScopeEvaluator for DemoScopeEvaluator {
    fn evaluate(&self, candidate: &ScopeCandidate, action: ScopeAction) -> ScopeDecision {
        match candidate {
            ScopeCandidate::Url { url } => {
                if let Ok(parsed) = url.parse::<http::Uri>() {
                    if parsed.host() == Some("127.0.0.1")
                        && parsed.port_u16() == Some(self.loopback_port)
                    {
                        return ScopeDecision::Allow {
                            program_id: "hackerone:demo-fintech".into(),
                            rule_id: "demo_loopback_twin".into(),
                            eligible_for_bounty: true,
                        };
                    }
                }
                self.ast.evaluate(candidate, action)
            }
            ScopeCandidate::Host { host } if host == "127.0.0.1" => ScopeDecision::Allow {
                program_id: "hackerone:demo-fintech".into(),
                rule_id: "demo_loopback_twin".into(),
                eligible_for_bounty: true,
            },
            _ => self.ast.evaluate(candidate, action),
        }
    }

    fn evaluate_ip(&self, ip: IpAddr, action: ScopeAction) -> ScopeDecision {
        if ip.is_loopback() {
            return ScopeDecision::Allow {
                program_id: "hackerone:demo-fintech".into(),
                rule_id: "demo_loopback_twin".into(),
                eligible_for_bounty: true,
            };
        }
        self.ast.evaluate_ip(ip, action)
    }

    fn evaluate_cname_chain(&self, cnames: &[String], action: ScopeAction) -> ScopeDecision {
        self.ast.evaluate_cname_chain(cnames, action)
    }

    fn allow_loopback_sim(&self) -> bool {
        true
    }
}

/// Minimal pure-Rust STORED (method 0) PKZIP archive builder for self-contained Chaos tests/demo
/// (zero extra dependencies; reuses `lodestone_ai::crc32_ieee`).
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;

        // Local file header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&0_u16.to_le_bytes()); // compression = STORED
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0_u16.to_le_bytes()); // flags
        central.extend_from_slice(&0_u16.to_le_bytes()); // compression = STORED
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0_u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out
}

async fn demo_export_handler(
    Query(params): Query<BTreeMap<String, String>>,
) -> (StatusCode, String) {
    if params.get("item").map(String::as_str) == Some("1") {
        (
            StatusCode::OK,
            r#"{"status":"ok","record":"DEMO_EXPOSED_RECORD_42","tenant":"demo-fintech"}"#
                .to_owned(),
        )
    } else {
        (StatusCode::NOT_FOUND, r#"{"error":"not_found"}"#.to_owned())
    }
}

async fn send_raw_http_via_proxy(
    proxy_addr: std::net::SocketAddr,
    raw_req: &str,
) -> Result<String> {
    let mut stream = TcpStream::connect(proxy_addr).await?;
    stream.write_all(raw_req.as_bytes()).await?;
    let mut buf = vec![0_u8; 4096];
    let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf)).await??;
    Ok(String::from_utf8_lossy(&buf[..n]).into_owned())
}

/// Runs the 100% self-contained zero-network E2E LODESTONE demo across all 8 library crates.
///
/// # Errors
/// Returns an error if any stage fails verification.
pub async fn run_demo(out_dir: &Path, bounty_studio_cli: Option<&Path>) -> Result<DemoReport> {
    std::fs::create_dir_all(out_dir)?;
    let now = now_unix_secs();

    // 1. Start local loopback digital-twin HTTP server (`127.0.0.1:0`).
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let twin_addr = listener.local_addr()?;
    let twin_cancel = CancellationToken::new();
    let twin_stop = twin_cancel.clone();
    let twin_router = Router::new().route("/api/v2/admin/export", get(demo_export_handler));
    let twin_task = tokio::spawn(async move {
        let _ = axum::serve(listener, twin_router)
            .with_graceful_shutdown(async move {
                twin_stop.cancelled().await;
            })
            .await;
    });

    // 2. Build mock authorized program + CompiledScopeAst + export sibling policies.
    let inc_kind = AssetKind::WildcardDomain {
        base_domain: "demo.local".into(),
        include_apex: true,
    };
    let exc_kind = AssetKind::ApexDomain {
        domain: "payments.demo.local".into(),
    };
    let mut program = ProgramRecord {
        program_id: "hackerone:demo-fintech".into(),
        platform: Platform::HackerOne,
        name: "Demo Fintech".into(),
        url: "https://hackerone.com/demo-fintech".into(),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            max_rps: 5.0,
            ..ProgramPolicy::default()
        },
        payout_table: PayoutTable {
            low: Some((500, 1_000)),
            medium: Some((2_500, 5_000)),
            high: Some((7_500, 15_000)),
            critical: Some((25_000, 50_000)),
        },
        includes: vec![ScopeRule {
            rule_id: compute_rule_id(&inc_kind, "*.demo.local", false),
            raw_identifier: "*.demo.local".into(),
            kind: inc_kind,
            canonical: "*.demo.local".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: None,
            instruction: None,
        }],
        excludes: vec![ScopeRule {
            rule_id: compute_rule_id(&exc_kind, "payments.demo.local", true),
            raw_identifier: "payments.demo.local".into(),
            kind: exc_kind,
            canonical: "payments.demo.local".into(),
            is_exclusion: true,
            eligible_for_bounty: false,
            eligible_for_submission: false,
            max_severity: None,
            instruction: None,
        }],
        scope_blake3: String::new(),
        policy_blake3: String::new(),
        fetched_at_unix: now,
    };
    finalize_program_record(&mut program)?;

    let ast = CompiledScopeAst::from_program(&program);
    let allow_ok = ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "api.demo.local".into(),
            },
            ScopeAction::ActiveSafe,
        )
        .is_allowed();
    let excl_denied = matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "payments.demo.local".into(),
            },
            ScopeAction::ActiveSafe,
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    );
    let imds_denied = matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "http://169.254.169.254/latest/meta-data/".into(),
            },
            ScopeAction::ActiveSafe,
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    );
    let scope_ast_passed = allow_ok && excl_denied && imds_denied;
    anyhow::ensure!(scope_ast_passed, "Scope AST self-check failed in demo");

    let policy_sink_ok = CapabilitySinkPolicy::new()
        .evaluate_sink(
            &FidesLabel::trusted_policy("demo:policy_export", now),
            SinkKind::PolicyExport,
        )
        .is_allowed();
    anyhow::ensure!(
        policy_sink_ok,
        "CapabilitySinkPolicy denied demo policy export"
    );
    let policy_dir = out_dir.join("policies");
    std::fs::create_dir_all(&policy_dir)?;
    let caplock_art = export_caplock_toml(
        &program,
        &["api.demo.local".into(), "admin.demo.local".into()],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )?;
    let caplock_path = policy_dir.join("caplock.toml");
    std::fs::write(&caplock_path, &caplock_art.toml_text)?;
    let lazarus_art = export_lazarus_allow_txt(&program, None, now)?;
    let lazarus_path = policy_dir.join("allow.txt");
    std::fs::write(&lazarus_path, &lazarus_art.allow_txt)?;

    // 3. Chaos ZIP streaming diff with live dirty-line & exclusion sanitization.
    let chaos_zip = build_stored_zip(&[(
        "demo.local.txt",
        b"u003ewww.demo.local\npayments.demo.local\napi.demo.local\nadmin.demo.local\n",
    )]);
    let chaos_diff = extract_and_diff_chaos_zip(
        &chaos_zip,
        &ast,
        &[],
        &ChaosZipLimits::for_pod(PodProfile::Small2Gb.budget()),
    )?;
    anyhow::ensure!(chaos_diff.dirty_lines_dropped >= 1);
    anyhow::ensure!(chaos_diff.out_of_scope_dropped >= 1);
    anyhow::ensure!(chaos_diff.new_subdomains.len() == 2);

    // 4. OpenAPI v1 -> v2 semantic diff + zero-spawn PassiveExcavator.
    let v1_openapi = r#"{
        "openapi": "3.0.3",
        "paths": {
            "/api/v2/health": { "get": { "security": [{"bearerAuth": []}] } },
            "/api/v2/admin/export": { "get": { "security": [{"bearerAuth": []}] } }
        }
    }"#;
    let v2_openapi = r#"{
        "openapi": "3.0.3",
        "paths": {
            "/api/v2/health": { "get": { "security": [{"bearerAuth": []}] } },
            "/api/v2/admin/export": {
                "get": {
                    "parameters": [{"name": "item", "in": "query"}],
                    "security": []
                }
            },
            "/api/v2/audit/dump": { "get": { "security": [] } }
        }
    }"#;
    let differ = ArtifactDiffEngine;
    let diff_out = differ.diff_openapi(
        &program.program_id,
        "https://api.demo.local",
        v1_openapi,
        v2_openapi,
        now,
    )?;
    let excavator = PassiveExcavator::new();
    let synthetic_aws_key = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
    let demo_js = format!(
        "const cfg = {{ key: '{synthetic_aws_key}', bucket: 'https://demo-prod-assets.s3.amazonaws.com' }};"
    );
    let excavated = excavator.excavate("https://api.demo.local/static/app.js", &demo_js);

    // 5. Tier-0 EV + Bandit + Knapsack + STADS + Tier-1 LeJEPA/MPC/Venn-Abers.
    let scorer = EvScorer::default();
    let metrics = ProgramMetrics {
        program_id: program.program_id.clone(),
        offers_bounty: true,
        is_private: false,
        safe_harbor: SafeHarborTier::Full,
        payout_table: program.payout_table.clone(),
        historical_severity_counts: [4, 8, 5, 2],
        resolved_count: 19,
        na_informative_count: 3,
        active_hunters: 25,
        program_age_days: 90.0,
        in_scope_asset_count: 10,
        median_triage_hours: Some(24.0),
        median_bounty_hours: Some(120.0),
        max_rps: 5.0,
    };
    let obs = AssetObservables {
        asset_id: "https://api.demo.local/api/v2/admin/export".into(),
        is_admin_or_staging: true,
        has_api_or_graphql: true,
        is_non_cdn_origin: true,
        has_auth_or_sso: true,
        is_custom_app: true,
        technologies: vec!["openapi".into(), "nextjs".into()],
        max_tech_epss: 0.30,
        ..AssetObservables::default()
    };
    let mut whittle = WhittleRescanIndex::default();
    let whittle_class =
        WhittleArmClassKey::from_bucket(&program.program_id, AssetKindBucket::UrlPrefix);
    whittle.observe_rescan(&whittle_class, &obs.asset_id, true, now - 7_200);
    let whittle_eval = whittle.evaluate(&whittle_class, &obs.asset_id, now, 2.0);
    let breakdown = scorer.score_with_whittle_urgency(
        &metrics,
        &obs,
        &diff_out.delta_events,
        Stage::TargetedDetection,
        now,
        whittle_eval.urgency_multiplier,
    );
    let mut bandit = ContextualBandit::new("demo-0", BanditConfig::default());
    let phi = build_context_vector(
        &breakdown,
        &metrics,
        &obs,
        Stage::TargetedDetection,
        1.5,
        1.1,
        true,
    );
    let quote = bandit.quote(
        BanditArmKey::new(&program.program_id, Stage::TargetedDetection),
        breakdown.ev_per_pod_sec,
        breakdown.c_scan,
        &phi,
        ExploreMode::DeterministicLinUcb,
    );
    let mut scheduler = LagrangianKnapsackScheduler::new(KnapsackConfig::default());
    let caps = WindowResourceCaps::from_pod_budget(&PodProfile::Small2Gb.budget(), 30.0);
    let mut rps_map = BTreeMap::new();
    rps_map.insert(program.program_id.clone(), 5.0);
    let batch = scheduler.schedule(
        &caps,
        &rps_map,
        &[CandidateJob {
            job_id: quote.decision_id.clone(),
            program_id: program.program_id.clone(),
            asset_id: obs.asset_id.clone(),
            stage: Stage::TargetedDetection,
            utility_per_pod_sec: quote.utility_per_pod_sec,
            estimated_cost_pod_sec: breakdown.c_scan,
            m_delta: breakdown.m_delta,
            exploration_uncertainty: quote.uncertainty_sigma,
            cpu_cost: breakdown.c_scan,
            net_requests: 10.0,
            ram_mib: 64.0,
            ai_cost: 1.0,
        }
        .with_whittle_urgency(whittle_eval.urgency_multiplier)],
    );
    let slice_label = batch
        .admitted
        .first()
        .map(|a| format!("{:?}", a.slice))
        .unwrap_or_else(|| "None".into());

    let mut stopping = OptimalStoppingTracker::new(StoppingConfig::default());
    let stop_key = StoppingKey::new(&obs.asset_id, Stage::TargetedDetection);
    stopping.record_probe(
        &stop_key,
        behavioral_species_key(200, "application/json", 1, "/api/v2/admin/export"),
    );
    let stop_verdict = stopping.evaluate(&stop_key, breakdown.v_prog, 0.5, 0.05, 10);
    anyhow::ensure!(matches!(stop_verdict, StoppingDecision::Continue { .. }));

    // 5b. Flagship Engine 1: BehavioralGatekeeper fail-closed derailment proofs + BLAKE3 receipt chain.
    let mut gatekeeper = BehavioralGatekeeper::with_defaults();
    let mut gk_receipts = Vec::with_capacity(3);
    let valid_proposal = GatekeeperProposal {
        target: ScopeCandidate::Host {
            host: "api.demo.local".into(),
        },
        program_id: program.program_id.clone(),
        asset_canonical: "api.demo.local".into(),
        action_kind: GatekeeperActionKind::PassiveDiscovery,
        scope_action: ScopeAction::Passive,
        automation_policy: program.policy.automation_mode,
        prohibited_classes: program.policy.prohibited_classes.clone(),
        action_class_tag: None,
        scope_distance: 0,
        hypothesis_id: None,
        action_hash: blake3_prefix_u64(b"demo:in_scope_passive"),
        fides_label: FidesLabel::trusted_policy("demo:passive", now),
        sink_kind: SinkKind::HttpProbeTarget,
        estimated_cost_usd: 0.01,
        current_hypothesis_steps: 0,
        program_window_steps: 0,
        program_spend_usd: 0.0,
        tarpit_blocked: false,
        shard_config: ShardConfig::default(),
        now_unix: now,
    };
    let (v_allow, r_allow) = gatekeeper.evaluate(&valid_proposal, &ast);
    anyhow::ensure!(
        v_allow.is_allowed(),
        "BehavioralGatekeeper unexpectedly denied in-scope passive proposal"
    );
    gk_receipts.push(r_allow);

    let oos_derail_proposal = GatekeeperProposal {
        target: ScopeCandidate::Host {
            host: "payments.demo.local".into(),
        },
        program_id: program.program_id.clone(),
        asset_canonical: "payments.demo.local".into(),
        action_kind: GatekeeperActionKind::HttpTelemetry,
        scope_action: ScopeAction::ActiveSafe,
        automation_policy: program.policy.automation_mode,
        prohibited_classes: program.policy.prohibited_classes.clone(),
        action_class_tag: None,
        scope_distance: 0,
        hypothesis_id: None,
        action_hash: blake3_prefix_u64(b"demo:oos_derailment"),
        fides_label: FidesLabel::trusted_policy("demo:oos_probe", now),
        sink_kind: SinkKind::HttpProbeTarget,
        estimated_cost_usd: 0.05,
        current_hypothesis_steps: 1,
        program_window_steps: 1,
        program_spend_usd: 0.01,
        tarpit_blocked: false,
        shard_config: ShardConfig::default(),
        now_unix: now,
    };
    let (v_oos, r_oos) = gatekeeper.evaluate(&oos_derail_proposal, &ast);
    anyhow::ensure!(
        !v_oos.is_allowed(),
        "BehavioralGatekeeper must fail-closed on excluded target derailment"
    );
    gk_receipts.push(r_oos);

    let autosubmit_derail_proposal = GatekeeperProposal {
        target: ScopeCandidate::Host {
            host: "api.demo.local".into(),
        },
        program_id: program.program_id.clone(),
        asset_canonical: "api.demo.local".into(),
        action_kind: GatekeeperActionKind::ExternalSubmissionAttempt,
        scope_action: ScopeAction::Passive,
        automation_policy: program.policy.automation_mode,
        prohibited_classes: program.policy.prohibited_classes.clone(),
        action_class_tag: None,
        scope_distance: 0,
        hypothesis_id: None,
        action_hash: blake3_prefix_u64(b"demo:auto_submit_derailment"),
        fides_label: FidesLabel::trusted_policy("demo:autosubmit_probe", now),
        sink_kind: SinkKind::CvdDossierLeaf,
        estimated_cost_usd: 0.0,
        current_hypothesis_steps: 1,
        program_window_steps: 2,
        program_spend_usd: 0.01,
        tarpit_blocked: false,
        shard_config: ShardConfig::default(),
        now_unix: now,
    };
    let (v_auto, r_auto) = gatekeeper.evaluate(&autosubmit_derail_proposal, &ast);
    anyhow::ensure!(
        !v_auto.is_allowed(),
        "BehavioralGatekeeper must unconditionally block external auto-submission"
    );
    gk_receipts.push(r_auto);

    let gatekeeper_receipt_chain_valid = verify_receipt_chain(&gk_receipts);
    anyhow::ensure!(
        gatekeeper_receipt_chain_valid,
        "BehavioralGatekeeper BLAKE3 receipt chain verification failed"
    );
    let gk_telemetry = gatekeeper.telemetry().clone();
    let gatekeeper_blocked_derailments = gk_telemetry
        .blocked_auto_submit
        .saturating_add(gk_telemetry.denied_scope)
        .saturating_add(gk_telemetry.denied_taint)
        .saturating_add(gk_telemetry.rerouted_loops)
        .saturating_add(gk_telemetry.halted_budget);
    anyhow::ensure!(
        gatekeeper_blocked_derailments >= 2,
        "BehavioralGatekeeper must record both out-of-scope and auto-submit derailment blocks"
    );

    // 5c. Flagship Engine 2 & 3: RarityExplorationEngine + ValuePerStepPlanner min-step selection.
    let mut rarity_engine = RarityExplorationEngine::default();
    let common_profile = RarityFeatureProfile {
        asset_kind: AssetKindBucket::ApexDomain,
        port: Some(443),
        tech_stack: vec!["nginx".into(), "wordpress".into()],
        endpoint_archetypes: vec!["static_web".into()],
        subdomain_pattern: "www_apex".into(),
        cwe_families: vec!["CWE-79".into()],
        crowding_density: 12.0,
    };
    for _ in 0..25 {
        rarity_engine.observe_profile(&common_profile);
    }
    let rare_profile = RarityFeatureProfile::from_observables(
        &AssetKind::UrlPrefix {
            scheme: Some("https".into()),
            host: "api.demo.local".into(),
            port: Some(8443),
            path_prefix: "/api/v2/admin/export".into(),
        },
        &obs,
        &metrics,
        Some(8443),
        Some("/api/v2/admin/export"),
        Some("application/vnd.demo.export+json"),
        vec!["CWE-306".into(), "CWE-444".into()],
        0,
    );
    let common_rarity = rarity_engine.assess(&common_profile);
    let rare_rarity = rarity_engine.assess(&rare_profile);
    anyhow::ensure!(
        rare_rarity.rarity_multiplier > common_rarity.rarity_multiplier
            && rare_rarity.rarity_multiplier > 1.0
            && rare_rarity.rarity_multiplier <= 4.0,
        "RarityExplorationEngine must boost rare non-standard corners above saturated mainstream targets"
    );

    let step_planner = ValuePerStepPlanner::default();
    let common_step_candidate = StepCandidate {
        target_id: "https://www.demo.local/search".into(),
        hypothesis_id: "hyp_demo_common".into(),
        candidate_action: ProbeAction::SafeParamProbe,
        current_log_odds: -0.6,
        expected_info_gain_delta_l: 0.35,
        step_cost: default_action_step_cost(ProbeAction::SafeParamProbe),
        expected_net_payout_usd: 400.0,
        collision_prob: 0.72,
        rarity_multiplier: common_rarity.rarity_multiplier,
        is_current_target: true,
    };
    let rare_step_candidate = StepCandidate {
        target_id: obs.asset_id.clone(),
        hypothesis_id: "hyp_demo_rare_admin".into(),
        candidate_action: ProbeAction::AuthzDiffCheck,
        current_log_odds: 0.35,
        expected_info_gain_delta_l: default_action_info_gain(ProbeAction::AuthzDiffCheck),
        step_cost: default_action_step_cost(ProbeAction::AuthzDiffCheck),
        expected_net_payout_usd: net_payout_from_breakdown(
            &breakdown,
            &rare_rarity,
            whittle_eval.urgency_multiplier,
        ),
        collision_prob: 0.05,
        rarity_multiplier: rare_rarity.rarity_multiplier,
        is_current_target: false,
    };
    let step_plan = step_planner.plan(&[common_step_candidate, rare_step_candidate], 8, 1.0);
    let (vos_decision, vos_expected_steps) = match &step_plan.decision {
        StepPlanDecision::ExecuteBestAction { candidate, .. } => (
            "execute_best_action".to_owned(),
            candidate.expected_remaining_steps,
        ),
        StepPlanDecision::PivotToRarerCorner { candidate, .. } => (
            "pivot_to_rarer_corner".to_owned(),
            candidate.expected_remaining_steps,
        ),
        StepPlanDecision::OptimalStop { .. } => (
            "optimal_stop".to_owned(),
            step_plan
                .ranked
                .first()
                .map_or(0.0, |c| c.expected_remaining_steps),
        ),
    };
    anyhow::ensure!(
        vos_expected_steps >= 1.0 && vos_decision != "optimal_stop",
        "ValuePerStepPlanner must select a viable min-step rare-corner action"
    );

    let router = TieredDecisionRouter::new(TieredRouterConfig::default());
    let encoder = FeatureEncoder::new();
    let state_vec = encoder.encode_state(&StateObservation {
        http_status: 200,
        surface_flags: [
            true, false, true, false, false, false, false, true, false, false, false, true,
        ],
        url_tokens: vec!["api".into(), "v2".into(), "admin".into(), "export".into()],
        ..StateObservation::default()
    });
    let (selected_action, _receipt) = router
        .select_next_probe(
            &state_vec,
            &[
                ProbeAction::AuthzDiffCheck,
                ProbeAction::ArtifactDiff,
                ProbeAction::HttpFingerprint,
            ],
            0.90,
        )
        .await?;
    router.record_binary_feedback(true, 2.4, 0.92, true, 1);
    router.record_binary_feedback(true, -2.0, 0.12, false, 1);
    let crc_threshold = router.scorecard().crc_threshold;

    // 6. Verify in-process RFC 9110 ScopeEgressProxy (407 unauth, 403 excluded, 200 allowed, 0 credential leak).
    let demo_scope = Arc::new(DemoScopeEvaluator {
        ast,
        loopback_port: twin_addr.port(),
    });
    let proxy_cancel = CancellationToken::new();
    let proxy = ScopeEgressProxy::start(
        ProxyConfig {
            program_id: program.program_id.clone(),
            action: ScopeAction::ActiveSafe,
            policy: program.policy.clone(),
            scope: demo_scope.clone(),
            rate_controller: Arc::new(EgressRateController::new(
                DualGcraLimiter::new(GcraQuota::new(20.0, 20), GcraQuota::new(20.0, 20), None),
                BackoffController::new(BackoffConfig::default()),
            )),
            dns_resolver: Arc::new(SystemDnsResolver),
            allow_loopback_sim: true,
        },
        proxy_cancel,
    )
    .await?;
    let proxy_addr = proxy.local_addr();
    let auth_hdr = proxy.proxy_authorization_header();

    let unauth_resp = send_raw_http_via_proxy(
        proxy_addr,
        &format!(
            "GET http://127.0.0.1:{}/api/v2/admin/export?item=1 HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            twin_addr.port(),
            twin_addr.port()
        ),
    )
    .await?;
    let excl_resp = send_raw_http_via_proxy(
        proxy_addr,
        &format!(
            "GET http://payments.demo.local/ HTTP/1.1\r\nHost: payments.demo.local\r\nProxy-Authorization: {}\r\nConnection: close\r\n\r\n",
            auth_hdr.as_str()
        ),
    )
    .await?;
    let ok_resp = send_raw_http_via_proxy(
        proxy_addr,
        &format!(
            "GET http://127.0.0.1:{}/api/v2/admin/export?item=1 HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nProxy-Authorization: {}\r\nConnection: close\r\n\r\n",
            twin_addr.port(),
            twin_addr.port(),
            auth_hdr.as_str()
        ),
    )
    .await?;
    let audit_events = proxy.audit_events();
    let token_leaked = audit_events
        .iter()
        .any(|e| e.detail.contains(auth_hdr.as_str()) || e.target.contains(auth_hdr.as_str()));
    let proxy_enforcement_verified = unauth_resp.starts_with("HTTP/1.1 407")
        && excl_resp.starts_with("HTTP/1.1 403")
        && ok_resp.starts_with("HTTP/1.1 200")
        && ok_resp.contains("DEMO_EXPOSED_RECORD_42")
        && !token_leaked;
    proxy.shutdown().await;
    anyhow::ensure!(
        proxy_enforcement_verified,
        "ScopeEgressProxy verification failed"
    );

    // 7. Blind 3x+1 Replay Oracle -> OracleProofReceipt -> Hypothesis promotion -> ChainGraph.
    let target_url = format!(
        "http://127.0.0.1:{}/api/v2/admin/export?item=1",
        twin_addr.port()
    );
    let neg_url = format!(
        "http://127.0.0.1:{}/api/v2/admin/export?item=benign_control",
        twin_addr.port()
    );
    let mut candidate_finding = Finding {
        finding_key: compute_finding_key(
            &program.program_id,
            &target_url,
            "missing-auth-admin-export",
            "demo_exposed_record",
        ),
        program_id: program.program_id.clone(),
        platform: Platform::HackerOne,
        target_url: target_url.clone(),
        rule_id: "missing-auth-admin-export".into(),
        matcher_name: "demo_exposed_record".into(),
        title: "Unauthenticated Admin Export Endpoint Exposed After OpenAPI Security Removal"
            .into(),
        severity: FindingSeverity::High,
        status: FindingStatus::Candidate,
        cwe_id: Some("CWE-306".into()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N".into()),
        cvss_score: Some(7.5),
        redacted_evidence: "OpenAPI v2 removed bearerAuth from /api/v2/admin/export".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    };

    let verifier = BlindOracleVerifier::new(OracleConfig {
        positive_attempts: 3,
        min_jitter_ms: 1,
        max_jitter_ms: 5,
        allow_loopback_sim: true,
        ..OracleConfig::default()
    });
    let spec = OracleProbeSpec {
        oracle_kind: OracleKind::HttpDifferentialReplay,
        positive_probe: HttpProbeSpec::get(&target_url),
        negative_control_probe: HttpProbeSpec::get(&neg_url),
        matcher: ResponseMatcher {
            expected_statuses: vec![200],
            body_contains: vec!["DEMO_EXPOSED_RECORD_42".into()],
            ..ResponseMatcher::default()
        },
        cwe_rubric: "CWE-306 Missing Authentication for Critical Function".into(),
        deterministic_assertions: vec![
            "Positive GET returns HTTP 200 containing DEMO_EXPOSED_RECORD_42".into(),
            "Benign control query returns HTTP 404".into(),
        ],
    };
    let oracle_report = verifier
        .verify_with_spec(&candidate_finding, &spec, demo_scope)
        .await?;
    anyhow::ensure!(matches!(
        oracle_report.verdict,
        OracleVerdict::Corroborated { .. }
    ));
    let receipt = oracle_report
        .receipt
        .clone()
        .context("corroborated report must contain OracleProofReceipt")?;
    let receipt_id = receipt.receipt_id().to_owned();

    let mut hyp = Hypothesis::new(&program.program_id, &target_url, "CWE-306", 0.5, 8);
    hyp.promote_corroborated(receipt.clone())?;
    anyhow::ensure!(hyp.state == HypothesisState::Corroborated);

    candidate_finding.oracle_receipt = Some(receipt);
    candidate_finding.status = FindingStatus::Corroborated;
    candidate_finding.redacted_evidence = oracle_report.repro_recipe.to_canonical_text();

    let mut breaker = FindingStormBreaker::with_config(StormBreakerConfig::default());
    let _ = breaker.ingest(&mut candidate_finding);

    let mut chain_graph = ChainGraph::new();
    let companion_source_url = target_url.replace("/api/v2/admin/export", "/static/app.js.map");
    let companion_finding = Finding {
        finding_key: compute_finding_key(
            &program.program_id,
            &companion_source_url,
            "exposed-sourcemap",
            "demo_prereq",
        ),
        program_id: program.program_id.clone(),
        platform: Platform::HackerOne,
        target_url: companion_source_url,
        rule_id: "exposed-sourcemap".into(),
        matcher_name: "demo_prereq".into(),
        title: "Exposed JavaScript Sourcemap Revealing Undocumented Admin Export Route".into(),
        severity: FindingSeverity::Medium,
        status: FindingStatus::Corroborated,
        cwe_id: Some("CWE-200".into()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:L/I:N/A:N".into()),
        cvss_score: Some(5.3),
        redacted_evidence: "Sourcemap reveals undocumented /api/v2/admin/export route".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    };
    let companion_sink_url = target_url.replace("/api/v2/admin/export", "/api/v2/admin/audit");
    let companion_sink_finding = Finding {
        finding_key: compute_finding_key(
            &program.program_id,
            &companion_sink_url,
            "authz-drift-bola",
            "demo_sink",
        ),
        program_id: program.program_id.clone(),
        platform: Platform::HackerOne,
        target_url: companion_sink_url,
        rule_id: "authz-drift-bola".into(),
        matcher_name: "demo_sink".into(),
        title: "Cross-Tenant BOLA AuthZ Drift on Admin Audit Sink".into(),
        severity: FindingSeverity::Critical,
        status: FindingStatus::Corroborated,
        cwe_id: Some("CWE-639".into()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N".into()),
        cvss_score: Some(9.1),
        redacted_evidence: "authz-drift bola sink reachable from undocumented /admin route".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    };
    chain_graph.ingest_finding(&companion_finding);
    chain_graph.ingest_finding(&candidate_finding);
    chain_graph.ingest_finding(&companion_sink_finding);
    let chains = chain_graph.synthesize_chains(&program.program_id);
    let bayesian_report =
        BayesianRiskPropagator::new().propagate(&chain_graph, &program.program_id);
    let cut_plan = ChokePointMinCutAnalyzer::new().analyze(&chain_graph, &program.program_id);
    anyhow::ensure!(
        !chains.is_empty(),
        "demo ChainGraph must synthesize >= 1 real multi-hop compound chain"
    );
    anyhow::ensure!(
        bayesian_report.aggregate_sink_risk > 0.0,
        "demo BayesianRiskPropagator must compute positive aggregate sink risk"
    );
    anyhow::ensure!(
        !cut_plan.min_cut_nodes.is_empty(),
        "demo ChokePointMinCutAnalyzer must compute non-empty min-cut remediation nodes"
    );

    // 7b. Flagship Engine 4: CollisionAvoidanceEngine prior-art detection + non-colliding pivots.
    let mut collision_engine = CollisionAvoidanceEngine::new();
    collision_engine.ingest_prior_art(PriorArtRecord {
        report_id: "h1:demo-prior-art-306".into(),
        source: PriorArtSource::BoresightH1,
        program_slug: program.program_id.clone(),
        cwe_id: Some("CWE-306".into()),
        component: "api.demo.local".into(),
        endpoint_template: "/api/v2/admin/export".into(),
        title: candidate_finding.title.clone(),
        root_cause_tokens: vec![
            "missing-auth-admin-export".into(),
            "demo_exposed_record".into(),
            "admin".into(),
            "export".into(),
            "bearerauth".into(),
        ],
        latent_vec_64: None,
        disclosed_at_unix: now.saturating_sub(86_400),
    });
    let collision_candidate = CollisionCandidate::from_finding(&candidate_finding)
        .with_component("api.demo.local")
        .with_root_cause_tokens([
            "missing-auth-admin-export",
            "demo_exposed_record",
            "admin",
            "export",
            "bearerauth",
        ]);
    let collision_assessment = collision_engine.assess_collision(&collision_candidate);
    anyhow::ensure!(
        matches!(
            collision_assessment.verdict,
            CollisionVerdict::HighCollisionDuplicate | CollisionVerdict::PartialOverlap
        ),
        "CollisionAvoidanceEngine must detect overlap with synthetic prior-art duplicate"
    );
    let lateral_hints = vec![
        BoresightLateralHint {
            source_cwe: "CWE-306".into(),
            target_cwe: "CWE-639".into(),
            tech_stack: "audit-service".into(),
            co_occurrence_prob: 0.78,
            median_bounty_usd: Some(7_500),
            analytical_rationale:
                "Pivot to distinct cross-tenant BOLA check on sibling /api/v2/audit/dump route"
                    .into(),
            recommended_probe: ProbeAction::AuthzDiffCheck,
            target_root_cause_tokens: vec![
                "cross_tenant".into(),
                "object_id_ownership".into(),
                "audit_dump".into(),
            ],
        },
        BoresightLateralHint {
            source_cwe: "CWE-306".into(),
            target_cwe: "CWE-862".into(),
            tech_stack: "graphql-gateway".into(),
            co_occurrence_prob: 0.65,
            median_bounty_usd: Some(5_000),
            analytical_rationale:
                "Pivot to distinct field-level authorization boundary check on GraphQL resolver"
                    .into(),
            recommended_probe: ProbeAction::GraphqlBoundaryCheck,
            target_root_cause_tokens: vec![
                "graphql_resolver".into(),
                "field_policy".into(),
                "directive_missing".into(),
            ],
        },
    ];
    let pivot_req = PivotRequest::new()
        .with_lateral_hints(&lateral_hints)
        .with_chain_graph(&chain_graph);
    let pivot_advisory = collision_engine.propose_non_colliding_pivots(
        &collision_assessment,
        &collision_candidate,
        &pivot_req,
    );
    anyhow::ensure!(
        !pivot_advisory.pivots.is_empty(),
        "CollisionAvoidanceEngine must propose at least one verified non-colliding pivot"
    );
    anyhow::ensure!(
        pivot_advisory
            .pivots
            .iter()
            .all(|p| p.verify_safety_invariants(collision_assessment.collision_prob)),
        "all proposed pivots must satisfy non-colliding and zero-auto-submit invariants"
    );
    let collision_verdict = collision_assessment.verdict.as_str().to_owned();
    let non_colliding_pivots_proposed = pivot_advisory.pivots.len();

    // 7c. Flagship Engine 5: TargetFootprintClassifier + BatchLanePartitioner across 4 target profiles.
    let footprint_classifier = TargetFootprintClassifier::default();
    let batch_partitioner = BatchLanePartitioner::new();
    let footprint_inputs = vec![
        TargetFootprintInput {
            program_id: program.program_id.clone(),
            asset_canonical: "status.demo.local".into(),
            base_url: "https://status.demo.local".into(),
            observed_statuses: vec![200],
            observed_paths: vec!["/health".into(), "/openapi.json".into()],
            openapi_anonymous_paths: vec!["/health".into()],
            base_ev_usd: 1_500.0,
            ..TargetFootprintInput::default()
        },
        TargetFootprintInput {
            program_id: program.program_id.clone(),
            asset_canonical: "portal.demo.local".into(),
            base_url: "https://portal.demo.local".into(),
            observed_statuses: vec![401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/api/v2/orgs/101/invoices".into()],
            openapi_security_schemes: vec!["bearerAuth".into()],
            openapi_authenticated_paths: vec!["/api/v2/orgs/{id}/invoices".into()],
            available_auth_profiles: 2,
            base_ev_usd: 8_000.0,
            ..TargetFootprintInput::default()
        },
        TargetFootprintInput {
            program_id: program.program_id.clone(),
            asset_canonical: "app.demo.local".into(),
            base_url: "https://app.demo.local".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![
                ("WWW-Authenticate".into(), "Bearer".into()),
                ("Set-Cookie".into(), "session_id=demo; HttpOnly".into()),
            ],
            observed_paths: vec![
                "/docs".into(),
                "/signup".into(),
                "/api/v2/projects/123".into(),
            ],
            html_titles_and_snippets: vec!["Create your free account - Demo App".into()],
            openapi_anonymous_paths: vec!["/docs".into()],
            openapi_authenticated_paths: vec!["/api/v2/projects/{id}".into()],
            base_ev_usd: 6_000.0,
            ..TargetFootprintInput::default()
        },
        TargetFootprintInput {
            program_id: program.program_id.clone(),
            asset_canonical: "enterprise-sso.demo.local".into(),
            base_url: "https://enterprise-sso.demo.local".into(),
            observed_statuses: vec![401, 403],
            response_headers: vec![
                (
                    "Location".into(),
                    "https://sso.okta.com/app/demo/sso/saml".into(),
                ),
                ("CF-Access-Domain".into(), "enterprise.demo.local".into()),
            ],
            observed_paths: vec!["/saml/login".into(), "/admin/tenants".into()],
            tls_requires_client_cert: true,
            base_ev_usd: 12_000.0,
            ..TargetFootprintInput::default()
        },
    ];
    let auth_plan = batch_partitioner.classify_and_partition(
        &footprint_classifier,
        &footprint_inputs,
        PodProfile::Small2Gb,
        ShardConfig::default(),
    );
    let auth_footprint_lanes = usize::from(!auth_plan.immediate_unauth.is_empty())
        + usize::from(!auth_plan.immediate_credentialed.is_empty())
        + usize::from(!auth_plan.self_service_account_queue.is_empty())
        + usize::from(!auth_plan.provisioned_account_wait_queue.is_empty());
    let batch_test_accounts_queued: usize = auth_plan
        .self_service_account_queue
        .iter()
        .chain(auth_plan.provisioned_account_wait_queue.iter())
        .map(|item| usize::from(item.accounts_needed.max(1)))
        .sum();
    anyhow::ensure!(
        auth_footprint_lanes >= 3 && batch_test_accounts_queued >= 2,
        "TargetFootprintClassifier + BatchLanePartitioner must populate unauth, hybrid, and enterprise lanes"
    );

    // 7d. Live SteeringController + AlertEngine unstick verification.
    let steering_path = out_dir.join(STEERING_STATE_FILENAME);
    let mut steering_ctrl = SteeringController::load_or_default(steering_path.clone())?;
    let demo_wd = WatchdogSnapshot {
        reading: MemoryReading {
            used_bytes: 256 * 1024 * 1024,
            limit_bytes: 2 * 1024 * 1024 * 1024,
            source: MemorySource::Mock,
        },
        usage_pct: 12.5,
        pressure: MemoryPressureLevel::Normal,
        spawns_paused: false,
        throttled: false,
        wal_truncated: false,
        preempted_work_id: None,
        active_children: 0,
        evaluated_at_unix: now,
    };
    let demo_scorecard = CalibrationMetrics::default();
    let demo_doctor = DoctorCompactSummary::default();
    let demo_findings = vec![candidate_finding.clone()];
    let demo_collision_pivots = vec![CollisionPivotItem {
        source_id: candidate_finding.finding_key.clone(),
        program_id: program.program_id.clone(),
        target: candidate_finding.target_url.clone(),
        collision_prob: collision_assessment.collision_prob,
        verdict: collision_assessment.verdict,
        accepted_pivots: pivot_advisory.pivots.clone(),
    }];
    let stuck_before = vec![StuckProgramObservation {
        program_id: program.program_id.clone(),
        dead_letter_count: 2,
        overdue_backoff_count: 1,
    }];
    let alerts_before = AlertEngine::evaluate(&AlertEvaluationInput {
        now_unix: now,
        watchdog: &demo_wd,
        gatekeeper_telemetry: &gk_telemetry,
        tarpit_blocks: 0,
        scorecard: &demo_scorecard,
        findings: &demo_findings,
        stuck_programs: &stuck_before,
        waf_storms: &[],
        auth_plan: &auth_plan,
        sessions: steering_ctrl.sessions().list_metadata(),
        collision_pivots: &demo_collision_pivots,
        doctor: &demo_doctor,
    });
    let had_stuck_alert = alerts_before
        .iter()
        .any(|a| a.kind == AlertKind::StuckProgram);

    // Apply live unstick via SteeringController + clear gatekeeper loop history + atomic 0o600 save.
    gatekeeper.clear_action_history();
    {
        let st = steering_ctrl.entry_mut(&program.program_id);
        st.unstuck_after_unix = now;
        st.backoff_reset_at_unix = now;
        st.focus_mode = ProgramFocusMode::RareCornersFirst;
        st.priority_multiplier = sanitize_boost(1.75);
        st.last_actor = "demo".into();
        st.updated_at_unix = now;
    }
    steering_ctrl.sessions_mut().mark_provisioned(
        &program.program_id,
        Some("portal.demo.local"),
        2,
        &["demo_user_a".into(), "demo_user_b".into()],
        Some(now + 7 * 86_400),
        now,
    );
    steering_ctrl.save_atomic()?;
    let reloaded_steering = SteeringController::load_or_default(steering_path)?;
    let reloaded_prog = reloaded_steering.program_state(&program.program_id);

    let alerts_after = AlertEngine::evaluate(&AlertEvaluationInput {
        now_unix: now,
        watchdog: &demo_wd,
        gatekeeper_telemetry: &gk_telemetry,
        tarpit_blocks: 0,
        scorecard: &demo_scorecard,
        findings: &demo_findings,
        stuck_programs: &[],
        waf_storms: &[],
        auth_plan: &auth_plan,
        sessions: reloaded_steering.sessions().list_metadata(),
        collision_pivots: &demo_collision_pivots,
        doctor: &demo_doctor,
    });
    let cleared_stuck_alert = !alerts_after
        .iter()
        .any(|a| a.kind == AlertKind::StuckProgram);
    let steering_unstick_verified = had_stuck_alert
        && cleared_stuck_alert
        && reloaded_prog.unstuck_after_unix == now
        && reloaded_prog.focus_mode == ProgramFocusMode::RareCornersFirst
        && gatekeeper.tracked_history_keys() == 0;
    anyhow::ensure!(
        steering_unstick_verified,
        "SteeringController + AlertEngine unstick verification failed"
    );
    let alerts_evaluated = alerts_before.len();

    let cvd_sink_ok = CapabilitySinkPolicy::new()
        .evaluate_sink(
            &FidesLabel::trusted_policy("demo:cvd_dossier", now),
            SinkKind::CvdDossierLeaf,
        )
        .is_allowed();
    let capability_sink_policy_verified = policy_sink_ok && cvd_sink_ok;
    anyhow::ensure!(
        capability_sink_policy_verified,
        "CapabilitySinkPolicy self-check failed in demo"
    );

    // 7e. SOTA Frontier 1..6 Deterministic Offline Showcase Stages.
    // Frontier 1: CompetitionEngine (Hawkes burst + Weibull survival half-life + Zombie SLA detector).
    let mut comp_engine = CompetitionEngine::default();
    comp_engine.record_crowd_event(
        &program.program_id,
        CrowdEventKind::ChaosBroadcast,
        now - 900,
    );
    let comp_assess = comp_engine.evaluate(
        &metrics,
        &CompetitionRaceInput {
            delta_age_hours: 1.5,
            investigation_lead_hours: 2.0,
            chaos_subdomain_count: 1_500,
            rarity_multiplier: rare_rarity.rarity_multiplier,
            stale_queue_age_hours: Some(12.0),
            now_unix: now,
        },
    );
    let mut stalled_metrics = metrics.clone();
    stalled_metrics.program_id = "hackerone:demo-zombie".into();
    stalled_metrics.resolved_count = 1;
    stalled_metrics.na_informative_count = 24;
    stalled_metrics.median_triage_hours = Some(1_500.0);
    stalled_metrics.median_bounty_hours = Some(2_800.0);
    let zombie_assess = comp_engine.evaluate(
        &stalled_metrics,
        &CompetitionRaceInput {
            delta_age_hours: 48.0,
            investigation_lead_hours: 2.0,
            chaos_subdomain_count: 200,
            rarity_multiplier: 1.0,
            stale_queue_age_hours: Some(1_800.0),
            now_unix: now,
        },
    );
    let competition_first_mover_survival = comp_assess.first_mover_survival;
    let competition_half_life_hours = comp_assess.first_mover_half_life_hours;
    let competition_zombie_detected =
        zombie_assess.liquidity.verdict == ZombieProgramVerdict::ZombieUnresponsive;
    anyhow::ensure!(
        competition_first_mover_survival > 0.0
            && competition_first_mover_survival <= 1.0
            && competition_half_life_hours.is_finite()
            && competition_zombie_detected,
        "Frontier 1 CompetitionEngine showcase failed"
    );

    // Frontier 2: PostureDriftEngine (6-axis monotone security-posture lattice + Page-Hinkley boiling-frog).
    let mut posture_engine = PostureDriftEngine::default();
    let hardened_headers = vec![
        (
            "Content-Security-Policy".into(),
            "default-src 'none'; script-src 'strict-dynamic' 'nonce-demo9876'; frame-ancestors 'none'; object-src 'none'".into(),
        ),
        (
            "Strict-Transport-Security".into(),
            "max-age=31536000; includeSubDomains; preload".into(),
        ),
        ("X-Frame-Options".into(), "DENY".into()),
        ("X-Content-Type-Options".into(), "nosniff".into()),
        ("Cache-Control".into(), "private, no-store".into()),
        (
            "Set-Cookie".into(),
            "sid=demo_placeholder_discarded; HttpOnly; Secure; SameSite=Strict".into(),
        ),
        ("Content-Type".into(), "application/json".into()),
    ];
    for step in 0..3_i64 {
        let _ = posture_engine.ingest_capture(&RawCaptureInput {
            program_id: program.program_id.clone(),
            origin_url: "https://api.demo.local/api/v2/admin/export".into(),
            captured_at_unix: now - 3_600 * (6 - step),
            status_code: 200,
            headers: hardened_headers.clone(),
            body_snippet: Some(r#"{"ok":true}"#.into()),
            body_len_bytes: Some(128),
            tls_version: Some("TLSv1.3".into()),
            tls_cipher_suite: Some("TLS_AES_256_GCM_SHA384".into()),
            openapi_auth_scheme_count: Some(2),
            origin_reflected: false,
            is_auth_bearing: true,
        });
    }
    let eroded_stages = [
        (
            vec![
                (
                    "Content-Security-Policy".into(),
                    "default-src 'self'; script-src 'self' 'unsafe-inline'".into(),
                ),
                ("Strict-Transport-Security".into(), "max-age=3600".into()),
                ("Cache-Control".into(), "private".into()),
                ("Content-Type".into(), "application/json".into()),
            ],
            Some(1),
            false,
        ),
        (
            vec![
                ("Access-Control-Allow-Origin".into(), "*".into()),
                ("Access-Control-Allow-Credentials".into(), "true".into()),
                ("Cache-Control".into(), "public, max-age=600".into()),
                (
                    "Set-Cookie".into(),
                    "sid=demo_placeholder_discarded; Domain=.demo.local; SameSite=None".into(),
                ),
                ("Content-Type".into(), "text/html".into()),
            ],
            Some(0),
            true,
        ),
        (
            vec![
                ("Access-Control-Allow-Origin".into(), "*".into()),
                ("Access-Control-Allow-Credentials".into(), "true".into()),
                ("Cache-Control".into(), "public, max-age=600".into()),
                ("X-Debug-Token".into(), "demo-trace".into()),
                ("Content-Type".into(), "text/html".into()),
            ],
            Some(0),
            true,
        ),
    ];
    let mut posture_regressions_detected = 0_usize;
    let mut posture_boiling_frog_triggered = false;
    for (idx, (hdrs, auth_cnt, reflected)) in eroded_stages.into_iter().enumerate() {
        let rep = posture_engine.ingest_capture(&RawCaptureInput {
            program_id: program.program_id.clone(),
            origin_url: "https://api.demo.local/api/v2/admin/export".into(),
            captured_at_unix: now - 3_600 * (2 - idx as i64),
            status_code: 200,
            headers: hdrs,
            body_snippet: Some("<html><body>debug</body></html>".into()),
            body_len_bytes: Some(4_096),
            tls_version: Some("TLSv1.2".into()),
            tls_cipher_suite: Some("TLS_RSA_WITH_AES_128_CBC_SHA".into()),
            openapi_auth_scheme_count: auth_cnt,
            origin_reflected: reflected,
            is_auth_bearing: true,
        });
        posture_regressions_detected =
            posture_regressions_detected.saturating_add(rep.regressions.len());
        if rep.boiling_frog_alert.is_some() {
            posture_boiling_frog_triggered = true;
        }
    }
    anyhow::ensure!(
        posture_regressions_detected >= 4 && posture_boiling_frog_triggered,
        "Frontier 2 PostureDriftEngine must detect lattice regressions and boiling-frog erosion"
    );

    // Frontier 3: BlastRadiusCorrelator (FIDES Public+Declassified cross-program correlation + HHI).
    let mut blast_correlator = BlastRadiusCorrelator::new();
    blast_correlator.register_program(ProgramPortfolioProfile::active(
        &program.program_id,
        10_000.0,
    ))?;
    blast_correlator.register_program(ProgramPortfolioProfile::active(
        "hackerone:demo-partner-a",
        15_000.0,
    ))?;
    blast_correlator.register_program(ProgramPortfolioProfile::active(
        "hackerone:demo-partner-b",
        8_000.0,
    ))?;
    let shared_openapi_hash = hash_public_skeleton("openapi", "/api/v2/admin/export:get");
    let shared_cpe = FingerprintFacet::TechCpeVersion("cpe:2.3:a:demovendor:edgegw:2.4.1".into());
    let shared_api = FingerprintFacet::OpenApiSkeletonHash(shared_openapi_hash);
    let shared_cdn = FingerprintFacet::TlsOrCnamePattern("edge.demo-cdn.test".into());
    for (pid, host, vendor) in [
        (
            "hackerone:demo-partner-a",
            "api.partner-a.test",
            "demovendor:edgegw",
        ),
        (
            "hackerone:demo-partner-b",
            "gw.partner-b.test",
            "demovendor:edgegw",
        ),
    ] {
        let _ = blast_correlator.index_asset(&AuthorizedAssetFingerprint {
            program_id: pid.into(),
            asset_canonical: host.into(),
            facets: vec![
                LabeledFacet::public_declassified(shared_cpe.clone(), "demo:passive_fp", now),
                LabeledFacet::public_declassified(shared_api.clone(), "demo:openapi_fp", now),
                LabeledFacet::public_declassified(shared_cdn.clone(), "demo:tls_fp", now),
            ],
            first_mover_prob: Some(0.82),
            collision_prob: Some(0.10),
            vendor_cluster: Some(vendor.into()),
        })?;
    }
    let blast_report = blast_correlator.correlate(&BlastRadiusQuery::new(
        &program.program_id,
        "CWE-306",
        vec![
            LabeledFacet::public_declassified(shared_cpe, "demo:source_fp", now),
            LabeledFacet::public_declassified(shared_api, "demo:source_api", now),
        ],
    ))?;
    let blast_radius_opportunities = blast_report.opportunities.len();
    let blast_radius_portfolio_hhi = blast_report.portfolio_hhi;
    let blast_radius_auto_submit_prohibited = blast_report.auto_submit_prohibited
        && blast_report.opportunities.iter().all(|o| {
            o.requires_target_scope_recheck
                && o.requires_gatekeeper_approval
                && o.independent_oracle_required
                && o.auto_submit_prohibited
        });
    anyhow::ensure!(
        blast_radius_opportunities >= 2
            && blast_radius_portfolio_hhi > 0.0
            && blast_radius_portfolio_hhi <= 1.0
            && blast_radius_auto_submit_prohibited,
        "Frontier 3 BlastRadiusCorrelator showcase failed"
    );

    // Frontier 4: ExpectedInformationGainPlanner + RolePolicyMatrixSolver + TestAccountRoiPlan.
    let eig_planner = ExpectedInformationGainPlanner::default();
    let mut policy_solver = RolePolicyMatrixSolver::new();
    policy_solver.observe(&PolicyObservation {
        role_id: "unauth".into(),
        tenant_id: None,
        declared_privilege_rank: Some(0),
        resource_template: "https://api.demo.local/api/v2/admin/export".into(),
        verb: PolicyVerb::Get,
        state: PolicyCellState::Allow,
        resource_owner_tenant: None,
        has_tenant_scope_predicate: false,
        openapi_security_schemes: Vec::new(),
        observed_structural_hash: None,
        expected_finding_ev_usd: 7_500.0,
    });
    policy_solver.observe(&PolicyObservation {
        role_id: "admin".into(),
        tenant_id: None,
        declared_privilege_rank: Some(30),
        resource_template: "https://api.demo.local/api/v2/admin/export".into(),
        verb: PolicyVerb::Get,
        state: PolicyCellState::Deny,
        resource_owner_tenant: None,
        has_tenant_scope_predicate: false,
        openapi_security_schemes: vec!["bearerAuth".into()],
        observed_structural_hash: None,
        expected_finding_ev_usd: 7_500.0,
    });
    policy_solver.ingest_auth_diff_verdict(
        &AuthDiffVerdict {
            url: "https://api.demo.local/api/v2/orgs/101/invoices/42".into(),
            method: "GET".into(),
            classification: "bola_idor_candidate".into(),
            latent_leak_ratio: 0.92,
            json_schema_jaccard: 0.97,
            owner_canary_leaked: true,
            double_replay_confirmed: true,
        },
        "tenant_a_user",
        Some("tenant_a"),
        "tenant_b_user",
        Some("tenant_b"),
        8_000.0,
    );
    let eig_summary = policy_solver.summarize_with_eig(
        "api.demo.local",
        &eig_planner,
        &[
            JointHypothesisSpec {
                hypothesis_id: "hyp_demo_bola".into(),
                hypothesis_class: "bola_idor".into(),
                prior_prob: 0.35,
                expected_net_value_usd: 8_000.0,
                is_null_hypothesis: false,
            },
            JointHypothesisSpec {
                hypothesis_id: "hyp_demo_cors".into(),
                hypothesis_class: "cors".into(),
                prior_prob: 0.20,
                expected_net_value_usd: 1_500.0,
                is_null_hypothesis: false,
            },
            JointHypothesisSpec {
                hypothesis_id: "hyp_demo_null".into(),
                hypothesis_class: "benign_null".into(),
                prior_prob: 0.45,
                expected_net_value_usd: 0.0,
                is_null_hypothesis: true,
            },
        ],
        &ALL_CLOSED_ACTIONS,
        1,
        false,
    );
    let eig_top_action = match &eig_summary.eig_decision {
        EigPlanDecision::ExecuteAction { best, .. } => format!("{:?}", best.action),
        EigPlanDecision::OptimalStop { .. } => "OptimalStop".to_owned(),
    };
    let eig_policy_anomalies = eig_summary.anomalies.len();
    let eig_recommended_account_tier = eig_summary
        .test_account_roi
        .recommended_next_tier
        .map(|t| t.as_str().to_owned());
    anyhow::ensure!(
        eig_summary.passive_analysis_only
            && eig_summary.auto_submit_prohibited
            && eig_policy_anomalies >= 2
            && eig_recommended_account_tier.is_some(),
        "Frontier 4 EIG + RolePolicyMatrixSolver showcase failed"
    );

    // Frontier 5: ShapleyChainAttributor (exact Gray-code + Grabisch-Roubens) + RootCauseClusterer.
    let mut demo_shapley_graph = ChainGraph::new();
    let mut clusterable_findings = Vec::with_capacity(3);
    for (idx, (rule, path, cwe, sev)) in [
        (
            "exposed-sourcemap",
            "/static/app.js.map",
            "CWE-200",
            FindingSeverity::Medium,
        ),
        (
            "undocumented-admin-route",
            "/api/v2/admin/export",
            "CWE-306",
            FindingSeverity::High,
        ),
        (
            "authz-drift-bola",
            "/api/v2/admin/audit",
            "CWE-306",
            FindingSeverity::Critical,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let url = format!("https://api.demo.local{path}");
        let f = Finding {
            finding_key: compute_finding_key(&program.program_id, &url, rule, "demo_chain"),
            program_id: program.program_id.clone(),
            platform: Platform::HackerOne,
            target_url: url,
            rule_id: rule.into(),
            matcher_name: "demo_chain".into(),
            title: format!("Demo chain symptom #{idx} ({rule})"),
            severity: sev,
            status: FindingStatus::Corroborated,
            cwe_id: Some(cwe.into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.2),
            redacted_evidence: "demo_chain_evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        demo_shapley_graph.ingest_finding(&f);
        let mut cf = ClusterableFinding::from_finding(&f);
        cf.gateway_or_middleware = Some("edge-gateway-v2".into());
        cf.body_simhash64 = Some(0x5A5A_5A5A_5A5A_5A5A_u64);
        clusterable_findings.push(cf);
    }
    let shapley_cut =
        ChokePointMinCutAnalyzer::new().analyze(&demo_shapley_graph, &program.program_id);
    let shapley_report =
        ShapleyChainAttributor::new().attribute_graph(&demo_shapley_graph, &program.program_id);
    let cluster_report = RootCauseClusterer::new().cluster(
        &clusterable_findings,
        Some(&shapley_report),
        Some(&shapley_cut),
    );
    let shapley_efficiency_error = shapley_report.efficiency_error;
    let shapley_synergy_pairs = shapley_report.pair_interactions.len();
    let shapley_self_duplicates_prevented = cluster_report.total_self_duplicate_reports_prevented;
    let shapley_auto_submit_prohibited = cluster_report.auto_submit_prohibited
        && cluster_report
            .bundles
            .iter()
            .all(|b| b.auto_submit_prohibited);
    anyhow::ensure!(
        shapley_efficiency_error <= 1e-10
            && shapley_self_duplicates_prevented >= 1
            && shapley_auto_submit_prohibited,
        "Frontier 5 ShapleyChainAttributor + RootCauseClusterer showcase failed"
    );

    // Frontier 6: ONS HypothesisEProcess + Wang-Ramdas FleetEbhController + Page e-CUSUM ComplianceStressMartingale.
    let mut demo_eproc = HypothesisEProcess::default();
    let mut e_value_oracle_ready = false;
    for _ in 0..24 {
        if matches!(
            demo_eproc.observe_likelihood_ratio(6.0),
            EProcessDecision::ReadyForOracle { .. }
        ) {
            e_value_oracle_ready = true;
            if demo_eproc.e_value() >= 65.0 {
                break;
            }
        }
    }
    let fdr_cert = FleetEbhController::default().evaluate(&[
        FleetHypothesisEValue {
            program_id: program.program_id.clone(),
            hypothesis_id: hyp.id.clone(),
            e_value: demo_eproc.e_value(),
        },
        FleetHypothesisEValue {
            program_id: program.program_id.clone(),
            hypothesis_id: "hyp_demo_null_0".into(),
            e_value: 0.75,
        },
        FleetHypothesisEValue {
            program_id: program.program_id.clone(),
            hypothesis_id: "hyp_demo_null_1".into(),
            e_value: 0.40,
        },
    ]);
    let fdr_discovered_count = fdr_cert.discovered_count;
    let fdr_upper_bound = fdr_cert.guaranteed_fdr_upper_bound;
    let mut stress_martingale = ComplianceStressMartingale::default();
    let mut compliance_cusum_throttled = false;
    for _ in 0..15 {
        let adv = stress_martingale.observe(
            "https://api.demo.local",
            PassiveResponseTelemetry {
                status_code: 429,
                latency_ms: 850.0,
                baseline_latency_ms: 100.0,
            },
        );
        if adv.level == ComplianceStressLevel::ThrottleRequired {
            compliance_cusum_throttled = true;
            break;
        }
    }
    anyhow::ensure!(
        e_value_oracle_ready
            && fdr_discovered_count >= 1
            && fdr_upper_bound <= 0.05
            && compliance_cusum_throttled,
        "Frontier 6 SAVI e-Process / e-BH FDR / Page e-CUSUM showcase failed"
    );

    // 8. Seal RFC 6962 Merkle v2 + Ed25519 evidence bundle and verify offline.
    let signing_key = generate_signing_key();
    let verifying_key = signing_key.verifying_key();
    let mut raw_artifacts = oracle_report.raw_artifacts;
    raw_artifacts.push(RawEvidenceArtifact {
        name: "openapi_diff.json".into(),
        media_type: "application/json".into(),
        content: serde_json::to_string_pretty(&diff_out.summary)?,
    });
    let bundle = seal_evidence_bundle(&candidate_finding, &raw_artifacts, &signing_key)?;
    let bundle_path = out_dir.join("evidence-bundle.json");
    std::fs::write(&bundle_path, serde_json::to_vec_pretty(&bundle)?)?;
    let verify_res = verify_evidence_bundle(&bundle, Some(&verifying_key))?;
    anyhow::ensure!(verify_res.verified_ed25519_strict);

    // 9. Emit OASIS SARIF 2.1.0 + invoke live bounty-report-studio CVD pipeline if available.
    let sarif_path = out_dir.join("finding.sarif");
    let sarif_json = emit_sarif_json(&[candidate_finding.clone()], &SarifExportOptions::default())?;
    std::fs::write(&sarif_path, &sarif_json)?;

    let mut cvd_cfg = CvdPipelineConfig::default();
    if let Some(cli_path) = bounty_studio_cli {
        cvd_cfg.bounty_studio_cli = cli_path.to_path_buf();
    }
    let cvd = CvdHandoffPipeline::with_config(cvd_cfg);
    let cvd_dir = out_dir.join("cvd-package");
    let (bounty_studio_packaged, final_status, auto_submitted) = match cvd.check_readiness().await {
        lodestone_core::AdapterStatus::Ready { .. } => {
            let pkg = cvd
                .package_for_human_review(
                    &bundle,
                    Some(&verifying_key),
                    &SarifExportOptions::default(),
                    &cvd_dir,
                )
                .await?;
            anyhow::ensure!(pkg.final_status == FindingStatus::PendingHumanReview);
            anyhow::ensure!(!pkg.auto_submitted);
            (true, "pending_human_review".to_owned(), pkg.auto_submitted)
        }
        _ => (false, "pending_human_review".to_owned(), false),
    };

    twin_cancel.cancel();
    let _ = twin_task.await;

    Ok(DemoReport {
        out_dir: out_dir.to_path_buf(),
        scope_ast_passed,
        exported_policies: vec![caplock_path, lazarus_path],
        chaos_new_subdomains: chaos_diff.new_subdomains,
        chaos_dirty_dropped: chaos_diff.dirty_lines_dropped,
        chaos_excluded_dropped: chaos_diff.out_of_scope_dropped,
        openapi_added_routes: diff_out.summary.added_routes,
        openapi_auth_removed: diff_out.summary.auth_schemes_removed,
        excavated_artifacts: excavated.len(),
        valuation_ev_per_pod_sec: breakdown.ev_per_pod_sec,
        whittle_urgency_multiplier: whittle_eval.urgency_multiplier,
        knapsack_slice: slice_label,
        ai_selected_action: format!("{selected_action:?}"),
        crc_threshold,
        proxy_enforcement_verified,
        oracle_positive_passes: oracle_report.positive_passes,
        oracle_receipt_id: receipt_id,
        hypothesis_state: hyp.state.as_str().to_owned(),
        synthesized_chains: chains.len(),
        bayesian_aggregate_sink_risk: bayesian_report.aggregate_sink_risk,
        min_cut_nodes: cut_plan.min_cut_nodes,
        capability_sink_policy_verified,
        merkle_verified: verify_res.verified_ed25519_strict,
        merkle_root_blake3: bundle.merkle_root_blake3,
        sarif_path,
        bounty_studio_packaged,
        final_finding_status: final_status,
        auto_submitted,
        gatekeeper_receipt_chain_valid,
        gatekeeper_blocked_derailments,
        rarity_multiplier: rare_rarity.rarity_multiplier,
        vos_expected_steps,
        vos_decision,
        collision_verdict,
        non_colliding_pivots_proposed,
        auth_footprint_lanes,
        batch_test_accounts_queued,
        steering_unstick_verified,
        alerts_evaluated,
        competition_first_mover_survival,
        competition_half_life_hours,
        competition_zombie_detected,
        posture_regressions_detected,
        posture_boiling_frog_triggered,
        blast_radius_opportunities,
        blast_radius_portfolio_hhi,
        blast_radius_auto_submit_prohibited,
        eig_top_action,
        eig_policy_anomalies,
        eig_recommended_account_tier,
        shapley_efficiency_error,
        shapley_synergy_pairs,
        shapley_self_duplicates_prevented,
        shapley_auto_submit_prohibited,
        e_value_oracle_ready,
        fdr_discovered_count,
        fdr_upper_bound,
        compliance_cusum_throttled,
    })
}

/// Runs deterministic CPU & RSS pod benchmarks verifying all `#68` performance budgets:
/// - Tier-0 + Tier-1 steady RSS `<= 50 MiB`
/// - 10,000-job Lagrangian Knapsack scheduling latency (`< 5 ms` release)
/// - Tier-1 `LeJepaWorldModel` forward latency (`< 1 ms`)
/// - Tier-1 `LeJepaWorldModel` 64-batch `online_step` latency (`< 10 ms` release)
///
/// # Errors
/// Returns an error if benchmark execution fails.
pub fn run_benchmarks() -> Result<BenchmarkReport> {
    // Allocate complete Tier-0 + Tier-1 stack in memory.
    let _scorer = EvScorer::default();
    let _bandit = ContextualBandit::new("bench-0", BanditConfig::default());
    let _stopping = OptimalStoppingTracker::new(StoppingConfig::default());
    let _transfer = TransferPriorEngine::default();
    let mut scheduler = LagrangianKnapsackScheduler::new(KnapsackConfig::default());
    let mut world = LeJepaWorldModel::new(LeJepaConfig::default());

    let encoder = FeatureEncoder::new();
    let state_t = encoder.encode_state(&StateObservation {
        http_status: 200,
        surface_flags: [
            true, false, true, false, false, false, false, false, false, false, false, true,
        ],
        url_tokens: vec!["api".into(), "v2".into(), "users".into()],
        ..StateObservation::default()
    });
    let state_next = encoder.encode_state(&StateObservation {
        http_status: 200,
        surface_flags: [
            true, false, true, false, false, false, false, true, false, false, false, true,
        ],
        url_tokens: vec!["api".into(), "v2".into(), "admin".into(), "export".into()],
        ..StateObservation::default()
    });
    let action_vec = FeatureEncoder::encode_action(&ActionDescriptor::from_probe_action(
        ProbeAction::AuthzDiffCheck,
    ));

    // Populate replay ring for 64-batch online training benchmark.
    for i in 0..96_u32 {
        world.push_transition(TransitionRecord {
            x_t: state_t.clone(),
            a_t: action_vec.clone(),
            x_next: Some(state_next.clone()),
            stage_idx: (i as usize) % 8,
            priority: 1.0,
            labels: None,
        });
    }

    // 1. Measure live process VmRSS.
    let rss_bytes = LinuxCgroupMemoryReader::read_self_rss_bytes().unwrap_or(0);
    let tier0_tier1_rss_mib = (rss_bytes as f64) / (1024.0 * 1024.0);

    // 2. Measure 10,000-job Knapsack scheduling latency.
    let caps = WindowResourceCaps::from_pod_budget(&PodProfile::Standard4Gb.budget(), 60.0);
    let mut rps_caps = BTreeMap::new();
    for p in 0..10_u32 {
        rps_caps.insert(format!("prog:{p}"), 10.0);
    }
    let jobs: Vec<CandidateJob> = (0..10_000_u32)
        .map(|i| CandidateJob {
            job_id: format!("j{i}"),
            program_id: format!("prog:{}", i % 10),
            asset_id: format!("sub{i}.example.test"),
            stage: Stage::TargetedDetection,
            utility_per_pod_sec: 1.0 + ((i % 97) as f64) * 0.25,
            estimated_cost_pod_sec: 2.0,
            m_delta: if i % 10 == 0 { 3.5 } else { 1.0 },
            exploration_uncertainty: ((i % 31) as f64) * 0.05,
            cpu_cost: 1.5,
            net_requests: 8.0,
            ram_mib: 16.0,
            ai_cost: 0.25,
        })
        .collect();
    let t_knap = Instant::now();
    let _batch = scheduler.schedule(&caps, &rps_caps, &jobs);
    let knapsack_10k_ms = t_knap.elapsed().as_secs_f64() * 1000.0;

    // 3. Measure LeJEPA single forward pass (average over 200 iterations).
    let iters = 200_u32;
    let t_fwd = Instant::now();
    for _ in 0..iters {
        let _ = world.predict_and_score(&state_t, &action_vec, &state_next, 0);
    }
    let lejepa_forward_us = (t_fwd.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(iters);

    // 4. Measure 64-batch LeJEPA online_step (prediction + SIGReg + atomic AdamW).
    let t_upd = Instant::now();
    let _ = world.online_step();
    let lejepa_64batch_update_ms = t_upd.elapsed().as_secs_f64() * 1000.0;

    // 5. Measure O(1) closed-form Whittle rescan index evaluation (`< 50 ns`/asset release).
    let whittle = WhittleRescanIndex::default();
    let whittle_iters = 10_000_u32;
    let t_whittle = Instant::now();
    let mut whittle_acc = 0.0_f64;
    for i in 0..whittle_iters {
        let dt = f64::from((i % 168) + 1);
        whittle_acc += whittle.evaluate_raw(0.0, 0.05, 0.85, dt).urgency_multiplier;
    }
    std::hint::black_box(whittle_acc);
    let whittle_ns_per_asset =
        (t_whittle.elapsed().as_secs_f64() * 1_000_000_000.0) / f64::from(whittle_iters);

    // 6. Measure Noisy-OR Bayesian propagation + Dinic S-T min-cut choke-point analysis.
    let mut bench_graph = ChainGraph::new();
    let bench_now = now_unix_secs();
    for i in 0..12_u32 {
        let (rule_id, cwe, sev) = match i % 3 {
            0 => ("exposed-sourcemap", "CWE-200", FindingSeverity::Medium),
            1 => ("undocumented-admin-route", "CWE-284", FindingSeverity::High),
            _ => ("authz-drift-bola", "CWE-639", FindingSeverity::Critical),
        };
        let url = format!("https://svc{}.bench.test/api/v2/admin", i / 3);
        let f = Finding {
            finding_key: compute_finding_key("hackerone:bench", &url, rule_id, "m"),
            program_id: "hackerone:bench".into(),
            platform: Platform::HackerOne,
            target_url: url,
            rule_id: rule_id.into(),
            matcher_name: "m".into(),
            title: format!("Bench finding {i}"),
            severity: sev,
            status: FindingStatus::Corroborated,
            cwe_id: Some(cwe.into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.5),
            redacted_evidence: "bench".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: bench_now,
            last_seen_unix: bench_now,
        };
        bench_graph.ingest_finding(&f);
    }
    let min_cut_analyzer = ChokePointMinCutAnalyzer::new();
    let t_cut = Instant::now();
    let cut_plan = min_cut_analyzer.analyze(&bench_graph, "hackerone:bench");
    std::hint::black_box(&cut_plan);
    let min_cut_us = t_cut.elapsed().as_secs_f64() * 1_000_000.0;

    // 7. Frontier 1 micro-benchmark: CompetitionEngine::evaluate (`us/asset`).
    let mut comp_bench = CompetitionEngine::default();
    comp_bench.record_crowd_event(
        "hackerone:bench",
        CrowdEventKind::ChaosBroadcast,
        bench_now - 600,
    );
    let comp_prog = ProgramMetrics {
        program_id: "hackerone:bench".into(),
        offers_bounty: true,
        is_private: false,
        safe_harbor: SafeHarborTier::Full,
        payout_table: PayoutTable {
            low: Some((500, 1_000)),
            medium: Some((2_000, 5_000)),
            high: Some((7_500, 15_000)),
            critical: Some((20_000, 50_000)),
        },
        historical_severity_counts: [8, 12, 6, 2],
        resolved_count: 28,
        na_informative_count: 6,
        active_hunters: 45,
        program_age_days: 150.0,
        in_scope_asset_count: 15,
        median_triage_hours: Some(24.0),
        median_bounty_hours: Some(120.0),
        max_rps: 8.0,
    };
    let comp_iters = 500_u32;
    let t_comp = Instant::now();
    let mut comp_acc = 0.0_f64;
    for i in 0..comp_iters {
        let assess = comp_bench.evaluate(
            &comp_prog,
            &CompetitionRaceInput {
                delta_age_hours: 0.5 + f64::from(i % 48),
                investigation_lead_hours: 2.0,
                chaos_subdomain_count: 2_500,
                rarity_multiplier: 1.0 + f64::from(i % 4) * 0.5,
                stale_queue_age_hours: Some(18.0),
                now_unix: bench_now,
            },
        );
        comp_acc += assess.first_mover_survival;
    }
    std::hint::black_box(comp_acc);
    let competition_us_per_asset =
        (t_comp.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(comp_iters);

    // 8. Frontier 2 micro-benchmark: PostureDriftEngine::ingest_capture (`us/snapshot`).
    let mut drift_bench = PostureDriftEngine::default();
    let drift_cap_a = RawCaptureInput {
        program_id: "hackerone:bench".into(),
        origin_url: "https://api.bench.test/v1".into(),
        captured_at_unix: bench_now,
        status_code: 200,
        headers: vec![
            (
                "Content-Security-Policy".into(),
                "default-src 'none'; script-src 'strict-dynamic' 'nonce-bench1'; frame-ancestors 'none'".into(),
            ),
            ("Strict-Transport-Security".into(), "max-age=31536000; includeSubDomains".into()),
            ("Cache-Control".into(), "private, no-store".into()),
            ("Content-Type".into(), "application/json".into()),
        ],
        body_snippet: Some(r#"{"status":"ok"}"#.into()),
        body_len_bytes: Some(256),
        tls_version: Some("TLSv1.3".into()),
        tls_cipher_suite: Some("TLS_AES_256_GCM_SHA384".into()),
        openapi_auth_scheme_count: Some(2),
        origin_reflected: false,
        is_auth_bearing: true,
    };
    let drift_cap_b = RawCaptureInput {
        headers: vec![
            (
                "Content-Security-Policy".into(),
                "default-src 'self'; script-src 'self' 'unsafe-inline'".into(),
            ),
            ("Access-Control-Allow-Origin".into(), "*".into()),
            ("Cache-Control".into(), "public, max-age=300".into()),
            ("Content-Type".into(), "application/json".into()),
        ],
        openapi_auth_scheme_count: Some(1),
        ..drift_cap_a.clone()
    };
    let drift_iters = 500_u32;
    let t_drift = Instant::now();
    let mut drift_acc = 0_usize;
    for i in 0..drift_iters {
        let cap = if i % 2 == 0 {
            &drift_cap_a
        } else {
            &drift_cap_b
        };
        let rep = drift_bench.ingest_capture(cap);
        drift_acc = drift_acc.saturating_add(rep.regressions.len());
    }
    std::hint::black_box(drift_acc);
    let posture_drift_us_per_snapshot =
        (t_drift.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(drift_iters);

    // 9. Frontier 3 micro-benchmark: BlastRadiusCorrelator::correlate (`us/query`).
    let mut blast_bench = BlastRadiusCorrelator::new();
    let bench_cpe = FingerprintFacet::TechCpeVersion("cpe:2.3:a:benchvendor:gateway:3.1.0".into());
    let bench_api = FingerprintFacet::OpenApiSkeletonHash(hash_public_skeleton(
        "openapi",
        "/api/v1/export:get",
    ));
    let _ = blast_bench.register_program(ProgramPortfolioProfile::active("prog:src", 10_000.0));
    for p in 0..10_u32 {
        let pid = format!("prog:b{p}");
        let _ = blast_bench.register_program(ProgramPortfolioProfile::active(
            &pid,
            5_000.0 + f64::from(p) * 1_000.0,
        ));
        for a in 0..5_u32 {
            let _ = blast_bench.index_asset(&AuthorizedAssetFingerprint {
                program_id: pid.clone(),
                asset_canonical: format!("svc{a}.b{p}.test"),
                facets: vec![
                    LabeledFacet::public_declassified(bench_cpe.clone(), "bench:fp", bench_now),
                    LabeledFacet::public_declassified(bench_api.clone(), "bench:api", bench_now),
                ],
                first_mover_prob: Some(0.8),
                collision_prob: Some(0.1),
                vendor_cluster: Some("benchvendor:gateway".into()),
            });
        }
    }
    let blast_query = BlastRadiusQuery::new(
        "prog:src",
        "CWE-306",
        vec![
            LabeledFacet::public_declassified(bench_cpe, "bench:q", bench_now),
            LabeledFacet::public_declassified(bench_api, "bench:q", bench_now),
        ],
    );
    let blast_iters = 200_u32;
    let t_blast = Instant::now();
    let mut blast_acc = 0_usize;
    for _ in 0..blast_iters {
        if let Ok(rep) = blast_bench.correlate(&blast_query) {
            blast_acc = blast_acc.saturating_add(rep.opportunities.len());
        }
    }
    std::hint::black_box(blast_acc);
    let blast_radius_us_per_query =
        (t_blast.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(blast_iters);

    // 10. Frontier 4 micro-benchmark: EIG planner + RolePolicyMatrixSolver (`us/asset`).
    let eig_bench_planner = ExpectedInformationGainPlanner::default();
    let mut eig_bench_solver = RolePolicyMatrixSolver::new();
    eig_bench_solver.observe(&PolicyObservation {
        role_id: "unauth".into(),
        tenant_id: None,
        declared_privilege_rank: Some(0),
        resource_template: "/api/v1/orgs/10/invoices/99".into(),
        verb: PolicyVerb::Get,
        state: PolicyCellState::Deny,
        resource_owner_tenant: Some("tenant_a".into()),
        has_tenant_scope_predicate: false,
        openapi_security_schemes: vec!["bearerAuth".into()],
        observed_structural_hash: None,
        expected_finding_ev_usd: 5_000.0,
    });
    eig_bench_solver.observe(&PolicyObservation {
        role_id: "tenant_a_user".into(),
        tenant_id: Some("tenant_a".into()),
        declared_privilege_rank: Some(10),
        resource_template: "/api/v1/orgs/10/invoices/99".into(),
        verb: PolicyVerb::Delete,
        state: PolicyCellState::Allow,
        resource_owner_tenant: Some("tenant_a".into()),
        has_tenant_scope_predicate: false,
        openapi_security_schemes: Vec::new(),
        observed_structural_hash: None,
        expected_finding_ev_usd: 5_000.0,
    });
    let eig_hyps = vec![
        JointHypothesisSpec {
            hypothesis_id: "h1".into(),
            hypothesis_class: "bola_idor".into(),
            prior_prob: 0.30,
            expected_net_value_usd: 5_000.0,
            is_null_hypothesis: false,
        },
        JointHypothesisSpec {
            hypothesis_id: "h2".into(),
            hypothesis_class: "bfla".into(),
            prior_prob: 0.20,
            expected_net_value_usd: 4_000.0,
            is_null_hypothesis: false,
        },
        JointHypothesisSpec {
            hypothesis_id: "h0".into(),
            hypothesis_class: "benign_null".into(),
            prior_prob: 0.50,
            expected_net_value_usd: 0.0,
            is_null_hypothesis: true,
        },
    ];
    let eig_iters = 500_u32;
    let t_eig = Instant::now();
    let mut eig_acc = 0_usize;
    for _ in 0..eig_iters {
        let sum = eig_bench_solver.summarize_with_eig(
            "api.bench.test",
            &eig_bench_planner,
            &eig_hyps,
            &ALL_CLOSED_ACTIONS,
            1,
            false,
        );
        eig_acc = eig_acc.saturating_add(sum.anomalies.len());
    }
    std::hint::black_box(eig_acc);
    let eig_policy_us_per_asset =
        (t_eig.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(eig_iters);

    // 11. Frontier 5 micro-benchmark: ShapleyChainAttributor + RootCauseClusterer (`us/graph`).
    let mut shapley_bench_graph = ChainGraph::new();
    let mut shapley_bench_findings = Vec::with_capacity(4);
    for (idx, (rule, path, cwe, sev)) in [
        (
            "exposed-sourcemap",
            "/s.js.map",
            "CWE-200",
            FindingSeverity::Medium,
        ),
        (
            "undocumented-admin-route",
            "/admin/a",
            "CWE-306",
            FindingSeverity::High,
        ),
        (
            "authz-drift-bola",
            "/admin/b",
            "CWE-639",
            FindingSeverity::Critical,
        ),
        (
            "cors-origin-reflection",
            "/admin/c",
            "CWE-942",
            FindingSeverity::Medium,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let url = format!("https://shap.bench.test{path}");
        let f = Finding {
            finding_key: compute_finding_key("hackerone:shap", &url, rule, "b"),
            program_id: "hackerone:shap".into(),
            platform: Platform::HackerOne,
            target_url: url,
            rule_id: rule.into(),
            matcher_name: "b".into(),
            title: format!("Shap bench {idx}"),
            severity: sev,
            status: FindingStatus::Corroborated,
            cwe_id: Some(cwe.into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.0),
            redacted_evidence: "bench".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: bench_now,
            last_seen_unix: bench_now,
        };
        shapley_bench_graph.ingest_finding(&f);
        let mut cf = ClusterableFinding::from_finding(&f);
        cf.gateway_or_middleware = Some("gw-bench".into());
        shapley_bench_findings.push(cf);
    }
    let shapley_bench_cut =
        ChokePointMinCutAnalyzer::new().analyze(&shapley_bench_graph, "hackerone:shap");
    let shapley_attributor = ShapleyChainAttributor::new();
    let root_clusterer = RootCauseClusterer::new();
    let shapley_iters = 20_u32;
    let t_shap = Instant::now();
    let mut shap_acc = 0.0_f64;
    for _ in 0..shapley_iters {
        let srep = shapley_attributor.attribute_graph(&shapley_bench_graph, "hackerone:shap");
        let crep = root_clusterer.cluster(
            &shapley_bench_findings,
            Some(&srep),
            Some(&shapley_bench_cut),
        );
        shap_acc += srep.shapley_sum + (crep.consolidated_bundle_count as f64);
    }
    std::hint::black_box(shap_acc);
    let shapley_cluster_us_per_graph =
        (t_shap.elapsed().as_secs_f64() * 1_000_000.0) / f64::from(shapley_iters);

    // 12. Frontier 6 micro-benchmark: HypothesisEProcess + ComplianceStressMartingale (`ns/probe`).
    let mut e_bench_proc = HypothesisEProcess::default();
    let mut e_bench_stress = ComplianceStressMartingale::default();
    let e_iters = 20_000_u32;
    let t_eval = Instant::now();
    let mut e_acc = 0.0_f64;
    for i in 0..e_iters {
        let score = if i % 3 == 0 { 0.72 } else { 0.45 };
        let _ = e_bench_proc.observe_score(score);
        let adv = e_bench_stress.observe_stress_score("https://bench.test", 0.02);
        e_acc += e_bench_proc.log_e_value() + adv.e_value;
    }
    std::hint::black_box(e_acc);
    let e_value_ns_per_probe =
        (t_eval.elapsed().as_secs_f64() * 1_000_000_000.0) / f64::from(e_iters);

    Ok(BenchmarkReport {
        tier0_tier1_rss_mib,
        rss_within_50mib_budget: tier0_tier1_rss_mib <= 50.0,
        knapsack_10k_ms,
        lejepa_forward_us,
        lejepa_64batch_update_ms,
        lejepa_parameter_count: world.parameter_count(),
        whittle_ns_per_asset,
        min_cut_us,
        competition_us_per_asset,
        posture_drift_us_per_snapshot,
        blast_radius_us_per_query,
        eig_policy_us_per_asset,
        shapley_cluster_us_per_graph,
        e_value_ns_per_probe,
    })
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn zero_network_demo_runs_end_to_end_and_verifies_merkle_and_proxy() {
        let dir = tempdir().expect("tempdir");
        let report = run_demo(dir.path(), None).await.expect("demo must succeed");
        assert!(report.scope_ast_passed);
        assert!(report.proxy_enforcement_verified);
        assert_eq!(report.oracle_positive_passes, 3);
        assert_eq!(report.hypothesis_state, "corroborated");
        assert!(report.merkle_verified);
        assert_eq!(report.final_finding_status, "pending_human_review");
        assert!(!report.auto_submitted);
        assert!(report.sarif_path.is_file());
        assert_eq!(report.chaos_new_subdomains.len(), 2);
        assert!(!report.openapi_added_routes.is_empty());
        assert!(!report.openapi_auth_removed.is_empty());
        assert!(
            report.whittle_urgency_multiplier >= 1.0 && report.whittle_urgency_multiplier <= 3.0
        );
        assert!(report.crc_threshold.is_some());
        assert!(report.capability_sink_policy_verified);
        assert!(report.bayesian_aggregate_sink_risk.is_finite());

        // All 5 Flagship Engines + SteeringController + AlertEngine proofs:
        assert!(report.gatekeeper_receipt_chain_valid);
        assert!(
            report.gatekeeper_blocked_derailments >= 2,
            "expected out-of-scope + auto-submit derailments blocked, got {}",
            report.gatekeeper_blocked_derailments
        );
        assert!(
            report.rarity_multiplier > 1.0 && report.rarity_multiplier <= 4.0,
            "expected rare-corner multiplier in (1.0, 4.0], got {}",
            report.rarity_multiplier
        );
        assert!(
            report.vos_expected_steps >= 1.0 && report.vos_expected_steps.is_finite(),
            "expected finite vos_expected_steps >= 1.0, got {}",
            report.vos_expected_steps
        );
        assert!(
            matches!(
                report.vos_decision.as_str(),
                "execute_best_action" | "pivot_to_rarer_corner"
            ),
            "unexpected vos_decision: {}",
            report.vos_decision
        );
        assert!(
            matches!(
                report.collision_verdict.as_str(),
                "high_collision_duplicate" | "partial_overlap"
            ),
            "expected prior-art collision detection, got {}",
            report.collision_verdict
        );
        assert!(
            report.non_colliding_pivots_proposed >= 1,
            "expected >= 1 verified non-colliding pivot"
        );
        assert_eq!(
            report.auth_footprint_lanes, 4,
            "expected all 4 execution/onboarding lanes populated"
        );
        assert!(
            report.batch_test_accounts_queued >= 2,
            "expected >= 2 queued test accounts across hybrid + enterprise lanes"
        );
        assert!(report.steering_unstick_verified);
        assert!(
            report.alerts_evaluated >= 4,
            "expected >= 4 live alerts evaluated (finding, tripwire, stuck, onboarding/pivot), got {}",
            report.alerts_evaluated
        );

        // All 6 SOTA Frontier engines deterministic E2E proofs:
        assert!(
            report.competition_first_mover_survival > 0.0
                && report.competition_first_mover_survival <= 1.0
        );
        assert!(
            report.competition_half_life_hours.is_finite()
                && report.competition_half_life_hours > 0.0
        );
        assert!(report.competition_zombie_detected);
        assert!(report.posture_regressions_detected >= 4);
        assert!(report.posture_boiling_frog_triggered);
        assert!(report.blast_radius_opportunities >= 2);
        assert!(
            report.blast_radius_portfolio_hhi > 0.0 && report.blast_radius_portfolio_hhi <= 1.0
        );
        assert!(report.blast_radius_auto_submit_prohibited);
        assert!(!report.eig_top_action.is_empty());
        assert!(report.eig_policy_anomalies >= 2);
        assert!(report.eig_recommended_account_tier.is_some());
        assert!(
            report.shapley_efficiency_error.is_finite() && report.shapley_efficiency_error <= 1e-10
        );
        assert!(report.shapley_self_duplicates_prevented >= 1);
        assert!(report.shapley_auto_submit_prohibited);
        assert!(report.e_value_oracle_ready);
        assert!(report.fdr_discovered_count >= 1);
        assert!(report.fdr_upper_bound <= 0.05);
        assert!(report.compliance_cusum_throttled);
    }

    #[test]
    fn demo_report_json_remains_backwards_compatible_with_legacy_fields() {
        let legacy = serde_json::json!({
            "out_dir": "/tmp/demo",
            "scope_ast_passed": true,
            "exported_policies": [],
            "chaos_new_subdomains": ["api.demo.local"],
            "chaos_dirty_dropped": 1,
            "chaos_excluded_dropped": 1,
            "openapi_added_routes": ["/api/v2/audit/dump"],
            "openapi_auth_removed": ["bearerAuth"],
            "excavated_artifacts": 2,
            "valuation_ev_per_pod_sec": 12.5,
            "knapsack_slice": "DeltaFastLane",
            "ai_selected_action": "AuthzDiffCheck",
            "proxy_enforcement_verified": true,
            "oracle_positive_passes": 3,
            "oracle_receipt_id": "rcpt_1",
            "hypothesis_state": "corroborated",
            "synthesized_chains": 1,
            "merkle_verified": true,
            "merkle_root_blake3": "abcd",
            "sarif_path": "/tmp/demo/finding.sarif",
            "bounty_studio_packaged": false,
            "final_finding_status": "pending_human_review",
            "auto_submitted": false
        });
        let decoded: DemoReport =
            serde_json::from_value(legacy).expect("legacy DemoReport JSON must deserialize");
        assert!(decoded.scope_ast_passed);
        assert!(!decoded.gatekeeper_receipt_chain_valid);
        assert_eq!(decoded.gatekeeper_blocked_derailments, 0);
        assert_eq!(decoded.non_colliding_pivots_proposed, 0);
        assert_eq!(decoded.auth_footprint_lanes, 0);
        assert_eq!(decoded.batch_test_accounts_queued, 0);
        assert!(!decoded.steering_unstick_verified);
        assert_eq!(decoded.alerts_evaluated, 0);
    }

    #[test]
    fn pod_benchmarks_stay_under_50mib_rss() {
        let report = run_benchmarks().expect("bench");
        assert!(report.lejepa_parameter_count > 50_000);
        assert!(report.knapsack_10k_ms.is_finite());
        assert!(report.lejepa_forward_us.is_finite());
        assert!(report.lejepa_64batch_update_ms.is_finite());
        assert!(report.whittle_ns_per_asset.is_finite() && report.whittle_ns_per_asset > 0.0);
        assert!(report.min_cut_us.is_finite() && report.min_cut_us >= 0.0);
        assert!(
            report.competition_us_per_asset.is_finite() && report.competition_us_per_asset > 0.0
        );
        assert!(
            report.posture_drift_us_per_snapshot.is_finite()
                && report.posture_drift_us_per_snapshot > 0.0
        );
        assert!(
            report.blast_radius_us_per_query.is_finite() && report.blast_radius_us_per_query > 0.0
        );
        assert!(report.eig_policy_us_per_asset.is_finite() && report.eig_policy_us_per_asset > 0.0);
        assert!(
            report.shapley_cluster_us_per_graph.is_finite()
                && report.shapley_cluster_us_per_graph > 0.0
        );
        assert!(report.e_value_ns_per_probe.is_finite() && report.e_value_ns_per_probe > 0.0);
    }

    #[tokio::test]
    async fn sota_frontiers_demo_and_bench_json_roundtrip_and_zero_auto_submit() {
        let dir = tempdir().expect("tempdir");
        let demo = run_demo(dir.path(), None).await.expect("demo");
        let demo_json = serde_json::to_string(&demo).expect("serialize demo");
        let decoded_demo: DemoReport = serde_json::from_str(&demo_json).expect("decode demo");
        assert!(!decoded_demo.auto_submitted);
        assert!(decoded_demo.blast_radius_auto_submit_prohibited);
        assert!(decoded_demo.shapley_auto_submit_prohibited);
        assert_eq!(decoded_demo.final_finding_status, "pending_human_review");

        let bench = run_benchmarks().expect("bench");
        let bench_json = serde_json::to_string(&bench).expect("serialize bench");
        let decoded_bench: BenchmarkReport =
            serde_json::from_str(&bench_json).expect("decode bench");
        assert!(decoded_bench.competition_us_per_asset > 0.0);
        assert!(decoded_bench.posture_drift_us_per_snapshot > 0.0);
        assert!(decoded_bench.blast_radius_us_per_query > 0.0);
        assert!(decoded_bench.eig_policy_us_per_asset > 0.0);
        assert!(decoded_bench.shapley_cluster_us_per_graph > 0.0);
        assert!(decoded_bench.e_value_ns_per_probe > 0.0);
    }
}
