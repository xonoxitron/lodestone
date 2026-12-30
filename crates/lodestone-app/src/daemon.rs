//! Autonomous Pod Orchestrator Daemon & `CausalDeltaRouter` wiring all 8 library crates
//! (`lodestone-core`, `lodestone-scope`, `lodestone-valuation`, `lodestone-ai`,
//! `lodestone-store`, `lodestone-runner`, `lodestone-evidence`, `lodestone-bridges`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use ed25519_dalek::{SigningKey, VerifyingKey};
use lodestone_ai::{
    ActionDescriptor, AdaptiveSelectorSummary, AdaptiveTierConfig, AdaptiveTierSelector, AiTier,
    AsmieCliBackend, FeatureEncoder, FrontierApiBackend, FrontierUsageSnapshot,
    HttpLayaSystemOneDecider, LatentWorldModel, OpenAiCompatBackend, OpenAiCompatConfig,
    RedactedApiKey, StateObservation, StructuredLlmBackend, TieredDecisionRouter,
    TieredRouterConfig,
};
use lodestone_bridges::{
    resolve_boresight_data_paths, BoresightChaosSeeder, EcosystemConfig, EcosystemDoctorReport,
    EcosystemRegistry,
};
use lodestone_core::{
    blake3_hex, blake3_prefix_u64, now_unix_secs, sanitize_ansi_cwe150, verify_receipt_chain_from,
    AdapterStatus, AssetKind, AssetObservables, AutomationPolicy, BehavioralGatekeeper,
    CalibrationMetrics, CapabilitySinkPolicy, CausalDeltaDiff, ChainFinding, ChaosIndexEntry,
    ChaosSyncStats, DecisionRouter, DeltaEvent, DeltaEventKind, DerailmentReason, EcosystemBridge,
    FidesLabel, Finding, FindingSeverity, FindingStatus, GatekeeperActionKind, GatekeeperProposal,
    GatekeeperReceipt, GatekeeperVerdict, Hypothesis, HypothesisState, PayoutTable, PodBudget,
    ProbeAction, ProgramMetrics, ProgramRecord, ScopeAction, ScopeCandidate, ScopeEvaluator,
    SecretRedactor, ShardConfig, SinkKind, Stage, StateStore, StoppingDecision, ValuationBreakdown,
    ValuationScorer, WorkUnit, WorkUnitStatus, GATEKEEPER_GENESIS_BLAKE3,
};
use lodestone_evidence::{
    generate_signing_key, scrub_for_disclosure, seal_evidence_bundle, signing_key_from_bytes,
    AuthorizedAssetFingerprint, BayesianRiskPropagator, BayesianRiskReport, BlastRadiusCorrelator,
    BlastRadiusQuery, BoresightLateralHint, ChainGraph, ChokePointMinCutAnalyzer,
    ClusterableFinding, CollisionAvoidanceEngine, CollisionCandidate, CollisionVerdict,
    CvdHandoffPackage, CvdHandoffPipeline, CvdPipelineConfig, FindingStormBreaker,
    FingerprintFacet, LabeledFacet, OamGraphExport, PivotRequest, ProgramPortfolioProfile,
    RawEvidenceArtifact, RemediationCutPlan, RootCauseClusterReport, RootCauseClusterer,
    SarifExportOptions, ShapleyChainAttributor, StormBreakerConfig,
    BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED, SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
};
use lodestone_runner::{
    BackoffConfig, BackoffController, BatchLanePartitioner, BatchPartitionPlan, BinaryRegistry,
    DualGcraLimiter, EgressRateController, GcraQuota, PostureDriftEngine, PostureDriftSummary,
    PostureRegressionReport, RawCaptureInput, TargetFootprintClassifier, TargetFootprintInput,
    KNOWN_PASSIVE_BINARIES,
};
use lodestone_scope::{
    canonical_chaos_program_id, decode_seen_hashes_zblob, diff_program_records,
    encode_seen_hashes_zblob, export_caplock_toml, export_lazarus_allow_txt,
    write_caplock_toml_atomic, write_lazarus_scope_atomic, BountyTargetsDataConnector,
    CaplockExportOptions, ChaosProgramWatermark, ChaosPublicDatasetConnector, CompiledScopeAst,
    LocalFixtureConnector, ScopeConnector,
};
use lodestone_store::{
    AssetRecord, AuditLogEntry, ChaosProgramState, DeltaBundleExporter, DeltaBundleImporter,
    DeltaImportReport, JepaCheckpointRecord, LodestoneStore, StoreConfig,
};
use lodestone_valuation::{
    behavioral_species_key, build_context_vector, default_action_info_gain,
    default_action_step_cost, net_payout_from_breakdown, AllocationSlice, AssetKindBucket,
    BanditArmKey, BanditConfig, CandidateJob, CompetitionEngine, CompetitionRaceInput,
    ComplianceStressMartingale, ContextualBandit, CrowdEventKind, EigPolicySummary, EvScorer,
    ExpectedInformationGainPlanner, FdrCertificate, FleetEbhController, FleetHypothesisEValue,
    HypothesisEProcess, JointHypothesisSpec, KnapsackConfig, LagrangianKnapsackScheduler,
    OptimalStoppingTracker, PolicyObservation, RarityExplorationEngine, RarityFeatureProfile,
    RolePolicyMatrixSolver, StepCandidate, StoppingConfig, StoppingKey, TransferPriorEngine,
    ValuePerStepPlanner, WhittleArmClassKey, WhittleRescanIndex, WindowResourceCaps,
    ZombieProgramVerdict, ALL_CLOSED_ACTIONS,
};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, Notify};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use zeroize::Zeroizing;

use crate::config::{pod_profile_slug, LodestoneConfig};
use crate::control_plane::{
    sanitize_boost, summarize_doctor_report, AlertCounts, AlertEngine, AlertEvaluationInput,
    AlertItem, AuthLanesSnapshot, BlastRadiusSnapshot, ChainShapleyClusterSnapshot, ChainsSummary,
    ChaosOverviewSummary, CollisionCheckQuery, CollisionCheckResult, CollisionPivotItem,
    CompetitionRaceSummary, ComplianceStressSummary, ControlPlaneMeta, ControlPlaneSnapshot,
    FindingsReviewSnapshot, FrontiersSnapshot, GatekeeperAndHealthSnapshot,
    GatekeeperStatusSnapshot, HypothesesAndCollisionsSnapshot, OverviewSummary, ProgramControlRow,
    ProgramFocusMode, RankedTargetRow, ScorecardWithFdr, SteeringAction, SteeringCommand,
    SteeringController, SteeringOutcome, StuckProgramObservation, WafStormObservation,
    WorkQueueCounts, MAX_SNAPSHOT_GATEKEEPER_RECEIPTS, STEERING_STATE_FILENAME,
};
use crate::watchdog::{MemoryWatchdog, WatchdogSnapshot};

/// Cache TTL in seconds for `DaemonState::cached_doctor_report`.
const DOCTOR_CACHE_TTL_SECS: i64 = 60;

/// Maximum in-memory `GatekeeperReceipt` window retained before advancing the chain anchor.
const MAX_RETAINED_GATEKEEPER_RECEIPTS: usize = 256;

#[derive(Debug, Clone, Default)]
struct ProgramPostureCounters {
    origins: BTreeSet<String>,
    snapshots_ingested: u64,
    regressions_detected: u64,
    distribution_drifts: u64,
    boiling_frog_alerts: u64,
}

/// Returns `true` if `value` carries control characters, ANSI/bidi escapes, or secret tokens
/// detected by `SecretRedactor` / `scrub_for_disclosure` (evaluated on original case before any
/// lowercasing so case-sensitive rules like `AKIA[A-Z0-9]{16}` are never bypassed).
fn contains_raw_secret_or_control(value: &str) -> bool {
    if value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return true;
    }
    if sanitize_ansi_cwe150(value) != value {
        return true;
    }
    let redactor = SecretRedactor::new();
    if redactor.redact_str(value).1 > 0 || scrub_for_disclosure(value) != value {
        return true;
    }
    if value.contains('_') {
        let mut boundaries: Vec<usize> = Vec::with_capacity(16);
        boundaries.push(0);
        for (idx, _) in value.match_indices('_') {
            boundaries.push(idx);
            boundaries.push(idx + 1);
            if boundaries.len() >= 64 {
                break;
            }
        }
        boundaries.push(value.len());
        boundaries.sort_unstable();
        boundaries.dedup();
        for (i, &start) in boundaries.iter().enumerate() {
            for &end in boundaries.iter().skip(i + 1) {
                if end.saturating_sub(start) >= 12 {
                    if let Some(slice) = value.get(start..end) {
                        if redactor.redact_str(slice).1 > 0 || scrub_for_disclosure(slice) != slice
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

#[derive(Debug, Clone)]
struct GatekeeperReceiptLog {
    anchor_start_seq: u64,
    anchor_prev_blake3: String,
    receipts: VecDeque<GatekeeperReceipt>,
}

impl Default for GatekeeperReceiptLog {
    fn default() -> Self {
        Self {
            anchor_start_seq: 0,
            anchor_prev_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
            receipts: VecDeque::with_capacity(MAX_RETAINED_GATEKEEPER_RECEIPTS),
        }
    }
}

impl GatekeeperReceiptLog {
    fn push(&mut self, receipt: GatekeeperReceipt) {
        if self.receipts.len() >= MAX_RETAINED_GATEKEEPER_RECEIPTS {
            if let Some(evicted) = self.receipts.pop_front() {
                self.anchor_start_seq = evicted.seq.saturating_add(1);
                self.anchor_prev_blake3 = evicted.receipt_blake3;
            }
        }
        self.receipts.push_back(receipt);
    }

    fn verify_chain(&self) -> bool {
        if self.receipts.is_empty() {
            return true;
        }
        let slice: Vec<GatekeeperReceipt> = self.receipts.iter().cloned().collect();
        verify_receipt_chain_from(&slice, self.anchor_start_seq, &self.anchor_prev_blake3)
    }

    fn recent(&self, limit: usize) -> Vec<GatekeeperReceipt> {
        let len = self.receipts.len();
        let skip = len.saturating_sub(limit);
        self.receipts.iter().skip(skip).cloned().collect()
    }
}

/// Live telemetry event broadcast to the embedded SSE dashboard (`/api/events`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryEvent {
    /// Event kind (`"status"`, `"scope_sync"`, `"chaos_sync"`, `"fast_track"`, `"cycle"`, `"watchdog"`).
    pub kind: String,
    /// Human-readable summary message.
    pub message: String,
    /// Structured JSON payload.
    pub payload: serde_json::Value,
    /// UNIX timestamp (seconds).
    pub timestamp_unix: i64,
}

/// Unified host, ProjectDiscovery (16 binaries + `massdns`), and 12-sibling diagnostic report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    /// LODESTONE version.
    pub version: String,
    /// Active hardware pod profile budget.
    pub pod_budget: PodBudget,
    /// Shard assignment.
    pub shard_index: u32,
    /// Total shards.
    pub shard_total: u32,
    /// Live memory watchdog snapshot.
    pub watchdog: WatchdogSnapshot,
    /// Free disk bytes on data directory mount (when readable).
    pub data_dir_writable: bool,
    /// All discovered ProjectDiscovery + passive binaries (`subfinder`, `dnsx`, `httpx`, `nuclei`, etc.).
    pub recon_binaries: BTreeMap<String, AdapterStatus>,
    /// Full 12-repo sibling security suite ecosystem doctor report.
    pub ecosystem: EcosystemDoctorReport,
    /// `bounty-report-studio` CVD readiness status.
    pub cvd_pipeline_status: AdapterStatus,
    /// Zero-auto-submission invariant attestation (always `true`).
    pub zero_auto_submission_enforced: bool,
}

/// Summary returned by a scope sync operation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScopeSyncSummary {
    /// Number of programs ingested/updated.
    pub programs_synced: usize,
    /// Total cryptographic diff events emitted.
    pub delta_events_emitted: usize,
    /// Active/queued work units immediately cancelled by scope removals or exclusions.
    pub work_units_cancelled: u64,
    /// Source connector names invoked.
    pub connectors_used: Vec<String>,
}

/// Summary returned by a Chaos public dataset sync operation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChaosSyncReport {
    /// Aggregated Chaos diff statistics.
    pub stats: ChaosSyncStats,
    /// Number of `DeltaEvent`s emitted into the 20% Fast-Lane.
    pub delta_events_emitted: usize,
    /// True if dry-run index inspection only (no `.zip` archives downloaded).
    pub dry_run: bool,
    /// Number of entries seen in `index.json`.
    pub index_entry_count: usize,
    /// Number of paid (`bounty == true`) entries in `index.json`.
    pub bounty_entry_count: usize,
    /// Number of entries currently reporting `change > 0`.
    pub changed_entry_count: usize,
}

/// Summary returned by seeding Chaos membership hashes from local `boresight`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoresightSeedSummary {
    /// Programs seeded from `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz`.
    pub programs_seeded: usize,
    /// Total scope-cleared subdomains hashed into `chaos_program_state.seen_hashes_zblob`.
    pub subdomains_hashed: u64,
    /// Dirty or out-of-scope lines dropped during seeding.
    pub lines_dropped: u64,
    /// Seed watermark date from `boresight.db` `program_assets.source_updated`.
    pub source_updated: Option<String>,
}

/// Ranked target entry surfaced by `lodestone rank`, UI, and MCP.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedTargetEntry {
    /// Owning program ID.
    pub program_id: String,
    /// Canonical asset identifier.
    pub asset_id: String,
    /// Target stage.
    pub stage: Stage,
    /// Full Tier-0 mathematical valuation breakdown.
    pub breakdown: ValuationBreakdown,
    /// Contextual bandit-adjusted utility (`$/pod-second`).
    pub bandit_utility_per_pod_sec: f64,
    /// Closed-form Collapsing Restless Bandit Whittle rescan urgency multiplier in `[1.0, 3.0]`.
    #[serde(default = "default_whittle_urgency")]
    pub whittle_urgency: f64,
    /// Knapsack allocation slice (`DeltaFastLane`, `ExplorationFloor`, `ExploitationEv`).
    pub allocation_slice: AllocationSlice,
    /// Top recommended CWE archetypes from cross-program transfer engine.
    pub recommended_cwes: Vec<String>,
}

fn default_whittle_urgency() -> f64 {
    1.0
}

/// Per-program compound chain synthesis, Noisy-OR Bayesian risk marginals, Dinic min-cut
/// remediation plan, and optional validated OWASP OAM graph export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgramChainAnalysis {
    /// Owning program identifier.
    pub program_id: String,
    /// Synthesized cross-layer compound chains.
    pub chains: Vec<ChainFinding>,
    /// Exact Noisy-OR Bayesian attack-graph risk propagation report.
    pub bayesian_risk: BayesianRiskReport,
    /// Minimum-effort S-T vertex cut & choke-point ROI remediation plan.
    pub remediation_cut_plan: RemediationCutPlan,
    /// Optional validated OWASP OAM graph export (`--oam`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oam_export: Option<OamGraphExport>,
}

/// Aggregated cross-layer chain, Bayesian risk, and choke-point min-cut report.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChainAnalysisReport {
    /// Per-program analysis entries.
    pub programs: Vec<ProgramChainAnalysis>,
    /// Total compound chains synthesized across all analyzed programs.
    pub total_chains: usize,
}

/// Output of `CausalDeltaRouter::route_causal_delta` (`O(|diff|)` Fast-Lane micro-mission).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FastTrackDispatchReport {
    /// Source delta event ID.
    pub delta_event_id: String,
    /// Owning program ID.
    pub program_id: String,
    /// Count of diff-only targets dispatched into the 20% Delta Fast-Lane.
    pub targets_dispatched: usize,
    /// Count of targets skipped by shard ownership (`jump_consistent_hash`).
    pub skipped_other_shard: usize,
    /// Count of targets denied fail-closed by `CompiledScopeAst`.
    pub denied_scope: usize,
    /// Spawned hypothesis IDs.
    pub spawned_hypothesis_ids: Vec<String>,
    /// Enqueued `WorkUnit` IDs.
    pub enqueued_work_ids: Vec<String>,
    /// Elapsed dispatch latency in milliseconds.
    pub elapsed_ms: u64,
}

/// Summary of one autonomous orchestrator tick.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CycleSummary {
    /// True if skipped due to operator pause or watchdog `>=85%` spawn pause.
    pub skipped_paused: bool,
    /// Expired work leases reclaimed before scheduling.
    pub leases_reclaimed: u64,
    /// Work units executed during this cycle.
    pub work_units_processed: u64,
    /// Work units stopped early by STADS Good-Turing/Chao1 optimal stopping.
    pub stopped_early_stads: u64,
    /// Current pod memory pressure snapshot.
    pub watchdog_usage_pct: f64,
}

/// Report produced by deterministic offline `lodestone replay`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReplayReport {
    /// Number of fixture programs replayed through Scope AST & JCS diffing.
    pub programs_replayed: usize,
    /// Number of delta events emitted deterministically.
    pub delta_events: usize,
    /// Number of ranked jobs scheduled into the Knapsack batch.
    pub scheduled_jobs: usize,
    /// Number of Tier-1 LeJEPA/MPC decisions evaluated offline.
    pub ai_decisions: usize,
}

/// Core orchestrator state shared across daemon loops, CLI commands, Axum UI, and MCP server.
pub struct DaemonState {
    /// Validated LODESTONE configuration.
    pub config: LodestoneConfig,
    /// Dedicated OS-thread SQLite WAL persistence actor.
    pub store: LodestoneStore,
    /// Tiered CPU-first Micro-AI decision router (Tier 0 -> 1 -> 1.5 -> 2 -> 3).
    pub router: Arc<TieredDecisionRouter>,
    /// Local-first Value-of-Escalation tier selector (`Tier 1 -> Tier 2 -> opt-in Tier 3 Frontier`).
    pub tier_selector: Mutex<AdaptiveTierSelector>,
    /// Optional opt-in Tier-3 Frontier API backend (wired ONLY when `[ai.frontier]` succeeds fail-closed checks).
    pub frontier_backend: Option<Arc<FrontierApiBackend>>,
    /// Tier-0 quantitative valuation scorer.
    pub scorer: EvScorer,
    /// Contextual Beta-Gamma + Cholesky LinTS/LinUCB bandit.
    pub bandit: Mutex<ContextualBandit>,
    /// Multidimensional Lagrangian Knapsack budget scheduler.
    pub scheduler: Mutex<LagrangianKnapsackScheduler>,
    /// STADS Good-Turing/Chao1 + Weitzman Pandora's Box optimal stopping tracker.
    pub stopping: Mutex<OptimalStoppingTracker>,
    /// Cross-program Boresight + latent k-NN transfer prior engine.
    pub transfer: Mutex<TransferPriorEngine>,
    /// Closed-form Collapsing Restless Bandit Whittle rescan urgency engine (`arXiv:2007.04432`).
    pub whittle: Mutex<WhittleRescanIndex>,
    /// Fail-closed anti-derailment behavioral gatekeeper enforcing 7 safety invariants.
    pub gatekeeper: Mutex<BehavioralGatekeeper>,
    /// Tamper-evident hash-chained gatekeeper receipt log (`anchor_prev_blake3` + bounded window).
    gatekeeper_receipts: Mutex<GatekeeperReceiptLog>,
    /// Statistical "Less Common Corners First" rarity exploration engine (`1.0..=4.0x`).
    pub rarity: Mutex<RarityExplorationEngine>,
    /// Min-step / max-bounty sequential decision planner (`E[steps]`, `P(reach)`, `VoS`).
    pub step_planner: ValuePerStepPlanner,
    /// Multi-signal prior-art duplicate collision detector & non-colliding pivot advisor.
    pub collision: Mutex<CollisionAvoidanceEngine>,
    /// Frontier 1: First-mover duplicate-race & Empirical-Bayes program SLA-liquidity engine.
    pub competition: Mutex<CompetitionEngine>,
    /// Frontier 2: Passive 6-axis security-posture lattice & Page-Hinkley boiling-frog drift engine.
    pub posture_drift: Mutex<PostureDriftEngine>,
    /// Per-program posture ingestion & origin counters so filtered queries remain exact even on clean snapshots.
    posture_program_stats: Mutex<BTreeMap<String, ProgramPostureCounters>>,
    /// Frontier 3: FIDES-gated cross-program authorized blast-radius correlator & portfolio HHI engine.
    pub blast_radius: Mutex<BlastRadiusCorrelator>,
    /// Program IDs explicitly registered on `blast_radius` so SQLite hydration does not overwrite custom profiles.
    blast_radius_preindexed_programs: Mutex<BTreeSet<String>>,
    /// Explicitly pre-indexed `(program_id, asset_lower) -> facets` preserved & merged into source queries.
    blast_radius_preindexed_assets: Mutex<BTreeMap<(String, String), Vec<LabeledFacet>>>,
    /// Frontier 4a: Information-theoretic multi-hypothesis Expected Information Gain (EIG) planner.
    pub eig_planner: Mutex<ExpectedInformationGainPlanner>,
    /// Frontier 4b: Per-program passive black-box RBAC/ABAC/multi-tenant role-policy matrix solvers.
    pub role_policies: Mutex<BTreeMap<String, RolePolicyMatrixSolver>>,
    /// Frontier 5a: Shapley-value multi-hop chain attribution & Grabisch-Roubens synergy engine.
    pub shapley_attributor: ShapleyChainAttributor,
    /// Frontier 5b: 5-signal causal root-cause minimality clusterer preventing self-duplicates.
    pub root_cause_clusterer: RootCauseClusterer,
    /// Frontier 6a: Wang-Ramdas fleet-wide finite-sample e-BH FDR controller.
    pub ebh_controller: FleetEbhController,
    /// Frontier 6b: Per-hypothesis SAVI ONS test martingales (optional in-memory overrides).
    pub e_processes: Mutex<BTreeMap<String, HypothesisEProcess>>,
    /// Frontier 6c: Passive per-origin compliance stress martingale emitting throttle advisories.
    pub compliance_martingale: Mutex<ComplianceStressMartingale>,
    /// Passive auth footprint classifier (`8` surface kinds, `12` auth mechanisms, `0|1|2` roles).
    pub footprint_classifier: TargetFootprintClassifier,
    /// Shard-scoped 4-lane parallel batch partitioner (`ImmediateUnauth/Credentialed/Queues`).
    pub batch_partitioner: BatchLanePartitioner,
    /// Shared dual-level GCRA rate limiter + respectful adaptive backoff controller.
    pub egress: Arc<EgressRateController>,
    /// Atomic per-bounty steering overrides & non-secret session metadata registry.
    pub steering: Mutex<SteeringController>,
    /// 60-second TTL cached `DoctorReport` avoiding per-tick binary discovery spawns.
    doctor_cache: Arc<Mutex<Option<(i64, DoctorReport)>>>,
    /// Single-flight guard preventing concurrent `DoctorReport` refresh stampedes & cancellation loops.
    doctor_refresh_in_flight: Arc<AtomicBool>,
    /// Broadcast notifier waking callers awaiting an in-flight background `DoctorReport` refresh.
    doctor_refresh_notify: Arc<Notify>,
    /// Initial LeJEPA training step count observed on open (prevents redundant checkpoint writes on exit).
    initial_jepa_steps: u64,
    /// Anti-storm finding deduplicator (`50`/host, `25`/program+rule).
    pub storm_breaker: Mutex<FindingStormBreaker>,
    /// Sibling security suite 12-tool registry.
    pub ecosystem: EcosystemRegistry,
    /// Discovered ProjectDiscovery + passive binaries registry.
    pub binaries: BinaryRegistry,
    /// Cgroup v2/v1/`/proc/meminfo` progressive OOM watchdog.
    pub watchdog: Arc<MemoryWatchdog>,
    /// Live operator pause switch.
    pub paused: AtomicBool,
    /// Cumulative reverse-prompt-injection / Markov tarpit blocks.
    pub tarpit_blocks: AtomicU64,
    /// Broadcast channel feeding live SSE events to `lodestone ui`.
    pub event_tx: broadcast::Sender<TelemetryEvent>,
    /// Cooperative shutdown cancellation token.
    pub cancel: CancellationToken,
}

impl DaemonState {
    /// Opens or initializes all subsystems for `config` (creates `data_dir` & SQLite WAL DB).
    ///
    /// # Errors
    /// Returns an error if configuration validation, directory creation, or SQLite startup fails.
    pub async fn open(config: LodestoneConfig) -> Result<Arc<Self>> {
        config.validate()?;
        std::fs::create_dir_all(&config.data_dir).with_context(|| {
            format!("failed to create data_dir `{}`", config.data_dir.display())
        })?;
        std::fs::create_dir_all(config.scratch_dir())?;
        std::fs::create_dir_all(config.cvd_dir())?;

        let store_cfg = StoreConfig::new(config.db_path(), config.profile).with_shard(config.shard);
        let store = LodestoneStore::open(store_cfg).context("failed to open SQLite WAL store")?;

        let budget = config.pod_budget();
        let mut router_cfg = TieredRouterConfig::default();
        router_cfg.lejepa.seed = config.ai.lejepa_seed;
        router_cfg.tier2_window_budget = budget.ai_window_budget;
        router_cfg.tier3_window_budget = (budget.ai_window_budget * 0.2).max(5.0);
        let mut built_router = TieredDecisionRouter::new(router_cfg);

        // Wire optional Tier 1.5 Laya ONNX loopback sidecar when explicitly enabled.
        if config.ai.enable_tier15_laya {
            match HttpLayaSystemOneDecider::new(&config.ai.laya_endpoint, Duration::from_secs(3)) {
                Ok(decider) => {
                    built_router = built_router.with_tier15_decider(Arc::new(decider));
                }
                Err(err) => {
                    warn!(error = %err, endpoint = %config.ai.laya_endpoint, "Tier 1.5 Laya decider unavailable; continuing with Tier 0+1");
                }
            }
        }

        // Wire optional Tier 2 local micro-SLM backend (ASMIE CLI or loopback OpenAI-compat).
        let mut tier2_wired = false;
        if config.ai.enable_tier2_asmie {
            if let Some(model_path) = &config.ai.asmie_model_path {
                let candidate_bin = config
                    .suite_root()
                    .join("asmie")
                    .join("target")
                    .join("release")
                    .join("asmie-cli");
                let threads = budget.tokio_worker_threads.max(1) as u32;
                match AsmieCliBackend::new(
                    candidate_bin,
                    model_path,
                    Duration::from_secs(15),
                    threads,
                ) {
                    Ok(backend) => {
                        built_router = built_router.with_tier2_backend(Arc::new(backend));
                        tier2_wired = true;
                    }
                    Err(err) => {
                        warn!(error = %err, "Tier 2 ASMIE backend unavailable; falling back cleanly");
                    }
                }
            }
        }
        if !tier2_wired {
            if let Some(base_url) = &config.ai.openai_compat_url {
                let model = config
                    .ai
                    .openai_compat_model
                    .clone()
                    .unwrap_or_else(|| "local-micro-slm".to_owned());
                let oa_cfg = OpenAiCompatConfig {
                    base_url: base_url.clone(),
                    model,
                    tier: AiTier::Tier2MicroSlm,
                    timeout: Duration::from_secs(15),
                    api_key: None,
                    allow_remote_tier3: false,
                    allowed_remote_host: None,
                };
                match OpenAiCompatBackend::new(oa_cfg) {
                    Ok(backend) => {
                        built_router = built_router.with_tier2_backend(Arc::new(backend));
                        tier2_wired = true;
                    }
                    Err(err) => {
                        warn!(error = %err, url = %base_url, "Tier 2 loopback OpenAI-compat backend rejected/unavailable; falling back to Tier 0+1");
                    }
                }
            }
        }

        // Wire optional Tier 3 Frontier API backend (`[ai.frontier]`) fail-closed when explicitly configured.
        let mut frontier_backend: Option<Arc<FrontierApiBackend>> = None;
        let mut tier3_wired = false;
        if let Some(ref fcfg) = config.ai.frontier {
            let mut effective_fcfg = fcfg.clone();
            effective_fcfg.allow_remote_tier3 =
                config.ai.allow_remote_tier3 && fcfg.allow_remote_tier3;
            match FrontierApiBackend::from_env(effective_fcfg) {
                Ok(backend) => {
                    let shared = Arc::new(backend);
                    let as_trait: Arc<dyn StructuredLlmBackend> = shared.clone();
                    built_router = built_router.with_tier3_backend(as_trait);
                    frontier_backend = Some(shared);
                    tier3_wired = true;
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        provider = fcfg.provider.as_str(),
                        "Tier 3 [ai.frontier] backend inactive/rejected fail-closed; continuing gracefully offline on local tiers"
                    );
                }
            }
        }

        // Fallback legacy Tier 3 remote deep-review backend ONLY on explicit opt-in when [ai.frontier] is not active.
        if !tier3_wired && config.ai.allow_remote_tier3 {
            if let Some(base_url) = &config.ai.openai_compat_url {
                let remote_host = extract_host_from_url(base_url);
                let api_key = std::env::var("LODESTONE_TIER3_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .map(RedactedApiKey::new);
                let model = config
                    .ai
                    .openai_compat_model
                    .clone()
                    .unwrap_or_else(|| "tier3-review".to_owned());
                let oa_cfg = OpenAiCompatConfig {
                    base_url: base_url.clone(),
                    model,
                    tier: AiTier::Tier3DeepReview,
                    timeout: Duration::from_secs(30),
                    api_key,
                    allow_remote_tier3: true,
                    allowed_remote_host: remote_host,
                };
                match OpenAiCompatBackend::new(oa_cfg) {
                    Ok(backend) => {
                        built_router = built_router.with_tier3_backend(Arc::new(backend));
                        tier3_wired = true;
                    }
                    Err(err) => {
                        warn!(error = %err, url = %base_url, "Tier 3 remote backend rejected/unavailable; continuing offline");
                    }
                }
            }
        }

        let selector_cfg = AdaptiveTierConfig {
            tier2_available: tier2_wired,
            frontier_available: tier3_wired,
            ..AdaptiveTierConfig::default()
        };
        let tier_selector = Mutex::new(AdaptiveTierSelector::new(selector_cfg));

        let router = Arc::new(built_router);

        // Restore persisted LeJEPA checkpoint if present.
        if let Ok(Some(ckpt)) = store.latest_jepa_checkpoint().await {
            if let Err(err) = router.world_model().write().load_bytes(&ckpt.weights_zblob) {
                warn!(error = %err, "ignoring corrupt/incompatible LeJEPA checkpoint; starting fresh");
            }
        }
        let initial_jepa_steps = router.world_model().read().train_steps();

        let scorer = EvScorer::new(config.valuation.ev.clone());
        let bandit_cfg = BanditConfig {
            rng_seed: config.valuation.bandit_seed,
            ..BanditConfig::default()
        };
        let shard_label = format!("shard:{}/{}", config.shard.index, config.shard.total);
        let bandit = Mutex::new(ContextualBandit::new(shard_label, bandit_cfg));
        let scheduler = Mutex::new(LagrangianKnapsackScheduler::new(KnapsackConfig::default()));
        let stopping = Mutex::new(OptimalStoppingTracker::new(StoppingConfig::default()));
        let transfer = Mutex::new(TransferPriorEngine::default());
        let whittle = Mutex::new(WhittleRescanIndex::default());
        let gatekeeper = Mutex::new(BehavioralGatekeeper::with_defaults());
        let gatekeeper_receipts = Mutex::new(GatekeeperReceiptLog::default());
        let rarity = Mutex::new(RarityExplorationEngine::default());
        let step_planner = ValuePerStepPlanner::default();
        let collision = Mutex::new(CollisionAvoidanceEngine::new());
        let competition = Mutex::new(CompetitionEngine::default());
        let posture_drift = Mutex::new(PostureDriftEngine::default());
        let posture_program_stats = Mutex::new(BTreeMap::new());
        let blast_radius = Mutex::new(BlastRadiusCorrelator::new());
        let blast_radius_preindexed_programs = Mutex::new(BTreeSet::new());
        let blast_radius_preindexed_assets = Mutex::new(BTreeMap::new());
        let eig_planner = Mutex::new(ExpectedInformationGainPlanner::default());
        let role_policies = Mutex::new(BTreeMap::new());
        let shapley_attributor = ShapleyChainAttributor::new();
        let root_cause_clusterer = RootCauseClusterer::new();
        let ebh_controller = FleetEbhController::default();
        let e_processes = Mutex::new(BTreeMap::new());
        let compliance_martingale = Mutex::new(ComplianceStressMartingale::default());
        let footprint_classifier = TargetFootprintClassifier::default();
        let batch_partitioner = BatchLanePartitioner::new();
        let pod_rps = budget.pod_max_rps.max(1.0);
        let pod_burst = (pod_rps.ceil() as u32).max(2);
        let egress = Arc::new(EgressRateController::new(
            DualGcraLimiter::new(
                GcraQuota::new(pod_rps.min(10.0), pod_burst.min(20)),
                GcraQuota::new(5.0, 10),
                Some(GcraQuota::new(pod_rps, pod_burst)),
            ),
            BackoffController::new(BackoffConfig::default()),
        ));
        let steering_path = config.data_dir.join(STEERING_STATE_FILENAME);
        let steering_ctrl = SteeringController::load_or_default(steering_path)
            .context("failed to load steering-state.json")?;
        for (pid, st) in steering_ctrl.all_programs() {
            if let Some(rps) = st.rps_cap_override.filter(|v| v.is_finite() && *v > 0.0) {
                let policy_ceil = store
                    .get_program(pid)
                    .await
                    .ok()
                    .flatten()
                    .map(|p| p.policy.max_rps.max(0.1));
                let effective = match policy_ceil {
                    Some(ceil) => rps.clamp(0.1, ceil),
                    None => rps.max(0.1),
                };
                let burst = (effective.ceil() as u32).max(1);
                egress
                    .gcra
                    .set_program_quota(pid, GcraQuota::new(effective, burst));
            }
        }
        let steering = Mutex::new(steering_ctrl);
        let doctor_cache = Arc::new(Mutex::new(None));
        let doctor_refresh_in_flight = Arc::new(AtomicBool::new(false));
        let doctor_refresh_notify = Arc::new(Notify::new());
        let storm_breaker = Mutex::new(FindingStormBreaker::with_config(
            StormBreakerConfig::default(),
        ));

        let ecosystem = EcosystemRegistry::new(EcosystemConfig::with_root(config.suite_root()));
        let binaries = BinaryRegistry::discover_default();
        let watchdog = Arc::new(MemoryWatchdog::new(
            budget.ram_limit_mib,
            Duration::from_millis(config.runtime.watchdog_poll_ms),
        ));
        let paused = AtomicBool::new(config.runtime.pause_on_start);
        let (event_tx, _) = broadcast::channel(256);

        Ok(Arc::new(Self {
            config,
            store,
            router,
            tier_selector,
            frontier_backend,
            scorer,
            bandit,
            scheduler,
            stopping,
            transfer,
            whittle,
            gatekeeper,
            gatekeeper_receipts,
            rarity,
            step_planner,
            collision,
            competition,
            posture_drift,
            posture_program_stats,
            blast_radius,
            blast_radius_preindexed_programs,
            blast_radius_preindexed_assets,
            eig_planner,
            role_policies,
            shapley_attributor,
            root_cause_clusterer,
            ebh_controller,
            e_processes,
            compliance_martingale,
            footprint_classifier,
            batch_partitioner,
            egress,
            steering,
            doctor_cache,
            doctor_refresh_in_flight,
            doctor_refresh_notify,
            initial_jepa_steps,
            storm_breaker,
            ecosystem,
            binaries,
            watchdog,
            paused,
            tarpit_blocks: AtomicU64::new(0),
            event_tx,
            cancel: CancellationToken::new(),
        }))
    }

    /// Loads or generates an Ed25519 signing key persisted under `<data_dir>/lodestone-signing.key`
    /// (`0o600` on Unix) for evidence sealing and fleet delta sync.
    ///
    /// Fails closed on symlinks, non-regular files, or Unix file permissions wider than `0o600`,
    /// and zeroizes all temporary key buffers on drop.
    ///
    /// # Errors
    /// Returns an error on filesystem I/O, insecure permissions, symlink detection, or malformed key bytes.
    pub fn load_or_create_signing_key(&self) -> Result<SigningKey> {
        let key_path = self.config.signing_key_path();
        match std::fs::symlink_metadata(&key_path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    anyhow::bail!(
                        "refusing to load non-regular file or symlink `{}` as lodestone-signing.key",
                        key_path.display()
                    );
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mode = meta.permissions().mode() & 0o777;
                    if (mode & 0o077) != 0 {
                        anyhow::bail!(
                            "refusing to load `{}` with insecure permissions {:04o} (must have no group/other bits; expected 0600)",
                            key_path.display(),
                            mode
                        );
                    }
                }
                let hex_raw = Zeroizing::new(std::fs::read_to_string(&key_path)?);
                let bytes = Zeroizing::new(
                    hex::decode(hex_raw.trim()).context("invalid hex in lodestone-signing.key")?,
                );
                if bytes.len() != 32 {
                    anyhow::bail!("lodestone-signing.key must decode to 32 bytes");
                }
                let mut arr = Zeroizing::new([0_u8; 32]);
                arr.copy_from_slice(&bytes);
                return Ok(signing_key_from_bytes(&arr));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "failed to inspect signing key metadata `{}`",
                        key_path.display()
                    )
                });
            }
        }

        let sk = generate_signing_key();
        let sk_bytes = Zeroizing::new(sk.to_bytes());
        let hex_encoded = Zeroizing::new(hex::encode(sk_bytes.as_slice()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&key_path)
                .with_context(|| {
                    format!(
                        "failed to atomically create 0600 signing key `{}`",
                        key_path.display()
                    )
                })?;
            file.write_all(hex_encoded.as_bytes())?;
            file.sync_all()?;
        }
        #[cfg(not(unix))]
        {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&key_path)?;
            file.write_all(hex_encoded.as_bytes())?;
            file.sync_all()?;
        }
        Ok(sk)
    }

    /// Emits a structured live telemetry event to SSE subscribers.
    pub fn publish_event(
        &self,
        kind: &str,
        message: impl Into<String>,
        payload: serde_json::Value,
    ) {
        let _ = self.event_tx.send(TelemetryEvent {
            kind: kind.to_owned(),
            message: message.into(),
            payload,
            timestamp_unix: now_unix_secs(),
        });
    }

    /// Pauses autonomous work scheduling cleanly.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
        self.publish_event(
            "status",
            "daemon paused by operator",
            serde_json::json!({"paused": true}),
        );
    }

    /// Resumes autonomous work scheduling.
    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
        self.publish_event(
            "status",
            "daemon resumed by operator",
            serde_json::json!({"paused": false}),
        );
    }

    /// Returns `true` if the daemon is currently paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    /// Persists the current LeJEPA checkpoint when training steps advanced, flushes batched
    /// writes, and cleanly closes SQLite.
    ///
    /// # Errors
    /// Returns an error if checkpoint serialization or store shutdown fails.
    pub async fn graceful_shutdown(&self) -> Result<()> {
        self.cancel.cancel();
        let maybe_ckpt = {
            let wm = self.router.world_model();
            let guard = wm.read();
            let step_count = guard.train_steps();
            if step_count > 0 && step_count != self.initial_jepa_steps {
                Some((guard.save_bytes(), step_count))
            } else {
                None
            }
        };
        if let Some((weights_zblob, step_count)) = maybe_ckpt {
            let crc32 = lodestone_ai::crc32_ieee(&weights_zblob);
            let now = now_unix_secs();
            let ckpt = JepaCheckpointRecord {
                checkpoint_id: format!("jepa_{step_count}_{now}"),
                model_version: "lejepa-v1".to_owned(),
                step_count,
                loss_ema: 0.0,
                crc32,
                weights_zblob,
                metrics_json: "{}".to_owned(),
                created_at: now,
                updated_at: now,
            };
            let _ = self.store.enqueue_jepa_checkpoint(ckpt).await;
        }
        let _ = self.store.flush_batched().await;
        let _ = self.store.checkpoint_passive().await;
        self.store.shutdown().await?;
        Ok(())
    }

    /// Scrubs secrets from a persisted [`Finding`] (`target_url`, `title`, and `redacted_evidence`)
    /// via [`SecretRedactor`].
    #[must_use]
    pub fn redact_finding(mut finding: Finding) -> Finding {
        let redactor = SecretRedactor::new();
        finding.target_url = redactor.redact_str(&finding.target_url).0;
        finding.title = redactor.redact_str(&finding.title).0;
        finding.redacted_evidence = redactor.redact_str(&finding.redacted_evidence).0;
        finding
    }

    /// Lists findings from SQLite and scrubs every `target_url`, `title`, and `redacted_evidence`
    /// through [`SecretRedactor`] before returning them to CLI, MCP, UI, or TUI callers.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn list_redacted_findings(
        &self,
        program_id: Option<&str>,
        status: Option<FindingStatus>,
        limit: usize,
    ) -> Result<Vec<Finding>> {
        let redactor = SecretRedactor::new();
        let mut findings = self.store.list_findings(program_id, status, limit).await?;
        for f in &mut findings {
            f.target_url = redactor.redact_str(&f.target_url).0;
            f.title = redactor.redact_str(&f.title).0;
            f.redacted_evidence = redactor.redact_str(&f.redacted_evidence).0;
        }
        Ok(findings)
    }

    /// Loads a single finding by `finding_key` and scrubs secrets through [`SecretRedactor`].
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn get_redacted_finding(&self, finding_key: &str) -> Result<Option<Finding>> {
        Ok(self
            .store
            .get_finding(finding_key)
            .await?
            .map(Self::redact_finding))
    }

    /// Returns a snapshot of the local-first Value-of-Escalation [`AdaptiveTierSelector`].
    #[must_use]
    pub fn adaptive_selector_summary(&self) -> AdaptiveSelectorSummary {
        self.tier_selector.lock().summary()
    }

    /// Returns cumulative usage and egress-redaction counters if a `[ai.frontier]` backend is active.
    #[must_use]
    pub fn frontier_usage(&self) -> Option<FrontierUsageSnapshot> {
        self.frontier_backend.as_ref().map(|b| b.usage_snapshot())
    }

    fn all_doctor_binary_names() -> Vec<&'static str> {
        let mut all_bins: Vec<&'static str> = KNOWN_PASSIVE_BINARIES.to_vec();
        for extra in [
            "httpx",
            "tlsx",
            "katana",
            "naabu",
            "nuclei",
            "interactsh-client",
            "alterx",
            "shuffledns",
            "urlfinder",
            "cvemap",
            "mapcidr",
            "cdncheck",
            "massdns",
        ] {
            if !all_bins.contains(&extra) {
                all_bins.push(extra);
            }
        }
        all_bins
    }

    fn fast_doctor_fallback(&self, watchdog: WatchdogSnapshot) -> DoctorReport {
        let all_bins = Self::all_doctor_binary_names();
        let discovered =
            BinaryRegistry::discover_in_dirs(BinaryRegistry::standard_search_dirs(), &all_bins);
        let mut recon_binaries = BTreeMap::new();
        for bin in all_bins {
            recon_binaries.insert(bin.to_owned(), discovered.adapter_status(bin));
        }
        let cvd_pipeline_status = AdapterStatus::DegradedNative {
            reason: if self.config.ecosystem.bounty_studio_cli.is_file() {
                "probing Node.js >=20 & bounty-report-studio readiness in background...".to_owned()
            } else {
                "bounty-report-studio CLI not detected".to_owned()
            },
        };
        let mut tools = BTreeMap::new();
        let sibling_ids = [
            self.ecosystem.asmie.tool_id(),
            self.ecosystem.boresight.tool_id(),
            self.ecosystem.bounty_studio.tool_id(),
            self.ecosystem.bulkhead.tool_id(),
            self.ecosystem.caisson.tool_id(),
            self.ecosystem.caplock.tool_id(),
            self.ecosystem.ironforge.tool_id(),
            self.ecosystem.lazarus.tool_id(),
            self.ecosystem.lazarus_gym.tool_id(),
            self.ecosystem.metamorph.tool_id(),
            self.ecosystem.shearwall.tool_id(),
            self.ecosystem.proofrig.tool_id(),
        ];
        for id in sibling_ids {
            tools.insert(
                id.to_owned(),
                AdapterStatus::DegradedNative {
                    reason: "probing sibling suite in background...".to_owned(),
                },
            );
        }
        let ecosystem = EcosystemDoctorReport {
            suite_root: self.ecosystem.suite_root().to_path_buf(),
            pinned_python: lodestone_bridges::pinned_python3_path(),
            tools,
            metadata: BTreeMap::new(),
            diagnostics: Vec::new(),
        };
        DoctorReport {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            pod_budget: self.config.pod_budget(),
            shard_index: self.config.shard.index,
            shard_total: self.config.shard.total,
            watchdog,
            data_dir_writable: std::fs::create_dir_all(&self.config.data_dir).is_ok(),
            recon_binaries,
            ecosystem,
            cvd_pipeline_status,
            zero_auto_submission_enforced: lodestone_evidence::ZERO_AUTO_SUBMISSION_ENFORCED,
        }
    }

    async fn compute_doctor_report(
        config: LodestoneConfig,
        ecosystem: EcosystemRegistry,
        watchdog: Arc<MemoryWatchdog>,
    ) -> DoctorReport {
        let all_bins = Self::all_doctor_binary_names();
        let cvd = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: config.ecosystem.bounty_studio_cli.clone(),
            ..CvdPipelineConfig::default()
        });
        let (discovered, eco_report, wd_snap, cvd_pipeline_status) = tokio::join!(
            BinaryRegistry::discover_with_versions(
                BinaryRegistry::standard_search_dirs(),
                &all_bins
            ),
            ecosystem.doctor(),
            watchdog.evaluate_once(None),
            cvd.check_readiness()
        );
        let mut recon_binaries = BTreeMap::new();
        for bin in all_bins {
            recon_binaries.insert(bin.to_owned(), discovered.adapter_status(bin));
        }
        let data_dir_writable = std::fs::create_dir_all(&config.data_dir).is_ok();

        DoctorReport {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            pod_budget: config.pod_budget(),
            shard_index: config.shard.index,
            shard_total: config.shard.total,
            watchdog: wd_snap,
            data_dir_writable,
            recon_binaries,
            ecosystem: eco_report,
            cvd_pipeline_status,
            zero_auto_submission_enforced: lodestone_evidence::ZERO_AUTO_SUBMISSION_ENFORCED,
        }
    }

    /// Runs comprehensive host diagnostics across all 16 PD binaries + `massdns`, all 12
    /// sibling security suite tools, cgroup memory watchdog, and `bounty-report-studio`.
    pub async fn doctor_report(&self) -> DoctorReport {
        let report = Self::compute_doctor_report(
            self.config.clone(),
            self.ecosystem.clone(),
            self.watchdog.clone(),
        )
        .await;
        *self.doctor_cache.lock() = Some((now_unix_secs(), report.clone()));
        report
    }

    /// Synchronizes authorized program scopes from local fixtures and (unless `offline_only`)
    /// enabled public connectors (`BountyTargetsData`), atomically persisting snapshots and
    /// cancelling work on removed/excluded assets.
    ///
    /// # Errors
    /// Returns an error if fixture loading or store swap fails.
    pub async fn sync_scopes(&self, offline_only: bool) -> Result<ScopeSyncSummary> {
        let mut summary = ScopeSyncSummary::default();
        let mut incoming_programs: Vec<ProgramRecord> = Vec::new();

        for fixture_path in &self.config.scope.local_fixture_paths {
            let connector = LocalFixtureConnector::from_file(fixture_path.clone());
            let mut state = lodestone_scope::FeedFetchState::default();
            if let lodestone_scope::FeedFetchResult::Updated(progs) =
                connector.fetch_programs(&mut state).await?
            {
                incoming_programs.extend(progs);
                summary
                    .connectors_used
                    .push(format!("local_fixture:{}", fixture_path.display()));
            }
        }

        if !offline_only && self.config.scope.enable_bounty_targets_data {
            if let Ok(connector) = BountyTargetsDataConnector::new(Duration::from_secs(20)) {
                let mut state = lodestone_scope::FeedFetchState::default();
                match connector.fetch_programs(&mut state).await {
                    Ok(lodestone_scope::FeedFetchResult::Updated(progs)) => {
                        incoming_programs.extend(progs);
                        summary.connectors_used.push("bounty_targets_data".into());
                    }
                    Ok(lodestone_scope::FeedFetchResult::NotModified) => {
                        summary
                            .connectors_used
                            .push("bounty_targets_data(304)".into());
                    }
                    Err(err) => {
                        warn!(error = %err, "BountyTargetsDataConnector fetch failed; continuing gracefully");
                    }
                }
            }
        }

        let now = now_unix_secs();
        for prog in incoming_programs {
            if self.config.scope.paid_bounty_only && !prog.offers_bounty {
                continue;
            }
            let prev = self.store.get_program(&prog.program_id).await?;
            let deltas = match prev.as_ref() {
                Some(old) => diff_program_records(Some(old), &prog, now),
                None => vec![DeltaEvent {
                    event_id: format!(
                        "evt_{}",
                        &blake3_hex(
                            format!("launch:{}:{}", prog.program_id, prog.scope_blake3).as_bytes()
                        )[..24]
                    ),
                    program_id: prog.program_id.clone(),
                    kind: DeltaEventKind::ProgramLaunched,
                    canonical_key: prog.program_id.clone(),
                    detail_json: serde_json::json!({"offers_bounty": prog.offers_bounty})
                        .to_string(),
                    detected_at_unix: now,
                }],
            };
            let delta_count = deltas.len();
            let rarity_prog = prog.clone();
            let is_new_program = prev.is_none();
            let swap = self
                .store
                .scope_snapshot_swap(prog, deltas, Vec::new())
                .await?;
            let inc_count = rarity_prog.includes.len().max(1) as u32;
            for inc in rarity_prog.includes.iter().take(16) {
                self.observe_target_rarity(&rarity_prog, &inc.canonical, inc_count);
            }
            if is_new_program {
                self.competition.lock().record_crowd_event(
                    &rarity_prog.program_id,
                    CrowdEventKind::ProgramLaunch,
                    now,
                );
            } else if delta_count > 0 {
                self.competition.lock().record_crowd_event(
                    &rarity_prog.program_id,
                    CrowdEventKind::ScopeExpansion,
                    now,
                );
            }
            summary.programs_synced += 1;
            summary.delta_events_emitted += delta_count;
            summary.work_units_cancelled += swap.work_units_cancelled;
        }

        self.publish_event(
            "scope_sync",
            format!(
                "synced {} programs ({} deltas, {} cancelled)",
                summary.programs_synced, summary.delta_events_emitted, summary.work_units_cancelled
            ),
            serde_json::to_value(&summary).unwrap_or_default(),
        );
        Ok(summary)
    }

    /// Synchronizes tracked programs against `https://chaos-data.projectdiscovery.io/index.json`
    /// (or an offline JSON index fixture) with zip-bomb-safe incremental streaming diffing.
    ///
    /// # Errors
    /// Returns an error on network/fixture failure or SQLite write failure.
    pub async fn sync_chaos(
        &self,
        dry_run: bool,
        offline_index_fixture: Option<&Path>,
    ) -> Result<ChaosSyncReport> {
        let entries: Vec<ChaosIndexEntry> = if let Some(path) = offline_index_fixture {
            let raw = std::fs::read_to_string(path)?;
            serde_json::from_str(&raw)?
        } else {
            if !self.config.scope.enable_chaos_public {
                info!("Chaos public dataset sync skipped: scope.enable_chaos_public is false");
                return Ok(ChaosSyncReport {
                    dry_run,
                    ..ChaosSyncReport::default()
                });
            }
            let connector = ChaosPublicDatasetConnector::new(Duration::from_secs(20))
                .context("failed to build ChaosPublicDatasetConnector")?;
            match connector.fetch_index(None, None).await? {
                lodestone_scope::ChaosIndexFetch::NotModified => Vec::new(),
                lodestone_scope::ChaosIndexFetch::Updated { entries, .. } => entries,
            }
        };

        let bounty_entry_count = entries.iter().filter(|e| e.bounty).count();
        let changed_entry_count = entries.iter().filter(|e| e.change > 0).count();
        let index_entry_count = entries.len();

        if dry_run || offline_index_fixture.is_some() {
            let report = ChaosSyncReport {
                stats: ChaosSyncStats {
                    index_entries_seen: index_entry_count as u64,
                    ..ChaosSyncStats::default()
                },
                delta_events_emitted: 0,
                dry_run: true,
                index_entry_count,
                bounty_entry_count,
                changed_entry_count,
            };
            return Ok(report);
        }

        let connector = ChaosPublicDatasetConnector::new(Duration::from_secs(30))?;
        self.sync_chaos_with_connector(&connector, &entries).await
    }

    /// Streams tracked Chaos `.zip` archives using an explicit [`ChaosPublicDatasetConnector`]
    /// (enabling deterministic loopback-server integration tests alongside production sync).
    ///
    /// # Errors
    /// Returns an error on network/ZIP validation failure or SQLite write failure.
    pub async fn sync_chaos_with_connector(
        &self,
        connector: &ChaosPublicDatasetConnector,
        entries: &[ChaosIndexEntry],
    ) -> Result<ChaosSyncReport> {
        let bounty_entry_count = entries.iter().filter(|e| e.bounty).count();
        let changed_entry_count = entries.iter().filter(|e| e.change > 0).count();
        let index_entry_count = entries.len();

        let programs = self.store.list_programs().await?;
        let mut ast_map: BTreeMap<String, (ProgramRecord, CompiledScopeAst)> = BTreeMap::new();
        for p in programs {
            let ast = CompiledScopeAst::from_program(&p);
            ast_map.insert(p.program_id.clone(), (p, ast));
        }
        let stored_states = self.store.list_chaos_program_states().await?;
        let mut watermarks: BTreeMap<String, ChaosProgramWatermark> = stored_states
            .into_iter()
            .map(|s| {
                (
                    s.program_id.clone(),
                    ChaosProgramWatermark {
                        program_id: s.program_id,
                        chaos_name: s.chaos_name,
                        chaos_url: s.chaos_url,
                        etag: s.etag,
                        last_modified: s.last_modified,
                        last_updated: s.last_updated,
                        last_count: s.last_count,
                        seen_hashes_zblob: s.seen_hashes_zblob,
                    },
                )
            })
            .collect();

        let now = now_unix_secs();
        let (events, stats) = {
            let tracked: BTreeMap<String, (&ProgramRecord, &CompiledScopeAst)> = ast_map
                .iter()
                .map(|(k, (p, a))| (k.clone(), (p, a)))
                .collect();
            connector
                .sync_tracked_programs(
                    entries,
                    &tracked,
                    &mut watermarks,
                    self.config.pod_budget(),
                    now,
                )
                .await?
        };

        for wm in watermarks.into_values() {
            let state = ChaosProgramState {
                program_id: wm.program_id,
                chaos_name: wm.chaos_name,
                chaos_url: wm.chaos_url,
                etag: wm.etag,
                last_modified: wm.last_modified,
                last_updated: wm.last_updated,
                last_count: wm.last_count,
                seen_hashes_zblob: wm.seen_hashes_zblob,
                updated_at: now,
            };
            self.store.swap_chaos_program_state(state).await?;
        }

        // Persist emitted Chaos DeltaEvents atomically without creating redundant scope_snapshots.
        self.persist_chaos_delta_events(&events).await?;

        for ev in &events {
            if matches!(ev.kind, DeltaEventKind::SubdomainNewlyResolved)
                && self
                    .config
                    .shard
                    .owns_asset(&ev.program_id, &ev.canonical_key)
            {
                let asset = AssetRecord {
                    asset_id: AssetRecord::deterministic_id(&ev.program_id, &ev.canonical_key),
                    program_id: ev.program_id.clone(),
                    canonical_value: ev.canonical_key.clone(),
                    asset_kind: "fqdn".into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    active: true,
                    first_seen_at: now,
                    last_seen_at: now,
                    metadata_json: r#"{"source":"chaos_public"}"#.into(),
                    updated_at: now,
                };
                self.store.upsert_asset(asset).await?;
            }
        }

        let report = ChaosSyncReport {
            stats,
            delta_events_emitted: events.len(),
            dry_run: false,
            index_entry_count,
            bounty_entry_count,
            changed_entry_count,
        };
        self.publish_event(
            "chaos_sync",
            format!(
                "Chaos sync streamed {} archives ({} new subdomains)",
                report.stats.archives_streamed, report.stats.new_subdomains_emitted
            ),
            serde_json::to_value(&report).unwrap_or_default(),
        );
        Ok(report)
    }

    /// Persists emitted Chaos [`DeltaEvent`]s directly via `store.insert_delta_events`
    /// (avoiding spurious `scope_snapshots` bloat).
    async fn persist_chaos_delta_events(&self, events: &[DeltaEvent]) -> Result<usize> {
        if events.is_empty() {
            return Ok(0);
        }
        let inserted = self.store.insert_delta_events(events.to_vec()).await?;
        Ok(inserted as usize)
    }

    /// Cold-start seeds `chaos_program_state.seen_hashes_zblob` directly from local `boresight`
    /// `<BORESIGHT_DATA_DIR>/subdomains/<handle>.txt.gz` without copying files on disk (`#25`).
    ///
    /// # Errors
    /// Returns an error if `boresight` data paths cannot be read or SQLite swap fails.
    pub async fn seed_chaos_from_boresight(
        &self,
        handle_filter: Option<&str>,
    ) -> Result<BoresightSeedSummary> {
        let (default_data_dir, default_db_path) =
            resolve_boresight_data_paths(&self.config.suite_root());
        let data_dir = self
            .config
            .ecosystem
            .boresight_data_dir
            .clone()
            .unwrap_or(default_data_dir);
        let db_path = self
            .config
            .ecosystem
            .boresight_db
            .clone()
            .unwrap_or(default_db_path);
        let seeder = BoresightChaosSeeder::new(data_dir, db_path);
        let summaries = seeder.list_program_assets()?;
        let programs = self.store.list_programs().await?;
        let mut ast_by_id: BTreeMap<String, CompiledScopeAst> = BTreeMap::new();
        for p in &programs {
            ast_by_id.insert(p.program_id.clone(), CompiledScopeAst::from_program(p));
        }

        let mut out = BoresightSeedSummary::default();
        let now = now_unix_secs();

        for item in summaries {
            if let Some(filter) = handle_filter {
                if !item.handle.eq_ignore_ascii_case(filter) {
                    continue;
                }
            }
            let program_id = format!("hackerone:{}", item.handle.to_ascii_lowercase());
            let scope_ref = ast_by_id.get(&program_id).map(|a| a as &dyn ScopeEvaluator);
            let seeded = match seeder.seed_handle(&item.handle, scope_ref) {
                Ok(res) => res,
                Err(_) => continue,
            };

            let state = ChaosProgramState {
                program_id: program_id.clone(),
                chaos_name: item.handle.clone(),
                chaos_url: format!(
                    "https://chaos-data.projectdiscovery.io/{}.zip",
                    item.handle.to_ascii_lowercase()
                ),
                etag: None,
                last_modified: None,
                last_updated: seeded
                    .source_updated
                    .clone()
                    .unwrap_or_else(|| "1970-01-01".to_owned()),
                last_count: seeded.unique_hashes_count,
                seen_hashes_zblob: seeded.seen_hashes_zblob,
                updated_at: now,
            };
            self.store.swap_chaos_program_state(state).await?;
            out.programs_seeded += 1;
            out.subdomains_hashed += seeded.unique_hashes_count;
            out.lines_dropped += seeded.dirty_lines_dropped + seeded.out_of_scope_dropped;
            if out.source_updated.is_none() {
                out.source_updated = seeded.source_updated;
            }
        }
        Ok(out)
    }

    /// Computes ranked EV/Bandit/Knapsack targets across all persisted programs and assets,
    /// applying live per-program steering overrides (`Paused`, `Muted`, `BoostPriority`,
    /// `PinFastLane`, `ProgramFocusMode`), `WhittleRescanIndex`, and `RarityExplorationEngine`.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn rank_targets(&self, limit: usize) -> Result<Vec<RankedTargetEntry>> {
        let enriched = self.rank_targets_enriched(limit).await?;
        Ok(enriched.into_iter().map(|r| r.entry).collect())
    }

    /// Computes fully enriched target rankings combining Tier-0 EV, Contextual Bandit,
    /// `WhittleRescanIndex`, `RarityExplorationEngine`, `ValuePerStepPlanner`
    /// (`E[steps]`, `P(reach)`, `VoS`), and `CollisionAvoidanceEngine` verdicts.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn rank_targets_enriched(&self, limit: usize) -> Result<Vec<RankedTargetRow>> {
        let programs = self.store.list_programs().await?;
        let now = now_unix_secs();
        let budget = self.config.pod_budget();
        let caps = WindowResourceCaps::from_pod_budget(
            &budget,
            self.config.valuation.scheduling_window_secs,
        );
        let mode = self.config.valuation.resolved_explore_mode();

        let (steering_snapshot, sessions_snapshot) = {
            let guard = self.steering.lock();
            (guard.all_programs().clone(), guard.sessions().clone())
        };

        let mut candidates = Vec::new();
        let mut rps_caps = BTreeMap::new();
        #[allow(clippy::type_complexity)]
        let mut meta: BTreeMap<
            String,
            (
                ValuationBreakdown,
                f64,
                Vec<String>,
                lodestone_valuation::RarityAssessment,
                f64,
                f64,
                f64,
                CollisionVerdict,
                f64,
            ),
        > = BTreeMap::new();

        for prog in &programs {
            if !prog.active {
                continue;
            }
            let steer = steering_snapshot
                .get(&prog.program_id)
                .cloned()
                .unwrap_or_else(|| {
                    crate::control_plane::ProgramSteeringState::new(&prog.program_id)
                });
            if steer.is_stopped() {
                continue;
            }
            let policy_max_rps = prog.policy.max_rps.max(0.1);
            let effective_rps = steer
                .rps_cap_override
                .map_or(policy_max_rps, |ov| ov.clamp(0.1, policy_max_rps));
            rps_caps.insert(prog.program_id.clone(), effective_rps);

            let deltas = self
                .store
                .list_delta_events(Some(&prog.program_id), 64)
                .await?;
            let has_fresh_delta = deltas
                .iter()
                .any(|d| now.saturating_sub(d.detected_at_unix) <= 7 * 86_400);
            if steer.focus_mode == ProgramFocusMode::FreshDeltasOnly && !has_fresh_delta {
                continue;
            }

            let assets = self.store.list_assets(&prog.program_id, true, 128).await?;
            let metrics = program_to_metrics(prog, assets.len().max(prog.includes.len()) as u32);

            let targets: Vec<String> = if assets.is_empty() {
                prog.includes
                    .iter()
                    .take(16)
                    .map(|r| r.canonical.clone())
                    .collect()
            } else {
                assets.into_iter().map(|a| a.canonical_value).collect()
            };

            let boost_mult = sanitize_boost(steer.priority_multiplier);

            for target in targets {
                if !self.config.shard.owns_asset(&prog.program_id, &target) {
                    continue;
                }
                if steer.muted_assets.contains(&target)
                    || steer.muted_assets.contains(&target.to_ascii_lowercase())
                {
                    continue;
                }
                let avail_roles =
                    sessions_snapshot.available_role_count(&prog.program_id, Some(&target), now);
                if steer.focus_mode == ProgramFocusMode::CredentialedOnly && avail_roles == 0 {
                    continue;
                }

                let obs = observables_from_target(&target);
                let stage = Stage::TargetedDetection;
                let bucket = infer_asset_kind_bucket(&target);
                let class_key = WhittleArmClassKey::from_bucket(&prog.program_id, bucket);
                let whittle_eval = self.whittle.lock().evaluate(
                    &class_key,
                    &target,
                    now,
                    obs.hours_since_last_scan,
                );
                let mut breakdown = self.scorer.score_with_whittle_urgency(
                    &metrics,
                    &obs,
                    &deltas,
                    stage,
                    now,
                    whittle_eval.urgency_multiplier,
                );

                let recs = self
                    .transfer
                    .lock()
                    .recommend_cwe_priors(&prog.program_id, None, &obs.technologies, 3)
                    .into_iter()
                    .map(|r| r.cwe_id)
                    .collect::<Vec<_>>();

                let rarity_profile = RarityFeatureProfile::from_observables(
                    &asset_kind_from_target(&target),
                    &obs,
                    &metrics,
                    None,
                    Some(&target),
                    None,
                    recs.clone(),
                    0,
                );
                let rarity = self.rarity.lock().assess(&rarity_profile);

                // Apply statistical rarity exploration boost (amplified in RareCornersFirst)
                // and operator priority boost while preserving exact 0.0 EV on paused/VDP targets.
                if breakdown.ev_per_pod_sec > 0.0 {
                    let rarity_factor = match steer.focus_mode {
                        ProgramFocusMode::RareCornersFirst => rarity.rarity_multiplier,
                        _ => 1.0 + 0.35 * (rarity.rarity_multiplier - 1.0),
                    };
                    let scaled = breakdown.ev_per_pod_sec * rarity_factor * boost_mult;
                    if scaled.is_finite() && scaled > 0.0 {
                        breakdown.ev_per_pod_sec = scaled;
                    }
                }

                // Collision estimate & Value-per-Step (`E[steps]`, `P(reach)`, `VoS`)
                let coll_cand = CollisionCandidate {
                    candidate_id: format!("{}|{}", prog.program_id, target),
                    program_id: prog.program_id.clone(),
                    target_url: target.clone(),
                    component: obs
                        .technologies
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "web".to_owned()),
                    cwe_id: recs.first().cloned(),
                    cve_id: None,
                    rule_id: String::new(),
                    title: format!("Target {target}"),
                    severity: FindingSeverity::Medium,
                    root_cause_tokens: obs.technologies.clone(),
                    latent_vec_64: None,
                    graph_node_id: None,
                };
                let coll_assess = self.collision.lock().assess_collision(&coll_cand);
                let v_net =
                    net_payout_from_breakdown(&breakdown, &rarity, whittle_eval.urgency_multiplier)
                        * boost_mult;
                let best_action = if obs.has_auth_or_sso {
                    ProbeAction::AuthzDiffCheck
                } else if obs.has_api_or_graphql {
                    ProbeAction::GraphqlBoundaryCheck
                } else {
                    ProbeAction::ArtifactDiff
                };
                let step_cand = StepCandidate {
                    target_id: target.clone(),
                    hypothesis_id: format!("plan_{}", &blake3_hex(target.as_bytes())[..12]),
                    candidate_action: best_action,
                    current_log_odds: 0.0,
                    expected_info_gain_delta_l: default_action_info_gain(best_action),
                    step_cost: default_action_step_cost(best_action),
                    expected_net_payout_usd: v_net,
                    collision_prob: coll_assess.collision_prob,
                    rarity_multiplier: rarity.rarity_multiplier,
                    is_current_target: false,
                };
                let step_eval = self.step_planner.evaluate_candidate(&step_cand, 8, None);

                let phi = build_context_vector(&breakdown, &metrics, &obs, stage, 0.0, 1.0, false);
                let arm = BanditArmKey::new(&prog.program_id, stage);
                let quote = self.bandit.lock().quote(
                    arm,
                    breakdown.ev_per_pod_sec,
                    breakdown.c_scan,
                    &phi,
                    mode,
                );

                let effective_m_delta = if steer.pin_fast_lane {
                    breakdown.m_delta.max(3.0)
                } else {
                    breakdown.m_delta
                };

                let job_id = format!("{}|{}", prog.program_id, target);
                meta.insert(
                    job_id.clone(),
                    (
                        breakdown.clone(),
                        whittle_eval.urgency_multiplier,
                        recs,
                        rarity,
                        step_eval.expected_remaining_steps,
                        step_eval.reachability_prob,
                        step_eval.value_per_step_usd,
                        coll_assess.verdict,
                        coll_assess.collision_prob,
                    ),
                );
                candidates.push(
                    CandidateJob {
                        job_id,
                        program_id: prog.program_id.clone(),
                        asset_id: target,
                        stage,
                        utility_per_pod_sec: quote.utility_per_pod_sec,
                        estimated_cost_pod_sec: breakdown.c_scan,
                        m_delta: effective_m_delta,
                        exploration_uncertainty: quote.uncertainty_sigma,
                        cpu_cost: breakdown.c_scan,
                        net_requests: 15.0,
                        ram_mib: 64.0,
                        ai_cost: 1.0,
                    }
                    .with_whittle_urgency(whittle_eval.urgency_multiplier),
                );
            }
        }

        let batch = self
            .scheduler
            .lock()
            .schedule(&caps, &rps_caps, &candidates);
        let mut ranked = Vec::new();
        for item in batch.admitted.into_iter().take(limit.max(1)) {
            if let Some(cand) = candidates.get(item.candidate_index) {
                if let Some((
                    breakdown,
                    whittle_urgency,
                    recommended_cwes,
                    rarity,
                    expected_steps,
                    reachability_prob,
                    value_per_step_usd,
                    collision_verdict,
                    collision_prob,
                )) = meta.remove(&item.job_id)
                {
                    ranked.push(RankedTargetRow {
                        entry: RankedTargetEntry {
                            program_id: cand.program_id.clone(),
                            asset_id: cand.asset_id.clone(),
                            stage: cand.stage,
                            breakdown,
                            bandit_utility_per_pod_sec: cand.utility_per_pod_sec,
                            whittle_urgency,
                            allocation_slice: item.slice,
                            recommended_cwes,
                        },
                        rarity,
                        expected_steps,
                        reachability_prob,
                        value_per_step_usd,
                        collision_verdict,
                        collision_prob,
                    });
                }
            }
        }
        Ok(ranked)
    }

    /// Records a target's rarity feature profile into `RarityExplorationEngine` on ingest or
    /// scan completion (never during read-only ranking polls).
    fn observe_target_rarity(&self, program: &ProgramRecord, target: &str, asset_count: u32) {
        let obs = observables_from_target(target);
        let metrics = program_to_metrics(program, asset_count.max(1));
        let recs = self
            .transfer
            .lock()
            .recommend_cwe_priors(&program.program_id, None, &obs.technologies, 3)
            .into_iter()
            .map(|r| r.cwe_id)
            .collect::<Vec<_>>();
        let profile = RarityFeatureProfile::from_observables(
            &asset_kind_from_target(target),
            &obs,
            &metrics,
            None,
            Some(target),
            None,
            recs,
            0,
        );
        self.rarity.lock().observe_profile(&profile);
    }

    /// **Causal Delta Fast-Track (`#20 I10`)**: extracts ONLY newly added routes, mutations,
    /// server actions, shadow params, or weakened auth schemes from `diff`, evaluates fail-closed
    /// `CompiledScopeAst` + `ShardConfig` ownership, spawns `Hypothesis` nodes, and enqueues
    /// prioritized `WorkUnit`s directly into the 20% Delta Fast-Lane.
    ///
    /// # Errors
    /// Returns an error if program lookup or SQLite writes fail.
    pub async fn route_causal_delta(
        &self,
        diff: &CausalDeltaDiff,
    ) -> Result<FastTrackDispatchReport> {
        let start = std::time::Instant::now();
        let mut report = FastTrackDispatchReport {
            delta_event_id: diff.delta_event_id.clone(),
            program_id: diff.program_id.clone(),
            ..FastTrackDispatchReport::default()
        };

        let Some(program) = self.store.get_program(&diff.program_id).await? else {
            return Ok(report);
        };
        let scope_ast = CompiledScopeAst::from_program(&program);
        let now = now_unix_secs();

        // Collect strictly diff-only targets paired with vulnerability class hypothesis.
        let mut delta_targets: Vec<(String, &'static str, f64)> = Vec::new();
        for route in &diff.weakened_auth_routes {
            delta_targets.push((join_origin_path(&diff.origin, route), "CWE-306", 0.55));
        }
        for route in &diff.added_routes {
            delta_targets.push((join_origin_path(&diff.origin, route), "CWE-639", 0.35));
        }
        for action in &diff.added_server_actions {
            delta_targets.push((join_origin_path(&diff.origin, action), "CWE-862", 0.40));
        }
        for op in &diff.added_graphql_ops {
            delta_targets.push((
                format!("{}/graphql#{}", diff.origin.trim_end_matches('/'), op),
                "CWE-639",
                0.38,
            ));
        }

        let metrics = program_to_metrics(&program, program.includes.len().max(1) as u32);
        let synth_delta = DeltaEvent {
            event_id: diff.delta_event_id.clone(),
            program_id: diff.program_id.clone(),
            kind: DeltaEventKind::NewRouteAdded,
            canonical_key: diff.origin.clone(),
            detail_json: "{}".into(),
            detected_at_unix: diff.detected_at_unix,
        };

        for (target_url, vuln_class, prior) in delta_targets {
            let host_for_shard =
                extract_host_from_url(&target_url).unwrap_or_else(|| diff.origin.clone());
            if !self
                .config
                .shard
                .owns_asset(&diff.program_id, &host_for_shard)
            {
                report.skipped_other_shard += 1;
                continue;
            }
            let decision = scope_ast.evaluate(
                &ScopeCandidate::Url {
                    url: target_url.clone(),
                },
                ScopeAction::ActiveSafe,
            );
            if !decision.is_allowed() {
                report.denied_scope += 1;
                continue;
            }

            let obs = observables_from_target(&target_url);
            let bd = self.scorer.score(
                &metrics,
                &obs,
                std::slice::from_ref(&synth_delta),
                Stage::TargetedDetection,
                now,
            );

            let hyp = Hypothesis::new(&diff.program_id, &target_url, vuln_class, prior, 8);
            let hyp_id = hyp.id.clone();
            self.store.upsert_hypothesis(hyp).await?;

            let work_id = format!(
                "ft_{}",
                &blake3_hex(
                    format!("{}:{}:{}", diff.delta_event_id, target_url, vuln_class).as_bytes()
                )[..20]
            );
            let unit = WorkUnit {
                work_id: work_id.clone(),
                program_id: diff.program_id.clone(),
                asset_id: target_url,
                stage: Stage::TargetedDetection,
                priority_score: (bd.ev_per_pod_sec * bd.m_delta).max(1.0),
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: Some(
                    serde_json::json!({
                        "fast_track": true,
                        "hypothesis_id": hyp_id,
                        "delta_detected_at": diff.detected_at_unix
                    })
                    .to_string(),
                ),
                created_at_unix: now,
                updated_at_unix: now,
            };
            self.store.enqueue_work_unit(unit).await?;
            report.targets_dispatched += 1;
            report.spawned_hypothesis_ids.push(hyp_id);
            report.enqueued_work_ids.push(work_id);
        }

        report.elapsed_ms = start.elapsed().as_millis() as u64;
        self.publish_event(
            "fast_track",
            format!(
                "CausalDeltaRouter dispatched {} fast-lane micro-missions in {} ms",
                report.targets_dispatched, report.elapsed_ms
            ),
            serde_json::to_value(&report).unwrap_or_default(),
        );
        Ok(report)
    }

    /// Executes a single autonomous scheduling, STADS stopping, and Tier-1 AI decision cycle.
    ///
    /// # Errors
    /// Returns an error if SQLite operations fail.
    pub async fn run_single_cycle(&self) -> Result<CycleSummary> {
        let now = now_unix_secs();
        let reclaimed = self.store.reclaim_expired_leases_at(now).await?;
        let wd = self.watchdog.evaluate_once(Some(&self.store)).await;

        let mut summary = CycleSummary {
            skipped_paused: false,
            leases_reclaimed: reclaimed.requeued + reclaimed.dead_lettered,
            work_units_processed: 0,
            stopped_early_stads: 0,
            watchdog_usage_pct: wd.usage_pct,
        };

        if self.is_paused() || wd.spawns_paused {
            summary.skipped_paused = true;
            return Ok(summary);
        }

        let worker_id = format!("pod-shard-{}", self.config.shard.index);
        let max_batch = if wd.throttled {
            1
        } else {
            self.config.pod_budget().max_external_procs.max(1)
        };

        for _ in 0..max_batch {
            let Some(unit) = self
                .store
                .lease_next_work_unit_at(&worker_id, 60, now)
                .await?
            else {
                break;
            };

            // Respect per-program steering pause/halt and muted assets.
            let prog_steer = self.steering.lock().program_state(&unit.program_id);
            if prog_steer.is_stopped()
                || prog_steer.muted_assets.contains(&unit.asset_id)
                || prog_steer
                    .muted_assets
                    .contains(&unit.asset_id.to_ascii_lowercase())
            {
                let _ = self
                    .store
                    .preempt_work_unit(&unit.work_id, now + 60, unit.checkpoint_json.clone())
                    .await;
                continue;
            }

            // Enforce BehavioralGatekeeper before executing leased work unit.
            let loaded_program = self.store.get_program(&unit.program_id).await?;
            if let Some(ref program) = loaded_program {
                let ast = CompiledScopeAst::from_program(program);
                let cand = scope_candidate_from_str(&unit.asset_id);
                let (action_kind, scope_action) = gatekeeper_action_for_stage(unit.stage);
                let action_hash = blake3_prefix_u64(
                    format!("{}:{}:{:?}", unit.program_id, unit.asset_id, unit.stage).as_bytes(),
                );
                let proposal = GatekeeperProposal {
                    target: cand,
                    program_id: unit.program_id.clone(),
                    asset_canonical: unit.asset_id.clone(),
                    action_kind,
                    scope_action,
                    automation_policy: program.policy.automation_mode,
                    prohibited_classes: program.policy.prohibited_classes.clone(),
                    action_class_tag: None,
                    scope_distance: 0,
                    hypothesis_id: None,
                    action_hash,
                    fides_label: FidesLabel::trusted_policy(
                        format!("work_unit:{}", unit.work_id),
                        now,
                    ),
                    sink_kind: SinkKind::HttpProbeTarget,
                    estimated_cost_usd: 0.0,
                    current_hypothesis_steps: 0,
                    program_window_steps: 0,
                    program_spend_usd: 0.0,
                    tarpit_blocked: false,
                    shard_config: self.config.shard,
                    now_unix: now,
                };
                let (verdict, _receipt) = self.evaluate_gatekeeper_proposal(&proposal, &ast);
                if !verdict.is_allowed() {
                    let (terminal_status, resume_at) = match &verdict {
                        GatekeeperVerdict::DenyFailClosed {
                            reason:
                                DerailmentReason::ScopeDenied | DerailmentReason::HardBlockedInfra,
                        } => (WorkUnitStatus::CancelledScopeRevoked, None),
                        GatekeeperVerdict::DenyFailClosed {
                            reason:
                                DerailmentReason::ZeroAutoSubmissionTripwire
                                | DerailmentReason::ProhibitedClass
                                | DerailmentReason::AutomationPolicyViolation,
                        } => (WorkUnitStatus::FailedPermanent, None),
                        GatekeeperVerdict::Throttle {
                            retry_after_secs, ..
                        } => (
                            WorkUnitStatus::PausedBackoff,
                            Some(now.saturating_add((*retry_after_secs).max(10) as i64)),
                        ),
                        _ => (WorkUnitStatus::PausedBackoff, Some(now + 120)),
                    };
                    let _ = self
                        .store
                        .finish_work_unit_fenced(
                            &unit.work_id,
                            &worker_id,
                            Some(unit.attempt_count),
                            terminal_status,
                            resume_at,
                            Some(serde_json::json!({"gatekeeper_verdict": verdict}).to_string()),
                        )
                        .await;
                    continue;
                }
            }

            let stop_key = StoppingKey::new(&unit.asset_id, unit.stage);
            let species = behavioral_species_key(200, "application/json", 0, &unit.asset_id);
            let stop_decision = {
                let mut tracker = self.stopping.lock();
                tracker.record_probe(&stop_key, species);
                tracker.evaluate(&stop_key, unit.priority_score.max(10.0), 0.5, 0.05, 16)
            };

            if matches!(stop_decision, StoppingDecision::OptimalStop { .. }) {
                summary.stopped_early_stads += 1;
                self.store
                    .complete_work_unit_fenced(
                        &unit.work_id,
                        &worker_id,
                        Some(unit.attempt_count),
                        Some(r#"{"stopped":"stads"}"#.into()),
                    )
                    .await?;
                continue;
            }

            let encoder = FeatureEncoder::new();
            let obs = StateObservation {
                http_status: 200,
                url_tokens: vec![unit.asset_id.clone()],
                ..StateObservation::default()
            };
            let state_vec = encoder.encode_state(&obs);
            let candidates = [
                lodestone_core::ProbeAction::PassiveInspect,
                lodestone_core::ProbeAction::HttpFingerprint,
                lodestone_core::ProbeAction::ArtifactDiff,
            ];
            let _ = self
                .router
                .select_next_probe(&state_vec, &candidates, 0.5)
                .await;

            let class_key = WhittleArmClassKey::from_bucket(
                &unit.program_id,
                infer_asset_kind_bucket(&unit.asset_id),
            );
            let completed_at = now_unix_secs();
            self.whittle
                .lock()
                .observe_rescan(&class_key, &unit.asset_id, false, completed_at);
            if let Some(ref program) = loaded_program {
                self.observe_target_rarity(
                    program,
                    &unit.asset_id,
                    program.includes.len().max(1) as u32,
                );
            }

            self.store
                .complete_work_unit_fenced(
                    &unit.work_id,
                    &worker_id,
                    Some(unit.attempt_count),
                    Some(serde_json::json!({"completed_at": completed_at}).to_string()),
                )
                .await?;
            summary.work_units_processed += 1;
        }

        self.publish_event(
            "cycle",
            format!(
                "cycle complete: processed={}, stads_saved={}, ram={:.1}%",
                summary.work_units_processed,
                summary.stopped_early_stads,
                summary.watchdog_usage_pct
            ),
            serde_json::to_value(&summary).unwrap_or_default(),
        );
        Ok(summary)
    }

    /// Exports a cryptographically signed CRDT delta bundle for brokerless multi-pod sync (`#21 Inn-10`).
    ///
    /// # Errors
    /// Returns an error if key loading or export fails.
    pub async fn export_sync_bundle(
        &self,
        cursor_from: i64,
        out_path: &Path,
    ) -> Result<(lodestone_core::SyncDeltaBundle, VerifyingKey)> {
        let sk = self.load_or_create_signing_key()?;
        let vk = sk.verifying_key();
        let exporter = DeltaBundleExporter::new(self.store.clone(), self.config.shard, sk);
        let bundle = exporter.export_since(cursor_from).await?;
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_vec_pretty(&bundle)?)?;
        Ok((bundle, vk))
    }

    /// Verifies and CRDT-merges a signed [`lodestone_core::SyncDeltaBundle`] from a peer shard.
    ///
    /// # Errors
    /// Returns an error on signature, Merkle root, or parse failure (fail-closed).
    pub async fn import_sync_bundle(
        &self,
        bundle_path: &Path,
        trusted_pubkey_hex: &str,
    ) -> Result<DeltaImportReport> {
        let raw = std::fs::read_to_string(bundle_path)?;
        let bundle: lodestone_core::SyncDeltaBundle = serde_json::from_str(&raw)?;
        let vk = lodestone_evidence::verifying_key_from_hex(trusted_pubkey_hex)?;
        let importer = DeltaBundleImporter::new(self.store.clone(), vec![vk]);
        let report = importer.import_bundle(&bundle).await?;
        Ok(report)
    }

    /// Deterministically replays a directory of offline JSON scope fixtures through Scope AST,
    /// JCS diffing, Tier-0 EV/Knapsack scheduling, and Tier-1 LeJEPA/MPC without touching the network.
    ///
    /// # Errors
    /// Returns an error if fixtures cannot be read or parsed.
    pub async fn replay_offline(&self, fixture_dir: &Path) -> Result<ReplayReport> {
        let mut report = ReplayReport::default();
        let mut entries: Vec<_> = std::fs::read_dir(fixture_dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        entries.sort();

        let now = now_unix_secs();
        for path in entries {
            let connector = LocalFixtureConnector::from_file(path);
            let mut st = lodestone_scope::FeedFetchState::default();
            if let lodestone_scope::FeedFetchResult::Updated(progs) =
                connector.fetch_programs(&mut st).await?
            {
                for prog in progs {
                    let prev = self.store.get_program(&prog.program_id).await?;
                    let deltas = match prev.as_ref() {
                        Some(old) => diff_program_records(Some(old), &prog, now),
                        None => Vec::new(),
                    };
                    report.delta_events += deltas.len();
                    self.store
                        .scope_snapshot_swap(prog, deltas, Vec::new())
                        .await?;
                    report.programs_replayed += 1;
                }
            }
        }

        let ranked = self.rank_targets(64).await?;
        report.scheduled_jobs = ranked.len();
        let encoder = FeatureEncoder::new();
        for entry in &ranked {
            let v = encoder.encode_state(&StateObservation {
                http_status: 200,
                url_tokens: vec![entry.asset_id.clone()],
                ..StateObservation::default()
            });
            let _ = self
                .router
                .select_next_probe(
                    &v,
                    &[
                        lodestone_core::ProbeAction::PassiveInspect,
                        lodestone_core::ProbeAction::ArtifactDiff,
                    ],
                    0.85,
                )
                .await;
            report.ai_decisions += 1;
        }
        Ok(report)
    }

    /// Lists hypotheses for a single `program_id` (or across all persisted programs when `None`),
    /// scrubbing target URLs via [`SecretRedactor`] before exposing them to MCP, UI, TUI, or
    /// control-plane snapshots.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn list_all_hypotheses(
        &self,
        program_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<Hypothesis>> {
        let redactor = SecretRedactor::new();
        let mut out = if let Some(pid) = program_id {
            self.store.list_hypotheses(pid, None, limit).await?
        } else {
            let programs = self.store.list_programs().await?;
            let mut acc = Vec::new();
            for prog in programs {
                if acc.len() >= limit {
                    break;
                }
                let remaining = limit - acc.len();
                let batch = self
                    .store
                    .list_hypotheses(&prog.program_id, None, remaining)
                    .await?;
                acc.extend(batch);
            }
            acc
        };
        for h in &mut out {
            h.target = redactor.redact_str(&h.target).0;
        }
        Ok(out)
    }

    /// Returns synthesized cross-layer compound vulnerability chains for `program_id` (or all programs).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn synthesize_chains(&self, program_id: Option<&str>) -> Result<Vec<ChainFinding>> {
        let report = self.analyze_chains(program_id, false).await?;
        Ok(report.programs.into_iter().flat_map(|p| p.chains).collect())
    }

    /// Synthesizes compound attack chains, evaluates Noisy-OR Bayesian risk propagation
    /// ([`BayesianRiskPropagator`]), computes Dinic's max-flow/min-cut remediation plan
    /// ([`ChokePointMinCutAnalyzer`]), and optionally exports validated OWASP OAM JSON.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn analyze_chains(
        &self,
        program_id: Option<&str>,
        include_oam: bool,
    ) -> Result<ChainAnalysisReport> {
        let findings = self.list_redacted_findings(program_id, None, 256).await?;
        let mut graph = ChainGraph::new();
        let mut programs_seen = std::collections::BTreeSet::new();
        for f in &findings {
            programs_seen.insert(f.program_id.clone());
            graph.ingest_finding(f);
        }
        let propagator = BayesianRiskPropagator::new();
        let min_cut = ChokePointMinCutAnalyzer::new();
        let mut programs = Vec::with_capacity(programs_seen.len());
        let mut total_chains = 0_usize;
        for pid in programs_seen {
            let chains = graph.synthesize_chains(&pid);
            total_chains += chains.len();
            let bayesian_risk = propagator.propagate(&graph, &pid);
            let remediation_cut_plan = min_cut.analyze(&graph, &pid);
            let oam_export = if include_oam {
                Some(graph.export_oam(&pid))
            } else {
                None
            };
            programs.push(ProgramChainAnalysis {
                program_id: pid,
                chains,
                bayesian_risk,
                remediation_cut_plan,
                oam_export,
            });
        }
        Ok(ChainAnalysisReport {
            programs,
            total_chains,
        })
    }

    /// Seals a persisted finding with RFC 6962 Merkle v2 + Ed25519 and invokes
    /// `bounty-report-studio` (`import-sarif -> redact -> lint --strict -> manifest --verify -> render`),
    /// halting strictly at [`FindingStatus::PendingHumanReview`] (ZERO auto-submission).
    ///
    /// # Errors
    /// Returns an error if the finding is not found, IFC/Gatekeeper denies the sink, or packaging fails.
    pub async fn prepare_cvd_draft(
        &self,
        finding_key: &str,
        out_dir: &Path,
    ) -> Result<CvdHandoffPackage> {
        let now = now_unix_secs();
        let sink_label = FidesLabel::trusted_policy(format!("cvd_finding:{finding_key}"), now);
        let sink_verdict =
            CapabilitySinkPolicy::new().evaluate_sink(&sink_label, SinkKind::CvdDossierLeaf);
        if !sink_verdict.is_allowed() {
            anyhow::bail!("FIDES CapabilitySinkPolicy denied CvdDossierLeaf for `{finding_key}`");
        }
        let finding = self
            .store
            .get_finding(finding_key)
            .await?
            .with_context(|| format!("finding `{finding_key}` not found"))?;
        if let Some(program) = self.store.get_program(&finding.program_id).await? {
            let ast = CompiledScopeAst::from_program(&program);
            if let Some((target, asset_canonical)) = representative_in_scope_target(&program, &ast)
            {
                let proposal = GatekeeperProposal {
                    target,
                    program_id: program.program_id.clone(),
                    asset_canonical,
                    action_kind: GatekeeperActionKind::CvdDraftPrepare,
                    scope_action: ScopeAction::Passive,
                    automation_policy: program.policy.automation_mode,
                    prohibited_classes: program.policy.prohibited_classes.clone(),
                    action_class_tag: None,
                    scope_distance: 0,
                    hypothesis_id: None,
                    action_hash: blake3_prefix_u64(format!("cvd:{finding_key}:{now}").as_bytes()),
                    fides_label: sink_label,
                    sink_kind: SinkKind::CvdDossierLeaf,
                    estimated_cost_usd: 0.0,
                    current_hypothesis_steps: 0,
                    program_window_steps: 0,
                    program_spend_usd: 0.0,
                    tarpit_blocked: false,
                    shard_config: ShardConfig::default(),
                    now_unix: now,
                };
                let (verdict, _receipt) = self.evaluate_gatekeeper_proposal(&proposal, &ast);
                if !verdict.is_allowed() {
                    anyhow::bail!(
                        "BehavioralGatekeeper denied CvdDraftPrepare for `{finding_key}`: {verdict:?}"
                    );
                }
            }
        }
        let sk = self.load_or_create_signing_key()?;
        let vk = sk.verifying_key();
        let raw_artifacts = vec![RawEvidenceArtifact {
            name: "redacted_evidence.txt".into(),
            media_type: "text/plain".into(),
            content: finding.redacted_evidence.clone(),
        }];
        let bundle = seal_evidence_bundle(&finding, &raw_artifacts, &sk)?;
        let pipeline = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: self.config.ecosystem.bounty_studio_cli.clone(),
            allow_disputed_packaging: true,
            ..CvdPipelineConfig::default()
        });
        let pkg = pipeline
            .package_for_human_review(&bundle, Some(&vk), &SarifExportOptions::default(), out_dir)
            .await?;

        let mut updated = finding;
        updated.status = FindingStatus::PendingHumanReview;
        let _ = self.store.insert_finding_dedupe(updated).await;
        Ok(pkg)
    }

    /// Exports `caplock.toml` and `L.A.Z.A.R.U.S.` `allow.txt` (+ optional `allow.sig`) for a program.
    ///
    /// # Errors
    /// Returns an error if the program is not found, IFC/Gatekeeper denies the sink, or file writing fails.
    pub async fn export_program_policies(
        &self,
        program_id: &str,
        out_dir: &Path,
    ) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
        let now = now_unix_secs();
        let sink_label = FidesLabel::trusted_policy(format!("scope_program:{program_id}"), now);
        let sink_verdict =
            CapabilitySinkPolicy::new().evaluate_sink(&sink_label, SinkKind::PolicyExport);
        if !sink_verdict.is_allowed() {
            anyhow::bail!("FIDES CapabilitySinkPolicy denied PolicyExport for `{program_id}`");
        }
        let program = self
            .store
            .get_program(program_id)
            .await?
            .with_context(|| format!("program `{program_id}` not found"))?;
        let ast = CompiledScopeAst::from_program(&program);
        if let Some((target, asset_canonical)) = representative_in_scope_target(&program, &ast) {
            let proposal = GatekeeperProposal {
                target,
                program_id: program.program_id.clone(),
                asset_canonical,
                action_kind: GatekeeperActionKind::PolicyExport,
                scope_action: ScopeAction::Passive,
                automation_policy: program.policy.automation_mode,
                prohibited_classes: program.policy.prohibited_classes.clone(),
                action_class_tag: None,
                scope_distance: 0,
                hypothesis_id: None,
                action_hash: blake3_prefix_u64(
                    format!("policy_export:{program_id}:{now}").as_bytes(),
                ),
                fides_label: sink_label,
                sink_kind: SinkKind::PolicyExport,
                estimated_cost_usd: 0.0,
                current_hypothesis_steps: 0,
                program_window_steps: 0,
                program_spend_usd: 0.0,
                tarpit_blocked: false,
                shard_config: ShardConfig::default(),
                now_unix: now,
            };
            let (verdict, _receipt) = self.evaluate_gatekeeper_proposal(&proposal, &ast);
            if !verdict.is_allowed() {
                anyhow::bail!(
                    "BehavioralGatekeeper denied PolicyExport for `{program_id}`: {verdict:?}"
                );
            }
        }
        let assets = self.store.list_assets(program_id, true, 1024).await?;
        let cleared_fqdns: Vec<String> = assets
            .into_iter()
            .filter(|a| a.asset_kind == "fqdn")
            .map(|a| a.canonical_value)
            .collect();
        std::fs::create_dir_all(out_dir)?;

        let caplock_art = export_caplock_toml(
            &program,
            &cleared_fqdns,
            self.config.pod_budget(),
            &CaplockExportOptions::default(),
        )?;
        let caplock_path = out_dir.join("caplock.toml");
        write_caplock_toml_atomic(&caplock_path, &caplock_art)?;

        let lazarus_key = std::env::var("LAZARUS_SCOPE_KEY").ok().map(Zeroizing::new);
        let laz_art = export_lazarus_allow_txt(
            &program,
            lazarus_key.as_deref().map(String::as_bytes),
            now_unix_secs(),
        )?;
        let (laz_path, _sig_path) = write_lazarus_scope_atomic(out_dir, &laz_art)?;

        info!(
            program_id = %program_id,
            caplock = %caplock_path.display(),
            lazarus = %laz_path.display(),
            "exported sibling scope policies"
        );
        Ok((caplock_path, laz_path))
    }

    /// Returns the live combined Calibration & STADS Scorecard.
    #[must_use]
    pub fn scorecard(&self) -> CalibrationMetrics {
        let mut metrics = self.router.scorecard();
        metrics.pod_hours_saved = self.stopping.lock().pod_hours_saved();
        metrics
    }

    /// Helper computing Chaos state summary rows for CLI/UI/MCP.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn chaos_status_summary(&self) -> Result<serde_json::Value> {
        let states = self.store.list_chaos_program_states().await?;
        let mut total_tracked_hashes = 0_u64;
        let mut rows = Vec::with_capacity(states.len());
        for s in states {
            let count = decode_seen_hashes_zblob(&s.seen_hashes_zblob)
                .map(|v| v.len() as u64)
                .unwrap_or(s.last_count);
            total_tracked_hashes += count;
            rows.push(serde_json::json!({
                "program_id": s.program_id,
                "chaos_name": s.chaos_name,
                "last_updated": s.last_updated,
                "tracked_hashes": count,
                "etag": s.etag,
                "zblob_bytes": s.seen_hashes_zblob.len(),
            }));
        }
        Ok(serde_json::json!({
            "tracked_programs": rows.len(),
            "total_tracked_hashes": total_tracked_hashes,
            "programs": rows,
        }))
    }

    /// Unused helper retained for clean Chaos re-encoding tests.
    #[must_use]
    pub fn encode_chaos_hashes(hashes: &[u64]) -> Vec<u8> {
        encode_seen_hashes_zblob(hashes).unwrap_or_default()
    }

    /// Evaluates a [`GatekeeperProposal`] against `scope`, appends the tamper-evident BLAKE3
    /// hash-chained [`GatekeeperReceipt`] to the retained log atomically under a fixed
    /// `gatekeeper -> gatekeeper_receipts` lock order, and returns `(verdict, receipt)`.
    pub fn evaluate_gatekeeper_proposal(
        &self,
        proposal: &GatekeeperProposal,
        scope: &dyn ScopeEvaluator,
    ) -> (GatekeeperVerdict, GatekeeperReceipt) {
        let mut gk = self.gatekeeper.lock();
        let (verdict, receipt) = gk.evaluate(proposal, scope);
        self.gatekeeper_receipts.lock().push(receipt.clone());
        (verdict, receipt)
    }

    /// Returns live [`BehavioralGatekeeper`] policy, telemetry, receipt chain validity, and
    /// recent `<= 20` hash-chained receipts.
    #[must_use]
    pub fn gatekeeper_status_snapshot(&self) -> GatekeeperStatusSnapshot {
        let gk = self.gatekeeper.lock();
        let policy = gk.policy().clone();
        let telemetry = gk.telemetry().clone();
        let tracked_history_keys = gk.tracked_history_keys();
        let (receipt_chain_valid, recent_receipts) = {
            let log = self.gatekeeper_receipts.lock();
            (
                log.verify_chain(),
                log.recent(MAX_SNAPSHOT_GATEKEEPER_RECEIPTS),
            )
        };
        drop(gk);
        GatekeeperStatusSnapshot {
            policy,
            telemetry,
            receipt_chain_valid,
            recent_receipts,
            tracked_history_keys,
        }
    }

    /// Returns a 60-second TTL cached `(cached_at_unix, DoctorReport)` pair using single-flight
    /// background `tokio::spawn` refresh so caller timeouts never cancel an in-progress probe or
    /// trigger refresh stampedes.
    pub async fn cached_doctor_report_with_timestamp(
        &self,
        force_refresh: bool,
    ) -> (i64, DoctorReport) {
        let now = now_unix_secs();
        if !force_refresh {
            if let Some((ts, cached)) = self.doctor_cache.lock().as_ref() {
                if now.saturating_sub(*ts) < DOCTOR_CACHE_TTL_SECS {
                    return (*ts, cached.clone());
                }
            }
        }

        let notified = self.doctor_refresh_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        if !force_refresh {
            if let Some((ts, cached)) = self.doctor_cache.lock().as_ref() {
                if now_unix_secs().saturating_sub(*ts) < DOCTOR_CACHE_TTL_SECS {
                    return (*ts, cached.clone());
                }
            }
        }

        if self
            .doctor_refresh_in_flight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            let cfg = self.config.clone();
            let eco = self.ecosystem.clone();
            let wd = self.watchdog.clone();
            let cache = self.doctor_cache.clone();
            let in_flight = self.doctor_refresh_in_flight.clone();
            let notify = self.doctor_refresh_notify.clone();
            tokio::spawn(async move {
                struct InFlightReset {
                    flag: Arc<AtomicBool>,
                    notify: Arc<Notify>,
                }
                impl Drop for InFlightReset {
                    fn drop(&mut self) {
                        self.flag.store(false, Ordering::SeqCst);
                        self.notify.notify_waiters();
                    }
                }
                let _reset = InFlightReset {
                    flag: in_flight,
                    notify,
                };
                let fresh = Self::compute_doctor_report(cfg, eco, wd).await;
                let ts = now_unix_secs();
                *cache.lock() = Some((ts, fresh));
            });
        }

        notified.await;

        if let Some((ts, cached)) = self.doctor_cache.lock().as_ref() {
            return (*ts, cached.clone());
        }
        let fresh = self.doctor_report().await;
        let ts = now_unix_secs();
        *self.doctor_cache.lock() = Some((ts, fresh.clone()));
        (ts, fresh)
    }

    /// Returns a 60-second TTL cached [`DoctorReport`] (or refreshes immediately when
    /// `force_refresh == true`), preventing 1s TUI/Web polling ticks from re-spawning binaries.
    pub async fn cached_doctor_report(&self, force_refresh: bool) -> DoctorReport {
        self.cached_doctor_report_with_timestamp(force_refresh)
            .await
            .1
    }

    /// Classifies passive auth footprints and partitions shard-owned targets into 4 execution
    /// lanes (`ImmediateUnauth`, `ImmediateCredentialed`, `SelfServiceAccountQueue`,
    /// `ProvisionedAccountWaitQueue`), overlaying live non-secret [`crate::control_plane::SessionRegistry`]
    /// role counts.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn footprint_batch_plan(
        &self,
        custom_inputs: Option<&[TargetFootprintInput]>,
    ) -> Result<BatchPartitionPlan> {
        let now = now_unix_secs();
        let sessions = self.steering.lock().sessions().clone();

        let inputs: Vec<TargetFootprintInput> = if let Some(supplied) = custom_inputs {
            supplied
                .iter()
                .cloned()
                .map(|mut inp| {
                    let reg_roles = sessions.available_role_count(
                        &inp.program_id,
                        Some(&inp.asset_canonical),
                        now,
                    );
                    inp.available_auth_profiles = inp.available_auth_profiles.max(reg_roles);
                    inp
                })
                .collect()
        } else {
            let programs = self.store.list_programs().await?;
            let mut derived = Vec::new();
            for prog in &programs {
                if !prog.active {
                    continue;
                }
                let assets = self.store.list_assets(&prog.program_id, true, 64).await?;
                let targets: Vec<String> = if assets.is_empty() {
                    prog.includes
                        .iter()
                        .take(12)
                        .map(|r| r.canonical.clone())
                        .collect()
                } else {
                    assets.into_iter().map(|a| a.canonical_value).collect()
                };
                let metrics = program_to_metrics(prog, targets.len().max(1) as u32);
                let base_ev = self.scorer.compute_expected_payout_usd(&metrics);

                for target in targets {
                    let obs = observables_from_target(&target);
                    let base_url =
                        if target.starts_with("http://") || target.starts_with("https://") {
                            target.clone()
                        } else {
                            format!("https://{}", target.trim_start_matches("*."))
                        };
                    let mut inp = TargetFootprintInput::from_asset_observables(
                        &prog.program_id,
                        base_url,
                        &obs,
                        base_ev,
                    );
                    inp.program_policy = Some(prog.policy.clone());
                    inp.available_auth_profiles =
                        sessions.available_role_count(&prog.program_id, Some(&target), now);
                    derived.push(inp);
                }
            }
            derived
        };

        Ok(self.batch_partitioner.classify_and_partition(
            &self.footprint_classifier,
            &inputs,
            self.config.profile,
            self.config.shard,
        ))
    }

    fn evaluate_collision_candidate_with_graph(
        &self,
        candidate: &CollisionCandidate,
        graph: &ChainGraph,
    ) -> CollisionCheckResult {
        // Synthesize lateral CWE hints from TransferPriorEngine to guide non-colliding pivots.
        let lateral_hints: Vec<BoresightLateralHint> = {
            let recs = self.transfer.lock().recommend_cwe_priors(
                &candidate.program_id,
                None,
                std::slice::from_ref(&candidate.component),
                5,
            );
            recs.into_iter()
                .filter(|r| Some(r.cwe_id.as_str()) != candidate.cwe_id.as_deref())
                .map(|r| BoresightLateralHint {
                    source_cwe: candidate
                        .cwe_id
                        .clone()
                        .unwrap_or_else(|| "CWE-200".to_owned()),
                    target_cwe: r.cwe_id,
                    tech_stack: candidate.component.clone(),
                    co_occurrence_prob: r.prior_probability.clamp(0.05, 0.95),
                    median_bounty_usd: None,
                    analytical_rationale: format!(
                        "Transfer prior lateral pivot on {}",
                        candidate.component
                    ),
                    recommended_probe: ProbeAction::AuthzDiffCheck,
                    target_root_cause_tokens: Vec::new(),
                })
                .collect()
        };

        let engine = self.collision.lock();
        let assessment = engine.assess_collision(candidate);
        let req = PivotRequest::new()
            .with_lateral_hints(&lateral_hints)
            .with_chain_graph(graph);
        let advisory = engine.propose_non_colliding_pivots(&assessment, candidate, &req);
        CollisionCheckResult {
            assessment,
            advisory,
        }
    }

    /// Evaluates prior-art duplicate collision across all 5 finite axes and synthesizes ranked
    /// non-colliding defensive research pivots backed by live [`ChainGraph`],
    /// [`BayesianRiskPropagator`], and [`ChokePointMinCutAnalyzer`].
    ///
    /// # Errors
    /// Returns an error if the referenced finding/hypothesis cannot be found or SQLite fails.
    pub async fn check_collision_and_pivots(
        &self,
        query: &CollisionCheckQuery,
    ) -> Result<CollisionCheckResult> {
        let local_findings = self.list_redacted_findings(None, None, 256).await?;
        let mut graph = ChainGraph::new();
        {
            let mut engine = self.collision.lock();
            for f in &local_findings {
                engine.ingest_local_finding(f, "web", Vec::new(), None);
                graph.ingest_finding(f);
            }
        }

        let candidate = match query {
            CollisionCheckQuery::FindingKey { finding_key } => {
                let finding = self
                    .get_redacted_finding(finding_key)
                    .await?
                    .with_context(|| format!("finding `{finding_key}` not found"))?;
                CollisionCandidate::from_finding(&finding)
            }
            CollisionCheckQuery::HypothesisId {
                program_id,
                hypothesis_id,
            } => {
                let mut hyp = self
                    .store
                    .get_hypothesis(hypothesis_id)
                    .await?
                    .filter(|h| h.program_id == *program_id)
                    .with_context(|| {
                        format!("hypothesis `{hypothesis_id}` in `{program_id}` not found")
                    })?;
                hyp.target = SecretRedactor::new().redact_str(&hyp.target).0;
                CollisionCandidate::from_hypothesis(&hyp)
            }
            CollisionCheckQuery::Candidate { candidate } => (**candidate).clone(),
        };

        Ok(self.evaluate_collision_candidate_with_graph(&candidate, &graph))
    }

    /// Evaluates and executes a per-bounty [`SteeringCommand`] strictly gated by
    /// [`BehavioralGatekeeper`], persisting atomically to `<data_dir>/steering-state.json`,
    /// recording an [`AuditLogEntry`] in SQLite, and publishing a live SSE `"steer"` event.
    ///
    /// # Errors
    /// Returns an error on SQLite or atomic filesystem persistence failures (gatekeeper
    /// denials return `Ok(SteeringOutcome { accepted: false, .. })` with the signed receipt).
    pub async fn apply_steering(&self, cmd: SteeringCommand) -> Result<SteeringOutcome> {
        let now = now_unix_secs();
        let pid = cmd.action.program_id().to_owned();
        let actor = if cmd.actor.trim().is_empty() {
            "operator".to_owned()
        } else {
            cmd.actor.trim().to_owned()
        };

        let program_opt = self.store.get_program(&pid).await?;
        let (
            ast,
            target_cand,
            asset_canonical,
            automation_policy,
            prohibited_classes,
            shard_for_gk,
            non_host_control_rule_id,
        ) = match &program_opt {
            Some(prog) => {
                let ast = CompiledScopeAst::from_program(prog);
                let (target, asset_canon, shard_cfg, fallback_rule_id) = match &cmd.action {
                    SteeringAction::MuteAsset {
                        asset_canonical, ..
                    } => (
                        scope_candidate_for_steering_asset(asset_canonical, &ast),
                        asset_canonical.clone(),
                        self.config.shard,
                        None,
                    ),
                    SteeringAction::MarkTestAccountsProvisioned {
                        asset_canonical: Some(asset),
                        ..
                    } => (
                        scope_candidate_for_steering_asset(asset, &ast),
                        asset.clone(),
                        ShardConfig::default(),
                        None,
                    ),
                    _ => {
                        if let Some((t, a)) = representative_in_scope_target(prog, &ast) {
                            // Program-level control actions apply across the whole pod regardless
                            // of which shard hashes the representative seed.
                            (t, a, ShardConfig::default(), None)
                        } else if !matches!(
                            cmd.action,
                            SteeringAction::ForceNonCollidingPivot { .. }
                        ) {
                            if let Some((t, a, rule_id)) = representative_non_host_rule(prog) {
                                (t, a, ShardConfig::default(), Some(rule_id))
                            } else {
                                (
                                    ScopeCandidate::Host {
                                        host: "unconfigured.invalid".into(),
                                    },
                                    "unconfigured.invalid".into(),
                                    ShardConfig::default(),
                                    None,
                                )
                            }
                        } else {
                            (
                                ScopeCandidate::Host {
                                    host: "unconfigured.invalid".into(),
                                },
                                "unconfigured.invalid".into(),
                                ShardConfig::default(),
                                None,
                            )
                        }
                    }
                };
                (
                    ast,
                    target,
                    asset_canon,
                    prog.policy.automation_mode,
                    prog.policy.prohibited_classes.clone(),
                    shard_cfg,
                    fallback_rule_id,
                )
            }
            None => (
                CompiledScopeAst::from_programs(&[]),
                ScopeCandidate::Host {
                    host: "unknown-program.invalid".into(),
                },
                "unknown-program.invalid".into(),
                AutomationPolicy::ActiveAllowed,
                Vec::new(),
                self.config.shard,
                None,
            ),
        };

        let seq_salt = self.gatekeeper.lock().next_seq();
        let action_material = serde_json::to_string(&cmd.action).unwrap_or_default();
        let action_hash = blake3_prefix_u64(
            format!("steer:{seq_salt}:{now}:{actor}:{action_material}").as_bytes(),
        );
        let proposal = GatekeeperProposal {
            target: target_cand,
            program_id: pid.clone(),
            asset_canonical,
            action_kind: GatekeeperActionKind::OperatorControl,
            scope_action: ScopeAction::Passive,
            automation_policy,
            prohibited_classes,
            action_class_tag: None,
            scope_distance: 0,
            hypothesis_id: None,
            action_hash,
            fides_label: FidesLabel::trusted_policy(
                format!("steer:{actor}:{}", cmd.action.action_name()),
                now,
            ),
            sink_kind: SinkKind::McpFileWrite,
            estimated_cost_usd: 0.0,
            current_hypothesis_steps: 0,
            program_window_steps: 0,
            program_spend_usd: 0.0,
            tarpit_blocked: false,
            shard_config: shard_for_gk,
            now_unix: now,
        };

        let scope_eval = ProgramLevelControlScope {
            ast: &ast,
            allow_non_host_program: non_host_control_rule_id
                .as_deref()
                .map(|rid| (pid.as_str(), rid)),
        };
        let (verdict, receipt) = self.evaluate_gatekeeper_proposal(&proposal, &scope_eval);
        if !verdict.is_allowed() {
            let msg = format!(
                "BehavioralGatekeeper denied steering `{}` for `{pid}`: {verdict:?}",
                cmd.action.action_name()
            );
            self.record_steering_audit(&pid, &actor, &cmd, false, &msg, &receipt, now)
                .await;
            return Ok(SteeringOutcome {
                accepted: false,
                gatekeeper_verdict: verdict,
                receipt,
                message: msg,
                updated_program: None,
            });
        }

        let Some(program) = program_opt else {
            let msg = format!("program `{pid}` not found");
            self.record_steering_audit(&pid, &actor, &cmd, false, &msg, &receipt, now)
                .await;
            return Ok(SteeringOutcome {
                accepted: false,
                gatekeeper_verdict: verdict,
                receipt,
                message: msg,
                updated_program: None,
            });
        };

        let outcome_msg;
        let updated_state = match &cmd.action {
            SteeringAction::PauseProgram { program_id } => {
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.paused = true;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!("Paused program `{program_id}`");
                snapshot
            }
            SteeringAction::ResumeProgram { program_id } => {
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.paused = false;
                st.emergency_halted = false;
                st.halt_reason = None;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!("Resumed program `{program_id}`");
                snapshot
            }
            SteeringAction::BoostPriority {
                program_id,
                multiplier,
                pin_fast_lane,
            } => {
                let clamped = sanitize_boost(*multiplier);
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.priority_multiplier = clamped;
                st.pin_fast_lane = *pin_fast_lane;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!(
                    "Set priority boost={clamped:.2}x (pin_fast_lane={pin_fast_lane}) for `{program_id}`"
                );
                snapshot
            }
            SteeringAction::UnstickProgram {
                program_id,
                requeue_dead_letters,
                reset_backoff,
            } => {
                let prev_unstuck_after = self
                    .steering
                    .lock()
                    .program_state(program_id)
                    .unstuck_after_unix;
                let reclaimed = self.store.reclaim_expired_leases_at(now).await?;
                let pulled_backoff = self.store.requeue_backoff_units(program_id, now).await?;
                let mut requeued_dl = 0_usize;
                if *requeue_dead_letters {
                    let dead_units = self
                        .store
                        .list_work_units(
                            Some(program_id),
                            Some(WorkUnitStatus::FailedPermanent),
                            256,
                        )
                        .await?;
                    let mut fresh = Vec::new();
                    for u in dead_units
                        .into_iter()
                        .filter(|u| u.updated_at_unix > prev_unstuck_after)
                    {
                        let new_id = format!(
                            "unstick_{}",
                            &blake3_hex(format!("{}:{now}", u.work_id).as_bytes())[..18]
                        );
                        fresh.push(WorkUnit {
                            work_id: new_id,
                            program_id: u.program_id,
                            asset_id: u.asset_id,
                            stage: u.stage,
                            priority_score: u.priority_score,
                            status: WorkUnitStatus::Queued,
                            attempt_count: 0,
                            max_attempts: u.max_attempts.max(3),
                            leased_by: None,
                            lease_expires_at: None,
                            resume_at_unix: None,
                            checkpoint_json: u.checkpoint_json,
                            created_at_unix: now,
                            updated_at_unix: now,
                        });
                    }
                    if !fresh.is_empty() {
                        requeued_dl = self.store.enqueue_work_units(fresh).await? as usize;
                    }
                }
                if *reset_backoff {
                    let prog_assets = self.store.list_assets(program_id, true, 512).await?;
                    let prog_units = self
                        .store
                        .list_work_units(Some(program_id), None, 512)
                        .await?;
                    let hosts = collect_program_backoff_hosts(&program, &prog_assets, &prog_units);
                    self.egress
                        .reset_hosts_backoff(hosts.iter().map(String::as_str));
                }
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.unstuck_after_unix = now;
                if *reset_backoff {
                    st.backoff_reset_at_unix = now;
                }
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!(
                    "Unstuck `{program_id}`: reclaimed={}, pulled_backoff={pulled_backoff}, requeued_dead_letters={requeued_dl}, reset_backoff={reset_backoff}",
                    reclaimed.requeued
                );
                snapshot
            }
            SteeringAction::SetRpsCap {
                program_id,
                max_rps,
            } => {
                let policy_ceil = program.policy.max_rps.max(0.1);
                let requested = if max_rps.is_finite() && *max_rps > 0.0 {
                    *max_rps
                } else {
                    0.1
                };
                let effective = requested.clamp(0.1, policy_ceil);
                let burst = (effective.ceil() as u32).max(1);
                self.egress
                    .gcra
                    .set_program_quota(program_id, GcraQuota::new(effective, burst));
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.rps_cap_override = Some(effective);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!(
                    "Set RPS cap for `{program_id}` to {effective:.2} RPS (policy ceiling {policy_ceil:.2} RPS)"
                );
                snapshot
            }
            SteeringAction::SetFocusMode { program_id, mode } => {
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.focus_mode = *mode;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!("Set focus mode for `{program_id}` to `{}`", mode.as_str());
                snapshot
            }
            SteeringAction::MuteAsset {
                program_id,
                asset_canonical,
                muted,
            } => {
                let norm = asset_canonical.trim().to_ascii_lowercase();
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                if *muted {
                    st.muted_assets.insert(norm.clone());
                } else {
                    st.muted_assets.remove(&norm);
                }
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!(
                    "{} asset `{norm}` in `{program_id}`",
                    if *muted { "Muted" } else { "Unmuted" }
                );
                snapshot
            }
            SteeringAction::MarkTestAccountsProvisioned {
                program_id,
                asset_canonical,
                role_count,
                role_labels,
                expires_at_unix,
            } => {
                let capped = (*role_count).min(2);
                let mut ctrl = self.steering.lock();
                ctrl.sessions_mut().mark_provisioned(
                    program_id,
                    asset_canonical.as_deref(),
                    capped,
                    role_labels,
                    *expires_at_unix,
                    now,
                );
                let st = ctrl.entry_mut(program_id);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg = format!(
                    "Marked {capped} test-account role(s) provisioned for `{program_id}` (non-secret metadata only)"
                );
                snapshot
            }
            SteeringAction::ForceNonCollidingPivot {
                program_id,
                source_id,
            } => {
                let query = if self
                    .store
                    .get_finding(source_id)
                    .await?
                    .is_some_and(|f| f.program_id == *program_id)
                {
                    CollisionCheckQuery::FindingKey {
                        finding_key: source_id.clone(),
                    }
                } else if self
                    .store
                    .get_hypothesis(source_id)
                    .await?
                    .is_some_and(|h| h.program_id == *program_id)
                {
                    CollisionCheckQuery::HypothesisId {
                        program_id: program_id.clone(),
                        hypothesis_id: source_id.clone(),
                    }
                } else {
                    CollisionCheckQuery::Candidate {
                        candidate: Box::new(CollisionCandidate {
                            candidate_id: source_id.clone(),
                            program_id: program_id.clone(),
                            target_url: "/api/v1/resource".into(),
                            component: "api".into(),
                            cwe_id: Some("CWE-79".into()),
                            cve_id: None,
                            rule_id: String::new(),
                            title: format!("Pivot source {source_id}"),
                            severity: FindingSeverity::Medium,
                            root_cause_tokens: vec!["api".into()],
                            latent_vec_64: None,
                            graph_node_id: None,
                        }),
                    }
                };
                let check = self.check_collision_and_pivots(&query).await?;
                if let Some(top_pivot) = check.advisory.pivots.first() {
                    let pivot_target =
                        resolve_pivot_target_url(&program, &top_pivot.target_endpoint_template);
                    let pivot_proposal = GatekeeperProposal {
                        target: scope_candidate_from_str(&pivot_target),
                        program_id: program_id.clone(),
                        asset_canonical: extract_host_from_url(&pivot_target)
                            .unwrap_or_else(|| pivot_target.clone()),
                        action_kind: GatekeeperActionKind::PassiveDiscovery,
                        scope_action: ScopeAction::Passive,
                        automation_policy: program.policy.automation_mode,
                        prohibited_classes: program.policy.prohibited_classes.clone(),
                        action_class_tag: None,
                        scope_distance: 0,
                        hypothesis_id: None,
                        action_hash: blake3_prefix_u64(
                            format!("pivot:{}:{now}", top_pivot.pivot_id).as_bytes(),
                        ),
                        fides_label: FidesLabel::trusted_policy(
                            format!("collision_pivot:{}", top_pivot.pivot_id),
                            now,
                        ),
                        sink_kind: SinkKind::HttpProbeTarget,
                        estimated_cost_usd: 0.0,
                        current_hypothesis_steps: 0,
                        program_window_steps: 0,
                        program_spend_usd: 0.0,
                        tarpit_blocked: false,
                        shard_config: ShardConfig::default(),
                        now_unix: now,
                    };
                    let (pv_verdict, pv_receipt) =
                        self.evaluate_gatekeeper_proposal(&pivot_proposal, &ast);
                    if !pv_verdict.is_allowed() {
                        let msg = format!(
                            "BehavioralGatekeeper denied pivot `{}`: {pv_verdict:?}",
                            top_pivot.pivot_id
                        );
                        self.record_steering_audit(
                            program_id,
                            &actor,
                            &cmd,
                            false,
                            &msg,
                            &pv_receipt,
                            now,
                        )
                        .await;
                        return Ok(SteeringOutcome {
                            accepted: false,
                            gatekeeper_verdict: pv_verdict,
                            receipt: pv_receipt,
                            message: msg,
                            updated_program: None,
                        });
                    }

                    let mut hyp = top_pivot.to_hypothesis(program_id, 0.45, 8);
                    hyp.target = pivot_target.clone();
                    let hyp_id = hyp.id.clone();
                    self.store.upsert_hypothesis(hyp).await?;
                    let work_id = format!(
                        "pv_{}",
                        &blake3_hex(
                            format!("{}:{}:{now}", top_pivot.pivot_id, pivot_target).as_bytes()
                        )[..18]
                    );
                    let unit = WorkUnit {
                        work_id: work_id.clone(),
                        program_id: program_id.clone(),
                        asset_id: pivot_target,
                        stage: Stage::TargetedDetection,
                        priority_score: (top_pivot.priority_score * 100.0).max(5.0),
                        status: WorkUnitStatus::Queued,
                        attempt_count: 0,
                        max_attempts: 3,
                        leased_by: None,
                        lease_expires_at: None,
                        resume_at_unix: None,
                        checkpoint_json: Some(
                            serde_json::json!({
                                "fast_track": true,
                                "pivot_id": top_pivot.pivot_id,
                                "hypothesis_id": hyp_id,
                            })
                            .to_string(),
                        ),
                        created_at_unix: now,
                        updated_at_unix: now,
                    };
                    self.store.enqueue_work_unit(unit).await?;
                    outcome_msg = format!(
                        "Enqueued non-colliding pivot `{}` (work_id={work_id}, hyp={hyp_id})",
                        top_pivot.title
                    );
                } else {
                    outcome_msg = format!(
                        "No higher-novelty non-colliding pivot available for `{source_id}` (verdict={:?})",
                        check.assessment.verdict
                    );
                }
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                snapshot
            }
            SteeringAction::EmergencyHaltProgram { program_id, reason } => {
                let redactor = SecretRedactor::new();
                let clean_reason = redactor.redact_str(reason).0;
                // Drain/pause active leased work units for this program immediately.
                for st_filter in [WorkUnitStatus::Leased, WorkUnitStatus::Running] {
                    let active = self
                        .store
                        .list_work_units(Some(program_id), Some(st_filter), 256)
                        .await?;
                    for u in active {
                        let _ = self
                            .store
                            .preempt_work_unit(&u.work_id, now + 3600, u.checkpoint_json.clone())
                            .await;
                    }
                }
                let mut ctrl = self.steering.lock();
                let st = ctrl.entry_mut(program_id);
                st.paused = true;
                st.emergency_halted = true;
                st.halt_reason = Some(clean_reason.clone());
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                let snapshot = st.clone();
                ctrl.save_atomic()?;
                outcome_msg =
                    format!("EMERGENCY HALT activated for `{program_id}`: {clean_reason}");
                snapshot
            }
        };

        self.record_steering_audit(&pid, &actor, &cmd, true, &outcome_msg, &receipt, now)
            .await;
        self.publish_event(
            "steer",
            outcome_msg.clone(),
            serde_json::json!({
                "program_id": pid,
                "actor": actor,
                "action": cmd.action.action_name(),
                "accepted": true,
                "receipt_blake3": receipt.receipt_blake3,
            }),
        );

        Ok(SteeringOutcome {
            accepted: true,
            gatekeeper_verdict: verdict,
            receipt,
            message: outcome_msg,
            updated_program: Some(updated_state),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn record_steering_audit(
        &self,
        program_id: &str,
        actor: &str,
        cmd: &SteeringCommand,
        accepted: bool,
        summary: &str,
        receipt: &GatekeeperReceipt,
        now_unix: i64,
    ) {
        let redactor = SecretRedactor::new();
        let entry = AuditLogEntry {
            audit_id: format!(
                "steer_{}",
                &blake3_hex(
                    format!("{}:{}:{}", receipt.receipt_blake3, actor, now_unix).as_bytes()
                )[..20]
            ),
            event_type: format!("steer:{}", cmd.action.action_name()),
            program_id: Some(program_id.to_owned()),
            actor: actor.to_owned(),
            summary: redactor.redact_str(summary).0,
            detail_json: serde_json::json!({
                "accepted": accepted,
                "action": cmd.action.action_name(),
                "reason": cmd.reason.as_deref().map(|r| redactor.redact_str(r).0),
                "receipt_seq": receipt.seq,
                "receipt_blake3": receipt.receipt_blake3,
                "verdict": receipt.verdict,
            })
            .to_string(),
            recorded_at: now_unix,
        };
        let _ = self.store.enqueue_audit_log(entry).await;
        let _ = self.store.flush_batched().await;
    }

    /// Ingests a strictly passive HTTP/TLS/API capture into the Frontier 2 [`PostureDriftEngine`]
    /// (zero active exploitation, zero raw cookie values) and updates per-program telemetry totals.
    pub fn ingest_posture_capture(&self, input: &RawCaptureInput) -> PostureRegressionReport {
        let report = self.posture_drift.lock().ingest_capture(input);
        let mut stats = self.posture_program_stats.lock();
        if !stats.contains_key(&report.program_id) && stats.len() >= 1_024 {
            if let Some(evict) = stats.keys().next().cloned() {
                stats.remove(&evict);
            }
        }
        let entry = stats.entry(report.program_id.clone()).or_default();
        if entry.origins.len() < 4_096 {
            entry.origins.insert(report.origin_key.clone());
        }
        entry.snapshots_ingested = entry.snapshots_ingested.saturating_add(1);
        entry.regressions_detected = entry
            .regressions_detected
            .saturating_add(report.regressions.len() as u64);
        if report.distribution_drift.distribution_drift_detected {
            entry.distribution_drifts = entry.distribution_drifts.saturating_add(1);
        }
        if report.boiling_frog_alert.is_some() {
            entry.boiling_frog_alerts = entry.boiling_frog_alerts.saturating_add(1);
        }
        report
    }

    /// Registers an explicit authorized program profile in Frontier 3 [`BlastRadiusCorrelator`]
    /// and marks it as pre-indexed so SQLite hydration preserves its custom parameters.
    ///
    /// # Errors
    /// Returns an error if `profile.program_id` fails fail-closed hygiene validation.
    pub fn register_blast_radius_program(&self, profile: ProgramPortfolioProfile) -> Result<()> {
        let pid = profile.program_id.trim().to_owned();
        self.blast_radius
            .lock()
            .register_program(profile)
            .context("blast-radius program registration rejected")?;
        let mut preindexed = self.blast_radius_preindexed_programs.lock();
        if preindexed.len() < 4_096 {
            preindexed.insert(pid);
        }
        Ok(())
    }

    /// Indexes an explicit FIDES `Public + Declassified` passive structural fingerprint in
    /// Frontier 3 [`BlastRadiusCorrelator`] and records its validated facets so read-only scans
    /// preserve and merge them with SQLite-derived assets without clobbering.
    ///
    /// # Errors
    /// Returns an error if any facet or identifier fails FIDES or secret-redaction checks.
    pub fn index_blast_radius_asset(
        &self,
        submission: &AuthorizedAssetFingerprint,
    ) -> Result<usize> {
        let count = self
            .blast_radius
            .lock()
            .index_asset(submission)
            .context("blast-radius asset indexing rejected")?;
        let pid = submission.program_id.trim().to_owned();
        let asset_key = submission.asset_canonical.trim().to_ascii_lowercase();
        let mut preindexed = self.blast_radius_preindexed_assets.lock();
        if !preindexed.contains_key(&(pid.clone(), asset_key.clone())) && preindexed.len() >= 16_384
        {
            if let Some(evict) = preindexed.keys().next().cloned() {
                preindexed.remove(&evict);
            }
        }
        preindexed.insert((pid, asset_key), submission.facets.clone());
        Ok(count)
    }

    /// Records a strictly passive RBAC/ABAC/multi-tenant [`PolicyObservation`] partitioned
    /// exclusively under `program_id` (enforcing zero cross-program data leakage).
    pub fn observe_role_policy(&self, program_id: &str, obs: &PolicyObservation) {
        let pid = program_id.trim();
        if pid.is_empty() {
            return;
        }
        let mut solvers = self.role_policies.lock();
        if !solvers.contains_key(pid) && solvers.len() >= 1_024 {
            if let Some(evict) = solvers.keys().next().cloned() {
                solvers.remove(&evict);
            }
        }
        solvers.entry(pid.to_owned()).or_default().observe(obs);
    }

    /// Frontier 1 (`lodestone race`, MCP `competition_race`): evaluates First-Mover Duplicate-Race
    /// half-lives, sub-critical Hawkes crowd intensities, and Empirical-Bayes zombie program SLA
    /// liquidity across active programs (strictly read-only).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn competition_race_snapshot(
        &self,
        program_id: Option<&str>,
    ) -> Result<CompetitionRaceSummary> {
        let now = now_unix_secs();
        let programs = self.store.list_programs().await?;
        let chaos_states = self.store.list_chaos_program_states().await?;
        let chaos_counts: BTreeMap<String, u64> = chaos_states
            .into_iter()
            .map(|s| {
                let c = decode_seen_hashes_zblob(&s.seen_hashes_zblob)
                    .map(|v| v.len() as u64)
                    .unwrap_or(s.last_count);
                (s.program_id, c)
            })
            .collect();

        let filtered: Vec<ProgramRecord> = programs
            .into_iter()
            .filter(|p| match program_id {
                Some(pid) => p.program_id == pid,
                None => p.active,
            })
            .take(64)
            .collect();

        let mut inputs: Vec<(ProgramMetrics, CompetitionRaceInput)> =
            Vec::with_capacity(filtered.len());
        for prog in &filtered {
            let deltas = self
                .store
                .list_delta_events(Some(&prog.program_id), 16)
                .await?;
            let delta_age_hours = deltas
                .iter()
                .map(|d| (now.saturating_sub(d.detected_at_unix).max(0) as f64) / 3600.0)
                .fold(f64::INFINITY, f64::min);
            let delta_age_hours = if delta_age_hours.is_finite() {
                delta_age_hours.max(0.05)
            } else {
                24.0
            };

            let metrics = program_to_metrics(prog, prog.includes.len().max(1) as u32);
            let rarity_mult = prog
                .includes
                .first()
                .map(|inc| {
                    let obs = observables_from_target(&inc.canonical);
                    let prof = RarityFeatureProfile::from_observables(
                        &asset_kind_from_target(&inc.canonical),
                        &obs,
                        &metrics,
                        None,
                        Some(&inc.canonical),
                        None,
                        Vec::new(),
                        0,
                    );
                    self.rarity.lock().assess(&prof).rarity_multiplier
                })
                .unwrap_or(1.0);
            let chaos_subdomain_count = chaos_counts.get(&prog.program_id).copied().unwrap_or(0);
            let prog_findings = self
                .store
                .list_findings(Some(&prog.program_id), None, 256)
                .await?;
            let stale_queue_age_hours = prog_findings
                .iter()
                .filter(|f| {
                    matches!(
                        f.status,
                        FindingStatus::PendingHumanReview
                            | FindingStatus::Corroborated
                            | FindingStatus::DisputedNeedsHumanReview
                    )
                })
                .map(|f| (now.saturating_sub(f.first_seen_unix).max(0) as f64) / 3600.0)
                .filter(|h| h.is_finite() && *h > 0.0)
                .reduce(f64::max);
            inputs.push((
                metrics,
                CompetitionRaceInput {
                    delta_age_hours,
                    investigation_lead_hours: 2.0,
                    chaos_subdomain_count,
                    rarity_multiplier: rarity_mult,
                    stale_queue_age_hours,
                    now_unix: now,
                },
            ));
        }

        let mut assessments = {
            let comp = self.competition.lock();
            inputs
                .iter()
                .map(|(m, inp)| comp.evaluate(m, inp))
                .collect::<Vec<_>>()
        };

        assessments.sort_by(|a, b| {
            b.race_urgency_multiplier
                .total_cmp(&a.race_urgency_multiplier)
                .then_with(|| {
                    a.first_mover_half_life_hours
                        .total_cmp(&b.first_mover_half_life_hours)
                })
                .then_with(|| a.program_id.cmp(&b.program_id))
        });

        let programs_evaluated = assessments.len();
        let shortest_half_life_hours = assessments
            .iter()
            .map(|a| a.first_mover_half_life_hours)
            .filter(|v| v.is_finite())
            .reduce(f64::min);
        let max_crowd_intensity = assessments
            .iter()
            .map(|a| a.total_crowd_intensity)
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        let mut zombie_alerts: Vec<_> = assessments
            .iter()
            .filter(|a| {
                matches!(
                    a.liquidity.verdict,
                    ZombieProgramVerdict::ZombieUnresponsive
                        | ZombieProgramVerdict::SlowSlaDegraded
                )
            })
            .map(|a| a.liquidity.clone())
            .collect();
        let zombie_program_count = zombie_alerts.len();
        zombie_alerts.truncate(16);
        assessments.truncate(25);

        Ok(CompetitionRaceSummary {
            programs_evaluated,
            zombie_program_count,
            shortest_half_life_hours,
            max_crowd_intensity,
            assessments,
            zombie_alerts,
        })
    }

    /// Frontier 2 (`lodestone drift`, MCP `posture_drift`): returns passive 6-axis security-posture
    /// lattice regressions and Page-Hinkley boiling-frog drift reports (strictly read-only).
    ///
    /// # Errors
    /// Returns an error only on unexpected state errors.
    pub async fn posture_drift_report(
        &self,
        program_id: Option<&str>,
    ) -> Result<PostureDriftSummary> {
        if let Some(pid) = program_id {
            let reports = self.posture_drift.lock().recent_reports(Some(pid), 25);
            let counters = self.posture_program_stats.lock().get(pid).cloned();
            let rep_origins = reports
                .iter()
                .map(|r| r.origin_key.as_str())
                .collect::<BTreeSet<_>>()
                .len();
            let rep_regressions: u64 = reports.iter().map(|r| r.regressions.len() as u64).sum();
            let rep_drifts = reports
                .iter()
                .filter(|r| r.distribution_drift.distribution_drift_detected)
                .count() as u64;
            let rep_bf = reports
                .iter()
                .filter(|r| r.boiling_frog_alert.is_some())
                .count() as u64;
            let tracked_origins = counters
                .as_ref()
                .map_or(rep_origins, |c| c.origins.len().max(rep_origins));
            let total_snapshots_ingested = counters.as_ref().map_or(reports.len() as u64, |c| {
                c.snapshots_ingested.max(reports.len() as u64)
            });
            let total_regressions_detected = counters.as_ref().map_or(rep_regressions, |c| {
                c.regressions_detected.max(rep_regressions)
            });
            let total_distribution_drifts = counters
                .as_ref()
                .map_or(rep_drifts, |c| c.distribution_drifts.max(rep_drifts));
            let total_boiling_frog_alerts = counters
                .as_ref()
                .map_or(rep_bf, |c| c.boiling_frog_alerts.max(rep_bf));
            Ok(PostureDriftSummary {
                tracked_origins,
                total_snapshots_ingested,
                total_regressions_detected,
                total_distribution_drifts,
                total_boiling_frog_alerts,
                recent_reports: reports,
            })
        } else {
            Ok(self.posture_drift.lock().summary())
        }
    }

    /// Frontier 3 (`lodestone blast-radius`, MCP `blast_radius_scan`): performs strictly FIDES
    /// `Public + Declassified`, secret-redacted cross-program blast-radius correlation and computes
    /// portfolio vendor-concentration HHI (strictly read-only; zero Program A leakage; all 4
    /// safety governance flags verified fail-closed).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn blast_radius_scan(
        &self,
        source_program_id: Option<&str>,
    ) -> Result<BlastRadiusSnapshot> {
        self.blast_radius_scan_with_facets(source_program_id, None, None)
            .await
    }

    /// Frontier 3 helper supporting explicit FIDES-labeled public `custom_facets` (used by MCP
    /// `blast_radius_scan` and integration tests) while preserving pre-indexed assets in
    /// `self.blast_radius` without overwriting them.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail or if explicit `custom_facets` fail fail-closed
    /// FIDES `Public + >= Declassified` / `SecretRedactor` validation.
    pub async fn blast_radius_scan_with_facets(
        &self,
        source_program_id: Option<&str>,
        finding_class_override: Option<&str>,
        custom_facets: Option<&[LabeledFacet]>,
    ) -> Result<BlastRadiusSnapshot> {
        const { assert!(BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED) };
        let now = now_unix_secs();
        let programs = self.store.list_programs().await?;
        let findings = self
            .list_redacted_findings(source_program_id, None, 100)
            .await?;

        // Build read-only snapshot clones so live correlator state is never mutated on polls.
        let mut corr = self.blast_radius.lock().clone();
        let preindexed_progs = self.blast_radius_preindexed_programs.lock().clone();
        let preindexed_assets = self.blast_radius_preindexed_assets.lock().clone();
        let mut program_assets_facets: BTreeMap<String, Vec<LabeledFacet>> = BTreeMap::new();

        // Seed query facets from explicitly pre-indexed rich passive facets first so custom
        // facets (e.g. OpenApiSkeletonHash, JsChunkHash, GraphQlTypeHash) are never omitted.
        for ((pid, _), facets) in &preindexed_assets {
            program_assets_facets
                .entry(pid.clone())
                .or_default()
                .extend(facets.clone());
        }

        // Ensure an explicitly requested `source_program_id` is never truncated by `.take(64)`.
        let mut selected_programs: Vec<ProgramRecord> = Vec::with_capacity(programs.len().min(64));
        if let Some(src_pid) = source_program_id {
            if let Some(src_prog) = programs.iter().find(|p| p.program_id == src_pid) {
                selected_programs.push(src_prog.clone());
            }
        }
        for prog in &programs {
            if selected_programs.len() >= 64 {
                break;
            }
            if source_program_id.is_some_and(|src_pid| prog.program_id == src_pid) {
                continue;
            }
            selected_programs.push(prog.clone());
        }

        for prog in &selected_programs {
            if !preindexed_progs.contains(&prog.program_id) {
                let metrics = program_to_metrics(prog, prog.includes.len().max(1) as u32);
                let exp_bounty = self.scorer.compute_expected_payout_usd(&metrics);
                let mut profile = ProgramPortfolioProfile::active(&prog.program_id, exp_bounty);
                profile.active = prog.active;
                let _ = corr.register_program(profile);
            }

            let assets = self.store.list_assets(&prog.program_id, true, 32).await?;
            let targets: Vec<String> = if assets.is_empty() {
                prog.includes
                    .iter()
                    .take(8)
                    .map(|r| r.canonical.clone())
                    .collect()
            } else {
                assets.into_iter().map(|a| a.canonical_value).collect()
            };
            for target in targets {
                let raw_trimmed = target.trim();
                // Reject raw secrets/control chars BEFORE lowercasing so case-sensitive rules
                // (e.g. `AKIA[A-Z0-9]{16}`) cannot be bypassed via `.to_ascii_lowercase()`.
                if raw_trimmed.is_empty()
                    || raw_trimmed.contains('?')
                    || raw_trimmed.contains('#')
                    || raw_trimmed.contains('@')
                    || contains_raw_secret_or_control(raw_trimmed)
                {
                    continue;
                }
                let clean_asset = raw_trimmed.trim_start_matches("*.").to_ascii_lowercase();
                if clean_asset.is_empty() {
                    continue;
                }
                let obs = observables_from_target(&clean_asset);
                let mut facets = Vec::new();
                for tech in &obs.technologies {
                    facets.push(LabeledFacet::public_declassified(
                        FingerprintFacet::TechCpeVersion(tech.clone()),
                        "daemon:passive_asset",
                        now,
                    ));
                }
                if obs.has_api_or_graphql {
                    facets.push(LabeledFacet::public_declassified(
                        FingerprintFacet::TechCpeVersion("api-surface".to_owned()),
                        "daemon:passive_asset",
                        now,
                    ));
                }
                if obs.has_auth_or_sso {
                    facets.push(LabeledFacet::public_declassified(
                        FingerprintFacet::TechCpeVersion("sso-auth".to_owned()),
                        "daemon:passive_asset",
                        now,
                    ));
                }
                if !facets.is_empty() {
                    program_assets_facets
                        .entry(prog.program_id.clone())
                        .or_default()
                        .extend(facets.clone());
                    let asset_key = (prog.program_id.clone(), clean_asset.clone());
                    if !preindexed_assets.contains_key(&asset_key) {
                        let fp = AuthorizedAssetFingerprint {
                            program_id: prog.program_id.clone(),
                            asset_canonical: clean_asset,
                            facets,
                            first_mover_prob: None,
                            collision_prob: None,
                            vendor_cluster: obs.technologies.first().cloned(),
                        };
                        let _ = corr.index_asset(&fp);
                    }
                }
            }
        }

        if let Some(supplied) = custom_facets {
            let src_pid = source_program_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("adhoc:source");
            let f_class = finding_class_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("CWE-200");
            let query = BlastRadiusQuery::new(src_pid, f_class, supplied.to_vec());
            let mut report = corr
                .correlate(&query)
                .context("FIDES/blast-radius correlation rejected")?;
            report
                .opportunities
                .retain(|opp| opp.verify_isolation_invariants(src_pid));
            let top_opportunities = report.opportunities.iter().take(25).cloned().collect();
            let portfolio_hhi = corr.portfolio_hhi();
            return Ok(BlastRadiusSnapshot {
                portfolio_hhi,
                reports: vec![report],
                top_opportunities,
                auto_submit_prohibited: BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
            });
        }

        let mut source_queries: Vec<(String, String, Vec<LabeledFacet>)> = Vec::new();
        if let Some(pid) = source_program_id {
            let mut f_class = finding_class_override
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| {
                    findings
                        .iter()
                        .find(|f| f.program_id == pid)
                        .and_then(|f| f.cwe_id.clone())
                })
                .unwrap_or_else(|| "CWE-200".to_owned());
            if f_class.trim().is_empty() {
                f_class = "CWE-200".to_owned();
            }
            let facets = program_assets_facets.get(pid).cloned().unwrap_or_default();
            source_queries.push((pid.to_owned(), f_class, facets));
        } else {
            let mut seen_progs = std::collections::BTreeSet::new();
            for f in &findings {
                if seen_progs.len() >= 8 {
                    break;
                }
                if seen_progs.insert(f.program_id.clone()) {
                    let f_class = f
                        .cwe_id
                        .clone()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| "CWE-200".to_owned());
                    let mut facets = program_assets_facets
                        .get(&f.program_id)
                        .cloned()
                        .unwrap_or_default();
                    let obs = observables_from_target(&f.target_url);
                    for tech in obs.technologies {
                        facets.push(LabeledFacet::public_declassified(
                            FingerprintFacet::TechCpeVersion(tech),
                            "daemon:passive_finding_tech",
                            now,
                        ));
                    }
                    source_queries.push((f.program_id.clone(), f_class, facets));
                }
            }
            if source_queries.is_empty() {
                if let Some((pid, facets)) = program_assets_facets.iter().next() {
                    source_queries.push((pid.clone(), "CWE-200".to_owned(), facets.clone()));
                }
            }
        }

        let portfolio_hhi = corr.portfolio_hhi();
        let mut reports = Vec::new();
        let mut top_opportunities = Vec::new();

        for (src_pid, finding_class, facets) in source_queries.into_iter().take(8) {
            let query = BlastRadiusQuery::new(&src_pid, &finding_class, facets);
            let res = corr.correlate(&query);
            let mut report = if source_program_id.is_some() {
                res.context("FIDES/blast-radius correlation rejected")?
            } else {
                match res {
                    Ok(r) => r,
                    Err(_) => continue,
                }
            };
            report
                .opportunities
                .retain(|opp| opp.verify_isolation_invariants(&src_pid));
            for opp in &report.opportunities {
                top_opportunities.push(opp.clone());
            }
            reports.push(report);
        }

        top_opportunities.sort_by(|a, b| {
            b.blast_ev_usd
                .total_cmp(&a.blast_ev_usd)
                .then_with(|| a.target_program_id.cmp(&b.target_program_id))
                .then_with(|| a.target_asset_canonical.cmp(&b.target_asset_canonical))
        });
        top_opportunities.truncate(25);

        Ok(BlastRadiusSnapshot {
            portfolio_hhi,
            reports,
            top_opportunities,
            auto_submit_prohibited: BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
        })
    }

    /// Frontier 4 (`lodestone policy-matrix`, MCP `policy_matrix_audit`): evaluates Lindley
    /// multi-hypothesis Expected Information Gain (`EIG_ROI`), infers passive role partial-order
    /// DAGs, detects algebraic RBAC/ABAC/multi-tenant anomalies, and computes marginal test-account
    /// provisioning ROI (`TestAccountRoiPlan`, strictly read-only & passive).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn policy_matrix_audit(
        &self,
        program_id: Option<&str>,
    ) -> Result<Vec<EigPolicySummary>> {
        let now = now_unix_secs();
        let redactor = SecretRedactor::new();
        let programs = self.store.list_programs().await?;
        let hypotheses = self.list_all_hypotheses(program_id, 100).await?;
        let sessions = self.steering.lock().sessions().clone();
        let planner = self.eig_planner.lock().clone();
        let solvers = self.role_policies.lock().clone();

        let filtered: Vec<ProgramRecord> = programs
            .into_iter()
            .filter(|p| match program_id {
                Some(pid) => p.program_id == pid,
                None => p.active,
            })
            .take(16)
            .collect();

        let mut out = Vec::with_capacity(filtered.len());
        for prog in &filtered {
            let solver = solvers.get(&prog.program_id).cloned().unwrap_or_default();
            let metrics = program_to_metrics(prog, prog.includes.len().max(1) as u32);
            let base_ev = self.scorer.compute_expected_payout_usd(&metrics).max(100.0);

            let prog_hyps: Vec<&Hypothesis> = hypotheses
                .iter()
                .filter(|h| h.program_id == prog.program_id)
                .take(8)
                .collect();
            let mut joint_specs: Vec<JointHypothesisSpec> = if prog_hyps.is_empty() {
                vec![
                    JointHypothesisSpec {
                        hypothesis_id: format!("eig_authz_{}", prog.program_id),
                        hypothesis_class: "bola_idor".to_owned(),
                        prior_prob: 0.35,
                        expected_net_value_usd: base_ev,
                        is_null_hypothesis: false,
                    },
                    JointHypothesisSpec {
                        hypothesis_id: format!("eig_bfla_{}", prog.program_id),
                        hypothesis_class: "bfla".to_owned(),
                        prior_prob: 0.20,
                        expected_net_value_usd: base_ev * 0.85,
                        is_null_hypothesis: false,
                    },
                    JointHypothesisSpec {
                        hypothesis_id: format!("eig_null_{}", prog.program_id),
                        hypothesis_class: "benign_null".to_owned(),
                        prior_prob: 0.45,
                        expected_net_value_usd: 0.0,
                        is_null_hypothesis: true,
                    },
                ]
            } else {
                let mut specs: Vec<JointHypothesisSpec> = prog_hyps
                    .iter()
                    .map(|h| {
                        let p = if h.log_odds.is_finite() {
                            (1.0 / (1.0 + (-h.log_odds.clamp(-12.0, 12.0)).exp())).clamp(0.01, 0.99)
                        } else {
                            0.5
                        };
                        JointHypothesisSpec {
                            hypothesis_id: h.id.clone(),
                            hypothesis_class: h.vuln_class.clone(),
                            prior_prob: p,
                            expected_net_value_usd: base_ev,
                            is_null_hypothesis: matches!(h.state, HypothesisState::Refuted),
                        }
                    })
                    .collect();
                if !specs.iter().any(|s| s.is_null_hypothesis) {
                    specs.push(JointHypothesisSpec {
                        hypothesis_id: format!("eig_null_{}", prog.program_id),
                        hypothesis_class: "benign_null".to_owned(),
                        prior_prob: 0.35,
                        expected_net_value_usd: 0.0,
                        is_null_hypothesis: true,
                    });
                }
                specs
            };
            joint_specs.truncate(16);

            let current_roles = sessions.available_role_count(&prog.program_id, None, now);
            let has_priv = sessions.list_metadata().iter().any(|s| {
                s.program_id == prog.program_id
                    && s.verified_healthy
                    && !s.is_expired(now)
                    && (s.role_name.to_ascii_lowercase().contains("admin")
                        || s.role_name.to_ascii_lowercase().contains("priv"))
            });
            let target_id = prog
                .includes
                .first()
                .map(|r| r.canonical.clone())
                .unwrap_or_else(|| prog.program_id.clone());

            out.push(solver.summarize_with_eig(
                &target_id,
                &planner,
                &joint_specs,
                &ALL_CLOSED_ACTIONS,
                current_roles,
                has_priv,
            ));
        }

        // If no matching SQLite programs exist, ONLY emit summaries from solvers scoped to the
        // exact requested program (or each observed program individually when unfiltered).
        if out.is_empty() {
            let fallback_specs = |pid: &str| {
                vec![
                    JointHypothesisSpec {
                        hypothesis_id: format!("eig_authz_{pid}"),
                        hypothesis_class: "bola_idor".to_owned(),
                        prior_prob: 0.4,
                        expected_net_value_usd: 1_000.0,
                        is_null_hypothesis: false,
                    },
                    JointHypothesisSpec {
                        hypothesis_id: format!("eig_null_{pid}"),
                        hypothesis_class: "benign_null".to_owned(),
                        prior_prob: 0.6,
                        expected_net_value_usd: 0.0,
                        is_null_hypothesis: true,
                    },
                ]
            };
            if let Some(pid) = program_id {
                if let Some(solver) = solvers.get(pid).filter(|s| s.cell_count() > 0) {
                    let safe_pid = sanitize_ansi_cwe150(&redactor.redact_str(pid).0);
                    let specs = fallback_specs(&safe_pid);
                    out.push(solver.summarize_with_eig(
                        &safe_pid,
                        &planner,
                        &specs,
                        &ALL_CLOSED_ACTIONS,
                        0,
                        false,
                    ));
                }
            } else {
                for (pid, solver) in solvers.iter().filter(|(_, s)| s.cell_count() > 0).take(16) {
                    let safe_pid = sanitize_ansi_cwe150(&redactor.redact_str(pid).0);
                    let specs = fallback_specs(&safe_pid);
                    out.push(solver.summarize_with_eig(
                        &safe_pid,
                        &planner,
                        &specs,
                        &ALL_CLOSED_ACTIONS,
                        0,
                        false,
                    ));
                }
            }
        }

        Ok(out)
    }

    /// Frontier 5 (`lodestone findings cluster`, MCP `chain_shapley_cluster`): computes exact
    /// (`|N| <= 12`) or deterministic antithetic Monte Carlo Shapley attributions + Grabisch-Roubens
    /// chain synergy indices and clusters secret-redacted findings into consolidated pre-CVD root-cause
    /// bundle plans preventing self-duplicate reports (zero auto-submission).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn chain_shapley_cluster(
        &self,
        program_id: Option<&str>,
    ) -> Result<ChainShapleyClusterSnapshot> {
        const { assert!(SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED) };
        let findings = self.list_redacted_findings(program_id, None, 256).await?;
        let redactor = SecretRedactor::new();
        let safe_filter_pid =
            program_id.map(|pid| sanitize_ansi_cwe150(&redactor.redact_str(pid).0));
        if findings.is_empty() {
            return Ok(ChainShapleyClusterSnapshot {
                shapley_reports: Vec::new(),
                root_cause_clusters: Some(RootCauseClusterReport {
                    program_id: safe_filter_pid.unwrap_or_else(|| "multi".to_owned()),
                    input_finding_count: 0,
                    consolidated_bundle_count: 0,
                    total_self_duplicate_reports_prevented: 0,
                    bundles: Vec::new(),
                    auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
                }),
                total_self_duplicates_prevented: 0,
                auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
            });
        }

        let mut graph = ChainGraph::new();
        let mut by_prog: BTreeMap<String, Vec<ClusterableFinding>> = BTreeMap::new();
        for f in &findings {
            graph.ingest_finding(f);
            by_prog
                .entry(f.program_id.clone())
                .or_default()
                .push(ClusterableFinding::from_finding(f));
        }

        let min_cut = ChokePointMinCutAnalyzer::new();
        let mut shapley_reports = Vec::new();
        let mut all_bundles = Vec::new();
        let mut total_input = 0_usize;
        let mut total_prevented = 0_usize;

        for (pid, items) in by_prog.into_iter().take(16) {
            let shapley = self.shapley_attributor.attribute_graph(&graph, &pid);
            let cut_plan = min_cut.analyze(&graph, &pid);
            let report = self
                .root_cause_clusterer
                .cluster(&items, Some(&shapley), Some(&cut_plan));
            total_input = total_input.saturating_add(report.input_finding_count);
            total_prevented =
                total_prevented.saturating_add(report.total_self_duplicate_reports_prevented);
            all_bundles.extend(report.bundles);
            shapley_reports.push(shapley);
        }

        let consolidated_bundle_count = all_bundles.len();
        let report_pid = safe_filter_pid.unwrap_or_else(|| {
            if shapley_reports.len() == 1 {
                shapley_reports[0].program_id.clone()
            } else {
                "multi".to_owned()
            }
        });

        Ok(ChainShapleyClusterSnapshot {
            shapley_reports,
            root_cause_clusters: Some(RootCauseClusterReport {
                program_id: report_pid,
                input_finding_count: total_input,
                consolidated_bundle_count,
                total_self_duplicate_reports_prevented: total_prevented,
                bundles: all_bundles,
                auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
            }),
            total_self_duplicates_prevented: total_prevented,
            auto_submit_prohibited: SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
        })
    }

    /// Frontier 6a (`lodestone scorecard --fdr`): computes a Wang-Ramdas e-BH fleet-wide
    /// finite-sample FDR certificate across active hypotheses using live anytime-valid
    /// [`HypothesisEProcess::e_value`] martingales (`E_t`, strictly satisfying
    /// `E_{H_0}[E_t] <= 1` by Optional Stopping Theorem; unprobed fallback hypotheses
    /// default to neutral `1.0`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn fleet_fdr_certificate(&self, program_id: Option<&str>) -> Result<FdrCertificate> {
        let hypotheses = self.list_all_hypotheses(program_id, 256).await?;
        let ep_guard = self.e_processes.lock();
        let candidates: Vec<FleetHypothesisEValue> = hypotheses
            .iter()
            .map(|h| {
                let e_val = if let Some(ep) = ep_guard.get(&h.id) {
                    ep.e_value()
                } else if matches!(h.state, HypothesisState::Refuted) {
                    0.0
                } else if (h.seen_action_hashes.is_empty() && h.proof_receipt.is_none())
                    || !h.log_odds.is_finite()
                {
                    1.0
                } else {
                    let p = 1.0 / (1.0 + (-h.log_odds.clamp(-12.0, 12.0)).exp());
                    (p / (1.0 - p).max(1e-6)).clamp(0.0, 1e6)
                };
                FleetHypothesisEValue {
                    program_id: h.program_id.clone(),
                    hypothesis_id: h.id.clone(),
                    e_value: e_val,
                }
            })
            .collect();
        drop(ep_guard);
        Ok(self.ebh_controller.evaluate(&candidates))
    }

    /// Frontier 6b: returns passive per-origin [`ComplianceStressMartingale`] telemetry & advisories.
    #[must_use]
    pub fn compliance_stress_summary(&self) -> ComplianceStressSummary {
        let guard = self.compliance_martingale.lock();
        let tracked_origins = guard.tracked_origin_count();
        let mut active_advisories = guard.active_advisories();
        active_advisories.truncate(25);
        ComplianceStressSummary {
            tracked_origins,
            active_advisories,
        }
    }

    /// Returns the combined calibration scorecard, fleet e-BH FDR certificate, and passive
    /// compliance stress martingale status (`lodestone scorecard --fdr`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn scorecard_with_fdr(&self, program_id: Option<&str>) -> Result<ScorecardWithFdr> {
        let scorecard = self.scorecard();
        let fdr_certificate = self.fleet_fdr_certificate(program_id).await?;
        let compliance_stress = self.compliance_stress_summary();
        Ok(ScorecardWithFdr {
            scorecard,
            fdr_certificate,
            compliance_stress,
        })
    }

    /// Evaluates deterministic live [`AlertItem`]s across all 9 alert categories.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn alerts_snapshot(&self) -> Result<Vec<AlertItem>> {
        let snap = self.control_plane_snapshot(false).await?;
        Ok(snap.alerts)
    }

    /// Synthesizes the complete secret-redacted, bounded [`ControlPlaneSnapshot`] unifying
    /// all 6 views for `lodestone tui`, `GET /api/control-plane`, and MCP inspection.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn control_plane_snapshot(&self, read_only: bool) -> Result<ControlPlaneSnapshot> {
        let now = now_unix_secs();
        let redactor = SecretRedactor::new();
        let wd = self.watchdog.evaluate_once(None).await;
        let programs = self.store.list_programs().await?;
        let work_units = self.store.list_work_units(None, None, 1000).await?;
        let findings = self.list_redacted_findings(None, None, 100).await?;
        let hypotheses = self.list_all_hypotheses(None, 100).await?;
        let rankings = self.rank_targets_enriched(50).await?;
        let auth_plan = self.footprint_batch_plan(None).await?;
        let chain_analysis = self.analyze_chains(None, false).await?;
        let (doctor_ts, doctor_report) = match tokio::time::timeout(
            Duration::from_secs(2),
            self.cached_doctor_report_with_timestamp(false),
        )
        .await
        {
            Ok((ts, report)) => (ts, report),
            Err(_) => {
                if let Some((ts, stale)) = self.doctor_cache.lock().as_ref() {
                    (*ts, stale.clone())
                } else {
                    (0, self.fast_doctor_fallback(wd.clone()))
                }
            }
        };
        let doctor_summary = summarize_doctor_report(&doctor_report, doctor_ts);
        let scorecard = self.scorecard();
        let lejepa_train_steps = self.router.world_model().read().train_steps();
        let gatekeeper_status = self.gatekeeper_status_snapshot();
        let tarpit_blocks = self.tarpit_blocks.load(Ordering::Relaxed);

        let (steering_map, sessions_list, sessions_reg) = {
            let guard = self.steering.lock();
            (
                guard.all_programs().clone(),
                guard.sessions().list_metadata().to_vec(),
                guard.sessions().clone(),
            )
        };

        // Aggregate Chaos stats
        let chaos_states = self.store.list_chaos_program_states().await?;
        let mut total_tracked_hashes = 0_u64;
        for s in &chaos_states {
            let c = decode_seen_hashes_zblob(&s.seen_hashes_zblob)
                .map(|v| v.len() as u64)
                .unwrap_or(s.last_count);
            total_tracked_hashes = total_tracked_hashes.saturating_add(c);
        }

        // Work queue breakdown & per-program stuck observations
        let mut wq = WorkQueueCounts::default();
        let mut dl_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut bo_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut overdue_bo_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut q_by_prog: BTreeMap<String, usize> = BTreeMap::new();

        for u in &work_units {
            let unstuck_after = steering_map
                .get(&u.program_id)
                .map_or(0, |st| st.unstuck_after_unix);
            match u.status {
                WorkUnitStatus::Queued => {
                    wq.queued += 1;
                    *q_by_prog.entry(u.program_id.clone()).or_default() += 1;
                }
                WorkUnitStatus::Leased | WorkUnitStatus::Running => {
                    wq.leased_or_running += 1;
                }
                WorkUnitStatus::PausedBackoff | WorkUnitStatus::FailedRetryable => {
                    wq.paused_backoff += 1;
                    *bo_by_prog.entry(u.program_id.clone()).or_default() += 1;
                    if u.resume_at_unix.is_some_and(|r| r < now.saturating_sub(30)) {
                        *overdue_bo_by_prog.entry(u.program_id.clone()).or_default() += 1;
                    }
                }
                WorkUnitStatus::FailedPermanent => {
                    if u.updated_at_unix > unstuck_after {
                        wq.dead_letter += 1;
                        *dl_by_prog.entry(u.program_id.clone()).or_default() += 1;
                    }
                }
                WorkUnitStatus::Completed => {
                    wq.completed += 1;
                }
                WorkUnitStatus::CancelledScopeRevoked => {}
            }
        }

        // Top EV per program from rankings
        let mut top_ev_by_prog: BTreeMap<String, f64> = BTreeMap::new();
        for r in &rankings {
            let slot = top_ev_by_prog
                .entry(r.entry.program_id.clone())
                .or_insert(0.0);
            if r.entry.breakdown.ev_per_pod_sec > *slot {
                *slot = r.entry.breakdown.ev_per_pod_sec;
            }
        }

        // Inspect per-program WAF backoff storms
        let mut waf_storms = Vec::new();
        let mut program_rows = Vec::with_capacity(programs.len());
        let mut stuck_programs = Vec::new();
        let mut programs_active = 0_usize;
        let mut programs_paused = 0_usize;
        let mono_now = std::time::Instant::now();

        for prog in &programs {
            let st = steering_map
                .get(&prog.program_id)
                .cloned()
                .unwrap_or_else(|| {
                    crate::control_plane::ProgramSteeringState::new(&prog.program_id)
                });
            if prog.active {
                programs_active += 1;
            }
            if st.is_stopped() {
                programs_paused += 1;
            }
            let policy_max_rps = prog.policy.max_rps.max(0.1);
            let effective_rps_cap = st
                .rps_cap_override
                .map_or(policy_max_rps, |v| v.clamp(0.1, policy_max_rps));

            let mut waf_throttled_hosts = 0_usize;
            for inc in prog.includes.iter().take(16) {
                let host = inc.canonical.trim_start_matches("*.");
                let snap = self.egress.backoff.snapshot_at(host, mono_now);
                if snap.ewma_throttle_rate >= 0.5 || snap.consecutive_throttles >= 3 {
                    waf_throttled_hosts += 1;
                    waf_storms.push(WafStormObservation {
                        program_id: prog.program_id.clone(),
                        host: host.to_owned(),
                        ewma_throttle_rate: snap.ewma_throttle_rate,
                        consecutive_throttles: snap.consecutive_throttles,
                        current_rps: effective_rps_cap,
                    });
                }
            }

            let dl_count = dl_by_prog.get(&prog.program_id).copied().unwrap_or(0);
            let bo_count = bo_by_prog.get(&prog.program_id).copied().unwrap_or(0);
            let overdue_bo = overdue_bo_by_prog
                .get(&prog.program_id)
                .copied()
                .unwrap_or(0);
            if dl_count > 0 || overdue_bo > 0 {
                stuck_programs.push(StuckProgramObservation {
                    program_id: prog.program_id.clone(),
                    dead_letter_count: dl_count,
                    overdue_backoff_count: overdue_bo,
                });
            }

            let role_count = sessions_reg.available_role_count(&prog.program_id, None, now);
            program_rows.push(ProgramControlRow {
                program_id: prog.program_id.clone(),
                name: redactor.redact_str(&prog.name).0,
                offers_bounty: prog.offers_bounty,
                active: prog.active,
                paused: st.paused,
                emergency_halted: st.emergency_halted,
                halt_reason: st.halt_reason,
                focus_mode: st.focus_mode,
                priority_multiplier: st.priority_multiplier,
                pin_fast_lane: st.pin_fast_lane,
                effective_rps_cap,
                policy_max_rps,
                dead_letter_count: dl_count,
                backoff_count: bo_count,
                queued_count: q_by_prog.get(&prog.program_id).copied().unwrap_or(0),
                waf_throttled_hosts,
                available_role_count: role_count,
                muted_asset_count: st.muted_assets.len(),
                top_ev_per_pod_sec: top_ev_by_prog.get(&prog.program_id).copied().unwrap_or(0.0),
            });
        }

        // Collision pivot scan on top recent hypotheses (bounded to <= 12 items for sub-ms ticks).
        // Hydrate collision index + ChainGraph ONCE per snapshot instead of 12x!
        let mut collision_pivots = Vec::new();
        if !hypotheses.is_empty() {
            let local_findings = self.list_redacted_findings(None, None, 256).await?;
            let mut graph = ChainGraph::new();
            {
                let mut engine = self.collision.lock();
                for f in &local_findings {
                    engine.ingest_local_finding(f, "web", Vec::new(), None);
                    graph.ingest_finding(f);
                }
            }
            for h in hypotheses.iter().take(12) {
                let res = self.evaluate_collision_candidate_with_graph(
                    &CollisionCandidate::from_hypothesis(h),
                    &graph,
                );
                if matches!(
                    res.assessment.verdict,
                    CollisionVerdict::PartialOverlap | CollisionVerdict::HighCollisionDuplicate
                ) {
                    collision_pivots.push(CollisionPivotItem {
                        source_id: h.id.clone(),
                        program_id: h.program_id.clone(),
                        target: redactor.redact_str(&h.target).0,
                        collision_prob: res.assessment.collision_prob,
                        verdict: res.assessment.verdict,
                        accepted_pivots: res.advisory.pivots,
                    });
                }
            }
        }

        let max_bayesian_sink_risk = chain_analysis
            .programs
            .iter()
            .map(|p| p.bayesian_risk.aggregate_sink_risk)
            .fold(0.0_f64, f64::max);
        let min_cut_node_count: usize = chain_analysis
            .programs
            .iter()
            .map(|p| p.remediation_cut_plan.min_cut_nodes.len())
            .sum();

        let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
            now_unix: now,
            watchdog: &wd,
            gatekeeper_telemetry: &gatekeeper_status.telemetry,
            tarpit_blocks,
            scorecard: &scorecard,
            findings: &findings,
            stuck_programs: &stuck_programs,
            waf_storms: &waf_storms,
            auth_plan: &auth_plan,
            sessions: &sessions_list,
            collision_pivots: &collision_pivots,
            doctor: &doctor_summary,
        });
        let alert_counts = AlertCounts::from_alerts(&alerts);

        let findings_pending_review = findings
            .iter()
            .filter(|f| {
                matches!(
                    f.status,
                    FindingStatus::Corroborated
                        | FindingStatus::PendingHumanReview
                        | FindingStatus::DisputedNeedsHumanReview
                )
            })
            .count();

        let (
            race_summary,
            posture_regressions,
            blast_radius,
            eig_policy_summary,
            shapley_clusters,
            fdr_certificate,
        ) = tokio::join!(
            self.competition_race_snapshot(None),
            self.posture_drift_report(None),
            self.blast_radius_scan(None),
            self.policy_matrix_audit(None),
            self.chain_shapley_cluster(None),
            self.fleet_fdr_certificate(None),
        );
        let frontiers = FrontiersSnapshot {
            race_summary: race_summary.unwrap_or_default(),
            posture_regressions: posture_regressions.unwrap_or_default(),
            blast_radius: blast_radius.unwrap_or_default(),
            eig_policy_summary: eig_policy_summary.unwrap_or_default(),
            shapley_clusters: shapley_clusters.unwrap_or_default(),
            fdr_certificate: fdr_certificate.ok(),
            compliance_stress: self.compliance_stress_summary(),
        };

        Ok(ControlPlaneSnapshot {
            meta: ControlPlaneMeta {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                profile: pod_profile_slug(self.config.profile).to_owned(),
                shard_index: self.config.shard.index,
                shard_total: self.config.shard.total,
                paused: self.is_paused(),
                read_only,
                generated_at_unix: now,
                zero_auto_submission_enforced: true,
            },
            watchdog: wd,
            alerts,
            alert_counts,
            overview: OverviewSummary {
                programs_total: programs.len(),
                programs_active,
                programs_paused,
                work_queue: wq,
                chaos: ChaosOverviewSummary {
                    tracked_programs: chaos_states.len(),
                    total_tracked_hashes,
                },
                findings_pending_review,
                pod_hours_saved: scorecard.pod_hours_saved,
                tarpit_blocks,
            },
            programs: program_rows,
            rankings,
            auth_lanes: AuthLanesSnapshot {
                plan: auth_plan,
                sessions: sessions_list,
            },
            hypotheses_and_collisions: HypothesesAndCollisionsSnapshot {
                hypotheses,
                collision_pivots,
                chains_summary: ChainsSummary {
                    total_chains: chain_analysis.total_chains,
                    max_bayesian_sink_risk,
                    min_cut_node_count,
                },
            },
            findings_review: FindingsReviewSnapshot {
                findings,
                cvd_ready: doctor_summary.cvd_ready,
                zero_auto_submission_enforced: true,
            },
            gatekeeper_and_health: GatekeeperAndHealthSnapshot {
                gatekeeper: gatekeeper_status,
                scorecard,
                lejepa_train_steps,
                doctor: doctor_summary,
            },
            frontiers,
        })
    }
}

struct ProgramLevelControlScope<'a> {
    ast: &'a CompiledScopeAst,
    allow_non_host_program: Option<(&'a str, &'a str)>,
}

impl ScopeEvaluator for ProgramLevelControlScope<'_> {
    fn evaluate(
        &self,
        candidate: &ScopeCandidate,
        action: ScopeAction,
    ) -> lodestone_core::ScopeDecision {
        let decision = self.ast.evaluate(candidate, action);
        if decision.is_allowed() {
            return decision;
        }
        if matches!(action, ScopeAction::Passive) {
            if let Some((pid, rule_id)) = self.allow_non_host_program {
                return lodestone_core::ScopeDecision::Allow {
                    program_id: pid.to_owned(),
                    rule_id: rule_id.to_owned(),
                    eligible_for_bounty: false,
                };
            }
        }
        decision
    }

    fn evaluate_ip(
        &self,
        ip: std::net::IpAddr,
        action: ScopeAction,
    ) -> lodestone_core::ScopeDecision {
        self.ast.evaluate_ip(ip, action)
    }

    fn evaluate_cname_chain(
        &self,
        cnames: &[String],
        action: ScopeAction,
    ) -> lodestone_core::ScopeDecision {
        self.ast.evaluate_cname_chain(cnames, action)
    }
}

fn representative_non_host_rule(
    program: &ProgramRecord,
) -> Option<(ScopeCandidate, String, String)> {
    for rule in &program.includes {
        if rule.is_exclusion {
            continue;
        }
        match &rule.kind {
            AssetKind::Asn { asn } => {
                let host = format!("as{asn}.asn.program");
                return Some((
                    ScopeCandidate::Host { host: host.clone() },
                    host,
                    rule.rule_id.clone(),
                ));
            }
            AssetKind::MobileAppId { store, app_id } => {
                let safe_store: String = store
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                    .collect();
                let safe_app: String = app_id
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
                    .collect();
                if !safe_store.is_empty() && !safe_app.is_empty() {
                    let host = format!("{safe_app}.{safe_store}.program");
                    return Some((
                        ScopeCandidate::Host { host },
                        format!("{safe_store}:{safe_app}"),
                        rule.rule_id.clone(),
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

fn push_backoff_host(hosts: &mut std::collections::BTreeSet<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(host) = extract_host_from_url(trimmed) {
        let norm = host.trim_start_matches("*.").trim().to_ascii_lowercase();
        if !norm.is_empty() {
            hosts.insert(norm);
        }
        return;
    }
    let norm = trimmed.trim_start_matches("*.").trim().to_ascii_lowercase();
    if !norm.is_empty() {
        hosts.insert(norm);
    }
}

fn collect_program_backoff_hosts(
    program: &ProgramRecord,
    assets: &[AssetRecord],
    work_units: &[WorkUnit],
) -> std::collections::BTreeSet<String> {
    let mut hosts = std::collections::BTreeSet::new();
    for rule in &program.includes {
        match &rule.kind {
            AssetKind::ApexDomain { domain } => push_backoff_host(&mut hosts, domain),
            AssetKind::WildcardDomain { base_domain, .. } => {
                push_backoff_host(&mut hosts, base_domain)
            }
            AssetKind::UrlPrefix { host, .. } => push_backoff_host(&mut hosts, host),
            AssetKind::IpAddr { ip } => {
                hosts.insert(ip.to_string());
            }
            _ => push_backoff_host(&mut hosts, &rule.canonical),
        }
    }
    for asset in assets {
        push_backoff_host(&mut hosts, &asset.canonical_value);
    }
    for unit in work_units {
        push_backoff_host(&mut hosts, &unit.asset_id);
    }
    hosts
}

fn gatekeeper_action_for_stage(stage: Stage) -> (GatekeeperActionKind, ScopeAction) {
    match stage {
        Stage::PassiveRecon | Stage::CidrCdnClassify => {
            (GatekeeperActionKind::PassiveDiscovery, ScopeAction::Passive)
        }
        Stage::DnsAndPostGate
        | Stage::PortInventory
        | Stage::HttpTlsFingerprint
        | Stage::CrawlAndArtifactDiff
        | Stage::TargetedDetection => {
            (GatekeeperActionKind::HttpTelemetry, ScopeAction::ActiveSafe)
        }
        Stage::VerificationAndCvd => (GatekeeperActionKind::OracleReplay, ScopeAction::ActiveSafe),
    }
}

fn starts_with_http_scheme(s: &str) -> bool {
    s.as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
        || s.as_bytes()
            .get(..8)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
}

fn scope_candidate_from_str(target: &str) -> ScopeCandidate {
    let trimmed = target.trim();
    if starts_with_http_scheme(trimmed) {
        ScopeCandidate::Url {
            url: trimmed.to_owned(),
        }
    } else if let Ok(ip) = trimmed.parse() {
        ScopeCandidate::Ip { ip }
    } else {
        ScopeCandidate::Host {
            host: trimmed.trim_start_matches("*.").to_owned(),
        }
    }
}

fn scope_candidate_for_steering_asset(target: &str, ast: &CompiledScopeAst) -> ScopeCandidate {
    let trimmed = target.trim();
    if let Some(base) = trimmed.strip_prefix("*.") {
        let apex = ScopeCandidate::Host {
            host: base.to_owned(),
        };
        if ast.evaluate(&apex, ScopeAction::Passive).is_allowed() {
            return apex;
        }
        return ScopeCandidate::Host {
            host: format!("probe.{base}"),
        };
    }
    scope_candidate_from_str(trimmed)
}

fn first_host_ip_from_cidr(network: &str) -> Option<std::net::IpAddr> {
    let (addr_str, prefix_str) = network.trim().split_once('/')?;
    let ip: std::net::IpAddr = addr_str.trim().parse().ok()?;
    let prefix: u8 = prefix_str.trim().parse().ok()?;
    match ip {
        std::net::IpAddr::V4(v4) if prefix <= 32 => {
            let bits = u32::from(v4);
            let mask = if prefix == 0 {
                0
            } else {
                !0_u32 << (32 - prefix)
            };
            let net = bits & mask;
            let host = if prefix < 31 {
                net.saturating_add(1)
            } else {
                net
            };
            Some(std::net::IpAddr::V4(std::net::Ipv4Addr::from(host)))
        }
        std::net::IpAddr::V6(v6) if prefix <= 128 => {
            let bits = u128::from(v6);
            let mask = if prefix == 0 {
                0
            } else {
                !0_u128 << (128 - prefix)
            };
            let net = bits & mask;
            let host = if prefix < 127 {
                net.saturating_add(1)
            } else {
                net
            };
            Some(std::net::IpAddr::V6(std::net::Ipv6Addr::from(host)))
        }
        _ => None,
    }
}

fn asset_kind_from_target(target: &str) -> AssetKind {
    let trimmed = target.trim();
    if let Some(base) = trimmed.strip_prefix("*.") {
        AssetKind::WildcardDomain {
            base_domain: base.to_owned(),
            include_apex: true,
        }
    } else if starts_with_http_scheme(trimmed) {
        let scheme = if trimmed
            .as_bytes()
            .get(..8)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
        {
            "https"
        } else {
            "http"
        };
        let host = extract_host_from_url(trimmed).unwrap_or_else(|| "unknown.invalid".into());
        AssetKind::UrlPrefix {
            scheme: Some(scheme.to_owned()),
            host,
            port: None,
            path_prefix: "/".to_owned(),
        }
    } else if let Ok(ip) = trimmed.parse() {
        AssetKind::IpAddr { ip }
    } else {
        AssetKind::ApexDomain {
            domain: trimmed.to_owned(),
        }
    }
}

fn representative_in_scope_target(
    program: &ProgramRecord,
    ast: &CompiledScopeAst,
) -> Option<(ScopeCandidate, String)> {
    for rule in &program.includes {
        let (cand, canon) = match &rule.kind {
            AssetKind::ApexDomain { domain } => (
                ScopeCandidate::Host {
                    host: domain.clone(),
                },
                domain.clone(),
            ),
            AssetKind::WildcardDomain {
                base_domain,
                include_apex,
            } => {
                let host = if *include_apex {
                    base_domain.clone()
                } else {
                    format!("app.{base_domain}")
                };
                let c = ScopeCandidate::Host { host: host.clone() };
                if ast.evaluate(&c, ScopeAction::Passive).is_allowed() {
                    (c, host)
                } else {
                    let alt = format!("probe.{base_domain}");
                    (ScopeCandidate::Host { host: alt.clone() }, alt)
                }
            }
            AssetKind::UrlPrefix {
                scheme,
                host,
                port,
                path_prefix,
            } => {
                let sch = scheme.as_deref().unwrap_or("https");
                let url = match port {
                    Some(p) => format!("{sch}://{host}:{p}{path_prefix}"),
                    None => format!("{sch}://{host}{path_prefix}"),
                };
                (ScopeCandidate::Url { url }, host.clone())
            }
            AssetKind::IpAddr { ip } => (ScopeCandidate::Ip { ip: *ip }, ip.to_string()),
            AssetKind::Cidr { network } => {
                let Some(ip) = first_host_ip_from_cidr(network) else {
                    continue;
                };
                (ScopeCandidate::Ip { ip }, ip.to_string())
            }
            AssetKind::SourceRepo { host, org, repo } => {
                let slug = format!("{host}/{org}/{repo}");
                (ScopeCandidate::SourceRepo { repo: slug.clone() }, slug)
            }
            _ => continue,
        };
        if ast.evaluate(&cand, ScopeAction::Passive).is_allowed() {
            return Some((cand, canon));
        }
    }
    None
}

fn sanitize_url_template_placeholders(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_brace = false;
    let mut placeholder = String::new();
    for ch in raw.chars() {
        match ch {
            '{' if !in_brace => {
                in_brace = true;
                placeholder.clear();
            }
            '}' if in_brace => {
                in_brace = false;
                let clean: String = placeholder
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                    .take(32)
                    .collect();
                if clean.is_empty() {
                    out.push_str("sample");
                } else {
                    out.push_str("sample-");
                    out.push_str(&clean);
                }
            }
            c if in_brace => placeholder.push(c),
            c => out.push(c),
        }
    }
    if in_brace {
        let clean: String = placeholder
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
            .take(32)
            .collect();
        if clean.is_empty() {
            out.push_str("sample");
        } else {
            out.push_str(&clean);
        }
    }
    out
}

fn resolve_pivot_target_url(program: &ProgramRecord, endpoint_template: &str) -> String {
    let sanitized = sanitize_url_template_placeholders(endpoint_template.trim());
    if starts_with_http_scheme(&sanitized) {
        return sanitized;
    }
    let ast = CompiledScopeAst::from_program(program);
    let host = representative_in_scope_target(program, &ast)
        .map(|(_, h)| h)
        .unwrap_or_else(|| "app.example.invalid".to_owned());
    let path = sanitized.trim_start_matches('/');
    if path.is_empty() {
        format!("https://{host}/")
    } else {
        format!("https://{host}/{path}")
    }
}

/// Converts a [`ProgramRecord`] into [`ProgramMetrics`] for Tier-0 valuation.
#[must_use]
pub fn program_to_metrics(program: &ProgramRecord, asset_count: u32) -> ProgramMetrics {
    ProgramMetrics {
        program_id: program.program_id.clone(),
        offers_bounty: program.offers_bounty,
        is_private: !program.managed && program.platform == lodestone_core::Platform::Custom,
        safe_harbor: program.policy.safe_harbor,
        payout_table: if program.payout_table == PayoutTable::default() && program.offers_bounty {
            PayoutTable {
                low: Some((150, 500)),
                medium: Some((500, 2_000)),
                high: Some((2_500, 7_500)),
                critical: Some((10_000, 25_000)),
            }
        } else {
            program.payout_table.clone()
        },
        historical_severity_counts: [0, 0, 0, 0],
        resolved_count: 20,
        na_informative_count: 5,
        active_hunters: 30,
        program_age_days: 180.0,
        in_scope_asset_count: asset_count.max(1),
        median_triage_hours: Some(48.0),
        median_bounty_hours: Some(168.0),
        max_rps: program.policy.max_rps.max(0.1),
    }
}

/// Heuristically extracts initial [`AssetObservables`] from a canonical host or URL string.
#[must_use]
pub fn observables_from_target(target: &str) -> AssetObservables {
    let lower = target.to_ascii_lowercase();
    let mut tech = Vec::new();
    if lower.contains("graphql") {
        tech.push("graphql".into());
    }
    if lower.contains("next") || lower.contains("_next") {
        tech.push("nextjs".into());
    }
    if lower.contains("api") || lower.contains("openapi") || lower.contains("swagger") {
        tech.push("openapi".into());
    }
    AssetObservables {
        asset_id: target.to_owned(),
        is_admin_or_staging: lower.contains("admin")
            || lower.contains("stg")
            || lower.contains("staging")
            || lower.contains("dev")
            || lower.contains("internal"),
        has_upload_or_webhook: lower.contains("upload")
            || lower.contains("webhook")
            || lower.contains("export")
            || lower.contains("import"),
        has_api_or_graphql: lower.contains("api")
            || lower.contains("graphql")
            || lower.contains("grpc"),
        is_non_cdn_origin: lower.contains("origin") || lower.contains("direct"),
        has_auth_or_sso: lower.contains("auth")
            || lower.contains("sso")
            || lower.contains("oauth")
            || lower.contains("login"),
        is_custom_app: true,
        is_unexpanded_wildcard: lower.starts_with("*."),
        param_count: u32::from(lower.contains('?')),
        has_strict_waf: false,
        is_static_or_parked: lower.contains("static") || lower.contains("docs."),
        technologies: tech,
        max_tech_epss: 0.15,
        has_kev_tech: false,
        ewma_block_rate: 0.0,
        hours_since_last_scan: 24.0,
    }
}

fn infer_asset_kind_bucket(target: &str) -> AssetKindBucket {
    let trimmed = target.trim();
    if trimmed.starts_with("*.") {
        AssetKindBucket::WildcardDomain
    } else if starts_with_http_scheme(trimmed) {
        AssetKindBucket::UrlPrefix
    } else if trimmed.parse::<std::net::IpAddr>().is_ok() {
        AssetKindBucket::IpAddr
    } else if trimmed.contains('/') {
        AssetKindBucket::Cidr
    } else {
        AssetKindBucket::ApexDomain
    }
}

fn join_origin_path(origin: &str, route: &str) -> String {
    if route.starts_with("http://") || route.starts_with("https://") {
        return route.to_owned();
    }
    let clean_path = route
        .split_whitespace()
        .last()
        .unwrap_or(route)
        .trim_start_matches('/');
    format!("{}/{}", origin.trim_end_matches('/'), clean_path)
}

fn extract_host_from_url(raw: &str) -> Option<String> {
    if let Some(host) = raw
        .parse::<http::Uri>()
        .ok()
        .and_then(|u| u.host().map(str::to_owned))
    {
        return Some(host);
    }
    reqwest::Url::parse(raw)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
}

/// Maps a [`ChaosIndexEntry`] to its canonical `"{platform}:{slug}"` program ID.
#[must_use]
pub fn map_chaos_program_id(entry: &ChaosIndexEntry) -> String {
    canonical_chaos_program_id(entry)
}

/// Utility helper returning current `ActionDescriptor` defaults for diagnostic probes.
#[must_use]
pub fn default_probe_descriptor(action: lodestone_core::ProbeAction) -> ActionDescriptor {
    ActionDescriptor::from_probe_action(action)
}

#[cfg(test)]
mod tests {
    use lodestone_core::{AssetKind, Platform, ProgramPolicy, SafeHarborTier, ScopeRule};
    use lodestone_scope::{compute_rule_id, finalize_program_record};
    use tempfile::tempdir;

    use super::*;

    fn sample_program(id: &str, domain: &str) -> ProgramRecord {
        let inc_kind = AssetKind::WildcardDomain {
            base_domain: domain.into(),
            include_apex: true,
        };
        let exc_kind = AssetKind::ApexDomain {
            domain: format!("payments.{domain}"),
        };
        let mut raw = ProgramRecord {
            program_id: id.into(),
            platform: Platform::HackerOne,
            name: "Acme Fintech".into(),
            url: "https://hackerone.com/acme".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: ProgramPolicy {
                safe_harbor: SafeHarborTier::Full,
                ..ProgramPolicy::default()
            },
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_000, 5_000)),
                high: Some((7_500, 15_000)),
                critical: Some((20_000, 50_000)),
            },
            includes: vec![ScopeRule {
                rule_id: compute_rule_id(&inc_kind, &format!("*.{domain}"), false),
                raw_identifier: format!("*.{domain}"),
                kind: inc_kind,
                canonical: format!("*.{domain}"),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: None,
                instruction: None,
            }],
            excludes: vec![ScopeRule {
                rule_id: compute_rule_id(&exc_kind, &format!("payments.{domain}"), true),
                raw_identifier: format!("payments.{domain}"),
                kind: exc_kind,
                canonical: format!("payments.{domain}"),
                is_exclusion: true,
                eligible_for_bounty: false,
                eligible_for_submission: false,
                max_severity: None,
                instruction: None,
            }],
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix: now_unix_secs(),
        };
        finalize_program_record(&mut raw).expect("finalize");
        raw
    }

    #[tokio::test]
    async fn causal_delta_router_fast_tracks_only_new_in_scope_routes_under_1s() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let state = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("hackerone:acme", "acme.example");
        state
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        let diff = CausalDeltaDiff {
            delta_event_id: "evt_openapi_v2".into(),
            program_id: "hackerone:acme".into(),
            origin: "https://api.acme.example".into(),
            added_routes: vec![
                "/api/v2/admin/export".into(),
                "https://payments.acme.example/secret".into(),
            ],
            added_graphql_ops: vec![],
            added_server_actions: vec![],
            added_params: vec!["tenant_id".into()],
            weakened_auth_routes: vec!["/api/v2/debug".into()],
            detected_at_unix: now_unix_secs(),
        };

        let report = state.route_causal_delta(&diff).await.expect("route");
        assert!(report.elapsed_ms < 1000);
        // Only the 2 in-scope routes dispatched; excluded payments.acme.example denied!
        assert_eq!(report.targets_dispatched, 2);
        assert_eq!(report.denied_scope, 1);
        assert_eq!(report.spawned_hypothesis_ids.len(), 2);

        let hyps = state
            .store
            .list_hypotheses("hackerone:acme", None, 20)
            .await
            .expect("hyps");
        assert_eq!(hyps.len(), 2);
        assert!(hyps
            .iter()
            .any(|h| h.target.contains("/api/v2/admin/export")));
        assert!(hyps.iter().any(|h| h.target.contains("/api/v2/debug")));
        assert!(!hyps
            .iter()
            .any(|h| h.target.contains("payments.acme.example")));

        state.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn chaos_delta_persistence_and_atomic_signing_key_and_policy_export() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        cfg.ai.enable_tier15_laya = true;
        cfg.ai.laya_endpoint = "http://127.0.0.1:18081".into();
        cfg.ai.openai_compat_url = Some("http://127.0.0.1:18080".into());
        let state = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("hackerone:acme", "acme.example");
        state
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");

        let now = now_unix_secs();
        let chaos_events = vec![
            DeltaEvent {
                event_id: "evt_chaos_chg_1".into(),
                program_id: prog.program_id.clone(),
                kind: DeltaEventKind::ChaosSubdomainsChanged,
                canonical_key: "hackerone:acme".into(),
                detail_json: r#"{"new_count":2}"#.into(),
                detected_at_unix: now,
            },
            DeltaEvent {
                event_id: "evt_chaos_sub_1".into(),
                program_id: prog.program_id.clone(),
                kind: DeltaEventKind::SubdomainNewlyResolved,
                canonical_key: "api.acme.example".into(),
                detail_json: r#"{"source":"chaos"}"#.into(),
                detected_at_unix: now,
            },
        ];
        let inserted = state
            .persist_chaos_delta_events(&chaos_events)
            .await
            .expect("persist chaos deltas");
        assert_eq!(inserted, 2);

        let stored = state
            .store
            .list_delta_events(Some(&prog.program_id), 20)
            .await
            .expect("list deltas");
        assert!(stored
            .iter()
            .any(|e| e.kind == DeltaEventKind::ChaosSubdomainsChanged));

        // Atomic 0600 signing key creation.
        let sk1 = state.load_or_create_signing_key().expect("create key");
        let sk2 = state.load_or_create_signing_key().expect("reload key");
        assert_eq!(sk1.to_bytes(), sk2.to_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(state.config.signing_key_path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Atomic sibling policy export (`caplock.toml` + `allow.txt`).
        let pol_dir = dir.path().join("policies");
        let (cap, laz) = state
            .export_program_policies(&prog.program_id, &pol_dir)
            .await
            .expect("export policies");
        assert!(cap.is_file());
        assert!(laz.is_file());

        state.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn steering_all_actions_rps_clamp_unstick_sessions_and_gatekeeper_rejection() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let state = DaemonState::open(cfg).await.expect("open");

        let mut prog = sample_program("hackerone:acme", "acme.example");
        prog.policy.max_rps = 5.0;
        finalize_program_record(&mut prog).expect("finalize");
        state
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");

        // 1. Gatekeeper rejects unknown program AND excluded asset steering fail-closed.
        let bad_prog = state
            .apply_steering(SteeringCommand {
                actor: "test".into(),
                action: SteeringAction::PauseProgram {
                    program_id: "hackerone:nonexistent".into(),
                },
                reason: None,
            })
            .await
            .expect("apply unknown");
        assert!(!bad_prog.accepted);
        assert!(!bad_prog.gatekeeper_verdict.is_allowed());

        let bad_excl = state
            .apply_steering(SteeringCommand {
                actor: "test".into(),
                action: SteeringAction::MuteAsset {
                    program_id: "hackerone:acme".into(),
                    asset_canonical: "payments.acme.example".into(),
                    muted: true,
                },
                reason: None,
            })
            .await
            .expect("apply excluded");
        assert!(!bad_excl.accepted);
        assert!(!bad_excl.gatekeeper_verdict.is_allowed());

        // 2. SetRpsCap clamps fail-closed to program.policy.max_rps (5.0).
        let rps_out = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::SetRpsCap {
                    program_id: "hackerone:acme".into(),
                    max_rps: 999.0,
                },
                reason: Some("cap test".into()),
            })
            .await
            .expect("rps");
        assert!(rps_out.accepted);
        assert_eq!(
            rps_out.updated_program.as_ref().unwrap().rps_cap_override,
            Some(5.0)
        );

        // 3. BoostPriority clamps to [0.25, 4.0] and pins fast-lane.
        let boost_out = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::BoostPriority {
                    program_id: "hackerone:acme".into(),
                    multiplier: 10.0,
                    pin_fast_lane: true,
                },
                reason: None,
            })
            .await
            .expect("boost");
        assert!(boost_out.accepted);
        assert_eq!(
            boost_out
                .updated_program
                .as_ref()
                .unwrap()
                .priority_multiplier,
            4.0
        );
        assert!(boost_out.updated_program.as_ref().unwrap().pin_fast_lane);

        // 4. MuteAsset skips asset in rank_targets; unmuting restores it.
        let mute_out = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::MuteAsset {
                    program_id: "hackerone:acme".into(),
                    asset_canonical: "api.acme.example".into(),
                    muted: true,
                },
                reason: None,
            })
            .await
            .expect("mute");
        assert!(mute_out.accepted);
        assert!(mute_out
            .updated_program
            .as_ref()
            .unwrap()
            .muted_assets
            .contains("api.acme.example"));

        // 5. PauseProgram hides program from rank_targets; ResumeProgram restores it.
        let pause_out = state
            .apply_steering(SteeringCommand {
                actor: "web_ui".into(),
                action: SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                reason: None,
            })
            .await
            .expect("pause");
        assert!(pause_out.accepted);
        assert!(state
            .rank_targets(10)
            .await
            .expect("rank paused")
            .is_empty());

        let resume_out = state
            .apply_steering(SteeringCommand {
                actor: "web_ui".into(),
                action: SteeringAction::ResumeProgram {
                    program_id: "hackerone:acme".into(),
                },
                reason: None,
            })
            .await
            .expect("resume");
        assert!(resume_out.accepted);
        assert!(!state
            .rank_targets(10)
            .await
            .expect("rank resumed")
            .is_empty());

        // 6. SetFocusMode cycles cleanly (RareCornersFirst -> All).
        let focus_out = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::SetFocusMode {
                    program_id: "hackerone:acme".into(),
                    mode: ProgramFocusMode::RareCornersFirst,
                },
                reason: None,
            })
            .await
            .expect("focus");
        assert!(focus_out.accepted);
        assert_eq!(
            focus_out.updated_program.as_ref().unwrap().focus_mode,
            ProgramFocusMode::RareCornersFirst
        );

        // 7. UnstickProgram requeues FailedPermanent dead-letter & clears StuckProgram alert!
        let now = now_unix_secs();
        state
            .store
            .enqueue_work_unit(WorkUnit {
                work_id: "wk_dl_1".into(),
                program_id: "hackerone:acme".into(),
                asset_id: "app.acme.example".into(),
                stage: Stage::TargetedDetection,
                priority_score: 5.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 1,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: Some(r#"{"cursor":9}"#.into()),
                created_at_unix: now - 10,
                updated_at_unix: now - 10,
            })
            .await
            .expect("enqueue dl");
        let _ = state
            .store
            .lease_next_work_unit_at("w1", 60, now - 5)
            .await
            .expect("lease dl");
        let _ = state
            .store
            .fail_work_unit("wk_dl_1", false, None, Some(r#"{"cursor":9}"#.into()))
            .await
            .expect("fail permanent");

        let alerts_before = state.alerts_snapshot().await.expect("alerts before");
        assert!(alerts_before
            .iter()
            .any(|a| a.kind == crate::control_plane::AlertKind::StuckProgram));

        let unstick = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::UnstickProgram {
                    program_id: "hackerone:acme".into(),
                    requeue_dead_letters: true,
                    reset_backoff: true,
                },
                reason: None,
            })
            .await
            .expect("unstick");
        assert!(unstick.accepted);
        let queued = state
            .store
            .list_work_units(Some("hackerone:acme"), Some(WorkUnitStatus::Queued), 10)
            .await
            .expect("queued after unstick");
        assert!(!queued.is_empty(), "dead-letter must be requeued");
        let alerts_after = state.alerts_snapshot().await.expect("alerts after");
        assert!(
            !alerts_after
                .iter()
                .any(|a| a.kind == crate::control_plane::AlertKind::StuckProgram),
            "unstuck_after_unix watermark must clear stale dead-letter alert"
        );

        // 8. MarkTestAccountsProvisioned (2 roles expiring in 6h) unlocks ImmediateCredentialed
        //    with dual_role_ready=true AND triggers <24h pre-expiry alert!
        let acct = state
            .apply_steering(SteeringCommand {
                actor: "tui".into(),
                action: SteeringAction::MarkTestAccountsProvisioned {
                    program_id: "hackerone:acme".into(),
                    asset_canonical: Some("app.acme.example".into()),
                    role_count: 2,
                    role_labels: vec!["alice".into(), "bob".into()],
                    expires_at_unix: Some(now + 6 * 3600),
                },
                reason: None,
            })
            .await
            .expect("accounts");
        assert!(acct.accepted);

        let custom_input = TargetFootprintInput {
            program_id: "hackerone:acme".into(),
            asset_canonical: "app.acme.example".into(),
            base_url: "https://app.acme.example".into(),
            observed_statuses: vec![401],
            observed_paths: vec!["/api/orgs/123/billing".into(), "/login".into()],
            openapi_authenticated_paths: vec!["/api/orgs/{id}/billing".into()],
            base_ev_usd: 2500.0,
            ..TargetFootprintInput::default()
        };
        let plan = state
            .footprint_batch_plan(Some(&[custom_input]))
            .await
            .expect("batch plan");
        assert_eq!(plan.immediate_credentialed.len(), 1);
        assert!(plan.immediate_credentialed[0].dual_role_ready);

        let exp_alerts = state.alerts_snapshot().await.expect("expiry alerts");
        assert!(exp_alerts.iter().any(|a| a.title.contains("expiring in")));

        // 9. ForceNonCollidingPivot + EmergencyHaltProgram
        let pivot_out = state
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::ForceNonCollidingPivot {
                    program_id: "hackerone:acme".into(),
                    source_id: "hyp_seed".into(),
                },
                reason: None,
            })
            .await
            .expect("pivot");
        assert!(pivot_out.accepted);

        let halt_out = state
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::EmergencyHaltProgram {
                    program_id: "hackerone:acme".into(),
                    reason: "maintenance window".into(),
                },
                reason: None,
            })
            .await
            .expect("halt");
        assert!(halt_out.accepted);
        assert!(halt_out.updated_program.as_ref().unwrap().emergency_halted);

        // 10. Gatekeeper hash-chained receipts verified cryptographically + audit_log persisted!
        let gk_snap = state.gatekeeper_status_snapshot();
        assert!(gk_snap.receipt_chain_valid);
        assert!(gk_snap.telemetry.total_evaluated >= 10);
        assert!(gk_snap.telemetry.denied_scope >= 2);
        let audits = state
            .store
            .list_audit_log(Some("hackerone:acme"), 50)
            .await
            .expect("audit log");
        assert!(audits.len() >= 8);

        state.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn control_plane_snapshot_enriched_rankings_collision_and_cached_doctor() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let state = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("hackerone:acme", "acme.example");
        state
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        let finding = lodestone_core::Finding {
            finding_key: lodestone_evidence::compute_finding_key(
                "hackerone:acme",
                "https://api.acme.example/v1/users/42",
                "bola-user-export",
                "m1",
            ),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.example/v1/users/42".into(),
            rule_id: "bola-user-export".into(),
            matcher_name: "m1".into(),
            title: "Cross-tenant user export IDOR".into(),
            severity: lodestone_core::FindingSeverity::High,
            status: FindingStatus::PendingHumanReview,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.2),
            redacted_evidence: "AWS AKIAIOSFODNN7EXAMPLE".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now_unix_secs(),
            last_seen_unix: now_unix_secs(),
        };
        let fkey = finding.finding_key.clone();
        state
            .store
            .insert_finding_dedupe(finding)
            .await
            .expect("insert finding");

        // Collision check against FindingKey
        let check = state
            .check_collision_and_pivots(&CollisionCheckQuery::FindingKey { finding_key: fkey })
            .await
            .expect("collision check");
        assert!(check.assessment.collision_prob.is_finite());

        // ControlPlaneSnapshot combines all 6 views cleanly & scrubs secrets!
        let snap = state
            .control_plane_snapshot(false)
            .await
            .expect("control plane snapshot");
        assert!(snap.meta.zero_auto_submission_enforced);
        assert_eq!(snap.overview.programs_total, 1);
        assert_eq!(snap.overview.findings_pending_review, 1);
        assert!(!snap.rankings.is_empty());
        assert!(snap.rankings[0].rarity.rarity_multiplier >= 1.0);
        assert!(snap.rankings[0].expected_steps >= 1.0);
        assert!(snap.gatekeeper_and_health.gatekeeper.receipt_chain_valid);
        let findings_json = serde_json::to_string(&snap.findings_review).unwrap();
        assert!(!findings_json.contains("AKIAIOSFODNN7EXAMPLE"));

        // TUI placeholder summary renders cleanly
        let line = crate::tui::render_snapshot_summary_line(&snap);
        assert!(line.contains("ZERO-AUTO-SUBMIT"));

        // Cached doctor report returns immediately on second call
        let d1 = state.cached_doctor_report(false).await;
        let d2 = state.cached_doctor_report(false).await;
        assert_eq!(d1.version, d2.version);

        state.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn fast_doctor_fallback_cached_ts_and_pivot_url_template_sanitization() {
        let dir = tempdir().expect("tempdir");
        let fake_cli = dir.path().join("bounty-studio.mjs");
        std::fs::write(&fake_cli, "// stub").expect("write stub cli");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        cfg.ecosystem.bounty_studio_cli = fake_cli;
        let state = DaemonState::open(cfg).await.expect("open");

        // #9: fast_doctor_fallback lists all 12 siblings and NEVER fakes cvd_ready == true.
        let wd = state.watchdog.evaluate_once(None).await;
        let fallback = state.fast_doctor_fallback(wd);
        assert_eq!(fallback.ecosystem.tools.len(), 12);
        assert!(
            !matches!(fallback.cvd_pipeline_status, AdapterStatus::Ready { .. }),
            "fallback must not claim cvd_ready without verifying Node >= 20"
        );

        // #9: control_plane_snapshot preserves actual cached_at_unix instead of overwriting with now.
        let historical_ts = now_unix_secs() - 25;
        *state.doctor_cache.lock() = Some((historical_ts, fallback));
        let snap = state.control_plane_snapshot(false).await.expect("snapshot");
        assert_eq!(
            snap.gatekeeper_and_health.doctor.cached_at_unix,
            historical_ts
        );
        assert!(!snap.gatekeeper_and_health.doctor.cvd_ready);
        assert_eq!(snap.gatekeeper_and_health.doctor.ecosystem_total, 12);

        // #13: {param} URL templates are sanitized to valid RFC 3986 URIs & host extraction works.
        let prog = sample_program("hackerone:acme", "acme.example");
        let resolved = resolve_pivot_target_url(&prog, "/api/v2/users/{param}/roles/{id}");
        assert!(!resolved.contains('{') && !resolved.contains('}'));
        assert!(resolved.parse::<http::Uri>().is_ok());
        assert_eq!(
            extract_host_from_url(&resolved).as_deref(),
            Some("acme.example")
        );
        assert_eq!(
            extract_host_from_url("https://api.acme.example/users/{param}").as_deref(),
            Some("api.acme.example")
        );

        // #4: first_host_ip_from_cidr handles IPv4 /24, /32, and IPv6 cleanly.
        assert_eq!(
            first_host_ip_from_cidr("93.184.216.0/24"),
            Some("93.184.216.1".parse().unwrap())
        );
        assert_eq!(
            first_host_ip_from_cidr("93.184.216.34/32"),
            Some("93.184.216.34".parse().unwrap())
        );
        assert_eq!(
            first_host_ip_from_cidr("2606:2800:220::/48"),
            Some("2606:2800:220::1".parse().unwrap())
        );

        state.graceful_shutdown().await.expect("shutdown");
    }
}
