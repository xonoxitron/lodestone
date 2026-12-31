//! Autonomous Pod Orchestrator Daemon & `CausalDeltaRouter` wiring all 8 library crates
//! (`lodestone-core`, `lodestone-scope`, `lodestone-valuation`, `lodestone-ai`,
//! `lodestone-store`, `lodestone-runner`, `lodestone-evidence`, `lodestone-bridges`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use ed25519_dalek::{SigningKey, VerifyingKey};
use lodestone_ai::{
    ActionDescriptor, AdaptiveSelectorSummary, AdaptiveTierConfig, AdaptiveTierSelector, AiTier,
    AsmieCliBackend, FeatureEncoder, FrontierApiBackend, FrontierUsageSnapshot,
    HttpLayaSystemOneDecider, LatentWorldModel, OpenAiCompatBackend, OpenAiCompatConfig,
    RedactedApiKey, StateObservation, StructuredLlmBackend, TieredDecisionRouter,
    TieredRouterConfig,
};
use lodestone_bridges::{
    pinned_python3_path, resolve_boresight_data_paths, BoresightBridge, BoresightChaosSeeder,
    BridgeInvocation, CaplockWrapConfig, EcosystemConfig, EcosystemDoctorReport, EcosystemRegistry,
    MetamorphExportTarget, TokioBridgeRunner,
};
use lodestone_core::{
    blake3_hex, blake3_prefix_u64, now_unix_secs, sanitize_ansi_cwe150, to_jcs_bytes,
    verify_receipt_chain_from, AdapterStatus, AssetKind, AssetObservables, AutomationPolicy,
    BehavioralGatekeeper, BehavioralTelemetry, CalibrationMetrics, CapabilitySinkPolicy,
    CausalDeltaDiff, ChainFinding, ChaosIndexEntry, ChaosSyncStats, CommandExecutor,
    DecisionRouter, DeltaEvent, DeltaEventKind, DerailmentReason, FidesLabel, Finding,
    FindingSeverity, FindingStatus, GatekeeperActionKind, GatekeeperProposal, GatekeeperReceipt,
    GatekeeperVerdict, Hypothesis, HypothesisState, PayoutTable, PodBudget, ProbeAction,
    ProgramMetrics, ProgramRecord, ScopeAction, ScopeCandidate, ScopeEvaluator, SecretRedactor,
    ShardConfig, SinkKind, Stage, StageContext, StageInput, StageStats, StateStore,
    StoppingDecision, Trusted, ValuationBreakdown, ValuationScorer, WorkUnit, WorkUnitStatus,
    GATEKEEPER_GENESIS_BLAKE3,
};
use lodestone_evidence::{
    generate_signing_key, scrub_for_disclosure, seal_evidence_bundle, signing_key_from_bytes,
    AuthorizedAssetFingerprint, BayesianRiskPropagator, BayesianRiskReport, BlastRadiusCorrelator,
    BlastRadiusQuery, BoresightLateralHint, ChainGraph, ChokePointMinCutAnalyzer,
    ClusterableFinding, CollisionAvoidanceEngine, CollisionCandidate, CollisionVerdict,
    CvdHandoffPackage, CvdHandoffPipeline, CvdPipelineConfig, DedupeOutcome, EgoGraphResponse,
    EgoQuery, FindingStormBreaker, FingerprintFacet, LabeledFacet, OamGraphExport, PivotRequest,
    ProgramPortfolioProfile, RawEvidenceArtifact, RemediationCutPlan, RootCauseClusterReport,
    RootCauseClusterer, SarifExportOptions, ShapleyChainAttributor, StormBreakerConfig,
    BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED, SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
};
use lodestone_runner::{
    ingest_browser_surface_snapshots, parse_har_1_2_surface_with_stats, ActiveScanPolicy,
    ActiveTemplateScanStage, BackoffConfig, BackoffController, BatchLanePartitioner,
    BatchPartitionPlan, BinaryRegistry, DualGcraLimiter, EgressRateController, GcraQuota,
    HttpProbeStage, PortDiscoveryStage, PostureDriftEngine, PostureDriftSummary,
    PostureRegressionReport, ProxyConfig, ProxyDnsResolver, ProxyRuntimeOptions, RawCaptureInput,
    ScopeEgressProxy, SystemDnsResolver, TargetFootprintClassifier, TargetFootprintInput,
    TelemetryIngestBatch, TokioCommandExecutor, WebCrawlStage, KNOWN_PASSIVE_BINARIES,
    MAX_HAR_INPUT_BYTES, OPTIONAL_BROWSER_BINARIES,
};
use lodestone_scope::{
    canonical_chaos_program_id, diff_program_records, encode_seen_hashes_zblob,
    export_caplock_toml, export_lazarus_allow_txt, is_concrete_network_exclusion,
    write_caplock_toml_atomic, write_lazarus_scope_atomic, BountyTargetsDataConnector,
    CaplockExportOptions, ChaosProgramWatermark, ChaosPublicDatasetConnector, ChaosSyncConfig,
    CompiledScopeAst, DiscloseIoConnector, FeedFetchState, LocalFixtureConnector, ScopeConnector,
    SharedExclusions,
};
use lodestone_store::{
    AssetRecord, AuditLogEntry, ChaosProgramState, ChaosProgramSummary, DeltaBundleExporter,
    DeltaBundleImporter, DeltaImportReport, JepaCheckpointRecord, LodestoneStore, SearchHit,
    StoreConfig,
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
use tokio::sync::{broadcast, Notify, Semaphore};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use zeroize::Zeroizing;

use crate::config::{pod_profile_slug, LodestoneConfig};
use crate::control_plane::{
    sanitize_boost, summarize_doctor_report, ActivityLogEntry, AlertCounts, AlertEngine,
    AlertEvaluationInput, AlertItem, AuthLanesSnapshot, BlastRadiusSnapshot,
    ChainShapleyClusterSnapshot, ChainsSummary, ChaosOverviewSummary, CollisionCheckQuery,
    CollisionCheckResult, CollisionPivotItem, CompetitionRaceSummary, ComplianceStressSummary,
    ControlPlaneMeta, ControlPlaneSnapshot, FindingsReviewSnapshot, FrontiersSnapshot,
    GatekeeperAndHealthSnapshot, GatekeeperStatusSnapshot, HypothesesAndCollisionsSnapshot,
    OptionalAdapterStatus, OverviewSummary, ProgramControlRow, ProgramFocusMode, RankedTargetRow,
    ScorecardWithFdr, SteeringAction, SteeringCommand, SteeringController, SteeringOutcome,
    StuckProgramObservation, WafStormObservation, WorkQueueCounts, MAX_ACTIVITY_RING_ENTRIES,
    MAX_SNAPSHOT_ACTIVITY_ENTRIES, MAX_SNAPSHOT_GATEKEEPER_RECEIPTS, MAX_SNAPSHOT_MUTED_ASSETS,
    STEERING_STATE_FILENAME,
};
use crate::watchdog::{ActiveChildHandle, MemoryPressureLevel, MemoryWatchdog, WatchdogSnapshot};

/// Cache TTL in seconds for `DaemonState::cached_doctor_report`.
const DOCTOR_CACHE_TTL_SECS: i64 = 60;

/// Single-flight control-plane snapshot TTL in milliseconds (invalidated immediately on mutations).
const SNAPSHOT_CACHE_TTL_MS: u64 = 1_500;

/// Maximum in-memory `GatekeeperReceipt` window retained before advancing the chain anchor.
const MAX_RETAINED_GATEKEEPER_RECEIPTS: usize = 256;

/// Persisted `BehavioralGatekeeper` receipt chain & telemetry ledger file inside `data_dir`.
pub const GATEKEEPER_LEDGER_FILENAME: &str = "gatekeeper-ledger.json";

/// Persisted conditional HTTP (`ETag`/`Last-Modified`) cache for scope & Chaos feeds (`#383 #5`).
pub const FEED_CACHE_FILENAME: &str = "feed-cache.json";

/// Schema identifier for persisted `feed-cache.json`.
const FEED_CACHE_SCHEMA: &str = "lodestone.feed_cache.v1";

/// Maximum regular-file size read for persisted `feed-cache.json` (`2 MiB`).
const MAX_FEED_CACHE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum prioritized program rows emitted inside `ControlPlaneSnapshot.programs` (`#384 #2`).
const MAX_SNAPSHOT_PROGRAM_ROWS: usize = 250;

/// Maximum network-scannable targets fed into `ControlPlaneSnapshot.auth_lanes` (`#384 #2`).
const MAX_SNAPSHOT_FOOTPRINT_TARGETS: usize = 200;

/// Maximum total assets fetched across prioritized active programs per snapshot (`#384 #2`).
const MAX_SNAPSHOT_ASSET_TOTAL: usize = 1_500;

/// Schema identifier for persisted `gatekeeper-ledger.json`.
const GATEKEEPER_LEDGER_SCHEMA: &str = "lodestone.gatekeeper_ledger.v1";

/// Domain-separation prefix matching `lodestone-core/src/gatekeeper.rs` receipt hashing.
const GATEKEEPER_RECEIPT_HASH_DOMAIN: &[u8] = b"lodestone.gatekeeper.receipt/v1\0";

/// Maximum regular-file size read for Chaos offline index fixtures (`32 MiB`).
const MAX_CHAOS_FIXTURE_BYTES: usize = 32 * 1024 * 1024;

/// Maximum regular-file size read for CRDT sync bundles (`128 MiB`).
const MAX_SYNC_BUNDLE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum regular-file size read for persisted gatekeeper ledger (`4 MiB`).
const MAX_GATEKEEPER_LEDGER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum signing key file bytes permitted when reading `lodestone-signing.key`.
const MAX_SIGNING_KEY_FILE_BYTES: usize = 256;

/// Maximum collision hydration watermark entries tracked in RAM before resetting.
const MAX_COLLISION_HYDRATION_KEYS: usize = 16_384;

/// Alias for [`DaemonState`] exposing the canonical daemon handle name.
pub type LodestoneDaemon = DaemonState;

/// Unified bounded regular-file reader (`O_NOFOLLOW | O_NONBLOCK` + open-fd `fstat` + `take`)
/// delegated to [`crate::config::read_regular_file_utf8_bounded`] (`#320 #32`).
fn read_regular_file_utf8_bounded(path: &Path, max_bytes: usize, label: &str) -> Result<String> {
    crate::config::read_regular_file_utf8_bounded(path, max_bytes, label)
}

/// Public optional sibling suite tool identifiers (11 public tools; private `proofrig` excluded).
const PUBLIC_SIBLING_TOOL_IDS: &[&str] = &[
    "asmie",
    "boresight",
    "bounty-report-studio",
    "bulkhead",
    "caisson",
    "caplock",
    "ironforge",
    "lazarus",
    "lazarus-gym",
    "metamorph",
    "shearwall",
];

fn build_configured_ecosystem_registry(config: &LodestoneConfig) -> EcosystemRegistry {
    let suite_root = config.suite_root();
    let mut eco = EcosystemRegistry::new(EcosystemConfig::with_root(&suite_root));
    if config.ecosystem.boresight_data_dir.is_some() || config.ecosystem.boresight_db.is_some() {
        let (default_dir, default_db) = resolve_boresight_data_paths(&suite_root);
        let data_dir = config
            .ecosystem
            .boresight_data_dir
            .clone()
            .unwrap_or(default_dir);
        let db_path = config.ecosystem.boresight_db.clone().unwrap_or(default_db);
        eco.boresight = BoresightBridge::with_runner(
            suite_root.join("boresight").join("backend"),
            data_dir,
            db_path,
            pinned_python3_path(),
            TokioBridgeRunner::shared(),
        );
    }
    eco
}

fn sanitize_public_ecosystem_report(report: &mut EcosystemDoctorReport) {
    // Strip private `proofrig` (`publish = false`) so the public diagnostic surface reports
    // the exact 11 public optional sibling tools with zero private-tool standalone noise (#267 #10).
    report.tools.remove("proofrig");
    report.metadata.remove("proofrig");
    let bulkhead_unavailable = matches!(
        report.tools.get("bulkhead"),
        None | Some(AdapterStatus::Unavailable { .. })
    );
    report.diagnostics.retain(|d| {
        if d.component == "proofrig" {
            return false;
        }
        if bulkhead_unavailable && (d.component == "bulkhead" || d.code.starts_with("BULKHEAD_")) {
            return false;
        }
        true
    });
}

fn probe_directory_writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(
        ".lodestone-write-probe-{}.tmp",
        uuid::Uuid::new_v4().as_simple()
    ));
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
    {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

#[derive(Debug, Clone, Default)]
struct ProgramPostureCounters {
    origins: BTreeSet<String>,
    snapshots_ingested: u64,
    regressions_detected: u64,
    distribution_drifts: u64,
    boiling_frog_alerts: u64,
}

fn has_prefixed_token(
    haystack: &str,
    prefix: &str,
    min_tail: usize,
    pred: impl Fn(u8) -> bool,
) -> bool {
    let bytes = haystack.as_bytes();
    let p_len = prefix.len();
    let mut start = 0_usize;
    while let Some(rel) = haystack[start..].find(prefix) {
        let tail_start = start + rel + p_len;
        let tail_len = bytes[tail_start..].iter().take_while(|&&b| pred(b)).count();
        if tail_len >= min_tail {
            return true;
        }
        start = tail_start;
    }
    false
}

/// Pure-Rust zero-dependency `O(n)` boundary-free secret token scanner covering provider tokens
/// (`glpat-`, `hf_`, `gsk_`, `sk-ant-`, `sk-*`, `gh[pousr]_`, `github_pat_`, `AKIA`/`ASIA`,
/// `AIza`, `xox*`, JWT `eyJ...eyJ`, and URI credentials) regardless of surrounding characters (`#320 #6`).
fn contains_boundary_free_secret_token(value: &str) -> bool {
    let is_alnum = |b: u8| b.is_ascii_alphanumeric();
    let is_upper_num = |b: u8| b.is_ascii_uppercase() || b.is_ascii_digit();
    let is_url_tok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_');
    let is_dash_alnum = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
    let is_under_alnum = |b: u8| b.is_ascii_alphanumeric() || b == b'_';

    if has_prefixed_token(value, "glpat-", 10, is_url_tok)
        || has_prefixed_token(value, "hf_", 10, is_alnum)
        || has_prefixed_token(value, "gsk_", 10, is_alnum)
        || has_prefixed_token(value, "sk-ant-", 10, is_url_tok)
        || has_prefixed_token(value, "sk-proj-", 10, is_url_tok)
        || has_prefixed_token(value, "sk-live-", 10, is_url_tok)
        || has_prefixed_token(value, "sk-test-", 10, is_url_tok)
        || has_prefixed_token(value, "sk-", 16, is_url_tok)
        || has_prefixed_token(value, "sk_live_", 10, is_alnum)
        || has_prefixed_token(value, "sk_test_", 10, is_alnum)
        || has_prefixed_token(value, "rk_live_", 10, is_alnum)
        || has_prefixed_token(value, "rk_test_", 10, is_alnum)
        || has_prefixed_token(value, "github_pat_", 16, is_under_alnum)
        || has_prefixed_token(value, "ghp_", 10, is_alnum)
        || has_prefixed_token(value, "gho_", 10, is_alnum)
        || has_prefixed_token(value, "ghu_", 10, is_alnum)
        || has_prefixed_token(value, "ghs_", 10, is_alnum)
        || has_prefixed_token(value, "ghr_", 10, is_alnum)
        || has_prefixed_token(value, "AKIA", 16, is_upper_num)
        || has_prefixed_token(value, "ASIA", 16, is_upper_num)
        || has_prefixed_token(value, "AIza", 20, is_url_tok)
        || has_prefixed_token(value, "xoxb-", 10, is_dash_alnum)
        || has_prefixed_token(value, "xoxa-", 10, is_dash_alnum)
        || has_prefixed_token(value, "xoxp-", 10, is_dash_alnum)
        || has_prefixed_token(value, "xoxr-", 10, is_dash_alnum)
        || has_prefixed_token(value, "xoxs-", 10, is_dash_alnum)
    {
        return true;
    }

    // JWT header.payload (`eyJ... . eyJ...`)
    if let Some(pos) = value.find("eyJ") {
        let rest = &value[pos + 3..];
        let seg1 = rest.bytes().take_while(|&b| is_url_tok(b)).count();
        if seg1 >= 8 && rest[seg1..].starts_with(".eyJ") {
            let seg2 = rest[seg1 + 4..]
                .bytes()
                .take_while(|&b| is_url_tok(b))
                .count();
            if seg2 >= 8 {
                return true;
            }
        }
    }

    // Embedded URI credentials (`scheme://user:pass@host`)
    if let Some(scheme_pos) = value.find("://") {
        let after = &value[scheme_pos + 3..];
        let authority = after.split(['/', '?', '#']).next().unwrap_or("");
        if let Some((userinfo, _host)) = authority.split_once('@') {
            if userinfo.contains(':') && !userinfo.is_empty() {
                return true;
            }
        }
    }

    false
}

/// Returns `true` if `value` carries control characters, ANSI/bidi escapes, or secret tokens
/// detected by `contains_boundary_free_secret_token` / `SecretRedactor` / `scrub_for_disclosure`
/// in strict `O(n)` linear time regardless of `_`, non-ASCII prefixes, or `[a-z0-9.-]` (`#320 #6`).
fn contains_raw_secret_or_control(value: &str) -> bool {
    if value.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return true;
    }
    if contains_boundary_free_secret_token(value) {
        return true;
    }
    if value
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-'))
    {
        return false;
    }
    if sanitize_ansi_cwe150(value) != value {
        return true;
    }
    let redactor = SecretRedactor::new();
    if redactor.redact_str(value).1 > 0 || scrub_for_disclosure(value) != value {
        return true;
    }
    if value.contains('_') || !value.is_ascii() {
        let spaced: String = value
            .chars()
            .map(|c| if c == '_' || !c.is_ascii() { ' ' } else { c })
            .collect();
        if redactor.redact_str(&spaced).1 > 0 || scrub_for_disclosure(&spaced) != spaced {
            return true;
        }
    }
    false
}

#[derive(Serialize)]
struct ReceiptHashPayloadLocal<'a> {
    seq: u64,
    prev_receipt_blake3: &'a str,
    proposal_blake3: &'a str,
    verdict: &'a GatekeeperVerdict,
    timestamp_unix: i64,
}

fn compute_chained_receipt_blake3(
    seq: u64,
    prev_receipt_blake3: &str,
    proposal_blake3: &str,
    verdict: &GatekeeperVerdict,
    timestamp_unix: i64,
) -> String {
    let payload = ReceiptHashPayloadLocal {
        seq,
        prev_receipt_blake3,
        proposal_blake3,
        verdict,
        timestamp_unix,
    };
    if let Ok(jcs_bytes) = to_jcs_bytes(&payload) {
        let mut material =
            Vec::with_capacity(GATEKEEPER_RECEIPT_HASH_DOMAIN.len() + jcs_bytes.len());
        material.extend_from_slice(GATEKEEPER_RECEIPT_HASH_DOMAIN);
        material.extend_from_slice(&jcs_bytes);
        return blake3_hex(&material);
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(GATEKEEPER_RECEIPT_HASH_DOMAIN);
    hasher.update(&seq.to_be_bytes());
    hasher.update(prev_receipt_blake3.as_bytes());
    hasher.update(proposal_blake3.as_bytes());
    hasher.update(&timestamp_unix.to_be_bytes());
    hasher.finalize().to_hex().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedGatekeeperLedger {
    schema: String,
    next_seq: u64,
    anchor_start_seq: u64,
    anchor_prev_blake3: String,
    telemetry: BehavioralTelemetry,
    receipts: Vec<GatekeeperReceipt>,
}

struct PendingGatekeeperBatch {
    path: PathBuf,
    payload: PersistedGatekeeperLedger,
    pending: Vec<(GatekeeperReceipt, GatekeeperVerdict)>,
}

#[derive(Debug, Clone)]
struct GatekeeperReceiptLog {
    ledger_path: Option<PathBuf>,
    next_seq: u64,
    chain_head_blake3: String,
    anchor_start_seq: u64,
    anchor_prev_blake3: String,
    base_telemetry: BehavioralTelemetry,
    in_process_chained_count: u64,
    receipts: VecDeque<GatekeeperReceipt>,
    pending_disk: Vec<(GatekeeperReceipt, GatekeeperVerdict)>,
}

impl Default for GatekeeperReceiptLog {
    fn default() -> Self {
        Self {
            ledger_path: None,
            next_seq: 0,
            chain_head_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
            anchor_start_seq: 0,
            anchor_prev_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
            base_telemetry: BehavioralTelemetry::default(),
            in_process_chained_count: 0,
            receipts: VecDeque::with_capacity(MAX_RETAINED_GATEKEEPER_RECEIPTS),
            pending_disk: Vec::new(),
        }
    }
}

struct GatekeeperLockfileGuard {
    lock_path: PathBuf,
}

impl GatekeeperLockfileGuard {
    fn acquire(ledger_path: &Path) -> Result<Self> {
        Self::acquire_with_timeout(ledger_path, Duration::from_secs(3))
    }

    fn acquire_with_timeout(ledger_path: &Path, timeout: Duration) -> Result<Self> {
        let parent = ledger_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        let lock_path = parent.join(".gatekeeper-ledger.lock");
        let deadline = Instant::now() + timeout;
        loop {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&lock_path) {
                Ok(mut f) => {
                    let _ = writeln!(f, "pid={}", std::process::id());
                    return Ok(Self { lock_path });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    if let Ok(meta) = std::fs::symlink_metadata(&lock_path) {
                        if let Ok(modified) = meta.modified() {
                            if modified
                                .elapsed()
                                .is_ok_and(|age| age > Duration::from_secs(30))
                            {
                                let _ = std::fs::remove_file(&lock_path);
                                continue;
                            }
                        }
                    }
                    if Instant::now() >= deadline {
                        bail!(
                            "timed out waiting for gatekeeper ledger lock `{}`",
                            lock_path.display()
                        );
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to acquire gatekeeper ledger lock `{}`",
                            lock_path.display()
                        )
                    });
                }
            }
        }
    }
}

impl Drop for GatekeeperLockfileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

fn validate_persisted_gatekeeper_ledger(
    parsed: &PersistedGatekeeperLedger,
    ledger_path: &Path,
) -> Result<String> {
    if parsed.schema != GATEKEEPER_LEDGER_SCHEMA {
        bail!(
            "unsupported gatekeeper ledger schema `{}` in `{}`",
            parsed.schema,
            ledger_path.display()
        );
    }
    if parsed.receipts.is_empty() {
        if parsed.next_seq != 0
            || parsed.anchor_start_seq != 0
            || parsed.anchor_prev_blake3 != GATEKEEPER_GENESIS_BLAKE3
            || parsed.telemetry.total_evaluated != 0
            || parsed.telemetry.chain_head_blake3 != GATEKEEPER_GENESIS_BLAKE3
        {
            bail!(
                "tampered or truncated gatekeeper ledger `{}`: empty receipts with non-genesis metadata",
                ledger_path.display()
            );
        }
        return Ok(GATEKEEPER_GENESIS_BLAKE3.to_owned());
    }
    let Some(first) = parsed.receipts.first() else {
        bail!("empty gatekeeper receipts");
    };
    let Some(last) = parsed.receipts.last() else {
        bail!("empty gatekeeper receipts");
    };
    if first.seq != parsed.anchor_start_seq {
        bail!(
            "tampered gatekeeper ledger `{}`: anchor_start_seq {} != first receipt seq {}",
            ledger_path.display(),
            parsed.anchor_start_seq,
            first.seq
        );
    }
    if last.seq.checked_add(1) != Some(parsed.next_seq) {
        bail!(
            "tampered gatekeeper ledger `{}`: next_seq {} != last receipt seq {} + 1",
            ledger_path.display(),
            parsed.next_seq,
            last.seq
        );
    }
    if last.receipt_blake3 != parsed.telemetry.chain_head_blake3 {
        bail!(
            "tampered gatekeeper ledger `{}`: telemetry.chain_head_blake3 mismatches last receipt hash",
            ledger_path.display()
        );
    }
    if !verify_receipt_chain_from(
        &parsed.receipts,
        parsed.anchor_start_seq,
        &parsed.anchor_prev_blake3,
    ) {
        bail!(
            "persisted gatekeeper-ledger.json `{}` failed BLAKE3 receipt-chain verification",
            ledger_path.display()
        );
    }
    Ok(last.receipt_blake3.clone())
}

impl GatekeeperReceiptLog {
    fn load_or_default(ledger_path: PathBuf) -> Result<Self> {
        let raw = match read_regular_file_utf8_bounded(
            &ledger_path,
            MAX_GATEKEEPER_LEDGER_BYTES,
            "gatekeeper ledger",
        ) {
            Ok(text) => text,
            Err(err) => {
                let is_not_found = err.chain().any(|cause| {
                    cause
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|io_e| io_e.kind() == std::io::ErrorKind::NotFound)
                });
                if is_not_found {
                    return Ok(Self {
                        ledger_path: Some(ledger_path),
                        ..Self::default()
                    });
                }
                return Err(err);
            }
        };
        let parsed: PersistedGatekeeperLedger = serde_json::from_str(&raw).with_context(|| {
            format!(
                "failed to parse persisted gatekeeper ledger `{}`",
                ledger_path.display()
            )
        })?;
        let chain_head = validate_persisted_gatekeeper_ledger(&parsed, &ledger_path)?;
        let receipts_vec = parsed.receipts;
        let (anchor_start_seq, anchor_prev_blake3, receipts) =
            if receipts_vec.len() > MAX_RETAINED_GATEKEEPER_RECEIPTS {
                let drop_count = receipts_vec.len() - MAX_RETAINED_GATEKEEPER_RECEIPTS;
                let evicted_seq = receipts_vec[drop_count - 1].seq.saturating_add(1);
                let evicted_hash = receipts_vec[drop_count - 1].receipt_blake3.clone();
                let retained: VecDeque<GatekeeperReceipt> =
                    receipts_vec.into_iter().skip(drop_count).collect();
                (evicted_seq, evicted_hash, retained)
            } else {
                (
                    parsed.anchor_start_seq,
                    parsed.anchor_prev_blake3,
                    VecDeque::from(receipts_vec),
                )
            };
        let log = Self {
            ledger_path: Some(ledger_path),
            next_seq: parsed.next_seq,
            chain_head_blake3: chain_head,
            anchor_start_seq,
            anchor_prev_blake3,
            base_telemetry: parsed.telemetry,
            in_process_chained_count: 0,
            receipts,
            pending_disk: Vec::new(),
        };
        if !log.verify_chain() {
            bail!("persisted gatekeeper-ledger.json failed BLAKE3 receipt-chain verification");
        }
        Ok(log)
    }

    fn push_chained_in_memory(
        &mut self,
        mut receipt: GatekeeperReceipt,
        verdict: &GatekeeperVerdict,
    ) -> GatekeeperReceipt {
        let needs_rechain =
            receipt.seq != self.next_seq || receipt.prev_receipt_blake3 != self.chain_head_blake3;
        if needs_rechain {
            receipt.seq = self.next_seq;
            receipt.prev_receipt_blake3 = self.chain_head_blake3.clone();
            receipt.receipt_blake3 = compute_chained_receipt_blake3(
                receipt.seq,
                &receipt.prev_receipt_blake3,
                &receipt.proposal_blake3,
                &receipt.verdict,
                receipt.timestamp_unix,
            );
        }
        self.next_seq = receipt.seq.saturating_add(1);
        self.chain_head_blake3 = receipt.receipt_blake3.clone();
        self.in_process_chained_count = self.in_process_chained_count.saturating_add(1);

        if self.receipts.len() >= MAX_RETAINED_GATEKEEPER_RECEIPTS {
            if let Some(evicted) = self.receipts.pop_front() {
                self.anchor_start_seq = evicted.seq.saturating_add(1);
                self.anchor_prev_blake3 = evicted.receipt_blake3;
            }
        }
        self.receipts.push_back(receipt.clone());
        if self.ledger_path.is_some() {
            self.pending_disk.push((receipt.clone(), verdict.clone()));
        }
        receipt
    }

    fn take_pending_snapshot(
        &mut self,
        gk_telemetry: &BehavioralTelemetry,
    ) -> Option<PendingGatekeeperBatch> {
        if self.pending_disk.is_empty() {
            return None;
        }
        let path = self.ledger_path.clone()?;
        let pending = std::mem::take(&mut self.pending_disk);
        let payload = PersistedGatekeeperLedger {
            schema: GATEKEEPER_LEDGER_SCHEMA.to_owned(),
            next_seq: self.next_seq,
            anchor_start_seq: self.anchor_start_seq,
            anchor_prev_blake3: self.anchor_prev_blake3.clone(),
            telemetry: self.combined_telemetry(gk_telemetry),
            receipts: self.receipts.iter().cloned().collect(),
        };
        Some(PendingGatekeeperBatch {
            path,
            payload,
            pending,
        })
    }

    fn apply_reconciled_snapshot(
        &mut self,
        merged: &PersistedGatekeeperLedger,
        gk_telemetry: &BehavioralTelemetry,
    ) {
        self.next_seq = merged.next_seq;
        self.anchor_start_seq = merged.anchor_start_seq;
        self.anchor_prev_blake3 = merged.anchor_prev_blake3.clone();
        self.chain_head_blake3 = merged.telemetry.chain_head_blake3.clone();
        self.receipts = VecDeque::from(merged.receipts.clone());

        // Re-chain any newer receipts that arrived while disk persistence was in flight.
        let mut inflight = std::mem::take(&mut self.pending_disk);
        for (r, _v) in &mut inflight {
            r.seq = self.next_seq;
            r.prev_receipt_blake3 = self.chain_head_blake3.clone();
            r.receipt_blake3 = compute_chained_receipt_blake3(
                r.seq,
                &r.prev_receipt_blake3,
                &r.proposal_blake3,
                &r.verdict,
                r.timestamp_unix,
            );
            self.next_seq = r.seq.saturating_add(1);
            self.chain_head_blake3 = r.receipt_blake3.clone();
            if self.receipts.len() >= MAX_RETAINED_GATEKEEPER_RECEIPTS {
                if let Some(evicted) = self.receipts.pop_front() {
                    self.anchor_start_seq = evicted.seq.saturating_add(1);
                    self.anchor_prev_blake3 = evicted.receipt_blake3;
                }
            }
            self.receipts.push_back(r.clone());
        }
        self.pending_disk = inflight;

        let inflight_len = self.pending_disk.len() as u64;
        self.base_telemetry = BehavioralTelemetry {
            total_evaluated: merged
                .telemetry
                .total_evaluated
                .saturating_add(inflight_len)
                .saturating_sub(gk_telemetry.total_evaluated),
            allowed: merged
                .telemetry
                .allowed
                .saturating_sub(gk_telemetry.allowed),
            denied_scope: merged
                .telemetry
                .denied_scope
                .saturating_sub(gk_telemetry.denied_scope),
            denied_taint: merged
                .telemetry
                .denied_taint
                .saturating_sub(gk_telemetry.denied_taint),
            rerouted_loops: merged
                .telemetry
                .rerouted_loops
                .saturating_sub(gk_telemetry.rerouted_loops),
            halted_budget: merged
                .telemetry
                .halted_budget
                .saturating_sub(gk_telemetry.halted_budget),
            blocked_auto_submit: merged
                .telemetry
                .blocked_auto_submit
                .saturating_sub(gk_telemetry.blocked_auto_submit),
            chain_head_blake3: self.chain_head_blake3.clone(),
        };
    }

    fn combined_telemetry(&self, gk_telemetry: &BehavioralTelemetry) -> BehavioralTelemetry {
        let chain_head = if gk_telemetry.total_evaluated > self.in_process_chained_count {
            gk_telemetry.chain_head_blake3.clone()
        } else {
            self.chain_head_blake3.clone()
        };
        BehavioralTelemetry {
            total_evaluated: self
                .base_telemetry
                .total_evaluated
                .saturating_add(gk_telemetry.total_evaluated),
            allowed: self
                .base_telemetry
                .allowed
                .saturating_add(gk_telemetry.allowed),
            denied_scope: self
                .base_telemetry
                .denied_scope
                .saturating_add(gk_telemetry.denied_scope),
            denied_taint: self
                .base_telemetry
                .denied_taint
                .saturating_add(gk_telemetry.denied_taint),
            rerouted_loops: self
                .base_telemetry
                .rerouted_loops
                .saturating_add(gk_telemetry.rerouted_loops),
            halted_budget: self
                .base_telemetry
                .halted_budget
                .saturating_add(gk_telemetry.halted_budget),
            blocked_auto_submit: self
                .base_telemetry
                .blocked_auto_submit
                .saturating_add(gk_telemetry.blocked_auto_submit),
            chain_head_blake3: chain_head,
        }
    }

    /// Coordinates intra-process batched + multi-process ledger writes with an inter-process
    /// lockfile + disk reconciliation + atomic `0600` temp file `sync_all` + `rename` WITHOUT
    /// holding any in-memory `BehavioralGatekeeper` mutex (`#320 #9`).
    fn persist_batch_coordinated_atomic(
        path: &Path,
        mut payload: PersistedGatekeeperLedger,
        pending: &[(GatekeeperReceipt, GatekeeperVerdict)],
    ) -> Result<(BTreeMap<u64, GatekeeperReceipt>, PersistedGatekeeperLedger)> {
        let _lock = GatekeeperLockfileGuard::acquire(path)?;
        let mut reconciled_map: BTreeMap<u64, GatekeeperReceipt> = BTreeMap::new();

        let disk_exists = match std::fs::symlink_metadata(path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    bail!(
                        "refusing to overwrite non-regular file or symlink `{}`",
                        path.display()
                    );
                }
                true
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to inspect gatekeeper ledger `{}`", path.display())
                });
            }
        };

        if disk_exists {
            let existing_raw = read_regular_file_utf8_bounded(
                path,
                MAX_GATEKEEPER_LEDGER_BYTES,
                "gatekeeper ledger",
            )?;
            let mut disk: PersistedGatekeeperLedger = serde_json::from_str(&existing_raw)
                .with_context(|| {
                    format!(
                        "refusing to overwrite corrupt gatekeeper ledger `{}` (fail-closed)",
                        path.display()
                    )
                })?;
            validate_persisted_gatekeeper_ledger(&disk, path)?;

            if let Some((first_pending, _)) = pending.first() {
                if disk.next_seq > first_pending.seq {
                    // Another process advanced disk past the start of this batch; re-chain every
                    // pending receipt cleanly onto disk's verified head in exact FIFO order.
                    for (orig_r, verdict) in pending {
                        let mut r = orig_r.clone();
                        r.seq = disk.next_seq;
                        r.prev_receipt_blake3 = disk.telemetry.chain_head_blake3.clone();
                        r.receipt_blake3 = compute_chained_receipt_blake3(
                            r.seq,
                            &r.prev_receipt_blake3,
                            &r.proposal_blake3,
                            &r.verdict,
                            r.timestamp_unix,
                        );
                        disk.next_seq = r.seq.saturating_add(1);
                        disk.telemetry.total_evaluated =
                            disk.telemetry.total_evaluated.saturating_add(1);
                        match verdict {
                            GatekeeperVerdict::Allow => {
                                disk.telemetry.allowed = disk.telemetry.allowed.saturating_add(1);
                            }
                            GatekeeperVerdict::DenyFailClosed {
                                reason:
                                    DerailmentReason::ScopeDenied
                                    | DerailmentReason::HardBlockedInfra
                                    | DerailmentReason::ScopeDistanceExceeded
                                    | DerailmentReason::ShardMismatch
                                    | DerailmentReason::AutomationPolicyViolation
                                    | DerailmentReason::ProhibitedClass,
                            } => {
                                disk.telemetry.denied_scope =
                                    disk.telemetry.denied_scope.saturating_add(1);
                            }
                            GatekeeperVerdict::DenyFailClosed {
                                reason: DerailmentReason::FidesTaintViolation,
                            } => {
                                disk.telemetry.denied_taint =
                                    disk.telemetry.denied_taint.saturating_add(1);
                            }
                            GatekeeperVerdict::DenyFailClosed {
                                reason: DerailmentReason::ZeroAutoSubmissionTripwire,
                            } => {
                                disk.telemetry.blocked_auto_submit =
                                    disk.telemetry.blocked_auto_submit.saturating_add(1);
                            }
                            GatekeeperVerdict::Reroute { .. } => {
                                disk.telemetry.rerouted_loops =
                                    disk.telemetry.rerouted_loops.saturating_add(1);
                            }
                            GatekeeperVerdict::HaltTarget { .. }
                            | GatekeeperVerdict::HaltProgram { .. } => {
                                disk.telemetry.halted_budget =
                                    disk.telemetry.halted_budget.saturating_add(1);
                            }
                            _ => {}
                        }
                        disk.telemetry.chain_head_blake3 = r.receipt_blake3.clone();
                        if disk.receipts.len() >= MAX_RETAINED_GATEKEEPER_RECEIPTS {
                            let evicted = disk.receipts.remove(0);
                            disk.anchor_start_seq = evicted.seq.saturating_add(1);
                            disk.anchor_prev_blake3 = evicted.receipt_blake3;
                        }
                        disk.receipts.push(r.clone());
                        reconciled_map.insert(orig_r.seq, r);
                    }
                    payload = disk;
                }
            }
        }

        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let encoded = serde_json::to_vec_pretty(&payload)?;
        let tmp_path = parent.join(format!(
            ".gatekeeper-ledger.{}.tmp",
            uuid::Uuid::new_v4().as_simple()
        ));
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp_path)?;
            f.write_all(&encoded)?;
            f.sync_all()?;
        }
        #[cfg(not(unix))]
        {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            f.write_all(&encoded)?;
            f.sync_all()?;
        }
        if let Err(err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        Ok((reconciled_map, payload))
    }

    fn verify_chain(&self) -> bool {
        if self.receipts.is_empty() {
            return self.next_seq == 0
                && self.anchor_start_seq == 0
                && self.anchor_prev_blake3 == GATEKEEPER_GENESIS_BLAKE3
                && self.chain_head_blake3 == GATEKEEPER_GENESIS_BLAKE3
                && self.base_telemetry.total_evaluated == 0;
        }
        let Some(first) = self.receipts.front() else {
            return false;
        };
        let Some(last) = self.receipts.back() else {
            return false;
        };
        if first.seq != self.anchor_start_seq
            || last.seq.checked_add(1) != Some(self.next_seq)
            || last.receipt_blake3 != self.chain_head_blake3
        {
            return false;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedFeedCache {
    #[serde(default)]
    schema: String,
    #[serde(default)]
    scope: FeedFetchState,
    #[serde(default)]
    chaos_etag: Option<String>,
    #[serde(default)]
    chaos_last_modified: Option<String>,
}

impl Default for PersistedFeedCache {
    fn default() -> Self {
        Self {
            schema: FEED_CACHE_SCHEMA.to_owned(),
            scope: FeedFetchState::default(),
            chaos_etag: None,
            chaos_last_modified: None,
        }
    }
}

fn load_persisted_feed_cache(path: &Path) -> PersistedFeedCache {
    match read_regular_file_utf8_bounded(path, MAX_FEED_CACHE_BYTES, "feed cache") {
        Ok(raw) => match serde_json::from_str::<PersistedFeedCache>(&raw) {
            Ok(parsed) => parsed,
            Err(err) => {
                warn!(
                    path = %path.display(),
                    error = %err,
                    "ignoring corrupt feed-cache.json; starting with clean conditional headers"
                );
                PersistedFeedCache::default()
            }
        },
        Err(_) => PersistedFeedCache::default(),
    }
}

fn save_persisted_feed_cache_atomic(path: &Path, cache: &PersistedFeedCache) -> Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            bail!(
                "refusing to overwrite non-regular file or symlink `{}` as feed-cache.json",
                path.display()
            );
        }
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let encoded = serde_json::to_vec_pretty(cache)?;
    let tmp_path = parent.join(format!(
        ".feed-cache.{}.tmp",
        uuid::Uuid::new_v4().as_simple()
    ));
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)?;
        f.write_all(&encoded)?;
        f.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(&encoded)?;
        f.sync_all()?;
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

/// Returns `true` iff `rule` represents a concrete network-scannable target (`ApexDomain`,
/// `WildcardDomain`, `UrlPrefix`, or `IpAddr`), strictly filtering out `UnsupportedManual`
/// prose, `MobileAppId`, `SourceRepo`, `Cidr`, and `Asn` entries (`#383 #8`).
fn is_network_scannable_rule(rule: &lodestone_core::ScopeRule) -> bool {
    if rule.is_exclusion {
        return false;
    }
    matches!(
        rule.kind,
        AssetKind::ApexDomain { .. }
            | AssetKind::WildcardDomain { .. }
            | AssetKind::UrlPrefix { .. }
            | AssetKind::IpAddr { .. }
    ) && is_network_scannable_target(&rule.canonical)
}

/// Returns `true` iff a raw target string is a concrete network-scannable host/URL/IP
/// (never an `unsupported:`, `mobile:`, `repo:`, or `asn:` synthetic identifier, `#383 #8`).
fn is_network_scannable_target(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7f) || trimmed.len() > 2048
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    !(lower.starts_with("unsupported:")
        || lower.starts_with("mobile:")
        || lower.starts_with("repo:")
        || lower.starts_with("asn:")
        || lower.starts_with("https://unsupported:")
        || lower.starts_with("http://unsupported:"))
}

fn is_path_specific_concrete_exclusion(rule: &lodestone_core::ScopeRule) -> bool {
    if !is_concrete_network_exclusion(rule) {
        return false;
    }
    match &rule.kind {
        AssetKind::UrlPrefix { path_prefix, .. } => {
            let trimmed = path_prefix.trim();
            !trimmed.is_empty() && trimmed != "/"
        }
        AssetKind::UnsupportedManual { .. } => {
            let lower = rule.raw_identifier.to_ascii_lowercase();
            lower.starts_with("http://") || lower.starts_with("https://")
        }
        _ => false,
    }
}

fn normalize_activity_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "ok" | "success" => "ok",
        "warn" | "warning" => "warn",
        "err" | "error" => "err",
        "block" | "deny" | "blocked" => "block",
        _ => "info",
    }
}

fn normalize_activity_category(category: &str) -> &'static str {
    match category.trim().to_ascii_lowercase().as_str() {
        "stage" => "stage",
        "scope" => "scope",
        "chaos" => "chaos",
        "bridge" => "bridge",
        "gatekeeper" => "gatekeeper",
        "oracle" => "oracle",
        "steer" => "steer",
        _ => "system",
    }
}

fn clean_single_line(raw: &str, max_chars: usize) -> String {
    let scrubbed = SecretRedactor::new().scrub(raw);
    let safe = sanitize_ansi_cwe150(&scrubbed);
    let mut out = String::with_capacity(safe.len().min(max_chars));
    let mut prev_space = false;
    for ch in safe.chars() {
        if out.chars().count() >= max_chars {
            break;
        }
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim_end().to_owned()
}

fn stage_human_label(stage: Stage) -> &'static str {
    match stage {
        Stage::PassiveRecon => "passive inventory",
        Stage::DnsAndPostGate => "dnsx resolution",
        Stage::CidrCdnClassify => "cidr/cdn classify",
        Stage::PortInventory => "naabu port scan",
        Stage::HttpTlsFingerprint => "httpx probe",
        Stage::CrawlAndArtifactDiff => "katana crawl",
        Stage::TargetedDetection => "nuclei scan",
        Stage::VerificationAndCvd => "verification & cvd",
    }
}

fn derailment_reason_human(reason: DerailmentReason) -> &'static str {
    match reason {
        DerailmentReason::ScopeDenied => "out of scope",
        DerailmentReason::HardBlockedInfra => "blocked infrastructure",
        DerailmentReason::ScopeDistanceExceeded => "scope hop limit exceeded",
        DerailmentReason::ShardMismatch => "owned by another shard",
        DerailmentReason::AutomationPolicyViolation => "program automation policy",
        DerailmentReason::ProhibitedClass => "prohibited vulnerability class",
        DerailmentReason::FidesTaintViolation => "untrusted taint sink",
        DerailmentReason::ZeroAutoSubmissionTripwire => "zero auto-submission tripwire",
        DerailmentReason::RepeatedActionLoop => "repeated action loop",
        DerailmentReason::OscillationLoopDetected => "oscillation loop detected",
        DerailmentReason::TarpitDetected => "honeypot/tarpit detected",
        DerailmentReason::HypothesisStepCapReached => "hypothesis step budget reached",
        DerailmentReason::ProgramWindowCapReached => "program window step cap reached",
        DerailmentReason::SpendCapExceeded => "spend budget exceeded",
        DerailmentReason::GoalDriftNoActiveTarget => "no active target binding",
    }
}

fn gatekeeper_verdict_human(verdict: &GatekeeperVerdict) -> String {
    match verdict {
        GatekeeperVerdict::Allow => "allowed".to_owned(),
        GatekeeperVerdict::Throttle {
            retry_after_secs,
            reason,
        } => format!(
            "throttled ({retry_after_secs}s: {})",
            derailment_reason_human(*reason)
        ),
        GatekeeperVerdict::Reroute {
            reason,
            suggested_fallback,
        } => format!(
            "rerouted ({}; fallback={})",
            derailment_reason_human(*reason),
            clean_single_line(suggested_fallback, 80)
        ),
        GatekeeperVerdict::HaltTarget { reason } => {
            format!("halted target ({})", derailment_reason_human(*reason))
        }
        GatekeeperVerdict::HaltProgram { reason } => {
            format!("halted program ({})", derailment_reason_human(*reason))
        }
        GatekeeperVerdict::DenyFailClosed { reason } => {
            format!("denied ({})", derailment_reason_human(*reason))
        }
    }
}

fn collision_verdict_human(verdict: CollisionVerdict) -> &'static str {
    match verdict {
        CollisionVerdict::Clear => "clear",
        CollisionVerdict::PartialOverlap => "partial overlap",
        CollisionVerdict::HighCollisionDuplicate => "high duplicate collision",
    }
}

#[derive(Debug, Clone)]
struct CachedSharedExclusions {
    sync_seq: i64,
    shared: Arc<SharedExclusions>,
    path_rules: Arc<Vec<lodestone_core::ScopeRule>>,
}

#[derive(Debug, Clone, Copy)]
struct ProgramPriorityKey {
    has_steering: bool,
    finding_count: usize,
    offers_bounty: bool,
    weighted_ev: f64,
    active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SnapshotCacheKey {
    store_sync_seq: i64,
    mutation_epoch: u64,
    paused: bool,
    doctor_ts: i64,
    watchdog_pressure: MemoryPressureLevel,
    tarpit_blocks: u64,
}

#[derive(Debug, Clone)]
struct CachedControlPlaneSnapshot {
    built_at: Instant,
    key: SnapshotCacheKey,
    snapshot: Arc<ControlPlaneSnapshot>,
}

#[derive(Debug, Clone)]
struct CachedFrontiersSnapshot {
    built_at: Instant,
    key: SnapshotCacheKey,
    frontiers: FrontiersSnapshot,
}

#[derive(Debug, Clone)]
struct CachedAlertsSnapshot {
    built_at: Instant,
    key: SnapshotCacheKey,
    alerts: Vec<AlertItem>,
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

/// Unified host, ProjectDiscovery (16 binaries + `massdns`), and 11-sibling diagnostic report.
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
    /// True when `data_dir` can be created and written to cleanly.
    pub data_dir_writable: bool,
    /// All discovered ProjectDiscovery + passive binaries (`subfinder`, `dnsx`, `httpx`, `nuclei`, etc.).
    pub recon_binaries: BTreeMap<String, AdapterStatus>,
    /// Full 11-repo public sibling security suite ecosystem doctor report.
    pub ecosystem: EcosystemDoctorReport,
    /// `bounty-report-studio` CVD readiness status.
    pub cvd_pipeline_status: AdapterStatus,
    /// Optional non-core external adapters (e.g. `blood-browser`) reported separately from core `17/17`.
    #[serde(default)]
    pub optional_adapters: Vec<OptionalAdapterStatus>,
    /// Zero-auto-submission invariant attestation (always `true`).
    pub zero_auto_submission_enforced: bool,
}

/// Summary returned by offline HAR 1.2 browser-surface ingestion (`lodestone ingest-har`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarIngestReport {
    /// Owning canonical program identifier.
    pub program_id: String,
    /// Number of in-scope origin snapshots parsed from the HAR 1.2 archive.
    pub snapshots_parsed: usize,
    /// Number of in-scope assets upserted into SQLite (and indexed into FTS5).
    pub assets_upserted: usize,
    /// Number of OAM-Lite attack-surface graph nodes persisted.
    pub graph_nodes_upserted: usize,
    /// Number of OAM-Lite directed graph edges persisted.
    pub graph_edges_upserted: usize,
    /// Total strictly value-free HTML forms detected across in-scope snapshots.
    pub forms_detected: usize,
    /// Total scope-validated XHR/Fetch endpoints discovered across in-scope snapshots.
    pub xhr_endpoints: usize,
    /// Total deduplicated `NewRouteAdded` delta events persisted into SQLite.
    pub deltas_emitted: usize,
    /// Number of passive posture captures ingested into Frontier 2 `PostureDriftEngine`.
    pub posture_captures_ingested: usize,
    /// Count of out-of-scope or excluded entries dropped fail-closed.
    pub dropped_out_of_scope: u64,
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

/// Structured telemetry summary returned by [`DaemonState::execute_active_work_unit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveStageExecutionReport {
    /// Active ProjectDiscovery stage executed.
    pub stage: Stage,
    /// BLAKE3 digest of the authorizing [`GatekeeperReceipt`].
    pub gatekeeper_receipt_blake3: String,
    /// Number of scope-validated targets passed to the stage binary.
    pub inputs_processed: u64,
    /// Number of targets/outputs dropped fail-closed by scope or private-IP gates.
    pub inputs_skipped: u64,
    /// Number of discovered assets upserted into SQLite.
    pub assets_upserted: usize,
    /// Number of OAM-Lite graph nodes upserted into SQLite.
    pub graph_nodes_upserted: usize,
    /// Number of redacted, storm-broken candidate findings persisted.
    pub findings_persisted: usize,
    /// Elapsed stage wall-clock time in milliseconds.
    pub elapsed_ms: u64,
}

/// Typed live dispatch request across all 7 integrated sibling security suite bridges
/// (`boresight`, `metamorph`, `ironforge`, `shearwall`, `caisson`, `lazarus`, `bounty-report-studio`).
#[derive(Debug, Clone)]
pub enum SiblingBridgeRequest {
    /// Query `boresight` local prior-art CTI corpus (offline).
    BoresightPriorArt {
        /// Owning authorized program ID.
        program_id: String,
        /// Search query (e.g. CWE or component keyword).
        query: String,
        /// Maximum prior-art hits.
        limit: usize,
    },
    /// Offline `metamorph` dossier export ONLY (never live target subcommands).
    MetamorphExport {
        /// Owning authorized program ID.
        program_id: String,
        /// Path to validated offline dossier file.
        dossier_path: PathBuf,
        /// Export target format.
        target: MetamorphExportTarget,
        /// Destination artifact path.
        out_path: PathBuf,
    },
    /// Gate 2 `ironforge` polyglot white-box AuthZ-drift scan on an in-scope repo.
    IronforgeScan {
        /// Owning authorized program ID.
        program_id: String,
        /// Canonical in-scope repository slug (e.g. `github.com/org/repo`).
        repo_slug: String,
        /// Local cloned repository path.
        repo_path: PathBuf,
        /// Optional SARIF output path.
        sarif_out: Option<PathBuf>,
    },
    /// Export conflict-free hardening suite policies via `shearwall export --target suite`.
    ShearwallExportSuite {
        /// Owning authorized program ID.
        program_id: String,
        /// Output directory for suite policy files.
        out_dir: PathBuf,
        /// Optional target directory.
        target_dir: Option<PathBuf>,
        /// Optional profile name.
        profile: Option<String>,
    },
    /// Run offline exploit-chain kill-graph simulation via `shearwall attack-sim`.
    ShearwallAttackSim {
        /// Owning authorized program ID.
        program_id: String,
        /// Optional target directory.
        target_dir: Option<PathBuf>,
        /// Optional profile name.
        profile: Option<String>,
    },
    /// Verify a signed zero-import C7 Wasm declassifier via `caisson verify-declassifier`.
    CaissonVerifyDeclassifier {
        /// Owning authorized program ID.
        program_id: String,
        /// Path to declassifier manifest JSON.
        manifest_path: PathBuf,
        /// Path to Wasm module.
        wasm_path: PathBuf,
        /// Hex-encoded Ed25519 verifying key.
        pubkey: String,
    },
    /// Verify an exported `L.A.Z.A.R.U.S.` `allow.txt` scope file.
    LazarusVerifyScope {
        /// Owning authorized program ID.
        program_id: String,
        /// Path to `allow.txt`.
        allow_txt: PathBuf,
        /// Optional environment variable holding `LAZARUS_SCOPE_KEY`.
        scope_key_env: Option<String>,
    },
    /// Prepare a Merkle-sealed human-review CVD draft via `bounty-report-studio` (zero auto-submit).
    BountyReportStudioCvd {
        /// Owning authorized program ID.
        program_id: String,
        /// Persisted corroborated finding key.
        finding_key: String,
        /// Output directory for CVD bundle & rendered dossier.
        out_dir: PathBuf,
    },
}

impl SiblingBridgeRequest {
    /// Returns the owning `program_id` for fail-closed scope and gatekeeper binding.
    #[must_use]
    pub fn program_id(&self) -> &str {
        match self {
            Self::BoresightPriorArt { program_id, .. }
            | Self::MetamorphExport { program_id, .. }
            | Self::IronforgeScan { program_id, .. }
            | Self::ShearwallExportSuite { program_id, .. }
            | Self::ShearwallAttackSim { program_id, .. }
            | Self::CaissonVerifyDeclassifier { program_id, .. }
            | Self::LazarusVerifyScope { program_id, .. }
            | Self::BountyReportStudioCvd { program_id, .. } => program_id,
        }
    }
}

/// Result returned by [`DaemonState::dispatch_sibling_bridge`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiblingBridgeOutcome {
    /// Dispatched sibling tool identifier.
    pub tool: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Authorizing `BehavioralGatekeeper` BLAKE3 receipt digest.
    pub gatekeeper_receipt_blake3: String,
    /// Structured JSON payload returned by the bridge.
    pub payload: serde_json::Value,
}

/// RAII guard registering an active subprocess handle with [`MemoryWatchdog`] and
/// unconditionally unregistering it on completion, error, or cancellation (`#268 #11`).
struct WatchdogChildGuard {
    watchdog: Arc<MemoryWatchdog>,
    work_id: String,
}

impl WatchdogChildGuard {
    fn register(watchdog: Arc<MemoryWatchdog>, handle: ActiveChildHandle) -> Self {
        let work_id = handle.work_id.clone();
        watchdog.register_child(handle);
        Self { watchdog, work_id }
    }
}

impl Drop for WatchdogChildGuard {
    fn drop(&mut self) {
        self.watchdog.unregister_child(&self.work_id);
    }
}

/// RAII guard unconditionally cancelling the per-stage loopback `ScopeEgressProxy`
/// on normal exit, early error return, or cancellation (`#320 #29`).
struct ProxyCancelGuard(CancellationToken);

impl Drop for ProxyCancelGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Prohibited nuclei tags that MUST be rejected fail-closed regardless of config (`#320 #2`).
const PROHIBITED_ACTIVE_SCAN_TAGS: &[&str] = &[
    "dos",
    "intrusive",
    "fuzz",
    "bruteforce",
    "brute-force",
    "brute_force",
];

fn validate_active_scan_policy_inputs(templates: &[PathBuf], tags: &[String]) -> Result<()> {
    if templates.is_empty() && tags.is_empty() {
        bail!(
            "refusing ActiveTemplateScanStage with both active_scan_templates and active_scan_tags empty (fail-closed)"
        );
    }
    for raw_tag in tags {
        if raw_tag.bytes().any(|b| b < 0x20 || b == 0x7f) {
            bail!("active_scan_tags contains control characters (fail-closed)");
        }
        let trimmed = raw_tag.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed.starts_with('-') {
            bail!("active_scan_tags entry `{raw_tag}` is empty or starts with `-` (fail-closed)");
        }
        if PROHIBITED_ACTIVE_SCAN_TAGS.contains(&trimmed.as_str()) {
            bail!(
                "active_scan_tags contains prohibited tag `{trimmed}` (dos/intrusive/fuzz/bruteforce denied fail-closed)"
            );
        }
    }
    Ok(())
}

/// Resolves a `L.A.Z.A.R.U.S.` scope verification HMAC key from an allowlisted `LAZARUS_*`
/// environment variable, failing closed when the variable name is non-allowlisted or unset/empty (`#320 #34`).
fn resolve_lazarus_scope_key_with(
    env_name: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<Zeroizing<String>> {
    let trimmed = env_name.trim();
    let valid_name = trimmed.starts_with("LAZARUS_")
        && trimmed.len() > "LAZARUS_".len()
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    if !valid_name {
        bail!(
            "lazarus scope_key_env `{trimmed}` rejected: must match `LAZARUS_[A-Z0-9_]+` allowlist"
        );
    }
    let val = lookup(trimmed)
        .filter(|v| !v.trim().is_empty())
        .with_context(|| {
            format!("required lazarus HMAC env var `{trimmed}` is unset or empty (fail-closed)")
        })?;
    Ok(Zeroizing::new(val))
}

/// Shared per-snapshot SQLite & graph context eliminating N+1 queries, redundant gzip
/// decompressions, and triple `ChainGraph` rebuilds inside `control_plane_snapshot()` (`#275 #2`, `#322 #4`).
struct SnapshotContext {
    now: i64,
    programs: Vec<ProgramRecord>,
    work_units: Vec<WorkUnit>,
    findings: Vec<Finding>,
    findings_by_prog: BTreeMap<String, Vec<Finding>>,
    hypotheses: Vec<Hypothesis>,
    chaos_summaries: Vec<ChaosProgramSummary>,
    deltas_by_prog: BTreeMap<String, Vec<DeltaEvent>>,
    assets_by_prog: BTreeMap<String, Vec<AssetRecord>>,
    chain_graph: ChainGraph,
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
    /// Dedicated disk I/O lock serializing `gatekeeper-ledger.json` lockfile/fsync writes WITHOUT
    /// holding `gatekeeper` or `gatekeeper_receipts` across filesystem syscalls (`#320 #9`).
    gatekeeper_io_lock: Mutex<()>,
    /// Count of gatekeeper ledger persistence errors observed (surfaced in telemetry/tests).
    gatekeeper_persist_errors: AtomicU64,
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
    /// Async mutex serializing `apply_steering` read-modify-save-commit transactions (`#320 #7`).
    steering_write_lock: tokio::sync::Mutex<()>,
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
    /// Sibling security suite 11-tool public registry.
    pub ecosystem: EcosystemRegistry,
    /// Discovered ProjectDiscovery + passive binaries registry.
    pub binaries: BinaryRegistry,
    /// Isolated subprocess executor shared across active PD stages.
    command_executor: Arc<dyn CommandExecutor>,
    /// Single-lookup DNS resolver shared across `ScopeEgressProxy`, `HttpProbeStage`, and `PortDiscoveryStage` (`#336`).
    dns_resolver: Arc<dyn ProxyDnsResolver>,
    /// Concurrency limiter honoring `PodBudget::serialize_heavy_stages` & `max_external_procs`.
    heavy_stage_semaphore: Arc<Semaphore>,
    /// Random per-process hex identifier minted at `DaemonState` startup (`#385 #3`).
    boot_id: String,
    /// Persistent conditional HTTP (`ETag`/`Last-Modified`) state for scope connectors.
    feed_fetch_state: Mutex<FeedFetchState>,
    /// Persistent conditional HTTP (`ETag`, `Last-Modified`) headers for Chaos index.
    chaos_index_headers: Mutex<(Option<String>, Option<String>)>,
    /// Dedicated I/O lock serializing atomic `<data_dir>/feed-cache.json` writes.
    feed_cache_io_lock: Arc<Mutex<()>>,
    /// Watermark of finding keys already hydrated into `self.collision` (eliminates poll re-ingest).
    collision_hydrated_keys: Mutex<BTreeSet<String>>,
    /// 1.5s single-flight TTL cache for `control_plane_snapshot` (invalidated on mutations).
    snapshot_cache: Arc<Mutex<Option<CachedControlPlaneSnapshot>>>,
    /// 1.5s single-flight TTL cache for `frontiers_snapshot` (`#320 #33`).
    frontiers_cache: Arc<Mutex<Option<CachedFrontiersSnapshot>>>,
    /// 1.5s single-flight TTL cache for `alerts_snapshot` (`#320 #33`).
    alerts_cache: Arc<Mutex<Option<CachedAlertsSnapshot>>>,
    /// Monotonic local mutation epoch invalidating snapshot caches immediately on writes.
    snapshot_mutation_epoch: Arc<AtomicU64>,
    /// Single-flight lock coalescing concurrent snapshot refreshes (`control_plane`, `frontiers`, `alerts`).
    snapshot_refresh_lock: tokio::sync::Mutex<()>,
    /// Last observed memory watchdog pressure tier (triggers cache invalidation on transitions, `#320 #33`).
    last_watchdog_pressure: Mutex<MemoryPressureLevel>,
    /// `sync_seq`-keyed zero-copy cache of compiled concrete global exclusions (`Arc<SharedExclusions>`)
    /// plus path-specific concrete exclusions for `ScopeEgressProxy` across ALL stored programs (`#383 #1`).
    global_excludes_cache: Mutex<Option<CachedSharedExclusions>>,
    /// Monotonic sequence counter for live under-the-hood [`ActivityLogEntry`] stream.
    activity_seq: Arc<AtomicU64>,
    /// Bounded in-memory ring buffer (`<= 200`) of concise human-readable execution activity entries.
    activity_log: Arc<Mutex<VecDeque<ActivityLogEntry>>>,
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
        let all_bins = Self::all_doctor_binary_names();
        let binaries =
            BinaryRegistry::discover_in_dirs(BinaryRegistry::standard_search_dirs(), &all_bins);
        let executor = Arc::new(TokioCommandExecutor::new(config.pod_budget()));
        Self::open_with_runtime(config, executor, binaries).await
    }

    /// Opens or initializes [`DaemonState`] with an explicit [`CommandExecutor`] and
    /// [`BinaryRegistry`] (enabling deterministic active-stage subprocess tests).
    ///
    /// # Errors
    /// Returns an error if configuration validation, directory creation, or SQLite startup fails.
    pub async fn open_with_runtime(
        config: LodestoneConfig,
        command_executor: Arc<dyn CommandExecutor>,
        binaries: BinaryRegistry,
    ) -> Result<Arc<Self>> {
        Self::open_with_runtime_and_dns(
            config,
            command_executor,
            binaries,
            Arc::new(SystemDnsResolver),
        )
        .await
    }

    /// Opens or initializes [`DaemonState`] with explicit [`CommandExecutor`], [`BinaryRegistry`],
    /// and [`ProxyDnsResolver`] (enabling 100% deterministic offline active-stage tests, `#336`).
    ///
    /// # Errors
    /// Returns an error if configuration validation, directory creation, or SQLite startup fails.
    pub async fn open_with_runtime_and_dns(
        config: LodestoneConfig,
        command_executor: Arc<dyn CommandExecutor>,
        binaries: BinaryRegistry,
        dns_resolver: Arc<dyn ProxyDnsResolver>,
    ) -> Result<Arc<Self>> {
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
            } else {
                warn!("ai.enable_tier2_asmie is true without ai.asmie_model_path; Tier 2 ASMIE inactive");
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
        let gatekeeper_ledger_path = config.data_dir.join(GATEKEEPER_LEDGER_FILENAME);
        let gatekeeper_receipts = Mutex::new(
            GatekeeperReceiptLog::load_or_default(gatekeeper_ledger_path)
                .context("failed to load persisted gatekeeper-ledger.json")?,
        );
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
                    .map(|p| p.policy.max_rps.max(0.05));
                let effective = match policy_ceil {
                    Some(ceil) => rps.clamp(0.05, ceil),
                    None => rps.max(0.05),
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

        let ecosystem = build_configured_ecosystem_registry(&config);
        let heavy_permits = if budget.serialize_heavy_stages {
            1
        } else {
            budget.max_external_procs.max(1)
        };
        let heavy_stage_semaphore = Arc::new(Semaphore::new(heavy_permits));
        let watchdog = Arc::new(MemoryWatchdog::new(
            budget.ram_limit_mib,
            Duration::from_millis(config.runtime.watchdog_poll_ms),
        ));
        let paused = AtomicBool::new(config.runtime.pause_on_start);
        let (event_tx, _) = broadcast::channel(256);
        let boot_id = uuid::Uuid::new_v4().as_simple().to_string();
        let persisted_feed_cache =
            load_persisted_feed_cache(&config.data_dir.join(FEED_CACHE_FILENAME));

        let state = Arc::new(Self {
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
            gatekeeper_io_lock: Mutex::new(()),
            gatekeeper_persist_errors: AtomicU64::new(0),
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
            steering_write_lock: tokio::sync::Mutex::new(()),
            doctor_cache,
            doctor_refresh_in_flight,
            doctor_refresh_notify,
            initial_jepa_steps,
            storm_breaker,
            ecosystem,
            binaries,
            command_executor,
            dns_resolver,
            heavy_stage_semaphore,
            boot_id,
            feed_fetch_state: Mutex::new(persisted_feed_cache.scope),
            chaos_index_headers: Mutex::new((
                persisted_feed_cache.chaos_etag,
                persisted_feed_cache.chaos_last_modified,
            )),
            feed_cache_io_lock: Arc::new(Mutex::new(())),
            collision_hydrated_keys: Mutex::new(BTreeSet::new()),
            snapshot_cache: Arc::new(Mutex::new(None)),
            frontiers_cache: Arc::new(Mutex::new(None)),
            alerts_cache: Arc::new(Mutex::new(None)),
            snapshot_mutation_epoch: Arc::new(AtomicU64::new(0)),
            snapshot_refresh_lock: tokio::sync::Mutex::new(()),
            last_watchdog_pressure: Mutex::new(MemoryPressureLevel::Normal),
            global_excludes_cache: Mutex::new(None),
            activity_seq: Arc::new(AtomicU64::new(0)),
            activity_log: Arc::new(Mutex::new(VecDeque::with_capacity(
                MAX_ACTIVITY_RING_ENTRIES,
            ))),
            watchdog,
            paused,
            tarpit_blocks: AtomicU64::new(0),
            event_tx,
            cancel: CancellationToken::new(),
        });
        state.record_activity(
            "info",
            "system",
            None,
            None,
            format!(
                "Daemon ready (profile={}, shard={}/{}, active_scanners={})",
                pod_profile_slug(state.config.profile),
                state.config.shard.index,
                state.config.shard.total,
                if state.config.runtime.enable_active_scanners {
                    "enabled"
                } else {
                    "passive-only"
                }
            ),
        );
        Ok(state)
    }

    /// Returns the random per-process hex identifier minted at `DaemonState` startup.
    #[must_use]
    pub fn boot_id(&self) -> &str {
        &self.boot_id
    }

    /// Records a concise, secret-redacted entry into the bounded in-memory activity ring buffer
    /// (`<= 200` entries) and broadcasts an SSE `TelemetryEvent` (`kind: "activity"`) for real-time
    /// Web UI & TUI visibility.
    pub fn record_activity(
        &self,
        level: &str,
        category: &str,
        program_id: Option<&str>,
        target: Option<&str>,
        summary: impl AsRef<str>,
    ) -> ActivityLogEntry {
        let entry = Self::push_activity_to_ring(
            &self.activity_seq,
            &self.activity_log,
            &self.event_tx,
            level,
            category,
            program_id,
            target,
            summary.as_ref(),
        );
        entry
    }

    #[allow(clippy::too_many_arguments)]
    fn push_activity_to_ring(
        activity_seq: &AtomicU64,
        activity_log: &Mutex<VecDeque<ActivityLogEntry>>,
        event_tx: &broadcast::Sender<TelemetryEvent>,
        level: &str,
        category: &str,
        program_id: Option<&str>,
        target: Option<&str>,
        summary: &str,
    ) -> ActivityLogEntry {
        let seq = activity_seq
            .fetch_add(1, Ordering::SeqCst)
            .saturating_add(1);
        let ts_unix = now_unix_secs();
        let entry = ActivityLogEntry {
            seq,
            ts_unix,
            level: normalize_activity_level(level).to_owned(),
            category: normalize_activity_category(category).to_owned(),
            program_id: program_id
                .map(|p| clean_single_line(p, 128))
                .filter(|p| !p.is_empty()),
            target: target
                .map(|t| clean_single_line(t, 160))
                .filter(|t| !t.is_empty()),
            summary: clean_single_line(summary, 240),
        };
        {
            let mut ring = activity_log.lock();
            if ring.len() >= MAX_ACTIVITY_RING_ENTRIES {
                let _ = ring.pop_front();
            }
            ring.push_back(entry.clone());
        }
        let _ = event_tx.send(TelemetryEvent {
            kind: "activity".to_owned(),
            message: entry.summary.clone(),
            payload: serde_json::to_value(&entry).unwrap_or_default(),
            timestamp_unix: ts_unix,
        });
        entry
    }

    /// Returns up to `limit` newest-first [`ActivityLogEntry`] items from the bounded ring buffer.
    #[must_use]
    pub fn recent_activity(&self, limit: usize) -> Vec<ActivityLogEntry> {
        let cap = limit.min(MAX_ACTIVITY_RING_ENTRIES);
        self.activity_log
            .lock()
            .iter()
            .rev()
            .take(cap)
            .cloned()
            .collect()
    }

    async fn persist_feed_cache(&self) {
        let path = self.config.data_dir.join(FEED_CACHE_FILENAME);
        let (chaos_etag, chaos_last_modified) = self.chaos_index_headers.lock().clone();
        let payload = PersistedFeedCache {
            schema: FEED_CACHE_SCHEMA.to_owned(),
            scope: self.feed_fetch_state.lock().clone(),
            chaos_etag,
            chaos_last_modified,
        };
        let io_lock = self.feed_cache_io_lock.clone();
        let res = tokio::task::spawn_blocking(move || {
            let _guard = io_lock.lock();
            save_persisted_feed_cache_atomic(&path, &payload)
        })
        .await;
        match res {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                warn!(error = %err, "failed to persist feed-cache.json");
            }
            Err(err) => {
                warn!(error = %err, "feed-cache persistence task failed");
            }
        }
    }

    /// Invalidates all short-lived snapshot TTL caches (`control_plane`, `frontiers`, `alerts`)
    /// immediately on any write or state transition (`#320 #33`).
    pub fn invalidate_snapshot_cache(&self) {
        self.snapshot_mutation_epoch.fetch_add(1, Ordering::SeqCst);
        *self.snapshot_cache.lock() = None;
        *self.frontiers_cache.lock() = None;
        *self.alerts_cache.lock() = None;
    }

    fn current_snapshot_cache_key(
        &self,
        store_sync_seq: i64,
        watchdog_pressure: MemoryPressureLevel,
    ) -> SnapshotCacheKey {
        SnapshotCacheKey {
            store_sync_seq,
            mutation_epoch: self.snapshot_mutation_epoch.load(Ordering::SeqCst),
            paused: self.is_paused(),
            doctor_ts: self.doctor_cache.lock().as_ref().map_or(0, |(ts, _)| *ts),
            watchdog_pressure,
            tarpit_blocks: self.tarpit_blocks.load(Ordering::Relaxed),
        }
    }

    fn note_watchdog_pressure(&self, pressure: MemoryPressureLevel) {
        let mut last = self.last_watchdog_pressure.lock();
        if *last != pressure {
            *last = pressure;
            drop(last);
            self.invalidate_snapshot_cache();
        }
    }

    /// Compiles a fail-closed [`CompiledScopeAst`] propagating `config.runtime.allow_loopback_sim`.
    #[must_use]
    pub fn compile_program_ast(&self, program: &ProgramRecord) -> CompiledScopeAst {
        CompiledScopeAst::from_program(program)
            .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim)
    }

    /// Merges explicit concrete network global exclusion rules onto a clone of `program` without
    /// widening `program.includes` or propagating `UnsupportedManual`/`UnparseableNetwork` rules
    /// across unrelated programs (`#320 #8`, `#383 #1`).
    #[must_use]
    pub fn merge_program_with_exclusion_rules(
        program: &ProgramRecord,
        global_excludes: &[lodestone_core::ScopeRule],
    ) -> ProgramRecord {
        let mut merged = program.clone();
        let mut seen: BTreeSet<String> = merged
            .excludes
            .iter()
            .map(|r| format!("{:?}|{}", r.kind, r.canonical.to_ascii_lowercase()))
            .collect();
        for ex in global_excludes {
            let mut ex_rule = ex.clone();
            ex_rule.is_exclusion = true;
            if !is_concrete_network_exclusion(&ex_rule) {
                continue;
            }
            let key = format!(
                "{:?}|{}",
                ex_rule.kind,
                ex_rule.canonical.to_ascii_lowercase()
            );
            if seen.insert(key) {
                merged.excludes.push(ex_rule);
            }
        }
        merged
    }

    /// Compiles and caches ONE shared [`SharedExclusions`] overlay across EVERY stored program in
    /// SQLite — BOTH active AND inactive (`#320 #8`, `#383 #1`) — indexing strictly concrete
    /// network exclusions ([`is_concrete_network_exclusion`]) so non-network or unparseable rules
    /// NEVER poison unrelated programs and AST compilation stays `O(total_rules)` instead of `O(N*E)`.
    async fn load_shared_exclusions(
        &self,
    ) -> Result<(Arc<SharedExclusions>, Arc<Vec<lodestone_core::ScopeRule>>)> {
        let sync_seq = self.store.current_sync_seq().await?;
        if let Some(ref cached) = *self.global_excludes_cache.lock() {
            if cached.sync_seq == sync_seq {
                return Ok((Arc::clone(&cached.shared), Arc::clone(&cached.path_rules)));
            }
        }
        let db_path = self.config.db_path();
        let profile = self.config.profile;
        let (shared, path_rules) = tokio::task::spawn_blocking(
            move || -> Result<(Arc<SharedExclusions>, Arc<Vec<lodestone_core::ScopeRule>>)> {
                let conn = lodestone_store::open_reader_connection(&db_path, profile)
                    .context("failed to open read-only WAL connection for global exclusions")?;
                let mut stmt = conn
                    .prepare("SELECT excludes_json FROM programs ORDER BY program_id ASC")
                    .context("failed to prepare global exclusions query")?;
                let rows = stmt
                    .query_map([], |row| row.get::<_, String>(0))
                    .context("failed to query global program exclusions")?;
                let mut concrete_rules = Vec::new();
                let mut path_specific_rules = Vec::new();
                let mut seen = BTreeSet::new();
                for row in rows {
                    let raw_json = row.context("failed to read excludes_json row")?;
                    let parsed: Vec<lodestone_core::ScopeRule> = serde_json::from_str(&raw_json)
                        .context("failed to parse stored excludes_json")?;
                    for mut rule in parsed {
                        rule.is_exclusion = true;
                        if !is_concrete_network_exclusion(&rule) {
                            continue;
                        }
                        let key = format!(
                            "{:?}|{}|{}",
                            rule.kind,
                            rule.canonical.to_ascii_lowercase(),
                            rule.raw_identifier.to_ascii_lowercase()
                        );
                        if seen.insert(key) {
                            if is_path_specific_concrete_exclusion(&rule) {
                                path_specific_rules.push(rule.clone());
                            }
                            concrete_rules.push(rule);
                        }
                    }
                }
                let shared = SharedExclusions::from_rules(&concrete_rules);
                Ok((shared, Arc::new(path_specific_rules)))
            },
        )
        .await
        .context("global exclusions reader task failed")??;
        *self.global_excludes_cache.lock() = Some(CachedSharedExclusions {
            sync_seq,
            shared: Arc::clone(&shared),
            path_rules: Arc::clone(&path_rules),
        });
        Ok((shared, path_rules))
    }

    /// Compiles a fleet-wide fail-closed [`CompiledScopeAst`] across all active programs overlaid
    /// with cached concrete global exclusions across BOTH active and inactive programs (`#383 #1`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn compile_fleet_scope_ast(&self) -> Result<CompiledScopeAst> {
        let progs = self.store.list_programs().await?;
        let (shared, _) = self.load_shared_exclusions().await?;
        Ok(CompiledScopeAst::from_programs(&progs)
            .with_shared_exclusions(shared)
            .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim))
    }

    /// Loads cached concrete global exclusions across ALL stored programs (active + inactive) and
    /// builds a zero-copy [`CompiledScopeAst`] overlaid with [`SharedExclusions`] (`#383 #1`).
    async fn compile_program_ast_with_shared_exclusions(
        &self,
        program: &ProgramRecord,
    ) -> Result<CompiledScopeAst> {
        let (shared, _) = self.load_shared_exclusions().await?;
        Ok(
            CompiledScopeAst::from_program_with_shared_exclusions(program, shared)
                .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim),
        )
    }

    /// Loads cached concrete global exclusions across ALL stored programs (active + inactive) and
    /// builds both the [`CompiledScopeAst`] and a proxy-safe [`ProgramRecord`] carrying any
    /// global path-specific concrete exclusions (`#320 #8`, `#383 #1`).
    async fn compile_global_scope_ast_for_program(
        &self,
        program: &ProgramRecord,
    ) -> Result<(CompiledScopeAst, ProgramRecord)> {
        let (shared, path_rules) = self.load_shared_exclusions().await?;
        let merged = Self::merge_program_with_exclusion_rules(program, path_rules.as_slice());
        let ast = CompiledScopeAst::from_program_with_shared_exclusions(program, shared)
            .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim);
        Ok((ast, merged))
    }

    /// Builds a validated loopback `caplock wrap` [`BridgeInvocation`] honoring
    /// `config.ecosystem.caplock_wrap_addr` (`#268 #2`).
    ///
    /// # Errors
    /// Returns an error if `caplock_wrap_addr` fails loopback validation or `caplock` spec building fails.
    pub fn build_caplock_wrap_invocation(
        &self,
        policy_path: &Path,
        upstream_url: &str,
        spend_cap_usd: Option<f64>,
    ) -> Result<BridgeInvocation> {
        let wrap_cfg = CaplockWrapConfig {
            listen_addr: self.config.ecosystem.caplock_wrap_addr.clone(),
            enforce: true,
            policy_path: Some(policy_path.to_path_buf()),
            upstream: Some(upstream_url.to_owned()),
            llm_upstream: None,
            receipt_log: None,
            spend_cap_usd,
            agent_max_rps: Some(self.config.runtime.active_max_rps),
            llm_api_key_env_value: None,
            allow_non_loopback: false,
        };
        self.ecosystem
            .caplock
            .build_wrap_spec(&wrap_cfg)
            .context("failed to build caplock wrap specification")
    }

    /// Reads an existing `lodestone-signing.key` atomically (`O_NOFOLLOW` + `fstat` metadata
    /// validation + bounded read into `Zeroizing`) eliminating stat-then-open TOCTOU (`#273 #20`).
    fn read_existing_signing_key(key_path: &Path) -> Result<Option<SigningKey>> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            if let Some(flags) = crate::config::unix_nofollow_nonblock_flags() {
                opts.custom_flags(flags);
            } else {
                match std::fs::symlink_metadata(key_path) {
                    Ok(meta) if !meta.file_type().is_file() => {
                        bail!(
                            "refusing to load non-regular file or symlink `{}` as lodestone-signing.key",
                            key_path.display()
                        );
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to inspect signing key metadata `{}`",
                                key_path.display()
                            )
                        });
                    }
                    Ok(_) => {}
                }
            }
        }
        #[cfg(not(unix))]
        {
            match std::fs::symlink_metadata(key_path) {
                Ok(meta) if !meta.file_type().is_file() => {
                    bail!(
                        "refusing to load non-regular file or symlink `{}` as lodestone-signing.key",
                        key_path.display()
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(err) => return Err(err.into()),
                Ok(_) => {}
            }
        }

        let file = match opts.open(key_path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                // On Unix with O_NOFOLLOW, symlinks fail with ELOOP (`raw_os_error() == 40` on Linux).
                return Err(err).with_context(|| {
                    format!(
                        "refusing or failing to open signing key `{}` (symlinks/non-regular files rejected)",
                        key_path.display()
                    )
                });
            }
        };

        let meta = file.metadata().with_context(|| {
            format!(
                "failed to stat open signing key descriptor `{}`",
                key_path.display()
            )
        })?;
        if !meta.file_type().is_file() {
            bail!(
                "refusing to load non-regular file `{}` as lodestone-signing.key",
                key_path.display()
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode() & 0o777;
            if (mode & 0o077) != 0 {
                bail!(
                    "refusing to load `{}` with insecure permissions {:04o} (must have no group/other bits; expected 0600)",
                    key_path.display(),
                    mode
                );
            }
        }
        if meta.len() > MAX_SIGNING_KEY_FILE_BYTES as u64 {
            bail!(
                "lodestone-signing.key `{}` exceeds {MAX_SIGNING_KEY_FILE_BYTES} byte limit",
                key_path.display()
            );
        }
        let mut raw_bytes = Zeroizing::new(Vec::new());
        file.take((MAX_SIGNING_KEY_FILE_BYTES as u64) + 1)
            .read_to_end(&mut raw_bytes)?;
        if raw_bytes.len() > MAX_SIGNING_KEY_FILE_BYTES {
            bail!(
                "lodestone-signing.key `{}` exceeded {MAX_SIGNING_KEY_FILE_BYTES} byte limit during read",
                key_path.display()
            );
        }
        let hex_raw = Zeroizing::new(
            String::from_utf8(raw_bytes.to_vec())
                .context("lodestone-signing.key is not valid UTF-8")?,
        );
        let bytes = Zeroizing::new(
            hex::decode(hex_raw.trim()).context("invalid hex in lodestone-signing.key")?,
        );
        if bytes.len() != 32 {
            bail!("lodestone-signing.key must decode to 32 bytes");
        }
        let mut arr = Zeroizing::new([0_u8; 32]);
        arr.copy_from_slice(&bytes);
        Ok(Some(signing_key_from_bytes(&arr)))
    }

    /// Loads or atomically generates an Ed25519 signing key persisted under
    /// `<data_dir>/lodestone-signing.key` (`0o600` on Unix) for evidence sealing and fleet sync.
    ///
    /// Uses `O_NOFOLLOW` + open-fd `fstat` validation on read and `0o600` temp + `sync_all` +
    /// `hard_link` on creation (re-reading winner on `AlreadyExists`), eliminating TOCTOU,
    /// partial-write 0-byte keys, and multi-process startup races (`#273 #20`).
    ///
    /// # Errors
    /// Returns an error on filesystem I/O, insecure permissions, symlink detection, or malformed key bytes.
    pub fn load_or_create_signing_key(&self) -> Result<SigningKey> {
        let key_path = self.config.signing_key_path();
        if let Some(existing) = Self::read_existing_signing_key(&key_path)? {
            return Ok(existing);
        }

        let parent = key_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let sk = generate_signing_key();
        let sk_bytes = Zeroizing::new(sk.to_bytes());
        let hex_encoded = Zeroizing::new(hex::encode(sk_bytes.as_slice()));
        let tmp_path = parent.join(format!(
            ".lodestone-signing.{}.tmp",
            uuid::Uuid::new_v4().as_simple()
        ));

        let write_res: Result<()> = (|| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&tmp_path)
                    .with_context(|| {
                        format!(
                            "failed to create 0600 temp signing key `{}`",
                            tmp_path.display()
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
                    .open(&tmp_path)?;
                file.write_all(hex_encoded.as_bytes())?;
                file.sync_all()?;
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }

        match std::fs::hard_link(&tmp_path, &key_path) {
            Ok(()) => {
                let _ = std::fs::remove_file(&tmp_path);
                Ok(sk)
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = std::fs::remove_file(&tmp_path);
                Self::read_existing_signing_key(&key_path)?.ok_or_else(|| {
                    anyhow::anyhow!(
                        "signing key `{}` vanished concurrently during race resolution",
                        key_path.display()
                    )
                })
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp_path);
                Err(err).with_context(|| {
                    format!(
                        "failed to atomically link signing key `{}`",
                        key_path.display()
                    )
                })
            }
        }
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
        self.invalidate_snapshot_cache();
        self.record_activity("warn", "system", None, None, "Daemon paused by operator");
        self.publish_event(
            "status",
            "daemon paused by operator",
            serde_json::json!({"paused": true}),
        );
    }

    /// Resumes autonomous work scheduling.
    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
        self.invalidate_snapshot_cache();
        self.record_activity("ok", "system", None, None, "Daemon resumed by operator");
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

    fn probe_optional_adapters(registry: &BinaryRegistry) -> Vec<OptionalAdapterStatus> {
        OPTIONAL_BROWSER_BINARIES
            .iter()
            .map(|name| {
                let status = registry.optional_adapter_status(name);
                let installed = matches!(status, AdapterStatus::Ready { .. });
                let (role, note) = match *name {
                    "blood-browser" => (
                        "Optional SPA Engine".to_owned(),
                        if installed {
                            "installed — read-only SPA + offline HAR 1.2 ready".to_owned()
                        } else {
                            "optional — offline HAR 1.2 ready".to_owned()
                        },
                    ),
                    _ => (
                        "Optional Adapter".to_owned(),
                        if installed {
                            "installed".to_owned()
                        } else {
                            "optional".to_owned()
                        },
                    ),
                };
                OptionalAdapterStatus {
                    name: (*name).to_owned(),
                    role,
                    installed,
                    status,
                    note,
                }
            })
            .collect()
    }

    fn fast_doctor_fallback(&self, watchdog: WatchdogSnapshot) -> DoctorReport {
        let all_bins = Self::all_doctor_binary_names();
        let discovered =
            BinaryRegistry::discover_in_dirs(BinaryRegistry::standard_search_dirs(), &all_bins);
        let mut recon_binaries = BTreeMap::new();
        for bin in all_bins {
            recon_binaries.insert(bin.to_owned(), discovered.adapter_status(bin));
        }
        let optional_adapters = Self::probe_optional_adapters(&discovered);
        let cvd_pipeline_status = AdapterStatus::DegradedNative {
            reason: if self.config.ecosystem.bounty_studio_cli.is_file() {
                "probing Node.js >=20 & bounty-report-studio readiness in background...".to_owned()
            } else {
                "bounty-report-studio CLI not detected".to_owned()
            },
        };
        let mut tools = BTreeMap::new();
        for id in PUBLIC_SIBLING_TOOL_IDS {
            tools.insert(
                (*id).to_owned(),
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
            data_dir_writable: probe_directory_writable(&self.config.data_dir),
            recon_binaries,
            ecosystem,
            cvd_pipeline_status,
            optional_adapters,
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
        let (discovered, mut eco_report, wd_snap, cvd_pipeline_status) = tokio::join!(
            BinaryRegistry::discover_with_versions(
                BinaryRegistry::standard_search_dirs(),
                &all_bins
            ),
            ecosystem.doctor(),
            watchdog.evaluate_once(None),
            cvd.check_readiness()
        );
        sanitize_public_ecosystem_report(&mut eco_report);
        let mut recon_binaries = BTreeMap::new();
        for bin in all_bins {
            recon_binaries.insert(bin.to_owned(), discovered.adapter_status(bin));
        }
        let optional_adapters = Self::probe_optional_adapters(&discovered);
        let data_dir_writable = probe_directory_writable(&config.data_dir);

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
            optional_adapters,
            zero_auto_submission_enforced: lodestone_evidence::ZERO_AUTO_SUBMISSION_ENFORCED,
        }
    }

    /// Runs standalone host diagnostics WITHOUT opening SQLite or requiring a writable CWD or
    /// `data_dir` (`#267 #7`). Reports `data_dir_writable: false` cleanly when read-only.
    pub async fn doctor_report_standalone(config: &LodestoneConfig) -> DoctorReport {
        let ecosystem = build_configured_ecosystem_registry(config);
        let budget = config.pod_budget();
        let watchdog = Arc::new(MemoryWatchdog::new(
            budget.ram_limit_mib,
            Duration::from_millis(config.runtime.watchdog_poll_ms.max(100)),
        ));
        Self::compute_doctor_report(config.clone(), ecosystem, watchdog).await
    }

    /// Runs comprehensive host diagnostics across all 16 PD binaries + `massdns`, all 11
    /// public optional sibling security suite tools, cgroup memory watchdog, and `bounty-report-studio`.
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
    /// enabled public connectors (`BountyTargetsData` + `DiscloseIoConnector`), persisting
    /// conditional HTTP `ETag`/`Last-Modified` state across ticks and atomically cancelling work
    /// on removed/excluded assets.
    ///
    /// # Errors
    /// Returns an error if fixture loading or store swap fails.
    pub async fn sync_scopes(&self, offline_only: bool) -> Result<ScopeSyncSummary> {
        let mut summary = ScopeSyncSummary::default();
        let mut incoming_programs: Vec<ProgramRecord> = Vec::new();
        let mut fetch_state = self.feed_fetch_state.lock().clone();

        for fixture_path in &self.config.scope.local_fixture_paths {
            let connector = LocalFixtureConnector::from_file(fixture_path.clone());
            let mut local_state = FeedFetchState::default();
            if let lodestone_scope::FeedFetchResult::Updated(progs) =
                connector.fetch_programs(&mut local_state).await?
            {
                incoming_programs.extend(progs);
                summary
                    .connectors_used
                    .push(format!("local_fixture:{}", fixture_path.display()));
            }
        }

        if !offline_only && self.config.scope.enable_bounty_targets_data {
            if let Ok(connector) = BountyTargetsDataConnector::with_base_url(
                BountyTargetsDataConnector::DEFAULT_BASE_URL,
                Duration::from_secs(20),
                self.config.runtime.allow_loopback_sim,
            ) {
                match connector.fetch_programs(&mut fetch_state).await {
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

        // Wire `scope.enable_disclose_io` -> `DiscloseIoConnector` (#268 #1) enriching safe-harbor metadata.
        if !offline_only && self.config.scope.enable_disclose_io {
            if let Ok(disclose) = DiscloseIoConnector::new(
                None,
                Duration::from_secs(20),
                self.config.runtime.allow_loopback_sim,
            ) {
                match disclose.fetch_entries(&mut fetch_state).await {
                    Ok(Some(entries)) => {
                        if !incoming_programs.is_empty() {
                            if let Err(err) = DiscloseIoConnector::enrich_programs(
                                &mut incoming_programs,
                                &entries,
                            ) {
                                warn!(error = %err, "DiscloseIoConnector enrichment failed; continuing");
                            }
                        }
                        summary.connectors_used.push("disclose_io".into());
                    }
                    Ok(None) => {
                        summary.connectors_used.push("disclose_io(304)".into());
                    }
                    Err(err) => {
                        warn!(error = %err, "DiscloseIoConnector fetch failed; continuing gracefully");
                    }
                }
            }
        }
        *self.feed_fetch_state.lock() = fetch_state;
        if !offline_only {
            self.persist_feed_cache().await;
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
            for inc in rarity_prog
                .includes
                .iter()
                .filter(|r| is_network_scannable_rule(r))
                .take(16)
            {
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

        if summary.programs_synced > 0 {
            // New or updated programs may match previously-untracked Chaos archives; clear cached
            // Chaos index conditional headers so the next Chaos sync inspects `index.json` fresh.
            *self.chaos_index_headers.lock() = (None, None);
            if !offline_only {
                self.persist_feed_cache().await;
            }
        }

        self.invalidate_snapshot_cache();
        let scope_msg = format!(
            "Scope sync ({}): {} programs, {} deltas, {} cancelled",
            if summary.connectors_used.is_empty() {
                "none".to_owned()
            } else {
                summary.connectors_used.join(", ")
            },
            summary.programs_synced,
            summary.delta_events_emitted,
            summary.work_units_cancelled
        );
        self.record_activity(
            if summary.programs_synced > 0
                || summary.connectors_used.iter().any(|c| c.contains("304"))
            {
                "ok"
            } else {
                "info"
            },
            "scope",
            None,
            None,
            &scope_msg,
        );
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
        self.sync_chaos_with_config(dry_run, offline_index_fixture, &ChaosSyncConfig::default())
            .await
    }

    /// Synchronizes tracked programs against `https://chaos-data.projectdiscovery.io/index.json`
    /// (or an offline JSON index fixture) honoring [`ChaosSyncConfig`] (`program_filter`,
    /// `max_archives`, and bounded concurrency, `#383 #7`).
    ///
    /// # Errors
    /// Returns an error on network/fixture failure or SQLite write failure.
    pub async fn sync_chaos_with_config(
        &self,
        dry_run: bool,
        offline_index_fixture: Option<&Path>,
        config: &ChaosSyncConfig,
    ) -> Result<ChaosSyncReport> {
        let entries: Vec<ChaosIndexEntry> = if let Some(path) = offline_index_fixture {
            let raw = read_regular_file_utf8_bounded(
                path,
                MAX_CHAOS_FIXTURE_BYTES,
                "chaos index fixture",
            )?;
            serde_json::from_str(&raw)?
        } else {
            if !self.config.scope.enable_chaos_public {
                info!("Chaos public dataset sync skipped: scope.enable_chaos_public is false");
                return Ok(ChaosSyncReport {
                    dry_run,
                    ..ChaosSyncReport::default()
                });
            }
            let connector = ChaosPublicDatasetConnector::new(Duration::from_secs(30))
                .context("failed to build ChaosPublicDatasetConnector")?;
            return self
                .sync_chaos_with_connector_and_index_fetch(&connector, dry_run, config)
                .await;
        };

        let bounty_entry_count = entries.iter().filter(|e| e.bounty).count();
        let changed_entry_count = entries.iter().filter(|e| e.change > 0).count();
        let index_entry_count = entries.len();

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
        self.record_activity(
            "info",
            "chaos",
            config.program_filter.as_deref(),
            None,
            format!(
                "Chaos index inspected ({index_entry_count} entries, {bounty_entry_count} bounty, {changed_entry_count} changed)"
            ),
        );
        Ok(report)
    }

    /// Fetches `index.json` via `connector` and runs either a dry-run inspection or a full/bounded
    /// Chaos sync, enforcing strict conditional-cache hygiene (`#423 P1`, `#430 #1`):
    /// - Never sends `If-None-Match` / `If-Modified-Since` and never persists `chaos_etag` /
    ///   `chaos_last_modified` on `--dry-run`, `--program <ID>`, or explicit zero-archive runs.
    /// - Only persists `chaos_etag` / `chaos_last_modified` after an unfiltered, non-dry-run pass
    ///   completes without hitting `config.max_archives` (`!hit_archive_limit`) and with zero
    ///   archive safety/network failures (`archives_rejected_safety == 0`).
    ///
    /// # Errors
    /// Returns an error on network/ZIP validation failure or SQLite write failure.
    pub async fn sync_chaos_with_connector_and_index_fetch(
        &self,
        connector: &ChaosPublicDatasetConnector,
        dry_run: bool,
        config: &ChaosSyncConfig,
    ) -> Result<ChaosSyncReport> {
        let has_program_filter = config
            .program_filter
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let allow_conditional_cache =
            !dry_run && !has_program_filter && config.max_archives != Some(0);
        let (prev_etag, prev_lm) = if allow_conditional_cache {
            self.chaos_index_headers.lock().clone()
        } else {
            (None, None)
        };

        let (entries, fetched_etag, fetched_lm) = match connector
            .fetch_index(prev_etag.as_deref(), prev_lm.as_deref())
            .await?
        {
            lodestone_scope::ChaosIndexFetch::NotModified => {
                self.record_activity(
                    "ok",
                    "chaos",
                    config.program_filter.as_deref(),
                    None,
                    "Chaos index unchanged (HTTP 304 Not Modified)",
                );
                return Ok(ChaosSyncReport {
                    dry_run,
                    ..ChaosSyncReport::default()
                });
            }
            lodestone_scope::ChaosIndexFetch::Updated {
                entries,
                etag,
                last_modified,
            } => (entries, etag, last_modified),
        };

        let bounty_entry_count = entries.iter().filter(|e| e.bounty).count();
        let changed_entry_count = entries.iter().filter(|e| e.change > 0).count();
        let index_entry_count = entries.len();

        if dry_run {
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
            self.record_activity(
                "info",
                "chaos",
                config.program_filter.as_deref(),
                None,
                format!(
                    "Chaos index inspected ({index_entry_count} entries, {bounty_entry_count} bounty, {changed_entry_count} changed)"
                ),
            );
            return Ok(report);
        }

        let report = self
            .sync_chaos_with_connector_and_config(connector, &entries, config)
            .await?;

        let hit_archive_limit = match config.max_archives {
            None => false,
            Some(0) => true,
            Some(cap) => {
                usize::try_from(
                    report
                        .stats
                        .archives_streamed
                        .saturating_add(report.stats.archives_rejected_safety),
                )
                .unwrap_or(usize::MAX)
                    >= cap
            }
        };
        if allow_conditional_cache
            && !hit_archive_limit
            && report.stats.archives_rejected_safety == 0
            && (fetched_etag.is_some() || fetched_lm.is_some())
        {
            *self.chaos_index_headers.lock() = (fetched_etag, fetched_lm);
            self.persist_feed_cache().await;
        }
        Ok(report)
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
        self.sync_chaos_with_connector_and_config(connector, entries, &ChaosSyncConfig::default())
            .await
    }

    /// Streams tracked Chaos `.zip` archives using an explicit [`ChaosPublicDatasetConnector`]
    /// and [`ChaosSyncConfig`], compiling global concrete exclusions ONCE via [`SharedExclusions`]
    /// (`#383 #1`, `#383 #7`).
    ///
    /// # Errors
    /// Returns an error on network/ZIP validation failure or SQLite write failure.
    pub async fn sync_chaos_with_connector_and_config(
        &self,
        connector: &ChaosPublicDatasetConnector,
        entries: &[ChaosIndexEntry],
        config: &ChaosSyncConfig,
    ) -> Result<ChaosSyncReport> {
        let bounty_entry_count = entries.iter().filter(|e| e.bounty).count();
        let changed_entry_count = entries.iter().filter(|e| e.change > 0).count();
        let index_entry_count = entries.len();

        let programs = self.store.list_programs().await?;
        let (shared_excludes, _) = self.load_shared_exclusions().await?;
        let filter_norm = config
            .program_filter
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let mut ast_map: BTreeMap<String, (ProgramRecord, CompiledScopeAst)> = BTreeMap::new();
        for p in &programs {
            if let Some(ref f) = filter_norm {
                let pid_lc = p.program_id.to_ascii_lowercase();
                let slug_lc = pid_lc.split_once(':').map_or(pid_lc.as_str(), |(_, s)| s);
                if pid_lc != *f && slug_lc != *f {
                    continue;
                }
            }
            let ast = CompiledScopeAst::from_program_with_shared_exclusions(
                p,
                Arc::clone(&shared_excludes),
            )
            .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim);
            ast_map.insert(p.program_id.clone(), (p.clone(), ast));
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
                .sync_tracked_programs_with_config(
                    entries,
                    &tracked,
                    &mut watermarks,
                    self.config.pod_budget(),
                    now,
                    config,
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

        // Bulk upsert discovered shard-owned assets honoring `PodBudget::max_assets_per_program` (#275 #6).
        let max_per_program = usize::try_from(self.config.pod_budget().max_assets_per_program)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut per_prog_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut bulk_assets: Vec<AssetRecord> = Vec::new();
        for ev in &events {
            if matches!(ev.kind, DeltaEventKind::SubdomainNewlyResolved)
                && self
                    .config
                    .shard
                    .owns_asset(&ev.program_id, &ev.canonical_key)
            {
                let count = per_prog_counts.entry(ev.program_id.clone()).or_insert(0);
                if *count >= max_per_program {
                    continue;
                }
                *count += 1;
                bulk_assets.push(AssetRecord {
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
                });
            }
        }
        for chunk in bulk_assets.chunks(1_000) {
            self.store.upsert_assets(chunk.to_vec()).await?;
        }
        self.invalidate_snapshot_cache();

        let report = ChaosSyncReport {
            stats,
            delta_events_emitted: events.len(),
            dry_run: false,
            index_entry_count,
            bounty_entry_count,
            changed_entry_count,
        };
        self.record_activity(
            "ok",
            "chaos",
            config.program_filter.as_deref(),
            None,
            format!(
                "Chaos sync streamed {} archive(s): {} new subdomains, {} OOS dropped",
                report.stats.archives_streamed,
                report.stats.new_subdomains_emitted,
                report.stats.out_of_scope_dropped
            ),
        );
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
        let (shared_excludes, _) = self.load_shared_exclusions().await?;
        let mut ast_by_id: BTreeMap<String, CompiledScopeAst> = BTreeMap::new();
        for p in &programs {
            if let Some(filter) = handle_filter {
                let want = format!("hackerone:{}", filter.to_ascii_lowercase());
                if p.program_id != want {
                    continue;
                }
            }
            let ast = CompiledScopeAst::from_program_with_shared_exclusions(
                p,
                Arc::clone(&shared_excludes),
            )
            .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim);
            ast_by_id.insert(p.program_id.clone(), ast);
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
        self.invalidate_snapshot_cache();
        self.record_activity(
            "ok",
            "chaos",
            handle_filter,
            None,
            format!(
                "Boresight seed complete: {} programs, {} hashes stored, {} dropped",
                out.programs_seeded, out.subdomains_hashed, out.lines_dropped
            ),
        );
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
    /// (`E[steps]`, `P(reach)`, `VoS`), and bounded top-K `CollisionAvoidanceEngine` verdicts.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn rank_targets_enriched(&self, limit: usize) -> Result<Vec<RankedTargetRow>> {
        let programs = self.store.list_programs().await?;
        let deltas_all = self.store.list_delta_events(None, 2_048).await?;
        let mut deltas_by_prog: BTreeMap<String, Vec<DeltaEvent>> = BTreeMap::new();
        for d in deltas_all {
            let entry = deltas_by_prog.entry(d.program_id.clone()).or_default();
            if entry.len() < 64 {
                entry.push(d);
            }
        }
        let active_pids: Vec<String> = programs
            .iter()
            .filter(|p| p.active)
            .map(|p| p.program_id.clone())
            .collect();
        let assets_by_prog = self.load_assets_by_program(&active_pids, 128).await?;
        Ok(self.rank_targets_enriched_from_data(
            &programs,
            &deltas_by_prog,
            &assets_by_prog,
            now_unix_secs(),
            limit,
        ))
    }

    async fn load_assets_by_program(
        &self,
        program_ids: &[String],
        per_program_limit: usize,
    ) -> Result<BTreeMap<String, Vec<AssetRecord>>> {
        let total_limit = program_ids
            .len()
            .saturating_mul(per_program_limit)
            .clamp(per_program_limit, 4_096);
        self.store
            .list_assets_for_programs_bounded(program_ids, true, per_program_limit, total_limit)
            .await
            .map_err(anyhow::Error::from)
    }

    async fn load_hypotheses_bulk(
        &self,
        _programs: &[ProgramRecord],
        limit: usize,
    ) -> Result<Vec<Hypothesis>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut out = self.store.list_all_hypotheses_bounded(None, limit).await?;
        let redactor = SecretRedactor::new();
        for h in &mut out {
            h.target = redactor.redact_str(&h.target).0;
        }
        Ok(out)
    }

    /// Prioritizes programs deterministically by active steering overrides, persisted findings,
    /// cash bounty availability, expected payout / EV, and active status (`#383 #12`, `#384 #2`).
    fn prioritize_programs<'a>(
        &self,
        programs: &'a [ProgramRecord],
        steering_map: &BTreeMap<String, crate::control_plane::ProgramSteeringState>,
        findings_by_prog: Option<&BTreeMap<String, Vec<Finding>>>,
        top_ev_by_prog: Option<&BTreeMap<String, f64>>,
    ) -> Vec<&'a ProgramRecord> {
        let mut scored: Vec<(ProgramPriorityKey, &ProgramRecord)> = programs
            .iter()
            .map(|p| {
                let st = steering_map.get(&p.program_id);
                let has_steering = st.is_some_and(|s| {
                    s.paused
                        || s.emergency_halted
                        || s.pin_fast_lane
                        || (s.priority_multiplier - 1.0).abs() > 1e-6
                        || s.rps_cap_override.is_some()
                        || !s.muted_assets.is_empty()
                        || s.focus_mode != ProgramFocusMode::All
                });
                let finding_count = findings_by_prog
                    .and_then(|m| m.get(&p.program_id))
                    .map_or(0, Vec::len);
                let ev_hint = top_ev_by_prog
                    .and_then(|m| m.get(&p.program_id))
                    .copied()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| {
                        let metrics = program_to_metrics(p, p.includes.len().max(1) as u32);
                        self.scorer.compute_expected_payout_usd(&metrics)
                    });
                let boost = st.map_or(1.0, |s| sanitize_boost(s.priority_multiplier));
                let weighted_ev = if ev_hint.is_finite() {
                    ev_hint * boost
                } else {
                    0.0
                };
                (
                    ProgramPriorityKey {
                        has_steering,
                        finding_count,
                        offers_bounty: p.offers_bounty,
                        weighted_ev,
                        active: p.active,
                    },
                    p,
                )
            })
            .collect();
        scored.sort_by(|(ka, pa), (kb, pb)| {
            kb.has_steering
                .cmp(&ka.has_steering)
                .then_with(|| kb.finding_count.cmp(&ka.finding_count))
                .then_with(|| kb.offers_bounty.cmp(&ka.offers_bounty))
                .then_with(|| kb.weighted_ev.total_cmp(&ka.weighted_ev))
                .then_with(|| kb.active.cmp(&ka.active))
                .then_with(|| pa.program_id.cmp(&pb.program_id))
        });
        scored.into_iter().map(|(_, p)| p).collect()
    }

    fn rank_targets_enriched_from_data(
        &self,
        programs: &[ProgramRecord],
        deltas_by_prog: &BTreeMap<String, Vec<DeltaEvent>>,
        assets_by_prog: &BTreeMap<String, Vec<AssetRecord>>,
        now: i64,
        limit: usize,
    ) -> Vec<RankedTargetRow> {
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
        struct PreScheduleMeta {
            breakdown: ValuationBreakdown,
            whittle_urgency: f64,
            recommended_cwes: Vec<String>,
            rarity: lodestone_valuation::RarityAssessment,
            obs: AssetObservables,
            boost_mult: f64,
        }
        let mut meta: Vec<Option<PreScheduleMeta>> = Vec::new();
        let empty_deltas: Vec<DeltaEvent> = Vec::new();

        // Prioritized slice keeps 1,500+ program ranking and snapshots well under 80 ms (#384 #2).
        let candidate_programs: Vec<&ProgramRecord> = if programs.len() > MAX_SNAPSHOT_PROGRAM_ROWS
        {
            self.prioritize_programs(programs, &steering_snapshot, None, None)
                .into_iter()
                .filter(|p| p.active)
                .take(MAX_SNAPSHOT_PROGRAM_ROWS)
                .collect()
        } else {
            programs.iter().filter(|p| p.active).collect()
        };

        // Hoist engine locks once outside the candidate scoring loop and memoize stack CWE
        // recommendations per (program_id, technologies) to avoid 2,000 redundant lookups (#275 #2).
        let mut cwe_cache: BTreeMap<(&str, Vec<String>), Vec<String>> = BTreeMap::new();
        {
            let whittle_guard = self.whittle.lock();
            let transfer_guard = self.transfer.lock();
            let rarity_guard = self.rarity.lock();
            let mut bandit_guard = self.bandit.lock();

            for prog in candidate_programs {
                let steer = steering_snapshot
                    .get(&prog.program_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        crate::control_plane::ProgramSteeringState::new(&prog.program_id)
                    });
                if steer.is_stopped() {
                    continue;
                }
                let policy_max_rps = prog.policy.max_rps.max(0.05);
                let effective_rps = steer
                    .rps_cap_override
                    .map_or(policy_max_rps, |ov| ov.clamp(0.05, policy_max_rps));
                rps_caps.insert(prog.program_id.clone(), effective_rps);

                let deltas = deltas_by_prog
                    .get(&prog.program_id)
                    .unwrap_or(&empty_deltas);
                let has_fresh_delta = deltas
                    .iter()
                    .any(|d| now.saturating_sub(d.detected_at_unix) <= 7 * 86_400);
                if steer.focus_mode == ProgramFocusMode::FreshDeltasOnly && !has_fresh_delta {
                    continue;
                }

                let assets = assets_by_prog
                    .get(&prog.program_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let metrics =
                    program_to_metrics(prog, assets.len().max(prog.includes.len()) as u32);

                let targets: Vec<&str> = if assets.is_empty() {
                    prog.includes
                        .iter()
                        .filter(|r| is_network_scannable_rule(r))
                        .take(16)
                        .map(|r| r.canonical.as_str())
                        .collect()
                } else {
                    assets
                        .iter()
                        .filter(|a| is_network_scannable_target(&a.canonical_value))
                        .take(32)
                        .map(|a| a.canonical_value.as_str())
                        .collect()
                };

                let boost_mult = sanitize_boost(steer.priority_multiplier);
                let has_muted = !steer.muted_assets.is_empty();

                for target in targets {
                    if !self.config.shard.owns_asset(&prog.program_id, target) {
                        continue;
                    }
                    if has_muted
                        && (steer.muted_assets.contains(target)
                            || steer.muted_assets.contains(&target.to_ascii_lowercase()))
                    {
                        continue;
                    }
                    if steer.focus_mode == ProgramFocusMode::CredentialedOnly
                        && sessions_snapshot.available_role_count(
                            &prog.program_id,
                            Some(target),
                            now,
                        ) == 0
                    {
                        continue;
                    }

                    let obs = observables_from_target(target);
                    let stage = Stage::TargetedDetection;
                    let bucket = infer_asset_kind_bucket(target);
                    let class_key = WhittleArmClassKey::from_bucket(&prog.program_id, bucket);
                    let whittle_eval =
                        whittle_guard.evaluate(&class_key, target, now, obs.hours_since_last_scan);
                    let mut breakdown = self.scorer.score_with_whittle_urgency(
                        &metrics,
                        &obs,
                        deltas,
                        stage,
                        now,
                        whittle_eval.urgency_multiplier,
                    );

                    let recs = if let Some(cached) =
                        cwe_cache.get(&(prog.program_id.as_str(), obs.technologies.clone()))
                    {
                        cached.clone()
                    } else {
                        let computed: Vec<String> = transfer_guard
                            .recommend_cwe_priors(&prog.program_id, None, &obs.technologies, 3)
                            .into_iter()
                            .map(|r| r.cwe_id)
                            .collect();
                        cwe_cache.insert(
                            (prog.program_id.as_str(), obs.technologies.clone()),
                            computed.clone(),
                        );
                        computed
                    };

                    let rarity_profile = RarityFeatureProfile::from_observables(
                        &asset_kind_from_target(target),
                        &obs,
                        &metrics,
                        None,
                        Some(target),
                        None,
                        recs.clone(),
                        0,
                    );
                    let rarity = rarity_guard.assess(&rarity_profile);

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

                    let phi =
                        build_context_vector(&breakdown, &metrics, &obs, stage, 0.0, 1.0, false);
                    let arm = BanditArmKey::new(&prog.program_id, stage);
                    let quote = bandit_guard.quote(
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

                    let job_id = format!("{}|{target}", prog.program_id);
                    meta.push(Some(PreScheduleMeta {
                        breakdown: breakdown.clone(),
                        whittle_urgency: whittle_eval.urgency_multiplier,
                        recommended_cwes: recs,
                        rarity,
                        obs,
                        boost_mult,
                    }));
                    candidates.push(
                        CandidateJob {
                            job_id,
                            program_id: prog.program_id.clone(),
                            asset_id: target.to_owned(),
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
        }

        // Schedule FIRST, then run bounded top-K collision assessment + ValuePerStepPlanner ONLY
        // on the <= limit (<= 64) admitted rows instead of 2,000 full corpus scans (#275 #2)!
        let batch = self
            .scheduler
            .lock()
            .schedule(&caps, &rps_caps, &candidates);
        let top_k = limit.max(1);
        let mut ranked = Vec::with_capacity(top_k.min(batch.admitted.len()));
        let collision_guard = self.collision.lock();
        for item in batch.admitted.into_iter().take(top_k) {
            if let Some(cand) = candidates.get(item.candidate_index) {
                if let Some(m) = meta.get_mut(item.candidate_index).and_then(Option::take) {
                    let coll_cand = CollisionCandidate {
                        candidate_id: item.job_id.clone(),
                        program_id: cand.program_id.clone(),
                        target_url: cand.asset_id.clone(),
                        component: m
                            .obs
                            .technologies
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "web".to_owned()),
                        cwe_id: m.recommended_cwes.first().cloned(),
                        cve_id: None,
                        rule_id: String::new(),
                        title: format!("Target {}", cand.asset_id),
                        severity: FindingSeverity::Medium,
                        root_cause_tokens: m.obs.technologies.clone(),
                        latent_vec_64: None,
                        graph_node_id: None,
                    };
                    let coll_assess = collision_guard.assess_collision(&coll_cand);
                    let v_net =
                        net_payout_from_breakdown(&m.breakdown, &m.rarity, m.whittle_urgency)
                            * m.boost_mult;
                    let best_action = if m.obs.has_auth_or_sso {
                        ProbeAction::AuthzDiffCheck
                    } else if m.obs.has_api_or_graphql {
                        ProbeAction::GraphqlBoundaryCheck
                    } else {
                        ProbeAction::ArtifactDiff
                    };
                    let step_cand = StepCandidate {
                        target_id: cand.asset_id.clone(),
                        hypothesis_id: format!(
                            "plan_{}",
                            &blake3_hex(cand.asset_id.as_bytes())[..12]
                        ),
                        candidate_action: best_action,
                        current_log_odds: 0.0,
                        expected_info_gain_delta_l: default_action_info_gain(best_action),
                        step_cost: default_action_step_cost(best_action),
                        expected_net_payout_usd: v_net,
                        collision_prob: coll_assess.collision_prob,
                        rarity_multiplier: m.rarity.rarity_multiplier,
                        is_current_target: false,
                    };
                    let step_eval = self.step_planner.evaluate_candidate(&step_cand, 8, None);

                    ranked.push(RankedTargetRow {
                        entry: RankedTargetEntry {
                            program_id: cand.program_id.clone(),
                            asset_id: cand.asset_id.clone(),
                            stage: cand.stage,
                            breakdown: m.breakdown,
                            bandit_utility_per_pod_sec: cand.utility_per_pod_sec,
                            whittle_urgency: m.whittle_urgency,
                            allocation_slice: item.slice,
                            recommended_cwes: m.recommended_cwes,
                        },
                        rarity: m.rarity,
                        expected_steps: step_eval.expected_remaining_steps,
                        reachability_prob: step_eval.reachability_prob,
                        value_per_step_usd: step_eval.value_per_step_usd,
                        collision_verdict: coll_assess.verdict,
                        collision_prob: coll_assess.collision_prob,
                    });
                }
            }
        }
        ranked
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
        let scope_ast = self
            .compile_program_ast_with_shared_exclusions(&program)
            .await?;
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

        if report.targets_dispatched > 0 {
            self.invalidate_snapshot_cache();
        }
        report.elapsed_ms = start.elapsed().as_millis() as u64;
        self.record_activity(
            if report.targets_dispatched > 0 {
                "ok"
            } else {
                "info"
            },
            "oracle",
            Some(&diff.program_id),
            Some(&diff.origin),
            format!(
                "CausalDeltaRouter dispatched {} fast-lane mission(s) ({} denied scope) in {}ms",
                report.targets_dispatched, report.denied_scope, report.elapsed_ms
            ),
        );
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

    /// Executes a single autonomous scheduling, STADS stopping, active ProjectDiscovery stage
    /// dispatch (when explicitly enabled via `runtime.enable_active_scanners`), and Tier-1 AI cycle.
    ///
    /// # Errors
    /// Returns an error if SQLite operations fail.
    pub async fn run_single_cycle(&self) -> Result<CycleSummary> {
        let now = now_unix_secs();
        let reclaimed = self.store.reclaim_expired_leases_at(now).await?;
        let wd = self.watchdog.evaluate_once(Some(&self.store)).await;
        self.note_watchdog_pressure(wd.pressure);
        if reclaimed.requeued > 0
            || reclaimed.dead_lettered > 0
            || wd.preempted_work_id.is_some()
            || wd.wal_truncated
        {
            self.invalidate_snapshot_cache();
        }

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

        // #383 #13: When the work queue is completely empty while active shard-owned programs
        // exist (e.g. immediately after `scope sync` / `chaos sync`), auto-seed bounded initial
        // `Stage::PassiveRecon` work units from the top-ranked network-scannable targets so
        // `lodestone run --cycles 1` executes real work right away.
        if self.store.list_work_units(None, None, 1).await?.is_empty() {
            let seed_limit = max_batch.clamp(1, 16);
            let ranked = self.rank_targets_enriched(seed_limit).await?;
            if !ranked.is_empty() {
                let mut seeded_units = Vec::with_capacity(ranked.len());
                for row in &ranked {
                    if !is_network_scannable_target(&row.entry.asset_id) {
                        continue;
                    }
                    let work_id = format!(
                        "seed_{}",
                        &blake3_hex(
                            format!("{}:{}:{now}", row.entry.program_id, row.entry.asset_id)
                                .as_bytes()
                        )[..18]
                    );
                    seeded_units.push(WorkUnit {
                        work_id,
                        program_id: row.entry.program_id.clone(),
                        asset_id: row.entry.asset_id.clone(),
                        stage: Stage::PassiveRecon,
                        priority_score: row.entry.breakdown.ev_per_pod_sec.max(1.0),
                        status: WorkUnitStatus::Queued,
                        attempt_count: 0,
                        max_attempts: 3,
                        leased_by: None,
                        lease_expires_at: None,
                        resume_at_unix: None,
                        checkpoint_json: Some(r#"{"auto_seeded":true}"#.to_owned()),
                        created_at_unix: now,
                        updated_at_unix: now,
                    });
                }
                if !seeded_units.is_empty() {
                    let count = self.store.enqueue_work_units(seeded_units).await?;
                    if count > 0 {
                        self.record_activity(
                            "info",
                            "stage",
                            None,
                            None,
                            format!(
                                "Seeded {count} initial passive inventory target(s) from top-ranked shard programs"
                            ),
                        );
                    }
                }
            }
        }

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
                self.invalidate_snapshot_cache();
                continue;
            }

            // Fail-CLOSED BehavioralGatekeeper & CompiledScopeAst enforcement (#273 #4):
            // NEVER execute or complete a WorkUnit when its owning program is missing or has empty scope.
            let loaded_program = self.store.get_program(&unit.program_id).await?;
            let Some(program) = loaded_program else {
                let empty_ast = CompiledScopeAst::from_programs(&[])
                    .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim);
                let (action_kind, scope_action) = gatekeeper_action_for_stage(unit.stage);
                let proposal = GatekeeperProposal {
                    target: scope_candidate_from_str(&unit.asset_id),
                    program_id: unit.program_id.clone(),
                    asset_canonical: unit.asset_id.clone(),
                    action_kind,
                    scope_action,
                    automation_policy: AutomationPolicy::ManualOnly,
                    prohibited_classes: Vec::new(),
                    action_class_tag: None,
                    scope_distance: 0,
                    hypothesis_id: None,
                    action_hash: blake3_prefix_u64(
                        format!(
                            "missing_prog:{}:{}:{:?}",
                            unit.program_id, unit.asset_id, unit.stage
                        )
                        .as_bytes(),
                    ),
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
                let (verdict, _receipt) =
                    self.try_evaluate_gatekeeper_proposal(&proposal, &empty_ast)?;
                let _ = self
                    .store
                    .finish_work_unit_fenced(
                        &unit.work_id,
                        &worker_id,
                        Some(unit.attempt_count),
                        WorkUnitStatus::CancelledScopeRevoked,
                        None,
                        Some(
                            serde_json::json!({
                                "reason": "program_missing_fail_closed",
                                "gatekeeper_verdict": verdict
                            })
                            .to_string(),
                        ),
                    )
                    .await;
                self.invalidate_snapshot_cache();
                continue;
            };

            let ast = self
                .compile_program_ast_with_shared_exclusions(&program)
                .await?;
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
                fides_label: FidesLabel::trusted_policy(format!("work_unit:{}", unit.work_id), now),
                sink_kind: SinkKind::HttpProbeTarget,
                estimated_cost_usd: 0.0,
                current_hypothesis_steps: 0,
                program_window_steps: 0,
                program_spend_usd: 0.0,
                tarpit_blocked: false,
                shard_config: self.config.shard,
                now_unix: now,
            };
            let (verdict, _receipt) = self.try_evaluate_gatekeeper_proposal(&proposal, &ast)?;
            if !verdict.is_allowed() {
                let (terminal_status, resume_at) = match &verdict {
                    GatekeeperVerdict::DenyFailClosed {
                        reason: DerailmentReason::ScopeDenied | DerailmentReason::HardBlockedInfra,
                    } => (WorkUnitStatus::CancelledScopeRevoked, None),
                    GatekeeperVerdict::DenyFailClosed {
                        reason:
                            DerailmentReason::ZeroAutoSubmissionTripwire
                            | DerailmentReason::ProhibitedClass
                            | DerailmentReason::AutomationPolicyViolation,
                    } => (WorkUnitStatus::FailedPermanent, None),
                    GatekeeperVerdict::Throttle {
                        retry_after_secs, ..
                    } => {
                        let clamped_retry =
                            i64::try_from((*retry_after_secs).max(10)).unwrap_or(i64::MAX);
                        (
                            WorkUnitStatus::PausedBackoff,
                            Some(now.saturating_add(clamped_retry)),
                        )
                    }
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
                self.invalidate_snapshot_cache();
                continue;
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
                self.record_activity(
                    "info",
                    "oracle",
                    Some(&unit.program_id),
                    Some(&unit.asset_id),
                    format!(
                        "STADS optimal-stopped {} on {}",
                        stage_human_label(unit.stage),
                        unit.asset_id
                    ),
                );
                self.store
                    .complete_work_unit_fenced(
                        &unit.work_id,
                        &worker_id,
                        Some(unit.attempt_count),
                        Some(r#"{"stopped":"stads"}"#.into()),
                    )
                    .await?;
                self.invalidate_snapshot_cache();
                continue;
            }

            // When authorized active scanning is explicitly opted in (`enable_active_scanners`),
            // execute live ProjectDiscovery stages (`httpx`, `katana`, `naabu`, `nuclei`)
            // strictly through loopback `ScopeEgressProxy`, GCRA, and `MemoryWatchdog::register_child`.
            let mut active_stage_meta: Option<serde_json::Value> = None;
            if self.config.runtime.enable_active_scanners
                && matches!(
                    unit.stage,
                    Stage::HttpTlsFingerprint
                        | Stage::CrawlAndArtifactDiff
                        | Stage::PortInventory
                        | Stage::TargetedDetection
                )
            {
                // Preserve exact sub-1.0 float RPS down to 0.05 RPS for proxy GCRA (#320 #30).
                let policy_max_rps = program.policy.max_rps.max(0.05);
                let steer_rps = prog_steer
                    .rps_cap_override
                    .map_or(policy_max_rps, |ov| ov.clamp(0.05, policy_max_rps));
                let effective_rps = self
                    .config
                    .runtime
                    .active_max_rps
                    .min(steer_rps)
                    .min(self.config.pod_budget().pod_max_rps)
                    .max(0.05);
                match Box::pin(self.execute_active_work_unit(&unit, &program, &ast, effective_rps))
                    .await
                {
                    Ok(active_report) => {
                        active_stage_meta = serde_json::to_value(&active_report).ok();
                    }
                    Err(err) => {
                        // NEVER mark failed/cancelled/preempted active work units Completed (#320 #10)!
                        let scrubbed_detail = SecretRedactor::new().scrub(&err.to_string());
                        let lower_err = scrubbed_detail.to_ascii_lowercase();
                        let post_steer_stopped = self
                            .steering
                            .lock()
                            .program_state(&unit.program_id)
                            .is_stopped();
                        let was_preempted = self.cancel.is_cancelled()
                            || post_steer_stopped
                            || lower_err.contains("cancel")
                            || lower_err.contains("preempt");
                        self.record_activity(
                            if was_preempted { "warn" } else { "err" },
                            "stage",
                            Some(&unit.program_id),
                            Some(&unit.asset_id),
                            format!(
                                "{} {} on {}: {}",
                                stage_human_label(unit.stage),
                                if was_preempted { "preempted" } else { "failed" },
                                unit.asset_id,
                                scrubbed_detail
                            ),
                        );
                        warn!(
                            work_id = %unit.work_id,
                            stage = ?unit.stage,
                            preempted = was_preempted,
                            error = %scrubbed_detail,
                            "active ProjectDiscovery stage failed or was preempted; requeuing/backing off without marking Completed"
                        );
                        let checkpoint = serde_json::json!({
                            "active_stage_status": if was_preempted { "preempted" } else { "failed_backoff" },
                            "detail": scrubbed_detail,
                        })
                        .to_string();
                        if was_preempted {
                            let _ = self
                                .store
                                .preempt_work_unit(&unit.work_id, now + 30, Some(checkpoint))
                                .await;
                        } else {
                            let _ = self
                                .store
                                .finish_work_unit_fenced(
                                    &unit.work_id,
                                    &worker_id,
                                    Some(unit.attempt_count),
                                    WorkUnitStatus::PausedBackoff,
                                    Some(now + 60),
                                    Some(checkpoint),
                                )
                                .await;
                        }
                        self.invalidate_snapshot_cache();
                        continue;
                    }
                }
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
            self.observe_target_rarity(
                &program,
                &unit.asset_id,
                program.includes.len().max(1) as u32,
            );

            let was_active = active_stage_meta.is_some();
            let checkpoint_payload = match active_stage_meta {
                Some(meta) => serde_json::json!({
                    "completed_at": completed_at,
                    "active_stage": meta,
                }),
                None => serde_json::json!({ "completed_at": completed_at }),
            };
            self.store
                .complete_work_unit_fenced(
                    &unit.work_id,
                    &worker_id,
                    Some(unit.attempt_count),
                    Some(checkpoint_payload.to_string()),
                )
                .await?;
            if !was_active {
                self.record_activity(
                    "ok",
                    "stage",
                    Some(&unit.program_id),
                    Some(&unit.asset_id),
                    format!(
                        "Completed {} on {}",
                        stage_human_label(unit.stage),
                        unit.asset_id
                    ),
                );
            }
            summary.work_units_processed += 1;
        }

        self.invalidate_snapshot_cache();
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

    /// Executes an authorized active ProjectDiscovery stage (`HttpProbeStage`, `WebCrawlStage`,
    /// `PortDiscoveryStage`, or `ActiveTemplateScanStage`) strictly behind `enable_active_scanners`,
    /// `CompiledScopeAst` (`ScopeAction::ActiveSafe`), loopback `ScopeEgressProxy`, GCRA rate limits,
    /// `PodBudget::serialize_heavy_stages`, and `MemoryWatchdog::register_child` (`#292`, `#268 #11`).
    ///
    /// # Errors
    /// Fails closed if `enable_active_scanners == false`, program policy disallows active scans,
    /// `BehavioralGatekeeper` denies the active probe, proxy startup fails, or stage execution fails.
    pub async fn execute_active_work_unit(
        &self,
        unit: &WorkUnit,
        program: &ProgramRecord,
        ast: &CompiledScopeAst,
        effective_rps: f64,
    ) -> Result<ActiveStageExecutionReport> {
        if !self.config.runtime.enable_active_scanners {
            bail!("active scanners are disabled (set runtime.enable_active_scanners = true or pass --authorized-active)");
        }
        if matches!(
            program.policy.automation_mode,
            AutomationPolicy::PassiveOnly | AutomationPolicy::ManualOnly
        ) {
            bail!(
                "program `{}` automation_mode {:?} prohibits active stages",
                program.program_id,
                program.policy.automation_mode
            );
        }

        let budget = self.config.pod_budget();
        // Fail closed BEFORE spawning proxy or nuclei if templates & tags are both empty or
        // tags intersect prohibited classes (`dos`/`intrusive`/`fuzz`/`bruteforce`) (#320 #2).
        let nuclei_templates: Vec<PathBuf> = if unit.stage == Stage::TargetedDetection {
            let templates: Vec<PathBuf> = self
                .config
                .runtime
                .active_scan_templates
                .iter()
                .take(budget.max_nuclei_templates_per_batch.max(1))
                .cloned()
                .collect();
            validate_active_scan_policy_inputs(&templates, &self.config.runtime.active_scan_tags)?;
            templates
        } else {
            Vec::new()
        };

        // Compile ONE shared Arc<CompiledScopeAst> merging global exclusions from ALL stored
        // programs (active + inactive) and also honor any stricter caller-provided `ast` (#320 #8, #322 #4).
        let (global_ast, merged_program) =
            self.compile_global_scope_ast_for_program(program).await?;
        let target_cand = scope_candidate_from_str(&unit.asset_id);
        if !ast
            .evaluate(&target_cand, ScopeAction::ActiveSafe)
            .is_allowed()
        {
            bail!(
                "caller scope AST denied active stage {:?} for `{}`",
                unit.stage,
                unit.asset_id
            );
        }
        let shared_ast = Arc::new(global_ast);

        let now = now_unix_secs();
        let active_proposal = GatekeeperProposal {
            target: target_cand,
            program_id: program.program_id.clone(),
            asset_canonical: unit.asset_id.clone(),
            action_kind: GatekeeperActionKind::HttpTelemetry,
            scope_action: ScopeAction::ActiveSafe,
            automation_policy: program.policy.automation_mode,
            prohibited_classes: program.policy.prohibited_classes.clone(),
            action_class_tag: Some(format!("active_stage:{:?}", unit.stage)),
            scope_distance: 0,
            hypothesis_id: None,
            action_hash: blake3_prefix_u64(
                format!(
                    "active:{}:{}:{:?}:{now}",
                    unit.work_id, unit.asset_id, unit.stage
                )
                .as_bytes(),
            ),
            fides_label: FidesLabel::trusted_policy(
                format!("active_work_unit:{}", unit.work_id),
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
        let (verdict, receipt) =
            self.try_evaluate_gatekeeper_proposal(&active_proposal, shared_ast.as_ref())?;
        if !verdict.is_allowed() {
            bail!(
                "BehavioralGatekeeper denied active stage {:?} for `{}`: {verdict:?}",
                unit.stage,
                unit.asset_id
            );
        }

        let is_heavy = matches!(
            unit.stage,
            Stage::CrawlAndArtifactDiff | Stage::PortInventory | Stage::TargetedDetection
        );
        let _heavy_permit = if is_heavy {
            Some(
                self.heavy_stage_semaphore
                    .clone()
                    .acquire_owned()
                    .await
                    .context("heavy stage semaphore closed")?,
            )
        } else {
            None
        };

        let child_cancel = self.cancel.child_token();
        let _watchdog_guard = WatchdogChildGuard::register(
            self.watchdog.clone(),
            ActiveChildHandle {
                work_id: unit.work_id.clone(),
                program_id: program.program_id.clone(),
                priority_score: unit.priority_score,
                is_heavy,
                checkpoint_json: unit.checkpoint_json.clone(),
                cancel: child_cancel.clone(),
            },
        );

        // Enforce exact sub-1.0 float RPS inside the loopback ScopeEgressProxy GCRA limiter (#320 #30).
        let exact_rps = if effective_rps.is_finite() && effective_rps > 0.0 {
            effective_rps
                .min(program.policy.max_rps.max(0.05))
                .min(budget.pod_max_rps.max(0.05))
                .max(0.05)
        } else {
            0.05
        };
        self.egress.gcra.set_program_quota(
            &program.program_id,
            GcraQuota::new(exact_rps, (exact_rps.ceil() as u32).max(1)),
        );

        let proxy_cancel = child_cancel.child_token();
        let _proxy_cancel_guard = ProxyCancelGuard(proxy_cancel.clone());
        let mut effective_policy = program.policy.clone();
        effective_policy.max_rps = exact_rps;
        let proxy_cfg = ProxyConfig {
            program_id: program.program_id.clone(),
            action: ScopeAction::ActiveSafe,
            policy: effective_policy.clone(),
            scope: shared_ast.clone(),
            rate_controller: self.egress.clone(),
            dns_resolver: self.dns_resolver.clone(),
            allow_loopback_sim: self.config.runtime.allow_loopback_sim,
        };
        let proxy_opts =
            ProxyRuntimeOptions::default().with_programs(std::slice::from_ref(&merged_program));
        let proxy =
            ScopeEgressProxy::start_with_options(proxy_cfg, proxy_opts, proxy_cancel.clone())
                .await
                .context("failed to start loopback ScopeEgressProxy for active stage")?;
        // Keep proxy_url in Zeroizing<String> and NEVER log or expose its auth token (#320 #3).
        let proxy_url: Zeroizing<String> = proxy.proxy_url();

        let mut ctx = StageContext {
            scope: shared_ast,
            policy: Trusted::new(effective_policy),
            pod_budget: budget,
            proxy_url: Some(proxy_url.as_str().to_owned()),
            scratch_dir: self.config.scratch_dir(),
            cancel: child_cancel.clone(),
        };
        let inputs = vec![StageInput {
            program_id: program.program_id.clone(),
            canonical_target: unit.asset_id.clone(),
            hop_depth: 0,
            metadata_json: None,
        }];
        let cli_rps = (exact_rps.floor() as u32).clamp(1, 500);
        self.record_activity(
            "info",
            "stage",
            Some(&program.program_id),
            Some(&unit.asset_id),
            format!(
                "Running {} on {} (cap {:.2} RPS)",
                stage_human_label(unit.stage),
                unit.asset_id,
                exact_rps
            ),
        );

        let stage_res: Result<(TelemetryIngestBatch, StageStats)> = match unit.stage {
            Stage::HttpTlsFingerprint => {
                // Keep `.with_tlsx(false)` unconditionally so raw TCP tlsx never bypasses
                // loopback ScopeEgressProxy (#320 #1).
                let stage =
                    HttpProbeStage::new(self.command_executor.clone(), self.binaries.clone())
                        .with_dns_resolver(self.dns_resolver.clone())
                        .with_max_rps(cli_rps)
                        .with_tlsx(false);
                stage
                    .probe_batch(&ctx, &inputs)
                    .await
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            Stage::CrawlAndArtifactDiff => {
                let stage =
                    WebCrawlStage::new(self.command_executor.clone(), self.binaries.clone())
                        .with_depth(self.config.runtime.active_crawl_depth)
                        .with_max_rps(cli_rps);
                stage
                    .crawl_batch(&ctx, &inputs)
                    .await
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            Stage::PortInventory => {
                let stage =
                    PortDiscoveryStage::new(self.command_executor.clone(), self.binaries.clone())
                        .with_dns_resolver(self.dns_resolver.clone())
                        .with_max_rps(cli_rps)
                        .with_top_ports(self.config.runtime.active_top_ports);
                stage
                    .discover_ports_batch(&ctx, &inputs)
                    .await
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            Stage::TargetedDetection => {
                let scan_policy = ActiveScanPolicy {
                    authorized_active: self.config.runtime.enable_active_scanners,
                    templates: nuclei_templates,
                    tags: self.config.runtime.active_scan_tags.clone(),
                    severities: self.config.runtime.active_scan_severities.clone(),
                    allow_intrusive_or_dos: false,
                    max_rps: Some(cli_rps),
                    max_concurrency: Some(program.policy.max_concurrency.clamp(1, 64)),
                    proxy_url: Some(proxy_url.as_str().to_owned()),
                };
                let stage = ActiveTemplateScanStage::new(
                    self.command_executor.clone(),
                    self.binaries.clone(),
                    scan_policy,
                );
                stage
                    .scan_batch(&ctx, &inputs)
                    .await
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            other => Err(anyhow::anyhow!(
                "stage {other:?} is not an active ProjectDiscovery stage"
            )),
        };

        if let Some(ref mut raw_proxy) = ctx.proxy_url {
            zeroize::Zeroize::zeroize(raw_proxy);
        }
        drop(_proxy_cancel_guard);
        let (batch, stats) = stage_res?;
        let ingested = self
            .ingest_active_telemetry_batch(&program.program_id, &batch)
            .await?;
        self.record_activity(
            "ok",
            "stage",
            Some(&program.program_id),
            Some(&unit.asset_id),
            format!(
                "{} finished on {}: +{} assets, +{} graph nodes, +{} findings ({}ms)",
                stage_human_label(unit.stage),
                unit.asset_id,
                ingested.0,
                ingested.1,
                ingested.2,
                stats.elapsed_ms
            ),
        );

        Ok(ActiveStageExecutionReport {
            stage: unit.stage,
            gatekeeper_receipt_blake3: receipt.receipt_blake3,
            inputs_processed: stats.inputs_processed,
            inputs_skipped: stats.inputs_skipped,
            assets_upserted: ingested.0,
            graph_nodes_upserted: ingested.1,
            findings_persisted: ingested.2,
            elapsed_ms: stats.elapsed_ms,
        })
    }

    async fn ingest_active_telemetry_batch(
        &self,
        program_id: &str,
        batch: &TelemetryIngestBatch,
    ) -> Result<(usize, usize, usize)> {
        let now = now_unix_secs();
        let max_assets = usize::try_from(self.config.pod_budget().max_assets_per_program)
            .unwrap_or(usize::MAX)
            .max(1);
        // Enforce cap against TOTAL DB assets for this program, not just per-batch (#320 #29).
        let existing_assets = self.store.list_assets(program_id, true, max_assets).await?;
        let mut existing_ids: BTreeSet<String> =
            existing_assets.iter().map(|a| a.asset_id.clone()).collect();
        let mut remaining_new_budget = max_assets.saturating_sub(existing_ids.len());
        let mut new_assets: Vec<AssetRecord> = Vec::new();
        for obs in &batch.observables {
            if !self.config.shard.owns_asset(program_id, &obs.asset_id) {
                continue;
            }
            let asset_id = AssetRecord::deterministic_id(program_id, &obs.asset_id);
            let is_existing = existing_ids.contains(&asset_id);
            if !is_existing {
                if remaining_new_budget == 0 {
                    continue;
                }
                remaining_new_budget -= 1;
                existing_ids.insert(asset_id.clone());
            }
            new_assets.push(AssetRecord {
                asset_id,
                program_id: program_id.to_owned(),
                canonical_value: obs.asset_id.clone(),
                asset_kind: if starts_with_http_scheme(&obs.asset_id) {
                    "url".to_owned()
                } else {
                    "fqdn".to_owned()
                },
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: now,
                last_seen_at: now,
                metadata_json: serde_json::json!({
                    "source": "active_pd_stage",
                    "technologies": obs.technologies,
                })
                .to_string(),
                updated_at: now,
            });
            if new_assets.len() >= max_assets {
                break;
            }
        }
        let assets_upserted = new_assets.len();
        for chunk in new_assets.chunks(500) {
            self.store.upsert_assets(chunk.to_vec()).await?;
        }

        // Bulk upsert capped OAM-Lite graph nodes & edges in single SQLite transactions (#322 #3, #335).
        let max_nodes = max_assets.min(1_000);
        let max_edges = max_assets.saturating_mul(2).min(2_000);
        let capped_nodes: Vec<_> = batch.graph_nodes.iter().take(max_nodes).cloned().collect();
        let capped_edges: Vec<_> = batch.graph_edges.iter().take(max_edges).cloned().collect();
        let mut nodes_upserted = 0_usize;
        for chunk in capped_nodes.chunks(500) {
            let n = self.store.upsert_graph_nodes(chunk).await?;
            nodes_upserted =
                nodes_upserted.saturating_add(usize::try_from(n).unwrap_or(chunk.len()));
        }
        for chunk in capped_edges.chunks(500) {
            let _ = self.store.upsert_graph_edges(chunk).await?;
        }

        // Verify program_id matches owning program and skip DB insert on SuppressedStorm (#320 #29).
        let mut findings_persisted = 0_usize;
        for raw_finding in batch.candidate_findings.iter().take(256) {
            if raw_finding.program_id != program_id {
                warn!(
                    expected_program = %program_id,
                    finding_program = %raw_finding.program_id,
                    "dropping active candidate finding with mismatched program_id (fail-closed)"
                );
                continue;
            }
            let mut finding = Self::redact_finding(raw_finding.clone());
            if matches!(
                self.storm_breaker.lock().ingest(&mut finding),
                DedupeOutcome::SuppressedStorm { .. }
            ) {
                continue;
            }
            self.store.insert_finding_dedupe(finding).await?;
            findings_persisted += 1;
        }
        if assets_upserted > 0 || nodes_upserted > 0 || findings_persisted > 0 {
            self.invalidate_snapshot_cache();
        }
        Ok((assets_upserted, nodes_upserted, findings_persisted))
    }

    /// Dispatches a live sibling security suite bridge (`boresight`, `metamorph`, `ironforge`,
    /// `shearwall`, `caisson`, `lazarus`, or `bounty-report-studio`) strictly gated by
    /// `CompiledScopeAst`, `BehavioralGatekeeper` receipts, FIDES, and `MemoryWatchdog::register_child`.
    ///
    /// # Errors
    /// Fails closed if the owning program is missing/out-of-scope, `BehavioralGatekeeper` denies
    /// the dispatch, or the sibling bridge returns an error.
    pub async fn dispatch_sibling_bridge(
        &self,
        request: SiblingBridgeRequest,
    ) -> Result<SiblingBridgeOutcome> {
        let now = now_unix_secs();
        let program_id = request.program_id().to_owned();
        let program = self
            .store
            .get_program(&program_id)
            .await?
            .with_context(|| {
                format!("program `{program_id}` not found for sibling bridge dispatch")
            })?;
        let ast = self
            .compile_program_ast_with_shared_exclusions(&program)
            .await?;
        let (target_cand, asset_canon, action_kind, scope_action, sink_kind, tool_name) =
            match &request {
                SiblingBridgeRequest::BoresightPriorArt { .. } => {
                    let Some((t, a)) = representative_in_scope_target(&program, &ast) else {
                        bail!(
                            "program `{program_id}` has no in-scope targets for boresight dispatch"
                        );
                    };
                    (
                        t,
                        a,
                        GatekeeperActionKind::PassiveDiscovery,
                        ScopeAction::Passive,
                        SinkKind::SubprocessArg,
                        "boresight",
                    )
                }
                SiblingBridgeRequest::MetamorphExport { .. } => {
                    let Some((t, a)) = representative_in_scope_target(&program, &ast) else {
                        bail!(
                            "program `{program_id}` has no in-scope targets for metamorph export"
                        );
                    };
                    (
                        t,
                        a,
                        GatekeeperActionKind::PolicyExport,
                        ScopeAction::Passive,
                        SinkKind::PolicyExport,
                        "metamorph",
                    )
                }
                SiblingBridgeRequest::IronforgeScan { repo_slug, .. } => {
                    // Strip `repo:` case-insensitively before scope matching and avoid double-prefixing (#320 #34).
                    let bare_slug = if repo_slug
                        .get(..5)
                        .is_some_and(|p| p.eq_ignore_ascii_case("repo:"))
                    {
                        &repo_slug[5..]
                    } else {
                        repo_slug.as_str()
                    };
                    let asset_canon = if bare_slug.contains("://") {
                        bare_slug.to_owned()
                    } else {
                        format!("repo:{bare_slug}")
                    };
                    (
                        ScopeCandidate::SourceRepo {
                            repo: bare_slug.to_owned(),
                        },
                        asset_canon,
                        GatekeeperActionKind::PassiveDiscovery,
                        ScopeAction::WhiteboxRepo,
                        SinkKind::PolicyExport,
                        "ironforge",
                    )
                }
                SiblingBridgeRequest::ShearwallExportSuite { .. }
                | SiblingBridgeRequest::ShearwallAttackSim { .. } => {
                    let Some((t, a)) = representative_in_scope_target(&program, &ast) else {
                        bail!(
                            "program `{program_id}` has no in-scope targets for shearwall dispatch"
                        );
                    };
                    (
                        t,
                        a,
                        GatekeeperActionKind::PolicyExport,
                        ScopeAction::Passive,
                        SinkKind::PolicyExport,
                        "shearwall",
                    )
                }
                SiblingBridgeRequest::CaissonVerifyDeclassifier { .. } => {
                    let Some((t, a)) = representative_in_scope_target(&program, &ast) else {
                        bail!(
                            "program `{program_id}` has no in-scope targets for caisson dispatch"
                        );
                    };
                    (
                        t,
                        a,
                        GatekeeperActionKind::PolicyExport,
                        ScopeAction::Passive,
                        SinkKind::PolicyExport,
                        "caisson",
                    )
                }
                SiblingBridgeRequest::LazarusVerifyScope { .. } => {
                    let Some((t, a)) = representative_in_scope_target(&program, &ast) else {
                        bail!(
                            "program `{program_id}` has no in-scope targets for lazarus dispatch"
                        );
                    };
                    (
                        t,
                        a,
                        GatekeeperActionKind::PolicyExport,
                        ScopeAction::Passive,
                        SinkKind::PolicyExport,
                        "lazarus",
                    )
                }
                SiblingBridgeRequest::BountyReportStudioCvd { finding_key, .. } => {
                    let finding = self
                        .store
                        .get_finding(finding_key)
                        .await?
                        .with_context(|| format!("finding `{finding_key}` not found"))?;
                    // Fail closed if finding belongs to a different program (#320 #34).
                    if finding.program_id != program_id {
                        bail!(
                            "finding `{finding_key}` belongs to program `{}` (expected `{program_id}`, fail-closed)",
                            finding.program_id
                        );
                    }
                    (
                        scope_candidate_from_str(&finding.target_url),
                        finding.target_url,
                        GatekeeperActionKind::CvdDraftPrepare,
                        ScopeAction::Passive,
                        SinkKind::CvdDossierLeaf,
                        "bounty-report-studio",
                    )
                }
            };

        let proposal = GatekeeperProposal {
            target: target_cand,
            program_id: program_id.clone(),
            asset_canonical: asset_canon,
            action_kind,
            scope_action,
            automation_policy: program.policy.automation_mode,
            prohibited_classes: program.policy.prohibited_classes.clone(),
            action_class_tag: Some(format!("sibling_bridge:{tool_name}")),
            scope_distance: 0,
            hypothesis_id: None,
            action_hash: blake3_prefix_u64(
                format!("bridge:{tool_name}:{program_id}:{now}").as_bytes(),
            ),
            fides_label: FidesLabel::trusted_policy(format!("bridge:{tool_name}"), now),
            sink_kind,
            estimated_cost_usd: 0.0,
            current_hypothesis_steps: 0,
            program_window_steps: 0,
            program_spend_usd: 0.0,
            tarpit_blocked: false,
            shard_config: ShardConfig::default(),
            now_unix: now,
        };
        let (verdict, receipt) = self.try_evaluate_gatekeeper_proposal(&proposal, &ast)?;
        if !verdict.is_allowed() {
            bail!(
                "BehavioralGatekeeper denied sibling bridge `{tool_name}` for `{program_id}`: {verdict:?}"
            );
        }

        let child_cancel = self.cancel.child_token();
        let bridge_work_id = format!("bridge:{tool_name}:{}", uuid::Uuid::new_v4().as_simple());
        let _watchdog_guard = WatchdogChildGuard::register(
            self.watchdog.clone(),
            ActiveChildHandle {
                work_id: bridge_work_id,
                program_id: program_id.clone(),
                priority_score: 10.0,
                is_heavy: matches!(tool_name, "ironforge" | "shearwall"),
                checkpoint_json: None,
                cancel: child_cancel.clone(),
            },
        );

        let bridge_fut = async {
            match request {
                SiblingBridgeRequest::BoresightPriorArt { query, limit, .. } => self
                    .ecosystem
                    .boresight
                    .search_prior_art(&query, "reports", limit)
                    .await
                    .map_err(|e| anyhow::anyhow!("boresight prior-art dispatch failed: {e}")),
                SiblingBridgeRequest::MetamorphExport {
                    dossier_path,
                    target,
                    out_path,
                    ..
                } => self
                    .ecosystem
                    .metamorph
                    .export_dossier(&dossier_path, target, &out_path)
                    .await
                    .map_err(|e| anyhow::anyhow!("metamorph offline export failed: {e}")),
                SiblingBridgeRequest::IronforgeScan {
                    repo_path,
                    sarif_out,
                    ..
                } => self
                    .ecosystem
                    .ironforge
                    .scan_repo(&repo_path, sarif_out.as_deref())
                    .await
                    .map_err(|e| anyhow::anyhow!("ironforge scan_repo failed: {e}")),
                SiblingBridgeRequest::ShearwallExportSuite {
                    out_dir,
                    target_dir,
                    profile,
                    ..
                } => self
                    .ecosystem
                    .shearwall
                    .export_suite(&out_dir, target_dir.as_deref(), profile.as_deref())
                    .await
                    .map_err(|e| anyhow::anyhow!("shearwall export_suite failed: {e}")),
                SiblingBridgeRequest::ShearwallAttackSim {
                    target_dir,
                    profile,
                    ..
                } => self
                    .ecosystem
                    .shearwall
                    .attack_sim(target_dir.as_deref(), profile.as_deref())
                    .await
                    .map_err(|e| anyhow::anyhow!("shearwall attack_sim failed: {e}")),
                SiblingBridgeRequest::CaissonVerifyDeclassifier {
                    manifest_path,
                    wasm_path,
                    pubkey,
                    ..
                } => self
                    .ecosystem
                    .caisson
                    .verify_declassifier(&manifest_path, &wasm_path, &pubkey)
                    .await
                    .map_err(|e| anyhow::anyhow!("caisson verify_declassifier failed: {e}")),
                SiblingBridgeRequest::LazarusVerifyScope {
                    allow_txt,
                    scope_key_env,
                    ..
                } => {
                    // Allowlist ONLY `LAZARUS_*` env vars and fail closed if unset/empty (#320 #34).
                    let env_name = scope_key_env.as_deref().unwrap_or("LAZARUS_SCOPE_KEY");
                    let hmac_key =
                        resolve_lazarus_scope_key_with(env_name, |k| std::env::var(k).ok())?;
                    let verified = self
                        .ecosystem
                        .lazarus
                        .scope_verify(&allow_txt, hmac_key.as_str())
                        .await
                        .map_err(|e| anyhow::anyhow!("lazarus scope_verify failed: {e}"))?;
                    Ok(serde_json::to_value(verified)?)
                }
                SiblingBridgeRequest::BountyReportStudioCvd {
                    finding_key,
                    out_dir,
                    ..
                } => {
                    let pkg = Box::pin(self.prepare_cvd_draft(&finding_key, &out_dir)).await?;
                    Ok(serde_json::to_value(pkg)?)
                }
            }
        };

        // Poll child_cancel so MemoryWatchdog / EmergencyHaltProgram preempts immediately (#320 #10).
        let payload = tokio::select! {
            biased;
            () = child_cancel.cancelled() => {
                self.record_activity(
                    "warn",
                    "bridge",
                    Some(&program_id),
                    None,
                    format!("Sibling bridge {tool_name} cancelled/preempted"),
                );
                bail!("sibling bridge `{tool_name}` for `{program_id}` cancelled/preempted");
            }
            res = bridge_fut => match res {
                Ok(val) => {
                    self.record_activity(
                        "ok",
                        "bridge",
                        Some(&program_id),
                        None,
                        format!("Sibling bridge {tool_name} completed"),
                    );
                    val
                }
                Err(err) => {
                    self.record_activity(
                        "err",
                        "bridge",
                        Some(&program_id),
                        None,
                        format!("Sibling bridge {tool_name} failed: {err}"),
                    );
                    return Err(err);
                }
            },
        };

        Ok(SiblingBridgeOutcome {
            tool: tool_name.to_owned(),
            program_id,
            gatekeeper_receipt_blake3: receipt.receipt_blake3,
            payload,
        })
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
    /// Returns an error on non-regular file/FIFO/oversize, signature, Merkle root, or parse failure.
    pub async fn import_sync_bundle(
        &self,
        bundle_path: &Path,
        trusted_pubkey_hex: &str,
    ) -> Result<DeltaImportReport> {
        let raw = read_regular_file_utf8_bounded(
            bundle_path,
            MAX_SYNC_BUNDLE_BYTES,
            "sync delta bundle",
        )?;
        let bundle: lodestone_core::SyncDeltaBundle = serde_json::from_str(&raw)?;
        let vk = lodestone_evidence::verifying_key_from_hex(trusted_pubkey_hex)?;
        let importer = DeltaBundleImporter::new(self.store.clone(), vec![vk]);
        let report = importer.import_bundle(&bundle).await?;
        self.invalidate_snapshot_cache();
        Ok(report)
    }

    /// Deterministically replays a directory of offline JSON/TOML scope fixtures through Scope AST,
    /// JCS diffing, Tier-0 EV/Knapsack scheduling, and Tier-1 LeJEPA/MPC without touching the network.
    ///
    /// # Errors
    /// Returns an error if fixtures cannot be read or parsed.
    pub async fn replay_offline(&self, fixture_dir: &Path) -> Result<ReplayReport> {
        let mut report = ReplayReport::default();
        let mut entries: Vec<_> = std::fs::read_dir(fixture_dir)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                matches!(
                    p.extension().and_then(|e| e.to_str()),
                    Some("json" | "toml")
                )
            })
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
        self.invalidate_snapshot_cache();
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
            self.store.list_all_hypotheses_bounded(None, limit).await?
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

    /// Full-text BM25 search across indexed `programs`, `assets`, `findings`, and `hypotheses`
    /// backed by zero-dep SQLite FTS5 (`lodestone_search_fts`, `#406`, `#409`).
    ///
    /// # Errors
    /// Returns an error if `entity_kind` is invalid or the SQLite FTS5 query fails.
    pub async fn search_fts(
        &self,
        query: &str,
        entity_kind: Option<&str>,
        program_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<SearchHit>> {
        let norm_kind = match entity_kind.map(str::trim).filter(|s| !s.is_empty()) {
            None => None,
            Some(k) => {
                let lc = k.to_ascii_lowercase();
                if !matches!(lc.as_str(), "program" | "asset" | "finding" | "hypothesis") {
                    bail!(
                        "invalid search entity_kind `{k}` (expected program, asset, finding, or hypothesis)"
                    );
                }
                Some(lc)
            }
        };
        let norm_prog = program_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let capped_limit = limit.min(500);
        let mut hits = self
            .store
            .search_fts(
                query,
                norm_kind.as_deref(),
                norm_prog.as_deref(),
                capped_limit,
            )
            .await
            .context("SQLite FTS5 search failed")?;
        let redactor = SecretRedactor::new();
        for hit in &mut hits {
            hit.title = sanitize_ansi_cwe150(&redactor.scrub(&hit.title));
            hit.snippet = sanitize_ansi_cwe150(&redactor.scrub(&hit.snippet));
        }
        Ok(hits)
    }

    /// Parses and ingests an offline **HAR 1.2** archive (`<= 16 MiB`, regular-file `O_NOFOLLOW`)
    /// strictly against `program_id`'s fail-closed [`CompiledScopeAst`] (`#408`, `#409`),
    /// upserting in-scope assets, OAM-Lite graph nodes/edges, `NewRouteAdded` deltas, and passive
    /// Frontier 2 posture / footprint signals (strictly value-free; zero cookies/tokens persisted).
    ///
    /// # Errors
    /// Returns an error if `program_id` is missing, `har_path` fails regular-file/size bounds or
    /// HAR 1.2 parsing, or SQLite persistence fails.
    pub async fn ingest_har_surface(
        &self,
        program_id: &str,
        har_path: &Path,
    ) -> Result<HarIngestReport> {
        let pid = program_id.trim();
        if pid.is_empty() {
            bail!("program_id must not be empty");
        }
        let program = self
            .store
            .get_program(pid)
            .await?
            .with_context(|| format!("program `{pid}` not found"))?;
        let ast = self
            .compile_program_ast_with_shared_exclusions(&program)
            .await?;

        let raw = read_regular_file_utf8_bounded(har_path, MAX_HAR_INPUT_BYTES, "HAR 1.2 archive")?;
        let parsed = parse_har_1_2_surface_with_stats(raw.as_bytes(), &ast)
            .map_err(|err| anyhow::anyhow!("HAR 1.2 parse failed: {err}"))?;
        let snapshots = parsed.snapshots;
        let parse_dropped_oos = parsed.dropped_out_of_scope;
        let batch = ingest_browser_surface_snapshots(&snapshots, &ast, pid);

        let now = now_unix_secs();
        let max_assets = usize::try_from(self.config.pod_budget().max_assets_per_program)
            .unwrap_or(usize::MAX)
            .max(1);
        let existing_assets = self.store.list_assets(pid, true, max_assets).await?;
        let mut existing_ids: BTreeSet<String> =
            existing_assets.iter().map(|a| a.asset_id.clone()).collect();
        let mut remaining_new_budget = max_assets.saturating_sub(existing_ids.len());

        let metrics = program_to_metrics(&program, program.includes.len().max(1) as u32);
        let base_ev = self.scorer.compute_expected_payout_usd(&metrics);

        let mut footprint_by_url: BTreeMap<String, (String, usize, usize, usize)> = BTreeMap::new();
        let mut forms_detected = 0_usize;
        let mut xhr_endpoints = 0_usize;
        let mut posture_captures_ingested = 0_usize;

        for snap in &snapshots {
            forms_detected = forms_detected.saturating_add(snap.forms.len());
            xhr_endpoints = xhr_endpoints.saturating_add(snap.xhr_endpoints.len());

            let fp_input = snap.to_footprint_input_for_program(pid, base_ev);
            let fp_class = self.footprint_classifier.classify(&fp_input);
            let key_url = if snap.final_url.trim().is_empty() {
                snap.origin_url.clone()
            } else {
                snap.final_url.clone()
            };
            let surface_label = serde_json::to_value(fp_class.surface_kind)
                .ok()
                .and_then(|v| v.as_str().map(str::to_owned))
                .unwrap_or_else(|| "unknown".to_owned());
            footprint_by_url.insert(
                key_url,
                (
                    surface_label,
                    snap.forms.len(),
                    snap.xhr_endpoints.len(),
                    snap.cookies.len(),
                ),
            );

            let capture = snap.to_raw_capture_input(pid, now);
            let _ = self.ingest_posture_capture(&capture);
            posture_captures_ingested = posture_captures_ingested.saturating_add(1);
        }

        let mut to_upsert: Vec<AssetRecord> = Vec::new();
        for obs in &batch.observables {
            if !is_network_scannable_target(&obs.asset_id) {
                continue;
            }
            let asset_id = AssetRecord::deterministic_id(pid, &obs.asset_id);
            let is_existing = existing_ids.contains(&asset_id);
            if !is_existing {
                if remaining_new_budget == 0 {
                    continue;
                }
                remaining_new_budget -= 1;
                existing_ids.insert(asset_id.clone());
            }
            let fp_meta = footprint_by_url.get(&obs.asset_id);
            let meta_json = serde_json::json!({
                "source": "har_1_2",
                "technologies": obs.technologies,
                "auth_surface": fp_meta.map_or("unknown", |m| m.0.as_str()),
                "forms_count": fp_meta.map_or(0, |m| m.1),
                "xhr_count": fp_meta.map_or(0, |m| m.2),
                "cookie_flags_count": fp_meta.map_or(0, |m| m.3),
            })
            .to_string();
            to_upsert.push(AssetRecord {
                asset_id,
                program_id: pid.to_owned(),
                canonical_value: obs.asset_id.clone(),
                asset_kind: if starts_with_http_scheme(&obs.asset_id) {
                    "url".to_owned()
                } else {
                    "fqdn".to_owned()
                },
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: now,
                last_seen_at: now,
                metadata_json: meta_json,
                updated_at: now,
            });
            if to_upsert.len() >= max_assets {
                break;
            }
        }
        let assets_upserted = to_upsert.len();
        for chunk in to_upsert.chunks(500) {
            self.store.upsert_assets(chunk.to_vec()).await?;
        }

        let max_nodes = max_assets.min(1_000);
        let max_edges = max_assets.saturating_mul(2).min(2_000);
        let capped_nodes: Vec<_> = batch.graph_nodes.iter().take(max_nodes).cloned().collect();
        let capped_edges: Vec<_> = batch.graph_edges.iter().take(max_edges).cloned().collect();
        let mut graph_nodes_upserted = 0_usize;
        for chunk in capped_nodes.chunks(500) {
            let n = self.store.upsert_graph_nodes(chunk).await?;
            graph_nodes_upserted =
                graph_nodes_upserted.saturating_add(usize::try_from(n).unwrap_or(chunk.len()));
        }
        let mut graph_edges_upserted = 0_usize;
        for chunk in capped_edges.chunks(500) {
            let n = self.store.upsert_graph_edges(chunk).await?;
            graph_edges_upserted =
                graph_edges_upserted.saturating_add(usize::try_from(n).unwrap_or(chunk.len()));
        }

        let deltas_emitted = if batch.deltas.is_empty() {
            0
        } else {
            usize::try_from(self.store.insert_delta_events(batch.deltas.clone()).await?)
                .unwrap_or(batch.deltas.len())
        };

        for obs in batch.observables.iter().take(32) {
            self.observe_target_rarity(
                &program,
                &obs.asset_id,
                program.includes.len().max(1) as u32,
            );
        }

        self.invalidate_snapshot_cache();
        let report = HarIngestReport {
            program_id: pid.to_owned(),
            snapshots_parsed: snapshots.len(),
            assets_upserted,
            graph_nodes_upserted,
            graph_edges_upserted,
            forms_detected,
            xhr_endpoints,
            deltas_emitted,
            posture_captures_ingested,
            dropped_out_of_scope: u64::try_from(parse_dropped_oos)
                .unwrap_or(u64::MAX)
                .saturating_add(batch.dropped_out_of_scope),
        };
        self.record_activity(
            "ok",
            "stage",
            Some(pid),
            None,
            format!(
                "Ingested HAR 1.2: {} snapshots, +{} assets, {} forms, {} XHR endpoints, {} deltas ({} OOS dropped)",
                report.snapshots_parsed,
                report.assets_upserted,
                report.forms_detected,
                report.xhr_endpoints,
                report.deltas_emitted,
                report.dropped_out_of_scope
            ),
        );
        Ok(report)
    }

    /// Computes a bounded, strictly program-isolated temporal ego-graph neighborhood (`1..=2` hops)
    /// over persisted OAM-Lite `graph_nodes`/`graph_edges` and secret-redacted `findings` for
    /// `query.program_id`, delegating to [`ChainGraph::ego_neighborhood`] (`#407`, `#409`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn chain_ego_neighborhood(&self, query: &EgoQuery) -> Result<EgoGraphResponse> {
        let pid = query.program_id.trim();
        let mut normalized_query = query.clone();
        normalized_query.program_id = pid.to_owned();
        if pid.is_empty() {
            let empty_graph = ChainGraph::new();
            return Ok(empty_graph.ego_neighborhood(&normalized_query));
        }

        let (findings, nodes, edges_with_ts) = tokio::try_join!(
            self.list_redacted_findings(Some(pid), None, 512),
            async {
                self.store
                    .list_graph_nodes(pid, None)
                    .await
                    .map_err(anyhow::Error::from)
            },
            async {
                self.store
                    .list_graph_edges_with_timestamps(pid)
                    .await
                    .map_err(anyhow::Error::from)
            },
        )?;

        let mut graph = ChainGraph::new();
        for node in nodes {
            if node.program_id == pid {
                let _ = graph.add_node(node);
            }
        }
        for (edge, updated_at) in edges_with_ts {
            let _ = graph.add_edge_at(edge, updated_at);
        }
        for f in &findings {
            if f.program_id == pid {
                graph.ingest_finding(f);
            }
        }
        Ok(graph.ego_neighborhood(&normalized_query))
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
        for f in &findings {
            graph.ingest_finding(f);
        }
        Ok(Self::analyze_chains_from_graph(
            &graph,
            &findings,
            include_oam,
        ))
    }

    fn analyze_chains_from_graph(
        graph: &ChainGraph,
        findings: &[Finding],
        include_oam: bool,
    ) -> ChainAnalysisReport {
        let mut programs_seen = BTreeSet::new();
        for f in findings {
            programs_seen.insert(f.program_id.as_str());
        }
        let propagator = BayesianRiskPropagator::new();
        let min_cut = ChokePointMinCutAnalyzer::new();
        let mut programs = Vec::with_capacity(programs_seen.len());
        let mut total_chains = 0_usize;
        for pid in programs_seen {
            let chains = graph.synthesize_chains(pid);
            total_chains += chains.len();
            let bayesian_risk = propagator.propagate(graph, pid);
            let remediation_cut_plan = min_cut.analyze(graph, pid);
            let oam_export = if include_oam {
                Some(graph.export_oam(pid))
            } else {
                None
            };
            programs.push(ProgramChainAnalysis {
                program_id: pid.to_owned(),
                chains,
                bayesian_risk,
                remediation_cut_plan,
                oam_export,
            });
        }
        ChainAnalysisReport {
            programs,
            total_chains,
        }
    }

    /// Seals a persisted finding with RFC 6962 Merkle v2 + Ed25519 and invokes
    /// `bounty-report-studio` (`import-sarif -> redact -> lint --strict -> manifest --verify -> render`),
    /// halting strictly at [`FindingStatus::PendingHumanReview`] (ZERO auto-submission).
    ///
    /// Fails closed if the owning program is missing, has empty scope, or `finding.target_url`
    /// fails `CompiledScopeAst` / `BehavioralGatekeeper` evaluation (`#273 #4`).
    ///
    /// # Errors
    /// Returns an error if the finding/program is missing, IFC/Gatekeeper denies the sink, or packaging fails.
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
            bail!("FIDES CapabilitySinkPolicy denied CvdDossierLeaf for `{finding_key}`");
        }
        let finding = self
            .store
            .get_finding(finding_key)
            .await?
            .with_context(|| format!("finding `{finding_key}` not found"))?;
        let program = self
            .store
            .get_program(&finding.program_id)
            .await?
            .with_context(|| {
                format!(
                    "owning program `{}` for finding `{finding_key}` not found (fail-closed)",
                    finding.program_id
                )
            })?;
        let ast = self
            .compile_program_ast_with_shared_exclusions(&program)
            .await?;
        if finding.target_url.trim().is_empty() || program.includes.is_empty() {
            let deny_proposal = GatekeeperProposal {
                target: ScopeCandidate::Host {
                    host: "unconfigured.invalid".into(),
                },
                program_id: program.program_id.clone(),
                asset_canonical: finding.target_url.clone(),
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
            let _ = self.try_evaluate_gatekeeper_proposal(&deny_proposal, &ast)?;
            bail!(
                "refusing CvdDraftPrepare for `{finding_key}`: empty target_url or program scope (fail-closed)"
            );
        }
        let target_cand = scope_candidate_from_str(&finding.target_url);
        let asset_canonical = extract_host_from_url(&finding.target_url)
            .unwrap_or_else(|| finding.target_url.clone());
        let proposal = GatekeeperProposal {
            target: target_cand,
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
        let (verdict, _receipt) = self.try_evaluate_gatekeeper_proposal(&proposal, &ast)?;
        if !verdict.is_allowed() {
            bail!("BehavioralGatekeeper denied CvdDraftPrepare for `{finding_key}`: {verdict:?}");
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
        self.invalidate_snapshot_cache();
        self.record_activity(
            "ok",
            "bridge",
            Some(&program.program_id),
            None,
            format!("Prepared human-review CVD draft for {finding_key} (zero auto-submit)"),
        );
        Ok(pkg)
    }

    /// Exports `caplock.toml` and `L.A.Z.A.R.U.S.` `allow.txt` (+ optional `allow.sig`) for a program.
    ///
    /// Fails closed if the program is missing or has no valid in-scope host/target rules (`#273 #4`).
    ///
    /// # Errors
    /// Returns an error if the program is not found, scope is empty, IFC/Gatekeeper denies, or write fails.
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
            bail!("FIDES CapabilitySinkPolicy denied PolicyExport for `{program_id}`");
        }
        let program = self
            .store
            .get_program(program_id)
            .await?
            .with_context(|| format!("program `{program_id}` not found"))?;
        let ast = self
            .compile_program_ast_with_shared_exclusions(&program)
            .await?;
        let Some((target, asset_canonical)) = representative_in_scope_target(&program, &ast) else {
            let deny_proposal = GatekeeperProposal {
                target: ScopeCandidate::Host {
                    host: "unconfigured.invalid".into(),
                },
                program_id: program.program_id.clone(),
                asset_canonical: "unconfigured.invalid".into(),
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
            let _ = self.try_evaluate_gatekeeper_proposal(&deny_proposal, &ast)?;
            bail!(
                "BehavioralGatekeeper denied PolicyExport for `{program_id}`: empty or unresolvable program scope (fail-closed)"
            );
        };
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
            action_hash: blake3_prefix_u64(format!("policy_export:{program_id}:{now}").as_bytes()),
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
        let (verdict, _receipt) = self.try_evaluate_gatekeeper_proposal(&proposal, &ast)?;
        if !verdict.is_allowed() {
            bail!("BehavioralGatekeeper denied PolicyExport for `{program_id}`: {verdict:?}");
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
        self.record_activity(
            "ok",
            "scope",
            Some(program_id),
            None,
            format!("Exported caplock.toml & L.A.Z.A.R.U.S. allow.txt for {program_id}"),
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

    /// Helper computing Chaos state summary rows for CLI/UI/MCP without loading `seen_hashes_zblob` (`#322 #4`, `#335`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn chaos_status_summary(&self) -> Result<serde_json::Value> {
        let summaries = self.store.list_chaos_program_summaries().await?;
        let mut total_tracked_hashes = 0_u64;
        let mut rows = Vec::with_capacity(summaries.len());
        for s in summaries {
            let count = s.last_count;
            total_tracked_hashes = total_tracked_hashes.saturating_add(count);
            rows.push(serde_json::json!({
                "program_id": s.program_id,
                "chaos_name": s.chaos_name,
                "last_updated": s.last_updated,
                "tracked_hashes": count,
                "etag": s.etag,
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
    /// hash-chained [`GatekeeperReceipt`] in memory under a fixed `gatekeeper -> gatekeeper_receipts`
    /// lock order, releases BOTH mutexes BEFORE coordinated lockfile/fsync disk persistence, and
    /// propagates any persistence or disk-tamper error fail-closed (`#320 #9`).
    ///
    /// # Errors
    /// Returns an error if coordinated persistence to `gatekeeper-ledger.json` fails or detects
    /// on-disk ledger tampering/corruption.
    pub fn try_evaluate_gatekeeper_proposal(
        &self,
        proposal: &GatekeeperProposal,
        scope: &dyn ScopeEvaluator,
    ) -> Result<(GatekeeperVerdict, GatekeeperReceipt)> {
        let (verdict, mut receipt, has_ledger) = {
            let mut gk = self.gatekeeper.lock();
            let (verdict, raw_receipt) = gk.evaluate(proposal, scope);
            let mut log = self.gatekeeper_receipts.lock();
            let receipt = log.push_chained_in_memory(raw_receipt, &verdict);
            (verdict, receipt, log.ledger_path.is_some())
        };

        if has_ledger {
            let run_io = || -> Result<Option<GatekeeperReceipt>> {
                let _io_guard = self.gatekeeper_io_lock.lock();
                let batch = {
                    let gk = self.gatekeeper.lock();
                    let gk_tel = gk.telemetry().clone();
                    let mut log = self.gatekeeper_receipts.lock();
                    log.take_pending_snapshot(&gk_tel)
                };
                let Some(PendingGatekeeperBatch {
                    path,
                    payload,
                    pending,
                }) = batch
                else {
                    // An earlier concurrent caller already durably flushed our receipt in a batch!
                    let log = self.gatekeeper_receipts.lock();
                    let refreshed = log
                        .receipts
                        .iter()
                        .rev()
                        .find(|r| {
                            r.proposal_blake3 == receipt.proposal_blake3
                                && r.timestamp_unix == receipt.timestamp_unix
                        })
                        .cloned();
                    return Ok(refreshed);
                };
                let (reconciled_map, merged_ledger) =
                    GatekeeperReceiptLog::persist_batch_coordinated_atomic(
                        &path, payload, &pending,
                    )?;
                if !reconciled_map.is_empty() {
                    let gk = self.gatekeeper.lock();
                    let gk_tel = gk.telemetry().clone();
                    self.gatekeeper_receipts
                        .lock()
                        .apply_reconciled_snapshot(&merged_ledger, &gk_tel);
                    return Ok(reconciled_map.get(&receipt.seq).cloned());
                }
                Ok(None)
            };
            let persisted = match tokio::runtime::Handle::try_current() {
                Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                    tokio::task::block_in_place(run_io)
                }
                _ => run_io(),
            };
            match persisted {
                Ok(Some(reconciled)) => {
                    receipt = reconciled;
                }
                Ok(None) => {}
                Err(err) => {
                    self.gatekeeper_persist_errors
                        .fetch_add(1, Ordering::Relaxed);
                    warn!(
                        error = %err,
                        "failed to persist coordinated gatekeeper-ledger.json"
                    );
                    return Err(err);
                }
            }
        }
        if !verdict.is_allowed() {
            self.record_activity(
                "block",
                "gatekeeper",
                Some(&proposal.program_id),
                Some(&proposal.asset_canonical),
                format!(
                    "Gatekeeper {} on {}",
                    gatekeeper_verdict_human(&verdict),
                    proposal.asset_canonical
                ),
            );
        }
        self.invalidate_snapshot_cache();
        Ok((verdict, receipt))
    }

    /// Evaluates a [`GatekeeperProposal`] against `scope`, chaining and persisting the receipt
    /// without holding in-memory gatekeeper locks across disk I/O (`#320 #9`). Callers that can
    /// return `Result` should prefer [`Self::try_evaluate_gatekeeper_proposal`].
    pub fn evaluate_gatekeeper_proposal(
        &self,
        proposal: &GatekeeperProposal,
        scope: &dyn ScopeEvaluator,
    ) -> (GatekeeperVerdict, GatekeeperReceipt) {
        match self.try_evaluate_gatekeeper_proposal(proposal, scope) {
            Ok(pair) => pair,
            Err(err) => {
                // Persistence failed after in-memory evaluation; surface fail-closed verdict.
                let fallback = {
                    let log = self.gatekeeper_receipts.lock();
                    log.receipts.back().cloned().unwrap_or(GatekeeperReceipt {
                        seq: log.next_seq,
                        prev_receipt_blake3: log.chain_head_blake3.clone(),
                        proposal_blake3: blake3_hex(format!("persist_err:{err}").as_bytes()),
                        verdict: GatekeeperVerdict::DenyFailClosed {
                            reason: DerailmentReason::ScopeDenied,
                        },
                        timestamp_unix: proposal.now_unix,
                        receipt_blake3: log.chain_head_blake3.clone(),
                    })
                };
                (
                    GatekeeperVerdict::DenyFailClosed {
                        reason: DerailmentReason::ScopeDenied,
                    },
                    fallback,
                )
            }
        }
    }

    /// Returns cumulative count of gatekeeper ledger persistence errors observed by this daemon.
    #[must_use]
    pub fn gatekeeper_persist_error_count(&self) -> u64 {
        self.gatekeeper_persist_errors.load(Ordering::Relaxed)
    }

    /// Returns live [`BehavioralGatekeeper`] policy, persisted+live telemetry, receipt chain
    /// validity, and recent `<= 20` hash-chained receipts (`#267 #3`).
    #[must_use]
    pub fn gatekeeper_status_snapshot(&self) -> GatekeeperStatusSnapshot {
        let gk = self.gatekeeper.lock();
        let policy = gk.policy().clone();
        let tracked_history_keys = gk.tracked_history_keys();
        let (telemetry, receipt_chain_valid, recent_receipts) = {
            let log = self.gatekeeper_receipts.lock();
            (
                log.combined_telemetry(gk.telemetry()),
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

    /// Spawns at most ONE background `DoctorReport` refresh task (single-flight via
    /// `doctor_refresh_in_flight`). Upon completion it updates `doctor_cache`, invalidates
    /// snapshot caches, records a concise activity entry, and broadcasts an SSE `doctor_ready`
    /// event so Web UI & TUI refresh immediately without cold-start stalls (`#385 #19`).
    fn spawn_background_doctor_refresh(&self) {
        if self
            .doctor_refresh_in_flight
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let cfg = self.config.clone();
        let eco = self.ecosystem.clone();
        let wd = self.watchdog.clone();
        let cache = self.doctor_cache.clone();
        let in_flight = self.doctor_refresh_in_flight.clone();
        let notify = self.doctor_refresh_notify.clone();
        let event_tx = self.event_tx.clone();
        let snapshot_mutation_epoch = self.snapshot_mutation_epoch.clone();
        let snapshot_cache = self.snapshot_cache.clone();
        let alerts_cache = self.alerts_cache.clone();
        let activity_seq = self.activity_seq.clone();
        let activity_log = self.activity_log.clone();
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
            let summary = summarize_doctor_report(&fresh, ts);
            *cache.lock() = Some((ts, fresh));
            snapshot_mutation_epoch.fetch_add(1, Ordering::SeqCst);
            *snapshot_cache.lock() = None;
            *alerts_cache.lock() = None;
            let msg = format!(
                "Dependency doctor ready: recon {}/{}, siblings {}/{}, cvd={}",
                summary.recon_ready,
                summary.recon_total,
                summary.ecosystem_ready,
                summary.ecosystem_total,
                if summary.cvd_ready {
                    "ready"
                } else {
                    "degraded"
                }
            );
            let _ = Self::push_activity_to_ring(
                &activity_seq,
                &activity_log,
                &event_tx,
                "ok",
                "system",
                None,
                None,
                &msg,
            );
            let _ = event_tx.send(TelemetryEvent {
                kind: "doctor_ready".to_owned(),
                message: msg,
                payload: serde_json::to_value(&summary).unwrap_or_default(),
                timestamp_unix: ts,
            });
        });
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

        self.spawn_background_doctor_refresh();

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
        self.footprint_batch_plan_with_limit(custom_inputs, MAX_SNAPSHOT_FOOTPRINT_TARGETS)
            .await
    }

    /// Bounded variant of [`Self::footprint_batch_plan`] capping total derived network-scannable
    /// targets to `max_targets` (`0` uses `MAX_SNAPSHOT_FOOTPRINT_TARGETS`, `#383 #8`, `#384 #2`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn footprint_batch_plan_with_limit(
        &self,
        custom_inputs: Option<&[TargetFootprintInput]>,
        max_targets: usize,
    ) -> Result<BatchPartitionPlan> {
        let now = now_unix_secs();
        let target_cap = if max_targets == 0 {
            MAX_SNAPSHOT_FOOTPRINT_TARGETS
        } else {
            max_targets
        };
        if let Some(supplied) = custom_inputs {
            let sessions = self.steering.lock().sessions().clone();
            let inputs: Vec<TargetFootprintInput> = supplied
                .iter()
                .take(target_cap)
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
                .collect();
            return Ok(self.batch_partitioner.classify_and_partition(
                &self.footprint_classifier,
                &inputs,
                self.config.profile,
                self.config.shard,
            ));
        }

        let programs = self.store.list_programs().await?;
        let steering_map = self.steering.lock().all_programs().clone();
        let prioritized = self.prioritize_programs(&programs, &steering_map, None, None);
        let active_pids: Vec<String> = prioritized
            .iter()
            .filter(|p| p.active)
            .take(MAX_SNAPSHOT_PROGRAM_ROWS)
            .map(|p| p.program_id.clone())
            .collect();
        let assets_by_prog = self.load_assets_by_program(&active_pids, 16).await?;
        Ok(self.footprint_batch_plan_from_data(&programs, &assets_by_prog, now, target_cap))
    }

    fn footprint_batch_plan_from_data(
        &self,
        programs: &[ProgramRecord],
        assets_by_prog: &BTreeMap<String, Vec<AssetRecord>>,
        now: i64,
        max_targets: usize,
    ) -> BatchPartitionPlan {
        let (steering_map, sessions) = {
            let guard = self.steering.lock();
            (guard.all_programs().clone(), guard.sessions().clone())
        };
        let prioritized = self.prioritize_programs(programs, &steering_map, None, None);
        let target_cap = max_targets.max(1);
        let mut derived = Vec::with_capacity(target_cap.min(256));
        'outer: for prog in prioritized {
            if !prog.active {
                continue;
            }
            let assets = assets_by_prog
                .get(&prog.program_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let targets: Vec<&str> = if assets.is_empty() {
                prog.includes
                    .iter()
                    .filter(|r| is_network_scannable_rule(r))
                    .take(12)
                    .map(|r| r.canonical.as_str())
                    .collect()
            } else {
                assets
                    .iter()
                    .filter(|a| is_network_scannable_target(&a.canonical_value))
                    .take(16)
                    .map(|a| a.canonical_value.as_str())
                    .collect()
            };
            if targets.is_empty() {
                continue;
            }
            let metrics = program_to_metrics(prog, targets.len().max(1) as u32);
            let base_ev = self.scorer.compute_expected_payout_usd(&metrics);

            for target in targets {
                if derived.len() >= target_cap {
                    break 'outer;
                }
                let obs = observables_from_target(target);
                let base_url = if target.starts_with("http://") || target.starts_with("https://") {
                    target.to_owned()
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
                    sessions.available_role_count(&prog.program_id, Some(target), now);
                derived.push(inp);
            }
        }
        self.batch_partitioner.classify_and_partition(
            &self.footprint_classifier,
            &derived,
            self.config.profile,
            self.config.shard,
        )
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

    /// Hydrates any newly seen local findings into `self.collision` using an incremental watermark
    /// so repeated control-plane polls never re-ingest the same 256 findings (`#275 #2`).
    fn hydrate_collision_findings_incremental(&self, findings: &[Finding]) {
        let mut seen = self.collision_hydrated_keys.lock();
        if seen.len() >= MAX_COLLISION_HYDRATION_KEYS {
            seen.clear();
        }
        let mut to_ingest: Vec<&Finding> = Vec::new();
        for f in findings {
            if seen.insert(f.finding_key.clone()) {
                to_ingest.push(f);
            }
        }
        drop(seen);
        if !to_ingest.is_empty() {
            let mut engine = self.collision.lock();
            for f in to_ingest {
                engine.ingest_local_finding(f, "web", Vec::new(), None);
            }
        }
    }

    /// Evaluates prior-art duplicate collision across all 5 finite axes and synthesizes ranked
    /// non-colliding authorized bug bounty research pivots backed by live [`ChainGraph`],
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
        for f in &local_findings {
            graph.ingest_finding(f);
        }
        self.hydrate_collision_findings_incremental(&local_findings);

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
    /// [`BehavioralGatekeeper`], persisting atomically to `<data_dir>/steering-state.json`
    /// BEFORE committing to RAM (off the Tokio worker via `spawn_blocking`), recording an
    /// [`AuditLogEntry`] in SQLite, and publishing a live SSE `"steer"` event (`#273 #21`, `#267 #12`).
    ///
    /// # Errors
    /// Returns an error on invalid input bounds (`NaN`/`<= 0.0`/`roles > 2`), SQLite failures,
    /// or atomic filesystem persistence failures (gatekeeper denials return
    /// `Ok(SteeringOutcome { accepted: false, .. })` with the signed receipt).
    pub async fn apply_steering(&self, cmd: SteeringCommand) -> Result<SteeringOutcome> {
        // Fail-closed parameter validation (#267 #12, #273 #21): reject NaN/Inf/<=0.0/roles>2
        // and overly long strings before mutating any state.
        match &cmd.action {
            SteeringAction::BoostPriority { multiplier, .. } => {
                if !multiplier.is_finite() || *multiplier <= 0.0 {
                    bail!("boost multiplier `{multiplier}` rejected: must be finite and > 0.0");
                }
            }
            SteeringAction::SetRpsCap { max_rps, .. } => {
                if !max_rps.is_finite() || *max_rps <= 0.0 {
                    bail!("max_rps `{max_rps}` rejected: must be finite and > 0.0");
                }
            }
            SteeringAction::MarkTestAccountsProvisioned { role_count, .. } => {
                if *role_count > 2 {
                    bail!(
                        "role_count `{role_count}` rejected: must be in 0..=2 (max dual-role non-secret slots)"
                    );
                }
            }
            SteeringAction::MuteAsset {
                asset_canonical, ..
            } if asset_canonical.trim().is_empty() || asset_canonical.len() > 512 => {
                bail!("mute asset_canonical must be non-empty and <= 512 bytes");
            }
            _ => {}
        }

        let now = now_unix_secs();
        let pid = cmd.action.program_id().to_owned();
        let actor_raw = if cmd.actor.trim().is_empty() {
            "operator"
        } else {
            cmd.actor.trim()
        };
        let actor: String = actor_raw.chars().take(128).collect();
        let capped_cmd = SteeringCommand {
            actor: actor.clone(),
            action: cmd.action.clone(),
            reason: cmd.reason.as_deref().map(|r| r.chars().take(512).collect()),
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
                let ast = self
                    .compile_program_ast_with_shared_exclusions(prog)
                    .await?;
                let (target, asset_canon, shard_cfg, fallback_rule_id) = match &capped_cmd.action {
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
                            (t, a, ShardConfig::default(), None)
                        } else if !matches!(
                            capped_cmd.action,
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
                CompiledScopeAst::from_programs(&[])
                    .with_allow_loopback_sim(self.config.runtime.allow_loopback_sim),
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

        let seq_salt = self.gatekeeper_receipts.lock().next_seq;
        let action_material = serde_json::to_string(&capped_cmd.action).unwrap_or_default();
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
                format!("steer:{actor}:{}", capped_cmd.action.action_name()),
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
        let (verdict, receipt) = self.try_evaluate_gatekeeper_proposal(&proposal, &scope_eval)?;
        if !verdict.is_allowed() {
            let msg = format!(
                "BehavioralGatekeeper denied steering `{}` for `{pid}`: {}",
                capped_cmd.action.action_name(),
                gatekeeper_verdict_human(&verdict)
            );
            self.record_activity("block", "steer", Some(&pid), None, &msg);
            self.record_steering_audit(&pid, &actor, &capped_cmd, false, &msg, &receipt, now)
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
            self.record_steering_audit(&pid, &actor, &capped_cmd, false, &msg, &receipt, now)
                .await;
            return Ok(SteeringOutcome {
                accepted: false,
                gatekeeper_verdict: verdict,
                receipt,
                message: msg,
                updated_program: None,
            });
        };

        // Serialize all steering mutations across clone -> async side effects -> spawn_blocking(save_atomic)
        // -> RAM commit so concurrent apply_steering calls never lose updates (#320 #7).
        let _steer_write_guard = self.steering_write_lock.lock().await;

        let mut rps_quota_to_commit: Option<(String, GcraQuota)> = None;
        let outcome_msg;

        // Mutate a CLONE of SteeringController, fsync via spawn_blocking, and ONLY commit to
        // `self.steering` on success — zero RAM/disk divergence and zero blocking mutex held across I/O (#273 #21).
        let mut next_ctrl = self.steering.lock().clone();
        let updated_state = match &capped_cmd.action {
            SteeringAction::PauseProgram { program_id } => {
                let st = next_ctrl.entry_mut(program_id);
                st.paused = true;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!("Paused program `{program_id}`");
                st.clone()
            }
            SteeringAction::ResumeProgram { program_id } => {
                let st = next_ctrl.entry_mut(program_id);
                st.paused = false;
                st.emergency_halted = false;
                st.halt_reason = None;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!("Resumed program `{program_id}`");
                st.clone()
            }
            SteeringAction::BoostPriority {
                program_id,
                multiplier,
                pin_fast_lane,
            } => {
                let clamped = sanitize_boost(*multiplier);
                let st = next_ctrl.entry_mut(program_id);
                st.priority_multiplier = clamped;
                st.pin_fast_lane = *pin_fast_lane;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "Set priority boost={clamped:.2}x (pin_fast_lane={pin_fast_lane}) for `{program_id}`"
                );
                st.clone()
            }
            SteeringAction::UnstickProgram {
                program_id,
                requeue_dead_letters,
                reset_backoff,
            } => {
                let prev_unstuck_after = next_ctrl.program_state(program_id).unstuck_after_unix;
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
                // Re-snapshot latest steering state after awaits so concurrent mutations aren't clobbered.
                next_ctrl = self.steering.lock().clone();
                let st = next_ctrl.entry_mut(program_id);
                st.unstuck_after_unix = now;
                if *reset_backoff {
                    st.backoff_reset_at_unix = now;
                }
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "Unstuck `{program_id}`: reclaimed={}, pulled_backoff={pulled_backoff}, requeued_dead_letters={requeued_dl}, reset_backoff={reset_backoff}",
                    reclaimed.requeued
                );
                st.clone()
            }
            SteeringAction::SetRpsCap {
                program_id,
                max_rps,
            } => {
                let policy_ceil = program.policy.max_rps.max(0.05);
                let effective = max_rps.clamp(0.05, policy_ceil);
                let burst = (effective.ceil() as u32).max(1);
                rps_quota_to_commit = Some((program_id.clone(), GcraQuota::new(effective, burst)));
                let st = next_ctrl.entry_mut(program_id);
                st.rps_cap_override = Some(effective);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "Set RPS cap for `{program_id}` to {effective:.2} RPS (policy ceiling {policy_ceil:.2} RPS)"
                );
                st.clone()
            }
            SteeringAction::SetFocusMode { program_id, mode } => {
                let st = next_ctrl.entry_mut(program_id);
                st.focus_mode = *mode;
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!("Set focus mode for `{program_id}` to `{}`", mode.as_str());
                st.clone()
            }
            SteeringAction::MuteAsset {
                program_id,
                asset_canonical,
                muted,
            } => {
                let norm = asset_canonical.trim().to_ascii_lowercase();
                if *muted {
                    next_ctrl.insert_muted_asset_capped(program_id, norm.clone())?;
                } else {
                    next_ctrl.entry_mut(program_id).muted_assets.remove(&norm);
                }
                let st = next_ctrl.entry_mut(program_id);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "{} asset `{norm}` in `{program_id}`",
                    if *muted { "Muted" } else { "Unmuted" }
                );
                st.clone()
            }
            SteeringAction::MarkTestAccountsProvisioned {
                program_id,
                asset_canonical,
                role_count,
                role_labels,
                expires_at_unix,
            } => {
                let capped = (*role_count).min(2);
                next_ctrl.sessions_mut().mark_provisioned(
                    program_id,
                    asset_canonical.as_deref(),
                    capped,
                    role_labels,
                    *expires_at_unix,
                    now,
                );
                let st = next_ctrl.entry_mut(program_id);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "Marked {capped} test-account role(s) provisioned for `{program_id}` (non-secret metadata only)"
                );
                st.clone()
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
                let check = Box::pin(self.check_collision_and_pivots(&query)).await?;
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
                        self.try_evaluate_gatekeeper_proposal(&pivot_proposal, &ast)?;
                    if !pv_verdict.is_allowed() {
                        let msg = format!(
                            "BehavioralGatekeeper denied pivot `{}`: {}",
                            top_pivot.pivot_id,
                            gatekeeper_verdict_human(&pv_verdict)
                        );
                        self.record_activity("block", "steer", Some(program_id), None, &msg);
                        self.record_steering_audit(
                            program_id,
                            &actor,
                            &capped_cmd,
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
                        "No higher-novelty non-colliding pivot available for `{source_id}` ({})",
                        collision_verdict_human(check.assessment.verdict)
                    );
                }
                next_ctrl = self.steering.lock().clone();
                let st = next_ctrl.entry_mut(program_id);
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                st.clone()
            }
            SteeringAction::EmergencyHaltProgram { program_id, reason } => {
                // Immediately cancel every active subprocess / proxy / sibling bridge belonging to
                // `program_id` so in-flight traffic halts without waiting for stage completion (#320 #10).
                let cancelled_children = self.watchdog.cancel_program_children(program_id);
                let redactor = SecretRedactor::new();
                let clean_reason: String =
                    redactor.redact_str(reason).0.chars().take(512).collect();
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
                next_ctrl = self.steering.lock().clone();
                let st = next_ctrl.entry_mut(program_id);
                st.paused = true;
                st.emergency_halted = true;
                st.halt_reason = Some(clean_reason.clone());
                st.updated_at_unix = now;
                st.last_actor = actor.clone();
                outcome_msg = format!(
                    "EMERGENCY HALT activated for `{program_id}` (cancelled_children={cancelled_children}): {clean_reason}"
                );
                st.clone()
            }
        };

        // Persist atomically off the Tokio worker BEFORE committing to RAM (#273 #21).
        let to_save = next_ctrl.clone();
        tokio::task::spawn_blocking(move || to_save.save_atomic())
            .await
            .context("steering persistence worker task failed")??;
        *self.steering.lock() = next_ctrl;
        if let Some((ref rps_pid, quota)) = rps_quota_to_commit {
            self.egress.gcra.set_program_quota(rps_pid, quota);
        }
        self.invalidate_snapshot_cache();

        self.record_steering_audit(&pid, &actor, &capped_cmd, true, &outcome_msg, &receipt, now)
            .await;
        self.record_activity("ok", "steer", Some(&pid), None, &outcome_msg);
        self.publish_event(
            "steer",
            outcome_msg.clone(),
            serde_json::json!({
                "program_id": pid,
                "actor": actor,
                "action": capped_cmd.action.action_name(),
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
        drop(stats);
        self.invalidate_snapshot_cache();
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
        drop(preindexed);
        self.invalidate_snapshot_cache();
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
        drop(preindexed);
        self.invalidate_snapshot_cache();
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
        drop(solvers);
        self.invalidate_snapshot_cache();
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
        self.competition_race_snapshot_with_limit(program_id, None)
            .await
    }

    /// Bounded variant of [`Self::competition_race_snapshot`] prioritizing high-bounty/steered
    /// programs instead of alphabetical `program_id ASC` (`#383 #12`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn competition_race_snapshot_with_limit(
        &self,
        program_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<CompetitionRaceSummary> {
        let now = now_unix_secs();
        let programs = self.store.list_programs().await?;
        let chaos_summaries = self.store.list_chaos_program_summaries().await?;
        let deltas_all = self.store.list_delta_events(program_id, 1_024).await?;
        let mut deltas_by_prog: BTreeMap<String, Vec<DeltaEvent>> = BTreeMap::new();
        for d in deltas_all {
            let entry = deltas_by_prog.entry(d.program_id.clone()).or_default();
            if entry.len() < 16 {
                entry.push(d);
            }
        }
        let findings_all = self.store.list_findings(program_id, None, 512).await?;
        let mut findings_by_prog: BTreeMap<String, Vec<Finding>> = BTreeMap::new();
        for f in findings_all {
            findings_by_prog
                .entry(f.program_id.clone())
                .or_default()
                .push(f);
        }
        Ok(self.competition_race_from_data(
            &programs,
            &chaos_summaries,
            &deltas_by_prog,
            &findings_by_prog,
            program_id,
            limit,
            now,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn competition_race_from_data(
        &self,
        programs: &[ProgramRecord],
        chaos_summaries: &[ChaosProgramSummary],
        deltas_by_prog: &BTreeMap<String, Vec<DeltaEvent>>,
        findings_by_prog: &BTreeMap<String, Vec<Finding>>,
        program_id: Option<&str>,
        limit: Option<usize>,
        now: i64,
    ) -> CompetitionRaceSummary {
        let chaos_counts: BTreeMap<&str, u64> = chaos_summaries
            .iter()
            .map(|s| (s.program_id.as_str(), s.last_count))
            .collect();

        let eval_cap = limit.unwrap_or(64).clamp(1, 256);
        let output_cap = limit.unwrap_or(25).clamp(1, 256);
        let steering_map = self.steering.lock().all_programs().clone();
        let prioritized =
            self.prioritize_programs(programs, &steering_map, Some(findings_by_prog), None);
        let filtered: Vec<&ProgramRecord> = prioritized
            .into_iter()
            .filter(|p| match program_id {
                Some(pid) => p.program_id == pid,
                None => p.active,
            })
            .take(eval_cap)
            .collect();

        let mut inputs: Vec<(ProgramMetrics, CompetitionRaceInput)> =
            Vec::with_capacity(filtered.len());
        for prog in &filtered {
            let deltas = deltas_by_prog
                .get(&prog.program_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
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
                .iter()
                .find(|inc| is_network_scannable_rule(inc))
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
            let chaos_subdomain_count = chaos_counts
                .get(prog.program_id.as_str())
                .copied()
                .unwrap_or(0);
            let prog_findings = findings_by_prog
                .get(&prog.program_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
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
        assessments.truncate(output_cap);

        CompetitionRaceSummary {
            programs_evaluated,
            zombie_program_count,
            shortest_half_life_hours,
            max_crowd_intensity,
            assessments,
            zombie_alerts,
        }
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
        self.blast_radius_scan_with_limit(source_program_id, None)
            .await
    }

    /// Bounded variant of [`Self::blast_radius_scan`] prioritizing high-bounty/steered programs
    /// over alphabetical `program_id ASC` (`#383 #12`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn blast_radius_scan_with_limit(
        &self,
        source_program_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<BlastRadiusSnapshot> {
        self.blast_radius_scan_with_facets_and_limit(source_program_id, None, None, limit)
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
        self.blast_radius_scan_with_facets_and_limit(
            source_program_id,
            finding_class_override,
            custom_facets,
            None,
        )
        .await
    }

    async fn blast_radius_scan_with_facets_and_limit(
        &self,
        source_program_id: Option<&str>,
        finding_class_override: Option<&str>,
        custom_facets: Option<&[LabeledFacet]>,
        limit: Option<usize>,
    ) -> Result<BlastRadiusSnapshot> {
        let now = now_unix_secs();
        let programs = self.store.list_programs().await?;
        let findings = self
            .list_redacted_findings(source_program_id, None, 100)
            .await?;
        let prog_cap = limit.unwrap_or(64).clamp(1, 256);
        let steering_map = self.steering.lock().all_programs().clone();
        let prioritized = self.prioritize_programs(&programs, &steering_map, None, None);
        let mut selected_pids: Vec<String> = Vec::with_capacity(programs.len().min(prog_cap));
        if let Some(src_pid) = source_program_id {
            if programs.iter().any(|p| p.program_id == src_pid) {
                selected_pids.push(src_pid.to_owned());
            }
        }
        for prog in prioritized {
            if selected_pids.len() >= prog_cap {
                break;
            }
            if source_program_id.is_some_and(|src_pid| prog.program_id == src_pid) {
                continue;
            }
            selected_pids.push(prog.program_id.clone());
        }
        let assets_by_prog = self.load_assets_by_program(&selected_pids, 32).await?;
        self.blast_radius_scan_from_data(
            &programs,
            &findings,
            &assets_by_prog,
            source_program_id,
            finding_class_override,
            custom_facets,
            limit,
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn blast_radius_scan_from_data(
        &self,
        programs: &[ProgramRecord],
        findings: &[Finding],
        assets_by_prog: &BTreeMap<String, Vec<AssetRecord>>,
        source_program_id: Option<&str>,
        finding_class_override: Option<&str>,
        custom_facets: Option<&[LabeledFacet]>,
        limit: Option<usize>,
        now: i64,
    ) -> Result<BlastRadiusSnapshot> {
        const { assert!(BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED) };

        // Avoid full `self.blast_radius` clone when nothing was explicitly pre-indexed (#275 #2).
        let preindexed_progs = self.blast_radius_preindexed_programs.lock().clone();
        let preindexed_assets = self.blast_radius_preindexed_assets.lock().clone();
        let mut corr = if preindexed_progs.is_empty() && preindexed_assets.is_empty() {
            BlastRadiusCorrelator::new()
        } else {
            self.blast_radius.lock().clone()
        };
        let mut program_assets_facets: BTreeMap<String, Vec<LabeledFacet>> = BTreeMap::new();

        for ((pid, _), facets) in &preindexed_assets {
            program_assets_facets
                .entry(pid.clone())
                .or_default()
                .extend(facets.clone());
        }

        let prog_cap = limit.unwrap_or(64).clamp(1, 256);
        let steering_map = self.steering.lock().all_programs().clone();
        let prioritized = self.prioritize_programs(programs, &steering_map, None, None);
        let mut selected_programs: Vec<&ProgramRecord> =
            Vec::with_capacity(programs.len().min(prog_cap));
        if let Some(src_pid) = source_program_id {
            if let Some(src_prog) = programs.iter().find(|p| p.program_id == src_pid) {
                selected_programs.push(src_prog);
            }
        }
        for prog in prioritized {
            if selected_programs.len() >= prog_cap {
                break;
            }
            if source_program_id.is_some_and(|src_pid| prog.program_id == src_pid) {
                continue;
            }
            selected_programs.push(prog);
        }

        for prog in &selected_programs {
            if !preindexed_progs.contains(&prog.program_id) {
                let metrics = program_to_metrics(prog, prog.includes.len().max(1) as u32);
                let exp_bounty = self.scorer.compute_expected_payout_usd(&metrics);
                let mut profile = ProgramPortfolioProfile::active(&prog.program_id, exp_bounty);
                profile.active = prog.active;
                let _ = corr.register_program(profile);
            }

            let assets = assets_by_prog
                .get(&prog.program_id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let targets: Vec<&str> = if assets.is_empty() {
                prog.includes
                    .iter()
                    .filter(|r| is_network_scannable_rule(r))
                    .take(4)
                    .map(|r| r.canonical.as_str())
                    .collect()
            } else {
                assets
                    .iter()
                    .filter(|a| is_network_scannable_target(&a.canonical_value))
                    .take(4)
                    .map(|a| a.canonical_value.as_str())
                    .collect()
            };
            let mut seen_prog_facets: BTreeSet<String> = BTreeSet::new();
            for target in targets {
                let raw_trimmed = target.trim();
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
                    let entry = program_assets_facets
                        .entry(prog.program_id.clone())
                        .or_default();
                    for f in &facets {
                        let key = format!("{:?}", f.facet);
                        if seen_prog_facets.insert(key) {
                            entry.push(f.clone());
                        }
                    }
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
            let mut seen_progs = BTreeSet::new();
            for f in findings {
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

        for (src_pid, finding_class, facets) in source_queries.into_iter().take(4) {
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
        self.policy_matrix_audit_with_limit(program_id, None).await
    }

    /// Bounded variant of [`Self::policy_matrix_audit`] prioritizing high-bounty/steered programs
    /// over alphabetical `program_id ASC` (`#383 #12`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn policy_matrix_audit_with_limit(
        &self,
        program_id: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<EigPolicySummary>> {
        let now = now_unix_secs();
        let programs = self.store.list_programs().await?;
        let hypotheses = self.list_all_hypotheses(program_id, 100).await?;
        Ok(self.policy_matrix_audit_from_data(&programs, &hypotheses, program_id, limit, now))
    }

    fn policy_matrix_audit_from_data(
        &self,
        programs: &[ProgramRecord],
        hypotheses: &[Hypothesis],
        program_id: Option<&str>,
        limit: Option<usize>,
        now: i64,
    ) -> Vec<EigPolicySummary> {
        let redactor = SecretRedactor::new();
        let (steering_map, sessions) = {
            let guard = self.steering.lock();
            (guard.all_programs().clone(), guard.sessions().clone())
        };
        let planner = self.eig_planner.lock().clone();
        let solvers = self.role_policies.lock().clone();

        let row_cap = limit.unwrap_or(16).clamp(1, 256);
        let prioritized = self.prioritize_programs(programs, &steering_map, None, None);
        let filtered: Vec<&ProgramRecord> = prioritized
            .into_iter()
            .filter(|p| match program_id {
                Some(pid) => p.program_id == pid,
                None => p.active,
            })
            .take(row_cap)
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
                .iter()
                .find(|r| is_network_scannable_rule(r))
                .map(|r| r.canonical.clone())
                .unwrap_or_else(|| prog.program_id.clone());

            out.push(
                solver
                    .summarize_with_eig(
                        &target_id,
                        &planner,
                        &joint_specs,
                        &ALL_CLOSED_ACTIONS,
                        current_roles,
                        has_priv,
                    )
                    .with_program_id(&prog.program_id),
            );
        }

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
                    out.push(
                        solver
                            .summarize_with_eig(
                                &safe_pid,
                                &planner,
                                &specs,
                                &ALL_CLOSED_ACTIONS,
                                0,
                                false,
                            )
                            .with_program_id(&safe_pid),
                    );
                }
            } else {
                for (pid, solver) in solvers
                    .iter()
                    .filter(|(_, s)| s.cell_count() > 0)
                    .take(row_cap)
                {
                    let safe_pid = sanitize_ansi_cwe150(&redactor.redact_str(pid).0);
                    let specs = fallback_specs(&safe_pid);
                    out.push(
                        solver
                            .summarize_with_eig(
                                &safe_pid,
                                &planner,
                                &specs,
                                &ALL_CLOSED_ACTIONS,
                                0,
                                false,
                            )
                            .with_program_id(&safe_pid),
                    );
                }
            }
        }

        out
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
        let findings = self.list_redacted_findings(program_id, None, 256).await?;
        let mut graph = ChainGraph::new();
        for f in &findings {
            graph.ingest_finding(f);
        }
        Ok(self.chain_shapley_cluster_from_graph(&graph, &findings, None, program_id))
    }

    fn chain_shapley_cluster_from_graph(
        &self,
        graph: &ChainGraph,
        findings: &[Finding],
        precomputed_cuts: Option<&BTreeMap<String, RemediationCutPlan>>,
        program_id: Option<&str>,
    ) -> ChainShapleyClusterSnapshot {
        const { assert!(SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED) };
        let redactor = SecretRedactor::new();
        let safe_filter_pid =
            program_id.map(|pid| sanitize_ansi_cwe150(&redactor.redact_str(pid).0));
        if findings.is_empty() {
            return ChainShapleyClusterSnapshot {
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
            };
        }

        let mut by_prog: BTreeMap<&str, Vec<ClusterableFinding>> = BTreeMap::new();
        for f in findings {
            by_prog
                .entry(f.program_id.as_str())
                .or_default()
                .push(ClusterableFinding::from_finding(f));
        }

        let min_cut = ChokePointMinCutAnalyzer::new();
        let mut shapley_reports = Vec::new();
        let mut all_bundles = Vec::new();
        let mut total_input = 0_usize;
        let mut total_prevented = 0_usize;

        for (pid, items) in by_prog.into_iter().take(16) {
            let shapley = self.shapley_attributor.attribute_graph(graph, pid);
            let owned_cut;
            let cut_plan = if let Some(cached) = precomputed_cuts.and_then(|m| m.get(pid)) {
                cached
            } else {
                owned_cut = min_cut.analyze(graph, pid);
                &owned_cut
            };
            let report = self
                .root_cause_clusterer
                .cluster(&items, Some(&shapley), Some(cut_plan));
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

        ChainShapleyClusterSnapshot {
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
        }
    }

    /// Frontier 6a (`lodestone scorecard --fdr`): computes a Wang-Ramdas e-BH fleet-wide
    /// finite-sample FDR certificate across active hypotheses using live anytime-valid
    /// [`HypothesisEProcess::e_value`] martingales.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn fleet_fdr_certificate(&self, program_id: Option<&str>) -> Result<FdrCertificate> {
        let hypotheses = self.list_all_hypotheses(program_id, 256).await?;
        Ok(self.fleet_fdr_certificate_from_data(&hypotheses))
    }

    fn fleet_fdr_certificate_from_data(&self, hypotheses: &[Hypothesis]) -> FdrCertificate {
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
        self.ebh_controller.evaluate(&candidates)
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

    /// Builds a shared `SnapshotContext` with ONE bulk query per table, ZERO `seen_hashes_zblob`
    /// reads (`list_chaos_program_summaries`), and ONE shared [`ChainGraph`] (`#275 #2`, `#322 #4`).
    async fn build_snapshot_context(&self, include_work_units: bool) -> Result<SnapshotContext> {
        let now = now_unix_secs();
        let (programs, work_units, findings, chaos_summaries, deltas_all) = tokio::try_join!(
            async {
                self.store
                    .list_programs()
                    .await
                    .map_err(anyhow::Error::from)
            },
            async {
                if include_work_units {
                    self.store
                        .list_work_units(None, None, 1000)
                        .await
                        .map_err(anyhow::Error::from)
                } else {
                    Ok(Vec::new())
                }
            },
            self.list_redacted_findings(None, None, 256),
            async {
                self.store
                    .list_chaos_program_summaries()
                    .await
                    .map_err(anyhow::Error::from)
            },
            async {
                self.store
                    .list_delta_events(None, 2_048)
                    .await
                    .map_err(anyhow::Error::from)
            },
        )?;

        let steering_map = self.steering.lock().all_programs().clone();
        let prioritized = self.prioritize_programs(&programs, &steering_map, None, None);
        let active_pids: Vec<String> = prioritized
            .iter()
            .filter(|p| p.active)
            .take(MAX_SNAPSHOT_PROGRAM_ROWS)
            .map(|p| p.program_id.clone())
            .collect();
        let (assets_by_prog, hypotheses) = tokio::try_join!(
            async {
                self.store
                    .list_assets_for_programs_bounded(
                        &active_pids,
                        true,
                        16,
                        MAX_SNAPSHOT_ASSET_TOTAL,
                    )
                    .await
                    .map_err(anyhow::Error::from)
            },
            self.load_hypotheses_bulk(&programs, 256),
        )?;

        let mut deltas_by_prog: BTreeMap<String, Vec<DeltaEvent>> = BTreeMap::new();
        for d in deltas_all {
            let entry = deltas_by_prog.entry(d.program_id.clone()).or_default();
            if entry.len() < 64 {
                entry.push(d);
            }
        }

        let mut findings_by_prog: BTreeMap<String, Vec<Finding>> = BTreeMap::new();
        let mut chain_graph = ChainGraph::new();
        for f in &findings {
            chain_graph.ingest_finding(f);
            findings_by_prog
                .entry(f.program_id.clone())
                .or_default()
                .push(f.clone());
        }

        Ok(SnapshotContext {
            now,
            programs,
            work_units,
            findings,
            findings_by_prog,
            hypotheses,
            chaos_summaries,
            deltas_by_prog,
            assets_by_prog,
            chain_graph,
        })
    }

    async fn resolve_snapshot_doctor_summary(
        &self,
        wd: &WatchdogSnapshot,
    ) -> (i64, crate::control_plane::DoctorCompactSummary) {
        let now = now_unix_secs();
        let cached_opt = self.doctor_cache.lock().clone();
        if let Some((ts, cached)) = cached_opt {
            if now.saturating_sub(ts) < DOCTOR_CACHE_TTL_SECS {
                return (ts, summarize_doctor_report(&cached, ts));
            }
            // Expired cache: trigger non-blocking background refresh and return stale summary immediately.
            self.spawn_background_doctor_refresh();
            return (ts, summarize_doctor_report(&cached, ts));
        }
        // Cold cache: never stall 2.0s! Kick off single-flight background probe and return
        // immediately with `probing: true` (`#385 #19`).
        self.spawn_background_doctor_refresh();
        let fallback = self.fast_doctor_fallback(wd.clone());
        let mut summary = summarize_doctor_report(&fallback, 0);
        summary.probing = true;
        (0, summary)
    }

    async fn exact_finding_counts(&self) -> Result<(u64, u64)> {
        let (pending_hr, corroborated, disputed, candidate, fp, noise) = tokio::try_join!(
            self.store.count_findings_pending_review(),
            self.store
                .count_findings_by_status(FindingStatus::Corroborated),
            self.store
                .count_findings_by_status(FindingStatus::DisputedNeedsHumanReview),
            self.store
                .count_findings_by_status(FindingStatus::Candidate),
            self.store
                .count_findings_by_status(FindingStatus::TransientOrFalsePositive),
            self.store
                .count_findings_by_status(FindingStatus::SuppressedNoise),
        )?;
        let pending_review = pending_hr
            .saturating_add(corroborated)
            .saturating_add(disputed);
        let total = pending_review
            .saturating_add(candidate)
            .saturating_add(fp)
            .saturating_add(noise);
        Ok((pending_review, total))
    }

    /// Dedicated lightweight fast path for `GET /api/frontiers` (`#275 #2`, `#320 #33`).
    /// Serves from the 1.5s single-flight TTL cache (`snapshot_cache` or `frontiers_cache`) when
    /// warm, coalescing stampedes via `snapshot_refresh_lock` without rankings, doctor probes,
    /// work units, or alert evaluation.
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn frontiers_snapshot(&self) -> Result<FrontiersSnapshot> {
        let sync_seq = self.store.current_sync_seq().await?;
        let wd = self.watchdog.evaluate_once(None).await;
        self.note_watchdog_pressure(wd.pressure);
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);
        {
            if let Some(cached) = self.snapshot_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.snapshot.frontiers.clone());
                }
            }
            if let Some(cached) = self.frontiers_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.frontiers.clone());
                }
            }
        }

        let _refresh_guard = self.snapshot_refresh_lock.lock().await;
        let sync_seq = self.store.current_sync_seq().await?;
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);
        {
            if let Some(cached) = self.snapshot_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.snapshot.frontiers.clone());
                }
            }
            if let Some(cached) = self.frontiers_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.frontiers.clone());
                }
            }
        }

        let ctx = Box::pin(self.build_snapshot_context(false)).await?;
        let race_summary = self.competition_race_from_data(
            &ctx.programs,
            &ctx.chaos_summaries,
            &ctx.deltas_by_prog,
            &ctx.findings_by_prog,
            None,
            None,
            ctx.now,
        );
        let posture_regressions = self.posture_drift_report(None).await.unwrap_or_default();
        let blast_radius = self
            .blast_radius_scan_from_data(
                &ctx.programs,
                &ctx.findings,
                &ctx.assets_by_prog,
                None,
                None,
                None,
                None,
                ctx.now,
            )
            .unwrap_or_default();
        let eig_policy_summary =
            self.policy_matrix_audit_from_data(&ctx.programs, &ctx.hypotheses, None, None, ctx.now);
        let shapley_clusters =
            self.chain_shapley_cluster_from_graph(&ctx.chain_graph, &ctx.findings, None, None);
        let fdr_certificate = Some(self.fleet_fdr_certificate_from_data(&ctx.hypotheses));
        let compliance_stress = self.compliance_stress_summary();

        let frontiers = FrontiersSnapshot {
            race_summary,
            posture_regressions,
            blast_radius,
            eig_policy_summary,
            shapley_clusters,
            fdr_certificate,
            compliance_stress,
        };
        *self.frontiers_cache.lock() = Some(CachedFrontiersSnapshot {
            built_at: Instant::now(),
            key,
            frontiers: frontiers.clone(),
        });
        Ok(frontiers)
    }

    /// Dedicated lightweight fast path evaluating deterministic live [`AlertItem`]s across all 9
    /// alert categories behind single-flight `snapshot_refresh_lock` + 1.5s TTL cache WITHOUT
    /// computing full rankings, ChainGraph min-cut/Bayesian, or Frontiers 1–6
    /// (`#275 #2`, `#267 #4`, `#320 #33`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn alerts_snapshot(&self) -> Result<Vec<AlertItem>> {
        let sync_seq = self.store.current_sync_seq().await?;
        let wd = self.watchdog.evaluate_once(None).await;
        self.note_watchdog_pressure(wd.pressure);
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);
        {
            if let Some(cached) = self.snapshot_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.snapshot.alerts.clone());
                }
            }
            if let Some(cached) = self.alerts_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.alerts.clone());
                }
            }
        }

        let _refresh_guard = self.snapshot_refresh_lock.lock().await;
        let sync_seq = self.store.current_sync_seq().await?;
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);
        {
            if let Some(cached) = self.snapshot_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.snapshot.alerts.clone());
                }
            }
            if let Some(cached) = self.alerts_cache.lock().as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    return Ok(cached.alerts.clone());
                }
            }
        }

        let now = now_unix_secs();
        let redactor = SecretRedactor::new();
        let (programs, work_units, findings) = tokio::try_join!(
            async {
                self.store
                    .list_programs()
                    .await
                    .map_err(anyhow::Error::from)
            },
            async {
                self.store
                    .list_work_units(None, None, 1000)
                    .await
                    .map_err(anyhow::Error::from)
            },
            self.list_redacted_findings(None, None, 256),
        )?;
        let steering_map_pre = self.steering.lock().all_programs().clone();
        let prioritized_pre = self.prioritize_programs(&programs, &steering_map_pre, None, None);
        let active_pids: Vec<String> = prioritized_pre
            .iter()
            .filter(|p| p.active)
            .take(MAX_SNAPSHOT_PROGRAM_ROWS)
            .map(|p| p.program_id.clone())
            .collect();
        let (assets_by_prog, hypotheses) = tokio::try_join!(
            async {
                self.store
                    .list_assets_for_programs_bounded(
                        &active_pids,
                        true,
                        16,
                        MAX_SNAPSHOT_ASSET_TOTAL,
                    )
                    .await
                    .map_err(anyhow::Error::from)
            },
            self.load_hypotheses_bulk(&programs, 32),
        )?;
        let auth_plan = self.footprint_batch_plan_from_data(
            &programs,
            &assets_by_prog,
            now,
            MAX_SNAPSHOT_FOOTPRINT_TARGETS,
        );
        // Non-blocking doctor summary (suppresses transient probing alerts #267 #4, #385 #19).
        let (_doctor_ts, doctor_summary) = self.resolve_snapshot_doctor_summary(&wd).await;
        let scorecard = self.scorecard();
        let gatekeeper_status = self.gatekeeper_status_snapshot();
        let tarpit_blocks = self.tarpit_blocks.load(Ordering::Relaxed);
        let (steering_map, sessions_list) = {
            let guard = self.steering.lock();
            (
                guard.all_programs().clone(),
                guard.sessions().list_metadata().to_vec(),
            )
        };

        let mut dl_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut overdue_bo_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        for u in &work_units {
            let unstuck_after = steering_map
                .get(&u.program_id)
                .map_or(0, |st| st.unstuck_after_unix);
            match u.status {
                WorkUnitStatus::PausedBackoff | WorkUnitStatus::FailedRetryable => {
                    if u.resume_at_unix.is_some_and(|r| r < now.saturating_sub(30)) {
                        *overdue_bo_by_prog.entry(u.program_id.clone()).or_default() += 1;
                    }
                }
                WorkUnitStatus::FailedPermanent if u.updated_at_unix > unstuck_after => {
                    *dl_by_prog.entry(u.program_id.clone()).or_default() += 1;
                }
                _ => {}
            }
        }

        let mono_now = Instant::now();
        let mut waf_storms = Vec::new();
        let mut stuck_programs = Vec::new();
        for prog in &programs {
            let st = steering_map
                .get(&prog.program_id)
                .cloned()
                .unwrap_or_else(|| {
                    crate::control_plane::ProgramSteeringState::new(&prog.program_id)
                });
            let policy_max_rps = prog.policy.max_rps.max(0.05);
            let effective_rps_cap = st
                .rps_cap_override
                .map_or(policy_max_rps, |v| v.clamp(0.05, policy_max_rps));
            for inc in prog
                .includes
                .iter()
                .filter(|r| is_network_scannable_rule(r))
                .take(16)
            {
                let host = inc.canonical.trim_start_matches("*.");
                let snap = self.egress.backoff.snapshot_at(host, mono_now);
                if snap.ewma_throttle_rate >= 0.5 || snap.consecutive_throttles >= 3 {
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
        }

        let mut collision_pivots = Vec::new();
        if !hypotheses.is_empty() {
            self.hydrate_collision_findings_incremental(&findings);
            let mut graph = ChainGraph::new();
            for f in &findings {
                graph.ingest_finding(f);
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

        let findings_slice = &findings[..findings.len().min(100)];
        let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
            now_unix: now,
            watchdog: &wd,
            gatekeeper_telemetry: &gatekeeper_status.telemetry,
            tarpit_blocks,
            scorecard: &scorecard,
            findings: findings_slice,
            stuck_programs: &stuck_programs,
            waf_storms: &waf_storms,
            auth_plan: &auth_plan,
            sessions: &sessions_list,
            collision_pivots: &collision_pivots,
            doctor: &doctor_summary,
        });
        *self.alerts_cache.lock() = Some(CachedAlertsSnapshot {
            built_at: Instant::now(),
            key,
            alerts: alerts.clone(),
        });
        Ok(alerts)
    }

    /// Synthesizes the complete secret-redacted, bounded [`ControlPlaneSnapshot`] unifying
    /// all 6 views for `lodestone tui`, `GET /api/control-plane`, and MCP inspection.
    ///
    /// Uses a shared `SnapshotContext` (1 bulk query per table, 0 `seen_hashes_zblob` reads via
    /// `list_chaos_program_summaries`, 1 shared [`ChainGraph`], bounded top-K collision assessment)
    /// behind an `Arc`-backed 1.5s single-flight TTL cache keyed by
    /// `(store_sync_seq, mutation_epoch, paused, doctor_ts, watchdog_pressure, tarpit_blocks)`
    /// (`#275 #2`, `#320 #33`, `#321 #2`, `#322 #4`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn control_plane_snapshot(&self, read_only: bool) -> Result<ControlPlaneSnapshot> {
        let arc = self.control_plane_snapshot_arc(read_only).await?;
        Ok((*arc).clone())
    }

    /// Synthesizes a [`ControlPlaneSnapshot`] with explicit `force_refresh` cache bypass
    /// (ensuring TUI `r` key and explicit refresh calls never return a stale cached frame, `#385 #35`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn control_plane_snapshot_with_options(
        &self,
        read_only: bool,
        force_refresh: bool,
    ) -> Result<ControlPlaneSnapshot> {
        if force_refresh {
            self.invalidate_snapshot_cache();
        }
        self.control_plane_snapshot(read_only).await
    }

    /// Returns a shared `Arc<ControlPlaneSnapshot>` from the 1.5s single-flight TTL cache,
    /// avoiding deep snapshot clones on hot read-only polling paths (`#321 #2`).
    ///
    /// # Errors
    /// Returns an error if SQLite queries fail.
    pub async fn control_plane_snapshot_arc(
        &self,
        read_only: bool,
    ) -> Result<Arc<ControlPlaneSnapshot>> {
        let sync_seq = self.store.current_sync_seq().await?;
        let wd = self.watchdog.evaluate_once(None).await;
        self.note_watchdog_pressure(wd.pressure);
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);

        // Fast-path TTL cache check before taking single-flight lock.
        {
            let guard = self.snapshot_cache.lock();
            if let Some(cached) = guard.as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    if cached.snapshot.meta.read_only == read_only {
                        return Ok(cached.snapshot.clone());
                    }
                    let mut snap = (*cached.snapshot).clone();
                    snap.meta.read_only = read_only;
                    return Ok(Arc::new(snap));
                }
            }
        }

        let _refresh_guard = self.snapshot_refresh_lock.lock().await;

        // Re-check TTL cache after acquiring single-flight lock (coalesces stampedes).
        let sync_seq = self.store.current_sync_seq().await?;
        let key = self.current_snapshot_cache_key(sync_seq, wd.pressure);
        {
            let guard = self.snapshot_cache.lock();
            if let Some(cached) = guard.as_ref() {
                if cached.built_at.elapsed() < Duration::from_millis(SNAPSHOT_CACHE_TTL_MS)
                    && cached.key == key
                {
                    if cached.snapshot.meta.read_only == read_only {
                        return Ok(cached.snapshot.clone());
                    }
                    let mut snap = (*cached.snapshot).clone();
                    snap.meta.read_only = read_only;
                    return Ok(Arc::new(snap));
                }
            }
        }

        let redactor = SecretRedactor::new();
        let (ctx, (doctor_ts, doctor_summary), exact_counts) = tokio::join!(
            Box::pin(self.build_snapshot_context(true)),
            self.resolve_snapshot_doctor_summary(&wd),
            self.exact_finding_counts(),
        );
        let ctx = ctx?;
        let (findings_pending_review, total_findings_in_db) = exact_counts?;
        let now = ctx.now;
        let paused = self.is_paused();

        // Incrementally hydrate new findings into collision engine ONCE before ranking & pivots.
        self.hydrate_collision_findings_incremental(&ctx.findings);

        let rankings = self.rank_targets_enriched_from_data(
            &ctx.programs,
            &ctx.deltas_by_prog,
            &ctx.assets_by_prog,
            now,
            50,
        );
        let auth_plan = self.footprint_batch_plan_from_data(
            &ctx.programs,
            &ctx.assets_by_prog,
            now,
            MAX_SNAPSHOT_FOOTPRINT_TARGETS,
        );
        let chain_analysis =
            Self::analyze_chains_from_graph(&ctx.chain_graph, &ctx.findings, false);
        let precomputed_cuts: BTreeMap<String, RemediationCutPlan> = chain_analysis
            .programs
            .iter()
            .map(|p| (p.program_id.clone(), p.remediation_cut_plan.clone()))
            .collect();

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

        // Aggregate Chaos stats directly from blob-less ChaosProgramSummary (#322 #4, #335).
        let mut total_tracked_hashes = 0_u64;
        for s in &ctx.chaos_summaries {
            total_tracked_hashes = total_tracked_hashes.saturating_add(s.last_count);
        }

        // Work queue breakdown & per-program stuck observations
        let mut wq = WorkQueueCounts::default();
        let mut dl_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut bo_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut overdue_bo_by_prog: BTreeMap<String, usize> = BTreeMap::new();
        let mut q_by_prog: BTreeMap<String, usize> = BTreeMap::new();

        for u in &ctx.work_units {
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

        let mut top_ev_by_prog: BTreeMap<String, f64> = BTreeMap::new();
        for r in &rankings {
            let slot = top_ev_by_prog
                .entry(r.entry.program_id.clone())
                .or_insert(0.0);
            if r.entry.breakdown.ev_per_pod_sec > *slot {
                *slot = r.entry.breakdown.ev_per_pod_sec;
            }
        }

        let mut waf_storms = Vec::new();
        let mut stuck_programs = Vec::new();
        let mut programs_active = 0_usize;
        let mut programs_paused = 0_usize;
        let mono_now = Instant::now();

        let prioritized_programs = self.prioritize_programs(
            &ctx.programs,
            &steering_map,
            Some(&ctx.findings_by_prog),
            Some(&top_ev_by_prog),
        );
        let mut program_rows =
            Vec::with_capacity(prioritized_programs.len().min(MAX_SNAPSHOT_PROGRAM_ROWS));

        for (idx, prog) in prioritized_programs.into_iter().enumerate() {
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
            let policy_max_rps = prog.policy.max_rps.max(0.05);
            let effective_rps_cap = st
                .rps_cap_override
                .map_or(policy_max_rps, |v| v.clamp(0.05, policy_max_rps));

            let mut waf_throttled_hosts = 0_usize;
            if idx < MAX_SNAPSHOT_PROGRAM_ROWS {
                for inc in prog
                    .includes
                    .iter()
                    .filter(|r| is_network_scannable_rule(r))
                    .take(16)
                {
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

            if idx < MAX_SNAPSHOT_PROGRAM_ROWS {
                let role_count = sessions_reg.available_role_count(&prog.program_id, None, now);
                let muted_assets: Vec<String> = st
                    .muted_assets
                    .iter()
                    .take(MAX_SNAPSHOT_MUTED_ASSETS)
                    .map(|a| redactor.redact_str(a).0)
                    .collect();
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
                    muted_assets,
                    top_ev_per_pod_sec: top_ev_by_prog
                        .get(&prog.program_id)
                        .copied()
                        .unwrap_or(0.0),
                });
            }
        }

        // Collision pivot scan on top recent hypotheses reusing shared `ctx.chain_graph`!
        let mut collision_pivots = Vec::new();
        for h in ctx.hypotheses.iter().take(12) {
            let res = self.evaluate_collision_candidate_with_graph(
                &CollisionCandidate::from_hypothesis(h),
                &ctx.chain_graph,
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

        let findings_for_snapshot: Vec<Finding> = ctx.findings.iter().take(100).cloned().collect();
        let hypotheses_for_snapshot: Vec<Hypothesis> =
            ctx.hypotheses.iter().take(100).cloned().collect();

        let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
            now_unix: now,
            watchdog: &wd,
            gatekeeper_telemetry: &gatekeeper_status.telemetry,
            tarpit_blocks,
            scorecard: &scorecard,
            findings: &findings_for_snapshot,
            stuck_programs: &stuck_programs,
            waf_storms: &waf_storms,
            auth_plan: &auth_plan,
            sessions: &sessions_list,
            collision_pivots: &collision_pivots,
            doctor: &doctor_summary,
        });
        let alert_counts = AlertCounts::from_alerts(&alerts);

        // Compute Frontiers 1–6 reusing the SINGLE `SnapshotContext` + `ctx.chain_graph` + `precomputed_cuts`!
        let race_summary = self.competition_race_from_data(
            &ctx.programs,
            &ctx.chaos_summaries,
            &ctx.deltas_by_prog,
            &ctx.findings_by_prog,
            None,
            None,
            now,
        );
        let posture_regressions = self.posture_drift_report(None).await.unwrap_or_default();
        let blast_radius = self
            .blast_radius_scan_from_data(
                &ctx.programs,
                &ctx.findings,
                &ctx.assets_by_prog,
                None,
                None,
                None,
                None,
                now,
            )
            .unwrap_or_default();
        let eig_policy_summary =
            self.policy_matrix_audit_from_data(&ctx.programs, &ctx.hypotheses, None, None, now);
        let shapley_clusters = self.chain_shapley_cluster_from_graph(
            &ctx.chain_graph,
            &ctx.findings,
            Some(&precomputed_cuts),
            None,
        );
        let fdr_certificate = Some(self.fleet_fdr_certificate_from_data(&ctx.hypotheses));
        let frontiers = FrontiersSnapshot {
            race_summary,
            posture_regressions,
            blast_radius,
            eig_policy_summary,
            shapley_clusters,
            fdr_certificate,
            compliance_stress: self.compliance_stress_summary(),
        };

        let recent_activity = self.recent_activity(MAX_SNAPSHOT_ACTIVITY_ENTRIES);
        let snapshot = ControlPlaneSnapshot {
            meta: ControlPlaneMeta {
                version: env!("CARGO_PKG_VERSION").to_owned(),
                profile: pod_profile_slug(self.config.profile).to_owned(),
                shard_index: self.config.shard.index,
                shard_total: self.config.shard.total,
                paused,
                read_only,
                generated_at_unix: now,
                zero_auto_submission_enforced: true,
                boot_id: self.boot_id.clone(),
            },
            watchdog: wd,
            alerts,
            alert_counts,
            overview: OverviewSummary {
                programs_total: ctx.programs.len(),
                programs_active,
                programs_paused,
                work_queue: wq,
                chaos: ChaosOverviewSummary {
                    tracked_programs: ctx.chaos_summaries.len(),
                    total_tracked_hashes,
                },
                findings_pending_review,
                pod_hours_saved: scorecard.pod_hours_saved,
                tarpit_blocks,
                total_programs_in_db: ctx.programs.len(),
                total_findings_in_db,
            },
            programs: program_rows,
            rankings,
            auth_lanes: AuthLanesSnapshot {
                plan: auth_plan,
                sessions: sessions_list,
            },
            hypotheses_and_collisions: HypothesesAndCollisionsSnapshot {
                hypotheses: hypotheses_for_snapshot,
                collision_pivots,
                chains_summary: ChainsSummary {
                    total_chains: chain_analysis.total_chains,
                    max_bayesian_sink_risk,
                    min_cut_node_count,
                },
            },
            findings_review: FindingsReviewSnapshot {
                findings: findings_for_snapshot,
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
            recent_activity,
        };

        let final_doc_ts = self
            .doctor_cache
            .lock()
            .as_ref()
            .map_or(doctor_ts, |(ts, _)| *ts);
        let final_key = SnapshotCacheKey {
            doctor_ts: final_doc_ts,
            ..key
        };
        let snapshot_arc = Arc::new(snapshot);
        *self.snapshot_cache.lock() = Some(CachedControlPlaneSnapshot {
            built_at: Instant::now(),
            key: final_key,
            snapshot: snapshot_arc.clone(),
        });

        Ok(snapshot_arc)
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
                        ScopeCandidate::Host { host: host.clone() },
                        host,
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
            redacted_evidence: format!("AWS {}", ["AKIA", "IOSFODNN7EXAMPLE"].concat()),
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
        let synth_aws = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        assert!(!findings_json.contains(&synth_aws));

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

        // #9: fast_doctor_fallback lists all 11 public siblings and NEVER fakes cvd_ready == true.
        let wd = state.watchdog.evaluate_once(None).await;
        let fallback = state.fast_doctor_fallback(wd);
        assert_eq!(fallback.ecosystem.tools.len(), 11);
        assert!(!fallback.ecosystem.tools.contains_key("proofrig"));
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
        assert_eq!(snap.gatekeeper_and_health.doctor.ecosystem_total, 11);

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

    struct StubActiveExecutor {
        captured_specs: Mutex<Vec<lodestone_core::CommandSpec>>,
    }

    #[async_trait::async_trait]
    impl CommandExecutor for StubActiveExecutor {
        async fn run(
            &self,
            spec: Trusted<lodestone_core::CommandSpec>,
            _cancel: CancellationToken,
        ) -> Result<lodestone_core::CommandResult, lodestone_core::StageError> {
            let inner = spec.into_inner();
            let bin = inner
                .program
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_owned();
            self.captured_specs.lock().push(inner);
            let lines = match bin.as_str() {
                "httpx" => vec![
                    r#"{"url":"https://api.acme.example/health","status_code":200,"tech":["nginx","openapi"]}"#.to_owned(),
                ],
                "tlsx" => vec![
                    r#"{"host":"api.acme.example","port":"443","tls_version":"tls13","subject_an":["api.acme.example","beta.acme.example"]}"#.to_owned(),
                ],
                "katana" => vec![
                    r#"{"request":{"endpoint":"https://api.acme.example/api/v2/users?id=1"}}"#.to_owned(),
                ],
                "naabu" => vec![
                    r#"{"host":"api.acme.example","ip":"93.184.216.34","port":8443}"#.to_owned(),
                ],
                "nuclei" => vec![
                    r#"{"template-id":"exposed-admin-panel","matcher-name":"status","matched-at":"https://api.acme.example/admin","info":{"name":"Admin Panel","severity":"high","classification":{"cwe-id":["CWE-306"]}}}"#.to_owned(),
                ],
                _ => Vec::new(),
            };
            Ok(lodestone_core::CommandResult {
                exit_code: Some(0),
                stdout_lines: lines,
                stderr_tail: String::new(),
                dropped_lines: 0,
                elapsed_ms: 2,
            })
        }
    }

    struct StubPublicDnsResolver;

    #[async_trait::async_trait]
    impl ProxyDnsResolver for StubPublicDnsResolver {
        async fn resolve(&self, _host: &str, _port: u16) -> std::io::Result<Vec<std::net::IpAddr>> {
            Ok(vec![std::net::IpAddr::V4(std::net::Ipv4Addr::new(
                93, 184, 216, 34,
            ))])
        }
    }

    #[tokio::test]
    async fn active_pd_stages_and_watchdog_and_gatekeeper_fail_closed_end_to_end() {
        let dir = tempdir().expect("tempdir");
        let bin_dir = dir.path().join("fake-pd-bins");
        std::fs::create_dir_all(&bin_dir).expect("mkdir bins");
        for bin_name in ["httpx", "tlsx", "katana", "naabu", "nuclei"] {
            let p = bin_dir.join(bin_name);
            std::fs::write(&p, "#!/bin/sh\nexit 0\n").expect("write stub");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod");
            }
        }
        let registry = BinaryRegistry::discover_in_dirs(
            vec![bin_dir],
            &["httpx", "tlsx", "katana", "naabu", "nuclei"],
        );
        let stub_exec = Arc::new(StubActiveExecutor {
            captured_specs: Mutex::new(Vec::new()),
        });

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data");
        cfg.runtime.enable_active_scanners = true;
        cfg.runtime.active_max_rps = 3.0;
        cfg.runtime.active_crawl_depth = 2;
        cfg.runtime.active_top_ports = 100;
        cfg.runtime.active_scan_tags = vec!["exposure".into()];
        cfg.runtime.active_scan_severities = vec!["medium".into(), "high".into()];

        let daemon = DaemonState::open_with_runtime_and_dns(
            cfg,
            stub_exec.clone(),
            registry,
            Arc::new(StubPublicDnsResolver),
        )
        .await
        .expect("open with runtime and dns");
        let prog = sample_program("hackerone:acme", "acme.example");
        daemon
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");

        let now = now_unix_secs();
        // Enqueue 4 active stages + 1 orphan work unit for missing program (#273 #4 fail-closed).
        let units = vec![
            WorkUnit {
                work_id: "act_http".into(),
                program_id: prog.program_id.clone(),
                asset_id: "https://api.acme.example".into(),
                stage: Stage::HttpTlsFingerprint,
                priority_score: 100.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            },
            WorkUnit {
                work_id: "act_crawl".into(),
                program_id: prog.program_id.clone(),
                asset_id: "https://api.acme.example".into(),
                stage: Stage::CrawlAndArtifactDiff,
                priority_score: 90.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            },
            WorkUnit {
                work_id: "act_port".into(),
                program_id: prog.program_id.clone(),
                asset_id: "api.acme.example".into(),
                stage: Stage::PortInventory,
                priority_score: 80.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            },
            WorkUnit {
                work_id: "act_nuclei".into(),
                program_id: prog.program_id.clone(),
                asset_id: "https://api.acme.example".into(),
                stage: Stage::TargetedDetection,
                priority_score: 70.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            },
            WorkUnit {
                work_id: "orphan_missing_prog".into(),
                program_id: "hackerone:deleted_program".into(),
                asset_id: "https://api.deleted.example".into(),
                stage: Stage::TargetedDetection,
                priority_score: 60.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            },
        ];
        daemon
            .store
            .enqueue_work_units(units)
            .await
            .expect("enqueue");

        // Run 5 cycles (Small2Gb max_external_procs == 1 per cycle) so all 5 work units process.
        for _ in 0..5 {
            let _ = daemon.run_single_cycle().await.expect("cycle");
        }

        // Verify httpx, katana, naabu, nuclei ran AND tlsx was NOT auto-invoked (#320 #1),
        // AND no proxy auth credentials leaked into CLI argv (#320 #3, #336).
        let specs = stub_exec.captured_specs.lock().clone();
        let invoked_bins: BTreeSet<String> = specs
            .iter()
            .filter_map(|s| {
                s.program
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(str::to_owned)
            })
            .collect();
        for expected in ["httpx", "katana", "naabu", "nuclei"] {
            assert!(
                invoked_bins.contains(expected),
                "expected active binary `{expected}` in {invoked_bins:?}"
            );
        }
        assert!(
            !invoked_bins.contains("tlsx"),
            "raw TCP tlsx MUST NOT be auto-invoked (#320 #1)"
        );
        for spec in &specs {
            assert!(
                !spec.args.iter().any(|a| a.contains("lodestone:")),
                "proxy credentials MUST NOT appear in argv: {:?}",
                spec.args
            );
        }

        // Verify active stage findings & assets persisted cleanly to SQLite.
        let persisted_findings = daemon
            .list_redacted_findings(Some(&prog.program_id), None, 20)
            .await
            .expect("findings");
        assert!(
            persisted_findings
                .iter()
                .any(|f| f.rule_id == "exposed-admin-panel"),
            "nuclei finding should be persisted"
        );
        let persisted_assets = daemon
            .store
            .list_assets(&prog.program_id, true, 50)
            .await
            .expect("assets");
        assert!(!persisted_assets.is_empty());

        // Verify orphan work unit with missing program failed CLOSED as CancelledScopeRevoked (#273 #4).
        let cancelled = daemon
            .store
            .list_work_units(
                Some("hackerone:deleted_program"),
                Some(WorkUnitStatus::CancelledScopeRevoked),
                10,
            )
            .await
            .expect("cancelled");
        assert_eq!(cancelled.len(), 1);
        assert_eq!(cancelled[0].work_id, "orphan_missing_prog");

        // Verify WatchdogChildGuard unregistered every child cleanly after completion.
        assert_eq!(daemon.watchdog.evaluate_once(None).await.active_children, 0);

        // Verify caplock wrap invocation wiring honors config.ecosystem.caplock_wrap_addr (#268 #2).
        let cap_inv = daemon
            .build_caplock_wrap_invocation(
                &dir.path().join("caplock.toml"),
                "http://127.0.0.1:8080",
                Some(5.0),
            )
            .expect("caplock wrap spec");
        assert!(cap_inv.args.iter().any(|a| a == "127.0.0.1:8788"));

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn gatekeeper_ledger_persists_continuous_chain_across_restarts() {
        let dir = tempdir().expect("tempdir");
        let data_dir = dir.path().join("gk-persist");

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = data_dir.clone();

        // Process 1: execute 2 steering evaluations (1 allow + 1 deny).
        let d1 = DaemonState::open(cfg.clone()).await.expect("open1");
        let prog = sample_program("hackerone:acme", "acme.example");
        d1.store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");
        let ok1 = d1
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::PauseProgram {
                    program_id: "hackerone:acme".into(),
                },
                reason: Some("proc1".into()),
            })
            .await
            .expect("pause");
        assert!(ok1.accepted);
        let deny1 = d1
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::PauseProgram {
                    program_id: "hackerone:nonexistent".into(),
                },
                reason: None,
            })
            .await
            .expect("deny unknown");
        assert!(!deny1.accepted);
        let snap1 = d1.gatekeeper_status_snapshot();
        assert_eq!(snap1.telemetry.total_evaluated, 2);
        assert_eq!(snap1.telemetry.allowed, 1);
        assert_eq!(snap1.telemetry.denied_scope, 1);
        assert!(snap1.receipt_chain_valid);
        let head1 = snap1.telemetry.chain_head_blake3.clone();
        d1.graceful_shutdown().await.expect("shutdown1");

        // Process 2: reopen same data_dir and confirm persisted counts, receipts, and continuous chaining!
        let d2 = DaemonState::open(cfg).await.expect("open2");
        let snap2 = d2.gatekeeper_status_snapshot();
        assert_eq!(snap2.telemetry.total_evaluated, 2);
        assert_eq!(snap2.telemetry.allowed, 1);
        assert_eq!(snap2.telemetry.denied_scope, 1);
        assert_eq!(snap2.telemetry.chain_head_blake3, head1);
        assert_eq!(snap2.recent_receipts.len(), 2);
        assert!(snap2.receipt_chain_valid);

        let ok2 = d2
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::ResumeProgram {
                    program_id: "hackerone:acme".into(),
                },
                reason: Some("proc2".into()),
            })
            .await
            .expect("resume");
        assert!(ok2.accepted);
        assert_eq!(ok2.receipt.seq, 2);
        assert_eq!(ok2.receipt.prev_receipt_blake3, head1);
        let snap3 = d2.gatekeeper_status_snapshot();
        assert_eq!(snap3.telemetry.total_evaluated, 3);
        assert!(snap3.receipt_chain_valid);
        assert!(lodestone_core::verify_receipt_chain(&snap3.recent_receipts));

        d2.graceful_shutdown().await.expect("shutdown2");
    }

    #[tokio::test]
    async fn prepare_cvd_draft_full_happy_path_and_fail_closed_guards_and_pivots() {
        let dir = tempdir().expect("tempdir");
        // Create an executable stub `bounty-studio.mjs` supporting all CvdHandoffPipeline commands.
        let stub_cli = dir.path().join("bounty-studio.mjs");
        let stub_js = r#"#!/usr/bin/env node
import fs from 'node:fs';
const args = process.argv.slice(2);
const cmd = args[0];
function flag(name) {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
}
if (cmd === '--version' || cmd === '-v') {
  console.log('1.4.0');
  process.exit(0);
}
if (cmd === 'import-sarif') {
  const out = flag('--out') || flag('-o');
  const dossier = { title: 'Demo Finding', severity: 'high', cwe: 'CWE-306', program: 'hackerone:acme' };
  if (out) fs.writeFileSync(out, JSON.stringify(dossier, null, 2));
  console.log(JSON.stringify({ ok: true, imported: 1 }));
  process.exit(0);
}
if (cmd === 'redact') {
  const out = flag('--out') || flag('-o');
  if (out) fs.writeFileSync(out, JSON.stringify({ title: 'Demo Finding', redacted: true }, null, 2));
  console.log(JSON.stringify({ ok: true, redacted_count: 0 }));
  process.exit(0);
}
if (cmd === 'lint') {
  console.log(JSON.stringify({
    schema: { valid: true, errors: [] },
    program: 'hackerone',
    programName: 'HackerOne',
    passed: true,
    strictPassed: true,
    errCount: 0,
    warnCount: 0,
    readiness: 100,
    findings: []
  }));
  process.exit(0);
}
if (cmd === 'manifest') {
  if (args.includes('--verify')) {
    console.log(JSON.stringify({
      valid: true,
      mismatches: [],
      computedBundleDigest: '0'.repeat(64)
    }));
  } else {
    const out = flag('--out') || flag('-o');
    if (out) fs.writeFileSync(out, JSON.stringify({ files: [] }, null, 2));
    console.log(JSON.stringify({ ok: true }));
  }
  process.exit(0);
}
if (cmd === 'render') {
  const out = flag('--out') || flag('-o');
  const md = '# Corroborated Vulnerability Report\n\nPending Human Review.\n';
  if (out) fs.writeFileSync(out, md);
  process.stdout.write(md);
  process.exit(0);
}
console.log(JSON.stringify({ ok: true }));
"#;
        std::fs::write(&stub_cli, stub_js).expect("write stub mjs");

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data");
        cfg.ecosystem.bounty_studio_cli = stub_cli;
        // Also exercise legacy Tier-3 openai_compat_url fail-closed fallback on open (#268 #8).
        cfg.ai.allow_remote_tier3 = true;
        cfg.ai.openai_compat_url = Some("http://127.0.0.1:18080".into());

        let daemon = DaemonState::open(cfg).await.expect("open");
        let prog = sample_program("hackerone:acme", "acme.example");
        daemon
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");

        // Empty-scope program must fail closed in export_program_policies (#273 #4).
        let mut empty_prog = prog.clone();
        empty_prog.program_id = "hackerone:empty".into();
        empty_prog.includes.clear();
        lodestone_scope::finalize_program_record(&mut empty_prog).expect("finalize");
        daemon
            .store
            .scope_snapshot_swap(empty_prog, Vec::new(), Vec::new())
            .await
            .expect("swap empty");
        assert!(daemon
            .export_program_policies("hackerone:empty", &dir.path().join("empty-out"))
            .await
            .is_err());

        let now = now_unix_secs();
        // Finding for missing program -> fail closed (#273 #4).
        let orphan_finding = Finding {
            finding_key: "fk_orphan_missing_prog".into(),
            program_id: "hackerone:ghost".into(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://api.ghost.example/admin".into(),
            rule_id: "r1".into(),
            matcher_name: "m1".into(),
            title: "Orphan".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-306".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(orphan_finding)
            .await
            .expect("insert orphan");
        assert!(daemon
            .prepare_cvd_draft("fk_orphan_missing_prog", &dir.path().join("cvd-orphan"))
            .await
            .is_err());

        // Finding with out-of-scope target_url inside valid program -> fail closed (#273 #4).
        let oos_finding = Finding {
            finding_key: "fk_oos_target".into(),
            program_id: prog.program_id.clone(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://evil.other.example/admin".into(),
            rule_id: "r1".into(),
            matcher_name: "m1".into(),
            title: "OOS".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-306".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(oos_finding)
            .await
            .expect("insert oos");
        assert!(daemon
            .prepare_cvd_draft("fk_oos_target", &dir.path().join("cvd-oos"))
            .await
            .is_err());

        // Valid in-scope corroborated finding -> full happy-path prepare_cvd_draft (when node exists)!
        let good_finding = Finding {
            finding_key: "fk_good_cvd".into(),
            program_id: prog.program_id.clone(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://api.acme.example/api/v2/export".into(),
            rule_id: "missing-auth".into(),
            matcher_name: "m1".into(),
            title: "Missing Auth on Export".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-306".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "GET /api/v2/export returned 200".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(good_finding.clone())
            .await
            .expect("insert good");
        if lodestone_bridges::resolve_node_path().is_file() {
            let pkg = daemon
                .prepare_cvd_draft("fk_good_cvd", &dir.path().join("cvd-good"))
                .await
                .expect("prepare_cvd_draft happy path");
            assert_eq!(pkg.final_status, FindingStatus::PendingHumanReview);
            assert!(!pkg.auto_submitted);
            let stored = daemon
                .store
                .get_finding("fk_good_cvd")
                .await
                .expect("get")
                .expect("exists");
            assert_eq!(stored.status, FindingStatus::PendingHumanReview);
        }

        // Exercise ForceNonCollidingPivot on finding, hypothesis, and ad-hoc source (#268 #8).
        let hyp = Hypothesis::new(
            &prog.program_id,
            "https://api.acme.example/api/v2/export",
            "CWE-306",
            0.6,
            8,
        );
        let hyp_id = hyp.id.clone();
        daemon
            .store
            .upsert_hypothesis(hyp)
            .await
            .expect("upsert hyp");
        daemon
            .transfer
            .lock()
            .hydrate_stack_priors(vec![lodestone_valuation::StackCwePrior {
                stack: "web".into(),
                cwe_id: "CWE-639".into(),
                probability: 0.75,
                median_payout_usd: 5_000.0,
                prior_art_density: 0.15,
                sample_count: 20,
            }]);
        for src_id in ["fk_good_cvd", hyp_id.as_str(), "adhoc_src_1"] {
            let pivot_out = daemon
                .apply_steering(SteeringCommand {
                    actor: "cli".into(),
                    action: SteeringAction::ForceNonCollidingPivot {
                        program_id: prog.program_id.clone(),
                        source_id: src_id.to_owned(),
                    },
                    reason: Some("pivot test".into()),
                })
                .await
                .expect("pivot");
            assert!(pivot_out.accepted);
        }

        // Exercise steering fail-closed validation on NaN / <= 0 / roles > 2 (#267 #12).
        for bad_action in [
            SteeringAction::BoostPriority {
                program_id: prog.program_id.clone(),
                multiplier: f64::NAN,
                pin_fast_lane: false,
            },
            SteeringAction::BoostPriority {
                program_id: prog.program_id.clone(),
                multiplier: 0.0,
                pin_fast_lane: false,
            },
            SteeringAction::SetRpsCap {
                program_id: prog.program_id.clone(),
                max_rps: 0.0,
            },
            SteeringAction::SetRpsCap {
                program_id: prog.program_id.clone(),
                max_rps: f64::INFINITY,
            },
            SteeringAction::MarkTestAccountsProvisioned {
                program_id: prog.program_id.clone(),
                asset_canonical: None,
                role_count: 5,
                role_labels: Vec::new(),
                expires_at_unix: None,
            },
        ] {
            assert!(
                daemon
                    .apply_steering(SteeringCommand {
                        actor: "cli".into(),
                        action: bad_action,
                        reason: None,
                    })
                    .await
                    .is_err(),
                "invalid steering parameter must fail closed"
            );
        }

        // Exercise contains_raw_secret_or_control with runtime-assembled `_`-delimited secrets & 32 underscores.
        let aws_tok = format!("{}{}", "AKIA", "IOSFODNN7EXAMPLE");
        let gh_tok = format!("{}{}", "ghp_", "0123456789abcdef0123456789abcdef0123");
        assert!(contains_raw_secret_or_control(&format!(
            "prefix_{aws_tok}_suffix"
        )));
        assert!(contains_raw_secret_or_control(&format!("foo_{gh_tok}")));
        let benign_32 = (0..32)
            .map(|i| format!("seg{i:02}"))
            .collect::<Vec<_>>()
            .join("_");
        let t0 = Instant::now();
        assert!(!contains_raw_secret_or_control(&benign_32));
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "32-underscore benign string must stay O(n)"
        );

        // Exercise import_sync_bundle & sync_chaos regular-file guard (#273 #19).
        assert!(daemon
            .import_sync_bundle(dir.path(), &"00".repeat(32))
            .await
            .is_err());
        assert!(daemon.sync_chaos(true, Some(dir.path())).await.is_err());

        // Exercise policy_matrix_audit fallback solver specs (#268 #8).
        daemon.observe_role_policy(
            "hackerone:unseeded_solver_only",
            &PolicyObservation {
                role_id: "viewer".into(),
                tenant_id: Some("tenant_a".into()),
                declared_privilege_rank: Some(10),
                resource_template: "/api/v1/items/{id}".into(),
                verb: lodestone_valuation::PolicyVerb::Get,
                state: lodestone_valuation::PolicyCellState::Allow,
                resource_owner_tenant: Some("tenant_a".into()),
                has_tenant_scope_predicate: true,
                openapi_security_schemes: Vec::new(),
                observed_structural_hash: Some(0x1111),
                expected_finding_ev_usd: 1_000.0,
            },
        );
        let fallback_pm = daemon
            .policy_matrix_audit(Some("hackerone:unseeded_solver_only"))
            .await
            .expect("fallback pm");
        assert_eq!(fallback_pm.len(), 1);

        // Exercise sibling bridge dispatch fail-closed on missing/OOS program.
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::IronforgeScan {
                program_id: prog.program_id.clone(),
                repo_slug: "github.com/other/unauthorized".into(),
                repo_path: dir.path().to_path_buf(),
                sarif_out: None,
            })
            .await
            .is_err());

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn control_plane_snapshot_ttl_cache_invalidation_and_scale_perf() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Standard4Gb);
        cfg.data_dir = dir.path().join("perf-data");
        let daemon = DaemonState::open(cfg).await.expect("open");

        // Warm doctor cache so measurement isolates control_plane_snapshot DB + engine cost.
        let wd = daemon.watchdog.evaluate_once(None).await;
        let fallback = daemon.fast_doctor_fallback(wd);
        *daemon.doctor_cache.lock() = Some((now_unix_secs(), fallback));

        let now = now_unix_secs();
        // Exact #275 #2 scale: 50 programs, 2,000 assets, 500 findings, 200 hypotheses, 500 work units, 50x10k Chaos.
        for p_idx in 0..50_usize {
            let pid = format!("hackerone:perf_{p_idx:02}");
            let domain = format!("perf{p_idx:02}.example");
            let prog = sample_program(&pid, &domain);
            daemon
                .store
                .scope_snapshot_swap(prog, Vec::new(), Vec::new())
                .await
                .expect("swap");

            let assets: Vec<AssetRecord> = (0..40)
                .map(|a_idx| {
                    let host = format!("svc{a_idx:02}.api.{domain}");
                    AssetRecord {
                        asset_id: AssetRecord::deterministic_id(&pid, &host),
                        program_id: pid.clone(),
                        canonical_value: host,
                        asset_kind: "fqdn".into(),
                        scope_distance: 0,
                        hop_depth: 0,
                        active: true,
                        first_seen_at: now - 3600,
                        last_seen_at: now,
                        metadata_json: "{}".into(),
                        updated_at: now,
                    }
                })
                .collect();
            daemon
                .store
                .upsert_assets(assets)
                .await
                .expect("bulk assets");

            let c_state = ChaosProgramState {
                program_id: pid.clone(),
                chaos_name: format!("perf_{p_idx:02}"),
                chaos_url: format!("https://chaos-data.projectdiscovery.io/perf_{p_idx:02}.zip"),
                etag: None,
                last_modified: None,
                last_updated: "2026-12-30".into(),
                last_count: 10_000,
                seen_hashes_zblob: Vec::new(),
                updated_at: now,
            };
            daemon
                .store
                .swap_chaos_program_state(c_state)
                .await
                .expect("chaos state");

            for f_idx in 0..10 {
                let f = Finding {
                    finding_key: format!("fk_{p_idx}_{f_idx}"),
                    program_id: pid.clone(),
                    platform: lodestone_core::Platform::HackerOne,
                    target_url: format!("https://svc{f_idx:02}.api.{domain}/api/v1/admin"),
                    rule_id: "perf-rule".into(),
                    matcher_name: "m".into(),
                    title: format!("Perf Finding {p_idx}-{f_idx}"),
                    severity: FindingSeverity::Medium,
                    status: FindingStatus::Candidate,
                    cwe_id: Some("CWE-200".into()),
                    cve_id: None,
                    cvss_vector: None,
                    cvss_score: Some(5.0),
                    redacted_evidence: "evidence".into(),
                    oracle_receipt: None,
                    duplicate_risk: None,
                    first_seen_unix: now,
                    last_seen_unix: now,
                };
                daemon
                    .store
                    .insert_finding_dedupe(f)
                    .await
                    .expect("finding");
            }
            for h_idx in 0..4 {
                let h = Hypothesis::new(
                    &pid,
                    format!("https://svc{h_idx:02}.api.{domain}/api/v1/admin"),
                    "CWE-200",
                    0.5,
                    8,
                );
                daemon.store.upsert_hypothesis(h).await.expect("hyp");
            }
            let units: Vec<WorkUnit> = (0..10)
                .map(|w_idx| WorkUnit {
                    work_id: format!("wu_{p_idx:02}_{w_idx:02}"),
                    program_id: pid.clone(),
                    asset_id: format!("svc{w_idx:02}.api.{domain}"),
                    stage: Stage::PassiveRecon,
                    priority_score: 10.0,
                    status: WorkUnitStatus::Queued,
                    attempt_count: 0,
                    max_attempts: 3,
                    leased_by: None,
                    lease_expires_at: None,
                    resume_at_unix: None,
                    checkpoint_json: None,
                    created_at_unix: now,
                    updated_at_unix: now,
                })
                .collect();
            daemon
                .store
                .enqueue_work_units(units)
                .await
                .expect("bulk work units");
        }

        // Run #1 (cold snapshot build on 50p/2000a/500f/200h/500w/500k Chaos)
        let t_cold = Instant::now();
        let s1 = daemon.control_plane_snapshot(false).await.expect("snap1");
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(s1.overview.programs_total, 50);
        assert_eq!(s1.overview.chaos.total_tracked_hashes, 500_000);
        assert_eq!(s1.overview.work_queue.queued, 500);

        // Run #2 (steady-state Arc TTL cache hit -> zero deep-clone on same read_only, < 100ms CI-safe #321 #2!)
        let arc1 = daemon
            .control_plane_snapshot_arc(false)
            .await
            .expect("arc1");
        let t_warm = Instant::now();
        let arc2 = daemon
            .control_plane_snapshot_arc(false)
            .await
            .expect("arc2");
        assert!(
            Arc::ptr_eq(&arc1, &arc2),
            "warm Arc TTL hit must share pointer"
        );
        let s2 = daemon.control_plane_snapshot(true).await.expect("snap2");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        assert!(s2.meta.read_only);
        assert!(
            t_warm.elapsed() < Duration::from_millis(100),
            "warm TTL cache hit took {warm_ms:.2} ms"
        );

        // Mutation immediately invalidates cache!
        daemon.pause();
        let t_after_mut = Instant::now();
        let s3 = daemon.control_plane_snapshot(false).await.expect("snap3");
        let after_mut_ms = t_after_mut.elapsed().as_secs_f64() * 1000.0;
        assert!(s3.meta.paused);

        // Lightweight dedicated fast paths (cold) work cleanly.
        daemon.invalidate_snapshot_cache();
        let t_frontiers = Instant::now();
        let frontiers = daemon.frontiers_snapshot().await.expect("frontiers");
        let frontiers_ms = t_frontiers.elapsed().as_secs_f64() * 1000.0;
        assert!(frontiers.blast_radius.auto_submit_prohibited);

        daemon.invalidate_snapshot_cache();
        let t_alerts = Instant::now();
        let alerts = daemon.alerts_snapshot().await.expect("alerts");
        let alerts_ms = t_alerts.elapsed().as_secs_f64() * 1000.0;
        assert!(!alerts.iter().any(|a| {
            a.kind == crate::control_plane::AlertKind::DependencyDegraded
                && a.title.contains("probing")
        }));
        eprintln!(
            "PERF #275#2 (50p/2000a/500f/200h/500w/500k Chaos): cold={cold_ms:.2}ms warm={warm_ms:.2}ms after_mut={after_mut_ms:.2}ms frontiers_cold={frontiers_ms:.2}ms alerts_cold={alerts_ms:.2}ms"
        );

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sibling_bridges_all_8_variants_happy_and_fail_closed_paths() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().expect("tempdir");
        let suite = dir.path().join("suite");

        // 1. Mock ironforge, shearwall, caisson executable scripts.
        for (tool, body) in [
            (
                "ironforge",
                "#!/bin/sh\necho '{\"tool\":\"ironforge\",\"findings\":[]}'\n",
            ),
            (
                "shearwall",
                "#!/bin/sh\necho '{\"tool\":\"shearwall\",\"ok\":true}'\n",
            ),
            (
                "caisson",
                "#!/bin/sh\necho '{\"tool\":\"caisson\",\"verified\":true}'\n",
            ),
        ] {
            let p = suite.join(tool).join("target").join("release").join(tool);
            std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
            std::fs::write(&p, body).expect("write mock bin");
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }

        // 2. Mock metamorph.py
        let meta_py = suite
            .join("metamorph")
            .join("skills")
            .join("metamorph")
            .join("scripts")
            .join("metamorph.py");
        std::fs::create_dir_all(meta_py.parent().expect("parent")).expect("mkdir");
        std::fs::write(
            &meta_py,
            "import json\nprint(json.dumps({'tool': 'metamorph', 'exported': True}))\n",
        )
        .expect("write metamorph");

        // 3. Mock boresight python module (`python3 -m boresight.cli ...`)
        let bs_pkg = suite.join("boresight").join("backend").join("boresight");
        std::fs::create_dir_all(&bs_pkg).expect("mkdir boresight");
        std::fs::write(bs_pkg.join("__init__.py"), "").expect("init");
        std::fs::write(
            bs_pkg.join("cli.py"),
            "import json\nprint(json.dumps({'tool': 'boresight', 'hits': [{'id': 'r1'}]}))\n",
        )
        .expect("cli");

        // 4. Mock L.A.Z.A.R.U.S. python module (`python3 -m harness.scope verify ...`)
        let laz_pkg = suite.join("L.A.Z.A.R.U.S.").join("harness");
        std::fs::create_dir_all(&laz_pkg).expect("mkdir lazarus");
        std::fs::write(laz_pkg.join("__init__.py"), "").expect("init");
        std::fs::write(laz_pkg.join("scope.py"), "print('scope verified ok')\n").expect("scope");

        // 5. Mock bounty-report-studio ES module
        let studio_cli = suite
            .join("bounty-report-studio")
            .join("cli")
            .join("bounty-studio.mjs");
        std::fs::create_dir_all(studio_cli.parent().expect("parent")).expect("mkdir studio");
        std::fs::write(
            &studio_cli,
            r#"import fs from 'node:fs';
const args = process.argv.slice(2);
const cmd = args[0] || '';
function flag(name) {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
}
if (cmd === 'import-sarif') {
  const out = flag('--out') || flag('-o');
  if (out) fs.writeFileSync(out, JSON.stringify({ title: 'Stub', severity: 'high' }));
  console.log(JSON.stringify({ ok: true, imported: 1 }));
} else if (cmd === 'redact') {
  const out = flag('--out') || flag('-o');
  if (out) fs.writeFileSync(out, JSON.stringify({ title: 'Stub', redacted: true }));
  console.log(JSON.stringify({ ok: true, redacted_count: 0 }));
} else if (cmd === 'lint') {
  console.log(JSON.stringify({
    schema: { valid: true, errors: [] },
    program: 'hackerone',
    programName: 'HackerOne',
    passed: true,
    strictPassed: true,
    errCount: 0,
    warnCount: 0,
    readiness: 100,
    findings: []
  }));
} else if (cmd === 'manifest') {
  if (args.includes('--verify')) {
    console.log(JSON.stringify({ valid: true, mismatches: [], computedBundleDigest: '0'.repeat(64) }));
  } else {
    const out = flag('--out') || flag('-o');
    if (out) fs.writeFileSync(out, JSON.stringify({ files: [] }));
    console.log(JSON.stringify({ ok: true }));
  }
} else if (cmd === 'render') {
  const out = flag('--out') || flag('-o');
  const md = '# Stub Report\n';
  if (out) fs.writeFileSync(out, md);
  process.stdout.write(md);
} else {
  console.log(JSON.stringify({ ok: true }));
}
"#,
        )
        .expect("write studio");

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data");
        cfg.ecosystem.suite_root = suite.clone();
        cfg.ecosystem.bounty_studio_cli = studio_cli;
        cfg.ecosystem.boresight_data_dir = Some(dir.path().join("bs-data"));
        cfg.ecosystem.boresight_db = Some(dir.path().join("bs-data").join("boresight.db"));
        let daemon = DaemonState::open(cfg).await.expect("open");

        let mut prog = sample_program("hackerone:bridges", "bridges.example");
        prog.includes.push(lodestone_core::ScopeRule {
            rule_id: "repo1".into(),
            kind: AssetKind::SourceRepo {
                host: "github.com".into(),
                org: "acme".into(),
                repo: "webapp".into(),
            },
            raw_identifier: "github.com/acme/webapp".into(),
            canonical: "github.com/acme/webapp".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: Some("critical".into()),
            instruction: None,
        });
        daemon
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");

        let now = now_unix_secs();
        let finding = Finding {
            finding_key: "fk_bridge_cvd".into(),
            program_id: prog.program_id.clone(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://app.bridges.example/api/v1/export".into(),
            rule_id: "authz-bridge".into(),
            matcher_name: "m".into(),
            title: "Bridge CVD Finding".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "Clean redacted bridge evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(finding)
            .await
            .expect("finding");

        let dummy_file = dir.path().join("input.json");
        std::fs::write(&dummy_file, "{}").expect("dummy");
        let allow_txt = dir.path().join("allow.txt");
        std::fs::write(&allow_txt, "bridges.example\n").expect("allow");
        let wasm_file = dir.path().join("declassifier.wasm");
        std::fs::write(&wasm_file, b"\0asm\x01\0\0\0").expect("wasm");
        let out_dir = dir.path().join("out");
        std::fs::create_dir_all(&out_dir).expect("mkdir out");

        // Exercise ALL 8 SiblingBridgeRequest variants!
        let r1 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::BoresightPriorArt {
                program_id: prog.program_id.clone(),
                query: "graphql".into(),
                limit: 5,
            })
            .await
            .expect("boresight");
        assert_eq!(r1.tool, "boresight");
        assert!(!r1.gatekeeper_receipt_blake3.is_empty());

        let r2 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::MetamorphExport {
                program_id: prog.program_id.clone(),
                dossier_path: dummy_file.clone(),
                target: lodestone_bridges::MetamorphExportTarget::Boresight,
                out_path: out_dir.join("meta.out"),
            })
            .await
            .expect("metamorph");
        assert_eq!(r2.tool, "metamorph");

        let r3 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::IronforgeScan {
                program_id: prog.program_id.clone(),
                repo_slug: "Repo:github.com/acme/webapp".into(),
                repo_path: dir.path().to_path_buf(),
                sarif_out: Some(out_dir.join("iron.sarif")),
            })
            .await
            .expect("ironforge mixed-case Repo: prefix (#320 #34)");
        assert_eq!(r3.tool, "ironforge");

        let r4 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::ShearwallExportSuite {
                program_id: prog.program_id.clone(),
                out_dir: out_dir.join("sw"),
                target_dir: None,
                profile: Some("strict".into()),
            })
            .await
            .expect("shearwall export");
        assert_eq!(r4.tool, "shearwall");

        let r5 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::ShearwallAttackSim {
                program_id: prog.program_id.clone(),
                target_dir: None,
                profile: Some("strict".into()),
            })
            .await
            .expect("shearwall sim");
        assert_eq!(r5.tool, "shearwall");

        let r6 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::CaissonVerifyDeclassifier {
                program_id: prog.program_id.clone(),
                manifest_path: dummy_file.clone(),
                wasm_path: wasm_file,
                pubkey: "00".repeat(32),
            })
            .await
            .expect("caisson");
        assert_eq!(r6.tool, "caisson");

        // LazarusVerifyScope MUST reject non-LAZARUS_* env names and unset/empty LAZARUS_* keys (#320 #34)!
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::LazarusVerifyScope {
                program_id: prog.program_id.clone(),
                allow_txt: allow_txt.clone(),
                scope_key_env: Some("OPENAI_API_KEY".into()),
            })
            .await
            .is_err());
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::LazarusVerifyScope {
                program_id: prog.program_id.clone(),
                allow_txt: allow_txt.clone(),
                scope_key_env: Some("LAZARUS_UNSET_TEST_KEY_999".into()),
            })
            .await
            .is_err());
        assert_eq!(
            resolve_lazarus_scope_key_with("LAZARUS_SCOPE_KEY", |_| Some("hmac-secret".into()))
                .expect("allowlisted LAZARUS_* key")
                .as_str(),
            "hmac-secret"
        );
        assert!(resolve_lazarus_scope_key_with("PATH", |_| Some("/usr/bin".into())).is_err());
        assert!(resolve_lazarus_scope_key_with("LAZARUS_EMPTY", |_| Some("   ".into())).is_err());
        let direct_laz = daemon
            .ecosystem
            .lazarus
            .scope_verify(&allow_txt, "test-hmac-key")
            .await
            .expect("direct lazarus verify");
        assert!(direct_laz.verified);

        let r8 = daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::BountyReportStudioCvd {
                program_id: prog.program_id.clone(),
                finding_key: "fk_bridge_cvd".into(),
                out_dir: out_dir.join("cvd"),
            })
            .await
            .expect("bounty studio cvd");
        assert_eq!(r8.tool, "bounty-report-studio");

        // Fail-closed: BountyReportStudioCvd MUST reject finding belonging to another program (#320 #34).
        let other_prog = sample_program("hackerone:other_bridge", "otherbridge.example");
        daemon
            .store
            .scope_snapshot_swap(other_prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap other");
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::BountyReportStudioCvd {
                program_id: other_prog.program_id.clone(),
                finding_key: "fk_bridge_cvd".into(),
                out_dir: out_dir.join("cvd-cross"),
            })
            .await
            .is_err());

        // Fail-closed: program with empty includes must reject every bridge variant cleanly.
        let mut empty_prog = sample_program("hackerone:empty_bridge", "empty.example");
        empty_prog.includes.clear();
        daemon
            .store
            .scope_snapshot_swap(empty_prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap empty");
        for req in [
            SiblingBridgeRequest::BoresightPriorArt {
                program_id: empty_prog.program_id.clone(),
                query: "xss".into(),
                limit: 3,
            },
            SiblingBridgeRequest::MetamorphExport {
                program_id: empty_prog.program_id.clone(),
                dossier_path: dummy_file.clone(),
                target: lodestone_bridges::MetamorphExportTarget::Boresight,
                out_path: out_dir.join("x.out"),
            },
            SiblingBridgeRequest::ShearwallExportSuite {
                program_id: empty_prog.program_id.clone(),
                out_dir: out_dir.join("sw2"),
                target_dir: None,
                profile: None,
            },
            SiblingBridgeRequest::CaissonVerifyDeclassifier {
                program_id: empty_prog.program_id.clone(),
                manifest_path: dummy_file.clone(),
                wasm_path: dummy_file.clone(),
                pubkey: "00".repeat(32),
            },
            SiblingBridgeRequest::LazarusVerifyScope {
                program_id: empty_prog.program_id.clone(),
                allow_txt,
                scope_key_env: None,
            },
            SiblingBridgeRequest::BountyReportStudioCvd {
                program_id: empty_prog.program_id.clone(),
                finding_key: "missing_fk".into(),
                out_dir: out_dir.join("cvd2"),
            },
        ] {
            assert!(daemon.dispatch_sibling_bridge(req).await.is_err());
        }

        // Fail-closed: missing program rejected.
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::BoresightPriorArt {
                program_id: "hackerone:does_not_exist".into(),
                query: "ssrf".into(),
                limit: 3,
            })
            .await
            .is_err());

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn steering_pivots_helpers_work_states_waf_stads_and_tier2_asmie_coverage() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().expect("tempdir");

        // 1. Exercise Tier 1.5 Laya + Tier 2 ASMIE CLI + Tier 2 loopback OpenAI-compat wiring.
        let suite = dir.path().join("ai-suite");
        let asmie_bin = suite
            .join("asmie")
            .join("target")
            .join("release")
            .join("asmie-cli");
        std::fs::create_dir_all(asmie_bin.parent().expect("parent")).expect("mkdir");
        std::fs::write(&asmie_bin, "#!/bin/sh\necho '{}'\n").expect("asmie bin");
        std::fs::set_permissions(&asmie_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        let model_file = dir.path().join("model.gguf");
        std::fs::write(&model_file, b"GGUF").expect("model");

        let mut cfg_asmie = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg_asmie.data_dir = dir.path().join("data-asmie");
        cfg_asmie.ecosystem.suite_root = suite;
        cfg_asmie.ai.enable_tier15_laya = true;
        cfg_asmie.ai.enable_tier2_asmie = true;
        cfg_asmie.ai.asmie_model_path = Some(model_file);
        let d_asmie = DaemonState::open(cfg_asmie).await.expect("open asmie");
        d_asmie.graceful_shutdown().await.expect("shutdown asmie");

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data-main");
        cfg.ai.openai_compat_url = Some("http://127.0.0.1:18080/v1".into());
        cfg.ai.openai_compat_model = Some("test-slm".into());
        let daemon = DaemonState::open(cfg).await.expect("open main");

        let now = now_unix_secs();

        // 2. Policy matrix fallback with non-empty role_policies when programs table is empty.
        daemon.observe_role_policy(
            "hackerone:orphan_policy",
            &PolicyObservation {
                role_id: "viewer".into(),
                tenant_id: Some("tenant_a".into()),
                declared_privilege_rank: Some(10),
                resource_template: "/api/v1/profile".into(),
                verb: lodestone_valuation::PolicyVerb::Get,
                state: lodestone_valuation::PolicyCellState::Allow,
                resource_owner_tenant: Some("tenant_a".into()),
                has_tenant_scope_predicate: true,
                openapi_security_schemes: Vec::new(),
                observed_structural_hash: Some(0x2222),
                expected_finding_ev_usd: 1_000.0,
            },
        );
        let pm_all = daemon.policy_matrix_audit(None).await.expect("pm all");
        assert_eq!(pm_all.len(), 1);
        let pm_one = daemon
            .policy_matrix_audit(Some("hackerone:orphan_policy"))
            .await
            .expect("pm one");
        assert_eq!(pm_one.len(), 1);

        // 3. Seed program + colliding finding so ForceNonCollidingPivot produces real pivots!
        let prog = sample_program("hackerone:pivotprog", "pivotprog.example");
        daemon
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");
        let dup_finding = Finding {
            finding_key: "fk_pivot_dup".into(),
            program_id: prog.program_id.clone(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://app.pivotprog.example/api/v1/users".into(),
            rule_id: "xss-reflected".into(),
            matcher_name: "m".into(),
            title: "Reflected XSS in /api/v1/users".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(6.1),
            redacted_evidence: "Clean proof".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(dup_finding.clone())
            .await
            .expect("finding");

        // Hydrate TransferPriorEngine lateral stack priors so evaluate_collision_candidate_with_graph
        // synthesizes BoresightLateralHint pivots (covering L4509-4517 and L5044-5134!).
        {
            let mut transfer = daemon.transfer.lock();
            for stack in [
                "web",
                "api",
                "users",
                "pivotprog.example",
                "app.pivotprog.example",
                "denypiv.example",
                "blocked.external.example",
            ] {
                transfer.hydrate_stack_priors(vec![lodestone_valuation::StackCwePrior {
                    stack: stack.into(),
                    cwe_id: "CWE-639".into(),
                    probability: 0.85,
                    median_payout_usd: 7_500.0,
                    prior_art_density: 0.1,
                    sample_count: 25,
                }]);
            }
        }

        // Seed matching PriorArtRecord so CollisionAvoidanceEngine returns HighCollisionDuplicate
        // with non-empty non-colliding pivots (covering L5044-5134 happy + Gatekeeper-denied paths!).
        {
            let mut coll = daemon.collision.lock();
            coll.ingest_prior_art(lodestone_evidence::PriorArtRecord {
                report_id: "h1:900001".into(),
                source: lodestone_evidence::PriorArtSource::BoresightH1,
                program_slug: prog.program_id.clone(),
                cwe_id: Some("CWE-79".into()),
                component: "web".into(),
                endpoint_template: "/api/v1/users".into(),
                title: "Reflected XSS in /api/v1/users".into(),
                root_cause_tokens: vec!["reflected".into(), "xss".into(), "users".into()],
                latent_vec_64: None,
                disclosed_at_unix: now - 3600,
            });
            coll.ingest_prior_art(lodestone_evidence::PriorArtRecord {
                report_id: "h1:900002".into(),
                source: lodestone_evidence::PriorArtSource::BoresightH1,
                program_slug: "hackerone:deny_pivot".into(),
                cwe_id: Some("CWE-79".into()),
                component: "web".into(),
                endpoint_template: "/api/v1/users".into(),
                title: "Reflected XSS in /api/v1/users".into(),
                root_cause_tokens: vec!["reflected".into(), "xss".into(), "users".into()],
                latent_vec_64: None,
                disclosed_at_unix: now - 3600,
            });
        }

        // Trigger ForceNonCollidingPivot against the finding -> enqueues pivot WorkUnit + Hypothesis!
        let pv_out = daemon
            .apply_steering(crate::control_plane::SteeringCommand {
                actor: "test".into(),
                action: crate::control_plane::SteeringAction::ForceNonCollidingPivot {
                    program_id: prog.program_id.clone(),
                    source_id: "fk_pivot_dup".into(),
                },
                reason: Some("pivot off crowded xss".into()),
            })
            .await
            .expect("pivot steer");
        assert!(pv_out.accepted, "pivot accepted: {}", pv_out.message);
        assert!(
            pv_out.message.contains("Enqueued non-colliding pivot"),
            "expected pivot enqueue message, got: {}",
            pv_out.message
        );

        // Also test ForceNonCollidingPivot denied by Gatekeeper when pivot URL path is outside UrlPrefix!
        let mut denied_prog = sample_program("hackerone:deny_pivot", "denypiv.example");
        denied_prog.includes = vec![lodestone_core::ScopeRule {
            rule_id: "inc_prefix_only".into(),
            kind: AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "denypiv.example".into(),
                port: None,
                path_prefix: "/allowed-only".into(),
            },
            raw_identifier: "https://denypiv.example/allowed-only".into(),
            canonical: "https://denypiv.example/allowed-only".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: Some("high".into()),
            instruction: None,
        }];
        lodestone_scope::finalize_program_record(&mut denied_prog).expect("finalize denied");
        daemon
            .store
            .scope_snapshot_swap(denied_prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap denied");
        let denied_finding = Finding {
            finding_key: "fk_deny_piv".into(),
            program_id: denied_prog.program_id.clone(),
            target_url: "https://denypiv.example/api/v1/users".into(),
            ..dup_finding.clone()
        };
        daemon
            .store
            .insert_finding_dedupe(denied_finding)
            .await
            .expect("denied finding");
        let deny_pv_out = daemon
            .apply_steering(crate::control_plane::SteeringCommand {
                actor: "test".into(),
                action: crate::control_plane::SteeringAction::ForceNonCollidingPivot {
                    program_id: denied_prog.program_id.clone(),
                    source_id: "fk_deny_piv".into(),
                },
                reason: None,
            })
            .await
            .expect("deny pivot outcome");
        assert!(
            !deny_pv_out.accepted,
            "Excluded pivot target must be denied fail-closed by Gatekeeper: {}",
            deny_pv_out.message
        );

        // 4. Empty-scope & MobileAppId & ASN steering paths + empty-scope CVD fail-closed!
        let mut empty_prog = sample_program("hackerone:empty_steer", "empty-steer.example");
        empty_prog.includes.clear();
        daemon
            .store
            .scope_snapshot_swap(empty_prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap empty");
        let empty_steer = daemon
            .apply_steering(crate::control_plane::SteeringCommand {
                actor: "test".into(),
                action: crate::control_plane::SteeringAction::PauseProgram {
                    program_id: empty_prog.program_id.clone(),
                },
                reason: None,
            })
            .await
            .expect("empty steer");
        assert!(!empty_steer.accepted);

        let missing_steer = daemon
            .apply_steering(crate::control_plane::SteeringCommand {
                actor: "test".into(),
                action: crate::control_plane::SteeringAction::PauseProgram {
                    program_id: "hackerone:missing_prog".into(),
                },
                reason: None,
            })
            .await
            .expect("missing steer");
        assert!(!missing_steer.accepted);

        // MobileAppId & ASN non-host programs
        let mut mob_prog = sample_program("hackerone:mobile_only", "mob.example");
        mob_prog.includes = vec![lodestone_core::ScopeRule {
            rule_id: "mob1".into(),
            kind: AssetKind::MobileAppId {
                store: "play-store".into(),
                app_id: "com.acme.app_1".into(),
            },
            raw_identifier: "play-store:com.acme.app_1".into(),
            canonical: "play-store:com.acme.app_1".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: Some("high".into()),
            instruction: None,
        }];
        let mut asn_prog = sample_program("hackerone:asn_only", "asn.example");
        asn_prog.includes = vec![lodestone_core::ScopeRule {
            rule_id: "asn1".into(),
            kind: AssetKind::Asn { asn: 64512 },
            raw_identifier: "AS64512".into(),
            canonical: "AS64512".into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: Some("high".into()),
            instruction: None,
        }];
        assert!(representative_non_host_rule(&mob_prog).is_some());
        assert!(representative_non_host_rule(&asn_prog).is_some());
        daemon
            .store
            .scope_snapshot_swap(mob_prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap mob");
        let mob_steer = daemon
            .apply_steering(crate::control_plane::SteeringCommand {
                actor: "test".into(),
                action: crate::control_plane::SteeringAction::PauseProgram {
                    program_id: mob_prog.program_id.clone(),
                },
                reason: None,
            })
            .await
            .expect("mob steer");
        assert!(mob_steer.accepted);

        // Fail-closed CVD on empty scope / empty target_url (L4015-4040).
        let empty_url_finding = Finding {
            finding_key: "fk_empty_scope_cvd".into(),
            program_id: empty_prog.program_id.clone(),
            target_url: String::new(),
            ..dup_finding.clone()
        };
        daemon
            .store
            .insert_finding_dedupe(empty_url_finding)
            .await
            .expect("insert empty url finding");
        assert!(daemon
            .prepare_cvd_draft("fk_empty_scope_cvd", &dir.path().join("cvd-fail"))
            .await
            .is_err());

        // 5. Representative target, CIDR, URL placeholder, and AssetKind helper branches.
        assert!(first_host_ip_from_cidr("198.51.100.0/24").is_some());
        assert!(first_host_ip_from_cidr("198.51.100.1/32").is_some());
        assert!(first_host_ip_from_cidr("2001:db8::/64").is_some());
        assert!(first_host_ip_from_cidr("2001:db8::1/128").is_some());
        assert!(first_host_ip_from_cidr("bad-cidr").is_none());
        assert_eq!(
            sanitize_url_template_placeholders("/users/{id}/items/{}/{unclosed_seg"),
            "/users/sample-id/items/sample/unclosed_seg"
        );
        assert_eq!(sanitize_url_template_placeholders("/x/{!!!"), "/x/sample");
        let _ = asset_kind_from_target("*.api.example");
        let _ = asset_kind_from_target("http://api.example/v1");
        let _ = asset_kind_from_target("https://api.example/v1");
        let _ = asset_kind_from_target("198.51.100.5");
        let _ = asset_kind_from_target("apex.example");

        let mut url_port_prog = sample_program("hackerone:url_port", "urlport.example");
        url_port_prog.includes = vec![
            lodestone_core::ScopeRule {
                rule_id: "u1".into(),
                kind: AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "portal.urlport.example".into(),
                    port: Some(8443),
                    path_prefix: "/app".into(),
                },
                raw_identifier: "https://portal.urlport.example:8443/app".into(),
                canonical: "https://portal.urlport.example:8443/app".into(),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: Some("high".into()),
                instruction: None,
            },
            lodestone_core::ScopeRule {
                rule_id: "c1".into(),
                kind: AssetKind::Cidr {
                    network: "198.51.100.0/24".into(),
                },
                raw_identifier: "198.51.100.0/24".into(),
                canonical: "198.51.100.0/24".into(),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: Some("high".into()),
                instruction: None,
            },
        ];
        let url_port_ast = CompiledScopeAst::from_program(&url_port_prog);
        assert!(representative_in_scope_target(&url_port_prog, &url_port_ast).is_some());

        // 6. Seed all WorkUnitStatus variants + WAF throttle storm + snapshot & alerts paths!
        let statuses = [
            ("wu_q", WorkUnitStatus::Queued, None),
            ("wu_l", WorkUnitStatus::Leased, None),
            ("wu_r", WorkUnitStatus::Running, None),
            ("wu_bo", WorkUnitStatus::PausedBackoff, Some(now - 300)),
            ("wu_fr", WorkUnitStatus::FailedRetryable, Some(now - 300)),
            ("wu_dl", WorkUnitStatus::FailedPermanent, None),
            ("wu_done", WorkUnitStatus::Completed, None),
            ("wu_can", WorkUnitStatus::CancelledScopeRevoked, None),
        ];
        for (wid, st, resume) in statuses {
            let is_active_lease = matches!(st, WorkUnitStatus::Leased | WorkUnitStatus::Running);
            daemon
                .store
                .enqueue_work_unit(WorkUnit {
                    work_id: wid.into(),
                    program_id: prog.program_id.clone(),
                    asset_id: "app.pivotprog.example".into(),
                    stage: Stage::PassiveRecon,
                    priority_score: 5.0,
                    status: st,
                    attempt_count: 1,
                    max_attempts: 3,
                    leased_by: if is_active_lease {
                        Some("worker-test".into())
                    } else {
                        None
                    },
                    lease_expires_at: if is_active_lease {
                        Some(now + 120)
                    } else {
                        None
                    },
                    resume_at_unix: resume,
                    checkpoint_json: None,
                    created_at_unix: now,
                    updated_at_unix: now,
                })
                .await
                .expect("enqueue");
        }
        // Trigger WAF storm observation on `pivotprog.example`
        for _ in 0..5 {
            daemon
                .egress
                .backoff
                .record_response("pivotprog.example", 429, None);
        }
        // Seed a colliding hypothesis so alerts_snapshot() hits WAF storm + collision pivot branches!
        let coll_hyp = Hypothesis::new(
            &prog.program_id,
            "https://app.pivotprog.example/api/v1/users",
            "CWE-79",
            0.7,
            8,
        );
        daemon
            .store
            .upsert_hypothesis(coll_hyp)
            .await
            .expect("upsert coll hyp");

        daemon.invalidate_snapshot_cache();
        let alerts_cold = daemon.alerts_snapshot().await.expect("alerts cold");
        assert!(alerts_cold
            .iter()
            .any(|a| a.kind == crate::control_plane::AlertKind::WafBackoffStorm));

        // Concurrent single-flight TTL cache coalescing (covers re-check inside snapshot_refresh_lock).
        daemon.invalidate_snapshot_cache();
        let (snap_a, snap_b) = tokio::join!(
            daemon.control_plane_snapshot(false),
            daemon.control_plane_snapshot(true),
        );
        let snap = snap_a.expect("snap a");
        assert!(snap_b.expect("snap b").meta.read_only);
        assert!(snap.overview.work_queue.queued >= 1);
        assert!(snap.overview.work_queue.dead_letter >= 1);
        assert!(snap.overview.work_queue.paused_backoff >= 2);
        assert!(snap.overview.work_queue.completed >= 1);
        assert!(snap
            .programs
            .iter()
            .any(|p| p.program_id == prog.program_id && p.waf_throttled_hosts >= 1));

        // Corrupt gatekeeper-ledger.json fails closed cleanly on open!
        let corrupt_gk_dir = tempdir().expect("corrupt gk dir");
        std::fs::write(
            corrupt_gk_dir.path().join("gatekeeper-ledger.json"),
            "{corrupt-json",
        )
        .expect("write corrupt ledger");
        let mut corrupt_gk_cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        corrupt_gk_cfg.data_dir = corrupt_gk_dir.path().to_path_buf();
        assert!(DaemonState::open(corrupt_gk_cfg).await.is_err());

        // 7. Trigger STADS early stopping inside `run_single_cycle` by pre-saturating the species key!
        let stop_key = StoppingKey::new("stads.pivotprog.example", Stage::PassiveRecon);
        let sp = behavioral_species_key(200, "application/json", 0, "stads.pivotprog.example");
        {
            let mut tr = daemon.stopping.lock();
            for _ in 0..40 {
                tr.record_probe(&stop_key, sp);
            }
        }
        daemon
            .store
            .enqueue_work_unit(WorkUnit {
                work_id: "wu_stads_stop".into(),
                program_id: prog.program_id.clone(),
                asset_id: "stads.pivotprog.example".into(),
                stage: Stage::PassiveRecon,
                priority_score: 100.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            })
            .await
            .expect("enqueue stads");
        let cyc = daemon.run_single_cycle().await.expect("cycle");
        assert!(cyc.stopped_early_stads >= 1);

        // 8. Symlink & invalid-hex rejection on signing key path (`#273 #20`).
        let sym_dir = tempdir().expect("symdir");
        let mut sym_cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        sym_cfg.data_dir = sym_dir.path().to_path_buf();
        let sym_daemon = DaemonState::open(sym_cfg).await.expect("sym daemon");
        let key_path = sym_dir.path().join("lodestone-signing.key");
        let decoys = sym_dir.path().join("decoy.txt");
        std::fs::write(&decoys, "decoy").expect("decoy");
        std::os::unix::fs::symlink(&decoys, &key_path).expect("symlink");
        assert!(sym_daemon.load_or_create_signing_key().is_err());
        std::fs::remove_file(&key_path).expect("rm symlink");
        std::fs::write(&key_path, "deadbeef").expect("short key");
        assert!(sym_daemon.load_or_create_signing_key().is_err());

        sym_daemon.graceful_shutdown().await.expect("sym shutdown");
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    struct FailingActiveExecutor;

    #[async_trait::async_trait]
    impl lodestone_core::CommandExecutor for FailingActiveExecutor {
        async fn run(
            &self,
            _spec: lodestone_core::Trusted<lodestone_core::CommandSpec>,
            _cancel: CancellationToken,
        ) -> Result<lodestone_core::CommandResult, lodestone_core::StageError> {
            Err(lodestone_core::StageError::ExecutionFailed(
                "simulated active failure".into(),
            ))
        }
    }

    #[tokio::test]
    async fn wave_d2_security_hardening_and_concurrency_invariants() {
        let dir = tempdir().expect("tempdir");

        // 1. #320 #6: Boundary-free secret detection catches glpat-, hf_, gsk_, sk-ant-, Unicode prefix!
        let tok_gl = ["glpat-", "1234567890abcdefghij"].concat();
        let tok_hf = ["hf_", "abcdefghijklmnopqrstuvwxyz12345678"].concat();
        let tok_gsk = ["gsk_", "1234567890abcdefghijklmnopqrstuvwxyz123456789012"].concat();
        let tok_ant = ["sk-ant-", "api03-abcdefghijklmnopqrstuvwxyz123456"].concat();
        let tok_aws = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        for tok in [&tok_gl, &tok_hf, &tok_gsk, &tok_ant] {
            assert!(
                contains_raw_secret_or_control(tok),
                "must detect raw provider token unconditionally"
            );
            assert!(
                contains_raw_secret_or_control(&format!("foo-{tok}-bar")),
                "must detect embedded token even without whitespace/underscore boundaries"
            );
        }
        assert!(contains_raw_secret_or_control(&format!("é{tok_aws}")));
        assert!(!contains_raw_secret_or_control(
            "https://api.example.org/v1/items"
        ));

        // 2. #320 #2: validate_active_scan_policy_inputs rejects empty templates+tags & prohibited tags!
        assert!(validate_active_scan_policy_inputs(&[], &[]).is_err());
        for bad_tag in [
            "dos",
            "DOS",
            "intrusive",
            "fuzz",
            "bruteforce",
            "-flag",
            "bad\ntag",
        ] {
            assert!(
                validate_active_scan_policy_inputs(&[], &[bad_tag.to_owned()]).is_err(),
                "tag `{bad_tag}` must fail closed"
            );
        }
        assert!(validate_active_scan_policy_inputs(&[], &["exposure".into()]).is_ok());

        // 3. #320 #8, #10, #29, #30, #33: Active failure never Completed, cross-program inactive exclusion,
        //    SuppressedStorm skip, program_id mismatch skip, sub-1.0 RPS preserved, EmergencyHalt cancels child!
        let bin_dir = dir.path().join("bins-d2");
        std::fs::create_dir_all(&bin_dir).expect("mkdir");
        for bin in ["httpx", "nuclei"] {
            let p = bin_dir.join(bin);
            std::fs::write(&p, "#!/bin/sh\nexit 0\n").expect("stub");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755))
                    .expect("chmod");
            }
        }
        let registry = BinaryRegistry::discover_in_dirs(vec![bin_dir], &["httpx", "nuclei"]);

        let mut cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("d2-main");
        cfg.runtime.enable_active_scanners = true;
        cfg.runtime.active_max_rps = 0.25;
        cfg.runtime.active_scan_tags = vec!["exposure".into()];

        let daemon = DaemonState::open_with_runtime_and_dns(
            cfg,
            Arc::new(FailingActiveExecutor),
            registry,
            Arc::new(StubPublicDnsResolver),
        )
        .await
        .expect("open d2");

        let prog_a = sample_program("hackerone:prog_a", "proga.example");
        let mut inactive_b = sample_program("hackerone:prog_b_inactive", "progb.example");
        inactive_b.active = false;
        inactive_b.excludes.push(lodestone_core::ScopeRule {
            rule_id: "global_exc_1".into(),
            kind: AssetKind::ApexDomain {
                domain: "blocked.proga.example".into(),
            },
            raw_identifier: "blocked.proga.example".into(),
            canonical: "blocked.proga.example".into(),
            is_exclusion: true,
            eligible_for_bounty: false,
            eligible_for_submission: false,
            max_severity: None,
            instruction: None,
        });
        lodestone_scope::finalize_program_record(&mut inactive_b).expect("finalize b");
        daemon
            .store
            .scope_snapshot_swap(prog_a.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap a");
        daemon
            .store
            .scope_snapshot_swap(inactive_b, Vec::new(), Vec::new())
            .await
            .expect("swap b");

        // Cross-program global exclusion from INACTIVE program B blocks `blocked.proga.example` on A (#320 #8)!
        let now = now_unix_secs();
        let diff = lodestone_core::CausalDeltaDiff {
            delta_event_id: "d_global_exc".into(),
            program_id: prog_a.program_id.clone(),
            origin: "https://blocked.proga.example".into(),
            added_routes: vec!["/api/v1/admin".into()],
            weakened_auth_routes: Vec::new(),
            added_server_actions: Vec::new(),
            added_graphql_ops: Vec::new(),
            added_params: Vec::new(),
            detected_at_unix: now,
        };
        let ft = daemon.route_causal_delta(&diff).await.expect("route");
        assert_eq!(ft.targets_dispatched, 0);
        assert_eq!(ft.denied_scope, 1);

        // Failing active work unit MUST NOT be marked Completed (#320 #10)!
        daemon
            .store
            .enqueue_work_unit(WorkUnit {
                work_id: "wu_fail_active".into(),
                program_id: prog_a.program_id.clone(),
                asset_id: "https://ok.proga.example".into(),
                stage: Stage::HttpTlsFingerprint,
                priority_score: 50.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now,
                updated_at_unix: now,
            })
            .await
            .expect("enqueue fail active");
        let cyc = daemon.run_single_cycle().await.expect("cycle");
        assert_eq!(cyc.work_units_processed, 0);
        let completed = daemon
            .store
            .list_work_units(
                Some(&prog_a.program_id),
                Some(WorkUnitStatus::Completed),
                10,
            )
            .await
            .expect("completed");
        assert!(
            completed.is_empty(),
            "failed active stage must NOT complete"
        );
        let backed_off = daemon
            .store
            .list_work_units(
                Some(&prog_a.program_id),
                Some(WorkUnitStatus::PausedBackoff),
                10,
            )
            .await
            .expect("backoff");
        assert_eq!(backed_off.len(), 1);

        // Sub-1.0 float RPS cap (0.25 RPS) preserved cleanly in SetRpsCap (#320 #30).
        let rps_out = daemon
            .apply_steering(SteeringCommand {
                actor: "test".into(),
                action: SteeringAction::SetRpsCap {
                    program_id: prog_a.program_id.clone(),
                    max_rps: 0.25,
                },
                reason: None,
            })
            .await
            .expect("set rps");
        assert!(rps_out.accepted);
        assert!(
            (rps_out
                .updated_program
                .expect("prog")
                .rps_cap_override
                .expect("rps")
                - 0.25)
                .abs()
                < 1e-6
        );

        // #320 #7: Concurrent apply_steering calls serialize via steering_write_lock with zero lost updates!
        let (s_boost, s_mute) = tokio::join!(
            daemon.apply_steering(SteeringCommand {
                actor: "test-a".into(),
                action: SteeringAction::BoostPriority {
                    program_id: prog_a.program_id.clone(),
                    multiplier: 2.0,
                    pin_fast_lane: true,
                },
                reason: None,
            }),
            daemon.apply_steering(SteeringCommand {
                actor: "test-b".into(),
                action: SteeringAction::MuteAsset {
                    program_id: prog_a.program_id.clone(),
                    asset_canonical: "muted.proga.example".into(),
                    muted: true,
                },
                reason: None,
            }),
        );
        assert!(s_boost.expect("boost").accepted);
        assert!(s_mute.expect("mute").accepted);
        let merged_steer = daemon.steering.lock().program_state(&prog_a.program_id);
        assert!((merged_steer.priority_multiplier - 2.0).abs() < 1e-6);
        assert!(merged_steer.muted_assets.contains("muted.proga.example"));

        // #320 #10: EmergencyHaltProgram immediately cancels active child token for that program!
        let active_tok = CancellationToken::new();
        daemon.watchdog.register_child(ActiveChildHandle {
            work_id: "active_halt_child".into(),
            program_id: prog_a.program_id.clone(),
            priority_score: 99.0,
            is_heavy: true,
            checkpoint_json: None,
            cancel: active_tok.clone(),
        });
        let halt_out = daemon
            .apply_steering(SteeringCommand {
                actor: "test".into(),
                action: SteeringAction::EmergencyHaltProgram {
                    program_id: prog_a.program_id.clone(),
                    reason: "emergency test".into(),
                },
                reason: None,
            })
            .await
            .expect("halt");
        assert!(halt_out.accepted);
        assert!(
            active_tok.is_cancelled(),
            "EmergencyHaltProgram must cancel active child immediately"
        );
        daemon.watchdog.unregister_child("active_halt_child");

        // #320 #29 & #322 #3: ingest_active_telemetry_batch skips cross-program findings & SuppressedStorm,
        // and bulk-upserts graph nodes & edges cleanly!
        let mut storm_batch = TelemetryIngestBatch::default();
        storm_batch.graph_nodes.push(lodestone_core::GraphNode {
            node_id: "node_d2_1".into(),
            program_id: prog_a.program_id.clone(),
            kind: "url".into(),
            canonical_key: "https://ok.proga.example/api/v1".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        });
        storm_batch.graph_edges.push(lodestone_core::GraphEdge {
            src_node_id: "node_d2_1".into(),
            dst_node_id: "node_d2_1".into(),
            relation: "SERVES".into(),
            weight_millis: 1000,
        });
        // Add 1 cross-program finding (must be dropped) + 30 storm findings on same (program, rule) (>25 cap!)
        storm_batch.candidate_findings.push(Finding {
            finding_key: "fk_wrong_prog".into(),
            program_id: "hackerone:other_program".into(),
            platform: lodestone_core::Platform::HackerOne,
            target_url: "https://ok.proga.example/wrong".into(),
            rule_id: "storm-rule".into(),
            matcher_name: "m".into(),
            title: "Wrong Prog".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Candidate,
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "e".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        });
        for i in 0..30 {
            storm_batch.candidate_findings.push(Finding {
                finding_key: format!("fk_storm_{i}"),
                program_id: prog_a.program_id.clone(),
                platform: lodestone_core::Platform::HackerOne,
                target_url: format!("https://h{i}.proga.example/p/{i}"),
                rule_id: "storm-rule".into(),
                matcher_name: "m".into(),
                title: format!("Storm {i}"),
                severity: FindingSeverity::Low,
                status: FindingStatus::Candidate,
                cwe_id: Some("CWE-200".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: None,
                redacted_evidence: "e".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: now,
                last_seen_unix: now,
            });
        }
        let (_a_up, n_up, f_up) = daemon
            .ingest_active_telemetry_batch(&prog_a.program_id, &storm_batch)
            .await
            .expect("ingest storm");
        assert_eq!(n_up, 1);
        assert!(
            f_up <= 25,
            "SuppressedStorm must skip DB inserts (got {f_up})"
        );
        assert!(daemon
            .store
            .get_finding("fk_wrong_prog")
            .await
            .expect("get")
            .is_none());

        // #320 #33: frontiers_snapshot and alerts_snapshot warm cache hit + tarpit_blocks key invalidation!
        let f1 = daemon.frontiers_snapshot().await.expect("f1");
        let f2 = daemon.frontiers_snapshot().await.expect("f2");
        assert_eq!(
            f1.blast_radius.auto_submit_prohibited,
            f2.blast_radius.auto_submit_prohibited
        );
        let a1 = daemon.alerts_snapshot().await.expect("a1");
        daemon.tarpit_blocks.fetch_add(1, Ordering::Relaxed);
        let a2 = daemon.alerts_snapshot().await.expect("a2");
        assert!(a2.len() >= a1.len());

        // #320 #9: Gatekeeper ledger tamper checks + multi-process lockfile head reconciliation!
        let multi_dir = dir.path().join("gk-multi");
        let mut cfg_m = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        cfg_m.data_dir = multi_dir.clone();
        let d_a = DaemonState::open(cfg_m.clone()).await.expect("open A");
        let d_b = DaemonState::open(cfg_m.clone()).await.expect("open B");
        d_a.store
            .scope_snapshot_swap(prog_a.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap multi");
        let ast_a = d_a.compile_program_ast(&prog_a);
        let mk_prop = |tag: &str| GatekeeperProposal {
            target: ScopeCandidate::Host {
                host: "api.proga.example".into(),
            },
            program_id: prog_a.program_id.clone(),
            asset_canonical: "api.proga.example".into(),
            action_kind: GatekeeperActionKind::PassiveDiscovery,
            scope_action: ScopeAction::Passive,
            automation_policy: prog_a.policy.automation_mode,
            prohibited_classes: Vec::new(),
            action_class_tag: Some(tag.to_owned()),
            scope_distance: 0,
            hypothesis_id: None,
            action_hash: blake3_prefix_u64(tag.as_bytes()),
            fides_label: FidesLabel::trusted_policy(tag, now),
            sink_kind: SinkKind::HttpProbeTarget,
            estimated_cost_usd: 0.0,
            current_hypothesis_steps: 0,
            program_window_steps: 0,
            program_spend_usd: 0.0,
            tarpit_blocked: false,
            shard_config: ShardConfig::default(),
            now_unix: now,
        };
        let (_, rec_a) = d_a
            .try_evaluate_gatekeeper_proposal(&mk_prop("proc-a-1"), &ast_a)
            .expect("proc a");
        let (_, rec_b) = d_b
            .try_evaluate_gatekeeper_proposal(&mk_prop("proc-b-1"), &ast_a)
            .expect("proc b reconciled onto proc a");
        assert_eq!(rec_a.seq, 0);
        assert_eq!(rec_b.seq, 1);
        assert_eq!(rec_b.prev_receipt_blake3, rec_a.receipt_blake3);
        assert!(d_b.gatekeeper_status_snapshot().receipt_chain_valid);
        assert_eq!(
            d_b.gatekeeper_status_snapshot().telemetry.total_evaluated,
            2
        );

        // Tampered ledger with empty receipts + non-genesis next_seq MUST fail closed on open!
        let tamper_dir = dir.path().join("gk-tamper");
        std::fs::create_dir_all(&tamper_dir).expect("mkdir tamper");
        std::fs::write(
            tamper_dir.join(GATEKEEPER_LEDGER_FILENAME),
            serde_json::json!({
                "schema": GATEKEEPER_LEDGER_SCHEMA,
                "next_seq": 3,
                "anchor_start_seq": 0,
                "anchor_prev_blake3": GATEKEEPER_GENESIS_BLAKE3,
                "telemetry": {
                    "total_evaluated": 3,
                    "allowed": 3,
                    "denied_scope": 0,
                    "denied_taint": 0,
                    "rerouted_loops": 0,
                    "halted_budget": 0,
                    "blocked_auto_submit": 0,
                    "chain_head_blake3": GATEKEEPER_GENESIS_BLAKE3
                },
                "receipts": []
            })
            .to_string(),
        )
        .expect("write tampered empty receipts");
        let mut tamper_cfg = LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
        tamper_cfg.data_dir = tamper_dir;
        assert!(
            DaemonState::open(tamper_cfg).await.is_err(),
            "empty receipts with non-zero next_seq MUST fail closed (#320 #9)"
        );

        // 1b. JWT + embedded URI creds in contains_raw_secret_or_control (#320 #6)!
        let jwt_tok = [
            "eyJ",
            "hbGciOiJIUzI1NiJ9",
            ".eyJ",
            "zdWIiOiIxMjM0NTY3ODkwIn0",
        ]
        .concat();
        assert!(contains_raw_secret_or_control(&jwt_tok));
        assert!(contains_raw_secret_or_control(
            &["https://", "admin", ":", "s3cr3tpass", "@api.example.org/x"].concat()
        ));

        // 9b. Tampered gatekeeper ledger variants (bad schema, bad anchor_start_seq, bad next_seq,
        //     bad chain_head_blake3, corrupted receipt chain, and evaluate_gatekeeper_proposal error path).
        let ledger_path_a = multi_dir.join(GATEKEEPER_LEDGER_FILENAME);
        let valid_ledger: PersistedGatekeeperLedger = serde_json::from_str(
            &std::fs::read_to_string(&ledger_path_a).expect("read valid ledger"),
        )
        .expect("parse valid ledger");
        assert!(validate_persisted_gatekeeper_ledger(&valid_ledger, &ledger_path_a).is_ok());

        let mut bad_schema = valid_ledger.clone();
        bad_schema.schema = "lodestone.gatekeeper.ledger.v999".into();
        assert!(validate_persisted_gatekeeper_ledger(&bad_schema, &ledger_path_a).is_err());

        let mut bad_anchor = valid_ledger.clone();
        bad_anchor.anchor_start_seq = 99;
        assert!(validate_persisted_gatekeeper_ledger(&bad_anchor, &ledger_path_a).is_err());

        let mut bad_next = valid_ledger.clone();
        bad_next.next_seq = 999;
        assert!(validate_persisted_gatekeeper_ledger(&bad_next, &ledger_path_a).is_err());

        let mut bad_head = valid_ledger.clone();
        bad_head.telemetry.chain_head_blake3 = "0".repeat(64);
        assert!(validate_persisted_gatekeeper_ledger(&bad_head, &ledger_path_a).is_err());

        let mut bad_chain = valid_ledger.clone();
        bad_chain.receipts[0].prev_receipt_blake3 = "f".repeat(64);
        assert!(validate_persisted_gatekeeper_ledger(&bad_chain, &ledger_path_a).is_err());

        // Corrupt on-disk ledger -> evaluate_gatekeeper_proposal fails closed & increments error counter!
        std::fs::write(&ledger_path_a, "{tampered").expect("corrupt disk ledger");
        let (err_verdict, _) = d_a.evaluate_gatekeeper_proposal(&mk_prop("proc-a-corrupt"), &ast_a);
        assert!(!err_verdict.is_allowed());
        assert!(d_a.gatekeeper_persist_error_count() >= 1);

        // 10. Multi-verdict batch reconciliation + 256-receipt eviction + inflight pending re-chain + symlink rejection!
        let rec_dir = dir.path().join("gk-reconcile-all");
        std::fs::create_dir_all(&rec_dir).expect("mkdir rec");
        let rec_path = rec_dir.join(GATEKEEPER_LEDGER_FILENAME);

        // Empty genesis ledger validates cleanly.
        let empty_genesis = PersistedGatekeeperLedger {
            schema: GATEKEEPER_LEDGER_SCHEMA.to_owned(),
            next_seq: 0,
            anchor_start_seq: 0,
            anchor_prev_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
            telemetry: BehavioralTelemetry::default(),
            receipts: Vec::new(),
        };
        assert!(validate_persisted_gatekeeper_ledger(&empty_genesis, &rec_path).is_ok());

        // Seed disk ledger with 256 valid chained receipts so next append exercises eviction!
        let mut seeded_log = GatekeeperReceiptLog::default();
        let mut seeded_tel = BehavioralTelemetry::default();
        for seq_i in 0..MAX_RETAINED_GATEKEEPER_RECEIPTS {
            let raw = GatekeeperReceipt {
                seq: seq_i as u64,
                prev_receipt_blake3: String::new(),
                proposal_blake3: blake3_hex(format!("seed-{seq_i}").as_bytes()),
                verdict: GatekeeperVerdict::Allow,
                timestamp_unix: now,
                receipt_blake3: String::new(),
            };
            seeded_tel.total_evaluated += 1;
            seeded_tel.allowed += 1;
            let _ = seeded_log.push_chained_in_memory(raw, &GatekeeperVerdict::Allow);
        }
        let disk_seed = PersistedGatekeeperLedger {
            schema: GATEKEEPER_LEDGER_SCHEMA.to_owned(),
            next_seq: seeded_log.next_seq,
            anchor_start_seq: seeded_log.anchor_start_seq,
            anchor_prev_blake3: seeded_log.anchor_prev_blake3.clone(),
            telemetry: seeded_log.combined_telemetry(&seeded_tel),
            receipts: seeded_log.receipts.iter().cloned().collect(),
        };
        std::fs::write(&rec_path, serde_json::to_vec(&disk_seed).expect("json")).expect("write");

        // Reconcile a batch starting at seq=0 (< disk.next_seq=256) covering ALL GatekeeperVerdict branches!
        let all_verdicts = [
            GatekeeperVerdict::Allow,
            GatekeeperVerdict::DenyFailClosed {
                reason: DerailmentReason::ScopeDenied,
            },
            GatekeeperVerdict::DenyFailClosed {
                reason: DerailmentReason::FidesTaintViolation,
            },
            GatekeeperVerdict::DenyFailClosed {
                reason: DerailmentReason::ZeroAutoSubmissionTripwire,
            },
            GatekeeperVerdict::Reroute {
                reason: DerailmentReason::RepeatedActionLoop,
                suggested_fallback: "passive".into(),
            },
            GatekeeperVerdict::HaltTarget {
                reason: DerailmentReason::SpendCapExceeded,
            },
            GatekeeperVerdict::Throttle {
                reason: DerailmentReason::ProgramWindowCapReached,
                retry_after_secs: 30,
            },
        ];
        let pending_all: Vec<(GatekeeperReceipt, GatekeeperVerdict)> = all_verdicts
            .iter()
            .enumerate()
            .map(|(i, v)| {
                (
                    GatekeeperReceipt {
                        seq: i as u64,
                        prev_receipt_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
                        proposal_blake3: blake3_hex(format!("p-{i}").as_bytes()),
                        verdict: v.clone(),
                        timestamp_unix: now,
                        receipt_blake3: String::new(),
                    },
                    v.clone(),
                )
            })
            .collect();
        let (reconciled_map, merged_all) = GatekeeperReceiptLog::persist_batch_coordinated_atomic(
            &rec_path,
            empty_genesis.clone(),
            &pending_all,
        )
        .expect("reconcile all verdicts");
        assert_eq!(reconciled_map.len(), all_verdicts.len());
        assert_eq!(merged_all.receipts.len(), MAX_RETAINED_GATEKEEPER_RECEIPTS);
        assert!(merged_all.telemetry.denied_scope >= 1);
        assert!(merged_all.telemetry.denied_taint >= 1);
        assert!(merged_all.telemetry.blocked_auto_submit >= 1);
        assert!(merged_all.telemetry.rerouted_loops >= 1);
        assert!(merged_all.telemetry.halted_budget >= 1);

        // Exercise apply_reconciled_snapshot with an inflight pending_disk entry!
        let mut inflight_log = GatekeeperReceiptLog::default();
        inflight_log.pending_disk.push((
            GatekeeperReceipt {
                seq: 0,
                prev_receipt_blake3: GATEKEEPER_GENESIS_BLAKE3.to_owned(),
                proposal_blake3: blake3_hex(b"inflight-1"),
                verdict: GatekeeperVerdict::Allow,
                timestamp_unix: now,
                receipt_blake3: String::new(),
            },
            GatekeeperVerdict::Allow,
        ));
        inflight_log.apply_reconciled_snapshot(&merged_all, &BehavioralTelemetry::default());
        assert_eq!(inflight_log.next_seq, merged_all.next_seq + 1);
        assert!(inflight_log.verify_chain());

        // Exercise load_or_default trimming when disk has > MAX_RETAINED_GATEKEEPER_RECEIPTS!
        let mut oversized_ledger = merged_all.clone();
        let extra = GatekeeperReceipt {
            seq: oversized_ledger.next_seq,
            prev_receipt_blake3: oversized_ledger.telemetry.chain_head_blake3.clone(),
            proposal_blake3: blake3_hex(b"extra-257"),
            verdict: GatekeeperVerdict::Allow,
            timestamp_unix: now,
            receipt_blake3: compute_chained_receipt_blake3(
                oversized_ledger.next_seq,
                &oversized_ledger.telemetry.chain_head_blake3,
                &blake3_hex(b"extra-257"),
                &GatekeeperVerdict::Allow,
                now,
            ),
        };
        oversized_ledger.next_seq += 1;
        oversized_ledger.telemetry.total_evaluated += 1;
        oversized_ledger.telemetry.allowed += 1;
        oversized_ledger.telemetry.chain_head_blake3 = extra.receipt_blake3.clone();
        oversized_ledger.receipts.push(extra);
        std::fs::write(
            &rec_path,
            serde_json::to_vec(&oversized_ledger).expect("json"),
        )
        .expect("w");
        let trimmed = GatekeeperReceiptLog::load_or_default(rec_path.clone()).expect("trimmed");
        assert_eq!(trimmed.receipts.len(), MAX_RETAINED_GATEKEEPER_RECEIPTS);

        // Lockfile contention + timeout error path!
        let held_lock = GatekeeperLockfileGuard::acquire(&rec_path).expect("hold lock");
        assert!(GatekeeperLockfileGuard::acquire_with_timeout(
            &rec_path,
            Duration::from_millis(20)
        )
        .is_err());
        drop(held_lock);

        // Symlink refusal in persist_batch_coordinated_atomic!
        #[cfg(unix)]
        {
            let sym_ledger = rec_dir.join("sym-ledger.json");
            std::os::unix::fs::symlink(&rec_path, &sym_ledger).expect("symlink");
            assert!(GatekeeperReceiptLog::persist_batch_coordinated_atomic(
                &sym_ledger,
                empty_genesis,
                &pending_all[..1]
            )
            .is_err());
        }

        // 11. Signing key insecure permissions (0644) & oversized file rejection!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perm_key = rec_dir.join("bad-mode.key");
            std::fs::write(&perm_key, "00".repeat(32)).expect("write");
            std::fs::set_permissions(&perm_key, std::fs::Permissions::from_mode(0o644))
                .expect("chmod 644");
            assert!(DaemonState::read_existing_signing_key(&perm_key).is_err());

            let big_key = rec_dir.join("big.key");
            std::fs::write(&big_key, vec![b'0'; MAX_SIGNING_KEY_FILE_BYTES + 32]).expect("big");
            std::fs::set_permissions(&big_key, std::fs::Permissions::from_mode(0o600))
                .expect("chmod 600");
            assert!(DaemonState::read_existing_signing_key(&big_key).is_err());
        }

        // 12. Snapshot cache fast-paths & concurrent coalescing for frontiers_snapshot + alerts_snapshot!
        daemon.invalidate_snapshot_cache();
        let _ = daemon
            .control_plane_snapshot_arc(false)
            .await
            .expect("warm snap");
        // Now both frontiers_snapshot and alerts_snapshot hit snapshot_cache fast path!
        let _ = daemon
            .frontiers_snapshot()
            .await
            .expect("frontiers from snap cache");
        let _ = daemon
            .alerts_snapshot()
            .await
            .expect("alerts from snap cache");
        // Now invalidate and race concurrent callers to cover inside-lock cache re-check!
        daemon.invalidate_snapshot_cache();
        let (fc1, fc2) = tokio::join!(daemon.frontiers_snapshot(), daemon.frontiers_snapshot());
        assert!(fc1.is_ok() && fc2.is_ok());
        daemon.invalidate_snapshot_cache();
        let (ac1, ac2) = tokio::join!(daemon.alerts_snapshot(), daemon.alerts_snapshot());
        assert!(ac1.is_ok() && ac2.is_ok());

        // 13. execute_active_work_unit fail-closed guards (PassiveOnly, non-active stage, caller AST deny, disabled)!
        let mut passive_prog = prog_a.clone();
        passive_prog.policy.automation_mode = AutomationPolicy::PassiveOnly;
        let sample_wu = WorkUnit {
            work_id: "wu_guard_test".into(),
            program_id: prog_a.program_id.clone(),
            asset_id: "https://ok.proga.example".into(),
            stage: Stage::HttpTlsFingerprint,
            priority_score: 10.0,
            status: WorkUnitStatus::Queued,
            attempt_count: 0,
            max_attempts: 3,
            leased_by: None,
            lease_expires_at: None,
            resume_at_unix: None,
            checkpoint_json: None,
            created_at_unix: now,
            updated_at_unix: now,
        };
        assert!(daemon
            .execute_active_work_unit(&sample_wu, &passive_prog, &ast_a, 1.0)
            .await
            .is_err());
        let empty_ast = CompiledScopeAst::from_programs(&[]);
        assert!(daemon
            .execute_active_work_unit(&sample_wu, &prog_a, &empty_ast, 1.0)
            .await
            .is_err());
        let mut non_active_wu = sample_wu.clone();
        non_active_wu.stage = Stage::PassiveRecon;
        assert!(daemon
            .execute_active_work_unit(&non_active_wu, &prog_a, &ast_a, 1.0)
            .await
            .is_err());
        // Disabled enable_active_scanners on d_b fails closed immediately!
        assert!(d_b
            .execute_active_work_unit(&sample_wu, &prog_a, &ast_a, 1.0)
            .await
            .is_err());

        // 14. dispatch_sibling_bridge cancellation via child_cancel (`tokio::select!`)!
        daemon.cancel.cancel();
        assert!(daemon
            .dispatch_sibling_bridge(SiblingBridgeRequest::BoresightPriorArt {
                program_id: prog_a.program_id.clone(),
                query: "xss".into(),
                limit: 3,
            })
            .await
            .is_err());

        // Clean up multi_dir ledgers before shutdown
        d_a.graceful_shutdown().await.expect("shutdown a");
        d_b.graceful_shutdown().await.expect("shutdown b");
        daemon.graceful_shutdown().await.expect("shutdown d2");
    }

    fn build_stored_zip_for_test(filename: &str, content: &[u8]) -> Vec<u8> {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in content {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        crc = !crc;
        let name_bytes = filename.as_bytes();
        let name_len = name_bytes.len() as u16;
        let data_len = content.len() as u32;

        let mut out = Vec::new();
        // Local file header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&0_u16.to_le_bytes()); // method = store
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(content);

        let cd_offset = out.len() as u32;
        // Central directory header
        out.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0_u16.to_le_bytes()); // flags
        out.extend_from_slice(&0_u16.to_le_bytes()); // method = store
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0_u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        out.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        out.extend_from_slice(&0_u16.to_le_bytes()); // disk start
        out.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&0_u32.to_le_bytes()); // local header offset
        out.extend_from_slice(name_bytes);

        let cd_size = (out.len() as u32) - cd_offset;
        // End of central directory record
        out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out
    }

    #[tokio::test]
    async fn chaos_sync_etag_never_persisted_on_dry_run_partial_limit_or_program_filter() {
        use axum::http::{header, HeaderMap, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use axum::Router;
        use lodestone_core::{
            AssetKind, Platform, PodProfile, ProgramPolicy, ProgramRecord, ScopeRule,
        };
        use lodestone_scope::{compute_rule_id, finalize_program_record};

        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        cfg.scope.enable_bounty_targets_data = false;
        cfg.scope.enable_disclose_io = false;
        cfg.scope.enable_chaos_public = true;
        cfg.runtime.allow_loopback_sim = true;

        let daemon = DaemonState::open(cfg).await.expect("open daemon");
        let now = now_unix_secs();

        // Seed 2 HackerOne programs matching our mock Chaos index entries.
        for (handle, domain) in [
            ("alpha", "alpha.chaos-test.example"),
            ("beta", "beta.chaos-test.example"),
        ] {
            let kind = AssetKind::WildcardDomain {
                base_domain: domain.into(),
                include_apex: true,
            };
            let mut rec = ProgramRecord {
                program_id: format!("hackerone:{handle}"),
                platform: Platform::HackerOne,
                name: format!("Chaos {handle}"),
                url: format!("https://hackerone.com/{handle}"),
                active: true,
                offers_bounty: true,
                managed: true,
                policy: ProgramPolicy::default(),
                payout_table: PayoutTable::default(),
                includes: vec![ScopeRule {
                    rule_id: compute_rule_id(&kind, &format!("*.{domain}"), false),
                    raw_identifier: format!("*.{domain}"),
                    kind,
                    canonical: format!("*.{domain}"),
                    is_exclusion: false,
                    eligible_for_bounty: true,
                    eligible_for_submission: true,
                    max_severity: None,
                    instruction: None,
                }],
                excludes: Vec::new(),
                scope_blake3: String::new(),
                policy_blake3: String::new(),
                fetched_at_unix: now,
            };
            finalize_program_record(&mut rec).expect("finalize");
            daemon
                .store
                .scope_snapshot_swap(rec, Vec::new(), Vec::new())
                .await
                .expect("swap");
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let base_url = format!("http://{addr}");

        let alpha_zip = Arc::new(build_stored_zip_for_test(
            "alpha.txt",
            b"api.alpha.chaos-test.example\napp.alpha.chaos-test.example\n",
        ));
        let beta_zip = Arc::new(build_stored_zip_for_test(
            "beta.txt",
            b"api.beta.chaos-test.example\nauth.beta.chaos-test.example\n",
        ));
        let index_body = Arc::new(
            serde_json::json!([
                {
                    "name": "Alpha",
                    "program_url": "https://hackerone.com/alpha",
                    "URL": format!("{base_url}/alpha.zip"),
                    "count": 2,
                    "change": 2,
                    "is_new": false,
                    "platform": "hackerone",
                    "bounty": true,
                    "last_updated": "2026-12-31T00:00:00Z"
                },
                {
                    "name": "Beta",
                    "program_url": "https://hackerone.com/beta",
                    "URL": format!("{base_url}/beta.zip"),
                    "count": 2,
                    "change": 2,
                    "is_new": false,
                    "platform": "hackerone",
                    "bounty": true,
                    "last_updated": "2026-12-31T00:00:00Z"
                }
            ])
            .to_string(),
        );

        let idx_clone = Arc::clone(&index_body);
        let a_clone = Arc::clone(&alpha_zip);
        let b_clone = Arc::clone(&beta_zip);
        let app = Router::new()
            .route(
                "/index.json",
                get(move |headers: HeaderMap| {
                    let body = Arc::clone(&idx_clone);
                    async move {
                        if headers
                            .get(header::IF_NONE_MATCH)
                            .and_then(|v| v.to_str().ok())
                            == Some("\"chaos-v1\"")
                        {
                            return (StatusCode::NOT_MODIFIED, HeaderMap::new(), String::new())
                                .into_response();
                        }
                        let mut h = HeaderMap::new();
                        h.insert(header::ETAG, "\"chaos-v1\"".parse().expect("etag"));
                        h.insert(
                            header::CONTENT_TYPE,
                            "application/json".parse().expect("ct"),
                        );
                        (StatusCode::OK, h, (*body).clone()).into_response()
                    }
                }),
            )
            .route(
                "/alpha.zip",
                get(move || {
                    let data = Arc::clone(&a_clone);
                    async move { (StatusCode::OK, (*data).clone()) }
                }),
            )
            .route(
                "/beta.zip",
                get(move || {
                    let data = Arc::clone(&b_clone);
                    async move { (StatusCode::OK, (*data).clone()) }
                }),
            );

        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let connector =
            ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
                .expect("connector");

        // 1. `--dry-run` inspects both entries and MUST NOT persist `chaos_etag`.
        let dry = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                true,
                &ChaosSyncConfig::default(),
            )
            .await
            .expect("dry run");
        assert!(dry.dry_run);
        assert_eq!(dry.index_entry_count, 2);
        assert_eq!(daemon.chaos_index_headers.lock().0, None);

        // 2. Immediate `--limit 1` follow-up MUST NOT hit 304, streams 1/2, and MUST NOT persist ETag.
        let lim1 = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                false,
                &ChaosSyncConfig {
                    max_archives: Some(1),
                    program_filter: None,
                    max_concurrency: 2,
                },
            )
            .await
            .expect("limit 1");
        assert_eq!(lim1.stats.archives_streamed, 1);
        assert_eq!(lim1.stats.new_subdomains_emitted, 2);
        assert_eq!(
            daemon.chaos_index_headers.lock().0,
            None,
            "partial --limit batch hitting cap must not persist chaos_etag"
        );

        // 3. Immediate `--program hackerone:beta` follow-up MUST NOT hit 304, streams beta, and MUST NOT persist ETag.
        let prog_b = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                false,
                &ChaosSyncConfig {
                    max_archives: None,
                    program_filter: Some("hackerone:beta".into()),
                    max_concurrency: 2,
                },
            )
            .await
            .expect("program beta");
        assert_eq!(prog_b.stats.archives_streamed, 1);
        assert_eq!(prog_b.stats.new_subdomains_emitted, 2);
        assert_eq!(
            daemon.chaos_index_headers.lock().0,
            None,
            "--program filtered sync must not persist chaos_etag"
        );

        // 4. Full unfiltered pass (`max_archives: None`) completes cleanly -> DOES persist `chaos_etag`.
        let full1 = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                false,
                &ChaosSyncConfig::default(),
            )
            .await
            .expect("full 1");
        assert_eq!(full1.index_entry_count, 2);
        assert_eq!(
            daemon.chaos_index_headers.lock().0.as_deref(),
            Some("\"chaos-v1\"")
        );

        // 5. Second full unfiltered pass sends `If-None-Match` -> hits HTTP 304 cleanly!
        let full2 = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                false,
                &ChaosSyncConfig::default(),
            )
            .await
            .expect("full 2 304");
        assert_eq!(full2.index_entry_count, 0);
        assert_eq!(full2.stats.archives_streamed, 0);

        // 6. Subsequent `--dry-run` & `--program` AFTER cached ETag STILL bypass 304 and inspect fresh index!
        let dry2 = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                true,
                &ChaosSyncConfig::default(),
            )
            .await
            .expect("dry run after cache");
        assert_eq!(dry2.index_entry_count, 2);

        let prog_a = daemon
            .sync_chaos_with_connector_and_index_fetch(
                &connector,
                false,
                &ChaosSyncConfig {
                    max_archives: None,
                    program_filter: Some("hackerone:alpha".into()),
                    max_concurrency: 2,
                },
            )
            .await
            .expect("program alpha after cache");
        assert_eq!(prog_a.index_entry_count, 2);

        srv.abort();
        daemon.graceful_shutdown().await.expect("shutdown");
    }
}
