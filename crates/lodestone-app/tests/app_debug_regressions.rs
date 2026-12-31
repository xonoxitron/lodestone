//! Comprehensive Deep-Debug Regression Suite for Layers 7-9 (`lodestone-app` & Ops/Deploy).
//!
//! Covers every `[HIGH]`, `[MEDIUM]`, and `[LOW]` defect identified in the Layers 7-9 audit:
//! - `#1` Secret redaction in MCP `findings_list` & CLI `findings list|show`
//! - `#2` `BehavioralGatekeeper` BLAKE3 receipt chain thread-safety under concurrency
//! - `#3` `UnstickProgram`: `PausedBackoff | FailedRetryable` requeue, per-program backoff reset, watermark dead-letter dedupe
//! - `#4` `OperatorControl` on `ManualOnly`, CIDR-only, ASN-only, and `MuteAsset` on `*.domain` (`include_apex=false`)
//! - `#5` `[ai].allow_remote_tier3` vs `[ai.frontier].allow_remote_tier3` fail-closed validation & wiring
//! - `#6` `scope.enable_chaos_public = false` gates live `sync_chaos` while allowing offline fixtures
//! - `#7` Persisted `rps_cap_override` replayed into `egress.gcra` on restart
//! - `#8` `Commands::Tui { attach: Some(..) }` opens zero SQLite DB + `graceful_shutdown` skips untrained JEPA checkpoints
//! - `#9` Single-flight `cached_doctor_report` concurrent refresh without stampede
//! - `#10` `rank_targets_enriched` strictly read-only (zero rarity observation inflation)
//! - `#11` Session pre-expiry remediation preserves dual-role sessions & unique `alert_id` per asset
//! - `#12` `WafBackoffStorm` skips NaN & never increases RPS above `current_rps`
//! - `#13` `ForceNonCollidingPivot` enforces `program_id` ownership on findings
//! - `#14` & `#21` `Dockerfile` `STOPSIGNAL SIGINT` & Docker Compose bridge `ports:` removal
//! - `#15` Async non-blocking `McpServer::run_async_io` & JSON-RPC `-32600` on NDJSON primitives (`123`, `"hi"`, `true`, `null`)
//! - `#16` MCP `rank_targets` enriched fields + `findings_list` Bayesian Noisy-OR & Dinic Min-Cut analysis
//! - `#17` `GatekeeperTripwire` triggers on `rerouted_loops` and `halted_budget`
//! - `#18` UI `POST /api/sync/trigger` `{"offline_only": bool}` + `/api/steer` route-level `DefaultBodyLimit`
//! - `#20` `run_single_cycle` stage-aware Gatekeeper mapping, permanent scope denial exit & `SteeringController::load_or_default` sanitization

use std::io::Cursor;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use axum::routing::get;
use axum::{Json, Router};
use lodestone_ai::{
    ActionDescriptor, FeatureEncoder, FrontierApiConfig, FrontierProvider, LatentWorldModel,
    StateObservation, TransitionRecord,
};
use lodestone_app::cli::{execute_cli, Cli, Commands, FindingsCommands};
use lodestone_app::config::LodestoneConfig;
use lodestone_app::control_plane::{
    AlertEngine, AlertEvaluationInput, AlertKind, DoctorCompactSummary, SessionRegistry,
    SessionSlotMetadata, SteeringAction, SteeringCommand, SteeringController, WafStormObservation,
    STEERING_STATE_FILENAME,
};
use lodestone_app::daemon::DaemonState;
use lodestone_app::mcp::{McpProfile, McpServer};
use lodestone_app::ui::{start_ui_server, CSRF_HEADER_NAME};
use lodestone_app::watchdog::{MemoryPressureLevel, MemoryReading, MemorySource, WatchdogSnapshot};
use lodestone_core::{
    build_feed_http_client, now_unix_secs, AssetKind, AutomationPolicy, BehavioralTelemetry,
    CalibrationMetrics, ChaosIndexEntry, FidesLabel, Finding, FindingSeverity, FindingStatus,
    GatekeeperActionKind, GatekeeperProposal, PayoutTable, Platform, PodProfile, ProgramPolicy,
    ProgramRecord, SafeHarborTier, ScopeAction, ScopeCandidate, ScopeRule, ShardConfig, SinkKind,
    Stage, StateStore, WorkUnit, WorkUnitStatus,
};
use lodestone_evidence::compute_finding_key;
use lodestone_runner::{BatchPartitionPlan, BatchWorkerAllocation};
use lodestone_scope::{compute_rule_id, finalize_program_record, CompiledScopeAst};
use reqwest::StatusCode;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

fn make_program(
    id: &str,
    domain: &str,
    include_apex: bool,
    automation_mode: AutomationPolicy,
    max_rps: f64,
) -> ProgramRecord {
    let inc_kind = AssetKind::WildcardDomain {
        base_domain: domain.into(),
        include_apex,
    };
    let exc_kind = AssetKind::ApexDomain {
        domain: format!("payments.{domain}"),
    };
    let mut raw = ProgramRecord {
        program_id: id.into(),
        platform: Platform::HackerOne,
        name: format!("Prog {id}"),
        url: format!("https://hackerone.com/{domain}"),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            automation_mode,
            max_rps,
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

fn make_single_rule_program(
    id: &str,
    kind: AssetKind,
    canonical: &str,
    automation_mode: AutomationPolicy,
) -> ProgramRecord {
    let mut raw = ProgramRecord {
        program_id: id.into(),
        platform: Platform::HackerOne,
        name: format!("SingleRule {id}"),
        url: "https://hackerone.com/single".into(),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            automation_mode,
            max_rps: 5.0,
            ..ProgramPolicy::default()
        },
        payout_table: PayoutTable::default(),
        includes: vec![ScopeRule {
            rule_id: compute_rule_id(&kind, canonical, false),
            raw_identifier: canonical.into(),
            kind,
            canonical: canonical.into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: None,
            instruction: None,
        }],
        excludes: Vec::new(),
        scope_blake3: String::new(),
        policy_blake3: String::new(),
        fetched_at_unix: now_unix_secs(),
    };
    finalize_program_record(&mut raw).expect("finalize");
    raw
}

fn synth_aws_key() -> String {
    ["AKIA", "IOSFODNN7EXAMPLE"].concat()
}

fn make_secret_finding(program_id: &str, domain: &str) -> Finding {
    let now = now_unix_secs();
    let aws = synth_aws_key();
    let target_url = format!("https://api.{domain}/v1/export?token={aws}");
    let fkey = compute_finding_key(program_id, &target_url, "secret-leak-rule", "m1");
    Finding {
        finding_key: fkey,
        program_id: program_id.into(),
        platform: Platform::HackerOne,
        target_url,
        rule_id: "secret-leak-rule".into(),
        matcher_name: "m1".into(),
        title: format!("Leaked key {aws} in response"),
        severity: FindingSeverity::High,
        status: FindingStatus::PendingHumanReview,
        cwe_id: Some("CWE-200".into()),
        cve_id: None,
        cvss_vector: None,
        cvss_score: Some(7.5),
        redacted_evidence: "Authorization: Bearer super_secret_token_9999999999999999".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    }
}

#[tokio::test]
async fn bug1_and_bug16_mcp_findings_redaction_chain_analysis_and_enriched_rank_targets() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg.clone()).await.expect("open");

    let prog = make_program(
        "hackerone:acme",
        "acme.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    let finding = make_secret_finding("hackerone:acme", "acme.example");
    let fkey = finding.finding_key.clone();
    daemon
        .store
        .insert_finding_dedupe(finding)
        .await
        .expect("insert finding");

    // 1. DaemonState centralized redaction helpers scrub URL, title, and evidence.
    let listed = daemon
        .list_redacted_findings(Some("hackerone:acme"), None, 10)
        .await
        .expect("list redacted");
    assert_eq!(listed.len(), 1);
    let listed_json = serde_json::to_string(&listed).unwrap();
    assert!(!listed_json.contains(&synth_aws_key()));
    assert!(!listed_json.contains("super_secret_token_9999999999999999"));

    let shown = daemon
        .get_redacted_finding(&fkey)
        .await
        .expect("get redacted")
        .expect("present");
    let shown_json = serde_json::to_string(&shown).unwrap();
    assert!(!shown_json.contains(&synth_aws_key()));
    assert!(!shown_json.contains("super_secret_token_9999999999999999"));

    // 2. MCP findings_list redacts secrets AND includes Bayesian/Min-Cut chain_analysis (#1 + #16).
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let fl_resp = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "findings_list", "arguments": {"program_id": "hackerone:acme"}}
        }))
        .await
        .expect("findings_list");
    assert_eq!(fl_resp["result"]["isError"], false);
    let fl_str = serde_json::to_string(&fl_resp).unwrap();
    assert!(!fl_str.contains(&synth_aws_key()));
    assert!(!fl_str.contains("super_secret_token_9999999999999999"));
    let sc = &fl_resp["result"]["structuredContent"];
    assert!(sc["chain_analysis"]["programs"].is_array());
    let p0 = &sc["chain_analysis"]["programs"][0];
    assert!(p0["bayesian_risk"].is_object());
    assert!(p0["remediation_cut_plan"].is_object());

    // 3. MCP rank_targets returns enriched Rarity/VoS/Collision fields (#16).
    let rt_resp = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "rank_targets", "arguments": {"limit": 10}}
        }))
        .await
        .expect("rank_targets");
    assert_eq!(rt_resp["result"]["isError"], false);
    let rankings = rt_resp["result"]["structuredContent"]["rankings"]
        .as_array()
        .expect("rankings array");
    assert!(!rankings.is_empty());
    let r0 = &rankings[0];
    assert!(r0["entry"].is_object());
    assert!(r0["rarity"]["rarity_multiplier"].as_f64().unwrap() >= 1.0);
    assert!(r0["expected_steps"].as_f64().unwrap() >= 1.0);
    assert!(r0["reachability_prob"].is_number());
    assert!(r0["value_per_step_usd"].is_number());
    assert!(r0["collision_verdict"].is_string());
    assert!(r0["collision_prob"].is_number());

    daemon.graceful_shutdown().await.expect("shutdown");

    // 4. CLI findings list & show succeed cleanly on redacted store.
    for cmd in [
        Commands::Findings {
            action: FindingsCommands::List {
                program: Some("hackerone:acme".into()),
                limit: 10,
            },
        },
        Commands::Findings {
            action: FindingsCommands::Show { finding_key: fkey },
        },
    ] {
        let code = execute_cli(Cli {
            config: None,
            json: true,
            no_color: true,
            profile: Some("2gb".into()),
            data_dir: Some(cfg.data_dir.clone()),
            shard_index: None,
            shard_total: None,
            command: cmd,
        })
        .await
        .expect("cli findings");
        assert_eq!(code, ExitCode::SUCCESS);
    }
}

#[tokio::test]
async fn bug2_concurrent_gatekeeper_evaluations_preserve_blake3_receipt_chain() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    let prog = make_program(
        "hackerone:race",
        "race.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    let ast = CompiledScopeAst::from_program(&prog);
    let now = now_unix_secs();

    std::thread::scope(|s| {
        for tid in 0_u64..8 {
            let d = daemon.clone();
            let a = &ast;
            s.spawn(move || {
                for step in 0_u64..40 {
                    let proposal = GatekeeperProposal {
                        target: ScopeCandidate::Host {
                            host: format!("sub-{tid}-{step}.race.example"),
                        },
                        program_id: "hackerone:race".into(),
                        asset_canonical: format!("sub-{tid}-{step}.race.example"),
                        action_kind: GatekeeperActionKind::OperatorControl,
                        scope_action: ScopeAction::Passive,
                        automation_policy: AutomationPolicy::ActiveAllowed,
                        prohibited_classes: Vec::new(),
                        action_class_tag: None,
                        scope_distance: 0,
                        hypothesis_id: None,
                        action_hash: tid * 1000 + step + 1,
                        fides_label: FidesLabel::trusted_policy("concurrency_test", now),
                        sink_kind: SinkKind::McpFileWrite,
                        estimated_cost_usd: 0.0,
                        current_hypothesis_steps: 0,
                        program_window_steps: 0,
                        program_spend_usd: 0.0,
                        tarpit_blocked: false,
                        shard_config: ShardConfig::default(),
                        now_unix: now,
                    };
                    let _ = d.evaluate_gatekeeper_proposal(&proposal, a);
                }
            });
        }
    });

    let snap = daemon.gatekeeper_status_snapshot();
    assert_eq!(snap.telemetry.total_evaluated, 320);
    assert!(
        snap.receipt_chain_valid,
        "concurrent gatekeeper receipt BLAKE3 hash chain must remain strictly valid across ring rollover"
    );

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug3_unstick_requeues_backoff_and_retryable_resets_only_program_hosts_and_dedupes_dead_letters(
) {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    let alpha = make_program(
        "hackerone:alpha",
        "alpha.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    let beta = make_program(
        "hackerone:beta",
        "beta.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    let beta_ast = CompiledScopeAst::from_program(&beta);
    daemon
        .store
        .scope_snapshot_swap(alpha, Vec::new(), Vec::new())
        .await
        .expect("swap alpha");
    daemon
        .store
        .scope_snapshot_swap(beta, Vec::new(), Vec::new())
        .await
        .expect("swap beta");

    let now = now_unix_secs();
    // Seed PausedBackoff, FailedRetryable, and FailedPermanent work units for alpha.
    for (id, status, resume_at, updated_at) in [
        (
            "wk_bo_1",
            WorkUnitStatus::PausedBackoff,
            Some(now + 600),
            now - 20,
        ),
        (
            "wk_fr_1",
            WorkUnitStatus::FailedRetryable,
            Some(now + 600),
            now - 15,
        ),
        ("wk_dl_1", WorkUnitStatus::FailedPermanent, None, now - 10),
    ] {
        daemon
            .store
            .enqueue_work_unit(WorkUnit {
                work_id: id.into(),
                program_id: "hackerone:alpha".into(),
                asset_id: "api.alpha.example".into(),
                stage: Stage::TargetedDetection,
                priority_score: 5.0,
                status,
                attempt_count: 1,
                max_attempts: 3,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: resume_at,
                checkpoint_json: Some(r#"{"k":1}"#.into()),
                created_at_unix: now - 30,
                updated_at_unix: updated_at,
            })
            .await
            .expect("enqueue");
    }

    // Record 429 throttle storms on BOTH alpha and beta hosts, plus gatekeeper history on beta.
    let mono = Instant::now();
    for _ in 0..4 {
        daemon
            .egress
            .backoff
            .record_response_at("api.alpha.example", 429, None, mono, now);
        daemon
            .egress
            .backoff
            .record_response_at("api.beta.example", 429, None, mono, now);
    }
    assert!(
        daemon
            .egress
            .backoff
            .snapshot_at("api.alpha.example", mono)
            .consecutive_throttles
            >= 4
    );
    assert!(
        daemon
            .egress
            .backoff
            .snapshot_at("api.beta.example", mono)
            .consecutive_throttles
            >= 4
    );

    let beta_prop = GatekeeperProposal {
        target: ScopeCandidate::Host {
            host: "api.beta.example".into(),
        },
        program_id: "hackerone:beta".into(),
        asset_canonical: "api.beta.example".into(),
        action_kind: GatekeeperActionKind::PassiveDiscovery,
        scope_action: ScopeAction::Passive,
        automation_policy: AutomationPolicy::ActiveAllowed,
        prohibited_classes: Vec::new(),
        action_class_tag: None,
        scope_distance: 0,
        hypothesis_id: None,
        action_hash: 0xBEEF,
        fides_label: FidesLabel::trusted_policy("beta_probe", now),
        sink_kind: SinkKind::HttpProbeTarget,
        estimated_cost_usd: 0.0,
        current_hypothesis_steps: 0,
        program_window_steps: 0,
        program_spend_usd: 0.0,
        tarpit_blocked: false,
        shard_config: ShardConfig::default(),
        now_unix: now,
    };
    let _ = daemon.evaluate_gatekeeper_proposal(&beta_prop, &beta_ast);
    let keys_before = daemon.gatekeeper_status_snapshot().tracked_history_keys;
    assert!(keys_before >= 1);

    // First UnstickProgram on alpha:
    let out1 = daemon
        .apply_steering(SteeringCommand {
            actor: "cli".into(),
            action: SteeringAction::UnstickProgram {
                program_id: "hackerone:alpha".into(),
                requeue_dead_letters: true,
                reset_backoff: true,
            },
            reason: Some("unstick alpha".into()),
        })
        .await
        .expect("unstick 1");
    assert!(out1.accepted, "unstick must succeed: {}", out1.message);
    assert!(
        out1.message.contains("pulled_backoff=2"),
        "both PausedBackoff and FailedRetryable must be pulled: {}",
        out1.message
    );
    assert!(
        out1.message.contains("requeued_dead_letters=1"),
        "expected 1 dead-letter requeued: {}",
        out1.message
    );

    let bo_after = daemon
        .store
        .get_work_unit("wk_bo_1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(bo_after.status, WorkUnitStatus::Queued);
    assert_eq!(bo_after.resume_at_unix, None);

    let fr_after = daemon
        .store
        .get_work_unit("wk_fr_1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fr_after.status, WorkUnitStatus::Queued);
    assert_eq!(fr_after.resume_at_unix, None);

    // Alpha host backoff cleared; Beta host backoff & Gatekeeper history preserved!
    assert_eq!(
        daemon
            .egress
            .backoff
            .snapshot_at("api.alpha.example", mono)
            .consecutive_throttles,
        0
    );
    assert!(
        daemon
            .egress
            .backoff
            .snapshot_at("api.beta.example", mono)
            .consecutive_throttles
            >= 4
    );
    assert!(
        daemon.gatekeeper_status_snapshot().tracked_history_keys >= keys_before,
        "UnstickProgram must NOT globally wipe BehavioralGatekeeper action history across programs"
    );

    // Second UnstickProgram on alpha must NOT duplicate historical dead-letters!
    let out2 = daemon
        .apply_steering(SteeringCommand {
            actor: "cli".into(),
            action: SteeringAction::UnstickProgram {
                program_id: "hackerone:alpha".into(),
                requeue_dead_letters: true,
                reset_backoff: false,
            },
            reason: Some("unstick alpha again".into()),
        })
        .await
        .expect("unstick 2");
    assert!(out2.accepted);
    assert!(
        out2.message.contains("requeued_dead_letters=0"),
        "second unstick must not duplicate historical dead-letters: {}",
        out2.message
    );

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug4_operator_control_steering_works_on_manual_only_cidr_asn_and_wildcard_no_apex() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    // 1. ManualOnly program: PauseProgram & EmergencyHaltProgram MUST succeed via OperatorControl.
    let manual = make_program(
        "hackerone:manual",
        "manual.example",
        true,
        AutomationPolicy::ManualOnly,
        5.0,
    );
    // 2. CIDR-only program (globally routable public IPv4 block).
    let cidr_prog = make_single_rule_program(
        "hackerone:cidr",
        AssetKind::Cidr {
            network: "93.184.216.0/24".into(),
        },
        "93.184.216.0/24",
        AutomationPolicy::ManualOnly,
    );
    // 3. ASN-only program.
    let asn_prog = make_single_rule_program(
        "hackerone:asn",
        AssetKind::Asn { asn: 13335 },
        "AS13335",
        AutomationPolicy::ManualOnly,
    );
    // 4. Wildcard with include_apex == false.
    let subonly = make_program(
        "hackerone:subonly",
        "subonly.example",
        false,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );

    for p in [manual, cidr_prog, asn_prog, subonly] {
        daemon
            .store
            .scope_snapshot_swap(p, Vec::new(), Vec::new())
            .await
            .expect("swap");
    }

    for pid in ["hackerone:manual", "hackerone:cidr", "hackerone:asn"] {
        let p_out = daemon
            .apply_steering(SteeringCommand {
                actor: "operator".into(),
                action: SteeringAction::PauseProgram {
                    program_id: pid.into(),
                },
                reason: Some("safety pause".into()),
            })
            .await
            .expect("pause");
        assert!(
            p_out.accepted,
            "PauseProgram failed on `{pid}`: {}",
            p_out.message
        );

        let h_out = daemon
            .apply_steering(SteeringCommand {
                actor: "operator".into(),
                action: SteeringAction::EmergencyHaltProgram {
                    program_id: pid.into(),
                    reason: "emergency halt".into(),
                },
                reason: None,
            })
            .await
            .expect("halt");
        assert!(
            h_out.accepted,
            "EmergencyHaltProgram failed on `{pid}`: {}",
            h_out.message
        );
    }

    // MuteAsset on "*.subonly.example" when include_apex == false MUST succeed via probe.<base>.
    let mute_wc = daemon
        .apply_steering(SteeringCommand {
            actor: "operator".into(),
            action: SteeringAction::MuteAsset {
                program_id: "hackerone:subonly".into(),
                asset_canonical: "*.subonly.example".into(),
                muted: true,
            },
            reason: None,
        })
        .await
        .expect("mute wildcard");
    assert!(
        mute_wc.accepted,
        "MuteAsset on *.subonly.example should succeed when include_apex == false: {}",
        mute_wc.message
    );

    // Excluded subdomain MUST STILL be denied fail-closed.
    let mute_excl = daemon
        .apply_steering(SteeringCommand {
            actor: "operator".into(),
            action: SteeringAction::MuteAsset {
                program_id: "hackerone:subonly".into(),
                asset_canonical: "payments.subonly.example".into(),
                muted: true,
            },
            reason: None,
        })
        .await
        .expect("mute excluded");
    assert!(!mute_excl.accepted);

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug5_allow_remote_tier3_split_brain_rejected_fail_closed() {
    let dir = tempdir().expect("tempdir");

    // Inconsistent [ai] allow_remote_tier3 = false + [ai.frontier] allow_remote_tier3 = true MUST fail validation.
    let mut bad_cfg = LodestoneConfig::for_profile(PodProfile::Standard4Gb);
    bad_cfg.data_dir = dir.path().join("bad");
    bad_cfg.ai.allow_remote_tier3 = false;
    bad_cfg.ai.frontier = Some(FrontierApiConfig {
        provider: FrontierProvider::OpenAi,
        model: "gpt-4o-mini".into(),
        allow_remote_tier3: true,
        ..FrontierApiConfig::default()
    });
    assert!(
        bad_cfg.validate().is_err(),
        "validate() must reject [ai].allow_remote_tier3=false with [ai.frontier].allow_remote_tier3=true"
    );
    assert!(
        DaemonState::open(bad_cfg).await.is_err(),
        "DaemonState::open must fail closed on inconsistent Tier-3 settings"
    );

    // Consistent [ai] allow_remote_tier3 = true + [ai.frontier] allow_remote_tier3 = false stays offline.
    let mut safe_cfg = LodestoneConfig::for_profile(PodProfile::Standard4Gb);
    safe_cfg.data_dir = dir.path().join("safe");
    safe_cfg.ai.allow_remote_tier3 = true;
    safe_cfg.ai.frontier = Some(FrontierApiConfig {
        provider: FrontierProvider::OpenAi,
        model: "gpt-4o-mini".into(),
        allow_remote_tier3: false,
        ..FrontierApiConfig::default()
    });
    safe_cfg.validate().expect("consistent offline frontier");
    let daemon = DaemonState::open(safe_cfg).await.expect("open");
    assert!(daemon.frontier_backend.is_none());
    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug6_enable_chaos_public_false_gates_live_sync_but_allows_offline_fixture() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    cfg.scope.enable_chaos_public = false;
    let daemon = DaemonState::open(cfg).await.expect("open");

    // Live Chaos sync MUST be skipped immediately without hitting network.
    let live_rep = daemon
        .sync_chaos(false, None)
        .await
        .expect("gated live sync");
    assert_eq!(live_rep.index_entry_count, 0);
    assert_eq!(live_rep.delta_events_emitted, 0);

    // Offline index fixture MUST still work even when enable_chaos_public == false.
    let fixture_path = dir.path().join("chaos-fixture.json");
    let entries = vec![ChaosIndexEntry {
        name: "Offline".into(),
        program_url: "https://hackerone.com/offline".into(),
        url: "https://chaos-data.projectdiscovery.io/offline.zip".into(),
        count: 10,
        change: 1,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T00:00:00Z".into(),
        swag: false,
    }];
    std::fs::write(&fixture_path, serde_json::to_vec(&entries).unwrap()).unwrap();
    let offline_rep = daemon
        .sync_chaos(true, Some(&fixture_path))
        .await
        .expect("offline fixture");
    assert_eq!(offline_rep.index_entry_count, 1);

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug7_persisted_rps_cap_override_replays_into_gcra_on_restart() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Standard4Gb);
    cfg.data_dir = data_dir.clone();

    {
        let daemon1 = DaemonState::open(cfg.clone()).await.expect("open1");
        let prog = make_program(
            "hackerone:rps",
            "rps.example",
            true,
            AutomationPolicy::ActiveAllowed,
            10.0,
        );
        daemon1
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");
        let out = daemon1
            .apply_steering(SteeringCommand {
                actor: "cli".into(),
                action: SteeringAction::SetRpsCap {
                    program_id: "hackerone:rps".into(),
                    max_rps: 0.5,
                },
                reason: None,
            })
            .await
            .expect("set rps");
        assert!(out.accepted);
        daemon1.graceful_shutdown().await.expect("shutdown1");
    }

    // Re-open daemon: persisted 0.5 RPS (burst=1) must immediately be enforced by egress.gcra!
    let daemon2 = DaemonState::open(cfg).await.expect("open2");
    let t0 = Instant::now();
    assert!(
        daemon2
            .egress
            .gcra
            .check_at(t0, "hackerone:rps", "api.rps.example")
            .is_allowed(),
        "first burst token should be allowed"
    );
    assert!(
        !daemon2
            .egress
            .gcra
            .check_at(t0, "hackerone:rps", "api.rps.example")
            .is_allowed(),
        "second immediate request must be denied by replayed 0.5 RPS (burst=1) GCRA quota"
    );
    daemon2.graceful_shutdown().await.expect("shutdown2");
}

#[tokio::test]
async fn bug8_tui_attach_does_not_open_sqlite_and_shutdown_skips_untrained_jepa_checkpoint() {
    let dir = tempdir().expect("tempdir");

    // 1. Start a live UI server backed by a separate server data dir.
    let mut srv_cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    srv_cfg.data_dir = dir.path().join("server_data");
    let srv_daemon = DaemonState::open(srv_cfg.clone()).await.expect("open srv");
    let ui_cancel = CancellationToken::new();
    let ui = start_ui_server(srv_daemon.clone(), "127.0.0.1:0", true, ui_cancel)
        .await
        .expect("start ui");
    let base = format!("http://127.0.0.1:{}", ui.local_addr().port());

    // 2. Run CLI `lodestone tui --attach <url> --once --plain` pointing at a non-existent data_dir.
    let client_data_dir = dir.path().join("client_never_created");
    let code = execute_cli(Cli {
        config: None,
        json: false,
        no_color: true,
        profile: Some("2gb".into()),
        data_dir: Some(client_data_dir.clone()),
        shard_index: None,
        shard_total: None,
        command: Commands::Tui {
            once: true,
            plain: true,
            refresh_ms: 1000,
            attach: Some(base),
            csrf_token: None,
            tab: 1,
            width: Some(100),
            height: Some(24),
        },
    })
    .await
    .expect("cli tui --attach --once");
    assert_eq!(code, ExitCode::SUCCESS);
    assert!(
        !client_data_dir.exists(),
        "tui --attach must NOT create data_dir or open local SQLite DB"
    );

    ui.shutdown().await;
    srv_daemon.graceful_shutdown().await.expect("shutdown srv");

    // 3. Untrained daemon graceful_shutdown writes ZERO jepa_checkpoints rows!
    let check_daemon = DaemonState::open(srv_cfg.clone()).await.expect("reopen");
    assert!(
        check_daemon
            .store
            .latest_jepa_checkpoint()
            .await
            .expect("query ckpt")
            .is_none(),
        "read-only/untrained graceful_shutdown must NOT insert step-0 JEPA checkpoint rows"
    );

    // 4. Advance LeJEPA training via online_step(); shutdown MUST persist the trained checkpoint.
    {
        let encoder = FeatureEncoder::new();
        let s = encoder.encode_state(&StateObservation {
            http_status: 200,
            url_tokens: vec!["api".into(), "v1".into()],
            ..StateObservation::default()
        });
        let a = FeatureEncoder::encode_action(&ActionDescriptor::from_probe_action(
            lodestone_core::ProbeAction::AuthzDiffCheck,
        ));
        let wm_lock = check_daemon.router.world_model();
        let mut wm = wm_lock.write();
        for i in 0..64_usize {
            wm.push_transition(TransitionRecord {
                x_t: s.clone(),
                a_t: a.clone(),
                x_next: Some(s.clone()),
                stage_idx: i % 8,
                priority: 1.0,
                labels: None,
            });
        }
        let _ = wm.online_step();
        assert!(wm.train_steps() > 0);
    }
    check_daemon
        .graceful_shutdown()
        .await
        .expect("shutdown trained");

    let verify_daemon = DaemonState::open(srv_cfg).await.expect("reopen trained");
    let ckpt = verify_daemon
        .store
        .latest_jepa_checkpoint()
        .await
        .expect("query trained ckpt")
        .expect("trained checkpoint persisted");
    assert!(ckpt.step_count > 0);
    let first_id = ckpt.checkpoint_id.clone();
    // Shutting down again without additional training steps must NOT append a duplicate row!
    verify_daemon
        .graceful_shutdown()
        .await
        .expect("shutdown unchanged");

    let store_cfg = lodestone_store::StoreConfig::new(
        dir.path().join("server_data").join("lodestone.db"),
        PodProfile::Small2Gb,
    );
    let store = lodestone_store::LodestoneStore::open(store_cfg).expect("reopen store");
    let latest = store
        .latest_jepa_checkpoint()
        .await
        .expect("latest")
        .expect("present");
    assert_eq!(latest.checkpoint_id, first_id);
    store.shutdown().await.expect("store shutdown");
}

#[tokio::test]
async fn bug10_rank_targets_enriched_is_strictly_read_only() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    let prog = make_program(
        "hackerone:rarity",
        "rarity.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    let first = daemon.rank_targets_enriched(10).await.expect("rank 1");
    assert!(!first.is_empty());
    let mult_first = first[0].rarity.rarity_multiplier;

    for _ in 0..10 {
        let next = daemon.rank_targets_enriched(10).await.expect("rank repeat");
        assert!(
            (next[0].rarity.rarity_multiplier - mult_first).abs() < 1e-12,
            "read-only rank_targets_enriched must NOT mutate rarity corpus counts (first={mult_first}, got={})",
            next[0].rarity.rarity_multiplier
        );
    }

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug9_cached_doctor_report_single_flight_and_non_cancelling_refresh() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    // 4 concurrent callers share one single-flight refresh and all receive identical cached_ts.
    let (r1, r2, r3, r4) = tokio::join!(
        daemon.cached_doctor_report_with_timestamp(false),
        daemon.cached_doctor_report_with_timestamp(false),
        daemon.cached_doctor_report_with_timestamp(false),
        daemon.cached_doctor_report_with_timestamp(false),
    );
    assert!(r1.0 > 0);
    assert_eq!(r1.0, r2.0);
    assert_eq!(r2.0, r3.0);
    assert_eq!(r3.0, r4.0);
    assert_eq!(r1.1.ecosystem.tools.len(), 11);
    assert!(!r1.1.ecosystem.tools.contains_key("proofrig"));

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[test]
fn bug11_bug12_bug17_alert_engine_session_roles_waf_nan_and_gatekeeper_tripwire() {
    let now = now_unix_secs();
    let wd = WatchdogSnapshot {
        reading: MemoryReading {
            used_bytes: 100 * 1024 * 1024,
            limit_bytes: 2 * 1024 * 1024 * 1024,
            source: MemorySource::ProcMeminfo,
        },
        usage_pct: 5.0,
        pressure: MemoryPressureLevel::Normal,
        spawns_paused: false,
        throttled: false,
        wal_truncated: false,
        preempted_work_id: None,
        active_children: 0,
        evaluated_at_unix: now,
    };

    // #11: Dual-role sessions on asset_a + same role_name on asset_b -> distinct IDs & 2 roles preserved!
    let sessions = vec![
        SessionSlotMetadata {
            program_id: "hackerone:acme".into(),
            asset_canonical: Some("app.acme.example".into()),
            role_name: "user_a".into(),
            header_names: vec!["Authorization".into()],
            provisioned_at_unix: now - 10_000,
            expires_at_unix: Some(now + 3600),
            verified_healthy: true,
        },
        SessionSlotMetadata {
            program_id: "hackerone:acme".into(),
            asset_canonical: Some("app.acme.example".into()),
            role_name: "user_b".into(),
            header_names: vec!["Authorization".into()],
            provisioned_at_unix: now - 10_000,
            expires_at_unix: Some(now + 72 * 3600),
            verified_healthy: true,
        },
        SessionSlotMetadata {
            program_id: "hackerone:acme".into(),
            asset_canonical: Some("admin.acme.example".into()),
            role_name: "user_a".into(),
            header_names: vec!["Authorization".into()],
            provisioned_at_unix: now - 10_000,
            expires_at_unix: Some(now + 3600),
            verified_healthy: true,
        },
    ];

    // #12: NaN throttle skipped; low current_rps (0.15, 0.08) never increased!
    let waf_storms = vec![
        WafStormObservation {
            program_id: "hackerone:acme".into(),
            host: "nan.acme.example".into(),
            ewma_throttle_rate: f64::NAN,
            consecutive_throttles: 5,
            current_rps: 1.0,
        },
        WafStormObservation {
            program_id: "hackerone:acme".into(),
            host: "low.acme.example".into(),
            ewma_throttle_rate: 0.85,
            consecutive_throttles: 4,
            current_rps: 0.15,
        },
        WafStormObservation {
            program_id: "hackerone:acme".into(),
            host: "tiny.acme.example".into(),
            ewma_throttle_rate: 0.85,
            consecutive_throttles: 4,
            current_rps: 0.08,
        },
    ];

    // #17: GatekeeperTripwire triggers on rerouted_loops AND on halted_budget.
    let gk_loops = BehavioralTelemetry {
        rerouted_loops: 1,
        ..BehavioralTelemetry::default()
    };
    let plan = BatchPartitionPlan {
        pod_profile: PodProfile::Small2Gb,
        shard: ShardConfig::default(),
        targets_seen: 0,
        targets_owned_by_shard: 0,
        targets_skipped_other_shards: 0,
        immediate_unauth: Vec::new(),
        immediate_credentialed: Vec::new(),
        self_service_account_queue: Vec::new(),
        provisioned_account_wait_queue: Vec::new(),
        worker_allocation: BatchWorkerAllocation::default(),
        wasted_auth_wall_probes_avoided: 0,
        total_unlocked_ev_if_provisioned_usd: 0.0,
    };
    let doc = DoctorCompactSummary::default();
    let sc = CalibrationMetrics::default();

    let alerts = AlertEngine::evaluate(&AlertEvaluationInput {
        now_unix: now,
        watchdog: &wd,
        gatekeeper_telemetry: &gk_loops,
        tarpit_blocks: 0,
        scorecard: &sc,
        findings: &[],
        stuck_programs: &[],
        waf_storms: &waf_storms,
        auth_plan: &plan,
        sessions: &sessions,
        collision_pivots: &[],
        doctor: &doc,
    });

    // Verify #17: GatekeeperTripwire emitted for rerouted_loops > 0
    assert!(alerts
        .iter()
        .any(|a| a.kind == AlertKind::GatekeeperTripwire));

    let gk_budget = BehavioralTelemetry {
        halted_budget: 1,
        ..BehavioralTelemetry::default()
    };
    let alerts_budget = AlertEngine::evaluate(&AlertEvaluationInput {
        now_unix: now,
        watchdog: &wd,
        gatekeeper_telemetry: &gk_budget,
        tarpit_blocks: 0,
        scorecard: &sc,
        findings: &[],
        stuck_programs: &[],
        waf_storms: &[],
        auth_plan: &plan,
        sessions: &[],
        collision_pivots: &[],
        doctor: &doc,
    });
    assert!(alerts_budget
        .iter()
        .any(|a| a.kind == AlertKind::GatekeeperTripwire));

    // Verify #11: distinct alert IDs across assets + dual-role preservation on remediation!
    let sess_alerts: Vec<_> = alerts
        .iter()
        .filter(|a| a.kind == AlertKind::HighEvTestAccountNeeded)
        .collect();
    assert_eq!(sess_alerts.len(), 2);
    assert_ne!(
        sess_alerts[0].id, sess_alerts[1].id,
        "session expiry alerts on different assets sharing role_name must have distinct alert IDs"
    );
    let app_alert = sess_alerts
        .iter()
        .find(|a| a.asset_canonical.as_deref() == Some("app.acme.example"))
        .expect("app alert");
    let Some(SteeringAction::MarkTestAccountsProvisioned {
        role_count,
        role_labels,
        ..
    }) = app_alert
        .remediation
        .as_ref()
        .and_then(|r| r.steering_action.as_ref())
    else {
        panic!("expected MarkTestAccountsProvisioned remediation");
    };
    assert_eq!(*role_count, 2);
    assert_eq!(role_labels, &vec!["user_a".to_owned(), "user_b".to_owned()]);

    // Applying the remediation preserves BOTH roles in SessionRegistry!
    let mut reg = SessionRegistry::from_metadata(sessions);
    reg.mark_provisioned(
        "hackerone:acme",
        Some("app.acme.example"),
        *role_count,
        role_labels,
        Some(now + 7 * 86_400),
        now,
    );
    assert_eq!(
        reg.available_role_count("hackerone:acme", Some("app.acme.example"), now),
        2
    );

    // Verify #12: NaN skipped, low RPS never increased!
    let waf_alerts: Vec<_> = alerts
        .iter()
        .filter(|a| a.kind == AlertKind::WafBackoffStorm)
        .collect();
    assert_eq!(waf_alerts.len(), 2);
    for a in &waf_alerts {
        assert!(!a.title.contains("NaN"));
        let Some(SteeringAction::SetRpsCap { max_rps, .. }) = a
            .remediation
            .as_ref()
            .and_then(|r| r.steering_action.as_ref())
        else {
            panic!("expected SetRpsCap");
        };
        if a.asset_canonical.as_deref() == Some("low.acme.example") {
            assert!(*max_rps <= 0.15 && *max_rps >= 0.10);
        } else {
            assert!((*max_rps - 0.08).abs() < 1e-9);
        }
    }
}

#[tokio::test]
async fn bug13_force_non_colliding_pivot_enforces_program_ownership_on_findings() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let daemon = DaemonState::open(cfg).await.expect("open");

    let alpha = make_program(
        "hackerone:alpha",
        "alpha.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    let beta = make_program(
        "hackerone:beta",
        "beta.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(alpha, Vec::new(), Vec::new())
        .await
        .expect("swap alpha");
    daemon
        .store
        .scope_snapshot_swap(beta, Vec::new(), Vec::new())
        .await
        .expect("swap beta");

    let beta_finding = make_secret_finding("hackerone:beta", "beta.example");
    let beta_key = beta_finding.finding_key.clone();
    daemon
        .store
        .insert_finding_dedupe(beta_finding)
        .await
        .expect("insert beta finding");

    // Attempt cross-program pivot from alpha referencing beta's finding_key:
    let out = daemon
        .apply_steering(SteeringCommand {
            actor: "cli".into(),
            action: SteeringAction::ForceNonCollidingPivot {
                program_id: "hackerone:alpha".into(),
                source_id: beta_key,
            },
            reason: None,
        })
        .await
        .expect("cross-program pivot");
    // Any enqueued work unit for alpha MUST stay strictly within alpha.example (never beta.example!).
    let alpha_units = daemon
        .store
        .list_work_units(Some("hackerone:alpha"), None, 50)
        .await
        .expect("list units");
    for u in &alpha_units {
        assert!(
            !u.asset_id.contains("beta.example"),
            "cross-program finding leaked into alpha pivot work unit: {}",
            u.asset_id
        );
    }
    let _ = out;
    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug15_mcp_async_io_and_ndjson_primitives_return_minus_32600_cleanly() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let payload = concat!(
        "123\n",
        "\"hello\"\n",
        "true\n",
        "null\n",
        "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\"}}\n"
    );

    // 1. Synchronous run_io
    let mut srv_sync = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let mut sync_in = Cursor::new(payload.as_bytes());
    let mut sync_out = Vec::new();
    srv_sync
        .run_io(&mut sync_in, &mut sync_out)
        .await
        .expect("run_io must not crash on valid JSON primitives");
    let sync_lines: Vec<Value> = String::from_utf8(sync_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(sync_lines.len(), 5);
    for resp in &sync_lines[..4] {
        assert_eq!(resp["error"]["code"], -32600);
    }
    assert_eq!(sync_lines[4]["id"], 7);
    assert!(sync_lines[4]["result"]["protocolVersion"].is_string());

    // 2. Non-blocking async run_async_io over tokio::io::duplex
    let mut srv_async = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let (mut in_write, in_read) = tokio::io::duplex(4096);
    let (out_write, mut out_read) = tokio::io::duplex(4096);

    let writer_task = tokio::spawn(async move {
        in_write.write_all(payload.as_bytes()).await.unwrap();
        in_write.shutdown().await.unwrap();
    });
    let mut async_reader = tokio::io::BufReader::new(in_read);
    let mut async_writer = tokio::io::BufWriter::new(out_write);
    srv_async
        .run_async_io(&mut async_reader, &mut async_writer)
        .await
        .expect("run_async_io must succeed");
    drop(async_writer);
    writer_task.await.unwrap();

    let mut async_buf = String::new();
    out_read.read_to_string(&mut async_buf).await.unwrap();
    let async_lines: Vec<Value> = async_buf
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(async_lines.len(), 5);
    for resp in &async_lines[..4] {
        assert_eq!(resp["error"]["code"], -32600);
    }
    assert_eq!(async_lines[4]["id"], 7);

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug18_ui_sync_trigger_offline_flag_and_steer_route_body_limit() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    cfg.scope.enable_bounty_targets_data = false;
    let daemon = DaemonState::open(cfg).await.expect("open");

    let cancel = CancellationToken::new();
    let handle = start_ui_server(daemon.clone(), "127.0.0.1:0", false, cancel)
        .await
        .expect("start ui");
    let port = handle.local_addr().port();
    let base = format!("http://127.0.0.1:{port}");
    let client = build_feed_http_client(
        ["127.0.0.1"],
        std::time::Duration::from_secs(5),
        "lodestone-regression-test/0.1",
        true,
    )
    .expect("client");

    // 1. POST /api/sync/trigger accepts empty body, {"offline_only": true}, {"offline_only": false}, rejects bad JSON.
    for body_opt in [
        None,
        Some(r#"{"offline_only":true}"#),
        Some(r#"{"offline_only":false}"#),
    ] {
        let mut req = client
            .request(reqwest::Method::POST, &format!("{base}/api/sync/trigger"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token());
        if let Some(b) = body_opt {
            req = req.header("content-type", "application/json").body(b);
        }
        let resp = req.send().await.expect("sync trigger");
        assert_eq!(resp.status(), StatusCode::OK);
    }
    let bad_sync = client
        .request(reqwest::Method::POST, &format!("{base}/api/sync/trigger"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .body("{invalid")
        .send()
        .await
        .expect("bad sync");
    assert_eq!(bad_sync.status(), StatusCode::BAD_REQUEST);

    // 2. POST /api/steer enforces route-level DefaultBodyLimit (64 KiB) -> 413 PAYLOAD_TOO_LARGE.
    let huge = vec![b'a'; 70 * 1024];
    let oversized = client
        .request(reqwest::Method::POST, &format!("{base}/api/steer"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .body(huge)
        .send()
        .await
        .expect("oversized steer");
    assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);

    // 3. Embedded dashboard preserves focused RPS input across 5s refreshes.
    let index_html = client
        .get(&format!("{base}/"))
        .unwrap()
        .send()
        .await
        .expect("get index")
        .text()
        .await
        .expect("html");
    assert!(index_html.contains("rpsDrafts"));
    assert!(index_html.contains("dataset.rpsProg"));

    handle.shutdown().await;
    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bug20_run_single_cycle_stage_mapping_permanent_scope_denial_and_steering_load_sanitization(
) {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    // 1. SteeringController::load_or_default drops invalid rps_cap_override & normalizes muted_assets.
    let steer_path = data_dir.join(STEERING_STATE_FILENAME);
    let dirty_json = json!({
        "schema": "lodestone.steering-state/v1",
        "programs": {
            "hackerone:clean": {
                "program_id": "hackerone:clean",
                "priority_multiplier": 99.0,
                "rps_cap_override": -3.0,
                "muted_assets": ["API.CLEAN.EXAMPLE", "   ", "Admin.Clean.Example"]
            }
        },
        "sessions": []
    });
    std::fs::write(&steer_path, serde_json::to_vec_pretty(&dirty_json).unwrap()).unwrap();
    let loaded = SteeringController::load_or_default(steer_path).expect("load sanitized");
    let st = loaded.program_state("hackerone:clean");
    assert_eq!(st.priority_multiplier, 4.0);
    assert_eq!(st.rps_cap_override, None);
    assert!(st.muted_assets.contains("api.clean.example"));
    assert!(st.muted_assets.contains("admin.clean.example"));
    assert_eq!(st.muted_assets.len(), 2);

    // 2. run_single_cycle maps stage -> action_kind/scope_action and terminates permanently denied units.
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("cycle_data");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let passive_only = make_program(
        "hackerone:passive",
        "passive.example",
        true,
        AutomationPolicy::PassiveOnly,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(passive_only, Vec::new(), Vec::new())
        .await
        .expect("swap");

    let now = now_unix_secs();
    // Out-of-scope excluded asset -> CancelledScopeRevoked (NOT infinite PausedBackoff!).
    daemon
        .store
        .enqueue_work_unit(WorkUnit {
            work_id: "wk_excl_perm".into(),
            program_id: "hackerone:passive".into(),
            asset_id: "payments.passive.example".into(),
            stage: Stage::TargetedDetection,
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
        .await
        .expect("enqueue excl");

    // In-scope TargetedDetection (active) on PassiveOnly program -> FailedPermanent (AutomationPolicyViolation!).
    daemon
        .store
        .enqueue_work_unit(WorkUnit {
            work_id: "wk_active_on_passive".into(),
            program_id: "hackerone:passive".into(),
            asset_id: "api.passive.example".into(),
            stage: Stage::TargetedDetection,
            priority_score: 9.0,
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
        .expect("enqueue active on passive");

    let _ = daemon.run_single_cycle().await.expect("cycle 1");
    let _ = daemon.run_single_cycle().await.expect("cycle 2");

    let u_excl = daemon
        .store
        .get_work_unit("wk_excl_perm")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(u_excl.status, WorkUnitStatus::CancelledScopeRevoked);
    assert_eq!(u_excl.resume_at_unix, None);

    let u_act = daemon
        .store
        .get_work_unit("wk_active_on_passive")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(u_act.status, WorkUnitStatus::FailedPermanent);
    assert_eq!(u_act.resume_at_unix, None);

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[test]
fn bug14_bug17_bug21_dockerfile_compose_and_cargo_metadata_hardening() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");

    let cargo_toml =
        std::fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("read Cargo.toml");
    assert!(
        cargo_toml.contains("24-tool (19 core, 5 full)"),
        "lodestone-app Cargo.toml description must advertise 24-tool (19 core, 5 full)"
    );

    let dockerfile = std::fs::read_to_string(repo_root.join("Dockerfile")).expect("Dockerfile");
    assert!(
        dockerfile.contains("STOPSIGNAL SIGINT"),
        "Dockerfile must declare STOPSIGNAL SIGINT for clean shutdown"
    );

    for profile in ["2gb", "4gb", "8gb"] {
        let compose = std::fs::read_to_string(
            repo_root
                .join("deploy")
                .join(format!("docker-compose.{profile}.yml")),
        )
        .expect("compose file");
        assert!(
            !compose.contains("127.0.0.1:8420:8420"),
            "docker-compose.{profile}.yml must not contain misleading bridge ports stanza"
        );
        assert!(
            !compose.contains("\n    ports:\n"),
            "docker-compose.{profile}.yml must not publish unreachable loopback bridge ports"
        );
    }
}

#[tokio::test]
async fn bug8_attach_helper_rejects_unreachable_without_creating_db() {
    let dir = tempdir().expect("tempdir");
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let app = Router::new().route("/api/control-plane", get(|| async { Json(json!({})) }));
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let never_dir = dir.path().join("no_db_here");
    let res = lodestone_app::tui::run_tui_attach(
        &never_dir,
        lodestone_app::tui::TuiOptions {
            once: true,
            plain: true,
            attach_url: Some(format!("http://127.0.0.1:{}", addr.port())),
            ..lodestone_app::tui::TuiOptions::default()
        },
    )
    .await;
    // Empty JSON fails deserialization cleanly WITHOUT creating never_dir or any SQLite file!
    assert!(res.is_err());
    assert!(!never_dir.exists());
    srv.abort();
}

#[tokio::test]
async fn bug201_multibyte_utf8_scheme_checks_never_panic_across_cli_mcp_and_daemon() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg.clone()).await.expect("open");

    let prog = make_program(
        "hackerone:utf8",
        "utf8.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;

    for hostile in ["€€€", "cafééé.example", "straße.example"] {
        // 1. MCP scope_eval must never panic on non-ASCII char boundary at byte 7/8.
        let r = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scope_eval", "arguments": {"target": hostile, "action": "passive"}}
            }))
            .await
            .expect("mcp scope_eval");
        assert_eq!(r["result"]["isError"], false);

        // 2. Daemon MuteAsset steering must never panic on non-ASCII targets.
        let out = daemon
            .apply_steering(SteeringCommand {
                actor: "test".into(),
                action: SteeringAction::MuteAsset {
                    program_id: "hackerone:utf8".into(),
                    asset_canonical: hostile.into(),
                    muted: true,
                },
                reason: None,
            })
            .await
            .expect("mute utf8");
        assert!(!out.accepted);
    }

    daemon.graceful_shutdown().await.expect("shutdown");

    // 3. CLI scope eval must return ExitCode(2) fail-closed without panicking on "€€€" or "cafééé.example".
    for hostile in ["€€€", "cafééé.example"] {
        let code = execute_cli(Cli {
            config: None,
            json: true,
            no_color: true,
            profile: Some("2gb".into()),
            data_dir: Some(cfg.data_dir.clone()),
            shard_index: None,
            shard_total: None,
            command: Commands::Scope {
                action: lodestone_app::cli::ScopeCommands::Eval {
                    target: hostile.into(),
                    action: lodestone_app::cli::CliScopeAction::Passive,
                },
            },
        })
        .await
        .expect("cli scope eval");
        assert_eq!(code, ExitCode::from(2));
    }
}

#[tokio::test]
async fn bug201_collision_check_and_control_plane_snapshot_never_leak_finding_secrets() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let prog = make_program(
        "hackerone:secretcol",
        "secretcol.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    let finding = make_secret_finding("hackerone:secretcol", "secretcol.example");
    let fkey = finding.finding_key.clone();
    let target_url = finding.target_url.clone();
    daemon
        .store
        .insert_finding_dedupe(finding)
        .await
        .expect("insert secret finding");

    let hyp =
        lodestone_core::Hypothesis::new("hackerone:secretcol", &target_url, "CWE-200", 0.5, 8);
    daemon
        .store
        .upsert_hypothesis(hyp)
        .await
        .expect("upsert hyp");

    // 1. Direct collision_check by finding_key MUST NOT leak raw secrets.
    let col = daemon
        .check_collision_and_pivots(
            &lodestone_app::control_plane::CollisionCheckQuery::FindingKey {
                finding_key: fkey.clone(),
            },
        )
        .await
        .expect("collision_check");
    let col_json = serde_json::to_string(&col).unwrap();
    assert!(!col_json.contains(&synth_aws_key()));
    assert!(!col_json.contains("super_secret_token_9999999999999999"));

    // 2. MCP collision_check MUST NOT leak raw secrets.
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let mcp_col = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "collision_check", "arguments": {"finding_key": fkey}}
        }))
        .await
        .expect("mcp collision_check");
    assert_eq!(mcp_col["result"]["isError"], false);
    let mcp_col_json = serde_json::to_string(&mcp_col).unwrap();
    assert!(!mcp_col_json.contains(&synth_aws_key()));
    assert!(!mcp_col_json.contains("super_secret_token_9999999999999999"));

    // 3. ControlPlaneSnapshot (including collision_pivots & findings_review) MUST NOT leak raw secrets.
    let snap = daemon
        .control_plane_snapshot(false)
        .await
        .expect("snapshot");
    let snap_json = serde_json::to_string(&snap).unwrap();
    assert!(!snap_json.contains(&synth_aws_key()));
    assert!(!snap_json.contains("super_secret_token_9999999999999999"));

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn wave2a_all_six_sota_frontiers_wired_across_daemon_snapshot_cli_and_mcp() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg.clone()).await.expect("open");

    let alpha = make_program(
        "hackerone:alpha",
        "alpha.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    let beta = make_program(
        "hackerone:beta",
        "beta.example",
        true,
        AutomationPolicy::ActiveAllowed,
        5.0,
    );
    daemon
        .store
        .scope_snapshot_swap(alpha, Vec::new(), Vec::new())
        .await
        .expect("swap alpha");
    daemon
        .store
        .scope_snapshot_swap(beta, Vec::new(), Vec::new())
        .await
        .expect("swap beta");

    // Seed shared public tech assets across alpha & beta for Frontier 3 BlastRadius correlation.
    let now = now_unix_secs();
    for (pid, asset) in [
        ("hackerone:alpha", "graphql.alpha.example"),
        ("hackerone:beta", "graphql.beta.example"),
    ] {
        daemon
            .store
            .upsert_asset(lodestone_store::AssetRecord {
                asset_id: lodestone_store::AssetRecord::deterministic_id(pid, asset),
                program_id: pid.into(),
                canonical_value: asset.into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: now,
                last_seen_at: now,
                metadata_json: "{}".into(),
                updated_at: now,
            })
            .await
            .expect("upsert asset");
    }

    // Seed 2 findings on alpha (one with a secret) for Frontier 5 Shapley + RootCause clustering.
    let f1 = make_secret_finding("hackerone:alpha", "alpha.example");
    let mut f2 = make_secret_finding("hackerone:alpha", "alpha.example");
    f2.finding_key = compute_finding_key(
        "hackerone:alpha",
        "https://api.alpha.example/v1/export/csv",
        "secret-leak-rule-2",
        "m2",
    );
    f2.target_url = "https://api.alpha.example/v1/export/csv".into();
    f2.rule_id = "secret-leak-rule-2".into();
    f2.title = "Secondary export symptom".into();
    daemon
        .store
        .insert_finding_dedupe(f1)
        .await
        .expect("insert f1");
    daemon
        .store
        .insert_finding_dedupe(f2)
        .await
        .expect("insert f2");

    // Seed hypothesis + live HypothesisEProcess + ComplianceStressMartingale for Frontier 6.
    let hyp = lodestone_core::Hypothesis::new(
        "hackerone:alpha",
        "https://graphql.alpha.example/graphql",
        "CWE-639",
        0.75,
        8,
    );
    let hyp_id = hyp.id.clone();
    daemon
        .store
        .upsert_hypothesis(hyp)
        .await
        .expect("upsert hyp");
    {
        let mut ep = lodestone_valuation::HypothesisEProcess::default();
        for _ in 0..8 {
            let _ = ep.observe_score(0.95);
        }
        daemon.e_processes.lock().insert(hyp_id, ep);
        daemon.compliance_martingale.lock().observe(
            "graphql.alpha.example",
            lodestone_valuation::PassiveResponseTelemetry {
                status_code: 429,
                latency_ms: 850.0,
                baseline_latency_ms: 120.0,
            },
        );
    }

    // Seed Frontier 2 passive posture regression (strong -> weak CSP).
    let strong = lodestone_runner::RawCaptureInput {
        program_id: "hackerone:alpha".into(),
        origin_url: "https://graphql.alpha.example".into(),
        captured_at_unix: now - 60,
        status_code: 200,
        body_len_bytes: Some(512),
        headers: vec![
            ("Content-Type".into(), "application/json".into()),
            (
                "Content-Security-Policy".into(),
                "default-src 'none'; script-src 'strict-dynamic' 'nonce-AbCdEf123456'; frame-ancestors 'none'; object-src 'none'".into(),
            ),
        ],
        ..lodestone_runner::RawCaptureInput::default()
    };
    let weak = lodestone_runner::RawCaptureInput {
        captured_at_unix: now,
        headers: vec![
            ("Content-Type".into(), "application/json".into()),
            (
                "Content-Security-Policy".into(),
                "default-src *; script-src 'unsafe-inline' 'unsafe-eval'".into(),
            ),
        ],
        ..strong.clone()
    };
    let _ = daemon.ingest_posture_capture(&strong);
    let reg_rep = daemon.ingest_posture_capture(&weak);
    assert!(!reg_rep.regressions.is_empty());

    // 1. ControlPlaneSnapshot.frontiers populates ALL 6 engines cleanly & redacts secrets!
    let snap = daemon
        .control_plane_snapshot(false)
        .await
        .expect("snapshot");
    assert_eq!(snap.frontiers.race_summary.programs_evaluated, 2);
    assert!(snap
        .frontiers
        .race_summary
        .shortest_half_life_hours
        .is_some());
    assert!(
        snap.frontiers
            .posture_regressions
            .total_regressions_detected
            >= 1
    );
    assert!(snap.frontiers.blast_radius.auto_submit_prohibited);
    assert!(snap.frontiers.blast_radius.portfolio_hhi.hhi >= 0.0);
    assert!(!snap.frontiers.blast_radius.top_opportunities.is_empty());
    for opp in &snap.frontiers.blast_radius.top_opportunities {
        assert!(opp.requires_target_scope_recheck);
        assert!(opp.requires_gatekeeper_approval);
        assert!(opp.independent_oracle_required);
        assert!(opp.auto_submit_prohibited);
    }
    assert!(!snap.frontiers.eig_policy_summary.is_empty());
    assert!(snap.frontiers.eig_policy_summary[0].passive_analysis_only);
    assert!(snap.frontiers.eig_policy_summary[0].auto_submit_prohibited);
    assert!(snap.frontiers.shapley_clusters.auto_submit_prohibited);
    assert!(!snap.frontiers.shapley_clusters.shapley_reports.is_empty());
    let fdr = snap
        .frontiers
        .fdr_certificate
        .as_ref()
        .expect("fdr certificate present");
    assert_eq!(fdr.total_hypotheses, 1);
    assert!(fdr.guaranteed_fdr_upper_bound <= fdr.alpha_fdr + 1e-12);
    assert_eq!(snap.frontiers.compliance_stress.tracked_origins, 1);
    let snap_json = serde_json::to_string(&snap).unwrap();
    assert!(!snap_json.contains(&synth_aws_key()));
    assert!(!snap_json.contains("super_secret_token_9999999999999999"));

    // 2. All 5 new read-only MCP core tools work end-to-end under McpProfile::Core (19 core / 24 full).
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    for (idx, (tool, args)) in [
        ("competition_race", json!({"program_id": "hackerone:alpha"})),
        ("posture_drift", json!({"program_id": "hackerone:alpha"})),
        (
            "blast_radius_scan",
            json!({"program_id": "hackerone:alpha"}),
        ),
        (
            "policy_matrix_audit",
            json!({"program_id": "hackerone:alpha"}),
        ),
        (
            "chain_shapley_cluster",
            json!({"program_id": "hackerone:alpha"}),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": (idx + 20) as i64,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args}
            }))
            .await
            .expect("mcp frontier tool");
        assert_eq!(
            resp["result"]["isError"], false,
            "MCP tool `{tool}` failed: {resp}"
        );
        let resp_str = serde_json::to_string(&resp).unwrap();
        assert!(!resp_str.contains(&synth_aws_key()));
        assert!(!resp_str.contains("super_secret_token_9999999999999999"));
    }

    // 3. FIDES fail-closed check on MCP blast_radius_scan with Restricted facet -> isError = true!
    let restricted_facet = lodestone_evidence::LabeledFacet::new(
        lodestone_evidence::FingerprintFacet::TechCpeVersion("graphql".into()),
        FidesLabel {
            confidentiality: lodestone_core::Confidentiality::Restricted,
            integrity: lodestone_core::Integrity::High,
            provenance: lodestone_core::DataProvenance {
                source: "test:secret".into(),
                captured_at_unix: now,
            },
        },
    );
    let fides_reject = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "blast_radius_scan",
                "arguments": {
                    "program_id": "hackerone:alpha",
                    "facets": [restricted_facet]
                }
            }
        }))
        .await
        .expect("fides reject");
    assert_eq!(
        fides_reject["result"]["isError"], true,
        "Restricted FIDES facet MUST be rejected fail-closed by MCP blast_radius_scan"
    );

    daemon.graceful_shutdown().await.expect("shutdown");

    // 4. All 5 new CLI commands + scorecard --fdr execute cleanly end-to-end!
    for cmd in [
        Commands::Race {
            program: Some("hackerone:alpha".into()),
        },
        Commands::Drift {
            program: Some("hackerone:alpha".into()),
        },
        Commands::BlastRadius {
            program: Some("hackerone:alpha".into()),
        },
        Commands::PolicyMatrix {
            program: Some("hackerone:alpha".into()),
        },
        Commands::Findings {
            action: FindingsCommands::Cluster {
                program: Some("hackerone:alpha".into()),
            },
        },
        Commands::Scorecard { fdr: true },
    ] {
        let code = execute_cli(Cli {
            config: None,
            json: true,
            no_color: true,
            profile: Some("2gb".into()),
            data_dir: Some(cfg.data_dir.clone()),
            shard_index: None,
            shard_total: None,
            command: cmd,
        })
        .await
        .expect("cli frontier command");
        assert_eq!(code, ExitCode::SUCCESS);
    }
}

#[tokio::test]
async fn bug230_wave2a_audit_regressions_all_six_bugs_and_hardening() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");
    let now = now_unix_secs();

    for (pid, domain) in [
        ("hackerone:alpha", "alpha.example"),
        ("hackerone:beta", "beta.example"),
        ("hackerone:gamma", "gamma.example"),
        ("hackerone:delta", "delta.example"),
        ("hackerone:zombie", "zombie.example"),
    ] {
        let p = make_program(pid, domain, true, AutomationPolicy::ActiveAllowed, 5.0);
        daemon
            .store
            .scope_snapshot_swap(p, Vec::new(), Vec::new())
            .await
            .expect("swap program");
    }

    // -------------------------------------------------------------------------
    // #230-1 [HIGH]: Cross-program isolation in `policy_matrix_audit` + NaN log_odds guard
    // -------------------------------------------------------------------------
    daemon.observe_role_policy(
        "hackerone:alpha",
        &lodestone_valuation::PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/invoices/{id}".into(),
            verb: lodestone_valuation::PolicyVerb::Get,
            state: lodestone_valuation::PolicyCellState::Allow,
            resource_owner_tenant: Some("tenant_a".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 2_500.0,
        },
    );
    daemon.observe_role_policy(
        "hackerone:alpha",
        &lodestone_valuation::PolicyObservation {
            role_id: "tenant_a_user".into(),
            tenant_id: Some("tenant_a".into()),
            declared_privilege_rank: Some(10),
            resource_template: "/api/v1/invoices/{id}".into(),
            verb: lodestone_valuation::PolicyVerb::Get,
            state: lodestone_valuation::PolicyCellState::Drift,
            resource_owner_tenant: Some("tenant_b".into()),
            has_tenant_scope_predicate: false,
            openapi_security_schemes: vec!["bearerAuth".into()],
            observed_structural_hash: None,
            expected_finding_ev_usd: 2_500.0,
        },
    );
    let mut extreme_hyp = lodestone_core::Hypothesis::new(
        "hackerone:beta",
        "https://api.beta.example/v1/profile",
        "CWE-639",
        0.5,
        8,
    );
    extreme_hyp.log_odds = 1e308;
    daemon
        .store
        .upsert_hypothesis(extreme_hyp)
        .await
        .expect("upsert extreme hyp");

    let alpha_pm = daemon
        .policy_matrix_audit(Some("hackerone:alpha"))
        .await
        .expect("alpha policy_matrix");
    assert_eq!(alpha_pm.len(), 1);
    assert!(
        !alpha_pm[0].anomalies.is_empty(),
        "alpha must detect its own CrossTenantSymmetryGap anomaly"
    );

    let beta_pm = daemon
        .policy_matrix_audit(Some("hackerone:beta"))
        .await
        .expect("beta policy_matrix");
    assert_eq!(beta_pm.len(), 1);
    assert!(
        beta_pm[0].anomalies.is_empty(),
        "beta MUST NOT receive alpha's anomalies: {:?}",
        beta_pm[0].anomalies
    );
    assert!(
        beta_pm[0].inferred_role_hierarchy.is_empty(),
        "beta MUST NOT inherit alpha's role hierarchy"
    );
    assert!(beta_pm[0]
        .top_action_rankings
        .iter()
        .all(|r| r.eig_bits.is_finite() && r.eig_roi_usd_bits_per_step.is_finite()));

    let unknown_pm = daemon
        .policy_matrix_audit(Some("hackerone:unknown"))
        .await
        .expect("unknown policy_matrix");
    assert!(
        unknown_pm.is_empty(),
        "unknown program MUST NOT inherit alpha's policy solver: {unknown_pm:?}"
    );

    // -------------------------------------------------------------------------
    // #230-2 [HIGH]: SecretRedactor check runs BEFORE lowercasing in `blast_radius_scan_with_facets`
    // #230-4 [MEDIUM]: Pre-indexed rich facets merge with SQLite programs/assets & invalid ID fails closed
    // -------------------------------------------------------------------------
    let dirty_alpha_url = format!("https://graphql.alpha.example/{}", synth_aws_key());
    for (pid, asset) in [
        ("hackerone:alpha", dirty_alpha_url.as_str()),
        ("hackerone:gamma", "graphql.gamma.example"),
        ("hackerone:delta", "graphql.delta.example"),
    ] {
        daemon
            .store
            .upsert_asset(lodestone_store::AssetRecord {
                asset_id: lodestone_store::AssetRecord::deterministic_id(pid, asset),
                program_id: pid.into(),
                canonical_value: asset.into(),
                asset_kind: "url".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: now,
                last_seen_at: now,
                metadata_json: "{}".into(),
                updated_at: now,
            })
            .await
            .expect("upsert asset");
    }

    let shared_openapi = lodestone_evidence::LabeledFacet::public_declassified(
        lodestone_evidence::FingerprintFacet::OpenApiSkeletonHash(
            "0123456789abcdef0123456789abcdef".into(),
        ),
        "test:openapi",
        now,
    );
    daemon
        .register_blast_radius_program(lodestone_evidence::ProgramPortfolioProfile::active(
            "hackerone:alpha",
            4_000.0,
        ))
        .expect("register alpha");
    daemon
        .register_blast_radius_program(lodestone_evidence::ProgramPortfolioProfile::active(
            "hackerone:beta",
            5_000.0,
        ))
        .expect("register beta");
    daemon
        .index_blast_radius_asset(&lodestone_evidence::AuthorizedAssetFingerprint {
            program_id: "hackerone:alpha".into(),
            asset_canonical: "api.alpha.example".into(),
            facets: vec![shared_openapi.clone()],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("shared-openapi-vendor".into()),
        })
        .expect("index alpha openapi");
    daemon
        .index_blast_radius_asset(&lodestone_evidence::AuthorizedAssetFingerprint {
            program_id: "hackerone:beta".into(),
            asset_canonical: "api.beta.example".into(),
            facets: vec![shared_openapi],
            first_mover_prob: None,
            collision_prob: None,
            vendor_cluster: Some("shared-openapi-vendor".into()),
        })
        .expect("index beta openapi");

    // Pre-indexed OpenApiSkeletonHash query on alpha (custom_facets = None) MUST match beta!
    let alpha_blast = daemon
        .blast_radius_scan(Some("hackerone:alpha"))
        .await
        .expect("alpha blast scan");
    assert!(
        alpha_blast
            .top_opportunities
            .iter()
            .any(|o| o.target_program_id == "hackerone:beta"),
        "alpha pre-indexed OpenApiSkeletonHash must correlate to beta: {:?}",
        alpha_blast.top_opportunities
    );

    // SQLite-only programs gamma -> delta MUST STILL be indexed & correlated even though alpha/beta are pre-indexed!
    let gamma_blast = daemon
        .blast_radius_scan(Some("hackerone:gamma"))
        .await
        .expect("gamma blast scan");
    assert!(
        gamma_blast
            .top_opportunities
            .iter()
            .any(|o| o.target_program_id == "hackerone:delta"),
        "SQLite-only gamma/delta must not be skipped when alpha/beta are pre-indexed: {:?}",
        gamma_blast.top_opportunities
    );
    let gamma_json = serde_json::to_string(&gamma_blast).unwrap();
    let aws_upper = synth_aws_key();
    let aws_lower = aws_upper.to_ascii_lowercase();
    assert!(!gamma_json.contains(&aws_upper));
    assert!(
        !gamma_json.contains(&aws_lower),
        "pre-lowercased AWS key MUST NEVER leak into BlastRadiusSnapshot: {gamma_json}"
    );

    // Invalid/secret source_program_id MUST fail closed instead of silently returning empty reports!
    assert!(
        daemon
            .blast_radius_scan(Some(&aws_upper))
            .await
            .is_err(),
        "secret-bearing source_program_id must fail closed"
    );

    // -------------------------------------------------------------------------
    // #230-3 [HIGH]: `fleet_fdr_certificate` uses `e_value()` (NOT `max_e_value()`) & neutral 1.0 when unprobed
    // -------------------------------------------------------------------------
    let mut h_spiked = lodestone_core::Hypothesis::new(
        "hackerone:alpha",
        "https://api.alpha.example/v1/spiked",
        "CWE-639",
        0.50,
        8,
    );
    h_spiked.seen_action_hashes.insert(1_u64);
    let h_spiked_id = h_spiked.id.clone();
    daemon
        .store
        .upsert_hypothesis(h_spiked)
        .await
        .expect("upsert spiked");
    {
        let mut ep = lodestone_valuation::HypothesisEProcess::default();
        for _ in 0..32 {
            let _ = ep.observe_score(0.98);
            if ep.max_e_value() >= 75.0 {
                break;
            }
        }
        assert!(
            ep.max_e_value() >= 75.0,
            "setup: spike must exceed 3-hypothesis e-BH threshold 60.0 (got max_e={})",
            ep.max_e_value()
        );
        // Subsequent null/benign scores reduce E_t below the 3-hypothesis e-BH threshold (60.0),
        // while max_e_value() stays >= 75.0 (so buggy `max_e_value()` would falsely certify!).
        for _ in 0..16 {
            let _ = ep.observe_score(0.0);
        }
        assert!(
            ep.e_value() < 55.0,
            "setup: subsequent benign evidence must pull E_t below 55.0 (got e={}, max_e={})",
            ep.e_value(),
            ep.max_e_value()
        );
        daemon.e_processes.lock().insert(h_spiked_id, ep);
    }

    // Unprobed high-prior hypothesis (prior 0.96 => odds 24.0 if mistakenly used without probes!)
    let h_unprobed = lodestone_core::Hypothesis::new(
        "hackerone:alpha",
        "https://api.alpha.example/v1/unprobed",
        "CWE-639",
        0.96,
        8,
    );
    assert!(h_unprobed.seen_action_hashes.is_empty());
    assert!(h_unprobed.proof_receipt.is_none());
    daemon
        .store
        .upsert_hypothesis(h_unprobed)
        .await
        .expect("upsert unprobed");

    // Refuted hypothesis with huge log_odds MUST yield e_value = 0.0 (never false discovery!)
    let mut h_refuted = lodestone_core::Hypothesis::new(
        "hackerone:alpha",
        "https://api.alpha.example/v1/refuted",
        "CWE-200",
        0.99,
        8,
    );
    h_refuted.seen_action_hashes.insert(2_u64);
    h_refuted.state = lodestone_core::HypothesisState::Refuted;
    daemon
        .store
        .upsert_hypothesis(h_refuted)
        .await
        .expect("upsert refuted");

    let cert = daemon
        .fleet_fdr_certificate(Some("hackerone:alpha"))
        .await
        .expect("fdr cert");
    assert_eq!(cert.total_hypotheses, 3);
    assert_eq!(
        cert.discovered_count, 0,
        "spiked-then-refuted E_t<1, unprobed high-prior, and NaN hypotheses MUST produce 0 FDR discoveries: {cert:?}"
    );

    // -------------------------------------------------------------------------
    // #230-5 [MEDIUM]: `posture_drift_report(Some(pid))` accurately counts healthy snapshots & origins
    // -------------------------------------------------------------------------
    for (idx, origin) in [
        "https://a1.gamma.example",
        "https://a1.gamma.example",
        "https://a1.gamma.example",
        "https://a2.gamma.example",
        "https://a2.gamma.example",
    ]
    .into_iter()
    .enumerate()
    {
        let clean = lodestone_runner::RawCaptureInput {
            program_id: "hackerone:gamma".into(),
            origin_url: origin.into(),
            captured_at_unix: now - 300 + (idx as i64) * 30,
            status_code: 200,
            body_len_bytes: Some(256),
            headers: vec![
                ("Content-Type".into(), "application/json".into()),
                (
                    "Content-Security-Policy".into(),
                    "default-src 'none'; frame-ancestors 'none'".into(),
                ),
            ],
            ..lodestone_runner::RawCaptureInput::default()
        };
        let rep = daemon.ingest_posture_capture(&clean);
        assert!(rep.regressions.is_empty());
    }
    let gamma_drift = daemon
        .posture_drift_report(Some("hackerone:gamma"))
        .await
        .expect("gamma posture drift");
    assert_eq!(gamma_drift.tracked_origins, 2);
    assert_eq!(gamma_drift.total_snapshots_ingested, 5);
    assert_eq!(gamma_drift.total_regressions_detected, 0);
    assert!(gamma_drift.recent_reports.is_empty());

    // -------------------------------------------------------------------------
    // #230-6 [MEDIUM]: `competition_race_snapshot` derives `stale_queue_age_hours` -> ZombieUnresponsive
    // -------------------------------------------------------------------------
    let stale_ts = now - 1_600 * 3_600; // 1,600h > 1,440h zombie SLA threshold
    let mut zombie_finding = make_secret_finding("hackerone:zombie", "zombie.example");
    zombie_finding.status = FindingStatus::PendingHumanReview;
    zombie_finding.first_seen_unix = stale_ts;
    zombie_finding.last_seen_unix = stale_ts;
    daemon
        .store
        .insert_finding_dedupe(zombie_finding)
        .await
        .expect("insert stale finding");

    let zombie_race = daemon
        .competition_race_snapshot(Some("hackerone:zombie"))
        .await
        .expect("zombie race");
    assert_eq!(zombie_race.programs_evaluated, 1);
    assert_eq!(zombie_race.zombie_program_count, 1);
    assert_eq!(zombie_race.zombie_alerts.len(), 1);
    assert_eq!(
        zombie_race.zombie_alerts[0].verdict,
        lodestone_valuation::ZombieProgramVerdict::ZombieUnresponsive
    );

    // -------------------------------------------------------------------------
    // #230 Low Hardening: `chain_shapley_cluster` scrubs secret filter & MCP pre-checks oversized facets
    // -------------------------------------------------------------------------
    let dirty_filter = format!("hackerone:{}", synth_aws_key());
    let empty_cluster = daemon
        .chain_shapley_cluster(Some(&dirty_filter))
        .await
        .expect("empty cluster");
    let cluster_json = serde_json::to_string(&empty_cluster).unwrap();
    assert!(!cluster_json.contains(&synth_aws_key()));

    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let oversized_facets: Vec<Value> = (0..=lodestone_app::mcp::MAX_MCP_QUERY_LIMIT)
        .map(|i| json!({"bad": i}))
        .collect();
    let mcp_oversized = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {
                "name": "blast_radius_scan",
                "arguments": {
                    "program_id": "hackerone:alpha",
                    "facets": oversized_facets
                }
            }
        }))
        .await
        .expect("oversized mcp facets");
    assert_eq!(mcp_oversized["result"]["isError"], true);
    let err_txt = serde_json::to_string(&mcp_oversized).unwrap();
    assert!(
        err_txt.contains("MAX_MCP_QUERY_LIMIT"),
        "MCP blast_radius_scan must reject oversized facets BEFORE deserialization: {err_txt}"
    );

    daemon.graceful_shutdown().await.expect("shutdown");
}
