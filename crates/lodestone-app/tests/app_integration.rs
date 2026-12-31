//! End-to-end integration tests for `lodestone-app` covering CLI subcommands,
//! live host `doctor --json`, 2-shard brokerless signed CRDT `sync export|import`,
//! offline `chaos sync --fixture`, `demo`, `verify-evidence`, and `bench`.

use std::process::ExitCode;

use lodestone_app::cli::{
    execute_cli, ChaosCommands, Cli, CliScopeAction, Commands, FindingsCommands, InitArgs,
    ScopeCommands, SyncCommands,
};
use lodestone_app::config::LodestoneConfig;
use lodestone_app::daemon::DaemonState;
use lodestone_core::{
    now_unix_secs, AssetKind, ChaosIndexEntry, Finding, FindingSeverity, FindingStatus,
    PayoutTable, Platform, PodProfile, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeRule,
    ShardConfig, StateStore,
};
use lodestone_scope::{compute_rule_id, finalize_program_record};
use tempfile::tempdir;

fn make_cli(data_dir: &std::path::Path, shard: ShardConfig, command: Commands) -> Cli {
    Cli {
        config: None,
        json: true,
        no_color: true,
        trace_jsonl: false,
        profile: Some("2gb".into()),
        data_dir: Some(data_dir.to_path_buf()),
        shard_index: Some(shard.index),
        shard_total: Some(shard.total),
        command,
    }
}

fn sample_program(id: &str) -> ProgramRecord {
    let inc = AssetKind::WildcardDomain {
        base_domain: "example.test".into(),
        include_apex: true,
    };
    let mut raw = ProgramRecord {
        program_id: id.into(),
        platform: Platform::HackerOne,
        name: "Example Corp".into(),
        url: "https://hackerone.com/example".into(),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            ..ProgramPolicy::default()
        },
        payout_table: PayoutTable {
            low: Some((200, 500)),
            medium: Some((1_000, 3_000)),
            high: Some((5_000, 10_000)),
            critical: Some((15_000, 30_000)),
        },
        includes: vec![ScopeRule {
            rule_id: compute_rule_id(&inc, "*.example.test", false),
            raw_identifier: "*.example.test".into(),
            kind: inc,
            canonical: "*.example.test".into(),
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

#[tokio::test]
async fn live_doctor_detects_ecosystem_and_pd_binaries() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().to_path_buf();
    let state = DaemonState::open(cfg).await.expect("open");

    let report = state.doctor_report().await;
    assert!(report.zero_auto_submission_enforced);
    assert!(report.data_dir_writable);
    assert_eq!(report.ecosystem.tools.len(), 11);
    assert!(!report.ecosystem.tools.contains_key("proofrig"));
    assert!(report.recon_binaries.len() >= 15);

    state.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn two_shard_sync_export_import_converges_and_rejects_tamper() {
    let dir = tempdir().expect("tempdir");
    let shard0_dir = dir.path().join("shard0");
    let shard1_dir = dir.path().join("shard1");

    let mut cfg0 = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg0.data_dir = shard0_dir.clone();
    cfg0.shard = ShardConfig::new(0, 2).expect("s0");
    let st0 = DaemonState::open(cfg0).await.expect("open0");

    let prog = sample_program("hackerone:example");
    st0.store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");
    let now = now_unix_secs();
    let finding = Finding {
        finding_key: "fk_sync_test_001".into(),
        program_id: "hackerone:example".into(),
        platform: Platform::HackerOne,
        target_url: "https://api.example.test/v1/export".into(),
        rule_id: "cwe-639-bola".into(),
        matcher_name: "owner_canary".into(),
        title: "Cross-Tenant Read".into(),
        severity: FindingSeverity::High,
        status: FindingStatus::PendingHumanReview,
        cwe_id: Some("CWE-639".into()),
        cve_id: None,
        cvss_vector: None,
        cvss_score: Some(7.5),
        redacted_evidence: "redacted".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    };
    st0.store
        .insert_finding_dedupe(finding)
        .await
        .expect("finding");

    let bundle_path = dir.path().join("delta-s0.json");
    let (_bundle, vk) = st0
        .export_sync_bundle(0, &bundle_path)
        .await
        .expect("export");
    let pubkey_hex = hex::encode(vk.to_bytes());
    st0.graceful_shutdown().await.expect("shutdown0");

    // Import into shard 1 via CLI subcommand.
    let code = execute_cli(make_cli(
        &shard1_dir,
        ShardConfig::new(1, 2).expect("s1"),
        Commands::Sync {
            action: SyncCommands::Import {
                bundle: bundle_path.clone(),
                pubkey: pubkey_hex.clone(),
            },
        },
    ))
    .await
    .expect("import cli");
    assert_eq!(code, ExitCode::SUCCESS);

    // Verify shard 1 now contains the synced program & finding!
    let mut cfg1 = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg1.data_dir = shard1_dir;
    cfg1.shard = ShardConfig::new(1, 2).expect("s1");
    let st1 = DaemonState::open(cfg1).await.expect("open1");
    let synced_finding = st1
        .store
        .get_finding("fk_sync_test_001")
        .await
        .expect("get")
        .expect("present on shard1");
    assert_eq!(synced_finding.status, FindingStatus::PendingHumanReview);

    // Tamper 1 byte in bundle JSON and verify fail-closed rejection!
    let tampered = std::fs::read_to_string(&bundle_path)
        .expect("read")
        .replace("\"record_count\": ", "\"record_count\": 9999");
    let tampered_path = dir.path().join("delta-tampered.json");
    std::fs::write(&tampered_path, tampered).expect("write tampered");
    assert!(st1
        .import_sync_bundle(&tampered_path, &pubkey_hex)
        .await
        .is_err());

    st1.graceful_shutdown().await.expect("shutdown1");
}

#[tokio::test]
async fn cli_init_demo_verify_evidence_chaos_fixture_and_daemon_smoke() {
    let dir = tempdir().expect("tempdir");
    let cfg_path = dir.path().join("lodestone.toml");
    let data_dir = dir.path().join("data");
    let demo_dir = dir.path().join("demo");
    let shard = ShardConfig::default();

    // 1. init
    let init_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Init(InitArgs {
            out: cfg_path.clone(),
            force: true,
        }),
    ))
    .await
    .expect("init");
    assert_eq!(init_code, ExitCode::SUCCESS);
    assert!(cfg_path.is_file());

    // 2. demo + verify-evidence
    let demo_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Demo {
            out_dir: demo_dir.clone(),
        },
    ))
    .await
    .expect("demo");
    assert_eq!(demo_code, ExitCode::SUCCESS);

    let bundle_path = demo_dir.join("evidence-bundle.json");
    assert!(bundle_path.is_file());
    let verify_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::VerifyEvidence {
            bundle: bundle_path,
            pubkey: None,
        },
    ))
    .await
    .expect("verify-evidence");
    assert_eq!(verify_code, ExitCode::SUCCESS);

    // 3. chaos sync against offline fixture + status
    let fixture_path = dir.path().join("chaos-index.json");
    let entries = vec![ChaosIndexEntry {
        name: "Demo".into(),
        program_url: "https://hackerone.com/demo".into(),
        url: "https://chaos-data.projectdiscovery.io/demo.zip".into(),
        count: 42,
        change: 3,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T00:10:03.545555558Z".into(),
        swag: false,
    }];
    std::fs::write(&fixture_path, serde_json::to_vec(&entries).unwrap()).unwrap();
    let chaos_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Chaos {
            action: ChaosCommands::Sync {
                dry_run: true,
                fixture: Some(fixture_path),
                program: None,
                limit: None,
            },
        },
    ))
    .await
    .expect("chaos sync");
    assert_eq!(chaos_code, ExitCode::SUCCESS);

    // 4. scope eval (unconfigured host -> fail-closed exit code 2) + daemon --max-cycles 1 + findings list + bench
    let eval_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Scope {
            action: ScopeCommands::Eval {
                target: "169.254.169.254".into(),
                action: CliScopeAction::ActiveSafe,
            },
        },
    ))
    .await
    .expect("scope eval");
    assert_eq!(eval_code, ExitCode::from(2));

    let daemon_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Daemon {
            with_ui: false,
            max_cycles: Some(1),
            authorized_active: false,
        },
    ))
    .await
    .expect("daemon 1 cycle");
    assert_eq!(daemon_code, ExitCode::SUCCESS);

    let list_code = execute_cli(make_cli(
        &data_dir,
        shard,
        Commands::Findings {
            action: FindingsCommands::List {
                program: None,
                limit: 10,
            },
        },
    ))
    .await
    .expect("findings list");
    assert_eq!(list_code, ExitCode::SUCCESS);

    let bench_code = execute_cli(make_cli(&data_dir, shard, Commands::Bench))
        .await
        .expect("bench");
    assert_eq!(bench_code, ExitCode::SUCCESS);
}
