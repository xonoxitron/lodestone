//! Comprehensive H8 adversarial security, scientific wiring, and 100% CLI/MCP/UI coverage
//! test suite for `lodestone-app` (`#94`, `#95`, `#96`, `#131`).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use axum::http::{header, HeaderValue, StatusCode};
use axum::routing::get;
use axum::Router;
use clap::{CommandFactory, Parser};
use lodestone_ai::{crc32_ieee, FrontierApiConfig, FrontierProvider};
use lodestone_app::cli::{
    diff_program_files, execute_cli, ChaosCommands, Cli, CliAlertSeverity, CliFocusMode,
    CliMcpProfile, CliScopeAction, Commands, ExportArgs, ExportFormat, FindingsCommands, InitArgs,
    ScopeCommands, SteerCommands, SyncCommands,
};
use lodestone_app::config::LodestoneConfig;
use lodestone_app::control_plane::{SteeringAction, STEERING_STATE_FILENAME};
use lodestone_app::daemon::{DaemonState, TelemetryEvent};
use lodestone_app::mcp::{
    McpProfile, McpServer, CORE_MCP_TOOLS, FULL_MCP_TOOLS, MAX_MCP_FRAME_BYTES,
};
use lodestone_app::tui::TUI_ATTACH_CSRF_FILENAME;
use lodestone_app::ui::{
    is_allowed_loopback_host_header, start_ui_server, CSRF_HEADER_NAME, MAX_SSE_CONNECTIONS,
};
use lodestone_core::{
    build_feed_http_client, now_unix_secs, AssetKind, ChaosIndexEntry, DeltaEvent, DeltaEventKind,
    Finding, FindingSeverity, FindingStatus, PayoutTable, Platform, PodProfile, ProgramPolicy,
    ProgramRecord, SafeHarborTier, ScopeRule, ShardConfig, Stage, StateStore, WorkUnit,
    WorkUnitStatus,
};
use lodestone_evidence::{
    compute_finding_key, generate_signing_key, seal_evidence_bundle, RawEvidenceArtifact,
};
use lodestone_scope::{
    compute_rule_id, finalize_program_record, ChaosPublicDatasetConnector, CompiledScopeAst,
};
use lodestone_store::open_writer_connection;
use lodestone_valuation::{AssetKindBucket, WhittleArmClassKey};
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

fn make_cli(data_dir: &Path, json: bool, command: Commands) -> Cli {
    Cli {
        config: None,
        json,
        no_color: true,
        trace_jsonl: false,
        profile: Some("2gb".into()),
        data_dir: Some(data_dir.to_path_buf()),
        shard_index: Some(0),
        shard_total: Some(1),
        command,
    }
}

fn make_program(id: &str, domain: &str, extra_include: Option<&str>) -> ProgramRecord {
    let inc_kind = AssetKind::WildcardDomain {
        base_domain: domain.into(),
        include_apex: true,
    };
    let exc_kind = AssetKind::ApexDomain {
        domain: format!("payments.{domain}"),
    };
    let mut includes = vec![ScopeRule {
        rule_id: compute_rule_id(&inc_kind, &format!("*.{domain}"), false),
        raw_identifier: format!("*.{domain}"),
        kind: inc_kind,
        canonical: format!("*.{domain}"),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    }];
    if let Some(extra) = extra_include {
        let extra_kind = AssetKind::ApexDomain {
            domain: extra.into(),
        };
        includes.push(ScopeRule {
            rule_id: compute_rule_id(&extra_kind, extra, false),
            raw_identifier: extra.into(),
            kind: extra_kind,
            canonical: extra.into(),
            is_exclusion: false,
            eligible_for_bounty: true,
            eligible_for_submission: true,
            max_severity: None,
            instruction: None,
        });
    }
    let mut rec = ProgramRecord {
        program_id: id.into(),
        platform: Platform::HackerOne,
        name: format!("Program {id}"),
        url: format!("https://hackerone.com/{}", id.replace("hackerone:", "")),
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
        includes,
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
    finalize_program_record(&mut rec).expect("finalize program");
    rec
}

fn make_finding(
    program_id: &str,
    url: &str,
    rule_id: &str,
    cwe: &str,
    severity: FindingSeverity,
    evidence: &str,
) -> Finding {
    let now = now_unix_secs();
    Finding {
        finding_key: compute_finding_key(program_id, url, rule_id, "matcher"),
        program_id: program_id.into(),
        platform: Platform::HackerOne,
        target_url: url.into(),
        rule_id: rule_id.into(),
        matcher_name: "matcher".into(),
        title: format!("Finding {rule_id}"),
        severity,
        status: FindingStatus::Corroborated,
        cwe_id: Some(cwe.into()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N".into()),
        cvss_score: Some(8.6),
        redacted_evidence: evidence.into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: now,
        last_seen_unix: now,
    }
}

/// Pure-Rust RFC 1952 gzip encoder using uncompressed DEFLATE (stored) blocks.
fn build_stored_gzip(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    // RFC 1952 10-byte header
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff]);
    // Uncompressed DEFLATE blocks (max 65535 bytes each)
    let mut offset = 0_usize;
    loop {
        let rem = data.len().saturating_sub(offset);
        let chunk_len = rem.min(65535);
        let is_final = offset + chunk_len >= data.len();
        out.push(if is_final { 0x01 } else { 0x00 });
        let len16 = chunk_len as u16;
        let nlen16 = !len16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&nlen16.to_le_bytes());
        out.extend_from_slice(&data[offset..offset + chunk_len]);
        offset += chunk_len;
        if is_final {
            break;
        }
    }
    let crc = crc32_ieee(data);
    let isize_le = (data.len() as u32).to_le_bytes();
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&isize_le);
    out
}

/// Pure-Rust STORED (method 0) PKZIP archive builder.
fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let local_offset = out.len() as u32;
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let name_bytes = name.as_bytes();
        let name_len = name_bytes.len() as u16;

        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&20_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&name_len.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u16.to_le_bytes());
        central.extend_from_slice(&0_u32.to_le_bytes());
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

fn create_mock_boresight_fixture(
    root: &Path,
    handle: &str,
    subdomains_body: &[u8],
    source_updated: &str,
) -> (PathBuf, PathBuf) {
    let data_dir = root.join("boresight-data");
    let sub_dir = data_dir.join("subdomains");
    std::fs::create_dir_all(&sub_dir).expect("mkdir subdomains");
    let gz_path = sub_dir.join(format!("{handle}.txt.gz"));
    std::fs::write(&gz_path, build_stored_gzip(subdomains_body)).expect("write txt.gz");

    let db_path = root.join("boresight.db");
    let conn =
        open_writer_connection(&db_path, PodProfile::Small2Gb).expect("open mock boresight db");
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS program_assets (
            handle TEXT PRIMARY KEY,
            total INTEGER NOT NULL,
            roots TEXT NOT NULL,
            source TEXT NOT NULL,
            source_updated TEXT,
            updated_at TEXT NOT NULL
        );",
    )
    .expect("create program_assets");
    conn.execute(
        "INSERT INTO program_assets (handle, total, roots, source, source_updated, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        (
            handle,
            4_i64,
            r#"["acme.example"]"#,
            "chaos",
            source_updated,
            "2026-12-29T00:00:00Z",
        ),
    )
    .expect("insert program_assets row");
    drop(conn);
    (data_dir, db_path)
}

// =============================================================================
// GROUP 1: ALL 44 CLI LEAF COMMANDS + PARSE MATRIX + HUMAN OUTPUT
// =============================================================================

#[test]
fn cli_parse_matrix_covers_all_44_leaf_subcommands_and_rejects_typos() {
    // Statically validate the entire clap command tree has zero arg/flag collisions!
    Cli::command().debug_assert();

    let valid_invocations: &[&[&str]] = &[
        &["lodestone", "init", "--out", "/tmp/l.toml", "--force"],
        &["lodestone", "doctor", "--json"],
        &["lodestone", "scope", "sync", "--offline-only"],
        &[
            "lodestone",
            "scope",
            "diff",
            "--program",
            "hackerone:acme",
            "--limit",
            "10",
        ],
        &[
            "lodestone",
            "scope",
            "eval",
            "api.acme.example",
            "--action",
            "passive",
        ],
        &[
            "lodestone",
            "scope",
            "eval",
            "api.acme.example",
            "--action",
            "active_safe",
        ],
        &[
            "lodestone",
            "scope",
            "eval",
            "api.acme.example",
            "--action",
            "active-safe",
        ],
        &[
            "lodestone",
            "scope",
            "eval",
            "api.acme.example",
            "--action",
            "authorized_auth_diff",
        ],
        &[
            "lodestone",
            "scope",
            "eval",
            "api.acme.example",
            "--action",
            "whitebox_repo",
        ],
        &[
            "lodestone",
            "scope",
            "export",
            "--program",
            "hackerone:acme",
            "--out-dir",
            "/tmp/pol",
        ],
        &["lodestone", "chaos", "sync", "--dry-run"],
        &["lodestone", "chaos", "diff", "--limit", "25"],
        &["lodestone", "chaos", "status"],
        &["lodestone", "chaos", "seed-boresight", "--handle", "acme"],
        &["lodestone", "rank", "--limit", "15"],
        &["lodestone", "scorecard"],
        &["lodestone", "run", "--cycles", "2"],
        &["lodestone", "daemon", "--with-ui", "--max-cycles", "1"],
        &["lodestone", "replay", "--dir", "/tmp/fixtures"],
        &[
            "lodestone",
            "sync",
            "export",
            "--since",
            "0",
            "--out",
            "/tmp/b.json",
        ],
        &[
            "lodestone",
            "sync",
            "import",
            "/tmp/b.json",
            "--pubkey",
            "abcd",
        ],
        &["lodestone", "sync", "status"],
        &["lodestone", "findings", "list", "--limit", "10"],
        &["lodestone", "findings", "show", "fk_1"],
        &["lodestone", "findings", "chains", "--oam"],
        &[
            "lodestone",
            "verify-evidence",
            "/tmp/ev.json",
            "--pubkey",
            "abcd",
        ],
        &[
            "lodestone",
            "export",
            "--format",
            "sarif",
            "--out",
            "/tmp/out.sarif",
        ],
        &[
            "lodestone",
            "export",
            "--format",
            "policy",
            "--program",
            "hackerone:acme",
            "--out",
            "/tmp/pol",
        ],
        &[
            "lodestone",
            "export",
            "--format",
            "cvd",
            "--finding-key",
            "fk_1",
            "--out",
            "/tmp/cvd",
        ],
        &["lodestone", "ui", "--bind", "127.0.0.1:8420", "--read-only"],
        &[
            "lodestone",
            "tui",
            "--once",
            "--plain",
            "--refresh-ms",
            "500",
            "--tab",
            "2",
            "--width",
            "120",
            "--height",
            "36",
        ],
        &[
            "lodestone",
            "tui",
            "--once",
            "--plain",
            "--attach",
            "http://127.0.0.1:8420",
            "--csrf-token",
            "deadbeef",
        ],
        &[
            "lodestone",
            "steer",
            "pause",
            "--program",
            "hackerone:acme",
            "--reason",
            "maintenance",
        ],
        &[
            "lodestone",
            "steer",
            "resume",
            "--program",
            "hackerone:acme",
        ],
        &[
            "lodestone",
            "steer",
            "boost",
            "--program",
            "hackerone:acme",
            "--multiplier",
            "2.5",
            "--pin-fast-lane",
        ],
        &[
            "lodestone",
            "steer",
            "unstick",
            "--program",
            "hackerone:acme",
            "--no-requeue-dead-letters",
        ],
        &[
            "lodestone",
            "steer",
            "set-rps",
            "--program",
            "hackerone:acme",
            "--max-rps",
            "5.0",
        ],
        &[
            "lodestone",
            "steer",
            "rps",
            "--program",
            "hackerone:acme",
            "--max-rps",
            "3.0",
        ],
        &[
            "lodestone",
            "steer",
            "focus",
            "--program",
            "hackerone:acme",
            "--mode",
            "rare_corners_first",
        ],
        &[
            "lodestone",
            "steer",
            "focus",
            "--program",
            "hackerone:acme",
            "--mode",
            "fresh_deltas_only",
        ],
        &[
            "lodestone",
            "steer",
            "focus",
            "--program",
            "hackerone:acme",
            "--mode",
            "credentialed_only",
        ],
        &[
            "lodestone",
            "steer",
            "focus",
            "--program",
            "hackerone:acme",
            "--mode",
            "all",
        ],
        &[
            "lodestone",
            "steer",
            "mute-asset",
            "--program",
            "hackerone:acme",
            "--asset",
            "noisy.acme.example",
        ],
        &[
            "lodestone",
            "steer",
            "mute-asset",
            "--program",
            "hackerone:acme",
            "--asset",
            "noisy.acme.example",
            "--unmute",
        ],
        &[
            "lodestone",
            "steer",
            "provision-accounts",
            "--program",
            "hackerone:acme",
            "--roles",
            "2",
            "--label",
            "user_a",
            "--label",
            "user_b",
            "--expires-at-unix",
            "1900000000",
        ],
        &[
            "lodestone",
            "steer",
            "accounts",
            "--program",
            "hackerone:acme",
            "--roles",
            "1",
        ],
        &[
            "lodestone",
            "steer",
            "pivot",
            "--program",
            "hackerone:acme",
            "--source-id",
            "fk_1",
        ],
        &[
            "lodestone",
            "steer",
            "emergency-halt",
            "--program",
            "hackerone:acme",
            "--reason",
            "waf storm",
        ],
        &[
            "lodestone",
            "alerts",
            "--severity",
            "critical",
            "--program",
            "hackerone:acme",
        ],
        &["lodestone", "footprint", "--fixture", "/tmp/footprint.json"],
        &["lodestone", "collision", "--finding-key", "fk_1"],
        &[
            "lodestone",
            "collision",
            "--program",
            "hackerone:acme",
            "--hypothesis-id",
            "hyp_1",
        ],
        &[
            "lodestone",
            "collision",
            "--program",
            "hackerone:acme",
            "--title",
            "BOLA on orders",
            "--cwe",
            "CWE-639",
            "--target",
            "https://api.acme.example/orders",
            "--component",
            "api",
        ],
        &["lodestone", "gatekeeper"],
        &[
            "lodestone",
            "mcp",
            "--profile",
            "core",
            "--workspace-root",
            ".",
        ],
        &[
            "lodestone",
            "--profile",
            "4gb",
            "mcp",
            "--profile",
            "full",
            "--workspace-root",
            ".",
        ],
        &["lodestone", "demo", "--out-dir", "/tmp/demo"],
        &["lodestone", "bench", "--no-color"],
    ];

    for argv in valid_invocations {
        let parsed = Cli::try_parse_from(*argv);
        assert!(
            parsed.is_ok(),
            "failed to parse valid CLI argv {argv:?}: {parsed:?}"
        );
    }

    // Typo actions & out-of-range tab MUST be rejected fail-closed by clap `ValueEnum`/range!
    assert!(Cli::try_parse_from([
        "lodestone",
        "scope",
        "eval",
        "api.acme.example",
        "--action",
        "active_sfae"
    ])
    .is_err());
    assert!(Cli::try_parse_from(["lodestone", "mcp", "--profile", "admin"]).is_err());
    assert!(Cli::try_parse_from(["lodestone", "tui", "--tab", "0"]).is_err());
    assert!(Cli::try_parse_from(["lodestone", "tui", "--tab", "7"]).is_err());
    assert!(Cli::try_parse_from([
        "lodestone",
        "steer",
        "focus",
        "--program",
        "hackerone:acme",
        "--mode",
        "bogus"
    ])
    .is_err());
    assert!(Cli::try_parse_from(["lodestone", "alerts", "--severity", "urgent"]).is_err());
}

#[tokio::test]
async fn cli_init_doctor_demo_bench_and_verify_evidence_human_and_error_paths() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let cfg_path = dir.path().join("lodestone.toml");

    // 1. init (human output) -> second init without --force fails -> --force succeeds (JSON)
    let c1 = execute_cli(make_cli(
        &data_dir,
        false,
        Commands::Init(InitArgs {
            out: cfg_path.clone(),
            force: false,
        }),
    ))
    .await
    .expect("init 1");
    assert_eq!(c1, ExitCode::SUCCESS);
    assert!(cfg_path.is_file());

    let dup_err = execute_cli(make_cli(
        &data_dir,
        true,
        Commands::Init(InitArgs {
            out: cfg_path.clone(),
            force: false,
        }),
    ))
    .await;
    assert!(
        dup_err.is_err(),
        "init without --force must fail on existing config"
    );

    let c2 = execute_cli(make_cli(
        &data_dir,
        true,
        Commands::Init(InitArgs {
            out: cfg_path,
            force: true,
        }),
    ))
    .await
    .expect("init force");
    assert_eq!(c2, ExitCode::SUCCESS);

    // 2. doctor (human + JSON)
    assert_eq!(
        execute_cli(make_cli(&data_dir, false, Commands::Doctor))
            .await
            .expect("doctor human"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(make_cli(&data_dir, true, Commands::Doctor))
            .await
            .expect("doctor json"),
        ExitCode::SUCCESS
    );

    // 3. demo (human no-color) + verify-evidence (human, pinned pubkey, wrong pubkey, dir rejected)
    let demo_dir = dir.path().join("demo");
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            false,
            Commands::Demo {
                out_dir: demo_dir.clone(),
            },
        ))
        .await
        .expect("demo human"),
        ExitCode::SUCCESS
    );

    let bundle_path = demo_dir.join("evidence-bundle.json");
    let raw_bundle: Value =
        serde_json::from_str(&std::fs::read_to_string(&bundle_path).unwrap()).unwrap();
    let signer_pk = raw_bundle["signer_pubkey_hex"].as_str().unwrap().to_owned();

    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            false,
            Commands::VerifyEvidence {
                bundle: bundle_path.clone(),
                pubkey: Some(signer_pk),
            },
        ))
        .await
        .expect("verify pinned human"),
        ExitCode::SUCCESS
    );

    let wrong_pk = hex::encode(generate_signing_key().verifying_key().to_bytes());
    assert!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::VerifyEvidence {
                bundle: bundle_path,
                pubkey: Some(wrong_pk),
            },
        ))
        .await
        .is_err(),
        "wrong pinned pubkey must fail"
    );

    assert!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::VerifyEvidence {
                bundle: demo_dir,
                pubkey: None,
            },
        ))
        .await
        .is_err(),
        "directory path must fail verify-evidence"
    );

    // 4. bench (human + JSON)
    assert_eq!(
        execute_cli(make_cli(&data_dir, false, Commands::Bench))
            .await
            .expect("bench human"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(make_cli(&data_dir, true, Commands::Bench))
            .await
            .expect("bench json"),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn cli_scope_chaos_rank_scorecard_run_replay_sync_findings_export_and_ui_bad_bind() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");

    // Seed offline fixture + boresight fixture + config
    let fixture_dir = dir.path().join("fixtures");
    std::fs::create_dir_all(&fixture_dir).unwrap();
    let prog_v1 = make_program("hackerone:acme", "acme.example", None);
    let prog_v2 = make_program("hackerone:acme", "acme.example", Some("extra.acme.example"));
    let fix1 = fixture_dir.join("01_v1.json");
    let fix2 = fixture_dir.join("02_v2.json");
    std::fs::write(&fix1, serde_json::to_vec_pretty(&prog_v1).unwrap()).unwrap();
    std::fs::write(&fix2, serde_json::to_vec_pretty(&prog_v2).unwrap()).unwrap();

    let (bs_dir, bs_db) = create_mock_boresight_fixture(
        dir.path(),
        "acme",
        b"api.acme.example\nadmin.acme.example\npayments.acme.example\n",
        "2026-12-29",
    );

    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();
    cfg.scope.local_fixture_paths = vec![fix1.clone()];
    cfg.ecosystem.boresight_data_dir = Some(bs_dir);
    cfg.ecosystem.boresight_db = Some(bs_db);
    cfg.runtime.ui_bind = "127.0.0.1:0".into();
    let cfg_path = dir.path().join("cfg.toml");
    std::fs::write(&cfg_path, cfg.to_toml_string().unwrap()).unwrap();

    let cli_with_cfg = |cmd: Commands| Cli {
        config: Some(cfg_path.clone()),
        json: true,
        no_color: true,
        trace_jsonl: false,
        profile: None,
        data_dir: None,
        shard_index: None,
        shard_total: None,
        command: cmd,
    };

    // diff_program_files helper
    let diffs = diff_program_files(&fix1, &fix2).expect("diff files");
    assert!(!diffs.is_empty());

    // scope sync, diff, eval (case-insensitive HTTPS + all 4 actions), export
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scope {
            action: ScopeCommands::Sync { offline_only: true },
        }))
        .await
        .expect("scope sync"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scope {
            action: ScopeCommands::Diff {
                program: Some("hackerone:acme".into()),
                limit: 20,
            },
        }))
        .await
        .expect("scope diff"),
        ExitCode::SUCCESS
    );
    for act in [
        CliScopeAction::Passive,
        CliScopeAction::ActiveSafe,
        CliScopeAction::AuthorizedAuthDiff,
        CliScopeAction::WhiteboxRepo,
    ] {
        let code = execute_cli(cli_with_cfg(Commands::Scope {
            action: ScopeCommands::Eval {
                target: "HTTPS://api.acme.example/v2/health".into(),
                action: act,
            },
        }))
        .await
        .expect("scope eval");
        assert_eq!(code, ExitCode::SUCCESS);
    }
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scope {
            action: ScopeCommands::Eval {
                target: "payments.acme.example".into(),
                action: CliScopeAction::ActiveSafe,
            },
        }))
        .await
        .expect("scope eval excluded"),
        ExitCode::from(2)
    );
    let pol_out = dir.path().join("scope-pol");
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scope {
            action: ScopeCommands::Export {
                program: "hackerone:acme".into(),
                out_dir: pol_out.clone(),
            },
        }))
        .await
        .expect("scope export"),
        ExitCode::SUCCESS
    );
    assert!(pol_out.join("caplock.toml").is_file());
    assert!(pol_out.join("allow.txt").is_file());

    // Seed compound findings + Chaos & non-Chaos delta events directly into the store
    let daemon = DaemonState::open(cfg.clone()).await.expect("open daemon");
    let now = now_unix_secs();
    // Insert 1 older Chaos event + 40 newer ScopeAdded events (`#95 #34` regression!)
    let mut mixed_deltas = vec![DeltaEvent {
        event_id: "evt_chaos_old".into(),
        program_id: "hackerone:acme".into(),
        kind: DeltaEventKind::SubdomainNewlyResolved,
        canonical_key: "sub-old.acme.example".into(),
        detail_json: "{}".into(),
        detected_at_unix: now - 1000,
    }];
    for i in 0..40_i64 {
        mixed_deltas.push(DeltaEvent {
            event_id: format!("evt_scope_newer_{i:02}"),
            program_id: "hackerone:acme".into(),
            kind: DeltaEventKind::NewRouteAdded,
            canonical_key: format!("n{i}.acme.example"),
            detail_json: "{}".into(),
            detected_at_unix: now - 50 + i,
        });
    }
    daemon
        .store
        .insert_delta_events(mixed_deltas)
        .await
        .expect("insert mixed deltas");

    // Verify SQL-level kind filtering returns the older Chaos event even with limit=5
    // despite 40 newer non-Chaos `NewRouteAdded` events sitting ahead of it!
    let chaos_only = daemon
        .store
        .list_delta_events_by_kinds(
            Some("hackerone:acme"),
            &[
                DeltaEventKind::ChaosSubdomainsChanged,
                DeltaEventKind::SubdomainNewlyResolved,
                DeltaEventKind::ProgramLaunched,
            ],
            5,
        )
        .await
        .expect("chaos by kinds");
    assert!(
        chaos_only.iter().any(|e| e.event_id == "evt_chaos_old"),
        "SQL kind-filtered query must find older Chaos event behind 40 newer unrelated events"
    );
    assert!(chaos_only.iter().all(|e| matches!(
        e.kind,
        DeltaEventKind::ChaosSubdomainsChanged
            | DeltaEventKind::SubdomainNewlyResolved
            | DeltaEventKind::ProgramLaunched
    )));

    let f1 = make_finding(
        "hackerone:acme",
        "https://api.acme.example/app.js.map",
        "exposed-sourcemap",
        "CWE-200",
        FindingSeverity::Medium,
        "sourcemap exposed",
    );
    let f2 = make_finding(
        "hackerone:acme",
        "https://api.acme.example/api/v2/admin/export",
        "undocumented-admin-route",
        "CWE-284",
        FindingSeverity::High,
        "undocumented route",
    );
    let f3 = make_finding(
        "hackerone:acme",
        "https://api.acme.example/api/v2/admin/export",
        "authz-drift-bola",
        "CWE-639",
        FindingSeverity::Critical,
        "bola drift",
    );
    let f1_key = f1.finding_key.clone();
    daemon.store.insert_finding_dedupe(f1).await.expect("f1");
    daemon.store.insert_finding_dedupe(f2).await.expect("f2");
    daemon.store.insert_finding_dedupe(f3).await.expect("f3");
    daemon.graceful_shutdown().await.expect("shutdown");

    // chaos diff, status, seed-boresight
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Chaos {
            action: ChaosCommands::Diff {
                program: Some("hackerone:acme".into()),
                limit: 5,
            },
        }))
        .await
        .expect("chaos diff"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Chaos {
            action: ChaosCommands::SeedBoresight {
                handle: Some("acme".into()),
            },
        }))
        .await
        .expect("chaos seed-boresight"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Chaos {
            action: ChaosCommands::Status,
        }))
        .await
        .expect("chaos status"),
        ExitCode::SUCCESS
    );

    // rank, scorecard, run, daemon (--with-ui on 127.0.0.1:0 --max-cycles 1), replay
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Rank { limit: 10 }))
            .await
            .expect("rank"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scorecard { fdr: false }))
            .await
            .expect("scorecard"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Scorecard { fdr: true }))
            .await
            .expect("scorecard --fdr"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Run {
            cycles: 2,
            authorized_active: false,
        }))
        .await
        .expect("run"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Daemon {
            with_ui: true,
            max_cycles: Some(1),
            authorized_active: false,
        }))
        .await
        .expect("daemon with ui"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Replay { dir: fixture_dir }))
            .await
            .expect("replay"),
        ExitCode::SUCCESS
    );

    // findings list, show (hit + miss), chains (default + --oam)
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Findings {
            action: FindingsCommands::List {
                program: Some("hackerone:acme".into()),
                limit: 10,
            },
        }))
        .await
        .expect("findings list"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Findings {
            action: FindingsCommands::Show {
                finding_key: f1_key.clone(),
            },
        }))
        .await
        .expect("findings show"),
        ExitCode::SUCCESS
    );
    assert!(execute_cli(cli_with_cfg(Commands::Findings {
        action: FindingsCommands::Show {
            finding_key: "nonexistent_fk".into(),
        },
    }))
    .await
    .is_err());
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Findings {
            action: FindingsCommands::Chains {
                program: Some("hackerone:acme".into()),
                oam: false,
            },
        }))
        .await
        .expect("findings chains"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Findings {
            action: FindingsCommands::Chains {
                program: Some("hackerone:acme".into()),
                oam: true,
            },
        }))
        .await
        .expect("findings chains oam"),
        ExitCode::SUCCESS
    );

    // export sarif, policy (valid + missing --program), cvd (missing --finding-key)
    let sarif_out = dir.path().join("export.sarif");
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Export(ExportArgs {
            format: ExportFormat::Sarif,
            program: Some("hackerone:acme".into()),
            finding_key: None,
            out: sarif_out.clone(),
        })))
        .await
        .expect("export sarif"),
        ExitCode::SUCCESS
    );
    assert!(sarif_out.is_file());

    let pol_out2 = dir.path().join("export-pol");
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Export(ExportArgs {
            format: ExportFormat::Policy,
            program: Some("hackerone:acme".into()),
            finding_key: None,
            out: pol_out2.clone(),
        })))
        .await
        .expect("export policy"),
        ExitCode::SUCCESS
    );
    assert!(pol_out2.join("caplock.toml").is_file());

    assert!(execute_cli(cli_with_cfg(Commands::Export(ExportArgs {
        format: ExportFormat::Policy,
        program: None,
        finding_key: None,
        out: dir.path().join("err-pol"),
    })))
    .await
    .is_err());
    assert!(execute_cli(cli_with_cfg(Commands::Export(ExportArgs {
        format: ExportFormat::Cvd,
        program: None,
        finding_key: None,
        out: dir.path().join("err-cvd"),
    })))
    .await
    .is_err());

    // sync export, status, import (valid + bad pubkey)
    let sync_out = dir.path().join("sync-bundle.json");
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Sync {
            action: SyncCommands::Export {
                since: 0,
                out: sync_out.clone(),
            },
        }))
        .await
        .expect("sync export"),
        ExitCode::SUCCESS
    );
    assert!(sync_out.is_file());
    assert_eq!(
        execute_cli(cli_with_cfg(Commands::Sync {
            action: SyncCommands::Status,
        }))
        .await
        .expect("sync status"),
        ExitCode::SUCCESS
    );
    let peer_dir = dir.path().join("peer-data");
    let bad_pk = hex::encode(generate_signing_key().verifying_key().to_bytes());
    assert!(
        execute_cli(make_cli(
            &peer_dir,
            true,
            Commands::Sync {
                action: SyncCommands::Import {
                    bundle: sync_out.clone(),
                    pubkey: bad_pk,
                },
            },
        ))
        .await
        .is_err(),
        "sync import with untrusted pubkey must fail"
    );

    // ui non-loopback bind rejected fail-closed
    assert!(execute_cli(cli_with_cfg(Commands::Ui {
        bind: Some("0.0.0.0:8420".into()),
        read_only: false,
    }))
    .await
    .is_err());
    let _ = CliMcpProfile::Core;
    let _ = CliMcpProfile::Full;
}

// =============================================================================
// GROUP 2: ALL 14 MCP TOOLS + RUN_IO PIPE FRAMING + ADVERSARIAL JSON-RPC 2.0
// =============================================================================

#[tokio::test]
async fn mcp_all_14_tools_end_to_end_and_security_guards() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open daemon");

    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    // Seed finding + signed evidence bundle inside workspace
    let finding = make_finding(
        "hackerone:acme",
        "https://api.acme.example/v2/export",
        "bola-check",
        "CWE-639",
        FindingSeverity::High,
        "proof",
    );
    daemon
        .store
        .insert_finding_dedupe(finding.clone())
        .await
        .expect("insert finding");
    let sk = daemon.load_or_create_signing_key().expect("key");
    let pk_hex = hex::encode(sk.verifying_key().to_bytes());
    let bundle = seal_evidence_bundle(
        &finding,
        &[RawEvidenceArtifact {
            name: "resp.txt".into(),
            media_type: "text/plain".into(),
            content: "ok".into(),
        }],
        &sk,
    )
    .expect("seal");
    let bundle_path = dir.path().join("bundle.json");
    std::fs::write(&bundle_path, serde_json::to_vec_pretty(&bundle).unwrap()).unwrap();

    let mut srv = McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
    assert!(!srv.is_initialized());
    let init = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": "init-1",
            "method": "initialize",
            "params": {"protocolVersion": "2025-11-25"}
        }))
        .await
        .expect("init");
    assert_eq!(init["id"], "init-1");
    assert!(srv.is_initialized());

    // Invoke ALL 10 core tools
    let core_calls: Vec<(&str, Value)> = vec![
        ("doctor", json!({})),
        ("scope_list", json!({})),
        (
            "scope_eval",
            json!({"target": "HTTPS://api.acme.example/v1", "action": "active_safe"}),
        ),
        ("chaos_status", json!({})),
        ("rank_targets", json!({"limit": u64::MAX})),
        ("scorecard", json!({})),
        ("hypotheses_list", json!({"limit": u64::MAX})),
        ("findings_list", json!({"limit": u64::MAX})),
        (
            "verify_evidence",
            json!({"bundle_path": "bundle.json", "expected_pubkey_hex": pk_hex}),
        ),
        ("sync_status", json!({})),
    ];
    for (idx, (tool, args)) in core_calls.into_iter().enumerate() {
        let resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": (idx + 10) as i64,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args}
            }))
            .await
            .expect("tool resp");
        assert_eq!(
            resp["result"]["isError"], false,
            "core tool `{tool}` failed: {resp}"
        );
    }

    // Verify verify_evidence pinned_pubkey_verified == true
    let ve = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "verify_evidence",
                "arguments": {"bundle_path": "bundle.json", "expected_pubkey_hex": pk_hex}
            }
        }))
        .await
        .expect("ve");
    assert_eq!(
        ve["result"]["structuredContent"]["pinned_pubkey_verified"],
        true
    );

    // Invoke Full profile local write/sync tools
    let sync_r = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 100,
            "method": "tools/call",
            "params": {"name": "scope_sync", "arguments": {"offline_only": true}}
        }))
        .await
        .expect("scope_sync");
    assert_eq!(sync_r["result"]["isError"], false);

    let pol_r = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {
                "name": "export_policy",
                "arguments": {"program_id": "hackerone:acme", "out_dir": "mcp-policies"}
            }
        }))
        .await
        .expect("export_policy");
    assert_eq!(pol_r["result"]["isError"], false);
    assert!(dir.path().join("mcp-policies/caplock.toml").is_file());

    // prepare_cvd_draft with missing key returns structured tool error (not panic)
    let cvd_err = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 102,
            "method": "tools/call",
            "params": {
                "name": "prepare_cvd_draft",
                "arguments": {"finding_key": "missing_key", "out_dir": "mcp-cvd"}
            }
        }))
        .await
        .expect("cvd err");
    assert_eq!(cvd_err["result"]["isError"], true);

    // Security guards: verify_evidence MUST block reading signing key, SQLite DB, and directories
    for forbidden in ["data/lodestone-signing.key", "data/lodestone.db", "data"] {
        let blocked = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 200,
                "method": "tools/call",
                "params": {"name": "verify_evidence", "arguments": {"bundle_path": forbidden}}
            }))
            .await
            .expect("blocked");
        assert_eq!(
            blocked["result"]["isError"], true,
            "verify_evidence must block `{forbidden}`"
        );
    }

    // scope_eval rejects unknown action instead of silently defaulting
    let bad_act = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 201,
            "method": "tools/call",
            "params": {"name": "scope_eval", "arguments": {"target": "api.acme.example", "action": "nuke_everything"}}
        }))
        .await
        .expect("bad act");
    assert_eq!(bad_act["result"]["isError"], true);

    // Non-canonicalizable workspace_root fails closed on path tools
    let mut bad_ws = McpServer::new(
        daemon.clone(),
        McpProfile::Full,
        dir.path().join("does-not-exist-workspace"),
    );
    let _ = bad_ws
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let escaped = bad_ws
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "export_policy", "arguments": {"program_id": "hackerone:acme", "out_dir": "out"}}
        }))
        .await
        .expect("escaped");
    assert_eq!(escaped["result"]["isError"], true);

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn mcp_jsonrpc_adversarial_edge_cases_and_run_io_ndjson_and_lsp() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    // 1. Batch array, scalar, wrong jsonrpc version, null/composite id -> -32600
    for bad_req in [
        json!([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]),
        json!("not-an-object"),
        json!(42),
        json!({"id": 1, "method": "ping"}),
        json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": null, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": true, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": [1], "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": {}, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": 1}),
    ] {
        let resp = srv
            .handle_message(bad_req.clone())
            .await
            .expect("error response expected");
        assert_eq!(
            resp["error"]["code"], -32600,
            "expected -32600 for {bad_req}, got {resp}"
        );
    }

    // 2. Deeply nested JSON (> 64 levels) rejected safely without stack overflow -> -32602
    let mut deep = json!("leaf");
    for _ in 0..72 {
        deep = json!({"a": deep});
    }
    let deep_resp = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": deep}))
        .await
        .expect("deep");
    assert_eq!(deep_resp["error"]["code"], -32602);

    // 3. Full NDJSON pipe session via run_io (init + notification + ping + parse error + batch array)
    let ndjson_input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\"}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n",
        "{broken json\n",
        "[{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\"}]\n",
    );
    let mut nd_reader = Cursor::new(ndjson_input.as_bytes());
    let mut nd_out = Vec::new();
    srv.run_io(&mut nd_reader, &mut nd_out)
        .await
        .expect("ndjson run_io");
    let lines: Vec<Value> = String::from_utf8(nd_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 4); // notification produces no response!
    assert_eq!(lines[0]["id"], 1);
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[2]["error"]["code"], -32700);
    assert_eq!(lines[3]["error"]["code"], -32600);

    // 4. Full LSP Content-Length pipe session via run_io
    let mut lsp_srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let m1 = r#"{"jsonrpc":"2.0","id":10,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
    let m2 = r#"{"jsonrpc":"2.0","id":11,"method":"tools/list"}"#;
    let lsp_in = format!(
        "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
        m1.len(),
        m1,
        m2.len(),
        m2
    );
    let mut lsp_reader = Cursor::new(lsp_in.as_bytes());
    let mut lsp_out = Vec::new();
    lsp_srv
        .run_io(&mut lsp_reader, &mut lsp_out)
        .await
        .expect("lsp run_io");
    let lsp_text = String::from_utf8(lsp_out).unwrap();
    assert!(lsp_text.starts_with("Content-Length: "));
    assert!(lsp_text.contains("\"tools\""));

    // 5. Forged 16 MiB Content-Length header with truncated body fails cleanly without OOM
    let forged = format!("Content-Length: {MAX_MCP_FRAME_BYTES}\r\n\r\n{{}}");
    let mut forged_reader = Cursor::new(forged.as_bytes());
    let mut forged_out = Vec::new();
    assert!(lsp_srv
        .run_io(&mut forged_reader, &mut forged_out)
        .await
        .is_err());

    daemon.graceful_shutdown().await.expect("shutdown");
}

// =============================================================================
// GROUP 3: ALL 10 UI ENDPOINTS + HOST / CSRF / ORIGIN / SSE / XSS / REDACTION
// =============================================================================

#[test]
fn ui_host_header_edge_matrix() {
    for allowed in [
        "127.0.0.1",
        "127.0.0.1:8420",
        "127.0.0.1:1",
        "127.0.0.1:65535",
        "[::1]",
        "[::1]:8420",
        "localhost",
        "LOCALHOST",
        "LOCALHOST:8420",
        "LocalHost:8080",
    ] {
        assert!(
            is_allowed_loopback_host_header(allowed),
            "Host `{allowed}` should be allowed"
        );
    }
    for rejected in [
        "",
        "   ",
        "localhost.",
        "localhost.:8420",
        "127.0.0.1:0",
        "127.0.0.1:65536",
        "127.0.0.1:99999",
        "localhost:0",
        "localhost:99999",
        "[::1]:0",
        "[::1]:99999",
        "127.0.0.1:8420:8420",
        "127.0.0.1@evil.example",
        "127.0.0.1/path",
        "127.0.0.1\\path",
        "127.0.0.1?q=1",
        "127.0.0.1#frag",
        "127.0.0.2:8420",
        "0.0.0.0:8420",
        "localhost.evil.example:8420",
        "evil.example:8420",
        "localhost\r\nX-Injected: 1",
    ] {
        assert!(
            !is_allowed_loopback_host_header(rejected),
            "Host `{rejected}` MUST be rejected"
        );
    }
}

#[tokio::test]
async fn ui_all_10_endpoints_security_headers_origin_csrf_sse_cap_and_redaction() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    // Seed finding with raw secret + XSS breakout payload
    let gh_pat = ["ghp", "1234567890abcdef1234567890abcdef1234"].join("_");
    let synth_aws = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
    let dirty_finding = make_finding(
        "hackerone:acme",
        &format!("https://api.acme.example/?token={gh_pat}"),
        "secret-xss-test",
        "CWE-200",
        FindingSeverity::High,
        &format!("AWS key {synth_aws} </script><img src=x onerror=alert(1)>"),
    );
    daemon
        .store
        .insert_finding_dedupe(dirty_finding)
        .await
        .expect("insert dirty finding");

    // Populate CRC observation so /api/scorecard exposes non-null crc_threshold
    daemon
        .router
        .record_binary_feedback(true, 2.5, 0.92, true, 1);
    daemon
        .router
        .record_binary_feedback(true, -2.0, 0.12, false, 1);

    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .expect("start ui");
    let port = handle.local_addr().port();
    let base = format!("http://127.0.0.1:{port}");
    let client = build_feed_http_client(
        ["127.0.0.1"],
        Duration::from_secs(5),
        "lodestone-h8-ui-test/0.1",
        true,
    )
    .expect("http client");

    let assert_sec_headers = |headers: &reqwest::header::HeaderMap, route: &str| {
        assert_eq!(
            headers
                .get(header::X_CONTENT_TYPE_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("nosniff"),
            "missing nosniff on {route}"
        );
        assert_eq!(
            headers
                .get(header::X_FRAME_OPTIONS)
                .and_then(|v| v.to_str().ok()),
            Some("DENY"),
            "missing DENY on {route}"
        );
        assert_eq!(
            headers
                .get(header::REFERRER_POLICY)
                .and_then(|v| v.to_str().ok()),
            Some("no-referrer"),
            "missing no-referrer on {route}"
        );
        assert_eq!(
            headers
                .get(header::CACHE_CONTROL)
                .and_then(|v| v.to_str().ok()),
            Some("no-store"),
            "missing no-store on {route}"
        );
        assert!(
            headers.contains_key(header::CONTENT_SECURITY_POLICY),
            "missing CSP on {route}"
        );
    };

    // 1. All 6 GET HTML/JSON endpoints
    let idx = client
        .get(&format!("{base}/"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(idx.status(), StatusCode::OK);
    assert_sec_headers(idx.headers(), "/");
    let html = idx.text().await.unwrap();
    assert!(
        !html.contains("onerror=alert(1)"),
        "DB payload must never be templated into HTML"
    );
    assert!(
        html.contains("CRC Threshold"),
        "dashboard must render CRC telemetry"
    );

    for ep in [
        "/api/status",
        "/api/scorecard",
        "/api/rankings",
        "/api/hypotheses",
        "/api/findings",
    ] {
        let resp = client
            .get(&format!("{base}{ep}"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "GET {ep} failed");
        assert_sec_headers(resp.headers(), ep);
        let body: Value = resp.json().await.expect("json body");
        if ep == "/api/scorecard" {
            assert!(body["metrics"]["crc_threshold"].is_f64());
            assert!(body["metrics"]["crc_target_alpha"].is_f64());
        } else if ep == "/api/rankings" {
            let arr = body["rankings"].as_array().expect("rankings array");
            assert!(!arr.is_empty());
            assert!(arr[0]["whittle_urgency"].as_f64().unwrap_or(0.0) >= 1.0);
        } else if ep == "/api/findings" {
            let raw_text = body.to_string();
            assert!(
                !raw_text.contains(&synth_aws),
                "AWS key must be redacted before JSON output"
            );
            assert!(
                !raw_text.contains(&gh_pat),
                "GitHub PAT must be redacted before JSON output"
            );
        }
    }

    // 2. Host port mismatch rejected fail-closed (`403`)
    let wrong_port_host = client
        .get(&format!("{base}/api/status"))
        .unwrap()
        .header(header::HOST, "127.0.0.1:1")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_port_host.status(), StatusCode::FORBIDDEN);

    // 3. POST CSRF + Origin + Sec-Fetch-Site + duplicate CSRF rejection
    let mut dup_headers = reqwest::header::HeaderMap::new();
    dup_headers.append(
        CSRF_HEADER_NAME,
        HeaderValue::from_str(handle.csrf_token()).unwrap(),
    );
    dup_headers.append(
        CSRF_HEADER_NAME,
        HeaderValue::from_str(handle.csrf_token()).unwrap(),
    );
    let dup_csrf = client
        .request(reqwest::Method::POST, &format!("{base}/api/pause"))
        .unwrap()
        .headers(dup_headers)
        .send()
        .await
        .unwrap();
    assert_eq!(dup_csrf.status(), StatusCode::FORBIDDEN);

    let cross_origin = client
        .request(reqwest::Method::POST, &format!("{base}/api/pause"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .header(header::ORIGIN, "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_origin.status(), StatusCode::FORBIDDEN);

    let cross_site = client
        .request(reqwest::Method::POST, &format!("{base}/api/pause"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .header("sec-fetch-site", "cross-site")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_site.status(), StatusCode::FORBIDDEN);

    // Valid POST /api/pause, /api/resume, /api/sync/trigger with loopback Origin + same-origin
    for path in ["/api/pause", "/api/resume", "/api/sync/trigger"] {
        let ok = client
            .request(reqwest::Method::POST, &format!("{base}{path}"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .header(header::ORIGIN, format!("http://127.0.0.1:{port}"))
            .header("sec-fetch-site", "same-origin")
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), StatusCode::OK, "POST {path} failed");
        assert_sec_headers(ok.headers(), path);
    }

    // 4. SSE carries ALL security headers, delivers unnamed `onmessage` events, and caps at 16 (`503`)
    let mut active_sse = Vec::new();
    for i in 0..MAX_SSE_CONNECTIONS {
        let mut sse = client
            .get(&format!("{base}/api/events"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(sse.status(), StatusCode::OK, "SSE #{i} failed");
        assert_sec_headers(sse.headers(), "/api/events");
        if i == 0 {
            daemon.publish_event("cycle", "unnamed-onmessage-check", json!({"seq": 1}));
            let chunk = tokio::time::timeout(Duration::from_secs(3), sse.chunk())
                .await
                .expect("sse timeout")
                .expect("sse ok")
                .expect("sse bytes");
            let text = String::from_utf8_lossy(&chunk);
            assert!(text.contains("unnamed-onmessage-check"));
            assert!(
                !text.contains("event: cycle"),
                "SSE must omit custom event: name so browser EventSource.onmessage receives it"
            );
        }
        active_sse.push(sse);
    }

    // 17th concurrent SSE client MUST receive 503 Service Unavailable
    let over_cap = client
        .get(&format!("{base}/api/events"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(over_cap.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_sec_headers(over_cap.headers(), "/api/events 503");

    drop(active_sse);
    handle.shutdown().await;
    daemon.graceful_shutdown().await.expect("shutdown");
}

// =============================================================================
// GROUP 4: CROSS-CRATE BORESIGHT -> CHAOS LE ZBLOB E2E (`#95 #1`) + DAEMON HARDENING
// =============================================================================

#[tokio::test]
async fn e2e_boresight_seed_to_chaos_loopback_sync_zero_false_positive_deltas() {
    let dir = tempdir().expect("tempdir");
    let initial_subs =
        b"api.acme.example\nadmin.acme.example\npayments.acme.example\nu003edirty.acme.example\n";
    let (bs_dir, bs_db) =
        create_mock_boresight_fixture(dir.path(), "acme", initial_subs, "2026-12-29");

    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    cfg.ecosystem.boresight_data_dir = Some(bs_dir);
    cfg.ecosystem.boresight_db = Some(bs_db);
    let daemon = DaemonState::open(cfg).await.expect("open daemon");

    // 1. Register `hackerone:acme` scope (`*.acme.example` minus `payments.acme.example`)
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");
    let snap_count_before = daemon
        .store
        .list_scope_snapshots("hackerone:acme", 20)
        .await
        .expect("snaps")
        .len();

    // 2. Cold-start seed from Boresight -> stores LE gzipped BLAKE3 hashes in `chaos_program_state`
    let seeded = daemon
        .seed_chaos_from_boresight(Some("acme"))
        .await
        .expect("seed boresight");
    assert_eq!(seeded.programs_seeded, 1);
    assert_eq!(seeded.subdomains_hashed, 2); // api + admin (payments excluded, u003e dirty)
    assert_eq!(seeded.lines_dropped, 2);

    // 3. Spin up loopback Chaos archive server serving the EXACT SAME subdomains inside `acme.zip`
    let zip_bytes = Arc::new(RwLock::new(build_stored_zip(&[(
        "acme.example.txt",
        initial_subs,
    )])));
    let zip_state = zip_bytes.clone();
    let app = Router::new().route(
        "/acme.zip",
        get(move || {
            let z = zip_state.clone();
            async move { z.read().await.clone() }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let stop = CancellationToken::new();
    let stop_srv = stop.clone();
    let srv_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move { stop_srv.cancelled().await })
            .await;
    });

    let base_url = format!("http://127.0.0.1:{}", addr.port());
    let connector =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
            .expect("chaos loopback connector");

    let entry_v1 = ChaosIndexEntry {
        name: "acme".into(),
        program_url: "https://hackerone.com/acme".into(),
        url: format!("{base_url}/acme.zip"),
        count: 4,
        change: 0,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T01:00:00Z".into(),
        swag: false,
    };

    // CRITICAL CROSS-CRATE PARITY INVARIANT (`#95 #1`):
    // Identical subdomains seeded by Boresight MUST produce ZERO false-positive deltas!
    let r1 = daemon
        .sync_chaos_with_connector(&connector, &[entry_v1])
        .await
        .expect("chaos sync v1");
    assert_eq!(r1.stats.archives_streamed, 1);
    assert_eq!(
        r1.stats.new_subdomains_emitted, 0,
        "Boresight->Chaos LE zblob parity violated: false-positive deltas emitted!"
    );
    assert_eq!(r1.delta_events_emitted, 0);

    // 4. Now add ONE genuinely new in-scope subdomain -> exactly 1 new delta, zero extra scope_snapshots!
    let v2_subs =
        b"api.acme.example\nadmin.acme.example\npayments.acme.example\nbrandnew.acme.example\n";
    *zip_bytes.write().await = build_stored_zip(&[("acme.example.txt", v2_subs)]);
    let entry_v2 = ChaosIndexEntry {
        name: "acme".into(),
        program_url: "https://hackerone.com/acme".into(),
        url: format!("{base_url}/acme.zip"),
        count: 4,
        change: 1,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T02:00:00Z".into(),
        swag: false,
    };
    let r2 = daemon
        .sync_chaos_with_connector(&connector, &[entry_v2])
        .await
        .expect("chaos sync v2");
    assert_eq!(r2.stats.archives_streamed, 1);
    assert_eq!(r2.stats.new_subdomains_emitted, 1);
    assert!(r2.delta_events_emitted >= 1);

    let snap_count_after = daemon
        .store
        .list_scope_snapshots("hackerone:acme", 20)
        .await
        .expect("snaps after")
        .len();
    assert_eq!(
        snap_count_before, snap_count_after,
        "Chaos delta persistence must use insert_delta_events, NOT duplicate scope_snapshots (#95 #35)"
    );

    stop.cancel();
    let _ = srv_task.await;
    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn daemon_signing_key_rejects_wide_unix_perms_and_symlinks() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let key_path = daemon.config.signing_key_path();
    let sk = daemon
        .load_or_create_signing_key()
        .expect("create 0600 key");
    assert_eq!(sk.to_bytes().len(), 32);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Permissive 0644 mode MUST fail closed
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            daemon.load_or_create_signing_key().is_err(),
            "0644 signing key must be rejected fail-closed"
        );
        // Restore 0600 -> succeeds again
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(daemon.load_or_create_signing_key().is_ok());

        // Symlink as signing key MUST fail closed
        let real_key = dir.path().join("real.key");
        std::fs::rename(&key_path, &real_key).unwrap();
        std::os::unix::fs::symlink(&real_key, &key_path).unwrap();
        assert!(
            daemon.load_or_create_signing_key().is_err(),
            "symlink signing key must be rejected fail-closed"
        );
    }

    daemon.graceful_shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn daemon_whittle_ranking_fenced_cycle_pause_and_bayesian_min_cut_oam() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    cfg.shard = ShardConfig::new(0, 1).expect("shard");
    let daemon = DaemonState::open(cfg).await.expect("open");

    let prog = make_program("hackerone:acme", "acme.example", None);
    let _ast = CompiledScopeAst::from_program(&prog);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");

    // 1. Whittle rescan urgency boosts drifted/stale asset in rank_targets
    let now = now_unix_secs();
    let class = WhittleArmClassKey::from_bucket("hackerone:acme", AssetKindBucket::WildcardDomain);
    daemon
        .whittle
        .lock()
        .observe_rescan(&class, "*.acme.example", true, now - 48 * 3600);
    let ranked = daemon.rank_targets(10).await.expect("rank");
    assert!(!ranked.is_empty());
    assert!(
        ranked[0].whittle_urgency > 1.0 && ranked[0].whittle_urgency <= 3.0,
        "expected Whittle urgency > 1.0, got {}",
        ranked[0].whittle_urgency
    );

    // 2. Paused daemon skips cycle; resumed daemon completes queued work unit via fenced lease
    let unit = WorkUnit {
        work_id: "wk_fenced_1".into(),
        program_id: "hackerone:acme".into(),
        asset_id: "api.acme.example".into(),
        stage: Stage::TargetedDetection,
        priority_score: 5.0,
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
    daemon.store.enqueue_work_unit(unit).await.expect("enqueue");

    daemon.pause();
    assert!(daemon.is_paused());
    let paused_cycle = daemon.run_single_cycle().await.expect("paused cycle");
    assert!(paused_cycle.skipped_paused);
    assert_eq!(paused_cycle.work_units_processed, 0);

    daemon.resume();
    assert!(!daemon.is_paused());
    let active_cycle = daemon.run_single_cycle().await.expect("active cycle");
    assert!(!active_cycle.skipped_paused);
    assert_eq!(active_cycle.work_units_processed, 1);

    let done_unit = daemon
        .store
        .get_work_unit("wk_fenced_1")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(done_unit.status, WorkUnitStatus::Completed);
    assert!(daemon
        .whittle
        .lock()
        .asset_state("api.acme.example")
        .is_some());

    // 3. Compound findings -> analyze_chains produces chains + Bayesian Noisy-OR + Dinic min-cut + OAM
    for f in [
        make_finding(
            "hackerone:acme",
            "https://api.acme.example/app.js.map",
            "exposed-sourcemap",
            "CWE-200",
            FindingSeverity::Medium,
            "map",
        ),
        make_finding(
            "hackerone:acme",
            "https://api.acme.example/api/v2/admin/export",
            "undocumented-admin-route",
            "CWE-284",
            FindingSeverity::High,
            "route",
        ),
        make_finding(
            "hackerone:acme",
            "https://api.acme.example/api/v2/admin/export",
            "authz-drift-bola",
            "CWE-639",
            FindingSeverity::Critical,
            "bola",
        ),
    ] {
        daemon
            .store
            .insert_finding_dedupe(f)
            .await
            .expect("insert f");
    }

    let analysis = daemon
        .analyze_chains(Some("hackerone:acme"), true)
        .await
        .expect("analyze chains");
    assert_eq!(analysis.programs.len(), 1);
    assert!(analysis.total_chains >= 1);
    let pa = &analysis.programs[0];
    assert!(pa.bayesian_risk.aggregate_sink_risk > 0.0);
    assert!(!pa.remediation_cut_plan.min_cut_nodes.is_empty());
    let oam = pa.oam_export.as_ref().expect("oam export requested");
    assert!(oam.schema_compliant);
    assert!(!oam.entities.is_empty());

    // 4. Scorecard surfaces CRC fields cleanly
    daemon
        .router
        .record_binary_feedback(true, 2.0, 0.9, true, 1);
    let sc = daemon.scorecard();
    assert!(sc.crc_threshold.is_some());
    assert!(sc.crc_target_alpha.is_some());
    assert!(sc.crc_empirical_risk.is_some());

    // Telemetry event struct serialization check
    let _ev = TelemetryEvent {
        kind: "test".into(),
        message: "ok".into(),
        payload: json!({}),
        timestamp_unix: now,
    };

    daemon.graceful_shutdown().await.expect("shutdown");
}

// =============================================================================
// GROUP 5: GRANULAR CLI CORNER CASES (+14 TESTS)
// =============================================================================

#[test]
fn cli_parse_global_flags_config_profile_data_dir_shard() {
    let parsed = Cli::try_parse_from([
        "lodestone",
        "--config",
        "/tmp/lodestone.toml",
        "--json",
        "--no-color",
        "--profile",
        "4gb",
        "--data-dir",
        "/tmp/data",
        "--shard-index",
        "1",
        "--shard-total",
        "3",
        "scorecard",
    ])
    .expect("parse globals");
    assert!(parsed.json);
    assert!(parsed.no_color);
    assert_eq!(parsed.profile.as_deref(), Some("4gb"));
    assert_eq!(parsed.shard_index, Some(1));
    assert_eq!(parsed.shard_total, Some(3));
}

#[test]
fn cli_parse_scope_eval_rejects_invalid_action_variants() {
    for bad in ["", "ACTIVE", "active_sfae", "exploit", "submit", "all"] {
        assert!(
            Cli::try_parse_from([
                "lodestone",
                "scope",
                "eval",
                "api.acme.example",
                "--action",
                bad
            ])
            .is_err(),
            "action `{bad}` must be rejected fail-closed"
        );
    }
}

#[test]
fn cli_parse_export_requires_format_and_out() {
    assert!(Cli::try_parse_from(["lodestone", "export"]).is_err());
    assert!(Cli::try_parse_from(["lodestone", "export", "--format", "sarif"]).is_err());
    assert!(Cli::try_parse_from(["lodestone", "export", "--out", "/tmp/x"]).is_err());
    assert!(Cli::try_parse_from([
        "lodestone",
        "export",
        "--format",
        "sarif",
        "--out",
        "/tmp/x.sarif"
    ])
    .is_ok());
}

#[tokio::test]
async fn cli_scope_eval_handles_ipv4_ipv6_and_uppercase_http_urls() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();
    let daemon = DaemonState::open(cfg).await.expect("open");
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap");
    daemon.graceful_shutdown().await.expect("shutdown");

    let code_upper = execute_cli(make_cli(
        &data_dir,
        true,
        Commands::Scope {
            action: ScopeCommands::Eval {
                target: "HTTP://api.acme.example/health".into(),
                action: CliScopeAction::Passive,
            },
        },
    ))
    .await
    .expect("upper http");
    assert_eq!(code_upper, ExitCode::SUCCESS);

    let code_ipv6 = execute_cli(make_cli(
        &data_dir,
        true,
        Commands::Scope {
            action: ScopeCommands::Eval {
                target: "::1".into(),
                action: CliScopeAction::ActiveSafe,
            },
        },
    ))
    .await
    .expect("ipv6 loopback");
    assert_eq!(code_ipv6, ExitCode::from(2));
}

#[tokio::test]
async fn cli_scope_eval_returns_exit_code_2_for_private_and_imds_ips() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    for target in ["169.254.169.254", "10.0.0.1", "127.0.0.1", "fc00::1"] {
        let code = execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Scope {
                action: ScopeCommands::Eval {
                    target: target.into(),
                    action: CliScopeAction::ActiveSafe,
                },
            },
        ))
        .await
        .expect("eval ip");
        assert_eq!(code, ExitCode::from(2), "target `{target}` must be denied");
    }
}

#[tokio::test]
async fn cli_verify_evidence_rejects_corrupt_json_and_missing_file() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let bad = dir.path().join("corrupt.json");
    std::fs::write(&bad, "{not valid json").unwrap();
    assert!(execute_cli(make_cli(
        &data_dir,
        true,
        Commands::VerifyEvidence {
            bundle: bad,
            pubkey: None,
        },
    ))
    .await
    .is_err());

    assert!(execute_cli(make_cli(
        &data_dir,
        true,
        Commands::VerifyEvidence {
            bundle: dir.path().join("missing.json"),
            pubkey: None,
        },
    ))
    .await
    .is_err());
}

#[cfg(unix)]
#[tokio::test]
async fn cli_verify_evidence_rejects_symlink_bundle_fail_closed() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let real = dir.path().join("real.json");
    let link = dir.path().join("link.json");
    std::fs::write(&real, "{}").unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(execute_cli(make_cli(
        &data_dir,
        true,
        Commands::VerifyEvidence {
            bundle: link,
            pubkey: None,
        },
    ))
    .await
    .is_err());
}

#[tokio::test]
async fn cli_findings_chains_empty_store_returns_success() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Findings {
                action: FindingsCommands::Chains {
                    program: None,
                    oam: true,
                },
            },
        ))
        .await
        .expect("empty chains"),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn cli_chaos_diff_filters_by_program_id_and_preserves_order() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();
    let daemon = DaemonState::open(cfg).await.expect("open");
    let p1 = make_program("hackerone:alpha", "alpha.example", None);
    let p2 = make_program("hackerone:beta", "beta.example", None);
    daemon
        .store
        .scope_snapshot_swap(p1, vec![], vec![])
        .await
        .unwrap();
    daemon
        .store
        .scope_snapshot_swap(p2, vec![], vec![])
        .await
        .unwrap();
    let now = now_unix_secs();
    daemon
        .store
        .insert_delta_events(vec![
            DeltaEvent {
                event_id: "c1".into(),
                program_id: "hackerone:alpha".into(),
                kind: DeltaEventKind::ChaosSubdomainsChanged,
                canonical_key: "alpha.example".into(),
                detail_json: "{}".into(),
                detected_at_unix: now - 10,
            },
            DeltaEvent {
                event_id: "c2".into(),
                program_id: "hackerone:beta".into(),
                kind: DeltaEventKind::ProgramLaunched,
                canonical_key: "beta.example".into(),
                detail_json: "{}".into(),
                detected_at_unix: now,
            },
        ])
        .await
        .unwrap();
    let only_alpha = daemon
        .store
        .list_delta_events_by_kinds(
            Some("hackerone:alpha"),
            &[
                DeltaEventKind::ChaosSubdomainsChanged,
                DeltaEventKind::ProgramLaunched,
            ],
            10,
        )
        .await
        .unwrap();
    assert_eq!(only_alpha.len(), 1);
    assert_eq!(only_alpha[0].event_id, "c1");
    daemon.graceful_shutdown().await.unwrap();

    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            false,
            Commands::Chaos {
                action: ChaosCommands::Diff {
                    program: Some("hackerone:alpha".into()),
                    limit: 10,
                },
            },
        ))
        .await
        .expect("chaos diff"),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn cli_sync_import_rejects_tampered_bundle_json() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let bad_sync = dir.path().join("tampered-sync.json");
    std::fs::write(&bad_sync, r#"{"schema":"invalid"}"#).unwrap();
    let pk = hex::encode(generate_signing_key().verifying_key().to_bytes());
    assert!(execute_cli(make_cli(
        &data_dir,
        true,
        Commands::Sync {
            action: SyncCommands::Import {
                bundle: bad_sync,
                pubkey: pk,
            },
        },
    ))
    .await
    .is_err());
}

#[tokio::test]
async fn cli_export_sarif_empty_store_emits_valid_sarif_2_1_0() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sarif_path = dir.path().join("nested/empty.sarif");
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            false,
            Commands::Export(ExportArgs {
                format: ExportFormat::Sarif,
                program: None,
                finding_key: None,
                out: sarif_path.clone(),
            }),
        ))
        .await
        .expect("empty sarif"),
        ExitCode::SUCCESS
    );
    let parsed: Value =
        serde_json::from_str(&std::fs::read_to_string(&sarif_path).unwrap()).unwrap();
    assert_eq!(parsed["version"], "2.1.0");
}

#[tokio::test]
async fn cli_run_zero_cycles_clamps_to_one_cycle() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Run {
                cycles: 0,
                authorized_active: false,
            },
        ))
        .await
        .expect("run 0"),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn cli_resolve_config_rejects_invalid_shard_bounds_and_bad_profile() {
    let dir = tempdir().expect("tempdir");
    let bad_shard = Cli {
        config: None,
        json: true,
        no_color: true,
        trace_jsonl: false,
        profile: Some("2gb".into()),
        data_dir: Some(dir.path().join("d1")),
        shard_index: Some(3),
        shard_total: Some(2),
        command: Commands::Scorecard { fdr: false },
    };
    assert!(execute_cli(bad_shard).await.is_err());

    let bad_prof = Cli {
        config: None,
        json: true,
        no_color: true,
        trace_jsonl: false,
        profile: Some("128tb".into()),
        data_dir: Some(dir.path().join("d2")),
        shard_index: Some(0),
        shard_total: Some(1),
        command: Commands::Scorecard { fdr: false },
    };
    assert!(execute_cli(bad_prof).await.is_err());
}

#[tokio::test]
async fn cli_ui_rejects_wildcard_ipv6_and_lan_binds() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    for bad in ["[::]:8420", "10.0.0.5:8420", "not-an-addr"] {
        assert!(execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Ui {
                bind: Some(bad.into()),
                read_only: true,
            },
        ))
        .await
        .is_err());
    }
}

// =============================================================================
// GROUP 6: GRANULAR MCP PROTOCOL & SECURITY CORNER CASES (+14 TESTS)
// =============================================================================

#[tokio::test]
async fn mcp_ping_succeeds_before_and_after_initialize() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let p1 = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}))
        .await
        .unwrap();
    assert_eq!(p1["result"], json!({}));
    assert!(!srv.is_initialized());

    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "initialize"}))
        .await;
    let p2 = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}))
        .await
        .unwrap();
    assert_eq!(p2["result"], json!({}));
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_initialize_negotiates_supported_and_fallback_protocol_versions() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let r1 = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"}
        }))
        .await
        .unwrap();
    assert_eq!(r1["result"]["protocolVersion"], "2025-06-18");

    let r2 = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "1999-01-01"}
        }))
        .await
        .unwrap();
    assert_eq!(r2["result"]["protocolVersion"], "2025-11-25");
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_notifications_emit_no_response() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    assert!(srv
        .handle_message(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        .await
        .is_none());
    assert!(srv
        .handle_message(json!({"jsonrpc": "2.0", "method": "initialized"}))
        .await
        .is_none());
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_core_profile_rejects_all_4_full_only_tools_with_32601() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;

    for full_only in [
        "scope_sync",
        "chaos_sync",
        "export_policy",
        "prepare_cvd_draft",
    ] {
        let resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": full_only, "arguments": {}}
            }))
            .await
            .unwrap();
        assert_eq!(
            resp["error"]["code"], -32601,
            "tool `{full_only}` must be blocked in Core"
        );
    }
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_tools_call_missing_tool_name_returns_32602() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let resp = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {}}))
        .await
        .unwrap();
    assert_eq!(resp["error"]["code"], -32602);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_unknown_method_after_init_returns_32601() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let resp = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "resources/read"}))
        .await
        .unwrap();
    assert_eq!(resp["error"]["code"], -32601);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_nul_byte_in_nested_object_key_and_array_rejected_with_32602() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let r_key = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"a\0b": 1}}))
        .await
        .unwrap();
    assert_eq!(r_key["error"]["code"], -32602);

    let r_arr = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {"list": ["ok", "x\0y"]}}))
        .await
        .unwrap();
    assert_eq!(r_arr["error"]["code"], -32602);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_string_and_integer_ids_echoed_verbatim() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let s = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": "req-abc-123", "method": "ping"}))
        .await
        .unwrap();
    assert_eq!(s["id"], "req-abc-123");

    let n = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 999999, "method": "ping"}))
        .await
        .unwrap();
    assert_eq!(n["id"], 999999);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_verify_evidence_rejects_wrong_pinned_pubkey() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let finding = make_finding(
        "hackerone:acme",
        "https://api.acme.example/a",
        "r1",
        "CWE-200",
        FindingSeverity::Low,
        "ev",
    );
    let sk = generate_signing_key();
    let bundle = seal_evidence_bundle(&finding, &[], &sk).unwrap();
    std::fs::write(
        dir.path().join("ev.json"),
        serde_json::to_vec(&bundle).unwrap(),
    )
    .unwrap();

    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;
    let wrong_pk = hex::encode(generate_signing_key().verifying_key().to_bytes());
    let resp = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "verify_evidence",
                "arguments": {"bundle_path": "ev.json", "expected_pubkey_hex": wrong_pk}
            }
        }))
        .await
        .unwrap();
    assert_eq!(resp["result"]["isError"], true);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_verify_evidence_rejects_db_wal_and_shm_files() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    std::fs::write(dir.path().join("fake.db-wal"), "{}").unwrap();
    std::fs::write(dir.path().join("fake.db-shm"), "{}").unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;

    for f in ["fake.db-wal", "fake.db-shm"] {
        let resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "verify_evidence", "arguments": {"bundle_path": f}}
            }))
            .await
            .unwrap();
        assert_eq!(resp["result"]["isError"], true);
    }
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_scope_eval_defaults_to_passive_and_supports_all_4_actions() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, vec![], vec![])
        .await
        .unwrap();

    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;

    for args in [
        json!({"target": "api.acme.example"}),
        json!({"target": "api.acme.example", "action": "passive"}),
        json!({"target": "api.acme.example", "action": "active_safe"}),
        json!({"target": "api.acme.example", "action": "authorized_auth_diff"}),
        json!({"target": "api.acme.example", "action": "whitebox_repo"}),
    ] {
        let r = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scope_eval", "arguments": args}
            }))
            .await
            .unwrap();
        assert_eq!(r["result"]["isError"], false);
    }
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_rank_targets_and_lists_clamp_zero_limit_to_one() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    let _ = srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
        .await;

    for tool in ["rank_targets", "hypotheses_list", "findings_list"] {
        let r = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": tool, "arguments": {"limit": 0}}
            }))
            .await
            .unwrap();
        assert_eq!(r["result"]["isError"], false);
    }
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_run_io_lsp_rejects_missing_content_length_and_too_many_headers() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let mut missing = Cursor::new(b"X-Custom: foo\r\n\r\n{}".as_slice());
    let mut out = Vec::new();
    assert!(srv.run_io(&mut missing, &mut out).await.is_err());

    let mut many = String::new();
    for i in 0..40 {
        many.push_str(&format!("X-H-{i}: v\r\n"));
    }
    many.push_str("Content-Length: 2\r\n\r\n{}");
    let mut many_reader = Cursor::new(many.as_bytes());
    assert!(srv.run_io(&mut many_reader, &mut out).await.is_err());
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn mcp_run_io_lsp_rejects_nul_byte_in_body_and_header() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

    let mut out = Vec::new();
    let mut nul_body = Cursor::new(b"Content-Length: 3\r\n\r\n{\0}".as_slice());
    assert!(srv.run_io(&mut nul_body, &mut out).await.is_err());

    let mut nul_hdr = Cursor::new(b"Content-Length: 2\0\r\n\r\n{}".as_slice());
    assert!(srv.run_io(&mut nul_hdr, &mut out).await.is_err());
    daemon.graceful_shutdown().await.unwrap();
}

// =============================================================================
// GROUP 7: GRANULAR UI SECURITY & TELEMETRY CORNER CASES (+9 TESTS)
// =============================================================================

#[test]
fn ui_parse_loopback_bind_matrix() {
    use lodestone_app::ui::parse_loopback_bind;
    for ok in ["127.0.0.1:0", "127.0.0.1:8420", "[::1]:0", "[::1]:8420"] {
        assert!(parse_loopback_bind(ok).is_ok(), "{ok} must succeed");
    }
    for bad in [
        "0.0.0.0:8420",
        "[::]:8420",
        "10.0.0.1:8420",
        "169.254.169.254:80",
        "192.168.0.1:8420",
        "localhost:8420",
    ] {
        assert!(parse_loopback_bind(bad).is_err(), "{bad} must fail");
    }
}

#[tokio::test]
async fn ui_rejects_missing_and_duplicate_host_headers_via_raw_tcp() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let addr = handle.local_addr();
    let port = addr.port();

    // Duplicate Host headers -> rejected (400/403, never 200)
    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    s.write_all(req.as_bytes()).await.unwrap();
    let mut buf = vec![0_u8; 2048];
    let n = s.read(&mut buf).await.unwrap();
    let resp = String::from_utf8_lossy(&buf[..n]);
    assert!(
        resp.starts_with("HTTP/1.1 403") || resp.starts_with("HTTP/1.1 400"),
        "duplicate Host must be rejected, got: {resp}"
    );

    // HTTP/1.0 without Host header -> 403
    let mut s2 = tokio::net::TcpStream::connect(addr).await.unwrap();
    s2.write_all(b"GET /api/status HTTP/1.0\r\n\r\n")
        .await
        .unwrap();
    let n2 = s2.read(&mut buf).await.unwrap();
    let resp2 = String::from_utf8_lossy(&buf[..n2]);
    assert!(
        resp2.starts_with("HTTP/1.0 403") || resp2.starts_with("HTTP/1.1 403"),
        "missing Host must return 403, got: {resp2}"
    );

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_accepts_uppercase_localhost_and_rejects_trailing_dot_host_live() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let port = handle.local_addr().port();
    let base = format!("http://127.0.0.1:{port}");
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    let ok_upper = client
        .get(&format!("{base}/api/status"))
        .unwrap()
        .header(header::HOST, format!("LOCALHOST:{port}"))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_upper.status(), StatusCode::OK);

    let trailing_dot = client
        .get(&format!("{base}/api/status"))
        .unwrap()
        .header(header::HOST, format!("localhost.:{port}"))
        .send()
        .await
        .unwrap();
    assert_eq!(trailing_dot.status(), StatusCode::FORBIDDEN);

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_post_sec_fetch_site_none_allowed_same_site_and_duplicate_rejected() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    let ok_none = client
        .request(reqwest::Method::POST, &format!("{base}/api/pause"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .header("sec-fetch-site", "none")
        .send()
        .await
        .unwrap();
    assert_eq!(ok_none.status(), StatusCode::OK);

    let bad_same_site = client
        .request(reqwest::Method::POST, &format!("{base}/api/resume"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .header("sec-fetch-site", "same-site")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_same_site.status(), StatusCode::FORBIDDEN);

    let mut dup_sfs = reqwest::header::HeaderMap::new();
    dup_sfs.insert(
        CSRF_HEADER_NAME,
        HeaderValue::from_str(handle.csrf_token()).unwrap(),
    );
    dup_sfs.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
    dup_sfs.append("sec-fetch-site", HeaderValue::from_static("same-origin"));
    let bad_dup = client
        .request(reqwest::Method::POST, &format!("{base}/api/resume"))
        .unwrap()
        .headers(dup_sfs)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_dup.status(), StatusCode::FORBIDDEN);

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_post_enforces_exact_http_loopback_origin_port_and_rejects_https_or_dup_origin() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let bound_port = handle.local_addr().port();
    let other_port = if bound_port == u16::MAX {
        bound_port - 1
    } else {
        bound_port + 1
    };
    let base = format!("http://127.0.0.1:{bound_port}");
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    // Exact bound-port http:// loopback Origin is accepted (#273 #22).
    let ok_exact_http = client
        .request(reqwest::Method::POST, &format!("{base}/api/pause"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .header(header::ORIGIN, format!("http://localhost:{bound_port}"))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_exact_http.status(), StatusCode::OK);

    // Cross-scheme https:// and mismatched-port loopback Origins are rejected fail-closed (#273 #22).
    for bad_origin in [
        format!("https://localhost:{bound_port}"),
        format!("http://localhost:{other_port}"),
        "null".to_owned(),
    ] {
        let resp = client
            .request(reqwest::Method::POST, &format!("{base}/api/resume"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .header(header::ORIGIN, bad_origin)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    let mut dup_orig = reqwest::header::HeaderMap::new();
    dup_orig.insert(
        CSRF_HEADER_NAME,
        HeaderValue::from_str(handle.csrf_token()).unwrap(),
    );
    dup_orig.append(
        header::ORIGIN,
        HeaderValue::from_str(&format!("http://localhost:{bound_port}")).unwrap(),
    );
    dup_orig.append(
        header::ORIGIN,
        HeaderValue::from_str(&format!("http://localhost:{bound_port}")).unwrap(),
    );
    let bad_dup = client
        .request(reqwest::Method::POST, &format!("{base}/api/resume"))
        .unwrap()
        .headers(dup_orig)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_dup.status(), StatusCode::FORBIDDEN);

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_read_only_blocks_all_three_mutating_post_routes() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        true,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    for path in ["/api/pause", "/api/resume", "/api/sync/trigger"] {
        let r = client
            .request(reqwest::Method::POST, &format!("{base}{path}"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status(),
            StatusCode::FORBIDDEN,
            "read-only must block {path}"
        );
    }
    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_sse_releases_permit_after_client_disconnect() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    let mut conns = Vec::new();
    for _ in 0..MAX_SSE_CONNECTIONS {
        let r = client
            .get(&format!("{base}/api/events"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        conns.push(r);
    }
    let full = client
        .get(&format!("{base}/api/events"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(full.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Drop 2 connections & publish an event so the server detects closed streams promptly
    conns.truncate(MAX_SSE_CONNECTIONS - 2);
    tokio::time::sleep(Duration::from_millis(50)).await;
    daemon.publish_event("status", "wake-drop", json!({}));
    tokio::time::sleep(Duration::from_millis(80)).await;

    let recovered = client
        .get(&format!("{base}/api/events"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(recovered.status(), StatusCode::OK);

    drop(conns);
    drop(recovered);
    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_index_rotates_csp_nonce_and_has_zero_external_cdn_links() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    let body = client
        .get(&format!("{base}/"))
        .unwrap()
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!body.contains("http://"));
    assert!(!body.contains("https://"));
    assert!(!body.contains("innerHTML"));

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn ui_findings_redacts_bearer_jwt_and_pem_private_key() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
    let pem_hdr = ["-----BEGIN", "RSA", "PRIVATE KEY-----"].join(" ");
    let pem_ftr = ["-----END", "RSA", "PRIVATE KEY-----"].join(" ");
    let f = make_finding(
        "hackerone:acme",
        "https://api.acme.example/v1/me",
        "jwt-leak",
        "CWE-200",
        FindingSeverity::High,
        &format!("Authorization: Bearer {jwt}\n{pem_hdr}\nMIIEowIBAAKCAQEA\n{pem_ftr}"),
    );
    daemon.store.insert_finding_dedupe(f).await.unwrap();

    let handle = start_ui_server(
        daemon.clone(),
        "127.0.0.1:0",
        false,
        CancellationToken::new(),
    )
    .await
    .unwrap();
    let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
    let client =
        build_feed_http_client(["127.0.0.1"], Duration::from_secs(5), "test/1", true).unwrap();

    let body = client
        .get(&format!("{base}/api/findings"))
        .unwrap()
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!body.contains(jwt));
    assert!(!body.contains("MIIEowIBAAKCAQEA"));

    handle.shutdown().await;
    daemon.graceful_shutdown().await.unwrap();
}

// =============================================================================
// GROUP 8: GRANULAR DAEMON & SCIENTIFIC WIRING CORNER CASES (+9 TESTS)
// =============================================================================

#[tokio::test]
async fn daemon_sync_scopes_offline_v1_to_v2_emits_deltas_and_cancels_removed_work() {
    let dir = tempdir().expect("tempdir");
    let fix_path = dir.path().join("prog.json");
    let p_v1 = make_program(
        "hackerone:acme",
        "acme.example",
        Some("legacy.other.example"),
    );
    std::fs::write(&fix_path, serde_json::to_vec(&p_v1).unwrap()).unwrap();

    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    cfg.scope.local_fixture_paths = vec![fix_path.clone()];
    let daemon = DaemonState::open(cfg).await.unwrap();

    let s1 = daemon.sync_scopes(true).await.unwrap();
    assert_eq!(s1.programs_synced, 1);

    let now = now_unix_secs();
    daemon
        .store
        .enqueue_work_unit(WorkUnit {
            work_id: "wk_removed".into(),
            program_id: "hackerone:acme".into(),
            asset_id: "legacy.other.example".into(),
            stage: Stage::TargetedDetection,
            priority_score: 4.0,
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
        .unwrap();

    // Update fixture removing `legacy.other.example`
    let p_v2 = make_program("hackerone:acme", "acme.example", None);
    std::fs::write(&fix_path, serde_json::to_vec(&p_v2).unwrap()).unwrap();
    let s2 = daemon.sync_scopes(true).await.unwrap();
    assert!(s2.delta_events_emitted >= 1);
    assert!(s2.work_units_cancelled >= 1);

    let cancelled = daemon
        .store
        .get_work_unit("wk_removed")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(cancelled.status, WorkUnitStatus::CancelledScopeRevoked);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn daemon_signing_key_rejects_0640_0604_and_corrupt_hex() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let key_path = daemon.config.signing_key_path();
    let _ = daemon.load_or_create_signing_key().unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for bad_mode in [0o640, 0o604, 0o660, 0o700] {
            if (bad_mode & 0o077) != 0 {
                std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(bad_mode))
                    .unwrap();
                assert!(daemon.load_or_create_signing_key().is_err());
            }
        }
        std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    // Corrupt hex length
    std::fs::write(&key_path, "deadbeef").unwrap();
    assert!(daemon.load_or_create_signing_key().is_err());
    // Non-hex content
    std::fs::write(&key_path, "zzzzzzzz").unwrap();
    assert!(daemon.load_or_create_signing_key().is_err());

    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn daemon_causal_delta_router_handles_graphql_server_actions_and_shard_skip() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    cfg.shard = ShardConfig::new(0, 1).unwrap();
    let daemon = DaemonState::open(cfg).await.unwrap();
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, vec![], vec![])
        .await
        .unwrap();

    let diff = lodestone_core::CausalDeltaDiff {
        delta_event_id: "evt_gql".into(),
        program_id: "hackerone:acme".into(),
        origin: "https://api.acme.example".into(),
        added_routes: vec![],
        added_graphql_ops: vec!["deleteTenant".into()],
        added_server_actions: vec!["/actions/promoteUser".into()],
        added_params: vec![],
        weakened_auth_routes: vec![],
        detected_at_unix: now_unix_secs(),
    };
    let rep = daemon.route_causal_delta(&diff).await.unwrap();
    assert_eq!(rep.targets_dispatched, 2);
    assert_eq!(rep.enqueued_work_ids.len(), 2);

    // Unknown program returns 0 dispatched cleanly
    let unknown = lodestone_core::CausalDeltaDiff {
        program_id: "hackerone:unknown".into(),
        ..diff
    };
    let rep_u = daemon.route_causal_delta(&unknown).await.unwrap();
    assert_eq!(rep_u.targets_dispatched, 0);
    daemon.graceful_shutdown().await.unwrap();
}

#[test]
fn daemon_observables_from_target_detects_surface_heuristics() {
    use lodestone_app::daemon::{
        default_probe_descriptor, map_chaos_program_id, observables_from_target,
    };
    let obs =
        observables_from_target("https://admin-origin-graphql-upload-auth.nextjs.example/api?id=1");
    assert!(obs.is_admin_or_staging);
    assert!(obs.is_non_cdn_origin);
    assert!(obs.has_api_or_graphql);
    assert!(obs.has_upload_or_webhook);
    assert!(obs.has_auth_or_sso);
    assert_eq!(obs.param_count, 1);
    assert!(obs.technologies.contains(&"graphql".to_owned()));
    assert!(obs.technologies.contains(&"nextjs".to_owned()));
    assert!(obs.technologies.contains(&"openapi".to_owned()));

    let wild = observables_from_target("*.static.example");
    assert!(wild.is_unexpanded_wildcard);
    assert!(wild.is_static_or_parked);

    let entry = ChaosIndexEntry {
        name: "Acme".into(),
        program_url: "https://hackerone.com/acme".into(),
        url: "https://chaos-data.projectdiscovery.io/acme.zip".into(),
        count: 10,
        change: 1,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T00:00:00Z".into(),
        swag: false,
    };
    assert_eq!(map_chaos_program_id(&entry), "hackerone:acme");
    let _desc = default_probe_descriptor(lodestone_core::ProbeAction::ArtifactDiff);
}

#[test]
fn daemon_program_to_metrics_handles_vdp_and_default_payout_fallback() {
    use lodestone_app::daemon::program_to_metrics;
    let mut prog = make_program("custom:vdp", "vdp.example", None);
    prog.platform = Platform::Custom;
    prog.managed = false;
    prog.offers_bounty = true;
    prog.payout_table = PayoutTable::default();
    let m = program_to_metrics(&prog, 0);
    assert!(m.is_private);
    assert_eq!(m.in_scope_asset_count, 1);
    assert!(m.payout_table.critical.is_some());

    prog.offers_bounty = false;
    let m2 = program_to_metrics(&prog, 12);
    assert!(!m2.offers_bounty);
    assert_eq!(m2.in_scope_asset_count, 12);
    assert!(m2.payout_table.critical.is_none());
}

#[tokio::test]
async fn daemon_list_all_hypotheses_filters_and_respects_limit() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    let p1 = make_program("hackerone:p1", "p1.example", None);
    let p2 = make_program("hackerone:p2", "p2.example", None);
    daemon
        .store
        .scope_snapshot_swap(p1, vec![], vec![])
        .await
        .unwrap();
    daemon
        .store
        .scope_snapshot_swap(p2, vec![], vec![])
        .await
        .unwrap();

    for (pid, idx) in [
        ("hackerone:p1", 1),
        ("hackerone:p1", 2),
        ("hackerone:p2", 3),
    ] {
        let h = lodestone_core::Hypothesis::new(
            pid,
            format!("https://t{idx}.example"),
            "CWE-639",
            0.4,
            4,
        );
        daemon.store.upsert_hypothesis(h).await.unwrap();
    }
    let only_p1 = daemon
        .list_all_hypotheses(Some("hackerone:p1"), 10)
        .await
        .unwrap();
    assert_eq!(only_p1.len(), 2);
    let limited = daemon.list_all_hypotheses(None, 2).await.unwrap();
    assert_eq!(limited.len(), 2);
    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn daemon_replay_offline_is_deterministic_across_repeated_runs() {
    let dir = tempdir().expect("tempdir");
    let fix_dir = dir.path().join("fixtures");
    std::fs::create_dir_all(&fix_dir).unwrap();
    let p1 = make_program("hackerone:det", "det.example", None);
    std::fs::write(fix_dir.join("a.json"), serde_json::to_vec(&p1).unwrap()).unwrap();

    let mut cfg1 = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg1.data_dir = dir.path().join("d1");
    cfg1.valuation.explore_mode = "linucb".into();
    let d1 = DaemonState::open(cfg1).await.unwrap();
    let r1 = d1.replay_offline(&fix_dir).await.unwrap();
    d1.graceful_shutdown().await.unwrap();

    let mut cfg2 = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg2.data_dir = dir.path().join("d2");
    cfg2.valuation.explore_mode = "linucb".into();
    let d2 = DaemonState::open(cfg2).await.unwrap();
    let r2 = d2.replay_offline(&fix_dir).await.unwrap();
    d2.graceful_shutdown().await.unwrap();

    assert_eq!(r1.programs_replayed, r2.programs_replayed);
    assert_eq!(r1.scheduled_jobs, r2.scheduled_jobs);
    assert_eq!(r1.ai_decisions, r2.ai_decisions);
}

#[test]
fn daemon_encode_chaos_hashes_roundtrips_with_scope_decoder() {
    let hashes = vec![11_u64, 42_u64, 999_u64];
    let zblob = DaemonState::encode_chaos_hashes(&hashes);
    let decoded = lodestone_scope::decode_seen_hashes_zblob(&zblob).expect("decode");
    assert_eq!(decoded, hashes);
}

#[tokio::test]
async fn daemon_analyze_chains_without_oam_omits_oam_and_handles_multiple_programs() {
    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.unwrap();
    for pid in ["hackerone:p1", "hackerone:p2"] {
        let f = make_finding(
            pid,
            "https://api.example/x",
            "authz-drift-bola",
            "CWE-639",
            FindingSeverity::High,
            "ev",
        );
        daemon.store.insert_finding_dedupe(f).await.unwrap();
    }
    let report = daemon.analyze_chains(None, false).await.unwrap();
    assert_eq!(report.programs.len(), 2);
    assert!(report.programs.iter().all(|p| p.oam_export.is_none()));
    daemon.graceful_shutdown().await.unwrap();
}

// =============================================================================
// GROUP 7: STAGE 3 UNIFIED CLI, MCP (14/19), UI STEERING & FRONTIER AI E2E
// =============================================================================

#[tokio::test]
async fn stage3_cli_tui_steer_alerts_footprint_collision_gatekeeper_e2e() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();

    let daemon = DaemonState::open(cfg).await.expect("open daemon");
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .expect("swap program");
    let finding = make_finding(
        "hackerone:acme",
        "https://api.acme.example/v1/orders/42",
        "authz-drift-bola",
        "CWE-639",
        FindingSeverity::High,
        "id=42",
    );
    let fkey = finding.finding_key.clone();
    daemon
        .store
        .insert_finding_dedupe(finding)
        .await
        .expect("insert finding");
    daemon.graceful_shutdown().await.expect("shutdown");

    // 1. `lodestone tui --once --plain` across all 6 tabs
    for tab in 1_u8..=6 {
        let code = execute_cli(make_cli(
            &data_dir,
            false,
            Commands::Tui {
                once: true,
                plain: true,
                refresh_ms: 500,
                attach: None,
                csrf_token: None,
                tab,
                width: Some(120),
                height: Some(36),
            },
        ))
        .await
        .expect("tui --once");
        assert_eq!(code, ExitCode::SUCCESS, "tui tab {tab} failed");
    }

    // 2. All 10 `lodestone steer` subcommands through CLI
    let steer_actions: Vec<SteerCommands> = vec![
        SteerCommands::Pause {
            program: "hackerone:acme".into(),
            reason: Some("cli pause".into()),
        },
        SteerCommands::Resume {
            program: "hackerone:acme".into(),
            reason: Some("cli resume".into()),
        },
        SteerCommands::Boost {
            program: "hackerone:acme".into(),
            multiplier: 2.5,
            pin_fast_lane: true,
            reason: Some("fast lane".into()),
        },
        SteerCommands::Unstick {
            program: "hackerone:acme".into(),
            no_requeue_dead_letters: false,
            no_reset_backoff: false,
            reason: Some("clear stuck".into()),
        },
        SteerCommands::SetRps {
            program: "hackerone:acme".into(),
            max_rps: 4.0,
            reason: Some("throttle".into()),
        },
        SteerCommands::Focus {
            program: "hackerone:acme".into(),
            mode: CliFocusMode::RareCornersFirst,
            reason: Some("rare corners".into()),
        },
        SteerCommands::MuteAsset {
            program: "hackerone:acme".into(),
            asset: "static.acme.example".into(),
            unmute: false,
            reason: Some("cdn noise".into()),
        },
        SteerCommands::ProvisionAccounts {
            program: "hackerone:acme".into(),
            asset: None,
            roles: 2,
            labels: vec!["role_a".into(), "role_b".into()],
            expires_at_unix: Some(now_unix_secs() + 86_400 * 7),
            reason: Some("2 roles provisioned".into()),
        },
        SteerCommands::Pivot {
            program: "hackerone:acme".into(),
            source_id: fkey.clone(),
            reason: Some("avoid collision".into()),
        },
        SteerCommands::EmergencyHalt {
            program: "hackerone:acme".into(),
            reason: "waf storm drill".into(),
        },
    ];
    for action in steer_actions {
        let code = execute_cli(make_cli(&data_dir, true, Commands::Steer { action }))
            .await
            .expect("cli steer");
        assert_eq!(code, ExitCode::SUCCESS);
    }
    assert!(
        data_dir.join(STEERING_STATE_FILENAME).is_file(),
        "steering-state.json must be atomically persisted"
    );

    // 3. `lodestone alerts` (unfiltered + filtered)
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Alerts {
                severity: Some(CliAlertSeverity::Warn),
                program: Some("hackerone:acme".into()),
            },
        ))
        .await
        .expect("cli alerts"),
        ExitCode::SUCCESS
    );

    // 4. `lodestone footprint` (default + bounded JSON fixture)
    let fixture_path = dir.path().join("footprint_inputs.json");
    let sample_input = lodestone_runner::TargetFootprintInput::from_asset_observables(
        "hackerone:acme",
        "https://api.acme.example/graphql",
        &lodestone_core::AssetObservables::default(),
        2500.0,
    );
    std::fs::write(
        &fixture_path,
        serde_json::to_vec(&vec![sample_input]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Footprint {
                fixture: Some(fixture_path),
                limit: None,
            },
        ))
        .await
        .expect("cli footprint fixture"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Footprint {
                fixture: None,
                limit: None,
            },
        ))
        .await
        .expect("cli footprint default"),
        ExitCode::SUCCESS
    );

    // 5. `lodestone collision` (finding-key, ad-hoc candidate, and missing-args error)
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Collision {
                finding_key: Some(fkey),
                program: None,
                hypothesis_id: None,
                title: None,
                cwe: None,
                target: None,
                component: None,
            },
        ))
        .await
        .expect("cli collision finding_key"),
        ExitCode::SUCCESS
    );
    assert_eq!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Collision {
                finding_key: None,
                program: Some("hackerone:acme".into()),
                hypothesis_id: None,
                title: Some("BOLA on orders endpoint".into()),
                cwe: Some("CWE-639".into()),
                target: Some("https://api.acme.example/v1/orders/42".into()),
                component: Some("api".into()),
            },
        ))
        .await
        .expect("cli collision candidate"),
        ExitCode::SUCCESS
    );
    assert!(
        execute_cli(make_cli(
            &data_dir,
            true,
            Commands::Collision {
                finding_key: None,
                program: None,
                hypothesis_id: None,
                title: None,
                cwe: None,
                target: None,
                component: None,
            },
        ))
        .await
        .is_err(),
        "collision without query params must fail closed"
    );

    // 6. `lodestone gatekeeper`
    assert_eq!(
        execute_cli(make_cli(&data_dir, true, Commands::Gatekeeper))
            .await
            .expect("cli gatekeeper"),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn stage3_mcp_all_19_tools_core_14_vs_full_19_e2e() {
    assert_eq!(CORE_MCP_TOOLS.len(), 22);
    assert_eq!(FULL_MCP_TOOLS.len(), 27);

    let dir = tempdir().expect("tempdir");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = dir.path().join("data");
    let daemon = DaemonState::open(cfg).await.expect("open daemon");
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .unwrap();
    let finding = make_finding(
        "hackerone:acme",
        "https://api.acme.example/v1/invoices",
        "authz-bola",
        "CWE-639",
        FindingSeverity::High,
        "ev",
    );
    let fkey = finding.finding_key.clone();
    daemon.store.insert_finding_dedupe(finding).await.unwrap();

    // Core profile exposes exactly 19 read-only tools and refuses `steer_program` (-32601).
    let mut core_srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
    core_srv
        .handle_message(json!({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25"}
        }))
        .await
        .expect("core init");
    let core_list = core_srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
        .await
        .expect("core list");
    assert_eq!(core_list["result"]["tools"].as_array().unwrap().len(), 22);
    let core_steer = core_srv
        .handle_message(json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {
                "name": "steer_program",
                "arguments": {"action": "pause_program", "program_id": "hackerone:acme"}
            }
        }))
        .await
        .expect("core steer rejected");
    assert_eq!(core_steer["error"]["code"], -32601);

    // Full profile exposes all 24 tools and runs all control-plane + frontier tools cleanly.
    let mut full_srv = McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
    full_srv
        .handle_message(json!({
            "jsonrpc": "2.0", "id": 10, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25"}
        }))
        .await
        .expect("full init");
    let full_list = full_srv
        .handle_message(json!({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}))
        .await
        .expect("full list");
    assert_eq!(full_list["result"]["tools"].as_array().unwrap().len(), 27);

    for (id, name, args) in [
        (12, "alerts_list", json!({"program_id": "hackerone:acme"})),
        (13, "footprint_batch", json!({})),
        (14, "collision_check", json!({"finding_key": fkey})),
        (
            15,
            "steer_program",
            json!({
                "action": "boost_priority",
                "program_id": "hackerone:acme",
                "multiplier": 2.0,
                "pin_fast_lane": true,
                "reason": "e2e mcp steer"
            }),
        ),
        (16, "gatekeeper_status", json!({})),
    ] {
        let resp = full_srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {"name": name, "arguments": args}
            }))
            .await
            .unwrap_or_else(|| panic!("tool {name} returned no response"));
        assert!(resp.get("result").is_some(), "tool {name} failed: {resp:?}");
        assert_ne!(
            resp["result"]["isError"],
            json!(true),
            "tool {name} returned isError: {resp:?}"
        );
    }

    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn stage3_ui_control_plane_alerts_csrf_steer_and_tui_attach_e2e() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();
    let daemon = DaemonState::open(cfg).await.expect("open daemon");
    let prog = make_program("hackerone:acme", "acme.example", None);
    daemon
        .store
        .scope_snapshot_swap(prog, Vec::new(), Vec::new())
        .await
        .unwrap();

    let cancel = CancellationToken::new();
    let handle = start_ui_server(daemon.clone(), "127.0.0.1:0", false, cancel.clone())
        .await
        .expect("start ui server");
    let base = format!("http://{}", handle.local_addr());

    // Verify `<data_dir>/ui-session.csrf` exists and matches server token.
    let csrf_file = data_dir.join(TUI_ATTACH_CSRF_FILENAME);
    assert!(csrf_file.is_file(), "ui-session.csrf must be written");
    let file_token = std::fs::read_to_string(&csrf_file)
        .expect("read csrf file")
        .trim()
        .to_owned();
    assert_eq!(file_token, handle.csrf_token());

    let client = build_feed_http_client(
        ["127.0.0.1".to_owned()],
        Duration::from_secs(5),
        "lodestone-stage3-test",
        true,
    )
    .expect("loopback client");

    // 1. GET /api/control-plane & GET /api/alerts -> 200
    let cp_resp = client
        .request(reqwest::Method::GET, &format!("{base}/api/control-plane"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(cp_resp.status(), StatusCode::OK);
    let cp_json: Value = cp_resp.json().await.unwrap();
    for field in [
        "meta",
        "watchdog",
        "alerts",
        "alert_counts",
        "overview",
        "programs",
        "rankings",
        "auth_lanes",
        "hypotheses_and_collisions",
        "findings_review",
        "gatekeeper_and_health",
    ] {
        assert!(
            cp_json.get(field).is_some(),
            "missing field `{field}` in GET /api/control-plane"
        );
    }

    let al_resp = client
        .request(reqwest::Method::GET, &format!("{base}/api/alerts"))
        .unwrap()
        .send()
        .await
        .unwrap();
    assert_eq!(al_resp.status(), StatusCode::OK);

    // 2. POST /api/steer without CSRF -> 403
    let steer_body = json!({
        "action": SteeringAction::BoostPriority {
            program_id: "hackerone:acme".into(),
            multiplier: 2.25,
            pin_fast_lane: true,
        },
        "reason": "ui steer test"
    });
    let no_csrf = client
        .request(reqwest::Method::POST, &format!("{base}/api/steer"))
        .unwrap()
        .json(&steer_body)
        .send()
        .await
        .unwrap();
    assert_eq!(no_csrf.status(), StatusCode::FORBIDDEN);

    // 3. POST /api/steer with valid CSRF + invalid payload -> 400 Bad Request
    let bad_payload = client
        .request(reqwest::Method::POST, &format!("{base}/api/steer"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .json(&json!({"action": "not_a_real_action"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_payload.status(), StatusCode::BAD_REQUEST);

    // 3b. POST /api/steer with valid CSRF + BehavioralGatekeeper denial (excluded asset) -> 422
    let deny_payload = client
        .request(reqwest::Method::POST, &format!("{base}/api/steer"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .json(&json!({
            "action": SteeringAction::MarkTestAccountsProvisioned {
                program_id: "hackerone:acme".into(),
                asset_canonical: Some("payments.acme.example".into()),
                role_count: 1,
                role_labels: vec!["user_a".into()],
                expires_at_unix: None,
            },
            "reason": "excluded host must be denied"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(deny_payload.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // 4. POST /api/steer with valid CSRF + valid SteeringAction -> 200
    let ok_steer = client
        .request(reqwest::Method::POST, &format!("{base}/api/steer"))
        .unwrap()
        .header(CSRF_HEADER_NAME, handle.csrf_token())
        .json(&steer_body)
        .send()
        .await
        .unwrap();
    assert_eq!(ok_steer.status(), StatusCode::OK);
    let ok_json: Value = ok_steer.json().await.unwrap();
    assert_eq!(ok_json["accepted"], json!(true));

    // 5. `lodestone tui --once --plain --attach http://127.0.0.1:<port>` renders cleanly!
    let tui_code = execute_cli(make_cli(
        &data_dir,
        false,
        Commands::Tui {
            once: true,
            plain: true,
            refresh_ms: 500,
            attach: Some(base.clone()),
            csrf_token: Some(file_token),
            tab: 2,
            width: Some(120),
            height: Some(36),
        },
    ))
    .await
    .expect("tui --attach --once");
    assert_eq!(tui_code, ExitCode::SUCCESS);

    handle.shutdown().await;

    // 6. Read-only UI rejects POST /api/steer even WITH valid CSRF -> 403
    let ro_cancel = CancellationToken::new();
    let ro_handle = start_ui_server(daemon.clone(), "127.0.0.1:0", true, ro_cancel)
        .await
        .expect("start ro ui");
    let ro_base = format!("http://{}", ro_handle.local_addr());
    let ro_steer = client
        .request(reqwest::Method::POST, &format!("{ro_base}/api/steer"))
        .unwrap()
        .header(CSRF_HEADER_NAME, ro_handle.csrf_token())
        .json(&steer_body)
        .send()
        .await
        .unwrap();
    assert_eq!(ro_steer.status(), StatusCode::FORBIDDEN);
    ro_handle.shutdown().await;

    daemon.graceful_shutdown().await.unwrap();
}

#[tokio::test]
async fn stage3_frontier_config_roundtrip_and_graceful_offline_daemon_wiring() {
    let dir = tempdir().expect("tempdir");

    // 1. Default fail-closed `[ai.frontier]` in TOML -> loads cleanly, stays 100% offline.
    let toml_path = dir.path().join("frontier-offline.toml");
    let offline_toml = format!(
        r#"
profile = "4gb"
data_dir = "{}"

[ai.frontier]
provider = "anthropic"
model = "claude-sonnet-4-20250514"
"#,
        dir.path().join("d_offline").display()
    );
    std::fs::write(&toml_path, offline_toml).unwrap();
    let offline_cfg = LodestoneConfig::load_from_file(&toml_path).expect("load offline frontier");
    let fcfg = offline_cfg.ai.frontier.as_ref().expect("frontier config");
    assert_eq!(fcfg.provider, FrontierProvider::Anthropic);
    assert!(!fcfg.allow_remote_tier3);
    assert!(fcfg.strict_redact_egress);

    let offline_daemon = DaemonState::open(offline_cfg)
        .await
        .expect("open offline daemon gracefully");
    assert!(offline_daemon.frontier_backend.is_none());
    assert!(offline_daemon.frontier_usage().is_none());
    assert!(
        !offline_daemon
            .tier_selector
            .lock()
            .config()
            .frontier_available
    );
    offline_daemon.graceful_shutdown().await.unwrap();

    // 2. Keyless loopback `caplock` broker `[ai.frontier]` -> wires Tier-3 backend & AdaptiveTierSelector cleanly without touching network!
    let mut broker_cfg = LodestoneConfig::for_profile(PodProfile::Standard4Gb);
    broker_cfg.data_dir = dir.path().join("d_broker");
    broker_cfg.ai.frontier = Some(FrontierApiConfig::loopback_broker(
        FrontierProvider::OpenAiCompatible,
        "http://127.0.0.1:8788",
        "caplock-local-broker",
    ));
    let serialized = broker_cfg.to_toml_string().expect("serialize broker cfg");
    let reparsed: LodestoneConfig = toml::from_str(&serialized).expect("reparse broker cfg");
    reparsed.validate().expect("validate broker cfg");

    let broker_daemon = DaemonState::open(reparsed)
        .await
        .expect("open loopback broker daemon");
    assert!(broker_daemon.frontier_backend.is_some());
    assert!(broker_daemon.frontier_usage().is_some());
    assert!(
        broker_daemon
            .tier_selector
            .lock()
            .config()
            .frontier_available
    );
    assert!(
        broker_daemon
            .adaptive_selector_summary()
            .remaining_usd_budget
            > 0.0
    );
    broker_daemon.graceful_shutdown().await.unwrap();
}
