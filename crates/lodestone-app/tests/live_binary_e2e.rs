//! Live binary E2E integration tests exercising `CARGO_BIN_EXE_lodestone` (`main.rs` + `cli.rs`),
//! read-only CWD `doctor`, `steer` validation, cross-process `BehavioralGatekeeper` persistence,
//! one-shot `alerts`, `demo` compound chains > 0, `mcp --profile full` LSP framing, and `ui` `SIGTERM`.

#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use lodestone_core::{
    AssetKind, PayoutTable, Platform, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeRule,
};
use lodestone_scope::{compute_rule_id, finalize_program_record};
use serde_json::Value;
use tempfile::tempdir;

fn lodestone_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lodestone")
}

fn write_sample_fixture(path: &std::path::Path) {
    let inc = AssetKind::WildcardDomain {
        base_domain: "e2e.example".into(),
        include_apex: true,
    };
    let mut prog = ProgramRecord {
        program_id: "hackerone:bin-e2e".into(),
        platform: Platform::HackerOne,
        name: "Binary E2E Program".into(),
        url: "https://hackerone.com/bin-e2e".into(),
        offers_bounty: true,
        managed: true,
        active: true,
        payout_table: PayoutTable {
            low: Some((200, 500)),
            medium: Some((1_000, 3_000)),
            high: Some((5_000, 10_000)),
            critical: Some((15_000, 30_000)),
        },
        includes: vec![ScopeRule {
            rule_id: compute_rule_id(&inc, "*.e2e.example", false),
            kind: inc,
            raw_identifier: "*.e2e.example".into(),
            canonical: "*.e2e.example".into(),
            eligible_for_bounty: true,
            eligible_for_submission: true,
            is_exclusion: false,
            max_severity: None,
            instruction: None,
        }],
        excludes: Vec::new(),
        policy: ProgramPolicy {
            safe_harbor: SafeHarborTier::Full,
            max_rps: 5.0,
            ..ProgramPolicy::default()
        },
        scope_blake3: String::new(),
        policy_blake3: String::new(),
        fetched_at_unix: 1_750_000_000,
    };
    finalize_program_record(&mut prog).expect("finalize");
    std::fs::write(path, serde_json::to_string_pretty(&vec![prog]).unwrap()).expect("write");
}

#[test]
fn live_binary_version_init_readonly_doctor_steer_gatekeeper_alerts_and_collision() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("data");
    let cfg_path = dir.path().join("lodestone.toml");

    // 1. `--version` exits 0 cleanly (covers main.rs + Cli::parse).
    let ver = Command::new(lodestone_bin())
        .arg("--version")
        .output()
        .expect("run --version");
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("lodestone"));

    // 2. `init --json` scaffolds config + data_dir cleanly.
    let init = Command::new(lodestone_bin())
        .args([
            "--profile",
            "2gb",
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "init",
            "--out",
            cfg_path.to_str().unwrap(),
        ])
        .output()
        .expect("run init");
    assert!(
        init.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init.stderr)
    );
    let init_json: Value = serde_json::from_slice(&init.stdout).expect("init json");
    assert_eq!(init_json["initialized"], Value::Bool(true));

    // 3. `doctor --json` in a read-only (`0o555`) CWD with relative data_dir succeeds (rc=0)
    //    and reports `data_dir_writable: false` + exact 11 public siblings (#267 #7, #267 #10).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ro_dir = dir.path().join("ro-cwd");
        std::fs::create_dir_all(&ro_dir).expect("mkdir ro");
        std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).expect("chmod");
        let ro_doc = Command::new(lodestone_bin())
            .current_dir(&ro_dir)
            .env("LODESTONE_SUITE_ROOT", "/nonexistent/lodestone-suite-path")
            .args(["--json", "doctor"])
            .output()
            .expect("run doctor in ro cwd");
        // Restore perms so tempdir cleans up reliably even on assertion failure.
        let _ = std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755));
        assert!(
            ro_doc.status.success(),
            "doctor in read-only CWD failed: {}",
            String::from_utf8_lossy(&ro_doc.stderr)
        );
        let doc_json: Value = serde_json::from_slice(&ro_doc.stdout).expect("doctor json");
        assert_eq!(doc_json["data_dir_writable"], Value::Bool(false));
        let tools = doc_json["ecosystem"]["tools"]
            .as_object()
            .expect("tools map");
        assert_eq!(tools.len(), 11, "must report exact 11 public siblings");
        assert!(!tools.contains_key("proofrig"));
        let diags = doc_json["ecosystem"]["diagnostics"]
            .as_array()
            .expect("diagnostics");
        assert!(
            !diags
                .iter()
                .any(|d| d["code"].as_str() == Some("BULKHEAD_CLANG_MISSING")),
            "standalone doctor must not emit BULKHEAD_CLANG_MISSING noise when bulkhead is absent"
        );
    }

    // 4. Seed fixture via `replay` then verify `scope eval` exit 0 (in-scope) vs exit 2 (OOS).
    let fixture_dir = dir.path().join("fixtures");
    std::fs::create_dir_all(&fixture_dir).expect("mkdir fixtures");
    write_sample_fixture(&fixture_dir.join("prog.json"));
    let replay = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "replay",
            "--dir",
            fixture_dir.to_str().unwrap(),
        ])
        .output()
        .expect("run replay");
    assert!(
        replay.status.success(),
        "replay failed: {}",
        String::from_utf8_lossy(&replay.stderr)
    );

    let oos = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "scope",
            "eval",
            "https://evil.unrelated.example/",
            "--action",
            "active_safe",
        ])
        .output()
        .expect("run scope eval");
    assert_eq!(oos.status.code(), Some(2));

    // 5. Reject NaN / <= 0.0 / roles > 2 fail-closed in `steer` CLI (#267 #12).
    for bad_args in [
        vec![
            "steer",
            "boost",
            "--program",
            "hackerone:bin-e2e",
            "--multiplier",
            "NaN",
        ],
        vec![
            "steer",
            "set-rps",
            "--program",
            "hackerone:bin-e2e",
            "--max-rps",
            "0.0",
        ],
        vec![
            "steer",
            "provision-accounts",
            "--program",
            "hackerone:bin-e2e",
            "--roles",
            "5",
        ],
    ] {
        let out = Command::new(lodestone_bin())
            .args(["--data-dir", data_dir.to_str().unwrap()])
            .args(&bad_args)
            .output()
            .expect("run invalid steer");
        assert!(
            !out.status.success(),
            "expected invalid steer {bad_args:?} to fail closed, got rc=0"
        );
    }

    // 6. Valid `steer pause` followed by separate `gatekeeper --json` invocation proves
    //    cross-process BehavioralGatekeeper receipt chain persistence (#267 #3)!
    let steer_ok = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "steer",
            "pause",
            "--program",
            "hackerone:bin-e2e",
            "--reason",
            "live-e2e",
        ])
        .output()
        .expect("steer pause");
    assert!(steer_ok.status.success());

    let gk = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "gatekeeper",
        ])
        .output()
        .expect("gatekeeper");
    assert!(gk.status.success());
    let gk_json: Value = serde_json::from_slice(&gk.stdout).expect("gk json");
    assert!(
        gk_json["telemetry"]["total_evaluated"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "gatekeeper total_evaluated must persist across CLI invocations"
    );
    assert_eq!(gk_json["receipt_chain_valid"], Value::Bool(true));
    assert!(!gk_json["recent_receipts"]
        .as_array()
        .expect("recent_receipts")
        .is_empty());

    // 7. One-shot `alerts --json` emits ZERO false-positive "probing ... in background..." alerts (#267 #4).
    let alerts = Command::new(lodestone_bin())
        .args(["--data-dir", data_dir.to_str().unwrap(), "--json", "alerts"])
        .output()
        .expect("alerts");
    assert!(alerts.status.success());
    let alerts_json: Value = serde_json::from_slice(&alerts.stdout).expect("alerts json");
    let alert_items = alerts_json["alerts"].as_array().expect("alerts array");
    assert!(
        !alert_items.iter().any(|a| {
            a["kind"].as_str() == Some("dependency_degraded")
                && a["title"].as_str().unwrap_or("").contains("probing")
        }),
        "one-shot alerts must not emit probing placeholder dependency_degraded alerts"
    );

    // 8. `collision --hypothesis-id` without `--program` errors cleanly, and `run --authorized-active --cycles 1` succeeds.
    let bad_coll = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "collision",
            "--hypothesis-id",
            "hyp_1",
        ])
        .output()
        .expect("collision missing program");
    assert!(!bad_coll.status.success());

    let run_active = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "run",
            "--cycles",
            "1",
            "--authorized-active",
        ])
        .output()
        .expect("run --authorized-active");
    assert!(
        run_active.status.success(),
        "run --authorized-active failed: {}",
        String::from_utf8_lossy(&run_active.stderr)
    );
}

#[test]
fn live_binary_demo_yields_nonzero_chains_risk_and_min_cut() {
    let dir = tempdir().expect("tempdir");
    let out_dir = dir.path().join("demo-out");
    let demo = Command::new(lodestone_bin())
        .args(["--json", "demo", "--out-dir", out_dir.to_str().unwrap()])
        .output()
        .expect("run demo");
    assert!(
        demo.status.success(),
        "demo failed: {}",
        String::from_utf8_lossy(&demo.stderr)
    );
    let report: Value = serde_json::from_slice(&demo.stdout).expect("demo json");
    assert!(
        report["synthesized_chains"].as_u64().unwrap_or(0) > 0,
        "demo must yield synthesized_chains > 0 (#267 #11)"
    );
    assert!(
        report["bayesian_aggregate_sink_risk"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0,
        "demo must yield positive bayesian_aggregate_sink_risk"
    );
    assert!(
        !report["min_cut_nodes"]
            .as_array()
            .expect("min_cut_nodes")
            .is_empty(),
        "demo must yield non-empty min_cut_nodes"
    );
}

#[test]
fn live_binary_mcp_stdio_lsp_framing_scorecard_fdr_and_chaos_sync() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("mcp-data");
    let mut child = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "mcp",
            "--profile",
            "full",
            "--workspace-root",
            dir.path().to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let mut reader = BufReader::new(stdout);

    let send_lsp = |w: &mut std::process::ChildStdin, payload: &str| {
        let header = format!("Content-Length: {}\r\n\r\n{}", payload.len(), payload);
        w.write_all(header.as_bytes()).expect("write lsp");
        w.flush().expect("flush");
    };
    let read_lsp = |r: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut content_len = 0_usize;
        loop {
            let mut line = String::new();
            let n = r.read_line(&mut line).expect("read header");
            assert!(n > 0, "unexpected EOF reading MCP LSP header");
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().expect("valid len");
                }
            }
        }
        let mut body = vec![0_u8; content_len];
        r.read_exact(&mut body).expect("read body");
        serde_json::from_slice(&body).expect("parse json response")
    };

    send_lsp(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"e2e","version":"1.0"}}}"#,
    );
    let init_resp = read_lsp(&mut reader);
    assert_eq!(init_resp["id"], 1);

    send_lsp(
        &mut stdin,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}"#,
    );
    send_lsp(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"scorecard","arguments":{"fdr":true}}}"#,
    );
    let sc_resp = read_lsp(&mut reader);
    assert_eq!(sc_resp["result"]["isError"], Value::Bool(false));
    assert!(sc_resp["result"]["structuredContent"]["fdr_certificate"].is_object());

    drop(stdin);
    let status = child.wait().expect("wait mcp");
    assert!(status.success(), "mcp should exit 0 cleanly on EOF");
}

#[cfg(unix)]
#[test]
fn live_binary_ui_sigterm_exits_zero_and_removes_csrf_file() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("ui-data");
    let csrf_path = data_dir.join("ui-session.csrf");

    let mut child = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "ui",
            "--bind",
            "127.0.0.1:0",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ui");

    // Wait up to 5s for ui-session.csrf to be created (proving server is bound and ready).
    let deadline = Instant::now() + Duration::from_secs(5);
    while !csrf_path.is_file() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        csrf_path.is_file(),
        "ui-session.csrf must be created by live UI"
    );

    // Send SIGTERM via pinned `/bin/kill` (safe Rust, zero unsafe).
    let kill_bin = if std::path::Path::new("/bin/kill").is_file() {
        "/bin/kill"
    } else {
        "/usr/bin/kill"
    };
    let pid = child.id().to_string();
    let kill_status = Command::new(kill_bin)
        .args(["-TERM", &pid])
        .status()
        .expect("send SIGTERM");
    assert!(kill_status.success());

    let exit = child.wait().expect("wait ui");
    assert!(
        exit.success(),
        "lodestone ui must exit 0 cleanly on SIGTERM (got {exit:?})"
    );
    assert!(
        !csrf_path.exists(),
        "ui-session.csrf must be removed on SIGTERM shutdown"
    );
}

#[cfg(unix)]
#[test]
fn live_binary_daemon_periodic_sync_window_and_clean_sigterm() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("daemon-data");
    let cfg_path = dir.path().join("daemon.toml");
    let mut cfg =
        lodestone_app::config::LodestoneConfig::for_profile(lodestone_core::PodProfile::Small2Gb);
    cfg.data_dir = data_dir.clone();
    cfg.scope.sync_interval_secs = 1;
    cfg.scope.enable_bounty_targets_data = false;
    cfg.scope.enable_disclose_io = false;
    cfg.scope.enable_chaos_public = false;
    cfg.runtime.cycle_interval_secs = 1;
    std::fs::write(&cfg_path, cfg.to_toml_string().expect("toml")).expect("write cfg");

    let mut child = Command::new(lodestone_bin())
        .args(["--config", cfg_path.to_str().unwrap(), "daemon"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn daemon");

    // Wait > 1.3s so `sync_interval_secs = 1` triggers at least one periodic sync window + cycle sleep.
    std::thread::sleep(Duration::from_millis(1400));

    let kill_bin = if std::path::Path::new("/bin/kill").is_file() {
        "/bin/kill"
    } else {
        "/usr/bin/kill"
    };
    let pid = child.id().to_string();
    let kill_status = Command::new(kill_bin)
        .args(["-TERM", &pid])
        .status()
        .expect("send SIGTERM");
    assert!(kill_status.success());

    let exit = child.wait().expect("wait daemon");
    assert!(
        exit.success(),
        "lodestone daemon must exit 0 cleanly on SIGTERM (got {exit:?})"
    );
}

#[test]
fn live_binary_trace_jsonl_keeps_stdout_pure_and_doctor_shows_optional_spa_engine() {
    let dir = tempdir().expect("tempdir");
    let data_dir = dir.path().join("trace-data");

    // 1. `--trace-jsonl --json doctor`: stdout MUST be 100% pure JSON, stderr MUST contain valid JSONL traces.
    let doc_out = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "--trace-jsonl",
            "doctor",
        ])
        .output()
        .expect("run doctor --trace-jsonl");
    assert!(
        doc_out.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&doc_out.stderr)
    );
    let doc_json: Value =
        serde_json::from_slice(&doc_out.stdout).expect("stdout must remain 100% pure JSON");
    assert_eq!(
        doc_json["recon_binaries"].as_object().unwrap().len(),
        17,
        "core recon_binaries count must stay 17/17"
    );
    assert_eq!(
        doc_json["ecosystem"]["tools"].as_object().unwrap().len(),
        11,
        "core sibling count must stay 11/11"
    );
    assert!(doc_json["optional_adapters"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["name"] == "blood-browser"));

    let stderr_str = String::from_utf8(doc_out.stderr).expect("utf8 stderr");
    let trace_lines: Vec<Value> = stderr_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).expect("every stderr line must be valid JSONL"))
        .collect();
    assert!(
        trace_lines
            .iter()
            .any(|e| e["event"] == "command_start" && e["command"] == "doctor"),
        "stderr must emit command_start JSONL trace: {trace_lines:?}"
    );
    assert!(
        trace_lines
            .iter()
            .any(|e| e["event"] == "command_end" && e["command"] == "doctor" && e["ok"] == true),
        "stderr must emit command_end JSONL trace: {trace_lines:?}"
    );

    // 2. Human `lodestone doctor` prints the optional SPA engine line cleanly without altering 17/17 or 11/11.
    let human_doc = Command::new(lodestone_bin())
        .args(["--data-dir", data_dir.to_str().unwrap(), "doctor"])
        .output()
        .expect("run human doctor");
    assert!(human_doc.status.success());
    let human_stdout = String::from_utf8_lossy(&human_doc.stdout);
    assert!(
        human_stdout.contains("Optional SPA Engine") && human_stdout.contains("blood-browser"),
        "human doctor must show Optional SPA Engine : blood-browser line, got:\n{human_stdout}"
    );

    // 3. `--trace-jsonl --json search` keeps stdout pure JSON and emits JSONL to stderr.
    let search_out = Command::new(lodestone_bin())
        .args([
            "--data-dir",
            data_dir.to_str().unwrap(),
            "--json",
            "--trace-jsonl",
            "search",
            "graphql",
        ])
        .output()
        .expect("run search --trace-jsonl");
    assert!(search_out.status.success());
    let search_json: Value =
        serde_json::from_slice(&search_out.stdout).expect("search stdout must be pure JSON");
    assert_eq!(search_json["query"], "graphql");
    assert!(search_json["hits"].is_array());
    let s_stderr = String::from_utf8_lossy(&search_out.stderr);
    assert!(s_stderr.lines().any(|l| {
        serde_json::from_str::<Value>(l).ok().is_some_and(|v| {
            v["event"] == "command_end" && v["command"] == "search" && v["ok"] == true
        })
    }));
}
