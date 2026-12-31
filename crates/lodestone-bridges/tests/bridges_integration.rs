//! Exhaustive unit, property, and live-host integration tests for `lodestone-bridges`.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use lodestone_bridges::{
    decode_seen_hashes_zblob, default_suite_root, encode_seen_hashes_zblob, extract_version_line,
    find_in_path, find_in_path_list, inspect_broken_shebang, is_executable_file, parse_json_stdout,
    pinned_python3_path, resolve_node_path, sanitize_chaos_host_line, validate_chaos_handle,
    AsmieBridge, AsmieInferRequest, BoresightBridge, BoresightChaosSeeder, BountyStudioBridge,
    BridgeCommandRunner, BridgeInvocation, BridgeOutput, BulkheadBridge, CaissonBridge,
    CaplockBridge, CaplockWrapConfig, EcosystemConfig, EcosystemRegistry, IronforgeBridge,
    LazarusBridge, LazarusGymModelDiscovery, MetamorphBridge, MetamorphExportTarget,
    MockBridgeRunner, ProofrigBridge, ShearwallBridge, TokioBridgeRunner,
    DEFAULT_CAPLOCK_WRAP_ADDR, FORBIDDEN_METAMORPH_SUBCOMMANDS, MAX_ZBLOB_UNCOMPRESSED_BYTES,
    MIN_GGUF_WEIGHT_BYTES, MIN_REAL_MODEL_BYTES, SUITE_ROOT_ENV_VAR,
};
use lodestone_core::{
    blake3_prefix_u64, AdapterStatus, BridgeError, EcosystemBridge, Platform, ScopeAction,
    ScopeCandidate, ScopeDecision, ScopeDenyReason, ScopeEvaluator,
};
use proptest::prelude::*;
use rusqlite::Connection;
use serde::Deserialize;
use tempfile::TempDir;
use zeroize::Zeroizing;

struct AllowSuffixScope {
    allowed_suffix: String,
    excluded_exact: String,
}

impl ScopeEvaluator for AllowSuffixScope {
    fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
        match candidate {
            ScopeCandidate::Host { host } => {
                if host == &self.excluded_exact {
                    return ScopeDecision::Deny {
                        reason: ScopeDenyReason::ExplicitlyExcluded {
                            rule_id: "excl-1".to_string(),
                        },
                    };
                }
                if host == &self.allowed_suffix
                    || host.ends_with(&format!(".{}", self.allowed_suffix))
                {
                    ScopeDecision::Allow {
                        program_id: "hackerone:acme".to_string(),
                        rule_id: "inc-1".to_string(),
                        eligible_for_bounty: true,
                    }
                } else {
                    ScopeDecision::Deny {
                        reason: ScopeDenyReason::NotInScope,
                    }
                }
            }
            _ => ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            },
        }
    }

    fn evaluate_ip(&self, _ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope,
        }
    }

    fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
        ScopeDecision::Allow {
            program_id: "hackerone:acme".to_string(),
            rule_id: "inc-1".to_string(),
            eligible_for_bounty: true,
        }
    }
}

fn write_gz_file(path: &Path, content: &[u8]) {
    let f = File::create(path).expect("create gz fixture");
    let mut enc = GzEncoder::new(f, Compression::fast());
    enc.write_all(content).expect("write gz bytes");
    enc.finish().expect("finish gz");
}

fn create_boresight_fixture_db(db_path: &Path, handle: &str, source_updated: &str) {
    let conn = Connection::open(db_path).expect("create fixture sqlite db");
    conn.execute_batch(
        "CREATE TABLE program_assets (
            handle TEXT PRIMARY KEY,
            total INTEGER NOT NULL,
            roots TEXT NOT NULL,
            branches TEXT NOT NULL,
            source TEXT NOT NULL,
            source_updated TEXT,
            updated_at TEXT NOT NULL
        );",
    )
    .expect("create program_assets table");
    conn.execute(
        "INSERT INTO program_assets (handle, total, roots, branches, source, source_updated, updated_at)
         VALUES (?1, 4, '[[\"acme.example\", 4]]', '[]', 'chaos', ?2, '2026-12-23T18:00:00Z')",
        rusqlite::params![handle, source_updated],
    )
    .expect("insert program_assets row");
}

// ============================================================================
// 1. BoresightChaosSeeder: fixture, handle traversal, gz-bomb, zblob & live DB
// ============================================================================

#[test]
fn boresight_chaos_handle_validation_rejects_traversal_and_bad_chars() {
    for valid in ["acme", "aiven_ltd", "8x8", "my-prog.v2", "A_B-1.2"] {
        assert!(
            validate_chaos_handle(valid).is_ok(),
            "expected valid handle: {valid}"
        );
    }
    for invalid in [
        "",
        ".",
        "..",
        "../etc/passwd",
        "sub/acme",
        "acme..evil",
        "acme\\evil",
        "acme evil",
        "acme;id",
        "acme\0null",
        &"a".repeat(129),
    ] {
        let err = validate_chaos_handle(invalid).expect_err("must reject invalid handle");
        assert!(
            matches!(err, BridgeError::InvalidInput(_)),
            "expected InvalidInput for `{invalid:?}`, got {err:?}"
        );
    }
}

#[test]
fn boresight_chaos_seeder_streams_filters_and_packs_zblob_without_copying() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");
    let db_path = data_dir.join("boresight.db");

    create_boresight_fixture_db(&db_path, "acme_corp", "2026-12-23");
    let lines = concat!(
        "u003ewww.coinspot.com.au\n",
        "*.acme.example\n",
        "API.ACME.EXAMPLE.\n",
        "app.acme.example\n",
        "app.acme.example\n",
        "excluded.acme.example\n",
        "other-domain.example\n",
        "# comment\n",
        "\n",
        "staging.acme.example\n",
    );
    write_gz_file(&sub_dir.join("acme_corp.txt.gz"), lines.as_bytes());

    let seeder = BoresightChaosSeeder::new(&data_dir, &db_path);
    let assets = seeder.list_program_assets().expect("list program_assets");
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0].handle, "acme_corp");
    assert_eq!(assets[0].source_updated.as_deref(), Some("2026-12-23"));
    assert_eq!(assets[0].roots, vec![("acme.example".to_string(), 4)]);

    let scope = AllowSuffixScope {
        allowed_suffix: "acme.example".to_string(),
        excluded_exact: "excluded.acme.example".to_string(),
    };
    let seeded = seeder
        .seed_handle("acme_corp", Some(&scope))
        .expect("seed_handle");
    assert_eq!(seeded.handle, "acme_corp");
    assert_eq!(seeded.source_updated.as_deref(), Some("2026-12-23"));
    assert_eq!(seeded.dirty_lines_dropped, 3); // u003e..., *.acme..., # comment
    assert_eq!(seeded.out_of_scope_dropped, 2); // excluded.acme.example + other-domain.example
    assert_eq!(seeded.accepted_count, 4); // api, app, app(dup), staging
    assert_eq!(seeded.unique_hashes_count, 3);

    let decoded = decode_seen_hashes_zblob(&seeded.seen_hashes_zblob).expect("decode zblob");
    assert_eq!(decoded.len(), 3);
    assert!(decoded.contains(&blake3_prefix_u64(b"api.acme.example")));
    assert!(decoded.contains(&blake3_prefix_u64(b"app.acme.example")));
    assert!(decoded.contains(&blake3_prefix_u64(b"staging.acme.example")));
    assert!(!decoded.contains(&blake3_prefix_u64(b"excluded.acme.example")));

    // Verify zero extra files were created inside data_dir.
    let entries: Vec<_> = fs::read_dir(&sub_dir)
        .expect("read_dir")
        .flatten()
        .collect();
    assert_eq!(entries.len(), 1);
}

#[test]
fn boresight_chaos_seeder_rejects_gzip_bomb_via_read_take_cap() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");

    // 256 KiB of repetitive valid hostnames compresses to < 2 KiB, triggering a 64 KiB cap.
    let mut bomb_plain = Vec::with_capacity(260 * 1024);
    for i in 0..10_000 {
        writeln!(bomb_plain, "sub-{i:05}.bomb.example").expect("write");
    }
    write_gz_file(&sub_dir.join("bomb.txt.gz"), &bomb_plain);

    let seeder = BoresightChaosSeeder::new(&data_dir, data_dir.join("missing.db"))
        .with_max_uncompressed_bytes(64 * 1024);
    let err = seeder
        .seed_handle("bomb", None)
        .expect_err("must reject gz bomb exceeding cap");
    assert!(
        matches!(err, BridgeError::CapExceeded(_)),
        "expected CapExceeded, got {err:?}"
    );
}

#[cfg(unix)]
#[test]
fn boresight_chaos_seeder_rejects_symlink_escape() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");

    let outside = dir.path().join("secret.txt.gz");
    write_gz_file(&outside, b"api.example.com\n");
    symlink(&outside, sub_dir.join("escape.txt.gz")).expect("symlink");

    let seeder = BoresightChaosSeeder::new(&data_dir, data_dir.join("missing.db"));
    let err = seeder
        .seed_handle("escape", None)
        .expect_err("must reject escaping symlink");
    assert!(
        matches!(err, BridgeError::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

#[test]
fn boresight_chaos_seeder_live_readonly_host_check_if_present() {
    let suite_root = default_suite_root();
    let (live_data, live_db) = lodestone_bridges::resolve_boresight_data_paths(&suite_root);
    if !live_db.is_file() {
        return;
    }
    let seeder = BoresightChaosSeeder::new(&live_data, &live_db);
    let assets = seeder
        .list_program_assets()
        .expect("read live boresight program_assets");
    assert!(
        assets.len() >= 100,
        "expected >= 100 Chaos programs in live boresight.db, got {}",
        assets.len()
    );

    // Stream a small real program (e.g. `alohi` or `bitwarden`) read-only with zero copies.
    let target_handle = assets
        .iter()
        .find(|a| a.handle == "alohi" || a.handle == "bitwarden")
        .map(|a| a.handle.as_str())
        .unwrap_or(assets[0].handle.as_str());
    if live_data
        .join("subdomains")
        .join(format!("{target_handle}.txt.gz"))
        .is_file()
    {
        let seeded = seeder
            .seed_handle(target_handle, None)
            .expect("live stream seed_handle");
        assert!(seeded.unique_hashes_count > 0);
        let hashes =
            decode_seen_hashes_zblob(&seeded.seen_hashes_zblob).expect("decode live zblob");
        assert_eq!(hashes.len() as u64, seeded.unique_hashes_count);
    }
}

#[tokio::test]
async fn boresight_bridge_always_injects_both_data_dir_and_db_env() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"target":"acme.example","cves":[]}"#);
    mock.push_ok(r#"{"enriched":true}"#);

    let bridge = BoresightBridge::with_runner(
        "/opt/suite/boresight/backend",
        "/opt/data/boresight",
        "/opt/data/boresight/boresight.db",
        "/usr/bin/python3",
        mock.clone(),
    );
    let hunt = bridge
        .hunt("acme.example", Some("api"), &["nginx".to_string()], 5)
        .await
        .expect("mock hunt");
    assert_eq!(hunt["target"], "acme.example");

    let enrich = bridge
        .enrich(Path::new("/tmp/findings.sarif"), "sarif", "kev")
        .await
        .expect("mock enrich");
    assert_eq!(enrich["enriched"], true);

    let calls = mock.recorded();
    assert_eq!(calls.len(), 2);
    for inv in &calls {
        assert_eq!(inv.program, PathBuf::from("/usr/bin/python3"));
        assert_eq!(
            inv.env.get("BORESIGHT_OFFLINE").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            inv.env.get("BORESIGHT_DATA_DIR").map(String::as_str),
            Some("/opt/data/boresight")
        );
        assert_eq!(
            inv.env.get("BORESIGHT_DB").map(String::as_str),
            Some("/opt/data/boresight/boresight.db")
        );
        assert_eq!(
            inv.env.get("PYTHONPATH").map(String::as_str),
            Some("/opt/suite/boresight/backend")
        );
    }
}

// ============================================================================
// 2. LazarusGymModelDiscovery & LazarusBridge
// ============================================================================

#[test]
fn lazarus_gym_discovery_excludes_imatrix_and_small_files() {
    let dir = TempDir::new().expect("tempdir");
    let gym = dir.path().join("L.A.Z.A.R.U.S.-GYM");
    let model_dir = gym.join("exports").join("lazarus-qwen3.5-4b-v5-apex");
    let gguf_dir = model_dir.join("gguf");
    fs::create_dir_all(&gguf_dir).expect("mkdir gguf");

    // Top-level imatrix (must be ignored).
    fs::write(
        model_dir.join("lazarus-qwen3.5-4b-v5-apex.imatrix.gguf"),
        vec![0u8; 4096],
    )
    .expect("write top imatrix");
    // Nested imatrix inside gguf/ (must ALSO be excluded by filename filter).
    fs::write(gguf_dir.join("bad.imatrix.gguf"), vec![0u8; 4096]).expect("write nested imatrix");
    // Undersized stub inside gguf/ (must be excluded by size filter).
    fs::write(gguf_dir.join("stub.gguf"), vec![0u8; 128]).expect("write stub");
    // Valid model above custom threshold.
    fs::write(
        gguf_dir.join("lazarus-qwen3.5-4b-v5-apex.i1-IQ4_XS.gguf"),
        vec![0u8; 2048],
    )
    .expect("write real fixture");

    let disc = LazarusGymModelDiscovery::new(&gym, dir.path().join("L.A.Z.A.R.U.S."))
        .with_min_weight_bytes(1024);
    let models = disc.discover_models().expect("discover");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].model_name, "lazarus-qwen3.5-4b-v5-apex");
    assert_eq!(models[0].quant, "IQ4_XS");
}

#[test]
fn lazarus_gym_live_discovery_excludes_imatrix_and_recommends_4gb_champion() {
    let root = default_suite_root();
    if !root.join("L.A.Z.A.R.U.S.-GYM").join("exports").is_dir() {
        return;
    }
    let disc = LazarusGymModelDiscovery::from_root(&root);
    let models = disc.discover_models().expect("live gym discovery");
    assert!(
        !models.is_empty(),
        "expected discovered GGUF models in live L.A.Z.A.R.U.S.-GYM/exports"
    );
    for m in &models {
        assert!(m.size_bytes >= MIN_GGUF_WEIGHT_BYTES);
        assert!(
            !m.path.to_string_lossy().contains("imatrix"),
            "must never include imatrix file: {}",
            m.path.display()
        );
    }
    let rec = disc
        .recommend_for_vram_gib(4)
        .expect("recommend 4gb")
        .expect("expected 4gb fitting model");
    assert!(rec.estimated_vram_mib <= 4096);
    assert!(
        disc.detect_llama_server().is_some(),
        "expected bundled llama-cuda/llama-vulkan server in L.A.Z.A.R.U.S."
    );
}

#[tokio::test]
async fn lazarus_bridge_keeps_hmac_key_in_env_and_validates_profiles() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok("scope verified");
    let bridge = LazarusBridge::with_runner(
        "/opt/suite/L.A.Z.A.R.U.S.",
        "/usr/bin/python3",
        mock.clone(),
    );

    let res = bridge
        .scope_verify(Path::new("/tmp/allow.txt"), "super-secret-hmac-key")
        .await
        .expect("mock scope_verify");
    assert!(res.verified);

    let calls = mock.recorded();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].program, PathBuf::from("/usr/bin/python3"));
    assert!(
        !calls[0].args.iter().any(|a| a.contains("super-secret")),
        "HMAC key must NEVER appear in argv"
    );
    assert_eq!(
        calls[0].env.get("LAZARUS_SCOPE_KEY").map(String::as_str),
        Some("super-secret-hmac-key")
    );

    let mcp_ok = bridge
        .build_mcp_spec("small-llm", None, Some(Path::new("/tmp/allow.txt")))
        .expect("small-llm profile valid");
    assert!(mcp_ok.args.contains(&"small-llm".to_string()));
    assert!(bridge
        .build_mcp_spec("unknown-profile", None, None)
        .is_err());
}

// ============================================================================
// 3. AsmieBridge: <1 MiB & demo_micro stub rejection, flags, strict JSON
// ============================================================================

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct StrictTriageVerdict {
    action: String,
    score: f32,
}

#[tokio::test]
async fn asmie_bridge_rejects_stub_models_and_enforces_strict_schema_and_flags() {
    let dir = TempDir::new().expect("tempdir");

    // 1. Reject small < 1 MiB file.
    let small_model = dir.path().join("tiny.gguf");
    fs::write(&small_model, vec![0u8; 512]).expect("write small stub");
    assert!(matches!(
        AsmieBridge::validate_model_file(&small_model),
        Err(BridgeError::InvalidInput(_))
    ));

    // 2. Reject demo_micro.asmie even if >= 1 MiB.
    let demo_stub = dir.path().join("demo_micro.asmie");
    fs::write(&demo_stub, vec![0u8; (MIN_REAL_MODEL_BYTES + 16) as usize]).expect("write demo");
    assert!(matches!(
        AsmieBridge::validate_model_file(&demo_stub),
        Err(BridgeError::InvalidInput(_))
    ));

    // 3. Accept >= 1 MiB real GGUF, verify exact v0.5.0 CLI flags, and enforce deny_unknown_fields.
    let real_model = dir.path().join("qwen3-0.6b.gguf");
    fs::write(&real_model, vec![0u8; (MIN_REAL_MODEL_BYTES + 64) as usize]).expect("write real");

    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"text":"{\"action\":\"escalate\",\"score\":0.87}"}"#);
    mock.push_ok(r#"{"text":"{\"action\":\"escalate\",\"score\":0.87,\"unexpected\":true}"}"#);

    let bridge = AsmieBridge::with_runner(dir.path(), dir.path().join("asmie-cli"), mock.clone());
    let req = AsmieInferRequest::new(&real_model, "classify endpoint", 64);

    let ok_out = bridge
        .infer_typed::<StrictTriageVerdict>(&req)
        .await
        .expect("strict valid json");
    assert_eq!(
        ok_out.payload,
        StrictTriageVerdict {
            action: "escalate".to_string(),
            score: 0.87
        }
    );

    // Extra field MUST fail strict deserialization (#14 §4).
    let err = bridge
        .infer_typed::<StrictTriageVerdict>(&req)
        .await
        .expect_err("deny_unknown_fields must reject extra key");
    assert!(matches!(err, BridgeError::InvocationFailed(_)));

    let inv = &mock.recorded()[0];
    for required_flag in [
        "--json",
        "--json-mode",
        "--speculative",
        "layerskip",
        "--kv-type",
        "turboquant",
        "--repack",
        "--sandbox",
    ] {
        assert!(
            inv.args.iter().any(|a| a == required_flag),
            "missing required asmie flag `{required_flag}` in {:?}",
            inv.args
        );
    }
}

#[tokio::test]
async fn asmie_bridge_live_host_features_if_built() {
    let root = default_suite_root();
    let bridge = AsmieBridge::from_root(&root);
    if bridge.detect_artifacts().cli_path.is_none() {
        return;
    }
    let feats = bridge
        .host_features()
        .await
        .expect("live asmie-cli --host-features --json");
    assert!(feats.is_object());
}

// ============================================================================
// 4. CaplockBridge: :8788 default, RPS clamp, env-only key & live validate
// ============================================================================

#[test]
fn caplock_wrap_spec_defaults_to_8788_clamps_rps_and_guards_loopback() {
    let bridge =
        CaplockBridge::with_runner("/usr/local/bin/caplock", Arc::new(MockBridgeRunner::new()));

    let mut cfg = CaplockWrapConfig::default();
    assert_eq!(cfg.listen_addr, DEFAULT_CAPLOCK_WRAP_ADDR);
    assert_eq!(cfg.listen_addr, "127.0.0.1:8788");
    cfg.agent_max_rps = Some(0.25);
    let synthetic_key = ["sk", "secret", "value"].join("-");
    cfg.llm_api_key_env_value = Some(Zeroizing::new(synthetic_key.clone()));

    let inv = bridge.build_wrap_spec(&cfg).expect("build wrap spec");
    assert!(inv
        .args
        .windows(2)
        .any(|w| w == ["--listen", "127.0.0.1:8788"]));
    assert!(inv.args.windows(2).any(|w| w == ["--agent-max-rps", "1"]));
    assert!(!inv.args.iter().any(|a| a.contains(&synthetic_key)));
    assert_eq!(
        inv.env.get("CAPLOCK_LLM_API_KEY").map(String::as_str),
        Some(synthetic_key.as_str())
    );

    // Non-loopback must fail closed by default.
    cfg.listen_addr = "0.0.0.0:8788".to_string();
    assert!(matches!(
        bridge.build_wrap_spec(&cfg),
        Err(BridgeError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn caplock_policy_validate_live_if_binary_present() {
    let root = default_suite_root();
    let bridge = CaplockBridge::from_root(&root);
    let sample_policy = root.join("caplock").join("examples").join("caplock.toml");
    if !bridge.binary_path().is_file() || !sample_policy.is_file() {
        return;
    }
    let valid_res = bridge
        .policy_validate(&sample_policy)
        .await
        .expect("live caplock policy validate");
    assert!(
        valid_res.valid,
        "expected example caplock.toml to pass validation: {}",
        valid_res.detail
    );

    // Invalid policy with unknown field must fail closed (#[serde(deny_unknown_fields)]).
    let dir = TempDir::new().expect("tempdir");
    let bad_policy = dir.path().join("bad.toml");
    fs::write(&bad_policy, "unknown_bogus_field = true\n").expect("write bad toml");
    let bad_res = bridge
        .policy_validate(&bad_policy)
        .await
        .expect("live invalid caplock validate");
    assert!(!bad_res.valid);
}

// ============================================================================
// 5. Suite Bridges: Shearwall, Metamorph, BountyStudio, Bulkhead, Ironforge, Caisson, Proofrig
// ============================================================================

#[tokio::test]
async fn shearwall_bridge_uses_target_suite_and_out_dir_never_format_suite() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"exported":4}"#);
    mock.push_ok(r#"{"reachable_chains":2}"#);

    let bridge = ShearwallBridge::with_runner("/opt/shearwall", mock.clone());
    let out = bridge
        .export_suite(Path::new("/tmp/sw-out"), None, Some("t4_ai_agent_mcp_host"))
        .await
        .expect("mock export_suite");
    assert_eq!(out["exported"], 4);

    let sim = bridge
        .attack_sim(Some(Path::new("/tmp/target")), None)
        .await
        .expect("mock attack_sim");
    assert_eq!(sim["reachable_chains"], 2);

    let calls = mock.recorded();
    assert!(calls[0].args.windows(2).any(|w| w == ["--target", "suite"]));
    assert!(calls[0]
        .args
        .windows(2)
        .any(|w| w == ["--out-dir", "/tmp/sw-out"]));
    assert!(
        !calls[0].args.iter().any(|a| a == "--format"),
        "shearwall 0.2.0 does NOT accept --format suite"
    );
    assert_eq!(calls[1].args[0], "attack-sim");
}

#[tokio::test]
async fn metamorph_bridge_allows_offline_validate_export_and_forbids_live_pow_trap_bypass() {
    for forbidden in FORBIDDEN_METAMORPH_SUBCOMMANDS {
        let err = MetamorphBridge::assert_safe_offline_subcommand(forbidden)
            .expect_err("must reject live target-touching metamorph subcommand");
        assert!(matches!(err, BridgeError::InvalidInput(_)));
    }
    assert!(MetamorphBridge::assert_safe_offline_subcommand("validate").is_ok());
    assert!(MetamorphBridge::assert_safe_offline_subcommand("export").is_ok());

    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"passed":16,"failed":0}"#);
    mock.push_ok(r#"{"exported":true}"#);
    let bridge = MetamorphBridge::with_runner(
        "/opt/metamorph/metamorph.py",
        "/usr/bin/python3",
        mock.clone(),
    );
    let val = bridge
        .validate_strict(Path::new("/tmp/dossier"))
        .await
        .expect("mock validate");
    assert_eq!(val["passed"], 16);

    let exp = bridge
        .export_dossier(
            Path::new("/tmp/dossier"),
            MetamorphExportTarget::BountyReportStudio,
            Path::new("/tmp/out.json"),
        )
        .await
        .expect("mock export");
    assert_eq!(exp["exported"], true);

    let calls = mock.recorded();
    assert!(calls[0].args.contains(&"--strict".to_string()));
    assert!(calls[1]
        .args
        .windows(2)
        .any(|w| w == ["--target", "bounty-report-studio"]));
}

#[tokio::test]
async fn bounty_studio_maps_unregistered_platforms_and_enforces_verify_value_flag() {
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::HackerOne),
        "hackerone"
    );
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::Immunefi),
        "immunefi"
    );
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::Federacy),
        "zdi_ghsa"
    );
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::HackenProof),
        "zdi_ghsa"
    );
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::BugBountyCh),
        "zdi_ghsa"
    );
    assert_eq!(
        BountyStudioBridge::resolve_adapter(Platform::Custom),
        "zdi_ghsa"
    );

    let mock = Arc::new(MockBridgeRunner::new());
    let bridge = BountyStudioBridge::with_runner(
        "/opt/bounty-report-studio/cli/bounty-studio.mjs",
        "/usr/local/bin/node",
        mock,
    );
    let inv = bridge.build_manifest_verify_spec(
        Path::new("/tmp/finding.clean.json"),
        Path::new("/tmp/evidence.manifest.json"),
        &[PathBuf::from("/tmp/poc.txt")],
        Path::new("/tmp"),
    );
    assert!(inv
        .args
        .windows(2)
        .any(|w| w == ["--verify", "/tmp/evidence.manifest.json"]));
    assert!(inv
        .args
        .windows(2)
        .any(|w| w == ["--attach", "/tmp/poc.txt"]));
    assert!(inv.args.windows(2).any(|w| w == ["--root", "/tmp"]));

    // Live check against local bounty-report-studio if present.
    let live_root = default_suite_root();
    if live_root
        .join("bounty-report-studio/cli/bounty-studio.mjs")
        .is_file()
    {
        let live = BountyStudioBridge::from_root(&live_root);
        let programs = live.list_programs().await.expect("live list_programs");
        assert!(programs.len() >= 12);
        assert!(programs.iter().any(|p| p.id == "hackerone"));
        assert!(programs.iter().any(|p| p.id == "zdi_ghsa"));
    }
}

#[tokio::test]
async fn ironforge_caisson_bulkhead_and_decoupled_proofrig_contracts() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"unguarded_flows":1}"#);
    let ironforge = IronforgeBridge::with_runner("/opt/ironforge", mock.clone());
    let scan = ironforge
        .scan_repo(Path::new("/tmp/repo"), Some(Path::new("/tmp/out.sarif")))
        .await
        .expect("mock ironforge scan");
    assert_eq!(scan["unguarded_flows"], 1);
    assert!(mock.recorded()[0]
        .args
        .windows(2)
        .any(|w| w == ["--sarif", "/tmp/out.sarif"]));

    let mock_cs = Arc::new(MockBridgeRunner::new());
    mock_cs.push_ok(r#"{"verified":true}"#);
    let caisson = CaissonBridge::with_runner("/opt/caisson", mock_cs.clone());
    let v = caisson
        .verify_declassifier(
            Path::new("/tmp/manifest.json"),
            Path::new("/tmp/declass.wasm"),
            "00".repeat(32).as_str(),
        )
        .await
        .expect("mock caisson verify");
    assert_eq!(v["verified"], true);

    let dir = TempDir::new().expect("tempdir");
    let mock_bh = Arc::new(MockBridgeRunner::new());
    mock_bh.push_ok(r#"{"reachable_kevs":0}"#);
    let bulkhead =
        BulkheadBridge::with_runner(dir.path(), dir.path().join("bulkhead"), mock_bh.clone());
    let serve_spec = bulkhead.build_serve_userspace_spec(None, None, None);
    assert!(serve_spec
        .args
        .windows(2)
        .any(|w| w == ["--ebpf-mode", "userspace"]));
    let kev = bulkhead.ram_kev_self(None).await.expect("mock ram-kev");
    assert_eq!(kev["reachable_kevs"], 0);

    // Proofrig stale binary check + private decoupling invariant.
    let pr_bin = dir.path().join("proofrig");
    write_executable_stub(&pr_bin, b"#!/bin/sh\necho proofrig 0.1.0\n");
    let pr_toml = dir.path().join("Cargo.toml");
    fs::write(
        &pr_toml,
        "[workspace.package]\nversion = \"0.2.0\"\npublish = false\n",
    )
    .expect("write cargo toml");
    let mock_pr = Arc::new(MockBridgeRunner::new());
    mock_pr.push_ok("proofrig 0.1.0\n");
    let proofrig = ProofrigBridge::with_runner(&pr_bin, &pr_toml, mock_pr);
    assert!(proofrig.is_private_decoupled());
    let st = proofrig.doctor().await;
    assert!(
        matches!(st, AdapterStatus::DegradedNative { ref reason } if reason.contains("stale release build")),
        "expected stale release build warning, got {st:?}"
    );
}

// ============================================================================
// 6. Broken Shebang Helper & Live EcosystemRegistry::doctor() Test
// ============================================================================

#[test]
fn inspect_broken_shebang_detects_missing_interpreter() {
    let dir = TempDir::new().expect("tempdir");
    let broken = dir.path().join("broken_script");
    fs::write(&broken, "#!/nonexistent/path/to/python3.12\nprint('hi')\n")
        .expect("write broken script");
    assert_eq!(
        inspect_broken_shebang(&broken).as_deref(),
        Some("/nonexistent/path/to/python3.12")
    );

    let ok = dir.path().join("ok_script");
    fs::write(&ok, "#!/bin/sh\necho ok\n").expect("write ok script");
    assert!(inspect_broken_shebang(&ok).is_none());
}

#[tokio::test]
async fn ecosystem_registry_doctor_live_suite_root() {
    let root = default_suite_root();
    if !root.is_dir() {
        return;
    }
    let registry = EcosystemRegistry::new(EcosystemConfig::with_root(&root));
    let report = registry.doctor().await;

    assert_eq!(report.tools.len(), 12);
    assert!(
        report.pinned_python.to_string_lossy().contains("python3"),
        "expected pinned python3, got {:?}",
        report.pinned_python
    );
    let inv = report.to_inventory_report();
    assert_eq!(inv.tools.len(), 12);

    // Core compiled Rust/C/Node/Python tools must be Ready on this host.
    for expected_ready in [
        "asmie",
        "bounty-report-studio",
        "caisson",
        "caplock",
        "ironforge",
        "lazarus",
        "lazarus-gym",
        "metamorph",
        "shearwall",
    ] {
        assert!(
            matches!(
                report.tools.get(expected_ready),
                Some(AdapterStatus::Ready { .. })
            ),
            "expected `{expected_ready}` Ready on live host, got {:?}",
            report.tools.get(expected_ready)
        );
    }

    // Verify actionable diagnostics catch known real-host environment issues.
    let codes: Vec<&str> = report.diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert!(
        codes.contains(&"BROKEN_VENV_SHEBANG"),
        "expected BROKEN_VENV_SHEBANG diagnostic in {codes:?}"
    );
    assert!(
        codes.contains(&"BROKEN_MODEL_SYMLINKS"),
        "expected BROKEN_MODEL_SYMLINKS diagnostic in {codes:?}"
    );
}

fn write_executable_stub(path: &Path, content: &[u8]) {
    fs::write(path, content).expect("write stub binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
}

// ============================================================================
// 8. Phase B Hardening & Sky-Limits Coverage Suite (#94 Backlog #8, #95)
// ============================================================================

#[test]
fn seen_hashes_zblob_wire_format_is_canonical_little_endian() {
    assert_eq!(MAX_ZBLOB_UNCOMPRESSED_BYTES, 64 * 1024 * 1024);

    let single = encode_seen_hashes_zblob(&[0x0102_0304_0506_0708]).expect("encode single");
    let mut raw = Vec::new();
    GzDecoder::new(single.as_slice())
        .read_to_end(&mut raw)
        .expect("gunzip single");
    assert_eq!(
        raw,
        vec![0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01],
        "seen_hashes_zblob MUST use canonical little-endian byte order"
    );

    // Multi-value sorting + dedup + exact LE layout.
    let multi =
        encode_seen_hashes_zblob(&[0xAABB_CCDD_EEFF_0011, 0x0001, 0x0001]).expect("encode multi");
    let mut raw_multi = Vec::new();
    GzDecoder::new(multi.as_slice())
        .read_to_end(&mut raw_multi)
        .expect("gunzip multi");
    assert_eq!(raw_multi.len(), 16);
    assert_eq!(&raw_multi[0..8], &0x0001_u64.to_le_bytes());
    assert_eq!(&raw_multi[8..16], &0xAABB_CCDD_EEFF_0011_u64.to_le_bytes());
    assert_eq!(
        decode_seen_hashes_zblob(&multi).expect("decode multi"),
        vec![0x0001, 0xAABB_CCDD_EEFF_0011]
    );
}

#[test]
fn boresight_seeder_reads_multi_member_concatenated_gzip_archive() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");

    let mut enc1 = GzEncoder::new(Vec::new(), Compression::fast());
    enc1.write_all(b"alpha.acme.example\nbeta.acme.example\n")
        .expect("write m1");
    let mut combined = enc1.finish().expect("finish m1");

    let mut enc2 = GzEncoder::new(Vec::new(), Compression::fast());
    enc2.write_all(b"gamma.acme.example\ndelta.acme.example\n")
        .expect("write m2");
    combined.extend_from_slice(&enc2.finish().expect("finish m2"));

    fs::write(sub_dir.join("multi.txt.gz"), &combined).expect("write multi-member gz");

    let seeder = BoresightChaosSeeder::new(&data_dir, data_dir.join("missing.db"));
    let res = seeder.seed_handle("multi", None).expect("seed multi");
    assert_eq!(res.accepted_count, 4);
    assert_eq!(res.unique_hashes_count, 4);
    let hashes = decode_seen_hashes_zblob(&res.seen_hashes_zblob).expect("decode");
    for host in [
        "alpha.acme.example",
        "beta.acme.example",
        "gamma.acme.example",
        "delta.acme.example",
    ] {
        assert!(
            hashes.contains(&blake3_prefix_u64(host.as_bytes())),
            "missing host from 2nd gzip member: {host}"
        );
    }
}

#[test]
fn boresight_seeder_handles_1mib_single_line_without_newline_bounded() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");

    // 1 MiB single line with NO newline -> must stay bounded and count as 1 dirty line.
    let no_nl_line = vec![b'a'; 1024 * 1024];
    write_gz_file(&sub_dir.join("long_nonl.txt.gz"), &no_nl_line);

    let seeder = BoresightChaosSeeder::new(&data_dir, data_dir.join("missing.db"));
    let res = seeder
        .seed_handle("long_nonl", None)
        .expect("seed 1MiB no-nl");
    assert_eq!(res.dirty_lines_dropped, 1);
    assert_eq!(res.accepted_count, 0);
    assert_eq!(res.uncompressed_bytes_read, 1024 * 1024);

    // 1 MiB line followed by newline and a valid host -> valid host still accepted!
    let mut with_tail = vec![b'z'; 1024 * 1024];
    with_tail.push(b'\n');
    with_tail.extend_from_slice(b"ok.acme.example\n");
    write_gz_file(&sub_dir.join("long_tail.txt.gz"), &with_tail);

    let res2 = seeder
        .seed_handle("long_tail", None)
        .expect("seed 1MiB with valid tail");
    assert_eq!(res2.dirty_lines_dropped, 1);
    assert_eq!(res2.accepted_count, 1);
    assert_eq!(res2.unique_hashes_count, 1);
}

#[test]
fn boresight_seeder_waits_through_brief_sqlite_write_lock_via_busy_timeout() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    fs::create_dir_all(&data_dir).expect("mkdir");
    let db_path = data_dir.join("boresight.db");
    create_boresight_fixture_db(&db_path, "locked_prog", "2026-12-29");

    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let lock_db_path = db_path.clone();
    let locker = std::thread::spawn(move || {
        let conn = Connection::open(&lock_db_path).expect("open writer");
        conn.execute_batch(
            "BEGIN EXCLUSIVE; UPDATE program_assets SET total = 9 WHERE handle = 'locked_prog';",
        )
        .expect("begin exclusive");
        tx.send(()).expect("signal locked");
        std::thread::sleep(Duration::from_millis(200));
        conn.execute_batch("COMMIT;").expect("commit");
    });

    rx.recv().expect("wait until writer holds exclusive lock");
    let seeder = BoresightChaosSeeder::new(&data_dir, &db_path);
    let assets = seeder
        .list_program_assets()
        .expect("busy_timeout must wait for writer commit instead of SQLITE_BUSY");
    assert_eq!(assets.len(), 1);
    assert_eq!(assets[0].total, 9);

    let watermark = seeder
        .lookup_source_updated("locked_prog")
        .expect("lookup watermark");
    assert_eq!(watermark.as_deref(), Some("2026-12-29"));
    locker.join().expect("join writer");
}

#[test]
fn boresight_seeder_corrupt_missing_db_and_corrupt_gz_errors() {
    let dir = TempDir::new().expect("tempdir");
    let data_dir = dir.path().join("data");
    let sub_dir = data_dir.join("subdomains");
    fs::create_dir_all(&sub_dir).expect("mkdir subdomains");

    // Missing DB: list_program_assets -> Unavailable, lookup_source_updated -> Ok(None).
    let missing_db = data_dir.join("missing.db");
    let seeder_missing = BoresightChaosSeeder::new(&data_dir, &missing_db);
    assert!(matches!(
        seeder_missing.list_program_assets(),
        Err(BridgeError::Unavailable(_))
    ));
    assert_eq!(
        seeder_missing
            .lookup_source_updated("acme")
            .expect("missing db returns Ok(None)"),
        None
    );

    // Invalid handle in lookup_source_updated -> InvalidInput.
    assert!(matches!(
        seeder_missing.lookup_source_updated("../bad"),
        Err(BridgeError::InvalidInput(_))
    ));

    // Corrupt SQLite DB -> InvocationFailed on both list_program_assets and lookup_source_updated.
    let corrupt_db = data_dir.join("corrupt.db");
    fs::write(&corrupt_db, b"this is definitely not a sqlite file").expect("write corrupt db");
    let seeder_corrupt = BoresightChaosSeeder::new(&data_dir, &corrupt_db);
    assert!(matches!(
        seeder_corrupt.list_program_assets(),
        Err(BridgeError::InvocationFailed(_))
    ));
    assert!(matches!(
        seeder_corrupt.lookup_source_updated("acme"),
        Err(BridgeError::InvocationFailed(_))
    ));

    // Corrupt .txt.gz -> Io error.
    fs::write(sub_dir.join("corrupt.txt.gz"), b"not-gzip-header-at-all").expect("write corrupt gz");
    assert!(matches!(
        seeder_missing.seed_handle("corrupt", None),
        Err(BridgeError::Io(_))
    ));

    // Missing .txt.gz -> Unavailable.
    assert!(matches!(
        seeder_missing.seed_handle("absent_prog", None),
        Err(BridgeError::Unavailable(_))
    ));

    // Missing subdomains directory -> Unavailable.
    let empty_seeder = BoresightChaosSeeder::new(dir.path().join("no_data"), &missing_db);
    assert!(matches!(
        empty_seeder.seed_handle("acme", None),
        Err(BridgeError::Unavailable(_))
    ));
}

#[tokio::test]
async fn boresight_bridge_triage_search_and_cli_injection_rejection() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"duplicate_risk":0.12,"cluster":"none"}"#);
    mock.push_ok(r#"{"hits":[{"cve":"CVE-2025-0001"}]}"#);

    let bridge = BoresightBridge::with_runner(
        "/opt/boresight/backend",
        "/opt/boresight/data",
        "/opt/boresight/data/boresight.db",
        "/usr/bin/python3",
        mock.clone(),
    );

    let triage = bridge
        .triage(
            "SSRF in webhook callback",
            "Server fetches user URL",
            Some("acme"),
            Some("high"),
        )
        .await
        .expect("triage");
    assert_eq!(triage["cluster"], "none");

    let prior = bridge
        .search_prior_art("graphql introspection", "h1", 10)
        .await
        .expect("search_prior_art");
    assert_eq!(prior["hits"][0]["cve"], "CVE-2025-0001");

    let calls = mock.recorded();
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0].args.iter().any(|a| a == "--no-llm"),
        "BoresightBridge::triage must pass --no-llm by default: {:?}",
        calls[0].args
    );
    assert!(calls[0].args.windows(2).any(|w| w == ["--program", "acme"]));
    assert!(calls[0]
        .args
        .windows(2)
        .any(|w| w == ["--severity", "high"]));
    assert!(
        calls[1]
            .args
            .windows(2)
            .any(|w| w == ["--", "graphql introspection"]),
        "search_prior_art must place `--` before positional query: {:?}",
        calls[1].args
    );

    // Leading `-` argument injection must fail closed before invoking runner.
    assert!(matches!(
        bridge.hunt("--evil-flag", None, &[], 5).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .hunt("acme.example", Some("--focus-inject"), &[], 5)
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .hunt("acme.example", None, &["-tech-inject".to_string()], 5)
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .enrich(Path::new("-evil.sarif"), "sarif", "kev")
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge.triage("-evil", "desc", None, None).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge.triage("ok", "desc", Some("--prog"), None).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge.search_prior_art("--db=/etc/passwd", "h1", 5).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert_eq!(
        mock.recorded().len(),
        2,
        "rejected inputs must not invoke runner"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn tokio_bridge_runner_stdout_stderr_nonzero_missing_and_truncation() {
    let runner = TokioBridgeRunner;

    // 1. Missing binary -> Unavailable.
    let missing = BridgeInvocation::new("/nonexistent/lodestone-missing-bin-xyz", vec![]);
    assert!(matches!(
        runner.run(&missing).await,
        Err(BridgeError::Unavailable(_))
    ));

    // 2. Non-zero exit + stderr capture.
    let nonzero = BridgeInvocation::new(
        "/bin/sh",
        vec![
            "-c".to_string(),
            "echo out_line; echo err_line >&2; exit 42".to_string(),
        ],
    );
    let out = runner.run(&nonzero).await.expect("run nonzero");
    assert!(!out.success());
    assert_eq!(out.exit_code, Some(42));
    assert_eq!(out.stdout.trim(), "out_line");
    assert_eq!(out.stderr.trim(), "err_line");
    assert!(!out.stdout_truncated);
    assert!(!out.stderr_truncated);

    // 3. Stdout cap truncation.
    let mut capped = BridgeInvocation::new(
        "/bin/sh",
        vec![
            "-c".to_string(),
            "printf '0123456789abcdef0123456789abcdef'".to_string(),
        ],
    );
    capped.max_stdout_bytes = 8;
    let out_cap = runner.run(&capped).await.expect("run capped");
    assert!(out_cap.stdout_truncated);
    assert_eq!(out_cap.stdout, "01234567");
}

#[cfg(unix)]
#[tokio::test]
async fn tokio_bridge_runner_real_timeout_enforced_and_reaps_child() {
    let runner = TokioBridgeRunner;
    let inv = BridgeInvocation::new("/bin/sleep", vec!["10".to_string()]).with_timeout_secs(1);
    let started = Instant::now();
    let err = runner.run(&inv).await.expect_err("sleep 10 must timeout");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "timeout took too long: {:?}",
        started.elapsed()
    );
    assert!(
        matches!(err, BridgeError::InvocationFailed(ref m) if m.contains("timed out after 1s"))
    );
}

#[test]
fn parse_json_stdout_handles_errors_truncation_and_scrubs_stderr_secrets() {
    // Non-zero exit containing Bearer token and OpenAI key in stderr MUST be scrubbed!
    let proj_tok = ["sk", "proj", "abcdefghijklmnopqrstuvwxyz1234567890"].join("-");
    let secret_stderr = BridgeOutput {
        exit_code: Some(1),
        stdout: String::new(),
        stderr: format!(
            "fatal: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sigval123 key={proj_tok}"
        ),
        stdout_truncated: false,
        stderr_truncated: false,
        elapsed_ms: 5,
    };
    let err = parse_json_stdout::<serde_json::Value>(&secret_stderr, "demo")
        .expect_err("non-zero must fail");
    let msg = err.to_string();
    assert!(!msg.contains("sigval123"), "JWT leaked in error: {msg}");
    assert!(
        !msg.contains(&proj_tok[..34]),
        "AI key leaked in error: {msg}"
    );
    assert!(
        msg.contains("[REDACTED"),
        "expected redaction marker in {msg}"
    );

    // Truncated stdout -> CapExceeded.
    let truncated = BridgeOutput {
        exit_code: Some(0),
        stdout: r#"{"ok":true}"#.to_string(),
        stderr: String::new(),
        stdout_truncated: true,
        stderr_truncated: false,
        elapsed_ms: 1,
    };
    assert!(matches!(
        parse_json_stdout::<serde_json::Value>(&truncated, "demo"),
        Err(BridgeError::CapExceeded(_))
    ));

    // Empty stdout -> InvocationFailed.
    let empty = BridgeOutput {
        exit_code: Some(0),
        stdout: "   \n  ".to_string(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
        elapsed_ms: 1,
    };
    assert!(matches!(
        parse_json_stdout::<serde_json::Value>(&empty, "demo"),
        Err(BridgeError::InvocationFailed(_))
    ));

    // Malformed JSON -> InvocationFailed.
    let bad_json = BridgeOutput {
        exit_code: Some(0),
        stdout: "{not valid json".to_string(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
        elapsed_ms: 1,
    };
    assert!(matches!(
        parse_json_stdout::<serde_json::Value>(&bad_json, "demo"),
        Err(BridgeError::InvocationFailed(_))
    ));
}

#[test]
fn extract_version_line_handles_stdout_stderr_empty_and_long_lines() {
    let from_stdout = BridgeOutput {
        exit_code: Some(0),
        stdout: "\n   \n  tool 1.2.3  \nmore".to_string(),
        stderr: "stderr-fallback".to_string(),
        ..BridgeOutput::default()
    };
    assert_eq!(
        extract_version_line(&from_stdout).as_deref(),
        Some("tool 1.2.3")
    );

    let from_stderr = BridgeOutput {
        exit_code: Some(0),
        stdout: "   \n".to_string(),
        stderr: "\n  stderr-ver 0.9.0\n".to_string(),
        ..BridgeOutput::default()
    };
    assert_eq!(
        extract_version_line(&from_stderr).as_deref(),
        Some("stderr-ver 0.9.0")
    );

    let blank = BridgeOutput::default();
    assert_eq!(extract_version_line(&blank), None);

    let long_out = BridgeOutput {
        exit_code: Some(0),
        stdout: "v".repeat(200),
        ..BridgeOutput::default()
    };
    let line = extract_version_line(&long_out).expect("long line");
    assert_eq!(line.chars().count(), 120);
}

#[cfg(unix)]
#[test]
fn find_in_path_list_skips_non_executable_shadow_and_directories() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let d1 = dir.path().join("d1");
    let d2 = dir.path().join("d2");
    let d3 = dir.path().join("d3");
    fs::create_dir_all(&d1).expect("d1");
    fs::create_dir_all(&d2).expect("d2");
    fs::create_dir_all(&d3).expect("d3");

    // d1/mytool is a directory (must be skipped).
    fs::create_dir_all(d1.join("mytool")).expect("dir named mytool");
    // d2/mytool is a non-executable 0o644 file (must be skipped!).
    let non_exec = d2.join("mytool");
    fs::write(&non_exec, b"#!/bin/sh\necho shadow\n").expect("write non-exec");
    fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert!(!is_executable_file(&non_exec));

    // d3/mytool is a real 0o755 executable (must be selected!).
    let real_exec = d3.join("mytool");
    write_executable_stub(&real_exec, b"#!/bin/sh\necho real\n");
    assert!(is_executable_file(&real_exec));

    let joined = std::env::join_paths([&d1, &d2, &d3]).expect("join paths");
    assert_eq!(find_in_path_list("mytool", &joined), Some(real_exec));

    // Invalid names return None.
    assert_eq!(find_in_path_list("", &joined), None);
    assert_eq!(find_in_path_list("sub/mytool", &joined), None);
    assert_eq!(find_in_path_list("my\0tool", &joined), None);

    // Host PATH lookup & interpreter resolvers.
    assert!(find_in_path("sh").is_some());
    assert!(find_in_path("__definitely_nonexistent_lodestone_bin__").is_none());
    let py = pinned_python3_path();
    assert!(py.to_string_lossy().contains("python3"));
    let node = resolve_node_path();
    assert!(node.to_string_lossy().contains("node"));
}

#[test]
fn caplock_wrap_config_redacts_secret_in_debug_and_skips_serialization() {
    let secret = ["sk", "live", "super", "secret", "caplock", "key", "999999"].join("-");
    let cfg = CaplockWrapConfig {
        llm_api_key_env_value: Some(Zeroizing::new(secret.clone())),
        ..CaplockWrapConfig::default()
    };

    let dbg = format!("{cfg:?}");
    assert!(
        !dbg.contains(&secret),
        "CaplockWrapConfig Debug leaked API key: {dbg}"
    );
    assert!(
        dbg.contains("[REDACTED]"),
        "expected [REDACTED] placeholder in Debug: {dbg}"
    );

    let json = serde_json::to_string(&cfg).expect("serialize CaplockWrapConfig");
    assert!(
        !json.contains(&secret),
        "CaplockWrapConfig Serialize leaked API key: {json}"
    );
    assert!(
        !json.contains("llm_api_key_env_value"),
        "llm_api_key_env_value must be skipped in serialization: {json}"
    );

    // Deserializing JSON containing `llm_api_key_env_value` wraps it in Zeroizing<String>.
    let raw_in = format!(
        r#"{{"listen_addr":"127.0.0.1:8788","enforce":true,"policy_path":null,"upstream":null,"llm_upstream":null,"receipt_log":null,"spend_cap_usd":25.0,"agent_max_rps":5.0,"llm_api_key_env_value":"{secret}","allow_non_loopback":false}}"#
    );
    let parsed: CaplockWrapConfig =
        serde_json::from_str(&raw_in).expect("deserialize CaplockWrapConfig with Zeroizing secret");
    let parsed_secret: Option<&Zeroizing<String>> = parsed.llm_api_key_env_value.as_ref();
    assert_eq!(parsed_secret.map(|z| z.as_str()), Some(secret.as_str()));
}

#[test]
fn caplock_clamp_agent_max_rps_edge_cases() {
    assert_eq!(CaplockBridge::clamp_agent_max_rps(0.0), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(-1.0), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(-0.001), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(0.5), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(f64::NAN), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(f64::INFINITY), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(f64::NEG_INFINITY), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(1.0), 1);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(4.9), 4);
    assert_eq!(CaplockBridge::clamp_agent_max_rps(25.0), 25);
}

#[tokio::test]
async fn caplock_receipt_verify_audit_mcp_and_argument_injection_rejection() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"verified":true,"entries":12}"#);
    mock.push_ok(r#"{"issues":[]}"#);

    let bridge = CaplockBridge::with_runner("/opt/caplock", mock.clone());

    let rv = bridge
        .receipt_verify(
            Path::new("/tmp/receipts.ndjson"),
            &"ab".repeat(32),
            Some("deadbeef"),
        )
        .await
        .expect("receipt_verify");
    assert_eq!(rv["verified"], true);

    let audit = bridge
        .audit_mcp_config(Path::new("/tmp/mcp.json"))
        .await
        .expect("audit_mcp_config");
    assert_eq!(audit["issues"], serde_json::json!([]));

    let calls = mock.recorded();
    assert_eq!(calls.len(), 2);
    assert!(calls[0]
        .args
        .windows(2)
        .any(|w| w == ["--expected-tail-digest", "deadbeef"]));
    assert!(calls[0]
        .args
        .windows(2)
        .any(|w| w == ["--", "/tmp/receipts.ndjson"]));
    assert!(calls[1]
        .args
        .windows(2)
        .any(|w| w == ["--config", "/tmp/mcp.json"]));

    // Reject leading `-` & invalid spend_cap_usd.
    assert!(matches!(
        bridge.policy_validate(Path::new("-evil.toml")).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .receipt_verify(Path::new("-receipts.ndjson"), "abcd", None)
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .receipt_verify(Path::new("/tmp/r.ndjson"), "--badkey", None)
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .receipt_verify(Path::new("/tmp/r.ndjson"), "abcd", Some("--tail"))
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge.audit_mcp_config(Path::new("-mcp.json")).await,
        Err(BridgeError::InvalidInput(_))
    ));
    for bad_spend in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let cfg = CaplockWrapConfig {
            spend_cap_usd: Some(bad_spend),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&cfg),
            Err(BridgeError::InvalidInput(_))
        ));
    }
    let bad_policy_cfg = CaplockWrapConfig {
        policy_path: Some(PathBuf::from("-caplock.toml")),
        ..CaplockWrapConfig::default()
    };
    assert!(matches!(
        bridge.build_wrap_spec(&bad_policy_cfg),
        Err(BridgeError::InvalidInput(_))
    ));
}

#[test]
fn asmie_bridge_rejects_bad_temperature_orphan_lora_sha_and_flag_injection() {
    let dir = TempDir::new().expect("tempdir");
    let real_model = dir.path().join("model.gguf");
    fs::write(&real_model, vec![0u8; (MIN_REAL_MODEL_BYTES + 16) as usize]).expect("write model");

    let bridge = AsmieBridge::with_runner(
        dir.path(),
        dir.path().join("asmie-cli"),
        Arc::new(MockBridgeRunner::new()),
    );

    // NaN, -1.0, +Inf, -Inf temperatures MUST be rejected.
    for bad_temp in [f32::NAN, -1.0, f32::INFINITY, f32::NEG_INFINITY] {
        let mut req = AsmieInferRequest::new(&real_model, "triage", 32);
        req.temperature = Some(bad_temp);
        assert!(
            matches!(
                bridge.build_infer_spec(&req),
                Err(BridgeError::InvalidInput(_))
            ),
            "must reject temperature {bad_temp}"
        );
    }

    // -0.0 normalizes cleanly to 0.000 (no leading `-`).
    let mut neg_zero = AsmieInferRequest::new(&real_model, "triage", 32);
    neg_zero.temperature = Some(-0.0);
    let inv_nz = bridge.build_infer_spec(&neg_zero).expect("-0.0 normalized");
    assert!(inv_nz.args.windows(2).any(|w| w == ["--temp", "0.000"]));

    // Orphan lora_sha256 without lora_path MUST be rejected.
    let mut orphan_sha = AsmieInferRequest::new(&real_model, "triage", 32);
    orphan_sha.lora_path = None;
    orphan_sha.lora_sha256 = Some("a".repeat(64));
    assert!(matches!(
        bridge.build_infer_spec(&orphan_sha),
        Err(BridgeError::InvalidInput(_))
    ));

    // Leading `-` lora_path MUST be rejected.
    let mut flag_lora = AsmieInferRequest::new(&real_model, "triage", 32);
    flag_lora.lora_path = Some(PathBuf::from("-evil.asml"));
    assert!(matches!(
        bridge.build_infer_spec(&flag_lora),
        Err(BridgeError::InvalidInput(_))
    ));

    // Malformed lora_sha256 with valid lora_path MUST be rejected.
    let mut bad_sha = AsmieInferRequest::new(&real_model, "triage", 32);
    bad_sha.lora_path = Some(dir.path().join("adapter.asml"));
    bad_sha.lora_sha256 = Some("not-64-hex".to_string());
    assert!(matches!(
        bridge.build_infer_spec(&bad_sha),
        Err(BridgeError::InvalidInput(_))
    ));

    // Valid lora_path + 64-hex lora_sha256 succeeds.
    let mut good_lora = AsmieInferRequest::new(&real_model, "triage", 32);
    good_lora.lora_path = Some(dir.path().join("adapter.asml"));
    good_lora.lora_sha256 = Some("0123456789abcdef".repeat(4));
    let inv_ok = bridge.build_infer_spec(&good_lora).expect("valid lora");
    assert!(inv_ok.args.contains(&"--lora".to_string()));
    assert!(inv_ok.args.contains(&"--lora-sha256".to_string()));

    // Leading `-` model_path and NUL prompt MUST be rejected.
    assert!(matches!(
        AsmieBridge::validate_model_file(Path::new("-evil.gguf")),
        Err(BridgeError::InvalidInput(_))
    ));
    let nul_req = AsmieInferRequest::new(&real_model, "bad\0prompt", 16);
    assert!(matches!(
        bridge.build_infer_spec(&nul_req),
        Err(BridgeError::InvalidInput(_))
    ));
}

#[cfg(unix)]
#[test]
fn lazarus_audit_model_symlinks_detects_depth1_and_depth2_broken_links() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().expect("tempdir");
    let laz_root = dir.path().join("L.A.Z.A.R.U.S.");
    let models_dir = laz_root.join("models");
    let nested_dir = models_dir.join("qwen");
    fs::create_dir_all(&nested_dir).expect("mkdir models/qwen");

    let real_file = dir.path().join("real.gguf");
    fs::write(&real_file, b"ok").expect("write real");
    symlink(&real_file, models_dir.join("valid.gguf")).expect("valid link");
    symlink(
        "/nonexistent/stale_d1.gguf",
        models_dir.join("broken_d1.gguf"),
    )
    .expect("broken d1");
    symlink(
        "/nonexistent/stale_d2.gguf",
        nested_dir.join("broken_d2.gguf"),
    )
    .expect("broken d2");

    let bridge = LazarusBridge::with_runner(
        &laz_root,
        "/usr/bin/python3",
        Arc::new(MockBridgeRunner::new()),
    );
    let broken = bridge.audit_model_symlinks();
    assert_eq!(broken.len(), 2);
    assert_eq!(
        broken[0].raw_target,
        PathBuf::from("/nonexistent/stale_d1.gguf")
    );
    assert_eq!(
        broken[1].raw_target,
        PathBuf::from("/nonexistent/stale_d2.gguf")
    );
}

#[tokio::test]
async fn lazarus_scope_check_and_cli_injection_rejection() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"allowed":true,"target":"api.acme.example"}"#);
    let bridge =
        LazarusBridge::with_runner("/opt/L.A.Z.A.R.U.S.", "/usr/bin/python3", mock.clone());

    let res = bridge
        .scope_check(Path::new("/tmp/allow.txt"), "api.acme.example")
        .await
        .expect("scope_check");
    assert_eq!(res["allowed"], true);
    let args = &mock.recorded()[0].args;
    assert!(
        args.windows(2).any(|w| w == ["--", "api.acme.example"]),
        "expected `--` separator before target in {args:?}"
    );

    // Reject leading `-`, blank, and NUL.
    for bad in ["-o", "--offensive", "  --offensive", "", "bad\0host"] {
        assert!(matches!(
            bridge.scope_check(Path::new("/tmp/allow.txt"), bad).await,
            Err(BridgeError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        bridge.build_mcp_spec("small-llm", Some(Path::new("-manifest.toml")), None),
        Err(BridgeError::InvalidInput(_))
    ));
}

#[test]
fn lazarus_gym_is_valid_gguf_weight_filename_matrix() {
    assert!(LazarusGymModelDiscovery::is_valid_gguf_weight_filename(
        "lazarus-4b.IQ4_XS.gguf"
    ));
    assert!(LazarusGymModelDiscovery::is_valid_gguf_weight_filename(
        "MODEL.GGUF"
    ));
    assert!(!LazarusGymModelDiscovery::is_valid_gguf_weight_filename(
        "model.imatrix.gguf"
    ));
    assert!(!LazarusGymModelDiscovery::is_valid_gguf_weight_filename(
        "calibration_IMATRIX_data.gguf"
    ));
    assert!(!LazarusGymModelDiscovery::is_valid_gguf_weight_filename(
        "weights.safetensors"
    ));
    assert!(!LazarusGymModelDiscovery::is_valid_gguf_weight_filename(""));
}

#[cfg(unix)]
#[test]
fn lazarus_gym_discover_models_survives_unreadable_subdir() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().expect("tempdir");
    let gym = dir.path().join("L.A.Z.A.R.U.S.-GYM");
    let locked_gguf = gym.join("exports").join("a-locked-model").join("gguf");
    let ok_gguf = gym.join("exports").join("b-readable-model").join("gguf");
    fs::create_dir_all(&locked_gguf).expect("mkdir locked");
    fs::create_dir_all(&ok_gguf).expect("mkdir ok");

    fs::write(locked_gguf.join("secret.Q4_K_M.gguf"), vec![0u8; 2048]).expect("write locked");
    fs::write(ok_gguf.join("usable.Q5_K_M.gguf"), vec![0u8; 2048]).expect("write ok");

    fs::set_permissions(&locked_gguf, fs::Permissions::from_mode(0o000)).expect("chmod 000");

    let disc = LazarusGymModelDiscovery::new(&gym, dir.path().join("L.A.Z.A.R.U.S."))
        .with_min_weight_bytes(1024);
    let result = disc.discover_models();

    // Restore permissions before assertions so TempDir cleanup always succeeds.
    let _ = fs::set_permissions(&locked_gguf, fs::Permissions::from_mode(0o755));

    let models = result.expect("discover_models must skip unreadable subdir without aborting");
    assert!(
        models
            .iter()
            .any(|m| m.model_name == "b-readable-model" && m.quant == "Q5_K_M"),
        "expected readable model to be discovered, got {models:?}"
    );
}

#[test]
fn inspect_broken_shebang_bounds_read_on_large_binary_files() {
    let dir = TempDir::new().expect("tempdir");

    // 2 MiB binary file with NO newlines and non-UTF8 bytes.
    let big_bin = dir.path().join("huge.bin");
    fs::write(&big_bin, vec![0xFFu8; 2 * 1024 * 1024]).expect("write 2 MiB bin");
    assert_eq!(inspect_broken_shebang(&big_bin), None);

    // Large file starting with `#!` followed by 64 KiB of invalid UTF-8 without newline.
    let fake_shebang_bin = dir.path().join("fake_shebang.bin");
    let mut blob = Vec::with_capacity(65_536);
    blob.extend_from_slice(b"#!");
    blob.extend(std::iter::repeat_n(0xFEu8, 65_534));
    fs::write(&fake_shebang_bin, &blob).expect("write fake shebang bin");
    assert_eq!(inspect_broken_shebang(&fake_shebang_bin), None);

    // Directory returns None cleanly.
    assert_eq!(inspect_broken_shebang(dir.path()), None);
}

struct SlowMockRunner {
    delay: Duration,
}

#[async_trait]
impl BridgeCommandRunner for SlowMockRunner {
    async fn run(&self, inv: &BridgeInvocation) -> Result<BridgeOutput, BridgeError> {
        tokio::time::sleep(self.delay).await;
        let stdout = if inv.args.iter().any(|a| a == "--json") {
            r#"{"ok":true,"version":"1.0.0"}"#.to_string()
        } else {
            "tool 1.0.0\n".to_string()
        };
        Ok(BridgeOutput {
            exit_code: Some(0),
            stdout,
            stderr: String::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            elapsed_ms: u64::try_from(self.delay.as_millis()).unwrap_or(0),
        })
    }
}

#[tokio::test]
async fn ecosystem_registry_doctor_runs_probes_concurrently() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path();

    // Create minimal executable stubs & required directories so all 11 subprocess-backed bridges
    // actually invoke SlowMockRunner::run (150ms each -> 1650ms sequential vs ~150ms concurrent).
    let bin = root.join("fake-bin");
    write_executable_stub(&bin, b"#!/bin/sh\necho ok\n");
    let script = root.join("fake.py");
    fs::write(&script, b"print('ok')\n").expect("write script");
    let bs_backend = root.join("bs-backend");
    fs::create_dir_all(&bs_backend).expect("mkdir bs");
    let bs_db = root.join("boresight.db");
    fs::write(&bs_db, b"stub").expect("write db");
    let laz_root = root.join("laz");
    fs::create_dir_all(laz_root.join("harness")).expect("mkdir laz");
    let pr_toml = root.join("Cargo.toml");
    fs::write(&pr_toml, "[package]\nversion = \"1.0.0\"\n").expect("write toml");

    let slow: Arc<dyn BridgeCommandRunner> = Arc::new(SlowMockRunner {
        delay: Duration::from_millis(150),
    });

    let mut reg = EcosystemRegistry::new(EcosystemConfig::with_root(root));
    reg.asmie = AsmieBridge::with_runner(root, &bin, slow.clone());
    reg.boresight = BoresightBridge::with_runner(&bs_backend, root, &bs_db, &bin, slow.clone());
    reg.bounty_studio = BountyStudioBridge::with_runner(&script, &bin, slow.clone());
    reg.bulkhead = BulkheadBridge::with_runner(root, &bin, slow.clone());
    reg.caisson = CaissonBridge::with_runner(&bin, slow.clone());
    reg.caplock = CaplockBridge::with_runner(&bin, slow.clone());
    reg.ironforge = IronforgeBridge::with_runner(&bin, slow.clone());
    reg.lazarus = LazarusBridge::with_runner(&laz_root, &bin, slow.clone());
    reg.metamorph = MetamorphBridge::with_runner(&script, &bin, slow.clone());
    reg.shearwall = ShearwallBridge::with_runner(&bin, slow.clone());
    reg.proofrig = ProofrigBridge::with_runner(&bin, &pr_toml, slow);

    let start = Instant::now();
    let report = reg.doctor().await;
    let elapsed = start.elapsed();

    assert_eq!(report.tools.len(), 12);
    assert!(
        elapsed < Duration::from_millis(900),
        "EcosystemRegistry::doctor() must run concurrently (<900ms for 11x150ms probes), took {elapsed:?}"
    );
}

#[test]
fn ecosystem_config_from_env_handles_missing_empty_and_custom_root() {
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct RestoreEnv(Option<OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var(SUITE_ROOT_ENV_VAR, v),
                None => std::env::remove_var(SUITE_ROOT_ENV_VAR),
            }
        }
    }
    let _restore = RestoreEnv(std::env::var_os(SUITE_ROOT_ENV_VAR));

    // Missing LODESTONE_SUITE_ROOT -> default_suite_root().
    std::env::remove_var(SUITE_ROOT_ENV_VAR);
    let cfg_missing = EcosystemConfig::from_env();
    assert_eq!(cfg_missing.suite_root, default_suite_root());

    // Empty LODESTONE_SUITE_ROOT -> default_suite_root().
    std::env::set_var(SUITE_ROOT_ENV_VAR, "");
    let cfg_empty = EcosystemConfig::from_env();
    assert_eq!(cfg_empty.suite_root, default_suite_root());

    // Custom non-empty LODESTONE_SUITE_ROOT -> honored verbatim.
    std::env::set_var(SUITE_ROOT_ENV_VAR, "/tmp/custom-suite-root");
    let cfg_custom = EcosystemConfig::from_env();
    assert_eq!(
        cfg_custom.suite_root,
        PathBuf::from("/tmp/custom-suite-root")
    );
}

#[test]
fn proofrig_manifest_version_toml_aware_ignores_comments_and_non_package_keys() {
    let dir = TempDir::new().expect("tempdir");
    let bin = dir.path().join("proofrig");
    let mock = Arc::new(MockBridgeRunner::new());

    // 1. `[package]` with `version_foo`, dependency version, and inline `# comment`.
    let toml1 = dir.path().join("c1.toml");
    fs::write(
        &toml1,
        r#"
[metadata]
version_foo = "9.9.9"
version = "8.8.8"

[dependencies]
serde = { version = "1.0.0" }

[package]
name = "proofrig"
version_foo = "7.7.7"
version = "0.2.5" # inline comment must be stripped
"#,
    )
    .expect("write c1");
    let b1 = ProofrigBridge::with_runner(&bin, &toml1, mock.clone());
    assert_eq!(b1.manifest_version().as_deref(), Some("0.2.5"));

    // 2. `[package]` with `version.workspace = true` falls back to `[workspace.package].version`.
    let toml2 = dir.path().join("c2.toml");
    fs::write(
        &toml2,
        r#"
[package]
name = "proofrig"
version.workspace = true

[workspace.package]
version = "0.3.1" # workspace comment
"#,
    )
    .expect("write c2");
    let b2 = ProofrigBridge::with_runner(&bin, &toml2, mock.clone());
    assert_eq!(b2.manifest_version().as_deref(), Some("0.3.1"));

    // 3. Only unrelated `version_foo` / `[dependencies]` -> None.
    let toml3 = dir.path().join("c3.toml");
    fs::write(
        &toml3,
        r#"
[dependencies]
foo = "1.2.3"
[package]
name = "proofrig"
version_foo = "9.9.9"
"#,
    )
    .expect("write c3");
    let b3 = ProofrigBridge::with_runner(&bin, &toml3, mock.clone());
    assert_eq!(b3.manifest_version(), None);

    // 4. Corrupt TOML and missing file -> None.
    let toml4 = dir.path().join("c4.toml");
    fs::write(&toml4, "version = [unclosed").expect("write c4");
    let b4 = ProofrigBridge::with_runner(&bin, &toml4, mock.clone());
    assert_eq!(b4.manifest_version(), None);

    let b5 = ProofrigBridge::with_runner(&bin, dir.path().join("absent.toml"), mock);
    assert_eq!(b5.manifest_version(), None);
}

#[tokio::test]
async fn ironforge_doctor_repo_and_cli_injection_rejection() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"clean":true,"tr39_findings":0}"#);

    let bridge = IronforgeBridge::with_runner("/opt/ironforge", mock.clone());
    let doc = bridge
        .doctor_repo(Path::new("/tmp/authorized-repo"))
        .await
        .expect("doctor_repo");
    assert_eq!(doc["clean"], true);
    let args = &mock.recorded()[0].args;
    assert_eq!(args[0], "doctor");
    assert!(args.windows(2).any(|w| w == ["--", "/tmp/authorized-repo"]));

    // Reject leading `-` paths on scan_repo and doctor_repo.
    assert!(matches!(
        bridge.doctor_repo(Path::new("-evil-repo")).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge.scan_repo(Path::new("-evil-repo"), None).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .scan_repo(Path::new("/tmp/repo"), Some(Path::new("-evil.sarif")))
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn caisson_forge_declassifier_and_cli_injection_rejection() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"forged":true,"wasm_blake3":"abc123"}"#);

    let bridge = CaissonBridge::with_runner("/opt/caisson", mock.clone());
    let forged = bridge
        .forge_declassifier(
            Path::new("/tmp/spec.csn"),
            Path::new("/tmp/out.wasm"),
            Path::new("/tmp/manifest.json"),
            Some(Path::new("/tmp/seal.json")),
            Some(Path::new("/tmp/key.ed25519")),
        )
        .await
        .expect("forge_declassifier");
    assert_eq!(forged["forged"], true);
    let args = &mock.recorded()[0].args;
    assert_eq!(args[0], "forge-declassifier");
    assert!(args
        .windows(2)
        .any(|w| w == ["--intent-seal", "/tmp/seal.json"]));
    assert!(args.windows(2).any(|w| w == ["--key", "/tmp/key.ed25519"]));
    assert!(args.windows(2).any(|w| w == ["--", "/tmp/spec.csn"]));

    // Reject leading `-` paths/pubkey.
    assert!(matches!(
        bridge
            .forge_declassifier(
                Path::new("-spec.csn"),
                Path::new("/tmp/out.wasm"),
                Path::new("/tmp/m.json"),
                None,
                None,
            )
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .verify_declassifier(Path::new("-m.json"), Path::new("/tmp/w.wasm"), "abcd")
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .verify_declassifier(Path::new("/tmp/m.json"), Path::new("/tmp/w.wasm"), "--key")
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn bulkhead_has_compiled_bpf_objects_and_doctor_status_transitions() {
    let dir = TempDir::new().expect("tempdir");
    let bin = dir.path().join("bulkhead");
    write_executable_stub(&bin, b"#!/bin/sh\necho bulkhead 0.5.0\n");

    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok("bulkhead 0.5.0\n");
    mock.push_ok("bulkhead 0.5.0\n");
    let bridge = BulkheadBridge::with_runner(dir.path(), &bin, mock);

    // No bpf/ dir -> false, doctor reports DegradedNative (userspace mode).
    assert!(!bridge.has_compiled_bpf_objects());
    let st_degraded = bridge.doctor().await;
    assert!(matches!(
        st_degraded,
        AdapterStatus::DegradedNative { ref reason } if reason.contains("--ebpf-mode userspace")
    ));

    // Directory named `fake.bpf.o` must NOT count as compiled BPF object.
    let bpf_dir = dir.path().join("bpf");
    fs::create_dir_all(bpf_dir.join("fake.bpf.o")).expect("mkdir fake.bpf.o");
    assert!(!bridge.has_compiled_bpf_objects());

    // Real file `lsm.bpf.o` -> true, doctor reports Ready!
    fs::write(bpf_dir.join("lsm.bpf.o"), b"\x7fELF").expect("write bpf.o");
    assert!(bridge.has_compiled_bpf_objects());
    let st_ready = bridge.doctor().await;
    assert!(matches!(st_ready, AdapterStatus::Ready { .. }));

    // Reject leading `-` catalog path.
    assert!(matches!(
        bridge.ram_kev_self(Some(Path::new("-catalog.json"))).await,
        Err(BridgeError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn metamorph_all_export_targets_and_cli_injection_rejection() {
    let all_targets = [
        (MetamorphExportTarget::Boresight, "boresight"),
        (MetamorphExportTarget::CaissonPov, "caisson-pov"),
        (MetamorphExportTarget::IronforgeSarif, "ironforge-sarif"),
        (
            MetamorphExportTarget::BountyReportStudio,
            "bounty-report-studio",
        ),
        (MetamorphExportTarget::Shearwall, "shearwall"),
    ];
    let mock = Arc::new(MockBridgeRunner::new());
    let bridge = MetamorphBridge::with_runner(
        "/opt/metamorph/metamorph.py",
        "/usr/bin/python3",
        mock.clone(),
    );

    for (target, expected_str) in all_targets {
        assert_eq!(target.as_cli_str(), expected_str);
        let json = serde_json::to_string(&target).expect("ser target");
        assert_eq!(json, format!("\"{expected_str}\""));
        let back: MetamorphExportTarget = serde_json::from_str(&json).expect("de target");
        assert_eq!(back, target);

        let inv = bridge.build_export_spec(
            Path::new("/tmp/dossier"),
            target,
            Path::new("/tmp/out.json"),
        );
        assert!(inv.args.windows(2).any(|w| w == ["--target", expected_str]));
        assert!(inv.args.windows(2).any(|w| w == ["--", "/tmp/dossier"]));
    }

    assert!(matches!(
        bridge.validate_strict(Path::new("-evil-dossier")).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .export_dossier(
                Path::new("-evil"),
                MetamorphExportTarget::Boresight,
                Path::new("/tmp/out.json"),
            )
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .export_dossier(
                Path::new("/tmp/dossier"),
                MetamorphExportTarget::Boresight,
                Path::new("-out.json"),
            )
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
}

#[tokio::test]
async fn bounty_studio_import_sarif_and_lint_strict_success_and_error_paths() {
    let mock = Arc::new(MockBridgeRunner::new());
    // 1. import_sarif success
    mock.push_ok("");
    // 2. import_sarif non-zero with secret in stderr
    mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: String::new(),
        stderr: "import error: Authorization: Bearer secret_token_abcdef123456".to_string(),
        ..BridgeOutput::default()
    });
    // 3. lint_strict success
    mock.push_ok(r#"{"schema":{"valid":true},"errCount":0}"#);
    // 4. lint_strict malformed JSON
    mock.push_ok("not-json");
    // 5. lint_strict unavailable runner
    mock.push_unavailable("node missing");

    let bridge = BountyStudioBridge::with_runner(
        "/opt/bounty-report-studio/cli/bounty-studio.mjs",
        "/usr/local/bin/node",
        mock.clone(),
    );

    let ok_imp = bridge
        .import_sarif(
            Path::new("/tmp/in.sarif"),
            Platform::HackerOne,
            Path::new("/tmp/out.json"),
        )
        .await
        .expect("import_sarif ok");
    assert!(ok_imp.success());

    let err_imp = bridge
        .import_sarif(
            Path::new("/tmp/in.sarif"),
            Platform::Custom,
            Path::new("/tmp/out.json"),
        )
        .await
        .expect_err("import_sarif nonzero");
    let err_msg = err_imp.to_string();
    assert!(!err_msg.contains("secret_token_abcdef123456"));
    assert!(matches!(err_imp, BridgeError::InvocationFailed(_)));

    let ok_lint = bridge
        .lint_strict(Path::new("/tmp/finding.json"), Platform::Bugcrowd)
        .await
        .expect("lint_strict ok");
    assert_eq!(ok_lint["schema"]["valid"], true);

    assert!(matches!(
        bridge
            .lint_strict(Path::new("/tmp/finding.json"), Platform::Intigriti)
            .await,
        Err(BridgeError::InvocationFailed(_))
    ));
    assert!(matches!(
        bridge
            .lint_strict(Path::new("/tmp/finding.json"), Platform::YesWeHack)
            .await,
        Err(BridgeError::Unavailable(_))
    ));

    // Leading `-` paths rejected fail-closed.
    assert!(matches!(
        bridge
            .import_sarif(
                Path::new("-in.sarif"),
                Platform::HackerOne,
                Path::new("/tmp/out.json")
            )
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bridge
            .lint_strict(Path::new("-finding.json"), Platform::HackerOne)
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn shearwall_injection_rejection_and_non_executable_doctor_rejection() {
    use std::os::unix::fs::PermissionsExt;

    let mock = Arc::new(MockBridgeRunner::new());
    let sw = ShearwallBridge::with_runner("/opt/shearwall", mock.clone());
    assert!(matches!(
        sw.export_suite(Path::new("-out"), None, None).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        sw.export_suite(Path::new("/tmp/out"), None, Some("--evil-profile"))
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        sw.attack_sim(Some(Path::new("-target")), None).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        sw.attack_sim(None, Some("-prof")).await,
        Err(BridgeError::InvalidInput(_))
    ));

    // Non-executable (0o644) binaries must NOT be executed by doctor().
    let dir = TempDir::new().expect("tempdir");
    let non_exec = dir.path().join("bin_no_x");
    fs::write(&non_exec, b"#!/bin/sh\necho 1.0.0\n").expect("write");
    fs::set_permissions(&non_exec, fs::Permissions::from_mode(0o644)).expect("chmod 644");

    let ironforge = IronforgeBridge::with_runner(&non_exec, mock.clone());
    assert!(matches!(
        ironforge.doctor().await,
        AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
    ));

    let caplock = CaplockBridge::with_runner(&non_exec, mock.clone());
    assert!(matches!(
        caplock.doctor().await,
        AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
    ));

    let asmie = AsmieBridge::with_runner(dir.path(), &non_exec, mock.clone());
    assert!(matches!(
        asmie.doctor().await,
        AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
    ));

    let proofrig = ProofrigBridge::with_runner(&non_exec, dir.path().join("Cargo.toml"), mock);
    assert!(matches!(
        proofrig.doctor().await,
        AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
    ));
}

#[tokio::test]
async fn bulkhead_ram_kev_self_sanitizes_and_validates_catalog_path() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"status":"ok","findings":[]}"#);
    let bh = BulkheadBridge::with_runner("/usr/bin/bulkhead", "/usr/bin/bulkhead-d", mock.clone());

    // Valid catalog path succeeds and passes `--catalog <path>`.
    let res = bh
        .ram_kev_self(Some(Path::new("/var/lib/bulkhead/kev.json")))
        .await
        .expect("valid catalog path");
    assert_eq!(res["status"], "ok");
    let rec = mock.recorded();
    assert!(rec[0]
        .args
        .windows(2)
        .any(|w| w == ["--catalog", "/var/lib/bulkhead/kev.json"]));

    // Flag-like and NUL catalog paths are rejected before spawn.
    assert!(matches!(
        bh.ram_kev_self(Some(Path::new("-evil-catalog.json"))).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        bh.ram_kev_self(Some(Path::new("/tmp/bad\0kev.json"))).await,
        Err(BridgeError::InvalidInput(_))
    ));
    assert_eq!(mock.recorded().len(), 1);
}

#[cfg(unix)]
#[test]
fn lazarus_audit_model_symlinks_does_not_follow_directory_symlinks_outside_models() {
    let tmp = TempDir::new().expect("tempdir");
    let lazarus_root = tmp.path().join("L.A.Z.A.R.U.S.");
    let models_dir = lazarus_root.join("models");
    let real_subdir = models_dir.join("real_sub");
    fs::create_dir_all(&real_subdir).expect("mkdir real_sub");

    // Broken symlink inside a real subdirectory of models/ MUST be detected.
    let inner_broken = real_subdir.join("inner_broken.gguf");
    std::os::unix::fs::symlink(tmp.path().join("missing_inner.gguf"), &inner_broken)
        .expect("inner broken symlink");

    // External directory outside models/ containing a broken symlink.
    let outside_dir = tmp.path().join("outside_dir");
    fs::create_dir_all(&outside_dir).expect("mkdir outside");
    let outside_broken = outside_dir.join("external_broken.gguf");
    std::os::unix::fs::symlink(tmp.path().join("missing_outside.gguf"), &outside_broken)
        .expect("outside broken symlink");

    // Directory symlink inside models/ pointing to outside_dir MUST NOT be descended into.
    let dir_symlink = models_dir.join("escape_link");
    std::os::unix::fs::symlink(&outside_dir, &dir_symlink).expect("dir symlink");

    let bridge = LazarusBridge::with_runner(
        &lazarus_root,
        "/usr/bin/python3",
        Arc::new(MockBridgeRunner::new()),
    );
    let broken = bridge.audit_model_symlinks();
    assert_eq!(
        broken.len(),
        1,
        "only inner real-subdir broken symlink should be reported, not external dir symlink target: {broken:?}"
    );
    assert_eq!(broken[0].symlink_path, inner_broken);
}

#[tokio::test]
async fn lazarus_scope_verify_rejects_nul_bytes_in_allow_file_and_hmac_key_before_spawn() {
    let mock = Arc::new(MockBridgeRunner::new());
    let bridge = LazarusBridge::with_runner("/tmp/lazarus", "/usr/bin/python3", mock.clone());

    let err_file = bridge
        .scope_verify(Path::new("/tmp/allow\0evil.txt"), "valid-hmac-key")
        .await
        .expect_err("NUL in allow_file must fail closed");
    assert!(matches!(err_file, BridgeError::InvalidInput(_)));

    let err_key = bridge
        .scope_verify(Path::new("/tmp/allow.txt"), "bad\0hmac-key")
        .await
        .expect_err("NUL in hmac_key must fail closed");
    assert!(matches!(err_key, BridgeError::InvalidInput(_)));

    assert!(
        mock.recorded().is_empty(),
        "scope_verify must reject NUL inputs before invoking subprocess runner"
    );
}

#[tokio::test]
async fn boresight_triage_defaults_to_no_llm_and_supports_opt_in_llm() {
    let mock = Arc::new(MockBridgeRunner::new());
    mock.push_ok(r#"{"mode":"deterministic","predicted_cwe":"CWE-639","duplicate_risk":60}"#);
    mock.push_ok(r#"{"mode":"llm","predicted_cwe":"CWE-639","duplicate_risk":58}"#);

    let bridge = BoresightBridge::with_runner(
        "/opt/boresight/backend",
        "/opt/boresight/data",
        "/opt/boresight/data/boresight.db",
        "/usr/bin/python3",
        mock.clone(),
    );

    let det = bridge
        .triage(
            "IDOR on invoice endpoint",
            "Changing id leaks PDF",
            Some("acme"),
            Some("high"),
        )
        .await
        .expect("default deterministic triage");
    assert_eq!(det["mode"], "deterministic");

    let llm = bridge
        .triage_with_llm(
            "IDOR on invoice endpoint",
            "Changing id leaks PDF",
            Some("acme"),
            Some("high"),
            true,
        )
        .await
        .expect("opt-in llm triage");
    assert_eq!(llm["mode"], "llm");

    let calls = mock.recorded();
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0].args.iter().any(|a| a == "--no-llm"),
        "default triage must pass --no-llm: {:?}",
        calls[0].args
    );
    assert!(
        !calls[1].args.iter().any(|a| a == "--no-llm"),
        "triage_with_llm(..., true) must omit --no-llm: {:?}",
        calls[1].args
    );
}

#[tokio::test]
async fn sibling_bridges_accept_exit_code_one_structured_json_and_fail_closed_otherwise() {
    // 1. IronforgeBridge::scan_repo & doctor_repo accept rc=1 valid JSON findings, reject rc=2, truncated stdout, and non-JSON rc=1.
    let if_mock = Arc::new(MockBridgeRunner::new());
    if_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"passed":false,"unguarded_flows":1,"total":18}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    if_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"passed":false,"tr39_findings":2}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    if_mock.push_output(BridgeOutput {
        exit_code: Some(2),
        stdout: r#"{"passed":false}"#.into(),
        stderr: "fatal cli error".into(),
        ..BridgeOutput::default()
    });
    if_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"passed":false}"#.into(),
        stderr: String::new(),
        stdout_truncated: true,
        ..BridgeOutput::default()
    });
    let secret = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
    if_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: String::new(),
        stderr: format!("error accessing repo with {secret}"),
        ..BridgeOutput::default()
    });

    let ironforge = IronforgeBridge::with_runner("/opt/ironforge", if_mock);
    let scan = ironforge
        .scan_repo(Path::new("/tmp/vuln-repo"), None)
        .await
        .expect("scan_repo rc=1 JSON must succeed");
    assert_eq!(scan["passed"], false);
    assert_eq!(scan["unguarded_flows"], 1);

    let doc = ironforge
        .doctor_repo(Path::new("/tmp/vuln-repo"))
        .await
        .expect("doctor_repo rc=1 JSON must succeed");
    assert_eq!(doc["passed"], false);
    assert_eq!(doc["tr39_findings"], 2);

    assert!(matches!(
        ironforge.scan_repo(Path::new("/tmp/vuln-repo"), None).await,
        Err(BridgeError::InvocationFailed(_))
    ));
    assert!(matches!(
        ironforge.scan_repo(Path::new("/tmp/vuln-repo"), None).await,
        Err(BridgeError::CapExceeded(_))
    ));
    let err = ironforge
        .scan_repo(Path::new("/tmp/vuln-repo"), None)
        .await
        .expect_err("non-JSON rc=1 must fail");
    assert!(matches!(err, BridgeError::InvocationFailed(_)));
    assert!(!err.to_string().contains(&secret));

    // 2. LazarusBridge::scope_check accepts rc=1 JSON with `data.allowed: false`, rejects rc=1 error JSON lacking `allowed`.
    let laz_mock = Arc::new(MockBridgeRunner::new());
    laz_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"ok":true,"data":{"allowed":false,"reason":"excluded host"}}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    laz_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"ok":false,"error":"scope file missing"}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    let lazarus = LazarusBridge::with_runner("/opt/L.A.Z.A.R.U.S.", "/usr/bin/python3", laz_mock);
    let denied = lazarus
        .scope_check(Path::new("/tmp/allow.txt"), "payments.demo.local")
        .await
        .expect("scope_check rc=1 denial JSON must succeed");
    assert_eq!(denied["ok"], true);
    assert_eq!(denied["data"]["allowed"], false);
    assert!(matches!(
        lazarus
            .scope_check(Path::new("/tmp/allow.txt"), "missing.demo.local")
            .await,
        Err(BridgeError::InvocationFailed(_))
    ));

    // 3. MetamorphBridge::validate_strict accepts rc=1 gate-failure JSON.
    let meta_mock = Arc::new(MockBridgeRunner::new());
    meta_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"schema":"metamorph/validate-report@1","pass":false,"gates":[{"id":"G01","passed":false}]}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    let metamorph =
        MetamorphBridge::with_runner("/opt/metamorph/metamorph.py", "/usr/bin/python3", meta_mock);
    let val = metamorph
        .validate_strict(Path::new("/tmp/dossier"))
        .await
        .expect("validate_strict rc=1 JSON must succeed");
    assert_eq!(val["pass"], false);
    assert_eq!(val["gates"][0]["id"], "G01");

    // 4. BountyStudioBridge::lint_strict accepts rc=1 lint findings JSON.
    let bs_mock = Arc::new(MockBridgeRunner::new());
    bs_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"valid":false,"findings":[{"code":"MISSING_REPRO"}]}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    let studio = BountyStudioBridge::with_runner(
        "/opt/bounty-report-studio/cli/bounty-studio.mjs",
        "/usr/local/bin/node",
        bs_mock,
    );
    let lint = studio
        .lint_strict(Path::new("/tmp/finding.json"), Platform::HackerOne)
        .await
        .expect("lint_strict rc=1 JSON must succeed");
    assert_eq!(lint["valid"], false);
    assert_eq!(lint["findings"][0]["code"], "MISSING_REPRO");

    // 5. CaplockBridge::receipt_verify accepts rc=1 structured failure JSON.
    let cap_mock = Arc::new(MockBridgeRunner::new());
    cap_mock.push_output(BridgeOutput {
        exit_code: Some(1),
        stdout: r#"{"valid":false,"failure":"ed25519 signature mismatch"}"#.into(),
        stderr: String::new(),
        ..BridgeOutput::default()
    });
    let caplock = CaplockBridge::with_runner("/opt/caplock", cap_mock);
    let rv = caplock
        .receipt_verify(Path::new("/tmp/receipts.ndjson"), &"ab".repeat(32), None)
        .await
        .expect("receipt_verify rc=1 JSON must succeed");
    assert_eq!(rv["valid"], false);
    assert_eq!(rv["failure"], "ed25519 signature mismatch");
}

#[tokio::test]
async fn caplock_wrap_policy_upstreams_validation_and_caisson_seal_pubkey() {
    let tmp = TempDir::new().expect("tempdir");
    let cap_bridge = CaplockBridge::with_runner("/opt/caplock", Arc::new(MockBridgeRunner::new()));

    // Lodestone-exported caplock.toml without mcp_upstream/llm_upstream/api_upstream:
    // fails closed unless --upstream or --llm-upstream is supplied!
    let policy_no_up = tmp.path().join("caplock_no_upstreams.toml");
    fs::write(
        &policy_no_up,
        "[upstreams]\nallow_forward_proxy = true\nforward_allowlist = [\"https://api.acme.example\"]\n",
    )
    .expect("write policy");
    let cfg_no_up = CaplockWrapConfig {
        policy_path: Some(policy_no_up.clone()),
        upstream: None,
        llm_upstream: None,
        ..CaplockWrapConfig::default()
    };
    assert!(matches!(
        cap_bridge.build_wrap_spec(&cfg_no_up),
        Err(BridgeError::InvalidInput(_))
    ));
    assert!(matches!(
        CaplockBridge::validate_wrap_upstreams(&cfg_no_up),
        Err(BridgeError::InvalidInput(_))
    ));

    // Adding --llm-upstream makes the same policy valid.
    let cfg_cli_up = CaplockWrapConfig {
        policy_path: Some(policy_no_up),
        llm_upstream: Some("https://api.openai.com".into()),
        ..CaplockWrapConfig::default()
    };
    let inv_cli = cap_bridge
        .build_wrap_spec(&cfg_cli_up)
        .expect("with llm_upstream");
    assert!(inv_cli
        .args
        .windows(2)
        .any(|w| w == ["--llm-upstream", "https://api.openai.com"]));
    assert!(CaplockBridge::validate_wrap_upstreams(&cfg_cli_up).is_ok());

    // Policy with [upstreams].llm_upstream succeeds without CLI upstream flags.
    let policy_with_up = tmp.path().join("caplock_with_upstreams.toml");
    fs::write(
        &policy_with_up,
        "[upstreams]\nllm_upstream = \"https://api.openai.com\"\n",
    )
    .expect("write policy with up");
    let cfg_pol_up = CaplockWrapConfig {
        policy_path: Some(policy_with_up),
        upstream: None,
        llm_upstream: None,
        ..CaplockWrapConfig::default()
    };
    assert!(cap_bridge.build_wrap_spec(&cfg_pol_up).is_ok());
    assert!(CaplockBridge::validate_wrap_upstreams(&cfg_pol_up).is_ok());

    // CaissonBridge::build_forge_declassifier_spec_with_pubkey & forge_declassifier_with_pubkey
    let csn_mock = Arc::new(MockBridgeRunner::new());
    csn_mock.push_ok(r#"{"forged":true,"wasi_import_count":0}"#);
    let caisson = CaissonBridge::with_runner("/opt/caisson", csn_mock.clone());
    let spec_legacy = caisson.build_forge_declassifier_spec(
        Path::new("/tmp/spec.csn"),
        Path::new("/tmp/out.wasm"),
        Path::new("/tmp/manifest.json"),
        Some(Path::new("/tmp/seal.json")),
        Some(Path::new("/tmp/key.ed25519")),
    );
    assert!(!spec_legacy.args.iter().any(|a| a == "--seal-pubkey"));

    let forged = caisson
        .forge_declassifier_with_pubkey(
            Path::new("/tmp/spec.csn"),
            Path::new("/tmp/out.wasm"),
            Path::new("/tmp/manifest.json"),
            Some(Path::new("/tmp/seal.json")),
            Some(Path::new("/tmp/custom_frost.pub")),
            Some(Path::new("/tmp/key.ed25519")),
        )
        .await
        .expect("forge with pubkey");
    assert_eq!(forged["wasi_import_count"], 0);
    let recorded_args = &csn_mock.recorded()[0].args;
    assert!(recorded_args
        .windows(2)
        .any(|w| w == ["--seal-pubkey", "/tmp/custom_frost.pub"]));
    assert!(recorded_args
        .windows(2)
        .any(|w| w == ["--intent-seal", "/tmp/seal.json"]));
    assert!(matches!(
        caisson
            .forge_declassifier_with_pubkey(
                Path::new("/tmp/spec.csn"),
                Path::new("/tmp/out.wasm"),
                Path::new("/tmp/manifest.json"),
                Some(Path::new("/tmp/seal.json")),
                Some(Path::new("-evil.pub")),
                None,
            )
            .await,
        Err(BridgeError::InvalidInput(_))
    ));
}

// ============================================================================
// 7. Proptest Invariants
// ============================================================================

proptest! {
    #[test]
    fn prop_seen_hashes_zblob_roundtrip_sorted_dedup(mut input in prop::collection::vec(any::<u64>(), 0..500)) {
        let zblob = encode_seen_hashes_zblob(&input).expect("encode zblob");
        let decoded = decode_seen_hashes_zblob(&zblob).expect("decode zblob");
        input.sort_unstable();
        input.dedup();
        prop_assert_eq!(decoded, input);
    }

    #[test]
    fn prop_chaos_handle_rejects_any_separator_or_dotdot(prefix in "[a-z]{0,8}", sep in prop_oneof![Just("/"), Just("\\"), Just(".."), Just("\0"), Just(" ")], suffix in "[a-z]{0,8}") {
        let bad = format!("{prefix}{sep}{suffix}");
        prop_assert!(validate_chaos_handle(&bad).is_err());
    }

    #[test]
    fn prop_sanitize_chaos_line_never_passes_dirty_prefix(host in "[a-z]{2,8}\\.[a-z]{2,6}") {
        let dirty = format!("u003e{host}");
        prop_assert!(sanitize_chaos_host_line(&dirty).is_none());
        let wild = format!("*.{host}");
        prop_assert!(sanitize_chaos_host_line(&wild).is_none());
        let cleaned = sanitize_chaos_host_line(&host.to_uppercase());
        prop_assert_eq!(cleaned.as_deref(), Some(host.as_str()));
    }
}
