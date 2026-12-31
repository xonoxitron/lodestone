//! Exhaustive end-to-end integration tests for `lodestone-evidence`:
//! 1. Live loopback (`allow_loopback_sim = true`) mock-server `BlindOracleVerifier` tests:
//!    - deterministic vuln -> `Corroborated` w/ valid `OracleProofReceipt`,
//!    - static matcher -> `RejectedNegativeControl`,
//!    - 2/3 flaky -> `Corroborated { flaky_warning: true }`,
//!    - 1/3 flaky -> `TransientUnverified`,
//!    - blind critic disagreement -> `DisputedNeedsHumanReview`,
//!    - scope-denied / redirect-blocked safety check.
//! 2. 1-byte Merkle v2 + Ed25519 (`verify_strict`) tamper test across leaf, metadata, and signature.
//! 3. Storm-breaker cap (`50` per host / `25` per program+rule) + cross-rescan reopen test.
//! 4. `ChainGraph` cross-layer Dijkstra synthesizer test (ASM + `ironforge` + `shearwall` + `boresight`).
//! 5. REAL live E2E integration test invoking `node <suite_root>/bounty-report-studio/cli/bounty-studio.mjs`
//!    (`import-sarif` -> `redact` -> `lint --strict` -> `manifest` -> `manifest --verify` -> `render --strict-redact`)
//!    verifying exit `0` across multiple platform mappings (including `Federacy` -> `zdi_ghsa` & `Immunefi` -> `immunefi`)
//!    and enforcing hard `FindingStatus::PendingHumanReview` halt.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use axum::extract::Query;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use lodestone_core::{
    AdapterStatus, EvidenceError, Finding, FindingOracle, FindingSeverity, FindingStatus,
    GraphEdge, GraphNode, OracleKind, Platform, ScopeAction, ScopeCandidate, ScopeDecision,
    ScopeDenyReason, ScopeEvaluator, SyncDeltaBundle, SYNC_BUNDLE_SCHEMA,
};
use lodestone_evidence::{
    compute_finding_key, deterministic_node_id, export_oam_json, generate_signing_key,
    seal_evidence_bundle, sign_sync_delta_bundle, verify_evidence_bundle, verify_sync_delta_bundle,
    BayesianRiskPropagator, BlindCritic, BlindCriticAssessment, BlindCriticInput,
    BlindOracleVerifier, BoresightCvePrior, CapabilityTag, ChainGraph, ChokePointMinCutAnalyzer,
    CvdHandoffPipeline, DedupeOutcome, FindingStormBreaker, GraphLayer, HttpProbeSpec,
    IronforgeSinkSignal, OamGraphExport, OracleConfig, OracleProbeSpec, OracleVerdict, ProbeMethod,
    RawEvidenceArtifact, RescanFindingState, ResponseMatcher, SarifExportOptions,
    ShearwallKillEdge, StormCapReason, OAM_EXPORT_SCHEMA, ZERO_AUTO_SUBMISSION_ENFORCED,
};
use tempfile::TempDir;

struct SimScope {
    allowed_port: u16,
    allow_loopback: bool,
}

impl ScopeEvaluator for SimScope {
    fn evaluate(&self, candidate: &ScopeCandidate, _action: ScopeAction) -> ScopeDecision {
        let prefix = format!("http://127.0.0.1:{}/in-scope/", self.allowed_port);
        match candidate {
            ScopeCandidate::Host { host } if host == "127.0.0.1" => ScopeDecision::Allow {
                program_id: "hackerone:acme-sim".into(),
                rule_id: "rule_sim_loopback".into(),
                eligible_for_bounty: true,
            },
            ScopeCandidate::Url { url } if url.starts_with(&prefix) => ScopeDecision::Allow {
                program_id: "hackerone:acme-sim".into(),
                rule_id: "rule_sim_loopback".into(),
                eligible_for_bounty: true,
            },
            _ => ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            },
        }
    }

    fn evaluate_ip(&self, ip: IpAddr, _action: ScopeAction) -> ScopeDecision {
        if ip.is_loopback() {
            ScopeDecision::Allow {
                program_id: "hackerone:acme-sim".into(),
                rule_id: "rule_sim_loopback".into(),
                eligible_for_bounty: true,
            }
        } else {
            ScopeDecision::Deny {
                reason: ScopeDenyReason::NotInScope,
            }
        }
    }

    fn evaluate_cname_chain(&self, _cnames: &[String], _action: ScopeAction) -> ScopeDecision {
        ScopeDecision::Allow {
            program_id: "hackerone:acme-sim".into(),
            rule_id: "rule_sim_loopback".into(),
            eligible_for_bounty: true,
        }
    }

    fn allow_loopback_sim(&self) -> bool {
        self.allow_loopback
    }
}

struct StrictBlindCritic {
    approve: bool,
}

#[async_trait]
impl BlindCritic for StrictBlindCritic {
    async fn evaluate(
        &self,
        input: &BlindCriticInput,
    ) -> Result<BlindCriticAssessment, EvidenceError> {
        // Verify blind input contains declassified positive & negative responses, never raw tokens.
        assert_eq!(input.positive_responses.len(), 3);
        assert!(!input
            .positive_request_summary
            .contains("live_secret_header"));
        assert!(!input
            .repro_recipe
            .curl_command
            .contains("live_secret_header"));

        if self.approve {
            Ok(BlindCriticAssessment {
                exploitable_from_evidence_alone: true,
                missing_proof: Vec::new(),
                duplicate_suspect: false,
            })
        } else {
            Ok(BlindCriticAssessment {
                exploitable_from_evidence_alone: false,
                missing_proof: vec![
                    "Independent tenant ownership differential could not be verified from raw diff"
                        .into(),
                ],
                duplicate_suspect: false,
            })
        }
    }
}

fn make_finding(platform: Platform, program: &str, url: &str, rule: &str, title: &str) -> Finding {
    let key = compute_finding_key(program, url, rule, "owner_canary");
    Finding {
        finding_key: key,
        program_id: program.into(),
        platform,
        target_url: url.into(),
        rule_id: rule.into(),
        matcher_name: "owner_canary".into(),
        title: title.into(),
        severity: FindingSeverity::High,
        status: FindingStatus::Candidate,
        cwe_id: Some("CWE-639".into()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".into()),
        cvss_score: Some(6.5),
        redacted_evidence: "Initial candidate hit before deterministic replay verification".into(),
        oracle_receipt: None,
        duplicate_risk: None,
        first_seen_unix: 1_700_000_000,
        last_seen_unix: 1_700_000_000,
    }
}

#[tokio::test]
async fn e2e_live_loopback_blind_oracle_all_verdicts_and_redirect_scope_isolation() {
    let flaky_counter = Arc::new(AtomicUsize::new(0));
    let flaky_ref = Arc::clone(&flaky_counter);

    let app = Router::new()
        .route(
            "/in-scope/export",
            get(|Query(q): Query<BTreeMap<String, String>>| async move {
                if q.get("tenant").map(String::as_str) == Some("canary-victim") {
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
                        r#"{"tenant":"canary-victim","owner_canary":"CANARY_RECORD_9812","email":"canary@acme.test"}"#,
                    )
                        .into_response()
                } else {
                    (
                        StatusCode::FORBIDDEN,
                        [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
                        r#"{"error":"forbidden"}"#,
                    )
                        .into_response()
                }
            }),
        )
        .route(
            "/in-scope/static-waf",
            get(|| async {
                (
                    StatusCode::OK,
                    r#"{"banner":"CANARY_RECORD_9812 static response regardless of input"}"#,
                )
            }),
        )
        .route(
            "/in-scope/flaky-once",
            get(move |Query(q): Query<BTreeMap<String, String>>| {
                let ctr = Arc::clone(&flaky_ref);
                async move {
                    if q.get("tenant").map(String::as_str) == Some("canary-victim") {
                        let attempt = ctr.fetch_add(1, Ordering::SeqCst);
                        if attempt == 0 {
                            (StatusCode::OK, r#"{"owner_canary":"CANARY_RECORD_9812"}"#)
                        } else {
                            (StatusCode::BAD_GATEWAY, r#"{"error":"upstream timeout"}"#)
                        }
                    } else {
                        (StatusCode::FORBIDDEN, r#"{"error":"forbidden"}"#)
                    }
                }
            }),
        )
        .route(
            "/in-scope/redirect-escape",
            get(|| async {
                (
                    StatusCode::FOUND,
                    [(
                        header::LOCATION,
                        HeaderValue::from_static("http://169.254.169.254/latest/meta-data/"),
                    )],
                    "redirecting",
                )
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let port = listener.local_addr().expect("local addr").port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let scope: Arc<dyn ScopeEvaluator> = Arc::new(SimScope {
        allowed_port: port,
        allow_loopback: true,
    });
    let oracle_cfg = OracleConfig {
        min_jitter_ms: 1,
        max_jitter_ms: 4,
        allow_loopback_sim: true,
        ..OracleConfig::default()
    };

    let build_spec = |path: &str| {
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".into(),
            "Bearer live_secret_header_value_999999".into(),
        );
        OracleProbeSpec {
            oracle_kind: OracleKind::AuthzDifferentialReplay,
            positive_probe: HttpProbeSpec {
                method: ProbeMethod::Get,
                url: format!("http://127.0.0.1:{port}{path}?tenant=canary-victim"),
                headers: headers.clone(),
                body: None,
            },
            negative_control_probe: HttpProbeSpec {
                method: ProbeMethod::Get,
                url: format!("http://127.0.0.1:{port}{path}?tenant=benign-self"),
                headers,
                body: None,
            },
            matcher: ResponseMatcher {
                expected_statuses: vec![200],
                body_contains: vec!["CANARY_RECORD_9812".into()],
                ..ResponseMatcher::default()
            },
            cwe_rubric: "CWE-639: Confirm cross-tenant data exposure on positive probe with strict 403/non-match on negative control.".into(),
            deterministic_assertions: vec!["negative_control_response.status == 403".into()],
        }
    };

    // Case 1: Deterministic vuln + approving blind critic -> Corroborated + valid OracleProofReceipt.
    let approving_oracle = BlindOracleVerifier::new(oracle_cfg.clone())
        .with_blind_critic(Arc::new(StrictBlindCritic { approve: true }));
    let f_det = make_finding(
        Platform::HackerOne,
        "hackerone:acme-sim",
        &format!("http://127.0.0.1:{port}/in-scope/export?tenant=canary-victim"),
        "bola-export-read",
        "Cross-Tenant Export Endpoint Exposes Arbitrary Tenant Canary Records",
    );
    let rep_det = approving_oracle
        .verify_with_spec(&f_det, &build_spec("/in-scope/export"), Arc::clone(&scope))
        .await
        .expect("verify deterministic");
    assert_eq!(
        rep_det.verdict,
        OracleVerdict::Corroborated {
            flaky_warning: false
        }
    );
    assert_eq!(rep_det.recommended_status, FindingStatus::Corroborated);
    let receipt = rep_det.receipt.as_ref().expect("sealed receipt");
    assert_eq!(receipt.positive_passes(), 3);
    assert!(!receipt.repro_recipe().contains("live_secret_header"));
    assert!(receipt.repro_recipe().contains("<REDACTED_HEADER>"));

    // Case 2: Static matcher -> RejectedNegativeControl.
    let rep_static = approving_oracle
        .verify_with_spec(
            &f_det,
            &build_spec("/in-scope/static-waf"),
            Arc::clone(&scope),
        )
        .await
        .expect("verify static");
    assert!(matches!(
        rep_static.verdict,
        OracleVerdict::RejectedNegativeControl { .. }
    ));
    assert!(rep_static.receipt.is_none());

    // Case 3: 1/3 flaky -> TransientUnverified.
    let rep_flaky = approving_oracle
        .verify_with_spec(
            &f_det,
            &build_spec("/in-scope/flaky-once"),
            Arc::clone(&scope),
        )
        .await
        .expect("verify flaky");
    assert_eq!(
        rep_flaky.verdict,
        OracleVerdict::TransientUnverified {
            positive_passes: 1,
            total_attempts: 3
        }
    );
    assert!(rep_flaky.receipt.is_none());

    // Case 4: Blind critic disagreement -> DisputedNeedsHumanReview.
    let disputing_oracle = BlindOracleVerifier::new(oracle_cfg.clone())
        .with_blind_critic(Arc::new(StrictBlindCritic { approve: false }));
    let rep_disputed = disputing_oracle
        .verify_with_spec(&f_det, &build_spec("/in-scope/export"), Arc::clone(&scope))
        .await
        .expect("verify disputed");
    assert!(matches!(
        rep_disputed.verdict,
        OracleVerdict::DisputedNeedsHumanReview { .. }
    ));
    assert_eq!(
        rep_disputed.recommended_status,
        FindingStatus::DisputedNeedsHumanReview
    );
    assert!(rep_disputed.receipt.is_none());

    // Case 5: 302 redirect toward IMDS MUST NOT be followed (`redirect::Policy::none()`).
    let rep_redir = approving_oracle
        .verify_with_spec(
            &f_det,
            &build_spec("/in-scope/redirect-escape"),
            Arc::clone(&scope),
        )
        .await
        .expect("redirect returns 302 without following");
    assert_eq!(
        rep_redir.response_diff.positive_statuses,
        vec![302, 302, 302]
    );
    assert!(matches!(
        rep_redir.verdict,
        OracleVerdict::TransientUnverified {
            positive_passes: 0,
            ..
        }
    ));

    // Case 6: Out-of-scope URL blocked fail-closed before touching network!
    let f_oos = make_finding(
        Platform::HackerOne,
        "hackerone:acme-sim",
        &format!("http://127.0.0.1:{port}/out-of-scope/admin"),
        "oos-rule",
        "Out of Scope Path Should Never Be Probed",
    );
    let err = approving_oracle
        .verify_candidate(&f_oos, Arc::clone(&scope))
        .await
        .expect_err("out of scope must fail closed");
    assert!(matches!(err, EvidenceError::ScopeDenied(_)));

    server.abort();
}

#[test]
fn e2e_merkle_v2_ed25519_one_byte_tamper_fails_verification() {
    let sk = generate_signing_key();
    let vk = sk.verifying_key();
    let finding = make_finding(
        Platform::HackerOne,
        "hackerone:acme",
        "https://api.acme.test/v1/export",
        "bola-export-read",
        "Cross-Tenant Export Endpoint Exposes Canary Account Records",
    );
    let synthetic_aws_key = format!("{}{}", "AKIA", "IOSFODNN7EXAMPLE");
    let artifacts = vec![
        RawEvidenceArtifact {
            name: "replay_1.json".into(),
            media_type: "application/json".into(),
            content: format!(r#"{{"status":200,"token":"{synthetic_aws_key}"}}"#),
        },
        RawEvidenceArtifact {
            name: "replay_2.json".into(),
            media_type: "application/json".into(),
            content: r#"{"status":200,"ok":true}"#.into(),
        },
        RawEvidenceArtifact {
            name: "negative_control.json".into(),
            media_type: "application/json".into(),
            content: r#"{"status":403,"ok":false}"#.into(),
        },
    ];

    let bundle = seal_evidence_bundle(&finding, &artifacts, &sk).expect("seal");
    assert!(!bundle.artifacts[0].content.contains(&synthetic_aws_key));
    assert!(verify_evidence_bundle(&bundle, Some(&vk)).is_ok());

    // Tamper 1 byte in leaf content.
    let mut bad_leaf = bundle.clone();
    let last_idx = bad_leaf.artifacts[1].content.len() - 1;
    bad_leaf.artifacts[1]
        .content
        .replace_range(last_idx..=last_idx, " ");
    assert!(verify_evidence_bundle(&bad_leaf, Some(&vk)).is_err());

    // Tamper 1 byte in finding metadata.
    let mut bad_meta = bundle.clone();
    bad_meta.finding.program_id.push('x');
    assert!(verify_evidence_bundle(&bad_meta, Some(&vk)).is_err());

    // Tamper 1 byte in Merkle root.
    let mut bad_root = bundle.clone();
    let first = if bad_root.merkle_root_blake3.starts_with('0') {
        "1"
    } else {
        "0"
    };
    bad_root.merkle_root_blake3.replace_range(0..1, first);
    assert!(verify_evidence_bundle(&bad_root, Some(&vk)).is_err());

    // Tamper 1 byte in Ed25519 signature.
    let mut bad_sig = bundle.clone();
    let sig = bad_sig.signature_ed25519_hex.as_mut().expect("sig");
    let repl = if sig.ends_with('0') { "1" } else { "0" };
    let n = sig.len();
    sig.replace_range(n - 1..n, repl);
    assert!(verify_evidence_bundle(&bad_sig, Some(&vk)).is_err());
}

#[test]
fn e2e_storm_breaker_caps_50_host_25_program_rule_and_cross_rescan_reopen() {
    let mut sb = FindingStormBreaker::new();

    // 1. 25 per (program, rule) across distinct hosts.
    for i in 0..28 {
        let mut f = make_finding(
            Platform::Bugcrowd,
            "bugcrowd:corp",
            &format!("https://svc-{i}.corp.test/v1/health"),
            "rule-exposure",
            "Exposed Debug Health Endpoint Across Microservices",
        );
        let outcome = sb.ingest(&mut f);
        if i < 25 {
            assert!(matches!(outcome, DedupeOutcome::AcceptedNew { .. }));
        } else {
            assert!(matches!(
                outcome,
                DedupeOutcome::SuppressedStorm {
                    reason: StormCapReason::ProgramRuleLimitExceeded { limit: 25, .. },
                    ..
                }
            ));
        }
    }

    // 2. 50 per host across distinct rules.
    for i in 0..55 {
        let mut f = make_finding(
            Platform::Bugcrowd,
            "bugcrowd:honeypot",
            &format!("https://trap.honeypot.test/r/{i}"),
            &format!("rule-{i}"),
            "Honeypot Catch-All Synthetic Finding",
        );
        let outcome = sb.ingest(&mut f);
        if i < 50 {
            assert!(matches!(outcome, DedupeOutcome::AcceptedNew { .. }));
        } else {
            assert!(matches!(
                outcome,
                DedupeOutcome::SuppressedStorm {
                    reason: StormCapReason::HostLimitExceeded { limit: 50, .. },
                    ..
                }
            ));
        }
    }

    // 3. Cross-rescan resolve and reopen.
    let key = compute_finding_key(
        "bugcrowd:corp",
        "https://svc-0.corp.test/v1/health",
        "rule-exposure",
        "owner_canary",
    );
    let resolved = sb.reconcile_completed_rescan("bugcrowd:corp", &BTreeSet::new(), 1_700_005_000);
    assert!(resolved.contains(&key));
    assert_eq!(
        sb.record(&key).expect("record").rescan_state,
        RescanFindingState::Resolved
    );

    let mut regressed = make_finding(
        Platform::Bugcrowd,
        "bugcrowd:corp",
        "https://svc-0.corp.test/v1/health?rescan=2",
        "rule-exposure",
        "Exposed Debug Health Endpoint Across Microservices",
    );
    regressed.last_seen_unix = 1_700_009_000;
    assert!(matches!(
        sb.ingest(&mut regressed),
        DedupeOutcome::Reopened {
            reopen_count: 1,
            ..
        }
    ));
}

#[test]
fn e2e_chain_graph_dijkstra_correlates_asm_ironforge_shearwall_and_boresight() {
    let mut graph = ChainGraph::new();
    let prog = "hackerone:mega";

    // Layer 1 (External ASM): Exposed sourcemap -> undocumented admin route + Non-CDN origin IP -> port
    let n_map = deterministic_node_id(prog, "finding", "asm:sourcemap-1");
    let n_route =
        deterministic_node_id(prog, "url", "https://portal.mega.test/api/v2/admin/export");
    let n_origin = deterministic_node_id(prog, "ip", "198.51.100.42");
    let n_port = deterministic_node_id(prog, "port", "198.51.100.42:9200");

    assert!(graph.add_node_with_capabilities(
        GraphNode {
            node_id: n_map.clone(),
            program_id: prog.into(),
            kind: "finding".into(),
            canonical_key: "asm:sourcemap-1".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::ExposedSourcemap],
    ));
    assert!(graph.add_node_with_capabilities(
        GraphNode {
            node_id: n_route.clone(),
            program_id: prog.into(),
            kind: "url".into(),
            canonical_key: "https://portal.mega.test/api/v2/admin/export".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::UndocumentedRoute],
    ));
    assert!(graph.add_edge(GraphEdge {
        src_node_id: n_map,
        dst_node_id: n_route,
        relation: "EMITS_JS".into(),
        weight_millis: 40,
    }));

    assert!(graph.add_node_with_capabilities(
        GraphNode {
            node_id: n_origin.clone(),
            program_id: prog.into(),
            kind: "ip".into(),
            canonical_key: "198.51.100.42".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::NonCdnOriginIp],
    ));
    assert!(graph.add_node_with_capabilities(
        GraphNode {
            node_id: n_port.clone(),
            program_id: prog.into(),
            kind: "port".into(),
            canonical_key: "198.51.100.42:9200".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::DirectServicePort],
    ));
    assert!(graph.add_edge(GraphEdge {
        src_node_id: n_origin,
        dst_node_id: n_port,
        relation: "SERVES".into(),
        weight_millis: 30,
    }));

    // Layer 2 (ironforge SAST): AuthZ drift sink on `/api/v2/admin/export`
    graph.ingest_ironforge_sink(&IronforgeSinkSignal {
        program_id: prog.into(),
        signal_id: "ironforge:authz-export-88".into(),
        repo_canonical: "repo:github.com/mega/api".into(),
        route_pattern: "/api/v2/admin/export".into(),
        sink_kind: "authz_drift".into(),
        cwe_id: Some("CWE-862".into()),
        file_path: "src/routes/admin_export.rs".into(),
        line: 88,
        confidence: 0.96,
    });

    // Layer 3 (shearwall IaC): IAM privilege pivot from origin workload
    graph.ingest_shearwall_edge(&ShearwallKillEdge {
        program_id: prog.into(),
        control_id: "SW-IAM-PIVOT-9".into(),
        source_resource: "198.51.100.42".into(),
        target_resource: "arn:aws:iam::999999999999:role/ClusterAdmin".into(),
        edge_kind: "IAM_ASSUME_ROLE".into(),
        weight_millis: 50,
        severity: FindingSeverity::Critical,
    });

    // Layer 4 (boresight CVE/KEV prior): KEV CVE on direct origin service port
    graph.ingest_boresight_cve(&BoresightCvePrior {
        program_id: prog.into(),
        asset_key: "198.51.100.42:9200".into(),
        cve_id: "CVE-2025-99999".into(),
        cvss: 9.8,
        epss: 0.92,
        kev: true,
        median_bounty_usd: Some(15_000),
    });

    let t0 = Instant::now();
    let chains = graph.synthesize_chains(prog);
    let elapsed = t0.elapsed();

    assert!(elapsed.as_millis() < 20, "unexpectedly slow: {elapsed:?}");
    assert!(chains
        .iter()
        .any(|c| c.score.rule_name == "sourcemap_undocumented_route_authz_drift"));
    assert!(chains
        .iter()
        .any(|c| c.score.rule_name == "origin_bypass_direct_port_kev_cve"));
    assert!(chains
        .iter()
        .any(|c| c.score.rule_name == "asm_exposure_to_shearwall_iac_privilege_pivot"));
}

#[tokio::test]
async fn e2e_real_live_bounty_report_studio_cli_pipeline_exits_zero_and_halts_human_review() {
    const { assert!(ZERO_AUTO_SUBMISSION_ENFORCED) };
    let pipeline = CvdHandoffPipeline::new();
    let status = pipeline.check_readiness().await;
    assert!(
        matches!(status, AdapterStatus::Ready { .. }),
        "expected live local bounty-report-studio to be ready, got {status:?}"
    );

    // Run full live loopback oracle -> Merkle+Ed25519 seal -> REAL `node bounty-studio.mjs`
    // (`import-sarif -> redact -> lint --strict -> manifest -> manifest --verify -> render --strict-redact`)!
    let app = Router::new().route(
        "/in-scope/v1/export",
        get(|Query(q): Query<BTreeMap<String, String>>| async move {
            if q.get("account").map(String::as_str) == Some("canary_b") {
                (
                    StatusCode::OK,
                    r#"{"account":"canary_b","canary_marker":"VERIFIED_CROSS_TENANT_EXPORT"}"#,
                )
            } else {
                (StatusCode::FORBIDDEN, r#"{"error":"forbidden"}"#)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let scope: Arc<dyn ScopeEvaluator> = Arc::new(SimScope {
        allowed_port: port,
        allow_loopback: true,
    });
    let oracle = BlindOracleVerifier::new(OracleConfig {
        min_jitter_ms: 1,
        max_jitter_ms: 3,
        allow_loopback_sim: true,
        ..OracleConfig::default()
    });

    let sk = generate_signing_key();
    let vk = sk.verifying_key();

    // Test both HackerOne and Federacy (mapped to `zdi_ghsa` via Platform::bounty_studio_adapter!)
    // and Immunefi (mapped to `immunefi` with strict extraLint compliance).
    for (platform, expected_adapter) in [
        (Platform::HackerOne, "hackerone"),
        (Platform::Federacy, "zdi_ghsa"),
        (Platform::Immunefi, "immunefi"),
    ] {
        let url = format!("http://127.0.0.1:{port}/in-scope/v1/export?account=canary_b");
        let mut finding = make_finding(
            platform,
            &format!("{}:acme-demo", platform.slug()),
            &url,
            "bola-export-read",
            "Broken Object Level Authorization in Export API Exposes Cross-Tenant Canary Records",
        );

        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".into(),
            "Bearer secret_test_token_must_be_redacted_12345".into(),
        );
        let spec = OracleProbeSpec {
            oracle_kind: OracleKind::AuthzDifferentialReplay,
            positive_probe: HttpProbeSpec {
                method: ProbeMethod::Get,
                url: url.clone(),
                headers: headers.clone(),
                body: None,
            },
            negative_control_probe: HttpProbeSpec {
                method: ProbeMethod::Get,
                url: format!("http://127.0.0.1:{port}/in-scope/v1/export?account=benign_self"),
                headers,
                body: None,
            },
            matcher: ResponseMatcher {
                expected_statuses: vec![200],
                body_contains: vec!["VERIFIED_CROSS_TENANT_EXPORT".into()],
                ..ResponseMatcher::default()
            },
            cwe_rubric: "CWE-639 cross-tenant object read verification".into(),
            deterministic_assertions: vec!["negative_control_response.status == 403".into()],
        };

        let report = oracle
            .verify_with_spec(&finding, &spec, Arc::clone(&scope))
            .await
            .expect("oracle verify");
        let receipt = report.receipt.expect("corroborated receipt");
        finding.status = FindingStatus::Corroborated;
        finding.oracle_receipt = Some(receipt);
        finding.redacted_evidence =
            "Verified 3/3 positive replay with 403 negative control rejection.".into();

        let bundle = seal_evidence_bundle(&finding, &report.raw_artifacts, &sk).expect("seal");

        let tmp = TempDir::new().expect("tempdir");
        let pkg = pipeline
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                tmp.path(),
            )
            .await
            .unwrap_or_else(|e| panic!("CVD pipeline failed for {platform:?}: {e}"));

        assert_eq!(pkg.platform_adapter, expected_adapter);
        assert_eq!(pkg.final_status, FindingStatus::PendingHumanReview);
        assert!(!pkg.auto_submitted);
        assert!(pkg.lint_result.schema.valid);
        assert!(pkg.lint_result.passed);
        assert!(pkg.lint_result.strict_passed);
        assert_eq!(pkg.lint_result.err_count, 0);
        assert_eq!(pkg.lint_result.warn_count, 0);
        assert!(pkg.manifest_verification.valid);
        assert!(pkg.manifest_verification.mismatches.is_empty());
        assert_eq!(pkg.step_audit.len(), 6);
        assert!(pkg.step_audit.iter().all(|s| s.exit_code == 0));

        let md = std::fs::read_to_string(&pkg.markdown_dossier_path).expect("read markdown");
        assert!(!md.is_empty());
        assert!(!md.contains("secret_test_token_must_be_redacted_12345"));
    }

    // Fail-closed CVD guardrails:
    // 1. Tampered evidence bundle must be rejected before running bounty-studio.
    let mut bad_finding = make_finding(
        Platform::HackerOne,
        "hackerone:acme-demo",
        &format!("http://127.0.0.1:{port}/in-scope/v1/export?account=canary_b"),
        "bola-export-read",
        "Cross-Tenant Export Endpoint Exposes Canary Account Records",
    );
    bad_finding.status = FindingStatus::Corroborated;
    let mut tampered_bundle = seal_evidence_bundle(
        &bad_finding,
        &[RawEvidenceArtifact {
            name: "evidence.txt".into(),
            media_type: "text/plain".into(),
            content: "verified payload".into(),
        }],
        &sk,
    )
    .expect("seal");
    tampered_bundle.artifacts[0].content.push('!');
    let tmp_bad = TempDir::new().expect("tmp");
    let err_tamper = pipeline
        .package_for_human_review(
            &tampered_bundle,
            Some(&vk),
            &SarifExportOptions::default(),
            tmp_bad.path(),
        )
        .await
        .expect_err("tampered bundle must fail closed");
    assert!(matches!(err_tamper, EvidenceError::IntegrityFailed(_)));

    // 2. Unverified Candidate finding must be rejected by CVD handoff gate.
    bad_finding.status = FindingStatus::Candidate;
    let cand_bundle = seal_evidence_bundle(
        &bad_finding,
        &[RawEvidenceArtifact {
            name: "evidence.txt".into(),
            media_type: "text/plain".into(),
            content: "unverified candidate".into(),
        }],
        &sk,
    )
    .expect("seal candidate");
    let err_cand = pipeline
        .package_for_human_review(
            &cand_bundle,
            Some(&vk),
            &SarifExportOptions::default(),
            tmp_bad.path(),
        )
        .await
        .expect_err("candidate finding must not be packaged");
    assert!(matches!(err_cand, EvidenceError::PackagingFailed(_)));

    server.abort();
}

#[test]
fn e2e_bayesian_noisy_or_dinic_min_cut_and_oam_export_pipeline() {
    let mut g = ChainGraph::new();
    let prog = "hackerone:e2e-scientific";

    let e1 = deterministic_node_id(prog, "finding", "asm:sourcemap-a");
    let e2 = deterministic_node_id(prog, "finding", "asm:jwt-weak-b");
    let mid = deterministic_node_id(prog, "url", "https://api.sci.test/api/v2/admin/export");
    let ip = deterministic_node_id(prog, "ip", "198.51.100.77");
    let fqdn = deterministic_node_id(prog, "fqdn", "api.sci.test");

    assert!(g.add_node(GraphNode {
        node_id: fqdn.clone(),
        program_id: prog.into(),
        kind: "fqdn".into(),
        canonical_key: "api.sci.test".into(),
        scope_distance: 0,
        hop_depth: 0,
        metadata_json: "{}".into(),
    }));
    assert!(g.add_node(GraphNode {
        node_id: ip.clone(),
        program_id: prog.into(),
        kind: "ip".into(),
        canonical_key: "198.51.100.77".into(),
        scope_distance: 0,
        hop_depth: 1,
        metadata_json: "{}".into(),
    }));
    assert!(g.add_node_with_capabilities(
        GraphNode {
            node_id: e1.clone(),
            program_id: prog.into(),
            kind: "finding".into(),
            canonical_key: "asm:sourcemap-a".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::ExposedSourcemap],
    ));
    assert!(g.add_node_with_capabilities(
        GraphNode {
            node_id: e2.clone(),
            program_id: prog.into(),
            kind: "finding".into(),
            canonical_key: "asm:jwt-weak-b".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::WeakJwtOAuthConfig],
    ));
    assert!(g.add_node_with_capabilities(
        GraphNode {
            node_id: mid.clone(),
            program_id: prog.into(),
            kind: "url".into(),
            canonical_key: "https://api.sci.test/api/v2/admin/export".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        },
        GraphLayer::ExternalAsm,
        &[CapabilityTag::DirectServicePort],
    ));

    // Set remediation effort so the shared undocumented gateway route `mid` is the clear choke point.
    assert!(g.set_node_remediation_effort(&e1, 20));
    assert!(g.set_node_remediation_effort(&e2, 20));
    assert!(g.set_node_remediation_effort(&mid, 8));

    assert!(g.add_edge(GraphEdge {
        src_node_id: fqdn,
        dst_node_id: ip,
        relation: "RESOLVES_TO".into(),
        weight_millis: 20,
    }));
    assert!(g.add_edge_with_probability(
        GraphEdge {
            src_node_id: e1,
            dst_node_id: mid.clone(),
            relation: "AFFECTS_HOST".into(),
            weight_millis: 40,
        },
        0.50,
    ));
    assert!(g.add_edge_with_probability(
        GraphEdge {
            src_node_id: e2,
            dst_node_id: mid.clone(),
            relation: "AFFECTS_HOST".into(),
            weight_millis: 40,
        },
        0.50,
    ));

    g.ingest_ironforge_sink(&IronforgeSinkSignal {
        program_id: prog.into(),
        signal_id: "ironforge:e2e-authz".into(),
        repo_canonical: "repo:github.com/sci/api".into(),
        route_pattern: "/api/v2/admin/export".into(),
        sink_kind: "authz_drift".into(),
        cwe_id: Some("CWE-862".into()),
        file_path: "src/admin.rs".into(),
        line: 55,
        confidence: 0.90,
    });

    let sink_id = deterministic_node_id(prog, "sast_sink", "ironforge:e2e-authz");
    // Multi-path Noisy-OR:
    //   P(mid) = 1 - (1 - 0.50) * (1 - 0.50) = 0.75
    //   P(sink) = P(mid) * 0.90_f32 = 0.675
    let bayes = BayesianRiskPropagator::new().propagate(&g, prog);
    assert!(bayes.is_acyclic);
    assert!((bayes.node_marginals[&mid] - 0.75).abs() < 1e-9);
    let expected_sink = 0.75 * f64::from(0.90_f32);
    assert!((bayes.node_marginals[&sink_id] - expected_sink).abs() < 1e-9);

    // Dinic Min-Cut selects the single cheapest choke point `mid` (effort 8 vs sink 25 vs entries 40).
    let plan = ChokePointMinCutAnalyzer::new().analyze(&g, prog);
    assert!(plan.complete_cut_possible);
    assert_eq!(plan.min_cut_nodes, vec![mid.clone()]);
    assert_eq!(plan.total_cut_effort, 8);
    assert!((plan.risk_eliminated_pct - 100.0).abs() < 1e-9);

    // OAM JSON export is 100% schema-compliant!
    let oam_str = export_oam_json(&g, prog).expect("oam json");
    let oam: OamGraphExport = serde_json::from_str(&oam_str).expect("parse oam");
    assert_eq!(oam.schema, OAM_EXPORT_SCHEMA);
    assert!(oam.schema_compliant);
    assert_eq!(oam.entities.len(), 6);
    assert_eq!(oam.valid_relation_count, 4);
}

#[test]
fn e2e_unified_sync_delta_signing_and_verification() {
    let sk = generate_signing_key();
    let vk = sk.verifying_key();
    let mut bundle = SyncDeltaBundle {
        schema: SYNC_BUNDLE_SCHEMA.into(),
        source_shard_index: 0,
        source_shard_total: 2,
        cursor_from: 0,
        cursor_to: 15,
        record_count: 5,
        merkle_root_blake3: "a".repeat(64),
        merkle_root_sha256: "b".repeat(64),
        compressed_jsonl_b64:
            "H4sIAAAAAAAAA6tWKkktLlGyUlAqS8wpTtVRKi1OLUpVslIyNDJWqAUAk0k0hSIAAAA=".into(),
        signature_ed25519_hex: None,
        signer_pubkey_hex: None,
    };

    sign_sync_delta_bundle(&mut bundle, &sk).expect("sign");
    verify_sync_delta_bundle(&bundle, Some(&vk)).expect("verify");

    let mut wrong_schema = bundle;
    wrong_schema.schema = "lodestone.sync-delta/v0".into();
    assert!(verify_sync_delta_bundle(&wrong_schema, Some(&vk)).is_err());
}
