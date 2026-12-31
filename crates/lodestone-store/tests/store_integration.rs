//! Comprehensive integration, WAL concurrency, dead-letter, scope-revocation, and
//! 2-shard signed Merkle CRDT sync tests for `lodestone-store`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io::Write;
use std::time::Duration;

use ed25519_dalek::{Signer, SigningKey};
use flate2::write::GzEncoder;
use flate2::Compression;
use lodestone_core::{
    blake3_hex, blake3_prefix_u64, merkle_root_v2_blake3, merkle_root_v2_sha256, now_unix_secs,
    to_jcs_bytes, to_jcs_string, AssetKind, DeltaEvent, DeltaEventKind, DuplicateRiskScore,
    Finding, FindingSeverity, FindingStatus, GraphEdge, GraphNode, Hypothesis, HypothesisState,
    OracleKind, OracleProofReceipt, PayoutTable, Platform, PodProfile, ProgramPolicy,
    ProgramRecord, ReplayTripletProof, ScopeRule, ShardConfig, Stage, StateStore, StoreError,
    SyncDeltaBundle, WorkUnit, WorkUnitStatus, SYNC_BUNDLE_SCHEMA, SYNC_DELTA_SIG_DOMAIN,
    SYNC_DELTA_SIG_DOMAIN_STR,
};
use lodestone_store::{
    decode_seen_hashes_zblob, encode_seen_hashes_zblob, ArtifactSnapshot, AssetRecord,
    AssetSnapshot, AuditLogEntry, BanditShardContribution, BanditShardDelta, CalibrationSample,
    ChaosProgramState, DeltaBundleExporter, DeltaBundleImporter, HypothesisEdge,
    JepaCheckpointRecord, LatentPrototype, LodestoneStore, StackCwePrior, StageWatermark,
    StoreConfig, SyncDeltaRecord, WalCheckpointMode, MAX_QUERY_LIMIT,
};
use rusqlite::Connection;
use tempfile::TempDir;

fn sample_rule(id: &str, raw: &str, kind: AssetKind, canonical: &str, is_excl: bool) -> ScopeRule {
    ScopeRule {
        rule_id: id.to_owned(),
        raw_identifier: raw.to_owned(),
        kind,
        canonical: canonical.to_owned(),
        is_exclusion: is_excl,
        eligible_for_bounty: !is_excl,
        eligible_for_submission: !is_excl,
        max_severity: None,
        instruction: None,
    }
}

fn sample_program(
    program_id: &str,
    includes: Vec<ScopeRule>,
    excludes: Vec<ScopeRule>,
    fetched_at: i64,
) -> ProgramRecord {
    ProgramRecord {
        program_id: program_id.to_owned(),
        platform: Platform::HackerOne,
        name: "Acme Corp".to_owned(),
        url: "https://hackerone.com/acme".to_owned(),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy::default(),
        payout_table: PayoutTable {
            low: Some((100, 500)),
            medium: Some((500, 2000)),
            high: Some((2000, 7500)),
            critical: Some((7500, 25000)),
        },
        includes,
        excludes,
        scope_blake3: blake3_hex(format!("scope:{program_id}:{fetched_at}").as_bytes()),
        policy_blake3: blake3_hex(b"policy:default"),
        fetched_at_unix: fetched_at,
    }
}

fn sample_work_unit(
    work_id: &str,
    program_id: &str,
    asset_id: &str,
    priority: f64,
    now: i64,
) -> WorkUnit {
    WorkUnit {
        work_id: work_id.to_owned(),
        program_id: program_id.to_owned(),
        asset_id: asset_id.to_owned(),
        stage: Stage::HttpTlsFingerprint,
        priority_score: priority,
        status: WorkUnitStatus::Queued,
        attempt_count: 0,
        max_attempts: 3,
        leased_by: None,
        lease_expires_at: None,
        resume_at_unix: None,
        checkpoint_json: None,
        created_at_unix: now,
        updated_at_unix: now,
    }
}

fn sample_finding(
    key: &str,
    program_id: &str,
    url: &str,
    severity: FindingSeverity,
    status: FindingStatus,
    seen: i64,
    with_receipt: bool,
) -> Finding {
    let receipt = if with_receipt {
        Some(
            OracleProofReceipt::from_verified_triplet(
                OracleKind::HttpDifferentialReplay,
                &ReplayTripletProof {
                    positive_passes: 3,
                    total_positive_attempts: 3,
                    negative_control_rejected: true,
                    scope_allowed: true,
                    evidence_sha256: "a".repeat(64),
                    transcript_blake3: "b".repeat(64),
                    repro_recipe: format!("curl -sS {url}"),
                },
            )
            .expect("valid receipt"),
        )
    } else {
        None
    };

    Finding {
        finding_key: key.to_owned(),
        program_id: program_id.to_owned(),
        platform: Platform::HackerOne,
        target_url: url.to_owned(),
        rule_id: "bola-owner-leak".to_owned(),
        matcher_name: "canary-hit".to_owned(),
        title: "Cross-tenant object disclosure".to_owned(),
        severity,
        status,
        cwe_id: Some("CWE-639".to_owned()),
        cve_id: None,
        cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".to_owned()),
        cvss_score: Some(6.5),
        redacted_evidence: format!("redacted diff for {key}"),
        oracle_receipt: receipt,
        duplicate_risk: None,
        first_seen_unix: seen,
        last_seen_unix: seen,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wal_stress_16_producers_zero_sqlite_busy() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = StoreConfig::new(dir.path().join("stress.db"), PodProfile::Performance8Gb)
        .with_batch_max_ops(32)
        .with_batch_flush_interval(Duration::from_millis(25));
    let store = LodestoneStore::open(cfg).expect("open store");
    assert_eq!(store.metrics().read_pool_size, 4);

    let program = sample_program(
        "hackerone:stress",
        vec![sample_rule(
            "r1",
            "*.stress.test",
            AssetKind::WildcardDomain {
                base_domain: "stress.test".into(),
                include_apex: true,
            },
            "*.stress.test",
            false,
        )],
        vec![],
        1_700_000_000,
    );
    store
        .upsert_program_snapshot(program, vec![])
        .await
        .expect("seed program");

    const PRODUCERS: usize = 16;
    const OPS_PER_PRODUCER: usize = 12;

    let mut handles = Vec::with_capacity(PRODUCERS);
    for p in 0..PRODUCERS {
        let s = store.clone();
        handles.push(tokio::spawn(async move {
            let now = now_unix_secs();
            for i in 0..OPS_PER_PRODUCER {
                let wid = format!("wu_p{p}_i{i}");
                let host = format!("sub-{p}-{i}.stress.test");
                let wu =
                    sample_work_unit(&wid, "hackerone:stress", &host, (p * 100 + i) as f64, now);
                s.enqueue_work_unit(wu).await?;

                if let Some(leased) = s.lease_next_work_unit(&format!("worker-{p}"), 60).await? {
                    s.renew_work_lease(
                        &leased.work_id,
                        &format!("worker-{p}"),
                        60,
                        Some(format!("{{\"step\":{i}}}")),
                    )
                    .await?;
                    s.complete_work_unit(&leased.work_id, Some("{\"done\":true}".into()))
                        .await?;
                }

                // Unique finding + intentional duplicate collision across producers.
                let uniq_key = format!("fk_p{p}_i{i}");
                let inserted = s
                    .insert_finding_dedupe(sample_finding(
                        &uniq_key,
                        "hackerone:stress",
                        &format!("https://{host}/api"),
                        FindingSeverity::Medium,
                        FindingStatus::Candidate,
                        now,
                        false,
                    ))
                    .await?;
                assert!(inserted);

                let _ = s
                    .insert_finding_dedupe(sample_finding(
                        "fk_shared_hotspot",
                        "hackerone:stress",
                        "https://shared.stress.test/api",
                        FindingSeverity::High,
                        FindingStatus::Corroborated,
                        now + i as i64,
                        true,
                    ))
                    .await?;

                let hyp = Hypothesis::new(
                    "hackerone:stress",
                    format!("https://{host}/v1"),
                    "CWE-639",
                    0.35,
                    8,
                );
                s.upsert_hypothesis(hyp).await?;

                // Batched telemetry, watermarks, snapshots, bandit deltas, audit log.
                s.enqueue_stage_watermark(StageWatermark {
                    program_id: "hackerone:stress".into(),
                    asset_id: host.clone(),
                    stage: Stage::HttpTlsFingerprint,
                    content_blake3: blake3_hex(host.as_bytes()),
                    last_completed_at: now,
                    metadata_json: "{}".into(),
                    updated_at: now,
                })
                .await?;
                s.enqueue_calibration_sample(CalibrationSample {
                    sample_id: format!("cal_p{p}_i{i}"),
                    decision_id: format!("dec_p{p}_i{i}"),
                    tier_used: 1,
                    task: "next_stage".into(),
                    predicted_prob: 0.72,
                    baseline_prob: 0.50,
                    observed_outcome: Some(i % 2 == 0),
                    ttfvb_secs: Some(12.5),
                    pod_secs_saved: 3.0,
                    recorded_at: now,
                    updated_at: now,
                })
                .await?;
                s.enqueue_bandit_update(BanditShardDelta {
                    bandit_key: "hackerone:stress:s7".into(),
                    alpha_delta: 1.0,
                    beta_delta: 0.5,
                    pulls_delta: 1,
                    reward_delta: 10.0,
                    lints_a_delta: vec![1.0, 2.0, 3.0, 4.0],
                    lints_b_delta: vec![0.25, 0.75],
                    updated_at: now,
                })
                .await?;
                s.enqueue_audit_log(AuditLogEntry {
                    audit_id: format!("aud_p{p}_i{i}"),
                    event_type: "stress_step".into(),
                    program_id: Some("hackerone:stress".into()),
                    actor: format!("producer-{p}"),
                    summary: "step ok".into(),
                    detail_json: "{}".into(),
                    recorded_at: now,
                })
                .await?;

                // Concurrent reads via spawn_blocking read pool while all 16 producers write.
                if i % 3 == 0 {
                    let _ = s.list_programs().await?;
                    let _ = s.list_findings(Some("hackerone:stress"), None, 50).await?;
                    let _ = s.get_bandit_state("hackerone:stress:s7").await?;
                }
            }
            Ok::<(), StoreError>(())
        }));
    }

    // Trigger a passive WAL checkpoint mid-flight while producers are active.
    let cp_stats = store
        .checkpoint_passive()
        .await
        .expect("mid-flight checkpoint");
    assert_eq!(cp_stats.mode, WalCheckpointMode::Passive);

    for handle in handles {
        handle
            .await
            .expect("producer task must not panic")
            .expect("producer task must have zero SQLite errors");
    }

    let _ = store.flush_batched().await.expect("final flush");
    let metrics = store.metrics();
    assert_eq!(
        metrics.sqlite_busy_errors, 0,
        "16-producer WAL stress test MUST have 0 SQLITE_BUSY errors"
    );
    assert!(metrics.immediate_writes >= (PRODUCERS * OPS_PER_PRODUCER) as u64);
    assert!(metrics.batch_flushes >= 1);

    let total_expected = (PRODUCERS * OPS_PER_PRODUCER) as u64;
    let bandit = store
        .get_bandit_state("hackerone:stress:s7")
        .await
        .expect("read bandit")
        .expect("bandit exists");
    assert_eq!(bandit.pulls, total_expected);
    assert!((bandit.alpha - total_expected as f64).abs() < 1e-9);
    assert!((bandit.beta - (total_expected as f64 * 0.5)).abs() < 1e-9);
    assert!((bandit.lints_a[0] - total_expected as f64).abs() < 1e-9);
    assert!((bandit.lints_b[1] - (total_expected as f64 * 0.75)).abs() < 1e-9);

    let findings = store
        .list_findings(Some("hackerone:stress"), None, 500)
        .await
        .expect("list findings");
    // 16 * 12 unique findings + 1 deduplicated shared hotspot = 193.
    assert_eq!(findings.len(), (PRODUCERS * OPS_PER_PRODUCER) + 1);

    store.shutdown().await.expect("graceful shutdown");
}

#[tokio::test]
async fn crash_lease_recovery_preserves_checkpoint_and_rejects_stale_worker() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("lease.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open store");
    assert_eq!(store.metrics().read_pool_size, 2);

    let wu = sample_work_unit("wu_crash_1", "hackerone:acme", "api.acme.test", 99.5, 1_000);
    store.enqueue_work_unit(wu).await.expect("enqueue");

    // Worker 1 leases at t=1000 for 60s (expires at 1060).
    let leased1 = store
        .lease_next_work_unit_at("worker-1", 60, 1_000)
        .await
        .expect("lease 1")
        .expect("got unit");
    assert_eq!(leased1.work_id, "wu_crash_1");
    assert_eq!(leased1.attempt_count, 1);
    assert_eq!(leased1.status, WorkUnitStatus::Leased);
    assert_eq!(leased1.lease_expires_at, Some(1_060));

    // Worker 1 heartbeats with checkpoint at t=1020 (new expiry 1080).
    store
        .renew_work_lease_at(
            "wu_crash_1",
            "worker-1",
            60,
            Some(r#"{"nuclei_resume_idx":42}"#.into()),
            1_020,
        )
        .await
        .expect("renew 1");

    // Before expiry (t=1050), Worker 2 must NOT double-lease the work unit.
    let no_double = store
        .lease_next_work_unit_at("worker-2", 60, 1_050)
        .await
        .expect("attempt before expiry");
    assert!(no_double.is_none());

    // Simulate Worker 1 crash: at t=1081 (> 1080), Worker 2 recovers it with checkpoint intact!
    let recovered = store
        .lease_next_work_unit_at("worker-2", 60, 1_081)
        .await
        .expect("recover lease")
        .expect("recovered unit");
    assert_eq!(recovered.work_id, "wu_crash_1");
    assert_eq!(recovered.attempt_count, 2);
    assert_eq!(recovered.leased_by.as_deref(), Some("worker-2"));
    assert_eq!(
        recovered.checkpoint_json.as_deref(),
        Some(r#"{"nuclei_resume_idx":42}"#)
    );

    // Stale Worker 1 MUST fail to renew a lease now owned by Worker 2.
    assert!(store
        .renew_work_lease_at("wu_crash_1", "worker-1", 60, None, 1_085)
        .await
        .is_err());

    // Worker 2 finishes cleanly.
    store
        .complete_work_unit("wu_crash_1", Some(r#"{"nuclei_resume_idx":100}"#.into()))
        .await
        .expect("complete");
    let final_wu = store
        .get_work_unit("wu_crash_1")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(final_wu.status, WorkUnitStatus::Completed);
    assert_eq!(final_wu.leased_by, None);
}

#[tokio::test]
async fn work_unit_dead_letters_at_attempt_count_three_both_fail_and_crash_paths() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("deadletter.db"),
        PodProfile::Standard4Gb,
    ))
    .expect("open store");

    // Path A: 3 consecutive explicit retryable failures dead-letter to `failed_permanent`.
    store
        .enqueue_work_unit(sample_work_unit(
            "wu_fail_3",
            "hackerone:acme",
            "flaky.acme.test",
            50.0,
            2_000,
        ))
        .await
        .expect("enqueue A");

    for expected_attempt in 1..=3_u32 {
        let leased = store
            .lease_next_work_unit_at("worker-a", 30, 2_000 + i64::from(expected_attempt) * 100)
            .await
            .expect("lease")
            .expect("unit available");
        assert_eq!(leased.attempt_count, expected_attempt);

        let resulting = store
            .fail_work_unit("wu_fail_3", true, None, None)
            .await
            .expect("fail");
        if expected_attempt < 3 {
            assert_eq!(resulting, WorkUnitStatus::FailedRetryable);
        } else {
            assert_eq!(resulting, WorkUnitStatus::FailedPermanent);
        }
    }

    // Must never be leased a 4th time.
    assert!(store
        .lease_next_work_unit_at("worker-a", 30, 3_000)
        .await
        .expect("lease 4")
        .is_none());
    let dl_a = store
        .get_work_unit("wu_fail_3")
        .await
        .expect("get A")
        .expect("exists");
    assert_eq!(dl_a.status, WorkUnitStatus::FailedPermanent);
    assert_eq!(dl_a.attempt_count, 3);

    // Path B: 3 consecutive worker crashes (expired leases) ALSO dead-letter cleanly.
    store
        .enqueue_work_unit(sample_work_unit(
            "wu_crash_3",
            "hackerone:acme",
            "oom.acme.test",
            50.0,
            4_000,
        ))
        .await
        .expect("enqueue B");

    let l1 = store
        .lease_next_work_unit_at("w1", 10, 4_000)
        .await
        .expect("l1")
        .expect("u1");
    assert_eq!(l1.attempt_count, 1);

    let l2 = store
        .lease_next_work_unit_at("w2", 10, 4_020)
        .await
        .expect("l2")
        .expect("u2");
    assert_eq!(l2.attempt_count, 2);

    let l3 = store
        .lease_next_work_unit_at("w3", 10, 4_040)
        .await
        .expect("l3")
        .expect("u3");
    assert_eq!(l3.attempt_count, 3);

    let reclaim = store
        .reclaim_expired_leases_at(4_060)
        .await
        .expect("reclaim 3rd crash");
    assert_eq!(reclaim.requeued, 0);
    assert_eq!(reclaim.dead_lettered, 1);

    assert!(store
        .lease_next_work_unit_at("w4", 10, 4_070)
        .await
        .expect("l4")
        .is_none());
    let dl_b = store
        .get_work_unit("wu_crash_3")
        .await
        .expect("get B")
        .expect("exists");
    assert_eq!(dl_b.status, WorkUnitStatus::FailedPermanent);
    assert_eq!(dl_b.attempt_count, 3);
}

#[tokio::test]
async fn atomic_scope_snapshot_swap_cancels_excluded_work_and_blocks_hypotheses() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("scope_swap.db"),
        PodProfile::Standard4Gb,
    ))
    .expect("open store");

    let pid = "hackerone:acme";
    let initial_program = sample_program(
        pid,
        vec![
            sample_rule(
                "inc_wc",
                "*.acme.test",
                AssetKind::WildcardDomain {
                    base_domain: "acme.test".into(),
                    include_apex: true,
                },
                "*.acme.test",
                false,
            ),
            sample_rule(
                "inc_url",
                "https://app.acme.test/api",
                AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "app.acme.test".into(),
                    port: None,
                    path_prefix: "/api".into(),
                },
                "https://app.acme.test/api",
                false,
            ),
        ],
        vec![],
        10_000,
    );
    store
        .upsert_program_snapshot(initial_program, vec![])
        .await
        .expect("initial scope");

    // Seed assets and work units (including 1 actively leased unit on staging.acme.test).
    let targets = [
        ("wu_keep_api", "api.acme.test"),
        ("wu_excl_staging", "staging.acme.test"),
        ("wu_excl_corp", "dev.corp.acme.test"),
        ("wu_excl_admin_url", "https://app.acme.test/admin/panel"),
        ("wu_keep_api_url", "https://app.acme.test/api/v2/items"),
    ];
    for (idx, (wid, target)) in targets.iter().enumerate() {
        store
            .upsert_asset(AssetRecord {
                asset_id: AssetRecord::deterministic_id(pid, target),
                program_id: pid.into(),
                canonical_value: (*target).into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 10_000,
                last_seen_at: 10_000,
                metadata_json: "{}".into(),
                updated_at: 10_000,
            })
            .await
            .expect("asset");

        let priority = if *wid == "wu_excl_staging" {
            1_000.0
        } else {
            10.0 + idx as f64
        };
        store
            .enqueue_work_unit(sample_work_unit(wid, pid, target, priority, 10_000))
            .await
            .expect("enqueue");
    }

    // Lease the highest-priority work unit (`wu_excl_staging`) BEFORE the scope swap.
    let leased = store
        .lease_next_work_unit_at("worker-live", 120, 10_010)
        .await
        .expect("lease")
        .expect("unit");
    assert_eq!(leased.work_id, "wu_excl_staging");

    // Seed hypotheses: 1 probing on staging (should be blocked), 1 corroborated on staging (must stay corroborated), 1 probing on api (must stay probing).
    let mut hyp_staging_active =
        Hypothesis::new(pid, "https://staging.acme.test/login", "CWE-79", 0.4, 8);
    hyp_staging_active.state = HypothesisState::Probing;
    store
        .upsert_hypothesis(hyp_staging_active.clone())
        .await
        .expect("hyp active");

    let mut hyp_staging_done =
        Hypothesis::new(pid, "https://staging.acme.test/old", "CWE-200", 0.9, 8);
    let receipt = OracleProofReceipt::from_verified_triplet(
        OracleKind::HttpDifferentialReplay,
        &ReplayTripletProof {
            positive_passes: 3,
            total_positive_attempts: 3,
            negative_control_rejected: true,
            scope_allowed: true,
            evidence_sha256: "c".repeat(64),
            transcript_blake3: "d".repeat(64),
            repro_recipe: "curl -sS https://staging.acme.test/old".into(),
        },
    )
    .expect("receipt");
    hyp_staging_done
        .promote_corroborated(receipt)
        .expect("promote");
    store
        .upsert_hypothesis(hyp_staging_done.clone())
        .await
        .expect("hyp done");

    let mut hyp_api_active =
        Hypothesis::new(pid, "https://api.acme.test/v1/profile", "CWE-639", 0.45, 8);
    hyp_api_active.state = HypothesisState::Probing;
    store
        .upsert_hypothesis(hyp_api_active.clone())
        .await
        .expect("hyp api");

    // Perform atomic ScopeSnapshotSwap adding 3 exclusions.
    let updated_program = sample_program(
        pid,
        vec![sample_rule(
            "inc_wc",
            "*.acme.test",
            AssetKind::WildcardDomain {
                base_domain: "acme.test".into(),
                include_apex: true,
            },
            "*.acme.test",
            false,
        )],
        vec![
            sample_rule(
                "exc_staging",
                "staging.acme.test",
                AssetKind::ApexDomain {
                    domain: "staging.acme.test".into(),
                },
                "staging.acme.test",
                true,
            ),
            sample_rule(
                "exc_corp",
                "*.corp.acme.test",
                AssetKind::WildcardDomain {
                    base_domain: "corp.acme.test".into(),
                    include_apex: false,
                },
                "*.corp.acme.test",
                true,
            ),
            sample_rule(
                "exc_admin",
                "https://app.acme.test/admin",
                AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "app.acme.test".into(),
                    port: None,
                    path_prefix: "/admin".into(),
                },
                "https://app.acme.test/admin",
                true,
            ),
        ],
        10_050,
    );
    let deltas = vec![DeltaEvent {
        event_id: "evt_exc_staging".into(),
        program_id: pid.into(),
        kind: DeltaEventKind::ExclusionAdded,
        canonical_key: "staging.acme.test".into(),
        detail_json: r#"{"rule":"exc_staging"}"#.into(),
        detected_at_unix: 10_050,
    }];

    let swap = store
        .scope_snapshot_swap(updated_program, deltas, vec![])
        .await
        .expect("scope swap");
    assert_eq!(swap.work_units_cancelled, 3);
    assert_eq!(swap.assets_deactivated, 3);
    assert_eq!(swap.hypotheses_blocked, 1);
    assert_eq!(swap.delta_events_inserted, 1);

    // Check individual work units.
    for cancelled_id in ["wu_excl_staging", "wu_excl_corp", "wu_excl_admin_url"] {
        let wu = store
            .get_work_unit(cancelled_id)
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(
            wu.status,
            WorkUnitStatus::CancelledScopeRevoked,
            "work unit {cancelled_id} must be cancelled"
        );
        assert_eq!(wu.leased_by, None);
    }
    for kept_id in ["wu_keep_api", "wu_keep_api_url"] {
        let wu = store
            .get_work_unit(kept_id)
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(wu.status, WorkUnitStatus::Queued);
    }

    // Worker holding the revoked lease must be rejected immediately on renewal.
    assert!(store
        .renew_work_lease_at("wu_excl_staging", "worker-live", 60, None, 10_060)
        .await
        .is_err());

    // Check hypotheses: active staging -> BlockedCompliance; corroborated -> Corroborated; api -> Probing.
    assert_eq!(
        store
            .get_hypothesis(&hyp_staging_active.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::BlockedCompliance
    );
    assert_eq!(
        store
            .get_hypothesis(&hyp_staging_done.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::Corroborated
    );
    assert_eq!(
        store
            .get_hypothesis(&hyp_api_active.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::Probing
    );

    // Scope history and delta events persisted.
    let history = store
        .list_scope_snapshots(pid, 10)
        .await
        .expect("list snapshots");
    assert_eq!(history.len(), 2);
    let events = store
        .list_delta_events(Some(pid), 10)
        .await
        .expect("list deltas");
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, DeltaEventKind::ExclusionAdded);
}

#[tokio::test]
async fn chaos_program_state_atomic_swap_and_zblob_codec() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("chaos.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let hashes_v1 = vec![
        blake3_prefix_u64(b"api.coinspot.com.au"),
        blake3_prefix_u64(b"www.coinspot.com.au"),
        blake3_prefix_u64(b"api.coinspot.com.au"), // duplicate must be deduped
    ];
    let zblob_v1 = encode_seen_hashes_zblob(&hashes_v1).expect("encode v1");
    let decoded_v1 = decode_seen_hashes_zblob(&zblob_v1).expect("decode v1");
    assert_eq!(decoded_v1.len(), 2);

    let state_v1 = ChaosProgramState {
        program_id: "bugcrowd:coinspot".into(),
        chaos_name: "CoinSpot".into(),
        chaos_url: "https://chaos-data.projectdiscovery.io/coinspot.zip".into(),
        etag: Some("\"etag-v1\"".into()),
        last_modified: Some("Wed, 23 Dec 2026 00:00:00 GMT".into()),
        last_updated: "2026-12-23T00:00:00.000000000Z".into(),
        last_count: 2,
        seen_hashes_zblob: zblob_v1,
        updated_at: 1_700_000_001,
    };
    store
        .swap_chaos_program_state(state_v1.clone())
        .await
        .expect("swap v1");
    assert_eq!(
        store
            .get_chaos_program_state("bugcrowd:coinspot")
            .await
            .expect("get v1"),
        Some(state_v1)
    );

    // Atomic swap to v2 with new subdomain hash and updated ETag/timestamp.
    let mut hashes_v2 = decoded_v1.clone();
    hashes_v2.push(blake3_prefix_u64(b"edge.coinspot.com.au"));
    let zblob_v2 = encode_seen_hashes_zblob(&hashes_v2).expect("encode v2");

    let state_v2 = ChaosProgramState {
        program_id: "bugcrowd:coinspot".into(),
        chaos_name: "CoinSpot".into(),
        chaos_url: "https://chaos-data.projectdiscovery.io/coinspot.zip".into(),
        etag: Some("\"etag-v2\"".into()),
        last_modified: Some("Wed, 30 Dec 2026 00:10:03 GMT".into()),
        last_updated: "2026-12-30T00:10:03.545555558Z".into(),
        last_count: 3,
        seen_hashes_zblob: zblob_v2,
        updated_at: 1_700_000_500,
    };
    store
        .swap_chaos_program_state(state_v2.clone())
        .await
        .expect("swap v2");

    let loaded = store
        .get_chaos_program_state("bugcrowd:coinspot")
        .await
        .expect("get v2")
        .expect("exists");
    assert_eq!(loaded, state_v2);
    assert_eq!(
        decode_seen_hashes_zblob(&loaded.seen_hashes_zblob)
            .expect("decode v2")
            .len(),
        3
    );

    // Corrupt gzip blob must fail closed.
    assert!(decode_seen_hashes_zblob(b"not-a-valid-gzip-stream").is_err());
}

#[tokio::test]
async fn hypothesis_graph_priors_prototypes_and_finding_dedupe_persistence() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("entities.db"),
        PodProfile::Standard4Gb,
    ))
    .expect("open");

    let pid = "hackerone:mega";

    // Hypothesis chain: parent -> child (auto-persists hypothesis_edges).
    let parent = Hypothesis::new(
        pid,
        "https://app.mega.test/_next/static/app.js.map",
        "CWE-540",
        0.6,
        8,
    );
    let mut child = Hypothesis::new(
        pid,
        "https://app.mega.test/api/admin/export",
        "CWE-862",
        0.5,
        8,
    );
    child.parent_hypothesis_ids.push(parent.id.clone());

    store
        .upsert_hypothesis(parent.clone())
        .await
        .expect("parent");
    store.upsert_hypothesis(child.clone()).await.expect("child");

    let edges = store
        .list_hypothesis_edges(&child.id)
        .await
        .expect("list hyp edges");
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].parent_hypothesis_id, parent.id);
    assert_eq!(edges[0].child_hypothesis_id, child.id);

    // OAM-Lite graph with scope_distance 0, 1, 2.
    let n0 = GraphNode {
        node_id: "node_fqdn_0".into(),
        program_id: pid.into(),
        kind: "fqdn".into(),
        canonical_key: "app.mega.test".into(),
        scope_distance: 0,
        hop_depth: 0,
        metadata_json: r#"{"cdn":false}"#.into(),
    };
    let n1 = GraphNode {
        node_id: "node_bucket_1".into(),
        program_id: pid.into(),
        kind: "cloud_bucket".into(),
        canonical_key: "mega-assets.s3.amazonaws.com".into(),
        scope_distance: 1,
        hop_depth: 1,
        metadata_json: "{}".into(),
    };
    let n2 = GraphNode {
        node_id: "node_pruned_2".into(),
        program_id: pid.into(),
        kind: "fqdn".into(),
        canonical_key: "thirdparty.example.org".into(),
        scope_distance: 2,
        hop_depth: 2,
        metadata_json: "{}".into(),
    };
    store.upsert_graph_node(n0).await.expect("n0");
    store.upsert_graph_node(n1).await.expect("n1");
    store.upsert_graph_node(n2).await.expect("n2");
    store
        .upsert_graph_edge(GraphEdge {
            src_node_id: "node_fqdn_0".into(),
            dst_node_id: "node_bucket_1".into(),
            relation: "REFERENCES_BUCKET".into(),
            weight_millis: 150,
        })
        .await
        .expect("edge");

    let scoped_nodes = store
        .list_graph_nodes(pid, Some(1))
        .await
        .expect("filtered nodes");
    assert_eq!(scoped_nodes.len(), 2);
    assert!(scoped_nodes.iter().all(|n| n.scope_distance <= 1));

    let graph_edges = store.list_graph_edges(pid).await.expect("graph edges");
    assert_eq!(graph_edges.len(), 1);
    assert_eq!(graph_edges[0].relation, "REFERENCES_BUCKET");

    // Stack CWE priors & Latent prototypes.
    let prior = StackCwePrior {
        stack_fingerprint: "nextjs+graphql+aws".into(),
        cwe_id: "CWE-639".into(),
        alpha: 12.5,
        beta: 4.5,
        sample_count: 15,
        prior_prob: 12.5 / 17.0,
        metadata_json: r#"{"source":"boresight"}"#.into(),
        updated_at: 1_700_000_000,
    };
    store
        .upsert_stack_cwe_prior(prior.clone())
        .await
        .expect("prior");
    let priors = store
        .list_stack_cwe_priors("nextjs+graphql+aws")
        .await
        .expect("list priors");
    assert_eq!(priors, vec![prior]);

    let centroid_bytes: Vec<u8> = [0.25_f32, -0.5_f32, 0.75_f32, 1.0_f32]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let proto = LatentPrototype {
        prototype_id: "proto_bola_nextjs".into(),
        vuln_class: "CWE-639".into(),
        stack_tag: "nextjs".into(),
        centroid_blob: centroid_bytes,
        radius: 0.42,
        support_count: 19,
        updated_at: 1_700_000_000,
    };
    store
        .upsert_latent_prototype(proto.clone())
        .await
        .expect("proto");
    assert_eq!(
        store
            .list_latent_prototypes(Some("CWE-639"))
            .await
            .expect("list protos"),
        vec![proto]
    );

    // Finding deduplication + monotone promotion (never drops receipt).
    let f1 = sample_finding(
        "fk_monotone",
        pid,
        "https://app.mega.test/api/u/1",
        FindingSeverity::Medium,
        FindingStatus::Candidate,
        1_000,
        false,
    );
    assert!(store.insert_finding_dedupe(f1).await.expect("insert 1"));

    let f2 = sample_finding(
        "fk_monotone",
        pid,
        "https://app.mega.test/api/u/1",
        FindingSeverity::High,
        FindingStatus::PendingHumanReview,
        1_500,
        true,
    );
    assert!(!store.insert_finding_dedupe(f2).await.expect("dedup 2"));

    let loaded_f = store
        .get_finding("fk_monotone")
        .await
        .expect("get finding")
        .expect("exists");
    assert_eq!(loaded_f.status, FindingStatus::PendingHumanReview);
    assert_eq!(loaded_f.severity, FindingSeverity::High);
    assert_eq!(loaded_f.first_seen_unix, 1_000);
    assert_eq!(loaded_f.last_seen_unix, 1_500);
    assert!(loaded_f.oracle_receipt.is_some());
}

#[tokio::test]
async fn periodic_wal_checkpoint_and_force_truncate_shrink_wal() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("wal_trunc.db");
    let cfg = StoreConfig::new(&db_path, PodProfile::Small2Gb)
        .with_batch_max_ops(16)
        .with_batch_flush_interval(Duration::from_millis(20))
        .with_checkpoint_interval(Duration::from_millis(60))
        .with_wal_truncate_threshold_bytes(4 * 1024);
    let store = LodestoneStore::open(cfg).expect("open");

    // Write enough snapshot payloads to push the WAL file well past 4 KiB.
    let blob = "X".repeat(2048);
    for i in 0..24 {
        store
            .enqueue_asset_snapshot(AssetSnapshot {
                snapshot_id: format!("asnap_{i}"),
                program_id: "hackerone:wal".into(),
                asset_id: format!("host-{i}.wal.test"),
                stage: Stage::HttpTlsFingerprint,
                content_blake3: blake3_hex(format!("{i}:{blob}").as_bytes()),
                snapshot_json: format!(r#"{{"body":"{blob}"}}"#),
                observed_at: 1_700_000_000 + i,
                updated_at: 1_700_000_000 + i,
            })
            .await
            .expect("enqueue snapshot");
    }
    let _ = store.flush_batched().await.expect("flush");

    // Wait briefly for at least one periodic checkpoint cycle.
    tokio::time::sleep(Duration::from_millis(140)).await;
    let m_after_periodic = store.metrics();
    assert!(
        m_after_periodic.wal_checkpoints_passive >= 1,
        "expected periodic PASSIVE checkpoint to fire"
    );

    // Explicit watchdog force_wal_truncate must execute TRUNCATE cleanly.
    let trunc = store.force_wal_truncate().await.expect("force truncate");
    assert_eq!(trunc.mode, WalCheckpointMode::Truncate);
    assert_eq!(trunc.wal_bytes_after, 0);
    assert!(store.metrics().wal_checkpoints_truncate >= 1);
}

#[tokio::test]
async fn two_shard_signed_merkle_crdt_sync_idempotency_convergence_and_tamper_rejection() {
    let dir = TempDir::new().expect("tempdir");
    let shard0_cfg = ShardConfig::new(0, 2).expect("shard 0/2");
    let shard1_cfg = ShardConfig::new(1, 2).expect("shard 1/2");

    let store0 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("shard0.db"), PodProfile::Standard4Gb)
            .with_shard(shard0_cfg),
    )
    .expect("open shard 0");
    let store1 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("shard1.db"), PodProfile::Standard4Gb)
            .with_shard(shard1_cfg),
    )
    .expect("open shard 1");

    // Deterministic Ed25519 fleet keys (no external RNG needed).
    let sk0 = SigningKey::from_bytes(&[0x11_u8; 32]);
    let sk1 = SigningKey::from_bytes(&[0x22_u8; 32]);
    let sk_rogue = SigningKey::from_bytes(&[0x99_u8; 32]);
    let trusted_keys = vec![sk0.verifying_key(), sk1.verifying_key()];

    let pid = "hackerone:fleet";

    // --- Populate Shard 0 ---
    store0
        .upsert_program_snapshot(sample_program(pid, vec![], vec![], 1_700_000_100), vec![])
        .await
        .expect("s0 program");
    store0
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "shared.fleet.test"),
            program_id: pid.into(),
            canonical_value: "shared.fleet.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 1,
            hop_depth: 1,
            active: true,
            first_seen_at: 1_000,
            last_seen_at: 1_200,
            metadata_json: r#"{"origin":"s0"}"#.into(),
            updated_at: 1_200,
        })
        .await
        .expect("s0 shared asset");
    store0
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "only0.fleet.test"),
            program_id: pid.into(),
            canonical_value: "only0.fleet.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 1_050,
            last_seen_at: 1_050,
            metadata_json: "{}".into(),
            updated_at: 1_050,
        })
        .await
        .expect("s0 only0 asset");
    store0
        .insert_finding_dedupe(sample_finding(
            "fk_shared",
            pid,
            "https://shared.fleet.test/api/v1",
            FindingSeverity::Medium,
            FindingStatus::Candidate,
            1_000,
            false,
        ))
        .await
        .expect("s0 shared finding");
    store0
        .insert_finding_dedupe(sample_finding(
            "fk_only0",
            pid,
            "https://only0.fleet.test/graphql",
            FindingSeverity::High,
            FindingStatus::Corroborated,
            1_100,
            true,
        ))
        .await
        .expect("s0 only0 finding");
    store0
        .upsert_graph_node(GraphNode {
            node_id: "gn_s0".into(),
            program_id: pid.into(),
            kind: "fqdn".into(),
            canonical_key: "only0.fleet.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        })
        .await
        .expect("s0 graph node");
    store0
        .upsert_graph_edge(GraphEdge {
            src_node_id: "gn_s0".into(),
            dst_node_id: "gn_s1".into(),
            relation: "CNAME_TO".into(),
            weight_millis: 100,
        })
        .await
        .expect("s0 graph edge");
    store0
        .swap_chaos_program_state(ChaosProgramState {
            program_id: pid.into(),
            chaos_name: "Fleet".into(),
            chaos_url: "https://chaos-data.projectdiscovery.io/fleet.zip".into(),
            etag: Some("\"etag-s0\"".into()),
            last_modified: None,
            last_updated: "2026-12-29T00:00:00Z".into(),
            last_count: 10,
            seen_hashes_zblob: encode_seen_hashes_zblob(&[11, 22, 33]).expect("zblob"),
            updated_at: 1_200,
        })
        .await
        .expect("s0 chaos");
    store0
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "global:lints".into(),
            alpha_delta: 3.0,
            beta_delta: 1.0,
            pulls_delta: 4,
            reward_delta: 120.0,
            lints_a_delta: vec![1.0, 2.0, 3.0, 4.0],
            lints_b_delta: vec![10.0, 20.0],
            updated_at: 1_200,
        })
        .await
        .expect("s0 bandit");
    store0
        .enqueue_artifact_snapshot(ArtifactSnapshot {
            snapshot_id: "art_s0".into(),
            program_id: pid.into(),
            origin: "https://only0.fleet.test".into(),
            artifact_kind: "openapi".into(),
            content_blake3: blake3_hex(b"openapi-v1"),
            previous_blake3: None,
            diff_summary_json: r#"{"added_routes":["/v2/admin"]}"#.into(),
            captured_at: 1_200,
            updated_at: 1_200,
        })
        .await
        .expect("s0 artifact");
    store0
        .enqueue_jepa_checkpoint(JepaCheckpointRecord {
            checkpoint_id: "jepa_step_100".into(),
            model_version: "lejepa-v1".into(),
            step_count: 100,
            loss_ema: 0.142,
            crc32: 0xDEAD_BEEF,
            weights_zblob: vec![1, 2, 3, 4],
            metrics_json: "{}".into(),
            created_at: 1_200,
            updated_at: 1_200,
        })
        .await
        .expect("s0 jepa");
    store0
        .upsert_hypothesis_edge(HypothesisEdge {
            parent_hypothesis_id: "hyp_parent_0".into(),
            child_hypothesis_id: "hyp_child_0".into(),
            relation: "enables".into(),
            created_at: 1_200,
            updated_at: 1_200,
        })
        .await
        .expect("s0 hyp edge");

    // --- Populate Shard 1 ---
    store1
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "shared.fleet.test"),
            program_id: pid.into(),
            canonical_value: "shared.fleet.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0, // closer scope_distance than Shard 0
            hop_depth: 0,
            active: true,
            first_seen_at: 1_100,
            last_seen_at: 1_500, // newer last_seen_at than Shard 0
            metadata_json: r#"{"origin":"s1_newer"}"#.into(),
            updated_at: 1_500,
        })
        .await
        .expect("s1 shared asset");
    store1
        .insert_finding_dedupe(sample_finding(
            "fk_shared",
            pid,
            "https://shared.fleet.test/api/v1",
            FindingSeverity::Critical,
            FindingStatus::PendingHumanReview, // higher monotone rank + receipt
            1_500,
            true,
        ))
        .await
        .expect("s1 shared finding");
    store1
        .upsert_graph_node(GraphNode {
            node_id: "gn_s1".into(),
            program_id: pid.into(),
            kind: "fqdn".into(),
            canonical_key: "only1.fleet.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        })
        .await
        .expect("s1 graph node");
    store1
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "global:lints".into(),
            alpha_delta: 5.0,
            beta_delta: 2.0,
            pulls_delta: 7,
            reward_delta: 250.0,
            lints_a_delta: vec![0.5, 1.5, 2.5, 3.5],
            lints_b_delta: vec![5.0, 15.0],
            updated_at: 1_500,
        })
        .await
        .expect("s1 bandit");

    // --- Export from Shard 0 & Import into Shard 1 ---
    let exporter0 = DeltaBundleExporter::new(store0.clone(), shard0_cfg, sk0.clone());
    let importer1 = DeltaBundleImporter::new(store1.clone(), trusted_keys.clone());

    let bundle0 = exporter0
        .export_incremental("shard:1/2")
        .await
        .expect("export from shard 0");
    assert!(bundle0.record_count >= 10);
    assert!(bundle0.signature_ed25519_hex.is_some());

    let rep1_first = importer1
        .import_bundle(&bundle0)
        .await
        .expect("import bundle0 into shard 1");
    assert_eq!(rep1_first.records_inspected, bundle0.record_count);
    assert!(rep1_first.records_applied >= 8);
    assert_eq!(rep1_first.bandit_keys_recomputed, 1);

    // Verify additive bandit merge on Shard 1.
    let b1 = store1
        .get_bandit_state("global:lints")
        .await
        .expect("b1")
        .expect("exists");
    assert!((b1.alpha - 8.0).abs() < 1e-9);
    assert!((b1.beta - 3.0).abs() < 1e-9);
    assert_eq!(b1.pulls, 11);
    assert!((b1.reward_sum - 370.0).abs() < 1e-9);
    assert_eq!(b1.lints_a, vec![1.5, 3.5, 5.5, 7.5]);
    assert_eq!(b1.lints_b, vec![15.0, 35.0]);

    // Verify LWW + monotone merge on shared asset & shared finding on Shard 1.
    let s1_shared_asset = store1
        .get_asset(pid, "shared.fleet.test")
        .await
        .expect("get asset")
        .expect("exists");
    assert_eq!(s1_shared_asset.first_seen_at, 1_000); // MIN(1000, 1100)
    assert_eq!(s1_shared_asset.last_seen_at, 1_500); // MAX(1200, 1500)
    assert_eq!(s1_shared_asset.scope_distance, 0); // MIN(1, 0)
    assert_eq!(s1_shared_asset.metadata_json, r#"{"origin":"s1_newer"}"#); // LWW winner

    let s1_shared_finding = store1
        .get_finding("fk_shared")
        .await
        .expect("get finding")
        .expect("exists");
    assert_eq!(s1_shared_finding.status, FindingStatus::PendingHumanReview);
    assert_eq!(s1_shared_finding.severity, FindingSeverity::Critical);
    assert_eq!(s1_shared_finding.first_seen_unix, 1_000);
    assert_eq!(s1_shared_finding.last_seen_unix, 1_500);
    assert!(s1_shared_finding.oracle_receipt.is_some());

    // --- IDEMPOTENCY CHECK: Re-import exact same bundle0 into Shard 1 ---
    let rep1_second = importer1
        .import_bundle(&bundle0)
        .await
        .expect("idempotent re-import");
    assert_eq!(rep1_second.records_applied, 0);
    assert_eq!(rep1_second.records_skipped, bundle0.record_count);
    assert_eq!(rep1_second.bandit_keys_recomputed, 0);

    // Bandit totals MUST NOT double-count!
    let b1_again = store1
        .get_bandit_state("global:lints")
        .await
        .expect("b1 again")
        .expect("exists");
    assert_eq!(b1_again, b1);

    // --- Reverse Sync: Export from Shard 1 & Import into Shard 0 -> Full Convergence ---
    let exporter1 = DeltaBundleExporter::new(store1.clone(), shard1_cfg, sk1.clone());
    let importer0 = DeltaBundleImporter::new(store0.clone(), trusted_keys.clone());

    let bundle1 = exporter1
        .export_incremental("shard:0/2")
        .await
        .expect("export from shard 1");
    let _ = importer0
        .import_bundle(&bundle1)
        .await
        .expect("import bundle1 into shard 0");

    let b0 = store0
        .get_bandit_state("global:lints")
        .await
        .expect("b0")
        .expect("exists");
    assert_eq!(
        b0, b1,
        "both shards MUST converge to identical bandit_state"
    );

    let f0_map: BTreeMap<String, FindingStatus> = store0
        .list_findings(Some(pid), None, 100)
        .await
        .expect("f0")
        .into_iter()
        .map(|f| (f.finding_key, f.status))
        .collect();
    let f1_map: BTreeMap<String, FindingStatus> = store1
        .list_findings(Some(pid), None, 100)
        .await
        .expect("f1")
        .into_iter()
        .map(|f| (f.finding_key, f.status))
        .collect();
    assert_eq!(f0_map, f1_map, "both shards MUST converge on findings");
    assert_eq!(f0_map.len(), 2);
    assert_eq!(f0_map["fk_shared"], FindingStatus::PendingHumanReview);

    // Verify sync cursors persisted both import and export Merkle roots accurately.
    let c1 = store1
        .get_sync_cursor("shard:0/2")
        .await
        .expect("cursor")
        .expect("exists");
    assert_eq!(c1.last_imported_seq, bundle0.cursor_to);
    assert_eq!(c1.last_exported_seq, bundle1.cursor_to);
    assert_eq!(
        c1.last_imported_merkle_blake3.as_deref(),
        Some(bundle0.merkle_root_blake3.as_str())
    );
    assert_eq!(
        c1.last_exported_merkle_blake3.as_deref(),
        Some(bundle1.merkle_root_blake3.as_str())
    );

    // Verify sync quiescence: exporting shard 0 again after convergence produces 0 changes on shard 1.
    let bundle0_quiesce = exporter0
        .export_incremental("shard:1/2")
        .await
        .expect("quiesce export");
    let rep_quiesce = importer1
        .import_bundle(&bundle0_quiesce)
        .await
        .expect("quiesce import");
    assert_eq!(rep_quiesce.records_applied, 0);
    let bundle1_empty = exporter1
        .export_incremental("shard:0/2")
        .await
        .expect("empty export after convergence");
    assert_eq!(bundle1_empty.record_count, 0);

    // --- 1-BYTE TAMPER REJECTION SUITE ---
    // 1. Tamper 1 character inside compressed_jsonl_b64.
    let mut tamper_payload = bundle0.clone();
    let mut b64_bytes = tamper_payload.compressed_jsonl_b64.into_bytes();
    let mid = b64_bytes.len() / 2;
    b64_bytes[mid] = if b64_bytes[mid] == b'A' { b'B' } else { b'A' };
    tamper_payload.compressed_jsonl_b64 = String::from_utf8(b64_bytes).expect("utf8");
    assert!(matches!(
        importer1.import_bundle(&tamper_payload).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 2. Tamper 1 hex nibble in merkle_root_blake3.
    let mut tamper_merkle_b3 = bundle0.clone();
    let first = tamper_merkle_b3
        .merkle_root_blake3
        .chars()
        .next()
        .expect("ch");
    let repl = if first == '0' { '1' } else { '0' };
    tamper_merkle_b3
        .merkle_root_blake3
        .replace_range(0..1, &repl.to_string());
    assert!(matches!(
        importer1.import_bundle(&tamper_merkle_b3).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 3. Tamper 1 hex nibble in merkle_root_sha256.
    let mut tamper_merkle_sha = bundle0.clone();
    let first_s = tamper_merkle_sha
        .merkle_root_sha256
        .chars()
        .next()
        .expect("ch");
    let repl_s = if first_s == '0' { '1' } else { '0' };
    tamper_merkle_sha
        .merkle_root_sha256
        .replace_range(0..1, &repl_s.to_string());
    assert!(matches!(
        importer1.import_bundle(&tamper_merkle_sha).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 4. Tamper 1 hex nibble in signature_ed25519_hex.
    let mut tamper_sig = bundle0.clone();
    let mut sig = tamper_sig.signature_ed25519_hex.take().expect("sig");
    let repl_sig = if sig.starts_with('0') { "1" } else { "0" };
    sig.replace_range(0..1, repl_sig);
    tamper_sig.signature_ed25519_hex = Some(sig);
    assert!(matches!(
        importer1.import_bundle(&tamper_sig).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 5. Tamper header cursor_to by +1.
    let mut tamper_header = bundle0.clone();
    tamper_header.cursor_to += 1;
    assert!(matches!(
        importer1.import_bundle(&tamper_header).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 6. Missing signature must fail closed.
    let mut unsigned = bundle0.clone();
    unsigned.signature_ed25519_hex = None;
    assert!(matches!(
        importer1.import_bundle(&unsigned).await,
        Err(StoreError::SyncIntegrity(_))
    ));

    // 7. Bundle signed with an untrusted Ed25519 key must fail closed.
    let rogue_exporter = DeltaBundleExporter::new(store0.clone(), shard0_cfg, sk_rogue);
    let rogue_bundle = rogue_exporter.export_since(0).await.expect("rogue export");
    assert!(matches!(
        importer1.import_bundle(&rogue_bundle).await,
        Err(StoreError::SyncIntegrity(_))
    ));
}

#[tokio::test]
async fn batched_writes_auto_flush_by_count_and_timer_and_state_store_trait_works() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = StoreConfig::new(dir.path().join("batch_trait.db"), PodProfile::Standard4Gb)
        .with_batch_max_ops(8)
        .with_batch_flush_interval(Duration::from_millis(60));
    let store = LodestoneStore::open(cfg).expect("open");

    // 1. Trigger count-based auto-flush (>= 8 ops) WITHOUT calling flush_batched().
    for i in 0..8 {
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: format!("aud_count_{i}"),
                event_type: "count_trigger".into(),
                program_id: Some("hackerone:batch".into()),
                actor: "test".into(),
                summary: "batch count test".into(),
                detail_json: "{}".into(),
                recorded_at: 1_700_000_000 + i,
            })
            .await
            .expect("enqueue");
    }
    tokio::time::sleep(Duration::from_millis(30)).await;
    let logs = store
        .list_audit_log(Some("hackerone:batch"), 50)
        .await
        .expect("list");
    assert_eq!(logs.len(), 8);

    // 2. Trigger timer-based auto-flush (1 op < 8 ops) WITHOUT calling flush_batched().
    store
        .enqueue_audit_log(AuditLogEntry {
            audit_id: "aud_timer_1".into(),
            event_type: "timer_trigger".into(),
            program_id: Some("hackerone:batch".into()),
            actor: "test".into(),
            summary: "batch timer test".into(),
            detail_json: "{}".into(),
            recorded_at: 1_700_000_100,
        })
        .await
        .expect("enqueue timer op");
    tokio::time::sleep(Duration::from_millis(120)).await;
    let logs_after = store
        .list_audit_log(Some("hackerone:batch"), 50)
        .await
        .expect("list after timer");
    assert_eq!(logs_after.len(), 9);

    // 3. Exercise dyn StateStore trait object directly for cancel_scope_work & dead-lettering.
    let dyn_store: &dyn StateStore = &store;
    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_dyn_1", "hackerone:dyn", "a.sub.dyn.test", 10.0, 5_000),
            sample_work_unit("wu_dyn_2", "hackerone:dyn", "b.sub.dyn.test", 9.0, 5_000),
            sample_work_unit("wu_dyn_3", "hackerone:dyn", "keep.dyn.test", 8.0, 5_000),
        ])
        .await
        .expect("enqueue dyn units");

    let cancelled_sub = dyn_store
        .cancel_scope_work("hackerone:dyn", Some("*.sub.dyn.test"))
        .await
        .expect("wildcard cancel");
    assert_eq!(cancelled_sub, 2);

    // Remaining unit should dead-letter via StateStore::finish_work_unit on attempt 3.
    for _ in 0..3 {
        let u = dyn_store
            .lease_next_work_unit("dyn-worker", 60)
            .await
            .expect("lease")
            .expect("keep.dyn.test");
        assert_eq!(u.work_id, "wu_dyn_3");
        dyn_store
            .finish_work_unit(&u.work_id, WorkUnitStatus::FailedRetryable, None, None)
            .await
            .expect("finish");
    }
    assert!(dyn_store
        .lease_next_work_unit("dyn-worker", 60)
        .await
        .expect("lease 4")
        .is_none());
    assert_eq!(
        store
            .get_work_unit("wu_dyn_3")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::FailedPermanent
    );
}

#[tokio::test]
async fn scope_revoked_and_dead_letter_work_units_cannot_be_resurrected_by_racing_worker() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("immutable_terminal.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:race";
    store
        .enqueue_work_unit(sample_work_unit(
            "wu_race_revoked",
            pid,
            "excluded.race.test",
            100.0,
            1_000,
        ))
        .await
        .expect("enqueue");

    // Worker leases the unit before scope swap arrives.
    let leased = store
        .lease_next_work_unit_at("worker-race", 120, 1_010)
        .await
        .expect("lease")
        .expect("got unit");
    assert_eq!(leased.work_id, "wu_race_revoked");

    // ScopeSnapshotSwap excludes `excluded.race.test` -> status becomes CancelledScopeRevoked.
    let prog = sample_program(
        pid,
        vec![],
        vec![sample_rule(
            "exc_1",
            "excluded.race.test",
            AssetKind::ApexDomain {
                domain: "excluded.race.test".into(),
            },
            "excluded.race.test",
            true,
        )],
        1_020,
    );
    let swap = store
        .scope_snapshot_swap(prog, vec![], vec![])
        .await
        .expect("swap");
    assert_eq!(swap.work_units_cancelled, 1);

    // Racing in-flight worker gets a proxy denial and calls fail_work_unit(retryable=true),
    // finish_work_unit(PausedBackoff), and complete_work_unit -> ALL must keep CancelledScopeRevoked!
    let s_fail = store
        .fail_work_unit("wu_race_revoked", true, Some(1_025), None)
        .await
        .expect("fail after cancel");
    assert_eq!(s_fail, WorkUnitStatus::CancelledScopeRevoked);

    store
        .finish_work_unit(
            "wu_race_revoked",
            WorkUnitStatus::PausedBackoff,
            Some(1_025),
            None,
        )
        .await
        .expect("backoff after cancel");
    store
        .complete_work_unit("wu_race_revoked", None)
        .await
        .expect("complete after cancel");

    let persisted = store
        .get_work_unit("wu_race_revoked")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(persisted.status, WorkUnitStatus::CancelledScopeRevoked);
    assert!(store
        .lease_next_work_unit_at("worker-next", 60, 2_000)
        .await
        .expect("lease after cancel")
        .is_none());

    // Dead-lettered FailedPermanent must likewise remain strictly immutable.
    store
        .enqueue_work_unit(sample_work_unit(
            "wu_perm_dead",
            pid,
            "ok.race.test",
            50.0,
            2_000,
        ))
        .await
        .expect("enqueue dead");
    let _ = store
        .lease_next_work_unit_at("w1", 60, 2_010)
        .await
        .expect("lease")
        .expect("unit");
    assert_eq!(
        store
            .fail_work_unit("wu_perm_dead", false, None, None)
            .await
            .expect("perm fail"),
        WorkUnitStatus::FailedPermanent
    );
    store
        .finish_work_unit("wu_perm_dead", WorkUnitStatus::FailedRetryable, None, None)
        .await
        .expect("attempt resurrect");
    assert_eq!(
        store
            .get_work_unit("wu_perm_dead")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::FailedPermanent
    );
}

#[tokio::test]
async fn scope_swap_cancels_ast_id_work_drains_batched_assets_and_enforces_cidr_exclusions() {
    let dir = TempDir::new().expect("tempdir");
    // Use a long batch flush interval (60s) so ONLY the pre-drain barrier in ScopeSnapshotSwap /
    // CancelScopeWork can flush buffered batched AssetUpsert writes before revocation runs.
    let cfg = StoreConfig::new(
        dir.path().join("scope_complete.db"),
        PodProfile::Standard4Gb,
    )
    .with_batch_max_ops(128)
    .with_batch_flush_interval(Duration::from_secs(60));
    let store = LodestoneStore::open(cfg).expect("open");

    let pid = "hackerone:cidr";
    let ast_staging_id = AssetRecord::deterministic_id(pid, "staging.cidr.test");
    let ast_cancel_key_id = AssetRecord::deterministic_id(pid, "legacy.cidr.test");
    let ast_keep_id = AssetRecord::deterministic_id(pid, "keep.cidr.test");

    // Enqueue assets via the BATCHED queue (not yet flushed due to 60s timer!).
    for (aid, canon) in [
        (&ast_staging_id, "staging.cidr.test"),
        (&ast_cancel_key_id, "legacy.cidr.test"),
        (&ast_keep_id, "keep.cidr.test"),
    ] {
        store
            .enqueue_asset_upsert(AssetRecord {
                asset_id: aid.clone(),
                program_id: pid.into(),
                canonical_value: canon.into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 10_000,
                last_seen_at: 10_000,
                metadata_json: "{}".into(),
                updated_at: 10_000,
            })
            .await
            .expect("batched asset upsert");
    }

    // Enqueue work units using `ast_*` FK IDs AND raw IPv4/IPv6/URL targets inside/outside CIDRs.
    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_ast_staging", pid, &ast_staging_id, 90.0, 10_000),
            sample_work_unit("wu_ast_legacy", pid, &ast_cancel_key_id, 85.0, 10_000),
            sample_work_unit("wu_ast_keep", pid, &ast_keep_id, 80.0, 10_000),
            sample_work_unit("wu_v4_ip", pid, "203.0.113.42", 75.0, 10_000),
            sample_work_unit(
                "wu_v4_url",
                pid,
                "http://203.0.113.42:8080/api/v1",
                70.0,
                10_000,
            ),
            sample_work_unit("wu_v4_keep", pid, "203.0.114.1", 65.0, 10_000),
            sample_work_unit("wu_v6_ip", pid, "2001:db8::42", 60.0, 10_000),
            sample_work_unit(
                "wu_v6_url",
                pid,
                "https://[2001:db8::42]:8443/v1",
                55.0,
                10_000,
            ),
            sample_work_unit("wu_v6_keep", pid, "2001:db9::1", 50.0, 10_000),
        ])
        .await
        .expect("enqueue units");

    // Immediately call scope_snapshot_swap (WITHOUT manual flush_batched!):
    // It MUST drain buffered AssetUpserts first, then deactivate `staging.cidr.test`, cancel
    // `wu_ast_staging` via LEFT JOIN, and cancel all 4 IPv4/IPv6 CIDR targets!
    let program = sample_program(
        pid,
        vec![],
        vec![
            sample_rule(
                "exc_staging",
                "staging.cidr.test",
                AssetKind::ApexDomain {
                    domain: "staging.cidr.test".into(),
                },
                "staging.cidr.test",
                true,
            ),
            sample_rule(
                "exc_v4_cidr",
                "203.0.113.0/24",
                AssetKind::Cidr {
                    network: "203.0.113.0/24".into(),
                },
                "203.0.113.0/24",
                true,
            ),
            sample_rule(
                "exc_v6_cidr",
                "2001:db8::/32",
                AssetKind::Cidr {
                    network: "2001:db8::/32".into(),
                },
                "2001:db8::/32",
                true,
            ),
        ],
        10_100,
    );
    let swap = store
        .scope_snapshot_swap(program, vec![], vec![])
        .await
        .expect("scope swap");
    assert_eq!(swap.work_units_cancelled, 5);
    assert_eq!(swap.assets_deactivated, 1);

    // Buffered staging asset must exist AND be inactive (never resurrected after swap!).
    let staging_asset = store
        .get_asset(pid, "staging.cidr.test")
        .await
        .expect("get asset")
        .expect("asset drained and persisted");
    assert!(!staging_asset.active);

    // Verify all 5 excluded targets cancelled (ast_* + 2 IPv4 + 2 IPv6).
    for id in [
        "wu_ast_staging",
        "wu_v4_ip",
        "wu_v4_url",
        "wu_v6_ip",
        "wu_v6_url",
    ] {
        assert_eq!(
            store
                .get_work_unit(id)
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::CancelledScopeRevoked,
            "expected {id} cancelled"
        );
    }
    for id in ["wu_ast_keep", "wu_v4_keep", "wu_v6_keep"] {
        assert_eq!(
            store
                .get_work_unit(id)
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::Queued,
            "expected {id} kept queued"
        );
    }

    // Also verify `cancel_scope_work` cancels `ast_*` FK work unit via LEFT JOIN.
    let cancelled_legacy = store
        .cancel_scope_work(pid, Some("legacy.cidr.test"))
        .await
        .expect("cancel legacy");
    assert_eq!(cancelled_legacy, 1);
    assert_eq!(
        store
            .get_work_unit("wu_ast_legacy")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::CancelledScopeRevoked
    );
}

#[tokio::test]
async fn crdt_convergence_for_graph_nodes_and_finding_statuses_in_both_import_orders() {
    let dir = TempDir::new().expect("tempdir");
    let s_a_cfg = ShardConfig::new(0, 2).expect("0/2");
    let s_b_cfg = ShardConfig::new(1, 2).expect("1/2");
    let sk_a = SigningKey::from_bytes(&[0x31_u8; 32]);
    let sk_b = SigningKey::from_bytes(&[0x42_u8; 32]);
    let trusted = vec![sk_a.verifying_key(), sk_b.verifying_key()];

    let src_a = LodestoneStore::open(
        StoreConfig::new(dir.path().join("src_a.db"), PodProfile::Small2Gb).with_shard(s_a_cfg),
    )
    .expect("src_a");
    let src_b = LodestoneStore::open(
        StoreConfig::new(dir.path().join("src_b.db"), PodProfile::Small2Gb).with_shard(s_b_cfg),
    )
    .expect("src_b");

    let pid = "hackerone:conv";
    // Shard A writes OLDER graph node with smaller scope_distance=0 and finding=TransientOrFalsePositive.
    src_a
        .upsert_graph_node(GraphNode {
            node_id: "gn_same_a".into(),
            program_id: pid.into(),
            kind: "fqdn".into(),
            canonical_key: "edge.conv.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: r#"{"tag":"older_meta"}"#.into(),
        })
        .await
        .expect("gn a");
    src_a
        .insert_finding_dedupe(sample_finding(
            "fk_tie",
            pid,
            "https://edge.conv.test/x",
            FindingSeverity::Low,
            FindingStatus::TransientOrFalsePositive,
            1_000,
            false,
        ))
        .await
        .expect("f a");

    // Ensure Shard B's graph node gets a strictly newer `updated_at` timestamp (sleep 1100ms).
    tokio::time::sleep(Duration::from_millis(1100)).await;

    // Shard B writes NEWER graph node (same `(program_id, kind, canonical_key)`, different node_id!)
    // with larger scope_distance=1 and finding=SuppressedNoise.
    src_b
        .upsert_graph_node(GraphNode {
            node_id: "gn_same_b".into(),
            program_id: pid.into(),
            kind: "fqdn".into(),
            canonical_key: "edge.conv.test".into(),
            scope_distance: 1,
            hop_depth: 1,
            metadata_json: r#"{"tag":"newer_meta"}"#.into(),
        })
        .await
        .expect("gn b");
    src_b
        .insert_finding_dedupe(sample_finding(
            "fk_tie",
            pid,
            "https://edge.conv.test/x",
            FindingSeverity::Low,
            FindingStatus::SuppressedNoise,
            1_050,
            false,
        ))
        .await
        .expect("f b");

    let bundle_a = DeltaBundleExporter::new(src_a.clone(), s_a_cfg, sk_a)
        .export_since(0)
        .await
        .expect("exp a");
    let bundle_b = DeltaBundleExporter::new(src_b.clone(), s_b_cfg, sk_b)
        .export_since(0)
        .await
        .expect("exp b");

    // Replica AB imports A then B; Replica BA imports B then A (older after newer!).
    let rep_ab = LodestoneStore::open(StoreConfig::new(
        dir.path().join("rep_ab.db"),
        PodProfile::Small2Gb,
    ))
    .expect("rep_ab");
    let rep_ba = LodestoneStore::open(StoreConfig::new(
        dir.path().join("rep_ba.db"),
        PodProfile::Small2Gb,
    ))
    .expect("rep_ba");

    let imp_ab = DeltaBundleImporter::new(rep_ab.clone(), trusted.clone());
    let imp_ba = DeltaBundleImporter::new(rep_ba.clone(), trusted);

    imp_ab.import_bundle(&bundle_a).await.expect("ab<-a");
    imp_ab.import_bundle(&bundle_b).await.expect("ab<-b");

    imp_ba.import_bundle(&bundle_b).await.expect("ba<-b");
    imp_ba.import_bundle(&bundle_a).await.expect("ba<-a");

    let nodes_ab = rep_ab.list_graph_nodes(pid, None).await.expect("nodes ab");
    let nodes_ba = rep_ba.list_graph_nodes(pid, None).await.expect("nodes ba");
    assert_eq!(nodes_ab.len(), 1);
    assert_eq!(nodes_ba.len(), 1);
    // BOTH orders MUST keep newer metadata AND lower scope_distance/hop_depth to 0!
    assert_eq!(nodes_ab[0].metadata_json, r#"{"tag":"newer_meta"}"#);
    assert_eq!(nodes_ba[0].metadata_json, r#"{"tag":"newer_meta"}"#);
    assert_eq!(nodes_ab[0].scope_distance, 0);
    assert_eq!(nodes_ba[0].scope_distance, 0);
    assert_eq!(nodes_ab[0].hop_depth, 0);
    assert_eq!(nodes_ba[0].hop_depth, 0);

    // BOTH orders MUST converge to the exact same FindingStatus (`SuppressedNoise`).
    let f_ab = rep_ab
        .get_finding("fk_tie")
        .await
        .expect("f ab")
        .expect("exists");
    let f_ba = rep_ba
        .get_finding("fk_tie")
        .await
        .expect("f ba")
        .expect("exists");
    assert_eq!(f_ab.status, FindingStatus::SuppressedNoise);
    assert_eq!(f_ba.status, FindingStatus::SuppressedNoise);
}

#[tokio::test]
async fn batched_queue_backpressure_holds_permits_until_writer_drains() {
    let dir = TempDir::new().expect("tempdir");
    let cfg = StoreConfig::new(dir.path().join("backpressure.db"), PodProfile::Small2Gb)
        .with_batch_max_ops(64)
        .with_batch_flush_interval(Duration::from_secs(60))
        .with_max_in_flight_writes(4);
    let store = LodestoneStore::open(cfg).expect("open");

    // Fill all 4 batched permits (batch_max_ops=64 & timer=60s keep them queued in memory).
    for i in 0..4 {
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: format!("bp_{i}"),
                event_type: "bp_test".into(),
                program_id: None,
                actor: "test".into(),
                summary: "fill".into(),
                detail_json: "{}".into(),
                recorded_at: 1_700_000_000 + i,
            })
            .await
            .expect("enqueue within cap");
    }

    // 5th batched enqueue MUST block under backpressure until the queue drains!
    let blocked = tokio::time::timeout(
        Duration::from_millis(60),
        store.enqueue_audit_log(AuditLogEntry {
            audit_id: "bp_5".into(),
            event_type: "bp_test".into(),
            program_id: None,
            actor: "test".into(),
            summary: "over cap".into(),
            detail_json: "{}".into(),
            recorded_at: 1_700_000_005,
        }),
    )
    .await;
    assert!(
        blocked.is_err(),
        "5th batched enqueue must backpressure while 4 permits are held in queue"
    );

    // Immediate flush_batched() uses independent immediate_permits and drains all 4 batched items!
    let flushed = store.flush_batched().await.expect("flush_batched");
    assert_eq!(flushed, 4);

    // Now the 5th batched enqueue succeeds immediately!
    tokio::time::timeout(
        Duration::from_millis(100),
        store.enqueue_audit_log(AuditLogEntry {
            audit_id: "bp_5".into(),
            event_type: "bp_test".into(),
            program_id: None,
            actor: "test".into(),
            summary: "post flush".into(),
            detail_json: "{}".into(),
            recorded_at: 1_700_000_005,
        }),
    )
    .await
    .expect("must not time out after flush")
    .expect("5th enqueue succeeds");

    let _ = store.flush_batched().await.expect("final flush");
    assert_eq!(store.list_audit_log(None, 20).await.expect("list").len(), 5);
}

// =============================================================================
// Phase B Hardening: Lease Concurrency, Boundary & Fencing Tests
// =============================================================================

#[tokio::test]
async fn lease_renew_rejects_exact_expiry_boundary_and_after_expiry() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("lease_boundary.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_unit(sample_work_unit(
            "wu_bound",
            "hackerone:b",
            "api.b.test",
            10.0,
            1_000,
        ))
        .await
        .expect("enqueue");

    // Leased at t=1000 for 60s -> expires at 1060.
    let u = store
        .lease_next_work_unit_at("worker-1", 60, 1_000)
        .await
        .expect("lease")
        .expect("unit");
    assert_eq!(u.lease_expires_at, Some(1_060));

    // Renewing 1s BEFORE expiry (t=1059) MUST succeed and extend expiry to 1119.
    store
        .renew_work_lease_at(
            "wu_bound",
            "worker-1",
            60,
            Some(r#"{"step":1}"#.into()),
            1_059,
        )
        .await
        .expect("renew before expiry must succeed");

    // Renewing at EXACT boundary (now == lease_expires_at == 1119) MUST FAIL.
    let exact_err = store
        .renew_work_lease_at("wu_bound", "worker-1", 60, None, 1_119)
        .await
        .expect_err("renew at exact expiry boundary must fail");
    assert!(matches!(exact_err, StoreError::Sqlite(_)));

    // Renewing AFTER expiry (t=1120) MUST FAIL.
    assert!(store
        .renew_work_lease_at("wu_bound", "worker-1", 60, None, 1_120)
        .await
        .is_err());

    // Reclaim at exact boundary t=1119 MUST requeue the expired lease.
    let stats = store
        .reclaim_expired_leases_at(1_119)
        .await
        .expect("reclaim");
    assert_eq!(stats.requeued, 1);
    assert_eq!(stats.dead_lettered, 0);
}

#[tokio::test]
async fn fenced_complete_and_fail_reject_stale_worker_after_reclaim_and_same_worker_re_lease() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("fencing.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_unit(sample_work_unit(
            "wu_fence",
            "hackerone:f",
            "api.f.test",
            25.0,
            1_000,
        ))
        .await
        .expect("enqueue");

    // Attempt 1 leased by worker-1.
    let l1 = store
        .lease_next_work_unit_at("worker-1", 30, 1_000)
        .await
        .expect("lease 1")
        .expect("u1");
    assert_eq!(l1.attempt_count, 1);

    // Expire and reclaim back to Queued.
    let reclaimed = store
        .reclaim_expired_leases_at(1_030)
        .await
        .expect("reclaim");
    assert_eq!(reclaimed.requeued, 1);

    // Stale worker-1 cannot complete or fail a reclaimed (Queued) unit!
    assert!(store
        .complete_work_unit_fenced("wu_fence", "worker-1", Some(1), None)
        .await
        .is_err());
    assert!(store
        .fail_work_unit_fenced("wu_fence", "worker-1", Some(1), true, None, None)
        .await
        .is_err());

    // Attempt 2 leased by worker-2.
    let l2 = store
        .lease_next_work_unit_at("worker-2", 30, 1_031)
        .await
        .expect("lease 2")
        .expect("u2");
    assert_eq!(l2.attempt_count, 2);

    // Stale worker-1 cannot clobber worker-2's active lease via complete/fail/finish!
    assert!(store
        .complete_work_unit_fenced("wu_fence", "worker-1", Some(1), None)
        .await
        .is_err());
    assert!(store
        .fail_work_unit_fenced("wu_fence", "worker-1", None, false, None, None)
        .await
        .is_err());
    assert!(store
        .finish_work_unit_fenced(
            "wu_fence",
            "worker-1",
            Some(2),
            WorkUnitStatus::PausedBackoff,
            Some(2_000),
            None,
        )
        .await
        .is_err());

    // Unit MUST still belong to worker-2 untouched.
    let still_w2 = store
        .get_work_unit("wu_fence")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(still_w2.status, WorkUnitStatus::Leased);
    assert_eq!(still_w2.leased_by.as_deref(), Some("worker-2"));

    // Worker-2 crashes; worker-1 itself re-leases attempt 3!
    let l3 = store
        .lease_next_work_unit_at("worker-1", 30, 1_065)
        .await
        .expect("lease 3")
        .expect("u3");
    assert_eq!(l3.attempt_count, 3);

    // Worker-1's OLD handle with expected_attempt=Some(1) MUST STILL FAIL!
    assert!(store
        .complete_work_unit_fenced("wu_fence", "worker-1", Some(1), None)
        .await
        .is_err());

    // Worker-1's CURRENT handle with expected_attempt=Some(3) MUST SUCCEED!
    store
        .complete_work_unit_fenced("wu_fence", "worker-1", Some(3), Some(r#"{"ok":3}"#.into()))
        .await
        .expect("current attempt fence succeeds");
    let done = store
        .get_work_unit("wu_fence")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(done.status, WorkUnitStatus::Completed);
    assert_eq!(done.checkpoint_json.as_deref(), Some(r#"{"ok":3}"#));
}

#[tokio::test]
async fn fenced_finish_rejects_already_terminal_units() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("fenced_terminal.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_t1", "hackerone:t", "revoked.t.test", 50.0, 1_000),
            sample_work_unit("wu_t2", "hackerone:t", "done.t.test", 40.0, 1_000),
        ])
        .await
        .expect("enqueue");

    let u1 = store
        .lease_next_work_unit_at("w1", 60, 1_000)
        .await
        .expect("l1")
        .expect("u1");
    assert_eq!(u1.work_id, "wu_t1");

    // Scope cancel turns wu_t1 terminal -> fenced completion MUST return Err.
    assert_eq!(
        store
            .cancel_scope_work("hackerone:t", Some("revoked.t.test"))
            .await
            .expect("cancel"),
        1
    );
    assert!(store
        .complete_work_unit_fenced("wu_t1", "w1", Some(1), None)
        .await
        .is_err());

    // Complete wu_t2 -> duplicate fenced completion MUST return Err.
    let u2 = store
        .lease_next_work_unit_at("w1", 60, 1_005)
        .await
        .expect("l2")
        .expect("u2");
    assert_eq!(u2.work_id, "wu_t2");
    store
        .complete_work_unit_fenced("wu_t2", "w1", Some(1), None)
        .await
        .expect("first complete");
    assert!(store
        .complete_work_unit_fenced("wu_t2", "w1", Some(1), None)
        .await
        .is_err());
}

#[tokio::test]
async fn finish_work_unit_rejects_invalid_target_statuses_and_unleased_units() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("invalid_transitions.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_unleased", "hackerone:inv", "a.inv.test", 20.0, 1_000),
            sample_work_unit("wu_cancel_q", "hackerone:inv", "b.inv.test", 10.0, 1_000),
        ])
        .await
        .expect("enqueue");

    // Cannot complete or fail an unleased Queued work unit.
    assert!(store.complete_work_unit("wu_unleased", None).await.is_err());
    assert!(store
        .fail_work_unit("wu_unleased", true, None, None)
        .await
        .is_err());
    assert!(store
        .finish_work_unit("wu_unleased", WorkUnitStatus::Completed, None, None)
        .await
        .is_err());

    // Cancelling an unleased Queued work unit via CancelledScopeRevoked IS allowed.
    store
        .finish_work_unit(
            "wu_cancel_q",
            WorkUnitStatus::CancelledScopeRevoked,
            None,
            None,
        )
        .await
        .expect("cancel queued unit allowed");
    assert_eq!(
        store
            .get_work_unit("wu_cancel_q")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::CancelledScopeRevoked
    );

    // Lease wu_unleased and verify non-finish target statuses are rejected!
    let leased = store
        .lease_next_work_unit_at("w1", 60, 1_000)
        .await
        .expect("lease")
        .expect("u");
    assert_eq!(leased.work_id, "wu_unleased");

    for bad_status in [
        WorkUnitStatus::Queued,
        WorkUnitStatus::Leased,
        WorkUnitStatus::Running,
    ] {
        assert!(
            store
                .finish_work_unit("wu_unleased", bad_status, None, None)
                .await
                .is_err(),
            "finish_work_unit must reject target status {bad_status:?}"
        );
        assert!(
            store
                .finish_work_unit_fenced("wu_unleased", "w1", Some(1), bad_status, None, None)
                .await
                .is_err(),
            "finish_work_unit_fenced must reject target status {bad_status:?}"
        );
    }
}

#[tokio::test]
async fn enqueue_work_units_rejects_zombie_leases_and_normalizes_exhausted_attempts() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("zombie_enqueue.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    // Zombie Leased without leased_by / lease_expires_at MUST fail.
    let mut zombie_leased = sample_work_unit("wu_z1", "hackerone:z", "z1.test", 10.0, 1_000);
    zombie_leased.status = WorkUnitStatus::Leased;
    assert!(store.enqueue_work_unit(zombie_leased).await.is_err());

    // Zombie Running without lease_expires_at MUST fail.
    let mut zombie_running = sample_work_unit("wu_z2", "hackerone:z", "z2.test", 10.0, 1_000);
    zombie_running.status = WorkUnitStatus::Running;
    zombie_running.leased_by = Some("w1".into());
    zombie_running.lease_expires_at = None;
    assert!(store.enqueue_work_unit(zombie_running).await.is_err());

    // Exhausted Queued and FailedRetryable units normalize immediately to FailedPermanent.
    let mut exhausted_q = sample_work_unit("wu_ex_q", "hackerone:z", "q.test", 99.0, 1_000);
    exhausted_q.attempt_count = 3;
    exhausted_q.max_attempts = 3;

    let mut exhausted_r = sample_work_unit("wu_ex_r", "hackerone:z", "r.test", 98.0, 1_000);
    exhausted_r.status = WorkUnitStatus::FailedRetryable;
    exhausted_r.attempt_count = 5;
    exhausted_r.max_attempts = 3;
    exhausted_r.resume_at_unix = Some(1_000);

    let inserted = store
        .enqueue_work_units(vec![exhausted_q, exhausted_r])
        .await
        .expect("enqueue exhausted");
    assert_eq!(inserted, 2);

    assert_eq!(
        store
            .get_work_unit("wu_ex_q")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::FailedPermanent
    );
    assert_eq!(
        store
            .get_work_unit("wu_ex_r")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::FailedPermanent
    );
    assert!(store
        .lease_next_work_unit_at("w1", 60, 2_000)
        .await
        .expect("lease")
        .is_none());
}

#[tokio::test]
async fn preempt_work_unit_and_paused_backoff_refund_attempt_at_max_attempts_and_preserve_checkpoint(
) {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("preempt.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_unit(sample_work_unit(
            "wu_preempt",
            "hackerone:p",
            "api.p.test",
            77.0,
            1_000,
        ))
        .await
        .expect("enqueue");

    // Exhaust 2 real failures so next lease is attempt 3 == max_attempts (3).
    for step in 1..=2_i64 {
        let u = store
            .lease_next_work_unit_at("w1", 60, 1_000 + step * 100)
            .await
            .expect("lease")
            .expect("u");
        assert_eq!(u.attempt_count, step as u32);
        let st = store
            .fail_work_unit("wu_preempt", true, None, None)
            .await
            .expect("fail");
        assert_eq!(st, WorkUnitStatus::FailedRetryable);
    }

    // Attempt 3 leased; worker writes newer progress checkpoint {"cursor":99}.
    let u3 = store
        .lease_next_work_unit_at("w1", 60, 1_500)
        .await
        .expect("lease 3")
        .expect("u3");
    assert_eq!(u3.attempt_count, 3);
    store
        .renew_work_lease_at(
            "wu_preempt",
            "w1",
            60,
            Some(r#"{"cursor":99}"#.into()),
            1_510,
        )
        .await
        .expect("renew with newer checkpoint");

    // Watchdog calls preempt_work_unit with checkpoint_json=None (must preserve {"cursor":99}
    // AND refund attempt_count from 3 -> 2!).
    let st = store
        .preempt_work_unit("wu_preempt", 2_000, None)
        .await
        .expect("preempt");
    assert_eq!(st, WorkUnitStatus::PausedBackoff);

    let paused = store
        .get_work_unit("wu_preempt")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(paused.attempt_count, 2);
    assert_eq!(paused.checkpoint_json.as_deref(), Some(r#"{"cursor":99}"#));
    assert_eq!(paused.resume_at_unix, Some(2_000));

    // Reclaim before resume_at MUST NOT dead-letter the paused unit.
    let reclaim = store
        .reclaim_expired_leases_at(1_900)
        .await
        .expect("reclaim");
    assert_eq!(reclaim.dead_lettered, 0);

    // Before resume_at (1999), not leasable.
    assert!(store
        .lease_next_work_unit_at("w2", 60, 1_999)
        .await
        .expect("before resume")
        .is_none());

    // At resume_at (2000), resumes cleanly at attempt 3 with checkpoint intact!
    let resumed = store
        .lease_next_work_unit_at("w2", 60, 2_000)
        .await
        .expect("resume")
        .expect("resumed unit");
    assert_eq!(resumed.attempt_count, 3);
    assert_eq!(resumed.checkpoint_json.as_deref(), Some(r#"{"cursor":99}"#));

    // Also verify StateStore::finish_work_unit(..., PausedBackoff, ...) refunds attempt too!
    store
        .finish_work_unit(
            "wu_preempt",
            WorkUnitStatus::PausedBackoff,
            Some(2_500),
            None,
        )
        .await
        .expect("state_store pause");
    let paused2 = store
        .get_work_unit("wu_preempt")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(paused2.attempt_count, 2);
    assert_eq!(paused2.status, WorkUnitStatus::PausedBackoff);
}

#[tokio::test]
async fn lease_priority_ordering_and_due_retryable_promotion() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("priority_order.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let mut u_retry_due = sample_work_unit("wu_retry_due", "hackerone:o", "a.o.test", 100.0, 100);
    u_retry_due.status = WorkUnitStatus::FailedRetryable;
    u_retry_due.resume_at_unix = Some(1_000);

    let mut u_retry_future =
        sample_work_unit("wu_retry_future", "hackerone:o", "b.o.test", 500.0, 100);
    u_retry_future.status = WorkUnitStatus::PausedBackoff;
    u_retry_future.resume_at_unix = Some(2_000);

    let u_tie_a = sample_work_unit("wu_tie_a", "hackerone:o", "c.o.test", 50.0, 100);
    let u_tie_b = sample_work_unit("wu_tie_b", "hackerone:o", "d.o.test", 50.0, 100);
    let u_tie_later = sample_work_unit("wu_tie_later", "hackerone:o", "e.o.test", 50.0, 105);

    store
        .enqueue_work_units(vec![
            u_tie_later,
            u_tie_b,
            u_tie_a,
            u_retry_future,
            u_retry_due,
        ])
        .await
        .expect("enqueue");

    // At t=1000, order MUST be: wu_retry_due (100), wu_tie_a (50,100,"wu_tie_a"),
    // wu_tie_b (50,100,"wu_tie_b"), wu_tie_later (50,105); wu_retry_future waits until t=2000.
    let order = ["wu_retry_due", "wu_tie_a", "wu_tie_b", "wu_tie_later"];
    for expected in order {
        let u = store
            .lease_next_work_unit_at("w1", 60, 1_000)
            .await
            .expect("lease")
            .expect("unit");
        assert_eq!(u.work_id, expected);
        store
            .complete_work_unit_fenced(&u.work_id, "w1", Some(1), None)
            .await
            .expect("complete leased unit");
    }
    assert!(store
        .lease_next_work_unit_at("w1", 60, 1_999)
        .await
        .expect("before future")
        .is_none());

    let future = store
        .lease_next_work_unit_at("w1", 60, 2_000)
        .await
        .expect("at future")
        .expect("future unit");
    assert_eq!(future.work_id, "wu_retry_future");
}

// =============================================================================
// Phase B Hardening: Scope Revocation, URL Normalization & Delta Events
// =============================================================================

#[tokio::test]
async fn scope_revocation_handles_uppercase_schemes_ws_wss_and_query_before_slash_urls() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("url_norm.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:urlnorm";
    let targets = [
        ("wu_upper_https", "HTTPS://EXCLUDED.ACME.TEST/v1/users"),
        ("wu_upper_http", "HTTP://EXCLUDED.ACME.TEST:8080/a"),
        ("wu_wss", "wss://excluded.acme.test/socket"),
        ("wu_ws", "ws://excluded.acme.test/live"),
        (
            "wu_query_no_slash_excl",
            "https://excluded.acme.test?next=/admin",
        ),
        ("wu_upper_admin_prefix", "HTTPS://APP.ACME.TEST/admin/panel"),
        (
            "wu_keep_query_only_slash",
            "https://app.acme.test?next=/admin",
        ),
    ];
    for (wid, target) in targets {
        store
            .enqueue_work_unit(sample_work_unit(wid, pid, target, 10.0, 1_000))
            .await
            .expect("enqueue");
    }

    let program = sample_program(
        pid,
        vec![sample_rule(
            "inc_all",
            "*.acme.test",
            AssetKind::WildcardDomain {
                base_domain: "acme.test".into(),
                include_apex: true,
            },
            "*.acme.test",
            false,
        )],
        vec![
            sample_rule(
                "exc_apex",
                "excluded.acme.test",
                AssetKind::ApexDomain {
                    domain: "excluded.acme.test".into(),
                },
                "excluded.acme.test",
                true,
            ),
            sample_rule(
                "exc_admin",
                "https://app.acme.test/admin",
                AssetKind::UrlPrefix {
                    scheme: Some("https".into()),
                    host: "app.acme.test".into(),
                    port: None,
                    path_prefix: "/admin".into(),
                },
                "https://app.acme.test/admin",
                true,
            ),
        ],
        2_000,
    );

    let swap = store
        .scope_snapshot_swap(program, vec![], vec![])
        .await
        .expect("swap");
    assert_eq!(swap.work_units_cancelled, 6);

    for cancelled in [
        "wu_upper_https",
        "wu_upper_http",
        "wu_wss",
        "wu_ws",
        "wu_query_no_slash_excl",
        "wu_upper_admin_prefix",
    ] {
        assert_eq!(
            store
                .get_work_unit(cancelled)
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::CancelledScopeRevoked,
            "{cancelled} must be cancelled"
        );
    }

    // `https://app.acme.test?next=/admin` has path `/` (NOT `/admin`) -> MUST remain Queued!
    assert_eq!(
        store
            .get_work_unit("wu_keep_query_only_slash")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::Queued
    );
}

#[tokio::test]
async fn scope_swap_detects_narrowed_include_same_rule_id_and_blocks_ast_fk_hypotheses() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("narrowed_include.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:narrow";
    let initial = sample_program(
        pid,
        vec![sample_rule(
            "r1",
            "*.narrow.test",
            AssetKind::WildcardDomain {
                base_domain: "narrow.test".into(),
                include_apex: true,
            },
            "*.narrow.test",
            false,
        )],
        vec![],
        1_000,
    );
    store
        .scope_snapshot_swap(initial, vec![], vec![])
        .await
        .expect("seed");

    let ast_staging = AssetRecord::deterministic_id(pid, "staging.narrow.test");
    let ast_api = AssetRecord::deterministic_id(pid, "api.narrow.test");
    for (aid, canon) in [
        (&ast_staging, "staging.narrow.test"),
        (&ast_api, "api.narrow.test"),
    ] {
        store
            .upsert_asset(AssetRecord {
                asset_id: aid.clone(),
                program_id: pid.into(),
                canonical_value: canon.into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 1_000,
                last_seen_at: 1_000,
                metadata_json: "{}".into(),
                updated_at: 1_000,
            })
            .await
            .expect("asset");
    }

    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_staging", pid, &ast_staging, 10.0, 1_000),
            sample_work_unit("wu_api", pid, &ast_api, 10.0, 1_000),
        ])
        .await
        .expect("enqueue");

    // Hypothesis targeting the `ast_*` FK asset ID directly!
    let mut hyp_ast = Hypothesis::new(pid, ast_staging.clone(), "CWE-639", 0.5, 8);
    hyp_ast.state = HypothesisState::Probing;
    store.upsert_hypothesis(hyp_ast.clone()).await.expect("hyp");

    // Narrow rule "r1" IN PLACE (EXACT SAME rule_id!) from *.narrow.test -> api.narrow.test.
    let narrowed = sample_program(
        pid,
        vec![sample_rule(
            "r1",
            "api.narrow.test",
            AssetKind::ApexDomain {
                domain: "api.narrow.test".into(),
            },
            "api.narrow.test",
            false,
        )],
        vec![],
        2_000,
    );
    let swap = store
        .scope_snapshot_swap(narrowed, vec![], vec![])
        .await
        .expect("narrow swap");
    assert_eq!(swap.work_units_cancelled, 1);
    assert_eq!(swap.assets_deactivated, 1);
    assert_eq!(swap.hypotheses_blocked, 1);

    assert_eq!(
        store
            .get_work_unit("wu_staging")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::CancelledScopeRevoked
    );
    assert_eq!(
        store
            .get_work_unit("wu_api")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::Queued
    );
    assert_eq!(
        store
            .get_hypothesis(&hyp_ast.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::BlockedCompliance
    );
}

#[tokio::test]
async fn crdt_program_sync_propagates_scope_revocation_across_shards() {
    let dir = TempDir::new().expect("tempdir");
    let s1_cfg = ShardConfig::new(0, 2).expect("0/2");
    let s2_cfg = ShardConfig::new(1, 2).expect("1/2");
    let sk1 = SigningKey::from_bytes(&[0x61_u8; 32]);
    let sk2 = SigningKey::from_bytes(&[0x62_u8; 32]);
    let trusted = vec![sk1.verifying_key(), sk2.verifying_key()];

    let store1 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("s1_rev.db"), PodProfile::Small2Gb).with_shard(s1_cfg),
    )
    .expect("s1");
    let store2 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("s2_rev.db"), PodProfile::Small2Gb).with_shard(s2_cfg),
    )
    .expect("s2");

    let pid = "hackerone:peer_rev";
    let base_prog = sample_program(
        pid,
        vec![sample_rule(
            "r1",
            "*.peer.test",
            AssetKind::WildcardDomain {
                base_domain: "peer.test".into(),
                include_apex: true,
            },
            "*.peer.test",
            false,
        )],
        vec![],
        1_000,
    );
    store1
        .scope_snapshot_swap(base_prog.clone(), vec![], vec![])
        .await
        .expect("s1 seed");
    store2
        .scope_snapshot_swap(base_prog, vec![], vec![])
        .await
        .expect("s2 seed");

    // On Shard 1, seed active assets, leased work unit, and probing hypothesis on revoked.peer.test.
    for target in ["revoked.peer.test", "keep.peer.test"] {
        store1
            .upsert_asset(AssetRecord {
                asset_id: AssetRecord::deterministic_id(pid, target),
                program_id: pid.into(),
                canonical_value: target.into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 1_000,
                last_seen_at: 1_000,
                metadata_json: "{}".into(),
                updated_at: 1_000,
            })
            .await
            .expect("asset");
    }
    store1
        .enqueue_work_units(vec![
            sample_work_unit("wu_rev", pid, "revoked.peer.test", 100.0, 1_000),
            sample_work_unit("wu_keep", pid, "keep.peer.test", 10.0, 1_000),
        ])
        .await
        .expect("enqueue");
    let leased = store1
        .lease_next_work_unit_at("w-s1", 120, 1_010)
        .await
        .expect("lease")
        .expect("wu_rev");
    assert_eq!(leased.work_id, "wu_rev");

    let mut hyp_rev = Hypothesis::new(pid, "https://revoked.peer.test/api", "CWE-79", 0.6, 8);
    hyp_rev.state = HypothesisState::Probing;
    store1
        .upsert_hypothesis(hyp_rev.clone())
        .await
        .expect("hyp");

    // Ensure Shard 2's scope swap timestamp is strictly newer than Shard 1's initial swap.
    tokio::time::sleep(Duration::from_millis(1100)).await;

    // Shard 2 receives exclusion for `revoked.peer.test` and syncs to Shard 1!
    let updated_prog = sample_program(
        pid,
        vec![sample_rule(
            "r1",
            "*.peer.test",
            AssetKind::WildcardDomain {
                base_domain: "peer.test".into(),
                include_apex: true,
            },
            "*.peer.test",
            false,
        )],
        vec![sample_rule(
            "exc_rev",
            "revoked.peer.test",
            AssetKind::ApexDomain {
                domain: "revoked.peer.test".into(),
            },
            "revoked.peer.test",
            true,
        )],
        2_000,
    );
    store2
        .scope_snapshot_swap(updated_prog, vec![], vec![])
        .await
        .expect("s2 exclude");

    let bundle = DeltaBundleExporter::new(store2.clone(), s2_cfg, sk2)
        .export_since(0)
        .await
        .expect("export s2");
    let importer1 = DeltaBundleImporter::new(store1.clone(), trusted);
    let rep1 = importer1
        .import_bundle(&bundle)
        .await
        .expect("import s2->s1");
    assert!(rep1.records_applied >= 1);

    // Shard 1 MUST have immediately cancelled work, deactivated asset, and blocked hypothesis!
    assert_eq!(
        store1
            .get_work_unit("wu_rev")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::CancelledScopeRevoked
    );
    assert_eq!(
        store1
            .get_work_unit("wu_keep")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::Queued
    );
    assert!(
        !store1
            .get_asset(pid, "revoked.peer.test")
            .await
            .expect("get")
            .expect("exists")
            .active
    );
    assert!(
        store1
            .get_asset(pid, "keep.peer.test")
            .await
            .expect("get")
            .expect("exists")
            .active
    );
    assert_eq!(
        store1
            .get_hypothesis(&hyp_rev.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::BlockedCompliance
    );

    // Re-importing the exact same bundle MUST be a pure idempotent no-op.
    let rep2 = importer1.import_bundle(&bundle).await.expect("re-import");
    assert_eq!(rep2.records_applied, 0);
}

#[tokio::test]
async fn insert_delta_events_and_list_delta_events_by_kinds_avoid_snapshot_bloat_and_starvation() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("delta_kinds.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:deltas";
    store
        .scope_snapshot_swap(sample_program(pid, vec![], vec![], 1_000), vec![], vec![])
        .await
        .expect("initial swap");
    assert_eq!(
        store
            .list_scope_snapshots(pid, 10)
            .await
            .expect("snaps")
            .len(),
        1
    );

    // Insert 3 older Chaos events via standalone insert_delta_events (plus a duplicate ID).
    let mut chaos_events = Vec::new();
    for i in 0..3_i64 {
        chaos_events.push(DeltaEvent {
            event_id: format!("evt_chaos_{i}"),
            program_id: pid.into(),
            kind: DeltaEventKind::ChaosSubdomainsChanged,
            canonical_key: format!("sub-{i}.d.test"),
            detail_json: "{}".into(),
            detected_at_unix: 1_000 + i,
        });
    }
    chaos_events.push(chaos_events[0].clone()); // duplicate event_id ignored
    let inserted_chaos = store
        .insert_delta_events(chaos_events)
        .await
        .expect("insert chaos");
    assert_eq!(inserted_chaos, 3);

    // Insert 60 newer JsBundleChanged events that would bury the Chaos events under plain LIMIT 10.
    let js_events: Vec<DeltaEvent> = (0..60_i64)
        .map(|i| DeltaEvent {
            event_id: format!("evt_js_{i}"),
            program_id: pid.into(),
            kind: DeltaEventKind::JsBundleChanged,
            canonical_key: format!("app-{i}.js"),
            detail_json: "{}".into(),
            detected_at_unix: 2_000 + i,
        })
        .collect();
    assert_eq!(
        store
            .insert_delta_events(js_events)
            .await
            .expect("insert js"),
        60
    );

    // Scope snapshots count MUST still be 1 (no duplicate snapshot bloat!).
    assert_eq!(
        store
            .list_scope_snapshots(pid, 10)
            .await
            .expect("snaps")
            .len(),
        1
    );

    // Plain list_delta_events(limit=10) only sees newest JsBundleChanged events.
    let recent = store
        .list_delta_events(Some(pid), 10)
        .await
        .expect("recent");
    assert_eq!(recent.len(), 10);
    assert!(recent
        .iter()
        .all(|e| e.kind == DeltaEventKind::JsBundleChanged));

    // SQL-filtered list_delta_events_by_kinds MUST find all 3 buried Chaos events!
    let found_chaos = store
        .list_delta_events_by_kinds(Some(pid), &[DeltaEventKind::ChaosSubdomainsChanged], 10)
        .await
        .expect("chaos by kinds");
    assert_eq!(found_chaos.len(), 3);
    assert_eq!(found_chaos[0].event_id, "evt_chaos_2");

    // Global (program_id = None), multi-kind, and empty kinds slice.
    let global_chaos = store
        .list_delta_events_by_kinds(None, &[DeltaEventKind::ChaosSubdomainsChanged], 10)
        .await
        .expect("global chaos");
    assert_eq!(global_chaos.len(), 3);
    assert!(store
        .list_delta_events_by_kinds(Some(pid), &[], 10)
        .await
        .expect("empty kinds")
        .is_empty());
}

// =============================================================================
// Phase B Hardening: 3-Shard All-6-Permutations CRDT Convergence & Security
// =============================================================================

fn sign_test_records_bundle(
    sk: &SigningKey,
    shard_index: u32,
    shard_total: u32,
    cursor_from: i64,
    cursor_to: i64,
    records: &[SyncDeltaRecord],
) -> SyncDeltaBundle {
    let lines: Vec<String> = records
        .iter()
        .map(|r| to_jcs_string(r).expect("jcs record"))
        .collect();
    let leaves: Vec<&[u8]> = lines.iter().map(|s| s.as_bytes()).collect();
    let merkle_b3 = hex::encode(merkle_root_v2_blake3(&leaves));
    let merkle_sha = hex::encode(merkle_root_v2_sha256(&leaves));
    let jsonl = lines.join("\n");
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(jsonl.as_bytes()).expect("gz write");
    let compressed = enc.finish().expect("gz finish");
    let compressed_b3 = blake3_hex(&compressed);

    #[derive(serde::Serialize)]
    struct SigPayload<'a> {
        domain: &'a str,
        schema: &'a str,
        source_shard_index: u32,
        source_shard_total: u32,
        cursor_from: i64,
        cursor_to: i64,
        record_count: u64,
        merkle_root_blake3: &'a str,
        merkle_root_sha256: &'a str,
        compressed_payload_blake3: &'a str,
    }
    let sp = SigPayload {
        domain: SYNC_DELTA_SIG_DOMAIN_STR,
        schema: SYNC_BUNDLE_SCHEMA,
        source_shard_index: shard_index,
        source_shard_total: shard_total,
        cursor_from,
        cursor_to,
        record_count: records.len() as u64,
        merkle_root_blake3: &merkle_b3,
        merkle_root_sha256: &merkle_sha,
        compressed_payload_blake3: &compressed_b3,
    };
    let mut sig_input = Vec::new();
    sig_input.extend_from_slice(SYNC_DELTA_SIG_DOMAIN);
    sig_input.extend_from_slice(&to_jcs_bytes(&sp).expect("jcs"));
    let sig = sk.sign(&sig_input);

    // Base64 encode using standard alphabet.
    const ALPH: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity(compressed.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < compressed.len() {
        let b0 = compressed[i];
        let b1 = if i + 1 < compressed.len() {
            compressed[i + 1]
        } else {
            0
        };
        let b2 = if i + 2 < compressed.len() {
            compressed[i + 2]
        } else {
            0
        };
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        b64.push(ALPH[((n >> 18) & 0x3f) as usize] as char);
        b64.push(ALPH[((n >> 12) & 0x3f) as usize] as char);
        b64.push(if i + 1 < compressed.len() {
            ALPH[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        b64.push(if i + 2 < compressed.len() {
            ALPH[(n & 0x3f) as usize] as char
        } else {
            '='
        });
        i += 3;
    }

    SyncDeltaBundle {
        schema: SYNC_BUNDLE_SCHEMA.to_owned(),
        source_shard_index: shard_index,
        source_shard_total: shard_total,
        cursor_from,
        cursor_to,
        record_count: records.len() as u64,
        merkle_root_blake3: merkle_b3,
        merkle_root_sha256: merkle_sha,
        compressed_jsonl_b64: b64,
        signature_ed25519_hex: Some(hex::encode(sig.to_bytes())),
        signer_pubkey_hex: Some(hex::encode(sk.verifying_key().to_bytes())),
    }
}

#[tokio::test]
async fn three_shard_all_six_permutations_finding_and_chaos_crdt_convergence() {
    let dir = TempDir::new().expect("tempdir");
    let sk_a = SigningKey::from_bytes(&[0x71_u8; 32]);
    let sk_b = SigningKey::from_bytes(&[0x72_u8; 32]);
    let sk_c = SigningKey::from_bytes(&[0x73_u8; 32]);
    let trusted = vec![
        sk_a.verifying_key(),
        sk_b.verifying_key(),
        sk_c.verifying_key(),
    ];

    let pid = "hackerone:perm3";
    let receipt_2 = OracleProofReceipt::from_verified_triplet(
        OracleKind::HttpDifferentialReplay,
        &ReplayTripletProof {
            positive_passes: 2,
            total_positive_attempts: 3,
            negative_control_rejected: true,
            scope_allowed: true,
            evidence_sha256: "1".repeat(64),
            transcript_blake3: "2".repeat(64),
            repro_recipe: "curl -sS https://perm.test/r2".into(),
        },
    )
    .expect("r2");
    let receipt_3 = OracleProofReceipt::from_verified_triplet(
        OracleKind::AuthzDifferentialReplay,
        &ReplayTripletProof {
            positive_passes: 3,
            total_positive_attempts: 3,
            negative_control_rejected: true,
            scope_allowed: true,
            evidence_sha256: "3".repeat(64),
            transcript_blake3: "4".repeat(64),
            repro_recipe: "curl -sS https://perm.test/r3".into(),
        },
    )
    .expect("r3");

    let mut f_a = sample_finding(
        "fk_perm",
        pid,
        "https://perm.test/a",
        FindingSeverity::Low,
        FindingStatus::Candidate,
        100,
        false,
    );
    f_a.first_seen_unix = 50;
    f_a.last_seen_unix = 100;
    f_a.title = "Title A".into();
    f_a.cwe_id = Some("CWE-1".into());
    f_a.cvss_score = Some(3.1);
    f_a.redacted_evidence = "evidence A".into();
    f_a.duplicate_risk = Some(DuplicateRiskScore {
        risk: 0.2,
        banner: "risk-a".into(),
        prior_art_matches: 1,
    });

    let mut f_b = sample_finding(
        "fk_perm",
        pid,
        "https://perm.test/b",
        FindingSeverity::High,
        FindingStatus::Corroborated,
        150,
        false,
    );
    f_b.first_seen_unix = 80;
    f_b.last_seen_unix = 150;
    f_b.title = "Title B (newest ts)".into();
    f_b.cwe_id = Some("CWE-89".into());
    f_b.cve_id = Some("CVE-2026-0001".into());
    f_b.cvss_score = Some(8.8);
    f_b.redacted_evidence = "evidence B newest".into();
    f_b.oracle_receipt = Some(receipt_2);
    f_b.duplicate_risk = None; // Highest updated_at has None -> must NOT break 3-way associativity!

    let mut f_c = sample_finding(
        "fk_perm",
        pid,
        "https://perm.test/c",
        FindingSeverity::Critical,
        FindingStatus::PendingHumanReview,
        300,
        false,
    );
    f_c.first_seen_unix = 70;
    f_c.last_seen_unix = 300;
    f_c.title = "Title C".into();
    f_c.cwe_id = Some("CWE-79".into());
    f_c.cvss_score = Some(9.8);
    f_c.redacted_evidence = "evidence C".into();
    f_c.oracle_receipt = Some(receipt_3.clone());
    f_c.duplicate_risk = Some(DuplicateRiskScore {
        risk: 0.75,
        banner: "risk-c".into(),
        prior_art_matches: 4,
    });

    // ChaosProgramState across 3 shards with disjoint + overlapping subdomain hashes!
    let ch_a = ChaosProgramState {
        program_id: pid.into(),
        chaos_name: "perm".into(),
        chaos_url: "https://chaos.test/perm.zip".into(),
        etag: Some("etag-a".into()),
        last_modified: None,
        last_updated: "2026-12-01T00:00:00Z".into(),
        last_count: 3,
        seen_hashes_zblob: encode_seen_hashes_zblob(&[10, 20, 30]).expect("z a"),
        updated_at: 100,
    };
    let ch_b = ChaosProgramState {
        program_id: pid.into(),
        chaos_name: "perm".into(),
        chaos_url: "https://chaos.test/perm.zip".into(),
        etag: Some("etag-b-newest".into()),
        last_modified: None,
        last_updated: "2026-12-02T00:00:00Z".into(),
        last_count: 3,
        seen_hashes_zblob: encode_seen_hashes_zblob(&[20, 40, 50]).expect("z b"),
        updated_at: 200,
    };
    let ch_c = ChaosProgramState {
        program_id: pid.into(),
        chaos_name: "perm".into(),
        chaos_url: "https://chaos.test/perm.zip".into(),
        etag: Some("etag-c".into()),
        last_modified: None,
        last_updated: "2026-12-01T12:00:00Z".into(),
        last_count: 2,
        seen_hashes_zblob: encode_seen_hashes_zblob(&[50, 60]).expect("z c"),
        updated_at: 150,
    };

    let bundles = [
        sign_test_records_bundle(
            &sk_a,
            0,
            3,
            0,
            2,
            &[
                SyncDeltaRecord::Finding {
                    finding: f_a,
                    updated_at: 100,
                },
                SyncDeltaRecord::ChaosProgramState(ch_a),
            ],
        ),
        sign_test_records_bundle(
            &sk_b,
            1,
            3,
            0,
            2,
            &[
                SyncDeltaRecord::Finding {
                    finding: f_b,
                    updated_at: 200,
                },
                SyncDeltaRecord::ChaosProgramState(ch_b),
            ],
        ),
        sign_test_records_bundle(
            &sk_c,
            2,
            3,
            0,
            2,
            &[
                SyncDeltaRecord::Finding {
                    finding: f_c,
                    updated_at: 150,
                },
                SyncDeltaRecord::ChaosProgramState(ch_c),
            ],
        ),
    ];

    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    let mut canonical_finding: Option<String> = None;
    let mut canonical_chaos: Option<(Option<String>, u64, i64, Vec<u64>)> = None;

    for (p_idx, perm) in perms.iter().enumerate() {
        let store = LodestoneStore::open(StoreConfig::new(
            dir.path().join(format!("perm_{p_idx}.db")),
            PodProfile::Small2Gb,
        ))
        .expect("open perm store");
        let imp = DeltaBundleImporter::new(store.clone(), trusted.clone());
        for &b_idx in perm {
            imp.import_bundle(&bundles[b_idx]).await.expect("import");
        }

        let f = store
            .get_finding("fk_perm")
            .await
            .expect("get finding")
            .expect("finding exists");
        assert_eq!(f.first_seen_unix, 50);
        assert_eq!(f.last_seen_unix, 300);
        assert_eq!(f.severity, FindingSeverity::Critical);
        assert_eq!(f.status, FindingStatus::PendingHumanReview);
        assert_eq!(f.title, "Title B (newest ts)");
        assert_eq!(f.cwe_id.as_deref(), Some("CWE-89"));
        assert_eq!(f.cve_id.as_deref(), Some("CVE-2026-0001"));
        assert_eq!(f.redacted_evidence, "evidence B newest");
        assert_eq!(f.oracle_receipt.as_ref(), Some(&receipt_3));
        assert!(f.duplicate_risk.is_some());

        let f_jcs = to_jcs_string(&f).expect("finding jcs");
        match &canonical_finding {
            None => canonical_finding = Some(f_jcs),
            Some(prev) => assert_eq!(
                prev, &f_jcs,
                "permutation {perm:?} diverged on Finding CRDT state!"
            ),
        }

        let ch = store
            .get_chaos_program_state(pid)
            .await
            .expect("get chaos")
            .expect("chaos exists");
        let hashes = decode_seen_hashes_zblob(&ch.seen_hashes_zblob).expect("decode hashes");
        assert_eq!(hashes, vec![10, 20, 30, 40, 50, 60]);
        assert_eq!(ch.last_count, 6);
        assert_eq!(ch.etag.as_deref(), Some("etag-b-newest"));
        assert_eq!(ch.updated_at, 200);

        let chaos_tuple = (ch.etag, ch.last_count, ch.updated_at, hashes);
        match &canonical_chaos {
            None => canonical_chaos = Some(chaos_tuple),
            Some(prev) => assert_eq!(
                prev, &chaos_tuple,
                "permutation {perm:?} diverged on ChaosProgramState CRDT state!"
            ),
        }
    }
}

#[tokio::test]
async fn three_shard_all_six_permutations_snapshots_watermarks_graph_and_hyp_edges_convergence() {
    let dir = TempDir::new().expect("tempdir");
    let sk_a = SigningKey::from_bytes(&[0x74_u8; 32]);
    let sk_b = SigningKey::from_bytes(&[0x75_u8; 32]);
    let sk_c = SigningKey::from_bytes(&[0x76_u8; 32]);
    let trusted = vec![
        sk_a.verifying_key(),
        sk_b.verifying_key(),
        sk_c.verifying_key(),
    ];
    let pid = "hackerone:perm_rest";

    let same_hash = blake3_hex(b"identical-content");
    let make_records = |tag: &str,
                        node_id: &str,
                        dist: u8,
                        hop: u8,
                        rel: &str,
                        created: i64,
                        updated: i64|
     -> Vec<SyncDeltaRecord> {
        vec![
            // Equal content_blake3 & equal updated_at (1000) -> full-JCS tie-break must converge!
            SyncDeltaRecord::AssetSnapshot(AssetSnapshot {
                snapshot_id: "as_tie".into(),
                program_id: pid.into(),
                asset_id: "a.test".into(),
                stage: Stage::HttpTlsFingerprint,
                content_blake3: same_hash.clone(),
                snapshot_json: format!(r#"{{"tag":"{tag}"}}"#),
                observed_at: 1_000,
                updated_at: 1_000,
            }),
            SyncDeltaRecord::ArtifactSnapshot(ArtifactSnapshot {
                snapshot_id: "art_tie".into(),
                program_id: pid.into(),
                origin: "https://a.test".into(),
                artifact_kind: "openapi".into(),
                content_blake3: same_hash.clone(),
                previous_blake3: None,
                diff_summary_json: format!(r#"{{"tag":"{tag}"}}"#),
                captured_at: 1_000,
                updated_at: 1_000,
            }),
            SyncDeltaRecord::StageWatermark(StageWatermark {
                program_id: pid.into(),
                asset_id: "a.test".into(),
                stage: Stage::CrawlAndArtifactDiff,
                content_blake3: same_hash.clone(),
                last_completed_at: 1_000,
                metadata_json: format!(r#"{{"tag":"{tag}"}}"#),
                updated_at: 1_000,
            }),
            // GraphNode with different node_ids (`gn_c`, `gn_a`, `gn_b`) -> all must converge to `gn_a`!
            SyncDeltaRecord::GraphNode {
                node: GraphNode {
                    node_id: node_id.into(),
                    program_id: pid.into(),
                    kind: "fqdn".into(),
                    canonical_key: "multi.test".into(),
                    scope_distance: dist,
                    hop_depth: hop,
                    metadata_json: format!(r#"{{"meta":"{tag}"}}"#),
                },
                updated_at: updated,
            },
            // HypothesisEdge with differing relation / created_at / updated_at.
            SyncDeltaRecord::HypothesisEdge(HypothesisEdge {
                parent_hypothesis_id: "h_parent".into(),
                child_hypothesis_id: "h_child".into(),
                relation: rel.into(),
                created_at: created,
                updated_at: updated,
            }),
        ]
    };

    let bundles = [
        sign_test_records_bundle(
            &sk_a,
            0,
            3,
            0,
            5,
            &make_records("alpha", "gn_c", 2, 1, "chains_to", 300, 1_100),
        ),
        sign_test_records_bundle(
            &sk_b,
            1,
            3,
            0,
            5,
            &make_records("beta", "gn_a", 1, 2, "enables_auth_bypass", 100, 1_300),
        ),
        sign_test_records_bundle(
            &sk_c,
            2,
            3,
            0,
            5,
            &make_records("gamma", "gn_b", 0, 0, "corroborates", 200, 1_200),
        ),
    ];

    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    let mut canonical: Option<String> = None;
    for (p_idx, perm) in perms.iter().enumerate() {
        let store = LodestoneStore::open(StoreConfig::new(
            dir.path().join(format!("rest_{p_idx}.db")),
            PodProfile::Small2Gb,
        ))
        .expect("open");
        let imp = DeltaBundleImporter::new(store.clone(), trusted.clone());
        for &b_idx in perm {
            imp.import_bundle(&bundles[b_idx]).await.expect("import");
        }

        let as_snap = store
            .list_asset_snapshots(pid, "a.test", 5)
            .await
            .expect("as");
        let art_snap = store
            .latest_artifact_snapshot(pid, "https://a.test", "openapi")
            .await
            .expect("art")
            .expect("exists");
        let wm = store
            .get_stage_watermark(pid, "a.test", Stage::CrawlAndArtifactDiff)
            .await
            .expect("wm")
            .expect("exists");
        let nodes = store.list_graph_nodes(pid, None).await.expect("nodes");
        let edges = store
            .list_hypothesis_edges("h_parent")
            .await
            .expect("edges");

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].node_id, "gn_a");
        assert_eq!(nodes[0].scope_distance, 0);
        assert_eq!(nodes[0].hop_depth, 0);
        assert_eq!(nodes[0].metadata_json, r#"{"meta":"beta"}"#);

        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].created_at, 100);
        assert_eq!(edges[0].updated_at, 1_300);
        assert_eq!(edges[0].relation, "enables_auth_bypass");

        let combined = to_jcs_string(&(&as_snap, &art_snap, &wm, &nodes, &edges)).expect("jcs");
        match &canonical {
            None => canonical = Some(combined),
            Some(prev) => assert_eq!(prev, &combined, "permutation {perm:?} diverged!"),
        }
    }
}

#[tokio::test]
async fn bandit_crdt_protects_local_shard_allows_transitive_relay_and_guards_float_overflow() {
    let dir = TempDir::new().expect("tempdir");
    let cfg_a = ShardConfig::new(0, 3).expect("0/3");
    let cfg_b = ShardConfig::new(1, 3).expect("1/3");
    let cfg_c = ShardConfig::new(2, 3).expect("2/3");
    let sk_a = SigningKey::from_bytes(&[0x81_u8; 32]);
    let sk_b = SigningKey::from_bytes(&[0x82_u8; 32]);
    let sk_c = SigningKey::from_bytes(&[0x83_u8; 32]);
    let trusted = vec![
        sk_a.verifying_key(),
        sk_b.verifying_key(),
        sk_c.verifying_key(),
    ];

    let store_a = LodestoneStore::open(
        StoreConfig::new(dir.path().join("ba.db"), PodProfile::Small2Gb).with_shard(cfg_a),
    )
    .expect("a");
    let store_b = LodestoneStore::open(
        StoreConfig::new(dir.path().join("bb.db"), PodProfile::Small2Gb).with_shard(cfg_b),
    )
    .expect("b");
    let store_c = LodestoneStore::open(
        StoreConfig::new(dir.path().join("bc.db"), PodProfile::Small2Gb).with_shard(cfg_c),
    )
    .expect("c");

    // Shard A applies positive + negative + NaN/Inf deltas (negatives clamped to 0 for alpha/beta).
    store_a
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "prog:s7".into(),
            alpha_delta: 2.0,
            beta_delta: 1.0,
            pulls_delta: 3,
            reward_delta: 15.0,
            lints_a_delta: vec![1.0, f64::NAN],
            lints_b_delta: vec![0.5, f64::INFINITY],
            updated_at: 1_000,
        })
        .await
        .expect("a1");
    store_a
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "prog:s7".into(),
            alpha_delta: -99.0,
            beta_delta: f64::NEG_INFINITY,
            pulls_delta: 0,
            reward_delta: 0.0,
            lints_a_delta: vec![],
            lints_b_delta: vec![],
            updated_at: 1_001,
        })
        .await
        .expect("a2");

    // Overflow test on a separate bandit key: f64::MAX + f64::MAX saturates cleanly to f64::MAX!
    store_a
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "prog:overflow".into(),
            alpha_delta: f64::MAX,
            beta_delta: 1.0,
            pulls_delta: 1,
            reward_delta: f64::MAX,
            lints_a_delta: vec![f64::MAX],
            lints_b_delta: vec![f64::MIN],
            updated_at: 1_002,
        })
        .await
        .expect("ov1");
    store_a
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "prog:overflow".into(),
            alpha_delta: f64::MAX,
            beta_delta: 1.0,
            pulls_delta: 1,
            reward_delta: f64::MAX,
            lints_a_delta: vec![f64::MAX],
            lints_b_delta: vec![f64::MIN],
            updated_at: 1_003,
        })
        .await
        .expect("ov2");
    let _ = store_a.flush_batched().await.expect("flush a");

    let ov = store_a
        .get_bandit_state("prog:overflow")
        .await
        .expect("get ov")
        .expect("exists");
    assert!(ov.alpha.is_finite() && ov.alpha == f64::MAX);
    assert!(ov.reward_sum.is_finite() && ov.reward_sum == f64::MAX);
    assert!(ov.lints_a[0].is_finite() && ov.lints_a[0] == f64::MAX);
    assert!(ov.lints_b[0].is_finite() && ov.lints_b[0] == f64::MIN);

    // Shard B updates its own bandit stats, imports A, and exports transitively to C!
    store_b
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "prog:s7".into(),
            alpha_delta: 4.0,
            beta_delta: 2.0,
            pulls_delta: 6,
            reward_delta: 30.0,
            lints_a_delta: vec![2.0, 3.0],
            lints_b_delta: vec![1.5, 2.5],
            updated_at: 1_010,
        })
        .await
        .expect("b1");
    let _ = store_b.flush_batched().await.expect("flush b");

    let exp_a = DeltaBundleExporter::new(store_a.clone(), cfg_a, sk_a)
        .export_since(0)
        .await
        .expect("exp a");
    DeltaBundleImporter::new(store_b.clone(), trusted.clone())
        .import_bundle(&exp_a)
        .await
        .expect("a->b");

    // Transitive relay B -> C MUST deliver BOTH shard 0/3 and shard 1/3 stats to C!
    let exp_b = DeltaBundleExporter::new(store_b.clone(), cfg_b, sk_b.clone())
        .export_since(0)
        .await
        .expect("exp b");
    DeltaBundleImporter::new(store_c.clone(), trusted.clone())
        .import_bundle(&exp_b)
        .await
        .expect("b->c");
    let c_state = store_c
        .get_bandit_state("prog:s7")
        .await
        .expect("get c")
        .expect("exists");
    assert_eq!(c_state.pulls, 9);
    assert!((c_state.alpha - 6.0).abs() < 1e-9);
    assert!((c_state.beta - 3.0).abs() < 1e-9);

    // Now forged peer B sends a signed bundle claiming `source_shard = "shard:0/3"` (Shard A's own!)
    // with inflated pulls = 999_999. Shard A MUST reject/skip overwriting its own local row!
    let forged = sign_test_records_bundle(
        &sk_b,
        1,
        3,
        0,
        99,
        &[SyncDeltaRecord::BanditShardStats(BanditShardContribution {
            bandit_key: "prog:s7".into(),
            source_shard: "shard:0/3".into(),
            alpha: 999_999.0,
            beta: 999_999.0,
            pulls: 999_999,
            reward_sum: 999_999.0,
            lints_a: vec![999.0],
            lints_b: vec![999.0],
            updated_at: 9_999_999,
        })],
    );
    let rep = DeltaBundleImporter::new(store_a.clone(), trusted)
        .import_bundle(&forged)
        .await
        .expect("import forged bundle");
    assert_eq!(rep.records_applied, 0);
    assert_eq!(rep.records_skipped, 1);

    let a_state = store_a
        .get_bandit_state("prog:s7")
        .await
        .expect("get a")
        .expect("exists");
    assert_eq!(a_state.pulls, 3);
    assert!((a_state.alpha - 2.0).abs() < 1e-9);
    let _ = sk_c;
}

#[tokio::test]
async fn sync_cursors_preserve_high_water_merkle_on_out_of_order_replay_and_pk_collisions_safe() {
    let dir = TempDir::new().expect("tempdir");
    let sk_b = SigningKey::from_bytes(&[0x85_u8; 32]);
    let trusted = vec![sk_b.verifying_key()];

    let store_a = LodestoneStore::open(StoreConfig::new(
        dir.path().join("cursor_a.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open a");

    // Pre-populate Asset and GraphNode with custom IDs to also exercise PK collision safety.
    store_a
        .upsert_asset(AssetRecord {
            asset_id: "custom_pk_1".into(),
            program_id: "hackerone:pk".into(),
            canonical_value: "alpha.pk.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 100,
            last_seen_at: 100,
            metadata_json: "{}".into(),
            updated_at: 100,
        })
        .await
        .expect("asset alpha");
    store_a
        .upsert_graph_node(GraphNode {
            node_id: "custom_gn_1".into(),
            program_id: "hackerone:pk".into(),
            kind: "fqdn".into(),
            canonical_key: "alpha.pk.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        })
        .await
        .expect("gn alpha");

    let bundle_old = sign_test_records_bundle(
        &sk_b,
        1,
        2,
        0,
        5,
        &[SyncDeltaRecord::Asset(AssetRecord {
            asset_id: "custom_pk_1".into(), // Same PK as alpha.pk.test, DIFFERENT canonical_value!
            program_id: "hackerone:pk".into(),
            canonical_value: "beta.pk.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 150,
            last_seen_at: 150,
            metadata_json: "{}".into(),
            updated_at: 150,
        })],
    );
    let bundle_new = sign_test_records_bundle(
        &sk_b,
        1,
        2,
        5,
        12,
        &[SyncDeltaRecord::GraphNode {
            node: GraphNode {
                node_id: "custom_gn_1".into(), // Same PK as alpha.pk.test, DIFFERENT canonical_key!
                program_id: "hackerone:pk".into(),
                kind: "fqdn".into(),
                canonical_key: "beta.pk.test".into(),
                scope_distance: 0,
                hop_depth: 0,
                metadata_json: "{}".into(),
            },
            updated_at: 200,
        }],
    );

    let imp = DeltaBundleImporter::new(store_a.clone(), trusted);
    // Import NEWER cursor_to=12 first, then OLDER cursor_to=5 out of order!
    imp.import_bundle(&bundle_new).await.expect("import new");
    imp.import_bundle(&bundle_old).await.expect("import old");

    let cursor = store_a
        .get_sync_cursor("shard:1/2")
        .await
        .expect("cursor")
        .expect("exists");
    assert_eq!(cursor.last_imported_seq, 12);
    assert_eq!(
        cursor.last_imported_merkle_blake3.as_deref(),
        Some(bundle_new.merkle_root_blake3.as_str()),
        "older out-of-order bundle MUST NOT overwrite newer merkle root!"
    );

    // Both PK-colliding Asset and GraphNode rows must coexist cleanly without constraint error!
    assert_eq!(
        store_a
            .list_assets("hackerone:pk", false, 10)
            .await
            .expect("assets")
            .len(),
        2
    );
    assert_eq!(
        store_a
            .list_graph_nodes("hackerone:pk", None)
            .await
            .expect("nodes")
            .len(),
        2
    );
}

#[tokio::test]
async fn finding_dedupe_updates_all_sql_columns_and_sanitizes_nonfinite_cvss() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("finding_cols.db");
    let store = LodestoneStore::open(StoreConfig::new(db_path.clone(), PodProfile::Small2Gb))
        .expect("open");

    let mut f1 = sample_finding(
        "fk_cols",
        "hackerone:fc",
        "https://fc.test/old",
        FindingSeverity::Low,
        FindingStatus::Candidate,
        100,
        false,
    );
    f1.title = "Initial Title".into();
    f1.cwe_id = None;
    f1.cve_id = None;
    f1.cvss_vector = None;
    f1.cvss_score = Some(f32::NAN);

    assert!(store.insert_finding_dedupe(f1).await.expect("ins 1"));

    tokio::time::sleep(Duration::from_millis(1100)).await;

    let mut f2 = sample_finding(
        "fk_cols",
        "hackerone:fc",
        "https://fc.test/new",
        FindingSeverity::Critical,
        FindingStatus::Corroborated,
        200,
        true,
    );
    f2.title = "Upgraded SQLi".into();
    f2.cwe_id = Some("CWE-89".into());
    f2.cve_id = Some("CVE-2026-9999".into());
    f2.cvss_vector = Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H".into());
    f2.cvss_score = Some(9.8);

    assert!(!store.insert_finding_dedupe(f2).await.expect("ins 2"));
    store.shutdown().await.expect("shutdown");

    let conn = Connection::open(&db_path).expect("open raw sqlite");
    type FindingColsRow = (
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<f64>,
        String,
        String,
    );
    let row: FindingColsRow = conn
        .query_row(
            "SELECT target_url, title, cwe_id, cve_id, cvss_vector, cvss_score, severity, status \
             FROM findings WHERE finding_key = 'fk_cols'",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                ))
            },
        )
        .expect("query raw finding columns");
    assert_eq!(row.0, "https://fc.test/new");
    assert_eq!(row.1, "Upgraded SQLi");
    assert_eq!(row.2.as_deref(), Some("CWE-89"));
    assert_eq!(row.3.as_deref(), Some("CVE-2026-9999"));
    assert_eq!(
        row.4.as_deref(),
        Some("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    );
    assert!((row.5.expect("cvss") - 9.8).abs() < 1e-4);
    assert_eq!(row.6, "critical");
    assert_eq!(row.7, "corroborated");
}

// =============================================================================
// Phase B Hardening: Query Limits, Shutdown/Drop, Full API & EXPLAIN QUERY PLAN
// =============================================================================

#[tokio::test]
async fn limit_zero_and_usize_max_clamping_across_all_paginated_queries() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("limits.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:lim";
    store
        .scope_snapshot_swap(
            sample_program(pid, vec![], vec![], 1_000),
            vec![DeltaEvent {
                event_id: "evt_lim_1".into(),
                program_id: pid.into(),
                kind: DeltaEventKind::NewRouteAdded,
                canonical_key: "/v1".into(),
                detail_json: "{}".into(),
                detected_at_unix: 1_000,
            }],
            vec![],
        )
        .await
        .expect("swap");
    store
        .enqueue_work_unit(sample_work_unit("wu_lim", pid, "a.lim.test", 1.0, 1_000))
        .await
        .expect("wu");
    store
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "a.lim.test"),
            program_id: pid.into(),
            canonical_value: "a.lim.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 1_000,
            last_seen_at: 1_000,
            metadata_json: "{}".into(),
            updated_at: 1_000,
        })
        .await
        .expect("asset");
    store
        .enqueue_asset_snapshot(AssetSnapshot {
            snapshot_id: "as_lim".into(),
            program_id: pid.into(),
            asset_id: "a.lim.test".into(),
            stage: Stage::HttpTlsFingerprint,
            content_blake3: blake3_hex(b"lim"),
            snapshot_json: "{}".into(),
            observed_at: 1_000,
            updated_at: 1_000,
        })
        .await
        .expect("as");
    store
        .insert_finding_dedupe(sample_finding(
            "fk_lim",
            pid,
            "https://a.lim.test",
            FindingSeverity::Low,
            FindingStatus::Candidate,
            1_000,
            false,
        ))
        .await
        .expect("finding");
    store
        .upsert_hypothesis(Hypothesis::new(pid, "https://a.lim.test", "CWE-79", 0.2, 8))
        .await
        .expect("hyp");
    store
        .enqueue_calibration_sample(CalibrationSample {
            sample_id: "cal_lim".into(),
            decision_id: "dec_lim".into(),
            tier_used: 1,
            task: "next_stage".into(),
            predicted_prob: 0.5,
            baseline_prob: 0.5,
            observed_outcome: Some(true),
            ttfvb_secs: None,
            pod_secs_saved: 0.0,
            recorded_at: 1_000,
            updated_at: 1_000,
        })
        .await
        .expect("cal");
    store
        .enqueue_audit_log(AuditLogEntry {
            audit_id: "aud_lim".into(),
            event_type: "t".into(),
            program_id: Some(pid.into()),
            actor: "a".into(),
            summary: "s".into(),
            detail_json: "{}".into(),
            recorded_at: 1_000,
        })
        .await
        .expect("aud");
    let _ = store.flush_batched().await.expect("flush");

    // limit = 0 MUST return empty Vec across ALL paginated list_* methods!
    assert!(store
        .list_scope_snapshots(pid, 0)
        .await
        .expect("ss 0")
        .is_empty());
    assert!(store
        .list_delta_events(Some(pid), 0)
        .await
        .expect("de 0")
        .is_empty());
    assert!(store
        .list_delta_events_by_kinds(Some(pid), &[DeltaEventKind::NewRouteAdded], 0)
        .await
        .expect("dek 0")
        .is_empty());
    assert!(store
        .list_work_units(Some(pid), None, 0)
        .await
        .expect("wu 0")
        .is_empty());
    assert!(store
        .list_assets(pid, false, 0)
        .await
        .expect("a 0")
        .is_empty());
    assert!(store
        .list_asset_snapshots(pid, "a.lim.test", 0)
        .await
        .expect("as 0")
        .is_empty());
    assert!(store
        .list_findings(Some(pid), None, 0)
        .await
        .expect("f 0")
        .is_empty());
    assert!(store
        .list_hypotheses(pid, None, 0)
        .await
        .expect("h 0")
        .is_empty());
    assert!(store
        .list_calibration_samples(None, 0)
        .await
        .expect("c 0")
        .is_empty());
    assert!(store
        .list_audit_log(Some(pid), 0)
        .await
        .expect("au 0")
        .is_empty());

    // limit = usize::MAX MUST clamp cleanly to MAX_QUERY_LIMIT (NEVER SQLite LIMIT -1!).
    assert_eq!(MAX_QUERY_LIMIT, 10_000);
    assert_eq!(
        store
            .list_scope_snapshots(pid, usize::MAX)
            .await
            .expect("ss max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_delta_events(Some(pid), usize::MAX)
            .await
            .expect("de max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_delta_events_by_kinds(Some(pid), &[DeltaEventKind::NewRouteAdded], usize::MAX)
            .await
            .expect("dek max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_work_units(Some(pid), None, usize::MAX)
            .await
            .expect("wu max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_assets(pid, false, usize::MAX)
            .await
            .expect("a max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_asset_snapshots(pid, "a.lim.test", usize::MAX)
            .await
            .expect("as max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_findings(Some(pid), None, usize::MAX)
            .await
            .expect("f max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_hypotheses(pid, None, usize::MAX)
            .await
            .expect("h max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_calibration_samples(None, usize::MAX)
            .await
            .expect("c max")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_audit_log(Some(pid), usize::MAX)
            .await
            .expect("au max")
            .len(),
        1
    );
}

#[tokio::test]
async fn drop_store_flushes_pending_batched_writes_and_concurrent_shutdown_is_safe() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("drop_flush.db");

    {
        let cfg = StoreConfig::new(db_path.clone(), PodProfile::Small2Gb)
            .with_batch_max_ops(1_000)
            .with_batch_flush_interval(Duration::from_secs(60));
        let store = LodestoneStore::open(cfg).expect("open 1");
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: "aud_drop_1".into(),
                event_type: "drop_test".into(),
                program_id: None,
                actor: "test".into(),
                summary: "must persist on drop".into(),
                detail_json: "{}".into(),
                recorded_at: 1_700_000_001,
            })
            .await
            .expect("enqueue audit");
        store
            .enqueue_stage_watermark(StageWatermark {
                program_id: "hackerone:drop".into(),
                asset_id: "a.drop.test".into(),
                stage: Stage::PassiveRecon,
                content_blake3: blake3_hex(b"drop"),
                last_completed_at: 1_700_000_002,
                metadata_json: "{}".into(),
                updated_at: 1_700_000_002,
            })
            .await
            .expect("enqueue wm");
        // Drop WITHOUT calling flush_batched() or shutdown()!
    }

    // Reopen DB and verify Drop cleanly drained and committed all buffered batched writes!
    let store2 =
        LodestoneStore::open(StoreConfig::new(db_path, PodProfile::Small2Gb)).expect("reopen");
    let audits = store2.list_audit_log(None, 10).await.expect("list audits");
    assert_eq!(audits.len(), 1);
    assert_eq!(audits[0].audit_id, "aud_drop_1");
    assert!(store2
        .get_stage_watermark("hackerone:drop", "a.drop.test", Stage::PassiveRecon)
        .await
        .expect("wm")
        .is_some());

    // Concurrent shutdown calls must BOTH succeed cleanly without race or deadlock!
    let s2a = store2.clone();
    let s2b = store2.clone();
    let (r1, r2) = tokio::join!(s2a.shutdown(), s2b.shutdown());
    r1.expect("shutdown 1");
    r2.expect("shutdown 2");

    // Subsequent calls after shutdown return ActorClosed.
    assert!(matches!(
        store2.list_programs().await,
        Err(StoreError::ActorClosed)
    ));
}

#[tokio::test]
async fn all_remaining_public_store_methods_end_to_end() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("all_methods.db");
    let cfg = StoreConfig::new(db_path.clone(), PodProfile::Standard4Gb);
    let store = LodestoneStore::open(cfg).expect("open");

    // 1. config() and current_sync_seq()
    assert_eq!(store.config().db_path, db_path);
    assert_eq!(store.config().profile, PodProfile::Standard4Gb);
    let seq0 = store.current_sync_seq().await.expect("seq0");

    let pid = "hackerone:fullapi";
    store
        .enqueue_work_units(vec![
            sample_work_unit("wu_f1", pid, "a.f.test", 20.0, 1_000),
            sample_work_unit("wu_f2", "hackerone:other", "b.f.test", 10.0, 1_000),
        ])
        .await
        .expect("enqueue");

    // 2. list_work_units across all 4 filter combinations
    assert_eq!(
        store
            .list_work_units(Some(pid), Some(WorkUnitStatus::Queued), 10)
            .await
            .expect("ps")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_work_units(Some(pid), None, 10)
            .await
            .expect("p")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_work_units(None, Some(WorkUnitStatus::Queued), 10)
            .await
            .expect("s")
            .len(),
        2
    );
    assert_eq!(
        store
            .list_work_units(None, None, 10)
            .await
            .expect("all")
            .len(),
        2
    );

    // 3. list_assets (active_only = true and false)
    store
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "active.f.test"),
            program_id: pid.into(),
            canonical_value: "active.f.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 100,
            last_seen_at: 200,
            metadata_json: "{}".into(),
            updated_at: 200,
        })
        .await
        .expect("a1");
    store
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "inactive.f.test"),
            program_id: pid.into(),
            canonical_value: "inactive.f.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: false,
            first_seen_at: 100,
            last_seen_at: 150,
            metadata_json: "{}".into(),
            updated_at: 150,
        })
        .await
        .expect("a2");
    assert_eq!(
        store.list_assets(pid, true, 10).await.expect("act").len(),
        1
    );
    assert_eq!(
        store.list_assets(pid, false, 10).await.expect("all").len(),
        2
    );

    // 4. enqueue_asset_snapshot & list_asset_snapshots
    store
        .enqueue_asset_snapshot(AssetSnapshot {
            snapshot_id: "as_1".into(),
            program_id: pid.into(),
            asset_id: "active.f.test".into(),
            stage: Stage::HttpTlsFingerprint,
            content_blake3: blake3_hex(b"s1"),
            snapshot_json: r#"{"v":1}"#.into(),
            observed_at: 100,
            updated_at: 100,
        })
        .await
        .expect("as1");
    store
        .enqueue_asset_snapshot(AssetSnapshot {
            snapshot_id: "as_2".into(),
            program_id: pid.into(),
            asset_id: "active.f.test".into(),
            stage: Stage::HttpTlsFingerprint,
            content_blake3: blake3_hex(b"s2"),
            snapshot_json: r#"{"v":2}"#.into(),
            observed_at: 200,
            updated_at: 200,
        })
        .await
        .expect("as2");

    // 5. enqueue_artifact_snapshot & latest_artifact_snapshot
    store
        .enqueue_artifact_snapshot(ArtifactSnapshot {
            snapshot_id: "art_1".into(),
            program_id: pid.into(),
            origin: "https://active.f.test".into(),
            artifact_kind: "graphql".into(),
            content_blake3: blake3_hex(b"g1"),
            previous_blake3: None,
            diff_summary_json: "{}".into(),
            captured_at: 100,
            updated_at: 100,
        })
        .await
        .expect("art1");
    store
        .enqueue_artifact_snapshot(ArtifactSnapshot {
            snapshot_id: "art_2".into(),
            program_id: pid.into(),
            origin: "https://active.f.test".into(),
            artifact_kind: "graphql".into(),
            content_blake3: blake3_hex(b"g2"),
            previous_blake3: Some(blake3_hex(b"g1")),
            diff_summary_json: r#"{"added":1}"#.into(),
            captured_at: 200,
            updated_at: 200,
        })
        .await
        .expect("art2");

    // 6. enqueue_stage_watermark & get_stage_watermark
    store
        .enqueue_stage_watermark(StageWatermark {
            program_id: pid.into(),
            asset_id: "active.f.test".into(),
            stage: Stage::PortInventory,
            content_blake3: blake3_hex(b"ports"),
            last_completed_at: 300,
            metadata_json: "{}".into(),
            updated_at: 300,
        })
        .await
        .expect("wm");

    // 7. enqueue_graph_node & enqueue_graph_edge (batched path!)
    store
        .enqueue_graph_node(GraphNode {
            node_id: "gn_b1".into(),
            program_id: pid.into(),
            kind: "fqdn".into(),
            canonical_key: "active.f.test".into(),
            scope_distance: 0,
            hop_depth: 0,
            metadata_json: "{}".into(),
        })
        .await
        .expect("gn1");
    store
        .enqueue_graph_node(GraphNode {
            node_id: "gn_b2".into(),
            program_id: pid.into(),
            kind: "ip".into(),
            canonical_key: "198.51.100.10".into(),
            scope_distance: 0,
            hop_depth: 1,
            metadata_json: "{}".into(),
        })
        .await
        .expect("gn2");
    store
        .enqueue_graph_edge(GraphEdge {
            src_node_id: "gn_b1".into(),
            dst_node_id: "gn_b2".into(),
            relation: "RESOLVES_TO".into(),
            weight_millis: 100,
        })
        .await
        .expect("ge");

    // 8. list_chaos_program_states
    store
        .swap_chaos_program_state(ChaosProgramState {
            program_id: pid.into(),
            chaos_name: "fullapi".into(),
            chaos_url: "https://chaos.test/fullapi.zip".into(),
            etag: Some("e1".into()),
            last_modified: None,
            last_updated: "2026-12-30T00:00:00Z".into(),
            last_count: 1,
            seen_hashes_zblob: encode_seen_hashes_zblob(&[42]).expect("zb"),
            updated_at: 300,
        })
        .await
        .expect("chaos");

    // 9. list_calibration_samples (task & all)
    store
        .enqueue_calibration_sample(CalibrationSample {
            sample_id: "c1".into(),
            decision_id: "d1".into(),
            tier_used: 1,
            task: "fp_filter".into(),
            predicted_prob: 0.8,
            baseline_prob: 0.5,
            observed_outcome: Some(true),
            ttfvb_secs: Some(5.0),
            pod_secs_saved: 1.0,
            recorded_at: 100,
            updated_at: 100,
        })
        .await
        .expect("c1");
    store
        .enqueue_calibration_sample(CalibrationSample {
            sample_id: "c2".into(),
            decision_id: "d2".into(),
            tier_used: 2,
            task: "next_stage".into(),
            predicted_prob: 0.6,
            baseline_prob: 0.5,
            observed_outcome: None,
            ttfvb_secs: None,
            pod_secs_saved: 0.0,
            recorded_at: 200,
            updated_at: 200,
        })
        .await
        .expect("c2");

    // 10. list_bandit_states
    store
        .enqueue_bandit_update(BanditShardDelta {
            bandit_key: "k1".into(),
            alpha_delta: 1.0,
            beta_delta: 1.0,
            pulls_delta: 1,
            reward_delta: 5.0,
            lints_a_delta: vec![1.0],
            lints_b_delta: vec![0.5],
            updated_at: 100,
        })
        .await
        .expect("b1");

    // 11. latest_jepa_checkpoint
    store
        .enqueue_jepa_checkpoint(JepaCheckpointRecord {
            checkpoint_id: "cp_10".into(),
            model_version: "lejepa-v1".into(),
            step_count: 10,
            loss_ema: 0.5,
            crc32: 111,
            weights_zblob: vec![1, 2, 3],
            metrics_json: "{}".into(),
            created_at: 100,
            updated_at: 100,
        })
        .await
        .expect("cp10");
    store
        .enqueue_jepa_checkpoint(JepaCheckpointRecord {
            checkpoint_id: "cp_25".into(),
            model_version: "lejepa-v1".into(),
            step_count: 25,
            loss_ema: 0.25,
            crc32: 222,
            weights_zblob: vec![4, 5, 6],
            metrics_json: "{}".into(),
            created_at: 200,
            updated_at: 200,
        })
        .await
        .expect("cp25");

    let _ = store.flush_batched().await.expect("flush");

    // Verify all getters & listers!
    let snaps = store
        .list_asset_snapshots(pid, "active.f.test", 10)
        .await
        .expect("snaps");
    assert_eq!(snaps.len(), 2);
    assert_eq!(snaps[0].snapshot_id, "as_2");

    let art = store
        .latest_artifact_snapshot(pid, "https://active.f.test", "graphql")
        .await
        .expect("art")
        .expect("exists");
    assert_eq!(art.snapshot_id, "art_2");

    assert!(store
        .get_stage_watermark(pid, "active.f.test", Stage::PortInventory)
        .await
        .expect("wm")
        .is_some());
    assert_eq!(
        store.list_graph_nodes(pid, None).await.expect("gn").len(),
        2
    );
    assert_eq!(store.list_graph_edges(pid).await.expect("ge").len(), 1);
    assert_eq!(
        store.list_chaos_program_states().await.expect("ch").len(),
        1
    );
    assert_eq!(
        store
            .list_calibration_samples(Some("fp_filter"), 10)
            .await
            .expect("cal1")
            .len(),
        1
    );
    assert_eq!(
        store
            .list_calibration_samples(None, 10)
            .await
            .expect("cal_all")
            .len(),
        2
    );
    assert_eq!(store.list_bandit_states().await.expect("bandits").len(), 1);
    assert_eq!(
        store
            .latest_jepa_checkpoint()
            .await
            .expect("jepa")
            .expect("exists")
            .checkpoint_id,
        "cp_25"
    );

    // 12. list_sync_cursors via export_incremental
    let sk = SigningKey::from_bytes(&[0x91_u8; 32]);
    let exp = DeltaBundleExporter::new(store.clone(), ShardConfig::new(0, 2).expect("0/2"), sk);
    let _ = exp.export_incremental("shard:1/2").await.expect("exp peer");
    let cursors = store.list_sync_cursors().await.expect("cursors");
    assert_eq!(cursors.len(), 1);
    assert_eq!(cursors[0].peer_id, "shard:1/2");
    assert!(store.current_sync_seq().await.expect("seq1") > seq0);
}

#[tokio::test]
async fn explain_query_plan_verifies_zero_full_scans_and_zero_temp_btrees_on_all_hot_queries() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("eqp.db");
    let store = LodestoneStore::open(StoreConfig::new(db_path.clone(), PodProfile::Standard4Gb))
        .expect("open");

    // Seed realistic multi-program / multi-status rows across ALL tables so SQLite's query
    // planner has non-trivial row statistics after `ANALYZE;` (not empty-table fallback plans!).
    for p_idx in 0..8_i64 {
        let pid = if p_idx == 0 {
            "p".to_owned()
        } else {
            format!("prog_{p_idx}")
        };
        let mut prog = sample_program(&pid, vec![], vec![], 1_000 + p_idx);
        prog.active = p_idx % 2 == 0;
        let deltas = vec![
            DeltaEvent {
                event_id: format!("ev_{p_idx}_a"),
                program_id: pid.clone(),
                kind: DeltaEventKind::ChaosSubdomainsChanged,
                canonical_key: format!("sub-{p_idx}.test"),
                detail_json: "{}".into(),
                detected_at_unix: 1_000 + p_idx,
            },
            DeltaEvent {
                event_id: format!("ev_{p_idx}_b"),
                program_id: pid.clone(),
                kind: DeltaEventKind::JsBundleChanged,
                canonical_key: format!("app-{p_idx}.js"),
                detail_json: "{}".into(),
                detected_at_unix: 2_000 + p_idx,
            },
        ];
        store
            .scope_snapshot_swap(prog, deltas, vec![])
            .await
            .expect("seed prog");

        let mut units = Vec::new();
        for w in 0..16_i64 {
            let mut wu = sample_work_unit(
                &format!("wu_{p_idx}_{w}"),
                &pid,
                &format!("a-{p_idx}-{w}.test"),
                (w * 10 + p_idx) as f64,
                1_000 + w,
            );
            match w % 4 {
                0 => wu.status = WorkUnitStatus::Queued,
                1 => {
                    wu.status = WorkUnitStatus::Leased;
                    wu.leased_by = Some("w1".into());
                    wu.lease_expires_at = Some(900 + w * 20);
                }
                2 => {
                    wu.status = WorkUnitStatus::FailedRetryable;
                    wu.resume_at_unix = Some(950 + w * 10);
                }
                _ => {
                    wu.status = WorkUnitStatus::PausedBackoff;
                    wu.resume_at_unix = Some(1_100 + w * 10);
                }
            }
            units.push(wu);
        }
        store.enqueue_work_units(units).await.expect("seed wu");

        for a in 0..6_i64 {
            let canon = format!("a-{p_idx}-{a}.test");
            let aid = AssetRecord::deterministic_id(&pid, &canon);
            store
                .upsert_asset(AssetRecord {
                    asset_id: aid.clone(),
                    program_id: pid.clone(),
                    canonical_value: canon,
                    asset_kind: "fqdn".into(),
                    scope_distance: (a % 2) as u8,
                    hop_depth: 0,
                    active: a % 2 == 0,
                    first_seen_at: 1_000,
                    last_seen_at: 1_000 + a,
                    metadata_json: "{}".into(),
                    updated_at: 1_000 + a,
                })
                .await
                .expect("seed asset");
            store
                .enqueue_asset_snapshot(AssetSnapshot {
                    snapshot_id: format!("as_{p_idx}_{a}"),
                    program_id: pid.clone(),
                    asset_id: aid.clone(),
                    stage: Stage::HttpTlsFingerprint,
                    content_blake3: blake3_hex(format!("as:{p_idx}:{a}").as_bytes()),
                    snapshot_json: "{}".into(),
                    observed_at: 1_000 + a,
                    updated_at: 1_000 + a,
                })
                .await
                .expect("seed as");
            store
                .enqueue_artifact_snapshot(ArtifactSnapshot {
                    snapshot_id: format!("art_{p_idx}_{a}"),
                    program_id: pid.clone(),
                    origin: "o".into(),
                    artifact_kind: "k".into(),
                    content_blake3: blake3_hex(format!("art:{p_idx}:{a}").as_bytes()),
                    previous_blake3: None,
                    diff_summary_json: "{}".into(),
                    captured_at: 1_000 + a,
                    updated_at: 1_000 + a,
                })
                .await
                .expect("seed art");
            store
                .enqueue_stage_watermark(StageWatermark {
                    program_id: pid.clone(),
                    asset_id: aid,
                    stage: Stage::PassiveRecon,
                    content_blake3: blake3_hex(b"wm"),
                    last_completed_at: 1_000 + a,
                    metadata_json: "{}".into(),
                    updated_at: 1_000 + a,
                })
                .await
                .expect("seed wm");
        }

        for f in 0..4_i64 {
            let st = if f % 2 == 0 {
                FindingStatus::Corroborated
            } else {
                FindingStatus::Candidate
            };
            store
                .insert_finding_dedupe(sample_finding(
                    &format!("fk_{p_idx}_{f}"),
                    &pid,
                    &format!("https://a-{p_idx}-{f}.test/api"),
                    FindingSeverity::High,
                    st,
                    1_000 + f,
                    f % 2 == 0,
                ))
                .await
                .expect("seed finding");

            let mut hyp = Hypothesis::new(
                &pid,
                format!("https://a-{p_idx}-{f}.test/api"),
                "CWE-79",
                0.2 + f as f64 * 0.1,
                8,
            );
            hyp.state = if f % 2 == 0 {
                HypothesisState::Probing
            } else {
                HypothesisState::Candidate
            };
            store.upsert_hypothesis(hyp).await.expect("seed hyp");
        }

        store
            .upsert_graph_node(GraphNode {
                node_id: format!("gn_{p_idx}"),
                program_id: pid.clone(),
                kind: "fqdn".into(),
                canonical_key: format!("g-{p_idx}.test"),
                scope_distance: (p_idx % 2) as u8,
                hop_depth: 0,
                metadata_json: "{}".into(),
            })
            .await
            .expect("seed gn");
        store
            .upsert_graph_edge(GraphEdge {
                src_node_id: format!("gn_{p_idx}"),
                dst_node_id: format!("gn_{}", (p_idx + 1) % 8),
                relation: "RESOLVES_TO".into(),
                weight_millis: 100,
            })
            .await
            .expect("seed ge");
        store
            .swap_chaos_program_state(ChaosProgramState {
                program_id: pid.clone(),
                chaos_name: format!("ch_{p_idx}"),
                chaos_url: "https://chaos.test/x.zip".into(),
                etag: None,
                last_modified: None,
                last_updated: "2026-12-30T00:00:00Z".into(),
                last_count: 1,
                seen_hashes_zblob: encode_seen_hashes_zblob(&[p_idx as u64 + 1]).expect("zb"),
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed chaos");
        store
            .upsert_stack_cwe_prior(StackCwePrior {
                stack_fingerprint: if p_idx < 4 {
                    "fp".into()
                } else {
                    format!("fp_{p_idx}")
                },
                cwe_id: format!("CWE-{p_idx}"),
                alpha: 2.0,
                beta: 1.0,
                sample_count: 3,
                prior_prob: 0.6 + p_idx as f64 * 0.01,
                metadata_json: "{}".into(),
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed prior");
        store
            .upsert_latent_prototype(LatentPrototype {
                prototype_id: format!("proto_{p_idx}"),
                vuln_class: if p_idx % 2 == 0 {
                    "CWE-79".into()
                } else {
                    "CWE-89".into()
                },
                stack_tag: "rust".into(),
                centroid_blob: vec![1, 2, 3, 4],
                radius: 0.5,
                support_count: (p_idx + 1) as u64,
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed proto");
        store
            .enqueue_calibration_sample(CalibrationSample {
                sample_id: format!("cal_{p_idx}"),
                decision_id: format!("dec_{p_idx}"),
                tier_used: 1,
                task: if p_idx % 2 == 0 {
                    "next_stage".into()
                } else {
                    "fp_filter".into()
                },
                predicted_prob: 0.7,
                baseline_prob: 0.5,
                observed_outcome: Some(true),
                ttfvb_secs: Some(5.0),
                pod_secs_saved: 1.0,
                recorded_at: 1_000 + p_idx,
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed cal");
        store
            .enqueue_bandit_update(BanditShardDelta {
                bandit_key: format!("bk_{p_idx}"),
                alpha_delta: 1.0,
                beta_delta: 1.0,
                pulls_delta: 1,
                reward_delta: 2.0,
                lints_a_delta: vec![1.0],
                lints_b_delta: vec![0.5],
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed bandit");
        store
            .enqueue_jepa_checkpoint(JepaCheckpointRecord {
                checkpoint_id: format!("cp_{p_idx}"),
                model_version: "v1".into(),
                step_count: (p_idx + 1) as u64 * 10,
                loss_ema: 0.2,
                crc32: p_idx as u32,
                weights_zblob: vec![1, 2, 3],
                metrics_json: "{}".into(),
                created_at: 1_000 + p_idx,
                updated_at: 1_000 + p_idx,
            })
            .await
            .expect("seed jepa");
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: format!("aud_{p_idx}"),
                event_type: "t".into(),
                program_id: Some(pid),
                actor: "a".into(),
                summary: "s".into(),
                detail_json: "{}".into(),
                recorded_at: 1_000 + p_idx,
            })
            .await
            .expect("seed aud");
    }
    let _ = store.flush_batched().await.expect("flush seeded");
    store.shutdown().await.expect("shutdown");

    let conn = Connection::open(&db_path).expect("open raw");
    conn.execute_batch("ANALYZE;").expect("ANALYZE seeded DB");

    // Verify redundant `idx_graph_edges_src` was dropped in v2 migration.
    let redundant_idx: Option<String> = conn
        .query_row(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_graph_edges_src'",
            [],
            |r| r.get(0),
        )
        .ok();
    assert!(
        redundant_idx.is_none(),
        "redundant idx_graph_edges_src must be dropped in v2 schema"
    );

    let queries: &[(&str, &str)] = &[
        (
            "hot_lease_next_work_unit",
            "SELECT work_id FROM work_units \
             WHERE status = 'queued' AND attempt_count < max_attempts \
             ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC LIMIT 1",
        ),
        (
            "hot_reclaim_expired_leases_fast",
            "UPDATE work_units \
             SET status = CASE WHEN attempt_count >= max_attempts THEN 'failed_permanent' ELSE 'queued' END, \
                 leased_by = NULL, lease_expires_at = NULL, updated_at_unix = 1000 \
             WHERE status IN ('leased', 'running') AND lease_expires_at IS NOT NULL \
               AND lease_expires_at <= 1000",
        ),
        (
            "promote_due_retryable_null",
            "UPDATE work_units SET status = 'queued', resume_at_unix = NULL, updated_at_unix = 1000 \
             WHERE status IN ('failed_retryable', 'paused_backoff') \
               AND resume_at_unix IS NULL AND attempt_count < max_attempts",
        ),
        (
            "promote_due_retryable_le",
            "UPDATE work_units SET status = 'queued', resume_at_unix = NULL, updated_at_unix = 1000 \
             WHERE status IN ('failed_retryable', 'paused_backoff') \
               AND resume_at_unix <= 1000 AND attempt_count < max_attempts",
        ),
        (
            "scope_revocation_work_units",
            "SELECT w.work_id, w.asset_id, a.canonical_value \
             FROM work_units w \
             LEFT JOIN assets a ON a.program_id = w.program_id AND a.asset_id = w.asset_id \
             WHERE w.program_id = 'p' \
               AND w.status IN ('queued', 'leased', 'running', 'failed_retryable', 'paused_backoff')",
        ),
        (
            "scope_revocation_assets",
            "SELECT asset_id, canonical_value FROM assets WHERE program_id = 'p' AND active = 1",
        ),
        (
            "scope_revocation_hypotheses",
            "SELECT h.hypothesis_id, h.target, h.hypothesis_json, a.canonical_value \
             FROM hypotheses h \
             LEFT JOIN assets a ON a.program_id = h.program_id AND a.asset_id = h.target \
             WHERE h.program_id = 'p' \
               AND h.state IN ('candidate', 'probing', 'awaiting_oracle')",
        ),
        (
            "list_work_units_program_status",
            "SELECT work_id FROM work_units WHERE program_id = 'p' AND status = 'queued' \
             ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC LIMIT 50",
        ),
        (
            "list_work_units_program",
            "SELECT work_id FROM work_units WHERE program_id = 'p' \
             ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC LIMIT 50",
        ),
        (
            "list_work_units_status",
            "SELECT work_id FROM work_units WHERE status = 'queued' \
             ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC LIMIT 50",
        ),
        (
            "list_work_units_all",
            "SELECT work_id FROM work_units \
             ORDER BY priority_score DESC, created_at_unix ASC, work_id ASC LIMIT 50",
        ),
        (
            "cancel_scope_work_program_asset_status",
            "SELECT work_id FROM work_units \
             WHERE program_id = 'p' AND asset_id = 'a-0-0.test' \
               AND status IN ('queued', 'leased', 'running')",
        ),
        (
            "list_findings_program_status",
            "SELECT evidence_json FROM findings WHERE program_id = 'p' AND status = 'corroborated' \
             ORDER BY last_seen_unix DESC, finding_key ASC LIMIT 50",
        ),
        (
            "list_findings_program",
            "SELECT evidence_json FROM findings WHERE program_id = 'p' \
             ORDER BY last_seen_unix DESC, finding_key ASC LIMIT 50",
        ),
        (
            "list_findings_status",
            "SELECT evidence_json FROM findings WHERE status = 'corroborated' \
             ORDER BY last_seen_unix DESC, finding_key ASC LIMIT 50",
        ),
        (
            "list_findings_all",
            "SELECT evidence_json FROM findings \
             ORDER BY last_seen_unix DESC, finding_key ASC LIMIT 50",
        ),
        (
            "list_programs_active",
            "SELECT program_id FROM programs WHERE active = 1 ORDER BY program_id ASC",
        ),
        (
            "list_scope_snapshots",
            "SELECT snapshot_id FROM scope_snapshots WHERE program_id = 'p' \
             ORDER BY captured_at DESC, snapshot_id DESC LIMIT 20",
        ),
        (
            "list_delta_events_program",
            "SELECT event_id FROM delta_events WHERE program_id = 'p' \
             ORDER BY detected_at_unix DESC, event_id DESC LIMIT 20",
        ),
        (
            "list_delta_events_all",
            "SELECT event_id FROM delta_events \
             ORDER BY detected_at_unix DESC, event_id DESC LIMIT 20",
        ),
        (
            "list_delta_events_by_kind_program",
            "SELECT event_id FROM delta_events WHERE program_id = 'p' AND kind IN ('chaos_subdomains_changed') \
             ORDER BY detected_at_unix DESC, event_id DESC LIMIT 20",
        ),
        (
            "list_delta_events_by_kind_all",
            "SELECT event_id FROM delta_events WHERE kind IN ('chaos_subdomains_changed') \
             ORDER BY detected_at_unix DESC, event_id DESC LIMIT 20",
        ),
        (
            "list_assets_active",
            "SELECT asset_id FROM assets WHERE program_id = 'p' AND active = 1 \
             ORDER BY last_seen_at DESC, canonical_value ASC LIMIT 50",
        ),
        (
            "list_assets_all",
            "SELECT asset_id FROM assets WHERE program_id = 'p' \
             ORDER BY last_seen_at DESC, canonical_value ASC LIMIT 50",
        ),
        (
            "list_asset_snapshots",
            "SELECT snapshot_id FROM asset_snapshots WHERE program_id = 'p' AND asset_id = 'a' \
             ORDER BY observed_at DESC, snapshot_id DESC LIMIT 20",
        ),
        (
            "latest_artifact_snapshot",
            "SELECT snapshot_id FROM artifact_snapshots \
             WHERE program_id = 'p' AND origin = 'o' AND artifact_kind = 'k' \
             ORDER BY captured_at DESC, snapshot_id DESC LIMIT 1",
        ),
        (
            "list_hypotheses_program_state",
            "SELECT hypothesis_json FROM hypotheses WHERE program_id = 'p' AND state = 'probing' \
             ORDER BY log_odds DESC, updated_at_unix DESC LIMIT 50",
        ),
        (
            "list_hypotheses_program",
            "SELECT hypothesis_json FROM hypotheses WHERE program_id = 'p' \
             ORDER BY log_odds DESC, updated_at_unix DESC LIMIT 50",
        ),
        (
            "list_graph_nodes_dist",
            "SELECT node_id FROM graph_nodes WHERE program_id = 'p' AND scope_distance <= 1 \
             ORDER BY scope_distance ASC, node_id ASC",
        ),
        (
            "list_graph_nodes_all",
            "SELECT node_id FROM graph_nodes WHERE program_id = 'p' \
             ORDER BY scope_distance ASC, node_id ASC",
        ),
        (
            "list_graph_edges_join",
            "SELECT e.src_node_id, e.dst_node_id, e.relation, e.weight_millis \
             FROM graph_edges e \
             WHERE e.src_node_id IN ( \
                 SELECT n.node_id FROM graph_nodes n WHERE n.program_id = 'p' \
             ) \
             ORDER BY e.src_node_id ASC, e.dst_node_id ASC, e.relation ASC",
        ),
        (
            "list_hypothesis_edges_union_all",
            "SELECT parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at \
             FROM hypothesis_edges WHERE parent_hypothesis_id = 'h1' \
             UNION ALL \
             SELECT parent_hypothesis_id, child_hypothesis_id, relation, created_at, updated_at \
             FROM hypothesis_edges WHERE child_hypothesis_id = 'h1' AND parent_hypothesis_id != 'h1'",
        ),
        (
            "list_stack_cwe_priors",
            "SELECT cwe_id FROM stack_cwe_priors WHERE stack_fingerprint = 'fp' \
             ORDER BY prior_prob DESC, cwe_id ASC",
        ),
        (
            "list_latent_prototypes_class",
            "SELECT prototype_id FROM latent_prototypes WHERE vuln_class = 'CWE-79' \
             ORDER BY support_count DESC, prototype_id ASC",
        ),
        (
            "list_latent_prototypes_all",
            "SELECT prototype_id FROM latent_prototypes \
             ORDER BY support_count DESC, prototype_id ASC",
        ),
        (
            "list_calibration_task",
            "SELECT sample_id FROM calibration_telemetry WHERE task = 'next_stage' \
             ORDER BY recorded_at DESC, sample_id DESC LIMIT 50",
        ),
        (
            "list_calibration_all",
            "SELECT sample_id FROM calibration_telemetry \
             ORDER BY recorded_at DESC, sample_id DESC LIMIT 50",
        ),
        (
            "list_audit_log_program",
            "SELECT audit_id FROM audit_log WHERE program_id = 'p' \
             ORDER BY recorded_at DESC, audit_id DESC LIMIT 50",
        ),
        (
            "list_audit_log_all",
            "SELECT audit_id FROM audit_log \
             ORDER BY recorded_at DESC, audit_id DESC LIMIT 50",
        ),
        (
            "latest_jepa_checkpoint",
            "SELECT checkpoint_id FROM jepa_checkpoints \
             ORDER BY step_count DESC, created_at DESC LIMIT 1",
        ),
        // All 15 sync_seq export queries!
        ("sync_01_programs", "SELECT program_id FROM programs WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_02_assets", "SELECT asset_id FROM assets WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_03_asset_snapshots", "SELECT snapshot_id FROM asset_snapshots WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_04_artifact_snapshots", "SELECT snapshot_id FROM artifact_snapshots WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_05_stage_watermarks", "SELECT asset_id FROM stage_watermarks WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_06_graph_nodes", "SELECT node_id FROM graph_nodes WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_07_graph_edges", "SELECT src_node_id FROM graph_edges WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_08_findings", "SELECT finding_key FROM findings WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_09_hypotheses", "SELECT hypothesis_id FROM hypotheses WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_10_hypothesis_edges", "SELECT parent_hypothesis_id FROM hypothesis_edges WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_11_chaos_state", "SELECT program_id FROM chaos_program_state WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_12_stack_cwe_priors", "SELECT cwe_id FROM stack_cwe_priors WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_13_latent_prototypes", "SELECT prototype_id FROM latent_prototypes WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_14_bandit_shard_stats", "SELECT bandit_key FROM bandit_shard_stats WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
        ("sync_15_jepa_checkpoints", "SELECT checkpoint_id FROM jepa_checkpoints WHERE sync_seq > 0 ORDER BY sync_seq ASC"),
    ];

    for (name, sql) in queries {
        let eqp_sql = format!("EXPLAIN QUERY PLAN {sql}");
        let mut stmt = conn.prepare(&eqp_sql).expect("prepare eqp");
        let details: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(3))
            .expect("query eqp")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect eqp");
        let joined = details.join(" | ");
        assert!(
            !joined.contains("USE TEMP B-TREE"),
            "query `{name}` unexpectedly used TEMP B-TREE: {joined}"
        );
        // Must NEVER perform an unindexed raw table scan (e.g. `SCAN findings` without `USING INDEX`).
        for line in &details {
            if line.starts_with("SCAN ") {
                assert!(
                    line.contains("USING INDEX")
                        || line.contains("USING COVERING INDEX")
                        || line.contains("USING INTEGER PRIMARY KEY"),
                    "query `{name}` performed unindexed full table scan: {line}"
                );
            }
        }
    }
}

#[tokio::test]
async fn three_shard_all_six_permutations_assets_edges_hypotheses_priors_prototypes_jepa() {
    let dir = TempDir::new().expect("tempdir");
    let sk_a = SigningKey::from_bytes(&[0x92_u8; 32]);
    let sk_b = SigningKey::from_bytes(&[0x93_u8; 32]);
    let sk_c = SigningKey::from_bytes(&[0x94_u8; 32]);
    let trusted = vec![
        sk_a.verifying_key(),
        sk_b.verifying_key(),
        sk_c.verifying_key(),
    ];
    let pid = "hackerone:perm_all15";

    let make_records = |tag: &str,
                        asset_id: &str,
                        first_seen: i64,
                        last_seen: i64,
                        dist: u8,
                        hop: u8,
                        weight: u32,
                        step: u64,
                        updated: i64|
     -> Vec<SyncDeltaRecord> {
        let mut hyp = Hypothesis::new(pid, "https://all15.test/api", "CWE-639", 0.4, 8);
        hyp.id = "hyp_shared_all15".into();
        hyp.created_at_unix = 500;
        hyp.updated_at_unix = updated;
        hyp.log_odds = match tag {
            "a" => 0.25,
            "b" => 0.85,
            _ => 0.55,
        };

        vec![
            SyncDeltaRecord::Asset(AssetRecord {
                asset_id: asset_id.into(),
                program_id: pid.into(),
                canonical_value: "all15.test".into(),
                asset_kind: "fqdn".into(),
                scope_distance: dist,
                hop_depth: hop,
                active: tag != "c",
                first_seen_at: first_seen,
                last_seen_at: last_seen,
                metadata_json: format!(r#"{{"src":"{tag}"}}"#),
                updated_at: updated,
            }),
            SyncDeltaRecord::GraphNode {
                node: GraphNode {
                    node_id: "gn_src_15".into(),
                    program_id: pid.into(),
                    kind: "fqdn".into(),
                    canonical_key: "all15.test".into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    metadata_json: "{}".into(),
                },
                updated_at: 1_000,
            },
            SyncDeltaRecord::GraphEdge {
                edge: GraphEdge {
                    src_node_id: "gn_src_15".into(),
                    dst_node_id: "gn_dst_15".into(),
                    relation: "RESOLVES_TO".into(),
                    weight_millis: weight,
                },
                updated_at: updated,
            },
            SyncDeltaRecord::Hypothesis(hyp),
            SyncDeltaRecord::StackCwePrior(StackCwePrior {
                stack_fingerprint: "rust-axum".into(),
                cwe_id: "CWE-639".into(),
                alpha: if tag == "b" { 5.0 } else { 2.0 },
                beta: 1.0,
                sample_count: step,
                prior_prob: if tag == "b" { 0.83 } else { 0.66 },
                metadata_json: format!(r#"{{"src":"{tag}"}}"#),
                updated_at: updated,
            }),
            SyncDeltaRecord::LatentPrototype(LatentPrototype {
                prototype_id: "proto_shared_15".into(),
                vuln_class: "CWE-639".into(),
                stack_tag: format!("stack-{tag}"),
                centroid_blob: vec![1, 2, 3, dist],
                radius: 0.5,
                support_count: step,
                updated_at: updated,
            }),
            SyncDeltaRecord::JepaCheckpoint(JepaCheckpointRecord {
                checkpoint_id: "cp_shared_15".into(),
                model_version: "lejepa-v1".into(),
                step_count: step,
                loss_ema: 0.125,
                crc32: weight,
                weights_zblob: vec![9, 8, 7, hop],
                metrics_json: format!(r#"{{"src":"{tag}"}}"#),
                created_at: 500,
                updated_at: updated,
            }),
        ]
    };

    // Distinct asset_ids (`ast_c`, `ast_a`, `ast_b`) across the 3 shards -> all 6 permutations
    // MUST converge to collision-free `MIN(asset_id) == "ast_a"`.
    let bundles = [
        sign_test_records_bundle(
            &sk_a,
            0,
            3,
            0,
            7,
            &make_records("a", "ast_c", 50, 200, 2, 1, 100, 10, 1_100),
        ),
        sign_test_records_bundle(
            &sk_b,
            1,
            3,
            0,
            7,
            &make_records("b", "ast_a", 80, 150, 1, 2, 250, 30, 1_300),
        ),
        sign_test_records_bundle(
            &sk_c,
            2,
            3,
            0,
            7,
            &make_records("c", "ast_b", 70, 300, 0, 0, 180, 20, 1_200),
        ),
    ];

    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    let mut canonical: Option<String> = None;
    for (p_idx, perm) in perms.iter().enumerate() {
        let store = LodestoneStore::open(StoreConfig::new(
            dir.path().join(format!("all15_{p_idx}.db")),
            PodProfile::Small2Gb,
        ))
        .expect("open");
        let imp = DeltaBundleImporter::new(store.clone(), trusted.clone());
        for &b_idx in perm {
            imp.import_bundle(&bundles[b_idx]).await.expect("import");
        }

        let asset = store
            .get_asset(pid, "all15.test")
            .await
            .expect("asset")
            .expect("exists");
        assert_eq!(asset.asset_id, "ast_a");
        assert_eq!(asset.first_seen_at, 50);
        assert_eq!(asset.last_seen_at, 300);
        assert_eq!(asset.scope_distance, 0);
        assert_eq!(asset.hop_depth, 0);
        assert_eq!(asset.metadata_json, r#"{"src":"b"}"#);
        assert!(asset.active);

        let edges = store.list_graph_edges(pid).await.expect("edges");
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].weight_millis, 250);

        let hyp = store
            .get_hypothesis("hyp_shared_all15")
            .await
            .expect("hyp")
            .expect("exists");
        assert!((hyp.log_odds - 0.85).abs() < 1e-9);

        let priors = store
            .list_stack_cwe_priors("rust-axum")
            .await
            .expect("priors");
        assert_eq!(priors.len(), 1);
        assert_eq!(priors[0].sample_count, 30);

        let protos = store
            .list_latent_prototypes(Some("CWE-639"))
            .await
            .expect("protos");
        assert_eq!(protos.len(), 1);
        assert_eq!(protos[0].stack_tag, "stack-b");

        let jepa = store
            .latest_jepa_checkpoint()
            .await
            .expect("jepa")
            .expect("exists");
        assert_eq!(jepa.step_count, 30);

        let snap = to_jcs_string(&(&asset, &edges, &hyp, &priors, &protos, &jepa)).expect("jcs");
        match &canonical {
            None => canonical = Some(snap),
            Some(prev) => assert_eq!(prev, &snap, "permutation {perm:?} diverged!"),
        }
    }
}

#[tokio::test]
async fn crdt_program_deactivation_cancels_all_work_assets_and_hypotheses_across_shards() {
    let dir = TempDir::new().expect("tempdir");
    let sk_peer = SigningKey::from_bytes(&[0x95_u8; 32]);
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("deact.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:shutdown_prog";
    let active_prog = sample_program(pid, vec![], vec![], 1_000);
    store
        .scope_snapshot_swap(active_prog.clone(), vec![], vec![])
        .await
        .expect("seed");
    store
        .upsert_asset(AssetRecord {
            asset_id: AssetRecord::deterministic_id(pid, "any.shutdown.test"),
            program_id: pid.into(),
            canonical_value: "any.shutdown.test".into(),
            asset_kind: "fqdn".into(),
            scope_distance: 0,
            hop_depth: 0,
            active: true,
            first_seen_at: 1_000,
            last_seen_at: 1_000,
            metadata_json: "{}".into(),
            updated_at: 1_000,
        })
        .await
        .expect("asset");
    store
        .enqueue_work_unit(sample_work_unit(
            "wu_shutdown_any",
            pid,
            "any.shutdown.test",
            50.0,
            1_000,
        ))
        .await
        .expect("wu");
    let mut hyp = Hypothesis::new(pid, "https://any.shutdown.test/x", "CWE-79", 0.5, 8);
    hyp.state = HypothesisState::Candidate;
    store.upsert_hypothesis(hyp.clone()).await.expect("hyp");

    // Peer sends Program with active = false and newer updated_at.
    let mut inactive_prog = active_prog;
    inactive_prog.active = false;
    let bundle = sign_test_records_bundle(
        &sk_peer,
        1,
        2,
        0,
        1,
        &[SyncDeltaRecord::Program {
            program: inactive_prog,
            updated_at: now_unix_secs() + 100,
        }],
    );
    DeltaBundleImporter::new(store.clone(), vec![sk_peer.verifying_key()])
        .import_bundle(&bundle)
        .await
        .expect("import deactivation");

    assert_eq!(
        store
            .get_work_unit("wu_shutdown_any")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::CancelledScopeRevoked
    );
    assert!(
        !store
            .get_asset(pid, "any.shutdown.test")
            .await
            .expect("get")
            .expect("exists")
            .active
    );
    assert_eq!(
        store
            .get_hypothesis(&hyp.id)
            .await
            .expect("get")
            .expect("exists")
            .state,
        HypothesisState::BlockedCompliance
    );
}

#[tokio::test]
async fn work_unit_zero_or_negative_lease_ttl_clamped_to_positive_expiry() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("ttl_clamp.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store
        .enqueue_work_unit(sample_work_unit(
            "wu_ttl",
            "hackerone:ttl",
            "a.ttl.test",
            10.0,
            1_000,
        ))
        .await
        .expect("enqueue");

    // Even if caller passes 0 or negative TTL, lease_expires_at is clamped to now + 1 (not born expired!).
    let leased = store
        .lease_next_work_unit_at("w1", 0, 1_000)
        .await
        .expect("lease")
        .expect("u");
    assert_eq!(leased.lease_expires_at, Some(1_001));

    // Renewing at same timestamp 1_000 with negative TTL also clamps cleanly to 1_001.
    store
        .renew_work_lease_at("wu_ttl", "w1", -50, None, 1_000)
        .await
        .expect("renew clamped");
    let after = store
        .get_work_unit("wu_ttl")
        .await
        .expect("get")
        .expect("exists");
    assert_eq!(after.lease_expires_at, Some(1_001));
}

#[tokio::test]
async fn shutdown_store_rejects_reads_immediate_and_batched_writes_with_actor_closed() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("closed_err.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    store.shutdown().await.expect("shutdown");

    assert!(matches!(
        store.get_program("hackerone:x").await,
        Err(StoreError::ActorClosed)
    ));
    assert!(matches!(
        store
            .enqueue_work_unit(sample_work_unit("w", "p", "a", 1.0, 1))
            .await,
        Err(StoreError::ActorClosed)
    ));
    assert!(matches!(
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: "a".into(),
                event_type: "t".into(),
                program_id: None,
                actor: "x".into(),
                summary: "s".into(),
                detail_json: "{}".into(),
                recorded_at: 1,
            })
            .await,
        Err(StoreError::ActorClosed)
    ));
    assert!(matches!(
        store.flush_batched().await,
        Err(StoreError::ActorClosed)
    ));
}

#[tokio::test]
async fn large_20mib_blob_sync_roundtrip_and_negative_cursor_clamp() {
    let dir = TempDir::new().expect("tempdir");
    let s0_cfg = ShardConfig::new(0, 2).expect("0/2");
    let s1_cfg = ShardConfig::new(1, 2).expect("1/2");
    let sk0 = SigningKey::from_bytes(&[0xa1_u8; 32]);

    let src = LodestoneStore::open(
        StoreConfig::new(dir.path().join("blob20_src.db"), PodProfile::Small2Gb).with_shard(s0_cfg),
    )
    .expect("open src");
    let dst = LodestoneStore::open(
        StoreConfig::new(dir.path().join("blob20_dst.db"), PodProfile::Small2Gb).with_shard(s1_cfg),
    )
    .expect("open dst");

    // Build a 20 MiB weights blob: legacy JSON `[u8]` byte arrays would bloat to ~72 MiB (> 64 MiB
    // cap) and fail self-import; compact base64 serde stays ~26.7 MiB JSONL and roundtrips cleanly!
    const BLOB_LEN: usize = 20 * 1024 * 1024;
    let mut big_blob = vec![0_u8; BLOB_LEN];
    for (idx, slot) in big_blob.iter_mut().enumerate() {
        *slot = ((idx.wrapping_mul(31).wrapping_add(17)) & 0xff) as u8;
    }

    src.enqueue_jepa_checkpoint(JepaCheckpointRecord {
        checkpoint_id: "cp_big_20mib".into(),
        model_version: "lejepa-v1".into(),
        step_count: 100,
        loss_ema: 0.05,
        crc32: 0xdead_beef,
        weights_zblob: big_blob.clone(),
        metrics_json: "{}".into(),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_000,
    })
    .await
    .expect("enqueue 20MiB checkpoint");

    // Passing negative cursor_from MUST clamp to 0 so the exported bundle passes verify_bundle!
    let bundle = DeltaBundleExporter::new(src.clone(), s0_cfg, sk0.clone())
        .export_since(-42)
        .await
        .expect("export 20MiB bundle");
    assert_eq!(bundle.cursor_from, 0);
    assert_eq!(bundle.record_count, 1);

    let rep = DeltaBundleImporter::new(dst.clone(), vec![sk0.verifying_key()])
        .import_bundle(&bundle)
        .await
        .expect("import 20MiB bundle must succeed within 64 MiB cap");
    assert_eq!(rep.records_applied, 1);

    let imported = dst
        .latest_jepa_checkpoint()
        .await
        .expect("read dst checkpoint")
        .expect("checkpoint exists");
    assert_eq!(imported.checkpoint_id, "cp_big_20mib");
    assert_eq!(imported.weights_zblob.len(), BLOB_LEN);
    assert_eq!(imported.weights_zblob, big_blob);
}

#[tokio::test]
async fn scope_revocation_triggers_on_eligible_for_submission_flip_local_and_crdt() {
    let dir = TempDir::new().expect("tempdir");
    let sk_peer = SigningKey::from_bytes(&[0xa2_u8; 32]);
    let store_local = LodestoneStore::open(StoreConfig::new(
        dir.path().join("elig_local.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open local");
    let store_peer = LodestoneStore::open(StoreConfig::new(
        dir.path().join("elig_peer.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open peer");

    let pid = "hackerone:elig";
    let initial = sample_program(
        pid,
        vec![
            sample_rule(
                "r_flip",
                "flip.elig.test",
                AssetKind::ApexDomain {
                    domain: "flip.elig.test".into(),
                },
                "flip.elig.test",
                false,
            ),
            sample_rule(
                "r_keep",
                "keep.elig.test",
                AssetKind::ApexDomain {
                    domain: "keep.elig.test".into(),
                },
                "keep.elig.test",
                false,
            ),
        ],
        vec![],
        1_000,
    );

    let mut flipped = initial.clone();
    flipped.includes[0].eligible_for_submission = false;
    flipped.fetched_at_unix = 2_000;

    for s in [&store_local, &store_peer] {
        s.scope_snapshot_swap(initial.clone(), vec![], vec![])
            .await
            .expect("seed");
        for target in ["flip.elig.test", "keep.elig.test"] {
            s.upsert_asset(AssetRecord {
                asset_id: AssetRecord::deterministic_id(pid, target),
                program_id: pid.into(),
                canonical_value: target.into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 1_000,
                last_seen_at: 1_000,
                metadata_json: "{}".into(),
                updated_at: 1_000,
            })
            .await
            .expect("asset");
        }
        s.enqueue_work_units(vec![
            sample_work_unit("wu_flip", pid, "flip.elig.test", 50.0, 1_000),
            sample_work_unit("wu_keep", pid, "keep.elig.test", 50.0, 1_000),
        ])
        .await
        .expect("wu");
        let mut h = Hypothesis::new(pid, "https://flip.elig.test/v1", "CWE-79", 0.5, 8);
        h.id = "hyp_flip".into();
        h.state = HypothesisState::Probing;
        s.upsert_hypothesis(h).await.expect("hyp");
    }

    // 1. Local scope_snapshot_swap flips `eligible_for_submission: true -> false`.
    let swap = store_local
        .scope_snapshot_swap(flipped.clone(), vec![], vec![])
        .await
        .expect("local swap");
    assert_eq!(swap.work_units_cancelled, 1);
    assert_eq!(swap.assets_deactivated, 1);
    assert_eq!(swap.hypotheses_blocked, 1);

    // 2. Peer CRDT SyncDeltaRecord::Program flips `eligible_for_submission: true -> false`.
    let bundle = sign_test_records_bundle(
        &sk_peer,
        1,
        2,
        0,
        1,
        &[SyncDeltaRecord::Program {
            program: flipped,
            updated_at: now_unix_secs() + 100,
        }],
    );
    DeltaBundleImporter::new(store_peer.clone(), vec![sk_peer.verifying_key()])
        .import_bundle(&bundle)
        .await
        .expect("crdt import flip");

    for s in [&store_local, &store_peer] {
        assert_eq!(
            s.get_work_unit("wu_flip")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::CancelledScopeRevoked
        );
        assert_eq!(
            s.get_work_unit("wu_keep")
                .await
                .expect("get")
                .expect("exists")
                .status,
            WorkUnitStatus::Queued
        );
        assert!(
            !s.get_asset(pid, "flip.elig.test")
                .await
                .expect("get")
                .expect("exists")
                .active
        );
        assert!(
            s.get_asset(pid, "keep.elig.test")
                .await
                .expect("get")
                .expect("exists")
                .active
        );
        assert_eq!(
            s.get_hypothesis("hyp_flip")
                .await
                .expect("get")
                .expect("exists")
                .state,
            HypothesisState::BlockedCompliance
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_store_on_multithread_tokio_runtime_does_not_panic_and_flushes() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("mt_drop.db");

    {
        let cfg = StoreConfig::new(db_path.clone(), PodProfile::Small2Gb)
            .with_batch_max_ops(512)
            .with_batch_flush_interval(Duration::from_secs(60));
        let store = LodestoneStore::open(cfg).expect("open mt");
        store
            .enqueue_audit_log(AuditLogEntry {
                audit_id: "aud_mt_drop".into(),
                event_type: "mt_drop".into(),
                program_id: None,
                actor: "test".into(),
                summary: "block_in_place drop flush".into(),
                detail_json: "{}".into(),
                recorded_at: 1_700_000_001,
            })
            .await
            .expect("enqueue");
        // Drop directly on a MultiThread Tokio worker -> exercises `block_in_place` join!
    }

    let reopened =
        LodestoneStore::open(StoreConfig::new(db_path, PodProfile::Small2Gb)).expect("reopen");
    let logs = reopened.list_audit_log(None, 10).await.expect("logs");
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].audit_id, "aud_mt_drop");
    reopened.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wal_checkpoint_never_starves_under_sustained_concurrent_write_storm() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("wal_storm.db");
    let cfg = StoreConfig::new(db_path.clone(), PodProfile::Small2Gb)
        .with_checkpoint_interval(Duration::from_millis(80))
        .with_wal_truncate_threshold_bytes(2 * 1024 * 1024)
        .with_batch_max_ops(32)
        .with_batch_flush_interval(Duration::from_millis(10));
    let store = LodestoneStore::open(cfg).expect("open storm store");

    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut handles = Vec::new();
    for worker_idx in 0..4_usize {
        let s = store.clone();
        let stop_flag = stop.clone();
        handles.push(tokio::spawn(async move {
            let mut seq = 0_u64;
            while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                seq += 1;
                let canon = format!("storm-{worker_idx}-{seq}.acme.test");
                let asset = AssetRecord {
                    asset_id: AssetRecord::deterministic_id("hackerone:storm", &canon),
                    program_id: "hackerone:storm".into(),
                    canonical_value: canon,
                    asset_kind: "fqdn".into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    active: true,
                    first_seen_at: 1_700_000_000,
                    last_seen_at: 1_700_000_000 + seq as i64,
                    metadata_json: format!(r#"{{"pad":"{}"}}"#, "x".repeat(256)),
                    updated_at: 1_700_000_000 + seq as i64,
                };
                if seq.is_multiple_of(2) {
                    s.upsert_asset(asset).await.expect("imm upsert");
                } else {
                    s.enqueue_asset_upsert(asset).await.expect("batched upsert");
                }
            }
            seq
        }));
    }

    tokio::time::sleep(Duration::from_millis(500)).await;
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut total_ops = 0_u64;
    for h in handles {
        total_ops += h.await.expect("writer join");
    }
    assert!(total_ops > 100, "storm should drive substantial writes");

    let m = store.metrics();
    assert!(
        m.wal_checkpoints_passive >= 1,
        "periodic WAL checkpoint MUST NOT be starved by sustained write storms (metrics={m:?})"
    );
    assert_eq!(m.sqlite_busy_errors, 0);

    let wal_path = {
        let mut os = db_path.as_os_str().to_os_string();
        os.push("-wal");
        std::path::PathBuf::from(os)
    };
    let wal_bytes = std::fs::metadata(&wal_path).map_or(0, |meta| meta.len());
    assert!(
        wal_bytes < 32 * 1024 * 1024,
        "WAL file must remain bounded well below 32 MiB (got {wal_bytes} bytes)"
    );
    store.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn bulk_upsert_assets_handles_pk_collision_and_coalesced_bandit_batch_recomputes_once() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(
        StoreConfig::new(dir.path().join("bulk_assets.db"), PodProfile::Small2Gb)
            .with_batch_max_ops(128)
            .with_batch_flush_interval(Duration::from_secs(10)),
    )
    .expect("open");

    let pid = "hackerone:bulk";
    let mut batch: Vec<AssetRecord> = (0..500_i64)
        .map(|i| {
            let canon = format!("sub-{i}.bulk.test");
            AssetRecord {
                asset_id: AssetRecord::deterministic_id(pid, &canon),
                program_id: pid.into(),
                canonical_value: canon,
                asset_kind: "fqdn".into(),
                scope_distance: 1,
                hop_depth: 1,
                active: true,
                first_seen_at: 2_000,
                last_seen_at: 2_000 + i,
                metadata_json: "{}".into(),
                updated_at: 2_000 + i,
            }
        })
        .collect();
    // Re-upsert sub-0 with earlier first_seen_at, later last_seen_at, and closer scope_distance.
    batch.push(AssetRecord {
        asset_id: String::new(),
        program_id: pid.into(),
        canonical_value: "sub-0.bulk.test".into(),
        asset_kind: "fqdn".into(),
        scope_distance: 0,
        hop_depth: 0,
        active: true,
        first_seen_at: 1_500,
        last_seen_at: 9_999,
        metadata_json: r#"{"updated":true}"#.into(),
        updated_at: 9_999,
    });
    // Trigger foreign PK collision: supply sub-1's asset_id on a brand new canonical_value.
    let colliding_id = AssetRecord::deterministic_id(pid, "sub-1.bulk.test");
    batch.push(AssetRecord {
        asset_id: colliding_id.clone(),
        program_id: pid.into(),
        canonical_value: "collider.bulk.test".into(),
        asset_kind: "fqdn".into(),
        scope_distance: 0,
        hop_depth: 0,
        active: true,
        first_seen_at: 3_000,
        last_seen_at: 3_000,
        metadata_json: "{}".into(),
        updated_at: 3_000,
    });

    let upserted = store.upsert_assets(batch).await.expect("bulk upsert");
    assert_eq!(upserted, 502);
    assert_eq!(store.upsert_assets(vec![]).await.expect("empty bulk"), 0);

    let sub0 = store
        .get_asset(pid, "sub-0.bulk.test")
        .await
        .expect("get sub0")
        .expect("exists");
    assert_eq!(sub0.first_seen_at, 1_500);
    assert_eq!(sub0.last_seen_at, 9_999);
    assert_eq!(sub0.scope_distance, 0);

    let collider = store
        .get_asset(pid, "collider.bulk.test")
        .await
        .expect("get collider")
        .expect("exists");
    assert_ne!(collider.asset_id, colliding_id);
    assert_eq!(
        collider.asset_id,
        AssetRecord::deterministic_id(pid, "collider.bulk.test")
    );

    // Enqueue 64 bandit deltas across 2 keys inside one batch; coalesced recompute must yield
    // exact totals in a single flush!
    for i in 0..64_u64 {
        let key = if i % 2 == 0 { "arm:alpha" } else { "arm:beta" };
        store
            .enqueue_bandit_update(BanditShardDelta {
                bandit_key: key.into(),
                alpha_delta: 1.5,
                beta_delta: 0.5,
                pulls_delta: 1,
                reward_delta: 2.0,
                lints_a_delta: vec![1.0, 2.0, 3.0],
                lints_b_delta: vec![0.25, 0.5],
                updated_at: 1_700_000_000 + i as i64,
            })
            .await
            .expect("enqueue bandit");
    }
    let flushed = store.flush_batched().await.expect("flush bandit batch");
    assert_eq!(flushed, 64);

    for key in ["arm:alpha", "arm:beta"] {
        let st = store
            .get_bandit_state(key)
            .await
            .expect("get bandit")
            .expect("exists");
        assert_eq!(st.pulls, 32);
        assert!((st.alpha - 48.0).abs() < 1e-9);
        assert!((st.beta - 16.0).abs() < 1e-9);
        assert!((st.reward_sum - 64.0).abs() < 1e-9);
        assert_eq!(st.lints_a, vec![32.0, 64.0, 96.0]);
        assert_eq!(st.lints_b, vec![8.0, 16.0]);
    }
    store.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn scope_revocation_cancels_scheme_case_matrix_bare_host_wildcard_url_glob_and_cidr() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("revocation_complete.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:revcomplete";
    let initial = sample_program(
        pid,
        vec![sample_rule(
            "inc_wild",
            "*.acme.test",
            AssetKind::WildcardDomain {
                base_domain: "acme.test".into(),
                include_apex: true,
            },
            "*.acme.test",
            false,
        )],
        vec![],
        1_000,
    );
    store
        .scope_snapshot_swap(initial.clone(), vec![], vec![])
        .await
        .expect("seed prog");

    let targets = [
        ("wu_http_admin", "http://api.acme.test/admin"),
        ("wu_upper_admin", "https://api.acme.test/ADMIN/users"),
        (
            "wu_matrix_admin",
            "https://api.acme.test/admin;jsessionid=1/x",
        ),
        ("wu_bare_root", "root-excl.acme.test"),
        ("wu_wild_url", "https://sub.wild.test/admin/panel"),
        ("wu_glob_host", "https://staging-eu.acme.test/v1"),
        ("wu_psl_wild", "acme.github.io"),
        ("wu_cidr_ip", "http://203.0.113.42:8080/health"),
        // Controls that MUST stay queued:
        (
            "wu_keep_administrator",
            "https://api.acme.test/administrator",
        ),
        ("wu_keep_public", "https://api.acme.test/public"),
        ("wu_keep_prod", "https://prod-eu.acme.test/v1"),
    ];
    let units: Vec<WorkUnit> = targets
        .iter()
        .enumerate()
        .map(|(idx, (wid, target))| {
            let mut wu = sample_work_unit(wid, pid, target, 100.0 - idx as f64, 1_000);
            if *wid == "wu_matrix_admin" {
                wu.status = WorkUnitStatus::PausedBackoff;
                wu.resume_at_unix = Some(9_999);
            }
            wu
        })
        .collect();
    store.enqueue_work_units(units).await.expect("enqueue");
    // Lease `wu_http_admin` so we prove leased units cancel too!
    let leased = store
        .lease_next_work_unit_at("w1", 60, 1_000)
        .await
        .expect("lease")
        .expect("u");
    assert_eq!(leased.work_id, "wu_http_admin");

    let mut updated = initial;
    updated.fetched_at_unix = 2_000;
    updated.excludes = vec![
        sample_rule(
            "ex_admin_url",
            "https://api.acme.test/admin",
            AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "api.acme.test".into(),
                port: None,
                path_prefix: "/admin".into(),
            },
            "https://api.acme.test/admin",
            true,
        ),
        sample_rule(
            "ex_root_url",
            "https://root-excl.acme.test/",
            AssetKind::UrlPrefix {
                scheme: Some("https".into()),
                host: "root-excl.acme.test".into(),
                port: None,
                path_prefix: "/".into(),
            },
            "https://root-excl.acme.test/",
            true,
        ),
        sample_rule(
            "ex_wild_url",
            "https://*.wild.test/admin",
            AssetKind::UnsupportedManual {
                raw_type: "url".into(),
            },
            "https://*.wild.test/admin",
            true,
        ),
        sample_rule(
            "ex_glob",
            "staging-*.acme.test",
            AssetKind::UnsupportedManual {
                raw_type: "wildcard".into(),
            },
            "staging-*.acme.test",
            true,
        ),
        sample_rule(
            "ex_psl",
            "*.github.io",
            AssetKind::UnsupportedManual {
                raw_type: "wildcard".into(),
            },
            "*.github.io",
            true,
        ),
        sample_rule(
            "ex_cidr",
            "203.0.113.0/24",
            AssetKind::Cidr {
                network: "203.0.113.0/24".into(),
            },
            "203.0.113.0/24",
            true,
        ),
    ];

    let swap = store
        .scope_snapshot_swap(updated, vec![], vec![])
        .await
        .expect("swap");
    assert_eq!(swap.work_units_cancelled, 8);

    for cancelled_id in [
        "wu_http_admin",
        "wu_upper_admin",
        "wu_matrix_admin",
        "wu_bare_root",
        "wu_wild_url",
        "wu_glob_host",
        "wu_psl_wild",
        "wu_cidr_ip",
    ] {
        let wu = store
            .get_work_unit(cancelled_id)
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(
            wu.status,
            WorkUnitStatus::CancelledScopeRevoked,
            "work unit `{cancelled_id}` MUST be cancelled"
        );
    }
    for kept_id in ["wu_keep_administrator", "wu_keep_public", "wu_keep_prod"] {
        let wu = store
            .get_work_unit(kept_id)
            .await
            .expect("get")
            .expect("exists");
        assert_eq!(
            wu.status,
            WorkUnitStatus::Queued,
            "control work unit `{kept_id}` MUST remain queued"
        );
    }

    // Also verify direct `cancel_scope_work` with wildcard-URL and host-glob keys!
    let c1 = store
        .cancel_scope_work(pid, Some("https://*.acme.test/public"))
        .await
        .expect("cancel wild url");
    assert_eq!(c1, 1);
    let c2 = store
        .cancel_scope_work(pid, Some("prod-*.acme.test"))
        .await
        .expect("cancel glob");
    assert_eq!(c2, 1);
    assert_eq!(
        store
            .get_work_unit("wu_keep_administrator")
            .await
            .expect("get")
            .expect("exists")
            .status,
        WorkUnitStatus::Queued
    );
    store.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn full_15_table_crdt_export_since_to_import_bundle_and_not_found_errors() {
    let dir = TempDir::new().expect("tempdir");
    let s0_cfg = ShardConfig::new(0, 2).expect("0/2");
    let s1_cfg = ShardConfig::new(1, 2).expect("1/2");
    let sk0 = SigningKey::from_bytes(&[0xb7_u8; 32]);

    let s0 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("all15_s0.db"), PodProfile::Small2Gb).with_shard(s0_cfg),
    )
    .expect("open s0");
    let s1 = LodestoneStore::open(
        StoreConfig::new(dir.path().join("all15_s1.db"), PodProfile::Small2Gb).with_shard(s1_cfg),
    )
    .expect("open s1");

    let pid = "hackerone:e2e15";
    let aid = AssetRecord::deterministic_id(pid, "app.e2e15.test");

    // Seed ALL 15 syncable CRDT tables on shard 0:
    // 1. programs
    s0.scope_snapshot_swap(
        sample_program(pid, vec![], vec![], 1_700_000_000),
        vec![],
        vec![],
    )
    .await
    .expect("1. program");
    // 2. assets
    s0.upsert_asset(AssetRecord {
        asset_id: aid.clone(),
        program_id: pid.into(),
        canonical_value: "app.e2e15.test".into(),
        asset_kind: "fqdn".into(),
        scope_distance: 0,
        hop_depth: 0,
        active: true,
        first_seen_at: 1_700_000_001,
        last_seen_at: 1_700_000_010,
        metadata_json: r#"{"tls":"1.3"}"#.into(),
        updated_at: 1_700_000_010,
    })
    .await
    .expect("2. asset");
    // 3. asset_snapshots
    s0.enqueue_asset_snapshot(AssetSnapshot {
        snapshot_id: "as_e2e15".into(),
        program_id: pid.into(),
        asset_id: aid.clone(),
        stage: Stage::HttpTlsFingerprint,
        content_blake3: blake3_hex(b"as_e2e15"),
        snapshot_json: r#"{"status":200}"#.into(),
        observed_at: 1_700_000_011,
        updated_at: 1_700_000_011,
    })
    .await
    .expect("3. asset_snapshot");
    // 4. artifact_snapshots
    s0.enqueue_artifact_snapshot(ArtifactSnapshot {
        snapshot_id: "art_e2e15".into(),
        program_id: pid.into(),
        origin: "https://app.e2e15.test".into(),
        artifact_kind: "openapi".into(),
        content_blake3: blake3_hex(b"art_e2e15"),
        previous_blake3: None,
        diff_summary_json: r#"{"routes":3}"#.into(),
        captured_at: 1_700_000_012,
        updated_at: 1_700_000_012,
    })
    .await
    .expect("4. artifact_snapshot");
    // 5. stage_watermarks
    s0.enqueue_stage_watermark(StageWatermark {
        program_id: pid.into(),
        asset_id: aid.clone(),
        stage: Stage::PassiveRecon,
        content_blake3: blake3_hex(b"wm_e2e15"),
        last_completed_at: 1_700_000_013,
        metadata_json: "{}".into(),
        updated_at: 1_700_000_013,
    })
    .await
    .expect("5. stage_watermark");
    // 6. graph_nodes
    s0.upsert_graph_node(GraphNode {
        node_id: "gn_e2e15_src".into(),
        program_id: pid.into(),
        kind: "fqdn".into(),
        canonical_key: "app.e2e15.test".into(),
        scope_distance: 0,
        hop_depth: 0,
        metadata_json: "{}".into(),
    })
    .await
    .expect("6. graph_node src");
    s0.upsert_graph_node(GraphNode {
        node_id: "gn_e2e15_dst".into(),
        program_id: pid.into(),
        kind: "endpoint".into(),
        canonical_key: "https://app.e2e15.test/api".into(),
        scope_distance: 0,
        hop_depth: 1,
        metadata_json: "{}".into(),
    })
    .await
    .expect("6b. graph_node dst");
    // 7. graph_edges
    s0.upsert_graph_edge(GraphEdge {
        src_node_id: "gn_e2e15_src".into(),
        dst_node_id: "gn_e2e15_dst".into(),
        relation: "EXPOSES".into(),
        weight_millis: 125,
    })
    .await
    .expect("7. graph_edge");
    // 8. findings
    s0.insert_finding_dedupe(sample_finding(
        "fk_e2e15",
        pid,
        "https://app.e2e15.test/api",
        FindingSeverity::High,
        FindingStatus::Corroborated,
        1_700_000_014,
        true,
    ))
    .await
    .expect("8. finding");
    // 9. hypotheses
    let mut hyp_parent = Hypothesis::new(pid, "https://app.e2e15.test/api", "CWE-639", 0.75, 8);
    hyp_parent.id = "hyp_e2e15_parent".into();
    hyp_parent.created_at_unix = 1_700_000_015;
    hyp_parent.updated_at_unix = 1_700_000_015;
    s0.upsert_hypothesis(hyp_parent.clone())
        .await
        .expect("9. hypothesis parent");
    let mut hyp_child = Hypothesis::new(pid, "https://app.e2e15.test/admin", "CWE-863", 0.9, 6);
    hyp_child.id = "hyp_e2e15_child".into();
    hyp_child.parent_hypothesis_ids = vec![hyp_parent.id.clone()];
    hyp_child.created_at_unix = 1_700_000_016;
    hyp_child.updated_at_unix = 1_700_000_016;
    s0.upsert_hypothesis(hyp_child.clone())
        .await
        .expect("9b. hypothesis child");
    // 10. hypothesis_edges (also explicit edge upsert)
    s0.upsert_hypothesis_edge(HypothesisEdge {
        parent_hypothesis_id: hyp_parent.id.clone(),
        child_hypothesis_id: hyp_child.id.clone(),
        relation: "escalates".into(),
        created_at: 1_700_000_016,
        updated_at: 1_700_000_017,
    })
    .await
    .expect("10. hypothesis_edge");
    // 11. chaos_program_state
    s0.swap_chaos_program_state(ChaosProgramState {
        program_id: pid.into(),
        chaos_name: "e2e15".into(),
        chaos_url: "https://chaos.test/e2e15.zip".into(),
        etag: Some("etag-15".into()),
        last_modified: Some("Wed, 30 Dec 2026 00:00:00 GMT".into()),
        last_updated: "2026-12-30T00:00:00Z".into(),
        last_count: 2,
        seen_hashes_zblob: encode_seen_hashes_zblob(&[11, 22]).expect("zblob"),
        updated_at: 1_700_000_018,
    })
    .await
    .expect("11. chaos_program_state");
    // 12. stack_cwe_priors
    s0.upsert_stack_cwe_prior(StackCwePrior {
        stack_fingerprint: "nextjs-graphql".into(),
        cwe_id: "CWE-639".into(),
        alpha: 4.0,
        beta: 2.0,
        sample_count: 6,
        prior_prob: 0.6667,
        metadata_json: r#"{"source":"transfer"}"#.into(),
        updated_at: 1_700_000_019,
    })
    .await
    .expect("12. stack_cwe_prior");
    // 13. latent_prototypes
    s0.upsert_latent_prototype(LatentPrototype {
        prototype_id: "proto_e2e15".into(),
        vuln_class: "CWE-639".into(),
        stack_tag: "nextjs-graphql".into(),
        centroid_blob: vec![0x10, 0x20, 0x30, 0x40],
        radius: 0.42,
        support_count: 9,
        updated_at: 1_700_000_020,
    })
    .await
    .expect("13. latent_prototype");
    // 14. bandit_shard_stats
    s0.enqueue_bandit_update(BanditShardDelta {
        bandit_key: "arm:e2e15".into(),
        alpha_delta: 3.0,
        beta_delta: 1.0,
        pulls_delta: 4,
        reward_delta: 12.5,
        lints_a_delta: vec![1.0, 0.0, 0.0, 1.0],
        lints_b_delta: vec![0.5, 0.75],
        updated_at: 1_700_000_021,
    })
    .await
    .expect("14. bandit_shard_stats");
    // 15. jepa_checkpoints
    s0.enqueue_jepa_checkpoint(JepaCheckpointRecord {
        checkpoint_id: "cp_e2e15".into(),
        model_version: "lejepa-v1".into(),
        step_count: 77,
        loss_ema: 0.11,
        crc32: 0x1234_5678,
        weights_zblob: vec![7, 8, 9, 10],
        metrics_json: r#"{"auroc":0.91}"#.into(),
        created_at: 1_700_000_022,
        updated_at: 1_700_000_022,
    })
    .await
    .expect("15. jepa_checkpoint");

    // Full streaming export_since(0) on shard 0 -> verify ALL 15 tables are exported!
    let exporter = DeltaBundleExporter::new(s0.clone(), s0_cfg, sk0.clone());
    let bundle = exporter.export_since(0).await.expect("export_since(0)");
    let importer = DeltaBundleImporter::new(s1.clone(), vec![sk0.verifying_key()]);
    let verified_records = importer.verify_bundle(&bundle).expect("verify bundle");
    let mut seen_tables: std::collections::BTreeSet<&'static str> =
        std::collections::BTreeSet::new();
    for rec in &verified_records {
        let tag = match rec {
            SyncDeltaRecord::Program { .. } => "01_programs",
            SyncDeltaRecord::Asset(_) => "02_assets",
            SyncDeltaRecord::AssetSnapshot(_) => "03_asset_snapshots",
            SyncDeltaRecord::ArtifactSnapshot(_) => "04_artifact_snapshots",
            SyncDeltaRecord::StageWatermark(_) => "05_stage_watermarks",
            SyncDeltaRecord::GraphNode { .. } => "06_graph_nodes",
            SyncDeltaRecord::GraphEdge { .. } => "07_graph_edges",
            SyncDeltaRecord::Finding { .. } => "08_findings",
            SyncDeltaRecord::Hypothesis(_) => "09_hypotheses",
            SyncDeltaRecord::HypothesisEdge(_) => "10_hypothesis_edges",
            SyncDeltaRecord::ChaosProgramState(_) => "11_chaos_program_state",
            SyncDeltaRecord::StackCwePrior(_) => "12_stack_cwe_priors",
            SyncDeltaRecord::LatentPrototype(_) => "13_latent_prototypes",
            SyncDeltaRecord::BanditShardStats(_) => "14_bandit_shard_stats",
            SyncDeltaRecord::JepaCheckpoint(_) => "15_jepa_checkpoints",
        };
        seen_tables.insert(tag);
    }
    assert_eq!(
        seen_tables.len(),
        15,
        "ALL 15 CRDT tables must roundtrip through export_since(0): {seen_tables:?}"
    );

    // Import onto shard 1 and verify EVERY table materialized!
    let rep1 = importer.import_bundle(&bundle).await.expect("import 1");
    assert_eq!(rep1.records_applied, bundle.record_count);
    assert_eq!(rep1.records_skipped, 0);
    assert_eq!(rep1.bandit_keys_recomputed, 1);

    assert!(s1.get_program(pid).await.expect("p").is_some());
    assert!(s1
        .get_asset(pid, "app.e2e15.test")
        .await
        .expect("a")
        .is_some());
    assert_eq!(
        s1.list_asset_snapshots(pid, &aid, 10)
            .await
            .expect("as")
            .len(),
        1
    );
    assert!(s1
        .latest_artifact_snapshot(pid, "https://app.e2e15.test", "openapi")
        .await
        .expect("art")
        .is_some());
    assert!(s1
        .get_stage_watermark(pid, &aid, Stage::PassiveRecon)
        .await
        .expect("wm")
        .is_some());
    assert_eq!(s1.list_graph_nodes(pid, None).await.expect("gn").len(), 2);
    assert_eq!(s1.list_graph_edges(pid).await.expect("ge").len(), 1);
    assert!(s1.get_finding("fk_e2e15").await.expect("f").is_some());
    assert!(s1
        .get_hypothesis("hyp_e2e15_parent")
        .await
        .expect("hp")
        .is_some());
    assert!(s1
        .get_hypothesis("hyp_e2e15_child")
        .await
        .expect("hc")
        .is_some());
    assert_eq!(
        s1.list_hypothesis_edges("hyp_e2e15_parent")
            .await
            .expect("he")
            .len(),
        1
    );
    assert_eq!(
        s1.list_hypothesis_edges("hyp_e2e15_child")
            .await
            .expect("he child")
            .len(),
        1
    );
    assert!(s1.get_chaos_program_state(pid).await.expect("ch").is_some());
    assert_eq!(
        s1.list_stack_cwe_priors("nextjs-graphql")
            .await
            .expect("priors")
            .len(),
        1
    );
    assert_eq!(
        s1.list_latent_prototypes(Some("CWE-639"))
            .await
            .expect("protos")
            .len(),
        1
    );
    assert_eq!(
        s1.get_bandit_state("arm:e2e15")
            .await
            .expect("bandit")
            .expect("exists")
            .pulls,
        4
    );
    assert_eq!(
        s1.latest_jepa_checkpoint()
            .await
            .expect("jepa")
            .expect("exists")
            .checkpoint_id,
        "cp_e2e15"
    );

    // Idempotent re-import must skip 100% of records via timestamp-before-JCS early reject!
    let rep2 = importer.import_bundle(&bundle).await.expect("import 2");
    assert_eq!(rep2.records_applied, 0);
    assert_eq!(rep2.records_skipped, bundle.record_count);

    // Verify StoreError::NotFound on every work-unit mutation targeting a missing work_id!
    let missing = "wu_does_not_exist_404";
    assert!(matches!(
        s1.renew_work_lease_at(missing, "w1", 30, None, 1_700_000_100)
            .await,
        Err(StoreError::NotFound(_))
    ));
    assert!(matches!(
        s1.complete_work_unit_fenced(missing, "w1", Some(1), None)
            .await,
        Err(StoreError::NotFound(_))
    ));
    assert!(matches!(
        s1.fail_work_unit(missing, true, None, None).await,
        Err(StoreError::NotFound(_))
    ));
    assert!(matches!(
        s1.finish_work_unit_fenced(
            missing,
            "w1",
            Some(1),
            WorkUnitStatus::Completed,
            None,
            None
        )
        .await,
        Err(StoreError::NotFound(_))
    ));
    assert!(matches!(
        s1.preempt_work_unit(missing, 1_700_000_200, None).await,
        Err(StoreError::NotFound(_))
    ));

    s0.shutdown().await.expect("shutdown s0");
    s1.shutdown().await.expect("shutdown s1");
}

#[tokio::test]
async fn v02_noop_scope_snapshot_swap_skips_bloat_and_sync_seq_bump() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("noop_snap.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let pid = "hackerone:idempotent";
    let mut prog = sample_program(
        pid,
        vec![sample_rule(
            "r1",
            "*.idem.example",
            AssetKind::WildcardDomain {
                base_domain: "idem.example".into(),
                include_apex: true,
            },
            "*.idem.example",
            false,
        )],
        vec![],
        1_700_000_000,
    );
    let swap1 = store
        .scope_snapshot_swap(prog.clone(), vec![], vec![])
        .await
        .expect("swap 1");
    let seq_after_1 = store.current_sync_seq().await.expect("seq 1");
    assert_eq!(
        store
            .list_scope_snapshots(pid, 10)
            .await
            .expect("snaps 1")
            .len(),
        1
    );

    // Second identical upsert (even with newer `fetched_at_unix`) MUST NOT grow `scope_snapshots`
    // and MUST NOT bump `sync_seq` (`#383 #6`).
    let mut prog_same = prog.clone();
    prog_same.fetched_at_unix = 1_700_000_500;
    let swap2 = store
        .scope_snapshot_swap(prog_same, vec![], vec![])
        .await
        .expect("swap 2");
    let seq_after_2 = store.current_sync_seq().await.expect("seq 2");
    assert_eq!(swap2.snapshot_id, swap1.snapshot_id);
    assert_eq!(
        seq_after_2, seq_after_1,
        "no-op swap must not bump sync_seq"
    );
    assert_eq!(
        store
            .list_scope_snapshots(pid, 10)
            .await
            .expect("snaps 2")
            .len(),
        1,
        "no-op swap must not bloat scope_snapshots"
    );

    // Changing metadata (`offers_bounty`) or scope digests MUST update row, insert snapshot, and bump sync_seq.
    prog.offers_bounty = false;
    prog.fetched_at_unix = 1_700_001_000;
    let swap3 = store
        .scope_snapshot_swap(prog, vec![], vec![])
        .await
        .expect("swap 3");
    let seq_after_3 = store.current_sync_seq().await.expect("seq 3");
    assert_ne!(swap3.snapshot_id, swap1.snapshot_id);
    assert!(seq_after_3 > seq_after_2);
    assert_eq!(
        store
            .list_scope_snapshots(pid, 10)
            .await
            .expect("snaps 3")
            .len(),
        2
    );
    let stored = store.get_program(pid).await.expect("get").expect("exists");
    assert!(!stored.offers_bounty);

    store.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn v02_bulk_read_helpers_and_eqp_zero_temp_btree() {
    let dir = TempDir::new().expect("tempdir");
    let db_path = dir.path().join("bulk_reads.db");
    let store = LodestoneStore::open(StoreConfig::new(db_path.clone(), PodProfile::Small2Gb))
        .expect("open");

    for (i, pid) in ["hackerone:p1", "hackerone:p2", "bugcrowd:p3"]
        .iter()
        .enumerate()
    {
        let idx = i as i64;
        store
            .scope_snapshot_swap(
                sample_program(pid, vec![], vec![], 1_700_000_000 + idx),
                vec![],
                vec![],
            )
            .await
            .expect("seed prog");
        for a in 0..3_i64 {
            let active = a < 2;
            let host = format!("sub-{a}.p{i}.example");
            store
                .upsert_asset(AssetRecord {
                    asset_id: AssetRecord::deterministic_id(pid, &host),
                    program_id: (*pid).into(),
                    canonical_value: host,
                    asset_kind: "fqdn".into(),
                    scope_distance: 0,
                    hop_depth: 0,
                    active,
                    first_seen_at: 1_700_000_000 + a,
                    last_seen_at: 1_700_000_000 + a + idx * 10,
                    metadata_json: "{}".into(),
                    updated_at: 1_700_000_000 + a,
                })
                .await
                .expect("asset");
        }
        let mut h = Hypothesis::new(*pid, format!("https://p{i}.example/api"), "CWE-639", 0.7, 6);
        h.id = format!("hyp_bulk_{i}");
        h.state = if i == 0 {
            HypothesisState::Probing
        } else {
            HypothesisState::Candidate
        };
        store.upsert_hypothesis(h).await.expect("hyp");
    }

    // Findings across statuses.
    store
        .insert_finding_dedupe(sample_finding(
            "fk_pending_1",
            "hackerone:p1",
            "https://p0.example/a",
            FindingSeverity::High,
            FindingStatus::PendingHumanReview,
            1_700_000_010,
            true,
        ))
        .await
        .expect("f1");
    store
        .insert_finding_dedupe(sample_finding(
            "fk_pending_2",
            "hackerone:p2",
            "https://p1.example/b",
            FindingSeverity::Critical,
            FindingStatus::PendingHumanReview,
            1_700_000_020,
            true,
        ))
        .await
        .expect("f2");
    store
        .insert_finding_dedupe(sample_finding(
            "fk_cand_1",
            "bugcrowd:p3",
            "https://p2.example/c",
            FindingSeverity::Medium,
            FindingStatus::Candidate,
            1_700_000_030,
            false,
        ))
        .await
        .expect("f3");

    // 1. Verify bulk asset queries & bounds.
    let active_4 = store
        .list_all_assets_bounded(true, 4)
        .await
        .expect("active 4");
    assert_eq!(active_4.len(), 4);
    assert!(active_4.iter().all(|a| a.active));
    let all_assets = store.list_all_assets_bounded(false, 20).await.expect("all");
    assert_eq!(all_assets.len(), 9);
    assert!(store
        .list_all_assets_bounded(true, 0)
        .await
        .expect("zero")
        .is_empty());

    let pids = vec![
        "hackerone:p1".to_owned(),
        "hackerone:p2".to_owned(),
        "bugcrowd:p3".to_owned(),
    ];
    let grouped = store
        .list_assets_for_programs_bounded(&pids, true, 2, 3)
        .await
        .expect("grouped");
    let grouped_total: usize = grouped.values().map(Vec::len).sum();
    assert_eq!(grouped_total, 3);
    assert_eq!(grouped["hackerone:p1"].len(), 2);
    assert_eq!(grouped["hackerone:p2"].len(), 1);

    // 2. Verify bulk hypothesis queries & state filter.
    let all_hyps = store
        .list_all_hypotheses_bounded(None, 10)
        .await
        .expect("all hyps");
    assert_eq!(all_hyps.len(), 3);
    let probing_hyps = store
        .list_all_hypotheses_bounded(Some(HypothesisState::Probing), 10)
        .await
        .expect("probing");
    assert_eq!(probing_hyps.len(), 1);
    assert_eq!(probing_hyps[0].id, "hyp_bulk_0");
    assert!(store
        .list_all_hypotheses_bounded(None, 0)
        .await
        .expect("zero hyps")
        .is_empty());

    // 3. Verify indexed pending-review & status counts.
    assert_eq!(
        store
            .count_findings_pending_review()
            .await
            .expect("pending"),
        2
    );
    assert_eq!(
        store
            .count_findings_by_status(FindingStatus::Candidate)
            .await
            .expect("cand"),
        1
    );
    assert_eq!(
        store
            .count_findings_by_status(FindingStatus::Corroborated)
            .await
            .expect("corr"),
        0
    );

    store.shutdown().await.expect("shutdown");

    // 4. Verify EXPLAIN QUERY PLAN for all new bulk queries: 0 TEMP B-TREE, 0 unindexed table SCAN!
    let conn = Connection::open(&db_path).expect("open raw");
    conn.execute_batch("ANALYZE;").expect("ANALYZE");
    let new_queries: &[(&str, &str)] = &[
        (
            "list_all_assets_bounded_active",
            "SELECT asset_id FROM assets WHERE sync_seq >= 0 AND active = 1 ORDER BY sync_seq DESC LIMIT 50",
        ),
        (
            "list_all_assets_bounded_all",
            "SELECT asset_id FROM assets WHERE sync_seq >= 0 ORDER BY sync_seq DESC LIMIT 50",
        ),
        (
            "list_all_hypotheses_bounded_state",
            "SELECT hypothesis_json FROM hypotheses WHERE sync_seq >= 0 AND state = 'probing' ORDER BY sync_seq DESC LIMIT 50",
        ),
        (
            "list_all_hypotheses_bounded_all",
            "SELECT hypothesis_json FROM hypotheses WHERE sync_seq >= 0 ORDER BY sync_seq DESC LIMIT 50",
        ),
        (
            "count_findings_pending_review",
            "SELECT COUNT(*) FROM findings WHERE status = 'pending_human_review'",
        ),
    ];
    for (name, sql) in new_queries {
        let mut stmt = conn
            .prepare(&format!("EXPLAIN QUERY PLAN {sql}"))
            .expect("prepare eqp");
        let details: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(3))
            .expect("query eqp")
            .collect::<Result<Vec<_>, _>>()
            .expect("collect eqp");
        let joined = details.join(" | ");
        assert!(
            !joined.contains("USE TEMP B-TREE"),
            "query `{name}` unexpectedly used TEMP B-TREE: {joined}"
        );
        for line in &details {
            if line.starts_with("SCAN ") {
                assert!(
                    line.contains("USING INDEX")
                        || line.contains("USING COVERING INDEX")
                        || line.contains("USING INTEGER PRIMARY KEY"),
                    "query `{name}` performed unindexed full table scan: {line}"
                );
            }
        }
    }
}

#[tokio::test]
async fn v02_fts5_search_indexes_all_entities_scrubs_secrets_and_sanitizes_adversarial_queries() {
    let dir = TempDir::new().expect("tempdir");
    let store = LodestoneStore::open(StoreConfig::new(
        dir.path().join("fts5_search.db"),
        PodProfile::Small2Gb,
    ))
    .expect("open");

    let p1 = "hackerone:fintech";
    let p2 = "bugcrowd:logistics";
    let mut prog1 = sample_program(p1, vec![], vec![], 1_767_000_000);
    prog1.name = "Fintech Checkout Platform".into();
    let mut prog2 = sample_program(p2, vec![], vec![], 1_767_000_001);
    prog2.name = "Logistics Warehouse API".into();
    store
        .scope_snapshot_swap(prog1, vec![], vec![])
        .await
        .expect("p1");
    store
        .scope_snapshot_swap(prog2, vec![], vec![])
        .await
        .expect("p2");

    // Assets (including bulk upsert path).
    store
        .upsert_assets(vec![
            AssetRecord {
                asset_id: AssetRecord::deterministic_id(p1, "billing-graphql.fintech.example"),
                program_id: p1.into(),
                canonical_value: "billing-graphql.fintech.example".into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 1_767_000_010,
                last_seen_at: 1_767_000_010,
                metadata_json: r#"{"stack":"apollo-graphql"}"#.into(),
                updated_at: 1_767_000_010,
            },
            AssetRecord {
                asset_id: AssetRecord::deterministic_id(p2, "tracking.logistics.example"),
                program_id: p2.into(),
                canonical_value: "tracking.logistics.example".into(),
                asset_kind: "fqdn".into(),
                scope_distance: 0,
                hop_depth: 0,
                active: true,
                first_seen_at: 1_767_000_011,
                last_seen_at: 1_767_000_011,
                metadata_json: r#"{"stack":"spring-boot"}"#.into(),
                updated_at: 1_767_000_011,
            },
        ])
        .await
        .expect("assets");

    // Finding containing an accidental unredacted credential in evidence -> MUST be scrubbed before FTS5!
    let leaked_tok = ["bearer", "tok", "never", "index", "me999"].join("_");
    let mut f1 = sample_finding(
        "fk_fts_idor",
        p1,
        "https://billing-graphql.fintech.example/graphql",
        FindingSeverity::High,
        FindingStatus::PendingHumanReview,
        1_767_000_020,
        true,
    );
    f1.title = "Cross-Tenant GraphQL IDOR on Invoices".into();
    f1.cwe_id = Some("CWE-639".into());
    f1.redacted_evidence = format!(
        "Authorization: Bearer {leaked_tok}\nReturned tenant B invoice total via GraphQL mutation"
    );
    store.insert_finding_dedupe(f1).await.expect("finding");

    // Hypothesis.
    let mut h1 = Hypothesis::new(
        p1,
        "https://billing-graphql.fintech.example/v2/invoices",
        "CWE-639",
        1.1,
        6,
    );
    h1.id = "hyp_fts_1".into();
    h1.state = HypothesisState::Probing;
    store.upsert_hypothesis(h1).await.expect("hyp");

    // 1. Cross-entity search matches finding + asset + hypothesis for "graphql" / "invoice".
    let hits = store
        .search_fts("graphql", None, None, 10)
        .await
        .expect("search graphql");
    assert!(
        hits.len() >= 3,
        "expected finding + asset + hyp hits, got {hits:?}"
    );
    assert!(hits
        .iter()
        .all(|h| h.bm25_score.is_finite() && h.bm25_score >= 0.0));
    assert!(hits.iter().all(|h| !h.snippet.is_empty()));

    // 2. Entity-kind filter + program_id filter + prefix/hyphen matching (`CWE-639`).
    let finding_only = store
        .search_fts("CWE-639", Some("finding"), Some(p1), 10)
        .await
        .expect("cwe finding");
    assert_eq!(finding_only.len(), 1);
    assert_eq!(finding_only[0].entity_kind, "finding");
    assert_eq!(finding_only[0].entity_id, "fk_fts_idor");
    assert_eq!(finding_only[0].program_id, p1);
    assert!(
        !finding_only[0].snippet.contains(&leaked_tok),
        "snippet must never contain unredacted token"
    );

    let wrong_prog = store
        .search_fts("CWE-639", None, Some(p2), 10)
        .await
        .expect("wrong prog");
    assert!(wrong_prog.is_empty());

    // 3. Searching directly for the raw unredacted Bearer token MUST return 0 hits!
    let leak_search = store
        .search_fts(&leaked_tok, None, None, 10)
        .await
        .expect("leak search");
    assert!(
        leak_search.is_empty(),
        "scrubbed secret must never be searchable in FTS5: {leak_search:?}"
    );

    // 4. Updating an entity updates its FTS5 entry cleanly without duplicate hits.
    let mut h1_upd = store
        .get_hypothesis("hyp_fts_1")
        .await
        .expect("get hyp")
        .expect("exists");
    h1_upd.vuln_class = "CWE-918-SSRF".into();
    h1_upd.updated_at_unix = 1_767_000_050;
    store.upsert_hypothesis(h1_upd).await.expect("upd hyp");
    let ssrf_hits = store
        .search_fts("SSRF", Some("hypothesis"), Some(p1), 10)
        .await
        .expect("ssrf");
    assert_eq!(ssrf_hits.len(), 1);
    assert_eq!(ssrf_hits[0].entity_id, "hyp_fts_1");

    // 5. Adversarial FTS5 operator / syntax injection inputs NEVER error!
    for tricky in [
        "",
        "   ",
        "\"\"\" *** ^^^ () :",
        "\"unclosed quote NEAR/5 (graphql OR NOT)",
        "NOT",
        "OR AND NEAR",
        "title:graphql ^invoice* +ssrf -idor",
        &"a".repeat(1_000),
    ] {
        let res = store.search_fts(tricky, None, None, 10).await;
        assert!(
            res.is_ok(),
            "adversarial FTS5 query `{tricky}` must never error: {res:?}"
        );
    }
    assert!(store
        .search_fts("graphql", None, None, 0)
        .await
        .expect("lim 0")
        .is_empty());

    store.shutdown().await.expect("shutdown");
}
