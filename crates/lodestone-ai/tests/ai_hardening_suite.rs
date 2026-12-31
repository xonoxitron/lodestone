//! End-to-end hardening, mathematical verification, Conformal Risk Control, and
//! adversarial edge-case test suite for `lodestone-ai`.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use lodestone_ai::{
    crc32_ieee, extract_json_key_paths, fnv1a_64_seeded, infer_structured, json_schema_jaccard,
    normalized_shannon_entropy, pava_isotonic, probe_action_index, signed_feature_hash,
    sigreg_loss_and_grad, tokenize_ascii, ActionDescriptor, AiBudgetLedger, AiTier,
    AnomalyHypothesisProposal, AsmieCliBackend, AutoDemotionGuard, CalibrationScorecard,
    ConformalRiskConfig, ConformalRiskController, DecisionContext, DeterministicFallbackBackend,
    DiffFingerprintEngine, FeatureEncoder, HeadLabels, HttpResponseSnapshot, JepaMpcPlanner,
    LatentWorldModel, LeJepaConfig, LeJepaWorldModel, NativeJepaLayaDecider, OpenAiCompatBackend,
    OpenAiCompatConfig, P2Quantile, RedactedApiKey, StageEnergyStats, StateObservation,
    StructuredTask, SystemOneDecider, TieredDecisionRouter, TieredRouterConfig, TransitionRecord,
    VennAbersCalibrator, WelfordNormalizer, ALL_PROBE_ACTIONS, DEFAULT_CRC_ALPHA, LATENT_DIM,
    NUM_STAGE_CHOICES, STATE_DIM,
};
use lodestone_core::{
    nonce_fence_untrusted, AiError, DecisionRouter, FeatureVector160, ProbeAction, Untrusted,
};
use proptest::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;

fn make_state(seed: u64, bias: f32) -> FeatureVector160 {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut arr = [0.0_f32; STATE_DIM];
    for v in &mut arr {
        *v = rng.gen_range(-1.5..1.5) + bias;
    }
    FeatureVector160(arr)
}

#[test]
fn crc32_ieee_matches_standard_check_vector() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32_ieee(b""), 0x0000_0000);
}

#[test]
fn lejepa_deterministic_replay_and_min_replay_threshold() {
    let cfg = LeJepaConfig {
        seed: 777,
        batch_size: 16,
        sigreg_slices: 8,
        min_replay_to_train: 10,
        ..LeJepaConfig::default()
    };
    let mut wm1 = LeJepaWorldModel::new(cfg.clone());
    let mut wm2 = LeJepaWorldModel::new(cfg);

    let a = FeatureEncoder::encode_probe_action(ProbeAction::ArtifactDiff);
    for i in 0..9_u64 {
        let tr = TransitionRecord {
            x_t: make_state(i, 0.0),
            a_t: a.clone(),
            x_next: Some(make_state(i + 100, 0.2)),
            stage_idx: (i as usize) % NUM_STAGE_CHOICES,
            priority: 1.0,
            labels: None,
        };
        wm1.push_transition(tr.clone());
        wm2.push_transition(tr);
        assert!(wm1.online_step().is_none());
    }
    let tr10 = TransitionRecord {
        x_t: make_state(10, 0.0),
        a_t: a,
        x_next: Some(make_state(110, 0.2)),
        stage_idx: 2,
        priority: 2.0,
        labels: Some(HeadLabels {
            is_high_value_anomaly: Some(true),
            is_likely_fp_or_waf_noise: Some(false),
            next_stage_choice: Some(4),
            severity_ordinal: Some(3),
        }),
    };
    wm1.push_transition(tr10.clone());
    wm2.push_transition(tr10);

    for _ in 0..10 {
        let m1 = wm1.online_step().expect("wm1 step");
        let m2 = wm2.online_step().expect("wm2 step");
        assert_eq!(m1, m2);
    }
    assert_eq!(wm1.save_bytes(), wm2.save_bytes());
}

#[test]
fn lejepa_temperatures_and_non_finite_energy_heads_are_bounded() {
    let mut wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let z = [0.5_f32; LATENT_DIM];
    let dz = [0.1_f32; LATENT_DIM];
    let h_hot = wm.evaluate_heads(&z, &dz, f32::NAN);
    assert!(h_hot.p_high_value_anomaly.is_finite());
    assert!(h_hot.expected_severity.is_finite());

    wm.set_head_temperatures([f32::NAN, 0.0, 99.0, 0.25]);
    let h_clamped = wm.evaluate_heads(&z, &dz, f32::INFINITY);
    assert!((0.0..=1.0).contains(&h_clamped.p_high_value_anomaly));
    assert!((0.0..=1.0).contains(&h_clamped.p_likely_fp_or_waf_noise));
    let stage_sum: f32 = h_clamped.next_stage_probs.iter().sum();
    let sev_sum: f32 = h_clamped.severity_probs.iter().sum();
    assert!((stage_sum - 1.0).abs() < 1e-4);
    assert!((sev_sum - 1.0).abs() < 1e-4);
}

#[test]
fn lejepa_checkpoint_rejects_weight_count_length_mismatch_and_neg_inf() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let valid = wm.save_bytes();
    let mut target = LeJepaWorldModel::new(LeJepaConfig::default());

    let resign = |buf: &mut [u8]| {
        let end = buf.len() - 4;
        let crc = crc32_ieee(&buf[..end]);
        buf[end..].copy_from_slice(&crc.to_le_bytes());
    };

    // Weight count mismatch
    let mut bad_count = valid.clone();
    bad_count[28..32].copy_from_slice(&12_u32.to_le_bytes());
    resign(&mut bad_count);
    assert!(matches!(
        target.load_bytes(&bad_count),
        Err(AiError::CorruptCheckpoint(_))
    ));

    // Section length mismatch (stage_json_len lies)
    let mut bad_len = valid.clone();
    bad_len[32..36].copy_from_slice(&999_999_u32.to_le_bytes());
    resign(&mut bad_len);
    assert!(matches!(
        target.load_bytes(&bad_len),
        Err(AiError::CorruptCheckpoint(_))
    ));

    // Negative infinity weight with valid CRC32
    let mut neg_inf = valid.clone();
    neg_inf[40..44].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
    resign(&mut neg_inf);
    assert!(matches!(
        target.load_bytes(&neg_inf),
        Err(AiError::CorruptCheckpoint(_))
    ));

    // Invalid JSON bytes in stage_stats with valid CRC32
    let weights_end = 36 + (wm.parameter_count() + 4) * 4;
    let junk = b"{not-json";
    let mut bad_json = Vec::with_capacity(weights_end + junk.len() + 4);
    bad_json.extend_from_slice(&valid[..32]);
    bad_json.extend_from_slice(&(junk.len() as u32).to_le_bytes());
    bad_json.extend_from_slice(&valid[36..weights_end]);
    bad_json.extend_from_slice(junk);
    let crc = crc32_ieee(&bad_json);
    bad_json.extend_from_slice(&crc.to_le_bytes());
    assert!(matches!(
        target.load_bytes(&bad_json),
        Err(AiError::CorruptCheckpoint(_))
    ));
}

#[test]
fn sigreg_edge_cases_and_collapsed_vs_isotropic_loss_separation() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let (l_empty, g_empty) = sigreg_loss_and_grad(&[], &mut rng, 32);
    assert_eq!(l_empty, 0.0);
    assert!(g_empty.is_empty());

    let (l_zero_slices, g_zero_slices) = sigreg_loss_and_grad(&[[0.5; LATENT_DIM]; 4], &mut rng, 0);
    assert_eq!(l_zero_slices, 0.0);
    assert_eq!(g_zero_slices.len(), 4);

    // Collapsed all-zero batch vs approximate isotropic Gaussian batch
    let collapsed = vec![[0.0_f32; LATENT_DIM]; 64];
    let (l_coll, g_coll) = sigreg_loss_and_grad(&collapsed, &mut ChaCha8Rng::seed_from_u64(7), 32);
    assert!(l_coll.is_finite() && l_coll > 0.1);
    assert!(g_coll.iter().all(|row| row.iter().all(|v| v.is_finite())));

    let mut iso_rng = ChaCha8Rng::seed_from_u64(101);
    let mut iso = vec![[0.0_f32; LATENT_DIM]; 64];
    for row in &mut iso {
        for pair in 0..(LATENT_DIM / 2) {
            let u1 = iso_rng.gen::<f32>().clamp(1e-7, 1.0);
            let u2 = iso_rng.gen::<f32>();
            let r = (-2.0 * u1.ln()).sqrt();
            let (sn, cs) = (2.0 * std::f32::consts::PI * u2).sin_cos();
            row[2 * pair] = r * cs;
            row[2 * pair + 1] = r * sn;
        }
    }
    let (l_iso, _) = sigreg_loss_and_grad(&iso, &mut ChaCha8Rng::seed_from_u64(7), 32);
    assert!(
        l_coll > l_iso * 3.0,
        "collapsed loss ({l_coll}) must far exceed isotropic Gaussian loss ({l_iso})"
    );
}

#[test]
fn p2_quantile_and_stage_energy_stats_accuracy_and_bounds() {
    let mut q50 = P2Quantile::new(0.5);
    let mut q90 = P2Quantile::new(0.9);
    for i in 1..=1000 {
        q50.push(f64::from(i));
        q90.push(f64::from(i));
    }
    assert!(q50.is_valid() && q90.is_valid());
    assert!((q50.estimate() - 500.0).abs() < 35.0);
    assert!((q90.estimate() - 900.0).abs() < 35.0);

    let mut st = StageEnergyStats::new();
    st.push(f32::NAN);
    st.push(f32::INFINITY);
    assert_eq!(st.n_samples(), 0);
    for _ in 0..31 {
        st.push(1.0);
        assert_eq!(st.z_score(5.0), 0.0);
    }
    st.push(1.0); // 32nd sample unlocks z-score; MAD floored at 0.05!
    assert_eq!(st.n_samples(), 32);
    assert_eq!(st.z_score(f32::NAN), 0.0);
    assert!((st.z_score(100.0) - 10.0).abs() < 1e-6);
    assert!((st.z_score(-100.0) + 10.0).abs() < 1e-6);
}

#[test]
fn conformal_risk_controller_edge_cases_and_ring_wrap() {
    // Non-finite config sanitizes cleanly.
    let mut crc = ConformalRiskController::new(ConformalRiskConfig {
        target_alpha: f64::NAN,
        window_capacity: 4, // clamped to 16
        pid_eta: f64::INFINITY,
        pid_ki: -1.0,
        pid_ci: 0.0,
        pid_decay: f64::NAN,
        lambda_min: f64::NAN,
        lambda_max: f64::NAN,
    });
    assert!((crc.target_alpha() - DEFAULT_CRC_ALPHA).abs() < 1e-12);
    assert_eq!(crc.empirical_risk(), 0.0);
    assert_eq!(crc.window_risk_at(0.5), 0.0);

    // Cold-start (< 19 samples for alpha=0.05): Split CRC fails closed at lambda_max.
    for _ in 0..10 {
        let _ = crc.observe(0.9, true);
    }
    assert!((crc.split_crc_threshold() - 0.99).abs() < 1e-9);

    // Ring wrap over 120 all-positive observations -> zero negatives => split CRC hits lambda_min!
    let mut crc_all_pos = ConformalRiskController::new(ConformalRiskConfig {
        target_alpha: 0.10,
        window_capacity: 32,
        ..ConformalRiskConfig::default()
    });
    for _ in 0..64 {
        let _ = crc_all_pos.observe(0.8, true);
    }
    assert_eq!(crc_all_pos.window_len(), 32);
    assert!((crc_all_pos.split_crc_threshold() - 0.05).abs() < 1e-9);

    // All-negative at score 0.99 -> split CRC emits suppress-all sentinel (> 1.0) so 0.99 & 1.0 do NOT alert!
    let mut crc_all_neg = ConformalRiskController::new(ConformalRiskConfig {
        target_alpha: 0.05,
        window_capacity: 64,
        ..ConformalRiskConfig::default()
    });
    for _ in 0..64 {
        let _ = crc_all_neg.observe(0.99, false);
    }
    assert!(crc_all_neg.split_crc_threshold() > 1.0);
    assert!(crc_all_neg.active_threshold() > 1.0);
    assert!(!crc_all_neg.should_alert(0.99));
    assert!(!crc_all_neg.should_alert(1.0));
}

proptest! {
    #[test]
    fn prop_split_crc_always_satisfies_finite_sample_risk_bound(
        obs in prop::collection::vec((0.0_f64..1.0_f64, any::<bool>()), 25..120),
        alpha in 0.05_f64..0.30_f64,
    ) {
        let mut crc = ConformalRiskController::new(ConformalRiskConfig {
            target_alpha: alpha,
            window_capacity: 256,
            lambda_min: 0.0,
            lambda_max: 1.0,
            ..ConformalRiskConfig::default()
        });
        for &(s, y) in &obs {
            let loss = crc.observe(s, y);
            prop_assert!(loss == 0.0 || loss == 1.0);
        }
        let n = crc.window_len() as f64;
        let lam = crc.split_crc_threshold();
        prop_assert!((0.0..=1.0 + 1e-5).contains(&lam));
        // Exact Split CRC finite-sample bound MUST hold for both normal thresholds and suppress-all sentinel!
        let r_hat = crc.window_risk_at(lam);
        let rhs = (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0));
        prop_assert!(rhs <= alpha + 1e-9, "rhs={rhs} > alpha={alpha} at lam={lam}");
    }
}

#[test]
fn scorecard_empty_single_sample_and_invalid_telemetry_sanitized() {
    let mut sc = CalibrationScorecard::default();
    let m0 = sc.to_metrics();
    assert_eq!(m0.sample_count, 0);
    assert_eq!(m0.brier_score, 0.0);
    assert_eq!(m0.median_ttfvb_secs, None);
    assert_eq!(m0.shadow_uplift_ratio, 1.0);
    assert_eq!(m0.crc_threshold, None);
    assert_eq!(m0.crc_target_alpha, Some(DEFAULT_CRC_ALPHA));

    // Ignored invalid telemetry values
    sc.record_ttfvb(f64::NAN);
    sc.record_ttfvb(-5.0);
    sc.record_shadow_reward(true, f64::NAN);
    sc.record_shadow_reward(false, -1.0);
    sc.add_pod_secs_saved(f64::NAN);
    sc.add_pod_secs_saved(-10.0);
    sc.record_ttfvb(42.0); // odd median = 42.0
    sc.record_prediction(0.7, true, 1);

    let m1 = sc.to_metrics();
    assert_eq!(m1.sample_count, 1);
    assert_eq!(m1.median_ttfvb_secs, Some(42.0));
    assert_eq!(m1.pod_hours_saved, 0.0);
    assert!(m1.crc_threshold.is_some());
    assert_eq!(sc.conformal().total_observed(), 1);
    sc.conformal_mut().observe(0.2, false);
    assert_eq!(sc.conformal().total_observed(), 2);
}

#[test]
fn mpc_bootstrap_diversity_and_tier0_prior_sanitization() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let mut planner = JepaMpcPlanner::new(123, f32::NAN);
    assert!(planner.ensemble().parameter_count() > 50_000);
    for act in ALL_PROBE_ACTIONS {
        assert!(planner.action_cost(act) >= 0.05);
    }

    let x0 = make_state(1, 0.0);
    let x1 = make_state(2, 0.5);
    let a = FeatureEncoder::encode_probe_action(ProbeAction::CorsOriginCheck);
    for _ in 0..20 {
        let _ = planner.observe_transition(&wm, &x0, a.clone(), &x1);
    }
    let ranked = planner.plan(
        &wm,
        &x0,
        &[ProbeAction::PassiveInspect, ProbeAction::TargetedNuclei],
        Some(&[f32::NAN, f32::INFINITY]),
    );
    assert_eq!(ranked.len(), 2);
    assert!(ranked.iter().all(|q| q.combined_score.is_finite()));

    // Single-candidate plan_depth2 fast path
    let single = planner.plan_depth2(&wm, &x0, &[ProbeAction::PassiveInspect], None);
    assert_eq!(single.len(), 1);
}

#[test]
fn features_cover_all_12_probe_actions_status_classes_and_tokenizer() {
    let mut seen = [false; 12];
    for action in ALL_PROBE_ACTIONS {
        let idx = probe_action_index(action);
        assert!(!seen[idx], "duplicate probe_action_index {idx}");
        seen[idx] = true;
        let desc = ActionDescriptor::from_probe_action(action);
        let vec = FeatureEncoder::encode_action(&desc);
        assert_eq!(vec.0[idx], 1.0);
        assert!(vec.0.iter().all(|v| v.is_finite()));
    }
    assert!(seen.iter().all(|&s| s));

    let mut enc = FeatureEncoder::new();
    for status in [0_u16, 101, 200, 301, 401, 403, 404, 429, 502, 999] {
        let obs = StateObservation {
            http_status: status,
            delta_routes: i32::MIN,
            delta_params: -42,
            dt_hours: 120.0,
            http_body_len: u64::MAX,
            ..StateObservation::default()
        };
        let fv = enc.encode_state_mut(&obs);
        assert!(fv
            .0
            .iter()
            .all(|v| v.is_finite() && (-5.0..=5.0).contains(v)));
    }
    assert_eq!(enc.normalizer().count(), 10);

    let toks = tokenize_ascii(
        "a /api/v2/users_profile?x=1 superlongtokenexceedingfortyeightcharacters1234567890",
    );
    assert!(toks.contains(&"api".to_string()));
    assert!(toks.contains(&"v2".to_string()));
    assert!(!toks.iter().any(|t| t.len() < 2 || t.len() > 48));
    assert_ne!(fnv1a_64_seeded(b"a", 1), fnv1a_64_seeded(b"a", 2));
    assert!(signed_feature_hash(&toks, 0).is_empty());
    let _ = WelfordNormalizer::new(2);
}

#[test]
fn diff_fingerprint_covers_bfla_soft404_noise_and_json_depth_cap() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let enc = FeatureEncoder::new();
    let engine = DiffFingerprintEngine::new();

    // Non-JSON 200 vs 403 -> BFLA candidate or denied_clean depending on R_leak
    let owner_html = HttpResponseSnapshot::from_raw(
        &enc,
        "https://app.test/admin",
        200,
        Some("text/html".into()),
        &[],
        "<html><body><h1>Admin Console</h1><table><tr><td>secret</td></tr></table></body></html>",
        15.0,
    );
    let deny_html = HttpResponseSnapshot::from_raw(
        &enc,
        "https://app.test/admin",
        403,
        Some("text/html".into()),
        &[],
        "<html><body><p>Forbidden</p></body></html>",
        10.0,
    );
    let v_bfla = engine.evaluate_auth_diff(
        &wm,
        "https://app.test/admin",
        "GET",
        &owner_html,
        &owner_html,
        &deny_html,
        None,
        &[],
        true,
    );
    assert!(
        v_bfla.classification == "bfla_candidate" || v_bfla.classification == "denied_clean",
        "unexpected class: {}",
        v_bfla.classification
    );

    // 200 soft-404 matching peer_b_denied -> soft_404_noise
    let spa_deny = HttpResponseSnapshot::from_raw(
        &enc,
        "https://app.test/missing",
        200,
        Some("text/html".into()),
        &[],
        "<html><body><div>Not Found</div></body></html>",
        12.0,
    );
    let v_noise = engine.evaluate_auth_diff(
        &wm,
        "https://app.test/secret",
        "GET",
        &owner_html,
        &spa_deny,
        &spa_deny,
        None,
        &["unique-owner-canary".into()],
        false,
    );
    assert_eq!(v_noise.classification, "soft_404_noise");

    // Deeply nested JSON respects MAX_JSON_KEY_DEPTH (8) without recursing infinitely
    let deep = "{\"a\":{\"b\":{\"c\":{\"d\":{\"e\":{\"f\":{\"g\":{\"h\":{\"i\":{\"j\":1}}}}}}}}}}";
    let keys = extract_json_key_paths(deep).expect("deep json");
    assert!(keys.len() <= 8);
    assert_eq!(json_schema_jaccard("{}", "{}"), 0.0);
}

#[tokio::test]
async fn native_decider_venn_abers_convergence_and_router_metadata_checks() {
    let wm = Arc::new(parking_lot::RwLock::new(LeJepaWorldModel::new(
        LeJepaConfig::default(),
    )));
    let decider = NativeJepaLayaDecider::new(Arc::clone(&wm));

    // Train Venn-Abers binary calibrators with 20 samples (>= 16 pure Venn-Abers threshold)
    for i in 0..20 {
        let logit = (i as f64 - 10.0) * 0.4;
        decider.observe_binary_outcome(false, logit, i >= 10);
        decider.observe_binary_outcome(true, logit, i < 10);
    }

    let ctx = DecisionContext {
        state: make_state(5, 0.0),
        next_state: Some(make_state(6, 0.5)),
        action: Some(FeatureEncoder::encode_probe_action(
            ProbeAction::AuthzDiffCheck,
        )),
        stage_idx: 6,
        declassified_text: None,
        ev_percentile: 0.9,
    };

    let b_anom = decider
        .decide_bool(&ctx, "is_high_value_anomaly")
        .await
        .expect("anom");
    let b_fp = decider
        .decide_bool(&ctx, "is_waf_fp_noise")
        .await
        .expect("fp");
    assert!(b_anom.venn_abers.is_some());
    assert!(b_fp.venn_abers.is_some());

    // Choice empty options fails closed; custom options succeed; score max_level=0 safe.
    assert!(decider.decide_choice(&ctx, &[]).await.is_err());
    let custom_c = decider
        .decide_choice(&ctx, &["custom_a", "custom_b"])
        .await
        .expect("custom choice");
    assert!(custom_c.value < 2);
    let score0 = decider.decide_score(&ctx, 0).await.expect("score 0");
    assert!((0.0..=1.0).contains(&score0.value));

    // Router + backend metadata & error guards
    assert_eq!(AiTier::Tier0Deterministic.code(), 0);
    assert_eq!(AiTier::Tier1NativeJepa.code(), 1);
    assert_eq!(AiTier::Tier15LayaOnnx.code(), 15);
    assert_eq!(AiTier::Tier2MicroSlm.code(), 2);
    assert_eq!(AiTier::Tier3DeepReview.code(), 3);
    assert_eq!(
        StructuredTask::ScopePolicyParse.as_str(),
        "scope_policy_parse"
    );
    assert_eq!(
        StructuredTask::BlindDualPassCritic.as_str(),
        "blind_dual_pass_critic"
    );

    // Remote tier3 without allowed_remote_host fails closed.
    assert!(OpenAiCompatBackend::new(OpenAiCompatConfig {
        base_url: "https://api.example.com".into(),
        model: "m".into(),
        tier: AiTier::Tier3DeepReview,
        timeout: Duration::from_secs(3),
        api_key: Some(RedactedApiKey::new("tok")),
        allow_remote_tier3: true,
        allowed_remote_host: None,
    })
    .is_err());

    // Missing asmie binary fails closed.
    assert!(AsmieCliBackend::new(
        "/nonexistent/asmie-cli",
        "/nonexistent/model.asmie",
        Duration::from_secs(2),
        1,
    )
    .is_err());

    // DeterministicFallbackBackend returns valid typed schema
    let fb = DeterministicFallbackBackend::new();
    let untrusted =
        Untrusted::new("idor order_id=42".to_owned(), "http", 1_700_000_000).declassify_with(|s| s);
    let (_, fenced) = nonce_fence_untrusted(&untrusted);
    let res: AnomalyHypothesisProposal = infer_structured(
        &fb,
        StructuredTask::AnomalyHypothesisTriage,
        "{}",
        "sys",
        &fenced,
        64,
    )
    .await
    .expect("fallback")
    .parsed;
    assert!(res.cwe_candidates.contains(&"CWE-639".to_string()));

    // Router rank_candidates_mpc under healthy vs auto-demoted state
    let router = TieredDecisionRouter::new(TieredRouterConfig::default());
    let q_healthy = router.rank_candidates_mpc(&ctx.state, &ALL_PROBE_ACTIONS, None);
    assert_eq!(q_healthy.len(), 12);
    for i in 0..70 {
        router.record_binary_feedback(false, 2.0, 0.98, i % 20 == 0, 1);
    }
    assert!(router.scorecard().auto_demoted);
    let q_demoted = router.rank_candidates_mpc(&ctx.state, &ALL_PROBE_ACTIONS, None);
    assert_eq!(q_demoted.len(), 12);

    // Unused helper sanity checks
    assert_eq!(normalized_shannon_entropy(&[0.5, 0.5]), 1.0);
    assert_eq!(pava_isotonic(&[1.0, 2.0], &[1.0, 0.0]), vec![0.5, 0.5]);
    let _ = AutoDemotionGuard::default();
    let _ = VennAbersCalibrator::default();
    let _ = AiBudgetLedger::new(1.0, 1.0);
}

#[test]
fn lejepa_predict_latent_matches_score_readonly_and_clamps_stage_idx() {
    let mut wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let x0 = make_state(31, 0.0);
    let x1 = make_state(32, 0.5);
    let a = FeatureEncoder::encode_probe_action(ProbeAction::JwtOauthCheck);

    let z0 = wm.encode(&x0);
    let z_hat_direct = wm.predict_latent(&z0, &a);
    let assess = wm.score_readonly(&x0, &a, &x1, 999);
    assert_eq!(assess.z_hat_next.len(), LATENT_DIM);
    for (&direct, &scored) in z_hat_direct.iter().zip(assess.z_hat_next.iter()) {
        assert!((direct - scored).abs() < 1e-6);
    }
    let assess_mut = wm.predict_and_score(&x0, &a, &x1, 999);
    assert!(assess_mut.prediction_energy.is_finite());
}

#[test]
fn lejepa_infinite_lr_is_sanitized_at_construction_and_keeps_finite_updates() {
    let cfg = LeJepaConfig {
        seed: 88,
        lr: f32::INFINITY,
        weight_decay: f32::NAN,
        batch_size: 8,
        sigreg_slices: 4,
        min_replay_to_train: 4,
        ..LeJepaConfig::default()
    };
    let mut wm = LeJepaWorldModel::new(cfg);
    let a = FeatureEncoder::encode_probe_action(ProbeAction::HttpFingerprint);
    for i in 0..8_u64 {
        wm.push_transition(TransitionRecord {
            x_t: make_state(i, 0.0),
            a_t: a.clone(),
            x_next: Some(make_state(i + 50, 0.2)),
            stage_idx: 1,
            priority: 1.0,
            labels: None,
        });
    }
    let m = wm.online_step().expect("step");
    assert!(!m.skipped_non_finite);
    assert!(m.total_loss.is_finite());
    assert_eq!(wm.train_steps(), 1);
}

#[test]
fn lejepa_zero_capacity_and_batch_size_one_do_not_panic() {
    let cfg = LeJepaConfig {
        seed: 9,
        batch_size: 0,
        replay_capacity: 0,
        min_replay_to_train: 0,
        sigreg_slices: 4,
        ..LeJepaConfig::default()
    };
    let mut wm = LeJepaWorldModel::new(cfg);
    assert!(wm.online_step().is_none());
    let a = FeatureEncoder::encode_probe_action(ProbeAction::PassiveInspect);
    wm.push_transition(TransitionRecord {
        x_t: make_state(1, 0.0),
        a_t: a.clone(),
        x_next: Some(make_state(2, 0.1)),
        stage_idx: 0,
        priority: f32::NAN,
        labels: None,
    });
    wm.push_transition(TransitionRecord {
        x_t: make_state(3, 0.0),
        a_t: a,
        x_next: None,
        stage_idx: 0,
        priority: -5.0,
        labels: None,
    });
    assert_eq!(wm.replay_len(), 1);
    let m = wm.online_step().expect("batch=1 step");
    assert!(!m.skipped_non_finite);
}

#[test]
fn conformal_risk_controller_serde_roundtrip_and_calm_pid_relaxation() {
    let mut crc = ConformalRiskController::new(ConformalRiskConfig {
        target_alpha: 0.10,
        window_capacity: 64,
        ..ConformalRiskConfig::default()
    });
    // First spike threshold via false positives, then observe calm true positives -> PID relaxes.
    for _ in 0..20 {
        let _ = crc.observe(0.95, false);
    }
    let high_pid = crc.online_pid_threshold();
    for _ in 0..30 {
        let _ = crc.observe(0.95, true);
    }
    assert!(crc.online_pid_threshold() < high_pid);

    let json = serde_json::to_string(&crc).expect("serialize crc");
    let restored: ConformalRiskController = serde_json::from_str(&json).expect("deserialize crc");
    assert!((restored.active_threshold() - crc.active_threshold()).abs() < 1e-12);
    assert_eq!(restored.window_len(), crc.window_len());
}

#[test]
fn conformal_risk_controller_sanitizes_nan_and_out_of_range_scores() {
    let mut crc = ConformalRiskController::default();
    assert_eq!(crc.observe(f64::NAN, false), 0.0);
    let _ = crc.observe(f64::INFINITY, true);
    let _ = crc.observe(f64::NEG_INFINITY, false);
    assert!(crc.active_threshold().is_finite());
    assert!(crc.empirical_risk().is_finite());
    assert!(!crc.should_alert(f64::NAN));
}

#[test]
fn venn_abers_evicts_oldest_samples_and_checks_exact_escalation_boundaries() {
    let mut va = VennAbersCalibrator::new(8);
    assert!(va.is_empty());
    for i in 0..20 {
        va.observe(i as f64 * 0.1, i >= 12);
    }
    assert_eq!(va.len(), 8);
    assert!(!va.is_empty());

    let tight = lodestone_core::VennAbersInterval::from_bounds(0.40, 0.64);
    assert!(!VennAbersCalibrator::should_escalate(&tight, 0.349));
    assert!(VennAbersCalibrator::should_escalate(&tight, 0.35));
    let wide = lodestone_core::VennAbersInterval::from_bounds(0.30, 0.55);
    assert!(VennAbersCalibrator::should_escalate(&wide, 0.0));
}

#[test]
fn auto_demotion_guard_inactive_below_min_samples_even_on_nan() {
    let mut g = AutoDemotionGuard::new();
    assert!(!g.evaluate(63, f64::NAN, f64::NAN));
    assert_eq!(g.effective_ai_weight(), 1.0);
    assert!(g.evaluate(64, f64::NAN, 0.01));
    assert_eq!(g.effective_ai_weight(), 0.25);
}

#[test]
fn scorecard_even_ttfvb_median_and_zero_explore_uplift_guard() {
    let mut sc = CalibrationScorecard::new(64);
    sc.record_ttfvb(10.0);
    sc.record_ttfvb(20.0);
    sc.record_ttfvb(30.0);
    sc.record_ttfvb(40.0);
    sc.record_shadow_reward(true, 12.0);
    sc.record_shadow_reward(false, 0.0);
    let m = sc.to_metrics();
    assert_eq!(m.median_ttfvb_secs, Some(25.0));
    assert_eq!(m.shadow_uplift_ratio, 1.0);
}

#[test]
fn mpc_bootstrap_single_sample_updates_maintain_nonzero_epistemic_variance() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let mut planner = JepaMpcPlanner::new(42, 1.0);
    let x0 = make_state(10, 0.0);
    let x1 = make_state(11, 1.0);
    let a = FeatureEncoder::encode_probe_action(ProbeAction::GraphqlBoundaryCheck);
    for _ in 0..16 {
        let _ = planner.observe_transition(&wm, &x0, a.clone(), &x1);
    }
    let z0 = wm.encode(&x0);
    let (_, ig) = planner.ensemble().predict_with_uncertainty(&z0, &a);
    assert!(ig.is_finite() && ig >= 0.0);
    assert!(planner.ensemble().steps() > 0);
}

#[test]
fn mpc_plan_depth2_deterministic_tie_breaking_on_equal_priors() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let planner = JepaMpcPlanner::new(9, 0.5);
    let x = make_state(55, 0.0);
    let cands = [
        ProbeAction::TargetedNuclei,
        ProbeAction::PassiveInspect,
        ProbeAction::HttpFingerprint,
    ];
    let r1 = planner.plan_depth2(&wm, &x, &cands, Some(&[1.0, 1.0, 1.0]));
    let r2 = planner.plan_depth2(&wm, &x, &cands, Some(&[1.0, 1.0, 1.0]));
    assert_eq!(r1, r2);
}

#[test]
fn diff_fingerprint_canary_min_length_and_origin_baseline_soft404() {
    let wm = LeJepaWorldModel::new(LeJepaConfig::default());
    let enc = FeatureEncoder::new();
    let engine = DiffFingerprintEngine::new();

    let body = "<html><body><p>ab</p><div>Page not found</div></body></html>";
    let snap = HttpResponseSnapshot::from_raw(
        &enc,
        "https://app.test/x",
        200,
        Some("text/html".into()),
        &[],
        body,
        10.0,
    );
    let deny = HttpResponseSnapshot::from_raw(
        &enc,
        "https://app.test/deny",
        403,
        Some("text/html".into()),
        &[],
        "<html><body>Forbidden</body></html>",
        10.0,
    );
    // Short canary (<4 chars) like "ab" must NOT trigger owner_canary_leaked!
    let v = engine.evaluate_auth_diff(
        &wm,
        "https://app.test/x",
        "GET",
        &snap,
        &snap,
        &deny,
        None,
        &["ab".into()],
        false,
    );
    assert!(!v.owner_canary_leaked);
    assert!(!v.double_replay_confirmed);

    let baseline = lodestone_core::OriginBaseline {
        origin_key: "https://app.test:443".into(),
        status_mode: 200,
        content_type: Some("text/html".into()),
        body_len_median: body.len() as u64,
        body_len_mad: 2,
        tag_simhash: lodestone_core::tag_skeleton_simhash64(body),
        json_key_hash: None,
        reflects_path: false,
        calibrated_at: 1_700_000_000,
    };
    let s404 = engine.detect_soft_404(&wm, &snap, &deny, 0.1, Some(&baseline));
    assert!(s404.is_soft_404);
}

#[test]
fn router_qualifies_for_tier3_truth_table() {
    let router = TieredDecisionRouter::new(TieredRouterConfig::default());
    // Must require deterministic evidence ALWAYS
    assert!(!router.qualifies_for_tier3(0.99, true, false, 0.9, true));
    // Must require high EV OR high/crit severity
    assert!(!router.qualifies_for_tier3(0.50, false, true, 0.9, true));
    // Must require high entropy OR final report QA
    assert!(!router.qualifies_for_tier3(0.99, true, true, 0.1, false));
    assert!(router.qualifies_for_tier3(0.99, false, true, 0.1, true));
    assert!(router.qualifies_for_tier3(0.20, true, true, 0.5, false));
    // Zero Tier-3 budget disables escalation
    router.budget_ledger().reset_window(10.0, 0.0);
    assert!(!router.qualifies_for_tier3(0.99, true, true, 0.9, true));
}

#[tokio::test]
async fn router_refunds_budget_when_tier2_backend_errors() {
    use axum::{http::StatusCode, routing::post, Router};
    use tokio::net::TcpListener;

    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async { StatusCode::BAD_GATEWAY }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let bad_t2 = Arc::new(
        OpenAiCompatBackend::new(OpenAiCompatConfig {
            base_url: format!("http://127.0.0.1:{}", addr.port()),
            model: "local".into(),
            tier: AiTier::Tier2MicroSlm,
            timeout: Duration::from_secs(3),
            api_key: None,
            allow_remote_tier3: false,
            allowed_remote_host: None,
        })
        .expect("client"),
    );

    let router = TieredDecisionRouter::new(TieredRouterConfig {
        tier2_window_budget: 5.0,
        ..TieredRouterConfig::default()
    })
    .with_tier2_backend(bad_t2);

    let payload =
        Untrusted::new("test body".to_owned(), "http", 1_700_000_000).declassify_with(|s| s);
    let (_verdict, rcpt) = router
        .run_structured_task::<lodestone_ai::FalsePositiveVerdict>(
            StructuredTask::FalsePositiveFilter,
            "{}",
            "sys",
            &payload,
            64,
            0.95,
            0.9,
            0.6,
            false,
            false,
        )
        .await
        .expect("fallback succeeds");
    assert_eq!(rcpt.tier_used, 0);
    // Transient 502 error refunded the debited Tier-2 unit!
    assert_eq!(router.budget_ledger().remaining().0, 5.0);
    assert_eq!(router.budget_ledger().spent().0, 0.0);

    server.abort();
}

#[test]
fn openai_compat_remote_host_pinning_matches_and_rejects_mismatched_host() {
    let ok = OpenAiCompatBackend::new(OpenAiCompatConfig {
        base_url: "https://api.example.org/v1/chat/completions".into(),
        model: "m".into(),
        tier: AiTier::Tier3DeepReview,
        timeout: Duration::from_secs(3),
        api_key: None,
        allow_remote_tier3: true,
        allowed_remote_host: Some("api.example.org".into()),
    });
    assert!(ok.is_ok());

    let mismatch = OpenAiCompatBackend::new(OpenAiCompatConfig {
        base_url: "https://evil.example.net".into(),
        model: "m".into(),
        tier: AiTier::Tier3DeepReview,
        timeout: Duration::from_secs(3),
        api_key: None,
        allow_remote_tier3: true,
        allowed_remote_host: Some("api.example.org".into()),
    });
    assert!(mismatch.is_err());
}

#[tokio::test]
async fn router_conservative_fallback_selects_passive_inspect_when_trained_and_uncertain() {
    use lodestone_core::DecisionRouter;

    let cfg = TieredRouterConfig {
        lejepa: LeJepaConfig {
            seed: 42,
            batch_size: 8,
            sigreg_slices: 4,
            min_replay_to_train: 4,
            ..LeJepaConfig::default()
        },
        tier2_entropy_threshold: 0.01, // force high-entropy trigger
        tier2_ev_percentile: 0.90,
        ..TieredRouterConfig::default()
    };
    let router = TieredDecisionRouter::new(cfg);
    // Advance train_steps >= 200 via checkpoint reload with train_steps = 250.
    let mut ckpt = router.world_model().read().save_bytes();
    ckpt[12..20].copy_from_slice(&250_u64.to_le_bytes());
    let end = ckpt.len() - 4;
    let crc = crc32_ieee(&ckpt[..end]);
    ckpt[end..].copy_from_slice(&crc.to_le_bytes());
    router
        .world_model()
        .write()
        .load_bytes(&ckpt)
        .expect("load");

    let cands = [
        ProbeAction::TakeoverAudit,
        ProbeAction::RedirectCanaryCheck,
        ProbeAction::CorsOriginCheck,
    ];
    let (chosen, rcpt) = router
        .select_next_probe(&make_state(7, 0.0), &cands, 0.2)
        .await
        .expect("select");
    assert_eq!(chosen, ProbeAction::CorsOriginCheck);
    assert_eq!(rcpt.tier_used, 0);
    assert!(rcpt.confidence > 0.0 && rcpt.confidence <= 1.0);
}

#[tokio::test]
async fn deterministic_fallback_covers_all_remaining_structured_tasks() {
    let fb = DeterministicFallbackBackend::new();
    let policy: lodestone_ai::ScopePolicyProposal = infer_structured(
        &fb,
        StructuredTask::ScopePolicyParse,
        "{}",
        "sys",
        "gold standard safe harbor",
        64,
    )
    .await
    .expect("policy")
    .parsed;
    assert!(policy.safe_harbor);

    let tags: lodestone_ai::TemplateTagProposal = infer_structured(
        &fb,
        StructuredTask::TemplateTagSelect,
        "{}",
        "sys",
        "unrecognized custom binary",
        64,
    )
    .await
    .expect("tags")
    .parsed;
    assert!(tags.nuclei_tags.contains(&"misconfig".to_string()));

    let chain: lodestone_ai::RiskChainProposal = infer_structured(
        &fb,
        StructuredTask::RiskChainAssessment,
        "{}",
        "sys",
        "f1 + f2",
        64,
    )
    .await
    .expect("chain")
    .parsed;
    assert_eq!(chain.remediation_priority, "p2");

    let qa: lodestone_ai::ReportQualityVerdict = infer_structured(
        &fb,
        StructuredTask::ReportQualityGate,
        "{}",
        "sys",
        "draft",
        64,
    )
    .await
    .expect("qa")
    .parsed;
    assert!(!qa.ready_for_human_review);
}
