//! Exhaustive unit, property, mock-HTTP, Chaos zip-bomb, and LIVE sibling-binary
//! (`caplock policy validate` + `L.A.Z.A.R.U.S.` `harness.scope verify/check`) test suite
//! for `lodestone-scope`.

use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::net::{IpAddr, Ipv4Addr};
use std::path::Path;
use std::process::Command;
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use ipnet::IpNet;
use lodestone_core::{
    AssetKind, AutomationPolicy, ChaosIndexEntry, DeltaEventKind, PayoutTable, Platform,
    PodProfile, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeAction, ScopeCandidate,
    ScopeDecision, ScopeDenyReason, ScopeEvaluator,
};
use lodestone_scope::{
    canonical_chaos_program_id, canonicalize_domain, canonicalize_scope_identifier,
    compute_policy_blake3, compute_scope_blake3, decode_seen_hashes_zblob, diff_program_catalogs,
    diff_program_records, encode_seen_hashes_zblob, export_caplock_toml, export_lazarus_allow_txt,
    extract_and_diff_chaos_zip, extract_policy_from_text, finalize_program_record, hash_fqdn_u64,
    is_chaos_timestamp_newer, is_public_suffix_only, is_safe_chaos_member_name, parse_security_txt,
    sanitize_chaos_line, seed_seen_hashes_from_lines, url_path_matches_prefix,
    validate_asn_cidr_expansion, validate_chaos_zip_url, write_caplock_toml_atomic,
    write_lazarus_scope_atomic, BountyTargetsDataConnector, BugcrowdDirectConnector,
    CaplockExportOptions, ChaosError, ChaosIndexFetch, ChaosProgramWatermark,
    ChaosPublicDatasetConnector, ChaosZipLimits, CompiledScopeAst, DiscloseIoConnector,
    FeedFetchResult, FeedFetchState, HackenProofDirectConnector, HackerOneDirectConnector,
    ImmunefiDirectConnector, IntigritiDirectConnector, LocalFixtureConnector, ScopeConnector,
    SecurityTxtFetcher, YesWeHackDirectConnector,
};
use proptest::prelude::*;
use tempfile::TempDir;
use tokio::net::TcpListener;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn make_program(
    id: &str,
    platform: Platform,
    includes: Vec<(&str, Option<&str>, bool)>,
    excludes: Vec<(&str, Option<&str>)>,
) -> ProgramRecord {
    let inc_rules = includes
        .into_iter()
        .map(|(raw, hint, inc_apex)| {
            canonicalize_scope_identifier(raw, hint, false, inc_apex, true, true, None, None)
        })
        .collect();
    let exc_rules = excludes
        .into_iter()
        .map(|(raw, hint)| {
            canonicalize_scope_identifier(raw, hint, true, false, false, false, None, None)
        })
        .collect();

    let mut rec = ProgramRecord {
        program_id: id.to_owned(),
        platform,
        name: id.to_owned(),
        url: format!(
            "https://hackerone.com/{}",
            id.split(':').nth(1).unwrap_or(id)
        ),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy::default(),
        payout_table: PayoutTable {
            low: Some((100, 500)),
            medium: Some((500, 2_000)),
            high: Some((2_000, 7_500)),
            critical: Some((7_500, 25_000)),
        },
        includes: inc_rules,
        excludes: exc_rules,
        scope_blake3: String::new(),
        policy_blake3: String::new(),
        fetched_at_unix: 1_767_000_000,
    };
    finalize_program_record(&mut rec).expect("finalize");
    rec
}

fn build_zip_bytes(files: &[(&str, &[u8], CompressionMethod)]) -> Vec<u8> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut cursor);
        for (name, data, method) in files {
            let opts = SimpleFileOptions::default().compression_method(*method);
            writer.start_file(*name, opts).expect("start file");
            writer.write_all(data).expect("write data");
        }
        writer.finish().expect("finish zip");
    }
    cursor.into_inner()
}

#[test]
fn ast_canonicalization_psl_url_boundaries_exclusions_and_cnames() {
    // 1. IDNA, trailing dot, lowercase canonicalization.
    assert_eq!(
        canonicalize_domain("API.Example.COM.").unwrap(),
        "api.example.com"
    );
    assert_eq!(
        canonicalize_domain("bücher.example.com").unwrap(),
        "xn--bcher-kva.example.com"
    );

    // 2. Malformed / forbidden inputs rejected fail-closed.
    for bad in [
        "",
        "api.example.com\0",
        "api.example.com\n",
        "api .example.com",
        "user:pass@example.com",
        "api\\example.com",
        "fe80::1%eth0",
        "*.example.com",
        "999.999.999.999",
    ] {
        assert!(
            canonicalize_domain(bad).is_err(),
            "expected malformed domain `{bad:?}` to fail"
        );
    }

    // 3. PSL wildcard guard rejects shared suffixes & multi/mid-label wildcards -> UnsupportedManual.
    for bad_wild in [
        "*.co.uk",
        "*.amazonaws.com",
        "*.s3.amazonaws.com",
        "*.github.io",
        "*.azurewebsites.net",
        "*.com",
        "*.*.example.com",
        "api-*.example.com",
        "foo.*.example.com",
    ] {
        let rule =
            canonicalize_scope_identifier(bad_wild, None, false, false, true, true, None, None);
        assert!(
            matches!(rule.kind, AssetKind::UnsupportedManual { .. }),
            "expected `{bad_wild}` to fail closed as UnsupportedManual, got {:?}",
            rule.kind
        );
    }
    assert!(is_public_suffix_only("co.uk"));
    assert!(is_public_suffix_only("amazonaws.com"));
    assert!(is_public_suffix_only("github.io"));
    assert!(!is_public_suffix_only("acme.example.com"));

    // 4. Segment-boundary URL path matching (`/v2` != `/v20`).
    assert!(url_path_matches_prefix("/v2", "/v2"));
    assert!(url_path_matches_prefix("/v2/", "/v2"));
    assert!(url_path_matches_prefix("/v2/users", "/v2"));
    assert!(!url_path_matches_prefix("/v20", "/v2"));
    assert!(!url_path_matches_prefix("/v2-beta", "/v2"));

    // 5. Full AST evaluation: HardBlock > Exclusion > Policy > Include > Deny.
    let prog = make_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![
            ("*.acme.example", None, false),
            ("https://api.strict.example/v2", None, false),
            ("203.0.113.0/24", None, false),
            ("169.254.169.254", None, false), // Even if mistakenly included, IMDS MUST be blocked!
            ("repo:github.com/acme/backend", Some("source_code"), false),
        ],
        vec![
            ("payments.acme.example", None),
            ("*.staging.acme.example", None),
            ("https://api.strict.example/v2/admin", None),
            ("203.0.113.128/25", None),
            ("excluded-cname.vendor.example", None),
        ],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    // Wildcard include_apex=false denies bare apex, allows sub, denies excluded sub.
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "app.acme.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(!ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "acme.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "payments.acme.example".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "db.staging.acme.example".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // UrlPrefix segment boundary + path exclusion + dot-segment traversal bypass check.
    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://api.strict.example/v2/items".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(!ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://api.strict.example/v20/items".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://api.strict.example/v2/admin/keys".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://api.strict.example/v2/items/../admin/keys".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    // `/v2/administrator` is NOT excluded by `/v2/admin` (segment boundary!).
    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://api.strict.example/v2/administrator".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // Hard-blocked IMDS / RFC1918 / NAT64 / 6to4 / Teredo always denied even if listed in includes!
    for blocked_ip in [
        "169.254.169.254",
        "10.0.0.1",
        "127.0.0.1",
        "0.0.0.1",
        "198.18.0.1",
        "240.0.0.1",
        "::ffff:169.254.169.254",
        "::169.254.169.254",
        "64:ff9b::169.254.169.254",
        "64:ff9b:1::1",
        "2001::1",
        "2002:c0a8:0101::1",
        "fd00:ec2::254",
    ] {
        let ip = IpAddr::from_str(blocked_ip).unwrap();
        assert!(
            matches!(
                ast.evaluate(&ScopeCandidate::Ip { ip }, ScopeAction::ActiveSafe),
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::HardBlockedInfra { .. }
                }
            ),
            "expected hard-block on {blocked_ip}"
        );
        assert!(matches!(
            ast.evaluate_ip(ip, ScopeAction::ActiveSafe),
            ScopeDecision::Deny {
                reason: ScopeDenyReason::HardBlockedInfra { .. }
            }
        ));
    }

    // CIDR inclusion vs CIDR exclusion precedence.
    assert!(ast
        .evaluate(
            &ScopeCandidate::Ip {
                ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 10))
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate_ip(
            IpAddr::V4(Ipv4Addr::new(203, 0, 113, 200)),
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // CNAME chain validation catches metadata hostnames and excluded CNAME targets (`#14 §5`).
    assert!(ast
        .evaluate_cname_chain(
            &["edge.cdn.example".into(), "origin.acme.example".into()],
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate_cname_chain(
            &["metadata.google.internal".into()],
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate_cname_chain(
            &["ok.example".into(), "excluded-cname.vendor.example".into()],
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // SourceRepo matching.
    assert!(ast
        .evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "https://github.com/acme/backend.git".into()
            },
            ScopeAction::WhiteboxRepo
        )
        .is_allowed());

    // ASN prefix expansion cap (`<= /16` v4, `<= /48` v6).
    let asn_cidrs: Vec<IpNet> = vec![
        "198.51.100.0/24".parse().unwrap(),    // OK (public, >= /16)
        "198.51.0.0/15".parse().unwrap(),      // Rejected (> /16)
        "2001:db8:abcd::/48".parse().unwrap(), // OK (>= /48)
        "2001:db8::/32".parse().unwrap(),      // Rejected (> /48)
        "10.0.0.0/24".parse().unwrap(),        // Rejected (RFC1918)
        "203.0.113.128/25".parse().unwrap(),   // Rejected (excluded CIDR)
    ];
    let (accepted, rejected) = validate_asn_cidr_expansion(&asn_cidrs, &ast, ScopeAction::Passive);
    assert_eq!(accepted.len(), 2);
    assert_eq!(rejected.len(), 4);
}

#[test]
fn policy_extraction_and_passive_only_enforcement() {
    let prose = r#"
        We operate under Gold Standard Safe Harbor.
        Rate limit: maximum 30 requests per minute (0.5 req/sec).
        Include header X-HackerOne-Research: researcher-lodestone
        No automated scanners are permitted on production endpoints.
        Denial of service and social engineering are strictly prohibited.
    "#;
    let extracted = extract_policy_from_text(prose, ProgramPolicy::default());
    assert_eq!(extracted.safe_harbor, SafeHarborTier::Full);
    assert_eq!(extracted.automation_mode, AutomationPolicy::PassiveOnly);
    assert!((extracted.max_rps - 0.5).abs() < 1e-6);
    assert_eq!(
        extracted
            .required_headers
            .get("X-HackerOne-Research")
            .map(String::as_str),
        Some("researcher-lodestone")
    );

    let mut prog = make_program(
        "hackerone:passive-co",
        Platform::HackerOne,
        vec![("app.passive.example", None, false)],
        vec![],
    );
    prog.policy = extracted;
    finalize_program_record(&mut prog).unwrap();

    let ast = CompiledScopeAst::from_program(&prog);
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "app.passive.example".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "app.passive.example".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
}

#[test]
fn jcs_diff_engine_order_independence_and_all_delta_variants() {
    let p1 = make_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![
            ("api.acme.example", None, false),
            ("web.acme.example", None, false),
        ],
        vec![("admin.acme.example", None)],
    );
    // Reverse order -> MUST produce identical BLAKE3 hashes and ZERO diff events.
    let p1_reordered = make_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![
            ("web.acme.example", None, false),
            ("api.acme.example", None, false),
        ],
        vec![("admin.acme.example", None)],
    );
    assert_eq!(p1.scope_blake3, p1_reordered.scope_blake3);
    assert_eq!(p1.policy_blake3, p1_reordered.policy_blake3);
    assert_eq!(
        compute_scope_blake3(&p1.includes, &p1.excludes).unwrap(),
        p1.scope_blake3
    );
    assert_eq!(compute_policy_blake3(&p1.policy).unwrap(), p1.policy_blake3);
    assert!(diff_program_records(Some(&p1), &p1_reordered, 1000).is_empty());

    // Initial launch emits ProgramLaunched + ScopeAssetAdded + ExclusionAdded.
    let launch_events = diff_program_records(None, &p1, 1000);
    assert!(launch_events
        .iter()
        .any(|e| e.kind == DeltaEventKind::ProgramLaunched));
    assert_eq!(
        launch_events
            .iter()
            .filter(|e| e.kind == DeltaEventKind::ScopeAssetAdded)
            .count(),
        2
    );

    // Mutated v2: remove web, add mobile-api, add exclusion billing, upgrade bounty, downgrade to PassiveOnly.
    let mut p2 = make_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![
            ("api.acme.example", None, false),
            ("mobile-api.acme.example", None, false),
        ],
        vec![("admin.acme.example", None), ("billing.acme.example", None)],
    );
    p2.payout_table.critical = Some((10_000, 50_000));
    p2.policy.automation_mode = AutomationPolicy::PassiveOnly;
    finalize_program_record(&mut p2).unwrap();

    let deltas = diff_program_records(Some(&p1), &p2, 2000);
    let kinds: Vec<DeltaEventKind> = deltas.iter().map(|e| e.kind).collect();
    assert!(kinds.contains(&DeltaEventKind::ScopeAssetAdded));
    assert!(kinds.contains(&DeltaEventKind::ScopeAssetRemoved));
    assert!(kinds.contains(&DeltaEventKind::ExclusionAdded));
    assert!(kinds.contains(&DeltaEventKind::BountyUpgraded));
    assert!(kinds.contains(&DeltaEventKind::PolicyChanged));

    // Verify revocation flags on removed asset, new exclusion, and downgraded policy.
    for ev in &deltas {
        if matches!(
            ev.kind,
            DeltaEventKind::ScopeAssetRemoved
                | DeltaEventKind::ExclusionAdded
                | DeltaEventKind::PolicyChanged
        ) {
            assert!(
                ev.detail_json.contains("\"revoke_active_jobs\":true"),
                "expected revoke_active_jobs on {:?}",
                ev.kind
            );
        }
    }

    // Batch catalog diff matches single diff idempotently.
    let batch = diff_program_catalogs(std::slice::from_ref(&p1), std::slice::from_ref(&p2), 2000);
    assert_eq!(batch, deltas);
}

#[test]
fn chaos_zip_bomb_dirty_line_url_pin_and_zblob_guards() {
    // 1. Live schema deserialization (both optional `swag` absent and present, uppercase `URL`).
    let live_sample_json = r#"[
      {
        "name": "1inch",
        "program_url": "https://hackenproof.com/1inch/1inch-smart-contract",
        "URL": "https://chaos-data.projectdiscovery.io/1inch.zip",
        "count": 0,
        "change": 0,
        "is_new": false,
        "platform": "hackenproof",
        "bounty": true,
        "last_updated": "2026-12-30T00:10:03.545555558Z"
      },
      {
        "name": "Alohi",
        "program_url": "https://hackerone.com/alohi",
        "URL": "https://chaos-data.projectdiscovery.io/alohi.zip",
        "count": 88,
        "change": 2,
        "is_new": true,
        "platform": "hackerone",
        "bounty": true,
        "last_updated": "2026-12-30T00:11:00Z",
        "swag": true
      }
    ]"#;
    let parsed: Vec<ChaosIndexEntry> = serde_json::from_str(live_sample_json).expect("live schema");
    assert_eq!(parsed.len(), 2);
    assert!(!parsed[0].swag);
    assert!(parsed[1].swag);
    assert_eq!(canonical_chaos_program_id(&parsed[1]), "hackerone:alohi");
    assert!(is_chaos_timestamp_newer(
        "2026-12-30T00:10:03.545555558Z",
        "2026-12-23"
    ));
    assert!(!is_chaos_timestamp_newer(
        "2026-12-23T00:00:00Z",
        "2026-12-23"
    ));

    // 2. Strict URL pinning & member name safety.
    assert!(validate_chaos_zip_url("https://chaos-data.projectdiscovery.io/alohi.zip").is_ok());
    for bad_url in [
        "http://chaos-data.projectdiscovery.io/alohi.zip",
        "https://evil.example/alohi.zip",
        "https://chaos-data.projectdiscovery.io/../secret.zip",
        "https://chaos-data.projectdiscovery.io/alohi.zip?x=1",
        "https://chaos-data.projectdiscovery.io/sub/alohi.zip",
    ] {
        assert!(matches!(
            validate_chaos_zip_url(bad_url),
            Err(ChaosError::InvalidArchiveUrl(_))
        ));
    }
    assert!(is_safe_chaos_member_name("alohi.com.txt"));
    assert!(!is_safe_chaos_member_name("../etc/passwd.txt"));
    assert!(!is_safe_chaos_member_name("subdir/alohi.com.txt"));
    assert!(!is_safe_chaos_member_name(".hidden.txt"));
    assert!(!is_safe_chaos_member_name("payload.sh"));

    // 3. Dirty-line sanitizer explicitly catches live-observed `u003ewww.coinspot.com.au`!
    assert_eq!(sanitize_chaos_line("u003ewww.coinspot.com.au"), None);
    assert_eq!(sanitize_chaos_line("u003cscript.coinspot.com.au"), None);
    assert_eq!(sanitize_chaos_line("*.wild.coinspot.com.au"), None);
    assert_eq!(
        sanitize_chaos_line("  WWW.CoinSpot.com.au. "),
        Some("www.coinspot.com.au".into())
    );

    let prog = make_program(
        "hackerone:alohi",
        Platform::HackerOne,
        vec![("*.alohi.com", None, true)],
        vec![("payments.alohi.com", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    let limits = ChaosZipLimits::default();

    // 4. Zip-bomb: > 512 entries rejected.
    let many_names: Vec<String> = (0..515).map(|i| format!("d{i}.txt")).collect();
    let many_files: Vec<(&str, &[u8], CompressionMethod)> = many_names
        .iter()
        .map(|n| {
            (
                n.as_str(),
                b"a.alohi.com\n".as_slice(),
                CompressionMethod::Deflated,
            )
        })
        .collect();
    let too_many_zip = build_zip_bytes(&many_files);
    assert!(matches!(
        extract_and_diff_chaos_zip(&too_many_zip, &ast, &[], &limits),
        Err(ChaosError::ZipBombRejected { .. })
    ));

    // 5. Path traversal member name rejected (`../evil.txt`).
    let traversal_zip = build_zip_bytes(&[(
        "../evil.txt",
        b"app.alohi.com\n",
        CompressionMethod::Deflated,
    )]);
    assert!(matches!(
        extract_and_diff_chaos_zip(&traversal_zip, &ast, &[], &limits),
        Err(ChaosError::UnsafeMemberName(_))
    ));

    // 6. High compression ratio (> 100x) zip bomb rejected!
    let zeros = vec![b'a'; 2 * 1024 * 1024]; // 2 MiB of 'a' compresses to ~2 KiB (> 400x ratio!)
    let ratio_bomb_zip = build_zip_bytes(&[("bomb.txt", &zeros, CompressionMethod::Deflated)]);
    assert!(matches!(
        extract_and_diff_chaos_zip(&ratio_bomb_zip, &ast, &[], &limits),
        Err(ChaosError::ZipBombRejected { .. })
    ));

    // 7. Per-entry uncompressed ceiling tripped via custom low limit.
    let small_limits = ChaosZipLimits {
        max_entry_uncompressed_bytes: 64,
        max_total_uncompressed_bytes: 128,
        ..limits
    };
    let oversize_entry =
        build_zip_bytes(&[("alohi.com.txt", &[b'x'; 200], CompressionMethod::Stored)]);
    assert!(matches!(
        extract_and_diff_chaos_zip(&oversize_entry, &ast, &[], &small_limits),
        Err(ChaosError::ZipBombRejected { .. })
    ));

    // 8. Compressed archive ceiling tripped.
    let tiny_comp_limits = ChaosZipLimits {
        max_compressed_bytes: 16,
        ..limits
    };
    assert!(matches!(
        extract_and_diff_chaos_zip(&oversize_entry, &ast, &[], &tiny_comp_limits),
        Err(ChaosError::ArchiveTooLarge { .. })
    ));

    // 9. `seen_hashes_zblob` round-trip & deterministic delta diffing.
    let hashes = vec![hash_fqdn_u64("a.alohi.com"), hash_fqdn_u64("b.alohi.com")];
    let zblob = encode_seen_hashes_zblob(&hashes).expect("encode");
    let decoded = decode_seen_hashes_zblob(&zblob).expect("decode");
    let mut expected = hashes;
    expected.sort_unstable();
    assert_eq!(decoded, expected);
}

#[tokio::test]
async fn chaos_end_to_end_boresight_seed_streaming_diff_and_etag_304() {
    let alohi_zip = build_zip_bytes(&[(
        "alohi.com.txt",
        b"u003ewww.alohi.com\nold.alohi.com\nnew1.alohi.com\nnew2.alohi.com\npayments.alohi.com\nevil.other.org\n",
        CompressionMethod::Deflated,
    )]);

    #[derive(Clone)]
    struct MockChaosState {
        zip_bytes: Arc<Vec<u8>>,
        index_hits: Arc<AtomicUsize>,
        zip_hits: Arc<AtomicUsize>,
        base_url: String,
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let state = MockChaosState {
        zip_bytes: Arc::new(alohi_zip),
        index_hits: Arc::new(AtomicUsize::new(0)),
        zip_hits: Arc::new(AtomicUsize::new(0)),
        base_url: base_url.clone(),
    };

    let app = Router::new()
        .route(
            "/index.json",
            get(
                |State(st): State<MockChaosState>, headers: HeaderMap| async move {
                    st.index_hits.fetch_add(1, Ordering::SeqCst);
                    if headers
                        .get(header::IF_NONE_MATCH)
                        .and_then(|v| v.to_str().ok())
                        == Some("\"idx-etag-v1\"")
                    {
                        return StatusCode::NOT_MODIFIED.into_response();
                    }
                    let body = serde_json::json!([
                        {
                            "name": "Alohi",
                            "program_url": "https://hackerone.com/alohi",
                            "URL": format!("{}/alohi.zip", st.base_url),
                            "count": 6,
                            "change": 2,
                            "is_new": true,
                            "platform": "hackerone",
                            "bounty": true,
                            "last_updated": "2026-12-30T00:10:00Z"
                        }
                    ])
                    .to_string();
                    (
                        StatusCode::OK,
                        [
                            (header::ETAG, "\"idx-etag-v1\""),
                            (header::LAST_MODIFIED, "Wed, 30 Dec 2026 00:10:00 GMT"),
                        ],
                        body,
                    )
                        .into_response()
                },
            ),
        )
        .route(
            "/alohi.zip",
            get(
                |State(st): State<MockChaosState>, headers: HeaderMap| async move {
                    st.zip_hits.fetch_add(1, Ordering::SeqCst);
                    if headers
                        .get(header::IF_NONE_MATCH)
                        .and_then(|v| v.to_str().ok())
                        == Some("\"zip-etag-v1\"")
                    {
                        return StatusCode::NOT_MODIFIED.into_response();
                    }
                    (
                        StatusCode::OK,
                        [(header::ETAG, "\"zip-etag-v1\"")],
                        (*st.zip_bytes).clone(),
                    )
                        .into_response()
                },
            ),
        )
        .with_state(state.clone());

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let prog = make_program(
        "hackerone:alohi",
        Platform::HackerOne,
        vec![("*.alohi.com", None, true)],
        vec![("payments.alohi.com", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    // Seed baseline watermark from `boresight` 2026-12-23 snapshot (`old.alohi.com` already known).
    let (seed_zblob, seed_count, _, _) =
        seed_seen_hashes_from_lines(["old.alohi.com", "payments.alohi.com"], &ast).expect("seed");
    assert_eq!(seed_count, 1);

    let mut watermarks = BTreeMap::new();
    watermarks.insert(
        "hackerone:alohi".into(),
        ChaosProgramWatermark {
            program_id: "hackerone:alohi".into(),
            chaos_name: "Alohi".into(),
            chaos_url: format!("{base_url}/alohi.zip"),
            etag: None,
            last_modified: None,
            last_updated: "2026-12-23".into(),
            last_count: 1,
            seen_hashes_zblob: seed_zblob,
        },
    );

    let connector =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
            .expect("connector");

    // 1st index fetch -> 200 OK with ETag.
    let ChaosIndexFetch::Updated {
        entries,
        etag,
        last_modified,
    } = connector
        .fetch_index(None, None)
        .await
        .expect("fetch index")
    else {
        panic!("expected Updated index");
    };
    assert_eq!(etag.as_deref(), Some("\"idx-etag-v1\""));

    // 2nd index fetch with ETag -> 304 Not Modified!
    assert!(matches!(
        connector
            .fetch_index(etag.as_deref(), last_modified.as_deref())
            .await
            .expect("304 check"),
        ChaosIndexFetch::NotModified
    ));

    // Sync tracked program -> emits ONLY `new1.alohi.com` & `new2.alohi.com`!
    let mut tracked = BTreeMap::new();
    tracked.insert("hackerone:alohi".into(), (&prog, &ast));
    let (events, stats) = connector
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_053_400,
        )
        .await
        .expect("sync");

    assert_eq!(stats.archives_streamed, 1);
    assert_eq!(stats.dirty_lines_dropped, 1); // u003ewww.alohi.com
    assert_eq!(stats.out_of_scope_dropped, 2); // payments.alohi.com + evil.other.org
    assert_eq!(stats.new_subdomains_emitted, 2);
    assert!(events
        .iter()
        .any(|e| e.kind == DeltaEventKind::ProgramLaunched));
    assert!(events
        .iter()
        .any(|e| e.kind == DeltaEventKind::ChaosSubdomainsChanged));
    let new_subs: Vec<&str> = events
        .iter()
        .filter(|e| e.kind == DeltaEventKind::SubdomainNewlyResolved)
        .map(|e| e.canonical_key.as_str())
        .collect();
    assert_eq!(new_subs, vec!["new1.alohi.com", "new2.alohi.com"]);

    // Repeat sync with identical entries & ETag -> 304 Not Modified, zero new events!
    let mut steady_entries = entries.clone();
    steady_entries[0].change = 0;
    steady_entries[0].is_new = false;
    let (events2, stats2) = connector
        .sync_tracked_programs(
            &steady_entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_053_500,
        )
        .await
        .expect("sync 2");
    assert!(events2.is_empty());
    assert_eq!(stats2.archives_streamed, 0);
    assert_eq!(stats2.programs_skipped_unchanged, 1);
    assert_eq!(state.zip_hits.load(Ordering::SeqCst), 1);

    server.abort();
}

#[tokio::test]
async fn all_connectors_mock_http_and_security_txt_scoped_fetch() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let app = Router::new()
        .route(
            "/btd/hackerone_data.json",
            get(|headers: HeaderMap| async move {
                if headers
                    .get(header::IF_NONE_MATCH)
                    .and_then(|v| v.to_str().ok())
                    == Some("\"h1-etag\"")
                {
                    return StatusCode::NOT_MODIFIED.into_response();
                }
                (
                    StatusCode::OK,
                    [(header::ETAG, "\"h1-etag\"")],
                    r#"[{"name":"Acme","handle":"acme","url":"https://hackerone.com/acme","offers_bounty":true,"managed_program":true,"submission_state":"open","targets":{"in_scope":[{"asset_identifier":"*.acme.example","asset_type":"URL","eligible_for_bounty":true,"eligible_for_submission":true}],"out_of_scope":[{"asset_identifier":"payments.acme.example","asset_type":"URL"}]}}]"#,
                )
                    .into_response()
            }),
        )
        .route(
            "/h1/programs",
            get(|| async {
                r#"{"data":[{"attributes":{"handle":"h1direct","name":"H1 Direct","offers_bounties":true,"submission_state":"open","gold_standard_safe_harbor":true},"relationships":{"structured_scopes":{"data":[{"attributes":{"asset_identifier":"api.h1direct.example","asset_type":"URL","eligible_for_submission":true,"eligible_for_bounty":true}}]}}}]}"#
            }),
        )
        .route(
            "/bc/engagements.json",
            get(|| async {
                r#"{"engagements":[{"name":"BC Corp","briefUrl":"/engagements/bccorp","rewardSummary":{"min":100},"safeHarborStatus":"full","target_groups":[{"in_scope":true,"targets":[{"target":"app.bccorp.example"}]}]}]}"#
            }),
        )
        .route(
            "/ig/programs",
            get(|| async {
                r#"{"records":[{"handle":"igcorp","name":"IG Corp","maxBounty":{"value":5000},"status":{"value":"Open"},"domains":{"content":[{"endpoint":"portal.igcorp.example","tier":{"value":"Tier 1"}}]}}]}"#
            }),
        )
        .route(
            "/ywh/programs",
            get(|| async {
                r#"{"items":[{"slug":"ywhcorp","title":"YWH Corp","bounty":true,"disabled":false,"scopes":[{"scope":"*.ywhcorp.example","scope_type":"web-application"}],"out_of_scope":["dev.ywhcorp.example"]}]}"#
            }),
        )
        .route(
            "/immunefi.json",
            get(|| async {
                r#"[{"id":"defi-proto","project":"DeFi Proto","maximum_reward":100000,"assets":[{"url":"https://github.com/defiproto/contracts","type":"smart_contract"}]}]"#
            }),
        )
        .route(
            "/hackenproof.json",
            get(|| async {
                r#"{"programs":[{"slug":"hp-chain","name":"HP Chain","offers_bounty":true,"scopes":[{"target":"rpc.hpchain.example","out_of_scope":false}]}]}"#
            }),
        )
        .route(
            "/diodb.json",
            get(|| async {
                r#"[{"program_name":"Acme","policy_url":"https://hackerone.com/acme","safe_harbor":"full","offers_bounty":"yes","preferred_languages":"en, it"}]"#
            }),
        )
        .route(
            "/.well-known/security.txt",
            get(|| async {
                "-----BEGIN PGP SIGNED MESSAGE-----\nHash: SHA256\n\nContact: mailto:sec@acme.example\nExpires: 2030-01-01T00:00:00Z\nPolicy: https://acme.example/security\nPreferred-Languages: en, it\n-----BEGIN PGP SIGNATURE-----\nFAKE\n-----END PGP SIGNATURE-----\n"
            }),
        );

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. BountyTargetsDataConnector + 304 Not Modified + DiscloseIo enrichment.
    let btd = BountyTargetsDataConnector::with_base_url(
        &format!("{base_url}/btd"),
        Duration::from_secs(5),
        true,
    )
    .unwrap()
    .with_platforms(vec![Platform::HackerOne]);
    let mut btd_state = FeedFetchState::default();
    let FeedFetchResult::Updated(mut btd_progs) =
        btd.fetch_programs(&mut btd_state).await.expect("btd 200")
    else {
        panic!("expected Updated");
    };
    assert_eq!(btd_progs.len(), 1);
    assert_eq!(btd_progs[0].program_id, "hackerone:acme");
    assert!(matches!(
        btd.fetch_programs(&mut btd_state).await.expect("btd 304"),
        FeedFetchResult::NotModified
    ));

    let dio = DiscloseIoConnector::new(
        Some(&format!("{base_url}/diodb.json")),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    let mut dio_state = FeedFetchState::default();
    let entries = dio
        .fetch_entries(&mut dio_state)
        .await
        .expect("dio")
        .expect("entries");
    assert_eq!(
        DiscloseIoConnector::enrich_programs(&mut btd_progs, &entries).unwrap(),
        1
    );
    assert_eq!(btd_progs[0].policy.safe_harbor, SafeHarborTier::Full);

    // 2. Direct platform connectors (HackerOne, Bugcrowd, Intigriti, YesWeHack, Immunefi, HackenProof).
    let mut st = FeedFetchState::default();
    let h1 = HackerOneDirectConnector::new(
        Some(&format!("{base_url}/h1")),
        Some("u"),
        Some("t"),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(h1.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    let bc = BugcrowdDirectConnector::new(
        Some(&format!("{base_url}/bc")),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(bc.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    let ig = IntigritiDirectConnector::new(
        Some(&format!("{base_url}/ig")),
        Some("tok"),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(ig.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    let ywh = YesWeHackDirectConnector::new(
        Some(&format!("{base_url}/ywh")),
        None,
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(ywh.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    let imm = ImmunefiDirectConnector::new(
        Some(&format!("{base_url}/immunefi.json")),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(imm.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    let hp = HackenProofDirectConnector::new(
        Some(&format!("{base_url}/hackenproof.json")),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    assert!(
        matches!(hp.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    // 3. LocalFixtureConnector round-trip.
    let tmp = TempDir::new().unwrap();
    let fx_path = tmp.path().join("programs.json");
    std::fs::write(&fx_path, serde_json::to_vec_pretty(&btd_progs).unwrap()).unwrap();
    let local = LocalFixtureConnector::from_file(fx_path);
    assert!(
        matches!(local.fetch_programs(&mut st).await.unwrap(), FeedFetchResult::Updated(v) if v.len() == 1)
    );

    // 4. RFC 9116 SecurityTxtFetcher via ScopedHttpClient (allows in-scope loopback sim, denies out-of-scope!).
    let sim_prog = make_program(
        "custom:sim",
        Platform::Custom,
        vec![("127.0.0.1", None, false)],
        vec![],
    );
    let sim_ast = Arc::new(CompiledScopeAst::from_program(&sim_prog).with_allow_loopback_sim(true));
    let fetcher = SecurityTxtFetcher::new(sim_ast, Duration::from_secs(5), true).unwrap();
    let doc = fetcher
        .fetch_for_origin(&base_url)
        .await
        .expect("fetch sec.txt")
        .expect("doc present");
    assert!(doc.pgp_clearsigned);
    assert_eq!(doc.contacts, vec!["mailto:sec@acme.example"]);
    assert!(doc.is_unexpired(1_767_000_000));

    // Out-of-scope origin blocked pre-flight by ScopedHttpClient!
    assert!(fetcher
        .fetch_for_origin("https://unauthorized.example")
        .await
        .is_err());

    // Pure parse test for expired security.txt.
    let expired = parse_security_txt("Contact: mailto:a@b.c\nExpires: 2020-01-01T00:00:00Z\n");
    assert!(!expired.is_unexpired(1_767_000_000));

    server.abort();
}

#[test]
fn live_caplock_and_lazarus_exporter_round_trip_verification() {
    let mut prog = make_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![
            ("acme.example", None, false), // Bare apex -> MUST NOT go in allow_domains under strict isolation!
            ("*.sub.example", None, false), // include_apex=false -> MUST NOT go in allow_domains; L.A.Z.A.R.U.S. MUST emit !sub.example!
            ("*.clean.example", None, true), // Clean wildcard w/ include_apex=true -> safe in caplock allow_domains
            ("https://api.acme.example/v2", None, false), // URL prefix -> caplock forward_allowlist, withheld from L.A.Z.A.R.U.S. host allow.txt
            ("203.0.113.0/24", None, false),
            ("repo:github.com/acme/web", Some("source_code"), false),
        ],
        vec![
            ("payments.acme.example", None),
            ("secret.sub.example", None),
        ],
    );
    // Fractional RPS (< 1.0) tests `#14 §2` clamp (`>= 1` in caplock.toml)!
    prog.policy.max_rps = 0.25;
    finalize_program_record(&mut prog).unwrap();

    // --- 1. CAPLOCK export + LIVE `caplock policy validate` ---
    let cap_art = export_caplock_toml(
        &prog,
        &["ok.sub.example".into(), "secret.sub.example".into()],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("export caplock");

    assert_eq!(
        cap_art.agent_max_rps, 1,
        "fractional RPS must clamp to >= 1"
    );
    assert!(
        !cap_art.allow_domains.iter().any(|d| d == "acme.example"),
        "bare ApexDomain must NEVER enter caplock allow_domains under strict_apex_isolation"
    );
    assert!(
        !cap_art.allow_domains.iter().any(|d| d == "*.sub.example"),
        "wildcard with include_apex=false / exclusions must NEVER enter caplock allow_domains"
    );
    assert!(cap_art.allow_domains.iter().any(|d| d == "*.clean.example"));
    assert!(cap_art
        .forward_allowlist
        .iter()
        .any(|u| u == "https://acme.example"));
    assert!(cap_art
        .forward_allowlist
        .iter()
        .any(|u| u == "https://api.acme.example/v2"));
    assert!(cap_art
        .forward_allowlist
        .iter()
        .any(|u| u == "https://ok.sub.example"));
    assert!(!cap_art
        .forward_allowlist
        .iter()
        .any(|u| u.contains("secret.sub.example")));

    let tmp = TempDir::new().unwrap();
    let cap_path = tmp.path().join("caplock.toml");
    write_caplock_toml_atomic(&cap_path, &cap_art).expect("write caplock");

    let suite_root = std::env::var_os("LODESTONE_SUITE_ROOT")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
                .unwrap_or_else(|| Path::new(".."))
                .to_path_buf()
        });
    let caplock_bin = suite_root.join("caplock/target/release/caplock");
    if caplock_bin.exists() {
        let out = Command::new(&caplock_bin)
            .args(["policy", "validate"])
            .arg(&cap_path)
            .output()
            .expect("spawn caplock");
        assert!(
            out.status.success(),
            "caplock policy validate failed:\nstdout={}\nstderr={}\ntoml=\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
            cap_art.toml_text
        );
    }

    // --- 2. L.A.Z.A.R.U.S. `allow.txt` + HMAC-SHA256 `allow.sig` + LIVE `harness.scope verify/check` ---
    let key = b"lodestone-w1-test-hmac-key-2026";
    let laz_art =
        export_lazarus_allow_txt(&prog, Some(key), 1_767_053_400).expect("export lazarus");
    assert!(laz_art.allow_txt.contains("*.sub.example"));
    assert!(
        laz_art.allow_txt.contains("!sub.example"),
        "#14 §2: WildcardDomain {{ include_apex: false }} MUST emit !sub.example"
    );
    assert!(laz_art.allow_txt.contains("!secret.sub.example"));
    assert!(laz_art.allow_txt.contains("!payments.acme.example"));
    assert!(laz_art.allow_txt.contains("203.0.113.0/24"));
    assert!(laz_art.allow_txt.contains("repo:github.com/acme/web"));
    // Non-comment lines must never contain `://`.
    for line in laz_art.allow_txt.lines() {
        if !line.trim().starts_with('#') {
            assert!(
                !line.contains("://"),
                "allow.txt line must not contain URL scheme: {line}"
            );
        }
    }

    let laz_dir = tmp.path().join("lazarus-scope");
    let (allow_path, sig_path) =
        write_lazarus_scope_atomic(&laz_dir, &laz_art).expect("write lazarus");
    let sig_path = sig_path.expect("allow.sig written");

    let lazarus_repo = suite_root.join("L.A.Z.A.R.U.S.");
    let python = Path::new("/usr/bin/python3");
    if lazarus_repo.exists() && python.exists() {
        let verify_out = Command::new(python)
            .args(["-m", "harness.scope", "verify", "--scope"])
            .arg(&allow_path)
            .env("PYTHONPATH", &lazarus_repo)
            .env("LAZARUS_SCOPE_KEY", "lodestone-w1-test-hmac-key-2026")
            .output()
            .expect("spawn harness.scope verify");
        assert!(
            verify_out.status.success(),
            "harness.scope verify failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&verify_out.stdout),
            String::from_utf8_lossy(&verify_out.stderr),
        );

        // Authorized subdomain allowed.
        let check_ok = Command::new(python)
            .args([
                "-m",
                "harness.scope",
                "check",
                "ok.sub.example",
                "--action",
                "active",
                "--scope",
            ])
            .arg(&allow_path)
            .env("PYTHONPATH", &lazarus_repo)
            .env("LAZARUS_SCOPE_KEY", "lodestone-w1-test-hmac-key-2026")
            .output()
            .expect("spawn check ok");
        assert!(check_ok.status.success(), "expected ok.sub.example allowed");

        // Bare apex `sub.example` MUST be denied (`!sub.example`)!
        let check_apex_denied = Command::new(python)
            .args([
                "-m",
                "harness.scope",
                "check",
                "sub.example",
                "--action",
                "active",
                "--scope",
            ])
            .arg(&allow_path)
            .env("PYTHONPATH", &lazarus_repo)
            .env("LAZARUS_SCOPE_KEY", "lodestone-w1-test-hmac-key-2026")
            .output()
            .expect("spawn check apex");
        assert!(
            !check_apex_denied.status.success(),
            "expected bare apex sub.example DENIED by !sub.example"
        );

        // Excluded subdomain `secret.sub.example` MUST be denied!
        let check_excl_denied = Command::new(python)
            .args([
                "-m",
                "harness.scope",
                "check",
                "secret.sub.example",
                "--action",
                "active",
                "--scope",
            ])
            .arg(&allow_path)
            .env("PYTHONPATH", &lazarus_repo)
            .env("LAZARUS_SCOPE_KEY", "lodestone-w1-test-hmac-key-2026")
            .output()
            .expect("spawn check excl");
        assert!(
            !check_excl_denied.status.success(),
            "expected secret.sub.example DENIED by !secret.sub.example"
        );

        // Tamper allow.txt -> HMAC verify MUST fail closed!
        std::fs::write(&allow_path, format!("{}evil.example\n", laz_art.allow_txt)).unwrap();
        let tamper_verify = Command::new(python)
            .args(["-m", "harness.scope", "verify", "--scope"])
            .arg(&allow_path)
            .env("PYTHONPATH", &lazarus_repo)
            .env("LAZARUS_SCOPE_KEY", "lodestone-w1-test-hmac-key-2026")
            .output()
            .expect("spawn tamper verify");
        assert!(
            !tamper_verify.status.success(),
            "tampered allow.txt MUST fail HMAC verify (sig at {})",
            sig_path.display()
        );
    }
}

#[test]
fn regression_exporters_block_excluded_hardblocked_cidrs_and_inactive_programs() {
    // `#55 #1`: Noisy/malicious feed entries that MUST NEVER leak into caplock.toml or allow.txt.
    let prog = make_program(
        "hackerone:noisy",
        Platform::HackerOne,
        vec![
            ("excluded-apex.example", None, false),
            ("https://api.acme.example/v2/admin", None, false),
            ("http://169.254.169.254/latest", None, false),
            ("http://169.254.169.254/", None, false),
            ("10.0.0.0/8", None, false),
            ("168.0.0.0/7", None, false), // Encloses 169.254.0.0/16 IMDS despite public endpoints!
            ("127.0.0.0/8", None, false),
            ("0.0.0.0/0", None, false),
            ("203.0.113.0/24", None, false), // Contains interior excluded IP 203.0.113.42!
            ("198.51.100.0/24", None, false), // Clean public CIDR -> allowed!
        ],
        vec![
            ("excluded-apex.example", None),
            ("https://api.acme.example/v2/admin", None),
            ("203.0.113.42", None),
        ],
    );

    let cap = export_caplock_toml(
        &prog,
        &[],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("export caplock");
    for forbidden in [
        "excluded-apex.example",
        "169.254.169.254",
        "/v2/admin",
        "10.0.0.0/8",
        "168.0.0.0/7",
        "0.0.0.0/0",
    ] {
        assert!(
            !cap.allow_domains.iter().any(|s| s.contains(forbidden))
                && !cap.forward_allowlist.iter().any(|s| s.contains(forbidden)),
            "forbidden `{forbidden}` leaked into caplock export!"
        );
    }

    let laz = export_lazarus_allow_txt(&prog, None, 1_767_053_400).expect("export lazarus");
    let positive_lines: Vec<&str> = laz
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert_eq!(positive_lines, vec!["198.51.100.0/24"]);

    // Inactive program MUST emit ZERO positive entries in both exporters.
    let mut inactive = make_program(
        "hackerone:paused",
        Platform::HackerOne,
        vec![
            ("live.paused.example", None, false),
            ("198.51.100.0/24", None, false),
        ],
        vec![],
    );
    inactive.active = false;
    finalize_program_record(&mut inactive).unwrap();

    let cap_in = export_caplock_toml(
        &inactive,
        &["live.paused.example".into()],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("inactive caplock");
    assert!(cap_in.allow_domains.is_empty());
    assert!(cap_in.forward_allowlist.is_empty());

    let laz_in =
        export_lazarus_allow_txt(&inactive, None, 1_767_053_400).expect("inactive lazarus");
    let inactive_pos: Vec<&str> = laz_in
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(inactive_pos.is_empty());
}

#[test]
fn regression_asn_cidr_expansion_rejects_interior_exclusions_and_interior_imds() {
    // `#55 #2`: Interior excluded subnet (`203.0.113.64/26`) and interior excluded host (`198.51.100.42`)
    // MUST cause their containing /24s to be rejected; interior IMDS (`168.0.0.0/7`) MUST fail closed!
    let prog = make_program(
        "hackerone:asn-interior",
        Platform::HackerOne,
        vec![("AS64512", Some("asn"), false)],
        vec![("203.0.113.64/26", None), ("198.51.100.42", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    assert!(ast.contains_asn(64512));

    let cidrs: Vec<IpNet> = vec![
        "203.0.113.0/24".parse().unwrap(), // Contains excluded 203.0.113.64/26 (network .0 & broadcast .255 are NOT excluded!)
        "198.51.100.0/24".parse().unwrap(), // Contains excluded single IP 198.51.100.42!
        "169.254.0.0/16".parse().unwrap(), // IMDS
        "93.184.216.0/24".parse().unwrap(), // Clean public /24 -> accepted!
    ];
    let (accepted, rejected) = validate_asn_cidr_expansion(&cidrs, &ast, ScopeAction::Passive);
    assert_eq!(accepted, vec!["93.184.216.0/24".parse::<IpNet>().unwrap()]);
    assert_eq!(rejected.len(), 3);

    // Direct check of bidirectional hard-block overlap for wider CIDR enclosing IMDS.
    assert!(
        lodestone_scope::cidr_overlaps_hard_blocked("168.0.0.0/7".parse().unwrap(), false)
            .is_some()
    );
    assert!(
        lodestone_scope::cidr_overlaps_hard_blocked("0.0.0.0/0".parse().unwrap(), false).is_some()
    );
    assert!(
        lodestone_scope::cidr_overlaps_hard_blocked("93.184.216.0/24".parse().unwrap(), false)
            .is_none()
    );
}

#[tokio::test]
async fn regression_chaos_multi_entry_zip_bomb_and_deferred_change_event_and_debug_redaction() {
    // `#55 #3a`: Multi-entry small-member zip bomb (60 members * 250 KiB of 'a' = 15 MiB total
    // inside a ~25 KiB archive => ~600x archive ratio even though each member <= 4096 * 100!).
    let member_payload = vec![b'a'; 250 * 1024];
    let names: Vec<String> = (0..60).map(|i| format!("chunk{i}.txt")).collect();
    let files: Vec<(&str, &[u8], CompressionMethod)> = names
        .iter()
        .map(|n| {
            (
                n.as_str(),
                member_payload.as_slice(),
                CompressionMethod::Deflated,
            )
        })
        .collect();
    let multi_bomb = build_zip_bytes(&files);
    assert!(
        multi_bomb.len() < 40_000,
        "test bomb should be compact compressed (~25 KiB), got {} bytes",
        multi_bomb.len()
    );

    let prog = make_program(
        "hackerone:alohi",
        Platform::HackerOne,
        vec![("*.alohi.com", None, true)],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    assert!(matches!(
        extract_and_diff_chaos_zip(&multi_bomb, &ast, &[], &ChaosZipLimits::default()),
        Err(ChaosError::ZipBombRejected { .. })
    ));

    // `#55 #3b`: Invalid URL / zip-bomb archive MUST NOT emit `ChaosSubdomainsChanged`!
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());
    let bomb_arc = Arc::new(multi_bomb);
    let app = Router::new().route(
        "/alohi.zip",
        get({
            let b = Arc::clone(&bomb_arc);
            move || async move { (*b).clone() }
        }),
    );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let connector =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
            .unwrap();
    let entries = vec![ChaosIndexEntry {
        name: "Alohi".into(),
        program_url: "https://hackerone.com/alohi".into(),
        url: format!("{base_url}/alohi.zip"),
        count: 500,
        change: 42,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T01:00:00Z".into(),
        swag: false,
    }];
    let mut tracked = BTreeMap::new();
    tracked.insert("hackerone:alohi".into(), (&prog, &ast));
    let mut watermarks = BTreeMap::new();
    let (events, stats) = connector
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_053_900,
        )
        .await
        .expect("sync handles rejected bomb gracefully");
    assert_eq!(stats.archives_rejected_safety, 1);
    assert!(
        !events
            .iter()
            .any(|e| e.kind == DeltaEventKind::ChaosSubdomainsChanged),
        "rejected zip-bomb archive must NOT emit ChaosSubdomainsChanged"
    );
    server.abort();

    // `#55 #4`: Manual `Debug` impls MUST redact Basic/Bearer credentials!
    let h1 = HackerOneDirectConnector::new(
        Some("https://api.hackerone.com/v1/hackers"),
        Some("secret-h1-user"),
        Some("super-secret-h1-token"),
        Duration::from_secs(5),
        false,
    )
    .unwrap();
    let ig = IntigritiDirectConnector::new(
        Some("https://api.intigriti.com/external/researcher/v1"),
        Some("super-secret-intigriti-token"),
        Duration::from_secs(5),
        false,
    )
    .unwrap();
    let ywh = YesWeHackDirectConnector::new(
        Some("https://api.yeswehack.com"),
        Some("super-secret-ywh-token"),
        Duration::from_secs(5),
        false,
    )
    .unwrap();

    let h1_dbg = format!("{h1:?}");
    let ig_dbg = format!("{ig:?}");
    let ywh_dbg = format!("{ywh:?}");
    assert!(
        h1_dbg.contains("[REDACTED]")
            && !h1_dbg.contains("super-secret-h1-token")
            && !h1_dbg.contains("Basic ")
    );
    assert!(ig_dbg.contains("[REDACTED]") && !ig_dbg.contains("super-secret-intigriti-token"));
    assert!(ywh_dbg.contains("[REDACTED]") && !ywh_dbg.contains("super-secret-ywh-token"));
}

proptest! {
    #[test]
    fn prop_exclusion_always_wins_over_wildcard_and_exact_include(
        label in "[a-z][a-z0-9]{0,12}",
    ) {
        let target = format!("{label}.acme.example");
        let prog = make_program(
            "hackerone:prop",
            Platform::HackerOne,
            vec![("*.acme.example", None, true), (&target, None, false)],
            vec![(&target, None)],
        );
        let ast = CompiledScopeAst::from_program(&prog);
        let decision = ast.evaluate(
            &ScopeCandidate::Host { host: target },
            ScopeAction::ActiveSafe,
        );
        let is_excluded = matches!(
            decision,
            ScopeDecision::Deny { reason: ScopeDenyReason::ExplicitlyExcluded { .. } }
        );
        prop_assert!(is_excluded);
    }

    #[test]
    fn prop_url_prefix_segment_boundary_never_matches_partial_sibling(
        seg in "[a-z][a-z0-9]{1,8}",
        extra in "[a-z0-9]{1,6}",
    ) {
        let prefix = format!("/{seg}");
        let sibling = format!("/{seg}{extra}");
        let child = format!("/{seg}/{extra}");
        prop_assert!(!url_path_matches_prefix(&sibling, &prefix));
        prop_assert!(url_path_matches_prefix(&child, &prefix));
    }

    #[test]
    fn prop_rfc1918_and_imds_always_hard_blocked_even_when_included(
        b in 0_u8..=255_u8,
        c in 0_u8..=255_u8,
        d in 0_u8..=255_u8,
    ) {
        let rfc1918 = IpAddr::V4(Ipv4Addr::new(10, b, c, d));
        let imds = IpAddr::V4(Ipv4Addr::new(169, 254, c, d));
        let prog = make_program(
            "custom:bad-includes",
            Platform::Custom,
            vec![("10.0.0.0/8", None, false), ("169.254.0.0/16", None, false)],
            vec![],
        );
        let ast = CompiledScopeAst::from_program(&prog);
        let rfc_blocked = matches!(
            ast.evaluate(&ScopeCandidate::Ip { ip: rfc1918 }, ScopeAction::Passive),
            ScopeDecision::Deny { reason: ScopeDenyReason::HardBlockedInfra { .. } }
        );
        let imds_blocked = matches!(
            ast.evaluate(&ScopeCandidate::Ip { ip: imds }, ScopeAction::Passive),
            ScopeDecision::Deny { reason: ScopeDenyReason::HardBlockedInfra { .. } }
        );
        prop_assert!(rfc_blocked);
        prop_assert!(imds_blocked);
    }
}
