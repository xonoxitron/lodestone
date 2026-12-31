//! Comprehensive adversarial security, performance, and coverage test suite for `lodestone-scope`.
//!
//! Covers every security boundary, bug regression, optimization invariant, and uncovered API
//! identified in Phase A (`#94`, `#95`, `#96`, `#97`, `#98`) for H1 Wave 1.

use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use flate2::read::GzDecoder;
use ipnet::IpNet;
use lodestone_core::{
    AssetKind, AutomationPolicy, ChaosIndexEntry, DeltaEventKind, Platform, PodProfile,
    ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeAction, ScopeCandidate, ScopeDecision,
    ScopeDenyReason, ScopeEvaluator,
};
use lodestone_scope::{
    canonical_chaos_program_id, canonicalize_domain, canonicalize_scope_identifier,
    canonicalize_source_repo, canonicalize_source_repo_org, cidr_overlaps_hard_blocked,
    compute_lazarus_allow_sig, compute_policy_blake3, decode_seen_hashes_zblob,
    deterministic_event_id, diff_program_catalogs, diff_program_records, encode_seen_hashes_zblob,
    export_caplock_toml, export_lazarus_allow_txt, extract_and_diff_chaos_zip,
    extract_policy_from_text, finalize_program_record, hash_fqdn_u64, ipnets_overlap,
    is_chaos_timestamp_newer, is_concrete_network_exclusion, normalize_url_path,
    parse_bounty_targets_platform_json, parse_disclose_io_json, parse_security_txt,
    sanitize_chaos_line, url_path_matches_prefix_norm, validate_chaos_zip_url,
    write_caplock_toml_atomic, write_lazarus_scope_atomic, BountyTargetsDataConnector,
    BugcrowdDirectConnector, CaplockExportOptions, ChaosProgramWatermark,
    ChaosPublicDatasetConnector, ChaosSyncConfig, ChaosZipLimits, CompiledScopeAst,
    DiscloseIoConnector, FeedFetchResult, FeedFetchState, HackenProofDirectConnector,
    HackerOneDirectConnector, ImmunefiDirectConnector, IntigritiDirectConnector,
    LocalFixtureConnector, ScopeConnector, ScopeGovError, SecurityTxtFetcher, SharedExclusions,
    YesWeHackDirectConnector, MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM,
    MAX_SEEN_HASHES_DECOMPRESSED_BYTES,
};
use proptest::prelude::*;
use tempfile::TempDir;
use tokio::net::TcpListener;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn build_program(
    program_id: &str,
    platform: Platform,
    includes: Vec<(&str, Option<&str>, bool)>,
    excludes: Vec<(&str, Option<&str>)>,
) -> ProgramRecord {
    let inc = includes
        .into_iter()
        .map(|(raw, hint, inc_apex)| {
            canonicalize_scope_identifier(raw, hint, false, inc_apex, true, true, None, None)
        })
        .collect();
    let exc = excludes
        .into_iter()
        .map(|(raw, hint)| {
            canonicalize_scope_identifier(raw, hint, true, true, false, false, None, None)
        })
        .collect();
    let mut rec = ProgramRecord {
        program_id: program_id.to_owned(),
        platform,
        name: program_id.to_owned(),
        url: format!("https://example.invalid/{program_id}"),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy::default(),
        payout_table: Default::default(),
        includes: inc,
        excludes: exc,
        scope_blake3: String::new(),
        policy_blake3: String::new(),
        fetched_at_unix: 1_767_053_400,
    };
    finalize_program_record(&mut rec).expect("finalize program");
    rec
}

fn make_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut cur = Cursor::new(Vec::new());
    {
        let mut w = ZipWriter::new(&mut cur);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        for (name, body) in files {
            w.start_file(*name, opts).expect("start");
            w.write_all(body).expect("write");
        }
        w.finish().expect("finish");
    }
    cur.into_inner()
}

// ============================================================================
// Section A: AST Security, URL Bypass Vectors, CONNECT Helpers & Performance
// ============================================================================

#[test]
fn url_prefix_exclusion_bypasses_all_vectors_blocked() {
    let prog = build_program(
        "hackerone:urlbypass",
        Platform::HackerOne,
        vec![
            ("https://api.example.com/v2", None, false),
            ("*.downgrade.example", None, false),
        ],
        vec![
            ("https://api.example.com/v2/admin", None),
            ("https://app.downgrade.example/admin", None),
        ],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    // Every single `#96 #3` URL bypass vector MUST be denied!
    for bypass in [
        "https://api.example.com/v2//admin",
        "https://api.example.com/v2///admin/keys",
        "https://api.example.com/v2/%2e/admin",
        "https://api.example.com/v2/%2e%2e/admin",
        "https://api.example.com/v2/items/%2e%2e/admin",
        "https://api.example.com/v2/admin;jsessionid=1",
        "https://api.example.com/v2/admin;x=1/keys",
        "https://api.example.com/v2/%61dmin",
        "https://api.example.com/v2/%41DMIN",
        "https://api.example.com/v2/ADMIN",
        "https://api.example.com/v2/Admin/Users",
        "https://api.example.com/v2%2fadmin",
        "https://api.example.com/v2/%5c../admin",
        "https://api.example.com/v2/%00/admin",
        "https://api.example.com\\v2/admin",
        "https://api.example.com:0/v2/items",
        "https://@api.example.com/v2/items",
        // Protocol downgrade from https exclusion to http under wildcard include!
        "http://app.downgrade.example/admin",
        "http://app.downgrade.example/ADMIN/panel",
        "http://app.downgrade.example/admin;v=1",
    ] {
        let dec = ast.evaluate(
            &ScopeCandidate::Url {
                url: bypass.to_owned(),
            },
            ScopeAction::ActiveSafe,
        );
        assert!(
            !dec.is_allowed(),
            "expected URL bypass vector `{bypass}` to be DENIED, got {dec:?}"
        );
    }

    // Legitimate in-scope URLs (including non-matching sibling segment & encoded query) pass.
    for ok in [
        "https://api.example.com/v2/items",
        "https://api.example.com/v2/administrator",
        "https://api.example.com/v2/items?next=https%3A%2F%2Fapi.example.com%2Fv2",
        "http://app.downgrade.example/public",
    ] {
        assert!(
            ast.evaluate(
                &ScopeCandidate::Url { url: ok.to_owned() },
                ScopeAction::ActiveSafe
            )
            .is_allowed(),
            "expected valid URL `{ok}` to be ALLOWED"
        );
    }
}

#[test]
fn connect_target_enforces_port_path_restriction_and_path_exclusions() {
    let prog = build_program(
        "hackerone:connect",
        Platform::HackerOne,
        vec![
            ("https://strict.example.test:8443/v2", None, false),
            ("https://rootport.example.test:8443/", None, false),
            ("*.wild.example.test", None, false),
        ],
        vec![("https://excludedpath.wild.example.test/admin", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    // Path-restricted UrlPrefix denies CONNECT even on its exact port, and denies other ports.
    assert!(ast.is_host_only_path_restricted("strict.example.test", Some(8443)));
    assert!(!ast
        .evaluate_connect_target("strict.example.test", 22, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(!ast
        .evaluate_connect_target("strict.example.test", 443, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        ast.evaluate_connect_target("strict.example.test", 8443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));

    // Root UrlPrefix on explicit port allows CONNECT on matching port ONLY.
    assert!(!ast.is_host_only_path_restricted("rootport.example.test", Some(8443)));
    assert!(ast
        .evaluate_connect_target("rootport.example.test", 8443, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(!ast
        .evaluate_connect_target("rootport.example.test", 443, ScopeAction::ActiveSafe)
        .is_allowed());

    // Host with path-specific exclusion denies CONNECT on HTTP/HTTPS ports (opaque TLS cannot filter paths).
    assert!(ast
        .host_has_path_specific_exclusion("excludedpath.wild.example.test", Some(443))
        .is_some());
    assert!(matches!(
        ast.evaluate_connect_target(
            "excludedpath.wild.example.test",
            443,
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate_connect_target(
            "excludedpath.wild.example.test",
            80,
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // Clean wildcard sibling allows CONNECT on 443, and port 0 is malformed.
    assert!(ast
        .evaluate_connect_target("clean.wild.example.test", 443, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        ast.evaluate_connect_target("clean.wild.example.test", 0, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
}

#[test]
fn fail_closed_complex_exclusions_glob_wildcard_url_psl_and_unparseable() {
    let prog = build_program(
        "hackerone:complex-exc",
        Platform::HackerOne,
        vec![
            ("*.example.com", None, false),
            ("bucket.s3.amazonaws.com", None, false),
        ],
        vec![
            ("staging-*.example.com", None),
            ("https://*.example.com/admin", None),
            ("https://app.example.com/my%20admin", None),
            ("*.amazonaws.com", None),
            ("Social engineering attacks", None), // Non-network prose must not break valid scope
        ],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    // Host-glob exclusion blocks matching hosts while keeping others allowed.
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "staging-01.example.com".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "app.example.com".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // Wildcard URL exclusion blocks matching path on any subdomain (case/scheme agnostic).
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://app.example.com/admin/settings".into()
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
                url: "http://app.example.com/ADMIN".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://app.example.com/public".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // Percent-encoded space path exclusion works (`my%20admin`).
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://app.example.com/my%20admin/users".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // Shared cloud root exclusion `*.amazonaws.com` blocks included subdomain.
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "bucket.s3.amazonaws.com".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // Truly unparseable network exclusion fails closed on the owning program.
    let bad_prog = build_program(
        "hackerone:unparseable-exc",
        Platform::HackerOne,
        vec![("safe.broken.example", None, false)],
        vec![("weird[[[broken.example", None)],
    );
    let bad_ast = CompiledScopeAst::from_program(&bad_prog);
    assert!(!bad_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "safe.broken.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
}

#[test]
fn multi_program_evaluate_ip_policy_override_and_hex_ipv4_and_ipv6_hardblocks() {
    let prog_a = build_program(
        "hackerone:active-domain",
        Platform::HackerOne,
        vec![("*.acme.example", None, false)],
        vec![],
    );
    let mut prog_b = build_program(
        "hackerone:passive-ip",
        Platform::HackerOne,
        vec![("198.51.100.1", None, false)],
        vec![],
    );
    prog_b.policy.automation_mode = AutomationPolicy::PassiveOnly;
    finalize_program_record(&mut prog_b).expect("finalize b");

    let ast = CompiledScopeAst::from_programs(&[prog_a, prog_b]);
    let ip = IpAddr::V4(Ipv4Addr::new(198, 51, 100, 1));
    // Program B explicitly owns 198.51.100.1 as PassiveOnly -> ActiveSafe MUST be PolicyDisallowed!
    assert!(matches!(
        ast.evaluate_ip(ip, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(ast.evaluate_ip(ip, ScopeAction::Passive).is_allowed());

    // Missing IPv4/IPv6 hard-block ranges now blocked in `cidr_overlaps_hard_blocked`.
    for blocked in [
        "192.88.99.0/24",
        "fec0::/10",
        "fec0::1/128",
        "::ffff:0:0:0/96",
        "::ffff:0:169.254.169.254/128",
        "2001:2::/48",
        "2001:10::/28",
        "2001:20::/28",
    ] {
        let net: IpNet = blocked.parse().expect("cidr");
        assert!(
            cidr_overlaps_hard_blocked(net, false).is_some(),
            "expected `{blocked}` to be hard-blocked"
        );
    }
    assert!(cidr_overlaps_hard_blocked("2001:db8::/32".parse().unwrap(), false).is_none());

    // Hex/octal/decimal IPv4 literals rejected by `canonicalize_domain`.
    for hex_or_num in [
        "0x7f000001",
        "0x7f.0.0.1",
        "0xa9fea9fe",
        "0xa9.0xfe.0xa9.0xfe",
        "2130706433",
        "0177.0.0.1",
        "169.254.43518",
    ] {
        assert!(
            canonicalize_domain(hex_or_num).is_err(),
            "expected `{hex_or_num}` rejected as domain"
        );
    }
}

#[test]
fn canonicalize_source_repo_comprehensive() {
    assert_eq!(
        canonicalize_source_repo("repo:github.com/acme/backend").expect("repo"),
        ("github.com".into(), "acme".into(), "backend".into())
    );
    assert_eq!(
        canonicalize_source_repo("REPO:GitLab.com/Acme-Org/api_v2.git").expect("repo"),
        ("gitlab.com".into(), "Acme-Org".into(), "api_v2".into())
    );
    assert_eq!(
        canonicalize_source_repo("https://github.com/acme/web.git").expect("url repo"),
        ("github.com".into(), "acme".into(), "web".into())
    );
    assert_eq!(
        canonicalize_source_repo("github.com/acme/cli").expect("bare repo"),
        ("github.com".into(), "acme".into(), "cli".into())
    );

    for bad in [
        "",
        "repo:github.com/acme/*",
        "repo:github.com/../etc",
        "repo:github.com/acme",
        "repo:github.com/acme/a/extra",
        "https://github.com/onlyorg",
        "https://user@github.com/acme/web",
        "repo:github.com/acme/web?foo=1",
        "repo:github.com/acme/web#frag",
        "repo:github.com/acme/bad\\repo",
        "repo:github.com/acme/bad repo",
        "repo:github.com/acme/bad\0repo",
    ] {
        assert!(
            canonicalize_source_repo(bad).is_err(),
            "expected `{bad:?}` to fail canonicalize_source_repo"
        );
    }
}

#[test]
fn normalize_url_path_and_zero_alloc_prefix_matcher() {
    assert_eq!(normalize_url_path(""), "/");
    assert_eq!(normalize_url_path("/"), "/");
    assert_eq!(normalize_url_path("/v2/"), "/v2");
    assert_eq!(normalize_url_path("v2/items//list/."), "/v2/items/list");
    assert_eq!(normalize_url_path("/v2/items/../admin"), "/v2/admin");
    assert_eq!(normalize_url_path("/v2/admin;jsessionid=xyz"), "/v2/admin");
    assert_eq!(normalize_url_path("/v2/%61dmin"), "/v2/admin");
    assert_eq!(normalize_url_path("/v2/%2e%2e/admin"), "/admin");
    assert_eq!(normalize_url_path("/v2/..;x=1/admin"), "/admin");
    assert_eq!(normalize_url_path("/v2\\admin"), "/v2/admin");

    assert!(url_path_matches_prefix_norm("/v2/items", "/", false));
    assert!(url_path_matches_prefix_norm("/v2/items", "/v2", false));
    assert!(!url_path_matches_prefix_norm("/v20/items", "/v2", false));
    assert!(!url_path_matches_prefix_norm(
        "/v2/ADMIN",
        "/v2/admin",
        false
    ));
    assert!(url_path_matches_prefix_norm("/v2/ADMIN", "/v2/admin", true));
    assert!(!url_path_matches_prefix_norm(
        "/v2/ADMINISTRATOR",
        "/v2/admin",
        true
    ));
}

#[test]
fn ipnets_overlap_matrix() {
    let a: IpNet = "203.0.113.0/24".parse().unwrap();
    let b: IpNet = "203.0.113.128/25".parse().unwrap();
    let c: IpNet = "198.51.100.0/24".parse().unwrap();
    let v6_a: IpNet = "2001:db8::/32".parse().unwrap();
    let v6_b: IpNet = "2001:db8:abcd::/48".parse().unwrap();
    let v6_c: IpNet = "2001:db9::/32".parse().unwrap();

    assert!(ipnets_overlap(a, a));
    assert!(ipnets_overlap(a, b));
    assert!(ipnets_overlap(b, a));
    assert!(!ipnets_overlap(a, c));
    assert!(ipnets_overlap(v6_a, v6_b));
    assert!(ipnets_overlap(v6_b, v6_a));
    assert!(!ipnets_overlap(v6_a, v6_c));
    assert!(!ipnets_overlap(a, v6_a));
}

#[test]
fn all_asset_kinds_asn_mobile_ip_source_repo_and_bounty_only() {
    let mut prog = build_program(
        "hackerone:full-kinds",
        Platform::HackerOne,
        vec![
            ("AS13335", Some("asn"), false),
            ("AS64500", Some("asn"), false),
            ("android:com.acme.app", None, false),
            ("com.acme.ios", Some("apple_store_app_id"), false),
            ("203.0.113.42", None, false),
            ("2001:db8::1", None, false),
            ("repo:github.com/acme/core", Some("source_code"), false),
        ],
        vec![
            ("AS64500", Some("asn")),
            ("ios:com.acme.blocked", None),
            ("203.0.113.99", None),
            ("repo:github.com/acme/secret", Some("source_code")),
        ],
    );
    // Add one non-bounty include to test `with_bounty_only(true)`.
    prog.includes.push(canonicalize_scope_identifier(
        "vdp.acme.example",
        None,
        false,
        false,
        false,
        true,
        None,
        None,
    ));
    finalize_program_record(&mut prog).expect("finalize");

    let ast = CompiledScopeAst::from_programs(&[prog.clone()]);
    assert_eq!(ast.program_count(), 1);
    assert!(ast.contains_asn(13335));
    assert!(!ast.contains_asn(64500));
    assert!(!ast.contains_asn(99999));
    assert!(ast.contains_mobile_app("android", "com.acme.app"));
    assert!(ast.contains_mobile_app("IOS", "com.acme.ios"));
    assert!(!ast.contains_mobile_app("ios", "com.acme.blocked"));
    assert!(ast
        .find_excluding_cidr_or_ip(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 99)))
        .is_some());
    assert!(ast
        .find_overlapping_cidr_exclusion("203.0.113.0/24".parse().unwrap())
        .is_some());
    assert!(ast
        .evaluate(
            &ScopeCandidate::Ip {
                ip: IpAddr::V6("2001:db8::1".parse::<Ipv6Addr>().unwrap())
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(ast
        .evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/acme/core".into()
            },
            ScopeAction::WhiteboxRepo
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/acme/secret".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // `with_bounty_only(true)` denies non-bounty VDP include while allowing bounty includes.
    let bounty_ast = CompiledScopeAst::from_program(&prog).with_bounty_only(true);
    assert!(!bounty_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "vdp.acme.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(bounty_ast
        .evaluate(
            &ScopeCandidate::Ip {
                ip: IpAddr::V4(Ipv4Addr::new(203, 0, 113, 42))
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
}

#[test]
fn extract_policy_from_text_manual_only_and_header_and_rps_edge_cases() {
    let base = ProgramPolicy {
        max_rps: f64::NAN,
        ..ProgramPolicy::default()
    };
    let extracted = extract_policy_from_text(
        "This engagement is manual testing only. Max 120 requests per minute. \
         X-Bug-Bounty: alice-research\nPhysical testing and brute force are forbidden.",
        base,
    );
    assert_eq!(extracted.automation_mode, AutomationPolicy::ManualOnly);
    assert!((extracted.max_rps - 2.0).abs() < 1e-6);
    assert_eq!(
        extracted
            .required_headers
            .get("X-Bug-Bounty")
            .map(String::as_str),
        Some("alice-research")
    );
    assert!(extracted
        .prohibited_classes
        .iter()
        .any(|c| c == "bruteforce"));
    assert!(extracted.prohibited_classes.iter().any(|c| c == "physical"));

    let mut prog = build_program(
        "hackerone:manual",
        Platform::HackerOne,
        vec![("repo:github.com/acme/manual", Some("source_code"), false)],
        vec![],
    );
    prog.policy = extracted;
    finalize_program_record(&mut prog).expect("finalize");
    let ast = CompiledScopeAst::from_program(&prog);
    // ManualOnly blocks WhiteboxRepo and ActiveSafe, allows Passive.
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/acme/manual".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(ast
        .evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/acme/manual".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());
}

#[test]
fn compiled_scope_ast_10k_rules_perf_and_correctness() {
    let mut includes = Vec::with_capacity(10_000);
    let mut excludes = Vec::with_capacity(500);
    for i in 0..4_000_u32 {
        let host = format!("svc-{i}.p{}.example.com", i % 50);
        includes.push(canonicalize_scope_identifier(
            &host, None, false, false, true, true, None, None,
        ));
    }
    for i in 0..3_000_u32 {
        let wild = format!("*.w{i}.example.net");
        includes.push(canonicalize_scope_identifier(
            &wild, None, false, false, true, true, None, None,
        ));
    }
    for i in 0..2_000_u32 {
        let url = format!("https://api-{i}.example.org/v{}", i % 5);
        includes.push(canonicalize_scope_identifier(
            &url, None, false, false, true, true, None, None,
        ));
    }
    for i in 0..1_000_u32 {
        let cidr = format!("198.51.{}.{}/30", (i / 64) % 256, (i % 64) * 4);
        includes.push(canonicalize_scope_identifier(
            &cidr, None, false, false, true, true, None, None,
        ));
    }
    for i in 0..500_u32 {
        let ex = format!("blocked.w{i}.example.net");
        excludes.push(canonicalize_scope_identifier(
            &ex, None, true, true, false, false, None, None,
        ));
    }

    let rec = ProgramRecord {
        program_id: "hackerone:mega10k".into(),
        platform: Platform::HackerOne,
        name: "Mega 10k".into(),
        url: "https://hackerone.com/mega10k".into(),
        active: true,
        offers_bounty: true,
        managed: true,
        policy: ProgramPolicy::default(),
        payout_table: Default::default(),
        includes,
        excludes,
        scope_blake3: "deadbeef".into(),
        policy_blake3: "cafebabe".into(),
        fetched_at_unix: 1_767_053_400,
    };

    let ast = CompiledScopeAst::from_program(&rec);

    // Correctness checks across all index types.
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "svc-3999.p49.example.com".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "sub.w2999.example.net".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "blocked.w42.example.net".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://api-1999.example.org/v4/users".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // Speed sanity: 1,000 lookups over a 10,500-rule AST must complete rapidly (<250ms even in debug).
    let start = Instant::now();
    let mut hits = 0_usize;
    for i in 0..1_000_u32 {
        let host = format!("sub.w{}.example.net", i * 3);
        if ast
            .evaluate(&ScopeCandidate::Host { host }, ScopeAction::ActiveSafe)
            .is_allowed()
        {
            hits += 1;
        }
    }
    assert_eq!(hits, 1_000);
    assert!(
        start.elapsed() < Duration::from_millis(500),
        "1,000 lookups on 10k-rule AST took {:?}",
        start.elapsed()
    );
}

// ============================================================================
// Section B: Diff Engine Revocations & Deleted Programs
// ============================================================================

#[test]
fn diff_emits_revocation_on_eligible_for_submission_flip() {
    let p1 = build_program(
        "hackerone:flip",
        Platform::HackerOne,
        vec![("app.flip.example", None, false)],
        vec![],
    );
    let mut p2 = p1.clone();
    p2.includes[0].eligible_for_submission = false;
    finalize_program_record(&mut p2).expect("finalize p2");

    // `true -> false` MUST emit ScopeAssetRemoved with revoke_active_jobs=true!
    let evs = diff_program_records(Some(&p1), &p2, 1_767_054_000);
    let removed = evs
        .iter()
        .find(|e| e.kind == DeltaEventKind::ScopeAssetRemoved)
        .expect("ScopeAssetRemoved emitted on eligible_for_submission flip");
    assert_eq!(removed.canonical_key, "app.flip.example");
    assert!(removed.detail_json.contains("\"revoke_active_jobs\":true"));

    // Flipping back `false -> true` emits ScopeAssetAdded.
    let evs_back = diff_program_records(Some(&p2), &p1, 1_767_054_100);
    assert!(evs_back.iter().any(
        |e| e.kind == DeltaEventKind::ScopeAssetAdded && e.canonical_key == "app.flip.example"
    ));
}

#[test]
fn diff_program_catalogs_revokes_deleted_programs() {
    let p1 = build_program(
        "hackerone:stay",
        Platform::HackerOne,
        vec![("stay.example", None, false)],
        vec![],
    );
    let p2 = build_program(
        "hackerone:deleted",
        Platform::HackerOne,
        vec![("gone.example", None, false)],
        vec![],
    );

    let deltas = diff_program_catalogs(&[p1.clone(), p2], &[p1], 1_767_054_200);
    let revoked = deltas
        .iter()
        .find(|d| d.program_id == "hackerone:deleted" && d.kind == DeltaEventKind::PolicyChanged)
        .expect("deleted program must emit PolicyChanged revocation");
    assert!(revoked.detail_json.contains("\"active\":false"));
    assert!(revoked.detail_json.contains("\"revoke_active_jobs\":true"));
    assert!(revoked.detail_json.contains("\"program_removed\":true"));
}

#[test]
fn deterministic_event_id_and_policy_blake3_rejects_nan() {
    let id1 = deterministic_event_id(
        "hackerone:a",
        DeltaEventKind::ScopeAssetAdded,
        "x.com",
        "h1",
    );
    let id2 = deterministic_event_id(
        "hackerone:a",
        DeltaEventKind::ScopeAssetAdded,
        "x.com",
        "h1",
    );
    let id3 = deterministic_event_id(
        "hackerone:a",
        DeltaEventKind::ScopeAssetRemoved,
        "x.com",
        "h1",
    );
    assert_eq!(id1, id2);
    assert_eq!(id1.len(), 64);
    assert_ne!(id1, id3);

    let mut bad_pol = ProgramPolicy {
        max_rps: f64::NAN,
        ..ProgramPolicy::default()
    };
    assert!(compute_policy_blake3(&bad_pol).is_err());
    bad_pol.max_rps = f64::INFINITY;
    assert!(compute_policy_blake3(&bad_pol).is_err());
}

#[test]
fn diff_automation_downgrade_active_to_manual_revokes_jobs() {
    let p1 = build_program(
        "hackerone:downgrade",
        Platform::HackerOne,
        vec![("app.downgrade.example", None, false)],
        vec![],
    );
    let mut p2 = p1.clone();
    p2.policy.automation_mode = AutomationPolicy::ManualOnly;
    finalize_program_record(&mut p2).expect("finalize");

    let evs = diff_program_records(Some(&p1), &p2, 1_767_054_300);
    let pol = evs
        .iter()
        .find(|e| e.kind == DeltaEventKind::PolicyChanged)
        .expect("PolicyChanged");
    assert!(pol.detail_json.contains("\"revoke_active_jobs\":true"));
}

// ============================================================================
// Section C: Chaos Limits, Little-Endian 64 MiB Codec, Streaming & Isolation
// ============================================================================

#[test]
fn chaos_zip_limits_for_all_three_pod_profiles() {
    let l2 = ChaosZipLimits::for_pod(PodProfile::Small2Gb.budget());
    let l4 = ChaosZipLimits::for_pod(PodProfile::Standard4Gb.budget());
    let l8 = ChaosZipLimits::for_pod(PodProfile::Performance8Gb.budget());
    assert_eq!(l2.max_compressed_bytes, 25 * 1024 * 1024);
    assert_eq!(l4.max_compressed_bytes, 50 * 1024 * 1024);
    assert_eq!(l8.max_compressed_bytes, 50 * 1024 * 1024);
    assert_eq!(ChaosZipLimits::default(), l4);
}

#[test]
fn seen_hashes_zblob_little_endian_canonical_and_64mib_cap() {
    assert_eq!(MAX_SEEN_HASHES_DECOMPRESSED_BYTES, 64 * 1024 * 1024);

    let sample = vec![0x0102_0304_0506_0708_u64, 0x1122_3344_5566_7788_u64];
    let zblob = encode_seen_hashes_zblob(&sample).expect("encode");

    // Verify canonical little-endian wire layout directly inside gzip stream.
    let mut raw = Vec::new();
    GzDecoder::new(Cursor::new(&zblob))
        .read_to_end(&mut raw)
        .expect("gunzip");
    assert_eq!(raw.len(), 16);
    assert_eq!(&raw[0..8], &sample[0].to_le_bytes());
    assert_eq!(&raw[8..16], &sample[1].to_le_bytes());

    let decoded = decode_seen_hashes_zblob(&zblob).expect("decode");
    assert_eq!(decoded, sample);

    // Corrupt non-multiple-of-8 gzip payload fails closed.
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&[1, 2, 3, 4, 5]).unwrap();
    let bad_blob = enc.finish().unwrap();
    assert!(decode_seen_hashes_zblob(&bad_blob).is_err());
}

#[test]
fn chaos_streaming_handles_non_utf8_and_oversized_lines_without_ram_spike() {
    let prog = build_program(
        "hackerone:stream",
        Platform::HackerOne,
        vec![("*.stream.example", None, true)],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    let mut content = Vec::new();
    content.extend_from_slice(b"ok1.stream.example\n");
    // Invalid UTF-8 binary garbage line (must be cleanly dropped without lossy 3x expansion).
    content.extend_from_slice(&[0xFF, 0xFE, 0x80, 0x81, b'.', b's', b'\n']);
    // 8 KiB single oversized line (exceeds 4 KiB line cap -> dropped cleanly as dirty).
    content.extend_from_slice(&vec![b'a'; 8192]);
    content.push(b'\n');
    content.extend_from_slice(b"ok2.stream.example\n");
    content.extend_from_slice(b"ok1.stream.example\n"); // Duplicate in same ZIP!

    let zip = make_zip(&[("stream.example.txt", &content)]);
    let prev = vec![hash_fqdn_u64("preexisting.stream.example")];
    let diff = extract_and_diff_chaos_zip(&zip, &ast, &prev, &ChaosZipLimits::default())
        .expect("streaming diff succeeds");

    assert_eq!(
        diff.new_subdomains,
        vec!["ok1.stream.example", "ok2.stream.example"]
    );
    assert_eq!(diff.dirty_lines_dropped, 2);
    assert_eq!(diff.updated_hashes.len(), 3);
    assert!(diff.updated_hashes.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn chaos_sanitize_dirty_dot_tokens_and_same_day_timestamp() {
    assert!(sanitize_chaos_line("u003ewww.example.com").is_none());
    assert!(sanitize_chaos_line("sub.u003cbad.example.com").is_none());
    assert!(sanitize_chaos_line("sub.u002fbad.example.com").is_none());
    assert_eq!(
        sanitize_chaos_line("API.Example.COM.").as_deref(),
        Some("api.example.com")
    );

    // Same-day Chaos update AFTER midnight on a YYYY-MM-DD Boresight seed MUST be newer!
    assert!(is_chaos_timestamp_newer(
        "2026-12-30T00:00:01Z",
        "2026-12-30"
    ));
    assert!(!is_chaos_timestamp_newer(
        "2026-12-30T00:00:00Z",
        "2026-12-30"
    ));
    assert!(!is_chaos_timestamp_newer(
        "2026-12-29T23:59:59Z",
        "2026-12-30"
    ));
}

#[tokio::test]
async fn chaos_sync_isolates_corrupt_zip_http_500_and_bad_cached_etag() {
    let valid_zip = make_zip(&[("good.example.txt", b"new.good.example\n")]);

    #[derive(Clone)]
    struct ChaosErrState {
        good_zip: Arc<Vec<u8>>,
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let app = Router::new()
        .route(
            "/fail500.zip",
            get(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        )
        .route(
            "/corrupt.zip",
            get(|| async {
                (
                    StatusCode::OK,
                    [(header::ETAG, "\"poison-corrupt-etag\"")],
                    b"not a real pkzip archive".to_vec(),
                )
            }),
        )
        .route(
            "/good.zip",
            get(|State(st): State<ChaosErrState>| async move {
                (
                    StatusCode::OK,
                    [(header::ETAG, "\"good-etag-v1\"")],
                    (*st.good_zip).clone(),
                )
            }),
        )
        .with_state(ChaosErrState {
            good_zip: Arc::new(valid_zip),
        });

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let p1 = build_program(
        "hackerone:fail500",
        Platform::HackerOne,
        vec![("*.f500.example", None, true)],
        vec![],
    );
    let p2 = build_program(
        "hackerone:corrupt",
        Platform::HackerOne,
        vec![("*.corrupt.example", None, true)],
        vec![],
    );
    let p3 = build_program(
        "hackerone:good",
        Platform::HackerOne,
        vec![("*.good.example", None, true)],
        vec![],
    );
    let a1 = CompiledScopeAst::from_program(&p1);
    let a2 = CompiledScopeAst::from_program(&p2);
    let a3 = CompiledScopeAst::from_program(&p3);

    let mut tracked = BTreeMap::new();
    tracked.insert(p1.program_id.clone(), (&p1, &a1));
    tracked.insert(p2.program_id.clone(), (&p2, &a2));
    tracked.insert(p3.program_id.clone(), (&p3, &a3));

    // Seed p3 with a corrupt CRLF-injected cached ETag — must be sanitized/ignored rather than aborting!
    let mut watermarks = BTreeMap::new();
    watermarks.insert(
        p3.program_id.clone(),
        ChaosProgramWatermark {
            program_id: p3.program_id.clone(),
            chaos_name: "Good".into(),
            chaos_url: format!("{base_url}/good.zip"),
            etag: Some("bad\r\nInjected: yes".into()),
            last_modified: Some("bad\x00lm".into()),
            last_updated: "2026-12-01".into(),
            last_count: 0,
            seen_hashes_zblob: Vec::new(),
        },
    );

    let entries = vec![
        ChaosIndexEntry {
            name: "Fail500".into(),
            program_url: "https://hackerone.com/fail500".into(),
            url: format!("{base_url}/fail500.zip"),
            count: 5,
            change: 1,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-12-30T10:00:00Z".into(),
            swag: false,
        },
        ChaosIndexEntry {
            name: "Corrupt".into(),
            program_url: "https://hackerone.com/corrupt".into(),
            url: format!("{base_url}/corrupt.zip"),
            count: 5,
            change: 1,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-12-30T10:00:00Z".into(),
            swag: false,
        },
        ChaosIndexEntry {
            name: "Good".into(),
            program_url: "https://hackerone.com/good".into(),
            url: format!("{base_url}/good.zip"),
            count: 1,
            change: 1,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-12-30T10:00:00Z".into(),
            swag: false,
        },
    ];

    let conn =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
            .expect("connector");
    let (events, stats) = conn
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_054_500,
        )
        .await
        .expect("sync isolates errors and succeeds");

    assert_eq!(stats.archives_rejected_safety, 2);
    assert_eq!(stats.archives_streamed, 1);
    assert_eq!(stats.new_subdomains_emitted, 1);
    assert!(events
        .iter()
        .any(|e| e.kind == DeltaEventKind::SubdomainNewlyResolved
            && e.canonical_key == "new.good.example"));
    // Corrupt archive MUST NOT commit its ETag into watermarks!
    assert!(!watermarks.contains_key("hackerone:corrupt"));
    assert_eq!(
        watermarks
            .get("hackerone:good")
            .and_then(|w| w.etag.as_deref()),
        Some("\"good-etag-v1\"")
    );

    server.abort();
}

// ============================================================================
// Section D: All 5 BountyTargets Platforms + Connector Error & ETag Matrix
// ============================================================================

#[tokio::test]
async fn bounty_targets_data_all_five_platforms_schemas() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base = format!("http://127.0.0.1:{}", addr.port());

    let app = Router::new()
        .route("/hackerone_data.json", get(|| async {
            r#"[{"name":"H1 Corp","handle":"h1corp","url":"https://hackerone.com/h1corp","offers_bounty":true,"targets":{"in_scope":[{"asset_identifier":"*.h1.example","asset_type":"URL","eligible_for_bounty":true,"eligible_for_submission":true}],"out_of_scope":[{"asset_identifier":"oob.h1.example"}]}}]"#
        }))
        .route("/bugcrowd_data.json", get(|| async {
            r#"[{"name":"BC Corp","slug":"bccorp","url":"https://bugcrowd.com/bccorp","max_payout":5000,"targets":{"in_scope":[{"target":"app.bc.example","type":"website"}],"out_of_scope":[]}}]"#
        }))
        .route("/intigriti_data.json", get(|| async {
            r#"[{"name":"Inti Corp","id":"inticorp","url":"https://app.intigriti.com/programs/inticorp","max_bounty":10000,"targets":{"in_scope":[{"endpoint":"api.inti.example","type":"url"}],"out_of_scope":[]}}]"#
        }))
        .route("/yeswehack_data.json", get(|| async {
            r#"[{"name":"YWH Corp","id":"ywhcorp","url":"https://yeswehack.com/programs/ywhcorp","min_bounty":100,"max_bounty":3000,"targets":{"in_scope":[{"target":"web.ywh.example","type":"web-application"}],"out_of_scope":[]}}]"#
        }))
        .route("/federacy_data.json", get(|| async {
            r#"[{"name":"Fed Corp","id":"fedcorp","url":"https://www.federacy.com/fedcorp","offers_bounty":true,"targets":{"in_scope":[{"identifier":"fed.example","type":"website"}],"out_of_scope":[]}}]"#
        }));

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // Default platform set fetches the 4 active upstream datasets (H1, Bugcrowd, Intigriti, YWH).
    let conn_default =
        BountyTargetsDataConnector::with_base_url(&base, Duration::from_secs(5), true)
            .expect("connector");
    let mut state_default = FeedFetchState::default();
    let FeedFetchResult::Updated(default_progs) = conn_default
        .fetch_programs(&mut state_default)
        .await
        .expect("fetch default 4 platforms")
    else {
        panic!("expected Updated");
    };
    assert_eq!(default_progs.len(), 4);

    // Explicit 5-platform override still supports mirrors serving federacy_data.json.
    let conn = BountyTargetsDataConnector::with_base_url(&base, Duration::from_secs(5), true)
        .expect("connector")
        .with_platforms(vec![
            Platform::HackerOne,
            Platform::Bugcrowd,
            Platform::Intigriti,
            Platform::YesWeHack,
            Platform::Federacy,
        ]);
    let mut state = FeedFetchState::default();
    let FeedFetchResult::Updated(progs) = conn.fetch_programs(&mut state).await.expect("fetch")
    else {
        panic!("expected Updated");
    };
    assert_eq!(progs.len(), 5);
    let ids: Vec<&str> = progs.iter().map(|p| p.program_id.as_str()).collect();
    assert!(ids.contains(&"hackerone:h1corp"));
    assert!(ids.contains(&"bugcrowd:bccorp"));
    assert!(ids.contains(&"intigriti:inticorp"));
    assert!(ids.contains(&"yeswehack:ywhcorp"));
    assert!(ids.contains(&"federacy:fedcorp"));

    // Resilient per-platform isolation: a single HTTP 404 platform (e.g. removed federacy_data.json)
    // must NOT abort the other working platforms.
    let partial_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let partial_addr = partial_listener.local_addr().expect("addr");
    let partial_base = format!("http://127.0.0.1:{}", partial_addr.port());
    let partial_app = Router::new().route(
        "/hackerone_data.json",
        get(|| async {
            r#"[{"name":"H1 Live","handle":"h1live","url":"https://hackerone.com/h1live","offers_bounty":true,"targets":{"in_scope":[{"asset_identifier":"api.h1live.example","asset_type":"URL"}],"out_of_scope":[]}}]"#
        }),
    );
    let partial_server = tokio::spawn(async move {
        let _ = axum::serve(partial_listener, partial_app).await;
    });
    let conn_partial =
        BountyTargetsDataConnector::with_base_url(&partial_base, Duration::from_secs(5), true)
            .expect("partial connector")
            .with_platforms(vec![Platform::HackerOne, Platform::Federacy]);
    let mut partial_state = FeedFetchState::default();
    let FeedFetchResult::Updated(partial_progs) = conn_partial
        .fetch_programs(&mut partial_state)
        .await
        .expect("partial fetch should succeed despite 1 platform 404")
    else {
        panic!("expected Updated");
    };
    assert_eq!(partial_progs.len(), 1);
    assert_eq!(partial_progs[0].program_id, "hackerone:h1live");
    partial_server.abort();

    // Also direct call check for malformed JSON on `parse_bounty_targets_platform_json`.
    assert!(parse_bounty_targets_platform_json(Platform::Bugcrowd, b"{not-array", 1).is_err());

    server.abort();
}

#[tokio::test]
async fn connector_malformed_and_oversized_body_never_commits_etag() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base = format!("http://127.0.0.1:{}", addr.port());

    let app = Router::new()
        .route(
            "/hackerone_data.json",
            get(|| async {
                (
                    StatusCode::OK,
                    [
                        (header::ETAG, "\"poison-malformed-etag\""),
                        (header::LAST_MODIFIED, "Wed, 30 Dec 2026 00:00:00 GMT"),
                    ],
                    "{truncated-json",
                )
            }),
        )
        .route(
            "/bugcrowd_data.json",
            get(|| async {
                (
                    StatusCode::OK,
                    [(header::ETAG, "\"poison-oversize-etag\"")],
                    "A".repeat(1024),
                )
            }),
        );

    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    // 1. Malformed JSON MUST NOT commit ETag/Last-Modified.
    let conn1 = BountyTargetsDataConnector::with_base_url(&base, Duration::from_secs(5), true)
        .expect("conn1")
        .with_platforms(vec![Platform::HackerOne]);
    let mut st1 = FeedFetchState::default();
    assert!(matches!(
        conn1.fetch_programs(&mut st1).await,
        Err(ScopeGovError::Json(_))
    ));
    assert!(st1.etags.is_empty());
    assert!(st1.last_modified.is_empty());

    // 2. Oversized body exceeding cap MUST return ResponseTooLarge AND NOT commit ETag.
    let conn2 = BountyTargetsDataConnector::with_base_url(&base, Duration::from_secs(5), true)
        .expect("conn2")
        .with_platforms(vec![Platform::Bugcrowd])
        .with_max_response_bytes(128);
    let mut st2 = FeedFetchState::default();
    assert!(matches!(
        conn2.fetch_programs(&mut st2).await,
        Err(ScopeGovError::ResponseTooLarge { .. })
    ));
    assert!(st2.etags.is_empty());

    server.abort();
}

#[tokio::test]
async fn connectors_http_401_403_429_500_and_malformed_json_error_matrix() {
    for status in [
        StatusCode::UNAUTHORIZED,
        StatusCode::FORBIDDEN,
        StatusCode::TOO_MANY_REQUESTS,
        StatusCode::INTERNAL_SERVER_ERROR,
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let base = format!("http://127.0.0.1:{}", addr.port());
        let app = Router::new().fallback(move || async move { status });
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let connectors: Vec<Box<dyn ScopeConnector>> = vec![
            Box::new(
                BountyTargetsDataConnector::with_base_url(&base, Duration::from_secs(5), true)
                    .unwrap()
                    .with_platforms(vec![Platform::HackerOne]),
            ),
            Box::new(
                HackerOneDirectConnector::new(
                    Some(&base),
                    Some("u"),
                    Some("t"),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
            Box::new(
                BugcrowdDirectConnector::new(Some(&base), Duration::from_secs(5), true).unwrap(),
            ),
            Box::new(
                IntigritiDirectConnector::new(
                    Some(&base),
                    Some("tok"),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
            Box::new(
                YesWeHackDirectConnector::new(
                    Some(&base),
                    Some("tok"),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
            Box::new(
                ImmunefiDirectConnector::new(
                    Some(&format!("{base}/programs.json")),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
            Box::new(
                HackenProofDirectConnector::new(
                    Some(&format!("{base}/programs")),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
            Box::new(
                DiscloseIoConnector::new(
                    Some(&format!("{base}/list.json")),
                    Duration::from_secs(5),
                    true,
                )
                .unwrap(),
            ),
        ];

        for conn in connectors {
            let mut st = FeedFetchState::default();
            let err = conn.fetch_programs(&mut st).await;
            assert!(
                matches!(err, Err(ScopeGovError::Http(_))),
                "connector `{}` on HTTP {status} expected Http error, got {err:?}",
                conn.id()
            );
            assert!(st.etags.is_empty());
        }

        server.abort();
    }

    // Wrong JSON schema (`{"wrong": 1}`) rejected cleanly by direct connectors.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base = format!("http://127.0.0.1:{}", addr.port());
    let app = Router::new().fallback(|| async { r#"{"unexpected": true}"# });
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut st = FeedFetchState::default();
    let h1 = HackerOneDirectConnector::new(Some(&base), None, None, Duration::from_secs(5), true)
        .unwrap();
    assert!(matches!(
        h1.fetch_programs(&mut st).await,
        Err(ScopeGovError::Parse(_))
    ));
    let bc = BugcrowdDirectConnector::new(Some(&base), Duration::from_secs(5), true).unwrap();
    assert!(matches!(
        bc.fetch_programs(&mut st).await,
        Err(ScopeGovError::Parse(_))
    ));
    let ig =
        IntigritiDirectConnector::new(Some(&base), None, Duration::from_secs(5), true).unwrap();
    assert!(matches!(
        ig.fetch_programs(&mut st).await,
        Err(ScopeGovError::Parse(_))
    ));
    let ywh =
        YesWeHackDirectConnector::new(Some(&base), None, Duration::from_secs(5), true).unwrap();
    assert!(matches!(
        ywh.fetch_programs(&mut st).await,
        Err(ScopeGovError::Parse(_))
    ));
    let hp =
        HackenProofDirectConnector::new(Some(&format!("{base}/p")), Duration::from_secs(5), true)
            .unwrap();
    assert!(matches!(
        hp.fetch_programs(&mut st).await,
        Err(ScopeGovError::Parse(_))
    ));
    server.abort();
}

#[tokio::test]
async fn disclose_io_connector_304_malformed_entries_and_enrichment() {
    let raw = br#"[
        123,
        {"program_name": "   "},
        {"program_name": "Acme Corp", "policy_url": "https://acme.example/security", "safe_harbor": "full", "offers_bounty": "yes", "preferred_languages": "en, fr"},
        {"program_name": "Vdp Org", "safe_harbor": "partial", "offers_bounty": "no"}
    ]"#;
    let parsed = parse_disclose_io_json(raw).expect("parse disclose");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].safe_harbor, SafeHarborTier::Full);
    assert_eq!(parsed[0].offers_bounty, Some(true));
    assert_eq!(parsed[0].preferred_languages, vec!["en", "fr"]);
    assert_eq!(parsed[1].offers_bounty, Some(false));

    let mut prog = build_program(
        "hackerone:acme",
        Platform::HackerOne,
        vec![("acme.example", None, false)],
        vec![],
    );
    prog.name = "Acme Corp".into();
    let old_hash = prog.policy_blake3.clone();
    let n = DiscloseIoConnector::enrich_programs(std::slice::from_mut(&mut prog), &parsed)
        .expect("enrich");
    assert_eq!(n, 1);
    assert_eq!(prog.policy.safe_harbor, SafeHarborTier::Full);
    assert_ne!(prog.policy_blake3, old_hash);

    // 304 Not Modified roundtrip.
    let hits = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let feed_url = format!("http://127.0.0.1:{}/diodb.json", addr.port());
    let app = Router::new().route(
        "/diodb.json",
        get({
            let hits = Arc::clone(&hits);
            move |headers: axum::http::HeaderMap| {
                let hits = Arc::clone(&hits);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    if headers
                        .get(header::IF_NONE_MATCH)
                        .and_then(|v| v.to_str().ok())
                        == Some("\"dio-v1\"")
                    {
                        return StatusCode::NOT_MODIFIED.into_response();
                    }
                    (
                        StatusCode::OK,
                        [(header::ETAG, "\"dio-v1\"")],
                        r#"[{"program_name":"Acme Corp","safe_harbor":"full"}]"#,
                    )
                        .into_response()
                }
            }
        }),
    );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let conn = DiscloseIoConnector::new(Some(&feed_url), Duration::from_secs(5), true).unwrap();
    let mut state = FeedFetchState::default();
    assert!(matches!(
        conn.fetch_programs(&mut state).await.unwrap(),
        FeedFetchResult::Updated(_)
    ));
    assert!(matches!(
        conn.fetch_programs(&mut state).await.unwrap(),
        FeedFetchResult::NotModified
    ));
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    server.abort();
}

#[tokio::test]
async fn local_fixture_connector_records_files_and_missing_file() {
    let mut state = FeedFetchState::default();
    let rec = build_program(
        "custom:local",
        Platform::Custom,
        vec![("local.example", None, false)],
        vec![],
    );
    let mem = LocalFixtureConnector::from_records(vec![rec.clone()]);
    let FeedFetchResult::Updated(got) = mem.fetch_programs(&mut state).await.expect("mem") else {
        panic!("expected Updated");
    };
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].program_id, "custom:local");

    let tmp = TempDir::new().unwrap();
    let single_path = tmp.path().join("single.json");
    std::fs::write(&single_path, serde_json::to_vec(&rec).unwrap()).unwrap();
    let single = LocalFixtureConnector::from_file(single_path);
    assert!(matches!(
        single.fetch_programs(&mut state).await.unwrap(),
        FeedFetchResult::Updated(v) if v.len() == 1
    ));

    let missing = LocalFixtureConnector::from_file(tmp.path().join("does-not-exist.json"));
    assert!(matches!(
        missing.fetch_programs(&mut state).await,
        Err(ScopeGovError::Io(_))
    ));
}

#[tokio::test]
async fn security_txt_parser_pgp_and_fetcher_404_500_and_scope_block() {
    let raw = "\
-----BEGIN PGP SIGNED MESSAGE-----
Hash: SHA512

# Security contact
Contact: mailto:sec@example.com
Expires: 2030-01-01T00:00:00Z
Policy: https://example.com/security
Preferred-Languages: en, de
-----BEGIN PGP SIGNATURE-----
iQIzBAEBCgAdFiEEfake
-----END PGP SIGNATURE-----
";
    let doc = parse_security_txt(raw);
    assert!(doc.pgp_clearsigned);
    assert_eq!(doc.contacts, vec!["mailto:sec@example.com"]);
    assert_eq!(doc.preferred_languages, vec!["en", "de"]);
    assert!(doc.is_unexpired(1_767_053_400));
    assert!(!doc.is_unexpired(2_000_000_000));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let app = Router::new().route(
        "/.well-known/security.txt",
        get(|| async { StatusCode::NOT_FOUND }),
    );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let prog = build_program(
        "custom:sim",
        Platform::Custom,
        vec![("127.0.0.1", None, false)],
        vec![],
    );
    let ast = Arc::new(CompiledScopeAst::from_program(&prog).with_allow_loopback_sim(true));
    let fetcher = SecurityTxtFetcher::new(ast, Duration::from_secs(5), true).expect("fetcher");
    assert_eq!(
        fetcher
            .fetch_for_origin(&format!("http://127.0.0.1:{}", addr.port()))
            .await
            .expect("404 -> None"),
        None
    );
    // Out-of-scope origin denied pre-flight.
    assert!(matches!(
        fetcher
            .fetch_for_origin("https://not-in-scope.example")
            .await,
        Err(ScopeGovError::Core(_))
    ));
    server.abort();
}

// ============================================================================
// Section E: Exporters Path-Exclusion Withholding, RPS Clamping, Atomic O_EXCL
// ============================================================================

#[test]
fn exporters_withhold_path_excluded_hosts_from_caplock_and_lazarus() {
    let prog = build_program(
        "hackerone:pathexcl",
        Platform::HackerOne,
        vec![
            ("api.example.com", None, false),
            ("https://app.example.com/v2", None, false),
            ("*.wild.example", None, true),
            ("clean.example.com", None, false),
        ],
        vec![
            ("https://api.example.com/admin", None),
            ("https://app.example.com/v2/secret", None),
            ("https://sub.wild.example/private", None),
        ],
    );

    let cap = export_caplock_toml(
        &prog,
        &["api.example.com".into(), "sub.wild.example".into()],
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock");
    for forbidden in ["api.example.com", "app.example.com", "sub.wild.example"] {
        assert!(
            !cap.allow_domains.iter().any(|s| s.contains(forbidden))
                && !cap.forward_allowlist.iter().any(|s| s.contains(forbidden)),
            "path-excluded host `{forbidden}` leaked into caplock export!"
        );
    }
    assert!(cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://clean.example.com"));
    assert!(!cap.warnings.is_empty());

    let laz = export_lazarus_allow_txt(&prog, None, 1_767_054_000).expect("lazarus");
    let pos: Vec<&str> = laz
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(!pos.contains(&"api.example.com"));
    assert!(pos.contains(&"clean.example.com"));
    // Fail-closed negations emitted so wildcard cannot hit excluded paths!
    assert!(laz.allow_txt.contains("!api.example.com"));
    assert!(laz.allow_txt.contains("!sub.wild.example"));
}

#[test]
fn caplock_rps_clamps_nan_zero_negative_inf_and_extreme_values() {
    for bad_rps in [
        f64::NAN,
        0.0,
        -5.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.001,
        f64::MAX,
    ] {
        let mut prog = build_program(
            "hackerone:rps",
            Platform::HackerOne,
            vec![("rps.example", None, false)],
            vec![],
        );
        prog.policy.max_rps = bad_rps;
        let mut budget = PodProfile::Small2Gb.budget();
        if bad_rps.is_nan() {
            budget.pod_max_rps = 0.0;
        }
        let art = export_caplock_toml(&prog, &[], budget, &CaplockExportOptions::default())
            .expect("caplock export");
        assert!(art.agent_max_rps >= 1);
        assert!(art.agent_max_rps <= 10_000);
        let parsed: toml::Value = toml::from_str(&art.toml_text).expect("valid TOML");
        assert!(parsed.get("velocity").is_some());
    }
}

#[test]
fn lazarus_hmac_sig_validation_and_empty_key_and_tamper_detection() {
    assert!(compute_lazarus_allow_sig(b"example.com\n", b"").is_err());
    let sig1 = compute_lazarus_allow_sig(b"example.com\n", b"secret-key").expect("sig1");
    let sig2 = compute_lazarus_allow_sig(b"example.com\n", b"secret-key").expect("sig2");
    let sig_tampered = compute_lazarus_allow_sig(b"example.org\n", b"secret-key").expect("tamper");
    let sig_wrong_key = compute_lazarus_allow_sig(b"example.com\n", b"other-key").expect("key");
    assert_eq!(sig1, sig2);
    assert_eq!(sig1.len(), 65);
    assert!(sig1.ends_with('\n'));
    assert_ne!(sig1, sig_tampered);
    assert_ne!(sig1, sig_wrong_key);
}

#[test]
fn atomic_file_writers_resist_concurrent_writes_and_preplanted_symlinks() {
    let prog = build_program(
        "hackerone:atomic",
        Platform::HackerOne,
        vec![("atomic.example", None, false)],
        vec![],
    );
    let cap = export_caplock_toml(
        &prog,
        &[],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("cap");
    let laz = export_lazarus_allow_txt(&prog, Some(b"hmac-key"), 1_767_054_000).expect("laz");

    let tmp = TempDir::new().unwrap();
    let sentinel = tmp.path().join("sentinel.txt");
    std::fs::write(&sentinel, b"DO_NOT_OVERWRITE").unwrap();

    // Pre-plant the old predictable temp filename as a symlink to `sentinel` on Unix.
    #[cfg(unix)]
    {
        let old_predictable = tmp
            .path()
            .join(format!(".caplock.toml.tmp.{}", std::process::id()));
        std::os::unix::fs::symlink(&sentinel, &old_predictable).unwrap();
    }

    let cap_path = Arc::new(tmp.path().join("caplock.toml"));
    let laz_dir = Arc::new(tmp.path().join("laz"));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let cp = Arc::clone(&cap_path);
        let ld = Arc::clone(&laz_dir);
        let cap_c = cap.clone();
        let laz_c = laz.clone();
        handles.push(std::thread::spawn(move || {
            write_caplock_toml_atomic(&cp, &cap_c).expect("atomic caplock");
            write_lazarus_scope_atomic(&ld, &laz_c).expect("atomic lazarus");
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }

    assert_eq!(std::fs::read(&sentinel).unwrap(), b"DO_NOT_OVERWRITE");
    assert_eq!(std::fs::read_to_string(&*cap_path).unwrap(), cap.toml_text);
    assert_eq!(
        std::fs::read_to_string(laz_dir.join("allow.txt")).unwrap(),
        laz.allow_txt
    );
    // Ensure zero temporary files remain in `laz_dir`.
    let leftovers: Vec<_> = std::fs::read_dir(&*laz_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
}

// ============================================================================
// Section F: Property Tests (`proptest!`)
// ============================================================================

proptest! {
    #[test]
    fn prop_normalize_url_path_is_idempotent_and_starts_with_slash(raw in "[a-zA-Z0-9/_.;%-]{0,64}") {
        let n1 = normalize_url_path(&raw);
        let n2 = normalize_url_path(&n1);
        prop_assert!(n1.starts_with('/'));
        prop_assert_eq!(n1, n2);
    }

    #[test]
    fn prop_ambiguous_ipv4_literals_never_canonicalize_as_domains(a in any::<u8>(), b in any::<u8>(), c in any::<u8>(), d in any::<u8>()) {
        let num = u32::from(Ipv4Addr::new(a, b, c, d));
        let dec_ip = num.to_string();
        let hex_ip = format!("0x{num:08x}");
        let oct_ip = format!("0{a:o}.0{b:o}.0{c:o}.0{d:o}");
        prop_assert!(canonicalize_domain(&dec_ip).is_err());
        prop_assert!(canonicalize_domain(&hex_ip).is_err());
        prop_assert!(canonicalize_domain(&oct_ip).is_err());
    }

    #[test]
    fn prop_seen_hashes_zblob_roundtrip_sorted_unique_little_endian(mut hashes in proptest::collection::vec(any::<u64>(), 0..128)) {
        let blob = encode_seen_hashes_zblob(&hashes).expect("encode");
        let decoded = decode_seen_hashes_zblob(&blob).expect("decode");
        hashes.sort_unstable();
        hashes.dedup();
        prop_assert_eq!(decoded, hashes);
    }

    #[test]
    fn prop_compiled_ast_exclusion_always_dominates_include(
        sub in "[a-z][a-z0-9]{1,8}",
        base in "[a-z][a-z0-9]{2,8}",
    ) {
        let base_dom = format!("{base}.example");
        let wild = format!("*.{base_dom}");
        let target = format!("{sub}.{base_dom}");
        let prog = build_program(
            "hackerone:prop",
            Platform::HackerOne,
            vec![(&wild, None, true)],
            vec![(&target, None)],
        );
        let ast = CompiledScopeAst::from_program(&prog);
        let dec = ast.evaluate(&ScopeCandidate::Host { host: target }, ScopeAction::ActiveSafe);
        let is_excluded = matches!(
            dec,
            ScopeDecision::Deny {
                reason: ScopeDenyReason::ExplicitlyExcluded { .. }
            }
        );
        prop_assert!(is_excluded);
    }
}

#[tokio::test]
async fn chaos_sync_oversized_zip_does_not_commit_etag_and_allows_retry() {
    let valid_zip = make_zip(&[("retry.example.txt", b"fresh.retry.example\n")]);
    let calls = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://127.0.0.1:{}", addr.port());

    let app = Router::new().route(
        "/retry.zip",
        get({
            let calls = Arc::clone(&calls);
            let valid_zip = Arc::new(valid_zip);
            move |headers: axum::http::HeaderMap| {
                let calls = Arc::clone(&calls);
                let valid_zip = Arc::clone(&valid_zip);
                async move {
                    let n = calls.fetch_add(1, Ordering::SeqCst);
                    if headers.get(header::IF_NONE_MATCH).is_some() {
                        return StatusCode::NOT_MODIFIED.into_response();
                    }
                    if n == 0 {
                        // First response advertises Content-Length > 25 MiB cap + ETag.
                        (
                            StatusCode::OK,
                            [
                                (header::ETAG, "\"poison-oversize-etag\""),
                                (header::CONTENT_LENGTH, "30000000"),
                            ],
                            Vec::new(),
                        )
                            .into_response()
                    } else {
                        (
                            StatusCode::OK,
                            [(header::ETAG, "\"good-retry-etag\"")],
                            (*valid_zip).clone(),
                        )
                            .into_response()
                    }
                }
            }
        }),
    );
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let prog = build_program(
        "hackerone:retry",
        Platform::HackerOne,
        vec![("*.retry.example", None, true)],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    let mut tracked = BTreeMap::new();
    tracked.insert(prog.program_id.clone(), (&prog, &ast));
    let mut watermarks = BTreeMap::new();
    let entries = vec![ChaosIndexEntry {
        name: "Retry".into(),
        program_url: "https://hackerone.com/retry".into(),
        url: format!("{base_url}/retry.zip"),
        count: 1,
        change: 1,
        is_new: false,
        platform: "hackerone".into(),
        bounty: true,
        last_updated: "2026-12-30T11:00:00Z".into(),
        swag: false,
    }];

    let conn =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base_url, Duration::from_secs(5))
            .unwrap();
    let (ev1, st1) = conn
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_054_600,
        )
        .await
        .expect("first sync isolates oversize");
    assert_eq!(st1.archives_rejected_safety, 1);
    assert!(ev1.is_empty());
    assert!(!watermarks.contains_key("hackerone:retry"));

    // Second sync retries without sending poisoned ETag and succeeds!
    let (ev2, st2) = conn
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_054_700,
        )
        .await
        .expect("second sync succeeds");
    assert_eq!(st2.archives_streamed, 1);
    assert!(ev2
        .iter()
        .any(|e| e.kind == DeltaEventKind::SubdomainNewlyResolved
            && e.canonical_key == "fresh.retry.example"));
    assert_eq!(
        watermarks
            .get("hackerone:retry")
            .and_then(|w| w.etag.as_deref()),
        Some("\"good-retry-etag\"")
    );

    server.abort();
}

#[test]
fn ast_ipv6_url_prefix_and_schemeless_path_and_wildcard_url_rules() {
    let prog = build_program(
        "hackerone:v6url",
        Platform::HackerOne,
        vec![
            ("https://[2001:db8::10]:8443/api", None, false),
            ("schemeless.example/v1", None, false),
            ("https://*.wildurl.example", None, false),
            ("[2001:db8::20]", None, false),
        ],
        vec![("https://[2001:db8::10]:8443/api/internal", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://[2001:db8::10]:8443/api/items".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://[2001:db8::10]:8443/api/INTERNAL/keys".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "http://schemeless.example/v1/ok".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "sub.wildurl.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "[2001:db8::20]".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
}

#[tokio::test]
async fn direct_connectors_handle_304_not_modified_and_redact_debug_tokens() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base = format!("http://127.0.0.1:{}", addr.port());
    let app = Router::new().fallback(|| async { StatusCode::NOT_MODIFIED });
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let h1 = HackerOneDirectConnector::new(
        Some(&base),
        Some("alice"),
        Some("super_secret_h1_token"),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    let ig = IntigritiDirectConnector::new(
        Some(&base),
        Some("super_secret_ig_token"),
        Duration::from_secs(5),
        true,
    )
    .unwrap();
    let ywh = YesWeHackDirectConnector::new(
        Some(&base),
        Some("super_secret_ywh_token"),
        Duration::from_secs(5),
        true,
    )
    .unwrap();

    // Debug output MUST NEVER leak API credentials.
    assert!(!format!("{h1:?}").contains("super_secret_h1_token"));
    assert!(!format!("{ig:?}").contains("super_secret_ig_token"));
    assert!(!format!("{ywh:?}").contains("super_secret_ywh_token"));

    let mut st = FeedFetchState::default();
    assert!(matches!(
        h1.fetch_programs(&mut st).await.unwrap(),
        FeedFetchResult::NotModified
    ));
    assert!(matches!(
        ig.fetch_programs(&mut st).await.unwrap(),
        FeedFetchResult::NotModified
    ));
    assert!(matches!(
        ywh.fetch_programs(&mut st).await.unwrap(),
        FeedFetchResult::NotModified
    ));

    server.abort();
}

#[test]
fn chaos_extract_zip_empty_archive_and_max_entries_limit() {
    let prog = build_program(
        "hackerone:lim",
        Platform::HackerOne,
        vec![("*.lim.example", None, true)],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);

    let empty_zip = make_zip(&[]);
    let out = extract_and_diff_chaos_zip(&empty_zip, &ast, &[], &ChaosZipLimits::default())
        .expect("empty zip ok");
    assert!(out.new_subdomains.is_empty());
    assert!(out.updated_hashes.is_empty());

    let two_files = make_zip(&[("a.txt", b"a.lim.example\n"), ("b.txt", b"b.lim.example\n")]);
    let tight = ChaosZipLimits {
        max_entries: 1,
        ..ChaosZipLimits::default()
    };
    assert!(extract_and_diff_chaos_zip(&two_files, &ast, &[], &tight).is_err());

    // Normal limits merge both members cleanly.
    let ok = extract_and_diff_chaos_zip(&two_files, &ast, &[], &ChaosZipLimits::default())
        .expect("two files ok");
    assert_eq!(ok.new_subdomains, vec!["a.lim.example", "b.lim.example"]);
}

#[test]
fn ast_empty_catalog_fails_closed_and_control_bytes_rejected() {
    let empty_ast = CompiledScopeAst::from_programs(&[]);
    assert_eq!(empty_ast.program_count(), 0);
    assert!(!empty_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "example.com".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());
    assert!(!empty_ast
        .evaluate_ip(
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            ScopeAction::Passive
        )
        .is_allowed());
    assert!(!empty_ast
        .evaluate_cname_chain(&["cdn.example.com".into()], ScopeAction::Passive)
        .is_allowed());

    let bad_rule = canonicalize_scope_identifier(
        "bad\x07host.example",
        Some("domain"),
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert!(matches!(bad_rule.kind, AssetKind::UnsupportedManual { .. }));
    assert_eq!(bad_rule.canonical, "unsupported:control_bytes");

    let bad_asn =
        canonicalize_scope_identifier("AS0", Some("asn"), false, false, true, true, None, None);
    assert!(matches!(bad_asn.kind, AssetKind::UnsupportedManual { .. }));
}

#[test]
fn exporters_withhold_wildcards_on_fallback_globs_wildcard_urls_unparseable_and_include_apex_exclusions(
) {
    // 1. Fallback host glob exclusion (`staging-*.example.com`) + wildcard URL exclusion
    //    (`https://*.globurl.example/admin`) must withhold wildcards in BOTH caplock & L.A.Z.A.R.U.S.!
    let mut prog_fallback = build_program(
        "hackerone:fallback_excl",
        Platform::HackerOne,
        vec![
            ("*.example.com", None, false),
            ("*.globurl.example", None, false),
            ("*.clean.example", None, false),
        ],
        vec![
            ("staging-*.example.com", Some("domain")),
            ("https://*.globurl.example/admin", Some("url")),
        ],
    );
    // Mark wildcards with include_apex = true so caplock would emit `*.domain` if overlap missed!
    for inc in &mut prog_fallback.includes {
        if let AssetKind::WildcardDomain { include_apex, .. } = &mut inc.kind {
            *include_apex = true;
        }
    }
    finalize_program_record(&mut prog_fallback).unwrap();
    let ast = CompiledScopeAst::from_program(&prog_fallback);
    assert!(ast.wildcard_has_overlapping_exclusion("example.com"));
    assert!(ast.wildcard_has_overlapping_exclusion("globurl.example"));
    assert!(!ast.wildcard_has_overlapping_exclusion("clean.example"));

    let cap = export_caplock_toml(
        &prog_fallback,
        &[
            "ok.example.com".into(),
            "staging-1.example.com".into(),
            "ok.globurl.example".into(),
        ],
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock fallback");
    assert!(!cap.allow_domains.iter().any(|d| d == "*.example.com"));
    assert!(!cap.allow_domains.iter().any(|d| d == "*.globurl.example"));
    assert!(cap.allow_domains.iter().any(|d| d == "*.clean.example"));
    assert!(cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://ok.example.com"));
    assert!(!cap
        .forward_allowlist
        .iter()
        .any(|u| u.contains("staging-1.example.com")));

    let laz = export_lazarus_allow_txt(&prog_fallback, None, 1_767_054_000).expect("laz fallback");
    let pos_lines: Vec<&str> = laz
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(!pos_lines.contains(&"*.example.com"));
    assert!(!pos_lines.contains(&"*.globurl.example"));
    assert!(pos_lines.contains(&"*.clean.example"));

    // 2. Unparseable network exclusion -> ZERO positive entries in BOTH caplock & L.A.Z.A.R.U.S.!
    let prog_unparseable = build_program(
        "hackerone:bad_cidr_excl",
        Platform::HackerOne,
        vec![
            ("*.safe.example", None, false),
            ("safe.example", None, false),
        ],
        vec![("not-a-valid-cidr/999", Some("cidr"))],
    );
    let ast_bad = CompiledScopeAst::from_program(&prog_unparseable);
    assert!(ast_bad.has_unparseable_network_exclusion());

    let cap_bad = export_caplock_toml(
        &prog_unparseable,
        &["api.safe.example".into()],
        PodProfile::Small2Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock bad cidr");
    assert!(cap_bad.allow_domains.is_empty());
    assert!(cap_bad.forward_allowlist.is_empty());

    let laz_bad =
        export_lazarus_allow_txt(&prog_unparseable, None, 1_767_054_000).expect("laz bad");
    let bad_pos: Vec<&str> = laz_bad
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(
        bad_pos.is_empty(),
        "unparseable network exclusion must withhold ALL positive entries, got {bad_pos:?}"
    );

    // 3. WildcardDomain { include_apex: true } exclusion emits BOTH `!*.dev.example.com` AND `!dev.example.com`!
    let mut prog_apex_excl = build_program(
        "hackerone:apex_excl",
        Platform::HackerOne,
        vec![("*.example.com", None, false)],
        vec![("*.dev.example.com", Some("wildcard"))],
    );
    for exc in &mut prog_apex_excl.excludes {
        if let AssetKind::WildcardDomain { include_apex, .. } = &mut exc.kind {
            *include_apex = true;
        }
    }
    finalize_program_record(&mut prog_apex_excl).unwrap();
    let laz_apex =
        export_lazarus_allow_txt(&prog_apex_excl, None, 1_767_054_000).expect("laz apex excl");
    assert!(laz_apex.allow_txt.contains("!*.dev.example.com"));
    assert!(laz_apex.allow_txt.contains("!dev.example.com"));

    // 4. Fallback PSL/multi-tenant wildcard exclusion (`include: *.tenant.github.io` +
    //    `exclude: *.github.io`) must withhold `*.tenant.github.io` AND emit `!*.github.io` + `!github.io`!
    let prog_psl = build_program(
        "hackerone:psl_fallback_excl",
        Platform::HackerOne,
        vec![("*.tenant.github.io", None, false)],
        vec![("*.github.io", Some("domain"))],
    );
    let ast_psl = CompiledScopeAst::from_program(&prog_psl);
    assert!(!ast_psl
        .evaluate(
            &ScopeCandidate::Host {
                host: "app.tenant.github.io".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());
    assert!(ast_psl.wildcard_has_unrepresentable_lazarus_exclusion("tenant.github.io"));

    let cap_psl = export_caplock_toml(
        &prog_psl,
        &["app.tenant.github.io".into()],
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock psl");
    assert!(cap_psl.allow_domains.is_empty());
    assert!(cap_psl.forward_allowlist.is_empty());

    let laz_psl = export_lazarus_allow_txt(&prog_psl, None, 1_767_054_000).expect("laz psl");
    let psl_pos: Vec<&str> = laz_psl
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(
        !psl_pos.contains(&"*.tenant.github.io"),
        "PSL-excluded wildcard leaked into L.A.Z.A.R.U.S. allow.txt: {psl_pos:?}"
    );
    assert!(laz_psl.allow_txt.contains("!*.github.io"));
    assert!(laz_psl.allow_txt.contains("!github.io"));
}

#[tokio::test]
async fn immunefi_direct_connector_keeps_payout_table_low_ordered_when_max_bounty_below_50k() {
    let payload = serde_json::json!([
        {
            "id": "small-protocol",
            "project": "Small Protocol",
            "maxBounty": 10000,
            "assets": [
                {"url": "https://app.smallproto.example", "type": "websites_and_applications"}
            ]
        },
        {
            "id": "tiny-protocol",
            "project": "Tiny Protocol",
            "maxBounty": 20,
            "assets": [
                {"url": "https://app.tinyproto.example", "type": "websites_and_applications"}
            ]
        }
    ])
    .to_string();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://127.0.0.1:{}/programs.json", addr.port());
    let app = Router::new().fallback(move || {
        let body = payload.clone();
        async move { body }
    });
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let conn = ImmunefiDirectConnector::new(Some(&base_url), Duration::from_secs(5), true)
        .expect("immunefi connector");
    let mut state = FeedFetchState::default();
    let res = conn.fetch_programs(&mut state).await.expect("fetch");
    handle.abort();

    let progs = match res {
        FeedFetchResult::Updated(p) => p,
        FeedFetchResult::NotModified => panic!("expected Updated"),
    };
    assert_eq!(progs.len(), 2);
    for prog in progs {
        for tier in [
            prog.payout_table.low,
            prog.payout_table.medium,
            prog.payout_table.high,
            prog.payout_table.critical,
        ]
        .into_iter()
        .flatten()
        {
            assert!(
                tier.0 <= tier.1,
                "inverted payout tier {:?} for {}",
                tier,
                prog.program_id
            );
        }
    }
}

#[test]
fn scope_connect_target_trait_idna_wildcard_url_inactive_ip_and_whatwg_hygiene() {
    // Active program includes *.example.com, *.xn--mnchen-3ya.de, https://onlypath.example/v2,
    // 203.0.113.10, 2606:4700::/32.
    let active_prog = build_program(
        "hackerone:active_connect",
        Platform::HackerOne,
        vec![
            ("*.example.com", None, true),
            ("xn--mnchen-3ya.de", None, true),
            ("https://onlypath.example/v2", None, false),
            ("203.0.113.10", None, false),
            ("203.0.113.20", None, false),
            ("2606:4700::/32", None, false),
        ],
        vec![
            ("https://*.example.com/admin", None),
            ("https://api.example.com/internal", None),
            ("https://203.0.113.10/admin", None),
            ("https://203.0.113.20/", None),
            ("2606:4700:dead::/48", None),
        ],
    );
    // Inactive program carries an exclusion for punycode münchen.de/admin & wildcard URL.
    let mut inactive_prog = build_program(
        "hackerone:inactive_excl",
        Platform::HackerOne,
        vec![("inactive-only.example", None, false)],
        vec![("https://xn--mnchen-3ya.de/admin", None)],
    );
    inactive_prog.active = false;
    finalize_program_record(&mut inactive_prog).expect("finalize inactive");

    let ast = CompiledScopeAst::from_programs(&[active_prog, inactive_prog]);
    let eval: &dyn ScopeEvaluator = &ast;

    // 1. `#273 #2`: ScopeEvaluator::evaluate_connect_target blocks wildcard-URL exclusions across ALL ports.
    assert!(matches!(
        eval.evaluate_connect_target("api.example.com", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("api.example.com", 8443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // 2. `#273 #2`: IDNA punycode normalization + inactive-program exclusion blocks `CONNECT münchen.de:443`.
    assert!(matches!(
        eval.evaluate_connect_target("münchen.de", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("inactive-only.example", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));

    // 3. `#273 #2` & `#267 #2`: path-restricted UrlPrefix-only host denied on CONNECT AND ActiveSafe Host.
    assert!(matches!(
        eval.evaluate_connect_target("onlypath.example", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Host {
                host: "onlypath.example".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Host {
                host: "onlypath.example".into()
            },
            ScopeAction::AuthorizedAuthDiff
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    // Passive host discovery and full in-prefix URL remain allowed; sibling path denied.
    assert!(eval
        .evaluate(
            &ScopeCandidate::Host {
                host: "onlypath.example".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());
    assert!(eval
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://onlypath.example/v2/items".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Url {
                url: "https://onlypath.example/v1/admin".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope
        }
    ));

    // 4. `#267 #1`: port-unspecified URL exclusion denies non-default ports (:8443, :8080).
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Url {
                url: "https://api.example.com:8443/internal/secret".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Url {
                url: "http://api.example.com:8080/internal".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    // Non-excluded path on non-default port under wildcard include still allowed.
    assert!(eval
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://other.example.com:8443/public".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // 5. IPv4 & IPv6 literal CONNECT evaluation (path-excluded IP, root-excluded IP, IPv6 CIDR radix trie).
    assert!(matches!(
        eval.evaluate_connect_target("203.0.113.10", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("203.0.113.20", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(eval
        .evaluate_connect_target("[2606:4700::1]", 443, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        eval.evaluate_connect_target("[2606:4700:dead::1]", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("[::1]", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("api.example.com", 0, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("fe80::1%eth0", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
    assert!(matches!(
        eval.evaluate_connect_target("bad host", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));

    // 6. IPv6 CIDR radix-trie direct Ip, Url, evaluate_ip, find_overlapping_cidr_exclusion & ASN expansion.
    let v6_ok: IpAddr = "2606:4700::42".parse().expect("v6");
    let v6_ex: IpAddr = "2606:4700:dead::42".parse().expect("v6");
    assert!(eval
        .evaluate(&ScopeCandidate::Ip { ip: v6_ok }, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        eval.evaluate(&ScopeCandidate::Ip { ip: v6_ex }, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(eval
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://[2606:4700::42]/health".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(matches!(
        eval.evaluate(
            &ScopeCandidate::Url {
                url: "https://[2606:4700:dead::42]/health".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(eval
        .evaluate_ip(v6_ok, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        eval.evaluate_ip(v6_ex, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .find_overlapping_cidr_exclusion("2606:4700:dead::/64".parse().expect("net"))
        .is_some());
    assert!(ast
        .find_overlapping_cidr_exclusion("2606:4700::/32".parse().expect("net"))
        .is_some());
    assert!(ast
        .find_overlapping_cidr_exclusion("2606:4700:beef::/48".parse().expect("net"))
        .is_none());

    let (acc, rej) = lodestone_scope::validate_asn_cidr_expansion(
        &[
            "2606:4700:beef::/48".parse().expect("ok v6"),
            "2606:4700::/40".parse().expect("too wide v6"),
            "fd00::/48".parse().expect("ula v6"),
            "2606:4700:dead::/48".parse().expect("excl v6"),
        ],
        &ast,
        ScopeAction::ActiveSafe,
    );
    assert_eq!(acc.len(), 1);
    assert_eq!(rej.len(), 3);

    // 7. `#273 #6`: WHATWG missing-slash and triple-slash URL bypasses rejected fail-closed.
    for bad in [
        "https:onlypath.example/v2/ok",
        "https:/onlypath.example/v2/ok",
        "https:@onlypath.example/v2/ok",
        "https:///@onlypath.example/v2/ok",
        "https:///onlypath.example/v2/ok",
        "ftp://onlypath.example/v2/ok",
    ] {
        assert!(
            matches!(
                eval.evaluate(
                    &ScopeCandidate::Url {
                        url: bad.to_owned()
                    },
                    ScopeAction::ActiveSafe
                ),
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::MalformedCandidate { .. }
                }
            ),
            "expected MalformedCandidate for `{bad}`"
        );
        let parsed = canonicalize_scope_identifier(bad, None, false, false, true, true, None, None);
        assert!(
            matches!(parsed.kind, AssetKind::UnsupportedManual { .. }),
            "expected UnsupportedManual for `{bad}`, got {:?}",
            parsed.kind
        );
    }
}

#[test]
fn caplock_and_lazarus_exporters_fix_path_restricted_fqdn_ip_exclusion_and_ipv6_brackets() {
    let prog = build_program(
        "hackerone:exporter_hardening",
        Platform::HackerOne,
        vec![
            ("https://onlypath.example/v2", None, false),
            ("203.0.113.10", None, false),
            ("203.0.113.11", None, false),
            ("2606:4700::1", None, false),
            ("AS13335", Some("asn"), false),
            ("203.0.114.0/24", None, false),
            ("repo:github.com/acme/allowed", Some("source_code"), false),
            ("repo:github.com/acme/excluded", Some("source_code"), false),
            ("apex-clean.example", None, false),
        ],
        vec![
            ("https://203.0.113.10/admin", None),
            ("repo:github.com/acme/excluded", Some("source_code")),
        ],
    );

    let cleared = vec![
        "onlypath.example".to_owned(),
        "2606:4700::1".to_owned(),
        "[2606:4700::1]".to_owned(),
        "203.0.113.11".to_owned(),
        "apex-clean.example".to_owned(),
        "".to_owned(),
    ];

    let cap = export_caplock_toml(
        &prog,
        &cleared,
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock");

    // 1. Path-restricted `onlypath.example` MUST NOT be widened to root URL or allow_domains!
    assert!(!cap.allow_domains.iter().any(|d| d == "onlypath.example"));
    assert!(!cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://onlypath.example"));
    // Exact path-restricted URL prefix IS still exported cleanly.
    assert!(cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://onlypath.example/v2"));

    // 2. Path-excluded IP `203.0.113.10` omitted from allow_domains; clean `203.0.113.11` present.
    assert!(!cap.allow_domains.iter().any(|d| d == "203.0.113.10"));
    assert!(cap.allow_domains.iter().any(|d| d == "203.0.113.11"));

    // 3. IPv6 literal in `cleared_fqdns` is properly bracketed in `forward_allowlist`.
    assert!(cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://[2606:4700::1]"));
    assert!(!cap
        .forward_allowlist
        .iter()
        .any(|u| u == "https://2606:4700::1"));
    assert!(cap
        .warnings
        .iter()
        .any(|w| w.contains("AS13335") || w.contains("203.0.114.0/24")));

    // 4. Strict apex isolation = false allows clean apex & cleared FQDN in allow_domains.
    let relaxed = export_caplock_toml(
        &prog,
        &["apex-clean.example".to_owned()],
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions {
            strict_apex_isolation: false,
            ..CaplockExportOptions::default()
        },
    )
    .expect("relaxed caplock");
    assert!(relaxed
        .allow_domains
        .iter()
        .any(|d| d == "apex-clean.example"));

    // 5. L.A.Z.A.R.U.S. export withholds path-excluded IP, emits clean IP/CIDR/repo, warns on ASN.
    let laz = export_lazarus_allow_txt(&prog, None, 1_767_054_000).expect("lazarus");
    let pos_lines: Vec<&str> = laz
        .allow_txt
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .collect();
    assert!(!pos_lines.contains(&"203.0.113.10"));
    assert!(pos_lines.contains(&"203.0.113.11"));
    assert!(pos_lines.contains(&"203.0.114.0/24"));
    assert!(pos_lines.contains(&"repo:github.com/acme/allowed"));
    assert!(!pos_lines.contains(&"repo:github.com/acme/excluded"));
    assert!(laz.allow_txt.contains("!203.0.113.10"));
    assert!(laz.warnings.iter().any(|w| w.contains("AS13335")));
}

#[tokio::test]
async fn chaos_sync_caps_per_program_delta_events_at_10k_with_overflow_summary() {
    let total_subs = MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM + 50;
    let mut txt = String::with_capacity(total_subs * 28);
    for i in 0..total_subs {
        txt.push_str(&format!("sub{i:05}.bigcorp.example\n"));
    }
    let zip_payload = make_zip(&[("bigcorp.txt", txt.as_bytes())]);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let zip_url = format!("http://127.0.0.1:{}/bigcorp.zip", addr.port());
    let zip_bytes_shared = Arc::new(zip_payload);
    let app = Router::new().route(
        "/bigcorp.zip",
        get({
            let data = Arc::clone(&zip_bytes_shared);
            move || {
                let d = Arc::clone(&data);
                async move { ([(header::ETAG, "\"etag-big-1\"")], (*d).clone()) }
            }
        }),
    );
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let conn = ChaosPublicDatasetConnector::with_loopback_test_base(
        &format!("http://127.0.0.1:{}", addr.port()),
        Duration::from_secs(10),
    )
    .expect("chaos connector");

    let prog = build_program(
        "hackerone:bigcorp",
        Platform::HackerOne,
        vec![("*.bigcorp.example", None, false)],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    let mut tracked = BTreeMap::new();
    tracked.insert(prog.program_id.clone(), (&prog, &ast));
    let mut watermarks = BTreeMap::new();

    let entries = vec![ChaosIndexEntry {
        name: "BigCorp".into(),
        program_url: "https://hackerone.com/bigcorp".into(),
        url: zip_url,
        count: total_subs as u64,
        change: total_subs as i64,
        is_new: true,
        platform: "hackerone".into(),
        bounty: true,
        swag: false,
        last_updated: "2026-12-30T12:00:00Z".into(),
    }];

    let (events, stats) = conn
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_054_000,
        )
        .await
        .expect("sync ok");
    srv.abort();

    let sub_events = events
        .iter()
        .filter(|e| e.kind == DeltaEventKind::SubdomainNewlyResolved)
        .count();
    assert_eq!(sub_events, MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM);
    assert_eq!(
        stats.new_subdomains_emitted,
        MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM as u64
    );

    let overflow_ev = events
        .iter()
        .find(|e| e.canonical_key == "hackerone:bigcorp:overflow")
        .expect("overflow summary event emitted");
    let detail: serde_json::Value =
        serde_json::from_str(&overflow_ev.detail_json).expect("valid json");
    assert_eq!(detail["overflow"], true);
    assert_eq!(
        detail["emitted_subdomains"],
        MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM as u64
    );
    assert_eq!(detail["omitted_subdomains"], 50);
    assert_eq!(detail["total_new_subdomains"], total_subs as u64);

    // ALL 10,050 hashes were persisted into the watermark zblob so next sync emits 0 duplicates!
    let wm = watermarks.get("hackerone:bigcorp").expect("watermark");
    let decoded = decode_seen_hashes_zblob(&wm.seen_hashes_zblob).expect("decode");
    assert_eq!(decoded.len(), total_subs);
}

#[tokio::test]
async fn local_fixture_toml_support_and_connector_fallback_schemas_coverage() {
    let tmp = TempDir::new().expect("tempdir");
    let mut state = FeedFetchState::default();

    // 1. Single ProgramRecord TOML fixture.
    let single_rec = build_program(
        "hackerone:toml_single",
        Platform::HackerOne,
        vec![("*.toml-single.example", None, false)],
        vec![],
    );
    let single_toml_path = tmp.path().join("single.toml");
    std::fs::write(
        &single_toml_path,
        toml::to_string_pretty(&single_rec).expect("toml ser"),
    )
    .expect("write single toml");
    let single_res = LocalFixtureConnector::from_file(single_toml_path)
        .fetch_programs(&mut state)
        .await
        .expect("single toml");
    match single_res {
        FeedFetchResult::Updated(recs) => {
            assert_eq!(recs.len(), 1);
            assert_eq!(recs[0].program_id, "hackerone:toml_single");
        }
        FeedFetchResult::NotModified => panic!("expected Updated"),
    }

    // 2. Multi-program `[[programs]]` TOML fixture.
    #[derive(serde::Serialize)]
    struct MultiToml {
        programs: Vec<ProgramRecord>,
    }
    let multi_toml_path = tmp.path().join("multi.toml");
    let rec2 = build_program(
        "bugcrowd:toml_two",
        Platform::Bugcrowd,
        vec![("api.toml-two.example", None, false)],
        vec![],
    );
    std::fs::write(
        &multi_toml_path,
        toml::to_string_pretty(&MultiToml {
            programs: vec![single_rec.clone(), rec2],
        })
        .expect("multi toml ser"),
    )
    .expect("write multi toml");
    let multi_res = LocalFixtureConnector::from_file(multi_toml_path)
        .fetch_programs(&mut state)
        .await
        .expect("multi toml");
    match multi_res {
        FeedFetchResult::Updated(recs) => assert_eq!(recs.len(), 2),
        FeedFetchResult::NotModified => panic!("expected Updated"),
    }

    // 3. Simplified human-friendly TOML fixture (`[[programs]]` bounty-targets-data shape).
    let simple_toml_path = tmp.path().join("simple.toml");
    std::fs::write(
        &simple_toml_path,
        r#"
[[programs]]
platform = "intigriti"
name = "Simple TOML Corp"
handle = "simple-toml"
url = "https://intigriti.com/programs/simple-toml"
offers_bounty = true
safe_harbor = "none"

[programs.targets]
in_scope = ["*.simple-toml.example"]
out_of_scope = ["admin.simple-toml.example"]
"#,
    )
    .expect("write simple toml");
    let simple_res = LocalFixtureConnector::from_file(simple_toml_path)
        .fetch_programs(&mut state)
        .await
        .expect("simple toml");
    match simple_res {
        FeedFetchResult::Updated(recs) => {
            assert_eq!(recs.len(), 1);
            assert_eq!(recs[0].program_id, "intigriti:simple-toml");
            assert_eq!(recs[0].policy.safe_harbor, SafeHarborTier::None);
            assert_eq!(recs[0].includes.len(), 1);
            assert_eq!(recs[0].excludes.len(), 1);
        }
        FeedFetchResult::NotModified => panic!("expected Updated"),
    }

    // 4. Malformed TOML fails closed with ScopeGovError::Parse.
    let bad_toml_path = tmp.path().join("bad.toml");
    std::fs::write(&bad_toml_path, "not = [valid toml").expect("write bad toml");
    assert!(matches!(
        LocalFixtureConnector::from_file(bad_toml_path)
            .fetch_programs(&mut state)
            .await,
        Err(ScopeGovError::Parse(_))
    ));

    // 5. Fallback JSON array in LocalFixtureConnector (bounty-targets-data format).
    let btd_json_path = tmp.path().join("btd.json");
    std::fs::write(
        &btd_json_path,
        serde_json::json!([{
            "platform": "ywh",
            "name": "Local YWH",
            "slug": "local-ywh",
            "offers_bounty": true,
            "targets": { "in_scope": ["api.local-ywh.example"], "out_of_scope": [] }
        }])
        .to_string(),
    )
    .expect("write btd json");
    let btd_res = LocalFixtureConnector::from_file(btd_json_path)
        .fetch_programs(&mut state)
        .await
        .expect("btd json");
    match btd_res {
        FeedFetchResult::Updated(recs) => {
            assert_eq!(recs.len(), 1);
            assert_eq!(recs[0].program_id, "yeswehack:local-ywh");
        }
        FeedFetchResult::NotModified => panic!("expected Updated"),
    }

    // 6. Fallback schemas for Bugcrowd, Immunefi, HackenProof, and DiscloseIo::fetch_programs.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let base = format!("http://127.0.0.1:{}", addr.port());
    let app = Router::new()
        .route(
            "/engagements.json",
            get(|| async {
                serde_json::json!({
                    "engagements": [{
                        "name": "BC Fallback",
                        "brief_url": "https://bugcrowd.com/engagements/bc-fallback",
                        "offers_bounty": true,
                        "safeHarborStatus": "full",
                        "target_groups": [
                            {"in_scope": true, "targets": [{"target": "api.bc-fb.example"}]},
                            {"in_scope": false, "targets": [{"target": "oos.bc-fb.example"}]}
                        ]
                    }, {
                        "name": "BC Empty Brief",
                        "brief_url": "",
                        "licenseKey": "vdp"
                    }]
                })
                .to_string()
            }),
        )
        .route(
            "/immunefi.json",
            get(|| async {
                serde_json::json!([{
                    "slug": "imm-fallback",
                    "name": "Imm Fallback",
                    "maximum_reward": 0,
                    "assets": [
                        {"target": "https://github.com/org/contracts", "type": "smart_contract"},
                        {"target": "https://app.imm-fb.example", "type": "websites"}
                    ]
                }])
                .to_string()
            }),
        )
        .route(
            "/hackenproof.json",
            get(|| async {
                serde_json::json!([{
                    "id": "hp-fallback",
                    "max_bounty": 5000,
                    "scopes": [
                        {"target": "app.hp-fb.example", "out_of_scope": false},
                        {"target": "oos.hp-fb.example", "out_of_scope": true}
                    ]
                }])
                .to_string()
            }),
        )
        .route(
            "/disclose.json",
            get(|| async {
                serde_json::json!([
                    {
                        "program_name": "Disclose Full",
                        "policy_url": "https://example.com/security",
                        "safe_harbor": "full",
                        "offers_bounty": "yes",
                        "preferred_languages": "en, it"
                    },
                    {
                        "program_name": "Disclose None",
                        "safe_harbor": "none",
                        "offers_bounty": "no"
                    }
                ])
                .to_string()
            }),
        );
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let bc = BugcrowdDirectConnector::new(Some(&base), Duration::from_secs(5), true).expect("bc");
    let bc_res = bc.fetch_programs(&mut state).await.expect("bc fetch");
    assert!(matches!(bc_res, FeedFetchResult::Updated(ref v) if v.len() == 2));

    let imm = ImmunefiDirectConnector::new(
        Some(&format!("{base}/immunefi.json")),
        Duration::from_secs(5),
        true,
    )
    .expect("imm");
    let imm_res = imm.fetch_programs(&mut state).await.expect("imm fetch");
    assert!(
        matches!(imm_res, FeedFetchResult::Updated(ref v) if v.len() == 1 && !v[0].offers_bounty)
    );

    let hp = HackenProofDirectConnector::new(
        Some(&format!("{base}/hackenproof.json")),
        Duration::from_secs(5),
        true,
    )
    .expect("hp");
    let hp_res = hp.fetch_programs(&mut state).await.expect("hp fetch");
    assert!(
        matches!(hp_res, FeedFetchResult::Updated(ref v) if v.len() == 1 && v[0].excludes.len() == 1)
    );

    let dio = DiscloseIoConnector::new(
        Some(&format!("{base}/disclose.json")),
        Duration::from_secs(5),
        true,
    )
    .expect("dio");
    let dio_res = dio.fetch_programs(&mut state).await.expect("dio fetch");
    assert!(matches!(dio_res, FeedFetchResult::Updated(ref v) if v.len() == 2));

    srv.abort();
}

#[tokio::test]
async fn unanchored_host_glob_and_chaos_zero_count_and_archive_ratio_coverage() {
    // 1. Unanchored trailing-wildcard host glob (`*.internal.*`) exercises `exclude_host_globs_unanchored`.
    let prog = build_program(
        "hackerone:unanchored_glob",
        Platform::HackerOne,
        vec![("*.example.com", None, true)],
        vec![("*.internal.*", None)],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "app.internal.example.com".into()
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
                url: "https://app.internal.example.com/v1".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast.wildcard_has_overlapping_exclusion("example.com"));
    assert!(ast.wildcard_has_unrepresentable_lazarus_exclusion("example.com"));

    // 2. Chaos `count == 0` and inactive program branches in `sync_tracked_programs`.
    let conn = ChaosPublicDatasetConnector::with_loopback_test_base(
        "http://127.0.0.1:9",
        Duration::from_secs(2),
    )
    .expect("conn");
    let mut inactive_prog = build_program(
        "hackerone:inactive_chaos",
        Platform::HackerOne,
        vec![("*.inactive.example", None, false)],
        vec![],
    );
    inactive_prog.active = false;
    finalize_program_record(&mut inactive_prog).expect("fin");
    let ast_inactive = CompiledScopeAst::from_program(&inactive_prog);

    let mut tracked = BTreeMap::new();
    tracked.insert(prog.program_id.clone(), (&prog, &ast));
    tracked.insert(
        inactive_prog.program_id.clone(),
        (&inactive_prog, &ast_inactive),
    );
    let mut watermarks = BTreeMap::new();
    let entries = vec![
        ChaosIndexEntry {
            name: "Zero".into(),
            program_url: "https://hackerone.com/unanchored_glob".into(),
            url: "http://127.0.0.1:9/zero.zip".into(),
            count: 0,
            change: 0,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            swag: false,
            last_updated: "2026-12-30T12:00:00Z".into(),
        },
        ChaosIndexEntry {
            name: "Inactive".into(),
            program_url: "https://hackerone.com/inactive_chaos".into(),
            url: "http://127.0.0.1:9/inactive.zip".into(),
            count: 5,
            change: 5,
            is_new: true,
            platform: "hackerone".into(),
            bounty: true,
            swag: false,
            last_updated: "2026-12-30T12:00:00Z".into(),
        },
    ];
    let (evs, stats) = conn
        .sync_tracked_programs(
            &entries,
            &tracked,
            &mut watermarks,
            PodProfile::Small2Gb.budget(),
            1_767_054_000,
        )
        .await
        .expect("sync ok");
    assert!(evs.is_empty());
    assert_eq!(stats.programs_skipped_unchanged, 1);

    // 3. Archive-wide compression ratio bomb across multiple members.
    let big_zero_line = format!("{}.example.com\n", "a".repeat(50)).repeat(2500); // ~160 KiB compressible
    let multi_bomb = make_zip(&[
        ("a.txt", big_zero_line.as_bytes()),
        ("b.txt", big_zero_line.as_bytes()),
        ("c.txt", big_zero_line.as_bytes()),
        ("d.txt", big_zero_line.as_bytes()),
    ]);
    let tight_limits = ChaosZipLimits {
        max_compressed_bytes: 1024 * 1024,
        max_entries: 16,
        max_entry_uncompressed_bytes: 512 * 1024,
        max_total_uncompressed_bytes: 2 * 1024 * 1024,
        max_compression_ratio: 10,
    };
    assert!(extract_and_diff_chaos_zip(&multi_bomb, &ast, &[], &tight_limits).is_err());
}

#[test]
fn ast_and_exporters_deep_branch_coverage_for_wave_d1() {
    // 1. `ast.rs`: wildcard-URL path exclusion overlap (`prefix_has_overlapping_path_exclusion`
    //    `L2499-2508` + `export_caplock_toml`), root wildcard-URL exclusion (`find_host_exclusion`),
    //    `evaluate_connect_target` hard-blocked domain (`L2379-2383`), `evaluate_host` IPv6 zone-ID
    //    (`L2696-2700`), `evaluate_url` `Url::parse` err (`L2827-2831`), IPv4/IPv6/domain hard-blocks
    //    (`L2877-2881`), port 0, source-repo hard-blocked/policy-denied/malformed, CNAME chain errors.
    let prog = build_program(
        "hackerone:ast_deep_cov",
        Platform::HackerOne,
        vec![
            ("https://api.wcov.example/v2", None, false),
            ("https://rootonly.wcov.example/", None, false),
            ("https://169.254.169.254/imds", None, false),
            ("*.wcov.example", None, true),
            ("*.rootexcl.example", None, true),
            ("*.localhost", None, true),
            ("10.0.0.1", None, false),
            ("203.0.113.55", None, false),
            ("203.0.113.66", None, false),
            ("203.0.113.77", None, false),
            ("repo:github.com/org/repo1", Some("source_code"), false),
            ("repo:localhost/org/local", Some("source_code"), false),
            ("android:com.acme.mobile", None, false),
            ("ios:com.acme.ios", None, false),
            ("AS64500", Some("asn"), false),
        ],
        vec![
            ("https://*.wcov.example/v2/admin", None),
            ("https://*.rootexcl.example/", None),
            ("https://rootonly.wcov.example/secret", None),
            ("203.0.113.66", None),
            ("https://203.0.113.77/private", None),
            ("https://*.wcov.example:8443/portonly", None),
            ("https://*.wcov.example:0/badport", None),
            ("https://*.bad host/x", None),
            ("Social engineering is out of scope", None),
            ("AS64501", Some("asn")),
            ("android:com.acme.excluded", None),
        ],
    );
    // Add an invalid CIDR include directly to exercise malformed CIDR warning in Lazarus export.
    let mut prog_with_bad_cidr = prog.clone();
    prog_with_bad_cidr.includes.push(lodestone_core::ScopeRule {
        rule_id: "bad_cidr_inc".into(),
        raw_identifier: "not-a-cidr".into(),
        kind: AssetKind::Cidr {
            network: "not-a-cidr".into(),
        },
        canonical: "not-a-cidr".into(),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    });
    // Also add an ApexDomain that is excluded to hit ApexDomain exclusion branch in caplock/lazarus.
    prog_with_bad_cidr.includes.push(lodestone_core::ScopeRule {
        rule_id: "excluded_apex_inc".into(),
        raw_identifier: "sub.rootexcl.example".into(),
        kind: AssetKind::ApexDomain {
            domain: "sub.rootexcl.example".into(),
        },
        canonical: "sub.rootexcl.example".into(),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    });

    // Separate clean AST without unparseable fallback network exclusions so positive paths run.
    let clean_prog = build_program(
        "hackerone:ast_clean_cov",
        Platform::HackerOne,
        vec![
            ("https://api.wcov.example/v2", None, false),
            ("https://rootonly.wcov.example/", None, false),
            ("https://169.254.169.254/imds", None, false),
            ("*.wcov.example", None, true),
            ("*.rootexcl.example", None, true),
            ("*.localhost", None, true),
            ("10.0.0.1", None, false),
            ("203.0.113.55", None, false),
            ("203.0.113.66", None, false),
            ("203.0.113.77", None, false),
            ("repo:github.com/org/repo1", Some("source_code"), false),
            ("android:com.acme.mobile", None, false),
            ("ios:com.acme.ios", None, false),
            ("AS64500", Some("asn"), false),
        ],
        vec![
            ("https://*.wcov.example/v2/admin", None),
            ("https://*.rootexcl.example/", None),
            ("https://rootonly.wcov.example/secret", None),
            ("203.0.113.66", None),
            ("https://203.0.113.77/private", None),
            ("https://*.wcov.example:8443/portonly", None),
            ("Social engineering is out of scope", None),
            ("AS64501", Some("asn")),
            ("android:com.acme.excluded", None),
        ],
    );
    let ast = CompiledScopeAst::from_program(&clean_prog);

    // `prefix_has_overlapping_path_exclusion` hits wildcard-URL trie (`L2499-2508`).
    assert!(ast
        .prefix_has_overlapping_path_exclusion("api.wcov.example", None, "/v2")
        .is_some());
    assert!(ast
        .prefix_has_overlapping_path_exclusion("api.wcov.example", Some(8443), "/portonly")
        .is_some());
    assert!(ast
        .prefix_has_overlapping_path_exclusion("api.wcov.example", Some(443), "/unrelated")
        .is_none());
    assert!(ast
        .prefix_has_overlapping_path_exclusion("bad host", None, "/v2")
        .is_none());

    // `find_host_exclusion` hits root wildcard URL (`https://*.rootexcl.example/`).
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "app.rootexcl.example".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // `evaluate_connect_target` hard-blocked domain (`L2379-2383`), bad domain, port mismatch on IP.
    assert!(matches!(
        ast.evaluate_connect_target("metadata.google.internal", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate_connect_target("localhost", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate_connect_target("not*a*domain", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
    assert!(ast
        .evaluate_connect_target("203.0.113.55", 443, ScopeAction::ActiveSafe)
        .is_allowed());
    assert!(matches!(
        ast.evaluate_connect_target("203.0.113.66", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate_connect_target("203.0.113.77", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // `evaluate_host` IPv6 zone-ID (`L2696-2700`) and hard-blocked hostname & invalid domain.
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "fe80::1%eth0".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Host {
                host: "metadata.google.internal".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));

    // `evaluate_url` malformed `Url::parse` (`L2827-2831`), IPv4/IPv6/domain hard-blocks (`L2877-2881`),
    // port 0, encoded path evasion, backslash, userinfo, and wildcard-URL exclusion.
    for bad_url in [
        "https://[invalid-v6/",
        "https://api.wcov.example:99999/v2",
        "https://api.wcov.example:0/v2",
        "https://user:pass@api.wcov.example/v2",
        "https://api.wcov.example\\evil/v2",
        "https://api.wcov.example/v2%2fadmin",
        "https://api.wcov.example%20/v2",
        "https://api.wcov.example/\x00bad",
    ] {
        assert!(
            matches!(
                ast.evaluate(
                    &ScopeCandidate::Url {
                        url: bad_url.to_owned()
                    },
                    ScopeAction::ActiveSafe
                ),
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::MalformedCandidate { .. }
                }
            ),
            "expected MalformedCandidate for `{bad_url}`"
        );
    }
    for blocked_url in [
        "https://169.254.169.254/latest/meta-data/",
        "https://[::1]/",
        "https://metadata.google.internal/",
    ] {
        assert!(
            matches!(
                ast.evaluate(
                    &ScopeCandidate::Url {
                        url: blocked_url.to_owned()
                    },
                    ScopeAction::ActiveSafe
                ),
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::HardBlockedInfra { .. }
                }
            ),
            "expected HardBlockedInfra for `{blocked_url}`"
        );
    }
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://sub.wcov.example/v2/admin/panel".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));

    // SourceRepo hard-blocked host, malformed repo, and NotInScope.
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:localhost/org/repo".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::HardBlockedInfra { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:bad*host/a/b".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
    assert!(matches!(
        ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/other/repo".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::NotInScope
        }
    ));

    // CNAME chain malformed hop, hard-blocked hop, excluded hop, and clean chain.
    assert!(matches!(
        ast.evaluate_cname_chain(&["bad host".into()], ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::MalformedCandidate { .. }
        }
    ));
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
        ast.evaluate_cname_chain(&["sub.rootexcl.example".into()], ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(ast
        .evaluate_cname_chain(&["edge.wcov.example".into()], ScopeAction::ActiveSafe)
        .is_allowed());

    // ASN, MobileAppId, helper predicates, and canonicalization edge arms.
    assert!(ast.contains_asn(64500));
    assert!(!ast.contains_asn(64501));
    assert!(ast.contains_mobile_app("android", "com.acme.mobile"));
    assert!(ast.contains_mobile_app("ios", "com.acme.ios"));
    assert!(!ast.contains_mobile_app("android", "com.acme.excluded"));
    assert!(!ast.is_host_only_path_restricted("bad host", None));
    assert!(!ast.is_host_only_path_restricted("api.wcov.example", None));
    assert!(ast.wildcard_has_overlapping_exclusion("not*a*domain"));
    assert!(ast.wildcard_has_unrepresentable_lazarus_exclusion("not*a*domain"));
    assert_eq!(ast.program_count(), 1);
    assert!(!ast.allow_loopback_sim());

    // Canonicalize domain IDNA / length / invalid label error arms.
    assert_eq!(
        canonicalize_domain("münchen.de").expect("idna"),
        "xn--mnchen-3ya.de"
    );
    assert!(canonicalize_domain(&format!("{}.example.com", "a".repeat(64))).is_err());
    assert!(canonicalize_domain(&"a.".repeat(130)).is_err());
    assert!(canonicalize_domain(".leading.example.com").is_err());
    assert!(canonicalize_domain("double..dot.example.com").is_err());
    assert!(canonicalize_domain("127.0.0.1").is_err());
    assert!(canonicalize_domain("has\u{00A0}nbsp.example.com").is_err());

    // `parse_asset_kind` edge arms (invalid mobile IDs, invalid ASN, schemeless % host, wildcard URLs).
    for (raw, hint) in [
        ("android:bad/pkg!", None),
        ("ios:bad/pkg!", None),
        ("com.acme.iosapp", Some("ios")),
        ("bad/pkg!", Some("android")),
        ("not_an_asn", Some("asn")),
        ("AS0", None),
        ("bad%host/v1", None),
        ("http://*.clean-wild.example", None),
        ("ftp://*.bad-wild.example", None),
        ("https://*.co.uk", None),
        ("https://*.clean-wild.example/subpath", None),
        ("co.uk", None),
        ("bad\x01ctrl.example", None),
    ] {
        let _ = canonicalize_scope_identifier(raw, hint, false, false, true, true, None, None);
    }

    // 2. `exporters.rs`: cover `L298-301` (caplock IpAddr rejected), `L635-638` (lazarus IpAddr omitted),
    //    `L656-659` (lazarus malformed CIDR), `L701-707` (lazarus root UrlPrefix withheld due to
    //    path-specific exclusion, and UrlPrefix excluded/hard-blocked), plus `extra_allow_domains`.
    let mut clean_for_exp = clean_prog;
    clean_for_exp.includes.push(lodestone_core::ScopeRule {
        rule_id: "bad_cidr_inc".into(),
        raw_identifier: "not-a-cidr".into(),
        kind: AssetKind::Cidr {
            network: "not-a-cidr".into(),
        },
        canonical: "not-a-cidr".into(),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    });
    clean_for_exp.includes.push(lodestone_core::ScopeRule {
        rule_id: "excluded_apex_inc".into(),
        raw_identifier: "sub.rootexcl.example".into(),
        kind: AssetKind::ApexDomain {
            domain: "sub.rootexcl.example".into(),
        },
        canonical: "sub.rootexcl.example".into(),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    });
    clean_for_exp.includes.push(lodestone_core::ScopeRule {
        rule_id: "hardblocked_wild_inc".into(),
        raw_identifier: "*.localhost".into(),
        kind: AssetKind::WildcardDomain {
            base_domain: "localhost".into(),
            include_apex: false,
        },
        canonical: "*.localhost".into(),
        is_exclusion: false,
        eligible_for_bounty: true,
        eligible_for_submission: true,
        max_severity: None,
        instruction: None,
    });

    let cap_opts = CaplockExportOptions {
        extra_allow_domains: vec!["127.0.0.1".into(), "bad/domain".into()],
        ..CaplockExportOptions::default()
    };
    let cap_art = export_caplock_toml(
        &clean_for_exp,
        &["api.wcov.example".into(), "sub.rootexcl.example".into()],
        PodProfile::Standard4Gb.budget(),
        &cap_opts,
    )
    .expect("caplock deep");
    assert!(cap_art.allow_domains.iter().any(|d| d == "127.0.0.1"));
    assert!(!cap_art.allow_domains.iter().any(|d| d == "10.0.0.1"));
    assert!(!cap_art.allow_domains.iter().any(|d| d == "203.0.113.66"));
    assert!(!cap_art.allow_domains.iter().any(|d| d == "203.0.113.77"));
    assert!(cap_art.allow_domains.iter().any(|d| d == "203.0.113.55"));
    assert!(cap_art
        .warnings
        .iter()
        .any(|w| w.contains("overlapping path exclusion")));
    assert!(cap_art
        .warnings
        .iter()
        .any(|w| w.contains("rejected from caplock allow_domains")));
    assert!(cap_art
        .warnings
        .iter()
        .any(|w| w.contains("rejected from caplock forward_allowlist")));

    let laz_art = export_lazarus_allow_txt(&clean_for_exp, None, 1_767_054_000).expect("laz deep");
    assert!(laz_art
        .warnings
        .iter()
        .any(|w| w.contains("malformed CIDR")));
    assert!(laz_art
        .warnings
        .iter()
        .any(|w| w.contains("omitted from L.A.Z.A.R.U.S. allow.txt (hard-blocked or excluded)")));
    assert!(laz_art
        .warnings
        .iter()
        .any(|w| w.contains("withheld from L.A.Z.A.R.U.S. allow.txt (path-specific exclusion")));
    assert!(laz_art
        .warnings
        .iter()
        .any(|w| w.contains("omitted from L.A.Z.A.R.U.S. allow.txt (excluded or hard-blocked)")));

    // Also verify unparseable fallback network exclusion program fails closed in AST & exporters.
    let bad_ast = CompiledScopeAst::from_program(&prog_with_bad_cidr);
    assert!(bad_ast.has_unparseable_network_exclusion());
    assert!(!bad_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "clean.wcov.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // 3. Additional AST & Chaos edge-branch sweep (root/path IP UrlPrefix CONNECT, PassiveOnly/ManualOnly
    //    PolicyDisallowed on IP/Repo/CONNECT, schemeless UrlPrefix, UTF-8 percent-path, loopback CIDR).
    let mut passive_prog = build_program(
        "hackerone:passive_edge",
        Platform::HackerOne,
        vec![
            ("203.0.113.91", None, false),
            ("https://203.0.113.92/", None, false),
            ("https://203.0.113.93/only", None, false),
            ("https://rootport.edge.example:8443/", None, false),
            ("schemeless.edge.example/v1", None, false),
            ("repo:github.com/org/manualonly", Some("source_code"), false),
            ("passive-host.edge.example", None, false),
        ],
        vec![],
    );
    passive_prog.policy.automation_mode = AutomationPolicy::ManualOnly;
    finalize_program_record(&mut passive_prog).expect("fin passive");
    let passive_ast = CompiledScopeAst::from_program(&passive_prog);
    assert!(matches!(
        passive_ast.evaluate_connect_target(
            "passive-host.edge.example",
            443,
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        passive_ast.evaluate_connect_target("203.0.113.92", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        passive_ast.evaluate_connect_target("203.0.113.93", 443, ScopeAction::ActiveSafe),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        passive_ast.evaluate(
            &ScopeCandidate::Ip {
                ip: "203.0.113.91".parse().expect("ip")
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(matches!(
        passive_ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/org/manualonly".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::PolicyDisallowed { .. }
        }
    ));
    assert!(passive_ast
        .evaluate_connect_target("203.0.113.92", 443, ScopeAction::Passive)
        .is_allowed());
    assert!(passive_ast
        .evaluate_connect_target("rootport.edge.example", 8443, ScopeAction::Passive)
        .is_allowed());
    assert!(!passive_ast
        .evaluate_connect_target("rootport.edge.example", 443, ScopeAction::Passive)
        .is_allowed());
    assert!(passive_ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "http://schemeless.edge.example/v1/ok".into()
            },
            ScopeAction::Passive
        )
        .is_allowed());

    // Percent-decoded non-ASCII UTF-8 & invalid hex segment + strict IDNA error/punycode + loopback CIDR sim.
    assert_eq!(normalize_url_path("/café/%20/%zz/%61/.."), "/café/ /%zz");
    assert!(canonicalize_domain("_dmarc.example.com").is_err());
    assert_eq!(
        canonicalize_domain("xn--mnchen-3ya.de").expect("punycode"),
        "xn--mnchen-3ya.de"
    );
    assert!(cidr_overlaps_hard_blocked("127.0.0.0/8".parse().expect("v4"), true).is_none());
    assert_eq!(
        cidr_overlaps_hard_blocked("::1/128".parse().expect("v6"), true),
        Some("ipv4_compatible_v6")
    );
    assert_eq!(
        cidr_overlaps_hard_blocked("127.0.0.0/8".parse().expect("v4"), false),
        Some("loopback_v4")
    );
    assert_eq!(
        cidr_overlaps_hard_blocked("::1/128".parse().expect("v6"), false),
        Some("loopback_v6")
    );

    // Chaos ZIP dir entry, corrupt ZIP, and compressed-size cap error paths.
    let mut dir_zip_cur = Cursor::new(Vec::new());
    {
        let mut w = ZipWriter::new(&mut dir_zip_cur);
        w.add_directory("subdir/", SimpleFileOptions::default())
            .expect("dir");
        w.finish().expect("fin");
    }
    assert!(extract_and_diff_chaos_zip(
        dir_zip_cur.get_ref(),
        &ast,
        &[],
        &ChaosZipLimits::default()
    )
    .is_err());
    assert!(
        extract_and_diff_chaos_zip(b"not-a-zip", &ast, &[], &ChaosZipLimits::default()).is_err()
    );
    let tiny_limits = ChaosZipLimits {
        max_compressed_bytes: 4,
        ..ChaosZipLimits::default()
    };
    assert!(extract_and_diff_chaos_zip(dir_zip_cur.get_ref(), &ast, &[], &tiny_limits).is_err());
}

#[test]
fn v02_git_forge_org_exclusions_and_shared_exclusions_prevent_poisoning() {
    // 1. 2-segment GitHub/GitLab/Bitbucket organization URLs parse as SourceRepo (repo="*")
    //    and NEVER poison network evaluation as UnparseableNetwork (`#383 #1`).
    assert_eq!(
        canonicalize_source_repo_org("github.com/sendgrid").expect("gh org"),
        ("github.com".into(), "sendgrid".into())
    );
    assert_eq!(
        canonicalize_source_repo_org("https://github.com/supabase-community/").expect("gh url"),
        ("github.com".into(), "supabase-community".into())
    );
    assert_eq!(
        canonicalize_source_repo_org("https://gitlab.com/acme-group").expect("gl org"),
        ("gitlab.com".into(), "acme-group".into())
    );
    assert_eq!(
        canonicalize_source_repo_org("bitbucket.org/team-x").expect("bb org"),
        ("bitbucket.org".into(), "team-x".into())
    );
    assert!(canonicalize_source_repo_org("https://example.com/onlyorg").is_err());
    assert!(canonicalize_source_repo_org("github.com/org/repo").is_err());

    let twilio = build_program(
        "hackerone:twilio",
        Platform::HackerOne,
        vec![
            ("*.twilio.com", None, true),
            (
                "repo:github.com/twilio/twilio-node",
                Some("SOURCE_CODE"),
                false,
            ),
            (
                "repo:github.com/sendgrid/sendgrid-go",
                Some("SOURCE_CODE"),
                false,
            ),
            ("https://github.com/facebook", None, false),
        ],
        vec![
            ("github.com/sendgrid", Some("SOURCE_CODE")),
            (
                "https://github.com/supabase-community/",
                Some("SOURCE_CODE"),
            ),
            ("gitlab.com/excluded-org", Some("SOURCE_CODE")),
            ("bitbucket.org/excluded-bb", None),
        ],
    );
    assert!(matches!(
        twilio.excludes[0].kind,
        AssetKind::SourceRepo { ref repo, .. } if repo == "*"
    ));
    let twilio_ast = CompiledScopeAst::from_program(&twilio);
    assert!(
        !twilio_ast.has_unparseable_network_exclusion(),
        "github.com/sendgrid org exclusion must not poison twilio AST"
    );
    assert!(twilio_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "api.twilio.com".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(twilio_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "twilio.com".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    // https://github.com/facebook must NEVER be allowed as an active web target!
    assert!(!twilio_ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://github.com/facebook".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    // Org exclusion `github.com/sendgrid` excludes repos inside `sendgrid` while keeping `twilio`.
    assert!(matches!(
        twilio_ast.evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/sendgrid/sendgrid-go".into()
            },
            ScopeAction::WhiteboxRepo
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(twilio_ast
        .evaluate(
            &ScopeCandidate::SourceRepo {
                repo: "repo:github.com/twilio/twilio-node".into()
            },
            ScopeAction::WhiteboxRepo
        )
        .is_allowed());

    // Caplock & L.A.Z.A.R.U.S. exports succeed for twilio (no unparseable exclusion withholding).
    let cap = export_caplock_toml(
        &twilio,
        &["api.twilio.com".into()],
        PodProfile::Standard4Gb.budget(),
        &CaplockExportOptions::default(),
    )
    .expect("caplock export");
    assert!(
        !cap.allow_domains.is_empty() || !cap.forward_allowlist.is_empty(),
        "twilio caplock export must retain positive scope"
    );

    // 2. Legacy persisted UnsupportedManual `github.com/sendgrid` exclusion also never poisons AST.
    let mut legacy = build_program(
        "hackerone:legacy-twilio",
        Platform::HackerOne,
        vec![("api.legacy.example", None, false)],
        vec![],
    );
    legacy.excludes.push(lodestone_core::ScopeRule {
        rule_id: "legacy_gh_org".into(),
        raw_identifier: "github.com/sendgrid".into(),
        kind: AssetKind::UnsupportedManual {
            raw_type: "source_code".into(),
        },
        canonical: "unsupported:github.com/sendgrid".into(),
        is_exclusion: true,
        eligible_for_bounty: false,
        eligible_for_submission: false,
        max_severity: None,
        instruction: None,
    });
    let legacy_ast = CompiledScopeAst::from_program(&legacy);
    assert!(!legacy_ast.has_unparseable_network_exclusion());
    assert!(legacy_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "api.legacy.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    // 3. `is_concrete_network_exclusion` strictly classifies concrete network vs non-network/unparseable.
    let concrete_cases = [
        canonicalize_scope_identifier(
            "bad.example.com",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "*.bad.example.com",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "https://bad.example.com/admin",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier("203.0.113.5", None, true, false, false, false, None, None),
        canonicalize_scope_identifier(
            "203.0.113.0/24",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "*.amazonaws.com",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "https://*.bad.example.com/secret",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "staging-*.bad.example.com",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
    ];
    for rule in &concrete_cases {
        assert!(
            is_concrete_network_exclusion(rule),
            "expected concrete network exclusion for `{}` ({:?})",
            rule.raw_identifier,
            rule.kind
        );
    }
    let non_concrete_cases = [
        canonicalize_scope_identifier("ok.example.com", None, false, false, true, true, None, None),
        canonicalize_scope_identifier(
            "github.com/sendgrid",
            Some("SOURCE_CODE"),
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "repo:github.com/acme/repo",
            Some("SOURCE_CODE"),
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "android:com.acme.app",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier("AS13335", None, true, false, false, false, None, None),
        canonicalize_scope_identifier(
            "weird[[[broken.example",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
        canonicalize_scope_identifier(
            "Social engineering",
            None,
            true,
            false,
            false,
            false,
            None,
            None,
        ),
    ];
    for rule in &non_concrete_cases {
        assert!(
            !is_concrete_network_exclusion(rule),
            "expected NON-concrete exclusion for `{}` ({:?})",
            rule.raw_identifier,
            rule.kind
        );
    }

    // 4. SharedExclusions + `from_program_with_shared_exclusions` enforces cross-program concrete
    //    network exclusions WITHOUT poisoning unrelated programs with unparseable exclusions.
    let poisoned_prog = build_program(
        "hackerone:poisoned",
        Platform::HackerOne,
        vec![("app.poisoned.example", None, false)],
        vec![
            ("weird[[[broken.example", None),
            ("secret.clean.example", None),
            ("*.blocked.clean.example", None),
            ("https://app.clean.example/admin", None),
            ("staging-*.clean.example", None),
            ("203.0.113.55", None),
            ("github.com/sendgrid", Some("SOURCE_CODE")),
        ],
    );
    let clean_prog = build_program(
        "hackerone:clean",
        Platform::HackerOne,
        vec![
            ("*.clean.example", None, true),
            ("203.0.113.0/24", None, false),
        ],
        vec![],
    );
    let shared = SharedExclusions::from_programs(&[poisoned_prog, clean_prog.clone()]);
    assert_eq!(shared.rule_count(), 5);

    let clean_ast = CompiledScopeAst::from_program_with_shared_exclusions(&clean_prog, shared);
    assert!(!clean_ast.has_unparseable_network_exclusion());
    assert!(clean_ast
        .evaluate(
            &ScopeCandidate::Host {
                host: "api.clean.example".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(clean_ast
        .evaluate(
            &ScopeCandidate::Url {
                url: "https://app.clean.example/public".into()
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());
    assert!(clean_ast
        .evaluate(
            &ScopeCandidate::Ip {
                ip: "203.0.113.10".parse().expect("ip")
            },
            ScopeAction::ActiveSafe
        )
        .is_allowed());

    for denied_host in [
        "secret.clean.example",
        "sub.blocked.clean.example",
        "staging-42.clean.example",
    ] {
        assert!(
            matches!(
                clean_ast.evaluate(
                    &ScopeCandidate::Host {
                        host: denied_host.into()
                    },
                    ScopeAction::ActiveSafe
                ),
                ScopeDecision::Deny {
                    reason: ScopeDenyReason::ExplicitlyExcluded { .. }
                }
            ),
            "shared exclusion must block `{denied_host}`"
        );
    }
    assert!(matches!(
        clean_ast.evaluate(
            &ScopeCandidate::Url {
                url: "https://app.clean.example/ADMIN/panel".into()
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(matches!(
        clean_ast.evaluate(
            &ScopeCandidate::Ip {
                ip: "203.0.113.55".parse().expect("ip")
            },
            ScopeAction::ActiveSafe
        ),
        ScopeDecision::Deny {
            reason: ScopeDenyReason::ExplicitlyExcluded { .. }
        }
    ));
    assert!(clean_ast.wildcard_has_overlapping_exclusion("clean.example"));

    // Scale check: compiling 500 programs against 1,000 shared exclusions stays O(total_rules) & fast.
    let global_rules: Vec<lodestone_core::ScopeRule> = (0..1_000)
        .map(|i| {
            canonicalize_scope_identifier(
                &format!("excl-{i}.global.example"),
                None,
                true,
                false,
                false,
                false,
                None,
                None,
            )
        })
        .collect();
    let t0 = Instant::now();
    let shared_large = SharedExclusions::from_rules(&global_rules);
    assert_eq!(shared_large.rule_count(), 1_000);
    let asts: Vec<CompiledScopeAst> = (0..500)
        .map(|i| {
            let p = build_program(
                &format!("hackerone:scale-{i}"),
                Platform::HackerOne,
                vec![(&format!("*.prog-{i}.example"), None, true)],
                vec![],
            );
            CompiledScopeAst::from_program_with_shared_exclusions(&p, Arc::clone(&shared_large))
        })
        .collect();
    assert_eq!(asts.len(), 500);
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "500 programs with 1,000 shared exclusions took {:?}",
        t0.elapsed()
    );
}

#[test]
fn v02_third_party_app_stores_and_block_explorers_never_url_prefix() {
    let play_1 = canonicalize_scope_identifier(
        "https://play.google.com/store/apps/details?id=com.bitoasis&hl=en",
        Some("GOOGLE_PLAY_APP_ID"),
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert_eq!(
        play_1.kind,
        AssetKind::MobileAppId {
            store: "android".into(),
            app_id: "com.bitoasis".into(),
        }
    );
    assert_eq!(play_1.canonical, "android:com.bitoasis");

    let play_schemeless = canonicalize_scope_identifier(
        "play.google.com/store/apps/details?id=br.com.xp.carteira",
        None,
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert_eq!(
        play_schemeless.kind,
        AssetKind::MobileAppId {
            store: "android".into(),
            app_id: "br.com.xp.carteira".into(),
        }
    );

    let play_dev = canonicalize_scope_identifier(
        "https://play.google.com/store/apps/developer?id=AcmeCorp",
        None,
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert!(matches!(play_dev.kind, AssetKind::UnsupportedManual { .. }));

    let apple_1 = canonicalize_scope_identifier(
        "https://apps.apple.com/br/app/clear/id6447694643",
        Some("APPLE_STORE_APP_ID"),
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert_eq!(
        apple_1.kind,
        AssetKind::MobileAppId {
            store: "ios".into(),
            app_id: "id6447694643".into(),
        }
    );
    assert_eq!(apple_1.canonical, "ios:id6447694643");

    let itunes_1 = canonicalize_scope_identifier(
        "https://itunes.apple.com/us/app/my-app/id987654321?mt=8",
        None,
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert_eq!(
        itunes_1.kind,
        AssetKind::MobileAppId {
            store: "ios".into(),
            app_id: "id987654321".into(),
        }
    );

    let apple_dev = canonicalize_scope_identifier(
        "https://apps.apple.com/us/developer/acme/id123456",
        None,
        false,
        false,
        true,
        true,
        None,
        None,
    );
    assert!(matches!(
        apple_dev.kind,
        AssetKind::UnsupportedManual { .. }
    ));

    let explorer_urls = [
        "https://etherscan.io/address/0x1be98ff2d1fb66abcb9809c6dc90dede1f97eec8",
        "https://bscscan.com/address/0x1234",
        "https://polygonscan.com/token/0x1234",
        "https://arbiscan.io/address/0x1234",
        "https://basescan.org/address/0xf469eC9dEBf7F0adEBA4d1Db2FF5c70707bEeB30",
        "https://optimistic.etherscan.io/address/0x1234",
        "https://snowtrace.io/address/0x1234",
        "https://solscan.io/account/B2RFzpckwjtHXHMrPMKarg6Cj6xkSdT6mru4gJiJE87L",
        "https://ftmscan.com/address/0x1234",
        "https://celoscan.io/address/0x1234",
        "https://gnosisscan.io/address/0x1234",
        "etherscan.io/address/0x1234",
    ];
    for url in explorer_urls {
        let rule = canonicalize_scope_identifier(url, None, false, false, true, true, None, None);
        assert!(
            matches!(rule.kind, AssetKind::UnsupportedManual { .. }),
            "block explorer `{url}` must be UnsupportedManual, got {:?}",
            rule.kind
        );
    }

    // None of these third-party store or block-explorer URLs may be allowed as active web URLs!
    let prog = build_program(
        "hackerone:third-party",
        Platform::HackerOne,
        vec![
            (
                "https://play.google.com/store/apps/details?id=com.bitoasis&hl=en",
                None,
                false,
            ),
            (
                "https://apps.apple.com/br/app/clear/id6447694643",
                None,
                false,
            ),
            (
                "https://etherscan.io/address/0x1be98ff2d1fb66abcb9809c6dc90dede1f97eec8",
                None,
                false,
            ),
            (
                "https://optimistic.etherscan.io/address/0x1234",
                None,
                false,
            ),
        ],
        vec![],
    );
    let ast = CompiledScopeAst::from_program(&prog);
    for forbidden_web in [
        "https://play.google.com/store/apps/details",
        "https://play.google.com/store/apps/details?id=com.bitoasis",
        "https://apps.apple.com/br/app/clear/id6447694643",
        "https://etherscan.io/address/0x1be98ff2d1fb66abcb9809c6dc90dede1f97eec8",
        "https://optimistic.etherscan.io/address/0x1234",
    ] {
        assert!(
            !ast.evaluate(
                &ScopeCandidate::Url {
                    url: forbidden_web.into()
                },
                ScopeAction::ActiveSafe
            )
            .is_allowed(),
            "third-party URL `{forbidden_web}` must NEVER be authorized as active web target"
        );
    }
    assert!(ast.contains_mobile_app("android", "com.bitoasis"));
    assert!(ast.contains_mobile_app("ios", "id6447694643"));
}

#[test]
fn v02_connectors_bounty_targets_schema_parity_intigriti_slugs_and_sla() {
    // 1. HackerOne live schema: plural `offers_bounties` + SLA metrics into ProgramPolicy (`#383 #2`, `#9`).
    let h1_json = serde_json::json!([
        {
            "name": "Omarchy",
            "handle": "omarchy",
            "url": "https://hackerone.com/omarchy",
            "offers_bounties": true,
            "managed_program": false,
            "submission_state": "open",
            "average_time_to_first_program_response": 54.0,
            "average_time_to_bounty_awarded": 120.5,
            "response_efficiency_percentage": 83,
            "targets": {
                "in_scope": [{"asset_identifier": "app.omarchy.example", "asset_type": "URL"}],
                "out_of_scope": [{"asset_identifier": "github.com/sendgrid", "asset_type": "SOURCE_CODE"}]
            }
        },
        {
            "name": "H1 VDP",
            "handle": "h1-vdp",
            "url": "https://hackerone.com/h1-vdp",
            "offers_bounties": false,
            "submission_state": "open",
            "targets": {"in_scope": [], "out_of_scope": []}
        }
    ]);
    let h1_recs = parse_bounty_targets_platform_json(
        Platform::HackerOne,
        h1_json.to_string().as_bytes(),
        1_767_000_000,
    )
    .expect("parse h1");
    assert_eq!(h1_recs.len(), 2);
    assert!(h1_recs[0].offers_bounty);
    assert_eq!(
        h1_recs[0].policy.average_time_to_first_response_hours,
        Some(54.0)
    );
    assert_eq!(h1_recs[0].policy.average_time_to_bounty_hours, Some(120.5));
    assert_eq!(h1_recs[0].policy.response_efficiency_percentage, Some(83.0));
    assert!(!h1_recs[1].offers_bounty);
    assert_eq!(h1_recs[1].policy.average_time_to_first_response_hours, None);

    // 2. Intigriti live schema: nested `max_bounty`/`min_bounty` objects + `company_handle` slugging (`#383 #2`, `#3`).
    let ig_json = serde_json::json!([
        {
            "name": "1Password Bug Bounty Program",
            "company_handle": "onepassword",
            "handle": "1passwordbugbountyprogram",
            "url": "https://www.intigriti.com/programs/onepassword/1passwordbugbountyprogram/detail",
            "status": "open",
            "min_bounty": {"value": 50, "currency": "USD"},
            "max_bounty": {"value": 30000, "currency": "USD"},
            "targets": {"in_scope": [], "out_of_scope": []}
        },
        {
            "name": "Posten Bring Responsible Disclosure",
            "company_handle": "postenbringas",
            "handle": "vdp",
            "url": "https://www.intigriti.com/programs/postenbringas/vdp/detail",
            "status": "open",
            "min_bounty": {"value": 0, "currency": "EUR"},
            "max_bounty": {"value": 0, "currency": "EUR"},
            "targets": {"in_scope": [], "out_of_scope": []}
        },
        {
            "name": "Showpad VDP",
            "company_handle": "showpad",
            "handle": "vdp",
            "url": "https://www.intigriti.com/programs/showpad/vdp/detail",
            "status": "open",
            "max_bounty": {"value": 0, "currency": "USD"},
            "targets": {"in_scope": [], "out_of_scope": []}
        },
        {
            "name": "Aikido",
            "company_handle": "aikido",
            "handle": "aikido",
            "status": "open",
            "max_bounty": {"value": 5000.5, "currency": "EUR"},
            "targets": {"in_scope": [], "out_of_scope": []}
        }
    ]);
    let ig_recs = parse_bounty_targets_platform_json(
        Platform::Intigriti,
        ig_json.to_string().as_bytes(),
        1_767_000_000,
    )
    .expect("parse intigriti");
    assert_eq!(ig_recs.len(), 4);
    assert_eq!(
        ig_recs[0].program_id,
        "intigriti:onepassword-1passwordbugbountyprogram"
    );
    assert!(ig_recs[0].offers_bounty);
    assert_eq!(ig_recs[0].payout_table.critical, Some((15_000, 30_000)));
    assert_eq!(ig_recs[0].payout_table.low, Some((50, 3_000)));
    // Zero collision between postenbringas/vdp and showpad/vdp!
    assert_eq!(ig_recs[1].program_id, "intigriti:postenbringas-vdp");
    assert!(!ig_recs[1].offers_bounty);
    assert_eq!(ig_recs[2].program_id, "intigriti:showpad-vdp");
    assert!(!ig_recs[2].offers_bounty);
    assert_eq!(ig_recs[3].program_id, "intigriti:aikido");
    assert!(ig_recs[3].offers_bounty);
    assert_eq!(ig_recs[3].payout_table.critical, Some((2_500, 5_000)));

    // 3. Bugcrowd `managed_by_bugcrowd` & YesWeHack `disabled` (`#383 #9`).
    let bc_json = serde_json::json!([{
        "name": "CoinDesk Data",
        "url": "https://bugcrowd.com/engagements/ccdata",
        "managed_by_bugcrowd": true,
        "safe_harbor": "full",
        "max_payout": 7500,
        "targets": {"in_scope": [], "out_of_scope": []}
    }]);
    let bc_recs = parse_bounty_targets_platform_json(
        Platform::Bugcrowd,
        bc_json.to_string().as_bytes(),
        1_767_000_000,
    )
    .expect("parse bc");
    assert!(bc_recs[0].managed);
    assert!(bc_recs[0].offers_bounty);

    let ywh_json = serde_json::json!([
        {"id": "enabled-ywh", "name": "Enabled", "disabled": false, "max_bounty": 2000, "targets": {"in_scope": [], "out_of_scope": []}},
        {"id": "disabled-ywh", "name": "Disabled", "disabled": true, "max_bounty": 2000, "targets": {"in_scope": [], "out_of_scope": []}}
    ]);
    let ywh_recs = parse_bounty_targets_platform_json(
        Platform::YesWeHack,
        ywh_json.to_string().as_bytes(),
        1_767_000_000,
    )
    .expect("parse ywh");
    assert!(ywh_recs[0].active);
    assert!(!ywh_recs[1].active);

    // 4. DEFAULT_FEED_USER_AGENT dynamically tracks CARGO_PKG_VERSION (`#381`).
    assert_eq!(
        lodestone_scope::connectors::DEFAULT_FEED_USER_AGENT,
        format!(
            "lodestone-scope/{} (+https://github.com/xonoxitron/lodestone)",
            env!("CARGO_PKG_VERSION")
        )
    );
}

#[tokio::test]
async fn v02_chaos_zip_url_validation_retained_count_and_bounded_concurrent_sync() {
    // 1. Live Chaos filenames with `&`, `!`, `(`, `)`, non-ASCII UTF-8, and `..zip` pass validation (`#383 #11`).
    for ok_url in [
        "https://chaos-data.projectdiscovery.io/abercrombie_&_fitch_management_co..zip",
        "https://chaos-data.projectdiscovery.io/at&t.zip",
        "https://chaos-data.projectdiscovery.io/h&m_group.zip",
        "https://chaos-data.projectdiscovery.io/engel_&_völkers.zip",
        "https://chaos-data.projectdiscovery.io/mon_espace_santé.zip",
        "https://chaos-data.projectdiscovery.io/walla!_communication.zip",
        "https://chaos-data.projectdiscovery.io/u.s._dept_of_health_&_human_services_(hhs).zip",
    ] {
        assert!(
            validate_chaos_zip_url(ok_url).is_ok(),
            "expected valid live Chaos URL `{ok_url}`"
        );
    }
    for bad_url in [
        "https://chaos-data.projectdiscovery.io/../secret.zip",
        "https://chaos-data.projectdiscovery.io/sub/foo.zip",
        "https://chaos-data.projectdiscovery.io/foo\\bar.zip",
        "https://chaos-data.projectdiscovery.io/..zip",
        "https://chaos-data.projectdiscovery.io/.hidden.zip",
        "https://chaos-data.projectdiscovery.io/.zip",
        "https://chaos-data.projectdiscovery.io/foo%2fbar.zip",
        "https://chaos-data.projectdiscovery.io/foo?a=1.zip",
        "https://chaos-data.projectdiscovery.io/foo#bar.zip",
        "https://chaos-data.projectdiscovery.io/foo bar.zip",
        "https://chaos-data.projectdiscovery.io/foo\nbar.zip",
        "http://chaos-data.projectdiscovery.io/at&t.zip",
        "https://evil.example/at&t.zip",
    ] {
        assert!(
            validate_chaos_zip_url(bad_url).is_err(),
            "expected rejected Chaos URL `{bad_url}`"
        );
    }

    // Intigriti Chaos program_id aligns with `company-handle`!
    let ig_entry = ChaosIndexEntry {
        name: "Tweakers".into(),
        program_url: "https://app.intigriti.com/programs/dpgm/tweakers/detail".into(),
        url: "https://chaos-data.projectdiscovery.io/tweakers.zip".into(),
        count: 10,
        change: 1,
        is_new: false,
        platform: "intigriti".into(),
        bounty: true,
        last_updated: "2026-01-01T00:00:00Z".into(),
        swag: false,
    };
    assert_eq!(
        canonical_chaos_program_id(&ig_entry),
        "intigriti:dpgm-tweakers"
    );

    // 2. Live loopback concurrent sync verifying retained `last_count`, `max_archives`, `program_filter`.
    let make_zip = |lines: &[&str]| -> Vec<u8> {
        let mut cur = Cursor::new(Vec::new());
        {
            let mut w = ZipWriter::new(&mut cur);
            w.start_file(
                "subs.txt",
                SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
            )
            .expect("start");
            let body = lines.join("\n");
            w.write_all(body.as_bytes()).expect("write");
            w.finish().expect("fin");
        }
        cur.into_inner()
    };

    let zip_alpha = make_zip(&[
        "a1.alpha.example",
        "a2.alpha.example",
        "oos.other.example",
        "u003ebad.alpha.example",
    ]);
    let zip_beta = make_zip(&["b1.beta.example", "b2.beta.example", "b3.beta.example"]);
    let zip_gamma = make_zip(&["g1.gamma.example"]);

    let app = Router::new()
        .route(
            "/alpha.zip",
            get({
                let z = zip_alpha.clone();
                move || {
                    let z = z.clone();
                    async move { (StatusCode::OK, z) }
                }
            }),
        )
        .route(
            "/beta.zip",
            get({
                let z = zip_beta.clone();
                move || {
                    let z = z.clone();
                    async move { (StatusCode::OK, z) }
                }
            }),
        )
        .route(
            "/gamma.zip",
            get({
                let z = zip_gamma.clone();
                move || {
                    let z = z.clone();
                    async move { (StatusCode::OK, z) }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let base = format!("http://{addr}");

    let prog_a = build_program(
        "hackerone:alpha",
        Platform::HackerOne,
        vec![("*.alpha.example", None, true)],
        vec![],
    );
    let prog_b = build_program(
        "hackerone:beta",
        Platform::HackerOne,
        vec![("*.beta.example", None, true)],
        vec![],
    );
    let prog_g = build_program(
        "hackerone:gamma",
        Platform::HackerOne,
        vec![("*.gamma.example", None, true)],
        vec![],
    );
    let ast_a = CompiledScopeAst::from_program(&prog_a);
    let ast_b = CompiledScopeAst::from_program(&prog_b);
    let ast_g = CompiledScopeAst::from_program(&prog_g);

    let mut tracked: BTreeMap<String, (&ProgramRecord, &CompiledScopeAst)> = BTreeMap::new();
    tracked.insert(prog_a.program_id.clone(), (&prog_a, &ast_a));
    tracked.insert(prog_b.program_id.clone(), (&prog_b, &ast_b));
    tracked.insert(prog_g.program_id.clone(), (&prog_g, &ast_g));

    let entries = vec![
        ChaosIndexEntry {
            name: "Alpha".into(),
            program_url: "https://hackerone.com/alpha".into(),
            url: format!("{base}/alpha.zip"),
            count: 999, // Upstream raw count deliberately far larger than 2 in-scope hashes!
            change: 2,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-06-01T00:00:00Z".into(),
            swag: false,
        },
        ChaosIndexEntry {
            name: "Beta".into(),
            program_url: "https://hackerone.com/beta".into(),
            url: format!("{base}/beta.zip"),
            count: 500,
            change: 3,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-06-01T00:00:00Z".into(),
            swag: false,
        },
        ChaosIndexEntry {
            name: "Gamma".into(),
            program_url: "https://hackerone.com/gamma".into(),
            url: format!("{base}/gamma.zip"),
            count: 100,
            change: 1,
            is_new: false,
            platform: "hackerone".into(),
            bounty: true,
            last_updated: "2026-06-01T00:00:00Z".into(),
            swag: false,
        },
    ];

    let connector =
        ChaosPublicDatasetConnector::with_loopback_test_base(&base, Duration::from_secs(5))
            .expect("connector");

    // A. `program_filter` matches only `beta` and stores retained hash count `3` (NOT `500`!).
    let mut wm_filtered: BTreeMap<String, ChaosProgramWatermark> = BTreeMap::new();
    let (_, stats_f) = connector
        .sync_tracked_programs_with_config(
            &entries,
            &tracked,
            &mut wm_filtered,
            PodProfile::Standard4Gb.budget(),
            1_767_000_000,
            &ChaosSyncConfig {
                max_archives: None,
                program_filter: Some("beta".into()),
                max_concurrency: 4,
            },
        )
        .await
        .expect("filtered sync");
    assert_eq!(stats_f.archives_streamed, 1);
    assert_eq!(stats_f.new_subdomains_emitted, 3);
    assert_eq!(wm_filtered.len(), 1);
    assert_eq!(wm_filtered["hackerone:beta"].last_count, 3);

    // B. `max_archives: Some(1)` caps archive streaming to 1 even with 3 eligible entries!
    let mut wm_capped: BTreeMap<String, ChaosProgramWatermark> = BTreeMap::new();
    let (_, stats_c) = connector
        .sync_tracked_programs_with_config(
            &entries,
            &tracked,
            &mut wm_capped,
            PodProfile::Standard4Gb.budget(),
            1_767_000_000,
            &ChaosSyncConfig {
                max_archives: Some(1),
                program_filter: None,
                max_concurrency: 4,
            },
        )
        .await
        .expect("capped sync");
    assert_eq!(stats_c.archives_streamed, 1);
    assert_eq!(wm_capped.len(), 1);
    assert_eq!(wm_capped["hackerone:alpha"].last_count, 2); // 2 in-scope hashes, NOT 999!

    // C. Full concurrent sync streams all 3 with deterministic ordering & exact retained counts.
    let mut wm_all: BTreeMap<String, ChaosProgramWatermark> = BTreeMap::new();
    let (events_all, stats_all) = connector
        .sync_tracked_programs_with_config(
            &entries,
            &tracked,
            &mut wm_all,
            PodProfile::Standard4Gb.budget(),
            1_767_000_000,
            &ChaosSyncConfig::default(),
        )
        .await
        .expect("all sync");
    assert_eq!(stats_all.archives_streamed, 3);
    assert_eq!(stats_all.new_subdomains_emitted, 6);
    assert_eq!(stats_all.out_of_scope_dropped, 1);
    assert_eq!(stats_all.dirty_lines_dropped, 1);
    assert_eq!(wm_all["hackerone:alpha"].last_count, 2);
    assert_eq!(wm_all["hackerone:beta"].last_count, 3);
    assert_eq!(wm_all["hackerone:gamma"].last_count, 1);
    // Deterministic order: alpha events precede beta events which precede gamma events.
    let sub_progs: Vec<&str> = events_all
        .iter()
        .filter(|e| e.kind == DeltaEventKind::SubdomainNewlyResolved)
        .map(|e| e.program_id.as_str())
        .collect();
    assert_eq!(
        sub_progs,
        vec![
            "hackerone:alpha",
            "hackerone:alpha",
            "hackerone:beta",
            "hackerone:beta",
            "hackerone:beta",
            "hackerone:gamma",
        ]
    );

    server.abort();
}
