//! Property-based (`proptest`) & adversarial invariant tests for `lodestone-core`.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use lodestone_core::{
    canonicalize_json_value, format_unix_rfc3339, is_hard_blocked_ip, is_hard_blocked_ipv4,
    is_hard_blocked_ipv6, jump_consistent_hash, merkle_root_v2_blake3,
    parse_ambiguous_ipv4_literal, parse_rfc3339_to_unix_secs, sanitize_ansi_cwe150,
    tag_skeleton_simhash64, to_jcs_string, CapabilitySinkPolicy, Confidentiality, DataProvenance,
    FidesLabel, Integrity, ShardConfig, SinkKind, VennAbersInterval,
};
use proptest::prelude::*;

proptest! {
    #[test]
    fn jcs_finite_f64_always_succeeds_and_parses_back(x in -1e150_f64..1e150_f64) {
        let encoded = to_jcs_string(&x).expect("finite f64 serializes");
        if x == 0.0 {
            prop_assert_eq!(encoded.as_str(), "0");
        } else {
            let parsed: f64 = serde_json::from_str(&encoded).expect("valid JSON number");
            prop_assert_eq!(parsed.to_bits(), x.to_bits());
        }
    }

    #[test]
    fn jcs_string_escaping_always_produces_valid_json(s in "\\PC{0,128}") {
        let encoded = to_jcs_string(&s).expect("string serializes");
        let parsed: String = serde_json::from_str(&encoded).expect("valid JSON string");
        prop_assert_eq!(&parsed, &s);
        let via_val = canonicalize_json_value(&serde_json::Value::String(parsed)).expect("val jcs");
        prop_assert_eq!(encoded, via_val);
    }

    #[test]
    fn rfc3339_roundtrips_across_five_centuries(ts in 0_i64..=15_778_368_000_i64) {
        let formatted = format_unix_rfc3339(ts);
        let parsed = parse_rfc3339_to_unix_secs(&formatted).expect("roundtrip parse");
        prop_assert_eq!(parsed, ts);
    }

    #[test]
    fn jump_consistent_hash_bounded_and_monotonic(key in any::<u64>(), n in 1_u32..512_u32) {
        let b1 = jump_consistent_hash(key, n);
        prop_assert!(b1 < n);
        let b2 = jump_consistent_hash(key, n + 1);
        prop_assert!(b2 < n + 1);
        // Consistent hashing property: adding a bucket either keeps the same bucket or moves to `n`.
        prop_assert!(b2 == b1 || b2 == n);
    }

    #[test]
    fn shard_config_partitions_every_asset_uniquely(
        total in 1_u32..32_u32,
        prog in "[a-z0-9:_-]{1,24}",
        asset in "[a-z0-9.-]{1,32}",
    ) {
        let mut owners = 0_u32;
        for idx in 0..total {
            let cfg = ShardConfig::new(idx, total).expect("valid shard");
            if cfg.owns_asset(&prog, &asset) {
                owners += 1;
            }
        }
        prop_assert_eq!(owners, 1);
    }

    #[test]
    fn ambiguous_ipv4_decimal_and_hex_match_exact_ipv4(a in any::<u8>(), b in any::<u8>(), c in any::<u8>(), d in any::<u8>()) {
        let ip = Ipv4Addr::new(a, b, c, d);
        let as_u32 = u32::from(ip);
        let dec = as_u32.to_string();
        let hex = format!("0x{as_u32:08x}");
        let dotted_oct = format!("0{a:o}.0{b:o}.0{c:o}.0{d:o}");
        prop_assert_eq!(parse_ambiguous_ipv4_literal(&dec), Some(ip));
        prop_assert_eq!(parse_ambiguous_ipv4_literal(&hex), Some(ip));
        prop_assert_eq!(parse_ambiguous_ipv4_literal(&dotted_oct), Some(ip));
    }

    #[test]
    fn private_and_imds_ipv4_and_ipv6_ranges_always_hard_blocked(
        a in any::<u8>(),
        b in any::<u8>(),
        c in any::<u8>(),
        d in any::<u8>(),
        allow_loopback in any::<bool>(),
    ) {
        // RFC 1918, IMDS, CGNAT are blocked EVEN when allow_loopback == true.
        prop_assert!(is_hard_blocked_ipv4(Ipv4Addr::new(10, a, b, c), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv4(Ipv4Addr::new(172, 16 + (a & 0x0f), b, c), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv4(Ipv4Addr::new(192, 168, b, c), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv4(Ipv4Addr::new(169, 254, b, c), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv4(Ipv4Addr::new(100, 64 + (a & 0x3f), b, c), allow_loopback).is_some());

        // ULA, link-local, site-local, NAT64, Teredo, 6to4 are blocked EVEN when allow_loopback == true.
        let s1 = u16::from_be_bytes([a, b]);
        let s2 = u16::from_be_bytes([c, d]);
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0xfc00 | (u16::from(a) & 0x01ff), s1, s2, 0, 0, 0, 0, 1), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0xfe80 | (u16::from(a) & 0x003f), s1, s2, 0, 0, 0, 0, 1), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0xfec0 | (u16::from(a) & 0x003f), s1, s2, 0, 0, 0, 0, 1), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, s1, s2), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0x2001, 0x0000, s1, s2, 0, 0, 0, 1), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ipv6(Ipv6Addr::new(0x2002, s1, s2, 0, 0, 0, 0, 1), allow_loopback).is_some());
        prop_assert!(is_hard_blocked_ip(IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)), allow_loopback).is_some());
    }

    #[test]
    fn fides_lattice_join_preserves_monotone_non_interference(
        c1 in 0_u8..3_u8,
        c2 in 0_u8..3_u8,
        i1 in 0_u8..3_u8,
        i2 in 0_u8..3_u8,
        t1 in 0_i64..2_000_000_000_i64,
        t2 in 0_i64..2_000_000_000_i64,
    ) {
        let map_c = |v| match v {
            0 => Confidentiality::Public,
            1 => Confidentiality::Internal,
            _ => Confidentiality::Restricted,
        };
        let map_i = |v| match v {
            0 => Integrity::Low,
            1 => Integrity::Declassified,
            _ => Integrity::High,
        };
        let l1 = FidesLabel {
            confidentiality: map_c(c1),
            integrity: map_i(i1),
            provenance: DataProvenance { source: "s1".into(), captured_at_unix: t1 },
            secret_tainted: false,
        };
        let l2 = FidesLabel {
            confidentiality: map_c(c2),
            integrity: map_i(i2),
            provenance: DataProvenance { source: "s2".into(), captured_at_unix: t2 },
            secret_tainted: false,
        };
        let joined = l1.join(&l2);
        prop_assert_eq!(joined.confidentiality, l1.confidentiality.max(l2.confidentiality));
        prop_assert_eq!(joined.integrity, l1.integrity.min(l2.integrity));

        let policy = CapabilitySinkPolicy::new();
        for sink in [
            SinkKind::HttpProbeTarget,
            SinkKind::SubprocessArg,
            SinkKind::PolicyExport,
            SinkKind::McpFileWrite,
            SinkKind::Tier2LlmPrompt,
            SinkKind::CvdDossierLeaf,
        ] {
            let decision = policy.evaluate_sink(&joined, sink);
            if joined.confidentiality == Confidentiality::Restricted
                || joined.integrity == Integrity::Low
            {
                prop_assert!(!decision.is_allowed());
            }
        }
    }

    #[test]
    fn sanitize_ansi_cwe150_never_leaves_escape_or_bidi_controls(s in "\\PC{0,128}") {
        let payload = format!("\x1b[31m{s}\u{202E}\u{061C}\x07\x08\x7f");
        let clean = sanitize_ansi_cwe150(&payload);
        prop_assert!(!clean.contains('\x1b'));
        prop_assert!(!clean.contains('\x07'));
        prop_assert!(!clean.contains('\x08'));
        prop_assert!(!clean.contains('\x7f'));
        let rlo = '\u{202E}';
        let alm = '\u{061C}';
        prop_assert!(!clean.contains(rlo));
        prop_assert!(!clean.contains(alm));
    }

    #[test]
    fn tag_skeleton_simhash_never_panics_and_is_deterministic(body in "\\PC{0,512}") {
        let h1 = tag_skeleton_simhash64(&body);
        let h2 = tag_skeleton_simhash64(&body);
        prop_assert_eq!(h1, h2);
    }

    #[test]
    fn venn_abers_from_bounds_always_valid_probability(p0 in any::<f64>(), p1 in any::<f64>()) {
        let va = VennAbersInterval::from_bounds(p0, p1);
        prop_assert!(va.p0.is_finite() && (0.0..=1.0).contains(&va.p0));
        prop_assert!(va.p1.is_finite() && (0.0..=1.0).contains(&va.p1));
        prop_assert!(va.p_cal.is_finite() && (0.0..=1.0).contains(&va.p_cal));
        prop_assert!(va.p0 <= va.p1);
        prop_assert!(va.uncertainty_width >= 0.0 && va.uncertainty_width <= 1.0);
    }

    #[test]
    fn merkle_v2_single_leaf_never_collides_with_two_leaf_tree(a in proptest::collection::vec(any::<u8>(), 0..32), b in proptest::collection::vec(any::<u8>(), 0..32)) {
        let mut concat = Vec::with_capacity(a.len() + b.len());
        concat.extend_from_slice(&a);
        concat.extend_from_slice(&b);
        let single = merkle_root_v2_blake3(&[concat.as_slice()]);
        let pair = merkle_root_v2_blake3(&[a.as_slice(), b.as_slice()]);
        prop_assert_ne!(single, pair);
    }
}
