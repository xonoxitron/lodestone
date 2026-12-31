//! `lodestone-scope` — Multi-platform bug bounty scope ingestion, zero-key Chaos public
//! dataset streaming differ, fail-closed Scope AST, RFC 8785 JCS diff engine, and sibling
//! policy compilers (`caplock.toml`, `L.A.Z.A.R.U.S.` `allow.txt` + `allow.sig`).

#![forbid(unsafe_code)]

pub mod ast;
pub mod chaos;
pub mod connectors;
pub mod diff;
pub mod error;
pub mod exporters;

pub use ast::{
    canonicalize_domain, canonicalize_domain_cow, canonicalize_scope_identifier,
    canonicalize_source_repo, canonicalize_source_repo_org, cidr_overlaps_hard_blocked,
    compute_rule_id, extract_policy_from_text, ipnets_overlap, is_concrete_network_exclusion,
    is_public_suffix_only, normalize_url_path, normalize_url_path_cow, url_path_matches_prefix,
    url_path_matches_prefix_norm, validate_asn_cidr_expansion, CompiledScopeAst, SharedExclusions,
    MAX_ASN_EXPAND_V4_MIN_PREFIX, MAX_ASN_EXPAND_V6_MIN_PREFIX,
};
pub use chaos::{
    canonical_chaos_program_id, decode_seen_hashes_zblob, encode_seen_hashes_zblob,
    extract_and_diff_chaos_zip, hash_fqdn_u64, is_chaos_timestamp_newer, is_safe_chaos_member_name,
    sanitize_chaos_line, seed_seen_hashes_from_lines, validate_chaos_zip_url, ChaosIndexFetch,
    ChaosProgramWatermark, ChaosPublicDatasetConnector, ChaosSyncConfig, ChaosZipDiffOutput,
    ChaosZipLimits, CHAOS_ALLOWED_HOST, CHAOS_INDEX_URL, DEFAULT_CHAOS_SYNC_CONCURRENCY,
    MAX_CHAOS_SUBDOMAIN_EVENTS_PER_PROGRAM, MAX_CHAOS_SYNC_CONCURRENCY, MAX_COMPRESSION_RATIO,
    MAX_ENTRY_UNCOMPRESSED_BYTES, MAX_SEEN_HASHES_DECOMPRESSED_BYTES, MAX_TOTAL_UNCOMPRESSED_BYTES,
    MAX_ZIP_COMPRESSED_BYTES_2GB, MAX_ZIP_COMPRESSED_BYTES_4GB, MAX_ZIP_ENTRIES,
};
pub use connectors::{
    parse_bounty_targets_platform_json, parse_disclose_io_json, parse_security_txt,
    BountyTargetsDataConnector, BugcrowdDirectConnector, DiscloseIoConnector, DiscloseIoEntry,
    FeedFetchResult, FeedFetchState, HackenProofDirectConnector, HackerOneDirectConnector,
    ImmunefiDirectConnector, IntigritiDirectConnector, LocalFixtureConnector, ScopeConnector,
    SecurityTxtDocument, SecurityTxtFetcher, YesWeHackDirectConnector,
};
pub use diff::{
    compute_policy_blake3, compute_scope_blake3, deterministic_event_id, diff_program_catalogs,
    diff_program_records, finalize_program_record,
};
pub use error::{ChaosError, ScopeGovError};
pub use exporters::{
    compute_lazarus_allow_sig, export_caplock_toml, export_lazarus_allow_txt,
    write_caplock_toml_atomic, write_lazarus_scope_atomic, CaplockExportArtifact,
    CaplockExportOptions, LazarusExportArtifact,
};
pub use lodestone_core;
