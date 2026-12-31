//! `lodestone-bridges` — Feature-detected, mockable adapters for all 11 public security suite
//! sibling tools (`caplock`, `boresight` + 2M Chaos seeder, `asmie`, `bounty-report-studio`,
//! `L.A.Z.A.R.U.S.`, `L.A.Z.A.R.U.S.-GYM`, `ironforge`, `shearwall`, `metamorph`, `caisson`,
//! `bulkhead`) plus 1 strictly decoupled optional private check (`proofrig`).
//!
//! Security & operational invariants:
//! - `#![forbid(unsafe_code)]` across the entire crate.
//! - Zero private `proofrig` code or catalogs embedded (`publish = false` respected).
//! - Always pins `/usr/bin/python3` (3.12+) ahead of `pyenv` Python 3.9 shims.
//! - Passes credentials (`CAPLOCK_LLM_API_KEY`, `LAZARUS_SCOPE_KEY`) strictly via child env.
//! - Enforces `^[A-Za-z0-9._-]+$` handle validation + `Read::take(32 MiB)` anti-bomb caps in
//!   [`BoresightChaosSeeder`].
//! - Forbids live target-touching `metamorph` counter-deception subcommands (`pow`, `trap-bypass`).

#![forbid(unsafe_code)]

pub mod asmie;
pub mod boresight;
pub mod caplock;
pub mod discovery;
pub mod lazarus;
pub mod runner;
pub mod suite;

pub use asmie::{
    AsmieArtifacts, AsmieBridge, AsmieInferRequest, AsmieTypedOutput, MIN_REAL_MODEL_BYTES,
};
pub use boresight::{
    decode_seen_hashes_zblob, encode_seen_hashes_zblob, resolve_boresight_data_paths,
    sanitize_chaos_host_line, validate_chaos_handle, BoresightBridge, BoresightChaosSeedResult,
    BoresightChaosSeeder, BoresightProgramAssetSummary, MAX_ENTRY_UNCOMPRESSED_BYTES,
    MAX_ZBLOB_UNCOMPRESSED_BYTES,
};
pub use caplock::{
    CaplockBridge, CaplockValidationResult, CaplockWrapConfig, DEFAULT_CAPLOCK_WRAP_ADDR,
};
pub use discovery::{
    default_suite_root, inspect_broken_shebang, DiagnosticSeverity, EcosystemConfig,
    EcosystemDoctorReport, EcosystemRegistry, SiblingDiagnostic, SUITE_ROOT_ENV_VAR,
};
pub use lazarus::{
    BrokenModelSymlink, DiscoveredGymModel, LazarusBridge, LazarusGymModelDiscovery,
    LazarusScopeVerifyResult, LlamaServerBinary, ALLOWED_LAZARUS_MCP_PROFILES,
    MIN_GGUF_WEIGHT_BYTES,
};
pub use lodestone_core;
pub use runner::{
    extract_version_line, find_in_path, find_in_path_list, is_executable_file, parse_json_stdout,
    parse_json_stdout_allowing_exit_one, pinned_python3_path, resolve_node_path,
    BridgeCommandRunner, BridgeInvocation, BridgeOutput, MockBridgeRunner, TokioBridgeRunner,
    DEFAULT_BRIDGE_TIMEOUT_SECS, DEFAULT_MAX_STDERR_BYTES, DEFAULT_MAX_STDOUT_BYTES,
};
pub use suite::{
    BountyStudioBridge, BountyStudioProgramAdapter, BulkheadBridge, CaissonBridge, IronforgeBridge,
    MetamorphBridge, MetamorphExportTarget, ProofrigBridge, ShearwallBridge,
    FORBIDDEN_METAMORPH_SUBCOMMANDS,
};
