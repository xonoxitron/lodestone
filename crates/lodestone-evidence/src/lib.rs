//! `lodestone-evidence` — Blind 3x+1 replay verification oracles, anti-storm finding
//! deduplication, RFC 6962 Merkle v2 + Ed25519 evidence sealing, cross-layer `ChainGraph`
//! Dijkstra synthesizer, Noisy-OR Bayesian attack-graph risk propagation, Dinic min-cut
//! choke-point remediation, Shapley-value chain attribution & causal root-cause clustering,
//! FIDES-gated cross-program blast-radius correlation, OWASP OAM export, OASIS SARIF 2.1.0
//! export, and zero-auto-submission `bounty-report-studio` CVD handoff packaging.

#![forbid(unsafe_code)]

pub mod blast_radius;
pub mod chains;
pub mod collision;
pub mod cvd;
pub mod dedup;
pub mod merkle;
pub mod oracle;
pub mod sarif;
pub mod shapley_cluster;

pub use blast_radius::{
    body_simhash_bands, hash_public_skeleton, AuthorizedAssetFingerprint, BlastRadiusConfig,
    BlastRadiusCorrelator, BlastRadiusError, BlastRadiusQuery, BlastRadiusReport,
    CrossProgramOpportunity, FingerprintFacet, LabeledFacet, PortfolioHhiSummary,
    ProgramPortfolioProfile, VendorConcentrationShare, BLAST_RADIUS_AUTO_SUBMIT_PROHIBITED,
    DEFAULT_MAX_FACETS_PER_ASSET, DEFAULT_MAX_INDEXED_ASSETS, MAX_FACET_VALUE_BYTES,
};

pub use chains::{
    deterministic_edge_id, deterministic_node_id, export_oam_json, BayesianRiskConfig,
    BayesianRiskPropagator, BayesianRiskReport, BoresightCvePrior, CapabilityTag, ChainGraph,
    ChainSynthConfig, ChokePointMinCutAnalyzer, ChokePointRanking, EgoDirection, EgoEdge,
    EgoGraphResponse, EgoNode, EgoNotShown, EgoQuery, GraphLayer, IronforgeSinkSignal,
    MinCutConfig, NodeRiskMarginal, OamExportEdge, OamExportNode, OamGraphExport,
    OamValidationIssue, RemediationCutPlan, ShearwallKillEdge, DEFAULT_EGO_AUTO_SEEDS,
    DEFAULT_EGO_HOPS, DEFAULT_EGO_LIMIT_EDGES, DEFAULT_EGO_LIMIT_NODES, MAX_EGO_HOPS,
    MAX_EGO_LIMIT_EDGES, MAX_EGO_LIMIT_NODES, MIN_EGO_HOPS, OAM_EXPORT_SCHEMA,
};
pub use collision::*;
pub use cvd::{
    discover_default_bounty_studio_cli, BountyStudioLintFinding, BountyStudioLintResult,
    BountyStudioManifestVerifyResult, BountyStudioSchemaCheck, CvdHandoffPackage,
    CvdHandoffPipeline, CvdPipelineConfig, CvdStepAudit, DEFAULT_BOUNTY_STUDIO_CLI,
    ZERO_AUTO_SUBMISSION_ENFORCED,
};
pub use dedup::{
    canonical_host_key, canonicalize_url_no_query, compute_finding_key,
    compute_finding_key_for_finding, DedupeOutcome, DedupeRecord, FindingStormBreaker,
    RescanFindingState, StormBreakerConfig, StormBreakerStats, StormCapReason,
    DEFAULT_MAX_FINDINGS_PER_HOST, DEFAULT_MAX_FINDINGS_PER_PROGRAM_PER_RULE,
};
pub use lodestone_core;
pub use merkle::{
    build_inclusion_proof_blake3, generate_signing_key, redact_finding_for_bundle,
    seal_evidence_bundle, sign_sync_delta_bundle, signing_key_from_bytes, verify_evidence_bundle,
    verify_inclusion_proof_blake3, verify_sync_delta_bundle, verifying_key_from_hex,
    BundleVerificationReport, MerkleInclusionProof, MerkleProofStep, RawEvidenceArtifact,
    EVIDENCE_BUNDLE_SCHEMA, EVIDENCE_SEAL_DOMAIN, MAX_SYNC_COMPRESSED_B64_BYTES,
    SYNC_DELTA_SEAL_DOMAIN,
};
pub use oracle::{
    derive_default_probe_spec, mutate_url_for_negative_control, BlindCritic, BlindCriticAssessment,
    BlindCriticInput, BlindOracleVerifier, CapturedProbeResponse, HttpProbeSpec, OracleConfig,
    OracleProbeSpec, OracleVerdict, OracleVerificationReport, ProbeMethod, ProbeSpecBuilder,
    ReproRecipe, ResponseDiffSummary, ResponseMatcher, DEFAULT_DECLASSIFY_MAX_BYTES,
    DEFAULT_MAX_ORACLE_BODY_BYTES,
};
pub use sarif::{
    emit_sarif_json, emit_sarif_value, scrub_for_disclosure, SarifExportOptions, SARIF_SCHEMA_URI,
    SARIF_VERSION,
};
pub use shapley_cluster::{
    CausalSignalKind, ClusterableFinding, ConsolidatedCvdBundlePlan, NodeShapleyAttribution,
    RootCauseClusterConfig, RootCauseClusterReport, RootCauseClusterer, ShapleyAttributionReport,
    ShapleyChainAttributor, ShapleyConfig, ShapleyMethod, ShapleyPairInteraction,
    DEFAULT_EXACT_SHAPLEY_MAX_PLAYERS, DEFAULT_MC_ANTITHETIC_PAIRS,
    DEFAULT_MC_INTERACTION_SAMPLES_PER_STRATUM, DEFAULT_MC_MAX_INTERACTION_PLAYERS,
    MAX_SHAPLEY_PLAYERS, SHAPLEY_CLUSTER_AUTO_SUBMIT_PROHIBITED,
};
