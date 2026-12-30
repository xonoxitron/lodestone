//! `lodestone-ai` — Pure-Safe-Rust Tier-1 **LeJEPA + SIGReg** latent world model,
//! 3-head counterfactual MPC planner, Native Laya System-1 heads, latent differential
//! behavioral fingerprinting, distribution-free Venn-Abers calibration + `AutoDemotionGuard`,
//! ASMIE/OpenAI-compat structured backends, and [`TieredDecisionRouter`].
//!
//! All core Tier-0 and Tier-1 engines compile with `#![forbid(unsafe_code)]`, zero external
//! weights required, CPU-only `<1 ms` forward/MPC latency, and `<20 MB` steady-state RSS.

#![forbid(unsafe_code)]

pub mod backends;
pub mod calibration;
pub mod diff_fingerprint;
pub mod features;
pub mod frontier;
pub mod lejepa;
pub mod mpc;
pub mod router;
pub mod system_one;

pub use backends::{
    infer_structured, AiTier, AnomalyHypothesisProposal, AsmieCliBackend, BlindCriticVerdict,
    DeterministicFallbackBackend, FalsePositiveVerdict, LlmJsonResponse, LlmRawResponse,
    OpenAiCompatBackend, OpenAiCompatConfig, RedactedApiKey, ReportQualityVerdict,
    RiskChainProposal, ScopePolicyProposal, StructuredLlmBackend, StructuredTask,
    TemplateTagProposal, MIN_REAL_MODEL_BYTES,
};
pub use calibration::{
    pava_isotonic, AutoDemotionGuard, CalibrationScorecard, ConformalRiskConfig,
    ConformalRiskController, VennAbersCalibrator, DEFAULT_CRC_ALPHA, DEFAULT_CRC_WINDOW,
};
pub use diff_fingerprint::{
    extract_json_key_paths, json_schema_jaccard, DiffFingerprintEngine, HttpResponseSnapshot,
    MutationAnomalyVerdict, Soft404Verdict,
};
pub use features::{
    fnv1a_64_seeded, probe_action_index, signed_feature_hash, tokenize_ascii, ActionDescriptor,
    FeatureEncoder, StateObservation, WelfordNormalizer, ALL_PROBE_ACTIONS,
};
pub use frontier::*;
pub use lejepa::{
    crc32_ieee, sigreg_loss_and_grad, HeadLabels, JepaAssessment, LatentWorldModel,
    LayaHeadOutputs, LeJepaConfig, LeJepaWorldModel, P2Quantile, StageEnergyStats, TrainMetrics,
    TransitionRecord, ACTION_DIM, DEFAULT_REPLAY_CAPACITY, LATENT_DIM, NUM_SEVERITY_SCORES,
    NUM_STAGE_CHOICES, SEVERITY_SCORE_LABELS, STAGE_CHOICE_LABELS, STATE_DIM,
};
pub use lodestone_core;
pub use mpc::{BootstrappedPredictorEnsemble, CounterfactualQuote, JepaMpcPlanner};
pub use router::{AiBudgetLedger, TieredDecisionRouter, TieredRouterConfig};
pub use system_one::{
    normalized_shannon_entropy, CalibratedDecision, DecisionContext, HttpLayaSystemOneDecider,
    NativeJepaLayaDecider, SystemOneDecider,
};
