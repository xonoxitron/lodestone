//! Remaining sibling security suite adapters:
//! - [`IronforgeBridge`]: Pre-deploy polyglot `SBM/v1` Datalog AuthZ-drift & TR39/PkgGate scanner.
//! - [`ShearwallBridge`]: Silicon-to-Supercluster hardening exporter (`--target suite --out-dir`)
//!   and `attack-sim` exploit-chain kill graph.
//! - [`CaissonBridge`]: Zero-import C7 Wasm declassifier forge/verify adapter.
//! - [`BulkheadBridge`]: Linux containment (`--ebpf-mode userspace` safe default) & `ram-kev`.
//! - [`MetamorphBridge`]: Offline dossier strict validation & export ONLY (strictly forbids
//!   live target-touching `pow`/`trap-bypass`/`stealth`/`trap`/`exposure` subcommands!).
//! - [`BountyStudioBridge`]: Offline 12-program CVD disclosure renderer, CVSS v3.1/v4.0,
//!   secret redaction, and SHA-256 evidence manifest verifier (`--verify <manifest.json>`).
//! - [`ProofrigBridge`]: Strictly decoupled, optional external CLI path check ONLY (zero
//!   private `proofrig` code or catalogs embedded; respects `publish = false`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lodestone_core::{AdapterStatus, BridgeError, EcosystemBridge, Platform, SecretRedactor};
use serde::{Deserialize, Serialize};

use crate::runner::{
    extract_version_line, is_executable_file, parse_json_stdout,
    parse_json_stdout_allowing_exit_one, pinned_python3_path, resolve_node_path,
    sanitize_flag_path, validate_cli_arg, validate_cli_path, BridgeCommandRunner, BridgeInvocation,
    BridgeOutput, TokioBridgeRunner,
};

// ============================================================================
// IRONFORGE (Pillar 1)
// ============================================================================

/// Bridge for `ironforge` (`v0.5.0`) white-box Datalog `SBM/v1` AuthZ-drift & cleanroom scanner.
#[derive(Clone)]
pub struct IronforgeBridge {
    binary_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for IronforgeBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IronforgeBridge")
            .field("binary_path", &self.binary_path)
            .finish_non_exhaustive()
    }
}

impl IronforgeBridge {
    /// Creates a production [`IronforgeBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            binary_path: suite_root
                .join("ironforge")
                .join("target")
                .join("release")
                .join("ironforge"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates an [`IronforgeBridge`] with an explicit binary path and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        binary_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            binary_path: binary_path.into(),
            runner,
        }
    }

    /// Builds an `ironforge scan --json [--sarif <sarif_out>] -- <repo>` invocation.
    #[must_use]
    pub fn build_scan_spec(&self, repo_path: &Path, sarif_out: Option<&Path>) -> BridgeInvocation {
        let mut args = vec!["scan".to_string(), "--json".to_string()];
        if let Some(sarif) = sarif_out {
            args.push("--sarif".to_string());
            args.push(sanitize_flag_path(sarif));
        }
        args.push("--".to_string());
        args.push(repo_path.display().to_string());
        BridgeInvocation::new(&self.binary_path, args).with_timeout_secs(120)
    }

    /// Runs Gate 2 polyglot `SBM/v1` Datalog AuthZ-drift scanning against an authorized repo.
    ///
    /// Accepts both `exit_code == 0` (clean) and `exit_code == 1` (vulnerabilities/policy failures
    /// detected) whenever `stdout` is valid non-truncated JSON so callers inspect `report["passed"]`
    /// and findings without losing scan results.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation fails, `ironforge scan` fails unexpectedly,
    /// stdout is truncated, or output is malformed JSON.
    pub async fn scan_repo(
        &self,
        repo_path: &Path,
        sarif_out: Option<&Path>,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("ironforge repo_path", repo_path)?;
        if let Some(sarif) = sarif_out {
            validate_cli_path("ironforge sarif_out", sarif)?;
        }
        let inv = self.build_scan_spec(repo_path, sarif_out);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout_allowing_exit_one(&out, self.tool_id())
    }

    /// Runs Gate 1 cleanroom TR39/MCP/PkgGate audit via `ironforge doctor --json -- <repo>`.
    ///
    /// Accepts both `exit_code == 0` (clean) and `exit_code == 1` (findings present) whenever
    /// `stdout` is valid non-truncated JSON.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation fails, `ironforge doctor` fails unexpectedly,
    /// stdout is truncated, or output is malformed JSON.
    pub async fn doctor_repo(&self, repo_path: &Path) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("ironforge repo_path", repo_path)?;
        let inv = BridgeInvocation::new(
            &self.binary_path,
            vec![
                "doctor".to_string(),
                "--json".to_string(),
                "--".to_string(),
                repo_path.display().to_string(),
            ],
        );
        let out = self.runner.run(&inv).await?;
        parse_json_stdout_allowing_exit_one(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for IronforgeBridge {
    fn tool_id(&self) -> &'static str {
        "ironforge"
    }

    async fn doctor(&self) -> AdapterStatus {
        version_doctor(&self.binary_path, self.runner.as_ref(), "ironforge").await
    }
}

// ============================================================================
// SHEARWALL (Pillar 5)
// ============================================================================

/// Bridge for `shearwall` (`v0.2.0`) hardening suite exporter and exploit-chain `attack-sim`.
///
/// Enforces the live-verified `#14 §4` contract: uses `shearwall export --target suite --out-dir <dir>`
/// (never `--format suite`, which does not exist in `shearwall 0.2.0`).
#[derive(Clone)]
pub struct ShearwallBridge {
    binary_path: PathBuf,
    bridge_binary_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for ShearwallBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShearwallBridge")
            .field("binary_path", &self.binary_path)
            .field("bridge_binary_path", &self.bridge_binary_path)
            .finish_non_exhaustive()
    }
}

impl ShearwallBridge {
    /// Creates a production [`ShearwallBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let rel = suite_root.join("shearwall").join("target").join("release");
        Self {
            binary_path: rel.join("shearwall"),
            bridge_binary_path: rel.join("shearwall-bridge"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`ShearwallBridge`] with explicit binary path and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        binary_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        let bin = binary_path.into();
        let bridge_bin = bin.with_file_name("shearwall-bridge");
        Self {
            binary_path: bin,
            bridge_binary_path: bridge_bin,
            runner,
        }
    }

    /// Builds `shearwall export --target suite --out-dir <out_dir> --json` (`#14 §4` verified!).
    #[must_use]
    pub fn build_export_suite_spec(
        &self,
        out_dir: &Path,
        target_dir: Option<&Path>,
        profile: Option<&str>,
    ) -> BridgeInvocation {
        let mut args = vec![
            "export".to_string(),
            "--target".to_string(),
            "suite".to_string(),
            "--out-dir".to_string(),
            sanitize_flag_path(out_dir),
            "--json".to_string(),
            "--no-color".to_string(),
        ];
        if let Some(dir) = target_dir {
            args.push("--target-dir".to_string());
            args.push(sanitize_flag_path(dir));
        } else if let Some(prof) = profile {
            args.push("--profile".to_string());
            args.push(prof.to_string());
        }
        BridgeInvocation::new(&self.binary_path, args)
    }

    /// Exports conflict-free suite policies (`caplock.toml`, `bulkhead-hardening.toml`,
    /// `ironforge.toml`, `caisson-guard.csn`) into `out_dir`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON decoding fails.
    pub async fn export_suite(
        &self,
        out_dir: &Path,
        target_dir: Option<&Path>,
        profile: Option<&str>,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("shearwall out_dir", out_dir)?;
        if let Some(dir) = target_dir {
            validate_cli_path("shearwall target_dir", dir)?;
        }
        if let Some(prof) = profile {
            validate_cli_arg("shearwall profile", prof)?;
        }
        let inv = self.build_export_suite_spec(out_dir, target_dir, profile);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Builds `shearwall attack-sim --json` for exploit-chain kill-graph & minimum control cut.
    #[must_use]
    pub fn build_attack_sim_spec(
        &self,
        target_dir: Option<&Path>,
        profile: Option<&str>,
    ) -> BridgeInvocation {
        let mut args = vec![
            "attack-sim".to_string(),
            "--json".to_string(),
            "--no-color".to_string(),
        ];
        if let Some(dir) = target_dir {
            args.push("--target-dir".to_string());
            args.push(sanitize_flag_path(dir));
        } else if let Some(prof) = profile {
            args.push("--profile".to_string());
            args.push(prof.to_string());
        }
        BridgeInvocation::new(&self.binary_path, args)
    }

    /// Executes `shearwall attack-sim --json`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON decoding fails.
    pub async fn attack_sim(
        &self,
        target_dir: Option<&Path>,
        profile: Option<&str>,
    ) -> Result<serde_json::Value, BridgeError> {
        if let Some(dir) = target_dir {
            validate_cli_path("shearwall target_dir", dir)?;
        }
        if let Some(prof) = profile {
            validate_cli_arg("shearwall profile", prof)?;
        }
        let inv = self.build_attack_sim_spec(target_dir, profile);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for ShearwallBridge {
    fn tool_id(&self) -> &'static str {
        "shearwall"
    }

    async fn doctor(&self) -> AdapterStatus {
        version_doctor(&self.binary_path, self.runner.as_ref(), "shearwall").await
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "binary_path": self.binary_path.display().to_string(),
            "bridge_binary_present": is_executable_file(&self.bridge_binary_path),
        }))
    }
}

// ============================================================================
// CAISSON (Pillar 2)
// ============================================================================

/// Bridge for `caisson` (`v0.2.0`) C7 zero-import Wasm declassifier foundry & offline verifier.
#[derive(Clone)]
pub struct CaissonBridge {
    binary_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for CaissonBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaissonBridge")
            .field("binary_path", &self.binary_path)
            .finish_non_exhaustive()
    }
}

impl CaissonBridge {
    /// Creates a production [`CaissonBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            binary_path: suite_root
                .join("caisson")
                .join("target")
                .join("release")
                .join("caisson"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`CaissonBridge`] with explicit binary path and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        binary_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            binary_path: binary_path.into(),
            runner,
        }
    }

    /// Builds `caisson forge-declassifier --json --out-wasm <wasm> --out-manifest <manifest> -- <spec>`.
    ///
    /// Note: `caisson 0.2.0` enforces `NO_AI_AUTHORED_SPECS` unconditionally, so `intent_seal`
    /// must be supplied at runtime. Use [`Self::build_forge_declassifier_spec_with_pubkey`] when
    /// specifying an explicit `--seal-pubkey` path instead of relying on `<seal>.pub`.
    #[must_use]
    pub fn build_forge_declassifier_spec(
        &self,
        spec_path: &Path,
        out_wasm: &Path,
        out_manifest: &Path,
        intent_seal: Option<&Path>,
        key_path: Option<&Path>,
    ) -> BridgeInvocation {
        self.build_forge_declassifier_spec_with_pubkey(
            spec_path,
            out_wasm,
            out_manifest,
            intent_seal,
            None,
            key_path,
        )
    }

    /// Builds `caisson forge-declassifier` with optional `--intent-seal`, `--seal-pubkey`, and
    /// `--key` flags.
    #[must_use]
    pub fn build_forge_declassifier_spec_with_pubkey(
        &self,
        spec_path: &Path,
        out_wasm: &Path,
        out_manifest: &Path,
        intent_seal: Option<&Path>,
        seal_pubkey: Option<&Path>,
        key_path: Option<&Path>,
    ) -> BridgeInvocation {
        let mut args = vec![
            "forge-declassifier".to_string(),
            "--json".to_string(),
            "--out-wasm".to_string(),
            sanitize_flag_path(out_wasm),
            "--out-manifest".to_string(),
            sanitize_flag_path(out_manifest),
        ];
        if let Some(seal) = intent_seal {
            args.push("--intent-seal".to_string());
            args.push(sanitize_flag_path(seal));
        }
        if let Some(pubkey) = seal_pubkey {
            args.push("--seal-pubkey".to_string());
            args.push(sanitize_flag_path(pubkey));
        }
        if let Some(key) = key_path {
            args.push("--key".to_string());
            args.push(sanitize_flag_path(key));
        }
        args.push("--".to_string());
        args.push(spec_path.display().to_string());
        BridgeInvocation::new(&self.binary_path, args).with_timeout_secs(120)
    }

    /// Forges a signed zero-import C7 Wasm declassifier via `caisson forge-declassifier`.
    ///
    /// Note: `caisson 0.2.0` requires `intent_seal` under `NO_AI_AUTHORED_SPECS`. Use
    /// [`Self::forge_declassifier_with_pubkey`] to pass an explicit `--seal-pubkey`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation or forging fails, or outputs invalid JSON.
    pub async fn forge_declassifier(
        &self,
        spec_path: &Path,
        out_wasm: &Path,
        out_manifest: &Path,
        intent_seal: Option<&Path>,
        key_path: Option<&Path>,
    ) -> Result<serde_json::Value, BridgeError> {
        self.forge_declassifier_with_pubkey(
            spec_path,
            out_wasm,
            out_manifest,
            intent_seal,
            None,
            key_path,
        )
        .await
    }

    /// Forges a signed zero-import C7 Wasm declassifier with optional `--seal-pubkey` override.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation or forging fails, or outputs invalid JSON.
    pub async fn forge_declassifier_with_pubkey(
        &self,
        spec_path: &Path,
        out_wasm: &Path,
        out_manifest: &Path,
        intent_seal: Option<&Path>,
        seal_pubkey: Option<&Path>,
        key_path: Option<&Path>,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("caisson spec_path", spec_path)?;
        validate_cli_path("caisson out_wasm", out_wasm)?;
        validate_cli_path("caisson out_manifest", out_manifest)?;
        if let Some(seal) = intent_seal {
            validate_cli_path("caisson intent_seal", seal)?;
        }
        if let Some(pubkey) = seal_pubkey {
            validate_cli_path("caisson seal_pubkey", pubkey)?;
        }
        if let Some(key) = key_path {
            validate_cli_path("caisson key_path", key)?;
        }
        let inv = self.build_forge_declassifier_spec_with_pubkey(
            spec_path,
            out_wasm,
            out_manifest,
            intent_seal,
            seal_pubkey,
            key_path,
        );
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Builds `caisson verify-declassifier --json --wasm <wasm> --pubkey <pubkey> -- <manifest>`.
    #[must_use]
    pub fn build_verify_declassifier_spec(
        &self,
        manifest_path: &Path,
        wasm_path: &Path,
        pubkey: &str,
    ) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.binary_path,
            vec![
                "verify-declassifier".to_string(),
                "--json".to_string(),
                "--wasm".to_string(),
                sanitize_flag_path(wasm_path),
                "--pubkey".to_string(),
                pubkey.to_string(),
                "--".to_string(),
                manifest_path.display().to_string(),
            ],
        )
    }

    /// Verifies a signed C7 Wasm declassifier manifest & binary offline.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation or verification fails, or outputs invalid JSON.
    pub async fn verify_declassifier(
        &self,
        manifest_path: &Path,
        wasm_path: &Path,
        pubkey: &str,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("caisson manifest_path", manifest_path)?;
        validate_cli_path("caisson wasm_path", wasm_path)?;
        validate_cli_arg("caisson pubkey", pubkey)?;
        let inv = self.build_verify_declassifier_spec(manifest_path, wasm_path, pubkey);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for CaissonBridge {
    fn tool_id(&self) -> &'static str {
        "caisson"
    }

    async fn doctor(&self) -> AdapterStatus {
        version_doctor(&self.binary_path, self.runner.as_ref(), "caisson").await
    }
}

// ============================================================================
// BULKHEAD (Pillar 4)
// ============================================================================

/// Bridge for `bulkhead` (`v0.5.0`) host containment (`--ebpf-mode userspace` default when
/// `.bpf.o` objects are uncompiled) and live `ram-kev` reachability audits.
#[derive(Clone)]
pub struct BulkheadBridge {
    bulkhead_root: PathBuf,
    binary_path: PathBuf,
    daemon_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for BulkheadBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BulkheadBridge")
            .field("binary_path", &self.binary_path)
            .field("daemon_path", &self.daemon_path)
            .finish_non_exhaustive()
    }
}

impl BulkheadBridge {
    /// Creates a production [`BulkheadBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let bulkhead_root = suite_root.join("bulkhead");
        let rel = bulkhead_root.join("target").join("release");
        Self {
            bulkhead_root,
            binary_path: rel.join("bulkhead"),
            daemon_path: rel.join("bulkheadd"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`BulkheadBridge`] with explicit root, binary path, and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        bulkhead_root: impl Into<PathBuf>,
        binary_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        let bin = binary_path.into();
        let daemon = bin.with_file_name("bulkheadd");
        Self {
            bulkhead_root: bulkhead_root.into(),
            binary_path: bin,
            daemon_path: daemon,
            runner,
        }
    }

    /// Returns `true` if any compiled `*.bpf.o` CO-RE ELF objects exist under `bulkhead/bpf/`.
    #[must_use]
    pub fn has_compiled_bpf_objects(&self) -> bool {
        let bpf_dir = self.bulkhead_root.join("bpf");
        let Ok(entries) = std::fs::read_dir(bpf_dir) else {
            return false;
        };
        entries.flatten().any(|entry| {
            entry.file_name().to_string_lossy().ends_with(".bpf.o") && entry.path().is_file()
        })
    }

    /// Builds a `bulkhead serve --ebpf-mode userspace` containment supervisor invocation
    /// (`#40`: works cleanly on hosts lacking `clang`/compiled `.bpf.o`).
    #[must_use]
    pub fn build_serve_userspace_spec(
        &self,
        config_path: Option<&Path>,
        trigger_sock: Option<&Path>,
        caplock_sock: Option<&Path>,
    ) -> BridgeInvocation {
        let mut args = vec![
            "serve".to_string(),
            "--ebpf-mode".to_string(),
            "userspace".to_string(),
            "--mode".to_string(),
            "observe".to_string(),
        ];
        if let Some(cfg) = config_path {
            args.push("--config".to_string());
            args.push(sanitize_flag_path(cfg));
        }
        if let Some(sock) = trigger_sock {
            args.push("--trigger-sock".to_string());
            args.push(sanitize_flag_path(sock));
        }
        if let Some(sock) = caplock_sock {
            args.push("--caplock-sock".to_string());
            args.push(sanitize_flag_path(sock));
        }
        BridgeInvocation::new(&self.binary_path, args)
    }

    /// Runs a read-only `bulkhead ram-kev --self --json` audit of the current process.
    ///
    /// # Errors
    /// Returns [`BridgeError`] on invalid arguments, spawn failure, or malformed JSON.
    pub async fn ram_kev_self(
        &self,
        catalog_path: Option<&Path>,
    ) -> Result<serde_json::Value, BridgeError> {
        let mut args = vec![
            "ram-kev".to_string(),
            "--self".to_string(),
            "--json".to_string(),
        ];
        if let Some(cat) = catalog_path {
            validate_cli_path("bulkhead catalog_path", cat)?;
            args.push("--catalog".to_string());
            args.push(sanitize_flag_path(cat));
        }
        let inv = BridgeInvocation::new(&self.binary_path, args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for BulkheadBridge {
    fn tool_id(&self) -> &'static str {
        "bulkhead"
    }

    async fn doctor(&self) -> AdapterStatus {
        let base = version_doctor(&self.binary_path, self.runner.as_ref(), "bulkhead").await;
        match base {
            AdapterStatus::Ready { location, version } if !self.has_compiled_bpf_objects() => {
                AdapterStatus::DegradedNative {
                    reason: format!(
                        "bulkhead ({}, {}) ready in --ebpf-mode userspace; no compiled bpf/*.bpf.o found",
                        location,
                        version.as_deref().unwrap_or("unknown")
                    ),
                }
            }
            other => other,
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "binary_path": self.binary_path.display().to_string(),
            "daemon_present": is_executable_file(&self.daemon_path),
            "has_compiled_bpf_objects": self.has_compiled_bpf_objects(),
            "recommended_ebpf_mode": if self.has_compiled_bpf_objects() { "auto" } else { "userspace" },
        }))
    }
}

// ============================================================================
// METAMORPH (Pillar 0C — Offline Dossier Validation & Export ONLY!)
// ============================================================================

/// Live target-touching counter-deception subcommands strictly FORBIDDEN in autonomous
/// LODESTONE bug bounty runs (`#22`, `#40`).
pub const FORBIDDEN_METAMORPH_SUBCOMMANDS: &[&str] =
    &["pow", "trap-bypass", "stealth", "trap", "exposure"];

/// Supported offline `metamorph export --target <target>` formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetamorphExportTarget {
    /// `xonoxitron.metamorph.prior-art.v1` JSON for `boresight`.
    Boresight,
    /// Untrusted `xonoxitron.caisson.pov-seed.v1` PoV seed for `caisson`.
    CaissonPov,
    /// Multi-finding OASIS SARIF 2.1.0 for `ironforge`.
    IronforgeSarif,
    /// Standalone `bounty-report-studio` disclosure JSON.
    BountyReportStudio,
    /// Purple-team hardening control mappings for `shearwall`.
    Shearwall,
}

impl MetamorphExportTarget {
    /// Canonical CLI flag value passed to `--target`.
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Boresight => "boresight",
            Self::CaissonPov => "caisson-pov",
            Self::IronforgeSarif => "ironforge-sarif",
            Self::BountyReportStudio => "bounty-report-studio",
            Self::Shearwall => "shearwall",
        }
    }
}

/// Bridge for `metamorph` (`v3.4.0`) strictly scoped to offline dossier validation & export.
///
/// Explicitly rejects live target-touching counter-deception commands (`pow`, `trap-bypass`,
/// `stealth`, `trap`, `exposure`) fail-closed (`#40`).
#[derive(Clone)]
pub struct MetamorphBridge {
    script_path: PathBuf,
    python_bin: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for MetamorphBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetamorphBridge")
            .field("script_path", &self.script_path)
            .field("python_bin", &self.python_bin)
            .finish_non_exhaustive()
    }
}

impl MetamorphBridge {
    /// Creates a production [`MetamorphBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            script_path: suite_root
                .join("metamorph")
                .join("skills")
                .join("metamorph")
                .join("scripts")
                .join("metamorph.py"),
            python_bin: pinned_python3_path(),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`MetamorphBridge`] with an explicit script path, Python binary, and runner.
    #[must_use]
    pub fn with_runner(
        script_path: impl Into<PathBuf>,
        python_bin: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            script_path: script_path.into(),
            python_bin: python_bin.into(),
            runner,
        }
    }

    /// Guard rejecting forbidden live target-touching `metamorph` subcommands fail-closed.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] for `pow`, `trap-bypass`, `stealth`, `trap`,
    /// or `exposure`.
    pub fn assert_safe_offline_subcommand(subcommand: &str) -> Result<(), BridgeError> {
        let lower = subcommand.trim().to_ascii_lowercase();
        if FORBIDDEN_METAMORPH_SUBCOMMANDS.contains(&lower.as_str()) {
            return Err(BridgeError::InvalidInput(format!(
                "metamorph subcommand `{subcommand}` is strictly forbidden in LODESTONE (no live pow/trap-bypass/stealth on targets)"
            )));
        }
        Ok(())
    }

    /// Builds `metamorph validate --strict --json -- <dossier_dir>`.
    #[must_use]
    pub fn build_validate_strict_spec(&self, dossier_dir: &Path) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.python_bin,
            vec![
                self.script_path.display().to_string(),
                "validate".to_string(),
                "--strict".to_string(),
                "--json".to_string(),
                "--".to_string(),
                dossier_dir.display().to_string(),
            ],
        )
    }

    /// Runs `metamorph validate --strict --json -- <dossier_dir>` (all 16 fail-closed gates).
    ///
    /// Accepts both `exit_code == 0` (pass) and `exit_code == 1` (gate failure report on stdout)
    /// whenever `stdout` is valid non-truncated JSON.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, stdout cap, or JSON decoding fails.
    pub async fn validate_strict(
        &self,
        dossier_dir: &Path,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("metamorph dossier_dir", dossier_dir)?;
        let inv = self.build_validate_strict_spec(dossier_dir);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout_allowing_exit_one(&out, self.tool_id())
    }

    /// Builds `metamorph export --target <target> --out <out_path> --json -- <dossier_dir>`.
    #[must_use]
    pub fn build_export_spec(
        &self,
        dossier_dir: &Path,
        target: MetamorphExportTarget,
        out_path: &Path,
    ) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.python_bin,
            vec![
                self.script_path.display().to_string(),
                "export".to_string(),
                "--target".to_string(),
                target.as_cli_str().to_string(),
                "--out".to_string(),
                sanitize_flag_path(out_path),
                "--json".to_string(),
                "--".to_string(),
                dossier_dir.display().to_string(),
            ],
        )
    }

    /// Runs `metamorph export` offline to emit SARIF, Boresight prior-art, or disclosure JSON.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if argument validation, execution, or JSON decoding fails.
    pub async fn export_dossier(
        &self,
        dossier_dir: &Path,
        target: MetamorphExportTarget,
        out_path: &Path,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("metamorph dossier_dir", dossier_dir)?;
        validate_cli_path("metamorph out_path", out_path)?;
        let inv = self.build_export_spec(dossier_dir, target, out_path);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for MetamorphBridge {
    fn tool_id(&self) -> &'static str {
        "metamorph"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !self.script_path.is_file() {
            return AdapterStatus::Unavailable {
                reason: format!("metamorph.py not found at {}", self.script_path.display()),
            };
        }
        let inv = BridgeInvocation::new(
            &self.python_bin,
            vec![
                self.script_path.display().to_string(),
                "--version".to_string(),
            ],
        );
        match self.runner.run(&inv).await {
            Ok(out) if out.success() => AdapterStatus::Ready {
                location: self.script_path.display().to_string(),
                version: extract_version_line(&out),
            },
            Ok(out) => AdapterStatus::Unavailable {
                reason: format!("metamorph --version exited {:?}", out.exit_code),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "script_path": self.script_path.display().to_string(),
            "forbidden_live_subcommands": FORBIDDEN_METAMORPH_SUBCOMMANDS,
        }))
    }
}

// ============================================================================
// BOUNTY-REPORT-STUDIO (Standalone Companion Disclosure Workbench)
// ============================================================================

/// Program adapter metadata returned by `bounty-studio programs --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BountyStudioProgramAdapter {
    /// Registered adapter identifier (e.g. `"hackerone"`, `"bugcrowd"`, `"zdi_ghsa"`).
    pub id: String,
    /// Human-readable program platform name.
    pub name: String,
    /// Platform category label.
    #[serde(default)]
    pub category: String,
}

/// Bridge for `bounty-report-studio` (`v1.4.0`, zero-dep Node ESM CLI).
///
/// Enforces `#14 §4`:
/// - Maps platforms outside the 12 registered adapters (`Federacy`, `HackenProof`, `BugBountyCh`,
///   `Custom`) onto `"zdi_ghsa"` via [`Platform::bounty_studio_adapter`].
/// - Passes `manifest --verify <manifest.json>` strictly as a VALUE flag alongside `--attach`
///   and `--root`.
#[derive(Clone)]
pub struct BountyStudioBridge {
    cli_script_path: PathBuf,
    mcp_script_path: PathBuf,
    studio_html_path: PathBuf,
    node_bin: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for BountyStudioBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BountyStudioBridge")
            .field("cli_script_path", &self.cli_script_path)
            .field("node_bin", &self.node_bin)
            .finish_non_exhaustive()
    }
}

impl BountyStudioBridge {
    /// Creates a production [`BountyStudioBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let root = suite_root.join("bounty-report-studio");
        Self {
            cli_script_path: root.join("cli").join("bounty-studio.mjs"),
            mcp_script_path: root.join("mcp").join("server.mjs"),
            studio_html_path: root.join("dist").join("bounty-report-studio.html"),
            node_bin: resolve_node_path(),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`BountyStudioBridge`] with explicit paths and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        cli_script_path: impl Into<PathBuf>,
        node_bin: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        let cli = cli_script_path.into();
        let root = cli
            .parent()
            .and_then(Path::parent)
            .unwrap_or_else(|| Path::new("."));
        Self {
            mcp_script_path: root.join("mcp").join("server.mjs"),
            studio_html_path: root.join("dist").join("bounty-report-studio.html"),
            cli_script_path: cli,
            node_bin: node_bin.into(),
            runner,
        }
    }

    /// Resolves a LODESTONE [`Platform`] to a guaranteed-registered `bounty-report-studio`
    /// adapter slug (`#14 §4`).
    #[must_use]
    pub const fn resolve_adapter(platform: Platform) -> &'static str {
        platform.bounty_studio_adapter()
    }

    /// Lists all 12 registered program adapters via `node bounty-studio.mjs programs --json`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] on execution or JSON decoding failure.
    pub async fn list_programs(&self) -> Result<Vec<BountyStudioProgramAdapter>, BridgeError> {
        let inv = BridgeInvocation::new(
            &self.node_bin,
            vec![
                self.cli_script_path.display().to_string(),
                "programs".to_string(),
                "--json".to_string(),
            ],
        );
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Builds `bounty-studio import-sarif <sarif> --program <adapter> --redact -o <out>`.
    #[must_use]
    pub fn build_import_sarif_spec(
        &self,
        sarif_path: &Path,
        platform: Platform,
        out_path: &Path,
    ) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.node_bin,
            vec![
                self.cli_script_path.display().to_string(),
                "import-sarif".to_string(),
                sanitize_flag_path(sarif_path),
                "--program".to_string(),
                Self::resolve_adapter(platform).to_string(),
                "--redact".to_string(),
                "-o".to_string(),
                sanitize_flag_path(out_path),
            ],
        )
    }

    /// Executes `bounty-studio import-sarif` offline to convert SARIF 2.1.0 findings into a
    /// redacted disclosure draft at `out_path`.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if either path starts with `-` or contains NUL, or
    /// [`BridgeError::InvocationFailed`] if `bounty-studio` exits non-zero.
    pub async fn import_sarif(
        &self,
        sarif_path: &Path,
        platform: Platform,
        out_path: &Path,
    ) -> Result<BridgeOutput, BridgeError> {
        validate_cli_path("bounty-studio sarif_path", sarif_path)?;
        validate_cli_path("bounty-studio out_path", out_path)?;
        let inv = self.build_import_sarif_spec(sarif_path, platform, out_path);
        let out = self.runner.run(&inv).await?;
        if !out.success() {
            let scrubbed = SecretRedactor::new().scrub(&out.stderr);
            let preview: String = scrubbed.chars().take(400).collect();
            return Err(BridgeError::InvocationFailed(format!(
                "`{}` import-sarif exited with code {:?}: {}",
                self.tool_id(),
                out.exit_code,
                preview.trim()
            )));
        }
        Ok(out)
    }

    /// Builds `bounty-studio lint <finding_json> --program <adapter> --strict --json`.
    #[must_use]
    pub fn build_lint_strict_spec(
        &self,
        finding_path: &Path,
        platform: Platform,
    ) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.node_bin,
            vec![
                self.cli_script_path.display().to_string(),
                "lint".to_string(),
                sanitize_flag_path(finding_path),
                "--program".to_string(),
                Self::resolve_adapter(platform).to_string(),
                "--strict".to_string(),
                "--json".to_string(),
            ],
        )
    }

    /// Executes `bounty-studio lint --strict --json` against a disclosure draft JSON file.
    ///
    /// Accepts both `exit_code == 0` (clean) and `exit_code == 1` (lint findings emitted on stdout)
    /// whenever `stdout` is valid non-truncated JSON.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if `finding_path` fails validation, the CLI exits unexpectedly,
    /// stdout is truncated, or JSON output is malformed.
    pub async fn lint_strict(
        &self,
        finding_path: &Path,
        platform: Platform,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("bounty-studio finding_path", finding_path)?;
        let inv = self.build_lint_strict_spec(finding_path, platform);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout_allowing_exit_one(&out, self.tool_id())
    }

    /// Builds `bounty-studio manifest <finding> --verify <manifest> --attach <evidence> --root <root>`
    /// enforcing `--verify` as a VALUE flag (`#14 §4`).
    #[must_use]
    pub fn build_manifest_verify_spec(
        &self,
        finding_path: &Path,
        manifest_path: &Path,
        attachments: &[PathBuf],
        root_dir: &Path,
    ) -> BridgeInvocation {
        let mut args = vec![
            self.cli_script_path.display().to_string(),
            "manifest".to_string(),
            sanitize_flag_path(finding_path),
            "--verify".to_string(),
            sanitize_flag_path(manifest_path),
            "--root".to_string(),
            sanitize_flag_path(root_dir),
        ];
        for attach in attachments {
            args.push("--attach".to_string());
            args.push(sanitize_flag_path(attach));
        }
        BridgeInvocation::new(&self.node_bin, args)
    }
}

#[async_trait]
impl EcosystemBridge for BountyStudioBridge {
    fn tool_id(&self) -> &'static str {
        "bounty-report-studio"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !self.cli_script_path.is_file() {
            return AdapterStatus::Unavailable {
                reason: format!(
                    "bounty-studio.mjs not found at {}",
                    self.cli_script_path.display()
                ),
            };
        }
        let inv = BridgeInvocation::new(
            &self.node_bin,
            vec![
                self.cli_script_path.display().to_string(),
                "--version".to_string(),
            ],
        );
        match self.runner.run(&inv).await {
            Ok(out) if out.success() => AdapterStatus::Ready {
                location: self.cli_script_path.display().to_string(),
                version: extract_version_line(&out),
            },
            Ok(out) => AdapterStatus::Unavailable {
                reason: format!("bounty-studio --version exited {:?}", out.exit_code),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "cli_script_path": self.cli_script_path.display().to_string(),
            "mcp_script_present": self.mcp_script_path.is_file(),
            "web_studio_html_present": self.studio_html_path.is_file(),
        }))
    }
}

// ============================================================================
// PROOFRIG (Strictly Decoupled Private External CLI Check Only — publish=false)
// ============================================================================

/// Strictly decoupled, optional external CLI availability probe for `proofrig`.
///
/// Respects `proofrig`'s `publish = false` private status: embeds **zero** private source code,
/// catalogs, schemas, or regulatory data, and is never invoked in the core open-source bug bounty
/// pipeline.
#[derive(Clone)]
pub struct ProofrigBridge {
    binary_path: PathBuf,
    cargo_toml_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for ProofrigBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProofrigBridge")
            .field("binary_path", &self.binary_path)
            .field("private_decoupled", &true)
            .finish_non_exhaustive()
    }
}

impl ProofrigBridge {
    /// Creates a strictly decoupled [`ProofrigBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let root = suite_root.join("proofrig");
        Self {
            binary_path: root.join("target").join("release").join("proofrig"),
            cargo_toml_path: root.join("Cargo.toml"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a decoupled [`ProofrigBridge`] with explicit paths and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        binary_path: impl Into<PathBuf>,
        cargo_toml_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            binary_path: binary_path.into(),
            cargo_toml_path: cargo_toml_path.into(),
            runner,
        }
    }

    /// Always returns `true` — certifies zero private `proofrig` code or catalogs are embedded.
    #[must_use]
    pub const fn is_private_decoupled(&self) -> bool {
        true
    }

    /// Reads the `version` declared in `[package]` or `[workspace.package]` inside
    /// `proofrig/Cargo.toml` (if present) using a full TOML parser so inline `# comments`,
    /// `version_foo` keys, and dependency versions are ignored.
    #[must_use]
    pub fn manifest_version(&self) -> Option<String> {
        let meta = std::fs::metadata(&self.cargo_toml_path).ok()?;
        if !meta.is_file() || meta.len() > 1024 * 1024 {
            return None;
        }
        let text = std::fs::read_to_string(&self.cargo_toml_path).ok()?;
        let doc: toml::Value = toml::from_str(&text).ok()?;
        let version = doc
            .get("package")
            .and_then(|pkg| pkg.get("version"))
            .and_then(toml::Value::as_str)
            .or_else(|| {
                doc.get("workspace")
                    .and_then(|ws| ws.get("package"))
                    .and_then(|pkg| pkg.get("version"))
                    .and_then(toml::Value::as_str)
            })?;
        let trimmed = version.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

#[async_trait]
impl EcosystemBridge for ProofrigBridge {
    fn tool_id(&self) -> &'static str {
        "proofrig"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !is_executable_file(&self.binary_path) {
            let reason = if self.binary_path.is_file() {
                "optional private external proofrig binary is not executable (decoupled; core OSS pipeline unaffected)"
            } else {
                "optional private external proofrig binary absent (decoupled; core OSS pipeline unaffected)"
            };
            return AdapterStatus::Unavailable {
                reason: reason.to_string(),
            };
        }
        let inv = BridgeInvocation::new(&self.binary_path, vec!["--version".to_string()]);
        match self.runner.run(&inv).await {
            Ok(out) if out.success() => {
                let bin_ver = extract_version_line(&out);
                if let (Some(bv), Some(mv)) = (&bin_ver, self.manifest_version()) {
                    if !bv.contains(&mv) {
                        return AdapterStatus::DegradedNative {
                            reason: format!(
                                "decoupled private proofrig binary reports `{bv}` vs Cargo.toml `{mv}` (stale release build)"
                            ),
                        };
                    }
                }
                AdapterStatus::Ready {
                    location: self.binary_path.display().to_string(),
                    version: bin_ver,
                }
            }
            Ok(out) => AdapterStatus::DegradedNative {
                reason: format!(
                    "decoupled private proofrig --version exited {:?}",
                    out.exit_code
                ),
            },
            Err(err) => AdapterStatus::DegradedNative {
                reason: format!("decoupled private proofrig unavailable: {err}"),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "private_decoupled": true,
            "embedded_catalog": false,
            "manifest_version": self.manifest_version(),
        }))
    }
}

// ============================================================================
// Shared Version Probe Helper
// ============================================================================

async fn version_doctor(
    binary_path: &Path,
    runner: &dyn BridgeCommandRunner,
    name: &str,
) -> AdapterStatus {
    if !is_executable_file(binary_path) {
        let reason = if binary_path.is_file() {
            format!(
                "{name} release binary at {} is not executable",
                binary_path.display()
            )
        } else {
            format!(
                "{name} release binary not found at {}",
                binary_path.display()
            )
        };
        return AdapterStatus::Unavailable { reason };
    }
    let inv = BridgeInvocation::new(binary_path, vec!["--version".to_string()]);
    match runner.run(&inv).await {
        Ok(out) if out.success() => AdapterStatus::Ready {
            location: binary_path.display().to_string(),
            version: extract_version_line(&out),
        },
        Ok(out) => AdapterStatus::Unavailable {
            reason: format!("{name} --version exited {:?}", out.exit_code),
        },
        Err(err) => AdapterStatus::Unavailable {
            reason: err.to_string(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{BridgeOutput, MockBridgeRunner};

    #[tokio::test]
    async fn suite_bridges_cover_serve_userspace_debug_impls_and_doctor_error_paths() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let root = tmp.path();

        // 1. BulkheadBridge::build_serve_userspace_spec with ALL optional paths set + Debug.
        let bulkhead = BulkheadBridge::from_root(root);
        let spec = bulkhead.build_serve_userspace_spec(
            Some(Path::new("/etc/bulkhead.toml")),
            Some(Path::new("/run/trigger.sock")),
            Some(Path::new("/run/caplock.sock")),
        );
        assert!(spec
            .args
            .windows(2)
            .any(|w| w == ["--ebpf-mode", "userspace"]));
        assert!(spec
            .args
            .windows(2)
            .any(|w| w == ["--config", "/etc/bulkhead.toml"]));
        assert!(spec
            .args
            .windows(2)
            .any(|w| w == ["--trigger-sock", "/run/trigger.sock"]));
        assert!(spec
            .args
            .windows(2)
            .any(|w| w == ["--caplock-sock", "/run/caplock.sock"]));
        assert!(format!("{bulkhead:?}").contains("BulkheadBridge"));

        // 2. Exercise Debug impls on all suite bridges.
        let lazarus = crate::LazarusBridge::from_root(root);
        let ironforge = IronforgeBridge::from_root(root);
        let shearwall = ShearwallBridge::from_root(root);
        let caisson = CaissonBridge::from_root(root);
        let studio = BountyStudioBridge::from_root(root);
        let metamorph = MetamorphBridge::from_root(root);
        let proofrig = ProofrigBridge::from_root(root);
        assert!(format!("{lazarus:?}").contains("LazarusBridge"));
        assert!(format!("{ironforge:?}").contains("IronforgeBridge"));
        assert!(format!("{shearwall:?}").contains("ShearwallBridge"));
        assert!(format!("{caisson:?}").contains("CaissonBridge"));
        assert!(format!("{studio:?}").contains("BountyStudioBridge"));
        assert!(format!("{metamorph:?}").contains("MetamorphBridge"));
        assert!(format!("{proofrig:?}").contains("ProofrigBridge"));

        // 3. Exercise non-executable file, non-zero exit, and runner error in version_doctor & ProofrigBridge::doctor.
        let non_exec = root.join("tool_nonexec");
        std::fs::write(&non_exec, "#!/bin/sh\n").expect("write non_exec");
        let exec_bin = root.join("tool_exec");
        std::fs::write(&exec_bin, "#!/bin/sh\n").expect("write exec_bin");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644))
                .expect("chmod 644");
            std::fs::set_permissions(&exec_bin, std::fs::Permissions::from_mode(0o755))
                .expect("chmod 755");
        }
        let mock = Arc::new(MockBridgeRunner::new());
        let st_nonexec = version_doctor(&non_exec, mock.as_ref(), "demo").await;
        #[cfg(unix)]
        assert!(matches!(
            st_nonexec,
            AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
        ));

        mock.push_output(BridgeOutput {
            exit_code: Some(2),
            stdout: String::new(),
            stderr: "err".into(),
            ..BridgeOutput::default()
        });
        assert!(matches!(
            version_doctor(&exec_bin, mock.as_ref(), "demo").await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("exited")
        ));

        mock.push_unavailable("spawn failed");
        assert!(matches!(
            version_doctor(&exec_bin, mock.as_ref(), "demo").await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("spawn failed")
        ));

        // ProofrigBridge doctor: non-exec, non-zero exit, runner error, and workspace.package manifest version!
        let cargo_toml = root.join("Cargo.toml");
        std::fs::write(&cargo_toml, "[workspace.package]\nversion = \"2.3.4\"\n")
            .expect("write cargo toml");
        let pr_nonexec = ProofrigBridge::with_runner(&non_exec, &cargo_toml, mock.clone());
        #[cfg(unix)]
        assert!(matches!(
            pr_nonexec.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("not executable")
        ));
        assert_eq!(pr_nonexec.manifest_version().as_deref(), Some("2.3.4"));

        let pr_exec = ProofrigBridge::with_runner(&exec_bin, &cargo_toml, mock.clone());
        mock.push_output(BridgeOutput {
            exit_code: Some(1),
            stdout: String::new(),
            stderr: "bad".into(),
            ..BridgeOutput::default()
        });
        assert!(matches!(
            pr_exec.doctor().await,
            AdapterStatus::DegradedNative { ref reason } if reason.contains("exited")
        ));

        mock.push_unavailable("missing");
        assert!(matches!(
            pr_exec.doctor().await,
            AdapterStatus::DegradedNative { ref reason } if reason.contains("unavailable")
        ));
    }
}
