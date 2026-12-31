//! Zero-Auto-Submission Coordinated Vulnerability Disclosure (CVD) Handoff Pipeline.
//!
//! Invokes the local offline `bounty-report-studio` CLI (`bounty-studio.mjs`) through the
//! full cryptographic packaging and verification pipeline:
//! `import-sarif` -> `redact --json-report` -> `lint --strict --json` ->
//! `manifest --attach --root` -> `manifest --verify <manifest.json> --attach --root` ->
//! `render --format md --strict-redact`.
//!
//! Hard safety invariants:
//! - Maps all [`Platform`] variants via [`Platform::bounty_studio_adapter`] so unsupported
//!   platform slugs never crash CLI execution (`#14 §4`).
//! - Verifies the [`EvidenceBundleV1`] Merkle v2 + Ed25519 signature BEFORE packaging.
//! - Runs child `node` processes with a stripped minimal environment (`env_clear()`) so zero
//!   platform tokens can ever be inherited or accessed.
//! - Contains ZERO submission HTTP clients, ZERO platform submission endpoints, and halts
//!   unconditionally at [`FindingStatus::PendingHumanReview`].

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use ed25519_dalek::VerifyingKey;
use lodestone_core::{AdapterStatus, EvidenceBundleV1, EvidenceError, FindingStatus, Platform};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::merkle::verify_evidence_bundle;
use crate::sarif::{emit_sarif_json, scrub_for_disclosure, SarifExportOptions};

/// Default relative fallback path to the sibling `bounty-report-studio` CLI script.
pub const DEFAULT_BOUNTY_STUDIO_CLI: &str = "../bounty-report-studio/cli/bounty-studio.mjs";

/// Hard per-stream output capture cap (`2 MiB`) for `bounty-report-studio` CLI steps so a
/// misbehaving child process cannot exhaust pod memory.
pub const MAX_CVD_STEP_OUTPUT_BYTES: u64 = 2 * 1024 * 1024;

/// Discovers the sibling `bounty-report-studio` CLI script dynamically via:
/// 1. `BOUNTY_STUDIO_CLI` environment variable (when non-empty and non-whitespace).
/// 2. `LODESTONE_SUITE_ROOT/bounty-report-studio/cli/bounty-studio.mjs` (when non-empty and non-whitespace).
/// 3. Ancestor probe (`1..=4` levels up from current working directory or executable).
/// 4. Fallback to [`DEFAULT_BOUNTY_STUDIO_CLI`].
#[must_use]
pub fn discover_default_bounty_studio_cli() -> PathBuf {
    discover_bounty_studio_cli_with(
        std::env::var_os("BOUNTY_STUDIO_CLI"),
        std::env::var_os("LODESTONE_SUITE_ROOT"),
    )
}

fn discover_bounty_studio_cli_with(
    explicit_cli: Option<std::ffi::OsString>,
    suite_root: Option<std::ffi::OsString>,
) -> PathBuf {
    if let Some(explicit) = explicit_cli.filter(|v| !v.to_string_lossy().trim().is_empty()) {
        return PathBuf::from(explicit);
    }
    if let Some(suite) = suite_root.filter(|v| !v.to_string_lossy().trim().is_empty()) {
        return PathBuf::from(suite)
            .join("bounty-report-studio")
            .join("cli")
            .join("bounty-studio.mjs");
    }
    let rel = Path::new("bounty-report-studio")
        .join("cli")
        .join("bounty-studio.mjs");
    for base in [
        std::env::current_dir().ok(),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
    ]
    .into_iter()
    .flatten()
    {
        let mut cursor = base.as_path();
        for _ in 0..=4 {
            let cand = cursor.join(&rel);
            if cand.is_file() {
                return cand;
            }
            let Some(parent) = cursor.parent() else {
                break;
            };
            cursor = parent;
        }
    }
    PathBuf::from(DEFAULT_BOUNTY_STUDIO_CLI)
}

/// Compile-time attestation that automated platform submission is unconditionally forbidden.
pub const ZERO_AUTO_SUBMISSION_ENFORCED: bool = true;

/// Configuration for [`CvdHandoffPipeline`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CvdPipelineConfig {
    /// Path or executable name for Node.js (`>= 18`, default `"node"`).
    pub node_binary: PathBuf,
    /// Path to `bounty-studio.mjs`.
    pub bounty_studio_cli: PathBuf,
    /// Hard wall-clock timeout per CLI invocation step (default `30s`).
    pub step_timeout: Duration,
    /// Enforce `--strict` on `bounty-studio lint` (default `true`).
    pub require_strict_lint: bool,
    /// Permit packaging `DisputedNeedsHumanReview` dossiers for manual review (default `false`).
    pub allow_disputed_packaging: bool,
}

impl Default for CvdPipelineConfig {
    fn default() -> Self {
        Self {
            node_binary: PathBuf::from("node"),
            bounty_studio_cli: discover_default_bounty_studio_cli(),
            step_timeout: Duration::from_secs(30),
            require_strict_lint: true,
            allow_disputed_packaging: false,
        }
    }
}

/// Schema validation block returned by `bounty-studio lint --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BountyStudioSchemaCheck {
    /// True if the report passed `report.schema.json` validation.
    pub valid: bool,
    /// Schema validation error strings (empty when valid).
    #[serde(default)]
    pub errors: Vec<String>,
}

/// Individual advisory or blocker reported by `bounty-studio lint --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BountyStudioLintFinding {
    /// Severity level (`"err"` or `"warn"`).
    pub lvl: String,
    /// Machine-readable lint code.
    pub code: String,
    /// Human-readable message.
    pub msg: String,
}

/// Parsed JSON output of `bounty-studio lint --strict --json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BountyStudioLintResult {
    /// Schema validation summary.
    pub schema: BountyStudioSchemaCheck,
    /// Target `bounty-report-studio` adapter ID.
    pub program: String,
    /// Display name of the target program adapter.
    pub program_name: String,
    /// True if zero blocker errors were detected.
    pub passed: bool,
    /// True if zero errors AND zero warnings were detected.
    pub strict_passed: bool,
    /// Blocker error count.
    pub err_count: usize,
    /// Warning count.
    pub warn_count: usize,
    /// Readiness score percentage (`0..=100`).
    pub readiness: u32,
    /// Detailed lint items (empty on clean strict pass).
    #[serde(default)]
    pub findings: Vec<BountyStudioLintFinding>,
}

/// Parsed JSON output of `bounty-studio manifest --verify <manifest.json> --attach --root`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BountyStudioManifestVerifyResult {
    /// True iff all canonical report, PoC, and attachment SHA-256 hashes matched.
    pub valid: bool,
    /// List of mismatch diagnostics (empty when valid).
    #[serde(default)]
    pub mismatches: Vec<String>,
    /// Deterministic bundle digest computed by `bounty-report-studio`.
    pub computed_bundle_digest: String,
}

/// Audit record for a single CLI step in the CVD handoff pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CvdStepAudit {
    /// Pipeline step label (e.g., `"import-sarif"`, `"redact"`, `"lint"`, `"manifest"`, `"manifest-verify"`, `"render"`).
    pub step: String,
    /// Process exit status code (`0` on success).
    pub exit_code: i32,
    /// Bounded stderr summary from the CLI step.
    pub stderr_summary: String,
}

/// Final human-review disclosure package produced by [`CvdHandoffPipeline::package_for_human_review`].
///
/// Strictly enforces [`FindingStatus::PendingHumanReview`] and `auto_submitted == false`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CvdHandoffPackage {
    /// Canonical finding deduplication key.
    pub finding_key: String,
    /// Owning program identifier.
    pub program_id: String,
    /// Source platform enum.
    pub platform: Platform,
    /// Registered `bounty-report-studio` adapter ID (`Platform::bounty_studio_adapter`).
    pub platform_adapter: String,
    /// Hard-halted finding status (always [`FindingStatus::PendingHumanReview`]).
    pub final_status: FindingStatus,
    /// Always `false` — LODESTONE never auto-submits reports to bug bounty platforms.
    pub auto_submitted: bool,
    /// Root output directory holding all packaged disclosure artifacts.
    pub output_dir: PathBuf,
    /// Path to emitted OASIS SARIF 2.1.0 file.
    pub sarif_path: PathBuf,
    /// Path to imported `bounty-report-studio` finding draft JSON.
    pub draft_path: PathBuf,
    /// Path to deterministically redacted finding draft JSON.
    pub redacted_draft_path: PathBuf,
    /// Path to sealed [`EvidenceBundleV1`] JSON attached to the manifest.
    pub evidence_bundle_path: PathBuf,
    /// Path to verified `bounty-report-studio` SHA-256 evidence manifest JSON.
    pub manifest_path: PathBuf,
    /// Path to final `--strict-redact` rendered Markdown disclosure dossier.
    pub markdown_dossier_path: PathBuf,
    /// Verified RFC 6962 Merkle v2 BLAKE3 root from the sealed evidence bundle.
    pub bundle_merkle_root_blake3: String,
    /// Verified RFC 6962 Merkle v2 SHA-256 root from the sealed evidence bundle.
    pub bundle_merkle_root_sha256: String,
    /// Parsed `bounty-studio lint --strict --json` result.
    pub lint_result: BountyStudioLintResult,
    /// Parsed `bounty-studio manifest --verify` result.
    pub manifest_verification: BountyStudioManifestVerifyResult,
    /// Ordered step-by-step audit trail for all 6 CLI executions.
    pub step_audit: Vec<CvdStepAudit>,
}

/// Zero-Auto-Submission CVD handoff orchestrator wrapping local `bounty-report-studio`.
#[derive(Debug, Clone)]
pub struct CvdHandoffPipeline {
    config: CvdPipelineConfig,
}

impl Default for CvdHandoffPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl CvdHandoffPipeline {
    /// Creates a [`CvdHandoffPipeline`] pointing at [`DEFAULT_BOUNTY_STUDIO_CLI`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(CvdPipelineConfig::default())
    }

    /// Creates a [`CvdHandoffPipeline`] with explicit configuration.
    #[must_use]
    pub const fn with_config(config: CvdPipelineConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`CvdPipelineConfig`].
    #[must_use]
    pub const fn config(&self) -> &CvdPipelineConfig {
        &self.config
    }

    /// Non-destructive availability check for `lodestone doctor`.
    pub async fn check_readiness(&self) -> AdapterStatus {
        if !self.config.bounty_studio_cli.is_file() {
            return AdapterStatus::Unavailable {
                reason: format!(
                    "bounty-report-studio CLI not found at {}",
                    self.config.bounty_studio_cli.display()
                ),
            };
        }
        match self
            .run_studio_step("version", &["--version".to_owned()])
            .await
        {
            Ok((stdout, _)) => AdapterStatus::Ready {
                location: self.config.bounty_studio_cli.display().to_string(),
                version: Some(stdout.trim().to_owned()),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    /// Packages a cryptographically verified [`EvidenceBundleV1`] into a complete, strictly
    /// redacted, manifest-verified human-review disclosure dossier via `bounty-report-studio`.
    ///
    /// Executes all 6 CLI stages in sequence:
    /// 1. `import-sarif`
    /// 2. `redact --json-report`
    /// 3. `lint --strict --json`
    /// 4. `manifest --attach --root`
    /// 5. `manifest --verify <manifest.json> --attach --root`
    /// 6. `render --format md --strict-redact`
    ///
    /// Enforces hard halt at [`FindingStatus::PendingHumanReview`] with zero network or
    /// platform submission calls.
    ///
    /// # Errors
    /// Returns:
    /// - [`EvidenceError::IntegrityFailed`] if `bundle` fails offline Merkle v2 + Ed25519 verification.
    /// - [`EvidenceError::PackagingFailed`] if the finding is ineligible, CLI is missing, or any
    ///   `bounty-report-studio` step exits non-zero.
    /// - [`EvidenceError::Io`] on filesystem I/O failures.
    pub async fn package_for_human_review(
        &self,
        bundle: &EvidenceBundleV1,
        expected_pubkey: Option<&VerifyingKey>,
        sarif_options: &SarifExportOptions,
        output_dir: &Path,
    ) -> Result<CvdHandoffPackage, EvidenceError> {
        // 1. Fail-closed cryptographic verification BEFORE packaging any dossier.
        let verified = verify_evidence_bundle(bundle, expected_pubkey)?;

        // 2. Enforce finding verification eligibility (never package unverified/noise hits).
        match bundle.finding.status {
            FindingStatus::Corroborated | FindingStatus::PendingHumanReview => {}
            FindingStatus::DisputedNeedsHumanReview if self.config.allow_disputed_packaging => {}
            other => {
                return Err(EvidenceError::PackagingFailed(format!(
                    "finding `{}` in status `{other:?}` is not eligible for CVD disclosure packaging",
                    bundle.finding_key
                )));
            }
        }

        if !self.config.bounty_studio_cli.is_file() {
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-report-studio CLI not found at `{}`",
                self.config.bounty_studio_cli.display()
            )));
        }

        // 3. Prepare canonicalized output directory (required for `--root` path-traversal guard).
        tokio::fs::create_dir_all(output_dir).await?;
        let canonical_root = tokio::fs::canonicalize(output_dir).await?;

        let sarif_path = canonical_root.join("finding.sarif");
        let draft_path = canonical_root.join("draft.json");
        let redacted_draft_path = canonical_root.join("draft.redacted.json");
        let evidence_bundle_path = canonical_root.join("evidence_bundle.json");
        let manifest_path = canonical_root.join("evidence.manifest.json");
        let markdown_dossier_path = canonical_root.join("disclosure_dossier.md");

        let platform_adapter = bundle.finding.platform.bounty_studio_adapter().to_owned();

        // Write sealed evidence bundle (attached to SHA-256 manifest) and OASIS SARIF 2.1.0.
        let bundle_json = serde_json::to_string_pretty(bundle)
            .map_err(|e| EvidenceError::Core(lodestone_core::CoreError::Json(e)))?;
        tokio::fs::write(&evidence_bundle_path, format!("{bundle_json}\n")).await?;

        let mut finding_for_sarif = bundle.finding.clone();
        finding_for_sarif.status = FindingStatus::PendingHumanReview;

        let mut effective_sarif_opts = sarif_options.clone();
        effective_sarif_opts.merkle_roots_by_finding_key.insert(
            finding_for_sarif.finding_key.clone(),
            (
                verified.merkle_root_blake3.clone(),
                verified.merkle_root_sha256.clone(),
            ),
        );
        let sarif_json = emit_sarif_json(&[finding_for_sarif], &effective_sarif_opts)?;
        tokio::fs::write(&sarif_path, sarif_json).await?;

        let mut step_audit = Vec::with_capacity(6);

        // Step 1: import-sarif
        let (_, audit_import) = self
            .run_studio_step(
                "import-sarif",
                &[
                    "import-sarif".into(),
                    path_str(&sarif_path)?,
                    "--program".into(),
                    platform_adapter.clone(),
                    "--redact".into(),
                    "-o".into(),
                    path_str(&draft_path)?,
                ],
            )
            .await?;
        step_audit.push(audit_import);

        // Step 2: redact --json-report
        let (_, audit_redact) = self
            .run_studio_step(
                "redact",
                &[
                    "redact".into(),
                    path_str(&draft_path)?,
                    "--json-report".into(),
                    "-o".into(),
                    path_str(&redacted_draft_path)?,
                ],
            )
            .await?;
        step_audit.push(audit_redact);

        // Step 3: lint --strict --json
        let mut lint_args = vec![
            "lint".into(),
            path_str(&redacted_draft_path)?,
            "--program".into(),
            platform_adapter.clone(),
            "--json".into(),
        ];
        if self.config.require_strict_lint {
            lint_args.push("--strict".into());
        }
        let (lint_stdout, audit_lint) = self.run_studio_step("lint", &lint_args).await?;
        let mut lint_result: BountyStudioLintResult =
            serde_json::from_str(&lint_stdout).map_err(|e| {
                EvidenceError::PackagingFailed(format!(
                    "failed parsing bounty-studio lint JSON: {}",
                    scrub_for_disclosure(&e.to_string())
                ))
            })?;
        for err_msg in &mut lint_result.schema.errors {
            *err_msg = scrub_for_disclosure(err_msg);
        }
        for finding in &mut lint_result.findings {
            finding.msg = scrub_for_disclosure(&finding.msg);
        }
        if !lint_result.schema.valid || !lint_result.passed {
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-studio lint failed (schema_valid={}, err_count={})",
                lint_result.schema.valid, lint_result.err_count
            )));
        }
        if self.config.require_strict_lint && !lint_result.strict_passed {
            let scrubbed_findings = scrub_for_disclosure(&format!("{:?}", lint_result.findings));
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-studio strict lint failed (warn_count={}, findings={scrubbed_findings})",
                lint_result.warn_count
            )));
        }
        step_audit.push(audit_lint);

        // Step 4: manifest --attach --root
        let (_, audit_manifest) = self
            .run_studio_step(
                "manifest",
                &[
                    "manifest".into(),
                    path_str(&redacted_draft_path)?,
                    "--attach".into(),
                    path_str(&evidence_bundle_path)?,
                    "--root".into(),
                    path_str(&canonical_root)?,
                    "-o".into(),
                    path_str(&manifest_path)?,
                ],
            )
            .await?;
        step_audit.push(audit_manifest);

        // Step 5: manifest --verify <manifest.json> --attach --root
        let (verify_stdout, audit_verify) = self
            .run_studio_step(
                "manifest-verify",
                &[
                    "manifest".into(),
                    path_str(&redacted_draft_path)?,
                    "--verify".into(),
                    path_str(&manifest_path)?,
                    "--attach".into(),
                    path_str(&evidence_bundle_path)?,
                    "--root".into(),
                    path_str(&canonical_root)?,
                ],
            )
            .await?;
        let mut manifest_verification: BountyStudioManifestVerifyResult =
            serde_json::from_str(&verify_stdout).map_err(|e| {
                EvidenceError::PackagingFailed(format!(
                    "failed parsing bounty-studio manifest --verify JSON: {}",
                    scrub_for_disclosure(&e.to_string())
                ))
            })?;
        for mismatch in &mut manifest_verification.mismatches {
            *mismatch = scrub_for_disclosure(mismatch);
        }
        if !manifest_verification.valid || !manifest_verification.mismatches.is_empty() {
            let scrubbed_mismatches =
                scrub_for_disclosure(&format!("{:?}", manifest_verification.mismatches));
            return Err(EvidenceError::IntegrityFailed(format!(
                "bounty-studio manifest verification failed: {scrubbed_mismatches}"
            )));
        }
        step_audit.push(audit_verify);

        // Step 6: render --format md --strict-redact
        let (_, audit_render) = self
            .run_studio_step(
                "render",
                &[
                    "render".into(),
                    path_str(&redacted_draft_path)?,
                    "--program".into(),
                    platform_adapter.clone(),
                    "--format".into(),
                    "md".into(),
                    "--strict-redact".into(),
                    "-o".into(),
                    path_str(&markdown_dossier_path)?,
                ],
            )
            .await?;
        step_audit.push(audit_render);

        let md_meta = tokio::fs::metadata(&markdown_dossier_path).await?;
        if md_meta.len() == 0 {
            return Err(EvidenceError::PackagingFailed(
                "rendered Markdown disclosure dossier is empty".into(),
            ));
        }

        // Hard halt: NEVER submit; always finalize at FindingStatus::PendingHumanReview.
        const { assert!(ZERO_AUTO_SUBMISSION_ENFORCED) };
        Ok(CvdHandoffPackage {
            finding_key: bundle.finding_key.clone(),
            program_id: bundle.program_id.clone(),
            platform: bundle.finding.platform,
            platform_adapter,
            final_status: FindingStatus::PendingHumanReview,
            auto_submitted: false,
            output_dir: canonical_root,
            sarif_path,
            draft_path,
            redacted_draft_path,
            evidence_bundle_path,
            manifest_path,
            markdown_dossier_path,
            bundle_merkle_root_blake3: verified.merkle_root_blake3,
            bundle_merkle_root_sha256: verified.merkle_root_sha256,
            lint_result,
            manifest_verification,
            step_audit,
        })
    }

    async fn run_studio_step(
        &self,
        step_name: &str,
        args: &[String],
    ) -> Result<(String, CvdStepAudit), EvidenceError> {
        let mut cmd = Command::new(&self.config.node_binary);
        cmd.arg(&self.config.bounty_studio_cli);
        cmd.args(args);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);

        // Strip all ambient environment variables (prevents leaking any platform API tokens).
        cmd.env_clear();
        for safe_var in ["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"] {
            if let Ok(val) = std::env::var(safe_var) {
                cmd.env(safe_var, val);
            }
        }

        let mut child = cmd.spawn().map_err(EvidenceError::Io)?;
        let pgid = child.id();

        let Some(stdout_pipe) = child.stdout.take() else {
            reap_studio_child(&mut child, pgid).await;
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-studio step `{step_name}` failed to attach stdout pipe"
            )));
        };
        let Some(stderr_pipe) = child.stderr.take() else {
            reap_studio_child(&mut child, pgid).await;
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-studio step `{step_name}` failed to attach stderr pipe"
            )));
        };

        let run_fut = async {
            let (out_res, err_res, wait_res) = tokio::join!(
                read_capped_and_drain(stdout_pipe, MAX_CVD_STEP_OUTPUT_BYTES),
                read_capped_and_drain(stderr_pipe, MAX_CVD_STEP_OUTPUT_BYTES),
                child.wait(),
            );
            let out_bytes = out_res?;
            let err_bytes = err_res?;
            let status = wait_res?;
            Ok::<_, std::io::Error>((out_bytes, err_bytes, status))
        };

        let (out_bytes, err_bytes, status) =
            match tokio::time::timeout(self.config.step_timeout, run_fut).await {
                Ok(Ok(tuple)) => tuple,
                Ok(Err(io_err)) => {
                    reap_studio_child(&mut child, pgid).await;
                    return Err(EvidenceError::Io(io_err));
                }
                Err(_) => {
                    reap_studio_child(&mut child, pgid).await;
                    return Err(EvidenceError::PackagingFailed(format!(
                        "bounty-studio step `{step_name}` timed out after {:?}",
                        self.config.step_timeout
                    )));
                }
            };

        let exit_code = status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out_bytes).into_owned();
        let stderr = String::from_utf8_lossy(&err_bytes).into_owned();
        let scrubbed_stderr = scrub_for_disclosure(&stderr);
        let stderr_summary = truncate_str(&scrubbed_stderr, 2048);

        if exit_code != 0 {
            let scrubbed_stdout = scrub_for_disclosure(&stdout);
            return Err(EvidenceError::PackagingFailed(format!(
                "bounty-studio step `{step_name}` exited with code {exit_code}: {stderr_summary} {}",
                truncate_str(&scrubbed_stdout, 1024)
            )));
        }

        Ok((
            stdout,
            CvdStepAudit {
                step: step_name.to_owned(),
                exit_code,
                stderr_summary,
            },
        ))
    }
}

async fn read_capped_and_drain<R>(mut reader: R, max_bytes: u64) -> std::io::Result<Vec<u8>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut buf = Vec::new();
    {
        let mut limited = (&mut reader).take(max_bytes);
        limited.read_to_end(&mut buf).await?;
    }
    // Drain any excess bytes in O(1) memory so the child cannot deadlock on a full pipe buffer.
    let _ = tokio::io::copy(&mut reader, &mut tokio::io::sink()).await;
    Ok(buf)
}

async fn reap_studio_child(child: &mut tokio::process::Child, pgid: Option<u32>) {
    if let Some(pid) = pgid {
        kill_process_group_safe(pid).await;
    }
    let _ = child.kill().await;
    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
}

async fn kill_process_group_safe(pgid: u32) {
    #[cfg(unix)]
    {
        if pgid == 0 {
            return;
        }
        let target = format!("-{pgid}");
        if let Ok(mut cmd) = Command::new("kill")
            .args(["-KILL", "--", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
        {
            let _ = tokio::time::timeout(Duration::from_millis(500), cmd.wait()).await;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pgid;
    }
}

fn path_str(path: &Path) -> Result<String, EvidenceError> {
    path.to_str().map(ToOwned::to_owned).ok_or_else(|| {
        EvidenceError::PackagingFailed(format!("non-UTF-8 path: {}", path.display()))
    })
}

fn truncate_str(s: &str, max_bytes: usize) -> String {
    let trimmed = s.trim();
    if trimmed.len() <= max_bytes {
        return trimmed.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    trimmed[..end].to_owned()
}

#[cfg(test)]
mod tests {
    use lodestone_core::{Finding, FindingSeverity};
    use tempfile::TempDir;

    use super::*;
    use crate::merkle::{generate_signing_key, seal_evidence_bundle, RawEvidenceArtifact};

    fn sample_finding(status: FindingStatus) -> Finding {
        Finding {
            finding_key: "a".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/v1/export".into(),
            rule_id: "bola-export-read".into(),
            matcher_name: "owner_canary".into(),
            title: "Cross-Tenant Export Access in Reporting API".into(),
            severity: FindingSeverity::High,
            status,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".into()),
            cvss_score: Some(6.5),
            redacted_evidence: "verified differential replay evidence".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_010,
        }
    }

    #[test]
    fn cvd_config_defaults_and_zero_auto_submission_invariant() {
        const { assert!(ZERO_AUTO_SUBMISSION_ENFORCED) };
        let def = CvdPipelineConfig::default();
        assert_eq!(def.node_binary, PathBuf::from("node"));
        assert_eq!(def.bounty_studio_cli, discover_default_bounty_studio_cli());
        assert!(def
            .bounty_studio_cli
            .ends_with("bounty-report-studio/cli/bounty-studio.mjs"));
        assert!(def.require_strict_lint);
        assert!(!def.allow_disputed_packaging);

        let custom = CvdPipelineConfig {
            step_timeout: Duration::from_secs(5),
            allow_disputed_packaging: true,
            ..CvdPipelineConfig::default()
        };
        let pipeline = CvdHandoffPipeline::with_config(custom.clone());
        assert_eq!(pipeline.config(), &custom);
    }

    #[test]
    fn truncate_str_preserves_multibyte_utf8_char_boundaries() {
        assert_eq!(truncate_str("  hello  ", 10), "hello");
        assert_eq!(truncate_str("abcdef", 3), "abc");
        assert_eq!(truncate_str("abcdef", 0), "");

        // 4-byte emoji (🚀 = 4 bytes) and 3-byte CJK (中 = 3 bytes) and 2-byte é (2 bytes).
        let emoji = "a🚀b"; // bytes: [a(1), 🚀(4), b(1)] = 6 bytes
        assert_eq!(truncate_str(emoji, 1), "a");
        assert_eq!(truncate_str(emoji, 2), "a");
        assert_eq!(truncate_str(emoji, 4), "a");
        assert_eq!(truncate_str(emoji, 5), "a🚀");
        assert_eq!(truncate_str(emoji, 6), "a🚀b");

        let cjk = "中文测试"; // 12 bytes
        assert_eq!(truncate_str(cjk, 2), "");
        assert_eq!(truncate_str(cjk, 3), "中");
        assert_eq!(truncate_str(cjk, 5), "中");
        assert_eq!(truncate_str(cjk, 6), "中文");

        let latin = "café"; // c(1), a(1), f(1), é(2) = 5 bytes
        assert_eq!(truncate_str(latin, 4), "caf");
        assert_eq!(truncate_str(latin, 5), "café");
    }

    #[tokio::test]
    async fn check_readiness_handles_missing_and_failing_cli_gracefully() {
        let missing = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: PathBuf::from("/nonexistent/lodestone/bounty-studio.mjs"),
            ..CvdPipelineConfig::default()
        });
        let status = missing.check_readiness().await;
        assert!(matches!(status, AdapterStatus::Unavailable { .. }));

        // Existing CLI script that exits non-zero.
        let tmp = TempDir::new().expect("tempdir");
        let bad_script = tmp.path().join("bad-cli.mjs");
        std::fs::write(&bad_script, "console.error('boom'); process.exit(42);").expect("write");
        let failing = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: bad_script,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let status2 = failing.check_readiness().await;
        assert!(matches!(status2, AdapterStatus::Unavailable { .. }));
    }

    #[tokio::test]
    async fn package_rejects_non_corroborated_statuses_tampered_bundles_and_failing_or_slow_cli() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let artifacts = vec![RawEvidenceArtifact {
            name: "evidence.txt".into(),
            media_type: "text/plain".into(),
            content: "verified replay body".into(),
        }];
        let tmp = TempDir::new().expect("tempdir");

        // 1. Non-corroborated statuses rejected before touching CLI.
        let pipeline = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: PathBuf::from("/nonexistent/bounty-studio.mjs"),
            allow_disputed_packaging: false,
            ..CvdPipelineConfig::default()
        });
        for rejected_status in [
            FindingStatus::Candidate,
            FindingStatus::DisputedNeedsHumanReview,
            FindingStatus::TransientOrFalsePositive,
            FindingStatus::SuppressedNoise,
        ] {
            let f = sample_finding(rejected_status);
            let bundle = seal_evidence_bundle(&f, &artifacts, &sk).expect("seal");
            let err = pipeline
                .package_for_human_review(
                    &bundle,
                    Some(&vk),
                    &SarifExportOptions::default(),
                    tmp.path(),
                )
                .await
                .expect_err("non-corroborated status must fail closed");
            assert!(
                matches!(err, EvidenceError::PackagingFailed(ref msg) if msg.contains("not eligible")),
                "expected eligibility error for {rejected_status:?}, got {err:?}"
            );
        }

        // 2. DisputedNeedsHumanReview passes eligibility when allow_disputed_packaging=true
        //    and fails on missing CLI instead of status rejection.
        let allow_disputed = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: PathBuf::from("/nonexistent/bounty-studio.mjs"),
            allow_disputed_packaging: true,
            ..CvdPipelineConfig::default()
        });
        let disputed_bundle = seal_evidence_bundle(
            &sample_finding(FindingStatus::DisputedNeedsHumanReview),
            &artifacts,
            &sk,
        )
        .expect("seal disputed");
        let err = allow_disputed
            .package_for_human_review(
                &disputed_bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                tmp.path(),
            )
            .await
            .expect_err("missing cli should fail");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref msg) if msg.contains("not found"))
        );

        // 3. Tampered bundle rejected with IntegrityFailed before packaging.
        let mut tampered = seal_evidence_bundle(
            &sample_finding(FindingStatus::Corroborated),
            &artifacts,
            &sk,
        )
        .expect("seal");
        tampered.finding.title.push('!');
        let err_tamper = pipeline
            .package_for_human_review(
                &tampered,
                Some(&vk),
                &SarifExportOptions::default(),
                tmp.path(),
            )
            .await
            .expect_err("tampered bundle must fail closed");
        assert!(matches!(err_tamper, EvidenceError::IntegrityFailed(_)));

        // 4. Failing CLI script returns PackagingFailed with exit code summary.
        let bad_script = tmp.path().join("fail-step.mjs");
        std::fs::write(
            &bad_script,
            "console.error('step failed'); process.exit(7);",
        )
        .expect("write");
        let failing_pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: bad_script,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let good_bundle = seal_evidence_bundle(
            &sample_finding(FindingStatus::Corroborated),
            &artifacts,
            &sk,
        )
        .expect("seal");
        let out_dir = tmp.path().join("out_fail");
        let err_step = failing_pipe
            .package_for_human_review(
                &good_bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &out_dir,
            )
            .await
            .expect_err("failing CLI must error");
        assert!(
            matches!(err_step, EvidenceError::PackagingFailed(ref msg) if msg.contains("exited with code 7"))
        );

        // 5. Slow CLI step enforces timeout cleanly without hanging.
        let slow_script = tmp.path().join("slow-step.mjs");
        std::fs::write(&slow_script, "setTimeout(() => {}, 5000);").expect("write");
        let slow_pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: slow_script,
            step_timeout: Duration::from_millis(120),
            ..CvdPipelineConfig::default()
        });
        let out_dir_slow = tmp.path().join("out_slow");
        let err_timeout = slow_pipe
            .package_for_human_review(
                &good_bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &out_dir_slow,
            )
            .await
            .expect_err("slow CLI must time out");
        assert!(
            matches!(err_timeout, EvidenceError::PackagingFailed(ref msg) if msg.contains("timed out"))
        );
    }

    #[tokio::test]
    async fn cvd_allows_pending_human_review_eligibility_and_dto_serde_roundtrips() {
        // PendingHumanReview passes eligibility and reaches missing-CLI check.
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let f = sample_finding(FindingStatus::PendingHumanReview);
        let bundle = seal_evidence_bundle(
            &f,
            &[RawEvidenceArtifact {
                name: "proof.txt".into(),
                media_type: "text/plain".into(),
                content: "verified".into(),
            }],
            &sk,
        )
        .expect("seal");
        let pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: PathBuf::from("/nonexistent/bounty-studio.mjs"),
            ..CvdPipelineConfig::default()
        });
        let tmp = TempDir::new().expect("tmp");
        let err = pipe
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                tmp.path(),
            )
            .await
            .expect_err("missing cli");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref msg) if msg.contains("not found"))
        );

        // Serde roundtrip of CVD audit/lint/manifest DTOs.
        let lint = BountyStudioLintResult {
            schema: BountyStudioSchemaCheck {
                valid: true,
                errors: vec![],
            },
            program: "hackerone".into(),
            program_name: "HackerOne".into(),
            passed: true,
            strict_passed: true,
            err_count: 0,
            warn_count: 0,
            readiness: 100,
            findings: vec![],
        };
        let encoded = serde_json::to_string(&lint).expect("ser");
        let decoded: BountyStudioLintResult = serde_json::from_str(&encoded).expect("de");
        assert_eq!(decoded, lint);
    }

    #[test]
    fn discover_bounty_studio_cli_rejects_whitespace_only_env_vars() {
        let resolved = discover_bounty_studio_cli_with(
            Some(std::ffi::OsString::from("   \t\n  ")),
            Some(std::ffi::OsString::from("   ")),
        );
        let rendered = resolved.to_string_lossy();
        assert!(
            !rendered.starts_with(' '),
            "whitespace-only env vars must fall back cleanly, got `{rendered}`"
        );
        assert!(
            rendered.ends_with("bounty-report-studio/cli/bounty-studio.mjs"),
            "expected fallback CLI path, got `{rendered}`"
        );

        let explicit = discover_bounty_studio_cli_with(
            Some(std::ffi::OsString::from("/opt/custom/bounty-studio.mjs")),
            Some(std::ffi::OsString::from("   ")),
        );
        assert_eq!(explicit, PathBuf::from("/opt/custom/bounty-studio.mjs"));

        let from_suite = discover_bounty_studio_cli_with(
            Some(std::ffi::OsString::from("  ")),
            Some(std::ffi::OsString::from("/opt/suite")),
        );
        assert_eq!(
            from_suite,
            PathBuf::from("/opt/suite/bounty-report-studio/cli/bounty-studio.mjs")
        );
    }

    #[tokio::test]
    async fn run_studio_step_caps_output_scrubs_secrets_and_kills_process_group_on_timeout() {
        let tmp = TempDir::new().expect("tempdir");

        // 1. Cap >2 MiB stdout and stderr without OOM or pipe deadlock, AND scrub secrets from
        //    CvdStepAudit.stderr_summary on success.
        let noisy_script = tmp.path().join("noisy-secret.mjs");
        let secret_tok = ["ghp", "1234567890abcdefghijklmnopqrstuv1234"].join("_");
        let api_key = ["sk", "live", "secret", "api", "key", "999988887777"].join("-");
        std::fs::write(
            &noisy_script,
            format!(
                "process.stderr.write('Authorization: Bearer {secret_tok}\\nx-api-key: {api_key}\\n');\n\
                 const chunk = 'A'.repeat(65536);\n\
                 for (let i = 0; i < 48; i++) {{ process.stdout.write(chunk); process.stderr.write(chunk); }}\n"
            ),
        )
        .expect("write noisy script");

        let noisy_pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: noisy_script,
            step_timeout: Duration::from_secs(10),
            ..CvdPipelineConfig::default()
        });
        let (stdout, audit) = noisy_pipe
            .run_studio_step("noisy", &[])
            .await
            .expect("noisy step must complete cleanly within cap");
        assert!(
            (stdout.len() as u64) <= MAX_CVD_STEP_OUTPUT_BYTES,
            "stdout exceeded MAX_CVD_STEP_OUTPUT_BYTES: {}",
            stdout.len()
        );
        assert_eq!(stdout.len() as u64, MAX_CVD_STEP_OUTPUT_BYTES);
        assert!(!audit.stderr_summary.contains(&secret_tok));
        assert!(!audit.stderr_summary.contains(&api_key));

        // 2. Non-zero exit scrubs secrets from BOTH stderr_summary and error stdout snippet.
        let fail_secret_script = tmp.path().join("fail-secret.mjs");
        std::fs::write(
            &fail_secret_script,
            format!(
                "process.stdout.write('token={secret_tok} x-api-key: {api_key}\\n');\n\
                 process.stderr.write('Authorization: Bearer {secret_tok}\\n');\n\
                 process.exit(9);\n"
            ),
        )
        .expect("write fail secret script");
        let fail_pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: fail_secret_script,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = fail_pipe
            .run_studio_step("fail-secret", &[])
            .await
            .expect_err("non-zero step must error");
        let err_msg = err.to_string();
        assert!(err_msg.contains("exited with code 9"));
        assert!(
            !err_msg.contains(&secret_tok),
            "error leaked bearer/token secret: {err_msg}"
        );
        assert!(
            !err_msg.contains(&api_key),
            "error leaked api key secret: {err_msg}"
        );

        // 3. On Unix, timeout must kill the entire process group (including grandchildren).
        #[cfg(unix)]
        {
            let pid_file = tmp.path().join("grandchild.pid");
            let spawn_script = tmp.path().join("spawn-grandchild.mjs");
            std::fs::write(
                &spawn_script,
                format!(
                    "import {{ spawn }} from 'node:child_process';\n\
                     import fs from 'node:fs';\n\
                     const child = spawn('sleep', ['30'], {{ stdio: 'inherit' }});\n\
                     fs.writeFileSync({:?}, String(child.pid));\n\
                     setTimeout(() => {{}}, 30000);\n",
                    pid_file.to_string_lossy()
                ),
            )
            .expect("write spawn script");
            let timeout_pipe = CvdHandoffPipeline::with_config(CvdPipelineConfig {
                bounty_studio_cli: spawn_script,
                step_timeout: Duration::from_millis(500),
                ..CvdPipelineConfig::default()
            });
            let err_to = timeout_pipe
                .run_studio_step("pgid-timeout", &[])
                .await
                .expect_err("hanging child must time out");
            assert!(
                matches!(err_to, EvidenceError::PackagingFailed(ref msg) if msg.contains("timed out")),
                "expected timeout PackagingFailed, got {err_to:?}"
            );

            let gc_pid: u32 = std::fs::read_to_string(&pid_file)
                .expect("grandchild pid file must be written before timeout")
                .trim()
                .parse()
                .expect("numeric grandchild pid");
            tokio::time::sleep(Duration::from_millis(120)).await;
            let proc_path = PathBuf::from(format!("/proc/{gc_pid}"));
            let alive = proc_path.exists()
                && std::fs::read_to_string(proc_path.join("stat"))
                    .map(|s| !s.contains(") Z "))
                    .unwrap_or(false);
            assert!(
                !alive,
                "grandchild PID {gc_pid} survived timeout (process group kill failed)"
            );
        }
    }

    #[tokio::test]
    async fn package_rejects_malformed_json_and_failed_verdicts_from_lint_and_manifest_verify() {
        let sk = generate_signing_key();
        let vk = sk.verifying_key();
        let bundle = seal_evidence_bundle(
            &sample_finding(FindingStatus::Corroborated),
            &[RawEvidenceArtifact {
                name: "proof.txt".into(),
                media_type: "text/plain".into(),
                content: "verified replay evidence".into(),
            }],
            &sk,
        )
        .expect("seal");

        // Helper building a local stub bounty-studio.mjs with controllable lint/manifest/render output.
        let write_stub =
            |dir: &Path, name: &str, lint_stdout: &str, verify_stdout: &str, render_body: &str| {
                let script_path = dir.join(name);
                let script = format!(
                    "import fs from 'node:fs';\n\
                 const args = process.argv.slice(2);\n\
                 const cmd = args[0];\n\
                 const outIdx = args.indexOf('-o');\n\
                 const outPath = outIdx >= 0 ? args[outIdx + 1] : null;\n\
                 if (cmd === 'import-sarif' || cmd === 'redact') {{\n\
                   if (outPath) fs.writeFileSync(outPath, JSON.stringify({{ ok: true }}));\n\
                 }} else if (cmd === 'lint') {{\n\
                   process.stdout.write({lint_stdout:?});\n\
                 }} else if (cmd === 'manifest') {{\n\
                   if (args.includes('--verify')) {{\n\
                     process.stdout.write({verify_stdout:?});\n\
                   }} else if (outPath) {{\n\
                     fs.writeFileSync(outPath, JSON.stringify({{ manifest: true }}));\n\
                   }}\n\
                 }} else if (cmd === 'render') {{\n\
                   if (outPath) fs.writeFileSync(outPath, {render_body:?});\n\
                 }}\n"
                );
                std::fs::write(&script_path, script).expect("write stub script");
                script_path
            };

        let valid_lint = serde_json::json!({
            "schema": { "valid": true, "errors": [] },
            "program": "hackerone",
            "programName": "HackerOne",
            "passed": true,
            "strictPassed": true,
            "errCount": 0,
            "warnCount": 0,
            "readiness": 100,
            "findings": []
        })
        .to_string();

        let valid_verify = serde_json::json!({
            "valid": true,
            "mismatches": [],
            "computedBundleDigest": "a".repeat(64)
        })
        .to_string();

        let tmp = TempDir::new().expect("tempdir");

        // 1. Malformed JSON stdout from `lint` -> PackagingFailed.
        let stub_bad_lint = write_stub(
            tmp.path(),
            "bad-lint.mjs",
            "{not-json",
            &valid_verify,
            "# ok",
        );
        let pipe_bad_lint = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_bad_lint,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = pipe_bad_lint
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_bad_lint"),
            )
            .await
            .expect_err("malformed lint JSON must fail closed");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref m) if m.contains("failed parsing bounty-studio lint JSON")),
            "unexpected error: {err:?}"
        );

        // 2. Lint schema/pass failure -> PackagingFailed.
        let failed_lint = serde_json::json!({
            "schema": { "valid": false, "errors": ["missing field"] },
            "program": "hackerone",
            "programName": "HackerOne",
            "passed": false,
            "strictPassed": false,
            "errCount": 1,
            "warnCount": 0,
            "readiness": 40,
            "findings": [{ "lvl": "err", "code": "E001", "msg": "missing impact" }]
        })
        .to_string();
        let stub_fail_lint = write_stub(
            tmp.path(),
            "fail-lint.mjs",
            &failed_lint,
            &valid_verify,
            "# ok",
        );
        let pipe_fail_lint = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_fail_lint,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = pipe_fail_lint
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_fail_lint"),
            )
            .await
            .expect_err("lint passed=false must fail closed");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref m) if m.contains("bounty-studio lint failed")),
            "unexpected error: {err:?}"
        );

        // 3. Strict lint warning failure -> PackagingFailed.
        let warn_lint = serde_json::json!({
            "schema": { "valid": true, "errors": [] },
            "program": "hackerone",
            "programName": "HackerOne",
            "passed": true,
            "strictPassed": false,
            "errCount": 0,
            "warnCount": 1,
            "readiness": 90,
            "findings": [{ "lvl": "warn", "code": "W001", "msg": "short title" }]
        })
        .to_string();
        let stub_warn_lint = write_stub(
            tmp.path(),
            "warn-lint.mjs",
            &warn_lint,
            &valid_verify,
            "# ok",
        );
        let pipe_warn_lint = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_warn_lint,
            step_timeout: Duration::from_secs(5),
            require_strict_lint: true,
            ..CvdPipelineConfig::default()
        });
        let err = pipe_warn_lint
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_warn_lint"),
            )
            .await
            .expect_err("strict lint warning must fail closed");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref m) if m.contains("bounty-studio strict lint failed")),
            "unexpected error: {err:?}"
        );

        // 4. Malformed JSON stdout from `manifest --verify` -> PackagingFailed.
        let stub_bad_verify = write_stub(
            tmp.path(),
            "bad-verify.mjs",
            &valid_lint,
            "not-valid-manifest-json",
            "# ok",
        );
        let pipe_bad_verify = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_bad_verify,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = pipe_bad_verify
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_bad_verify"),
            )
            .await
            .expect_err("malformed manifest --verify JSON must fail closed");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref m) if m.contains("failed parsing bounty-studio manifest --verify JSON")),
            "unexpected error: {err:?}"
        );

        // 5. Manifest verify mismatch -> IntegrityFailed.
        let bad_verify = serde_json::json!({
            "valid": false,
            "mismatches": ["evidence_bundle.json sha256 mismatch"],
            "computedBundleDigest": "b".repeat(64)
        })
        .to_string();
        let stub_mismatch =
            write_stub(tmp.path(), "mismatch.mjs", &valid_lint, &bad_verify, "# ok");
        let pipe_mismatch = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_mismatch,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = pipe_mismatch
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_mismatch"),
            )
            .await
            .expect_err("manifest mismatch must fail with IntegrityFailed");
        assert!(
            matches!(err, EvidenceError::IntegrityFailed(ref m) if m.contains("manifest verification failed")),
            "unexpected error: {err:?}"
        );

        // 6. Empty rendered Markdown dossier -> PackagingFailed.
        let stub_empty_md = write_stub(tmp.path(), "empty-md.mjs", &valid_lint, &valid_verify, "");
        let pipe_empty_md = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_empty_md,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let err = pipe_empty_md
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_empty_md"),
            )
            .await
            .expect_err("empty rendered markdown must fail closed");
        assert!(
            matches!(err, EvidenceError::PackagingFailed(ref m) if m.contains("disclosure dossier is empty")),
            "unexpected error: {err:?}"
        );

        // 7. Exit-0 strict lint findings & manifest mismatch errors MUST scrub embedded secrets.
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let bearer_secret = ["live", "lint", "bearer", "999988887777"].join("_");
        let query_secret = ["live", "manifest", "query", "666655554444"].join("_");
        let hdr_secret = ["live", "provider", "key", "333322221111"].join("_");

        let leaky_warn_lint = serde_json::json!({
            "schema": { "valid": true, "errors": [] },
            "program": "hackerone",
            "programName": "HackerOne",
            "passed": true,
            "strictPassed": false,
            "errCount": 0,
            "warnCount": 1,
            "readiness": 85,
            "findings": [{
                "lvl": "warn",
                "code": "W_SECRET",
                "msg": format!("Authorization: Bearer {bearer_secret} X-OpenAI-API-Key: {hdr_secret} {aws_tok}")
            }]
        })
        .to_string();
        let stub_leaky_lint = write_stub(
            tmp.path(),
            "leaky-lint.mjs",
            &leaky_warn_lint,
            &valid_verify,
            "# ok",
        );
        let pipe_leaky_lint = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_leaky_lint,
            step_timeout: Duration::from_secs(5),
            require_strict_lint: true,
            ..CvdPipelineConfig::default()
        });
        let lint_err = pipe_leaky_lint
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_leaky_lint"),
            )
            .await
            .expect_err("leaky strict lint must fail closed")
            .to_string();
        assert!(lint_err.contains("bounty-studio strict lint failed"));
        for leaked in [&bearer_secret, &hdr_secret, &aws_tok] {
            assert!(
                !lint_err.contains(leaked),
                "secret `{leaked}` leaked in exit-0 lint failure: {lint_err}"
            );
        }

        let leaky_verify = serde_json::json!({
            "valid": false,
            "mismatches": [
                format!("hash mismatch on https://api.acme.test/?access_token={query_secret} {aws_tok}"),
                format!("X-Anthropic-API-Key: {hdr_secret}")
            ],
            "computedBundleDigest": "c".repeat(64)
        })
        .to_string();
        let stub_leaky_verify = write_stub(
            tmp.path(),
            "leaky-verify.mjs",
            &valid_lint,
            &leaky_verify,
            "# ok",
        );
        let pipe_leaky_verify = CvdHandoffPipeline::with_config(CvdPipelineConfig {
            bounty_studio_cli: stub_leaky_verify,
            step_timeout: Duration::from_secs(5),
            ..CvdPipelineConfig::default()
        });
        let verify_err = pipe_leaky_verify
            .package_for_human_review(
                &bundle,
                Some(&vk),
                &SarifExportOptions::default(),
                &tmp.path().join("out_leaky_verify"),
            )
            .await
            .expect_err("leaky manifest verify must fail closed")
            .to_string();
        assert!(verify_err.contains("manifest verification failed"));
        for leaked in [&query_secret, &hdr_secret, &aws_tok] {
            assert!(
                !verify_err.contains(leaked),
                "secret `{leaked}` leaked in exit-0 manifest mismatch error: {verify_err}"
            );
        }
    }
}
