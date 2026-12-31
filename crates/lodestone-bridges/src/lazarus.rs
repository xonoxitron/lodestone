//! `L.A.Z.A.R.U.S.` (`v5.17.0`) harness adapter and `L.A.Z.A.R.U.S.-GYM` (`v0.5.0`)
//! fine-tuned GGUF model & CUDA `llama-server` discovery.
//!
//! Verified contracts (`#7`, `#14 §4`, `#22`, `#40`):
//! - Always invokes pinned `/usr/bin/python3` (3.12) with `PYTHONPATH=<root>/L.A.Z.A.R.U.S.`.
//! - Passes `LAZARUS_SCOPE_KEY` strictly via child environment variables (never CLI argv).
//! - Exposes compact MCP profiles (`small-llm`, `web-api`, `mission`, `dast`, etc.) to stay
//!   well within LLM tool-count budgets.
//! - Scans `L.A.Z.A.R.U.S.-GYM/exports/*/gguf/*.gguf` exclusively, explicitly excluding
//!   `*.imatrix.gguf` calibration tables and any file `< 50 MiB` (`MIN_GGUF_WEIGHT_BYTES`).
//! - Detects `.local-llm/engines/llama-cuda/llama-server` (and `llama-vulkan` fallback) and
//!   audits dangling symlinks under `L.A.Z.A.R.U.S./models/`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lodestone_core::{AdapterStatus, BridgeError, EcosystemBridge, SecretRedactor};
use serde::{Deserialize, Serialize};

use crate::runner::{
    is_executable_file, parse_json_stdout, parse_json_stdout_allowing_exit_one,
    pinned_python3_path, validate_cli_arg, validate_cli_path, BridgeCommandRunner,
    BridgeInvocation, TokioBridgeRunner,
};

/// Minimum valid GGUF model weight size (50 MiB) — excludes imatrix calibration tables and
/// metadata stubs (`#14 §4`, `#40`).
pub const MIN_GGUF_WEIGHT_BYTES: u64 = 50 * 1024 * 1024;

/// All 22 verified MCP profiles shipped by `L.A.Z.A.R.U.S.` (`v5.17.0`).
pub const ALLOWED_LAZARUS_MCP_PROFILES: &[&str] = &[
    "analysis",
    "assessment",
    "audit",
    "autopilot",
    "benchmark",
    "binary-re",
    "blackbox",
    "cloud-iac",
    "coding-local",
    "dast",
    "embedded",
    "exploit",
    "full",
    "greybox",
    "hardware-firmware",
    "hybrid",
    "minimal",
    "mission",
    "mobile",
    "small-llm",
    "web-api",
    "whitebox",
];

/// Detected local `llama.cpp` server binary bundled inside `L.A.Z.A.R.U.S./.local-llm/engines/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaServerBinary {
    /// Acceleration backend (`"cuda"` or `"vulkan"`).
    pub backend: String,
    /// Absolute path to `llama-server`.
    pub server_path: PathBuf,
    /// Optional sibling `llama-cli` path.
    pub cli_path: Option<PathBuf>,
}

/// Dangling symlink record detected inside `L.A.Z.A.R.U.S./models/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokenModelSymlink {
    /// Symlink path on disk.
    pub symlink_path: PathBuf,
    /// Unresolved target recorded inside the symlink.
    pub raw_target: PathBuf,
}

/// Result of `python3 -m harness.scope verify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LazarusScopeVerifyResult {
    /// `true` iff HMAC-SHA256 `allow.sig` verification succeeded (exit code `0`).
    pub verified: bool,
    /// Exit code reported by `harness.scope verify`.
    pub exit_code: Option<i32>,
    /// Combined diagnostic output.
    pub detail: String,
}

/// Adapter for the `L.A.Z.A.R.U.S.` (`v5.17.0`) Python 3 stdlib security harness.
#[derive(Clone)]
pub struct LazarusBridge {
    lazarus_root: PathBuf,
    python_bin: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for LazarusBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazarusBridge")
            .field("lazarus_root", &self.lazarus_root)
            .field("python_bin", &self.python_bin)
            .finish_non_exhaustive()
    }
}

impl LazarusBridge {
    /// Creates a production [`LazarusBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            lazarus_root: suite_root.join("L.A.Z.A.R.U.S."),
            python_bin: pinned_python3_path(),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`LazarusBridge`] with an explicit root, interpreter, and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        lazarus_root: impl Into<PathBuf>,
        python_bin: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            lazarus_root: lazarus_root.into(),
            python_bin: python_bin.into(),
            runner,
        }
    }

    /// Returns the resolved `L.A.Z.A.R.U.S.` root directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.lazarus_root
    }

    /// Detects the bundled CUDA (preferred) or Vulkan `llama-server` inside
    /// `L.A.Z.A.R.U.S./.local-llm/engines/`.
    #[must_use]
    pub fn detect_llama_server(&self) -> Option<LlamaServerBinary> {
        let engines_dir = self.lazarus_root.join(".local-llm").join("engines");
        for (backend, dir_name) in [("cuda", "llama-cuda"), ("vulkan", "llama-vulkan")] {
            let dir = engines_dir.join(dir_name);
            let server = dir.join("llama-server");
            if is_executable_file(&server) {
                let cli = dir.join("llama-cli");
                return Some(LlamaServerBinary {
                    backend: backend.to_string(),
                    server_path: server,
                    cli_path: is_executable_file(&cli).then_some(cli),
                });
            }
        }
        None
    }

    /// Scans `L.A.Z.A.R.U.S./models/` (up to depth 2) for broken symlinks (e.g. stale paths
    /// pointing outside the sibling suite root).
    #[must_use]
    pub fn audit_model_symlinks(&self) -> Vec<BrokenModelSymlink> {
        let models_dir = self.lazarus_root.join("models");
        let mut broken = Vec::new();
        let Ok(entries) = std::fs::read_dir(&models_dir) else {
            return broken;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            check_broken_symlink(&path, &mut broken);
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                if let Ok(sub_entries) = std::fs::read_dir(&path) {
                    for sub in sub_entries.flatten() {
                        check_broken_symlink(&sub.path(), &mut broken);
                    }
                }
            }
        }
        broken.sort_by(|a, b| a.symlink_path.cmp(&b.symlink_path));
        broken
    }

    /// Builds a `python3 -m harness.scope verify` invocation passing `LAZARUS_SCOPE_FILE` and
    /// `LAZARUS_SCOPE_KEY` strictly in child environment variables (never on argv).
    #[must_use]
    pub fn build_scope_verify_spec(&self, allow_file: &Path, hmac_key: &str) -> BridgeInvocation {
        BridgeInvocation::new(
            &self.python_bin,
            vec![
                "-m".to_string(),
                "harness.scope".to_string(),
                "verify".to_string(),
            ],
        )
        .with_env("PYTHONPATH", self.lazarus_root.display().to_string())
        .with_env("LAZARUS_SCOPE_FILE", allow_file.display().to_string())
        .with_env("LAZARUS_SCOPE_KEY", hmac_key.to_string())
    }

    /// Verifies an exported `allow.txt` + `allow.sig` pair via `L.A.Z.A.R.U.S.` `harness.scope verify`.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `allow_file` or `hmac_key` contains a NUL byte,
    /// or [`BridgeError`] if the Python interpreter cannot be spawned.
    pub async fn scope_verify(
        &self,
        allow_file: &Path,
        hmac_key: &str,
    ) -> Result<LazarusScopeVerifyResult, BridgeError> {
        if allow_file.to_string_lossy().contains('\0') {
            return Err(BridgeError::InvalidInput(
                "lazarus allow_file path contains forbidden NUL byte".to_string(),
            ));
        }
        if hmac_key.contains('\0') {
            return Err(BridgeError::InvalidInput(
                "lazarus hmac_key contains forbidden NUL byte".to_string(),
            ));
        }
        let inv = self.build_scope_verify_spec(allow_file, hmac_key);
        let out = self.runner.run(&inv).await?;
        let raw_detail = if out.stderr.trim().is_empty() {
            out.stdout.trim().to_string()
        } else {
            format!("{} {}", out.stdout.trim(), out.stderr.trim())
                .trim()
                .to_string()
        };
        let detail = SecretRedactor::new().scrub(&raw_detail);
        Ok(LazarusScopeVerifyResult {
            verified: out.success(),
            exit_code: out.exit_code,
            detail,
        })
    }

    /// Queries `L.A.Z.A.R.U.S.` fail-closed scope gate via
    /// `python3 -m harness scope-check --json -- <target>`.
    ///
    /// Accepts both `exit_code == 0` (allowed) and `exit_code == 1` (denied/excluded) when
    /// `stdout` is valid non-truncated JSON containing a boolean `data.allowed` (or top-level
    /// `allowed`) decision, returning the structured JSON instead of discarding denial details.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `target` is empty, starts with `-`, or contains
    /// NUL bytes, or other [`BridgeError`] variants on execution/JSON decode failure.
    pub async fn scope_check(
        &self,
        allow_file: &Path,
        target: &str,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_arg("lazarus scope-check target", target)?;
        if allow_file.to_string_lossy().contains('\0') {
            return Err(BridgeError::InvalidInput(
                "lazarus allow_file path contains forbidden NUL byte".to_string(),
            ));
        }
        let inv = BridgeInvocation::new(
            &self.python_bin,
            vec![
                "-m".to_string(),
                "harness".to_string(),
                "scope-check".to_string(),
                "--json".to_string(),
                "--".to_string(),
                target.to_string(),
            ],
        )
        .with_env("PYTHONPATH", self.lazarus_root.display().to_string())
        .with_env("LAZARUS_SCOPE_FILE", allow_file.display().to_string());
        let out = self.runner.run(&inv).await?;
        let val: serde_json::Value = parse_json_stdout_allowing_exit_one(&out, self.tool_id())?;
        if out.exit_code == Some(1) {
            let has_allowed_decision = val
                .get("data")
                .and_then(|d| d.get("allowed"))
                .and_then(serde_json::Value::as_bool)
                .is_some()
                || val
                    .get("allowed")
                    .and_then(serde_json::Value::as_bool)
                    .is_some();
            if !has_allowed_decision {
                let raw_detail = if out.stderr.trim().is_empty() {
                    out.stdout.trim()
                } else {
                    out.stderr.trim()
                };
                let scrubbed = SecretRedactor::new().scrub(raw_detail);
                let preview: String = scrubbed.chars().take(400).collect();
                return Err(BridgeError::InvocationFailed(format!(
                    "`{}` scope-check exited with code {:?} without `data.allowed`: {}",
                    self.tool_id(),
                    out.exit_code,
                    preview.trim()
                )));
            }
        }
        Ok(val)
    }

    /// Builds a scoped stdio MCP launch invocation for a validated `L.A.Z.A.R.U.S.` profile
    /// (recommended: `"small-llm"` or `"web-api"`).
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `profile` is not in [`ALLOWED_LAZARUS_MCP_PROFILES`]
    /// or `manifest_path` starts with `-` / contains NUL bytes.
    pub fn build_mcp_spec(
        &self,
        profile: &str,
        manifest_path: Option<&Path>,
        allow_file: Option<&Path>,
    ) -> Result<BridgeInvocation, BridgeError> {
        if !ALLOWED_LAZARUS_MCP_PROFILES.contains(&profile) {
            return Err(BridgeError::InvalidInput(format!(
                "unknown L.A.Z.A.R.U.S. MCP profile `{profile}` (allowed: small-llm, web-api, mission, ...)"
            )));
        }
        let mut args = vec![
            "-m".to_string(),
            "harness".to_string(),
            "mcp".to_string(),
            "--profile".to_string(),
            profile.to_string(),
        ];
        if let Some(m) = manifest_path {
            validate_cli_path("lazarus manifest_path", m)?;
            args.push("--manifest".to_string());
            args.push(m.display().to_string());
        }
        let mut inv = BridgeInvocation::new(&self.python_bin, args)
            .with_env("PYTHONPATH", self.lazarus_root.display().to_string());
        if let Some(allow) = allow_file {
            if allow.to_string_lossy().contains('\0') {
                return Err(BridgeError::InvalidInput(
                    "lazarus allow_file path contains forbidden NUL byte".to_string(),
                ));
            }
            inv = inv.with_env("LAZARUS_SCOPE_FILE", allow.display().to_string());
        }
        Ok(inv)
    }
}

fn check_broken_symlink(path: &Path, out: &mut Vec<BrokenModelSymlink>) {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() && !path.exists() {
            let raw_target = std::fs::read_link(path).unwrap_or_default();
            out.push(BrokenModelSymlink {
                symlink_path: path.to_path_buf(),
                raw_target,
            });
        }
    }
}

#[async_trait]
impl EcosystemBridge for LazarusBridge {
    fn tool_id(&self) -> &'static str {
        "lazarus"
    }

    async fn doctor(&self) -> AdapterStatus {
        let harness_dir = self.lazarus_root.join("harness");
        if !harness_dir.is_dir() {
            return AdapterStatus::Unavailable {
                reason: format!(
                    "L.A.Z.A.R.U.S. harness package not found at {}",
                    harness_dir.display()
                ),
            };
        }
        let inv = BridgeInvocation::new(
            &self.python_bin,
            vec![
                "-m".to_string(),
                "harness".to_string(),
                "version".to_string(),
                "--json".to_string(),
            ],
        )
        .with_env("PYTHONPATH", self.lazarus_root.display().to_string());

        match self.runner.run(&inv).await {
            Ok(out) => match parse_json_stdout::<serde_json::Value>(&out, self.tool_id()) {
                Ok(val) => {
                    let version = val
                        .get("version")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned);
                    AdapterStatus::Ready {
                        location: self.lazarus_root.display().to_string(),
                        version,
                    }
                }
                Err(err) => AdapterStatus::DegradedNative {
                    reason: format!("L.A.Z.A.R.U.S. version parse failed: {err}"),
                },
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        let llama = self.detect_llama_server();
        let broken_symlinks = self.audit_model_symlinks();
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "root": self.lazarus_root.display().to_string(),
            "python_bin": self.python_bin.display().to_string(),
            "llama_server": llama,
            "broken_model_symlink_count": broken_symlinks.len(),
        }))
    }
}

/// Discovered real GGUF model weight file exported by `L.A.Z.A.R.U.S.-GYM`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredGymModel {
    /// Export directory name (e.g. `"lazarus-qwen3.5-4b-v5-apex"`).
    pub model_name: String,
    /// Quantization tag extracted from filename (e.g. `"IQ4_XS"`, `"Q4_K_M"`, `"Q5_K_M"`).
    pub quant: String,
    /// Full path under `exports/<model>/gguf/<file>.gguf`.
    pub path: PathBuf,
    /// Verified file size in bytes (`>= 50 MiB`).
    pub size_bytes: u64,
    /// Estimated minimum VRAM MiB (weight MiB + ~900 MiB KV/context headroom).
    pub estimated_vram_mib: u64,
}

/// Discovers fine-tuned cybersecurity GGUF models inside `L.A.Z.A.R.U.S.-GYM/exports/*/gguf/*.gguf`,
/// strictly excluding `*.imatrix.gguf` calibration tables and files `< 50 MiB` (`#14 §4`, `#40`).
#[derive(Debug, Clone)]
pub struct LazarusGymModelDiscovery {
    gym_root: PathBuf,
    lazarus_root: PathBuf,
    min_weight_bytes: u64,
}

impl LazarusGymModelDiscovery {
    /// Creates a production [`LazarusGymModelDiscovery`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            gym_root: suite_root.join("L.A.Z.A.R.U.S.-GYM"),
            lazarus_root: suite_root.join("L.A.Z.A.R.U.S."),
            min_weight_bytes: MIN_GGUF_WEIGHT_BYTES,
        }
    }

    /// Creates a [`LazarusGymModelDiscovery`] against custom directories (for unit tests).
    #[must_use]
    pub fn new(gym_root: impl Into<PathBuf>, lazarus_root: impl Into<PathBuf>) -> Self {
        Self {
            gym_root: gym_root.into(),
            lazarus_root: lazarus_root.into(),
            min_weight_bytes: MIN_GGUF_WEIGHT_BYTES,
        }
    }

    /// Overrides the minimum GGUF file size threshold (useful for lightweight synthetic tests).
    #[must_use]
    pub const fn with_min_weight_bytes(mut self, min_bytes: u64) -> Self {
        self.min_weight_bytes = min_bytes;
        self
    }

    /// Returns `true` if `file_name` is a real GGUF weight filename (ends with `.gguf` and is
    /// NOT an `*.imatrix.gguf` calibration file).
    #[must_use]
    pub fn is_valid_gguf_weight_filename(file_name: &str) -> bool {
        let lower = file_name.to_ascii_lowercase();
        lower.ends_with(".gguf") && !lower.ends_with(".imatrix.gguf") && !lower.contains("imatrix")
    }

    /// Scans `exports/*/gguf/*.gguf`, excluding `*.imatrix.gguf` and files `< min_weight_bytes`.
    ///
    /// # Errors
    /// Returns [`BridgeError::Unavailable`] if `<gym_root>/exports` does not exist.
    pub fn discover_models(&self) -> Result<Vec<DiscoveredGymModel>, BridgeError> {
        let exports_dir = self.gym_root.join("exports");
        if !exports_dir.is_dir() {
            return Err(BridgeError::Unavailable(format!(
                "L.A.Z.A.R.U.S.-GYM exports directory not found: {}",
                exports_dir.display()
            )));
        }
        let mut found = Vec::new();
        for model_entry in std::fs::read_dir(&exports_dir)?.flatten() {
            let model_dir = model_entry.path();
            if !model_dir.is_dir() {
                continue;
            }
            let model_name = model_entry.file_name().to_string_lossy().into_owned();
            // Strictly look inside `<export>/gguf/` so top-level `*.imatrix.gguf` are never scanned.
            let gguf_dir = model_dir.join("gguf");
            if !gguf_dir.is_dir() {
                continue;
            }
            let Ok(gguf_entries) = std::fs::read_dir(&gguf_dir) else {
                continue;
            };
            for file_entry in gguf_entries.flatten() {
                let path = file_entry.path();
                let file_name = file_entry.file_name().to_string_lossy().into_owned();
                if !Self::is_valid_gguf_weight_filename(&file_name) {
                    continue;
                }
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                if !meta.is_file() || meta.len() < self.min_weight_bytes {
                    continue;
                }
                let size_bytes = meta.len();
                let size_mib = size_bytes / (1024 * 1024);
                let quant = extract_quant_tag(&file_name);
                found.push(DiscoveredGymModel {
                    model_name: model_name.clone(),
                    quant,
                    path,
                    size_bytes,
                    estimated_vram_mib: size_mib.saturating_add(900),
                });
            }
        }
        found.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(found)
    }

    /// Selects the highest-capability discovered GGUF model that fits cleanly within `vram_gib`
    /// GiB of GPU VRAM (preferring `4b-v5-apex` `IQ4_XS` on 4 GiB cards like Quadro P1000).
    ///
    /// # Errors
    /// Propagates [`Self::discover_models`] errors.
    pub fn recommend_for_vram_gib(
        &self,
        vram_gib: u32,
    ) -> Result<Option<DiscoveredGymModel>, BridgeError> {
        let budget_mib = u64::from(vram_gib).saturating_mul(1024);
        let models = self.discover_models()?;
        let mut fitting: Vec<DiscoveredGymModel> = models
            .into_iter()
            .filter(|m| m.estimated_vram_mib <= budget_mib)
            .collect();
        // Prefer larger fitting model (e.g. 4b-v5-apex IQ4_XS over 2b), with v5-apex tiebreaker.
        fitting.sort_by(|a, b| {
            let a_apex = a.model_name.contains("v5-apex");
            let b_apex = b.model_name.contains("v5-apex");
            b_apex
                .cmp(&a_apex)
                .then_with(|| b.size_bytes.cmp(&a.size_bytes))
        });
        Ok(fitting.into_iter().next())
    }

    /// Detects the bundled `llama-server` binary inside the sibling `L.A.Z.A.R.U.S.` directory.
    #[must_use]
    pub fn detect_llama_server(&self) -> Option<LlamaServerBinary> {
        LazarusBridge::with_runner(
            &self.lazarus_root,
            pinned_python3_path(),
            TokioBridgeRunner::shared(),
        )
        .detect_llama_server()
    }
}

fn extract_quant_tag(file_name: &str) -> String {
    let upper = file_name.to_ascii_uppercase();
    for tag in [
        "IQ4_XS", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "TQ1_58",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    "UNKNOWN".to_string()
}

#[async_trait]
impl EcosystemBridge for LazarusGymModelDiscovery {
    fn tool_id(&self) -> &'static str {
        "lazarus-gym"
    }

    async fn doctor(&self) -> AdapterStatus {
        match self.discover_models() {
            Ok(models) if !models.is_empty() => AdapterStatus::Ready {
                location: self.gym_root.join("exports").display().to_string(),
                version: Some(format!("{} GGUF models", models.len())),
            },
            Ok(_) => AdapterStatus::DegradedNative {
                reason: format!(
                    "no >= {} MiB GGUF weights found under {}/exports/*/gguf/",
                    self.min_weight_bytes / (1024 * 1024),
                    self.gym_root.display()
                ),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        let models = self.discover_models().unwrap_or_default();
        let llama_server = self.detect_llama_server();
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "gym_root": self.gym_root.display().to_string(),
            "discovered_models": models,
            "llama_server": llama_server,
        }))
    }
}
