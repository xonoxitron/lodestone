//! `caplock` (`v0.5.0`) L7 capability proxy, policy validator & receipt verifier bridge.
//!
//! Verified contracts (`#14 §1,§2`):
//! - `caplock wrap` listens by default on **`127.0.0.1:8788`** (explicitly avoiding
//!   `boresight :8787`) and is reserved exclusively for Tier 2/3 Keyless LLM Broker,
//!   authenticated MCP/API forwarding, and in-process `wasmi` C7 Wasm declassifiers.
//! - Target-facing ProjectDiscovery HTTP/HTTPS proxying uses `lodestone-runner::proxy`
//!   (in-process RFC 9110 `CONNECT` proxy), NOT `caplock wrap`.
//! - `[velocity]` `agent_max_requests_per_sec` rejects `0`, so fractional RPS is clamped to
//!   `(max_rps.floor() as u64).max(1)`.
//! - Upstream LLM API keys are injected strictly via child env (`CAPLOCK_LLM_API_KEY`),
//!   never on CLI argv.

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lodestone_core::{AdapterStatus, BridgeError, EcosystemBridge, SecretRedactor};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

use crate::runner::{
    extract_version_line, is_executable_file, parse_json_stdout,
    parse_json_stdout_allowing_exit_one, validate_cli_arg, validate_cli_path, BridgeCommandRunner,
    BridgeInvocation, TokioBridgeRunner,
};

/// Maximum `caplock.toml` bytes inspected when checking `[upstreams]` in [`CaplockBridge::build_wrap_spec`].
const MAX_POLICY_INSPECT_BYTES: u64 = 256 * 1024;

/// Inspects an existing regular `caplock.toml` file (bounded to `256 KiB`) to check whether its
/// `[upstreams]` table configures at least one upstream (`mcp_upstream`, `llm_upstream`,
/// `api_upstream`, or non-empty `mcp_routes`).
///
/// Returns `None` if the file does not exist, is not a regular file, or cannot be read/parsed.
fn policy_file_has_configured_upstream(policy_path: &Path) -> Option<bool> {
    let meta = std::fs::metadata(policy_path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let file = std::fs::File::open(policy_path).ok()?;
    let mut raw = String::new();
    file.take(MAX_POLICY_INSPECT_BYTES)
        .read_to_string(&mut raw)
        .ok()?;
    let doc: toml::Value = toml::from_str(&raw).ok()?;
    let Some(upstreams) = doc.get("upstreams").and_then(toml::Value::as_table) else {
        return Some(false);
    };
    let has_scalar = ["mcp_upstream", "llm_upstream", "api_upstream"]
        .iter()
        .any(|key| {
            upstreams
                .get(*key)
                .and_then(toml::Value::as_str)
                .is_some_and(|s| !s.trim().is_empty())
        });
    let has_routes = upstreams
        .get("mcp_routes")
        .and_then(toml::Value::as_table)
        .is_some_and(|t| !t.is_empty());
    Some(has_scalar || has_routes)
}

/// Default loopback listen address for `caplock wrap` inside LODESTONE (`#14 §1`: avoids
/// `boresight :8787`).
pub const DEFAULT_CAPLOCK_WRAP_ADDR: &str = "127.0.0.1:8788";

/// Supervisor launch configuration for `caplock wrap`.
///
/// [`Self::llm_api_key_env_value`] is redacted in [`std::fmt::Debug`] output and skipped during
/// serialization (`#[serde(skip_serializing)]`) so credentials never leak into logs or dumps.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct CaplockWrapConfig {
    /// Local listen address (default [`DEFAULT_CAPLOCK_WRAP_ADDR`] = `"127.0.0.1:8788"`).
    pub listen_addr: String,
    /// When `true` (default), passes `--enforce`; otherwise `--observe`.
    pub enforce: bool,
    /// Optional declarative `caplock.toml` policy file path.
    pub policy_path: Option<PathBuf>,
    /// Optional upstream base URL for authenticated MCP/API forwarding.
    pub upstream: Option<String>,
    /// Optional dedicated upstream base URL for Keyless LLM routes (`/v1/*`, `/llm/*`).
    pub llm_upstream: Option<String>,
    /// Optional path to hash-chained `ActionReceipt/v1` NDJSON log.
    pub receipt_log: Option<PathBuf>,
    /// Optional hard USD spend ceiling per lineage.
    pub spend_cap_usd: Option<f64>,
    /// Optional per-agent RPS cap (clamped to `>= 1` per `#14 §2`).
    pub agent_max_rps: Option<f64>,
    /// Optional LLM upstream API key passed strictly via child env (never on argv, zeroized on
    /// drop, redacted in `Debug`, and omitted during serialization).
    #[serde(
        default,
        skip_serializing,
        deserialize_with = "deserialize_opt_zeroizing"
    )]
    pub llm_api_key_env_value: Option<Zeroizing<String>>,
    /// Opt-in override allowing non-loopback bind addresses (default `false`, fail-closed).
    pub allow_non_loopback: bool,
}

fn deserialize_opt_zeroizing<'de, D>(deserializer: D) -> Result<Option<Zeroizing<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    Ok(opt.map(Zeroizing::new))
}

impl std::fmt::Debug for CaplockWrapConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaplockWrapConfig")
            .field("listen_addr", &self.listen_addr)
            .field("enforce", &self.enforce)
            .field("policy_path", &self.policy_path)
            .field("upstream", &self.upstream)
            .field("llm_upstream", &self.llm_upstream)
            .field("receipt_log", &self.receipt_log)
            .field("spend_cap_usd", &self.spend_cap_usd)
            .field("agent_max_rps", &self.agent_max_rps)
            .field(
                "llm_api_key_env_value",
                &self.llm_api_key_env_value.as_ref().map(|_| "[REDACTED]"),
            )
            .field("allow_non_loopback", &self.allow_non_loopback)
            .finish()
    }
}

impl Default for CaplockWrapConfig {
    fn default() -> Self {
        Self {
            listen_addr: DEFAULT_CAPLOCK_WRAP_ADDR.to_string(),
            enforce: true,
            policy_path: None,
            upstream: None,
            llm_upstream: None,
            receipt_log: None,
            spend_cap_usd: Some(25.0),
            agent_max_rps: Some(5.0),
            llm_api_key_env_value: None,
            allow_non_loopback: false,
        }
    }
}

/// Result of `caplock policy validate <policy>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaplockValidationResult {
    /// `true` iff `caplock policy validate` exited with code `0`.
    pub valid: bool,
    /// Process exit code.
    pub exit_code: Option<i32>,
    /// Parsed JSON payload emitted by `caplock`, if valid JSON.
    pub report: Option<serde_json::Value>,
    /// Captured stderr or failure reason.
    pub detail: String,
}

/// Bridge for `caplock` (`v0.5.0`) binary policy validation, keyless LLM/MCP proxy supervision,
/// receipt verification, and MCP config auditing.
#[derive(Clone)]
pub struct CaplockBridge {
    binary_path: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for CaplockBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaplockBridge")
            .field("binary_path", &self.binary_path)
            .finish_non_exhaustive()
    }
}

impl CaplockBridge {
    /// Creates a production [`CaplockBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        Self {
            binary_path: suite_root
                .join("caplock")
                .join("target")
                .join("release")
                .join("caplock"),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates a [`CaplockBridge`] with an explicit binary path and custom/mock runner.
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

    /// Returns the resolved `caplock` binary path.
    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.binary_path
    }

    /// Clamps fractional RPS to `caplock`'s strict minimum `>= 1` (`#14 §2`).
    #[must_use]
    pub fn clamp_agent_max_rps(rps: f64) -> u64 {
        if !rps.is_finite() || rps < 1.0 {
            1
        } else {
            (rps.floor() as u64).max(1)
        }
    }

    /// Builds a validated `caplock wrap` supervisor invocation (`127.0.0.1:8788` default).
    ///
    /// Note: `caplock 0.5.0` exits `rc=1` unless at least one of `--upstream`, `--llm-upstream`,
    /// or `--policy` with `[upstreams].{mcp_upstream,llm_upstream,api_upstream}` is configured.
    /// If `policy_path` points to an existing readable `caplock.toml` lacking configured
    /// `[upstreams]` and neither `--upstream` nor `--llm-upstream` is supplied, this method fails
    /// closed with [`BridgeError::InvalidInput`]. When no policy file can be inspected yet and no
    /// CLI upstream flags are given, it emits a clear warning so callers notice before launch.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `listen_addr` is not a valid socket address,
    /// binds a non-loopback IP without `allow_non_loopback == true`, contains invalid CLI args or
    /// `spend_cap_usd`, or references an existing policy file that lacks any configured upstream
    /// while `--upstream` and `--llm-upstream` are both omitted.
    pub fn build_wrap_spec(
        &self,
        config: &CaplockWrapConfig,
    ) -> Result<BridgeInvocation, BridgeError> {
        let addr: SocketAddr = config.listen_addr.parse().map_err(|err| {
            BridgeError::InvalidInput(format!(
                "invalid caplock wrap listen address `{}`: {err}",
                config.listen_addr
            ))
        })?;
        if !addr.ip().is_loopback() && !config.allow_non_loopback {
            return Err(BridgeError::InvalidInput(format!(
                "refusing non-loopback caplock wrap address `{}` (set allow_non_loopback=true to override)",
                config.listen_addr
            )));
        }

        let mut args = vec![
            "wrap".to_string(),
            if config.enforce {
                "--enforce".to_string()
            } else {
                "--observe".to_string()
            },
            "--listen".to_string(),
            config.listen_addr.clone(),
            "--no-color".to_string(),
        ];

        if let Some(policy) = &config.policy_path {
            validate_cli_path("caplock policy_path", policy)?;
            args.push("--policy".to_string());
            args.push(policy.display().to_string());
        }
        if let Some(upstream) = &config.upstream {
            validate_cli_arg("caplock upstream", upstream)?;
            args.push("--upstream".to_string());
            args.push(upstream.clone());
        }
        if let Some(llm_upstream) = &config.llm_upstream {
            validate_cli_arg("caplock llm_upstream", llm_upstream)?;
            args.push("--llm-upstream".to_string());
            args.push(llm_upstream.clone());
        }
        if let Some(receipt_log) = &config.receipt_log {
            validate_cli_path("caplock receipt_log", receipt_log)?;
            args.push("--receipt-log".to_string());
            args.push(receipt_log.display().to_string());
        }
        if let Some(spend) = config.spend_cap_usd {
            if !spend.is_finite() || spend <= 0.0 {
                return Err(BridgeError::InvalidInput(format!(
                    "invalid caplock spend_cap_usd: {spend}"
                )));
            }
            args.push("--spend-cap-usd".to_string());
            args.push(format!("{spend:.2}"));
        }
        if let Some(rps) = config.agent_max_rps {
            let clamped = Self::clamp_agent_max_rps(rps);
            args.push("--agent-max-rps".to_string());
            args.push(clamped.to_string());
        }

        // Validate / warn clearly when neither CLI upstream flag nor policy `[upstreams]`
        // provides an upstream (`caplock 0.5.0` exits `rc=1` without one).
        if config.upstream.is_none() && config.llm_upstream.is_none() {
            if let Some(policy) = &config.policy_path {
                match policy_file_has_configured_upstream(policy) {
                    Some(true) => {}
                    Some(false) => {
                        return Err(BridgeError::InvalidInput(format!(
                            "caplock wrap policy `{}` defines no [upstreams] target (mcp_upstream/llm_upstream/api_upstream/mcp_routes) and neither --upstream nor --llm-upstream was provided",
                            policy.display()
                        )));
                    }
                    None => {
                        tracing::warn!(
                            policy_path = %policy.display(),
                            listen_addr = %config.listen_addr,
                            "caplock wrap built without --upstream or --llm-upstream; ensure policy [upstreams] defines at least one upstream or caplock will exit rc=1"
                        );
                    }
                }
            } else {
                tracing::warn!(
                    listen_addr = %config.listen_addr,
                    "caplock wrap built without --upstream, --llm-upstream, or --policy [upstreams]; caplock 0.5.0 requires at least one upstream to stay running"
                );
            }
        }

        let mut inv = BridgeInvocation::new(&self.binary_path, args);
        if let Some(secret) = &config.llm_api_key_env_value {
            // Strictly env-only: never place secrets in argv!
            inv = inv.with_env("CAPLOCK_LLM_API_KEY", secret.as_str());
        }
        Ok(inv)
    }

    /// Strict pre-flight check verifying that `config` supplies at least one upstream via
    /// `--upstream`, `--llm-upstream`, or an existing `--policy` TOML defining `[upstreams]`.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if no upstream is configured.
    pub fn validate_wrap_upstreams(config: &CaplockWrapConfig) -> Result<(), BridgeError> {
        if config.upstream.is_some() || config.llm_upstream.is_some() {
            return Ok(());
        }
        if let Some(policy) = &config.policy_path {
            if policy_file_has_configured_upstream(policy) == Some(true) {
                return Ok(());
            }
        }
        Err(BridgeError::InvalidInput(
            "caplock wrap requires at least one of --upstream, --llm-upstream, or --policy with [upstreams] (mcp_upstream/llm_upstream/api_upstream/mcp_routes)"
                .to_string(),
        ))
    }

    /// Runs `caplock policy validate --json --no-color -- <policy_path>`.
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if `policy_path` starts with `-` or contains NUL,
    /// or [`BridgeError::Unavailable`] if the binary cannot be spawned.
    pub async fn policy_validate(
        &self,
        policy_path: &Path,
    ) -> Result<CaplockValidationResult, BridgeError> {
        validate_cli_path("caplock policy_path", policy_path)?;
        let inv = BridgeInvocation::new(
            &self.binary_path,
            vec![
                "policy".to_string(),
                "validate".to_string(),
                "--json".to_string(),
                "--no-color".to_string(),
                "--".to_string(),
                policy_path.display().to_string(),
            ],
        );
        let out = self.runner.run(&inv).await?;
        let report = serde_json::from_str::<serde_json::Value>(out.stdout.trim()).ok();
        let raw_detail = if out.stderr.trim().is_empty() {
            out.stdout.trim()
        } else {
            out.stderr.trim()
        };
        let detail: String = SecretRedactor::new()
            .scrub(raw_detail)
            .chars()
            .take(400)
            .collect();
        Ok(CaplockValidationResult {
            valid: out.success(),
            exit_code: out.exit_code,
            report,
            detail,
        })
    }

    /// Verifies an `ActionReceipt/v1` NDJSON ledger offline via `caplock receipt verify`.
    ///
    /// Accepts both `exit_code == 0` (valid ledger) and `exit_code == 1` (verification failure
    /// emitting structured `{"valid":false,"failure":...}` JSON on stdout) when stdout is valid
    /// non-truncated JSON.
    ///
    /// # Errors
    /// Returns [`BridgeError`] on invalid arguments, spawn failure, unexpected exit code,
    /// truncated stdout, or invalid JSON.
    pub async fn receipt_verify(
        &self,
        receipt_log: &Path,
        pubkey: &str,
        expected_tail_digest: Option<&str>,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("caplock receipt_log", receipt_log)?;
        validate_cli_arg("caplock pubkey", pubkey)?;
        let mut args = vec![
            "receipt".to_string(),
            "verify".to_string(),
            "--pubkey".to_string(),
            pubkey.to_string(),
            "--json".to_string(),
            "--no-color".to_string(),
        ];
        if let Some(tail) = expected_tail_digest {
            validate_cli_arg("caplock expected_tail_digest", tail)?;
            args.push("--expected-tail-digest".to_string());
            args.push(tail.to_string());
        }
        args.push("--".to_string());
        args.push(receipt_log.display().to_string());
        let inv = BridgeInvocation::new(&self.binary_path, args);
        let out = self.runner.run(&inv).await?;
        parse_json_stdout_allowing_exit_one(&out, self.tool_id())
    }

    /// Audits an MCP client configuration file offline via `caplock audit-mcp`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] on invalid arguments, spawn failure, or invalid JSON output.
    pub async fn audit_mcp_config(
        &self,
        config_path: &Path,
    ) -> Result<serde_json::Value, BridgeError> {
        validate_cli_path("caplock config_path", config_path)?;
        let inv = BridgeInvocation::new(
            &self.binary_path,
            vec![
                "audit-mcp".to_string(),
                "--config".to_string(),
                config_path.display().to_string(),
                "--json".to_string(),
                "--no-color".to_string(),
            ],
        );
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }
}

#[async_trait]
impl EcosystemBridge for CaplockBridge {
    fn tool_id(&self) -> &'static str {
        "caplock"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !is_executable_file(&self.binary_path) {
            let reason = if self.binary_path.is_file() {
                format!(
                    "caplock release binary at {} is not executable",
                    self.binary_path.display()
                )
            } else {
                format!(
                    "caplock release binary not found at {}",
                    self.binary_path.display()
                )
            };
            return AdapterStatus::Unavailable { reason };
        }
        let inv = BridgeInvocation::new(&self.binary_path, vec!["--version".to_string()]);
        match self.runner.run(&inv).await {
            Ok(out) if out.success() => AdapterStatus::Ready {
                location: self.binary_path.display().to_string(),
                version: extract_version_line(&out),
            },
            Ok(out) => AdapterStatus::Unavailable {
                reason: format!("caplock --version exited {:?}", out.exit_code),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "binary_path": self.binary_path.display().to_string(),
            "default_wrap_addr": DEFAULT_CAPLOCK_WRAP_ADDR,
            "role": "tier2_3_keyless_llm_mcp_broker_and_c7_declassifier_proxy",
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{BridgeOutput, MockBridgeRunner};

    #[test]
    fn caplock_wrap_config_debug_redacts_key_and_serde_skips_serializing_it() {
        let synthetic_key = ["sk", "test", "caplock_unit_secret_98765"].join("_");
        let cfg = CaplockWrapConfig {
            llm_api_key_env_value: Some(Zeroizing::new(synthetic_key.clone())),
            ..CaplockWrapConfig::default()
        };
        let dbg = format!("{cfg:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&synthetic_key));

        let json = serde_json::to_string(&cfg).expect("serialize");
        assert!(!json.contains(&synthetic_key));
        let parsed: CaplockWrapConfig = serde_json::from_str(&format!(
            r#"{{"listen_addr":"127.0.0.1:8788","enforce":false,"policy_path":null,"upstream":null,"llm_upstream":null,"receipt_log":null,"spend_cap_usd":10.0,"agent_max_rps":2.0,"llm_api_key_env_value":"{synthetic_key}","allow_non_loopback":false}}"#
        ))
        .expect("deserialize");
        assert_eq!(
            parsed.llm_api_key_env_value.as_deref().map(String::as_str),
            Some(synthetic_key.as_str())
        );
    }

    #[test]
    fn caplock_build_wrap_spec_error_and_flag_paths() {
        let mock = Arc::new(MockBridgeRunner::new());
        let bridge = CaplockBridge::with_runner("/usr/local/bin/caplock", mock);
        assert_eq!(bridge.binary_path(), Path::new("/usr/local/bin/caplock"));
        assert!(format!("{bridge:?}").contains("CaplockBridge"));

        // Invalid listen address rejected.
        let bad_addr = CaplockWrapConfig {
            listen_addr: "not-a-valid-addr".into(),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&bad_addr),
            Err(BridgeError::InvalidInput(_))
        ));

        // Non-loopback refused unless allow_non_loopback = true.
        let non_loop = CaplockWrapConfig {
            listen_addr: "0.0.0.0:8788".into(),
            allow_non_loopback: false,
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&non_loop),
            Err(BridgeError::InvalidInput(_))
        ));
        let mut non_loop_ok = non_loop;
        non_loop_ok.allow_non_loopback = true;
        non_loop_ok.enforce = false;
        let inv_ok = bridge
            .build_wrap_spec(&non_loop_ok)
            .expect("allowed non-loopback observe");
        assert!(inv_ok.args.iter().any(|a| a == "--observe"));

        // Negative, zero, and NaN spend_cap_usd rejected.
        for bad_spend in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
            let cfg = CaplockWrapConfig {
                spend_cap_usd: Some(bad_spend),
                ..CaplockWrapConfig::default()
            };
            assert!(
                matches!(
                    bridge.build_wrap_spec(&cfg),
                    Err(BridgeError::InvalidInput(_))
                ),
                "spend_cap_usd={bad_spend} should fail"
            );
        }

        // Leading-dash injection in optional paths/upstreams rejected.
        let bad_policy = CaplockWrapConfig {
            policy_path: Some(PathBuf::from("--evil")),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&bad_policy),
            Err(BridgeError::InvalidInput(_))
        ));
        let bad_up = CaplockWrapConfig {
            upstream: Some("--evil".into()),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&bad_up),
            Err(BridgeError::InvalidInput(_))
        ));
        let bad_llm_up = CaplockWrapConfig {
            llm_upstream: Some("--evil".into()),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&bad_llm_up),
            Err(BridgeError::InvalidInput(_))
        ));
        let bad_receipt = CaplockWrapConfig {
            receipt_log: Some(PathBuf::from("-evil")),
            ..CaplockWrapConfig::default()
        };
        assert!(matches!(
            bridge.build_wrap_spec(&bad_receipt),
            Err(BridgeError::InvalidInput(_))
        ));

        // Clamp fractional/NaN/negative RPS to >= 1.
        assert_eq!(CaplockBridge::clamp_agent_max_rps(f64::NAN), 1);
        assert_eq!(CaplockBridge::clamp_agent_max_rps(-5.0), 1);
        assert_eq!(CaplockBridge::clamp_agent_max_rps(0.25), 1);
        assert_eq!(CaplockBridge::clamp_agent_max_rps(7.9), 7);
    }

    #[tokio::test]
    async fn caplock_policy_validate_receipt_verify_audit_and_doctor_error_paths() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let bin = tmp.path().join("caplock");
        let mock = Arc::new(MockBridgeRunner::new());
        let bridge = CaplockBridge::with_runner(&bin, mock.clone());

        // Missing binary -> Unavailable.
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("not found")
        ));

        // Executable binary with non-zero exit and runner error.
        std::fs::write(&bin, b"#!/bin/sh\necho caplock 0.5.0\n").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        }
        mock.push_output(BridgeOutput {
            exit_code: Some(1),
            stderr: "bad flag".into(),
            ..BridgeOutput::default()
        });
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("exited Some(1)")
        ));
        mock.push_unavailable("exec failed");
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("exec failed")
        ));

        // policy_validate with non-zero exit & empty stderr falls back to stdout detail and scrubs secrets.
        let secret = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        mock.push_output(BridgeOutput {
            exit_code: Some(1),
            stdout: format!("invalid policy containing {secret}"),
            stderr: String::new(),
            ..BridgeOutput::default()
        });
        let val = bridge
            .policy_validate(Path::new("/tmp/caplock.toml"))
            .await
            .expect("validate returns result");
        assert!(!val.valid);
        assert!(!val.detail.contains(&secret));

        // receipt_verify with expected_tail_digest + audit_mcp_config.
        mock.push_ok(r#"{"verified":true}"#);
        let rv = bridge
            .receipt_verify(Path::new("/tmp/r.ndjson"), "ed25519:abc", Some("deadbeef"))
            .await
            .expect("receipt verify");
        assert_eq!(rv["verified"], true);

        mock.push_ok(r#"{"issues":[]}"#);
        let am = bridge
            .audit_mcp_config(Path::new("/tmp/mcp.json"))
            .await
            .expect("audit mcp");
        assert_eq!(am["issues"], serde_json::json!([]));

        let meta = bridge.metadata_json().await.expect("meta");
        assert_eq!(meta["tool"], "caplock");
    }
}
