//! `asmie` (`v0.5.0`) bare-metal Assembly/C99 micro-LLM inference engine bridge.
//!
//! Verified contracts (`#14 §4`, `#40`):
//! - Detects `asmie-cli`, `libasmie.so.0.5.0` / `libasmie.so`, `asmie_sidecar.py`, and
//!   `examples/mcp_server`.
//! - Passes verified v0.5.0 acceleration & hardening flags:
//!   `--json --json-mode --speculative layerskip --kv-type turboquant --repack --sandbox`.
//! - Rejects `< 1 MiB` stub files (specifically `demo_micro.asmie`, 308 KiB) fail-closed so
//!   stub weights are never mistaken for a real Tier-2 model.
//! - Parses generated JSON payloads strictly via `DeserializeOwned` (callers should annotate
//!   target structs with `#[serde(deny_unknown_fields)]` because CLI `--json-mode` enforces
//!   RFC 8259 syntax rather than custom JSON Schema).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use lodestone_core::{AdapterStatus, BridgeError, EcosystemBridge};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::runner::{
    extract_version_line, is_executable_file, parse_json_stdout, pinned_python3_path,
    validate_cli_path, BridgeCommandRunner, BridgeInvocation, TokioBridgeRunner,
};

/// Minimum valid model file size in bytes (1 MiB) — rejects `demo_micro.asmie` (308 KiB) and
/// synthetic test stubs (`#14 §4`).
pub const MIN_REAL_MODEL_BYTES: u64 = 1024 * 1024;

/// Allowed model file extensions for `asmie-cli`.
const ALLOWED_MODEL_EXTENSIONS: &[&str] = &["gguf", "asmie", "safetensors", "onnx", "bin"];

/// Discovered `asmie` runtime artifacts on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsmieArtifacts {
    /// Path to `asmie-cli` if built.
    pub cli_path: Option<PathBuf>,
    /// Path to `libasmie.so.0.5.0` (or `libasmie.so`) if built.
    pub shared_lib_path: Option<PathBuf>,
    /// Path to `examples/22_ollama_openai_sidecar/asmie_sidecar.py` if present.
    pub sidecar_script_path: Option<PathBuf>,
    /// Path to compiled `examples/mcp_server` if built.
    pub mcp_server_path: Option<PathBuf>,
}

/// Request specification for one-shot structured `asmie-cli` inference.
#[derive(Debug, Clone, PartialEq)]
pub struct AsmieInferRequest {
    /// Path to real model weights (`>= 1 MiB`, not `demo_micro.asmie`).
    pub model_path: PathBuf,
    /// Prompt text (untrusted fields MUST already be nonce-fenced).
    pub prompt: String,
    /// Maximum new tokens to generate (default `128`).
    pub max_tokens: u32,
    /// Optional worker thread override (`0` = auto physical cores).
    pub threads: Option<u32>,
    /// Optional deterministic sampling temperature (default `0.0` greedy).
    pub temperature: Option<f32>,
    /// Optional `.asml` LoRA adapter path.
    pub lora_path: Option<PathBuf>,
    /// Optional 64-hex SHA-256 digest pinning `lora_path`.
    pub lora_sha256: Option<String>,
}

impl AsmieInferRequest {
    /// Creates a deterministic greedy structured inference request.
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>, prompt: impl Into<String>, max_tokens: u32) -> Self {
        Self {
            model_path: model_path.into(),
            prompt: prompt.into(),
            max_tokens: max_tokens.max(1),
            threads: None,
            temperature: Some(0.0),
            lora_path: None,
            lora_sha256: None,
        }
    }
}

/// Typed structured inference output decoded from `asmie-cli --json --json-mode`.
#[derive(Debug, Clone, PartialEq)]
pub struct AsmieTypedOutput<T> {
    /// Strictly deserialized inner JSON payload.
    pub payload: T,
    /// Raw outer JSON envelope returned by `asmie-cli`.
    pub raw_envelope: serde_json::Value,
    /// Elapsed wall-clock inference milliseconds.
    pub elapsed_ms: u64,
}

/// Adapter for `asmie` (`v0.5.0`) CLI, shared library, and loopback sidecar.
#[derive(Clone)]
pub struct AsmieBridge {
    asmie_root: PathBuf,
    cli_path: PathBuf,
    python_bin: PathBuf,
    runner: Arc<dyn BridgeCommandRunner>,
}

impl std::fmt::Debug for AsmieBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsmieBridge")
            .field("asmie_root", &self.asmie_root)
            .field("cli_path", &self.cli_path)
            .finish_non_exhaustive()
    }
}

impl AsmieBridge {
    /// Creates a production [`AsmieBridge`] rooted at `suite_root`.
    #[must_use]
    pub fn from_root(suite_root: &Path) -> Self {
        let asmie_root = suite_root.join("asmie");
        let cli_path = asmie_root.join("build").join("native").join("asmie-cli");
        Self {
            asmie_root,
            cli_path,
            python_bin: pinned_python3_path(),
            runner: TokioBridgeRunner::shared(),
        }
    }

    /// Creates an [`AsmieBridge`] with an explicit root, CLI path, and custom/mock runner.
    #[must_use]
    pub fn with_runner(
        asmie_root: impl Into<PathBuf>,
        cli_path: impl Into<PathBuf>,
        runner: Arc<dyn BridgeCommandRunner>,
    ) -> Self {
        Self {
            asmie_root: asmie_root.into(),
            cli_path: cli_path.into(),
            python_bin: pinned_python3_path(),
            runner,
        }
    }

    /// Inspects disk for `asmie-cli`, `libasmie.so`, `asmie_sidecar.py`, and `mcp_server`.
    #[must_use]
    pub fn detect_artifacts(&self) -> AsmieArtifacts {
        let native_dir = self.asmie_root.join("build").join("native");
        let shared_lib = [
            native_dir.join("libasmie.so.0.5.0"),
            native_dir.join("libasmie.so"),
        ]
        .into_iter()
        .find(|p| p.is_file());

        let sidecar = self
            .asmie_root
            .join("examples")
            .join("22_ollama_openai_sidecar")
            .join("asmie_sidecar.py");
        let mcp_bin = native_dir.join("examples").join("mcp_server");

        AsmieArtifacts {
            cli_path: is_executable_file(&self.cli_path).then(|| self.cli_path.clone()),
            shared_lib_path: shared_lib,
            sidecar_script_path: sidecar.is_file().then_some(sidecar),
            mcp_server_path: is_executable_file(&mcp_bin).then_some(mcp_bin),
        }
    }

    /// Validates that `model_path` exists, has a supported weight extension, is NOT the
    /// `demo_micro.asmie` test stub, and is at least [`MIN_REAL_MODEL_BYTES`] (`1 MiB`).
    ///
    /// # Errors
    /// Returns [`BridgeError::InvalidInput`] if the file is a `< 1 MiB` stub or unsupported,
    /// or [`BridgeError::Unavailable`] if the file does not exist.
    pub fn validate_model_file(model_path: &Path) -> Result<u64, BridgeError> {
        validate_cli_path("asmie model", model_path)?;
        let file_name = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if file_name == "demo_micro.asmie" || file_name.contains("demo_micro") {
            return Err(BridgeError::InvalidInput(format!(
                "refusing test stub model `{}` (real Tier-2 weights required)",
                model_path.display()
            )));
        }
        let ext = model_path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if !ALLOWED_MODEL_EXTENSIONS.contains(&ext.as_str()) {
            return Err(BridgeError::InvalidInput(format!(
                "unsupported asmie model extension `.{ext}` for {}",
                model_path.display()
            )));
        }
        let meta = std::fs::metadata(model_path).map_err(|_| {
            BridgeError::Unavailable(format!("asmie model not found: {}", model_path.display()))
        })?;
        if !meta.is_file() {
            return Err(BridgeError::InvalidInput(format!(
                "asmie model path is not a regular file: {}",
                model_path.display()
            )));
        }
        let size = meta.len();
        if size < MIN_REAL_MODEL_BYTES {
            return Err(BridgeError::InvalidInput(format!(
                "refusing stub/undersized model `{}` ({size} bytes < {MIN_REAL_MODEL_BYTES} bytes minimum)",
                model_path.display()
            )));
        }
        Ok(size)
    }

    /// Builds a hardened `asmie-cli` invocation with all verified v0.5.0 flags:
    /// `--json --json-mode --speculative layerskip --kv-type turboquant --repack --sandbox`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if `model_path` fails [`Self::validate_model_file`], `temperature`
    /// is non-finite or negative, `lora_sha256` is specified without `lora_path` or is malformed,
    /// `lora_path` starts with `-`, or `prompt` contains NUL bytes.
    pub fn build_infer_spec(
        &self,
        req: &AsmieInferRequest,
    ) -> Result<BridgeInvocation, BridgeError> {
        let _size = Self::validate_model_file(&req.model_path)?;
        if req.prompt.contains('\0') {
            return Err(BridgeError::InvalidInput(
                "asmie prompt contains forbidden NUL byte".to_string(),
            ));
        }

        let mut args = vec![
            "--model".to_string(),
            req.model_path.display().to_string(),
            "--prompt".to_string(),
            req.prompt.clone(),
            "--max-tokens".to_string(),
            req.max_tokens.max(1).to_string(),
            "--json".to_string(),
            "--json-mode".to_string(),
            "--speculative".to_string(),
            "layerskip".to_string(),
            "--kv-type".to_string(),
            "turboquant".to_string(),
            "--repack".to_string(),
            "--sandbox".to_string(),
        ];

        if let Some(temp) = req.temperature {
            if !temp.is_finite() || temp < 0.0 {
                return Err(BridgeError::InvalidInput(format!(
                    "invalid asmie temperature `{temp}` (must be finite and >= 0.0)"
                )));
            }
            let normalized = if temp == 0.0 { 0.0 } else { temp };
            args.push("--temp".to_string());
            args.push(format!("{normalized:.3}"));
        }
        if let Some(threads) = req.threads {
            args.push("--threads".to_string());
            args.push(threads.to_string());
        }
        if req.lora_sha256.is_some() && req.lora_path.is_none() {
            return Err(BridgeError::InvalidInput(
                "lora_sha256 requires lora_path to be set".to_string(),
            ));
        }
        if let Some(lora) = &req.lora_path {
            validate_cli_path("asmie lora", lora)?;
            args.push("--lora".to_string());
            args.push(lora.display().to_string());
            if let Some(sha) = &req.lora_sha256 {
                if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(BridgeError::InvalidInput(
                        "lora_sha256 must be a 64-character hex digest".to_string(),
                    ));
                }
                args.push("--lora-sha256".to_string());
                args.push(sha.clone());
            }
        }

        Ok(BridgeInvocation::new(&self.cli_path, args).with_timeout_secs(120))
    }

    /// Runs `asmie-cli` and strictly deserializes the generated JSON payload into `T`.
    ///
    /// Callers MUST annotate `T` with `#[serde(deny_unknown_fields)]` to enforce schema bounds
    /// beyond `--json-mode`'s RFC 8259 grammar check (`#14 §4`).
    ///
    /// # Errors
    /// Returns [`BridgeError`] if validation, execution, or strict JSON deserialization fails.
    pub async fn infer_typed<T: DeserializeOwned>(
        &self,
        req: &AsmieInferRequest,
    ) -> Result<AsmieTypedOutput<T>, BridgeError> {
        let inv = self.build_infer_spec(req)?;
        let out = self.runner.run(&inv).await?;
        let envelope: serde_json::Value = parse_json_stdout(&out, self.tool_id())?;

        let inner_json = if let Some(text) = envelope
            .get("text")
            .or_else(|| envelope.get("output"))
            .or_else(|| envelope.get("response"))
            .and_then(|v| v.as_str())
        {
            serde_json::from_str::<T>(text.trim()).map_err(|err| {
                BridgeError::InvocationFailed(format!(
                    "asmie generated payload failed strict typed schema: {err}"
                ))
            })?
        } else {
            serde_json::from_value::<T>(envelope.clone()).map_err(|err| {
                BridgeError::InvocationFailed(format!(
                    "asmie response failed strict typed schema: {err}"
                ))
            })?
        };

        Ok(AsmieTypedOutput {
            payload: inner_json,
            raw_envelope: envelope,
            elapsed_ms: out.elapsed_ms,
        })
    }

    /// Queries host CPU/ISA features via `asmie-cli --host-features --json`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if `asmie-cli` fails or returns invalid JSON.
    pub async fn host_features(&self) -> Result<serde_json::Value, BridgeError> {
        let inv = BridgeInvocation::new(
            &self.cli_path,
            vec!["--host-features".to_string(), "--json".to_string()],
        );
        let out = self.runner.run(&inv).await?;
        parse_json_stdout(&out, self.tool_id())
    }

    /// Builds a loopback-only (`127.0.0.1`) launch spec for `asmie_sidecar.py` using pinned
    /// `/usr/bin/python3`.
    ///
    /// # Errors
    /// Returns [`BridgeError`] if `asmie_sidecar.py` is absent or `model_path` fails validation.
    pub fn build_sidecar_spec(
        &self,
        model_path: &Path,
        port: u16,
    ) -> Result<BridgeInvocation, BridgeError> {
        let _size = Self::validate_model_file(model_path)?;
        let artifacts = self.detect_artifacts();
        let script = artifacts.sidecar_script_path.ok_or_else(|| {
            BridgeError::Unavailable("asmie_sidecar.py not found in asmie/examples".to_string())
        })?;
        Ok(BridgeInvocation::new(
            &self.python_bin,
            vec![
                script.display().to_string(),
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                port.to_string(),
                "--model".to_string(),
                model_path.display().to_string(),
                "--kv-type".to_string(),
                "turboquant".to_string(),
            ],
        ))
    }
}

#[async_trait]
impl EcosystemBridge for AsmieBridge {
    fn tool_id(&self) -> &'static str {
        "asmie"
    }

    async fn doctor(&self) -> AdapterStatus {
        if !is_executable_file(&self.cli_path) {
            let reason = if self.cli_path.is_file() {
                format!("asmie-cli at {} is not executable", self.cli_path.display())
            } else {
                format!("asmie-cli not found at {}", self.cli_path.display())
            };
            return AdapterStatus::Unavailable { reason };
        }
        let inv = BridgeInvocation::new(&self.cli_path, vec!["--version".to_string()]);
        match self.runner.run(&inv).await {
            Ok(out) if out.success() => AdapterStatus::Ready {
                location: self.cli_path.display().to_string(),
                version: extract_version_line(&out),
            },
            Ok(out) => AdapterStatus::Unavailable {
                reason: format!("asmie-cli --version exited {:?}", out.exit_code),
            },
            Err(err) => AdapterStatus::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    async fn metadata_json(&self) -> Result<serde_json::Value, BridgeError> {
        let artifacts = self.detect_artifacts();
        Ok(serde_json::json!({
            "tool": self.tool_id(),
            "artifacts": artifacts,
            "min_real_model_bytes": MIN_REAL_MODEL_BYTES,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::{BridgeOutput, MockBridgeRunner};

    #[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct DummyPlan {
        action: String,
    }

    fn create_valid_model(dir: &Path, name: &str) -> PathBuf {
        let p = dir.join(name);
        let f = std::fs::File::create(&p).expect("create model");
        f.set_len(MIN_REAL_MODEL_BYTES).expect("set model len");
        p
    }

    #[test]
    fn build_sidecar_spec_covers_valid_missing_script_and_invalid_model_paths() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let asmie_root = tmp.path().join("asmie");
        let cli_path = asmie_root.join("build/native/asmie-cli");
        let mock = Arc::new(MockBridgeRunner::new());
        let bridge = AsmieBridge::with_runner(&asmie_root, &cli_path, mock);
        assert!(format!("{bridge:?}").contains("AsmieBridge"));

        let model = create_valid_model(tmp.path(), "tier2-real.gguf");

        // 1. Missing sidecar script returns Unavailable.
        let missing = bridge.build_sidecar_spec(&model, 11434);
        assert!(matches!(missing, Err(BridgeError::Unavailable(_))));

        // 2. Undersized / stub model fails before sidecar check.
        let stub = tmp.path().join("demo_micro.asmie");
        std::fs::write(&stub, vec![0_u8; 64]).expect("write stub");
        assert!(matches!(
            bridge.build_sidecar_spec(&stub, 11434),
            Err(BridgeError::InvalidInput(_))
        ));

        // 3. Create sidecar script + shared lib and verify loopback-only invocation spec.
        let sidecar = asmie_root.join("examples/22_ollama_openai_sidecar/asmie_sidecar.py");
        std::fs::create_dir_all(sidecar.parent().expect("parent")).expect("mkdir");
        std::fs::write(&sidecar, "#!/usr/bin/env python3\n").expect("write sidecar");
        let lib_dir = asmie_root.join("build/native");
        std::fs::create_dir_all(&lib_dir).expect("mkdir native");
        std::fs::write(lib_dir.join("libasmie.so"), b"elf").expect("write lib");

        let spec = bridge
            .build_sidecar_spec(&model, 18080)
            .expect("valid sidecar spec");
        assert!(spec.args.windows(2).any(|w| w == ["--host", "127.0.0.1"]));
        assert!(spec.args.windows(2).any(|w| w == ["--port", "18080"]));
        assert!(spec
            .args
            .windows(2)
            .any(|w| w == ["--kv-type", "turboquant"]));
        assert!(spec
            .args
            .windows(2)
            .any(|w| w[0] == "--model" && w[1] == model.display().to_string()));
        assert_eq!(
            spec.args.first().map(String::as_str),
            Some(sidecar.to_string_lossy().as_ref())
        );

        let artifacts = bridge.detect_artifacts();
        assert_eq!(
            artifacts.sidecar_script_path.as_deref(),
            Some(sidecar.as_path())
        );
        assert!(artifacts.shared_lib_path.is_some());
    }

    #[test]
    fn validate_model_file_and_build_infer_spec_reject_malformed_inputs() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let bridge = AsmieBridge::from_root(tmp.path());

        // Unsupported extension, missing file, directory, undersized file.
        let bad_ext = tmp.path().join("weights.txt");
        std::fs::write(&bad_ext, vec![0_u8; 16]).expect("write");
        assert!(matches!(
            AsmieBridge::validate_model_file(&bad_ext),
            Err(BridgeError::InvalidInput(_))
        ));
        assert!(matches!(
            AsmieBridge::validate_model_file(&tmp.path().join("absent.gguf")),
            Err(BridgeError::Unavailable(_))
        ));
        let dir_as_model = tmp.path().join("dir.gguf");
        std::fs::create_dir_all(&dir_as_model).expect("mkdir");
        assert!(matches!(
            AsmieBridge::validate_model_file(&dir_as_model),
            Err(BridgeError::InvalidInput(_))
        ));
        let small = tmp.path().join("small.gguf");
        std::fs::write(&small, vec![0_u8; 128]).expect("write small");
        assert!(matches!(
            AsmieBridge::validate_model_file(&small),
            Err(BridgeError::InvalidInput(_))
        ));

        let model = create_valid_model(tmp.path(), "model.gguf");

        // NUL prompt rejected.
        let nul_req = AsmieInferRequest::new(&model, "hi\0there", 32);
        assert!(matches!(
            bridge.build_infer_spec(&nul_req),
            Err(BridgeError::InvalidInput(_))
        ));

        // Negative / NaN temperature rejected.
        let mut neg_temp = AsmieInferRequest::new(&model, "ok", 32);
        neg_temp.temperature = Some(-0.1);
        assert!(matches!(
            bridge.build_infer_spec(&neg_temp),
            Err(BridgeError::InvalidInput(_))
        ));
        neg_temp.temperature = Some(f32::NAN);
        assert!(matches!(
            bridge.build_infer_spec(&neg_temp),
            Err(BridgeError::InvalidInput(_))
        ));

        // lora_sha256 without lora_path rejected.
        let mut orphan_sha = AsmieInferRequest::new(&model, "ok", 32);
        orphan_sha.lora_sha256 = Some("a".repeat(64));
        assert!(matches!(
            bridge.build_infer_spec(&orphan_sha),
            Err(BridgeError::InvalidInput(_))
        ));

        // Invalid lora_sha256 hex rejected; valid lora + threads + -0.0 temp accepted.
        let mut bad_sha = AsmieInferRequest::new(&model, "ok", 32);
        bad_sha.lora_path = Some(tmp.path().join("adapter.asml"));
        bad_sha.lora_sha256 = Some("not-64-hex".into());
        assert!(matches!(
            bridge.build_infer_spec(&bad_sha),
            Err(BridgeError::InvalidInput(_))
        ));

        let mut full_req = AsmieInferRequest::new(&model, "ok", 0);
        full_req.temperature = Some(-0.0);
        full_req.threads = Some(4);
        full_req.lora_path = Some(tmp.path().join("adapter.asml"));
        full_req.lora_sha256 = Some("0123456789abcdef".repeat(4));
        let inv = bridge.build_infer_spec(&full_req).expect("valid full spec");
        assert!(inv.args.windows(2).any(|w| w == ["--threads", "4"]));
        assert!(inv.args.windows(2).any(|w| w == ["--temp", "0.000"]));
        assert!(inv.args.windows(2).any(|w| w == ["--max-tokens", "1"]));
        assert!(inv.args.iter().any(|a| a == "--lora-sha256"));
    }

    #[tokio::test]
    async fn infer_typed_handles_envelopes_malformed_json_host_features_and_doctor() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let cli_path = tmp.path().join("asmie-cli");
        let model = create_valid_model(tmp.path(), "model.gguf");
        let mock = Arc::new(MockBridgeRunner::new());
        let bridge = AsmieBridge::with_runner(tmp.path(), &cli_path, mock.clone());

        // 1. Direct JSON object envelope (no text/output/response wrapper).
        mock.push_ok(r#"{"action":"inspect"}"#);
        let req = AsmieInferRequest::new(&model, "decide", 16);
        let out: AsmieTypedOutput<DummyPlan> = bridge.infer_typed(&req).await.expect("direct json");
        assert_eq!(out.payload.action, "inspect");

        // 2. Malformed JSON inside `text` envelope -> InvocationFailed.
        mock.push_ok(r#"{"text":"{not valid json"}"#);
        let bad_inner = bridge.infer_typed::<DummyPlan>(&req).await;
        assert!(matches!(bad_inner, Err(BridgeError::InvocationFailed(_))));

        // 3. Direct envelope with unknown field fails strict `deny_unknown_fields`.
        mock.push_ok(r#"{"action":"inspect","extra":1}"#);
        let bad_direct = bridge.infer_typed::<DummyPlan>(&req).await;
        assert!(matches!(bad_direct, Err(BridgeError::InvocationFailed(_))));

        // 4. host_features & metadata_json.
        mock.push_ok(r#"{"avx2":true}"#);
        let feats = bridge.host_features().await.expect("host features");
        assert_eq!(feats["avx2"], true);
        let meta = bridge.metadata_json().await.expect("metadata");
        assert_eq!(meta["tool"], "asmie");

        // 5. doctor: missing binary, then executable with non-zero exit and runner error.
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("not found")
        ));

        std::fs::write(&cli_path, b"#!/bin/sh\necho asmie 0.5.0\n").expect("write cli");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&cli_path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        mock.push_output(BridgeOutput {
            exit_code: Some(2),
            stderr: "boom".into(),
            ..BridgeOutput::default()
        });
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("exited Some(2)")
        ));

        mock.push_unavailable("spawn err");
        assert!(matches!(
            bridge.doctor().await,
            AdapterStatus::Unavailable { ref reason } if reason.contains("spawn err")
        ));
    }
}
