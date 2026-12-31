//! Native Zero-External-Dep Stdio JSON-RPC 2.0 MCP Server (`2025-11-25` / `2025-06-18`).
//!
//! Security invariants:
//! - Strict `-32600` pre-`initialize` lifecycle gate: `tools/list` and `tools/call` are
//!   rejected until `initialize` succeeds.
//! - Hard `16 MiB` frame cap, duplicate `Content-Length` rejection, and recursive `\u0000`
//!   NUL-byte rejection.
//! - `--profile core` (22 strictly read-only tools) vs `--profile full` (27 tools: adds 5
//!   local-only write/sync/steering/CVD tools; ZERO bug bounty platform auto-submission!).
//! - Universal `format: "json" | "compact"` (LEANE prefix-factored blocks) and deterministic
//!   3-tier `max_tokens` (`UTF-8 bytes / 4`) budgeting across all tools (errors never truncated).
//! - Canonical workspace confinement (`realpath` jail) for all path-accepting tools.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};
use lodestone_core::{
    now_unix_secs, sanitize_ansi_cwe150, CapabilitySinkPolicy, FidesLabel, ScopeAction,
    ScopeCandidate, ScopeEvaluator, SecretRedactor, SinkKind, StateStore,
};
use lodestone_evidence::{
    verify_evidence_bundle, verifying_key_from_hex, CollisionCandidate, EgoDirection, EgoQuery,
    LabeledFacet, DEFAULT_EGO_HOPS, DEFAULT_EGO_LIMIT_EDGES, DEFAULT_EGO_LIMIT_NODES,
};
use lodestone_runner::TargetFootprintInput;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt,
    BufReader as AsyncBufReader, BufWriter as AsyncBufWriter,
};

use crate::control_plane::{
    AlertCounts, AlertSeverity, AuthLanesSnapshot, CollisionCheckQuery, SteeringAction,
    SteeringCommand,
};
use crate::daemon::DaemonState;

/// Hard JSON-RPC frame size ceiling (`16 MiB`).
pub const MAX_MCP_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Maximum length of a single LSP header line (`8 KiB`).
const MAX_MCP_HEADER_LINE_BYTES: usize = 8 * 1024;

/// Maximum number of LSP header lines accepted per frame.
const MAX_MCP_HEADER_LINES: usize = 32;

/// Hard maximum query limit accepted by list/ranking MCP tools (prevents OOM DoS).
pub const MAX_MCP_QUERY_LIMIT: usize = 500;

/// Maximum sub-calls permitted inside a single read-only `mcp_batch` invocation (`#409`).
pub const MAX_MCP_BATCH_CALLS: usize = 8;

/// Minimum `max_tokens` budget accepted by universal MCP 3-tier response budgeting (`#409`).
pub const MIN_MCP_MAX_TOKENS: usize = 32;

/// Maximum JSON nesting depth accepted in MCP requests (prevents stack/CPU DoS).
pub const MAX_MCP_JSON_DEPTH: usize = 64;

/// Incremental read chunk size (`64 KiB`) for LSP `Content-Length` bodies.
const LSP_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Supported MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-11-25";

/// Tool exposure profile for `lodestone mcp`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpProfile {
    /// 22 strictly read-only tools (default).
    #[default]
    Core,
    /// All 27 tools (adds local scope/Chaos sync, policy export, CVD draft prep, and per-bounty
    /// steering; ZERO auto-submit).
    Full,
}

/// Wire output format selectable on every MCP tool call (`"json"` default or `"compact"` LEANE).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpOutputFormat {
    /// Standard structured JSON text (default, 100% backwards-compatible).
    #[default]
    Json,
    /// Compact 1-space-indented LEANE wire grammar with prefix factoring and honest abstentions.
    Compact,
}

/// Core 22 read-only tool names.
pub const CORE_MCP_TOOLS: &[&str] = &[
    "doctor",
    "scope_list",
    "scope_eval",
    "chaos_status",
    "rank_targets",
    "scorecard",
    "hypotheses_list",
    "findings_list",
    "verify_evidence",
    "sync_status",
    "alerts_list",
    "footprint_batch",
    "collision_check",
    "gatekeeper_status",
    "competition_race",
    "posture_drift",
    "blast_radius_scan",
    "policy_matrix_audit",
    "chain_shapley_cluster",
    "state_search",
    "chain_ego",
    "mcp_batch",
];

/// Full 27 tool names (22 core + 5 local-only action/steering tools).
pub const FULL_MCP_TOOLS: &[&str] = &[
    "doctor",
    "scope_list",
    "scope_eval",
    "chaos_status",
    "rank_targets",
    "scorecard",
    "hypotheses_list",
    "findings_list",
    "verify_evidence",
    "sync_status",
    "alerts_list",
    "footprint_batch",
    "collision_check",
    "gatekeeper_status",
    "competition_race",
    "posture_drift",
    "blast_radius_scan",
    "policy_matrix_audit",
    "chain_shapley_cluster",
    "state_search",
    "chain_ego",
    "mcp_batch",
    "scope_sync",
    "chaos_sync",
    "export_policy",
    "prepare_cvd_draft",
    "steer_program",
];

/// Stateful MCP JSON-RPC 2.0 protocol handler.
pub struct McpServer {
    daemon: Arc<DaemonState>,
    profile: McpProfile,
    workspace_canonical: Option<PathBuf>,
    initialized: bool,
}

impl McpServer {
    /// Creates a new [`McpServer`] confined to `workspace_root`.
    ///
    /// Fails closed on all path-accepting tools if `workspace_root` cannot be canonicalized.
    #[must_use]
    pub fn new(daemon: Arc<DaemonState>, profile: McpProfile, workspace_root: PathBuf) -> Self {
        let workspace_canonical = std::fs::canonicalize(&workspace_root).ok();
        Self {
            daemon,
            profile,
            workspace_canonical,
            initialized: false,
        }
    }

    /// Returns whether the MCP `initialize` handshake has completed.
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Handles a single JSON-RPC 2.0 request value and returns an optional response value
    /// (`None` for notifications without an `id`).
    pub async fn handle_message(&mut self, msg: Value) -> Option<Value> {
        if json_exceeds_depth(&msg, MAX_MCP_JSON_DEPTH) {
            return Some(rpc_error(
                Value::Null,
                -32602,
                "Invalid params: JSON nesting depth exceeds limit",
            ));
        }

        let Some(obj) = msg.as_object() else {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request: expected JSON-RPC 2.0 object (batch arrays unsupported)",
            ));
        };

        if contains_nul_byte(&msg) {
            let safe_id = obj
                .get("id")
                .filter(|v| matches!(v, Value::String(_) | Value::Number(_)))
                .cloned()
                .unwrap_or(Value::Null);
            return Some(rpc_error(
                safe_id,
                -32602,
                "Invalid params: NUL byte rejected fail-closed",
            ));
        }

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            let safe_id = obj
                .get("id")
                .filter(|v| matches!(v, Value::String(_) | Value::Number(_)))
                .cloned()
                .unwrap_or(Value::Null);
            return Some(rpc_error(
                safe_id,
                -32600,
                "Invalid Request: `jsonrpc` must be \"2.0\"",
            ));
        }

        let req_id_opt = match obj.get("id") {
            None => None,
            Some(v @ (Value::String(_) | Value::Number(_))) => Some(v.clone()),
            Some(_) => {
                return Some(rpc_error(
                    Value::Null,
                    -32600,
                    "Invalid Request: `id` must be a string or number (null/composite ids rejected)",
                ));
            }
        };

        let Some(method) = obj
            .get("method")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty())
        else {
            return Some(rpc_error(
                req_id_opt.unwrap_or(Value::Null),
                -32600,
                "Invalid Request: missing or invalid `method`",
            ));
        };
        let params = obj.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no `id`.
        if method == "notifications/initialized" || method == "initialized" {
            return None;
        }
        let req_id = req_id_opt?;

        if method == "ping" {
            return Some(rpc_result(req_id, json!({})));
        }

        if method == "initialize" {
            let requested = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(MCP_PROTOCOL_VERSION);
            let negotiated = match requested {
                "2025-11-25" | "2025-06-18" | "2025-03-26" | "2024-11-05" => requested,
                _ => MCP_PROTOCOL_VERSION,
            };
            self.initialized = true;
            return Some(rpc_result(
                req_id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "lodestone",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ));
        }

        // Strict pre-initialize lifecycle gate (-32600).
        if !self.initialized {
            return Some(rpc_error(
                req_id,
                -32600,
                "Invalid Request: server not initialized (call `initialize` first)",
            ));
        }

        match method {
            "tools/list" => Some(rpc_result(
                req_id,
                json!({ "tools": tool_definitions(self.profile) }),
            )),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(Value::as_str) else {
                    return Some(rpc_error(req_id, -32602, "missing tool `name`"));
                };
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let allowed = match self.profile {
                    McpProfile::Core => CORE_MCP_TOOLS,
                    McpProfile::Full => FULL_MCP_TOOLS,
                };
                if !allowed.contains(&name) {
                    return Some(rpc_error(
                        req_id,
                        -32601,
                        &format!(
                            "tool `{name}` is unavailable under MCP profile `{:?}`",
                            self.profile
                        ),
                    ));
                }
                let (clean_args, format, max_tokens) = match extract_envelope_controls(&args) {
                    Ok(ctrl) => ctrl,
                    Err(err) => {
                        let safe_err = SecretRedactor::new().scrub(&err.to_string());
                        return Some(rpc_result(
                            req_id,
                            json!({
                                "content": [{ "type": "text", "text": format!("error: {safe_err}") }],
                                "isError": true
                            }),
                        ));
                    }
                };
                let query_hint = clean_args
                    .get("query")
                    .and_then(Value::as_str)
                    .or_else(|| clean_args.get("program_id").and_then(Value::as_str))
                    .map(str::to_owned);
                match Box::pin(self.dispatch_tool(name, &clean_args)).await {
                    Ok(structured) => {
                        let (budgeted, text) = apply_token_budget(
                            name,
                            structured,
                            format,
                            max_tokens,
                            query_hint.as_deref(),
                        );
                        Some(rpc_result(
                            req_id,
                            json!({
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": budgeted,
                                "isError": false
                            }),
                        ))
                    }
                    Err(err) => {
                        // Error payloads are NEVER truncated by `max_tokens` (`#409`).
                        let safe_err = SecretRedactor::new().scrub(&err.to_string());
                        Some(rpc_result(
                            req_id,
                            json!({
                                "content": [{ "type": "text", "text": format!("error: {safe_err}") }],
                                "isError": true
                            }),
                        ))
                    }
                }
            }
            _ => Some(rpc_error(
                req_id,
                -32601,
                &format!("Method not found: `{method}`"),
            )),
        }
    }

    fn resolve_confined_path(&self, raw: &str, must_exist: bool) -> Result<PathBuf> {
        let workspace_root = self
            .workspace_canonical
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MCP workspace root could not be canonicalized"))?;
        if raw.trim().is_empty() || raw.contains('\0') {
            bail!("invalid empty or NUL-containing path");
        }
        let candidate = Path::new(raw);
        for comp in candidate.components() {
            if matches!(comp, Component::ParentDir | Component::Prefix(_)) {
                bail!("path traversal component rejected in `{raw}`");
            }
        }
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            workspace_root.join(candidate)
        };
        if must_exist {
            let canon = std::fs::canonicalize(&joined)?;
            if !canon.starts_with(workspace_root) {
                bail!("path `{raw}` escapes MCP workspace root");
            }
            Ok(canon)
        } else {
            // Walk up to deepest existing ancestor and verify confinement BEFORE creating
            // any directory on disk so outside paths or escaping symlinks never mutate disk.
            let mut ancestor = joined.as_path();
            let mut missing_tail: Vec<std::ffi::OsString> = Vec::new();
            while !ancestor.exists() {
                let name = ancestor
                    .file_name()
                    .ok_or_else(|| anyhow::anyhow!("path `{raw}` has no existing ancestor"))?;
                missing_tail.push(name.to_os_string());
                ancestor = ancestor
                    .parent()
                    .ok_or_else(|| anyhow::anyhow!("path `{raw}` escapes filesystem root"))?;
            }
            let canon_ancestor = std::fs::canonicalize(ancestor)?;
            if !canon_ancestor.starts_with(workspace_root) {
                bail!("output path `{raw}` escapes MCP workspace root");
            }
            let mut target = canon_ancestor;
            for seg in missing_tail.into_iter().rev() {
                target.push(seg);
            }
            std::fs::create_dir_all(&target)?;
            let canon = std::fs::canonicalize(&target)?;
            if !canon.starts_with(workspace_root) {
                bail!("output path `{raw}` escapes MCP workspace root");
            }
            Ok(canon)
        }
    }

    fn is_forbidden_sensitive_path(&self, canonical_path: &Path) -> bool {
        if let Ok(data_dir_canon) = std::fs::canonicalize(&self.daemon.config.data_dir) {
            if canonical_path.starts_with(&data_dir_canon) {
                return true;
            }
        }
        if let Ok(key_canon) = std::fs::canonicalize(self.daemon.config.signing_key_path()) {
            if canonical_path == key_canon {
                return true;
            }
        }
        let Some(fname) = canonical_path.file_name().and_then(|s| s.to_str()) else {
            return true;
        };
        let lower = fname.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "lodestone-signing.key"
                | "ui-session.csrf"
                | "steering-state.json"
                | "gatekeeper-ledger.json"
        ) || [
            ".sqlite",
            ".sqlite3",
            ".sqlite-wal",
            ".sqlite-shm",
            ".sqlite3-wal",
            ".sqlite3-shm",
            ".db",
            ".db-wal",
            ".db-shm",
            ".key",
            ".pem",
            ".csrf",
        ]
        .iter()
        .any(|suffix| lower.ends_with(suffix))
    }

    async fn dispatch_tool(&self, name: &str, args: &Value) -> Result<Value> {
        match name {
            "doctor" => Ok(serde_json::to_value(self.daemon.doctor_report().await)?),
            "scope_list" => {
                let progs = self.daemon.store.list_programs().await?;
                Ok(json!({ "count": progs.len(), "programs": progs }))
            }
            "scope_eval" => {
                let target = args
                    .get("target")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `target` argument"))?;
                let action = match args.get("action").and_then(Value::as_str) {
                    None | Some("passive") => ScopeAction::Passive,
                    Some("active_safe") => ScopeAction::ActiveSafe,
                    Some("authorized_auth_diff") => ScopeAction::AuthorizedAuthDiff,
                    Some("whitebox_repo") => ScopeAction::WhiteboxRepo,
                    Some(other) => bail!(
                        "invalid `action` `{other}` (expected passive, active_safe, authorized_auth_diff, or whitebox_repo)"
                    ),
                };
                let ast = self.daemon.compile_fleet_scope_ast().await?;
                let cand = if starts_with_http_scheme(target) {
                    ScopeCandidate::Url {
                        url: target.to_owned(),
                    }
                } else if let Ok(ip) = target.parse() {
                    ScopeCandidate::Ip { ip }
                } else {
                    ScopeCandidate::Host {
                        host: target.to_owned(),
                    }
                };
                let decision = ast.evaluate(&cand, action);
                Ok(serde_json::to_value(decision)?)
            }
            "chaos_status" => self.daemon.chaos_status_summary().await,
            "rank_targets" => {
                let limit = clamp_mcp_limit(args.get("limit").and_then(Value::as_u64), 20);
                let ranked = self.daemon.rank_targets_enriched(limit).await?;
                Ok(json!({ "count": ranked.len(), "rankings": ranked }))
            }
            "scorecard" => {
                let include_fdr = match args.get("fdr") {
                    None | Some(Value::Null) => false,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => bail!("`fdr` must be a boolean when provided"),
                };
                if include_fdr {
                    Ok(serde_json::to_value(
                        self.daemon.scorecard_with_fdr(None).await?,
                    )?)
                } else {
                    Ok(serde_json::to_value(self.daemon.scorecard())?)
                }
            }
            "hypotheses_list" => {
                let program_id = args.get("program_id").and_then(Value::as_str);
                let limit = clamp_mcp_limit(args.get("limit").and_then(Value::as_u64), 50);
                let hyps = self.daemon.list_all_hypotheses(program_id, limit).await?;
                Ok(json!({ "count": hyps.len(), "hypotheses": hyps }))
            }
            "findings_list" => {
                let program_id = args.get("program_id").and_then(Value::as_str);
                let limit = clamp_mcp_limit(args.get("limit").and_then(Value::as_u64), 50);
                let include_oam = args.get("oam").and_then(Value::as_bool).unwrap_or(false);
                let findings = self
                    .daemon
                    .list_redacted_findings(program_id, None, limit)
                    .await?;
                let chain_analysis = self.daemon.analyze_chains(program_id, include_oam).await?;
                let chains: Vec<_> = chain_analysis
                    .programs
                    .iter()
                    .flat_map(|p| p.chains.iter().cloned())
                    .collect();
                Ok(json!({
                    "count": findings.len(),
                    "findings": findings,
                    "chains": chains,
                    "chain_analysis": chain_analysis,
                    "zero_auto_submission_enforced": true
                }))
            }
            "verify_evidence" => {
                let raw_path = args
                    .get("bundle_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `bundle_path` argument"))?;
                let confined = self.resolve_confined_path(raw_path, true)?;
                if let Some(ws_root) = self.workspace_canonical.as_ref() {
                    let candidate = Path::new(raw_path);
                    let joined = if candidate.is_absolute() {
                        candidate.to_path_buf()
                    } else {
                        ws_root.join(candidate)
                    };
                    if let Ok(meta) = std::fs::symlink_metadata(&joined) {
                        if meta.file_type().is_symlink() {
                            bail!("`bundle_path` must not be a symlink");
                        }
                    }
                }
                if self.is_forbidden_sensitive_path(&confined) {
                    bail!("refusing to read sensitive daemon key or store file via MCP");
                }
                let content = crate::config::read_regular_file_utf8_bounded(
                    &confined,
                    MAX_MCP_FRAME_BYTES,
                    "evidence bundle",
                )
                .map_err(|err| {
                    if err.to_string().contains("not valid UTF-8") {
                        anyhow::anyhow!("invalid EvidenceBundleV1 JSON payload")
                    } else {
                        err
                    }
                })?;
                let bundle: lodestone_core::EvidenceBundleV1 = serde_json::from_str(&content)
                    .map_err(|_| anyhow::anyhow!("invalid EvidenceBundleV1 JSON payload"))?;
                let expected_pk = match args.get("expected_pubkey_hex").and_then(Value::as_str) {
                    Some(hex_str) if !hex_str.trim().is_empty() => {
                        Some(verifying_key_from_hex(hex_str)?)
                    }
                    _ => None,
                };
                let report = verify_evidence_bundle(&bundle, expected_pk.as_ref())?;
                Ok(serde_json::to_value(report)?)
            }
            "sync_status" => {
                let cursors = self.daemon.store.list_sync_cursors().await?;
                let seq = self.daemon.store.current_sync_seq().await?;
                Ok(json!({
                    "shard_index": self.daemon.config.shard.index,
                    "shard_total": self.daemon.config.shard.total,
                    "current_sync_seq": seq,
                    "peer_cursors": cursors
                }))
            }
            "alerts_list" => {
                let severity_filter = match args.get("severity") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) if s.eq_ignore_ascii_case("critical") => {
                        Some(AlertSeverity::Critical)
                    }
                    Some(Value::String(s)) if s.eq_ignore_ascii_case("warn") => {
                        Some(AlertSeverity::Warn)
                    }
                    Some(Value::String(s)) if s.eq_ignore_ascii_case("info") => {
                        Some(AlertSeverity::Info)
                    }
                    Some(other) => {
                        bail!("invalid `severity` `{other}` (expected critical, warn, or info)")
                    }
                };
                let program_filter = match args.get("program_id") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => {
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            None
                        } else {
                            Some(trimmed.to_owned())
                        }
                    }
                    Some(_) => bail!("`program_id` must be a string when provided"),
                };
                let mut alerts = self.daemon.alerts_snapshot().await?;
                if let Some(sev) = severity_filter {
                    alerts.retain(|a| a.severity == sev);
                }
                if let Some(pid) = program_filter.as_deref() {
                    alerts.retain(|a| a.program_id.as_deref() == Some(pid));
                }
                let alert_counts = AlertCounts::from_alerts(&alerts);
                Ok(json!({
                    "alerts": alerts,
                    "alert_counts": alert_counts
                }))
            }
            "footprint_batch" => {
                let custom_inputs: Option<Vec<TargetFootprintInput>> = match args.get("inputs") {
                    None | Some(Value::Null) => None,
                    Some(raw) => {
                        let parsed: Vec<TargetFootprintInput> =
                            serde_json::from_value(raw.clone())?;
                        if parsed.len() > MAX_MCP_QUERY_LIMIT {
                            bail!(
                                "`inputs` count {} exceeds MAX_MCP_QUERY_LIMIT ({MAX_MCP_QUERY_LIMIT})",
                                parsed.len()
                            );
                        }
                        Some(parsed)
                    }
                };
                let plan = self
                    .daemon
                    .footprint_batch_plan(custom_inputs.as_deref())
                    .await?;
                let sessions = self
                    .daemon
                    .steering
                    .lock()
                    .sessions()
                    .list_metadata()
                    .to_vec();
                Ok(serde_json::to_value(AuthLanesSnapshot { plan, sessions })?)
            }
            "collision_check" => {
                let query = parse_collision_check_query(args)?;
                let result = self.daemon.check_collision_and_pivots(&query).await?;
                Ok(json!({
                    "assessment": &result.assessment,
                    "advisory": &result.advisory,
                    "non_colliding_pivots": &result.advisory.pivots
                }))
            }
            "gatekeeper_status" => Ok(serde_json::to_value(
                self.daemon.gatekeeper_status_snapshot(),
            )?),
            "competition_race" => {
                let program_id = optional_nonempty_str(args, "program_id")?;
                let summary = self
                    .daemon
                    .competition_race_snapshot(program_id.as_deref())
                    .await?;
                Ok(serde_json::to_value(summary)?)
            }
            "posture_drift" => {
                let program_id = optional_nonempty_str(args, "program_id")?;
                let summary = self
                    .daemon
                    .posture_drift_report(program_id.as_deref())
                    .await?;
                Ok(serde_json::to_value(summary)?)
            }
            "blast_radius_scan" => {
                let program_id = optional_nonempty_str(args, "program_id")?;
                let finding_class = optional_nonempty_str(args, "finding_class")?;
                let custom_facets: Option<Vec<LabeledFacet>> = match args.get("facets") {
                    None | Some(Value::Null) => None,
                    Some(raw) => {
                        if let Some(arr) = raw.as_array() {
                            if arr.len() > MAX_MCP_QUERY_LIMIT {
                                bail!(
                                    "`facets` count {} exceeds MAX_MCP_QUERY_LIMIT ({MAX_MCP_QUERY_LIMIT})",
                                    arr.len()
                                );
                            }
                        }
                        let parsed: Vec<LabeledFacet> = serde_json::from_value(raw.clone())?;
                        Some(parsed)
                    }
                };
                let report = self
                    .daemon
                    .blast_radius_scan_with_facets(
                        program_id.as_deref(),
                        finding_class.as_deref(),
                        custom_facets.as_deref(),
                    )
                    .await?;
                Ok(serde_json::to_value(report)?)
            }
            "policy_matrix_audit" => {
                let program_id = optional_nonempty_str(args, "program_id")?;
                let summaries = self
                    .daemon
                    .policy_matrix_audit(program_id.as_deref())
                    .await?;
                Ok(json!({
                    "count": summaries.len(),
                    "summaries": summaries,
                    "passive_analysis_only": true,
                    "auto_submit_prohibited": true
                }))
            }
            "chain_shapley_cluster" => {
                let program_id = optional_nonempty_str(args, "program_id")?;
                let snapshot = self
                    .daemon
                    .chain_shapley_cluster(program_id.as_deref())
                    .await?;
                Ok(serde_json::to_value(snapshot)?)
            }
            "state_search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("missing non-empty `query` argument"))?;
                let entity_kind = optional_nonempty_str(args, "entity_kind")?;
                let program_id = optional_nonempty_str(args, "program_id")?;
                let limit = clamp_mcp_limit(args.get("limit").and_then(Value::as_u64), 25);
                let hits = self
                    .daemon
                    .search_fts(query, entity_kind.as_deref(), program_id.as_deref(), limit)
                    .await?;
                Ok(json!({
                    "query": sanitize_ansi_cwe150(&SecretRedactor::new().scrub(query)),
                    "count": hits.len(),
                    "hits": hits,
                }))
            }
            "chain_ego" => {
                let program_id = args
                    .get("program_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("missing non-empty `program_id` argument"))?
                    .to_owned();
                let seeds: Vec<String> = match args.get("seeds") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(arr)) => {
                        if arr.len() > 64 {
                            bail!("`seeds` exceeds maximum 64 entries");
                        }
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item.as_str().ok_or_else(|| {
                                anyhow::anyhow!("`seeds` entries must be strings")
                            })?;
                            out.push(s.to_owned());
                        }
                        out
                    }
                    Some(_) => bail!("`seeds` must be an array of node_id strings"),
                };
                let hops = match args.get("hops") {
                    None | Some(Value::Null) => DEFAULT_EGO_HOPS,
                    Some(v) => {
                        let raw = v
                            .as_u64()
                            .ok_or_else(|| anyhow::anyhow!("`hops` must be an integer in 1..=2"))?;
                        u8::try_from(raw.clamp(1, 2)).unwrap_or(2)
                    }
                };
                let direction = match args.get("direction") {
                    None | Some(Value::Null) => EgoDirection::Both,
                    Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                        "out" => EgoDirection::Out,
                        "in" => EgoDirection::In,
                        "both" => EgoDirection::Both,
                        other => {
                            bail!("invalid `direction` `{other}` (expected \"out\", \"in\", or \"both\")")
                        }
                    },
                    Some(_) => bail!("`direction` must be a string (\"out\", \"in\", or \"both\")"),
                };
                let edge_kinds: Vec<String> = match args.get("edge_kinds") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(arr)) => {
                        if arr.len() > 32 {
                            bail!("`edge_kinds` exceeds maximum 32 entries");
                        }
                        let mut out = Vec::with_capacity(arr.len());
                        for item in arr {
                            let s = item.as_str().ok_or_else(|| {
                                anyhow::anyhow!("`edge_kinds` entries must be strings")
                            })?;
                            out.push(s.to_owned());
                        }
                        out
                    }
                    Some(_) => bail!("`edge_kinds` must be an array of strings"),
                };
                let limit_nodes = args
                    .get("limit_nodes")
                    .and_then(Value::as_u64)
                    .map_or(DEFAULT_EGO_LIMIT_NODES, |n| {
                        usize::try_from(n).unwrap_or(128).clamp(1, 128)
                    });
                let limit_edges = args
                    .get("limit_edges")
                    .and_then(Value::as_u64)
                    .map_or(DEFAULT_EGO_LIMIT_EDGES, |n| {
                        usize::try_from(n).unwrap_or(256).clamp(1, 256)
                    });
                let as_of_unix = match args.get("as_of_unix") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_i64()
                            .ok_or_else(|| anyhow::anyhow!("`as_of_unix` must be an integer"))?,
                    ),
                };
                let query = EgoQuery {
                    program_id,
                    seeds,
                    hops,
                    direction,
                    edge_kinds,
                    limit_nodes,
                    limit_edges,
                    as_of_unix,
                };
                let resp = self.daemon.chain_ego_neighborhood(&query).await?;
                Ok(serde_json::to_value(resp)?)
            }
            "mcp_batch" => {
                let Some(calls) = args.get("calls").and_then(Value::as_array) else {
                    bail!("missing required `calls` array for `mcp_batch`");
                };
                if calls.is_empty() {
                    bail!("`mcp_batch` requires at least 1 call in `calls`");
                }
                if calls.len() > MAX_MCP_BATCH_CALLS {
                    bail!(
                        "`mcp_batch` exceeds hard cap of {MAX_MCP_BATCH_CALLS} calls (got {})",
                        calls.len()
                    );
                }
                // Pre-validate EVERY sub-call strictly against the read-only core allowlist
                // BEFORE executing any call (fail-closed: zero mutations, zero nesting!).
                let mut validated: Vec<(String, Value)> = Vec::with_capacity(calls.len());
                for (idx, item) in calls.iter().enumerate() {
                    let Some(call_name) = item.get("name").and_then(Value::as_str) else {
                        bail!("`mcp_batch` calls[{idx}] missing string `name`");
                    };
                    if call_name == "mcp_batch" {
                        bail!("`mcp_batch` rejects nested `mcp_batch` calls fail-closed");
                    }
                    if !CORE_MCP_TOOLS.contains(&call_name) {
                        bail!(
                            "`mcp_batch` rejected non-read-only or unknown tool `{call_name}` at calls[{idx}] (strict read-only allowlist)"
                        );
                    }
                    let call_args = item.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    validated.push((call_name.to_owned(), call_args));
                }

                let mut results = Vec::with_capacity(validated.len());
                for (idx, (call_name, call_args)) in validated.into_iter().enumerate() {
                    let (clean_args, sub_fmt, sub_budget) =
                        match extract_envelope_controls(&call_args) {
                            Ok(ctrl) => ctrl,
                            Err(err) => {
                                let safe_err = SecretRedactor::new().scrub(&err.to_string());
                                results.push(json!({
                                    "index": idx,
                                    "name": call_name,
                                    "ok": false,
                                    "error": safe_err
                                }));
                                continue;
                            }
                        };
                    let sub_hint = clean_args
                        .get("query")
                        .and_then(Value::as_str)
                        .or_else(|| clean_args.get("program_id").and_then(Value::as_str))
                        .map(str::to_owned);
                    match Box::pin(self.dispatch_tool(&call_name, &clean_args)).await {
                        Ok(val) => {
                            let (budgeted, wire) = apply_token_budget(
                                &call_name,
                                val,
                                sub_fmt,
                                sub_budget,
                                sub_hint.as_deref(),
                            );
                            if matches!(sub_fmt, McpOutputFormat::Compact) {
                                results.push(json!({
                                    "index": idx,
                                    "name": call_name,
                                    "ok": true,
                                    "compact": wire,
                                    "result": budgeted,
                                }));
                            } else {
                                results.push(json!({
                                    "index": idx,
                                    "name": call_name,
                                    "ok": true,
                                    "result": budgeted,
                                }));
                            }
                        }
                        Err(err) => {
                            let safe_err = SecretRedactor::new().scrub(&err.to_string());
                            results.push(json!({
                                "index": idx,
                                "name": call_name,
                                "ok": false,
                                "error": safe_err,
                            }));
                        }
                    }
                }
                Ok(json!({
                    "count": results.len(),
                    "results": results,
                }))
            }
            "scope_sync" => {
                let offline_only = args
                    .get("offline_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let summary = self.daemon.sync_scopes(offline_only).await?;
                Ok(serde_json::to_value(summary)?)
            }
            "chaos_sync" => {
                let dry_run = args.get("dry_run").and_then(Value::as_bool).unwrap_or(true);
                let fixture_path = match optional_nonempty_str(args, "fixture")? {
                    Some(raw_path) => {
                        let confined = self.resolve_confined_path(&raw_path, true)?;
                        if let Some(ws_root) = self.workspace_canonical.as_ref() {
                            let candidate = Path::new(&raw_path);
                            let joined = if candidate.is_absolute() {
                                candidate.to_path_buf()
                            } else {
                                ws_root.join(candidate)
                            };
                            if let Ok(meta) = std::fs::symlink_metadata(&joined) {
                                if meta.file_type().is_symlink() {
                                    bail!("`fixture` must not be a symlink");
                                }
                            }
                        }
                        if self.is_forbidden_sensitive_path(&confined) {
                            bail!("refusing to read sensitive daemon key or store file via MCP");
                        }
                        Some(confined)
                    }
                    None => None,
                };
                let program_filter = optional_nonempty_str(args, "program_id")?;
                let max_archives = args
                    .get("limit")
                    .and_then(Value::as_u64)
                    .map(|n| usize::try_from(n).unwrap_or(25))
                    .and_then(|n| if n == 0 { None } else { Some(n) });
                let chaos_cfg = lodestone_scope::ChaosSyncConfig {
                    max_archives,
                    program_filter,
                    max_concurrency: lodestone_scope::DEFAULT_CHAOS_SYNC_CONCURRENCY,
                };
                let report = self
                    .daemon
                    .sync_chaos_with_config(dry_run, fixture_path.as_deref(), &chaos_cfg)
                    .await?;
                Ok(serde_json::to_value(report)?)
            }
            "export_policy" => {
                let label = FidesLabel::trusted_policy("mcp_tool:export_policy", now_unix_secs());
                let verdict =
                    CapabilitySinkPolicy::new().evaluate_sink(&label, SinkKind::McpFileWrite);
                if !verdict.is_allowed() {
                    bail!("FIDES CapabilitySinkPolicy denied McpFileWrite for export_policy");
                }
                let program_id = args
                    .get("program_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `program_id`"))?;
                let out_raw = args
                    .get("out_dir")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `out_dir`"))?;
                let out_dir = self.resolve_confined_path(out_raw, false)?;
                let (caplock, lazarus) = self
                    .daemon
                    .export_program_policies(program_id, &out_dir)
                    .await?;
                Ok(json!({
                    "program_id": program_id,
                    "caplock_toml": caplock,
                    "lazarus_allow_txt": lazarus
                }))
            }
            "prepare_cvd_draft" => {
                let label =
                    FidesLabel::trusted_policy("mcp_tool:prepare_cvd_draft", now_unix_secs());
                let verdict =
                    CapabilitySinkPolicy::new().evaluate_sink(&label, SinkKind::McpFileWrite);
                if !verdict.is_allowed() {
                    bail!("FIDES CapabilitySinkPolicy denied McpFileWrite for prepare_cvd_draft");
                }
                let finding_key = args
                    .get("finding_key")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `finding_key`"))?;
                let out_raw = args
                    .get("out_dir")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing `out_dir`"))?;
                let out_dir = self.resolve_confined_path(out_raw, false)?;
                let pkg = self.daemon.prepare_cvd_draft(finding_key, &out_dir).await?;
                Ok(serde_json::to_value(pkg)?)
            }
            "steer_program" => {
                let label = FidesLabel::trusted_policy("mcp_tool:steer_program", now_unix_secs());
                let verdict =
                    CapabilitySinkPolicy::new().evaluate_sink(&label, SinkKind::McpFileWrite);
                if !verdict.is_allowed() {
                    bail!("FIDES CapabilitySinkPolicy denied McpFileWrite for steer_program");
                }
                let (action, reason) = parse_steer_program_args(args)?;
                let outcome = self
                    .daemon
                    .apply_steering(SteeringCommand {
                        actor: "mcp".to_owned(),
                        action,
                        reason,
                    })
                    .await?;
                Ok(serde_json::to_value(outcome)?)
            }
            other => bail!("unknown tool `{other}`"),
        }
    }

    /// Runs the non-blocking async stdio framing loop (supports both LSP `Content-Length` and
    /// NDJSON without blocking a Tokio worker thread or holding stdio locks across `.await`).
    ///
    /// # Errors
    /// Returns an error on framing violation or fatal stdout write failure.
    pub async fn run_stdio(&mut self) -> Result<()> {
        let mut reader = AsyncBufReader::new(tokio::io::stdin());
        let mut writer = AsyncBufWriter::new(tokio::io::stdout());
        self.run_async_io(&mut reader, &mut writer).await
    }

    /// Runs the MCP JSON-RPC framing loop against arbitrary async buffered I/O streams (NDJSON or LSP).
    ///
    /// # Errors
    /// Returns an error on framing violation or fatal write failure.
    pub async fn run_async_io<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<()> {
        let mut use_lsp_framing = false;

        loop {
            let Some((raw_json, was_lsp)) = read_next_frame_async(reader).await? else {
                break;
            };
            use_lsp_framing |= was_lsp;
            let response = match serde_json::from_str::<Value>(&raw_json) {
                Ok(val) => self.handle_message(val).await,
                Err(err) => Some(rpc_error(
                    Value::Null,
                    -32700,
                    &format!("Parse error: {err}"),
                )),
            };
            if let Some(resp) = response {
                let encoded = serde_json::to_string(&resp)?;
                if use_lsp_framing {
                    let header = format!("Content-Length: {}\r\n\r\n", encoded.len());
                    writer.write_all(header.as_bytes()).await?;
                    writer.write_all(encoded.as_bytes()).await?;
                } else {
                    writer.write_all(encoded.as_bytes()).await?;
                    writer.write_all(b"\n").await?;
                }
                writer.flush().await?;
            }
        }
        Ok(())
    }

    /// Runs the MCP JSON-RPC framing loop against arbitrary buffered I/O streams (NDJSON or LSP).
    ///
    /// # Errors
    /// Returns an error on framing violation or fatal write failure.
    pub async fn run_io<R: BufRead, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> Result<()> {
        let mut use_lsp_framing = false;

        loop {
            let Some((raw_json, was_lsp)) = read_next_frame(reader)? else {
                break;
            };
            use_lsp_framing |= was_lsp;
            let response = match serde_json::from_str::<Value>(&raw_json) {
                Ok(val) => self.handle_message(val).await,
                Err(err) => Some(rpc_error(
                    Value::Null,
                    -32700,
                    &format!("Parse error: {err}"),
                )),
            };
            if let Some(resp) = response {
                let encoded = serde_json::to_string(&resp)?;
                if use_lsp_framing {
                    write!(
                        writer,
                        "Content-Length: {}\r\n\r\n{}",
                        encoded.len(),
                        encoded
                    )?;
                } else {
                    writeln!(writer, "{encoded}")?;
                }
                writer.flush()?;
            }
        }
        Ok(())
    }
}

fn clamp_mcp_limit(raw: Option<u64>, default: usize) -> usize {
    raw.map_or(default, |v| v.clamp(1, MAX_MCP_QUERY_LIMIT as u64) as usize)
}

fn optional_nonempty_str(args: &Value, key: &str) -> Result<Option<String>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed.to_owned()))
            }
        }
        Some(_) => bail!("`{key}` must be a string when provided"),
    }
}

fn parse_collision_check_query(args: &Value) -> Result<CollisionCheckQuery> {
    if args.get("kind").is_some() {
        let query: CollisionCheckQuery = serde_json::from_value(args.clone())?;
        return Ok(query);
    }
    if let Some(fk_val) = args.get("finding_key").filter(|v| !v.is_null()) {
        let finding_key = fk_val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("`finding_key` must be a non-empty string"))?;
        return Ok(CollisionCheckQuery::FindingKey {
            finding_key: finding_key.to_owned(),
        });
    }
    if let Some(hid_val) = args.get("hypothesis_id").filter(|v| !v.is_null()) {
        let hypothesis_id = hid_val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("`hypothesis_id` must be a non-empty string"))?;
        let program_id = args
            .get("program_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("`program_id` is required alongside `hypothesis_id`"))?;
        return Ok(CollisionCheckQuery::HypothesisId {
            program_id: program_id.to_owned(),
            hypothesis_id: hypothesis_id.to_owned(),
        });
    }
    if let Some(cand_val) = args.get("candidate").filter(|v| !v.is_null()) {
        let candidate: CollisionCandidate = serde_json::from_value(cand_val.clone())?;
        return Ok(CollisionCheckQuery::Candidate {
            candidate: Box::new(candidate),
        });
    }
    bail!(
        "collision_check requires `finding_key`, `{{ program_id, hypothesis_id }}`, or `candidate`"
    )
}

fn parse_steer_program_args(args: &Value) -> Result<(SteeringAction, Option<String>)> {
    let reason = match args.get("reason") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Some(_) => bail!("`reason` must be a string when provided"),
    };
    let action = match args.get("action") {
        Some(obj @ Value::Object(_)) => serde_json::from_value::<SteeringAction>(obj.clone())?,
        Some(Value::String(_)) => serde_json::from_value::<SteeringAction>(args.clone())?,
        Some(_) => bail!("`action` must be a typed SteeringAction object or action tag string"),
        None => bail!("missing `action` argument for `steer_program`"),
    };
    Ok((action, reason))
}

fn starts_with_http_scheme(s: &str) -> bool {
    s.as_bytes()
        .get(..7)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"http://"))
        || s.as_bytes()
            .get(..8)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"https://"))
}

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        bail!("MCP line exceeds {max_bytes} byte limit");
    }
    if buf.contains(&0) {
        bail!("MCP frame line contains forbidden NUL byte");
    }
    let text = String::from_utf8(buf)?;
    Ok(Some(text))
}

fn is_lsp_header_line(trimmed: &str) -> bool {
    let Some((key, _)) = trimmed.split_once(':') else {
        return false;
    };
    !key.is_empty() && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn is_ndjson_candidate_line(trimmed: &str) -> bool {
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return true;
    }
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return true;
    }
    // Only enter LSP header parsing mode when the line starts with a valid ASCII header token
    // (`[A-Za-z0-9-]+`) followed immediately by `:` (e.g. `Content-Length: 42`).
    !is_lsp_header_line(trimmed)
}

fn parse_lsp_header_line(h: &str, content_length: &mut Option<usize>) -> Result<()> {
    if let Some((k, v)) = h.split_once(':') {
        if k.trim().eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                bail!("duplicate Content-Length header rejected fail-closed");
            }
            let val = v.trim();
            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                bail!("invalid Content-Length `{val}` (unsigned ASCII digits only)");
            }
            let parsed: usize = val.parse()?;
            if parsed > MAX_MCP_FRAME_BYTES {
                bail!("Content-Length {parsed} exceeds {MAX_MCP_FRAME_BYTES} limit");
            }
            *content_length = Some(parsed);
        }
    }
    Ok(())
}

fn read_next_frame<R: BufRead>(reader: &mut R) -> Result<Option<(String, bool)>> {
    loop {
        let Some(line) = read_bounded_line(reader, MAX_MCP_FRAME_BYTES)? else {
            return Ok(None);
        };
        let line_no_bom = line.trim_start_matches('\u{feff}');
        let trimmed = line_no_bom.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_ndjson_candidate_line(trimmed) {
            return Ok(Some((trimmed.to_owned(), false)));
        }
        // Parse LSP headers (`Content-Length: N`) with strict header line & count bounds.
        if line.len() > MAX_MCP_HEADER_LINE_BYTES {
            bail!("MCP LSP header line exceeds {MAX_MCP_HEADER_LINE_BYTES} byte limit");
        }
        let mut content_length: Option<usize> = None;
        let mut header_line = line_no_bom.to_owned();
        let mut header_count = 0_usize;
        loop {
            let h = header_line.trim_start_matches('\u{feff}').trim();
            if h.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_MCP_HEADER_LINES {
                bail!("MCP LSP header count exceeds {MAX_MCP_HEADER_LINES} limit");
            }
            parse_lsp_header_line(h, &mut content_length)?;
            let Some(next_line) = read_bounded_line(reader, MAX_MCP_HEADER_LINE_BYTES)? else {
                return Ok(None);
            };
            header_line = next_line;
        }
        let len = content_length.ok_or_else(|| anyhow::anyhow!("missing Content-Length header"))?;
        // Read incrementally in bounded chunks so a forged large `Content-Length` followed by
        // EOF cannot trigger a 16 MiB upfront allocation.
        let mut buf = Vec::with_capacity(len.min(LSP_READ_CHUNK_BYTES));
        let mut remaining = len;
        let mut chunk = [0_u8; 8192];
        while remaining > 0 {
            let to_read = remaining.min(chunk.len());
            let n = reader.read(&mut chunk[..to_read])?;
            if n == 0 {
                bail!(
                    "truncated LSP frame body: expected {len} bytes, got {} bytes",
                    buf.len()
                );
            }
            if chunk[..n].contains(&0) {
                bail!("MCP frame payload contains forbidden NUL byte");
            }
            buf.extend_from_slice(&chunk[..n]);
            remaining -= n;
        }
        let text = String::from_utf8(buf)?;
        return Ok(Some((text, true)));
    }
}

async fn read_bounded_line_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = reader
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .await?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        bail!("MCP line exceeds {max_bytes} byte limit");
    }
    if buf.contains(&0) {
        bail!("MCP frame line contains forbidden NUL byte");
    }
    let text = String::from_utf8(buf)?;
    Ok(Some(text))
}

async fn read_next_frame_async<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<(String, bool)>> {
    loop {
        let Some(line) = read_bounded_line_async(reader, MAX_MCP_FRAME_BYTES).await? else {
            return Ok(None);
        };
        let line_no_bom = line.trim_start_matches('\u{feff}');
        let trimmed = line_no_bom.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_ndjson_candidate_line(trimmed) {
            return Ok(Some((trimmed.to_owned(), false)));
        }
        if line.len() > MAX_MCP_HEADER_LINE_BYTES {
            bail!("MCP LSP header line exceeds {MAX_MCP_HEADER_LINE_BYTES} byte limit");
        }
        let mut content_length: Option<usize> = None;
        let mut header_line = line_no_bom.to_owned();
        let mut header_count = 0_usize;
        loop {
            let h = header_line.trim_start_matches('\u{feff}').trim();
            if h.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_MCP_HEADER_LINES {
                bail!("MCP LSP header count exceeds {MAX_MCP_HEADER_LINES} limit");
            }
            parse_lsp_header_line(h, &mut content_length)?;
            let Some(next_line) =
                read_bounded_line_async(reader, MAX_MCP_HEADER_LINE_BYTES).await?
            else {
                return Ok(None);
            };
            header_line = next_line;
        }
        let len = content_length.ok_or_else(|| anyhow::anyhow!("missing Content-Length header"))?;
        let mut buf = Vec::with_capacity(len.min(LSP_READ_CHUNK_BYTES));
        let mut remaining = len;
        let mut chunk = [0_u8; 8192];
        while remaining > 0 {
            let to_read = remaining.min(chunk.len());
            let n = reader.read(&mut chunk[..to_read]).await?;
            if n == 0 {
                bail!(
                    "truncated LSP frame body: expected {len} bytes, got {} bytes",
                    buf.len()
                );
            }
            if chunk[..n].contains(&0) {
                bail!("MCP frame payload contains forbidden NUL byte");
            }
            buf.extend_from_slice(&chunk[..n]);
            remaining -= n;
        }
        let text = String::from_utf8(buf)?;
        return Ok(Some((text, true)));
    }
}

fn json_exceeds_depth(root: &Value, max_depth: usize) -> bool {
    let mut stack: Vec<(&Value, usize)> = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return true;
        }
        match node {
            Value::Array(arr) => {
                for item in arr {
                    stack.push((item, depth + 1));
                }
            }
            Value::Object(map) => {
                for val in map.values() {
                    stack.push((val, depth + 1));
                }
            }
            _ => {}
        }
    }
    false
}

fn contains_nul_byte(root: &Value) -> bool {
    let mut stack: Vec<&Value> = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            Value::String(s) => {
                if s.contains('\0') {
                    return true;
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    stack.push(item);
                }
            }
            Value::Object(map) => {
                for (k, v) in map {
                    if k.contains('\0') {
                        return true;
                    }
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
    false
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

fn tool_definitions(profile: McpProfile) -> Vec<Value> {
    let mut tools = vec![
        tool_spec("doctor", "Inspect all 17 recon binaries (16 PD + massdns), 11 sibling public security suite tools, cgroup watchdog, and CVD readiness.", true, json!({"type": "object", "properties": {}})),
        tool_spec("scope_list", "List active authorized bug bounty programs in SQLite store.", true, json!({"type": "object", "properties": {}})),
        tool_spec("scope_eval", "Evaluate a host, URL, or IP against the fail-closed CompiledScopeAst.", true, json!({"type": "object", "required": ["target"], "properties": {"target": {"type": "string"}, "action": {"type": "string"}}})),
        tool_spec("chaos_status", "Show tracked Chaos public dataset programs, watermarks, and compressed hash counts.", true, json!({"type": "object", "properties": {}})),
        tool_spec("rank_targets", "Rank top targets with Tier-0 EV, contextual bandit, Whittle urgency, Rarity, Value-per-Step (VoS), and Collision assessments.", true, json!({"type": "object", "properties": {"limit": {"type": "integer"}}})),
        tool_spec("scorecard", "Return LeJEPA/Venn-Abers Brier, BSS, ECE, STADS pod-hours saved, and auto-demotion status (set `fdr: true` to include Frontier 6 fleet e-BH FDR certificate and Page e-CUSUM compliance stress).", true, json!({"type": "object", "properties": {"fdr": {"type": "boolean"}}})),
        tool_spec("hypotheses_list", "List tracked HypothesisLedger FSM nodes.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}, "limit": {"type": "integer"}}})),
        tool_spec("findings_list", "List secret-redacted corroborated/human-review findings with ChainGraph chains, Noisy-OR Bayesian risk, and Dinic min-cut analysis.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}, "limit": {"type": "integer"}, "oam": {"type": "boolean"}}})),
        tool_spec("verify_evidence", "Offline fail-closed verification of a sealed RFC 6962 Merkle v2 + Ed25519 evidence bundle.", true, json!({"type": "object", "required": ["bundle_path"], "properties": {"bundle_path": {"type": "string"}, "expected_pubkey_hex": {"type": "string"}}})),
        tool_spec("sync_status", "Show brokerless shard identity, local sync sequence, and peer CRDT cursors.", true, json!({"type": "object", "properties": {}})),
        tool_spec("alerts_list", "List actionable control-plane alerts sorted by severity (critical > warn > info) with optional severity/program filters.", true, json!({"type": "object", "properties": {"severity": {"type": "string", "enum": ["critical", "warn", "info"]}, "program_id": {"type": "string"}}})),
        tool_spec("footprint_batch", "Classify passive auth footprints and partition shard targets (or supplied TargetFootprintInput array) into 4 execution lanes plus non-secret session metadata.", true, json!({"type": "object", "properties": {"inputs": {"type": "array", "items": {"type": "object"}}}})),
        tool_spec("collision_check", "Evaluate 5-axis prior-art duplicate collision and propose ranked non-colliding pivots for a finding_key, {program_id, hypothesis_id}, or structured CollisionCandidate.", true, json!({"type": "object", "properties": {"finding_key": {"type": "string"}, "program_id": {"type": "string"}, "hypothesis_id": {"type": "string"}, "candidate": {"type": "object"}}})),
        tool_spec("gatekeeper_status", "Inspect BehavioralGatekeeper policy, tripwire telemetry, BLAKE3 receipt-chain integrity, and recent hash-chained receipts.", true, json!({"type": "object", "properties": {}})),
        tool_spec("competition_race", "Evaluate Frontier 1 First-Mover Duplicate-Race half-lives, sub-critical Hawkes crowd intensity, and Empirical-Bayes zombie program SLA liquidity.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}}})),
        tool_spec("posture_drift", "Inspect Frontier 2 passive 6-axis security-posture lattice regressions, distribution drift (JSD/Wasserstein-1), and Page-Hinkley boiling-frog alerts.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}}})),
        tool_spec("blast_radius_scan", "Correlate strictly FIDES Public+Declassified passive structural fingerprints across other active authorized programs (B != A) and compute portfolio vendor HHI.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}, "finding_class": {"type": "string"}, "facets": {"type": "array", "items": {"type": "object"}}}})),
        tool_spec("policy_matrix_audit", "Evaluate Frontier 4 Lindley multi-hypothesis EIG-ROI action rankings, passive RBAC/ABAC/multi-tenant role-policy anomalies, and marginal test-account ROI.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}}})),
        tool_spec("chain_shapley_cluster", "Compute Frontier 5 Shapley-value multi-hop chain attributions, Grabisch-Roubens synergy, and 5-signal causal root-cause CVD clusters preventing self-duplicates.", true, json!({"type": "object", "properties": {"program_id": {"type": "string"}}})),
        tool_spec("state_search", "BM25 full-text search across indexed programs, assets, findings, and hypotheses via zero-dep SQLite FTS5.", true, json!({"type": "object", "required": ["query"], "properties": {"query": {"type": "string"}, "entity_kind": {"type": "string", "enum": ["program", "asset", "finding", "hypothesis"]}, "program_id": {"type": "string"}, "limit": {"type": "integer"}}})),
        tool_spec("chain_ego", "Query a bounded 1..=2 hop temporal ego-graph neighborhood with Bayesian marginal risk, Dinic min-cut choke points, Shapley share, and explicit not_shown omission accounting.", true, json!({"type": "object", "required": ["program_id"], "properties": {"program_id": {"type": "string"}, "seeds": {"type": "array", "items": {"type": "string"}}, "hops": {"type": "integer", "minimum": 1, "maximum": 2}, "direction": {"type": "string", "enum": ["out", "in", "both"]}, "edge_kinds": {"type": "array", "items": {"type": "string"}}, "limit_nodes": {"type": "integer", "minimum": 1, "maximum": 128}, "limit_edges": {"type": "integer", "minimum": 1, "maximum": 256}, "as_of_unix": {"type": "integer"}}})),
        tool_spec("mcp_batch", "Execute up to 8 read-only core MCP tool calls in a single request (strict read-only allowlist; rejects mutating, steering, or nested batch calls fail-closed).", true, json!({"type": "object", "required": ["calls"], "properties": {"calls": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}}}}}})),
    ];
    if matches!(profile, McpProfile::Full) {
        tools.extend([
            tool_spec("scope_sync", "Synchronize configured local/public scope feeds and emit cryptographic diffs.", false, json!({"type": "object", "properties": {"offline_only": {"type": "boolean"}}})),
            tool_spec("chaos_sync", "Synchronize Chaos public dataset index/deltas with zip-bomb safety guards (supports optional workspace-confined offline `fixture` JSON path, `program_id`, and `limit`).", false, json!({"type": "object", "properties": {"dry_run": {"type": "boolean"}, "fixture": {"type": "string"}, "program_id": {"type": "string"}, "limit": {"type": "integer"}}})),
            tool_spec("export_policy", "Compile caplock.toml and L.A.Z.A.R.U.S. allow.txt for an authorized program.", false, json!({"type": "object", "required": ["program_id", "out_dir"], "properties": {"program_id": {"type": "string"}, "out_dir": {"type": "string"}}})),
            tool_spec("prepare_cvd_draft", "Package a corroborated finding via bounty-report-studio (halts strictly at pending_human_review; ZERO auto-submit).", false, json!({"type": "object", "required": ["finding_key", "out_dir"], "properties": {"finding_key": {"type": "string"}, "out_dir": {"type": "string"}}})),
            tool_spec("steer_program", "Apply a typed per-bounty SteeringAction gated by BehavioralGatekeeper, FIDES McpFileWrite, atomic steering-state persistence, and SQLite audit_log (ZERO auto-submit).", false, json!({"type": "object", "required": ["action"], "properties": {"action": {"oneOf": [{"type": "string"}, {"type": "object"}]}, "program_id": {"type": "string"}, "reason": {"type": "string"}}})),
        ]);
    }
    tools
}

fn tool_spec(name: &str, description: &str, read_only: bool, mut input_schema: Value) -> Value {
    if let Some(props) = input_schema
        .as_object_mut()
        .and_then(|obj| obj.get_mut("properties"))
        .and_then(Value::as_object_mut)
    {
        props.entry("format".to_owned()).or_insert_with(|| {
            json!({
                "type": "string",
                "enum": ["json", "compact"],
                "description": "Output format: standard `json` (default) or token-efficient LEANE `compact`."
            })
        });
        props.entry("max_tokens".to_owned()).or_insert_with(|| {
            json!({
                "type": "integer",
                "minimum": MIN_MCP_MAX_TOKENS,
                "description": "Optional deterministic UTF-8 bytes/4 token budget applying 3-tier shrinking (errors are never truncated)."
            })
        });
    }
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema,
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": false
        }
    })
}

/// Deterministic UTF-8 `bytes / 4` token estimator (`#400`, `#409`).
#[must_use]
pub fn estimate_mcp_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

fn extract_envelope_controls(args: &Value) -> Result<(Value, McpOutputFormat, Option<usize>)> {
    let mut format = McpOutputFormat::Json;
    let mut max_tokens: Option<usize> = None;
    let mut clean = args.clone();
    if let Some(obj) = clean.as_object_mut() {
        if let Some(raw_fmt) = obj.remove("format") {
            match raw_fmt {
                Value::Null => {}
                Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
                    "json" => format = McpOutputFormat::Json,
                    "compact" => format = McpOutputFormat::Compact,
                    other => {
                        bail!("invalid `format` `{other}` (expected \"json\" or \"compact\")");
                    }
                },
                _ => bail!("`format` must be a string (\"json\" or \"compact\")"),
            }
        }
        if let Some(raw_budget) = obj.remove("max_tokens") {
            match raw_budget {
                Value::Null => {}
                Value::Number(n) => {
                    let Some(v) = n.as_u64() else {
                        bail!("`max_tokens` must be a positive integer >= {MIN_MCP_MAX_TOKENS}");
                    };
                    if v < (MIN_MCP_MAX_TOKENS as u64) {
                        bail!("`max_tokens` ({v}) must be >= {MIN_MCP_MAX_TOKENS}");
                    }
                    max_tokens = Some(usize::try_from(v).unwrap_or(usize::MAX));
                }
                _ => bail!("`max_tokens` must be an integer >= {MIN_MCP_MAX_TOKENS}"),
            }
        }
    }
    Ok((clean, format, max_tokens))
}

fn compact_inline(raw: &str, max_chars: usize) -> String {
    let safe = sanitize_ansi_cwe150(raw);
    let mut out = String::with_capacity(safe.len().min(max_chars));
    let mut prev_space = false;
    for ch in safe.chars() {
        if out.chars().count() >= max_chars {
            break;
        }
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim_end().to_owned()
}

fn push_not_shown_and_budget_leane(lines: &mut Vec<String>, val: &Value) {
    if let Some(ns) = val.get("not_shown").and_then(Value::as_object) {
        let parts: Vec<String> = ns
            .iter()
            .filter_map(|(k, v)| {
                let n = v.as_u64().unwrap_or(0);
                if n > 0 {
                    Some(format!("{k}={n}"))
                } else {
                    None
                }
            })
            .collect();
        if !parts.is_empty() {
            lines.push(format!("not_shown: {}", parts.join(" ")));
        }
    }
    if let Some(tb) = val.get("_token_budget").and_then(Value::as_object) {
        let tier = tb.get("tier").and_then(Value::as_str).unwrap_or("bounded");
        let max_t = tb.get("max_tokens").and_then(Value::as_u64).unwrap_or(0);
        let dropped = tb.get("items_dropped").and_then(Value::as_u64).unwrap_or(0);
        lines.push(format!("budget: tier={tier} max={max_t} dropped={dropped}"));
    }
}

/// Renders an MCP tool JSON result into compact 1-space-indented **LEANE** wire blocks with
/// `in <prefix>/` factoring and honest `no "<query>" : <reason>` empty-result abstentions (`#400`, `#409`).
#[must_use]
pub fn render_leane_compact(tool_name: &str, value: &Value, query_hint: Option<&str>) -> String {
    let mut lines: Vec<String> = Vec::new();
    let label = query_hint
        .map(|s| compact_inline(s, 48))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| tool_name.to_owned());

    match tool_name {
        "state_search" => {
            let hits = value.get("hits").and_then(Value::as_array);
            if hits.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 matching entities"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = hits {
                for h in arr {
                    let pid = h
                        .get("program_id")
                        .and_then(Value::as_str)
                        .unwrap_or("global")
                        .to_owned();
                    let kind = h.get("entity_kind").and_then(Value::as_str).unwrap_or("?");
                    let id = compact_inline(
                        h.get("entity_id").and_then(Value::as_str).unwrap_or("-"),
                        28,
                    );
                    let score = h.get("bm25_score").and_then(Value::as_f64).unwrap_or(0.0);
                    let title =
                        compact_inline(h.get("title").and_then(Value::as_str).unwrap_or(""), 48);
                    let snip =
                        compact_inline(h.get("snippet").and_then(Value::as_str).unwrap_or(""), 64);
                    groups
                        .entry(pid)
                        .or_default()
                        .push(format!(" {kind} {id} {score:.2} {title} | {snip}"));
                }
            }
            for (pid, items) in groups {
                lines.push(format!("in {pid}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "findings_list" => {
            let findings = value.get("findings").and_then(Value::as_array);
            if findings.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 findings"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = findings {
                for f in arr {
                    let pid = f
                        .get("program_id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    let sev = f.get("severity").and_then(Value::as_str).unwrap_or("?");
                    let st = f.get("status").and_then(Value::as_str).unwrap_or("?");
                    let key = compact_inline(
                        f.get("finding_key").and_then(Value::as_str).unwrap_or("-"),
                        20,
                    );
                    let cwe = f.get("cwe_id").and_then(Value::as_str).unwrap_or("-");
                    let url = compact_inline(
                        f.get("target_url").and_then(Value::as_str).unwrap_or("-"),
                        64,
                    );
                    let title =
                        compact_inline(f.get("title").and_then(Value::as_str).unwrap_or(""), 44);
                    groups
                        .entry(pid)
                        .or_default()
                        .push(format!(" {sev} {st} {key} {cwe} {url} {title}"));
                }
            }
            for (pid, items) in groups {
                lines.push(format!("in {pid}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "rank_targets" => {
            let rankings = value.get("rankings").and_then(Value::as_array);
            if rankings.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 ranked targets"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = rankings {
                for r in arr {
                    let entry = r.get("entry").unwrap_or(r);
                    let pid = entry
                        .get("program_id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    let asset = compact_inline(
                        entry.get("asset_id").and_then(Value::as_str).unwrap_or("-"),
                        56,
                    );
                    let ev = entry
                        .get("breakdown")
                        .and_then(|b| b.get("ev_per_pod_sec"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let wh = entry
                        .get("whittle_urgency")
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0);
                    let rar = r
                        .get("rarity")
                        .and_then(|x| x.get("rarity_multiplier"))
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0);
                    let vos = r
                        .get("value_per_step_usd")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let coll = r
                        .get("collision_verdict")
                        .and_then(Value::as_str)
                        .unwrap_or("clear");
                    groups.entry(pid).or_default().push(format!(
                        " {asset} ev={ev:.2} w={wh:.2}x r={rar:.2}x vos={vos:.0} {coll}"
                    ));
                }
            }
            for (pid, items) in groups {
                lines.push(format!("in {pid}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "hypotheses_list" => {
            let hyps = value.get("hypotheses").and_then(Value::as_array);
            if hyps.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 hypotheses"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = hyps {
                for h in arr {
                    let pid = h
                        .get("program_id")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned();
                    let id = compact_inline(h.get("id").and_then(Value::as_str).unwrap_or("-"), 20);
                    let state = h.get("state").and_then(Value::as_str).unwrap_or("?");
                    let cls = h.get("vuln_class").and_then(Value::as_str).unwrap_or("-");
                    let target =
                        compact_inline(h.get("target").and_then(Value::as_str).unwrap_or("-"), 56);
                    groups
                        .entry(pid)
                        .or_default()
                        .push(format!(" {id} {state} {cls} {target}"));
                }
            }
            for (pid, items) in groups {
                lines.push(format!("in {pid}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "alerts_list" => {
            let alerts = value.get("alerts").and_then(Value::as_array);
            if alerts.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 active alerts"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = alerts {
                for a in arr {
                    let pid = a
                        .get("program_id")
                        .and_then(Value::as_str)
                        .unwrap_or("system")
                        .to_owned();
                    let sev = a.get("severity").and_then(Value::as_str).unwrap_or("info");
                    let title =
                        compact_inline(a.get("title").and_then(Value::as_str).unwrap_or(""), 64);
                    groups
                        .entry(pid)
                        .or_default()
                        .push(format!(" {sev} {title}"));
                }
            }
            for (pid, items) in groups {
                lines.push(format!("in {pid}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "scope_list" => {
            let progs = value.get("programs").and_then(Value::as_array);
            if progs.is_none_or(Vec::is_empty) {
                lines.push(format!("no \"{label}\" : 0 programs"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
            if let Some(arr) = progs {
                for p in arr {
                    let pid = p.get("program_id").and_then(Value::as_str).unwrap_or("-");
                    let (plat, slug) = pid.split_once(':').unwrap_or(("other", pid));
                    let bounty = if p
                        .get("offers_bounty")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        "bounty"
                    } else {
                        "vdp"
                    };
                    let inc = p
                        .get("includes")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    let exc = p
                        .get("excludes")
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len);
                    groups
                        .entry(plat.to_owned())
                        .or_default()
                        .push(format!(" {slug} {bounty} inc={inc} exc={exc}"));
                }
            }
            for (plat, items) in groups {
                lines.push(format!("in {plat}/"));
                lines.extend(items);
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        "chain_ego" => {
            let nodes = value.get("nodes").and_then(Value::as_array);
            let edges = value.get("edges").and_then(Value::as_array);
            let pid = value
                .get("program_id")
                .and_then(Value::as_str)
                .unwrap_or(&label);
            if nodes.is_none_or(Vec::is_empty) {
                let dang = value
                    .get("not_shown")
                    .and_then(|ns| ns.get("dangling_nodes"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let reason = if dang > 0 {
                    format!("0 graph nodes (dangling_seeds={dang})")
                } else {
                    "0 graph nodes".to_owned()
                };
                lines.push(format!("no \"{pid}\" : {reason}"));
                push_not_shown_and_budget_leane(&mut lines, value);
                return lines.join("\n");
            }
            let hops = value.get("hops").and_then(Value::as_u64).unwrap_or(1);
            let tot_n = value
                .get("total_program_nodes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let tot_e = value
                .get("total_program_edges")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            lines.push(format!(
                "in {pid}/ hops={hops} nodes={}/{tot_n} edges={}/{tot_e}",
                nodes.map_or(0, Vec::len),
                edges.map_or(0, Vec::len)
            ));
            if let Some(arr) = nodes {
                for n in arr {
                    let nid =
                        compact_inline(n.get("node_id").and_then(Value::as_str).unwrap_or("-"), 20);
                    let kind = n.get("kind").and_then(Value::as_str).unwrap_or("?");
                    let risk = n
                        .get("marginal_risk")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0);
                    let key = compact_inline(
                        n.get("canonical_key").and_then(Value::as_str).unwrap_or(""),
                        44,
                    );
                    let mut flags = String::new();
                    if n.get("is_seed").and_then(Value::as_bool).unwrap_or(false) {
                        flags.push_str(" seed");
                    }
                    if n.get("is_choke_point")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        flags.push_str(" choke");
                    }
                    if n.get("is_sink").and_then(Value::as_bool).unwrap_or(false) {
                        flags.push_str(" sink");
                    }
                    lines.push(format!(" node {nid} {kind} p={risk:.2}{flags} {key}"));
                }
            }
            if let Some(arr) = edges {
                for e in arr {
                    let src = compact_inline(
                        e.get("source_id").and_then(Value::as_str).unwrap_or("-"),
                        16,
                    );
                    let dst = compact_inline(
                        e.get("target_id").and_then(Value::as_str).unwrap_or("-"),
                        16,
                    );
                    let kind = e.get("kind").and_then(Value::as_str).unwrap_or("REL");
                    let p = e.get("probability").and_then(Value::as_f64).unwrap_or(0.0);
                    lines.push(format!(" edge {src}->{dst} {kind} p={p:.2}"));
                }
            }
            push_not_shown_and_budget_leane(&mut lines, value);
            return lines.join("\n");
        }
        _ => {}
    }

    // Generic 1-space-indented LEANE fallback for any remaining tool payload.
    render_generic_leane(tool_name, value, &mut lines);
    if lines.is_empty() {
        format!("no \"{label}\" : empty")
    } else {
        lines.join("\n")
    }
}

fn render_generic_leane(name: &str, value: &Value, lines: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            if map.is_empty() {
                lines.push(format!("no \"{name}\" : empty"));
                return;
            }
            lines.push(format!("in {name}/"));
            for (k, v) in map {
                match v {
                    Value::Null => {}
                    Value::Bool(b) => lines.push(format!(" {k}: {b}")),
                    Value::Number(n) => lines.push(format!(" {k}: {n}")),
                    Value::String(s) => {
                        lines.push(format!(" {k}: {}", compact_inline(s, 80)));
                    }
                    Value::Array(arr) => {
                        lines.push(format!(" {k}[{}]:", arr.len()));
                        for item in arr.iter().take(24) {
                            let brief = compact_value_one_line(item, 96);
                            lines.push(format!("  {brief}"));
                        }
                        if arr.len() > 24 {
                            lines.push(format!("  ... +{} more", arr.len() - 24));
                        }
                    }
                    Value::Object(sub) => {
                        let brief = compact_value_one_line(&Value::Object(sub.clone()), 96);
                        lines.push(format!(" {k}: {brief}"));
                    }
                }
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                lines.push(format!("no \"{name}\" : 0 items"));
                return;
            }
            lines.push(format!("in {name}/"));
            for item in arr {
                lines.push(format!(" {}", compact_value_one_line(item, 96)));
            }
        }
        other => {
            lines.push(format!("{name}: {}", compact_value_one_line(other, 96)));
        }
    }
}

fn compact_value_one_line(v: &Value, max_chars: usize) -> String {
    match v {
        Value::Object(map) => {
            let mut parts = Vec::new();
            for (k, val) in map {
                match val {
                    Value::String(s) => parts.push(format!("{k}={}", compact_inline(s, 32))),
                    Value::Number(n) => parts.push(format!("{k}={n}")),
                    Value::Bool(b) => parts.push(format!("{k}={b}")),
                    Value::Array(a) => parts.push(format!("{k}[{}]", a.len())),
                    _ => {}
                }
                if parts.len() >= 5 {
                    break;
                }
            }
            compact_inline(&parts.join(" "), max_chars)
        }
        Value::String(s) => compact_inline(s, max_chars),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_owned(),
        Value::Array(arr) => format!("[{} items]", arr.len()),
    }
}

fn render_for_format(
    tool_name: &str,
    val: &Value,
    format: McpOutputFormat,
    compact_json: bool,
    query_hint: Option<&str>,
) -> String {
    match format {
        McpOutputFormat::Compact => render_leane_compact(tool_name, val, query_hint),
        McpOutputFormat::Json => {
            if compact_json {
                serde_json::to_string(val).unwrap_or_else(|_| "{}".into())
            } else {
                serde_json::to_string_pretty(val).unwrap_or_else(|_| "{}".into())
            }
        }
    }
}

/// Applies deterministic 3-tier `max_tokens` (`bytes / 4`) budgeting to successful MCP tool results:
/// - **Tier 1 (`exact`)**: unchanged payload when `max_tokens` is `None` or output already fits.
/// - **Tier 2 (`shrunk_lists`)**: deterministically truncates largest array fields from the tail
///   while preserving top-ranked items, attaching `_token_budget` and `not_shown`.
/// - **Tier 3 (`bounded_summary`)**: emits a compact scalar + count summary carrying `_token_budget`
///   and `not_shown` when even Tier 2 cannot fit inside a tight budget.
///
/// Error payloads never pass through this function (`#409`).
#[must_use]
pub fn apply_token_budget(
    tool_name: &str,
    structured: Value,
    format: McpOutputFormat,
    max_tokens: Option<usize>,
    query_hint: Option<&str>,
) -> (Value, String) {
    // Tier 1: exact output.
    let initial_text = render_for_format(tool_name, &structured, format, false, query_hint);
    let Some(budget) = max_tokens else {
        return (structured, initial_text);
    };
    if estimate_mcp_tokens(&initial_text) <= budget {
        return (structured, initial_text);
    }
    // For Json format, try compact JSON before dropping any data.
    if matches!(format, McpOutputFormat::Json) {
        let compact_text = render_for_format(tool_name, &structured, format, true, query_hint);
        if estimate_mcp_tokens(&compact_text) <= budget {
            return (structured, compact_text);
        }
    }

    // Tier 2: shrink array fields cleanly & attach `_token_budget` + `not_shown`.
    if let Some(orig_obj) = structured.as_object() {
        let array_keys: Vec<(String, usize)> = orig_obj
            .iter()
            .filter_map(|(k, v)| {
                v.as_array()
                    .filter(|a| !a.is_empty())
                    .map(|a| (k.clone(), a.len()))
            })
            .collect();

        if !array_keys.is_empty() {
            let max_arr_len = array_keys.iter().map(|(_, n)| *n).max().unwrap_or(0);
            let build_tier2 = |keep_cap: usize| -> (Value, usize) {
                let mut obj = orig_obj.clone();
                let mut dropped_map = obj
                    .get("not_shown")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let mut total_dropped = 0_usize;
                for (k, orig_len) in &array_keys {
                    if let Some(arr) = obj.get_mut(k).and_then(Value::as_array_mut) {
                        if *orig_len > keep_cap {
                            let dropped = orig_len.saturating_sub(keep_cap);
                            arr.truncate(keep_cap);
                            total_dropped = total_dropped.saturating_add(dropped);
                            let prev = dropped_map.get(k).and_then(Value::as_u64).unwrap_or(0);
                            dropped_map
                                .insert(k.clone(), json!(prev.saturating_add(dropped as u64)));
                        }
                    }
                }
                obj.insert("not_shown".to_owned(), Value::Object(dropped_map));
                obj.insert(
                    "_token_budget".to_owned(),
                    json!({
                        "max_tokens": budget,
                        "tier": "shrunk_lists",
                        "items_dropped": total_dropped,
                    }),
                );
                (Value::Object(obj), total_dropped)
            };

            // Fixed-point helper computing exact zero-drift `_token_budget.estimated_tokens`
            // against the final serialized wire string (`#424 P2`, `#430 #3`).
            let finalize_tier2 = |mut cand_val: Value| -> Option<(Value, String)> {
                for _ in 0..4 {
                    let text = render_for_format(tool_name, &cand_val, format, true, query_hint);
                    let actual = estimate_mcp_tokens(&text);
                    let recorded = cand_val
                        .get("_token_budget")
                        .and_then(|tb| tb.get("estimated_tokens"))
                        .and_then(Value::as_u64);
                    if recorded == Some(actual as u64) {
                        return (actual <= budget).then_some((cand_val, text));
                    }
                    if let Some(tb) = cand_val
                        .get_mut("_token_budget")
                        .and_then(Value::as_object_mut)
                    {
                        tb.insert("estimated_tokens".to_owned(), json!(actual));
                    } else {
                        return (actual <= budget).then_some((cand_val, text));
                    }
                }
                let text = render_for_format(tool_name, &cand_val, format, true, query_hint);
                let actual = estimate_mcp_tokens(&text);
                (actual <= budget).then_some((cand_val, text))
            };

            // Binary-search largest `keep_cap` in `0..max_arr_len` whose rendered text <= `budget`.
            let mut lo = 0_usize;
            let mut hi = max_arr_len.saturating_sub(1);
            let mut best: Option<(Value, String)> = None;
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                let (mut cand_val, dropped) = build_tier2(mid);
                if let Some(tb) = cand_val
                    .get_mut("_token_budget")
                    .and_then(Value::as_object_mut)
                {
                    tb.insert("items_dropped".to_owned(), json!(dropped));
                }
                if let Some((final_val, final_text)) = finalize_tier2(cand_val) {
                    best = Some((final_val, final_text));
                    if mid == max_arr_len.saturating_sub(1) {
                        break;
                    }
                    lo = mid.saturating_add(1);
                } else {
                    if mid == 0 {
                        break;
                    }
                    hi = mid.saturating_sub(1);
                }
            }
            if let Some(hit) = best {
                return hit;
            }
        }
    } else if let Some(orig_arr) = structured.as_array() {
        let orig_len = orig_arr.len();
        let mut lo = 0_usize;
        let mut hi = orig_len.saturating_sub(1);
        let mut best: Option<(Value, String)> = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let dropped = orig_len.saturating_sub(mid);
            let mut cand_val = json!({
                "items": &orig_arr[..mid],
                "not_shown": { "items": dropped },
                "_token_budget": {
                    "max_tokens": budget,
                    "tier": "shrunk_lists",
                    "items_dropped": dropped,
                }
            });
            let mut accepted: Option<(Value, String)> = None;
            for _ in 0..4 {
                let text = render_for_format(tool_name, &cand_val, format, true, query_hint);
                let actual = estimate_mcp_tokens(&text);
                let recorded = cand_val
                    .get("_token_budget")
                    .and_then(|tb| tb.get("estimated_tokens"))
                    .and_then(Value::as_u64);
                if recorded == Some(actual as u64) {
                    if actual <= budget {
                        accepted = Some((cand_val, text));
                    }
                    break;
                }
                if let Some(tb) = cand_val
                    .get_mut("_token_budget")
                    .and_then(Value::as_object_mut)
                {
                    tb.insert("estimated_tokens".to_owned(), json!(actual));
                }
            }
            if let Some(hit) = accepted {
                best = Some(hit);
                if mid == orig_len.saturating_sub(1) {
                    break;
                }
                lo = mid.saturating_add(1);
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid.saturating_sub(1);
            }
        }
        if let Some(hit) = best {
            return hit;
        }
    }

    // Tier 3: bounded summary preserving scalar KPIs, array counts, `not_shown`, & `_token_budget`.
    let mut summary = serde_json::Map::new();
    let mut dropped_map = serde_json::Map::new();
    let mut total_dropped = 0_usize;
    match &structured {
        Value::Object(map) => {
            for (k, v) in map {
                match v {
                    Value::Array(arr) => {
                        summary.insert(format!("{k}_count"), json!(arr.len()));
                        if !arr.is_empty() {
                            dropped_map.insert(k.clone(), json!(arr.len()));
                            total_dropped = total_dropped.saturating_add(arr.len());
                        }
                    }
                    Value::Bool(_) | Value::Number(_) => {
                        if summary.len() < 8 {
                            summary.insert(k.clone(), v.clone());
                        }
                    }
                    Value::String(s) => {
                        if summary.len() < 8 {
                            summary.insert(k.clone(), json!(compact_inline(s, 40)));
                        }
                    }
                    Value::Object(_) => {
                        dropped_map.insert(k.clone(), json!(1));
                        total_dropped = total_dropped.saturating_add(1);
                    }
                    Value::Null => {}
                }
            }
        }
        Value::Array(arr) => {
            summary.insert("items_count".to_owned(), json!(arr.len()));
            dropped_map.insert("items".to_owned(), json!(arr.len()));
            total_dropped = arr.len();
        }
        other => {
            summary.insert("value".to_owned(), json!(compact_value_one_line(other, 64)));
        }
    }
    summary.insert("not_shown".to_owned(), Value::Object(dropped_map.clone()));
    summary.insert(
        "_token_budget".to_owned(),
        json!({
            "max_tokens": budget,
            "tier": "bounded_summary",
            "items_dropped": total_dropped,
        }),
    );
    let summary_val = Value::Object(summary);
    let text = render_for_format(tool_name, &summary_val, format, true, query_hint);
    if estimate_mcp_tokens(&text) <= budget {
        return (summary_val, text);
    }

    // Minimal guaranteed-fit Tier 3 fallback (`<= 128 B` / `<= 32` tokens even at `MIN_MCP_MAX_TOKENS`,
    // `#424 P2`, `#430 #3`): omits redundant keys so compact JSON & compact LEANE both fit strictly.
    let minimal = json!({
        "not_shown": { "items": total_dropped },
        "_token_budget": {
            "max_tokens": budget,
            "tier": "bounded_summary",
            "items_dropped": total_dropped,
        }
    });
    let mut minimal_text = render_for_format(tool_name, &minimal, format, true, query_hint);
    if estimate_mcp_tokens(&minimal_text) > budget {
        // Hard-bounded single-line fallback for compact LEANE on very long tool names.
        minimal_text = format!("bounded_summary: dropped={total_dropped} max_tokens={budget}");
    }
    (minimal, minimal_text)
}

#[cfg(test)]
mod tests {
    use lodestone_core::{
        verify_receipt_chain, AssetKind, Finding, FindingSeverity, FindingStatus, Hypothesis,
        PayoutTable, Platform, PodProfile, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeRule,
    };
    use lodestone_evidence::{compute_finding_key, PriorArtRecord, PriorArtSource};
    use lodestone_scope::{compute_rule_id, finalize_program_record};
    use tempfile::tempdir;

    use super::*;
    use crate::config::LodestoneConfig;
    use crate::control_plane::{
        GatekeeperStatusSnapshot, ProgramFocusMode, SteeringController, SteeringOutcome,
        STEERING_STATE_FILENAME,
    };

    fn make_test_program(now: i64) -> ProgramRecord {
        let inc_kind = AssetKind::WildcardDomain {
            base_domain: "mcp-demo.example".into(),
            include_apex: true,
        };
        let exc_kind = AssetKind::ApexDomain {
            domain: "billing.mcp-demo.example".into(),
        };
        let mut program = ProgramRecord {
            program_id: "hackerone:mcp-demo".into(),
            platform: Platform::HackerOne,
            name: "MCP Demo".into(),
            url: "https://hackerone.com/mcp-demo".into(),
            active: true,
            offers_bounty: true,
            managed: true,
            policy: ProgramPolicy {
                safe_harbor: SafeHarborTier::Full,
                max_rps: 5.0,
                ..ProgramPolicy::default()
            },
            payout_table: PayoutTable {
                low: Some((500, 1_000)),
                medium: Some((2_500, 5_000)),
                high: Some((7_500, 15_000)),
                critical: Some((25_000, 50_000)),
            },
            includes: vec![ScopeRule {
                rule_id: compute_rule_id(&inc_kind, "*.mcp-demo.example", false),
                raw_identifier: "*.mcp-demo.example".into(),
                kind: inc_kind,
                canonical: "*.mcp-demo.example".into(),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: None,
                instruction: None,
            }],
            excludes: vec![ScopeRule {
                rule_id: compute_rule_id(&exc_kind, "billing.mcp-demo.example", true),
                raw_identifier: "billing.mcp-demo.example".into(),
                kind: exc_kind,
                canonical: "billing.mcp-demo.example".into(),
                is_exclusion: true,
                eligible_for_bounty: false,
                eligible_for_submission: false,
                max_severity: None,
                instruction: None,
            }],
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix: now,
        };
        finalize_program_record(&mut program).expect("finalize program");
        program
    }

    #[tokio::test]
    async fn mcp_enforces_pre_init_gate_and_core_vs_full_profiles() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let mut core = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());

        // 1. Pre-initialize tools/list & tools/call MUST fail with -32600.
        let pre_list = core
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
            .await
            .expect("resp");
        assert_eq!(pre_list["error"]["code"], -32600);

        let pre_call = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scorecard", "arguments": {}}
            }))
            .await
            .expect("resp");
        assert_eq!(pre_call["error"]["code"], -32600);

        // 2. Initialize succeeds and unlocks 19 read-only tools in Core profile.
        let init = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25"}
            }))
            .await
            .expect("init");
        assert_eq!(init["result"]["protocolVersion"], "2025-11-25");

        let list = core
            .handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "tools/list"}))
            .await
            .expect("list");
        let core_tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(core_tools.len(), 22);
        assert_eq!(CORE_MCP_TOOLS.len(), 22);
        for t in core_tools {
            let t_name = t["name"].as_str().unwrap();
            assert!(CORE_MCP_TOOLS.contains(&t_name));
            assert_eq!(t["annotations"]["readOnlyHint"], true);
            assert_eq!(t["annotations"]["destructiveHint"], false);
        }

        // 3. Read-only tool works; full-only tools (incl. steer_program) rejected in Core profile.
        let sc = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "scorecard", "arguments": {}}
            }))
            .await
            .expect("scorecard");
        assert_eq!(sc["result"]["isError"], false);

        for full_only in ["scope_sync", "steer_program"] {
            let denied_full = core
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": full_only, "arguments": {}}
                }))
                .await
                .expect("denied");
            assert_eq!(denied_full["error"]["code"], -32601);
        }

        // 4. NUL byte rejected with -32602.
        let nul_resp = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "scope_eval", "arguments": {"target": "bad\0host"}}
            }))
            .await
            .expect("nul");
        assert_eq!(nul_resp["error"]["code"], -32602);

        // 5. Full profile exposes all 24 tools (19 core + 5 full-only).
        let mut full = McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
        let _ = full
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;
        let full_list = full
            .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
            .await
            .expect("full list");
        let full_tools = full_list["result"]["tools"].as_array().unwrap();
        assert_eq!(full_tools.len(), 27);
        assert_eq!(FULL_MCP_TOOLS.len(), 27);
        for t in full_tools {
            let t_name = t["name"].as_str().unwrap();
            assert!(FULL_MCP_TOOLS.contains(&t_name));
            let expected_ro = CORE_MCP_TOOLS.contains(&t_name);
            assert_eq!(t["annotations"]["readOnlyHint"], expected_ro);
            assert_eq!(t["annotations"]["destructiveHint"], false);
        }

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn mcp_all_five_new_control_plane_tools_work_end_to_end() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");
        let now = now_unix_secs();

        // Seed program, finding, hypothesis, and prior-art duplicate record.
        let prog = make_test_program(now);
        let pid = prog.program_id.clone();
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap program");

        let target_url = "https://api.mcp-demo.example/api/v2/admin/export";
        let finding_key = compute_finding_key(&pid, target_url, "admin-export-noauth", "m1");
        let finding = Finding {
            finding_key: finding_key.clone(),
            program_id: pid.clone(),
            platform: Platform::HackerOne,
            target_url: target_url.to_owned(),
            rule_id: "admin-export-noauth".into(),
            matcher_name: "m1".into(),
            title: "Unauthenticated Admin Export".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::PendingHumanReview,
            cwe_id: Some("CWE-306".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "HTTP 200 without auth".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(finding)
            .await
            .expect("insert finding");

        let hyp = Hypothesis::new(&pid, target_url, "CWE-306", 0.5, 8);
        let hyp_id = hyp.id.clone();
        daemon
            .store
            .upsert_hypothesis(hyp)
            .await
            .expect("upsert hyp");

        daemon.collision.lock().ingest_prior_art(PriorArtRecord {
            report_id: "h1:mcp-prior-1".into(),
            source: PriorArtSource::BoresightH1,
            program_slug: pid.clone(),
            cwe_id: Some("CWE-306".into()),
            component: "api.mcp-demo.example".into(),
            endpoint_template: "/api/v2/admin/export".into(),
            title: "Unauthenticated Admin Export".into(),
            root_cause_tokens: vec![
                "admin-export-noauth".into(),
                "admin".into(),
                "export".into(),
            ],
            latent_vec_64: None,
            disclosed_at_unix: now - 3600,
        });

        // Core profile server.
        let mut core = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
        let _ = core
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;

        // 1. alerts_list (unfiltered + severity/program filtered + invalid severity rejected).
        let alerts_resp = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "alerts_list",
                    "arguments": {"severity": "critical", "program_id": pid}
                }
            }))
            .await
            .expect("alerts_list");
        assert_eq!(alerts_resp["result"]["isError"], false);
        let alerts_sc = &alerts_resp["result"]["structuredContent"];
        assert!(!alerts_sc["alerts"].as_array().unwrap().is_empty());
        assert!(alerts_sc["alert_counts"]["critical"].as_u64().unwrap() >= 1);
        assert_eq!(alerts_sc["alert_counts"]["warn"].as_u64().unwrap(), 0);

        let bad_sev = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "alerts_list",
                    "arguments": {"severity": "urgent"}
                }
            }))
            .await
            .expect("bad sev");
        assert_eq!(bad_sev["result"]["isError"], true);

        // 2. footprint_batch (default + custom inputs).
        let fp_default = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "footprint_batch", "arguments": {}}
            }))
            .await
            .expect("footprint_batch default");
        assert_eq!(fp_default["result"]["isError"], false);
        let fp_sc = &fp_default["result"]["structuredContent"];
        assert!(fp_sc["plan"]["targets_seen"].as_u64().unwrap() >= 1);
        assert!(fp_sc["sessions"].is_array());

        let custom_inp = TargetFootprintInput {
            program_id: pid.clone(),
            asset_canonical: "app.mcp-demo.example".into(),
            base_url: "https://app.mcp-demo.example".into(),
            observed_statuses: vec![200, 401],
            response_headers: vec![("WWW-Authenticate".into(), "Bearer".into())],
            observed_paths: vec!["/docs".into(), "/signup".into(), "/api/v2/items".into()],
            html_titles_and_snippets: vec!["Create your free account".into()],
            openapi_anonymous_paths: vec!["/docs".into()],
            openapi_authenticated_paths: vec!["/api/v2/items".into()],
            base_ev_usd: 4_000.0,
            ..TargetFootprintInput::default()
        };
        let fp_custom = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "footprint_batch",
                    "arguments": {"inputs": [custom_inp]}
                }
            }))
            .await
            .expect("footprint_batch custom");
        assert_eq!(fp_custom["result"]["isError"], false);
        let fp_custom_sc = &fp_custom["result"]["structuredContent"];
        assert_eq!(fp_custom_sc["plan"]["targets_seen"], 1);
        assert!(!fp_custom_sc["plan"]["immediate_unauth"]
            .as_array()
            .unwrap()
            .is_empty());

        // 3. collision_check (all 3 input forms: finding_key, {program_id, hypothesis_id}, candidate).
        let col_fk = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "collision_check",
                    "arguments": {"finding_key": finding_key}
                }
            }))
            .await
            .expect("collision finding_key");
        assert_eq!(col_fk["result"]["isError"], false);
        let col_fk_sc = &col_fk["result"]["structuredContent"];
        assert!(col_fk_sc["assessment"]["collision_prob"].as_f64().unwrap() > 0.35);
        assert!(col_fk_sc["non_colliding_pivots"].is_array());
        assert!(col_fk_sc["advisory"]["pivots"].is_array());

        let col_hyp = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "collision_check",
                    "arguments": {"program_id": pid, "hypothesis_id": hyp_id}
                }
            }))
            .await
            .expect("collision hyp");
        assert_eq!(col_hyp["result"]["isError"], false);
        assert!(col_hyp["result"]["structuredContent"]["assessment"].is_object());

        let col_cand = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": {
                    "name": "collision_check",
                    "arguments": {
                        "candidate": {
                            "candidate_id": "cand_1",
                            "program_id": pid,
                            "target_url": target_url,
                            "component": "api.mcp-demo.example",
                            "cwe_id": "CWE-306",
                            "cve_id": null,
                            "rule_id": "admin-export-noauth",
                            "title": "Unauthenticated Admin Export",
                            "severity": "high",
                            "root_cause_tokens": ["admin", "export"],
                            "latent_vec_64": null,
                            "graph_node_id": null
                        }
                    }
                }
            }))
            .await
            .expect("collision candidate");
        assert_eq!(col_cand["result"]["isError"], false);
        assert!(
            col_cand["result"]["structuredContent"]["assessment"]["collision_prob"]
                .as_f64()
                .unwrap()
                > 0.35
        );

        // 4. steer_program MUST be refused with -32601 in Core profile!
        let steer_denied_core = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 17,
                "method": "tools/call",
                "params": {
                    "name": "steer_program",
                    "arguments": {
                        "action": "pause_program",
                        "program_id": pid,
                        "reason": "should fail in core"
                    }
                }
            }))
            .await
            .expect("steer denied core");
        assert_eq!(steer_denied_core["error"]["code"], -32601);

        // 5. Full profile allows steer_program (flat + nested action), persists state & audit_log,
        // and updates BehavioralGatekeeper BLAKE3 receipt chain.
        let mut full = McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
        let _ = full
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;

        let steer_flat = full
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "steer_program",
                    "arguments": {
                        "action": "set_focus_mode",
                        "program_id": pid,
                        "mode": "rare_corners_first",
                        "reason": "prioritize rare corners via MCP"
                    }
                }
            }))
            .await
            .expect("steer flat");
        assert_eq!(steer_flat["result"]["isError"], false);
        let outcome1: SteeringOutcome =
            serde_json::from_value(steer_flat["result"]["structuredContent"].clone())
                .expect("decode SteeringOutcome");
        assert!(outcome1.accepted);
        assert_eq!(outcome1.receipt.receipt_blake3.len(), 64);
        assert_eq!(
            outcome1.updated_program.as_ref().unwrap().focus_mode,
            ProgramFocusMode::RareCornersFirst
        );

        let steer_nested = full
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {
                    "name": "steer_program",
                    "arguments": {
                        "action": {
                            "action": "mark_test_accounts_provisioned",
                            "program_id": pid,
                            "asset_canonical": "app.mcp-demo.example",
                            "role_count": 2,
                            "role_labels": ["user_a", "user_b"]
                        },
                        "reason": "dual-role BOLA accounts ready"
                    }
                }
            }))
            .await
            .expect("steer nested");
        assert_eq!(steer_nested["result"]["isError"], false);
        let outcome2: SteeringOutcome =
            serde_json::from_value(steer_nested["result"]["structuredContent"].clone())
                .expect("decode SteeringOutcome 2");
        assert!(outcome2.accepted);

        // Verify persisted steering-state.json on disk & SQLite audit_log!
        let persisted =
            SteeringController::load_or_default(dir.path().join(STEERING_STATE_FILENAME))
                .expect("reload steering-state.json");
        assert_eq!(
            persisted.program_state(&pid).focus_mode,
            ProgramFocusMode::RareCornersFirst
        );
        assert_eq!(persisted.program_state(&pid).last_actor, "mcp");
        assert_eq!(
            persisted
                .sessions()
                .available_role_count(&pid, Some("app.mcp-demo.example"), now),
            2
        );
        let audit_rows = daemon
            .store
            .list_audit_log(Some(&pid), 20)
            .await
            .expect("audit log");
        assert!(audit_rows.iter().any(|r| r.actor == "mcp"));

        // Verify footprint_batch now reflects the 2 provisioned session metadata slots!
        let fp_after = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {"name": "footprint_batch", "arguments": {}}
            }))
            .await
            .expect("footprint after");
        assert_eq!(fp_after["result"]["isError"], false);
        assert_eq!(
            fp_after["result"]["structuredContent"]["sessions"]
                .as_array()
                .unwrap()
                .len(),
            2
        );

        // 6. gatekeeper_status verifies policy, telemetry, and valid BLAKE3 receipt chain!
        let gk_resp = core
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "tools/call",
                "params": {"name": "gatekeeper_status", "arguments": {}}
            }))
            .await
            .expect("gatekeeper_status");
        assert_eq!(gk_resp["result"]["isError"], false);
        let gk_snap: GatekeeperStatusSnapshot =
            serde_json::from_value(gk_resp["result"]["structuredContent"].clone())
                .expect("decode GatekeeperStatusSnapshot");
        assert!(gk_snap.policy.enforce_zero_auto_submit);
        assert!(!gk_snap.policy.allow_llm_override);
        assert!(gk_snap.receipt_chain_valid);
        assert!(gk_snap.telemetry.allowed >= 2);
        assert!(gk_snap.recent_receipts.len() >= 2);
        assert!(verify_receipt_chain(&gk_snap.recent_receipts));

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn mcp_confined_path_rejects_escape_without_creating_directories() {
        let workspace = tempdir().expect("workspace");
        let outside = tempdir().expect("outside");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = workspace.path().join("data");
        let daemon = DaemonState::open(cfg).await.expect("open");
        let srv = McpServer::new(
            daemon.clone(),
            McpProfile::Full,
            workspace.path().to_path_buf(),
        );

        // 1. Absolute path outside workspace must fail AND MUST NOT create directories on disk.
        let outside_nested = outside.path().join("must-not-exist").join("nested");
        assert!(srv
            .resolve_confined_path(outside_nested.to_str().unwrap(), false)
            .is_err());
        assert!(
            !outside.path().join("must-not-exist").exists(),
            "outside directory must never be created before confinement check"
        );

        // 2. ParentDir (`..`) component must fail without touching disk.
        assert!(srv
            .resolve_confined_path("../lodestone-should-not-create/sub", false)
            .is_err());

        // 3. Symlink inside workspace pointing outside must fail without creating subdirs.
        #[cfg(unix)]
        {
            let link_path = workspace.path().join("escape_link");
            std::os::unix::fs::symlink(outside.path(), &link_path).expect("symlink");
            let via_symlink = link_path.join("via-symlink-sub");
            assert!(srv
                .resolve_confined_path(via_symlink.to_str().unwrap(), false)
                .is_err());
            assert!(!outside.path().join("via-symlink-sub").exists());
        }

        // 4. Legitimate subdirectory inside workspace succeeds.
        let ok_dir = srv
            .resolve_confined_path("exports/policies", false)
            .expect("confined ok");
        assert!(ok_dir.starts_with(std::fs::canonicalize(workspace.path()).unwrap()));
        assert!(ok_dir.is_dir());

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn mcp_framing_rejects_oversized_ndjson_signed_length_and_duplicate_header() {
        use std::io::Cursor;

        // 1. Valid NDJSON & valid LSP frames succeed.
        let mut ndjson = Cursor::new(b"{\"jsonrpc\":\"2.0\",\"id\":1}\n".as_slice());
        let (msg, is_lsp) = read_next_frame(&mut ndjson).unwrap().unwrap();
        assert!(!is_lsp);
        assert_eq!(msg, "{\"jsonrpc\":\"2.0\",\"id\":1}");

        let body = "{\"jsonrpc\":\"2.0\",\"id\":2}";
        let lsp_raw = format!("Content-Length: {}\r\n\r\n{}", body.len(), body);
        let mut lsp = Cursor::new(lsp_raw.as_bytes());
        let (msg2, is_lsp2) = read_next_frame(&mut lsp).unwrap().unwrap();
        assert!(is_lsp2);
        assert_eq!(msg2, body);

        // 2. Signed `Content-Length: +10` rejected fail-closed.
        let mut signed = Cursor::new(b"Content-Length: +10\r\n\r\n0123456789".as_slice());
        assert!(read_next_frame(&mut signed).is_err());

        // 3. Duplicate `Content-Length` rejected fail-closed.
        let mut dup = Cursor::new(b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}".as_slice());
        assert!(read_next_frame(&mut dup).is_err());

        // 4. Oversized NDJSON line fails immediately without unbounded allocation.
        let mut oversized = vec![b'{'; MAX_MCP_FRAME_BYTES + 64];
        oversized.push(b'\n');
        let mut big_cursor = Cursor::new(oversized);
        assert!(read_next_frame(&mut big_cursor).is_err());
    }

    #[tokio::test]
    async fn mcp_framing_async_and_sync_lsp_bom_malformed_and_error_bounds() {
        use std::io::Cursor as StdCursor;
        use tokio::io::BufReader as TokioBufReader;

        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data");
        let daemon = DaemonState::open(cfg).await.expect("open");

        // 1. Async multi-frame LSP stream (with Content-Type + BOM-prefixed Content-Length)
        let f1 = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
        let f2 = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let f3 = r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#;
        let f4 = r#"{broken-lsp-json"#;
        let lsp_stream = format!(
            "\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}\
             \u{feff}Content-Length: {}\r\n\r\n{}\
             Content-Length: {}\r\n\r\n{}\
             Content-Length: {}\r\n\r\n{}",
            f1.len(),
            f1,
            f2.len(),
            f2,
            f3.len(),
            f3,
            f4.len(),
            f4,
        );
        let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
        let mut async_reader = TokioBufReader::new(lsp_stream.as_bytes());
        let mut async_out = Vec::new();
        srv.run_async_io(&mut async_reader, &mut async_out)
            .await
            .expect("run_async_io lsp");
        let mut out_reader = TokioBufReader::new(async_out.as_slice());
        let (r1_raw, r1_lsp) = read_next_frame_async(&mut out_reader)
            .await
            .unwrap()
            .unwrap();
        let (r2_raw, r2_lsp) = read_next_frame_async(&mut out_reader)
            .await
            .unwrap()
            .unwrap();
        let (r3_raw, r3_lsp) = read_next_frame_async(&mut out_reader)
            .await
            .unwrap()
            .unwrap();
        assert!(r1_lsp && r2_lsp && r3_lsp);
        assert!(read_next_frame_async(&mut out_reader)
            .await
            .unwrap()
            .is_none());
        let r1: Value = serde_json::from_str(&r1_raw).unwrap();
        let r2: Value = serde_json::from_str(&r2_raw).unwrap();
        let r3: Value = serde_json::from_str(&r3_raw).unwrap();
        assert_eq!(r1["id"], 1);
        assert_eq!(r1["result"]["protocolVersion"], "2025-11-25");
        assert_eq!(r2["id"], 2);
        assert_eq!(r2["result"], json!({}));
        assert_eq!(r3["error"]["code"], -32700);

        // 2. Async NDJSON: blank lines, BOM-prefixed valid NDJSON, BOM-prefixed malformed NDJSON,
        //    and malformed colon NDJSON (`foo bar: baz`) MUST yield -32700 instead of aborting.
        let ndjson_stream = concat!(
            "\n",
            "\u{feff}\n",
            "\u{feff}{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"ping\"}\n",
            "\u{feff}{broken:1\n",
            "foo bar: baz\n",
            ": leading-colon\n",
            "Content-Length : 10\n",
            "123\n",
        );
        let mut nd_reader = TokioBufReader::new(ndjson_stream.as_bytes());
        let mut nd_out = Vec::new();
        srv.run_async_io(&mut nd_reader, &mut nd_out)
            .await
            .expect("run_async_io ndjson");
        let nd_lines: Vec<Value> = String::from_utf8(nd_out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(nd_lines.len(), 6);
        assert_eq!(nd_lines[0]["id"], 10);
        assert_eq!(nd_lines[0]["result"], json!({}));
        assert_eq!(nd_lines[1]["error"]["code"], -32700);
        assert_eq!(nd_lines[2]["error"]["code"], -32700);
        assert_eq!(nd_lines[3]["error"]["code"], -32700);
        assert_eq!(nd_lines[4]["error"]["code"], -32700);
        assert_eq!(nd_lines[5]["error"]["code"], -32600);

        // 3. Sync `run_io` with NDJSON (BOM + malformed colon) and multi-frame LSP.
        let mut sync_srv =
            McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
        let mut sync_nd_in = StdCursor::new(ndjson_stream.as_bytes());
        let mut sync_nd_out = Vec::new();
        sync_srv
            .run_io(&mut sync_nd_in, &mut sync_nd_out)
            .await
            .expect("run_io ndjson");
        let sync_nd_lines: Vec<Value> = String::from_utf8(sync_nd_out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(sync_nd_lines.len(), 6);
        assert_eq!(sync_nd_lines[0]["result"], json!({}));
        assert_eq!(sync_nd_lines[1]["error"]["code"], -32700);
        assert_eq!(sync_nd_lines[2]["error"]["code"], -32700);

        let mut sync_lsp_in = StdCursor::new(lsp_stream.as_bytes());
        let mut sync_lsp_out = Vec::new();
        sync_srv
            .run_io(&mut sync_lsp_in, &mut sync_lsp_out)
            .await
            .expect("run_io lsp");
        let mut sync_out_cursor = StdCursor::new(sync_lsp_out);
        let (sr1, sl1) = read_next_frame(&mut sync_out_cursor).unwrap().unwrap();
        assert!(sl1);
        assert_eq!(serde_json::from_str::<Value>(&sr1).unwrap()["id"], 1);

        // 4. Direct error-bound tests on BOTH `read_next_frame_async` and `read_next_frame`:
        let too_many_headers = {
            let mut s = String::new();
            for i in 0..=MAX_MCP_HEADER_LINES {
                s.push_str(&format!("X-H-{i}: v\r\n"));
            }
            s.push_str("\r\n{}");
            s.into_bytes()
        };
        let huge_header_line = format!(
            "X-Long: {}\r\nContent-Length: 2\r\n\r\n{{}}",
            "a".repeat(MAX_MCP_HEADER_LINE_BYTES + 16)
        )
        .into_bytes();
        let oversized_len =
            format!("Content-Length: {}\r\n\r\n{{}}", MAX_MCP_FRAME_BYTES + 1).into_bytes();
        let oversized_ndjson = {
            let mut v = vec![b'{'; MAX_MCP_FRAME_BYTES + 16];
            v.push(b'\n');
            v
        };

        let invalid_frames: Vec<(&str, Vec<u8>)> = vec![
            (
                "duplicate Content-Length",
                b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}".to_vec(),
            ),
            ("oversized >16 MiB Content-Length", oversized_len),
            (
                "signed Content-Length",
                b"Content-Length: +2\r\n\r\n{}".to_vec(),
            ),
            (
                "empty Content-Length",
                b"Content-Length:   \r\n\r\n{}".to_vec(),
            ),
            (
                "non-digit Content-Length",
                b"Content-Length: 12a\r\n\r\n{}".to_vec(),
            ),
            (
                "missing Content-Length",
                b"Content-Type: application/json\r\n\r\n{}".to_vec(),
            ),
            ("header count >32", too_many_headers),
            ("header line >8 KiB", huge_header_line),
            (
                "truncated body EOF",
                b"Content-Length: 10\r\n\r\n{\"a\":1}".to_vec(),
            ),
            (
                "embedded NUL in body",
                b"Content-Length: 5\r\n\r\n{\"a\0}".to_vec(),
            ),
            ("embedded NUL in line", b"{\"a\":\0}\n".to_vec()),
            ("oversized NDJSON >16 MiB", oversized_ndjson),
        ];

        for (label, bytes) in invalid_frames {
            let mut ar = TokioBufReader::new(bytes.as_slice());
            assert!(
                read_next_frame_async(&mut ar).await.is_err(),
                "async framing must reject: {label}"
            );
            let mut sr = StdCursor::new(bytes.as_slice());
            assert!(
                read_next_frame(&mut sr).is_err(),
                "sync framing must reject: {label}"
            );
        }

        // EOF mid-headers cleanly returns Ok(None) for both sync and async.
        let eof_headers = b"Content-Length: 2\r\n";
        let mut ar_eof = TokioBufReader::new(eof_headers.as_slice());
        assert!(read_next_frame_async(&mut ar_eof).await.unwrap().is_none());
        let mut sr_eof = StdCursor::new(eof_headers.as_slice());
        assert!(read_next_frame(&mut sr_eof).unwrap().is_none());

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn mcp_scorecard_fdr_chaos_sync_doctor_copy_and_all_dispatch_paths() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().join("data");
        cfg.scope.enable_chaos_public = false;
        let daemon = DaemonState::open(cfg).await.expect("open");
        let now = now_unix_secs();

        let prog = make_test_program(now);
        let pid = prog.program_id.clone();
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        let mut srv = McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
        assert!(!srv.is_initialized());

        // Exercise handle_message error & edge gates before initialize.
        // Depth > 64 -> -32602
        let mut deep = json!(1);
        for _ in 0..=MAX_MCP_JSON_DEPTH {
            deep = json!({"a": deep});
        }
        assert_eq!(
            srv.handle_message(deep).await.unwrap()["error"]["code"],
            -32602
        );
        // Non-object -> -32600
        assert_eq!(
            srv.handle_message(json!([])).await.unwrap()["error"]["code"],
            -32600
        );
        // NUL in object key -> -32602
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "bad\0k": 1}))
                .await
                .unwrap()["error"]["code"],
            -32602
        );
        // Wrong jsonrpc -> -32600
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}))
                .await
                .unwrap()["error"]["code"],
            -32600
        );
        // Null/bool id -> -32600
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "2.0", "id": null, "method": "ping"}))
                .await
                .unwrap()["error"]["code"],
            -32600
        );
        // Missing/empty method -> -32600
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": ""}))
                .await
                .unwrap()["error"]["code"],
            -32600
        );
        // Notifications return None (initialized, notifications/initialized, arbitrary no-id).
        assert!(srv
            .handle_message(json!({"jsonrpc": "2.0", "method": "initialized"}))
            .await
            .is_none());
        assert!(srv
            .handle_message(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .await
            .is_none());
        assert!(srv
            .handle_message(json!({"jsonrpc": "2.0", "method": "notifications/cancelled"}))
            .await
            .is_none());
        // Ping works pre-init.
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "2.0", "id": "p", "method": "ping"}))
                .await
                .unwrap()["result"],
            json!({})
        );
        // Unknown protocol version falls back to MCP_PROTOCOL_VERSION.
        let init = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "1999-01-01"}
            }))
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert!(srv.is_initialized());

        // tools/list verifies #267 #9 (scorecard `fdr` bool) and #267 #10 (11 sibling public).
        let tools_resp = srv
            .handle_message(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
            .await
            .unwrap();
        let tools = tools_resp["result"]["tools"].as_array().unwrap();
        let doctor_spec = tools.iter().find(|t| t["name"] == "doctor").unwrap();
        let doctor_desc = doctor_spec["description"].as_str().unwrap();
        assert!(doctor_desc.contains("11 sibling"));
        assert!(!doctor_desc.contains("12 sibling"));

        let scorecard_spec = tools.iter().find(|t| t["name"] == "scorecard").unwrap();
        assert_eq!(
            scorecard_spec["inputSchema"]["properties"]["fdr"]["type"],
            "boolean"
        );

        // Missing tool name -> -32602; unknown JSON-RPC method -> -32601.
        assert_eq!(
            srv.handle_message(
                json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {}})
            )
            .await
            .unwrap()["error"]["code"],
            -32602
        );
        assert_eq!(
            srv.handle_message(json!({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}))
                .await
                .unwrap()["error"]["code"],
            -32601
        );

        // #267 #9: scorecard with fdr=false, omitted, fdr=true, and invalid fdr type.
        let sc_false = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "scorecard", "arguments": {"fdr": false}}
            }))
            .await
            .unwrap();
        assert_eq!(sc_false["result"]["isError"], false);
        assert!(sc_false["result"]["structuredContent"]["brier_score"].is_number());
        assert!(sc_false["result"]["structuredContent"]
            .get("fdr_certificate")
            .is_none());

        let sc_fdr = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "scorecard", "arguments": {"fdr": true}}
            }))
            .await
            .unwrap();
        assert_eq!(sc_fdr["result"]["isError"], false);
        let sc_fdr_body = &sc_fdr["result"]["structuredContent"];
        assert!(sc_fdr_body["scorecard"]["brier_score"].is_number());
        assert!(sc_fdr_body["fdr_certificate"].is_object());
        assert!(sc_fdr_body["compliance_stress"].is_object());

        let sc_bad = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "scorecard", "arguments": {"fdr": "yes"}}
            }))
            .await
            .unwrap();
        assert_eq!(sc_bad["result"]["isError"], true);

        // #268: chaos_sync with enable_chaos_public = false & dry_run = true.
        let chaos_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "chaos_sync", "arguments": {"dry_run": true}}
            }))
            .await
            .unwrap();
        assert_eq!(chaos_resp["result"]["isError"], false);
        assert_eq!(chaos_resp["result"]["structuredContent"]["dry_run"], true);

        // Exercise remaining read & action tools + argument validation branches.
        for (tool, args) in [
            ("doctor", json!({})),
            ("scope_list", json!({})),
            (
                "scope_eval",
                json!({"target": "http://api.mcp-demo.example/v1", "action": "passive"}),
            ),
            (
                "scope_eval",
                json!({"target": "https://api.mcp-demo.example/v1", "action": "active_safe"}),
            ),
            (
                "scope_eval",
                json!({"target": "1.2.3.4", "action": "authorized_auth_diff"}),
            ),
            (
                "scope_eval",
                json!({"target": "api.mcp-demo.example", "action": "whitebox_repo"}),
            ),
            ("chaos_status", json!({})),
            ("rank_targets", json!({"limit": 10})),
            ("hypotheses_list", json!({"program_id": pid, "limit": 10})),
            (
                "findings_list",
                json!({"program_id": pid, "limit": 10, "oam": true}),
            ),
            ("sync_status", json!({})),
            (
                "alerts_list",
                json!({"severity": "warn", "program_id": "   "}),
            ),
            ("alerts_list", json!({"severity": "info"})),
            ("competition_race", json!({"program_id": pid})),
            ("posture_drift", json!({"program_id": ""})),
            (
                "blast_radius_scan",
                json!({"program_id": pid, "finding_class": "CWE-639", "facets": []}),
            ),
            ("policy_matrix_audit", json!({"program_id": pid})),
            ("chain_shapley_cluster", json!({"program_id": pid})),
            ("scope_sync", json!({"offline_only": true})),
            (
                "export_policy",
                json!({"program_id": pid, "out_dir": "pol-out"}),
            ),
        ] {
            let r = srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": args}
                }))
                .await
                .unwrap();
            assert_eq!(r["result"]["isError"], false, "tool `{tool}` failed: {r}");
        }

        // Validation error branches across tools.
        let oversized_vec: Vec<Value> = (0..=MAX_MCP_QUERY_LIMIT).map(|_| json!({})).collect();
        let oversized_inputs: Vec<TargetFootprintInput> = (0..=MAX_MCP_QUERY_LIMIT)
            .map(|_| TargetFootprintInput::default())
            .collect();
        for (tool, args) in [
            ("scope_eval", json!({})),
            (
                "scope_eval",
                json!({"target": "api.mcp-demo.example", "action": "bogus"}),
            ),
            ("verify_evidence", json!({})),
            ("alerts_list", json!({"program_id": 123})),
            ("footprint_batch", json!({"inputs": oversized_inputs})),
            ("collision_check", json!({})),
            (
                "collision_check",
                json!({"kind": "finding_key", "finding_key": "missing"}),
            ),
            ("collision_check", json!({"finding_key": "   "})),
            ("collision_check", json!({"hypothesis_id": "h1"})),
            ("competition_race", json!({"program_id": 42})),
            ("blast_radius_scan", json!({"facets": oversized_vec})),
            ("export_policy", json!({"program_id": pid})),
            (
                "prepare_cvd_draft",
                json!({"finding_key": "missing_fk", "out_dir": "cvd-out"}),
            ),
            ("prepare_cvd_draft", json!({"finding_key": "missing_fk"})),
            (
                "steer_program",
                json!({"reason": 123, "action": "pause_program"}),
            ),
            ("steer_program", json!({"action": 123})),
            ("steer_program", json!({})),
        ] {
            let r = srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": args}
                }))
                .await
                .unwrap();
            assert_eq!(
                r["result"]["isError"], true,
                "tool `{tool}` should error: {r}"
            );
        }

        // Direct fallback arm in dispatch_tool.
        assert!(srv
            .dispatch_tool("nonexistent_internal", &json!({}))
            .await
            .is_err());

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn mcp_verify_evidence_denylist_static_parse_error_and_secret_scrubbing() {
        use lodestone_evidence::{generate_signing_key, seal_evidence_bundle, RawEvidenceArtifact};

        let workspace = tempdir().expect("workspace");
        let outside = tempdir().expect("outside");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = workspace.path().join("data");
        let daemon = DaemonState::open(cfg).await.expect("open");

        let mut srv = McpServer::new(
            daemon.clone(),
            McpProfile::Core,
            workspace.path().to_path_buf(),
        );
        let _ = srv
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;

        // 1. Entire canonical `data_dir` is blocked (even benign-looking JSON inside `data_dir`).
        std::fs::write(workspace.path().join("data/benign-inside-data.json"), "{}").unwrap();
        std::fs::write(workspace.path().join("data/ui-session.csrf"), "secret").unwrap();
        std::fs::write(workspace.path().join("data/steering-state.json"), "{}").unwrap();
        std::fs::write(workspace.path().join("data/gatekeeper-ledger.json"), "{}").unwrap();

        // 2. Case-insensitive sensitive filenames & extensions blocked even outside `data_dir`.
        for fname in [
            "LODESTONE-SIGNING.KEY",
            "ui-session.csrf",
            "UI-SESSION.CSRF",
            "steering-state.json",
            "STEERING-STATE.JSON",
            "gatekeeper-ledger.json",
            "GATEKEEPER-LEDGER.JSON",
            "copy.DB",
            "copy.DB-WAL",
            "copy.DB-SHM",
            "lower.db",
            "lower.db-wal",
            "lower.db-shm",
            "store.sqlite",
            "store.SQLITE3",
            "store.sqlite-wal",
            "store.sqlite-shm",
            "store.sqlite3-wal",
            "store.sqlite3-shm",
            "tls.pem",
            "TLS.PEM",
            "signing.key",
            "PRIV.KEY",
            "session.csrf",
            "CUSTOM.CSRF",
        ] {
            std::fs::write(workspace.path().join(fname), "{}").unwrap();
        }
        std::fs::create_dir_all(workspace.path().join("subdir")).unwrap();
        let outside_file = outside.path().join("outside.json");
        std::fs::write(&outside_file, "{}").unwrap();

        for blocked_rel in [
            "data/benign-inside-data.json",
            "data/lodestone-signing.key",
            "data/lodestone.db",
            "data/ui-session.csrf",
            "data/steering-state.json",
            "data/gatekeeper-ledger.json",
            "LODESTONE-SIGNING.KEY",
            "ui-session.csrf",
            "UI-SESSION.CSRF",
            "steering-state.json",
            "STEERING-STATE.JSON",
            "gatekeeper-ledger.json",
            "GATEKEEPER-LEDGER.JSON",
            "copy.DB",
            "copy.DB-WAL",
            "copy.DB-SHM",
            "lower.db",
            "lower.db-wal",
            "lower.db-shm",
            "store.sqlite",
            "store.SQLITE3",
            "store.sqlite-wal",
            "store.sqlite-shm",
            "store.sqlite3-wal",
            "store.sqlite3-shm",
            "tls.pem",
            "TLS.PEM",
            "signing.key",
            "PRIV.KEY",
            "session.csrf",
            "CUSTOM.CSRF",
            "subdir",
            "",
            outside_file.to_str().unwrap(),
        ] {
            let resp = srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {"name": "verify_evidence", "arguments": {"bundle_path": blocked_rel}}
                }))
                .await
                .unwrap();
            assert_eq!(
                resp["result"]["isError"], true,
                "verify_evidence MUST reject `{blocked_rel}`"
            );
        }

        // 3. Malformed JSON containing synthetic runtime-assembled secrets MUST return static error
        //    with ZERO secret echo (#273 #18).
        let synth_gh = ["ghp", "1234567890abcdefghij1234567890abcd"].join("_");
        let synth_aws = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let secret_payload = format!("\"{synth_gh}_{synth_aws}\"");
        std::fs::write(workspace.path().join("bad-secret.json"), &secret_payload).unwrap();
        let bad_json_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {"name": "verify_evidence", "arguments": {"bundle_path": "bad-secret.json"}}
            }))
            .await
            .unwrap();
        assert_eq!(bad_json_resp["result"]["isError"], true);
        let bad_txt = bad_json_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert_eq!(bad_txt, "error: invalid EvidenceBundleV1 JSON payload");
        assert!(!bad_txt.contains(&synth_gh));
        assert!(!bad_txt.contains(&synth_aws));

        // 4. Invalid UTF-8 file also returns static parse error.
        std::fs::write(
            workspace.path().join("bad-utf8.json"),
            [0xff_u8, 0xfe, 0x80],
        )
        .unwrap();
        let bad_utf8_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 32,
                "method": "tools/call",
                "params": {"name": "verify_evidence", "arguments": {"bundle_path": "bad-utf8.json"}}
            }))
            .await
            .unwrap();
        assert_eq!(bad_utf8_resp["result"]["isError"], true);
        assert_eq!(
            bad_utf8_resp["result"]["content"][0]["text"]
                .as_str()
                .unwrap(),
            "error: invalid EvidenceBundleV1 JSON payload"
        );

        // 5. General MCP tool error scrubbing in `handle_message` scrubs secrets from ANY tool error.
        let scrub_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 33,
                "method": "tools/call",
                "params": {
                    "name": "scope_eval",
                    "arguments": {
                        "target": "api.mcp-demo.example",
                        "action": format!("invalid {synth_gh} {synth_aws}")
                    }
                }
            }))
            .await
            .unwrap();
        assert_eq!(scrub_resp["result"]["isError"], true);
        let scrub_txt = scrub_resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(!scrub_txt.contains(&synth_gh));
        assert!(!scrub_txt.contains(&synth_aws));

        // 6. Valid sealed bundle outside `data_dir` verifies cleanly (with & without pinned pubkey).
        let now = now_unix_secs();
        let finding = Finding {
            finding_key: compute_finding_key(
                "hackerone:mcp-demo",
                "https://api.mcp-demo.example/v1",
                "r1",
                "m1",
            ),
            program_id: "hackerone:mcp-demo".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.mcp-demo.example/v1".into(),
            rule_id: "r1".into(),
            matcher_name: "m1".into(),
            title: "Test".into(),
            severity: FindingSeverity::Low,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-200".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "ok".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now,
            last_seen_unix: now,
        };
        let sk = generate_signing_key();
        let pk_hex = hex::encode(sk.verifying_key().to_bytes());
        let bundle = seal_evidence_bundle(
            &finding,
            &[RawEvidenceArtifact {
                name: "resp.txt".into(),
                media_type: "text/plain".into(),
                content: "HTTP/1.1 200 OK".into(),
            }],
            &sk,
        )
        .expect("seal");
        let valid_bundle = workspace.path().join("valid-bundle.json");
        std::fs::write(&valid_bundle, serde_json::to_vec(&bundle).unwrap()).unwrap();
        let ok_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 34,
                "method": "tools/call",
                "params": {
                    "name": "verify_evidence",
                    "arguments": {
                        "bundle_path": valid_bundle.to_str().unwrap(),
                        "expected_pubkey_hex": pk_hex
                    }
                }
            }))
            .await
            .unwrap();
        assert_eq!(ok_resp["result"]["isError"], false);
        assert_eq!(
            ok_resp["result"]["structuredContent"]["pinned_pubkey_verified"],
            true
        );

        let ok_no_pin = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 35,
                "method": "tools/call",
                "params": {
                    "name": "verify_evidence",
                    "arguments": {"bundle_path": "valid-bundle.json"}
                }
            }))
            .await
            .unwrap();
        assert_eq!(ok_no_pin["result"]["isError"], false);

        // 7. Non-canonicalizable workspace root fails closed.
        let bad_ws = McpServer::new(
            daemon.clone(),
            McpProfile::Core,
            workspace.path().join("does-not-exist-root"),
        );
        assert!(bad_ws
            .resolve_confined_path("valid-bundle.json", true)
            .is_err());

        // 8. Oversized bundle (> 16 MiB) is rejected fail-closed.
        let huge_path = workspace.path().join("huge.json");
        let huge_file = std::fs::File::create(&huge_path).unwrap();
        huge_file
            .set_len((MAX_MCP_FRAME_BYTES as u64) + 16)
            .unwrap();
        drop(huge_file);
        let huge_resp = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 36,
                "method": "tools/call",
                "params": {"name": "verify_evidence", "arguments": {"bundle_path": "huge.json"}}
            }))
            .await
            .unwrap();
        assert_eq!(huge_resp["result"]["isError"], true);

        // 9. Workspace-internal symlinks and FIFOs are rejected fail-closed without blocking.
        #[cfg(unix)]
        {
            let sym_inside = workspace.path().join("sym-bundle.json");
            std::os::unix::fs::symlink(&valid_bundle, &sym_inside).unwrap();
            let sym_resp = srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 37,
                    "method": "tools/call",
                    "params": {"name": "verify_evidence", "arguments": {"bundle_path": "sym-bundle.json"}}
                }))
                .await
                .unwrap();
            assert_eq!(
                sym_resp["result"]["isError"], true,
                "verify_evidence must reject symlinks even inside workspace"
            );

            let fifo_path = workspace.path().join("fifo-bundle.json");
            let status = std::process::Command::new("mkfifo")
                .arg(&fifo_path)
                .status()
                .expect("mkfifo");
            assert!(status.success());
            let fifo_resp = srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 38,
                    "method": "tools/call",
                    "params": {"name": "verify_evidence", "arguments": {"bundle_path": "fifo-bundle.json"}}
                }))
                .await
                .unwrap();
            assert_eq!(
                fifo_resp["result"]["isError"], true,
                "verify_evidence must reject FIFOs immediately without hanging"
            );
        }

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    mod prop_tests {
        use proptest::prelude::*;
        use serde_json::{json, Map, Value};

        use super::{contains_nul_byte, json_exceeds_depth};

        proptest! {
            #[test]
            fn proptest_json_exceeds_depth_exact_boundary(
                depth in 0usize..=80,
                max_depth in 0usize..=80,
                use_array in any::<bool>(),
            ) {
                let mut v = json!("leaf");
                for i in 0..depth {
                    if use_array || i % 2 == 0 {
                        v = Value::Array(vec![v]);
                    } else {
                        let mut m = Map::new();
                        m.insert("k".to_owned(), v);
                        v = Value::Object(m);
                    }
                }
                prop_assert_eq!(json_exceeds_depth(&v, max_depth), depth > max_depth);
            }

            #[test]
            fn proptest_contains_nul_byte_invariants(
                clean_k in "[a-zA-Z0-9_-]{1,16}",
                clean_v in "[^\\x00]{0,32}",
                inject_in_key in any::<bool>(),
            ) {
                let mut clean_map = Map::new();
                clean_map.insert(clean_k.clone(), Value::Array(vec![Value::String(clean_v.clone())]));
                let clean_root = Value::Object(clean_map);
                prop_assert!(!contains_nul_byte(&clean_root));

                let mut dirty_map = Map::new();
                if inject_in_key {
                    dirty_map.insert(format!("{clean_k}\0x"), Value::String(clean_v));
                } else {
                    dirty_map.insert(clean_k, Value::Array(vec![Value::String(format!("{clean_v}\0"))]));
                }
                let dirty_root = Value::Object(dirty_map);
                prop_assert!(contains_nul_byte(&dirty_root));
            }
        }
    }

    #[tokio::test]
    async fn mcp_wave2c_leane_budget_batch_state_search_and_chain_ego() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");
        let now = now_unix_secs();

        let prog = make_test_program(now);
        let pid = prog.program_id.clone();
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap program");

        // Seed 24 findings to verify FTS5 search, >= 40% LEANE token savings, and 3-tier `max_tokens`.
        for i in 0..24_u32 {
            let url = format!("https://api.mcp-demo.example/api/v2/graphql/orders/{i}");
            let fkey = compute_finding_key(&pid, &url, &format!("graphql-bola-{i}"), "m1");
            let finding = Finding {
                finding_key: fkey,
                program_id: pid.clone(),
                platform: Platform::HackerOne,
                target_url: url,
                rule_id: format!("graphql-bola-{i}"),
                matcher_name: "m1".into(),
                title: format!("GraphQL Cross-Tenant Order Exposure #{i}"),
                severity: FindingSeverity::High,
                status: FindingStatus::PendingHumanReview,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(8.1),
                redacted_evidence: format!(
                    "Deterministic replay confirmed unauthorized GraphQL order read #{i}"
                ),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: now - i64::from(i) * 10,
                last_seen_unix: now,
            };
            daemon
                .store
                .insert_finding_dedupe(finding)
                .await
                .expect("insert finding");
        }

        let mut srv = McpServer::new(daemon.clone(), McpProfile::Core, dir.path().to_path_buf());
        let _ = srv
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;

        // 1. `state_search` JSON vs LEANE compact (`>= 40%` token savings!) + empty abstention.
        let search_json = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "state_search",
                    "arguments": {"query": "graphql", "limit": 24, "format": "json"}
                }
            }))
            .await
            .expect("search json");
        assert_eq!(search_json["result"]["isError"], false);
        assert_eq!(search_json["result"]["structuredContent"]["count"], 24);
        let search_json_text = search_json["result"]["content"][0]["text"]
            .as_str()
            .unwrap();

        let search_leane = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "state_search",
                    "arguments": {"query": "graphql", "limit": 24, "format": "compact"}
                }
            }))
            .await
            .expect("search leane");
        assert_eq!(search_leane["result"]["isError"], false);
        let search_leane_text = search_leane["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(search_leane_text.contains("in hackerone:mcp-demo/"));
        let json_toks = estimate_mcp_tokens(search_json_text);
        let leane_toks = estimate_mcp_tokens(search_leane_text);
        assert!(
            leane_toks * 100 <= json_toks * 60,
            "LEANE compact must save >= 40% tokens vs JSON (json={json_toks}, leane={leane_toks})"
        );

        let search_empty = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "state_search",
                    "arguments": {"query": "nonexistentxyzzy999", "format": "compact"}
                }
            }))
            .await
            .expect("search empty");
        assert_eq!(search_empty["result"]["isError"], false);
        let empty_text = search_empty["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(
            empty_text.starts_with("no \"nonexistentxyzzy999\" :"),
            "empty LEANE search must emit honest abstention, got: {empty_text}"
        );

        // 2. `findings_list` LEANE saves >= 40% tokens AND 3-tier `max_tokens` shrinks lists & summarizes!
        let f_json = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "findings_list", "arguments": {"limit": 24}}
            }))
            .await
            .expect("findings json");
        let f_compact = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "findings_list", "arguments": {"limit": 24, "format": "compact"}}
            }))
            .await
            .expect("findings compact");
        let fj_toks = estimate_mcp_tokens(f_json["result"]["content"][0]["text"].as_str().unwrap());
        let fc_toks =
            estimate_mcp_tokens(f_compact["result"]["content"][0]["text"].as_str().unwrap());
        assert!(
            fc_toks * 100 <= fj_toks * 60,
            "findings_list LEANE compact must save >= 40% tokens (json={fj_toks}, leane={fc_toks})"
        );

        // Tier 2 (`shrunk_lists`) with moderate `max_tokens`:
        let t2 = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "state_search",
                    "arguments": {"query": "graphql", "limit": 24, "format": "compact", "max_tokens": 120}
                }
            }))
            .await
            .expect("tier 2");
        assert_eq!(t2["result"]["isError"], false);
        let t2_text = t2["result"]["content"][0]["text"].as_str().unwrap();
        assert!(
            estimate_mcp_tokens(t2_text) <= 120,
            "Tier 2 output ({}) must fit max_tokens=120",
            estimate_mcp_tokens(t2_text)
        );
        assert_eq!(
            t2["result"]["structuredContent"]["_token_budget"]["tier"],
            "shrunk_lists"
        );
        assert!(
            t2["result"]["structuredContent"]["not_shown"]["hits"]
                .as_u64()
                .unwrap_or(0)
                > 0
        );

        // Tier 3 (`bounded_summary`) with ultra-tight `max_tokens: 32` on a large non-trivial payload:
        let t3 = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "findings_list",
                    "arguments": {"limit": 24, "format": "json", "max_tokens": 32}
                }
            }))
            .await
            .expect("tier 3");
        assert_eq!(t3["result"]["isError"], false);
        assert_eq!(
            t3["result"]["structuredContent"]["_token_budget"]["tier"],
            "bounded_summary"
        );

        // Error payloads are NEVER truncated even with `max_tokens: 32`!
        let err_untouched = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "chain_ego",
                    "arguments": {"program_id": "hackerone:mcp-demo", "direction": "sideways", "max_tokens": 32}
                }
            }))
            .await
            .expect("err untouched");
        assert_eq!(err_untouched["result"]["isError"], true);
        let err_text = err_untouched["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(err_text.contains("invalid `direction` `sideways`"));
        assert!(err_untouched["result"].get("structuredContent").is_none());

        // 3. `chain_ego` works in JSON & compact mode and enforces program isolation.
        let ego = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "chain_ego",
                    "arguments": {"program_id": "hackerone:mcp-demo", "hops": 2, "format": "compact"}
                }
            }))
            .await
            .expect("chain_ego");
        assert_eq!(ego["result"]["isError"], false);
        assert!(!ego["result"]["structuredContent"]["nodes"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(ego["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("in hackerone:mcp-demo/"));

        // 4. `mcp_batch` runs read-only core tools and fails closed on mutating/steering/nested/oversized calls!
        let batch_ok = srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "mcp_batch",
                    "arguments": {
                        "calls": [
                            {"name": "state_search", "arguments": {"query": "graphql", "limit": 3, "format": "compact"}},
                            {"name": "chain_ego", "arguments": {"program_id": "hackerone:mcp-demo", "hops": 1}},
                            {"name": "scorecard", "arguments": {}}
                        ]
                    }
                }
            }))
            .await
            .expect("batch ok");
        assert_eq!(batch_ok["result"]["isError"], false);
        assert_eq!(batch_ok["result"]["structuredContent"]["count"], 3);
        assert!(batch_ok["result"]["structuredContent"]["results"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| r["ok"] == true));

        // Reject mutating/steering/nested/oversized calls even under Full profile!
        let mut full_srv =
            McpServer::new(daemon.clone(), McpProfile::Full, dir.path().to_path_buf());
        let _ = full_srv
            .handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
            .await;
        for forbidden in [
            "steer_program",
            "scope_sync",
            "chaos_sync",
            "export_policy",
            "prepare_cvd_draft",
            "mcp_batch",
        ] {
            let denied = full_srv
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "tools/call",
                    "params": {
                        "name": "mcp_batch",
                        "arguments": {
                            "calls": [
                                {"name": "scorecard", "arguments": {}},
                                {"name": forbidden, "arguments": {}}
                            ]
                        }
                    }
                }))
                .await
                .expect("batch reject");
            assert_eq!(
                denied["result"]["isError"], true,
                "mcp_batch MUST fail closed on `{forbidden}`"
            );
        }

        let too_many: Vec<Value> = (0..9)
            .map(|_| json!({"name": "scorecard", "arguments": {}}))
            .collect();
        let over_cap = full_srv
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "mcp_batch", "arguments": {"calls": too_many}}
            }))
            .await
            .expect("over cap");
        assert_eq!(over_cap["result"]["isError"], true);

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[test]
    fn mcp_wave3b_token_budget_tier2_exact_and_tier3_fits_min_32() {
        let hits: Vec<Value> = (0..30)
            .map(|i| {
                json!({
                    "entity_kind": "finding",
                    "program_id": "hackerone:acme-fintech",
                    "entity_id": format!("fk_{i:03}"),
                    "title": format!("GraphQL Authorization Bypass Endpoint {i}"),
                    "snippet": format!("https://api.acme-fintech.example/graphql/v{i}"),
                    "bm25_score": -1.5 + (i as f64) * 0.01,
                })
            })
            .collect();
        let payload = json!({
            "query": "graphql",
            "count": hits.len(),
            "hits": hits,
        });

        // 1. Tier 2 (`shrunk_lists`): zero-drift `estimated_tokens` matches wire text exactly & fits <= budget!
        for (fmt, budget) in [
            (McpOutputFormat::Json, 220_usize),
            (McpOutputFormat::Compact, 120_usize),
        ] {
            let (val, text) = apply_token_budget(
                "state_search",
                payload.clone(),
                fmt,
                Some(budget),
                Some("graphql"),
            );
            let actual = estimate_mcp_tokens(&text);
            assert!(
                actual <= budget,
                "Tier 2 ({fmt:?}) actual={actual} must fit budget={budget}"
            );
            assert_eq!(val["_token_budget"]["tier"], "shrunk_lists");
            assert_eq!(
                val["_token_budget"]["estimated_tokens"].as_u64(),
                Some(actual as u64),
                "Tier 2 ({fmt:?}) estimated_tokens must equal exact wire token count (0 drift)"
            );
        }

        // 2. Tier 3 (`bounded_summary`) at `MIN_MCP_MAX_TOKENS` (32): MUST fit <= 32 tokens for BOTH
        // JSON and compact LEANE, even on long tool names like `chain_shapley_cluster`!
        let non_array_heavy = json!({
            "program_id": "hackerone:acme-fintech",
            "field_01": "extended diagnostic scalar field alpha with substantial token footprint",
            "field_02": "extended diagnostic scalar field beta with substantial token footprint",
            "field_03": "extended diagnostic scalar field gamma with substantial token footprint",
            "field_04": "extended diagnostic scalar field delta with substantial token footprint",
            "field_05": "extended diagnostic scalar field epsilon with substantial token footprint",
            "field_06": "extended diagnostic scalar field zeta with substantial token footprint",
            "field_07": "extended diagnostic scalar field eta with substantial token footprint",
            "field_08": "extended diagnostic scalar field theta with substantial token footprint",
            "metadata": {
                "platform": "hackerone",
                "scope_blake3": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
            }
        });
        for tool in ["state_search", "findings_list", "chain_shapley_cluster"] {
            for fmt in [McpOutputFormat::Json, McpOutputFormat::Compact] {
                // Standard list payload must always fit <= 32 tokens (never 33..36!).
                let (val, text) = apply_token_budget(
                    tool,
                    payload.clone(),
                    fmt,
                    Some(MIN_MCP_MAX_TOKENS),
                    Some("graphql"),
                );
                let actual = estimate_mcp_tokens(&text);
                assert!(
                    actual <= MIN_MCP_MAX_TOKENS,
                    "budget=32 ({tool}, {fmt:?}) actual={actual} ({} B) must fit <= {} tokens: {text}",
                    text.len(),
                    MIN_MCP_MAX_TOKENS
                );
                if matches!(fmt, McpOutputFormat::Json) {
                    assert_eq!(val["_token_budget"]["tier"], "bounded_summary");
                }
            }
        }
        // Non-array heavy object forces Tier 3 (`bounded_summary`) in BOTH JSON & compact LEANE
        // and must STILL fit strictly <= 32 tokens even on long tool names!
        for tool in ["chain_shapley_cluster", "scorecard"] {
            for fmt in [McpOutputFormat::Json, McpOutputFormat::Compact] {
                let (hval, htext) = apply_token_budget(
                    tool,
                    non_array_heavy.clone(),
                    fmt,
                    Some(MIN_MCP_MAX_TOKENS),
                    None,
                );
                let hactual = estimate_mcp_tokens(&htext);
                assert!(
                    hactual <= MIN_MCP_MAX_TOKENS,
                    "Tier 3 heavy ({tool}, {fmt:?}) actual={hactual} ({} B) must fit <= {} tokens: {htext}",
                    htext.len(),
                    MIN_MCP_MAX_TOKENS
                );
                assert_eq!(hval["_token_budget"]["tier"], "bounded_summary");
            }
        }
    }
}
