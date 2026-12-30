//! Native Zero-External-Dep Stdio JSON-RPC 2.0 MCP Server (`2025-11-25` / `2025-06-18`).
//!
//! Security invariants:
//! - Strict `-32600` pre-`initialize` lifecycle gate: `tools/list` and `tools/call` are
//!   rejected until `initialize` succeeds.
//! - Hard `16 MiB` frame cap, duplicate `Content-Length` rejection, and recursive `\u0000`
//!   NUL-byte rejection.
//! - `--profile core` (19 strictly read-only tools) vs `--profile full` (24 tools: adds 5
//!   local-only write/sync/steering/CVD tools; ZERO bug bounty platform auto-submission!).
//! - Canonical workspace confinement (`realpath` jail) for all path-accepting tools.

use std::io::{BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Result};
use lodestone_core::{
    now_unix_secs, CapabilitySinkPolicy, FidesLabel, ScopeAction, ScopeCandidate, ScopeEvaluator,
    SinkKind, StateStore,
};
use lodestone_evidence::{
    verify_evidence_bundle, verifying_key_from_hex, CollisionCandidate, LabeledFacet,
};
use lodestone_runner::TargetFootprintInput;
use lodestone_scope::CompiledScopeAst;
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
    /// 19 strictly read-only tools (default).
    #[default]
    Core,
    /// All 24 tools (adds local scope/Chaos sync, policy export, CVD draft prep, and per-bounty
    /// steering; ZERO auto-submit).
    Full,
}

/// Core 19 read-only tool names.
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
];

/// Full 24 tool names (19 core + 5 local-only action/steering tools).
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
                match self.dispatch_tool(name, &args).await {
                    Ok(structured) => {
                        let text = serde_json::to_string_pretty(&structured)
                            .unwrap_or_else(|_| "{}".into());
                        Some(rpc_result(
                            req_id,
                            json!({
                                "content": [{ "type": "text", "text": text }],
                                "structuredContent": structured,
                                "isError": false
                            }),
                        ))
                    }
                    Err(err) => Some(rpc_result(
                        req_id,
                        json!({
                            "content": [{ "type": "text", "text": format!("error: {err}") }],
                            "isError": true
                        }),
                    )),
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
        if let Ok(key_canon) = std::fs::canonicalize(self.daemon.config.signing_key_path()) {
            if canonical_path == key_canon {
                return true;
            }
        }
        if let Some(fname) = canonical_path.file_name().and_then(|s| s.to_str()) {
            if fname.eq_ignore_ascii_case("lodestone-signing.key")
                || fname.ends_with(".db")
                || fname.ends_with(".db-wal")
                || fname.ends_with(".db-shm")
            {
                return true;
            }
        }
        false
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
                let progs = self.daemon.store.list_programs().await?;
                let ast = CompiledScopeAst::from_programs(&progs);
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
            "scorecard" => Ok(serde_json::to_value(self.daemon.scorecard())?),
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
                if self.is_forbidden_sensitive_path(&confined) {
                    bail!("refusing to read sensitive daemon key or store file via MCP");
                }
                let meta = std::fs::symlink_metadata(&confined)?;
                if !meta.file_type().is_file() {
                    bail!("`bundle_path` must be a regular file");
                }
                let file = std::fs::File::open(&confined)?;
                let mut raw_bytes = Vec::new();
                file.take((MAX_MCP_FRAME_BYTES as u64) + 1)
                    .read_to_end(&mut raw_bytes)?;
                if raw_bytes.len() > MAX_MCP_FRAME_BYTES {
                    bail!("evidence bundle exceeds {MAX_MCP_FRAME_BYTES} byte limit");
                }
                let content = String::from_utf8(raw_bytes)?;
                let bundle: lodestone_core::EvidenceBundleV1 = serde_json::from_str(&content)?;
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
                        if parsed.len() > MAX_MCP_QUERY_LIMIT {
                            bail!(
                                "`facets` count {} exceeds MAX_MCP_QUERY_LIMIT ({MAX_MCP_QUERY_LIMIT})",
                                parsed.len()
                            );
                        }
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
                let report = self.daemon.sync_chaos(dry_run, None).await?;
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

fn is_ndjson_candidate_line(trimmed: &str) -> bool {
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return true;
    }
    if serde_json::from_str::<Value>(trimmed).is_ok() {
        return true;
    }
    // Only treat lines carrying an HTTP/LSP header separator (`Name: value`) as LSP headers.
    !trimmed.contains(':')
}

fn read_next_frame<R: BufRead>(reader: &mut R) -> Result<Option<(String, bool)>> {
    loop {
        let Some(line) = read_bounded_line(reader, MAX_MCP_FRAME_BYTES)? else {
            return Ok(None);
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_ndjson_candidate_line(trimmed) {
            if trimmed.len() > MAX_MCP_FRAME_BYTES {
                bail!("MCP NDJSON frame exceeds {MAX_MCP_FRAME_BYTES} byte limit");
            }
            return Ok(Some((trimmed.to_owned(), false)));
        }
        // Parse LSP headers (`Content-Length: N`) with strict header line & count bounds.
        if line.len() > MAX_MCP_HEADER_LINE_BYTES {
            bail!("MCP LSP header line exceeds {MAX_MCP_HEADER_LINE_BYTES} byte limit");
        }
        let mut content_length: Option<usize> = None;
        let mut header_line = line;
        let mut header_count = 0_usize;
        loop {
            let h = header_line.trim();
            if h.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_MCP_HEADER_LINES {
                bail!("MCP LSP header count exceeds {MAX_MCP_HEADER_LINES} limit");
            }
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
                    content_length = Some(parsed);
                }
            }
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
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_ndjson_candidate_line(trimmed) {
            if trimmed.len() > MAX_MCP_FRAME_BYTES {
                bail!("MCP NDJSON frame exceeds {MAX_MCP_FRAME_BYTES} byte limit");
            }
            return Ok(Some((trimmed.to_owned(), false)));
        }
        if line.len() > MAX_MCP_HEADER_LINE_BYTES {
            bail!("MCP LSP header line exceeds {MAX_MCP_HEADER_LINE_BYTES} byte limit");
        }
        let mut content_length: Option<usize> = None;
        let mut header_line = line;
        let mut header_count = 0_usize;
        loop {
            let h = header_line.trim();
            if h.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_MCP_HEADER_LINES {
                bail!("MCP LSP header count exceeds {MAX_MCP_HEADER_LINES} limit");
            }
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
                    content_length = Some(parsed);
                }
            }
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
        tool_spec("doctor", "Inspect all 16 PD binaries, 12 sibling security suite tools, cgroup watchdog, and CVD readiness.", true, json!({"type": "object", "properties": {}})),
        tool_spec("scope_list", "List active authorized bug bounty programs in SQLite store.", true, json!({"type": "object", "properties": {}})),
        tool_spec("scope_eval", "Evaluate a host, URL, or IP against the fail-closed CompiledScopeAst.", true, json!({"type": "object", "required": ["target"], "properties": {"target": {"type": "string"}, "action": {"type": "string"}}})),
        tool_spec("chaos_status", "Show tracked Chaos public dataset programs, watermarks, and compressed hash counts.", true, json!({"type": "object", "properties": {}})),
        tool_spec("rank_targets", "Rank top targets with Tier-0 EV, contextual bandit, Whittle urgency, Rarity, Value-per-Step (VoS), and Collision assessments.", true, json!({"type": "object", "properties": {"limit": {"type": "integer"}}})),
        tool_spec("scorecard", "Return LeJEPA/Venn-Abers Brier, BSS, ECE, STADS pod-hours saved, and auto-demotion status.", true, json!({"type": "object", "properties": {}})),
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
    ];
    if matches!(profile, McpProfile::Full) {
        tools.extend([
            tool_spec("scope_sync", "Synchronize configured local/public scope feeds and emit cryptographic diffs.", false, json!({"type": "object", "properties": {"offline_only": {"type": "boolean"}}})),
            tool_spec("chaos_sync", "Synchronize Chaos public dataset index/deltas with zip-bomb safety guards.", false, json!({"type": "object", "properties": {"dry_run": {"type": "boolean"}}})),
            tool_spec("export_policy", "Compile caplock.toml and L.A.Z.A.R.U.S. allow.txt for an authorized program.", false, json!({"type": "object", "required": ["program_id", "out_dir"], "properties": {"program_id": {"type": "string"}, "out_dir": {"type": "string"}}})),
            tool_spec("prepare_cvd_draft", "Package a corroborated finding via bounty-report-studio (halts strictly at pending_human_review; ZERO auto-submit).", false, json!({"type": "object", "required": ["finding_key", "out_dir"], "properties": {"finding_key": {"type": "string"}, "out_dir": {"type": "string"}}})),
            tool_spec("steer_program", "Apply a typed per-bounty SteeringAction gated by BehavioralGatekeeper, FIDES McpFileWrite, atomic steering-state persistence, and SQLite audit_log (ZERO auto-submit).", false, json!({"type": "object", "required": ["action"], "properties": {"action": {"oneOf": [{"type": "string"}, {"type": "object"}]}, "program_id": {"type": "string"}, "reason": {"type": "string"}}})),
        ]);
    }
    tools
}

fn tool_spec(name: &str, description: &str, read_only: bool, input_schema: Value) -> Value {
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
        assert_eq!(core_tools.len(), 19);
        assert_eq!(CORE_MCP_TOOLS.len(), 19);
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
        assert_eq!(full_tools.len(), 24);
        assert_eq!(FULL_MCP_TOOLS.len(), 24);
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
}
