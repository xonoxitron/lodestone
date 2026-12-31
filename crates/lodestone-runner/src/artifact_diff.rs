//! Offline structural artifact diff engine (`ArtifactDiffEngine`).
//!
//! Compares captured `v1` vs `v2` OpenAPI JSON specifications, GraphQL SDL schemas, and
//! frontend build manifests (Next.js `_buildManifest.js`, Server Actions, Webpack, Vite)
//! completely offline — zero active probing — emitting canonical [`ArtifactDiffSummary`],
//! [`CausalDeltaDiff`], and [`DeltaEvent`] records (`NewRouteAdded`, `NewGraphQlMutation`,
//! `NewNextServerAction`, `AuthSchemeRemoved`, `SourcemapExposed`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use lodestone_core::{
    blake3_hex, to_jcs_bytes, ArtifactDiffSummary, CausalDeltaDiff, DeltaEvent, DeltaEventKind,
    StageError,
};
use regex::Regex;
use serde_json::Value;

/// Maximum permitted byte size for a single captured OpenAPI, GraphQL SDL, or frontend manifest
/// artifact processed by [`ArtifactDiffEngine`] (`8 MiB`).
pub const MAX_ARTIFACT_SPEC_BYTES: usize = 8 * 1024 * 1024;

/// Bundled output emitted by [`ArtifactDiffEngine`] for a single `v1` -> `v2` comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactDiffOutput {
    /// Compact summary persisted for diff dashboards.
    pub summary: ArtifactDiffSummary,
    /// Optional diff-only fast-lane descriptor (`None` if no new surface or auth drift occurred).
    pub causal_delta: Option<CausalDeltaDiff>,
    /// Individual cryptographic change events derived from the diff.
    pub delta_events: Vec<DeltaEvent>,
}

/// Offline structural diff engine for OpenAPI, GraphQL SDL, and frontend build manifests.
#[derive(Debug, Clone, Default)]
pub struct ArtifactDiffEngine;

impl ArtifactDiffEngine {
    /// Creates a new [`ArtifactDiffEngine`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Structurally diffs two OpenAPI 3.x / Swagger 2.x JSON documents (`v1` vs `v2`).
    ///
    /// Detects:
    /// - Newly added `(METHOD, path)` routes -> [`DeltaEventKind::NewRouteAdded`]
    /// - Newly added operation parameters -> [`DeltaEventKind::NewShadowParam`]
    /// - Removed or weakened effective `security` requirements -> [`DeltaEventKind::AuthSchemeRemoved`]
    /// - Overall spec hash change -> [`DeltaEventKind::OpenApiOrGraphQlChanged`].
    ///
    /// # Errors
    /// Returns [`StageError::ExecutionFailed`] if either document is not valid JSON.
    pub fn diff_openapi(
        &self,
        program_id: &str,
        origin: &str,
        v1_json: &str,
        v2_json: &str,
        detected_at_unix: i64,
    ) -> Result<ArtifactDiffOutput, StageError> {
        if v1_json.len() > MAX_ARTIFACT_SPEC_BYTES || v2_json.len() > MAX_ARTIFACT_SPEC_BYTES {
            return Err(StageError::ExecutionFailed(format!(
                "OpenAPI document exceeds safety cap of {MAX_ARTIFACT_SPEC_BYTES} bytes"
            )));
        }
        let v1_val: Value = serde_json::from_str(v1_json)
            .map_err(|e| StageError::ExecutionFailed(format!("invalid v1 OpenAPI JSON: {e}")))?;
        let v2_val: Value = serde_json::from_str(v2_json)
            .map_err(|e| StageError::ExecutionFailed(format!("invalid v2 OpenAPI JSON: {e}")))?;

        let prev_hash = blake3_hex(&to_jcs_bytes(&v1_val)?);
        let curr_hash = blake3_hex(&to_jcs_bytes(&v2_val)?);

        let ops_v1 = extract_openapi_operations(&v1_val);
        let ops_v2 = extract_openapi_operations(&v2_val);

        let mut added_routes = Vec::new();
        let mut added_params = BTreeSet::new();
        let mut auth_schemes_removed = Vec::new();

        for (route_key, op2) in &ops_v2 {
            match ops_v1.get(route_key) {
                None => {
                    added_routes.push(route_key.clone());
                    for p in &op2.params {
                        added_params.insert(format!("{route_key}:{p}"));
                    }
                }
                Some(op1) => {
                    for p in op2.params.difference(&op1.params) {
                        added_params.insert(format!("{route_key}:{p}"));
                    }
                    // DNF security weakening check: catches anonymous fallback, AND->OR
                    // weakening, dropped schemes, and newly introduced weaker alternatives.
                    if is_security_weakened(&op1.security_dnf, &op2.security_dnf) {
                        auth_schemes_removed.push(route_key.clone());
                    }
                }
            }
        }

        let added_params_vec: Vec<String> = added_params.into_iter().collect();
        let mut delta_events = Vec::new();
        if prev_hash != curr_hash {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::OpenApiOrGraphQlChanged,
                origin,
                &curr_hash,
                serde_json::json!({ "artifact": "openapi", "previous_blake3": prev_hash }),
                detected_at_unix,
            ));
        }
        for route in &added_routes {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewRouteAdded,
                &format!("{origin} {route}"),
                &curr_hash,
                serde_json::json!({ "artifact": "openapi", "route": route }),
                detected_at_unix,
            ));
        }
        for param in &added_params_vec {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewShadowParam,
                &format!("{origin} {param}"),
                &curr_hash,
                serde_json::json!({ "artifact": "openapi", "param": param }),
                detected_at_unix,
            ));
        }
        for route in &auth_schemes_removed {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::AuthSchemeRemoved,
                &format!("{origin} {route}"),
                &curr_hash,
                serde_json::json!({ "artifact": "openapi", "weakened_route": route }),
                detected_at_unix,
            ));
        }

        let summary = ArtifactDiffSummary {
            origin: origin.to_owned(),
            artifact_kind: "openapi".into(),
            previous_blake3: Some(prev_hash),
            current_blake3: curr_hash.clone(),
            added_routes: added_routes.clone(),
            added_params: added_params_vec.clone(),
            auth_schemes_removed: auth_schemes_removed.clone(),
            added_mutations_or_actions: Vec::new(),
        };

        let causal_delta = if !added_routes.is_empty()
            || !added_params_vec.is_empty()
            || !auth_schemes_removed.is_empty()
        {
            let event_id = delta_events
                .first()
                .map(|e| e.event_id.clone())
                .unwrap_or_else(|| curr_hash.clone());
            Some(CausalDeltaDiff {
                delta_event_id: event_id,
                program_id: program_id.to_owned(),
                origin: origin.to_owned(),
                added_routes,
                added_graphql_ops: Vec::new(),
                added_server_actions: Vec::new(),
                added_params: added_params_vec,
                weakened_auth_routes: auth_schemes_removed,
                detected_at_unix,
            })
        } else {
            None
        };

        Ok(ArtifactDiffOutput {
            summary,
            causal_delta,
            delta_events,
        })
    }

    /// Structurally diffs two GraphQL Schema Definition Language (SDL) documents (`v1` vs `v2`).
    ///
    /// Detects:
    /// - Newly added mutations -> [`DeltaEventKind::NewGraphQlMutation`]
    /// - Newly added queries/subscriptions -> [`DeltaEventKind::NewRouteAdded`]
    /// - Newly added field arguments -> [`DeltaEventKind::NewShadowParam`].
    #[must_use]
    pub fn diff_graphql_sdl(
        &self,
        program_id: &str,
        origin: &str,
        v1_sdl: &str,
        v2_sdl: &str,
        detected_at_unix: i64,
    ) -> ArtifactDiffOutput {
        let v1_bounded = cap_str_bytes(v1_sdl, MAX_ARTIFACT_SPEC_BYTES);
        let v2_bounded = cap_str_bytes(v2_sdl, MAX_ARTIFACT_SPEC_BYTES);
        let s1 = parse_graphql_sdl(v1_bounded);
        let s2 = parse_graphql_sdl(v2_bounded);
        let prev_hash = blake3_hex(v1_sdl.trim().as_bytes());
        let curr_hash = blake3_hex(v2_sdl.trim().as_bytes());

        let mut added_queries = Vec::new();
        let mut added_mutations = Vec::new();
        let mut added_graphql_ops = Vec::new();
        let mut added_params = BTreeSet::new();

        for (op_name, args2) in &s2.queries {
            match s1.queries.get(op_name) {
                None => {
                    let label = format!("query.{op_name}");
                    added_queries.push(label.clone());
                    added_graphql_ops.push(label.clone());
                    for a in args2 {
                        added_params.insert(format!("{label}:{a}"));
                    }
                }
                Some(args1) => {
                    for a in args2.difference(args1) {
                        added_params.insert(format!("query.{op_name}:{a}"));
                    }
                }
            }
        }

        for (op_name, args2) in &s2.mutations {
            match s1.mutations.get(op_name) {
                None => {
                    let label = format!("mutation.{op_name}");
                    added_mutations.push(label.clone());
                    added_graphql_ops.push(label.clone());
                    for a in args2 {
                        added_params.insert(format!("{label}:{a}"));
                    }
                }
                Some(args1) => {
                    for a in args2.difference(args1) {
                        added_params.insert(format!("mutation.{op_name}:{a}"));
                    }
                }
            }
        }

        let added_params_vec: Vec<String> = added_params.into_iter().collect();
        let mut delta_events = Vec::new();
        if prev_hash != curr_hash {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::OpenApiOrGraphQlChanged,
                origin,
                &curr_hash,
                serde_json::json!({ "artifact": "graphql", "previous_blake3": prev_hash }),
                detected_at_unix,
            ));
        }
        for q in &added_queries {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewRouteAdded,
                &format!("{origin} {q}"),
                &curr_hash,
                serde_json::json!({ "artifact": "graphql", "operation": q }),
                detected_at_unix,
            ));
        }
        for m in &added_mutations {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewGraphQlMutation,
                &format!("{origin} {m}"),
                &curr_hash,
                serde_json::json!({ "artifact": "graphql", "mutation": m }),
                detected_at_unix,
            ));
        }
        for p in &added_params_vec {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewShadowParam,
                &format!("{origin} {p}"),
                &curr_hash,
                serde_json::json!({ "artifact": "graphql", "argument": p }),
                detected_at_unix,
            ));
        }

        let summary = ArtifactDiffSummary {
            origin: origin.to_owned(),
            artifact_kind: "graphql".into(),
            previous_blake3: Some(prev_hash),
            current_blake3: curr_hash.clone(),
            added_routes: added_queries.clone(),
            added_params: added_params_vec.clone(),
            auth_schemes_removed: Vec::new(),
            added_mutations_or_actions: added_mutations.clone(),
        };

        let causal_delta = if !added_graphql_ops.is_empty() || !added_params_vec.is_empty() {
            let event_id = delta_events
                .first()
                .map(|e| e.event_id.clone())
                .unwrap_or_else(|| curr_hash.clone());
            // Keep GraphQL operations exclusively in `added_graphql_ops` (NOT duplicated into
            // `added_routes`) so downstream causal routers do not dispatch duplicate mangled URLs.
            Some(CausalDeltaDiff {
                delta_event_id: event_id,
                program_id: program_id.to_owned(),
                origin: origin.to_owned(),
                added_routes: Vec::new(),
                added_graphql_ops,
                added_server_actions: Vec::new(),
                added_params: added_params_vec,
                weakened_auth_routes: Vec::new(),
                detected_at_unix,
            })
        } else {
            None
        };

        ArtifactDiffOutput {
            summary,
            causal_delta,
            delta_events,
        }
    }

    /// Structurally diffs two captured frontend build manifests (Next.js `_buildManifest.js`,
    /// Webpack chunk manifests, or Vite `manifest.json`).
    ///
    /// Detects:
    /// - Newly added routes/pages -> [`DeltaEventKind::NewRouteAdded`]
    /// - Newly added Next.js Server Actions -> [`DeltaEventKind::NewNextServerAction`]
    /// - Newly exposed `.map` sourcemaps -> [`DeltaEventKind::SourcemapExposed`]
    /// - Changed JS bundle hashes -> [`DeltaEventKind::JsBundleChanged`].
    #[must_use]
    pub fn diff_frontend_manifest(
        &self,
        program_id: &str,
        origin: &str,
        artifact_kind: &str,
        v1_raw: &str,
        v2_raw: &str,
        detected_at_unix: i64,
    ) -> ArtifactDiffOutput {
        let v1_bounded = cap_str_bytes(v1_raw, MAX_ARTIFACT_SPEC_BYTES);
        let v2_bounded = cap_str_bytes(v2_raw, MAX_ARTIFACT_SPEC_BYTES);
        let m1 = parse_frontend_manifest(v1_bounded);
        let m2 = parse_frontend_manifest(v2_bounded);

        let prev_hash = blake3_hex(v1_raw.as_bytes());
        let curr_hash = blake3_hex(v2_raw.as_bytes());

        let added_routes: Vec<String> = m2.routes.difference(&m1.routes).cloned().collect();
        let added_server_actions: Vec<String> = m2
            .server_actions
            .difference(&m1.server_actions)
            .cloned()
            .collect();
        let exposed_sourcemaps: Vec<String> =
            m2.sourcemaps.difference(&m1.sourcemaps).cloned().collect();
        let chunks_changed = m1.chunks != m2.chunks;

        let mut delta_events = Vec::new();
        if chunks_changed || prev_hash != curr_hash {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::JsBundleChanged,
                origin,
                &curr_hash,
                serde_json::json!({ "artifact": artifact_kind, "previous_blake3": prev_hash }),
                detected_at_unix,
            ));
        }
        for route in &added_routes {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewRouteAdded,
                &format!("{origin}{route}"),
                &curr_hash,
                serde_json::json!({ "artifact": artifact_kind, "route": route }),
                detected_at_unix,
            ));
        }
        for action in &added_server_actions {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::NewNextServerAction,
                &format!("{origin} action:{action}"),
                &curr_hash,
                serde_json::json!({ "artifact": artifact_kind, "server_action": action }),
                detected_at_unix,
            ));
        }
        for map_path in &exposed_sourcemaps {
            delta_events.push(make_delta_event(
                program_id,
                DeltaEventKind::SourcemapExposed,
                &format!("{origin} {map_path}"),
                &curr_hash,
                serde_json::json!({ "artifact": artifact_kind, "sourcemap": map_path }),
                detected_at_unix,
            ));
        }

        let summary = ArtifactDiffSummary {
            origin: origin.to_owned(),
            artifact_kind: artifact_kind.to_owned(),
            previous_blake3: Some(prev_hash),
            current_blake3: curr_hash.clone(),
            added_routes: added_routes.clone(),
            added_params: Vec::new(),
            auth_schemes_removed: Vec::new(),
            added_mutations_or_actions: added_server_actions.clone(),
        };

        let causal_delta = if !added_routes.is_empty() || !added_server_actions.is_empty() {
            let event_id = delta_events
                .first()
                .map(|e| e.event_id.clone())
                .unwrap_or_else(|| curr_hash.clone());
            Some(CausalDeltaDiff {
                delta_event_id: event_id,
                program_id: program_id.to_owned(),
                origin: origin.to_owned(),
                added_routes,
                added_graphql_ops: Vec::new(),
                added_server_actions,
                added_params: Vec::new(),
                weakened_auth_routes: Vec::new(),
                detected_at_unix,
            })
        } else {
            None
        };

        ArtifactDiffOutput {
            summary,
            causal_delta,
            delta_events,
        }
    }
}

fn cap_str_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[derive(Debug, Default)]
struct OpenApiOpInfo {
    params: BTreeSet<String>,
    /// Disjunctive Normal Form (OR of AND-requirement sets). Empty `Vec` or a contained empty
    /// `BTreeSet` represents anonymous access permitted.
    security_dnf: Vec<BTreeSet<String>>,
}

/// Parses an OpenAPI `security` array into DNF (`Vec<BTreeSet<String>>`):
/// - Each element object `{"mTLS": [], "bearer": []}` is a logical-AND requirement set.
/// - Multiple array elements `[{"mTLS": []}, {"bearer": []}]` are logical-OR alternatives.
/// - An empty array `[]` or an empty object `{}` permits anonymous access.
fn analyze_security(sec_val: &Value) -> Vec<BTreeSet<String>> {
    let Some(arr) = sec_val.as_array() else {
        return Vec::new();
    };
    if arr.is_empty() {
        return Vec::new();
    }
    let mut dnf = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(obj) = item.as_object() {
            let mut and_set = BTreeSet::new();
            for key in obj.keys() {
                and_set.insert(key.clone());
            }
            dnf.push(and_set);
        }
    }
    dnf
}

fn security_allows_anonymous(dnf: &[BTreeSet<String>]) -> bool {
    dnf.is_empty() || dnf.iter().any(BTreeSet::is_empty)
}

/// Returns `true` iff `v2` is strictly weaker than — or permits a credential combination not
/// already permitted by — `v1` under OpenAPI DNF security semantics.
fn is_security_weakened(v1: &[BTreeSet<String>], v2: &[BTreeSet<String>]) -> bool {
    if security_allows_anonymous(v1) {
        return false;
    }
    if security_allows_anonymous(v2) {
        return true;
    }
    // Every alternative accepted by v2 must satisfy at least one requirement set of v1.
    // If v2 introduces an alternative `req2` that is not a superset of any `req1` in v1
    // (e.g. AND->OR weakening or adding a weaker alternative scheme), security was weakened.
    v2.iter()
        .any(|req2| !v1.iter().any(|req1| req1.is_subset(req2)))
}

fn extract_param_names(params_val: Option<&Value>, out: &mut BTreeSet<String>) {
    if let Some(arr) = params_val.and_then(Value::as_array) {
        for item in arr {
            if let Some(name) = item.get("name").and_then(Value::as_str) {
                let loc = item.get("in").and_then(Value::as_str).unwrap_or("param");
                out.insert(format!("{loc}:{name}"));
            }
        }
    }
}

fn extract_openapi_operations(doc: &Value) -> BTreeMap<String, OpenApiOpInfo> {
    let global_sec = doc
        .get("security")
        .map(analyze_security)
        .unwrap_or_default();
    let mut ops = BTreeMap::new();
    let Some(paths) = doc.get("paths").and_then(Value::as_object) else {
        return ops;
    };

    let http_methods = [
        "get", "post", "put", "patch", "delete", "head", "options", "trace",
    ];

    for (path, path_item) in paths {
        let Some(path_obj) = path_item.as_object() else {
            continue;
        };
        let mut path_level_params = BTreeSet::new();
        extract_param_names(path_obj.get("parameters"), &mut path_level_params);

        for method in http_methods {
            let Some(op_obj) = path_obj.get(method).and_then(Value::as_object) else {
                continue;
            };
            let mut params = path_level_params.clone();
            extract_param_names(op_obj.get("parameters"), &mut params);

            // Extract top-level JSON requestBody properties if inline schema exists.
            if let Some(props) = op_obj
                .get("requestBody")
                .and_then(|rb| rb.get("content"))
                .and_then(|c| c.get("application/json"))
                .and_then(|j| j.get("schema"))
                .and_then(|s| s.get("properties"))
                .and_then(Value::as_object)
            {
                for prop_name in props.keys() {
                    params.insert(format!("body:{prop_name}"));
                }
            }

            let security_dnf = match op_obj.get("security") {
                Some(op_sec) => analyze_security(op_sec),
                None => global_sec.clone(),
            };

            let route_key = format!("{} {path}", method.to_ascii_uppercase());
            ops.insert(
                route_key,
                OpenApiOpInfo {
                    params,
                    security_dnf,
                },
            );
        }
    }

    ops
}

#[derive(Debug, Default)]
struct ParsedGraphQlSchema {
    queries: BTreeMap<String, BTreeSet<String>>,
    mutations: BTreeMap<String, BTreeSet<String>>,
}

/// Strips GraphQL `#` line comments, `"..."` strings, and `"""..."""` block descriptions while
/// preserving multi-byte UTF-8, handling `\"""` escapes, and terminating cleanly on EOF.
fn strip_graphql_comments_and_descriptions(sdl: &str) -> String {
    let mut out = String::with_capacity(sdl.len());
    let mut chars = sdl.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        // Block string `""" ... """`
        if ch == '"' && sdl[idx..].starts_with("\"\"\"") {
            // Advance past the two remaining opening quotes.
            let _ = chars.next();
            let _ = chars.next();
            while let Some((b_idx, b_ch)) = chars.next() {
                // GraphQL spec escaped triple quote `\"""` inside block string.
                if b_ch == '\\' && sdl[b_idx..].starts_with("\\\"\"\"") {
                    let _ = chars.next();
                    let _ = chars.next();
                    let _ = chars.next();
                    continue;
                }
                if b_ch == '"' && sdl[b_idx..].starts_with("\"\"\"") {
                    let _ = chars.next();
                    let _ = chars.next();
                    break;
                }
            }
            out.push(' ');
            continue;
        }
        // Single-line string literal `"..."`
        if ch == '"' {
            while let Some((_, s_ch)) = chars.next() {
                if s_ch == '\\' {
                    let _ = chars.next();
                    continue;
                }
                if s_ch == '"' || s_ch == '\n' {
                    break;
                }
            }
            out.push(' ');
            continue;
        }
        // Line comment `# ...`
        if ch == '#' {
            for (_, c_ch) in chars.by_ref() {
                if c_ch == '\n' {
                    out.push('\n');
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GqlTok {
    Ident(String),
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Equals,
    At,
    Other,
}

fn tokenize_graphql_sdl(cleaned: &str) -> Vec<GqlTok> {
    let mut tokens = Vec::new();
    let mut chars = cleaned.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch.is_whitespace() || ch == ',' {
            continue;
        }
        match ch {
            '{' => tokens.push(GqlTok::LBrace),
            '}' => tokens.push(GqlTok::RBrace),
            '(' => tokens.push(GqlTok::LParen),
            ')' => tokens.push(GqlTok::RParen),
            '[' => tokens.push(GqlTok::LBracket),
            ']' => tokens.push(GqlTok::RBracket),
            ':' => tokens.push(GqlTok::Colon),
            '=' => tokens.push(GqlTok::Equals),
            '@' => tokens.push(GqlTok::At),
            c if c.is_ascii_alphabetic() || c == '_' => {
                let mut end = idx + c.len_utf8();
                while let Some(&(n_idx, n_ch)) = chars.peek() {
                    if n_ch.is_ascii_alphanumeric() || n_ch == '_' {
                        end = n_idx + n_ch.len_utf8();
                        let _ = chars.next();
                    } else {
                        break;
                    }
                }
                tokens.push(GqlTok::Ident(cleaned[idx..end].to_owned()));
            }
            _ => tokens.push(GqlTok::Other),
        }
    }
    tokens
}

fn build_bracket_jump_table(tokens: &[GqlTok]) -> Vec<usize> {
    let n = tokens.len();
    let mut jump = vec![n; n];
    let mut brace_stack = Vec::new();
    let mut paren_stack = Vec::new();
    let mut bracket_stack = Vec::new();

    for (idx, tok) in tokens.iter().enumerate() {
        match tok {
            GqlTok::LBrace => brace_stack.push(idx),
            GqlTok::RBrace => {
                if let Some(open) = brace_stack.pop() {
                    jump[open] = idx + 1;
                }
            }
            GqlTok::LParen => paren_stack.push(idx),
            GqlTok::RParen => {
                if let Some(open) = paren_stack.pop() {
                    jump[open] = idx + 1;
                }
            }
            GqlTok::LBracket => bracket_stack.push(idx),
            GqlTok::RBracket => {
                if let Some(open) = bracket_stack.pop() {
                    jump[open] = idx + 1;
                }
            }
            _ => {}
        }
    }

    jump
}

fn balanced_group_inner_range(
    tokens: &[GqlTok],
    jump: &[usize],
    open: usize,
    limit: usize,
    close_tok: &GqlTok,
) -> (usize, usize, usize) {
    let bound = limit.min(tokens.len());
    let raw_close = jump.get(open).copied().unwrap_or(bound);
    let close = raw_close.min(bound);
    let inner_start = open.saturating_add(1).min(bound);
    let inner_end =
        if raw_close <= bound && close > inner_start && tokens.get(close - 1) == Some(close_tok) {
            close - 1
        } else {
            close.max(inner_start)
        };
    (inner_start, inner_end, close.max(inner_start))
}

fn find_block_brace_open(tokens: &[GqlTok], jump: &[usize], mut i: usize) -> Option<usize> {
    let n = tokens.len();
    while i < n {
        match tokens.get(i)? {
            GqlTok::LBrace => return Some(i),
            GqlTok::LParen | GqlTok::LBracket => {
                i = jump.get(i).copied().unwrap_or(n).min(n).max(i + 1);
            }
            GqlTok::Ident(s)
                if matches!(
                    s.as_str(),
                    "type"
                        | "schema"
                        | "extend"
                        | "input"
                        | "interface"
                        | "enum"
                        | "union"
                        | "scalar"
                        | "directive"
                ) =>
            {
                return None;
            }
            _ => i += 1,
        }
    }
    None
}

fn parse_graphql_sdl(sdl: &str) -> ParsedGraphQlSchema {
    let cleaned = strip_graphql_comments_and_descriptions(sdl);
    let tokens = tokenize_graphql_sdl(&cleaned);
    let jump = build_bracket_jump_table(&tokens);

    let mut query_type = "Query".to_owned();
    let mut mutation_type = "Mutation".to_owned();

    // Pass 1: discover custom root type names from `schema { query: ... mutation: ... }` blocks.
    let mut i = 0_usize;
    while i < tokens.len() {
        if matches!(tokens.get(i), Some(GqlTok::Ident(s)) if s == "schema") {
            if let Some(open) = find_block_brace_open(&tokens, &jump, i + 1) {
                let (inner_start, inner_end, close) =
                    balanced_group_inner_range(&tokens, &jump, open, tokens.len(), &GqlTok::RBrace);
                let block = tokens.get(inner_start..inner_end).unwrap_or(&[]);
                let mut j = 0_usize;
                while j + 2 < block.len() {
                    if let (Some(GqlTok::Ident(k)), Some(GqlTok::Colon), Some(GqlTok::Ident(v))) =
                        (block.get(j), block.get(j + 1), block.get(j + 2))
                    {
                        if k == "query" {
                            query_type.clone_from(v);
                        } else if k == "mutation" {
                            mutation_type.clone_from(v);
                        }
                        j += 3;
                    } else {
                        j += 1;
                    }
                }
                i = close.max(open + 1);
                continue;
            }
        }
        i += 1;
    }

    // Pass 2: parse all `type <Name> ... { ... }` and `extend type <Name> ... { ... }` blocks
    // with O(1) precomputed matching-brace/paren jumps so nested default objects `{ active: true }`
    // and directives `@deprecated(reason: "...")` never truncate subsequent fields or degrade to O(N^2).
    let mut parsed = ParsedGraphQlSchema::default();
    i = 0;
    while i < tokens.len() {
        let type_idx = if matches!(tokens.get(i), Some(GqlTok::Ident(s)) if s == "extend")
            && matches!(tokens.get(i + 1), Some(GqlTok::Ident(s)) if s == "type")
        {
            Some(i + 1)
        } else if matches!(tokens.get(i), Some(GqlTok::Ident(s)) if s == "type") {
            Some(i)
        } else {
            None
        };

        if let Some(t_idx) = type_idx {
            if let Some(GqlTok::Ident(type_name)) = tokens.get(t_idx + 1) {
                if let Some(open) = find_block_brace_open(&tokens, &jump, t_idx + 2) {
                    let (inner_start, inner_end, close) = balanced_group_inner_range(
                        &tokens,
                        &jump,
                        open,
                        tokens.len(),
                        &GqlTok::RBrace,
                    );
                    if type_name == &query_type {
                        parse_graphql_fields_tokens(
                            &tokens,
                            &jump,
                            inner_start,
                            inner_end,
                            &mut parsed.queries,
                        );
                    } else if type_name == &mutation_type {
                        parse_graphql_fields_tokens(
                            &tokens,
                            &jump,
                            inner_start,
                            inner_end,
                            &mut parsed.mutations,
                        );
                    }
                    i = close.max(open + 1);
                    continue;
                }
            }
        }
        i += 1;
    }

    parsed
}

fn parse_graphql_fields_tokens(
    tokens: &[GqlTok],
    jump: &[usize],
    start: usize,
    end: usize,
    out: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let limit = end.min(tokens.len());
    let mut i = start.min(limit);
    while i < limit {
        let Some(GqlTok::Ident(field_name)) = tokens.get(i) else {
            i += 1;
            continue;
        };
        let mut cursor = i + 1;
        let mut arg_range: Option<(usize, usize)> = None;
        if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::LParen)) {
            let (a_start, a_end, close_paren) =
                balanced_group_inner_range(tokens, jump, cursor, limit, &GqlTok::RParen);
            arg_range = Some((a_start, a_end));
            cursor = close_paren.max(cursor + 1);
        }
        if cursor >= limit || !matches!(tokens.get(cursor), Some(GqlTok::Colon)) {
            i += 1;
            continue;
        }

        let entry = out.entry(field_name.clone()).or_default();
        if let Some((a_start, a_end)) = arg_range {
            parse_graphql_args_tokens(tokens, jump, a_start, a_end, entry);
        }

        // Advance past `: ReturnType` (including `[Type!]!`) and any trailing `@directive(...)`.
        cursor = (cursor + 1).min(limit);
        cursor = skip_graphql_type_ref(tokens, jump, cursor, limit);
        while cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::At)) {
            cursor += 1;
            if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::Ident(_))) {
                cursor += 1;
            }
            if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::LParen)) {
                cursor = jump
                    .get(cursor)
                    .copied()
                    .unwrap_or(limit)
                    .min(limit)
                    .max(cursor + 1);
            }
        }
        i = cursor.max(i + 1);
    }
}

fn parse_graphql_args_tokens(
    tokens: &[GqlTok],
    jump: &[usize],
    start: usize,
    end: usize,
    out: &mut BTreeSet<String>,
) {
    let limit = end.min(tokens.len());
    let mut i = start.min(limit);
    while i < limit {
        if i + 1 < limit {
            if let (Some(GqlTok::Ident(arg_name)), Some(GqlTok::Colon)) =
                (tokens.get(i), tokens.get(i + 1))
            {
                out.insert(arg_name.clone());
                let mut cursor = skip_graphql_type_ref(tokens, jump, (i + 2).min(limit), limit);
                // Skip optional `= defaultValue` (including nested `{ ... }` or `[ ... ]` literals).
                if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::Equals)) {
                    cursor = skip_graphql_value(tokens, jump, (cursor + 1).min(limit), limit);
                }
                // Skip optional `@directive(...)` on the argument.
                while cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::At)) {
                    cursor += 1;
                    if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::Ident(_))) {
                        cursor += 1;
                    }
                    if cursor < limit && matches!(tokens.get(cursor), Some(GqlTok::LParen)) {
                        cursor = jump
                            .get(cursor)
                            .copied()
                            .unwrap_or(limit)
                            .min(limit)
                            .max(cursor + 1);
                    }
                }
                i = cursor.max(i + 1);
                continue;
            }
        }
        i += 1;
    }
}

fn skip_graphql_type_ref(tokens: &[GqlTok], jump: &[usize], mut i: usize, end: usize) -> usize {
    let limit = end.min(tokens.len());
    if i < limit && matches!(tokens.get(i), Some(GqlTok::LBracket)) {
        i = jump.get(i).copied().unwrap_or(limit).min(limit).max(i + 1);
    } else if i < limit && matches!(tokens.get(i), Some(GqlTok::Ident(_))) {
        i += 1;
    }
    while i < limit && matches!(tokens.get(i), Some(GqlTok::Other)) {
        i += 1;
    }
    i
}

fn skip_graphql_value(tokens: &[GqlTok], jump: &[usize], i: usize, end: usize) -> usize {
    let limit = end.min(tokens.len());
    if i >= limit {
        return limit;
    }
    match tokens.get(i) {
        Some(GqlTok::LBrace | GqlTok::LBracket) => {
            jump.get(i).copied().unwrap_or(limit).min(limit).max(i + 1)
        }
        Some(_) => i + 1,
        None => limit,
    }
}

struct ManifestRegexes {
    route_re: Option<Regex>,
    sorted_re: Option<Regex>,
    str_re: Option<Regex>,
    action_re: Option<Regex>,
    map_re: Option<Regex>,
    chunk_re: Option<Regex>,
}

fn manifest_regexes() -> &'static ManifestRegexes {
    static RE: OnceLock<ManifestRegexes> = OnceLock::new();
    RE.get_or_init(|| ManifestRegexes {
        route_re: Regex::new(r#"["'](/[A-Za-z0-9_\-\[\]\./]+)["']\s*:"#).ok(),
        sorted_re: Regex::new(r#"(?s)sortedPages\s*:\s*\[([^\]]*)\]"#).ok(),
        str_re: Regex::new(r#"["'](/[^"']*)["']"#).ok(),
        action_re: Regex::new(
            r#"(?:\$\$ACTION_[A-Za-z0-9_]+|createServerReference\(\s*["']([a-fA-F0-9]{16,64}|[A-Za-z0-9_:/-]+)["'])"#,
        )
        .ok(),
        map_re: Regex::new(r#"([A-Za-z0-9_/\.\-]+\.(?:m?js|css)\.map)\b"#).ok(),
        chunk_re: Regex::new(r#"([A-Za-z0-9_/\.\-]+\.(?:m?js|css))\b"#).ok(),
    })
}

#[derive(Debug, Default)]
struct ParsedFrontendManifest {
    routes: BTreeSet<String>,
    server_actions: BTreeSet<String>,
    sourcemaps: BTreeSet<String>,
    chunks: BTreeSet<String>,
}

fn parse_frontend_manifest(raw: &str) -> ParsedFrontendManifest {
    let mut out = ParsedFrontendManifest::default();

    // 1. Try JSON manifest parsing (Vite manifest.json, Webpack asset-manifest.json, Next.js JSON manifests).
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        extract_from_manifest_json(&val, &mut out);
    }

    let re = manifest_regexes();

    // 2. Parse Next.js `_buildManifest.js` route strings & sortedPages & chunks.
    if let Some(route_re) = &re.route_re {
        for cap in route_re.captures_iter(raw) {
            if let Some(m) = cap.get(1) {
                let route = m.as_str();
                if !route.ends_with(".js")
                    && !route.ends_with(".css")
                    && !route.ends_with(".map")
                    && !route.starts_with("/_next/static")
                {
                    out.routes.insert(route.to_owned());
                }
            }
        }
    }
    if let (Some(sorted_re), Some(str_re)) = (&re.sorted_re, &re.str_re) {
        if let Some(cap) = sorted_re.captures(raw) {
            if let Some(inner) = cap.get(1) {
                for s in str_re.captures_iter(inner.as_str()) {
                    if let Some(m) = s.get(1) {
                        out.routes.insert(m.as_str().to_owned());
                    }
                }
            }
        }
    }

    // 3. Detect Next.js Server Actions (`$$ACTION_...`, `createServerReference("...")`, `serverActions`).
    if let Some(action_re) = &re.action_re {
        for cap in action_re.captures_iter(raw) {
            if let Some(id) = cap.get(1) {
                out.server_actions.insert(id.as_str().to_owned());
            } else if let Some(full) = cap.get(0) {
                out.server_actions.insert(full.as_str().to_owned());
            }
        }
    }

    // 4. Detect exposed sourcemaps (`*.js.map`, `*.css.map`, `sourceMappingURL=...map`).
    if let Some(map_re) = &re.map_re {
        for cap in map_re.captures_iter(raw) {
            if let Some(m) = cap.get(1) {
                out.sourcemaps.insert(m.as_str().to_owned());
            }
        }
    }

    // 5. Detect JS/CSS chunk asset names.
    if let Some(chunk_re) = &re.chunk_re {
        for cap in chunk_re.captures_iter(raw) {
            if let Some(m) = cap.get(1) {
                out.chunks.insert(m.as_str().to_owned());
            }
        }
    }

    out
}

fn extract_from_manifest_json(val: &Value, out: &mut ParsedFrontendManifest) {
    let Some(obj) = val.as_object() else {
        return;
    };

    // Next.js `sortedPages` array
    if let Some(pages) = obj.get("sortedPages").and_then(Value::as_array) {
        for p in pages.iter().filter_map(Value::as_str) {
            out.routes.insert(p.to_owned());
        }
    }

    // Next.js `serverActions` object or array
    if let Some(actions) = obj.get("serverActions") {
        match actions {
            Value::Array(arr) => {
                for a in arr.iter().filter_map(Value::as_str) {
                    out.server_actions.insert(a.to_owned());
                }
            }
            Value::Object(map) => {
                for k in map.keys() {
                    out.server_actions.insert(k.clone());
                }
            }
            _ => {}
        }
    }

    // Vite manifest entries (`{ "src/pages/admin.tsx": { "file": "assets/admin-abc.js", "isEntry": true } }`)
    // and Webpack manifests (`{ "main.js": "/static/main.123.js", "main.js.map": "/static/main.123.js.map" }`)
    for (k, v) in obj {
        if k.starts_with('/') && !k.ends_with(".map") && !k.ends_with(".js") {
            out.routes.insert(k.clone());
        }
        if k.ends_with(".map") {
            out.sourcemaps.insert(k.clone());
        }
        if let Some(s) = v.as_str() {
            if s.ends_with(".map") {
                out.sourcemaps.insert(s.to_owned());
            } else if s.ends_with(".js") || s.ends_with(".mjs") || s.ends_with(".css") {
                out.chunks.insert(s.to_owned());
            }
        } else if let Some(entry_obj) = v.as_object() {
            if let Some(file) = entry_obj.get("file").and_then(Value::as_str) {
                if file.ends_with(".map") {
                    out.sourcemaps.insert(file.to_owned());
                } else {
                    out.chunks.insert(file.to_owned());
                }
            }
            if entry_obj
                .get("isEntry")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                let normalized_route = if k.starts_with('/') {
                    k.clone()
                } else {
                    format!("/{k}")
                };
                out.routes.insert(normalized_route);
            }
        }
    }
}

fn make_delta_event(
    program_id: &str,
    kind: DeltaEventKind,
    canonical_key: &str,
    snapshot_hash: &str,
    detail: Value,
    detected_at_unix: i64,
) -> DeltaEvent {
    let material = format!("{program_id}|{kind:?}|{canonical_key}|{snapshot_hash}");
    DeltaEvent {
        event_id: blake3_hex(material.as_bytes()),
        program_id: program_id.to_owned(),
        kind,
        canonical_key: canonical_key.to_owned(),
        detail_json: detail.to_string(),
        detected_at_unix,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openapi_diff_detects_new_route_new_param_and_removed_auth_scheme() {
        let v1 = r#"{
            "openapi": "3.0.3",
            "security": [{"bearerAuth": []}],
            "paths": {
                "/api/v1/billing": {
                    "get": {
                        "parameters": [{"name": "org_id", "in": "query"}]
                    }
                }
            }
        }"#;

        let v2 = r#"{
            "openapi": "3.0.3",
            "security": [{"bearerAuth": []}],
            "paths": {
                "/api/v1/billing": {
                    "get": {
                        "security": [],
                        "parameters": [
                            {"name": "org_id", "in": "query"},
                            {"name": "export_format", "in": "query"}
                        ]
                    }
                },
                "/api/v2/admin/audit": {
                    "post": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": { "properties": { "tenant": {} } }
                                }
                            }
                        }
                    }
                }
            }
        }"#;

        let engine = ArtifactDiffEngine::new();
        let diff = engine
            .diff_openapi("h1:acme", "https://api.acme.test", v1, v2, 1_760_000_000)
            .expect("diff openapi");

        assert_eq!(diff.summary.added_routes, vec!["POST /api/v2/admin/audit"]);
        assert_eq!(
            diff.summary.auth_schemes_removed,
            vec!["GET /api/v1/billing"]
        );
        assert!(diff
            .summary
            .added_params
            .iter()
            .any(|p| p.contains("export_format")));

        let causal = diff.causal_delta.expect("causal delta");
        assert_eq!(causal.weakened_auth_routes, vec!["GET /api/v1/billing"]);
        assert_eq!(causal.added_routes, vec!["POST /api/v2/admin/audit"]);

        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewRouteAdded));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::AuthSchemeRemoved));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewShadowParam));

        // Regression: OpenAPI optional-auth `{}` (`[{"bearerAuth": []}]` -> `[{}, {"bearerAuth": []}]`)
        // permits anonymous access and MUST emit AuthSchemeRemoved.
        let v2_optional_auth = r#"{
            "openapi": "3.0.3",
            "security": [{"bearerAuth": []}],
            "paths": {
                "/api/v1/billing": {
                    "get": {
                        "security": [{}, {"bearerAuth": []}],
                        "parameters": [{"name": "org_id", "in": "query"}]
                    }
                }
            }
        }"#;
        let opt_diff = engine
            .diff_openapi(
                "h1:acme",
                "https://api.acme.test",
                v1,
                v2_optional_auth,
                1_760_000_001,
            )
            .expect("optional auth diff");
        assert_eq!(
            opt_diff.summary.auth_schemes_removed,
            vec!["GET /api/v1/billing"]
        );
        assert!(opt_diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::AuthSchemeRemoved));
        assert_eq!(
            opt_diff.causal_delta.expect("causal").weakened_auth_routes,
            vec!["GET /api/v1/billing"]
        );
    }

    #[test]
    fn graphql_sdl_diff_detects_new_mutation_and_argument() {
        let v1 = r#"
            type Query {
                viewer: User
            }
            type Mutation {
                updateProfile(name: String!): Boolean
            }
        "#;
        let v2 = r#"
            """Updated schema"""
            type Query {
                viewer: User
                auditLogs(limit: Int): [String]
            }
            type Mutation {
                updateProfile(name: String!, roleOverride: String): Boolean
                impersonateTenant(tenantId: ID!): String
            }
        "#;

        let engine = ArtifactDiffEngine::new();
        let diff = engine.diff_graphql_sdl("h1:acme", "https://api.acme.test/graphql", v1, v2, 100);

        assert_eq!(
            diff.summary.added_mutations_or_actions,
            vec!["mutation.impersonateTenant"]
        );
        assert_eq!(diff.summary.added_routes, vec!["query.auditLogs"]);
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewGraphQlMutation));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewRouteAdded));
        assert!(diff
            .summary
            .added_params
            .iter()
            .any(|p| p.contains("roleOverride")));
    }

    #[test]
    fn frontend_manifest_diff_detects_nextjs_route_server_action_and_sourcemap() {
        let v1 = r#"
            self.__BUILD_MANIFEST = {
                "/dashboard": ["static/chunks/dashboard-111.js"],
                sortedPages: ["/dashboard"]
            };
        "#;
        let v2 = r#"
            self.__BUILD_MANIFEST = {
                "/dashboard": ["static/chunks/dashboard-222.js"],
                "/internal/billing-export": ["static/chunks/billing-999.js", "static/chunks/billing-999.js.map"],
                sortedPages: ["/dashboard", "/internal/billing-export"]
            };
            // createServerReference("a1b2c3d4e5f60718293a4b5c6d7e8f90")
            const fnRef = $$ACTION_exportTenantLedger;
        "#;

        let engine = ArtifactDiffEngine::new();
        let diff = engine.diff_frontend_manifest(
            "h1:acme",
            "https://app.acme.test",
            "nextjs_manifest",
            v1,
            v2,
            200,
        );

        assert_eq!(diff.summary.added_routes, vec!["/internal/billing-export"]);
        assert!(diff
            .summary
            .added_mutations_or_actions
            .iter()
            .any(|a| a == "$$ACTION_exportTenantLedger"));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewRouteAdded));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewNextServerAction));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::SourcemapExposed));

        let causal = diff.causal_delta.expect("causal delta");
        assert_eq!(causal.added_routes, vec!["/internal/billing-export"]);
        assert!(!causal.added_server_actions.is_empty());
    }

    #[test]
    fn frontend_manifest_diff_handles_vite_and_webpack_json_manifests() {
        let vite_v1 = r#"{
            "src/pages/home.tsx": { "file": "assets/home-111.js", "isEntry": true }
        }"#;
        let vite_v2 = r#"{
            "src/pages/home.tsx": { "file": "assets/home-111.js", "isEntry": true },
            "src/pages/console.tsx": { "file": "assets/console-999.js", "isEntry": true },
            "assets/console-999.js.map": "assets/console-999.js.map"
        }"#;

        let engine = ArtifactDiffEngine::new();
        let diff = engine.diff_frontend_manifest(
            "h1:acme",
            "https://vite.acme.test",
            "vite_manifest",
            vite_v1,
            vite_v2,
            300,
        );
        assert_eq!(diff.summary.added_routes, vec!["/src/pages/console.tsx"]);
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::SourcemapExposed));
        assert!(diff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::NewRouteAdded));
    }

    #[test]
    fn openapi_dnf_security_catches_and_to_or_and_weaker_alternatives_without_false_positives() {
        let engine = ArtifactDiffEngine::new();

        // 1. Weakening logical-AND `[{"mTLS":[],"bearer":[]}]` -> logical-OR `[{"mTLS":[]},{"bearer":[]}]`
        //    MUST emit AuthSchemeRemoved!
        let v1_and = r#"{
            "openapi": "3.0.3",
            "paths": {
                "/api/v1/transfer": {
                    "post": { "security": [{"mTLS": [], "bearer": []}] }
                }
            }
        }"#;
        let v2_or = r#"{
            "openapi": "3.0.3",
            "paths": {
                "/api/v1/transfer": {
                    "post": { "security": [{"mTLS": []}, {"bearer": []}] }
                }
            }
        }"#;
        let diff_and_or = engine
            .diff_openapi("h1:acme", "https://api.acme.test", v1_and, v2_or, 100)
            .expect("and->or");
        assert_eq!(
            diff_and_or.summary.auth_schemes_removed,
            vec!["POST /api/v1/transfer"]
        );

        // 2. Adding a weaker alternative `[{"bearer":[]}]` -> `[{"bearer":[]},{"apiKey":[]}]`
        //    MUST emit AuthSchemeRemoved!
        let v1_bearer = r#"{
            "openapi": "3.0.3",
            "paths": {
                "/api/v1/export": {
                    "get": { "security": [{"bearer": []}] }
                }
            }
        }"#;
        let v2_added_alt = r#"{
            "openapi": "3.0.3",
            "paths": {
                "/api/v1/export": {
                    "get": { "security": [{"bearer": []}, {"apiKey": []}] }
                }
            }
        }"#;
        let diff_alt = engine
            .diff_openapi(
                "h1:acme",
                "https://api.acme.test",
                v1_bearer,
                v2_added_alt,
                101,
            )
            .expect("weaker alt");
        assert_eq!(
            diff_alt.summary.auth_schemes_removed,
            vec!["GET /api/v1/export"]
        );

        // 3. Strengthening `[{"bearer":[]}]` -> `[{"bearer":[],"mTLS":[]}]` MUST NOT fire!
        let diff_stronger = engine
            .diff_openapi(
                "h1:acme",
                "https://api.acme.test",
                v1_bearer,
                v1_and
                    .replace("/api/v1/transfer", "/api/v1/export")
                    .replace("post", "get")
                    .as_str(),
                102,
            )
            .expect("stronger");
        assert!(diff_stronger.summary.auth_schemes_removed.is_empty());

        // 4. Tightening `[{"bearer":[]},{"apiKey":[]}]` -> `[{"bearer":[]}]` MUST NOT fire!
        let diff_tighter = engine
            .diff_openapi(
                "h1:acme",
                "https://api.acme.test",
                v2_added_alt,
                v1_bearer,
                103,
            )
            .expect("tighter");
        assert!(diff_tighter.summary.auth_schemes_removed.is_empty());

        // 5. Spec byte-size cap & malformed JSON rejected fail-closed.
        let huge = " ".repeat(MAX_ARTIFACT_SPEC_BYTES + 16);
        assert!(engine
            .diff_openapi("h1:acme", "https://api.acme.test", &huge, "{}", 104)
            .is_err());
        assert!(engine
            .diff_openapi("h1:acme", "https://api.acme.test", "{bad", "{}", 105)
            .is_err());
    }

    #[test]
    fn graphql_sdl_handles_unicode_nested_braces_directives_minified_and_no_duplicate_routes() {
        let engine = ArtifactDiffEngine::new();
        let v1 = r#"
            schema { query: RootQuery mutation: RootMutation }
            type RootQuery { ping: Boolean }
            type RootMutation { updateUser(id: ID!): Boolean }
        "#;
        // Includes: UTF-8 descriptions, escaped `\"""`, nested default object `{ active: true }`,
        // `@deprecated(reason: "use v2")`, minified single-line fields, and trailing unterminated `"""`!
        let v2 = r#"
            """日本語スキーマ 🚀 with escaped \""" triple quote"""
            schema { query: RootQuery mutation: RootMutation }
            type RootQuery { ping: Boolean search(filter: FilterInput = { active: true, nested: { a: 1 } }): [String] @deprecated(reason: "old (v1)") }
            extend type RootMutation { updateUser(id: ID!, force: Boolean = false): Boolean deleteTenant(org: ID!): Boolean }
            """unterminated trailing block comment xyz
        "#;

        let diff = engine.diff_graphql_sdl("h1:acme", "https://api.acme.test/graphql", v1, v2, 500);
        assert!(diff
            .summary
            .added_routes
            .contains(&"query.search".to_owned()));
        assert!(diff
            .summary
            .added_mutations_or_actions
            .contains(&"mutation.deleteTenant".to_owned()));
        assert!(diff
            .summary
            .added_params
            .iter()
            .any(|p| p == "mutation.updateUser:force"));
        assert!(diff
            .summary
            .added_params
            .iter()
            .any(|p| p == "query.search:filter"));

        // CausalDeltaDiff MUST keep GraphQL ops strictly in `added_graphql_ops` (NOT duplicated in `added_routes`)!
        let causal = diff.causal_delta.expect("causal delta");
        assert!(
            causal.added_routes.is_empty(),
            "GraphQL ops must not be duplicated into causal_delta.added_routes: {:?}",
            causal.added_routes
        );
        assert!(causal
            .added_graphql_ops
            .contains(&"query.search".to_owned()));
        assert!(causal
            .added_graphql_ops
            .contains(&"mutation.deleteTenant".to_owned()));
    }

    #[test]
    fn frontend_manifest_identical_and_json_server_actions_edge_cases() {
        let engine = ArtifactDiffEngine::new();
        let same = r#"{"sortedPages":["/home"]}"#;
        let no_diff = engine.diff_frontend_manifest(
            "h1:acme",
            "https://app.acme.test",
            "nextjs",
            same,
            same,
            10,
        );
        assert!(no_diff.causal_delta.is_none());
        assert!(no_diff.delta_events.is_empty());

        let v2 = r#"{"sortedPages":["/home","/billing"],"serverActions":{"act_01":{}}}"#;
        let with_action = engine.diff_frontend_manifest(
            "h1:acme",
            "https://app.acme.test",
            "nextjs",
            same,
            v2,
            20,
        );
        assert_eq!(with_action.summary.added_routes, vec!["/billing"]);
        assert_eq!(
            with_action.summary.added_mutations_or_actions,
            vec!["act_01"]
        );
    }

    #[test]
    fn openapi_inherits_path_params_and_global_security_and_unchanged_yields_none() {
        let engine = ArtifactDiffEngine::new();
        let doc = r#"{
            "openapi": "3.0.3",
            "security": [{"bearer": []}],
            "paths": {
                "/api/v1/orgs/{id}": {
                    "parameters": [{"name": "id", "in": "path"}],
                    "get": {}
                }
            }
        }"#;
        let same = engine
            .diff_openapi("h1:acme", "https://api.acme.test", doc, doc, 10)
            .expect("same");
        assert!(same.causal_delta.is_none());
        assert!(same.delta_events.is_empty());

        let v2 = r#"{
            "openapi": "3.0.3",
            "security": [{"bearer": []}],
            "paths": {
                "/api/v1/orgs/{id}": {
                    "parameters": [{"name": "id", "in": "path"}, {"name": "debug", "in": "query"}],
                    "get": {}
                }
            }
        }"#;
        let diff = engine
            .diff_openapi("h1:acme", "https://api.acme.test", doc, v2, 20)
            .expect("path param inherited");
        assert!(diff
            .summary
            .added_params
            .iter()
            .any(|p| p == "GET /api/v1/orgs/{id}:query:debug"));
    }

    #[test]
    fn graphql_comments_strings_and_unchanged_and_webpack_css_sourcemaps() {
        let engine = ArtifactDiffEngine::new();
        let sdl = r#"
            # line comment with type Mutation { fake: Int }
            type Query {
                info(note: String = "literal { brace }"): String
            }
        "#;
        let unchanged =
            engine.diff_graphql_sdl("h1:acme", "https://api.acme.test/graphql", sdl, sdl, 1);
        assert!(unchanged.causal_delta.is_none());
        assert!(unchanged.delta_events.is_empty());

        let m1 = r#"{"main.mjs":"assets/main-1.mjs"}"#;
        let m2 = r#"{"main.mjs":"assets/main-2.mjs","app.css.map":"assets/app.css.map"} createServerReference("0123456789abcdef0123456789abcdef")"#;
        let mdiff =
            engine.diff_frontend_manifest("h1:acme", "https://app.acme.test", "webpack", m1, m2, 2);
        assert!(mdiff
            .delta_events
            .iter()
            .any(|e| e.kind == DeltaEventKind::SourcemapExposed));
        assert!(mdiff
            .summary
            .added_mutations_or_actions
            .contains(&"0123456789abcdef0123456789abcdef".to_owned()));
    }

    #[test]
    fn graphql_sdl_truncated_eof_unclosed_delimiters_never_panic_and_preserve_tokens() {
        let engine = ArtifactDiffEngine::new();
        for truncated in [
            "schema {",
            "schema { query: CustomQ",
            "type Query {",
            "type Mutation {",
            "type Query { f(",
            "type Query { f(a: Int",
            "type Query { f(a: [String",
            "type Query { f(a: Int = {",
            "type Query { f(a: Int) @dir(",
            "extend type Query {",
            "schema { query: Q } type Q { ok: Int",
        ] {
            let diff = engine.diff_graphql_sdl(
                "h1:acme",
                "https://api.acme.test/graphql",
                "",
                truncated,
                42,
            );
            assert!(diff.delta_events.len() <= 16);
        }

        // Unclosed non-empty schema block must not silently drop the final root-type identifier.
        let parsed = parse_graphql_sdl("schema { query: CustomRoot\ntype CustomRoot { ping: Int }");
        assert!(parsed.queries.contains_key("ping"));
    }

    #[test]
    fn graphql_sdl_adversarial_nested_parens_stays_linear_time() {
        let depth = 8_000;
        let mut adversarial = String::with_capacity(depth * 3 + 32);
        adversarial.push_str("type Query { ");
        for _ in 0..depth {
            adversarial.push_str("a(");
        }
        for _ in 0..depth {
            adversarial.push(')');
        }
        adversarial.push_str(" }");

        let started = std::time::Instant::now();
        let parsed = parse_graphql_sdl(&adversarial);
        let elapsed = started.elapsed();
        assert!(parsed.queries.is_empty());
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "GraphQL SDL parser regressed to super-linear time: {elapsed:?}"
        );
    }

    proptest::proptest! {
        #[test]
        fn prop_graphql_sdl_and_manifest_and_openapi_never_panic_on_arbitrary_input(
            a in ".{0,256}",
            b in ".{0,256}",
        ) {
            let engine = ArtifactDiffEngine::new();
            let _ = engine.diff_graphql_sdl("h1:prop", "https://api.prop.test/graphql", &a, &b, 1);
            let _ = engine.diff_frontend_manifest("h1:prop", "https://app.prop.test", "nextjs", &a, &b, 1);
            let _ = engine.diff_openapi("h1:prop", "https://api.prop.test", &a, &b, 1);
        }

        #[test]
        fn prop_graphql_sdl_adversarial_tokens_never_panic(
            tokens in proptest::collection::vec(
                proptest::sample::select(vec![
                    "schema", "type", "extend", "Query", "Mutation", "f", "x", "Int",
                    "{", "}", "(", ")", "[", "]", ":", "=", "@", "\"\"\"", "\"", "#", "!", " "
                ]),
                0..120
            )
        ) {
            let sdl = tokens.join(" ");
            let engine = ArtifactDiffEngine::new();
            let _ = engine.diff_graphql_sdl("h1:prop", "https://api.prop.test/graphql", "", &sdl, 2);
        }
    }

    #[test]
    fn artifact_diff_covers_graphql_arg_directives_defaults_array_server_actions_and_utf8_trunc() {
        let engine = ArtifactDiffEngine::new();
        let prev_sdl = "type Query { search(q: String): [String!]! }";
        let curr_sdl = r#"
            type Query {
                search(
                    q: String = "default" @deprecated(reason: "use query"),
                    filters: [String!]! = ["a", "b"] @constraint(max: 10),
                    opts: FilterInput = { nested: [1, 2] } @tag(name: "v2")
                ): [String!]!
            }
        "#;
        let diff = engine.diff_graphql_sdl(
            "h1:acme",
            "https://api.acme.test/graphql",
            prev_sdl,
            curr_sdl,
            10,
        );
        assert!(diff
            .delta_events
            .iter()
            .any(|d| d.canonical_key.contains("filters") || d.canonical_key.contains("opts")));

        // Next.js manifest with `serverActions` as JSON Array + multi-byte UTF-8 truncation helper.
        let m_prev = r#"{"sortedPages":["/"],"serverActions":["act1"]}"#;
        let m_curr = r#"{"sortedPages":["/","/admin"],"serverActions":["act1","act2"]}"#;
        let m_diff = engine.diff_frontend_manifest(
            "h1:acme",
            "https://app.acme.test",
            "nextjs",
            m_prev,
            m_curr,
            11,
        );
        assert!(!m_diff.delta_events.is_empty());

        let utf8 = "日本語テキスト".repeat(10);
        let trunc = cap_str_bytes(&utf8, 10);
        assert!(trunc.len() <= 10 && utf8.starts_with(trunc));
    }
}
