//! Embedded Axum + SSE Local Telemetry & Control Dashboard (`127.0.0.1:8420`).
//!
//! Security invariants:
//! - **Loopback-only fail-closed bind**: rejects any non-loopback IP address (`!ip.is_loopback()`).
//! - **Per-session 256-bit CSPRNG CSRF token** verified via [`subtle::ConstantTimeEq`] on all
//!   mutating `POST` routes (`/api/pause`, `/api/resume`, `/api/sync/trigger`, `/api/steer`),
//!   persisted atomically with Unix `0o600` permissions to `<data_dir>/ui-session.csrf` (when not
//!   `--read-only`, with symlink rejection and RAII cleanup on shutdown/drop) for `lodestone tui --attach`.
//! - **Per-response 128-bit CSPRNG CSP nonce**: `default-src 'none'; style-src 'nonce-<hex>';
//!   script-src 'nonce-<hex>'; connect-src 'self'` plus `X-Content-Type-Options: nosniff`,
//!   `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
//! - **Zero external CDNs/fonts/npm & 100% XSS-safe DOM rendering**: `< 60 KB` self-contained
//!   dark cyber-precision HTML/CSS/JS using exclusively `.textContent` and `document.createElement`.
//! - **Strict `--read-only` mode**: returns `403 Forbidden` on all mutating routes.
//! - **Zero auto-submission UI**: findings halt strictly in the Human-Review Queue.

use std::convert::Infallible;
use std::io::Write as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use axum::body::Bytes;
use axum::extract::rejection::QueryRejection;
use axum::extract::{DefaultBodyLimit, Query, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use lodestone_core::{SecretRedactor, StateStore};
use rand::RngCore;
use rand_core::OsRng;
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use zeroize::Zeroizing;

use crate::config::pod_profile_slug;
use crate::control_plane::{AlertCounts, AlertSeverity, SteeringAction, SteeringCommand};
use crate::daemon::DaemonState;

/// Header carrying the per-session 256-bit CSRF token on all mutating `POST` routes.
pub const CSRF_HEADER_NAME: &str = "x-lodestone-csrf";

/// Filename written atomically (`0o600`, symlink-safe, cleaned on shutdown/drop) inside
/// `<data_dir>` so local `lodestone tui --attach` sessions can authenticate `POST /api/steer`.
pub const UI_SESSION_CSRF_FILENAME: &str = "ui-session.csrf";

/// Hard ceiling on simultaneous SSE dashboard subscribers (prevents connection exhaustion DoS).
pub const MAX_SSE_CONNECTIONS: usize = 16;

/// Maximum accepted JSON payload size for `POST /api/steer` (`64 KiB`).
const MAX_STEER_BODY_BYTES: usize = 64 * 1024;

/// Embedded dark cyber-precision 6-tab control console (`< 60 KB`, zero CDN, zero `innerHTML`).
const DASHBOARD_HTML_TEMPLATE: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LODESTONE — Control Deck</title>
<style nonce="__LODESTONE_CSP_NONCE__">
:root{--bg:#070b12;--bg2:#0c1320;--panel:#101929;--panel2:#152136;--bd:#1f304a;--bd2:#2c4469;--fg:#e5eef9;--muted:#889fc0;--acc:#38bdf8;--ok:#34d399;--warn:#fbbf24;--err:#f87171;--vio:#a78bfa}
*{box-sizing:border-box}
body{margin:0;font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--bg);color:var(--fg);font-variant-numeric:tabular-nums}
.topbar{position:sticky;top:0;z-index:20;background:var(--bg2);border-bottom:1px solid var(--bd);padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.brand{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{margin:0;font-size:14px;letter-spacing:.1em;color:var(--acc)}
.pills,.actions{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.pill{padding:3px 8px;border-radius:4px;font-size:11px;border:1px solid var(--bd);background:var(--panel);color:var(--fg);white-space:nowrap}
.pill.btn{cursor:pointer}
.pill.btn:hover{border-color:var(--acc)}
.pill.ok{border-color:#155e49;background:#0a221c;color:var(--ok)}
.pill.warn{border-color:#6b4f13;background:#241c09;color:var(--warn)}
.pill.err{border-color:#6f2328;background:#280d11;color:var(--err)}
.pill.vio{border-color:#4c3682;background:#19122e;color:var(--vio)}
.pill.acc{border-color:#195477;background:#0c2030;color:var(--acc)}
button,select,input{font:inherit;font-size:12px;color:var(--fg);background:var(--panel);border:1px solid var(--bd2);border-radius:4px;padding:4px 8px}
button{cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc);background:var(--panel2)}
button:disabled,select:disabled,input:disabled{opacity:.45;cursor:not-allowed}
button.sm{padding:2px 6px;font-size:11px}
button.ok{border-color:#155e49;color:var(--ok)}
button.warn{border-color:#6b4f13;color:var(--warn)}
button.err{border-color:#6f2328;color:var(--err)}
button.acc{border-color:#195477;color:var(--acc)}
input.num{width:64px;padding:2px 5px;font-size:11px}
input.txt{min-width:170px;padding:3px 6px;font-size:12px}
.tabs{display:flex;gap:4px;padding:8px 16px 0;border-bottom:1px solid var(--bd);background:var(--bg2);overflow-x:auto}
.tab{padding:7px 12px;border:1px solid transparent;border-bottom:none;border-radius:6px 6px 0 0;background:transparent;color:var(--muted);font-size:12px;white-space:nowrap}
.tab:hover{color:var(--fg);background:var(--panel)}
.tab.active{color:var(--acc);background:var(--bg);border-color:var(--bd);font-weight:700}
.toast{margin:10px 16px 0;padding:8px 12px;border-radius:6px;border:1px solid var(--bd2);background:var(--panel);display:flex;justify-content:space-between;align-items:center;gap:10px;font-size:12px}
.toast.ok{border-color:#155e49;background:#0a221c;color:var(--ok)}
.toast.err{border-color:#6f2328;background:#280d11;color:var(--err)}
.toast.warn{border-color:#6b4f13;background:#241c09;color:var(--warn)}
.hidden{display:none}
main{padding:14px 16px 24px;max-width:1760px;margin:0 auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:12px}
.stack{display:flex;flex-direction:column;gap:12px}
section{background:var(--panel);border:1px solid var(--bd);border-radius:8px;padding:12px;min-width:0}
.sec-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px}
h2{margin:0;font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:var(--muted)}
.kv{display:grid;grid-template-columns:1fr auto;gap:5px 12px;font-size:12px}
.kv .k{color:var(--muted)}
.kv .v{text-align:right;word-break:break-all}
.tbl-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:6px 6px;border-bottom:1px solid var(--bd);vertical-align:middle}
th{color:var(--muted);font-weight:600;white-space:nowrap}
tr:hover td{background:rgba(56,189,248,.04)}
.act-row{display:flex;gap:4px;flex-wrap:wrap;align-items:center}
.alert-item{padding:8px 10px;border:1px solid var(--bd);border-left-width:3px;border-radius:6px;background:var(--bg2);display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap}
.alert-item.critical{border-left-color:var(--err)}
.alert-item.warn{border-left-color:var(--warn)}
.alert-item.info{border-left-color:var(--acc)}
.alert-meta{display:flex;flex-direction:column;gap:3px;min-width:220px;flex:1}
.alert-title{font-weight:700}
.alert-detail{color:var(--muted);font-size:11px;word-break:break-word}
.alert-cli{color:var(--acc);font-size:11px;word-break:break-all}
.filters{display:flex;gap:4px;flex-wrap:wrap}
.fbtn.active{border-color:var(--acc);color:var(--acc);background:var(--panel2)}
#events{max-height:220px;overflow-y:auto;font-size:11px;display:flex;flex-direction:column;gap:3px}
.ev-line{padding:3px 6px;border-radius:4px;background:var(--bg2);border:1px solid var(--bd);word-break:break-word}
.muted{color:var(--muted)}
.ok-t{color:var(--ok)}
.warn-t{color:var(--warn)}
.err-t{color:var(--err)}
.vio-t{color:var(--vio)}
.acc-t{color:var(--acc)}
.zero-bar{padding:7px 12px;border:1px solid #155e49;border-radius:6px;background:#0a221c;color:var(--ok);font-size:12px}
.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px;padding-top:8px;border-top:1px solid var(--bd)}
.empty{color:var(--muted);font-size:12px;padding:8px 2px}
.tag{display:inline-block;padding:1px 5px;border-radius:3px;font-size:10px;border:1px solid var(--bd2);margin-right:3px;color:var(--vio);background:#17122a}
.tag.ok{border-color:#155e49;color:var(--ok);background:#0a221c}
.tag.warn{border-color:#6b4f13;color:var(--warn);background:#241c09}
.tag.err{border-color:#6f2328;color:var(--err);background:#280d11}
.tag.acc{border-color:#195477;color:var(--acc);background:#0c2030}
.kpi-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:8px}
.kpi-card{padding:8px 10px;border-radius:6px;border:1px solid var(--bd);background:var(--bg2);cursor:pointer;display:flex;flex-direction:column;gap:2px;text-align:left}
.kpi-card:hover{border-color:var(--acc);background:var(--panel2)}
.kpi-lbl{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.kpi-val{font-size:14px;font-weight:700}
.kpi-sub{font-size:10px;color:var(--muted);word-break:break-word}
</style>
</head>
<body>
<header class="topbar">
<div class="brand">
<h1>LODESTONE // CONTROL DECK</h1>
<span id="p-meta" class="pill acc">LOADING</span>
<span id="p-state" class="pill">INIT</span>
<span id="p-ram" class="pill">RAM --%</span>
<button id="p-crit" type="button" class="pill btn">CRIT 0</button>
<button id="p-warn" type="button" class="pill btn">WARN 0</button>
<button id="p-info" type="button" class="pill btn">INFO 0</button>
<button id="p-rev" type="button" class="pill btn">REVIEW 0</button>
<button id="p-gk" type="button" class="pill btn ok">GK CHAIN OK</button>
<span id="p-ro" class="pill warn hidden">READ-ONLY</span>
<span class="pill ok">ZERO AUTO-SUBMIT</span>
</div>
<div class="actions">
<button id="btn-pause" type="button" class="warn">Pause</button>
<button id="btn-resume" type="button" class="ok">Resume</button>
<button id="btn-sync" type="button" class="acc">Sync Scopes</button>
<button id="btn-refresh" type="button">Refresh</button>
</div>
</header>
<nav class="tabs" id="tab-bar">
<button type="button" class="tab active" data-tab="1">1 Overview &amp; Alerts</button>
<button type="button" class="tab" data-tab="2">2 Programs &amp; Steering</button>
<button type="button" class="tab" data-tab="3">3 EV / Rarity / VoS</button>
<button type="button" class="tab" data-tab="4">4 Auth Lanes &amp; Accounts</button>
<button type="button" class="tab" data-tab="5">5 Hypotheses &amp; Findings</button>
<button type="button" class="tab" data-tab="6">6 Gatekeeper &amp; Health</button>
</nav>
<div id="toast" class="toast hidden"><span id="toast-msg"></span><button id="toast-x" type="button" class="sm">Dismiss</button></div>
<main>
<div id="view-1" class="stack">
<section>
<div class="sec-head"><h2>SOTA Frontier Telemetry Summary (6 Engines)</h2><span class="pill ok">PASSIVE &bull; FIDES &bull; ZERO AUTO-SUBMIT</span></div>
<div id="sota-kpi" class="kpi-strip"></div>
</section>
<section>
<div class="sec-head"><h2>Live Actionable Alerts</h2><div class="filters" id="alert-filters"><button type="button" class="sm fbtn active" data-sev="all">All</button><button type="button" class="sm fbtn" data-sev="critical">Critical</button><button type="button" class="sm fbtn" data-sev="warn">Warn</button><button type="button" class="sm fbtn" data-sev="info">Info</button></div></div>
<div id="alert-list" class="stack"></div>
</section>
<div class="grid">
<section><div class="sec-head"><h2>Pod Watchdog &amp; Fleet Shard</h2></div><div id="pod-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>Work Queue Telemetry</h2></div><div id="wq-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>Programs, Chaos &amp; STADS</h2></div><div id="ov-kv" class="kv"></div></section>
</div>
<section><div class="sec-head"><h2>Live Telemetry Stream (SSE)</h2><span id="sse-pill" class="pill acc">CONNECTING</span></div><div id="events"></div></section>
</div>
<div id="view-2" class="stack hidden">
<section>
<div class="sec-head"><h2>Per-Bounty Live Steering (BehavioralGatekeeper Gated)</h2><span class="muted">Policy caps &amp; scope AST are non-overridable</span></div>
<div class="tbl-wrap"><table><thead><tr><th>Program</th><th>State</th><th>Focus</th><th>Boost</th><th>RPS / Policy</th><th>Queue (Q/BO/DL)</th><th>Roles</th><th>Top EV</th><th>Controls</th></tr></thead><tbody id="prog-body"></tbody></table></div>
<div class="toolbar"><span class="muted">Asset Mute Control:</span><select id="mute-prog"></select><input id="mute-asset" type="text" class="txt" placeholder="noisy.target.example"><button id="btn-mute" type="button" class="sm warn">Mute Asset</button><button id="btn-unmute" type="button" class="sm ok">Unmute Asset</button></div>
</section>
<section>
<div class="sec-head"><h2>Competition First-Mover Half-Life &amp; Zombie-SLA Radar</h2><span id="race-pill" class="pill acc">RACE --</span></div>
<div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Half-Life (h)</th><th>1st-Mover P</th><th>Crowd &lambda; (Burst)</th><th>Urgency</th><th>SLA Verdict</th><th>Triage / Payout (h)</th><th>Throttle</th></tr></thead><tbody id="race-body"></tbody></table></div>
</section>
</div>
<div id="view-3" class="stack hidden">
<section>
<div class="sec-head"><h2>EV / Rarity / Value-per-Step Queue</h2><span class="muted">Rarity 1.0–4.0x • Wald E[steps] &amp; P(reach) • Whittle • Knapsack</span></div>
<div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Stage</th><th>EV $/ps</th><th>Bandit</th><th>Rarity (1-4x)</th><th>E[steps]</th><th>P(reach)</th><th>VoS $/step</th><th>Whittle</th><th>Slice</th><th>Collision</th></tr></thead><tbody id="rank-body"></tbody></table></div>
</section>
<section>
<div class="sec-head"><h2>Competition Urgency &amp; EIG-ROI Next Passive Actions</h2><span class="muted">Exact Shannon mutual information &bull; passive allowlisted probes only</span></div>
<div class="tbl-wrap"><table><thead><tr><th>Target</th><th>Decision</th><th>Next Passive Action</th><th>EIG (bits)</th><th>EIG-ROI</th><th>Step / Risk</th><th>Race Urgency</th><th>Rationale</th></tr></thead><tbody id="eig-body"></tbody></table></div>
</section>
</div>
<div id="view-4" class="stack hidden">
<div class="grid">
<section><div class="sec-head"><h2>Batch Partition Summary</h2></div><div id="lane-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>Provisioned Session Slots (Non-Secret)</h2></div><div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Role</th><th>Headers</th><th>Status</th><th>Action</th></tr></thead><tbody id="sess-body"></tbody></table></div></section>
</div>
<div class="grid2">
<section><div class="sec-head"><h2>Lane 1: Immediate Unauth</h2></div><div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Surface</th><th>Endpoints</th><th>EV $</th></tr></thead><tbody id="l1-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Lane 2: Immediate Credentialed</h2></div><div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Surface</th><th>Roles</th><th>EV $</th></tr></thead><tbody id="l2-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Lane 3: Self-Service Account Queue</h2></div><div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Need</th><th>Email Rule</th><th>Uplift $</th><th>Provision</th></tr></thead><tbody id="l3-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Lane 4: Provisioned Wait Queue</h2></div><div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Asset</th><th>Need</th><th>Email Rule</th><th>Uplift $</th><th>Provision</th></tr></thead><tbody id="l4-body"></tbody></table></div></section>
</div>
<div class="grid2">
<section><div class="sec-head"><h2>Marginal Test-Account ROI Planner</h2><span class="pill acc">EIG UPLIFT</span></div><div class="tbl-wrap"><table><thead><tr><th>Target</th><th>Roles</th><th>Next Tier</th><th>Unlock EV $</th><th>Top Tier ROI</th><th>EIG Gain</th></tr></thead><tbody id="pol-roi-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Algebraic Role-Policy Anomalies (Passive)</h2><span class="pill ok">PASSIVE &bull; HUMAN REVIEW</span></div><div class="tbl-wrap"><table><thead><tr><th>Target</th><th>Anomaly</th><th>Resource / Verb</th><th>Roles</th><th>Conf</th><th>Safe Probe</th></tr></thead><tbody id="pol-anom-body"></tbody></table></div></section>
</div>
</div>
<div id="view-5" class="stack hidden">
<div class="zero-bar">ZERO-AUTO-SUBMISSION ENFORCED: All corroborated findings halt strictly at pending_human_review for manual researcher verification via bounty-report-studio.</div>
<div class="grid">
<section><div class="sec-head"><h2>ChainGraph, Noisy-OR &amp; Dinic Min-Cut</h2></div><div id="chain-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>Prior-Art Collision Avoidance &amp; Non-Colliding Pivots</h2></div><div class="tbl-wrap"><table><thead><tr><th>Source</th><th>Program</th><th>Collision</th><th>Top Pivot</th><th>Action</th></tr></thead><tbody id="piv-body"></tbody></table></div></section>
</div>
<section>
<div class="sec-head"><h2>Posture Lattice Regressions &amp; Boiling-Frog Drift</h2><span id="drift-pill" class="pill acc">DRIFT --</span></div>
<div id="drift-kv" class="kv"></div>
<div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Origin</th><th>Lattice</th><th>Score &Delta;</th><th>Regressions &amp; Boiling-Frog</th><th>Passive Probe</th></tr></thead><tbody id="drift-body"></tbody></table></div>
</section>
<section>
<div class="sec-head"><h2>FIDES Cross-Program Blast-Radius &amp; Portfolio HHI</h2><span id="blast-pill" class="pill ok">FIDES PUBLIC+DECLASSIFIED</span></div>
<div id="blast-kv" class="kv"></div>
<div class="tbl-wrap"><table><thead><tr><th>Target Program</th><th>Target Asset</th><th>Class</th><th>IDF Sim</th><th>1st-Mover / Coll</th><th>Blast EV $</th><th>Mandatory Safety Gates</th></tr></thead><tbody id="blast-body"></tbody></table></div>
</section>
<section>
<div class="sec-head"><h2>Shapley Root-Cause Consolidated CVD Bundles</h2><span id="shapley-pill" class="pill ok">SELF-DUPS 0</span></div>
<div id="shapley-kv" class="kv"></div>
<div class="tbl-wrap"><table><thead><tr><th>Program</th><th>Primary Root Cause</th><th>Subsumed Symptoms</th><th>Prevented</th><th>Shapley / Synergy</th><th>Causal Signals</th></tr></thead><tbody id="shapley-body"></tbody></table></div>
</section>
<section><div class="sec-head"><h2>Human-Review Findings Queue</h2><span id="cvd-pill" class="pill">CVD --</span></div><div class="tbl-wrap"><table><thead><tr><th>Severity</th><th>Rule</th><th>CWE</th><th>Program</th><th>Target</th><th>Title</th><th>Status</th></tr></thead><tbody id="find-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Hypothesis FSM Ledger</h2></div><div class="tbl-wrap"><table><thead><tr><th>ID</th><th>Program</th><th>Target</th><th>Class</th><th>State</th><th>P(H)</th><th>Budget</th></tr></thead><tbody id="hyp-body"></tbody></table></div></section>
</div>
<div id="view-6" class="stack hidden">
<div class="grid">
<section><div class="sec-head"><h2>BehavioralGatekeeper Telemetry &amp; Policy</h2></div><div id="gk-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>LeJEPA / Venn-Abers / CRC Scorecard</h2></div><div id="score-kv" class="kv"></div></section>
<section><div class="sec-head"><h2>DependencyDoctor Summary</h2></div><div id="doc-kv" class="kv"></div></section>
</div>
<div class="grid2">
<section>
<div class="sec-head"><h2>Fleet e-BH Finite-Sample FDR Certificate</h2><span id="fdr-pill" class="pill ok">FDR --</span></div>
<div id="fdr-kv" class="kv"></div>
<div class="tbl-wrap"><table><thead><tr><th>Rank</th><th>Program</th><th>Hypothesis</th><th>e-Value</th><th>p &le; 1/E</th></tr></thead><tbody id="fdr-body"></tbody></table></div>
</section>
<section>
<div class="sec-head"><h2>Page e-CUSUM Compliance Stress Martingale</h2><span id="stress-pill" class="pill ok">STRESS 0</span></div>
<div class="tbl-wrap"><table><thead><tr><th>Origin</th><th>Level</th><th>e-Value / Ville</th><th>EWMA</th><th>RPS Scale</th><th>Obs</th><th>Reason</th></tr></thead><tbody id="stress-body"></tbody></table></div>
</section>
</div>
<section><div class="sec-head"><h2>BLAKE3 Hash-Chained Gatekeeper Receipts</h2><span id="gk-chain-pill" class="pill ok">CHAIN VERIFIED</span></div><div class="tbl-wrap"><table><thead><tr><th>Seq</th><th>Verdict</th><th>Proposal BLAKE3</th><th>Receipt BLAKE3</th><th>Prev BLAKE3</th><th>Unix</th></tr></thead><tbody id="rcpt-body"></tbody></table></div></section>
<section><div class="sec-head"><h2>Degraded Dependencies &amp; Non-Destructive Fix Hints</h2></div><div class="tbl-wrap"><table><thead><tr><th>Name</th><th>Category</th><th>Status</th><th>Non-Destructive Fix Hint</th></tr></thead><tbody id="doc-body"></tbody></table></div></section>
</div>
</main>
<script nonce="__LODESTONE_CSP_NONCE__">
const CSRF="__LODESTONE_CSRF_TOKEN__";
const $=id=>document.getElementById(id);
let activeTab="1",sevFilter="all",lastSnap=null,readOnly=false,refreshTimer=null;
const rpsDrafts={};

function el(tag,cls,txt){
  const n=document.createElement(tag);
  if(cls)n.className=cls;
  if(txt!==undefined&&txt!==null)n.textContent=String(txt);
  return n;
}
function fmtNum(v,d){return(typeof v==="number"&&isFinite(v))?v.toFixed(d):"-";}
function shortHash(h){return typeof h==="string"&&h.length>16?h.slice(0,16)+"..":(h||"-");}
function tdH(cls,h){const t=el("td",cls,shortHash(h));if(h)t.title=h;return t;}
function setSev(s){sevFilter=s;for(const x of $("alert-filters").querySelectorAll(".fbtn"))x.className=x.dataset.sev===sevFilter?"sm fbtn active":"sm fbtn";if(lastSnap)renderAlerts(lastSnap);}
function verdictLabel(v){
  if(!v)return"-";
  if(typeof v==="string")return v;
  if(typeof v==="object"&&v.verdict){
    return v.reason?v.verdict+" ("+v.reason+")":v.verdict;
  }
  return String(v);
}
function showToast(msg,tone){
  const t=$("toast");
  t.className="toast "+(tone||"");
  $("toast-msg").textContent=msg;
}
function setTab(t){
  activeTab=String(t);
  for(const b of $("tab-bar").querySelectorAll(".tab")){
    b.className=b.dataset.tab===activeTab?"tab active":"tab";
  }
  for(let i=1;i<=6;i++){
    $("view-"+i).className=String(i)===activeTab?"stack":"stack hidden";
  }
}
function renderKv(id,rows){
  const box=$(id);box.textContent="";
  for(const[k,v,cls]of rows){
    box.appendChild(el("div","k",k));
    box.appendChild(el("div","v"+(cls?" "+cls:""),v));
  }
}
function emptyRow(cols,msg){
  const tr=el("tr");
  const td=el("td","empty",msg);
  td.colSpan=cols;
  tr.appendChild(td);
  return tr;
}

async function postSimple(path){
  try{
    const r=await fetch(path,{method:"POST",headers:{"X-Lodestone-Csrf":CSRF}});
    let body={};
    try{body=await r.json();}catch(_){}
    if(!r.ok){showToast(path+" rejected (HTTP "+r.status+"): "+(body.error||"denied"),"err");return;}
    showToast(path+" succeeded","ok");
    await refresh();
  }catch(e){showToast("Network error: "+e,"err");}
}

async function sendSteer(actionObj,reason){
  const payload={actor:"web-ui",action:actionObj};
  if(reason)payload.reason=reason;
  try{
    const r=await fetch("/api/steer",{
      method:"POST",
      headers:{"Content-Type":"application/json","X-Lodestone-Csrf":CSRF},
      body:JSON.stringify(payload)
    });
    let body={};
    try{body=await r.json();}catch(_){}
    if(r.status===200&&body.accepted){
      const rh=body.receipt?shortHash(body.receipt.receipt_blake3):"-";
      showToast("ALLOW ["+verdictLabel(body.gatekeeper_verdict)+"] "+body.message+" | receipt="+rh,"ok");
      await refresh();
    }else if(r.status===422){
      const rh=body.receipt?shortHash(body.receipt.receipt_blake3):"-";
      showToast("GATEKEEPER DENIED (422) ["+verdictLabel(body.gatekeeper_verdict)+"] "+(body.message||"")+" | receipt="+rh,"err");
      await refresh();
    }else{
      showToast("Steering rejected (HTTP "+r.status+"): "+(body.error||body.message||"forbidden"),"err");
    }
  }catch(e){showToast("Steering error: "+e,"err");}
}

function renderTop(snap){
  const m=snap.meta,w=snap.watchdog,ac=snap.alert_counts,gk=snap.gatekeeper_and_health.gatekeeper;
  readOnly=Boolean(m.read_only);
  $("p-meta").textContent=m.profile+" • shard "+m.shard_index+"/"+m.shard_total+" • v"+m.version;
  const st=$("p-state");
  st.textContent=m.paused?"PAUSED":"ACTIVE";
  st.className="pill "+(m.paused?"warn":"ok");
  const ram=$("p-ram");
  ram.textContent="RAM "+fmtNum(w.usage_pct,1)+"% ("+w.pressure+")";
  ram.className="pill "+(w.usage_pct>=85?"err":w.usage_pct>=75?"warn":"ok");
  $("p-crit").textContent="CRIT "+ac.critical;
  $("p-crit").className="pill btn "+(ac.critical>0?"err":"");
  $("p-warn").textContent="WARN "+ac.warn;
  $("p-warn").className="pill btn "+(ac.warn>0?"warn":"");
  $("p-info").textContent="INFO "+ac.info;
  $("p-info").className="pill btn "+(ac.info>0?"acc":"");
  const rev=$("p-rev");
  rev.textContent="REVIEW "+snap.overview.findings_pending_review;
  rev.className="pill btn "+(snap.overview.findings_pending_review>0?"err":"ok");
  const pgk=$("p-gk");
  pgk.textContent=gk.receipt_chain_valid?"GK CHAIN OK ("+gk.telemetry.total_evaluated+")":"GK CHAIN INVALID";
  pgk.className="pill btn "+(gk.receipt_chain_valid?"ok":"err");
  $("p-ro").className=readOnly?"pill warn":"pill warn hidden";
  $("btn-pause").disabled=readOnly;
  $("btn-resume").disabled=readOnly;
  $("btn-sync").disabled=readOnly;
  $("btn-mute").disabled=readOnly;
  $("btn-unmute").disabled=readOnly;
}

function renderAlerts(snap){
  const list=$("alert-list");list.textContent="";
  const items=(snap.alerts||[]).filter(a=>sevFilter==="all"||a.severity===sevFilter);
  if(!items.length){
    list.appendChild(el("div","empty","No active alerts matching filter ("+sevFilter+")."));
    return;
  }
  for(const a of items){
    const row=el("div","alert-item "+a.severity);
    const meta=el("div","alert-meta");
    const head=el("div","act-row");
    head.appendChild(el("span","pill "+(a.severity==="critical"?"err":a.severity==="warn"?"warn":"acc"),a.severity.toUpperCase()));
    head.appendChild(el("span","pill",a.kind));
    if(a.program_id)head.appendChild(el("span","pill acc",a.program_id));
    head.appendChild(el("span","alert-title",a.title));
    meta.appendChild(head);
    meta.appendChild(el("div","alert-detail",a.detail));
    if(a.remediation&&a.remediation.cli_hint){
      meta.appendChild(el("div","alert-cli","$ "+a.remediation.cli_hint));
    }
    row.appendChild(meta);
    if(a.remediation){
      const rem=a.remediation;
      const btn=el("button","sm "+(a.severity==="critical"?"err":"acc"),rem.label);
      if(rem.steering_action){
        btn.disabled=readOnly;
        btn.onclick=()=>sendSteer(rem.steering_action,"alert remediation: "+a.kind);
      }else if(rem.key_hint==="p"){
        btn.disabled=readOnly;
        btn.onclick=()=>postSimple("/api/pause");
      }else if(["1","2","3","4","5","6"].includes(rem.key_hint)){
        btn.onclick=()=>setTab(rem.key_hint);
      }else{
        btn.onclick=()=>setTab("6");
      }
      row.appendChild(btn);
    }
    list.appendChild(row);
  }
}

function renderOverview(snap){
  const m=snap.meta,w=snap.watchdog,ov=snap.overview,wq=ov.work_queue;
  renderKv("pod-kv",[
    ["Profile",m.profile],["Shard",m.shard_index+"/"+m.shard_total],
    ["RAM Usage",fmtNum(w.usage_pct,1)+"% ("+w.pressure+")",w.usage_pct>=85?"err-t":w.usage_pct>=75?"warn-t":"ok-t"],
    ["Spawns Paused",w.spawns_paused],["WAL Truncated",w.wal_truncated],
    ["Active Children",w.active_children],["Tarpit Blocks",ov.tarpit_blocks,ov.tarpit_blocks>0?"err-t":""],
    ["Read-Only UI",m.read_only]
  ]);
  renderKv("wq-kv",[
    ["Queued",wq.queued],["Leased / Running",wq.leased_or_running],
    ["Paused / Backoff",wq.paused_backoff,wq.paused_backoff>0?"warn-t":""],
    ["Dead-Letters",wq.dead_letter,wq.dead_letter>0?"err-t":"ok-t"],
    ["Completed",wq.completed]
  ]);
  renderKv("ov-kv",[
    ["Programs (Active / Total)",ov.programs_active+" / "+ov.programs_total],
    ["Programs Paused / Halted",ov.programs_paused,ov.programs_paused>0?"warn-t":""],
    ["Findings Pending Review",ov.findings_pending_review,ov.findings_pending_review>0?"err-t":"ok-t"],
    ["Chaos Tracked Programs",ov.chaos.tracked_programs],
    ["Chaos Hashed Subdomains",ov.chaos.total_tracked_hashes],
    ["STADS Pod-Hours Saved",fmtNum(ov.pod_hours_saved,2)]
  ]);
}

function renderPrograms(snap){
  const ae=document.activeElement;
  const fProg=ae&&ae.dataset?ae.dataset.rpsProg:"";
  const fSel=fProg?[ae.selectionStart,ae.selectionEnd]:null;
  const tb=$("prog-body");tb.textContent="";
  const sel=$("mute-prog");const prevSel=sel.value;sel.textContent="";
  const progs=snap.programs||[];
  if(!progs.length){
    tb.appendChild(emptyRow(9,"No programs loaded yet. Run scope sync to ingest authorized targets."));
    return;
  }
  const focusOpts=["all","rare_corners_first","fresh_deltas_only","credentialed_only"];
  let toFocus=null;
  for(const p of progs){
    const opt=el("option","",p.program_id);opt.value=p.program_id;sel.appendChild(opt);
    const tr=el("tr");
    const tdName=el("td");
    tdName.appendChild(el("div","",p.program_id));
    tdName.appendChild(el("div","muted",p.name+(p.offers_bounty?" [BOUNTY]":" [VDP]")));
    tr.appendChild(tdName);

    const stateTxt=p.emergency_halted?"HALTED":p.paused?"PAUSED":p.active?"ACTIVE":"INACTIVE";
    const stateCls=p.emergency_halted?"err":p.paused?"warn":p.active?"ok":"";
    const tdSt=el("td");
    tdSt.appendChild(el("span","pill "+stateCls,stateTxt));
    if(p.halt_reason)tdSt.appendChild(el("div","err-t",p.halt_reason));
    tr.appendChild(tdSt);

    const tdFoc=el("td");
    const fSelEl=el("select");
    for(const fm of focusOpts){
      const o=el("option","",fm);o.value=fm;if(fm===p.focus_mode)o.selected=true;fSelEl.appendChild(o);
    }
    fSelEl.disabled=readOnly;
    fSelEl.onchange=()=>sendSteer({action:"set_focus_mode",program_id:p.program_id,mode:fSelEl.value});
    tdFoc.appendChild(fSelEl);
    tr.appendChild(tdFoc);

    tr.appendChild(el("td","",fmtNum(p.priority_multiplier,2)+"x"+(p.pin_fast_lane?" [FL]":"")));

    const tdRps=el("td");
    const rBox=el("div","act-row");
    const rIn=el("input","num");rIn.type="number";rIn.step="0.5";rIn.min="0.1";rIn.max=String(p.policy_max_rps);rIn.dataset.rpsProg=p.program_id;
    rIn.value=Object.prototype.hasOwnProperty.call(rpsDrafts,p.program_id)?rpsDrafts[p.program_id]:fmtNum(p.effective_rps_cap,2);
    rIn.disabled=readOnly;
    rIn.oninput=()=>{rpsDrafts[p.program_id]=rIn.value;};
    if(fProg&&fProg===p.program_id)toFocus=rIn;
    const rBtn=el("button","sm","Set");rBtn.disabled=readOnly;
    rBtn.onclick=()=>{delete rpsDrafts[p.program_id];sendSteer({action:"set_rps_cap",program_id:p.program_id,max_rps:parseFloat(rIn.value)||0.5});};
    rBox.appendChild(rIn);rBox.appendChild(rBtn);rBox.appendChild(el("span","muted","/"+fmtNum(p.policy_max_rps,1)));
    tdRps.appendChild(rBox);
    tr.appendChild(tdRps);

    const qTxt=p.queued_count+"/"+p.backoff_count+"/"+p.dead_letter_count+(p.waf_throttled_hosts>0?" (WAF:"+p.waf_throttled_hosts+")":"");
    tr.appendChild(el("td",p.dead_letter_count>0?"err-t":p.backoff_count>0?"warn-t":"",qTxt));
    tr.appendChild(el("td","",p.available_role_count+"R"+(p.muted_asset_count>0?" ("+p.muted_asset_count+" muted)":"")));
    tr.appendChild(el("td","",fmtNum(p.top_ev_per_pod_sec,2)));

    const tdCtl=el("td");
    const row=el("div","act-row");
    const bPR=el("button","sm "+(p.paused||p.emergency_halted?"ok":"warn"),p.paused||p.emergency_halted?"Resume":"Pause");
    bPR.disabled=readOnly;
    bPR.onclick=()=>sendSteer({action:(p.paused||p.emergency_halted)?"resume_program":"pause_program",program_id:p.program_id});
    const boosted=p.priority_multiplier>=1.9&&p.pin_fast_lane;
    const bBoost=el("button","sm acc",boosted?"Reset 1x":"Boost 2x");
    bBoost.disabled=readOnly;
    bBoost.onclick=()=>sendSteer({action:"boost_priority",program_id:p.program_id,multiplier:boosted?1.0:2.0,pin_fast_lane:!boosted});
    const bUn=el("button","sm","Unstick");
    bUn.disabled=readOnly;
    bUn.onclick=()=>sendSteer({action:"unstick_program",program_id:p.program_id,requeue_dead_letters:true,reset_backoff:true});
    const bAcc=el("button","sm ok","2R Ready");
    bAcc.disabled=readOnly;
    bAcc.onclick=()=>sendSteer({action:"mark_test_accounts_provisioned",program_id:p.program_id,asset_canonical:null,role_count:2,role_labels:["user_a","user_b"],expires_at_unix:null});
    const bHalt=el("button","sm err","Halt");
    bHalt.disabled=readOnly;
    bHalt.onclick=()=>sendSteer({action:"emergency_halt_program",program_id:p.program_id,reason:"operator emergency halt from web-ui"});
    row.appendChild(bPR);row.appendChild(bBoost);row.appendChild(bUn);row.appendChild(bAcc);row.appendChild(bHalt);
    tdCtl.appendChild(row);
    tr.appendChild(tdCtl);
    tb.appendChild(tr);
  }
  if(prevSel&&progs.some(p=>p.program_id===prevSel))sel.value=prevSel;
  if(toFocus){toFocus.focus();if(fSel&&fSel[0]!=null)try{toFocus.setSelectionRange(fSel[0],fSel[1]);}catch(_){}}
}

function renderRankings(snap){
  const tb=$("rank-body");tb.textContent="";
  const rows=snap.rankings||[];
  if(!rows.length){tb.appendChild(emptyRow(12,"No ranked targets available."));return;}
  for(const r of rows.slice(0,40)){
    const e=r.entry,rar=r.rarity,tr=el("tr");
    tr.appendChild(el("td","",e.program_id));
    tr.appendChild(el("td","",e.asset_id));
    tr.appendChild(el("td","muted",e.stage));
    tr.appendChild(el("td","",fmtNum(e.breakdown.ev_per_pod_sec,2)));
    tr.appendChild(el("td","acc-t",fmtNum(e.bandit_utility_per_pod_sec,2)));
    const tdR=el("td");
    tdR.appendChild(el("span","vio-t",fmtNum(rar.rarity_multiplier,2)+"x "));
    for(const tag of (rar.rare_corner_reasons||[]).slice(0,2))tdR.appendChild(el("span","tag",tag));
    tr.appendChild(tdR);
    tr.appendChild(el("td","",fmtNum(r.expected_steps,1)));
    tr.appendChild(el("td","",fmtNum(r.reachability_prob*100,0)+"%"));
    tr.appendChild(el("td","ok-t",fmtNum(r.value_per_step_usd,1)));
    tr.appendChild(el("td","",fmtNum(e.whittle_urgency,2)+"x"));
    tr.appendChild(el("td","muted",e.allocation_slice));
    const cCls=r.collision_verdict==="high_collision_duplicate"?"err-t":r.collision_verdict==="partial_overlap"?"warn-t":"ok-t";
    tr.appendChild(el("td",cCls,r.collision_verdict+" ("+fmtNum(r.collision_prob*100,0)+"%)"));
    tb.appendChild(tr);
  }
}

function renderAuthLanes(snap){
  const al=snap.auth_lanes,p=al.plan,wa=p.worker_allocation;
  renderKv("lane-kv",[
    ["Targets Owned / Seen",p.targets_owned_by_shard+" / "+p.targets_seen],
    ["Skipped (Other Shards)",p.targets_skipped_other_shards],
    ["Workers (Unauth / Cred / Total)",wa.unauth_workers+" / "+wa.credentialed_workers+" / "+wa.total_workers],
    ["Wasted Auth-Wall Probes Avoided",p.wasted_auth_wall_probes_avoided,"ok-t"],
    ["Unlocked EV if Provisioned","$"+fmtNum(p.total_unlocked_ev_if_provisioned_usd,0),"acc-t"]
  ]);
  const sb=$("sess-body");sb.textContent="";
  if(!(al.sessions||[]).length){sb.appendChild(emptyRow(6,"No provisioned test-account slots recorded."));}
  else{
    for(const s of al.sessions){
      const tr=el("tr");
      tr.appendChild(el("td","",s.program_id));
      tr.appendChild(el("td","",s.asset_canonical||"* (program-wide)"));
      tr.appendChild(el("td","acc-t",s.role_name));
      tr.appendChild(el("td","muted",(s.header_names||[]).join(", ")));
      tr.appendChild(el("td",s.verified_healthy?"ok-t":"warn-t",s.verified_healthy?"healthy":"unverified"));
      const tdA=el("td");
      const bClr=el("button","sm warn","Clear");bClr.disabled=readOnly;
      bClr.onclick=()=>sendSteer({action:"mark_test_accounts_provisioned",program_id:s.program_id,asset_canonical:s.asset_canonical,role_count:0,role_labels:[],expires_at_unix:null});
      tdA.appendChild(bClr);tr.appendChild(tdA);
      sb.appendChild(tr);
    }
  }
  const fillRun=(id,items,cred)=>{
    const tb=$(id);tb.textContent="";
    if(!items.length){tb.appendChild(emptyRow(5,"Empty lane."));return;}
    for(const x of items){
      const tr=el("tr");
      tr.appendChild(el("td","",x.program_id));
      tr.appendChild(el("td","",x.asset_canonical));
      tr.appendChild(el("td","muted",x.surface_kind));
      if(cred){
        tr.appendChild(el("td",x.dual_role_ready?"ok-t":"warn-t",x.available_auth_profiles+"/"+x.accounts_needed+(x.dual_role_ready?" [2R]":"")));
      }else{
        tr.appendChild(el("td","",String((x.endpoints||[]).length)));
      }
      tr.appendChild(el("td","",fmtNum(x.expected_ev_usd,0)));
      tb.appendChild(tr);
    }
  };
  fillRun("l1-body",p.immediate_unauth||[],false);
  fillRun("l2-body",p.immediate_credentialed||[],true);

  const fillQueue=(id,items)=>{
    const tb=$(id);tb.textContent="";
    if(!items.length){tb.appendChild(emptyRow(6,"No accounts queued."));return;}
    for(const q of items){
      const tr=el("tr");
      tr.appendChild(el("td","",q.program_id));
      tr.appendChild(el("td","",q.asset_canonical));
      tr.appendChild(el("td","",q.accounts_needed+"R"));
      tr.appendChild(el("td","muted",q.program_email_rule||"-"));
      tr.appendChild(el("td","ok-t","$"+fmtNum(q.estimated_auth_ev_uplift_usd,0)));
      const tdB=el("td");const row=el("div","act-row");
      const b1=el("button","sm acc","1R Ready");b1.disabled=readOnly;
      b1.onclick=()=>sendSteer({action:"mark_test_accounts_provisioned",program_id:q.program_id,asset_canonical:q.asset_canonical,role_count:1,role_labels:["user_a"],expires_at_unix:null});
      const b2=el("button","sm ok","2R Ready");b2.disabled=readOnly;
      b2.onclick=()=>sendSteer({action:"mark_test_accounts_provisioned",program_id:q.program_id,asset_canonical:q.asset_canonical,role_count:2,role_labels:["user_a","user_b"],expires_at_unix:null});
      row.appendChild(b1);row.appendChild(b2);tdB.appendChild(row);tr.appendChild(tdB);
      tb.appendChild(tr);
    }
  };
  fillQueue("l3-body",p.self_service_account_queue||[]);
  fillQueue("l4-body",p.provisioned_account_wait_queue||[]);
}

function renderHypAndFindings(snap){
  const hc=snap.hypotheses_and_collisions,cs=hc.chains_summary,fr=snap.findings_review;
  renderKv("chain-kv",[
    ["Compound Attack Chains",cs.total_chains],
    ["Max Bayesian Noisy-OR Sink Risk",fmtNum(cs.max_bayesian_sink_risk*100,1)+"%"],
    ["Dinic Min-Cut Choke Points",cs.min_cut_node_count],
    ["CVD Studio Ready",fr.cvd_ready,fr.cvd_ready?"ok-t":"warn-t"],
    ["Zero Auto-Submission Enforced",fr.zero_auto_submission_enforced,"ok-t"]
  ]);
  const cvd=$("cvd-pill");
  cvd.textContent=fr.cvd_ready?"CVD READY":"CVD DEGRADED";
  cvd.className="pill "+(fr.cvd_ready?"ok":"warn");

  const pb=$("piv-body");pb.textContent="";
  if(!(hc.collision_pivots||[]).length){pb.appendChild(emptyRow(5,"No prior-art collisions requiring pivot."));}
  else{
    for(const c of hc.collision_pivots){
      const tr=el("tr");
      tr.appendChild(el("td","",c.source_id));
      tr.appendChild(el("td","",c.program_id));
      tr.appendChild(el("td","warn-t",c.verdict+" ("+fmtNum(c.collision_prob*100,0)+"%)"));
      const top=(c.accepted_pivots||[])[0];
      tr.appendChild(el("td","",top?top.title+" ("+(top.target_cwe||"-")+")":"none"));
      const tdA=el("td");
      const b=el("button","sm acc","Force Pivot");b.disabled=readOnly;
      b.onclick=()=>sendSteer({action:"force_non_colliding_pivot",program_id:c.program_id,source_id:c.source_id});
      tdA.appendChild(b);tr.appendChild(tdA);
      pb.appendChild(tr);
    }
  }

  const fb=$("find-body");fb.textContent="";
  if(!(fr.findings||[]).length){fb.appendChild(emptyRow(7,"No findings in human-review queue."));}
  else{
    for(const f of fr.findings.slice(0,50)){
      const tr=el("tr");
      const sCls=f.severity==="critical"||f.severity==="high"?"err":f.severity==="medium"?"warn":"acc";
      const tdS=el("td");tdS.appendChild(el("span","pill "+sCls,f.severity));tr.appendChild(tdS);
      tr.appendChild(el("td","",f.rule_id));
      tr.appendChild(el("td","muted",f.cwe_id||"-"));
      tr.appendChild(el("td","",f.program_id));
      tr.appendChild(el("td","",f.target_url));
      tr.appendChild(el("td","",f.title));
      tr.appendChild(el("td","warn-t",f.status));
      fb.appendChild(tr);
    }
  }

  const hb=$("hyp-body");hb.textContent="";
  if(!(hc.hypotheses||[]).length){hb.appendChild(emptyRow(7,"No active hypotheses."));}
  else{
    for(const h of hc.hypotheses.slice(0,50)){
      const tr=el("tr");
      const prob=1/(1+Math.exp(-h.log_odds));
      tr.appendChild(el("td","muted",h.id));
      tr.appendChild(el("td","",h.program_id));
      tr.appendChild(el("td","",h.target));
      tr.appendChild(el("td","acc-t",h.vuln_class));
      tr.appendChild(el("td","",h.state));
      tr.appendChild(el("td","",fmtNum(prob,2)));
      tr.appendChild(el("td","",String(h.probe_budget_remaining)));
      hb.appendChild(tr);
    }
  }
}

function renderGatekeeperAndHealth(snap){
  const gh=snap.gatekeeper_and_health,gk=gh.gatekeeper,t=gk.telemetry,sc=gh.scorecard,doc=gh.doctor;
  renderKv("gk-kv",[
    ["Receipt Chain",gk.receipt_chain_valid?"VERIFIED":"INVALID",gk.receipt_chain_valid?"ok-t":"err-t"],
    ["Total Evaluated / Allowed",t.total_evaluated+" / "+t.allowed],
    ["Denied Scope / Taint",t.denied_scope+" / "+t.denied_taint,(t.denied_scope+t.denied_taint)>0?"err-t":"ok-t"],
    ["Rerouted Loops / Halted Budget",t.rerouted_loops+" / "+t.halted_budget],
    ["Blocked Auto-Submit",t.blocked_auto_submit,t.blocked_auto_submit>0?"err-t":"ok-t"],
    ["Zero Auto-Submit Policy",gk.policy.enforce_zero_auto_submit,"ok-t"],
    ["LLM Override Allowed",gk.policy.allow_llm_override,gk.policy.allow_llm_override?"err-t":"ok-t"],
    ["Tracked History Keys",gk.tracked_history_keys],
    ["Chain Head BLAKE3",shortHash(t.chain_head_blake3)]
  ]);
  renderKv("score-kv",[
    ["Samples",sc.sample_count],["Brier Score",fmtNum(sc.brier_score,4)],
    ["Brier Skill (BSS)",fmtNum(sc.brier_skill_score,4)],["ECE (10-bin)",fmtNum(sc.ece,4)],
    ["CRC Threshold",sc.crc_threshold==null?"warmup":fmtNum(sc.crc_threshold,4)],
    ["CRC Target Alpha",sc.crc_target_alpha==null?"-":fmtNum(sc.crc_target_alpha,3)],
    ["CRC Empirical Risk",sc.crc_empirical_risk==null?"-":fmtNum(sc.crc_empirical_risk,4)],
    ["STADS Pod-Hours Saved",fmtNum(sc.pod_hours_saved,2)],
    ["Auto-Demoted",sc.auto_demoted,sc.auto_demoted?"warn-t":"ok-t"],
    ["LeJEPA Steps",gh.lejepa_train_steps]
  ]);
  renderKv("doc-kv",[
    ["Recon Binaries Ready",doc.recon_ready+" / "+doc.recon_total],
    ["Ecosystem Siblings Ready",doc.ecosystem_ready+" / "+doc.ecosystem_total],
    ["bounty-report-studio CVD",doc.cvd_ready?"ready":"degraded",doc.cvd_ready?"ok-t":"warn-t"],
    ["Degraded Items",(doc.degraded_items||[]).length],
    ["Cached At (Unix)",doc.cached_at_unix]
  ]);

  const cp=$("gk-chain-pill");
  cp.textContent=gk.receipt_chain_valid?"BLAKE3 CHAIN VERIFIED":"BLAKE3 CHAIN INVALID";
  cp.className="pill "+(gk.receipt_chain_valid?"ok":"err");

  const rb=$("rcpt-body");rb.textContent="";
  const rcpts=(gk.recent_receipts||[]).slice().reverse();
  if(!rcpts.length){rb.appendChild(emptyRow(6,"No Gatekeeper receipts emitted yet."));}
  else{
    for(const r of rcpts){
      const tr=el("tr");
      const vl=verdictLabel(r.verdict);
      tr.appendChild(el("td","",String(r.seq)));
      tr.appendChild(el("td",vl==="allow"?"ok-t":"err-t",vl));
      tr.appendChild(tdH("muted",r.proposal_blake3));
      tr.appendChild(tdH("acc-t",r.receipt_blake3));
      tr.appendChild(tdH("muted",r.prev_receipt_blake3));
      tr.appendChild(el("td","muted",String(r.timestamp_unix)));
      rb.appendChild(tr);
    }
  }

  const db=$("doc-body");db.textContent="";
  if(!(doc.degraded_items||[]).length){db.appendChild(emptyRow(4,"All probed recon binaries, siblings, and CVD pipeline ready."));}
  else{
    for(const d of doc.degraded_items){
      const tr=el("tr");
      tr.appendChild(el("td","",d.name));
      tr.appendChild(el("td","muted",d.category));
      tr.appendChild(el("td","warn-t",d.status));
      tr.appendChild(el("td","acc-t",d.remediation_hint));
      db.appendChild(tr);
    }
  }
}

function fmtVerb(v){return !v?"-":typeof v==="string"?v.toUpperCase():(v.other?String(v.other).toUpperCase():String(v));}
function pillTd(c,t){const d=el("td");d.appendChild(el("span","pill "+c,t));return d;}
function mkRow(cells){const tr=el("tr");for(const x of cells)tr.appendChild(Array.isArray(x)?el("td",x[0],x[1]):x);return tr;}

function renderFrontiers(snap){
  const f=snap.frontiers||{},race=f.race_summary||{},drift=f.posture_regressions||{},blast=f.blast_radius||{},eigs=f.eig_policy_summary||[],shap=f.shapley_clusters||{},fdr=f.fdr_certificate||null,stress=f.compliance_stress||{};
  const anomN=eigs.reduce((s,x)=>s+(x.anomalies||[]).length,0);
  const unlEv=eigs.reduce((s,x)=>s+((x.test_account_roi&&x.test_account_roi.total_unlockable_ev_usd)||0),0);
  const opps=blast.top_opportunities||[],ph=blast.portfolio_hhi||{},sDups=shap.total_self_duplicates_prevented||0;
  const bCnt=(shap.root_cause_clusters&&shap.root_cause_clusters.consolidated_bundle_count)||0;
  const advs=stress.active_advisories||[],hlT=race.shortest_half_life_hours==null?"-":fmtNum(race.shortest_half_life_hours,1)+"h";

  const kb=$("sota-kpi");kb.textContent="";
  for(const[l,v,s,c,t]of[
    ["Zombie SLAs / Race",(race.zombie_program_count||0)+" zombie","min HL "+hlT+" • "+(race.programs_evaluated||0)+" progs",(race.zombie_program_count||0)>0?"warn-t":"ok-t","2"],
    ["Posture Regressions",String(drift.total_regressions_detected||0),(drift.total_boiling_frog_alerts||0)+" boiling-frog • "+(drift.tracked_origins||0)+" orig",(drift.total_boiling_frog_alerts||0)>0?"err-t":(drift.total_regressions_detected||0)>0?"warn-t":"ok-t","5"],
    ["Blast-Radius Opps",String(opps.length),"HHI "+fmtNum(ph.hhi,2)+" • FIDES Public",opps.length>0?"acc-t":"ok-t","5"],
    ["EIG / Role Anomalies",anomN+" anom","+$"+fmtNum(unlEv,0)+" acct EV • "+eigs.length+" tgt",anomN>0?"warn-t":"ok-t","4"],
    ["Self-Dups Prevented",String(sDups),bCnt+" CVD bundles • 0 auto-submit",sDups>0?"ok-t":"acc-t","5"],
    ["e-BH FDR / Stress",fdr?fdr.discovered_count+"/"+fdr.total_hypotheses:"0/0",advs.length+" stress adv • "+(stress.tracked_origins||0)+" orig",advs.length>0?"err-t":"ok-t","6"]
  ]){
    const cd=el("button","kpi-card");cd.type="button";
    cd.appendChild(el("span","kpi-lbl",l));cd.appendChild(el("span","kpi-val "+c,v));cd.appendChild(el("span","kpi-sub",s));
    cd.onclick=()=>setTab(t);kb.appendChild(cd);
  }

  const rp=$("race-pill"),asses=race.assessments||[],zAl=race.zombie_alerts||[],rMap={},rb=$("race-body");
  rp.textContent=(race.programs_evaluated||0)+" PROGS • "+(race.zombie_program_count||0)+" ZOMBIE • MIN HL "+hlT;
  rp.className="pill "+((race.zombie_program_count||0)>0?"warn":"acc");
  rb.textContent="";
  if(!asses.length&&!zAl.length)rb.appendChild(emptyRow(8,"No competition race assessments recorded yet."));
  else{
    for(const a of asses){
      rMap[a.program_id]=a;const lq=a.liquidity||{},v=lq.verdict||"active_responsive";
      const tdV=pillTd(v==="zombie_unresponsive"?"err":v==="slow_sla_degraded"?"warn":"ok",v);
      if(lq.rationale)tdV.title=lq.rationale;
      rb.appendChild(mkRow([
        ["",a.program_id],
        [a.first_mover_half_life_hours<12?"err-t":a.first_mover_half_life_hours<48?"warn-t":"ok-t",fmtNum(a.first_mover_half_life_hours,1)],
        ["",fmtNum((a.first_mover_survival||0)*100,0)+"%"],
        ["muted",fmtNum(a.total_crowd_intensity,3)+" ("+fmtNum(a.hawkes_burst_intensity,3)+")"],
        [a.race_urgency_multiplier>=1.8?"warn-t":"acc-t",fmtNum(a.race_urgency_multiplier,2)+"x"],
        tdV,
        ["muted",fmtNum(lq.expected_triage_hours,0)+" / "+fmtNum(lq.expected_payout_hours,0)],
        [(lq.recommended_throttle_factor||1)<0.99?"warn-t":"ok-t",fmtNum((lq.recommended_throttle_factor||1)*100,0)+"%"]
      ]));
    }
    for(const z of zAl){
      if(rMap[z.program_id])continue;
      const v=z.verdict||"zombie_unresponsive",tdV=pillTd(v==="zombie_unresponsive"?"err":"warn",v);
      if(z.rationale)tdV.title=z.rationale;
      rb.appendChild(mkRow([
        ["",z.program_id],["muted","-"],["muted","-"],["muted","-"],["muted","-"],tdV,
        ["muted",fmtNum(z.expected_triage_hours,0)+" / "+fmtNum(z.expected_payout_hours,0)],
        ["warn-t",fmtNum((z.recommended_throttle_factor||1)*100,0)+"%"]
      ]));
    }
  }

  const eb=$("eig-body");eb.textContent="";
  if(!eigs.length)eb.appendChild(emptyRow(8,"No EIG-ROI passive policy plans computed yet."));
  else for(const ep of eigs){
    const d=ep.eig_decision||{},b=d.best||(ep.top_action_rankings||[])[0]||null,dt=d.decision||"optimal_stop";
    const rm=rMap[ep.target_id]||asses.find(x=>ep.target_id&&ep.target_id.includes(x.program_id))||null;
    eb.appendChild(mkRow([
      ["",ep.target_id],
      pillTd(dt==="execute_action"?"ok":"muted",dt),
      ["acc-t",b?b.action:"stop"],
      ["",b?fmtNum(b.eig_bits,3):fmtNum(d.remaining_entropy_bits,3)],
      ["ok-t",b?fmtNum(b.eig_roi_usd_bits_per_step,1):fmtNum(d.max_eig_roi,1)],
      ["muted",b?fmtNum(b.step_cost,1)+" / "+fmtNum(b.compliance_risk,2):"-"],
      [rm&&rm.race_urgency_multiplier>=1.8?"warn-t":"muted",rm?fmtNum(rm.race_urgency_multiplier,2)+"x ("+fmtNum(rm.first_mover_half_life_hours,1)+"h)":"-"],
      ["muted",d.reason||"-"]
    ]));
  }

  const prb=$("pol-roi-body"),pab=$("pol-anom-body");prb.textContent="";pab.textContent="";let aRows=0;
  if(!eigs.length)prb.appendChild(emptyRow(6,"No test-account ROI tiers evaluated yet."));
  else for(const ep of eigs){
    const r=ep.test_account_roi||{},top=(r.tier_rankings||[]).find(t=>!t.already_provisioned)||(r.tier_rankings||[])[0]||null;
    prb.appendChild(mkRow([
      ["",ep.target_id],
      ["",String(r.current_provisioned_roles||0)+"R"+(r.has_privileged_role?"+Admin":"")],
      ["acc-t",r.recommended_next_tier||"none"],
      ["ok-t","$"+fmtNum(r.total_unlockable_ev_usd,0)],
      ["",top?fmtNum(top.marginal_roi_score,1)+" ("+top.unlocked_surface_count+" surf)":"-"],
      ["vio-t",top?fmtNum(top.estimated_eig_bits_gain,2)+" b":"-"]
    ]));
    for(const an of (ep.anomalies||[])){
      aRows++;
      pab.appendChild(mkRow([
        ["",ep.target_id],
        pillTd(an.kind==="privilege_inversion"?"err":"warn",an.kind),
        ["",an.resource_template+" ["+fmtVerb(an.verb)+"]"],
        ["muted",(an.involved_roles||[]).join(", ")],
        ["",fmtNum((an.confidence||0)*100,0)+"%"],
        ["acc-t",an.recommended_action]
      ]));
    }
  }
  if(!aRows)pab.appendChild(emptyRow(6,"No passive role-policy anomalies detected."));

  const dp=$("drift-pill"),db=$("drift-body"),reps=drift.recent_reports||[];
  dp.textContent=(drift.total_regressions_detected||0)+" REGR • "+(drift.total_boiling_frog_alerts||0)+" BOILING-FROG";
  dp.className="pill "+((drift.total_boiling_frog_alerts||0)>0?"err":(drift.total_regressions_detected||0)>0?"warn":"ok");
  renderKv("drift-kv",[
    ["Tracked Origins / Snapshots",(drift.tracked_origins||0)+" / "+(drift.total_snapshots_ingested||0)],
    ["Lattice Regressions / Dist Drifts",(drift.total_regressions_detected||0)+" / "+(drift.total_distribution_drifts||0),(drift.total_regressions_detected||0)>0?"warn-t":"ok-t"],
    ["Page-Hinkley Boiling-Frog Alerts",drift.total_boiling_frog_alerts||0,(drift.total_boiling_frog_alerts||0)>0?"err-t":"ok-t"]
  ]);
  db.textContent="";
  if(!reps.length)db.appendChild(emptyRow(6,"No posture lattice drift reports captured yet."));
  else for(const r of reps){
    const dl=(r.current_posture_score||0)-(r.previous_posture_score||0),tdR=el("td");
    for(const g of (r.regressions||[]).slice(0,3))tdR.appendChild(el("span","tag warn",g.axis+":"+g.code));
    if(r.boiling_frog_alert)tdR.appendChild(el("span","tag err","BOILING-FROG PH="+fmtNum(r.boiling_frog_alert.ph_statistic,2)));
    if(!tdR.childNodes.length)tdR.textContent="none";
    db.appendChild(mkRow([
      ["",r.program_id],["",r.origin_key],
      pillTd(r.lattice_order==="weaker"?"err":r.lattice_order==="incomparable"?"warn":"ok",r.lattice_order),
      [dl<0?"err-t":dl>0?"ok-t":"muted",fmtNum(r.previous_posture_score,2)+" -> "+fmtNum(r.current_posture_score,2)],
      tdR,["acc-t",(r.recommended_probes||[]).slice(0,2).join(", ")||"-"]
    ]));
  }

  const topV=(ph.top_vendor_shares||[]).slice(0,3).map(v=>v.vendor_key+" ("+fmtNum((v.share||0)*100,0)+"%)").join(", ")||"-";
  const bp=$("blast-pill"),bb=$("blast-body");
  bp.textContent=opps.length+" OPPS • HHI "+fmtNum(ph.hhi,3)+" • "+(blast.auto_submit_prohibited!==false?"0 AUTO-SUBMIT":"CHECK");
  bp.className="pill "+(blast.auto_submit_prohibited!==false?"ok":"err");
  renderKv("blast-kv",[
    ["Assets / Distinct Vendors",(ph.total_assets||0)+" / "+(ph.distinct_vendors||0)],
    ["Portfolio HHI / Eff Vendors",fmtNum(ph.hhi,4)+" / "+fmtNum(ph.effective_vendor_count,2)],
    ["Top Vendor Shares",topV],
    ["Zero Auto-Submit",blast.auto_submit_prohibited!==false,"ok-t"]
  ]);
  bb.textContent="";
  if(!opps.length)bb.appendChild(emptyRow(7,"No cross-program FIDES blast-radius opportunities matched."));
  else for(const o of opps){
    const tdG=el("td");
    for(const[ok,lbl]of[[o.requires_target_scope_recheck,"SCOPE RECHECK"],[o.requires_gatekeeper_approval,"GATEKEEPER"],[o.independent_oracle_required,"3x+1 ORACLE"],[o.auto_submit_prohibited,"0 AUTO-SUBMIT"]])tdG.appendChild(el("span","tag "+(ok?"ok":"err"),lbl));
    bb.appendChild(mkRow([
      ["",o.target_program_id],["",o.target_asset_canonical],["acc-t",o.finding_class],
      ["",fmtNum((o.idf_similarity||0)*100,0)+"%"],
      ["muted",fmtNum((o.first_mover_prob||0)*100,0)+"% / "+fmtNum((o.collision_prob||0)*100,0)+"%"],
      ["ok-t","$"+fmtNum(o.blast_ev_usd,0)],tdG
    ]));
  }

  const sp=$("shapley-pill"),shb=$("shapley-body"),sReps=shap.shapley_reports||[];
  const mErr=sReps.reduce((m,r)=>Math.max(m,r.efficiency_error||0),0),mGr=sReps.reduce((m,r)=>Math.max(m,r.grand_coalition_value||0),0);
  sp.textContent=sDups+" SELF-DUPS PREVENTED • "+bCnt+" BUNDLES • 0 AUTO-SUBMIT";
  sp.className="pill "+(shap.auto_submit_prohibited!==false?"ok":"err");
  renderKv("shapley-kv",[
    ["Shapley Games / Max Grand Risk",sReps.length+" / "+fmtNum(mGr*100,1)+"%"],
    ["Max Efficiency Error",mErr.toExponential(1),"ok-t"],
    ["Self-Dups Prevented / Auto-Submit",sDups+" / "+(shap.auto_submit_prohibited!==false?"PROHIBITED":"CHECK"),"ok-t"]
  ]);
  shb.textContent="";
  const bnds=(shap.root_cause_clusters&&shap.root_cause_clusters.bundles)||[];
  if(!bnds.length)shb.appendChild(emptyRow(6,"No consolidated root-cause CVD bundles active yet."));
  else for(const b of bnds){
    const tdS=el("td");
    for(const sg of (b.causal_signals||[]).slice(0,3))tdS.appendChild(el("span","tag acc",sg));
    tdS.appendChild(el("span","tag "+(b.auto_submit_prohibited?"ok":"err"),"0 AUTO-SUBMIT"));
    shb.appendChild(mkRow([
      ["",b.program_id],["acc-t",b.primary_root_cause_finding_key],
      ["muted",(b.subsumed_symptom_keys||[]).join(", ")||"none"],
      [b.self_duplicate_reports_prevented>0?"ok-t":"muted",String(b.self_duplicate_reports_prevented||0)],
      ["",fmtNum(b.cluster_total_shapley_risk,3)+" / syn "+fmtNum(b.max_pair_synergy,3)],tdS
    ]));
  }

  const fp=$("fdr-pill"),fb=$("fdr-body");fb.textContent="";
  if(!fdr){
    fp.textContent="FDR IDLE";fp.className="pill";
    renderKv("fdr-kv",[["Status","No hypotheses evaluated for e-BH FDR yet"]]);
    fb.appendChild(emptyRow(5,"No e-BH FDR discoveries yet."));
  }else{
    fp.textContent=fdr.discovered_count+"/"+fdr.total_hypotheses+" @ FDR<="+fmtNum(fdr.guaranteed_fdr_upper_bound,3);
    fp.className="pill ok";
    renderKv("fdr-kv",[
      ["Alpha / Guaranteed FDR",fmtNum(fdr.alpha_fdr,3)+" / "+fmtNum(fdr.guaranteed_fdr_upper_bound,3),"ok-t"],
      ["Discoveries (k* / M)",fdr.discovered_count+" / "+fdr.total_hypotheses,"acc-t"],
      ["Cutoff E* / Max / Mean",fmtNum(fdr.rejection_threshold_e,2)+" / "+fmtNum(fdr.max_e_value,2)+" / "+fmtNum(fdr.mean_e_value,2)]
    ]);
    const sels=fdr.selected_hypotheses||[];
    if(!sels.length)fb.appendChild(emptyRow(5,"No hypotheses cleared the e-BH threshold."));
    else for(const d of sels.slice(0,25))fb.appendChild(mkRow([["",String(d.rank)],["",d.program_id],["acc-t",d.hypothesis_id],["ok-t",fmtNum(d.e_value,2)],["muted",fmtNum(d.implied_p_upper_bound,4)]]));
  }

  const stp=$("stress-pill"),stb=$("stress-body");
  stp.textContent=(stress.tracked_origins||0)+" ORIGINS • "+advs.length+" ADVISORIES";
  stp.className="pill "+(advs.length>0?"err":"ok");
  stb.textContent="";
  if(!advs.length)stb.appendChild(emptyRow(7,"All tracked origins within healthy compliance martingale envelope."));
  else for(const a of advs){
    const lc=a.level==="throttle_required"?"err":a.level==="elevated_warn"?"warn":"ok";
    stb.appendChild(mkRow([
      ["",a.origin_key],pillTd(lc,a.level),
      [lc+"-t",fmtNum(a.e_value,1)+" / "+fmtNum(a.ville_threshold,1)],
      ["",fmtNum(a.ewma_stress,2)],["warn-t",fmtNum((a.recommended_rps_scale||1)*100,0)+"%"],
      ["muted",String(a.observations||0)],["muted",a.reason||"-"]
    ]));
  }
}

async function refresh(){
  try{
    const r=await fetch("/api/control-plane");
    if(!r.ok){showToast("Failed to fetch /api/control-plane: HTTP "+r.status,"err");return;}
    const snap=await r.json();
    lastSnap=snap;
    renderTop(snap);
    renderAlerts(snap);
    renderOverview(snap);
    renderPrograms(snap);
    renderRankings(snap);
    renderAuthLanes(snap);
    renderHypAndFindings(snap);
    renderGatekeeperAndHealth(snap);
    renderFrontiers(snap);
  }catch(e){showToast("Control-plane refresh failed: "+e,"err");}
}

$("btn-pause").onclick=()=>postSimple("/api/pause");
$("btn-resume").onclick=()=>postSimple("/api/resume");
$("btn-sync").onclick=()=>postSimple("/api/sync/trigger");
$("btn-refresh").onclick=()=>refresh();
$("toast-x").onclick=()=>{$("toast").className="toast hidden";};
$("p-crit").onclick=()=>{setTab("1");setSev("critical");};
$("p-warn").onclick=()=>{setTab("1");setSev("warn");};
$("p-info").onclick=()=>{setTab("1");setSev("info");};
$("p-rev").onclick=()=>setTab("5");
$("p-gk").onclick=()=>setTab("6");
$("btn-mute").onclick=()=>{const pid=$("mute-prog").value,a=$("mute-asset").value.trim();if(!pid||!a){showToast("Select a program and enter an asset to mute.","warn");return;}sendSteer({action:"mute_asset",program_id:pid,asset_canonical:a,muted:true});};
$("btn-unmute").onclick=()=>{const pid=$("mute-prog").value,a=$("mute-asset").value.trim();if(!pid||!a){showToast("Select a program and enter an asset to unmute.","warn");return;}sendSteer({action:"mute_asset",program_id:pid,asset_canonical:a,muted:false});};
for(const b of $("tab-bar").querySelectorAll(".tab"))b.onclick=()=>setTab(b.dataset.tab);
for(const b of $("alert-filters").querySelectorAll(".fbtn"))b.onclick=()=>setSev(b.dataset.sev);
document.addEventListener("keydown",e=>{
  if(e.target&&["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName))return;
  if(["1","2","3","4","5","6"].includes(e.key))setTab(e.key);
  else if(e.key==="r")refresh();
});

const evBox=$("events"),ssePill=$("sse-pill");
const es=new EventSource("/api/events");
es.onopen=()=>{ssePill.textContent="LIVE SSE";ssePill.className="pill ok";};
es.onerror=()=>{ssePill.textContent="RECONNECTING";ssePill.className="pill warn";};
es.onmessage=e=>{
  let txt=e.data;
  try{
    const obj=JSON.parse(e.data);
    txt="["+(obj.kind||"event")+"] "+(obj.message||"")+" ("+(obj.timestamp_unix||"")+")";
    if(["steer","status","scope_sync","cycle"].includes(obj.kind)){
      if(!refreshTimer){refreshTimer=setTimeout(()=>{refreshTimer=null;refresh();},350);}
    }
  }catch(_){}
  const line=el("div","ev-line",txt);
  evBox.prepend(line);
  if(evBox.children.length>80)evBox.lastChild.remove();
};
refresh();
setInterval(refresh,5000);
</script>
</body>
</html>"#;

/// Shared state for Axum handlers.
#[derive(Clone)]
struct UiAppState {
    daemon: Arc<DaemonState>,
    csrf_token: Arc<Zeroizing<String>>,
    read_only: bool,
    bound_addr: SocketAddr,
    sse_semaphore: Arc<Semaphore>,
    cancel: CancellationToken,
}

/// Symlink-safe RAII cleanup guard for `<data_dir>/ui-session.csrf`.
struct SessionCsrfFileGuard {
    path: PathBuf,
    expected_token: Zeroizing<String>,
    cleaned: AtomicBool,
}

impl SessionCsrfFileGuard {
    fn new(path: PathBuf, expected_token: Zeroizing<String>) -> Self {
        Self {
            path,
            expected_token,
            cleaned: AtomicBool::new(false),
        }
    }

    fn cleanup(&self) {
        if self.cleaned.swap(true, Ordering::SeqCst) {
            return;
        }
        let Ok(contents) = crate::config::read_regular_file_utf8_bounded(
            &self.path,
            256,
            "ui-session.csrf",
        ) else {
            return;
        };
        let contents = Zeroizing::new(contents);
        let a = contents.trim().as_bytes();
        let b = self.expected_token.as_bytes();
        if a.len() == b.len() && bool::from(a.ct_eq(b)) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl Drop for SessionCsrfFileGuard {
    fn drop(&mut self) {
        self.cleanup();
    }
}

struct CsrfHandleCleanupGuard(Arc<SessionCsrfFileGuard>);

impl Drop for CsrfHandleCleanupGuard {
    fn drop(&mut self) {
        self.0.cleanup();
    }
}

/// Running handle to the embedded loopback telemetry dashboard.
pub struct UiServerHandle {
    addr: SocketAddr,
    csrf_token: Zeroizing<String>,
    cancel: CancellationToken,
    join: tokio::task::JoinHandle<()>,
    _csrf_file_guard: Option<CsrfHandleCleanupGuard>,
}

impl UiServerHandle {
    /// Returns the bound loopback socket address.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the per-session 256-bit CSRF token (needed by local API clients/tests).
    #[must_use]
    pub fn csrf_token(&self) -> &str {
        self.csrf_token.as_str()
    }

    /// Gracefully shuts down the HTTP/SSE server and cleans up `ui-session.csrf`.
    pub async fn shutdown(self) {
        self.cancel.cancel();
        let _ = self.join.await;
    }
}

/// Parses and strictly validates that `bind_addr` is a loopback IP address (`127.0.0.1` or `[::1]`).
///
/// # Errors
/// Returns an error if `bind_addr` is malformed or non-loopback.
pub fn parse_loopback_bind(bind_addr: &str) -> Result<SocketAddr> {
    let sock: SocketAddr = bind_addr
        .parse()
        .with_context(|| format!("invalid UI bind address `{bind_addr}`"))?;
    if !sock.ip().is_loopback() {
        bail!(
            "refusing to bind LODESTONE UI to non-loopback address `{sock}` (only 127.0.0.1 or [::1] permitted)"
        );
    }
    Ok(sock)
}

fn random_hex(num_bytes: usize) -> String {
    let mut buf = Zeroizing::new(vec![0_u8; num_bytes]);
    OsRng.fill_bytes(&mut buf);
    hex::encode(buf.as_slice())
}

fn write_session_csrf_atomic(path: &Path, token: &str) -> Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            bail!(
                "refusing to overwrite non-regular file or symlink `{}` as UI session CSRF file",
                path.display()
            );
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let tmp_name = format!(".ui-session.{}.tmp", uuid::Uuid::new_v4().as_simple());
    let tmp_path = parent.join(tmp_name);

    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| {
                format!(
                    "failed to create 0600 temp UI session CSRF file `{}`",
                    tmp_path.display()
                )
            })?;
        file.write_all(token.as_bytes())?;
        file.sync_all()?;
    }
    #[cfg(not(unix))]
    {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(token.as_bytes())?;
        file.sync_all()?;
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err).with_context(|| {
            format!(
                "failed to atomically rename `{}` to `{}`",
                tmp_path.display(),
                path.display()
            )
        });
    }
    Ok(())
}

fn apply_security_headers(headers: &mut HeaderMap, csp_nonce: Option<&str>) {
    let csp = match csp_nonce {
        Some(nonce) => format!(
            "default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        ),
        None => "default-src 'none'; frame-ancestors 'none'; base-uri 'none'".to_owned(),
    };
    if let Ok(v) = HeaderValue::from_str(&csp) {
        headers.insert(header::CONTENT_SECURITY_POLICY, v);
    }
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
}

fn apply_default_security_headers_if_missing(headers: &mut HeaderMap) {
    if !headers.contains_key(header::CONTENT_SECURITY_POLICY) {
        headers.insert(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static("default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
        );
    }
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
}

fn verify_csrf_constant_time(headers: &HeaderMap, expected: &str) -> bool {
    let mut all = headers.get_all(CSRF_HEADER_NAME).iter();
    let Some(first) = all.next() else {
        return false;
    };
    if all.next().is_some() {
        return false;
    }
    let Ok(raw) = first.to_str() else {
        return false;
    };
    let a = raw.trim().as_bytes();
    let b = expected.as_bytes();
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

const fn is_matching_bound_port(parsed_port: Option<u16>, bound_port: u16) -> bool {
    if bound_port == 0 {
        return true;
    }
    if bound_port == 80 {
        matches!(parsed_port, None | Some(80))
    } else {
        matches!(parsed_port, Some(p) if p == bound_port)
    }
}

fn is_allowed_loopback_origin_for_bind(raw_origin: &str, bound_addr: SocketAddr) -> bool {
    let trimmed = raw_origin.trim();
    // Enforce strict `http://` loopback scheme ONLY (embedded UI never serves TLS; #273 #22).
    let Some(rest) = trimmed
        .as_bytes()
        .get(..7)
        .filter(|b| b.eq_ignore_ascii_case(b"http://"))
        .and_then(|_| trimmed.get(7..))
    else {
        return false;
    };
    let Some((_, port_opt)) = parse_allowed_loopback_host_for_ip(rest, Some(bound_addr.ip())) else {
        return false;
    };
    is_matching_bound_port(port_opt, bound_addr.port())
}

#[cfg(test)]
fn is_allowed_loopback_origin(raw_origin: &str, bound_port: u16) -> bool {
    is_allowed_loopback_origin_for_bind(
        raw_origin,
        SocketAddr::from((Ipv4Addr::LOCALHOST, bound_port)),
    )
}

fn verify_mutation_headers(
    headers: &HeaderMap,
    expected_csrf: &str,
    bound_addr: SocketAddr,
) -> Result<(), &'static str> {
    if !verify_csrf_constant_time(headers, expected_csrf) {
        return Err("invalid, missing, or duplicate X-Lodestone-Csrf header");
    }
    let mut origins = headers.get_all(header::ORIGIN).iter();
    if let Some(first_origin) = origins.next() {
        if origins.next().is_some() {
            return Err("duplicate Origin header rejected");
        }
        let Ok(origin_str) = first_origin.to_str() else {
            return Err("invalid Origin header encoding");
        };
        if !is_allowed_loopback_origin_for_bind(origin_str, bound_addr) {
            return Err("cross-origin or wrong-port Origin header rejected");
        }
    }
    let mut fetch_sites = headers.get_all("sec-fetch-site").iter();
    if let Some(first_site) = fetch_sites.next() {
        if fetch_sites.next().is_some() {
            return Err("duplicate Sec-Fetch-Site header rejected");
        }
        let Ok(site_str) = first_site.to_str() else {
            return Err("invalid Sec-Fetch-Site header encoding");
        };
        let s = site_str.trim();
        if !s.eq_ignore_ascii_case("same-origin") && !s.eq_ignore_ascii_case("none") {
            return Err("cross-site Sec-Fetch-Site header rejected");
        }
    }
    Ok(())
}

fn json_with_headers<T: Serialize>(status: StatusCode, payload: &T) -> Response {
    let mut resp = (status, Json(payload)).into_response();
    apply_security_headers(resp.headers_mut(), None);
    resp
}

fn scrubbed_error_json(status: StatusCode, msg: &str) -> Response {
    let safe = SecretRedactor::new().scrub(msg);
    json_with_headers(status, &serde_json::json!({"error": safe}))
}

/// Parses an HTTP `Host` / `Origin` authority strictly into `(host, optional_nonzero_port)` if and
/// only if it names a canonical loopback host (`127.0.0.1`, `[::1]`, case-insensitive `localhost`
/// without trailing dot, or the exact bound loopback IP `bound_ip`, e.g. `127.0.0.2`).
/// Rejects all control/whitespace/authority-injection characters (`@`, `/`, `\`, `?`, `#`).
fn parse_allowed_loopback_host_for_ip(
    raw: &str,
    bound_ip: Option<IpAddr>,
) -> Option<(&str, Option<u16>)> {
    if raw.bytes().any(|b| b.is_ascii_control()) {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| {
            b.is_ascii_control()
                || b.is_ascii_whitespace()
                || matches!(b, b'@' | b'/' | b'\\' | b'?' | b'#')
        })
    {
        return None;
    }

    if let Some(after_open) = trimmed.strip_prefix('[') {
        let (inner, rest) = after_open.split_once(']')?;
        let v6 = inner.parse::<Ipv6Addr>().ok()?;
        if !v6.is_loopback() || inner != "::1" {
            return None;
        }
        let host_bracketed = trimmed.get(..inner.len() + 2)?;
        return match rest {
            "" => Some((host_bracketed, None)),
            port_part => port_part
                .strip_prefix(':')
                .and_then(parse_valid_nonzero_port)
                .map(|p| (host_bracketed, Some(p))),
        };
    }

    let (host, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    let matches_bound_v4 = matches!(bound_ip, Some(IpAddr::V4(v4)) if v4.is_loopback()
        && host.parse::<Ipv4Addr>().ok() == Some(v4)
        && host == v4.to_string());
    let host_ok = host == "127.0.0.1"
        || host.eq_ignore_ascii_case("localhost")
        || matches_bound_v4;
    if !host_ok {
        return None;
    }
    match port_opt {
        None => Some((host, None)),
        Some(p) => parse_valid_nonzero_port(p).map(|port| (host, Some(port))),
    }
}

fn parse_allowed_loopback_host(raw: &str) -> Option<(&str, Option<u16>)> {
    parse_allowed_loopback_host_for_ip(raw, None)
}

/// Validates that an HTTP `Host` header strictly names a loopback host (`127.0.0.1`,
/// `[::1]`, or `localhost`, with an optional valid TCP port) to prevent DNS-rebinding attacks.
#[must_use]
pub fn is_allowed_loopback_host_header(raw: &str) -> bool {
    parse_allowed_loopback_host(raw).is_some()
}

#[cfg(test)]
fn is_allowed_loopback_host_for_bind(raw: &str, bound_addr: SocketAddr) -> bool {
    let Some((_, port_opt)) = parse_allowed_loopback_host_for_ip(raw, Some(bound_addr.ip())) else {
        return false;
    };
    is_matching_bound_port(port_opt, bound_addr.port())
}

fn parse_valid_nonzero_port(raw: &str) -> Option<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<u16>().ok().filter(|&p| p >= 1)
}

async fn host_guard_middleware(State(ui): State<UiAppState>, req: Request, next: Next) -> Response {
    let mut host_headers = req.headers().get_all(header::HOST).iter();
    let Some(first) = host_headers.next() else {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "missing Host header"}),
        );
    };
    if host_headers.next().is_some() {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "duplicate Host headers rejected"}),
        );
    }
    let Ok(host_str) = first.to_str() else {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "invalid Host header encoding"}),
        );
    };
    let Some((_, port_opt)) =
        parse_allowed_loopback_host_for_ip(host_str, Some(ui.bound_addr.ip()))
    else {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({
                "error": "Host header rejected (DNS-rebinding protection; loopback only)"
            }),
        );
    };
    if !is_matching_bound_port(port_opt, ui.bound_addr.port()) {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({
                "error": "Host header port mismatch rejected"
            }),
        );
    }
    let mut resp = next.run(req).await;
    apply_default_security_headers_if_missing(resp.headers_mut());
    resp
}

#[derive(Debug, Default, Deserialize)]
struct AlertsQuery {
    #[serde(default)]
    severity: Option<String>,
    #[serde(default)]
    program_id: Option<String>,
}

fn parse_alert_severity_filter(raw: &str) -> Result<AlertSeverity, &'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "critical" | "crit" => Ok(AlertSeverity::Critical),
        "warn" | "warning" => Ok(AlertSeverity::Warn),
        "info" => Ok(AlertSeverity::Info),
        _ => Err("invalid severity filter (expected critical, warn, or info)"),
    }
}

#[derive(Debug, Deserialize)]
struct SteerEnvelope {
    #[serde(default)]
    actor: Option<String>,
    action: SteeringAction,
    #[serde(default)]
    reason: Option<String>,
}

fn parse_steer_command(body: &[u8]) -> Result<SteeringCommand, String> {
    let val: serde_json::Value =
        serde_json::from_slice(body).map_err(|err| format!("invalid JSON payload: {err}"))?;
    let Some(obj) = val.as_object() else {
        return Err("steering payload must be a JSON object".to_owned());
    };
    match obj.get("action") {
        Some(serde_json::Value::Object(_)) => {
            let env: SteerEnvelope = serde_json::from_value(val)
                .map_err(|err| format!("invalid SteeringCommand payload: {err}"))?;
            let actor = env
                .actor
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("web-ui")
                .to_owned();
            Ok(SteeringCommand {
                actor,
                action: env.action,
                reason: env.reason,
            })
        }
        Some(serde_json::Value::String(_)) => {
            let actor = obj
                .get("actor")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("web-ui")
                .to_owned();
            let reason = obj
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let action: SteeringAction = serde_json::from_value(val)
                .map_err(|err| format!("invalid SteeringAction payload: {err}"))?;
            Ok(SteeringCommand {
                actor,
                action,
                reason,
            })
        }
        _ => Err("steering payload must contain an `action` field".to_owned()),
    }
}

async fn handle_index(State(ui): State<UiAppState>) -> Response {
    let nonce = random_hex(16);
    let embedded_csrf = if ui.read_only {
        ""
    } else {
        ui.csrf_token.as_str()
    };
    let body = DASHBOARD_HTML_TEMPLATE
        .replace("__LODESTONE_CSP_NONCE__", &nonce)
        .replace("__LODESTONE_CSRF_TOKEN__", embedded_csrf);
    let mut resp = Html(body).into_response();
    apply_security_headers(resp.headers_mut(), Some(&nonce));
    resp
}

async fn handle_status(State(ui): State<UiAppState>) -> Response {
    let wd = ui.daemon.watchdog.evaluate_once(None).await;
    let chaos =
        ui.daemon.chaos_status_summary().await.unwrap_or_else(
            |_| serde_json::json!({"tracked_programs": 0, "total_tracked_hashes": 0}),
        );
    let program_count = ui
        .daemon
        .store
        .list_programs()
        .await
        .map(|p| p.len())
        .unwrap_or(0);
    let payload = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "profile": pod_profile_slug(ui.daemon.config.profile),
        "shard_index": ui.daemon.config.shard.index,
        "shard_total": ui.daemon.config.shard.total,
        "paused": ui.daemon.is_paused(),
        "read_only": ui.read_only,
        "tarpit_blocks": ui.daemon.tarpit_blocks.load(std::sync::atomic::Ordering::Relaxed),
        "program_count": program_count,
        "watchdog": wd,
        "chaos": chaos,
        "zero_auto_submission_enforced": true,
    });
    json_with_headers(StatusCode::OK, &payload)
}

async fn handle_scorecard(State(ui): State<UiAppState>) -> Response {
    let metrics = ui.daemon.scorecard();
    let train_steps = ui.daemon.router.world_model().read().train_steps();
    let payload = serde_json::json!({
        "metrics": metrics,
        "lejepa_train_steps": train_steps,
    });
    json_with_headers(StatusCode::OK, &payload)
}

async fn handle_rankings(State(ui): State<UiAppState>) -> Response {
    let rankings = ui.daemon.rank_targets(50).await.unwrap_or_default();
    let payload = serde_json::json!({ "rankings": rankings });
    json_with_headers(StatusCode::OK, &payload)
}

async fn handle_hypotheses(State(ui): State<UiAppState>) -> Response {
    let hypotheses = ui
        .daemon
        .list_all_hypotheses(None, 100)
        .await
        .unwrap_or_default();
    let chains = ui.daemon.synthesize_chains(None).await.unwrap_or_default();
    let payload = serde_json::json!({
        "hypotheses": hypotheses,
        "chains": chains,
    });
    json_with_headers(StatusCode::OK, &payload)
}

async fn handle_findings(State(ui): State<UiAppState>) -> Response {
    let findings = ui
        .daemon
        .list_redacted_findings(None, None, 100)
        .await
        .unwrap_or_default();
    let payload = serde_json::json!({
        "findings": findings,
        "zero_auto_submission_enforced": true,
    });
    json_with_headers(StatusCode::OK, &payload)
}

async fn handle_control_plane(State(ui): State<UiAppState>) -> Response {
    match ui.daemon.control_plane_snapshot(ui.read_only).await {
        Ok(snapshot) => json_with_headers(StatusCode::OK, &snapshot),
        Err(err) => scrubbed_error_json(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string()),
    }
}

async fn handle_frontiers(State(ui): State<UiAppState>) -> Response {
    match ui.daemon.frontiers_snapshot().await {
        Ok(frontiers) => json_with_headers(StatusCode::OK, &frontiers),
        Err(err) => scrubbed_error_json(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string()),
    }
}

async fn handle_alerts(
    State(ui): State<UiAppState>,
    query: Result<Query<AlertsQuery>, QueryRejection>,
) -> Response {
    let params = match query {
        Ok(Query(q)) => q,
        Err(err) => {
            return scrubbed_error_json(
                StatusCode::BAD_REQUEST,
                &format!("invalid alerts query: {err}"),
            );
        }
    };
    let severity_filter = match params
        .severity
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match parse_alert_severity_filter(raw) {
            Ok(sev) => Some(sev),
            Err(msg) => {
                return json_with_headers(
                    StatusCode::BAD_REQUEST,
                    &serde_json::json!({"error": msg}),
                );
            }
        },
        None => None,
    };
    let program_filter = params
        .program_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut alerts = match ui.daemon.alerts_snapshot().await {
        Ok(items) => items,
        Err(err) => {
            return scrubbed_error_json(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string());
        }
    };
    if let Some(sev) = severity_filter {
        alerts.retain(|a| a.severity == sev);
    }
    if let Some(pid) = program_filter {
        alerts.retain(|a| a.program_id.as_deref() == Some(pid));
    }
    let alert_counts = AlertCounts::from_alerts(&alerts);
    json_with_headers(
        StatusCode::OK,
        &serde_json::json!({
            "alerts": alerts,
            "alert_counts": alert_counts,
        }),
    )
}

async fn handle_sse(State(ui): State<UiAppState>) -> Response {
    let Ok(permit) = ui.sse_semaphore.clone().try_acquire_owned() else {
        return json_with_headers(
            StatusCode::SERVICE_UNAVAILABLE,
            &serde_json::json!({"error": "SSE subscriber limit reached"}),
        );
    };
    let rx = ui.daemon.event_tx.subscribe();
    let cancel = ui.cancel.clone();
    let stream = stream::unfold(
        (rx, cancel, permit),
        |(mut rx, cancel, permit)| async move {
            loop {
                tokio::select! {
                    () = cancel.cancelled() => return None,
                    msg = rx.recv() => match msg {
                        Ok(ev) => {
                            let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                            // Emit unnamed SSE `message` events (carrying `ev.kind` inside JSON `data`)
                            // so `EventSource.onmessage` reliably delivers every telemetry event.
                            let sse_event = Event::default().data(data);
                            return Some((Ok::<Event, Infallible>(sse_event), (rx, cancel, permit)));
                        }
                        Err(RecvError::Lagged(_)) => continue,
                        Err(RecvError::Closed) => return None,
                    }
                }
            }
        },
    );
    let mut resp = Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
        .into_response();
    apply_security_headers(resp.headers_mut(), None);
    resp
}

async fn handle_pause(State(ui): State<UiAppState>, headers: HeaderMap) -> Response {
    if ui.read_only {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "UI running in --read-only mode"}),
        );
    }
    if let Err(reason) = verify_mutation_headers(&headers, ui.csrf_token.as_str(), ui.bound_addr) {
        return json_with_headers(StatusCode::FORBIDDEN, &serde_json::json!({"error": reason}));
    }
    ui.daemon.pause();
    json_with_headers(StatusCode::OK, &serde_json::json!({"paused": true}))
}

async fn handle_resume(State(ui): State<UiAppState>, headers: HeaderMap) -> Response {
    if ui.read_only {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "UI running in --read-only mode"}),
        );
    }
    if let Err(reason) = verify_mutation_headers(&headers, ui.csrf_token.as_str(), ui.bound_addr) {
        return json_with_headers(StatusCode::FORBIDDEN, &serde_json::json!({"error": reason}));
    }
    ui.daemon.resume();
    json_with_headers(StatusCode::OK, &serde_json::json!({"paused": false}))
}

const fn default_offline_only() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct SyncTriggerRequest {
    #[serde(default = "default_offline_only")]
    offline_only: bool,
}

async fn handle_sync_trigger(
    State(ui): State<UiAppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if ui.read_only {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "UI running in --read-only mode"}),
        );
    }
    if let Err(reason) = verify_mutation_headers(&headers, ui.csrf_token.as_str(), ui.bound_addr) {
        return json_with_headers(StatusCode::FORBIDDEN, &serde_json::json!({"error": reason}));
    }
    let offline_only = if body.iter().all(u8::is_ascii_whitespace) {
        true
    } else {
        match serde_json::from_slice::<SyncTriggerRequest>(&body) {
            Ok(req) => req.offline_only,
            Err(err) => {
                return scrubbed_error_json(
                    StatusCode::BAD_REQUEST,
                    &format!("invalid sync trigger payload: {err}"),
                );
            }
        }
    };
    match ui.daemon.sync_scopes(offline_only).await {
        Ok(summary) => json_with_headers(StatusCode::OK, &summary),
        Err(err) => scrubbed_error_json(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string()),
    }
}

async fn handle_steer(State(ui): State<UiAppState>, headers: HeaderMap, body: Bytes) -> Response {
    if ui.read_only {
        return json_with_headers(
            StatusCode::FORBIDDEN,
            &serde_json::json!({"error": "UI running in --read-only mode"}),
        );
    }
    if let Err(reason) = verify_mutation_headers(&headers, ui.csrf_token.as_str(), ui.bound_addr) {
        return json_with_headers(StatusCode::FORBIDDEN, &serde_json::json!({"error": reason}));
    }
    let cmd = match parse_steer_command(&body) {
        Ok(cmd) => cmd,
        Err(msg) => {
            return scrubbed_error_json(StatusCode::BAD_REQUEST, &msg);
        }
    };
    match ui.daemon.apply_steering(cmd).await {
        Ok(outcome) if outcome.accepted => json_with_headers(StatusCode::OK, &outcome),
        Ok(outcome) => json_with_headers(StatusCode::UNPROCESSABLE_ENTITY, &outcome),
        Err(err) => scrubbed_error_json(StatusCode::BAD_REQUEST, &err.to_string()),
    }
}

/// Starts the embedded loopback-only Axum + SSE local telemetry dashboard.
///
/// When `read_only` is `false`, writes the 256-bit per-session CSRF token atomically with Unix
/// `0o600` permissions to `<data_dir>/ui-session.csrf` (refusing symlinks fail-closed) and cleans
/// it up automatically when the server shuts down or [`UiServerHandle`] is dropped.
///
/// # Errors
/// Returns an error if `bind_addr` is non-loopback, cannot be bound, or writing `ui-session.csrf`
/// fails (for example, if `<data_dir>/ui-session.csrf` is a symlink).
pub async fn start_ui_server(
    daemon: Arc<DaemonState>,
    bind_addr: &str,
    read_only: bool,
    cancel: CancellationToken,
) -> Result<UiServerHandle> {
    let sock = parse_loopback_bind(bind_addr)?;
    let listener = TcpListener::bind(sock)
        .await
        .with_context(|| format!("failed to bind UI listener on {sock}"))?;
    let local_addr = listener.local_addr()?;

    let csrf_token = Zeroizing::new(random_hex(32));
    let csrf_guard_arc = if read_only {
        None
    } else {
        let csrf_path = daemon.config.data_dir.join(UI_SESSION_CSRF_FILENAME);
        write_session_csrf_atomic(&csrf_path, csrf_token.as_str())?;
        Some(Arc::new(SessionCsrfFileGuard::new(
            csrf_path,
            csrf_token.clone(),
        )))
    };

    let app_state = UiAppState {
        daemon,
        csrf_token: Arc::new(csrf_token.clone()),
        read_only,
        bound_addr: local_addr,
        sse_semaphore: Arc::new(Semaphore::new(MAX_SSE_CONNECTIONS)),
        cancel: cancel.clone(),
    };

    let router = Router::new()
        .route("/", get(handle_index))
        .route("/api/status", get(handle_status))
        .route("/api/scorecard", get(handle_scorecard))
        .route("/api/rankings", get(handle_rankings))
        .route("/api/hypotheses", get(handle_hypotheses))
        .route("/api/findings", get(handle_findings))
        .route("/api/control-plane", get(handle_control_plane))
        .route("/api/frontiers", get(handle_frontiers))
        .route("/api/alerts", get(handle_alerts))
        .route("/api/events", get(handle_sse))
        .route("/api/pause", post(handle_pause))
        .route("/api/resume", post(handle_resume))
        .route(
            "/api/sync/trigger",
            post(handle_sync_trigger).layer(DefaultBodyLimit::max(MAX_STEER_BODY_BYTES)),
        )
        .route(
            "/api/steer",
            post(handle_steer).layer(DefaultBodyLimit::max(MAX_STEER_BODY_BYTES)),
        )
        .layer(middleware::from_fn_with_state(
            app_state.clone(),
            host_guard_middleware,
        ))
        .with_state(app_state);

    let shutdown_tok = cancel.clone();
    let task_csrf_guard = csrf_guard_arc.clone();
    let join = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                shutdown_tok.cancelled().await;
            })
            .await;
        if let Some(guard) = task_csrf_guard {
            guard.cleanup();
        }
    });

    Ok(UiServerHandle {
        addr: local_addr,
        csrf_token,
        cancel,
        join,
        _csrf_file_guard: csrf_guard_arc.map(CsrfHandleCleanupGuard),
    })
}

#[cfg(test)]
mod tests {
    use lodestone_core::{
        build_feed_http_client, now_unix_secs, AssetKind, Finding, FindingSeverity, FindingStatus,
        PayoutTable, Platform, PodProfile, ProgramPolicy, ProgramRecord, SafeHarborTier, ScopeRule,
        Stage, WorkUnit, WorkUnitStatus,
    };
    use lodestone_scope::{compute_rule_id, finalize_program_record};
    use tempfile::tempdir;

    use super::*;
    use crate::config::LodestoneConfig;
    use crate::control_plane::{
        ControlPlaneSnapshot, ProgramFocusMode, SteeringOutcome, STEERING_STATE_FILENAME,
    };

    fn sample_program(id: &str, domain: &str) -> ProgramRecord {
        let inc_kind = AssetKind::WildcardDomain {
            base_domain: domain.into(),
            include_apex: true,
        };
        let exc_kind = AssetKind::ApexDomain {
            domain: format!("payments.{domain}"),
        };
        let mut raw = ProgramRecord {
            program_id: id.into(),
            platform: Platform::HackerOne,
            name: "Acme Security".into(),
            url: "https://hackerone.com/acme".into(),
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
                medium: Some((2_000, 5_000)),
                high: Some((7_500, 15_000)),
                critical: Some((20_000, 50_000)),
            },
            includes: vec![ScopeRule {
                rule_id: compute_rule_id(&inc_kind, &format!("*.{domain}"), false),
                raw_identifier: format!("*.{domain}"),
                kind: inc_kind,
                canonical: format!("*.{domain}"),
                is_exclusion: false,
                eligible_for_bounty: true,
                eligible_for_submission: true,
                max_severity: None,
                instruction: None,
            }],
            excludes: vec![ScopeRule {
                rule_id: compute_rule_id(&exc_kind, &format!("payments.{domain}"), true),
                raw_identifier: format!("payments.{domain}"),
                kind: exc_kind,
                canonical: format!("payments.{domain}"),
                is_exclusion: true,
                eligible_for_bounty: false,
                eligible_for_submission: false,
                max_severity: None,
                instruction: None,
            }],
            scope_blake3: String::new(),
            policy_blake3: String::new(),
            fetched_at_unix: now_unix_secs(),
        };
        finalize_program_record(&mut raw).expect("finalize");
        raw
    }

    #[test]
    fn ui_bind_rejects_non_loopback_addresses() {
        assert!(parse_loopback_bind("0.0.0.0:8420").is_err());
        assert!(parse_loopback_bind("192.168.1.10:8420").is_err());
        assert!(parse_loopback_bind("127.0.0.1:0").is_ok());
        assert!(parse_loopback_bind("[::1]:8420").is_ok());
        // Multibyte UTF-8 Origin headers must never panic on char boundaries.
        assert!(!is_allowed_loopback_origin("€€€", 8420));
        assert!(!is_allowed_loopback_origin("cafééé.example", 8420));
        assert!(is_allowed_loopback_origin("HTTP://127.0.0.1:8420", 8420));
        assert!(is_allowed_loopback_origin("http://[::1]:8420", 8420));
        // #273 #22: reject https:// Origin and wrong-port loopback Origins fail-closed.
        assert!(!is_allowed_loopback_origin("https://[::1]:8420", 8420));
        assert!(!is_allowed_loopback_origin("https://127.0.0.1:8420", 8420));
        assert!(!is_allowed_loopback_origin("http://127.0.0.1:3000", 8420));
        assert!(!is_allowed_loopback_origin("http://localhost:9999", 8420));
    }

    #[test]
    fn ui_html_template_under_budget_and_strictly_xss_safe() {
        assert!(
            DASHBOARD_HTML_TEMPLATE.len() < 60_000,
            "HTML template must stay under 60 KB (got {} bytes)",
            DASHBOARD_HTML_TEMPLATE.len()
        );
        for forbidden in [
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "Function(",
            "http://",
            "https://",
            "style=\"",
        ] {
            assert!(
                !DASHBOARD_HTML_TEMPLATE.contains(forbidden),
                "HTML template must NOT contain forbidden pattern `{forbidden}`"
            );
        }
        assert!(DASHBOARD_HTML_TEMPLATE.contains("CRC Threshold"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("<style nonce=\"__LODESTONE_CSP_NONCE__\">"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("<script nonce=\"__LODESTONE_CSP_NONCE__\">"));
        for tab in [
            "1 Overview &amp; Alerts",
            "2 Programs &amp; Steering",
            "3 EV / Rarity / VoS",
            "4 Auth Lanes &amp; Accounts",
            "5 Hypotheses &amp; Findings",
            "6 Gatekeeper &amp; Health",
        ] {
            assert!(
                DASHBOARD_HTML_TEMPLATE.contains(tab),
                "missing expected tab `{tab}`"
            );
        }
        for sota_marker in [
            "id=\"sota-kpi\"",
            "id=\"race-body\"",
            "id=\"eig-body\"",
            "id=\"pol-roi-body\"",
            "id=\"pol-anom-body\"",
            "id=\"drift-body\"",
            "id=\"blast-body\"",
            "id=\"shapley-body\"",
            "id=\"fdr-kv\"",
            "id=\"stress-body\"",
            "renderFrontiers(snap)",
        ] {
            assert!(
                DASHBOARD_HTML_TEMPLATE.contains(sota_marker),
                "missing expected SOTA frontier UI marker `{sota_marker}`"
            );
        }
    }

    #[tokio::test]
    async fn ui_enforces_csrf_csp_nonce_headers_read_only_and_sse() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let cancel = CancellationToken::new();
        let handle = start_ui_server(daemon.clone(), "127.0.0.1:0", false, cancel)
            .await
            .expect("start ui");
        let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(30),
            "lodestone-ui-test/0.1",
            true,
        )
        .expect("client");

        // 1. Two GET / responses carry distinct per-response CSPRNG CSP nonces + nosniff + DENY.
        let r1 = client
            .get(&format!("{base}/"))
            .unwrap()
            .send()
            .await
            .unwrap();
        let csp1 = r1
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert_eq!(
            r1.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );
        assert_eq!(r1.headers().get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
        assert!(csp1.contains("default-src 'none'"));
        assert!(csp1.contains("style-src 'nonce-"));
        assert!(csp1.contains("script-src 'nonce-"));
        assert!(csp1.contains("connect-src 'self'"));
        let html1 = r1.text().await.unwrap();
        assert!(html1.len() < 60 * 1024);

        let r2 = client
            .get(&format!("{base}/"))
            .unwrap()
            .send()
            .await
            .unwrap();
        let csp2 = r2
            .headers()
            .get(header::CONTENT_SECURITY_POLICY)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert_ne!(csp1, csp2, "CSP nonce must rotate on every response");

        // 2. POST /api/pause without CSRF rejected with 403; wrong CSRF rejected with 403.
        let no_csrf = client
            .request(reqwest::Method::POST, &format!("{base}/api/pause"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(no_csrf.status(), StatusCode::FORBIDDEN);

        let bad_csrf = client
            .request(reqwest::Method::POST, &format!("{base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, "wrong-token")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_csrf.status(), StatusCode::FORBIDDEN);

        // 2b. DNS-rebinding Host header rejected with 403 on BOTH GET / and POST /api/pause
        // (even when carrying the valid per-session CSRF token!).
        let rebind_get = client
            .get(&format!("{base}/"))
            .unwrap()
            .header(header::HOST, "evil.example:8420")
            .send()
            .await
            .unwrap();
        assert_eq!(rebind_get.status(), StatusCode::FORBIDDEN);

        let rebind_post = client
            .request(reqwest::Method::POST, &format!("{base}/api/pause"))
            .unwrap()
            .header(header::HOST, "evil.example:8420")
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .send()
            .await
            .unwrap();
        assert_eq!(rebind_post.status(), StatusCode::FORBIDDEN);
        assert!(!daemon.is_paused());

        // 3. Valid CSRF pauses & resumes cleanly.
        let ok_pause = client
            .request(reqwest::Method::POST, &format!("{base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .send()
            .await
            .unwrap();
        assert_eq!(ok_pause.status(), StatusCode::OK);
        assert!(daemon.is_paused());

        let ok_resume = client
            .request(reqwest::Method::POST, &format!("{base}/api/resume"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .send()
            .await
            .unwrap();
        assert_eq!(ok_resume.status(), StatusCode::OK);
        assert!(!daemon.is_paused());

        // 4. SSE endpoint streams live events cleanly.
        let mut sse_resp = client
            .get(&format!("{base}/api/events"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        daemon.publish_event("status", "hello-sse", serde_json::json!({"ok": true}));
        let chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .expect("sse chunk timeout")
            .expect("sse chunk ok")
            .expect("some bytes");
        let text = String::from_utf8_lossy(&chunk);
        assert!(text.contains("hello-sse"));
        drop(sse_resp);

        handle.shutdown().await;

        // 5. Read-only mode blocks mutations even with valid CSRF.
        let ro_handle = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            true,
            CancellationToken::new(),
        )
        .await
        .expect("ro ui");
        let ro_url = format!(
            "http://127.0.0.1:{}/api/pause",
            ro_handle.local_addr().port()
        );
        let ro_resp = client
            .request(reqwest::Method::POST, &ro_url)
            .unwrap()
            .header(CSRF_HEADER_NAME, ro_handle.csrf_token())
            .send()
            .await
            .unwrap();
        assert_eq!(ro_resp.status(), StatusCode::FORBIDDEN);

        ro_handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_control_plane_and_alerts_endpoints_support_filters() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("hackerone:acme", "acme.example");
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        let now = now_unix_secs();
        // Seed a PendingHumanReview finding (Critical alert) + dead-letter work unit (Warn alert).
        daemon
            .store
            .insert_finding_dedupe(Finding {
                finding_key: "fk_ui_test_1".into(),
                program_id: "hackerone:acme".into(),
                platform: Platform::HackerOne,
                target_url: format!(
                    "https://api.acme.example/v1/me?k={}",
                    ["AKIA", "IOSFODNN7EXAMPLE"].concat()
                ),
                rule_id: "authz-check".into(),
                matcher_name: "m1".into(),
                title: "Authz drift".into(),
                severity: FindingSeverity::High,
                status: FindingStatus::PendingHumanReview,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(8.2),
                redacted_evidence: "clean".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: now,
                last_seen_unix: now,
            })
            .await
            .expect("insert finding");

        daemon
            .store
            .enqueue_work_unit(WorkUnit {
                work_id: "wk_ui_dl_1".into(),
                program_id: "hackerone:acme".into(),
                asset_id: "app.acme.example".into(),
                stage: Stage::TargetedDetection,
                priority_score: 4.0,
                status: WorkUnitStatus::Queued,
                attempt_count: 0,
                max_attempts: 1,
                leased_by: None,
                lease_expires_at: None,
                resume_at_unix: None,
                checkpoint_json: None,
                created_at_unix: now - 10,
                updated_at_unix: now - 10,
            })
            .await
            .expect("enqueue");
        let _ = daemon
            .store
            .lease_next_work_unit_at("w1", 60, now - 5)
            .await
            .expect("lease");
        let _ = daemon
            .store
            .fail_work_unit("wk_ui_dl_1", false, None, None)
            .await
            .expect("fail permanent");

        let handle = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            false,
            CancellationToken::new(),
        )
        .await
        .expect("start ui");
        let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(30),
            "lodestone-ui-cp-test/0.1",
            true,
        )
        .expect("client");

        // 1. GET /api/control-plane
        let cp_resp = client
            .get(&format!("{base}/api/control-plane"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(cp_resp.status(), StatusCode::OK);
        assert_eq!(
            cp_resp
                .headers()
                .get(header::X_CONTENT_TYPE_OPTIONS)
                .unwrap(),
            "nosniff"
        );
        let snap: ControlPlaneSnapshot = cp_resp.json().await.expect("decode snapshot");
        assert!(snap.meta.zero_auto_submission_enforced);
        assert!(!snap.meta.read_only);
        assert_eq!(snap.programs.len(), 1);
        assert_eq!(snap.programs[0].program_id, "hackerone:acme");
        assert!(snap.alert_counts.critical >= 1);
        assert!(snap.gatekeeper_and_health.gatekeeper.receipt_chain_valid);
        assert!(
            snap.findings_review
                .findings
                .iter()
                .all(|f| !f.target_url.contains(&["AKIA", "IOSFODNN7EXAMPLE"].concat())),
            "secrets must stay redacted in /api/control-plane"
        );

        // 2. GET /api/alerts (unfiltered + severity + program_id + bad severity)
        let all_alerts: serde_json::Value = client
            .get(&format!("{base}/api/alerts"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(all_alerts["alerts"].as_array().unwrap().len() >= 2);
        assert!(all_alerts["alert_counts"]["critical"].as_u64().unwrap() >= 1);

        let crit_only: serde_json::Value = client
            .get(&format!(
                "{base}/api/alerts?severity=critical&program_id=hackerone:acme"
            ))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let crit_arr = crit_only["alerts"].as_array().unwrap();
        assert!(!crit_arr.is_empty());
        assert!(crit_arr
            .iter()
            .all(|a| { a["severity"] == "critical" && a["program_id"] == "hackerone:acme" }));
        assert_eq!(crit_only["alert_counts"]["warn"].as_u64().unwrap(), 0);
        assert_eq!(crit_only["alert_counts"]["info"].as_u64().unwrap(), 0);

        let other_prog: serde_json::Value = client
            .get(&format!("{base}/api/alerts?program_id=hackerone:other"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(other_prog["alerts"].as_array().unwrap().is_empty());

        let bad_sev = client
            .get(&format!("{base}/api/alerts?severity=bogus"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(bad_sev.status(), StatusCode::BAD_REQUEST);

        handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_steer_endpoint_guards_persists_and_returns_422_receipt_on_denial() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("hackerone:acme", "acme.example");
        daemon
            .store
            .scope_snapshot_swap(prog, Vec::new(), Vec::new())
            .await
            .expect("swap");

        let handle = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            false,
            CancellationToken::new(),
        )
        .await
        .expect("start ui");
        let port = handle.local_addr().port();
        let base = format!("http://127.0.0.1:{port}");
        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(30),
            "lodestone-ui-steer-test/0.1",
            true,
        )
        .expect("client");

        // 1. Missing CSRF, bad CSRF, bad Host, wrong Host port, cross-origin Origin, cross-site Sec-Fetch-Site -> 403
        let valid_body = serde_json::json!({
            "action": "pause_program",
            "program_id": "hackerone:acme"
        });
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .header(CSRF_HEADER_NAME, "bad-token")
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .header(header::HOST, "evil.example:8420")
                .header(CSRF_HEADER_NAME, handle.csrf_token())
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .header(header::HOST, "127.0.0.1:1")
                .header(CSRF_HEADER_NAME, handle.csrf_token())
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .header(CSRF_HEADER_NAME, handle.csrf_token())
                .header(header::ORIGIN, "https://evil.example")
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client
                .request(reqwest::Method::POST, &format!("{base}/api/steer"))
                .unwrap()
                .header(CSRF_HEADER_NAME, handle.csrf_token())
                .header("sec-fetch-site", "cross-site")
                .json(&valid_body)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );

        // 2. Valid flattened payload defaults actor to "web-ui" and returns 200 + persisted override.
        let r_flat = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .header(header::ORIGIN, format!("http://127.0.0.1:{port}"))
            .header("sec-fetch-site", "same-origin")
            .json(&serde_json::json!({
                "action": "set_focus_mode",
                "program_id": "hackerone:acme",
                "mode": "rare_corners_first"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_flat.status(), StatusCode::OK);
        let out_flat: SteeringOutcome = r_flat.json().await.expect("decode flat outcome");
        assert!(out_flat.accepted);
        assert_eq!(out_flat.receipt.receipt_blake3.len(), 64);
        let upd = out_flat.updated_program.expect("updated program");
        assert_eq!(upd.focus_mode, ProgramFocusMode::RareCornersFirst);
        assert_eq!(upd.last_actor, "web-ui");
        assert!(dir.path().join(STEERING_STATE_FILENAME).is_file());

        // 3. Full SteeringCommand envelope (BoostPriority) -> 200 OK & reflected in /api/control-plane.
        let cmd = SteeringCommand {
            actor: "tui-attached".into(),
            action: SteeringAction::BoostPriority {
                program_id: "hackerone:acme".into(),
                multiplier: 2.5,
                pin_fast_lane: true,
            },
            reason: Some("boost high-ev target".into()),
        };
        let r_cmd = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .json(&cmd)
            .send()
            .await
            .unwrap();
        assert_eq!(r_cmd.status(), StatusCode::OK);
        let out_cmd: SteeringOutcome = r_cmd.json().await.expect("decode cmd outcome");
        assert!(out_cmd.accepted);
        assert_eq!(
            out_cmd
                .updated_program
                .as_ref()
                .unwrap()
                .priority_multiplier,
            2.5
        );
        assert!(out_cmd.updated_program.as_ref().unwrap().pin_fast_lane);

        // 3b. Flat EmergencyHaltProgram preserves `reason` inside SteeringAction.
        let r_halt = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .json(&serde_json::json!({
                "action": "emergency_halt_program",
                "program_id": "hackerone:acme",
                "reason": "scope check"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_halt.status(), StatusCode::OK);
        let out_halt: SteeringOutcome = r_halt.json().await.expect("decode halt outcome");
        assert!(out_halt.accepted);
        assert!(out_halt.updated_program.as_ref().unwrap().emergency_halted);
        assert_eq!(
            out_halt
                .updated_program
                .as_ref()
                .unwrap()
                .halt_reason
                .as_deref(),
            Some("scope check")
        );

        // Verify live override persisted into /api/control-plane.
        let snap: ControlPlaneSnapshot = client
            .get(&format!("{base}/api/control-plane"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            snap.programs[0].focus_mode,
            ProgramFocusMode::RareCornersFirst
        );
        assert_eq!(snap.programs[0].priority_multiplier, 2.5);
        assert!(snap.programs[0].emergency_halted);

        // 4. BehavioralGatekeeper denial (excluded asset `payments.acme.example`) -> 422 + BLAKE3 receipt!
        let r_deny = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .json(&serde_json::json!({
                "action": "mute_asset",
                "program_id": "hackerone:acme",
                "asset_canonical": "payments.acme.example",
                "muted": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_deny.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            r_deny.headers().get(header::X_FRAME_OPTIONS).unwrap(),
            "DENY"
        );
        let out_deny: SteeringOutcome = r_deny.json().await.expect("decode denied outcome");
        assert!(!out_deny.accepted);
        assert!(!out_deny.gatekeeper_verdict.is_allowed());
        assert_eq!(out_deny.receipt.receipt_blake3.len(), 64);
        assert!(out_deny.updated_program.is_none());

        // 5. Malformed JSON -> 400 Bad Request.
        let r_bad_json = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .body("{not json")
            .send()
            .await
            .unwrap();
        assert_eq!(r_bad_json.status(), StatusCode::BAD_REQUEST);

        handle.shutdown().await;

        // 6. --read-only blocks POST /api/steer with 403 even with valid CSRF.
        let ro_handle = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            true,
            CancellationToken::new(),
        )
        .await
        .expect("ro ui");
        let ro_base = format!("http://127.0.0.1:{}", ro_handle.local_addr().port());
        let ro_steer = client
            .request(reqwest::Method::POST, &format!("{ro_base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, ro_handle.csrf_token())
            .json(&valid_body)
            .send()
            .await
            .unwrap();
        assert_eq!(ro_steer.status(), StatusCode::FORBIDDEN);

        ro_handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_session_csrf_file_0600_cleanup_readonly_and_symlink_protection() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");
        let csrf_path = dir.path().join(UI_SESSION_CSRF_FILENAME);

        // 1. Non-read-only server writes 0o600 ui-session.csrf and removes it on shutdown.
        let h1 = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            false,
            CancellationToken::new(),
        )
        .await
        .expect("start h1");
        assert!(csrf_path.is_file(), "ui-session.csrf must be created");
        assert_eq!(
            std::fs::read_to_string(&csrf_path).expect("read csrf"),
            h1.csrf_token()
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&csrf_path)
                .expect("meta")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "ui-session.csrf must have Unix mode 0o600");
        }
        h1.shutdown().await;
        assert!(
            !csrf_path.exists(),
            "ui-session.csrf must be removed on shutdown"
        );

        // 2. Dropping handle without shutdown() also cleans up ui-session.csrf via RAII guard.
        let cancel2 = CancellationToken::new();
        let h2 = start_ui_server(daemon.clone(), "127.0.0.1:0", false, cancel2.clone())
            .await
            .expect("start h2");
        assert!(csrf_path.is_file());
        drop(h2);
        assert!(
            !csrf_path.exists(),
            "ui-session.csrf must be removed on handle drop"
        );
        cancel2.cancel();

        // 3. Read-only server must NOT create ui-session.csrf.
        let h_ro = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            true,
            CancellationToken::new(),
        )
        .await
        .expect("start ro");
        assert!(
            !csrf_path.exists(),
            "read-only UI must not write ui-session.csrf"
        );
        h_ro.shutdown().await;

        // 4. Symlink at ui-session.csrf is rejected fail-closed without modifying target.
        #[cfg(unix)]
        {
            let target = dir.path().join("do-not-touch.txt");
            std::fs::write(&target, "untouched").expect("write target");
            std::os::unix::fs::symlink(&target, &csrf_path).expect("symlink");
            let err = start_ui_server(
                daemon.clone(),
                "127.0.0.1:0",
                false,
                CancellationToken::new(),
            )
            .await;
            assert!(err.is_err(), "symlink ui-session.csrf must be rejected");
            assert_eq!(
                std::fs::read_to_string(&target).expect("read target"),
                "untouched"
            );
            let _ = std::fs::remove_file(&csrf_path);
        }

        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_frontiers_endpoint_returns_all_six_engines_with_security_headers() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let prog = sample_program("h1-acme-frontiers", "acme-frontiers.test");
        daemon
            .store
            .scope_snapshot_swap(prog.clone(), Vec::new(), Vec::new())
            .await
            .expect("swap");
        let now = now_unix_secs();
        daemon
            .store
            .insert_finding_dedupe(Finding {
                finding_key: "f-sota-1".into(),
                program_id: prog.program_id.clone(),
                platform: Platform::HackerOne,
                target_url: format!(
                    "https://api.acme-frontiers.test/v1/orders/1?k={}",
                    ["AKIA", "IOSFODNN7EXAMPLE"].concat()
                ),
                rule_id: "authz-check".into(),
                matcher_name: "m-sota".into(),
                title: "Order IDOR candidate".into(),
                severity: FindingSeverity::High,
                status: FindingStatus::PendingHumanReview,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(7.8),
                redacted_evidence: "Cross-tenant read check".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: now,
                last_seen_unix: now,
            })
            .await
            .expect("finding");

        let handle = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            true,
            CancellationToken::new(),
        )
        .await
        .expect("start read-only ui");
        let base = format!("http://127.0.0.1:{}", handle.local_addr().port());
        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(30),
            "lodestone-ui-frontiers-test/0.1",
            true,
        )
        .expect("client");

        // 1. GET /api/frontiers works in read-only mode and carries hardened security headers.
        let resp = client
            .get(&format!("{base}/api/frontiers"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );
        assert_eq!(resp.headers().get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
        assert_eq!(
            resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );
        let raw_text = resp.text().await.unwrap();
        assert!(
            !raw_text.contains(&["AKIA", "IOSFODNN7EXAMPLE"].concat()),
            "GET /api/frontiers must never leak raw secret material"
        );
        let body: serde_json::Value = serde_json::from_str(&raw_text).unwrap();
        for key in [
            "race_summary",
            "posture_regressions",
            "blast_radius",
            "eig_policy_summary",
            "shapley_clusters",
            "fdr_certificate",
            "compliance_stress",
        ] {
            assert!(
                body.get(key).is_some(),
                "GET /api/frontiers missing required key `{key}`"
            );
        }
        assert_eq!(
            body["blast_radius"]["auto_submit_prohibited"],
            serde_json::Value::Bool(true)
        );
        assert_eq!(
            body["shapley_clusters"]["auto_submit_prohibited"],
            serde_json::Value::Bool(true)
        );
        assert!(
            body["race_summary"]["programs_evaluated"]
                .as_u64()
                .unwrap_or(0)
                >= 1,
            "seeded program should appear in race_summary"
        );

        // 2. Non-loopback Host header is rejected fail-closed with 403 Forbidden (DNS rebinding).
        let rebind = client
            .get(&format!("{base}/api/frontiers"))
            .unwrap()
            .header(header::HOST, "attacker.example:8420")
            .send()
            .await
            .unwrap();
        assert_eq!(rebind.status(), StatusCode::FORBIDDEN);

        // 3. /api/control-plane embeds the exact same frontiers schema.
        let cp: ControlPlaneSnapshot = client
            .get(&format!("{base}/api/control-plane"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(cp.frontiers.blast_radius.auto_submit_prohibited);
        assert!(cp.frontiers.shapley_clusters.auto_submit_prohibited);

        handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_read_only_index_origin_port_sync_trigger_and_sse_lag_paths() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(5),
            "lodestone-ui-cov-test/0.1",
            true,
        )
        .expect("client");

        // 1. Read-only UI embeds empty CSRF token in GET / HTML and blocks POST mutations.
        let ro_cancel = CancellationToken::new();
        let ro_handle = start_ui_server(daemon.clone(), "127.0.0.1:0", true, ro_cancel)
            .await
            .expect("start ro");
        let ro_base = format!("http://{}", ro_handle.local_addr());
        let html = client
            .get(&format!("{ro_base}/"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(html.contains("const CSRF = \"\";") || html.contains("CSRF=\"\"") || !html.contains(ro_handle.csrf_token()));
        let sync_ro = client
            .request(reqwest::Method::POST, &format!("{ro_base}/api/sync/trigger"))
            .unwrap()
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(sync_ro.status(), StatusCode::FORBIDDEN);
        ro_handle.shutdown().await;

        // 2. Read-write UI enforces exact Origin port & http:// scheme (#273 #22) and sync_trigger paths.
        let rw_cancel = CancellationToken::new();
        let rw_handle = start_ui_server(daemon.clone(), "127.0.0.1:0", false, rw_cancel)
            .await
            .expect("start rw");
        let rw_port = rw_handle.local_addr().port();
        let rw_base = format!("http://{}", rw_handle.local_addr());
        let csrf = rw_handle.csrf_token().to_owned();

        // Wrong-port loopback Origin -> 403
        let wrong_port = if rw_port == 65535 { 8421 } else { rw_port + 1 };
        let bad_origin_port = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .header(header::ORIGIN, format!("http://127.0.0.1:{wrong_port}"))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_origin_port.status(), StatusCode::FORBIDDEN);

        // https:// loopback Origin on exact port -> 403 (#273 #22)
        let bad_origin_https = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .header(header::ORIGIN, format!("https://127.0.0.1:{rw_port}"))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_origin_https.status(), StatusCode::FORBIDDEN);

        // Exact http:// loopback Origin + port -> 200
        let ok_origin = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .header(header::ORIGIN, format!("http://127.0.0.1:{rw_port}"))
            .send()
            .await
            .unwrap();
        assert_eq!(ok_origin.status(), StatusCode::OK);

        // POST /api/sync/trigger missing CSRF -> 403; empty body -> 200; `{}` -> 200; malformed -> 400.
        let no_csrf = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/sync/trigger"))
            .unwrap()
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(no_csrf.status(), StatusCode::FORBIDDEN);

        let ok_sync_empty = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/sync/trigger"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_sync_empty.status(), StatusCode::OK);

        let ok_sync_obj = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/sync/trigger"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_sync_obj.status(), StatusCode::OK);

        let bad_sync_json = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/sync/trigger"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("{not-json")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_sync_json.status(), StatusCode::BAD_REQUEST);

        let bad_steer_json = client
            .request(reqwest::Method::POST, &format!("{rw_base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("{not-json")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_steer_json.status(), StatusCode::BAD_REQUEST);

        // Cover SessionCsrfFileGuard non-regular directory & non-existent guards.
        let dir_guard_path = dir.path().join("csrf-is-dir");
        std::fs::create_dir_all(&dir_guard_path).expect("mkdir");
        let dir_guard = SessionCsrfFileGuard::new(
            dir_guard_path.clone(),
            Zeroizing::new("tok123".to_owned()),
        );
        dir_guard.cleanup();
        assert!(dir_guard_path.is_dir(), "directory must not be removed");
        let missing_guard = SessionCsrfFileGuard::new(
            dir.path().join("nonexistent-csrf-file"),
            Zeroizing::new("tok123".to_owned()),
        );
        missing_guard.cleanup();

        // Cover write_session_csrf_atomic error when parent is an existing regular file.
        let file_as_parent = dir.path().join("not-a-dir");
        std::fs::write(&file_as_parent, "x").expect("write");
        assert!(write_session_csrf_atomic(&file_as_parent.join("ui-session.csrf"), "tok123").is_err());

        // 3. SSE RecvError::Lagged recovery (>256 broadcast events burst while connected).
        let sse_resp = client
            .get(&format!("{rw_base}/api/events"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        for i in 0..300_u32 {
            daemon.publish_event("burst", format!("evt-{i}"), serde_json::json!({"i": i}));
        }
        daemon.publish_event("after_lag", "recovered", serde_json::json!({"ok": true}));
        let mut sse_resp = sse_resp;
        let first_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .expect("sse chunk timeout")
            .expect("sse read ok")
            .expect("sse non-empty chunk");
        let chunk_str = String::from_utf8_lossy(&first_chunk);
        assert!(chunk_str.contains("data:"), "SSE stream must recover after Lagged: {chunk_str}");

        rw_handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    proptest::proptest! {
        #[test]
        fn prop_loopback_host_and_origin_guards_never_allow_non_loopback_or_https(
            host in "[A-Za-z0-9.:\\-_@/?#\\[\\]]{0,64}",
            port in 1_u16..=65535_u16,
            bound_port in 1024_u16..=65535_u16,
        ) {
            if let Some((parsed_host, parsed_port)) = parse_allowed_loopback_host(&host) {
                proptest::prop_assert!(
                    parsed_host == "127.0.0.1"
                        || parsed_host == "[::1]"
                        || parsed_host.eq_ignore_ascii_case("localhost")
                );
                if let Some(p) = parsed_port {
                    proptest::prop_assert!(p >= 1);
                }
            }
            // https:// is ALWAYS rejected for embedded HTTP UI Origin (#273 #22).
            let https_origin = format!("https://127.0.0.1:{bound_port}");
            proptest::prop_assert!(!is_allowed_loopback_origin(&https_origin, bound_port));

            // http:// loopback matches iff port == bound_port.
            let http_origin = format!("http://127.0.0.1:{port}");
            proptest::prop_assert_eq!(
                is_allowed_loopback_origin(&http_origin, bound_port),
                port == bound_port
            );
        }
    }

    #[tokio::test]
    async fn ui_wave_d2_rejects_portless_host_accepts_127_0_0_2_and_scrubs_error_json() {
        // 1. Unit checks for portless Host/Origin on port 80 vs non-80 and alternate loopback IP.
        let addr_8420: SocketAddr = "127.0.0.2:8420".parse().unwrap();
        let addr_80: SocketAddr = "127.0.0.2:80".parse().unwrap();

        assert!(is_allowed_loopback_host_for_bind("127.0.0.2:8420", addr_8420));
        assert!(is_allowed_loopback_host_for_bind("127.0.0.1:8420", addr_8420));
        assert!(is_allowed_loopback_host_for_bind("localhost:8420", addr_8420));
        assert!(is_allowed_loopback_host_for_bind("[::1]:8420", addr_8420));
        // Portless Host MUST be rejected whenever bound_port != 80!
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.2", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.1", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("localhost", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("[::1]", addr_8420));
        // Unbound loopback IP 127.0.0.3 or non-loopback rejected.
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.3:8420", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("evil.example:8420", addr_8420));

        // On port 80, portless and :80 are accepted while :8420 is rejected.
        assert!(is_allowed_loopback_host_for_bind("127.0.0.2", addr_80));
        assert!(is_allowed_loopback_host_for_bind("127.0.0.2:80", addr_80));
        assert!(is_allowed_loopback_host_for_bind("127.0.0.1", addr_80));
        assert!(is_allowed_loopback_host_for_bind("localhost", addr_80));
        assert!(is_allowed_loopback_host_for_bind("[::1]", addr_80));
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.2:8420", addr_80));

        // Origin mirrors bound_addr.ip() + strict http:// + exact port rules.
        assert!(is_allowed_loopback_origin_for_bind("http://127.0.0.2:8420", addr_8420));
        assert!(!is_allowed_loopback_origin_for_bind("https://127.0.0.2:8420", addr_8420));
        assert!(!is_allowed_loopback_origin_for_bind("http://127.0.0.2", addr_8420));
        assert!(!is_allowed_loopback_origin_for_bind("http://127.0.0.2:9999", addr_8420));
        assert!(!is_allowed_loopback_origin_for_bind("http://127.0.0.3:8420", addr_8420));
        assert!(is_allowed_loopback_origin_for_bind("http://127.0.0.2", addr_80));
        assert!(is_allowed_loopback_origin_for_bind("http://127.0.0.2:80", addr_80));

        // 2. Scrubbed error JSON helper never echoes raw secret tokens.
        let synth_gh = ["ghp", "1234567890abcdefghij1234567890abcd"].join("_");
        let synth_aws = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let err_resp = scrubbed_error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("backend failed with token={synth_gh} key={synth_aws}"),
        );
        assert_eq!(err_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body_bytes = axum::body::to_bytes(err_resp.into_body(), 16 * 1024)
            .await
            .expect("body bytes");
        let body_text = String::from_utf8(body_bytes.to_vec()).expect("utf8");
        assert!(!body_text.contains(&synth_gh), "GH token leaked in error JSON");
        assert!(!body_text.contains(&synth_aws), "AWS key leaked in error JSON");

        // 3. End-to-end live server bound to 127.0.0.2:0 accepts 127.0.0.2:<port> on Host & Origin,
        //    rejects portless Host headers (127.0.0.1 / localhost / [::1] / 127.0.0.2), and scrubs
        //    raw secrets echoed in POST /api/steer error responses.
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let handle = start_ui_server(
            daemon.clone(),
            "127.0.0.2:0",
            false,
            CancellationToken::new(),
        )
        .await
        .expect("start ui on 127.0.0.2");
        let port = handle.local_addr().port();
        assert_eq!(handle.local_addr().ip(), IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)));
        let base = format!("http://127.0.0.2:{port}");
        let client = build_feed_http_client(
            ["127.0.0.2"],
            Duration::from_secs(10),
            "lodestone-ui-d2-test/0.1",
            true,
        )
        .expect("client");

        // GET /api/status succeeds on 127.0.0.2:<port>.
        let ok_status = client
            .get(&format!("{base}/api/status"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(ok_status.status(), StatusCode::OK);

        // POST /api/pause with Origin: http://127.0.0.2:<port> succeeds.
        let ok_origin = client
            .request(reqwest::Method::POST, &format!("{base}/api/pause"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .header(header::ORIGIN, &base)
            .send()
            .await
            .unwrap();
        assert_eq!(ok_origin.status(), StatusCode::OK);

        // Portless Host headers are rejected with 403 on non-80 bound port.
        for portless in ["127.0.0.1", "127.0.0.2", "localhost", "[::1]"] {
            let resp = client
                .get(&format!("{base}/api/status"))
                .unwrap()
                .header(header::HOST, portless)
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::FORBIDDEN,
                "portless Host `{portless}` must be rejected on port {port}"
            );
        }

        // POST /api/steer error path scrubs runtime-assembled secret from HTTP JSON response.
        let steer_err_resp = client
            .request(reqwest::Method::POST, &format!("{base}/api/steer"))
            .unwrap()
            .header(CSRF_HEADER_NAME, handle.csrf_token())
            .header(header::ORIGIN, &base)
            .json(&serde_json::json!({
                "action": "set_rps_cap",
                "program_id": format!("prog-{synth_gh}-{synth_aws}"),
                "max_rps": -1.0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(steer_err_resp.status(), StatusCode::BAD_REQUEST);
        let steer_err_text = steer_err_resp.text().await.unwrap();
        assert!(!steer_err_text.contains(&synth_gh));
        assert!(!steer_err_text.contains(&synth_aws));

        handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }
}
