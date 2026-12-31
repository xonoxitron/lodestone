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
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use lodestone_core::{SecretRedactor, StateStore};
use lodestone_evidence::{EgoDirection, EgoQuery};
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

/// Embedded dark cyber-precision 6-tab live ops console (`< 60 KB`, zero CDN, zero `innerHTML`).
const DASHBOARD_HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>LODESTONE — Live Ops</title>
<style nonce="__LODESTONE_CSP_NONCE__">
:root{--0:#070b12;--1:#0c1320;--2:#101929;--3:#152136;--4:#1f304a;--5:#2c4469;--6:#e5eef9;--7:#889fc0;--8:#38bdf8;--9:#34d399;--a:#fbbf24;--b:#f87171;--c:#a78bfa}
*{box-sizing:border-box}html,body{max-width:100%}
body{margin:0;font:13px/1.45 ui-monospace,Menlo,Consolas,monospace;background:var(--0);color:var(--6);font-variant-numeric:tabular-nums}
.topbar,.bn,.toast,.sh,.pg{display:flex;align-items:center;justify-content:space-between;gap:7px;flex-wrap:wrap}
.topbar{position:sticky;top:0;z-index:20;background:var(--1);border-bottom:1px solid var(--4);padding:8px 12px}
.hd,.ar,.br,.fl,.tb{display:flex;align-items:center;gap:5px;flex-wrap:wrap;min-width:0}
.br{gap:7px;margin-bottom:7px}.tb{gap:7px;margin-top:8px;padding-top:8px;border-top:1px solid var(--4)}
.p,.t,h1,th,td.nw,.ats,.tab{white-space:nowrap}
h1{margin:0;font-size:14px;letter-spacing:.08em;color:var(--8)}
h2{margin:0;font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--7)}
.p,.t{display:inline-block;padding:2px 6px;border-radius:4px;font-size:11px;border:1px solid var(--4);background:var(--2);color:var(--6)}
.t{padding:1px 5px;border-radius:3px;font-size:10px;border-color:var(--5);margin:1px 3px 1px 0;color:var(--c);background:#17122a}
.t.m{border-color:var(--4);color:var(--7);background:var(--0)}
.p.btn,button,.kc,.en{cursor:pointer}.p.btn:hover{border-color:var(--8)}
.p.ok,.t.ok,.zb,.toast.ok{border-color:#155e49;background:#0a221c;color:var(--9)}
.p.warn,.t.warn,.toast.warn,.bn{border-color:#6b4f13;background:#241c09;color:var(--a)}
.p.err,.t.err,.toast.err{border-color:#6f2328;background:#280d11;color:var(--b)}
.p.acc,.t.acc,.pb{border-color:#195477;background:#0c2030;color:var(--8)}
button,select,input{font:inherit;font-size:12px;color:var(--6);background:var(--2);border:1px solid var(--5);border-radius:4px;padding:4px 7px;max-width:100%}
button:hover:not(:disabled),.kc:hover{border-color:var(--8);background:var(--3)}
:disabled{opacity:.45;cursor:not-allowed}button.sm{padding:2px 6px;font-size:11px}
button.ok{border-color:#155e49;color:var(--9)}button.warn{border-color:#6b4f13;color:var(--a)}
button.err{border-color:#6f2328;color:var(--b)}button.acc{border-color:#195477;color:var(--8)}
button.err.cf{background:#52151a;border-color:var(--b);color:#fff;font-weight:700}
input.num{width:56px;padding:2px 4px;font-size:11px}input.txt{min-width:0;flex:1 1 140px;padding:4px 6px}
.tabs{display:flex;gap:4px;padding:7px 12px 0;border-bottom:1px solid var(--4);background:var(--1);overflow-x:auto}
.tab{padding:6px 10px;border:1px solid transparent;border-bottom:0;border-radius:6px 6px 0 0;background:0 0;color:var(--7);flex:0 0 auto}
.tab:hover{color:var(--6);background:var(--2)}.tab.active{color:var(--8);background:var(--0);border-color:var(--4);font-weight:700}
.bn,.toast{margin:8px 12px 0;padding:8px 11px;border-radius:6px;border:1px solid var(--5);background:var(--2);font-size:12px}
.bn{border-color:var(--a)}.zb,.pb{padding:7px 10px;border:1px solid #155e49;border-radius:6px;font-size:12px}.pb{border-color:#195477;margin-bottom:8px}
main{padding:11px 12px 24px;max-width:1760px;margin:0 auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:10px}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.stack{display:flex;flex-direction:column;gap:10px;min-width:0}
section{background:var(--2);border:1px solid var(--4);border-radius:8px;padding:10px;min-width:0;max-width:100%}
.sh{margin-bottom:7px}.pg{margin-top:7px;font-size:11px;color:var(--7)}
.kv{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:4px 10px;font-size:12px}
.kv .k,.m,.em,.ad,.sub,.ats,.kl,.ksb{color:var(--7)}.kv .k{min-width:0}.kv .v{text-align:right}
.table-wrap{overflow-x:auto;max-width:100%}table{width:100%;border-collapse:collapse;font-size:12px}
th,td{text-align:left;padding:5px;border-bottom:1px solid var(--4);vertical-align:middle}th{color:var(--7);font-weight:600}
td,.kv .k,.kv .v,.asm,.at,.ad{word-break:break-word;overflow-wrap:anywhere}td.nw{word-break:normal;overflow-wrap:normal}
tr:hover td{background:rgba(56,189,248,.04)}
.ai,.eg{border:1px solid var(--4);border-radius:6px;background:var(--1)}
.ai{padding:7px 9px;border-left-width:3px;display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap}
.ai.critical{border-left-color:var(--b)}.ai.warn{border-left-color:var(--a)}.ai.info{border-left-color:var(--8)}
.am,.as,.kc{display:flex;flex-direction:column;min-width:0}.am{gap:3px;flex:1 1 200px}.as{max-height:300px;overflow-y:auto;font-size:11px;gap:4px}
.at{font-weight:700}.ad,.sub,.ac{font-size:11px}.ac{color:var(--8);word-break:break-all}
.fb.active{border-color:var(--8);color:var(--8);background:var(--3)}
.al{display:flex;align-items:baseline;gap:5px;flex-wrap:wrap;padding:4px 7px;border-radius:4px;background:var(--1);border:1px solid var(--4)}
.ats{font-size:10px}.asm{flex:1 1 200px;min-width:0}
.g{color:var(--9)}.w{color:var(--a)}.e{color:var(--b)}.v{color:var(--c)}.a{color:var(--8)}
.em{font-size:12px;padding:7px 2px}.cw{display:flex;flex-wrap:wrap;gap:4px;margin-top:3px}
.ch{display:inline-flex;align-items:center;padding:1px 6px;border-radius:10px;font-size:10px;border:1px solid #6b4f13;background:#241c09;color:var(--a);cursor:pointer;max-width:100%;word-break:break-all}
.ch:hover:not(:disabled){border-color:var(--b);color:var(--b)}
.ks{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,150px),1fr));gap:7px}
.kc{padding:7px 9px;border-radius:6px;border:1px solid var(--4);background:var(--1);gap:2px;text-align:left}
.kl{font-size:10px;text-transform:uppercase;letter-spacing:.05em}.kvv{font-size:14px;font-weight:700}.ksb{font-size:10px;word-break:break-word}
.eg{width:100%;max-height:300px;display:block}
.en:hover circle{filter:brightness(1.25)}.el,.ed{font-size:10px;fill:var(--6);pointer-events:none;text-anchor:middle}.ed{font-size:9px;fill:var(--7)}
@media(max-width:1100px){.grid2{grid-template-columns:1fr}}
@media(max-width:820px){.topbar{position:static;padding:7px 9px}.tabs{padding:6px 9px 0}main{padding:9px}th,td{padding:4px;font-size:11px}}
.hidden{display:none!important}
[hidden]{display:none!important}
</style>
</head>
<body>
<header class="topbar">
<div class="hd"><h1>LODESTONE // LIVE OPS</h1><span id="p-meta" class="p acc"></span><span id="p-state"></span><span id="p-ram"></span><button id="p-crit"></button><button id="p-warn"></button><button id="p-rev"></button><button id="p-gk"></button><button id="p-sse" class="p btn acc">SSE</button><span id="p-ro" class="p warn hidden">READ-ONLY</span><span class="p ok">ZERO AUTO-SUBMIT</span></div>
<div class="hd"><button id="btn-pause" class="warn">Pause</button><button id="btn-resume" class="ok">Resume</button><button id="btn-sync" class="acc" title="Online/offline sync">Sync Scopes</button><button id="btn-sync-off" title="Offline fixtures only">Offline Sync</button><button id="btn-refresh">Refresh</button></div>
</header>
<nav class="tabs" id="tab-bar"><button class="tab active" data-tab="1">1 Live Ops</button><button class="tab" data-tab="2">2 Targets &amp; Steer</button><button class="tab" data-tab="3">3 Findings &amp; Proof</button><button class="tab" data-tab="4">4 Scope &amp; Recon</button><button class="tab" data-tab="5">5 Intel &amp; Scoring</button><button class="tab" data-tab="6">6 System &amp; Tools</button></nav>
<div id="boot-banner" class="bn hidden"><span id="boot-msg"></span><button id="btn-reload-session" class="sm warn">Reload Session</button></div>
<div id="toast" class="toast hidden"><span id="toast-msg"></span><button id="toast-x" class="sm">Dismiss</button></div>
<main>
<div id="view-1" class="stack">
<section><div class="sh"><h2>Live Operations Strip</h2><span id="ops-ts" class="m"></span></div><div id="ops-kpi" class="ks"></div></section>
<section><div class="sh"><h2>Live Activity Stream</h2><div class="ar"><span id="act-count" class="m"></span><button id="btn-act-pause" class="sm">Pause Scroll</button><span id="sse-pill" class="p acc">CONNECTING</span></div></div><div class="br fl" id="act-filters"></div><div id="activity-list" class="as"></div></section>
<section><div class="sh"><h2>Actionable Alerts</h2><div class="fl" id="alert-filters"></div></div><div id="alert-list" class="stack"></div></section>
</div>
<div id="view-2" class="stack hidden" hidden>
<section><div class="sh"><h2>Programs &amp; Steering</h2><span class="m">Gatekeeper &bull; Hard policy caps</span></div><div class="br"><input id="prog-search" class="txt" placeholder="Search programs..."><select id="prog-plat"><option value="all">All Platforms</option></select><select id="prog-state" data-o="all:All States|active:Active|paused:Paused|halted:Halted|stuck:Stuck|boosted:Boosted"></select><select id="prog-bounty" data-o="all:Bounty & VDP|bounty:Paid Bounty|vdp:VDP Only"></select></div><table data-pg="prog" data-h="Program & Muted|State|Focus|Boost|RPS / Cap|Queue|Roles|EV|Controls"><tbody id="prog-body"></tbody></table><div class="tb"><span class="m">Mute:</span><select id="mute-prog"></select><input id="mute-asset" class="txt" placeholder="noisy.target.example"><button id="btn-mute" class="sm warn">Mute</button><button id="btn-unmute" class="sm ok">Unmute</button></div></section>
<section><div class="sh"><h2>Priority Queue</h2><span id="rank-cap" class="m"></span></div><table data-pg="rank" data-h="Program|Asset|Stage|EV|Rarity|Steps/P|VoS|Slice|Collision"><tbody id="rank-body"></tbody></table></section>
</div>
<div id="view-3" class="stack hidden" hidden>
<div class="zb">ZERO-AUTO-SUBMISSION: Verified findings halt strictly at Pending Human Review.</div>
<section><div class="sh"><h2>Findings &amp; Proof</h2><div class="ar"><span id="find-cap" class="m"></span><span id="cvd-pill"></span></div></div><div class="br"><input id="find-search" class="txt" placeholder="Filter findings..."><select id="find-sev" data-o="all:All Severities|critical:Critical|high:High|medium:Medium|low:Low|info:Info"></select></div><table data-pg="find" data-h="Severity|CWE|Program / Target|Oracle 3x+1|Collision|Chain Impact|Status"><tbody id="find-body"></tbody></table></section>
<section><div class="sh"><h2>Attack-Chain Ego Graph</h2><div class="ar"><span id="ego-meta" class="m"></span><span id="ego-clip" class="hidden"></span></div></div><div class="br"><select id="ego-prog"></select><select id="ego-hops" data-o="1:1-hop|2:2-hop"></select><select id="ego-dir" data-o="both:Both|out:Out|in:In"></select><button id="btn-ego-reset" class="sm">Reset</button><span class="m">Click=center | Cyan=Seed Amber=Choke Red=Sink</span></div><div id="ego-empty" class="em"></div><svg id="ego-svg" class="eg hidden" viewBox="0 0 640 280"></svg></section>
<div class="grid2"><section><div class="sh"><h2>Collision Pivots</h2><span id="piv-count" class="m"></span></div><table data-h="Source|Program|Collision|Top Pivot|Action"><tbody id="piv-body"></tbody></table></section><section><div class="sh"><h2>Chains &amp; Root-Cause</h2><span id="shapley-pill" class="p ok"></span></div><div id="chain-kv" class="kv"></div><table data-h="Program|Primary|Subsumed|Prev|Shapley/Syn"><tbody id="shapley-body"></tbody></table></section></div>
<section><div class="sh"><h2>Active Hypotheses</h2><span id="hyp-cap" class="m"></span></div><table data-h="ID|Program|Target|Class|State|P(H)|Budget"><tbody id="hyp-body"></tbody></table></section>
</div>
<div id="view-4" class="stack hidden" hidden>
<div class="grid"><section><div class="sh"><h2>Scope &amp; Chaos</h2></div><div id="lane-kv" class="kv"></div></section><section><div class="sh"><h2>Sessions (Non-Secret)</h2><span id="sess-count" class="m"></span></div><table data-h="Program|Asset|Role|Headers|Expiry (UTC)|Status|Action"><tbody id="sess-body"></tbody></table></section></div>
<div class="br"><input id="lane-search" class="txt" placeholder="Filter targets..."></div>
<div class="grid2"><section><div class="sh"><h2>Lane 1: Unauth</h2><span id="l1-pill" class="p ok"></span></div><table data-pg="l1" data-h="Program|Asset|Surface|EPs|EV $"><tbody id="l1-body"></tbody></table></section><section><div class="sh"><h2>Lane 2: Ready Cred</h2><span id="l2-pill" class="p acc"></span></div><table data-pg="l2" data-h="Program|Asset|Surface|Roles|EV $"><tbody id="l2-body"></tbody></table></section><section><div class="sh"><h2>Lane 3: Self-Service</h2><span id="l3-pill" class="p warn"></span></div><table data-pg="l3" data-h="Program|Asset|Need|Rule|EV $|Provision"><tbody id="l3-body"></tbody></table></section><section><div class="sh"><h2>Lane 4: Provisioned Wait</h2><span id="l4-pill" class="p warn"></span></div><table data-pg="l4" data-h="Program|Asset|Need|Rule|EV $|Provision"><tbody id="l4-body"></tbody></table></section></div>
<div class="grid2"><section><div class="sh"><h2>Test-Account ROI</h2><span class="p acc">EIG</span></div><table data-h="Target|Roles|Next Tier|Unlock EV|ROI|EIG"><tbody id="pol-roi-body"></tbody></table></section><section><div class="sh"><h2>Policy Anomalies</h2><span class="p ok">PASSIVE</span></div><table data-h="Target|Anomaly|Resource|Roles|Conf|Probe"><tbody id="pol-anom-body"></tbody></table></section></div>
</div>
<div id="view-5" class="stack hidden" hidden>
<section><div class="sh"><h2>6-Engine Signals</h2><span class="p ok">PASSIVE &bull; FIDES</span></div><div id="sota-kpi" class="ks"></div></section>
<div class="grid2"><section><div class="sh"><h2>Duplicate Race &amp; SLA</h2><span id="race-pill"></span></div><table data-h="Program|HL(h)|1st-M|Urg|SLA|Tri/Pay|Thr"><tbody id="race-body"></tbody></table></section><section><div class="sh"><h2>EIG-ROI Next Actions</h2><span class="m">program_id join</span></div><table data-h="Target|Decision|Action|EIG|ROI|Race|Reason"><tbody id="eig-body"></tbody></table></section></div>
<div class="grid2"><section><div class="sh"><h2>Posture Regressions</h2><span id="drift-pill"></span></div><div id="drift-kv" class="kv"></div><table data-h="Program|Origin|Order|Delta|Regressions|Probe"><tbody id="drift-body"></tbody></table></section><section><div class="sh"><h2>Vendors &amp; Blast Radius</h2><span id="blast-pill"></span></div><div id="blast-kv" class="kv"></div><table data-h="Program|Asset|Class|Sim|EV|Gates"><tbody id="blast-body"></tbody></table></section></div>
<div class="grid"><section><div class="sh"><h2>LeJEPA / Calibration</h2><span id="cal-pill"></span></div><div id="score-kv" class="kv"></div></section><section><div class="sh"><h2>Fleet e-BH FDR</h2><span id="fdr-pill"></span></div><div id="fdr-kv" class="kv"></div><table data-h="Rank|Program|Hypothesis|e-Val|p<=1/E"><tbody id="fdr-body"></tbody></table></section><section><div class="sh"><h2>Compliance Stress</h2><span id="stress-pill"></span></div><table data-h="Origin|Level|e-Val/Ville|RPS|Reason"><tbody id="stress-body"></tbody></table></section></div>
</div>
<div id="view-6" class="stack hidden" hidden>
<div class="grid"><section><div class="sh"><h2>RAM &amp; CRDT Shard</h2></div><div id="pod-kv" class="kv"></div></section><section><div class="sh"><h2>Work Queue</h2></div><div id="wq-kv" class="kv"></div></section><section><div class="sh"><h2>BehavioralGatekeeper</h2></div><div id="gk-kv" class="kv"></div></section></div>
<section><div class="sh"><h2>Tool Readiness</h2><span id="doc-pill"></span></div><div id="doc-probe-banner" class="pb hidden"></div><div id="doc-kv" class="kv"></div><table data-h="Tool|Category|Status|Fix Hint"><tbody id="doc-body"></tbody></table></section>
<section><div class="sh"><h2>Gatekeeper Receipt Log</h2><span id="gk-chain-pill"></span></div><table data-h="Seq|Verdict|Proposal|Receipt|Prev|Time (UTC)"><tbody id="rcpt-body"></tbody></table></section>
</div>
</main>
<script nonce="__LODESTONE_CSP_NONCE__">
const CSRF="__LODESTONE_CSRF_TOKEN__";
const READ_ONLY=__LODESTONE_READ_ONLY__;
const INITIAL_BOOT_ID="__LODESTONE_BOOT_ID__";
const $=id=>document.getElementById(id),D=document,M=Math,W=Date.now,E=encodeURIComponent,A=x=>x||[],L=s=>String(s||"").toLowerCase(),
rpsDrafts=Object.create(null),hC=Object.create(null),busy=new Set(),actM=new Map(),pg={prog:1,rank:1,find:1,l1:1,l2:1,l3:1,l4:1},pE={},
PM={normal:"Normal",throttle:"Throttled",preemptlowestev:"Preempt Low-EV",pauseandcheckpoint:"Paused (RAM)"},
FM={candidate:"Candidate",corroborated:"Corroborated",disputed_needs_human_review:"Disputed (Human Review)",pending_human_review:"Pending Human Review",transient_or_false_positive:"False Positive",suppressed_noise:"Suppressed Noise"},
CM={stage:"STAGE",scope:"SCOPE",chaos:"CHAOS",bridge:"BRIDGE",gatekeeper:"GK",oracle:"ORACLE",steer:"STEER",system:"SYS"},
el=(t,c,x)=>{const n=D.createElement(t);if(c)n.className=c;if(x!=null)n.textContent=String(x);return n;},
dv=(c,x)=>el("div",c,x),sp=(c,x)=>el("span",c,x),td=(c,x)=>el("td",c,x),
add=(p,...ks)=>{for(const k of ks)if(k)p.appendChild(k);return p;},
S=(id,t,c)=>{const e=$(id);e.textContent=t;if(c!==undefined)e.className=c;},
mkB=(c,t,fn,d)=>{const b=el("button",c,t);b.type="button";if(d)b.disabled=true;if(fn)b.onclick=fn;return b;},
opt=(s,v,t)=>{const o=el("option","",t??v);o.value=v;add(s,o);},
tg=(c,t)=>sp("t "+c,t),pl=(c,t)=>sp("p "+c,t),pTd=(c,t)=>add(td("nw"),pl(c,t)),N=(x,c)=>td((c?c+" ":"")+"nw",x),
okN=v=>typeof v==="number"&&isFinite(v),fN=(v,d)=>okN(v)?v.toFixed(d):"-",f1=v=>fN(v,1),f2=v=>fN(v,2),f3=v=>fN(v,3),f4=v=>fN(v,4),fx=v=>v.toFixed(1),
pct=v=>fN((v||0)*100,0)+"%",usd=v=>"$"+fN(v,0),hlC=v=>okN(v)?(v<12?"e":v<48?"w":"g"):"m",rC=u=>u>=85?"e":u>=75?"w":"g",rP=u=>u>=85?"err":u>=75?"warn":"ok",
pLbl=p=>PM[L(p).replace(/_/g,"")]||String(p||"-"),sH=h=>typeof h==="string"&&h.length>16?h.slice(0,16)+"..":(h||"-"),
tdH=(c,h)=>{const t=N(sH(h),c);if(h)t.title=h;return t;},
fIso=ts=>okN(ts)&&ts>0?new Date(ts*1000).toISOString().slice(0,19)+"Z":"-",
fHms=ts=>{const s=fIso(ts);return s.length>=19?s.slice(11,19):"--:--:--";},
fRel=d=>{const a=M.abs(d),u=a>=86400?fx(a/86400)+"d":a>=3600?fx(a/3600)+"h":M.max(1,M.round(a/60))+"m";return d<0?`expired ${u} ago`:`in ${u}`;},
vLbl=v=>!v?"-":typeof v==="string"?v:v.verdict?(v.reason?`${v.verdict} (${v.reason})`:v.verdict):String(v),
fVerb=v=>!v?"-":typeof v==="string"?v.toUpperCase():(v.other?String(v.other).toUpperCase():String(v)),
row=cs=>{const tr=el("tr");for(const x of cs)add(tr,x&&x.nodeType?x:Array.isArray(x)?td(x[0],x[1]):td("",x));return tr;},
eRow=(c,m)=>{const n=td("em",m);n.colSpan=c;return add(el("tr"),n);},
rKv=(id,rs)=>{const b=$(id);b.textContent="";for(const[k,v,c]of rs)add(b,dv("k",k),dv(c?"v "+c:"v",v));},
fillT=(id,xs,fn,msg="None.")=>{const tb=$(id);tb.textContent="";if(!xs.length){add(tb,eRow(tb.parentNode.rows[0]?.cells.length||9,msg));return;}for(const x of xs)add(tb,fn(x));},
kpi=(id,xs)=>{const b=$(id);b.textContent="";for(const[l,v,sub,c,tb]of xs)add(b,add(tb?mkB("kc","",()=>setTab(tb)):dv("kc"),sp("kl",l),sp("kvv "+c,v),sp("ksb",sub)));},
initPg=(k,fn)=>{const inf=sp("",0),p=mkB("sm","Prev",()=>{pg[k]--;if(sn)fn(sn);}),lbl=sp("","1/1"),n=mkB("sm","Next",()=>{pg[k]++;if(sn)fn(sn);});add($("pg-"+k),inf,add(dv("ar"),p,lbl,n));pE[k]={inf,p,lbl,n};},
pageOf=(k,xs,sz,ex)=>{const tp=M.max(1,M.ceil(xs.length/sz));pg[k]=M.min(tp,M.max(1,pg[k]));const st=(pg[k]-1)*sz,sl=xs.slice(st,st+sz),txt=(xs.length?`Showing ${st+1}–${st+sl.length} of ${xs.length}`:"Showing 0 of 0")+(ex||""),r=pE[k];r.inf.textContent=txt;r.lbl.textContent=`${pg[k]}/${tp}`;r.p.disabled=pg[k]<=1;r.n.disabled=pg[k]>=tp;return{sl,txt};},
toast=(m,t)=>{S("toast-msg",m);$("toast").className="toast "+(t||"");},clearToast=()=>{$("toast").className="toast hidden";},showBoot=m=>{S("boot-msg",m);$("boot-banner").className="bn";},
actB=(p,s,k,v,c)=>{for(const b of $(p).querySelectorAll(s))b.className=b.dataset[k]===v?c+" active":c;},
setTab=t=>{tab=String(t);actB("tab-bar",".tab","tab",tab,"tab");for(let i=1;i<=6;i++){const v=$("view-"+i),on=i==tab;v.className=on?"stack":"stack hidden";v.hidden=!on;}if(tab==="3"&&eP)lEgo(false);},
setSev=s=>{sF=s;actB("alert-filters",".fb","sev",sF,"sm fb");if(sn)rAl(sn);},setCat=c=>{aC=c;actB("act-filters",".fb","cat",aC,"sm fb");rAct(true);},
chkCsrf=(st,b)=>{if(st===403&&!ro&&L(b?.error).includes("csrf"))showBoot("Session CSRF expired — reload session.");},
platOf=id=>{const i=String(id||"").indexOf(":");return i>0?L(id.slice(0,i)):"other";},
aTab=k=>k==="finding_pending_human_review"||k==="collision_pivot_available"?"3":k==="high_ev_test_account_needed"?"4":k==="stuck_program"||k==="waf_backoff_storm"?"2":"6";
let tab="1",sF="actionable",aC="all",aP=false,aN=0,sn=null,ro=READ_ONLY,b0=INITIAL_BOOT_ID,disc=false,bRf=false,qRf=false,rSeq=0,aSeq=0,rTmr=null,sSeq=0,eP="",eSd="",eRq=0,eK="",eG="0";
function syncCtls(s){const pa=!!s?.meta?.paused;$("p-ro").className=ro?"p warn":"p warn hidden";$("btn-pause").disabled=ro||!s||pa||busy.has("btn-pause");$("btn-resume").disabled=ro||!s||!pa||busy.has("btn-resume");for(const id of ["btn-sync","btn-sync-off","btn-mute","btn-unmute"])$(id).disabled=ro||busy.has(id);$("mute-prog").disabled=$("mute-asset").disabled=ro;}
async function apiP(url,body,btn,cb){
if(ro){toast("UI is in --read-only mode.","warn");return false;}const id=btn?.id;if(id)busy.add(id);if(btn){btn._b=true;btn.disabled=true;}
try{const o={method:"POST",headers:{"X-Lodestone-Csrf":CSRF}};if(body!=null){o.headers["Content-Type"]="application/json";o.body=JSON.stringify(body);}const r=await fetch(url,o),b=await r.json().catch(()=>({}));return await cb(r,b);}
catch(e){toast("Network error: "+e,"err");return false;}
finally{if(id)busy.delete(id);if(btn){btn._b=false;btn.disabled=ro;}syncCtls(sn);}
}
const postAct=(p,body,btn,okFn)=>apiP(p,body,btn,async(r,b)=>{if(!r.ok){chkCsrf(r.status,b);toast(`${p} (${r.status}): ${b.error||"denied"}`,"err");return false;}toast(okFn?okFn(b):p+" ok","ok");await refresh();return true;}),
steer=(action,reason,btn)=>apiP("/api/steer",reason?{actor:"web-ui",action,reason}:{actor:"web-ui",action},btn,async(r,b)=>{const rh=b.receipt?sH(b.receipt.receipt_blake3):"-";if(r.status===200&&b.accepted){toast(`ALLOW [${vLbl(b.gatekeeper_verdict)}] ${b.message} | rcpt=${rh}`,"ok");await refresh();return true;}if(r.status===422){toast(`GK DENIED (422) [${vLbl(b.gatekeeper_verdict)}] ${b.message||""} | rcpt=${rh}`,"err");await refresh();return false;}chkCsrf(r.status,b);toast(`Steer (${r.status}): ${b.error||b.message||"forbidden"}`,"err");return false;}),
setAcc=(pid,a,n,ls,ex,rs,b)=>steer({action:"mark_test_accounts_provisioned",program_id:pid,asset_canonical:a,role_count:n,role_labels:ls,expires_at_unix:ex},rs,b);
function addAct(xs){
let n=0;for(const it of A(xs)){if(!it||typeof it!=="object")continue;const k=typeof it.seq==="number"&&it.seq>0?"s:"+it.seq:"e:"+(++sSeq);if(!actM.has(k))n++;actM.set(k,it);}
if(actM.size>250){const s=[...actM.entries()].sort((a,b)=>(b[1].ts_unix||0)-(a[1].ts_unix||0)||(b[1].seq||0)-(a[1].seq||0));actM.clear();for(const[k,v]of s.slice(0,220))actM.set(k,v);}
if(aP&&n>0){aN+=n;S("btn-act-pause",`Resume (+${aN})`);}else rAct(false);
}
function rAct(force){
if(aP&&!force)return;const all=[...actM.values()].sort((a,b)=>(b.ts_unix||0)-(a.ts_unix||0)||(b.seq||0)-(a.seq||0)),xs=aC==="all"?all:all.filter(x=>L(x.category||"system")===aC),bx=$("activity-list");
S("act-count",`Showing ${M.min(xs.length,120)} of ${all.length}`);bx.textContent="";
if(!xs.length){add(bx,dv("em",aC==="all"?"Waiting for live daemon activity...":`No activity in ${CM[aC]||aC}.`));return;}
for(const it of xs.slice(0,120)){const ts=sp("ats",fHms(it.ts_unix)),lv=L(it.level||"info"),lc=lv==="ok"?"ok":lv==="warn"?"warn":(lv==="err"||lv==="block")?"err":"acc";if(it.ts_unix)ts.title=fIso(it.ts_unix);add(bx,add(dv("al"),ts,tg(lc,lv.toUpperCase()),tg("m",CM[L(it.category||"system")]||"SYS"),it.program_id?tg("acc",it.program_id):null,it.target?tg("",it.target):null,sp("asm",it.summary||"-")));}
}
function rTop(s){
const{meta:m,watchdog:w,alert_counts:ac,overview:ov}=s,gk=s.gatekeeper_and_health.gatekeeper,t=gk.telemetry,trip=t.blocked_auto_submit>0||t.denied_scope>0||t.denied_taint>0||ov.tarpit_blocks>0||!gk.receipt_chain_valid;ro=READ_ONLY||!!m.read_only;
S("p-meta",`${m.profile} • ${m.shard_index}/${m.shard_total} • v${m.version}`);S("p-state",m.paused?"PAUSED":"ACTIVE","p "+(m.paused?"warn":"ok"));
S("p-ram",`RAM ${f1(w.usage_pct)}% (${pLbl(w.pressure)})`,"p "+rP(w.usage_pct));S("p-crit","CRIT "+ac.critical,"p btn "+(ac.critical?"err":""));S("p-warn","WARN "+ac.warn,"p btn "+(ac.warn?"warn":""));
S("p-rev","REVIEW "+ov.findings_pending_review,"p btn "+(ov.findings_pending_review?"err":"ok"));S("p-gk",!gk.receipt_chain_valid?"GK CHAIN ERR":trip?"GK TRIP":`GK OK (${t.total_evaluated})`,"p btn "+(trip?"err":"ok"));syncCtls(s);
}
function rOps(s){
const{overview:ov,watchdog:w,alert_counts:ac}=s,wq=ov.work_queue,pn=s.auth_lanes?.plan||{},tp=ov.total_programs_in_db||ov.programs_total||0,tf=ov.total_findings_in_db||ov.findings_pending_review||0,uN=A(pn.immediate_unauth).length,cN=A(pn.immediate_credentialed).length,rt=uN+cN,st=(wq.paused_backoff||0)+(wq.dead_letter||0);
S("ops-ts","Updated "+fIso(s.meta.generated_at_unix));
kpi("ops-kpi",[["Programs",tp,`${ov.programs_active} act • ${ov.programs_paused} pau`,tp?"a":"m","2"],["Active Targets",rt,`${uN} unauth • ${cN} cred • ${A(s.rankings).length} rnk`,rt?"g":"m","4"],["Queue R/F/S",`${wq.queued}/${wq.leased_or_running}/${st}`,`${wq.dead_letter} DL • ${wq.completed} done`,st?"w":"a","2"],["Pending Review",ov.findings_pending_review,`of ${tf} in DB • 0 auto`,ov.findings_pending_review?"e":"g","3"],["Alerts",ac.critical+ac.warn,`${ac.critical} crit • ${ac.warn} warn • ${ac.info} info`,ac.critical?"e":ac.warn?"w":"g","1"],["RAM %",f1(w.usage_pct)+"%",`${pLbl(w.pressure)} • ${w.active_children} child`,rC(w.usage_pct),"6"]]);
}
function rAl(s){
const list=$("alert-list"),xs=A(s.alerts).filter(a=>sF==="all"||(sF==="actionable"?(a.severity==="critical"||a.severity==="warn"):a.severity===sF));
list.textContent="";if(!xs.length){add(list,dv("em",`No ${sF} alerts.${sF==="actionable"&&s.alert_counts.info?` (${s.alert_counts.info} info hidden)`:""}`));return;}
for(const a of xs){const sv=a.severity,sc=sv==="critical"?"err":sv==="warn"?"warn":"acc",rw=dv("ai "+sv),rm=a.remediation;add(rw,add(dv("am"),add(dv("ar"),pl(sc,sv.toUpperCase()),pl("",a.kind),a.program_id?pl("acc",a.program_id):null,sp("at",a.title)),dv("ad",a.detail),rm?.cli_hint?dv("ac","$ "+rm.cli_hint):null));if(rm){const b=mkB("sm "+(sv==="critical"?"err":"acc"),rm.label);if(rm.steering_action){b.disabled=ro;b.onclick=()=>steer(rm.steering_action,"alert: "+a.kind,b);}else if(rm.key_hint==="p"){b.disabled=ro;b.onclick=()=>postAct("/api/pause",null,b,()=>"Daemon paused");}else b.onclick=()=>setTab(aTab(a.kind));add(rw,b);}add(list,rw);}
}
function mkPRow(p){
const tr=el("tr"),ns=dv("sub",""),mw=dv("cw"),sp0=pl("",""),hs=dv("e sub",""),fs=el("select"),ri=el("input","num"),rp=sp("m",""),tb=N(""),tq=N(""),tr0=N(""),te=N("");
tr.dataset.programId=p.program_id;for(const fm of "all|rare_corners_first|fresh_deltas_only|credentialed_only".split("|"))opt(fs,fm);
fs.onchange=()=>steer({action:"set_focus_mode",program_id:tr._p.program_id,mode:fs.value},null,fs);
ri.type="text";ri.inputMode="decimal";ri.dataset.rpsProg=p.program_id;ri.oninput=()=>{rpsDrafts[tr._p.program_id]=ri.value;};
const rb=mkB("sm","Set",async()=>{const pid=tr._p.program_id,raw=ri.value.trim(),v=Number(raw);if(!raw||!okN(v)||v<=0){toast("RPS cap must be > 0.","warn");return;}if(await steer({action:"set_rps_cap",program_id:pid,max_rps:v},null,rb))delete rpsDrafts[pid];}),
bp=mkB("sm","",()=>{const x=tr._p;steer({action:(x.paused||x.emergency_halted)?"resume_program":"pause_program",program_id:x.program_id},null,bp);}),
bb=mkB("sm acc","",()=>{const x=tr._p,on=x.priority_multiplier>=1.99&&x.pin_fast_lane;steer({action:"boost_priority",program_id:x.program_id,multiplier:on?1:2,pin_fast_lane:!on},null,bb);}),
bu=mkB("sm","Unstick",()=>steer({action:"unstick_program",program_id:tr._p.program_id,requeue_dead_letters:true,reset_backoff:true},null,bu)),
ba=mkB("sm ok","2R Ready",()=>setAcc(tr._p.program_id,null,2,["role_user_a","role_user_b"],null,null,ba)),
bh=mkB("sm err","Halt",()=>{const pid=tr._p.program_id,hc=hC[pid];if(hc&&W()<hc.u){clearTimeout(hc.t);delete hC[pid];bh.textContent="Halt";bh.className="sm err";steer({action:"emergency_halt_program",program_id:pid,reason:"operator halt"},null,bh);}else{if(hc)clearTimeout(hc.t);bh.textContent="Confirm Halt?";bh.className="sm err cf";hC[pid]={u:W()+4000,t:setTimeout(()=>{delete hC[pid];if(bh.isConnected){bh.textContent="Halt";bh.className="sm err";}},4000)};toast(`Click 'Confirm Halt?' within 4s to halt ${pid}.`,"warn");}});
add(tr,add(td(),dv("",p.program_id),ns,mw),add(td("nw"),sp0,hs),add(td(),fs),tb,add(td("nw"),add(dv("ar"),ri,rb,rp)),tq,tr0,te,add(td(),add(dv("ar"),bp,bb,bu,ba,bh)));
tr._r={ns,mw,sp0,hs,fs,tb,ri,rb,rp,tq,tr0,te,bp,bb,bu,ba,bh};return tr;
}
function patchPRow(tr,p){
tr._p=p;const r=tr._r,pid=p.program_id,ml=A(p.muted_assets),mk=(ro?"1:":"0:")+ml.join("|"),ae=D.activeElement,st=p.paused||p.emergency_halted,bst=p.priority_multiplier>=1.99&&p.pin_fast_lane,cf=hC[pid]&&W()<hC[pid].u;
r.ns.textContent=p.name+(p.offers_bounty?" [BOUNTY]":" [VDP]");
if(r.mw._k!==mk){r.mw._k=mk;r.mw.textContent="";for(const a of ml){const ch=mkB("ch",a+" ×",()=>steer({action:"mute_asset",program_id:pid,asset_canonical:a,muted:false},"unmute",ch),ro);ch.title="Unmute "+a;add(r.mw,ch);}}
r.sp0.textContent=p.emergency_halted?"HALTED":p.paused?"PAUSED":p.active?"ACTIVE":"INACTIVE";r.sp0.className="p "+(p.emergency_halted?"err":p.paused?"warn":p.active?"ok":"");
r.hs.textContent=p.halt_reason||"";r.hs.className=p.halt_reason?"e sub":"e sub hidden";r.fs.disabled=ro||!!r.fs._b;if(ae!==r.fs&&r.fs.value!==p.focus_mode)r.fs.value=p.focus_mode;
r.tb.textContent=`${f2(p.priority_multiplier)}x${p.pin_fast_lane?" [FL]":""}`;r.ri.disabled=r.rb.disabled=ro||!!r.rb._b;if(ae!==r.ri&&!(pid in rpsDrafts)){const w=f2(p.effective_rps_cap);if(r.ri.value!==w)r.ri.value=w;}
r.rp.textContent="/"+f1(p.policy_max_rps);r.tq.textContent=`${p.queued_count}/${p.backoff_count}/${p.dead_letter_count}${p.waf_throttled_hosts?` (WAF:${p.waf_throttled_hosts})`:""}`;r.tq.className="nw "+(p.dead_letter_count?"e":p.backoff_count?"w":"");
r.tr0.textContent=`${p.available_role_count}R${p.muted_asset_count?` (${p.muted_asset_count}m)`:""}`;r.te.textContent=f2(p.top_ev_per_pod_sec);
r.bp.textContent=st?"Resume":"Pause";r.bp.className="sm "+(st?"ok":"warn");r.bb.textContent=bst?"Reset 1x":"Boost 2x";
r.bh.textContent=cf?"Confirm Halt?":"Halt";r.bh.className=cf?"sm err cf":"sm err";for(const b of [r.bp,r.bb,r.bu,r.ba,r.bh])b.disabled=ro||!!b._b;
}
function rPg(s){
const ps=A(s.programs),pSel=$("prog-plat"),mSel=$("mute-prog"),pls=[...new Set(ps.map(p=>platOf(p.program_id)))].sort(),pk=pls.join("|"),ok=ps.map(p=>p.program_id).join("\n"),ae=D.activeElement;
if(pSel._k!==pk&&ae!==pSel){const c=pSel.value;pSel._k=pk;pSel.textContent="";opt(pSel,"all","All Platforms");for(const x of pls)opt(pSel,x);pSel.value=pls.includes(c)?c:"all";}
if(mSel._k!==ok&&ae!==mSel){const c=mSel.value;mSel._k=ok;mSel.textContent="";for(const p of ps)opt(mSel,p.program_id);if(c&&ps.some(p=>p.program_id===c))mSel.value=c;}
const q=L($("prog-search").value.trim()),pf=pSel.value,sf=$("prog-state").value,bf=$("prog-bounty").value,
filt=ps.filter(p=>(pf==="all"||platOf(p.program_id)===pf)&&(bf==="all"||(bf==="bounty"?p.offers_bounty:!p.offers_bounty))&&(sf==="all"||(sf==="active"?!p.paused&&!p.emergency_halted&&p.active:sf==="paused"?p.paused:sf==="halted"?p.emergency_halted:sf==="stuck"?(p.dead_letter_count||p.backoff_count):(p.priority_multiplier>=1.99||p.pin_fast_lane)))&&(!q||L(`${p.program_id} ${p.name} ${A(p.muted_assets).join(" ")}`).includes(q))),
{sl}=pageOf("prog",filt,25,` (${s.overview.total_programs_in_db||s.overview.programs_total||ps.length} total in DB)`),tb=$("prog-body");
if(!sl.length){tb.textContent="";add(tb,eRow(9,ps.length?"No matching programs.":"No programs loaded. Click Sync Scopes."));return;}
const ex=new Map(),keep=new Set(sl.map(p=>p.program_id));
for(const ch of [...tb.children]){const id=ch.dataset?.programId;if(id)ex.set(id,ch);else ch.remove();}
for(const[id,r]of ex)if(!keep.has(id))r.remove();
sl.forEach((p,i)=>{const tr=ex.get(p.program_id)||mkPRow(p);patchPRow(tr,p);if(tb.children[i]!==tr)tb.insertBefore(tr,tb.children[i]||null);});
}
function rR(s){
const xs=A(s.rankings);S("rank-cap",xs.length+" ranked");
fillT("rank-body",pageOf("rank",xs,15,"").sl,r=>{const{entry:e,rarity:ra}=r,tdR=add(td(),sp("v",f2(ra.rarity_multiplier)+"x "));for(const t of A(ra.rare_corner_reasons).slice(0,2))add(tdR,tg("",t));return row([e.program_id,e.asset_id,N(e.stage,"m"),N(f2(e.bandit_utility_per_pod_sec),"a"),tdR,N(`${f1(r.expected_steps)}/${pct(r.reachability_prob)}`),N("$"+f1(r.value_per_step_usd),"g"),N(e.allocation_slice,"m"),N(`${r.collision_verdict} (${pct(r.collision_prob)})`,r.collision_verdict==="high_collision_duplicate"?"e":r.collision_verdict==="partial_overlap"?"w":"g")]);});
}
const se=(t,a,x)=>{const n=D.createElementNS($("ego-svg").namespaceURI,t);for(const k in a)n.setAttribute(k,a[k]);if(x!=null)n.textContent=x;return n;},
sc=(x,y,r,s,w,f,d)=>se("circle",{cx:x,cy:y,r,fill:f||"none",stroke:s,"stroke-width":w,"stroke-dasharray":d||"none"}),
tx=(x,y,c,s)=>se("text",{x,y,class:c},s);
function rEgo(d){
const s=$("ego-svg"),ns=d.not_shown||{},N0=A(d.nodes),E0=A(d.edges),C="#38bdf8",K="#f87171",Y="#fbbf24",cp=[],cM={edges_clipped:"edges",frontier_clipped:"nodes",dangling_nodes:"dangling",temporal_filtered_edges:"temporal"};
S("ego-meta",`${N0.length}/${d.total_program_nodes}n ${E0.length}/${d.total_program_edges}e ${d.hops}h${eSd?" "+sH(eSd):""}`);
for(const k in cM)if(ns[k])cp.push(ns[k]+" "+cM[k]);
S("ego-clip",cp.length?"not_shown: "+cp.join(", "):"0 clipped","p "+(cp.length?"warn":"ok"));s.textContent="";
if(!N0.length){s.setAttribute("class","eg hidden");S("ego-empty",`No chain graph for ${d.program_id} yet.`,"em");return;}
S("ego-empty",E0.length?"":`No edges yet (${N0.length} node${N0.length>1?"s":""}).`,E0.length?"em hidden":"em");
s.setAttribute("class","eg");add(s,add(se("defs"),add(se("marker",{id:"ea",viewBox:"0 0 8 8",refX:7,refY:4,markerWidth:6,markerHeight:6,orient:"auto"}),se("path",{d:"M0,1L7,4L0,7Z",fill:C}))));
const R=[[42,32],[168,86],[268,114]],H=[[],[],[]],pos=new Map(),gE=se("g");for(const n of N0)H[M.min(2,n.hop||0)].push(n);
H.forEach((a,h)=>{const[rx,ry]=R[h],k=a.length,z=!h&&k<2;a.forEach((n,i)=>{const t=6.283*(i+(h>1?.5:0))/k-1.571;pos.set(n.node_id,[z?320:320+rx*M.cos(t),z?140:140+ry*M.sin(t)]);});});
for(const e of E0){const a=pos.get(e.source_id),b=pos.get(e.target_id);if(!a||!b)continue;const dx=b[0]-a[0],dy=b[1]-a[1],ds=M.hypot(dx,dy)||1,ux=dx/ds,uy=dy/ds,p=e.probability??.3;add(gE,add(se("line",{x1:fx(a[0]+ux*14),y1:fx(a[1]+uy*14),x2:fx(b[0]-ux*17),y2:fx(b[1]-uy*17),stroke:C,"stroke-width":fx(1+p*2.2),"stroke-opacity":f2(.35+p*.6),"marker-end":"url(#ea)"}),se("title",0,`${e.source_id}->${e.target_id} [${e.kind}] p=${f2(p)}`)));}
add(s,gE);
for(const n of N0){const[px,py]=pos.get(n.node_id),x=fx(px),y=fx(py),g=se("g",{class:"en"}),lb=n.label||n.canonical_key||n.node_id,rk=pct(n.marginal_risk),{is_seed:sd,is_sink:sk,is_choke_point:ck}=n;g.onclick=()=>{eSd=n.node_id;lEgo(1);};add(g,sk?sc(x,y,18,K,2):0,ck?sc(x,y,15,Y,1.8,0,"3 2"):0,sc(x,y,12,sd?C:sk?K:ck?Y:"#2c4469",sd?2.4:1.6,"#101929"),tx(x,fx(py+3),"ed",rk),tx(x,fx(py+26),"el",lb.length>20?lb.slice(0,19)+"..":lb),se("title",0,`${lb} [${n.kind}] h${n.hop}\nmarginal_risk=${rk} shapley_share=${pct(n.shapley_share)}${sd?" SEED":""}${ck?" CHOKE":""}${sk?" SINK":""}`));add(s,g);}
}
async function lEgo(f){
const pid=eP||$("ego-prog").value,h=$("ego-hops").value,dr=$("ego-dir").value,k=`${pid}|${h}|${dr}|${eSd}|${eG}`;
if(!pid){S("ego-meta","-");S("ego-clip","","p hidden");$("ego-svg").setAttribute("class","eg hidden");S("ego-empty","No programs loaded.","em");return;}
if(!f&&k===eK)return;eK=k;const seq=++eRq;S("ego-meta","Loading...");
try{const r=await fetch(`/api/graph/ego?program_id=${E(pid)}&hops=${h}&direction=${dr}${eSd?"&seeds="+E(eSd):""}`,{cache:"no-store"});if(seq!==eRq)return;r.ok?rEgo(await r.json()):S("ego-meta","HTTP "+r.status);}catch(_){if(seq===eRq)S("ego-meta","Unavailable");}
}
function rF(s){
const{hypotheses_and_collisions:hc,findings_review:fr,overview:ov}=s,cs=hc.chains_summary,sh=s.frontiers?.shapley_clusters||{},bnds=A(sh.root_cause_clusters?.bundles),cM=new Map(),all=A(fr.findings),q=L($("find-search").value.trim()),sf=$("find-sev").value;
for(const b of bnds){cM.set(b.primary_root_cause_finding_key,`Root (${f2(b.cluster_total_shapley_risk)})`);for(const x of A(b.subsumed_symptom_keys))cM.set(x,"Subsumed");}
S("cvd-pill",fr.cvd_ready?"CVD READY":"CVD DEGRADED","p "+(fr.cvd_ready?"ok":"warn"));
const filt=all.filter(f=>(sf==="all"||f.severity===sf)&&(!q||L(`${f.program_id} ${f.cwe_id||""} ${f.rule_id} ${f.target_url} ${f.title}`).includes(q))),{sl,txt}=pageOf("find",filt,25,` (${ov.total_findings_in_db||all.length} total in DB, ${ov.findings_pending_review} pending)`);
S("find-cap",txt);
fillT("find-body",sl,f=>{const sv=f.severity,or=f.oracle_receipt,dr=f.duplicate_risk,st=f.status,im=[];if(okN(f.cvss_score))im.push("CVSS "+fx(f.cvss_score));if(cM.has(f.finding_key))im.push(cM.get(f.finding_key));return row([pTd(sv==="critical"||sv==="high"?"err":sv==="medium"?"warn":"acc",sv.toUpperCase()),add(td(),dv("nw",f.cwe_id||"-"),dv("sub",f.rule_id)),add(td(),dv("",f.title),dv("sub",`${f.program_id} • ${f.target_url}`)),N(or?`${or.positive_passes}/${or.total_positive_attempts||3}${or.negative_control_rejected?" + Neg OK":" !Neg"}`:"Unverified",or?(or.positive_passes>=3&&or.negative_control_rejected&&or.scope_allowed?"g":"w"):"m"),N(dr?`${pct(dr.risk)} (${dr.prior_art_matches||0} prior)`:"Clear",dr?(dr.risk>=.7?"e":dr.risk>=.35?"w":"g"):"m"),im.join(" • ")||"-",N(FM[st]||st,st==="pending_human_review"||st==="disputed_needs_human_review"?"w":st==="corroborated"?"g":"m")]);},all.length?"No matching findings.":"No findings in review queue.");
const eSel=$("ego-prog"),ePs=[...new Set([...all.map(f=>f.program_id),...A(s.programs).map(p=>p.program_id),...A(hc.hypotheses).map(h=>h.program_id)].filter(Boolean))],ek=ePs.join("\n");
eG=`${all.length}:${cs.total_chains}`;
if(eSel._k!==ek&&D.activeElement!==eSel){eSel._k=ek;eSel.textContent="";if(!ePs.length)opt(eSel,"","No programs");else for(const p of ePs)opt(eSel,p);}
if(!ePs.includes(eP)){eP=ePs[0]||"";eSd="";eK="";}if(D.activeElement!==eSel&&eSel.value!==eP)eSel.value=eP;if(tab==="3")lEgo(false);
const pv=A(hc.collision_pivots),hy=A(hc.hypotheses);S("piv-count",pv.length+" collisions");
fillT("piv-body",pv,c=>{const ok=!!c.accepted_pivots?.length,top=ok?c.accepted_pivots[0]:null,b=mkB("sm acc","Force Pivot",()=>steer({action:"force_non_colliding_pivot",program_id:c.program_id,source_id:c.source_id},null,b),ro||!ok);if(!ok)b.title="No accepted non-colliding pivots available";return row([c.source_id,c.program_id,N(`${c.verdict} (${pct(c.collision_prob)})`,"w"),top?`${top.title} (${top.target_cwe||"-"})`:"none",add(td("nw"),b)]);});
S("shapley-pill",`${sh.total_self_duplicates_prevented||0} DUPS • ${bnds.length} BUNDLES`);
rKv("chain-kv",[["Chains",cs.total_chains],["Max Sink Risk",f1(cs.max_bayesian_sink_risk*100)+"%"],["Min-Cut Chokes",cs.min_cut_node_count],["Zero Auto-Submit",fr.zero_auto_submission_enforced,"g"]]);
fillT("shapley-body",bnds,b=>row([b.program_id,["a",b.primary_root_cause_finding_key],["m",A(b.subsumed_symptom_keys).join(", ")||"none"],N(b.self_duplicate_reports_prevented||0,b.self_duplicate_reports_prevented?"g":"m"),N(`${f3(b.cluster_total_shapley_risk)}/${f3(b.max_pair_synergy)}`)]));
S("hyp-cap",`Showing ${M.min(hy.length,50)} of ${hy.length}`);
fillT("hyp-body",hy.slice(0,50),h=>row([["m",h.id],h.program_id,h.target,N(h.vuln_class,"a"),N(h.state),N(f2(1/(1+M.exp(-h.log_odds)))),N(h.probe_budget_remaining)]));
}
function rS(s){
const{auth_lanes:al,overview:ov}=s,p=al.plan,wa=p.worker_allocation,now=s.meta?.generated_at_unix||M.floor(W()/1000),ss=A(al.sessions),q=L($("lane-search").value.trim()),fL=xs=>q?xs.filter(x=>L(`${x.program_id} ${x.asset_canonical} ${x.surface_kind||x.program_email_rule||""}`).includes(q)):xs,eigs=A(s.frontiers?.eig_policy_summary),anoms=[];
rKv("lane-kv",[["Owned/Seen",`${p.targets_owned_by_shard}/${p.targets_seen}`],["Other Shards",p.targets_skipped_other_shards],["Workers U/C/T",`${wa.unauth_workers}/${wa.credentialed_workers}/${wa.total_workers}`],["Auth-Wall Saved",p.wasted_auth_wall_probes_avoided,"g"],["Unlocked EV",usd(p.total_unlocked_ev_if_provisioned_usd),"a"],["Chaos Progs/Hash",`${ov.chaos.tracked_programs}/${ov.chaos.total_tracked_hashes}`]]);
S("sess-count",ss.length+" slots");
fillT("sess-body",ss,x=>{const exp=x.expires_at_unix,isE=exp!=null&&exp<=now,soon=!isE&&exp!=null&&(exp-now)<=86400,vh=x.verified_healthy,bR=mkB("sm warn","Remove",()=>{const na=L(x.asset_canonical?.trim()),sibs=ss.filter(y=>y.program_id===x.program_id&&L(y.asset_canonical?.trim())===na&&L(y.role_name)!==L(x.role_name)),rem=[],seen=new Set();for(const y of sibs){const k=L(y.role_name);if(!seen.has(k)){seen.add(k);rem.push(y.role_name);}}const re=sibs.find(y=>y.expires_at_unix!=null);setAcc(x.program_id,x.asset_canonical,rem.length,rem,re?.expires_at_unix??null,"remove "+x.role_name,bR);},ro);return row([x.program_id,x.asset_canonical||"*",N(x.role_name,"a"),["m",A(x.header_names).join(", ")||"-"],[exp==null?"m":isE?"e":soon?"w":"m",exp==null?"No expiry":`${fIso(exp)} (${fRel(exp-now)})`],N(isE?"EXPIRED":!vh?"UNVERIFIED":soon?"EXPIRING":"healthy",isE?"e":(!vh||soon)?"w":"g"),add(td("nw"),bR)]);});
const qR=x=>{const b1=mkB("sm acc","1R",()=>setAcc(x.program_id,x.asset_canonical,1,["role_user_a"],null,null,b1),ro),b2=mkB("sm ok","2R",()=>setAcc(x.program_id,x.asset_canonical,2,["role_user_a","role_user_b"],null,null,b2),ro);return row([x.program_id,x.asset_canonical,N(x.accounts_needed+"R"),["m",x.program_email_rule||"-"],N(usd(x.estimated_auth_ev_uplift_usd),"g"),add(td("nw"),add(dv("ar"),b1,b2))]);};
for(const[k,xs,lb,fn]of[["l1",A(p.immediate_unauth),"READY",x=>row([x.program_id,x.asset_canonical,["m",x.surface_kind],N(A(x.endpoints).length),N(usd(x.expected_ev_usd))])],["l2",A(p.immediate_credentialed),"READY",x=>row([x.program_id,x.asset_canonical,["m",x.surface_kind],N(`${x.available_auth_profiles}/${x.accounts_needed}${x.dual_role_ready?" [2R]":""}`,x.dual_role_ready?"g":"w"),N(usd(x.expected_ev_usd))])],["l3",A(p.self_service_account_queue),"QUEUED",qR],["l4",A(p.provisioned_account_wait_queue),"WAITING",qR]]){S(k+"-pill",`${xs.length} ${lb}`);fillT(k+"-body",pageOf(k,fL(xs),15,"").sl,fn);}
fillT("pol-roi-body",eigs,ep=>{const r=ep.test_account_roi||{},ts=A(r.tier_rankings),top=ts.find(t=>!t.already_provisioned)||ts[0]||null;for(const an of A(ep.anomalies))anoms.push([ep.target_id,an]);return row([ep.target_id,N(`${r.current_provisioned_roles||0}R${r.has_privileged_role?"+A":""}`),["a",r.recommended_next_tier||"none"],N(usd(r.total_unlockable_ev_usd),"g"),N(top?`${f1(top.marginal_roi_score)} (${top.unlocked_surface_count}s)`:"-"),N(top?f2(top.estimated_eig_bits_gain)+"b":"-","v")]);});
fillT("pol-anom-body",anoms,([tid,an])=>row([tid,pTd(an.kind==="privilege_inversion"?"err":"warn",an.kind),`${an.resource_template} [${fVerb(an.verb)}]`,["m",A(an.involved_roles).join(", ")],N(pct(an.confidence)),["a",an.recommended_action]]));
}
function rI(s){
const{race_summary:rc={},posture_regressions:dr={},blast_radius:bl={},eig_policy_summary:eigs=[],fdr_certificate:fdr=null,compliance_stress:st={}}=s.frontiers||{},
{scorecard:sc,lejepa_train_steps:lj}=s.gatekeeper_and_health,opps=A(bl.top_opportunities),ph=bl.portfolio_hhi||{},advs=A(st.active_advisories),mHl=rc.shortest_half_life_hours,hlT=okN(mHl)?f1(mHl)+"h":"-",nR=dr.total_regressions_detected||0,nB=dr.total_boiling_frog_alerts||0,nZ=rc.zombie_program_count||0,rMap={},rRows=[];
kpi("sota-kpi",[["Duplicate Race",hlT,`${rc.programs_evaluated||0} progs • ${nZ} zmb`,hlC(mHl)],["Posture Drift",nR+" regr",`${nB} bf • ${dr.tracked_origins||0} orig`,nB?"e":nR?"w":"g"],["Shared Vendors",opps.length+" opps",`HHI ${f3(ph.hhi)} • ${ph.distinct_vendors||0} vnd`,opps.length?"a":"m"],["EIG-ROI Plans",eigs.length,eigs.filter(x=>x.eig_decision?.decision==="execute_action").length+" exec • passive","a"],["e-BH / Stress",fdr?`${fdr.discovered_count}/${fdr.total_hypotheses}`:"0/0",advs.length+" adv",advs.length?"e":"g"],["Calibration",sc.auto_demoted?"DEMOTED":"HEALTHY",`LeJEPA ${lj} • ECE ${f3(sc.ece)}`,sc.auto_demoted?"w":"g"]]);
for(const a of A(rc.assessments)){rMap[a.program_id]=a;rRows.push([0,a]);}for(const z of A(rc.zombie_alerts))if(!rMap[z.program_id])rRows.push([1,z]);
S("race-pill",`${rc.programs_evaluated||0} PROGS • ${nZ} ZMB • HL ${hlT}`,"p "+(nZ?"warn":"acc"));
fillT("race-body",rRows,([z,x])=>{const lq=z?x:(x.liquidity||{}),v=lq.verdict||(z?"zombie_unresponsive":"active_responsive"),tdV=pTd(v==="zombie_unresponsive"?"err":v==="slow_sla_degraded"?"warn":"ok",v),tp=N(`${fN(lq.expected_triage_hours,0)}/${fN(lq.expected_payout_hours,0)}`,"m"),tf=lq.recommended_throttle_factor||1,th=N(pct(tf),tf<.99?"w":"g");if(lq.rationale)tdV.title=lq.rationale;return z?row([x.program_id,N("-","m"),N("-","m"),N("-","m"),tdV,tp,th]):row([x.program_id,N(f1(x.first_mover_half_life_hours),hlC(x.first_mover_half_life_hours)),N(pct(x.first_mover_survival)),N(f2(x.race_urgency_multiplier)+"x",x.race_urgency_multiplier>=1.8?"w":"a"),tdV,tp,th]);});
fillT("eig-body",eigs,({target_id:tid,program_id:pi,eig_decision:d={},top_action_rankings:ta})=>{const dt=d.decision||"optimal_stop",ex=dt==="execute_action",b=ex?(d.best||A(ta)[0]||null):null,rm=(pi&&rMap[pi])||rMap[tid]||null,rHl=rm&&okN(rm.first_mover_half_life_hours)?f1(rm.first_mover_half_life_hours)+"h":"-";return row([tid+(pi?` (${pi})`:""),pTd(ex?"ok":"m",dt),[b?"a":"m",b?b.action:"stop"],N(b?f3(b.eig_bits):f3(d.remaining_entropy_bits)),N(b?f1(b.eig_roi_usd_bits_per_step):f1(d.max_eig_roi),"g"),N(rm?`${f2(rm.race_urgency_multiplier)}x (${rHl})`:"-",rm?.race_urgency_multiplier>=1.8?"w":"m"),["m",d.reason||"-"]]);});
S("drift-pill",`${nR} REGR • ${nB} BF`,"p "+(nB?"err":nR?"warn":"ok"));rKv("drift-kv",[["Origins/Snaps",`${dr.tracked_origins||0}/${dr.total_snapshots_ingested||0}`],["Regr/BF",`${nR}/${nB}`,nB?"e":nR?"w":"g"]]);
fillT("drift-body",A(dr.recent_reports),r=>{const p0=r.previous_posture_score||0,p1=r.current_posture_score||0,dl=p1-p0,tdR=td();for(const g of A(r.regressions).slice(0,3))add(tdR,tg("warn",`${g.axis}:${g.code}`));if(r.boiling_frog_alert)add(tdR,tg("err","BF="+f2(r.boiling_frog_alert.ph_statistic)));if(!tdR.childNodes.length)tdR.textContent="none";return row([r.program_id,r.origin_key,pTd(r.lattice_order==="weaker"?"err":r.lattice_order==="incomparable"?"warn":"ok",r.lattice_order),N(`${f2(p0)}->${f2(p1)}`,dl<0?"e":dl>0?"g":"m"),tdR,["a",A(r.recommended_probes).slice(0,2).join(", ")||"-"]]);});
S("blast-pill",`${opps.length} OPPS • HHI ${f3(ph.hhi)}`,"p "+(bl.auto_submit_prohibited!==false?"ok":"err"));
rKv("blast-kv",[["Assets/Vendors",`${ph.total_assets||0}/${ph.distinct_vendors||0}`],["HHI/Eff",`${f4(ph.hhi)}/${f2(ph.effective_vendor_count)}`],["Top Vendors",A(ph.top_vendor_shares).slice(0,3).map(v=>`${v.vendor_key} (${pct(v.share)})`).join(", ")||"-"]]);
fillT("blast-body",opps,o=>{const tdG=td();for(const[ok,lb]of[[o.requires_target_scope_recheck,"SCOPE"],[o.requires_gatekeeper_approval,"GK"],[o.independent_oracle_required,"3x+1"],[o.auto_submit_prohibited,"0 AUTO"]])add(tdG,tg(ok?"ok":"err",lb));return row([o.target_program_id,o.target_asset_canonical,["a",o.finding_class],N(pct(o.idf_similarity)),N(usd(o.blast_ev_usd),"g"),tdG]);});
S("cal-pill",sc.auto_demoted?"AUTO-DEMOTED":"CALIBRATED","p "+(sc.auto_demoted?"warn":"ok"));
rKv("score-kv",[["Samples",sc.sample_count],["Brier/BSS",`${f4(sc.brier_score)}/${f4(sc.brier_skill_score)}`],["ECE",f4(sc.ece)],["CRC Threshold",sc.crc_threshold==null?"warmup":f4(sc.crc_threshold)],["CRC Alpha/Risk",`${f3(sc.crc_target_alpha)}/${f4(sc.crc_empirical_risk)}`],["LeJEPA Steps",lj],["STADS Saved(h)",f2(sc.pod_hours_saved)]]);
if(!fdr){S("fdr-pill","FDR IDLE","p");rKv("fdr-kv",[["Status","No e-BH runs"]]);fillT("fdr-body",[],x=>x);}
else{S("fdr-pill",`${fdr.discovered_count}/${fdr.total_hypotheses} @ <=${f3(fdr.guaranteed_fdr_upper_bound)}`,"p ok");rKv("fdr-kv",[["Alpha/Bound",`${f3(fdr.alpha_fdr)}/${f3(fdr.guaranteed_fdr_upper_bound)}`,"g"],["Found/E*",`${fdr.discovered_count}/${fdr.total_hypotheses} • ${f2(fdr.rejection_threshold_e)}`,"a"]]);fillT("fdr-body",A(fdr.selected_hypotheses).slice(0,25),d=>row([N(d.rank),d.program_id,["a",d.hypothesis_id],N(f2(d.e_value),"g"),N(f4(d.implied_p_upper_bound),"m")]));}
S("stress-pill",`${st.tracked_origins||0} ORIG • ${advs.length} ADV`,"p "+(advs.length?"err":"ok"));
fillT("stress-body",advs,a=>{const c=a.level==="throttle_required"?"err":a.level==="elevated_warn"?"warn":"ok";return row([a.origin_key,pTd(c,a.level),N(`${f1(a.e_value)}/${f1(a.ville_threshold)}`,c==="err"?"e":c==="warn"?"w":"g"),N(pct(a.recommended_rps_scale||1),"w"),["m",a.reason||"-"]]);},"All origins healthy.");
}
function rY(s){
const{meta:m,watchdog:w,overview:ov,gatekeeper_and_health:gh}=s,wq=ov.work_queue,gk=gh.gatekeeper,t=gk.telemetry,d=gh.doctor,
prb=!!d.probing,deg=A(d.degraded_items),rr=d.recon_ready,rt0=d.recon_total,er=d.ecosystem_ready,et0=d.ecosystem_total,cr=d.cvd_ready,cu=d.cached_at_unix,rt=rt0||17,et=et0||11,allOk=!prb&&!deg.length&&cr&&rr===rt0&&er===et0,pMsg=`Probing ${rt} recon & ${et} sibling tools in background...`,
oa=A(d.optional_adapters),oaT=oa.length?oa.map(a=>`${a.name}: ${a.installed?"installed":(a.note||"optional — offline HAR 1.2 ready")}`).join(" • "):"blood-browser: optional — offline HAR 1.2 ready";
rKv("pod-kv",[["Profile/Shard",`${m.profile} • ${m.shard_index}/${m.shard_total}`],["RAM",`${f1(w.usage_pct)}% (${pLbl(w.pressure)})`,rC(w.usage_pct)],["Paused/WAL",`${w.spawns_paused}/${w.wal_truncated}`],["Active Children",w.active_children],["Tarpit Blocks",ov.tarpit_blocks,ov.tarpit_blocks?"e":"g"],["RO/Boot ID",`${m.read_only}/${sH(m.boot_id)}`]]);
rKv("wq-kv",[["Queued/Leased",`${wq.queued}/${wq.leased_or_running}`],["Backoff/Dead",`${wq.paused_backoff}/${wq.dead_letter}`,wq.dead_letter?"e":wq.paused_backoff?"w":"g"],["Completed",wq.completed],["Programs DB/A/P",`${ov.total_programs_in_db||ov.programs_total}/${ov.programs_active}/${ov.programs_paused}`],["Findings DB/P",`${ov.total_findings_in_db||ov.findings_pending_review}/${ov.findings_pending_review}`],["STADS Saved(h)",f2(ov.pod_hours_saved)]]);
rKv("gk-kv",[["Chain",gk.receipt_chain_valid?"VERIFIED":"INVALID",gk.receipt_chain_valid?"g":"e"],["Eval/Allow",`${t.total_evaluated}/${t.allowed}`],["Denied S/T",`${t.denied_scope}/${t.denied_taint}`,(t.denied_scope+t.denied_taint)?"e":"g"],["Loops/Budget",`${t.rerouted_loops}/${t.halted_budget}`],["Blocked Auto",t.blocked_auto_submit,t.blocked_auto_submit?"e":"g"],["ZeroAuto/LLM",`${gk.policy.enforce_zero_auto_submit}/${gk.policy.allow_llm_override}`,"g"],["Head",sH(t.chain_head_blake3)]]);
S("doc-pill",prb?"PROBING":allOk?"ALL READY":deg.length+" DEGRADED","p "+(prb?"acc":allOk?"ok":"warn"));S("doc-probe-banner",pMsg,prb?"pb":"pb hidden");
rKv("doc-kv",[["Recon",prb?`Probing (${rr}/${rt})`:`${rr}/${rt}`],["Siblings",prb?`Probing (${er}/${et})`:`${er}/${et}`],["CVD",prb?"probing...":cr?"ready":"degraded",prb?"a":cr?"g":"w"],["Optional SPA Engine",oaT,oa.some(a=>a.installed)?"g":"m"],["Degraded",prb?"probing...":deg.length],["Last Checked (UTC)",prb||!cu?"Probing...":fIso(cu)]]);
fillT("doc-body",prb?[]:deg,d=>row([N(d.name),N(d.category,"m"),["w",d.status],["a",d.remediation_hint]]),prb?pMsg:allOk?"All recon, siblings, and CVD tools ready.":`0 degraded (${rr}/${rt} recon, ${er}/${et} siblings).`);
S("gk-chain-pill",gk.receipt_chain_valid?"BLAKE3 CHAIN VERIFIED":"BLAKE3 CHAIN INVALID","p "+(gk.receipt_chain_valid?"ok":"err"));
fillT("rcpt-body",A(gk.recent_receipts).slice().reverse(),r=>{const vl=vLbl(r.verdict);return row([N(r.seq),N(vl,vl==="allow"?"g":"e"),tdH("m",r.proposal_blake3),tdH("a",r.receipt_blake3),tdH("m",r.prev_receipt_blake3),N(fIso(r.timestamp_unix),"m")]);});
}
async function refresh(){
if(bRf){qRf=true;return;}bRf=true;const seq=++rSeq;
try{const r=await fetch("/api/control-plane",{cache:"no-store"});if(!r.ok){disc=true;S("p-state","DISCONNECTED","p err");toast("Control-plane HTTP "+r.status,"err");return;}const s=await r.json();if(seq<aSeq)return;aSeq=seq;if(s.meta?.boot_id){if(b0&&s.meta.boot_id!==b0)showBoot("Server restarted — reload session to refresh CSRF.");else if(!b0)b0=s.meta.boot_id;}if(disc){disc=false;clearToast();}sn=s;addAct(s.recent_activity);rTop(s);rOps(s);rAl(s);rPg(s);rR(s);rF(s);rS(s);rI(s);rY(s);}
catch(_){disc=true;S("p-state","DISCONNECTED","p err");toast("Backend disconnected — retrying...","err");}
finally{bRf=false;if(qRf){qRf=false;refresh();}}
}
const sRf=ms=>{if(!rTmr)rTmr=setTimeout(()=>{rTmr=null;refresh();},ms);},tabId=M.random().toString(36).slice(2)+"-"+W(),bc=typeof BroadcastChannel!=="undefined"?new BroadcastChannel("lodestone_sse_"+location.host):null,bcP=m=>bc&&bc.postMessage(Object.assign({id:tabId},m)),setSse=(l,c)=>{sseSt=l;S("sse-pill",l,"p "+c);S("p-sse",l,"p btn "+c);},cSse=()=>{if(reT){clearTimeout(reT);reT=null;}if(es){try{es.close();}catch(_){}es=null;}};
let lead=false,es=null,sseSt="CONNECTING",beat=0,bk=1500,reT=null;
function onSse(raw){try{const o=JSON.parse(raw);if(o.kind==="activity"&&o.payload&&typeof o.payload==="object"){addAct([o.payload]);sRf(1200);return;}if(["steer","status","scope_sync","chaos_sync","fast_track","cycle","doctor_ready"].includes(o.kind)){sRf(350);return;}addAct([{seq:0,ts_unix:o.timestamp_unix||M.floor(W()/1000),level:"info",category:"system",summary:`[${o.kind||"event"}] ${o.message||""}`}]);}catch(_){}}
function oSse(){
if(D.hidden||!lead||es)return;setSse("CONNECTING","acc");const s=new EventSource("/api/events");es=s;
s.onopen=()=>{if(es!==s)return;bk=1500;setSse("LIVE SSE","ok");bcP({t:"hb",s:"LIVE SSE"});};
s.onmessage=e=>{if(es!==s)return;onSse(e.data);bcP({t:"ev",d:e.data});};
s.onerror=()=>{if(es!==s)return;if(s.readyState===EventSource.CLOSED){cSse();setSse("SSE DISCONNECTED","err");bcP({t:"hb",s:"SSE DISCONNECTED"});const w=bk;bk=M.min(30000,M.round(bk*1.8));if(!D.hidden&&lead)reT=setTimeout(()=>{reT=null;oSse();},w);}else setSse("RECONNECTING","warn");};
}
const claim=()=>{if(!D.hidden){lead=true;bcP({t:"cl"});oSse();}},resign=()=>{const w=lead;lead=false;cSse();if(w)bcP({t:"rs"});};
if(bc){bc.onmessage=e=>{const m=e.data,t=m?.t;if(!t||m.id===tabId)return;if(t==="who"&&lead)bcP({t:"hb",s:sseSt});else if(t==="hb"){beat=W();if(lead&&m.id<tabId){lead=false;cSse();}if(!lead)setSse(m.s==="LIVE SSE"?"SSE SHARED":m.s,m.s==="LIVE SSE"?"ok":"warn");}else if(t==="cl"){beat=W();if(lead&&m.id<tabId){lead=false;cSse();setSse("SSE SHARED","ok");}}else if(t==="ev"){beat=W();onSse(m.d);}else if(t==="rs"){beat=0;if(!D.hidden)setTimeout(()=>{if(!lead&&W()-beat>250)claim();},80+M.floor(M.random()*120));}};if(!D.hidden)bcP({t:"who"});}
setInterval(()=>{if(D.hidden)return;if(lead){bcP({t:"hb",s:sseSt});if(!es&&!reT)oSse();}else if(W()-beat>3500)claim();},2000);
D.addEventListener("visibilitychange",()=>{if(D.hidden){resign();setSse("SSE PAUSED","m");}else{refresh();setTimeout(()=>{if(!D.hidden&&!lead&&W()-beat>800)claim();},250);}});
window.addEventListener("pagehide",resign);window.addEventListener("beforeunload",resign);
if(!D.hidden)setTimeout(()=>{if(!D.hidden&&!lead&&W()-beat>350)claim();},380);
for(const tb of D.querySelectorAll("table[data-h]")){const w=dv("table-wrap"),th=el("thead"),tr=el("tr"),pk=tb.dataset.pg;for(const h of tb.dataset.h.split("|"))add(tr,el("th","",h));tb.insertBefore(add(th,tr),tb.firstChild);tb.parentNode.insertBefore(w,tb);add(w,tb);if(pk){const d=dv("pg");d.id="pg-"+pk;w.after(d);}}
for(const sl of D.querySelectorAll("select[data-o]"))for(const it of sl.dataset.o.split("|")){const[v,l]=it.split(":");opt(sl,v,l);}
const mkF=(p,k,s,fn)=>{let i=0;for(const it of s.split("|")){const[v,l]=it.split(":"),b=mkB("sm fb"+(!i++?" active":""),l,()=>fn(v));b.dataset[k]=v;add($(p),b);}};
mkF("act-filters","cat","all:All|stage:STAGE|scope:SCOPE|chaos:CHAOS|bridge:BRIDGE|gatekeeper:GK|oracle:ORACLE|steer:STEER|system:SYS",setCat);
mkF("alert-filters","sev","actionable:Actionable|critical:Critical|warn:Warn|all:All",setSev);
initPg("prog",rPg);initPg("rank",rR);initPg("find",rF);for(const k of ["l1","l2","l3","l4"])initPg(k,rS);
const fSync=(m,b)=>`${m} sync: ${b.programs_synced||0} programs, ${b.delta_events_emitted||0} deltas, ${b.work_units_cancelled||0} cancelled (${A(b.connectors_used).join(", ")||"none"})`,doMute=(muted,btn)=>{const pid=$("mute-prog").value,a=$("mute-asset").value.trim();if(!pid||!a){toast("Select program & asset.","warn");return;}steer({action:"mute_asset",program_id:pid,asset_canonical:a,muted},null,btn);};
for(const[id,f]of[["btn-pause",b=>postAct("/api/pause",null,b,()=>"Daemon paused")],["btn-resume",b=>postAct("/api/resume",null,b,()=>"Daemon resumed")],["btn-sync",b=>postAct("/api/sync/trigger",{offline_only:false},b,x=>fSync("Online",x))],["btn-sync-off",b=>postAct("/api/sync/trigger",{offline_only:true},b,x=>fSync("Offline",x))],["btn-refresh",()=>{refresh();if(tab==="3"&&eP)lEgo(true);}],["btn-reload-session",()=>location.reload()],["toast-x",clearToast],["p-crit",()=>{setTab("1");setSev("critical");}],["p-warn",()=>{setTab("1");setSev("warn");}],["p-rev",()=>setTab("3")],["p-gk",()=>setTab("6")],["p-sse",()=>{if(!D.hidden){bk=1500;cSse();claim();}}],["btn-act-pause",()=>{aP=!aP;if(!aP){aN=0;S("btn-act-pause","Pause Scroll");rAct(true);}else S("btn-act-pause","Resume Scroll");}],["btn-mute",b=>doMute(true,b)],["btn-unmute",b=>doMute(false,b)],["btn-ego-reset",()=>{eSd="";$("ego-hops").value="1";$("ego-dir").value="both";lEgo(true);}]]){const b=$(id);b.onclick=()=>f(b);}
$("ego-prog").onchange=()=>{eP=$("ego-prog").value;eSd="";lEgo(true);};$("ego-hops").onchange=$("ego-dir").onchange=()=>lEgo(true);
for(const b of $("tab-bar").querySelectorAll(".tab"))b.onclick=()=>setTab(b.dataset.tab);
for(const id of ["prog-search","prog-plat","prog-state","prog-bounty"])$(id).addEventListener(id==="prog-search"?"input":"change",()=>{pg.prog=1;if(sn)rPg(sn);});
$("find-search").oninput=$("find-sev").onchange=()=>{pg.find=1;if(sn)rF(sn);};
$("lane-search").oninput=()=>{pg.l1=pg.l2=pg.l3=pg.l4=1;if(sn)rS(sn);};
D.addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;if(e.key==="Escape"){clearToast();return;}if(["INPUT","SELECT","TEXTAREA"].includes(e.target?.tagName))return;if(["1","2","3","4","5","6"].includes(e.key))setTab(e.key);else if(e.key==="r"||e.key==="R"){refresh();if(tab==="3"&&eP)lEgo(true);}});
syncCtls(null);refresh();setInterval(()=>{if(!D.hidden)refresh();},5000);
</script>
</body>
</html>"##;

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
        let Ok(contents) =
            crate::config::read_regular_file_utf8_bounded(&self.path, 256, "ui-session.csrf")
        else {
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
    let Some((_, port_opt)) = parse_allowed_loopback_host_for_ip(rest, Some(bound_addr.ip()))
    else {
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
    let host_ok = host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || matches_bound_v4;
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

#[derive(Debug, Default, Deserialize)]
struct EgoGraphQueryParams {
    #[serde(default)]
    program_id: Option<String>,
    #[serde(default)]
    seeds: Option<String>,
    #[serde(default)]
    hops: Option<u8>,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    edge_kinds: Option<String>,
    #[serde(default)]
    limit_nodes: Option<usize>,
    #[serde(default)]
    limit_edges: Option<usize>,
    #[serde(default)]
    as_of_unix: Option<i64>,
}

fn parse_ego_direction(raw: &str) -> Result<EgoDirection, &'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "both" => Ok(EgoDirection::Both),
        "out" => Ok(EgoDirection::Out),
        "in" => Ok(EgoDirection::In),
        _ => Err("invalid direction (expected both, out, or in)"),
    }
}

fn parse_csv_bounded(raw: Option<&str>, max_items: usize) -> Vec<String> {
    raw.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .take(max_items)
            .map(str::to_owned)
            .collect()
    })
    .unwrap_or_default()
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
    let boot_id_safe: String = ui
        .daemon
        .boot_id()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let body = DASHBOARD_HTML_TEMPLATE
        .replace("__LODESTONE_CSP_NONCE__", &nonce)
        .replace("__LODESTONE_CSRF_TOKEN__", embedded_csrf)
        .replace(
            "__LODESTONE_READ_ONLY__",
            if ui.read_only { "true" } else { "false" },
        )
        .replace("__LODESTONE_BOOT_ID__", &boot_id_safe);
    let mut resp = Html(body).into_response();
    apply_security_headers(resp.headers_mut(), Some(&nonce));
    resp
}

async fn handle_favicon() -> Response {
    let mut resp = StatusCode::NO_CONTENT.into_response();
    apply_security_headers(resp.headers_mut(), None);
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
        "boot_id": ui.daemon.boot_id(),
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

async fn handle_graph_ego(
    State(ui): State<UiAppState>,
    query: Result<Query<EgoGraphQueryParams>, QueryRejection>,
) -> Response {
    let params = match query {
        Ok(Query(q)) => q,
        Err(err) => {
            return scrubbed_error_json(
                StatusCode::BAD_REQUEST,
                &format!("invalid graph ego query: {err}"),
            );
        }
    };
    let Some(program_id) = params
        .program_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
    else {
        return json_with_headers(
            StatusCode::BAD_REQUEST,
            &serde_json::json!({"error": "missing required query parameter `program_id`"}),
        );
    };
    let direction = match params
        .direction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => match parse_ego_direction(raw) {
            Ok(dir) => dir,
            Err(msg) => {
                return json_with_headers(
                    StatusCode::BAD_REQUEST,
                    &serde_json::json!({"error": msg}),
                );
            }
        },
        None => EgoDirection::Both,
    };
    let ego_query = EgoQuery {
        program_id,
        seeds: parse_csv_bounded(params.seeds.as_deref(), 64),
        hops: params.hops.unwrap_or(1).clamp(1, 2),
        direction,
        edge_kinds: parse_csv_bounded(params.edge_kinds.as_deref(), 32),
        limit_nodes: params.limit_nodes.unwrap_or(32).clamp(1, 128),
        limit_edges: params.limit_edges.unwrap_or(64).clamp(1, 256),
        as_of_unix: params.as_of_unix,
    };
    match ui.daemon.chain_ego_neighborhood(&ego_query).await {
        Ok(graph) => json_with_headers(StatusCode::OK, &graph),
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
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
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
        .route("/favicon.ico", get(handle_favicon))
        .route("/api/status", get(handle_status))
        .route("/api/scorecard", get(handle_scorecard))
        .route("/api/rankings", get(handle_rankings))
        .route("/api/hypotheses", get(handle_hypotheses))
        .route("/api/findings", get(handle_findings))
        .route("/api/control-plane", get(handle_control_plane))
        .route("/api/frontiers", get(handle_frontiers))
        .route("/api/graph/ego", get(handle_graph_ego))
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
        assert!(DASHBOARD_HTML_TEMPLATE.contains("<link rel=\"icon\" href=\"data:,\">"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("<style nonce=\"__LODESTONE_CSP_NONCE__\">"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("<script nonce=\"__LODESTONE_CSP_NONCE__\">"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("const READ_ONLY=__LODESTONE_READ_ONLY__;"));
        assert!(
            DASHBOARD_HTML_TEMPLATE.contains("const INITIAL_BOOT_ID=\"__LODESTONE_BOOT_ID__\";")
        );
        // #385 #1: `.hidden{display:none!important}` MUST appear AFTER `.stack{` so tab switching works!
        let stack_pos = DASHBOARD_HTML_TEMPLATE
            .find(".stack{")
            .expect("missing .stack CSS rule");
        let hidden_pos = DASHBOARD_HTML_TEMPLATE
            .find(".hidden{display:none!important}")
            .expect("missing .hidden{display:none!important} CSS rule");
        assert!(
            hidden_pos > stack_pos,
            ".hidden{{display:none!important}} must appear after .stack in CSS"
        );
        assert!(DASHBOARD_HTML_TEMPLATE.contains("[hidden]{display:none!important}"));
        for tab in [
            "1 Live Ops",
            "2 Targets &amp; Steer",
            "3 Findings &amp; Proof",
            "4 Scope &amp; Recon",
            "5 Intel &amp; Scoring",
            "6 System &amp; Tools",
        ] {
            assert!(
                DASHBOARD_HTML_TEMPLATE.contains(tab),
                "missing expected tab `{tab}`"
            );
        }
        for marker in [
            "id=\"ops-kpi\"",
            "id=\"activity-list\"",
            "id=\"act-filters\"",
            "id=\"btn-act-pause\"",
            "id=\"boot-banner\"",
            "id=\"prog-search\"",
            "id=\"prog-plat\"",
            "id=\"prog-state\"",
            "id=\"prog-bounty\"",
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
            "id=\"doc-probe-banner\"",
            "id=\"ego-svg\"",
            "id=\"ego-prog\"",
            "id=\"ego-hops\"",
            "id=\"ego-dir\"",
            "id=\"btn-ego-reset\"",
            "id=\"ego-clip\"",
            "/api/graph/ego",
            "createElementNS",
            "optional_adapters",
            "blood-browser",
            "BroadcastChannel",
            "inputMode=\"decimal\"",
            "Confirm Halt?",
            "rpsDrafts",
            "dataset.rpsProg",
        ] {
            assert!(
                DASHBOARD_HTML_TEMPLATE.contains(marker),
                "missing expected Live Ops UI marker `{marker}`"
            );
        }
        // #385 #13: never silently coerce 0/empty RPS to 0.5
        assert!(!DASHBOARD_HTML_TEMPLATE.contains("parseFloat(rIn.value)||0.5"));
        // #426 P0: SVGElement.className is a read-only SVGAnimatedString; #ego-svg must use setAttribute("class", ...)
        assert!(!DASHBOARD_HTML_TEMPLATE.contains("$(\"ego-svg\").className="));
        assert!(!DASHBOARD_HTML_TEMPLATE.contains("s.className=\"eg"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("setAttribute(\"class\",\"eg\")"));
        assert!(DASHBOARD_HTML_TEMPLATE.contains("setAttribute(\"class\",\"eg hidden\")"));
    }

    #[tokio::test]
    async fn ui_graph_ego_endpoint_isolation_validation_and_schema() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");

        let prog_a = sample_program("hackerone:ego-alpha", "egoalpha.example");
        let prog_b = sample_program("hackerone:ego-beta", "egobeta.example");
        daemon
            .store
            .scope_snapshot_swap(prog_a, vec![], vec![])
            .await
            .expect("swap a");
        daemon
            .store
            .scope_snapshot_swap(prog_b, vec![], vec![])
            .await
            .expect("swap b");

        let now = now_unix_secs();
        let mk_finding = |key: &str, pid: &str, url: &str, title: &str, cwe: &str| Finding {
            finding_key: key.to_owned(),
            program_id: pid.to_owned(),
            platform: Platform::HackerOne,
            target_url: url.to_owned(),
            rule_id: "rule-ego".to_owned(),
            matcher_name: "default".to_owned(),
            title: title.to_owned(),
            severity: FindingSeverity::High,
            status: FindingStatus::PendingHumanReview,
            cwe_id: Some(cwe.to_owned()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.1),
            redacted_evidence: "redacted".to_owned(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: now - 60,
            last_seen_unix: now,
        };
        daemon
            .store
            .insert_finding_dedupe(mk_finding(
                "fk_ego_a1",
                "hackerone:ego-alpha",
                "https://api.egoalpha.example/v1/users",
                "Alpha IDOR Account Read",
                "CWE-639",
            ))
            .await
            .expect("insert a1");
        daemon
            .store
            .insert_finding_dedupe(mk_finding(
                "fk_ego_b1",
                "hackerone:ego-beta",
                "https://admin.egobeta.example/internal",
                "Beta Isolated Admin SSRF",
                "CWE-918",
            ))
            .await
            .expect("insert b1");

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
            Duration::from_secs(10),
            "lodestone-ui-ego-test/0.1",
            true,
        )
        .expect("client");

        // 1. Missing or blank program_id -> 400 BAD_REQUEST with security headers.
        for bad_q in [
            "",
            "?program_id=%20%20",
            "?program_id=hackerone:ego-alpha&direction=sideways",
        ] {
            let resp = client
                .get(&format!("{base}/api/graph/ego{bad_q}"))
                .unwrap()
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "query `{bad_q}`");
            assert_eq!(
                resp.headers().get(header::CACHE_CONTROL).unwrap(),
                "no-store"
            );
            assert_eq!(
                resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
                "nosniff"
            );
        }

        // 2. Valid program_id returns EgoGraphResponse JSON with security headers & zero cross-program leakage.
        let resp_a = client
            .get(&format!(
                "{base}/api/graph/ego?program_id=hackerone:ego-alpha&hops=2&direction=both&limit_nodes=32&limit_edges=64"
            ))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(resp_a.status(), StatusCode::OK);
        assert_eq!(
            resp_a.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );
        assert_eq!(
            resp_a.headers().get(header::X_FRAME_OPTIONS).unwrap(),
            "DENY"
        );
        let ego_a: lodestone_evidence::EgoGraphResponse = resp_a.json().await.expect("ego_a json");
        assert_eq!(ego_a.program_id, "hackerone:ego-alpha");
        assert_eq!(ego_a.hops, 2);
        assert!(!ego_a.nodes.is_empty(), "ego_a should contain nodes");
        assert!(ego_a
            .nodes
            .iter()
            .all(|n| !n.canonical_key.contains("egobeta") && !n.label.contains("egobeta")));

        // 3. Fetch Program B node_id, then request Program A seeded with Program B's node -> strict isolation (`dangling_nodes == 1`, 0 nodes)!
        let ego_b: lodestone_evidence::EgoGraphResponse = client
            .get(&format!(
                "{base}/api/graph/ego?program_id=hackerone:ego-beta&hops=1&direction=out"
            ))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .expect("ego_b json");
        assert!(!ego_b.nodes.is_empty());
        let beta_node_id = &ego_b.nodes[0].node_id;

        let cross: lodestone_evidence::EgoGraphResponse = client
            .get(&format!(
                "{base}/api/graph/ego?program_id=hackerone:ego-alpha&seeds={beta_node_id}&hops=2&direction=in&as_of_unix={now}"
            ))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .expect("cross json");
        assert_eq!(cross.program_id, "hackerone:ego-alpha");
        assert_eq!(cross.as_of_unix, Some(now));
        assert!(
            cross.nodes.is_empty(),
            "cross-program seed must yield 0 nodes"
        );
        assert_eq!(cross.not_shown.dangling_nodes, 1);

        handle.shutdown().await;
        daemon.graceful_shutdown().await.expect("shutdown");
    }

    #[tokio::test]
    async fn ui_favicon_boot_id_read_only_injection_and_sse_no_buffering() {
        let dir = tempdir().expect("tempdir");
        let mut cfg = LodestoneConfig::for_profile(PodProfile::Small2Gb);
        cfg.data_dir = dir.path().to_path_buf();
        let daemon = DaemonState::open(cfg).await.expect("open");
        let client = build_feed_http_client(
            ["127.0.0.1"],
            Duration::from_secs(10),
            "lodestone-ui-zero-bs-test/0.1",
            true,
        )
        .expect("client");

        // 1. Read-write server: READ_ONLY=false, boot_id injected & exposed, /favicon.ico 204, SSE X-Accel-Buffering: no.
        let rw = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            false,
            CancellationToken::new(),
        )
        .await
        .expect("start rw");
        let base = format!("http://127.0.0.1:{}", rw.local_addr().port());

        let idx_html = client
            .get(&format!("{base}/"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(idx_html.contains("const READ_ONLY=false;"));
        assert!(idx_html.contains(&format!("const INITIAL_BOOT_ID=\"{}\";", daemon.boot_id())));
        assert!(!idx_html.contains("__LODESTONE_READ_ONLY__"));
        assert!(!idx_html.contains("__LODESTONE_BOOT_ID__"));

        let fav = client
            .get(&format!("{base}/favicon.ico"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(fav.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            fav.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
            "nosniff"
        );
        assert_eq!(fav.headers().get(header::X_FRAME_OPTIONS).unwrap(), "DENY");

        let status_json: serde_json::Value = client
            .get(&format!("{base}/api/status"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            status_json["boot_id"].as_str(),
            Some(daemon.boot_id()),
            "/api/status must expose boot_id"
        );

        let cp_snap: ControlPlaneSnapshot = client
            .get(&format!("{base}/api/control-plane"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cp_snap.meta.boot_id, daemon.boot_id());

        let sse = client
            .get(&format!("{base}/api/events"))
            .unwrap()
            .send()
            .await
            .unwrap();
        assert_eq!(sse.status(), StatusCode::OK);
        assert_eq!(
            sse.headers()
                .get("x-accel-buffering")
                .and_then(|v| v.to_str().ok()),
            Some("no"),
            "SSE /api/events must set X-Accel-Buffering: no"
        );
        drop(sse);
        rw.shutdown().await;

        // 2. Read-only server: READ_ONLY=true injected at render time, empty CSRF.
        let ro = start_ui_server(
            daemon.clone(),
            "127.0.0.1:0",
            true,
            CancellationToken::new(),
        )
        .await
        .expect("start ro");
        let ro_base = format!("http://127.0.0.1:{}", ro.local_addr().port());
        let ro_html = client
            .get(&format!("{ro_base}/"))
            .unwrap()
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(ro_html.contains("const READ_ONLY=true;"));
        assert!(ro_html.contains("const CSRF=\"\";"));
        assert!(ro_html.contains(&format!("const INITIAL_BOOT_ID=\"{}\";", daemon.boot_id())));
        ro.shutdown().await;

        daemon.graceful_shutdown().await.expect("shutdown");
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
            snap.findings_review.findings.iter().all(|f| !f
                .target_url
                .contains(&["AKIA", "IOSFODNN7EXAMPLE"].concat())),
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
        assert!(
            html.contains("const CSRF = \"\";")
                || html.contains("CSRF=\"\"")
                || !html.contains(ro_handle.csrf_token())
        );
        let sync_ro = client
            .request(
                reqwest::Method::POST,
                &format!("{ro_base}/api/sync/trigger"),
            )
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
            .request(
                reqwest::Method::POST,
                &format!("{rw_base}/api/sync/trigger"),
            )
            .unwrap()
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(no_csrf.status(), StatusCode::FORBIDDEN);

        let ok_sync_empty = client
            .request(
                reqwest::Method::POST,
                &format!("{rw_base}/api/sync/trigger"),
            )
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_sync_empty.status(), StatusCode::OK);

        let ok_sync_obj = client
            .request(
                reqwest::Method::POST,
                &format!("{rw_base}/api/sync/trigger"),
            )
            .unwrap()
            .header(CSRF_HEADER_NAME, &csrf)
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_sync_obj.status(), StatusCode::OK);

        let bad_sync_json = client
            .request(
                reqwest::Method::POST,
                &format!("{rw_base}/api/sync/trigger"),
            )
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
        let dir_guard =
            SessionCsrfFileGuard::new(dir_guard_path.clone(), Zeroizing::new("tok123".to_owned()));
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
        assert!(
            write_session_csrf_atomic(&file_as_parent.join("ui-session.csrf"), "tok123").is_err()
        );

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
        assert!(
            chunk_str.contains("data:"),
            "SSE stream must recover after Lagged: {chunk_str}"
        );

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

        assert!(is_allowed_loopback_host_for_bind(
            "127.0.0.2:8420",
            addr_8420
        ));
        assert!(is_allowed_loopback_host_for_bind(
            "127.0.0.1:8420",
            addr_8420
        ));
        assert!(is_allowed_loopback_host_for_bind(
            "localhost:8420",
            addr_8420
        ));
        assert!(is_allowed_loopback_host_for_bind("[::1]:8420", addr_8420));
        // Portless Host MUST be rejected whenever bound_port != 80!
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.2", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("127.0.0.1", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("localhost", addr_8420));
        assert!(!is_allowed_loopback_host_for_bind("[::1]", addr_8420));
        // Unbound loopback IP 127.0.0.3 or non-loopback rejected.
        assert!(!is_allowed_loopback_host_for_bind(
            "127.0.0.3:8420",
            addr_8420
        ));
        assert!(!is_allowed_loopback_host_for_bind(
            "evil.example:8420",
            addr_8420
        ));

        // On port 80, portless and :80 are accepted while :8420 is rejected.
        assert!(is_allowed_loopback_host_for_bind("127.0.0.2", addr_80));
        assert!(is_allowed_loopback_host_for_bind("127.0.0.2:80", addr_80));
        assert!(is_allowed_loopback_host_for_bind("127.0.0.1", addr_80));
        assert!(is_allowed_loopback_host_for_bind("localhost", addr_80));
        assert!(is_allowed_loopback_host_for_bind("[::1]", addr_80));
        assert!(!is_allowed_loopback_host_for_bind(
            "127.0.0.2:8420",
            addr_80
        ));

        // Origin mirrors bound_addr.ip() + strict http:// + exact port rules.
        assert!(is_allowed_loopback_origin_for_bind(
            "http://127.0.0.2:8420",
            addr_8420
        ));
        assert!(!is_allowed_loopback_origin_for_bind(
            "https://127.0.0.2:8420",
            addr_8420
        ));
        assert!(!is_allowed_loopback_origin_for_bind(
            "http://127.0.0.2",
            addr_8420
        ));
        assert!(!is_allowed_loopback_origin_for_bind(
            "http://127.0.0.2:9999",
            addr_8420
        ));
        assert!(!is_allowed_loopback_origin_for_bind(
            "http://127.0.0.3:8420",
            addr_8420
        ));
        assert!(is_allowed_loopback_origin_for_bind(
            "http://127.0.0.2",
            addr_80
        ));
        assert!(is_allowed_loopback_origin_for_bind(
            "http://127.0.0.2:80",
            addr_80
        ));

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
        assert!(
            !body_text.contains(&synth_gh),
            "GH token leaked in error JSON"
        );
        assert!(
            !body_text.contains(&synth_aws),
            "AWS key leaked in error JSON"
        );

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
        assert_eq!(
            handle.local_addr().ip(),
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))
        );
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
