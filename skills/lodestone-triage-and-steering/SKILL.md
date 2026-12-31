---
name: lodestone-triage-and-steering
description: Operate LODESTONE's live Control-Plane Triage, Stuck-Bounty Steering (SteeringController all 10 Gatekeeper-audited actions), AlertEngine (9 actionable alert kinds), Non-Secret SessionRegistry, Smart Target Auth Footprinting & 4-Lane Parallel Batch Partitioner, FTS5 state_search, plus SOTA Frontier 1 Competition Race/Zombie SLA, Frontier 2 Posture Lattice/Boiling-Frog Drift, Frontier 4 Shannon EIG & Role-Policy Matrix Audit, and Frontier 6 Fleet e-BH FDR / Page e-CUSUM Compliance Stress via Dual CLI/Web TUI and 27-tool MCP 2025-11-25.
---

# LODESTONE: Live Triage, Steering & Auth Batch Optimization Skill

Use this skill when monitoring an active multi-program LODESTONE pod, responding to real-time alerts (`StuckProgram`, `WafBackoffStorm`, `GatekeeperTripwire`, `HighEvTestAccountNeeded`, `PodMemoryPressure`, `AiAutoDemoted`), unsticking dead-lettered programs, dialing per-program RPS or focus modes, or partitioning heterogeneous unauthenticated/hybrid/credentialed target batches so pod workers never burn cycles on `401`/`302 /login` walls.

> **Governance Rule:** Every `SteeringCommand` passes through `BehavioralGatekeeper` BEFORE mutating state, logs an immutable BLAKE3 hash-chained `GatekeeperReceipt`, persists atomically to `0o600` `<data_dir>/steering-state.json` (zero session tokens on disk!), and can **NEVER** override `CompiledScopeAst` exclusions, exceed `program.policy.max_rps`, or weaken `ZERO_AUTO_SUBMISSION_ENFORCED`.

---

## 1. Actionable Alert Triage (`AlertEngine` — `9` Alert Kinds)

Inspect live alerts via MCP `alerts_list`, HTTP `GET /api/alerts?severity=critical|warn|info&program_id=...`, or `lodestone tui` Tab `[1] Live Ops`:

| Alert Kind | Typical Trigger | Immediate Safe Remediation Action |
| :--- | :--- | :--- |
| `FindingPendingHumanReview` | Corroborated finding halted with `OracleProofReceipt` | Inspect in Tab `[3] Findings & Proof`, verify Merkle bundle (`verify_evidence`), package offline CVD draft (`prepare_cvd_draft`) |
| `StuckProgram` | Dead-lettered `FailedPermanent` jobs or stalled lease window | `UnstickProgram { requeue_dead_letters: true, reset_backoff: true }` (TUI hotkey `u`) |
| `WafBackoffStorm` | Elevated `429`/`503` backoff rate on a program | Lower RPS via `SetRpsCap` (clamped `<= policy.max_rps`) or switch `SetFocusMode(RareCornersFirst)` |
| `GatekeeperTripwire` | Loop (`A->A->A` / `rerouted_loops`), oscillation (`A->B->A->B`), taint, scope/auto-submit block, or spend cap (`halted_budget`) fired | Inspect `gatekeeper_status` + BLAKE3 receipt chain; resolve root cause before `UnstickProgram` |
| `HighEvTestAccountNeeded` | High-EV auth-gated or multi-tenant BOLA target blocked on credentials | Follow `signup_url_hints` / `program_email_rule`, provision 1 or 2 authorized test accounts, then invoke `MarkTestAccountsProvisioned` (TUI hotkey `a`) |
| `CollisionPivotAvailable` | Active candidate overlaps prior art and has non-colliding pivot | Switch to [`lodestone-collision-and-chains`](../lodestone-collision-and-chains/SKILL.md) or issue `ForceNonCollidingPivot` (TUI hotkey `v`) |
| `PodMemoryPressure` | Cgroup watchdog reached `>= 75%` / `>= 85%` / `>= 92%` | Pause lowest-EV program (`PauseProgram`), inspect WAL truncation, verify `PodProfile` (`2gb`/`4gb`/`8gb`) |
| `AiAutoDemoted` | `CalibrationScorecard` hit `BSS < -0.05` or `ECE > 0.15` (`n >= 64`) | System automatically fell back to `0.25` AI weight (Tier-0 dominant); verify ground-truth labels in `scorecard` |
| `DependencyDegraded` | Missing passive recon binary or sibling tool degraded | Inspect `doctor` non-destructive remediation hints in Tab `[6]` |

---

## 2. Live Per-Bounty Steering (`SteeringController` — All `10` Actions)

Invoke via MCP `steer_program` (`--profile full`), Web UI `POST /api/steer` (requires `X-Lodestone-Csrf` + loopback `Host`/`Origin`), or `lodestone tui` Tab `[2] Targets & Steer`:

1. **`PauseProgram { program_id }`** — Pause one program without affecting sibling programs (TUI `p`).
2. **`ResumeProgram { program_id }`** — Cleanly resume a paused or halted program (TUI `p`).
3. **`BoostPriority { program_id, multiplier, pin_fast_lane }`** — Scale EV priority strictly within `[0.25, 4.0]` and optionally pin into the 20% Delta Fast-Lane (TUI `b`).
4. **`UnstickProgram { program_id, requeue_dead_letters, reset_backoff }`** — Reclaim expired leases, requeue `FailedPermanent` jobs from checkpoints, reset adaptive backoff, and clear `BehavioralGatekeeper` loop history (TUI `u`).
5. **`SetRpsCap { program_id, max_rps }`** — Dial per-program RPS cap (fail-closed clamped to `<= program.policy.max_rps`).
6. **`SetFocusMode { program_id, mode }`** — Switch scheduling lens across `All | RareCornersFirst | FreshDeltasOnly | CredentialedOnly` (TUI `f`).
7. **`MuteAsset { program_id, asset_canonical, muted }`** — Skip/unmute a noisy or low-yield single asset.
8. **`MarkTestAccountsProvisioned { program_id, asset_canonical, role_count, role_labels, expires_at_unix }`** — Update non-secret `SessionRegistry` (`0`/`1`/`2` roles) so `BatchLanePartitioner` immediately promotes the target into `ImmediateCredentialed` (`dual_role_ready` when `role_count >= 2`) (TUI `a`).
9. **`ForceNonCollidingPivot { program_id, source_id }`** — Pivot active focus away from a colliding candidate onto a verified `NonCollidingPivot` (TUI `v`).
10. **`EmergencyHaltProgram { program_id, reason }`** — Immediately halt a program on urgent scope/operational risk (TUI `x`).

---

## 3. Smart Auth Footprinting & 4-Lane Parallel Batching (`TargetFootprintClassifier` + `BatchLanePartitioner`)

Call MCP `footprint_batch` or view Tab `[4] Scope & Auth` to classify captured HTTP/TLS/OpenAPI/GraphQL/HTML/policy observations without sending extra auth-wall probes:

- **8 `AuthSurfaceKind` Classifications:** `UnauthenticatedPublic`, `OptionalAuthHybrid`, `SelfServiceRegistration`, `OAuthSsoFederated`, `ApiKeyOrBearerToken`, `ProvisionedTestAccountRequired`, `MtlsOrHardwareGated`, `KycOrPaidGated`.
- **12 `DetectedAuthMechanism` Signals:** `SessionCookie`, `JwtBearer`, `OAuth2Oidc`, `Saml2`, `BasicAuth`, `ApiKeyHeader`, `GraphQlAuthDirective`, `ClientCertMtls`, `CsrfTokenProtected`, `MultiTenantOrgId`, `ZeroTrustAccessGate`, `CaptchaOrBotChallenge`.
- **0 vs 1 vs 2 Test Accounts:**
  - `accounts_needed = 0`: Pure unauthenticated surface -> `ImmediateUnauth`.
  - `accounts_needed = 1`: Single authenticated user surface.
  - `accounts_needed = 2`: Multi-tenant / BOLA / IDOR signals (`/orgs/{id}`, `/users/{id}`, `/tenants/`, `/projects/{id}`, `/admin`) unlocking dual-role `AuthResponseDiffer`!
  - Automatically extracts program email conventions (`+wearehackerone.com`, `+bugcrowdninja.com`, `+intigriti.me`, `+yeswehack`, or `ProgramPolicy::test_account_policy`).
- **4 Starvation-Free Parallel Batch Lanes (strictly respecting `PodProfile::budget().max_external_procs` & `ShardConfig::owns_asset`):**
  1. **`ImmediateUnauth`**: Pure-unauth targets PLUS the public fast-slice of `OptionalAuthHybrid` targets (so hybrid apps start earning immediately while auth onboarding runs in parallel!).
  2. **`ImmediateCredentialed`**: Targets with `available_auth_profiles >= 1` (`dual_role_ready = true` when `>= 2` and `accounts_needed >= 2`).
  3. **`SelfServiceAccountQueue`**: Ranked by `estimated_auth_ev_uplift_usd DESC` with concrete `signup_url_hints` and email rules.
  4. **`ProvisionedAccountWaitQueue`**: Enterprise SSO/Okta/Cloudflare Access/KYC/mTLS targets ranked by `estimated_auth_ev_uplift_usd DESC`, tracking `wasted_auth_wall_probes_avoided` and `total_unlocked_ev_if_provisioned_usd`.

---

## 4. SOTA Frontier Triage Loops (`competition_race`, `posture_drift`, `policy_matrix_audit`, `scorecard --fdr`)

Combine live steering with LODESTONE's passive analytical Frontier engines (all available in read-only MCP `--profile core`, CLI, TUI Tabs `1–6`, and Web UI `GET /api/frontiers`):

- **Competition Race & Zombie SLA Triage (`competition_race` / `lodestone race`):** Inspect `shortest_half_life_hours` and `zombie_alerts` (`SlowSlaDegraded` / `ZombieUnresponsive` derived from right-censored stale open findings). Boost high-urgency fresh launches via `BoostPriority { pin_fast_lane: true }`, and pause unresponsive zombie programs via `PauseProgram` instead of burning pod hours.
- **6-Axis Posture Lattice & Boiling-Frog Erosion (`posture_drift` / `lodestone drift`):** Catch sudden header/CORS/cookie-flag/cache/API regressions AND slow multi-deploy Page-Hinkley boiling-frog erosion (zero raw cookie values ever stored). Focus newly regressed origins via `SetFocusMode(FreshDeltasOnly)`.
- **Joint Shannon EIG & Role-Policy Matrix Audit (`policy_matrix_audit` / `lodestone policy-matrix`):** Inspect per-program isolated `PrivilegeInversion`, `CrossTenantSymmetryGap` (BOLA), and `VerbMethodSymmetryGap` anomalies alongside `TestAccountRoiPlan` (`0`/`1`/`2` roles) to justify exactly which targets warrant provisioning a second peer test account (`MarkTestAccountsProvisioned`).
- **Anytime-Valid Fleet e-BH FDR & Page e-CUSUM Stress (`lodestone scorecard --fdr` / Tab `[6]`):** Verify Wang-Ramdas finite-sample fleet FDR certificates (`FDR <= alpha_fdr` under arbitrary correlation using genuine stopping-time `e_value()` wealth) and proactively dial `SetRpsCap` when `ComplianceStressMartingale` raises `ThrottleRequired`.

---

## 5. Dual CLI + Web TUI Operational Commands

```bash
# Launch live interactive 6-tab Terminal TUI attached to a running local daemon (zero local SQLite open)
lodestone --config deploy/pod-4gb.toml tui --attach http://127.0.0.1:8420 --refresh-ms 1000

# Capture a deterministic single-frame plain snapshot for logs or CI
lodestone --config deploy/pod-4gb.toml tui --once --plain

# Launch the loopback Web Control Console (writes 0o600 <data_dir>/ui-session.csrf, 16 routes incl. /api/frontiers & /api/graph/ego)
lodestone --config deploy/pod-4gb.toml ui --bind 127.0.0.1:8420

# Inspect SOTA Frontier triage feeds & FTS5 search directly from CLI
lodestone --config deploy/pod-4gb.toml search "shopify" --json
lodestone --config deploy/pod-4gb.toml race --json
lodestone --config deploy/pod-4gb.toml drift --json
lodestone --config deploy/pod-4gb.toml policy-matrix --json
lodestone --config deploy/pod-4gb.toml scorecard --fdr --json
```
