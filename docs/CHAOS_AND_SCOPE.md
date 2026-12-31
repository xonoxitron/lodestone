# Scope Governance, Zero-Key Chaos Streaming & Passive Discovery

Accurate, fail-closed authorization boundaries and low-cost delta detection are the foundation of continuous authorized pentesting and bug bounty hunting. This guide documents `lodestone-scope`, zero-key ProjectDiscovery Chaos streaming diffs, read-only Boresight 2M cold-start seeding, C2SP Static Certificate Transparency monitoring, and lossless sibling policy compilation.

> **Visual Reference:** See end-to-end diagrams in [`docs/VISUAL_ARCHITECTURE.md`](VISUAL_ARCHITECTURE.md) — [Diagram 4 (Scope Ingestion, Chaos Streaming Diff and Policy Exports)](VISUAL_ARCHITECTURE.md#4-scope-ingestion-chaos-streaming-diff-and-signed-policy-exports), [Diagram 8 (Smart Auth Footprinting and 4-Lane Batch Partitioner)](VISUAL_ARCHITECTURE.md#8-smart-auth-footprinting-and-4-lane-parallel-batch-partitioner), and [Diagram 9 (Passive Discovery, Telemetry and Offline Analysis Pipeline)](VISUAL_ARCHITECTURE.md#9-passive-discovery-telemetry-and-offline-analysis-pipeline).

---

## 1. Fail-Closed `CompiledScopeAst` (`crates/lodestone-scope/src/ast.rs`)

`CompiledScopeAst` compiles normalized `ProgramRecord`s into deterministic, indexed in-memory matchers with **unconditional exclusion precedence** and **fail-closed defaults**:

### 1.1 High-Throughput Indexed Fast Paths (`O(log R)` on 10,000+ Rules)

To avoid linear `O(R)` scans on large multi-program catalogs, `CompiledScopeAst` partitions rules into dedicated data structures:
- **`HashMap` exact-domain & exact-IP tables** for `O(1)` exact host and IP literal lookup,
- **`WildcardTrie`** (reversed-label suffix trie) for `O(labels)` wildcard host matching (`*.example.com`, respecting `include_apex`),
- **`BitRadixTrie`** (binary prefix trie for IPv4/IPv6) for `O(32)`/`O(128)` CIDR containment and bidirectional exclusion overlap detection,
- **Segment-boundary URL prefix matcher** (`url_path_matches_prefix_norm`) closing URL-prefix exclusion bypasses (e.g., `/admin` never accidentally matches `/administrator`, while `/admin/panel` is properly excluded; `host_has_path_specific_exclusion` & `evaluate_connect_target` prevent `CONNECT` tunnels from bypassing path-level exclusions!).

### 1.2 Mandatory Rejection & Compliance Invariants

1. **Exclusions Always Win:** Every candidate is tested against exclusion rules *before* include rules across domain, wildcard, URL prefix, IP, and bidirectional CIDR overlaps.
2. **Public Suffix & Non-Web Store Filtering (`psl`):** Broad wildcards covering public suffixes (e.g. `*.com`, `*.co.uk`, `*.github.io`, `*.amazonaws.com`) are rejected fail-closed into `AssetKind::UnsupportedManual`, and mobile app stores, browser extension stores (`chromewebstore.google.com`, `addons.mozilla.org`), and blockchain explorers (`etherscan.io`, `bscscan.com`, `polygonscan.com`) are safely classified away from active web targets.
3. **Unconditional SSRF / IMDS / Transition-IPv6 Hard-Blocks:** `cidr_overlaps_hard_blocked` and `lodestone-core::net_guard` block RFC 1918, CGNAT (`100.64.0.0/10`), loopback (`127.0.0.0/8`, `::1`, unless `allow_loopback_sim` inside `demo`/tests), link-local & cloud IMDS (`169.254.0.0/16`, `100.100.100.200`, `fd00:ec2::254`, `metadata.packet.net`), 6to4 relay (`192.88.99.0/24`, `2002::/16`), IPv4-mapped/translated IPv6 (`::ffff:0:0/96`, `::ffff:0:0:0/96`), NAT64 (`64:ff9b::/96`, `64:ff9b:1::/48`), Teredo (`2001::/32`), site-local (`fec0::/10`), and ambiguous decimal/octal/hex/shorthand IPv4 literals (`parse_ambiguous_ipv4_literal`).
4. **Action & Automation Enforcement:** Programs marked `AutomationPolicy::PassiveOnly` or `ManualOnly` reject `ScopeAction::ActiveSafe` and `ScopeAction::AuthorizedAuthDiff`; rules with `eligible_for_submission == false` are excluded from active targeting and trigger revocation when flipped.
5. **Pre-Drain Scope Revocation:** When `scope diff` detects removed includes, new exclusions, deleted programs, or `eligible_for_submission: true -> false` flips, `lodestone-store` drains pending batched writes and atomically transitions matching `work_units` into immutable `CancelledScopeRevoked`.

---

## 2. Scope Connectors & RFC 9116 `security.txt` (`crates/lodestone-scope/src/connectors.rs`)

LODESTONE includes **`9` `ScopeConnector` implementations** plus `SecurityTxtFetcher`:

| Connector | Auth Required | Notes |
| :--- | :---: | :--- |
| `BountyTargetsData` | Zero-key | Ingests public JSON snapshots for 4 active default platforms (`hackerone`, `bugcrowd`, `intigriti`, `yeswehack`; optional custom-mirror `federacy` via `with_platforms`) with persistent `0o600` `feed-cache.json` `ETag` `304` caching and per-platform error isolation |
| `DiscloseIo` | Zero-key | Hydrates Gold Standard Safe Harbor (`SafeHarborTier`) & policy metadata |
| `LocalFixture` | Offline | Deterministic JSON/TOML private or CI engagement definitions (`scope sync --offline-only`) |
| `HackerOne`, `Bugcrowd`, `Intigriti`, `YesWeHack`, `Immunefi`, `HackenProof` | Read-only optional | Strictly read-only scope & payout metadata sync; ZERO submission endpoints or credentials |
| `SecurityTxtFetcher` | Zero-key | Fetches RFC 9116 `/.well-known/security.txt` via `FeedHttpClient` (`redirect::Policy::none()`, bounded read) |

---

## 3. Zero-Key Chaos Public Dataset Streaming Differ (`crates/lodestone-scope/src/chaos.rs`)

ProjectDiscovery's public Chaos dataset (`https://chaos-data.projectdiscovery.io/index.json`) publishes continuously updated subdomain inventories for hundreds of public bug bounty programs with **zero API keys required**.

### 3.1 Streaming Pipeline & Anti-Bomb Defenses

1. **Conditional Polling:** Issues `If-None-Match` / `If-Modified-Since` requests via `FeedHttpClient` (`304 Not Modified` short-circuit) persisted in `0o600` `feed-cache.json` strictly *after* a full unfiltered non-dry-run pass completes without archive-limit truncation or safety rejections (never caching on `--dry-run`, `--program`, or partial `--limit` batches).
2. **Pinned Archive URL:** `validate_chaos_zip_url` strictly accepts `^https://chaos-data\.projectdiscovery\.io/[A-Za-z0-9._-]+\.zip$` (preventing SSRF via poisoned index entries).
3. **Pure-Rust Streaming Decompression (`zip 6.0` + `flate2/rust_backend`):**
   - Enforces profile-scaled compressed caps (`25 MiB` on `2gb`, `50 MiB` on `4gb`/`8gb`), max `512` archive entries, `32 MiB`/entry, `64 MiB`/total decompressed cap, and `100x` archive-wide compression-ratio bomb guard (`ChaosError::ZipBombRejected`).
   - Validates every archive member against `^[A-Za-z0-9._-]+\.txt$` (zero path traversal, zero raw `.zip` files retained on disk).
4. **Dirty-Line Scrubbing & Scope Filtering:** Streams lines via `BufReader`, drops malformed/dirty tokens (`const DIRTY_DOT_TOKENS`, e.g., `u003e...`), normalizes IDNA/lowercase FQDNs, and filters strictly through `CompiledScopeAst`.
5. **Canonical Little-Endian `seen_hashes_zblob`:** Stores sorted 64-bit BLAKE3 hashes serialized in **canonical little-endian (`to_le_bytes`/`from_le_bytes`)** gzipped up to a `64 MiB` uncompressed cap (byte-identical wire format shared with `BoresightChaosSeeder`!). Only genuinely *new* subdomains emit `DeltaEventKind::ChaosSubdomainsChanged` (`A_e = 2.8, h_e = 36h`) into the **20% Delta Fast-Lane**.

### 3.2 Zero-Bloat Boresight 2M Cold-Start Seeding (`lodestone chaos seed-boresight`)

If the optional sibling `boresight` repository is present under `LODESTONE_SUITE_ROOT` (`suite_root`), `BoresightChaosSeeder` (`crates/lodestone-bridges/src/boresight.rs`):
- Opens `BORESIGHT_DB` strictly with `SQLITE_OPEN_READ_ONLY` and `busy_timeout(5s)`,
- Validates every handle against `^[A-Za-z0-9._-]+$` and verifies canonical directory containment inside `BORESIGHT_DATA_DIR/subdomains/`,
- Streams `.txt.gz` archives via `MultiGzDecoder` (`64 MiB` cap, bounded `8 KiB` lines) directly into canonical LE `seen_hashes_zblob`,
- Pre-warms Chaos watermarks offline so the very first live `chaos sync` emits only genuine incremental discoveries rather than millions of historical subdomains.

---

## 4. C2SP Static Certificate Transparency Monitor (`crates/lodestone-runner/src/static_ct.rs`)

For real-time passive discovery of newly minted certificates outside Chaos polling intervals, `StaticCtMonitor` consumes **C2SP Static CT tiles** (`c2sp.org/static-ct-api`) in pure safe Rust (`x509-parser 0.18` + `flate2/rust_backend`):
- Enforces `32 MiB` decompressed tile cap and `FeedHttpClient` hard-blocks,
- Parses both precertificate `TBSCertificate` and leaf `X.509` SAN extensions,
- Evaluates extracted FQDNs through `CompiledScopeAst` and emits `DeltaEventKind::CertNewlyMinted` (`A_e = 2.6, h_e = 24h`) directly into `CausalDeltaRouter`.

---

## 5. Lossless Sibling Policy Exporters (`crates/lodestone-scope/src/exporters.rs`)

`lodestone scope export --program <ID> --out-dir <DIR>` (and MCP `export_policy`) compiles verified, atomic (`O_CREAT | O_EXCL` temp-and-rename) policy files for sibling security-suite enforcement engines:

1. **`caplock.toml` (`export_caplock_toml`):**
   - Isolates bare apex domains into `[upstreams].forward_allowlist` so wildcard allowances never over-broaden apex scope.
   - Clamps exported agent RPS strictly `>= 1` (`clamp_agent_max_rps`).
   - Preserves all exclusion rules verbatim.
2. **`L.A.Z.A.R.U.S.` `allow.txt` + `allow.sig` (`export_lazarus_allow_txt`):**
   - Emits explicit `!apex` negation rules whenever `WildcardDomain { include_apex: false }`.
   - Computes HMAC-SHA256 `allow.sig` using `LAZARUS_SCOPE_KEY` read strictly from the environment (never passed in CLI `argv`).

## 6. Smart Target Auth Footprinting & 4-Lane Batch Partitioning (`crates/lodestone-runner/src/footprint.rs`)

Before spending pod worker cycles on `401 Unauthorized` or `302 /login` walls, `TargetFootprintClassifier` analyzes passively captured HTTP status codes, headers, TLS handshake metadata, OpenAPI/GraphQL manifests, HTML snippets, and `ProgramPolicy` rules offline:

- Classifies every target into one of `8` `AuthSurfaceKind`s (`UnauthenticatedPublic`, `OptionalAuthHybrid`, `SelfServiceRegistration`, `OAuthSsoFederated`, `ApiKeyOrBearerToken`, `ProvisionedTestAccountRequired`, `MtlsOrHardwareGated`, `KycOrPaidGated`) and `12` `DetectedAuthMechanism` flags (including `MultiTenantOrgId`, `ZeroTrustAccessGate`, `ClientCertMtls`, `GraphQlAuthDirective`).
- Determines exact test-account requirements (`0`, `1`, or `2` roles for dual-role BOLA/IDOR auditing) and extracts program test-account email rules (`+wearehackerone.com`, `+bugcrowdninja.com`, `+intigriti.me`, `+yeswehack`, or `test_account_policy`).
- `BatchLanePartitioner` partitions target batches within `PodProfile::budget().max_external_procs` and `ShardConfig::owns_asset` into 4 starvation-free lanes—dispatching pure-unauth AND the public fast-slice of `OptionalAuthHybrid` targets immediately (`ImmediateUnauth`), routing provisioned targets to `ImmediateCredentialed` (`dual_role_ready` when `>= 2` profiles), and ranking `SelfServiceAccountQueue` and `ProvisionedAccountWaitQueue` by `estimated_auth_ev_uplift_usd DESC` while tracking `wasted_auth_wall_probes_avoided`.

## 7. Optional Read-Only SPA Engine & Offline HAR 1.2 Ingestion (`crates/lodestone-runner/src/browser_surface.rs`)

For modern JavaScript-heavy targets, LODESTONE supports both offline browser-archive ingestion (`lodestone ingest-har --program <ID> --file <PATH>`, bounded to `<= 16 MiB`) and optional read-only `blood-browser` SPA surface rendering (auto-detected by `lodestone doctor` as `Optional SPA Engine: blood-browser`):
- Enforces `CompiledScopeAst` + SSRF/IMDS hard-blocks on every HAR entry, reporting exact `dropped_out_of_scope` counts while persisting **zero** out-of-scope URLs and **zero** raw cookies, Authorization headers, or form/query secrets.
- Extracts in-scope assets, forms, and passive 6-axis security posture snapshots directly into SQLite WAL v5 and `ChainGraph`.

### Quick CLI Verification Commands

```bash
# Dry-run live Chaos public index (zero API keys, zero disk writes)
lodestone --config deploy/pod-4gb.toml chaos sync --dry-run --json

# Stream a bounded Chaos batch or single program without poisoning global ETag cache
lodestone --config deploy/pod-4gb.toml chaos sync --limit 5 --json
lodestone --config deploy/pod-4gb.toml chaos sync --program hackerone:shopify --json

# Cold-start seed watermarks offline from sibling boresight archives
lodestone --config deploy/pod-4gb.toml chaos seed-boresight --json

# Fail-closed scope evaluation (exit 0 = Allow, exit 2 = Deny)
lodestone --config deploy/pod-4gb.toml scope eval https://api.example.com/v2/health --action active_safe

# Export verified sibling policies
lodestone --config deploy/pod-4gb.toml scope export --program hackerone:acme --out-dir ./policies

# Ingest an offline HAR 1.2 archive fail-closed (0 OOS / 0 raw secrets persisted)
lodestone --config deploy/pod-4gb.toml ingest-har --program hackerone:acme --file ./capture.har --json
```
