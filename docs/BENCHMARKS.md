# LODESTONE Benchmarks, LLVM Coverage & Verification Methodology

Every latency, memory, throughput, and coverage figure published for **LODESTONE** is reproducible locally on CPU from a single stripped LTO `--release` binary with `#![forbid(unsafe_code)]`, zero GPU, and zero network dependencies.

<div align="center">
  <img src="../assets/diagrams/small-pod-benchmarks.svg" alt="LODESTONE 2 GB Small-Pod Resource Envelope and Verified Sub-Millisecond Pure-Safe-Rust Latency Benchmarks" width="100%" />
</div>

---

## 1. Reproducible Benchmark Commands

```bash
# 1. Build stripped LTO release binary
cargo build --release --locked -p lodestone-app --bin lodestone

# 2. Measure Tier-0+1 steady RSS (VmRSS), 10k-job Knapsack, LeJEPA, Whittle, Min-Cut & all 6 SOTA Frontiers
./target/release/lodestone bench --json

# 3. Verify 100% zero-network E2E showcase across all 9 crates + loopback twin + 6 SOTA Frontiers
./target/release/lodestone demo --json

# 4. Inspect live zero-key Chaos public index parsing (read-only)
./target/release/lodestone --config deploy/pod-4gb.toml chaos sync --dry-run --json

# 5. Run full workspace test + zero-panic clippy + rustdoc gates
make fmt && make lint && make test && make doc
```

---

## 2. Final Verified Unloaded 3× `--release` Performance Envelope (`x86_64` Linux)

Measured on an unloaded Linux host (`x86_64`, `rustc 1.96.0`, stripped LTO `--release`, `#![forbid(unsafe_code)]`, zero GPU, `0%` background CPU load):

| Benchmark / Metric | Wave 1 Baseline | Final Unloaded Median (`[Min..Max]`) | Target Budget | Speedup / Optimization Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Tier-0 + Tier-1 Steady RSS (`VmRSS`)** | `10.164 MiB` | **`10.06 MiB`** (`9.941 – 10.359`) | `<= 50 MiB` | **`5.0x` RAM headroom** (all 9 crates + 6 SOTA Frontiers) |
| **Whittle Rescan Index (`whittle_ns_per_asset`)** | `30.61 ns` | **`29.36 ns`** (`28.83 – 29.51`) | `< 50 ns` | `1.04x` faster · Verified exact vs 2001-grid Bellman DP oracle |
| **F6 ONS e-Process + e-CUSUM (`e_value_ns_per_probe`)** | `928.31 ns` | **`129.89 ns`** (`127.71 – 133.40`) | `< 2 us` | **`7.15x` faster** · Precomputed log thresholds + `Cow` + bounded LRU |
| **F1 Hawkes/Weibull Race (`competition_us_per_asset`)** | `220.73 us` | **`3.45 us`** (`3.420 – 3.578`) | `< 500 us` | **`63.9x` faster** · Closed-form Weibull + incomplete-gamma + safeguarded Newton-Raphson |
| **F4 Joint EIG & Policy Matrix (`eig_policy_us_per_asset`)** | `16.90 us` | **`11.13 us`** (`10.17 – 11.17`) | `< 50 us` | **`1.52x` faster** · Bitmask/stack allocs + single `infer_role_hierarchy` |
| **F2 Posture Drift (`posture_drift_us_per_snapshot`)** | `12.02 us` | **`13.34 us`** (`12.56 – 13.82`) | `< 15 us` | +6 strict RFC parsers (CSP3/HSTS/COOP/COEP/CORS) & **`-98.4%` RAM** (`Option` vs 64-slot ring) |
| **F5 Shapley + CVD Cluster (`shapley_cluster_us_per_graph`)** | `208.20 us` | **`45.19 us`** (`44.94 – 45.19`) | `< 500 us` | **`4.61x` faster** (`N=13` cyclic `ChainGraph`: **`18.82 ms` = `32.2x`** via Tarjan SCC condensation!) |
| **LeJEPA Forward Pass (`109,711` params)** | `57.97 us` | **`51.84 us`** (`50.25 – 53.25`) | `< 100 us` | **`1.12x` faster** (transposed `[in, out]` + stack `[f32; 64]` forward, `0` SIMD `unsafe`) |
| **F3 Blast-Radius (`blast_radius_us_per_query`)** | `77.25 us` | **`68.82 us`** (`64.94 – 68.98`) | `< 200 us` | **`1.12x` faster** (`38.4x` faster @ 25k assets via incremental `HHI` + linear secret gate) |
| **Dinic Min-Cut Choke-Point Plan (`min_cut_us`)** | `261.49 us` | **`84.52 us`** (`82.86 – 93.73`) | `< 500 us` | **`3.09x` faster** (CSR graph reuse + iterative stack-safe pure-Rust Dinic) |
| **`10,000`-Job Lagrangian Knapsack (`knapsack_10k_ms`)** | `0.660 ms` | **`0.913 ms`** (`0.905 – 0.920`) | `< 1.0 ms` | Dense program indexing (**`10.1x` faster** on tight 50k budgets) |
| **LeJEPA 64-Sample Online Step (`lejepa_64batch_update_ms`)** | `6.338 ms` | **`6.711 ms`** (`6.613 – 7.017`) | `< 8.0 ms` | 4-batch GEMM + angle-addition SIGReg + single AdamW `sqrt()` |
| **Stripped LTO Release Binary (`target/release/lodestone`)** | `18.58 MiB` | **`22.06 MiB`** (`23,129,688` B) | `< 25 MiB` | Single pure-safe-Rust + bundled SQLite v5/FTS5 + active PD stages + `59.3 KB` Web UI + TUI + `27`-tool MCP |
| **Live Read-Only Chaos Public Index (`chaos sync --dry-run`)** | `773` entries | **`773` entries (`507` paid)** | Zero keys | Conditional `ETag`/`Last-Modified` polling |

### 2.1 Control Plane, SQLite WAL v5 (FTS5) & Adversarial DoS Hardening Benchmarks

| Subsystem Stress Benchmark | Before Hardening | Final Verified (`--release`) | Improvement |
| :--- | :---: | :---: | :---: |
| **`control_plane_snapshot` Warm `Arc` TTL Hit** | `1,989.9 ms` | **`0.297 ms`** (`46.98 ms` cold uncached) | **`6,700x` warm** / **`42.4x` cold** (`520x` w/ 5k corpus) |
| **Blob-Less Chaos Projection (`50 x 10k` blobs = `3.82 MiB`)** | `5.414 ms` | **`0.562 ms`** | **`9.6x–13.8x` faster** (zero blob reads) |
| **SQLite WAL Storm (`4` concurrent writers, `19.7k` txns)** | `887.50 MiB` | **`16.09 MiB`** (`PRAGMA wal_autocheckpoint=4096`) | **`55.2x` smaller WAL** (zero checkpoint starvation) |
| **SQLite `EXPLAIN QUERY PLAN` (Schema v5, all hot + 15 CRDT)** | `4` scans / `1` temp B-tree | **`62 / 62` CLEAN (`0 SCAN`, `0 TEMP B-TREE`)** | `100%` indexed covering plans + FTS5 BM25 |
| **`chaos seed-boresight` Peak RSS (Full 889-Program DB)** | `1.37 GiB` | **`106.6 MiB`** (`169` progs, `866,754` hashes) | **`12.9x` lower peak RSS** |
| **MCP LEANE `format: "compact"` Wire Savings (7 Multi-Item Tools)** | `100%` raw JSON | **`61.2%–93.1%` smaller** (`93.1%` on `rank_targets`) | Up to **`14.4x`** fewer tokens |
| **`CalibrationScorecard::record_prediction` (`W=2,048`)** | `77.27 us/obs` | **`15.29 us/obs`** (`O(log W)` incremental ECE) | **`5.05x` faster** |
| **Adversarial PEM Excavator DoS (`1 MiB` hostile input)** | `14,060 ms` | **`4.88 ms`** (linear scan) | **`2,882x` faster** |
| **Adversarial GraphQL SDL Parser DoS (`1 MiB` nested)** | `~300,000 ms` | **`77.01 ms`** (`O(N)` jump table) | **`~3,870x` faster** |

### 2.2 Hardened `2 GB` Docker Cgroup v2 Verification (`lodestone:local`)

Built via multi-stage Debian-slim `Dockerfile` (final image **`124.97 MiB` / `131,038,204` bytes**, non-root `uid=10001(lodestone)`, PID-1 `tini`) and executed under `--memory=2g --memory-swap=2g --cpus=2 --read-only --cap-drop=ALL --security-opt=no-new-privileges:true` (`cgroup v2 memory.max = 2,147,483,648` B):

| Workload (Hardened `2 GB` / `2 vCPU` Container) | Exit | Kernel Cgroup v2 `memory.peak` | Share of `2,048 MiB` Ceiling | Notes |
| :--- | :-: | :---: | :---: | :--- |
| `lodestone doctor --json` | `0` | **`4.71 MiB`** (`4,943,872` B) | **`0.23%`** | `data_dir_writable=true`, `cgroup_v2`, `zero_auto_submission_enforced=true` |
| `lodestone daemon --max-cycles 1` | `0` | **`7.71 MiB`** (`8,089,600` B) | **`0.38%`** | Clean 1-cycle small-pod tick |
| `lodestone ui :8420` + live `tui --attach` + `SIGTERM` | `0` | **`9.47 MiB`** (`9,928,704` B) | **`0.46%`** | `0o600` `ui-session.csrf` created & cleaned up on exit |
| `lodestone bench --json` | `0` | **`11.42 MiB`** (`11,976,704` B) | **`0.56%`** | `VmRSS = 10.34 MiB <= 50 MiB`, `competition = 5.09 us`, `shapley = 73.44 us` |
| `lodestone demo --json` (9 crates + twin + proxy + 6 Frontiers) | `0` | **`12.74 MiB`** (`13,361,152` B) | **`0.62%`** | `synthesized_chains=2`, `merkle_verified=true`, `auto_submitted=false` |

### 2.3 Final Workspace Test, LLVM Coverage & Adversarial Sign-Off

`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, strict zero-panic `--lib --bins` clippy (`unwrap_used`/`expect_used`/`panic`/`unreachable`/`todo`/`unimplemented`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `0` banned crates in `Cargo.lock`, `0` static GH013 secret literals, **`45/45` adversarial findings + 100% Wave 3C live QA verified closed (`0 P0 / 0 P1 / 0 P2`)**, and `#![forbid(unsafe_code)]` (`10/10` entry files) ALL pass with **`1,108 / 1,108` tests (`0` failed, `0` ignored across `30` suites in `--release`)** (expanding on the `v0.1.0` `1,067`-test **`95.08%` LLVM Production Line Coverage** baseline below with `+41` new `v0.2.0` regression & feature tests):

| Crate | Raw Line % | Raw Region % | Prod Line % (`excl. #[cfg(test)]`) | Prod Missed / Total |
| :--- | :---: | :---: | :---: | :---: |
| `lodestone-valuation` | `97.52%` | `97.30%` | **`96.25%`** | `253 / 6,750` |
| `lodestone-bridges` | `95.84%` | `93.89%` | **`95.88%`** | `97 / 2,357` |
| `lodestone-core` | `95.32%` | `96.08%` | **`95.73%`** | `181 / 4,242` |
| `lodestone-evidence` | `96.85%` | `97.08%` | **`95.20%`** | `440 / 9,176` |
| `lodestone-store` | `94.96%` | `89.64%` | **`94.98%`** | `325 / 6,470` |
| `lodestone-app` | `96.24%` | `95.11%` | **`94.93%`** | `717 / 14,137` |
| `lodestone-ai` | `96.10%` | `96.12%` | **`94.80%`** | `319 / 6,136` |
| `lodestone-runner` | `96.22%` | `96.12%` | **`94.60%`** | `618 / 11,447` |
| `lodestone-scope` | `94.31%` | `93.93%` | **`94.33%`** | `275 / 4,851` |
| **Workspace Total (`v0.1.0` LLVM Baseline · `v0.2.0`: `1,108 / 1,108` PASS)** | **`96.20%`** | **`95.54%`** | **`95.08%`** | **`3,225 / 65,566`** |

---

## 3. Pure-Safe-Rust Hot-Path Engineering Techniques (`#![forbid(unsafe_code)]`)

All speedups above were achieved without a single line of `unsafe`, SIMD intrinsics, or external BLAS libraries:

1. **Tier-1 LeJEPA (`crates/lodestone-ai/src/lejepa.rs`):** Transposed `[in_dim, out_dim]` GEMM weights, 4-sample register blocking, angle-addition SIGReg trigonometric recurrence, single AdamW `sqrt()`, stack `[f32; 64]` forward buffers, and `O(B log N)` `PriorityFenwick` replay tree.
2. **Tier-0 & Frontier Valuation (`crates/lodestone-valuation`):** Closed-form pure Weibull + incomplete-gamma series + safeguarded Newton-Raphson (`CompetitionEngine`: `63.9x` -> `3.45 us`), precomputed log thresholds (`e_value`: `7.15x` -> `129.89 ns`), `O(log W)` incremental ECE (`CalibrationScorecard`: `5.05x`), cached Cholesky (`ContextualBandit`), dense program indexing (`LagrangianKnapsackScheduler`), and paired branchless binary exponentiation (`WhittleRescanIndex`: `29.36 ns`).
3. **Scope Governance (`crates/lodestone-scope/src/ast.rs`):** `HashMap` exact tables, trie-indexed `WildcardTrie` includes & exclusions, and IPv4/IPv6 `BitRadixTrie` CIDR lookups.
4. **Attack-Surface Graph & Shapley (`crates/lodestone-evidence`):** Tarjan `O(V+E)` SCC condensation in `CompactNoisyOrGraph` (`N=13` cyclic Shapley `32.2x` -> `18.82 ms`; benchmark graph `4.61x` -> `45.19 us`), CSR graph reuse in iterative Dinic Min-Cut (`3.09x` -> `84.52 us`), incremental portfolio `HHI` in `BlastRadiusCorrelator` (`38.4x` @ 25k), and linear `O(N)` `scrub_for_disclosure`.
5. **SQLite WAL v5 (FTS5) & Control Plane (`crates/lodestone-store`, `crates/lodestone-app`):** `62/62` covering-index `EXPLAIN QUERY PLAN` (`0 SCAN`, `0 TEMP B-TREE`) + FTS5 BM25 (`lodestone_search_fts`), checkpoint-prioritized writer loop + `wal_autocheckpoint=4096` (`55.2x` smaller WAL under storm), blob-less Chaos summaries (`9.6x–13.8x`), and zero-clone `Arc<ControlPlaneSnapshot>` TTL caching (`6,700x` -> `0.297 ms`).

---

## 4. Scientific Ablation & Evaluation Protocol

For researchers benchmarking LODESTONE's mathematical modules on offline replay corpora (`lodestone replay --dir <FIXTURES>`):

- **STADS Optimal Stopping (`OptimalStoppingTracker`):** Compare total probe count and `pod_hours_saved` on static/soft-404 hosts vs high-diversity API endpoints (`>= 70%` probe reduction on static hosts while preserving 100% exploration on novel endpoints).
- **Conformal Risk Control (`ConformalRiskController`):** Evaluate realized false-alert rate under both exchangeable regimes (verifying Split CRC bound $\frac{n}{n+1}\hat{R}_n(\hat{\lambda}) + \frac{1}{n+1} \le \alpha$) and abrupt non-stationary WAF false-positive bursts (verifying Online Conformal PID rapid threshold tightening).
- **Whittle Rescan Index (`WhittleRescanIndex`):** Measure drift-detection latency on heterogeneous churn classes (high-churn staging APIs vs static marketing apexes) against round-robin fixed-interval rescanning under identical pod RPS budgets.
- **Bayesian Noisy-OR + Dinic Min-Cut (`BayesianRiskPropagator` / `ChokePointMinCutAnalyzer`):** Measure aggregate sink risk reduction per remediation effort unit ($\sum \Delta R(v) / \sum c(v)$) vs single-finding CVSS sorting on multi-path diamond attack graphs.
