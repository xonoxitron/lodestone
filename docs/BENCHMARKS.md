# LODESTONE Benchmarks & Verification Methodology

Every latency, memory, and throughput figure published for **LODESTONE** is reproducible locally on CPU from a single stripped `--release` binary with `#![forbid(unsafe_code)]`, zero GPU, and zero network dependencies.

---

## 1. Reproducible Benchmark Commands

```bash
# 1. Build stripped LTO release binary
cargo build --release --locked -p lodestone-app --bin lodestone

# 2. Measure Tier-0+1 steady RSS (VmRSS), 10k-job Knapsack, and LeJEPA CPU latencies
./target/release/lodestone bench --json

# 3. Verify 100% zero-network E2E showcase across all 8 library crates + loopback twin
./target/release/lodestone demo --json

# 4. Inspect live zero-key Chaos public index parsing (read-only)
./target/release/lodestone --config deploy/pod-4gb.toml chaos sync --dry-run --json

# 5. Run full workspace test + zero-panic clippy + rustdoc gates
make fmt && make lint && make test && make doc
```

---

## 2. Final Verified `--release` Performance Envelope (`x86_64` Linux, Pure Safe Rust)

Measured across **3 back-to-back host runs** (`./target/release/lodestone bench --json`, `rustc 1.96.0`, stripped LTO `--release`, `#![forbid(unsafe_code)]`, zero GPU):

| Benchmark / Metric | Initial `v0.1.0` Baseline | Final Host Verified (`--release`, 3-Run Median) | Target Budget | Speedup / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Tier-0 + Tier-1 Steady RSS (`VmRSS`)** | `7.90 MiB` | **`10.02 MiB`** (`10.020 – 10.059 MiB`) | `<= 50 MiB` | **`5.0x` RAM headroom** (incl. CRC + Whittle + Fenwick + all 6 SOTA Frontiers) |
| **`10,000`-Job Lagrangian Knapsack (`knapsack_10k_ms`)** | `2.44 – 2.87 ms` | **`0.65 ms`** (`0.646 – 0.649 ms`) | `< 1.0 ms` | **`3.8x` faster** (`SchedulerScratch` + `select_nth_unstable_by`) |
| **LeJEPA Forward Pass (`109,711` params, `lejepa_forward_us`)** | `212.6 us` | **`51.48 us`** (`49.17 – 52.23 us`) | `< 100 us` | **`4.1x` faster** (transposed `[in, out]` + stack forward) |
| **LeJEPA 64-Sample Online Step (`lejepa_64batch_update_ms`)** | `18.05 – 18.81 ms` | **`6.24 ms`** (`6.18 – 6.64 ms`) | `< 8.0 ms` | **`2.9x` faster** (4-batch GEMM + angle-addition SIGReg + `TrainScratch`) |
| **Whittle Rescan Index (`whittle_ns_per_asset`)** | *New* | **`29.16 ns / asset`** (`28.81 – 29.74 ns`) | `< 50 ns` | Verified exact vs 2001-grid Bellman DP oracle |
| **Dinic Min-Cut Choke-Point Plan (`min_cut_us`)** | *New* | **`243.48 us`** (`241.81 – 249.45 us`) | `< 500 us` | Iterative stack-safe pure-Rust Dinic + counterfactual Bayesian drops |
| **F1 Competition Race (`competition_us_per_asset`)** | *New* | **`220.57 us`** (`219.67 – 221.93 us`) | `< 500 us` | Adaptive 8-point GL Weibull-Hawkes quadrature + 40-step half-life bisection |
| **F2 Posture Drift (`posture_drift_us_per_snapshot`)** | *New* | **`12.44 us`** (`11.96 – 12.86 us`) | `< 15 us` | 6-axis monotone lattice + JSD + 16-bin Wasserstein-1 + Page-Hinkley |
| **F3 Blast-Radius (`blast_radius_us_per_query`)** | *New* | **`78.53 us`** (`78.06 – 79.59 us`) | `< 200 us` | `O(k log P)` 6-facet FIDES inverted index + IDF cosine + portfolio `HHI` |
| **F4 Joint EIG & Policy Matrix (`eig_policy_us_per_asset`)** | *New* | **`17.39 us`** (`16.79 – 17.50 us`) | `< 50 us` | Shannon `EIG_ROI` + passive RBAC/ABAC/BOLA tensor solver |
| **F5 Shapley + CVD Cluster (`shapley_cluster_us_per_graph`)** | *New* | **`186.20 us`** (`185.49 – 208.80 us`) | `< 500 us` | Exact Gray-code Shapley + Grabisch-Roubens synergy + 5-signal clustering |
| **F6 ONS e-Process + e-CUSUM (`e_value_ns_per_probe`)** | *New* | **`926.96 ns`** (`925.20 – 927.47 ns`) | `< 2 us` | Dual Ville martingales + Page e-CUSUM origin compliance stress |
| **Stripped Release Binary (`target/release/lodestone`)** | `14.14 MiB` | **`18.58 MiB`** (`19,479,704` bytes) | `< 25 MiB` | Single pure-safe-Rust + bundled SQLite + `57.7 KB` Web UI + TUI + 24-tool MCP |
| **Live Read-Only Chaos Public Index (`chaos sync --dry-run`)** | `773` entries | **`773` entries (`507` paid)** | Zero API keys | Conditional `ETag`/`Last-Modified` polling |

### 2.1 Hardened `2 GB` Docker Cgroup v2 Verification (`lodestone:local`)

Built cleanly via multi-stage Debian-slim `Dockerfile` (`6.07 MB` context, final image **`118.01 MiB` / `123,738,048` bytes**, non-root `uid=10001`, PID-1 `tini`) and executed under `--memory=2g --memory-swap=2g --cpus=2 --read-only --cap-drop=ALL --security-opt=no-new-privileges`:

| Workload (Hardened `2 GB` / `2 vCPU` Container) | Kernel Cgroup v2 `memory.peak` | Share of `2,048 MiB` Ceiling | Notes |
| :--- | :---: | :---: | :--- |
| `lodestone daemon --max-cycles 1` | **`7.64 MiB`** (`8,011,776` B) | **`0.37%`** | `memory.current = 2.03 MiB`, clean exit `0` |
| `lodestone bench --json` | **`10.70 MiB`** (`11,218,944` B) | **`0.52%`** | `tier0_tier1_rss_mib = 9.82 MiB` (`<= 50 MiB` budget) |
| `lodestone demo --json` (9 crates + twin + proxy + 6 Frontiers) | **`24.91 MiB`** (`26,120,192` B) | **`1.22%`** | All 6 SOTA Frontier assertions + `PendingHumanReview` verified |

**Hardened `2 GB` (`--cpus=2`) Container `bench --json` Timings:** `tier0_tier1_rss_mib = 9.82 MiB`, `knapsack_10k_ms = 4.23 ms`, `lejepa_forward_us = 119.00 us`, `lejepa_64batch_update_ms = 11.08 ms`, `whittle_ns_per_asset = 43.67 ns`, `min_cut_us = 394.24 us`, `competition_us_per_asset = 301.13 us`, `posture_drift_us_per_snapshot = 23.65 us`, `blast_radius_us_per_query = 147.91 us`, `eig_policy_us_per_asset = 32.52 us`, `shapley_cluster_us_per_graph = 325.09 us`, `e_value_ns_per_probe = 1,660.43 ns`.

### 2.2 Final Workspace Test & Gate Verification (`885 / 885 PASS`, Debug & `--release`)

`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, strict zero-panic `--lib --bins` clippy (`unwrap_used`/`expect_used`/`panic`/`unreachable`/`todo`/`unimplemented`), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `0` banned crates in `Cargo.lock`, and `#![forbid(unsafe_code)]` (`10/10` entry files) ALL pass with **`885 / 885` tests (`0` failed, `0` ignored)**:

| Crate | Tests | Breakdown |
| :--- | :---: | :--- |
| `lodestone-core` | **`95`** | `83` lib + `12` `core_properties` |
| `lodestone-scope` | **`53`** | `40` `hardening_and_coverage` + `13` `scope_gov_suite` |
| `lodestone-valuation` | **`139`** | `139` lib (incl. `proptest` axioms for F1, F4, F6) |
| `lodestone-ai` | **`101`** | `72` lib + `29` `ai_hardening_suite` |
| `lodestone-store` | **`60`** | `20` lib + `40` `store_integration` |
| `lodestone-runner` | **`123`** | `123` lib (incl. `proptest` lattice/drift axioms for F2) |
| `lodestone-evidence` | **`113`** | `106` lib + `7` `evidence_e2e` (incl. F3, F5 axioms) |
| `lodestone-bridges` | **`65`** | `11` lib + `54` `bridges_integration` |
| `lodestone-app` | **`136`** | `52` lib + `21` `app_debug_regressions` + `3` `app_integration` + `60` `h8_full_coverage` |
| **Workspace Total** | **`885`** | **`885 passed, 0 failed, 0 ignored` (Debug & `--release`)** |

---

## 3. Pure-Safe-Rust Hot-Path Engineering Techniques (`#![forbid(unsafe_code)]`)

All speedups above were achieved without a single line of `unsafe`, SIMD intrinsics, or external BLAS libraries:

1. **Tier-1 LeJEPA (`crates/lodestone-ai/src/lejepa.rs`):**
   - Stored linear weights in transposed `[in_dim, out_dim]` layout with 4-sample register-blocked GEMM loops so LLVM auto-vectorizes across contiguous output lanes cleanly.
   - Replaced `17` per-slice `sin`/`cos` evaluations in SIGReg Epps-Pulley quadrature with a single exact trigonometric angle-addition recurrence (`cos(k*dq)`, `sin(k*dq)`).
   - Eliminated per-step heap allocations via pre-allocated `TrainScratch`, stack-resident forward path, and `O(B log N)` `PriorityFenwick` replay tree.
2. **Tier-0 Valuation (`crates/lodestone-valuation`):**
   - `LagrangianKnapsackScheduler`: Reusable `SchedulerScratch` + `select_nth_unstable_by` partial partitioning reduced 10k-job scheduling to `0.65 ms`.
   - `WhittleRescanIndex`: Paired branchless binary exponentiation (`powu_pair_fast`) + combined reciprocal hardware division achieved `29.16 ns/asset`.
3. **Scope Governance (`crates/lodestone-scope/src/ast.rs`):**
   - Replaced linear `O(R)` scanning with `HashMap` exact-domain/IP tables, `WildcardTrie` suffix trie, and `BitRadixTrie` IPv4/IPv6 CIDR trie (`10,000`-rule sub-microsecond evaluation verified in tests).
4. **Attack-Surface Graph (`crates/lodestone-evidence/src/chains.rs`):**
   - Replaced `O(F^2)` complete-bipartite org cliques with `O(F)` per-capability-pair synthetic org hubs, `O(1)` inverted `HashMap` matching across `ironforge`/`shearwall`/`boresight` ingest, epoch-stamped `FlatDijkstraScratch`, and iterative stack-safe Dinic's Max-Flow/Min-Cut.
5. **SQLite WAL Store (`crates/lodestone-store/src/migrations.rs`):**
   - Schema v2 composite covering indexes verified via `EXPLAIN QUERY PLAN` after realistic seeding + `ANALYZE` for zero full-table scans and zero temp B-trees across hot lease, listing, revocation, and sync queries.

---

## 4. Scientific Ablation & Evaluation Protocol

For researchers benchmarking LODESTONE's mathematical modules on offline replay corpora (`lodestone replay --dir <FIXTURES>`):

- **STADS Optimal Stopping (`OptimalStoppingTracker`):** Compare total probe count and `pod_hours_saved` on static/soft-404 hosts vs high-diversity API endpoints (`saturated_static_host_stops_early_saving_over_70_percent_probes` verifies `>= 70%` probe reduction while preserving 100% exploration on novel endpoints).
- **Conformal Risk Control (`ConformalRiskController`):** Evaluate realized false-alert rate under both exchangeable regimes (verifying Split CRC bound $\frac{n}{n+1}\hat{R}_n(\hat{\lambda}) + \frac{1}{n+1} \le \alpha$) and abrupt non-stationary WAF false-positive bursts (verifying Online Conformal PID rapid threshold tightening).
- **Whittle Rescan Index (`WhittleRescanIndex`):** Measure drift-detection latency on heterogeneous churn classes (high-churn staging APIs vs static marketing apexes) against round-robin fixed-interval rescanning under identical pod RPS budgets.
- **Bayesian Noisy-OR + Dinic Min-Cut (`BayesianRiskPropagator` / `ChokePointMinCutAnalyzer`):** Measure aggregate sink risk reduction per remediation effort unit ($\sum \Delta R(v) / \sum c(v)$) vs single-finding CVSS sorting on multi-path diamond attack graphs.
