# Sibling Security Suite Ecosystem Integration Guide

**LODESTONE** runs 100% standalone with zero required sibling repositories, and automatically feature-detects all **`11` optional public sibling security tools** under `LODESTONE_SUITE_ROOT` (`suite_root` in `lodestone.toml`) — plus optional read-only SPA engine **`blood-browser`** (with built-in offline HAR 1.2 ingestion via `lodestone ingest-har`) — via `lodestone doctor` (`EcosystemRegistry::doctor()` using concurrent `tokio::join!` probes) under a strict **Zero-Overlap Delegation Contract** (LODESTONE never rebuilds domain-exclusive functionality owned by any sibling tool).

> **Visual Reference:** See the complete external interop matrix covering all 16 ProjectDiscovery CLIs + `massdns` + the 11-tool public sibling security suite in [`docs/VISUAL_ARCHITECTURE.md` (Diagram 15)](VISUAL_ARCHITECTURE.md#15-external-ecosystem-interop-matrix-17-recon-binaries-and-11-tool-sibling-suite).

---

## 1. Ecosystem Architecture and Dataflow

```mermaid
flowchart LR
    subgraph INTEL["Threat Intel & Pre-Warm"]
        BS["boresight (v0.7.0)\nRead-Only CTI DB\n+ 2M Chaos .txt.gz Seeder"]
    end

    subgraph CORE["LODESTONE Orchestrator (Pure Safe Rust)"]
        AST["CompiledScopeAst\n+ Chaos/CT Diff"]
        AI["Tier 0/1/2/3 Adaptive AI\nEV + Whittle + Rarity + VoS\nLeJEPA + CRC + Frontier API"]
        CH["ChainGraph + Collision Engine\nNoisy-OR BAG + Dinic Min-Cut\n+ OWASP OAM Export"]
        CVD["CvdHandoffPipeline\nHALT: PendingHumanReview"]
    end

    subgraph GOV["Governance, Policy & Containment"]
        CAP["caplock (v0.5.0)\ncaplock.toml + :8788 Proxy"]
        LAZ["L.A.Z.A.R.U.S. (v5.17.0)\nallow.txt + HMAC allow.sig"]
        CAI["caisson (v0.2.0)\nC7 Wasm Declassifiers"]
        BLK["bulkhead (v0.5.0)\n--ebpf-mode userspace"]
    end

    subgraph CORR["White-Box & IaC Correlation"]
        IRN["ironforge (v0.5.0)\nDatalog AuthZ-Drift Sinks"]
        SHW["shearwall (v0.2.0)\nIaC Kill-Graph + Suite Policies"]
    end

    subgraph LOCALAI["Optional Local Micro-SLMs"]
        ASM["asmie (v0.5.0)\nConstrained JSON Inference"]
        GYM["L.A.Z.A.R.U.S.-GYM (v0.5.0)\nGGUF + llama-server Discovery"]
    end

    subgraph DISC["Offline Disclosure & Novelty"]
        BRS["bounty-report-studio (v1.4.0)\n6-Step Strict Lint/Redact/Manifest"]
        MET["metamorph (v3.4.0)\nOffline Dossier & Novelty Gate ONLY"]
    end

    BS -- "SQLITE_OPEN_READ_ONLY\ncanonical LE seen_hashes_zblob" --> AST
    BS -- "CVE/KEV/EPSS + H1 prior art" --> CH
    AST -- "export_caplock_toml" --> CAP
    AST -- "export_lazarus_allow_txt" --> LAZ
    AI <--> ASM
    AI <--> GYM
    AI <--> CAP
    IRN -- "IronforgeSinkSignal\n(in-scope SourceRepo)" --> CH
    SHW -- "ShearwallKillEdge\n(attack-sim)" --> CH
    CH --> CVD
    CVD -- "env_clear() offline CLI" --> BRS
    CH -. "offline novelty/dossier only" .-> MET
    BLK -. "host containment" .-> CORE
    CAI -. "Wasm declassifier" .-> CORE
```

---

## 2. Exact 11-Tool Public Sibling Zero-Overlap Delegation & Safety Matrix (`crates/lodestone-bridges`)

| # | Sibling Tool | Adapter Module | Exclusive Domain Ownership & Integration Capabilities | Strict Zero-Overlap Delegation & Safety Contract |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **`asmie`** (`v0.5.0`) | `asmie.rs`, `lodestone-ai::backends` | Quantized GGUF/SafeTensors/BitNet CPU/MCU LLM inference, TurboQuant KV, XGrammar bitset; local Tier-2 constrained JSON (`--json --json-mode --speculative layerskip --kv-type turboquant --repack --sandbox --zeroize`) | Delegate local Tier-2 SLM decoding via `AsmieBridge` / `AsmieCliBackend`; never build GGUF/transformer runtimes in LODESTONE; rejects `< 1 MiB` stub weights & `#[serde(deny_unknown_fields)]` |
| 2 | **`boresight`** (`v0.7.0`) | `boresight.rs` | Offline CTI KB & 5-lens command deck (15.3k H1 reports, 10k lateral refs, 6.3k CVEs/KEV/EPSS, 2M static Chaos pack, 384d Int8 vector search); feeds `RarityExplorationEngine`, `CollisionAvoidanceEngine`, `ChainGraph`, and `BoresightChaosSeeder` | Consume read-only (`BORESIGHT_OFFLINE=1`, `--no-llm`, `rc=1` JSON stdout parsing, `SQLITE_OPEN_READ_ONLY`, `MultiGzDecoder` `64 MiB` cap, handle regex `^[A-Za-z0-9._-]+$`, pinned `/usr/bin/python3`); never embed large static CTI/CVE/payload corpora |
| 3 | **`bounty-report-studio`** (`v1.4.0`) | `suite.rs`, `lodestone-evidence::cvd` | Manual/agent disclosure authoring, 12 program adapters, FIRST CVSS v3.1/v4.0 MacroVector, burn-in screenshot redaction, SHA-256 disclosure manifests, MD/PDF render (`import-sarif -> redact -> lint --strict -> manifest -> verify -> render`) | Delegate offline packaging via `CvdHandoffPipeline` (`env_clear()`, halt strictly at `PendingHumanReview`, **0% auto-submit**); never rebuild CVSS calculators or platform report formatters |
| 4 | **`bulkhead`** (`v0.5.0`) | `suite.rs` | Live Linux eBPF CO-RE host intrusion containment (`bulkheadd`), 64B flight recorder, `< 200 ms` Airlock Dinic min-cut over kernel/cgroup/socket graphs, `/proc` RAM-KEV, `.bee` OCI shields | Delegate host containment via `BulkheadBridge` (`--ebpf-mode userspace` safe default); never implement kernel/host runtime containment or eBPF monitoring |
| 5 | **`caisson`** (`v0.2.0`) | `suite.rs` | LangSec boundary-guard compiler forging signed zero-import Wasm MVP `.bee` shields & C7 declassifiers with dual-lineage parity & FROST quorum (`CaissonBridge::forge_declassifier`) | Delegate Wasm declassifier forging/verification via `CaissonBridge` (offline deterministic, zero network egress); never embed LangSec compilers or `wasmi` transcoders |
| 6 | **`caplock`** (`v0.5.0`) | `caplock.rs` | Cross-OS L7 capability mesh & keyless LLM/MCP proxy (`:8788`, avoids `boresight :8787`), FROST `IntentSeal/v1`, Biscuit `CapToken`, `wasmi` C7 enforcement, Epoch-Tree gossip, `CHeaT` honeytokens | Export `caplock.toml` via `lodestone-scope` (bare apex isolated, RPS `>= 1`) & broker Tier-2/3 via `CaplockBridge` (`CAPLOCK_LLM_API_KEY` env-only); never rebuild external capability token/FROST/gossip meshes |
| 7 | **`ironforge`** (`v0.5.0`) | `suite.rs` | Pre-deploy white-box source-code control plane: polyglot Datalog `SBM/v1` AuthZ-drift (`ironforge scan --json`), Gate-1 TR39/cleanroom, CycloneDX 1.6/SPDX 3.0 SBOM, DSSE `BuildTrustBundle`, EU CRA | Delegate authorized `AssetKind::SourceRepo` scans via `IronforgeBridge` & ingest `IronforgeSinkSignal`s into `ChainGraph` & `CollisionAvoidanceEngine`; never build source-AST SAST, Datalog engines, or SBOM generators |
| 8 | **`L.A.Z.A.R.U.S.`** (`v5.17.0`) | `lazarus.rs` | Interactive fail-closed lab/CTF/embedded/IoT/CoAP/cellular/USB-serial assessment harness & small-model mission execution; `scope/allow.txt` + HMAC `allow.sig`, compact MCP profile audit | Export `allow.txt` (`!apex` negation when `include_apex == false`) + env-only HMAC `LAZARUS_SCOPE_KEY` via `LazarusBridge` (pinned `/usr/bin/python3`); never build interactive exploit/CTF/embedded harnesses |
| 9 | **`L.A.Z.A.R.U.S.-GYM`** (`v0.5.0`) | `lazarus.rs` | Offline SFT/DPO/GRPO/RLVR zero-leakage fine-tuning, imatrix GGUF quantization (2B–35B), NightBench evals | Strictly read-only discovery of GGUF weights (`>= 50 MiB`, excluding `*.imatrix.gguf`) & loopback `llama-server` via `LazarusGymModelDiscovery`; never build fine-tuning or quantization pipelines |
| 10 | **`metamorph`** (`v3.4.0`) | `suite.rs` | 9-stage differential zero-day research methodology, 16-gate strict CVE 5.1 / CVSS 4.0 dossier validator & exporter (`MetamorphExportTarget`) | Invoke strictly offline `validate --strict` & `export` via `MetamorphBridge`; explicitly **forbids** live target-touching subcommands (`pow`, `trap-bypass`, `stealth`, `trap`, `exposure`); never rebuild 16-gate CVE validators |
| 11 | **`shearwall`** (`v0.2.0`) | `suite.rs` | Silicon-to-Supercluster `T0..T5` dynamic hardening engine: 312-control/22-domain/55-regulation KB, `#![no_std]` Conflict-DAG, 35 config emitters, host/IaC static `attack-sim` & minimum control cut | Export/ingest suite policies (`shearwall export --target suite --out-dir <dir>`) & IaC kill-edges via `ShearwallBridge` into `ChainGraph`; never embed OS/K8s/firmware hardening KBs or host remediation transactions |

---

## 3. Shared Subprocess & Security Hardening (`crates/lodestone-bridges/src/runner.rs`)

Every sibling CLI invocation traverses `TokioBridgeRunner`:
- Direct `argv` execution (zero `/bin/sh -c`), rejecting leading-dash or NUL-containing path arguments (`--` option terminator enforcement),
- Executable permission verification (`is_executable_file`) before spawn,
- Explicit timeout + `child.kill()` cleanup on drop/timeout,
- Bounded `Read::take(4096)` shebang inspection (`inspect_broken_shebang`) and `SecretRedactor` scrubbing across all captured `stderr` diagnostics.

---

## 4. Cross-Layer Compound Chain, Non-Colliding Pivot & OWASP OAM Interoperability

`lodestone-evidence::chains::ChainGraph` and `lodestone-evidence::collision::CollisionAvoidanceEngine` fuse four intelligence layers into a unified analytical graph:
1. **`GraphLayer::ExternalAsm`** — Corroborated LODESTONE HTTP/DNS/AuthZ/OpenAPI/JS findings,
2. **`GraphLayer::IronforgeSast`** — White-box Datalog sinks correlated to live API routes via `MAPS_TO_REPO` and sibling AuthZ-drift pivots,
3. **`GraphLayer::ShearwallIac`** — IaC / IAM privilege pivots correlated via `MAPS_TO_IAC`,
4. **`GraphLayer::BoresightCve`** — CVE / CISA KEV / EPSS v3 priors correlated via `EXPOSES_CVE` plus HackerOne prior-art collision corpora.

Running `lodestone findings chains --oam --json` emits a schema-validated **`lodestone.oam-graph/v1`** JSON graph (`13` `OamEntityKind`s, `14` `OamRelation`s, verified via `is_valid_oam_relation`) compatible with OWASP Amass `asset-db`, `boresight`, `ironforge`, and `shearwall`, alongside `BayesianRiskPropagator` marginal compromise probabilities and `ChokePointMinCutAnalyzer` minimum-effort remediation cuts.

```bash
# Inspect host recon binaries + optional sibling suite tools under $SUITE_ROOT
lodestone --config deploy/pod-4gb.toml doctor --json

# Cold-start seed Chaos hashes read-only from sibling boresight archives
lodestone --config deploy/pod-4gb.toml chaos seed-boresight

# Export verified caplock.toml & L.A.Z.A.R.U.S. allow.txt policies
lodestone --config deploy/pod-4gb.toml scope export --program hackerone:acme --out-dir ./policies

# Package a corroborated finding via offline bounty-report-studio (halts at PendingHumanReview)
lodestone --config deploy/pod-4gb.toml export --format cvd --finding-key <KEY> --out ./cvd-out
```
