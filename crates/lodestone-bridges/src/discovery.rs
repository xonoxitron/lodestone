//! Unified sibling tool discovery and `EcosystemRegistry::doctor()` diagnostics across
//! the sibling security suite workspace (overridable via `LODESTONE_SUITE_ROOT`).
//!
//! Reports exact binary/script paths, live versions, health statuses, and actionable
//! environment diagnostics:
//! - Broken virtualenv shebangs (`boresight/.venv/bin/boresight`, `L.A.Z.A.R.U.S.-GYM/.venv/bin/lazarus-gym`).
//! - Empty `<root>/boresight/data/` vs populated sibling `../boresight/data/boresight.db`.
//! - Broken GYM symlinks inside `L.A.Z.A.R.U.S./models/`.
//! - Missing `clang` / uncompiled `bulkhead/bpf/*.bpf.o` (recommends `--ebpf-mode userspace`).
//! - Stale `proofrig` release binary (`0.1.0` vs `Cargo.toml` `0.2.0`, decoupled `publish = false`).
//! - Pinned `/usr/bin/python3` (3.12) vs `pyenv` Python 3.9 shim.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use lodestone_core::{AdapterStatus, BridgeInventoryReport, EcosystemBridge};
use serde::{Deserialize, Serialize};

use crate::asmie::AsmieBridge;
use crate::boresight::{resolve_boresight_data_paths, BoresightBridge};
use crate::caplock::CaplockBridge;
use crate::lazarus::{LazarusBridge, LazarusGymModelDiscovery};
use crate::runner::{find_in_path, pinned_python3_path};
use crate::suite::{
    BountyStudioBridge, BulkheadBridge, CaissonBridge, IronforgeBridge, MetamorphBridge,
    ProofrigBridge, ShearwallBridge,
};

/// Environment variable overriding the auto-discovered sibling security suite workspace root.
pub const SUITE_ROOT_ENV_VAR: &str = "LODESTONE_SUITE_ROOT";

/// Auto-discovers the sibling security suite root directory without hardcoded host paths.
///
/// Search order:
/// 1. Ancestors (up to 4 levels) of [`std::env::current_dir`] containing a known sibling tool
///    directory (`bounty-report-studio`, `boresight`, `caplock`, `L.A.Z.A.R.U.S.`, `asmie`, `ironforge`).
/// 2. Ancestors (up to 4 levels) of [`std::env::current_exe`] containing a known sibling tool.
/// 3. Parent of [`std::env::current_dir`], or relative `".."` fallback.
#[must_use]
pub fn default_suite_root() -> PathBuf {
    const MARKERS: &[&str] = &[
        "bounty-report-studio",
        "boresight",
        "caplock",
        "L.A.Z.A.R.U.S.",
        "asmie",
        "ironforge",
    ];
    let has_sibling_marker = |dir: &Path| MARKERS.iter().any(|m| dir.join(m).is_dir());

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(5) {
            if has_sibling_marker(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            if has_sibling_marker(ancestor) {
                return ancestor.to_path_buf();
            }
        }
    }
    std::env::current_dir()
        .ok()
        .and_then(|d| d.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from(".."))
}

/// Severity of an actionable diagnostic emitted by [`EcosystemRegistry::doctor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// Informational note (e.g., fallback path automatically engaged).
    Info,
    /// Non-fatal degradation with a concrete remediation step.
    Warning,
    /// Blocking issue for an enabled sibling integration.
    Error,
}

/// Actionable host or sibling-repo diagnostic produced by [`EcosystemRegistry::doctor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SiblingDiagnostic {
    /// Affected sibling tool or `"host"` for toolchain diagnostics.
    pub component: String,
    /// Machine-readable diagnostic code (e.g. `"BROKEN_VENV_SHEBANG"`).
    pub code: String,
    /// Diagnostic severity.
    pub severity: DiagnosticSeverity,
    /// Human-readable problem description.
    pub message: String,
    /// Concrete operator remediation hint.
    pub remediation: String,
}

/// Complete doctor report produced by [`EcosystemRegistry::doctor`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcosystemDoctorReport {
    /// Resolved `LODESTONE_SUITE_ROOT` directory.
    pub suite_root: PathBuf,
    /// Pinned Python 3 interpreter used for Python sibling bridges (`/usr/bin/python3`).
    pub pinned_python: PathBuf,
    /// Per-tool [`AdapterStatus`] keyed by `tool_id` across the 11 public sibling tools
    /// (plus 1 decoupled optional check).
    pub tools: BTreeMap<String, AdapterStatus>,
    /// Per-tool extra JSON metadata payloads.
    pub metadata: BTreeMap<String, serde_json::Value>,
    /// Actionable diagnostics covering shebangs, data dirs, symlinks, BPF/clang, and staleness.
    pub diagnostics: Vec<SiblingDiagnostic>,
}

impl EcosystemDoctorReport {
    /// Converts this report into the shared [`BridgeInventoryReport`] DTO from `lodestone-core`.
    #[must_use]
    pub fn to_inventory_report(&self) -> BridgeInventoryReport {
        BridgeInventoryReport {
            tools: self.tools.clone(),
            chains: Vec::new(),
        }
    }
}

/// Configuration for [`EcosystemRegistry`], resolving `LODESTONE_SUITE_ROOT` from environment or
/// explicit path override.
#[derive(Debug, Clone)]
pub struct EcosystemConfig {
    /// Root directory containing the 11 public sibling repositories (plus optional decoupled local check).
    pub suite_root: PathBuf,
}

impl EcosystemConfig {
    /// Resolves `LODESTONE_SUITE_ROOT` from the environment variable if set and non-blank, else
    /// [`default_suite_root`].
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_env_value(std::env::var_os(SUITE_ROOT_ENV_VAR))
    }

    fn from_env_value(raw: Option<std::ffi::OsString>) -> Self {
        let root = raw
            .filter(|v| !v.to_string_lossy().trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_suite_root);
        Self { suite_root: root }
    }

    /// Creates an explicit [`EcosystemConfig`] pointing at `suite_root`.
    #[must_use]
    pub fn with_root(suite_root: impl Into<PathBuf>) -> Self {
        Self {
            suite_root: suite_root.into(),
        }
    }
}

/// Hard byte limit read from the start of a script when inspecting its `#!` shebang line,
/// preventing unbounded memory growth on large binary files lacking newlines.
const MAX_SHEBANG_INSPECT_BYTES: u64 = 4096;

/// Checks if an executable script has a `#!<interpreter>` shebang whose target interpreter path
/// does not exist on disk (e.g. moved `.venv/bin/*` entrypoints).
///
/// Bounded to `4 KiB` (`4096` bytes) via [`Read::take`] and regular-file checks
/// so binary files or FIFOs cannot trigger unbounded allocation or blocking reads.
///
/// Returns `Some(missing_interpreter_path)` if broken, or `None` if valid or not a `#!` script.
#[must_use]
pub fn inspect_broken_shebang(script_path: &Path) -> Option<String> {
    let meta = std::fs::metadata(script_path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let file = std::fs::File::open(script_path).ok()?;
    let mut reader = BufReader::new(file.take(MAX_SHEBANG_INSPECT_BYTES));
    let mut raw_line = Vec::with_capacity(256);
    let n = reader.read_until(b'\n', &mut raw_line).ok()?;
    if n == 0 || !raw_line.starts_with(b"#!") {
        return None;
    }
    let first_line = std::str::from_utf8(&raw_line).ok()?;
    let rest = first_line.strip_prefix("#!")?.trim();
    let interp = rest.split_whitespace().next()?;
    if interp.starts_with('/') && !Path::new(interp).exists() {
        return Some(interp.to_string());
    }
    None
}

/// Central registry holding the 11 public feature-detected sibling suite bridges
/// (plus 1 decoupled optional check).
#[derive(Debug, Clone)]
pub struct EcosystemRegistry {
    config: EcosystemConfig,
    /// `asmie` (`v0.5.0`) bare-metal micro-LLM inference bridge.
    pub asmie: AsmieBridge,
    /// `boresight` (`v0.7.0`) offline CTI + 2M Chaos seeder bridge.
    pub boresight: BoresightBridge,
    /// `bounty-report-studio` (`v1.4.0`) disclosure & CVSS v4.0 workbench bridge.
    pub bounty_studio: BountyStudioBridge,
    /// `bulkhead` (`v0.5.0`) host containment (`--ebpf-mode userspace`) & RAM-KEV bridge.
    pub bulkhead: BulkheadBridge,
    /// `caisson` (`v0.2.0`) zero-import C7 Wasm declassifier foundry bridge.
    pub caisson: CaissonBridge,
    /// `caplock` (`v0.5.0`) L7 keyless LLM/MCP proxy (`:8788`) & policy validator bridge.
    pub caplock: CaplockBridge,
    /// `ironforge` (`v0.5.0`) pre-deploy Datalog `SBM/v1` AuthZ-drift bridge.
    pub ironforge: IronforgeBridge,
    /// `L.A.Z.A.R.U.S.` (`v5.17.0`) scope gate & compact MCP bridge.
    pub lazarus: LazarusBridge,
    /// `L.A.Z.A.R.U.S.-GYM` (`v0.5.0`) GGUF weight & CUDA `llama-server` discovery.
    pub lazarus_gym: LazarusGymModelDiscovery,
    /// `metamorph` (`v3.4.0`) offline dossier validator & exporter (no live `pow`/`trap-bypass`).
    pub metamorph: MetamorphBridge,
    /// `shearwall` (`v0.2.0`) suite policy exporter (`--target suite`) & `attack-sim` bridge.
    pub shearwall: ShearwallBridge,
    /// Decoupled optional private `proofrig` external CLI check only (`publish = false`).
    pub proofrig: ProofrigBridge,
}

impl EcosystemRegistry {
    /// Builds an [`EcosystemRegistry`] using `LODESTONE_SUITE_ROOT` env (or auto-discovered root).
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(EcosystemConfig::from_env())
    }

    /// Builds an [`EcosystemRegistry`] anchored at `config.suite_root`.
    #[must_use]
    pub fn new(config: EcosystemConfig) -> Self {
        let root = &config.suite_root;
        Self {
            asmie: AsmieBridge::from_root(root),
            boresight: BoresightBridge::from_root(root),
            bounty_studio: BountyStudioBridge::from_root(root),
            bulkhead: BulkheadBridge::from_root(root),
            caisson: CaissonBridge::from_root(root),
            caplock: CaplockBridge::from_root(root),
            ironforge: IronforgeBridge::from_root(root),
            lazarus: LazarusBridge::from_root(root),
            lazarus_gym: LazarusGymModelDiscovery::from_root(root),
            metamorph: MetamorphBridge::from_root(root),
            shearwall: ShearwallBridge::from_root(root),
            proofrig: ProofrigBridge::from_root(root),
            config,
        }
    }

    /// Returns the resolved `LODESTONE_SUITE_ROOT` path.
    #[must_use]
    pub fn suite_root(&self) -> &Path {
        &self.config.suite_root
    }

    /// Probes the 11 public sibling tools (plus 1 decoupled optional check) concurrently and
    /// emits structured health statuses plus actionable environment diagnostics.
    pub async fn doctor(&self) -> EcosystemDoctorReport {
        async fn probe_one(
            bridge: &dyn EcosystemBridge,
        ) -> (String, AdapterStatus, serde_json::Value) {
            let id = bridge.tool_id().to_string();
            let (status, meta_res) = tokio::join!(bridge.doctor(), bridge.metadata_json());
            let meta = meta_res.unwrap_or_else(|e| serde_json::json!({ "error": e.to_string() }));
            (id, status, meta)
        }

        let results = tokio::join!(
            probe_one(&self.asmie),
            probe_one(&self.boresight),
            probe_one(&self.bounty_studio),
            probe_one(&self.bulkhead),
            probe_one(&self.caisson),
            probe_one(&self.caplock),
            probe_one(&self.ironforge),
            probe_one(&self.lazarus),
            probe_one(&self.lazarus_gym),
            probe_one(&self.metamorph),
            probe_one(&self.shearwall),
            probe_one(&self.proofrig),
        );

        let entries = [
            results.0, results.1, results.2, results.3, results.4, results.5, results.6, results.7,
            results.8, results.9, results.10, results.11,
        ];

        let mut tools = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (id, status, meta) in entries {
            tools.insert(id.clone(), status);
            metadata.insert(id, meta);
        }

        let diagnostics = self.collect_diagnostics(&tools);
        EcosystemDoctorReport {
            suite_root: self.config.suite_root.clone(),
            pinned_python: pinned_python3_path(),
            tools,
            metadata,
            diagnostics,
        }
    }

    fn collect_diagnostics(
        &self,
        tools: &BTreeMap<String, AdapterStatus>,
    ) -> Vec<SiblingDiagnostic> {
        let mut diags = Vec::new();
        let root = &self.config.suite_root;

        // 1. Broken virtualenv shebangs from relocated sibling repositories.
        for (component, rel_path) in [
            ("boresight", "boresight/.venv/bin/boresight"),
            ("lazarus-gym", "L.A.Z.A.R.U.S.-GYM/.venv/bin/lazarus-gym"),
        ] {
            let script = root.join(rel_path);
            if let Some(missing_interp) = inspect_broken_shebang(&script) {
                diags.push(SiblingDiagnostic {
                    component: component.to_string(),
                    code: "BROKEN_VENV_SHEBANG".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "`{}` references missing interpreter `{missing_interp}`",
                        script.display()
                    ),
                    remediation: format!(
                        "LODESTONE bypasses the broken shim via pinned `{}` + PYTHONPATH; optionally recreate the venv in place.",
                        pinned_python3_path().display()
                    ),
                });
            }
        }

        // 2. Empty <root>/boresight/data/ vs populated sibling boresight/data/boresight.db.
        let local_bs_db = root.join("boresight").join("data").join("boresight.db");
        let (resolved_dir, resolved_db) = resolve_boresight_data_paths(root);
        if !local_bs_db.is_file() && resolved_db.is_file() {
            diags.push(SiblingDiagnostic {
                component: "boresight".to_string(),
                code: "BORESIGHT_DATA_FALLBACK_ACTIVE".to_string(),
                severity: DiagnosticSeverity::Info,
                message: format!(
                    "In-repo `{}` is absent; automatically wired BOTH BORESIGHT_DATA_DIR=`{}` and BORESIGHT_DB=`{}` (zero disk duplication).",
                    local_bs_db.display(),
                    resolved_dir.display(),
                    resolved_db.display()
                ),
                remediation: "Keep zero-copy env/symlink wiring to preserve disk space; never duplicate the 300+ MiB database.".to_string(),
            });
        } else if !resolved_db.is_file() {
            diags.push(SiblingDiagnostic {
                component: "boresight".to_string(),
                code: "BORESIGHT_DB_MISSING".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "boresight.db not found at `{}` or sibling fallback path.",
                    local_bs_db.display()
                ),
                remediation: "Set BOTH BORESIGHT_DATA_DIR and BORESIGHT_DB to an initialized boresight data directory.".to_string(),
            });
        }

        // 3. Broken GYM symlinks inside L.A.Z.A.R.U.S./models/.
        let broken_symlinks = self.lazarus.audit_model_symlinks();
        if !broken_symlinks.is_empty() {
            diags.push(SiblingDiagnostic {
                component: "lazarus".to_string(),
                code: "BROKEN_MODEL_SYMLINKS".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "Found {} broken GGUF symlink(s) in `{}/models/` (pointing to old pre-move paths).",
                    broken_symlinks.len(),
                    self.lazarus.root().display()
                ),
                remediation: "LODESTONE discovers real GGUFs directly under `L.A.Z.A.R.U.S.-GYM/exports/*/gguf/*.gguf`; optionally re-point L.A.Z.A.R.U.S./models symlinks.".to_string(),
            });
        }

        // 4. Missing clang / uncompiled bulkhead eBPF CO-RE objects — only emit when bulkhead
        // is actually present/configured in the suite root (avoids standalone doctor noise).
        let bulkhead_present = root.join("bulkhead").is_dir()
            || !matches!(
                tools.get("bulkhead"),
                None | Some(AdapterStatus::Unavailable { .. })
            );
        if bulkhead_present && !self.bulkhead.has_compiled_bpf_objects() {
            let clang_present = find_in_path("clang").is_some();
            diags.push(SiblingDiagnostic {
                component: "bulkhead".to_string(),
                code: if clang_present {
                    "BULKHEAD_BPF_UNCOMPILED".to_string()
                } else {
                    "BULKHEAD_CLANG_MISSING".to_string()
                },
                severity: DiagnosticSeverity::Warning,
                message: if clang_present {
                    "No compiled `bulkhead/bpf/*.bpf.o` CO-RE objects found; running in `--ebpf-mode userspace`.".to_string()
                } else {
                    "`clang` not found on PATH and no compiled `bulkhead/bpf/*.bpf.o` present; forcing `--ebpf-mode userspace`.".to_string()
                },
                remediation: "Keep `--ebpf-mode userspace` on this host or build CO-RE `.bpf.o` inside Docker (`bulkhead/Dockerfile`).".to_string(),
            });
        }

        // 5. Decoupled private proofrig staleness / publish=false notice.
        if let Some(AdapterStatus::DegradedNative { reason }) = tools.get("proofrig") {
            if reason.contains("stale release build") {
                diags.push(SiblingDiagnostic {
                    component: "proofrig".to_string(),
                    code: "PROOFRIG_STALE_AND_PRIVATE".to_string(),
                    severity: DiagnosticSeverity::Info,
                    message: reason.clone(),
                    remediation: "`proofrig` is private (`publish = false`) and strictly decoupled from LODESTONE's OSS core; rebuild inside `proofrig/` only if needed standalone.".to_string(),
                });
            }
        }

        diags
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ecosystem_config_from_env_rejects_whitespace_only_suite_root() {
        let blank = EcosystemConfig::from_env_value(Some(std::ffi::OsString::from("   \t\n ")));
        assert_eq!(blank.suite_root, default_suite_root());

        let empty = EcosystemConfig::from_env_value(Some(std::ffi::OsString::from("")));
        assert_eq!(empty.suite_root, default_suite_root());

        let explicit =
            EcosystemConfig::from_env_value(Some(std::ffi::OsString::from("/opt/suite")));
        assert_eq!(explicit.suite_root, PathBuf::from("/opt/suite"));
    }

    #[tokio::test]
    async fn doctor_on_absent_suite_root_reports_proofrig_unavailable_and_gates_bulkhead_diag() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let missing_root = dir.path().join("nonexistent-suite");
        let reg = EcosystemRegistry::new(EcosystemConfig::with_root(&missing_root));
        let report = reg.doctor().await;

        assert!(
            matches!(
                report.tools.get("proofrig"),
                Some(AdapterStatus::Unavailable { .. })
            ),
            "absent proofrig must be Unavailable, got {:?}",
            report.tools.get("proofrig")
        );
        assert!(
            !report
                .diagnostics
                .iter()
                .any(|d| d.code == "BULKHEAD_CLANG_MISSING" || d.code == "BULKHEAD_BPF_UNCOMPILED"),
            "bulkhead diagnostics must not fire when bulkhead is absent: {:?}",
            report.diagnostics
        );

        // Once bulkhead/ is present without compiled bpf/*.bpf.o, the diagnostic SHOULD fire.
        let present_root = dir.path().join("present-suite");
        std::fs::create_dir_all(present_root.join("bulkhead")).expect("mkdir bulkhead");
        let reg_present = EcosystemRegistry::new(EcosystemConfig::with_root(&present_root));
        let report_present = reg_present.doctor().await;
        assert!(
            report_present
                .diagnostics
                .iter()
                .any(|d| d.code == "BULKHEAD_CLANG_MISSING" || d.code == "BULKHEAD_BPF_UNCOMPILED"),
            "expected bulkhead diagnostic when bulkhead dir exists without .bpf.o"
        );

        // Exercise EcosystemRegistry::from_env, suite_root, to_inventory_report, and inspect_broken_shebang.
        let env_reg = EcosystemRegistry::from_env();
        assert!(!env_reg.suite_root().as_os_str().is_empty());
        assert_eq!(reg_present.suite_root(), present_root.as_path());
        let inv = report_present.to_inventory_report();
        assert_eq!(inv.tools.len(), report_present.tools.len());
        assert!(inv.chains.is_empty());

        // inspect_broken_shebang: directory -> None, non-shebang file -> None, valid shebang -> None, broken -> Some.
        assert_eq!(inspect_broken_shebang(dir.path()), None);
        let plain = dir.path().join("plain.txt");
        std::fs::write(&plain, "hello world\n").expect("write plain");
        assert_eq!(inspect_broken_shebang(&plain), None);
        let valid_sh = dir.path().join("valid.sh");
        std::fs::write(&valid_sh, "#!/bin/sh\necho ok\n").expect("write valid");
        assert_eq!(inspect_broken_shebang(&valid_sh), None);
        let broken_sh = dir.path().join("broken.sh");
        std::fs::write(&broken_sh, "#!/nonexistent/lodestone/venv/python3\n")
            .expect("write broken");
        assert_eq!(
            inspect_broken_shebang(&broken_sh).as_deref(),
            Some("/nonexistent/lodestone/venv/python3")
        );
    }
}
