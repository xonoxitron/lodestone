//! Isolated subprocess supervisor (`TokioCommandExecutor`), bounded `1 MiB` streaming
//! JSONL line reader (`read_line_capped`), and OSS passive binary registry (`BinaryRegistry`).
//!
//! Guarantees:
//! - Direct `argv` execution (never `/bin/sh -c`).
//! - `kill_on_drop(true)` + cooperative [`CancellationToken`] + hard wall-clock timeout.
//! - `GOMEMLIMIT` and `GOGC` resource ceilings derived from [`PodBudget`].
//! - Strict `stdout`/`stderr` separation so Go runtime warnings on `stderr` never pollute
//!   `stdout` JSONL telemetry.
//! - Bounded `read_line_capped(MAX_JSONL_LINE_BYTES = 1 MiB)` preventing OOM on adversarial
//!   or malformed single-line outputs, incrementing `parse_drop_count` / `dropped_lines`.

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lodestone_core::{
    sanitize_ansi_cwe150, AdapterStatus, CommandExecutor, CommandResult, CommandSpec, PodBudget,
    SecretRedactor, StageError, Trusted,
};
use regex::Regex;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

/// Maximum permitted byte length of a single JSONL line on child `stdout` (`1 MiB`).
pub const MAX_JSONL_LINE_BYTES: usize = 1024 * 1024;

/// Default maximum total `stdout` payload buffered across all lines (`32 MiB`) to prevent OOM.
pub const DEFAULT_MAX_TOTAL_STDOUT_BYTES: usize = 32 * 1024 * 1024;

/// Default maximum byte tail captured from child `stderr` (`64 KiB`).
pub const DEFAULT_MAX_STDERR_BYTES: usize = 64 * 1024;

const MAX_VERSION_PROBE_BYTES: u64 = 8 * 1024;

/// Minimal parent environment variables forwarded to isolated child subprocesses after
/// `.env_clear()`, preventing parent secrets (`LODESTONE_UI_CSRF`, LLM keys, cloud creds)
/// from leaking into external binaries.
const SAFE_SUBPROCESS_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

fn apply_sanitized_parent_env(cmd: &mut Command) {
    cmd.env_clear();
    for key in SAFE_SUBPROCESS_ENV_ALLOWLIST {
        if let Some(val) = env::var_os(key) {
            cmd.env(key, val);
        }
    }
}

#[cfg(unix)]
fn resolve_kill_binary() -> Option<&'static Path> {
    for candidate in ["/bin/kill", "/usr/bin/kill"] {
        let p = Path::new(candidate);
        if is_executable_file(p) {
            return Some(p);
        }
    }
    None
}

fn is_projectdiscovery_binary(name: &str) -> bool {
    matches!(
        name,
        "subfinder"
            | "chaos"
            | "dnsx"
            | "asnmap"
            | "tlsx"
            | "httpx"
            | "katana"
            | "nuclei"
            | "cdncheck"
            | "naabu"
            | "interactsh-client"
            | "mapcidr"
            | "shuffledns"
            | "alterx"
            | "uncover"
            | "cvemap"
            | "notify"
            | "pdtm"
            | "urlfinder"
            | "cloudlist"
            | "proxify"
    )
}

struct VersionProbeRegexes {
    labeled: Option<Regex>,
    v_semver: Option<Regex>,
    bare_semver: Option<Regex>,
}

fn version_probe_regexes() -> &'static VersionProbeRegexes {
    static RE: OnceLock<VersionProbeRegexes> = OnceLock::new();
    RE.get_or_init(|| VersionProbeRegexes {
        labeled: Regex::new(
            r"(?i)(?:current|engine)\s+version\s*:\s*v?\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z._-]+)?",
        )
        .ok(),
        v_semver: Regex::new(r"(?i)\bv\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z._-]+)?\b").ok(),
        bare_semver: Regex::new(r"\b\d+\.\d+(?:\.\d+)?(?:[-+][0-9A-Za-z._-]+)?\b").ok(),
    })
}

fn is_noise_or_banner_line(line: &str) -> bool {
    let upper = line.to_ascii_uppercase();
    if upper.starts_with("WARNING")
        || upper.starts_with("WARN:")
        || upper.starts_with("[WRN]")
        || upper.starts_with("ERROR")
        || upper.starts_with("ERR:")
        || upper.starts_with("FATAL")
        || upper.starts_with("FAILED ")
        || upper.starts_with("USAGE:")
    {
        return true;
    }
    let non_ws: usize = line.chars().filter(|c| !c.is_whitespace()).count();
    if non_ws == 0 {
        return true;
    }
    let alnum: usize = line.chars().filter(char::is_ascii_alphanumeric).count();
    // Reject ASCII-art banners (`__`, `_____ _    _____  __`, `/ __/__ ...`) with low alnum density.
    alnum < 2 || alnum * 10 < non_ws * 4
}

fn extract_clean_version_line(clean: &str) -> Option<String> {
    let re = version_probe_regexes();
    let lines: Vec<&str> = clean
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();

    // Pass 1: explicit labeled version lines (`Current Version: v...`, `Engine Version: v...`).
    if let Some(labeled) = &re.labeled {
        for &line in &lines {
            if labeled.is_match(line) {
                return Some(line.chars().take(128).collect());
            }
        }
    }

    // Pass 2: non-warning, non-banner line containing an explicit `vX.Y(.Z)` version token.
    if let Some(v_semver) = &re.v_semver {
        for &line in &lines {
            if !is_noise_or_banner_line(line) && v_semver.is_match(line) {
                return Some(line.chars().take(128).collect());
            }
        }
    }

    // Pass 3: non-warning, non-banner line containing a numeric `X.Y(.Z)` version token.
    if let Some(bare) = &re.bare_semver {
        for &line in &lines {
            if !is_noise_or_banner_line(line) && bare.is_match(line) {
                return Some(line.chars().take(128).collect());
            }
        }
    }

    // Pass 4: safe fallback to the first non-noise, non-banner text line.
    for &line in &lines {
        if !is_noise_or_banner_line(line) {
            return Some(line.chars().take(128).collect());
        }
    }

    None
}

/// Default passive inventory and diagnostic binaries tracked by [`BinaryRegistry`].
pub const KNOWN_PASSIVE_BINARIES: &[&str] = &[
    "subfinder",
    "chaos",
    "dnsx",
    "asnmap",
    "tlsx",
    "httpx",
    "katana",
    "nuclei",
    "cdncheck",
    "naabu",
];

/// Optional external headless browser binaries auto-detected separately from the core recon
/// inventory so `lodestone doctor` preserves its exact `17` core recon binary count while
/// reporting optional SPA renderer readiness independently.
pub const OPTIONAL_BROWSER_BINARIES: &[&str] = &["blood-browser"];

/// Outcome of a single bounded [`read_line_capped`] read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CappedLine {
    /// A valid UTF-8 line within `max_bytes` (trailing `\r\n` / `\n` stripped).
    Line(String),
    /// A line exceeded `max_bytes` and was drained without exceeding the memory cap.
    Oversized {
        /// Total bytes skipped for this oversized line (excluding the terminating `\n`).
        bytes_discarded: usize,
    },
    /// A line within `max_bytes` contained invalid UTF-8 bytes and was safely dropped.
    InvalidUtf8 {
        /// Byte length of the invalid line.
        bytes_len: usize,
    },
    /// End of stream reached cleanly.
    Eof,
}

/// Reads a single newline-delimited line from `reader` without EVER allocating more than
/// `max_bytes` of line memory.
///
/// If a line exceeds `max_bytes`, the buffer is immediately cleared and remaining bytes are
/// drained until `\n` or EOF so subsequent lines continue parsing cleanly while the caller
/// increments `parse_drop_count`.
///
/// # Errors
/// Propagates underlying I/O errors from `reader`.
pub async fn read_line_capped<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<CappedLine> {
    let effective_max = max_bytes.max(1);
    let mut buf: Vec<u8> = Vec::new();
    let mut discarding = false;
    let mut discarded_bytes: usize = 0;

    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            if discarding {
                return Ok(CappedLine::Oversized {
                    bytes_discarded: discarded_bytes,
                });
            }
            if buf.is_empty() {
                return Ok(CappedLine::Eof);
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(match String::from_utf8(buf) {
                Ok(line) => CappedLine::Line(line),
                Err(err) => CappedLine::InvalidUtf8 {
                    bytes_len: err.into_bytes().len(),
                },
            });
        }

        let (slice, found_nl, consume_len) = match chunk.iter().position(|&b| b == b'\n') {
            Some(pos) => (&chunk[..pos], true, pos + 1),
            None => (chunk, false, chunk.len()),
        };

        if discarding {
            discarded_bytes = discarded_bytes.saturating_add(slice.len());
            reader.consume(consume_len);
            if found_nl {
                return Ok(CappedLine::Oversized {
                    bytes_discarded: discarded_bytes,
                });
            }
            continue;
        }

        // Compute effective payload length if this chunk finishes the line with `\r\n`.
        let effective_slice = if found_nl && slice.last() == Some(&b'\r') {
            &slice[..slice.len() - 1]
        } else {
            slice
        };

        // Handle exact `effective_max` line followed by `\r\n` split across two buffer reads:
        // allow one pending trailing `\r` in `buf` while `!found_nl`, and strip it iff the
        // immediately following chunk starts with `\n` (`found_nl && slice.is_empty()`).
        let pending_cr_resolved = found_nl
            && slice.is_empty()
            && buf.len() == effective_max + 1
            && buf.last() == Some(&b'\r');
        if pending_cr_resolved {
            buf.pop();
            reader.consume(consume_len);
            return Ok(match String::from_utf8(buf) {
                Ok(line) => CappedLine::Line(line),
                Err(err) => CappedLine::InvalidUtf8 {
                    bytes_len: err.into_bytes().len(),
                },
            });
        }

        let projected_len = buf.len().saturating_add(effective_slice.len());
        let allow_pending_cr = !found_nl
            && projected_len == effective_max + 1
            && effective_slice.last() == Some(&b'\r');

        if projected_len > effective_max && !allow_pending_cr {
            discarded_bytes = buf.len().saturating_add(slice.len());
            buf.clear();
            buf.shrink_to(0);
            discarding = true;
            reader.consume(consume_len);
            if found_nl {
                return Ok(CappedLine::Oversized {
                    bytes_discarded: discarded_bytes,
                });
            }
            continue;
        }

        buf.extend_from_slice(effective_slice);
        reader.consume(consume_len);

        if found_nl {
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.len() > effective_max {
                return Ok(CappedLine::Oversized {
                    bytes_discarded: buf.len(),
                });
            }
            return Ok(match String::from_utf8(buf) {
                Ok(line) => CappedLine::Line(line),
                Err(err) => CappedLine::InvalidUtf8 {
                    bytes_len: err.into_bytes().len(),
                },
            });
        }
    }
}

/// Discovered metadata for an installed OSS inventory or diagnostic binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryInfo {
    /// Logical binary name (e.g. `"subfinder"`, `"chaos"`, `"dnsx"`).
    pub name: String,
    /// Resolved executable path on disk.
    pub path: PathBuf,
    /// Non-destructively probed version string (ANSI-sanitized), if available.
    pub version: Option<String>,
}

/// Registry discovering installed OSS passive inventory & diagnostic binaries across
/// `~/.local/bin`, `~/.pdtm/go/bin`, `/usr/local/bin`, `~/go/bin`, and `PATH`.
#[derive(Debug, Clone)]
pub struct BinaryRegistry {
    search_dirs: Vec<PathBuf>,
    discovered: BTreeMap<String, BinaryInfo>,
}

impl BinaryRegistry {
    /// Returns the canonical ordered binary search directories:
    /// `~/.local/bin`, `~/.pdtm/go/bin`, `/usr/local/bin`, `~/go/bin`, followed by `PATH`.
    #[must_use]
    pub fn standard_search_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
            dirs.push(home.join(".local/bin"));
            dirs.push(home.join(".pdtm/go/bin"));
            dirs.push(PathBuf::from("/usr/local/bin"));
            dirs.push(home.join("go/bin"));
        } else {
            dirs.push(PathBuf::from("/usr/local/bin"));
        }
        if let Some(path_var) = env::var_os("PATH") {
            for entry in env::split_paths(&path_var) {
                if !entry.as_os_str().is_empty() && !dirs.contains(&entry) {
                    dirs.push(entry);
                }
            }
        }
        dirs
    }

    /// Discovers all [`KNOWN_PASSIVE_BINARIES`] across standard directories without probing versions.
    #[must_use]
    pub fn discover_default() -> Self {
        Self::discover_in_dirs(Self::standard_search_dirs(), KNOWN_PASSIVE_BINARIES)
    }

    /// Discovers the requested `binary_names` across `search_dirs` (deterministic order).
    #[must_use]
    pub fn discover_in_dirs(search_dirs: Vec<PathBuf>, binary_names: &[&str]) -> Self {
        let mut discovered = BTreeMap::new();
        for &name in binary_names {
            if let Some(path) = locate_executable(&search_dirs, name) {
                discovered.insert(
                    name.to_owned(),
                    BinaryInfo {
                        name: name.to_owned(),
                        path,
                        version: None,
                    },
                );
            }
        }
        Self {
            search_dirs,
            discovered,
        }
    }

    /// Discovers [`KNOWN_PASSIVE_BINARIES`] and non-destructively probes each found binary's
    /// version string concurrently with a short bounded timeout.
    pub async fn discover_with_versions(search_dirs: Vec<PathBuf>, binary_names: &[&str]) -> Self {
        let mut registry = Self::discover_in_dirs(search_dirs, binary_names);
        let mut join_set: tokio::task::JoinSet<(String, Option<String>)> =
            tokio::task::JoinSet::new();
        for (name, info) in &registry.discovered {
            let name_owned = name.clone();
            let path = info.path.clone();
            join_set.spawn(async move {
                let version = probe_binary_version(&path, Duration::from_secs(3)).await;
                (name_owned, version)
            });
        }
        while let Some(joined) = join_set.join_next().await {
            if let Ok((name, version)) = joined {
                if let Some(entry) = registry.discovered.get_mut(&name) {
                    entry.version = version;
                }
            }
        }
        registry
    }

    /// Returns the configured search directories in priority order.
    #[must_use]
    pub fn search_dirs(&self) -> &[PathBuf] {
        &self.search_dirs
    }

    /// Looks up a previously discovered binary or searches configured directories on demand.
    #[must_use]
    pub fn resolve(&self, name: &str) -> Option<BinaryInfo> {
        if let Some(info) = self.discovered.get(name) {
            return Some(info.clone());
        }
        locate_executable(&self.search_dirs, name).map(|path| BinaryInfo {
            name: name.to_owned(),
            path,
            version: None,
        })
    }

    /// Resolves an optional binary (such as `"blood-browser"` from [`OPTIONAL_BROWSER_BINARIES`])
    /// across the registry's search directories without modifying [`Self::all`] or changing the
    /// core recon binary inventory count.
    #[must_use]
    pub fn resolve_optional(&self, name: &str) -> Option<BinaryInfo> {
        self.resolve(name)
    }

    /// Builds an optional-binary [`AdapterStatus`] report suitable for `lodestone doctor`
    /// without marking missing optional binaries as hard failures.
    #[must_use]
    pub fn optional_adapter_status(&self, name: &str) -> AdapterStatus {
        match self.resolve_optional(name) {
            Some(info) => AdapterStatus::Ready {
                location: info.path.display().to_string(),
                version: info.version,
            },
            None => AdapterStatus::DegradedNative {
                reason: format!(
                    "optional binary `{name}` not installed in standard search directories"
                ),
            },
        }
    }

    /// Returns all currently discovered binaries keyed by name.
    #[must_use]
    pub const fn all(&self) -> &BTreeMap<String, BinaryInfo> {
        &self.discovered
    }

    /// Builds an [`AdapterStatus`] report for `name` suitable for `lodestone doctor`.
    #[must_use]
    pub fn adapter_status(&self, name: &str) -> AdapterStatus {
        match self.resolve(name) {
            Some(info) => AdapterStatus::Ready {
                location: info.path.display().to_string(),
                version: info.version,
            },
            None => AdapterStatus::Unavailable {
                reason: format!("binary `{name}` not found in standard search directories"),
            },
        }
    }
}

fn locate_executable(search_dirs: &[PathBuf], name: &str) -> Option<PathBuf> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return None;
    }
    for dir in search_dirs {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let mode = meta.permissions().mode();
        if let Some((euid, egid, groups)) = current_effective_unix_ids() {
            if euid == 0 {
                return mode & 0o111 != 0;
            }
            if meta.uid() == euid {
                return mode & 0o100 != 0;
            }
            if meta.gid() == egid || groups.contains(&meta.gid()) {
                return mode & 0o010 != 0;
            }
            return mode & 0o001 != 0;
        }
        mode & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[cfg(unix)]
fn current_effective_unix_ids() -> Option<(u32, u32, Vec<u32>)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut euid: Option<u32> = None;
    let mut egid: Option<u32> = None;
    let mut groups: Vec<u32> = Vec::new();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            // Fields: real, effective, saved, filesystem
            euid = rest.split_whitespace().nth(1)?.parse::<u32>().ok();
        } else if let Some(rest) = line.strip_prefix("Gid:") {
            egid = rest.split_whitespace().nth(1)?.parse::<u32>().ok();
        } else if let Some(rest) = line.strip_prefix("Groups:") {
            groups = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<u32>().ok())
                .collect();
        }
    }
    Some((euid?, egid?, groups))
}

/// Non-destructively probes a binary's version via `-silent -version` (for ProjectDiscovery
/// binaries), `-version`, and `--version`, requiring a successful exit status, sanitized child
/// environment, bounded output reads, ANSI sanitization, [`SecretRedactor`] scrubbing, and
/// structured version-token extraction (ignoring ASCII banners and warning/error lines).
pub async fn probe_binary_version(path: &Path, timeout: Duration) -> Option<String> {
    let bin_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    // `massdns` has no `-version` or `--version` flag; invoking it treats `-version` as a
    // domain filename and prints an error on stderr.
    if bin_name == "massdns" {
        return None;
    }

    let flag_sets: &[&[&str]] = if is_projectdiscovery_binary(&bin_name) {
        &[&["-silent", "-version"], &["-version"], &["--version"]]
    } else {
        &[&["-version"], &["--version"]]
    };

    let redactor = SecretRedactor::new();
    for flags in flag_sets {
        let mut cmd = Command::new(path);
        apply_sanitized_parent_env(&mut cmd);
        cmd.args(*flags)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);

        let Ok(mut child) = cmd.spawn() else {
            continue;
        };
        let pgid = child.id();
        let Some(stdout) = child.stdout.take() else {
            if let Some(pid) = pgid {
                kill_process_group_safe(pid).await;
            }
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            continue;
        };
        let Some(stderr) = child.stderr.take() else {
            if let Some(pid) = pgid {
                kill_process_group_safe(pid).await;
            }
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            continue;
        };

        let out_fut = async {
            let out_task = async move {
                let mut buf = Vec::new();
                let mut reader = stdout;
                let _ = (&mut reader)
                    .take(MAX_VERSION_PROBE_BYTES)
                    .read_to_end(&mut buf)
                    .await;
                // Drain remaining bytes in O(1) memory and drop the read FD immediately so
                // verbose binaries writing >64 KiB never deadlock on a full kernel pipe buffer.
                let _ = tokio::io::copy(&mut reader, &mut tokio::io::sink()).await;
                drop(reader);
                buf
            };
            let err_task = async move {
                let mut buf = Vec::new();
                let mut reader = stderr;
                let _ = (&mut reader)
                    .take(MAX_VERSION_PROBE_BYTES)
                    .read_to_end(&mut buf)
                    .await;
                let _ = tokio::io::copy(&mut reader, &mut tokio::io::sink()).await;
                drop(reader);
                buf
            };
            let (out_buf, err_buf, status) = tokio::join!(out_task, err_task, child.wait());
            (out_buf, err_buf, status)
        };

        let Ok((out_buf, err_buf, status)) = tokio::time::timeout(timeout, out_fut).await else {
            // Signal the process group BEFORE killing/reaping the leader to avoid PID reuse.
            if let Some(pid) = pgid {
                kill_process_group_safe(pid).await;
            }
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
            continue;
        };

        if !status.is_ok_and(|s| s.success()) {
            continue;
        }

        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out_buf),
            String::from_utf8_lossy(&err_buf)
        );
        let clean = redactor.scrub(&sanitize_ansi_cwe150(&combined));
        if let Some(version) = extract_clean_version_line(&clean) {
            return Some(version);
        }
    }
    None
}

async fn kill_process_group_safe(pgid: u32) {
    #[cfg(unix)]
    {
        if pgid == 0 {
            return;
        }
        let Some(kill_bin) = resolve_kill_binary() else {
            return;
        };
        let target = format!("-{pgid}");
        if let Ok(mut cmd) = Command::new(kill_bin)
            .env_clear()
            .args(["-KILL", "--", &target])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
        {
            let _ = tokio::time::timeout(Duration::from_millis(500), cmd.wait()).await;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pgid;
    }
}

/// Builds a [`CommandSpec`] pre-populated with safe [`PodBudget`] `GOMEMLIMIT`, `GOGC`,
/// `1 MiB` stdout line cap, and `64 KiB` stderr tail cap.
#[must_use]
pub fn build_budgeted_command_spec(
    program: PathBuf,
    args: Vec<String>,
    extra_env: BTreeMap<String, String>,
    timeout_secs: u64,
    budget: PodBudget,
) -> CommandSpec {
    let mut env = BTreeMap::new();
    env.insert(
        "GOMEMLIMIT".into(),
        format!("{}MiB", budget.go_mem_limit_mib),
    );
    env.insert("GOGC".into(), budget.go_gc_percent.to_string());
    for (k, v) in extra_env {
        env.insert(k, v);
    }
    CommandSpec {
        program,
        args,
        env,
        timeout_secs: timeout_secs.max(1),
        max_stdout_line_bytes: MAX_JSONL_LINE_BYTES,
        max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
    }
}

/// Isolated async subprocess executor implementing [`CommandExecutor`].
///
/// Enforces:
/// - `kill_on_drop(true)`
/// - `GOMEMLIMIT` / `GOGC` defaults from [`PodBudget`]
/// - Bounded concurrency semaphore (`PodBudget::max_external_procs`)
/// - Strict `stdout` / `stderr` separation (Go stderr warnings never leak into `stdout_lines`)
/// - Bounded [`read_line_capped`] stdout reads (`MAX_JSONL_LINE_BYTES = 1 MiB`) tracking `dropped_lines`
/// - Secret-redacted, ANSI-sanitized capped `stderr_tail` (`64 KiB`).
#[derive(Debug, Clone)]
pub struct TokioCommandExecutor {
    pod_budget: PodBudget,
    proc_slots: Arc<Semaphore>,
    max_total_stdout_bytes: usize,
}

impl TokioCommandExecutor {
    /// Creates a new [`TokioCommandExecutor`] governed by `pod_budget`.
    #[must_use]
    pub fn new(pod_budget: PodBudget) -> Self {
        let slots = pod_budget.max_external_procs.max(1);
        Self {
            pod_budget,
            proc_slots: Arc::new(Semaphore::new(slots)),
            max_total_stdout_bytes: DEFAULT_MAX_TOTAL_STDOUT_BYTES,
        }
    }

    /// Overrides the total `stdout` byte budget buffered across all lines (excess lines are
    /// drained and counted in `dropped_lines` without OOM).
    #[must_use]
    pub fn with_max_total_stdout_bytes(mut self, max_bytes: usize) -> Self {
        self.max_total_stdout_bytes = max_bytes.max(1024);
        self
    }

    /// Returns the configured [`PodBudget`].
    #[must_use]
    pub const fn pod_budget(&self) -> PodBudget {
        self.pod_budget
    }

    /// Returns the current number of available concurrency permits (primarily for diagnostics/tests).
    #[must_use]
    pub fn available_permits(&self) -> usize {
        self.proc_slots.available_permits()
    }
}

async fn drain_capped_stderr<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
) -> std::io::Result<String> {
    let cap = max_bytes.max(1);
    let mut ring: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        ring.extend_from_slice(&chunk[..n]);
        if ring.len() > cap {
            let mut excess = ring.len() - cap;
            // Advance past any UTF-8 continuation bytes (10xxxxxx) so we never slice
            // mid-codepoint and inject spurious U+FFFD replacement characters.
            while excess < ring.len() && (ring[excess] & 0xC0) == 0x80 {
                excess += 1;
            }
            ring.drain(..excess);
        }
    }
    let raw = String::from_utf8_lossy(&ring);
    let ansi_clean = sanitize_ansi_cwe150(&raw);
    Ok(SecretRedactor::new().scrub(&ansi_clean))
}

#[async_trait]
impl CommandExecutor for TokioCommandExecutor {
    async fn run(
        &self,
        spec: Trusted<CommandSpec>,
        cancel: CancellationToken,
    ) -> Result<CommandResult, StageError> {
        let started = Instant::now();
        let spec = spec.into_inner();

        let _permit = tokio::select! {
            () = cancel.cancelled() => {
                return Err(StageError::CancelledOrTimeout(
                    "cancelled while waiting for subprocess slot".into(),
                ));
            }
            permit = self.proc_slots.acquire() => {
                permit.map_err(|e| StageError::ExecutionFailed(format!("semaphore closed: {e}")))?
            }
        };

        let mut cmd = Command::new(&spec.program);
        apply_sanitized_parent_env(&mut cmd);
        cmd.args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);

        // Inject pod-budget GOMEMLIMIT/GOGC defaults unless explicitly supplied in spec.env.
        if !spec.env.contains_key("GOMEMLIMIT") {
            cmd.env(
                "GOMEMLIMIT",
                format!("{}MiB", self.pod_budget.go_mem_limit_mib),
            );
        }
        if !spec.env.contains_key("GOGC") {
            cmd.env("GOGC", self.pod_budget.go_gc_percent.to_string());
        }
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                StageError::BinaryUnavailable(spec.program.display().to_string())
            } else {
                StageError::Io(err)
            }
        })?;
        let pgid = child.id();

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| StageError::ExecutionFailed("failed to capture child stdout".into()))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| StageError::ExecutionFailed("failed to capture child stderr".into()))?;

        let max_line = if spec.max_stdout_line_bytes == 0 {
            MAX_JSONL_LINE_BYTES
        } else {
            spec.max_stdout_line_bytes
        };
        let max_stderr = if spec.max_stderr_bytes == 0 {
            DEFAULT_MAX_STDERR_BYTES
        } else {
            spec.max_stderr_bytes
        };
        let max_total_stdout = self.max_total_stdout_bytes;

        let mut stdout_task = tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut lines = Vec::new();
            let mut dropped_lines: u64 = 0;
            let mut total_bytes: usize = 0;
            loop {
                match read_line_capped(&mut reader, max_line).await? {
                    CappedLine::Line(line) => {
                        let next_total = total_bytes.saturating_add(line.len());
                        if next_total > max_total_stdout {
                            dropped_lines = dropped_lines.saturating_add(1);
                        } else {
                            total_bytes = next_total;
                            lines.push(line);
                        }
                    }
                    CappedLine::Oversized { .. } | CappedLine::InvalidUtf8 { .. } => {
                        dropped_lines = dropped_lines.saturating_add(1);
                    }
                    CappedLine::Eof => break,
                }
            }
            Ok::<(Vec<String>, u64), std::io::Error>((lines, dropped_lines))
        });

        let mut stderr_task =
            tokio::spawn(async move { drain_capped_stderr(stderr, max_stderr).await });

        let timeout = Duration::from_secs(spec.timeout_secs.max(1));
        let deadline = tokio::time::Instant::now() + timeout;

        // Wait for child exit AND full pipe draining inside the SAME timeout + cancel envelope
        // so background grandchildren inheriting stdout/stderr FDs can never hang the runner
        // or permanently leak `proc_slots` permits.
        let run_all = async {
            let status = child.wait().await?;
            let (out_res, err_res) = tokio::join!(&mut stdout_task, &mut stderr_task);
            let (stdout_lines, dropped_lines) = out_res.map_err(|e| {
                StageError::ExecutionFailed(format!("stdout reader join error: {e}"))
            })??;
            let stderr_tail = err_res.map_err(|e| {
                StageError::ExecutionFailed(format!("stderr reader join error: {e}"))
            })??;
            Ok::<(std::process::ExitStatus, Vec<String>, u64, String), StageError>((
                status,
                stdout_lines,
                dropped_lines,
                stderr_tail,
            ))
        };

        let outcome = tokio::select! {
            () = cancel.cancelled() => {
                Err(StageError::CancelledOrTimeout("subprocess cancelled".into()))
            }
            () = tokio::time::sleep_until(deadline) => {
                Err(StageError::CancelledOrTimeout(format!(
                    "subprocess timed out after {}s",
                    spec.timeout_secs
                )))
            }
            res = run_all => res,
        };

        let (exit_status, stdout_lines, dropped_lines, stderr_tail) = match outcome {
            Ok(v) => v,
            Err(err) => {
                stdout_task.abort();
                stderr_task.abort();
                // Signal `-pgid` BEFORE killing/reaping the leader to prevent PID-reuse races,
                // and bound `child.wait()` so an unkillable child cannot stall shutdown forever.
                if let Some(pid) = pgid {
                    kill_process_group_safe(pid).await;
                }
                let _ = child.kill().await;
                let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                return Err(err);
            }
        };

        Ok(CommandResult {
            exit_code: exit_status.code(),
            stdout_lines,
            stderr_tail,
            dropped_lines,
            elapsed_ms: started.elapsed().as_millis() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use lodestone_core::PodProfile;

    use super::*;

    #[tokio::test]
    async fn read_line_capped_drops_oversized_1mib_line_and_continues_cleanly() {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"{\"host\":\"first.example.com\"}\n");
        // Oversized line exceeding MAX_JSONL_LINE_BYTES (1 MiB + 128 bytes).
        payload.extend(std::iter::repeat_n(b'A', MAX_JSONL_LINE_BYTES + 128));
        payload.push(b'\n');
        payload.extend_from_slice(b"{\"host\":\"third.example.com\"}\r\n");

        let mut reader = BufReader::new(Cursor::new(payload));

        let l1 = read_line_capped(&mut reader, MAX_JSONL_LINE_BYTES)
            .await
            .expect("line 1");
        assert_eq!(
            l1,
            CappedLine::Line("{\"host\":\"first.example.com\"}".into())
        );

        let l2 = read_line_capped(&mut reader, MAX_JSONL_LINE_BYTES)
            .await
            .expect("line 2");
        assert_eq!(
            l2,
            CappedLine::Oversized {
                bytes_discarded: MAX_JSONL_LINE_BYTES + 128
            }
        );

        let l3 = read_line_capped(&mut reader, MAX_JSONL_LINE_BYTES)
            .await
            .expect("line 3");
        assert_eq!(
            l3,
            CappedLine::Line("{\"host\":\"third.example.com\"}".into())
        );

        let eof = read_line_capped(&mut reader, MAX_JSONL_LINE_BYTES)
            .await
            .expect("eof");
        assert_eq!(eof, CappedLine::Eof);
    }

    #[tokio::test]
    async fn tokio_executor_isolates_stderr_injects_go_env_and_drops_oversized_lines() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script_path = dir.path().join("emit_telemetry.sh");
        let script = r#"#!/bin/sh
printf 'go: warning noisy stderr banner GOMEMLIMIT=%s GOGC=%s\n' "$GOMEMLIMIT" "$GOGC" >&2
printf '{"ok":1,"gomem":"%s","gogc":"%s"}\n' "$GOMEMLIMIT" "$GOGC"
head -c 200 /dev/zero | tr '\0' 'X'
printf '\n'
printf '{"ok":2}\n'
"#;
        std::fs::write(&script_path, script).expect("write script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&script_path).expect("meta").permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&script_path, perms).expect("chmod");
        }

        let budget = PodProfile::Small2Gb.budget();
        let exec = TokioCommandExecutor::new(budget);
        let spec = CommandSpec {
            program: script_path,
            args: Vec::new(),
            env: BTreeMap::new(),
            timeout_secs: 10,
            // Deliberately small line cap (64 bytes) to trigger dropped_lines on the 200-byte line.
            max_stdout_line_bytes: 64,
            max_stderr_bytes: 4096,
        };

        let result = exec
            .run(Trusted::new(spec), CancellationToken::new())
            .await
            .expect("run");

        assert_eq!(result.exit_code, Some(0));
        // Stderr warnings MUST NOT appear in stdout_lines.
        assert_eq!(result.stdout_lines.len(), 2);
        assert_eq!(result.dropped_lines, 1);
        assert!(result.stdout_lines[0].contains("\"gomem\":\"700MiB\""));
        assert!(result.stdout_lines[0].contains("\"gogc\":\"50\""));
        assert_eq!(result.stdout_lines[1], "{\"ok\":2}");
        assert!(result.stderr_tail.contains("noisy stderr banner"));
        assert!(result.stderr_tail.contains("GOMEMLIMIT=700MiB"));
    }

    #[tokio::test]
    async fn binary_registry_discovers_executables_and_probes_version() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin_path = dir.path().join("mocktool");
        std::fs::write(&bin_path, "#!/bin/sh\necho 'mocktool v1.2.3'\n").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&bin_path).expect("meta").permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&bin_path, perms).expect("chmod");
        }

        let registry =
            BinaryRegistry::discover_with_versions(vec![dir.path().to_path_buf()], &["mocktool"])
                .await;
        let info = registry.resolve("mocktool").expect("discovered");
        assert_eq!(info.path, bin_path);
        assert_eq!(info.version.as_deref(), Some("mocktool v1.2.3"));
        assert!(matches!(
            registry.adapter_status("mocktool"),
            AdapterStatus::Ready { .. }
        ));
        assert!(matches!(
            registry.adapter_status("nonexistent_bin_xyz"),
            AdapterStatus::Unavailable { .. }
        ));
    }

    #[tokio::test]
    async fn tokio_executor_honors_cancellation_token() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script_path = dir.path().join("sleep_slow.sh");
        std::fs::write(&script_path, "#!/bin/sh\nsleep 30\n").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&script_path).expect("meta").permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&script_path, perms).expect("chmod");
        }

        let exec = TokioCommandExecutor::new(PodProfile::Standard4Gb.budget());
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            trigger.cancel();
        });

        let spec = build_budgeted_command_spec(
            script_path,
            Vec::new(),
            BTreeMap::new(),
            30,
            PodProfile::Standard4Gb.budget(),
        );
        let res = exec.run(Trusted::new(spec), cancel).await;
        assert!(matches!(res, Err(StageError::CancelledOrTimeout(_))));
    }

    #[tokio::test]
    async fn read_line_capped_handles_eof_no_newline_empty_crlf_invalid_utf8_and_split_crlf_boundary(
    ) {
        // 1. Exact `max_bytes` + `\r\n` split right between `\r` and `\n` across BufReader capacity!
        let max_bytes = 8;
        let split_payload = b"12345678\r\nnext\r\n\r\ntail_no_nl";
        let mut split_reader = BufReader::with_capacity(max_bytes + 1, Cursor::new(split_payload));
        assert_eq!(
            read_line_capped(&mut split_reader, max_bytes)
                .await
                .expect("exact max + crlf split"),
            CappedLine::Line("12345678".into())
        );
        assert_eq!(
            read_line_capped(&mut split_reader, max_bytes)
                .await
                .expect("next line"),
            CappedLine::Line("next".into())
        );
        // Empty `\r\n` line -> empty String (not EOF).
        assert_eq!(
            read_line_capped(&mut split_reader, max_bytes)
                .await
                .expect("empty crlf"),
            CappedLine::Line(String::new())
        );
        // Trailing line without newline at EOF -> oversized because len 10 > 8.
        assert_eq!(
            read_line_capped(&mut split_reader, max_bytes)
                .await
                .expect("oversized eof"),
            CappedLine::Oversized {
                bytes_discarded: 10
            }
        );

        // 2. Valid EOF without trailing newline + invalid UTF-8 line + `\r` NOT followed by `\n`.
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&[0xff, 0xfe, b'\n']);
        mixed.extend_from_slice(b"12345678\rX\n");
        mixed.extend_from_slice(b"12345678\r\r\n");
        mixed.extend_from_slice(b"eof_ok");
        let mut mixed_reader = BufReader::with_capacity(max_bytes + 1, Cursor::new(mixed));
        assert_eq!(
            read_line_capped(&mut mixed_reader, max_bytes)
                .await
                .expect("invalid utf8"),
            CappedLine::InvalidUtf8 { bytes_len: 2 }
        );
        assert!(matches!(
            read_line_capped(&mut mixed_reader, max_bytes)
                .await
                .expect("cr followed by X"),
            CappedLine::Oversized { .. }
        ));
        assert!(matches!(
            read_line_capped(&mut mixed_reader, max_bytes)
                .await
                .expect("double cr"),
            CappedLine::Oversized { .. }
        ));
        assert_eq!(
            read_line_capped(&mut mixed_reader, max_bytes)
                .await
                .expect("eof no newline"),
            CappedLine::Line("eof_ok".into())
        );
        assert_eq!(
            read_line_capped(&mut mixed_reader, max_bytes)
                .await
                .expect("eof"),
            CappedLine::Eof
        );
    }

    #[tokio::test]
    async fn drain_capped_stderr_respects_utf8_char_boundary_and_concurrent_64k_pipe() {
        // Multi-byte UTF-8 `'€'` (3 bytes: E2 82 AC) repeated so cap cuts mid-codepoint.
        let payload = "€".repeat(30); // 90 bytes
        let drained = drain_capped_stderr(Cursor::new(payload.as_bytes()), 10)
            .await
            .expect("drain utf8");
        assert!(
            !drained.contains('\u{FFFD}'),
            "drain_capped_stderr sliced mid-UTF-8 char: {drained:?}"
        );
        assert!(drained.len() <= 10);
        assert_eq!(drained, "€€€");

        // Live subprocess writing >128 KiB to both stdout & stderr concurrently without deadlock.
        let dir = tempfile::tempdir().expect("tempdir");
        let script_path = dir.path().join("noisy_both.sh");
        let script = "#!/bin/sh\nawk 'BEGIN { for (i=0; i<2000; i++) { printf(\"{\\\"i\\\":%d,\\\"pad\\\":\\\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\\"}\\n\", i); printf(\"err_line_%04d_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\\n\", i) > \"/dev/stderr\" } }'\n";
        std::fs::write(&script_path, script).expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        let exec = TokioCommandExecutor::new(PodProfile::Standard4Gb.budget());
        let spec = build_budgeted_command_spec(
            script_path,
            Vec::new(),
            BTreeMap::new(),
            10,
            PodProfile::Standard4Gb.budget(),
        );
        let res = exec
            .run(Trusted::new(spec), CancellationToken::new())
            .await
            .expect("64k concurrent drain");
        assert_eq!(res.exit_code, Some(0));
        assert_eq!(res.stdout_lines.len(), 2000);
        assert!(res.stderr_tail.len() <= DEFAULT_MAX_STDERR_BYTES);
        assert!(res.stderr_tail.contains("err_line_1999"));
    }

    #[tokio::test]
    async fn tokio_executor_grandchild_fd_leak_times_out_cleanly_and_releases_permit() {
        let budget = PodProfile::Small2Gb.budget();
        let initial_permits = budget.max_external_procs.max(1);
        let exec = TokioCommandExecutor::new(budget);
        let spec = CommandSpec {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".into(), "sleep 30 & echo ok".into()],
            env: BTreeMap::new(),
            timeout_secs: 1,
            max_stdout_line_bytes: MAX_JSONL_LINE_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        };
        let started = Instant::now();
        let res = exec.run(Trusted::new(spec), CancellationToken::new()).await;
        assert!(
            matches!(res, Err(StageError::CancelledOrTimeout(_))),
            "expected CancelledOrTimeout on grandchild FD leak, got: {res:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "executor hung waiting for grandchild FD (elapsed={:?})",
            started.elapsed()
        );
        assert_eq!(
            exec.available_permits(),
            initial_permits,
            "semaphore permit must be released after grandchild timeout"
        );
    }

    #[tokio::test]
    async fn tokio_executor_caps_total_stdout_bytes_and_probe_scrubs_secrets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let flood_script = dir.path().join("flood.sh");
        std::fs::write(
            &flood_script,
            "#!/bin/sh\nawk 'BEGIN { for (i=0; i<300; i++) printf(\"line_%04d_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\\n\", i) }'\n",
        )
        .expect("write");
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let secret_ver = dir.path().join("secret_ver");
        std::fs::write(
            &secret_ver,
            format!(
                "#!/bin/sh\nprintf '\\033[31mtool v9.9 {aws_tok}\\033[0m\\n'\nhead -c 32768 /dev/zero | tr '\\0' 'Z'\n"
            ),
        )
        .expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&flood_script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
            std::fs::set_permissions(&secret_ver, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }

        let exec = TokioCommandExecutor::new(PodProfile::Small2Gb.budget())
            .with_max_total_stdout_bytes(2048);
        let spec = build_budgeted_command_spec(
            flood_script,
            Vec::new(),
            BTreeMap::new(),
            10,
            PodProfile::Small2Gb.budget(),
        );
        let res = exec
            .run(Trusted::new(spec), CancellationToken::new())
            .await
            .expect("capped flood");
        let total_kept: usize = res.stdout_lines.iter().map(String::len).sum();
        assert!(total_kept <= 2048);
        assert!(res.dropped_lines > 100);

        let ver = probe_binary_version(&secret_ver, Duration::from_secs(3))
            .await
            .expect("version");
        assert!(!ver.contains(&aws_tok));
        assert!(!ver.contains('\u{1b}'));
        assert!(ver.contains("tool v9.9"));
    }

    #[test]
    fn binary_registry_rejects_broken_symlink_and_unexecutable_owner_bits() {
        let dir = tempfile::tempdir().expect("tempdir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let broken = dir.path().join("broken_tool");
            std::os::unix::fs::symlink(dir.path().join("does_not_exist"), &broken)
                .expect("symlink");

            let no_owner_exec = dir.path().join("owner_no_exec");
            std::fs::write(&no_owner_exec, "#!/bin/sh\necho hi\n").expect("write");
            // Group & other execute bits set, owner execute bit CLEAR (0o055).
            std::fs::set_permissions(&no_owner_exec, std::fs::Permissions::from_mode(0o055))
                .expect("chmod");

            let reg = BinaryRegistry::discover_in_dirs(
                vec![dir.path().to_path_buf()],
                &["broken_tool", "owner_no_exec"],
            );
            assert!(reg.resolve("broken_tool").is_none());
            // When running as non-root, owner permission 0o055 denies execution even though mode & 0o111 != 0.
            if let Some((euid, _, _)) = current_effective_unix_ids() {
                if euid != 0 {
                    assert!(
                        reg.resolve("owner_no_exec").is_none(),
                        "POSIX owner without 0o100 bit must not pass discovery"
                    );
                }
            }
        }
        // Traversal names rejected.
        let reg = BinaryRegistry::discover_in_dirs(vec![dir.path().to_path_buf()], &[]);
        assert!(reg.resolve("../sh").is_none());
        assert!(reg.resolve("").is_none());
    }

    #[test]
    fn binary_registry_accessors_and_default_discovery_paths() {
        let dirs = BinaryRegistry::standard_search_dirs();
        assert!(!dirs.is_empty());
        let reg = BinaryRegistry::discover_default();
        assert_eq!(reg.search_dirs().len(), dirs.len());
        let _ = reg.all();
        let exec = TokioCommandExecutor::new(PodProfile::Performance8Gb.budget());
        assert_eq!(
            exec.pod_budget().max_external_procs,
            PodProfile::Performance8Gb.budget().max_external_procs
        );
    }

    #[tokio::test]
    async fn tokio_executor_missing_binary_and_cancelled_slot_wait() {
        let mut budget = PodProfile::Small2Gb.budget();
        budget.max_external_procs = 1;
        let exec = TokioCommandExecutor::new(budget);

        let missing = build_budgeted_command_spec(
            PathBuf::from("/nonexistent/lodestone-missing-bin-xyz"),
            Vec::new(),
            BTreeMap::new(),
            5,
            budget,
        );
        let err = exec
            .run(Trusted::new(missing), CancellationToken::new())
            .await;
        assert!(matches!(err, Err(StageError::BinaryUnavailable(_))));

        // Hold the sole semaphore slot with a sleeper and cancel a second waiter immediately.
        let sleeper = build_budgeted_command_spec(
            PathBuf::from("/bin/sh"),
            vec!["-c".into(), "sleep 2".into()],
            BTreeMap::new(),
            5,
            budget,
        );
        let cancel_first = CancellationToken::new();
        let exec_clone = exec.clone();
        let cf = cancel_first.clone();
        let first_task =
            tokio::spawn(async move { exec_clone.run(Trusted::new(sleeper), cf).await });
        tokio::time::sleep(Duration::from_millis(50)).await;

        let cancel_waiter = CancellationToken::new();
        cancel_waiter.cancel();
        let waiter_spec = build_budgeted_command_spec(
            PathBuf::from("/bin/sh"),
            vec!["-c".into(), "echo hi".into()],
            BTreeMap::new(),
            5,
            budget,
        );
        let wait_res = exec.run(Trusted::new(waiter_spec), cancel_waiter).await;
        assert!(matches!(wait_res, Err(StageError::CancelledOrTimeout(_))));

        cancel_first.cancel();
        let _ = first_task.await;
    }

    #[tokio::test]
    async fn read_line_capped_zero_cap_empty_stream_and_oversized_eof() {
        let mut empty = BufReader::new(Cursor::new(b"".as_slice()));
        assert_eq!(
            read_line_capped(&mut empty, 0).await.expect("eof"),
            CappedLine::Eof
        );

        let mut single = BufReader::new(Cursor::new(b"a\nbb".as_slice()));
        assert_eq!(
            read_line_capped(&mut single, 0)
                .await
                .expect("clamped to 1"),
            CappedLine::Line("a".into())
        );
        assert_eq!(
            read_line_capped(&mut single, 0)
                .await
                .expect("oversized eof"),
            CappedLine::Oversized { bytes_discarded: 2 }
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn probe_binary_version_does_not_deadlock_on_verbose_output_over_64kib() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().expect("tempdir");
        let script = dir.path().join("verbose_version_tool");
        // Write >128 KiB to both stdout and stderr (well past the 64 KiB Linux pipe buffer).
        let body = "#!/bin/sh\n\
            printf 'verbose-tool v9.8.7\\n'\n\
            dd if=/dev/zero bs=1024 count=160 2>/dev/null | tr '\\0' 'A'\n\
            dd if=/dev/zero bs=1024 count=160 2>/dev/null | tr '\\0' 'B' >&2\n\
            exit 0\n";
        std::fs::write(&script, body).expect("write script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let start = std::time::Instant::now();
        let ver = probe_binary_version(&script, Duration::from_secs(3)).await;
        let elapsed = start.elapsed();

        assert_eq!(ver.as_deref(), Some("verbose-tool v9.8.7"));
        assert!(
            elapsed < Duration::from_secs(2),
            "probe_binary_version must not stall on pipe buffer; took {elapsed:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn probe_binary_version_skips_ascii_banners_warnings_nonzero_and_massdns() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().expect("tempdir");

        // 1. ProjectDiscovery-style tool with `-silent -version` AND ASCII banner fallback.
        let httpx_bin = dir.path().join("httpx");
        std::fs::write(
            &httpx_bin,
            "#!/bin/sh\n\
            if [ \"$1\" = \"-silent\" ] && [ \"$2\" = \"-version\" ]; then\n\
                echo '[INF] Current Version: v1.6.10'\n\
                exit 0\n\
            fi\n\
            echo '__'\n\
            echo '_____ _    _____  __'\n\
            echo '[INF] Current Version: v1.6.10'\n\
            exit 0\n",
        )
        .expect("write httpx");
        std::fs::set_permissions(&httpx_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        let httpx_ver = probe_binary_version(&httpx_bin, Duration::from_secs(3)).await;
        assert_eq!(httpx_ver.as_deref(), Some("[INF] Current Version: v1.6.10"));

        // 2. Nuclei-style warning banner before Engine Version line.
        let nuclei_bin = dir.path().join("nuclei");
        std::fs::write(
            &nuclei_bin,
            "#!/bin/sh\n\
            echo 'WARNING: sonic/ast only supports go1.17~go1.23' >&2\n\
            echo '__'\n\
            echo '[INF] Nuclei Engine Version: v3.3.5'\n\
            exit 0\n",
        )
        .expect("write nuclei");
        std::fs::set_permissions(&nuclei_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        let nuclei_ver = probe_binary_version(&nuclei_bin, Duration::from_secs(3)).await;
        assert_eq!(
            nuclei_ver.as_deref(),
            Some("[INF] Nuclei Engine Version: v3.3.5")
        );

        // 3. massdns has no `-version` flag -> returns None without error string.
        let massdns_bin = dir.path().join("massdns");
        std::fs::write(
            &massdns_bin,
            "#!/bin/sh\necho 'Failed to open domain file \"-version\".' >&2\nexit 1\n",
        )
        .expect("write massdns");
        std::fs::set_permissions(&massdns_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        assert_eq!(
            probe_binary_version(&massdns_bin, Duration::from_secs(3)).await,
            None
        );

        // 4. Non-zero exit binary must return None (never error text).
        let failing_bin = dir.path().join("badtool");
        std::fs::write(
            &failing_bin,
            "#!/bin/sh\necho 'unknown flag -version' >&2\nexit 2\n",
        )
        .expect("write badtool");
        std::fs::set_permissions(&failing_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        assert_eq!(
            probe_binary_version(&failing_bin, Duration::from_secs(3)).await,
            None
        );

        // 5. Pure ASCII banner without version line returns None.
        let banner_only = dir.path().join("bannertool");
        std::fs::write(
            &banner_only,
            "#!/bin/sh\necho '__'\necho '_____ _    _____  __'\nexit 0\n",
        )
        .expect("write bannertool");
        std::fs::set_permissions(&banner_only, std::fs::Permissions::from_mode(0o755))
            .expect("chmod");
        assert_eq!(
            probe_binary_version(&banner_only, Duration::from_secs(3)).await,
            None
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_executor_clears_parent_env_and_forwards_only_allowlist_and_spec_env() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().expect("tempdir");
        let dump_env = dir.path().join("dump_env.sh");
        std::fs::write(
            &dump_env,
            "#!/bin/sh\nprintf 'EXPLICIT=%s|CARGO_PKG=%s|HAS_PATH=%s\\n' \"$LODESTONE_EXPLICIT_TEST\" \"$CARGO_PKG_NAME\" \"$([ -n \"$PATH\" ] && echo yes || echo no)\"\n",
        )
        .expect("write dump_env");
        std::fs::set_permissions(&dump_env, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let exec = TokioCommandExecutor::new(PodProfile::Small2Gb.budget());
        let mut extra = BTreeMap::new();
        extra.insert("LODESTONE_EXPLICIT_TEST".into(), "allowed_val".into());
        let spec = build_budgeted_command_spec(
            PathBuf::from("/bin/sh"),
            vec![dump_env.display().to_string()],
            extra,
            5,
            PodProfile::Small2Gb.budget(),
        );
        let res = exec
            .run(Trusted::new(spec), CancellationToken::new())
            .await
            .expect("run dump_env");
        assert_eq!(res.exit_code, Some(0));
        // `CARGO_PKG_NAME` is ALWAYS set in parent during `cargo test`, so verifying it is
        // empty in the child proves `.env_clear()` stripped non-allowlisted parent variables
        // without mutating process-wide env.
        assert_eq!(
            res.stdout_lines.first().map(String::as_str),
            Some("EXPLICIT=allowed_val|CARGO_PKG=|HAS_PATH=yes")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn probe_version_timeout_kills_process_group_and_registry_accessors_work() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::TempDir::new().expect("tempdir");
        let slow_bin = dir.path().join("slowtool");
        std::fs::write(&slow_bin, "#!/bin/sh\nsleep 10\n").expect("write slowtool");
        std::fs::set_permissions(&slow_bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");

        let started = std::time::Instant::now();
        let ver = probe_binary_version(&slow_bin, Duration::from_millis(80)).await;
        assert_eq!(ver, None);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "timed-out version probe must kill pgid promptly"
        );

        // Exercise TokioCommandExecutor timeout & cancellation pgid cleanup branches.
        let exec = TokioCommandExecutor::new(PodProfile::Small2Gb.budget());
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            cancel_clone.cancel();
        });
        let spec_cancel = build_budgeted_command_spec(
            slow_bin.clone(),
            Vec::new(),
            BTreeMap::new(),
            10,
            PodProfile::Small2Gb.budget(),
        );
        assert!(matches!(
            exec.run(Trusted::new(spec_cancel), cancel).await,
            Err(StageError::CancelledOrTimeout(_))
        ));

        let spec_timeout = build_budgeted_command_spec(
            slow_bin,
            Vec::new(),
            BTreeMap::new(),
            1,
            PodProfile::Small2Gb.budget(),
        );
        assert!(matches!(
            exec.run(Trusted::new(spec_timeout), CancellationToken::new())
                .await,
            Err(StageError::CancelledOrTimeout(_))
        ));

        // Exercise BinaryRegistry accessors (`search_dirs`, `all`, `adapter_status`, `resolve` on-demand).
        let reg = BinaryRegistry::discover_in_dirs(vec![dir.path().to_path_buf()], &[]);
        assert_eq!(reg.search_dirs(), &[dir.path().to_path_buf()]);
        assert!(reg.all().is_empty());
        assert!(matches!(
            reg.adapter_status("slowtool"),
            AdapterStatus::Ready { .. }
        ));
        assert!(matches!(
            reg.adapter_status("definitely_missing_bin"),
            AdapterStatus::Unavailable { .. }
        ));
        assert!(reg.resolve("../escape").is_none());
        assert!(reg.resolve("").is_none());
        kill_process_group_safe(0).await;

        // Exercise read_line_capped invalid UTF-8 (with newline and at EOF) & oversized-at-EOF.
        let mut r1 = tokio::io::BufReader::new(std::io::Cursor::new(b"\xff\xfe\n".as_slice()));
        assert!(matches!(
            read_line_capped(&mut r1, 64).await.expect("r1"),
            CappedLine::InvalidUtf8 { .. }
        ));
        let mut r2 = tokio::io::BufReader::new(std::io::Cursor::new(b"\xff\xfe".as_slice()));
        assert!(matches!(
            read_line_capped(&mut r2, 64).await.expect("r2"),
            CappedLine::InvalidUtf8 { .. }
        ));
        let mut r3 = tokio::io::BufReader::new(std::io::Cursor::new(b"0123456789".as_slice()));
        assert!(matches!(
            read_line_capped(&mut r3, 4).await.expect("r3"),
            CappedLine::Oversized { .. }
        ));
    }
}
