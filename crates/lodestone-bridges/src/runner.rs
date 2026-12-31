//! Mockable, bounded, zero-shell subprocess runner and host interpreter helpers for
//! `lodestone-bridges`.
//!
//! Security & resource invariants:
//! - Never executes `/bin/sh -c`; all child processes receive explicit `argv` vectors.
//! - Always sets `kill_on_drop(true)`, explicitly kills and reaps timed-out children, and
//!   bounds post-exit stdio draining within the wall-clock deadline.
//! - Caps captured `stdout` and `stderr` via `AsyncReadExt::take` so misbehaving child
//!   tools cannot exhaust pod memory.
//! - Scrubs captured child `stderr` via [`lodestone_core::SecretRedactor`] before embedding
//!   diagnostics in errors.
//! - Verifies effective Unix UID/GID/groups execute permissions when resolving host binaries.
//! - Pins `/usr/bin/python3` (Python 3.12 on Linux hosts) ahead of `pyenv` 3.9 shims.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lodestone_core::{BridgeError, SecretRedactor};
use serde::de::DeserializeOwned;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use zeroize::Zeroize;

/// Minimal parent environment allowlist forwarded to bridge child processes after `.env_clear()`.
const SAFE_BRIDGE_ENV_ALLOWLIST: &[&str] = &[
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
    for key in SAFE_BRIDGE_ENV_ALLOWLIST {
        if let Some(val) = std::env::var_os(key) {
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

/// Default wall-clock timeout for short sibling CLI invocations (seconds).
pub const DEFAULT_BRIDGE_TIMEOUT_SECS: u64 = 30;

/// Default cap on captured child `stdout` bytes (8 MiB).
pub const DEFAULT_MAX_STDOUT_BYTES: usize = 8 * 1024 * 1024;

/// Default cap on captured child `stderr` bytes (256 KiB).
pub const DEFAULT_MAX_STDERR_BYTES: usize = 256 * 1024;

/// Explicit subprocess invocation specification executed by [`BridgeCommandRunner`].
///
/// Implements a custom redacting [`fmt::Debug`] so secret values stored in [`Self::env`]
/// (e.g. `CAPLOCK_LLM_API_KEY`, `LAZARUS_SCOPE_KEY`) are never printed in logs, and
/// zeroizes every `env` value on [`Drop`].
#[derive(Clone, PartialEq, Eq)]
pub struct BridgeInvocation {
    /// Executable path or program name.
    pub program: PathBuf,
    /// Explicit argument vector (never passed through a shell).
    pub args: Vec<String>,
    /// Explicit child environment variables (secrets MUST travel here, never on `args`).
    pub env: BTreeMap<String, String>,
    /// Optional working directory override.
    pub cwd: Option<PathBuf>,
    /// Wall-clock timeout in seconds.
    pub timeout_secs: u64,
    /// Maximum captured `stdout` bytes.
    pub max_stdout_bytes: usize,
    /// Maximum captured `stderr` bytes.
    pub max_stderr_bytes: usize,
}

impl fmt::Debug for BridgeInvocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_env: BTreeMap<&str, &str> = self
            .env
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("BridgeInvocation")
            .field("program", &self.program)
            .field("args", &self.args)
            .field("env", &redacted_env)
            .field("cwd", &self.cwd)
            .field("timeout_secs", &self.timeout_secs)
            .field("max_stdout_bytes", &self.max_stdout_bytes)
            .field("max_stderr_bytes", &self.max_stderr_bytes)
            .finish()
    }
}

impl Drop for BridgeInvocation {
    fn drop(&mut self) {
        for value in self.env.values_mut() {
            value.zeroize();
        }
    }
}

impl BridgeInvocation {
    /// Creates a new bounded [`BridgeInvocation`] with safe defaults.
    #[must_use]
    pub fn new(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            env: BTreeMap::new(),
            cwd: None,
            timeout_secs: DEFAULT_BRIDGE_TIMEOUT_SECS,
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        }
    }

    /// Inserts an explicit child environment variable.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Sets the child process working directory.
    #[must_use]
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Overrides the wall-clock timeout in seconds.
    #[must_use]
    pub const fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }
}

/// Bounded output captured from a sibling CLI invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BridgeOutput {
    /// Process exit code (`None` if terminated by signal).
    pub exit_code: Option<i32>,
    /// Captured UTF-8 `stdout` (lossy-decoded, capped at `max_stdout_bytes`).
    pub stdout: String,
    /// Captured UTF-8 `stderr` (lossy-decoded, capped at `max_stderr_bytes`).
    pub stderr: String,
    /// True if `stdout` exceeded `max_stdout_bytes` and was truncated.
    pub stdout_truncated: bool,
    /// True if `stderr` exceeded `max_stderr_bytes` and was truncated.
    pub stderr_truncated: bool,
    /// Elapsed wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
}

impl BridgeOutput {
    /// Returns `true` if the child exited cleanly with code `0`.
    #[must_use]
    pub const fn success(&self) -> bool {
        matches!(self.exit_code, Some(0))
    }
}

/// Mockable asynchronous subprocess runner used by all sibling bridges.
#[async_trait]
pub trait BridgeCommandRunner: Send + Sync {
    /// Executes `invocation` with timeout and output caps.
    async fn run(&self, invocation: &BridgeInvocation) -> Result<BridgeOutput, BridgeError>;
}

/// Production [`BridgeCommandRunner`] backed by `tokio::process::Command`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioBridgeRunner;

impl TokioBridgeRunner {
    /// Creates an [`Arc`]-wrapped production runner.
    #[must_use]
    pub fn shared() -> Arc<dyn BridgeCommandRunner> {
        Arc::new(Self)
    }
}

async fn read_bounded<R>(reader: R, max_bytes: usize) -> Result<(String, bool), std::io::Error>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let cap = (max_bytes as u64).saturating_add(1);
    let mut buf = Vec::with_capacity(max_bytes.min(64 * 1024));
    reader.take(cap).read_to_end(&mut buf).await?;
    let truncated = buf.len() > max_bytes;
    if truncated {
        buf.truncate(max_bytes);
    }
    Ok((String::from_utf8_lossy(&buf).into_owned(), truncated))
}

#[async_trait]
impl BridgeCommandRunner for TokioBridgeRunner {
    async fn run(&self, invocation: &BridgeInvocation) -> Result<BridgeOutput, BridgeError> {
        let start = Instant::now();
        let mut cmd = Command::new(&invocation.program);
        apply_sanitized_parent_env(&mut cmd);
        cmd.args(&invocation.args)
            .envs(&invocation.env)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        if let Some(cwd) = &invocation.cwd {
            cmd.current_dir(cwd);
        }

        let mut child = cmd.spawn().map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                BridgeError::Unavailable(format!(
                    "executable not found: {}",
                    invocation.program.display()
                ))
            } else {
                BridgeError::Io(err)
            }
        })?;
        let pgid = child.id();

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let max_out = invocation.max_stdout_bytes;
        let max_err = invocation.max_stderr_bytes;

        let effective_timeout_secs = invocation.timeout_secs.max(1);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(effective_timeout_secs);

        let mut stdout_task = stdout_pipe.map(|p| tokio::spawn(read_bounded(p, max_out)));
        let mut stderr_task = stderr_pipe.map(|p| tokio::spawn(read_bounded(p, max_err)));

        let status = match tokio::time::timeout_at(deadline, child.wait()).await {
            Ok(Ok(status)) => status,
            Ok(Err(err)) => {
                if let Some(pid) = pgid {
                    kill_process_group_safe(pid).await;
                }
                if let Some(t) = stdout_task.take() {
                    t.abort();
                }
                if let Some(t) = stderr_task.take() {
                    t.abort();
                }
                return Err(BridgeError::Io(err));
            }
            Err(_elapsed) => {
                if let Some(pid) = pgid {
                    kill_process_group_safe(pid).await;
                }
                let _ = child.kill().await;
                let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
                if let Some(t) = stdout_task.take() {
                    t.abort();
                }
                if let Some(t) = stderr_task.take() {
                    t.abort();
                }
                return Err(BridgeError::InvocationFailed(format!(
                    "command `{}` timed out after {effective_timeout_secs}s",
                    invocation.program.display(),
                )));
            }
        };

        let out_res = if let Some(handle) = stdout_task.as_mut() {
            match tokio::time::timeout_at(deadline, handle).await {
                Ok(Ok(res)) => res.map_err(BridgeError::Io)?,
                Ok(Err(_join_err)) => (String::new(), false),
                Err(_elapsed) => {
                    if let Some(pid) = pgid {
                        kill_process_group_safe(pid).await;
                    }
                    if let Some(t) = stdout_task.take() {
                        t.abort();
                    }
                    if let Some(t) = stderr_task.take() {
                        t.abort();
                    }
                    return Err(BridgeError::InvocationFailed(format!(
                        "command `{}` stdout drain timed out after {effective_timeout_secs}s",
                        invocation.program.display(),
                    )));
                }
            }
        } else {
            (String::new(), false)
        };

        let err_res = if let Some(handle) = stderr_task.as_mut() {
            match tokio::time::timeout_at(deadline, handle).await {
                Ok(Ok(res)) => res.map_err(BridgeError::Io)?,
                Ok(Err(_join_err)) => (String::new(), false),
                Err(_elapsed) => {
                    if let Some(pid) = pgid {
                        kill_process_group_safe(pid).await;
                    }
                    if let Some(t) = stderr_task.take() {
                        t.abort();
                    }
                    return Err(BridgeError::InvocationFailed(format!(
                        "command `{}` stderr drain timed out after {effective_timeout_secs}s",
                        invocation.program.display(),
                    )));
                }
            }
        } else {
            (String::new(), false)
        };

        let (stdout, stdout_truncated) = out_res;
        let (stderr, stderr_truncated) = err_res;
        let elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(BridgeOutput {
            exit_code: status.code(),
            stdout,
            stderr,
            stdout_truncated,
            stderr_truncated,
            elapsed_ms,
        })
    }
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

/// Deterministic mock [`BridgeCommandRunner`] that records every [`BridgeInvocation`] and
/// replays pre-seeded responses in FIFO order for unit testing.
#[derive(Debug, Default)]
pub struct MockBridgeRunner {
    responses: Mutex<VecDeque<Result<BridgeOutput, String>>>,
    recorded: Mutex<Vec<BridgeInvocation>>,
}

impl MockBridgeRunner {
    /// Creates an empty mock runner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pushes a successful `exit_code = 0` JSON/text stdout response.
    pub fn push_ok(&self, stdout: impl Into<String>) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Ok(BridgeOutput {
                exit_code: Some(0),
                stdout: stdout.into(),
                stderr: String::new(),
                stdout_truncated: false,
                stderr_truncated: false,
                elapsed_ms: 1,
            }));
    }

    /// Pushes a custom [`BridgeOutput`] (including non-zero exit codes or stderr).
    pub fn push_output(&self, output: BridgeOutput) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Ok(output));
    }

    /// Pushes a simulated unavailable/spawn error.
    pub fn push_unavailable(&self, reason: impl Into<String>) {
        self.responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(Err(reason.into()));
    }

    /// Returns a snapshot of all recorded invocations in call order.
    #[must_use]
    pub fn recorded(&self) -> Vec<BridgeInvocation> {
        self.recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[async_trait]
impl BridgeCommandRunner for MockBridgeRunner {
    async fn run(&self, invocation: &BridgeInvocation) -> Result<BridgeOutput, BridgeError> {
        self.recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(invocation.clone());
        let next = self
            .responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        match next {
            Some(Ok(output)) => Ok(output),
            Some(Err(msg)) => Err(BridgeError::Unavailable(msg)),
            None => Err(BridgeError::InvocationFailed(format!(
                "MockBridgeRunner had no queued response for `{}`",
                invocation.program.display()
            ))),
        }
    }
}

/// Returns `true` if `path` resolves (following symlinks) to a regular file executable by the
/// current process's effective UID/GID/supplementary groups on Unix.
#[must_use]
pub fn is_executable_file(path: &Path) -> bool {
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

/// Validates a non-empty CLI string argument against NUL bytes and leading `-` characters
/// (preventing option-flag injection into sibling CLIs).
///
/// # Errors
/// Returns [`BridgeError::InvalidInput`] if `value` is blank, contains NUL, or starts with `-`.
pub(crate) fn validate_cli_arg(label: &str, value: &str) -> Result<(), BridgeError> {
    if value.trim().is_empty() {
        return Err(BridgeError::InvalidInput(format!(
            "{label} must not be empty"
        )));
    }
    validate_cli_arg_allow_empty(label, value)
}

/// Validates an optional/free-text CLI string argument against NUL bytes and leading `-`
/// characters without rejecting empty strings.
///
/// # Errors
/// Returns [`BridgeError::InvalidInput`] if `value` contains NUL or starts with `-`.
pub(crate) fn validate_cli_arg_allow_empty(label: &str, value: &str) -> Result<(), BridgeError> {
    if value.contains('\0') {
        return Err(BridgeError::InvalidInput(format!(
            "{label} contains forbidden NUL byte"
        )));
    }
    if value.starts_with('-') || value.trim_start().starts_with('-') {
        return Err(BridgeError::InvalidInput(format!(
            "{label} `{value}` must not start with `-` (CLI argument injection rejected)"
        )));
    }
    Ok(())
}

/// Validates a CLI filesystem path argument against empty paths, NUL bytes, and leading `-`
/// characters (preventing option-flag injection into sibling CLIs).
///
/// # Errors
/// Returns [`BridgeError::InvalidInput`] if `path` is empty, contains NUL, or starts with `-`.
pub(crate) fn validate_cli_path(label: &str, path: &Path) -> Result<(), BridgeError> {
    let rendered = path.to_string_lossy();
    if rendered.is_empty() {
        return Err(BridgeError::InvalidInput(format!(
            "{label} path must not be empty"
        )));
    }
    if rendered.contains('\0') {
        return Err(BridgeError::InvalidInput(format!(
            "{label} path contains forbidden NUL byte"
        )));
    }
    if rendered.starts_with('-') {
        return Err(BridgeError::InvalidInput(format!(
            "{label} path `{rendered}` must not start with `-` (CLI argument injection rejected)"
        )));
    }
    Ok(())
}

/// Neutralizes a relative path starting with `-` into `./<path>` for infallible `build_*_spec`
/// helpers so child CLIs cannot misinterpret the path as an option flag.
#[must_use]
pub(crate) fn sanitize_flag_path(path: &Path) -> String {
    let s = path.display().to_string();
    if s.starts_with('-') {
        format!("./{s}")
    } else {
        s
    }
}

/// Resolves the pinned system Python 3.12+ interpreter, strictly preferring `/usr/bin/python3`
/// over `pyenv` Python 3.9 shims (`#7`, `#40`).
#[must_use]
pub fn pinned_python3_path() -> PathBuf {
    for candidate in [
        "/usr/bin/python3",
        "/usr/bin/python3.12",
        "/usr/bin/python3.11",
    ] {
        let p = Path::new(candidate);
        if is_executable_file(p) {
            return p.to_path_buf();
        }
    }
    find_in_path("python3.12")
        .or_else(|| find_in_path("python3.11"))
        .or_else(|| find_in_path("python3"))
        .unwrap_or_else(|| PathBuf::from("/usr/bin/python3"))
}

/// Resolves the `node` runtime binary path.
#[must_use]
pub fn resolve_node_path() -> PathBuf {
    for candidate in ["/usr/local/bin/node", "/usr/bin/node"] {
        let p = Path::new(candidate);
        if is_executable_file(p) {
            return p.to_path_buf();
        }
    }
    find_in_path("node").unwrap_or_else(|| PathBuf::from("node"))
}

/// Searches an explicit `PATH`-formatted list for an executable file without spawning a shell.
///
/// Non-executable regular files (lacking Unix execute bits `0o111`) are skipped so they cannot
/// shadow a real executable later in `path_var`.
#[must_use]
pub fn find_in_path_list(binary: &str, path_var: &OsStr) -> Option<PathBuf> {
    if binary.is_empty() || binary.contains('/') || binary.contains('\0') {
        return None;
    }
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join(binary);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Searches the current process `PATH` for an executable file without spawning a shell.
#[must_use]
pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    find_in_path_list(binary, &path_var)
}

/// Validates exit status and deserializes JSON from a sibling CLI's `stdout`.
///
/// Child `stderr` snippets included in error messages are scrubbed through
/// [`SecretRedactor`] before returning.
///
/// # Errors
/// Returns [`BridgeError::InvocationFailed`] if the command exited non-zero or produced
/// invalid JSON, or [`BridgeError::CapExceeded`] if `stdout` was truncated.
pub fn parse_json_stdout<T: DeserializeOwned>(
    out: &BridgeOutput,
    tool_id: &str,
) -> Result<T, BridgeError> {
    if !out.success() {
        let scrubbed = SecretRedactor::new().scrub(&out.stderr);
        let stderr_preview: String = scrubbed.chars().take(400).collect();
        return Err(BridgeError::InvocationFailed(format!(
            "`{tool_id}` exited with code {:?}: {}",
            out.exit_code,
            stderr_preview.trim()
        )));
    }
    if out.stdout_truncated {
        return Err(BridgeError::CapExceeded(format!(
            "`{tool_id}` stdout exceeded buffer cap; refusing to parse truncated JSON"
        )));
    }
    serde_json::from_str::<T>(out.stdout.trim()).map_err(|err| {
        BridgeError::InvocationFailed(format!("`{tool_id}` emitted invalid JSON: {err}"))
    })
}

/// Validates exit status and deserializes JSON from a sibling CLI's `stdout`, accepting both
/// `exit_code == Some(0)` and `exit_code == Some(1)` whenever `stdout` is non-truncated valid
/// JSON (for tools that signal structured findings, validation failures, or scope denials via
/// `rc=1` while emitting the full JSON report on stdout).
///
/// Any other exit code (e.g. `Some(2)`, signal termination), truncated stdout, or `rc=1` with
/// empty/non-JSON stdout still fails closed with scrubbed diagnostic detail.
///
/// # Errors
/// Returns [`BridgeError::CapExceeded`] if `stdout` was truncated, or
/// [`BridgeError::InvocationFailed`] if exit status is not `0`/`1` or `stdout` is not valid JSON.
pub fn parse_json_stdout_allowing_exit_one<T: DeserializeOwned>(
    out: &BridgeOutput,
    tool_id: &str,
) -> Result<T, BridgeError> {
    if out.stdout_truncated {
        return Err(BridgeError::CapExceeded(format!(
            "`{tool_id}` stdout exceeded buffer cap; refusing to parse truncated JSON"
        )));
    }
    match out.exit_code {
        Some(0) => serde_json::from_str::<T>(out.stdout.trim()).map_err(|err| {
            BridgeError::InvocationFailed(format!("`{tool_id}` emitted invalid JSON: {err}"))
        }),
        Some(1) => {
            let trimmed = out.stdout.trim();
            if !trimmed.is_empty() {
                if let Ok(parsed) = serde_json::from_str::<T>(trimmed) {
                    return Ok(parsed);
                }
            }
            let raw_detail = if out.stderr.trim().is_empty() {
                trimmed
            } else {
                out.stderr.trim()
            };
            let scrubbed = SecretRedactor::new().scrub(raw_detail);
            let preview: String = scrubbed.chars().take(400).collect();
            Err(BridgeError::InvocationFailed(format!(
                "`{tool_id}` exited with code {:?}: {}",
                out.exit_code,
                preview.trim()
            )))
        }
        _ => {
            let scrubbed = SecretRedactor::new().scrub(&out.stderr);
            let stderr_preview: String = scrubbed.chars().take(400).collect();
            Err(BridgeError::InvocationFailed(format!(
                "`{tool_id}` exited with code {:?}: {}",
                out.exit_code,
                stderr_preview.trim()
            )))
        }
    }
}

/// Extracts the first non-empty line from `stdout` (or `stderr` fallback) for `--version` checks.
#[must_use]
pub fn extract_version_line(out: &BridgeOutput) -> Option<String> {
    out.stdout
        .lines()
        .chain(out.stderr.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|s| s.chars().take(120).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_cli_arg_rejects_empty_nul_and_leading_dash() {
        assert!(validate_cli_arg("target", "acme.example").is_ok());
        assert!(validate_cli_arg_allow_empty("desc", "").is_ok());

        for bad in ["", "   ", "-x", "--flag", "  --flag", "ok\0evil"] {
            let err = validate_cli_arg("target", bad).expect_err("must reject bad CLI arg");
            assert!(matches!(err, BridgeError::InvalidInput(_)));
        }
        for bad in ["-x", " --flag", "a\0b"] {
            let err = validate_cli_arg_allow_empty("desc", bad)
                .expect_err("must reject flag injection or NUL");
            assert!(matches!(err, BridgeError::InvalidInput(_)));
        }
    }

    #[test]
    fn validate_cli_path_rejects_empty_nul_and_leading_dash() {
        assert!(validate_cli_path("file", Path::new("/tmp/ok.json")).is_ok());
        assert!(validate_cli_path("file", Path::new("./-leading.json")).is_ok());

        for bad in ["", "-evil", "--config=x", "/tmp/bad\0path"] {
            let err =
                validate_cli_path("file", Path::new(bad)).expect_err("must reject bad CLI path");
            assert!(matches!(err, BridgeError::InvalidInput(_)));
        }
    }

    #[test]
    fn sanitize_flag_path_prefixes_leading_dash_only() {
        assert_eq!(sanitize_flag_path(Path::new("-foo.txt")), "./-foo.txt");
        assert_eq!(sanitize_flag_path(Path::new("--bar")), "./--bar");
        assert_eq!(sanitize_flag_path(Path::new("/tmp/-foo")), "/tmp/-foo");
        assert_eq!(sanitize_flag_path(Path::new("rel/file")), "rel/file");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_bridge_runner_clamps_zero_timeout_and_kills_slow_child() {
        let runner = TokioBridgeRunner;
        let inv = BridgeInvocation::new("/bin/sleep", vec!["10".to_string()]).with_timeout_secs(0);
        let start = Instant::now();
        let err = runner
            .run(&inv)
            .await
            .expect_err("slow sleep must time out");
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "expected ~1s timeout, took {elapsed:?}"
        );
        match err {
            BridgeError::InvocationFailed(msg) => {
                assert!(
                    msg.contains("timed out after 1s"),
                    "expected clamped 1s in message, got: {msg}"
                );
            }
            other => panic!("expected InvocationFailed timeout, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_bridge_runner_grandchild_fd_leak_times_out_and_kills_process_group() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let pid_file = tmp.path().join("grandchild.pid");
        let script = format!("sleep 30 & echo $! > '{}' ; echo ok", pid_file.display());
        let runner = TokioBridgeRunner;
        let inv =
            BridgeInvocation::new("/bin/sh", vec!["-c".to_string(), script]).with_timeout_secs(1);
        let start = Instant::now();
        let err = runner
            .run(&inv)
            .await
            .expect_err("inherited stdout FD from background grandchild must time out");
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "stdio drain must not hang for 30s; took {elapsed:?}"
        );
        assert!(matches!(err, BridgeError::InvocationFailed(_)));

        // Verify the orphaned `sleep 30` grandchild was actually killed via `-pgid`!
        let gc_pid: u32 = std::fs::read_to_string(&pid_file)
            .expect("pid file written")
            .trim()
            .parse()
            .expect("numeric pid");
        tokio::time::sleep(Duration::from_millis(120)).await;
        let proc_dir = PathBuf::from(format!("/proc/{gc_pid}"));
        let still_alive = proc_dir.exists()
            && std::fs::read_to_string(proc_dir.join("stat"))
                .map(|s| !s.contains(") Z "))
                .unwrap_or(false);
        assert!(
            !still_alive,
            "grandchild PID {gc_pid} must not remain orphaned after drain timeout"
        );
    }

    #[cfg(unix)]
    #[test]
    fn is_executable_file_enforces_effective_uid_gid_execute_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let dir1 = tempfile::TempDir::new().expect("tempdir 1");
        let dir2 = tempfile::TempDir::new().expect("tempdir 2");
        let shadowed = dir1.path().join("mytool");
        let real_bin = dir2.path().join("mytool");

        std::fs::write(&shadowed, "#!/bin/sh\necho bad\n").expect("write shadowed");
        // Group & other execute bits set, owner execute bit CLEAR (0o055).
        std::fs::set_permissions(&shadowed, std::fs::Permissions::from_mode(0o055))
            .expect("chmod 0o055");

        std::fs::write(&real_bin, "#!/bin/sh\necho ok\n").expect("write real");
        std::fs::set_permissions(&real_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 0o755");

        if let Some((euid, _, _)) = current_effective_unix_ids() {
            if euid != 0 {
                assert!(
                    !is_executable_file(&shadowed),
                    "owner-owned 0o055 file must NOT pass is_executable_file"
                );
                assert!(is_executable_file(&real_bin));
                let joined = std::env::join_paths([dir1.path(), dir2.path()]).expect("join PATH");
                assert_eq!(
                    find_in_path_list("mytool", &joined).as_deref(),
                    Some(real_bin.as_path())
                );
            }
        }
    }

    #[test]
    fn bridge_invocation_debug_redacts_secret_env_values() {
        let synthetic_secret = ["sk", "live", "secret_env_value_9999"].join("_");
        let inv = BridgeInvocation::new("/usr/bin/env", vec![])
            .with_env("CAPLOCK_LLM_API_KEY", &synthetic_secret)
            .with_env("LAZARUS_SCOPE_KEY", "hmac_key_material_12345");
        let rendered = format!("{inv:?}");
        assert!(rendered.contains("CAPLOCK_LLM_API_KEY"));
        assert!(rendered.contains("LAZARUS_SCOPE_KEY"));
        assert!(rendered.contains("[REDACTED]"));
        assert!(!rendered.contains(&synthetic_secret));
        assert!(!rendered.contains("hmac_key_material_12345"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tokio_bridge_runner_clears_parent_env_and_passes_explicit_env() {
        let runner = TokioBridgeRunner;
        let inv = BridgeInvocation::new(
            "/bin/sh",
            vec![
                "-c".into(),
                "printf 'EXPLICIT=%s|CARGO_PKG=%s|HAS_PATH=%s' \"$BRIDGE_EXPLICIT_VAR\" \"$CARGO_PKG_NAME\" \"$([ -n \"$PATH\" ] && echo yes || echo no)\"".into(),
            ],
        )
        .with_env("BRIDGE_EXPLICIT_VAR", "ok_val");
        let out = runner.run(&inv).await.expect("run sh");
        assert!(out.success());
        assert_eq!(out.stdout, "EXPLICIT=ok_val|CARGO_PKG=|HAS_PATH=yes");
    }
}
