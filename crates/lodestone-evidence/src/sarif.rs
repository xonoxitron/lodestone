//! OASIS SARIF 2.1.0 emitter 100% compatible with `bounty-report-studio/core/sarif.mjs`,
//! applying [`SecretRedactor`] and disclosure-safe scrubbing before serialization.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use lodestone_core::{
    sanitize_ansi_cwe150, ChainFinding, EvidenceError, Finding, FindingSeverity, FindingStatus,
    Platform, SecretRedactor,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Official OASIS SARIF 2.1.0 JSON Schema URI expected by `bounty-report-studio`.
pub const SARIF_SCHEMA_URI: &str = "https://json.schemastore.org/sarif-2.1.0.json";

/// OASIS SARIF schema version string.
pub const SARIF_VERSION: &str = "2.1.0";

/// Configuration and optional threat-intelligence enrichments for SARIF 2.1.0 emission.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SarifExportOptions {
    /// Analyzer driver name recorded in `runs[0].tool.driver.name`.
    pub tool_name: String,
    /// Analyzer driver semantic version.
    pub tool_version: String,
    /// Project information URI.
    pub information_uri: String,
    /// Whether to include `SuppressedNoise` / `TransientOrFalsePositive` findings (default `false`).
    pub include_suppressed: bool,
    /// Optional per-`finding_key` custom remediation instructions.
    pub remediation_overrides: BTreeMap<String, String>,
    /// Optional synthesized [`ChainFinding`]s to annotate participating SARIF results.
    pub chains: Vec<ChainFinding>,
    /// Finding keys flagged as actively exploited (CISA KEV).
    pub kev_finding_keys: BTreeSet<String>,
    /// Optional EPSS probability (`0.0..=1.0`) keyed by `finding_key`.
    pub epss_by_finding_key: BTreeMap<String, f64>,
    /// Optional sealed Merkle v2 `(blake3_hex, sha256_hex)` roots keyed by `finding_key`.
    pub merkle_roots_by_finding_key: BTreeMap<String, (String, String)>,
}

impl Default for SarifExportOptions {
    fn default() -> Self {
        Self {
            tool_name: "LODESTONE".into(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            information_uri: "https://github.com/xonoxitron/lodestone".into(),
            include_suppressed: false,
            remediation_overrides: BTreeMap::new(),
            chains: Vec::new(),
            kev_finding_keys: BTreeSet::new(),
            epss_by_finding_key: BTreeMap::new(),
            merkle_roots_by_finding_key: BTreeMap::new(),
        }
    }
}

fn disclosure_header_prefix_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        let names = concat!(
            r"proxy-authorization|authorization|set-cookie|cookie|",
            r"x-api-key|api-key|x-auth-token|x-amz-security-token|",
            r"x-mcp-token|x-mcp-api-key|x-goog-api-key|x-openai-api-key|",
            r"x-anthropic-api-key|x-session-token|x-csrf-token|",
            r"x-xsrf-token|private-token|ocp-apim-subscription-key"
        );
        // Use `[ \t]*:[ \t]*` (never `\s*:\s*`) so line breaks are handled explicitly by the
        // POSIX quoted shell-word scanner without clobbering adjacent unquoted lines.
        // Disable Unicode word/case tables (`(?i-u)`) since HTTP header names are strictly ASCII.
        Regex::new(&format!(r"(?im-u)\b({names})[ \t]*:[ \t]*")).ok()
    })
    .as_ref()
}

fn extra_disclosure_query_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?im)((?:^|[?&#\s;,'"(])(?:access_token|id_token|refresh_token|api_key|apikey|client_secret|client_assertion|auth_token|session_token|mcp_token|token|sig)=)[A-Za-z0-9%._~+/=-]{12,}"#,
        )
        .ok()
    })
    .as_ref()
}

fn is_known_auth_scheme(token: &str) -> bool {
    matches!(
        token.to_ascii_lowercase().as_str(),
        "bearer"
            | "basic"
            | "token"
            | "digest"
            | "aws4-hmac-sha256"
            | "negotiate"
            | "ntlm"
            | "oauth"
            | "apikey"
            | "api-key"
            | "bot"
            | "mac"
    )
}

fn is_exact_redacted_placeholder(tok: &str) -> bool {
    matches!(
        tok,
        "[REDACTED]"
            | "[REDACTED_COOKIE]"
            | "<REDACTED_HEADER>"
            | "<REDACTED_API_KEY>"
            | "<REDACTED_SECRET>"
            | "<REDACTED>"
    )
}

fn is_already_redacted_auth_value(val: &str) -> bool {
    let v = val.trim();
    if v.is_empty() || is_exact_redacted_placeholder(v) {
        return true;
    }
    if let Some((scheme, rest)) = v.split_once(char::is_whitespace) {
        if is_known_auth_scheme(scheme) && is_exact_redacted_placeholder(rest.trim()) {
            return true;
        }
    }
    false
}

#[inline]
fn is_preceded_by_odd_backslashes(bytes: &[u8], idx: usize) -> bool {
    let mut count = 0_usize;
    let mut i = idx;
    while i > 0 && bytes[i - 1] == b'\\' {
        count += 1;
        i -= 1;
    }
    (count & 1) == 1
}

#[inline]
const fn is_header_word_delimiter(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b'\r'
            | b'\n'
            | b';'
            | b'|'
            | b'&'
            | b'<'
            | b'>'
            | b'('
            | b')'
            | b','
            | b'}'
            | b']'
    )
}

/// Scans a JSON-escaped double-quoted header (`\"Header: value\"`) strictly within a single line
/// (`val_start..line_end`) so repeated escaped quotes can never scan past the line boundary.
///
/// Returns `(val_end, next_cursor, was_concatenated, closed_escaped_quote)`.
fn find_json_escaped_quote_end(
    input: &str,
    val_start: usize,
    line_end: usize,
) -> (usize, usize, bool, bool) {
    let bytes = input.as_bytes();
    let mut i = val_start;
    let mut in_escaped_quote = true;
    let mut first_close_idx: Option<usize> = None;
    let mut was_concatenated = false;

    while i < line_end {
        if in_escaped_quote {
            if bytes[i] == b'\\' && i + 1 < line_end {
                if bytes[i + 1] == b'"' {
                    if first_close_idx.is_none() {
                        first_close_idx = Some(i);
                    }
                    i += 2;
                    in_escaped_quote = false;
                } else {
                    let next_len = input[i + 1..line_end]
                        .chars()
                        .next()
                        .map_or(0, char::len_utf8);
                    i += 1 + next_len;
                }
            } else if bytes[i] == b'"' {
                // Closing quote of the enclosing JSON string reached before an inner `\"`.
                return (i, i, was_concatenated, false);
            } else {
                i += 1;
            }
        } else {
            let b = bytes[i];
            if b == b'\\' && i + 1 < line_end && bytes[i + 1] == b'"' {
                was_concatenated = true;
                in_escaped_quote = true;
                i += 2;
            } else if b == b'"' || is_header_word_delimiter(b) {
                if !was_concatenated {
                    if let Some(close_idx) = first_close_idx {
                        return (close_idx, (close_idx + 2).min(line_end), false, true);
                    }
                }
                let ends_with_escaped = i >= val_start + 2
                    && bytes[i - 2] == b'\\'
                    && bytes[i - 1] == b'"';
                let val_end = if ends_with_escaped { i - 2 } else { i };
                return (val_end, i, was_concatenated, ends_with_escaped);
            } else if b == b'\\' && i + 1 < line_end {
                if matches!(bytes[i + 1], b'n' | b'r' | b't') {
                    if !was_concatenated {
                        if let Some(close_idx) = first_close_idx {
                            return (close_idx, (close_idx + 2).min(line_end), false, true);
                        }
                    }
                    let ends_with_escaped = i >= val_start + 2
                        && bytes[i - 2] == b'\\'
                        && bytes[i - 1] == b'"';
                    let val_end = if ends_with_escaped { i - 2 } else { i };
                    return (val_end, i, was_concatenated, ends_with_escaped);
                }
                was_concatenated = true;
                let next_len = input[i + 1..line_end]
                    .chars()
                    .next()
                    .map_or(0, char::len_utf8);
                i += 1 + next_len;
            } else {
                was_concatenated = true;
                i += 1;
            }
        }
    }

    if !in_escaped_quote && !was_concatenated {
        if let Some(close_idx) = first_close_idx {
            return (close_idx, (close_idx + 2).min(line_end), false, true);
        }
    }
    (line_end, line_end, was_concatenated, false)
}

/// Scans a POSIX shell word that opened with `open_quote` (`'` or `"`) before a sensitive
/// header name, starting at `val_start` (immediately after `Header:[ \t]*`).
///
/// Consumes multiline quoted values as well as all adjacent shell-concatenated segments
/// (`''`, `'"..."'`, `'\''`, `""`, and adjacent unquoted word characters) until an unquoted
/// shell/JSON delimiter or end-of-input.
///
/// Returns `Some((word_end, inner_end_if_single_segment, was_concatenated))` when the opening
/// quote is closed cleanly (or closed and truncated inside a subsequent concatenated segment),
/// or `None` ONLY when EOF is reached without ever closing the opening quote.
fn find_posix_quoted_word_end(
    input: &str,
    val_start: usize,
    open_quote: u8,
) -> Option<(usize, usize, bool)> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum QuoteState {
        Single,
        Double,
        Unquoted,
    }

    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut state = if open_quote == b'\'' {
        QuoteState::Single
    } else {
        QuoteState::Double
    };
    let mut i = val_start;
    let mut first_close_idx: Option<usize> = None;
    let mut was_concatenated = false;

    while i < len {
        match state {
            QuoteState::Single => {
                if bytes[i] == b'\'' {
                    if first_close_idx.is_none() {
                        first_close_idx = Some(i);
                    }
                    i += 1;
                    state = QuoteState::Unquoted;
                } else {
                    i += 1;
                }
            }
            QuoteState::Double => {
                if bytes[i] == b'\\' && i + 1 < len {
                    let next_len = input[i + 1..].chars().next().map_or(0, char::len_utf8);
                    i += 1 + next_len;
                } else if bytes[i] == b'"' {
                    if first_close_idx.is_none() {
                        first_close_idx = Some(i);
                    }
                    i += 1;
                    state = QuoteState::Unquoted;
                } else {
                    i += 1;
                }
            }
            QuoteState::Unquoted => {
                let b = bytes[i];
                if b == b'\'' {
                    was_concatenated = true;
                    i += 1;
                    state = QuoteState::Single;
                } else if b == b'"' {
                    was_concatenated = true;
                    i += 1;
                    state = QuoteState::Double;
                } else if b == b'\\' && i + 1 < len {
                    was_concatenated = true;
                    let next_len = input[i + 1..].chars().next().map_or(0, char::len_utf8);
                    i += 1 + next_len;
                } else if is_header_word_delimiter(b) {
                    return first_close_idx.map(|close_idx| (i, close_idx, was_concatenated));
                } else {
                    was_concatenated = true;
                    i += 1;
                }
            }
        }
    }

    first_close_idx.map(|close_idx| {
        let truncated_concat = state != QuoteState::Unquoted;
        (len, close_idx, was_concatenated || truncated_concat)
    })
}

#[derive(Debug, Clone, Copy)]
enum HeaderRedaction<'a> {
    AuthWithScheme(&'a str),
    AuthPlain,
    Cookie,
    ApiKey,
}

impl HeaderRedaction<'_> {
    fn write_into(self, buf: &mut String, hdr_name: &str) {
        buf.push_str(hdr_name);
        match self {
            Self::AuthWithScheme(scheme) => {
                buf.push_str(": ");
                buf.push_str(scheme);
                buf.push_str(" [REDACTED]");
            }
            Self::AuthPlain => buf.push_str(": [REDACTED]"),
            Self::Cookie => buf.push_str(": [REDACTED_COOKIE]"),
            Self::ApiKey => buf.push_str(": <REDACTED_API_KEY>"),
        }
    }

    fn to_owned_header(self, hdr_name: &str) -> String {
        let mut s = String::with_capacity(hdr_name.len() + 28);
        self.write_into(&mut s, hdr_name);
        s
    }
}

fn classify_header_redaction<'a>(
    hdr_name: &str,
    hdr_val: &'a str,
    was_concatenated: bool,
) -> Option<HeaderRedaction<'a>> {
    let trimmed = hdr_val.trim();

    if hdr_name.eq_ignore_ascii_case("authorization")
        || hdr_name.eq_ignore_ascii_case("proxy-authorization")
    {
        if !was_concatenated && is_already_redacted_auth_value(trimmed) {
            return None;
        }
        if let Some((first_tok, rest)) = trimmed.split_once(char::is_whitespace) {
            if !rest.trim().is_empty() && is_known_auth_scheme(first_tok) {
                return Some(HeaderRedaction::AuthWithScheme(first_tok));
            }
        }
        return Some(HeaderRedaction::AuthPlain);
    }

    if hdr_name.eq_ignore_ascii_case("cookie") || hdr_name.eq_ignore_ascii_case("set-cookie") {
        if !was_concatenated
            && (trimmed.is_empty()
                || matches!(
                    trimmed,
                    "[REDACTED_COOKIE]"
                        | "[REDACTED]"
                        | "<REDACTED_HEADER>"
                        | "<REDACTED_SECRET>"
                        | "<REDACTED>"
                ))
        {
            return None;
        }
        return Some(HeaderRedaction::Cookie);
    }

    if !was_concatenated
        && (trimmed.is_empty()
            || matches!(trimmed, "<REDACTED_HEADER>" | "<REDACTED_API_KEY>"))
    {
        return None;
    }
    Some(HeaderRedaction::ApiKey)
}

fn emit_masked_header_placeholder(buf: &mut String, headers: &mut Vec<String>, header_text: String) {
    let idx = headers.len();
    headers.push(header_text);
    buf.push('\0');
    buf.push('H');
    buf.push_str(&idx.to_string());
    buf.push('\0');
}

fn restore_masked_headers(input: &str, headers: &[String]) -> String {
    if headers.is_empty() || !input.contains('\0') {
        return input.to_owned();
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0_usize;
    let mut last = 0_usize;

    while i < len {
        if bytes[i] == b'\0' && i + 2 < len && bytes[i + 1] == b'H' {
            let mut j = i + 2;
            while j < len && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j < len && bytes[j] == b'\0' {
                if let Ok(idx) = input[i + 2..j].parse::<usize>() {
                    if let Some(rep) = headers.get(idx) {
                        out.push_str(&input[last..i]);
                        out.push_str(rep);
                        i = j + 1;
                        last = i;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    out.push_str(&input[last..]);
    out
}

#[cfg(test)]
fn scrub_extra_disclosure_headers(input: &str) -> String {
    scrub_extra_disclosure_headers_inner(input, None).into_owned()
}

fn scrub_extra_disclosure_headers_inner<'a>(
    input: &'a str,
    mut masked_headers: Option<&mut Vec<String>>,
) -> std::borrow::Cow<'a, str> {
    let Some(re) = disclosure_header_prefix_regex() else {
        return std::borrow::Cow::Borrowed(input);
    };
    let bytes = input.as_bytes();
    let len = input.len();
    let mut cursor = 0_usize;
    let mut last_emitted = 0_usize;
    let mut out: Option<String> = None;
    // Monotonic EOF high-water marks: once `find_posix_quoted_word_end` confirms no closing quote
    // of a kind exists anywhere in `input[pos..len]`, subsequent matches of that kind at `>= pos`
    // skip the EOF scan in `O(1)`, guaranteeing strict `O(n)` worst-case runtime on all inputs.
    let mut no_closing_single_from = usize::MAX;
    let mut no_closing_double_from = usize::MAX;

    while cursor < len {
        let Some(full) = re.find_at(input, cursor) else {
            break;
        };
        let match_start = full.start();
        let val_start = full.end();
        let hdr_name = full
            .as_str()
            .split(':')
            .next()
            .unwrap_or("")
            .trim_end();

        let line_end = input[val_start..]
            .find(['\r', '\n'])
            .map_or(len, |rel| val_start + rel);

        let is_escaped_double = match_start > 0
            && bytes[match_start - 1] == b'"'
            && is_preceded_by_odd_backslashes(bytes, match_start - 1);

        if is_escaped_double {
            let (val_end, next_cursor, was_concatenated, closed_escaped) =
                find_json_escaped_quote_end(input, val_start, line_end);
            let raw_val = &input[val_start..val_end];
            let redaction = classify_header_redaction(hdr_name, raw_val, was_concatenated);
            if closed_escaped || val_end < line_end {
                if match_start >= last_emitted {
                    if let Some(ref mut headers) = masked_headers {
                        let text = redaction.map_or_else(
                            || input[match_start..val_end].to_owned(),
                            |r| r.to_owned_header(hdr_name),
                        );
                        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                        buf.push_str(&input[last_emitted..match_start]);
                        emit_masked_header_placeholder(buf, headers, text);
                        last_emitted = val_end;
                    } else if let Some(rep) = redaction {
                        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                        buf.push_str(&input[last_emitted..match_start]);
                        rep.write_into(buf, hdr_name);
                        last_emitted = val_end;
                    }
                }
            } else if let Some(rep) = redaction {
                if match_start >= last_emitted {
                    let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                    buf.push_str(&input[last_emitted..match_start]);
                    rep.write_into(buf, hdr_name);
                    last_emitted = val_end;
                }
            }
            cursor = next_cursor.max(val_start);
            continue;
        }

        let open_quote = if match_start > 0
            && (bytes[match_start - 1] == b'\'' || bytes[match_start - 1] == b'"')
        {
            Some(bytes[match_start - 1])
        } else {
            None
        };

        if let Some(q_byte) = open_quote {
            let word_start = match_start - 1;
            let known_unclosed = match q_byte {
                b'\'' => val_start >= no_closing_single_from,
                _ => val_start >= no_closing_double_from,
            };
            let quoted_span = if known_unclosed {
                None
            } else {
                let res = find_posix_quoted_word_end(input, val_start, q_byte);
                if res.is_none() {
                    match q_byte {
                        b'\'' => no_closing_single_from = no_closing_single_from.min(val_start),
                        _ => no_closing_double_from = no_closing_double_from.min(val_start),
                    }
                }
                res
            };

            if let Some((word_end, first_close_idx, was_concatenated)) = quoted_span {
                let raw_val = if was_concatenated {
                    &input[val_start..word_end]
                } else {
                    &input[val_start..first_close_idx]
                };
                let redaction = classify_header_redaction(hdr_name, raw_val, was_concatenated);
                if word_start >= last_emitted {
                    let q_ch = char::from(q_byte);
                    if let Some(ref mut headers) = masked_headers {
                        let text = redaction.map_or_else(
                            || input[match_start..first_close_idx].to_owned(),
                            |r| r.to_owned_header(hdr_name),
                        );
                        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                        buf.push_str(&input[last_emitted..word_start]);
                        buf.push(q_ch);
                        emit_masked_header_placeholder(buf, headers, text);
                        buf.push(q_ch);
                        last_emitted = word_end;
                    } else if let Some(rep) = redaction {
                        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                        buf.push_str(&input[last_emitted..word_start]);
                        buf.push(q_ch);
                        rep.write_into(buf, hdr_name);
                        buf.push(q_ch);
                        last_emitted = word_end;
                    }
                }
                cursor = word_end.max(val_start);
                continue;
            }

            // Unclosed quoted header: if value starts on the very next line (`Header:\nSECRET`),
            // scrub through the end of that next line so truncated multiline secrets cannot leak.
            let unclosed_end = if input[val_start..line_end].trim().is_empty() && line_end < len {
                let mut next_start = line_end;
                if bytes[next_start] == b'\r' {
                    next_start += 1;
                }
                if next_start < len && bytes[next_start] == b'\n' {
                    next_start += 1;
                }
                input[next_start..]
                    .find(['\r', '\n'])
                    .map_or(len, |rel| next_start + rel)
            } else {
                line_end
            };
            let raw_val = &input[val_start..unclosed_end];
            if let Some(rep) = classify_header_redaction(hdr_name, raw_val, false) {
                if match_start >= last_emitted {
                    let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                    buf.push_str(&input[last_emitted..match_start]);
                    rep.write_into(buf, hdr_name);
                    last_emitted = unclosed_end;
                }
            }
            cursor = unclosed_end.max(val_start);
            continue;
        }

        let raw_val = &input[val_start..line_end];
        if let Some(rep) = classify_header_redaction(hdr_name, raw_val, false) {
            if match_start >= last_emitted {
                let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
                buf.push_str(&input[last_emitted..match_start]);
                rep.write_into(buf, hdr_name);
                last_emitted = line_end;
            }
        }
        cursor = line_end.max(val_start);
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_emitted..]);
            std::borrow::Cow::Owned(buf)
        }
        None => std::borrow::Cow::Borrowed(input),
    }
}

/// Safely POSIX-single-quotes a string for shell command snippets (`'` -> `'\''`),
/// stripping CR/LF/NUL control characters that could split a single-line command.
#[must_use]
pub(crate) fn shell_single_quote(input: &str) -> String {
    let single_line = input.replace(['\r', '\n', '\0'], "");
    format!("'{}'", single_line.replace('\'', "'\\''"))
}

/// Applies [`SecretRedactor`], ANSI/bidi stripping, NUL removal, and query/header token scrubbing
/// so emitted SARIF payloads contain zero live credentials and pass `bounty-report-studio lint --strict`.
#[must_use]
pub fn scrub_for_disclosure(input: &str) -> String {
    let no_nul: std::borrow::Cow<'_, str> = if input.contains('\0') {
        std::borrow::Cow::Owned(input.replace('\0', ""))
    } else {
        std::borrow::Cow::Borrowed(input)
    };
    let clean_ctrl = sanitize_ansi_cwe150(&no_nul);
    let mut masked_headers = Vec::new();
    let pre_headers = scrub_extra_disclosure_headers_inner(&clean_ctrl, Some(&mut masked_headers));
    let (redacted_cow, redactor_hits) = SecretRedactor::new().redact_cow(pre_headers.as_ref());
    let mut scrubbed = if masked_headers.is_empty() {
        redacted_cow.into_owned()
    } else {
        restore_masked_headers(redacted_cow.as_ref(), &masked_headers)
    };
    if redactor_hits > 0 {
        if let std::borrow::Cow::Owned(updated) = scrub_extra_disclosure_headers_inner(&scrubbed, None) {
            scrubbed = updated;
        }
    }
    if scrubbed.contains('=') {
        if let Some(re) = extra_disclosure_query_regex() {
            if let std::borrow::Cow::Owned(updated) =
                re.replace_all(&scrubbed, "${1}<REDACTED_SECRET>")
            {
                scrubbed = updated;
            }
        }
    }
    scrubbed
}

const fn sarif_level(severity: FindingSeverity) -> &'static str {
    match severity {
        FindingSeverity::Critical | FindingSeverity::High => "error",
        FindingSeverity::Medium => "warning",
        FindingSeverity::Low | FindingSeverity::Info => "note",
    }
}

fn default_cvss_score(severity: FindingSeverity) -> f32 {
    match severity {
        FindingSeverity::Critical => 9.3,
        FindingSeverity::High => 8.1,
        FindingSeverity::Medium => 5.8,
        FindingSeverity::Low => 3.1,
        FindingSeverity::Info => 0.0,
    }
}

fn default_cvss31_vector(severity: FindingSeverity) -> &'static str {
    match severity {
        FindingSeverity::Critical => "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
        FindingSeverity::High => "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:N",
        FindingSeverity::Medium => "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:L/I:L/A:N",
        FindingSeverity::Low | FindingSeverity::Info => {
            "CVSS:3.1/AV:L/AC:H/PR:L/UI:R/S:U/C:L/I:N/A:N"
        }
    }
}

fn normalize_sarif_title(raw_title: &str, rule_id: &str, target: &str) -> String {
    let base = scrub_for_disclosure(raw_title)
        .replace(['\r', '\n'], " ")
        .trim()
        .to_owned();
    let mut title = if base.is_empty() {
        format!("Verified Security Boundary Finding ({rule_id}) in {target}")
    } else {
        base
    };
    if title.len() < 32 {
        title = format!("{title} ({rule_id}) affecting {target}");
    }
    title
}

fn default_remediation(clean_cwe: Option<&str>, clean_rule_id: &str, clean_target: &str) -> String {
    let cwe = clean_cwe
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(clean_rule_id);
    scrub_for_disclosure(&format!(
        "Enforce strict server-side validation and authorization boundary controls for {cwe} on {clean_target}, and add an automated regression test reproducing the negative and positive oracle probes."
    ))
}

/// Emits an OASIS SARIF 2.1.0 [`serde_json::Value`] compatible with `bounty-report-studio/core/sarif.mjs`.
///
/// All finding fields, evidence excerpts, and repro recipes are scrubbed through [`SecretRedactor`]
/// prior to emission.
#[must_use]
pub fn emit_sarif_value(findings: &[Finding], options: &SarifExportOptions) -> Value {
    let mut rules: Vec<Value> = Vec::new();
    let mut rule_index_by_id: BTreeMap<String, usize> = BTreeMap::new();
    let mut results: Vec<Value> = Vec::new();

    for finding in findings {
        if !options.include_suppressed
            && matches!(
                finding.status,
                FindingStatus::SuppressedNoise | FindingStatus::TransientOrFalsePositive
            )
        {
            continue;
        }

        let clean_rule_id = {
            let s = scrub_for_disclosure(&finding.rule_id);
            if s.is_empty() {
                "LODESTONE-RULE".to_owned()
            } else {
                s
            }
        };
        let clean_target = {
            let s = scrub_for_disclosure(&finding.target_url);
            if s.is_empty() {
                "in-scope-target".to_owned()
            } else {
                s
            }
        };
        let clean_finding_key = scrub_for_disclosure(&finding.finding_key);
        let clean_program = scrub_for_disclosure(&finding.program_id);
        let clean_title = normalize_sarif_title(&finding.title, &clean_rule_id, &clean_target);
        let clean_evidence = scrub_for_disclosure(&finding.redacted_evidence);
        let clean_cwe = finding.cwe_id.as_deref().map(scrub_for_disclosure);
        let clean_cve = finding.cve_id.as_deref().map(scrub_for_disclosure);

        let score = finding
            .cvss_score
            .filter(|s| s.is_finite() && (0.0..=10.0).contains(s))
            .unwrap_or_else(|| default_cvss_score(finding.severity));
        let score_str = format!("{score:.1}");

        let (cvss31, cvss40) = match finding.cvss_vector.as_deref().map(str::trim) {
            Some(v) if v.starts_with("CVSS:4.0/") => (None, Some(scrub_for_disclosure(v))),
            Some(v) if v.starts_with("CVSS:3.1/") => (Some(scrub_for_disclosure(v)), None),
            _ => (
                Some(default_cvss31_vector(finding.severity).to_owned()),
                None,
            ),
        };

        let is_kev = options.kev_finding_keys.contains(&finding.finding_key);
        let epss = options
            .epss_by_finding_key
            .get(&finding.finding_key)
            .copied()
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

        let matching_chains: Vec<&ChainFinding> = options
            .chains
            .iter()
            .filter(|c| c.member_finding_ids.contains(&finding.finding_key))
            .collect();

        let remediation_text = options
            .remediation_overrides
            .get(&finding.finding_key)
            .map(|s| scrub_for_disclosure(s))
            .or_else(|| {
                matching_chains
                    .first()
                    .map(|c| scrub_for_disclosure(&c.remediation_summary))
            })
            .unwrap_or_else(|| {
                default_remediation(clean_cwe.as_deref(), &clean_rule_id, &clean_target)
            });

        let level = sarif_level(finding.severity);
        let res_kind = if finding.status == FindingStatus::DisputedNeedsHumanReview {
            "review"
        } else {
            "fail"
        };

        // Register rule once per distinct rule_id with strictly program- and asset-agnostic
        // metadata so shared rules never leak one program's target_url or program_id into another.
        let rule_index = if let Some(&idx) = rule_index_by_id.get(&clean_rule_id) {
            idx
        } else {
            let idx = rules.len();
            rule_index_by_id.insert(clean_rule_id.clone(), idx);

            let mut rule_tags = vec!["security".to_owned(), "lodestone".to_owned()];
            if let Some(cwe) = clean_cwe.as_ref().filter(|s| !s.is_empty()) {
                rule_tags.push(cwe.clone());
            }

            let mut rule_props = Map::new();
            rule_props.insert("tags".into(), json!(rule_tags));
            rule_props.insert("security-severity".into(), json!(score_str));
            rule_props.insert("precision".into(), json!("high"));
            if let Some(ref cwe) = clean_cwe {
                rule_props.insert("cwe".into(), json!(cwe));
                rule_props.insert("cweIds".into(), json!([cwe]));
            }

            let rule_short_desc = match clean_cwe.as_deref().filter(|s| !s.is_empty()) {
                Some(cwe) => format!("Verified Security Boundary Rule `{clean_rule_id}` ({cwe})"),
                None => format!("Verified Security Boundary Rule `{clean_rule_id}`"),
            };
            let full_desc = match clean_cwe.as_deref().filter(|s| !s.is_empty()) {
                Some(cwe) => format!(
                    "Deterministic verification rule `{clean_rule_id}` ({cwe}) detects verified security boundary violations via reproducible differential replay."
                ),
                None => format!(
                    "Deterministic verification rule `{clean_rule_id}` detects verified security boundary violations via reproducible differential replay."
                ),
            };
            let rule_help = match clean_cwe.as_deref().filter(|s| !s.is_empty()) {
                Some(cwe) => format!(
                    "Enforce strict server-side validation and authorization boundary controls for {cwe} (`{clean_rule_id}`), and add automated regression tests reproducing negative and positive oracle probes."
                ),
                None => format!(
                    "Enforce strict server-side validation and authorization boundary controls for rule `{clean_rule_id}`, and add automated regression tests reproducing negative and positive oracle probes."
                ),
            };

            rules.push(json!({
                "id": clean_rule_id,
                "name": clean_rule_id,
                "shortDescription": { "text": scrub_for_disclosure(&rule_short_desc) },
                "fullDescription": { "text": scrub_for_disclosure(&full_desc) },
                "help": { "text": scrub_for_disclosure(&rule_help) },
                "defaultConfiguration": { "level": level },
                "properties": Value::Object(rule_props),
            }));
            idx
        };

        let poc_snippet = finding
            .oracle_receipt
            .as_ref()
            .map(|r| scrub_for_disclosure(r.repro_recipe()))
            .filter(|s| s.trim().len() > 10)
            .unwrap_or_else(|| {
                if clean_evidence.trim().len() > 10 {
                    clean_evidence.clone()
                } else {
                    format!("curl -i -sS {}", shell_single_quote(&clean_target))
                }
            });

        let reliability = finding.oracle_receipt.as_ref().map(|r| {
            let denom = f64::from(r.total_positive_attempts().max(1));
            f64::from(r.positive_passes()) / denom
        });

        let message_text = {
            let mut msg = format!(
                "{clean_title}. Verified on in-scope asset {clean_target} (rule `{clean_rule_id}`, program `{clean_program}`)."
            );
            if let Some(receipt) = finding.oracle_receipt.as_ref() {
                msg.push_str(&format!(
                    " Deterministic replay oracle passed {}/{} positive probes with negative control cleanly rejected (receipt {}).",
                    receipt.positive_passes(),
                    receipt.total_positive_attempts(),
                    scrub_for_disclosure(receipt.receipt_id())
                ));
            }
            if !matching_chains.is_empty() {
                let chain_names: Vec<String> = matching_chains
                    .iter()
                    .map(|c| scrub_for_disclosure(&c.score.rule_name))
                    .collect();
                msg.push_str(&format!(
                    " Correlated compound chain(s): {}.",
                    chain_names.join(", ")
                ));
            }
            scrub_for_disclosure(&msg)
        };

        let mut result_tags = vec![
            "security".to_owned(),
            "lodestone".to_owned(),
            finding.platform.bounty_studio_adapter().to_owned(),
        ];
        if let Some(cwe) = clean_cwe.as_ref().filter(|s| !s.is_empty()) {
            result_tags.push(cwe.clone());
        }
        if let Some(cve) = clean_cve.as_ref().filter(|s| !s.is_empty()) {
            result_tags.push(cve.clone());
        }
        if is_kev {
            result_tags.push("CISA-KEV".to_owned());
        }

        let mut result_props = Map::new();
        result_props.insert("tags".into(), json!(result_tags));
        result_props.insert("target".into(), json!(clean_program));
        result_props.insert("severity".into(), json!(finding.severity.as_str()));
        result_props.insert("security-severity".into(), json!(score_str));
        result_props.insert("findingKey".into(), json!(clean_finding_key));
        result_props.insert("findingStatus".into(), json!(finding.status));
        result_props.insert(
            "platformAdapter".into(),
            json!(finding.platform.bounty_studio_adapter()),
        );
        if let Some(ref cwe) = clean_cwe {
            result_props.insert("cwe".into(), json!(cwe));
            result_props.insert("cweIds".into(), json!([cwe]));
        }
        if let Some(ref cve) = clean_cve {
            result_props.insert("cveId".into(), json!(cve));
            result_props.insert("cveIds".into(), json!([cve]));
        }
        if let Some(ref v31) = cvss31 {
            result_props.insert("cvssV3_1".into(), json!(v31));
        }
        if let Some(ref v40) = cvss40 {
            result_props.insert("cvssV4_0".into(), json!(v40));
        }
        if let Some(rel) = reliability {
            result_props.insert("chainReliability".into(), json!(rel));
        }
        if is_kev {
            result_props.insert("kev_active".into(), json!(true));
        }
        if let Some(e) = epss {
            result_props.insert("epss".into(), json!(e));
        }
        if let Some(ref receipt) = finding.oracle_receipt {
            result_props.insert(
                "oracleReceiptId".into(),
                json!(scrub_for_disclosure(receipt.receipt_id())),
            );
            result_props.insert(
                "evidenceSha256".into(),
                json!(scrub_for_disclosure(receipt.evidence_sha256())),
            );
            result_props.insert(
                "transcriptBlake3".into(),
                json!(scrub_for_disclosure(receipt.transcript_blake3())),
            );
            result_props.insert("flakyWarning".into(), json!(receipt.is_flaky_warning()));
        }
        if let Some(ref dup) = finding.duplicate_risk {
            result_props.insert("duplicateRisk".into(), json!(dup.risk));
            result_props.insert(
                "duplicateRiskBanner".into(),
                json!(scrub_for_disclosure(&dup.banner)),
            );
            result_props.insert("priorArtMatches".into(), json!(dup.prior_art_matches));
        }
        if let Some((b3, s256)) = options
            .merkle_roots_by_finding_key
            .get(&finding.finding_key)
        {
            result_props.insert("merkleRootBlake3".into(), json!(scrub_for_disclosure(b3)));
            result_props.insert("merkleRootSha256".into(), json!(scrub_for_disclosure(s256)));
        }
        if !matching_chains.is_empty() {
            let chain_summaries: Vec<Value> = matching_chains
                .iter()
                .map(|c| {
                    let clean_cap_path: Vec<String> = c
                        .capability_path
                        .iter()
                        .map(|s| scrub_for_disclosure(s))
                        .collect();
                    let safe_cvss = if c.score.combined_cvss.is_finite() {
                        c.score.combined_cvss
                    } else {
                        0.0
                    };
                    json!({
                        "chainId": scrub_for_disclosure(&c.chain_id),
                        "ruleName": scrub_for_disclosure(&c.score.rule_name),
                        "combinedCvss": safe_cvss,
                        "combinedSeverity": scrub_for_disclosure(&c.score.combined_severity),
                        "capabilityPath": clean_cap_path,
                    })
                })
                .collect();
            result_props.insert("correlatedChains".into(), Value::Array(chain_summaries));
        }
        if finding.platform == Platform::Immunefi {
            result_props.insert(
                "regulations".into(),
                json!(["Protocol Solvency & Funds-at-Risk Local Fork Verification"]),
            );
        }

        let neg_flow_msg = scrub_for_disclosure(&format!(
            "Send benign negative-control probe to confirm baseline rejection for rule `{clean_rule_id}`."
        ));
        let pos_flow_msg = scrub_for_disclosure(&format!(
            "Execute positive replay probe against `{clean_target}` and verify deterministic security boundary violation."
        ));
        let code_flows = json!([
            {
                "threadFlows": [
                    {
                        "locations": [
                            {
                                "location": {
                                    "physicalLocation": {
                                        "artifactLocation": { "uri": clean_target }
                                    },
                                    "message": {
                                        "text": neg_flow_msg
                                    }
                                }
                            },
                            {
                                "location": {
                                    "physicalLocation": {
                                        "artifactLocation": { "uri": clean_target }
                                    },
                                    "message": {
                                        "text": pos_flow_msg
                                    }
                                }
                            }
                        ]
                    }
                ]
            }
        ]);

        results.push(json!({
            "ruleId": clean_rule_id,
            "ruleIndex": rule_index,
            "level": level,
            "kind": res_kind,
            "rank": (f64::from(score) * 10.0).round(),
            "message": { "text": message_text },
            "locations": [
                {
                    "physicalLocation": {
                        "artifactLocation": { "uri": clean_target },
                        "region": {
                            "startLine": 1,
                            "snippet": { "text": poc_snippet }
                        }
                    }
                }
            ],
            "codeFlows": code_flows,
            "fixes": [
                {
                    "description": { "text": remediation_text }
                }
            ],
            "partialFingerprints": {
                "lodestone/v1": clean_finding_key,
                "primaryLocationLineHash": clean_finding_key
            },
            "properties": Value::Object(result_props)
        }));
    }

    let clean_tool_name = scrub_for_disclosure(&options.tool_name);
    let clean_tool_version = scrub_for_disclosure(&options.tool_version);
    let clean_info_uri = scrub_for_disclosure(&options.information_uri);

    json!({
        "$schema": SARIF_SCHEMA_URI,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": clean_tool_name,
                        "version": clean_tool_version,
                        "semanticVersion": clean_tool_version,
                        "informationUri": clean_info_uri,
                        "rules": rules
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": true
                    }
                ],
                "results": results
            }
        ]
    })
}

/// Serializes findings to pretty-printed OASIS SARIF 2.1.0 JSON string.
///
/// # Errors
/// Returns [`EvidenceError::Core`] if JSON serialization fails.
pub fn emit_sarif_json(
    findings: &[Finding],
    options: &SarifExportOptions,
) -> Result<String, EvidenceError> {
    let value = emit_sarif_value(findings, options);
    let mut rendered = serde_json::to_string_pretty(&value)
        .map_err(|e| EvidenceError::Core(lodestone_core::CoreError::Json(e)))?;
    rendered.push('\n');
    Ok(rendered)
}

#[cfg(test)]
mod tests {
    use lodestone_core::{OracleKind, OracleProofReceipt, ReplayTripletProof};

    use super::*;

    #[test]
    fn sarif_emitter_scrubs_secrets_and_emits_valid_210_structure() {
        let receipt = OracleProofReceipt::from_verified_triplet(
            OracleKind::HttpDifferentialReplay,
            &ReplayTripletProof {
                positive_passes: 3,
                total_positive_attempts: 3,
                negative_control_rejected: true,
                scope_allowed: true,
                evidence_sha256: "a".repeat(64),
                transcript_blake3: "b".repeat(64),
                repro_recipe: "curl -sS -H 'Authorization: Bearer live_secret_token_9999999' 'https://api.acme.test/v1/export?access_token=abcdef1234567890'".into(),
            },
        )
        .expect("receipt");

        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let f = Finding {
            finding_key: "c".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/v1/export?api_key=live_query_secret_999999".into(),
            rule_id: "bola-export-read".into(),
            matcher_name: "owner_canary".into(),
            title: "Cross-Tenant Export Access in Reporting API".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some("CWE-639".into()),
            cve_id: None,
            cvss_vector: Some("CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:N/A:N".into()),
            cvss_score: Some(6.5),
            redacted_evidence: format!(
                "{aws_tok} Cookie: session=secret_cookie_1234567890"
            ),
            oracle_receipt: Some(receipt),
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_010,
        };

        let sarif_str = emit_sarif_json(&[f], &SarifExportOptions::default()).expect("emit");
        assert!(!sarif_str.contains("live_secret_token_9999999"));
        assert!(!sarif_str.contains("abcdef1234567890"));
        assert!(!sarif_str.contains("live_query_secret_999999"));
        assert!(!sarif_str.contains(&aws_tok));
        assert!(!sarif_str.contains("secret_cookie_1234567890"));

        let doc: Value = serde_json::from_str(&sarif_str).expect("valid json");
        assert_eq!(doc["version"], "2.1.0");
        assert_eq!(doc["$schema"], SARIF_SCHEMA_URI);
        assert_eq!(doc["runs"][0]["results"].as_array().unwrap().len(), 1);
        assert_eq!(doc["runs"][0]["results"][0]["ruleId"], "bola-export-read");
        assert_eq!(doc["runs"][0]["results"][0]["level"], "error");
        assert_eq!(
            doc["runs"][0]["results"][0]["properties"]["findingStatus"],
            json!(FindingStatus::Corroborated)
        );
    }

    #[test]
    fn sarif_fallback_curl_escapes_single_quotes_preventing_shell_injection() {
        let f = Finding {
            finding_key: "d".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/q?x=';id;'".into(),
            rule_id: "reflected-param".into(),
            matcher_name: "m1".into(),
            title: "Reflected Injection Vector With Single Quote In Target URL".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::Candidate,
            cwe_id: Some("CWE-79".into()),
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "short".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };

        let doc = emit_sarif_value(&[f], &SarifExportOptions::default());
        let snippet = doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
            ["snippet"]["text"]
            .as_str()
            .expect("snippet text");
        assert_eq!(
            snippet,
            "curl -i -sS 'https://api.acme.test/q?x='\\'';id;'\\'''"
        );
        // Must never contain an unescaped raw `';id;'` breakout sequence.
        assert!(!snippet.contains("q?x=';id;'"));
        assert_eq!(
            doc["runs"][0]["results"][0]["properties"]["findingStatus"],
            json!(FindingStatus::Candidate)
        );
    }

    #[test]
    fn sarif_emits_real_finding_status_across_all_six_variants() {
        let all_statuses = [
            FindingStatus::Candidate,
            FindingStatus::Corroborated,
            FindingStatus::DisputedNeedsHumanReview,
            FindingStatus::PendingHumanReview,
            FindingStatus::TransientOrFalsePositive,
            FindingStatus::SuppressedNoise,
        ];

        let findings: Vec<Finding> = all_statuses
            .iter()
            .enumerate()
            .map(|(idx, &status)| Finding {
                finding_key: format!("{idx:064x}"),
                program_id: "hackerone:acme".into(),
                platform: Platform::HackerOne,
                target_url: format!("https://api.acme.test/v1/item/{idx}"),
                rule_id: format!("rule-status-{idx}"),
                matcher_name: "m".into(),
                title: format!("Finding Status Verification Case Number {idx} Long Title"),
                severity: FindingSeverity::High,
                status,
                cwe_id: Some("CWE-639".into()),
                cve_id: None,
                cvss_vector: None,
                cvss_score: Some(7.5),
                redacted_evidence: "verified replay differential output payload".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000,
                last_seen_unix: 1_700_000_000,
            })
            .collect();

        // Default options omit SuppressedNoise & TransientOrFalsePositive (4 emitted).
        let default_doc = emit_sarif_value(&findings, &SarifExportOptions::default());
        let default_results = default_doc["runs"][0]["results"]
            .as_array()
            .expect("results array");
        assert_eq!(default_results.len(), 4);
        assert_eq!(default_results[2]["kind"], "review");
        assert_eq!(default_results[0]["kind"], "fail");

        // With include_suppressed=true, all 6 statuses are emitted faithfully.
        let opts = SarifExportOptions {
            include_suppressed: true,
            ..SarifExportOptions::default()
        };
        let full_doc = emit_sarif_value(&findings, &opts);
        let full_results = full_doc["runs"][0]["results"]
            .as_array()
            .expect("full results");
        assert_eq!(full_results.len(), 6);
        for (idx, expected_status) in all_statuses.iter().enumerate() {
            assert_eq!(
                full_results[idx]["properties"]["findingStatus"],
                json!(expected_status),
                "mismatch for status index {idx}"
            );
        }
    }

    #[test]
    fn sarif_handles_empty_findings_all_severities_cvss40_chains_and_scrubbing() {
        // 1. Empty findings list produces valid SARIF 2.1.0 shell with zero rules/results.
        let empty = emit_sarif_value(&[], &SarifExportOptions::default());
        assert_eq!(empty["version"], SARIF_VERSION);
        assert_eq!(
            empty["runs"][0]["tool"]["driver"]["rules"]
                .as_array()
                .expect("rules")
                .len(),
            0
        );
        assert_eq!(
            empty["runs"][0]["results"]
                .as_array()
                .expect("results")
                .len(),
            0
        );

        // 2. scrub_for_disclosure strips NUL, ANSI escapes, API-key headers, and query secrets.
        let dirty = "\x1b[31mALERT\x1b[0m\0 X-Api-Key: supersecretapikey123456\nhttps://a.test?token=tok_secret_value_1234567890";
        let clean = scrub_for_disclosure(dirty);
        assert!(!clean.contains('\0'));
        assert!(!clean.contains("\x1b[31m"));
        assert!(!clean.contains("supersecretapikey123456"));
        assert!(!clean.contains("tok_secret_value_1234567890"));
        assert!(clean.contains("<REDACTED_API_KEY>"));
        assert!(clean.contains("<REDACTED_SECRET>"));

        // 3. All 5 severities, CVSS 4.0, Immunefi regulations, KEV/EPSS, Merkle roots & chains.
        let severities = [
            (FindingSeverity::Critical, "error", "9.3"),
            (FindingSeverity::High, "error", "8.1"),
            (FindingSeverity::Medium, "warning", "5.8"),
            (FindingSeverity::Low, "note", "3.1"),
            (FindingSeverity::Info, "note", "0.0"),
        ];
        let mut findings = Vec::new();
        let mut opts = SarifExportOptions::default();
        for (i, (sev, _, _)) in severities.iter().enumerate() {
            let key = format!("{i:064x}");
            findings.push(Finding {
                finding_key: key.clone(),
                program_id: "immunefi:proto".into(),
                platform: Platform::Immunefi,
                target_url: format!("https://rpc.proto.test/v1/{i}"),
                rule_id: format!("sev-rule-{i}"),
                matcher_name: "m".into(),
                title: "Short".into(),
                severity: *sev,
                status: FindingStatus::Corroborated,
                cwe_id: Some("CWE-862".into()),
                cve_id: Some("CVE-2025-11111".into()),
                cvss_vector: if i == 0 {
                    Some("CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N".into())
                } else {
                    None
                },
                cvss_score: None,
                redacted_evidence: "verified cross-layer evidence excerpt".into(),
                oracle_receipt: None,
                duplicate_risk: None,
                first_seen_unix: 1_700_000_000,
                last_seen_unix: 1_700_000_000,
            });
            if i == 0 {
                opts.kev_finding_keys.insert(key.clone());
                opts.epss_by_finding_key.insert(key.clone(), 0.91);
                opts.merkle_roots_by_finding_key
                    .insert(key.clone(), ("a".repeat(64), "b".repeat(64)));
                opts.chains.push(ChainFinding {
                    chain_id: "chain_001".into(),
                    program_id: "immunefi:proto".into(),
                    member_finding_ids: vec![key],
                    capability_path: vec!["ExposedSourcemap".into(), "AuthzDriftSink".into()],
                    score: lodestone_core::ChainScore {
                        combined_cvss: 9.4,
                        combined_severity: "critical".into(),
                        rule_name: "sourcemap_undocumented_route_authz_drift".into(),
                    },
                    remediation_summary: "Lock down exposed sourcemap and admin guard.".into(),
                });
            }
        }

        let doc = emit_sarif_value(&findings, &opts);
        let results = doc["runs"][0]["results"].as_array().expect("results");
        assert_eq!(results.len(), 5);
        for (i, (_, expected_level, expected_score)) in severities.iter().enumerate() {
            assert_eq!(results[i]["level"], *expected_level);
            assert_eq!(
                results[i]["properties"]["security-severity"],
                *expected_score
            );
            assert!(results[i]["properties"]["regulations"].is_array());
        }
        assert!(results[0]["properties"]["cvssV4_0"].is_string());
        assert_eq!(results[0]["properties"]["kev_active"], json!(true));
        assert_eq!(results[0]["properties"]["epss"], json!(0.91));
        assert_eq!(
            results[0]["properties"]["correlatedChains"]
                .as_array()
                .expect("chains")
                .len(),
            1
        );
        assert!(results[0]["properties"]["merkleRootBlake3"].is_string());
    }

    #[test]
    fn sarif_remediation_override_duplicate_risk_and_empty_rule_fallback() {
        let key = "e".repeat(64);
        let f = Finding {
            finding_key: key.clone(),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "".into(),
            rule_id: "".into(),
            matcher_name: "m".into(),
            title: "".into(),
            severity: FindingSeverity::Low,
            status: FindingStatus::PendingHumanReview,
            cwe_id: None,
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(f32::NAN),
            redacted_evidence: "".into(),
            oracle_receipt: None,
            duplicate_risk: Some(lodestone_core::DuplicateRiskScore {
                risk: 0.72,
                prior_art_matches: 3,
                banner: "Authorization: Bearer secret_dup_tok_123456".into(),
            }),
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let mut opts = SarifExportOptions::default();
        opts.remediation_overrides
            .insert(key, "Apply explicit custom remediation guidance.".into());

        let doc = emit_sarif_value(&[f], &opts);
        let res = &doc["runs"][0]["results"][0];
        assert_eq!(res["ruleId"], "LODESTONE-RULE");
        assert_eq!(
            res["fixes"][0]["description"]["text"],
            "Apply explicit custom remediation guidance."
        );
        assert_eq!(res["properties"]["security-severity"], "3.1");
        assert_eq!(res["properties"]["priorArtMatches"], 3);
        let banner = res["properties"]["duplicateRiskBanner"]
            .as_str()
            .expect("banner");
        assert!(!banner.contains("secret_dup_tok_123456"));
    }

    #[test]
    fn sarif_fallback_curl_strips_newlines_and_escapes_multiple_single_quotes() {
        let f = Finding {
            finding_key: "f".repeat(64),
            program_id: "hackerone:acme".into(),
            platform: Platform::HackerOne,
            target_url: "https://api.acme.test/a'b'\n;uname".into(),
            rule_id: "r-quote".into(),
            matcher_name: "m".into(),
            title: "Multi Quote And Newline Escaping Verification Finding".into(),
            severity: FindingSeverity::Medium,
            status: FindingStatus::DisputedNeedsHumanReview,
            cwe_id: None,
            cve_id: None,
            cvss_vector: None,
            cvss_score: None,
            redacted_evidence: "tiny".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let doc = emit_sarif_value(&[f], &SarifExportOptions::default());
        let snippet = doc["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
            ["snippet"]["text"]
            .as_str()
            .expect("snippet");
        assert!(!snippet.contains('\n'));
        assert!(!snippet.contains('\r'));
        assert_eq!(
            snippet,
            "curl -i -sS 'https://api.acme.test/a'\\''b'\\'';uname'"
        );
    }

    #[test]
    fn scrub_for_disclosure_respects_single_quote_boundaries_for_curl_headers() {
        // Already-redacted single-quoted curl header + URL must NOT be clobbered.
        let preserved =
            "curl -i -sS --max-redirs 0 -H 'X-Api-Key: <REDACTED_HEADER>' 'https://api.acme.test/v1/export'";
        assert_eq!(scrub_for_disclosure(preserved), preserved);

        // Multiple single-quoted live headers + secret query param scrub independently while
        // preserving quotes and URL structure.
        let key1 = ["live", "xapikey", "secret", "11112222"].join("_");
        let key2 = ["live", "openai", "header", "33334444"].join("_");
        let qtok = ["live", "query", "oauth", "555566667777"].join("_");
        let cmd = format!(
            "curl -H 'X-Api-Key: {key1}' -H 'X-OpenAI-API-Key: {key2}' 'https://api.acme.test/v1?access_token={qtok}'"
        );
        let scrubbed = scrub_for_disclosure(&cmd);
        assert!(!scrubbed.contains(&key1));
        assert!(!scrubbed.contains(&key2));
        assert!(!scrubbed.contains(&qtok));
        assert_eq!(
            scrubbed,
            "curl -H 'X-Api-Key: <REDACTED_API_KEY>' -H 'X-OpenAI-API-Key: <REDACTED_API_KEY>' 'https://api.acme.test/v1?access_token=<REDACTED_SECRET>'"
        );
        // Idempotent across repeated scrubbing passes.
        assert_eq!(scrub_for_disclosure(&scrubbed), scrubbed);
    }

    #[test]
    fn sarif_rules_are_program_agnostic_and_all_fields_including_chains_are_scrubbed() {
        let aws_tok = ["AKIA", "IOSFODNN7EXAMPLE"].join("");
        let gh_tok = ["ghp", "1234567890abcdefghijklmnopqrstuv1234"].join("_");
        let q_tok = ["live", "chain", "query", "999988887777"].join("_");
        let hdr_tok = ["live", "chain", "header", "111122223333"].join("_");

        let key_a = "1".repeat(64);
        let key_b = "2".repeat(64);
        let f_alpha = Finding {
            finding_key: key_a.clone(),
            program_id: "hackerone:alpha-secret-prog".into(),
            platform: Platform::HackerOne,
            target_url: format!("https://alpha-private.internal/v1/export?access_token={q_tok}"),
            rule_id: format!("shared-bola-rule-{aws_tok}"),
            matcher_name: "m".into(),
            title: "Alpha Confidential Program Finding Title".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some(format!("CWE-639-{gh_tok}")),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(8.0),
            redacted_evidence: format!("X-OpenAI-API-Key: {hdr_tok}"),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };
        let f_beta = Finding {
            finding_key: key_b,
            program_id: "bugcrowd:beta-prog".into(),
            platform: Platform::Bugcrowd,
            target_url: "https://api.beta.test/v2/invoices".into(),
            rule_id: format!("shared-bola-rule-{aws_tok}"),
            matcher_name: "m".into(),
            title: "Beta Independent Program Finding Title".into(),
            severity: FindingSeverity::High,
            status: FindingStatus::Corroborated,
            cwe_id: Some(format!("CWE-639-{gh_tok}")),
            cve_id: None,
            cvss_vector: None,
            cvss_score: Some(7.5),
            redacted_evidence: "clean beta evidence excerpt".into(),
            oracle_receipt: None,
            duplicate_risk: None,
            first_seen_unix: 1_700_000_000,
            last_seen_unix: 1_700_000_000,
        };

        let mut opts = SarifExportOptions::default();
        opts.chains.push(ChainFinding {
            chain_id: format!("chain-{aws_tok}"),
            program_id: "hackerone:alpha-secret-prog".into(),
            member_finding_ids: vec![key_a],
            capability_path: vec![
                format!("Sink:{gh_tok}"),
                format!("https://a.test?api_key={q_tok}"),
            ],
            score: lodestone_core::ChainScore {
                combined_cvss: 9.1,
                combined_severity: format!("critical-{aws_tok}"),
                rule_name: format!("compound-rule-X-OpenAI-API-Key: {hdr_tok}"),
            },
            remediation_summary: format!("Rotate token={q_tok} and lock down endpoint."),
        });

        let sarif_json = emit_sarif_json(&[f_alpha, f_beta], &opts).expect("emit sarif");

        // Zero raw secrets anywhere in emitted SARIF document (rules, default_remediation,
        // correlatedChains, messages, properties, codeFlows).
        for secret in [&aws_tok, &gh_tok, &q_tok, &hdr_tok] {
            assert!(
                !sarif_json.contains(secret),
                "secret `{secret}` leaked into SARIF output: {sarif_json}"
            );
        }

        // Shared `rules` section must be completely program- and asset-agnostic (zero leak from
        // Program A into shared rule definitions referenced by Program B).
        let doc: Value = serde_json::from_str(&sarif_json).expect("valid sarif json");
        let rules_json =
            serde_json::to_string(&doc["runs"][0]["tool"]["driver"]["rules"]).expect("rules json");
        assert_eq!(
            doc["runs"][0]["tool"]["driver"]["rules"]
                .as_array()
                .expect("rules")
                .len(),
            1
        );
        for leaked_program_a in [
            "alpha-private.internal",
            "alpha-secret-prog",
            "Alpha Confidential Program",
        ] {
            assert!(
                !rules_json.contains(leaked_program_a),
                "Program A detail `{leaked_program_a}` leaked into shared SARIF rules: {rules_json}"
            );
        }
    }

    #[test]
    fn scrub_for_disclosure_blocks_posix_quote_concatenation_and_multiline_curl_headers() {
        // Reproducer 1: adjacent single-quote concatenation (`''`) on Authorization header.
        let r1 = "curl -H 'Authorization: Bearer s1''LIVE_SECRET_999' 'https://ex.com'";
        let s1 = scrub_for_disclosure(r1);
        assert!(!s1.contains("s1"));
        assert!(!s1.contains("LIVE_SECRET_999"));
        assert_eq!(
            s1,
            "curl -H 'Authorization: Bearer [REDACTED]' 'https://ex.com'"
        );
        assert_eq!(scrub_for_disclosure(&s1), s1);

        // Reproducer 2: mixed single/double quote concatenation (`'"'"'`) on X-Api-Key header.
        let r2 = r#"curl -H 'X-Api-Key: p1'"'"'LIVE_SECRET_999' 'https://ex.com'"#;
        let s2 = scrub_for_disclosure(r2);
        assert!(!s2.contains("p1"));
        assert!(!s2.contains("LIVE_SECRET_999"));
        assert_eq!(
            s2,
            "curl -H 'X-Api-Key: <REDACTED_API_KEY>' 'https://ex.com'"
        );
        assert_eq!(scrub_for_disclosure(&s2), s2);

        // Also without a trailing URL (reaches EOF cleanly).
        let r2_eof = r#"curl -H 'X-Api-Key: p1'"'"'LIVE_SECRET_999'"#;
        let s2_eof = scrub_for_disclosure(r2_eof);
        assert!(!s2_eof.contains("p1"));
        assert!(!s2_eof.contains("LIVE_SECRET_999"));
        assert_eq!(s2_eof, "curl -H 'X-Api-Key: <REDACTED_API_KEY>'");

        // Reproducer 3: multiline single-quoted header with POSIX `'\''` escaped quote.
        let r3 = "curl -H 'X-Api-Key:\npart1'\\''LIVE_SECRET' 'https://ex.com'";
        let s3 = scrub_for_disclosure(r3);
        assert!(!s3.contains("part1"));
        assert!(!s3.contains("LIVE_SECRET"));
        assert_eq!(
            s3,
            "curl -H 'X-Api-Key: <REDACTED_API_KEY>' 'https://ex.com'"
        );
        assert_eq!(scrub_for_disclosure(&s3), s3);

        // Also without trailing URL and unclosed multiline truncated variant.
        let r3_eof = "curl -H 'X-Api-Key:\npart1'\\''LIVE_SECRET'";
        let s3_eof = scrub_for_disclosure(r3_eof);
        assert!(!s3_eof.contains("part1"));
        assert!(!s3_eof.contains("LIVE_SECRET"));
        assert_eq!(s3_eof, "curl -H 'X-Api-Key: <REDACTED_API_KEY>'");

        let r3_unclosed = "curl -H 'X-Api-Key:\nTRUNCATED_LIVE_SECRET";
        let s3_unclosed = scrub_for_disclosure(r3_unclosed);
        assert!(!s3_unclosed.contains("TRUNCATED_LIVE_SECRET"));
        assert!(s3_unclosed.contains("<REDACTED_API_KEY>"));

        // Single-quoted multi-header Cookie + Authorization concatenation preserves trailing URL.
        let sq_multi = "curl -H 'Authorization: Bearer s1''LIVE_SECRET_888' -H 'Cookie: sid=c1''LIVE_COOKIE_777' 'https://ex.com'";
        let s_sq_multi = scrub_for_disclosure(sq_multi);
        assert!(!s_sq_multi.contains("LIVE_SECRET_888"));
        assert!(!s_sq_multi.contains("LIVE_COOKIE_777"));
        assert_eq!(
            s_sq_multi,
            "curl -H 'Authorization: Bearer [REDACTED]' -H 'Cookie: [REDACTED_COOKIE]' 'https://ex.com'"
        );

        // Double-quoted concatenation and JSON-embedded header scrubbing: zero secret leakage
        // through `scrub_for_disclosure`, and exact quote-boundary preservation in
        // `scrub_extra_disclosure_headers`.
        let dq = r#"curl -H "Authorization: Bearer s1""LIVE_SECRET_888" -H 'Cookie: sid=c1''LIVE_COOKIE_777' 'https://ex.com'"#;
        let s_dq_hdr = scrub_extra_disclosure_headers(dq);
        assert_eq!(
            s_dq_hdr,
            r#"curl -H "Authorization: Bearer [REDACTED]" -H 'Cookie: [REDACTED_COOKIE]' 'https://ex.com'"#
        );
        let s_dq = scrub_for_disclosure(dq);
        assert!(!s_dq.contains("s1"));
        assert!(!s_dq.contains("LIVE_SECRET_888"));
        assert!(!s_dq.contains("LIVE_COOKIE_777"));

        let json_embedded = r#"{"header":"X-Api-Key: live_json_secret_123","safe":"keep_me"}"#;
        assert_eq!(
            scrub_extra_disclosure_headers(json_embedded),
            r#"{"header":"X-Api-Key: <REDACTED_API_KEY>","safe":"keep_me"}"#
        );
        let s_json = scrub_for_disclosure(json_embedded);
        assert!(!s_json.contains("live_json_secret_123"));
        assert_eq!(
            s_json,
            r#"{"header":"X-Api-Key: <REDACTED_API_KEY>","safe":"keep_me"}"#
        );
        assert_eq!(scrub_for_disclosure(&s_json), s_json);
    }

    #[test]
    fn scrub_for_disclosure_is_linear_on_repeated_escaped_and_unclosed_quotes_and_preserves_json_escaped_curl() {
        // 1. JSON-escaped curl header preserves trailing `https://ex.com` and valid JSON structure.
        let json_escaped =
            r#"{"cmd":"curl -H \"Authorization: Bearer SECRET_TOKEN_999\" https://ex.com"}"#;
        let scrubbed_json = scrub_for_disclosure(json_escaped);
        assert!(!scrubbed_json.contains("SECRET_TOKEN_999"));
        assert_eq!(
            scrubbed_json,
            r#"{"cmd":"curl -H \"Authorization: Bearer [REDACTED]\" https://ex.com"}"#
        );
        assert!(scrubbed_json.contains("https://ex.com"));
        assert!(
            serde_json::from_str::<Value>(&scrubbed_json).is_ok(),
            "scrubbed JSON must remain valid JSON: {scrubbed_json}"
        );
        assert_eq!(scrub_for_disclosure(&scrubbed_json), scrubbed_json);

        // 2. Repeated escaped `\"X-Api-Key: a\n` x 30,000 must run in strict O(n) (< 250 ms in release,
        //    >60x below the old quadratic >15,000 ms bug, without flaking under parallel test CPU load).
        let repeated_escaped = "\\\"X-Api-Key: a\n".repeat(30_000);
        let t0 = std::time::Instant::now();
        let scrubbed_escaped = scrub_for_disclosure(&repeated_escaped);
        let elapsed_escaped = t0.elapsed();
        assert!(scrubbed_escaped.contains("X-Api-Key: <REDACTED_API_KEY>"));
        let budget_ms: u128 = if cfg!(not(debug_assertions)) {
            250
        } else {
            1_500
        };
        assert!(
            elapsed_escaped.as_millis() < budget_ms,
            "30k repeated escaped-quote headers must run in strict O(n) (< {budget_ms} ms), took {elapsed_escaped:?}"
        );

        // 3. Repeated unclosed single- and double-quoted headers also stay O(n) via EOF high-water marks.
        let repeated_unclosed_sq = "'X-Api-Key: a\n".repeat(5_000);
        let t1 = std::time::Instant::now();
        let scrubbed_sq = scrub_for_disclosure(&repeated_unclosed_sq);
        let elapsed_sq = t1.elapsed();
        assert!(scrubbed_sq.contains("X-Api-Key: <REDACTED_API_KEY>"));
        assert!(
            elapsed_sq.as_millis() < budget_ms,
            "5k repeated unclosed single-quoted headers must stay O(n) (< {budget_ms} ms), took {elapsed_sq:?}"
        );

        let repeated_unclosed_dq = "\"X-Api-Key: a\n".repeat(5_000);
        let t2 = std::time::Instant::now();
        let scrubbed_dq = scrub_for_disclosure(&repeated_unclosed_dq);
        let elapsed_dq = t2.elapsed();
        assert!(scrubbed_dq.contains("X-Api-Key: <REDACTED_API_KEY>"));
        assert!(
            elapsed_dq.as_millis() < budget_ms,
            "5k repeated unclosed double-quoted headers must stay O(n) (< {budget_ms} ms), took {elapsed_dq:?}"
        );
    }
}
