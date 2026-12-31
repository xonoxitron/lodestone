//! Linear-time (`O(n)`) secret/PII redaction and CWE-150 ANSI terminal sanitization.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::OnceLock;

use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use base64::Engine as _;
use regex::{Captures, Regex, RegexSet};

const AUTH_HEADER_PREFIX_PAT: &str = r"(?im)\b(proxy-authorization|authorization)[ \t]*:[ \t]*";
const SENSITIVE_HEADER_PREFIX_PAT: &str = r"(?im)\b(x-api-key|x-goog-api-key|x-openai-api-key|x-anthropic-api-key|ocp-apim-subscription-key|x-mcp-token|x-mcp-api-key|api-key|x-auth-token|x-amz-security-token|x-session-token|x-csrf-token|x-xsrf-token|private-token)[ \t]*:[ \t]*";
const COOKIE_HEADER_PREFIX_PAT: &str = r"(?im)\b(set-cookie|cookie)[ \t]*:[ \t]*";
const PEM_PREFILTER_PAT: &str = r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY";
const QUERY_SECRET_PAT: &str = r#"(?im)(^|[?&#])(access_token|client_secret|client_assertion|api_key|apikey|refresh_token|id_token|auth_token|session_token|mcp_token|token|secret|password|passwd|pwd|signature|sig|session_id|jwt|bearer)=([^\s&#'<>"]+)"#;

const PREFILTER_IDX_AUTH: usize = 0;
const PREFILTER_IDX_SENSITIVE_HDR: usize = 1;
const PREFILTER_IDX_COOKIE: usize = 2;
const PREFILTER_IDX_PEM: usize = 3;
const PREFILTER_IDX_RULES_OFFSET: usize = 4;

struct CompiledRule {
    regex: Regex,
    replacement: &'static str,
}

fn auth_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(AUTH_HEADER_PREFIX_PAT).ok())
        .as_ref()
}

fn sensitive_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(SENSITIVE_HEADER_PREFIX_PAT).ok())
        .as_ref()
}

fn cookie_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(COOKIE_HEADER_PREFIX_PAT).ok())
        .as_ref()
}

fn query_secret_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(QUERY_SECRET_PAT).ok())
        .as_ref()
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

fn is_already_redacted_placeholder(val: &str) -> bool {
    let v = val.trim();
    v.is_empty() || is_exact_redacted_placeholder(v)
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

fn is_already_redacted_query_value(val: &str) -> bool {
    let v = val.trim();
    v.is_empty()
        || is_exact_redacted_placeholder(v)
        || matches!(
            v,
            "[REDACTED_JWT]"
                | "[REDACTED_AWS_KEY]"
                | "[REDACTED_GIT_TOKEN]"
                | "[REDACTED_STRIPE_KEY]"
                | "[REDACTED_SLACK_TOKEN]"
                | "[REDACTED_AI_KEY]"
                | "[REDACTED_GCP_KEY]"
                | "[REDACTED_CREDS]"
        )
        || v.eq_ignore_ascii_case("%5BREDACTED%5D")
        || v.eq_ignore_ascii_case("%3CREDACTED_SECRET%3E")
        || v.eq_ignore_ascii_case("%3CREDACTED%3E")
}

#[inline]
const fn is_posix_shell_word_delimiter(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\r' | b'\n' | b';' | b'|' | b'&' | b'(' | b')' | b'<' | b'>'
    )
}

/// Scans a POSIX single-quoted shell header word starting at `val_start` (right after
/// `'Header: `) until the unquoted shell word ends, returning
/// `Some((val_end, next_cursor, needs_closing_single_quote))`.
///
/// Correctly consumes:
/// - Newlines inside single quotes (e.g. `'X-Api-Key:\npart1'\''LIVE'`).
/// - Adjacent POSIX shell quote concatenations with zero intervening whitespace:
///   - `''` (empty/adjacent single-quoted run: `'Bearer s1''LIVE_S2'`)
///   - `'\''` (backslash-escaped single quote + resumed single quote)
///   - `'"..."'` (adjacent double-quoted run including `\"` escapes: `'p1'"'"'LIVE'`)
///   - unquoted characters concatenated directly onto the closing quote (`'p1'LIVE`)
///
/// Returns `None` if the opening single quote is never closed before EOF (allowing the caller
/// to fall back safely to line-bounded redaction without consuming an entire unrelated document).
fn find_single_quoted_shell_word_end(
    input: &str,
    val_start: usize,
) -> Option<(usize, usize, bool)> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = val_start;
    let mut in_single = true;

    while i < len {
        if in_single {
            if bytes[i] == b'\'' {
                // Closing single quote reached. Check whether POSIX shell word ends right here
                // or continues immediately via adjacent quote/escape/unquoted concatenation.
                if i + 1 >= len || is_posix_shell_word_delimiter(bytes[i + 1]) {
                    return Some((i, i + 1, false));
                }
                i += 1;
                in_single = false;
            } else {
                i += 1;
            }
        } else {
            let b = bytes[i];
            if is_posix_shell_word_delimiter(b) {
                return Some((i, i, true));
            }
            if b == b'\'' {
                in_single = true;
                i += 1;
            } else if b == b'"' {
                // Consume adjacent double-quoted segment (respecting `\"` / `\\` escapes).
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            } else if b == b'\\' && i + 1 < len {
                // Backslash-escaped literal outside quotes (e.g. `\'` in `'\''`).
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    if !in_single {
        // Word was closed and reached EOF on an adjacent double-quoted or unquoted tail.
        Some((len, len, true))
    } else {
        None
    }
}

/// Extends `line_end` across RFC 7230 folded continuation lines (`\r?\n[ \t]+`) when the initial
/// header line has an empty/whitespace value (e.g. `X-Api-Key:\n\tLIVE_SECRET`), ensuring
/// multiline folded HTTP headers cannot evade redaction.
fn extend_folded_header_line_end(input: &str, val_start: usize, mut line_end: usize) -> usize {
    let bytes = input.as_bytes();
    let len = bytes.len();
    if !input[val_start..line_end].trim().is_empty() {
        return line_end;
    }
    while line_end < len {
        let next_line_start =
            if bytes[line_end] == b'\r' && line_end + 1 < len && bytes[line_end + 1] == b'\n' {
                line_end + 2
            } else if bytes[line_end] == b'\n' || bytes[line_end] == b'\r' {
                line_end + 1
            } else {
                break;
            };
        if next_line_start < len && matches!(bytes[next_line_start], b' ' | b'\t') {
            line_end = input[next_line_start..]
                .find(['\r', '\n'])
                .map_or(len, |rel| next_line_start + rel);
        } else {
            break;
        }
    }
    line_end
}

/// Linear-time (`O(n)`) single-pass header scrubber that stops at the end of a POSIX
/// single-quoted shell word (including concatenated `''`, `'"..."'`, `'\''`, and multiline
/// `'Header:\n...'` values) when a header starts immediately after `'`, advancing the scan cursor
/// past that word so every subsequent header on the same line is independently matched and scrubbed.
///
/// Allocates zero bytes when no replacement is needed (`Cow::Borrowed`).
fn replace_headers_linear<'a, F>(
    input: &'a str,
    re: &Regex,
    mut format_replacement: F,
) -> (Cow<'a, str>, usize)
where
    F: FnMut(&str, &str) -> Option<String>,
{
    let bytes = input.as_bytes();
    let len = input.len();
    let mut cursor = 0_usize;
    let mut last_emitted = 0_usize;
    let mut out: Option<String> = None;
    let mut hits = 0_usize;

    while cursor < len {
        let Some(caps) = re.captures_at(input, cursor) else {
            break;
        };
        let Some(full) = caps.get(0) else {
            break;
        };
        let match_start = full.start();
        let val_start = full.end();
        let hdr_name = caps.get(1).map_or("", |m| m.as_str());

        let raw_line_end = input[val_start..]
            .find(['\r', '\n'])
            .map_or(len, |rel| val_start + rel);

        let inside_single_quote = match_start > 0 && bytes[match_start - 1] == b'\'';
        let (val_end, next_cursor, needs_closing_sq) = if inside_single_quote {
            if let Some((ve, nc, close_sq)) = find_single_quoted_shell_word_end(input, val_start) {
                (ve, nc, close_sq)
            } else {
                let folded_end = extend_folded_header_line_end(input, val_start, raw_line_end);
                (folded_end, folded_end, false)
            }
        } else {
            let folded_end = extend_folded_header_line_end(input, val_start, raw_line_end);
            (folded_end, folded_end, false)
        };

        let hdr_val = &input[val_start..val_end];
        if let Some(rep) = format_replacement(hdr_name, hdr_val) {
            let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
            buf.push_str(&input[last_emitted..match_start]);
            buf.push_str(&rep);
            if needs_closing_sq {
                buf.push('\'');
            }
            last_emitted = val_end;
            hits += 1;
        }

        // Guarantee strictly monotonic forward progress (`val_start > match_start >= cursor`).
        cursor = next_cursor.max(val_start);
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_emitted..]);
            (Cow::Owned(buf), hits)
        }
        None => (Cow::Borrowed(input), 0),
    }
}

const RULE_SPECS: &[(&str, &str)] = &[
    // 0: Full PEM / OpenSSH / PGP private key blocks (linear-time non-greedy match)
    (
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
        "[REDACTED_PRIVATE_KEY]",
    ),
    // 1: Truncated/unclosed PEM or PGP private key header + armored lines only (never eats next-line secrets)
    (
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[^\r\n]*(?:\r?\n(?:[A-Za-z0-9+/=]{12,}|(?:Proc-Type|DEK-Info|Version|Comment|Hash):[^\r\n]*))*",
        "[REDACTED_PRIVATE_KEY]",
    ),
    // 2: Credentials embedded in URIs (http/https/socks5/db/cache/mq/ws/ftp/ldap/ssh)
    (
        r"(?i)\b(https?|socks5h?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?|ftps?|ldaps?|wss?|sftp|ssh)://[^/\s:@]{1,128}:[^/\s@]{1,256}@",
        "$1://[REDACTED_CREDS]@",
    ),
    // 3: JWTs (header.payload.signature, including unsigned trailing-dot tokens and `-`-terminated signatures)
    (
        r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*",
        "[REDACTED_JWT]",
    ),
    // 4: AWS Access Keys
    (
        r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b",
        "[REDACTED_AWS_KEY]",
    ),
    // 5: GitHub / GitLab tokens
    (
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b|\bglpat-[A-Za-z0-9_-]{20,}\b",
        "[REDACTED_GIT_TOKEN]",
    ),
    // 6: Stripe live/restricted keys
    (
        r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b",
        "[REDACTED_STRIPE_KEY]",
    ),
    // 7: Slack tokens
    (
        r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b",
        "[REDACTED_SLACK_TOKEN]",
    ),
    // 8: OpenAI / Anthropic / Groq / HF keys (including service-account & legacy sk- keys)
    (
        r"\bsk-(?:proj-|svcacct-|ant-api\d{2}-)?[A-Za-z0-9_-]{24,}\b|\bhf_[A-Za-z0-9]{24,}\b|\bgsk_[A-Za-z0-9]{24,}\b",
        "[REDACTED_AI_KEY]",
    ),
    // 9: Google API keys
    (r"\bAIza[0-9A-Za-z_-]{35}\b", "[REDACTED_GCP_KEY]"),
];

fn compiled_rules() -> &'static [CompiledRule] {
    static RULES: OnceLock<Vec<CompiledRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        RULE_SPECS
            .iter()
            .filter_map(|(pat, rep)| {
                Regex::new(pat).ok().map(|regex| CompiledRule {
                    regex,
                    replacement: rep,
                })
            })
            .collect()
    })
}

/// Single-pass DFA prefilter across all header prefixes, PEM header trigger, token patterns,
/// and query-string secret keys so clean inputs exit in one scan with zero heap allocations.
fn prefilter_regex_set() -> Option<&'static RegexSet> {
    static SET: OnceLock<Option<RegexSet>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut patterns = Vec::with_capacity(PREFILTER_IDX_RULES_OFFSET + RULE_SPECS.len() - 1);
        patterns.push(AUTH_HEADER_PREFIX_PAT);
        patterns.push(SENSITIVE_HEADER_PREFIX_PAT);
        patterns.push(COOKIE_HEADER_PREFIX_PAT);
        patterns.push(PEM_PREFILTER_PAT);
        // Add non-PEM token rules (indices 2..RULE_SPECS.len()).
        for (pat, _) in &RULE_SPECS[2..] {
            patterns.push(*pat);
        }
        patterns.push(QUERY_SECRET_PAT);
        RegexSet::new(patterns).ok()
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

/// Linear-time secret and credential scrubber invoked before persistence, SSE streaming,
/// or evidence export.
#[derive(Debug, Clone, Default)]
pub struct SecretRedactor;

impl SecretRedactor {
    /// Creates a new [`SecretRedactor`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Zero-allocation fast-path secret scrubber returning `(Cow::Borrowed(input), 0)` when
    /// `input` contains no recognizable credentials, headers, query secrets, JWTs, or keys.
    ///
    /// Scrubs:
    /// - HTTP/proxy authorization headers (all auth schemes + schemeless values), provider API-key
    ///   headers (`X-API-Key`, `X-OpenAI-API-Key`, `X-Anthropic-API-Key`, `X-Goog-API-Key`,
    ///   `Ocp-Apim-Subscription-Key`, `X-Auth-Token`, `Cookie`/`Set-Cookie`, etc.), safely
    ///   handling multi-header single-quoted `curl -H '...' -H '...'` recipes.
    /// - PEM/OpenSSH/PGP private key blocks (closed and truncated).
    /// - URI-embedded credentials, signed & unsigned JWTs, AWS/Git/Stripe/Slack/AI/GCP tokens.
    /// - Disclosure-grade query/fragment/form secret parameters (`access_token`, `client_secret`,
    ///   `api_key`, `apikey`, `refresh_token`, `id_token`, `token`, `secret`, `password`,
    ///   `passwd`, `pwd`, `signature`, `sig`, `session_id`, `jwt`, `bearer`, etc.).
    #[must_use]
    pub fn redact_cow<'a>(&self, input: &'a str) -> (Cow<'a, str>, usize) {
        if input.is_empty() {
            return (Cow::Borrowed(input), 0);
        }

        let set_matches = prefilter_regex_set().map(|set| set.matches(input));
        if let Some(ref m) = set_matches {
            if !m.matched_any() {
                return (Cow::Borrowed(input), 0);
            }
        }

        let mut current: Cow<'a, str> = Cow::Borrowed(input);
        let mut total = 0_usize;

        // 1. Scrub Authorization / Proxy-Authorization across ALL auth schemes & parameters.
        let run_auth = set_matches
            .as_ref()
            .is_none_or(|m| m.matched(PREFILTER_IDX_AUTH));
        if run_auth {
            if let Some(auth_re) = auth_header_regex() {
                let (next, hits) =
                    replace_headers_linear(current.as_ref(), auth_re, |hdr, hdr_val| {
                        let trimmed = hdr_val.trim();
                        if is_already_redacted_auth_value(trimmed) {
                            return None;
                        }
                        if let Some((first_tok, rest)) = trimmed.split_once(char::is_whitespace) {
                            if !rest.trim().is_empty() && is_known_auth_scheme(first_tok) {
                                return Some(format!("{hdr}: {first_tok} [REDACTED]"));
                            }
                        }
                        Some(format!("{hdr}: [REDACTED]"))
                    });
                if hits > 0 {
                    total += hits;
                    current = Cow::Owned(next.into_owned());
                }
            }
        }

        // 2. Scrub sensitive provider/API/session/CSRF headers and Cookie/Set-Cookie while
        //    preserving already-redacted placeholders and multi-header single-quoted recipes.
        for (idx, re_opt, token) in [
            (
                PREFILTER_IDX_SENSITIVE_HDR,
                sensitive_header_regex(),
                "[REDACTED]",
            ),
            (
                PREFILTER_IDX_COOKIE,
                cookie_header_regex(),
                "[REDACTED_COOKIE]",
            ),
        ] {
            let should_run = set_matches.as_ref().is_none_or(|m| m.matched(idx));
            if should_run {
                if let Some(hdr_re) = re_opt {
                    let (next, hits) =
                        replace_headers_linear(current.as_ref(), hdr_re, |hdr, hdr_val| {
                            if is_already_redacted_placeholder(hdr_val) {
                                return None;
                            }
                            Some(format!("{hdr}: {token}"))
                        });
                    if hits > 0 {
                        total += hits;
                        current = Cow::Owned(next.into_owned());
                    }
                }
            }
        }

        // 3. Scrub PEM private keys, URI credentials, JWTs, and cloud/AI/VCS secret tokens.
        let rules = compiled_rules();
        let run_pem = set_matches
            .as_ref()
            .is_none_or(|m| m.matched(PREFILTER_IDX_PEM));
        if run_pem {
            // Short-circuit closed-PEM scan unless an `-----END ` marker is present.
            if let Some(closed_pem) = rules.first() {
                if current.contains("-----END ") {
                    let matches = closed_pem.regex.find_iter(current.as_ref()).count();
                    if matches > 0 {
                        total += matches;
                        let replaced = closed_pem
                            .regex
                            .replace_all(current.as_ref(), closed_pem.replacement)
                            .into_owned();
                        current = Cow::Owned(replaced);
                    }
                }
            }
            if let Some(unclosed_pem) = rules.get(1) {
                let matches = unclosed_pem.regex.find_iter(current.as_ref()).count();
                if matches > 0 {
                    total += matches;
                    let replaced = unclosed_pem
                        .regex
                        .replace_all(current.as_ref(), unclosed_pem.replacement)
                        .into_owned();
                    current = Cow::Owned(replaced);
                }
            }
        }

        for (offset, rule) in rules.iter().skip(2).enumerate() {
            let prefilter_idx = PREFILTER_IDX_RULES_OFFSET + offset;
            let should_run = set_matches
                .as_ref()
                .is_none_or(|m| m.matched(prefilter_idx));
            if !should_run {
                continue;
            }
            let matches = rule.regex.find_iter(current.as_ref()).count();
            if matches > 0 {
                total += matches;
                let replaced = rule
                    .regex
                    .replace_all(current.as_ref(), rule.replacement)
                    .into_owned();
                current = Cow::Owned(replaced);
            }
        }

        // 4. Scrub disclosure-grade query/fragment/form secret parameters (`?access_token=...`, etc.).
        let query_prefilter_idx = PREFILTER_IDX_RULES_OFFSET + RULE_SPECS.len().saturating_sub(2);
        let run_query = set_matches
            .as_ref()
            .is_none_or(|m| m.matched(query_prefilter_idx));
        if run_query {
            if let Some(q_re) = query_secret_regex() {
                let mut q_hits = 0_usize;
                let replaced = q_re.replace_all(current.as_ref(), |caps: &Captures<'_>| {
                    let delim = caps.get(1).map_or("", |m| m.as_str());
                    let key = caps.get(2).map_or("", |m| m.as_str());
                    let val = caps.get(3).map_or("", |m| m.as_str());
                    if is_already_redacted_query_value(val) {
                        return caps
                            .get(0)
                            .map_or_else(String::new, |m| m.as_str().to_owned());
                    }
                    q_hits += 1;
                    format!("{delim}{key}=<REDACTED_SECRET>")
                });
                if q_hits > 0 {
                    total += q_hits;
                    current = Cow::Owned(replaced.into_owned());
                }
            }
        }

        (current, total)
    }

    /// Zero-allocation convenience helper returning only the scrubbed [`Cow<'a, str>`].
    #[must_use]
    pub fn scrub_cow<'a>(&self, input: &'a str) -> Cow<'a, str> {
        self.redact_cow(input).0
    }

    /// Scrubs recognized live tokens, cookies, proxy/HTTP authorization headers (all schemes
    /// including `Digest`, `AWS4-HMAC-SHA256`, `Negotiate`, and schemeless tokens), provider
    /// API-key headers, query-string secret parameters, DB/MQ URIs, signed & unsigned JWTs,
    /// and PEM/PGP private keys from `input`, returning `(redacted, redaction_count)`.
    #[must_use]
    pub fn redact_str(&self, input: &str) -> (String, usize) {
        let (cow, count) = self.redact_cow(input);
        (cow.into_owned(), count)
    }

    /// Convenience helper returning only the redacted string.
    #[must_use]
    pub fn scrub(&self, input: &str) -> String {
        self.redact_str(input).0
    }

    /// Masks each non-empty registered secret (`len >= 6`) across **5 encodings** —
    /// raw, lowercase & uppercase URL percent-encoded, standard & URL-safe base64
    /// (padded and unpadded), lowercase (& uppercase) hex, and JSON-escaped — and then
    /// passes the result through standard pattern-based [`Self::scrub`] (`#400` §4 Rank 5).
    ///
    /// Inspired by Blood Browser's `agent_guard` multi-encoding secret masker.
    #[must_use]
    pub fn scrub_known_secrets(&self, input: &str, known_secrets: &[&str]) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut needles: BTreeSet<String> = BTreeSet::new();
        for &raw_secret in known_secrets {
            if raw_secret.len() < 6 {
                continue;
            }
            collect_secret_encodings(raw_secret, &mut needles);
        }

        if needles.is_empty() {
            return self.scrub(input);
        }

        // Replace longest encodings first so padded/escaped forms are masked atomically
        // before any shorter prefix (e.g. padded base64 before unpadded base64).
        let mut sorted_needles: Vec<String> = needles.into_iter().collect();
        sorted_needles.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut current = input.to_owned();
        for needle in &sorted_needles {
            if current.contains(needle.as_str()) {
                current = current.replace(needle.as_str(), "[REDACTED]");
            }
        }
        self.scrub(&current)
    }
}

/// Minimum byte length of a registered secret eligible for multi-encoding masking.
const MIN_KNOWN_SECRET_LEN: usize = 6;

fn percent_encode_bytes(
    bytes: &[u8],
    keep_unreserved: bool,
    keep_alnum_only: bool,
    upper: bool,
) -> String {
    const UPPER_HEX: &[u8; 16] = b"0123456789ABCDEF";
    const LOWER_HEX: &[u8; 16] = b"0123456789abcdef";
    let hex_table = if upper { UPPER_HEX } else { LOWER_HEX };
    let mut out = String::with_capacity(bytes.len() * 3);
    for &b in bytes {
        let keep = if keep_unreserved {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
        } else if keep_alnum_only {
            b.is_ascii_alphanumeric()
        } else {
            false
        };
        if keep {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(hex_table[(b >> 4) as usize] as char);
            out.push(hex_table[(b & 0x0f) as usize] as char);
        }
    }
    out
}

fn json_escape_inner(secret: &str) -> Option<String> {
    let encoded = serde_json::to_string(secret).ok()?;
    encoded
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .map(str::to_owned)
}

fn json_html_safe_escape_inner(base_json_inner: &str) -> String {
    let mut out = String::with_capacity(base_json_inner.len());
    for ch in base_json_inner.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\'' => out.push_str("\\u0027"),
            '/' => out.push_str("\\/"),
            other => out.push(other),
        }
    }
    out
}

fn collect_secret_encodings(secret: &str, out: &mut BTreeSet<String>) {
    if secret.len() < MIN_KNOWN_SECRET_LEN {
        return;
    }
    let bytes = secret.as_bytes();
    // 1. Raw
    out.insert(secret.to_owned());

    // 2. URL percent-encoded (lowercase & uppercase; RFC 3986 unreserved, alnum-only, and full-byte)
    for upper in [false, true] {
        out.insert(percent_encode_bytes(bytes, true, false, upper));
        out.insert(percent_encode_bytes(bytes, false, true, upper));
        out.insert(percent_encode_bytes(bytes, false, false, upper));
    }

    // 3. Base64 (standard & URL-safe, padded & unpadded)
    for b64 in [
        STANDARD.encode(bytes),
        STANDARD_NO_PAD.encode(bytes),
        URL_SAFE.encode(bytes),
        URL_SAFE_NO_PAD.encode(bytes),
    ] {
        if b64.len() >= MIN_KNOWN_SECRET_LEN {
            out.insert(b64);
        }
    }

    // 4. Hex (lowercase & uppercase)
    out.insert(hex::encode(bytes));
    out.insert(hex::encode_upper(bytes));

    // 5. JSON-escaped (standard + HTML/slash-escaped variant)
    if let Some(json_esc) = json_escape_inner(secret) {
        if json_esc.len() >= MIN_KNOWN_SECRET_LEN {
            let html_esc = json_html_safe_escape_inner(&json_esc);
            if html_esc.len() >= MIN_KNOWN_SECRET_LEN {
                out.insert(html_esc);
            }
            out.insert(json_esc);
        }
    }
}

/// Sanitizes arbitrary untrusted text for terminal output (CWE-150):
/// strips 7-bit CSI/OSC/DCS/PM/APC/SOS ANSI escape sequences (terminated by BEL, 7-bit ST `ESC \`,
/// or 8-bit C1 ST `U+009C`), C0/C1 control characters (preserving `\n` and `\t`), and Unicode
/// bidirectional override characters (including `U+061C`).
#[must_use]
pub fn sanitize_ansi_cwe150(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                // CSI: ESC [ ... final byte 0x40..=0x7E
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                // OSC / DCS / PM / APC / SOS: ESC (]|P|^|_|X) ... BEL, ESC \, or C1 ST (U+009C)
                Some(']') | Some('P') | Some('^') | Some('_') | Some('X') => {
                    chars.next();
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        if c == '\x07' || c == '\u{009c}' || (prev_esc && c == '\\') {
                            break;
                        }
                        prev_esc = c == '\x1b';
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        let code = ch as u32;
        // Filter C0 controls (except \n and \t), DEL, C1 controls, and bidi overrides.
        let is_c0 = code < 0x20 && ch != '\n' && ch != '\t';
        let is_c1_or_del = code == 0x7F || (0x80..=0x9F).contains(&code);
        let is_bidi = matches!(
            code,
            0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
        );
        if !is_c0 && !is_c1_or_del && !is_bidi {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redactor_scrubs_secrets_and_proxy_creds() {
        let redactor = SecretRedactor::new();
        let aws_key = ["AKIA", "IOSFODNN7EXAMPLE"].concat();
        let jwt = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "abc1234567890",
        ]
        .join(".");
        let sample = format!(
            "Proxy-Authorization: Basic bG9kZXN0b25lOnNlY3JldA==\n\
             http://lodestone:supersecret@127.0.0.1:45555\n\
             {aws_key}\n\
             {jwt}\n\
             Cookie: session=abcdef123456\n"
        );
        let (scrubbed, count) = redactor.redact_str(&sample);
        assert!(count >= 5);
        assert!(!scrubbed.contains("bG9kZXN0b25lOnNlY3JldA=="));
        assert!(!scrubbed.contains("supersecret"));
        assert!(!scrubbed.contains(&aws_key));
        assert!(!scrubbed.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!scrubbed.contains("session=abcdef123456"));
    }

    #[test]
    fn redactor_scrubs_digest_aws4_schemeless_auth_short_cookies_pgp_and_extra_schemes() {
        let redactor = SecretRedactor::new();
        let pgp_hdr = ["-----BEGIN", "PGP", "PRIVATE KEY BLOCK-----"].join(" ");
        let pgp_ftr = ["-----END", "PGP", "PRIVATE KEY BLOCK-----"].join(" ");
        let stripe_tok = ["sk", "live", "51AbCdEfGhIjKlMnOpQrStUv"].join("_");
        let gh_tok = ["ghp", "1234567890abcdefghij1234567890abcd"].join("_");
        let slack_tok = ["xoxb", "1234567890", "abcdef1234567890"].join("-");
        let gcp_tok = format!("{}{}", "AIzaSy", "DaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe");
        let openai_tok = ["sk", "proj", "1234567890abcdefghijklmnopqrstuvwxyz"].join("-");
        let sample = format!(
            "Authorization: Digest username=\"alice\", realm=\"api\", nonce=\"dcd98b\", response=\"6629fae49393a05397450978507c4ef1\"\n\
             Authorization: AWS4-HMAC-SHA256 Credential=AKIA1234/20261230/us-east-1/s3/aws4_request, Signature=deadbeef0123456789\n\
             Authorization: raw_opaque_secret_token_xyz\n\
             X-Api-Key: secret_api_key_value\n\
             Cookie: a=1\n\
             rediss://default:redis_secret@cache.internal:6379/0\n\
             amqps://user:mq_secret@broker.internal:5671/\n\
             {pgp_hdr}\n\
             lQOYBGXSecretBodyData1234567890\n\
             {pgp_ftr}\n\
             {stripe_tok}\n\
             {gh_tok}\n\
             {slack_tok}\n\
             {gcp_tok}\n\
             {openai_tok}\n"
        );
        let scrubbed = redactor.scrub(&sample);
        for leaked in [
            "6629fae49393a05397450978507c4ef1",
            "deadbeef0123456789",
            "raw_opaque_secret_token_xyz",
            "secret_api_key_value",
            "a=1",
            "redis_secret",
            "mq_secret",
            "lQOYBGXSecretBodyData1234567890",
            "51AbCdEfGhIjKlMnOpQrStUv",
            &gh_tok[..14],
            &slack_tok[..15],
            &gcp_tok[..18],
            &openai_tok[..18],
        ] {
            assert!(
                !scrubbed.contains(leaked),
                "secret `{leaked}` leaked in: {scrubbed}"
            );
        }
        assert!(scrubbed.contains("Authorization: Digest [REDACTED]"));
        assert!(scrubbed.contains("Authorization: AWS4-HMAC-SHA256 [REDACTED]"));
        assert!(scrubbed.contains("Authorization: [REDACTED]"));
        assert_eq!(compiled_rules().len(), 10);

        // Single-quoted curl repro recipes preserve `<REDACTED_HEADER>` & trailing URLs,
        // while live secrets inside single quotes are scrubbed cleanly.
        let curl_already = "curl -i -H 'Authorization: <REDACTED_HEADER>' -H 'X-Api-Key: <REDACTED_HEADER>' 'https://example.com/api'";
        assert_eq!(redactor.scrub(curl_already), curl_already);
        let curl_live =
            "curl -i -H 'Authorization: Bearer live_secret_xyz' 'https://example.com/api'";
        assert_eq!(
            redactor.scrub(curl_live),
            "curl -i -H 'Authorization: Bearer [REDACTED]' 'https://example.com/api'"
        );

        // Also test truncated unclosed PEM/PGP private key without clobbering adjacent lines.
        let ssh_hdr = ["-----BEGIN", "OPENSSH", "PRIVATE KEY-----"].join(" ");
        let truncated = format!("{ssh_hdr}\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmU=\nsafe_next_line\n");
        let scrubbed_trunc = redactor.scrub(&truncated);
        assert!(!scrubbed_trunc.contains("b3BlbnNzaC1rZXktdjE"));
        assert!(scrubbed_trunc.contains("[REDACTED_PRIVATE_KEY]"));
        assert!(scrubbed_trunc.contains("safe_next_line"));
    }

    #[test]
    fn redactor_blocks_multi_header_single_quote_tail_leak_and_unsigned_jwt() {
        let redactor = SecretRedactor::new();

        // Trigger A1: two Authorization headers in single-quoted curl args on one line.
        let multi_auth = "curl -H 'Authorization: Bearer s1' -H 'Authorization: Bearer LIVE_S2' 'https://ex.com'";
        let (out1, hits1) = redactor.redact_str(multi_auth);
        assert_eq!(hits1, 2);
        assert_eq!(
            out1,
            "curl -H 'Authorization: Bearer [REDACTED]' -H 'Authorization: Bearer [REDACTED]' 'https://ex.com'"
        );

        // Trigger A2: already-redacted first header followed by live Proxy-Authorization on same line.
        let mixed_auth = "curl -H 'Authorization: [REDACTED]' -H 'Proxy-Authorization: Basic dXNlcjpwYXNz' 'https://ex.com'";
        let (out2, hits2) = redactor.redact_str(mixed_auth);
        assert_eq!(hits2, 1);
        assert!(!out2.contains("dXNlcjpwYXNz"));
        assert!(out2.contains("'Proxy-Authorization: Basic [REDACTED]'"));

        // Trigger A3: already-redacted X-Api-Key followed by live X-Auth-Token on same line.
        let mixed_hdr = "curl -H 'X-Api-Key: <REDACTED_HEADER>' -H 'X-Auth-Token: LIVE_SECRET_99' 'https://ex.com'";
        let (out3, hits3) = redactor.redact_str(mixed_hdr);
        assert_eq!(hits3, 1);
        assert!(!out3.contains("LIVE_SECRET_99"));
        assert!(out3.contains("'X-Auth-Token: [REDACTED]'"));

        // Trigger A4: two Cookie headers on one line.
        let multi_cookie = "curl -H 'Cookie: a=1' -H 'Cookie: sid=LIVE_COOKIE' 'https://ex.com'";
        let (out4, hits4) = redactor.redact_str(multi_cookie);
        assert_eq!(hits4, 2);
        assert!(!out4.contains("LIVE_COOKIE"));
        assert_eq!(
            out4,
            "curl -H 'Cookie: [REDACTED_COOKIE]' -H 'Cookie: [REDACTED_COOKIE]' 'https://ex.com'"
        );

        // Trigger A5: POSIX escaped single-quote `'\''` inside a single-quoted header value.
        let escaped_quote =
            "curl -H 'Authorization: Bearer part1'\\''LIVE_AFTER_ESC' 'https://ex.com'";
        let (out5, hits5) = redactor.redact_str(escaped_quote);
        assert_eq!(hits5, 1);
        assert!(!out5.contains("part1"));
        assert!(!out5.contains("LIVE_AFTER_ESC"));
        assert_eq!(
            out5,
            "curl -H 'Authorization: Bearer [REDACTED]' 'https://ex.com'"
        );

        // Trigger B: unsigned trailing-dot JWT (alg=none) and hyphen-terminated JWT signature.
        let unsigned_jwt = ["eyJhbGciOiJub25lIn0", "eyJzdWIiOiIxMjM0NTY3ODkwIn0", ""].join(".");
        let jwt_sample = format!("token={unsigned_jwt} next=ok");
        let (out_jwt, hits_jwt) = redactor.redact_str(&jwt_sample);
        assert!(hits_jwt >= 1);
        assert!(!out_jwt.contains("eyJhbGciOiJub25lIn0"));
        assert!(out_jwt.contains("[REDACTED_JWT]"));
        assert!(out_jwt.contains("next=ok"));

        let trailing_dash_jwt = [
            "eyJhbGciOiJIUzI1NiJ9",
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
            "sigvalue-",
        ]
        .join(".");
        let (out_dash, _) = redactor.redact_str(&format!("v={trailing_dash_jwt} end"));
        assert_eq!(out_dash, "v=[REDACTED_JWT] end");
    }

    #[test]
    fn redactor_scrubs_provider_api_key_headers_and_query_string_secret_params() {
        let redactor = SecretRedactor::new();
        let headers = concat!(
            "X-OpenAI-API-Key: openai_live_val_12345\r\n",
            "X-Anthropic-API-Key: anthropic_live_val_12345\r\n",
            "Ocp-Apim-Subscription-Key: azure_apim_val_12345\r\n",
            "X-API-Key: generic_api_val_12345\r\n",
            "Proxy-Authorization: Basic cHJveHk6cGFzcw==\r\n",
        );
        let (scrubbed_hdrs, hdr_hits) = redactor.redact_str(headers);
        assert_eq!(hdr_hits, 5);
        for leak in [
            "openai_live_val_12345",
            "anthropic_live_val_12345",
            "azure_apim_val_12345",
            "generic_api_val_12345",
            "cHJveHk6cGFzcw==",
        ] {
            assert!(!scrubbed_hdrs.contains(leak));
        }

        let query_sample = "https://api.example.test/cb?access_token=tok_a1&client_secret=sec_b2&api_key=key_c3&apikey=key_d4&refresh_token=ref_e5&id_token=id_f6&token=tok_g7&secret=sec_h8&password=pw_i9&passwd=pw_j0&pwd=pw_k1&signature=sig_l2&session_id=sid_m3&jwt=jwt_n4&bearer=br_o5&safe=keep_me#access_token=frag_p6";
        let (scrubbed_q, q_hits) = redactor.redact_str(query_sample);
        assert_eq!(q_hits, 16);
        assert!(scrubbed_q.contains("safe=keep_me"));
        assert!(scrubbed_q.contains("access_token=<REDACTED_SECRET>"));
        for leak in [
            "tok_a1", "sec_b2", "key_c3", "key_d4", "ref_e5", "id_f6", "tok_g7", "sec_h8", "pw_i9",
            "pw_j0", "pw_k1", "sig_l2", "sid_m3", "jwt_n4", "br_o5", "frag_p6",
        ] {
            assert!(
                !scrubbed_q.contains(leak),
                "leaked `{leak}` in {scrubbed_q}"
            );
        }
        // Idempotent on second pass.
        let (again, again_hits) = redactor.redact_cow(&scrubbed_q);
        assert_eq!(again_hits, 0);
        assert!(matches!(again, Cow::Borrowed(_)));
    }

    #[test]
    fn redactor_cow_zero_alloc_fast_path_on_clean_input() {
        let redactor = SecretRedactor::new();
        let clean = "GET /api/v2/health HTTP/1.1\r\nHost: app.example.test\r\nAccept: application/json\r\n\r\n{\"status\":\"ok\"}";
        let (cow, hits) = redactor.redact_cow(clean);
        assert_eq!(hits, 0);
        assert!(matches!(cow, Cow::Borrowed(_)));
        assert_eq!(redactor.scrub_cow(""), Cow::Borrowed(""));
    }

    #[test]
    fn cwe150_strips_ansi_bidi_sos_and_c1_st() {
        let dirty = "\x1b[31mRED\x1b[0m \x1b]0;evil-title\x07 safe\u{202E}\u{061C}rtl\n\tok\r";
        let clean = sanitize_ansi_cwe150(dirty);
        assert_eq!(clean, "RED  safertl\n\tok");

        // C1 ST (U+009C) terminates OSC cleanly without swallowing trailing visible text.
        assert_eq!(sanitize_ansi_cwe150("\x1b]0;x\u{009c}visible"), "visible");
        // ESC X (SOS) stripped cleanly for both 7-bit ST (`ESC \`) and C1 ST (`U+009C`).
        assert_eq!(sanitize_ansi_cwe150("pre\x1bXpayload\x1b\\post"), "prepost");
        assert_eq!(
            sanitize_ansi_cwe150("pre\x1bXpayload\u{009c}post"),
            "prepost"
        );
    }

    #[test]
    fn redactor_blocks_suffix_placeholder_bypass_and_scrubs_x_goog_api_key() {
        let redactor = SecretRedactor::new();

        // Adversarial suffix bypasses MUST be fully scrubbed (never treated as already redacted).
        let bypass_sample = concat!(
            "Cookie: session=LIVE_SECRET_999; dummy=[REDACTED]\r\n",
            "Set-Cookie: sid=LIVE_COOKIE_888; tag=[REDACTED_COOKIE]\r\n",
            "Authorization: Bearer LIVE_BEARER_777 [REDACTED]\r\n",
            "Proxy-Authorization: Basic dXNlcjpwYXNz <REDACTED_HEADER>\r\n",
            "X-Api-Key: live_key_123 [REDACTED]\r\n",
            "X-Goog-Api-Key: gemini_live_secret_header_value\r\n",
            "x-goog-api-key: another_gemini_secret [REDACTED]\r\n",
        );
        let (scrubbed, hits) = redactor.redact_str(bypass_sample);
        assert!(
            hits >= 7,
            "expected >= 7 redactions, got {hits}: {scrubbed}"
        );
        for leaked in [
            "LIVE_SECRET_999",
            "LIVE_COOKIE_888",
            "LIVE_BEARER_777",
            "dXNlcjpwYXNz",
            "live_key_123",
            "gemini_live_secret_header_value",
            "another_gemini_secret",
        ] {
            assert!(
                !scrubbed.contains(leaked),
                "secret `{leaked}` bypassed redactor: {scrubbed}"
            );
        }
        assert!(scrubbed.contains("Cookie: [REDACTED_COOKIE]"));
        assert!(scrubbed.contains("Authorization: Bearer [REDACTED]"));
        assert!(scrubbed.contains("Proxy-Authorization: Basic [REDACTED]"));
        assert!(scrubbed.contains("X-Api-Key: [REDACTED]"));
        assert!(scrubbed.contains("X-Goog-Api-Key: [REDACTED]"));
        assert!(scrubbed.contains("x-goog-api-key: [REDACTED]"));

        // Exact already-redacted headers remain idempotent (`0` extra hits).
        let idempotent = concat!(
            "Authorization: Bearer [REDACTED]\r\n",
            "Authorization: [REDACTED]\r\n",
            "X-Api-Key: [REDACTED]\r\n",
            "X-Goog-Api-Key: <REDACTED_HEADER>\r\n",
            "Cookie: [REDACTED_COOKIE]\r\n",
        );
        let (again, again_hits) = redactor.redact_str(idempotent);
        assert_eq!(again, idempotent);
        assert_eq!(again_hits, 0);
    }

    #[test]
    fn redactor_blocks_compact_json_multi_query_secret_and_posix_concat_multiline_bypasses() {
        let redactor = SecretRedactor::new();

        // `#320 #5`: Compact JSON / JCS multi-query-secret tail leak.
        let compact_json =
            r#"{"a":"https://a.test/?token=SECRET1","b":"https://b.test/?api_key=SECRET2"}"#;
        let (scrubbed_json, json_hits) = redactor.redact_str(compact_json);
        assert_eq!(json_hits, 2);
        assert!(!scrubbed_json.contains("SECRET1"));
        assert!(!scrubbed_json.contains("SECRET2"));
        assert_eq!(
            scrubbed_json,
            r#"{"a":"https://a.test/?token=<REDACTED_SECRET>","b":"https://b.test/?api_key=<REDACTED_SECRET>"}"#
        );

        // Already-redacted first query param followed by live second secret in compact JSON.
        let mixed_json =
            r#"{"a":"https://a.test/?token=[REDACTED]","b":"https://b.test/?api_key=SECRET2"}"#;
        let (scrubbed_mixed, mixed_hits) = redactor.redact_str(mixed_json);
        assert_eq!(mixed_hits, 1);
        assert!(!scrubbed_mixed.contains("SECRET2"));
        assert!(scrubbed_mixed.contains("api_key=<REDACTED_SECRET>"));

        // `#320 #14`: POSIX shell quote-concatenation (`''`, `'"..."'`, unquoted tail) & multiline `curl -H`.
        let concat_sq = "curl -H 'Authorization: Bearer s1''LIVE_SECRET_999' 'https://ex.com'";
        let (out_sq, hits_sq) = redactor.redact_str(concat_sq);
        assert_eq!(hits_sq, 1);
        assert!(!out_sq.contains("LIVE_SECRET_999"));
        assert_eq!(
            out_sq,
            "curl -H 'Authorization: Bearer [REDACTED]' 'https://ex.com'"
        );

        let concat_dq = "curl -H 'X-Api-Key: p1'\"'\"'LIVE_SECRET_999' 'https://ex.com'";
        let (out_dq, hits_dq) = redactor.redact_str(concat_dq);
        assert_eq!(hits_dq, 1);
        assert!(!out_dq.contains("LIVE_SECRET_999"));
        assert!(!out_dq.contains("p1"));
        assert_eq!(out_dq, "curl -H 'X-Api-Key: [REDACTED]' 'https://ex.com'");

        let concat_dq_end = "curl -H 'X-Api-Key: p1'\"LIVE_TAIL_888\" 'https://ex.com'";
        let (out_dq_end, hits_dq_end) = redactor.redact_str(concat_dq_end);
        assert_eq!(hits_dq_end, 1);
        assert!(!out_dq_end.contains("LIVE_TAIL_888"));
        assert_eq!(
            out_dq_end,
            "curl -H 'X-Api-Key: [REDACTED]' 'https://ex.com'"
        );

        let multiline_sq = "curl -H 'X-Api-Key:\npart1'\\''LIVE_SECRET_ML' 'https://ex.com'";
        let (out_ml, hits_ml) = redactor.redact_str(multiline_sq);
        assert_eq!(hits_ml, 1);
        assert!(!out_ml.contains("part1"));
        assert!(!out_ml.contains("LIVE_SECRET_ML"));
        assert_eq!(out_ml, "curl -H 'X-Api-Key: [REDACTED]' 'https://ex.com'");

        // Already-redacted prefix concatenated immediately with live secret MUST be scrubbed.
        let bypass_concat =
            "curl -H 'Authorization: Bearer [REDACTED]''LIVE_CONCAT' 'https://ex.com'";
        let (out_bc, hits_bc) = redactor.redact_str(bypass_concat);
        assert_eq!(hits_bc, 1);
        assert!(!out_bc.contains("LIVE_CONCAT"));

        // RFC 7230 folded multiline HTTP header (`obs-fold`).
        let folded_hdr = "X-Api-Key:\r\n\tFOLDED_SECRET_VAL\r\nSafe: ok";
        let (out_fold, hits_fold) = redactor.redact_str(folded_hdr);
        assert_eq!(hits_fold, 1);
        assert!(!out_fold.contains("FOLDED_SECRET_VAL"));
        assert!(out_fold.contains("Safe: ok"));
    }

    #[test]
    fn scrub_known_secrets_masks_all_five_encodings_and_ignores_short_tokens() {
        let redactor = SecretRedactor::new();
        // Deliberately includes special chars (`+`, `/`, `=`, `"`, `\`, `&`, `?`, `\n`) so
        // raw, URL, std/url-safe base64 (padded/unpadded), hex, and JSON encodings all differ!
        let secret = "s3cr3t+tok/\"\\&?=\n99";
        let raw = secret.to_owned();
        let url_upper = percent_encode_bytes(secret.as_bytes(), true, false, true);
        let url_lower = percent_encode_bytes(secret.as_bytes(), true, false, false);
        let b64_std = STANDARD.encode(secret.as_bytes());
        let b64_std_nopad = STANDARD_NO_PAD.encode(secret.as_bytes());
        let b64_url = URL_SAFE.encode(secret.as_bytes());
        let b64_url_nopad = URL_SAFE_NO_PAD.encode(secret.as_bytes());
        let hex_low = hex::encode(secret.as_bytes());
        let hex_up = hex::encode_upper(secret.as_bytes());
        let json_esc = json_escape_inner(secret).expect("json esc");
        let json_html_esc = json_html_safe_escape_inner(&json_esc);

        let payload = format!(
            "raw={raw} | u1={url_upper} | u2={url_lower} | \
             b1={b64_std} | b2={b64_std_nopad} | b3={b64_url} | b4={b64_url_nopad} | \
             h1={hex_low} | h2={hex_up} | j1={json_esc} | j2={json_html_esc} | keep=short"
        );
        // Short secrets (< 6 bytes) MUST NOT be masked to prevent clobbering ordinary text.
        let scrubbed = redactor.scrub_known_secrets(&payload, &[secret, "short", ""]);
        for variant in [
            raw.as_str(),
            url_upper.as_str(),
            url_lower.as_str(),
            b64_std.as_str(),
            b64_std_nopad.as_str(),
            b64_url.as_str(),
            b64_url_nopad.as_str(),
            hex_low.as_str(),
            hex_up.as_str(),
            json_esc.as_str(),
            json_html_esc.as_str(),
        ] {
            assert!(
                !scrubbed.contains(variant),
                "encoded secret variant `{variant}` leaked in `{scrubbed}`"
            );
        }
        assert!(scrubbed.contains("keep=short"));
        assert!(scrubbed.contains("[REDACTED]"));
        assert_eq!(redactor.scrub_known_secrets("", &[secret]), "");
    }
}
