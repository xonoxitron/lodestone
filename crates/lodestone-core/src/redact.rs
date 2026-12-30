//! Linear-time (`O(n)`) secret/PII redaction and CWE-150 ANSI terminal sanitization.

use std::sync::OnceLock;

use regex::{Captures, Regex};

struct CompiledRule {
    regex: Regex,
    replacement: &'static str,
}

fn auth_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?im)\b(proxy-authorization|authorization)\s*:\s*([^\r\n]+)").ok()
    })
    .as_ref()
}

fn sensitive_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?im)\b(x-api-key|x-goog-api-key|api-key|x-auth-token|x-amz-security-token|x-session-token|x-csrf-token|x-xsrf-token|private-token)\s*:\s*([^\r\n]+)",
        )
        .ok()
    })
    .as_ref()
}

fn cookie_header_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?im)\b(set-cookie|cookie)\s*:\s*([^\r\n]+)").ok())
        .as_ref()
}

fn is_exact_redacted_placeholder(tok: &str) -> bool {
    matches!(
        tok,
        "[REDACTED]" | "[REDACTED_COOKIE]" | "<REDACTED_HEADER>" | "<REDACTED>"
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

/// Splits a matched header value at the closing single quote `'` when the header itself is
/// embedded inside a single-quoted shell argument (e.g. `curl -H 'Authorization: ...' 'url'`),
/// preventing redaction from clobbering subsequent shell arguments while preserving full-line
/// scrubbing for raw HTTP headers.
fn split_single_quoted_tail<'a>(
    full_input: &str,
    match_start: usize,
    raw_val: &'a str,
) -> (&'a str, &'a str) {
    let inside_single_quote = match_start > 0 && full_input.as_bytes()[match_start - 1] == b'\'';
    if inside_single_quote {
        if let Some(q_idx) = raw_val.find('\'') {
            return (&raw_val[..q_idx], &raw_val[q_idx..]);
        }
    }
    (raw_val, "")
}

fn compiled_rules() -> &'static [CompiledRule] {
    static RULES: OnceLock<Vec<CompiledRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let specs: &[(&str, &'static str)] = &[
            // Full PEM / OpenSSH / PGP private key blocks (linear-time non-greedy match)
            (
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]+?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----",
                "[REDACTED_PRIVATE_KEY]",
            ),
            // Truncated/unclosed PEM or PGP private key header + armored lines only (never eats next-line secrets)
            (
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[^\r\n]*(?:\r?\n(?:[A-Za-z0-9+/=]{12,}|(?:Proc-Type|DEK-Info|Version|Comment|Hash):[^\r\n]*))*",
                "[REDACTED_PRIVATE_KEY]",
            ),
            // Credentials embedded in URIs (http/https/socks5/db/cache/mq/ws/ftp/ldap/ssh)
            (
                r"(?i)\b(https?|socks5h?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?|ftps?|ldaps?|wss?|sftp|ssh)://[^/\s:@]{1,128}:[^/\s@]{1,256}@",
                "$1://[REDACTED_CREDS]@",
            ),
            // JWTs (header.payload.signature, including unsigned trailing-dot tokens)
            (
                r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*\b",
                "[REDACTED_JWT]",
            ),
            // AWS Access Keys
            (
                r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b",
                "[REDACTED_AWS_KEY]",
            ),
            // GitHub / GitLab tokens
            (
                r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b|\bglpat-[A-Za-z0-9_-]{20,}\b",
                "[REDACTED_GIT_TOKEN]",
            ),
            // Stripe live/restricted keys
            (
                r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b",
                "[REDACTED_STRIPE_KEY]",
            ),
            // Slack tokens
            (
                r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b",
                "[REDACTED_SLACK_TOKEN]",
            ),
            // OpenAI / Anthropic / Groq / HF keys (including service-account & legacy sk- keys)
            (
                r"\bsk-(?:proj-|svcacct-|ant-api\d{2}-)?[A-Za-z0-9_-]{24,}\b|\bhf_[A-Za-z0-9]{24,}\b|\bgsk_[A-Za-z0-9]{24,}\b",
                "[REDACTED_AI_KEY]",
            ),
            // Google API keys
            (
                r"\bAIza[0-9A-Za-z_-]{35}\b",
                "[REDACTED_GCP_KEY]",
            ),
        ];

        specs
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

    /// Scrubs recognized live tokens, cookies, proxy/HTTP authorization headers (all schemes
    /// including `Digest`, `AWS4-HMAC-SHA256`, `Negotiate`, and schemeless tokens), API keys,
    /// DB/MQ URIs, JWTs, and PEM/PGP private keys from `input`, returning `(redacted, redaction_count)`.
    #[must_use]
    pub fn redact_str(&self, input: &str) -> (String, usize) {
        let mut current = input.to_owned();
        let mut total = 0_usize;

        // First scrub Authorization / Proxy-Authorization across ALL auth schemes & parameters.
        if let Some(auth_re) = auth_header_regex() {
            let mut auth_hits = 0_usize;
            let snapshot = current.clone();
            let replaced = auth_re
                .replace_all(&snapshot, |caps: &Captures<'_>| {
                    let full = caps.get(0);
                    let match_start = full.map_or(0, |m| m.start());
                    let hdr = caps.get(1).map_or("Authorization", |m| m.as_str());
                    let raw_rest = caps.get(2).map_or("", |m| m.as_str());
                    let (hdr_val, tail) =
                        split_single_quoted_tail(&snapshot, match_start, raw_rest);
                    let trimmed = hdr_val.trim();
                    if is_already_redacted_auth_value(trimmed) {
                        return full.map_or_else(String::new, |m| m.as_str().to_owned());
                    }
                    auth_hits += 1;
                    if let Some((first_tok, rest)) = trimmed.split_once(char::is_whitespace) {
                        if !rest.trim().is_empty() && is_known_auth_scheme(first_tok) {
                            return format!("{hdr}: {first_tok} [REDACTED]{tail}");
                        }
                    }
                    format!("{hdr}: [REDACTED]{tail}")
                })
                .into_owned();
            if auth_hits > 0 {
                total += auth_hits;
                current = replaced;
            }
        }

        // Scrub sensitive API/session/CSRF headers and Cookie/Set-Cookie while preserving
        // already-redacted `<REDACTED_HEADER>` placeholders and shell single-quoted recipes.
        for (re_opt, token) in [
            (sensitive_header_regex(), "[REDACTED]"),
            (cookie_header_regex(), "[REDACTED_COOKIE]"),
        ] {
            if let Some(hdr_re) = re_opt {
                let mut hits = 0_usize;
                let snapshot = current.clone();
                let replaced = hdr_re
                    .replace_all(&snapshot, |caps: &Captures<'_>| {
                        let full = caps.get(0);
                        let match_start = full.map_or(0, |m| m.start());
                        let hdr = caps.get(1).map_or("Header", |m| m.as_str());
                        let raw_rest = caps.get(2).map_or("", |m| m.as_str());
                        let (hdr_val, tail) =
                            split_single_quoted_tail(&snapshot, match_start, raw_rest);
                        if is_already_redacted_placeholder(hdr_val) {
                            return full.map_or_else(String::new, |m| m.as_str().to_owned());
                        }
                        hits += 1;
                        format!("{hdr}: {token}{tail}")
                    })
                    .into_owned();
                if hits > 0 {
                    total += hits;
                    current = replaced;
                }
            }
        }

        for rule in compiled_rules() {
            let matches = rule.regex.find_iter(&current).count();
            if matches > 0 {
                total += matches;
                current = rule
                    .regex
                    .replace_all(&current, rule.replacement)
                    .into_owned();
            }
        }
        (current, total)
    }

    /// Convenience helper returning only the redacted string.
    #[must_use]
    pub fn scrub(&self, input: &str) -> String {
        self.redact_str(input).0
    }
}

/// Sanitizes arbitrary untrusted text for terminal output (CWE-150):
/// strips 7-bit CSI/OSC/DCS ANSI escape sequences, C0/C1 control characters (preserving
/// `\n` and `\t`), and Unicode bidirectional override characters (including `U+061C`).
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
                // OSC / DCS / PM / APC: ESC (]|P|^|_) ... BEL or ESC \
                Some(']') | Some('P') | Some('^') | Some('_') => {
                    chars.next();
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        if c == '\x07' || (prev_esc && c == '\\') {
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
        let sample = "Proxy-Authorization: Basic bG9kZXN0b25lOnNlY3JldA==\n\
                      http://lodestone:supersecret@127.0.0.1:45555\n\
                      AKIAIOSFODNN7EXAMPLE\n\
                      eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc1234567890\n\
                      Cookie: session=abcdef123456\n";
        let (scrubbed, count) = redactor.redact_str(sample);
        assert!(count >= 5);
        assert!(!scrubbed.contains("bG9kZXN0b25lOnNlY3JldA=="));
        assert!(!scrubbed.contains("supersecret"));
        assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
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
    fn cwe150_strips_ansi_and_bidi() {
        let dirty = "\x1b[31mRED\x1b[0m \x1b]0;evil-title\x07 safe\u{202E}\u{061C}rtl\n\tok\r";
        let clean = sanitize_ansi_cwe150(dirty);
        assert_eq!(clean, "RED  safertl\n\tok");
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
}
