//! RFC 8785 JSON Canonicalization Scheme (JCS), dual BLAKE3 + SHA-256 hashing,
//! RFC 6962 odd-node promotion Merkle v2 trees, and pure-Rust RFC 3339 UTC timestamp math
//! (zero `chrono`, zero unsafe code).

use std::cmp::Ordering;
use std::fmt::{self, Write as _};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant, Serializer,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::error::CoreError;

/// Domain-separation prefix for LODESTONE RFC 6962 Merkle v2 root finalization.
pub const MERKLE_V2_DOMAIN_PREFIX: &[u8] = b"lodestone.merkle.root/v2\0";

/// Unified cryptographic domain-separation prefix for signed CRDT sync-delta bundles
/// (`lodestone-store` & `lodestone-evidence`).
pub const SYNC_DELTA_SIG_DOMAIN: &[u8] = b"lodestone.sync-delta.sig/v1\0";

/// UTF-8 domain-separation tag embedded inside JCS-signed sync-delta payloads.
pub const SYNC_DELTA_SIG_DOMAIN_STR: &str = "lodestone.sync-delta.sig/v1";

/// Canonical schema identifier for signed CRDT sync-delta bundles.
pub const SYNC_BUNDLE_SCHEMA: &str = "lodestone.sync-delta/v1";

/// Hard maximum JSON container nesting depth permitted during RFC 8785 JCS serialization.
pub const MAX_JCS_DEPTH: usize = 128;

/// Domain-separation prefix for canonical cross-crate finding deduplication keys.
const FINDING_KEY_DOMAIN: &[u8] = b"lodestone.finding_key/v1\0";

/// Computes the hex-encoded BLAKE3-256 digest of `data`.
#[must_use]
pub fn blake3_hex(data: &[u8]) -> String {
    blake3::hash(data).to_hex().to_string()
}

/// Computes the raw 32-byte BLAKE3-256 digest of `data`.
#[must_use]
pub fn blake3_bytes(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Computes a compact 8-byte big-endian `u64` prefix of the BLAKE3 digest of `data`.
///
/// Used for Jump Consistent Hashing keys and compressed Chaos `seen_hashes_zblob` sets.
#[must_use]
pub fn blake3_prefix_u64(data: &[u8]) -> u64 {
    let bytes = blake3_bytes(data);
    u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Computes the lowercase hex-encoded SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    hex::encode(sha256_bytes(data))
}

/// Computes the raw 32-byte SHA-256 digest of `data`.
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Computes the canonical cross-crate `finding_key`:
/// `BLAKE3("lodestone.finding_key/v1\0" || program_id || "\0" || url_no_query || "\0" || rule_id || "\0" || matcher_name)`.
#[must_use]
pub fn canonical_finding_key(
    program_id: &str,
    canonical_url_no_query: &str,
    rule_id: &str,
    matcher_name: &str,
) -> String {
    let norm_program = program_id.trim().to_ascii_lowercase();
    let norm_url = canonical_url_no_query.trim();
    let norm_rule = rule_id.trim().to_ascii_lowercase();
    let norm_matcher = matcher_name.trim().to_ascii_lowercase();

    let mut hasher = blake3::Hasher::new();
    hasher.update(FINDING_KEY_DOMAIN);
    hasher.update(norm_program.as_bytes());
    hasher.update(&[0]);
    hasher.update(norm_url.as_bytes());
    hasher.update(&[0]);
    hasher.update(norm_rule.as_bytes());
    hasher.update(&[0]);
    hasher.update(norm_matcher.as_bytes());
    hasher.finalize().to_hex().to_string()
}

/// Computes a deterministic 24-hex OAM attack-surface `node_id` shared across crates.
#[must_use]
pub fn deterministic_graph_node_id(program_id: &str, kind: &str, canonical_key: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(program_id.trim().to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(kind.trim().to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(canonical_key.trim().to_ascii_lowercase().as_bytes());
    let hex_full = hasher.finalize().to_hex();
    hex_full.as_str()[..24].to_owned()
}

/// Serializes any [`Serialize`] value into canonical RFC 8785 JCS UTF-8 bytes.
///
/// Uses a direct [`serde::Serializer`] (`JcsSerializer`) so non-finite floats (`NaN`, `±Inf`)
/// are rejected fail-closed instead of silently turning into JSON `null`, and enforces
/// [`MAX_JCS_DEPTH`].
///
/// # Errors
/// Returns [`CoreError::Jcs`] if serialization fails, exceeds [`MAX_JCS_DEPTH`], or encounters
/// a non-finite float (`NaN`/`±Inf`).
pub fn to_jcs_bytes<T: Serialize + ?Sized>(value: &T) -> Result<Vec<u8>, CoreError> {
    let s = to_jcs_string(value)?;
    Ok(s.into_bytes())
}

/// Serializes any [`Serialize`] value into a canonical RFC 8785 JCS string.
///
/// Uses a direct [`serde::Serializer`] (`JcsSerializer`) rejecting non-finite floats (`NaN`,
/// `±Inf`) and enforcing [`MAX_JCS_DEPTH`].
///
/// # Errors
/// Returns [`CoreError::Jcs`] if serialization fails, exceeds [`MAX_JCS_DEPTH`], or encounters
/// a non-finite float (`NaN`/`±Inf`).
pub fn to_jcs_string<T: Serialize + ?Sized>(value: &T) -> Result<String, CoreError> {
    let mut out = String::with_capacity(128);
    let mut ryu_buf = ryu_js::Buffer::new();
    let serializer = JcsSerializer {
        out: &mut out,
        ryu_buf: &mut ryu_buf,
        depth: 0,
    };
    value
        .serialize(serializer)
        .map_err(|e| CoreError::Jcs(e.0))?;
    Ok(out)
}

/// Canonicalizes an arbitrary [`serde_json::Value`] according to RFC 8785 JCS.
///
/// - Object keys are sorted by UTF-16 code units (RFC 8785 §3.2.3), with a zero-allocation
///   fast-path when all keys lie in `U+0000..=U+D7FF` (UTF-8 bytes `< 0xEE`).
/// - Numbers are formatted with ECMAScript `Number.prototype.toString()` via a hoisted `ryu-js` buffer.
/// - Strings use slice-chunked minimal RFC 8785 §3.2.2.2 escaping.
/// - Container nesting is strictly capped at [`MAX_JCS_DEPTH`].
///
/// # Errors
/// Returns [`CoreError::Jcs`] if a float is non-finite or nesting exceeds [`MAX_JCS_DEPTH`].
pub fn canonicalize_json_value(value: &Value) -> Result<String, CoreError> {
    let mut out = String::with_capacity(128);
    let mut ryu_buf = ryu_js::Buffer::new();
    write_jcs_value(value, &mut out, &mut ryu_buf, 0)?;
    Ok(out)
}

/// Returns `true` iff `s` contains any UTF-8 byte `>= 0xEE`, which is the exact threshold where
/// UTF-8 lexicographical order can diverge from UTF-16 code-unit order (`U+E000..=U+FFFF` vs
/// surrogate-encoded `U+10000..=U+10FFFF`).
#[inline]
fn has_utf16_reorder_bytes(s: &str) -> bool {
    s.bytes().any(|b| b >= 0xEE)
}

#[inline]
fn cmp_utf16_code_units(a: &str, b: &str) -> Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

/// Slice-chunked RFC 8785 §3.2.2.2 minimal JSON string escaper.
fn write_jcs_string(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => None,
            _ => continue,
        };
        if start < i {
            out.push_str(&s[start..i]);
        }
        if let Some(rep) = esc {
            out.push_str(rep);
        } else {
            out.push_str("\\u00");
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}

fn write_jcs_value(
    value: &Value,
    out: &mut String,
    ryu_buf: &mut ryu_js::Buffer,
    depth: usize,
) -> Result<(), CoreError> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(u) = num.as_u64() {
                let _ = write!(out, "{u}");
            } else if let Some(f) = num.as_f64() {
                if !f.is_finite() {
                    return Err(CoreError::Jcs(format!("non-finite float in JCS: {f}")));
                }
                if f == 0.0 {
                    out.push('0');
                } else {
                    out.push_str(ryu_buf.format(f));
                }
            } else {
                return Err(CoreError::Jcs(format!("unsupported JSON number: {num}")));
            }
        }
        Value::String(s) => write_jcs_string(s, out),
        Value::Array(items) => {
            let next_depth = depth + 1;
            if next_depth > MAX_JCS_DEPTH {
                return Err(CoreError::Jcs(format!(
                    "JCS nesting depth exceeded maximum ({MAX_JCS_DEPTH})"
                )));
            }
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_jcs_value(item, out, ryu_buf, next_depth)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let next_depth = depth + 1;
            if next_depth > MAX_JCS_DEPTH {
                return Err(CoreError::Jcs(format!(
                    "JCS nesting depth exceeded maximum ({MAX_JCS_DEPTH})"
                )));
            }
            out.push('{');
            let needs_utf16 = map.keys().any(|k| has_utf16_reorder_bytes(k));
            if !needs_utf16 {
                // `serde_json::Map` is backed by a `BTreeMap` sorted in UTF-8 order, which is
                // identical to UTF-16 code-unit order whenever all key bytes are `< 0xEE`.
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_jcs_string(k, out);
                    out.push(':');
                    write_jcs_value(v, out, ryu_buf, next_depth)?;
                }
            } else {
                let mut entries: Vec<(&str, &Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_by(|(a, _), (b, _)| cmp_utf16_code_units(a, b));
                for (idx, (k, v)) in entries.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_jcs_string(k, out);
                    out.push(':');
                    write_jcs_value(v, out, ryu_buf, next_depth)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

// ============================================================================
// Direct RFC 8785 `serde::Serializer` (`JcsSerializer`)
// ============================================================================

#[derive(Debug)]
struct JcsSerError(String);

impl fmt::Display for JcsSerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JcsSerError {}

impl ser::Error for JcsSerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct JcsSerializer<'a> {
    out: &'a mut String,
    ryu_buf: &'a mut ryu_js::Buffer,
    depth: usize,
}

impl<'a> JcsSerializer<'a> {
    fn check_next_depth(&self, increment: usize) -> Result<usize, JcsSerError> {
        let next = self.depth.saturating_add(increment);
        if next > MAX_JCS_DEPTH {
            return Err(JcsSerError(format!(
                "JCS nesting depth exceeded maximum ({MAX_JCS_DEPTH})"
            )));
        }
        Ok(next)
    }
}

impl<'a> Serializer for JcsSerializer<'a> {
    type Ok = ();
    type Error = JcsSerError;

    type SerializeSeq = JcsSeqSerializer<'a>;
    type SerializeTuple = JcsSeqSerializer<'a>;
    type SerializeTupleStruct = JcsSeqSerializer<'a>;
    type SerializeTupleVariant = JcsTupleVariantSerializer<'a>;
    type SerializeMap = JcsObjectSerializer<'a>;
    type SerializeStruct = JcsObjectSerializer<'a>;
    type SerializeStructVariant = JcsStructVariantSerializer<'a>;

    fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
        self.out.push_str(if v { "true" } else { "false" });
        Ok(())
    }

    fn serialize_i8(self, v: i8) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i16(self, v: i16) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i32(self, v: i32) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i64(self, v: i64) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_i128(self, v: i128) -> Result<(), Self::Error> {
        let Ok(v64) = i64::try_from(v) else {
            return Err(JcsSerError(format!(
                "i128 value {v} outside RFC 8785 / JSON idempotent i64 range ({}..={})",
                i64::MIN,
                i64::MAX
            )));
        };
        let _ = write!(self.out, "{v64}");
        Ok(())
    }

    fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u16(self, v: u16) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
        let _ = write!(self.out, "{v}");
        Ok(())
    }

    fn serialize_u128(self, v: u128) -> Result<(), Self::Error> {
        let Ok(v64) = u64::try_from(v) else {
            return Err(JcsSerError(format!(
                "u128 value {v} outside RFC 8785 / JSON idempotent u64 range (0..={})",
                u64::MAX
            )));
        };
        let _ = write!(self.out, "{v64}");
        Ok(())
    }

    fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
        if !v.is_finite() {
            return Err(JcsSerError(format!("non-finite f32 in JCS: {v}")));
        }
        self.serialize_f64(f64::from(v))
    }

    fn serialize_f64(self, v: f64) -> Result<(), Self::Error> {
        if !v.is_finite() {
            return Err(JcsSerError(format!("non-finite f64 in JCS: {v}")));
        }
        if v == 0.0 {
            self.out.push('0');
        } else {
            self.out.push_str(self.ryu_buf.format(v));
        }
        Ok(())
    }

    fn serialize_char(self, v: char) -> Result<(), Self::Error> {
        let mut buf = [0_u8; 4];
        write_jcs_string(v.encode_utf8(&mut buf), self.out);
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
        write_jcs_string(v, self.out);
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<(), Self::Error> {
        let _ = self.check_next_depth(1)?;
        self.out.push('[');
        for (idx, &b) in v.iter().enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            let _ = write!(self.out, "{b}");
        }
        self.out.push(']');
        Ok(())
    }

    fn serialize_none(self) -> Result<(), Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        self.out.push_str("null");
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<(), Self::Error> {
        write_jcs_string(variant, self.out);
        Ok(())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let next_depth = self.check_next_depth(1)?;
        self.out.push('{');
        write_jcs_string(variant, self.out);
        self.out.push(':');
        value.serialize(JcsSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: next_depth,
        })?;
        self.out.push('}');
        Ok(())
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        let next_depth = self.check_next_depth(1)?;
        self.out.push('[');
        Ok(JcsSeqSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: next_depth,
            first: true,
        })
    }

    fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.serialize_seq(Some(len))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        let next_depth = self.check_next_depth(2)?;
        self.out.push('{');
        write_jcs_string(variant, self.out);
        self.out.push_str(":[");
        Ok(JcsTupleVariantSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: next_depth,
            first: true,
        })
    }

    fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        let next_depth = self.check_next_depth(1)?;
        Ok(JcsObjectSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: next_depth,
            pending_key: None,
            entries: Vec::with_capacity(len.unwrap_or(0).min(64)),
            needs_utf16: false,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.serialize_map(Some(len))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        let next_depth = self.check_next_depth(2)?;
        self.out.push('{');
        write_jcs_string(variant, self.out);
        self.out.push(':');
        Ok(JcsStructVariantSerializer {
            inner: JcsObjectSerializer {
                out: self.out,
                ryu_buf: self.ryu_buf,
                depth: next_depth,
                pending_key: None,
                entries: Vec::with_capacity(len.min(64)),
                needs_utf16: false,
            },
        })
    }
}

struct JcsSeqSerializer<'a> {
    out: &'a mut String,
    ryu_buf: &'a mut ryu_js::Buffer,
    depth: usize,
    first: bool,
}

impl SerializeSeq for JcsSeqSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        if !self.first {
            self.out.push(',');
        }
        self.first = false;
        value.serialize(JcsSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: self.depth,
        })
    }

    fn end(self) -> Result<(), Self::Error> {
        self.out.push(']');
        Ok(())
    }
}

impl SerializeTuple for JcsSeqSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<(), Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for JcsSeqSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<(), Self::Error> {
        SerializeSeq::end(self)
    }
}

struct JcsTupleVariantSerializer<'a> {
    out: &'a mut String,
    ryu_buf: &'a mut ryu_js::Buffer,
    depth: usize,
    first: bool,
}

impl SerializeTupleVariant for JcsTupleVariantSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        if !self.first {
            self.out.push(',');
        }
        self.first = false;
        value.serialize(JcsSerializer {
            out: self.out,
            ryu_buf: self.ryu_buf,
            depth: self.depth,
        })
    }

    fn end(self) -> Result<(), Self::Error> {
        self.out.push_str("]}");
        Ok(())
    }
}

struct JcsObjectSerializer<'a> {
    out: &'a mut String,
    ryu_buf: &'a mut ryu_js::Buffer,
    depth: usize,
    pending_key: Option<String>,
    entries: Vec<(String, String)>,
    needs_utf16: bool,
}

impl JcsObjectSerializer<'_> {
    fn finish_object(&mut self) -> Result<(), JcsSerError> {
        let mut entries = std::mem::take(&mut self.entries);
        if entries.len() > 1 {
            if self.needs_utf16 {
                entries.sort_by(|(a, _), (b, _)| cmp_utf16_code_units(a, b));
            } else {
                entries.sort_by(|(a, _), (b, _)| a.as_bytes().cmp(b.as_bytes()));
            }
            for pair in entries.windows(2) {
                if pair[0].0 == pair[1].0 {
                    return Err(JcsSerError(format!(
                        "duplicate JSON object key `{}` in RFC 8785 JCS",
                        pair[0].0
                    )));
                }
            }
        }
        self.out.push('{');
        for (idx, (k, v)) in entries.into_iter().enumerate() {
            if idx > 0 {
                self.out.push(',');
            }
            write_jcs_string(&k, self.out);
            self.out.push(':');
            self.out.push_str(&v);
        }
        self.out.push('}');
        Ok(())
    }
}

impl SerializeMap for JcsObjectSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
        let key_str = key.serialize(JcsKeySerializer)?;
        if has_utf16_reorder_bytes(&key_str) {
            self.needs_utf16 = true;
        }
        self.pending_key = Some(key_str);
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Self::Error> {
        let key = self
            .pending_key
            .take()
            .ok_or_else(|| JcsSerError("serialize_value called before serialize_key".into()))?;
        let mut val_out = String::new();
        value.serialize(JcsSerializer {
            out: &mut val_out,
            ryu_buf: self.ryu_buf,
            depth: self.depth,
        })?;
        self.entries.push((key, val_out));
        Ok(())
    }

    fn end(mut self) -> Result<(), Self::Error> {
        self.finish_object()
    }
}

impl SerializeStruct for JcsObjectSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        if has_utf16_reorder_bytes(key) {
            self.needs_utf16 = true;
        }
        let mut val_out = String::new();
        value.serialize(JcsSerializer {
            out: &mut val_out,
            ryu_buf: self.ryu_buf,
            depth: self.depth,
        })?;
        self.entries.push((key.to_owned(), val_out));
        Ok(())
    }

    fn end(mut self) -> Result<(), Self::Error> {
        self.finish_object()
    }
}

struct JcsStructVariantSerializer<'a> {
    inner: JcsObjectSerializer<'a>,
}

impl SerializeStructVariant for JcsStructVariantSerializer<'_> {
    type Ok = ();
    type Error = JcsSerError;

    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeStruct::serialize_field(&mut self.inner, key, value)
    }

    fn end(mut self) -> Result<(), Self::Error> {
        self.inner.finish_object()?;
        self.inner.out.push('}');
        Ok(())
    }
}

struct JcsKeySerializer;

impl Serializer for JcsKeySerializer {
    type Ok = String;
    type Error = JcsSerError;

    type SerializeSeq = ser::Impossible<String, JcsSerError>;
    type SerializeTuple = ser::Impossible<String, JcsSerError>;
    type SerializeTupleStruct = ser::Impossible<String, JcsSerError>;
    type SerializeTupleVariant = ser::Impossible<String, JcsSerError>;
    type SerializeMap = ser::Impossible<String, JcsSerError>;
    type SerializeStruct = ser::Impossible<String, JcsSerError>;
    type SerializeStructVariant = ser::Impossible<String, JcsSerError>;

    fn serialize_bool(self, v: bool) -> Result<String, Self::Error> {
        Ok(if v { "true" } else { "false" }.to_owned())
    }

    fn serialize_i8(self, v: i8) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i16(self, v: i16) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i32(self, v: i32) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i64(self, v: i64) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_i128(self, v: i128) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u8(self, v: u8) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u16(self, v: u16) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u32(self, v: u32) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u64(self, v: u64) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_u128(self, v: u128) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_f32(self, _v: f32) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_f64(self, _v: f64) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_char(self, v: char) -> Result<String, Self::Error> {
        Ok(v.to_string())
    }

    fn serialize_str(self, v: &str) -> Result<String, Self::Error> {
        Ok(v.to_owned())
    }

    fn serialize_bytes(self, _v: &[u8]) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_none(self) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<String, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<String, Self::Error> {
        Ok(variant.to_owned())
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<String, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<String, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(JcsSerError("JSON object key must be a string".into()))
    }
}

/// Computes an RFC 6962 odd-node promotion Merkle v2 root in BLAKE3 using single-buffer
/// in-place level compaction.
///
/// - Each leaf is hashed as `BLAKE3(0x00 || leaf_bytes)`.
/// - Each internal node is hashed as `BLAKE3(0x01 || left || right)`.
/// - Unpaired trailing nodes are promoted unchanged to the next level (never duplicated).
/// - Finalization binds leaf count: `BLAKE3("lodestone.merkle.root/v2\0" || count_be_u64 || tree_root)`.
#[must_use]
pub fn merkle_root_v2_blake3<T: AsRef<[u8]>>(leaves: &[T]) -> [u8; 32] {
    let tree_root = if leaves.is_empty() {
        [0_u8; 32]
    } else {
        let mut level: Vec<[u8; 32]> = leaves
            .iter()
            .map(|leaf| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(&[0x00]);
                hasher.update(leaf.as_ref());
                *hasher.finalize().as_bytes()
            })
            .collect();
        let mut len = level.len();
        while len > 1 {
            let mut write = 0;
            let mut i = 0;
            while i < len {
                if i + 1 < len {
                    let mut hasher = blake3::Hasher::new();
                    hasher.update(&[0x01]);
                    hasher.update(&level[i]);
                    hasher.update(&level[i + 1]);
                    level[write] = *hasher.finalize().as_bytes();
                } else {
                    level[write] = level[i];
                }
                write += 1;
                i += 2;
            }
            len = write;
        }
        level[0]
    };

    let mut fin = blake3::Hasher::new();
    fin.update(MERKLE_V2_DOMAIN_PREFIX);
    fin.update(&(leaves.len() as u64).to_be_bytes());
    fin.update(&tree_root);
    *fin.finalize().as_bytes()
}

/// Computes an RFC 6962 odd-node promotion Merkle v2 root in SHA-256 using single-buffer
/// in-place level compaction.
///
/// Mirrors [`merkle_root_v2_blake3`] using FIPS 180-4 SHA-256.
#[must_use]
pub fn merkle_root_v2_sha256<T: AsRef<[u8]>>(leaves: &[T]) -> [u8; 32] {
    let tree_root = if leaves.is_empty() {
        [0_u8; 32]
    } else {
        let mut level: Vec<[u8; 32]> = leaves
            .iter()
            .map(|leaf| {
                let mut hasher = Sha256::new();
                hasher.update([0x00]);
                hasher.update(leaf.as_ref());
                let digest = hasher.finalize();
                let mut out = [0_u8; 32];
                out.copy_from_slice(&digest);
                out
            })
            .collect();
        let mut len = level.len();
        while len > 1 {
            let mut write = 0;
            let mut i = 0;
            while i < len {
                if i + 1 < len {
                    let mut hasher = Sha256::new();
                    hasher.update([0x01]);
                    hasher.update(level[i]);
                    hasher.update(level[i + 1]);
                    let digest = hasher.finalize();
                    let mut out = [0_u8; 32];
                    out.copy_from_slice(&digest);
                    level[write] = out;
                } else {
                    level[write] = level[i];
                }
                write += 1;
                i += 2;
            }
            len = write;
        }
        level[0]
    };

    let mut fin = Sha256::new();
    fin.update(MERKLE_V2_DOMAIN_PREFIX);
    fin.update((leaves.len() as u64).to_be_bytes());
    fin.update(tree_root);
    let digest = fin.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Returns the current UNIX timestamp in whole UTC seconds.
#[must_use]
pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Pure-Rust civil date to UNIX days algorithm (Howard Hinnant).
const fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Pure-Rust UNIX days to civil `(year, month, day)` algorithm (Howard Hinnant).
const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn parse_ascii_digits(bytes: &[u8]) -> Result<u32, CoreError> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(CoreError::InvalidTimestamp("expected ASCII digits".into()));
    }
    let mut acc = 0_u32;
    for &b in bytes {
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add(u32::from(b - b'0')))
            .ok_or_else(|| CoreError::InvalidTimestamp("integer overflow".into()))?;
    }
    Ok(acc)
}

/// Parses an RFC 3339 timestamp (including fractional nanoseconds and `Z`/`+HH:MM`/`-HH:MM`)
/// into signed UNIX nanoseconds since `1970-01-01T00:00:00Z`.
///
/// # Errors
/// Returns [`CoreError::InvalidTimestamp`] on syntax or calendar range errors.
pub fn parse_rfc3339_to_unix_nanos(input: &str) -> Result<i128, CoreError> {
    let s = input.trim();
    let b = s.as_bytes();
    if b.len() < 20 {
        return Err(CoreError::InvalidTimestamp(format!(
            "too short for RFC 3339: `{s}`"
        )));
    }
    if b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't' | b' ')
        || b[13] != b':'
        || b[16] != b':'
    {
        return Err(CoreError::InvalidTimestamp(format!(
            "malformed RFC 3339 separators: `{s}`"
        )));
    }

    let year = i64::from(parse_ascii_digits(&b[0..4])?);
    let month = parse_ascii_digits(&b[5..7])?;
    let day = parse_ascii_digits(&b[8..10])?;
    let hour = parse_ascii_digits(&b[11..13])?;
    let minute = parse_ascii_digits(&b[14..16])?;
    let second = parse_ascii_digits(&b[17..19])?;

    if !(1..=12).contains(&month) {
        return Err(CoreError::InvalidTimestamp(format!(
            "invalid month {month} in `{s}`"
        )));
    }
    let dim = days_in_month(year, month);
    if day == 0 || day > dim {
        return Err(CoreError::InvalidTimestamp(format!(
            "invalid day {day} for {year:04}-{month:02} in `{s}`"
        )));
    }
    if hour > 23 || minute > 59 || second > 60 {
        return Err(CoreError::InvalidTimestamp(format!(
            "invalid time {hour:02}:{minute:02}:{second:02} in `{s}`"
        )));
    }

    let mut idx = 19;
    let mut nanos: i128 = 0;
    if idx < b.len() && b[idx] == b'.' {
        idx += 1;
        let frac_start = idx;
        while idx < b.len() && b[idx].is_ascii_digit() {
            idx += 1;
        }
        let frac_len = idx - frac_start;
        if frac_len == 0 {
            return Err(CoreError::InvalidTimestamp(format!(
                "empty fractional seconds in `{s}`"
            )));
        }
        let mut scale: i128 = 100_000_000;
        for &digit in &b[frac_start..idx] {
            if scale > 0 {
                nanos += i128::from(digit - b'0') * scale;
                scale /= 10;
            }
        }
    }

    let tz_offset_secs: i64 = if idx < b.len() && matches!(b[idx], b'Z' | b'z') {
        idx += 1;
        0
    } else if idx + 6 <= b.len() && matches!(b[idx], b'+' | b'-') && b[idx + 3] == b':' {
        let sign = if b[idx] == b'+' { 1_i64 } else { -1_i64 };
        let tz_h = parse_ascii_digits(&b[idx + 1..idx + 3])?;
        let tz_m = parse_ascii_digits(&b[idx + 4..idx + 6])?;
        if tz_h > 23 || tz_m > 59 {
            return Err(CoreError::InvalidTimestamp(format!(
                "invalid timezone offset in `{s}`"
            )));
        }
        idx += 6;
        sign * (i64::from(tz_h) * 3600 + i64::from(tz_m) * 60)
    } else {
        return Err(CoreError::InvalidTimestamp(format!(
            "missing or invalid timezone suffix in `{s}`"
        )));
    };

    if idx != b.len() {
        return Err(CoreError::InvalidTimestamp(format!(
            "trailing bytes in `{s}`"
        )));
    }

    // Clamp leap second 60 to 59 for POSIX UNIX epoch conversion.
    let clamped_sec = second.min(59);
    let days = days_from_civil(year, month, day);
    let total_secs = days
        .checked_mul(86_400)
        .and_then(|v| v.checked_add(i64::from(hour) * 3600))
        .and_then(|v| v.checked_add(i64::from(minute) * 60))
        .and_then(|v| v.checked_add(i64::from(clamped_sec)))
        .and_then(|v| v.checked_sub(tz_offset_secs))
        .ok_or_else(|| CoreError::InvalidTimestamp(format!("epoch overflow for `{s}`")))?;

    Ok(i128::from(total_secs) * 1_000_000_000 + nanos)
}

/// Parses an RFC 3339 timestamp into whole UNIX seconds since `1970-01-01T00:00:00Z`.
///
/// # Errors
/// Returns [`CoreError::InvalidTimestamp`] on syntax or calendar errors.
pub fn parse_rfc3339_to_unix_secs(input: &str) -> Result<i64, CoreError> {
    let nanos = parse_rfc3339_to_unix_nanos(input)?;
    Ok(nanos.div_euclid(1_000_000_000) as i64)
}

/// Formats a UNIX timestamp (seconds) into canonical RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn format_unix_rfc3339(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;
    use serde::Serialize;

    use super::*;

    #[derive(Serialize)]
    struct FloatEnvelope {
        f64_val: f64,
        f32_val: f32,
        neg_zero: f64,
    }

    #[test]
    fn jcs_sorts_keys_and_normalizes_zero() {
        let v = serde_json::json!({
            "b": -0.0,
            "a": 1.0,
            "c": [true, false, null, "hi\n\"\\\u{0001}\u{0008}\u{000c}\r\t"]
        });
        let canon = canonicalize_json_value(&v).expect("jcs");
        assert_eq!(
            canon,
            r#"{"a":1,"b":0,"c":[true,false,null,"hi\n\"\\\u0001\b\f\r\t"]}"#
        );

        let env = FloatEnvelope {
            f64_val: 1.0,
            f32_val: -0.0,
            neg_zero: -0.0,
        };
        let bytes = to_jcs_bytes(&env).expect("bytes");
        assert_eq!(
            String::from_utf8(bytes).expect("utf8"),
            r#"{"f32_val":0,"f64_val":1,"neg_zero":0}"#
        );
    }

    #[test]
    fn jcs_rejects_nan_and_infinities_fail_closed() {
        assert!(to_jcs_string(&f64::NAN).is_err());
        assert!(to_jcs_string(&f64::INFINITY).is_err());
        assert!(to_jcs_string(&f64::NEG_INFINITY).is_err());
        assert!(to_jcs_string(&f32::NAN).is_err());
        assert!(to_jcs_string(&f32::INFINITY).is_err());
        assert!(to_jcs_string(&f32::NEG_INFINITY).is_err());

        let bad_struct = FloatEnvelope {
            f64_val: f64::NAN,
            f32_val: 1.0,
            neg_zero: 0.0,
        };
        assert!(to_jcs_bytes(&bad_struct).is_err());
    }

    #[test]
    fn jcs_enforces_max_depth_limit() {
        let mut deep = Value::Null;
        for _ in 0..=MAX_JCS_DEPTH {
            deep = Value::Array(vec![deep]);
        }
        assert!(canonicalize_json_value(&deep).is_err());
        assert!(to_jcs_string(&deep).is_err());

        let mut ok_deep = Value::Null;
        for _ in 0..MAX_JCS_DEPTH {
            ok_deep = Value::Array(vec![ok_deep]);
        }
        assert!(canonicalize_json_value(&ok_deep).is_ok());
        assert!(to_jcs_string(&ok_deep).is_ok());
    }

    #[test]
    fn jcs_utf16_key_ordering() {
        // RFC 8785 §3.2.3: U+10000 (UTF-16 surrogate pair 0xD800 0xDC00) sorts BEFORE U+E000
        // (0xE000) in UTF-16 code units, even though U+E000 < U+10000 in UTF-8;
        // U+FB33 (0xFB33) sorts AFTER U+E000.
        let v = serde_json::json!({
            "\u{FB33}": 1,
            "\u{10000}": 2,
            "\u{E000}": 3
        });
        let canon = canonicalize_json_value(&v).expect("jcs");
        let idx_surrogate = canon.find('\u{10000}').expect("surrogate");
        let idx_e000 = canon.find('\u{E000}').expect("e000");
        let idx_fb33 = canon.find('\u{FB33}').expect("fb33");
        assert!(idx_surrogate < idx_e000);
        assert!(idx_e000 < idx_fb33);

        let mut map = BTreeMap::new();
        map.insert("\u{FB33}", 1_u32);
        map.insert("\u{10000}", 2_u32);
        map.insert("\u{E000}", 3_u32);
        let direct = to_jcs_string(&map).expect("direct jcs");
        assert_eq!(direct, canon);
    }

    #[test]
    fn hash_and_canonical_key_helpers_are_deterministic() {
        let b3 = blake3_bytes(b"lodestone");
        assert_eq!(hex::encode(b3), blake3_hex(b"lodestone"));
        let s256 = sha256_bytes(b"lodestone");
        assert_eq!(hex::encode(s256), sha256_hex(b"lodestone"));
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let k1 = canonical_finding_key("H1:Acme", "https://api.acme.test/v1", "R1", "M1");
        let k2 = canonical_finding_key("h1:acme", "https://api.acme.test/v1", "r1", "m1");
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);

        let n1 = deterministic_graph_node_id("H1:Acme", "FQDN", "API.ACME.TEST");
        let n2 = deterministic_graph_node_id("h1:acme", "fqdn", "api.acme.test");
        assert_eq!(n1, n2);
        assert_eq!(n1.len(), 24);
    }

    #[test]
    fn rfc3339_nanos_offsets_leap_and_error_cases() {
        let nanos = parse_rfc3339_to_unix_nanos("2026-12-30T00:10:03.545555558Z").expect("parse");
        let secs = parse_rfc3339_to_unix_secs("2026-12-30T00:10:03.545555558Z").expect("secs");
        assert_eq!(nanos % 1_000_000_000, 545_555_558);
        assert_eq!(format_unix_rfc3339(secs), "2026-12-30T00:10:03Z");

        let plus_two = parse_rfc3339_to_unix_secs("2026-12-30T02:10:03+02:00").expect("offset");
        assert_eq!(plus_two, secs);
        let minus_five =
            parse_rfc3339_to_unix_secs("2026-12-29T19:10:03-05:00").expect("neg offset");
        assert_eq!(minus_five, secs);

        // Leap day and leap second clamp.
        assert!(parse_rfc3339_to_unix_secs("2026-02-29T00:00:00Z").is_err());
        assert!(parse_rfc3339_to_unix_secs("2024-02-29T00:00:00Z").is_ok());
        assert_eq!(
            parse_rfc3339_to_unix_secs("2024-06-30T23:59:60Z").expect("leap sec"),
            parse_rfc3339_to_unix_secs("2024-06-30T23:59:59Z").expect("59 sec")
        );

        // Malformed / truncated / out-of-range inputs rejected.
        for bad in [
            "",
            "2026-01-01",
            "2026/01/01T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "2026-01-00T00:00:00Z",
            "2026-01-01T24:00:00Z",
            "2026-01-01T00:60:00Z",
            "2026-01-01T00:00:61Z",
            "2026-01-01T00:00:00.Z",
            "2026-01-01T00:00:00+24:00",
            "2026-01-01T00:00:00Zextra",
            "2026-01-01T00:00:00",
        ] {
            assert!(
                parse_rfc3339_to_unix_secs(bad).is_err(),
                "expected error for `{bad}`"
            );
        }
    }

    #[test]
    fn merkle_v2_handles_empty_single_power_of_two_and_odd_promotion() {
        let empty_b3 = merkle_root_v2_blake3::<&[u8]>(&[]);
        let single_b3 = merkle_root_v2_blake3(&[b""]);
        assert_ne!(empty_b3, single_b3);

        let r3 = merkle_root_v2_blake3(&[b"a", b"b", b"c"]);
        let r4_dup = merkle_root_v2_blake3(&[b"a", b"b", b"c", b"c"]);
        assert_ne!(r3, r4_dup);

        let s0 = merkle_root_v2_sha256::<&[u8]>(&[]);
        let s1 = merkle_root_v2_sha256(&[b""]);
        assert_ne!(s0, s1);

        let s3 = merkle_root_v2_sha256(&[b"a", b"b", b"c"]);
        let s4_dup = merkle_root_v2_sha256(&[b"a", b"b", b"c", b"c"]);
        assert_ne!(s3, s4_dup);

        // Domain separation: 0x00 leaf vs 0x01 internal node prevents second-preimage collision.
        let mut h_a = blake3::Hasher::new();
        h_a.update(&[0x00]);
        h_a.update(b"a");
        let leaf_a = *h_a.finalize().as_bytes();
        let mut h_b = blake3::Hasher::new();
        h_b.update(&[0x00]);
        h_b.update(b"b");
        let leaf_b = *h_b.finalize().as_bytes();
        let mut forged_leaf = Vec::with_capacity(64);
        forged_leaf.extend_from_slice(&leaf_a);
        forged_leaf.extend_from_slice(&leaf_b);
        assert_ne!(
            merkle_root_v2_blake3(&[b"a".as_slice(), b"b".as_slice()]),
            merkle_root_v2_blake3(&[forged_leaf.as_slice()])
        );
    }

    proptest! {
        #[test]
        fn unix_rfc3339_roundtrip(ts in 0_i64..4_102_444_800_i64) {
            let formatted = format_unix_rfc3339(ts);
            let parsed = parse_rfc3339_to_unix_secs(&formatted).expect("roundtrip");
            prop_assert_eq!(parsed, ts);
        }
    }

    struct RawBytes<'a>(&'a [u8]);
    impl Serialize for RawBytes<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_bytes(self.0)
        }
    }

    struct CustomDupKeyMap;
    impl Serialize for CustomDupKeyMap {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(2))?;
            m.serialize_entry("dup", &1_u8)?;
            m.serialize_entry("dup", &2_u8)?;
            m.end()
        }
    }

    struct CustomValueBeforeKeyMap;
    impl Serialize for CustomValueBeforeKeyMap {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(1))?;
            m.serialize_value(&1_u8)?;
            m.end()
        }
    }

    struct SingleEntryMap<K: Serialize>(K);
    impl<K: Serialize> Serialize for SingleEntryMap<K> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let mut m = serializer.serialize_map(Some(1))?;
            m.serialize_entry(&self.0, &1_u8)?;
            m.end()
        }
    }

    #[derive(Serialize)]
    struct UnitS;
    #[derive(Serialize)]
    struct NewtypeS(i16);
    #[derive(Serialize)]
    struct TupleS(i8, u8);
    #[derive(Serialize)]
    struct FlatInner {
        a: u8,
    }
    #[derive(Serialize)]
    struct FlatOuter {
        a: u8,
        #[serde(flatten)]
        inner: FlatInner,
    }
    #[derive(Serialize)]
    enum AllVariants {
        Unit,
        Newtype(u16),
        Tuple(i32, u32),
        Struct { z: u8, a: i64 },
    }
    #[derive(Serialize)]
    struct FailingSer;
    struct ErrOnSerialize;
    impl Serialize for ErrOnSerialize {
        fn serialize<S: Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
            Err(ser::Error::custom("intentional_custom_err"))
        }
    }

    #[test]
    fn jcs_rejects_large_128_bit_integers_and_duplicate_keys() {
        let max_ok_u = u128::from(u64::MAX);
        let max_ok_i = i128::from(i64::MAX);
        let min_ok_i = i128::from(i64::MIN);
        let s_u = to_jcs_string(&max_ok_u).expect("u64::MAX as u128 ok");
        let s_i = to_jcs_string(&max_ok_i).expect("i64::MAX as i128 ok");
        let s_min = to_jcs_string(&min_ok_i).expect("i64::MIN as i128 ok");
        assert_eq!(s_u, u64::MAX.to_string());
        assert_eq!(s_i, i64::MAX.to_string());
        assert_eq!(s_min, i64::MIN.to_string());

        // Strict idempotence with `canonicalize_json_value(serde_json::from_str(...))`.
        for s in [&s_u, &s_i, &s_min] {
            let parsed: Value = serde_json::from_str(s).expect("json");
            assert_eq!(canonicalize_json_value(&parsed).expect("jcs"), *s);
        }

        // `#320 #18`: Anything outside `0..=u64::MAX` / `i64::MIN..=i64::MAX` fails closed.
        assert!(to_jcs_string(&(u128::from(u64::MAX) + 1)).is_err());
        assert!(to_jcs_string(&100_000_000_000_000_000_001_u128).is_err());
        assert!(to_jcs_string(&u128::MAX).is_err());
        assert!(to_jcs_string(&(i128::from(i64::MAX) + 1)).is_err());
        assert!(to_jcs_string(&(i128::from(i64::MIN) - 1)).is_err());
        assert!(to_jcs_string(&-100_000_000_000_000_000_001_i128).is_err());
        assert!(to_jcs_string(&i128::MIN).is_err());

        // Duplicate keys rejected on both maps and flattened structs.
        assert!(to_jcs_string(&CustomDupKeyMap).is_err());
        let flat = FlatOuter {
            a: 1,
            inner: FlatInner { a: 2 },
        };
        assert!(to_jcs_string(&flat).is_err());
        assert!(to_jcs_string(&CustomValueBeforeKeyMap).is_err());
    }

    #[test]
    fn jcs_covers_bytes_variants_tuples_primitives_map_keys_and_errors() {
        let _ = FailingSer;
        assert_eq!(
            to_jcs_string(&RawBytes(&[1, 2, 255])).expect("bytes"),
            "[1,2,255]"
        );
        assert_eq!(to_jcs_string(&'é').expect("char"), "\"é\"");
        assert_eq!(to_jcs_string(&()).expect("unit"), "null");
        assert_eq!(to_jcs_string(&UnitS).expect("unit struct"), "null");
        assert_eq!(to_jcs_string(&NewtypeS(-7)).expect("newtype struct"), "-7");
        assert_eq!(
            to_jcs_string(&TupleS(-1, 2)).expect("tuple struct"),
            "[-1,2]"
        );
        assert_eq!(
            to_jcs_string(&(true, false, Option::<u8>::None, Some(9_u64))).expect("tuple"),
            "[true,false,null,9]"
        );
        assert_eq!(
            to_jcs_string(&AllVariants::Unit).expect("unit var"),
            "\"Unit\""
        );
        assert_eq!(
            to_jcs_string(&AllVariants::Newtype(42)).expect("newtype var"),
            "{\"Newtype\":42}"
        );
        assert_eq!(
            to_jcs_string(&AllVariants::Tuple(-3, 4)).expect("tuple var"),
            "{\"Tuple\":[-3,4]}"
        );
        assert_eq!(
            to_jcs_string(&AllVariants::Struct { z: 1, a: -9 }).expect("struct var"),
            "{\"Struct\":{\"a\":-9,\"z\":1}}"
        );

        // Error formatting via `ser::Error::custom`.
        let err = to_jcs_string(&ErrOnSerialize).expect_err("custom err");
        assert!(err.to_string().contains("intentional_custom_err"));
        let jerr = JcsSerError("sample".into());
        assert_eq!(format!("{jerr}"), "sample");

        // All accepted JcsKeySerializer map key types.
        assert_eq!(
            to_jcs_string(&SingleEntryMap(true)).expect("bool key"),
            "{\"true\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(false)).expect("bool key"),
            "{\"false\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(-1_i8)).expect("i8 key"),
            "{\"-1\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(-2_i16)).expect("i16 key"),
            "{\"-2\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(-3_i32)).expect("i32 key"),
            "{\"-3\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(-4_i64)).expect("i64 key"),
            "{\"-4\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(-5_i128)).expect("i128 key"),
            "{\"-5\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(1_u8)).expect("u8 key"),
            "{\"1\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(2_u16)).expect("u16 key"),
            "{\"2\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(3_u32)).expect("u32 key"),
            "{\"3\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(4_u64)).expect("u64 key"),
            "{\"4\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(5_u128)).expect("u128 key"),
            "{\"5\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap('k')).expect("char key"),
            "{\"k\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(Some("ok"))).expect("some key"),
            "{\"ok\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(AllVariants::Unit)).expect("enum unit key"),
            "{\"Unit\":1}"
        );
        assert_eq!(
            to_jcs_string(&SingleEntryMap(NewtypeS(11))).expect("newtype key"),
            "{\"11\":1}"
        );

        // All rejected JcsKeySerializer map key types.
        assert!(to_jcs_string(&SingleEntryMap(1.5_f32)).is_err());
        assert!(to_jcs_string(&SingleEntryMap(1.5_f64)).is_err());
        assert!(to_jcs_string(&SingleEntryMap(RawBytes(b"k"))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(Option::<String>::None)).is_err());
        assert!(to_jcs_string(&SingleEntryMap(())).is_err());
        assert!(to_jcs_string(&SingleEntryMap(UnitS)).is_err());
        assert!(to_jcs_string(&SingleEntryMap(AllVariants::Newtype(1))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(vec![1_u8])).is_err());
        assert!(to_jcs_string(&SingleEntryMap((1_u8, 2_u8))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(TupleS(1, 2))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(AllVariants::Tuple(1, 2))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(BTreeMap::from([("x", 1_u8)]))).is_err());
        assert!(to_jcs_string(&SingleEntryMap(FlatInner { a: 1 })).is_err());
        assert!(to_jcs_string(&SingleEntryMap(AllVariants::Struct { z: 1, a: 2 })).is_err());

        // Object depth limit in canonicalize_json_value + large integer/float Value handling.
        let mut deep_obj = Value::Null;
        for _ in 0..=MAX_JCS_DEPTH {
            let mut m = serde_json::Map::new();
            m.insert("k".into(), deep_obj);
            deep_obj = Value::Object(m);
        }
        assert!(canonicalize_json_value(&deep_obj).is_err());
        assert!(canonicalize_json_value(&serde_json::json!(1e25_f64)).is_ok());

        // Utility helpers: now_unix_secs, blake3_prefix_u64, negative timestamps & days_in_month.
        assert!(now_unix_secs() > 0);
        assert_ne!(blake3_prefix_u64(b"a"), blake3_prefix_u64(b"b"));
        assert_eq!(format_unix_rfc3339(-86_400), "1969-12-31T00:00:00Z");
        assert!(parse_rfc3339_to_unix_secs("1969-12-31T00:00:00Z").is_ok());
        assert!(parse_rfc3339_to_unix_secs("2026-04-31T00:00:00Z").is_err());
        assert!(parse_rfc3339_to_unix_secs("2026-01-01T00:00:00+00:60").is_err());
        assert!(parse_rfc3339_to_unix_secs("2026-ab-01T00:00:00Z").is_err());
    }
}
