//! Brokerless Jump Consistent Hashing for horizontal pod-fleet sharding.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

#[derive(Debug, Clone, Copy, Deserialize)]
struct RawShardConfig {
    index: u32,
    total: u32,
}

/// Configuration for a shard within a brokerless multi-pod LODESTONE fleet.
///
/// Deserialization validates `total >= 1 && index < total` fail-closed via
/// `#[serde(try_from = "RawShardConfig")]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawShardConfig")]
pub struct ShardConfig {
    /// Zero-based index of this pod shard (`0 <= index < total`).
    pub index: u32,
    /// Total number of shards in the fleet (`total >= 1`).
    pub total: u32,
}

impl TryFrom<RawShardConfig> for ShardConfig {
    type Error = CoreError;

    fn try_from(raw: RawShardConfig) -> Result<Self, Self::Error> {
        Self::new(raw.index, raw.total)
    }
}

impl Default for ShardConfig {
    fn default() -> Self {
        Self { index: 0, total: 1 }
    }
}

impl ShardConfig {
    /// Validates and constructs a [`ShardConfig`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidShardConfig`] if `total == 0` or `index >= total`.
    pub fn new(index: u32, total: u32) -> Result<Self, CoreError> {
        if total == 0 || index >= total {
            return Err(CoreError::InvalidShardConfig { index, total });
        }
        Ok(Self { index, total })
    }

    /// Returns `true` iff this shard configuration satisfies `total >= 1 && index < total`.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.total >= 1 && self.index < self.total
    }

    /// Returns `true` iff this shard is valid and owns `(program_id, canonical_apex)`.
    ///
    /// Fails closed (`false`) if `total == 0` or `index >= total`.
    #[must_use]
    pub fn owns_asset(self, program_id: &str, canonical_apex: &str) -> bool {
        if !self.is_valid() {
            return false;
        }
        if self.total == 1 {
            return true;
        }
        let key = shard_key_for_asset(program_id, canonical_apex);
        jump_consistent_hash(key, self.total) == self.index
    }
}

/// Zero-allocation deterministic BLAKE3-derived 64-bit shard key for `(program_id, canonical_apex)`.
#[must_use]
pub fn shard_key_for_asset(program_id: &str, canonical_apex: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(program_id.as_bytes());
    hasher.update(&[0x00]);
    hasher.update(canonical_apex.as_bytes());
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Lamping & Veach (2014) Jump Consistent Hash: maps `key` to `0..num_buckets`
/// in `O(ln(num_buckets))` time with `1/N` key movement when resizing.
#[must_use]
pub fn jump_consistent_hash(mut key: u64, num_buckets: u32) -> u32 {
    if num_buckets <= 1 {
        return 0;
    }
    let mut b: i64 = -1;
    let mut j: i64 = 0;
    let n = i64::from(num_buckets);
    while j < n {
        b = j;
        key = key.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(1);
        let denom = ((key >> 33) + 1) as f64;
        j = (((b + 1) as f64) * ((1_u64 << 31) as f64 / denom)) as i64;
    }
    b.clamp(0, n - 1) as u32
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn shard_config_validation_deserialization_and_fail_closed_owns_asset() {
        assert!(ShardConfig::new(0, 0).is_err());
        assert!(ShardConfig::new(2, 2).is_err());
        assert!(ShardConfig::new(5, 1).is_err());

        // Deserialization rejects invalid shard bounds fail-closed.
        assert!(serde_json::from_str::<ShardConfig>(r#"{"index":0,"total":0}"#).is_err());
        assert!(serde_json::from_str::<ShardConfig>(r#"{"index":2,"total":2}"#).is_err());
        assert!(serde_json::from_str::<ShardConfig>(r#"{"index":5,"total":1}"#).is_err());
        let ok: ShardConfig =
            serde_json::from_str(r#"{"index":1,"total":3}"#).expect("valid shard");
        assert!(ok.is_valid());

        // Struct literals bypassing `new()` fail closed in `owns_asset`.
        assert!(!(ShardConfig { index: 0, total: 0 }).owns_asset("h1:acme", "a.example.com"));
        assert!(!(ShardConfig { index: 5, total: 1 }).owns_asset("h1:acme", "a.example.com"));
        assert!(!(ShardConfig { index: 5, total: 3 }).owns_asset("h1:acme", "a.example.com"));
        assert!((ShardConfig { index: 0, total: 1 }).owns_asset("h1:acme", "a.example.com"));

        // `shard_key_for_asset` is collision-separated by NUL byte.
        assert_ne!(
            shard_key_for_asset("ab", "c"),
            shard_key_for_asset("a", "bc")
        );
    }

    #[test]
    fn shard_config_validation_and_partition() {
        let s0 = ShardConfig::new(0, 3).expect("s0");
        let s1 = ShardConfig::new(1, 3).expect("s1");
        let s2 = ShardConfig::new(2, 3).expect("s2");

        let mut counts = [0_u32; 3];
        for i in 0..3000 {
            let apex = format!("sub{i}.example.com");
            let owners = [
                s0.owns_asset("h1:acme", &apex),
                s1.owns_asset("h1:acme", &apex),
                s2.owns_asset("h1:acme", &apex),
            ];
            // Every asset has strictly one owner.
            assert_eq!(owners.iter().filter(|&&o| o).count(), 1);
            for (idx, &o) in owners.iter().enumerate() {
                if o {
                    counts[idx] += 1;
                }
            }
        }
        // Roughly uniform distribution (~1000 each within +-12%).
        for c in counts {
            assert!((880..=1120).contains(&c), "skewed shard count: {c}");
        }
    }

    #[test]
    fn jump_hash_minimal_movement_on_resize() {
        let total = 10_000_u64;
        let mut moved = 0_u64;
        for k in 0..total {
            let b4 = jump_consistent_hash(k, 4);
            let b5 = jump_consistent_hash(k, 5);
            if b4 != b5 {
                assert_eq!(b5, 4);
                moved += 1;
            }
        }
        // Theoretical movement is 1/5 = 20% (~2000).
        assert!((1800..=2200).contains(&moved), "moved={moved}");
    }

    proptest! {
        #[test]
        fn jump_hash_in_bounds(key in any::<u64>(), buckets in 1_u32..1024_u32) {
            let h = jump_consistent_hash(key, buckets);
            prop_assert!(h < buckets);
        }
    }
}
