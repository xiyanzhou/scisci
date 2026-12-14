//! Compact bidirectional ID interner mapping external identifiers to dense `u32` node IDs.
//!
//! Science of Science graphs commonly contain hundreds of millions of nodes (papers, authors,
//! institutions, venues, fields). Storing external IDs directly in edge lists wastes memory and
//! destroys CPU cache locality. [`IdInterner`] assigns each unique external ID a contiguous dense
//! [`NodeId`] (`u32`, 4 bytes/node, up to `u32::MAX - 1` = 4,294,967,294 unique nodes; `u32::MAX`
//! is reserved as [`INVALID_NODE_ID`]).
//!
//! # Fast Paths
//! 1. **Zero-hash direct lookup**: For dense numeric or single-prefix OpenAlex-style IDs
//!    (`0..direct_limit`), lookups and insertions index directly into a flat `Vec<NodeId>` with
//!    zero hashing and zero heap string allocations.
//! 2. **Zero-string-allocation numeric/prefixed map**: For sparse `u64` or OpenAlex-style
//!    prefix+digits IDs (`W2741809807`, `A1234`, `I42`, `S10`, `C9`, `T7`, `F5`), IDs are bit-packed
//!    into a single `u64` key inside an [`FxHashMap`] — avoiding `String` allocations entirely.
//! 3. **General UTF-8 string interner**: Arbitrary strings (DOIs, WOS UIDs, Semantic Scholar
//!    hashes, or leading-zero strings like `"00123"`) are stored contiguously in a packed
//!    byte arena and indexed via [`FxHashMap<Box<str>, NodeId>`] with zero-allocation `&str`
//!    lookups and 100% lossless roundtripping.

use std::fmt::{self, Write as _};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::error::{Result, ScisciError};

/// Compact dense internal node identifier (4 bytes/node, supporting up to ~4.29B nodes).
pub type NodeId = u32;

/// Sentinel value representing a missing or unmapped [`NodeId`].
pub const INVALID_NODE_ID: NodeId = u32::MAX;

/// Default upper bound for the zero-hash direct-indexed lookup array (262,144 entries = max 1 MiB).
///
/// The array grows lazily only up to the largest in-range ID actually inserted, so sparse
/// large-ID datasets (such as OpenAlex 10-digit IDs) incur zero direct-array memory overhead.
pub const DEFAULT_DIRECT_LIMIT: usize = 1 << 18;

const TAG_ARENA: u64 = 1u64 << 63;
const TAG_LARGE_U64: u64 = 1u64 << 62;
const MAX_INLINE_NUM: u64 = (1u64 << 56) - 1;
const PREFIX_SHIFT: u32 = 56;
const PREFIX_MASK: u64 = 0x1F;
const ARENA_OFFSET_SHIFT: u32 = 24;
const ARENA_LEN_MASK: u64 = (1u64 << 24) - 1;
const MAX_ARENA_STR_LEN: usize = ARENA_LEN_MASK as usize;
const MAX_ARENA_OFFSET: usize = ((1u64 << 39) - 1) as usize;
const UNSET_DIRECT_PREFIX: u8 = u8::MAX;

/// Borrowed view of a resolved external identifier stored inside [`IdInterner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalId<'a> {
    /// Plain unsigned 64-bit integer identifier (e.g., PubMed PMID, S2 CorpusId, synthetic ID).
    U64(u64),
    /// Single ASCII uppercase letter prefix + non-negative integer (e.g., OpenAlex `W2741809807`).
    Prefixed {
        /// ASCII uppercase prefix byte (`b'A'..=b'Z'`).
        prefix: u8,
        /// Unsigned numeric suffix.
        id: u64,
    },
    /// Arbitrary UTF-8 string identifier (e.g., DOI, WOS UID, Semantic Scholar hash).
    Str(&'a str),
}

impl fmt::Display for ExternalId<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::U64(v) => write!(f, "{v}"),
            Self::Prefixed { prefix, id } => write!(f, "{}{id}", char::from(prefix)),
            Self::Str(s) => f.write_str(s),
        }
    }
}

/// Strip an OpenAlex entity URL prefix (`https://openalex.org/` or `http://openalex.org/`)
/// if present, returning the short canonical ID (e.g. `"W2741809807"`).
#[inline]
pub fn strip_openalex_url(raw: &str) -> &str {
    raw.strip_prefix("https://openalex.org/")
        .or_else(|| raw.strip_prefix("http://openalex.org/"))
        .unwrap_or(raw)
}

/// Parse a canonical plain integer (`"12345"`) or OpenAlex-style prefixed ID (`"W2741809807"`).
///
/// Returns `Some((prefix_byte, numeric_id))` where `prefix_byte == 0` for plain integers and
/// `prefix_byte` is in `b'A'..=b'Z'` for prefixed IDs. Rejects leading zeros (except `"0"` or
/// `"W0"`) so strings like `"00123"` fall back to the string arena and roundtrip losslessly.
#[inline]
pub fn parse_prefixed_u64(s: &str) -> Option<(u8, u64)> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }

    let (prefix, digits) = if bytes[0].is_ascii_uppercase() {
        if bytes.len() < 2 {
            return None;
        }
        (bytes[0], &bytes[1..])
    } else {
        (0u8, bytes)
    };

    // Preserve leading zeros losslessly via the string arena.
    if digits.len() > 1 && digits[0] == b'0' {
        return None;
    }

    let mut acc: u64 = 0;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
    }

    // Prefixed inline representation supports 56-bit numeric suffixes (~7.2e16).
    if prefix != 0 && acc > MAX_INLINE_NUM {
        return None;
    }

    Some((prefix, acc))
}

#[inline]
fn encode_prefix(prefix: u8) -> Result<u8> {
    if prefix == 0 {
        Ok(0)
    } else if prefix.is_ascii_uppercase() {
        Ok(prefix - b'A' + 1)
    } else {
        Err(ScisciError::InvalidId(format!(
            "prefix byte must be 0 or ASCII uppercase 'A'..='Z', got {prefix:#x}"
        )))
    }
}

#[inline]
const fn pack_inline(prefix_code: u8, num: u64) -> u64 {
    ((prefix_code as u64) << PREFIX_SHIFT) | num
}

/// High-speed bidirectional interner mapping external IDs to dense [`NodeId`] (`u32`) values.
#[derive(Debug, Clone)]
pub struct IdInterner {
    /// Maximum numeric value eligible for zero-hash direct array indexing.
    direct_limit: usize,
    /// Latched `prefix_code` (`0` for plain `u64`, `1..=26` for `'A'..='Z'`, `u8::MAX` if unset).
    direct_prefix: u8,
    /// Zero-hash direct-indexed lookup table (`INVALID_NODE_ID` for absent entries).
    direct: Vec<NodeId>,
    /// Fast packed `(prefix_code << 56) | num` -> `NodeId` map for sparse/secondary numeric IDs.
    numeric_map: FxHashMap<u64, NodeId>,
    /// Overflow map for plain `u64` values exceeding 56 bits.
    large_u64_map: FxHashMap<u64, NodeId>,
    /// Backing storage for plain `u64` values exceeding 56 bits.
    large_u64s: Vec<u64>,
    /// General UTF-8 string map for non-numeric IDs (DOIs, WOS UIDs, DBLP keys, S2 hashes, etc.).
    string_map: FxHashMap<Box<str>, NodeId>,
    /// Contiguous UTF-8 byte arena for reverse lookup of general strings.
    string_arena: Vec<u8>,
    /// Compact 8-byte tagged reverse lookup table indexed by `NodeId`.
    reverse: Vec<u64>,
}

impl Default for IdInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl IdInterner {
    /// Create a new empty interner with [`DEFAULT_DIRECT_LIMIT`].
    pub fn new() -> Self {
        Self::with_capacity_and_direct_limit(0, DEFAULT_DIRECT_LIMIT)
    }

    /// Create a new interner pre-sizing its reverse table for `capacity` expected nodes.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_direct_limit(capacity, DEFAULT_DIRECT_LIMIT)
    }

    /// Create a new interner with a custom zero-hash direct-table limit.
    ///
    /// Pass `0` to disable direct-table indexing completely (always using `FxHashMap`).
    pub fn with_direct_limit(direct_limit: usize) -> Self {
        Self::with_capacity_and_direct_limit(0, direct_limit)
    }

    /// Create a new interner with both expected node capacity and direct-table limit.
    pub fn with_capacity_and_direct_limit(capacity: usize, direct_limit: usize) -> Self {
        Self {
            direct_limit,
            direct_prefix: UNSET_DIRECT_PREFIX,
            direct: Vec::new(),
            numeric_map: FxHashMap::default(),
            large_u64_map: FxHashMap::default(),
            large_u64s: Vec::new(),
            string_map: FxHashMap::default(),
            string_arena: Vec::new(),
            reverse: Vec::with_capacity(capacity),
        }
    }

    /// Number of unique interned identifiers.
    #[inline]
    pub fn len(&self) -> usize {
        self.reverse.len()
    }

    /// Returns `true` if no identifiers have been interned.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.reverse.is_empty()
    }

    /// Current length of the zero-hash direct lookup table (for diagnostics and testing).
    #[inline]
    pub fn direct_table_len(&self) -> usize {
        self.direct.len()
    }

    /// Number of general strings stored in the fallback string map.
    #[inline]
    pub fn string_table_len(&self) -> usize {
        self.string_map.len()
    }

    /// Reserve capacity for at least `additional` more nodes in the reverse table.
    pub fn reserve(&mut self, additional: usize) {
        self.reverse.reserve(additional);
    }

    /// Shrink internal buffers to fit current contents.
    pub fn shrink_to_fit(&mut self) {
        self.direct.shrink_to_fit();
        self.numeric_map.shrink_to_fit();
        self.large_u64_map.shrink_to_fit();
        self.large_u64s.shrink_to_fit();
        self.string_map.shrink_to_fit();
        self.string_arena.shrink_to_fit();
        self.reverse.shrink_to_fit();
    }

    #[inline]
    fn next_node_id(&self) -> Result<NodeId> {
        let len = self.reverse.len();
        if len >= INVALID_NODE_ID as usize {
            return Err(ScisciError::NodeIdOverflow {
                max: INVALID_NODE_ID,
            });
        }
        Ok(len as NodeId)
    }

    #[inline]
    fn try_intern_inline(&mut self, prefix_code: u8, num: u64) -> Result<NodeId> {
        let packed = pack_inline(prefix_code, num);

        if (num as usize) < self.direct_limit {
            if self.direct_prefix == UNSET_DIRECT_PREFIX {
                self.direct_prefix = prefix_code;
            }
            if self.direct_prefix == prefix_code {
                let idx = num as usize;
                if idx < self.direct.len() {
                    let existing = self.direct[idx];
                    if existing != INVALID_NODE_ID {
                        return Ok(existing);
                    }
                } else {
                    self.direct.resize(idx + 1, INVALID_NODE_ID);
                }
                let node = self.next_node_id()?;
                self.reverse.push(packed);
                self.direct[idx] = node;
                return Ok(node);
            }
        }

        if let Some(&node) = self.numeric_map.get(&packed) {
            return Ok(node);
        }

        let node = self.next_node_id()?;
        self.reverse.push(packed);
        self.numeric_map.insert(packed, node);
        Ok(node)
    }

    #[inline]
    fn get_inline(&self, prefix_code: u8, num: u64) -> Option<NodeId> {
        if prefix_code == self.direct_prefix && (num as usize) < self.direct_limit {
            let existing = *self.direct.get(num as usize)?;
            return (existing != INVALID_NODE_ID).then_some(existing);
        }
        let packed = pack_inline(prefix_code, num);
        self.numeric_map.get(&packed).copied()
    }

    fn try_intern_arena_str(&mut self, s: &str) -> Result<NodeId> {
        if let Some(&node) = self.string_map.get(s) {
            return Ok(node);
        }
        if s.len() > MAX_ARENA_STR_LEN {
            return Err(ScisciError::InvalidId(format!(
                "identifier length {} exceeds maximum supported length {}",
                s.len(),
                MAX_ARENA_STR_LEN
            )));
        }
        let offset = self.string_arena.len();
        if offset > MAX_ARENA_OFFSET {
            return Err(ScisciError::InvalidId(
                "string arena offset capacity exceeded".to_owned(),
            ));
        }

        let node = self.next_node_id()?;
        self.string_arena.extend_from_slice(s.as_bytes());
        let tag = TAG_ARENA | ((offset as u64) << ARENA_OFFSET_SHIFT) | (s.len() as u64);
        self.reverse.push(tag);
        self.string_map.insert(s.into(), node);
        Ok(node)
    }

    /// Intern a plain `u64` identifier, returning its dense [`NodeId`].
    pub fn try_intern_u64(&mut self, id: u64) -> Result<NodeId> {
        if id <= MAX_INLINE_NUM {
            return self.try_intern_inline(0, id);
        }

        if let Some(&node) = self.large_u64_map.get(&id) {
            return Ok(node);
        }

        let node = self.next_node_id()?;
        let large_idx = self.large_u64s.len() as u64;
        self.large_u64s.push(id);
        self.reverse.push(TAG_LARGE_U64 | large_idx);
        self.large_u64_map.insert(id, node);
        Ok(node)
    }

    /// Intern a plain `u64` identifier, panicking only if `u32::MAX` unique nodes are exceeded.
    #[inline]
    pub fn intern_u64(&mut self, id: u64) -> NodeId {
        self.try_intern_u64(id)
            .expect("node ID capacity exceeded u32::MAX")
    }

    /// Look up a plain `u64` identifier without inserting it.
    #[inline]
    pub fn get_u64(&self, id: u64) -> Option<NodeId> {
        if id <= MAX_INLINE_NUM {
            self.get_inline(0, id)
        } else {
            self.large_u64_map.get(&id).copied()
        }
    }

    /// Intern an ASCII uppercase prefix + `u64` identifier (e.g., `b'W', 2741809807`).
    ///
    /// Passing `prefix == 0` is equivalent to [`Self::try_intern_u64`].
    pub fn try_intern_prefixed(&mut self, prefix: u8, id: u64) -> Result<NodeId> {
        if prefix == 0 {
            return self.try_intern_u64(id);
        }
        let prefix_code = encode_prefix(prefix)?;
        if id <= MAX_INLINE_NUM {
            self.try_intern_inline(prefix_code, id)
        } else {
            let formatted = format!("{}{id}", char::from(prefix));
            self.try_intern_arena_str(&formatted)
        }
    }

    /// Intern a prefixed identifier, panicking on invalid prefix or `u32::MAX` overflow.
    #[inline]
    pub fn intern_prefixed(&mut self, prefix: u8, id: u64) -> NodeId {
        self.try_intern_prefixed(prefix, id)
            .expect("invalid prefix or node ID capacity exceeded")
    }

    /// Look up a prefixed identifier without inserting it.
    #[inline]
    pub fn get_prefixed(&self, prefix: u8, id: u64) -> Option<NodeId> {
        if prefix == 0 {
            return self.get_u64(id);
        }
        if !prefix.is_ascii_uppercase() {
            return None;
        }
        if id <= MAX_INLINE_NUM {
            self.get_inline(prefix - b'A' + 1, id)
        } else {
            let formatted = format!("{}{id}", char::from(prefix));
            self.string_map.get(formatted.as_str()).copied()
        }
    }

    /// Intern an arbitrary UTF-8 identifier, automatically using the zero-hash / numeric fast
    /// paths whenever `s` is a canonical decimal integer or OpenAlex-style prefix+digits ID.
    pub fn try_intern_str(&mut self, s: &str) -> Result<NodeId> {
        if let Some((prefix, num)) = parse_prefixed_u64(s) {
            return self.try_intern_prefixed(prefix, num);
        }
        self.try_intern_arena_str(s)
    }

    /// Intern a string identifier, panicking on overflow or unsupported string length (>16 MiB).
    #[inline]
    pub fn intern_str(&mut self, s: &str) -> NodeId {
        self.try_intern_str(s)
            .expect("failed to intern string identifier")
    }

    /// Look up a string identifier without inserting it or allocating on the heap.
    #[inline]
    pub fn get_str(&self, s: &str) -> Option<NodeId> {
        if let Some((prefix, num)) = parse_prefixed_u64(s) {
            return self.get_prefixed(prefix, num);
        }
        self.string_map.get(s).copied()
    }

    /// Intern an OpenAlex identifier, normalizing `https://openalex.org/W...` URLs to `W...`.
    #[inline]
    pub fn try_intern_openalex(&mut self, s: &str) -> Result<NodeId> {
        self.try_intern_str(strip_openalex_url(s))
    }

    /// Intern an OpenAlex identifier, normalizing OpenAlex URL prefixes to short IDs.
    #[inline]
    pub fn intern_openalex(&mut self, s: &str) -> NodeId {
        self.intern_str(strip_openalex_url(s))
    }

    /// Look up an OpenAlex identifier (accepting either full URL or short `W...` form).
    #[inline]
    pub fn get_openalex(&self, s: &str) -> Option<NodeId> {
        self.get_str(strip_openalex_url(s))
    }

    /// Batch-intern a slice of `u64` identifiers.
    pub fn intern_u64_slice(&mut self, ids: &[u64]) -> Vec<NodeId> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            out.push(self.intern_u64(id));
        }
        out
    }

    /// Batch-intern an iterator of string slices.
    pub fn intern_str_iter<'a, I>(&mut self, iter: I) -> Vec<NodeId>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut out = Vec::with_capacity(lower);
        for s in iter {
            out.push(self.intern_str(s));
        }
        out
    }

    /// Parallel read-only lookup of `u64` identifiers across CPU cores via Rayon.
    ///
    /// Missing identifiers map to [`INVALID_NODE_ID`].
    pub fn get_u64_slice_par(&self, ids: &[u64]) -> Vec<NodeId> {
        ids.par_iter()
            .map(|&id| self.get_u64(id).unwrap_or(INVALID_NODE_ID))
            .collect()
    }

    /// Parallel read-only lookup of string identifiers across CPU cores via Rayon.
    ///
    /// Missing identifiers map to [`INVALID_NODE_ID`].
    pub fn get_str_slice_par(&self, ids: &[&str]) -> Vec<NodeId> {
        ids.par_iter()
            .map(|s| self.get_str(s).unwrap_or(INVALID_NODE_ID))
            .collect()
    }

    /// Resolve a dense [`NodeId`] back to a zero-allocation [`ExternalId`] view.
    #[inline]
    pub fn resolve(&self, node: NodeId) -> Option<ExternalId<'_>> {
        let tag = *self.reverse.get(node as usize)?;
        if (tag & TAG_ARENA) != 0 {
            let offset = ((tag & !TAG_ARENA) >> ARENA_OFFSET_SHIFT) as usize;
            let len = (tag & ARENA_LEN_MASK) as usize;
            let slice = self.string_arena.get(offset..offset + len)?;
            return std::str::from_utf8(slice).ok().map(ExternalId::Str);
        }
        if (tag & TAG_LARGE_U64) != 0 {
            let idx = (tag & MAX_INLINE_NUM) as usize;
            return self.large_u64s.get(idx).copied().map(ExternalId::U64);
        }
        let prefix_code = ((tag >> PREFIX_SHIFT) & PREFIX_MASK) as u8;
        let id = tag & MAX_INLINE_NUM;
        if prefix_code == 0 {
            Some(ExternalId::U64(id))
        } else {
            Some(ExternalId::Prefixed {
                prefix: b'A' + (prefix_code - 1),
                id,
            })
        }
    }

    /// Resolve a dense [`NodeId`] to a plain `u64` if it was stored as an unprefixed integer.
    #[inline]
    pub fn resolve_u64(&self, node: NodeId) -> Option<u64> {
        match self.resolve(node)? {
            ExternalId::U64(v) => Some(v),
            ExternalId::Prefixed { .. } | ExternalId::Str(_) => None,
        }
    }

    /// Resolve a dense [`NodeId`] into an owned canonical `String`.
    pub fn resolve_to_string(&self, node: NodeId) -> Option<String> {
        let ext = self.resolve(node)?;
        Some(ext.to_string())
    }

    /// Append the canonical textual form of `node` into a reusable buffer without allocating.
    ///
    /// Returns `false` if `node` is out of bounds.
    pub fn write_resolved(&self, node: NodeId, buf: &mut String) -> bool {
        let Some(ext) = self.resolve(node) else {
            return false;
        };
        let _ = write!(buf, "{ext}");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_prefixed_handles_valid_and_edge_cases() {
        assert_eq!(parse_prefixed_u64("0"), Some((0, 0)));
        assert_eq!(parse_prefixed_u64("42"), Some((0, 42)));
        assert_eq!(parse_prefixed_u64("W0"), Some((b'W', 0)));
        assert_eq!(parse_prefixed_u64("W2741809807"), Some((b'W', 2741809807)));
        assert_eq!(parse_prefixed_u64("A123"), Some((b'A', 123)));
        assert_eq!(parse_prefixed_u64("Z999"), Some((b'Z', 999)));
        assert_eq!(
            parse_prefixed_u64("18446744073709551615"),
            Some((0, u64::MAX))
        );

        // Leading zeros must fall back to string arena for lossless roundtrip.
        assert_eq!(parse_prefixed_u64("00"), None);
        assert_eq!(parse_prefixed_u64("00123"), None);
        assert_eq!(parse_prefixed_u64("W00123"), None);

        // Non-canonical strings must fall back to string arena.
        assert_eq!(parse_prefixed_u64(""), None);
        assert_eq!(parse_prefixed_u64("W"), None);
        assert_eq!(parse_prefixed_u64("w123"), None);
        assert_eq!(parse_prefixed_u64("W123a"), None);
        assert_eq!(parse_prefixed_u64("10.1038/nature12373"), None);
        assert_eq!(parse_prefixed_u64("WOS:000123456700001"), None);
        assert_eq!(parse_prefixed_u64("https://openalex.org/W123"), None);
    }

    #[test]
    fn dense_u64_uses_zero_hash_direct_table() {
        let mut interner = IdInterner::with_direct_limit(1024);
        let n0 = interner.intern_u64(10);
        let n1 = interner.intern_u64(0);
        let n2 = interner.intern_u64(500);
        let n0_dup = interner.intern_u64(10);

        assert_eq!(n0, 0);
        assert_eq!(n1, 1);
        assert_eq!(n2, 2);
        assert_eq!(n0_dup, n0);
        assert_eq!(interner.len(), 3);
        assert_eq!(interner.direct_table_len(), 501);
        assert_eq!(interner.string_table_len(), 0);

        assert_eq!(interner.get_u64(10), Some(0));
        assert_eq!(interner.get_u64(0), Some(1));
        assert_eq!(interner.get_u64(500), Some(2));
        assert_eq!(interner.get_u64(42), None);
        assert_eq!(interner.get_u64(999), None);

        // String form of same plain integer maps to identical NodeId.
        assert_eq!(interner.get_str("500"), Some(2));
        assert_eq!(interner.intern_str("500"), 2);

        assert_eq!(interner.resolve(0), Some(ExternalId::U64(10)));
        assert_eq!(interner.resolve_u64(2), Some(500));
        assert_eq!(interner.resolve_to_string(1), Some("0".to_owned()));
        assert_eq!(interner.resolve(99), None);
    }

    #[test]
    fn openalex_prefixed_ids_avoid_string_allocations() {
        let mut interner = IdInterner::new();
        let w1 = interner.intern_str("W2741809807");
        let w2 = interner.intern_openalex("https://openalex.org/W2741809807");
        let w3 = interner.intern_openalex("http://openalex.org/W42");
        let a1 = interner.intern_str("A42");

        assert_eq!(w1, w2);
        assert_ne!(w1, w3);
        assert_ne!(w3, a1);
        assert_eq!(interner.string_table_len(), 0);
        // W42 latched direct table to prefix 'W', size 43; W2741809807 stayed in numeric_map.
        assert_eq!(interner.direct_table_len(), 43);

        assert_eq!(
            interner.get_openalex("https://openalex.org/W2741809807"),
            Some(w1)
        );
        assert_eq!(interner.get_str("W42"), Some(w3));
        assert_eq!(interner.get_str("A42"), Some(a1));
        assert_eq!(interner.get_str("I42"), None);

        assert_eq!(
            interner.resolve(w1),
            Some(ExternalId::Prefixed {
                prefix: b'W',
                id: 2741809807
            })
        );
        assert_eq!(
            interner.resolve_to_string(w1),
            Some("W2741809807".to_owned())
        );
        assert_eq!(interner.resolve_to_string(w3), Some("W42".to_owned()));
        assert_eq!(interner.resolve_to_string(a1), Some("A42".to_owned()));
        assert_eq!(interner.resolve_u64(w1), None);
    }

    #[test]
    fn sparse_large_ids_do_not_allocate_direct_table() {
        let mut interner = IdInterner::new();
        let ids = ["W2741809807", "W3123456789", "W1999999999"];
        let mapped = interner.intern_str_iter(ids);

        assert_eq!(mapped, vec![0, 1, 2]);
        assert_eq!(interner.direct_table_len(), 0);
        assert_eq!(interner.string_table_len(), 0);
    }

    #[test]
    fn large_u64_overflow_roundtrips_cleanly() {
        let mut interner = IdInterner::new();
        let huge = u64::MAX - 7;
        let n1 = interner.intern_u64(huge);
        let n2 = interner.intern_str(&huge.to_string());
        assert_eq!(n1, n2);
        assert_eq!(interner.get_u64(huge), Some(n1));
        assert_eq!(interner.resolve(n1), Some(ExternalId::U64(huge)));
        assert_eq!(interner.resolve_u64(n1), Some(huge));
        assert_eq!(interner.resolve_to_string(n1), Some(huge.to_string()));
    }

    #[test]
    fn arbitrary_strings_and_leading_zeros_roundtrip_losslessly() {
        let mut interner = IdInterner::new();
        let samples = [
            "10.1038/nature12373",
            "WOS:000284910200004",
            "journals/cacm/Knuth74",
            "00123",
            "123",
            "W00123",
            "W123",
            "649def34f8be52c8b66281af98ae884c09aef38b",
            "",
        ];

        let nodes: Vec<NodeId> = samples.iter().map(|s| interner.intern_str(s)).collect();
        // Every distinct sample must receive a distinct dense NodeId.
        assert_eq!(interner.len(), samples.len());
        for (idx, (&s, &node)) in samples.iter().zip(&nodes).enumerate() {
            assert_eq!(node, idx as NodeId);
            assert_eq!(interner.get_str(s), Some(node));
            assert_eq!(interner.resolve_to_string(node).as_deref(), Some(s));
        }

        // Reusable buffer formatting matches exact strings.
        let mut buf = String::new();
        for (&s, &node) in samples.iter().zip(&nodes) {
            buf.clear();
            assert!(interner.write_resolved(node, &mut buf));
            assert_eq!(buf, s);
        }
        assert!(!interner.write_resolved(INVALID_NODE_ID, &mut buf));
    }

    #[test]
    fn batch_u64_slice_and_zero_direct_limit() {
        let mut interner = IdInterner::with_direct_limit(0);
        let mapped = interner.intern_u64_slice(&[5, 10, 5, 20, 10]);
        assert_eq!(mapped, vec![0, 1, 0, 2, 1]);
        assert_eq!(interner.direct_table_len(), 0);
        assert_eq!(interner.len(), 3);
        interner.shrink_to_fit();
        assert_eq!(interner.get_u64(20), Some(2));
    }

    #[test]
    fn parallel_lookup_maps_present_and_missing_ids() {
        let mut interner = IdInterner::new();
        let a = interner.intern_u64(100);
        let b = interner.intern_u64(200);
        let w = interner.intern_str("W2741809807");

        assert_eq!(
            interner.get_u64_slice_par(&[100, 999, 200]),
            vec![a, INVALID_NODE_ID, b]
        );
        assert_eq!(
            interner.get_str_slice_par(&["W2741809807", "missing", "100"]),
            vec![w, INVALID_NODE_ID, a]
        );
    }

    #[test]
    fn invalid_prefix_returns_error() {
        let mut interner = IdInterner::new();
        let err = interner.try_intern_prefixed(b'w', 42).unwrap_err();
        assert!(matches!(err, ScisciError::InvalidId(_)));
        assert_eq!(interner.get_prefixed(b'w', 42), None);
    }
}
