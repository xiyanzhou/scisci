//! Deterministic zero-dependency PRNGs: SplitMix64 and Xoshiro256++ (Blackman & Vigna 2018)
//! with unbiased Lemire range sampling and Fisher-Yates (full and partial) shuffles.

/// Unbiased random integer in `0..bound` via Lemire's `u128` rejection sampling.
#[inline]
fn lemire_range(next_u64: &mut impl FnMut() -> u64, bound: usize) -> usize {
    debug_assert!(bound > 0);
    let b = bound as u64;
    let threshold = b.wrapping_neg() % b;
    loop {
        let x = next_u64();
        let prod = u128::from(x) * u128::from(b);
        if (prod as u64) >= threshold {
            return (prod >> 64) as usize;
        }
    }
}

/// Fast deterministic SplitMix64 PRNG (used for seeding Xoshiro256++ and lightweight shuffles).
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Unbiased random integer in `0..bound` via Lemire's rejection sampling.
    #[inline]
    pub(crate) fn gen_range_usize(&mut self, bound: usize) -> usize {
        lemire_range(&mut || self.next_u64(), bound)
    }

    /// Unbiased in-place Fisher-Yates shuffle.
    #[inline]
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Deterministic 256-bit Xoshiro256++ PRNG (Blackman & Vigna 2018) seeded via [`SplitMix64`].
#[derive(Debug, Clone)]
pub(crate) struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    #[inline]
    pub(crate) fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        // Ensure state is never all zeros.
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    /// Derive an independent deterministic stream per `(base_seed, citing_year, sample_idx)`.
    #[inline]
    pub(crate) fn from_stream(base_seed: u64, citing_year: i16, sample_idx: u32) -> Self {
        let mixed = base_seed
            ^ (u64::from(citing_year as u16).wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ (u64::from(sample_idx).wrapping_mul(0x94d0_49bb_1331_11eb));
        Self::seed_from_u64(mixed)
    }

    /// Derive an independent deterministic stream per `(base_seed, venue_id)`.
    #[inline]
    pub(crate) fn from_venue(base_seed: u64, venue_id: u32) -> Self {
        let mixed = base_seed
            ^ u64::from(venue_id).wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ 0x94d0_49bb_1331_11eb;
        Self::seed_from_u64(mixed)
    }

    /// Derive an independent deterministic stream per `(base_seed, paper_idx)`.
    #[inline]
    pub(crate) fn from_paper_seed(base_seed: u64, paper_idx: u64) -> Self {
        let mixed = base_seed ^ paper_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::seed_from_u64(mixed)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Unbiased random integer in `0..bound` via Lemire's rejection sampling.
    #[inline]
    pub(crate) fn gen_range_usize(&mut self, bound: usize) -> usize {
        lemire_range(&mut || self.next_u64(), bound)
    }

    /// Unbiased in-place Fisher-Yates shuffle.
    #[inline]
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Partial Fisher-Yates shuffle placing `k` uniformly sampled elements into `slice[..k]`.
    #[inline]
    pub(crate) fn partial_shuffle<T>(&mut self, slice: &mut [T], k: usize) {
        let n = slice.len();
        for i in 0..k.min(n) {
            let j = i + self.gen_range_usize(n - i);
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_determinism_range_bounds_and_shuffles() {
        let mut a = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut b = Xoshiro256PlusPlus::seed_from_u64(42);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }

        // Range bounds and approximate uniformity across 7 buckets.
        let mut counts = [0usize; 7];
        for _ in 0..7_000 {
            let v = a.gen_range_usize(7);
            assert!(v < 7);
            counts[v] += 1;
        }
        for c in counts {
            assert!((850..=1150).contains(&c), "unexpected bucket count {c}");
        }

        // Full and partial shuffles preserve multiset invariants.
        let mut arr: Vec<u32> = (0..20).collect();
        let mut sm = SplitMix64::new(99);
        sm.shuffle(&mut arr);
        assert_ne!(arr, (0..20).collect::<Vec<_>>());
        arr.sort_unstable();
        assert_eq!(arr, (0..20).collect::<Vec<_>>());

        let mut arr2: Vec<u32> = (0..30).collect();
        let mut xo = Xoshiro256PlusPlus::from_paper_seed(7, 3);
        xo.partial_shuffle(&mut arr2, 5);
        arr2.sort_unstable();
        assert_eq!(arr2, (0..30).collect::<Vec<_>>());
    }

    #[test]
    fn rng_derived_streams_are_distinct() {
        let mut s1 = Xoshiro256PlusPlus::from_stream(42, 2020, 0);
        let mut s2 = Xoshiro256PlusPlus::from_stream(42, 2020, 1);
        let mut s3 = Xoshiro256PlusPlus::from_stream(42, 2021, 0);
        assert_ne!(s1.next_u64(), s2.next_u64());
        assert_ne!(s1.next_u64(), s3.next_u64());

        let mut v1 = Xoshiro256PlusPlus::from_venue(42, 0);
        let mut v2 = Xoshiro256PlusPlus::from_venue(42, 1);
        assert_ne!(v1.next_u64(), v2.next_u64());
    }
}
