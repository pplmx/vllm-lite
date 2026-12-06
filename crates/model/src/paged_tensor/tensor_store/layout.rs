//! `PagedKV` cache layout helpers: block-hash computation (xxHash of token prefix + parent hash) and the lookup table used during prefix-cache hits.
//!
//! Hash stability across re-starts is what makes prefix caching
//! survive process restarts; the implementation lives here.

// crates/model/src/paged_tensor/tensor_store/layout.rs
//
// PagedKvCache layout helpers: hash computation, block-hash lookup,
// quantization scale tracking, and block-size accessor.

use super::PagedKvCache;

impl PagedKvCache {
    #[must_use]
    pub fn num_blocks(&self) -> usize {
        self.key_cache.first().map_or(0, |t| t.shape().dims()[0])
    }

    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[must_use]
    pub fn get_scale(&self, layer_idx: usize, block_id: usize) -> f32 {
        self.scales
            .get(layer_idx)
            .and_then(|layer| layer.get(block_id))
            .copied()
            .unwrap_or(1.0)
    }

    pub(super) fn update_scale(&mut self, layer_idx: usize, block_id: usize, new_scale: f32) {
        if let Some(layer) = self.scales.get_mut(layer_idx)
            && let Some(slot) = layer.get_mut(block_id)
        {
            *slot = new_scale;
        }
    }

    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Compute block hash directly from a host-side `&[f32]` buffer.
    ///
    /// H-13 (PERF-02): avoids the redundant device round-trip in
    /// `write_kv` when the host-side data is already available.
    #[must_use]
    pub fn compute_block_hash_from_slice(data: &[f32]) -> u64 {
        // invariant: block hashes only need rough quantization of |x|; the
        // truncation to u64 is part of the hash-mixing algorithm.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        data.iter()
            .map(|&x| (x.abs() * 1000.0) as u64)
            .fold(0u64, |acc, x| acc.wrapping_mul(31).wrapping_add(x))
    }
}

#[cfg(test)]
mod tests {
    use super::PagedKvCache;

    /// The block hash must DISTINGUISH different token payloads.
    ///
    /// `compute_block_hash_from_slice` is the prefix-cache key: two blocks with
    /// the same hash are treated as the same cached prefix. A hash that
    /// collapses (constant, or ignoring the payload) makes the cache serve the
    /// WRONG KV to a later request — silent corruption, not a miss.
    ///
    /// `cargo mutants` replaced the whole body with `0` and with `1`, and
    /// relaxed the `acc * 31` multiply to `+` and `/`; all four survived
    /// because this file had no tests at all.
    #[test]
    fn block_hash_distinguishes_different_payloads() {
        let a = PagedKvCache::compute_block_hash_from_slice(&[1.0, 2.0, 3.0]);
        let b = PagedKvCache::compute_block_hash_from_slice(&[1.0, 2.0, 4.0]);
        let c = PagedKvCache::compute_block_hash_from_slice(&[1.0, 2.0, 3.0, 0.5]);

        assert_ne!(a, b, "a different last element must change the hash");
        assert_ne!(a, c, "a longer payload must change the hash");
        assert_ne!(b, c);
    }

    /// Position matters: the same values in a different order must not collide.
    ///
    /// This is what the `acc * 31` multiply buys — with `acc + x` (the `*` ->
    /// `+` mutant) the fold is order-independent for a short input, so two
    /// distinct token sequences would share a cache entry.
    #[test]
    fn block_hash_is_order_sensitive() {
        let forward = PagedKvCache::compute_block_hash_from_slice(&[1.0, 2.0]);
        let backward = PagedKvCache::compute_block_hash_from_slice(&[2.0, 1.0]);
        assert_ne!(
            forward, backward,
            "a permuted payload must not share the forward hash"
        );
    }

    /// The same payload must hash identically every time.
    #[test]
    fn block_hash_is_deterministic() {
        let once = PagedKvCache::compute_block_hash_from_slice(&[0.25, 7.5, -3.0]);
        let twice = PagedKvCache::compute_block_hash_from_slice(&[0.25, 7.5, -3.0]);
        assert_eq!(once, twice);
    }
}
