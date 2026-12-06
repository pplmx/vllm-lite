//! Shared paged KV cache operations and GQA attention matmul for production architectures.

// invariant: tensor-dimension casts (head_dim/token_idx -> f32/u32) are
// bounded by model architecture constants; precision loss / truncation is
// intentional.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use candle_core::{Device, Module, Result, Tensor};
use candle_nn::Linear;

use super::causal_mask;
use crate::paged_tensor::PagedKvCache;

/// Write expanded K/V tensors to the paged KV cache during prefill.
///
/// Each token is written at the global position given by `positions[token_idx]`
/// (converted to `(block_id, token_offset)` via the block table), so chunked
/// prefill continuations land at the correct cache slots instead of always
/// overwriting offset 0.
///
/// # Errors
///
/// Returns `Err` if the operation fails.
/// `k` and `v` must be `[batch, num_heads, seq_len, head_dim]`.
pub fn write_prefill_kv(
    kv_cache: &mut PagedKvCache,
    layer_idx: usize,
    block_ids: &[usize],
    positions: &[usize],
    seq_len: usize,
    k: &Tensor,
    v: &Tensor,
) -> Result<()> {
    let block_size = kv_cache.block_size();
    for token_idx in 0..seq_len {
        let global_pos = positions.get(token_idx).copied().unwrap_or(token_idx);
        // The block holding `global_pos` is the sequence's
        // `(global_pos / block_size)`-th block, and `block_ids` is indexed by
        // that block index — matching `read_kv`, which iterates `block_ids` in
        // block order (block_ids[b] holds tokens [b*block_size, …)). The old code indexed
        // `block_ids[token_idx]` (treating it as
        // one-per-token), sending every token past the first block to the wrong
        // block and wrapping later tokens back onto block 0 — silently
        // corrupting the KV cache for any multi-block prefill (prompt longer
        // than one block).
        let block_idx = global_pos / block_size;
        let block_id = block_ids.get(block_idx).copied().unwrap_or(0);
        let token_offset = global_pos % block_size;

        let k_token = k.narrow(2, token_idx, 1)?.contiguous()?;
        let v_token = v.narrow(2, token_idx, 1)?.contiguous()?;
        let k_slice = k_token.squeeze(2)?.reshape((1, k.dims()[1], k.dims()[3]))?;
        let v_slice = v_token.squeeze(2)?.reshape((1, v.dims()[1], v.dims()[3]))?;

        kv_cache.write_kv(layer_idx, block_id, token_offset, &k_slice, &v_slice)?;
    }

    Ok(())
}

/// Read cached KV, append the current token, and write the new token into the cache.
///
/// # Errors
///
/// Returns `Err` if reading or parsing the source fails.
/// Returns full K/V in `[batch, num_heads, kv_seq, head_dim]` layout.
pub fn read_decode_kv(
    kv_cache: &mut PagedKvCache,
    layer_idx: usize,
    block_ids: &[usize],
    num_computed_tokens: usize,
    k_for_cache: &Tensor,
    v_for_cache: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (cached_k, cached_v) = kv_cache.read_kv(layer_idx, block_ids, num_computed_tokens)?;
    let cached_k = cached_k.transpose(0, 1)?.contiguous()?;
    let cached_v = cached_v.transpose(0, 1)?.contiguous()?;

    let full_k = Tensor::cat(&[&cached_k, k_for_cache], 1)?.contiguous()?;
    let full_v = Tensor::cat(&[&cached_v, v_for_cache], 1)?.contiguous()?;

    if !block_ids.is_empty() {
        let block_size = kv_cache.block_size();
        let token_offset = num_computed_tokens % block_size;
        // The new token at `num_computed_tokens` lives in the sequence's
        // `(num_computed_tokens / block_size)`-th block; look up its actual
        // block id in `block_ids` (indexed by block index, matching `read_kv`).
        // the old code used the raw block INDEX as the block id
        // (`num_computed_tokens / block_size`), which is only correct when block
        // ids happen to be contiguous from 0 — a real allocator returns
        // arbitrary ids, so the decode KV was written to the wrong block.
        let block_idx = num_computed_tokens / block_size;
        let block_id = block_ids.get(block_idx).copied().unwrap_or(0);
        let k_for_write = k_for_cache.permute((1, 0, 2))?.contiguous()?;
        let v_for_write = v_for_cache.permute((1, 0, 2))?.contiguous()?;
        kv_cache.write_kv(
            layer_idx,
            block_id,
            token_offset,
            &k_for_write,
            &v_for_write,
        )?;
    }

    let full_k = full_k.unsqueeze(0)?.contiguous()?;
    let full_v = full_v.unsqueeze(0)?.contiguous()?;
    Ok((full_k, full_v))
}

/// # Errors
///
/// Returns `Err` if the operation fails.
/// Causal mask for square prefill (`q_seq == kv_seq > 1`); none for decode or non-square paths.
pub fn prefill_causal_mask(q_seq: usize, kv_seq: usize, device: &Device) -> Result<Option<Tensor>> {
    if q_seq == kv_seq && q_seq > 1 {
        Ok(Some(causal_mask(q_seq, device)?))
    } else {
        Ok(None)
    }
}

/// Rectangular causal mask for chunked-prefill continuation.
///
/// `q` covers `q_seq` new tokens starting at global index `past_len`; `kv`
/// spans the full prefix (`past_len + q_seq` tokens). Position `i` in the
/// query may attend to key positions `0..=past_len + i`.
///
/// # Errors
///
/// Returns `Err` if mask tensor allocation fails.
pub fn prefill_continue_causal_mask(
    q_seq: usize,
    past_len: usize,
    device: &Device,
) -> Result<Tensor> {
    super::util::causal_mask_tile(1, past_len, q_seq, past_len + q_seq, device)
}

/// Scaled dot-product GQA attention with optional broadcast mask.
///
/// # Errors
///
/// Returns `Err` if the operation fails.
/// `q`, `k`, `v` are `[batch, num_heads, seq, head_dim]`.
pub fn compute_gqa_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let mut qk = Tensor::matmul(q, &k.transpose(2, 3)?)?;
    if let Some(mask) = mask {
        qk = qk.broadcast_add(mask)?;
    }
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    qk = qk.mul(&Tensor::new(&[scale], q.device())?.broadcast_as(qk.dims())?)?;
    let attn_weights = candle_nn::ops::softmax(&qk, 3)?;
    Tensor::matmul(&attn_weights, v)
}

/// # Errors
///
/// Returns `Err` if the operation fails.
/// Reshape head-first attention output and apply the output projection.
pub fn project_attention_output(
    attn_output: &Tensor,
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    o_proj: &Linear,
) -> Result<Tensor> {
    let attn_output = attn_output.transpose(1, 2)?;
    let attn_output = attn_output.reshape((batch_size, seq_len, num_heads * head_dim))?;
    o_proj.forward(&attn_output)
}

/// Plugin for applying rotary embeddings to Q/K before paged KV write.
pub trait QkRotaryEmb: Send + Sync {
    /// Run the operation (see signature for params and return type).
    /// # Errors
    ///
    /// Returns `Err` if the operation fails.
    fn apply_qk(&self, q: &Tensor, k: &Tensor, positions: &[usize]) -> Result<(Tensor, Tensor)>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::attention::expand_kv;
    use candle_core::DType;

    #[test]
    fn test_prefill_causal_mask_square_only() {
        let device = Device::Cpu;
        assert!(prefill_causal_mask(4, 4, &device).unwrap().is_some());
        assert!(prefill_causal_mask(1, 5, &device).unwrap().is_none());

        // The `(1, 5)` case above cannot separate `&&` from `||`: there
        // `1 == 5` is false AND `1 > 1` is false, so both spellings give false.
        // A single-token square (1, 1) is the case that differs — `&&` is false
        // (`1 > 1` fails) and `||` is TRUE (`1 == 1`), which would hand a
        // 1x1 causal mask to a single-token prefill that does not need one.
        assert!(
            prefill_causal_mask(1, 1, &device).unwrap().is_none(),
            "a single-token prefill must get NO mask; `||` would return one"
        );

        // Both conditions must be able to veto on their own.
        assert!(
            prefill_causal_mask(3, 5, &device).unwrap().is_none(),
            "q_seq != kv_seq must veto even when q_seq > 1"
        );
        assert!(
            prefill_causal_mask(2, 2, &device).unwrap().is_some(),
            "a square prefill longer than one token needs the mask"
        );
    }

    #[test]
    fn test_write_prefill_kv_respects_global_positions() -> Result<()> {
        let device = Device::Cpu;
        let num_heads = 2;
        let head_dim = 4;
        let block_size = 16usize;
        let mut kv_cache =
            PagedKvCache::new(1, num_heads, head_dim, block_size, device.clone(), false)?;

        let seq_len = 2usize;
        let k = Tensor::ones((1, num_heads, seq_len, head_dim), DType::F32, &device)?;
        let v = Tensor::zeros((1, num_heads, seq_len, head_dim), DType::F32, &device)?;
        let block_ids = vec![0usize];
        let positions = vec![5usize, 6];

        write_prefill_kv(&mut kv_cache, 0, &block_ids, &positions, seq_len, &k, &v)?;

        let (read_k, _) = kv_cache.read_kv(0, &[0], 7)?;
        assert_eq!(read_k.dims(), &[7, num_heads, head_dim]);
        Ok(())
    }

    #[test]
    fn test_prefill_continue_causal_mask_shape() -> Result<()> {
        let device = Device::Cpu;
        let mask = prefill_continue_causal_mask(3, 5, &device)?;
        assert_eq!(mask.dims(), &[1, 1, 3, 8]);
        Ok(())
    }

    #[test]
    fn test_write_and_read_decode_kv_roundtrip() -> Result<()> {
        let device = Device::Cpu;
        let num_heads = 2;
        let head_dim = 8;
        let mut kv_cache = PagedKvCache::new(1, num_heads, head_dim, 16, device.clone(), false)?;

        let seq_len = 3usize;
        let k = Tensor::randn(0.0f32, 1.0, (1, num_heads, seq_len, head_dim), &device)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, num_heads, seq_len, head_dim), &device)?;
        let block_ids = vec![0usize];

        let positions: Vec<usize> = (0..seq_len).collect();
        write_prefill_kv(&mut kv_cache, 0, &block_ids, &positions, seq_len, &k, &v)?;

        let k_new = Tensor::randn(0.0f32, 1.0, (num_heads, 1, head_dim), &device)?;
        let v_new = Tensor::randn(0.0f32, 1.0, (num_heads, 1, head_dim), &device)?;
        let (full_k, full_v) = read_decode_kv(&mut kv_cache, 0, &[0], seq_len, &k_new, &v_new)?;

        assert_eq!(full_k.dims(), &[1, num_heads, seq_len + 1, head_dim]);
        assert_eq!(full_v.dims(), &[1, num_heads, seq_len + 1, head_dim]);
        Ok(())
    }

    /// Regression: multi-block prefill + decode KV writes must
    /// map each token to `block_ids[global_pos / block_size]` at slot
    /// `global_pos % block_size` — matching `read_kv`, which iterates
    /// `block_ids` in block order. Pre-fix, `write_prefill_kv` indexed
    /// `block_ids[token_idx]` (one-per-token) and `read_decode_kv` used the
    /// raw block index as the block id; with non-contiguous block ids (as a
    /// real allocator returns) both wrote tokens to the wrong blocks,
    /// scrambling the KV cache for any prompt longer than one block. This test
    /// uses non-contiguous block ids and checks VALUES, not just shape.
    #[test]
    fn test_multi_block_kv_roundtrip_non_contiguous_blocks() -> Result<()> {
        let device = Device::Cpu;
        let num_heads = 1;
        let head_dim = 1;
        let block_size = 16usize;
        let mut kv_cache = PagedKvCache::new(1, num_heads, head_dim, 20, device.clone(), false)?;

        // 20-token prefill spanning two NON-contiguous blocks: 5 (tokens 0-15)
        // and 9 (tokens 16-19). Distinct per-token value: K/V[token i] = i.
        let seq_len = 20usize;
        let block_ids = vec![5usize, 9];
        let positions: Vec<usize> = (0..seq_len).collect();
        let vals: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let k = Tensor::from_vec(vals.clone(), (1, num_heads, seq_len, head_dim), &device)?;
        let v = Tensor::from_vec(vals.clone(), (1, num_heads, seq_len, head_dim), &device)?;
        write_prefill_kv(&mut kv_cache, 0, &block_ids, &positions, seq_len, &k, &v)?;

        // Read back all 20 tokens via the production read path; values must be
        // in token order (a scrambled layout fails this).
        let (read_k, read_v) = kv_cache.read_kv(0, &block_ids, seq_len)?;
        let got_k: Vec<f32> = read_k.flatten_all()?.to_vec1()?;
        let got_v: Vec<f32> = read_v.flatten_all()?.to_vec1()?;
        assert_eq!(
            got_k, vals,
            "multi-block prefill K must round-trip in token order"
        );
        assert_eq!(
            got_v, vals,
            "multi-block prefill V must round-trip in token order"
        );

        // Decode the next token (position 20 -> block_ids[20/16 = 1] = block 9,
        // slot 20 % 16 = 4), value 20. It must land in block 9 slot 4, not block 1.
        let k_new = Tensor::from_vec(vec![20.0f32], (num_heads, 1, head_dim), &device)?;
        let v_new = Tensor::from_vec(vec![20.0f32], (num_heads, 1, head_dim), &device)?;
        let _ = read_decode_kv(&mut kv_cache, 0, &block_ids, seq_len, &k_new, &v_new)?;
        let (b9, _) = kv_cache.read_kv(0, &[9usize], block_size)?;
        let b9: Vec<f32> = b9.flatten_all()?.to_vec1()?;
        assert!(
            (b9[4] - 20.0).abs() < 1e-4,
            "decode token must be written to block_ids[20/16]=block 9 slot 4, got {}",
            b9[4]
        );
        Ok(())
    }

    #[test]
    fn test_compute_gqa_attention_with_causal_mask() -> Result<()> {
        let device = Device::Cpu;
        let num_heads = 2;
        let head_dim = 8;
        let seq_len = 4;
        let q = Tensor::randn(0.0f32, 1.0, (1, num_heads, seq_len, head_dim), &device)?;
        let k = q.clone();
        let v = Tensor::randn(0.0f32, 1.0, (1, num_heads, seq_len, head_dim), &device)?;
        let mask = prefill_causal_mask(seq_len, seq_len, &device)?.unwrap();
        let out = compute_gqa_attention(&q, &k, &v, head_dim, Some(&mask))?;
        assert_eq!(out.dims(), &[1, num_heads, seq_len, head_dim]);
        Ok(())
    }

    /// The softmax temperature must be `1 / sqrt(head_dim)`.
    ///
    /// Rewriting that `/` to `*` makes the scale `1 * sqrt(head_dim)` = 2.83
    /// instead of 0.354 — a 64x sharper softmax — and `%` makes it 1.0. Shape
    /// assertions cannot see any of it, which is why all three survived.
    ///
    /// With `q == k` and `v == identity`, the answer is the attention-weighted
    /// average, which a wrong temperature changes in a way that is checked
    /// below against the values computed from `1/sqrt(8)`.
    #[test]
    fn test_compute_gqa_attention_scales_by_inverse_sqrt_head_dim() -> Result<()> {
        let device = Device::Cpu;
        let (num_heads, head_dim, seq_len) = (1usize, 8usize, 2usize);

        // Two positions whose first coordinate dominates so the softmax weights
        // are far from uniform; a temperature error flips them.
        let q = Tensor::from_vec(
            vec![
                1.0f32, 0., 0., 0., 0., 0., 0., 0., 0.5, 0., 0., 0., 0., 0., 0., 0.,
            ],
            (1, num_heads, seq_len, head_dim),
            &device,
        )?;
        let k = q.clone();
        let v = Tensor::from_vec(
            vec![
                1.0f32, 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            ],
            (1, num_heads, seq_len, head_dim),
            &device,
        )?;

        let out = compute_gqa_attention(&q, &k, &v, head_dim, None)?;
        let got: Vec<f32> = out.flatten_all()?.to_vec1()?;

        // Raw scores for row 0 over [k0, k1]: q0·k0 = 1.0, q0·k1 = 0.5.
        // Scaled by 1/sqrt(8) = 0.35355 the softmax weight on position 0 is
        // exp(0.35355)/(exp(0.35355)+exp(0.17678)) = 0.5441.
        // With the scale as `*` (2.828) it is 0.8044, and as `%` (1.0) 0.6225 —
        // all three are far apart.
        let w0 = 0.544_079f32;
        // v's only non-zero column is 1.0 at pos 0, so the output's first
        // coordinate is exactly w(pos 0).
        assert!(
            (got[0] - w0).abs() < 1e-4,
            "row 0 must weight position 0 by {w0} at scale 1/sqrt(8); got {}.              A `*` instead of `/` makes the scale 2.83 and pushes this to ~1.0;              `%` makes it 1.0 and gives ~0.5",
            got[0]
        );
        Ok(())
    }

    #[test]
    fn test_expand_kv_used_by_paged_path() -> Result<()> {
        let device = Device::Cpu;
        let k = Tensor::randn(0.0f32, 1.0, (1, 4, 2, 8), &device)?;
        let expanded = expand_kv(&k, 4, 2)?;
        assert_eq!(expanded.dims(), &[1, 4, 4, 8]);
        Ok(())
    }
}
