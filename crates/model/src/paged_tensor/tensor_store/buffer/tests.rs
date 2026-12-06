//! Unit tests for `PagedKvCache` write/read/quantization paths.
//!
//! Extracted from `buffer.rs` to keep the implementation file under the
//! project's 800-line file-size soft cap. The tests exercise the real
//! production methods on `PagedKvCache` (`write_kv`, `write_kv_batch`,
//! `read_kv`) and the quantization scale-tracking path.

use super::*;
use candle_core::Device;

#[test]
fn test_paged_kv_cache_creation() -> Result<()> {
    let device = Device::Cpu;
    let cache = PagedKvCache::new(2, 4, 32, 10, device, false)?;

    assert_eq!(cache.num_layers(), 2);
    assert_eq!(cache.num_blocks(), 10);
    Ok(())
}

#[test]
fn test_paged_kv_cache_single_layer() -> Result<()> {
    let device = Device::Cpu;
    let cache = PagedKvCache::new(1, 8, 64, 5, device, false)?;

    assert_eq!(cache.num_layers(), 1);
    assert_eq!(cache.num_blocks(), 5);
    Ok(())
}

#[test]
fn test_paged_kv_cache_tensor_shapes() -> Result<()> {
    let device = Device::Cpu;
    let cache = PagedKvCache::new(2, 4, 32, 10, device, false)?;

    let key_shape = cache.key_cache[0].dims();
    assert_eq!(key_shape, &[10, 4, 16, 32]);

    let value_shape = cache.value_cache[0].dims();
    assert_eq!(value_shape, &[10, 4, 16, 32]);
    Ok(())
}

#[test]
fn test_write_kv_basic() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 8, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 2, 8), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 8), DType::F32, &device)?;

    cache.write_kv(0, 0, 0, &k, &v)?;

    let (k_out, v_out) = cache.read_kv(0, &[0], 1)?;
    assert_eq!(k_out.dims(), &[1, 2, 8]);
    assert_eq!(v_out.dims(), &[1, 2, 8]);

    Ok(())
}

#[test]
fn test_write_kv_and_read_kv() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k_data = vec![1.0f32; 8];
    let k = Tensor::from_slice(&k_data, (1, 2, 4), &device)?;
    let v_data = vec![2.0f32; 8];
    let v = Tensor::from_slice(&v_data, (1, 2, 4), &device)?;

    cache.write_kv(0, 0, 0, &k, &v)?;

    let k_data2 = vec![3.0f32; 8];
    let k2 = Tensor::from_slice(&k_data2, (1, 2, 4), &device)?;
    let v_data2 = vec![4.0f32; 8];
    let v2 = Tensor::from_slice(&v_data2, (1, 2, 4), &device)?;

    cache.write_kv(0, 0, 1, &k2, &v2)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0], 2)?;
    assert_eq!(k_out.dims(), &[2, 2, 4]);

    Ok(())
}

#[test]
fn test_read_kv_multiple_blocks() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k_data = vec![1.0f32; 8];
    let k = Tensor::from_slice(&k_data, (1, 2, 4), &device)?;
    let v_data = vec![2.0f32; 8];
    let v = Tensor::from_slice(&v_data, (1, 2, 4), &device)?;

    cache.write_kv(0, 0, 0, &k, &v)?;
    cache.write_kv(0, 1, 0, &k, &v)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0, 1], 32)?;
    assert_eq!(k_out.dims(), &[32, 2, 4]);

    Ok(())
}

/// A block table may hold headroom blocks beyond the sequence's computed
/// length (the speculative verifier pre-allocates
/// `num_computed + input_len + max_draft` blocks). `read_kv`
/// must read only up to `seq_len` instead of underflowing on the trailing
/// blocks (decode-side regression).
#[test]
fn test_read_kv_with_headroom_blocks_beyond_seq_len() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    // Fill block 0 with 4 tokens.
    let k = Tensor::ones((1, 4, 2, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 4, 2, 4), DType::F32, &device)?;
    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    // seq_len covers only block 0's 4 tokens, but the table lists two
    // blocks — the second is pure headroom and must be ignored.
    let (k_out, v_out) = cache.read_kv(0, &[0, 1], 4)?;
    assert_eq!(k_out.dims(), &[4, 2, 4]);
    assert_eq!(v_out.dims(), &[4, 2, 4]);

    let k_vec: Vec<f32> = k_out.flatten_all()?.to_vec1()?;
    assert!(k_vec.iter().all(|x| (*x - 1.0).abs() < 1e-6));

    Ok(())
}

#[test]
fn test_write_kv_invalid_layer_idx() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 2, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 4), DType::F32, &device)?;

    let result = cache.write_kv(1, 0, 0, &k, &v);
    assert!(result.is_err());
    Ok(())
}

#[test]
fn test_write_kv_invalid_block_id() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 2, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 4), DType::F32, &device)?;

    let result = cache.write_kv(0, 4, 0, &k, &v);
    assert!(result.is_err());
    Ok(())
}

#[test]
fn test_write_kv_invalid_token_offset() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 2, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 4), DType::F32, &device)?;

    let result = cache.write_kv(0, 0, 16, &k, &v);
    assert!(result.is_err());
    Ok(())
}

#[test]
fn test_write_kv_invalid_k_shape() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 3, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 4), DType::F32, &device)?;

    let result = cache.write_kv(0, 0, 0, &k, &v);
    assert!(result.is_err());
    Ok(())
}

#[test]
fn test_write_kv_invalid_v_shape() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 2, 4), DType::F32, &device)?;
    let v = Tensor::ones((1, 2, 5), DType::F32, &device)?;

    let result = cache.write_kv(0, 0, 0, &k, &v);
    assert!(result.is_err());
    Ok(())
}

#[test]
fn test_quantized_kv_cache() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), true)?;

    let k_data = vec![10.0f32; 8];
    let k = Tensor::from_slice(&k_data, (1, 2, 4), &device)?;
    let v_data = vec![20.0f32; 8];
    let v = Tensor::from_slice(&v_data, (1, 2, 4), &device)?;

    cache.write_kv(0, 0, 0, &k, &v)?;

    let (k_out, v_out) = cache.read_kv(0, &[0], 1)?;

    let k_out_data: Vec<f32> = k_out.flatten_all()?.to_vec1()?;
    let v_out_data: Vec<f32> = v_out.flatten_all()?.to_vec1()?;

    for val in &k_out_data {
        assert!((val - 10.0).abs() < 0.1, "Expected ~10.0, got {val}");
    }
    for val in &v_out_data {
        assert!((val - 20.0).abs() < 0.1, "Expected ~20.0, got {val}");
    }

    Ok(())
}

#[test]
fn test_quantized_vs_non_quantized() -> Result<()> {
    let device = Device::Cpu;

    let mut cache_no_quant = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;
    let k_data = vec![5.0f32; 8];
    let k = Tensor::from_slice(&k_data, (1, 2, 4), &device)?;
    let v_data = vec![15.0f32; 8];
    let v = Tensor::from_slice(&v_data, (1, 2, 4), &device)?;

    cache_no_quant.write_kv(0, 0, 0, &k, &v)?;
    let (k_no_q, _v_no_q) = cache_no_quant.read_kv(0, &[0], 1)?;

    let mut cache_quant = PagedKvCache::new(1, 2, 4, 4, device, true)?;
    cache_quant.write_kv(0, 0, 0, &k, &v)?;
    let (k_q, _v_q) = cache_quant.read_kv(0, &[0], 1)?;

    let k_no_q_data: Vec<f32> = k_no_q.flatten_all()?.to_vec1()?;
    let k_q_data: Vec<f32> = k_q.flatten_all()?.to_vec1()?;

    for (a, b) in k_no_q_data.iter().zip(k_q_data.iter()) {
        assert!(
            (a - b).abs() < 1.0,
            "Quantized should be close to non-quantized"
        );
    }

    Ok(())
}

#[test]
fn test_quantized_scale_tracking() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(2, 2, 4, 4, device.clone(), true)?;

    let k0 = Tensor::from_slice(&[100.0f32; 8], (1, 2, 4), &device)?;
    let v0 = Tensor::from_slice(&[100.0f32; 8], (1, 2, 4), &device)?;
    cache.write_kv(0, 0, 0, &k0, &v0)?;

    let k1 = Tensor::from_slice(&[50.0f32; 8], (1, 2, 4), &device)?;
    let v1 = Tensor::from_slice(&[50.0f32; 8], (1, 2, 4), &device)?;
    cache.write_kv(1, 0, 0, &k1, &v1)?;

    let scale0 = cache.get_scale(0, 0);
    let scale1 = cache.get_scale(1, 0);

    assert!(scale0 > 0.0);
    assert!(scale1 > 0.0);

    Ok(())
}

/// Regression: a quantized KV cache must round-trip each block
/// with ITS OWN scale. Pre-fix a single per-layer scale (the last-written
/// block's) was used to dequantize every block, and `write_kv`'s
/// read-modify-write re-quantized stored integers as if raw — so a multi-block
/// sequence with differing per-block magnitudes came back scrambled (block 0's
/// tokens stuck at the quantized extreme 127). Block 0 = 100.0, block 1 = 1.0;
/// both must recover within INT8 precision.
#[test]
fn test_quantized_multi_block_roundtrip_per_block_scale() -> Result<()> {
    let device = Device::Cpu;
    // 1 layer, 1 head, head_dim 1, 4 blocks (block_size = 16).
    let mut cache = PagedKvCache::new(1, 1, 1, 4, device.clone(), true)?;
    let seq_len = 20usize; // spans block 0 (tokens 0-15) and block 1 (16-19)
    let block_ids = vec![0usize, 1];
    let positions: Vec<usize> = (0..seq_len).collect();
    let vals: Vec<f32> = (0..seq_len)
        .map(|i| if i < 16 { 100.0 } else { 1.0 })
        .collect();
    let k = Tensor::from_vec(vals.clone(), (1, 1, seq_len, 1), &device)?;
    let v = Tensor::from_vec(vals.clone(), (1, 1, seq_len, 1), &device)?;

    crate::components::attention::write_prefill_kv(
        &mut cache, 0, &block_ids, &positions, seq_len, &k, &v,
    )?;

    let (rk, rv) = cache.read_kv(0, &block_ids, seq_len)?;
    let got_k: Vec<f32> = rk.flatten_all()?.to_vec1()?;
    let got_v: Vec<f32> = rv.flatten_all()?.to_vec1()?;
    for (i, (gk, gv)) in got_k.iter().zip(got_v.iter()).enumerate() {
        let expected = vals[i];
        let tol = if expected > 50.0 { 5.0 } else { 0.5 }; // ~INT8 precision per magnitude
        assert!(
            (gk - expected).abs() < tol,
            "block-{} token {i}: K expected ~{expected}, got {gk} (per-block scale)",
            i / 16
        );
        assert!(
            (gv - expected).abs() < tol,
            "block-{} token {i}: V expected ~{expected}, got {gv} (per-block scale)",
            i / 16
        );
    }
    Ok(())
}

#[test]
fn test_write_kv_batch_single_token() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 4, 16, 4, device.clone(), false)?;

    let k = Tensor::randn(0.0f32, 1.0, (1, 1, 4, 16), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 1, 4, 16), &device)?;

    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0], 1)?;
    assert_eq!(k_out.dims(), &[1, 4, 16]);

    Ok(())
}

#[test]
fn test_write_kv_batch_multi_token() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 4, 16, 4, device.clone(), false)?;

    let k = Tensor::randn(0.0f32, 1.0, (1, 4, 4, 16), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 4, 4, 16), &device)?;

    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0], 4)?;
    assert_eq!(k_out.dims(), &[4, 4, 16]);

    Ok(())
}

#[test]
fn test_write_kv_batch_crosses_block_boundary() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 8, 4, device.clone(), false)?;

    let k = Tensor::randn(0.0f32, 1.0, (1, 20, 2, 8), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 20, 2, 8), &device)?;

    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0, 1], 20)?;
    assert_eq!(k_out.dims(), &[20, 2, 8]);

    Ok(())
}

#[test]
fn test_write_kv_batch_invalid_layer_idx() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(2, 2, 8, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 4, 2, 8), DType::F32, &device)?;
    let v = Tensor::ones((1, 4, 2, 8), DType::F32, &device)?;

    let result = cache.write_kv_batch(2, 0, 0, &k, &v);
    assert!(result.is_err());

    Ok(())
}

#[test]
fn test_write_kv_batch_invalid_kv_dims() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 8, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 4, 2, 8), DType::F32, &device)?;
    let v = Tensor::ones((1, 4, 3, 8), DType::F32, &device)?;

    let result = cache.write_kv_batch(0, 0, 0, &k, &v);
    assert!(result.is_err());

    Ok(())
}

#[test]
fn test_write_kv_batch_wrong_num_heads() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 4, 8, 4, device.clone(), false)?;

    let k = Tensor::ones((1, 4, 2, 8), DType::F32, &device)?;
    let v = Tensor::ones((1, 4, 2, 8), DType::F32, &device)?;

    let result = cache.write_kv_batch(0, 0, 0, &k, &v);
    assert!(result.is_err());

    Ok(())
}

#[test]
fn test_gqa_expanded_heads_cache() -> Result<()> {
    let device = Device::Cpu;
    let num_heads = 14;
    let _ = 2;
    let head_dim = 64;

    let mut cache = PagedKvCache::new(1, num_heads, head_dim, 4, device.clone(), false)?;

    let k = Tensor::randn(0.0f32, 1.0, (1, 1, num_heads, head_dim), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 1, num_heads, head_dim), &device)?;

    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    let (k_out, _v_out) = cache.read_kv(0, &[0], 1)?;
    assert_eq!(k_out.dims(), &[1, num_heads, head_dim]);

    Ok(())
}

#[test]
fn test_block_size_getter() -> Result<()> {
    let device = Device::Cpu;
    let cache = PagedKvCache::new(1, 4, 16, 10, device, false)?;

    assert_eq!(cache.block_size(), 16);

    Ok(())
}

#[test]
fn test_write_kv_at_large_num_blocks_slice_assign() -> Result<()> {
    // H-13 (PERF-01): regression test for the Tensor::cat →
    // Tensor::slice_assign rewrite. Verifies that writes at a
    // production-like num_blocks (64) correctly update the targeted
    // block without disturbing other blocks, and that reads see the
    // correct data.
    let device = Device::Cpu;
    let num_blocks = 64;
    let num_heads = 2;
    let head_dim = 64;
    let block_size = 16;
    let mut cache = PagedKvCache::new(1, num_heads, head_dim, num_blocks, device.clone(), false)?;

    // Seed block 5 with a unique value.
    let seed_block_id = 5usize;
    let seed_token_offset = 3usize;
    let seed_k = Tensor::full(7.5f32, (1, num_heads, head_dim), &device)?;
    let seed_v = Tensor::full(11.25f32, (1, num_heads, head_dim), &device)?;
    cache.write_kv(0, seed_block_id, seed_token_offset, &seed_k, &seed_v)?;

    // Seed block 7 with a different unique value.
    let other_block_id = 7usize;
    let other_token_offset = 0usize;
    let other_k = Tensor::full(-3.0f32, (1, num_heads, head_dim), &device)?;
    let other_v = Tensor::full(2.5f32, (1, num_heads, head_dim), &device)?;
    cache.write_kv(0, other_block_id, other_token_offset, &other_k, &other_v)?;

    // Read back block 5 only — must see the seeded value at the
    // written offset and zeros at the other offsets in that block.
    let (k_block5, v_block5) = cache.read_kv(0, &[seed_block_id], block_size)?;
    assert_eq!(k_block5.dims(), &[block_size, num_heads, head_dim]);
    let k_data: Vec<f32> = k_block5.flatten_all()?.to_vec1()?;
    let v_data: Vec<f32> = v_block5.flatten_all()?.to_vec1()?;
    let stride = num_heads * head_dim;
    for token in 0..block_size {
        for h in 0..num_heads {
            for d in 0..head_dim {
                let idx = token * stride + h * head_dim + d;
                let expected_k = if token == seed_token_offset { 7.5 } else { 0.0 };
                let expected_v = if token == seed_token_offset {
                    11.25
                } else {
                    0.0
                };
                assert!(
                    (k_data[idx] - expected_k).abs() < 1e-5,
                    "block 5 k mismatch at token={token} h={h} d={d}: got {}, expected {}",
                    k_data[idx],
                    expected_k
                );
                assert!(
                    (v_data[idx] - expected_v).abs() < 1e-5,
                    "block 5 v mismatch at token={token} h={h} d={d}: got {}, expected {}",
                    v_data[idx],
                    expected_v
                );
            }
        }
    }

    // Read back block 7 separately to verify cross-block isolation.
    let (k_block7, _) = cache.read_kv(0, &[other_block_id], block_size)?;
    let k_block7_data: Vec<f32> = k_block7.flatten_all()?.to_vec1()?;
    let idx0 = other_token_offset * stride;
    assert!(
        (k_block7_data[idx0] - -3.0).abs() < 1e-5,
        "block 7 slot must be -3.0, got {}",
        k_block7_data[idx0]
    );

    Ok(())
}

#[test]
fn test_write_kv_overwrite_preserves_other_tokens_in_block() -> Result<()> {
    // H-13 (PERF-01): regression test ensuring that two writes to
    // the SAME block at different token offsets do not clobber each
    // other (the slice_assign path writes just the targeted slot).
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;

    let k_a = Tensor::full(1.0f32, (1, 2, 4), &device)?;
    let v_a = Tensor::full(2.0f32, (1, 2, 4), &device)?;
    cache.write_kv(0, 0, 0, &k_a, &v_a)?;

    let k_b = Tensor::full(3.0f32, (1, 2, 4), &device)?;
    let v_b = Tensor::full(4.0f32, (1, 2, 4), &device)?;
    cache.write_kv(0, 0, 5, &k_b, &v_b)?;

    let (k_out, v_out) = cache.read_kv(0, &[0], 16)?;
    let k_data: Vec<f32> = k_out.flatten_all()?.to_vec1()?;
    let v_data: Vec<f32> = v_out.flatten_all()?.to_vec1()?;
    let stride = 2 * 4;
    for d in 0..stride {
        assert!(
            (k_data[d] - 1.0).abs() < 1e-5,
            "slot 0 clobbered: {}",
            k_data[d]
        );
        assert!(
            (v_data[d] - 2.0).abs() < 1e-5,
            "slot 0 v clobbered: {}",
            v_data[d]
        );
    }
    let off5 = 5 * stride;
    for d in 0..stride {
        assert!(
            (k_data[off5 + d] - 3.0).abs() < 1e-5,
            "slot 5 k wrong: {}",
            k_data[off5 + d]
        );
        assert!(
            (v_data[off5 + d] - 4.0).abs() < 1e-5,
            "slot 5 v wrong: {}",
            v_data[off5 + d]
        );
    }

    Ok(())
}

/// `token_offset + num_tokens == max_possible_tokens` must be ACCEPTED.
///
/// The guard is `if token_offset + num_tokens > max_possible_tokens`, and the
/// exactly-full case is the one write that must still succeed: it fills the
/// last block to its final slot. `cargo mutants` relaxed that `>` to `>=` and
/// to `==`, and both survived — every existing fixture either writes a single
/// token (well short of the bound) or overruns it deliberately.
#[test]
fn test_write_kv_batch_accepts_an_exactly_full_remainder() -> Result<()> {
    let device = Device::Cpu;
    // 4 blocks of BLOCK_SIZE; `num_blocks()` is derived from the allocation.
    let mut cache = PagedKvCache::new(1, 4, 16, 4, device.clone(), false)?;
    let block_size = vllm_traits::BLOCK_SIZE;
    let num_blocks = cache.num_blocks();
    assert!(num_blocks > 1, "fixture: need more than one block");

    // Start at the LAST block and write exactly what fits from there.
    let last_block = num_blocks - 1;
    let k = Tensor::randn(0.0f32, 1.0, (1, block_size, 4, 16), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, block_size, 4, 16), &device)?;

    cache.write_kv_batch(0, last_block, 0, &k, &v)?;

    // The write landed: the final slot of the final block is readable.
    let (k_out, _) = cache.read_kv(0, &[last_block], block_size)?;
    assert_eq!(
        k_out.dims(),
        &[block_size, 4, 16],
        "an exactly-full write must persist every token in the block"
    );

    Ok(())
}

/// ...and one token MORE than fits must be rejected.
///
/// This is the other side of the same guard; without it, disabling the check
/// entirely would still pass the test above.
#[test]
fn test_write_kv_batch_rejects_one_token_past_the_remainder() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 4, 16, 4, device.clone(), false)?;
    let block_size = vllm_traits::BLOCK_SIZE;
    let last_block = cache.num_blocks() - 1;

    let k = Tensor::randn(0.0f32, 1.0, (1, block_size + 1, 4, 16), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, block_size + 1, 4, 16), &device)?;

    let err = cache
        .write_kv_batch(0, last_block, 0, &k, &v)
        .expect_err("writing one token past the last block must be an error");
    assert!(
        err.to_string().contains("exceeds available space"),
        "the error must name the bounds problem; got: {err}"
    );

    Ok(())
}

/// Each dimension of the shape guard must reject on its OWN.
///
/// The guard is `dims[0] != 1 || dims[1] != num_heads || dims[2] != head_dim`.
/// Rewriting the first `||` to `&&` makes it fire only when the leading
/// condition AND the next one both hold, so a shape wrong in exactly one place
/// slips through. The existing test perturbs only `head_dim` (the last term),
/// which keeps the expression true either way.
#[test]
fn test_write_kv_rejects_each_wrong_dimension_independently() -> Result<()> {
    let device = Device::Cpu;
    // `PagedKvCache::new(num_layers, num_heads, head_dim, num_blocks, ..)`
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;
    let (heads, head_dim) = (2usize, 4usize);

    let good_k = Tensor::ones((1, heads, head_dim), DType::F32, &device)?;
    let good_v = Tensor::ones((1, heads, head_dim), DType::F32, &device)?;

    // Each perturbs exactly one position of `[1, heads, head_dim]`, and BOTH
    // tensors carry the same wrong shape.
    //
    // Matching k and v matters: `write_kv` has a `k_dims != v_dims` pass-through
    // check that fires first, so a test that perturbs only ONE side is rejected
    // by the mismatch and never reaches the per-tensor shape guards. Measured —
    // an earlier version of this test passed unchanged against the `||` -> `&&`
    // mutant in the k guard for exactly that reason.
    for (label, shape) in [
        ("batch dim", (2usize, heads, head_dim)),
        ("num_heads", (1, heads + 1, head_dim)),
        ("head_dim", (1, heads, head_dim + 1)),
    ] {
        let bad = Tensor::ones(shape, DType::F32, &device)?;
        assert!(
            cache.write_kv(0, 0, 0, &bad, &bad).is_err(),
            "a matching k/v pair with the wrong {label} (shape {shape:?}) \
             must be rejected by write_kv"
        );
        // NOTE: `write_kv_batch` has its own k/v guards at different indices
        // (the tensors are 4D there). Perturbing only `write_kv` leaves the
        // batch guards' `||` -> `&&` mutants alive — measured. Covering them
        // needs the same per-dimension sweep through the batch entry point,
        // which is tracked separately rather than half-written here.
    }

    // And the correct shape still works, so the guard is not simply rejecting
    // everything.
    cache.write_kv(0, 0, 0, &good_k, &good_v)?;

    Ok(())
}

/// Same for the batch entry point's 4D check.
///
/// `k_dims.len() != 4 || v_dims.len() != 4` relaxed to `&&` rejects only when
/// BOTH tensors are non-4D. The first attempt at this test paired a 3D k with
/// a 4D v — which never reaches the guard, because the `k_dims != v_dims`
/// check above it rejects the mismatch first (measured: the mutant stayed
/// green). Both tensors must be the same WRONG rank.
#[test]
fn test_write_kv_batch_rejects_two_matching_non_4d_tensors() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;
    let (heads, head_dim) = (2usize, 4usize);

    // Same rank, same dims — so `k_dims != v_dims` does NOT fire, and the only
    // thing standing between this input and a write is the 4D guard.
    let three_d = Tensor::ones((1, heads, head_dim), DType::F32, &device)?;
    assert!(
        cache.write_kv_batch(0, 0, 0, &three_d, &three_d).is_err(),
        "two matching 3D tensors must be rejected by the 4D guard"
    );

    Ok(())
}

/// `write_kv_batch`'s per-tensor 4D shape guards, dimension by dimension.
///
/// This is a SEPARATE pair of guards from `write_kv`'s (different indices —
/// the tensors are `[1, num_tokens, heads, head_dim]` here). Perturbing only
/// `write_kv` left the batch guards' `||` -> `&&` mutants alive: with `&&`, a
/// pair that is wrong in just ONE of heads/head_dim passes the guard.
#[test]
fn test_write_kv_batch_rejects_each_wrong_dimension_independently() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), false)?;
    let (heads, head_dim) = (2usize, 4usize);
    let tokens = 1usize;

    for (label, shape) in [
        ("num_heads", (1usize, tokens, heads + 1, head_dim)),
        ("head_dim", (1, tokens, heads, head_dim + 1)),
    ] {
        let bad = Tensor::ones(shape, DType::F32, &device)?;
        // Same shape on both sides so the `k_dims != v_dims` check passes and
        // the per-tensor guards are what rejects.
        assert!(
            cache.write_kv_batch(0, 0, 0, &bad, &bad).is_err(),
            "a matching k/v batch with the wrong {label} (shape {shape:?}) \
             must be rejected"
        );
    }

    // And the correct shape still works.
    let good = Tensor::ones((1, tokens, heads, head_dim), DType::F32, &device)?;
    cache.write_kv_batch(0, 0, 0, &good, &good)?;

    Ok(())
}

/// A quantized write of an ALL-ZERO block must stay zero, not become NaN.
///
/// The scale is `max_val / 127.0` when `max_val > 0.0`, else `1.0`. That guard
/// exists for the degenerate case: with `max_val == 0` the division yields
/// `scale = 0.0`, and the very next step divides every element by it
/// (`v / scale`), producing `0/0 = NaN`. Writing an all-zero block is not
/// exotic — a freshly allocated KV block that has not been filled yet looks
/// exactly like that.
///
/// `cargo mutants` relaxed `>` to `>=`, `==`, and `<`; all three survived
/// because every existing quantized test writes `10.0` / `20.0`.
#[test]
fn test_quantized_write_of_an_all_zero_block_stays_zero() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), true)?;
    let (heads, head_dim) = (2usize, 4usize);

    let zeros = Tensor::zeros((1, heads, head_dim), DType::F32, &device)?;
    cache.write_kv(0, 0, 0, &zeros, &zeros)?;

    let (k_out, v_out) = cache.read_kv(0, &[0], 1)?;
    for (name, t) in [("k", k_out), ("v", v_out)] {
        let values: Vec<f32> = t.flatten_all()?.to_vec1()?;
        assert!(
            values.iter().all(|x| x.is_finite()),
            "{name} came back with a non-finite value {values:?} — the zero \\
             block must keep `scale = 1.0` rather than dividing by zero"
        );
        assert!(
            values.iter().all(|x| x.abs() < 1e-6),
            "{name} must round-trip to zero; got {values:?}"
        );
    }

    Ok(())
}

/// The quantizer's SCALE must actually be derived from the block's max.
///
/// `scale = max_val / 127.0` is what gives INT8 its resolution. Rewriting the
/// guard to `max_val < 0.0` — always false, since `max_val` is a max of
/// `abs()` — leaves `scale = 1.0`, which rounds every value to the nearest
/// INTEGER. A block whose values are all multiples of 1.0 cannot tell the
/// difference (that is why the existing `10.0` / `20.0` fixtures pass either
/// way); a small value beside a large one can.
#[test]
fn test_quantized_write_uses_a_scale_derived_from_the_block_max() -> Result<()> {
    let device = Device::Cpu;
    let mut cache = PagedKvCache::new(1, 2, 4, 4, device.clone(), true)?;
    let (heads, head_dim) = (2usize, 4usize);

    // One large anchor sets `max_val = 12.0`, so the real scale is 12/127 —
    // fine enough to keep 0.37. With `scale = 1.0` it would round to 0.
    let mut vals = vec![12.0f32; heads * head_dim - 1];
    vals.push(0.37);
    let k = Tensor::from_slice(&vals, (1, heads, head_dim), &device)?;
    let v = Tensor::from_slice(&vals, (1, heads, head_dim), &device)?;

    cache.write_kv(0, 0, 0, &k, &v)?;
    let (k_out, _) = cache.read_kv(0, &[0], 1)?;
    let out: Vec<f32> = k_out.flatten_all()?.to_vec1()?;

    assert!(
        out.iter().any(|x| (x - 0.37).abs() < 0.05),
        "the 0.37 element must survive quantization; got {out:?}. An integer \
         step (scale = 1.0) rounds it to 0.0, which means the scale was not \
         derived from the block max"
    );

    Ok(())
}

/// Every token of a batch write must land in its OWN slot.
///
/// `current_offset += 1` increments the in-block offset; rewritten to `*= 1`
/// it stays 0 (the initial value), so every token overwrites the same slot and
/// only the last survives. `test_write_kv_batch_crosses_block_boundary` cannot
/// see that: it asserts only the SHAPE of the result, which is `[20, 2, 8]`
/// whether the data landed in 20 distinct slots or one.
///
/// The fixture writes each token's index as its value, so a correct write
/// reads back `0, 1, 2, ...` and any slot reuse is visible.
#[test]
fn test_write_kv_batch_puts_every_token_in_its_own_slot() -> Result<()> {
    let device = Device::Cpu;
    let block_size = vllm_traits::BLOCK_SIZE;
    let num_tokens = block_size + 4; // spans two blocks
    let (heads, head_dim) = (2usize, 8usize);

    let mut cache = PagedKvCache::new(1, heads, head_dim, 4, device.clone(), false)?;

    // Token i carries the value i in every (head, dim) position.
    let values: Vec<f32> = (0..num_tokens)
        .flat_map(|i| std::iter::repeat_n(i as f32, heads * head_dim))
        .collect();
    let k = Tensor::from_slice(&values, (1, num_tokens, heads, head_dim), &device)?;
    let v = Tensor::from_slice(&values, (1, num_tokens, heads, head_dim), &device)?;

    cache.write_kv_batch(0, 0, 0, &k, &v)?;

    let (k_out, _v) = cache.read_kv(0, &[0, 1], num_tokens)?;
    let got: Vec<f32> = k_out.flatten_all()?.to_vec1()?;

    for token in 0..num_tokens {
        let slice = &got[token * heads * head_dim..(token + 1) * heads * head_dim];
        assert!(
            slice.iter().all(|x| (*x - token as f32).abs() < 1e-6),
            "token {token} must occupy its own slot with value {token}; got \
             {slice:?}. An offset that never increments leaves every slot \
             holding the LAST token written"
        );
    }

    Ok(())
}
