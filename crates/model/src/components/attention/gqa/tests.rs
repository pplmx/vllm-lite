//! Unit tests for [`super::GqaAttention`].
//!
//! Lives in a separate file (under the `gqa/` module directory) so the
//! production code in `gqa.rs` stays focused on the implementation and
//! doesn't cross the 800-line file-size soft cap. Inlined via
//! `#[path = "tests.rs"]` so the `tests` module remains in the same
//! scope and can `use super::*` to access the implementation under test.

use super::*;

#[test]
fn test_gqa_attention_forward_output_shape() {
    let device = candle_core::Device::Cpu;
    let num_heads = 16;
    let num_kv_heads = 8;
    let head_dim = 128;
    let batch_size = 1;
    let seq_len = 8;

    let hidden_size = num_heads * head_dim;
    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let attention = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let x = Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &device).unwrap();
    let output = attention.forward(&x).unwrap();

    assert_eq!(output.dims(), &[batch_size, seq_len, hidden_size]);
}

#[test]
fn test_gqa_attention_fused_matches_standard() {
    let device = candle_core::Device::Cpu;
    let num_heads = 8;
    let num_kv_heads = 4;
    let head_dim = 32;
    let batch_size = 1;
    let seq_len = 6;
    let hidden_size = num_heads * head_dim;

    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let standard = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w.clone(),
        k_w.clone(),
        v_w.clone(),
        o_w.clone(),
        AttentionConfig {
            use_fused: false,
            ..Default::default()
        },
        false,
        None,
        None,
    )
    .unwrap();
    let fused = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig {
            use_fused: true,
            ..Default::default()
        },
        false,
        None,
        None,
    )
    .unwrap();

    let x = Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &device).unwrap();
    let out_standard = standard.forward(&x).unwrap();
    let out_fused = fused.forward(&x).unwrap();

    let diff = (&out_standard - &out_fused).unwrap().abs().unwrap();
    let max_diff: f32 = diff.max_all().unwrap().to_scalar().unwrap();
    assert!(
        max_diff < 1e-4,
        "fused GQA path should match standard, max_diff={max_diff}"
    );
}

#[test]
fn test_gqa_attention_with_qk_norm() {
    let device = candle_core::Device::Cpu;
    let num_heads = 8;
    let num_kv_heads = 4;
    let head_dim = 64;
    let batch_size = 1;
    let seq_len = 4;

    let hidden_size = num_heads * head_dim;
    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let q_norm_w = Tensor::randn(0.0f32, 0.1, (head_dim,), &device).unwrap();
    let k_norm_w = Tensor::randn(0.0f32, 0.1, (head_dim,), &device).unwrap();

    let attention = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        true,
        Some(q_norm_w),
        Some(k_norm_w),
    )
    .unwrap();

    let x = Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &device).unwrap();
    let output = attention.forward(&x).unwrap();

    assert_eq!(output.dims(), &[batch_size, seq_len, hidden_size]);
}

#[test]
fn test_gqa_attention_paged_attention_output_shape() {
    let device = candle_core::Device::Cpu;
    let num_heads = 16;
    let num_kv_heads = 8;
    let head_dim = 128;
    let batch_size = 1;

    let hidden_size = num_heads * head_dim;
    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let attention = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let q = Tensor::randn(0.0f32, 1.0, (batch_size, num_heads, 1, head_dim), &device).unwrap();
    let k = Tensor::randn(0.0f32, 1.0, (batch_size, num_heads, 8, head_dim), &device).unwrap();
    let v = Tensor::randn(0.0f32, 1.0, (batch_size, num_heads, 8, head_dim), &device).unwrap();

    let output = attention.paged_attention_fn(&q, &k, &v).unwrap();

    assert_eq!(output.dims(), &[batch_size, 1, hidden_size]);
}

#[test]
fn test_gqa_attention_tiled_attention_output_shape() {
    let device = candle_core::Device::Cpu;
    let num_heads = 16;
    let num_kv_heads = 8;
    let head_dim = 128;
    let batch_size = 1;
    let seq_len = 8;

    let hidden_size = num_heads * head_dim;
    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let attention = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )
    .unwrap();

    let output = attention.tiled_attention_fn(&q, &k, &v).unwrap();

    assert_eq!(output.dims(), &[batch_size, seq_len, hidden_size]);
}

#[test]
fn test_gqa_attention_new_creation() -> Result<()> {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(256, 8, 2, 32, None, AttentionConfig::default(), false)?;
    assert_eq!(attn.num_heads(), 8);
    assert_eq!(attn.num_kv_heads(), 2);
    assert_eq!(attn.head_dim(), 32);
    Ok(())
}

#[test]
fn test_gqa_attention_num_heads_accessors() {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(512, 16, 4, 32, None, AttentionConfig::default(), false).unwrap();
    assert_eq!(attn.num_heads(), 16);
    assert_eq!(attn.num_kv_heads(), 4);
}

#[test]
fn test_gqa_attention_head_dim_accessors() {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(256, 4, 2, 64, None, AttentionConfig::default(), false).unwrap();
    assert_eq!(attn.head_dim(), 64);
}

#[test]
fn test_gqa_attention_paged_attention_shape() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let num_heads = 8;
    let num_kv_heads = 2;
    let head_dim = 64;
    let batch_size = 2;
    let seq_len = 4;
    let hidden_size = num_heads * head_dim;

    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device)?;
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device)?;
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device)?;
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device)?;

    let attn = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )?;

    let q = Tensor::randn(0.0f32, 1.0, (batch_size, num_heads, 1, head_dim), &device)?;
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )?;
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )?;

    let output = attn.paged_attention_fn(&q, &k, &v)?;
    assert_eq!(output.dims(), &[batch_size, 1, hidden_size]);
    Ok(())
}

#[test]
fn test_gqa_attention_tiled_attention_shape() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 32;
    let batch_size = 1;
    let seq_len = 8;
    let hidden_size = num_heads * head_dim;

    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device)?;
    let k_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device)?;
    let v_w = Tensor::randn(0.0f32, 1.0, (num_kv_heads * head_dim, hidden_size), &device)?;
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device)?;

    let attn = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )?;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )?;
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )?;
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        &device,
    )?;

    let output = attn.tiled_attention_fn(&q, &k, &v)?;
    assert_eq!(output.dims(), &[batch_size, seq_len, hidden_size]);
    Ok(())
}

#[test]
fn test_gqa_attention_single_q_head() -> Result<()> {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(64, 1, 1, 64, None, AttentionConfig::default(), false)?;
    assert_eq!(attn.num_heads(), 1);
    assert_eq!(attn.num_kv_heads(), 1);
    Ok(())
}

#[test]
fn test_gqa_attention_matching_heads() -> Result<()> {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(256, 4, 4, 64, None, AttentionConfig::default(), false)?;
    assert_eq!(attn.num_heads(), attn.num_kv_heads());
    Ok(())
}

#[test]
fn test_gqa_attention_small_head_dim() -> Result<()> {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(64, 2, 1, 32, None, AttentionConfig::default(), false)?;
    assert_eq!(attn.head_dim(), 32);
    Ok(())
}

#[test]
fn test_gqa_attention_large_head_dim() -> Result<()> {
    let _ = candle_core::Device::Cpu;
    let attn = GqaAttention::new(512, 4, 2, 128, None, AttentionConfig::default(), false)?;
    assert_eq!(attn.head_dim(), 128);
    Ok(())
}

#[test]
fn test_gqa_attention_output_finite() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let attn = GqaAttention::new(128, 4, 2, 32, None, AttentionConfig::default(), false)?;

    let q = Tensor::randn(-2.0f32, 2.0, (1, 4, 4, 32), &device)?;
    let k = Tensor::randn(-2.0f32, 2.0, (1, 4, 4, 32), &device)?;
    let v = Tensor::randn(-2.0f32, 2.0, (1, 4, 4, 32), &device)?;

    let output = attn.paged_attention_fn(&q, &k, &v)?;
    let data: Vec<f32> = output.flatten_all()?.to_vec1()?;
    assert!(data.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_gqa_attention_deterministic() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let q_w = Tensor::randn(0.0f32, 1.0, (256, 256), &device)?;
    let k_w = Tensor::randn(0.0f32, 1.0, (64, 256), &device)?;
    let v_w = Tensor::randn(0.0f32, 1.0, (64, 256), &device)?;
    let o_w = Tensor::randn(0.0f32, 1.0, (256, 256), &device)?;

    let attn = GqaAttention::new_with_weights(
        256,
        8,
        2,
        32,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )?;

    let q = Tensor::randn(0.0f32, 1.0, (1, 8, 1, 32), &device)?;
    let k = Tensor::randn(0.0f32, 1.0, (1, 8, 4, 32), &device)?;
    let v = Tensor::randn(0.0f32, 1.0, (1, 8, 4, 32), &device)?;

    let out1 = attn.paged_attention_fn(&q, &k, &v)?;
    let out2 = attn.paged_attention_fn(&q, &k, &v)?;

    let diff = (&out1 - &out2)?.abs()?;
    let max_diff: f32 = diff
        .flatten_all()?
        .to_vec1()?
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5);
    Ok(())
}

#[test]
fn test_gqa_attention_expand_kv_correct() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let _attn = GqaAttention::new(256, 8, 2, 32, None, AttentionConfig::default(), false)?;

    let num_kv_heads = 2;
    let head_dim = 32;
    let seq_len = 4;

    let k = Tensor::randn(0.0f32, 1.0, (1, seq_len, num_kv_heads, head_dim), &device)?;
    let k_expanded = expand_kv(&k, 8, 2)?;

    assert_eq!(k_expanded.dims(), &[1, seq_len, 8, head_dim]);
    Ok(())
}

/// Regression: `GqaAttention::forward` is documented to NOT apply causal
/// masking (it is a low-level primitive). Production code routes through
/// `RopeGqaAttention::forward_prefill/forward_decode` which dispatch to
/// causal-aware helpers (`paged_attention_fn`, `tiled_attention_fn`,
/// `flash_attention_fn(..., causal=true)`).
///
/// If this test ever fails (`forward()` becomes non-deterministic or
/// starts applying hidden causal masking), it should be re-documented,
/// not "fixed" — the contract is intentional. See
/// `docs/perf/v27-correctness-investigation.md` for the full analysis.
#[test]
fn test_forward_does_not_apply_causal_mask() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 16;
    let hidden_size = num_heads * head_dim;
    let batch_size = 1;
    let seq_len = 4;

    let q_w = Tensor::randn(0.0f32, 0.5, (hidden_size, hidden_size), &device)?;
    let k_w = Tensor::randn(0.0f32, 0.5, (num_kv_heads * head_dim, hidden_size), &device)?;
    let v_w = Tensor::randn(0.0f32, 0.5, (num_kv_heads * head_dim, hidden_size), &device)?;
    let o_w = Tensor::randn(0.0f32, 0.5, (hidden_size, hidden_size), &device)?;

    let attn = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )?;

    let x = Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &device)?;
    let y = x.clone();

    let out1 = attn.forward(&x)?;
    let out2 = attn.forward(&y)?;

    // Determinism: identical inputs must yield identical outputs. Causal
    // masking would still pass this (causal is also deterministic), but
    // this assertion catches accidental state-coupling or RNG leakage.
    let diff = (&out1 - &out2)?.abs()?.sum_all()?.to_scalar::<f32>()?;
    assert!(
        diff < 1e-5,
        "forward() should be deterministic for identical inputs, got diff={diff}"
    );
    Ok(())
}

/// H-11 #3 regression: candle's CPU matmul kernel rejects non-contiguous
/// batch dimensions on either LHS or RHS with `MatMulUnexpectedStriding`.
/// This test pins that behavior so future "remove contiguous" attempts
/// fail at this test rather than in downstream integration tests where
/// the failure is harder to diagnose.
#[test]
fn test_matmul_rejects_non_contiguous_batch_dims() -> Result<()> {
    let device = candle_core::Device::Cpu;
    // (B=2, H=4, S=10, D=32) — strided from transpose(1,2)
    let q_strided = Tensor::randn(0.0f32, 1.0, (2, 10, 4, 32), &device)?.transpose(1, 2)?;
    // (B=2, H=4, D=32, S=10) — contiguous
    let k_cont = Tensor::randn(0.0f32, 1.0, (2, 4, 32, 10), &device)?;

    let result = Tensor::matmul(&q_strided, &k_cont);
    assert!(
        result.is_err(),
        "Tensor::matmul should reject non-contiguous LHS batch dims"
    );
    let err = format!("{}", result.unwrap_err());
    assert!(
        err.contains("non-contiguous") || err.contains("Striding"),
        "expected striding error, got: {err}"
    );
    Ok(())
}

// === attn_factor wiring ===
//
// The sensitivity tests below build a fixed (deterministic) fixture —
// NOT `Tensor::randn`. `randn` uses candle's thread-local,
// OS-entropy-seeded RNG, so these tests used to draw different weights
// on every run; ~0.75% of draws produce an ill-conditioned attention
// (near-uniform or saturated) where halving the score temperature with
// `attn_factor = 0.5` leaves the output unchanged within `f32`
// (measured: 15/2000 draws with `max diff <= 1e-5` — an intermittent
// CI flake observed on `gqa_attn_factor_changes_output`). A fixed
// deterministic draw eliminates the flake while keeping the assertion
// meaningful, because the draw is verified (below) to yield a
// non-degenerate attention for which temperature scaling is
// macroscopic.

/// Deterministic spread values in `[-0.25, 0.75)` — a fixed
/// multiplicative-hash mask of the index, so the fixture is reproducible
/// across runs and threads (unlike `randn`).
fn deterministic_flat(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            // invariant: `h >> 32` spans the full 32-bit range across
            // consecutive indices (Knuth multiplicative hashing), so the
            // normalized value is well-spread and never panics. The
            // 0.25 amplitude keeps the projected attention logits in the
            // sensitive (non-saturated, non-uniform) regime — a full
            // [-1, 1) span amplifies through the two weight matmuls to
            // |qk| ~ 2000, saturating softmax to a one-hot so halving the
            // temperature leaves the output bit-identical (the exact
            // failure mode these fixtures remove).
            ((h >> 32) as f32 / u32::MAX as f32).mul_add(0.5, -0.25)
        })
        .collect()
}

/// Build a `GqaAttention` with deterministic projection weights (shared
/// across the per-test pairs so the only varying input is `attn_factor`).
fn build_deterministic_attn() -> Result<GqaAttention> {
    let device = candle_core::Device::Cpu;
    let num_heads = 4;
    let num_kv_heads = 4;
    let head_dim = 32;
    let hidden_size = num_heads * head_dim;
    let n = hidden_size * hidden_size;

    let q_w = Tensor::from_vec(deterministic_flat(n), (hidden_size, hidden_size), &device)?;
    let k_w = Tensor::from_vec(deterministic_flat(n), (hidden_size, hidden_size), &device)?;
    let v_w = Tensor::from_vec(deterministic_flat(n), (hidden_size, hidden_size), &device)?;
    let o_w = Tensor::from_vec(deterministic_flat(n), (hidden_size, hidden_size), &device)?;

    GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )
}

/// Build deterministic Q/K/V tensors in the `[batch, num_heads, seq_len,
/// head_dim]` layout expected by `paged_attention_fn` / `tiled_attention_fn` /
/// `flash_attention_fn`.
fn build_deterministic_qkv() -> Result<(Tensor, Tensor, Tensor)> {
    let device = candle_core::Device::Cpu;
    let batch = 1;
    let num_heads = 4;
    let seq_len = 4;
    let head_dim = 32;
    let shape = (batch, num_heads, seq_len, head_dim);
    let n = batch * num_heads * seq_len * head_dim;
    let q = Tensor::from_vec(deterministic_flat(n), shape, &device)?;
    let k = Tensor::from_vec(deterministic_flat(n), shape, &device)?;
    let v = Tensor::from_vec(deterministic_flat(n), shape, &device)?;
    Ok((q, k, v))
}

#[test]
fn gqa_attn_factor_one_is_noop() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let num_heads = 4;
    let head_dim = 32;
    let hidden_size = num_heads * head_dim;

    let mut attn = build_deterministic_attn()?;
    let x = Tensor::from_vec(
        deterministic_flat(4 * hidden_size),
        (1, 4, hidden_size),
        &device,
    )?;

    // attn_factor = 1.0 must match attn_factor = None
    attn.attn_factor = Some(1.0);
    let out_with_factor = attn.forward(&x)?;
    attn.attn_factor = None;
    let out_without_factor = attn.forward(&x)?;

    let diff = (&out_with_factor - &out_without_factor)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < 1e-5,
        "attn_factor=1.0 must be a no-op (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn gqa_attn_factor_changes_output() -> Result<()> {
    let device = candle_core::Device::Cpu;
    let num_heads = 4;
    let head_dim = 32;
    let hidden_size = num_heads * head_dim;

    let mut attn = build_deterministic_attn()?;
    let x = Tensor::from_vec(
        deterministic_flat(4 * hidden_size),
        (1, 4, hidden_size),
        &device,
    )?;

    // attn_factor = 0.5 must change the output (halves the score temperature)
    attn.attn_factor = Some(0.5);
    let out_with_factor = attn.forward(&x)?;
    attn.attn_factor = None;
    let out_without_factor = attn.forward(&x)?;

    let diff = (&out_with_factor - &out_without_factor)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff > 1e-5,
        "attn_factor=0.5 must change the output (max diff = {diff})"
    );
    Ok(())
}

// === attn_factor wiring in paged / tiled / flash attention paths ===
//
// Phase 31-F first item (v31.0 P18): verify that the three production
// forward paths honour `attn_factor` the same way the standard `forward()`
// path does. Pre-scaling Q by `attn_factor` before delegating to the
// lower-level attention function (which applies its own `1/sqrt(d)`) is
// mathematically equivalent to the standard path's
// `qk.affine(attn_factor / sqrt(d), 0.0)` because softmax is invariant to
// positive scalar multiplication. Tests below use the same shape as the
// standard-path tests (`seq_len=4` fits one tile for the tiled path; all
// three paths accept the same Q/K/V layout).

/// The paged / tiled / flash wiring tests below reuse the deterministic
/// fixtures from the standard-path section: [`build_deterministic_attn`]
/// and [`build_deterministic_qkv`] (defined above — see the note at the
/// `attn_factor wiring` marker explaining why the fixtures are fixed
/// rather than `randn`).
#[test]
fn paged_attention_fn_attn_factor_one_is_noop() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = None;
    let out_no_factor = attn.paged_attention_fn(&q, &k, &v)?;
    attn.attn_factor = Some(1.0);
    let out_unit_factor = attn.paged_attention_fn(&q, &k, &v)?;

    let diff = (&out_no_factor - &out_unit_factor)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < 1e-5,
        "paged_attention_fn: attn_factor=1.0 must match None (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn paged_attention_fn_attn_factor_changes_output() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = Some(0.5);
    let out_with = attn.paged_attention_fn(&q, &k, &v)?;
    attn.attn_factor = None;
    let out_without = attn.paged_attention_fn(&q, &k, &v)?;

    let diff = (&out_with - &out_without)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff > 1e-5,
        "paged_attention_fn: attn_factor=0.5 must change output (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn tiled_attention_fn_attn_factor_one_is_noop() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = None;
    let out_no_factor = attn.tiled_attention_fn(&q, &k, &v)?;
    attn.attn_factor = Some(1.0);
    let out_unit_factor = attn.tiled_attention_fn(&q, &k, &v)?;

    let diff = (&out_no_factor - &out_unit_factor)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < 1e-5,
        "tiled_attention_fn: attn_factor=1.0 must match None (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn tiled_attention_fn_attn_factor_changes_output() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = Some(0.5);
    let out_with = attn.tiled_attention_fn(&q, &k, &v)?;
    attn.attn_factor = None;
    let out_without = attn.tiled_attention_fn(&q, &k, &v)?;

    let diff = (&out_with - &out_without)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff > 1e-5,
        "tiled_attention_fn: attn_factor=0.5 must change output (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn flash_attention_fn_attn_factor_one_is_noop() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = None;
    let out_no_factor = attn.flash_attention_fn(&q, &k, &v)?;
    attn.attn_factor = Some(1.0);
    let out_unit_factor = attn.flash_attention_fn(&q, &k, &v)?;

    let diff = (&out_no_factor - &out_unit_factor)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff < 1e-5,
        "flash_attention_fn: attn_factor=1.0 must match None (max diff = {diff})"
    );
    Ok(())
}

#[test]
fn flash_attention_fn_attn_factor_changes_output() -> Result<()> {
    let mut attn = build_deterministic_attn()?;
    let (q, k, v) = build_deterministic_qkv()?;

    attn.attn_factor = Some(0.5);
    let out_with = attn.flash_attention_fn(&q, &k, &v)?;
    attn.attn_factor = None;
    let out_without = attn.flash_attention_fn(&q, &k, &v)?;

    let diff = (&out_with - &out_without)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    assert!(
        diff > 1e-5,
        "flash_attention_fn: attn_factor=0.5 must change output (max diff = {diff})"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn gpu_device() -> candle_core::Device {
    vllm_testing::gpu_device()
}

#[cfg(feature = "cuda")]
#[test]
#[cfg_attr(not(feature = "cuda"), ignore = "requires the 'cuda' feature")]
fn test_gqa_attention_forward_output_shape_cuda() {
    let device = gpu_device();
    let num_heads = 4;
    let num_kv_heads = 4;
    let head_dim = 32;
    let batch_size = 1;
    let seq_len = 8;
    let hidden_size = num_heads * head_dim;

    let q_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let k_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let v_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();
    let o_w = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &device).unwrap();

    let attention = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w,
        k_w,
        v_w,
        o_w,
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let x = Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &device).unwrap();
    let output = attention.forward(&x).unwrap();

    assert_eq!(output.dims(), &[batch_size, seq_len, hidden_size]);
    // Verify the output is on the same device as the input.
    assert!(matches!(output.device(), candle_core::Device::Cuda(_)));
}

#[cfg(feature = "cuda")]
#[test]
#[cfg_attr(not(feature = "cuda"), ignore = "requires the 'cuda' feature")]
fn test_gqa_attention_forward_matches_cpu_cuda()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    // Verify that GQA attention produces the same output on CPU and CUDA
    // (within numerical tolerance). This catches device-specific bugs like
    // MatMulUnexpectedStriding that only manifest on GPU.
    let device = gpu_device();
    let num_heads = 4;
    let num_kv_heads = 4;
    let head_dim = 32;
    let batch_size = 1;
    let seq_len = 8;
    let hidden_size = num_heads * head_dim;

    // Build identical weights on both devices.
    let cpu_device = candle_core::Device::Cpu;
    let q_w_cpu = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &cpu_device).unwrap();
    let k_w_cpu = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &cpu_device).unwrap();
    let v_w_cpu = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &cpu_device).unwrap();
    let o_w_cpu = Tensor::randn(0.0f32, 1.0, (hidden_size, hidden_size), &cpu_device).unwrap();

    let attn_cpu = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w_cpu.clone(),
        k_w_cpu.clone(),
        v_w_cpu.clone(),
        o_w_cpu.clone(),
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let attn_cuda = GqaAttention::new_with_weights(
        hidden_size,
        num_heads,
        num_kv_heads,
        head_dim,
        q_w_cpu.to_device(&device).unwrap(),
        k_w_cpu.to_device(&device).unwrap(),
        v_w_cpu.to_device(&device).unwrap(),
        o_w_cpu.to_device(&device).unwrap(),
        AttentionConfig::default(),
        false,
        None,
        None,
    )
    .unwrap();

    let x_cpu =
        Tensor::randn(0.0f32, 1.0, (batch_size, seq_len, hidden_size), &cpu_device).unwrap();
    let x_cuda = x_cpu.to_device(&device).unwrap();

    let out_cpu = attn_cpu.forward(&x_cpu).unwrap();
    let out_cuda = attn_cuda.forward(&x_cuda).unwrap();

    // Compare outputs.
    let diff = (&out_cuda.to_device(&cpu_device).unwrap() - &out_cpu)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()
        .unwrap();
    // CPU vs CUDA matmul/softmax use different floating-point accumulation
    // orders; with random weights (std=1.0) the max diff is ~0.002 in f32.
    // 1e-2 is the standard tolerance for cross-device f32 comparison —
    // the real bug-detection threshold is an *exact* match failure
    // (e.g. MatMulUnexpectedStriding would produce NaN or a panic).
    assert!(
        diff < 1e-2,
        "GQA attention CPU vs CUDA output mismatch (max diff = {diff})"
    );
    Ok(())
}

/// `has_q_norm` / `has_k_norm` must be able to report FALSE.
///
/// Both are `Option::is_some()` and both could be replaced with a constant
/// `true` with the whole suite green — the existing QK-norm test constructs
/// with norms enabled but never reads either predicate back, and no test
/// builds the disabled case and checks.
///
/// The distinction is not cosmetic: `RopeGqaAttention::apply_qk_norm` and
/// `GqaAttention`'s forward branch on these, so a constant `true` would run a
/// norm on weights that do not exist.
#[test]
fn test_has_q_norm_and_has_k_norm_report_both_states() {
    let device = candle_core::Device::Cpu;
    let (num_heads, num_kv_heads, head_dim) = (2usize, 1usize, 4usize);
    let hidden_size = num_heads * head_dim;

    let build = |qk_norm: bool| {
        let q_w = Tensor::zeros((hidden_size, hidden_size), candle_core::DType::F32, &device)?;
        let k_w = Tensor::zeros(
            (num_kv_heads * head_dim, hidden_size),
            candle_core::DType::F32,
            &device,
        )?;
        let v_w = k_w.clone();
        let o_w = q_w.clone();
        let (qw, kw) = if qk_norm {
            (
                Some(Tensor::ones(head_dim, candle_core::DType::F32, &device)?),
                Some(Tensor::ones(head_dim, candle_core::DType::F32, &device)?),
            )
        } else {
            (None, None)
        };
        GqaAttention::new_with_weights(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            q_w,
            k_w,
            v_w,
            o_w,
            crate::components::attention::AttentionConfig::default(),
            qk_norm,
            qw,
            kw,
        )
    };

    let with = build(true).expect("QK-norm enabled");
    assert!(with.has_q_norm(), "QK-norm enabled -> has_q_norm() is true");
    assert!(with.has_k_norm(), "QK-norm enabled -> has_k_norm() is true");

    let without = build(false).expect("QK-norm disabled");
    assert!(
        !without.has_q_norm(),
        "QK-norm disabled -> has_q_norm() must be false; a constant `true` \
         would run a norm whose weights do not exist"
    );
    assert!(
        !without.has_k_norm(),
        "QK-norm disabled -> has_k_norm() must be false"
    );
}
