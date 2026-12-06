//! Unit tests for the `FlashAttentionV3` family (`FlashAttentionV3`,
//! `MqaFlashAttention`, `GqaFlashAttention`).
//!
//! Extracted from `flash_attention_v3.rs` to keep the implementation file
//! under the project's 800-line soft cap. Exercises the production forward
//! paths across basic / causal / sliding-window variants, plus
//! determinism and causal-vs-full regression checks.

use super::*;

const DEVICE: &candle_core::Device = &candle_core::Device::Cpu;

#[test]
fn test_flash_attention_v3_basic() {
    let batch_size = 1;
    let seq_len = 4;
    let num_heads = 4;
    let head_dim = 32;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads,
        head_dim,
        dropout_p: 0.0,
        causal: false,
        window_size: None,
    });

    let output = flash.forward(&q, &k, &v).unwrap();
    assert_eq!(output.dims(), q.dims());
}

#[test]
fn test_flash_attention_v3_causal() {
    let batch_size = 1;
    let seq_len = 4;
    let num_heads = 4;
    let head_dim = 32;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads,
        head_dim,
        dropout_p: 0.0,
        causal: true,
        window_size: None,
    });

    let output = flash.forward(&q, &k, &v).unwrap();
    assert_eq!(output.dims(), q.dims());
}

#[test]
fn test_flash_attention_v3_with_sliding_window() {
    let batch_size = 1;
    let seq_len = 16;
    let num_heads = 4;
    let head_dim = 32;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads,
        head_dim,
        dropout_p: 0.0,
        causal: false,
        window_size: Some((8, 8)),
    });

    let output = flash.forward_with_swa(&q, &k, &v).unwrap();
    assert_eq!(output.dims(), q.dims());
}

#[test]
fn test_mqa_flash_attention() {
    let batch_size = 1;
    let seq_len = 8;
    let num_heads = 16;
    let num_kv_heads = 1;
    let head_dim = 64;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let mqa = MqaFlashAttention::new(num_heads, num_kv_heads, head_dim, true);
    let output = mqa.forward(&q, &k, &v).unwrap();

    assert_eq!(output.dims(), &[batch_size, num_heads, seq_len, head_dim]);
}

#[test]
fn test_gqa_flash_attention() {
    let batch_size = 1;
    let seq_len = 8;
    let num_heads = 16;
    let num_kv_heads = 4;
    let head_dim = 64;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let gqa = GqaFlashAttention::new(num_heads, num_kv_heads, head_dim, true);
    let output = gqa.forward(&q, &k, &v).unwrap();

    assert_eq!(output.dims(), &[batch_size, num_heads, seq_len, head_dim]);
}

#[test]
fn test_gqa_flash_attention_non_divisible() {
    let batch_size = 1;
    let seq_len = 8;
    let num_heads = 14;
    let num_kv_heads = 7;
    let head_dim = 64;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let gqa = GqaFlashAttention::new(num_heads, num_kv_heads, head_dim, false);
    let output = gqa.forward(&q, &k, &v).unwrap();

    assert_eq!(output.dims(), &[batch_size, num_heads, seq_len, head_dim]);
}

#[test]
fn test_flash_attention_v3_output_finite() {
    let batch_size = 2;
    let seq_len = 16;
    let num_heads = 8;
    let head_dim = 64;

    let q = Tensor::randn(
        -2.0f32,
        2.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        -2.0f32,
        2.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        -2.0f32,
        2.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads,
        head_dim,
        dropout_p: 0.0,
        causal: true,
        window_size: Some((8, 0)),
    });

    let output = flash.forward(&q, &k, &v).unwrap();
    let data: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
    assert!(data.iter().all(|v| v.is_finite()));
}

#[test]
fn test_gqa_flash_attention_causal_changes_output() {
    let batch_size = 1;
    let seq_len = 6;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 16;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let causal = GqaFlashAttention::new(num_heads, num_kv_heads, head_dim, true);
    let full = GqaFlashAttention::new(num_heads, num_kv_heads, head_dim, false);

    let causal_out = causal.forward(&q, &k, &v).unwrap();
    let full_out = full.forward(&q, &k, &v).unwrap();

    let diff = (&causal_out - &full_out).unwrap().abs().unwrap();
    let max_diff: f32 = diff.max_all().unwrap().to_scalar().unwrap();
    assert!(
        max_diff > 1e-6,
        "causal GQA flash attention should differ from unmasked, max_diff={max_diff}"
    );
}

#[test]
fn test_mqa_flash_attention_deterministic() {
    let batch_size = 1;
    let seq_len = 8;
    let num_heads = 8;
    let num_kv_heads = 1;
    let head_dim = 64;

    let q = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let k = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();
    let v = Tensor::randn(
        0.0f32,
        1.0,
        (batch_size, num_kv_heads, seq_len, head_dim),
        DEVICE,
    )
    .unwrap();

    let mqa = MqaFlashAttention::new(num_heads, num_kv_heads, head_dim, false);

    let out1 = mqa.forward(&q, &k, &v).unwrap();
    let out2 = mqa.forward(&q, &k, &v).unwrap();

    let diff = (&out1 - &out2).unwrap().abs().unwrap();
    let max_diff: f32 = diff
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-6);
}

/// Regression: the GQA flash-path `expand_kv`
/// (layout `[batch, heads, seq, dim]`) must produce BLOCKED grouping along
/// the head axis (axis 1), not tiled. Pre-fix it used `Tensor::repeat`,
/// pairing query head `h` with the wrong KV head `h % num_kv_heads`.
#[test]
fn test_flash_gqa_expand_kv_blocked_grouping() {
    // KV [batch, heads, seq, dim] = [1, 2, 1, 1]; head 0 = 0.0, head 1 = 1.0.
    let kv = Tensor::from_vec(vec![0.0f32, 1.0], (1, 2, 1, 1), DEVICE).unwrap();
    let gqa = GqaFlashAttention::new(8, 2, 1, true);
    let expanded = gqa.expand_kv(&kv, 8).unwrap();
    assert_eq!(expanded.dims(), &[1, 8, 1, 1]);
    let vals: Vec<f32> = expanded.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(
        vals,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        "flash GQA expand_kv must be blocked [K0x4, K1x4]; got {vals:?}"
    );
}

/// Regression: the MQA flash-path `expand_kv`
/// must also be blocked. MQA = single KV head shared by all query heads.
#[test]
fn test_flash_mqa_expand_kv_blocked_grouping() {
    // KV [1, 1, 1, 1]; the lone KV head = 0.5. All 4 query heads must get it.
    let kv = Tensor::from_vec(vec![0.5f32], (1, 1, 1, 1), DEVICE).unwrap();
    let mqa = MqaFlashAttention::new(4, 1, 1, true);
    let expanded = mqa.expand_kv(&kv, 4).unwrap();
    assert_eq!(expanded.dims(), &[1, 4, 1, 1]);
    let vals: Vec<f32> = expanded.flatten_all().unwrap().to_vec1().unwrap();
    assert_eq!(
        vals,
        vec![0.5, 0.5, 0.5, 0.5],
        "flash MQA expand_kv must replicate the single KV head to all query heads; got {vals:?}"
    );
}

/// The sliding-window mask, entry by entry.
///
/// `test_flash_attention_v3_with_sliding_window` only asserts the output SHAPE,
/// so all four rewrites of the window comparison survived:
///
///     if offset < -left || offset > right { NEG_INFINITY } else { 0.0 }
///
/// A wrong mask still produces a same-shaped tensor — it just attends to the
/// wrong positions. This test pins the exact 0.0 / -inf layout, which is the
/// only thing that actually distinguishes a correct window.
#[test]
fn test_sliding_window_mask_layout_is_exact() {
    use candle_core::Tensor;

    // left=1, right=0: position i sees j in [i-1, i].
    let (seq_q, seq_k, left, right) = (3usize, 3usize, 1i32, 0i32);
    let mask =
        FlashAttentionV3::create_sliding_window_mask_simple(seq_q, seq_k, left, right, DEVICE)
            .unwrap();
    assert_eq!(mask.dims(), &[1, 1, seq_q, seq_k]);

    let values: Vec<f32> = mask.flatten_all().unwrap().to_vec1().unwrap();
    let visible: Vec<bool> = values.iter().map(|v| *v == 0.0).collect();

    // Row i may attend to j in [i-1, i]:
    //   row 0: j=0,1 visible   (offset 0, -1)
    //   row 1: j=0,1,2 visible (offset 1 is > right=0 -> NOT visible)
    //   row 2: j=1,2 visible
    #[rustfmt::skip]
    let expected = vec![
        true,  true,  false,   // i = 0
        false, true,  true,    // i = 1
        false, false, true,    // i = 2
    ];
    assert_eq!(
        visible, expected,
        "sliding-window visibility must be exactly {expected:?}; got {visible:?} \
         from mask values {values:?}"
    );

    // Every masked entry must be -inf (not merely non-zero): softmax needs the
    // exact value, and a rewrite that returns e.g. a large negative number
    // would pass a "non-zero" check while admitting the position.
    for (idx, v) in values.iter().enumerate() {
        if visible[idx] {
            assert_eq!(*v, 0.0, "visible entry {idx} must be exactly 0.0");
        } else {
            assert_eq!(
                *v,
                f32::NEG_INFINITY,
                "masked entry {idx} must be -inf, got {v}"
            );
        }
    }
}

/// The two accessors, which nothing called.
///
/// `cargo mutants` could replace `num_heads() -> 0` and `head_dim() -> 1` and
/// nothing failed — no test read either field back.
#[test]
fn test_flash_attention_v3_accessors_report_their_fields() {
    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads: 5,
        head_dim: 17,
        dropout_p: 0.0,
        causal: false,
        window_size: None,
    });
    assert_eq!(flash.num_heads(), 5);
    assert_eq!(flash.head_dim(), 17);
}

/// The softmax temperature must be `1 / sqrt(head_dim)`.
///
/// Every existing test uses `Tensor::randn` inputs and asserts only the output
/// shape (or finiteness), so `/` -> `*` (temperature 32x softer at head_dim 32)
/// and `/` -> `%` (scale 1.0) both survived.
///
/// This uses a hand-checkable `q == k` fixture: with `head_dim = 4` the scale
/// is 0.5, so the weight on position 0 is
/// `exp(0.5)/(exp(0.5)+exp(0.25)) = 0.5622`.
#[test]
fn test_flash_attention_v3_scales_by_inverse_sqrt_head_dim() {
    use candle_core::Tensor;

    let (batch, heads, seq, dim) = (1usize, 1usize, 2usize, 4usize);
    let flash = FlashAttentionV3::new(FlashAttentionV3Config {
        num_heads: heads,
        head_dim: dim,
        dropout_p: 0.0,
        causal: false,
        window_size: None,
    });

    let base = vec![1.0f32, 0., 0., 0., 0.5, 0., 0., 0.];
    let q = Tensor::from_vec(base.clone(), (batch, heads, seq, dim), DEVICE).unwrap();
    let k = q.clone();
    let v = Tensor::from_vec(
        vec![1.0f32, 0., 0., 0., 0., 0., 0., 0.],
        (batch, heads, seq, dim),
        DEVICE,
    )
    .unwrap();

    let out = flash.forward(&q, &k, &v).unwrap();
    let got: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();

    // exp(0.5)/(exp(0.5)+exp(0.25)) = 0.56218
    let want = 0.562_176_9f32;
    assert!(
        (got[0] - want).abs() < 1e-4,
        "the weight on position 0 must be {want} at scale 1/sqrt(4); got {}. \
         `*` gives ~0.73 and `%` ~0.62",
        got[0]
    );
}

/// The inference-time dropout compensation, `1 / (1 - p)`.
///
/// Every existing fixture sets `dropout_p = 0.0`, which takes the early return
/// and never evaluates either expression. With `p = 0.5` the factor is 2.0;
/// `*` gives 0.5, `%` gives 1/1.5 = 0.667, and `(1 + p)` gives 1.5.
#[test]
fn test_flash_attention_v3_dropout_scale_is_reciprocal_of_keep_probability() -> Result<()> {
    use candle_core::Tensor;

    let (batch, heads, seq, dim) = (1usize, 1usize, 2usize, 4usize);
    let make = |p: f32| {
        FlashAttentionV3::new(FlashAttentionV3Config {
            num_heads: heads,
            head_dim: dim,
            dropout_p: p,
            causal: false,
            window_size: None,
        })
    };

    let q = Tensor::ones((batch, heads, seq, dim), candle_core::DType::F32, DEVICE)?;
    let k = q.clone();
    let v = q.clone();

    let out_no_dropout = make(0.0).forward(&q, &k, &v)?;
    let out_dropout = make(0.5).forward(&q, &k, &v)?;

    let a: Vec<f32> = out_no_dropout.flatten_all()?.to_vec1()?;
    let b: Vec<f32> = out_dropout.flatten_all()?.to_vec1()?;

    // Same attention (q == k == v == 1s, so weights are uniform and the output
    // is 1.0), then multiplied by the dropout compensation.
    assert!(
        (a[0] - 1.0).abs() < 1e-5,
        "without dropout the output must be 1.0; got {}",
        a[0]
    );
    assert!(
        (b[0] - 2.0).abs() < 1e-5,
        "with p = 0.5 the compensation is 1/(1-0.5) = 2.0, so the output must \
         be 2.0; got {}. `*` gives 0.5, `%` 0.667, `(1+p)` 1.5",
        b[0]
    );
    Ok(())
}

/// `MqaFlashAttention`'s softmax temperature — same contract, separate code.
///
/// The MQA class repeats `1.0 / sqrt(head_dim)` in its own `forward`; the test
/// above only covers `FlashAttentionV3`. `/` -> `%` survived here for the same
/// reason it did there: no fixture checked a value.
#[test]
fn test_mqa_flash_attention_scales_by_inverse_sqrt_head_dim() {
    use candle_core::Tensor;

    let (batch, heads, kv_heads, seq, dim) = (1usize, 2usize, 1usize, 2usize, 4usize);
    // `new(num_heads, num_kv_heads, head_dim, causal)` — no dropout parameter.
    let mqa = MqaFlashAttention::new(heads, kv_heads, dim, false);

    let base = vec![1.0f32, 0., 0., 0., 0.5, 0., 0., 0.];
    // `heads = 2`: the query has one such block per head (16 values total).
    let q_data: Vec<f32> = (0..heads).flat_map(|_| base.clone()).collect();
    let q = Tensor::from_vec(q_data, (batch, heads, seq, dim), DEVICE).unwrap();
    // One KV head, broadcast across both query heads.
    let k = Tensor::from_vec(base, (batch, kv_heads, seq, dim), DEVICE).unwrap();
    let v = Tensor::from_vec(
        vec![1.0f32, 0., 0., 0., 0., 0., 0., 0.],
        (batch, kv_heads, seq, dim),
        DEVICE,
    )
    .unwrap();

    let out = mqa.forward(&q, &k, &v).unwrap();
    let got: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();

    // Per head: raw scores [[1.0, 0.5], [0.5, 0.25]], scale 1/sqrt(4) = 0.5,
    // so the weight on position 0 is exp(0.5)/(exp(0.5)+exp(0.25)) = 0.56218.
    let want = 0.562_176_9f32;
    assert!(
        (got[0] - want).abs() < 1e-4,
        "the first head's weight on position 0 must be {want}; got {}. `%` \
         makes the scale 1.0 and `*` makes it 2.0",
        got[0]
    );
}

/// The dropout-guard boundary, which IS reachable in f32.
///
/// After computing `dropout_scale`, the code skips the multiply when
/// `|scale - 1.0| < f32::EPSILON`. Relaxing `<` to `<=` or `==` takes the skip
/// at exact equality instead of the multiply, and `dropout_p = f32::EPSILON`
/// lands exactly there: `1/(1 - EPSILON) - 1` is bit-for-bit `f32::EPSILON`
/// (verified in Rust, not assumed).
///
/// At that point `scale` is `1.0000001`, so multiplying the output by it
/// changes the low bit. The original (`<` false there) multiplies; `<=` and
/// `==` skip and return 1.0 exactly.
#[test]
fn test_flash_attention_v3_dropout_guard_boundary() -> Result<()> {
    use candle_core::Tensor;

    let (batch, heads, seq, dim) = (1usize, 1usize, 2usize, 4usize);
    let make = |p: f32| {
        FlashAttentionV3::new(FlashAttentionV3Config {
            num_heads: heads,
            head_dim: dim,
            dropout_p: p,
            causal: false,
            window_size: None,
        })
    };

    let q = Tensor::ones((batch, heads, seq, dim), candle_core::DType::F32, DEVICE)?;
    let k = q.clone();
    let v = q.clone();

    let out = make(f32::EPSILON).forward(&q, &k, &v)?;
    let got: Vec<f32> = out.flatten_all()?.to_vec1()?;

    // Attention output is exactly 1.0 (uniform weights over identical values).
    // Multiplying by 1.0000001 gives 1.0000001; skipping the multiply gives 1.0.
    assert!(
        got[0] > 1.0,
        "at |dropout_scale - 1| == EPSILON the guard must be FALSE, so the \
         multiply happens and the output exceeds 1.0; got {}. A `<=` or `==` \
         rewrite skips the multiply and returns exactly 1.0",
        got[0]
    );
    Ok(())
}
