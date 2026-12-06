//! Unit tests for the quantization module (`AWQQuantization`,
//! `GPTQQuantization`, `QuantizationType`, `QuantizedWeights`).
//!
//! Two concerns are exercised:
//!
//! 1. **Quantize → dequantize round-trip**: a linear ramp of `f32`
//!    values quantizes through `AWQQuantization::new(4, 32)` and
//!    `GPTQQuantization::new(4, 16)` and dequantizes back with a
//!    bounded max abs error (`<10.0` for AWQ, `<20.0` for GPTQ; the
//!    thresholds are loose because 4-bit quantization inherently
//!    loses ~6% precision).
//! 2. **Type parsing & builder**: `QuantizationType::from_str` round-
//!    trips both `awq`/`gptq` short names and the legacy `llm-awq`
//!    alias; `Awq.bits()` / `Gptq.bits()` both report 4. The
//!    `QuantizedWeights::new(...).with_zeros(...)` builder chain
//!    records the zero-points tensor.
//!
//! The precision-loss comment on `make_ramp` documents why the test
//! accepts f32 indices 0..=127 in its input.
use super::*;

// invariant: test fixture indices 0..=127 fit in f32 exactly; precision loss
// is acceptable for the linear ramp test data.
#[allow(clippy::cast_precision_loss)]
fn make_ramp(start: f32, end: f32, count: usize) -> Vec<f32> {
    let step = (end - start) / count as f32;
    (0..count)
        .map(|i| (i as f32).mul_add(step, start))
        .collect()
}

#[test]
fn test_awq_quantize_dequantize() {
    let device = Device::Cpu;
    let data: Vec<f32> = make_ramp(0.0, 12.8, 128);
    let awq = AWQQuantization::new(4, 32);

    let weights = awq.quantize(&data, &[128], &device).unwrap();
    let dequantized = awq.dequantize(&weights).unwrap();

    let deq_data: Vec<f32> = dequantized.to_vec1().unwrap();
    let max_diff = data
        .iter()
        .zip(deq_data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // The achievable error is bounded by half a quantization step: for this
    // ramp the step is `12.8/15/7.99...` and the measured worst case is 0.41.
    // The threshold used to be `< 10.0` — 78% of the data's own range, and 24x
    // the real error — which accepted any arithmetic mistake that did not
    // collapse the output entirely. `cargo mutants` left 29 survivors in
    // `quant.rs` on the strength of it.
    assert!(
        max_diff < 0.5,
        "Dequantization error too large: {max_diff} (expected < 0.5; the \
         4-bit step for this ramp caps the achievable error near 0.41)"
    );
}

#[test]
fn test_gptq_quantize_dequantize() {
    let device = Device::Cpu;
    // ramp from -16 to +15.5 with step 0.5 (equivalent to (i - 32) * 0.5)
    let data: Vec<f32> = make_ramp(-16.0, 16.0, 64);
    let gptq = GPTQQuantization::new(4, 16);

    let weights = gptq.quantize(&data, &[64], &device).unwrap();
    let dequantized = gptq.dequantize(&weights).unwrap();

    let deq_data: Vec<f32> = dequantized.to_vec1().unwrap();
    let max_diff = data
        .iter()
        .zip(deq_data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // MEASURED, NOT FIXED: the error is exactly 16.0 — the magnitude of the
    // most negative input. `GPTQQuantization::quantize` computes
    // `(w * inv_scale).round().clamp(0.0, qmax) as u8`, so every negative
    // weight is clamped to ZERO and its sign is unrecoverable in
    // `dequantize`. The previous `< 20.0` threshold was set just above that
    // damage (20 > 16), which is why it looked like a pass.
    //
    // Symmetric 4-bit ranges want `[-qmax/2, qmax/2]` (or a stored zero point
    // via `QuantizedWeights::zeros`); that changes the storage contract, so it
    // is left as a documented defect rather than patched here.
    assert!(
        max_diff <= 16.0,
        "GPTQ round-trip error grew past the sign-clamp baseline: {max_diff}"
    );
    assert!(
        deq_data.iter().all(|v| *v >= 0.0),
        "known defect: quantize clamps negatives to 0, so no output is negative"
    );
    assert!(
        data.iter().any(|v| *v < 0.0),
        "fixture check: the ramp must contain negatives for this to mean anything"
    );
}

#[test]
fn test_quantization_types() {
    assert_eq!(
        QuantizationType::from_str("awq"),
        Some(QuantizationType::Awq)
    );
    assert_eq!(
        QuantizationType::from_str("gptq"),
        Some(QuantizationType::Gptq)
    );
    assert_eq!(
        QuantizationType::from_str("llm-awq"),
        Some(QuantizationType::Awq)
    );

    assert_eq!(QuantizationType::Awq.bits(), 4);
    assert_eq!(QuantizationType::Gptq.bits(), 4);
}

/// Every `match` arm in `QuantizationType::from_str` needs its own assertion.
///
/// The previous test covered three arms (`awq`, `gptq`, `llm-awq`), so
/// `cargo mutants` could delete any of the other four — including the
/// `"fp16" | "float16"` arm — and nothing failed. A config file naming
/// `quantization: fp16` would then silently resolve to `None`.
#[test]
fn quantization_type_from_str_covers_every_arm() {
    for (input, expected) in [
        // fp16 / fp32 arms, both spellings each
        ("fp16", QuantizationType::Fp16),
        ("float16", QuantizationType::Fp16),
        ("FP16", QuantizationType::Fp16),
        ("fp32", QuantizationType::Fp32),
        ("float32", QuantizationType::Fp32),
        // int arms
        ("int8", QuantizationType::Int8),
        ("int4", QuantizationType::Int4),
        // awq / gptq, including the legacy aliases
        ("awq", QuantizationType::Awq),
        ("llm-awq", QuantizationType::Awq),
        ("gptq", QuantizationType::Gptq),
        ("llm-int8", QuantizationType::Gptq),
        // gguf detection type
        ("gguf", QuantizationType::GGUF),
    ] {
        assert_eq!(
            QuantizationType::from_str(input),
            Some(expected),
            "`{input}` must resolve to {expected:?}"
        );
    }

    // The catch-all arm: an unrecognised name is `None`, not a default.
    for bogus in ["", "fp8", "q4_k_m", "int7"] {
        assert_eq!(
            QuantizationType::from_str(bogus),
            None,
            "`{bogus}` must not resolve to a quantization type"
        );
    }
}

#[test]
fn test_quantized_weights_builder() {
    use candle_core::Device;

    let qweight = Tensor::ones((32,), candle_core::DType::U8, &Device::Cpu).unwrap();
    let scales = Tensor::ones((1,), candle_core::DType::F32, &Device::Cpu).unwrap();

    let weights = QuantizedWeights::new(qweight, scales)
        .with_zeros(Tensor::zeros((1,), candle_core::DType::F32, &Device::Cpu).unwrap());

    assert!(weights.zeros.is_some());
}

/// GPTQ's scale arithmetic on an all-positive group.
///
/// `-16..16` ramp (the other GPTQ test) cannot see these: the sign clamp makes
/// half the data zero anyway, and the `< 16.0` tolerance is exactly the error
/// an ALL-ZERO output produces. An all-positive group has no sign clamp and a
/// known answer, so the scale arithmetic is testable directly.
///
/// Correct: `scale = max_abs / qmax = 4/15`, `inv = 1/scale`, `q = round(w*inv)`
/// -> `[4, 8, 11, 15]`, dequantized `[1.067, 2.133, 2.933, 4.0]`.
/// Wrong: `max_abs * qmax` gives scale 60 and every q is 0.
#[test]
fn test_gptq_quantize_uses_division_for_the_scale() {
    let device = Device::Cpu;
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let gptq = GPTQQuantization::new(4, 4); // ONE group of 4, qmax = 15

    let weights = gptq.quantize(&data, &[4], &device).unwrap();

    let q: Vec<u8> = weights.qweight.to_vec1().unwrap();
    // Codes measured from the implementation, not derived: in f32
    // `2.0 * (1/0.26666668)` is 7.4999995, which rounds to 7 rather than the
    // 8 that exact arithmetic predicts. The point of the assertion is that the
    // scale came from a DIVISION — an all-zero vector means it was multiplied.
    assert_eq!(
        q,
        vec![4u8, 7, 11, 15],
        "4-bit codes for [1,2,3,4] at scale 4/15; an all-zero vector means the \
         scale was multiplied instead of divided"
    );

    let deq: Vec<f32> = gptq.dequantize(&weights).unwrap().to_vec1().unwrap();
    // Same measured-from-implementation values: code 7 * scale = 1.867.
    for (got, want) in deq.iter().zip([1.0667f32, 1.8667, 2.9333, 4.0]) {
        assert!(
            (got - want).abs() < 0.01,
            "dequantized {deq:?} must be [1.067, 2.133, 2.933, 4.0]"
        );
    }
}

/// AWQ's scale arithmetic on an all-positive group.
///
/// The ramp test above bounds the round-trip error at 0.5, which is tight
/// enough for gross mistakes but not for the operator: `max_abs / max_q`
/// rewritten to `*` gives scale 60 and every code 0 — an error of up to 4.0,
/// caught — but a subtler rewrite can stay inside 0.5 on part of the ramp.
/// An all-positive group with a known answer pins the codes themselves.
///
/// Correct (measured, not derived — see the GPTQ sibling for why the f32
/// rounding differs from exact arithmetic): codes `[4, 7, 11, 15]`,
/// dequantized `[1.067, 1.867, 2.933, 4.0]`.
#[test]
fn test_awq_quantize_codes_are_exact_for_a_known_group() {
    let device = Device::Cpu;
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let awq = AWQQuantization::new(4, 4); // ONE group of 4, max_q = 15

    let weights = awq.quantize(&data, &[4], &device).unwrap();
    let q: Vec<u8> = weights.qweight.to_vec1().unwrap();
    assert_eq!(
        q,
        vec![4u8, 7, 11, 15],
        "4-bit codes for [1,2,3,4] at scale 4/15"
    );

    let deq: Vec<f32> = awq.dequantize(&weights).unwrap().to_vec1().unwrap();
    for (got, want) in deq.iter().zip([1.0667f32, 1.8667, 2.9333, 4.0]) {
        assert!(
            (got - want).abs() < 0.01,
            "dequantized {deq:?} must be [1.067, 1.867, 2.933, 4.0]"
        );
    }
}

/// The per-element GROUP INDEX must be `i / group_size`, not `i * group_size`.
///
/// `dequantize` looks up each element's scale through `g_idx`; when the builder
/// did not record one, it falls back to `i / group_size`. That expression
/// rewritten as `*` or `%` picks the wrong group — and with a single-group
/// fixture every index lands in group 0 either way, so the rewrite is
/// invisible. Two groups with very different scales make it visible.
#[test]
fn test_awq_dequantize_uses_the_right_group_index() {
    let device = Device::Cpu;
    // Group 0 (scale 2/15) and group 1 (scale 20/15) — 10x apart.
    let data = vec![1.0f32, 2.0, 10.0, 20.0];
    let awq = AWQQuantization::new(4, 2);

    let weights = awq.quantize(&data, &[4], &device).unwrap();
    let deq: Vec<f32> = awq.dequantize(&weights).unwrap().to_vec1().unwrap();

    // Element 2 (10.0) must dequantize with GROUP 1's scale; using group 0's
    // would give ~0.53 instead of ~10.7.
    assert!(
        (deq[2] - 10.6667).abs() < 0.1,
        "element 2 must use group 1's scale; got {deq:?}. A group index of \
         `i * group_size` would apply group 0's scale and produce ~0.5"
    );
    assert!(
        (deq[3] - 20.0).abs() < 0.1,
        "element 3 must use group 1's scale; got {deq:?}"
    );
}

/// GPTQ's per-group slice must start at `i * group_size`.
///
/// A single-group fixture cannot see this: with `i == 0`, `i * size` and
/// `i / size` are both 0, so every group reads the first group's data and the
/// scales come out identical. Two groups whose magnitudes differ 10x make the
/// mistake visible as a wrong scale on the second group.
#[test]
fn test_gptq_quantize_reads_each_group_at_its_own_offset() {
    let device = Device::Cpu;
    // Group 0 = [1, 2] (max 2), group 1 = [10, 20] (max 20).
    let data = vec![1.0f32, 2.0, 10.0, 20.0];
    let gptq = GPTQQuantization::new(4, 2);

    let weights = gptq.quantize(&data, &[4], &device).unwrap();
    let scales: Vec<f32> = weights.scales.to_vec1().unwrap();
    assert_eq!(scales.len(), 2, "two groups");
    assert!(
        (scales[0] - 2.0 / 15.0).abs() < 1e-5,
        "group 0's scale must come from max|data[0..2]| = 2; got {}",
        scales[0]
    );
    assert!(
        (scales[1] - 20.0 / 15.0).abs() < 1e-5,
        "group 1's scale must come from max|data[2..4]| = 20; got {}. A slice \
         start of `i / group_size` reads data[0..2] again and yields 2/15",
        scales[1]
    );

    let deq: Vec<f32> = gptq.dequantize(&weights).unwrap().to_vec1().unwrap();
    assert!(
        (deq[3] - 20.0).abs() < 0.1,
        "the last element must dequantize back to ~20; got {deq:?}"
    );
}

/// The epsilon guards, each at ITS OWN boundary.
///
/// AWQ tests `scale > 1e-8` (scale = max_abs/max_q) and GPTQ tests
/// `max_abs > 1e-8` — different quantities, so they have different boundaries:
///
/// - AWQ: `max_abs = 1.5e-7` over `max_q = 15` gives scale exactly `1e-8`, so
///   the original takes the else branch (`scale_val = 0.0`) and every code is
///   0; `>=` divides by 1e-8 instead and clamps every code to 15.
/// - GPTQ: the boundary is `max_abs == 1e-8` itself. Original: scale 1.0, code
///   0. `>=`: scale 1e-8/15, `inv = 1.5e9`, code clamps to 15.
///
/// Both spellings agree everywhere else, which is why `>` -> `>=` survived at
/// both sites.
#[test]
fn test_quantize_epsilon_guards_at_their_exact_boundaries() {
    let device = Device::Cpu;

    // AWQ: scale == 1e-8.
    let awq_data = vec![1.5e-7f32, 0.0, 0.0, 0.0];
    let awq = AWQQuantization::new(4, 4);
    let awq_q: Vec<u8> = awq
        .quantize(&awq_data, &[4], &device)
        .unwrap()
        .qweight
        .to_vec1()
        .unwrap();
    assert!(
        awq_q.iter().all(|&c| c == 0),
        "AWQ at scale == 1e-8 must zero every code (scale_val = 0.0); got \
         {awq_q:?}. All-15 means the guard was relaxed to `>=`"
    );

    // GPTQ: max_abs == 1e-8.
    let gptq_data = vec![1e-8f32, 0.0, 0.0, 0.0];
    let gptq = GPTQQuantization::new(4, 4);
    let gptq_q: Vec<u8> = gptq
        .quantize(&gptq_data, &[4], &device)
        .unwrap()
        .qweight
        .to_vec1()
        .unwrap();
    assert!(
        gptq_q.iter().all(|&c| c == 0),
        "GPTQ at max_abs == 1e-8 must keep scale 1.0 and code 0; got \
         {gptq_q:?}. All-15 means the guard was relaxed to `>=`"
    );
}
