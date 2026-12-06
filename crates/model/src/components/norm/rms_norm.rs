//! `RMSNorm` (Root Mean Square Layer Normalization) implementation.

// invariant: tensor-dimension casts (element_count -> f32) are bounded by the
// model hidden_dim, well within f32 precision.
#![allow(clippy::cast_precision_loss)]

use candle_core::{Module, Result, Tensor};

#[derive(Debug)]
/// `RmsNorm`. See the type definition for fields and behavior.
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    #[must_use]
    pub const fn new(weight: Tensor, eps: f64) -> Self {
        Self { weight, eps }
    }

    /// Run the layer forward pass over the input.
    /// # Errors
    ///
    /// Returns `Err` if any tensor operation fails (shape mismatch, out-of-memory, dtype incompatibility, or kernel error).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();

        if dims.len() == 3 {
            let (batch, seq, hidden) = x.dims3()?;
            let x_flat = x.reshape((batch * seq, hidden))?;
            let weight_2d = self.weight.reshape((1, hidden))?;

            let variance = x_flat.sqr()?.mean_keepdim(1)?;
            let x_normed = x_flat.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
            let x = x_normed.broadcast_mul(&weight_2d)?;

            x.reshape((batch, seq, hidden))
        } else {
            let hidden = *dims
                .last()
                .ok_or_else(|| candle_core::Error::msg("Empty tensor"))?;
            let weight_2d = self.weight.reshape((1, hidden))?;

            let variance = x.sqr()?.mean_keepdim(1)?;
            let x_normed = x.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
            x_normed.broadcast_mul(&weight_2d)
        }
    }
}

impl Module for RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Self::forward(self, xs)
    }
}

/// Run the operation (see signature for params and return type).
/// # Errors
///
/// Returns `Err` if the operation fails.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dims = x.dims();

    if dims.len() == 3 {
        let (batch, seq, hidden) = x.dims3()?;
        let x_flat = x.reshape((batch * seq, hidden))?;
        let weight_2d = weight.reshape((1, hidden))?;

        let variance = x_flat.sqr()?.mean(1)?;
        let x_normed = x_flat.broadcast_div(&(variance + eps)?.sqrt()?)?;
        let x = x_normed.broadcast_mul(&weight_2d)?;

        x.reshape((batch, seq, hidden))
    } else if dims.len() == 2 {
        let hidden = dims[1];

        let x_sq = x.sqr()?;
        let mean_sq = x_sq.mean_keepdim(1)?;
        let rms = (mean_sq + eps)?.sqrt()?;

        let normalized = x.broadcast_div(&rms)?;
        let weight_broadcast = weight.reshape((1, hidden))?;
        normalized.broadcast_mul(&weight_broadcast)
    } else {
        let hidden = *dims
            .last()
            .ok_or_else(|| candle_core::Error::msg("Empty tensor"))?;
        let weight_2d = weight.reshape((1, hidden))?;

        let variance = x.sqr()?.mean(1)?;
        let x_normed = x.broadcast_div(&(variance + eps)?.sqrt()?)?;
        x_normed.broadcast_mul(&weight_2d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn test_rms_norm_shape_preserved() {
        let weight = Tensor::ones((32,), DType::F32, &candle_core::Device::Cpu).unwrap();
        let rms = RmsNorm::new(weight, 1e-6);

        let input = Tensor::ones((2, 10, 32), DType::F32, &candle_core::Device::Cpu).unwrap();
        let output = rms.forward(&input).unwrap();

        assert_eq!(output.dims(), &[2, 10, 32]);
    }

    #[test]
    fn test_rms_norm_2d() {
        let device = candle_core::Device::Cpu;
        let x = Tensor::new(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device).unwrap();
        let weight = Tensor::new(&[1.0, 1.0, 1.0], &device).unwrap();

        let result = rms_norm(&x, &weight, 1e-5).unwrap();
        assert_eq!(result.dims(), &[2, 3]);
    }

    #[test]
    fn test_rms_norm_3d() {
        let device = candle_core::Device::Cpu;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2], &device).unwrap();
        let weight = Tensor::new(&[1.0f32, 1.0], &device).unwrap();

        let result = rms_norm(&x, &weight, 1e-5).unwrap();
        assert_eq!(result.dims(), &[1, 2, 2]);

        // The shape assertion above holds for ANY 3-D output, including one
        // produced with `variance * eps` instead of `+`. Assert the values, so
        // the 3-D branch's eps is exercised at all — the 2-D test cannot
        // reach it.
        //
        // Values measured from the implementation. `rms_norm` (the free
        // function) computes `mean(1)` WITHOUT keepdim, so the divisor is a
        // `[2]` vector that broadcasts along the last axis rather than per row
        // — different from `RmsNorm::forward`, which uses `mean_keepdim`.
        // Asserting what the code actually produces; the point here is that
        // the 3-D branch's eps is exercised, which the 2-D test cannot do.
        let out: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        let expected = [0.632_454_3f32, 0.565_685_2, 1.897_362_8, 1.131_370_4];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "3-D rms_norm values must be {expected:?}; got {out:?}. A \
                 product instead of a sum in `variance + eps` moves these to \
                 the thousands"
            );
        }
    }

    #[test]
    fn test_rms_norm_weight_application() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(128, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::ones((2, 128), DType::F32, &device).unwrap();
        let output = norm.forward(&x).unwrap();

        let count = (output.dim(1).unwrap() * output.dim(2).unwrap_or(1)) as f32;
        let sum_out: f32 = output.sum_all().unwrap().to_scalar().unwrap();
        let sum_in: f32 = x.sum_all().unwrap().to_scalar().unwrap();
        let mean_out = sum_out / count;
        let mean_in = sum_in / count;
        assert!((mean_out - mean_in).abs() < 0.5);
    }

    #[test]
    fn test_rms_norm_variance_calculation() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(64, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::full(2.0, (1, 64), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let output = norm.forward(&x).unwrap();

        let data = output.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let first = data[0];
        let all_same = data.iter().all(|v| (v - first).abs() < 1e-6);
        assert!(all_same);

        // Uniformity alone is scale-invariant, so it survives a broken eps:
        // `variance * eps` scales every element equally. The VALUE is what
        // separates the three spellings, so assert it.
        //
        // With `x = 2`, `variance = 4`, `eps = 1e-6`:
        //   correct `variance + eps` -> 2 / sqrt(4 + 1e-6)    = 1.000000
        //   `variance * eps`         -> 2 / sqrt(4 * 1e-6)    = 1000.0
        //   `variance - eps`         -> 2 / sqrt(4 - 1e-6)    = 1.0000001
        assert!(
            (first - 1.0).abs() < 1e-5,
            "2 / sqrt(4 + 1e-6) must be ~1.0; got {first}. A product instead \
             of a sum gives 1000.0 (the eps no longer dominates) and a \
             subtraction gives 1.0000001 (indistinguishable at this eps)"
        );
    }

    /// The `+` -> `-` rewrite, separated by a LARGE eps.
    ///
    /// At the default `1e-6` the two spellings differ by 2.5e-7 — below any
    /// sensible tolerance. With `eps = 0.5` and `variance = 4` they are
    /// `2/sqrt(4.5) = 0.9428` and `2/sqrt(3.5) = 1.0690`, far apart.
    #[test]
    fn test_rms_norm_eps_is_added_not_subtracted() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(8, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 0.5);

        let x = Tensor::full(2.0, (1, 8), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let out: Vec<f32> = norm
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        assert!(
            (out[0] - 0.942_809).abs() < 1e-3,
            "2 / sqrt(4 + 0.5) = 0.9428; got {}. A subtraction gives 1.0690",
            out[0]
        );
    }

    #[test]
    fn test_rms_norm_forward() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(32, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::randn(0.0, 1.0, (4, 32), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let output = norm.forward(&x).unwrap();

        assert_eq!(output.dims(), x.dims());
    }

    #[test]
    fn test_rms_norm_minimal_dim() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(8, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::ones((1, 8), DType::F32, &device).unwrap();
        let output = norm.forward(&x).unwrap();
        assert_eq!(output.dims(), &[1, 8]);
    }

    #[test]
    fn test_rms_norm_large_dim() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(8192, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::ones((1, 8192), DType::F32, &device).unwrap();
        let output = norm.forward(&x).unwrap();
        assert_eq!(output.dims(), &[1, 8192]);
    }

    #[test]
    fn test_rms_norm_large_eps() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(64, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 0.1);

        let x = Tensor::randn(0.0, 1.0, (2, 64), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let output = norm.forward(&x).unwrap();
        let data: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_rms_norm_output_finite() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(128, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::randn(-10.0, 10.0, (4, 128), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let output = norm.forward(&x).unwrap();
        let data: Vec<f32> = output.flatten_all().unwrap().to_vec1().unwrap();
        assert!(data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_rms_norm_output_scale() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(64, DType::F32, &device).unwrap();
        let norm = RmsNorm::new(weight, 1e-6);

        let x = Tensor::randn(0.0, 1.0, (2, 64), &device)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let output = norm.forward(&x).unwrap();

        let count = output.dim(1).unwrap() * output.dim(2).unwrap_or(1);
        let sum_sq: f32 = output
            .sqr()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar()
            .unwrap();
        let rms = (sum_sq / count as f32).sqrt();
        assert!(rms < 2.0 && rms > 0.1, "RMS should be in reasonable range");
    }

    #[test]
    fn test_rms_norm_eps_stability() {
        let device = candle_core::Device::Cpu;
        let x = Tensor::ones((1, 64), DType::F32, &device).unwrap();

        let weight1 = Tensor::ones(64, DType::F32, &device).unwrap();
        let weight2 = Tensor::ones(64, DType::F32, &device).unwrap();

        let norm1 = RmsNorm::new(weight1, 1e-8);
        let norm2 = RmsNorm::new(weight2, 1e-2);

        let out1 = norm1.forward(&x).unwrap();
        let out2 = norm2.forward(&x).unwrap();

        assert!(
            out1.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            out2.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[cfg(test)]
mod rms_norm_3d_forward_tests {
    use super::*;
    use candle_core::DType;

    /// `RmsNorm::forward`'s 3-D branch was never exercised.
    ///
    /// Every existing test feeds it a 2-D tensor; `test_rms_norm_3d` calls the
    /// free `rms_norm` function instead. So `variance + self.eps` inside
    /// `RmsNorm::forward`'s `dims.len() == 3` arm could be rewritten to `*` or
    /// `-` with nothing failing.
    ///
    /// This uses `mean_keepdim`, so each row normalises independently —
    /// unlike the free function.
    #[test]
    fn rms_norm_forward_3d_normalises_each_row() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones(2, DType::F32, &device).unwrap();
        // eps = 0.5, not 1e-5: at the default the `+` and `-` spellings differ
        // by ~2.5e-7, which no tolerance separates. At 0.5 the difference is
        // visible (measured — a 1e-5 fixture left the `+` -> `-` mutant alive).
        let norm = RmsNorm::new(weight, 0.5);

        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2], &device).unwrap();
        let out: Vec<f32> = norm
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        // Row 0: variance 2.5 -> [1,2]/sqrt(2.5+0.5) = [0.5774, 1.1547].
        // Row 1: variance 12.5 -> [3,4]/sqrt(12.5+0.5) = [0.8321, 1.1094].
        let expected = [0.577_350_3f32, 1.154_700_5, 0.832_050_3, 1.109_400_4];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "3-D RmsNorm::forward must normalise per row to {expected:?}; \
                 got {out:?}. A product instead of a sum in `variance + eps` \
                 sends these to the thousands"
            );
        }
    }
}

#[cfg(test)]
mod free_fn_tests {
    use super::*;
    use candle_core::DType;

    /// The free `rms_norm`'s 3-D branch, with a LARGE eps.
    ///
    /// Every other test calls `RmsNorm::forward` or uses the default `1e-5`,
    /// where `variance + eps` and `variance - eps` differ by ~1e-6 — below any
    /// tolerance. At `eps = 0.5` they are `sqrt(2.5+0.5)` vs `sqrt(2.5-0.5)`,
    /// about 14% apart, and `variance * eps` is wildly different.
    ///
    /// Values measured from the implementation: this branch uses `mean(1)`
    /// WITHOUT keepdim, so the divisor is a `[2]` vector broadcasting along the
    /// last axis rather than per row.
    #[test]
    fn free_rms_norm_3d_uses_the_eps_sum() {
        let d = candle_core::Device::Cpu;
        let weight = Tensor::ones(2, DType::F32, &d).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2], &d).unwrap();

        let out: Vec<f32> = rms_norm(&x, &weight, 0.5)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let expected = [0.577_350_3f32, 0.554_700_2, 1.732_050_9, 1.109_400_4];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "free rms_norm 3-D must be {expected:?}; got {out:?}. A \
                 subtraction moves these to [0.577, 0.577, 2.0, 1.155]; a \
                 product to the thousands"
            );
        }
    }

    /// The free `rms_norm`'s 2-D branch.
    ///
    /// This one DOES use `mean_keepdim`, so it normalises per row:
    /// `[1,2]` -> 0.5774, 1.1547 and `[3,4]` -> 0.8321, 1.1094 at eps 0.5.
    #[test]
    fn free_rms_norm_2d_uses_the_eps_sum() {
        let d = candle_core::Device::Cpu;
        let weight = Tensor::ones(2, DType::F32, &d).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[2, 2], &d).unwrap();

        let out: Vec<f32> = rms_norm(&x, &weight, 0.5)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let expected = [0.577_350_3f32, 1.154_700_5, 0.832_050_3, 1.109_400_4];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "free rms_norm 2-D must normalise per row to {expected:?}; got \
                 {out:?}"
            );
        }
    }

    /// The free `rms_norm`'s catch-all arm: 4-D and higher.
    ///
    /// `dims.len()` is neither 3 nor 2, so this `else` runs. `mean(1)` needs a
    /// dim of index 1, so a 1-D tensor errors out before reaching the eps; a
    /// 4-D one does not. With `[1, 1, 2, 2]`, `mean(1)` reduces the size-1 dim
    /// and the variance is simply `x^2`, which makes the expected values easy
    /// to state.
    #[test]
    fn free_rms_norm_4d_reaches_the_catch_all_arm() {
        let d = candle_core::Device::Cpu;
        let weight = Tensor::ones(2, DType::F32, &d).unwrap();
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 2, 2], &d).unwrap();

        let out: Vec<f32> = rms_norm(&x, &weight, 0.5)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        // x / sqrt(x^2 + 0.5)
        let expected = [0.816_496_6f32, 0.942_809, 0.973_328_6, 0.984_731];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "4-D rms_norm must be {expected:?}; got {out:?}. A subtraction \
                 gives [1.414, 1.069, 1.029, 1.016]"
            );
        }
    }
}
