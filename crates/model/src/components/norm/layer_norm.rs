#![allow(clippy::module_name_repetitions)]
//! `LayerNorm` implementation with weight and bias.

use candle_core::{Module, Result, Tensor};
use candle_nn::LayerNorm;

#[derive(Debug)]
/// `LnLayerNorm`. See the type definition for fields and behavior.
pub struct LnLayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LnLayerNorm {
    /// Construct a new `LnLayerNorm` from pre-loaded weight, bias, and epsilon.
    #[must_use]
    pub const fn new(weight: Tensor, bias: Tensor, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    /// Run the layer forward pass over the input.
    /// # Errors
    ///
    /// Returns `Err` if any tensor operation fails (shape mismatch, out-of-memory, dtype incompatibility, or kernel error).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims();

        if dims.len() == 3 {
            let (batch, seq, hidden) = x.dims3()?;
            let x = x.reshape((batch * seq, hidden))?;
            let norm = LayerNorm::new(self.weight.clone(), self.bias.clone(), self.eps);
            let x = norm.forward(&x)?;
            x.reshape((batch, seq, hidden))
        } else {
            let norm = LayerNorm::new(self.weight.clone(), self.bias.clone(), self.eps);
            norm.forward(x)
        }
    }
}

impl Module for LnLayerNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Self::forward(self, xs)
    }
}

/// Run the operation (see signature for params and return type).
/// # Errors
///
/// Returns `Err` if the operation fails.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    let dims = x.dims();

    if dims.len() == 3 {
        let (batch, seq, hidden) = x.dims3()?;
        let x = x.reshape((batch * seq, hidden))?;
        let norm = LayerNorm::new(weight.clone(), bias.clone(), eps);
        let x = norm.forward(&x)?;
        x.reshape((batch, seq, hidden))
    } else {
        let norm = LayerNorm::new(weight.clone(), bias.clone(), eps);
        norm.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn test_layer_norm_shape_preserved() {
        let weight = Tensor::ones((32,), DType::F32, &candle_core::Device::Cpu).unwrap();
        let bias = Tensor::zeros((32,), DType::F32, &candle_core::Device::Cpu).unwrap();
        let ln = LnLayerNorm::new(weight, bias, 1e-6);

        let input = Tensor::ones((2, 10, 32), DType::F32, &candle_core::Device::Cpu).unwrap();
        let output = ln.forward(&input).unwrap();

        assert_eq!(output.dims(), &[2, 10, 32]);
    }

    /// LayerNorm's VALUES, on a row with non-zero variance.
    ///
    /// The shape test above feeds all-ones, so `mean == 1`, `variance == 0`,
    /// and every output is 0 whatever the eps does — it cannot see
    /// `variance + eps` rewritten to `*` or `/`. A ramp has both a mean and a
    /// spread to check.
    #[test]
    fn test_layer_norm_values_on_a_ramp() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones((4,), DType::F32, &device).unwrap();
        let bias = Tensor::zeros((4,), DType::F32, &device).unwrap();
        let ln = LnLayerNorm::new(weight, bias, 1e-5);

        let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], &[1, 1, 4], &device).unwrap();
        let out: Vec<f32> = ln
            .forward(&input)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        // mean 2.5, variance 1.25 -> (x - 2.5) / sqrt(1.25 + 1e-5).
        let expected = [-1.341_641f32, -0.447_214, 0.447_214, 1.341_641];
        for (got, want) in out.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-4,
                "LayerNorm of [1,2,3,4] must be {expected:?}; got {out:?}. \
                 A product or quotient instead of a sum in `variance + eps` \
                 scales these to ~424"
            );
        }
    }

    /// The 3-D branch must be taken for 3-D input and skipped otherwise.
    ///
    /// `if dims.len() == 3` relaxed to `!=` sends 2-D input down the reshape
    /// path (which then fails on `dims3`) and 3-D input down the direct one.
    ///
    /// The reshape is `(batch * seq, hidden)`. This fixture uses 2x3x4: the
    /// product is 6, the sum 5, the quotient 0, so all three spellings differ.
    /// A 2x1x4 fixture would let `+` and `/` through (`1` and `1`). The 2-D
    /// view is `[6, 4]` over the SAME 24 values, so the two paths normalise
    /// identical rows and their outputs can be compared element by element.
    #[test]
    fn test_layer_norm_handles_both_2d_and_3d() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones((4,), DType::F32, &device).unwrap();
        let bias = Tensor::zeros((4,), DType::F32, &device).unwrap();
        let ln = LnLayerNorm::new(weight, bias, 1e-5);

        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();

        let two_d = Tensor::from_vec(data.clone(), &[6, 4], &device).unwrap();
        let out_2d = ln.forward(&two_d).expect("2-D input must normalise");
        assert_eq!(out_2d.dims(), &[6, 4]);

        let three_d = Tensor::from_vec(data, &[2, 3, 4], &device).unwrap();
        let out_3d = ln.forward(&three_d).expect("3-D input must normalise");
        assert_eq!(out_3d.dims(), &[2, 3, 4]);

        let a: Vec<f32> = out_2d.flatten_all().unwrap().to_vec1().unwrap();
        let b: Vec<f32> = out_3d.flatten_all().unwrap().to_vec1().unwrap();
        let close = a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5);
        assert!(
            close,
            "2-D and 3-D paths must agree on identical data; got {a:?} vs {b:?}"
        );
    }

    /// The FREE function `layer_norm` is a second copy of the same logic.
    ///
    /// `LnLayerNorm::forward` (line 27) and `layer_norm` (line 52) each carry
    /// their own `if dims.len() == 3 { reshape((batch * seq, hidden)) }` block.
    /// A test that only calls the method leaves the free function's copy
    /// completely uncovered — which is why its `==` and `*` rewrites survived
    /// while the method's equivalents were killed.
    #[test]
    fn test_free_layer_norm_matches_the_method() {
        let device = candle_core::Device::Cpu;
        let weight = Tensor::ones((4,), DType::F32, &device).unwrap();
        let bias = Tensor::zeros((4,), DType::F32, &device).unwrap();

        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let three_d = Tensor::from_vec(data, &[2, 3, 4], &device).unwrap();

        let method_out: Vec<f32> = LnLayerNorm::new(weight.clone(), bias.clone(), 1e-5)
            .forward(&three_d)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        let free_out: Vec<f32> = layer_norm(&three_d, &weight, &bias, 1e-5)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();

        assert_eq!(
            method_out, free_out,
            "the free function must behave exactly like the method; they are \
             meant to be the same computation"
        );

        // The 2-D arm of the free function too, so its `==` is exercised in
        // both directions.
        let two_d =
            Tensor::from_vec((0..24).map(|i| i as f32).collect(), &[6, 4], &device).unwrap();
        let out_2d = layer_norm(&two_d, &weight, &bias, 1e-5).unwrap();
        assert_eq!(out_2d.dims(), &[6, 4]);
    }
}
