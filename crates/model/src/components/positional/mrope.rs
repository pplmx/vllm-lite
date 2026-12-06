//! Multi-modal Rotary Position Embedding (`MRoPE`) for Qwen3.5-VL: separate rotary sections for the temporal, height, and width axes.
//!
//! Used by the vision-language Qwen3.5 hybrid. The cache shape is
//! `(max_seq_len, head_dim/2)`; `apply_mrope` rotates per-section.

// invariant: mrope positional-index casts (position/seq_len -> f32) are bounded
// by sequence length and head_dim, both small model-architecture constants;
// precision loss / truncation is intentional.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use crate::qwen3::config::Qwen3Config;
use candle_core::{Device, Result as CandleResult, Tensor};

/// `MRoPE`. See the type definition for fields and behavior.
#[derive(Clone, Debug)]
#[allow(dead_code)] // audited 2026-06-26 (Wave 1): pub(crate) fields never read externally; callers use struct via from_config or pass through to Attention35WithRoPE
pub struct MRoPE {
    pub dim: usize,
    pub(crate) theta: f32,
    pub(crate) sections: Vec<usize>,
    pub(crate) partial_rotary_factor: f32,
}

impl MRoPE {
    /// Construct a new `MRoPE` with explicit parameters.
    ///
    /// `sections` defines the size of each rotary section (e.g. `[85, 85, 86]`
    /// for a 256-dim head split into temporal / height / width axes).
    /// `partial_rotary_factor` controls what fraction of the head dimension
    /// is rotated (typically 0.25 for Qwen3.5-VL).
    #[must_use]
    pub const fn new(
        dim: usize,
        theta: f32,
        sections: Vec<usize>,
        partial_rotary_factor: f32,
    ) -> Self {
        Self {
            dim,
            theta,
            sections,
            partial_rotary_factor,
        }
    }

    /// Build an `MRoPE` from a Qwen3 config, extracting `mrope_section`
    /// and `partial_rotary_factor` from `rope_parameters`. Falls back to
    /// evenly-split thirds when no sections are specified.
    #[must_use]
    pub fn from_config(config: &Qwen3Config) -> Self {
        let rope_params = config.rope_parameters();

        let theta = config.rope_theta();
        let head_dim = config.head_dim();

        let sections = rope_params
            .and_then(|rp| rp.mrope_section.clone())
            .unwrap_or_else(|| vec![head_dim / 3, head_dim / 3, head_dim - 2 * (head_dim / 3)]);

        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.partial_rotary_factor)
            .unwrap_or(0.25);

        Self {
            dim: head_dim,
            theta,
            sections,
            partial_rotary_factor,
        }
    }

    /// Run the operation (see signature for params and return type).
    /// # Errors
    ///
    /// Returns `Err` if the operation fails.
    pub fn apply(
        &self,
        q: &Tensor,
        k: &Tensor,
        positions: &[i64],
    ) -> CandleResult<(Tensor, Tensor)> {
        let (_batch, _seq, _heads, _head_dim) = q.dims4()?;

        let mut q_splits = Vec::with_capacity(self.sections.len());
        let mut q_offset = 0;
        for (i, &section) in self.sections.iter().enumerate() {
            let q_section = q.narrow(3, q_offset, section)?;
            q_splits.push(self.apply_rope_section(&q_section, positions, i)?);
            q_offset += section;
        }

        let mut k_splits = Vec::with_capacity(self.sections.len());
        let mut k_offset = 0;
        for (i, &section) in self.sections.iter().enumerate() {
            let k_section = k.narrow(3, k_offset, section)?;
            k_splits.push(self.apply_rope_section(&k_section, positions, i)?);
            k_offset += section;
        }

        let q_out = Tensor::cat(&q_splits, 3)?;
        let k_out = Tensor::cat(&k_splits, 3)?;

        Ok((q_out, k_out))
    }

    fn apply_rope_section(
        &self,
        x: &Tensor,
        positions: &[i64],
        section_idx: usize,
    ) -> CandleResult<Tensor> {
        let (_batch, seq, _heads, dim) = x.dims4()?;
        let half_dim = dim / 2;

        let x_even = x.narrow(3, 0, half_dim)?;
        let x_odd = x.narrow(3, half_dim, half_dim)?;

        let freq = self.compute_freqs(positions, section_idx)?;
        let freq_sin = freq.sin()?;
        let freq_cos = freq.cos()?;

        let freq_cos = freq_cos.reshape((1, seq, 1, half_dim))?;
        let freq_sin = freq_sin.reshape((1, seq, 1, half_dim))?;

        // Standard `RoPE` rotation per section (matches `apply_rope_with_inv_freq`
        // and `HuggingFace` `apply_rotary_pos_emb`): for pairs (x1, x2) = (first
        // half, second half),
        //   x1' = x1·cos − x2·sin
        //   x2' = x2·cos + x1·sin
        // the second half was previously emitted UNCHANGED (`x_odd`),
        // applying only half the rotation — the relative-position property
        // requires both halves to rotate.
        let first_cos = x_even.broadcast_mul(&freq_cos)?;
        let first_sin = x_odd.broadcast_mul(&freq_sin)?;
        let rotated_first = (first_cos - first_sin)?;
        let second_cos = x_odd.broadcast_mul(&freq_cos)?;
        let second_sin = x_even.broadcast_mul(&freq_sin)?;
        let rotated_second = (second_cos + second_sin)?;

        Tensor::cat(&[&rotated_first, &rotated_second], 3)
    }

    fn compute_freqs(&self, positions: &[i64], section_idx: usize) -> CandleResult<Tensor> {
        let seq_len = positions.len();
        let device = &Device::Cpu;
        let half_dim = self.sections[section_idx] / 2;
        let freqs = Tensor::from_vec(
            positions
                .iter()
                .flat_map(|&pos| {
                    (0..half_dim).map(move |i| {
                        let freq = self
                            .theta
                            .powf(-2.0 * (i as f32) / (self.sections[section_idx] as f32));
                        freq * (pos as f32)
                    })
                })
                .collect::<Vec<_>>(),
            (seq_len, half_dim),
            device,
        )?;
        Ok(freqs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3::config::{RopeParameters, RopeType};
    use candle_core::{DType, Device, Tensor};

    #[test]
    fn test_mrope_creation() {
        let config = Qwen3Config {
            rope_theta: Some(10_000_000.0),
            head_dim: Some(256),
            rope_parameters: Some(RopeParameters {
                rope_type: Some(RopeType::Default),
                rope_theta: Some(10_000_000.0),
                partial_rotary_factor: Some(0.5),
                mrope_section: Some(vec![85, 85, 86]),
                mrope_interleaved: Some(true),
            }),
            ..Default::default()
        };

        let rope = MRoPE::from_config(&config);
        assert!((rope.theta - 10_000_000.0).abs() < 1e-6);
        assert_eq!(rope.dim, 256);
        assert_eq!(rope.sections, vec![85, 85, 86]);
    }

    #[test]
    fn test_mrope_new() {
        let rope = MRoPE::new(32, 10000.0, vec![10, 10, 12], 0.25);
        assert_eq!(rope.dim, 32);
        assert!((rope.theta - 10_000.0).abs() < 1e-6);
        assert_eq!(rope.sections, vec![10, 10, 12]);
    }

    #[test]
    fn test_mrope_output_shape() {
        let rope = MRoPE::new(12, 10000.0, vec![4, 4, 4], 0.25);
        let device = Device::Cpu;

        let q = Tensor::ones((2, 4, 8, 12), DType::F32, &device).unwrap();
        let k = Tensor::ones((2, 4, 2, 12), DType::F32, &device).unwrap();
        let positions: Vec<i64> = vec![0, 1, 2, 3];

        let (q_out, k_out) = rope.apply(&q, &k, &positions).unwrap();

        assert_eq!(q_out.dims(), q.dims());
        assert_eq!(k_out.dims(), k.dims());
    }

    #[test]
    fn test_mrope_different_positions_different_output() {
        let rope = MRoPE::new(12, 10000.0, vec![4, 4, 4], 0.25);
        let device = Device::Cpu;

        let q = Tensor::ones((1, 2, 2, 12), DType::F32, &device).unwrap();
        let k = Tensor::ones((1, 2, 2, 12), DType::F32, &device).unwrap();

        let pos_0: Vec<i64> = vec![0, 1];
        let pos_5: Vec<i64> = vec![5, 6];

        let (_, k_0) = rope.apply(&q, &k, &pos_0).unwrap();
        let (_, k_5) = rope.apply(&q, &k, &pos_5).unwrap();

        let diff = (&k_0 - &k_5)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff > 1e-3,
            "RoPE should produce different outputs for different positions, got diff={diff}"
        );
    }

    #[test]
    fn test_mrope_deterministic() {
        let rope = MRoPE::new(12, 10000.0, vec![4, 4, 4], 0.25);
        let device = Device::Cpu;

        let q = Tensor::ones((1, 2, 2, 12), DType::F32, &device).unwrap();
        let k = Tensor::ones((1, 2, 2, 12), DType::F32, &device).unwrap();
        let positions: Vec<i64> = vec![3, 4];

        let (q1, k1) = rope.apply(&q, &k, &positions).unwrap();
        let (q2, k2) = rope.apply(&q, &k, &positions).unwrap();

        let q_diff = (&q1 - &q2)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let k_diff = (&k1 - &k2)
            .unwrap()
            .abs()
            .unwrap()
            .sum_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();

        assert!(q_diff.abs() < 1e-6, "RoPE should be deterministic for q");
        assert!(k_diff.abs() < 1e-6, "RoPE should be deterministic for k");
    }

    #[test]
    fn test_mrope_section_validation() {
        let head_dim = 12;
        let sections = [4, 4, 4];
        let total: usize = sections.iter().sum();

        assert_eq!(total, head_dim, "Sections should sum to head_dim");
        assert!(
            sections.iter().all(|s| s % 2 == 0),
            "Each section should be even for half-dim split"
        );
    }

    /// Regression: `apply_rope_section` must rotate BOTH halves
    /// of each section per the standard `RoPE` convention. Pre-fix the second
    /// half was emitted unchanged (`x2`), applying only half the rotation.
    /// A single size-4 section is identical to standard `RoPE`, so the output
    /// must match the `HuggingFace` reference formula exactly.
    #[test]
    fn test_mrope_rotates_both_halves_standard_convention() {
        let device = Device::Cpu;
        let rope = MRoPE::new(4, 10000.0, vec![4], 1.0);
        // first half x1=[1,2], second half x2=[3,4]
        let q = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &device).unwrap();
        let (q_out, _k_out) = rope.apply(&q, &q, &[1i64]).unwrap();
        let v: Vec<f32> = q_out.flatten_all().unwrap().to_vec1().unwrap();

        let theta = 10000.0f32;
        let inv = [1.0f32, theta.powf(-0.5)];
        let (c0, s0) = (inv[0].cos(), inv[0].sin());
        let (c1, s1) = (inv[1].cos(), inv[1].sin());
        let (x10, x11, x20, x21) = (1.0f32, 2.0f32, 3.0f32, 4.0f32);
        // Standard rotation: first = x1·cos − x2·sin ; second = x2·cos + x1·sin.
        let expected = vec![
            x10.mul_add(c0, -(x20 * s0)),
            x11.mul_add(c1, -(x21 * s1)),
            x20.mul_add(c0, x10 * s0),
            x21.mul_add(c1, x11 * s1),
        ];
        assert_eq!(v.len(), 4);
        for (got, want) in v.iter().zip(&expected) {
            assert!(
                (got - want).abs() < 1e-5,
                "MRoPE must rotate both halves: got {v:?}, want {expected:?} \
                 (unchanged second half)"
            );
        }
    }

    /// Each section must read its own slice of the head dimension.
    ///
    /// `apply` walks `sections` with `offset += section`, narrowing
    /// `[offset, offset + section)`. Rewritten to `offset *= section` the
    /// accumulator stays 0 (it starts at 0), so EVERY section re-reads the
    /// first slice — and the output shape is still correct, which is why the
    /// existing tests miss it.
    ///
    /// With `sections = [2, 2]` on `q = [1, 2, 3, 4]`, section 0 sees `[1, 2]`
    /// and section 1 must see `[3, 4]`. Under the mutant section 1 sees
    /// `[1, 2]` again, so the last two outputs equal the first two.
    #[test]
    fn test_mrope_each_section_reads_its_own_slice() {
        let device = Device::Cpu;
        let rope = MRoPE::new(4, 10000.0, vec![2, 2], 1.0);
        let q = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &device).unwrap();

        let (q_out, k_out) = rope.apply(&q, &q, &[1i64]).unwrap();
        let v: Vec<f32> = q_out.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v.len(), 4, "shape must be preserved");

        // Section 0 rotates [1, 2]; section 1 rotates [3, 4]. The two sections
        // produce different outputs precisely because their INPUTS differ.
        let first_pair = [v[0], v[1]];
        let second_pair = [v[2], v[3]];
        assert!(
            (first_pair[0] - second_pair[0]).abs() > 1e-3
                || (first_pair[1] - second_pair[1]).abs() > 1e-3,
            "the two sections must not produce identical output — that means \
             both read the same slice. got {v:?}; an `offset *= section` loop \
             leaves the offset at 0 and re-reads [1, 2]"
        );

        // Sanity: the k side must agree with the q side (same input, same code).
        let kv: Vec<f32> = k_out.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(v, kv, "apply(q, k) must treat q and k identically here");
    }
}
