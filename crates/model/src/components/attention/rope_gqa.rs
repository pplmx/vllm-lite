//! GQA + `RoPE` + QK-norm fused attention layer used by Qwen3.
//!
//! Layers the rope embedding + Q/K normalisation on top of the
//! reference GQA so the forward call is one fused op. Reads/writes
//! through the paged tensor store; falls back to the baseline GQA on
//! unsupported head-dim / seq-len combinations.
#![allow(clippy::too_many_arguments, clippy::module_name_repetitions)]
// invariant: position-id casts (usize -> i64) are bounded by sequence length,
// well within i64 range.
#![allow(clippy::cast_possible_wrap)]

pub use crate::components::AttentionConfig;
use crate::components::attention::GqaAttention as SharedGqaAttention;
use crate::components::attention::paged_gqa::{
    compute_gqa_attention, prefill_continue_causal_mask, project_attention_output, read_decode_kv,
    write_prefill_kv,
};
use crate::components::positional::rope::{RoPE, RopeScalingContext};
use crate::paged_tensor::PagedKvCache;
use crate::qwen3::config::RopeScaling;
use candle_core::{Result, Tensor};

#[derive(Debug)]
/// `RopeGqaAttention`. See the type definition for fields and behavior.
pub struct RopeGqaAttention {
    inner: SharedGqaAttention,
    rope: RoPE,
}

impl RopeGqaAttention {
    /// Construct a `RopeGqaAttention` from a `VarBuilder`. The inner
    /// `GqaAttention` is built with the same projection layout
    /// (`q`/`k`/`v`/`o` + optional QK-norm); this wrapper additionally
    /// captures the `RoPE` base `theta` so [`Self::forward_prefill`] /
    /// [`Self::forward_decode`] can apply rotary embeddings before the
    /// attention matmul.
    ///
    /// **No long-context scaling**: uses a default `RoPE` (`max_position` =
    /// 4096, `rope_type = Default`). For production configs that declare
    /// a `rope_scaling` block, construct via [`Self::new_with_rope_scaling`].
    /// # Errors
    ///
    /// Returns `Err` if the inner `GqaAttention::new` weight load fails.
    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        theta: f32,
        vb: Option<candle_nn::VarBuilder<'_>>,
        config: AttentionConfig,
        has_qk_norm: bool,
    ) -> Result<Self> {
        Self::new_with_rope_scaling(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            theta,
            4096,
            None,
            vb,
            config,
            has_qk_norm,
        )
    }

    /// Construct a `RopeGqaAttention` from a `VarBuilder` with an
    /// optional long-context `RopeScaling` block.
    ///
    /// When `rope_scaling.is_some()`, the inner `RoPE` is built via
    /// [`RoPE::new_with_scaling`] so the frequency table and
    /// `attn_factor` actually reflect the config-declared scaling —
    /// previously these were silently dropped because the bare
    /// [`Self::new`] constructor hard-coded `RoPE::new(...)` with no
    /// scaling fields. When `rope_scaling.is_none()`, the behaviour is
    /// identical to [`Self::new`].
    /// # Errors
    ///
    /// Returns `Err` if the inner `GqaAttention::new` weight load fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rope_scaling(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        theta: f32,
        max_position: usize,
        rope_scaling: Option<&RopeScaling>,
        vb: Option<candle_nn::VarBuilder<'_>>,
        config: AttentionConfig,
        has_qk_norm: bool,
    ) -> Result<Self> {
        let inner = SharedGqaAttention::new(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            vb,
            config,
            has_qk_norm,
        )?;
        let device = inner.device();
        let rope = build_rope(head_dim, max_position, theta, device, rope_scaling);
        let mut inner = inner;
        // Plumb YaRN's attention-temperature scaling factor from the rope
        // config into the underlying GqaAttention. Non-None when the
        // supplied `rope_scaling` declared an `attn_factor`; otherwise None
        // and the attention forward paths treat the value as a no-op.
        inner.attn_factor = rope.attn_factor();
        Ok(Self { inner, rope })
    }

    /// Construct a `RopeGqaAttention` from already-loaded projection tensors.
    /// Use this when sourcing weights from a non-HF checkpoint or when
    /// wiring weights from a custom loader.
    ///
    /// **No long-context scaling**. For production configs with a
    /// `rope_scaling` block, use [`Self::new_with_weights_rope_scaling`].
    /// # Errors
    ///
    /// Returns `Err` if `GqaAttention::new_with_weights` fails (e.g.
    /// missing QK-norm weights when `has_qk_norm` is true).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_weights(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        theta: f32,
        q_weight: Tensor,
        k_weight: Tensor,
        v_weight: Tensor,
        o_weight: Tensor,
        config: AttentionConfig,
        has_qk_norm: bool,
        q_norm_weight: Option<Tensor>,
        k_norm_weight: Option<Tensor>,
    ) -> Result<Self> {
        Self::new_with_weights_rope_scaling(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            theta,
            4096,
            None,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            config,
            has_qk_norm,
            q_norm_weight,
            k_norm_weight,
        )
    }

    /// Construct a `RopeGqaAttention` from already-loaded projection
    /// tensors with an optional long-context `RopeScaling` block. See
    /// [`Self::new_with_rope_scaling`] for the semantics of the scaling
    /// argument.
    /// # Errors
    ///
    /// Returns `Err` if `GqaAttention::new_with_weights` fails (e.g.
    /// missing QK-norm weights when `has_qk_norm` is true).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_weights_rope_scaling(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        theta: f32,
        max_position: usize,
        rope_scaling: Option<&RopeScaling>,
        q_weight: Tensor,
        k_weight: Tensor,
        v_weight: Tensor,
        o_weight: Tensor,
        config: AttentionConfig,
        has_qk_norm: bool,
        q_norm_weight: Option<Tensor>,
        k_norm_weight: Option<Tensor>,
    ) -> Result<Self> {
        let inner = SharedGqaAttention::new_with_weights(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            q_weight,
            k_weight,
            v_weight,
            o_weight,
            config,
            has_qk_norm,
            q_norm_weight,
            k_norm_weight,
        )?;
        let device = inner.device();
        let rope = build_rope(head_dim, max_position, theta, device, rope_scaling);
        let mut inner = inner;
        inner.attn_factor = rope.attn_factor();
        Ok(Self { inner, rope })
    }

    /// Standard non-causal forward (delegates to `GqaAttention::forward`).
    /// # Errors
    ///
    /// Returns `Err` if any tensor operation fails (shape mismatch, out-of-memory, dtype incompatibility, or kernel error).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.inner.forward(x)
    }

    fn apply_qk_norm(
        &self,
        q: Tensor,
        k: Tensor,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let num_heads = self.inner.num_heads();
        let num_kv_heads = self.inner.num_kv_heads();
        let head_dim = self.inner.head_dim();

        let q = if self.inner.has_q_norm() {
            let q = q.transpose(1, 2)?;
            let reshape_size = batch_size * num_heads * seq_len;
            let q = q.reshape((reshape_size, head_dim))?;
            let q = self.inner.apply_q_norm_impl_flattened(q)?;
            let q = q.reshape((batch_size, num_heads, seq_len, head_dim))?;
            q.transpose(1, 2)?
        } else {
            q
        };

        let k = if self.inner.has_k_norm() {
            let k = k.transpose(1, 2)?;
            let reshape_size = batch_size * num_kv_heads * seq_len;
            let k = k.reshape((reshape_size, head_dim))?;
            let k = self.inner.apply_k_norm_impl_flattened(k)?;
            let k = k.reshape((batch_size, num_kv_heads, seq_len, head_dim))?;
            k.transpose(1, 2)?
        } else {
            k
        };

        Ok((q, k))
    }

    /// Prefill path: project Q/K/V, apply optional QK-norm, apply `RoPE`,
    /// write the new KV into the paged cache, then run causal attention.
    ///
    /// Used when a brand-new prompt arrives and the full KV prefix has to
    /// be cached at once. The KV cache write happens before the attention
    /// matmul so subsequent decode steps can reuse the cache without
    /// re-encoding.
    /// # Errors
    ///
    /// Returns `Err` if any projection, `RoPE` rotation, KV-cache write,
    /// or attention matmul fails.
    pub fn forward_prefill(
        &self,
        x: &Tensor,
        kv_cache: &mut PagedKvCache,
        layer_idx: usize,
        block_ids: &[usize],
        positions: &[usize],
    ) -> Result<Tensor> {
        let batch_size = x.dims()[0];
        let seq_len = x.dims()[1];
        let num_heads = self.inner.num_heads();
        let num_kv_heads = self.inner.num_kv_heads();
        let head_dim = self.inner.head_dim();

        let (q, k, v) = self.inner.project_qkv(x)?;

        let q = q.reshape((batch_size, seq_len, num_heads, head_dim))?;
        let k = k.reshape((batch_size, seq_len, num_kv_heads, head_dim))?;
        let v = v.reshape((batch_size, seq_len, num_kv_heads, head_dim))?;

        let (q, k) = self.apply_qk_norm(q, k, batch_size, seq_len)?;

        let position_ids: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
        let q = self.rope.apply_with_scaling(&q, &position_ids)?;
        let k = self.rope.apply_with_scaling(&k, &position_ids)?;

        let k_expanded = self.inner.expand_kv(&k, num_heads, num_kv_heads)?;
        let v_expanded = self.inner.expand_kv(&v, num_heads, num_kv_heads)?;

        let q = q.transpose(1, 2)?.contiguous()?;
        let k_expanded = k_expanded.transpose(1, 2)?.contiguous()?;
        let v_expanded = v_expanded.transpose(1, 2)?.contiguous()?;

        write_prefill_kv(
            kv_cache,
            layer_idx,
            block_ids,
            positions,
            seq_len,
            &k_expanded,
            &v_expanded,
        )?;

        self.inner.run_attention_fn(&q, &k_expanded, &v_expanded)
    }

    /// Chunked-prefill continuation: process new tokens against an existing KV
    /// prefix. Queries attend over `num_computed_tokens + seq_len` cached keys
    /// with a rectangular causal mask; new KV entries are written at the global
    /// positions given by `positions`.
    ///
    /// # Errors
    ///
    /// Returns `Err` if projection, `RoPE`, KV read/write, or attention fails.
    pub fn forward_prefill_continue(
        &self,
        x: &Tensor,
        kv_cache: &mut PagedKvCache,
        layer_idx: usize,
        block_ids: &[usize],
        positions: &[usize],
        num_computed_tokens: usize,
    ) -> Result<Tensor> {
        let batch_size = x.dims()[0];
        let seq_len = x.dims()[1];
        let num_heads = self.inner.num_heads();
        let num_kv_heads = self.inner.num_kv_heads();
        let head_dim = self.inner.head_dim();

        let (q, k, v) = self.inner.project_qkv(x)?;

        let q = q.reshape((batch_size, seq_len, num_heads, head_dim))?;
        let k = k.reshape((batch_size, seq_len, num_kv_heads, head_dim))?;
        let v = v.reshape((batch_size, seq_len, num_kv_heads, head_dim))?;

        let (q, k) = self.apply_qk_norm(q, k, batch_size, seq_len)?;

        let position_ids: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
        let q = self.rope.apply_with_scaling(&q, &position_ids)?;
        let k = self.rope.apply_with_scaling(&k, &position_ids)?;

        let k_expanded = self.inner.expand_kv(&k, num_heads, num_kv_heads)?;
        let v_expanded = self.inner.expand_kv(&v, num_heads, num_kv_heads)?;

        let q = q.transpose(1, 2)?.contiguous()?;
        let k_new = k_expanded.transpose(1, 2)?.contiguous()?;
        let v_new = v_expanded.transpose(1, 2)?.contiguous()?;

        let (cached_k, cached_v) = kv_cache.read_kv(layer_idx, block_ids, num_computed_tokens)?;
        let cached_k = cached_k.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;
        let cached_v = cached_v.transpose(0, 1)?.unsqueeze(0)?.contiguous()?;

        write_prefill_kv(
            kv_cache, layer_idx, block_ids, positions, seq_len, &k_new, &v_new,
        )?;

        let full_k = Tensor::cat(&[&cached_k, &k_new], 2)?.contiguous()?;
        let full_v = Tensor::cat(&[&cached_v, &v_new], 2)?.contiguous()?;

        let mask = prefill_continue_causal_mask(seq_len, num_computed_tokens, q.device())?;

        let attn_output = compute_gqa_attention(&q, &full_k, &full_v, head_dim, Some(&mask))?;

        project_attention_output(
            &attn_output,
            batch_size,
            seq_len,
            num_heads,
            head_dim,
            self.inner.o_proj_linear(),
        )
    }

    /// Decode path: project Q/K/V for one new token, apply optional QK-norm,
    /// apply `RoPE`, read the existing KV prefix from the paged cache, append
    /// the new K/V, then run causal attention over the full prefix.
    ///
    /// `num_computed_tokens` is the number of tokens already in the cache
    /// for this sequence at the start of this step; it tells the cache
    /// reader where to start writing the new entries.
    /// # Errors
    ///
    /// Returns `Err` if any projection, `RoPE` rotation, KV-cache read,
    /// or attention matmul fails.
    pub fn forward_decode(
        &self,
        x: &Tensor,
        kv_cache: &mut PagedKvCache,
        layer_idx: usize,
        block_ids: &[usize],
        num_computed_tokens: usize,
        positions: &[usize],
    ) -> Result<Tensor> {
        let batch_size = x.dims()[0];
        let num_heads = self.inner.num_heads();
        let num_kv_heads = self.inner.num_kv_heads();
        let head_dim = self.inner.head_dim();

        let (q, k, v) = self.inner.project_qkv(x)?;

        let q = q.reshape((batch_size, 1, num_heads, head_dim))?;
        let k = k.reshape((batch_size, 1, num_kv_heads, head_dim))?;
        let v = v.reshape((batch_size, 1, num_kv_heads, head_dim))?;

        let (q, k) = self.apply_qk_norm(q, k, batch_size, 1)?;

        let position_ids: Vec<i64> = positions.iter().map(|&p| p as i64).collect();
        let q = self.rope.apply_with_scaling(&q, &position_ids)?;
        let k = self.rope.apply_with_scaling(&k, &position_ids)?;

        let k_expanded = self.inner.expand_kv(&k, num_heads, num_kv_heads)?;
        let v_expanded = self.inner.expand_kv(&v, num_heads, num_kv_heads)?;

        let q = q.transpose(1, 2)?;

        let k_for_cache = k_expanded.transpose(1, 2)?.squeeze(0)?.contiguous()?;
        let v_for_cache = v_expanded.transpose(1, 2)?.squeeze(0)?.contiguous()?;

        let (full_k, full_v) = read_decode_kv(
            kv_cache,
            layer_idx,
            block_ids,
            num_computed_tokens,
            &k_for_cache,
            &v_for_cache,
        )?;

        self.inner.run_attention_fn(&q, &full_k, &full_v)
    }
}

/// Build an `RoPE` from the supplied config + optional scaling block.
///
/// `rope_scaling == None` → default `RoPE::new` (no scaling).
/// `rope_scaling == Some(r)` → `RoPE::new_with_scaling` so the
/// `scaling_factor`, `rope_type`, `attn_factor`, and
/// `original_max_position` fields are populated from the config.
fn build_rope(
    head_dim: usize,
    max_position: usize,
    theta: f32,
    device: &candle_core::Device,
    rope_scaling: Option<&RopeScaling>,
) -> RoPE {
    rope_scaling.map_or_else(
        || RoPE::new(head_dim, max_position, theta, device),
        |r| {
            RoPE::new_with_scaling(
                head_dim,
                max_position,
                theta,
                device,
                &RopeScalingContext::from(r),
            )
        },
    )
}

// Unit tests are extracted to `tests.rs` (sibling) to keep this
// implementation file under the 800-line soft cap. The sibling covers:
// forward / forward_decode / forward_prefill shape contracts, the
// qk_norm toggle, and the fused-vs-paged numerical equivalence
// (max abs diff < 1e-4).
#[cfg(test)]
mod tests;

#[cfg(test)]
mod qk_norm_tests {
    use super::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::VarMap;

    /// `apply_qk_norm` reshapes to `batch * num_heads * seq_len` before the
    /// norm and back after. That product was never exercised: `has_q_norm()`
    /// is false for every fixture in the repo, so the whole `if` branch — both
    /// the q side (line 227) and the k side (line 238) — was dead in tests.
    ///
    /// With `batch = 2, num_heads = 2, seq_len = 3` the product is 12 while
    /// `batch / num_heads / seq_len` is 0 — the reshape then fails loudly
    /// rather than silently producing a wrong answer, which is what makes this
    /// observable at all.
    #[test]
    fn apply_qk_norm_handles_non_unit_batch_heads_and_seq() -> Result<()> {
        let device = Device::Cpu;
        // num_kv_heads must be > 1 too: with 1, `batch / 1 / seq` is 0 and the
        // k-side reshape produces an empty tensor that trips nothing (measured
        // — a kv_heads=1 fixture left the k mutant alive).
        let (hidden, num_heads, num_kv_heads, head_dim) = (8usize, 2usize, 2usize, 4usize);

        let varmap = VarMap::new();
        let vb = candle_nn::VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let attn = RopeGqaAttention::new(
            hidden,
            num_heads,
            num_kv_heads,
            head_dim,
            10_000.0,
            Some(vb),
            AttentionConfig::default(),
            true, // <-- QK-norm ON; every other fixture leaves this false
        )?;
        assert!(
            attn.inner.has_q_norm(),
            "fixture check: QK-norm must be enabled or the branch stays dead"
        );

        let (batch, seq) = (2usize, 3usize);
        let q = Tensor::randn(0.0f32, 1.0, (batch, num_heads, seq, head_dim), &device)?;
        let k = Tensor::randn(0.0f32, 1.0, (batch, num_kv_heads, seq, head_dim), &device)?;

        let (q_out, k_out) = attn.apply_qk_norm(q, k, batch, seq)?;

        // `apply_qk_norm` transposes to `[batch, seq, heads, dim]` for the
        // flattened norm and transposes BACK to heads-major inside each arm —
        // but the outer `q.transpose(1, 2)?` at the end of the q arm makes the
        // returned layout `[batch, seq, heads, dim]`. Pinned here so the
        // contract is explicit rather than assumed.
        assert_eq!(q_out.dims(), &[batch, seq, num_heads, head_dim]);
        assert_eq!(k_out.dims(), &[batch, seq, num_kv_heads, head_dim]);

        // Both outputs must be finite — a broken reshape product shows up as a
        // shape error above, but a wrong one that happened to divide evenly
        // would not.
        for (name, t) in [("q", &q_out), ("k", &k_out)] {
            let v: Vec<f32> = t.flatten_all()?.to_vec1()?;
            assert!(
                v.iter().all(|x| x.is_finite()),
                "{name} after QK-norm must be finite; got {v:?}"
            );
        }

        Ok(())
    }
}
