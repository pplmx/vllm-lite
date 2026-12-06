#![allow(clippy::module_name_repetitions)]
//! Sparse `MoE` layer for Mixtral.

use candle_core::{D, Module, Result, Tensor};
use candle_nn::Linear;
use tracing::trace;

#[derive(Debug)]
/// `MixtralSparseMoe`. See the type definition for fields and behavior.
pub struct MixtralSparseMoe {
    experts: Vec<Expert>,
    gate: Linear,
    num_experts: usize,
    top_k: usize,
}

#[derive(Debug)]
struct Expert {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Expert {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        crate::components::mlp::swiglu::swiglu_forward(x, &self.gate, &self.up, &self.down)
    }
}

struct ExpertRoute {
    token_idx: u32,
    weight: f32,
}

/// Softmax gate logits and select top-k experts per token.
fn compute_topk_routing(
    gate_logits: &Tensor,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<Vec<Vec<ExpertRoute>>> {
    let routing_weights = candle_nn::ops::softmax(gate_logits, 2)?;
    let flat_weights = routing_weights
        .contiguous()?
        .reshape((num_tokens, num_experts))?;

    let sorted_indices = flat_weights.arg_sort_last_dim(false)?;
    let top_expert_idx = sorted_indices.narrow(1, 0, top_k)?.contiguous()?;
    let top_weights = flat_weights.gather(&top_expert_idx, 1)?;
    let weight_sum = top_weights.sum_keepdim(1)?;
    let top_weights = top_weights.broadcast_div(&weight_sum)?;

    let expert_indices: Vec<Vec<u32>> = top_expert_idx.to_vec2()?;
    let expert_weights: Vec<Vec<f32>> = top_weights.to_vec2()?;

    let mut routes_by_expert: Vec<Vec<ExpertRoute>> =
        (0..num_experts).map(|_| Vec::new()).collect();
    for (token_idx, (indices, weights)) in
        expert_indices.into_iter().zip(expert_weights).enumerate()
    {
        for (expert_idx, weight) in indices.into_iter().zip(weights) {
            // invariant: expert_idx is bounded by the configured expert count
            // (small architectural constant); usize truncation is not reachable.
            #[allow(clippy::cast_possible_truncation)]
            let route = ExpertRoute {
                token_idx: u32::try_from(token_idx).unwrap_or(0),
                weight,
            };
            routes_by_expert[expert_idx as usize].push(route);
        }
    }

    Ok(routes_by_expert)
}

/// Reject invalid Mixtral routing configurations: `top_k` must be in
/// `` `1..=num_experts` ``. A value of 0 would select no experts (and divide
/// by a zero weight-sum); a value above `num_experts` would make the
/// routing `narrow(1, 0, top_k)` panic.
fn validate_top_k(top_k: usize, num_experts: usize) -> Result<()> {
    if top_k == 0 || top_k > num_experts {
        return Err(candle_core::Error::msg(format!(
            "Invalid Mixtral MoE top_k {top_k}: must be in 1..={num_experts}"
        )));
    }
    Ok(())
}

impl MixtralSparseMoe {
    /// Construct a new instance from the given configuration.
    /// # Errors
    ///
    /// Returns `Err` if any required tensor allocation or weight loading fails.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(
        hidden_size: usize,
        num_experts: usize,
        expert_intermediate_size: usize,
        top_k: usize,
        vb: candle_nn::VarBuilder<'_>,
    ) -> Result<Self> {
        // Config guard: a top_k outside 1..=num_experts would make the
        // routing `narrow(1, 0, top_k)` panic (or, at 0, divide by a
        // zero weight-sum) instead of surfacing a typed error.
        validate_top_k(top_k, num_experts)?;
        let mut experts = Vec::new();
        for i in 0..num_experts {
            let vb = vb.pp(format!("expert_{i}"));
            let gate_proj =
                candle_nn::linear(hidden_size, expert_intermediate_size, vb.pp("gate_proj"))?;
            let up_proj =
                candle_nn::linear(hidden_size, expert_intermediate_size, vb.pp("up_proj"))?;
            let down_proj =
                candle_nn::linear(expert_intermediate_size, hidden_size, vb.pp("down_proj"))?;
            experts.push(Expert {
                gate: gate_proj,
                up: up_proj,
                down: down_proj,
            });
        }

        let gate = candle_nn::linear(hidden_size, num_experts, vb.pp("gate"))?;

        Ok(Self {
            experts,
            gate,
            num_experts,
            top_k,
        })
    }

    /// Construct a new instance from already-loaded weight tensors.
    /// # Errors
    ///
    /// Returns `Err` if any required tensor allocation or weight loading fails.
    pub fn new_with_weights(
        _hidden_size: usize,
        num_experts: usize,
        _expert_intermediate_size: usize,
        top_k: usize,
        gate_weight: Tensor,
        expert_weights: Vec<(Tensor, Tensor, Tensor)>,
    ) -> Result<Self> {
        if expert_weights.len() != num_experts {
            return Err(candle_core::Error::msg(format!(
                "Expected {} expert weights, got {}",
                num_experts,
                expert_weights.len()
            )));
        }
        validate_top_k(top_k, num_experts)?;

        let mut experts = Vec::new();
        for (gate_w, up_w, down_w) in expert_weights {
            let gate_proj = Linear::new(gate_w, None);
            let up_proj = Linear::new(up_w, None);
            let down_proj = Linear::new(down_w, None);
            experts.push(Expert {
                gate: gate_proj,
                up: up_proj,
                down: down_proj,
            });
        }

        let gate = Linear::new(gate_weight, None);

        Ok(Self {
            experts,
            gate,
            num_experts,
            top_k,
        })
    }

    /// Run the layer forward pass over the input.
    /// # Errors
    ///
    /// Returns `Err` if any tensor operation fails (shape mismatch, out-of-memory, dtype incompatibility, or kernel error).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let squeeze_seq = x.dims().len() == 2;
        let x = if squeeze_seq {
            x.unsqueeze(1)?
        } else {
            x.clone()
        };

        let (batch, seq, hidden) = x.dims3()?;
        let num_tokens = batch * seq;

        trace!(
            batch_size = batch,
            seq_len = seq,
            num_experts = self.num_experts,
            top_k = self.top_k,
            "MoE forward"
        );

        let gate_logits = self.gate.forward(&x)?;
        let routes_by_expert =
            compute_topk_routing(&gate_logits, num_tokens, self.num_experts, self.top_k)?;

        let flat_x = x.reshape((num_tokens, hidden))?;
        let mut output = Tensor::zeros((num_tokens, hidden), x.dtype(), x.device())?;

        for (expert_idx, routes) in routes_by_expert.into_iter().enumerate() {
            if routes.is_empty() {
                continue;
            }

            let n = routes.len();
            let token_indices: Vec<u32> = routes.iter().map(|r| r.token_idx).collect();
            let route_weights: Vec<f32> = routes.iter().map(|r| r.weight).collect();

            let idx_tensor = Tensor::new(token_indices.as_slice(), x.device())?;
            let expert_input = flat_x.index_select(&idx_tensor, 0)?;
            let expert_out = self.experts[expert_idx].forward(&expert_input)?;

            let weights = Tensor::new(route_weights.as_slice(), x.device())?.reshape((n, 1))?;
            let weighted = expert_out.broadcast_mul(&weights)?.contiguous()?;
            let scatter_idx = idx_tensor
                .unsqueeze(D::Minus1)?
                .broadcast_as(weighted.shape())?
                .contiguous()?;
            output = output.scatter_add(&scatter_idx, &weighted, 0)?;
        }

        let output = output.reshape((batch, seq, hidden))?;
        if squeeze_seq {
            output.squeeze(1)
        } else {
            Ok(output)
        }
    }

    #[cfg(test)]
    fn forward_naive(&self, x: &Tensor) -> Result<Tensor> {
        let squeeze_seq = x.dims().len() == 2;
        let x = if squeeze_seq {
            x.unsqueeze(1)?
        } else {
            x.clone()
        };

        let (batch, seq, hidden) = x.dims3()?;
        let gate_logits = self.gate.forward(&x)?;

        let mut outputs = Vec::new();

        for b in 0..batch {
            for s in 0..seq {
                let token_logits_slice = gate_logits.narrow(0, b, 1)?.narrow(1, s, 1)?;
                let token_logits = token_logits_slice.reshape((self.num_experts,))?;
                let routing_weights = candle_nn::ops::softmax(&token_logits, 0)?;

                let mut top_experts: Vec<(f32, usize)> = Vec::new();
                for e in 0..self.num_experts {
                    let weight = routing_weights
                        .narrow(0, e, 1)?
                        .squeeze(0)?
                        .to_scalar::<f32>()?;
                    top_experts.push((weight, e));
                }
                top_experts
                    .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                top_experts.truncate(self.top_k);

                let weight_sum: f32 = top_experts.iter().map(|(w, _)| *w).sum();
                if weight_sum > 0.0 {
                    for entry in &mut top_experts {
                        entry.0 /= weight_sum;
                    }
                }

                let token_hidden_slice = x.narrow(0, b, 1)?.narrow(1, s, 1)?;
                let token_hidden = token_hidden_slice.reshape((hidden,))?.unsqueeze(0)?;
                let mut weighted_sum = Tensor::zeros((hidden,), x.dtype(), x.device())?;

                for (weight, expert_idx) in top_experts {
                    let expert_out = self.experts[expert_idx].forward(&token_hidden)?;
                    let weight_tensor =
                        Tensor::full(weight, expert_out.shape(), expert_out.device())?;
                    let weighted = expert_out.mul(&weight_tensor)?;
                    weighted_sum = weighted_sum.add(&weighted.squeeze(0)?)?;
                }

                outputs.push(weighted_sum);
            }
        }

        let output = Tensor::stack(&outputs, 0)?.reshape((batch, seq, hidden))?;
        if squeeze_seq {
            output.squeeze(1)
        } else {
            Ok(output)
        }
    }
}

// Unit tests are extracted to `tests.rs` (sibling) to keep this
// MoE module under the 800-line soft cap. They cover shape
// preservation (prefill `[B, T, H]` and decode `[B, H]`) and
// vectorized-vs-naive numerical equivalence for both prefill and
// decode inputs.
#[cfg(test)]
mod tests;

#[cfg(test)]
mod validate_top_k_tests {
    use super::validate_top_k;

    /// `top_k` must be in `1..=num_experts` — the closed upper bound matters.
    ///
    /// `top_k > num_experts` relaxed to `>=` rejects `top_k == num_experts`,
    /// which is the LEGAL "route to every expert" case (Mixtral configs use
    /// `num_experts_per_tok == num_experts` in their dense-ish variants). The
    /// doc comment states the bound; nothing tested it.
    #[test]
    fn rejects_zero_and_above_the_expert_count() {
        assert!(
            validate_top_k(0, 8).is_err(),
            "top_k 0 selects no experts and divides by a zero weight sum"
        );
        assert!(
            validate_top_k(9, 8).is_err(),
            "top_k above num_experts would panic in the routing narrow"
        );
    }

    #[test]
    fn accepts_the_whole_legal_range_including_the_upper_bound() {
        let num_experts = 8;
        for top_k in 1..=num_experts {
            assert!(
                validate_top_k(top_k, num_experts).is_ok(),
                "top_k {top_k} is within 1..={num_experts} and must be accepted"
            );
        }
        // The boundary on its own, called out so a `>` -> `>=` regression names
        // the exact case rather than failing somewhere inside the loop.
        assert!(
            validate_top_k(num_experts, num_experts).is_ok(),
            "top_k == num_experts routes to every expert and is LEGAL"
        );
    }
}

#[cfg(test)]
mod topk_routing_tests {
    use super::compute_topk_routing;
    use candle_core::{DType, Device, Tensor};

    /// `compute_topk_routing` must actually route.
    ///
    /// Its body could be replaced with `Ok(vec![])` or `Ok(vec![vec![]])` and
    /// nothing failed — the function had no test at all. Either replacement
    /// makes `MixtralSparseMoe::forward` produce empty expert output: the MoE
    /// layer silently contributes nothing instead of routing tokens.
    ///
    /// Checks the three things a replacement loses: one entry per expert, one
    /// route per (token, top-k slot), and weights that sum to 1.
    #[test]
    fn routes_tokens_to_top_k_experts_with_normalised_weights() -> candle_core::Result<()> {
        let device = Device::Cpu;
        let (num_tokens, num_experts, top_k) = (3usize, 4usize, 2usize);

        // Distinct logits per (token, expert) so the arg-sort is unambiguous.
        #[rustfmt::skip]
        let logits = vec![
            3.0f32, 1.0, 0.5, 0.1,   // token 0: experts 0,1 win
            0.1f32, 0.2, 4.0, 0.3,   // token 1: experts 0,2 win
            0.1f32, 3.5, 0.2, 1.0,   // token 2: experts 0,3 win
        ];
        let gate_logits = Tensor::from_vec(logits, (num_tokens, 1, num_experts), &device)?
            .to_dtype(DType::F32)?;

        let routes = compute_topk_routing(&gate_logits, num_tokens, num_experts, top_k)?;

        assert_eq!(
            routes.len(),
            num_experts,
            "the outer vector must have one slot per expert; `Ok(vec![])` loses \
             them all"
        );

        let total: usize = routes.iter().map(Vec::len).sum();
        assert_eq!(
            total,
            num_tokens * top_k,
            "each of the {num_tokens} tokens routes to {top_k} experts, so \
             {total_expected} routes total; got {total}. An empty inner vec \
             means no token reached any expert",
            total_expected = num_tokens * top_k
        );

        // Per-token weight sums must be 1 — the code renormalises over the
        // selected experts.
        let mut sums = vec![0.0f32; num_tokens];
        for per_expert in &routes {
            for route in per_expert {
                sums[route.token_idx as usize] += route.weight;
            }
        }
        for (token, sum) in sums.iter().enumerate() {
            assert!(
                (sum - 1.0).abs() < 1e-4,
                "token {token}'s gating weights must sum to 1, got {sum}"
            );
        }

        Ok(())
    }
}
