//! Storage backend enum for the paged KV-cache: `Quantized(QuantizedTensor)` for memory-tight packed formats, `Fp16(Tensor)` for balanced, `Fp32(Tensor)` for highest precision.
//!
//! `StorageTensor` is the runtime abstraction; the on-disk `QuantizationFormat`
//! enum lives in `mod.rs` and only describes what's in the checkpoint file.
use candle_core::{DType, Result, Tensor};

/// `StorageTensor`. See the type definition for fields and behavior.
#[derive(Debug, Clone)]
pub enum StorageTensor {
    Quantized(QuantizedTensor),
    Fp16(Tensor),
    Fp32(Tensor),
}

/// `QuantizedTensor`. See the type definition for fields and behavior.
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    /// Packed quantized payload (interpretation depends on `format`).
    pub data: Vec<u8>,
    /// Per-block dequantization scales.
    pub scales: Vec<f32>,
    /// Per-block zero points (None for symmetric quantization schemes).
    pub zeros: Option<Vec<f32>>,
    /// Quantization scheme used (e.g. GGUF `Q4_K_M`).
    pub format: QuantizationFormat,
    /// Logical tensor shape before quantization.
    pub shape: Vec<usize>,
}

/// `QuantizationFormat`. See the type definition for fields and behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum QuantizationFormat {
    /// GGUF `Q4_K_M` — 4-bit K-quant with per-group scales (default for Llama-class models).
    GgufQ4_K_M,
    /// GGUF `Q5_K_M` — 5-bit K-quant with per-group scales.
    GgufQ5_K_M,
    /// GGUF `Q8_0` — 8-bit symmetric per-block.
    GgufQ8_0,
    /// GPTQ 4-bit (reserved for future support).
    GptqQ4,
    /// AWQ 4-bit (reserved for future support).
    AwqQ4,
}

/// Configuration for Quantization. Constructed via the `builder()` associated function or by deserializing from JSON / TOML. Pass-by-value to construction APIs.
#[derive(Debug, Clone)]
pub struct QuantizationConfig {
    /// Quantization scheme to apply.
    pub format: QuantizationFormat,
    /// Quantization block size (e.g. 32 / 64 / 128 elements per block).
    pub block_size: usize,
    /// Group size for per-group scale/zero sharing.
    pub group_size: usize,
}

impl QuantizedTensor {
    /// # Errors
    ///
    /// Returns `Err` if the dtype conversion fails.
    ///
    /// **Stub:** delegates to [`Self::dequantize_to_f32`] (a zero-filling
    /// placeholder) and casts to `F16`. Real GGUF dequantization is future
    /// work (ADR-022); today this returns zeros, not the decoded weights.
    pub fn dequantize_to_f16(&self) -> Result<Tensor> {
        let dequantized = self.dequantize_to_f32()?;
        dequantized.to_dtype(DType::F16)
    }

    /// # Errors
    ///
    /// Returns `Err` if the tensor allocation fails.
    ///
    /// **Stub (ADR-022 / v22.0 GGUF-01):** returns an all-zeros tensor of
    /// `self.shape` — it does **not** yet decode `self.data` / `self.scales`
    /// / `self.zeros`. A real `Q4_K_M` (and `Q5_K_M` / `Q8_0`) dequantizer is
    /// future work; the GGUF loader (`load_gguf_tensors`) returns an empty
    /// map today, so no `QuantizedTensor` is constructed from a real
    /// checkpoint in the current build.
    pub fn dequantize_to_f32(&self) -> Result<Tensor> {
        let total_elements: usize = self.shape.iter().product();
        let zeros: Vec<f32> = vec![0.0; total_elements];
        Tensor::from_vec(zeros, self.shape.clone(), &candle_core::Device::Cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_format_enum() {
        let format = QuantizationFormat::GgufQ4_K_M;
        assert_eq!(format, QuantizationFormat::GgufQ4_K_M);
    }

    /// The dequantizer is a zero-filling STUB, and this pins that.
    ///
    /// `dequantize_to_f32` ignores `data` / `scales` / `zeros` entirely and
    /// returns a zero tensor of the right shape (ADR-022). That is a trap for
    /// any caller that reaches it without going through `load_gguf_tensors`:
    /// shape-correct, value-meaningless output with no error.
    ///
    /// This test exists so a future real parser has to CHANGE it. Until then,
    /// a passing test asserting "all zeros" is the machine-checkable form of
    /// the ADR's warning, and the assertion below fails loudly the moment the
    /// stub starts returning real values.
    #[test]
    fn dequantize_to_f32_is_a_zero_filling_stub() {
        let tensor = QuantizedTensor {
            // Deliberately non-zero payload: if the stub ever starts honouring
            // `data`, this fixture produces values that are NOT all zero.
            data: vec![0xFF; 8],
            scales: vec![0.5, 0.25],
            zeros: Some(vec![1.0, 2.0]),
            format: QuantizationFormat::GgufQ4_K_M,
            shape: vec![2, 3],
        };

        let out = tensor
            .dequantize_to_f32()
            .expect("the stub allocates a tensor and never fails");
        assert_eq!(
            out.dims(),
            &[2, 3],
            "the stub must preserve the declared shape"
        );

        let values: Vec<f32> = out
            .flatten_all()
            .expect("flattening a contiguous tensor cannot fail")
            .to_vec1()
            .expect("the tensor is f32");
        assert!(
            values.iter().all(|v| *v == 0.0),
            "dequantize_to_f32 is a stub that returns ZEROS (ADR-022); it \
             returned {values:?}. If a real Q4_K_M dequantizer landed, update \
             this test and remove the stub-trap note from ADR-022."
        );
    }

    /// `dequantize_to_f16` inherits the same stub behaviour.
    ///
    /// It delegates to `dequantize_to_f32` and casts, so it carries the same
    /// trap — and a caller might reasonably reach for the f16 variant without
    /// noticing the f32 note.
    #[test]
    fn dequantize_to_f16_inherits_the_zero_filling_stub() {
        let tensor = QuantizedTensor {
            data: vec![0xFF; 8],
            scales: vec![0.5],
            zeros: None,
            format: QuantizationFormat::GgufQ8_0,
            shape: vec![4],
        };

        let out = tensor
            .dequantize_to_f16()
            .expect("the stub allocates a tensor and never fails");
        assert_eq!(out.dims(), &[4]);
        assert_eq!(out.dtype(), DType::F16, "the f16 variant must return f16");

        // `f16` (the Rust type) is unstable, so read the values back through
        // an f32 cast rather than `to_vec1::<f16>()`.
        let values: Vec<f32> = out
            .to_dtype(DType::F32)
            .expect("f16 -> f32 widening cannot fail")
            .flatten_all()
            .expect("flattening a contiguous tensor cannot fail")
            .to_vec1()
            .expect("the tensor is f32 after the cast");
        assert!(
            values.iter().all(|v| *v == 0.0),
            "dequantize_to_f16 inherits the zero stub (ADR-022); got {values:?}"
        );
    }
}
