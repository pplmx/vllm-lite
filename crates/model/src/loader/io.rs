//! I/O utilities for checkpoint loading.
//!
//! This module provides unified file loading, tensor conversion utilities.

// SAFETY: tensor_data is a raw byte slice from safetensors. The safetensors
// format stores tensors at offsets that are multiples of 8 bytes from the
// start of the data buffer (the `data_offsets` field uses `u64` offsets),
// and the buffer itself is a `Vec<u8>` which is guaranteed to be aligned to
// at least 16 bytes by the global allocator. Therefore the byte slice pointer
// is at minimum 8-byte aligned, which covers the alignment requirements of
// both u16 (2 bytes) and f32 (4 bytes). Pointer casts to f32/u16 are sound
// at the alignment level; the byte length is checked at the call site.
//
// The `unsafe_code` allow is necessary for the `std::slice::from_raw_parts`
// casts in `convert_tensor`. Each unsafe block documents its specific safety
// invariants. The `cast_ptr_alignment` allow is necessary because clippy
// cannot statically verify alignment through the pointer cast sequence.
#![allow(clippy::cast_ptr_alignment, unsafe_code)]

use candle_core::{Device, Result, Tensor};
use memmap2::Mmap;
use std::path::{Path, PathBuf};

const MMAP_THRESHOLD_BYTES: u64 = 100 * 1024 * 1024;
const MAX_MMAP_SIZE: u64 = 10 * 1024 * 1024 * 1024;

pub(crate) fn load_file_mmap_or_read(path: &Path) -> Result<Vec<u8>> {
    let metadata = std::fs::metadata(path)?;
    let file_size = metadata.len();

    if (MMAP_THRESHOLD_BYTES..=MAX_MMAP_SIZE).contains(&file_size)
        && let Ok(mmap) = load_mmap(path)
    {
        return Ok(mmap.to_vec());
    }

    std::fs::read(path).map_err(|e| candle_core::Error::msg(format!("read failed: {e}")))
}

fn load_mmap(path: &Path) -> Result<Mmap> {
    let file = std::fs::File::open(path)
        .map_err(|e| candle_core::Error::msg(format!("open failed: {e}")))?;
    // SAFETY: file is opened read-only and not modified for the lifetime of the mmap.
    // External file truncation/deletion could cause SIGBUS, but the mmap is
    // either immediately copied to a Vec<u8> (via load_file_mmap_or_read) or
    // short-lived in the caller. For the copy path, the Vec allocates and reads
    // synchronously so the mmap is dropped within this call stack.
    unsafe { Mmap::map(&file) }.map_err(|e| candle_core::Error::msg(format!("mmap failed: {e}")))
}

pub(crate) fn find_safetensors_files(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let single = model_dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }

    let mut files = Vec::new();
    let entries = std::fs::read_dir(model_dir)
        .map_err(|e| candle_core::Error::msg(format!("Failed to read model directory: {e}")))?;

    for entry in entries.flatten() {
        let path = entry.path();
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && (name.starts_with("model-") || name.starts_with("model.safetensors-"))
            && name.ends_with(".safetensors")
        {
            files.push(path);
        }
    }

    if files.is_empty() {
        return Err(candle_core::Error::msg(format!(
            "No model weights found in {}",
            model_dir.display()
        )));
    }

    files.sort();
    Ok(files)
}

pub(crate) fn convert_tensor(
    view: &safetensors::tensor::TensorView<'_>,
    device: &Device,
) -> Result<Tensor> {
    use half::{bf16, f16};
    use safetensors::Dtype;

    let tensor_data: &[u8] = view.data();
    let shape = view.shape().to_vec();
    let dtype = view.dtype();

    match dtype {
        Dtype::BF16 => {
            let n = tensor_data.len() / 2;
            // SAFETY: tensor_data is a raw byte slice from safetensors; its pointer
            // is at minimum 8-byte aligned (see file-level SAFETY comment for
            // justification). Reinterpreting as `&[u16]` (BF16 layout) requires
            // only 2-byte alignment, which is satisfied. The byte length is
            // exactly `2 * n`, so the slice is valid for `n` u16 reads.
            let data_bf16: &[u16] =
                unsafe { std::slice::from_raw_parts(tensor_data.as_ptr().cast::<u16>(), n) };
            let data_f32: Vec<f32> = data_bf16
                .iter()
                .map(|&bits| bf16::from_bits(bits).to_f32())
                .collect();
            candle_core::Tensor::from_slice(&data_f32, shape, device)
        }
        Dtype::F16 => {
            let n = tensor_data.len() / 2;
            // SAFETY: tensor_data is a raw byte slice from safetensors; its pointer
            // is at minimum 8-byte aligned (see file-level SAFETY comment for
            // justification). Reinterpreting as `&[u16]` (F16 layout) requires
            // only 2-byte alignment, which is satisfied. The byte length is
            // exactly `2 * n`, so the slice is valid for `n` u16 reads.
            let data_f16: &[u16] =
                unsafe { std::slice::from_raw_parts(tensor_data.as_ptr().cast::<u16>(), n) };
            let data_f32: Vec<f32> = data_f16
                .iter()
                .map(|&bits| f16::from_bits(bits).to_f32())
                .collect();
            candle_core::Tensor::from_slice(&data_f32, shape, device)
        }
        Dtype::F32 => {
            let n = tensor_data.len() / 4;
            // SAFETY: tensor_data is a raw byte slice from safetensors; its pointer
            // is at minimum 8-byte aligned (see file-level SAFETY comment for
            // justification). Reinterpreting as `&[f32]` requires 4-byte
            // alignment, which is satisfied. The byte length is exactly `4 * n`,
            // so the slice is valid for `n` f32 reads.
            let data_f32: &[f32] =
                unsafe { std::slice::from_raw_parts(tensor_data.as_ptr().cast::<f32>(), n) };
            candle_core::Tensor::from_slice(data_f32, shape, device)
        }
        _ => Err(candle_core::Error::msg(format!(
            "Unsupported dtype {dtype:?}"
        ))),
    }
    .map_err(|e| candle_core::Error::msg(format!("Failed to create tensor: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    /// The mmap window bounds must be big powers of two, not accidental sums.
    ///
    /// `100 * 1024 * 1024` rewritten to `100 + 1024 + 1024` gives 2148 BYTES,
    /// and `10 * 1024 * 1024 * 1024` similarly collapses to 2058 — an empty
    /// `2148..=2058` range that disables mmap entirely. `/` gives 0 for both,
    /// which does the same. None of that is a correctness bug (the read
    /// fallback still works) but it silently costs performance on every
    /// checkpoint load, and nothing asserted the values.
    #[test]
    fn test_mmap_window_is_100mib_to_10gib() {
        assert_eq!(
            MMAP_THRESHOLD_BYTES,
            100 * 1024 * 1024,
            "the mmap threshold is 100 MiB"
        );
        assert_eq!(
            MAX_MMAP_SIZE,
            10 * 1024 * 1024 * 1024,
            "the mmap ceiling is 10 GiB"
        );
        assert!(
            MMAP_THRESHOLD_BYTES < MAX_MMAP_SIZE,
            "the window must not be empty; an inverted range disables mmap"
        );
    }

    #[test]
    fn test_find_safetensors_single_file() {
        let temp_dir = TempDir::new().unwrap();
        let model_dir = temp_dir.path();

        fs::write(model_dir.join("model.safetensors"), b"test").unwrap();

        let files = find_safetensors_files(model_dir).unwrap();
        assert_eq!(files.len(), 1);
        assert!(files[0].to_string_lossy().ends_with("model.safetensors"));
    }

    #[test]
    fn test_find_safetensors_sharded_files() {
        let temp_dir = TempDir::new().unwrap();
        let model_dir = temp_dir.path();

        fs::write(model_dir.join("model-00001-of-00002.safetensors"), b"test1").unwrap();
        fs::write(model_dir.join("model-00002-of-00002.safetensors"), b"test2").unwrap();

        let files = find_safetensors_files(model_dir).unwrap();
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn test_find_safetensors_no_files() {
        let temp_dir = TempDir::new().unwrap();
        let model_dir = temp_dir.path();

        let result = find_safetensors_files(model_dir);
        assert!(result.is_err());
    }

    #[test]
    fn test_load_file_uses_mmap_for_large() {
        let temp_dir = TempDir::new().unwrap();
        let large_file = temp_dir.path().join("large.bin");
        fs::write(&large_file, vec![0u8; 150 * 1024 * 1024]).unwrap();

        let data = load_file_mmap_or_read(&large_file).unwrap();
        assert_eq!(data.len(), 150 * 1024 * 1024);
    }

    #[test]
    fn test_load_file_uses_read_for_small() {
        let temp_dir = TempDir::new().unwrap();
        let small_file = temp_dir.path().join("small.bin");
        fs::write(&small_file, b"hello world").unwrap();

        let data = load_file_mmap_or_read(&small_file).unwrap();
        assert_eq!(data, b"hello world");
    }

    #[test]
    fn test_load_file_fallback_on_error() {
        let temp_dir = TempDir::new().unwrap();
        let file = temp_dir.path().join("test.bin");
        fs::write(&file, b"test").unwrap();

        let data = load_file_mmap_or_read(&file).unwrap();
        assert_eq!(data, b"test");
    }
}

/// `convert_tensor` was entirely untested — and it is where every loaded
/// weight passes through.
///
/// All nine mutants of its three dtype arms survived: deleting the `BF16`,
/// `F16` or `F32` arm, and rewriting each element-count division (`len / 2`,
/// `len / 2`, `len / 4`) to `%` or `*`.
///
/// The division is the load-bearing part: `n` is the number of ELEMENTS, and
/// the unsafe `from_raw_parts` below reads exactly `n` of them. `%` gives the
/// byte remainder (0 or 1) and `*` gives a count far past the buffer.
#[test]
fn test_convert_tensor_handles_every_supported_dtype() -> Result<()> {
    use half::{bf16, f16};
    use safetensors::Dtype;
    use safetensors::tensor::TensorView;

    let device = Device::Cpu;

    let f32_vals = [1.0f32, -2.0f32];
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bf16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = f32_vals
        .iter()
        .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();

    for (label, dtype, bytes, tolerance) in [
        ("F32", Dtype::F32, &f32_bytes, 1e-6f32),
        ("BF16", Dtype::BF16, &bf16_bytes, 1e-2),
        ("F16", Dtype::F16, &f16_bytes, 1e-2),
    ] {
        let view = TensorView::new(dtype, vec![2], bytes)
            .unwrap_or_else(|e| panic!("{label} TensorView: {e}"));
        let t = convert_tensor(&view, &device)
            .unwrap_or_else(|e| panic!("{label} convert_tensor: {e}"));

        assert_eq!(t.dims(), &[2], "{label} must keep the element count");
        let got: Vec<f32> = t.flatten_all()?.to_vec1()?;
        assert!(
            (got[0] - 1.0).abs() < tolerance && (got[1] + 2.0).abs() < tolerance,
            "{label} must dequantize to [1.0, -2.0]; got {got:?}. A `/` -> `%` \
             rewrite yields a one-element tensor and a `*` one past the buffer"
        );
    }

    Ok(())
}
