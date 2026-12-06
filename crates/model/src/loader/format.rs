#![allow(clippy::module_name_repetitions)]
//! Format loader trait and implementations for checkpoint loading.
//!
//! Provides a pluggable architecture for loading model weights from different formats.

use candle_core::{Device, Result, Tensor};
use std::collections::HashMap;
use std::path::Path;

use crate::loader::io::find_safetensors_files;

/// Trait for loading model checkpoints from different file formats.
///
/// Implementors should provide methods to check if a file can be loaded
/// and to actually perform the loading.
pub trait FormatLoader {
    /// Check if this loader can handle the given file path.
    fn can_load(path: &Path) -> bool
    where
        Self: Sized;

    /// Load weights from the given path.
    ///
    /// # Errors
    ///
    /// Returns `Err` when the file cannot be read, when its contents do not
    /// parse as this loader's format, or when a tensor cannot be placed on
    /// `device`.
    fn load(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>>
    where
        Self: Sized;
}

#[derive(Debug)]
/// Loader for Safetensors format files.
pub struct SafetensorsLoader;

impl SafetensorsLoader {
    #[must_use]
    pub fn can_load(path: &Path) -> bool {
        if path.exists() {
            if path.is_file() {
                path.extension().is_some_and(|ext| ext == "safetensors")
            } else if path.is_dir() {
                find_safetensors_files(path).is_ok()
            } else {
                false
            }
        } else {
            path.extension().is_some_and(|ext| ext == "safetensors")
        }
    }
}

impl FormatLoader for SafetensorsLoader {
    fn can_load(path: &Path) -> bool {
        Self::can_load(path)
    }

    fn load(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>>
    where
        Self: Sized,
    {
        crate::loader::checkpoint::load_safetensors(path, device)
    }
}

#[cfg(feature = "gguf")]
mod gguf_loader {
    use super::{Device, FormatLoader, HashMap, Path, Result, Tensor};
    use crate::quantize::gguf::load_gguf_tensors;
    #[derive(Debug)]

    /// `GgufLoader`: gguf loader.
    pub struct GgufLoader;

    impl FormatLoader for GgufLoader {
        fn can_load(path: &Path) -> bool
        where
            Self: Sized,
        {
            path.extension().is_some_and(|ext| ext == "gguf")
        }

        fn load(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>>
        where
            Self: Sized,
        {
            let storage_tensors = load_gguf_tensors(path, device)?;
            let mut tensors = HashMap::new();
            for (name, storage) in storage_tensors {
                let tensor = match storage {
                    crate::quantize::StorageTensor::Quantized(q) => q.dequantize_to_f32()?,
                    crate::quantize::StorageTensor::Fp16(t) => {
                        t.to_dtype(candle_core::DType::F32)?
                    }
                    crate::quantize::StorageTensor::Fp32(t) => t,
                };
                tensors.insert(name, tensor);
            }
            Ok(tensors)
        }
    }
}

#[cfg(feature = "gguf")]
pub use gguf_loader::GgufLoader;

#[cfg(test)]
mod tests {
    use super::SafetensorsLoader;
    use std::fs;
    use std::path::Path;
    use tempfile::TempDir;

    /// The `FormatLoader` impl must DELEGATE, and the delegation must not
    /// recurse.
    ///
    /// `Self::can_load(path)` looks like an infinite loop inside a trait impl,
    /// but Rust resolves it to the INHERENT `SafetensorsLoader::can_load`
    /// beside it when one exists — verified by calling the trait form, which
    /// returns instead of overflowing the stack. What no existing test checked
    /// is that it still DELEGATES: every previous test calls the inherent
    /// method directly, so replacing the trait body with a constant would go
    /// unnoticed. Hence a path the predicate REJECTS — `true` then disagrees.
    #[test]
    fn trait_can_load_delegates_rather_than_constant_folding() {
        use crate::loader::FormatLoader;

        for (path, expected) in [
            (Path::new("model.safetensors"), true),
            (Path::new("model.bin"), false),
            (Path::new("model.unknown"), false),
        ] {
            assert_eq!(
                <SafetensorsLoader as FormatLoader>::can_load(path),
                expected,
                "the trait impl must delegate to the inherent predicate; \
                 a constant `true`/`false` would pass for one path and fail here"
            );
        }
    }

    /// ...and the same for `load`, which must reach the real safetensors
    /// reader rather than returning an empty map.
    ///
    /// A missing file makes `load_safetensors` return `Err`; a stub returning
    /// `Ok(HashMap::new())` would not.
    #[test]
    fn trait_load_reports_missing_files_instead_of_an_empty_map() {
        use crate::loader::FormatLoader;

        let err = <SafetensorsLoader as FormatLoader>::load(
            Path::new("/nonexistent/model.safetensors"),
            &candle_core::Device::Cpu,
        )
        .expect_err("a missing checkpoint must be an error, not an empty map");
        assert!(
            !err.to_string().is_empty(),
            "the reader's error must carry a message"
        );
    }

    #[test]
    fn test_can_load_safetensors_file() {
        let path = Path::new("model.safetensors");
        assert!(SafetensorsLoader::can_load(path));
    }

    #[test]
    fn test_cannot_load_bin_file() {
        let path = Path::new("model.bin");
        assert!(!SafetensorsLoader::can_load(path));
    }

    #[test]
    fn test_cannot_load_unknown_extension() {
        let path = Path::new("model.unknown");
        assert!(!SafetensorsLoader::can_load(path));
    }

    #[test]
    fn test_can_load_safetensors_directory() {
        let temp_dir = TempDir::new().unwrap();
        let model_dir = temp_dir.path();

        fs::write(model_dir.join("model.safetensors"), b"test").unwrap();

        assert!(SafetensorsLoader::can_load(model_dir));
    }

    #[test]
    fn test_cannot_load_empty_directory() {
        let temp_dir = TempDir::new().unwrap();
        let model_dir = temp_dir.path();

        assert!(!SafetensorsLoader::can_load(model_dir));
    }
}
