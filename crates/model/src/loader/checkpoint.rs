#![allow(clippy::module_name_repetitions)]
//! Unified checkpoint loading.
//!
//! This module provides a single entry point for loading model weights
//! from various formats using the `FormatLoader` trait.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{Device, Result, Tensor};

use super::format::SafetensorsLoader;
use super::io::{convert_tensor, find_safetensors_files, load_file_mmap_or_read};

/// Load a checkpoint from disk into a typed weight map.
/// # Errors
///
/// Returns `Err` if reading or parsing the source fails.
pub fn load_checkpoint(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    if SafetensorsLoader::can_load(path) {
        return load_safetensors(path, device);
    }
    #[cfg(feature = "gguf")]
    {
        use super::format::{FormatLoader, GgufLoader};
        if GgufLoader::can_load(path) {
            return GgufLoader::load(path, device);
        }
    }

    // A `.gguf` file is a KNOWN format that this build simply cannot serve:
    // `GgufLoader` is compiled out without the feature. Falling through to the
    // generic message reads like an unknown/corrupt file and sends the
    // operator looking at the wrong thing.
    #[cfg(not(feature = "gguf"))]
    if path.extension().is_some_and(|ext| ext == "gguf") {
        return Err(candle_core::Error::msg(format!(
            "cannot load '{}': GGUF support is not compiled into this build \
             (rebuild with --features gguf)",
            path.display()
        )));
    }

    Err(candle_core::Error::msg(format!(
        "No loader available for path: {}",
        path.display()
    )))
}

pub(crate) fn load_safetensors(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    use rayon::prelude::*;

    let files = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        find_safetensors_files(path)?
    };

    let mmap_results: Vec<Result<(std::path::PathBuf, Vec<u8>)>> = files
        .par_iter()
        .map(|path| {
            let bytes = load_file_mmap_or_read(path)?;
            Ok((path.clone(), bytes))
        })
        .collect();

    let tensor_vec: Vec<Result<Vec<(String, Tensor)>>> = mmap_results
        .into_par_iter()
        .map(|result| {
            let (_path, bytes) = result?;
            let file = safetensors::SafeTensors::deserialize(&bytes)
                .map_err(|e| candle_core::Error::msg(format!("deserialize failed: {e}")))?;
            file.tensors()
                .into_iter()
                .filter(|(name, _)| {
                    !name.contains("visual.") && !name.contains("vision_") && !name.contains("img_")
                })
                .map(|(name, view)| {
                    let tensor = convert_tensor(&view, device)?;
                    Ok((name, tensor))
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect();

    let mut weights = HashMap::new();

    for result in tensor_vec {
        let tensors = result?;
        for (name, tensor) in tensors {
            if weights.insert(name.clone(), tensor).is_some() {
                return Err(candle_core::Error::msg(format!(
                    "Duplicate weight '{name}'"
                )));
            }
        }
    }

    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_load_checkpoint_unsupported_format() {
        let temp_dir = TempDir::new().unwrap();
        let file = temp_dir.path().join("model.bin");
        std::fs::write(&file, b"test").unwrap();

        let result = load_checkpoint(&file, &Device::Cpu);
        assert!(result.is_err());
    }

    /// Vision-tower weights must be filtered OUT of a text checkpoint.
    ///
    /// `load_safetensors` drops tensors whose names contain `visual.`, `vision_`
    /// or `img_`. All five mutants of that predicate survived — negating it,
    /// relaxing `&&` to `||`, and deleting each `!` — because the only test in this
    /// file checks that an unsupported extension errors out. Nothing ever loaded a
    /// checkpoint containing a vision tensor.
    ///
    /// The filter is not cosmetic: a text model that keeps `visual.*` weights
    /// either fails to build (unknown parameter names) or, worse, silently
    /// consumes them.
    #[test]
    fn test_load_checkpoint_drops_vision_tower_weights() -> Result<()> {
        use safetensors::Dtype;
        use safetensors::tensor::{TensorView, serialize_to_file};

        let temp_dir = TempDir::new().unwrap();
        let path = temp_dir.path().join("model.safetensors");

        // Four tensors: one language, three that must be filtered — one per
        // pattern in the predicate, so deleting any single `!` or relaxing `&&`
        // to `||` shows up.
        let payload = vec![1.0f32, 2.0];
        let make = || TensorView::new(Dtype::F32, vec![2], bytemuck::cast_slice(&payload)).unwrap();
        let tensors = vec![
            ("model.layers.0.mlp.weight".to_string(), make()),
            ("visual.blocks.0.attn.weight".to_string(), make()),
            ("vision_tower.patch_embed.weight".to_string(), make()),
            ("img_projection.weight".to_string(), make()),
        ];
        serialize_to_file(tensors, None, &path).unwrap();

        let weights = load_checkpoint(&path, &Device::Cpu)?;

        assert!(
            weights.contains_key("model.layers.0.mlp.weight"),
            "the language weight must survive; got {:?}",
            weights.keys().collect::<Vec<_>>()
        );
        for dropped in [
            "visual.blocks.0.attn.weight",
            "vision_tower.patch_embed.weight",
            "img_projection.weight",
        ] {
            assert!(
                !weights.contains_key(dropped),
                "`{dropped}` must be filtered out; kept {:?}. Deleting a `!` or \
             relaxing `&&` to `||` lets vision weights through",
                weights.keys().collect::<Vec<_>>()
            );
        }

        // Sanity: the surviving tensor keeps its values.
        let got: Vec<f32> = weights["model.layers.0.mlp.weight"]
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(got, payload);

        Ok(())
    }
}
