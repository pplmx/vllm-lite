//! Unit tests for `ModelLoaderBuilder`.
//!
//! Exercises the builder state machine end-to-end against an ephemeral
//! `TempDir` (each test creates its own config.json so there is no
//! shared filesystem state). Covers:
//!
//! - defaults: `ModelLoader::new(Device::Cpu)` seeds `num_kv_blocks = 1024`.
//! - builder missing-fields: build without `model_dir` returns `Err`.
//! - config-file ingestion: `with_model_dir` parses the JSON and
//!   records the resolved path.
//! - `with_kv_blocks` overrides the default capacity.
//! - getter surface (`device`, `config_json`, `architecture`) returns
//!   what was loaded.
//! - generic config deserialisation: `load_config::<T>()` round-trips a
//!   user type via the parsed JSON.
//! - malformed JSON: build fails before load.
//! - `Clone`: cloned loader sees the same `model_dir` / `num_kv_blocks`.
//! - stub-architecture gating: gemma3 etc. are flagged as `is_stub()`
//!   and rejected by `load()` unless `with_allow_stub(true)` is set.
use super::*;
use tempfile::TempDir;

#[derive(serde::Deserialize, Debug, PartialEq)]
struct TestConfig {
    test: String,
}

#[test]
fn test_builder_new() {
    let loader = ModelLoader::new(Device::Cpu);
    assert_eq!(loader.inner.num_kv_blocks, 1024);
}

#[test]
fn test_builder_requires_model_dir() {
    let loader = ModelLoader::builder(Device::Cpu).build();
    assert!(loader.is_err());
}

#[test]
fn test_builder_with_config_file() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();

    assert_eq!(loader.inner.model_dir, temp_dir.path().to_str().unwrap());
    assert_eq!(loader.inner.num_kv_blocks, 1024);
}

#[test]
fn test_builder_with_kv_blocks() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .with_kv_blocks(2048)
        .build()
        .unwrap();
    assert_eq!(loader.inner.num_kv_blocks, 2048);
}

#[test]
fn test_device_getter() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();
    let _device = loader.device();
}

#[test]
fn test_config_json_getter() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();
    let json = loader.config_json();
    assert_eq!(
        json.get("model_type").and_then(|v| v.as_str()),
        Some("llama")
    );
}

#[test]
fn test_load_config_generic() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"test": "value"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();

    let config: TestConfig = loader.load_config().unwrap();
    assert_eq!(config.test, "value");
}

#[test]
fn test_load_config_invalid_json() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, "invalid json").unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build();

    assert!(loader.is_err());
}

#[test]
fn test_clone() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();
    let cloned = loader.clone();
    assert_eq!(loader.inner.model_dir, cloned.inner.model_dir);
    assert_eq!(loader.inner.num_kv_blocks, cloned.inner.num_kv_blocks);
}

#[test]
fn test_architecture_getter() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, r#"{"model_type": "llama"}"#).unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();
    let arch = loader.architecture();
    assert_eq!(arch, ConfigArchitecture::Llama);
}

#[test]
fn test_stub_architecture_rejected_without_allow_stub() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{"model_type": "gemma3", "hidden_size": 128}"#,
    )
    .unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();

    let caps = loader.detected_capabilities().unwrap();
    assert!(caps.is_stub());

    match loader.load() {
        Err(e) => {
            let msg = e.to_string();
            assert!(msg.contains("stub"), "expected stub error, got: {msg}");
        }
        Ok(_) => panic!("expected stub architecture to be rejected"),
    }
}

#[test]
fn test_stub_architecture_passes_capability_gate_with_allow_stub() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{"model_type": "gemma3", "hidden_size": 128}"#,
    )
    .unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .with_allow_stub(true)
        .build()
        .unwrap();

    match loader.load() {
        Err(e) => {
            let msg = e.to_string();
            assert!(
                !msg.contains("cannot be used for inference"),
                "should pass stub gate, got: {msg}"
            );
        }
        Ok(_) => panic!("expected weight load to fail without checkpoint files"),
    }
}

/// Every name in the architecture map must resolve to its own variant.
///
/// The only test that reads `architecture()` writes `{"model_type": "llama"}`,
/// which falls through to the `_ => Llama` arm — so deleting the `qwen3`,
/// `qwen3.5`, `gemma4` or `mixtral` arms all survived. A model would then be
/// silently built as Llama, which fails deep in weight loading rather than at
/// detection.
#[test]
fn test_architecture_maps_every_registered_name() {
    // `detect` reads `model_type` (and the architecture registry keys off it),
    // so each fixture is the minimal config that selects that arch.
    for (model_type, expected) in [
        ("mistral", ConfigArchitecture::Mistral),
        ("qwen3", ConfigArchitecture::Qwen3),
        ("qwen2", ConfigArchitecture::Qwen3),
        ("qwen3.5", ConfigArchitecture::Qwen35),
        ("gemma4", ConfigArchitecture::Gemma4),
        ("mixtral", ConfigArchitecture::Mixtral),
        ("llama", ConfigArchitecture::Llama),
    ] {
        let temp_dir = TempDir::new().unwrap();
        let config_path = temp_dir.path().join("config.json");
        std::fs::write(
            &config_path,
            format!(r#"{{"model_type": "{model_type}", "hidden_size": 64}}"#),
        )
        .unwrap();

        let loader = ModelLoader::builder(Device::Cpu)
            .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
            .build()
            .unwrap();

        // `architecture()` must be right on a COLD registry. It used to call
        // `detect` without first running `register_all_archs` (which
        // `capabilities()` does), so the very first call returned `Llama` for
        // every model and only later calls — after something else populated
        // the map — were correct.
        let after = loader.architecture();
        assert_eq!(
            after, expected,
            "model_type `{model_type}` must map to {expected:?}; falling back \
             to Llama means the arm was deleted"
        );
    }
}

/// `capabilities()` must return `Some` for a detected architecture.
///
/// It is a SEPARATE method from `detected_capabilities()` (which the tests
/// above use): the public one returns `Option` and is what callers consult to
/// refuse a request with 501. Replacing its body with `None` survived, because
/// nothing asserted the `Some` case — and a permanent `None` would make every
/// model look like an unknown architecture.
#[test]
fn test_capabilities_returns_some_for_a_detected_architecture() {
    let temp_dir = TempDir::new().unwrap();
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(
        &config_path,
        r#"{"model_type": "qwen3", "hidden_size": 64, "num_attention_heads": 4}"#,
    )
    .unwrap();

    let loader = ModelLoader::builder(Device::Cpu)
        .with_model_dir(temp_dir.path().to_str().unwrap().to_string())
        .build()
        .unwrap();

    let caps = loader.capabilities();
    assert!(
        caps.is_some(),
        "a detected architecture must yield capabilities; `None` means \
         \"unknown, refuse with 501\" and would disable every model"
    );
}
