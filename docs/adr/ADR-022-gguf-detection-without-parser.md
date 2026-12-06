# ADR-022: GGUF Detection Without a Parser

**Date:** 2026-12-06
**Status:** Accepted
**Context version:** v31.0

## Context

`crates/model/src/quantize/gguf.rs` provides `is_gguf_file`, and
`crates/model/src/loader/format.rs` registers a `GgufLoader` behind the `gguf`
Cargo feature. A `.gguf` checkpoint is therefore *detected* by the loader.

There is no parser behind that detection. Until v22.0 the module carried an
actionable `TODO(v20.7+)` marker; v22.0 GGUF-01 removed the marker and made the
stub honest:

- `load_gguf_tensors` returns `Err(..)` naming the deferred parser and pointing
  the operator at safetensors.
- `QuantizedTensor::dequantize_to_f32` returns an all-zeros tensor of the right
  shape — a shape-correct placeholder, not a dequantizer.

The decision this file records is **why the seam exists before the parser
does**, and what the seam is allowed to promise in the meantime. It had been
referenced as "ADR-009", but ADR-009 is the FP8 quantizer orphan-module
decision and does not discuss GGUF at all. Rather than keep pointing at an ADR
whose subject differs, this ADR states the GGUF-specific decision directly.

## Decision

Ship the **detection seam**; do not ship a parser.

### 1. Detection is cheap and useful on its own

`is_gguf_file` is an extension check — allocation-free, sync, no dependency on
the `gguf` crate. With it, a `.gguf` path produces

> "GGUF checkpoints are detected but not yet loadable in this build: the
> Q4_K_M/Q5_K/Q8_0 parser is deferred (ADR-022), so `X` cannot be served.
> Convert the checkpoint to safetensors and load that instead."

instead of the generic "unsupported checkpoint format". The operator learns
what the file is and what to do next, from the failure alone.

### 2. The `gguf` feature gates detection, not loading

Enabling `gguf` compiles the `gguf` crate dependency and the `GgufLoader`
registration. It does **not** make GGUF checkpoints servable. Every table that
describes the feature must say "format detection only"; calling it "GGUF model
loading" is the defect that made this ADR necessary.

### 3. Failure must be explicit, never silent

`load_gguf_tensors` returns `Err`, and `dequantize_to_f32` returns zeros. The
former is deliberate: returning an empty weight map would let the model
construct with zero weights and serve garbage, which is worse than refusing.
The latter is a placeholder whose return type forces the shape to be honest
until a real dequantizer replaces it — see "Consequences" for why that is a
liability rather than a comfort.

## Alternatives considered

- **Remove the GGUF seam entirely** until a parser exists. Rejected: the format
  is named in user-facing docs and in the `gguf` feature table, so a `.gguf`
  path would fall through to "unsupported format" — strictly less informative
  for the same operator.
- **Implement the parser now.** Rejected for scope: `Q4_K_M` alone is a
  block-quantization format with per-block scales and mins; a correct
  implementation plus tests is a milestone, not a table row. Deferring keeps
  the loader honest in the meantime.
- **Keep citing ADR-009.** Rejected: ADR-009 decides that an orphaned FP8
  module should be wired back into the module tree. It says nothing about
  GGUF, so a reader following the reference learns nothing about this decision.

## Consequences

Easier:

- A `.gguf` checkpoint fails with an actionable message instead of an opaque
  one.
- The loader's format-detection chain stays uniform: every known extension is
  recognised, and unsupported ones explain themselves.

Harder / new risks:

- **`dequantize_to_f32` returning zeros is a live trap.** A future caller that
  reaches it without going through `load_gguf_tensors` gets shape-correct,
  value-meaningless tensors and no error. Any real GGUF work must replace it
  before any other code path may call it. Pinned by
  `quantize::types::tests::dequantize_to_f32_is_a_zero_filling_stub` and its
  `dequantize_to_f16_inherits_the_zero_filling_stub` sibling: both fixtures
  carry a NON-ZERO `data` payload, so they fail the moment the stub starts
  honouring its inputs — which is the signal to update this section.
- **The `gguf` feature's name invites the wrong assumption.** It reads as
  "GGUF support"; it means "GGUF recognition". The doc tables are the only
  place that distinction is visible, so they must stay accurate.
- The `gguf` crate is declared unconditionally as `optional` and the feature
  gates it, which `cargo machete` reports as an unused dependency; the
  rationale is recorded in `docs/reference/feature-matrix.md`.

## Related

- ADR-002 — the feature-flag design that introduced the `gguf` feature.
- `.planning/milestones/v22.0-phases/36-critical-bug-fixes-v22-1/36-SUMMARY.md`
  — the GGUF-01 entry that removed the actionable TODO and made the stub
  explicit.
