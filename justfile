# Show help
default:
    @just --list

init:
    uv tool install prek
    uv tool install rumdl
    uv tool install ruff
    uv tool install rust-just

# Build release binary
build:
    cargo build --release

# Run tests with nextest (skips #[ignore] slow tests)
# GPU-first: when CUDA is available, distributes tests across all GPUs
# via nextest hash partitioning (CUDA_VISIBLE_DEVICES per partition).
# Falls back to sequential CPU execution when no GPU is present.
nextest:
    #!/usr/bin/env bash
    set -euo pipefail
    NUM_GPUS=$(nvidia-smi --query-gpu=count --format=csv,noheader 2>/dev/null | head -1 || echo "0")
    if [ "$NUM_GPUS" -ge 2 ]; then
        echo "Distributing nextest across $NUM_GPUS GPUs (GPU-first)..."
        pids=()
        for i in $(seq 0 $((NUM_GPUS - 1))); do
            CUDA_VISIBLE_DEVICES=$i cargo nextest run --workspace --all-features \
                --partition "hash:$(($i + 1))/$NUM_GPUS" --no-fail-fast &
            pids+=($!)
        done
        fail=0
        for pid in "${pids[@]}"; do
            wait "$pid" || fail=1
        done
        exit $fail
    elif [ "$NUM_GPUS" -eq 1 ]; then
        echo "Single GPU detected; running nextest with CUDA feature..."
        CUDA_VISIBLE_DEVICES=0 cargo nextest run --workspace --all-features --no-fail-fast
    else
        echo "No GPUs detected; falling back to CPU nextest..."
        cargo nextest run --workspace --all-features --no-fail-fast
    fi

# Faster local loop: no checkpoint smoke, fail-fast, default features only
nextest-fast:
    cargo nextest run --workspace --no-fail-fast -P optimized

# `nextest` runs `--all-features`, which cannot compile the
# `#[cfg(not(feature = "..."))]` arms at all, so the tests guarding those
# arms (a .gguf path naming the missing `gguf` feature, multi_node.enabled
# rejected without `multi-node`) are silently skipped by the main gate.
#
# Test with DEFAULT features only — `ci` runs both for this reason.
nextest-default:
    cargo nextest run --workspace --no-fail-fast

# Run nextest including all tests (with #[ignore])
nextest-all:
    cargo nextest run --release --workspace --all-features --run-ignored all --no-fail-fast

# Run the full GPU integration test suite with multi-GPU acceleration.
# Auto-detects GPU count and distributes tests across all available GPUs:
#   - Rust tests via nextest hash partitioning (CUDA_VISIBLE_DEVICES per partition)
#   - Model loading tests in parallel (one model per GPU)
#   - Tensor parallel tests scaling to the GPU count (2, 4, then 8-way)
# Requires: release binary at ./target/release/vllm-server, models in /models/
# Usage: just gpu-test [phase]   (phase = 1|2|3|4|5|all, default: all)
gpu-test PHASE="all":
    scripts/gpu_integration_test.sh "{{PHASE}}"

# Run nextest tests distributed across all GPUs for maximum throughput.
# Delegates to `just nextest` which auto-detects GPU count and partitions
# the workspace test suite across all GPUs via nextest --partition hash.
# Example: just nextest-gpu  (auto-detects GPU count)
nextest-gpu:
    just nextest

# On-disk checkpoint integration tests (ignored by default in `just nextest`)
nextest-checkpoint:
    cargo nextest run -p vllm-model --all-features --no-fail-fast -P checkpoint \
        --test qwen3_integration --test qwen3_token_pipeline --test arch_checkpoint_smoke \
        --test checkpoint_loading_tests --run-ignored all

# Format code
fmt-check:
    cargo fmt --all --check

# Run clippy (CI style)
clippy:
	# Denies correctness/suspicious/perf. Pedantic/nursery are visible as warnings
	# but not blocking. See `just clippy-pedantic` for pedantic-only view.
	cargo clippy --all-targets --workspace --all-features -- \
		-D clippy::correctness \
		-D clippy::suspicious \
		-D clippy::perf

# Run clippy with pedantic+nursery warnings visible (local use, not CI)
clippy-pedantic:
	# Adds pedantic+nursery warnings on top of deny-tier lints.
	cargo clippy --all-targets --workspace --all-features -- \
		-W clippy::pedantic \
		-W clippy::nursery \
		-D clippy::correctness \
		-D clippy::suspicious \
		-D clippy::perf

# Check documentation (CI style)
doc-check:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --document-private-items --workspace --all-features

# Run quick read-only checks (does NOT modify source). Use `just autofix`
# to apply auto-fixes, or `just fix` for both clippy-fix and fmt.
# Run quick read-only checks (does NOT modify source).
quick: fmt-check clippy doc-check doctest nextest

# Engineering-quality §8: `just check` is the documented three-entry
# alias for the local-loop recipe. We keep `quick` as the canonical
# name (older muscle memory) and expose `check` alongside it so the
# engineering-quality doc stays accurate.
# Alias for `quick`: read-only local check loop.
check: quick

# Run doctest examples (///  blocks) — exercises doc-comment code as tests.
doctest:
    cargo test --doc --workspace --all-features --no-fail-fast

# Auto-fix all fixable lints and format issues. Mutates the working tree —
# use `just quick` if you want a non-mutating verification pass instead.
#
# Preferred path uses `cargo-fixit` (github.com/crate-ci/cargo-fixit), a faster
# drop-in replacement for `cargo fix` + `cargo clippy --fix` (harvests
# machine-applicable rustfix suggestions from one JSON diagnostic pass and
# batches independent packages). Falls back to the legacy two-step commands
# when cargo-fixit isn't installed. Install via:
#   cargo install cargo-fixit --locked
# Its own MSRV is 1.95, but the installed prebuilt binary drives any cargo.
autofix:
	@if command -v cargo-fixit >/dev/null 2>&1; then \
		cargo fixit --clippy --all-targets --workspace --all-features --allow-dirty --allow-staged; \
	else \
		echo "cargo-fixit not found; falling back to cargo fix + cargo clippy --fix"; \
		cargo fix --allow-dirty --allow-staged --all-targets --workspace --all-features; \
		cargo clippy --fix --allow-dirty --allow-staged --all-targets --workspace --all-features -- \
			-D clippy::correctness \
			-D clippy::suspicious \
			-D clippy::perf; \
	fi
	cargo fmt --all

# Legacy alias for `autofix`. Kept so existing muscle-memory commands still work.
fix: autofix

# Phase 12e: cargo-public-api baseline diff — fails if the public API of
# any workspace crate grows without a corresponding CHANGELOG entry.
# Shrinking is allowed (the baseline IS the record of what we removed).
# Fail if the public API grew without a CHANGELOG entry.
public-api-check:
    bash .planning/phase-12e/check-public-api.sh

# Regenerate committed public-API baselines (run after intentional API changes).
public-api-baseline:
    bash .planning/phase-12e/refresh-baselines.sh

# === Doc coverage gate (Phase 31-E) ===
# Print the per-crate and workspace /// doc coverage. Use
# `just doc-coverage-real` to blank out test mods / hidden /
# derive-generated items for a more honest number.
# Print per-crate and workspace /// doc coverage.
doc-coverage:
    bash scripts/doc_coverage.sh

# Same as `doc-coverage` but with the `real` filter (excludes
# `#[cfg(test)]` / `#[doc(hidden)]` / derive-generated items).
# Doc coverage with #[cfg(test)] / #[doc(hidden)] items excluded.
doc-coverage-real:
    bash scripts/doc_coverage.sh --real

# Phase 31-E doc-coverage gate. Reads the per-crate JSON from
# `scripts/doc_coverage.sh --real json`, aggregates to a single
# workspace `real_pct`, and exits non-zero if it drops below
# the threshold (default 65%, matches the v31.0 master plan).
# Override via the env var DOC_COVERAGE_MIN.
# Fail if real doc coverage is below DOC_COVERAGE_MIN (default 65%).
doc-coverage-check:
    #!/usr/bin/env bash
    set -euo pipefail
    THRESHOLD="${DOC_COVERAGE_MIN:-65.0}"
    json="$(bash scripts/doc_coverage.sh --real json)"
    real_pct="$(echo "$json" | python3 -c "
    import sys, json
    data = json.load(sys.stdin)
    total = sum(int(c.get('real_total', 0)) for c in data.values())
    doc = sum(int(c.get('real_documented', 0)) for c in data.values())
    print(f'{(doc/total)*100:.2f}' if total else '0.00')
    ")"
    echo "workspace real doc coverage: ${real_pct}% (target >= ${THRESHOLD}%)"
    python3 -c "
    import sys
    threshold = float('${THRESHOLD}')
    actual = float('${real_pct}')
    if actual < threshold:
        print(f'FAIL: doc coverage {actual}% below threshold {threshold}%', file=sys.stderr)
        sys.exit(1)
    "

# === Release manifest (GOV-01) ===
# Print the release manifest derived from [workspace.package] version.
# Use this to preview what `release.yml` will see on tag push.
# Preview the release manifest `release.yml` derives on tag push.
release-manifest:
    bash scripts/release-manifest.sh

# Validate a candidate tag against the workspace version. Exits 1 if
# they disagree. Use before tagging to catch typos.
# Validate a candidate release tag against the workspace version.
release-manifest-validate TAG:
    bash scripts/release-manifest.sh --validate "{{TAG}}" > /dev/null

# Write the manifest to target/release-manifest.env so it can be
# sourced in another shell / CI step.
# Write target/release-manifest.env for another shell / CI step.
release-manifest-write:
    bash scripts/release-manifest.sh --out target/release-manifest.env

# Run all CI checks (skips #[ignore] slow tests)
ci: fmt-check clippy doc-check doctest nextest nextest-default public-api-check doc-coverage-check

# Run the full CI gate including security checks (audit + deny). Requires
# `cargo-audit` and `cargo-deny` installed locally.
ci-all: fmt-check clippy doc-check doctest nextest nextest-default public-api-check doc-coverage-check security

# Engineering-quality §8: `just ci-full` is the documented three-entry
# alias for the full-gate recipe. We keep `ci-all` as the canonical
# name (more precise — "all" = security + everything) and expose
# `ci-full` alongside it so the engineering-quality doc stays
# accurate.
# Alias for `ci-all`: every gate including security audit + deny.
ci-full: ci-all

# Legacy `fix` recipe removed — replaced by `autofix` (true meaning) and
# `quick` (read-only). Old `fix` is now an alias for `autofix` defined above.

# Generate documentation
doc:
    cargo doc --no-deps --open

# Generate coverage report (requires cargo-tarpaulin)
cov:
    cargo tarpaulin --all-features --workspace --exclude-files 'src/bin/*'

# Clean build artifacts
clean:
    cargo clean

#
# `cargo clean` throws away every dependency rlib, so the next test run
# recompiles the whole workspace. In practice the bulk of `target/` is NOT
# dependencies: `[profile.dev] debug = true` gives every test executable
# ~200 MB of debug info, and `cargo nextest` builds one per integration-test
# target. Measured in this repo after a mutation-scan session: 806 test
# executables held 147 GB of a 159 GB `deps/`, while all `.rlib`/`.rmeta`
# together were under 10 GB.
#
# Deleting just the executables (extensionless + executable is exactly how
# cargo names them; libraries are `.rlib`/`.rmeta`/`.so`/`.a`) frees that
# space and costs only a RELINK of the test binaries — measured 21 s to
# rebuild and run `-p vllm-core --all-features` (999 tests), versus a full
# recompile after `cargo clean`.
#
# What this does NOT reclaim: incremental state, build-script output, and
# render/doc output. `target/debug/incremental` also grows without bound
# (23 GB was observed here) and is equally safe to delete — it is a pure
# cache. Both are here because a filesystem full enough to break the linker
# ("No space left on device" / "ld terminated with signal 7 [Bus error]")
# is a confusing failure to diagnose from the error message alone.
# Check that every recipe's `just --list` description reads as a summary.
justfile-descriptions-check:
    @python3 scripts/check_justfile_descriptions.py

# Reclaim disk without paying a full rebuild: drop test binaries only.
clean-test-bins:
    #!/usr/bin/env bash
    set -euo pipefail
    before=$(du -sm target/debug/deps 2>/dev/null | cut -f1 || echo 0)
    find target/debug/deps -maxdepth 1 -type f -executable ! -name '*.*' -delete
    rm -rf target/debug/incremental
    after=$(du -sm target/debug/deps 2>/dev/null | cut -f1 || echo 0)
    echo "reclaimed $((before - after)) MiB from target/debug/deps (plus target/debug/incremental)"
    echo "test binaries will be RELINKED on the next test run (deps stay cached)"

# Run all benchmarks (CPU; ~5-10 min)
bench:
    cargo bench --workspace --all-features --no-fail-fast -- --output-format bencher

# Run quick benchmarks (core radix cache only)
bench-quick:
    cargo bench -p vllm-core --bench radix_cache -- --sample-size 10

# Run one core-layer benchmark GROUP by name (e.g. `batch_building`).
# Searches every target under `crates/core/benches/` via the harness filter,
# which is what `docs/perf/v27-profile-batch.md` asks for when it says
# `just bench-core-one batch_building`. Pass a second argument to restrict
# to one bench target.
# Run one core-layer benchmark group by name (e.g. `batch_building`).
bench-core-one FILTER *EXTRA:
    cargo bench -p vllm-core --no-fail-fast -- --sample-size 10 {{FILTER}} {{EXTRA}}
# Run a single model-layer bench by name (H-2 to H-5)
# On CPU-only environments these run a tiny smoke test + eprintln warning;
# on GPU runners they exercise full standard qwen3-class dimensions.
# Run one model-layer bench by name (CPU smoke or full GPU dimensions).
bench-model-one BENCH:
    cargo bench -p vllm-model --bench {{BENCH}} -- --sample-size 10

# Run all model-layer benches (CPU smoke only; ~1 min total on CPU)
bench-model:
    cargo bench -p vllm-model --no-fail-fast -- --sample-size 10

# Run all benchmarks (core + model benches)
bench-all: bench bench-model

# Run cargo audit (ignores RUSTSEC-2024-0436 paste unmaintained — see SECURITY.md)
audit:
    cargo audit --ignore RUSTSEC-2024-0436 --deny warnings

# Run cargo audit (strict; will report the paste INFO warning)
audit-strict:
    cargo audit

# Run cargo-deny license/bans/advisories checks (requires cargo-deny installed)
deny:
    cargo deny check

# Run cargo-deny (advisories only — useful for quick CI signal)
deny-advisories:
    cargo deny check advisories

# Run all security gates (audit + deny) — local pre-push / pre-merge gate
security: audit deny

# Build fuzz binaries (debug). Requires nightly for sanitizer coverage.
# Use `just fuzz-build` before `just fuzz-smoke` / `just fuzz TARGET` so the
# release artifact is cached.
# Build fuzz binaries (debug) so a later `just fuzz` reuses the artifact.
fuzz-build:
    cargo +nightly fuzz build --fuzz-dir fuzz

# Run a short fuzzing smoke test against every target (~10s each).
# Iterates over all targets because `cargo fuzz run` requires a target name.
fuzz-smoke:
    sh -c 'set -e; for t in $(cargo +nightly fuzz list --fuzz-dir fuzz); do echo "==> Fuzzing $t (10s)"; cargo +nightly fuzz run "$t" --fuzz-dir fuzz -- -max_total_time=10; done'

# Run a specific fuzz target for ~60s.
fuzz TARGET:
    cargo +nightly fuzz run {{TARGET}} --fuzz-dir fuzz -- -max_total_time=60

# List available fuzz targets.
fuzz-list:
    cargo +nightly fuzz list --fuzz-dir fuzz

# Re-run a fuzz target with a specific crash artifact for debugging.
# Usage: `just fuzz-repro TARGET CRASH_FILE`
# Example: `just fuzz-repro app_config_yaml fuzz/artifacts/app_config_yaml/crash-deadbeef`
fuzz-repro TARGET CRASH:
    cargo +nightly fuzz run {{TARGET}} --fuzz-dir fuzz {{CRASH}}

# === Mutation testing (v30.0 Phase K) ===
# Generate baseline mutation scan for an entire module under vllm-core.
# Usage: `just mutants MODULE` where MODULE is a path relative to
# crates/core/src (e.g. `scheduler`, `scheduler/policy`, `sampling.rs`).
# - For directories: pass `scheduler` or `scheduler/policy`
# - For single files: pass `sampling.rs` (include the extension)
# NOTE: First run downloads and caches mutants tool (~minutes), subsequent
# runs reuse the cache. A full scheduler scan takes ~30-60 min on 4 cores.
#
# This recipe does NOT pass `--baseline skip`. The flag used to work around
# `test_end_to_end_engine_with_cuda_graph_config`, which asserted CUDA-graph
# readiness in a build that never captured a graph. That test became
# `#[cfg(feature = "cuda-graph")]`-gated (and now captures before asserting),
# so it no longer runs in the default-feature build the scan uses. Verified
# green on the unmutated tree for sampling.rs, engine/**, scheduler/policy
# and speculative/** under default features, plus engine/cuda_graph.rs under
# `cuda-graph` and `--all-features`.
#
# Keeping the baseline check is the point: it is the only thing that tells
# you the suite you are mutating against actually passes. A failing baseline
# now stops the scan loudly instead of producing a score computed from a
# broken suite.
# Run a mutation scan over one module (e.g. `just mutants scheduler/policy`).
mutants MODULE:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="crates/core/src/{{MODULE}}"
    # `cargo mutants --file` takes a GLOB, not a directory: passing a bare
    # directory matched no files and the scan silently examined nothing
    # (verified: `--file crates/core/src/scheduler/policy` lists 0 mutants,
    # `--file 'crates/core/src/scheduler/policy/**/*.rs'` lists 14).
    if [ -d "$TARGET" ]; then
        FILE_ARGS="--file=${TARGET}/**/*.rs"
    elif [ -f "$TARGET" ]; then
        FILE_ARGS="--file=$TARGET"
    elif [ -f "${TARGET}.rs" ]; then
        FILE_ARGS="--file=${TARGET}.rs"
    else
        echo "Path not found: $TARGET (or ${TARGET}.rs)" >&2
        exit 1
    fi
    # `--test-tool nextest` matters for the SCORE, not just for speed. The
    # default `cargo test` runner has no per-test timeout, so a mutation that
    # turns a loop counter into `i *= 1` (an infinite loop) runs until
    # cargo-mutants' own `--timeout` kills the whole cycle and the mutant is
    # recorded as TIMEOUT — which the score counts as undetected. nextest's
    # `slow-timeout` terminates the hung test and reports a failure, so those
    # mutants become CAUGHT. A hang the suite detects is not the same as one
    # it does not.
    #
    # `--timeout` must exceed nextest's own termination threshold, or the
    # per-mutant budget expires first and the TIMEOUTs come straight back.
    # `.config/nextest.toml` default profile is
    # `slow-timeout = { period = "30s", terminate-after = 2, grace-period =
    # "10s" }`, i.e. ~70s before nextest gives up on a hung test — so the old
    # 60s budget produced SIX timeouts here, worse than the 2 it replaced.
    # Measured on `scheduler/engine/state/batch.rs` (67 mutants):
    #   60s + nextest  -> 6 timeouts
    #   120s + nextest -> 0 timeouts, 55 caught
    #   180s + nextest -> 0 timeouts, 55 caught
    # 120s is the floor that works; raise `slow-timeout` only with this
    # budget, or the two drift apart again.
    #
    # Do NOT put a comment inside the continuation list below: bash removes the
    # backslash-newline first, so the comment swallows the rest of the logical
    # line and the following flag becomes a command. That is exactly how
    # `--timeout 60` came to be executed as a command (exit 127) after the
    # recipe had already run the whole scan.
    cargo mutants \
        --package vllm-core \
        "$FILE_ARGS" \
        --test-tool nextest \
        --timeout 120 \
        --jobs $(($(nproc) > 8 ? 8 : $(nproc))) \
        --output .mutants-out/ \
        --shuffle

# Run a mutation scan with a cargo feature enabled.
#
# `#[cfg(feature = "...")]` blocks are compiled OUT of the default scan, so
# their mutants report as MISSED no matter how well they are tested. Measured on
# `scheduler/**` (601 mutants): default features leave 86 survivors,
# `--features multi-node` leaves 8 — the gap is the distributed-KV wiring and
# the per-block chain-hash arithmetic, none of which even exists without the
# feature. Use this recipe for any module with cfg-gated code.
#
# Usage: `just mutants-featured scheduler multi-node`
mutants-featured MODULE FEATURE:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="crates/core/src/{{MODULE}}"
    if [ -d "$TARGET" ]; then
        FILE_ARGS="--file=${TARGET}/**/*.rs"
    elif [ -f "$TARGET" ]; then
        FILE_ARGS="--file=$TARGET"
    elif [ -f "${TARGET}.rs" ]; then
        FILE_ARGS="--file=${TARGET}.rs"
    else
        echo "Path not found: $TARGET (or ${TARGET}.rs)" >&2
        exit 1
    fi
    cargo mutants \
        --package vllm-core \
        "$FILE_ARGS" \
        --features {{FEATURE}} \
        --test-tool nextest \
        --timeout 120 \
        --jobs $(($(nproc) > 8 ? 8 : $(nproc))) \
        --output .mutants-out/ \
        --shuffle

# Run a mutation scan over BOTH feature states of a `cfg`-pair module.
#
# A file that carries a `#[cfg(feature = "x")]` copy AND a
# `#[cfg(not(feature = "x"))]` copy (the stub pattern used by
# `engine/cuda_graph.rs` and `engine/distributed_kv.rs`) cannot be scored by one
# scan: each build compiles exactly one copy, so the other copy's mutants are
# dead code and ALWAYS report MISSED, however good the tests are.
#
# Measured on those two files: `--all-features` leaves 3 survivors, all in the
# `not(...)` stubs; a default-feature scan leaves 13, most of them in the
# `feature` copies. Neither number is a test gap — they are each other's dead
# halves. The union of the two runs is the real score, which is why the recipe
# runs both and prints a combined verdict.
#
# Usage: `just mutants-cfg-pair engine/cuda_graph.rs cuda-graph`
mutants-cfg-pair FILE FEATURE:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="crates/core/src/{{FILE}}"
    if [ ! -f "$TARGET" ]; then
        echo "Path not found: $TARGET" >&2
        exit 1
    fi
    JOBS=$(($(nproc) > 8 ? 8 : $(nproc)))
    # `cargo mutants --output DIR` creates DIR but not DIR's parent, so both
    # runs used to die with "create output parent directory" on a clean tree
    # and, because each is `|| true`, the script then reported "no survivors"
    # for a scan that never ran. Create the parent explicitly.
    mkdir -p .mutants-out
    echo "== {{FILE}} with --features {{FEATURE}} (live = the feature copy)"
    # No `--all-features` here: passing it alongside `--features FEATURE`
    # makes cargo build every feature, which is a DIFFERENT compilation unit
    # from "default + FEATURE". The two are equivalent only for a module whose
    # single cfg is FEATURE, and silently so — the scan would be labelled
    # "with --features X" while compiling everything.
    cargo mutants --package vllm-core --file="$TARGET" \
        --features {{FEATURE}} --test-tool nextest --timeout 120 --jobs "$JOBS" \
        --output .mutants-out/on/ --shuffle || true
    echo
    echo "== {{FILE}} with DEFAULT features (live = the not(...) copy)"
    cargo mutants --package vllm-core --file="$TARGET" \
        --test-tool nextest --timeout 120 --jobs "$JOBS" --output .mutants-out/off/ --shuffle || true
    echo
    echo "== survivors per run (a line in ON is normally dead in OFF and vice versa)"
    for run in on off; do
        echo "-- $run"
        # Read `missed.txt`, not `mutants.json`: cargo-mutants 27.x's
        # `mutants.json` lists each mutant's diff/span/replacement and carries
        # NO outcome field, so `select(.status == "SURVIVED")` matched nothing
        # and this loop printed nothing even with survivors. The outcomes live
        # in the per-category .txt files.
        if [ -s .mutants-out/$run/mutants.out/missed.txt ]; then
            cat .mutants-out/$run/mutants.out/missed.txt
        else
            echo "   (no survivors, or no scan output)"
        fi
    done

# Survivors come from `missed.txt` / `timeout.txt`, not from `mutants.json`:
# cargo-mutants 27.x writes no outcome field into `mutants.json`, so the
# previous `select(.status == "SURVIVED")` always printed nothing.
# Render a human-readable summary of the latest mutation scan.
mutants-report:
    @test -d .mutants-out/mutants.out || (echo "no .mutants-out/mutants.out/ — run \`just mutants MODULE\` first"; exit 1)
    @if [ -s .mutants-out/mutants.out/missed.txt ] || [ -s .mutants-out/mutants.out/timeout.txt ]; then \
        for outcome in missed timeout; do \
            if [ -s .mutants-out/mutants.out/$outcome.txt ]; then \
                echo "=== $outcome ==="; \
                head -30 .mutants-out/mutants.out/$outcome.txt; \
            fi; \
        done; \
    else \
        echo "no undetected mutants"; \
    fi

# Remove the mutation output directory.
mutants-clean:
    rm -rf .mutants-out

# Print mutation score: caught / (caught + missed + timeout) as a percentage.
# `timeout` counts as undetected (a hang is not a detection), matching
# `scripts/check_mutation_score.sh`.
mutants-score:
    @test -f .mutants-out/mutants.out/mutants.json || (echo "no scan yet — run \`just mutants MODULE\` first"; exit 1)
    @./scripts/check_mutation_score.sh .mutants-out/mutants.out 0 | head -1

# Test the mutation-score gate itself (arithmetic, counting rules, exit codes).
# Runs on synthetic artifact directories — no scan, no compile, sub-second.
mutants-score-test:
    @bash scripts/test_check_mutation_score.sh

# Test the exclusion-rot checker: verify it diagnoses a missing
# `cargo-mutants` instead of reporting every exclusion as STALE.
mutants-exclusions-test:
    @python3 scripts/test_check_mutant_exclusions.py

# Run mutation scan with baseline regression check (used in CI / pre-merge).
# Usage: `just mutants-ci MODULE BASELINE_PCT`
# Example: `just mutants-ci scheduler 99.5`
# Exit code 0 if score >= BASELINE_PCT, non-zero otherwise.
mutants-ci MODULE BASELINE:
    just mutants {{MODULE}}
    @./scripts/check_mutation_score.sh .mutants-out/mutants.out {{BASELINE}}
