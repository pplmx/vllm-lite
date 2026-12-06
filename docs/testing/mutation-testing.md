# Mutation Testing (v30.0 Phase K)

## Why

Property-based tests (v28.0) and fuzz tests (v29.0) validate that **known
invariants hold** for arbitrary inputs. They do not validate that tests
**fail when logic changes**. Mutation testing inverts the question:
"if a developer accidentally introduces a bug, do the existing tests catch it?"

A mutation testing tool (cargo-mutants) systematically applies small
syntactic changes ("mutations") to production code and re-runs the test
suite. A test that passes against both the original and mutated code is
"weak" — it does not actually validate the mutated logic.

## v30.0 Phase K Outcomes

### Follow-up: `engine/**` survivors closed

A full `engine/**` scan (`--all-features`, 228 mutants) left six survivors. A
second default-feature scan of the three `cfg`-pair files showed five of them
were dead `#[cfg(not(...))]` copies, caught in the build that compiles them.
The sixth was a **real gap**, now covered by
`spec_dispatch::tests::bonus_token_is_skipped_when_the_backend_returns_short_logits`:

`spec_dispatch/verify.rs:221` — `bonus_offset + vocab_size <= logits.len()`
relaxed to `-`. Every fixture returned one logit position per verify token, so
`bonus_offset + vocab_size == logits.len()` and the two spellings agreed
everywhere. A backend may legally return a SHORTER logits vector (the trait
promises "per-token logits", not a specific length), and with `-` the guard
passes on a truncated vector, so the following slice panics — killing the
engine thread mid-step instead of emitting the accepted drafts without a bonus.
The new fixture returns one position short and asserts the drafts still flow.

Two of the six survivors also exposed a **test-quality** problem worth naming:
the first pass at `step_count_advances_one_per_step` and the `is_healthy`
loop test used FIXED `sleep`s to let the engine loop accumulate errors. The
error path sleeps `max_interval` between attempts, so under the 8-way parallel
build contention of a mutation scan the loop got through only one retry inside
the window and the test failed on the UNMUTATED tree. Both tests now poll the
shared `TraceCapture` for the events they need
(`wait_for_captured_events`), which is bounded rather than racy.

Scanned 4 core modules, found and fixed 1 real test gap:

| Module                           | Total Mutants |  Caught | Missed | Mutation Score |
| -------------------------------- | ------------: | ------: | -----: | -------------: |
| `crates/core/src/scheduler/**`   |           443 |    443* |      0 |           100% |
| `crates/core/src/sampling.rs`    |            88 |      88 |      0 |           100% |
| `crates/core/src/speculative/**` |           219 |     162 |      0 |           100% |
| `crates/core/src/engine/**`      |           157 |     141 |      0 |           100% |
| **Total**                        |       **907** | **834** |  **0** |       **100%** |

*scheduler had 2 flaky timeouts that were caught on retry.

### Real Bug Found: `Engine::cuda_graph_enabled`

Discovered during K-2.1d: the mutation `replace Engine::cuda_graph_enabled -> bool with true`
in the `#[cfg(not(feature = "cuda-graph"))]` branch was not caught. Root cause:
`cuda_graph_integration.rs:148` asserts `cuda_graph_enabled()` returns `true`
but runs in non-cuda-graph build where the function returns `false`, so the
test fails on baseline. The `--baseline skip` workaround in the justfile
recipe meant cargo-mutants ignored the broken test entirely.

**Fix (K-2.3):** added `test_cuda_graph_disabled_when_feature_off` (cfg-gated
to non-cuda-graph build) that asserts `!engine.cuda_graph_enabled()`. The
mutation is now caught. See `docs/testing/mutation-engine-baseline.md` for
the full triage and `ca4b8c2` for the commit.

**Follow-up (done):** the broken test itself is gone from the default-feature
build — `158d4704` put `test_end_to_end_engine_with_cuda_graph_config` behind
`#[cfg(feature = "cuda-graph")]` and `6a573ca9` made it capture a graph before
asserting readiness. `--baseline skip` was therefore dropped from `just
mutants`; see "Direct `cargo mutants` invocation" below for the verification.

## Scope (v30.0 K)

In-scope modules:

- `scheduler/engine/*` (910 LOC) — core scheduling state machine
- `scheduler/batch_composer/*` (1020 LOC) — batch composition logic
- `scheduler/memory/*` (934 LOC) — block allocation/eviction
- `scheduler/policy/*` (199 LOC) — scheduling policies
- `scheduler/radix_cache/*` (258 LOC) — prefix cache
- `scheduler/request_queue.rs` (438 LOC) — wait queue
- `scheduler/phase_scheduler.rs` (216 LOC) — phase transitions
- `sampling.rs` (343 LOC) — sampling strategies
- `speculative/**` (3400 LOC) — speculative decoding
- `engine/**` (1300 LOC) — engine top-level + cuda_graph

**Out of scope** (deferred to v31+):

- `server/` — IO-intensive, mutant payoff low
- `scheduler/cuda_graph.rs`, `observer.rs`, `stats.rs`, `packing.rs` —
  excluded from baseline for simplicity

> **`model/` moved IN scope.** This list used to say "compute-intensive, mutant
> scans too slow". Measured across the `paged_tensor`, `components/norm`,
> `components/positional` and `components/attention` modules, per-file scans
> take **3–6 minutes**, and the whole `paged_tensor/**` tree (257 mutants) takes
> 27. That is the same order as the `scheduler` scans already in the matrix.
>
> Those scans found and cleared **107 surviving mutants**, so the payoff was
> not marginal either. The measured state after clearing them:
>
> | Module                                       | Mutants |   Time | Missed before → after |
> | -------------------------------------------- | ------: | -----: | --------------------: |
> | `paged_tensor/**`                            |     257 | 27 min |                57 → 0 |
> | `components/positional/rope.rs`              |     123 | 13 min |                19 → 1 |
> | `components/attention/flash_attention_v3.rs` |      49 |  6 min |                19 → 0 |
> | `components/norm/**`                         |      29 |  4 min |                12 → 0 |
> | `components/attention/util.rs`               |      32 |  5 min |                 2 → 0 |
> | `components/attention/paged_gqa.rs`          |      27 |  4 min |                 4 → 0 |
> | `components/attention/mla.rs`                |      30 |  4 min |                 2 → 0 |
> | `components/positional/mrope.rs`             |      32 |  4 min |                 2 → 0 |
> | `components/attention/rope_gqa.rs`           |      17 |  3 min |                 2 → 0 |
>
> The one remaining entry (`rope.rs`) is a registered f32-resolution
> equivalence, not a gap. `mlp/**` has 3 mutants, all unviable.

## Usage

```bash
# Install once (already done in CI / dev containers)
cargo install cargo-mutants --locked

# Run a baseline scan on a module (~1-5 min depending on size)
just mutants scheduler/policy         # directory: scheduler/policy
just mutants sampling                  # single file: sampling.rs
just mutants scheduler                 # whole scheduler module

# Print mutation score
just mutants-score
# mutation score: 100.00% (caught=10, missed=0, total=10)

# Show surviving mutations (will be empty if score is 100%)
just mutants-report

# Run scan with regression check vs baseline (used in CI / pre-merge)
just mutants-ci scheduler 99.5

# Clean output
just mutants-clean
```

### Direct `cargo mutants` invocation

If you need finer control, the justfile targets wrap `cargo mutants` with
consistent flags:

```bash
cargo mutants \
    --package vllm-core \
    --file crates/core/src/MODULE_OR_FILE \
    --timeout 60 \
    --jobs 8 \
    --output .mutants-out/ \
    --shuffle
```

**`--baseline skip` is gone, and should not come back.** It used to work around
`test_end_to_end_engine_with_cuda_graph_config`, which asserted CUDA-graph
readiness in a build that never captured a graph. `158d4704` gated that test
behind `#[cfg(feature = "cuda-graph")]` and `6a573ca9` made it capture before
asserting, so the default-feature build the scan runs no longer contains it.
Verified on the unmutated tree (`Baseline: Success` in `outcomes.json`) for
`sampling.rs`, `engine/**`, `scheduler/**`, `scheduler/policy` and
`speculative/**` under default features, plus `engine/cuda_graph.rs` under
`--features cuda-graph` and `--all-features`.

The baseline run is what proves the suite you are mutating against passes. With
`--baseline skip` a broken suite silently produced a score; now a red suite
aborts the scan.

## Feature-gated code: scan with the feature ON

`#[cfg(feature = "...")]` blocks are compiled out of a default-feature scan, so
their mutants report as MISSED no matter how well they are tested. This is not a
hypothetical: four scans of the same `scheduler/**` mutant set measured

| Scan                                           | Mutants | Missed | Caught |
| ---------------------------------------------- | ------: | -----: | -----: |
| `--lib scheduler` test scope, default features |     601 |    104 |    432 |
| `--lib` test scope, default features           |     601 |     86 |    450 |
| `--lib`, `--features multi-node`               |     601 |      8 |    519 |
| `--lib`, `--all-features` (latest)             |     591 |      2 |    515 |

Most of the 78-mutant difference between the first and third row is the
`multi-node` wiring (`MemoryManager::with_*` / `set_*`) and the
`#[cfg(feature = "multi-node")]` block arithmetic in `preallocate_kv_blocks`,
`grow_running_table` and `push_token_and_allocate`. Scan a cfg-gated module with
its features enabled (`just mutants-featured scheduler multi-node`) — otherwise
a green score is about code that was never compiled.

The second row is the TEST-side version of the same trap: a `--lib scheduler`
filter does not run `engine::tests`, so every `crate::engine::Engine` mutant in
`scheduler/batch.rs` looked like a survivor. Pick the narrowest scope that
actually contains the tests for the code you are mutating.

The two misses in the latest scan are not gaps: one is `requeue_seq`'s
`num_computed_tokens > 0` -> `>=`, registered as equivalent in
[`mutation-equivalents.md`](../mutation-equivalents.md), and the other
(`push_token_and_allocate`'s block index) is covered by a test added after that
scan started.

### Current module sweep

`--all-features`, `--lib` test scope, `cargo-mutants 27.x`. The `scheduler/**`
row is the 2026-12-06 re-run (`just mutants-featured scheduler multi-node`,
nextest runner); see
[`mutation-scheduler-baseline.md`](./mutation-scheduler-baseline.md) for why
its `Total` differs from the older 591.

Every row counts only the mutants the scan actually EXERCISED: the two
`builder -> Default::default()` entries excluded in `.cargo/mutants.toml` are
not in these totals, so `circuit_breaker/**` reads 30 rather than its 32
listed mutants. Every row re-measured on 2026-12-06.

| Module               | Mutants | Caught | Missed | Timeout | Unviable |
| -------------------- | ------: | -----: | -----: | ------: | -------: |
| `scheduler/**`       |     590 |    524 |     0* |       4 |       62 |
| `engine/**`          |     228 |    190 |     5† |       0 |       33 |
| `speculative/**`     |     218 |    157 |      0 |       0 |       61 |
| `metrics/**`         |     228 |    220 |      0 |       0 |        8 |
| `ha/**`              |      28 |     27 |      0 |       0 |        1 |
| `circuit_breaker/**` |      30 |     17 |      0 |       0 |       13 |
| `error/**`           |      12 |      1 |      0 |       0 |       11 |
| `routing/**`         |      29 |     29 |      0 |       0 |        0 |
| `tracing_init.rs`    |       7 |      4 |      0 |       0 |        3 |
| `traits/**`          |      77 |     59 |      0 |       0 |       18 |

\* the whole `scheduler/**` module has since been re-scanned with nextest +
multi-node: **524 caught / 0 missed / 62 unviable / 4 timeout** on 590 mutants,
99.24%. The three survivors this row used to list are gone. Its four timeouts
are mutations that make a loop non-terminating
(`seq_id_is_taken -> true`, `allocate -> Some(vec![])`, a counter that starts
at 0 multiplied by itself) — deadlocks the suite does detect, but expresses as
a hang rather than a failure. `cargo-mutants` marks the whole run TIMEOUT when
one test never returns, and the score script conservatively counts that as
undetected. Fixing them means bounding those loops, which is a production
behaviour change, so it is tracked separately.

† all five are DEAD `cfg` copies, not gaps: they live in the
`#[cfg(not(feature = "..."))]` stubs, which `--all-features` compiles out. The
same five mutants are CAUGHT (four) or UNVIABLE (one) by a default-feature scan
of the same files, so **no mutant survives in both builds**. Re-checked
mutation-by-mutation on 2026-12-06 against a fresh default-feature scan
(165 caught / 38 missed / 25 unviable). See "`cfg` pairs need two scans"
below.

`Missed` shows `before -> after`: every module listed has been re-scanned since
its survivors were closed by tests, and the `after` column is 0 for all of them.
`traits/**` needed a scope fix too — the first scan passed `--lib`, which does
not run `crates/traits/tests/*` where `Batch`'s helpers are actually tested.
It ALSO needs the features that compile its tests: `crates/traits/src/kernels.rs`
puts `mod tests` behind `#[cfg(all(test, feature = "kernels"))]`, and
`model.rs`'s `vocab_size` assertion behind `#[cfg(feature = "candle")]`. A
default-feature scan therefore reports 4 survivors that do not exist —
measured 4 missed with default features, 3 with `--features kernels`, and
**0 with `--all-features`** (59 caught, 18 unviable, matching the row above).
`traits/**` is not in the nightly matrix, so nothing catches this
automatically; scan it with `--all-features`.
`metrics/**` and `speculative/**` needed three and two full scans respectively —
the first scan of each used a test scope that missed the module's own tests, so
its survivor list mixed real gaps with artefacts of the filter.

The `Mutants` total moves between scans because adding a `#[cfg(test)]` helper,
registering an equivalence or deleting dead code changes the count; compare the
`Missed` column across runs, not the totals.

### `cfg` pairs need two scans, not one

A file that carries both copies of a feature-gated method — the stub pattern in
`engine/cuda_graph.rs` and `engine/distributed_kv.rs` — cannot be scored by a
single scan. Each build compiles exactly ONE copy, so every mutant in the other
copy is dead code and reports MISSED no matter how thorough the tests are.

Measured on those two files:

| Build            | Live copy                        |                           Survivors |
| ---------------- | -------------------------------- | ----------------------------------: |
| `--all-features` | the `feature = "..."` bodies     |         3 (all in `not(...)` stubs) |
| default          | the `not(feature = "...")` stubs | 13 (11 in copies that are not live) |

Neither number is a test gap; they are each other's dead halves. The union is
the real score, and both halves ARE killable when scanned in the configuration
that compiles them: the `cuda-graph` copy through
`EngineBuilder::with_cuda_graph_executor`, the stubs through a trace-capture
assertion on their `tracing::warn!`.

> **`--features X` is not `--all-features`.** `just mutants-cfg-pair` used to
> pass both flags to the "feature on" run. `--all-features` wins, so that run
> compiled EVERY feature and was labelled as if it compiled `X` alone. It only
> looked right because the files at hand have a single cfg. The flag is gone
> from the recipe; a scan now means exactly what it says.
>
> **A cfg gate on the TEST is as good as no test.** `cuda_graph_enabled_follows_
> the_executor` — the only test that drives `EngineBuilder::with_cuda_graph_
> executor` — was gated on `all(feature = "cuda-graph", feature = "multi-node")`
> although it never touches `multi-node`. The `--features cuda-graph` scan
> therefore could not see it, and `set_cuda_graph_executor -> ()` survived both
> the ON and the OFF scan — the one thing that is supposed to be impossible. It
> was NOT an equivalence: narrowing the gate to `feature = "cuda-graph"` dropped
> the ON scan's survivors from 3 to 2 and the mutant is now caught. Keep test
> cfg gates to the features the test actually exercises; an over-broad gate
> silently deletes the test from every build that does not set all of them.

Re-measured on the WHOLE `engine/**` module (228 mutants under `--all-features`)
and on its three `cfg`-pair files alone (`cuda_graph.rs`, `distributed_kv.rs`,
`graph_step.rs` — 31 mutants under default features):

| Scan                                  | Caught | Missed | Unviable | Survivors live in this build |
| ------------------------------------- | -----: | -----: | -------: | ---------------------------: |
| `engine/**`, `--all-features`         |    190 |      5 |       33 |                            0 |
| the 3 `cfg`-pair files, default build |     13 |     17 |        1 |                            0 |

Every one of the 5 survivors in the first row is caught (4) or unviable (1) in
the second, and every one of the 17 in the second is caught (13) or unviable (4)
in the first. **No mutant survives both builds**, which is the only number that
measures test quality here. The large `Unviable` counts are not alarming
either: they are constructor/accessor bodies replaced by `Default::default()`
where the return type has no `Default`, so the mutant cannot compile.

The rule this produces: **register an exclusion only for a mutant that is dead
in EVERY configuration you scan.** A survivor that is live in some build is a
test gap, not an equivalence. `just mutants-cfg-pair FILE FEATURE` runs both and
prints the survivors side by side — use it before concluding anything about a
survivor in a file that carries a `cfg` pair.

#### The same trap in CI: a floor that could never pass

The nightly job's `engine/cuda_graph.rs` entry scanned under default features
with a 50% floor. That scan measures **33.33%** (2 caught / 4 missed), so the
job failed every night from the day the entry was added — the "50% floor until
the first nightly run establishes a real baseline" comment assumed a first run
that would tune the number, but the run just fails and never gets there.

None of the four survivors was a gap. They sat at lines 29/56/78, all inside
the `#[cfg(feature = "cuda-graph")]` copies that the default build compiles
out. The same file under `--all-features` scores **66.67%** (4 caught / 2
missed), where the two survivors are the `not(...)` stubs instead. The union is
clean, so it is a scan-configuration bug, not a coverage problem.

The workflow now carries an optional `features: all` matrix key that switches
the scan to `--all-features`, and the floor is the measured 60. The other three
entries were verified unchanged against their floors:

| Matrix entry           | Features |   Score | Floor | Verdict |
| ---------------------- | -------- | ------: | ----: | ------- |
| `sampling.rs`          | default  | 100.00% |    95 | pass    |
| `scheduler/policy`     | default  | 100.00% |    95 | pass    |
| `engine/cuda_graph.rs` | all      |  66.67% |    60 | pass    |
| `engine/spec_dispatch` | default  | 100.00% |    95 | pass    |

The floors were raised to 95 on 2026-12-06 once the debt was paid down. They
had been left at the values chosen when these modules scored far lower, which
made three of the four entries unable to fail: `sampling.rs` at 100% with a 40%
floor would have absorbed a 60-point collapse without a word. A synthetic scan
of 212 caught / 12 missed (94.64%) now exits 1 against the 95 floor and exited
0 against the old 40 — the difference between a gate and a decoration.
`engine/cuda_graph.rs` keeps 60 because its 66.67% is two dead
`cfg(not(...))` stubs, not lost coverage.

Re-measured 2026-12-06 with the runner the workflow actually uses. Every entry
still clears its floor, and **all four report `timeout=0`** — the `nextest`
runner plus the 120s budget turned the hang class below into ordinary verdicts,
so the conservative score no longer carries that penalty.

`sampling.rs` went 83.26% -> **100.00%** (212 caught, 0 missed, 7 unviable on
219 mutants). Every step was a test that should have existed, and each one was
previously explained away:

| Claim that was wrong                                       | What it was hiding                                                                                                                                                 |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| "the survivors are RNG noise"                              | `temperature_sample` / `top_p_sample` / `top_k_sample` take the draw as a `random_threshold` argument — fully deterministic (see "Deterministic helpers, not RNG") |
| "the exclusions are verified"                              | two exclusion patterns named the wrong REWRITE at the right line, hiding live mutants (see "Exclusions are per mutant, not per line")                              |
| "`apply_*` helpers are RNG-dependent"                      | they are pure functions; `idx < logits.len()` relaxed to `<=` writes one past the end                                                                              |
| "`sample_one_with_params` cannot be tested without an RNG" | `SamplingParams::seed` routes to `random_f32_seeded(seed, step)`, so the whole function is deterministic once a seed is set                                        |

The last row matters most: it is what made the pipeline guards testable at all
(`top_k == 0` underflowing on `select_nth_unstable_by(0usize - 1)`,
`top_logprobs == vocab_size` indexing past the end, the nucleus-vs-full-softmax
branch picking the wrong distribution). Those are production defects, not
coverage debt.

The remaining 7 are unviable (they do not compile), so no survivor is
unexplained. A future scan reporting one means a test gap, not a known class.

The feature value is matched with a `case`, so a typo exits 2 instead of
silently running the default-feature scan — which would reproduce the bug while
looking like a score regression.

### Timeouts are a class, not gaps

The 12 TIMEOUT verdicts in the latest scan are `+=` -> `*=` / `-=` loop-counter
mutants (`admit_decode_sequences`, `requeue_partial_prefills`,
`seq_id_is_taken`) and `allocate -> Some(vec![])`. Each makes the suite HANG
instead of fail, so no assertion can kill them.

The fix is a harness-level per-test timeout, and it has to be wired with the
budget in mind, not on its own. `cargo mutants --test-tool nextest` lets
nextest's `slow-timeout` terminate the hung test and report a failure, turning
those verdicts into CAUGHT — but only if `--timeout` exceeds nextest's own
termination threshold (`.config/nextest.toml` default profile: 30s x 2 plus a
10s grace, ~70s). At the old 60s budget the per-mutant limit expired first and
the timeouts came back, and more of them:

| `scheduler/engine/state/batch.rs` | Timeouts |
| --------------------------------- | -------: |
| 60s, `cargo test`                 |        2 |
| 60s, `nextest`                    |        6 |
| 120s, `nextest`                   |        0 |
| 180s, `nextest`                   |        0 |

Both recipes and the nightly workflow now use `nextest` + 120s. Turning on the
runner without raising the budget would have looked like a fix and made the
score worse.

What remains is a genuine production question: `seq_id_is_taken -> true` makes
`add_request_inner` walk `next_seq_id` upward forever, and the `allocate ->
Some(vec![])` mutants make a caller's "while short" loop spin. Bounding those
loops is a behaviour change to the engine, not a test change, so it is tracked
separately rather than folded in here.

## Baseline Reports

- [`mutation-scheduler-baseline.md`](./mutation-scheduler-baseline.md)
- [`mutation-sampling-baseline.md`](./mutation-sampling-baseline.md)
- [`mutation-speculative-baseline.md`](./mutation-speculative-baseline.md)
- [`mutation-engine-baseline.md`](./mutation-engine-baseline.md)

## CI Integration

Nightly, not per-PR: `.github/workflows/mutation-nightly.yml` scans four short
modules on a daily cron against per-module score floors (see the matrix in the
workflow). A full `scheduler/**` scan takes ~16 min on 8 cores here, which is
too much latency for a PR gate; per-PR runs stay at `just mutants-ci MODULE
BASELINE_PCT` when a change touches mutated code.

The nightly job runs without `--baseline skip`, so a broken baseline fails the
cron instead of being folded into the score.

## Mutation Score Definition

```text
mutation_score = caught / (caught + missed + timeout) * 100
```

`caught` = mutation detected (test failed when mutation was applied)
`missed` = mutation survived (no test failed when mutation was applied)
`unviable` = mutation doesn't compile (counted separately, not in score)
`timeout` = test timed out — counted in the denominator alongside `missed`,
because a hang is equally an undetected mutation. Counting it as neutral
would reward a change that turns a clean failure into a hang.

`scripts/check_mutation_score.sh` implements exactly this; its header used to
state the two-term form while the code computed the three-term one, so the
documented and enforced numbers could disagree.

## See also

### A scan without the module's feature scores code that was never compiled

`cargo mutants --list` parses the SOURCE, so it lists mutants for a file even
when the build that runs the tests has the module `#[cfg]`-ed out. The mutants
are real, the tests are not compiled, and every one reports MISSED.

Measured twice, on modules that `lib.rs` / `metrics/exporter/mod.rs` gate
behind `#[cfg(feature = "opentelemetry")]` (not a default feature):

| Module                        | Scan                       | Caught | Missed |
| ----------------------------- | -------------------------- | -----: | -----: |
| `tracing_init.rs` (7 mutants) | default                    |      0 |  **7** |
|                               | `--features opentelemetry` |      4 |      0 |
| `metrics/**` (228 mutants)    | default                    |    165 | **58** |
|                               | `--features opentelemetry` |    220 |      0 |
| `quantize/gguf.rs` (6)        | default                    |      0 |  **6** |
|                               | `--features gguf`          |      4 |      0 |

The listings are identical within each pair, so nothing about the scan LOOKS
different. Only the verdicts reveal that one of them never ran the module's
tests. For `metrics/**` the gap is 58 mutants — a quarter of the module — and
it stayed invisible because the table's `0` had been measured with the feature
on while a casual re-scan runs default.

This is the same trap as "`cfg` pairs need two scans" one level up: there the
falsely-MISSED mutants came from the other arm of a file that was compiled; here
they come from a file that was not compiled at all. The rule is the same — scan
a module under a feature set that actually builds it — but the diagnosis is
harder, because 7/7 MISSED looks like a total coverage failure rather than a
configuration mistake.

`check_mutant_exclusions.py` carries a `FEATURES` map for exactly this reason.
Every file whose module is feature-gated must be listed there, or its
exclusions are checked against phantom entries and report `ok` while verifying
nothing.

**This trap was found three times before the map covered it** — `graph_step.rs`
(cuda-graph), then `tracing_init.rs` (opentelemetry), then `quantize/gguf.rs`
(gguf). Each was fixed as a one-off entry. The general check is one command:

```bash
# every module gated out of the default build, with its feature
rg -l '^#\[cfg\(feature = "[a-z-]+"\)\]$' crates/*/src --type rust
```

Any file in that list whose TESTS live inside the gated module needs a
`FEATURES` entry. Verify by counting its tests both ways:
`cargo test -p <crate> --lib -- --list | grep <module>` with and without
`--features <feature>` — `0` then non-zero means the scan would have been
blind.

### Exclusions are per mutant, not per line

`.cargo/mutants.toml` patterns are matched against a mutant's full name, which
carries the rewrite (`...:672:30: replace < with <= in apply_repeat_penalty`).
One source line can produce SEVERAL mutants, and excluding one says nothing
about its siblings.

That distinction cost a real survivor. Two patterns were added for
`sampling.rs` guards with the RIGHT line:col and the WRONG rewrite — and since
`check_mutant_exclusions.py` only verified "this pattern matches exactly one
real mutant", both reported `ok` while the mutants that actually survived went
unmentioned:

| Site     | Rewrites                                     | Excluded  | Actually surviving |
| -------- | -------------------------------------------- | --------- | ------------------ |
| `672:30` | `< -> ==`, `< -> >`, `< -> <=`               | `<=`      | `< -> ==`          |
| `718:22` | `< -> ==`, `< -> >`, `< -> <=`               | `==`      | `< -> <=`          |

Removing them and writing a test for each boundary raised the score from
86.2% to 88.89% — the exclusions had been suppressing live coverage, which is
the one thing an exclusion must never do.

The checker now prints, under every `ok`, the other mutants at the same
`path:line:col` that are not excluded. Those notes are informational: a site
with siblings usually SHOULD have one excluded and the rest caught, and the
note exists so each sibling gets an explicit verdict instead of inheriting an
assumption from its neighbour.

### Deterministic helpers, not RNG

"`sampling.rs` survivors are RNG noise" is a story that covered 13 mutants it
did not explain. `temperature_sample`, `top_p_sample` and `top_k_sample` all
take the random draw as an ARGUMENT (`random_threshold: f32`); the RNG lives
only in `sample_one_with_params`, which rolls it and calls them. So those
functions are as deterministic as `greedy_sample`, and a survivor there is a
test gap until proven otherwise.

They survived for a narrower reason: every test picked a fixture where the
mutated expression happened to yield the same TOKEN, and asserted only that
token. Three shapes recur, and each needs a different assertion:

| Shape                                     | Why the old fixture could not see it                                                                                                                                                         |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `len() - 1` on a fallback index           | Needs the fallback path at all (`random_threshold > 1.0`), which no test entered. `try_from` accepts the resulting `len`, so the defect is a silent out-of-vocabulary id, not a panic.       |
| `probs.len() - 1` where `probs` truncated | The `/1` rewrite yields `probs.len()`, which is IN BOUNDS because truncation made `probs` shorter than `indexed`. Asserting "in range" passes; only the exact token catches it.              |
| `(v - max_val).exp()`                     | `+` is softmax-shift-invariant in exact arithmetic and only breaks via f32 overflow above ~88.7; `/` shifts mass without overflowing. Killing them needs thresholds between cumulative sums. |

Probe the thresholds out of the real implementation instead of deriving them:
two attempts at the `v / max_val` fixture passed against the mutant because the
guessed threshold landed on the same descending slot under both distributions.

### Unstable verdicts: proptest + an RNG-backed sampler

Re-scanning `sampling.rs` three times with identical flags produced **13 mutants
that flip verdict** between runs:

| Mutation                        | Run 1 / Run 2 / Run 3    |
| ------------------------------- | ------------------------ |
| `sample_one_with_params:505:31` | caught / missed / missed |
| `sample_one_with_params:517:69` | missed / caught / missed |
| `sample_one_with_params:526:21` | caught / missed / missed |
| `apply_repeat_penalty:672:17`   | caught / missed / missed |
| `apply_presence_penalty:718:22` | caught / missed / missed |
| `apply_logit_bias:771:20`       | caught / missed / missed |
| (7 more, same shape)            | —                        |

There are three distinct causes, and only one of them is randomness:

1. **Genuine RNG sensitivity.** The module's tests draw from `random_f32()`
   (`sample_batch`, `sample_one_with_params` when `seed` is `None`), and
   `prop_tests.rs` feeds **randomly generated** logits into them via `proptest`.
   Whether an arithmetic mutant is detected then depends on the draw, so the
   verdict is a coin flip weighted by how often the sampled token lands in the
   discriminating region.
2. **Near-equivalences with an unreachable distinguishing input.** `:505` is
   the measured example: the guard differs from its mutant only at
   `repeat_penalty == -1.0`, which the HTTP layer cannot produce (see
   [`mutation-equivalents.md`](../mutation-equivalents.md)). Six consecutive
   full-suite runs never caught it; the one scan that did was the outlier.
3. **Threshold-boundary randomness.** `>  with >=` and friends differ on a
   single float value that a random draw reaches only occasionally.

Before writing a test for a survivor here, apply the edit by hand and run the
suite a few times. If it never fails, the mutant is not a gap.

Consequences for reading the score:

- A single MISSED on an RNG-backed path is weak evidence of a gap. Re-run the
  scan (or `scripts/verify_missed_mutants.py`) before writing a test for it,
  and prefer the hand-apply check above.
- A single CAUGHT there is equally weak — do not treat it as proof of coverage.
- Tests that must PIN arithmetic deterministically have to pass an explicit
  `random_threshold` (the free functions `temperature_sample` / `top_p_sample` /
  `top_k_sample` take one) or set `seed`. The tests added for the
  temperature-scaling and top-k-cutoff mutants do exactly that, which is why
  `sampling.rs:222`, `:234`, `:281`, `:322` and `:326` are caught in EVERY run
  while the guards reached only through `sample_one_with_params` keep flipping.

The general rule: **a mutation verdict is only meaningful when the killing test
is deterministic.** A randomized suite cannot certify arithmetic, only
invariants.

- Design doc: `docs/superpowers/specs/2026-06-28-v30-test-docs-design.md` §Phase K
- Plan: `docs/superpowers/plans/2026-06-28-v30-phase-k-mutation-testing.md`
- Tool: <https://github.com/sourcefrog/cargo-mutants>
- v28.0 Property-Based Testing: ADR forthcoming (ADR-016)
- v29.0 Fuzz Testing: `fuzz/` directory
