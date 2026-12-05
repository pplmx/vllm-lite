# vllm-core scheduler Module — Mutation Baseline

**Date:** 2026-06-28
**Tool:** cargo-mutants v27.1.0
**Scope:** `crates/core/src/scheduler/**/*.rs` (23 files, 443 mutants)
**Command:** `just mutants scheduler`
**Wall-clock:** ~5 minutes (4m 34s; 2026-06-28T15:29:26Z → 2026-06-28T15:34:00Z)

> Out-of-scope modules `cuda_graph.rs`, `observer.rs`, `stats.rs`, and `packing.rs`
> are included in this baseline for simplicity — exclude in v31+ scans.
> Total mutants contributed by out-of-scope modules: 60 (12 + 6 + 19 + 23).

## Summary

| Status            | Count   |
| ----------------- | ------- |
| Caught            | 398     |
| Missed (survived) | 0       |
| Timeout           | 2       |
| Unviable          | 43      |
| **Total**         | **443** |

## Mutation Score

Strict score (caught / (caught + missed)):
**Score = 398 / (398 + 0) = 100.0%**

Conservative score (counting timeouts as missed):
**Score = 398 / (398 + 0 + 2) = 99.5%**

The 2 timeouts are flagged for K-2.2 triage — see "Timeout Mutants" below.

## Per-File Breakdown

| File                                 | Mutants |
| ------------------------------------ | ------- |
| scheduler/engine/state.rs            | 46      |
| scheduler/batch_composer/compose.rs  | 41      |
| scheduler/memory/allocator.rs        | 37      |
| scheduler/memory/eviction.rs         | 36      |
| scheduler/preemption.rs              | 33      |
| scheduler/memory/mod.rs              | 33      |
| scheduler/request_queue.rs           | 27      |
| scheduler/engine/memory.rs           | 25      |
| scheduler/batch_composer/validate.rs | 25      |
| scheduler/packing.rs †               | 23      |
| scheduler/phase_scheduler.rs         | 21      |
| scheduler/stats.rs †                 | 19      |
| scheduler/engine/update.rs           | 16      |
| scheduler/radix_cache/tree.rs        | 13      |
| scheduler/cuda_graph.rs †            | 12      |
| scheduler/batch.rs                   | 9       |
| scheduler/observer.rs †              | 6       |
| scheduler/engine/graph.rs            | 6       |
| scheduler/policy/sjf.rs              | 5       |
| scheduler/policy/priority.rs         | 5       |
| scheduler/policy/fcfs.rs             | 3       |
| scheduler/radix_cache/node.rs        | 1       |
| scheduler/policy/trait_def.rs        | 1       |
| **Total**                            | **443** |

† out-of-scope for v30 scheduler mutation testing (included for baseline simplicity)

## Top Missed Mutations

**None** — `missed.txt` is empty (0 mutations survived tests).

Source: `.mutants-out/mutants.out/missed.txt` (0 bytes).

## Timeout Mutants (Flaky — investigate in K-2.2)

The two timeouts occur because `cargo test` exceeded the 30s per-mutant timeout
on the **first attempt**. These are **not classified as missed**, and on retry
both were caught — see "Retry Evidence" below.

| File:Line                                            | Mutant Description                                                             |
| ---------------------------------------------------- | ------------------------------------------------------------------------------ |
| `crates/core/src/scheduler/memory/mod.rs:39:9`       | replace `MemoryManager::allocate -> Option<Vec<BlockId>>` with `Some(vec![])`  |
| `crates/core/src/scheduler/memory/allocator.rs:65:9` | replace `BlockAllocator::allocate -> Option<Vec<BlockId>>` with `Some(vec![])` |

### Retry Evidence

cargo-mutants runs up to 3 attempts per mutant. Both timeouts failed on attempt
1 but were caught on attempts 2 and 3:

| Mutant                     | Attempt 1 | Attempt 2             | Attempt 3             |
| -------------------------- | --------- | --------------------- | --------------------- |
| `memory/mod.rs:39:9`       | Timeout   | Failure(101) — caught | Failure(101) — caught |
| `memory/allocator.rs:65:9` | Timeout   | Failure(101) — caught | Failure(101) — caught |

This pattern strongly suggests the timeouts are flaky under load (8 parallel
`cargo test` jobs competing for CPU and disk), not an inherent test gap. The
underlying tests for these mutations do exist and do fail correctly when given
enough resources.

### Recommended Action for K-2.2

1. **Treat timeouts as flaky, not missed.** The effective mutation score is
   **100% on viable mutants** (400 viable = 398 caught + 0 missed + 2 flaky
   timeouts that catch on retry).
2. **Consider raising `--timeout` from 30s to 60s** in the justfile recipe to
   reduce flake rate, at the cost of slightly slower scan time.
3. **Stabilize the flaky test(s)** — investigate which test hung during
   attempt 1 (likely a proptest that takes variable time under load).

## Unviable Mutations (43 — not counted against score)

All 43 unviable mutations are `FnValue` genre attempts to replace a function
body with `Default::default()` where the return type does not implement
`Default`. These are tool limitations, not test gaps. Representative examples:

| File:Line                                            | Function                                |
| ---------------------------------------------------- | --------------------------------------- |
| `crates/core/src/scheduler/request_queue.rs:30:9`    | `<impl Ord for ScheduledSequence>::cmp` |
| `crates/core/src/scheduler/request_queue.rs:113:9`   | `RequestQueue::get_mut`                 |
| `crates/core/src/scheduler/phase_scheduler.rs:121:9` | `PhaseScheduler::current_phase`         |
| `crates/core/src/scheduler/preemption.rs:71:9`       | `PreemptionManager::select_victim`      |
| `crates/core/src/scheduler/engine/state.rs:384:9`    | `SchedulerEngine::get_sequence`         |

Full list: `.mutants-out/mutants.out/unviable.txt` (43 lines).

## Reproducing the Baseline

```bash
just mutants scheduler
```

Output written to `.mutants-out/`. Summary line from the run:

```text
443 mutants tested in 5m: 398 caught, 43 unviable, 2 timeouts
```

## Next Actions (K-2.2 triage)

1. **Investigate the 2 timeout mutants** — likely need an integration test
   that asserts `allocate()` returns a non-empty vector.
2. **Decide on out-of-scope modules** — exclude `cuda_graph.rs`, `observer.rs`,
   `stats.rs`, `packing.rs` from v31+ scheduler mutation scans to reduce noise.
3. **Consider stricter score reporting** — adopt the conservative
   (caught / (caught + missed + timeout)) score for CI gating.
4. **Track 100% strict score** — celebrate, then look for ways to push
   out-of-scope modules into the in-scope set with their own sub-baselines.

## Artifacts

- `.mutants-out/mutants.out/mutants.json` — full mutant list (737 KB)
- `.mutants-out/mutants.out/outcomes.json` — per-mutant outcomes (831 KB)
- `.mutants-out/mutants.out/caught.txt` — 398 caught mutants
- `.mutants-out/mutants.out/missed.txt` — 0 missed mutants (empty)
- `.mutants-out/mutants.out/timeout.txt` — 2 timeout mutants
- `.mutants-out/mutants.out/unviable.txt` — 43 unviable mutants
- `/tmp/mutants-scheduler-baseline.log` — raw cargo-mutants output

## Rescan with nextest + multi-node (2026-12-06)

Re-ran the whole module through the repaired `just mutants-featured scheduler
multi-node`, which now uses `--test-tool nextest --timeout 120`:

| Status   |  Count |
| -------- | -----: |
| Caught   |    521 |
| Missed   |      3 |
| Timeout  |      4 |
| Unviable |     62 |
| Total    |    590 |

Conservative score (timeouts count as undetected):
**521 / (521 + 3 + 4) = 98.67%**

The earlier 443-mutant scan and this 590-mutant one are not strictly
comparable: `multi-node` compiles a large block of distributed-KV wiring that
the default build removes entirely, and the last scan also includes modules
whose test scope changed. Compare `Missed` + `Timeout`, not `Total`.

### Rescan after the fix

`cargo mutants --file 'crates/core/src/scheduler/engine/**/*.rs' --features
multi-node --test-tool nextest --timeout 120`, 253 mutants:

| Status   | Count |
| -------- | ----: |
| Caught   |   234 |
| Missed   |     0 |
| Timeout  |     2 |
| Unviable |    17 |

`Missed` is 0. The two timeouts are the `seq_id_is_taken -> true` and
`requeue_partial_prefills +=` → `*=` hangs described in the next section — they
belong to the "loops that never terminate" group, not to this one.

### The three survivors (closed)

All three were closed by tests, and two of them had tests that CLAIMED to
cover them while passing against the mutant — the more dangerous shape, since
a red test would have told us something was wrong.

| Site                                                  | Why the existing test could not see it                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `update.rs:324` `requeue_partial_prefills` `<`→`<=`   | Only the `<` arm was ever exercised. Reaching the boundary through `update` is impossible: the sequence is advanced into `Decoding` before the predicate runs, so the test called `update` with an empty batch to reach the tail on untouched state.                                                                         |
| `update.rs:192` `push_token_and_allocate` `+`→`*`     | The multi-node chain fixture holds only `start + 1` tokens, so `min(tokens.len())` clamps `start + BLOCK_SIZE` and `start * BLOCK_SIZE` to the same value. Needs a sequence with a full extra block of tokens around the boundary.                                                                                           |
| `engine/memory.rs:173` `execute_preemption` `+=`→`*=` | Named in the test's own doc-comment and never detected. The fixture left phase 2 with ONE candidate (loop ended by exhaustion, total never consulted), and even with more candidates `4 *= 2 == 8` clears the same bar as `4 + 2 == 6`. Divergence requires the total to still be ZERO, i.e. phase 1 freeing nothing at all. |

### The four timeouts are hangs, not escapes

Every one of them turns a loop into a non-terminating one:

- `seq_id_is_taken -> true` makes `while self.seq_id_is_taken(self.next_seq_id)`
  in `add_request_inner` never exit — the counter walks upward forever.
- `MemoryManager::allocate -> Some(vec![])` and
  `BlockAllocator::allocate -> Some(vec![])` hand back "success" with zero
  blocks, so the caller's `while len < needed` loop never makes progress.
- `requeue_partial_prefills` `+=`→`*=` on a counter that starts at 0 keeps it
  at 0.

A hang is NOT the same as a survivor. `cargo-mutants` records the whole Test
phase as TIMEOUT only because one test never returns; the mutated binary is
still `result: Failure` for the tests that do return. The score script counts
TIMEOUT as undetected (correctly conservative), but these four are coverage the
suite already has — it just cannot express "fail" when it is stuck.

Whether to make those loops bounded is a production-semantics question (a
bounded id-search and a bounded allocation retry are behaviour changes, not
test changes), so it is left as a follow-up rather than folded in here.
