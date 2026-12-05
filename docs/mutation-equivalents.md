# Mutation equivalents

`cargo mutants` reports a mutant as MISSED when no test fails after the edit.
That is *usually* untested code, but not always: some edits are **equivalent** —
the mutated program and the original have identical observable behaviour, so no
test can ever distinguish them. Chasing those with contrived tests wastes
effort and leaves misleading "coverage" behind.

This file records every equivalence this repository has established, with the
evidence. `.cargo/mutants.toml` excludes them from the nightly scan so the
score reflects real gaps.

Two rules for adding an entry:

1. **Measure, do not reason.** A candidate is only equivalent after you have
   either constructed a fixture that fails to separate the variants, or shown
   the reachable input set excludes the differing case. Guessing that a branch
   is unreachable is how a real gap gets suppressed.
2. **Never exclude a survivor you have not tried to kill.** "Hard to trigger"
   is not "equivalent".

Note that a reported MISSED is not proof of a gap either — `cargo mutants` has
mis-attributed several verdicts in this tree. `scripts/verify_missed_mutants.py`
re-applies a recorded span edit by hand so the two cases can be told apart.

## Registered equivalents

### `spec_dispatch/dispatch.rs:527` — `stop_len > matched` → `>=`

`trim_burst_at_stop` returns `keep = matched.saturating_sub(stop_len)` together
with `match_starts_before_burst = stop_len > matched`. At `stop_len == matched`
both variants differ only in that flag, and `keep == 0`: the entire burst is
dropped, so `pending_stream` never holds a token for this sequence and the flag
has nothing to suppress. Measured both variants on a stop that begins at the
burst's first token (`stop: [7,8]`, model emitting `7,8,9,…`): the client stream
is `[]` either way.

### `spec_dispatch/dispatch.rs:164` — `total_draft > 0` → `>=`

The guard is redundant. `record_speculative_acceptance` opens with its own
`if total > 0` and only then divides, so calling it with `total == 0` records
nothing. With `usize`, `>= 0` is always true, which makes the mutant equivalent
to deleting the outer guard entirely.

### `spec_dispatch/dispatch.rs:565` — `kv_block_ids[i].len() < blocks_needed` → `<=`

The body calls `ensure_blocks_for_tokens(seq, blocks_needed)`, whose growth loop
is `while kv_blocks.len() < min_blocks`. On the equality case the loop body
never runs, so the call is a no-op.

### `spec_dispatch/dispatch.rs:227` — `elapsed > 0.0` → `>=`

`elapsed` is `start.elapsed().as_millis() as f64`. The two variants differ only
at exactly `0`, where both skip the sample. (The `<` and `==` variants of this
same line are **not** equivalent — they drop every sample, and a slow-backend
test now kills them.)

### `engine/graph_step.rs:280` — `elapsed > 0.0` → `>=`

Same reasoning as `dispatch.rs:227`. Again `<` and `==` are genuinely wrong and
are covered by `cuda_graph_step_records_latency_for_a_slow_step`.

### `spec_dispatch/verify.rs:179` — `offset + vocab_size > logits.len()` → `>=`

The verifier walks a `input + drafts` window, so the largest offset is
`(input_len - 1 + drafts - 1) * vocab`; adding one more vocabulary block stays
at or below `logits.len()`. Instrumented the guard on the prefill fixture: the
`end` values observed max out at `logits_len - vocab`, so the comparison never
reaches equality and both variants agree.

### `batch_composer/compose/prefill.rs:168` — `tokens_to_process > chunk_cap` → `>=`

At `tokens_to_process == chunk_cap` the second branch computes
`tokens_to_process.min(chunk_cap)` and the fall-through returns
`tokens_to_process`; both are `chunk_cap`. `resumed_prefill_exactly_one_chunk_is_not_re_split`
pins the behaviour anyway, but no fixture can separate the variants.

### `scheduler/engine/memory.rs:107` — `s.status == Status::Prefilling` → `!=`

`execute_preemption` filters `running` for preemptable sequences. The `Prefilling`
arm cannot match: `advance_computed_tokens` keeps a sequence `Prefilling` only
while `num_computed_tokens < prompt_len`, and `requeue_partial_prefills` moves
exactly those sequences back to the waiting queue at the end of both update
paths (`update` line 69, `update_speculative` line 124). `build_batch` calls
`execute_preemption` before `running.extend(new_sequences)`, so a freshly
admitted prefill is not in `running` yet either. When the filter runs,
`running` holds only `Decoding` sequences, and `Decoding || != Prefilling` is
true for all of them.

### `scheduler/engine/memory.rs:251` — `delete !` in `cancel_request` (queued branch)

The queued branch removes from `request_queue`. A request that is still queued
has never been batched, so its `kv_blocks` is empty and `is_empty()` is always
true — inverting the guard skips a call that would have been a no-op. The
*running* branch of the same function is a different story: a simplified
mutation there leaks four blocks and `test_cancel_request_releases_kv_blocks`
catches it. Only the queued-branch mutant is equivalent.

### `scheduler/engine/memory.rs:62` — `available_blocks() < blocks_needed` → `<=`

Callers only reach `execute_preemption` after `additional > available_blocks()`
and pass `blocks_needed` as the sequence's WHOLE table, so on entry
`available < needed` almost always holds. The `<=` variant differs only at exact
equality, which the production call path does not produce. Recorded from earlier
instrumentation; this one has also shown up as a tool TIMEOUT, so it is excluded
on evidence gathered by hand rather than by the scanner.

### `sampling.rs:178` / `:179` — the `>=` relaxations

`renormalized_top_p_logprobs` guards its normalisation with
`if total > 0.0 { p / total } else { 0.0 }` and then `if p_norm > 0.0`.
Neither `>=` variant is reachable in a different state:

- `total` is the sum of `probs[..cutoff]`, and `cutoff >= 1` always, so
  `total >= probs[0] = exp(max - max) / sum = 1/sum > 0`. The `total == 0`
  branch the `>=` variant would newly take cannot occur while `max_val` is
  finite (which the earlier guard already enforces).
- At `p_norm == 0`, `>` sends control to the else arm (`-inf`) and `>=` takes
  `0.0_f32.ln()`, which is also `-inf`.

The `-` -> `+` variant on the same stabiliser is NOT equivalent, and the reason
is worth recording: arithmetically a constant shift cancels in the softmax, but
with `f32` the term `exp(v + max_val)` overflows to `inf` once `max_val` passes
about 88, the sum becomes `inf`, and every probability collapses to `NaN`.
`renormalized_top_p_logprobs_stays_finite_for_large_logits` pins that.

### `sampling.rs:372` — the temperature-scaling guard

`if temperature > 0.0 && (temperature - 1.0).abs() > EPSILON { *l /= temperature }`.

- Replacing `-` with `+` or `/` changes the predicate to
  `|T + 1| > EPSILON` / `|T / 1| > EPSILON`, both true at `T == 1.0`. The
  guard then performs `*l /= 1.0`, which is a no-op; for every other
  temperature the original guard was already true, so the work is identical.
- Relaxing `>` to `>=` differs only when `|T - 1|` is exactly `f32::EPSILON`.
  In that case the mutant divides by a temperature within one f32 ulp of 1.0,
  which cannot change the resulting sampling distribution.

The `temperature > 0.0` half of the same guard is NOT equivalent and is
covered: `>=` admits `T = 0`, and a logit of exactly `0.0` divides to
`0.0 / 0.0 = NaN`, which `greedy_sample` then runs on.

### `sampling.rs:368` — the repeat-penalty guard

`if (repeat_penalty - 1.0).abs() > EPSILON && !seen.is_empty() { apply_repeat_penalty(..) }`.

- Replacing `-` with `+` or `/` makes the predicate true at `penalty == 1.0`,
  where `apply_repeat_penalty` divides by 1.0; for every other penalty the
  original guard was already true, so the work performed is identical.
- `>` to `>=` differs only when `|penalty - 1|` is exactly `f32::EPSILON` — a
  penalty within one f32 ulp of 1.0.
- `&&` to `||` opens two paths the `&&` closes, and both are no-ops: an empty
  history makes `apply_repeat_penalty` iterate nothing, and a non-neutral
  penalty paired with `penalty == 1.0` divides by 1.0.

The `!seen.is_empty()` half is NOT equivalent — deleting the `!` inverts the
history test and is covered by
`sample_batch_repeat_penalty_requires_history_and_a_non_neutral_value`.

### `ha/failover.rs:82` and `ha/leader_election.rs:109` — timeout boundaries

- `now.duration_since(req.created_at) > request_timeout`: relaxing `>` to `>=`
  differs only when the age is EXACTLY the timeout. Both sides are `Duration`
  values derived from independent `Instant` reads, so equality needs a
  nanosecond-exact coincidence that a real clock does not produce.
- `while start.elapsed() < timeout`: relaxing to `<=` matters only for
  `timeout == 0`, where `elapsed()` is already non-zero. Measured: immediately
  after `Instant::now()` the value is 121ns, so both `121ns < 0` and
  `121ns <= 0` are false and a zero-length window never iterates. For every
  positive timeout the two forms differ only in a sub-nanosecond window after
  the deadline.

### `metrics/lock_free.rs:239:89` — the percentile saturation bound

The helper ends `... .min(xs.len() - 1)`. The index it caps is
`floor(p * (n - 1))`, which for `p` in `0..=1` never exceeds `n - 1`, so the
`min` never binds and both `n - 1` and `n + 1` return the index unchanged.

Note the column: this line contains TWO minus signs — column 50 inside
`(p * (xs.len() as f64 - 1.0))` and column 89 inside `min(xs.len() - 1)`. The
first governs the percentile RANK and is a genuine gap (killed by
`test_snapshot_percentiles_match_the_index_formula`); the second is the
clamp and is equivalent. A verification run that trusts a stale column
number will test the wrong one and report a false survivor.

### `metrics/collector/sampler/runtime.rs:46` and `:49` — zero-count recording

`record_batch_phase_tokens` guards with `if prefill > 0 { record_prefill_tokens(prefill) }`
and the same for `decode`. Relaxing `>` to `>=` puts a `record_*_tokens(0)` call
on the zero path, which adds zero to an `AtomicU64`. The counters, and therefore
the throughputs derived from them, are unchanged.

### `engine/state/request.rs:76` — the id counter parked after issuing

`self.next_seq_id += 1` advances past the id just handed out. Relaxing it to
`*= 1` leaves the counter ON that id. The next admission opens with
`while self.seq_id_is_taken(self.next_seq_id)`, which now sees the id as taken
and advances it, so the ids issued are identical — the mutant costs one extra
iteration of a bounded (max 256 running) loop and nothing else.

The neighbouring `+= 1` inside that skip loop is NOT equivalent: `-= 1` walks the
counter backwards and `*= 1` makes the loop unable to terminate. Both are killed
by `sequence_id_counter_skips_taken_ids_and_advances`.

### `engine/state/batch.rs:338` — growing a table that is already big enough

`admit_decode_sequences` guards growth with `if kv_blocks.len() < needed`. With
`<=` the call also happens at equality, but `grow_running_table` computes
`needed - have == 0`, builds an empty `additions` vector, and returns before
recording or cloning anything. The following `len() >= needed` check admits the
sequence in both versions.

### `scheduler/phase_scheduler.rs:36` — `PhaseSwitchPolicy::builder` -> `Default::default()`

`PhaseSwitchPolicyBuilder` derives `Default`, and its only field is
`inner: PhaseSwitchPolicy`, whose own `Default` is the written `impl Default`
(the documented 10 / 5 / 2). The real `builder()` returns
`PhaseSwitchPolicyBuilder::default()` verbatim, so the mutant is the same
expression: no fixture can separate them, whatever it asserts about the built
policy.

The other builder mutants in this file are NOT equivalent and are killed:
`build` replaced by `Default::default()` ignores every `with_*` override, and
the three `with_*` setters replaced by `Default::default()` drop their
respective field.

### `circuit_breaker/breaker.rs:49` and `strategy.rs:69` — `builder()` -> `Default::default()`

`CircuitBreakerConfig::builder()` and `RetryStrategy::builder()` both return
`XBuilder::default()` verbatim. `CircuitBreakerConfigBuilder` derives `Default`
over a single `inner: CircuitBreakerConfig` field whose own `Default` is the
documented 5 / 30s / 3, and `RetryStrategyBuilder`'s hand-written `Default`
sets the same 3 attempts / 100ms as `RetryStrategy::default()`. The mutant body
is therefore textually the original body, and no fixture can separate them.

The sibling builder mutants in both files are NOT equivalent and are killed:
replacing `build` with `Default::default()` ignores every `with_*` override,
and replacing a `with_*` setter drops its field.

### `batch_composer/compose/mod.rs:92` — the packing dispatch guard

`compose` matches `Phase::Prefill if self.packing_config.enabled && sequences.len() > 1`
to `compose_prefill_with_packing` and the fall-through `Phase::Prefill` arm to
`compose_prefill_batch`. Those two functions have the same body:

```rust
pub(super) fn compose_prefill_with_packing(&self, sequences: Vec<Sequence>) -> Batch {
    self.compose_prefill_batch(sequences)
}
```

The packing optimisation is deferred (the entry point exists so callers can opt
in without changing the dispatcher), so every guard variant — `false`, `true`,
`&&`→`||`, `>`→`<`/`==`/`>=` — only chooses between two calls that run the same
code on the same argument. Six mutants, all equivalent. When the packing
optimisation lands, the bodies diverge and these exclusions lapse (the patterns
are line-anchored, so a refactor also makes them fail loudly).

### `batch_composer/validate.rs:38`, `validate.rs:100`, `cuda_graph.rs:97` — `builder()`

Same class as the `phase_scheduler`/circuit-breaker entries above: each
`builder()` returns `XBuilder::default()` verbatim, and each builder derives
`Default` over a single `inner` field whose own `Default` is the written impl.

### `scheduler/batch.rs:404` — `elapsed > 0.0` → `>=`

Same reasoning as `spec_dispatch/dispatch.rs:227` and `engine/graph_step.rs:280`:
`elapsed` is `start.elapsed().as_millis() as f64`, so the two variants differ
only at exactly `0`, where both skip the sample. (The `<` and `==` variants of
this line are NOT equivalent — they drop every sample — and are killed by the
latency-recording test.)

### `scheduler/engine/state/batch.rs:405` — `num_computed_tokens > 0` → `>=`

`requeue_seq` branches on `seq.num_computed_tokens > 0`. At exactly `0` the two
variants take different branches, but the branches coincide: the reset branch
for a never-advanced sequence releases an empty block table, sets
`kv_blocks = vec![]` (already empty), `num_computed_tokens = 0` (already zero)
and `status = Waiting` (what the preserve branch also sets). Measured with the
fresh-sequence fixture used by the requeue tests: both variants leave the same
queue entry with the same fields.

The `<` and `==` variants of the same line are NOT equivalent — they send an
ADVANCED sequence down the reset branch, releasing its KV and zeroing its
frontier — and are killed by
`requeue_seq_preserves_an_advanced_prefills_frontier_and_blocks`.

### `metrics/lock_free.rs:282` / `:287` — the throughput `uptime > 0.0` guards

Both guards read `if uptime > 0.0 { tokens / uptime } else { 0.0 }`, where
`uptime` is `self.start_time.elapsed().as_secs_f64()`. The `>=` variants differ
only when `elapsed()` is EXACTLY zero. Measured on the dev container:
1,000,000 back-to-back `Instant::now()` / `elapsed()` pairs produced no zero and
a minimum of 20 ns, so the equality case the mutant would newly divide into is
not reachable on this platform — and even if it were, `tokens / 0.0` is `inf`,
not a panic, which the zero-rate assertion on an idle collector already pins.

(The `/` -> `*` and `/` -> `%` variants of the same division are NOT equivalent —
they are killed by `throughput_is_tokens_divided_by_measured_uptime`.)

### `speculative/adaptive.rs:180` / `:183` — the deadband boundaries

`maybe_adjust` treats equality as "inside the deadband" (`> threshold` grows,
`< -threshold` shrinks). The `>=` / `<=` relaxations are NOT equivalent and are
killed by `deadband_boundary_is_strict` — recorded here only to note that the
boundary IS reachable in `f32` (`1/4 - 0.5 == -0.25` and `0.75 - 0.5 == 0.25`
are exact), which is what a first attempt got wrong when it assumed the f32
rounding would make the equality case unreachable.

### `speculative/config.rs:49` — `SpeculationConfig::builder()`

`builder()` returns `SpeculationConfigBuilder::default()`, and the builder
derives `Default` over a single `config: SpeculationConfig` field whose own
`Default` is the written impl. The mutant body is the original body.

### `routing/hash_router.rs:94` — `hash % len` → `hash + len`

**Registered as reachable-but-unobservable, not as an equivalence.** The
distinction matters, and an earlier version of this entry got it wrong.

The residues agree: replacing the first `%` with `+` leaves
`((hash + len) % len)`, which is `hash % len`, so the probe order is identical
for every key. What that reasoning missed is overflow. `hash_key` is a
`DefaultHasher` over an arbitrary string, so `hash` ranges over the whole
`u64`, and `hash + len` overflows. In a debug build (overflow checks on, which
is how the suite runs) any key hashing within `len` of `u64::MAX` panics with
"attempt to add with overflow". The original is a total function; the mutant
is not.

Measured, not assumed: removing the exclusion and scanning the file with
`--no-config` gives 30 mutants, 1 missed, 29 caught — it does survive the full
suite. It is excluded because the window is `len / 2^64` per call (~1.6e-19 for
a handful of nodes) and `route` takes a `&str`, so no test can construct a key
with a chosen hash. Its sibling `route_by_prompt_hash` takes the hash directly
and therefore CAN test this — it has `route_by_prompt_hash(u64::MAX)` for
exactly that reason. A test that probes generated keys cannot hit the window; I
wrote one, confirmed it passed on both the original and the mutant, and removed
it rather than keep something that looks like coverage.

Revisit if the node count grows near `2^63` (the window becomes material) or if
`hash_key` ever takes an attacker-influenced length. `hash % len` stays correct
either way.

### `tracing_init.rs:116` — `Drop for OtlpGuard` → `()`

The guard's whole job is to call `provider.shutdown()` so buffered spans are
flushed. Dropping the provider does the same thing: `SdkTracerProvider` holds an
`Arc<TracerProviderInner>`, and `TracerProviderInner`'s own `Drop` runs
`self.shutdown()` unless `is_shutdown` is already set
(`opentelemetry_sdk 0.32`, `src/trace/provider.rs:137`). With the guard's `Drop`
emptied, the `Option<SdkTracerProvider>` field is still dropped as part of the
same drop glue, so the processor sees exactly one shutdown either way.

Measured with a counting `SpanProcessor` on a provider built for the test: the
count is 1 both with the real `Drop` and with the mutant. The other two mutants
on this type (`is_enabled` → `false`, `Debug` → `Ok(())`) are NOT equivalent and
are killed by `otlp_guard_debug_and_drop_shuts_the_provider_down`.

### `metrics/exporter/otlp.rs:425` — `delta < 0` → `<= 0` in `updown_delta`

The comparison sits inside the `unwrap_or(...)` argument, so it is evaluated
ONLY when `i64::try_from(delta)` has already failed — that is, when `delta` is
outside `i64`'s range. Probed directly: `0`, `1` and `-1` all convert
successfully and never reach the closure; only `±(i64::MAX + 1)` do. Since the
reachable `delta` values are all non-zero, `< 0` and `<= 0` select the same
branch for every input.

The neighbouring `-` → `+` / `/` on the subtraction and the `>`/`==` variants on
this comparison are NOT equivalent and are killed by
`updown_delta_clamps_at_the_i64_bounds`.

### `metrics/exporter/otlp.rs:627` — `&&` → `||` in the gauge-scale filter

`gauge_scales` is only ever read in the `(Gauge, Atomic)` arm:

```rust
let scale = gauge_scales.get(prom_name).copied().unwrap_or(1.0);
```

so widening the filter from `kind == Gauge && source == Atomic` to
`kind == Gauge || source == Atomic` ADDS keys that are never looked up, and for
every key that IS looked up the two filters agree (those entries satisfy both
conditions, so both select them). The map grows by ~20 entries; the exported
values are identical.

Held as long as `gauge_scales` has exactly one read site. If a second reader
appears for a non-Gauge-or-non-Atomic name, this exclusion must be revisited —
which is why the mutant is registered here rather than left as a survivor.

The three neighbouring comparisons (`kind ==` → `!=`, `source ==` → `!=` on both
filters) are NOT equivalent and are killed by
`one_tick_records_every_schema_instrument`.

### `sampling.rs:264` — `SamplingParams::builder()` → `SamplingParamsBuilder::default()`

`builder()`'s body IS `SamplingParamsBuilder::default()`, so the "mutation" is
the same expression with the type written out; `cargo-mutants` emits it as a
candidate anyway, and it necessarily survives. The builder derives `Default`
over one field, `inner: SamplingParams`, and `SamplingParams`'s own `Default` is
the written impl.

`builder_matches_the_documented_defaults` pins the property the reasoning
depends on (both `Default` impls yielding the documented values), so a future
divergence fails a test rather than the equivalence quietly going wrong.

The neighbouring `with_stop_token_sequences_none` → `Default::default()` IS a
real gap and is killed by `builder_clear_stop_sequences_keeps_other_fields`: the
pre-existing test set only the field it then cleared, so a builder reset that
discarded every other field passed it too.

### `engine/lifecycle.rs:90` — `Some(s) if !s.is_empty()` → `if true`

The match arm only chooses between the caller's stop list and `&[]`. With the
guard relaxed, an EMPTY stop list (`Some(&[..])` holding zero entries) is passed
through instead of being replaced by `&[]`, and the consumer
(`crate::sampling::matches_stop_sequences`) starts with

```rust
if stop.is_empty() || stop.len() > generated_tokens.len() { continue; }
```

so an empty inner list is skipped exactly like an absent one. `[]` and `[[]]`
therefore produce the same answer for every input, which is why no fixture can
tell them apart. Verified against the implementation, not assumed.

### Unobservable rather than equivalent

`RequestQueue::cleanup_priority_queue` (replace with `()`) cannot be
distinguished from a no-op by any fixture: `dequeue` already skips stale heap
entries in its `while let`, and the heap's internal length is not exposed. The
memory it would reclaim is real, so this is a genuine (if minor) leak — just not
one the current interface can observe. It is **not** excluded, so it stays
visible as a known limitation.

### `sampling.rs:505` — `(repeat_penalty - 1.0).abs() > EPS` → `(… + 1.0).abs() > EPS`

The call-site guard in `sample_one_with_params` duplicates the callee's own
guard: `apply_repeat_penalty` opens with
`if (penalty - 1.0).abs() < f32::EPSILON || seen_tokens.is_empty() || logits.is_empty() { return }`.
So the two variants differ only where `|rp - 1| > EPS` is false while
`|rp + 1| > EPS` is true — that is, only at `rp == -1.0`, where the original
skips the call and the mutant makes it.

Measured over `rp ∈ {1, 1+1e-9, 2, 0.5, 0, -0.5, -1, -3}`: every value except
`-1.0` produces identical logits, and at `-1.0` the mutant divides positive
logits by -1 and multiplies negative ones by -1 (a real behavioural
difference). That value is **unreachable in production**: the only producer of
`repeat_penalty` is the OpenAI handlers' `frequency_penalty` mapping,
`(1.0 + fp).max(1e-3)`, with `fp` validated to `[-2.0, 2.0]`, so the result is
always in `[1e-3, 3.0]`.

Verified by applying the edit by hand and running both `--lib` (696 tests) and
the `sampling_params` integration suite: no test fails. Recorded as a
near-equivalence whose only distinguishing input is outside the reachable set —
not a coverage gap, and deliberately NOT excluded from `.cargo/mutants.toml`,
so a future caller that can pass a negative `repeat_penalty` resurfaces it.
