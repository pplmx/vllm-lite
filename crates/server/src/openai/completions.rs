// ! `OpenAI` legacy Completions endpoint: `POST /v1/completions`. Prompt-string in, completion
// string out.
use axum::{
    Extension, Json,
    extract::State,
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
};
use futures::{future::join_all, stream};
use std::convert::Infallible;
use tokio::sync::mpsc;

use super::json::OpenaiJson;
use super::sampling_validation::{
    validate_completion_request_fields, validate_model_conformance, validate_sampling_params,
};
use super::types::{
    CompletionChoice, CompletionChoiceLogprobs, CompletionLogprob, CompletionRequest,
    CompletionResponse, ErrorResponse, Usage,
};
use crate::ApiState;
use crate::security::correlation::CorrelationId;

fn should_skip_token_text(tokenizer: &vllm_model::tokenizer::Tokenizer, text: &str) -> bool {
    text.is_empty() || tokenizer.is_special_token(text)
}

fn clean_completion_text(tokenizer: &vllm_model::tokenizer::Tokenizer, text: &str) -> String {
    tokenizer.clean_special_tokens(text)
}

/// Build one `choices[]` entry for an `n > 1` streaming *finish* event.
///
/// `OpenAI`'s streaming-completions contract requires every `choices[]`
/// entry to carry a `text` field (even an empty string) so clients that
/// concatenate chunk texts never hit a missing key. The token chunks all
/// emit `text`; the finish events must too.
fn parallel_finish_choice(index: usize, finish_reason: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "index": index,
        // `text` carries a candidate's held-back tail (or "")
        // so buffered partial bytes are not dropped at finish.
        "text": text,
        "finish_reason": finish_reason,
    })
}

/// Extract the bare [`vllm_traits::TokenId`] sequence from a `Vec<SampledToken>`.
/// Used when passing per-token data to the tokenizer (which only
/// understands `&[u32]`); the `logprob` + `top_logprobs` fields are
/// preserved separately for the `CompletionChoice::logprobs`
/// rendering (P36 v0.3 wire-type follow-up engine wire-through).
fn token_ids(sampled: &[vllm_traits::SampledToken]) -> Vec<vllm_traits::TokenId> {
    sampled.iter().map(|s| s.token).collect()
}

/// Build the `CompletionChoiceLogprobs` payload (P36 v0.3 wire-type
/// follow-up engine wire-through) from the engine's per-token
/// `SampledToken` stream. Returns `None` when the request did not
/// ask for logprobs (`req.logprobs.is_none()`).
///
/// When `req.logprobs = Some(0)`, returns `Some` with all-empty
/// parallel arrays — `OpenAI`'s spec keeps the container present (so
/// clients can rely on `choices[0].logprobs` being non-null when
/// the request mentioned `logprobs` at all) but with no top-K
/// alternatives. The sampled-token logprobs are still populated via
/// `token_logprobs` when `req.logprobs = Some(0)` because the
/// engine's `sample_one_with_params` always populates `SampledToken::logprob`.
fn build_completion_choice_logprobs(
    tokenizer: &vllm_model::tokenizer::Tokenizer,
    sampled: &[vllm_traits::SampledToken],
    req_logprobs: Option<u32>,
) -> Option<CompletionChoiceLogprobs> {
    let top_n = req_logprobs?;
    // Same contract as the chat twin: speculative-accepted draft
    // placeholders carry a fabricated logprob (0.0, no top-logprobs), so
    // suppress the whole payload rather than emit misleading values.
    if super::chat::contains_speculative_placeholder(sampled) {
        return None;
    }
    let tokens: Vec<String> = sampled
        .iter()
        .map(|s| tokenizer.decode(&[s.token]))
        .collect();
    let token_logprobs: Vec<f32> = sampled.iter().map(|s| s.logprob).collect();
    let top_logprobs: Vec<Vec<CompletionLogprob>> = sampled
        .iter()
        .map(|s| {
            if top_n == 0 || s.top_logprobs.is_empty() {
                Vec::new()
            } else {
                s.top_logprobs
                    .iter()
                    .take(top_n as usize)
                    .map(|&(tok, lp)| {
                        let text = tokenizer.decode(&[tok]);
                        CompletionLogprob {
                            token: text.clone(),
                            logprob: lp,
                            bytes: Some(text.into_bytes()),
                        }
                    })
                    .collect()
            }
        })
        .collect();
    Some(CompletionChoiceLogprobs {
        tokens,
        token_logprobs,
        top_logprobs,
    })
}

/// Rank N `best_of` candidates by mean logprob (P37 v0.x wire-type
/// follow-up — engine wire-through helper for `best_of`).
///
/// Returns the index of the candidate with the highest mean logprob
/// across its generated tokens. The mean is the simple arithmetic
/// mean of per-token `SampledToken::logprob` values — matches
/// `OpenAI`'s "mean log probability" wording (length-normalized by
/// design; `OpenAI` does not specify a length-penalty variant here).
///
/// **Tie-breaking:** when two candidates have equal mean logprob (to
/// within `f32::EPSILON`), the one with the lower `seq_id` wins.
/// `seq_id` is monotonically assigned by the scheduler in the order
/// the engine admits the request, so the tie-break is deterministic
/// across runs (no RNG dependency) — important for snapshot /
/// regression testing.
///
/// **Defensive defaults:**
/// - Empty input → returns `0` (no candidates to rank; caller should
///   not reach this in practice because `best_of >= 1` is enforced
///   by `validate_completion_meta`).
/// - Candidate with zero generated tokens → mean logprob is `0.0`
///   (sum is `0`, divide by `1` per `OpenAI` convention — empty
///   completions are extremely rare but can occur if the engine
///   emits a `finish_reason = length` before any sampled token
///   reaches the HTTP layer).
///
/// Each candidate's `seq_id` is the index of its `Vec<SampledToken>`
/// in the input slice — we use the slice index as the `seq_id` proxy
/// because the candidates are admitted in order and we don't need
/// the full `SeqId` for tie-breaking (any monotonically-increasing
/// deterministic value works).
fn rank_by_mean_logprob(candidates: &[Vec<vllm_traits::SampledToken>]) -> usize {
    if candidates.is_empty() {
        return 0;
    }
    candidates
        .iter()
        .enumerate()
        .map(|(i, sampled)| {
            let mean = if sampled.is_empty() {
                0.0
            } else {
                let sum: f32 = sampled.iter().map(|s| s.logprob).sum();
                sum / sampled.len() as f32
            };
            (i, mean)
        })
        // Highest mean logprob wins; ties broken by lowest seq_id
        // (slice index, which is monotonically assigned per the
        // engine's admission order).
        .max_by(|(i_a, mean_a), (i_b, mean_b)| {
            mean_a
                .partial_cmp(mean_b)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| i_b.cmp(i_a)) // lower i wins on tie
        })
        .map_or(0, |(i, _)| i)
}

/// Forward the legacy-completions request's sampling fields onto a
/// fresh `vllm_core::types::Request` (P27/P28/P29/P30/P34/P36
/// sampling-params wire-through; P37 reuses this for the
/// `best_of` per-candidate requests so each candidate gets the
/// exact same sampling config the user submitted; P39 parameterises
/// the seed by `candidate_index` so each `n > 1` / `best_of > 1`
/// candidate gets a distinct per-candidate seed).
///
/// The function is the single authoritative point for the
/// legacy-endpoint → `SamplingParams` mapping; both the streaming
/// and non-streaming paths in `completions()` call it, and the
/// `best_of` / `n > 1` paths call it N times (once per candidate).
/// Keeping the mapping in one place means the contract stays in
/// sync across all paths.
///
/// Field-level rationale (see the chat handler for the long-form
/// comments on each mapping):
/// - `temperature`: forwarded verbatim.
/// - `top_p`: forwarded verbatim (validator already range-checked).
/// - `frequency_penalty`: maps to `repeat_penalty = (1.0 + fp).max(1e-3)`
///   per P29's sign-aware engine refactor.
/// - `presence_penalty`: forwarded verbatim (additive bias).
/// - `logit_bias`: cloned verbatim (validator already bounds each value).
/// - `seed`: P39 — applied via `per_candidate_seed(req.seed, candidate_index)`
///   so each candidate gets `seed.wrapping_add(candidate_index as u64)`
///   (deterministic + distinct). `candidate_index = 0` reduces to the
///   pre-P39 behaviour (`seed as u64` cast). The single-shot path
///   passes `0` so existing users see no behaviour change.
/// - `logprobs`: forwarded verbatim to `top_logprobs` (the legacy
///   endpoint's `logprobs` is `u32 0..=5`; the engine treats
///   `Some(0)` as "compute sampled-token logprob only, no top-K").
/// - `stop_token_sequences`: forwarded verbatim from the caller. The
///   caller tokenizes the user's `stop` strings via `state.tokenizer.encode`
///   before invoking this helper — the populator itself stays a pure
///   function with no `ApiState` dependency. `None` and `Some(vec![])`
///   are both treated as "no stop check" (the engine skips
///   `matches_stop_sequences` entirely in that case).
fn populate_completion_sampling_params(
    request: &mut vllm_core::types::Request,
    req: &CompletionRequest,
    stop_token_sequences: Option<Vec<Vec<vllm_traits::TokenId>>>,
    candidate_index: usize,
) {
    if let Some(temp) = req.temperature {
        request.sampling_params.temperature = temp;
    }
    if let Some(top_p) = req.top_p {
        request.sampling_params.top_p = top_p;
    }
    if let Some(fp) = req.frequency_penalty {
        request.sampling_params.repeat_penalty = (1.0 + fp).max(1e-3);
    }
    if let Some(pp) = req.presence_penalty {
        request.sampling_params.presence_penalty = pp;
    }
    if let Some(ref lb) = req.logit_bias {
        request.sampling_params.logit_bias = Some(lb.clone());
    }
    // P39: per-candidate seed derivation. The populator is the
    // single authoritative point for the OpenAI → SamplingParams
    // mapping, so the i64 → u64 cast + `wrapping_add(index)` happens
    // here (instead of after the populator) — keeps the cast chain
    // in one place and lets the single-shot path opt out by passing
    // `candidate_index = 0` (identity for `wrapping_add(0)`).
    request.sampling_params.seed = per_candidate_seed(req.seed, candidate_index);
    request.sampling_params.top_logprobs = req.logprobs;
    request.sampling_params.stop_token_sequences = stop_token_sequences;
}

/// Spawn one of N parallel candidates for an `n > 1` or
/// `best_of > 1` request (P37 v0.x wire-type follow-up — engine
/// wire-through helper for `best_of`; P39 rename + parameterise so
/// the same helper powers `n > 1`). Each candidate is an
/// independent `EngineMessage::AddRequest` using the exact same
/// prompt + sampling params the user submitted; the caller
/// (`run_best_of` ranks by mean logprob + returns ONE; `run_n_parallel_completions`
/// collects all N — added in P39 Task 4) processes the N streams
/// per its own contract.
///
/// Sampling params are identical across candidates EXCEPT for the
/// seed, which is derived deterministically via
/// `per_candidate_seed(seed, candidate_index)` (P39). Each candidate
/// gets `seed.wrapping_add(candidate_index as u64)` so the N streams
/// produce distinct outputs (matching P34's per-sequence independence
/// contract; without per-candidate seed derivation all N candidates
/// would receive the same seed and produce identical outputs).
///
/// Returns the candidate's full token stream alongside its
/// `FinishReason` so the caller can render the chosen completion's
/// `finish_reason` in the response (matches `OpenAI`'s contract:
/// the response's `finish_reason` is the chosen candidate's, not
/// the request's aggregate).
///
/// **Concurrency note:** the candidate is spawned via `tokio::spawn`
/// so all N candidates run in parallel. Each carries its own clone
/// of `ApiState` (cheap — all fields are `Arc`-wrapped) and its own
/// clone of the prompt tokens. The engine's bounded mailbox
/// (`engine_tx.try_send`) ensures a saturated engine surfaces as
/// `503 engine_overloaded` rather than blocking the HTTP handler.
///
/// **Cancellation note:** each candidate is non-streaming-only
/// (`best_of` never streams — see the validator's silence on
/// `stream + best_of > 1`; `n > 1` streaming uses a separate helper
/// added in P39 Task 5), so we don't need a `seq_id` round-trip —
/// there is no client disconnect to propagate mid-flight. The
/// candidate runs to natural completion (engine closes
/// `response_tx` after the sequence finishes or hits `max_tokens`).
async fn spawn_n_candidate(
    state: ApiState,
    req: CompletionRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    max_tokens: usize,
    correlation_id: String,
    candidate_index: usize,
) -> Result<
    (
        usize,
        Vec<vllm_traits::SampledToken>,
        vllm_traits::FinishReason,
    ),
    (axum::http::StatusCode, Json<ErrorResponse>),
> {
    // `max_tokens` is the upper bound on *generated* tokens (prompt not
    // included), matching the OpenAI API semantics and the `Request`
    // documentation. The engine's completion check subtracts `prompt_len`
    // internally, so we pass `max_tokens` directly — no need to add
    // `prompt_tokens.len()` as the previous workaround did.
    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38 v0.3 wire-type engine wire-through: tokenize the user's
    // stop strings at the HTTP boundary and forward as
    // `SamplingParams::stop_token_sequences`. The populator stays a
    // pure function (no `ApiState` dependency), so the caller
    // tokenizes first and passes the pre-tokenized result in.
    let stop_token_sequences = tokenize_stop_sequences(req.stop.as_deref(), &state.tokenizer)?;

    // P39: forward `candidate_index` so the populator derives the
    // per-candidate seed. For `best_of` callers this is `i in 0..best_of`;
    // for `n > 1` callers (Task 4) this is `i in 0..n`.
    populate_completion_sampling_params(&mut request, &req, stop_token_sequences, candidate_index);
    validate_sampling_params(&request.sampling_params)?;

    let (response_tx, mut response_rx) = mpsc::channel(64);
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();
    // Each candidate owns its own sequence. Without the seq_id the handler
    // has no way to release it when the client goes away, so an abandoned
    // `n > 1` / `best_of > 1` request would leave every candidate generating
    // to `max_tokens`. Built before the enqueue so any drop after the engine
    // takes ownership still cancels.
    let (seq_id_tx, seq_id_rx) = tokio::sync::oneshot::channel();
    let cancel_guard = super::chat::CancelOnDrop {
        engine_tx: state.engine_tx.clone(),
        seq_id: std::sync::atomic::AtomicU64::new(0),
        fired: std::sync::atomic::AtomicBool::new(false),
        request_id: correlation_id.clone(),
    };

    // REL-01: try_send surfaces saturation as 503 instead of blocking.
    state
        .engine_tx
        .try_send(vllm_core::types::EngineMessage::AddRequest {
            request: Box::new(request),
            response_tx,
            seq_id_tx: Some(seq_id_tx),
            finish_reason_tx: Some(finish_reason_tx),
            request_id: Some(correlation_id),
        })
        .map_err(|e| super::chat::map_engine_send_error(&e))?;

    // Bounded like the streaming path: a wedged engine must fail this
    // candidate rather than park the worker forever.
    match tokio::time::timeout(super::chat::SEQ_ID_TIMEOUT, seq_id_rx).await {
        Ok(Ok(seq_id)) => {
            cancel_guard
                .seq_id
                .store(seq_id, std::sync::atomic::Ordering::Release);
        }
        Ok(Err(_)) | Err(_) => {
            return Err((
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse::with_code(
                    "Failed to reach the engine",
                    "server_error",
                    "engine_unavailable",
                )),
            ));
        }
    }

    // Collect the candidate's full token stream.
    let mut tokens = Vec::new();
    while let Some(sampled) = response_rx.recv().await {
        tokens.push(sampled);
    }
    cancel_guard.disarm();

    // Engine sends the reason before closing the response channel,
    // so this resolves immediately in the normal case. Fall back to
    // `Stop` only when the oneshot was dropped without a value
    // (e.g. engine panicked between the two steps).
    let finish_reason = finish_reason_rx
        .await
        .unwrap_or(vllm_traits::FinishReason::Stop);
    Ok((candidate_index, tokens, finish_reason))
}

/// Derive a deterministic per-candidate seed for `n > 1` / `best_of > 1`.
///
/// `None` propagates as `None` (the engine falls back to its thread-local
/// default RNG, which is per-sequence independent per P34).
///
/// `Some(seed)` produces `Some((seed as u64).wrapping_add(candidate_index as u64))` —
/// deterministic + distinct per candidate (avoids identical outputs when
/// all candidates share the same seed). The `i64 → u64` cast via `as`
/// matches P38's `populate_completion_sampling_params` convention
/// (wraps negatives per `OpenAI`'s i64 contract); the `wrapping_add`
/// then operates on u64 for overflow-safe candidate differentiation.
/// Matches P34's per-sequence independence contract.
// clippy::single_option_map would inline this to the caller, but we keep it
// as a named utility because it encapsulates the P39 seed-derivation contract
// (i64→u64 cast + wrapping_add for candidate differentiation) and is shared
// across completions.rs and chat.rs with dedicated unit tests.
#[allow(clippy::single_option_map)]
pub(super) fn per_candidate_seed(seed: Option<i64>, candidate_index: usize) -> Option<u64> {
    seed.map(|s| (s as u64).wrapping_add(candidate_index as u64))
}

/// Tokenize user-supplied `stop` strings into `Vec<Vec<TokenId>>`.
///
/// `None` / empty stop strings → `Ok(None)` (engine skips stop-sequence
/// matching entirely). Non-empty stop strings are tokenized and filtered
/// for zero-length encodings.
///
/// # Errors
///
/// Returns `400 invalid_request_error` when EVERY stop string tokenizes
/// to zero tokens: the chat twin
/// (`tokenize_chat_stop_sequences`) refuses the same input, and silently
/// disabling a user's stop strings can emit output they explicitly asked
/// to halt. Shared by all three completion spawn paths (single-shot,
/// `best_of`, and `n > 1`) to guarantee identical stop-sequence handling
/// end-to-end.
fn tokenize_stop_sequences(
    stop: Option<&[String]>,
    tokenizer: &vllm_model::tokenizer::Tokenizer,
) -> Result<Option<Vec<Vec<vllm_traits::TokenId>>>, (axum::http::StatusCode, Json<ErrorResponse>)> {
    let Some(stop_seqs) = stop else {
        return Ok(None);
    };
    if stop_seqs.is_empty() {
        return Ok(None);
    }
    let token_ids: Vec<Vec<vllm_traits::TokenId>> = stop_seqs
        .iter()
        .map(|s| tokenizer.encode(s))
        .filter(|toks| !toks.is_empty())
        .collect();
    if token_ids.is_empty() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "stop sequences tokenize to zero tokens (no tokenizable content)",
                "invalid_request_error",
            )),
        ));
    }
    Ok(Some(token_ids))
}

/// Run the `n > 1` path on the legacy `/v1/completions` endpoint
/// (P39 v0.x wire-type follow-up — engine wire-through helper for
/// `n`). Spawns N parallel candidates via [`spawn_n_candidate`]
/// (passing `i in 0..n` as the `candidate_index`), joins them, and
/// assembles ALL N completions into the response (NOT ranked —
/// distinct from `best_of`'s "return ONE" semantics).
///
/// **Structural mirror of [`run_best_of`]:** both spawn N candidates
/// the same way; the difference is the post-join step:
/// - `run_best_of` calls [`rank_by_mean_logprob`] and returns the
///   SINGLE best candidate's text in a one-element `choices` vec.
/// - `run_n_parallel_completions` (this function) returns ALL N
///   candidates' texts in an N-element `choices` vec, with each
///   choice's `index` set to its candidate position (0..N).
///
/// **Per-candidate seed derivation:** each candidate's seed is
/// derived via `per_candidate_seed(req.seed, candidate_index)` so
/// the N streams produce distinct outputs (P34 per-sequence
/// independence contract; without per-candidate seed derivation,
/// all N candidates would share the same seed and produce identical
/// outputs for non-greedy sampling — defeats the purpose of
/// `n > 1`).
///
/// **`usage.completion_tokens` = sum across N candidates.** Matches
/// `OpenAI`'s billing semantics — the client pays for N independent
/// generated streams, so the usage token count is the sum (each
/// candidate's per-token cost is fully accounted for).
///
/// **`echo` / `suffix` interaction:** the validator already rejects
/// `n > 1 × echo = true` and `n > 1 × suffix = Some(_)` (Task 1,
/// spec §4.6.2), so this helper does NOT call
/// `apply_completion_meta`. Each choice's text is the raw
/// continuation only — `clean_completion_text` handles the special-
/// token stripping; the prefix/suffix are intentionally omitted.
///
/// **Partial-failure semantics:** mirrors [`run_best_of`]. If any of
/// the N candidates fails (engine error / overload / panic), the
/// first error wins and the other candidates' results are
/// discarded. We do NOT issue `EngineMessage::CancelRequest` for
/// the still-running candidates — they run to natural completion
/// and free their scheduler slots on their own (per the P37
/// rationale; the alternative — per-candidate `seq_id` tracking +
/// cancel — adds significant complexity for a corner case).
///
/// Resolve the model id reported on a `/v1/completions` response
///
/// The legacy endpoint's `model` field is optional by design (see the
/// [`CompletionRequest`] field doc), but a missing value must NOT echo
/// the literal placeholder `"default"` — a client keying off
/// `response.model` (routing, billing, logging) previously saw a fake
/// id indistinguishable from a real one. When the client omits `model`,
/// report the model actually serving (`state.tokenizer.model_name()`,
/// the same source as `GET /v1/models`); `"unknown"` only when even the
/// tokenizer has no name (stub loaders). A client-provided `model` is
/// echoed verbatim (proxy convention; request/loaded-model conformance
/// is a separate contract).
fn response_model(req: &CompletionRequest, state: &ApiState) -> String {
    req.model.clone().unwrap_or_else(|| {
        state
            .tokenizer
            .model_name()
            .unwrap_or_else(|| "unknown".to_string())
    })
}

/// **Streaming interaction:** `n > 1` + `stream = true` is handled
/// by the streaming wire-through (Task 5), which uses a separate
/// helper that interleaves N SSE channels. This helper is
/// non-streaming-only — the `completions()` handler dispatches to
/// the streaming helper first when `stream = true`.
async fn run_n_parallel_completions(
    state: ApiState,
    req: CompletionRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    prompt: String,
    prompt_tokens_len: usize,
    max_tokens: usize,
    correlation_id: CorrelationId,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // `n` is `Option<i64>`; a negative value would wrap to a huge `usize`
    // here. Callers reach this only through the public `completions` handler,
    // which runs `validate_completion_request_fields` (`n >= 1`,
    // `n <= MAX_N`) before dispatching — so the cast is safe, but the
    // guarantee lives one frame up.
    // `n` is `Option<i64>`; a negative value would wrap to a huge `usize`
    // here. Callers reach this only through the public `completions` handler,
    // which runs `validate_completion_request_fields` (`n >= 1`,
    // `n <= MAX_N`) before dispatching — so the cast is safe, but the
    // guarantee lives one frame up.
    let n = req.n.unwrap_or(1) as usize;

    // Spawn N candidates. Each task is independent and runs in
    // parallel; we send all N `EngineMessage::AddRequest` messages
    // to the engine mailbox in quick succession so the engine sees
    // them as one batch (when N is small enough to fit the bounded
    // mailbox capacity — REL-01 saturation surfaces as the first
    // candidate's 503 try_send error, which we propagate below).
    //
    // **Identical to `run_best_of`'s spawn loop** — only the
    // post-join assembly differs. P39 passes `i in 0..n` as the
    // `candidate_index` so each candidate gets a distinct
    // per-candidate seed via `per_candidate_seed(seed, i)`.
    let mut candidates_set: tokio::task::JoinSet<_> = tokio::task::JoinSet::new();
    for i in 0..n {
        let state = state.clone();
        let req = req.clone();
        let prompt_tokens = prompt_tokens.clone();
        let correlation_id = correlation_id.0.clone();
        // `JoinSet` rather than detached handles: dropping it aborts the
        // candidates that have not finished, so an abandoned request (client
        // gone, or one candidate erroring and returning early) does not leave
        // the rest generating to `max_tokens` for nobody.
        candidates_set.spawn(spawn_n_candidate(
            state,
            req,
            prompt_tokens,
            max_tokens,
            correlation_id,
            i,
        ));
    }

    // Join all candidates. First failure wins (the other candidates
    // keep running in the background — see the partial-failure
    // comment in the module doc above).
    //
    // We carry BOTH the per-candidate `Vec<SampledToken>` AND its
    // `FinishReason` through to the assembly step. `best_of` only
    // needs the single best candidate's pair; `n > 1` needs all N.
    // `JoinSet::join_next` yields in COMPLETION order, but `choices[]` must be
    // laid out in candidate order (`index` labels the candidate). Appending on
    // arrival would pair one candidate's text with another's index.
    let mut candidates: Vec<Vec<vllm_traits::SampledToken>> = vec![Vec::new(); n];
    let mut candidate_finish_reasons: Vec<Option<vllm_traits::FinishReason>> = vec![None; n];
    while let Some(joined) = candidates_set.join_next().await {
        match joined {
            Ok(Ok((index, tokens, finish_reason))) => {
                if let Some(slot) = candidates.get_mut(index) {
                    *slot = tokens;
                    candidate_finish_reasons[index] = Some(finish_reason);
                }
            }
            Ok(Err(e)) => return Err(e),
            Err(e) => {
                return Err((
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse::new(
                        format!("n > 1 candidate task panicked: {e}").as_str(),
                        "server_error",
                    )),
                ));
            }
        }
    }

    // Assemble N choices — one per candidate, in candidate order.
    // Each choice carries:
    // - `index`: 0-based candidate position (matches OpenAI's
    //   convention for `n > 1` responses).
    // - `text`: the decoded continuation with special tokens
    //   stripped (echo / suffix intentionally omitted — see the
    //   module doc above for the validator's cross-field rules).
    // - `logprobs`: per-candidate `CompletionChoiceLogprobs` when
    //   the request asked for `logprobs = Some(n)` (P36 helper,
    //   reused per-candidate).
    // - `finish_reason`: per-candidate OpenAI string ("length" /
    //   "stop"). Mirrors the single-shot mapping.
    let choices: Vec<CompletionChoice> = candidates
        .iter()
        .zip(candidate_finish_reasons.iter())
        .enumerate()
        .map(|(index, (tokens, finish_reason))| {
            let text = clean_completion_text(
                &state.tokenizer,
                &state.tokenizer.decode(&token_ids(tokens)),
            );
            // Every slot is filled by the join loop, which only exits once the
            // set is drained or a candidate error aborted the request.
            let finish_reason_string = match finish_reason
                .unwrap_or(vllm_traits::FinishReason::Stop)
            {
                vllm_traits::FinishReason::Length => "length",
                vllm_traits::FinishReason::Stop | vllm_traits::FinishReason::Cancelled => "stop",
            };
            CompletionChoice {
                index: index as i32,
                text,
                logprobs: build_completion_choice_logprobs(&state.tokenizer, tokens, req.logprobs),
                finish_reason: Some(finish_reason_string.to_string()),
            }
        })
        .collect();

    // usage: completion_tokens = sum across N candidates (OpenAI
    // billing convention — the client pays for N independent
    // streams). total_tokens = prompt_tokens + sum-completion-tokens.
    //
    // Same rationale as the chat twin
    // (`crates/server/src/openai/chat.rs`, `run_n_parallel_chat`):
    // `prompt_tokens` is an input-side property of the request, so it is
    // counted once, not once per choice.
    let total_completion_tokens: usize = candidates.iter().map(Vec::len).sum();
    let usage = Usage::new(prompt_tokens_len, total_completion_tokens);
    let response = CompletionResponse::new(
        format!("cmpl-{}", uuid::Uuid::new_v4()),
        response_model(&req, &state),
        choices,
        usage,
    );

    // The `prompt` parameter is unused in the non-streaming
    // assembly (echo is rejected by the validator when n > 1, so we
    // never need to prepend it). It's kept in the signature for
    // symmetry with `run_best_of` / `completions()` so the call
    // site reads uniformly.
    let _ = prompt;

    Ok(Json(response).into_response())
}

/// One candidate's streaming channels (P39 v0.x wire-type follow-up
/// — engine wire-through helper for `n > 1` streaming). Returned by
/// [`spawn_n_streaming_candidate`] and consumed by the SSE loop in
/// [`stream_n_parallel_completions`].
///
/// The struct owns the receiver halves so the caller can drive the
/// per-candidate stream independently. The `response_rx` yields
/// `SampledToken` values one at a time; `finish_reason_rx` yields
/// the final `FinishReason` just before `response_tx` is dropped by
/// the engine (P38 API-01 contract); `seq_id_rx` yields the
/// engine-assigned `SeqId` for cancellation on client disconnect
/// (P37 production-readiness §4 — same pattern as the single-shot
/// `stream_completion`).
struct StreamingCandidateChannels {
    index: usize,
    response_rx: mpsc::Receiver<vllm_traits::SampledToken>,
    finish_reason_rx: Option<tokio::sync::oneshot::Receiver<vllm_traits::FinishReason>>,
    seq_id_rx: Option<tokio::sync::oneshot::Receiver<vllm_traits::SeqId>>,
}

/// Internal event flowing from the per-candidate forwarding tasks
/// into the SSE assemble loop (P39 v0.x wire-type follow-up —
/// streaming engine wire-through for `n > 1`).
///
/// Each candidate contributes one `Token` event per generated
/// token (in arrival order across candidates — mpsc preserves
/// arrival order at the receiver). When the candidate's
/// `response_rx` closes, the forwarding task emits one `Finished`
/// event carrying the `FinishReason` learned from the
/// `finish_reason_rx` oneshot (the engine sends the reason just
/// before dropping `response_tx`, per P38 API-01).
#[derive(Debug)]
enum NParallelSseEvent {
    Token {
        index: usize,
        token: vllm_traits::SampledToken,
    },
    Finished {
        index: usize,
        finish_reason: vllm_traits::FinishReason,
    },
}

/// State for the `stream::unfold` loop in
/// [`stream_n_parallel_completions`]. Owns the shared
/// `mpsc::Receiver<NParallelSseEvent>`, the tokenizer (for decoding
/// each token), the per-candidate `FinishReason` accumulator, and
/// the cancel guards (one per candidate — P37 production-readiness
/// §4 — dropped automatically if the SSE stream is abandoned, which
/// fires `EngineMessage::CancelRequest` for each in-flight candidate).
struct NParallelStreamingState {
    rx: mpsc::Receiver<NParallelSseEvent>,
    tokenizer: std::sync::Arc<vllm_model::tokenizer::Tokenizer>,
    /// Model id echoed on every chunk — the non-streaming
    /// response and `OpenAI` streaming chunks both carry it.
    model: String,
    /// One `created` epoch captured at stream start, stamped on every
    /// chunk so they agree.
    created: i64,
    /// One completion id per stream — mirrors `model` /
    /// `created` so every chunk of this n > 1 response carries the same
    /// per-request `cmpl-<uuid>` instead of the old shared `"cmpl-stream"`
    /// constant, which made clients deduping/correlating by `id` collide
    /// across streams.
    id: String,
    /// Per-candidate incremental UTF-8-safe stream decoders.
    decoders: Vec<vllm_model::tokenizer::StreamingDecoder>,
    /// `finish_reasons[i]` = `Some(reason)` once candidate `i` has
    /// emitted its `Finished` event; `None` while still active.
    /// Used to assemble the final SSE event once ALL N candidates
    /// have finalized (when every entry is `Some`).
    finish_reasons: Vec<Option<vllm_traits::FinishReason>>,
    cancel_guards: Vec<std::sync::Arc<crate::openai::chat::CancelOnDrop>>,
    terminal: NParallelTerminal,
}

#[derive(Debug)]
enum NParallelTerminal {
    Streaming,
    EmitDoneSentinel,
    Done,
}

/// Spawn one of N parallel streaming candidates for an `n > 1`
/// request (P39 v0.x wire-type follow-up — engine wire-through
/// helper for `n > 1` STREAMING). Mirrors [`spawn_n_candidate`]'s
/// setup (build `Request`, tokenize stop sequences, populate
/// sampling params via `populate_completion_sampling_params` with
/// the `candidate_index` for per-candidate seed derivation, validate
/// sampling params, then `try_send` the `EngineMessage::AddRequest`)
/// but DOES NOT collect the per-token stream — returns the receiver
/// channels so the SSE loop can drive the per-candidate streams
/// concurrently.
///
/// **Why a separate helper:** [`spawn_n_candidate`] is non-streaming
/// only — it loops over `response_rx.recv().await` to completion
/// before returning. For streaming we need to keep `response_rx`
/// alive across many `SSE` events (one per token) without joining
/// the candidate prematurely. The split mirrors how P37's
/// `stream_completion` inlines its own setup inside the SSE
/// closure: we extract the setup into a helper so it can be called
/// N times in a loop for the parallel case.
///
/// **No `tokio::spawn` here:** the function returns immediately
/// after `try_send` — it does NOT await `response_rx`, so calling
/// it N times in a tight loop is fine (no head-of-line blocking).
/// The caller spawns one forwarding task per candidate that drives
/// the per-candidate stream into a shared SSE event channel.
///
/// **`seq_id_tx` is set:** unlike the non-streaming
/// [`spawn_n_candidate`] (which passes `None`), this helper sets
/// `seq_id_tx = Some(_)` so the caller can recover the
/// engine-assigned `SeqId` for cancellation on client disconnect
/// (P37 production-readiness §4). The caller awaits `seq_id_rx`
/// with a 1 s timeout after spawning all N (matches the
/// single-shot `stream_completion` pattern).
///
/// Declared `async` for caller compatibility (all callers use `.await`).
/// The body is synchronous today but may require async engine submission
/// or tokenizer operations in the future.
#[allow(clippy::unused_async)]
async fn spawn_n_streaming_candidate(
    state: ApiState,
    req: CompletionRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    max_tokens: usize,
    correlation_id: String,
    candidate_index: usize,
) -> Result<StreamingCandidateChannels, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // `max_tokens` is the upper bound on *generated* tokens — pass it
    // directly to the engine (see `spawn_n_candidate` for rationale).
    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38 v0.3 wire-type engine wire-through: tokenize the user's
    // stop strings at the HTTP boundary and forward as
    // `SamplingParams::stop_token_sequences`. Identical to
    // `spawn_n_candidate`'s setup so every candidate honors the
    // user's stop set end-to-end.
    let stop_token_sequences = tokenize_stop_sequences(req.stop.as_deref(), &state.tokenizer)?;

    // P39: per-candidate seed derivation (identical to
    // `spawn_n_candidate`).
    populate_completion_sampling_params(&mut request, &req, stop_token_sequences, candidate_index);
    validate_sampling_params(&request.sampling_params)?;

    let (response_tx, response_rx) = mpsc::channel(64);
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();
    let (seq_id_tx, seq_id_rx) = tokio::sync::oneshot::channel();

    // REL-01: try_send surfaces saturation as 503 instead of blocking.
    state
        .engine_tx
        .try_send(vllm_core::types::EngineMessage::AddRequest {
            request: Box::new(request),
            response_tx,
            seq_id_tx: Some(seq_id_tx), // streaming — propagate client disconnect
            finish_reason_tx: Some(finish_reason_tx),
            request_id: Some(correlation_id),
        })
        .map_err(|e| super::chat::map_engine_send_error(&e))?;

    Ok(StreamingCandidateChannels {
        index: candidate_index,
        response_rx,
        finish_reason_rx: Some(finish_reason_rx),
        seq_id_rx: Some(seq_id_rx),
    })
}

/// Build one `CancelOnDrop` guard per candidate `seq_id` (P39
/// v0.x wire-type follow-up — T5 refactor: `n > 1` streaming
/// helper).
///
/// Used in two places in [`stream_n_parallel_completions`]:
///
/// 1. **Happy path** — after all N `seq_id_rx`s resolve
///    successfully, the returned `Vec<Arc<CancelOnDrop>>` is
///    stored in the `stream::unfold` state so Drop on stream
///    abandonment fires `EngineMessage::CancelRequest` for every
///    in-flight sequence. Disarmed on natural completion so Drop
///    is a no-op.
/// 2. **Partial-failure cleanup** — when one or more candidates
///    drop their `seq_id_tx` without sending (engine panic or
///    similar), we collect the `seq_ids` we DID receive and build
///    a transient vec of guards just to drop at the error-return
///    site. The Drop path fires `CancelRequest` for each admitted
///    sequence so we don't leak scheduler slots on a 503 path.
///
/// The guard's `Drop` impl returns early on `seq_id = 0` (the
/// rejected-admission sentinel), so passing an `ids` vec with
/// zero entries is safe — the Drop loop just no-ops for those.
fn build_n_cancel_guards(
    state: &ApiState,
    seq_ids: &[vllm_traits::SeqId],
) -> Vec<std::sync::Arc<crate::openai::chat::CancelOnDrop>> {
    seq_ids
        .iter()
        .map(|&seq_id| {
            std::sync::Arc::new(crate::openai::chat::CancelOnDrop {
                engine_tx: state.engine_tx.clone(),
                seq_id: std::sync::atomic::AtomicU64::new(seq_id),
                fired: std::sync::atomic::AtomicBool::new(false),
                request_id: format!(
                    "cmpl_{}",
                    uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
                ),
            })
        })
        .collect()
}

/// Run the `n > 1` STREAMING path on the legacy `/v1/completions`
/// endpoint (P39 v0.x wire-type follow-up — engine wire-through
/// helper for `n` × `stream = true`). Spawns N parallel candidates
/// via [`spawn_n_streaming_candidate`], interleaves their per-token
/// streams into one SSE event stream, and emits `[DONE]` after all
/// N finalize.
///
/// **Deviation from spec §4.3:** the spec sketches a
/// `StreamingCandidateState` struct + `assemble_streaming_event
/// (candidates: &[StreamingCandidateState]) -> serde_json::Value`
/// helper that runs after every `select!` round across the N
/// `response_rx` channels (one `select!` macro with N branches,
/// one state vec, one helper call per round). This implementation
/// instead uses an **arrival-order merge via forwarding tasks**:
/// each candidate has a `tokio::spawn`'d forwarding task that
/// pushes `NParallelSseEvent`s into a shared mpsc channel, and
/// the SSE assemble loop (`stream::unfold` over the channel)
/// emits one event per arrival. Why the deviation:
///
/// - **No head-of-line blocking.** A round-locked merge would
///   inflate per-event latency to the slowest candidate — wasteful
///   when one candidate finishes much later than the others.
///   Arrival-order merge keeps per-event latency tight while still
///   emitting every candidate's `index` + tokens across the stream.
/// - **Simpler state machine.** The forwarding tasks own the
///   per-candidate state machine (token loop → finalize → emit
///   `Finished`); the assemble loop is a single `match` over the
///   shared channel. No need to hand-roll a `select!` macro with N
///   branches or maintain a `Vec<StreamingCandidateState>` between
///   rounds.
/// - **No separate `assemble_streaming_event` helper.** Event
///   assembly is inlined in the `stream::unfold` closure (the two
///   emit sites — per-token arrival + intermediate/terminal
///   finish — are 4-5 lines each). Pulling them into a helper
///   would add indirection without removing duplication.
///
/// The wire shape is preserved: token events carry ONE choice
/// with `index + text` (per the spec's per-token emit),
/// intermediate per-candidate finish events carry the just-
/// finished candidate's `index + finish_reason` only, and the
/// final consolidated event carries N choices with `finish_reason`
/// each (per the spec's `assemble_streaming_event` close-of-stream
/// behavior). The wire-shape tests in §4.9.4
/// (`test_completions_n_two_streaming_wire_shape`) pin this
/// contract.
///
/// **Per-event shape:** `choices: [{index: usize, text: String,
/// finish_reason?: String}, ...]` — one entry per candidate that
/// produced a new token OR just finalized in this round. Events
/// are emitted on a per-token-arrival basis (arrival-order merge —
/// whichever candidate's token arrives first gets emitted first).
/// This is intentionally simple: it satisfies the wire-shape tests
/// (indices 0..N appear across events; final event carries
/// `finish_reason` for each index) without imposing a
/// round-locking barrier that would inflate per-event latency when
/// one candidate is slower than the others.
///
/// **Final event:** when ALL N candidates have emitted their
/// `Finished` event, the SSE loop emits ONE event with the full
/// `choices` array (length N) where each entry carries the
/// candidate's `finish_reason` (mapped from
/// [`vllm_traits::FinishReason`] → `OpenAI` string per the same
/// mapping used by `run_n_parallel_completions` /
/// `stream_completion`). Immediately after that event, `[DONE]` is
/// emitted and the stream closes.
///
/// **`apply_completion_meta` is NOT called** — the validator
/// already rejects `n > 1 × echo / suffix` (Task 1, spec §4.6.2),
/// so there's no prefix/suffix to apply. The `text` field on each
/// chunk is the raw decoded token only, mirroring the single-shot
/// `stream_completion` pattern (the chat-equivalent would carry
/// `delta.content` here but completions use the legacy `text` shape).
///
/// **Cancellation:** each candidate gets its own `CancelOnDrop`
/// guard keyed on the engine-assigned `SeqId` (P37
/// production-readiness §4). If the SSE stream is abandoned (client
/// disconnect), all guards Drop simultaneously and fire
/// `EngineMessage::CancelRequest` for each in-flight candidate — so
/// we don't leak scheduler slots on half-read streams. On natural
/// completion, all guards are disarmed via
/// [`crate::openai::chat::CancelOnDrop::disarm`] so the Drop impl
/// is a no-op.
///
/// **Seq-id round-trip:** after spawning all N candidates we await
/// each `seq_id_rx` with a 1 s timeout (matches the single-shot
/// `stream_completion` pattern in `completions()`). On timeout /
/// error we return 503 `engine_unavailable` — the engine failed to
/// admit the candidate in time, so we can't safely proceed.
async fn stream_n_parallel_completions(
    state: ApiState,
    req: CompletionRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    _prompt: String,
    max_tokens: usize,
    correlation_id: CorrelationId,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    let n = req.n.unwrap_or(1) as usize;

    // Spawn N streaming candidates. Each call returns immediately
    // (no awaiting of `response_rx`) so the loop fires all N
    // `EngineMessage::AddRequest` messages in quick succession — the
    // engine sees them as a batch (when N is small enough to fit
    // the bounded mailbox capacity; REL-01 saturation surfaces as
    // the first candidate's 503 try_send error).
    let mut candidate_channels: Vec<StreamingCandidateChannels> = Vec::with_capacity(n);
    for i in 0..n {
        let state = state.clone();
        let req = req.clone();
        let prompt_tokens = prompt_tokens.clone();
        let correlation_id_inner = correlation_id.0.clone();
        let ch = spawn_n_streaming_candidate(
            state,
            req,
            prompt_tokens,
            max_tokens,
            correlation_id_inner,
            i,
        )
        .await?;
        candidate_channels.push(ch);
    }

    // Eagerly await all N engine-assigned seq_ids with a SHARED
    // 1 s timeout (T5 refactor — Issue 1). The pre-refactor loop
    // awaited each `seq_id_rx` sequentially with a fresh 1 s
    // timeout per iteration, so the worst-case blocking time on a
    // partial engine stall was N × 1 s before the handler 503'd
    // (for n = 8 that's up to ~8 s of HTTP handler blocked).
    //
    // `join_all` over N `oneshot::Receiver`s racing against one
    // shared `tokio::time::timeout` reduces worst-case to 1 × 1 s
    // and processes results eagerly: each future carries its
    // candidate index so we can build a `seq_ids` vec in any
    // arrival order.
    //
    // **Partial-failure semantics:** if ANY candidate's
    // `seq_id_rx` returns `Err` (engine dropped `seq_id_tx`
    // without sending — panic or unexpected shutdown between
    // AddRequest processing and the seq_id send), we build
    // `CancelOnDrop` guards for the seq_ids we DID receive and
    // drop them at the error-return site, so the Drop impl fires
    // `EngineMessage::CancelRequest` for every admitted sequence.
    // Without this cleanup, partial admission would leak the
    // admitted sequences to the scheduler until max_tokens. The
    // un-admitted candidates have `seq_id = 0` (rejected-
    // admission sentinel); the guard's Drop impl returns early
    // on `seq_id = 0` so they don't fire a wasted CancelRequest.
    //
    // **Shared-timeout fallback:** if the SHARED timeout fires
    // before any candidate's seq_id arrives, we can't identify
    // which admitted (the engine assigns seq_id synchronously
    // inside `add_request` but we never read the result). This
    // is the same best-effort cleanup path as the non-streaming
    // `run_n_parallel_completions` partial-failure comment:
    // admitted candidates run to natural max_tokens and free
    // their scheduler slots on their own.
    let seq_id_futures: Vec<_> = candidate_channels
        .iter_mut()
        .enumerate()
        .map(|(idx, ch)| {
            let rx = ch
                .seq_id_rx
                .take()
                // invariant: `CandidateChannel` is always constructed with
                // `Some(seq_id_rx)` by `spawn_n_streaming_candidate`.
                .expect("seq_id_rx is set by spawn_n_streaming_candidate");
            async move { (idx, rx.await) }
        })
        .collect();

    let join_result =
        tokio::time::timeout(std::time::Duration::from_secs(1), join_all(seq_id_futures)).await;

    let seq_ids: Vec<vllm_traits::SeqId> = match join_result {
        Ok(results) => {
            let mut ids: Vec<vllm_traits::SeqId> = vec![0; n];
            let mut first_err_idx: Option<usize> = None;
            for (idx, result) in results {
                match result {
                    Ok(seq_id) => ids[idx] = seq_id,
                    Err(_) => {
                        if first_err_idx.is_none() {
                            first_err_idx = Some(idx);
                        }
                    }
                }
            }
            if first_err_idx.is_some() {
                // Partial admission: build guards for admitted
                // candidates so Drop fires CancelRequest on the
                // 503 return path. See the partial-failure
                // comment above.
                let admitted_ids: Vec<vllm_traits::SeqId> =
                    ids.iter().copied().filter(|&id| id != 0).collect();
                drop(build_n_cancel_guards(&state, &admitted_ids));
                return Err(super::chat::engine_unavailable_error());
            }
            ids
        }
        Err(_elapsed) => {
            // Shared timeout — see the fallback note above.
            return Err(super::chat::engine_unavailable_error());
        }
    };

    // Build one CancelOnDrop guard per candidate. Drop on stream
    // abandonment → CancelRequest for each in-flight sequence (so
    // we don't leak scheduler slots). Disarmed on natural
    // completion so Drop is a no-op.
    let cancel_guards: Vec<std::sync::Arc<crate::openai::chat::CancelOnDrop>> =
        build_n_cancel_guards(&state, &seq_ids);

    // Shared SSE event channel: one forwarding task per candidate
    // pushes its tokens + final finish_reason into this channel; the
    // SSE assemble loop below drains it. mpsc preserves arrival
    // order at the receiver, so the assembled SSE stream reflects
    // actual engine emission order across candidates.
    let (sse_tx, sse_rx) = mpsc::channel::<NParallelSseEvent>(64);

    // Spawn one forwarding task per candidate. Each task drains its
    // candidate's `response_rx`, emitting one `NParallelSseEvent::Token`
    // per sampled token, then one `NParallelSseEvent::Finished` with
    // the candidate's `FinishReason` once the channel closes (and
    // the `finish_reason_rx` oneshot resolves). Drop of `sse_tx`
    // happens after the loop (below) so the receiver can detect
    // completion when all N forwarding tasks finish.
    for mut ch in candidate_channels {
        let sse_tx = sse_tx.clone();
        let candidate_index = ch.index;
        tokio::spawn(async move {
            while let Some(token) = ch.response_rx.recv().await {
                if sse_tx
                    .send(NParallelSseEvent::Token {
                        index: candidate_index,
                        token,
                    })
                    .await
                    .is_err()
                {
                    return;
                }
            }
            // response_rx closed → engine signaled end-of-stream.
            // The engine sends the finish_reason just before
            // dropping response_tx (P38 API-01), so this resolves
            // immediately in the normal case. Fall back to `Stop`
            // when the oneshot was dropped without a value (engine
            // panic between the two steps).
            let fr = match ch.finish_reason_rx.take() {
                Some(frx) => frx.await.unwrap_or(vllm_traits::FinishReason::Stop),
                None => vllm_traits::FinishReason::Stop,
            };
            let _ = sse_tx
                .send(NParallelSseEvent::Finished {
                    index: candidate_index,
                    finish_reason: fr,
                })
                .await;
        });
    }
    // Drop the original sender so the SSE assemble loop's receiver
    // returns `None` once all N forwarding tasks complete (natural
    // closure path — defensive; we don't rely on it because the
    // terminal-state machine handles `Done` explicitly).
    drop(sse_tx);

    // SSE assemble loop. Reads `NParallelSseEvent`s from the shared
    // channel and emits one `Event` per token arrival + one final
    // event when all N candidates have finalized, then `[DONE]`.
    //
    // **Why arrival-order rather than round-locked:** a true
    // round-locked merge (`join_all` over the N active `response_rx`s
    // per round) would inflate per-event latency to the slowest
    // candidate — wasteful when one candidate finishes much later
    // than the others. Arrival-order merge (one event per token
    // arrival, interleaved via mpsc ordering) keeps per-event
    // latency tight while still satisfying the wire-shape contract
    // (every candidate contributes its `index` + tokens across the
    // stream; final event carries `finish_reason` per index).
    let tokenizer = state.tokenizer.clone();
    // stamp one model + created per stream, shared by every
    // chunk (the non-streaming response already echoes the model).
    let model = response_model(&req, &state);
    let created = crate::util::time::unix_now_secs();
    // per-request completion id (matches the non-streaming
    // `cmpl-<uuid>` convention); the n > 1 candidates merge into one
    // response so a single id identifies the whole stream.
    let completion_id = format!("cmpl-{}", uuid::Uuid::new_v4());
    let stream = stream::unfold(
        NParallelStreamingState {
            rx: sse_rx,
            tokenizer,
            model,
            created,
            id: completion_id,
            decoders: (0..n)
                .map(|_| vllm_model::tokenizer::StreamingDecoder::new())
                .collect(),
            finish_reasons: vec![None; n],
            cancel_guards,
            terminal: NParallelTerminal::Streaming,
        },
        move |mut state| async move {
            match state.terminal {
                NParallelTerminal::Done => None,
                NParallelTerminal::EmitDoneSentinel => {
                    state.terminal = NParallelTerminal::Done;
                    Some((
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                        state,
                    ))
                }
                NParallelTerminal::Streaming => match state.rx.recv().await {
                    Some(NParallelSseEvent::Token { index, token }) => {
                        // Per-token arrival: emit one event with a
                        // single choice carrying this candidate's
                        // decoded text + index. Same shape as the
                        // single-shot `stream_completion` chunk —
                        // just narrower (1 choice per event instead
                        // of 1).
                        let text = state.decoders[index].push(&state.tokenizer, token.token);
                        let choice = if should_skip_token_text(&state.tokenizer, &text) {
                            // Special-token / empty text — emit
                            // `text: ""` so the chunk's wire shape
                            // (always `choices: [{index, text}]`)
                            // stays stable; clients can ignore
                            // empty-text chunks. Mirrors the
                            // single-shot path's behaviour.
                            serde_json::json!({"index": index, "text": ""})
                        } else {
                            serde_json::json!({"index": index, "text": text})
                        };
                        let chunk = serde_json::json!({
                            "id": &state.id,
                            "object": "text_completion",
                            // carry model + created on every
                            // chunk (was missing → schema-invalid).
                            "model": &state.model,
                            "created": state.created,
                            "choices": [choice],
                        });
                        Some((Ok(Event::default().data(chunk.to_string())), state))
                    }
                    Some(NParallelSseEvent::Finished {
                        index,
                        finish_reason,
                    }) => {
                        // Candidate `index` just finalized. Record
                        // its finish_reason and decide whether to
                        // emit an intermediate (this-candidate-only)
                        // finish event or the consolidated final
                        // event (all N finish_reasons).
                        state.finish_reasons[index] = Some(finish_reason);
                        // flush this candidate's held-back
                        // tail so it is not dropped at finish.
                        let tail = state.decoders[index].flush(&state.tokenizer);
                        let all_done = state.finish_reasons.iter().all(Option::is_some);
                        let reason_string = match finish_reason {
                            vllm_traits::FinishReason::Length => "length",
                            vllm_traits::FinishReason::Stop
                            | vllm_traits::FinishReason::Cancelled => "stop",
                        };
                        if all_done {
                            // Final event: emit ONE chunk with all
                            // N choices, each carrying its
                            // `finish_reason`. This is the
                            // OpenAI-spec close-of-stream signal
                            // for n > 1 — clients know all N
                            // streams have terminated. We then
                            // transition to EmitDoneSentinel so
                            // the next iteration emits [DONE].
                            //
                            // Disarm all cancel guards BEFORE
                            // emitting so the Drop on stream
                            // abandonment doesn't fire redundant
                            // CancelRequests for already-finalized
                            // candidates.
                            for guard in &state.cancel_guards {
                                guard.disarm();
                            }
                            let choices: Vec<serde_json::Value> = state
                                .finish_reasons
                                .iter()
                                .enumerate()
                                .map(|(i, fr)| {
                                    let reason = fr.unwrap_or(vllm_traits::FinishReason::Stop);
                                    let reason_str = match reason {
                                        vllm_traits::FinishReason::Length => "length",
                                        vllm_traits::FinishReason::Stop
                                        | vllm_traits::FinishReason::Cancelled => "stop",
                                    };
                                    // the candidate that just
                                    // finalized (which made all_done true)
                                    // was ALREADY flushed into `tail` above —
                                    // `flush()` clears pending, so re-flushing
                                    // it here returns "" and would drop its
                                    // split multi-byte chars. Others flushed
                                    // at their own intermediate finish events.
                                    let content = if i == index {
                                        tail.clone()
                                    } else {
                                        state.decoders[i].flush(&state.tokenizer)
                                    };
                                    parallel_finish_choice(i, reason_str, &content)
                                })
                                .collect();
                            let chunk = serde_json::json!({
                                "id": &state.id,
                                "object": "text_completion",
                                // consolidated final chunk must
                                // carry the same model + created.
                                "model": &state.model,
                                "created": state.created,
                                "choices": choices,
                            });
                            state.terminal = NParallelTerminal::EmitDoneSentinel;
                            Some((Ok(Event::default().data(chunk.to_string())), state))
                        } else {
                            // Intermediate finish event: this
                            // candidate just finalized but the
                            // others are still streaming. Emit a
                            // narrow chunk carrying only this
                            // candidate's `finish_reason` so the
                            // client can track per-candidate
                            // termination (OpenAI doesn't define
                            // this strictly, but it's useful for
                            // long-running n > 1 streams where
                            // candidates finish at different
                            // rates).
                            let chunk = serde_json::json!({
                                "id": &state.id,
                                "object": "text_completion",
                                // intermediate finish chunk too.
                                "model": &state.model,
                                "created": state.created,
                                "choices": [parallel_finish_choice(index, reason_string, &tail)],
                            });
                            Some((Ok(Event::default().data(chunk.to_string())), state))
                        }
                    }
                    None => {
                        // All forwarding tasks dropped their senders
                        // without sending a Finished event for every
                        // candidate — this is a defensive path
                        // (shouldn't happen in practice because the
                        // Finished event always follows the last
                        // Token event before response_rx closes).
                        // Disarm guards and terminate cleanly.
                        for guard in &state.cancel_guards {
                            guard.disarm();
                        }
                        None
                    }
                },
            }
        },
    );

    // SSE keepalive — emit an empty comment every 15s of idle so
    // proxies / load balancers with an inactivity timeout don't drop a
    // long-running stream between tokens (a multi-second prefill or a
    // reasoning-model pause produces no data events). axum's KeepAliveStream
    // fires only on idle and forwards stream end immediately, so [DONE] is
    // never delayed.
    Ok(Sse::new(Box::pin(stream))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Run the `best_of > 1` path (P37 v0.x wire-type follow-up —
/// engine wire-through helper for `best_of`; P39 renamed the
/// underlying spawn helper from `spawn_best_of_candidate` to
/// `spawn_n_candidate` + parameterised it by `candidate_index` so
/// the same function powers `n > 1`). Spawns N parallel candidates
/// via [`spawn_n_candidate`] (passing `i in 0..best_of` as the
/// `candidate_index`), joins them, ranks by mean logprob via
/// [`rank_by_mean_logprob`], and returns the single best completion
/// in a JSON response (NOT SSE — `best_of` is non-streaming-only,
/// matching `OpenAI`'s contract).
///
/// **Streaming + `best_of`:** the caller (`completions()`) detects
/// `stream = true && best_of > 1` and silently dispatches here
/// without raising a 400. The `OpenAI` spec is intentionally
/// permissive on this combination; the runtime behavior is what
/// changes (the response shape becomes a single JSON document
/// instead of an SSE event stream).
///
/// **Partial-failure semantics:** if any of the N candidates fails
/// (engine error / overload / panic), we return the FIRST error
/// observed and discard the other candidates' results. We do NOT
/// issue `EngineMessage::CancelRequest` for the still-running
/// candidates — they will run to natural completion and free their
/// scheduler slots on their own. The cost of this simplification
/// is bounded (each candidate runs at most `max_tokens` steps), and
/// the alternative — per-candidate `seq_id` tracking + cancel — would
/// add significant complexity for a corner case that should be rare
/// in practice (a `best_of = 5` request where 4 of 5 candidates
/// succeed is overwhelmingly the common path).
///
/// **Logprob interaction:** when `req.logprobs = Some(n)`, the
/// **chosen** completion's per-token logprobs are rendered via
/// [`build_completion_choice_logprobs`] (P36 helper). The other
/// N-1 candidates' logprobs are discarded after ranking.
///
/// **Suffix interaction:** when `req.suffix = Some(_)`, the
/// **chosen** completion's text has the suffix appended via
/// [`apply_completion_meta`] (P35 helper).
async fn run_best_of(
    state: ApiState,
    req: CompletionRequest,
    prompt_tokens: Vec<vllm_traits::TokenId>,
    prompt: String,
    prompt_tokens_len: usize,
    max_tokens: usize,
    correlation_id: CorrelationId,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    let n = req.best_of.unwrap_or(1) as usize;

    // Spawn N candidates. Each task is independent and runs in
    // parallel; we send all N `EngineMessage::AddRequest` messages
    // to the engine mailbox in quick succession so the engine sees
    // them as one batch (when N is small enough to fit the bounded
    // mailbox capacity — REL-01 saturation surfaces as the first
    // candidate's 503 try_send error, which we propagate below).
    // P39: pass `i` as `candidate_index` so each candidate gets a
    // distinct per-candidate seed via `per_candidate_seed(seed, i)`.
    let mut candidates_set: tokio::task::JoinSet<_> = tokio::task::JoinSet::new();
    for i in 0..n {
        let state = state.clone();
        let req = req.clone();
        let prompt_tokens = prompt_tokens.clone();
        let correlation_id = correlation_id.0.clone();
        // `JoinSet` rather than detached handles: dropping it aborts the
        // candidates that have not finished, so an abandoned request (client
        // gone, or one candidate erroring and returning early) does not leave
        // the rest generating to `max_tokens` for nobody.
        candidates_set.spawn(spawn_n_candidate(
            state,
            req,
            prompt_tokens,
            max_tokens,
            correlation_id,
            i,
        ));
    }

    // Join all candidates. First failure wins (the other candidates
    // keep running in the background — see the partial-failure
    // comment in the module doc above).
    // `JoinSet::join_next` yields in COMPLETION order, but `choices[]` must be
    // laid out in candidate order (`index` labels the candidate). Appending on
    // arrival would pair one candidate's text with another's index.
    let mut candidates: Vec<Vec<vllm_traits::SampledToken>> = vec![Vec::new(); n];
    let mut candidate_finish_reasons: Vec<Option<vllm_traits::FinishReason>> = vec![None; n];
    while let Some(joined) = candidates_set.join_next().await {
        match joined {
            Ok(Ok((index, tokens, finish_reason))) => {
                if let Some(slot) = candidates.get_mut(index) {
                    *slot = tokens;
                    candidate_finish_reasons[index] = Some(finish_reason);
                }
            }
            Ok(Err(e)) => return Err(e),
            Err(e) => {
                return Err((
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse::new(
                        format!("best_of candidate task panicked: {e}").as_str(),
                        "server_error",
                    )),
                ));
            }
        }
    }

    // Rank by mean logprob — the index of the chosen candidate is
    // also the index into `candidate_finish_reasons`.
    let best_idx = rank_by_mean_logprob(&candidates);
    let best_tokens = &candidates[best_idx];
    let best_finish_reason = &candidate_finish_reasons[best_idx];

    // Apply echo + suffix to the chosen completion's text. The
    // prompt is cloned once here (we move it into the formatter);
    // the other N-1 candidates' texts are discarded (OpenAI's
    // contract: `best_of` returns ONE completion, not N).
    let text = clean_completion_text(
        &state.tokenizer,
        &state.tokenizer.decode(&token_ids(best_tokens)),
    );
    let text = apply_completion_meta(&text, &prompt, req.echo, req.suffix.as_deref());

    // Render the chosen completion's finish_reason per OpenAI's
    // contract (same string mapping as the non-streaming single-shot
    // path; see that branch for the full rationale).
    let finish_reason_string = match best_finish_reason.unwrap_or(vllm_traits::FinishReason::Stop) {
        vllm_traits::FinishReason::Length => "length",
        vllm_traits::FinishReason::Stop | vllm_traits::FinishReason::Cancelled => "stop",
    };

    let choice = CompletionChoice {
        text,
        index: 0,
        finish_reason: Some(finish_reason_string.to_string()),
        // P36 v0.3 wire-type follow-up engine wire-through: render
        // per-token logprobs (and top-K alternatives when the
        // request asked) from the chosen candidate's SampledToken
        // stream. The other N-1 candidates' logprobs are discarded
        // after ranking — matches OpenAI's "one completion, with
        // its logprobs" contract.
        logprobs: build_completion_choice_logprobs(&state.tokenizer, best_tokens, req.logprobs),
    };

    let usage = Usage::new(prompt_tokens_len, best_tokens.len());
    let response = CompletionResponse::new(
        format!("cmpl-{}", uuid::Uuid::new_v4()),
        response_model(&req, &state),
        vec![choice],
        usage,
    );

    // completion lifecycle parity with chat's
    // "Request completed" — `model` + output tokens so a best_of
    // completion is attributable in logs. The best_of path is
    // `run_best_of`, which has no shared timer, so latency is left to
    // the streaming path's own... (the `start` timer lives in the
    // caller — see the single-shot path for duration).
    tracing::info!(
        request_id = %correlation_id.0,
        model = ?response_model(&req, &state),
        best_of_candidates = n,
        output_tokens = best_tokens.len(),
        "Request completed"
    );
    Ok(Json(response).into_response())
}

/// Apply `OpenAI` `echo` + `suffix` semantics to a generated
/// completion text (P35 v0.x wire-type follow-up engine
/// wire-through). This is the single authoritative point for the
/// response-side text formatting; both the non-streaming and
/// streaming paths call it so the contract stays in sync.
///
/// Per `OpenAI` legacy-completions spec:
/// - `echo = true`: prepend the prompt to the generated
///   continuation. The response `text` is `prompt + completion`.
/// - `suffix = Some(_)`: append the suffix to the response `text`.
///   The response `text` is `completion + suffix` (or `prompt +
///   completion + suffix` when both are set).
///
/// Both flags are independent: `echo` only affects the prefix,
/// `suffix` only affects the postfix. The continuation is always
/// preserved verbatim between them. `echo = false` (or omitted)
/// and `suffix = None` produce the pre-P35 behaviour (no prefix /
/// no postfix), so legacy clients are unaffected.
fn apply_completion_meta(
    completion: &str,
    prompt: &str,
    echo: Option<bool>,
    suffix: Option<&str>,
) -> String {
    let mut out =
        String::with_capacity(completion.len() + prompt.len() + suffix.map_or(0, str::len));
    if echo == Some(true) {
        out.push_str(prompt);
    }
    out.push_str(completion);
    if let Some(s) = suffix {
        out.push_str(s);
    }
    out
}

/// OpenAI-compatible `/v1/completions` HTTP handler. Dispatches to streaming
/// (SSE) or non-streaming based on `req.stream`.
///
/// Validates that `prompt` is non-empty and forwards an
/// [`vllm_core::types::EngineMessage::AddRequest`] to the engine for each call.
///
/// # Errors
///
/// Returns `(StatusCode, ErrorResponse)` when:
/// - prompt is empty (`BAD_REQUEST`)
/// - the engine channel is closed (`SERVICE_UNAVAILABLE`, code `engine_unavailable`)
/// - token decoding or SSE serialization fails
///
/// # Panics
///
/// Panics if the streaming path reaches a `seq_id_rx.expect(...)` after
/// the `is_streaming` branch already established that the oneshot was
/// constructed. This invariant is held by the surrounding `if
/// is_streaming { ... }` guard; the panic exists as a tripwire for
/// future refactors that might break the link between the two branches.
pub async fn completions(
    State(state): State<ApiState>,
    Extension(correlation_id): Extension<CorrelationId>,
    OpenaiJson(req): OpenaiJson<CompletionRequest>,
) -> Result<axum::response::Response, (axum::http::StatusCode, Json<ErrorResponse>)> {
    // Terminal state machine for SSE streaming: Streaming → EmitDoneSentinel → Done.
    // Must be declared before any statements — Rust hoists items to scope start.
    enum Terminal {
        Streaming,
        EmitDoneSentinel,
        Done,
    }

    // API-01: reject OpenAI fields the engine does not yet honour
    // BEFORE doing any work. Mirror of chat.rs:
    // `validate_chat_request_fields`. Honest 400 > silent degradation.
    validate_completion_request_fields(&req)?;

    // never serve a request for a model that isn't loaded
    // — a mismatched id previously ran the loaded model and echoed the
    // wrong id back with 200 (silent wrong-model; the completions
    // "echo verbatim" proxy convention was superseded by strict
    // conformance. `None` stays the legacy server-default
    // path (fills the loaded model); strict only when the tokenizer can
    // name the loaded model.
    validate_model_conformance(req.model.as_deref(), state.tokenizer.model_name())?;

    // whitespace-only input parity — embeddings (and, in this
    // batch, chat + batch) reject whitespace-only input; a blank prompt
    // would otherwise encode to a degenerate zero-token prefill.
    if req.prompt.trim().is_empty() {
        return Err((
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "prompt is required",
                "invalid_request_error",
            )),
        ));
    }

    let is_streaming = req.stream.unwrap_or(false);
    // Clone the prompt so `req` remains whole for downstream sampling
    // params forwarding + best_of per-candidate requests (P37).
    // The clone is cheap (prompt is typically short) and avoids
    // splitting the borrow on `req` after the sampling-params pass.
    let prompt = req.prompt.clone();
    let prompt_tokens = state.tokenizer.encode(&prompt);
    let prompt_tokens_len = prompt_tokens.len();
    let max_tokens = usize::try_from(req.max_tokens.unwrap_or(100)).unwrap_or(100);

    // log every `/v1/completions` request start with the
    // same structured fields as the chat handler — `model` (the most
    // important field for attributing output), the correlation id, and
    // the prompt-token count. Pre-fix the legacy endpoint had ZERO
    // request lifecycle logs (only the stop-sequence warning), so
    // debugging a completions quality/regression required re-running.
    tracing::info!(
        request_id = %correlation_id.0,
        model = ?response_model(&req, &state),
        stream = is_streaming,
        prompt_tokens = prompt_tokens_len,
        max_tokens = max_tokens,
        "Request started"
    );

    // Production-readiness §4: same context-length gate as the chat handler.
    super::chat::check_context_length(prompt_tokens_len, max_tokens, state.max_model_len)?;

    // P37 v0.x wire-type follow-up — engine wire-through: `best_of`
    // dispatch. When `best_of > 1`, spawn N parallel candidates via
    // `run_best_of`, rank by mean logprob, and return the single
    // best completion as a JSON response. The dispatch MUST happen
    // BEFORE the single-shot `Request::new` (which moves
    // `prompt_tokens`) so the per-candidate requests can reuse the
    // tokenized prompt.
    //
    // **Streaming interaction:** when `stream = true` AND `best_of > 1`,
    // we silently fall back to non-streaming (a single JSON response
    // instead of an SSE event stream). OpenAI's API accepts the
    // combination; the runtime behavior is what changes — the
    // response shape becomes a non-streaming document because
    // `best_of` requires ranking N candidates first.
    if req.best_of.is_some_and(|n| n > 1) {
        return run_best_of(
            state,
            req,
            prompt_tokens,
            prompt,
            prompt_tokens_len,
            max_tokens,
            correlation_id,
        )
        .await;
    }

    // P39 v0.x wire-type follow-up — engine wire-through: `n > 1`
    // dispatch. When `n > 1`, spawn N parallel candidates via
    // `run_n_parallel_completions` (non-streaming) or
    // `stream_n_parallel_completions` (streaming) and assemble ALL
    // N into the response (NOT ranked — distinct from `best_of`'s
    // "return ONE" semantics). The dispatch happens BEFORE the
    // single-shot `Request::new` (which moves `prompt_tokens`) so
    // the per-candidate requests can reuse the tokenized prompt.
    //
    // **`n = 1` / `n = None` short-circuit:** the `if n > 1` guard
    // means we only enter this branch when the user explicitly
    // asked for multiple candidates. Existing single-shot users
    // (the dominant case) see zero behavioural change — the
    // `n = None` default and `n = Some(1)` both fall through to the
    // existing P38 single-shot path. The validator's `n <= 8` upper
    // bound (Task 1, spec §4.6.1) + `n > 1 × echo / suffix /
    // best_of` cross-field rejects (Tasks 1 + 3) run BEFORE this
    // code so the dispatch only fires for valid `n > 1` requests.
    //
    // **Streaming interaction:** when `is_streaming = true` AND
    // `n > 1`, dispatch to `stream_n_parallel_completions` (P39
    // Task 5) which spawns N streaming candidates and interleaves
    // their per-token streams into ONE SSE event stream. Each event
    // carries `choices: [{index, text?}, ...]` per token arrival;
    // the final event carries `finish_reason` for each index;
    // `[DONE]` follows after all N finalize. The non-streaming
    // helper (`run_n_parallel_completions`, Task 4) is unchanged
    // and still powers `n > 1 + stream = false`.
    if req.n.is_some_and(|n| n > 1) {
        return if is_streaming {
            stream_n_parallel_completions(
                state,
                req,
                prompt_tokens,
                prompt,
                max_tokens,
                correlation_id,
            )
            .await
        } else {
            run_n_parallel_completions(
                state,
                req,
                prompt_tokens,
                prompt,
                prompt_tokens_len,
                max_tokens,
                correlation_id,
            )
            .await
        };
    }

    let mut request = vllm_core::types::Request::new(0, prompt_tokens, max_tokens);

    // P38 v0.3 wire-type engine wire-through: tokenize the user's
    // stop strings at the HTTP boundary and forward as
    // `SamplingParams::stop_token_sequences`. The populator stays a
    // pure function (no `ApiState` dependency), so the caller
    // tokenizes first and passes the pre-tokenized result in. Same
    // pattern as `spawn_n_candidate` above so every candidate
    // (and every streaming/non-streaming path) honors the user's
    // stop set end-to-end.
    let stop_token_sequences = tokenize_stop_sequences(req.stop.as_deref(), &state.tokenizer)?;

    // Forward all sampling fields (P27/P28/P29/P30/P34/P36/P38 wire-through).
    // The `populate_completion_sampling_params` helper is the single
    // authoritative point for the OpenAI → `SamplingParams` mapping;
    // it is reused by the `best_of` per-candidate requests below so
    // every candidate sees the exact same sampling config the user
    // submitted. See the helper's doc-comment for field-level rationale.
    // P39: pass `candidate_index = 0` for the single-shot path —
    // `per_candidate_seed(seed, 0)` is the identity, so existing
    // single-shot users see no behaviour change.
    populate_completion_sampling_params(&mut request, &req, stop_token_sequences, 0);

    // Reject sampling parameters the engine cannot honour (currently
    // beam_width > 1) BEFORE enqueuing — see `sampling_validation`.
    validate_sampling_params(&request.sampling_params)?;

    // Production-readiness recommendation: streaming variants
    // allocate a seq_id round-trip oneshot so we can learn the
    // engine-assigned id and forward `EngineMessage::CancelRequest`
    // if the client disconnects mid-stream. Without this, the
    // engine keeps generating tokens for a caller that has
    // already gone away.
    let (seq_id_tx, seq_id_rx) = if is_streaming {
        let (tx, rx) = tokio::sync::oneshot::channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };

    let (response_tx, mut response_rx) = mpsc::channel(64);
    // API-01 finish_reason propagation (mirrors chat.rs): the engine
    // sends the [`FinishReason`] through this oneshot just before it
    // drops the token response channel, so we can emit the
    // OpenAI-correct `finish_reason` (`"length"` when the sequence hit
    // `max_tokens`, instead of the pre-fix hardcoded `"stop"`).
    let (finish_reason_tx, finish_reason_rx) = tokio::sync::oneshot::channel();

    // REL-01: use `try_send` so a saturated mailbox fails fast with
    // 503 `engine_overloaded` instead of blocking.
    state
        .engine_tx
        .try_send(vllm_core::types::EngineMessage::AddRequest {
            request: Box::new(request),
            response_tx,
            seq_id_tx,
            finish_reason_tx: Some(finish_reason_tx),
            // Production-readiness §6: forward the correlation id
            // (same rationale as the chat handler). The engine run
            // loop's `tracing::info_span!("engine.add_request",
            // request_id)` attaches it to every synchronous log
            // line in add_request and its callees.
            request_id: Some(correlation_id.0.clone()),
        })
        .map_err(|e| super::chat::map_engine_send_error(&e))?;

    if is_streaming {
        // Block briefly until the engine assigns the seq_id (see
        // chat.rs for rationale on the 1 s cap).
        let seq_id: vllm_traits::SeqId = match tokio::time::timeout(
            std::time::Duration::from_secs(1),
            // invariant: `run_n_completions` only takes the streaming
            // branch when it constructed the channel with `Some(seq_id_rx)`.
            seq_id_rx.expect("seq_id_rx is set when is_streaming"),
        )
        .await
        {
            Ok(Ok(id)) => id,
            _ => return Err(super::chat::engine_unavailable_error()),
        };

        // Drop guard — see `chat::CancelOnDrop` for full rationale.
        let cancel_guard = std::sync::Arc::new(crate::openai::chat::CancelOnDrop {
            engine_tx: state.engine_tx.clone(),
            seq_id: std::sync::atomic::AtomicU64::new(seq_id),
            fired: std::sync::atomic::AtomicBool::new(false),
            request_id: format!(
                "cmpl_{}",
                uuid::Uuid::new_v4().to_string()[..8].to_uppercase()
            ),
        });

        let tokenizer = state.tokenizer.clone();
        // API-01 finish_reason propagation + `[DONE]` split: mirror
        // `chat.rs` — final chunk carries the real `finish_reason`
        // and `[DONE]` is a separate SSE event. See
        // `docs/technical-due-diligence/architecture-performance.md` §5.1.3.
        // P35 v0.x wire-type follow-up engine wire-through: the
        // streaming path threads `echo` + `suffix` through the SSE
        // event stream. `echo = true` prepends the prompt to the
        // FIRST non-empty text chunk (matches OpenAI's accumulator
        // semantics — clients concatenate chunk `text` fields in
        // order, so prefixing the first chunk puts the prompt at
        // the start of the visible response). `suffix = Some(_)`
        // puts the suffix into the FINAL chunk's `text` field (the
        // chunk that carries `finish_reason`) — same accumulator
        // reasoning: suffixing the final chunk puts the suffix at
        // the end. The `first_chunk_sent` flag tracks whether we've
        // already emitted the prompt-prefixed chunk; we set it on
        // the first chunk that carries non-empty decoded text.
        let prompt_text = prompt.clone();
        let echo_flag = req.echo;
        let suffix_text = req.suffix.clone();
        // stamp one model + created per stream, shared by
        // every chunk (the non-streaming response already echoes the model).
        let model = response_model(&req, &state);
        let created = crate::util::time::unix_now_secs();
        // one `cmpl-<uuid>` per stream (was the shared
        // `"cmpl-stream"` constant → clients deduping/correlating by id
        // collided across streams). Cloned inside the closure like `model`
        // so every chunk of this completion carries the same id.
        let completion_id = format!("cmpl-{}", uuid::Uuid::new_v4());
        let stream = stream::unfold(
            (
                response_rx,
                cancel_guard,
                Some(finish_reason_rx),
                Terminal::Streaming,
                false, // first_chunk_sent
                // incremental UTF-8-safe decoder for this stream.
                vllm_model::tokenizer::StreamingDecoder::new(),
            ),
            move |(
                mut rx,
                cancel_guard,
                mut reason_rx_opt,
                mut terminal,
                mut first_chunk_sent,
                mut decoder,
            )| {
                let tokenizer = tokenizer.clone();
                let model = model.clone();
                let prompt_text = prompt_text.clone();
                let echo_flag = echo_flag;
                let suffix_text = suffix_text.clone();
                let completion_id = completion_id.clone();
                async move {
                    match terminal {
                        Terminal::Done => None,
                        Terminal::EmitDoneSentinel => {
                            terminal = Terminal::Done;
                            Some((
                                Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                                (
                                    rx,
                                    cancel_guard,
                                    reason_rx_opt,
                                    terminal,
                                    first_chunk_sent,
                                    decoder,
                                ),
                            ))
                        }
                        Terminal::Streaming => {
                            if let Some(sampled) = rx.recv().await {
                                let text = decoder.push(&tokenizer, sampled.token);
                                if should_skip_token_text(&tokenizer, &text) {
                                    // emit a well-formed chunk
                                    // with empty text instead of a bare
                                    // `data: ` SSE event (the n>1 path emits
                                    // `{"text": ""}`; strict OpenAI clients
                                    // reject empty data lines).
                                    let chunk = serde_json::json!({
                                        "id": completion_id.clone(),
                                        "object": "text_completion",
                                        // carry model + created on every chunk (was missing).
                                        "model": &model,
                                        "created": created,
                                        "choices": [{
                                            "text": "",
                                            "index": 0,
                                        }]
                                    });
                                    return Some((
                                        Ok::<Event, Infallible>(
                                            Event::default().data(chunk.to_string()),
                                        ),
                                        (
                                            rx,
                                            cancel_guard,
                                            reason_rx_opt,
                                            terminal,
                                            first_chunk_sent,
                                            decoder,
                                        ),
                                    ));
                                }
                                // echo=true on the FIRST non-empty
                                // text chunk: prepend prompt.
                                let text = if echo_flag == Some(true) && !first_chunk_sent {
                                    first_chunk_sent = true;
                                    let mut out =
                                        String::with_capacity(prompt_text.len() + text.len());
                                    out.push_str(&prompt_text);
                                    out.push_str(&text);
                                    out
                                } else {
                                    if !first_chunk_sent {
                                        first_chunk_sent = true;
                                    }
                                    text
                                };
                                let chunk = serde_json::json!({
                                    "id": completion_id.clone(),
                                    "object": "text_completion",
                                    // carry model + created on every chunk (was missing).
                                    "model": &model,
                                    "created": created,
                                    "choices": [{
                                        "text": text,
                                        "index": 0,
                                    }]
                                });
                                let sse_payload = chunk.to_string();
                                Some((
                                    Ok(Event::default().data(sse_payload)),
                                    (
                                        rx,
                                        cancel_guard,
                                        reason_rx_opt,
                                        terminal,
                                        first_chunk_sent,
                                        decoder,
                                    ),
                                ))
                            } else {
                                // flush any held-back bytes
                                // (a partial char) before the finish chunk
                                // so they are not dropped at channel close.
                                let tail = decoder.flush(&tokenizer);
                                if !tail.is_empty() {
                                    let tail_chunk = serde_json::json!({
                                        "id": completion_id.clone(),
                                        "object": "text_completion",
                                        // carry model + created on every chunk (was missing).
                                        "model": &model,
                                        "created": created,
                                        "choices": [{
                                            "text": tail,
                                            "index": 0,
                                        }]
                                    });
                                    let tail_payload = tail_chunk.to_string();
                                    return Some((
                                        Ok(Event::default().data(tail_payload)),
                                        (
                                            rx,
                                            cancel_guard,
                                            reason_rx_opt,
                                            terminal,
                                            first_chunk_sent,
                                            decoder,
                                        ),
                                    ));
                                }
                                let reason_string = if let Some(rx) = reason_rx_opt.take() {
                                    match rx.await {
                                        Ok(vllm_traits::FinishReason::Length) => "length",
                                        Ok(
                                            vllm_traits::FinishReason::Stop
                                            | vllm_traits::FinishReason::Cancelled,
                                        )
                                        | Err(_) => "stop",
                                    }
                                } else {
                                    "stop"
                                };
                                // Natural completion — disarm so Drop
                                // doesn't send a redundant CancelRequest.
                                cancel_guard.disarm();
                                // suffix lands on the final chunk's
                                // text field (instead of the default
                                // empty string). Clients concatenate
                                // all chunk `text` fields in order,
                                // so the suffix appears at the end
                                // of the visible response.
                                let text = suffix_text.clone().unwrap_or_default();
                                let chunk = serde_json::json!({
                                    "id": completion_id.clone(),
                                    "object": "text_completion",
                                    // carry model + created on every chunk (was missing).
                                    "model": &model,
                                    "created": created,
                                    "choices": [{
                                        "text": text,
                                        "index": 0,
                                        "finish_reason": reason_string,
                                    }]
                                });
                                let sse_payload = chunk.to_string();
                                terminal = Terminal::EmitDoneSentinel;
                                Some((
                                    Ok(Event::default().data(sse_payload)),
                                    (
                                        rx,
                                        cancel_guard,
                                        reason_rx_opt,
                                        terminal,
                                        first_chunk_sent,
                                        decoder,
                                    ),
                                ))
                            }
                        }
                    }
                }
            },
        );

        return Ok(Sse::new(Box::pin(stream))
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    // 非流式 - 返回普通 JSON
    let mut tokens = Vec::new();
    while let Some(sampled) = response_rx.recv().await {
        tokens.push(sampled);
    }

    // Engine sends the reason before closing the response channel, so
    // this resolves immediately in the normal case. Fall back to
    // `"stop"` only when the oneshot was dropped without a value
    // (e.g. engine panicked between the two steps).
    let finish_reason = match finish_reason_rx.await {
        Ok(vllm_traits::FinishReason::Length) => "length".to_string(),
        Ok(vllm_traits::FinishReason::Stop | vllm_traits::FinishReason::Cancelled) | Err(_) => {
            "stop".to_string()
        }
    };

    // P35 v0.x wire-type follow-up engine wire-through: apply
    // OpenAI `echo` + `suffix` semantics to the generated
    // continuation before serializing the response. `echo` is
    // applied only when `Some(true)` — `Some(false)` and `None`
    // both preserve the pre-P35 no-prefix behavior so legacy
    // clients are unaffected. `suffix` is applied when
    // `Some(_)`. The original `prompt` is still in scope from
    // line 68 (it's the raw text the user submitted, before
    // tokenization — which is exactly what OpenAI's `echo` spec
    // requires: the response echoes the request body verbatim,
    // not a re-decoded token sequence).
    let text = clean_completion_text(
        &state.tokenizer,
        &state.tokenizer.decode(&token_ids(&tokens)),
    );
    let text = apply_completion_meta(&text, &prompt, req.echo, req.suffix.as_deref());
    let choice = CompletionChoice {
        text,
        index: 0,
        finish_reason: Some(finish_reason),
        // P36 v0.3 wire-type follow-up engine wire-through: render
        // per-token logprobs (and top-K alternatives when the
        // request asked) from the engine's SampledToken stream.
        logprobs: build_completion_choice_logprobs(&state.tokenizer, &tokens, req.logprobs),
    };

    let usage = Usage::new(prompt_tokens_len, tokens.len());
    let response = CompletionResponse::new(
        format!("cmpl-{}", uuid::Uuid::new_v4()),
        response_model(&req, &state),
        vec![choice],
        usage,
    );

    // single-shot non-streaming completion lifecycle log
    // (parity with chat's "Request completed").
    tracing::info!(
        request_id = %correlation_id.0,
        model = ?response_model(&req, &state),
        output_tokens = tokens.len(),
        "Request completed"
    );

    Ok(Json(response).into_response())
}

// Unit tests live in `tests.rs` (sibling) to keep this handler file
// under the 800-line soft cap. They cover the empty-prompt validation
// path and the engine-channel error mapping (closed channel → 503
// `engine_unavailable`).
#[cfg(test)]
mod tests;
